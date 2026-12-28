//
//  NemoChonkSnapshotWeights.swift
//  DynaMoE
//
//  The host forward's weight source over a real Mistral 5 Nano snapshot.
//
//  Every tensor is read from the shard mappings the engine already holds, by
//  name, through the catalog. Nothing here allocates a second copy of the
//  model: a matrix is decoded on demand into a bounded cache, and a routed
//  expert's packed MXFP4 bank is dequantized per expert (a whole layer's 512
//  experts dequantized eagerly would be 3.2 GB of floats).
//
//  Three layouts are decoded here, all from the STORED shapes:
//
//    * BF16 / F32: widened value by value. BF16 is the top half of a Float32,
//      so the widen is a bit shift and not a conversion.
//    * MXFP8 (a BF16 weight with a `qscale_weight` partner): the reference
//      converts these AT LOAD -- `e4m3(clamp(w / scale, -448, 448)) * scale`
//      -- so the host forward runs on the quantized weight, not the stored
//      BF16. Skipping that round-trip would make the host reference disagree
//      with the device graph by the quantization error, which is exactly the
//      difference the conformance gates exist to measure.
//    * MXFP4 (packed routed experts): e2m1 nibbles, low nibble = even index,
//      with one e8m0 byte per 32 logical elements.
//

import Foundation
import Metal
import Accelerate

// MARK: - Source protocol

/// Everything the host forward reads.
///
/// A protocol so a synthetic fixture can serve tests without a 63 GB
/// checkpoint, and so the device half can be compared against the same graph.
nonisolated public protocol NemoChonkWeightSource: AnyObject {
    /// A 1-D tensor (norm weight, bias, logit vector), widened to Float.
    func vector(_ name: String) throws -> [Float]
    /// A 2-D tensor `[rows][columns]`, row-major, widened to Float. A weight
    /// with a `qscale_weight` partner is returned DEQUANTIZED from its MXFP8
    /// form (the reference's load-time conversion).
    func matrix(_ name: String) throws -> [Float]
    /// The stored shape of a tensor.
    func shape(_ name: String) throws -> [Int]
    /// One routed expert's packed MXFP4 matrix, dequantized to `[rows][cols]`.
    /// `name` is the checkpoint's own tensor name (`...experts.N.w1.weight`).
    func expertMatrix(_ name: String) throws -> [Float]
    /// The unembedding's logits for one hidden row.
    func logits(_ hidden: [Float]) throws -> [Float]
    /// One row of the embedding table, widened to Float. A REQUIREMENT, not an
    /// extension-only helper: a call through the protocol dispatches
    /// statically to an extension method, so a source with an efficient
    /// override would never be asked for it -- and the default reads the whole
    /// 3.2 GB table.
    func embeddingRow(_ token: Int) throws -> [Float]
}

// MARK: - Errors

nonisolated public enum NemoChonkForwardError: Error, Equatable, CustomStringConvertible {
    case missingWeight(String)
    case shapeMismatch(String)
    case unsupported(String)

    public var description: String {
        switch self {
        case .missingWeight(let name):
            return "NemoChonk forward is missing weight '\(name)'"
        case .shapeMismatch(let detail):
            return "NemoChonk forward shape mismatch: \(detail)"
        case .unsupported(let detail):
            return "NemoChonk forward cannot run: \(detail)"
        }
    }
}

// MARK: - Snapshot-backed source

nonisolated public final class NemoChonkSnapshotWeights: NemoChonkWeightSource {
    public let config: NemoChonkConfig
    public let catalog: NemoChonkWeightCatalog
    /// One mapped shard per index, the zero-copy buffers the engine already
    /// holds. `MTLBuffer` is only used for its `contents`/`length` view, so
    /// this file needs no device of its own.
    private let shardBuffers: [UInt32: MTLBuffer]

    /// Decoded matrices, keyed by tensor name.
    ///
    /// The host forward reads every dense weight once per token, so a decode
    /// per token would re-widen 10 GB of BF16 on every draw. The cache keeps
    /// what fits; a tensor larger than the per-entry limit (the unembedding)
    /// is streamed instead.
    private let cacheLock = NSLock()
    private var cache: [String: [Float]] = [:]
    private var cacheOrder: [String] = []
    private var cacheBytes = 0

    /// What one cached matrix may cost: the largest dense projection is
    /// `ffn.w1` at 12288 x 3072 = 37.7M floats (151 MB). 256 MB admits every
    /// dense matrix and excludes the unembedding.
    public static let matrixCacheByteLimit = 256 * 1_024 * 1_024

    /// What the WHOLE cache may cost. `physicalMemory / 4` clamped to
    /// `[1 GB, 24 GB]`: on a 128 GB machine the whole dense trunk stays
    /// decoded (20 GB of Float), on a 16 GB machine the cache is bounded and
    /// a matrix is re-decoded when it is reached again.
    public static func matrixCacheTotalByteLimit(physicalBytes: UInt64) -> Int {
        let share = Int(clamping: physicalBytes / 4)
        return min(24 * 1_024 * 1_024 * 1_024, max(1_024 * 1_024 * 1_024, share))
    }

    public static var defaultMatrixCacheTotalByteLimit: Int {
        matrixCacheTotalByteLimit(physicalBytes: ProcessInfo.processInfo.physicalMemory)
    }

    public init(
        config: NemoChonkConfig,
        catalog: NemoChonkWeightCatalog,
        shardBuffers: [UInt32: MTLBuffer]
    ) {
        self.config = config
        self.catalog = catalog
        self.shardBuffers = shardBuffers
    }

    // MARK: Locating

    private func tensor(_ name: String) throws -> NemoChonkTensorRef {
        guard let ref = catalog.tensor(name) else {
            throw NemoChonkForwardError.missingWeight(name)
        }
        return ref
    }

    /// The bytes of one tensor, as a pointer into its shard mapping.
    private func bytes(of ref: NemoChonkTensorRef) throws -> UnsafeRawPointer {
        guard let buffer = shardBuffers[ref.shardIndex] else {
            throw NemoChonkForwardError.missingWeight("\(ref.name): its shard is not mapped")
        }
        guard ref.isSupportedDType else {
            throw NemoChonkForwardError.shapeMismatch(
                "\(ref.name): dtype '\(ref.dtype)' is not one this decoder reads"
            )
        }
        let width = ref.elementWidth
        let (length, overflow) = ref.elementCount.multipliedReportingOverflow(by: width)
        guard !overflow, length > 0 else {
            throw NemoChonkForwardError.shapeMismatch(
                "\(ref.name): shape \(ref.shape) cannot describe a tensor on this machine"
            )
        }
        guard UInt64(length) <= ref.byteLength else {
            throw NemoChonkForwardError.shapeMismatch(
                "\(ref.name): shape \(ref.shape) needs \(length) bytes but the tensor declares \(ref.byteLength)"
            )
        }
        guard let start = Int(exactly: ref.byteOffset) else {
            throw NemoChonkForwardError.shapeMismatch(
                "\(ref.name): byte offset \(ref.byteOffset) does not fit this machine's Int"
            )
        }
        let (end, offsetOverflow) = start.addingReportingOverflow(length)
        guard !offsetOverflow, end <= buffer.length else {
            throw NemoChonkForwardError.shapeMismatch(
                "\(ref.name) needs \(length) bytes at \(ref.byteOffset) of a \(buffer.length)-byte shard"
            )
        }
        return UnsafeRawPointer(buffer.contents().advanced(by: start))
    }

    // MARK: Decoding

    /// Widens `count` BF16 values to Float, eight lanes at a time.
    ///
    /// BF16 is the top half of an F32, so the widen is a shift: load eight
    /// UInt16, widen to UInt32, shift left 16, bitcast. The scalar loop this
    /// replaces was the head's whole cost -- 262,144 x 3,072 values re-decoded
    /// on every token -- and the head is a third of a position.
    static func decodeBF16(_ pointer: UnsafeRawPointer, count: Int) -> [Float] {
        var output = [Float](repeating: 0, count: count)
        let source = pointer.assumingMemoryBound(to: UInt16.self)
        output.withUnsafeMutableBufferPointer { destination in
            guard let base = destination.baseAddress else { return }
            let lanes = count / 8
            // Store the widened lane group straight into the destination: the
            // lane-by-lane copy this replaces was 910 samples of a 1,138-sample
            // profile -- the vector work was there, the scalar store undid it.
            for group in 0..<lanes {
                let bits = UnsafeRawPointer(source + group * 8)
                    .loadUnaligned(as: SIMD8<UInt16>.self)
                let wide = SIMD8<UInt32>(truncatingIfNeeded: bits) &<< 16
                let values = unsafeBitCast(wide, to: SIMD8<Float>.self)
                UnsafeMutableRawPointer(base + group * 8).storeBytes(of: values, as: SIMD8<Float>.self)
            }
            var index = lanes * 8
            while index < count {
                base[index] = NemoChonkElement.bf16ToFloat(
                    pointer.loadUnaligned(fromByteOffset: index * 2, as: UInt16.self)
                )
                index += 1
            }
        }
        return output
    }

    /// Widens stored elements to Float. BF16 is a shift, F32 a load, U8 its
    /// raw code (scales).
    static func decode(_ pointer: UnsafeRawPointer, dtype: String, count: Int) -> [Float] {
        var output = [Float](repeating: 0, count: count)
        let upper = dtype.uppercased()
        if upper == "BF16" {
            return decodeBF16(pointer, count: count)
        } else if upper == "F32" {
            for index in 0..<count {
                output[index] = pointer.loadUnaligned(fromByteOffset: index * 4, as: Float.self)
            }
        } else if upper == "F16" {
            for index in 0..<count {
                let bits = pointer.loadUnaligned(fromByteOffset: index * 2, as: UInt16.self)
                output[index] = Float(Float16(bitPattern: bits))
            }
        } else if upper == "U8" {
            for index in 0..<count {
                output[index] = Float(pointer.loadUnaligned(fromByteOffset: index, as: UInt8.self))
            }
        } else {
            // Unknown dtype: the catalog's validate refuses it before a read,
            // and this returns zeros rather than reading the bytes as U8.
            return output
        }
        return output
    }

    /// The reference's load-time MXFP8 conversion: `e4m3(clamp(w / scale)) *
    /// scale`, per row and per 32-column block.
    ///
    /// `scale` is the F32 `qscale_weight` (a power of two per block). The
    /// result is the weight the reference's GEMM actually multiplies by.
    static func dequantizeMXFP8(
        weight: [Float], scales: [Float], rows: Int, columns: Int
    ) throws -> [Float] {
        let (elements, elementOverflow) = rows.multipliedReportingOverflow(by: columns)
        guard rows >= 0, columns >= 0, columns % 32 == 0, !elementOverflow,
              weight.count >= elements else {
            throw NemoChonkForwardError.shapeMismatch(
                "an MXFP8 weight is \(rows)x\(columns) with \(weight.count) values"
            )
        }
        let blocks = columns / 32
        let (scaleElements, scaleOverflow) = rows.multipliedReportingOverflow(by: blocks)
        guard !scaleOverflow, scales.count >= scaleElements else {
            throw NemoChonkForwardError.shapeMismatch(
                "an MXFP8 scale bank has \(scales.count) values, expected \(rows * blocks)"
            )
        }
        var output = [Float](repeating: 0, count: elements)
        for row in 0..<rows {
            let rowBase = row * columns
            let scaleBase = row * blocks
            for block in 0..<blocks {
                let scale = scales[scaleBase + block]
                // A scale that is zero, negative or not finite is not a power
                // of two; it used to `continue` and leave the block zeroed
                // silently, which reads as "the model has no weight here".
                guard scale.isFinite, scale > 0 else {
                    throw NemoChonkForwardError.shapeMismatch(
                        "an MXFP8 scale at row \(row) block \(block) is \(scale)"
                    )
                }
                let inv = 1 / scale
                let start = rowBase + block * 32
                for i in 0..<32 {
                    let w = weight[start + i] * inv
                    output[start + i] = NemoChonkElement.roundToE4M3(w) * scale
                }
            }
        }
        return output
    }

    // MARK: NemoChonkWeightSource

    public func shape(_ name: String) throws -> [Int] {
        try tensor(name).shape
    }

    public func vector(_ name: String) throws -> [Float] {
        let ref = try tensor(name)
        let pointer = try bytes(of: ref)
        return Self.decode(pointer, dtype: ref.dtype, count: ref.elementCount)
    }

    public func matrix(_ name: String) throws -> [Float] {
        let ref = try tensor(name)
        let cacheable = ref.elementCount <= Self.matrixCacheByteLimit / MemoryLayout<Float>.stride
        if cacheable {
            cacheLock.lock()
            let cached = cache[name]
            cacheLock.unlock()
            if let cached { return cached }
        }
        let pointer = try bytes(of: ref)
        let stored = Self.decode(pointer, dtype: ref.dtype, count: ref.elementCount)
        var decoded = stored
        // A weight with a `qscale_weight` partner is MXFP8: the reference
        // converts it at load, so the host forward must run on the quantized
        // value rather than the stored BF16.
        let scaleName = name.replacingOccurrences(of: ".weight", with: ".qscale_weight")
        if scaleName != name, let scaleRef = catalog.tensor(scaleName), ref.shape.count == 2 {
            let scalePointer = try bytes(of: scaleRef)
            let scales = Self.decode(scalePointer, dtype: scaleRef.dtype, count: scaleRef.elementCount)
            decoded = try Self.dequantizeMXFP8(
                weight: stored, scales: scales, rows: ref.shape[0], columns: ref.shape[1]
            )
        }
        if cacheable {
            cacheLock.lock()
            if cache[name] == nil {
                cache[name] = decoded
                cacheOrder.append(name)
                cacheBytes += decoded.count * MemoryLayout<Float>.stride
                let limit = Self.defaultMatrixCacheTotalByteLimit
                while cacheBytes > limit, cacheOrder.count > 1 {
                    let victim = cacheOrder.removeFirst()
                    if let dropped = cache.removeValue(forKey: victim) {
                        cacheBytes -= dropped.count * MemoryLayout<Float>.stride
                    }
                }
            }
            cacheLock.unlock()
        }
        return decoded
    }

    public func expertMatrix(_ name: String) throws -> [Float] {
        // Deliberately NOT cached: a token touches 280 routed experts (7 GB of
        // Float) and the dense trunk already fills most of the cache budget,
        // so an expert LRU would evict the dense matrices every token re-reads.
        let ref = try tensor(name)
        guard ref.shape.count == 2 else {
            throw NemoChonkForwardError.shapeMismatch("\(name) is \(ref.shape), not 2-D")
        }
        let scaleName = name + "_scale"
        let scaleRef = try tensor(scaleName)
        let rows = ref.shape[0]
        let packedColumns = ref.shape[1]
        let (logicalColumns, columnsOverflow) = packedColumns.multipliedReportingOverflow(by: 2)
        let blocks = columnsOverflow ? 0 : logicalColumns / 32
        guard rows >= 0, packedColumns >= 0, !columnsOverflow,
              logicalColumns % 32 == 0,
              scaleRef.shape == [rows, blocks] else {
            throw NemoChonkForwardError.shapeMismatch(
                "\(name) is \(ref.shape) with scale \(scaleRef.shape), expected [\(rows), \(blocks)]"
            )
        }
        let pointer = try bytes(of: ref)
        let scalePointer = try bytes(of: scaleRef)
        let (outputCount, outputOverflow) = rows.multipliedReportingOverflow(by: logicalColumns)
        guard !outputOverflow else {
            throw NemoChonkForwardError.shapeMismatch(
                "\(name) is \(ref.shape): its dequantized values do not fit in memory"
            )
        }
        var output = [Float](repeating: 0, count: outputCount)
        // The nibble table as a flat 16-entry array read through an unsafe
        // pointer: the bounds-checked `[Float]` subscript per nibble was the
        // whole cost of dequantizing an expert (101 samples of a 1,138-sample
        // profile). The values are the same 16 E2M1 codes.
        let table = NemoChonkElement.e2m1Table
        output.withUnsafeMutableBufferPointer { out in
            table.withUnsafeBufferPointer { codes in
                guard let outBase = out.baseAddress, let codeBase = codes.baseAddress else { return }
                for row in 0..<rows {
                    let rowBytes = pointer.advanced(by: row * packedColumns)
                    let rowScales = scalePointer.advanced(by: row * blocks)
                    let rowOut = row * logicalColumns
                    for block in 0..<blocks {
                        let scale = NemoChonkElement.e8m0ToFloat(
                            rowScales.loadUnaligned(fromByteOffset: block, as: UInt8.self)
                        )
                        let start = block * 32
                        let destination = outBase + rowOut + start
                        let source = rowBytes.advanced(by: start / 2)
                        for i in stride(from: 0, to: 32, by: 2) {
                            let byte = source.loadUnaligned(fromByteOffset: i / 2, as: UInt8.self)
                            destination[i] = codeBase[Int(byte & 0x0F)] * scale
                            destination[i + 1] = codeBase[Int(byte >> 4)] * scale
                        }
                    }
                }
            }
        }
        return output
    }

    /// The unembedding's logits, decoded a CHUNK of rows at a time.
    ///
    /// The unembedding is 262,144 x 3,072 BF16: 1.61 GB stored, 3.2 GB as
    /// `[Float]`, re-decoded on every token. Chunking keeps the peak at a
    /// chunk while the dot stays the reference's fp32 sum.
    public static let headChunkRows = 2048

    /// One row of `tok_embeddings.weight`, read straight from the mapping.
    public func embeddingRow(_ token: Int) throws -> [Float] {
        let ref = try tensor("tok_embeddings.weight")
        guard ref.shape.count == 2, token >= 0, token < ref.shape[0] else {
            throw NemoChonkForwardError.shapeMismatch(
                "embedding row \(token) is outside \(ref.shape)"
            )
        }
        let columns = ref.shape[1]
        let pointer = try bytes(of: ref)
        let width = ref.elementWidth
        return Self.decode(
            pointer.advanced(by: token * columns * width), dtype: ref.dtype, count: columns
        )
    }

    public func logits(_ hidden: [Float]) throws -> [Float] {
        let ref = try tensor("output.weight")
        guard ref.shape.count == 2, ref.shape[1] == hidden.count else {
            throw NemoChonkForwardError.shapeMismatch(
                "the unembedding is \(ref.shape), not [rows][\(hidden.count)]"
            )
        }
        let rows = ref.shape[0]
        let columns = ref.shape[1]
        // `cblas_sgemv` takes Int32 dimensions and the per-chunk decode count
        // is a product of them: refuse out-of-range shapes by name instead of
        // trapping at the conversion.
        guard rows >= 0, columns >= 0,
              rows <= Int(Int32.max), columns <= Int(Int32.max) else {
            throw NemoChonkForwardError.shapeMismatch(
                "the unembedding is \(ref.shape), past cblas_sgemv's Int32 dimensions"
            )
        }
        let pointer = try bytes(of: ref)
        var logits = [Float](repeating: 0, count: rows)
        var rowStart = 0
        while rowStart < rows {
            let chunk = min(Self.headChunkRows, rows - rowStart)
            let (count, countOverflow) = chunk.multipliedReportingOverflow(by: columns)
            guard !countOverflow else {
                throw NemoChonkForwardError.shapeMismatch(
                    "the unembedding's \(chunk) x \(columns) chunk does not fit"
                )
            }
            let (rowOffset, rowOffsetOverflow) = rowStart.multipliedReportingOverflow(by: columns)
            let (byteOffset, byteOffsetOverflow) = rowOffset.multipliedReportingOverflow(
                by: ref.elementWidth
            )
            guard !rowOffsetOverflow, !byteOffsetOverflow else {
                throw NemoChonkForwardError.shapeMismatch(
                    "the unembedding's row \(rowStart) offset does not fit"
                )
            }
            let decoded = Self.decode(
                pointer.advanced(by: byteOffset),
                dtype: ref.dtype, count: count
            )
            // The dot runs through BLAS for the same reason `matvec` does: the
            // head is 262,144 rows of 3,072 and a scalar dot per row was a
            // third of a position.
            decoded.withUnsafeBufferPointer { d in
                hidden.withUnsafeBufferPointer { h in
                    logits.withUnsafeMutableBufferPointer { o in
                        cblas_sgemv(
                            CblasRowMajor, CblasNoTrans,
                            Int32(chunk), Int32(columns),
                            1, d.baseAddress!, Int32(columns),
                            h.baseAddress!, 1,
                            0, o.baseAddress!.advanced(by: rowStart), 1
                        )
                    }
                }
            }
            rowStart += chunk
        }
        return logits
    }
}
