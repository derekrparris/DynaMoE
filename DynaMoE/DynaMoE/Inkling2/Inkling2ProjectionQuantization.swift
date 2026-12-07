//
//  Inkling2ProjectionQuantization.swift
//  DynaMoE
//
//  Phase 6, slice 57. The weight-only FP8 rule for the dense projections, and
//  the store the device reads them from.
//
//  Why this exists: a visit reads five BF16 projections -- the query up, the
//  key and value downs, the output up and the attention gate -- and at the
//  published widths they are 52.0 MB of BF16, read at 315-520 GB/s, which is
//  this machine's measured coalesced ceiling. No kernel form is left on them,
//  so the only lever is BYTES. An E4M3 value and one E8M0 scale per 32x32 block
//  halve them, and the device decode that pays for itself is
//  `inkling_fp8_block32_gemv_rows` (a table in threadgroup memory instead of a
//  `pow` per value): measured 1.44-1.76x over the BF16 form on the published
//  shapes.
//
//  The rule here is what the quantization means, and it is deliberately the
//  simplest one that cannot saturate:
//
//    scale = 2^ceil(log2(blockMax / 448)),  code = E4M3 nearest-even(value / scale)
//
//  The scale is a power of two, so dividing by it is exact and the only rounding
//  is the format's own. `scaleByte` and `quantize` are the ORACLE: the device
//  quantizer (`inkling_quantize_e4m3_block32`) has to produce these bytes
//  exactly, which is what `Inkling2ProjectionQuantizationTests` pins.
//

import Foundation
import Metal

// MARK: - The rule

/// E4M3 values with one E8M0 scale per 32x32 block, for the dense projections.
nonisolated public enum Inkling2ProjectionQuantization {
    /// The block is 32 rows by 32 columns, which is the scale grid the device
    /// kernels read (`scales[(row / 32) * (columns / 32) + (column / 32)]`).
    public static let blockSize = 32

    /// One block's scale byte: the smallest power of two that keeps every value
    /// in the block inside E4M3's largest finite value (448).
    ///
    /// A block whose largest magnitude cannot be carried -- zero, or so small
    /// that the exponent would fall below the format's floor -- takes the byte 0,
    /// and this store reads that byte as a scale of ZERO. See `scale(for:)`.
    public static func scaleByte(maxMagnitude: Float) -> UInt8 {
        guard maxMagnitude > 0, maxMagnitude.isFinite else { return 0 }
        let wanted = maxMagnitude / Inkling2ElementFormat.e4m3.maximumFiniteValue
        var exponent = wanted.exponent
        // `Float(sign:exponent:significand:)` rather than `powf`: a Float's
        // whole exponent range is not a range `powf` reproduces exactly.
        if Float(sign: .plus, exponent: exponent, significand: 1) < wanted { exponent += 1 }
        let biased = exponent + 127
        if biased <= 0 { return 0 }
        if biased >= 0xFE { return 0xFE }
        return UInt8(biased)
    }

    /// The scale one of this store's E8M0 bytes stands for, with byte 0 meaning
    /// a scale of ZERO rather than `2^-127`.
    ///
    /// That is the same rule the device already runs, in two places: the
    /// quantizer writes codes of 0 when its own `scaleByte == 0`, and the GEMV
    /// decodes a scale byte as `as_type<float>(byte << 23)`, which is +0.0 at
    /// byte 0. `Inkling2Element.decode(_, .e8m0)` answers `2^-127` there instead
    /// (correctly -- that is what the format means), so a host that used it made
    /// the two backends disagree on exactly the blocks `scaleByte` can answer 0
    /// for: a block whose maximum is a subnormal magnitude has nonzero
    /// magnitudes, gets a scale byte of 0 by the exponent floor, and came out as
    /// real numbers on the host and as an all-zero projection on the device.
    /// The difference is a whole block, not a rounding step.
    public static func scale(for byte: UInt8) -> Float {
        // One copy of the rule, on `Inkling2Element`, so the dense store and the
        // packed expert matrix cannot answer a stored scale byte two ways.
        Inkling2Element.decodeScale(byte, as: .e8m0)
    }

    /// A matrix quantized block by block.
    public struct Quantized: Sendable, Equatable {
        public let rows: Int
        public let columns: Int
        /// One E4M3 code per element, row-major.
        public let codes: [UInt8]
        /// One E8M0 scale per 32x32 block, row-block major.
        public let scales: [UInt8]

        public init(rows: Int, columns: Int, codes: [UInt8], scales: [UInt8]) {
            self.rows = rows
            self.columns = columns
            self.codes = codes
            self.scales = scales
        }
    }

    /// The host rule, element by element: the oracle the device kernel is
    /// pinned against, and what a test reads a small matrix back from.
    ///
    /// It is deliberately NOT the load path -- a matrix of this model's 624M
    /// values through `Inkling2Element.encodeE4M3`'s exhaustive search would
    /// take minutes -- which is why the load runs the same rule as a kernel.
    public static func quantize(_ values: [Float], rows: Int, columns: Int) -> Quantized {
        precondition(values.count == rows * columns, "the matrix and its shape disagree")
        precondition(rows % blockSize == 0 && columns % blockSize == 0, "a block must be whole")
        let rowBlocks = rows / blockSize
        let columnBlocks = columns / blockSize
        var codes = [UInt8](repeating: 0, count: values.count)
        var scales = [UInt8](repeating: 0, count: rowBlocks * columnBlocks)
        for rowBlock in 0..<rowBlocks {
            for columnBlock in 0..<columnBlocks {
                var magnitude: Float = 0
                for row in 0..<blockSize {
                    let base = (rowBlock * blockSize + row) * columns + columnBlock * blockSize
                    for column in 0..<blockSize {
                        magnitude = max(magnitude, abs(values[base + column]))
                    }
                }
                let byte = scaleByte(maxMagnitude: magnitude)
                scales[rowBlock * columnBlocks + columnBlock] = byte
                let scale = scale(for: byte)
                for row in 0..<blockSize {
                    let base = (rowBlock * blockSize + row) * columns + columnBlock * blockSize
                    for column in 0..<blockSize {
                        codes[base + column] = scale > 0
                            ? Inkling2Element.encodeE4M3(values[base + column] / scale)
                            : 0
                    }
                }
            }
        }
        return Quantized(rows: rows, columns: columns, codes: codes, scales: scales)
    }

    /// The values the kernels compute with, for a host reference.
    public static func dequantized(_ quantized: Quantized) -> [Float] {
        let columnBlocks = quantized.columns / blockSize
        var values = [Float](repeating: 0, count: quantized.codes.count)
        for row in 0..<quantized.rows {
            let scaleRow = (row / blockSize) * columnBlocks
            for column in 0..<quantized.columns {
                let at = row * quantized.columns + column
                let scale = scale(for: quantized.scales[scaleRow + column / blockSize])
                values[at] = Inkling2Element.decode(quantized.codes[at], as: .e4m3) * scale
            }
        }
        return values
    }
}

// MARK: - The device store

/// The five dense projections, quantized once at load and read by every visit.
///
/// One buffer for the codes and one for the scales, with every entry 16-byte
/// aligned: the kernels read the codes as `uchar4`, and a vector load on this
/// hardware has to be naturally aligned (a misaligned row reads garbage rather
/// than failing, which is the defect `DenseRepacker` exists to avoid).
nonisolated public final class Inkling2QuantizedProjections {
    /// The roles a visit reads in full and the store quantizes. The router is
    /// deliberately absent: it is 1% of the bytes and it decides WHICH experts
    /// run, so its 128 rows stay BF16 rather than perturbing the routing.
    public static let roles: [Inkling2TensorRole] = [
        .attnWqDu, .attnWkDv, .attnWvDv, .attnWoUd, .attnGate,
    ]

    /// The key the head's entry is stored under.
    ///
    /// The unembedding has no layer, and the store's keys are
    /// `role|layer` integers, so a sentinel keeps one map rather than a second
    /// lookup path. It cannot collide with a real layer: those are `0 ..<` the
    /// config's depth.
    public static let headLayer = -1

    public let codes: MTLBuffer
    public let scales: MTLBuffer
    /// Bytes the store holds, codes and scales together.
    public let bytes: Int
    /// Seconds the load's quantization took, for the plan's log line.
    public let seconds: Double
    /// The checksum of the host pass that faulted the source pages in, so the
    /// loads cannot be eliminated as dead (the same reason
    /// `Inkling2MetalForward.touchedChecksum` exists).
    public let touchChecksum: UInt8

    private struct Entry {
        let weightOffset: UInt64
        let scaleOffset: UInt64
        let rows: Int
        let columns: Int
    }

    private let entries: [String: Entry]

    private static func key(_ role: Inkling2TensorRole, _ layer: Int) -> String {
        "\(role.rawValue)|\(layer)"
    }

    /// One projection's codes, scales and shape, for `gemm`'s branch.
    public func entry(
        _ role: Inkling2TensorRole, layer: Int
    ) -> (weightOffset: UInt64, scaleOffset: UInt64, rows: Int, columns: Int)? {
        guard let entry = entries[Self.key(role, layer)] else { return nil }
        return (entry.weightOffset, entry.scaleOffset, entry.rows, entry.columns)
    }

    /// Whether a machine can hold the store BESIDE everything else the plan
    /// already claims. A 16 GB floor is the same one the arena's wiring policy
    /// uses: this is memory the model does not need in order to run at all, so
    /// it may not crowd out the KV cache or the expert set.
    public static func affords(bytes: Int, physicalBytes: UInt64) -> Bool {
        UInt64(max(0, bytes)) + (16 << 30) <= physicalBytes
    }

    /// One matrix the store quantizes: where its BF16 bytes live, and its shape.
    public struct Source {
        public let role: Inkling2TensorRole
        public let layer: Int
        public let buffer: MTLBuffer
        /// Bytes into `buffer`. A tensor's offset inside a shard is not
        /// 16-byte aligned, so it travels as a `constant`.
        public let offset: UInt64
        public let rows: Int
        public let columns: Int

        public init(
            role: Inkling2TensorRole, layer: Int, buffer: MTLBuffer, offset: UInt64,
            rows: Int, columns: Int
        ) {
            self.role = role
            self.layer = layer
            self.buffer = buffer
            self.offset = offset
            self.rows = rows
            self.columns = columns
        }
    }

    /// Every role and layer this checkpoint publishes, as a quantizable source,
    /// plus the unembedding when the head reads the store.
    ///
    /// Fail-closed on the dtype and the shape: the store reads BF16 and the
    /// scale grid is 32x32, so a matrix that is not a whole number of blocks
    /// cannot be represented (and a FP16 source would be widened by the BF16
    /// path's bit shift, which is `#103`'s defect).
    ///
    /// The head is the single largest BF16 read of a decoded position -- 921.9
    /// MB of a table read in FULL once per token -- and slice 62 priced its
    /// quantized form at half the bytes and 0.74 ms. It also REFUSED it: the
    /// FP8 head moves one greedy token of 1,032 at a position decided by 0.004,
    /// so `Inkling2MetalForward.quantizesHead` ships off and the store does not
    /// carry 464 MB nothing reads. The parameter exists so a measurement can ask
    /// for the entry anyway; production takes the seam's answer.
    public static func sources(
        weights: Inkling2DeviceWeights, config: Inkling2Config,
        includesHead: Bool = Inkling2MetalForward.quantizesHead
    ) throws -> [Source] {
        var sources: [Source] = []
        for role in roles {
            for layer in 0..<config.numHiddenLayers {
                sources.append(try source(
                    role, layer: layer, key: layer, weights: weights
                ))
            }
        }
        if includesHead {
            sources.append(try source(
                .lmHead, layer: nil, key: headLayer, weights: weights
            ))
        }
        return sources
    }

    /// One source, with the store's two gates. `key` is the layer the entry is
    /// filed under; `layer` is what the catalog is asked for, which is nil for
    /// the head.
    private static func source(
        _ role: Inkling2TensorRole, layer: Int?, key: Int, weights: Inkling2DeviceWeights
    ) throws -> Source {
        let named = "\(role.rawValue) layer \(layer.map(String.init) ?? "-")"
        let dtype = try weights.dtype(role, layer: layer).uppercased()
        guard dtype.contains("BF16") else {
            throw Inkling2ForwardError.unsupported(
                "\(named) is \(dtype), and the FP8 store quantizes BF16"
            )
        }
        let shape = try weights.shape(role, layer: layer)
        guard shape.count == 2, shape[0] > 0, shape[1] > 0,
              shape[0] % 32 == 0, shape[1] % 32 == 0 else {
            throw Inkling2ForwardError.shapeMismatch(
                "\(named) is \(shape), which is not a whole number of 32x32 blocks"
            )
        }
        // The kernel reads each dimension as a 32-bit value, so a header past
        // either bound is refused here rather than trapping at the dispatch.
        guard UInt32(exactly: shape[0]) != nil, UInt32(exactly: shape[1]) != nil else {
            throw Inkling2ForwardError.shapeMismatch(
                "\(named) is \(shape), whose dimensions do not fit the kernel's 32-bit dispatch"
            )
        }
        let (buffer, offset) = try weights.tensor(role, layer: layer)
        return Source(
            role: role, layer: key, buffer: buffer, offset: offset,
            rows: shape[0], columns: shape[1]
        )
    }

    /// `rows x columns` as a `UInt64`, or nil when either dimension is negative
    /// or the product does not fit.
    static func elementCount(rows: Int, columns: Int) -> UInt64? {
        guard let rowCount = UInt64(exactly: rows),
              let columnCount = UInt64(exactly: columns) else { return nil }
        let (elements, overflow) = rowCount.multipliedReportingOverflow(by: columnCount)
        return overflow ? nil : elements
    }

    /// The 16-byte-aligned size of one entry, or nil when it does not fit.
    static func alignedBytes(_ bytes: UInt64) -> UInt64? {
        let (padded, overflow) = bytes.addingReportingOverflow(15)
        guard !overflow else { return nil }
        return padded & ~UInt64(15)
    }

    /// The bytes `quantize` will allocate, without building anything: the
    /// memory gate has to decide BEFORE the allocation, and it is the store's
    /// own layout arithmetic.
    ///
    /// Answers `Int.max` when a source's shape does not fit the layout: the
    /// gate then refuses the store, and `quantize` names the entry when it runs.
    public static func expectedBytes(_ sources: [Source]) -> Int {
        var codes: UInt64 = 0
        var scales: UInt64 = 0
        for source in sources {
            guard let elements = elementCount(rows: source.rows, columns: source.columns),
                  let scaleEntries = elementCount(
                      rows: source.rows / 32, columns: source.columns / 32
                  ),
                  let paddedCodes = alignedBytes(elements),
                  let paddedScales = alignedBytes(scaleEntries),
                  case let (nextCodes, codeOverflow) = codes.addingReportingOverflow(paddedCodes),
                  case let (nextScales, scaleOverflow) = scales.addingReportingOverflow(paddedScales),
                  !codeOverflow, !scaleOverflow else {
                return Int.max
            }
            codes = nextCodes
            scales = nextScales
        }
        guard case let (total, totalOverflow) = codes.addingReportingOverflow(scales),
              !totalOverflow, let answer = Int(exactly: total) else {
            return Int.max
        }
        return answer
    }

    /// Quantizes every source, once, with one command buffer.
    public static func quantize(
        _ sources: [Source],
        device: MTLDevice,
        queue: MTLCommandQueue,
        library: MTLLibrary
    ) throws -> Inkling2QuantizedProjections {
        let started = CFAbsoluteTimeGetCurrent()
        guard let function = library.makeFunction(name: "inkling_quantize_e4m3_block32") else {
            throw Inkling2ForwardError.unsupported("no pipeline for 'inkling_quantize_e4m3_block32'")
        }
        let pipeline = try device.makeComputePipelineState(function: function)
        let planned = sources

        // Fault the source pages in on the HOST first. The GPU reads these
        // bytes through the shard mmap, and that fault path is an order of
        // magnitude slower than a resident read: without this pass the load's
        // quantization was 1,832 ms for 1.26 GB, i.e. 700 MB/s, which is the
        // fault path and not the kernel (the same reading `#19` pinned the
        // DeepSeek dense backbone for).
        var checksum: UInt8 = 0
        for source in planned {
            guard let elements = Self.elementCount(rows: source.rows, columns: source.columns),
                  case let (bytes, overflow) = elements.multipliedReportingOverflow(by: 2),
                  !overflow else {
                throw Inkling2ForwardError.shapeMismatch(
                    "\(source.role.rawValue) layer \(source.layer) is "
                        + "\(source.rows)x\(source.columns), past what a byte count can hold"
                )
            }
            checksum &+= Inkling2MetalForward.touch(
                source.buffer, offset: source.offset, bytes: bytes
            )
        }

        // The layout: codes then scales, each entry 16-byte aligned.
        var codeOffsets: [UInt64] = []
        var scaleOffsets: [UInt64] = []
        var codeBytes: UInt64 = 0
        var scaleBytes: UInt64 = 0
        for entry in planned {
            guard let elements = Self.elementCount(rows: entry.rows, columns: entry.columns),
                  let scaleEntries = Self.elementCount(
                      rows: entry.rows / 32, columns: entry.columns / 32
                  ),
                  let paddedCodes = Self.alignedBytes(elements),
                  let paddedScales = Self.alignedBytes(scaleEntries),
                  case let (nextCodes, codeOverflow) = codeBytes.addingReportingOverflow(paddedCodes),
                  case let (nextScales, scaleOverflow) = scaleBytes.addingReportingOverflow(paddedScales),
                  !codeOverflow, !scaleOverflow else {
                throw Inkling2ForwardError.unsupported(
                    "the FP8 store cannot lay out \(entry.role.rawValue) layer \(entry.layer): "
                        + "\(entry.rows)x\(entry.columns) does not fit"
                )
            }
            codeOffsets.append(codeBytes)
            codeBytes = nextCodes
            scaleOffsets.append(scaleBytes)
            scaleBytes = nextScales
        }
        guard codeBytes < UInt64(device.maxBufferLength), scaleBytes < UInt64(device.maxBufferLength),
              let codeLength = Int(exactly: codeBytes), let scaleLength = Int(exactly: scaleBytes),
              case let (totalBytes, totalOverflow) = codeBytes.addingReportingOverflow(scaleBytes),
              !totalOverflow, let storeBytes = Int(exactly: totalBytes) else {
            throw Inkling2ForwardError.unsupported(
                "the FP8 store wants \(codeBytes) + \(scaleBytes) bytes, past this device's limit"
            )
        }
        guard let codes = device.makeBuffer(length: codeLength, options: .storageModeShared),
              let scales = device.makeBuffer(length: scaleLength, options: .storageModeShared)
        else {
            throw Inkling2ForwardError.unsupported("could not allocate the FP8 projection store")
        }

        guard let commandBuffer = queue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw Inkling2ForwardError.unsupported("could not make a command buffer")
        }
        var encoded = false
        defer { if !encoded { encoder.endEncoding() } }
        var arena: Inkling2ScalarArena? = Inkling2ScalarArena(device: device)
        for (index, entry) in planned.enumerated() {
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(entry.buffer, offset: 0, index: 0)
            encoder.setBuffer(codes, offset: 0, index: 1)
            encoder.setBuffer(scales, offset: 0, index: 2)
            arena?.bind(entry.offset, to: encoder, index: 3)
            arena?.bind(codeOffsets[index], to: encoder, index: 4)
            arena?.bind(scaleOffsets[index], to: encoder, index: 5)
            guard let rows = UInt32(exactly: entry.rows),
                  let columns = UInt32(exactly: entry.columns),
                  case let (blocks, blocksOverflow) = (entry.rows / 32)
                    .multipliedReportingOverflow(by: entry.columns / 32),
                  !blocksOverflow else {
                throw Inkling2ForwardError.unsupported(
                    "\(entry.role.rawValue) layer \(entry.layer) is "
                        + "\(entry.rows)x\(entry.columns), past the kernel's dispatch limits"
                )
            }
            arena?.bind(rows, to: encoder, index: 6)
            arena?.bind(columns, to: encoder, index: 7)
            encoder.setThreadgroupMemoryLength(32 * MemoryLayout<Float>.stride, index: 0)
            encoder.dispatchThreadgroups(
                MTLSize(width: blocks, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }
        encoder.endEncoding()
        encoded = true
        arena = nil
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if let error = commandBuffer.error { throw error }

        var entries: [String: Entry] = [:]
        for (index, entry) in planned.enumerated() {
            entries[Self.key(entry.role, entry.layer)] = Entry(
                weightOffset: codeOffsets[index], scaleOffset: scaleOffsets[index],
                rows: entry.rows, columns: entry.columns
            )
        }
        return Inkling2QuantizedProjections(
            codes: codes, scales: scales, bytes: storeBytes,
            seconds: CFAbsoluteTimeGetCurrent() - started,
            touchChecksum: checksum, entries: entries
        )
    }

    private init(codes: MTLBuffer, scales: MTLBuffer, bytes: Int, seconds: Double,
                 touchChecksum: UInt8, entries: [String: Entry]) {
        self.codes = codes
        self.scales = scales
        self.bytes = bytes
        self.seconds = seconds
        self.touchChecksum = touchChecksum
        self.entries = entries
    }

    /// The production entry point: every role this checkpoint publishes, and the
    /// head only when `Inkling2MetalForward.quantizesHead` says the dispatch
    /// will read it.
    public static func build(
        device: MTLDevice,
        queue: MTLCommandQueue,
        library: MTLLibrary,
        weights: Inkling2DeviceWeights,
        config: Inkling2Config,
        includesHead: Bool = Inkling2MetalForward.quantizesHead
    ) throws -> Inkling2QuantizedProjections {
        try quantize(
            try sources(weights: weights, config: config, includesHead: includesHead),
            device: device, queue: queue, library: library
        )
    }
}
