//
//  NemoChonkMetalForward.swift
//  DynaMoE
//
//  The device executor for Mistral 5 Nano (NemoChonk): the same 40-block graph
//  `NemoChonkForward.swift` runs on the host, bound to the Metal kernels.
//
//  It is a translation, not a second design. The stage order, the rounding
//  points and the selection rules all come from the host graph, so a
//  disagreement between the two is a kernel bug rather than two graphs that
//  drifted:
//
//    * the wide-residual read rounds its factor and its mix to BF16 before the
//      RMSNorm and rounds the norm's output (`nemo_wide_residual_read`),
//    * the write rounds the RESULT only (`nemo_wide_residual_write`),
//    * the GDP mixer's convolution is over `[q|k|v]` with a width-4 filter and
//      a SiLU, then three Householder steps per token, then a gated RMSNorm,
//    * the sparse block's indexer scores every causal position and the top-k
//      is selected on the HOST (the same sort the host graph uses, so a tie
//      picks the lower index), then the attention runs over those rows only,
//    * the MoE router's top-k is selected on the HOST for the same reason, and
//      because resolving an expert's bank to a (buffer, offset) pair is a host
//      decision,
//    * the clamped squared ReLU rounds at the OUTPUT.
//
//  Two things are host-side by design:
//
//    * the indexer's top-k and the router's top-k, because both decide which
//      bytes a kernel reads next,
//    * the logits readback (the caller samples on the host).
//
//  Weights are read from the shard mappings the engine already holds. A tensor
//  with a `qscale_weight` partner is converted ONCE at load, exactly as the
//  reference does (`e4m3(clamp(w / scale)) * scale`), into a BF16 buffer the
//  same size as the stored one: the converted value is BF16-exact because E4M3
//  has three mantissa bits and the scale is a power of two.
//
//  The routed experts are read straight from the shard mappings in this file.
//  The expert arena (`NemoChonkExpertArena`) is the residency layer on top and
//  is installed separately; without it the graph still runs, just from the
//  mmap.
//

import Foundation
import Metal

// MARK: - Errors

nonisolated public enum NemoChonkMetalError: Error, Equatable, CustomStringConvertible {
    case noDevice
    case noLibrary
    case missingPipeline(String)
    case missingTensor(String)
    case allocationFailed(String)
    case unsupported(String)

    public var description: String {
        switch self {
        case .noDevice:
            return "NemoChonk device graph: no Metal device"
        case .noLibrary:
            return "NemoChonk device graph: the shader library did not load"
        case .missingPipeline(let name):
            return "NemoChonk device graph: no pipeline for '\(name)'"
        case .missingTensor(let name):
            return "NemoChonk device graph: missing tensor '\(name)'"
        case .allocationFailed(let detail):
            return "NemoChonk device graph: allocation failed for \(detail)"
        case .unsupported(let detail):
            return "NemoChonk device graph cannot run: \(detail)"
        }
    }
}

// MARK: - Kernel names

/// Every kernel the executor binds, by name. A test checks this list against
/// the library, so a renamed shader is a failure here rather than a dispatch
/// that throws at the first token.
nonisolated public enum NemoChonkKernels {
    public static let mxfp8Dequantize = "nemo_mxfp8_dequantize"
    public static let embeddingSeed = "nemo_embedding_seed"
    public static let wideResidualRead = "nemo_wide_residual_read"
    public static let wideResidualWrite = "nemo_wide_residual_write"
    public static let gdpConvSilu = "nemo_gdp_conv_silu"
    /// The GDP width-4 causal convolution over a whole block of positions, one
    /// thread per channel walking the slots in order: the per-position form
    /// was 24,576 launches over a 256-position prefill.
    public static let gdpConvSiluSlots = "nemo_gdp_conv_silu_slots"
    public static let gdpGates = "nemo_gdp_gates"
    public static let l2Normalize = "nemo_l2_normalize"
    public static let gdpHouseholder = "nemo_gdp_householder"
    /// The Householder delta rule over a whole block of positions, one thread
    /// per (head, row) walking the block's slots in order: the per-position
    /// form was 8,192 launches and 588 ms of a 2.40 s wall.
    public static let gdpHouseholderSlots = "nemo_gdp_householder_slots"
    /// The same kernel with the row state read and written as `float4`: the
    /// same summation order (bit-identical) and 2.82x faster isolated.
    public static let gdpHouseholderSlotsVec4 = "nemo_gdp_householder_slots_vec4"
    /// The same kernel with the 128-wide row state held in registers across
    /// every slot (guarded on the host to `qkDim == 128`): bit-identical and
    /// 1.248x faster isolated than the float4 form.
    public static let gdpHouseholderSlotsVec4Registers =
        "nemo_gdp_householder_slots_vec4_registers"
    public static let gdpGatedNorm = "nemo_gdp_gated_norm"
    /// The GDP's gated RMSNorm over `slots` positions in one dispatch, one
    /// threadgroup per (position, head): the per-position form was 8,192
    /// launches over a 256-position prefill.
    public static let gdpGatedNormSlots = "nemo_gdp_gated_norm_slots"
    public static let layerNorm = "nemo_layer_norm"
    /// LayerNorm with bias over `slots` positions in one dispatch, one
    /// threadgroup per slot: the indexer's two norms ran once per position.
    public static let layerNormSlots = "nemo_layer_norm_slots"
    public static let rmsNorm = "nemo_rms_norm"
    /// The RMSNorm over `slots` vectors in one dispatch, one threadgroup per
    /// position: the routed norm ran once per position.
    public static let rmsNormSlots = "nemo_rms_norm_slots"
    public static let clampedRelu2 = "nemo_clamped_relu2"
    /// The clamped squared ReLU over `slots` vectors in one dispatch: the
    /// shared expert and the dense FFN each apply it once per position.
    public static let clampedRelu2Slots = "nemo_clamped_relu2_slots"
    public static let indexerScores = "nemo_indexer_scores"
    public static let sparseAttentionScores = "nemo_sparse_attention_scores"
    public static let softmaxRows = "nemo_softmax_rows"
    public static let sparseAttentionValues = "nemo_sparse_attention_values"
    /// The coalesced form: one threadgroup per (head, dim), lanes striding the
    /// selected rows. The one-thread form gives a thread a whole (head, dim)
    /// output -- 4,096 threads each looping over 2,048 selected rows -- and
    /// measured 186 GB/s against 550 for a coalesced GEMV.
    public static let sparseAttentionValuesRows = "nemo_sparse_attention_values_rows"
    public static let storeRow = "nemo_store_row"
    /// `slots` rows copied in one dispatch: the sparse block writes three
    /// cache rows per position (K, V, the indexer's K), which was 13,312
    /// dispatches over a 256-position prefill.
    public static let storeRows = "nemo_store_rows"
    public static let moeRouter = "nemo_moe_router"
    /// The MoE router over a whole block of positions, one threadgroup per
    /// slot: the per-position form was 7,168 launches over a 256-position
    /// prefill, each one two warps on a 40-core GPU.
    public static let moeRouterSlots = "nemo_moe_router_slots"
    public static let mxfp4Gemv = "nemo_mxfp4_gemv"
    public static let mxfp4DownAccumulate = "nemo_mxfp4_down_accumulate"
    /// The coalesced forms of the two above: one threadgroup per output row,
    /// lanes striding the blocks. The one-thread forms dispatch `outDim`
    /// threads (768 for an expert's w2), which is three threadgroups on a
    /// 40-core GPU; these are what the graph runs.
    public static let mxfp4GemvRows = "nemo_mxfp4_gemv_rows"
    public static let mxfp4DownAccumulateRows = "nemo_mxfp4_down_accumulate_rows"
    /// The weight-stationary block forms: one threadgroup per output row,
    /// streaming the expert's weight row ONCE for every position in the block
    /// that routes to it. A block of eight shares 41.3% of its (block, expert)
    /// pairs.
    ///
    /// One kernel per slot count, 1...8, because the runtime-`slotCount` form
    /// is SLOWER than the per-position kernel at one slot (0.68x): the eight
    /// guards sit in the inner loop and the accumulator array does not stay in
    /// registers. With the count a template parameter the guards vanish and
    /// the weight load hoists out of the slot loop, which is 1.19-1.48x (w1)
    /// and 0.99-1.58x (w2) over `mxfp4GemvRows` for slot counts 1...8 on a
    /// HOT expert.
    ///
    /// In situ the win is 1.016x of the blocked prefill, not the 1.19-1.48x
    /// the isolated kernel shows: the per-position kernel's re-reads of the
    /// same expert are L2 hits (1.14x a cold read, measured), so the slot
    /// kernel saves dispatch count (401,281 -> 341,215) and almost no DRAM.
    /// See `testTheSlotExpertScheduleAgainstThePerPositionOne`.
    public static func mxfp4GemvSlots(_ slotCount: Int) -> String {
        "nemo_mxfp4_gemv_slots_\(slotCount)"
    }
    public static func mxfp4DownAccumulateSlots(_ slotCount: Int) -> String {
        "nemo_mxfp4_down_accumulate_slots_\(slotCount)"
    }
    /// Every slot-count variant, for the library check.
    public static let mxfp4SlotKernels: [String] = (1...8).flatMap {
        [mxfp4GemvSlots($0), mxfp4DownAccumulateSlots($0)]
    }
    /// The grouped forms: one dispatch per slot count S covers every expert
    /// group of the block that has that S. The per-group form dispatches w1
    /// and w2 once per group -- 47 groups a block of eight, ~84,000 dispatches
    /// over a 256-position prefill -- and a launch costs ~3.6 us (w1) / ~5.3
    /// us (w2) of GPU window against 0.63 us of host encode time.
    ///
    /// The grouped kernels write a PER-GROUP activation row and a PER-GROUP
    /// down partial, and `mxfp4GroupReduce` sums the partials into the slot's
    /// accumulator: a position's slot appears in 10 groups, so a shared row
    /// would race across the buckets of one dispatch.
    public static func mxfp4GemvGroupsRelu2(_ slotCount: Int) -> String {
        "nemo_mxfp4_gemv_groups_relu2_\(slotCount)"
    }
    public static func mxfp4DownGroups(_ slotCount: Int) -> String {
        "nemo_mxfp4_down_groups_\(slotCount)"
    }
    public static let mxfp4GroupReduce = "nemo_mxfp4_group_reduce"
    public static let mxfp4GroupKernels: [String] = (1...8).flatMap {
        [mxfp4GemvGroupsRelu2($0), mxfp4DownGroups($0)]
    } + [mxfp4GroupReduce]
    public static let vectorAdd = "nemo_vector_add"
    /// `slots` vectors added in one dispatch: the MoE block folds the shared
    /// expert into the routed output once per position, 7,168 dispatches over
    /// a 256-position prefill.
    public static let vectorAddSlots = "nemo_vector_add_slots"
    public static let clear = "nemo_clear"
    /// `slots` vectors zeroed in one dispatch: the MoE block zeroes the routed
    /// accumulator once per position, 7,168 dispatches over a 256-position
    /// prefill.
    public static let clearSlots = "nemo_clear_slots"
    /// Reused from the shared library: the BF16 dot product, in the
    /// threadgroup-per-row form and the one-thread-per-row form.
    public static let bf16GemvRows = "bf16_gemv_rows"
    public static let bf16Gemv = "bf16_gemv"
    /// The weight-stationary block form: one threadgroup per output row,
    /// streaming the row ONCE for eight positions. This is what the prefill
    /// block runs, and it is the difference between reading a 3,072-wide
    /// projection once per position and once per eight positions.
    public static let bf16GemvRows8 = "nemo_bf16_gemv_rows8"
    /// Two output rows per threadgroup: the same arithmetic as
    /// `nemo_bf16_gemv_rows8` with the eight input loads hoisted over two
    /// rows' multiply-adds, so the input traffic is halved. Bit-identical.
    public static let bf16GemvRows8Pair = "nemo_bf16_gemv_rows8_x2"

    public static let all: [String] = [
        mxfp8Dequantize, embeddingSeed, wideResidualRead, wideResidualWrite,
        gdpConvSilu, gdpConvSiluSlots, gdpGates, l2Normalize, gdpHouseholder,
        gdpHouseholderSlots, gdpHouseholderSlotsVec4, gdpHouseholderSlotsVec4Registers,
        gdpGatedNorm,
        gdpGatedNormSlots,
        layerNorm, layerNormSlots, rmsNorm, rmsNormSlots, clampedRelu2, clampedRelu2Slots,
        indexerScores, sparseAttentionScores,
        softmaxRows, sparseAttentionValues, sparseAttentionValuesRows, storeRow, storeRows,
        moeRouter, moeRouterSlots, mxfp4Gemv,
        mxfp4DownAccumulate, mxfp4GemvRows, mxfp4DownAccumulateRows,
        mxfp4GemvSlots(1), mxfp4GemvSlots(2), mxfp4GemvSlots(3), mxfp4GemvSlots(4),
        mxfp4GemvSlots(5), mxfp4GemvSlots(6), mxfp4GemvSlots(7), mxfp4GemvSlots(8),
        mxfp4DownAccumulateSlots(1), mxfp4DownAccumulateSlots(2),
        mxfp4DownAccumulateSlots(3), mxfp4DownAccumulateSlots(4),
        mxfp4DownAccumulateSlots(5), mxfp4DownAccumulateSlots(6),
        mxfp4DownAccumulateSlots(7), mxfp4DownAccumulateSlots(8),
        mxfp4GemvGroupsRelu2(1), mxfp4GemvGroupsRelu2(2), mxfp4GemvGroupsRelu2(3),
        mxfp4GemvGroupsRelu2(4), mxfp4GemvGroupsRelu2(5), mxfp4GemvGroupsRelu2(6),
        mxfp4GemvGroupsRelu2(7), mxfp4GemvGroupsRelu2(8),
        mxfp4DownGroups(1), mxfp4DownGroups(2), mxfp4DownGroups(3), mxfp4DownGroups(4),
        mxfp4DownGroups(5), mxfp4DownGroups(6), mxfp4DownGroups(7), mxfp4DownGroups(8),
        mxfp4GroupReduce,
        vectorAdd, vectorAddSlots, clear, clearSlots,
        bf16GemvRows, bf16Gemv, bf16GemvRows8, bf16GemvRows8Pair,
    ]
}

// MARK: - Device weights

/// One routed expert's packed MXFP4 bank, as a kernel addresses it.
///
/// `@unchecked Sendable` because `MTLBuffer` is not marked `Sendable` but is
/// an immutable reference here: the two buffers are bound read-only by the
/// graph on its one in-order command queue, and no code mutates them.
nonisolated public struct NemoChonkExpertBank: @unchecked Sendable {
    public let weight: MTLBuffer
    public let weightOffset: UInt64
    public let scale: MTLBuffer
    public let scaleOffset: UInt64
    public let rows: Int
    public let columns: Int
}

/// The checkpoint's tensors as kernels bind them.
///
/// A tensor with a `qscale_weight` partner is converted ONCE, at first use, to
/// the BF16 value the reference's load-time conversion produces:
/// `e4m3(clamp(w / scale)) * scale`. The converted value is BF16-exact (E4M3
/// has three mantissa bits and the scale is a power of two), so the converted
/// buffer is the same 2 bytes per element the stored BF16 took and the GEMV
/// reads it with the same kernel.
///
/// Everything else is bound straight from the shard mapping the engine already
/// holds: no copy, no second allocation.
nonisolated public final class NemoChonkDeviceWeights: @unchecked Sendable {
    public let config: NemoChonkConfig
    public let catalog: NemoChonkWeightCatalog
    public let device: MTLDevice
    /// Where each mapped shard's buffer starts inside its file, when the
    /// summary was segmented (`InferenceEngine.shardFileOrigins`). The device
    /// graph addresses the SEGMENT buffers directly (its offsets stay
    /// segment-relative); the arena's `pread` addresses the file and needs this
    /// added back to a catalog offset.
    public let shardFileOrigins: [UInt32: UInt64]
    private let shardBuffers: [UInt32: MTLBuffer]
    private let commandQueue: MTLCommandQueue
    private let dequantPipeline: MTLComputePipelineState
    private let lock = NSLock()
    private var converted: [String: MTLBuffer] = [:]
    /// Names whose conversion is running right now, and a condition the other
    /// callers wait on: two threads converting the same weight would both
    /// allocate and both write `converted`, and the loser's buffer would be
    /// dropped while its command buffer is still running.
    private var converting: Set<String> = []
    private let conversionCondition = NSCondition()

    public init(
        config: NemoChonkConfig,
        catalog: NemoChonkWeightCatalog,
        shardBuffers: [UInt32: MTLBuffer],
        device: MTLDevice,
        commandQueue: MTLCommandQueue,
        library: MTLLibrary,
        shardFileOrigins: [UInt32: UInt64] = [:]
    ) throws {
        guard let function = library.makeFunction(name: NemoChonkKernels.mxfp8Dequantize) else {
            throw NemoChonkMetalError.missingPipeline(NemoChonkKernels.mxfp8Dequantize)
        }
        self.config = config
        self.catalog = catalog
        self.device = device
        self.shardFileOrigins = shardFileOrigins
        self.shardBuffers = shardBuffers
        self.commandQueue = commandQueue
        self.dequantPipeline = try device.makeComputePipelineState(function: function)
    }

    /// The buffer and byte offset a kernel binds for `name`.
    ///
    /// A weight with a `qscale_weight` partner answers its CONVERTED buffer at
    /// offset 0; everything else answers its shard mapping at its own offset.
    ///
    /// Every answer is RANGE-CHECKED against the buffer it names: the offset
    /// and length come from a downloaded shard header, and a kernel that reads
    /// past the end of a mapped buffer is a GPU fault (or a plausible number
    /// from the next allocation) rather than an error. `NemoChonkPreflight`
    /// refuses a truncated shard by name before either executor is built; this
    /// is the second half, for a tensor whose own header disagrees with the
    /// shard it lives in.
    public func tensor(_ name: String) throws -> (buffer: MTLBuffer, offset: UInt64) {
        guard let ref = catalog.tensor(name) else {
            throw NemoChonkMetalError.missingTensor(name)
        }
        let scaleName = name.replacingOccurrences(of: ".weight", with: ".qscale_weight")
        if scaleName != name, catalog.tensor(scaleName) != nil, ref.shape.count == 2 {
            return (try convertedBuffer(name, ref: ref, scaleName: scaleName), 0)
        }
        guard let buffer = shardBuffers[ref.shardIndex] else {
            throw NemoChonkMetalError.missingTensor("\(name): its shard is not mapped")
        }
        try Self.checkRange(name, offset: ref.byteOffset, length: ref.byteLength, in: buffer)
        return (buffer, ref.byteOffset)
    }

    /// Refuses an MXFP8 scale bank holding a non-positive or non-finite scale.
    ///
    /// `nemo_mxfp8_dequantize` writes 0 for `s <= 0` (and for NaN, since
    /// `s > 0` is false); `NemoChonkSnapshotWeights.dequantizeMXFP8` throws
    /// on the same value. Reading the bank once per weight (it is converted
    /// once, then cached) keeps the device path from silently producing zeros
    /// where the host reference refuses.
    static func validateMXFP8Scales(
        scaleName: String, buffer: MTLBuffer, offset: UInt64, shape: [Int]
    ) throws {
        guard shape.count == 2, shape[0] > 0, shape[1] > 0 else { return }
        let (count, overflow) = shape[0].multipliedReportingOverflow(by: shape[1])
        guard !overflow else { return }
        guard offset <= UInt64(buffer.length) else {
            throw NemoChonkMetalError.unsupported("\(scaleName): its offset is outside its buffer")
        }
        let base = UnsafeRawPointer(buffer.contents())
        for row in 0..<shape[0] {
            for block in 0..<shape[1] {
                let index = row * shape[1] + block
                guard index < count else { break }
                let scale = base.loadUnaligned(
                    fromByteOffset: Int(offset) + index * 4, as: Float.self
                )
                guard scale.isFinite, scale > 0 else {
                    throw NemoChonkMetalError.unsupported(
                        "\(scaleName) has scale \(scale) at row \(row) block \(block); "
                            + "scales must be positive and finite"
                    )
                }
            }
        }
    }

    /// Refuses a tensor whose declared range does not fit the buffer it names.
    static func checkRange(
        _ name: String, offset: UInt64, length: UInt64, in buffer: MTLBuffer
    ) throws {
        let (end, overflow) = offset.addingReportingOverflow(length)
        guard !overflow, end <= UInt64(buffer.length) else {
            throw NemoChonkMetalError.unsupported(
                "\(name) reads [\(offset), \(offset) + \(length)) of a \(buffer.length)-byte buffer"
            )
        }
    }

    /// One routed expert's packed MXFP4 bank: the weight and its scale
    /// companion, both straight from the shard mapping.
    public func expert(_ name: String) throws -> NemoChonkExpertBank {
        guard let ref = catalog.tensor(name) else {
            throw NemoChonkMetalError.missingTensor(name)
        }
        guard ref.shape.count == 2, ref.shape[0] > 0, ref.shape[1] > 0 else {
            throw NemoChonkMetalError.unsupported("\(name) is \(ref.shape), not a 2-D expert bank")
        }
        guard let scaleRef = catalog.tensor(name + "_scale") else {
            throw NemoChonkMetalError.missingTensor(name + "_scale")
        }
        guard scaleRef.shape == [ref.shape[0], ref.shape[1] / 16],
              ref.shape[1] % 16 == 0 else {
            throw NemoChonkMetalError.unsupported(
                "\(name)_scale is \(scaleRef.shape), expected [\(ref.shape[0]), \(ref.shape[1] / 16)]"
            )
        }
        guard let weightBuffer = shardBuffers[ref.shardIndex],
              let scaleBuffer = shardBuffers[scaleRef.shardIndex] else {
            throw NemoChonkMetalError.missingTensor("\(name): its shard is not mapped")
        }
        try Self.checkRange(
            name, offset: ref.byteOffset, length: ref.byteLength, in: weightBuffer
        )
        try Self.checkRange(
            name + "_scale", offset: scaleRef.byteOffset, length: scaleRef.byteLength,
            in: scaleBuffer
        )
        let (columns, overflow) = ref.shape[1].multipliedReportingOverflow(by: 2)
        guard !overflow else {
            throw NemoChonkMetalError.unsupported("\(name) is \(ref.shape): its columns overflow")
        }
        return NemoChonkExpertBank(
            weight: weightBuffer, weightOffset: ref.byteOffset,
            scale: scaleBuffer, scaleOffset: scaleRef.byteOffset,
            rows: ref.shape[0], columns: columns
        )
    }

    /// Whether `name` is a routed expert bank (as opposed to the shared expert).
    public static func isRoutedExpert(_ name: String) -> Bool {
        name.contains(".experts.") && !name.contains(".shared_experts.")
    }

    /// The shard mappings as the arena reader's mapped shards.
    ///
    /// Each buffer is the whole shard file (the reader re-checks that), so a
    /// range can be copied out of it with `memcpy` instead of a `pread`.
    public var mappedShards: [Int: NemoChonkArenaShardReader.MappedShard] {
        var result: [Int: NemoChonkArenaShardReader.MappedShard] = [:]
        for (index, buffer) in shardBuffers {
            result[Int(index)] = NemoChonkArenaShardReader.MappedShard(
                buffer: buffer,
                fileOffset: 0,
                length: buffer.length
            )
        }
        return result
    }

    /// The converted BF16 buffer for an MXFP8 weight, built on first use.
    private func convertedBuffer(
        _ name: String, ref: NemoChonkTensorRef, scaleName: String
    ) throws -> MTLBuffer {
        // One conversion per weight: the first caller converts, the others
        // wait on the condition and then read the result. A conversion that
        // FAILS (e.g. a command-buffer error) is not remembered as a permanent
        // failure: the next caller retries, like every other failure path.
        conversionCondition.lock()
        while true {
            lock.lock()
            if let existing = converted[name] {
                lock.unlock()
                conversionCondition.unlock()
                return existing
            }
            if converting.insert(name).inserted {
                lock.unlock()
                break
            }
            lock.unlock()
            conversionCondition.wait()
        }
        conversionCondition.unlock()
        defer {
            // Hold the condition while clearing the in-flight flag and
            // broadcasting, so a waiter that is about to `wait()` cannot miss
            // the wakeup.
            conversionCondition.lock()
            lock.lock()
            converting.remove(name)
            lock.unlock()
            conversionCondition.broadcast()
            conversionCondition.unlock()
        }

        guard let scaleRef = catalog.tensor(scaleName) else {
            throw NemoChonkMetalError.missingTensor(scaleName)
        }
        guard let weightBuffer = shardBuffers[ref.shardIndex],
              let scaleBuffer = shardBuffers[scaleRef.shardIndex] else {
            throw NemoChonkMetalError.missingTensor("\(name): its shard is not mapped")
        }
        // The same range check the straight-mapped path applies: this path used
        // to read `ref.byteOffset` / `scaleRef.byteOffset` without checking them
        // against the buffers at all, so a header that disagrees with its shard
        // reached the dequantize kernel as an out-of-bounds GPU read.
        try Self.checkRange(
            name, offset: ref.byteOffset, length: ref.byteLength, in: weightBuffer
        )
        try Self.checkRange(
            scaleName, offset: scaleRef.byteOffset, length: scaleRef.byteLength, in: scaleBuffer
        )
        let rows = ref.shape[0]
        let columns = ref.shape[1]
        guard rows > 0, columns > 0 else {
            throw NemoChonkMetalError.unsupported("\(name) is \(ref.shape), not a positive MXFP8 weight")
        }
        let (total, totalOverflow) = rows.multipliedReportingOverflow(by: columns)
        guard !totalOverflow, columns % 32 == 0, total > 0 else {
            throw NemoChonkMetalError.unsupported("\(name) is \(ref.shape), not a block-32 MXFP8 weight")
        }
        guard scaleRef.shape == [rows, columns / 32] else {
            throw NemoChonkMetalError.unsupported(
                "\(scaleName) is \(scaleRef.shape), expected [\(rows), \(columns / 32)]"
            )
        }
        // The dequantize kernel maps a non-positive or NaN scale to 0; the
        // host reference throws on the same scale. Refuse here, by block, so
        // the device path cannot silently zero a block the host path rejects.
        try Self.validateMXFP8Scales(
            scaleName: scaleName, buffer: scaleBuffer, offset: scaleRef.byteOffset,
            shape: scaleRef.shape
        )
        // The declared byte length must cover the shape, not the other way
        // round: checking only `byteLength` let a negative or truncated shape
        // through to the kernel.
        let (shapeBytes, shapeBytesOverflow) = total.multipliedReportingOverflow(by: 2)
        guard !shapeBytesOverflow, UInt64(shapeBytes) <= ref.byteLength else {
            throw NemoChonkMetalError.unsupported(
                "\(name) is \(ref.shape), which needs \(shapeBytes) bytes but it declares \(ref.byteLength)"
            )
        }
        guard total <= Int(UInt32.max), columns <= Int(UInt32.max) else {
            throw NemoChonkMetalError.unsupported(
                "\(name) is \(ref.shape), past the kernel's 32-bit element count"
            )
        }
        guard let output = device.makeBuffer(
            length: total * MemoryLayout<UInt16>.stride, options: .storageModeShared
        ) else {
            throw NemoChonkMetalError.allocationFailed("\(name): \(total) BF16 values")
        }
        guard let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw NemoChonkMetalError.allocationFailed("a command buffer for \(name)")
        }
        encoder.setComputePipelineState(dequantPipeline)
        encoder.setBuffer(weightBuffer, offset: 0, index: 0)
        var weightOffset = ref.byteOffset
        encoder.setBytes(&weightOffset, length: 8, index: 1)
        encoder.setBuffer(scaleBuffer, offset: 0, index: 2)
        var scaleOffset = scaleRef.byteOffset
        encoder.setBytes(&scaleOffset, length: 8, index: 3)
        encoder.setBuffer(output, offset: 0, index: 4)
        var columnCount = UInt32(columns)
        var elementCount = UInt32(total)
        encoder.setBytes(&columnCount, length: 4, index: 5)
        encoder.setBytes(&elementCount, length: 4, index: 6)
        let threads = MTLSize(width: total, height: 1, depth: 1)
        let perGroup = min(256, dequantPipeline.maxTotalThreadsPerThreadgroup)
        encoder.dispatchThreads(threads, threadsPerThreadgroup: MTLSize(width: perGroup, height: 1, depth: 1))
        encoder.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if let error = commandBuffer.error {
            throw NemoChonkMetalError.allocationFailed("\(name): \(error)")
        }
        lock.lock()
        converted[name] = output
        lock.unlock()
        return output
    }

    /// How many MXFP8 weights have been converted so far (a diagnostic).
    public var convertedCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return converted.count
    }
}

/// Holds the outcome of a background arena fill: its own start/end times and
/// the error, if any.
nonisolated private final class FillResult: @unchecked Sendable {
    private let semaphore = DispatchSemaphore(value: 0)
    private let lock = NSLock()
    private var started: UInt64 = 0
    private var finished: UInt64 = 0
    private var error: NemoChonkArenaError?

    func record(start: UInt64, end: UInt64, error: NemoChonkArenaError?) {
        lock.lock()
        started = start
        finished = end
        self.error = error
        lock.unlock()
        semaphore.signal()
    }

    /// Waits for the fill and returns its window and its error, if any.
    func wait() -> (start: UInt64, end: UInt64, error: NemoChonkArenaError?) {
        semaphore.wait()
        lock.lock()
        defer { lock.unlock() }
        return (started, finished, error)
    }
}

// MARK: - The device graph

/// The Mistral 5 Nano device executor: one numerical graph, used by chunked
/// prefill and single-position decode alike.
///
/// It conforms to `NemoChonkPositionForward`, so the turn runner, the prefix
/// reuse rule and the chunked-prefill contracts are the SAME code the host
/// graph runs under. What differs is only where the arithmetic happens.
///
/// The `@unchecked Sendable` conformance is backed by `executionLock`: every
/// sequence entry point holds it, and every piece of mutable state the graph
/// writes (the sequence state, the arena, the diagnostic counters and arrays,
/// the stored selections, the callbacks) is exposed through accessors that
/// take it too. The A/B toggles are configuration and are set between turns,
/// while single-flight keeps a second turn out.
nonisolated public final class NemoChonkMetalForward: NemoChonkPositionForward, @unchecked Sendable {
    /// The widest prefill block: the block GEMV kernel keeps one accumulator
    /// pair per position, named rather than indexed, so the width is a kernel
    /// constant. A block shorter than this runs with `slots` set to its length.
    public static let maxBlockSlots = 8

    public let config: NemoChonkConfig
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let weights: NemoChonkDeviceWeights
    public let positionLimit: Int
    /// Serializes every sequence operation and state read. The turn runner drives
    /// this executor from one detached task and single-flight keeps turns apart,
    /// but the `@unchecked Sendable` conformance used to be backed by nothing at
    /// all: the lock is what makes it honest.
    private let executionLock = NSRecursiveLock()
    private var _storedPositions: Int = 0
    public var storedPositions: Int {
        executionLock.lock()
        defer { executionLock.unlock() }
        return _storedPositions
    }
    /// The token ids this sequence forwarded, one per position. The authority
    /// `reusablePrefix` compares a prompt against, exactly as the host's
    /// `NemoChonkSequenceState.tokenHistory` is.
    private var _tokenHistory: [Int] = []
    public var tokenHistory: [Int] {
        executionLock.lock()
        defer { executionLock.unlock() }
        return _tokenHistory
    }

    private let pipelines: [String: MTLComputePipelineState]

    // The residual streams and the per-block working buffers.
    private let streams: MTLBuffer
    private let mixerInput: MTLBuffer
    private let shortcut: MTLBuffer
    private let ffnInput: MTLBuffer
    private let mixerOutput: MTLBuffer
    private let ffnOutput: MTLBuffer
    private let hidden: MTLBuffer
    private let logits: MTLBuffer

    // GDP scratch.
    private let gdpQ: MTLBuffer
    private let gdpK: MTLBuffer
    private let gdpV: MTLBuffer
    private let gdpGate: MTLBuffer
    private let gdpDecay: MTLBuffer
    private let gdpBetaLogits: MTLBuffer
    private let gdpConv: MTLBuffer
    private let gdpAlpha: MTLBuffer
    private let gdpBeta: MTLBuffer
    private let gdpKQ: MTLBuffer
    private let gdpQH: MTLBuffer
    private let gdpOut: MTLBuffer
    private let gdpNormed: MTLBuffer

    // Sparse scratch.
    private let sparseQ: MTLBuffer
    private let sparseK: MTLBuffer
    private let sparseV: MTLBuffer
    private let indexerQ: MTLBuffer
    private let indexerKRaw: MTLBuffer
    private let indexerK: MTLBuffer
    private let indexerW: MTLBuffer
    private let indexerQIn: MTLBuffer
    private let indexerScores: MTLBuffer
    private let sparseLogits: MTLBuffer
    private let sparseAttention: MTLBuffer
    /// The indexer's selected rows, ONE BUFFER PER SPARSE BLOCK, slot-major:
    /// `[slot][row]`. Per block and not one shared buffer because the
    /// per-position flush is gone: a block's eight slots are encoded into one
    /// command buffer, and two sparse blocks can be encoded into the same one
    /// (the published pattern happens to put a MoE block, and so a router
    /// flush, after every sparse block -- but the safety must not rest on the
    /// pattern). A shared buffer would be overwritten by the last writer
    /// before the GPU ran.
    private let sparseSelectedRows: [MTLBuffer]

    // MoE / dense scratch.
    private let routerLogits: MTLBuffer
    private let selectedExperts: MTLBuffer
    private let expertWeights: MTLBuffer
    /// The block's slot indices for one expert, and their routing weights:
    /// `nemo_mxfp4_gemv_slots` reads `slotIndices[0..<slotCount]` and
    /// `nemo_mxfp4_down_accumulate_slots` also reads `slotWeights`.
    private let expertSlotIndices: MTLBuffer
    private let expertSlotWeights: MTLBuffer
    /// The grouped form's per-bucket descriptors, one bucket per slot count
    /// S: the weight and scale offsets, the slot indices and weights, and the
    /// ORIGINAL group id each bucket entry came from. The grouped kernel's
    /// output row is `(group * 8 + slot)`, so the activation and the down
    /// partial are per group and cannot race across the buckets of a dispatch.
    private let groupWeightOffsets: MTLBuffer
    private let groupScaleOffsets: MTLBuffer
    /// The down projection's offsets: w2 lives at a different byte offset in
    /// the same slot buffer than w1, so it needs its own descriptor arrays.
    private let groupW2WeightOffsets: MTLBuffer
    private let groupW2ScaleOffsets: MTLBuffer
    private let groupSlotIndices: MTLBuffer
    private let groupSlotWeights: MTLBuffer
    private let groupIds: MTLBuffer
    /// Per-slot group order for the reduce kernel: `[slot][k] -> group` in the
    /// router's selection order. Both expert schedules reduce through this
    /// table so their accumulation order is the per-position kernel's.
    private let groupSlotOrder: MTLBuffer
    /// The per-group activation and down partial: `[group][8][hidden]` and
    /// `[group][8][latent]`, the race-free rows the grouped kernels write.
    private let expertPreGrouped: MTLBuffer
    private let routedAccumGrouped: MTLBuffer
    private let routedInput: MTLBuffer
    private let routedAccum: MTLBuffer
    private let expertPre: MTLBuffer
    private let routedNormed: MTLBuffer
    private let routedOut: MTLBuffer
    private let sharedPre: MTLBuffer
    private let sharedOut: MTLBuffer
    private let densePre: MTLBuffer

    // Per-block state.
    private let gdpRecurrent: [MTLBuffer]
    private let gdpConvState: [MTLBuffer]
    private let sparseKCache: [MTLBuffer]
    private let sparseVCache: [MTLBuffer]
    private let sparseIndexerK: [MTLBuffer]

    private var pendingCommandBuffer: MTLCommandBuffer?
    private var pendingEncoder: MTLComputeCommandEncoder?

    // MARK: - Stage timing (diagnostic)

    /// When on, `flushAndWait` accumulates each command buffer's GPU window
    /// under the label of the stage that closed it, and counts the flushes and
    /// the wall time spent blocked in `waitUntilCompleted`.
    ///
    /// Off in production: `gpuStartTime`/`gpuEndTime` are only meaningful once
    /// the queue has run the buffer, and the accumulation is one dictionary
    /// update per flush. It is the instrument that separates GPU work from the
    /// host round trips the graph pays for its two top-k selections.
    public var recordsStageTiming = false
    /// Storage for the diagnostic counters below. Every accessor takes
    /// `executionLock`, because the executor is `@unchecked Sendable` and
    /// handed to the detached turn task: an unguarded field written by the
    /// task and read from another thread is a data race. The lock is
    /// recursive, so a sequence entry point that already holds it can still
    /// read and write these.
    private var _stageTiming: [String: UInt64] = [:]
    private var _flushCount = 0
    private var _dispatchCount = 0
    private var _dispatchesByKernel: [String: Int] = [:]
    private var _waitNanoseconds: UInt64 = 0
    private var _hostTopKNanoseconds: UInt64 = 0
    private var _hostRouterNanoseconds: UInt64 = 0
    private var _hostArenaNanoseconds: UInt64 = 0
    /// GPU nanoseconds per labelled segment since `resetStageTiming`.
    public private(set) var stageTiming: [String: UInt64] {
        get { executionLock.lock(); defer { executionLock.unlock() }; return _stageTiming }
        set { executionLock.lock(); _stageTiming = newValue; executionLock.unlock() }
    }
    /// Command buffers committed since `resetStageTiming`.
    public private(set) var flushCount: Int {
        get { executionLock.lock(); defer { executionLock.unlock() }; return _flushCount }
        set { executionLock.lock(); _flushCount = newValue; executionLock.unlock() }
    }
    /// Compute dispatches encoded since `resetStageTiming`. The slot schedule
    /// encodes fewer of them than the per-position one (one w1 and one w2 per
    /// expert group instead of per position), and a dispatch costs this port
    /// 1.59 us of device window, so this is the second half of the win.
    public private(set) var dispatchCount: Int {
        get { executionLock.lock(); defer { executionLock.unlock() }; return _dispatchCount }
        set { executionLock.lock(); _dispatchCount = newValue; executionLock.unlock() }
    }
    /// Dispatches per kernel name since `resetStageTiming`. `dispatchCount`
    /// says how many launches the graph pays for; this says WHICH kernels they
    /// are, so a per-dispatch cost can be attributed to a stage instead of
    /// inferred from a flush boundary that also covers the work around it.
    public private(set) var dispatchesByKernel: [String: Int] {
        get { executionLock.lock(); defer { executionLock.unlock() }; return _dispatchesByKernel }
        set { executionLock.lock(); _dispatchesByKernel = newValue; executionLock.unlock() }
    }
    /// The kernel the last `pipeline(_:)` resolved. Every dispatch site calls
    /// `pipeline(_:)` immediately before `setComputePipelineState`, so this is
    /// the name the following `dispatch` belongs to.
    private var currentKernelName = ""
    /// Wall nanoseconds spent blocked in `waitUntilCompleted` since
    /// `resetStageTiming`.
    public private(set) var waitNanoseconds: UInt64 {
        get { executionLock.lock(); defer { executionLock.unlock() }; return _waitNanoseconds }
        set { executionLock.lock(); _waitNanoseconds = newValue; executionLock.unlock() }
    }
    /// The label the next flush is charged to.
    private var stageLabel = "position"
    /// The block type the current flush belongs to, so a stage's cost can be
    /// read per block kind ("gdp/moe:router" against "sparse/none:indexer").
    private var blockLabel = "position"
    /// Host nanoseconds spent in the indexer's top-k sort and the router's
    /// selection readback, since `resetStageTiming`. These are the two places
    /// the graph stops and thinks on the CPU, so they are the two places a
    /// long context pays for.
    public private(set) var hostTopKNanoseconds: UInt64 {
        get { executionLock.lock(); defer { executionLock.unlock() }; return _hostTopKNanoseconds }
        set { executionLock.lock(); _hostTopKNanoseconds = newValue; executionLock.unlock() }
    }
    public private(set) var hostRouterNanoseconds: UInt64 {
        get { executionLock.lock(); defer { executionLock.unlock() }; return _hostRouterNanoseconds }
        set { executionLock.lock(); _hostRouterNanoseconds = newValue; executionLock.unlock() }
    }
    /// Host nanoseconds spent resolving an expert's arena slot (the lookup, the
    /// LRU bookkeeping and the `pread` fill) since `resetStageTiming`.
    public private(set) var hostArenaNanoseconds: UInt64 {
        get { executionLock.lock(); defer { executionLock.unlock() }; return _hostArenaNanoseconds }
        set { executionLock.lock(); _hostArenaNanoseconds = newValue; executionLock.unlock() }
    }

    // MARK: - Timeline (diagnostic)

    /// One command buffer's life, for the timeline instrument.
    public struct TimelineEntry: Sendable {
        public let label: String
        /// Host time the buffer was committed, ns since boot.
        public let hostCommit: UInt64
        /// Host time the buffer was known complete, ns since boot.
        public let hostDone: UInt64
        /// The GPU's own window for the buffer, ns since boot. Zero when the
        /// driver reported none.
        public let gpuStart: UInt64
        public let gpuEnd: UInt64
    }

    /// A named host-side span inside a block, ns since boot.
    public struct HostSpan: Sendable {
        public let name: String
        public let start: UInt64
        public let end: UInt64
    }

    /// When on, every committed command buffer is recorded in `timeline`
    /// (host commit/done and the GPU window) and named host spans are
    /// recorded in `hostSpans`. Off in production: `gpuStartTime` is only
    /// meaningful once the buffer completed, and the timeline is one array
    /// append per commit.
    ///
    /// The two clocks are the same one: `MTLCommandBuffer.gpuStartTime` is
    /// `mach_absolute_time` in seconds, the same clock as
    /// `DispatchTime.now().uptimeNanoseconds`, so a GPU window can be laid
    /// over a host span directly. That is what makes "the GPU was idle here"
    /// measurable instead of inferred from a wait timer.
    public var recordsTimeline = false
    private var _timeline: [TimelineEntry] = []
    private var _hostSpans: [HostSpan] = []
    public private(set) var timeline: [TimelineEntry] {
        get { executionLock.lock(); defer { executionLock.unlock() }; return _timeline }
        set { executionLock.lock(); _timeline = newValue; executionLock.unlock() }
    }
    public private(set) var hostSpans: [HostSpan] {
        get { executionLock.lock(); defer { executionLock.unlock() }; return _hostSpans }
        set { executionLock.lock(); _hostSpans = newValue; executionLock.unlock() }
    }

    private func recordHostSpan(_ name: String, from start: UInt64) {
        guard recordsTimeline else { return }
        executionLock.lock()
        _hostSpans.append(HostSpan(name: name, start: start,
                                     end: DispatchTime.now().uptimeNanoseconds))
        executionLock.unlock()
    }

    private static func nanoseconds(_ seconds: CFTimeInterval) -> UInt64 {
        seconds > 0 ? UInt64(seconds * 1_000_000_000) : 0
    }

    public func resetStageTiming() {
        executionLock.lock()
        defer { executionLock.unlock() }
        _stageTiming.removeAll(keepingCapacity: true)
        _flushCount = 0
        _dispatchCount = 0
        _dispatchesByKernel.removeAll(keepingCapacity: true)
        _waitNanoseconds = 0
        _hostTopKNanoseconds = 0
        _hostRouterNanoseconds = 0
        _hostArenaNanoseconds = 0
        _timeline.removeAll(keepingCapacity: true)
        _hostSpans.removeAll(keepingCapacity: true)
    }

    /// One line for the load log / the profile.
    public func describeStageTiming() -> String {
        executionLock.lock()
        defer { executionLock.unlock() }
        let stageTiming = _stageTiming
        let flushCount = _flushCount
        let waitNanoseconds = _waitNanoseconds
        let total = stageTiming.values.reduce(0, +)
        let ordered = stageTiming.sorted { $0.value > $1.value }
        let parts = ordered.map { name, ns in
            String(format: "%@ %.1f ms (%.0f%%)", name, Double(ns) / 1e6,
                   total > 0 ? 100 * Double(ns) / Double(total) : 0)
        }
        return String(format: "gpu %.1f ms in %d flush(es), host wait %.1f ms; ",
                      Double(total) / 1e6, flushCount, Double(waitNanoseconds) / 1e6)
            + parts.joined(separator: ", ")
    }

    /// Every MoE block's selection, in call order, for the router-flush A/B.
    ///
    /// `recordsRouterSelections` appends; `skipsRouterFlush` reads the
    /// same list back. The point is that both arms then route to the SAME
    /// experts: reusing the previous block's selection instead changes the
    /// arena's hit rate (9.55 GB read against 4.79 GB), and the delta stops
    /// being the round trip. With the selection replayed, the only difference
    /// between the arms is the commit, the wait and the readback.
    private var _recordedRouterSelections: [[(experts: [Int], weights: [Float])]] = []
    private var recordedRouterSelections: [[(experts: [Int], weights: [Float])]] {
        get {
            executionLock.lock()
            defer { executionLock.unlock() }
            return _recordedRouterSelections
        }
        set {
            executionLock.lock()
            _recordedRouterSelections = newValue
            executionLock.unlock()
        }
    }
    private var replayCursor = 0

    /// Diagnostic seam: record every MoE block's selection, in call order.
    public var recordsRouterSelections = false

    /// How many MoE block selections have been recorded.
    public var recordedRouterSelectionCount: Int {
        executionLock.lock()
        defer { executionLock.unlock() }
        return _recordedRouterSelections.count
    }

    /// The recorded selections, as a value a diagnostic A/B can keep and put
    /// back around a `reset()`.
    ///
    /// `reset()` deliberately clears the recording -- it belongs to the
    /// sequence, not the executor -- so an A/B that resets between its arms
    /// would otherwise replay nothing and read no expert at all. Capturing the
    /// list once and restoring it after each reset keeps the replay seam's
    /// promise that both arms route to the same experts. Diagnostic seam, like
    /// `recordsRouterSelections`.
    public var recordedRouterSelectionsSnapshot: [[(experts: [Int], weights: [Float])]] {
        get { recordedRouterSelections }
        set { recordedRouterSelections = newValue }
    }

    /// Diagnostic seam: do NOT flush after the router -- replay the recorded
    /// selection instead of reading this block's back.
    ///
    /// The output is wrong on purpose (it is the recorded arm's routing, not
    /// this arm's). The router logits GEMV is still encoded and committed, so
    /// the GPU window is unchanged and the delta is the round trip alone: the
    /// commit, the wait and the readback. The plan's "928 flushes at 0.138 ms
    /// = 128 ms" was measured when the queue was EMPTY behind the flush; now
    /// that the shared expert is committed before the fill the queue is busy
    /// and the round trip is what is left.
    public var skipsRouterFlush = false

    /// Diagnostic seam: encode the shared expert AFTER the routed experts
    /// (the old order) instead of committing it before the arena fill.
    ///
    /// The shared expert is router-INDEPENDENT -- dense weights, reads only
    /// `ffnInput` -- so it can be committed before the fill and run on the GPU
    /// while the host `pread`s the block's experts. The fill is 155 ms of an
    /// idle queue (`testTheArenaFillsShareOfTheWall`), so the overlap is free
    /// GPU work. The arithmetic is identical either way; only the submission
    /// order changes.
    public var usesSerialSharedExpertOrder = false

    /// Diagnostic seam: leave the routed experts in the same command buffer as
    /// the routed norm, up projection and the rest of the block (the old
    /// order) instead of committing them as soon as they are encoded.
    ///
    /// The routed experts are 0.84 s of the wall and ~4x the host encode of
    /// the rest of the block plus the next block's mixer and router, so
    /// committing the buffer right after the expert dispatches lets the GPU
    /// start that window while the host encodes the rest. The queue is
    /// in-order and a commit is not a wait, so the arithmetic is unchanged:
    /// this is a scheduling change only.
    public var usesSerialRoutedExpertCommit = false

    /// Diagnostic seam: run the arena fill on a background queue while the
    /// host resolves the expert banks and encodes the routed-expert
    /// dispatches, joining it before the experts buffer is committed.
    ///
    /// The timeline shows ~34 ms of GPU idle before the experts because the
    /// fill outruns the shared expert's GPU window. The read and the host
    /// encode are independent -- but overlapping them measured **1.000x**
    /// (`testTheExpertFillOverlapsTheExpertEncode`: serial 1.56 s,
    /// overlapped 1.56 s, logits max abs 0.0): in the blocks that have a gap
    /// the fill is ~1.4 ms while the host encode it could overlap is only
    /// ~0.06 ms, so the fill itself is the long pole. Off by default; the seam
    /// and `NemoChonkExpertArena.beginPrefill`/`finishPrefill` are kept so the
    /// A/B can be re-run.
    public var overlapsExpertFill = false

    /// Diagnostic seam: encode the MoE router AFTER the mixer (the old order)
    /// and wait for its selection before encoding the router-independent
    /// prefix.
    ///
    /// The router's logits and top-k read only `shortcut`, which the block
    /// reads at input -- so the router can be selected and committed BEFORE
    /// the mixer. The GPU then has the whole mixer + shared-expert prefix
    /// queued behind the router buffer while the host waits for the selection
    /// and fills the arena, instead of idling through the wait.
    public var usesSerialRouterOrder = false

    /// Diagnostic seam: fill the arena from the already-mapped shard buffers
    /// (`memcpy`) instead of `pread`ing the files.
    ///
    /// The engine's zero-copy Metal buffers wrap the Rust `mmap` of each shard
    /// file, so the bytes are already in the address space. Measured with
    /// `testTheMappedExpertFillAgainstThePreadOne`.
    public var usesMappedExpertFill: Bool {
        get {
            executionLock.lock()
            defer { executionLock.unlock() }
            return _usesMappedExpertFill
        }
        set {
            executionLock.lock()
            _usesMappedExpertFill = newValue
            arenaReader?.usesMappedRead = newValue
            executionLock.unlock()
        }
    }
    private var _usesMappedExpertFill = true

    /// Diagnostic seam: fill the block's expert slots one `pread` at a time
    /// (the serial form) instead of in one parallel read.
    ///
    /// `NemoChonkExpertArena.slot` holds the arena lock across its `pread`, so
    /// a block's ~47 experts fill one at a time -- 9.45 GB at 34.6 GB/s with
    /// the GPU idle behind the router flush (`testTheArenaFillsShareOfTheWall`:
    /// 273 ms, 11.7% of the wall). The batched form collects every miss's
    /// ranges and reads them in one `concurrentPerform`; the slot bookkeeping
    /// is the serial path's own, so the hit/miss pattern and the eviction
    /// order are identical and the A/B is of the READ SCHEDULE only.
    public var usesSerialExpertFill = false

    /// Diagnostic seam: run the routed experts through the GROUPED kernels --
    /// one dispatch per slot count S covers every expert group of the block
    /// that has that S, instead of one dispatch per group.
    ///
    /// The per-group form dispatches w1 and w2 once per group (47 groups for a
    /// block of eight, ~84,000 dispatches over a 256-position prefill) and a
    /// launch costs ~3.6 us (w1) / ~5.3 us (w2) of GPU window. The grouped
    /// form is bit-identical to the per-position kernel (the same arithmetic
    /// and the reduce sums each slot's partials in its router-selection
    /// order) and measured 1.273x of the expert loop isolated.
    public var usesGroupedExpertKernels = true

    /// Diagnostic seam: run the routed experts through the per-position
    /// kernels instead of the weight-stationary slot kernels.
    ///
    /// The two are bit-identical (the slot schedule writes per-group partials
    /// and reduces them in each slot's router-selection order, the
    /// per-position kernel's accumulation order), so this is an A/B of the
    /// SCHEDULE and nothing
    /// else -- the arm that makes `testWhatABlockedPrefillCosts` an interleaved
    /// comparison in one process rather than two runs an hour apart, which is
    /// the only way a 1.6% win survives this machine's run-to-run drift.
    public var usesSlotExpertKernels = true

    /// Diagnostic seam: skip the routed experts entirely. The output is wrong
    /// on purpose -- this is how the routed experts' share of the GPU window
    /// is measured rather than inferred from a stage label that also covers
    /// the shared expert and the up/down projections.
    public var skipsRoutedExperts = false

    /// Diagnostic seam: run the wide-residual read one dispatch per position
    /// (one threadgroup each) instead of one dispatch of `slots` threadgroups.
    ///
    /// The two arms are the same arithmetic -- each threadgroup owns its own
    /// reduction and its own `shared` array, and the slot is a byte offset
    /// either way -- so this is an A/B of the SCHEDULE and nothing else.
    public var usesPerPositionWideResidualRead = false

    /// Diagnostic seam: run the wide-residual write one dispatch per position
    /// instead of one dispatch of `slots * numResiduals * dim` threads.
    public var usesPerPositionWideResidualWrite = false

    /// Diagnostic seam: run the GDP's L2 normalize one dispatch per position
    /// instead of one dispatch of `slots * vectors` threadgroups.
    public var usesPerPositionL2Normalize = false

    /// Diagnostic seam: run the GDP's gates one dispatch per position instead
    /// of one dispatch of `slots * max(vHeads, totalBeta)` threads.
    public var usesPerPositionGDPGates = false

    /// Diagnostic seam: run the sparse block's cache writes one dispatch per
    /// row per position instead of one dispatch of `slots` rows.
    public var usesPerPositionStoreRows = false

    /// Diagnostic seam: run the MoE block's shared-expert fold one dispatch per
    /// position instead of one dispatch of `slots` vectors.
    public var usesPerPositionVectorAdd = false

    /// Diagnostic seam: run the clamped squared ReLU one dispatch per position
    /// instead of one dispatch of `slots * count` threads.
    public var usesPerPositionClampedRelu2 = false

    /// Diagnostic seam: run the routed RMSNorm one dispatch per position
    /// instead of one dispatch of `slots` threadgroups.
    public var usesPerPositionRMSNorm = false

    /// Diagnostic seam: run the GDP's gated RMSNorm one dispatch per position
    /// instead of one dispatch of `slots * vHeads` threadgroups.
    public var usesPerPositionGDPGatedNorm = false

    /// Diagnostic seam: zero the routed accumulator one dispatch per position
    /// instead of one dispatch of `slots * count` threads.
    public var usesPerPositionClear = false

    /// Diagnostic seam: run the GDP's width-4 causal convolution one dispatch
    /// per position instead of one dispatch of `channels` threads walking the
    /// block's slots in order.
    public var usesPerPositionGDPConv = false

    /// Diagnostic seam: skip the GDP's Householder delta rule entirely. The
    /// output is wrong on purpose -- this is how its share of the wall is
    /// measured rather than inferred from a dispatch count times an isolated
    /// per-dispatch cost.
    public var skipsGDPHouseholder = false

    /// Diagnostic seam: run the Householder one dispatch per position instead
    /// of one dispatch of `vHeads * vDim` threads walking the block's slots in
    /// order.
    public var usesPerPositionHouseholder = false

    /// Threads per threadgroup for the batched Householder dispatch.
    ///
    /// The kernel is one thread per (head, row) with no threadgroup-level
    /// work, so this changes only how the 1,536 threads are spread over the
    /// GPU: at the default 256 that is 6 threadgroups (6 cores of 40), at 32
    /// it is 48. Isolated, 32 is 0.371 ms against 0.406 ms at 256. The
    /// arithmetic is per-thread and unchanged.
    public var householderThreadsPerGroup = 32

    /// Threads per threadgroup for the batched wide-residual read.
    ///
    /// The kernel runs one threadgroup per position (eight for a block) and
    /// reduces a 3,072-wide mix with `threadgroup_reduce_sum`. Isolated, the
    /// read is 0.0119 ms at 256 lanes and 0.0062 ms at 1,024; in situ 1,024
    /// lanes is only 1.011x faster and is NOT bit-identical (the summation
    /// stride IS the threadgroup size: logits max abs 0.577, and the changed
    /// routing changes the bytes read). 256 stays.
    public var wideResidualThreadsPerGroup = 256

    /// Use the `float4`-load Householder (`nemo_gdp_householder_slots_vec4`)
    /// instead of the scalar one.
    ///
    /// The same summation order and bit-identical (0 output and 0 state
    /// differences over the published geometry), and 2.82x faster isolated
    /// (0.131 ms against 0.370 ms for a block of eight at 32 threads per
    /// threadgroup).
    public var usesVectorizedHouseholder = true

    /// Use the register-resident Householder
    /// (`nemo_gdp_householder_slots_vec4_registers`), which holds the 128-wide
    /// row state in registers across every slot instead of re-reading it from
    /// device memory per slot.
    ///
    /// Guarded on `qkDim == 128` (the published geometry); other widths use
    /// `nemo_gdp_householder_slots_vec4`. Bit-identical and 1.248x faster
    /// isolated than the float4 form (0.105 ms against 0.131 ms).
    public var usesRegisterHouseholder = true

    /// Diagnostic seam: use the two-row-per-threadgroup BF16 GEMV
    /// (`nemo_bf16_gemv_rows8_x2`) instead of the one-row form.
    ///
    /// The one-row kernel loads the block's eight input vectors once per four
    /// weight elements, so input traffic is sixteen times the weight traffic
    /// and the kernel measured 290 GB/s where a weight-only control reaches
    /// ~600 GB/s. The two-row form hoists the input loads over two rows and is
    /// bit-identical, and it measured 1.147x isolated -- but **0.994x in
    /// situ** (`testTheTwoRowGemvAgainstTheOneRowOne`: one row 1.56 s, two
    /// rows 1.57 s), because the dense GEMV is a small part of the wall and
    /// the GPU is already ~96% busy. Off by default; the seam is kept so the
    /// A/B can be re-run.
    public var usesTwoRowGemv = false

    /// Diagnostic seam: run the MoE router one dispatch per position instead
    /// of one dispatch of `slots` threadgroups.
    public var usesPerPositionRouter = false

    /// Diagnostic seam: run the indexer's LayerNorms one dispatch per position
    /// instead of one dispatch of `slots` threadgroups.
    public var usesPerPositionLayerNorm = false

    /// Diagnostic seam: run the indexer's score kernel and its host top-k even
    /// when the selection is the identity (`count <= dsa.topk`), which is the
    /// shape the graph had before the identity skip.
    ///
    /// The two arms are bit-identical -- the identity selection is what the
    /// sort returns when it keeps every position -- so this is an A/B of the
    /// SCHEDULE and nothing else.
    public var usesRedundantIndexerTopK = false

    /// The routed-expert arena, when one is installed. Without it the routed
    /// experts are read straight from the shard mappings (the mmap), which is
    /// correct but re-reads 0.936 GB per position from the page cache.
    private var _expertArena: NemoChonkExpertArena?
    public private(set) var expertArena: NemoChonkExpertArena? {
        get { executionLock.lock(); defer { executionLock.unlock() }; return _expertArena }
        set { executionLock.lock(); _expertArena = newValue; executionLock.unlock() }
    }
    /// The `pread` reader the arena fills from.
    private var arenaReader: NemoChonkArenaShardReader?
    /// (layer, expert) -> its four tensor offsets, resolved once. The catalog
    /// is immutable, so this is a pure cache: `NemoChonkExpertOffsets.resolve`
    /// builds four interpolated names and does four dictionary lookups, and
    /// the graph calls it 42,112 times over a 256-position prefill (28 MoE
    /// blocks x 47 expert groups x 32 blocks-of-8), which measured 0.3
    /// ms/position of pure CPU.
    private var expertOffsetsCache: [Int: NemoChonkExpertOffsets] = [:]

    private var _onBlockComplete: ((_ blockIndex: Int, _ streams: [Float]) -> Void)?
    private var _onRouterSelected: ((_ blockIndex: Int, _ experts: [Int], _ weights: [Float]) -> Void)?
    private var _onIndexerSelected: ((_ blockIndex: Int, _ selected: [Int]) -> Void)?
    private var _onMixerComplete: ((_ blockIndex: Int, _ output: [Float]) -> Void)?
    private var _onFFNComplete: ((_ blockIndex: Int, _ output: [Float]) -> Void)?
    /// Diagnostic seam: called after each block with the streams, for the
    /// block-by-block comparison against the host graph.
    public var onBlockComplete: ((_ blockIndex: Int, _ streams: [Float]) -> Void)? {
        get { executionLock.lock(); defer { executionLock.unlock() }; return _onBlockComplete }
        set { executionLock.lock(); _onBlockComplete = newValue; executionLock.unlock() }
    }
    /// Diagnostic seam: called with the router's selection for a MoE block.
    public var onRouterSelected: ((_ blockIndex: Int, _ experts: [Int], _ weights: [Float]) -> Void)? {
        get { executionLock.lock(); defer { executionLock.unlock() }; return _onRouterSelected }
        set { executionLock.lock(); _onRouterSelected = newValue; executionLock.unlock() }
    }
    /// Diagnostic seam: called with the indexer's selected rows for a sparse block.
    public var onIndexerSelected: ((_ blockIndex: Int, _ selected: [Int]) -> Void)? {
        get { executionLock.lock(); defer { executionLock.unlock() }; return _onIndexerSelected }
        set { executionLock.lock(); _onIndexerSelected = newValue; executionLock.unlock() }
    }
    /// Diagnostic seam: called with a block's mixer output.
    public var onMixerComplete: ((_ blockIndex: Int, _ output: [Float]) -> Void)? {
        get { executionLock.lock(); defer { executionLock.unlock() }; return _onMixerComplete }
        set { executionLock.lock(); _onMixerComplete = newValue; executionLock.unlock() }
    }
    /// Diagnostic seam: called with a block's FFN output.
    public var onFFNComplete: ((_ blockIndex: Int, _ output: [Float]) -> Void)? {
        get { executionLock.lock(); defer { executionLock.unlock() }; return _onFFNComplete }
        set { executionLock.lock(); _onFFNComplete = newValue; executionLock.unlock() }
    }

    private var _routerSelections: [Int: (experts: [Int], weights: [Float])] = [:]
    private var _indexerSelections: [Int: [Int]] = [:]
    private var _lastHidden: [Float] = []
    /// The last selection each MoE block's router made.
    public private(set) var routerSelections: [Int: (experts: [Int], weights: [Float])] {
        get { executionLock.lock(); defer { executionLock.unlock() }; return _routerSelections }
        set { executionLock.lock(); _routerSelections = newValue; executionLock.unlock() }
    }
    /// The last selection each sparse block's indexer made.
    public private(set) var indexerSelections: [Int: [Int]] {
        get { executionLock.lock(); defer { executionLock.unlock() }; return _indexerSelections }
        set { executionLock.lock(); _indexerSelections = newValue; executionLock.unlock() }
    }
    /// The final hidden row the last `forwardToken` produced.
    public private(set) var lastHidden: [Float] {
        get { executionLock.lock(); defer { executionLock.unlock() }; return _lastHidden }
        set { executionLock.lock(); _lastHidden = newValue; executionLock.unlock() }
    }

    public init(
        config: NemoChonkConfig,
        catalog: NemoChonkWeightCatalog,
        shardBuffers: [UInt32: MTLBuffer],
        device: MTLDevice,
        commandQueue: MTLCommandQueue,
        library: MTLLibrary,
        maxPositions: Int,
        shardFileOrigins: [UInt32: UInt64] = [:]
    ) throws {
        // The kernels hardcode a few published-geometry facts. `NemoChonkConfig.validate`
        // refuses a config that breaks them, and this is the device half of the
        // same refusal: throwing `.unsupported` here makes `CompletionEngine`
        // fall back to the host graph, which is correct for any geometry.
        if config.wideResidual.numResiduals > 8 {
            throw NemoChonkMetalError.unsupported(
                "numResiduals \(config.wideResidual.numResiduals) exceeds the kernel's 8 streams"
            )
        }
        if config.gdp.convKernelSize != 4 {
            throw NemoChonkMetalError.unsupported(
                "conv_kernel_size \(config.gdp.convKernelSize) is not the kernel's width-4 convolution"
            )
        }
        if config.gdp.qkHeadDim % 4 != 0 {
            throw NemoChonkMetalError.unsupported(
                "gdp.qk_head_dim \(config.gdp.qkHeadDim) is not a multiple of 4"
            )
        }
        if config.nKVHeads != 1 {
            throw NemoChonkMetalError.unsupported(
                "n_kv_heads \(config.nKVHeads): the store-rows kernel assumes one KV head"
            )
        }
        // The router's staging is `2 * numExperts` floats plus the cross-warp
        // reduction (32 keys + 32 indices), which for `num_experts >= 4,065`
        // exceeds the 32,768-byte threadgroup limit most Apple GPUs enforce.
        // The config allows up to 65,536 experts, so refuse the device graph
        // here rather than encode a dispatch Metal API validation rejects.
        let routerStagingBytes = Self.routerStagingBytes(numExperts: config.moe.numExperts)
        guard routerStagingBytes <= device.maxThreadgroupMemoryLength else {
            throw NemoChonkMetalError.unsupported(
                "the router's threadgroup staging (\(routerStagingBytes) bytes for "
                    + "\(config.moe.numExperts) experts) exceeds this device's "
                    + "\(device.maxThreadgroupMemoryLength)-byte limit"
            )
        }
        for (label, width) in [
            ("dim", config.dim), ("hidden_dim", config.hiddenDim),
            ("head_dim", config.headDim), ("dsa.head_dim", config.dsa.headDim),
            ("moe.expert_hidden_dim", config.moe.expertHiddenDim),
            ("moe.expert_latent_dim", config.moe.expertLatentDim),
        ] where width <= 0 || width % 4 != 0 {
            throw NemoChonkMetalError.unsupported(
                "\(label) \(width) is not a positive multiple of 4 (the float4 GEMV path)"
            )
        }
        self.config = config
        self.device = device
        self.commandQueue = commandQueue
        self.positionLimit = max(1, maxPositions)
        self.weights = try NemoChonkDeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            device: device, commandQueue: commandQueue, library: library,
            shardFileOrigins: shardFileOrigins
        )

        var built: [String: MTLComputePipelineState] = [:]
        for name in NemoChonkKernels.all {
            guard let function = library.makeFunction(name: name) else {
                throw NemoChonkMetalError.missingPipeline(name)
            }
            built[name] = try device.makeComputePipelineState(function: function)
        }
        self.pipelines = built

        let dim = config.dim
        let gdp = config.gdp
        let dsa = config.dsa
        let moe = config.moe
        // Every buffer length below is derived from a downloaded `params.json`.
        // An unchecked product traps the process in `init` instead of refusing
        // the device graph (which lets the host graph serve the turn), so the
        // arithmetic is checked and a failure throws.
        func checkedProduct(_ values: [Int], _ label: String) throws -> Int {
            var total = 1
            for value in values {
                let (next, overflow) = total.multipliedReportingOverflow(by: value)
                guard !overflow else {
                    throw NemoChonkMetalError.unsupported(
                        "\(label): the buffer length does not fit in an Int"
                    )
                }
                total = next
            }
            return total
        }
        let qDim = try checkedProduct([gdp.nQKHeads, gdp.qkHeadDim], "gdpQ")
        let kDim = try checkedProduct(
            [gdp.nQKHeads, gdp.numHouseholder, gdp.qkHeadDim], "gdpK"
        )
        let vDimTotal = try checkedProduct(
            [gdp.nVHeads, gdp.numHouseholder, gdp.vHeadDim], "gdpV"
        )
        let outDim = try checkedProduct([gdp.nVHeads, gdp.vHeadDim], "gdpOut")
        let (channelSum, channelOverflow) = qDim.addingReportingOverflow(kDim)
        let (channelTotal, channelTotalOverflow) = channelSum.addingReportingOverflow(vDimTotal)
        guard !channelOverflow, !channelTotalOverflow else {
            throw NemoChonkMetalError.unsupported("gdpConv: the channel count does not fit in an Int")
        }
        let channels = channelTotal
        let limit = self.positionLimit

        func floatBuffer(_ count: Int, _ label: String) throws -> MTLBuffer {
            let (bytes, overflow) = count.multipliedReportingOverflow(
                by: MemoryLayout<Float>.stride
            )
            guard count > 0, !overflow,
                  let buffer = device.makeBuffer(
                      length: bytes, options: .storageModeShared
                  ) else {
                throw NemoChonkMetalError.allocationFailed(label)
            }
            return buffer
        }

        // Every working buffer is slot-major: `[slot][width]`, so a prefill
        // block of up to `maxBlockSlots` positions runs the dense half of the
        // graph once and addresses position `slot` by a byte offset. A decode
        // position is the same code with `slots = 1` and offset 0.
        let slots = Self.maxBlockSlots
        func slotBuffer(_ width: Int, _ label: String) throws -> MTLBuffer {
            try floatBuffer(checkedProduct([slots, width], label), label)
        }
        func intBuffer(_ count: Int, _ label: String) throws -> MTLBuffer {
            let (bytes, overflow) = count.multipliedReportingOverflow(
                by: MemoryLayout<Int32>.stride
            )
            guard count > 0, !overflow,
                  let buffer = device.makeBuffer(
                      length: bytes, options: .storageModeShared
                  ) else {
                throw NemoChonkMetalError.allocationFailed(label)
            }
            return buffer
        }
        func uint64Buffer(_ count: Int, _ label: String) throws -> MTLBuffer {
            let (bytes, overflow) = count.multipliedReportingOverflow(
                by: MemoryLayout<UInt64>.stride
            )
            guard count > 0, !overflow,
                  let buffer = device.makeBuffer(
                      length: bytes, options: .storageModeShared
                  ) else {
                throw NemoChonkMetalError.allocationFailed(label)
            }
            return buffer
        }

        self.streams = try floatBuffer(
            checkedProduct([slots, config.wideResidual.numResiduals, dim], "streams"), "streams"
        )
        self.mixerInput = try slotBuffer(dim, "mixerInput")
        self.shortcut = try slotBuffer(dim, "shortcut")
        self.ffnInput = try slotBuffer(dim, "ffnInput")
        self.mixerOutput = try slotBuffer(dim, "mixerOutput")
        self.ffnOutput = try slotBuffer(dim, "ffnOutput")
        self.hidden = try slotBuffer(dim, "hidden")
        self.logits = try floatBuffer(config.vocabSize, "logits")

        self.gdpQ = try slotBuffer(qDim, "gdpQ")
        self.gdpK = try slotBuffer(kDim, "gdpK")
        self.gdpV = try slotBuffer(vDimTotal, "gdpV")
        self.gdpGate = try slotBuffer(outDim, "gdpGate")
        self.gdpDecay = try slotBuffer(gdp.nVHeads, "gdpDecay")
        self.gdpBetaLogits = try slotBuffer(
            checkedProduct([gdp.nVHeads, gdp.numHouseholder], "gdpBetaLogits"), "gdpBetaLogits"
        )
        self.gdpConv = try slotBuffer(channels, "gdpConv")
        self.gdpAlpha = try slotBuffer(gdp.nVHeads, "gdpAlpha")
        self.gdpBeta = try slotBuffer(
            checkedProduct([gdp.nVHeads, gdp.numHouseholder], "gdpBeta"), "gdpBeta"
        )
        self.gdpKQ = try slotBuffer(
            checkedProduct([gdp.nQKHeads, gdp.numHouseholder, gdp.qkHeadDim], "gdpKQ"), "gdpKQ"
        )
        self.gdpQH = try slotBuffer(
            checkedProduct([gdp.nQKHeads, gdp.qkHeadDim], "gdpQH"), "gdpQH"
        )
        self.gdpOut = try slotBuffer(outDim, "gdpOut")
        self.gdpNormed = try slotBuffer(outDim, "gdpNormed")

        self.sparseQ = try slotBuffer(
            checkedProduct([config.nHeads, config.headDim], "sparseQ"), "sparseQ"
        )
        self.sparseK = try slotBuffer(
            checkedProduct([config.nKVHeads, config.headDim], "sparseK"), "sparseK"
        )
        self.sparseV = try slotBuffer(
            checkedProduct([config.nKVHeads, config.headDim], "sparseV"), "sparseV"
        )
        self.indexerQ = try slotBuffer(
            checkedProduct([dsa.nHeads, dsa.headDim], "indexerQ"), "indexerQ"
        )
        self.indexerKRaw = try slotBuffer(dsa.headDim, "indexerKRaw")
        self.indexerK = try slotBuffer(dsa.headDim, "indexerK")
        self.indexerW = try slotBuffer(dsa.nHeads, "indexerW")
        self.indexerQIn = try slotBuffer(dim, "indexerQIn")
        self.indexerScores = try slotBuffer(limit, "indexerScores")
        self.sparseLogits = try slotBuffer(
            checkedProduct([config.nHeads, min(dsa.topk, limit)], "sparseLogits"), "sparseLogits"
        )
        self.sparseAttention = try slotBuffer(
            checkedProduct([config.nHeads, config.headDim], "sparseAttention"), "sparseAttention"
        )

        self.routerLogits = try slotBuffer(moe.numExperts, "routerLogits")
        self.selectedExperts = try slotBuffer(moe.numExpertsPerTok, "selectedExperts")
        self.expertWeights = try slotBuffer(moe.numExpertsPerTok, "expertWeights")
        // Every group's slot indices and routing weights live in ONE buffer,
        // laid out back to back: the GPU reads a buffer when it executes, so
        // a per-group host write would race the groups already encoded.
        let groupSlots = try checkedProduct(
            [slots, moe.numExpertsPerTok, Self.maxBlockSlots], "expertSlotIndices"
        )
        self.expertSlotIndices = try intBuffer(groupSlots, "expertSlotIndices")
        self.expertSlotWeights = try floatBuffer(groupSlots, "expertSlotWeights")
        // The grouped form's descriptors: at most one group per (slot, expert)
        // selection, so `slots * numExpertsPerTok` of them, each with up to
        // `maxBlockSlots` slot rows.
        let groupCap = try checkedProduct([slots, moe.numExpertsPerTok], "groupCap")
        self.groupWeightOffsets = try uint64Buffer(groupCap, "groupWeightOffsets")
        self.groupScaleOffsets = try uint64Buffer(groupCap, "groupScaleOffsets")
        self.groupW2WeightOffsets = try uint64Buffer(groupCap, "groupW2WeightOffsets")
        self.groupW2ScaleOffsets = try uint64Buffer(groupCap, "groupW2ScaleOffsets")
        let groupSlotRows = try checkedProduct(
            [groupCap, Self.maxBlockSlots], "groupSlotIndices"
        )
        self.groupSlotIndices = try intBuffer(groupSlotRows, "groupSlotIndices")
        self.groupSlotWeights = try floatBuffer(groupSlotRows, "groupSlotWeights")
        self.groupIds = try intBuffer(groupCap, "groupIds")
        self.groupSlotOrder = try intBuffer(
            checkedProduct([slots, moe.numExpertsPerTok], "groupSlotOrder"), "groupSlotOrder"
        )
        self.expertPreGrouped = try floatBuffer(
            checkedProduct(
                [groupCap, Self.maxBlockSlots, moe.expertHiddenDim], "expertPreGrouped"
            ), "expertPreGrouped")
        self.routedAccumGrouped = try floatBuffer(
            checkedProduct(
                [groupCap, Self.maxBlockSlots, moe.expertLatentDim], "routedAccumGrouped"
            ), "routedAccumGrouped")
        self.routedInput = try slotBuffer(moe.expertLatentDim, "routedInput")
        self.routedAccum = try slotBuffer(moe.expertLatentDim, "routedAccum")
        self.expertPre = try slotBuffer(moe.expertHiddenDim, "expertPre")
        self.routedNormed = try slotBuffer(moe.expertLatentDim, "routedNormed")
        self.routedOut = try slotBuffer(dim, "routedOut")
        self.sharedPre = try slotBuffer(moe.expertHiddenDim, "sharedPre")
        self.sharedOut = try slotBuffer(dim, "sharedOut")
        self.densePre = try slotBuffer(config.hiddenDim, "densePre")

        var recurrent: [MTLBuffer] = []
        var convState: [MTLBuffer] = []
        var kCache: [MTLBuffer] = []
        var vCache: [MTLBuffer] = []
        var indexerKCache: [MTLBuffer] = []
        var selectedRows: [MTLBuffer] = []
        for block in config.blocks {
            if block.mixer == .gdp {
                recurrent.append(try floatBuffer(
                    checkedProduct([gdp.nVHeads, gdp.vHeadDim, gdp.qkHeadDim], "gdp recurrent"),
                    "gdp recurrent"
                ))
                convState.append(try floatBuffer(
                    checkedProduct([channels, gdp.convKernelSize - 1], "gdp conv"),
                    "gdp conv"
                ))
            } else {
                recurrent.append(try floatBuffer(1, "unused"))
                convState.append(try floatBuffer(1, "unused"))
            }
            if block.mixer == .sparse {
                kCache.append(try floatBuffer(
                    checkedProduct([limit, config.headDim], "sparse K"), "sparse K"
                ))
                vCache.append(try floatBuffer(
                    checkedProduct([limit, config.headDim], "sparse V"), "sparse V"
                ))
                indexerKCache.append(try floatBuffer(
                    checkedProduct([limit, dsa.headDim], "indexer K"), "indexer K"
                ))
                selectedRows.append(try floatBuffer(
                    checkedProduct([slots, min(dsa.topk, limit)], "selected rows"),
                    "selected rows"
                ))
            } else {
                kCache.append(try floatBuffer(1, "unused"))
                vCache.append(try floatBuffer(1, "unused"))
                indexerKCache.append(try floatBuffer(1, "unused"))
                selectedRows.append(try floatBuffer(1, "unused"))
            }
        }
        self.gdpRecurrent = recurrent
        self.gdpConvState = convState
        self.sparseKCache = kCache
        self.sparseVCache = vCache
        self.sparseIndexerK = indexerKCache
        self.sparseSelectedRows = selectedRows
    }

    // MARK: - Command buffer plumbing

    private func beginEncoding() throws -> MTLComputeCommandEncoder {
        guard let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw NemoChonkMetalError.allocationFailed("a command buffer")
        }
        pendingCommandBuffer = commandBuffer
        pendingEncoder = encoder
        return encoder
    }

    /// Commits the open command buffer and waits for it, so the host can read
    /// what it wrote. Every host readback (a router's logits, an indexer's
    /// scores, the logits) is one of these.
    private func flushAndWait() throws {
        guard let encoder = pendingEncoder, let commandBuffer = pendingCommandBuffer else { return }
        let label = stageLabel
        encoder.endEncoding()
        let hostCommit = DispatchTime.now().uptimeNanoseconds
        commandBuffer.commit()
        let waitStarted = DispatchTime.now().uptimeNanoseconds
        commandBuffer.waitUntilCompleted()
        let hostDone = DispatchTime.now().uptimeNanoseconds
        if recordsTimeline {
            timeline.append(TimelineEntry(
                label: label, hostCommit: hostCommit, hostDone: hostDone,
                gpuStart: Self.nanoseconds(commandBuffer.gpuStartTime),
                gpuEnd: Self.nanoseconds(commandBuffer.gpuEndTime)))
        }
        if recordsStageTiming {
            waitNanoseconds += hostDone - waitStarted
            let start = commandBuffer.gpuStartTime
            let end = commandBuffer.gpuEndTime
            if end > start {
                let key = blockLabel == "position" ? label : "\(blockLabel):\(label)"
                stageTiming[key, default: 0] += UInt64((end - start) * 1_000_000_000)
            }
            flushCount += 1
        }
        // Clear the pending pair BEFORE throwing: the encoder has ENDED, and
        // `runBlock`'s catch calls `abortEncoding()`, which would `endEncoding()`
        // an already-ended encoder (a Metal validation assertion that masks the
        // Swift error). `abortEncoding` is idempotent too, but the state has to
        // be right here as well.
        pendingEncoder = nil
        pendingCommandBuffer = nil
        if let error = commandBuffer.error {
            // The committed-without-wait buffers are still in flight and their
            // errors must not be lost: drain them (and report the first error,
            // which is this one).
            drainCommittedOrLog()
            throw error
        }
        try drainCommitted()
    }

    /// Command buffers committed WITHOUT a wait, so the GPU runs them while
    /// the host does other work. The queue is in-order, so the next
    /// `flushAndWait` drains them; they are kept for their errors and their
    /// windows.
    private var committedBuffers: [(
        buffer: MTLCommandBuffer, label: String, blockLabel: String, hostCommit: UInt64
    )] = []

    /// The committed router buffer of the MoE block being encoded, when the
    /// router was hoisted ahead of the mixer. `encodeMoE` waits for it (and
    /// only it) after queuing the router-independent prefix behind it.
    private var routerBuffer: MTLCommandBuffer?

    /// Ends the open encoder and commits WITHOUT waiting, returning the
    /// committed buffer so a caller can wait for it specifically.
    ///
    /// The MoE block commits the router buffer before the mixer, the
    /// router-independent prefix before waiting for the router, and the routed
    /// experts before the rest of the block. The queue is in-order, so a
    /// buffer that follows cannot start before the one before it finishes and
    /// the arithmetic is unchanged.
    @discardableResult
    private func commitWithoutWaiting() throws -> MTLCommandBuffer? {
        guard let encoder = pendingEncoder, let commandBuffer = pendingCommandBuffer else {
            return nil
        }
        encoder.endEncoding()
        let hostCommit = DispatchTime.now().uptimeNanoseconds
        commandBuffer.commit()
        if recordsStageTiming { flushCount += 1 }
        committedBuffers.append((commandBuffer, stageLabel, blockLabel, hostCommit))
        pendingEncoder = nil
        pendingCommandBuffer = nil
        return commandBuffer
    }

    /// Waits for ONE committed buffer and every buffer committed before it,
    /// leaving later ones in flight.
    ///
    /// This is how the MoE block waits for the router's selection without
    /// waiting for the router-independent prefix that was queued behind it:
    /// the queue is in-order, so the router buffer completing means the
    /// buffers before it completed, and the prefix buffer keeps running on the
    /// GPU while the host reads the selection, fills the arena and encodes the
    /// routed experts.
    private func waitForCommitted(_ buffer: MTLCommandBuffer?) throws {
        guard let buffer else { return }
        guard let index = committedBuffers.firstIndex(where: { $0.buffer === buffer }) else {
            // Already drained by an intervening `flushAndWait` (a sparse
            // mixer's indexer top-k, or a parity seam): it completed.
            return
        }
        let outstanding = Array(committedBuffers[...index])
        committedBuffers.removeFirst(index + 1)
        try waitForBuffers(outstanding)
    }

    /// Waits for and checks every buffer committed without a wait.
    private func drainCommitted() throws {
        guard !committedBuffers.isEmpty else { return }
        let outstanding = committedBuffers
        committedBuffers.removeAll(keepingCapacity: true)
        try waitForBuffers(outstanding)
    }

    private func waitForBuffers(_ outstanding: [(
        buffer: MTLCommandBuffer, label: String, blockLabel: String, hostCommit: UInt64
    )]) throws {
        // Wait for EVERY buffer before throwing: a `throw` on the first error
        // left the later buffers unwaited (their errors dropped, and their
        // writes still landing after the caller had moved on).
        var firstError: Error?
        for entry in outstanding {
            let waitStarted = DispatchTime.now().uptimeNanoseconds
            entry.buffer.waitUntilCompleted()
            let hostDone = DispatchTime.now().uptimeNanoseconds
            if recordsTimeline {
                timeline.append(TimelineEntry(
                    label: entry.label, hostCommit: entry.hostCommit, hostDone: hostDone,
                    gpuStart: Self.nanoseconds(entry.buffer.gpuStartTime),
                    gpuEnd: Self.nanoseconds(entry.buffer.gpuEndTime)))
            }
            if recordsStageTiming {
                waitNanoseconds += hostDone - waitStarted
                let start = entry.buffer.gpuStartTime
                let end = entry.buffer.gpuEndTime
                if end > start {
                    let key = entry.blockLabel == "position"
                        ? entry.label : "\(entry.blockLabel):\(entry.label)"
                    stageTiming[key, default: 0] += UInt64((end - start) * 1_000_000_000)
                }
            }
            if firstError == nil, let error = entry.buffer.error { firstError = error }
        }
        if let firstError { throw firstError }
    }

    /// Closes the open encoder without committing, for an error path.
    ///
    /// Idempotent: `flushAndWait` clears the pending pair before it throws, so
    /// a catch that calls this afterwards finds nothing to end. Ending an
    /// already-ended encoder is a Metal validation assertion, which would hide
    /// the real error behind a crash.
    private func abortEncoding() {
        if let encoder = pendingEncoder {
            encoder.endEncoding()
        }
        pendingEncoder = nil
        pendingCommandBuffer = nil
        routerBuffer = nil
    }

    /// A threadgroup staging length the device accepts.
    ///
    /// Metal requires `setThreadgroupMemoryLength` to be a multiple of 16 bytes.
    /// The reduction helpers index their shared array from the front
    /// (`shared[tid / 32]`), so rounding the tail up costs nothing and is what
    /// every shipped dispatch does. The driver runs an unrounded length;
    /// Xcode's Metal API Validation rejects it by name, which is how a real
    /// Debug turn died on `length(8) must be a multiple of 16 bytes`.
    /// `DeepSeekV41MetalForward` carries the same rounding for the same reason.
    static func threadgroupBytes(_ bytes: Int) -> Int {
        (bytes + 15) / 16 * 16
    }

    /// Threadgroup staging the MoE router needs for `numExperts`:
    /// `2 * numExperts` floats plus the 32 keys + 32 indices cross-warp
    /// reduction, rounded to the device's 16-byte granularity. At 4,064
    /// experts this is 32,768 bytes, which is the limit most Apple GPUs
    /// enforce, and 4,065 rounds to 32,784; `init` refuses the device graph
    /// when the staging exceeds the device's own limit.
    static func routerStagingBytes(numExperts: Int) -> Int {
        threadgroupBytes(2 * max(0, numExperts) * MemoryLayout<Float>.stride + 64 * 4)
    }

    /// Byte offset of one position's copy of a `width`-wide vector in a
    /// slot-major working buffer. The same rule `DeepSeekV41`'s workspace
    /// applies, so a slot index out of range clamps rather than reading a
    /// neighbour's bytes.
    static func slotOffset(_ slot: Int, width: Int) -> Int {
        slotElement(slot, width: width) * MemoryLayout<Float>.stride
    }

    /// The same position in ELEMENTS, for the kernels that take a float index
    /// as a `constant` argument rather than a buffer offset.
    static func slotElement(_ slot: Int, width: Int) -> Int {
        min(max(slot, 0), max(0, maxBlockSlots - 1)) * width
    }

    /// The staging a reduction over `lanes` threads needs: one float per SIMD
    /// group, rounded to the device's 16-byte granularity.
    ///
    /// Every reduction site in this graph goes through this, so the rounding
    /// cannot be forgotten at one of them: a 64-thread threadgroup asks for 8
    /// bytes, and four of the seven sites dispatch with 64 lanes.
    static func reductionStagingBytes(lanes: Int) -> Int {
        // ceil(lanes / 32), not lanes / 32: a threadgroup whose lane count is
        // not a multiple of 32 still has a trailing partial SIMD group, and
        // `simdIdx` can reach that index.
        threadgroupBytes(((max(1, lanes) + 31) / 32) * MemoryLayout<Float>.stride)
    }

    /// The staging the block GEMV needs: one float per (SIMD group, position),
    /// rounded to the device's 16-byte granularity.
    static func blockReductionStagingBytes(lanes: Int, slots: Int) -> Int {
        threadgroupBytes(
            ((max(1, lanes) + 31) / 32) * max(1, slots) * MemoryLayout<Float>.stride
        )
    }

    /// The eight-position form, which is what `bf16_gemv_rows8` stages.
    static func blockReductionStagingBytes(lanes: Int) -> Int {
        blockReductionStagingBytes(lanes: lanes, slots: maxBlockSlots)
    }

    private func pipeline(_ name: String) throws -> MTLComputePipelineState {
        guard let state = pipelines[name] else {
            throw NemoChonkMetalError.missingPipeline(name)
        }
        // The kernel name is only read by the per-kernel dispatch counter,
        // which is gated on `recordsStageTiming`: assigning a String on every
        // one of a 256-position prefill's ~341k dispatches is pure cost when
        // the counter is off.
        if recordsStageTiming {
            currentKernelName = name
        }
        return state
    }

    private func dispatch(
        _ encoder: MTLComputeCommandEncoder, threads: Int, perGroup: Int = 256
    ) {
        guard threads > 0 else { return }
        // `dispatchCount` is one integer increment and is read by tests that
        // run with stage timing OFF (`testWhichBatchedKernelPays` counts
        // dispatches per toggle), so it is always kept. The string-keyed
        // dictionary is the expensive part -- a 256-position prefill encodes
        // ~341k dispatches -- so only that is gated on `recordsStageTiming`.
        dispatchCount += 1
        if recordsStageTiming {
            dispatchesByKernel[currentKernelName, default: 0] += 1
        }
        encoder.dispatchThreads(
            MTLSize(width: threads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(perGroup, threads), height: 1, depth: 1)
        )
    }

    private func dispatch(
        _ encoder: MTLComputeCommandEncoder, groups: Int, perGroup: Int
    ) {
        guard groups > 0 else { return }
        dispatchCount += 1
        if recordsStageTiming {
            dispatchesByKernel[currentKernelName, default: 0] += 1
        }
        encoder.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: perGroup, height: 1, depth: 1)
        )
    }

    /// One BF16 GEMV: `output[outDim] = W[outDim][inDim] * input[inDim]`.
    ///
    /// `bf16_gemv_rows` (a threadgroup per output row, lanes striding the
    /// reduction) rather than the one-thread form: a warp's loads are adjacent
    /// instead of a row apart, which is the difference between a coalesced
    /// stream and 32 sectors per 32 bytes requested.
    ///
    /// With `slots > 1` this is `nemo_bf16_gemv_rows8`: one threadgroup per
    /// output row streaming the row ONCE for every position in the block. The
    /// input and output are slot-major (`[slot][width]`), which is exactly
    /// what `inputRowStride`/`outputRowStride` address, so a block of eight
    /// reads a 3,072-wide projection once instead of eight times.
    ///
    /// The two forms are the same arithmetic in the same lane order, but the
    /// compiler contracts the eight-position loop's multiply-adds differently
    /// from the one-position loop's, so slots 1..7 can differ from the
    /// per-position path by 1 ULP. The parity gate is the calibrated one
    /// (expert ids and indexer rows exact, streams within 2 BF16 ULPs, logits
    /// argmax and top-5 exact, max abs <= 0.5), not bit-identity.
    private func encodeGemv(
        _ encoder: MTLComputeCommandEncoder,
        weight name: String,
        inDim: Int, outDim: Int,
        input: MTLBuffer, output: MTLBuffer,
        inputOffset: Int = 0, outputOffset: Int = 0,
        slots: Int = 1
    ) throws {
        let tensor = try weights.tensor(name)
        let lanes = 64
        var weightOffset = tensor.offset
        var inDimension = UInt32(inDim)
        var outDimension = UInt32(outDim)
        if slots > 1 {
            var slotCount = UInt32(slots)
            var inStride = UInt32(inDim)
            var outStride = UInt32(outDim)
            if usesTwoRowGemv {
                encoder.setComputePipelineState(try pipeline(NemoChonkKernels.bf16GemvRows8Pair))
                encoder.setBuffer(tensor.buffer, offset: 0, index: 0)
                encoder.setBuffer(input, offset: inputOffset, index: 1)
                encoder.setBuffer(output, offset: outputOffset, index: 2)
                encoder.setBytes(&weightOffset, length: 8, index: 3)
                encoder.setBytes(&inDimension, length: 4, index: 4)
                encoder.setBytes(&outDimension, length: 4, index: 5)
                encoder.setBytes(&inStride, length: 4, index: 6)
                encoder.setBytes(&outStride, length: 4, index: 7)
                encoder.setBytes(&slotCount, length: 4, index: 8)
                encoder.setThreadgroupMemoryLength(
                    Self.blockReductionStagingBytes(lanes: lanes, slots: 2 * Self.maxBlockSlots),
                    index: 0)
                dispatch(encoder, groups: (outDim + 1) / 2, perGroup: lanes)
                return
            }
            encoder.setComputePipelineState(try pipeline(NemoChonkKernels.bf16GemvRows8))
            encoder.setBuffer(tensor.buffer, offset: 0, index: 0)
            encoder.setBuffer(input, offset: inputOffset, index: 1)
            encoder.setBuffer(output, offset: outputOffset, index: 2)
            encoder.setBytes(&weightOffset, length: 8, index: 3)
            encoder.setBytes(&inDimension, length: 4, index: 4)
            encoder.setBytes(&outDimension, length: 4, index: 5)
            encoder.setBytes(&inStride, length: 4, index: 6)
            encoder.setBytes(&outStride, length: 4, index: 7)
            encoder.setBytes(&slotCount, length: 4, index: 8)
            encoder.setThreadgroupMemoryLength(
                Self.blockReductionStagingBytes(lanes: lanes), index: 0)
            dispatch(encoder, groups: outDim, perGroup: lanes)
            return
        }
        var zero: UInt32 = 0
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.bf16GemvRows))
        encoder.setBuffer(tensor.buffer, offset: 0, index: 0)
        encoder.setBuffer(input, offset: inputOffset, index: 1)
        encoder.setBuffer(output, offset: outputOffset, index: 2)
        encoder.setBytes(&weightOffset, length: 8, index: 3)
        encoder.setBytes(&inDimension, length: 4, index: 4)
        encoder.setBytes(&outDimension, length: 4, index: 5)
        encoder.setBytes(&zero, length: 4, index: 6)
        encoder.setBytes(&zero, length: 4, index: 7)
        encoder.setThreadgroupMemoryLength(Self.reductionStagingBytes(lanes: lanes), index: 0)
        dispatch(encoder, groups: outDim, perGroup: lanes)
    }

    /// One MXFP4 GEMV over a routed expert's packed bank.
    ///
    /// The coalesced form: one threadgroup per output row, lanes striding the
    /// blocks. The one-thread form dispatches `outDim` threads (768 for an
    /// expert's w2), which is three threadgroups on a 40-core GPU and measured
    /// 17 GB/s against 550 GB/s for the same GPU on `bf16_gemv_rows`.
    private func encodeExpertGemv(
        _ encoder: MTLComputeCommandEncoder,
        bank: NemoChonkExpertBank,
        inDim: Int, outDim: Int,
        input: MTLBuffer, output: MTLBuffer,
        inputOffset: Int = 0, outputOffset: Int = 0
    ) throws {
        var weightOffset = bank.weightOffset
        var scaleOffset = bank.scaleOffset
        var inDimension = UInt32(inDim)
        var outDimension = UInt32(outDim)
        let lanes = 64
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.mxfp4GemvRows))
        encoder.setBuffer(bank.weight, offset: 0, index: 0)
        encoder.setBuffer(bank.scale, offset: 0, index: 1)
        encoder.setBuffer(input, offset: inputOffset, index: 2)
        encoder.setBuffer(output, offset: outputOffset, index: 3)
        encoder.setBytes(&weightOffset, length: 8, index: 4)
        encoder.setBytes(&scaleOffset, length: 8, index: 5)
        encoder.setBytes(&inDimension, length: 4, index: 6)
        encoder.setBytes(&outDimension, length: 4, index: 7)
        encoder.setThreadgroupMemoryLength(Self.reductionStagingBytes(lanes: lanes), index: 0)
        dispatch(encoder, groups: outDim, perGroup: lanes)
    }

    /// One MXFP4 down projection folded into an accumulator:
    /// `accum += routingWeight * (W * input)`.
    ///
    /// The coalesced form, and the shape that needed it most: w2 is 768 rows of
    /// 4,096 columns, so the one-thread form was 768 threads -- three
    /// threadgroups -- each walking 128 blocks, and measured 17 GB/s.
    private func encodeExpertDownAccumulate(
        _ encoder: MTLComputeCommandEncoder,
        bank: NemoChonkExpertBank,
        inDim: Int, outDim: Int,
        input: MTLBuffer, accumulator: MTLBuffer, routingWeight: Float,
        inputOffset: Int = 0, accumulatorOffset: Int = 0
    ) throws {
        var weightOffset = bank.weightOffset
        var scaleOffset = bank.scaleOffset
        var inDimension = UInt32(inDim)
        var outDimension = UInt32(outDim)
        var weight = routingWeight
        let lanes = 64
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.mxfp4DownAccumulateRows))
        encoder.setBuffer(bank.weight, offset: 0, index: 0)
        encoder.setBuffer(bank.scale, offset: 0, index: 1)
        encoder.setBuffer(input, offset: inputOffset, index: 2)
        encoder.setBuffer(accumulator, offset: accumulatorOffset, index: 3)
        encoder.setBytes(&weightOffset, length: 8, index: 4)
        encoder.setBytes(&scaleOffset, length: 8, index: 5)
        encoder.setBytes(&inDimension, length: 4, index: 6)
        encoder.setBytes(&outDimension, length: 4, index: 7)
        encoder.setBytes(&weight, length: 4, index: 8)
        encoder.setThreadgroupMemoryLength(Self.reductionStagingBytes(lanes: lanes), index: 0)
        dispatch(encoder, groups: outDim, perGroup: lanes)
    }

    /// One MXFP4 GEMV over a routed expert's bank, weight-stationary: the
    /// weight row is read ONCE for every position in the block that routes to
    /// this expert.
    ///
    /// `slotIndices` names those positions in the slot-major working buffers,
    /// and `slotCount` (1...8) picks the kernel: the count is a template
    /// parameter, so the per-slot guards vanish and the weight load hoists out
    /// of the slot loop. The accumulation order is `encodeExpertGemv`'s
    /// exactly, so the output is bit-identical to the per-position kernel's.
    private func encodeExpertGemvSlots(
        _ encoder: MTLComputeCommandEncoder,
        bank: NemoChonkExpertBank,
        inDim: Int, outDim: Int,
        input: MTLBuffer, output: MTLBuffer,
        slotIndicesOffset: Int, slotCount: Int
    ) throws {
        var weightOffset = bank.weightOffset
        var scaleOffset = bank.scaleOffset
        var inDimension = UInt32(inDim)
        var outDimension = UInt32(outDim)
        let lanes = 64
        encoder.setComputePipelineState(
            try pipeline(NemoChonkKernels.mxfp4GemvSlots(slotCount)))
        encoder.setBuffer(bank.weight, offset: 0, index: 0)
        encoder.setBuffer(bank.scale, offset: 0, index: 1)
        encoder.setBuffer(input, offset: 0, index: 2)
        encoder.setBuffer(output, offset: 0, index: 3)
        encoder.setBytes(&weightOffset, length: 8, index: 4)
        encoder.setBytes(&scaleOffset, length: 8, index: 5)
        encoder.setBytes(&inDimension, length: 4, index: 6)
        encoder.setBytes(&outDimension, length: 4, index: 7)
        encoder.setBuffer(expertSlotIndices, offset: slotIndicesOffset, index: 8)
        encoder.setThreadgroupMemoryLength(
            Self.blockReductionStagingBytes(lanes: lanes, slots: slotCount), index: 0)
        dispatch(encoder, groups: outDim, perGroup: lanes)
    }

    /// The same, for the down projection written to a per-group partial row:
    /// `partial[group * 8 + slot] = slotWeight[i] * (W * input[slot])`.
    private func encodeExpertDownAccumulateSlots(
        _ encoder: MTLComputeCommandEncoder,
        bank: NemoChonkExpertBank,
        inDim: Int, outDim: Int,
        input: MTLBuffer, accumulator: MTLBuffer,
        slotIndicesOffset: Int, slotWeightsOffset: Int, slotCount: Int,
        group: Int
    ) throws {
        var weightOffset = bank.weightOffset
        var scaleOffset = bank.scaleOffset
        var inDimension = UInt32(inDim)
        var outDimension = UInt32(outDim)
        var groupValue = UInt32(group)
        let lanes = 64
        encoder.setComputePipelineState(
            try pipeline(NemoChonkKernels.mxfp4DownAccumulateSlots(slotCount)))
        encoder.setBuffer(bank.weight, offset: 0, index: 0)
        encoder.setBuffer(bank.scale, offset: 0, index: 1)
        encoder.setBuffer(input, offset: 0, index: 2)
        encoder.setBuffer(accumulator, offset: 0, index: 3)
        encoder.setBytes(&weightOffset, length: 8, index: 4)
        encoder.setBytes(&scaleOffset, length: 8, index: 5)
        encoder.setBytes(&inDimension, length: 4, index: 6)
        encoder.setBytes(&outDimension, length: 4, index: 7)
        encoder.setBuffer(expertSlotIndices, offset: slotIndicesOffset, index: 8)
        encoder.setBuffer(expertSlotWeights, offset: slotWeightsOffset, index: 9)
        encoder.setBytes(&groupValue, length: 4, index: 10)
        encoder.setThreadgroupMemoryLength(
            Self.blockReductionStagingBytes(lanes: lanes, slots: slotCount), index: 0)
        dispatch(encoder, groups: outDim, perGroup: lanes)
    }

    // MARK: - Position forward

    /// Drops the sequence so the next forward starts at position 0.
    ///
    /// Drains any committed-without-wait buffers first (so their errors are
    /// not lost and their writes do not land after the zeroing), and reports a
    /// command buffer error by name rather than ignoring it: a zero that never
    /// ran would leave the previous sequence's state in place.
    public func reset() {
        executionLock.lock()
        defer { executionLock.unlock() }
        drainCommittedOrLog()
        _storedPositions = 0
        _tokenHistory.removeAll(keepingCapacity: true)
        replayCursor = 0
        routerBuffer = nil
        routerSelections.removeAll()
        indexerSelections.removeAll()
        // The replay seam's recorded selections are a property of the SEQUENCE,
        // not of the executor: leaving them behind made a reset executor
        // replay the previous sequence's routing.
        recordedRouterSelections.removeAll()
        lastHidden = []
        for buffer in gdpRecurrent { zero(buffer) }
        for buffer in gdpConvState { zero(buffer) }
        for buffer in sparseKCache { zero(buffer) }
        for buffer in sparseVCache { zero(buffer) }
        for buffer in sparseIndexerK { zero(buffer) }
        zero(streams)
    }

    /// Drops the sequence WITHOUT zeroing the buffers, for an error path.
    ///
    /// `reset()` zeroes every state buffer with its own command buffers, which
    /// is not safe from inside a failed block's catch (the queue may still hold
    /// the failed work). Dropping the position and the token history is what
    /// makes the next turn re-prefill from position 0: `reusablePrefix` answers
    /// 0 for an empty history, every position-taking entry point refuses a
    /// position that is not `storedPositions` (0), and `NemoChonkTurnRunner.run`
    /// calls `reset()` (which zeroes the state) when the reusable prefix is 0.
    ///
    /// Internal rather than private so `NemoChonkDeviceResumeTests` can pin
    /// the state it drops without provoking a GPU error.
    func invalidateSequence() {
        executionLock.lock()
        defer { executionLock.unlock() }
        _storedPositions = 0
        _tokenHistory.removeAll(keepingCapacity: true)
        replayCursor = 0
        routerBuffer = nil
        routerSelections.removeAll()
        indexerSelections.removeAll()
        // The replay seam's recorded selections are a property of the
        // sequence: leaving them behind made a reset executor replay the
        // previous sequence's routing.
        recordedRouterSelections.removeAll()
        lastHidden = []
    }

    /// `drainCommitted()`, with a failed command buffer reported through
    /// `reset()`'s non-throwing contract: logged, and the state is dropped
    /// anyway.
    private func drainCommittedOrLog() {
        do {
            try drainCommitted()
        } catch {
            DiagLog.warning("nemochonk.device", "draining committed buffers failed: \(error)")
        }
    }

    /// Installs the routed-expert arena. The reader is opened over the
    /// checkpoint's shard files, in shard-index order.
    public func installExpertArena(
        capacity: Int, shardURLs: [URL]
    ) throws {
        executionLock.lock()
        defer { executionLock.unlock() }
        guard let geometry = NemoChonkExpertSlotGeometry.make(config: config) else {
            throw NemoChonkArenaError.noSlotBuffer
        }
        // The mapped-shard fast path needs one whole-file buffer per shard
        // file, in shard order. A segmented model (a shard larger than the
        // device's maxBufferLength) renumbers its buffers, so its mapping does
        // not correspond to the file list and is not offered at all -- the
        // reader's own check would catch a partial buffer but not a whole
        // buffer of a different file.
        var mappedShards: [Int: NemoChonkArenaShardReader.MappedShard] = [:]
        let candidateShards = weights.mappedShards
        if candidateShards.count == shardURLs.count,
           candidateShards.keys.allSatisfy({ $0 >= 0 && $0 < shardURLs.count }) {
            mappedShards = candidateShards
        }
        let reader = try NemoChonkArenaShardReader(
            urls: shardURLs, mappedShards: mappedShards)
        reader.usesMappedRead = usesMappedExpertFill
        let arena = try NemoChonkExpertArena(
            capacity: capacity, geometry: geometry, device: device
        )
        expertArena = arena
        arenaReader = reader
    }

    /// Removes the arena; the routed experts fall back to the shard mappings.
    public func removeExpertArena() {
        executionLock.lock()
        defer { executionLock.unlock() }
        expertArena = nil
        arenaReader = nil
    }

    private func zero(_ buffer: MTLBuffer) {
        let count = buffer.length / MemoryLayout<Float>.stride
        guard count > 0, let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        do {
            encoder.setComputePipelineState(try pipeline(NemoChonkKernels.clear))
            encoder.setBuffer(buffer, offset: 0, index: 0)
            var n = UInt32(count)
            encoder.setBytes(&n, length: 4, index: 1)
            dispatch(encoder, threads: count)
            encoder.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error {
                DiagLog.warning("nemochonk.device", "zeroing a buffer failed: \(error)")
            }
        } catch {
            encoder.endEncoding()
            DiagLog.warning("nemochonk.device", "zeroing a buffer failed: \(error)")
        }
    }

    /// How much of `promptTokenIds` this sequence provably holds.
    ///
    /// The same rule the host sequence state applies, for the same reason: the
    /// token history is the authority, and the answer is either the WHOLE
    /// stored sequence or nothing, because the GDP recurrence cannot be
    /// unwound. A prompt that is EXACTLY the stored sequence returns 0 (the
    /// last prompt position is always run, and skipping the rest would need an
    /// exact rewind the product state cannot provide); a longer prompt whose
    /// prefix is the stored sequence returns `stored`.
    public func reusablePrefix(proposedPrefix: Int, promptTokenIds: [Int]) -> Int {
        executionLock.lock()
        defer { executionLock.unlock() }
        let stored = _storedPositions
        guard stored > 0, _tokenHistory.count == stored else { return 0 }
        let cap = max(0, min(proposedPrefix, stored, promptTokenIds.count - 1))
        guard cap == stored else { return 0 }
        for index in 0..<stored where _tokenHistory[index] != promptTokenIds[index] {
            return 0
        }
        return stored
    }

    /// Only the no-op target is exact: the GDP recurrence cannot be unwound.
    public func rollbackIsExact(to positions: Int) -> Bool {
        executionLock.lock()
        defer { executionLock.unlock() }
        return positions == _storedPositions
    }

    /// A shorter target is not reachable exactly, so this is `reset()`.
    public func rollback(to positions: Int) {
        executionLock.lock()
        defer { executionLock.unlock() }
        guard positions == _storedPositions else {
            reset()
            return
        }
    }

    /// Runs one position and returns its logits.
    public func forwardToken(_ token: Int, position: Int) throws -> [Float] {
        executionLock.lock()
        defer { executionLock.unlock() }
        guard position == _storedPositions else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is not the sequence tail \(_storedPositions)"
            )
        }
        guard position < positionLimit else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is past the provisioned limit \(positionLimit)"
            )
        }
        guard token >= 0, token < config.vocabSize else {
            throw NemoChonkForwardError.unsupported("token id \(token) is outside the vocabulary")
        }
        return try runBlock(tokens: [token], rows: [:], head: true)!
    }

    /// Runs one position WITHOUT the output head, for a prefill position whose
    /// logits are never sampled.
    ///
    /// The head is the `vocabSize` projection -- 262,144 x 3,072 BF16, 1.61 GB
    /// -- and measured 4.3 ms of a position on the published checkpoint. A
    /// prompt of N positions samples only the last one's logits, so the other
    /// N-1 heads are computed and thrown away; a 256-position prefill pays
    /// ~1.1 s for logits nobody reads.
    ///
    /// Everything else is identical to `forwardToken`: the trunk runs, the
    /// position and the token history advance, and `lastHidden` is kept. Only
    /// the head and its readback are skipped.
    public func forwardTokenWithoutHead(_ token: Int, position: Int) throws {
        executionLock.lock()
        defer { executionLock.unlock() }
        guard position == _storedPositions else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is not the sequence tail \(_storedPositions)"
            )
        }
        guard position < positionLimit else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is past the provisioned limit \(positionLimit)"
            )
        }
        guard token >= 0, token < config.vocabSize else {
            throw NemoChonkForwardError.unsupported("token id \(token) is outside the vocabulary")
        }
        _ = try runBlock(tokens: [token], rows: [:], head: false)
    }

    /// The same skip for an image row.
    public func forwardEmbeddingRowWithoutHead(
        _ row: [Float], token: Int, position: Int
    ) throws {
        executionLock.lock()
        defer { executionLock.unlock() }
        guard position == _storedPositions else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is not the sequence tail \(_storedPositions)"
            )
        }
        guard position < positionLimit else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is past the provisioned limit \(positionLimit)"
            )
        }
        guard row.count == config.dim else {
            throw NemoChonkForwardError.shapeMismatch(
                "an image row is \(row.count) wide, expected \(config.dim)"
            )
        }
        _ = try runBlock(tokens: [token], rows: [0: row], head: false)
    }

    /// Runs one position from an explicit embedding row -- an image row the
    /// vision tower produced -- instead of the token's embedding.
    ///
    /// The reference replaces the `[IMG]` positions of the embedding matrix
    /// with the tower's rows before the three-stream repeat; nothing else in
    /// the text model knows about images.
    public func forwardEmbeddingRow(
        _ row: [Float], token: Int, position: Int
    ) throws -> [Float] {
        executionLock.lock()
        defer { executionLock.unlock() }
        guard position == _storedPositions else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is not the sequence tail \(_storedPositions)"
            )
        }
        guard position < positionLimit else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is past the provisioned limit \(positionLimit)"
            )
        }
        guard row.count == config.dim else {
            throw NemoChonkForwardError.shapeMismatch(
                "an image row is \(row.count) wide, expected \(config.dim)"
            )
        }
        return try runBlock(tokens: [token], rows: [0: row], head: true)!
    }

    /// Runs a BLOCK of consecutive positions and returns the LAST position's
    /// logits.
    ///
    /// This is the prefill path: `NemoChonkTurnRunner` calls it once per block
    /// instead of once per position. The dense half of the graph -- every BF16
    /// projection, the norms, the router's logits, the indexer's projections --
    /// runs once for the whole block, so a 3,072-wide projection is read once
    /// per eight positions rather than once per position. A block of one
    /// position is the decode path and runs the same code with `slots = 1`.
    ///
    /// `rows` maps a position's index WITHIN the block to an explicit
    /// embedding row (an image row); every other position embeds its token.
    ///
    /// The block must be the sequence tail and must fit the provisioned limit;
    /// a block wider than `maxBlockSlots` is refused rather than split, because
    /// splitting is the caller's decision about where the block boundary goes.
    public func forwardBlock(
        tokens: [Int], rows: [Int: [Float]] = [:], needsLogits: Bool = true
    ) throws -> [Float]? {
        executionLock.lock()
        defer { executionLock.unlock() }
        guard !tokens.isEmpty else {
            throw NemoChonkForwardError.unsupported("a block of zero positions")
        }
        guard tokens.count <= Self.maxBlockSlots else {
            throw NemoChonkForwardError.unsupported(
                "a block of \(tokens.count) positions exceeds the kernel's \(Self.maxBlockSlots)"
            )
        }
        guard _storedPositions <= positionLimit - tokens.count else {
            throw NemoChonkForwardError.unsupported(
                "a block at \(_storedPositions) of \(tokens.count) is past the provisioned limit \(positionLimit)"
            )
        }
        for token in tokens where token < 0 || token >= config.vocabSize {
            throw NemoChonkForwardError.unsupported("token id \(token) is outside the vocabulary")
        }
        for (slot, _) in rows where slot < 0 || slot >= tokens.count {
            throw NemoChonkForwardError.unsupported(
                "an image row at block slot \(slot) is outside the block"
            )
        }
        for row in rows.values where row.count != config.dim {
            throw NemoChonkForwardError.shapeMismatch(
                "an image row is \(row.count) wide, expected \(config.dim)"
            )
        }
        return try runBlock(tokens: tokens, rows: rows, head: needsLogits)
    }

    /// The one place a block is encoded: seed the streams, run the trunk, run
    /// the head when asked, and advance the sequence.
    ///
    /// `head` runs the output head for the LAST position only. The other
    /// positions' logits are never sampled, and the head is 1.61 GB of weights.
    private func runBlock(
        tokens: [Int], rows: [Int: [Float]], head: Bool
    ) throws -> [Float]? {
        let slots = tokens.count
        let base = _storedPositions
        let positions = (0..<slots).map { base + $0 }
        _ = try beginEncoding()
        do {
            let encoder = try currentEncoder()
            for slot in 0..<slots {
                if let row = rows[slot] {
                    try encodeStreamsFromRow(encoder, row: row, slot: slot)
                } else {
                    try encodeEmbedding(encoder, token: tokens[slot], slot: slot)
                }
            }
            try encodeTrunk(positions: positions)
            if head {
                let last = Self.slotOffset(slots - 1, width: config.dim)
                try encodeHead(try currentEncoder(), hiddenOffset: last)
            }
            stageLabel = "head"
            try flushAndWait()
        } catch {
            // An encoder left open is a Metal assertion in dealloc, which
            // would hide the real error behind a crash. Close it first.
            abortEncoding()
            // A mid-block throw leaves earlier no-wait commits in
            // `committedBuffers`, never drained, while `storedPositions` and
            // `tokenHistory` still name the pre-block sequence: the cached
            // executor is reused next turn, so a retry at the same position
            // would host-write `streams` under a still-running prefix buffer,
            // and `reusablePrefix` could certify partially advanced GDP/conv/
            // cache state as valid. Drain them and drop the sequence.
            drainCommittedOrLog()
            invalidateSequence()
            throw error
        }

        let lastSlot = Self.slotOffset(slots - 1, width: config.dim)
        lastHidden = readBack(hidden, count: config.dim, offset: lastSlot)
        let output = head ? readBack(logits, count: config.vocabSize) : nil
        _storedPositions = base + slots
        _tokenHistory.append(contentsOf: tokens)
        return output
    }

    /// Seeds the three streams from an explicit row: the same repeat the
    /// embedding kernel does, from a host buffer.
    private func encodeStreamsFromRow(
        _ encoder: MTLComputeCommandEncoder, row: [Float], slot: Int = 0
    ) throws {
        let dim = config.dim
        let residuals = config.wideResidual.numResiduals
        let width = residuals * dim
        let pointer = streams.contents().bindMemory(
            to: Float.self, capacity: Self.maxBlockSlots * width)
        let base = Self.slotElement(slot, width: width)
        for s in 0..<residuals {
            for i in 0..<dim { pointer[base + s * dim + i] = row[i] }
        }
        _ = encoder
    }

    private func readBack(_ buffer: MTLBuffer, count: Int, offset: Int = 0) -> [Float] {
        let pointer = buffer.contents().bindMemory(to: Float.self, capacity: offset / 4 + count)
        return Array(UnsafeBufferPointer(start: pointer + offset / 4, count: count))
    }

    private func readBackInts(_ buffer: MTLBuffer, count: Int, offset: Int = 0) -> [Int] {
        let pointer = buffer.contents().bindMemory(to: Int32.self, capacity: offset / 4 + count)
        return (0..<count).map { Int(pointer[offset / 4 + $0]) }
    }

    /// Seeds the three streams from the embedding row of one position.
    ///
    /// `slot` is the position's place in the block's slot-major buffers: the
    /// streams are `[slot][residual][dim]`, so the seed writes at the slot's
    /// base and the kernel's own `s * dim` stride stays inside the slot.
    private func encodeEmbedding(
        _ encoder: MTLComputeCommandEncoder, token: Int, slot: Int = 0
    ) throws {
        let embedding = try weights.tensor("tok_embeddings.weight")
        var weightOffset = embedding.offset
        var tokenId = UInt32(token)
        var dim = UInt32(config.dim)
        var residuals = UInt32(config.wideResidual.numResiduals)
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.embeddingSeed))
        encoder.setBuffer(embedding.buffer, offset: 0, index: 0)
        encoder.setBytes(&weightOffset, length: 8, index: 1)
        encoder.setBytes(&tokenId, length: 4, index: 2)
        encoder.setBytes(&dim, length: 4, index: 3)
        encoder.setBytes(&residuals, length: 4, index: 4)
        encoder.setBuffer(
            streams,
            offset: Self.slotOffset(slot, width: config.wideResidual.numResiduals * config.dim),
            index: 5)
        dispatch(encoder, threads: config.dim)
    }

    // MARK: - The trunk

    /// The encoder to use right now: the open one, or a fresh command buffer
    /// when a host readback has just closed the previous one.
    ///
    /// The sparse block's top-k is a HOST decision (it decides which rows the
    /// attention reads), so the trunk flushes there and re-opens. Every other
    /// stage stays in one command buffer per position.
    private func currentEncoder() throws -> MTLComputeCommandEncoder {
        if let encoder = pendingEncoder { return encoder }
        return try beginEncoding()
    }

    /// Runs the 40-block trunk for a block of consecutive positions.
    ///
    /// `positions` is the block's positions in order and `slots` is its length
    /// (at most `maxBlockSlots`). A decode position is `positions = [p]`,
    /// `slots = 1`, and every batched dispatch below degrades to the
    /// per-position kernel it replaced.
    ///
    /// The dense half of the graph -- every BF16 projection, the norms, the
    /// router's logits, the indexer's projections -- runs ONCE for the whole
    /// block, addressing position `slot` by a byte offset into a slot-major
    /// working buffer. That is the structural fix: a 3,072-wide projection is
    /// 18.9 MB and the per-position path reads it once per position.
    ///
    /// What stays per position, and why:
    ///
    ///   * the GDP recurrence (conv state, Householder state) is sequential by
    ///     construction -- position p's state is position p-1's output,
    ///   * the sparse block's K/V cache write and its causal top-k, because a
    ///     block's writes must not get ahead of its queries,
    ///   * the routed experts, because each position routes to its own ten.
    private func encodeTrunk(positions: [Int]) throws {
        let slots = positions.count
        let dim = config.dim
        let eps = config.normEps
        let maxForget = config.wideResidual.maxForget
        let residuals = config.wideResidual.numResiduals
        let streamWidth = residuals * dim

        for block in config.blocks {
            let s = block.mixerSublayer
            if recordsStageTiming {
                let mixer = block.mixer == .gdp ? "gdp" : "sparse"
                let ffn: String
                switch block.ffn {
                case .none: ffn = "none"
                case .dense: ffn = "dense"
                case .moe: ffn = "moe"
                }
                blockLabel = "\(mixer)/\(ffn)"
            }
            var encoder = try currentEncoder()
            // 1. The mixer input, read from the streams at block input.
            try encodeWideResidualRead(
                encoder, output: mixerInput,
                readLogit: "layers.\(s).attention_connection.reader.read_logit",
                normWeight: "layers.\(s).attention_norm.weight",
                dim: dim, residuals: residuals, eps: eps, slots: slots
            )
            // 2. A MoE block's shortcut read is taken from the streams AT BLOCK
            //    INPUT, so it must be read before the mixer write lands.
            if block.ffn == .moe {
                try encodeWideResidualRead(
                    encoder, output: shortcut,
                    readLogit: "layers.\(s).shortcut_moe_reader.read_logit",
                    normWeight: "layers.\(s).shortcut_moe_pre_norm.weight",
                    dim: dim, residuals: residuals, eps: eps, slots: slots
                )
            }
            // 2b. The MoE router reads only `shortcut`, which was just read at
            //     block input -- so it can be selected BEFORE the mixer. Its
            //     buffer is committed here and the mixer + shared expert are
            //     queued behind it, so the GPU runs that whole prefix while the
            //     host waits for the selection, fills the arena and encodes the
            //     routed experts. Without the hoist the GPU idles for the
            //     round trip.
            if block.ffn == .moe && !usesSerialRouterOrder {
                try encodeRouter(encoder, ffnIndex: s, shortcut: shortcut, slots: slots)
                routerBuffer = try commitWithoutWaiting()
                encoder = try currentEncoder()
            }
            // 3. The mixer.
            switch block.mixer {
            case .gdp:
                try encodeGDP(
                    encoder, block: block, input: mixerInput, output: mixerOutput, slots: slots
                )
            case .sparse:
                try encodeSparse(
                    encoder, block: block, input: mixerInput, output: mixerOutput,
                    positions: positions
                )
                // The sparse block flushed for its top-k; re-open for the write.
                encoder = try currentEncoder()
            }
            if onMixerComplete != nil {
                try flushAndWait()
                for slot in 0..<slots {
                    onMixerComplete?(
                        block.index,
                        readBack(mixerOutput, count: dim,
                                 offset: Self.slotOffset(slot, width: dim))
                    )
                }
                encoder = try currentEncoder()
            }
            // 4. Write the mixer update.
            try encodeWideResidualWrite(
                encoder, update: mixerOutput,
                writeLogit: "layers.\(s).attention_connection.writer.write_logit",
                retentionLogit: "layers.\(s).attention_connection.writer.discount.retention_logit",
                dim: dim, residuals: residuals, maxForget: maxForget, slots: slots
            )
            // 5. The FFN, when the block has one. Megatron naming: a MoE
            //    block's feed-forward is stored under the MIXER's sublayer
            //    index, a dense block's under its own.
            if block.hasFFN, let f = block.ffnSublayer {
                let ffnIndex = block.ffn == .moe ? s : f
                try encodeWideResidualRead(
                    encoder, output: ffnInput,
                    readLogit: "layers.\(ffnIndex).ffn_connection.reader.read_logit",
                    normWeight: "layers.\(ffnIndex).ffn_norm.weight",
                    dim: dim, residuals: residuals, eps: eps, slots: slots
                )
                if block.ffn == .moe {
                    try encodeMoE(
                        encoder, block: block, ffnIndex: ffnIndex,
                        ffnInput: ffnInput, shortcut: shortcut, output: ffnOutput,
                        slots: slots
                    )
                    // The MoE block flushed for its router; re-open for the write.
                    encoder = try currentEncoder()
                } else {
                    try encodeDense(
                        encoder, block: block, ffnIndex: ffnIndex,
                        input: ffnInput, output: ffnOutput, slots: slots
                    )
                }
                if onFFNComplete != nil {
                    try flushAndWait()
                    for slot in 0..<slots {
                        onFFNComplete?(
                            block.index,
                            readBack(ffnOutput, count: dim,
                                     offset: Self.slotOffset(slot, width: dim))
                        )
                    }
                    encoder = try currentEncoder()
                }
                try encodeWideResidualWrite(
                    encoder, update: ffnOutput,
                    writeLogit: "layers.\(ffnIndex).ffn_connection.writer.write_logit",
                    retentionLogit: "layers.\(ffnIndex).ffn_connection.writer.discount.retention_logit",
                    dim: dim, residuals: residuals, maxForget: maxForget, slots: slots
                )
            }
            if onBlockComplete != nil {
                try flushAndWait()
                for slot in 0..<slots {
                    onBlockComplete?(
                        block.index,
                        readBack(streams, count: streamWidth,
                                 offset: Self.slotOffset(slot, width: streamWidth))
                    )
                }
            }
        }

        // The final readout: `mix = sum_s bf16(sigmoid(read_logit_s)) * x_s`,
        // round the mix to BF16, then the model's final RMSNorm.
        if recordsStageTiming { blockLabel = "position" }
        let encoder = try currentEncoder()
        try encodeWideResidualRead(
            encoder, output: hidden,
            readLogit: "wide_residual_readout.read_logit",
            normWeight: "norm.weight",
            dim: dim, residuals: residuals, eps: eps, slots: slots
        )
    }

    /// `mix = sum_s bf16(sigmoid(read_logit_s)) * x_s`, round the mix to BF16,
    /// then RMSNorm with the BF16 gain, rounded to BF16.
    /// The wide-residual read for a whole block: ONE dispatch of `slots`
    /// threadgroups, one per position.
    ///
    /// The per-position form was one dispatch of ONE threadgroup per slot --
    /// 25,856 launches over a 256-position prefill, the largest single
    /// consumer of the graph's 196,025 dispatches, each leaving 39 of a
    /// 40-core GPU's cores idle. The kernel is unchanged in its arithmetic:
    /// every threadgroup still owns its own reduction and its own `shared`
    /// array, and the slot is a byte offset into the slot-major buffers.
    private func encodeWideResidualRead(
        _ encoder: MTLComputeCommandEncoder,
        output: MTLBuffer,
        readLogit: String,
        normWeight: String,
        dim: Int, residuals: Int, eps: Float,
        slots: Int
    ) throws {
        let logit = try weights.tensor(readLogit)
        let gain = try weights.tensor(normWeight)
        var logitOffset = logit.offset
        var gainOffset = gain.offset
        var dimension = UInt32(dim)
        var residualCount = UInt32(residuals)
        var epsilon = eps
        let lanes = wideResidualThreadsPerGroup
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.wideResidualRead))
        encoder.setBuffer(logit.buffer, offset: 0, index: 1)
        encoder.setBytes(&logitOffset, length: 8, index: 2)
        encoder.setBuffer(gain.buffer, offset: 0, index: 3)
        encoder.setBytes(&gainOffset, length: 8, index: 4)
        encoder.setBytes(&dimension, length: 4, index: 6)
        encoder.setBytes(&residualCount, length: 4, index: 7)
        encoder.setBytes(&epsilon, length: 4, index: 8)
        encoder.setThreadgroupMemoryLength(Self.reductionStagingBytes(lanes: lanes), index: 0)
        if usesPerPositionWideResidualRead {
            // The old schedule: one dispatch of one threadgroup per position,
            // the slot addressed by a buffer offset.
            var one: UInt32 = 1
            encoder.setBytes(&one, length: 4, index: 9)
            for slot in 0..<slots {
                encoder.setBuffer(
                    streams, offset: Self.slotOffset(slot, width: residuals * dim), index: 0)
                encoder.setBuffer(output, offset: Self.slotOffset(slot, width: dim), index: 5)
                dispatch(encoder, groups: 1, perGroup: lanes)
            }
            return
        }
        var slotCount = UInt32(slots)
        encoder.setBuffer(streams, offset: 0, index: 0)
        encoder.setBuffer(output, offset: 0, index: 5)
        encoder.setBytes(&slotCount, length: 4, index: 9)
        dispatch(encoder, groups: slots, perGroup: lanes)
    }

    /// `x_s = bf16(update * 2*sigmoid(write_logit_s) + x_s * (1 - max_forget *
    /// sigmoid(-retention_logit_s)))`, for a whole block in ONE dispatch.
    ///
    /// The per-position form was one dispatch of `residuals * dim` threads per
    /// slot -- 18,432 launches over a 256-position prefill. The slot is the
    /// high part of the flat index and the buffers are slot-major, so the
    /// arithmetic is unchanged.
    private func encodeWideResidualWrite(
        _ encoder: MTLComputeCommandEncoder,
        update: MTLBuffer,
        writeLogit: String, retentionLogit: String,
        dim: Int, residuals: Int, maxForget: Float,
        slots: Int
    ) throws {
        let write = try weights.tensor(writeLogit)
        let retention = try weights.tensor(retentionLogit)
        var writeOffset = write.offset
        var retentionOffset = retention.offset
        var dimension = UInt32(dim)
        var residualCount = UInt32(residuals)
        var forget = maxForget
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.wideResidualWrite))
        encoder.setBuffer(write.buffer, offset: 0, index: 2)
        encoder.setBytes(&writeOffset, length: 8, index: 3)
        encoder.setBuffer(retention.buffer, offset: 0, index: 4)
        encoder.setBytes(&retentionOffset, length: 8, index: 5)
        encoder.setBytes(&dimension, length: 4, index: 6)
        encoder.setBytes(&residualCount, length: 4, index: 7)
        encoder.setBytes(&forget, length: 4, index: 8)
        if usesPerPositionWideResidualWrite {
            // The old schedule: one dispatch of `residuals * dim` threads per
            // position, the slot addressed by a buffer offset.
            var one: UInt32 = 1
            encoder.setBytes(&one, length: 4, index: 9)
            for slot in 0..<slots {
                encoder.setBuffer(
                    streams, offset: Self.slotOffset(slot, width: residuals * dim), index: 0)
                encoder.setBuffer(update, offset: Self.slotOffset(slot, width: dim), index: 1)
                dispatch(encoder, threads: residuals * dim)
            }
            return
        }
        var slotCount = UInt32(slots)
        encoder.setBuffer(streams, offset: 0, index: 0)
        encoder.setBuffer(update, offset: 0, index: 1)
        encoder.setBytes(&slotCount, length: 4, index: 9)
        dispatch(encoder, threads: slots * residuals * dim)
    }

    // MARK: - The GDP mixer

    /// One GDP block: `wqkv_gate`, the width-4 convolution over `[q|k|v]`, the
    /// gates, the Householder delta rule, the gated RMSNorm and `wo`.
    ///
    /// The seven projections are batched over the block's positions (`slots`):
    /// they are the weight traffic, and a 3,072-wide projection read once for
    /// eight positions is the whole point. The convolution, the gates, the L2
    /// norms, the Householder rule and the gated norm stay per position,
    /// because the recurrence's state at position p is position p-1's output.
    private func encodeGDP(
        _ encoder: MTLComputeCommandEncoder,
        block: NemoChonkBlock,
        input: MTLBuffer, output: MTLBuffer,
        slots: Int
    ) throws {
        let s = block.mixerSublayer
        let gdp = config.gdp
        let dim = config.dim
        let qHeads = gdp.nQKHeads
        let vHeads = gdp.nVHeads
        let qkDim = gdp.qkHeadDim
        let vDim = gdp.vHeadDim
        let householder = gdp.numHouseholder
        let qDim = qHeads * qkDim
        let kDim = qHeads * householder * qkDim
        let vDimTotal = vHeads * householder * vDim
        let outDim = vHeads * vDim
        let channels = qDim + kDim + vDimTotal
        let kqWidth = qHeads * householder * qkDim
        let qhWidth = qHeads * qkDim
        let betaWidth = vHeads * householder

        // 1. q, k, v, gate, decay, beta -- one pass over each weight for the
        //    whole block.
        try encodeGemv(encoder, weight: "layers.\(s).attention.wq.weight",
                       inDim: dim, outDim: qDim, input: input, output: gdpQ, slots: slots)
        try encodeGemv(encoder, weight: "layers.\(s).attention.wk.weight",
                       inDim: dim, outDim: kDim, input: input, output: gdpK, slots: slots)
        try encodeGemv(encoder, weight: "layers.\(s).attention.wv.weight",
                       inDim: dim, outDim: vDimTotal, input: input, output: gdpV, slots: slots)
        try encodeGemv(encoder, weight: "layers.\(s).attention.wo_gate.weight",
                       inDim: dim, outDim: outDim, input: input, output: gdpGate, slots: slots)
        try encodeGemv(encoder, weight: "layers.\(s).attention.w_decay.weight",
                       inDim: dim, outDim: vHeads, input: input, output: gdpDecay, slots: slots)
        try encodeGemv(encoder, weight: "layers.\(s).attention.w_beta.weight",
                       inDim: dim, outDim: betaWidth, input: input,
                       output: gdpBetaLogits, slots: slots)

        let aLog = try weights.tensor("layers.\(s).attention.decay.A_log")
        let dtBias = try weights.tensor("layers.\(s).attention.decay.dt_bias")
        let oNorm = try weights.tensor("layers.\(s).attention.o_norm.weight")
        var aLogOffset = aLog.offset
        var dtBiasOffset = dtBias.offset
        var oNormOffset = oNorm.offset
        var vHeadCount = UInt32(vHeads)
        var totalBeta = UInt32(betaWidth)
        var vOffset = UInt32(qDim + kDim)
        var vDimValue = UInt32(vDim)
        var qkDimValue = UInt32(qkDim)
        var householderValue = UInt32(householder)
        var scale = 1 / sqrtf(Float(qkDim))
        var vDimNorm = UInt32(vDim)
        var epsilon = config.normEps
        let normLanes = 64

        // 2. The gates, for the whole block in ONE dispatch. They read the
        //    decay and beta-logit projections and nothing recurrent, so they
        //    do not belong in the per-position loop -- and as a per-position
        //    dispatch they were 8,192 launches of 72 threads each.
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.gdpGates))
        encoder.setBuffer(aLog.buffer, offset: 0, index: 2)
        encoder.setBytes(&aLogOffset, length: 8, index: 3)
        encoder.setBuffer(dtBias.buffer, offset: 0, index: 4)
        encoder.setBytes(&dtBiasOffset, length: 8, index: 5)
        encoder.setBytes(&vHeadCount, length: 4, index: 8)
        encoder.setBytes(&totalBeta, length: 4, index: 9)
        if usesPerPositionGDPGates {
            // The old schedule: one dispatch of `max(vHeads, totalBeta)`
            // threads per position, the slot addressed by a buffer offset.
            var one: UInt32 = 1
            encoder.setBytes(&one, length: 4, index: 10)
            for slot in 0..<slots {
                encoder.setBuffer(
                    gdpDecay, offset: Self.slotOffset(slot, width: vHeads), index: 0)
                encoder.setBuffer(
                    gdpBetaLogits, offset: Self.slotOffset(slot, width: betaWidth), index: 1)
                encoder.setBuffer(
                    gdpAlpha, offset: Self.slotOffset(slot, width: vHeads), index: 6)
                encoder.setBuffer(
                    gdpBeta, offset: Self.slotOffset(slot, width: betaWidth), index: 7)
                dispatch(encoder, threads: max(vHeads, betaWidth))
            }
        } else {
            var gateSlots = UInt32(slots)
            encoder.setBuffer(gdpDecay, offset: 0, index: 0)
            encoder.setBuffer(gdpBetaLogits, offset: 0, index: 1)
            encoder.setBuffer(gdpAlpha, offset: 0, index: 6)
            encoder.setBuffer(gdpBeta, offset: 0, index: 7)
            encoder.setBytes(&gateSlots, length: 4, index: 10)
            dispatch(encoder, threads: slots * max(vHeads, betaWidth))
        }

        // 3. The width-4 causal convolution over [q|k|v], for the whole block
        //    in three dispatches. The recurrence is per CHANNEL along the
        //    sequence, so one thread per channel walks the block's slots in
        //    order and does exactly the arithmetic the per-position kernel
        //    did -- and as a per-position loop this was 24,576 launches over a
        //    256-position prefill, the largest single consumer of the graph's
        //    dispatches.
        try encodeConvSegmentSlots(
            encoder, weight: "layers.\(s).attention.q_conv1d.weight",
            input: gdpQ, channels: qDim,
            stateOffset: 0, outputOffset: 0,
            inputSlotStride: qDim, outputSlotStride: channels,
            state: gdpConvState[block.index], slots: slots
        )
        try encodeConvSegmentSlots(
            encoder, weight: "layers.\(s).attention.k_conv1d.weight",
            input: gdpK, channels: kDim,
            stateOffset: qDim, outputOffset: qDim,
            inputSlotStride: kDim, outputSlotStride: channels,
            state: gdpConvState[block.index], slots: slots
        )
        try encodeConvSegmentSlots(
            encoder, weight: "layers.\(s).attention.v_conv1d.weight",
            input: gdpV, channels: vDimTotal,
            stateOffset: qDim + kDim, outputOffset: qDim + kDim,
            inputSlotStride: vDimTotal, outputSlotStride: channels,
            state: gdpConvState[block.index], slots: slots
        )

        // 4. L2-normalize the k vectors (kq) and the q vectors (qh), for the
        //    whole block in ONE dispatch each. Independent per position, so it
        //    can sit outside the recurrent loop -- and it is 16,384 of the
        //    graph's dispatches when it does not.
        try encodeL2Normalize(
            encoder, input: gdpConv, inputOffset: qDim,
            output: gdpKQ,
            width: qkDim, vectors: qHeads * householder,
            inputSlotStride: channels, outputSlotStride: kqWidth, slots: slots
        )
        try encodeL2Normalize(
            encoder, input: gdpConv, inputOffset: 0,
            output: gdpQH,
            width: qkDim, vectors: qHeads,
            inputSlotStride: channels, outputSlotStride: qhWidth, slots: slots
        )

        // 5. The Householder delta rule, for the whole block in ONE dispatch.
        //    The recurrence is per (head, row): a row's state at position p is
        //    that row's state at position p-1, and the rows are independent.
        //    So one thread per (head, row) walks the block's slots in slot
        //    order and does exactly the arithmetic the per-position kernel
        //    did, in exactly the same order -- and as a per-position loop this
        //    was 8,192 launches and 588 ms of a 2.40 s wall
        //    (`testTheGDPHouseholdersShare`).
        if !skipsGDPHouseholder && usesPerPositionHouseholder {
            // The old schedule: one dispatch of `vHeads * vDim` threads per
            // position, the six per-position inputs and the output addressed
            // by a buffer offset. `slots` is 1 and the strides are unused.
            var one: UInt32 = 1
            for slot in 0..<slots {
                let slotConv = Self.slotOffset(slot, width: channels)
                let slotOut = Self.slotOffset(slot, width: outDim)
                encoder.setComputePipelineState(try pipeline(NemoChonkKernels.gdpHouseholderSlots))
                encoder.setBuffer(gdpRecurrent[block.index], offset: 0, index: 0)
                encoder.setBuffer(
                    gdpAlpha, offset: Self.slotOffset(slot, width: vHeads), index: 1)
                encoder.setBuffer(
                    gdpBeta, offset: Self.slotOffset(slot, width: betaWidth), index: 2)
                encoder.setBuffer(
                    gdpKQ, offset: Self.slotOffset(slot, width: kqWidth), index: 3)
                encoder.setBuffer(gdpConv, offset: slotConv, index: 4)
                encoder.setBytes(&vOffset, length: 4, index: 5)
                encoder.setBuffer(
                    gdpQH, offset: Self.slotOffset(slot, width: qhWidth), index: 6)
                encoder.setBuffer(gdpOut, offset: slotOut, index: 7)
                encoder.setBytes(&vHeadCount, length: 4, index: 8)
                encoder.setBytes(&vDimValue, length: 4, index: 9)
                encoder.setBytes(&qkDimValue, length: 4, index: 10)
                encoder.setBytes(&householderValue, length: 4, index: 11)
                encoder.setBytes(&scale, length: 4, index: 12)
                encoder.setBytes(&one, length: 4, index: 13)
                encoder.setBytes(&one, length: 4, index: 14)
                encoder.setBytes(&one, length: 4, index: 15)
                encoder.setBytes(&one, length: 4, index: 16)
                encoder.setBytes(&one, length: 4, index: 17)
                encoder.setBytes(&one, length: 4, index: 18)
                encoder.setBytes(&one, length: 4, index: 19)
                dispatch(encoder, threads: vHeads * vDim)
            }
        } else if !skipsGDPHouseholder {
            var alphaStride = UInt32(vHeads)
            var betaStride = UInt32(betaWidth)
            var kqStride = UInt32(kqWidth)
            var convStride = UInt32(channels)
            var qhStride = UInt32(qhWidth)
            var outStride = UInt32(outDim)
            var houseSlots = UInt32(slots)
            let householderKernel: String
            if usesRegisterHouseholder && qkDim == 128 {
                householderKernel = NemoChonkKernels.gdpHouseholderSlotsVec4Registers
            } else if usesVectorizedHouseholder {
                householderKernel = NemoChonkKernels.gdpHouseholderSlotsVec4
            } else {
                householderKernel = NemoChonkKernels.gdpHouseholderSlots
            }
            encoder.setComputePipelineState(try pipeline(householderKernel))
            encoder.setBuffer(gdpRecurrent[block.index], offset: 0, index: 0)
            encoder.setBuffer(gdpAlpha, offset: 0, index: 1)
            encoder.setBuffer(gdpBeta, offset: 0, index: 2)
            encoder.setBuffer(gdpKQ, offset: 0, index: 3)
            encoder.setBuffer(gdpConv, offset: 0, index: 4)
            encoder.setBytes(&vOffset, length: 4, index: 5)
            encoder.setBuffer(gdpQH, offset: 0, index: 6)
            encoder.setBuffer(gdpOut, offset: 0, index: 7)
            encoder.setBytes(&vHeadCount, length: 4, index: 8)
            encoder.setBytes(&vDimValue, length: 4, index: 9)
            encoder.setBytes(&qkDimValue, length: 4, index: 10)
            encoder.setBytes(&householderValue, length: 4, index: 11)
            encoder.setBytes(&scale, length: 4, index: 12)
            encoder.setBytes(&alphaStride, length: 4, index: 13)
            encoder.setBytes(&betaStride, length: 4, index: 14)
            encoder.setBytes(&kqStride, length: 4, index: 15)
            encoder.setBytes(&convStride, length: 4, index: 16)
            encoder.setBytes(&qhStride, length: 4, index: 17)
            encoder.setBytes(&outStride, length: 4, index: 18)
            encoder.setBytes(&houseSlots, length: 4, index: 19)
            dispatch(encoder, threads: vHeads * vDim, perGroup: householderThreadsPerGroup)
        }

        // 6. The gated RMSNorm, for the whole block in ONE dispatch of
        //    `slots * vHeads` threadgroups. It reads only the Householder's
        //    output and the gate, so it is independent per position -- and as
        //    a per-position dispatch it was 8,192 launches over a 256-position
        //    prefill.
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.gdpGatedNormSlots))
        encoder.setBuffer(oNorm.buffer, offset: 0, index: 2)
        encoder.setBytes(&oNormOffset, length: 8, index: 3)
        encoder.setBytes(&vDimNorm, length: 4, index: 5)
        encoder.setBytes(&epsilon, length: 4, index: 6)
        encoder.setThreadgroupMemoryLength(
            Self.reductionStagingBytes(lanes: normLanes), index: 0)
        if usesPerPositionGDPGatedNorm {
            // The old schedule: one dispatch of `vHeads` threadgroups per
            // position, the three buffers addressed by a buffer offset.
            // `slots` is 1 and `headsPerSlot` is the whole head count, so
            // every threadgroup lands in slot 0 and the strides are unused.
            var perSlot = UInt32(vHeads)
            var one: UInt32 = 1
            encoder.setBytes(&perSlot, length: 4, index: 7)
            encoder.setBytes(&one, length: 4, index: 8)
            encoder.setBytes(&one, length: 4, index: 9)
            for slot in 0..<slots {
                let slotOffset = Self.slotOffset(slot, width: outDim)
                encoder.setBuffer(gdpOut, offset: slotOffset, index: 0)
                encoder.setBuffer(gdpGate, offset: slotOffset, index: 1)
                encoder.setBuffer(gdpNormed, offset: slotOffset, index: 4)
                dispatch(encoder, groups: vHeads, perGroup: normLanes)
            }
        } else {
            var gatedHeads = UInt32(vHeads)
            var gatedStride = UInt32(outDim)
            var gatedSlots = UInt32(slots)
            encoder.setBuffer(gdpOut, offset: 0, index: 0)
            encoder.setBuffer(gdpGate, offset: 0, index: 1)
            encoder.setBuffer(gdpNormed, offset: 0, index: 4)
            encoder.setBytes(&gatedHeads, length: 4, index: 7)
            encoder.setBytes(&gatedStride, length: 4, index: 8)
            encoder.setBytes(&gatedSlots, length: 4, index: 9)
            dispatch(encoder, groups: slots * vHeads, perGroup: normLanes)
        }

        // 7. wo -- one pass over the weight for the whole block.
        try encodeGemv(encoder, weight: "layers.\(s).attention.wo.weight",
                       inDim: outDim, outDim: dim, input: gdpNormed, output: output,
                       slots: slots)
    }

    /// One segment of the width-4 causal convolution over a whole BLOCK of
    /// positions, one thread per channel walking the block's slots in order.
    ///
    /// The recurrence is per CHANNEL along the sequence, so a thread per
    /// channel does exactly the arithmetic the per-position kernel did, in
    /// exactly the same order. `input` and `output` are slot-major;
    /// `outputOffset` is the segment's offset WITHIN a slot.
    private func encodeConvSegmentSlots(
        _ encoder: MTLComputeCommandEncoder,
        weight name: String,
        input: MTLBuffer, channels: Int,
        stateOffset: Int, outputOffset: Int,
        inputSlotStride: Int, outputSlotStride: Int,
        state: MTLBuffer, slots: Int
    ) throws {
        let tensor = try weights.tensor(name)
        var weightOffset = tensor.offset
        var offset = UInt32(stateOffset)
        var outOffset = UInt32(outputOffset)
        var channelCount = UInt32(channels)
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.gdpConvSiluSlots))
        encoder.setBuffer(tensor.buffer, offset: 0, index: 1)
        encoder.setBytes(&weightOffset, length: 8, index: 2)
        encoder.setBuffer(state, offset: 0, index: 3)
        encoder.setBytes(&offset, length: 4, index: 4)
        encoder.setBytes(&outOffset, length: 4, index: 6)
        encoder.setBytes(&channelCount, length: 4, index: 7)
        if usesPerPositionGDPConv {
            // The old schedule: one dispatch of `channels` threads per
            // position, the input and the output addressed by a buffer offset.
            // `slots` is 1 and the strides are unused, so the kernel's
            // `slot * stride` term is zero.
            var one: UInt32 = 1
            encoder.setBytes(&one, length: 4, index: 8)
            encoder.setBytes(&one, length: 4, index: 9)
            encoder.setBytes(&one, length: 4, index: 10)
            for slot in 0..<slots {
                encoder.setBuffer(
                    input, offset: Self.slotOffset(slot, width: inputSlotStride), index: 0)
                encoder.setBuffer(
                    gdpConv, offset: Self.slotOffset(slot, width: outputSlotStride), index: 5)
                dispatch(encoder, threads: channels)
            }
            return
        }
        var inStride = UInt32(inputSlotStride)
        var outStride = UInt32(outputSlotStride)
        var slotCount = UInt32(slots)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(gdpConv, offset: 0, index: 5)
        encoder.setBytes(&inStride, length: 4, index: 8)
        encoder.setBytes(&outStride, length: 4, index: 9)
        encoder.setBytes(&slotCount, length: 4, index: 10)
        dispatch(encoder, threads: channels)
    }

    /// L2-normalize `vectors` vectors of `width` floats per position, for a
    /// whole block in ONE dispatch of `slots * vectors` threadgroups.
    ///
    /// The per-position form dispatched this once per slot with 24 or 72
    /// threadgroups -- 16,384 launches over a 256-position prefill. The slot is
    /// the high part of the threadgroup index and both buffers are slot-major,
    /// so `inputSlotStride`/`outputSlotStride` are the slot widths in elements
    /// and `inputOffset` is the offset WITHIN a slot.
    private func encodeL2Normalize(
        _ encoder: MTLComputeCommandEncoder,
        input: MTLBuffer, inputOffset: Int, output: MTLBuffer,
        width: Int, vectors: Int,
        inputSlotStride: Int, outputSlotStride: Int, slots: Int
    ) throws {
        var offset = UInt32(inputOffset)
        var widthValue = UInt32(width)
        var epsilon: Float = 1e-6
        let lanes = 64
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.l2Normalize))
        encoder.setBytes(&widthValue, length: 4, index: 3)
        encoder.setBytes(&epsilon, length: 4, index: 4)
        encoder.setThreadgroupMemoryLength(Self.reductionStagingBytes(lanes: lanes), index: 0)
        if usesPerPositionL2Normalize {
            // The old schedule: one dispatch of `vectors` threadgroups per
            // position, both buffers addressed by a buffer offset. `slots` is
            // 1 and `vectorsPerSlot` is the whole vector count, so every
            // threadgroup lands in slot 0 and the strides are unused.
            var perSlot = UInt32(vectors)
            var one: UInt32 = 1
            encoder.setBytes(&perSlot, length: 4, index: 5)
            encoder.setBytes(&one, length: 4, index: 6)
            encoder.setBytes(&one, length: 4, index: 7)
            encoder.setBytes(&one, length: 4, index: 8)
            for slot in 0..<slots {
                encoder.setBuffer(
                    input, offset: Self.slotOffset(slot, width: inputSlotStride), index: 0)
                encoder.setBytes(&offset, length: 4, index: 1)
                encoder.setBuffer(
                    output, offset: Self.slotOffset(slot, width: outputSlotStride), index: 2)
                dispatch(encoder, groups: vectors, perGroup: lanes)
            }
            return
        }
        var vectorsPerSlot = UInt32(vectors)
        var inStride = UInt32(inputSlotStride)
        var outStride = UInt32(outputSlotStride)
        var slotCount = UInt32(slots)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBytes(&offset, length: 4, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.setBytes(&vectorsPerSlot, length: 4, index: 5)
        encoder.setBytes(&inStride, length: 4, index: 6)
        encoder.setBytes(&outStride, length: 4, index: 7)
        encoder.setBytes(&slotCount, length: 4, index: 8)
        dispatch(encoder, groups: slots * vectors, perGroup: lanes)
    }

    // MARK: - The sparse block

    /// One sparse block: `wq`/`wk`/`wv` (MXFP8), the indexer, the causal
    /// top-k (selected on the HOST), the attention over the selected rows, and
    /// `wo`.
    ///
    /// The projections (`wq`, `wk`, `wv`, the indexer's `wq_b`, `wk`,
    /// `weights_proj`, and `wo`) run ONCE for the block's positions. The
    /// per-position work is the cache write, the indexer's scores and its
    /// host top-k, and the attention over the selected rows -- the top-k is a
    /// host decision because it decides which rows the attention reads next,
    /// and the cache write must not get ahead of the queries that read it.
    private func encodeSparse(
        _ encoder: MTLComputeCommandEncoder,
        block: NemoChonkBlock,
        input: MTLBuffer, output: MTLBuffer,
        positions: [Int]
    ) throws {
        var encoder = encoder
        let slots = positions.count
        let s = block.mixerSublayer
        let dim = config.dim
        let headDim = config.headDim
        let nHeads = config.nHeads
        let kvHeads = config.nKVHeads
        let dsa = config.dsa
        let qDim = nHeads * headDim
        let kvDim = kvHeads * headDim
        let indexerQWidth = dsa.nHeads * dsa.headDim
        let logitWidth = nHeads * min(dsa.topk, positionLimit)

        // 1. q, k, v -- one pass over each weight for the whole block.
        try encodeGemv(encoder, weight: "layers.\(s).attention.wq.weight",
                       inDim: dim, outDim: qDim, input: input, output: sparseQ, slots: slots)
        try encodeGemv(encoder, weight: "layers.\(s).attention.wk.weight",
                       inDim: dim, outDim: kvDim, input: input, output: sparseK, slots: slots)
        try encodeGemv(encoder, weight: "layers.\(s).attention.wv.weight",
                       inDim: dim, outDim: kvDim, input: input, output: sparseV, slots: slots)

        // 2. The indexer's projections. The q input norm is one dispatch of
        //    `slots` threadgroups -- as a per-position loop it was 2,048
        //    launches of one threadgroup each.
        try encodeLayerNormSlots(
            encoder, input: input, output: indexerQIn,
            weight: "layers.\(s).attention.indexer.q_input_norm.weight",
            bias: "layers.\(s).attention.indexer.q_input_norm.bias",
            dim: dim, eps: dsa.normEps, stride: dim, slots: slots
        )
        try encodeGemv(encoder, weight: "layers.\(s).attention.indexer.wq_b.weight",
                       inDim: dim, outDim: indexerQWidth,
                       input: indexerQIn, output: indexerQ, slots: slots)
        try encodeGemv(encoder, weight: "layers.\(s).attention.indexer.wk.weight",
                       inDim: dim, outDim: dsa.headDim, input: input,
                       output: indexerKRaw, slots: slots)
        try encodeGemv(encoder, weight: "layers.\(s).attention.indexer.weights_proj.weight",
                       inDim: dim, outDim: dsa.nHeads, input: input,
                       output: indexerW, slots: slots)
        try encodeLayerNormSlots(
            encoder, input: indexerKRaw, output: indexerK,
            weight: "layers.\(s).attention.indexer.k_norm.weight",
            bias: "layers.\(s).attention.indexer.k_norm.bias",
            dim: dsa.headDim, eps: dsa.normEps, stride: dsa.headDim, slots: slots
        )

        let weightsScale = (1 / sqrtf(Float(dsa.headDim))) * (1 / sqrtf(Float(dsa.nHeads)))
        var nHeadCount = UInt32(dsa.nHeads)
        var indexerHeadDim = UInt32(dsa.headDim)
        var scaleValue = weightsScale
        var headCount = UInt32(nHeads)
        var headDimValue = UInt32(headDim)
        var attentionScale = 1 / sqrtf(Float(headDim))

        // 3. The cache rows for the whole block, in three dispatches. The
        //    causal selection at position p reads only rows 0...p, so writing
        //    every slot's row up front cannot change what any position sees --
        //    and as a per-position dispatch this was 13,312 launches over a
        //    256-position prefill, one per row per position.
        let firstPosition = positions.first ?? 0
        try encodeStoreRows(
            encoder, source: sparseK, destination: sparseKCache[block.index],
            destinationOffset: firstPosition * headDim, count: kvDim,
            sourceSlotStride: kvDim, destinationSlotStride: headDim, slots: slots
        )
        try encodeStoreRows(
            encoder, source: sparseV, destination: sparseVCache[block.index],
            destinationOffset: firstPosition * headDim, count: kvDim,
            sourceSlotStride: kvDim, destinationSlotStride: headDim, slots: slots
        )
        try encodeStoreRows(
            encoder, source: indexerK, destination: sparseIndexerK[block.index],
            destinationOffset: firstPosition * dsa.headDim, count: dsa.headDim,
            sourceSlotStride: dsa.headDim, destinationSlotStride: dsa.headDim, slots: slots
        )

        // 4. Per position: score, top-k on the host, then attend over the
        //    selected rows.
        for (slot, position) in positions.enumerated() {
            // The previous position's top-k closed the encoder; re-open.
            encoder = try currentEncoder()

            // 5. The causal top-k. While `count <= dsa.topk` the selection is
            //    the IDENTITY -- every position so far is kept, in order -- so
            //    the scores cannot change it. The kernel, the flush and the
            //    host readback are skipped: at the published topk of 2,048
            //    that is every position of a 256-position prefill, i.e. 2,048
            //    dispatches and 2,048 command buffer round trips that changed
            //    nothing. Past the topk the host sort runs as before.
            let count = position + 1
            let topk = min(dsa.topk, count)
            var selected: [Int]
            if count <= dsa.topk && !usesRedundantIndexerTopK {
                selected = Array(0..<count)
            } else {
                var positionCount = UInt32(count)
                encoder.setComputePipelineState(try pipeline(NemoChonkKernels.indexerScores))
                encoder.setBuffer(
                    indexerQ, offset: Self.slotOffset(slot, width: indexerQWidth), index: 0)
                encoder.setBuffer(sparseIndexerK[block.index], offset: 0, index: 1)
                encoder.setBuffer(
                    indexerW, offset: Self.slotOffset(slot, width: dsa.nHeads), index: 2)
                encoder.setBytes(&nHeadCount, length: 4, index: 3)
                encoder.setBytes(&indexerHeadDim, length: 4, index: 4)
                encoder.setBytes(&positionCount, length: 4, index: 5)
                encoder.setBytes(&scaleValue, length: 4, index: 6)
                encoder.setBuffer(
                    indexerScores, offset: Self.slotOffset(slot, width: positionLimit), index: 7)
                dispatch(encoder, threads: count)
                stageLabel = "indexer"
                try flushAndWait()

                // The top-k, on the host: the same total order the host graph
                // sorts by (score desc, index asc), so a tie picks the lower
                // index.
                let topkStarted = DispatchTime.now().uptimeNanoseconds
                let scores = readBack(
                    indexerScores, count: count,
                    offset: Self.slotOffset(slot, width: positionLimit))
                selected = Array(0..<count)
                if topk < count {
                    selected.sort { a, b in
                        if scores[a] != scores[b] { return scores[a] > scores[b] }
                        return a < b
                    }
                    selected = Array(selected.prefix(topk))
                }
                selected.sort()
                if recordsStageTiming {
                    hostTopKNanoseconds += DispatchTime.now().uptimeNanoseconds - topkStarted
                }
            }
            indexerSelections[block.index] = selected
            onIndexerSelected?(block.index, selected)

            // Write the selection into the device buffer the attention reads.
            // The buffer is per sparse block and each slot has its own slice:
            // with the per-position flush gone every slot of the block is
            // encoded into ONE command buffer, so a shared slice would be
            // overwritten by the last slot before the GPU ran and slot 0 would
            // attend over slot 7's rows.
            let selectionWidth = min(dsa.topk, positionLimit)
            let selectionOffset = Self.slotOffset(slot, width: selectionWidth)
            let selectionPointer = sparseSelectedRows[block.index].contents()
                .bindMemory(to: Int32.self, capacity: selectionWidth * Self.maxBlockSlots)
            for (i, row) in selected.enumerated() {
                selectionPointer[slot * selectionWidth + i] = Int32(row)
            }

            // 5. The attention over the selected rows. `currentEncoder()` and
            //    not `beginEncoding()`: when the top-k was skipped there is no
            //    flush to close the previous command buffer.
            let encoder2 = try currentEncoder()
            var selectedCount = UInt32(selected.count)
            encoder2.setComputePipelineState(
                try pipeline(NemoChonkKernels.sparseAttentionScores))
            encoder2.setBuffer(
                sparseQ, offset: Self.slotOffset(slot, width: qDim), index: 0)
            encoder2.setBuffer(sparseKCache[block.index], offset: 0, index: 1)
            encoder2.setBuffer(
                sparseSelectedRows[block.index], offset: selectionOffset, index: 2)
            encoder2.setBytes(&headCount, length: 4, index: 3)
            encoder2.setBytes(&headDimValue, length: 4, index: 4)
            encoder2.setBytes(&selectedCount, length: 4, index: 5)
            encoder2.setBytes(&attentionScale, length: 4, index: 6)
            encoder2.setBuffer(
                sparseLogits, offset: Self.slotOffset(slot, width: logitWidth), index: 7)
            dispatch(encoder2, threads: nHeads * selected.count)

            // Softmax over each head's selected logits.
            let lanes = 64
            var countValue = UInt32(selected.count)
            encoder2.setComputePipelineState(try pipeline(NemoChonkKernels.softmaxRows))
            encoder2.setBuffer(
                sparseLogits, offset: Self.slotOffset(slot, width: logitWidth), index: 0)
            encoder2.setBytes(&countValue, length: 4, index: 1)
            encoder2.setThreadgroupMemoryLength(
                Self.reductionStagingBytes(lanes: lanes), index: 0)
            dispatch(encoder2, groups: nHeads, perGroup: lanes)

            // The weighted sum of the selected V rows, one threadgroup per
            // (head, dim) with the lanes striding the selected rows.
            let valueLanes = 64
            encoder2.setComputePipelineState(
                try pipeline(NemoChonkKernels.sparseAttentionValuesRows))
            encoder2.setBuffer(
                sparseLogits, offset: Self.slotOffset(slot, width: logitWidth), index: 0)
            encoder2.setBuffer(sparseVCache[block.index], offset: 0, index: 1)
            encoder2.setBuffer(
                sparseSelectedRows[block.index], offset: selectionOffset, index: 2)
            encoder2.setBytes(&headCount, length: 4, index: 3)
            encoder2.setBytes(&headDimValue, length: 4, index: 4)
            encoder2.setBytes(&selectedCount, length: 4, index: 5)
            encoder2.setBuffer(
                sparseAttention, offset: Self.slotOffset(slot, width: qDim), index: 6)
            encoder2.setThreadgroupMemoryLength(
                Self.reductionStagingBytes(lanes: valueLanes), index: 0)
            dispatch(encoder2, groups: nHeads * headDim, perGroup: valueLanes)
        }

        // 6. wo -- one pass over the weight for the whole block.
        let encoder3 = try currentEncoder()
        try encodeGemv(encoder3, weight: "layers.\(s).attention.wo.weight",
                       inDim: qDim, outDim: dim, input: sparseAttention, output: output,
                       slots: slots)
    }

    /// `slots` rows of `count` floats in ONE dispatch: row `slot` goes from
    /// `source + slot * sourceSlotStride` to
    /// `destination + destinationOffset + slot * destinationSlotStride`.
    ///
    /// The sparse block writes three cache rows per position (K, V and the
    /// indexer's K), which was 13,312 dispatches over a 256-position prefill.
    /// The rows are independent -- each position's destination is its own
    /// cache row, and the causal selection never reads a row past its own
    /// position -- so the slot is the high part of the flat index.
    private func encodeStoreRows(
        _ encoder: MTLComputeCommandEncoder,
        source: MTLBuffer, destination: MTLBuffer,
        destinationOffset: Int, count: Int,
        sourceSlotStride: Int, destinationSlotStride: Int, slots: Int
    ) throws {
        var offset = UInt32(destinationOffset)
        var elementCount = UInt32(count)
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.storeRows))
        encoder.setBytes(&offset, length: 4, index: 2)
        encoder.setBytes(&elementCount, length: 4, index: 3)
        if usesPerPositionStoreRows {
            // The old schedule: one dispatch of `count` threads per row, the
            // source and the destination addressed by buffer offsets. The
            // destination's base offset folds into the buffer offset, so the
            // kernel's own `destinationOffset` is zero.
            var one: UInt32 = 1
            var zero: UInt32 = 0
            encoder.setBytes(&zero, length: 4, index: 2)
            encoder.setBytes(&one, length: 4, index: 4)
            encoder.setBytes(&one, length: 4, index: 5)
            encoder.setBytes(&one, length: 4, index: 6)
            for slot in 0..<slots {
                encoder.setBuffer(
                    source, offset: Self.slotOffset(slot, width: sourceSlotStride), index: 0)
                encoder.setBuffer(
                    destination,
                    offset: Self.slotOffset(slot, width: destinationSlotStride)
                        + destinationOffset * MemoryLayout<Float>.stride,
                    index: 1)
                dispatch(encoder, threads: count)
            }
            return
        }
        var inStride = UInt32(sourceSlotStride)
        var outStride = UInt32(destinationSlotStride)
        var slotCount = UInt32(slots)
        encoder.setBuffer(source, offset: 0, index: 0)
        encoder.setBuffer(destination, offset: 0, index: 1)
        encoder.setBytes(&inStride, length: 4, index: 4)
        encoder.setBytes(&outStride, length: 4, index: 5)
        encoder.setBytes(&slotCount, length: 4, index: 6)
        dispatch(encoder, threads: slots * count)
    }

    /// LayerNorm with bias over `slots` positions, ONE THREADGROUP PER SLOT.
    ///
    /// The per-position form dispatched this once per slot -- 4,096 launches
    /// over a 256-position prefill (the indexer's two norms). Both buffers are
    /// slot-major, so the slot is a byte offset.
    private func encodeLayerNormSlots(
        _ encoder: MTLComputeCommandEncoder,
        input: MTLBuffer, output: MTLBuffer,
        weight weightName: String, bias biasName: String,
        dim: Int, eps: Float, stride: Int, slots: Int
    ) throws {
        let weight = try weights.tensor(weightName)
        let bias = try weights.tensor(biasName)
        var weightOffset = weight.offset
        var biasOffset = bias.offset
        var dimension = UInt32(dim)
        var epsilon = eps
        let lanes = 256
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.layerNormSlots))
        encoder.setBuffer(weight.buffer, offset: 0, index: 1)
        encoder.setBytes(&weightOffset, length: 8, index: 2)
        encoder.setBuffer(bias.buffer, offset: 0, index: 3)
        encoder.setBytes(&biasOffset, length: 8, index: 4)
        encoder.setBytes(&dimension, length: 4, index: 6)
        encoder.setBytes(&epsilon, length: 4, index: 7)
        encoder.setThreadgroupMemoryLength(Self.reductionStagingBytes(lanes: lanes), index: 0)
        if usesPerPositionLayerNorm {
            // The old schedule: one dispatch of one threadgroup per position,
            // both buffers addressed by a buffer offset.
            var one: UInt32 = 1
            encoder.setBytes(&one, length: 4, index: 8)
            encoder.setBytes(&one, length: 4, index: 9)
            for slot in 0..<slots {
                let slotOffset = Self.slotOffset(slot, width: stride)
                encoder.setBuffer(input, offset: slotOffset, index: 0)
                encoder.setBuffer(output, offset: slotOffset, index: 5)
                dispatch(encoder, groups: 1, perGroup: lanes)
            }
            return
        }
        var slotStride = UInt32(stride)
        var slotCount = UInt32(slots)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(output, offset: 0, index: 5)
        encoder.setBytes(&slotStride, length: 4, index: 8)
        encoder.setBytes(&slotCount, length: 4, index: 9)
        dispatch(encoder, groups: slots, perGroup: lanes)
    }

    // MARK: - The feed-forward

    /// One MoE block: the router (selected on the host), the latent shortcut
    /// projections, the routed experts' packed MXFP4 banks, the routed norm and
    /// up projection, and the shared expert.
    ///
    /// The dense half -- the router's logits, the latent down projection, the
    /// routed norm and up projection, and the shared expert -- runs ONCE for
    /// the block's positions. The routed experts stay per position: each
    /// position routes to its own ten of 512, and the arena's slot is a
    /// (layer, expert) pair, so a block's experts are a union rather than a
    /// shared set.
    private func encodeMoE(
        _ encoder: MTLComputeCommandEncoder,
        block: NemoChonkBlock, ffnIndex: Int,
        ffnInput: MTLBuffer, shortcut: MTLBuffer, output: MTLBuffer,
        slots: Int
    ) throws {
        let dim = config.dim
        let moe = config.moe
        let latent = moe.expertLatentDim

        // 1. The router's logits for every position, then the selection on the
        //    HOST (it decides which expert banks the kernels read next).
        //
        //    `encodeTrunk` hoists the router ahead of the mixer when
        //    `usesSerialRouterOrder` is off: the router reads only `shortcut`,
        //    which the block reads at input, so its buffer is committed and the
        //    mixer + shared expert queue behind it while the host waits for the
        //    selection. Otherwise encode it here, into the mixer's buffer.
        let hoistedRouterBuffer = routerBuffer
        routerBuffer = nil
        if hoistedRouterBuffer == nil {
            try encodeRouter(encoder, ffnIndex: ffnIndex, shortcut: shortcut, slots: slots)
        }

        // 2. The latent shortcut projection, the routed accumulator clear and
        //    the shared expert are router-INDEPENDENT. When the router was
        //    hoisted they are encoded and committed BEFORE the wait: the GPU
        //    runs the mixer + shared expert behind the router buffer while the
        //    host waits for the selection, fills the arena and encodes the
        //    routed experts.
        var hostSpanStart = DispatchTime.now().uptimeNanoseconds
        if hoistedRouterBuffer != nil {
            try encodeRouterIndependentPrefix(
                ffnIndex: ffnIndex, ffnInput: ffnInput, shortcut: shortcut, slots: slots,
                hoisted: true)
            recordHostSpan("encode-prefix", from: hostSpanStart)
        }

        // 3. The selection, on the host.
        stageLabel = "router"
        var selections: [(experts: [Int], weights: [Float])] = []
        if skipsRouterFlush {
            // Diagnostic only: commit the router GEMV so the GPU window is
            // unchanged, but do NOT wait and do NOT read back -- the RECORDED
            // selection is replayed, so both arms route to the same experts
            // and the arena traffic is identical. The delta is the round trip
            // alone.
            if hoistedRouterBuffer == nil { try commitWithoutWaiting() }
            if replayCursor < recordedRouterSelections.count {
                selections = recordedRouterSelections[replayCursor]
            }
            replayCursor += 1
        } else {
            let waitStarted = DispatchTime.now().uptimeNanoseconds
            if let hoistedRouterBuffer {
                try waitForCommitted(hoistedRouterBuffer)
            } else {
                try flushAndWait()
            }
            recordHostSpan("router-wait", from: waitStarted)
            let routerStarted = DispatchTime.now().uptimeNanoseconds
            for slot in 0..<slots {
                let experts = readBackInts(
                    selectedExperts, count: moe.numExpertsPerTok,
                    offset: Self.slotOffset(slot, width: moe.numExpertsPerTok))
                let selectedWeights = readBack(
                    expertWeights, count: moe.numExpertsPerTok,
                    offset: Self.slotOffset(slot, width: moe.numExpertsPerTok))
                selections.append((experts, selectedWeights))
            }
            if recordsStageTiming {
                hostRouterNanoseconds += DispatchTime.now().uptimeNanoseconds - routerStarted
            }
        }
        if recordsRouterSelections {
            recordedRouterSelections.append(selections)
        }
        // The last position's selection is what the diagnostic seam reports,
        // as it was when a position was the unit.
        if let last = selections.last {
            routerSelections[block.index] = last
            onRouterSelected?(block.index, last.experts, last.weights)
        }

        // 4. The router-independent prefix, when the router was NOT hoisted:
        //    after the selection, as before.
        if hoistedRouterBuffer == nil {
            hostSpanStart = DispatchTime.now().uptimeNanoseconds
            try encodeRouterIndependentPrefix(
                ffnIndex: ffnIndex, ffnInput: ffnInput, shortcut: shortcut, slots: slots,
                hoisted: false)
            recordHostSpan("encode-prefix", from: hostSpanStart)
        }

        // 5. Each routed expert, WEIGHT-STATIONARY over the block: the
        //    expert's weight row is read once for every position in the block
        //    that routes to it.
        //
        //    A block of eight shares 41.3% of its (block, expert) pairs
        //    (`NemoChonkExpertReuseTests`), so the per-position loop read the
        //    same expert's weights up to eight times. Grouping the block's
        //    selections by expert and dispatching the slot kernel once per
        //    group is the win: w1 1.19-1.48x and w2 0.99-1.58x at slot counts
        //    1...8, bit-identical to the per-position kernel.
        hostSpanStart = DispatchTime.now().uptimeNanoseconds
        let encoder3 = try currentEncoder()
        if skipsRoutedExperts {
            // Diagnostic only: the routed experts' share of the window.
        } else {
            if usesGroupedExpertKernels {
                try encodeRoutedExpertsGrouped(
                    encoder3, ffnIndex: ffnIndex, selections: selections, slots: slots)
            } else if usesSlotExpertKernels {
                try encodeRoutedExpertsBySlot(
                    encoder3, ffnIndex: ffnIndex, selections: selections, slots: slots)
            } else {
                try encodeRoutedExpertsPerPosition(
                    encoder3, ffnIndex: ffnIndex, selections: selections, slots: slots)
            }
            // Commit the routed experts as soon as they are encoded: the GPU
            // starts the 0.84 s expert window while the host encodes the rest
            // of this block and the next block's mixer and router. The queue
            // is in-order and a commit is not a wait, so the arithmetic is
            // unchanged.
            recordHostSpan("encode-experts", from: hostSpanStart)
            if !usesSerialRoutedExpertCommit {
                stageLabel = "experts"
                try commitWithoutWaiting()
                stageLabel = "router"
            }
        }
        hostSpanStart = DispatchTime.now().uptimeNanoseconds
        let encoder2b = try currentEncoder()

        // 6. The routed norm and up projection, one pass for the whole block.
        //    The norm is one dispatch of `slots` threadgroups -- as a
        //    per-position loop it was 7,168 launches of one threadgroup each.
        try encodeRMSNormSlots(
            encoder2b, input: routedAccum, output: routedNormed,
            weight: "layers.\(ffnIndex).routed_expert_norm.weight",
            dim: latent, eps: config.normEps, stride: latent, slots: slots
        )
        try encodeGemv(encoder2b, weight: "layers.\(ffnIndex).routed_expert_up_proj.weight",
                       inDim: latent, outDim: dim, input: routedNormed, output: routedOut,
                       slots: slots)

        // 7. The shared expert, when it was NOT committed before the fill.
        if usesSerialSharedExpertOrder {
            try encodeSharedExpert(
                encoder2b, ffnIndex: ffnIndex, ffnInput: ffnInput, slots: slots)
        }

        // 8. routed + shared, for the whole block in two dispatches. Both are
        //    independent per position and both buffers are slot-major, so the
        //    slot is the high part of the flat index -- and as a per-position
        //    loop this was 14,336 launches over a 256-position prefill.
        try encodeVectorAddSlots(
            encoder2b, destination: routedOut, source: sharedOut, count: dim,
            stride: dim, slots: slots)
        try encodeStoreRows(
            encoder2b, source: routedOut, destination: output,
            destinationOffset: Self.slotElement(0, width: dim), count: dim,
            sourceSlotStride: dim, destinationSlotStride: dim, slots: slots)
        recordHostSpan("encode-suffix", from: hostSpanStart)
    }

    /// The MoE router for the whole block -- the gate GEMV and the top-k
    /// selection kernel -- into the current encoder.
    ///
    /// The selection itself is on the HOST: the readback after the wait
    /// decides which expert banks the next kernels read, which is why the
    /// router is the one host decision in a MoE block.
    private func encodeRouter(
        _ encoder: MTLComputeCommandEncoder,
        ffnIndex: Int, shortcut: MTLBuffer, slots: Int
    ) throws {
        let dim = config.dim
        let moe = config.moe
        try encodeGemv(encoder, weight: "layers.\(ffnIndex).gate.weight",
                       inDim: dim, outDim: moe.numExperts, input: shortcut,
                       output: routerLogits, slots: slots)
        let biases = try weights.tensor("layers.\(ffnIndex).router_biases")
        var biasOffset = biases.offset
        var expertCount = UInt32(moe.numExperts)
        var topK = UInt32(moe.numExpertsPerTok)
        var routedScale = moe.routedScale
        let lanes = 256
        // scores + keys (2 * numExperts floats), then the cross-warp
        // reduction: 32 floats of keys and 32 uints of indices. The staging is
        // per THREADGROUP, so batching the block does not multiply it.
        let routerStaging = Self.routerStagingBytes(numExperts: moe.numExperts)
        if usesPerPositionRouter {
            // The old schedule: one dispatch of one threadgroup per position,
            // the three slot-major buffers addressed by a buffer offset.
            var one: UInt32 = 1
            for slot in 0..<slots {
                encoder.setComputePipelineState(try pipeline(NemoChonkKernels.moeRouterSlots))
                encoder.setBuffer(
                    routerLogits, offset: Self.slotOffset(slot, width: moe.numExperts), index: 0)
                encoder.setBuffer(biases.buffer, offset: 0, index: 1)
                encoder.setBytes(&biasOffset, length: 8, index: 2)
                encoder.setBuffer(
                    selectedExperts, offset: Self.slotOffset(slot, width: moe.numExpertsPerTok),
                    index: 3)
                encoder.setBuffer(
                    expertWeights, offset: Self.slotOffset(slot, width: moe.numExpertsPerTok),
                    index: 4)
                encoder.setBytes(&expertCount, length: 4, index: 5)
                encoder.setBytes(&topK, length: 4, index: 6)
                encoder.setBytes(&routedScale, length: 4, index: 7)
                encoder.setBytes(&one, length: 4, index: 8)
                encoder.setBytes(&one, length: 4, index: 9)
                encoder.setBytes(&one, length: 4, index: 10)
                encoder.setBytes(&one, length: 4, index: 11)
                encoder.setThreadgroupMemoryLength(routerStaging, index: 0)
                dispatch(encoder, groups: 1, perGroup: lanes)
            }
        } else {
            var logitsStride = UInt32(moe.numExperts)
            var selectedStride = UInt32(moe.numExpertsPerTok)
            var weightsStride = UInt32(moe.numExpertsPerTok)
            var routerSlots = UInt32(slots)
            encoder.setComputePipelineState(try pipeline(NemoChonkKernels.moeRouterSlots))
            encoder.setBuffer(routerLogits, offset: 0, index: 0)
            encoder.setBuffer(biases.buffer, offset: 0, index: 1)
            encoder.setBytes(&biasOffset, length: 8, index: 2)
            encoder.setBuffer(selectedExperts, offset: 0, index: 3)
            encoder.setBuffer(expertWeights, offset: 0, index: 4)
            encoder.setBytes(&expertCount, length: 4, index: 5)
            encoder.setBytes(&topK, length: 4, index: 6)
            encoder.setBytes(&routedScale, length: 4, index: 7)
            encoder.setBytes(&logitsStride, length: 4, index: 8)
            encoder.setBytes(&selectedStride, length: 4, index: 9)
            encoder.setBytes(&weightsStride, length: 4, index: 10)
            encoder.setBytes(&routerSlots, length: 4, index: 11)
            encoder.setThreadgroupMemoryLength(routerStaging, index: 0)
            dispatch(encoder, groups: slots, perGroup: lanes)
        }
        stageLabel = "router"
    }

    /// The router-independent part of a MoE block: the latent shortcut
    /// projection, the routed accumulator clear, and (unless the serial order
    /// is requested) the shared expert.
    ///
    /// Encoded into the current buffer and committed WITHOUT waiting. In the
    /// hoisted order the current buffer already holds the mixer, so the GPU
    /// runs the whole mixer + shared-expert prefix behind the router buffer
    /// while the host waits for the selection, fills the arena and encodes the
    /// routed experts. The queue is in-order and a commit is not a wait, so
    /// the arithmetic is unchanged.
    private func encodeRouterIndependentPrefix(
        ffnIndex: Int, ffnInput: MTLBuffer, shortcut: MTLBuffer, slots: Int,
        hoisted: Bool
    ) throws {
        let dim = config.dim
        let moe = config.moe
        let latent = moe.expertLatentDim
        let encoder = try currentEncoder()
        try encodeGemv(encoder, weight: "layers.\(ffnIndex).routed_expert_down_proj.weight",
                       inDim: dim, outDim: latent, input: shortcut, output: routedInput,
                       slots: slots)
        try encodeClearSlots(
            encoder, buffer: routedAccum, count: latent, stride: latent, slots: slots)
        if !usesSerialSharedExpertOrder {
            try encodeSharedExpert(
                encoder, ffnIndex: ffnIndex, ffnInput: ffnInput, slots: slots)
            stageLabel = "shared"
        }
        // When the router was hoisted this buffer is committed before the
        // wait, so the GPU runs it while the host waits. When it was not, the
        // shared expert's commit is the only one there ever was; the serial
        // shared-expert arm leaves the buffer open for the routed experts,
        // exactly as before.
        if hoisted || !usesSerialSharedExpertOrder {
            try commitWithoutWaiting()
            stageLabel = "router"
        }
    }

    /// The shared expert: the FFN-normed input through one clamped-ReLU² MLP,
    /// one pass for the whole block. Router-independent, so it can be committed
    /// before the arena fill.
    private func encodeSharedExpert(
        _ encoder: MTLComputeCommandEncoder, ffnIndex: Int,
        ffnInput: MTLBuffer, slots: Int
    ) throws {
        let dim = config.dim
        let hidden = config.moe.expertHiddenDim
        try encodeGemv(encoder, weight: "layers.\(ffnIndex).shared_experts.w1.weight",
                       inDim: dim, outDim: hidden, input: ffnInput, output: sharedPre,
                       slots: slots)
        try encodeClampedRelu2Slots(
            encoder, values: sharedPre, count: hidden, stride: hidden, slots: slots)
        try encodeGemv(encoder, weight: "layers.\(ffnIndex).shared_experts.w2.weight",
                       inDim: hidden, outDim: dim, input: sharedPre, output: sharedOut,
                       slots: slots)
    }

    /// Writes the per-slot group order the reduce kernel adds in: each slot's
    /// selected groups in the router's own selection order. Both `bySlot` and
    /// the grouped schedule reduce through this table, so their accumulation
    /// order equals the per-position kernel's.
    private func writeGroupSlotOrder(
        _ selections: [(experts: [Int], weights: [Float])],
        groupIndex: [Int: Int]
    ) {
        let stride = max(1, config.moe.numExpertsPerTok)
        let capacity = Self.maxBlockSlots * stride
        let pointer = groupSlotOrder.contents().bindMemory(to: Int32.self, capacity: capacity)
        for slot in 0..<Self.maxBlockSlots {
            for k in 0..<stride {
                var entry: Int32 = -1
                if slot < selections.count, k < selections[slot].experts.count,
                   let group = groupIndex[selections[slot].experts[k]] {
                    entry = Int32(group)
                }
                pointer[slot * stride + k] = entry
            }
        }
    }

    /// Sums the per-group down partials into the slot accumulator in each
    /// slot's selection order (`groupSlotOrder`).
    private func encodeGroupReduce(
        _ encoder: MTLComputeCommandEncoder,
        groupCount: Int, slots: Int, width: Int
    ) throws {
        var groups = UInt32(groupCount)
        var slotCount = UInt32(slots)
        var widthValue = UInt32(width)
        var expertsPerSlot = UInt32(max(1, config.moe.numExpertsPerTok))
        encoder.setComputePipelineState(
            try pipeline(NemoChonkKernels.mxfp4GroupReduce))
        encoder.setBuffer(routedAccumGrouped, offset: 0, index: 0)
        encoder.setBuffer(routedAccum, offset: 0, index: 1)
        encoder.setBuffer(groupSlotOrder, offset: 0, index: 2)
        encoder.setBytes(&groups, length: 4, index: 3)
        encoder.setBytes(&slotCount, length: 4, index: 4)
        encoder.setBytes(&widthValue, length: 4, index: 5)
        encoder.setBytes(&expertsPerSlot, length: 4, index: 6)
        dispatch(encoder, threads: slots * width)
    }

    /// The routed experts, weight-stationary: group the block's selections by
    /// expert and dispatch the slot kernel once per group.
    ///
    /// The groups are in first-appearance order, and each group's slot indices
    /// and routing weights go into their own slice of the two host-visible
    /// buffers -- the GPU reads a buffer when it executes, so a shared slice
    /// would race the groups already encoded. Each group writes its own down
    /// partial rows and a final reduce sums them in each slot's selection
    /// order, which is what makes this path bit-identical to the per-position
    /// kernel for every slot count.
    private func encodeRoutedExpertsBySlot(
        _ encoder: MTLComputeCommandEncoder, ffnIndex: Int,
        selections: [(experts: [Int], weights: [Float])], slots: Int
    ) throws {
        let moe = config.moe
        let latent = moe.expertLatentDim
        let hidden = moe.expertHiddenDim
        var groups: [(expert: Int, slots: [Int], weights: [Float])] = []
        var groupIndex: [Int: Int] = [:]
        for (slot, selection) in selections.enumerated() {
            for (i, expert) in selection.experts.enumerated() {
                if let g = groupIndex[expert] {
                    groups[g].slots.append(slot)
                    groups[g].weights.append(selection.weights[i])
                } else {
                    groupIndex[expert] = groups.count
                    groups.append((expert, [slot], [selection.weights[i]]))
                }
            }
        }
        guard !groups.isEmpty else { return }
        writeGroupSlotOrder(selections, groupIndex: groupIndex)
        try encodeClear(
            encoder, buffer: routedAccumGrouped,
            count: groups.count * Self.maxBlockSlots * latent)
        let capacity = slots * moe.numExpertsPerTok * Self.maxBlockSlots
        let indexPointer = expertSlotIndices.contents().bindMemory(
            to: Int32.self, capacity: capacity)
        let weightPointer = expertSlotWeights.contents().bindMemory(
            to: Float.self, capacity: capacity)
        for (g, group) in groups.enumerated() {
            let base = g * Self.maxBlockSlots
            for (i, slot) in group.slots.enumerated() {
                indexPointer[base + i] = Int32(slot)
                weightPointer[base + i] = group.weights[i]
            }
        }
        // The arena can serve this block only when it holds every group at
        // once: a smaller arena would evict slots this loop has already bound
        // (see `encodeRoutedExpertsGrouped`).
        let arenaHoldsBlock = expertArena.map { $0.capacity >= groups.count } ?? false
        for (g, group) in groups.enumerated() {
            let slotCount = group.slots.count
            let slotIndicesOffset = g * Self.maxBlockSlots * MemoryLayout<Int32>.stride
            let slotWeightsOffset = g * Self.maxBlockSlots * MemoryLayout<Float>.stride
            let arenaStarted = DispatchTime.now().uptimeNanoseconds
            let banks = try expertBanks(
                layer: ffnIndex, expert: group.expert, useArena: arenaHoldsBlock
            )
            if recordsStageTiming {
                hostArenaNanoseconds += DispatchTime.now().uptimeNanoseconds - arenaStarted
            }
            try encodeExpertGemvSlots(
                encoder, bank: banks.w1, inDim: latent, outDim: hidden,
                input: routedInput, output: expertPre,
                slotIndicesOffset: slotIndicesOffset, slotCount: slotCount
            )
            for slot in group.slots {
                try encodeClampedRelu2(
                    encoder, values: expertPre, count: hidden,
                    offset: Self.slotOffset(slot, width: hidden))
            }
            try encodeExpertDownAccumulateSlots(
                encoder, bank: banks.w2, inDim: hidden, outDim: latent,
                input: expertPre, accumulator: routedAccumGrouped,
                slotIndicesOffset: slotIndicesOffset,
                slotWeightsOffset: slotWeightsOffset, slotCount: slotCount,
                group: g
            )
        }
        try encodeGroupReduce(
            encoder, groupCount: groups.count, slots: slots, width: latent)
    }


    /// The routed experts, GROUPED: one dispatch per slot count S covers every
    /// expert group of the block that has that S.
    ///
    /// The per-group form (`encodeRoutedExpertsBySlot`) dispatches w1 and w2
    /// once per expert group -- 47 groups for a block of eight, so 94
    /// dispatches a MoE block and ~84,000 over a 256-position prefill. A
    /// launch costs ~3.6 us (w1) / ~5.3 us (w2) of GPU window against 0.63 us
    /// of host encode time, measured on the repo's own metallib with a fixed
    /// 64-expert total and only the experts-per-dispatch varied.
    ///
    /// RACE-FREE BY CONSTRUCTION: a position routes to 10 experts, so one slot
    /// appears in 10 groups. The grouped dispatch runs every bucket
    /// concurrently, so the activation and the down partial are indexed by
    /// `(group * 8 + slot)` -- each group owns its own row -- and a final
    /// reduction sums the per-group partials into `routedAccum[slot]` in each
    /// slot's OWN router-selection order (`groupSlotOrder`), so the result is
    /// bit-identical to the per-position kernel for every slot count. The
    /// first version wrote the shared slot and differed on 4,608 of 6,144
    /// accumulator floats.
    private func encodeRoutedExpertsGrouped(
        _ encoder: MTLComputeCommandEncoder, ffnIndex: Int,
        selections: [(experts: [Int], weights: [Float])], slots: Int
    ) throws {
        let moe = config.moe
        let latent = moe.expertLatentDim
        let hidden = moe.expertHiddenDim
        let blockSlots = Self.maxBlockSlots

        // Group the block's selections by expert, in first-appearance order.
        var groups: [(expert: Int, slots: [Int], weights: [Float])] = []
        var groupIndex: [Int: Int] = [:]
        for (slot, selection) in selections.enumerated() {
            for (i, expert) in selection.experts.enumerated() {
                if let g = groupIndex[expert] {
                    groups[g].slots.append(slot)
                    groups[g].weights.append(selection.weights[i])
                } else {
                    groupIndex[expert] = groups.count
                    groups.append((expert, [slot], [selection.weights[i]]))
                }
            }
        }
        guard !groups.isEmpty else { return }
        writeGroupSlotOrder(selections, groupIndex: groupIndex)

        // Bucket the groups by slot count S: the kernel is templated on S, so
        // one dispatch per S is what keeps the accumulator in registers.
        var buckets: [[Int]] = Array(repeating: [], count: blockSlots + 1)
        for (g, group) in groups.enumerated() {
            buckets[min(group.slots.count, blockSlots)].append(g)
        }

        let weightPointer = groupWeightOffsets.contents().bindMemory(
            to: UInt64.self, capacity: groups.count)
        let scalePointer = groupScaleOffsets.contents().bindMemory(
            to: UInt64.self, capacity: groups.count)
        let w2WeightPointer = groupW2WeightOffsets.contents().bindMemory(
            to: UInt64.self, capacity: groups.count)
        let w2ScalePointer = groupW2ScaleOffsets.contents().bindMemory(
            to: UInt64.self, capacity: groups.count)
        let indexPointer = groupSlotIndices.contents().bindMemory(
            to: Int32.self, capacity: groups.count * blockSlots)
        let weightValuePointer = groupSlotWeights.contents().bindMemory(
            to: Float.self, capacity: groups.count * blockSlots)
        let idPointer = groupIds.contents().bindMemory(
            to: Int32.self, capacity: groups.count)

        // Fill every miss in the block in ONE parallel read, so the lookups
        // below hit. Serial, `slot(...)` holds the arena lock across its
        // `pread`: ~47 experts one at a time, 9.45 GB at 34.6 GB/s with the
        // GPU idle behind the router flush.
        //
        // When `overlapsExpertFill` is on, the reservation happens here and
        // the read runs on a background queue while the host resolves the
        // banks and encodes the expert dispatches; it is joined before the
        // buffer is committed. The bytes are the same and the slots are the
        // same, so the arithmetic is unchanged.
        //
        // CAPACITY: the arena must hold every distinct group of this block at
        // once. `beginPrefill` stops reserving at `capacity`, and the
        // `expertBanks` loop below would then evict slots whose offsets are
        // already captured in `banks` -- the GPU reads another expert's weights
        // as a plausible number with no error anywhere. The caller floors the
        // capacity at `NemoChonkArenaCapacity.minimumBlockSlots`; this is the
        // second half of that guard, for an override or a geometry change that
        // gets under it: when the arena cannot hold the block, the block runs
        // from the shard mappings instead.
        let arenaHoldsBlock = expertArena.map { $0.capacity >= groups.count } ?? false
        // The batched prefill below counts every hit and miss of the block;
        // the per-group lookups that follow are the same experts and must not
        // count them a second time.
        let batchedFillCounts = !usesSerialExpertFill && arenaHoldsBlock
        var pendingFill: NemoChonkExpertArena.PendingFill?
        let fillResult = FillResult()
        // Joins a background fill on EVERY exit from this function -- an error
        // thrown while resolving banks, looking up a pipeline or encoding would
        // otherwise leave the read running against a slot the caller may reuse
        // or unmapped memory.
        var fillOutcome: (start: UInt64, end: UInt64, error: NemoChonkArenaError?)?
        func joinPendingFill() {
            guard pendingFill != nil, fillOutcome == nil else { return }
            fillOutcome = fillResult.wait()
        }
        defer {
            joinPendingFill()
            if let outcome = fillOutcome {
                if recordsTimeline {
                    hostSpans.append(HostSpan(
                        name: "arena-fill", start: outcome.start, end: outcome.end))
                }
                if recordsStageTiming {
                    hostArenaNanoseconds += outcome.end - outcome.start
                }
            }
        }
        if !usesSerialExpertFill, arenaHoldsBlock,
           let arena = expertArena, let reader = arenaReader {
            if overlapsExpertFill {
                pendingFill = arena.beginPrefill(
                    layer: ffnIndex, experts: groups.map(\.expert),
                    offsets: { [weak self] expert in
                        self?.expertOffsets(layer: ffnIndex, expert: expert)
                    },
                    reader: reader
                )
                if let fill = pendingFill {
                    // `finishPrefill` reads into the arena's own buffer, and
                    // `fillResult` carries the error back; the closure retains
                    // `arena` (and therefore its slot buffer) for the read's
                    // lifetime, and `MappedShard` retains the shard buffers.
                    DispatchQueue.global(qos: .userInitiated).async {
                        let started = DispatchTime.now().uptimeNanoseconds
                        do {
                            try arena.finishPrefill(fill)
                            fillResult.record(
                                start: started, end: DispatchTime.now().uptimeNanoseconds,
                                error: nil)
                        } catch let error as NemoChonkArenaError {
                            fillResult.record(
                                start: started, end: DispatchTime.now().uptimeNanoseconds,
                                error: error)
                        } catch {
                            fillResult.record(
                                start: started, end: DispatchTime.now().uptimeNanoseconds,
                                error: .cannotOpen("\(error)"))
                        }
                    }
                }
            } else {
                let fillStarted = DispatchTime.now().uptimeNanoseconds
                try arena.prefill(
                    layer: ffnIndex, experts: groups.map(\.expert),
                    offsets: { [weak self] expert in
                        self?.expertOffsets(layer: ffnIndex, expert: expert)
                    },
                    reader: reader
                )
                recordHostSpan("arena-fill", from: fillStarted)
                if recordsStageTiming {
                    hostArenaNanoseconds += DispatchTime.now().uptimeNanoseconds - fillStarted
                }
            }
        }

        // Resolve every group's banks once. The arena is used for this block
        // only when it can hold all of them (see `arenaHoldsBlock`).
        let banksStarted = DispatchTime.now().uptimeNanoseconds
        var banks: [(w1: NemoChonkExpertBank, w2: NemoChonkExpertBank)] = []
        banks.reserveCapacity(groups.count)
        for group in groups {
            let arenaStarted = DispatchTime.now().uptimeNanoseconds
            let bank = try expertBanks(
                layer: ffnIndex, expert: group.expert, useArena: arenaHoldsBlock,
                countingHit: !batchedFillCounts, reservedBy: pendingFill
            )
            if recordsStageTiming {
                hostArenaNanoseconds += DispatchTime.now().uptimeNanoseconds - arenaStarted
            }
            banks.append(bank)
        }
        recordHostSpan("resolve-banks", from: banksStarted)

        // The grouped kernel binds ONE weight buffer and ONE scale buffer for
        // the whole bucket and addresses each group by byte offset, so every
        // group must live in the same pair of buffers. That is the arena
        // (every slot is a slice of `slotBuffer`); the mmap path puts each
        // expert in its own shard buffer, so it falls back to the per-group
        // form rather than binding the wrong bytes.
        // BOTH banks are checked: the grouped kernels bind `banks[first].w2`
        // for the down projection as well, so a block whose w1 lives in one
        // buffer and whose w2 lives in another would bind the wrong bytes.
        let sharedWeight = banks.allSatisfy {
            $0.w1.weight === banks[0].w1.weight && $0.w2.weight === banks[0].w2.weight
        }
        let sharedScale = banks.allSatisfy {
            $0.w1.scale === banks[0].w1.scale && $0.w2.scale === banks[0].w2.scale
        }
        guard sharedWeight, sharedScale else {
            // The per-group fallback must still join a background fill before
            // the caller commits: the GPU may read a slot it is writing.
            joinPendingFill()
            if let error = fillOutcome?.error { throw error }
            try encodeRoutedExpertsBySlot(
                encoder, ffnIndex: ffnIndex, selections: selections, slots: slots)
            return
        }

        // Lay the descriptors out in BUCKET order: the kernel reads
        // `groupWeightOffsets[bucket]` with a buffer offset, so a bucket's
        // entries must be contiguous. `groupIds` carries the ORIGINAL group
        // index, which is what the output row `(group * 8 + slot)` needs.
        var bucketBase: [Int] = Array(repeating: 0, count: blockSlots + 1)
        var cursor = 0
        for s in 1...blockSlots {
            bucketBase[s] = cursor
            for g in buckets[s] {
                let group = groups[g]
                weightPointer[cursor] = banks[g].w1.weightOffset
                scalePointer[cursor] = banks[g].w1.scaleOffset
                w2WeightPointer[cursor] = banks[g].w2.weightOffset
                w2ScalePointer[cursor] = banks[g].w2.scaleOffset
                idPointer[cursor] = Int32(g)
                for (i, slot) in group.slots.enumerated() {
                    indexPointer[cursor * blockSlots + i] = Int32(slot)
                    weightValuePointer[cursor * blockSlots + i] = group.weights[i]
                }
                cursor += 1
            }
        }

        // Zero the per-group partials the reduction reads: a group that does
        // not hold a slot must contribute 0 to it.
        try encodeClear(
            encoder, buffer: routedAccumGrouped,
            count: groups.count * blockSlots * latent)

        // One dispatch per slot count S, for w1+relu2 and for the down
        // projection. The grid is (outDim * bucketCount, 1, 1).
        for s in 1...blockSlots {
            let bucket = buckets[s]
            guard !bucket.isEmpty else { continue }
            let bucketCount = bucket.count
            let first = bucket[0]
            let base = bucketBase[s]

            // The bucket's descriptors are a contiguous slice of the arrays,
            // so the kernel reads `groupWeightOffsets[bucket]` with a buffer
            // offset rather than a copy.
            let weightOffset = base * MemoryLayout<UInt64>.stride
            let scaleOffset = base * MemoryLayout<UInt64>.stride
            let indexOffset = base * blockSlots * MemoryLayout<Int32>.stride
            let weightValueOffset = base * blockSlots * MemoryLayout<Float>.stride
            let idOffset = base * MemoryLayout<Int32>.stride

            var inDimL = UInt32(latent)
            var outDimH = UInt32(hidden)
            var clampScale = config.squaredReluTanhClampScale
            let lanes = 64
            encoder.setComputePipelineState(
                try pipeline(NemoChonkKernels.mxfp4GemvGroupsRelu2(s)))
            encoder.setBuffer(banks[first].w1.weight, offset: 0, index: 0)
            encoder.setBuffer(banks[first].w1.scale, offset: 0, index: 1)
            encoder.setBuffer(routedInput, offset: 0, index: 2)
            encoder.setBuffer(expertPreGrouped, offset: 0, index: 3)
            encoder.setBuffer(groupWeightOffsets, offset: weightOffset, index: 4)
            encoder.setBuffer(groupScaleOffsets, offset: scaleOffset, index: 5)
            encoder.setBuffer(groupSlotIndices, offset: indexOffset, index: 6)
            encoder.setBuffer(groupIds, offset: idOffset, index: 7)
            encoder.setBytes(&inDimL, length: 4, index: 8)
            encoder.setBytes(&outDimH, length: 4, index: 9)
            encoder.setBytes(&clampScale, length: 4, index: 10)
            encoder.setThreadgroupMemoryLength(
                Self.blockReductionStagingBytes(lanes: lanes, slots: s), index: 0)
            dispatch(encoder, groups: hidden * bucketCount, perGroup: lanes)

            var inDimH = UInt32(hidden)
            var outDimL = UInt32(latent)
            encoder.setComputePipelineState(
                try pipeline(NemoChonkKernels.mxfp4DownGroups(s)))
            encoder.setBuffer(banks[first].w2.weight, offset: 0, index: 0)
            encoder.setBuffer(banks[first].w2.scale, offset: 0, index: 1)
            encoder.setBuffer(expertPreGrouped, offset: 0, index: 2)
            encoder.setBuffer(routedAccumGrouped, offset: 0, index: 3)
            encoder.setBuffer(groupW2WeightOffsets, offset: weightOffset, index: 4)
            encoder.setBuffer(groupW2ScaleOffsets, offset: scaleOffset, index: 5)
            encoder.setBuffer(groupSlotIndices, offset: indexOffset, index: 6)
            encoder.setBuffer(groupSlotWeights, offset: weightValueOffset, index: 7)
            encoder.setBuffer(groupIds, offset: idOffset, index: 8)
            encoder.setBytes(&inDimH, length: 4, index: 9)
            encoder.setBytes(&outDimL, length: 4, index: 10)
            encoder.setThreadgroupMemoryLength(
                Self.blockReductionStagingBytes(lanes: lanes, slots: s), index: 0)
            dispatch(encoder, groups: latent * bucketCount, perGroup: lanes)
        }

        // Sum the per-group partials into the slot's accumulator in each
        // slot's router-selection order.
        try encodeGroupReduce(
            encoder, groupCount: groups.count, slots: slots, width: latent)

        // Join the background fill before the caller commits this buffer: the
        // GPU may read any expert slot the fill is still writing.
        joinPendingFill()
        if let error = fillOutcome?.error { throw error }
    }

    /// The routed experts, per position: the shape the graph ran before the
    /// slot kernels. Kept as the A/B arm (`usesSlotExpertKernels`) and as the
    /// reference the slot path is bit-identical to.
    private func encodeRoutedExpertsPerPosition(
        _ encoder: MTLComputeCommandEncoder, ffnIndex: Int,
        selections: [(experts: [Int], weights: [Float])], slots: Int
    ) throws {
        let moe = config.moe
        let latent = moe.expertLatentDim
        let hidden = moe.expertHiddenDim
        let distinctExperts = Set(selections.flatMap(\.experts)).count
        let arenaHoldsBlock = expertArena.map { $0.capacity >= distinctExperts } ?? false
        for (slot, selection) in selections.enumerated() {
            let slotLatent = Self.slotOffset(slot, width: latent)
            let slotHidden = Self.slotOffset(slot, width: hidden)
            for (i, expert) in selection.experts.enumerated() {
                let arenaStarted = DispatchTime.now().uptimeNanoseconds
                let banks = try expertBanks(
                    layer: ffnIndex, expert: expert, useArena: arenaHoldsBlock
                )
                if recordsStageTiming {
                    hostArenaNanoseconds += DispatchTime.now().uptimeNanoseconds - arenaStarted
                }
                try encodeExpertGemv(
                    encoder, bank: banks.w1, inDim: latent, outDim: hidden,
                    input: routedInput, output: expertPre,
                    inputOffset: slotLatent, outputOffset: slotHidden
                )
                try encodeClampedRelu2(
                    encoder, values: expertPre, count: hidden, offset: slotHidden)
                try encodeExpertDownAccumulate(
                    encoder, bank: banks.w2, inDim: hidden, outDim: latent,
                    input: expertPre, accumulator: routedAccum,
                    routingWeight: selection.weights[i],
                    inputOffset: slotHidden, accumulatorOffset: slotLatent
                )
            }
        }
    }

    /// One expert's four tensor offsets, resolved once and cached.
    private func expertOffsets(layer: Int, expert: Int) -> NemoChonkExpertOffsets? {
        let key = layer * 65_536 + expert
        if let cached = expertOffsetsCache[key] { return cached }
        guard let resolved = NemoChonkExpertOffsets.resolve(
            layer: layer, expert: expert, catalog: weights.catalog,
            shardFileOrigins: weights.shardFileOrigins
        ) else { return nil }
        expertOffsetsCache[key] = resolved
        return resolved
    }

    /// One expert's two banks: the arena slot when an arena is installed,
    /// otherwise the shard mappings.
    ///
    /// `reservedBy` is the in-flight fill that reserved this block's slots
    /// (`overlapsExpertFill`). A slot that fill pinned is neither resident nor
    /// free to reserve again -- `resident` answers nil for it (its bytes have
    /// not landed) and `take` refuses a second slot for a pair that already
    /// owns one -- so the fill's OWNER looks its reservation up on the fill
    /// instead of through `slot()`. Every other caller passes nil and gets the
    /// pinned-pair refusal, which is what a concurrent reader needs.
    private func expertBanks(
        layer: Int, expert: Int, useArena: Bool = true, countingHit: Bool = true,
        reservedBy fill: NemoChonkExpertArena.PendingFill? = nil
    ) throws -> (w1: NemoChonkExpertBank, w2: NemoChonkExpertBank) {
        if useArena, let arena = expertArena, let reader = arenaReader,
           let offsets = expertOffsets(layer: layer, expert: expert) {
            let slot: Int
            if let fill, let reserved = arena.reservedSlot(
                fill, layer: layer, expert: expert
            ) {
                // The fill counted this pair's miss in `beginPrefill`; the
                // lookup here is the same expert and must not count it again.
                slot = reserved
            } else {
                slot = try arena.slot(
                    layer: layer, expert: expert, offsets: offsets, reader: reader,
                    countingHit: countingHit
                )
            }
            let geometry = arena.geometry
            let base = UInt64(slot * geometry.slotBytes)
            let w1 = NemoChonkExpertBank(
                weight: arena.slotBuffer, weightOffset: base + UInt64(geometry.w1WeightOffset),
                scale: arena.slotBuffer, scaleOffset: base + UInt64(geometry.w1ScaleOffset),
                rows: config.moe.expertHiddenDim, columns: config.moe.expertLatentDim
            )
            let w2 = NemoChonkExpertBank(
                weight: arena.slotBuffer, weightOffset: base + UInt64(geometry.w2WeightOffset),
                scale: arena.slotBuffer, scaleOffset: base + UInt64(geometry.w2ScaleOffset),
                rows: config.moe.expertLatentDim, columns: config.moe.expertHiddenDim
            )
            return (w1, w2)
        }
        let w1 = try weights.expert("layers.\(layer).experts.\(expert).w1.weight")
        let w2 = try weights.expert("layers.\(layer).experts.\(expert).w2.weight")
        return (w1, w2)
    }

    /// One dense block: `w1` -> clamped ReLU² -> `w2`, one pass for the whole
    /// block.
    private func encodeDense(
        _ encoder: MTLComputeCommandEncoder,
        block: NemoChonkBlock, ffnIndex: Int,
        input: MTLBuffer, output: MTLBuffer,
        slots: Int
    ) throws {
        let dim = config.dim
        let hidden = config.hiddenDim
        try encodeGemv(encoder, weight: "layers.\(ffnIndex).ffn.ffn.w1.weight",
                       inDim: dim, outDim: hidden, input: input, output: densePre,
                       slots: slots)
        try encodeClampedRelu2Slots(
            encoder, values: densePre, count: hidden, stride: hidden, slots: slots)
        try encodeGemv(encoder, weight: "layers.\(ffnIndex).ffn.ffn.w2.weight",
                       inDim: hidden, outDim: dim, input: densePre, output: output,
                       slots: slots)
    }

    private func encodeClampedRelu2(
        _ encoder: MTLComputeCommandEncoder, values: MTLBuffer, count: Int,
        offset: Int = 0
    ) throws {
        var elementCount = UInt32(count)
        var clampScale = config.squaredReluTanhClampScale
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.clampedRelu2))
        encoder.setBuffer(values, offset: offset, index: 0)
        encoder.setBytes(&elementCount, length: 4, index: 1)
        encoder.setBytes(&clampScale, length: 4, index: 2)
        dispatch(encoder, threads: count)
    }

    /// The clamped squared ReLU over `slots` vectors of `count` floats, in
    /// place, in ONE dispatch. The vectors are independent and the buffer is
    /// slot-major, so the slot is the high part of the flat index.
    private func encodeClampedRelu2Slots(
        _ encoder: MTLComputeCommandEncoder, values: MTLBuffer, count: Int,
        stride: Int, slots: Int
    ) throws {
        var elementCount = UInt32(count)
        var clampScale = config.squaredReluTanhClampScale
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.clampedRelu2Slots))
        encoder.setBytes(&elementCount, length: 4, index: 1)
        encoder.setBytes(&clampScale, length: 4, index: 2)
        if usesPerPositionClampedRelu2 {
            // The old schedule: one dispatch of `count` threads per position,
            // the slot addressed by a buffer offset.
            var one: UInt32 = 1
            encoder.setBytes(&one, length: 4, index: 3)
            encoder.setBytes(&one, length: 4, index: 4)
            for slot in 0..<slots {
                encoder.setBuffer(
                    values, offset: Self.slotOffset(slot, width: stride), index: 0)
                dispatch(encoder, threads: count)
            }
            return
        }
        var slotStride = UInt32(stride)
        var slotCount = UInt32(slots)
        encoder.setBuffer(values, offset: 0, index: 0)
        encoder.setBytes(&slotStride, length: 4, index: 3)
        encoder.setBytes(&slotCount, length: 4, index: 4)
        dispatch(encoder, threads: slots * count)
    }

    /// The RMSNorm over `slots` vectors of `dim` floats, ONE THREADGROUP PER
    /// POSITION in a single dispatch. Both buffers are slot-major with `stride`
    /// elements per slot.
    private func encodeRMSNormSlots(
        _ encoder: MTLComputeCommandEncoder,
        input: MTLBuffer, output: MTLBuffer,
        weight name: String, dim: Int, eps: Float,
        stride: Int, slots: Int
    ) throws {
        let weight = try weights.tensor(name)
        var weightOffset = weight.offset
        var dimension = UInt32(dim)
        var epsilon = eps
        let lanes = 256
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.rmsNormSlots))
        encoder.setBuffer(weight.buffer, offset: 0, index: 1)
        encoder.setBytes(&weightOffset, length: 8, index: 2)
        encoder.setBytes(&dimension, length: 4, index: 4)
        encoder.setBytes(&epsilon, length: 4, index: 5)
        encoder.setThreadgroupMemoryLength(Self.reductionStagingBytes(lanes: lanes), index: 0)
        if usesPerPositionRMSNorm {
            // The old schedule: one dispatch of one threadgroup per position,
            // both buffers addressed by a buffer offset.
            var one: UInt32 = 1
            encoder.setBytes(&one, length: 4, index: 6)
            encoder.setBytes(&one, length: 4, index: 7)
            for slot in 0..<slots {
                let slotOffset = Self.slotOffset(slot, width: stride)
                encoder.setBuffer(input, offset: slotOffset, index: 0)
                encoder.setBuffer(output, offset: slotOffset, index: 3)
                dispatch(encoder, groups: 1, perGroup: lanes)
            }
            return
        }
        var slotStride = UInt32(stride)
        var slotCount = UInt32(slots)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(output, offset: 0, index: 3)
        encoder.setBytes(&slotStride, length: 4, index: 6)
        encoder.setBytes(&slotCount, length: 4, index: 7)
        dispatch(encoder, groups: slots, perGroup: lanes)
    }

    /// `slots` vectors of `count` floats added in ONE dispatch, both buffers
    /// slot-major with `stride` elements per slot.
    ///
    /// The MoE block folds the shared expert into the routed output once per
    /// position -- 7,168 dispatches over a 256-position prefill. The vectors
    /// are independent, so the slot is the high part of the flat index.
    private func encodeVectorAddSlots(
        _ encoder: MTLComputeCommandEncoder,
        destination: MTLBuffer, source: MTLBuffer, count: Int,
        stride: Int, slots: Int
    ) throws {
        var elementCount = UInt32(count)
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.vectorAddSlots))
        encoder.setBytes(&elementCount, length: 4, index: 2)
        if usesPerPositionVectorAdd {
            // The old schedule: one dispatch of `count` threads per position,
            // both buffers addressed by a buffer offset.
            var one: UInt32 = 1
            encoder.setBytes(&one, length: 4, index: 3)
            encoder.setBytes(&one, length: 4, index: 4)
            for slot in 0..<slots {
                let slotOffset = Self.slotOffset(slot, width: stride)
                encoder.setBuffer(destination, offset: slotOffset, index: 0)
                encoder.setBuffer(source, offset: slotOffset, index: 1)
                dispatch(encoder, threads: count)
            }
            return
        }
        var slotStride = UInt32(stride)
        var slotCount = UInt32(slots)
        encoder.setBuffer(destination, offset: 0, index: 0)
        encoder.setBuffer(source, offset: 0, index: 1)
        encoder.setBytes(&slotStride, length: 4, index: 3)
        encoder.setBytes(&slotCount, length: 4, index: 4)
        dispatch(encoder, threads: slots * count)
    }

    private func encodeClear(
        _ encoder: MTLComputeCommandEncoder, buffer: MTLBuffer, count: Int,
        offset: Int = 0
    ) throws {
        var elementCount = UInt32(count)
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.clear))
        encoder.setBuffer(buffer, offset: offset, index: 0)
        encoder.setBytes(&elementCount, length: 4, index: 1)
        dispatch(encoder, threads: count)
    }

    /// `slots` vectors of `count` floats zeroed in ONE dispatch, the buffer
    /// slot-major with `stride` elements per slot.
    private func encodeClearSlots(
        _ encoder: MTLComputeCommandEncoder, buffer: MTLBuffer, count: Int,
        stride: Int, slots: Int
    ) throws {
        var elementCount = UInt32(count)
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.clearSlots))
        encoder.setBytes(&elementCount, length: 4, index: 1)
        if usesPerPositionClear {
            // The old schedule: one dispatch of `count` threads per position,
            // the slot addressed by a buffer offset.
            var one: UInt32 = 1
            encoder.setBytes(&one, length: 4, index: 2)
            encoder.setBytes(&one, length: 4, index: 3)
            for slot in 0..<slots {
                encoder.setBuffer(
                    buffer, offset: Self.slotOffset(slot, width: stride), index: 0)
                dispatch(encoder, threads: count)
            }
            return
        }
        var slotStride = UInt32(stride)
        var slotCount = UInt32(slots)
        encoder.setBuffer(buffer, offset: 0, index: 0)
        encoder.setBytes(&slotStride, length: 4, index: 2)
        encoder.setBytes(&slotCount, length: 4, index: 3)
        dispatch(encoder, threads: slots * count)
    }

    // MARK: - The head

    /// The unembedding: `logits = output.weight * hidden`, BF16 rows through
    /// the same GEMV kernel the projections use.
    private func encodeHead(
        _ encoder: MTLComputeCommandEncoder, hiddenOffset: Int = 0
    ) throws {
        try encodeGemv(
            encoder, weight: "output.weight",
            inDim: config.dim, outDim: config.vocabSize,
            input: hidden, output: logits,
            inputOffset: hiddenOffset
        )
    }
}
