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
    public static let gdpGates = "nemo_gdp_gates"
    public static let l2Normalize = "nemo_l2_normalize"
    public static let gdpHouseholder = "nemo_gdp_householder"
    public static let gdpGatedNorm = "nemo_gdp_gated_norm"
    public static let layerNorm = "nemo_layer_norm"
    public static let rmsNorm = "nemo_rms_norm"
    public static let clampedRelu2 = "nemo_clamped_relu2"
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
    public static let moeRouter = "nemo_moe_router"
    public static let mxfp4Gemv = "nemo_mxfp4_gemv"
    public static let mxfp4DownAccumulate = "nemo_mxfp4_down_accumulate"
    /// The coalesced forms of the two above: one threadgroup per output row,
    /// lanes striding the blocks. The one-thread forms dispatch `outDim`
    /// threads (768 for an expert's w2), which is three threadgroups on a
    /// 40-core GPU; these are what the graph runs.
    public static let mxfp4GemvRows = "nemo_mxfp4_gemv_rows"
    public static let mxfp4DownAccumulateRows = "nemo_mxfp4_down_accumulate_rows"
    public static let vectorAdd = "nemo_vector_add"
    public static let clear = "nemo_clear"
    /// Reused from the shared library: the BF16 dot product, in the
    /// threadgroup-per-row form and the one-thread-per-row form.
    public static let bf16GemvRows = "bf16_gemv_rows"
    public static let bf16Gemv = "bf16_gemv"

    public static let all: [String] = [
        mxfp8Dequantize, embeddingSeed, wideResidualRead, wideResidualWrite,
        gdpConvSilu, gdpGates, l2Normalize, gdpHouseholder, gdpGatedNorm,
        layerNorm, rmsNorm, clampedRelu2, indexerScores, sparseAttentionScores,
        softmaxRows, sparseAttentionValues, sparseAttentionValuesRows, storeRow,
        moeRouter, mxfp4Gemv,
        mxfp4DownAccumulate, mxfp4GemvRows, mxfp4DownAccumulateRows,
        vectorAdd, clear, bf16GemvRows, bf16Gemv,
    ]
}

// MARK: - Device weights

/// One routed expert's packed MXFP4 bank, as a kernel addresses it.
nonisolated public struct NemoChonkExpertBank: Sendable {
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
    private let shardBuffers: [UInt32: MTLBuffer]
    private let commandQueue: MTLCommandQueue
    private let dequantPipeline: MTLComputePipelineState
    private let lock = NSLock()
    private var converted: [String: MTLBuffer] = [:]
    private var conversionFailure: [String: String] = [:]

    public init(
        config: NemoChonkConfig,
        catalog: NemoChonkWeightCatalog,
        shardBuffers: [UInt32: MTLBuffer],
        device: MTLDevice,
        commandQueue: MTLCommandQueue,
        library: MTLLibrary
    ) throws {
        guard let function = library.makeFunction(name: NemoChonkKernels.mxfp8Dequantize) else {
            throw NemoChonkMetalError.missingPipeline(NemoChonkKernels.mxfp8Dequantize)
        }
        self.config = config
        self.catalog = catalog
        self.device = device
        self.shardBuffers = shardBuffers
        self.commandQueue = commandQueue
        self.dequantPipeline = try device.makeComputePipelineState(function: function)
    }

    /// The buffer and byte offset a kernel binds for `name`.
    ///
    /// A weight with a `qscale_weight` partner answers its CONVERTED buffer at
    /// offset 0; everything else answers its shard mapping at its own offset.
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
        return (buffer, ref.byteOffset)
    }

    /// One routed expert's packed MXFP4 bank: the weight and its scale
    /// companion, both straight from the shard mapping.
    public func expert(_ name: String) throws -> NemoChonkExpertBank {
        guard let ref = catalog.tensor(name) else {
            throw NemoChonkMetalError.missingTensor(name)
        }
        guard ref.shape.count == 2 else {
            throw NemoChonkMetalError.unsupported("\(name) is \(ref.shape), not 2-D")
        }
        guard let scaleRef = catalog.tensor(name + "_scale") else {
            throw NemoChonkMetalError.missingTensor(name + "_scale")
        }
        guard let weightBuffer = shardBuffers[ref.shardIndex],
              let scaleBuffer = shardBuffers[scaleRef.shardIndex] else {
            throw NemoChonkMetalError.missingTensor("\(name): its shard is not mapped")
        }
        return NemoChonkExpertBank(
            weight: weightBuffer, weightOffset: ref.byteOffset,
            scale: scaleBuffer, scaleOffset: scaleRef.byteOffset,
            rows: ref.shape[0], columns: ref.shape[1] * 2
        )
    }

    /// Whether `name` is a routed expert bank (as opposed to the shared expert).
    public static func isRoutedExpert(_ name: String) -> Bool {
        name.contains(".experts.") && !name.contains(".shared_experts.")
    }

    /// The converted BF16 buffer for an MXFP8 weight, built on first use.
    private func convertedBuffer(
        _ name: String, ref: NemoChonkTensorRef, scaleName: String
    ) throws -> MTLBuffer {
        lock.lock()
        if let existing = converted[name] {
            lock.unlock()
            return existing
        }
        if let failure = conversionFailure[name] {
            lock.unlock()
            throw NemoChonkMetalError.allocationFailed("\(name): \(failure)")
        }
        lock.unlock()

        guard let scaleRef = catalog.tensor(scaleName) else {
            throw NemoChonkMetalError.missingTensor(scaleName)
        }
        guard let weightBuffer = shardBuffers[ref.shardIndex],
              let scaleBuffer = shardBuffers[scaleRef.shardIndex] else {
            throw NemoChonkMetalError.missingTensor("\(name): its shard is not mapped")
        }
        let rows = ref.shape[0]
        let columns = ref.shape[1]
        let total = rows * columns
        guard columns % 32 == 0, total > 0 else {
            throw NemoChonkMetalError.unsupported("\(name) is \(ref.shape), not a block-32 MXFP8 weight")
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
            conversionFailure[name] = "\(error)"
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

// MARK: - The device graph

/// The Mistral 5 Nano device executor: one numerical graph, used by chunked
/// prefill and single-position decode alike.
///
/// It conforms to `NemoChonkPositionForward`, so the turn runner, the prefix
/// reuse rule and the chunked-prefill contracts are the SAME code the host
/// graph runs under. What differs is only where the arithmetic happens.
nonisolated public final class NemoChonkMetalForward: NemoChonkPositionForward, @unchecked Sendable {
    public let config: NemoChonkConfig
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let weights: NemoChonkDeviceWeights
    public let positionLimit: Int
    public private(set) var storedPositions: Int = 0
    /// The token ids this sequence forwarded, one per position. The authority
    /// `reusablePrefix` compares a prompt against, exactly as the host's
    /// `NemoChonkSequenceState.tokenHistory` is.
    public private(set) var tokenHistory: [Int] = []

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
    private let selectedRows: MTLBuffer

    // MoE / dense scratch.
    private let routerLogits: MTLBuffer
    private let selectedExperts: MTLBuffer
    private let expertWeights: MTLBuffer
    private let routedInput: MTLBuffer
    private let routedAccum: MTLBuffer
    private let expertPre: MTLBuffer
    private let expertAct: MTLBuffer
    private let expertPost: MTLBuffer
    private let routedNormed: MTLBuffer
    private let routedOut: MTLBuffer
    private let sharedPre: MTLBuffer
    private let sharedAct: MTLBuffer
    private let sharedOut: MTLBuffer
    private let densePre: MTLBuffer
    private let denseAct: MTLBuffer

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
    /// GPU nanoseconds per labelled segment since `resetStageTiming`.
    public private(set) var stageTiming: [String: UInt64] = [:]
    /// Command buffers committed since `resetStageTiming`.
    public private(set) var flushCount = 0
    /// Wall nanoseconds spent blocked in `waitUntilCompleted` since
    /// `resetStageTiming`.
    public private(set) var waitNanoseconds: UInt64 = 0
    /// The label the next flush is charged to.
    private var stageLabel = "position"
    /// The block type the current flush belongs to, so a stage's cost can be
    /// read per block kind ("gdp/moe:router" against "sparse/none:indexer").
    private var blockLabel = "position"
    /// Host nanoseconds spent in the indexer's top-k sort and the router's
    /// selection readback, since `resetStageTiming`. These are the two places
    /// the graph stops and thinks on the CPU, so they are the two places a
    /// long context pays for.
    public private(set) var hostTopKNanoseconds: UInt64 = 0
    public private(set) var hostRouterNanoseconds: UInt64 = 0
    /// Host nanoseconds spent resolving an expert's arena slot (the lookup, the
    /// LRU bookkeeping and the `pread` fill) since `resetStageTiming`.
    public private(set) var hostArenaNanoseconds: UInt64 = 0

    public func resetStageTiming() {
        stageTiming.removeAll(keepingCapacity: true)
        flushCount = 0
        waitNanoseconds = 0
        hostTopKNanoseconds = 0
        hostRouterNanoseconds = 0
        hostArenaNanoseconds = 0
    }

    /// One line for the load log / the profile.
    public func describeStageTiming() -> String {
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

    /// The routed-expert arena, when one is installed. Without it the routed
    /// experts are read straight from the shard mappings (the mmap), which is
    /// correct but re-reads 0.936 GB per position from the page cache.
    public private(set) var expertArena: NemoChonkExpertArena?
    /// The `pread` reader the arena fills from.
    private var arenaReader: NemoChonkArenaShardReader?

    /// Diagnostic seam: called after each block with the streams, for the
    /// block-by-block comparison against the host graph.
    public var onBlockComplete: ((_ blockIndex: Int, _ streams: [Float]) -> Void)?
    /// Diagnostic seam: called with the router's selection for a MoE block.
    public var onRouterSelected: ((_ blockIndex: Int, _ experts: [Int], _ weights: [Float]) -> Void)?
    /// Diagnostic seam: called with the indexer's selected rows for a sparse block.
    public var onIndexerSelected: ((_ blockIndex: Int, _ selected: [Int]) -> Void)?
    /// Diagnostic seam: called with a block's mixer output.
    public var onMixerComplete: ((_ blockIndex: Int, _ output: [Float]) -> Void)?
    /// Diagnostic seam: called with a block's FFN output.
    public var onFFNComplete: ((_ blockIndex: Int, _ output: [Float]) -> Void)?

    /// The last selection each MoE block's router made.
    public private(set) var routerSelections: [Int: (experts: [Int], weights: [Float])] = [:]
    /// The last selection each sparse block's indexer made.
    public private(set) var indexerSelections: [Int: [Int]] = [:]
    /// The final hidden row the last `forwardToken` produced.
    public private(set) var lastHidden: [Float] = []

    public init(
        config: NemoChonkConfig,
        catalog: NemoChonkWeightCatalog,
        shardBuffers: [UInt32: MTLBuffer],
        device: MTLDevice,
        commandQueue: MTLCommandQueue,
        library: MTLLibrary,
        maxPositions: Int
    ) throws {
        self.config = config
        self.device = device
        self.commandQueue = commandQueue
        self.positionLimit = max(1, maxPositions)
        self.weights = try NemoChonkDeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            device: device, commandQueue: commandQueue, library: library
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
        let qDim = gdp.nQKHeads * gdp.qkHeadDim
        let kDim = gdp.nQKHeads * gdp.numHouseholder * gdp.qkHeadDim
        let vDimTotal = gdp.nVHeads * gdp.numHouseholder * gdp.vHeadDim
        let outDim = gdp.nVHeads * gdp.vHeadDim
        let channels = qDim + kDim + vDimTotal
        let limit = self.positionLimit

        func floatBuffer(_ count: Int, _ label: String) throws -> MTLBuffer {
            guard count > 0,
                  let buffer = device.makeBuffer(
                      length: count * MemoryLayout<Float>.stride, options: .storageModeShared
                  ) else {
                throw NemoChonkMetalError.allocationFailed(label)
            }
            return buffer
        }

        self.streams = try floatBuffer(config.wideResidual.numResiduals * dim, "streams")
        self.mixerInput = try floatBuffer(dim, "mixerInput")
        self.shortcut = try floatBuffer(dim, "shortcut")
        self.ffnInput = try floatBuffer(dim, "ffnInput")
        self.mixerOutput = try floatBuffer(dim, "mixerOutput")
        self.ffnOutput = try floatBuffer(dim, "ffnOutput")
        self.hidden = try floatBuffer(dim, "hidden")
        self.logits = try floatBuffer(config.vocabSize, "logits")

        self.gdpQ = try floatBuffer(qDim, "gdpQ")
        self.gdpK = try floatBuffer(kDim, "gdpK")
        self.gdpV = try floatBuffer(vDimTotal, "gdpV")
        self.gdpGate = try floatBuffer(outDim, "gdpGate")
        self.gdpDecay = try floatBuffer(gdp.nVHeads, "gdpDecay")
        self.gdpBetaLogits = try floatBuffer(gdp.nVHeads * gdp.numHouseholder, "gdpBetaLogits")
        self.gdpConv = try floatBuffer(channels, "gdpConv")
        self.gdpAlpha = try floatBuffer(gdp.nVHeads, "gdpAlpha")
        self.gdpBeta = try floatBuffer(gdp.nVHeads * gdp.numHouseholder, "gdpBeta")
        self.gdpKQ = try floatBuffer(gdp.nQKHeads * gdp.numHouseholder * gdp.qkHeadDim, "gdpKQ")
        self.gdpQH = try floatBuffer(gdp.nQKHeads * gdp.qkHeadDim, "gdpQH")
        self.gdpOut = try floatBuffer(outDim, "gdpOut")
        self.gdpNormed = try floatBuffer(outDim, "gdpNormed")

        self.sparseQ = try floatBuffer(config.nHeads * config.headDim, "sparseQ")
        self.sparseK = try floatBuffer(config.nKVHeads * config.headDim, "sparseK")
        self.sparseV = try floatBuffer(config.nKVHeads * config.headDim, "sparseV")
        self.indexerQ = try floatBuffer(dsa.nHeads * dsa.headDim, "indexerQ")
        self.indexerKRaw = try floatBuffer(dsa.headDim, "indexerKRaw")
        self.indexerK = try floatBuffer(dsa.headDim, "indexerK")
        self.indexerW = try floatBuffer(dsa.nHeads, "indexerW")
        self.indexerQIn = try floatBuffer(dim, "indexerQIn")
        self.indexerScores = try floatBuffer(limit, "indexerScores")
        self.sparseLogits = try floatBuffer(config.nHeads * min(dsa.topk, limit), "sparseLogits")
        self.sparseAttention = try floatBuffer(config.nHeads * config.headDim, "sparseAttention")
        self.selectedRows = try floatBuffer(min(dsa.topk, limit), "selectedRows")

        self.routerLogits = try floatBuffer(moe.numExperts, "routerLogits")
        self.selectedExperts = try floatBuffer(moe.numExpertsPerTok, "selectedExperts")
        self.expertWeights = try floatBuffer(moe.numExpertsPerTok, "expertWeights")
        self.routedInput = try floatBuffer(moe.expertLatentDim, "routedInput")
        self.routedAccum = try floatBuffer(moe.expertLatentDim, "routedAccum")
        self.expertPre = try floatBuffer(moe.expertHiddenDim, "expertPre")
        self.expertAct = try floatBuffer(moe.expertHiddenDim, "expertAct")
        self.expertPost = try floatBuffer(moe.expertLatentDim, "expertPost")
        self.routedNormed = try floatBuffer(moe.expertLatentDim, "routedNormed")
        self.routedOut = try floatBuffer(dim, "routedOut")
        self.sharedPre = try floatBuffer(moe.expertHiddenDim, "sharedPre")
        self.sharedAct = try floatBuffer(moe.expertHiddenDim, "sharedAct")
        self.sharedOut = try floatBuffer(dim, "sharedOut")
        self.densePre = try floatBuffer(config.hiddenDim, "densePre")
        self.denseAct = try floatBuffer(config.hiddenDim, "denseAct")

        var recurrent: [MTLBuffer] = []
        var convState: [MTLBuffer] = []
        var kCache: [MTLBuffer] = []
        var vCache: [MTLBuffer] = []
        var indexerKCache: [MTLBuffer] = []
        for block in config.blocks {
            if block.mixer == .gdp {
                recurrent.append(try floatBuffer(gdp.nVHeads * gdp.vHeadDim * gdp.qkHeadDim, "gdp recurrent"))
                convState.append(try floatBuffer(channels * (gdp.convKernelSize - 1), "gdp conv"))
            } else {
                recurrent.append(try floatBuffer(1, "unused"))
                convState.append(try floatBuffer(1, "unused"))
            }
            if block.mixer == .sparse {
                kCache.append(try floatBuffer(limit * config.headDim, "sparse K"))
                vCache.append(try floatBuffer(limit * config.headDim, "sparse V"))
                indexerKCache.append(try floatBuffer(limit * dsa.headDim, "indexer K"))
            } else {
                kCache.append(try floatBuffer(1, "unused"))
                vCache.append(try floatBuffer(1, "unused"))
                indexerKCache.append(try floatBuffer(1, "unused"))
            }
        }
        self.gdpRecurrent = recurrent
        self.gdpConvState = convState
        self.sparseKCache = kCache
        self.sparseVCache = vCache
        self.sparseIndexerK = indexerKCache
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
        encoder.endEncoding()
        commandBuffer.commit()
        let waitStarted = DispatchTime.now().uptimeNanoseconds
        commandBuffer.waitUntilCompleted()
        if recordsStageTiming {
            waitNanoseconds += DispatchTime.now().uptimeNanoseconds - waitStarted
            let start = commandBuffer.gpuStartTime
            let end = commandBuffer.gpuEndTime
            if end > start {
                let key = blockLabel == "position" ? stageLabel : "\(blockLabel):\(stageLabel)"
                stageTiming[key, default: 0] += UInt64((end - start) * 1_000_000_000)
            }
            flushCount += 1
        }
        if let error = commandBuffer.error { throw error }
        pendingEncoder = nil
        pendingCommandBuffer = nil
    }

    /// Closes the open encoder without committing, for an error path.
    private func abortEncoding() {
        pendingEncoder?.endEncoding()
        pendingEncoder = nil
        pendingCommandBuffer = nil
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

    /// The staging a reduction over `lanes` threads needs: one float per SIMD
    /// group, rounded to the device's 16-byte granularity.
    ///
    /// Every reduction site in this graph goes through this, so the rounding
    /// cannot be forgotten at one of them: a 64-thread threadgroup asks for 8
    /// bytes, and four of the seven sites dispatch with 64 lanes.
    static func reductionStagingBytes(lanes: Int) -> Int {
        threadgroupBytes((lanes / 32) * MemoryLayout<Float>.stride)
    }

    private func pipeline(_ name: String) throws -> MTLComputePipelineState {
        guard let state = pipelines[name] else {
            throw NemoChonkMetalError.missingPipeline(name)
        }
        return state
    }

    private func dispatch(
        _ encoder: MTLComputeCommandEncoder, threads: Int, perGroup: Int = 256
    ) {
        guard threads > 0 else { return }
        encoder.dispatchThreads(
            MTLSize(width: threads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(perGroup, threads), height: 1, depth: 1)
        )
    }

    private func dispatch(
        _ encoder: MTLComputeCommandEncoder, groups: Int, perGroup: Int
    ) {
        guard groups > 0 else { return }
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
    private func encodeGemv(
        _ encoder: MTLComputeCommandEncoder,
        weight name: String,
        inDim: Int, outDim: Int,
        input: MTLBuffer, output: MTLBuffer,
        inputOffset: Int = 0, outputOffset: Int = 0
    ) throws {
        let tensor = try weights.tensor(name)
        let lanes = 64
        var weightOffset = tensor.offset
        var inDimension = UInt32(inDim)
        var outDimension = UInt32(outDim)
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
        input: MTLBuffer, output: MTLBuffer
    ) throws {
        var weightOffset = bank.weightOffset
        var scaleOffset = bank.scaleOffset
        var inDimension = UInt32(inDim)
        var outDimension = UInt32(outDim)
        let lanes = 64
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.mxfp4GemvRows))
        encoder.setBuffer(bank.weight, offset: 0, index: 0)
        encoder.setBuffer(bank.scale, offset: 0, index: 1)
        encoder.setBuffer(input, offset: 0, index: 2)
        encoder.setBuffer(output, offset: 0, index: 3)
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
        input: MTLBuffer, accumulator: MTLBuffer, routingWeight: Float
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
        encoder.setBuffer(input, offset: 0, index: 2)
        encoder.setBuffer(accumulator, offset: 0, index: 3)
        encoder.setBytes(&weightOffset, length: 8, index: 4)
        encoder.setBytes(&scaleOffset, length: 8, index: 5)
        encoder.setBytes(&inDimension, length: 4, index: 6)
        encoder.setBytes(&outDimension, length: 4, index: 7)
        encoder.setBytes(&weight, length: 4, index: 8)
        encoder.setThreadgroupMemoryLength(Self.reductionStagingBytes(lanes: lanes), index: 0)
        dispatch(encoder, groups: outDim, perGroup: lanes)
    }

    // MARK: - Position forward

    /// Drops the sequence so the next forward starts at position 0.
    public func reset() {
        storedPositions = 0
        tokenHistory.removeAll(keepingCapacity: true)
        routerSelections.removeAll()
        indexerSelections.removeAll()
        lastHidden = []
        for buffer in gdpRecurrent { zero(buffer) }
        for buffer in gdpConvState { zero(buffer) }
        for buffer in sparseKCache { zero(buffer) }
        for buffer in sparseVCache { zero(buffer) }
        for buffer in sparseIndexerK { zero(buffer) }
        zero(streams)
    }

    /// Installs the routed-expert arena. The reader is opened over the
    /// checkpoint's shard files, in shard-index order.
    public func installExpertArena(
        capacity: Int, shardURLs: [URL]
    ) throws {
        guard let geometry = NemoChonkExpertSlotGeometry.make(config: config) else {
            throw NemoChonkArenaError.noSlotBuffer
        }
        let reader = try NemoChonkArenaShardReader(urls: shardURLs)
        let arena = try NemoChonkExpertArena(
            capacity: capacity, geometry: geometry, device: device
        )
        expertArena = arena
        arenaReader = reader
    }

    /// Removes the arena; the routed experts fall back to the shard mappings.
    public func removeExpertArena() {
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
        } catch {
            encoder.endEncoding()
        }
    }

    /// How much of `promptTokenIds` this sequence provably holds.
    ///
    /// The same rule the host sequence state applies, for the same reason: the
    /// token history is the authority, and the answer is either the WHOLE
    /// stored sequence or nothing, because the GDP recurrence cannot be
    /// unwound.
    public func reusablePrefix(proposedPrefix: Int, promptTokenIds: [Int]) -> Int {
        let stored = storedPositions
        guard stored > 0, tokenHistory.count == stored else { return 0 }
        let cap = max(0, min(proposedPrefix, stored, promptTokenIds.count - 1))
        guard cap == stored else { return 0 }
        for index in 0..<stored where tokenHistory[index] != promptTokenIds[index] {
            return 0
        }
        return stored
    }

    /// Only the no-op target is exact: the GDP recurrence cannot be unwound.
    public func rollbackIsExact(to positions: Int) -> Bool {
        positions == storedPositions
    }

    /// A shorter target is not reachable exactly, so this is `reset()`.
    public func rollback(to positions: Int) {
        guard positions == storedPositions else {
            reset()
            return
        }
    }

    /// Runs one position and returns its logits.
    public func forwardToken(_ token: Int, position: Int) throws -> [Float] {
        guard position == storedPositions else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is not the sequence tail \(storedPositions)"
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
        _ = try beginEncoding()
        do {
            try encodeEmbedding(try currentEncoder(), token: token)
            try encodeTrunk(position: position)
            try encodeHead(try currentEncoder())
            stageLabel = "head"
            try flushAndWait()
        } catch {
            // An encoder left open is a Metal assertion in dealloc, which
            // would hide the real error behind a crash. Close it first.
            abortEncoding()
            throw error
        }

        let hidden = readBack(hidden, count: config.dim)
        lastHidden = hidden
        let output = readBack(logits, count: config.vocabSize)
        storedPositions = position + 1
        tokenHistory.append(token)
        return output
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
        guard position == storedPositions else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is not the sequence tail \(storedPositions)"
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
        _ = try beginEncoding()
        do {
            try encodeEmbedding(try currentEncoder(), token: token)
            try encodeTrunk(position: position)
            stageLabel = "head"
            try flushAndWait()
        } catch {
            abortEncoding()
            throw error
        }
        lastHidden = readBack(hidden, count: config.dim)
        storedPositions = position + 1
        tokenHistory.append(token)
    }

    /// The same skip for an image row.
    public func forwardEmbeddingRowWithoutHead(
        _ row: [Float], token: Int, position: Int
    ) throws {
        guard position == storedPositions else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is not the sequence tail \(storedPositions)"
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
        _ = try beginEncoding()
        do {
            try encodeStreamsFromRow(try currentEncoder(), row: row)
            try encodeTrunk(position: position)
            stageLabel = "head"
            try flushAndWait()
        } catch {
            abortEncoding()
            throw error
        }
        lastHidden = readBack(hidden, count: config.dim)
        storedPositions = position + 1
        tokenHistory.append(token)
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
        guard position == storedPositions else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is not the sequence tail \(storedPositions)"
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
        _ = try beginEncoding()
        do {
            try encodeStreamsFromRow(try currentEncoder(), row: row)
            try encodeTrunk(position: position)
            try encodeHead(try currentEncoder())
            stageLabel = "head"
            try flushAndWait()
        } catch {
            abortEncoding()
            throw error
        }
        let hiddenRow = readBack(hidden, count: config.dim)
        lastHidden = hiddenRow
        let output = readBack(logits, count: config.vocabSize)
        storedPositions = position + 1
        tokenHistory.append(token)
        return output
    }

    /// Seeds the three streams from an explicit row: the same repeat the
    /// embedding kernel does, from a host buffer.
    private func encodeStreamsFromRow(
        _ encoder: MTLComputeCommandEncoder, row: [Float]
    ) throws {
        let dim = config.dim
        let residuals = config.wideResidual.numResiduals
        let pointer = streams.contents().bindMemory(to: Float.self, capacity: residuals * dim)
        for s in 0..<residuals {
            for i in 0..<dim { pointer[s * dim + i] = row[i] }
        }
        _ = encoder
    }

    private func readBack(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let pointer = buffer.contents().bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }

    private func readBackInts(_ buffer: MTLBuffer, count: Int) -> [Int] {
        let pointer = buffer.contents().bindMemory(to: Int32.self, capacity: count)
        return (0..<count).map { Int(pointer[$0]) }
    }

    /// Seeds the three streams from the embedding row.
    private func encodeEmbedding(_ encoder: MTLComputeCommandEncoder, token: Int) throws {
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
        encoder.setBuffer(streams, offset: 0, index: 5)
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

    /// Whether any diagnostic seam is installed. A seam reads a shared buffer
    /// back on the host, which is only correct after the GPU has run: without
    /// a flush the readback sees the PREVIOUS position's bytes.
    private var seamsActive: Bool {
        onBlockComplete != nil || onMixerComplete != nil || onFFNComplete != nil
    }

    /// Runs the 40-block trunk for one position.
    private func encodeTrunk(position: Int) throws {
        let dim = config.dim
        let eps = config.normEps
        let maxForget = config.wideResidual.maxForget
        let residuals = config.wideResidual.numResiduals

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
                dim: dim, residuals: residuals, eps: eps
            )
            // 2. A MoE block's shortcut read is taken from the streams AT BLOCK
            //    INPUT, so it must be read before the mixer write lands.
            if block.ffn == .moe {
                try encodeWideResidualRead(
                    encoder, output: shortcut,
                    readLogit: "layers.\(s).shortcut_moe_reader.read_logit",
                    normWeight: "layers.\(s).shortcut_moe_pre_norm.weight",
                    dim: dim, residuals: residuals, eps: eps
                )
            }
            // 3. The mixer.
            switch block.mixer {
            case .gdp:
                try encodeGDP(encoder, block: block, input: mixerInput, output: mixerOutput)
            case .sparse:
                try encodeSparse(
                    encoder, block: block, input: mixerInput, output: mixerOutput, position: position
                )
                // The sparse block flushed for its top-k; re-open for the write.
                encoder = try currentEncoder()
            }
            if onMixerComplete != nil {
                try flushAndWait()
                onMixerComplete?(block.index, readBack(mixerOutput, count: dim))
                encoder = try currentEncoder()
            }
            // 4. Write the mixer update.
            try encodeWideResidualWrite(
                encoder, update: mixerOutput,
                writeLogit: "layers.\(s).attention_connection.writer.write_logit",
                retentionLogit: "layers.\(s).attention_connection.writer.discount.retention_logit",
                dim: dim, residuals: residuals, maxForget: maxForget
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
                    dim: dim, residuals: residuals, eps: eps
                )
                if block.ffn == .moe {
                    try encodeMoE(
                        encoder, block: block, ffnIndex: ffnIndex,
                        ffnInput: ffnInput, shortcut: shortcut, output: ffnOutput
                    )
                    // The MoE block flushed for its router; re-open for the write.
                    encoder = try currentEncoder()
                } else {
                    try encodeDense(
                        encoder, block: block, ffnIndex: ffnIndex,
                        input: ffnInput, output: ffnOutput
                    )
                }
                if onFFNComplete != nil {
                    try flushAndWait()
                    onFFNComplete?(block.index, readBack(ffnOutput, count: dim))
                    encoder = try currentEncoder()
                }
                try encodeWideResidualWrite(
                    encoder, update: ffnOutput,
                    writeLogit: "layers.\(ffnIndex).ffn_connection.writer.write_logit",
                    retentionLogit: "layers.\(ffnIndex).ffn_connection.writer.discount.retention_logit",
                    dim: dim, residuals: residuals, maxForget: maxForget
                )
            }
            if onBlockComplete != nil {
                try flushAndWait()
                onBlockComplete?(block.index, readBack(streams, count: residuals * dim))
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
            dim: dim, residuals: residuals, eps: eps
        )
    }

    /// `mix = sum_s bf16(sigmoid(read_logit_s)) * x_s`, round the mix to BF16,
    /// then RMSNorm with the BF16 gain, rounded to BF16.
    private func encodeWideResidualRead(
        _ encoder: MTLComputeCommandEncoder,
        output: MTLBuffer,
        readLogit: String,
        normWeight: String,
        dim: Int, residuals: Int, eps: Float
    ) throws {
        let logit = try weights.tensor(readLogit)
        let gain = try weights.tensor(normWeight)
        var logitOffset = logit.offset
        var gainOffset = gain.offset
        var dimension = UInt32(dim)
        var residualCount = UInt32(residuals)
        var epsilon = eps
        let lanes = 256
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.wideResidualRead))
        encoder.setBuffer(streams, offset: 0, index: 0)
        encoder.setBuffer(logit.buffer, offset: 0, index: 1)
        encoder.setBytes(&logitOffset, length: 8, index: 2)
        encoder.setBuffer(gain.buffer, offset: 0, index: 3)
        encoder.setBytes(&gainOffset, length: 8, index: 4)
        encoder.setBuffer(output, offset: 0, index: 5)
        encoder.setBytes(&dimension, length: 4, index: 6)
        encoder.setBytes(&residualCount, length: 4, index: 7)
        encoder.setBytes(&epsilon, length: 4, index: 8)
        encoder.setThreadgroupMemoryLength(Self.reductionStagingBytes(lanes: lanes), index: 0)
        dispatch(encoder, groups: 1, perGroup: lanes)
    }

    /// `x_s = bf16(update * 2*sigmoid(write_logit_s) + x_s * (1 - max_forget *
    /// sigmoid(-retention_logit_s)))`.
    private func encodeWideResidualWrite(
        _ encoder: MTLComputeCommandEncoder,
        update: MTLBuffer,
        writeLogit: String, retentionLogit: String,
        dim: Int, residuals: Int, maxForget: Float
    ) throws {
        let write = try weights.tensor(writeLogit)
        let retention = try weights.tensor(retentionLogit)
        var writeOffset = write.offset
        var retentionOffset = retention.offset
        var dimension = UInt32(dim)
        var residualCount = UInt32(residuals)
        var forget = maxForget
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.wideResidualWrite))
        encoder.setBuffer(streams, offset: 0, index: 0)
        encoder.setBuffer(update, offset: 0, index: 1)
        encoder.setBuffer(write.buffer, offset: 0, index: 2)
        encoder.setBytes(&writeOffset, length: 8, index: 3)
        encoder.setBuffer(retention.buffer, offset: 0, index: 4)
        encoder.setBytes(&retentionOffset, length: 8, index: 5)
        encoder.setBytes(&dimension, length: 4, index: 6)
        encoder.setBytes(&residualCount, length: 4, index: 7)
        encoder.setBytes(&forget, length: 4, index: 8)
        dispatch(encoder, threads: residuals * dim)
    }

    // MARK: - The GDP mixer

    /// One GDP block: `wqkv_gate`, the width-4 convolution over `[q|k|v]`, the
    /// gates, the Householder delta rule, the gated RMSNorm and `wo`.
    private func encodeGDP(
        _ encoder: MTLComputeCommandEncoder,
        block: NemoChonkBlock,
        input: MTLBuffer, output: MTLBuffer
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

        // 1. q, k, v, gate, decay, beta.
        try encodeGemv(encoder, weight: "layers.\(s).attention.wq.weight",
                       inDim: dim, outDim: qDim, input: input, output: gdpQ)
        try encodeGemv(encoder, weight: "layers.\(s).attention.wk.weight",
                       inDim: dim, outDim: kDim, input: input, output: gdpK)
        try encodeGemv(encoder, weight: "layers.\(s).attention.wv.weight",
                       inDim: dim, outDim: vDimTotal, input: input, output: gdpV)
        try encodeGemv(encoder, weight: "layers.\(s).attention.wo_gate.weight",
                       inDim: dim, outDim: outDim, input: input, output: gdpGate)
        try encodeGemv(encoder, weight: "layers.\(s).attention.w_decay.weight",
                       inDim: dim, outDim: vHeads, input: input, output: gdpDecay)
        try encodeGemv(encoder, weight: "layers.\(s).attention.w_beta.weight",
                       inDim: dim, outDim: vHeads * householder, input: input, output: gdpBetaLogits)

        // 2. The width-4 causal convolution over [q|k|v], then SiLU.
        try encodeConvSegment(
            encoder, weight: "layers.\(s).attention.q_conv1d.weight",
            input: gdpQ, channels: qDim, stateOffset: 0, outputOffset: 0,
            state: gdpConvState[block.index]
        )
        try encodeConvSegment(
            encoder, weight: "layers.\(s).attention.k_conv1d.weight",
            input: gdpK, channels: kDim, stateOffset: qDim, outputOffset: qDim,
            state: gdpConvState[block.index]
        )
        try encodeConvSegment(
            encoder, weight: "layers.\(s).attention.v_conv1d.weight",
            input: gdpV, channels: vDimTotal, stateOffset: qDim + kDim, outputOffset: qDim + kDim,
            state: gdpConvState[block.index]
        )

        // 3. alpha and beta.
        let aLog = try weights.tensor("layers.\(s).attention.decay.A_log")
        let dtBias = try weights.tensor("layers.\(s).attention.decay.dt_bias")
        var aLogOffset = aLog.offset
        var dtBiasOffset = dtBias.offset
        var vHeadCount = UInt32(vHeads)
        var totalBeta = UInt32(vHeads * householder)
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.gdpGates))
        encoder.setBuffer(gdpDecay, offset: 0, index: 0)
        encoder.setBuffer(gdpBetaLogits, offset: 0, index: 1)
        encoder.setBuffer(aLog.buffer, offset: 0, index: 2)
        encoder.setBytes(&aLogOffset, length: 8, index: 3)
        encoder.setBuffer(dtBias.buffer, offset: 0, index: 4)
        encoder.setBytes(&dtBiasOffset, length: 8, index: 5)
        encoder.setBuffer(gdpAlpha, offset: 0, index: 6)
        encoder.setBuffer(gdpBeta, offset: 0, index: 7)
        encoder.setBytes(&vHeadCount, length: 4, index: 8)
        encoder.setBytes(&totalBeta, length: 4, index: 9)
        dispatch(encoder, threads: max(vHeads, vHeads * householder))

        // 4. L2-normalize the k vectors (kq) and the q vectors (qh).
        try encodeL2Normalize(
            encoder, input: gdpConv, inputOffset: qDim, output: gdpKQ,
            width: qkDim, vectors: qHeads * householder
        )
        try encodeL2Normalize(
            encoder, input: gdpConv, inputOffset: 0, output: gdpQH,
            width: qkDim, vectors: qHeads
        )

        // 5. The Householder delta rule.
        var vOffset = UInt32(qDim + kDim)
        var vHeadsValue = UInt32(vHeads)
        var vDimValue = UInt32(vDim)
        var qkDimValue = UInt32(qkDim)
        var householderValue = UInt32(householder)
        var scale = 1 / sqrtf(Float(qkDim))
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.gdpHouseholder))
        encoder.setBuffer(gdpRecurrent[block.index], offset: 0, index: 0)
        encoder.setBuffer(gdpAlpha, offset: 0, index: 1)
        encoder.setBuffer(gdpBeta, offset: 0, index: 2)
        encoder.setBuffer(gdpKQ, offset: 0, index: 3)
        encoder.setBuffer(gdpConv, offset: 0, index: 4)
        encoder.setBytes(&vOffset, length: 4, index: 5)
        encoder.setBuffer(gdpQH, offset: 0, index: 6)
        encoder.setBuffer(gdpOut, offset: 0, index: 7)
        encoder.setBytes(&vHeadsValue, length: 4, index: 8)
        encoder.setBytes(&vDimValue, length: 4, index: 9)
        encoder.setBytes(&qkDimValue, length: 4, index: 10)
        encoder.setBytes(&householderValue, length: 4, index: 11)
        encoder.setBytes(&scale, length: 4, index: 12)
        dispatch(encoder, threads: vHeads * vDim)

        // 6. The gated RMSNorm, one threadgroup per head.
        let oNorm = try weights.tensor("layers.\(s).attention.o_norm.weight")
        var oNormOffset = oNorm.offset
        var vDimNorm = UInt32(vDim)
        var epsilon = config.normEps
        let lanes = 64
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.gdpGatedNorm))
        encoder.setBuffer(gdpOut, offset: 0, index: 0)
        encoder.setBuffer(gdpGate, offset: 0, index: 1)
        encoder.setBuffer(oNorm.buffer, offset: 0, index: 2)
        encoder.setBytes(&oNormOffset, length: 8, index: 3)
        encoder.setBuffer(gdpNormed, offset: 0, index: 4)
        encoder.setBytes(&vDimNorm, length: 4, index: 5)
        encoder.setBytes(&epsilon, length: 4, index: 6)
        encoder.setThreadgroupMemoryLength(Self.reductionStagingBytes(lanes: lanes), index: 0)
        dispatch(encoder, groups: vHeads, perGroup: lanes)

        // 7. wo.
        try encodeGemv(encoder, weight: "layers.\(s).attention.wo.weight",
                       inDim: outDim, outDim: dim, input: gdpNormed, output: output)
    }

    /// One segment of the width-4 causal convolution, then SiLU.
    private func encodeConvSegment(
        _ encoder: MTLComputeCommandEncoder,
        weight name: String,
        input: MTLBuffer, channels: Int,
        stateOffset: Int, outputOffset: Int,
        state: MTLBuffer
    ) throws {
        let tensor = try weights.tensor(name)
        var weightOffset = tensor.offset
        var offset = UInt32(stateOffset)
        var outOffset = UInt32(outputOffset)
        var channelCount = UInt32(channels)
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.gdpConvSilu))
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(tensor.buffer, offset: 0, index: 1)
        encoder.setBytes(&weightOffset, length: 8, index: 2)
        encoder.setBuffer(state, offset: 0, index: 3)
        encoder.setBytes(&offset, length: 4, index: 4)
        encoder.setBuffer(gdpConv, offset: 0, index: 5)
        encoder.setBytes(&outOffset, length: 4, index: 6)
        encoder.setBytes(&channelCount, length: 4, index: 7)
        dispatch(encoder, threads: channels)
    }

    /// L2-normalize `vectors` vectors of `width` floats.
    private func encodeL2Normalize(
        _ encoder: MTLComputeCommandEncoder,
        input: MTLBuffer, inputOffset: Int, output: MTLBuffer,
        width: Int, vectors: Int
    ) throws {
        var offset = UInt32(inputOffset)
        var widthValue = UInt32(width)
        var epsilon: Float = 1e-6
        let lanes = 64
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.l2Normalize))
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBytes(&offset, length: 4, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.setBytes(&widthValue, length: 4, index: 3)
        encoder.setBytes(&epsilon, length: 4, index: 4)
        encoder.setThreadgroupMemoryLength(Self.reductionStagingBytes(lanes: lanes), index: 0)
        dispatch(encoder, groups: vectors, perGroup: lanes)
    }

    // MARK: - The sparse block

    /// One sparse block: `wq`/`wk`/`wv` (MXFP8), the indexer, the causal
    /// top-k (selected on the HOST), the attention over the selected rows, and
    /// `wo`.
    ///
    /// The top-k is a host decision because it decides which rows the attention
    /// reads next; the flush is the one host round trip in the trunk.
    private func encodeSparse(
        _ encoder: MTLComputeCommandEncoder,
        block: NemoChonkBlock,
        input: MTLBuffer, output: MTLBuffer, position: Int
    ) throws {
        let s = block.mixerSublayer
        let dim = config.dim
        let headDim = config.headDim
        let nHeads = config.nHeads
        let kvHeads = config.nKVHeads
        let dsa = config.dsa
        let qDim = nHeads * headDim
        let kvDim = kvHeads * headDim

        // 1. q, k, v.
        try encodeGemv(encoder, weight: "layers.\(s).attention.wq.weight",
                       inDim: dim, outDim: qDim, input: input, output: sparseQ)
        try encodeGemv(encoder, weight: "layers.\(s).attention.wk.weight",
                       inDim: dim, outDim: kvDim, input: input, output: sparseK)
        try encodeGemv(encoder, weight: "layers.\(s).attention.wv.weight",
                       inDim: dim, outDim: kvDim, input: input, output: sparseV)

        // 2. Store this position's K/V rows.
        try encodeStoreRow(
            encoder, source: sparseK, destination: sparseKCache[block.index],
            destinationOffset: position * headDim, count: kvDim
        )
        try encodeStoreRow(
            encoder, source: sparseV, destination: sparseVCache[block.index],
            destinationOffset: position * headDim, count: kvDim
        )

        // 3. The indexer.
        try encodeLayerNorm(
            encoder, input: input, output: indexerQIn,
            weight: "layers.\(s).attention.indexer.q_input_norm.weight",
            bias: "layers.\(s).attention.indexer.q_input_norm.bias",
            dim: dim, eps: dsa.normEps
        )
        try encodeGemv(encoder, weight: "layers.\(s).attention.indexer.wq_b.weight",
                       inDim: dim, outDim: dsa.nHeads * dsa.headDim,
                       input: indexerQIn, output: indexerQ)
        try encodeGemv(encoder, weight: "layers.\(s).attention.indexer.wk.weight",
                       inDim: dim, outDim: dsa.headDim, input: input, output: indexerKRaw)
        try encodeLayerNorm(
            encoder, input: indexerKRaw, output: indexerK,
            weight: "layers.\(s).attention.indexer.k_norm.weight",
            bias: "layers.\(s).attention.indexer.k_norm.bias",
            dim: dsa.headDim, eps: dsa.normEps
        )
        try encodeGemv(encoder, weight: "layers.\(s).attention.indexer.weights_proj.weight",
                       inDim: dim, outDim: dsa.nHeads, input: input, output: indexerW)
        try encodeStoreRow(
            encoder, source: indexerK, destination: sparseIndexerK[block.index],
            destinationOffset: position * dsa.headDim, count: dsa.headDim
        )

        // 4. The causal scores over every position so far.
        let count = position + 1
        let weightsScale = (1 / sqrtf(Float(dsa.headDim))) * (1 / sqrtf(Float(dsa.nHeads)))
        var nHeadCount = UInt32(dsa.nHeads)
        var indexerHeadDim = UInt32(dsa.headDim)
        var positionCount = UInt32(count)
        var scaleValue = weightsScale
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.indexerScores))
        encoder.setBuffer(indexerQ, offset: 0, index: 0)
        encoder.setBuffer(sparseIndexerK[block.index], offset: 0, index: 1)
        encoder.setBuffer(indexerW, offset: 0, index: 2)
        encoder.setBytes(&nHeadCount, length: 4, index: 3)
        encoder.setBytes(&indexerHeadDim, length: 4, index: 4)
        encoder.setBytes(&positionCount, length: 4, index: 5)
        encoder.setBytes(&scaleValue, length: 4, index: 6)
        encoder.setBuffer(indexerScores, offset: 0, index: 7)
        dispatch(encoder, threads: count)
        stageLabel = "indexer"
        try flushAndWait()

        // The top-k, on the host: the same total order the host graph sorts by
        // (score desc, index asc), so a tie picks the lower index.
        let topkStarted = DispatchTime.now().uptimeNanoseconds
        let scores = readBack(indexerScores, count: count)
        let topk = min(dsa.topk, count)
        var selected = Array(0..<count)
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
        indexerSelections[block.index] = selected
        onIndexerSelected?(block.index, selected)

        // Write the selection into the device buffer the attention reads.
        let selectionPointer = selectedRows.contents().bindMemory(to: Int32.self, capacity: topk)
        for (i, row) in selected.enumerated() { selectionPointer[i] = Int32(row) }

        // 5. The attention over the selected rows.
        let encoder2 = try beginEncoding()
        let scale = 1 / sqrtf(Float(headDim))
        var headCount = UInt32(nHeads)
        var headDimValue = UInt32(headDim)
        var selectedCount = UInt32(selected.count)
        var attentionScale = scale
        encoder2.setComputePipelineState(try pipeline(NemoChonkKernels.sparseAttentionScores))
        encoder2.setBuffer(sparseQ, offset: 0, index: 0)
        encoder2.setBuffer(sparseKCache[block.index], offset: 0, index: 1)
        encoder2.setBuffer(selectedRows, offset: 0, index: 2)
        encoder2.setBytes(&headCount, length: 4, index: 3)
        encoder2.setBytes(&headDimValue, length: 4, index: 4)
        encoder2.setBytes(&selectedCount, length: 4, index: 5)
        encoder2.setBytes(&attentionScale, length: 4, index: 6)
        encoder2.setBuffer(sparseLogits, offset: 0, index: 7)
        dispatch(encoder2, threads: nHeads * selected.count)

        // Softmax over each head's selected logits.
        let lanes = 64
        var countValue = UInt32(selected.count)
        encoder2.setComputePipelineState(try pipeline(NemoChonkKernels.softmaxRows))
        encoder2.setBuffer(sparseLogits, offset: 0, index: 0)
        encoder2.setBytes(&countValue, length: 4, index: 1)
        encoder2.setThreadgroupMemoryLength(Self.reductionStagingBytes(lanes: lanes), index: 0)
        dispatch(encoder2, groups: nHeads, perGroup: lanes)

        // The weighted sum of the selected V rows, one threadgroup per
        // (head, dim) with the lanes striding the selected rows.
        let valueLanes = 64
        encoder2.setComputePipelineState(try pipeline(NemoChonkKernels.sparseAttentionValuesRows))
        encoder2.setBuffer(sparseLogits, offset: 0, index: 0)
        encoder2.setBuffer(sparseVCache[block.index], offset: 0, index: 1)
        encoder2.setBuffer(selectedRows, offset: 0, index: 2)
        encoder2.setBytes(&headCount, length: 4, index: 3)
        encoder2.setBytes(&headDimValue, length: 4, index: 4)
        encoder2.setBytes(&selectedCount, length: 4, index: 5)
        encoder2.setBuffer(sparseAttention, offset: 0, index: 6)
        encoder2.setThreadgroupMemoryLength(
            Self.reductionStagingBytes(lanes: valueLanes), index: 0)
        dispatch(encoder2, groups: nHeads * headDim, perGroup: valueLanes)

        // 6. wo.
        try encodeGemv(encoder2, weight: "layers.\(s).attention.wo.weight",
                       inDim: qDim, outDim: dim, input: sparseAttention, output: output)
    }

    private func encodeStoreRow(
        _ encoder: MTLComputeCommandEncoder,
        source: MTLBuffer, destination: MTLBuffer,
        destinationOffset: Int, count: Int
    ) throws {
        var offset = UInt32(destinationOffset)
        var elementCount = UInt32(count)
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.storeRow))
        encoder.setBuffer(source, offset: 0, index: 0)
        encoder.setBuffer(destination, offset: 0, index: 1)
        encoder.setBytes(&offset, length: 4, index: 2)
        encoder.setBytes(&elementCount, length: 4, index: 3)
        dispatch(encoder, threads: count)
    }

    private func encodeLayerNorm(
        _ encoder: MTLComputeCommandEncoder,
        input: MTLBuffer, output: MTLBuffer,
        weight weightName: String, bias biasName: String,
        dim: Int, eps: Float
    ) throws {
        let weight = try weights.tensor(weightName)
        let bias = try weights.tensor(biasName)
        var weightOffset = weight.offset
        var biasOffset = bias.offset
        var dimension = UInt32(dim)
        var epsilon = eps
        let lanes = 256
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.layerNorm))
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(weight.buffer, offset: 0, index: 1)
        encoder.setBytes(&weightOffset, length: 8, index: 2)
        encoder.setBuffer(bias.buffer, offset: 0, index: 3)
        encoder.setBytes(&biasOffset, length: 8, index: 4)
        encoder.setBuffer(output, offset: 0, index: 5)
        encoder.setBytes(&dimension, length: 4, index: 6)
        encoder.setBytes(&epsilon, length: 4, index: 7)
        encoder.setThreadgroupMemoryLength(Self.reductionStagingBytes(lanes: lanes), index: 0)
        dispatch(encoder, groups: 1, perGroup: lanes)
    }

    // MARK: - The feed-forward

    /// One MoE block: the router (selected on the host), the latent shortcut
    /// projections, the routed experts' packed MXFP4 banks, the routed norm and
    /// up projection, and the shared expert.
    private func encodeMoE(
        _ encoder: MTLComputeCommandEncoder,
        block: NemoChonkBlock, ffnIndex: Int,
        ffnInput: MTLBuffer, shortcut: MTLBuffer, output: MTLBuffer
    ) throws {
        let dim = config.dim
        let moe = config.moe
        let latent = moe.expertLatentDim
        let hidden = moe.expertHiddenDim

        // 1. The router's logits, then the selection on the HOST (it decides
        //    which expert banks the kernels read next).
        try encodeGemv(encoder, weight: "layers.\(ffnIndex).gate.weight",
                       inDim: dim, outDim: moe.numExperts, input: shortcut, output: routerLogits)
        let biases = try weights.tensor("layers.\(ffnIndex).router_biases")
        var biasOffset = biases.offset
        var expertCount = UInt32(moe.numExperts)
        var topK = UInt32(moe.numExpertsPerTok)
        var routedScale = moe.routedScale
        let lanes = 256
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.moeRouter))
        encoder.setBuffer(routerLogits, offset: 0, index: 0)
        encoder.setBuffer(biases.buffer, offset: 0, index: 1)
        encoder.setBytes(&biasOffset, length: 8, index: 2)
        encoder.setBuffer(selectedExperts, offset: 0, index: 3)
        encoder.setBuffer(expertWeights, offset: 0, index: 4)
        encoder.setBytes(&expertCount, length: 4, index: 5)
        encoder.setBytes(&topK, length: 4, index: 6)
        encoder.setBytes(&routedScale, length: 4, index: 7)
        // scores + keys (2 * numExperts floats), then the cross-warp reduction:
        // 32 floats of keys and 32 uints of indices.
        encoder.setThreadgroupMemoryLength(
            Self.threadgroupBytes(2 * moe.numExperts * MemoryLayout<Float>.stride + 64 * 4),
            index: 0
        )
        dispatch(encoder, groups: 1, perGroup: lanes)
        stageLabel = "router"
        try flushAndWait()

        let routerStarted = DispatchTime.now().uptimeNanoseconds
        let experts = readBackInts(selectedExperts, count: moe.numExpertsPerTok)
        let selectedWeights = readBack(expertWeights, count: moe.numExpertsPerTok)
        if recordsStageTiming {
            hostRouterNanoseconds += DispatchTime.now().uptimeNanoseconds - routerStarted
        }
        routerSelections[block.index] = (experts, selectedWeights)
        onRouterSelected?(block.index, experts, selectedWeights)

        // 2. The latent shortcut projection and the routed accumulator.
        let encoder2 = try beginEncoding()
        try encodeGemv(encoder2, weight: "layers.\(ffnIndex).routed_expert_down_proj.weight",
                       inDim: dim, outDim: latent, input: shortcut, output: routedInput)
        try encodeClear(encoder2, buffer: routedAccum, count: latent)

        // 3. Each routed expert: w1 (MXFP4) -> clamped ReLU² -> w2 accumulate.
        for (i, expert) in experts.enumerated() {
            let arenaStarted = DispatchTime.now().uptimeNanoseconds
            let banks = try expertBanks(layer: ffnIndex, expert: expert)
            if recordsStageTiming {
                hostArenaNanoseconds += DispatchTime.now().uptimeNanoseconds - arenaStarted
            }
            try encodeExpertGemv(
                encoder2, bank: banks.w1, inDim: latent, outDim: hidden,
                input: routedInput, output: expertPre
            )
            try encodeClampedRelu2(encoder2, values: expertPre, count: hidden)
            try encodeExpertDownAccumulate(
                encoder2, bank: banks.w2, inDim: hidden, outDim: latent,
                input: expertPre, accumulator: routedAccum, routingWeight: selectedWeights[i]
            )
        }

        // 4. The routed norm and up projection.
        try encodeRMSNorm(
            encoder2, input: routedAccum, output: routedNormed,
            weight: "layers.\(ffnIndex).routed_expert_norm.weight",
            dim: latent, eps: config.normEps
        )
        try encodeGemv(encoder2, weight: "layers.\(ffnIndex).routed_expert_up_proj.weight",
                       inDim: latent, outDim: dim, input: routedNormed, output: routedOut)

        // 5. The shared expert: the FFN-normed input through one clamped-ReLU²
        //    MLP.
        try encodeGemv(encoder2, weight: "layers.\(ffnIndex).shared_experts.w1.weight",
                       inDim: dim, outDim: hidden, input: ffnInput, output: sharedPre)
        try encodeClampedRelu2(encoder2, values: sharedPre, count: hidden)
        try encodeGemv(encoder2, weight: "layers.\(ffnIndex).shared_experts.w2.weight",
                       inDim: hidden, outDim: dim, input: sharedPre, output: sharedOut)

        // 6. routed + shared.
        try encodeVectorAdd(encoder2, destination: routedOut, source: sharedOut, count: dim)
        try encodeStoreRow(
            encoder2, source: routedOut, destination: output, destinationOffset: 0, count: dim
        )
    }

    /// One expert's two banks: the arena slot when an arena is installed,
    /// otherwise the shard mappings.
    private func expertBanks(
        layer: Int, expert: Int
    ) throws -> (w1: NemoChonkExpertBank, w2: NemoChonkExpertBank) {
        if let arena = expertArena, let reader = arenaReader,
           let offsets = NemoChonkExpertOffsets.resolve(
               layer: layer, expert: expert, catalog: weights.catalog
           ) {
            let slot = try arena.slot(
                layer: layer, expert: expert, offsets: offsets, reader: reader
            )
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

    /// One dense block: `w1` -> clamped ReLU² -> `w2`.
    private func encodeDense(
        _ encoder: MTLComputeCommandEncoder,
        block: NemoChonkBlock, ffnIndex: Int,
        input: MTLBuffer, output: MTLBuffer
    ) throws {
        let dim = config.dim
        let hidden = config.hiddenDim
        try encodeGemv(encoder, weight: "layers.\(ffnIndex).ffn.ffn.w1.weight",
                       inDim: dim, outDim: hidden, input: input, output: densePre)
        try encodeClampedRelu2(encoder, values: densePre, count: hidden)
        try encodeGemv(encoder, weight: "layers.\(ffnIndex).ffn.ffn.w2.weight",
                       inDim: hidden, outDim: dim, input: densePre, output: output)
    }

    private func encodeClampedRelu2(
        _ encoder: MTLComputeCommandEncoder, values: MTLBuffer, count: Int
    ) throws {
        var elementCount = UInt32(count)
        var clampScale = config.squaredReluTanhClampScale
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.clampedRelu2))
        encoder.setBuffer(values, offset: 0, index: 0)
        encoder.setBytes(&elementCount, length: 4, index: 1)
        encoder.setBytes(&clampScale, length: 4, index: 2)
        dispatch(encoder, threads: count)
    }

    private func encodeRMSNorm(
        _ encoder: MTLComputeCommandEncoder,
        input: MTLBuffer, output: MTLBuffer,
        weight name: String, dim: Int, eps: Float
    ) throws {
        let weight = try weights.tensor(name)
        var weightOffset = weight.offset
        var dimension = UInt32(dim)
        var epsilon = eps
        let lanes = 256
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.rmsNorm))
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(weight.buffer, offset: 0, index: 1)
        encoder.setBytes(&weightOffset, length: 8, index: 2)
        encoder.setBuffer(output, offset: 0, index: 3)
        encoder.setBytes(&dimension, length: 4, index: 4)
        encoder.setBytes(&epsilon, length: 4, index: 5)
        encoder.setThreadgroupMemoryLength(Self.reductionStagingBytes(lanes: lanes), index: 0)
        dispatch(encoder, groups: 1, perGroup: lanes)
    }

    private func encodeVectorAdd(
        _ encoder: MTLComputeCommandEncoder,
        destination: MTLBuffer, source: MTLBuffer, count: Int
    ) throws {
        var elementCount = UInt32(count)
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.vectorAdd))
        encoder.setBuffer(destination, offset: 0, index: 0)
        encoder.setBuffer(source, offset: 0, index: 1)
        encoder.setBytes(&elementCount, length: 4, index: 2)
        dispatch(encoder, threads: count)
    }

    private func encodeClear(
        _ encoder: MTLComputeCommandEncoder, buffer: MTLBuffer, count: Int
    ) throws {
        var elementCount = UInt32(count)
        encoder.setComputePipelineState(try pipeline(NemoChonkKernels.clear))
        encoder.setBuffer(buffer, offset: 0, index: 0)
        encoder.setBytes(&elementCount, length: 4, index: 1)
        dispatch(encoder, threads: count)
    }

    // MARK: - The head

    /// The unembedding: `logits = output.weight * hidden`, BF16 rows through
    /// the same GEMV kernel the projections use.
    private func encodeHead(_ encoder: MTLComputeCommandEncoder) throws {
        try encodeGemv(
            encoder, weight: "output.weight",
            inDim: config.dim, outDim: config.vocabSize,
            input: hidden, output: logits
        )
    }
}
