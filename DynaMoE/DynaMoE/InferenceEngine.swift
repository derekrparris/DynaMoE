//
//  InferenceEngine.swift
//  DynaMoE
//
//  Created by Derek Parris on 8/25/26.
//

import Foundation
import Metal
import Accelerate

/// Raised when a single tensor's page-aligned span cannot fit in one Metal buffer,
/// so no amount of shard segmentation can address it. Surfaced to the model loader as a
/// hard failure rather than a summary whose tensors silently map to nothing.
public enum MetalSegmentationError: Error, LocalizedError {
    case tensorExceedsBufferLimit(name: String, alignedSpanBytes: UInt64, maxBufferLength: UInt64)
    case tensorOutsideSegments(name: String, offsetStart: UInt64, offsetEnd: UInt64)
    case unknownShardIndex(name: String, shardIndex: UInt32)

    public var errorDescription: String? {
        switch self {
        case let .tensorExceedsBufferLimit(name, alignedSpanBytes, maxBufferLength):
            let spanGB = Double(alignedSpanBytes) / 1_073_741_824.0
            let capGB = Double(maxBufferLength) / 1_073_741_824.0
            return "Tensor \(name) needs a \(String(format: "%.2f", spanGB)) GB page-aligned buffer, above the \(String(format: "%.2f", capGB)) GB Metal buffer limit; it cannot be split across buffers."
        case let .tensorOutsideSegments(name, offsetStart, offsetEnd):
            return "Tensor \(name) spans bytes \(offsetStart)..<\(offsetEnd), which no segmented buffer of its shard covers; the manifest is malformed or corrupt."
        case let .unknownShardIndex(name, shardIndex):
            return "Tensor \(name) references shard \(shardIndex), which is not present in the model summary; the manifest is corrupt."
        }
    }
}

public enum MemoryExecutionMode: String, CaseIterable, Identifiable, Codable {
    case autoDetect = "Auto (Smart)"
    case residentRAM = "Full RAM"
    case dynamicStreaming = "SSD Streaming"

    public var id: String { rawValue }

    public var description: String {
        switch self {
        case .autoDetect:
            return "Automatically pins all weights in RAM if memory allows, or enables active-expert SSD streaming on constrained devices."
        case .residentRAM:
            return "Pre-faults and locks all SafeTensors weights into Unified RAM. Bypasses disk I/O for maximum generation tokens/second."
        case .dynamicStreaming:
            return "Retains dense backbone in RAM while streaming active MoE experts on-demand from NVMe storage using LRU working set management."
        }
    }

    public var icon: String {
        switch self {
        case .autoDetect: return "wand.and.stars"
        case .residentRAM: return "bolt.fill"
        case .dynamicStreaming: return "externaldrive.fill"
        }
    }

    /// Resolves actual operational mode against physical unified RAM
    public func resolveEffectiveMode(modelFootprintGB: Double) -> MemoryExecutionMode {
        if self != .autoDetect { return self }
        let physicalRamBytes = ProcessInfo.processInfo.physicalMemory
        let physicalRamGB = Double(physicalRamBytes) / (1024.0 * 1024.0 * 1024.0)

        // If physical RAM has >= 25% headroom over model footprint, use Full RAM
        if physicalRamGB >= (modelFootprintGB * 1.25) {
            return .residentRAM
        } else {
            return .dynamicStreaming
        }
    }
}

public struct EngineCachedLayer {
    public let layerIndex: UInt32
    public let attentionType: LayerAttentionType
    public let mlpType: LayerMlpType
    public let fullAttnIndex: Int
    public let linAttnIndex: Int

    // Normalizations
    public let norm1Tensor: TensorMetadata?
    public let norm2Tensor: TensorMetadata?

    // Dense MLP (for standard Dense Transformer models)
    public let denseGateWeight: TensorMetadata?
    public let denseGateScale: TensorMetadata?
    public let denseGateBias: TensorMetadata?
    public let denseUpWeight: TensorMetadata?
    public let denseUpScale: TensorMetadata?
    public let denseUpBias: TensorMetadata?
    public let denseDownWeight: TensorMetadata?
    public let denseDownScale: TensorMetadata?
    public let denseDownBias: TensorMetadata?

    // MoE Routers & Shared Gate (for MoE architectures)
    public let routerTensor: TensorMetadata?
    public let routerScale: TensorMetadata?
    public let routerBias: TensorMetadata?
    public let sharedGateTensor: TensorMetadata?
    public let sharedGateTensorScale: TensorMetadata?
    public let sharedGateTensorBias: TensorMetadata?

    // Full Attention Tensors (GQA)
    public let qProjTensor: TensorMetadata?
    public let qScaleTensor: TensorMetadata?
    public let qBiasTensor: TensorMetadata?
    public let kProjTensor: TensorMetadata?
    public let kScaleTensor: TensorMetadata?
    public let kBiasTensor: TensorMetadata?
    public let vProjTensor: TensorMetadata?
    public let vScaleTensor: TensorMetadata?
    public let vBiasTensor: TensorMetadata?
    // Spark 2.5-style fused QKV projection (q_k_v_proj) and headwise output gate (g_proj)
    public let fusedQKVTensor: TensorMetadata?
    public let attnGateProjTensor: TensorMetadata?
    // Sliding attention flag (Spark 2.5 hybrid sliding/full attention)
    public let isSlidingAttention: Bool
    public let qNormTensor: TensorMetadata?
    public let kNormTensor: TensorMetadata?
    public let oProjTensor: TensorMetadata?
    public let oScaleTensor: TensorMetadata?
    public let oBiasTensor: TensorMetadata?

    // Linear Attention Tensors (GatedDeltaNet SSM)
    public let inProjQKV: TensorMetadata?
    public let inProjQKVScale: TensorMetadata?
    public let inProjQKVBias: TensorMetadata?
    public let conv1dTensor: TensorMetadata?
    public let inProjZ: TensorMetadata?
    public let inProjZScale: TensorMetadata?
    public let inProjZBias: TensorMetadata?
    public let inProjA: TensorMetadata?
    public let inProjAScale: TensorMetadata?
    public let inProjABias: TensorMetadata?
    public let inProjB: TensorMetadata?
    public let inProjBScale: TensorMetadata?
    public let inProjBBias: TensorMetadata?
    public let aLogTensor: TensorMetadata?
    public let dtBiasTensor: TensorMetadata?
    public let linearNormTensor: TensorMetadata?
    public let linearOutProjTensor: TensorMetadata?
    public let linearOutProjScale: TensorMetadata?
    public let linearOutProjBias: TensorMetadata?

    // Shared Expert MLP
    public let sharedGateWeight: TensorMetadata?
    public let sharedUpWeight: TensorMetadata?
    public let sharedDownWeight: TensorMetadata?
    public let sharedGateScale: TensorMetadata?
    public let sharedUpScale: TensorMetadata?
    public let sharedDownScale: TensorMetadata?
    public let sharedGateBias: TensorMetadata?
    public let sharedUpBias: TensorMetadata?
    public let sharedDownBias: TensorMetadata?

    // Routed MoE Experts
    public let expertGateWeights: [Int: TensorMetadata]
    public let expertUpWeights: [Int: TensorMetadata]
    public let expertDownWeights: [Int: TensorMetadata]
    public let expertGateScales: [Int: TensorMetadata]
    public let expertUpScales: [Int: TensorMetadata]
    public let expertDownScales: [Int: TensorMetadata]
    public let expertGateBiases: [Int: TensorMetadata]
    public let expertUpBiases: [Int: TensorMetadata]
    public let expertDownBiases: [Int: TensorMetadata]
    public let intermediateDim: UInt32

    // Gated Residuals & QSA Indexer (Qwen 3.8 Flash Next)
    public let grReadWeight: TensorMetadata?
    public let grWriteScale: TensorMetadata?
    public let qsaMqaIndexerWeight: TensorMetadata?

    // Hyper-Connections (Qwen 3.8 Flash Next)
    public let attnHcNorm: TensorMetadata?
    public let attnHcDownWeight: TensorMetadata?
    public let attnHcUpWeight: TensorMetadata?
    public let attnHcInjectWeight: TensorMetadata?
    public let mlpHcNorm: TensorMetadata?
    public let mlpHcDownWeight: TensorMetadata?
    public let mlpHcUpWeight: TensorMetadata?
    public let mlpHcInjectWeight: TensorMetadata?

    // KDA Disaggregated Projections & Short Convolutions (Ling-3.0-tiny)
    public let kdaQProj: TensorMetadata?
    public let kdaKProj: TensorMetadata?
    public let kdaVProj: TensorMetadata?
    public let kdaQConv1d: TensorMetadata?
    public let kdaKConv1d: TensorMetadata?
    public let kdaVConv1d: TensorMetadata?

    // Multi-Head Latent Attention (MLA) Tensors (Ling-3.0-tiny)
    public let mlaQAProj: TensorMetadata?
    public let mlaQALayernorm: TensorMetadata?
    public let mlaQBProj: TensorMetadata?
    public let mlaKVAProjWithMqa: TensorMetadata?
    public let mlaKVALayernorm: TensorMetadata?
    public let mlaKVBProj: TensorMetadata?
    public let mlaGateProj: TensorMetadata?

    // MoE Router Expert Bias (Ling-3.0-tiny)
    public let routerExpertBias: TensorMetadata?

    // Gemma 4 hybrid-attention MoE: router norm/scale, dual FFN norms, per-layer
    // scalar, and fused gate+up routed-expert weights.
    public let routerScaleVec: TensorMetadata?
    public let routerPerExpertScale: TensorMetadata?
    public let preFfnNormTensor: TensorMetadata?
    public let preFfnNorm2Tensor: TensorMetadata?
    public let postFfnNormTensor: TensorMetadata?
    public let postFfnNorm1Tensor: TensorMetadata?
    public let postFfnNorm2Tensor: TensorMetadata?
    public let layerScalarTensor: TensorMetadata?
    public let expertFusedGateUpWeights: [Int: TensorMetadata]
}

public final class InferenceEngine {
    public static let shared = InferenceEngine()

    public private(set) var defaultLibrary: MTLLibrary?
    public private(set) var device: MTLDevice?

    // Compute Pipelines
    public var embedPipeline: MTLComputePipelineState?
    public var embedQ4Pipeline: MTLComputePipelineState?
    public var embedQ8Pipeline: MTLComputePipelineState?
    public var embedMXFP8Pipeline: MTLComputePipelineState?
    public var rmsnormPipeline: MTLComputePipelineState?
    public var rmsnormF16Pipeline: MTLComputePipelineState?
    public var rmsnormOffsetPipeline: MTLComputePipelineState?
    public var rmsnormOffsetF16Pipeline: MTLComputePipelineState?
    public var headRmsnormPipeline: MTLComputePipelineState?
    public var headRmsnormF16Pipeline: MTLComputePipelineState?
    public var headRmsnormOffsetPipeline: MTLComputePipelineState?
    public var headRmsnormOffsetF16Pipeline: MTLComputePipelineState?
    public var addPipeline: MTLComputePipelineState?
    public var clearPipeline: MTLComputePipelineState?
    public var ropePipeline: MTLComputePipelineState?
    public var storeKvCachePipeline: MTLComputePipelineState?
    public var storeKvCacheF16Pipeline: MTLComputePipelineState?
    public var storeKvCacheFP8Pipeline: MTLComputePipelineState?
    public var gqaDecodePipeline: MTLComputePipelineState?
    public var gqaDecodeF16Pipeline: MTLComputePipelineState?
    public var gqaDecodeFP8Pipeline: MTLComputePipelineState?
    public var gqaStandardPipeline: MTLComputePipelineState?
    public var gqaStandardF16Pipeline: MTLComputePipelineState?
    public var gqaStandardFP8Pipeline: MTLComputePipelineState?
    public var gqaHeadGatePipeline: MTLComputePipelineState?
    public var gqaHeadGateF16Pipeline: MTLComputePipelineState?
    public var gqaHeadGateFP8Pipeline: MTLComputePipelineState?
    public var bf16GeluGateUpPipeline: MTLComputePipelineState?
    public var bf16GeluGateUpSimdPipeline: MTLComputePipelineState?
    public var bf16GeluGateUpBatchedPipeline: MTLComputePipelineState?
    public var causalConv1dPipeline: MTLComputePipelineState?
    public var l2NormQkPipeline: MTLComputePipelineState?
    public var linearAttnStepPipeline: MTLComputePipelineState?
    public var linearAttnStepSigmoidPipeline: MTLComputePipelineState?
    public var routerPipeline: MTLComputePipelineState?
    public var routerQ4Pipeline: MTLComputePipelineState?
    public var routerQ8Pipeline: MTLComputePipelineState?
    public var sharedGatePipeline: MTLComputePipelineState?
    public var q4GemvPipeline: MTLComputePipelineState?
    public var q8GemvPipeline: MTLComputePipelineState?
    public var fp8GemvPipeline: MTLComputePipelineState?
    public var fp8GemvSimdPipeline: MTLComputePipelineState?
    public var bf16GemvSimdPipeline: MTLComputePipelineState?
    public var gemvBF16Pipeline: MTLComputePipelineState?
    public var mxfp8GemvPipeline: MTLComputePipelineState?
    public var mxfp8GemvSimdPipeline: MTLComputePipelineState?
    public var q4GateUpPipeline: MTLComputePipelineState?
    public var q4DownPipeline: MTLComputePipelineState?
    public var q8GateUpPipeline: MTLComputePipelineState?
    public var q8DownPipeline: MTLComputePipelineState?
    public var q4GateQ8UpPipeline: MTLComputePipelineState?
    public var q8GateQ4UpPipeline: MTLComputePipelineState?
    public var fp8GateUpPipeline: MTLComputePipelineState?
    public var fp8DownPipeline: MTLComputePipelineState?
    public var fp8GateUpSimdPipeline: MTLComputePipelineState?
    public var fp8DownSimdPipeline: MTLComputePipelineState?
    public var fp8BlockGateUpPipeline: MTLComputePipelineState?
    public var fp8BlockDownPipeline: MTLComputePipelineState?
    public var fp8BlockGateUpSimdPipeline: MTLComputePipelineState?
    public var fp8BlockDownSimdPipeline: MTLComputePipelineState?
    public var fp8BlockGemvPipeline: MTLComputePipelineState?
    public var fp8BlockGemvSimdPipeline: MTLComputePipelineState?
    public var mxfp8GateUpPipeline: MTLComputePipelineState?
    public var mxfp8DownPipeline: MTLComputePipelineState?
    public var mxfp8GateUpSimdPipeline: MTLComputePipelineState?
    public var mxfp8DownSimdPipeline: MTLComputePipelineState?
    public var bf16GateUpPipeline: MTLComputePipelineState?
    public var bf16DownPipeline: MTLComputePipelineState?
    public var bf16GateUpSimdPipeline: MTLComputePipelineState?
    public var bf16DownSimdPipeline: MTLComputePipelineState?
    public var fp8GateUpBatchedPipeline: MTLComputePipelineState?
    public var fp8DownBatchedPipeline: MTLComputePipelineState?
    public var fp8BlockGateUpBatchedPipeline: MTLComputePipelineState?
    public var fp8BlockDownBatchedPipeline: MTLComputePipelineState?
    public var bf16GateUpBatchedPipeline: MTLComputePipelineState?
    public var bf16DownBatchedPipeline: MTLComputePipelineState?

    // Qwen 3.8 Flash Next Specialized Pipelines
    public var router512Pipeline: MTLComputePipelineState?
    public var router512Q4Pipeline: MTLComputePipelineState?
    public var gdnLinearAttnStepPipeline: MTLComputePipelineState?
    public var gdnLinearAttnStepSigmoidPipeline: MTLComputePipelineState?
    public var gdnLinearAttnSeqPipeline: MTLComputePipelineState?
    public var gdnLinearAttnSeqSigmoidPipeline: MTLComputePipelineState?
    public var qsaMqaIndexerPipeline: MTLComputePipelineState?
    public var gatedResidualBlendPipeline: MTLComputePipelineState?
    public var fuseNgramPlePipeline: MTLComputePipelineState?
    public var fusedInit4StreamsPipeline: MTLComputePipelineState?
    public var extractStream0Pipeline: MTLComputePipelineState?
    public var hcNormPipeline: MTLComputePipelineState?
    public var hcDownProjPipeline: MTLComputePipelineState?
    public var hcUpBlendPipeline: MTLComputePipelineState?
    public var hcInjectScalePipeline: MTLComputePipelineState?
    public var hcInjectPipeline: MTLComputePipelineState?

    // JetSpec Speculative Decoding Pipelines
    public var jetDraftHeadPredictPipeline: MTLComputePipelineState?
    public var gqaAttentionTreeVerifyStandardPipeline: MTLComputePipelineState?
    public var gqaAttentionTreeVerifyStandardF16Pipeline: MTLComputePipelineState?
    public var gqaAttentionTreeVerifyFusedPipeline: MTLComputePipelineState?
    public var gqaAttentionTreeVerifyFusedF16Pipeline: MTLComputePipelineState?
    public var gdnLinearAttnTreeStepPipeline: MTLComputePipelineState?
    public var gdnLinearAttnTreeStepSigmoidPipeline: MTLComputePipelineState?
    public var gatherGdnTreeParentStatesPipeline: MTLComputePipelineState?
    public var commitGdnTreeWinningStatePipeline: MTLComputePipelineState?
    public var applyRopeTreePipeline: MTLComputePipelineState?
    public var applyRopeTreeProportionalPipeline: MTLComputePipelineState?
    public var compactKvCacheSlotsF32Pipeline: MTLComputePipelineState?
    public var compactKvCacheSlotsF16Pipeline: MTLComputePipelineState?

    private init() {}

    public func initializePipelines(device: MTLDevice) throws {
        self.device = device
        guard let defaultLib = device.makeDefaultLibrary() ?? (try? device.makeDefaultLibrary(bundle: Bundle(for: InferenceEngine.self))) else {
            throw NSError(domain: "InferenceEngine", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to load default Metal library."])
        }
        self.defaultLibrary = defaultLib

        // Base Kernels
        if let embedFunc = defaultLib.makeFunction(name: "lookup_embeddings_bf16") {
            embedPipeline = try device.makeComputePipelineState(function: embedFunc)
        }
        if let embedQ4Func = defaultLib.makeFunction(name: "lookup_embeddings_q4") {
            embedQ4Pipeline = try device.makeComputePipelineState(function: embedQ4Func)
        }
        if let embedQ8Func = defaultLib.makeFunction(name: "lookup_embeddings_q8") {
            embedQ8Pipeline = try device.makeComputePipelineState(function: embedQ8Func)
        }
        if let embedMXFP8Func = defaultLib.makeFunction(name: "lookup_embeddings_mxfp8") {
            embedMXFP8Pipeline = try device.makeComputePipelineState(function: embedMXFP8Func)
        }
        if let rmsFunc = defaultLib.makeFunction(name: "rmsnorm_bf16") {
            rmsnormPipeline = try device.makeComputePipelineState(function: rmsFunc)
        }
        if let rmsF16Func = defaultLib.makeFunction(name: "rmsnorm_f16") {
            rmsnormF16Pipeline = try device.makeComputePipelineState(function: rmsF16Func)
        }
        if let rmsOffsetFunc = defaultLib.makeFunction(name: "rmsnorm_offset_bf16") {
            rmsnormOffsetPipeline = try device.makeComputePipelineState(function: rmsOffsetFunc)
        }
        if let rmsOffsetF16Func = defaultLib.makeFunction(name: "rmsnorm_offset_f16") {
            rmsnormOffsetF16Pipeline = try device.makeComputePipelineState(function: rmsOffsetF16Func)
        }
        if let hrmsFunc = defaultLib.makeFunction(name: "per_head_rmsnorm_bf16") {
            headRmsnormPipeline = try device.makeComputePipelineState(function: hrmsFunc)
        }
        if let hrmsF16Func = defaultLib.makeFunction(name: "per_head_rmsnorm_f16") {
            headRmsnormF16Pipeline = try device.makeComputePipelineState(function: hrmsF16Func)
        }
        if let hrmsOffsetFunc = defaultLib.makeFunction(name: "per_head_rmsnorm_offset_bf16") {
            headRmsnormOffsetPipeline = try device.makeComputePipelineState(function: hrmsOffsetFunc)
        }
        if let hrmsOffsetF16Func = defaultLib.makeFunction(name: "per_head_rmsnorm_offset_f16") {
            headRmsnormOffsetF16Pipeline = try device.makeComputePipelineState(function: hrmsOffsetF16Func)
        }
        if let addFunc = defaultLib.makeFunction(name: "vector_add_f32") {
            addPipeline = try device.makeComputePipelineState(function: addFunc)
        }
        if let clearFunc = defaultLib.makeFunction(name: "clear_vector_f32") ?? defaultLib.makeFunction(name: "clear_buffer_f32") {
            clearPipeline = try device.makeComputePipelineState(function: clearFunc)
        }
        if let ropeFunc = defaultLib.makeFunction(name: "apply_rope_qwen") {
            ropePipeline = try device.makeComputePipelineState(function: ropeFunc)
        }
        if let storeKvFunc = defaultLib.makeFunction(name: "store_kv_cache") {
            storeKvCachePipeline = try device.makeComputePipelineState(function: storeKvFunc)
        }
        if let storeKvF16Func = defaultLib.makeFunction(name: "store_kv_cache_f16") {
            storeKvCacheF16Pipeline = try device.makeComputePipelineState(function: storeKvF16Func)
        }
        if let storeKvFP8Func = defaultLib.makeFunction(name: "store_kv_cache_fp8") {
            storeKvCacheFP8Pipeline = try device.makeComputePipelineState(function: storeKvFP8Func)
        }
        if let gqaFunc = defaultLib.makeFunction(name: "gqa_attention_decode_fused") {
            gqaDecodePipeline = try device.makeComputePipelineState(function: gqaFunc)
        }
        if let gqaF16Func = defaultLib.makeFunction(name: "gqa_attention_decode_fused_f16") {
            gqaDecodeF16Pipeline = try device.makeComputePipelineState(function: gqaF16Func)
        }
        if let gqaFP8Func = defaultLib.makeFunction(name: "gqa_attention_decode_fused_fp8") {
            gqaDecodeFP8Pipeline = try device.makeComputePipelineState(function: gqaFP8Func)
        }
        if let gqaStdFunc = defaultLib.makeFunction(name: "gqa_attention_decode_standard") {
            gqaStandardPipeline = try device.makeComputePipelineState(function: gqaStdFunc)
        }
        if let gqaStdF16Func = defaultLib.makeFunction(name: "gqa_attention_decode_standard_f16") {
            gqaStandardF16Pipeline = try device.makeComputePipelineState(function: gqaStdF16Func)
        }
        if let gqaStdFP8Func = defaultLib.makeFunction(name: "gqa_attention_decode_standard_fp8") {
            gqaStandardFP8Pipeline = try device.makeComputePipelineState(function: gqaStdFP8Func)
        }
        if let gqaHeadGateFunc = defaultLib.makeFunction(name: "gqa_attention_decode_headgate") {
            gqaHeadGatePipeline = try device.makeComputePipelineState(function: gqaHeadGateFunc)
        }
        if let gqaHeadGateF16Func = defaultLib.makeFunction(name: "gqa_attention_decode_headgate_f16") {
            gqaHeadGateF16Pipeline = try device.makeComputePipelineState(function: gqaHeadGateF16Func)
        }
        if let gqaHeadGateFP8Func = defaultLib.makeFunction(name: "gqa_attention_decode_headgate_fp8") {
            gqaHeadGateFP8Pipeline = try device.makeComputePipelineState(function: gqaHeadGateFP8Func)
        }
        if let geluGateUpFunc = defaultLib.makeFunction(name: "bf16_gelu_gate_up") {
            bf16GeluGateUpPipeline = try device.makeComputePipelineState(function: geluGateUpFunc)
        }
        if let geluGateUpSimdFunc = defaultLib.makeFunction(name: "bf16_gelu_gate_up_simd") {
            bf16GeluGateUpSimdPipeline = try device.makeComputePipelineState(function: geluGateUpSimdFunc)
        }
        if let geluGateUpBatchedFunc = defaultLib.makeFunction(name: "bf16_gelu_gate_up_batched") {
            bf16GeluGateUpBatchedPipeline = try device.makeComputePipelineState(function: geluGateUpBatchedFunc)
        }
        if let convFunc = defaultLib.makeFunction(name: "causal_conv1d_silu") {
            causalConv1dPipeline = try device.makeComputePipelineState(function: convFunc)
        }
        if let l2Func = defaultLib.makeFunction(name: "l2_norm_qk") {
            l2NormQkPipeline = try device.makeComputePipelineState(function: l2Func)
        }
        if let linStepFunc = defaultLib.makeFunction(name: "linear_attention_recurrent_step") {
            linearAttnStepPipeline = try device.makeComputePipelineState(function: linStepFunc)
        }
        if let linStepSigFunc = defaultLib.makeFunction(name: "linear_attention_recurrent_step_sigmoid") {
            linearAttnStepSigmoidPipeline = try device.makeComputePipelineState(function: linStepSigFunc)
        }
        if let rFunc = defaultLib.makeFunction(name: "moe_router_topk_bf16") ?? defaultLib.makeFunction(name: "moe_router_topk") {
            routerPipeline = try device.makeComputePipelineState(function: rFunc)
        }
        if let rQ4Func = defaultLib.makeFunction(name: "moe_router_topk_q4") {
            routerQ4Pipeline = try device.makeComputePipelineState(function: rQ4Func)
        }
        if let rQ8Func = defaultLib.makeFunction(name: "moe_router_topk_q8") {
            routerQ8Pipeline = try device.makeComputePipelineState(function: rQ8Func)
        }
        if let sgFunc = defaultLib.makeFunction(name: "moe_shared_gate_bf16") {
            sharedGatePipeline = try device.makeComputePipelineState(function: sgFunc)
        }
        if let q4GemvFunc = defaultLib.makeFunction(name: "q4_gemv") {
            q4GemvPipeline = try device.makeComputePipelineState(function: q4GemvFunc)
        }
        if let q8GemvFunc = defaultLib.makeFunction(name: "q8_gemv") {
            q8GemvPipeline = try device.makeComputePipelineState(function: q8GemvFunc)
        }
        if let mxfp8GemvFunc = defaultLib.makeFunction(name: "mxfp8_gemv") {
            mxfp8GemvPipeline = try device.makeComputePipelineState(function: mxfp8GemvFunc)
        }
        if let mxfp8GemvSimdFunc = defaultLib.makeFunction(name: "mxfp8_gemv_simd") {
            mxfp8GemvSimdPipeline = try device.makeComputePipelineState(function: mxfp8GemvSimdFunc)
        }
        if let fp8SimdFunc = defaultLib.makeFunction(name: "fp8_gemv_simd") {
            fp8GemvSimdPipeline = try device.makeComputePipelineState(function: fp8SimdFunc)
        }
        if let fp8GemvFunc = defaultLib.makeFunction(name: "fp8_gemv") ?? defaultLib.makeFunction(name: "mxfp8_gemv") {
            fp8GemvPipeline = try device.makeComputePipelineState(function: fp8GemvFunc)
        }
        if let bf16SimdFunc = defaultLib.makeFunction(name: "bf16_gemv_simd") {
            bf16GemvSimdPipeline = try device.makeComputePipelineState(function: bf16SimdFunc)
        }
        if let bGemvFunc = defaultLib.makeFunction(name: "gemv_bf16") {
            gemvBF16Pipeline = try device.makeComputePipelineState(function: bGemvFunc)
        }
        if let q4GateUpFunc = defaultLib.makeFunction(name: "q4_swiglu_gate_up") {
            q4GateUpPipeline = try device.makeComputePipelineState(function: q4GateUpFunc)
        }
        if let q4DownFunc = defaultLib.makeFunction(name: "q4_down_proj_accumulate") {
            q4DownPipeline = try device.makeComputePipelineState(function: q4DownFunc)
        }
        if let q8GateUpFunc = defaultLib.makeFunction(name: "q8_swiglu_gate_up") {
            q8GateUpPipeline = try device.makeComputePipelineState(function: q8GateUpFunc)
        }
        if let q8DownFunc = defaultLib.makeFunction(name: "q8_down_proj_accumulate") {
            q8DownPipeline = try device.makeComputePipelineState(function: q8DownFunc)
        }
        if let q4q8Func = defaultLib.makeFunction(name: "q4_gate_q8_up_swiglu") {
            q4GateQ8UpPipeline = try device.makeComputePipelineState(function: q4q8Func)
        }
        if let q8q4Func = defaultLib.makeFunction(name: "q8_gate_q4_up_swiglu") {
            q8GateQ4UpPipeline = try device.makeComputePipelineState(function: q8q4Func)
        }
        if let fp8GateUpFunc = defaultLib.makeFunction(name: "fp8_swiglu_gate_up") {
            fp8GateUpPipeline = try device.makeComputePipelineState(function: fp8GateUpFunc)
        }
        if let fp8DownFunc = defaultLib.makeFunction(name: "fp8_down_proj_accumulate") {
            fp8DownPipeline = try device.makeComputePipelineState(function: fp8DownFunc)
        }
        if let fp8GateSimdFunc = defaultLib.makeFunction(name: "fp8_swiglu_gate_up_simd") {
            fp8GateUpSimdPipeline = try device.makeComputePipelineState(function: fp8GateSimdFunc)
        }
        if let fp8DownSimdFunc = defaultLib.makeFunction(name: "fp8_down_proj_accumulate_simd") {
            fp8DownSimdPipeline = try device.makeComputePipelineState(function: fp8DownSimdFunc)
        }
        if let fp8BlockGateSimdFunc = defaultLib.makeFunction(name: "fp8_block_swiglu_gate_up_simd") {
            fp8BlockGateUpSimdPipeline = try device.makeComputePipelineState(function: fp8BlockGateSimdFunc)
        }
        if let fp8BlockDownSimdFunc = defaultLib.makeFunction(name: "fp8_block_down_proj_accumulate_simd") {
            fp8BlockDownSimdPipeline = try device.makeComputePipelineState(function: fp8BlockDownSimdFunc)
        }
        if let fp8BlockGemvFunc = defaultLib.makeFunction(name: "fp8_block_gemv") {
            fp8BlockGemvPipeline = try device.makeComputePipelineState(function: fp8BlockGemvFunc)
        }
        if let fp8BlockGemvSimdFunc = defaultLib.makeFunction(name: "fp8_block_gemv_simd") {
            fp8BlockGemvSimdPipeline = try device.makeComputePipelineState(function: fp8BlockGemvSimdFunc)
        }
        if let mxfp8GateUpFunc = defaultLib.makeFunction(name: "mxfp8_swiglu_gate_up") {
            mxfp8GateUpPipeline = try device.makeComputePipelineState(function: mxfp8GateUpFunc)
        }
        if let mxfp8DownFunc = defaultLib.makeFunction(name: "mxfp8_down_proj_accumulate") {
            mxfp8DownPipeline = try device.makeComputePipelineState(function: mxfp8DownFunc)
        }
        if let mxfp8GateSimdFunc = defaultLib.makeFunction(name: "mxfp8_swiglu_gate_up_simd") {
            mxfp8GateUpSimdPipeline = try device.makeComputePipelineState(function: mxfp8GateSimdFunc)
        }
        if let mxfp8DownSimdFunc = defaultLib.makeFunction(name: "mxfp8_down_proj_accumulate_simd") {
            mxfp8DownSimdPipeline = try device.makeComputePipelineState(function: mxfp8DownSimdFunc)
        }
        if let bf16GateUpFunc = defaultLib.makeFunction(name: "bf16_swiglu_gate_up") {
            bf16GateUpPipeline = try device.makeComputePipelineState(function: bf16GateUpFunc)
        }
        if let bf16DownFunc = defaultLib.makeFunction(name: "bf16_down_proj_accumulate") {
            bf16DownPipeline = try device.makeComputePipelineState(function: bf16DownFunc)
        }
        if let bf16GateUpSimdFunc = defaultLib.makeFunction(name: "bf16_swiglu_gate_up_simd") {
            bf16GateUpSimdPipeline = try device.makeComputePipelineState(function: bf16GateUpSimdFunc)
        }
        if let bf16DownSimdFunc = defaultLib.makeFunction(name: "bf16_down_proj_accumulate_simd") {
            bf16DownSimdPipeline = try device.makeComputePipelineState(function: bf16DownSimdFunc)
        }
        if let fp8GateBatchedFunc = defaultLib.makeFunction(name: "fp8_swiglu_gate_up_batched") {
            fp8GateUpBatchedPipeline = try device.makeComputePipelineState(function: fp8GateBatchedFunc)
        }
        if let fp8DownBatchedFunc = defaultLib.makeFunction(name: "fp8_down_proj_accumulate_batched") {
            fp8DownBatchedPipeline = try device.makeComputePipelineState(function: fp8DownBatchedFunc)
        }
        if let fp8BlockGateBatchedFunc = defaultLib.makeFunction(name: "fp8_block_swiglu_gate_up_batched") {
            fp8BlockGateUpBatchedPipeline = try device.makeComputePipelineState(function: fp8BlockGateBatchedFunc)
        }
        if let fp8BlockDownBatchedFunc = defaultLib.makeFunction(name: "fp8_block_down_proj_accumulate_batched") {
            fp8BlockDownBatchedPipeline = try device.makeComputePipelineState(function: fp8BlockDownBatchedFunc)
        }
        if let bf16GateBatchedFunc = defaultLib.makeFunction(name: "bf16_swiglu_gate_up_batched") {
            bf16GateUpBatchedPipeline = try device.makeComputePipelineState(function: bf16GateBatchedFunc)
        }
        if let bf16DownBatchedFunc = defaultLib.makeFunction(name: "bf16_down_proj_accumulate_batched") {
            bf16DownBatchedPipeline = try device.makeComputePipelineState(function: bf16DownBatchedFunc)
        }

        // Qwen 3.8 Flash Next Pipelines
        if let r512Func = defaultLib.makeFunction(name: "moe_router_topk_512_bf16") {
            router512Pipeline = try device.makeComputePipelineState(function: r512Func)
        }
        if let r512Q4Func = defaultLib.makeFunction(name: "moe_router_topk_512_q4") {
            router512Q4Pipeline = try device.makeComputePipelineState(function: r512Q4Func)
        }
        if let gdnStepFunc = defaultLib.makeFunction(name: "gdn_linear_attention_recurrent_step") {
            gdnLinearAttnStepPipeline = try device.makeComputePipelineState(function: gdnStepFunc)
        }
        if let gdnStepSigFunc = defaultLib.makeFunction(name: "gdn_linear_attention_recurrent_step_sigmoid") {
            gdnLinearAttnStepSigmoidPipeline = try device.makeComputePipelineState(function: gdnStepSigFunc)
        }
        if let gdnSeqFunc = defaultLib.makeFunction(name: "linear_attention_recurrent_sequence") {
            gdnLinearAttnSeqPipeline = try device.makeComputePipelineState(function: gdnSeqFunc)
        }
        if let gdnSeqSigFunc = defaultLib.makeFunction(name: "linear_attention_recurrent_sequence_sigmoid") {
            gdnLinearAttnSeqSigmoidPipeline = try device.makeComputePipelineState(function: gdnSeqSigFunc)
        }
        if let qsaIdxFunc = defaultLib.makeFunction(name: "qsa_mqa_indexer_score_blocks") {
            qsaMqaIndexerPipeline = try device.makeComputePipelineState(function: qsaIdxFunc)
        }
        if let grBlendFunc = defaultLib.makeFunction(name: "gated_residual_blend_4stream") {
            gatedResidualBlendPipeline = try device.makeComputePipelineState(function: grBlendFunc)
        }
        if let pleFunc = defaultLib.makeFunction(name: "fuse_ngram_ple_embedding") {
            fuseNgramPlePipeline = try device.makeComputePipelineState(function: pleFunc)
        }
        if let init4StreamsFunc = defaultLib.makeFunction(name: "fused_init_4streams") {
            fusedInit4StreamsPipeline = try device.makeComputePipelineState(function: init4StreamsFunc)
        }
        if let extract0Func = defaultLib.makeFunction(name: "extract_stream0") {
            extractStream0Pipeline = try device.makeComputePipelineState(function: extract0Func)
        }
        if let hcNormFunc = defaultLib.makeFunction(name: "hyper_connection_norm_bf16") {
            hcNormPipeline = try device.makeComputePipelineState(function: hcNormFunc)
        }
        if let hcDownFunc = defaultLib.makeFunction(name: "hyper_connection_down_proj_bf16") {
            hcDownProjPipeline = try device.makeComputePipelineState(function: hcDownFunc)
        }
        if let hcUpFunc = defaultLib.makeFunction(name: "hyper_connection_up_proj_blend_bf16") {
            hcUpBlendPipeline = try device.makeComputePipelineState(function: hcUpFunc)
        }
        if let hcInjScaleFunc = defaultLib.makeFunction(name: "hyper_connection_inject_scale_bf16") {
            hcInjectScalePipeline = try device.makeComputePipelineState(function: hcInjScaleFunc)
        }
        if let hcInjFunc = defaultLib.makeFunction(name: "hyper_connection_inject_bf16") {
            hcInjectPipeline = try device.makeComputePipelineState(function: hcInjFunc)
        }

        // JetSpec Speculative Decoding Kernels
        if let jetDraftFunc = defaultLib.makeFunction(name: "jet_draft_head_predict_bf16") {
            jetDraftHeadPredictPipeline = try device.makeComputePipelineState(function: jetDraftFunc)
        }
        if let gqaTreeStdFunc = defaultLib.makeFunction(name: "gqa_attention_tree_verify_standard") {
            gqaAttentionTreeVerifyStandardPipeline = try device.makeComputePipelineState(function: gqaTreeStdFunc)
        }
        if let gqaTreeStdF16Func = defaultLib.makeFunction(name: "gqa_attention_tree_verify_standard_f16") {
            gqaAttentionTreeVerifyStandardF16Pipeline = try device.makeComputePipelineState(function: gqaTreeStdF16Func)
        }
        if let gqaTreeFusedFunc = defaultLib.makeFunction(name: "gqa_attention_tree_verify_fused") {
            gqaAttentionTreeVerifyFusedPipeline = try device.makeComputePipelineState(function: gqaTreeFusedFunc)
        }
        if let gqaTreeFusedF16Func = defaultLib.makeFunction(name: "gqa_attention_tree_verify_fused_f16") {
            gqaAttentionTreeVerifyFusedF16Pipeline = try device.makeComputePipelineState(function: gqaTreeFusedF16Func)
        }
        if let gdnTreeStepFunc = defaultLib.makeFunction(name: "gdn_linear_attention_tree_step") {
            gdnLinearAttnTreeStepPipeline = try device.makeComputePipelineState(function: gdnTreeStepFunc)
        }
        if let gdnTreeStepSigFunc = defaultLib.makeFunction(name: "gdn_linear_attention_tree_step_sigmoid") {
            gdnLinearAttnTreeStepSigmoidPipeline = try device.makeComputePipelineState(function: gdnTreeStepSigFunc)
        }
        if let gatherGdnFunc = defaultLib.makeFunction(name: "gather_gdn_tree_parent_states") {
            gatherGdnTreeParentStatesPipeline = try device.makeComputePipelineState(function: gatherGdnFunc)
        }
        if let commitGdnFunc = defaultLib.makeFunction(name: "commit_gdn_tree_winning_state") {
            commitGdnTreeWinningStatePipeline = try device.makeComputePipelineState(function: commitGdnFunc)
        }
        if let ropeTreeFunc = defaultLib.makeFunction(name: "apply_rope_tree") {
            applyRopeTreePipeline = try device.makeComputePipelineState(function: ropeTreeFunc)
        }
        if let ropeTreePropFunc = defaultLib.makeFunction(name: "apply_rope_tree_proportional") {
            applyRopeTreeProportionalPipeline = try device.makeComputePipelineState(function: ropeTreePropFunc)
        }
        if let compactF32Func = defaultLib.makeFunction(name: "compact_kv_cache_slots_f32") {
            compactKvCacheSlotsF32Pipeline = try device.makeComputePipelineState(function: compactF32Func)
        }
        if let compactF16Func = defaultLib.makeFunction(name: "compact_kv_cache_slots_f16") {
            compactKvCacheSlotsF16Pipeline = try device.makeComputePipelineState(function: compactF16Func)
        }
    }

    /// Builds structured layer representations inspecting tensors for Dense, Standard MoE, or Hybrid SSM-MoE
    public func buildCachedLayers(summary: ModelSummary, config: ModelConfig?, targetLayerCount: Int? = nil) -> [EngineCachedLayer] {
        var tensorsByLayer: [UInt32: [TensorMetadata]] = [:]
        for t in summary.tensors {
            if t.name.contains("mtp") || t.name.contains("visual") { continue }
            if let l = t.layerIndex {
                tensorsByLayer[l, default: []].append(t)
            }
        }

        let totalModelLayers = summary.layerCount > 0 ? Int(summary.layerCount) : (config?.effectiveNumHiddenLayers ?? 48)
        let numLayers = targetLayerCount != nil ? min(targetLayerCount!, totalModelLayers) : totalModelLayers
        let arch = config?.resolveArchitectureType(summary: summary) ?? (summary.maxExpertId > 0 ? .hybridSsmMoe : .denseTransformer)
        let layerAttnTypes = config?.resolveLayerAttentionTypes(totalLayers: numLayers) ?? (arch.isHybridSsm ? (0..<numLayers).map { ($0 % 4 == 3) ? .fullAttention : .linearAttention } : Array(repeating: .fullAttention, count: numLayers))

        var cached: [EngineCachedLayer] = []
        var fullCount = 0
        var linCount = 0

        for l in 0..<numLayers {
            let layerTensors = tensorsByLayer[UInt32(l)] ?? []
            let attnType = (l < layerAttnTypes.count) ? layerAttnTypes[l] : .fullAttention

            let fullIdx = (attnType == .fullAttention) ? fullCount : 0
            let linIdx = (attnType == .linearAttention) ? linCount : 0
            if attnType == .fullAttention { fullCount += 1 } else { linCount += 1 }

            let norm1 = layerTensors.first(where: { $0.name.contains("input_layernorm") || $0.name.contains("norm1") || $0.name.contains("attn_norm") })
            let norm2 = layerTensors.first(where: { $0.name.contains("post_attention_layernorm") || $0.name.contains("norm2") || $0.name.contains("ffn_norm") })

            // Router
            let router = layerTensors.first(where: { ($0.category == "MoE Router" || ($0.name.contains("mlp.gate") && !$0.name.contains("switch_mlp") && !$0.name.contains("proj") && !$0.name.contains("shared"))) && !$0.name.contains("scale") && !$0.name.contains("bias") })
            let routerScale = layerTensors.first(where: { ($0.category == "MoE Router" || ($0.name.contains("mlp.gate") && !$0.name.contains("switch_mlp") && !$0.name.contains("proj") && !$0.name.contains("shared"))) && ($0.name.contains("scale") || $0.name.contains("scales")) })
            let routerBias = layerTensors.first(where: { ($0.category == "MoE Router" || ($0.name.contains("mlp.gate") && !$0.name.contains("switch_mlp") && !$0.name.contains("proj") && !$0.name.contains("shared"))) && ($0.name.contains("bias") || $0.name.contains("biases")) && !$0.name.contains("expert_bias") })
            let routerExpBias = layerTensors.first(where: { $0.name.contains("mlp.gate.expert_bias") || ($0.category == "MoE Router" && $0.name.contains("expert_bias")) })

            // Gemma 4 router: dedicated norm (scale-free, so no tensor), a per-hidden-dim
            // scale vector, and a per-expert scale applied to the selected top-k weights.
            let routerScaleVec = layerTensors.first(where: { $0.name.hasSuffix("router.scale") })
            let routerPerExpertScale = layerTensors.first(where: { $0.name.hasSuffix("router.per_expert_scale") })

            // Gemma 4 dual FFN norms + per-layer output scalar.
            let preFfnNorm = layerTensors.first(where: { $0.name.hasSuffix("pre_feedforward_layernorm.weight") })
            let preFfnNorm2 = layerTensors.first(where: { $0.name.hasSuffix("pre_feedforward_layernorm_2.weight") })
            let postFfnNorm = layerTensors.first(where: { $0.name.hasSuffix("post_feedforward_layernorm.weight") })
            let postFfnNorm1 = layerTensors.first(where: { $0.name.hasSuffix("post_feedforward_layernorm_1.weight") })
            let postFfnNorm2 = layerTensors.first(where: { $0.name.hasSuffix("post_feedforward_layernorm_2.weight") })
            let layerScalar = layerTensors.first(where: { $0.name.hasSuffix("layer_scalar") })

            // Shared Gate
            let sharedGate = layerTensors.first(where: { ($0.category == "Shared Expert Gate" || $0.name.contains("shared_expert_gate")) && !$0.name.contains("scale") && !$0.name.contains("bias") })
            let sharedGateScale = layerTensors.first(where: { ($0.category == "Shared Expert Gate" || $0.name.contains("shared_expert_gate")) && ($0.name.contains("scale") || $0.name.contains("scales")) })
            let sharedGateBias = layerTensors.first(where: { ($0.category == "Shared Expert Gate" || $0.name.contains("shared_expert_gate")) && ($0.name.contains("bias") || $0.name.contains("biases")) })

            // Dense MLP
            let dGate = layerTensors.first(where: { ($0.name.contains("mlp.gate_proj") || $0.name.contains("feed_forward.w1")) && !$0.name.contains("experts") && !$0.name.contains("shared") && !$0.name.contains("scale") && !$0.name.contains("bias") })
            let dGateS = layerTensors.first(where: { ($0.name.contains("mlp.gate_proj") || $0.name.contains("feed_forward.w1")) && !$0.name.contains("experts") && !$0.name.contains("shared") && ($0.name.contains("scale") || $0.name.contains("scales")) })
            let dGateB = layerTensors.first(where: { ($0.name.contains("mlp.gate_proj") || $0.name.contains("feed_forward.w1")) && !$0.name.contains("experts") && !$0.name.contains("shared") && ($0.name.contains("bias") || $0.name.contains("biases")) })

            let dUp = layerTensors.first(where: { ($0.name.contains("mlp.up_proj") || $0.name.contains("feed_forward.w3")) && !$0.name.contains("experts") && !$0.name.contains("shared") && !$0.name.contains("scale") && !$0.name.contains("bias") })
            let dUpS = layerTensors.first(where: { ($0.name.contains("mlp.up_proj") || $0.name.contains("feed_forward.w3")) && !$0.name.contains("experts") && !$0.name.contains("shared") && ($0.name.contains("scale") || $0.name.contains("scales")) })
            let dUpB = layerTensors.first(where: { ($0.name.contains("mlp.up_proj") || $0.name.contains("feed_forward.w3")) && !$0.name.contains("experts") && !$0.name.contains("shared") && ($0.name.contains("bias") || $0.name.contains("biases")) })

            let dDown = layerTensors.first(where: { ($0.name.contains("mlp.down_proj") || $0.name.contains("feed_forward.w2")) && !$0.name.contains("experts") && !$0.name.contains("shared") && !$0.name.contains("scale") && !$0.name.contains("bias") })
            let dDownS = layerTensors.first(where: { ($0.name.contains("mlp.down_proj") || $0.name.contains("feed_forward.w2")) && !$0.name.contains("experts") && !$0.name.contains("shared") && ($0.name.contains("scale") || $0.name.contains("scales")) })
            let dDownB = layerTensors.first(where: { ($0.name.contains("mlp.down_proj") || $0.name.contains("feed_forward.w2")) && !$0.name.contains("experts") && !$0.name.contains("shared") && ($0.name.contains("bias") || $0.name.contains("biases")) })

            // Full Attention Tensors
            let qProj = layerTensors.first(where: { $0.name.contains("self_attn.q_proj") && !$0.name.contains("scale") && !$0.name.contains("bias") })
            let qScale = layerTensors.first(where: { $0.name.contains("self_attn.q_proj") && ($0.name.contains("scale") || $0.name.contains("scales")) })
            let qBias = layerTensors.first(where: { $0.name.contains("self_attn.q_proj") && ($0.name.contains("bias") || $0.name.contains("biases")) })

            let kProj = layerTensors.first(where: { $0.name.contains("self_attn.k_proj") && !$0.name.contains("scale") && !$0.name.contains("bias") })
            let kScale = layerTensors.first(where: { $0.name.contains("self_attn.k_proj") && ($0.name.contains("scale") || $0.name.contains("scales")) })
            let kBias = layerTensors.first(where: { $0.name.contains("self_attn.k_proj") && ($0.name.contains("bias") || $0.name.contains("biases")) })

            let vProj = layerTensors.first(where: { $0.name.contains("self_attn.v_proj") && !$0.name.contains("scale") && !$0.name.contains("bias") })
            let vScale = layerTensors.first(where: { $0.name.contains("self_attn.v_proj") && ($0.name.contains("scale") || $0.name.contains("scales")) })
            let vBias = layerTensors.first(where: { $0.name.contains("self_attn.v_proj") && ($0.name.contains("bias") || $0.name.contains("biases")) })

            let qNorm = layerTensors.first(where: { $0.name.contains("self_attn.q_norm") })
            let kNorm = layerTensors.first(where: { $0.name.contains("self_attn.k_norm") })

            // Spark 2.5: fused QKV projection (q_k_v_proj) and headwise attention output gate (g_proj)
            let fusedQKV = layerTensors.first(where: { $0.name.contains("self_attn.q_k_v_proj") && !$0.name.contains("scale") && !$0.name.contains("bias") })
            let attnGateProj = layerTensors.first(where: { $0.name.contains("self_attn.g_proj") && !$0.name.contains("scale") && !$0.name.contains("bias") })
            let isSlidingAttn = config?.isSlidingAttentionLayer(at: l) ?? false

            let oProj = layerTensors.first(where: { ($0.name.contains("self_attn.o_proj") || $0.name.contains("linear_attn.out_proj") || $0.name.contains("o_proj") || $0.name.contains("out_proj") || $0.name.contains("dense")) && !$0.name.contains("scale") && !$0.name.contains("bias") })
            let oScale = layerTensors.first(where: { ($0.name.contains("self_attn.o_proj") || $0.name.contains("o_proj") || $0.name.contains("out_proj")) && ($0.name.contains("scale") || $0.name.contains("scales")) })
            let oBias = layerTensors.first(where: { ($0.name.contains("self_attn.o_proj") || $0.name.contains("o_proj") || $0.name.contains("out_proj")) && ($0.name.contains("bias") || $0.name.contains("biases")) })

            // Linear Attention Tensors
            let inQKV = layerTensors.first(where: { $0.name.contains("linear_attn.in_proj_qkv") && !$0.name.contains("scale") && !$0.name.contains("bias") })
            let inQKVScale = layerTensors.first(where: { $0.name.contains("linear_attn.in_proj_qkv") && ($0.name.contains("scale") || $0.name.contains("scales")) })
            let inQKVBias = layerTensors.first(where: { $0.name.contains("linear_attn.in_proj_qkv") && ($0.name.contains("bias") || $0.name.contains("biases")) })

            let conv1d = layerTensors.first(where: { $0.name.contains("linear_attn.conv1d.weight") || $0.name.contains("conv1d.weight") })

            let inZ = layerTensors.first(where: { ($0.name.contains("linear_attn.in_proj_z") || ($0.name.contains("attention.g_proj") && attnType == .linearAttention)) && !$0.name.contains("scale") && !$0.name.contains("bias") })
            let inZScale = layerTensors.first(where: { $0.name.contains("linear_attn.in_proj_z") && ($0.name.contains("scale") || $0.name.contains("scales")) })
            let inZBias = layerTensors.first(where: { $0.name.contains("linear_attn.in_proj_z") && ($0.name.contains("bias") || $0.name.contains("biases")) })

            let inA = layerTensors.first(where: { ($0.name.contains("linear_attn.in_proj_a") || $0.name.contains("attention.f_proj")) && !$0.name.contains("scale") && !$0.name.contains("bias") })
            let inAScale = layerTensors.first(where: { $0.name.contains("linear_attn.in_proj_a") && ($0.name.contains("scale") || $0.name.contains("scales")) })
            let inABias = layerTensors.first(where: { $0.name.contains("linear_attn.in_proj_a") && ($0.name.contains("bias") || $0.name.contains("biases")) })

            let inB = layerTensors.first(where: { ($0.name.contains("linear_attn.in_proj_b") || $0.name.contains("attention.b_proj")) && !$0.name.contains("scale") && !$0.name.contains("bias") })
            let inBScale = layerTensors.first(where: { $0.name.contains("linear_attn.in_proj_b") && ($0.name.contains("scale") || $0.name.contains("scales")) })
            let inBBias = layerTensors.first(where: { $0.name.contains("linear_attn.in_proj_b") && ($0.name.contains("bias") || $0.name.contains("biases")) })

            let aLog = layerTensors.first(where: { $0.name.lowercased().contains("linear_attn.a_log") || $0.name.contains("A_log") || $0.name.contains("a_log") })
            let dtBias = layerTensors.first(where: { $0.name.lowercased().contains("linear_attn.dt_bias") || $0.name.contains("dt_bias") })
            let linNorm = layerTensors.first(where: { $0.name.lowercased().contains("linear_attn.norm") || $0.name.contains("linear_attn_norm") || $0.name.contains("attention.o_norm") })

            let linOut = layerTensors.first(where: { ($0.name.contains("linear_attn.out_proj") || $0.name.contains("linear_attn.o_proj") || $0.name.contains("attention.o_proj")) && !$0.name.contains("scale") && !$0.name.contains("bias") })
            let linOutScale = layerTensors.first(where: { ($0.name.contains("linear_attn.out_proj") || $0.name.contains("linear_attn.o_proj") || $0.name.contains("attention.o_proj")) && ($0.name.contains("scale") || $0.name.contains("scales")) })
            let linOutBias = layerTensors.first(where: { ($0.name.contains("linear_attn.out_proj") || $0.name.contains("linear_attn.o_proj") || $0.name.contains("attention.o_proj")) && ($0.name.contains("bias") || $0.name.contains("biases")) })

            // KDA Disaggregated Projections & Short Convolutions (Ling-3.0-tiny)
            let kdaQ = layerTensors.first(where: { $0.name.contains("attention.q_proj") && !$0.name.contains("conv") })
            let kdaK = layerTensors.first(where: { $0.name.contains("attention.k_proj") && !$0.name.contains("conv") })
            let kdaV = layerTensors.first(where: { $0.name.contains("attention.v_proj") && !$0.name.contains("conv") })
            let kdaQC = layerTensors.first(where: { $0.name.contains("attention.q_conv1d") })
            let kdaKC = layerTensors.first(where: { $0.name.contains("attention.k_conv1d") })
            let kdaVC = layerTensors.first(where: { $0.name.contains("attention.v_conv1d") })

            // MLA Multi-Head Latent Attention Tensors (Ling-3.0-tiny)
            let mlaQA = layerTensors.first(where: { $0.name.contains("attention.q_a_proj") })
            let mlaQALN = layerTensors.first(where: { $0.name.contains("attention.q_a_layernorm") })
            let mlaQB = layerTensors.first(where: { $0.name.contains("attention.q_b_proj") })
            let mlaKVA = layerTensors.first(where: { $0.name.contains("attention.kv_a_proj_with_mqa") })
            let mlaKVALN = layerTensors.first(where: { $0.name.contains("attention.kv_a_layernorm") })
            let mlaKVB = layerTensors.first(where: { $0.name.contains("attention.kv_b_proj") })
            let mlaGate = layerTensors.first(where: { $0.name.contains("attention.g_proj") && attnType == .fullAttention })

            // Shared Expert
            let sharedGateW = layerTensors.first(where: { $0.name.contains("shared_expert") && $0.name.contains("gate_proj") && !$0.name.contains("scale") && !$0.name.contains("bias") })
            let sharedUpW = layerTensors.first(where: { $0.name.contains("shared_expert") && $0.name.contains("up_proj") && !$0.name.contains("scale") && !$0.name.contains("bias") })
            let sharedDownW = layerTensors.first(where: { $0.name.contains("shared_expert") && $0.name.contains("down_proj") && !$0.name.contains("scale") && !$0.name.contains("bias") })

            let sharedGateS = layerTensors.first(where: { $0.name.contains("shared_expert") && $0.name.contains("gate_proj") && ($0.name.contains("scale") || $0.name.contains("scales")) })
            let sharedUpS = layerTensors.first(where: { $0.name.contains("shared_expert") && $0.name.contains("up_proj") && ($0.name.contains("scale") || $0.name.contains("scales")) })
            let sharedDownS = layerTensors.first(where: { $0.name.contains("shared_expert") && $0.name.contains("down_proj") && ($0.name.contains("scale") || $0.name.contains("scales")) })

            let sharedGateB = layerTensors.first(where: { $0.name.contains("shared_expert") && $0.name.contains("gate_proj") && ($0.name.contains("bias") || $0.name.contains("biases")) })
            let sharedUpB = layerTensors.first(where: { $0.name.contains("shared_expert") && $0.name.contains("up_proj") && ($0.name.contains("bias") || $0.name.contains("biases")) })
            let sharedDownB = layerTensors.first(where: { $0.name.contains("shared_expert") && $0.name.contains("down_proj") && ($0.name.contains("bias") || $0.name.contains("biases")) })

            // Routed MoE Experts
            var expGW: [Int: TensorMetadata] = [:]
            var expUW: [Int: TensorMetadata] = [:]
            var expDW: [Int: TensorMetadata] = [:]
            var expGS: [Int: TensorMetadata] = [:]
            var expUS: [Int: TensorMetadata] = [:]
            var expDS: [Int: TensorMetadata] = [:]
            var expGB: [Int: TensorMetadata] = [:]
            var expUB: [Int: TensorMetadata] = [:]
            var expDB: [Int: TensorMetadata] = [:]
            var expFusedGU: [Int: TensorMetadata] = [:]

            for t in layerTensors {
                guard let expId = t.expertId else { continue }
                let exp = Int(expId)
                let isScale = t.name.contains("scale") || t.name.contains("scales")
                let isBias = t.name.contains("bias") || t.name.contains("biases")

                // Gemma 4 packs gate and up into a single [2*inter, hidden] tensor per expert.
                if t.name.contains("gate_up_proj") {
                    if !isScale && !isBias { expFusedGU[exp] = t }
                    continue
                }

                if t.name.contains("gate_proj") {
                    if isScale { expGS[exp] = t }
                    else if isBias { expGB[exp] = t }
                    else { expGW[exp] = t }
                } else if t.name.contains("up_proj") {
                    if isScale { expUS[exp] = t }
                    else if isBias { expUB[exp] = t }
                    else { expUW[exp] = t }
                } else if t.name.contains("down_proj") {
                    if isScale { expDS[exp] = t }
                    else if isBias { expDB[exp] = t }
                    else { expDW[exp] = t }
                }
            }

            // FlashMoE-packed Gemma-style experts store the fused gate+up under a single
            // "up_proj" component ([2*inter, hidden]) with no separate gate_proj. Fold it
            // into the fused-expert map so the Gemma decoder finds its routed experts.
            if expFusedGU.isEmpty, expGW.isEmpty, !expUW.isEmpty, config?.isGemma4Model == true {
                expFusedGU = expUW
                expUW = [:]
            }

            var interDim: UInt32 = 512
            var parsedInter: UInt32? = nil
            if let targetGate = dGate ?? sharedGateW ?? expGW.values.first {
                let cleanShape = targetGate.shapeDisplay.replacingOccurrences(of: "[", with: "").replacingOccurrences(of: "]", with: "").replacingOccurrences(of: " ", with: "")
                let parts = cleanShape.split(separator: ",")
                if let first = parts.first, let parsed = UInt32(first), parsed > 0 {
                    parsedInter = parsed
                }
            }
            // A packed manifest can report an empty `shape`, so a routed expert's width
            // then has to come from the config. It must come from `moe_intermediate_size`,
            // never the dense MLP width: the two are unrelated numbers on every checkpoint
            // that publishes both, and Qwen 3.8 Flash Next publishes only the MoE one,
            // which left its expert MLP running 512-wide against 640-wide weights (which
            // turned every repacked turn into gibberish).
            let configuredMoeInter = config?.textConfig?.moeIntermediateSize ?? config?.moeIntermediateSize
            let hasRoutedExperts = !expGW.isEmpty || !expFusedGU.isEmpty

            if let p = parsedInter {
                interDim = p
            } else if hasRoutedExperts, let moeInter = configuredMoeInter, moeInter > 0 {
                interDim = UInt32(moeInter)
            } else if let cfgInter = config?.effectiveIntermediateSize, cfgInter > 0 {
                // Gemma 4 keeps its dense MLP width in the nested text_config.
                interDim = UInt32(cfgInter)
            } else if let cfgInter = config?.intermediateSize {
                interDim = UInt32(cfgInter)
            }

            let mlpType: LayerMlpType = (arch == .denseTransformer || (expGW.isEmpty && expFusedGU.isEmpty)) ? .denseMlp : .moeExperts

            let grRead = layerTensors.first(where: { $0.name.contains("gated_residual.read") || $0.name.contains("residual_gate.read") })
            let grWrite = layerTensors.first(where: { $0.name.contains("gated_residual.write") || $0.name.contains("residual_gate.write") })
            // The indexer's projection is what this field means, and its sibling norms match
            // the same substring. Picking "the first indexer tensor" made the choice depend
            // on load order: a packed manifest is name-sorted, a safetensors shard is not,
            // so the same snapshot resolved `index_qk_proj` when packed and a 256-byte
            // layernorm when streamed raw.
            let qsaMqaIdx = layerTensors.first(where: { ($0.name.contains("qsa.indexer") || $0.name.contains("self_attn.indexer")) && $0.name.contains("proj") })
                ?? layerTensors.first(where: { $0.name.contains("qsa.indexer") || $0.name.contains("self_attn.indexer") })

            let attnHcNorm = layerTensors.first(where: { $0.name.contains("attn_hyper_connection.hc_norm") || $0.name.contains("attn_hc.norm") || $0.name.contains("attn_norm_hc") })
            let attnHcDown = layerTensors.first(where: { $0.name.contains("attn_hyper_connection.input_mix_weight_down") || $0.name.contains("attn_hc.down") || $0.name.contains("attn_hc_down") })
            let attnHcUp = layerTensors.first(where: { $0.name.contains("attn_hyper_connection.input_mix_weight_up") || $0.name.contains("attn_hc.up") || $0.name.contains("attn_hc_up") })
            let attnHcInject = layerTensors.first(where: { $0.name.contains("attn_hyper_connection.block_inject_weight") || $0.name.contains("attn_hc.inject") || $0.name.contains("attn_hc_inject") })

            let mlpHcNorm = layerTensors.first(where: { $0.name.contains("mlp_hyper_connection.hc_norm") || $0.name.contains("mlp_hc.norm") || $0.name.contains("mlp_norm_hc") })
            let mlpHcDown = layerTensors.first(where: { $0.name.contains("mlp_hyper_connection.input_mix_weight_down") || $0.name.contains("mlp_hc.down") || $0.name.contains("mlp_hc_down") })
            let mlpHcUp = layerTensors.first(where: { $0.name.contains("mlp_hyper_connection.input_mix_weight_up") || $0.name.contains("mlp_hc.up") || $0.name.contains("mlp_hc_up") })
            let mlpHcInject = layerTensors.first(where: { $0.name.contains("mlp_hyper_connection.block_inject_weight") || $0.name.contains("mlp_hc.inject") || $0.name.contains("mlp_hc_inject") })

            cached.append(EngineCachedLayer(
                layerIndex: UInt32(l),
                attentionType: attnType,
                mlpType: mlpType,
                fullAttnIndex: fullIdx,
                linAttnIndex: linIdx,
                norm1Tensor: norm1,
                norm2Tensor: norm2,
                denseGateWeight: dGate,
                denseGateScale: dGateS,
                denseGateBias: dGateB,
                denseUpWeight: dUp,
                denseUpScale: dUpS,
                denseUpBias: dUpB,
                denseDownWeight: dDown,
                denseDownScale: dDownS,
                denseDownBias: dDownB,
                routerTensor: router,
                routerScale: routerScale,
                routerBias: routerBias,
                sharedGateTensor: sharedGate,
                sharedGateTensorScale: sharedGateScale,
                sharedGateTensorBias: sharedGateBias,
                qProjTensor: qProj,
                qScaleTensor: qScale,
                qBiasTensor: qBias,
                kProjTensor: kProj,
                kScaleTensor: kScale,
                kBiasTensor: kBias,
                vProjTensor: vProj,
                vScaleTensor: vScale,
                vBiasTensor: vBias,
                fusedQKVTensor: fusedQKV,
                attnGateProjTensor: attnGateProj,
                isSlidingAttention: isSlidingAttn,
                qNormTensor: qNorm,
                kNormTensor: kNorm,
                oProjTensor: oProj,
                oScaleTensor: oScale,
                oBiasTensor: oBias,
                inProjQKV: inQKV,
                inProjQKVScale: inQKVScale,
                inProjQKVBias: inQKVBias,
                conv1dTensor: conv1d,
                inProjZ: inZ,
                inProjZScale: inZScale,
                inProjZBias: inZBias,
                inProjA: inA,
                inProjAScale: inAScale,
                inProjABias: inABias,
                inProjB: inB,
                inProjBScale: inBScale,
                inProjBBias: inBBias,
                aLogTensor: aLog,
                dtBiasTensor: dtBias,
                linearNormTensor: linNorm,
                linearOutProjTensor: linOut,
                linearOutProjScale: linOutScale,
                linearOutProjBias: linOutBias,
                sharedGateWeight: sharedGateW,
                sharedUpWeight: sharedUpW,
                sharedDownWeight: sharedDownW,
                sharedGateScale: sharedGateS,
                sharedUpScale: sharedUpS,
                sharedDownScale: sharedDownS,
                sharedGateBias: sharedGateB,
                sharedUpBias: sharedUpB,
                sharedDownBias: sharedDownB,
                expertGateWeights: expGW,
                expertUpWeights: expUW,
                expertDownWeights: expDW,
                expertGateScales: expGS,
                expertUpScales: expUS,
                expertDownScales: expDS,
                expertGateBiases: expGB,
                expertUpBiases: expUB,
                expertDownBiases: expDB,
                intermediateDim: interDim,
                grReadWeight: grRead,
                grWriteScale: grWrite,
                qsaMqaIndexerWeight: qsaMqaIdx,
                attnHcNorm: attnHcNorm,
                attnHcDownWeight: attnHcDown,
                attnHcUpWeight: attnHcUp,
                attnHcInjectWeight: attnHcInject,
                mlpHcNorm: mlpHcNorm,
                mlpHcDownWeight: mlpHcDown,
                mlpHcUpWeight: mlpHcUp,
                mlpHcInjectWeight: mlpHcInject,
                kdaQProj: kdaQ,
                kdaKProj: kdaK,
                kdaVProj: kdaV,
                kdaQConv1d: kdaQC,
                kdaKConv1d: kdaKC,
                kdaVConv1d: kdaVC,
                mlaQAProj: mlaQA,
                mlaQALayernorm: mlaQALN,
                mlaQBProj: mlaQB,
                mlaKVAProjWithMqa: mlaKVA,
                mlaKVALayernorm: mlaKVALN,
                mlaKVBProj: mlaKVB,
                mlaGateProj: mlaGate,
                routerExpertBias: routerExpBias,
                routerScaleVec: routerScaleVec,
                routerPerExpertScale: routerPerExpertScale,
                preFfnNormTensor: preFfnNorm,
                preFfnNorm2Tensor: preFfnNorm2,
                postFfnNormTensor: postFfnNorm,
                postFfnNorm1Tensor: postFfnNorm1,
                postFfnNorm2Tensor: postFfnNorm2,
                layerScalarTensor: layerScalar,
                expertFusedGateUpWeights: expFusedGU
            ))
        }

        return cached
    }

    /// Splits any shard larger than `maxBufferLength` into segments that each fit in a
    /// single Metal buffer, rewriting every tensor's `shardIndex` and offsets to address
    /// its containing segment. Each segment base is aligned to the system page size
    /// (`vm_page_size`, 16 KB on Apple Silicon) as `makeBuffer(bytesNoCopy:)` requires,
    /// and the segment is sized to cover its tensors end-to-end; adjacent segments may
    /// share at most one page, which Metal permits. Returns the summary unchanged when
    /// every shard already fits.
    /// - Parameter coalescesExpertBanks: true only for a family whose reader
    ///   reassembles each expert bank from its per-expert tensors and therefore
    ///   requires the whole bank in ONE segment (Inkling 2). It defaults to
    ///   false because every other MoE reader addresses each expert on its own,
    ///   and applying the bank rule to them adds a refusal plus forced flushes
    ///   for a constraint they do not have.
    public static func segmentShardsForMetal(
        _ summary: ModelSummary,
        maxBufferLength: UInt64,
        coalescesExpertBanks: Bool = false
    ) throws -> ModelSummary {
        guard maxBufferLength > 0 else { return summary }

        // Validate every tensor against its referenced shard BEFORE deciding whether
        // segmentation is needed. Otherwise a tensor with an unknown shard, an inverted
        // range, or an end past a normal-sized shard passes through unchanged and can
        // later address outside its mapped buffer.
        var shardLengths: [UInt32: UInt64] = [:]
        for shard in summary.shards { shardLengths[shard.index] = shard.length }
        for t in summary.tensors {
            guard let total = shardLengths[t.shardIndex] else {
                throw MetalSegmentationError.unknownShardIndex(name: t.name, shardIndex: t.shardIndex)
            }
            guard t.offsetEnd >= t.offsetStart, t.offsetEnd <= total else {
                throw MetalSegmentationError.tensorOutsideSegments(
                    name: t.name, offsetStart: t.offsetStart, offsetEnd: t.offsetEnd)
            }
        }

        guard summary.shards.contains(where: { $0.length > maxBufferLength }) else {
            return summary
        }

        var tensorsByShard: [UInt32: [TensorMetadata]] = [:]
        for t in summary.tensors { tensorsByShard[t.shardIndex, default: []].append(t) }

        let page = UInt64(vm_page_size)
        func alignDown(_ x: UInt64) -> UInt64 { x & ~(page - 1) }
        func alignUp(_ x: UInt64) -> UInt64 { (x + page - 1) & ~(page - 1) }

        var newShards: [ShardMetadata] = []
        var remap: [UInt32: [(index: UInt32, start: UInt64, len: UInt64)]] = [:]
        var nextIndex: UInt32 = 0

        for shard in summary.shards {
            let total = shard.length
            if total <= maxBufferLength {
                let idx = nextIndex; nextIndex += 1
                newShards.append(ShardMetadata(index: idx, filename: shard.filename, baseAddress: shard.baseAddress, length: total))
                remap[shard.index] = [(idx, 0, total)]
                continue
            }

            let tensors = (tensorsByShard[shard.index] ?? []).sorted { $0.offsetStart < $1.offsetStart }
            var segs: [(index: UInt32, start: UInt64, len: UInt64)] = []
            var curFirst: UInt64? = nil
            var curLastEnd: UInt64 = 0

            func flush() {
                guard let first = curFirst else { return }
                let start = alignDown(first)
                let end = min(alignUp(curLastEnd), total)
                let idx = nextIndex; nextIndex += 1
                let len = end - start
                newShards.append(ShardMetadata(index: idx, filename: "\(shard.filename)#\(segs.count)", baseAddress: shard.baseAddress + start, length: len))
                segs.append((idx, start, len))
                curFirst = nil
            }

            // The fused bank each tensor belongs to, if any. An expanded expert
            // bank is many entries that ONE reader reassembles into a single
            // tensor -- the Inkling catalog's coalescer, which requires them all
            // in one shard -- so a bank must never be split across segments.
            //
            // This is gated rather than inferred from the name: DeepSeek V4.1
            // and every Qwen/Gemma MoE checkpoint publish `.experts.<N>.` too,
            // and their readers address each expert independently. Treating
            // those as banks would add a hard refusal for the whole set plus
            // forced flushes that change segment counts, on machines where
            // segmentation actually happens -- and the failure would read like
            // a corrupt download.
            func bankKey(_ t: TensorMetadata) -> String? {
                guard coalescesExpertBanks else { return nil }
                // The EXPERT index, not the first number in the name: `layers.4.`
                // also matches a bare numeric component, and stripping that
                // would key each expert of a bank separately.
                guard let expert = t.expertId else { return nil }
                let marker = ".experts.\(expert)."
                guard let range = t.name.range(of: marker) else { return nil }
                var name = t.name
                name.replaceSubrange(range, with: ".experts.")
                return "\(name)|\(t.layerIndex.map(String.init) ?? "-")|\(t.dtype)"
            }
            // Each bank's whole extent, so the segment can be closed BEFORE a
            // bank starts rather than in the middle of it: a flush at the first
            // entry that no longer fits would split exactly what it is meant to
            // keep together.
            var bankExtent: [String: (start: UInt64, end: UInt64, name: String)] = [:]
            for t in tensors where !t.isStreamedTensor {
                guard let key = bankKey(t) else { continue }
                if let existing = bankExtent[key] {
                    bankExtent[key] = (min(existing.start, t.offsetStart), max(existing.end, t.offsetEnd), existing.name)
                } else {
                    bankExtent[key] = (t.offsetStart, t.offsetEnd, t.name)
                }
            }
            for t in tensors where !t.isStreamedTensor {
                // A single tensor whose page-aligned span exceeds the buffer limit cannot
                // be contained by any segment. Without this check it is emitted in an
                // oversized segment, the loader silently skips that buffer, and the tensor
                // is left unavailable while loading continues. Fail the load with a named
                // error instead of returning a summary with unmappable tensors.
                // Validate the range before unsigned alignment math: a malformed
                // manifest with offsetEnd < offsetStart underflows the subtraction, and
                // an end past the shard cannot be contained by any segment. Fail with a
                // named load error so corrupt metadata is rejected cleanly.
                guard t.offsetEnd >= t.offsetStart, t.offsetEnd <= total else {
                    throw MetalSegmentationError.tensorOutsideSegments(
                        name: t.name, offsetStart: t.offsetStart, offsetEnd: t.offsetEnd)
                }
                // Mirror flush(): page-round the end but clip it to the shard EOF. A
                // tensor ending at a non-page-aligned EOF would otherwise compute a span
                // past the mapped shard and be falsely rejected even though its clipped
                // segment fits.
                let singleSpan = min(alignUp(t.offsetEnd), total) - alignDown(t.offsetStart)
                guard singleSpan <= maxBufferLength else {
                    throw MetalSegmentationError.tensorExceedsBufferLimit(
                        name: t.name, alignedSpanBytes: singleSpan, maxBufferLength: maxBufferLength)
                }
                // A bank that fits nothing is refused by name here, once, rather
                // than split later.
                if let key = bankKey(t), let extent = bankExtent[key],
                   min(alignUp(extent.end), total) - alignDown(extent.start) > maxBufferLength {
                    throw MetalSegmentationError.tensorExceedsBufferLimit(
                        name: extent.name,
                        alignedSpanBytes: min(alignUp(extent.end), total) - alignDown(extent.start),
                        maxBufferLength: maxBufferLength
                    )
                }
                if let first = curFirst {
                    var projected = alignUp(t.offsetEnd) - alignDown(first)
                    // The bank decides the boundary, not this entry: if the whole
                    // bank does not fit after `first`, close the segment now.
                    if let key = bankKey(t), let extent = bankExtent[key] {
                        projected = max(projected, min(alignUp(extent.end), total) - alignDown(first))
                    }
                    if projected > maxBufferLength {
                        flush()
                    }
                }
                if curFirst == nil { curFirst = t.offsetStart }
                curLastEnd = max(curLastEnd, t.offsetEnd)
            }
            flush()
            remap[shard.index] = segs
            print("ℹ️ [Metal] Split shard #\(shard.index) (\(shard.filename), \(String(format: "%.2f", Double(total) / 1073741824.0)) GB) into \(segs.count) buffers")
        }

        var newTensors: [TensorMetadata] = []
        newTensors.reserveCapacity(summary.tensors.count)
        for t in summary.tensors {
            // Streamed tensors (DeepSeek V4.1's ~100 GB Engram tables) never become
            // Metal buffers: they are read with pread at render time, and their span
            // is deliberately larger than `maxBufferLength`. Pass them through
            // untouched instead of demanding a segment for them.
            if t.isStreamedTensor {
                newTensors.append(t)
                continue
            }
            // Every shard in the summary was remapped above; a tensor whose shard has no
            // remap references a shard that does not exist, so it would load unmapped.
            guard let segs = remap[t.shardIndex], !segs.isEmpty else {
                throw MetalSegmentationError.unknownShardIndex(name: t.name, shardIndex: t.shardIndex)
            }
            guard let seg = segs.first(where: { t.offsetStart >= $0.start && t.offsetEnd <= $0.start + $0.len }) else {
                throw MetalSegmentationError.tensorOutsideSegments(
                    name: t.name, offsetStart: t.offsetStart, offsetEnd: t.offsetEnd)
            }
            newTensors.append(TensorMetadata(
                name: t.name,
                shapeDisplay: t.shapeDisplay,
                dtype: t.dtype,
                sizeMb: t.sizeMb,
                shardIndex: seg.index,
                offsetStart: t.offsetStart - seg.start,
                offsetEnd: t.offsetEnd - seg.start,
                category: t.category,
                layerIndex: t.layerIndex,
                expertId: t.expertId
            ))
        }

        return ModelSummary(
            sizeGb: summary.sizeGb,
            tensorCount: UInt32(newTensors.count),
            layerCount: summary.layerCount,
            maxExpertId: summary.maxExpertId,
            shards: newShards,
            tensors: newTensors,
            layers: summary.layers
        )
    }

    /// The byte offset each segmented shard starts at inside the file it came
    /// from, keyed by the segmented shard's index.
    ///
    /// Segmentation makes a tensor's offset relative to its SEGMENT, which is
    /// right for a Metal buffer -- the buffer's base IS the segment's start --
    /// and wrong for anything that addresses the FILE. An expert arena fills its
    /// slots with `pread`, so handing it a segment-relative offset reads a
    /// plausible range of the wrong bytes and reports no error; the origin has
    /// to be added back. A segment's buffer starts `origin` bytes into the shard
    /// it came from, so the two summaries' base addresses carry the answer, and
    /// an unsplit shard's origin is zero.
    public static func shardFileOrigins(
        original: ModelSummary, segmented: ModelSummary
    ) -> [UInt32: UInt64] {
        var origins: [UInt32: UInt64] = [:]
        for shard in original.shards {
            for candidate in segmented.shards
            where candidate.filename == shard.filename
                || candidate.filename.hasPrefix(shard.filename + "#") {
                origins[candidate.index] = candidate.baseAddress >= shard.baseAddress
                    ? candidate.baseAddress - shard.baseAddress
                    : 0
            }
        }
        return origins
    }
}

extension TensorMetadata {
    /// Tensors that must never become Metal buffers.
    ///
    /// DeepSeek V4.1's Engram tables are each ~100 GB in a single tensor, past
    /// every Apple GPU's `maxBufferLength`. They are read row by row with pread
    /// instead, so segmentation passes them through and the loader must not
    /// expect a buffer for them.
    ///
    /// The test is the ROLE, not the Rust category. The category is a display
    /// string and every tensor under `.engram.` shares it, so a prefix rule also
    /// un-mapped `engram.wkv` (157 MB, read by the block-scaled GEMV) and the two
    /// `q_weight`/`k_weight` vectors (decoded into gain buffers). The Engram
    /// shards hold nothing else, so that rule left both of them with ZERO
    /// segments: no buffer for those three tensors, and no shard entry left to
    /// name the table's own file either. Only the table and its scale companion
    /// stay unmapped.
    var isStreamedTensor: Bool {
        DeepSeekV41WeightCatalog.isStreamedName(name)
    }
}

extension EngineCachedLayer {
    public var isFullAttention: Bool {
        return attentionType == .fullAttention
    }

    public var isKDA: Bool {
        return kdaQProj != nil || kdaQConv1d != nil
    }

    public var isMLA: Bool {
        return mlaQAProj != nil || mlaKVAProjWithMqa != nil
    }

    public var backboneTensors: [TensorMetadata] {
        var list: [TensorMetadata] = []
        let candidates: [TensorMetadata?] = [
            norm1Tensor, norm2Tensor,
            denseGateWeight, denseGateScale, denseGateBias,
            denseUpWeight, denseUpScale, denseUpBias,
            denseDownWeight, denseDownScale, denseDownBias,
            routerTensor, routerScale, routerBias,
            sharedGateTensor, sharedGateTensorScale, sharedGateTensorBias,
            qProjTensor, qScaleTensor, qBiasTensor,
            kProjTensor, kScaleTensor, kBiasTensor,
            vProjTensor, vScaleTensor, vBiasTensor,
            fusedQKVTensor, attnGateProjTensor,
            qNormTensor, kNormTensor,
            oProjTensor, oScaleTensor, oBiasTensor,
            inProjQKV, inProjQKVScale, inProjQKVBias,
            conv1dTensor,
            inProjZ, inProjZScale, inProjZBias,
            inProjA, inProjAScale, inProjABias,
            inProjB, inProjBScale, inProjBBias,
            aLogTensor, dtBiasTensor, linearNormTensor,
            linearOutProjTensor, linearOutProjScale, linearOutProjBias,
            sharedGateWeight, sharedGateScale, sharedGateBias,
            sharedUpWeight, sharedUpScale, sharedUpBias,
            sharedDownWeight, sharedDownScale, sharedDownBias,
            attnHcNorm, attnHcDownWeight, attnHcUpWeight, attnHcInjectWeight,
            mlpHcNorm, mlpHcDownWeight, mlpHcUpWeight, mlpHcInjectWeight,
            kdaQProj, kdaKProj, kdaVProj,
            kdaQConv1d, kdaKConv1d, kdaVConv1d,
            mlaQAProj, mlaQALayernorm, mlaQBProj,
            mlaKVAProjWithMqa, mlaKVALayernorm, mlaKVBProj,
            mlaGateProj, routerExpertBias,
            routerScaleVec, routerPerExpertScale,
            preFfnNormTensor, preFfnNorm2Tensor,
            postFfnNormTensor,
            postFfnNorm1Tensor, postFfnNorm2Tensor,
            layerScalarTensor
        ]
        for c in candidates {
            if let t = c {
                list.append(t)
            }
        }
        return list
    }
}

// MARK: - Expert Staging Buffers & Memory Pinning
extension InferenceEngine {
    public struct ExpertStagingBuffers {
        public let bufferA: MTLBuffer
        public let bufferB: MTLBuffer
        public let maxK: Int
        public let expertSizeBytes: Int

        public func bufferForSlot(_ slot: Int) -> MTLBuffer {
            return (slot % 2 == 0) ? bufferA : bufferB
        }
    }

    /// Allocates pre-allocated Metal shared memory staging pools for double-buffered expert streaming
    public func allocateStagingBuffers(device: MTLDevice, maxK: Int = 8, expertSizeBytes: Int = 2 * 1024 * 1024) -> ExpertStagingBuffers? {
        let totalBytes = maxK * expertSizeBytes
        guard let bufA = device.makeBuffer(length: totalBytes, options: .storageModeShared),
              let bufB = device.makeBuffer(length: totalBytes, options: .storageModeShared) else {
            return nil
        }
        return ExpertStagingBuffers(bufferA: bufA, bufferB: bufB, maxK: maxK, expertSizeBytes: expertSizeBytes)
    }

    /// Advises kernel to lock/keep non-expert backbone buffer resident in RAM
    public func pinBackboneBuffer(_ buffer: MTLBuffer) {
        let ptr = buffer.contents()
        let len = buffer.length
        #if os(macOS)
        _ = posix_madvise(ptr, len, POSIX_MADV_WILLNEED)
        #endif
    }
}

// MARK: - JetSpec Speculative Staging Buffers & Topology
extension InferenceEngine {
    public struct JetSpecStagingBuffers {
        public let treeMaskBuffer: MTLBuffer        // [maxNodes * maxNodes] f32
        public let candidateTokensBuffer: MTLBuffer // [maxNodes] u32
        public let parentIndicesBuffer: MTLBuffer   // [maxNodes] u32
        public let depthsBuffer: MTLBuffer          // [maxNodes] u32
        public let draftLogitsBuffer: MTLBuffer     // [maxNodes * vocabSize] f32
        public let targetLogitsBuffer: MTLBuffer    // [maxNodes * vocabSize] f32
        public let treeHiddenBuffer: MTLBuffer      // [maxNodes * hiddenDim] f32
        public let treeAttnOutBuffer: MTLBuffer     // [maxNodes * hiddenDim] f32

        // Scratch buffers for multi-node parallel tree forward pass
        public let treeXNorm1Buffer: MTLBuffer      // [maxNodes * hiddenDim] f32
        public let treeQGateBuffer: MTLBuffer       // [maxNodes * maxQkvDim] f32
        public let treeZGateBuffer: MTLBuffer       // [maxNodes * maxZDim] f32
        public let treeAttnCtxBuffer: MTLBuffer     // [maxNodes * maxZDim] f32
        public let treeKVectorBuffer: MTLBuffer     // [maxNodes * kvStride] f32
        public let treeVVectorBuffer: MTLBuffer     // [maxNodes * kvStride] f32
        public let treeAVectorBuffer: MTLBuffer     // [maxNodes * 64] f32
        public let treeBVectorBuffer: MTLBuffer     // [maxNodes * 64] f32
        public let treeHMidBuffer: MTLBuffer        // [maxNodes * hiddenDim] f32
        public let treeXNorm2Buffer: MTLBuffer      // [maxNodes * hiddenDim] f32
        public let treeInterBuffer: MTLBuffer       // [maxNodes * intermediateDim] f32
        public let treeHMlpBuffer: MTLBuffer        // [maxNodes * hiddenDim] f32
        public let treeRouterIndicesBuffer: MTLBuffer // [maxNodes * topK] u32
        public let treeRouterWeightsBuffer: MTLBuffer // [maxNodes * topK] f32
        public let treeGdnParentStateBuffer: MTLBuffer // [maxNodes * 48 * 128 * 128] f32
        public let treeGdnOutStateBuffer: MTLBuffer    // [maxNodes * 48 * 128 * 128] f32

        public let maxNodes: Int
        public let vocabSize: Int
        public let hiddenDim: Int
        public let intermediateDim: Int
        public let kvStride: Int
        public let maxLinearLayers: Int
        public let linValHeads: Int
    }

    /// Allocates shared memory buffers for JetSpec speculative tree expansion and parallel verification
    public func allocateJetSpecBuffers(
        device: MTLDevice,
        maxNodes: Int = 16,
        vocabSize: Int = 152064,
        hiddenDim: Int = 4096,
        intermediateDim: Int = 14336,
        maxQkvDim: Int = 8192,
        maxZDim: Int = 8192,
        kvStride: Int = 2048,
        topK: Int = 8,
        maxLinearLayers: Int = 32,
        linValHeads: Int = 48
    ) -> JetSpecStagingBuffers? {
        let safeTopK = max(1, topK)
        let safeInterDim = max(1, intermediateDim)
        let maskBytes = max(16, maxNodes * maxNodes * MemoryLayout<Float>.stride)
        let u32Bytes = max(16, maxNodes * MemoryLayout<UInt32>.stride)
        let logitsBytes = max(16, maxNodes * vocabSize * MemoryLayout<Float>.stride)
        let hiddenBytes = max(16, maxNodes * hiddenDim * MemoryLayout<Float>.stride)
        let qkvBytes = max(16, maxNodes * maxQkvDim * MemoryLayout<Float>.stride)
        let zBytes = max(16, maxNodes * maxZDim * MemoryLayout<Float>.stride)
        let kvBytes = max(16, maxNodes * kvStride * MemoryLayout<Float>.stride)
        let abBytes = max(16, maxNodes * 64 * MemoryLayout<Float>.stride)
        let interBytes = max(16, maxNodes * safeInterDim * MemoryLayout<Float>.stride)
        let routerBytes = max(16, maxNodes * safeTopK * MemoryLayout<UInt32>.stride)
        let routerWBytes = max(16, maxNodes * safeTopK * MemoryLayout<Float>.stride)
        let gdnParentBytes = max(16, maxNodes * linValHeads * 128 * 128 * MemoryLayout<Float>.stride)
        let gdnOutStateBytes = max(16, maxLinearLayers * maxNodes * linValHeads * 128 * 128 * MemoryLayout<Float>.stride)

        guard let maskBuf = device.makeBuffer(length: maskBytes, options: .storageModeShared),
              let tokensBuf = device.makeBuffer(length: u32Bytes, options: .storageModeShared),
              let parentBuf = device.makeBuffer(length: u32Bytes, options: .storageModeShared),
              let depthsBuf = device.makeBuffer(length: u32Bytes, options: .storageModeShared),
              let draftLogitsBuf = device.makeBuffer(length: logitsBytes, options: .storageModeShared),
              let targetLogitsBuf = device.makeBuffer(length: logitsBytes, options: .storageModeShared),
              let hiddenBuf = device.makeBuffer(length: hiddenBytes, options: .storageModeShared),
              let attnOutBuf = device.makeBuffer(length: hiddenBytes, options: .storageModeShared),
              let xNorm1Buf = device.makeBuffer(length: hiddenBytes, options: .storageModeShared),
              let qGateBuf = device.makeBuffer(length: qkvBytes, options: .storageModeShared),
              let zGateBuf = device.makeBuffer(length: zBytes, options: .storageModeShared),
              let attnCtxBuf = device.makeBuffer(length: zBytes, options: .storageModeShared),
              let kVecBuf = device.makeBuffer(length: kvBytes, options: .storageModeShared),
              let vVecBuf = device.makeBuffer(length: kvBytes, options: .storageModeShared),
              let aVecBuf = device.makeBuffer(length: abBytes, options: .storageModeShared),
              let bVecBuf = device.makeBuffer(length: abBytes, options: .storageModeShared),
              let hMidBuf = device.makeBuffer(length: hiddenBytes, options: .storageModeShared),
              let xNorm2Buf = device.makeBuffer(length: hiddenBytes, options: .storageModeShared),
              let interBuf = device.makeBuffer(length: interBytes, options: .storageModeShared),
              let hMlpBuf = device.makeBuffer(length: hiddenBytes, options: .storageModeShared),
              let routerIdxBuf = device.makeBuffer(length: routerBytes, options: .storageModeShared),
              let routerWBuf = device.makeBuffer(length: routerWBytes, options: .storageModeShared),
              let gdnParentBuf = device.makeBuffer(length: gdnParentBytes, options: .storageModeShared),
              let gdnOutBuf = device.makeBuffer(length: gdnOutStateBytes, options: .storageModeShared) else {
            return nil
        }

        return JetSpecStagingBuffers(
            treeMaskBuffer: maskBuf,
            candidateTokensBuffer: tokensBuf,
            parentIndicesBuffer: parentBuf,
            depthsBuffer: depthsBuf,
            draftLogitsBuffer: draftLogitsBuf,
            targetLogitsBuffer: targetLogitsBuf,
            treeHiddenBuffer: hiddenBuf,
            treeAttnOutBuffer: attnOutBuf,
            treeXNorm1Buffer: xNorm1Buf,
            treeQGateBuffer: qGateBuf,
            treeZGateBuffer: zGateBuf,
            treeAttnCtxBuffer: attnCtxBuf,
            treeKVectorBuffer: kVecBuf,
            treeVVectorBuffer: vVecBuf,
            treeAVectorBuffer: aVecBuf,
            treeBVectorBuffer: bVecBuf,
            treeHMidBuffer: hMidBuf,
            treeXNorm2Buffer: xNorm2Buf,
            treeInterBuffer: interBuf,
            treeHMlpBuffer: hMlpBuf,
            treeRouterIndicesBuffer: routerIdxBuf,
            treeRouterWeightsBuffer: routerWBuf,
            treeGdnParentStateBuffer: gdnParentBuf,
            treeGdnOutStateBuffer: gdnOutBuf,
            maxNodes: maxNodes,
            vocabSize: vocabSize,
            hiddenDim: hiddenDim,
            intermediateDim: intermediateDim,
            kvStride: kvStride,
            maxLinearLayers: maxLinearLayers,
            linValHeads: linValHeads
        )
    }

    public static func sampleNextToken(
        logits: UnsafeMutablePointer<Float>,
        vocabSize: Int,
        contextTokens: [UInt32],
        temperature: Float,
        topP: Float,
        minP: Float,
        topK: Int,
        repetitionPenalty: Float,
        presencePenalty: Float = 0.0,
        frequencyPenalty: Float = 0.0,
        logitBias: [Int32: Float] = [:],
        eosTokenIds: [UInt32] = [],
        grammarMask: ((UnsafeMutablePointer<Float>, Int) -> Void)? = nil
    ) -> UInt32 {
        // 1. Direct repetition, presence and frequency penalties to recent context
        // tokens (no Set lookup across 166k items), plus any per-token bias.
        //
        // Presence is charged ONCE per distinct recent token; frequency is charged
        // per OCCURRENCE (`logits -= penalty * count`), which is the one difference
        // between the two OpenAI knobs. `logitBias` is additive on a named token id
        // whether or not the context holds it, which is how a client bans a token.
        let recent = contextTokens.suffix(256)
        let frequencyActive = abs(frequencyPenalty) > 0.001
        let biasActive = !logitBias.isEmpty
        var origVals: [(Int, Float)] = []
        if repetitionPenalty > 1.001 || abs(presencePenalty) > 0.001 || frequencyActive || biasActive {
            var seen = Set<Int>()
            var counts: [Int: Int] = [:]
            if frequencyActive {
                // Counted in its own pass, because the penalty is a function of the
                // FINAL count: charging on the first occurrence would read the count
                // as 1 for every token and make frequency behave like presence.
                counts.reserveCapacity(recent.count)
                for tok in recent {
                    let v = Int(tok)
                    guard v < vocabSize else { continue }
                    counts[v, default: 0] += 1
                }
            }
            origVals.reserveCapacity(recent.count + logitBias.count)
            for tok in recent {
                let v = Int(tok)
                guard v < vocabSize else { continue }
                if seen.insert(v).inserted {
                    let l = logits[v]
                    origVals.append((v, l))
                    var modified = l
                    if repetitionPenalty > 1.001 {
                        modified = modified > 0 ? (modified / repetitionPenalty) : (modified * repetitionPenalty)
                    }
                    if abs(presencePenalty) > 0.001 {
                        modified -= presencePenalty
                    }
                    if frequencyActive {
                        modified -= frequencyPenalty * Float(counts[v] ?? 1)
                    }
                    logits[v] = modified
                }
            }
            if biasActive {
                for (id, bias) in logitBias {
                    let v = Int(id)
                    // An id the model cannot emit has no candidate to bias, so it is
                    // skipped rather than refused: the vocabulary belongs to the
                    // loaded checkpoint, not to the request's protocol.
                    guard v >= 0, v < vocabSize else { continue }
                    if seen.insert(v).inserted {
                        origVals.append((v, logits[v]))
                    }
                    logits[v] += bias
                }
            }
        }
        defer {
            for (v, orig) in origVals {
                logits[v] = orig
            }
        }

        // Apply dynamic grammar/schema constraint mask if active
        if let maskFn = grammarMask {
            maskFn(logits, vocabSize)
        }

        // Snapshot stop-token logits AFTER penalties and grammar masking, but BEFORE
        // the logits are restored below. These are injected into the candidate set
        // after top-K truncation so the model can always emit EOS and end its turn,
        // even when the stop token ranks outside the top-K window.
        var eosCandidates: [(id: Int, logit: Float)] = []
        if temperature > 0.01 {
            for eosId in eosTokenIds {
                let v = Int(eosId)
                if v < vocabSize {
                    eosCandidates.append((id: v, logit: logits[v]))
                }
            }
        }

        // Hardware-Vectorized Greedy Fast Path (temperature <= 0.01) using vDSP_maxvi
        if temperature <= 0.01 {
            var bestIdx: vDSP_Length = 0
            var bestVal: Float = 0
            vDSP_maxvi(logits, 1, &bestVal, &bestIdx, vDSP_Length(vocabSize))
            return UInt32(bestIdx)
        }

        // 2. High-performance top-K selection using Min-Heap (O(log K) per candidate without array shifting)
        let effectiveTopK = max(1, min(topK, vocabSize))
        var heap: [(id: Int, logit: Float)] = []
        heap.reserveCapacity(effectiveTopK)

        for v in 0..<effectiveTopK {
            heap.append((id: v, logit: logits[v]))
        }
        // Build min-heap (root at index 0 is minimum element)
        if effectiveTopK > 1 {
            for i in stride(from: (effectiveTopK / 2) - 1, through: 0, by: -1) {
                var parent = i
                while true {
                    let left = 2 * parent + 1
                    let right = left + 1
                    var smallest = parent
                    if left < effectiveTopK && heap[left].logit < heap[smallest].logit {
                        smallest = left
                    }
                    if right < effectiveTopK && heap[right].logit < heap[smallest].logit {
                        smallest = right
                    }
                    if smallest != parent {
                        heap.swapAt(parent, smallest)
                        parent = smallest
                    } else {
                        break
                    }
                }
            }
        }

        // Stream through remaining logits, updating min-heap in O(log K) without array shifting
        var minLogit = heap[0].logit
        for v in effectiveTopK..<vocabSize {
            let logit = logits[v]
            if logit > minLogit {
                heap[0] = (id: v, logit: logit)
                var parent = 0
                while true {
                    let left = 2 * parent + 1
                    let right = left + 1
                    var smallest = parent
                    if left < effectiveTopK && heap[left].logit < heap[smallest].logit {
                        smallest = left
                    }
                    if right < effectiveTopK && heap[right].logit < heap[smallest].logit {
                        smallest = right
                    }
                    if smallest != parent {
                        heap.swapAt(parent, smallest)
                        parent = smallest
                    } else {
                        break
                    }
                }
                minLogit = heap[0].logit
            }
        }

        // Restore context logits
        for (v, orig) in origVals {
            logits[v] = orig
        }

        let candidates = heap.sorted(by: { $0.logit > $1.logit })
        guard let first = candidates.first else { return 0 }

        // Always-admit stop tokens: without this, a stop token ranked outside the
        // top-K window (e.g. topK=20) is permanently unreachable and the model
        // can never end its turn — manifesting as infinite paraphrase loops.
        var fullCandidates = candidates
        if !eosCandidates.isEmpty {
            let candidateIds = Set(candidates.map { $0.id })
            for eos in eosCandidates where !candidateIds.contains(eos.id) {
                fullCandidates.append(eos)
            }
            fullCandidates.sort { $0.logit > $1.logit }
        }
        let candidatesFinal = fullCandidates
        guard let firstFinal = candidatesFinal.first else { return UInt32(first.id) }

        let count = candidatesFinal.count
        var logitVec = candidatesFinal.map { $0.logit }
        var scaledLogits = [Float](repeating: 0, count: count)
        var probs = [Float](repeating: 0, count: count)

        let invTemp = 1.0 / max(temperature, 0.01)
        let maxLogit = firstFinal.logit

        // Vectorized: (logits - maxLogit) * invTemp using Accelerate vDSP
        var negMaxLogit = -maxLogit
        var tempScale = invTemp
        vDSP_vsadd(logitVec, 1, &negMaxLogit, &scaledLogits, 1, vDSP_Length(count))
        vDSP_vsmul(scaledLogits, 1, &tempScale, &scaledLogits, 1, vDSP_Length(count))

        // Vectorized exponential: probs = exp(scaledLogits)
        var n = Int32(count)
        vvexpf(&probs, scaledLogits, &n)

        // Vectorized sum of exponents
        var expSum: Float = 0
        vDSP_sve(probs, 1, &expSum, vDSP_Length(count))

        if expSum <= 0.0 {
            return UInt32(firstFinal.id)
        }

        // Vectorized normalization: probs = probs / expSum
        var invExpSum = 1.0 / expSum
        vDSP_vsmul(probs, 1, &invExpSum, &probs, 1, vDSP_Length(count))

        // 3. Adaptive Min-P Dynamic Truncation
        let maxProb = probs[0]
        let minPThreshold = maxProb * max(0.0, min(minP, 1.0))
        var minPFilteredCount = count
        for i in 0..<count {
            if probs[i] < minPThreshold {
                minPFilteredCount = max(1, i)
                break
            }
        }

        // 4. Top-P (Nucleus) Truncation on top of Min-P
        var cumulativeProb: Float = 0.0
        var cutoffIndex = minPFilteredCount - 1
        for i in 0..<minPFilteredCount {
            cumulativeProb += probs[i]
            if cumulativeProb >= topP {
                cutoffIndex = i
                break
            }
        }

        var nucleusSum: Float = 0
        vDSP_sve(probs, 1, &nucleusSum, vDSP_Length(cutoffIndex + 1))
        let randomVal = Float.random(in: 0..<1.0) * nucleusSum
        var runningSum: Float = 0.0
        for i in 0...cutoffIndex {
            runningSum += probs[i]
            if runningSum >= randomVal {
                return UInt32(candidatesFinal[i].id)
            }
        }

        return UInt32(candidatesFinal[0].id)
    }
}

public typealias CachedLayer = EngineCachedLayer
