//
//  ModelConfig.swift
//  DynaMoE
//
//  Created by Derek Parris on 8/25/26.
//

import Foundation

public enum ModelArchitectureType: String, CaseIterable, Identifiable, Codable, Sendable {
    case qwen38FlashNext = "Hybrid GDN + QSA MoE (Qwen 3.8 Flash Next)"
    case hybridSsmMoe = "Hybrid SSM + MoE (Ornith 1.5 / Qwen 3.5 MoE)"
    case hybridSsmDense = "Hybrid SSM + Dense (Ornith 1.5 9B / Qwen 3.5 Dense)"
    case standardMoe = "Standard MoE (Qwen MoE / Mixtral)"
    case denseTransformer = "Dense Transformer (Qwen Dense / LLaMA / Mistral)"
    /// DeepSeek-V4.1-Flash: a 40-layer causal encoder/decoder stack whose
    /// attention is latent (MLA) with compressed sparse rows (CSA2), carrying
    /// n-gram Engram memory on two layers and a DSpark draft head. Its forward
    /// pass has its own runtime; see `DeepSeekV41/`.
    case deepSeekV41Flash = "CED + CSA2 MoE (DeepSeek V4.1 Flash)"
    /// Inkling 2 Mini: a 24-layer decoder executed as a fixed 48-visit loop,
    /// with relative-position attention (no RoPE), four short-convolution
    /// states per visit, block attention residuals and cross-pass message
    /// gates. Its forward pass has its own runtime; see `Inkling2/`.
    case inkling2Mini = "Loop + RelPos MoE (Inkling 2 Mini)"
    /// Mistral 5 Nano (NemoChonk): a 40-block wide-residual trunk whose mixers
    /// alternate Gated DeltaProduct linear attention with sparse full attention
    /// (DSA), carrying latent shortcut MoE blocks. Its forward pass has its own
    /// runtime; see `NemoChonk/`.
    case nemochonkNano = "Wide-Residual GDP + DSA MoE (Mistral 5 Nano)"

    public var id: String { rawValue }

    public var shortName: String {
        switch self {
        case .qwen38FlashNext: return "Qwen 3.8 Flash Next"
        case .hybridSsmMoe: return "Hybrid SSM + MoE"
        case .hybridSsmDense: return "Hybrid SSM + Dense"
        case .standardMoe: return "Standard MoE"
        case .denseTransformer: return "Dense Transformer"
        case .deepSeekV41Flash: return "DeepSeek V4.1 Flash"
        case .inkling2Mini: return "Inkling 2 Mini"
        case .nemochonkNano: return "Mistral 5 Nano"
        }
    }

    public var icon: String {
        switch self {
        case .qwen38FlashNext: return "bolt.horizontal.fill"
        case .hybridSsmMoe: return "cpu.fill"
        case .hybridSsmDense: return "cpu"
        case .standardMoe: return "square.grid.3x3.fill"
        case .denseTransformer: return "cube.fill"
        case .deepSeekV41Flash: return "brain.head.profile"
        case .inkling2Mini: return "arrow.trianglehead.2.clockwise.rotate.90"
        case .nemochonkNano: return "square.stack.3d.up.fill"
        }
    }

    public var isHybridSsm: Bool {
        return self == .qwen38FlashNext || self == .hybridSsmMoe || self == .hybridSsmDense
    }

    public var isQwen38: Bool {
        return self == .qwen38FlashNext
    }

    /// True for the DeepSeek V4.1 family, whose forward pass is served by the
    /// dedicated engine in `DeepSeekV41/` rather than the generic decode loop.
    public var isDeepSeekV41: Bool {
        return self == .deepSeekV41Flash
    }

    /// True for the Inkling 2 family, whose forward pass is served by the
    /// dedicated engine in `Inkling2/` rather than the generic decode loop.
    public var isInkling2: Bool {
        return self == .inkling2Mini
    }

    /// True for the Mistral 5 Nano (NemoChonk) family, whose forward pass is
    /// served by the dedicated engine in `NemoChonk/` rather than the generic
    /// decode loop.
    public var isNemoChonk: Bool {
        return self == .nemochonkNano
    }
}

public enum LayerAttentionType: String, Codable, Sendable {
    case linearAttention = "Linear Attention (GatedDeltaNet SSM)"
    case fullAttention = "Full Attention (GQA)"
}

public enum LayerMlpType: String, Codable, Sendable {
    case denseMlp = "Dense MLP (Single SwiGLU)"
    case moeExperts = "Sparse MoE (Routed + Shared Experts)"
}

public struct RopeScalingConfig: Codable, Sendable {
    public var ropeType: String?
    public var type: String?
    public var factor: Float?
    public var originalMaxPositionEmbeddings: Int?

    enum CodingKeys: String, CodingKey {
        case ropeType = "rope_type"
        case type
        case factor
        case originalMaxPositionEmbeddings = "original_max_position_embeddings"
    }
}

public struct RopeParametersConfig: Codable, Sendable {
    public var type: String?
    public var ropeTheta: Float?
    public var partialRotaryFactor: Float?
    public var mropeInterleaved: Bool?

    enum CodingKeys: String, CodingKey {
        case type
        case ropeTheta = "rope_theta"
        case partialRotaryFactor = "partial_rotary_factor"
        case mropeInterleaved = "mrope_interleaved"
    }
}

public struct SlidingAttentionRopeParameters: Codable, Sendable {
    public var fullAttention: RopeParametersConfig?
    public var slidingAttention: RopeParametersConfig?

    enum CodingKeys: String, CodingKey {
        case fullAttention = "full_attention"
        case slidingAttention = "sliding_attention"
    }
}

public struct TokenIdOrArray: Codable, Sendable {
    public var single: Int?
    public var array: [Int]?

    /// A memberwise init, for a config assembled in code rather than decoded
    /// (the NemoChonk `params.json` bridge). The synthesized one is lost once
    /// `init(from:)` is declared.
    public init(single: Int?, array: [Int]? = nil) {
        self.single = single
        self.array = array ?? single.map { [$0] }
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let singleVal = try? container.decode(Int.self) {
            self.single = singleVal
            self.array = [singleVal]
        } else if let arrayVal = try? container.decode([Int].self) {
            self.array = arrayVal
            self.single = arrayVal.first
        } else {
            self.single = nil
            self.array = nil
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        if let single = single {
            try container.encode(single)
        } else if let array = array {
            try container.encode(array)
        }
    }
}

public struct NestedTextConfig: Codable, Sendable {
    public var modelType: String?
    public var hiddenSize: Int?
    public var numHiddenLayers: Int?
    public var numAttentionHeads: Int?
    public var numKeyValueHeads: Int?
    public var headDim: Int?
    public var intermediateSize: Int?
    public var vocabSize: Int?
    public var numExperts: Int?
    public var numExpertsPerTok: Int?
    public var layerTypes: [String]?
    public var maxPositionEmbeddings: Int?
    /// Tokenizer-declared context length (`model_max_length`), which some
    /// checkpoints (Inkling 2 Mini) publish instead of `max_position_embeddings`.
    public var modelMaxLength: Int?
    public var rmsNormEps: Float?
    public var partialRotaryFactor: Float?
    public var ropeParameters: RopeParametersConfig?
    public var ropeScaling: RopeScalingConfig?
    public var ropeTheta: Float?
    public var numLoops: Int?
    public var eosTokenId: TokenIdOrArray?
    public var bosTokenId: TokenIdOrArray?
    public var tieWordEmbeddings: Bool?
    public var skipLoopFinalNorm: Bool?

    // Gemma 4 text config
    public var attentionKEqV: Bool?
    public var globalHeadDim: Int?
    public var numGlobalKeyValueHeads: Int?
    public var numKvSharedLayers: Int?
    public var hiddenActivation: String?
    public var enableMoeBlock: Bool?
    public var topKExperts: Int?
    public var finalLogitSoftcapping: Float?
    public var slidingWindow: Int?
    public var hiddenSizePerLayerInput: Int?
    public var useDoubleWideMlp: Bool?
    public var vocabSizePerLayerInput: Int?

    public var linearNumValueHeads: Int?
    public var linearNumKeyHeads: Int?
    public var linearValueHeadDim: Int?
    public var linearKeyHeadDim: Int?
    public var linearConvKernelDim: Int?
    public var moeIntermediateSize: Int?
    public var hcCount: Int?
    public var hcLowrank: Int?
    public var indexerNHeads: Int?
    public var indexerKvHeads: Int?
    public var indexerHeadDim: Int?
    public var attnOutputGate: Bool?
    public var outputGateType: String?
    public var routedScalingFactor: Double?
    public var nGroup: Int?
    public var topkGroup: Int?
    public var kdaLowerBound: Float?
    public var qLoraRank: Int?
    public var kvLoraRank: Int?
    public var qkRopeHeadDim: Int?
    public var qkNopeHeadDim: Int?
    public var vHeadDim: Int?
    public var moeSharedExpertIntermediateSize: Int?
    public var moeRouterEnableExpertBias: Bool?
    public var ropeInterleave: Bool?

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case intermediateSize = "intermediate_size"
        case vocabSize = "vocab_size"
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case layerTypes = "layer_types"
        case maxPositionEmbeddings = "max_position_embeddings"
        case modelMaxLength = "model_max_length"
        case rmsNormEps = "rms_norm_eps"
        case partialRotaryFactor = "partial_rotary_factor"
        case ropeParameters = "rope_parameters"
        case ropeScaling = "rope_scaling"
        case ropeTheta = "rope_theta"
        case numLoops = "num_loops"
        case eosTokenId = "eos_token_id"
        case bosTokenId = "bos_token_id"
        case tieWordEmbeddings = "tie_word_embeddings"
        case skipLoopFinalNorm = "skip_loop_final_norm"
        case attentionKEqV = "attention_k_eq_v"
        case globalHeadDim = "global_head_dim"
        case numGlobalKeyValueHeads = "num_global_key_value_heads"
        case numKvSharedLayers = "num_kv_shared_layers"
        case hiddenActivation = "hidden_activation"
        case enableMoeBlock = "enable_moe_block"
        case topKExperts = "top_k_experts"
        case finalLogitSoftcapping = "final_logit_softcapping"
        case slidingWindow = "sliding_window"
        case hiddenSizePerLayerInput = "hidden_size_per_layer_input"
        case useDoubleWideMlp = "use_double_wide_mlp"
        case vocabSizePerLayerInput = "vocab_size_per_layer_input"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case moeIntermediateSize = "moe_intermediate_size"
        case hcCount = "hc_count"
        case hcLowrank = "hc_lowrank"
        case indexerNHeads = "indexer_n_heads"
        case indexerKvHeads = "indexer_kv_heads"
        case indexerHeadDim = "indexer_head_dim"
        case attnOutputGate = "attn_output_gate"
        case outputGateType = "output_gate_type"
        case routedScalingFactor = "routed_scaling_factor"
        case nGroup = "n_group"
        case topkGroup = "topk_group"
        case kdaLowerBound = "kda_lower_bound"
        case qLoraRank = "q_lora_rank"
        case kvLoraRank = "kv_lora_rank"
        case qkRopeHeadDim = "qk_rope_head_dim"
        case qkNopeHeadDim = "qk_nope_head_dim"
        case vHeadDim = "v_head_dim"
        case moeSharedExpertIntermediateSize = "moe_shared_expert_intermediate_size"
        case moeRouterEnableExpertBias = "moe_router_enable_expert_bias"
        case ropeInterleave = "rope_interleave"
    }
}

public struct ModelConfig: Codable, Sendable {
    public var architectures: [String]?
    public var modelType: String?
    public var hiddenSize: Int?
    public var numHiddenLayers: Int?
    public var numAttentionHeads: Int?
    public var numKeyValueHeads: Int?
    public var headDim: Int?
    public var intermediateSize: Int?
    public var vocabSize: Int?
    public var numExperts: Int?
    public var numExpertsPerTok: Int?
    public var topKExperts: Int?
    public var layerTypes: [String]?
    public var maxPositionEmbeddings: Int?
    /// Tokenizer-declared context length (`model_max_length`), which some
    /// checkpoints (Inkling 2 Mini) publish instead of `max_position_embeddings`.
    public var modelMaxLength: Int?
    public var rmsNormEps: Float?
    public var partialRotaryFactor: Float?
    public var ropeParameters: RopeParametersConfig?
    public var ropeScaling: RopeScalingConfig?
    public var ropeTheta: Float?
    public var numLoops: Int?
    public var eosTokenId: TokenIdOrArray?
    public var bosTokenId: TokenIdOrArray?
    public var tieWordEmbeddings: Bool?
    public var skipLoopFinalNorm: Bool?
    public var linearNumValueHeads: Int?
    public var linearNumKeyHeads: Int?
    public var linearValueHeadDim: Int?
    public var linearKeyHeadDim: Int?
    public var linearConvKernelDim: Int?
    public var moeIntermediateSize: Int?
    public var hcCount: Int?
    public var hcLowrank: Int?
    public var indexerNHeads: Int?
    public var indexerKvHeads: Int?
    public var indexerHeadDim: Int?
    public var attnOutputGate: Bool?
    public var outputGateType: String?
    public var routedScalingFactor: Double?
    public var nGroup: Int?
    public var topkGroup: Int?
    public var kdaLowerBound: Float?
    public var qLoraRank: Int?
    public var kvLoraRank: Int?
    public var qkRopeHeadDim: Int?
    public var qkNopeHeadDim: Int?
    public var vHeadDim: Int?
    public var moeSharedExpertIntermediateSize: Int?
    public var moeRouterEnableExpertBias: Bool?
    public var ropeInterleave: Bool?
    public var slidingWindow: Int?
    public var headwiseAttnOutputGate: Bool?
    public var gateAttnActMode: String?
    public var attentionKEqV: Bool?
    public var globalHeadDim: Int?
    public var numGlobalKeyValueHeads: Int?
    public var hiddenActivation: String?
    public var enableMoeBlock: Bool?
    public var finalLogitSoftcapping: Float?
    public var textConfig: NestedTextConfig?

    /// Per-layer-type RoPE parameters for hybrid sliding/full attention models (e.g. Spark 2.5).
    /// NOT decoded via CodingKeys — populated manually in `load(fromFilePath:)` because the
    /// top-level "rope_parameters" key may either be a flat object or a per-type dictionary.
    public var ropeParametersByLayerType: SlidingAttentionRopeParameters?
    /// Set by `nemoChonkBridge` to `params.json`'s own `max_position_embeddings`
    /// before it overwrites `maxPositionEmbeddings` with the policy ceiling.
    /// Not decoded from `config.json` (never in `CodingKeys`).
    public var bridgeDeclaredMaxPositionEmbeddings: Int?

    enum CodingKeys: String, CodingKey {
        case architectures
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case intermediateSize = "intermediate_size"
        case vocabSize = "vocab_size"
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case topKExperts = "top_k_experts"
        case layerTypes = "layer_types"
        case maxPositionEmbeddings = "max_position_embeddings"
        case modelMaxLength = "model_max_length"
        case rmsNormEps = "rms_norm_eps"
        case partialRotaryFactor = "partial_rotary_factor"
        case ropeParameters = "rope_parameters"
        case ropeScaling = "rope_scaling"
        case ropeTheta = "rope_theta"
        case numLoops = "num_loops"
        case eosTokenId = "eos_token_id"
        case bosTokenId = "bos_token_id"
        case tieWordEmbeddings = "tie_word_embeddings"
        case skipLoopFinalNorm = "skip_loop_final_norm"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case moeIntermediateSize = "moe_intermediate_size"
        case hcCount = "hc_count"
        case hcLowrank = "hc_lowrank"
        case indexerNHeads = "indexer_n_heads"
        case indexerKvHeads = "indexer_kv_heads"
        case indexerHeadDim = "indexer_head_dim"
        case attnOutputGate = "attn_output_gate"
        case outputGateType = "output_gate_type"
        case routedScalingFactor = "routed_scaling_factor"
        case nGroup = "n_group"
        case topkGroup = "topk_group"
        case kdaLowerBound = "kda_lower_bound"
        case qLoraRank = "q_lora_rank"
        case kvLoraRank = "kv_lora_rank"
        case qkRopeHeadDim = "qk_rope_head_dim"
        case qkNopeHeadDim = "qk_nope_head_dim"
        case vHeadDim = "v_head_dim"
        case moeSharedExpertIntermediateSize = "moe_shared_expert_intermediate_size"
        case moeRouterEnableExpertBias = "moe_router_enable_expert_bias"
        case ropeInterleave = "rope_interleave"
        case slidingWindow = "sliding_window"
        case headwiseAttnOutputGate = "headwise_attn_output_gate"
        case gateAttnActMode = "gate_attn_act_mode"
        case attentionKEqV = "attention_k_eq_v"
        case globalHeadDim = "global_head_dim"
        case numGlobalKeyValueHeads = "num_global_key_value_heads"
        case hiddenActivation = "hidden_activation"
        case enableMoeBlock = "enable_moe_block"
        case finalLogitSoftcapping = "final_logit_softcapping"
        case textConfig = "text_config"
    }

    // Resolved Properties (handling text_config fallback)
    public var effectiveHiddenSize: Int {
        return textConfig?.hiddenSize ?? hiddenSize ?? 2048
    }

    public var effectiveNumHiddenLayers: Int {
        return textConfig?.numHiddenLayers ?? numHiddenLayers ?? 40
    }

    public var effectiveNumAttentionHeads: Int {
        return textConfig?.numAttentionHeads ?? numAttentionHeads ?? 16
    }

    public var effectiveNumKeyValueHeads: Int {
        return textConfig?.numKeyValueHeads ?? numKeyValueHeads ?? 2
    }

    public var effectiveHeadDim: Int {
        if let h = textConfig?.headDim ?? headDim {
            return h
        }
        let heads = effectiveNumAttentionHeads
        return heads > 0 ? (effectiveHiddenSize / heads) : 128
    }

    public var effectiveNumLoops: Int {
        return textConfig?.numLoops ?? numLoops ?? 1
    }

    public var effectiveVocabSize: Int {
        return textConfig?.vocabSize ?? vocabSize ?? 248320
    }

    public var effectiveNumExperts: Int {
        return textConfig?.numExperts ?? numExperts ?? 0
    }

    public var isMoE: Bool {
        return effectiveNumExperts > 0
    }

    public var effectiveNumExpertsPerTok: Int {
        if let topK = textConfig?.numExpertsPerTok ?? numExpertsPerTok {
            return topK
        }
        if let topK = textConfig?.topKExperts ?? topKExperts {
            return topK
        }
        if effectiveNumExperts >= 512 {
            return 10
        }
        return effectiveNumExperts > 0 ? 8 : 0
    }

    public var effectiveRmsNormEps: Float {
        return textConfig?.rmsNormEps ?? rmsNormEps ?? 1e-6
    }

    public nonisolated var effectiveMaxPositionEmbeddings: Int {
        return textConfig?.maxPositionEmbeddings ?? maxPositionEmbeddings ?? 262144
    }

    /// The `max_position_embeddings` the checkpoint actually DECLARES, or nil.
    ///
    /// `effectiveMaxPositionEmbeddings` above substitutes 262,144 when the file
    /// says nothing, which is the right answer for a display or an advertised
    /// capability and the wrong one for a KV CACHE POLICY: a window nobody
    /// declared must not be read as a 262k-token claim, or the policy silently
    /// provisions against a number the checkpoint never made. Kept separate so
    /// the two questions cannot be confused again.
    nonisolated public var declaredMaxPositionEmbeddings: Int? {
        // `max_position_embeddings` ONLY: `model_max_length` is a TOKENIZER
        // field (often 1,000,000+ or a chat-template default), and treating it
        // as the checkpoint's declared position window made Settings say
        // "This checkpoint declares X positions" and raised `policyMaxRows`
        // above 32,768 for non-Inkling models that never declared X. Inkling 2
        // reads `model_max_length` through its own `Inkling2Config.maxPositionEmbeddings`.
        let declared = textConfig?.maxPositionEmbeddings ?? maxPositionEmbeddings
        guard let declared, declared > 0 else { return nil }
        return declared
    }

    /// The window the checkpoint's own file declared before any bridge
    /// rewrote `max_position_embeddings` to a policy ceiling.
    ///
    /// `ModelConfig.nemoChonkBridge` publishes the 262,144 policy ceiling as
    /// `max_position_embeddings` so the slider and policy read one number, and
    /// keeps `params.json`'s real declaration (1,048,576) here. Settings'
    /// `localCeilingBasis` reads THIS so it says `.policyMaximum(declared:
    /// 1_048_576)` rather than pretending the checkpoint declared 262,144.
    nonisolated public var checkpointDeclaredMaxPositionEmbeddings: Int? {
        if let bridgeDeclaredMaxPositionEmbeddings,
           bridgeDeclaredMaxPositionEmbeddings > 0 {
            return bridgeDeclaredMaxPositionEmbeddings
        }
        return declaredMaxPositionEmbeddings
    }

    public var effectiveRopeTheta: Float {
        if let t = textConfig?.ropeParameters?.ropeTheta { return t }
        if let t = ropeParameters?.ropeTheta { return t }
        if let t = textConfig?.ropeTheta ?? ropeTheta { return t }
        return 10000000.0
    }

    public var effectiveEosTokenId: Int {
        if isLingModel { return 156895 }
        return textConfig?.eosTokenId?.single ?? eosTokenId?.single ?? 248044
    }

    public var effectiveEosTokenIds: [Int] {
        if isLingModel { return [156895, 156892] }
        if let textArray = textConfig?.eosTokenId?.array, !textArray.isEmpty {
            return textArray
        }
        if let topArray = eosTokenId?.array, !topArray.isEmpty {
            return topArray
        }
        // A single declared EOS is a stop id in its own right. Without this the
        // fallback below answers the DEFAULT family's pair, so a checkpoint whose
        // `eos_token_id` is one number (Nanbeige 4.3: 166101) never had its stop
        // token injected as a candidate and could only stop when it happened to
        // rank inside top-K.
        if let declared = (textConfig?.eosTokenId?.single ?? eosTokenId?.single) {
            return [declared]
        }
        return [248044, 248046]
    }

    public var effectiveRotaryDim: Int {
        let headDim = effectiveHeadDim
        if let factor = textConfig?.partialRotaryFactor ?? partialRotaryFactor ?? textConfig?.ropeParameters?.partialRotaryFactor ?? ropeParameters?.partialRotaryFactor {
            return max(32, Int(Float(headDim > 0 ? headDim : 128) * factor))
        }
        if textConfig != nil || (modelType ?? "").contains("qwen") || (modelType ?? "").contains("ornith") {
            return max(32, Int(Float(headDim > 0 ? headDim : 256) * 0.25))
        }
        return headDim
    }

    public var effectiveLinearNumValueHeads: Int {
        return textConfig?.linearNumValueHeads ?? linearNumValueHeads ?? 48
    }

    public var effectiveLinearNumKeyHeads: Int {
        return textConfig?.linearNumKeyHeads ?? linearNumKeyHeads ?? 16
    }

    public var effectiveLinearValueHeadDim: Int {
        return textConfig?.linearValueHeadDim ?? linearValueHeadDim ?? 128
    }

    public var effectiveLinearKeyHeadDim: Int {
        return textConfig?.linearKeyHeadDim ?? linearKeyHeadDim ?? 128
    }

    public var effectiveMoeIntermediateSize: Int {
        return textConfig?.moeIntermediateSize ?? moeIntermediateSize ?? 640
    }

    /// Dense MLP intermediate width (Gemma 4 keeps it in the nested text_config).
    public var effectiveIntermediateSize: Int {
        return textConfig?.intermediateSize ?? intermediateSize ?? 0
    }

    public var effectiveHcCount: Int {
        return textConfig?.hcCount ?? hcCount ?? 4
    }

    public var effectiveHcLowrank: Int {
        return textConfig?.hcLowrank ?? hcLowrank ?? 320
    }

    public var effectiveLayerTypesStrings: [String]? {
        return textConfig?.layerTypes ?? layerTypes
    }

    /// Whether full attention layers use Gated Attention (with sigmoid output gate)
    public var effectiveAttnOutputGate: Bool {
        let arch = resolveArchitectureType(summary: nil)
        return textConfig?.attnOutputGate ?? attnOutputGate ?? (arch.isQwen38 || arch.isHybridSsm)
    }

    /// Output gate activation type for Gated DeltaNet / linear recurrence (default: "silu")
    public var effectiveOutputGateType: String {
        return textConfig?.outputGateType ?? outputGateType ?? "silu"
    }

    public var effectiveRoutedScalingFactor: Double {
        return textConfig?.routedScalingFactor ?? routedScalingFactor ?? 2.5
    }

    public var effectiveNGroup: Int {
        return textConfig?.nGroup ?? nGroup ?? 8
    }

    public var effectiveTopkGroup: Int {
        return textConfig?.topkGroup ?? topkGroup ?? 4
    }

    public var effectiveKdaLowerBound: Float {
        return textConfig?.kdaLowerBound ?? kdaLowerBound ?? -5.0
    }

    public var effectiveQLoraRank: Int {
        return textConfig?.qLoraRank ?? qLoraRank ?? 256
    }

    public var effectiveKvLoraRank: Int {
        return textConfig?.kvLoraRank ?? kvLoraRank ?? 512
    }

    public var effectiveQkRopeHeadDim: Int {
        return textConfig?.qkRopeHeadDim ?? qkRopeHeadDim ?? 64
    }

    public var effectiveQkNopeHeadDim: Int {
        return textConfig?.qkNopeHeadDim ?? qkNopeHeadDim ?? 128
    }

    public var effectiveVHeadDim: Int {
        return textConfig?.vHeadDim ?? vHeadDim ?? 128
    }

    public var effectiveMoeSharedExpertIntermediateSize: Int {
        return textConfig?.moeSharedExpertIntermediateSize ?? moeSharedExpertIntermediateSize ?? 512
    }

    public var effectiveMoeRouterEnableExpertBias: Bool {
        return textConfig?.moeRouterEnableExpertBias ?? moeRouterEnableExpertBias ?? false
    }

    public var effectiveRopeInterleave: Bool {
        return textConfig?.ropeInterleave ?? ropeInterleave ?? false
    }

    /// Ling, and the Bailing lineage it descends from.
    ///
    /// The match is a SUBSTRING because Ling's own checkpoints spell the family
    /// inside longer names, and that is also why Inkling 2 has to be excluded by
    /// NAME rather than by shape: its `model_type` is `inkling2_loop`, which
    /// contains "ling", so this predicate claimed a checkpoint with its own
    /// renderer, its own executor and its own markers. The symptom was silent
    /// and two-fold: `assistantTurnCloseTag` answered `<|role_end|>` for a family
    /// that never emits it (which cost a resumed API conversation every token of
    /// its predecessor's answer), and every family branch ordered AFTER this
    /// predicate was unreachable for Inkling. Mutual exclusivity is the
    /// invariant; a family whose name is a substring of another needs the
    /// narrower identity asked first.
    public nonisolated var isLingModel: Bool {
        Self.isLingIdentity(
            modelType: modelType, textModelType: textConfig?.modelType,
            architectures: architectures
        )
    }

    nonisolated static func isLingIdentity(
        modelType: String?, textModelType: String?, architectures: [String]?
    ) -> Bool {
        if isInkling2Identity(
            modelType: modelType, textModelType: textModelType,
            architectures: architectures
        ) {
            return false
        }
        let rawType = (modelType ?? "").lowercased()
        let archs = architectures?.map { $0.lowercased() } ?? []
        return rawType.contains("bailing") || rawType.contains("ling") || archs.contains(where: { $0.contains("bailing") || $0.contains("ling") })
    }

    public nonisolated var isSparkModel: Bool {
        Self.isSparkModel(modelType: modelType, architectures: architectures)
    }

    /// Family check shared by the decoded config and the file-only capability
    /// probe, so both agree on what counts as Spark.
    nonisolated public static func isSparkModel(modelType: String?, architectures: [String]?) -> Bool {
        let rawType = (modelType ?? "").lowercased()
        let archs = architectures?.map { $0.lowercased() } ?? []
        return rawType.contains("spark") || archs.contains(where: { $0.contains("spark") })
    }

    /// Gemma 4 (multimodal wrapper with a nested `gemma4_text` decoder). The text
    /// decoder is a hybrid sliding/global attention MoE whose tensor names live
    /// under `model.language_model.*`.
    public nonisolated var isGemma4Model: Bool {
        Self.isGemma4Identity(
            modelType: modelType, textModelType: textConfig?.modelType,
            architectures: architectures
        )
    }

    nonisolated static func isGemma4Identity(
        modelType: String?, textModelType: String?, architectures: [String]?
    ) -> Bool {
        let rawType = (modelType ?? "").lowercased()
        let textType = (textModelType ?? "").lowercased()
        let archs = architectures?.map { $0.lowercased() } ?? []
        return rawType.contains("gemma4") || textType.contains("gemma4") ||
               archs.contains(where: { $0.contains("gemma4") })
    }

    /// DeepSeek V4.1 (CED + CSA2). Detected from the config's `model_type`
    /// (`deepseek_v41`) or its architecture class, wherever the checkpoint puts
    /// it: the multimodal wrapper nests the text tower under `text_config`.
    public nonisolated var isDeepSeekV41Model: Bool {
        Self.isDeepSeekV41Identity(
            modelType: modelType, textModelType: textConfig?.modelType,
            architectures: architectures
        )
    }

    nonisolated static func isDeepSeekV41Identity(
        modelType: String?, textModelType: String?, architectures: [String]?
    ) -> Bool {
        let rawType = (modelType ?? "").lowercased()
        let textType = (textModelType ?? "").lowercased()
        let archs = architectures?.map { $0.lowercased() } ?? []
        return rawType.contains("deepseek_v41") || rawType.contains("deepseek_v4.1")
            || textType.contains("deepseek_v41")
            || archs.contains(where: { $0.contains("deepseekv41") })
    }

    /// Inkling 2 Mini (`inkling2_loop`). Detected from the config's own
    /// `model_type` or its architecture class, at the root or under
    /// `text_config` -- the reference nests the text tower there.
    public nonisolated var isInkling2Model: Bool {
        Self.isInkling2Identity(
            modelType: modelType,
            textModelType: textConfig?.modelType,
            architectures: architectures
        )
    }

    /// Mistral 5 Nano (NemoChonk). This family ships NO `config.json`: its
    /// snapshot carries `params.json`, so identity comes from the bridge
    /// (`nemoChonkBridge`) or from the directory probe, never from a
    /// `model_type` string.
    public nonisolated var isNemoChonkModel: Bool {
        Self.isNemoChonkIdentity(
            modelType: modelType,
            architectures: architectures
        )
    }

    /// The name-based half of NemoChonk identity, shared by the bridged config,
    /// the file-only probe and discovery so all three agree.
    ///
    /// The bridge sets `model_type: "mistral_large5"` and
    /// `architectures: ["MistralLarge5ForConditionalGeneration"]`, which is
    /// what the reference's `params.json` → HF config conversion produces.
    nonisolated public static func isNemoChonkIdentity(
        modelType: String?,
        architectures: [String]?
    ) -> Bool {
        let type = (modelType ?? "").lowercased()
        if type.contains("mistral_large5") || type.contains("mistral5") || type.contains("nemochonk") {
            return true
        }
        return (architectures ?? []).contains {
            let lower = $0.lowercased()
            return lower.contains("mistrallarge5") || lower.contains("nemochonk")
        }
    }

    /// The name-based half of Inkling identity, shared by the decoded config,
    /// the file-only probe and discovery so all three agree.
    nonisolated public static func isInkling2Identity(
        modelType: String?,
        textModelType: String?,
        architectures: [String]?
    ) -> Bool {
        let types = [modelType, textModelType].compactMap { $0?.lowercased() }
        if types.contains(where: { $0.hasPrefix("inkling2") || $0.hasPrefix("inkling_2") }) {
            return true
        }
        return (architectures ?? []).contains {
            let lower = $0.lowercased()
            return lower.contains("inkling2") || lower.contains("inkling_2")
        }
    }

    /// Nanbeige 4.3 (33B dense). The checkpoint declares
    /// `architectures: ["LlamaForCausalLM"]` and `model_type: "llama"`, so the
    /// name says nothing about the family and identity has to come from the
    /// checkpoint's own shape. No forward-pass branch depends on this flag: a
    /// plain Llama already runs on the generic dense path. What it selects is
    /// the family's chat-template deltas (`<tool_response>` tool turns), its EOS
    /// pair, and the display / profile / documentation entries.
    public var isNanbeige43Model: Bool {
        Self.isNanbeige43Shape(
            modelType: modelType,
            architectures: architectures,
            vocabSize: effectiveVocabSize,
            hiddenSize: effectiveHiddenSize,
            layerCount: effectiveNumHiddenLayers
        )
    }

    /// The structural fingerprint, shared by the decoded config, the file-only
    /// probe and the directory scanner so all three agree on what counts as
    /// Nanbeige 4.3. Requires Llama typing (this family ships no marker of its
    /// own) AND one of the checkpoint's two discriminators: the 166,912-row
    /// vocabulary, or the 7168-wide / 52-layer stack.
    nonisolated public static func isNanbeige43Shape(
        modelType: String?,
        architectures: [String]?,
        vocabSize: Int?,
        hiddenSize: Int?,
        layerCount: Int?
    ) -> Bool {
        let rawType = (modelType ?? "").lowercased()
        let archs = architectures?.map { $0.lowercased() } ?? []
        guard rawType.contains("llama") || archs.contains(where: { $0.contains("llamaforcausallm") }) else {
            return false
        }
        if vocabSize == 166912 { return true }
        return hiddenSize == 7168 && layerCount == 52
    }

    /// File-only probe for call sites that run before a `ModelConfig` exists
    /// (`LocalModelManager` scanning, `supportsThinking`). Reads the snapshot's
    /// own `config.json`, so a renamed copy of the checkpoint is still
    /// recognized; the path also matches Nanbeige's repository and snapshot
    /// names, which is what a partially written snapshot has to fall back on.
    nonisolated public static func isNanbeige43Directory(_ directory: URL) -> Bool {
        // Letters and digits only, so `Nanbeige4.3`, `Nanbeige-4.3` and
        // `Nanbeige 4.3` all normalize to the same key. The earlier form stripped
        // only spaces, which made the arm miss every dashed spelling and match a
        // hub REPOSITORY directory (`models--Nanbeige--Nanbeige4.3-33B`) only by
        // accident of its own separators.
        //
        // This arm is a convenience for a local directory whose config.json has
        // been stripped or replaced; the shape check below is what actually
        // decides a checkpoint, which is what keeps a renamed copy recognised.
        let path = directory.path.lowercased().filter { $0.isLetter || $0.isNumber }
        if path.contains("nanbeige4.3") || path.contains("nanbeige43") {
            return true
        }
        let configUrl = directory.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: configUrl),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return false
        }
        return isNanbeige43Shape(
            modelType: json["model_type"] as? String,
            architectures: json["architectures"] as? [String],
            vocabSize: json["vocab_size"] as? Int,
            hiddenSize: json["hidden_size"] as? Int,
            layerCount: json["num_hidden_layers"] as? Int
        )
    }

    /// `isNanbeige43Directory` with the config read memoized, for callers on a
    /// per-turn path (prompt assembly). An empty or missing path is a cheap no.
    nonisolated public static func isNanbeige43Snapshot(_ modelPath: String?) -> Bool {
        guard let modelPath, !modelPath.isEmpty else { return false }
        let key = modelPath as NSString
        let directory = URL(fileURLWithPath: modelPath)
        // The SAME rule as `supportsVision`: a yes is kept (the checkpoint's own
        // shape does not change under it), a no is re-decided when the
        // directory's modification stamp moves. Caching a bare no, as this did,
        // meant a download that finished while the app was open was never
        // recognised, which is the exact failure mode `supportsVision` guards against.
        let stamp = snapshotStamp(directory)
        if let cached = nanbeige43Cache.object(forKey: key) as? StampedSupportBox,
           cached.supported || (cached.stamp != nil && cached.stamp == stamp) {
            return cached.supported
        }
        let isNanbeige43 = FileManager.default.fileExists(atPath: directory.path)
            && isNanbeige43Directory(directory)
        nanbeige43Cache.setObject(
            StampedSupportBox(supported: isNanbeige43, stamp: isNanbeige43 ? nil : stamp),
            forKey: key
        )
        return isNanbeige43
    }

    /// Scan-time detection runs off the main actor, so the shared cache must be
    /// safe across threads; `NSCache` is.
    nonisolated(unsafe) private static let nanbeige43Cache = NSCache<NSString, NSObject>()

    /// Global-attention layers reuse the key projection as the value projection
    /// (`attention_k_eq_v`), and use `global_head_dim` with a reduced KV head count.
    public var effectiveAttentionKEqV: Bool {
        return textConfig?.attentionKEqV ?? attentionKEqV ?? false
    }

    public var effectiveGlobalHeadDim: Int {
        return textConfig?.globalHeadDim ?? globalHeadDim ?? 0
    }

    public var effectiveNumGlobalKeyValueHeads: Int {
        return textConfig?.numGlobalKeyValueHeads ?? numGlobalKeyValueHeads ?? 0
    }

    /// Hidden activation function name (e.g. "gelu_pytorch_tanh", "silu").
    public var effectiveHiddenActivation: String {
        return textConfig?.hiddenActivation ?? hiddenActivation ?? "silu"
    }

    public var isGeluActivation: Bool {
        return effectiveHiddenActivation.lowercased().contains("gelu")
    }

    public var effectiveEnableMoeBlock: Bool {
        return textConfig?.enableMoeBlock ?? enableMoeBlock ?? false
    }

    /// Final logit soft-capping value (Gemma 2/3/4). Nil = disabled.
    public var effectiveFinalLogitSoftcapping: Float? {
        return textConfig?.finalLogitSoftcapping ?? finalLogitSoftcapping
    }

    /// Raw layer-type string for a layer index (e.g. "sliding_attention" / "full_attention")
    public func layerTypeString(at layerIndex: Int) -> String? {
        guard let types = effectiveLayerTypesStrings, layerIndex >= 0, layerIndex < types.count else { return nil }
        return types[layerIndex].lowercased()
    }

    /// Whether the layer at the given index uses a sliding attention window
    public func isSlidingAttentionLayer(at layerIndex: Int) -> Bool {
        return layerTypeString(at: layerIndex)?.contains("sliding") ?? false
    }

    /// Sliding window size (nil = full attention everywhere)
    public var effectiveSlidingWindow: Int? {
        return textConfig?.slidingWindow ?? slidingWindow
    }

    /// Resolves the RoPE theta for a specific layer, honoring per-layer-type
    /// rope_parameters (Spark 2.5 hybrid: full_attention theta=5e6, sliding theta=1e4)
    public func effectiveRopeTheta(layerIndex: Int) -> Float {
        let lt = layerTypeString(at: layerIndex)
        if let params = ropeParametersByLayerType {
            if (lt?.contains("sliding") ?? false) {
                if let theta = params.slidingAttention?.ropeTheta { return theta }
            } else if let theta = params.fullAttention?.ropeTheta {
                return theta
            }
        }
        return effectiveRopeTheta
    }

    /// Resolves the rotary dimension for a specific layer, honoring per-layer-type
    /// partial_rotary_factor (Spark 2.5: full=0.25, sliding=1.0)
    public func effectiveRotaryDim(layerIndex: Int, headDim: Int) -> Int {
        let hd = headDim > 0 ? headDim : 128
        let lt = layerTypeString(at: layerIndex)
        // Gemma 4: sliding layers use full rotary over head_dim (theta 1e4);
        // global layers use proportional RoPE (p-RoPE) rotating only the first
        // partial_rotary_factor * global_head_dim dims (0.25 * 512 = 128).
        if isGemma4Model {
            if lt?.contains("sliding") ?? false { return hd }
            // Global layers use proportional RoPE. Honor the per-layer full-attention
            // factor first, then every config-level factor, before the 0.25 default, so a
            // config whose global factor differs is not run at the wrong rotary dimension.
            var gemmaFactor: Float? = nil
            if let params = ropeParametersByLayerType {
                gemmaFactor = params.fullAttention?.partialRotaryFactor
            }
            if gemmaFactor == nil {
                gemmaFactor = textConfig?.partialRotaryFactor ?? partialRotaryFactor ?? textConfig?.ropeParameters?.partialRotaryFactor ?? ropeParameters?.partialRotaryFactor
            }
            return max(32, Int(Float(hd) * (gemmaFactor ?? 0.25)))
        }
        var factor: Float? = nil
        if let params = ropeParametersByLayerType {
            if (lt?.contains("sliding") ?? false) {
                factor = params.slidingAttention?.partialRotaryFactor
            } else {
                factor = params.fullAttention?.partialRotaryFactor
            }
        }
        if factor == nil {
            factor = textConfig?.partialRotaryFactor ?? partialRotaryFactor ?? textConfig?.ropeParameters?.partialRotaryFactor ?? ropeParameters?.partialRotaryFactor
        }
        if let f = factor {
            return max(32, Int(Float(hd) * f))
        }
        if textConfig != nil || (modelType ?? "").contains("qwen") || (modelType ?? "").contains("ornith") {
            return max(32, Int(Float(hd) * 0.25))
        }
        return hd
    }

    /// Whether full attention layers use Spark-style fused q_k_v_proj with a separate
    /// headwise output gate projection (g_proj) activated by sigmoid
    public var effectiveHeadwiseAttnOutputGate: Bool {
        return headwiseAttnOutputGate ?? (isSparkModel && effectiveNumExperts == 0)
    }

    public var hasLinearRecurrence: Bool {
        if isLingModel { return true }
        let rawType = (modelType ?? "").lowercased()
        let archs = architectures?.map { $0.lowercased() } ?? []
        return rawType.contains("qwen3_5") || rawType.contains("ornith") || rawType.contains("deltanet") || rawType.contains("mamba") || archs.contains(where: { $0.contains("qwen3_5") || $0.contains("deltanet") || $0.contains("ornith") })
    }

    /// Auto-detect the architecture type from config and topology summary
    public func resolveArchitectureType(summary: ModelSummary?) -> ModelArchitectureType {
        let rawType = (modelType ?? (textConfig != nil ? "qwen3_5_moe" : "")).lowercased()
        let archs = architectures?.map { $0.lowercased() } ?? []

        // The dedicated-runtime families are checked first: neither may fall
        // through to the MoE topology rules below, which would classify their
        // experts as Qwen 3.8 Flash Next or Standard MoE and run the wrong
        // forward pass. Inkling is checked before DeepSeek because its
        // `model_type` is unique while DeepSeek's rule also matches a nested
        // text tower by substring.
        if isInkling2Model {
            return .inkling2Mini
        }
        if isDeepSeekV41Model {
            return .deepSeekV41Flash
        }
        // NemoChonk is checked BEFORE the Qwen 3.8 rule below: that rule
        // classifies any checkpoint with `maxExpertId >= 500` as Qwen 3.8 Flash
        // Next, and this family has 512 routed experts. Without this arm the
        // model row would name the wrong architecture and the generic decode
        // loop would try to bind tensors it cannot.
        if isNemoChonkModel {
            return .nemochonkNano
        }

        let isQwen38Model = rawType.contains("qwen3_8") || rawType.contains("qwen38") || rawType.contains("flash_next") || rawType.contains("qwen4") || archs.contains(where: { $0.contains("qwen3_8") || $0.contains("flash_next") || $0.contains("qwen4") }) || effectiveNumExperts >= 512 || (summary != nil && summary!.maxExpertId >= 500)
        if isQwen38Model {
            return .qwen38FlashNext
        }

        let isSsmModel = rawType.contains("qwen3_5") || rawType.contains("ornith") || rawType.contains("deltanet") || rawType.contains("mamba") || rawType.contains("bailing") || rawType.contains("ling") || archs.contains(where: { $0.contains("qwen3_5") || $0.contains("deltanet") || $0.contains("ornith") || $0.contains("bailing") || $0.contains("ling") })
        let hasMoEExperts = effectiveNumExperts > 1 || (summary != nil && summary!.maxExpertId > 0)

        if isSsmModel && hasMoEExperts {
            return .hybridSsmMoe
        } else if isSsmModel {
            return .hybridSsmDense
        } else if hasMoEExperts {
            return .standardMoe
        } else {
            return .denseTransformer
        }
    }

    /// Resolves per-layer attention type (linear vs full attention)
    public func resolveLayerAttentionTypes(totalLayers: Int) -> [LayerAttentionType] {
        if let types = effectiveLayerTypesStrings, !types.isEmpty {
            return (0..<totalLayers).map { l in
                if l < types.count {
                    let str = types[l].lowercased()
                    if str.contains("linear") { return .linearAttention }
                    // NOTE: "sliding_attention" (Spark 2.5 / Gemma-style hybrid) is REAL full attention
                    // with a window mask — it must map to .fullAttention. "attention" does NOT contain
                    // the substring "attn", so match on "attention"/"sliding" too, otherwise these
                    // layers fall through to the l % 4 default and get misclassified as linear
                    // attention, which routes the engine down the GDN state path and destroys output.
                    if str.contains("full") || str.contains("sliding") || str.contains("attn") || str.contains("attention") { return .fullAttention }
                }
                return (l % 4 == 3) ? .fullAttention : .linearAttention
            }
        }

        // Default Hybrid pattern for Ornith / Qwen 3.5: every 4th layer is full attention (3, 7, 11, ...)
        let arch = resolveArchitectureType(summary: nil)
        if arch.isHybridSsm {
            return (0..<totalLayers).map { ($0 % 4 == 3) ? .fullAttention : .linearAttention }
        } else {
            return Array(repeating: .fullAttention, count: totalLayers)
        }
    }

    // Static Loaders
    public static func load(from directoryUrl: URL) -> ModelConfig? {
        let configUrl = directoryUrl.appendingPathComponent("config.json")
        if FileManager.default.fileExists(atPath: configUrl.path) {
            return load(fromFilePath: configUrl.path)
        }
        // Mistral 5 Nano (NemoChonk) ships NO config.json: its snapshot carries
        // `params.json`. Every `modelConfig?.isX` gate in the app reads a
        // ModelConfig, so without this bridge the family is invisible to the
        // whole app -- the sidebar row, the prompt formatter, the server's
        // model gate, the vision flag. The bridge is deliberately MINIMAL: it
        // carries identity and the geometry the generic gates read, and the
        // family's own runtime decodes `params.json` through `NemoChonkConfig`.
        if let bridged = nemoChonkBridge(directoryUrl) {
            return bridged
        }
        return nil
    }

    /// A minimal `ModelConfig` for a Mistral 5 Nano snapshot, or nil when the
    /// directory is not one.
    ///
    /// `model_type` / `architectures` are the reference's own HF conversion
    /// names, so `isNemoChonkIdentity` answers true for the bridged config, the
    /// directory probe and discovery alike. `num_hidden_layers` is the BLOCK
    /// count (40), not the 72 sublayers: the generic code that reads it means
    /// "decoder blocks", and the sublayer indices are the family runtime's own
    /// business.
    nonisolated public static func nemoChonkBridge(_ directory: URL) -> ModelConfig? {
        let paramsUrl = directory.appendingPathComponent("params.json")
        guard let data = try? Data(contentsOf: paramsUrl),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              NemoChonkConfig.identifies(json) else {
            return nil
        }
        // A `params.json` this decoder REFUSES is logged by name rather than
        // swallowed: `try?` returned nil, so the app fell through to the
        // generic path and the operator saw "not a supported model" with no
        // reason. The bridge still answers nil (the family is not loadable),
        // but the refusal is said out loud.
        let config: NemoChonkConfig
        do {
            config = try NemoChonkConfig.decode(object: json)
        } catch {
            DiagLog.warning(
                "nemochonk.bridge",
                "params.json was refused: \(error)"
            )
            return nil
        }
        var bridged = ModelConfig()
        bridged.architectures = ["MistralLarge5ForConditionalGeneration"]
        bridged.modelType = "mistral_large5"
        bridged.hiddenSize = config.dim
        bridged.numHiddenLayers = config.numBlocks
        bridged.numAttentionHeads = config.nHeads
        bridged.numKeyValueHeads = config.nKVHeads
        bridged.headDim = config.headDim
        bridged.intermediateSize = config.hiddenDim
        bridged.vocabSize = config.vocabSize
        bridged.numExperts = config.moe.numExperts
        bridged.numExpertsPerTok = config.moe.numExpertsPerTok
        // The PROVISIONED ceiling, which is the checkpoint's declared window
        // through the policy's 262,144 absolute maximum and never below the
        // family's 32,768 floor -- NOT the 1,048,576 declaration verbatim.
        // `policyMaxRows` is the one clamp, so the Settings slider, the
        // `/v1/models` `context_length` and the prompt-fit refusal read the
        // same number, and the KV plan still decides what this machine
        // affords inside it (`NemoChonkMemoryPlan.affordableContextLength`).
        // A flat 32,768 here is what refused a 43,933-position prompt on a
        // 128 GB machine that could hold the whole window.
        bridged.maxPositionEmbeddings = NemoChonkContextBudget.policyCeilingRows(
            forDeclaredMaxPositionEmbeddings: config.maxPositionEmbeddings
        )
        bridged.bridgeDeclaredMaxPositionEmbeddings = config.maxPositionEmbeddings
        bridged.rmsNormEps = config.normEps
        bridged.ropeTheta = config.ropeTheta
        bridged.tieWordEmbeddings = config.tiedEmbeddings
        bridged.eosTokenId = TokenIdOrArray(single: 2)
        bridged.bosTokenId = TokenIdOrArray(single: 1)
        bridged.routedScalingFactor = Double(config.moe.routedScale)
        bridged.layerTypes = config.blocks.map { $0.isSparse ? "full_attention" : "linear_attention" }
        return bridged
    }

    public static func load(fromFilePath path: String) -> ModelConfig? {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)) else { return nil }
        let decoder = JSONDecoder()
        var config = try? decoder.decode(ModelConfig.self, from: data)

        // Manually decode the per-layer-type rope_parameters dictionary (Spark 2.5 hybrid):
        // the top-level "rope_parameters" key can be a nested {full_attention, sliding_attention}
        // object which the flat RopeParametersConfig decode silently drops. Gemma 4 nests it
        // one level deeper under "text_config".
        if let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            var ropeParams = json["rope_parameters"] as? [String: Any]
            if ropeParams == nil, let textCfg = json["text_config"] as? [String: Any] {
                ropeParams = textCfg["rope_parameters"] as? [String: Any]
            }
            if let ropeParams,
               let nested = try? JSONSerialization.data(withJSONObject: ropeParams),
               let byType = try? decoder.decode(SlidingAttentionRopeParameters.self, from: nested) {
                if byType.fullAttention != nil || byType.slidingAttention != nil {
                    config?.ropeParametersByLayerType = byType
                }
            }
        }

        return config
    }

    /// Whether the model architecture uses 0-mean unit-offset RMSNorm weights (output = x * (1 + weight))
    /// NOTE: Gemma models, Qwen 3.5 MoE / Ornith 35B models, and Qwen 4 / Next models (e.g. Qwen 3.8 Flash Next, qwen4_exp)
    /// initialize their attention and layer norms to 0-mean and use unit offset (x * (1 + w)).
    /// MLX-converted Ornith 1.5 9B and dense Qwen 3.5 use standard 1-mean weights and must NOT use unit offset.
    public var isRMSNormUnitOffset: Bool {
        let archs = architectures?.map { $0.lowercased() } ?? []
        let modelTypeName = (modelType ?? (textConfig != nil ? "qwen3_5_moe" : "")).lowercased()
        let isGemma = !isGemma4Model && (modelTypeName.contains("gemma") || archs.contains(where: { $0.contains("gemma") }))
        let isQwen4OrNext = modelTypeName.contains("qwen4") || modelTypeName.contains("next") ||
                            archs.contains(where: { $0.contains("qwen4") || $0.contains("next") || $0.contains("qwen4exp") })
        let isQwen35Moe = modelTypeName.contains("qwen3_5_moe") || archs.contains(where: { $0.contains("qwen3_5moe") || $0.contains("qwen3_5_moe") })
        let isOrnith35B = modelTypeName.contains("35b") || archs.contains(where: { $0.contains("35b") })
        let isOrnithOrQwen35Dense = (modelTypeName.contains("ornith") || modelTypeName.contains("qwen3_5") ||
                               archs.contains(where: { $0.contains("ornith") || $0.contains("qwen3_5") })) && !isQwen35Moe && !isOrnith35B
        return isGemma || isQwen35Moe || isOrnith35B || (isQwen4OrNext && !isOrnithOrQwen35Dense)
    }

    public static let userDefaultSystemPromptKey = "dynamoe_user_default_system_prompt"

    /// Whether the user has explicitly saved a default system prompt.
    ///
    /// Distinct from `getUserDefaultSystemPrompt()`'s fallback: that answers
    /// "You are a helpful AI assistant." when nothing was saved, which must NOT
    /// override the shipped profile prompts. Only an explicit save does.
    ///
    /// The public predicate for "was a default explicitly saved". The resolve
    /// path (`resolvedSystemPrompt`) and `profilePromptToStore` do not call it:
    /// they read `savedUserDefaultSystemPrompt` directly — the same helper this
    /// wraps — so the answer and the text cannot drift apart.
    public static func hasUserDefaultSystemPrompt(defaults: UserDefaults = .standard) -> Bool {
        savedUserDefaultSystemPrompt(defaults: defaults) != nil
    }

    /// Reads the saved user default system prompt from UserDefaults
    public static func getUserDefaultSystemPrompt(defaults: UserDefaults = .standard) -> String {
        savedUserDefaultSystemPrompt(defaults: defaults) ?? "You are a helpful AI assistant."
    }

    /// The saved user default, trimmed, or nil when nothing (or only
    /// whitespace) was saved. The ONE place the key is read and trimmed, so
    /// `hasUserDefaultSystemPrompt` and `getUserDefaultSystemPrompt` cannot
    /// drift apart.
    private static func savedUserDefaultSystemPrompt(defaults: UserDefaults) -> String? {
        let saved = defaults.string(forKey: userDefaultSystemPromptKey)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let saved, !saved.isEmpty else { return nil }
        return saved
    }

    /// Persists the user's default system prompt to UserDefaults
    public static func setUserDefaultSystemPrompt(_ prompt: String, defaults: UserDefaults = .standard) {
        defaults.set(prompt.trimmingCharacters(in: .whitespacesAndNewlines), forKey: userDefaultSystemPromptKey)
    }

    /// The system prompt a profile should actually apply to the live session.
    ///
    /// The "User Default System Prompt" (Settings ▸ Generation) is the persona
    /// for every conversation, but a profile carries its own `systemPrompt` and
    /// `applyProfile` writes that into the live session on every model switch,
    /// profile switch, session selection and launch. Every seeded profile stores
    /// the SHIPPED prompt, so without this resolution the saved user default was
    /// written to UserDefaults and then immediately overwritten by the profile's
    /// shipped text — "Save as Default" appeared to do nothing.
    ///
    /// Resolution: a profile whose `isSystemPromptCustomized` flag is set is a
    /// deliberate per-profile customization and wins. A profile on its shipped
    /// prompt defers to the user default when one has been explicitly saved
    /// (`savedUserDefaultSystemPrompt`, the read `hasUserDefaultSystemPrompt`
    /// wraps). With no saved default the shipped profile prompt is used
    /// unchanged, so the Coder/Assistant distinction is preserved for anyone
    /// who never saved one.
    ///
    /// The flag is STORED on the profile rather than re-derived by comparing
    /// `profilePrompt` against the current shipped text: a shipped prompt edited
    /// in a later release (the Qwen coder prompt, 478501a) would otherwise turn
    /// every existing profile still holding the old text into a "customization"
    /// and shadow the saved default — reintroducing this exact bug. The
    /// comparison is asked once, when the profile is saved or migrated
    /// (`isShippedProfilePrompt`), and the flag is authoritative afterwards.
    public static func resolvedSystemPrompt(
        profilePrompt: String,
        isCustomized: Bool,
        defaults: UserDefaults = .standard
    ) -> String {
        guard !isCustomized else { return profilePrompt }
        // One read of the key: the saved default when there is one, else the
        // profile's own prompt. `getUserDefaultSystemPrompt`'s fallback text is
        // deliberately not consulted here — it is not an explicit save.
        return savedUserDefaultSystemPrompt(defaults: defaults) ?? profilePrompt
    }

    /// The prompt this release ships for `type` on the model `modelName` /
    /// `modelPath` names.
    ///
    /// `modelPath` must be THAT model's own path (or nil): `defaultFor`'s cloud
    /// gate reads it, so a path belonging to a different model would answer for
    /// the wrong family.
    public static func shippedProfilePrompt(
        type: ModelProfileType,
        modelName: String? = nil,
        modelPath: String? = nil
    ) -> String {
        GenerationProfileSettings.defaultFor(
            type: type,
            modelName: modelName,
            modelPath: modelPath
        ).systemPrompt
    }

    /// Whether `prompt` is the shipped prompt for this profile's model and type.
    ///
    /// Asked when a profile is SAVED (the user's edit compared against the
    /// shipped text the editor shows) and when a pre-flag profile is migrated —
    /// never on the resolve path, which reads the stored
    /// `isSystemPromptCustomized` flag. That is what keeps a shipped prompt
    /// edited in a later release from turning every existing profile still
    /// holding the old text into a "customization".
    ///
    /// Both resolutions are compared: `getProfile` resolves a profile by name
    /// (no path), while `resetProfile` can store a family default resolved with
    /// the path (a renamed Nanbeige copy). A prompt equal to either shipped text
    /// is still the shipped default, not a customization.
    public static func isShippedProfilePrompt(
        _ prompt: String,
        type: ModelProfileType,
        modelName: String? = nil,
        modelPath: String? = nil
    ) -> Bool {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let shippedByName = shippedProfilePrompt(type: type, modelName: modelName)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed == shippedByName { return true }
        // No path means no second resolution to ask — and no snapshot stat.
        guard let modelPath, !modelPath.isEmpty else { return false }
        let shippedByPath = shippedProfilePrompt(
            type: type,
            modelName: modelName,
            modelPath: modelPath
        ).trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed == shippedByPath
    }

    /// Every prompt this release ships for `type`, across all local families.
    ///
    /// Used only to migrate a profile saved before `isSystemPromptCustomized`
    /// existed: a pre-flag profile holding ANY shipped text (including a family
    /// prompt edited in an earlier release) is on a shipped prompt, not a
    /// customization. The stored flag is authoritative afterwards.
    ///
    /// Known limitation: this list can only know the texts THIS release ships.
    /// A family prompt edited in an earlier release to a text that matches no
    /// current shipped text (the old Qwen coder text is recognised only because
    /// it coincides with the generic/ornith text) would be misclassified as a
    /// customization during migration. Migration runs once, so the flag it
    /// writes is authoritative from then on.
    ///
    /// The scan is over `GenerationProfileSettings.localFamilyProfileNames`,
    /// the family set `defaultFor` gates on — that function is the source of
    /// truth for the prompts themselves, and the list lives next to it so a
    /// family added to the gate is added to the scan in the same edit.
    public static func shippedProfilePrompts(type: ModelProfileType) -> [String] {
        var prompts: [String] = []
        var names: [String?] = [nil]
        names.append(contentsOf: GenerationProfileSettings.localFamilyProfileNames)
        for name in names {
            let prompt = shippedProfilePrompt(type: type, modelName: name)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !prompts.contains(prompt) { prompts.append(prompt) }
        }
        return prompts
    }

    /// Whether `prompt` is any shipped prompt for `type` (see
    /// `shippedProfilePrompts`). Migration only.
    public static func isAnyShippedProfilePrompt(_ prompt: String, type: ModelProfileType) -> Bool {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        return shippedProfilePrompts(type: type).contains(trimmed)
    }

    /// Whether two prompts are the same text, ignoring incidental whitespace.
    public static func promptsMatch(_ a: String, _ b: String) -> Bool {
        a.trimmingCharacters(in: .whitespacesAndNewlines)
            == b.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// The customization flag to store for a profile-editor draft, given the
    /// profile currently stored for the same model and type.
    ///
    /// The editor loads the STORED profile, so an untouched draft prompt is the
    /// stored text — which, for a profile saved before a shipped prompt was
    /// edited in a later release, is the OLD shipped text. Re-deriving the flag
    /// from that text would flip the profile to "customized" on an unrelated
    /// save (tweak temperature, hit Save) and shadow the saved user default —
    /// the exact bug the stored flag exists to prevent. So the stored flag is
    /// preserved while the draft prompt is unchanged from the stored prompt; the
    /// text comparison is asked only when the user actually edited the prompt.
    public static func profilePromptCustomization(
        draftPrompt: String,
        storedPrompt: String,
        storedIsCustomized: Bool?,
        type: ModelProfileType,
        modelName: String? = nil,
        modelPath: String? = nil
    ) -> Bool {
        if promptsMatch(draftPrompt, storedPrompt), let storedIsCustomized {
            return storedIsCustomized
        }
        return !isShippedProfilePrompt(draftPrompt, type: type, modelName: modelName, modelPath: modelPath)
    }

    /// The prompt — and the customization flag — to STORE in a profile when the
    /// live settings are saved to it.
    ///
    /// The Generation tab's Save button writes the live `systemPrompt` into the
    /// active profile. When that live prompt is just the saved user default
    /// (because the profile was still on its shipped prompt), storing it would
    /// turn the global default into a per-profile customization — and the next
    /// time the user default changes, the frozen copy would win and the save
    /// would look like it did not persist again. Store the shipped prompt with
    /// `isCustomized: false` instead, so the profile keeps deferring to the user
    /// default. A live prompt equal to the shipped prompt is likewise not a
    /// customization; anything else is stored as one (trimmed).
    ///
    /// `storedProfile` is the profile currently stored for this model and type
    /// (the caller reads it from `ModelProfileManager.getProfile`). It is what
    /// tells "the live prompt is the saved default because the profile was on
    /// its shipped prompt" apart from "the live prompt is the saved default
    /// because the user customized the profile to that text": when the live
    /// prompt equals the stored prompt, the stored flag is authoritative and the
    /// customization is kept. Without it, a customized profile whose prompt
    /// happens to equal the saved default would be silently demoted to the
    /// shipped prompt.
    ///
    /// `modelPath` must be the path of the model `modelName` identifies (or
    /// nil) — see `shippedProfilePrompt`.
    ///
    /// A customization is returned trimmed, matching
    /// `setUserDefaultSystemPrompt`: trailing whitespace from the `TextEditor`
    /// is not part of it. An UNCHANGED prompt is returned as the profile
    /// already stores it, verbatim — trimming there would rewrite stored text
    /// on a save that never touched the prompt.
    public static func profilePromptToStore(
        livePrompt: String,
        type: ModelProfileType,
        modelName: String? = nil,
        modelPath: String? = nil,
        storedProfile: GenerationProfileSettings? = nil,
        defaults: UserDefaults = .standard
    ) -> (prompt: String, isCustomized: Bool) {
        let liveTrimmed = livePrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        // The live prompt is exactly what the profile already stores: the stored
        // flag is authoritative. A customized profile whose prompt equals the
        // saved user default keeps its customization; a profile on its shipped
        // prompt keeps deferring, even when the shipped text has since changed.
        if let storedProfile,
           let storedFlag = storedProfile.isSystemPromptCustomized,
           promptsMatch(livePrompt, storedProfile.systemPrompt) {
            return (storedProfile.systemPrompt, storedFlag)
        }
        if let savedDefault = savedUserDefaultSystemPrompt(defaults: defaults),
           liveTrimmed == savedDefault {
            return (
                shippedProfilePrompt(type: type, modelName: modelName, modelPath: modelPath),
                false
            )
        }
        if isShippedProfilePrompt(livePrompt, type: type, modelName: modelName, modelPath: modelPath) {
            return (
                shippedProfilePrompt(type: type, modelName: modelName, modelPath: modelPath),
                false
            )
        }
        return (liveTrimmed, true)
    }

    /// Returns the required system prompt mandatory for specific models to function properly (e.g. Nanbeige instruct tuning)
    public static func resolveRequiredSystemPrompt(
        config: ModelConfig?,
        summary: ModelSummary?,
        modelName: String? = nil,
        modelPath: String? = nil
    ) -> String {
        let nameLower = (modelName ?? "").lowercased()
        let pathLower = (modelPath ?? "").lowercased()
        let typeStr = (config?.modelType ?? "").lowercased()
        let archStr = config?.architectures?.joined(separator: " ").lowercased() ?? ""

        // Nanbeige 4.3 ships no mandatory persona: its template's default system
        // line is only the fallback for a conversation that carries no system
        // message at all, and this app always sends one. Checked FIRST and
        // returned from, so the legacy Nanbeige-2 arms below (which carry a
        // Chinese persona and a 22-layer topology probe) can never claim it.
        if config?.isNanbeige43Model == true { return "" }
        if config == nil, Self.isNanbeige43Snapshot(modelPath) {
            return ""
        }

        let isNanbeige = nameLower.contains("nanbeige") ||
                         pathLower.contains("nanbeige") ||
                         typeStr.contains("nanbeige") ||
                         archStr.contains("nanbeige") ||
                         (summary?.maxExpertId == 0 && (
                            summary?.layerCount == 22 ||
                            (summary?.tensors.contains(where: { $0.name.contains("dense_gate_up_proj") }) == true) ||
                            (summary?.tensors.contains(where: { $0.name.hasPrefix("model.layers.0.mlp.gate_proj") }) == true && summary?.layerCount == 22)
                         ))

        if isNanbeige {
            return "你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。"
        }

        // Ornith models MUST be checked before Qwen fallback since Ornith configs inherit "qwen3_5_moe"
        let isOrnith = nameLower.contains("ornith") ||
                       pathLower.contains("ornith") ||
                       typeStr.contains("ornith") ||
                       archStr.contains("ornith") ||
                       (summary?.tensors.contains(where: { $0.name.contains("linear_attn") }) == true &&
                        summary?.tensors.contains(where: { $0.name.contains("hc_norm") || $0.name.contains("hyper_connection") }) == false)

        if isOrnith {
            // Ornith chat template defaults to clean instruct without mandatory prefix
            return ""
        }

        if nameLower.contains("qwen") || pathLower.contains("qwen") || typeStr.contains("qwen") || archStr.contains("qwen") {
            return "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
        }

        if nameLower.contains("deepseek") || pathLower.contains("deepseek") || typeStr.contains("deepseek") || archStr.contains("deepseek") {
            return "You are a helpful and harmless AI assistant."
        }

        if nameLower.contains("llama") || pathLower.contains("llama") || typeStr.contains("llama") || archStr.contains("llama") {
            return "You are a helpful, respectful and honest assistant."
        }

        return ""
    }

    /// Dynamically determines the suggested default system prompt for the active model architecture
    public static func resolveDefaultSystemPrompt(
        config: ModelConfig?,
        summary: ModelSummary?,
        modelName: String? = nil,
        modelPath: String? = nil
    ) -> String {
        let required = resolveRequiredSystemPrompt(config: config, summary: summary, modelName: modelName, modelPath: modelPath)
        if !required.isEmpty {
            return required
        }
        return getUserDefaultSystemPrompt()
    }

    /// Combines the model's required system prompt with the user's custom system prompt in conjunction
    ///
    /// For Mistral 5 Nano (NemoChonk) the caller-supplied system text is
    /// neutralized: the tekken tokenizer special-tokenizes `[INST]`,
    /// `[TOOL_CALLS]`, `[IMG]`, `[THINK]` and the rest ANYWHERE in the
    /// prompt, so a client system message carrying one would forge structure
    /// -- or, for `[IMG]`, make every turn fail the placeholder-count check.
    /// The harness's own NemoChonk instructions are added later and keep their
    /// worked marker example; only this untrusted input is escaped.
    public static func buildEffectiveSystemPrompt(
        userPrompt: String,
        config: ModelConfig?,
        summary: ModelSummary?,
        modelName: String? = nil,
        modelPath: String? = nil,
        currentDate: Date? = nil
    ) -> String {
        let isNemoChonk = config?.isNemoChonkModel == true
            || (config == nil && modelPath.map {
                Self.isNemoChonkDirectory(URL(fileURLWithPath: $0))
            } == true)
        let requiredRaw = resolveRequiredSystemPrompt(config: config, summary: summary, modelName: modelName, modelPath: modelPath).trimmingCharacters(in: .whitespacesAndNewlines)
        let userRaw = userPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let required = isNemoChonk
            ? NemoChonkPrompt().escaped(requiredRaw, includingImagePlaceholder: true)
            : requiredRaw
        let user = isNemoChonk
            ? NemoChonkPrompt().escaped(userRaw, includingImagePlaceholder: true)
            : userRaw

        var combined: String
        if !required.isEmpty && !user.isEmpty {
            if user.contains(required) {
                combined = user
            } else {
                combined = "\(required)\n\n\(user)"
            }
        } else if !required.isEmpty {
            combined = required
        } else {
            combined = user
        }

        if let date = currentDate, !combined.contains("Current Date & Time") {
            let temporalContext = AgentHarness.formattedDateTimeContext(date: date)
            if combined.isEmpty {
                return temporalContext
            } else {
                return "\(temporalContext)\n\n\(combined)"
            }
        }

        return combined
    }

    /// Determines whether a given model architecture/configuration supports native thinking / reasoning tokens
    public static func supportsThinking(
        config: ModelConfig? = nil,
        summary: ModelSummary? = nil,
        modelName: String? = nil,
        modelPath: String? = nil
    ) -> Bool {
        let nameLower = (modelName ?? "").lowercased()
        let pathLower = (modelPath ?? "").lowercased()
        let typeStr = (config?.modelType ?? "").lowercased()
        let archStr = config?.architectures?.joined(separator: " ").lowercased() ?? ""

        // Structural first: these families are recognised from their own
        // config rather than a name, so a renamed copy still answers.
        if config?.isInkling2Model == true { return true }
        if config == nil, Self.isInkling2Directory(URL(fileURLWithPath: modelPath ?? "")) { return true }
        // Mistral 5 Nano ships no config.json, so the bridge is what names it;
        // the directory probe covers a caller that has no ModelConfig yet.
        if config?.isNemoChonkModel == true { return true }
        if config == nil, Self.isNemoChonkDirectory(URL(fileURLWithPath: modelPath ?? "")) { return true }
        // Nanbeige's shape is `llama`-typed, so a renamed copy has no name to
        // match and only the checkpoint's own geometry to go on.
        if config?.isNanbeige43Model == true { return true }
        if config == nil, Self.isNanbeige43Snapshot(modelPath) { return true }

        if nameLower.contains("nanbeige") || typeStr.contains("nanbeige") || archStr.contains("nanbeige") || pathLower.contains("nanbeige") {
            return true
        }
        if nameLower.contains("ornith") || typeStr.contains("ornith") || archStr.contains("ornith") || pathLower.contains("ornith") {
            return true
        }
        if nameLower.contains("qwen") || typeStr.contains("qwen") || archStr.contains("qwen") || pathLower.contains("qwen") {
            return true
        }
        if nameLower.contains("deepseek") || typeStr.contains("deepseek") || archStr.contains("deepseek") || pathLower.contains("deepseek") {
            return true
        }
        if nameLower.contains("r1") || nameLower.contains("reason") || nameLower.contains("qwq") || typeStr.contains("qwq") || archStr.contains("qwq") || pathLower.contains("qwq") {
            return true
        }
        if nameLower.contains("glm") || typeStr.contains("glm") || archStr.contains("glm") || pathLower.contains("glm") {
            return true
        }
        if nameLower.contains("nemotron") || typeStr.contains("nemotron") || archStr.contains("nemotron") || pathLower.contains("nemotron") {
            return true
        }
        // Gemma 4 reasons inside a `<|channel>thought … <channel|>` block.
        if config?.isGemma4Model == true || typeStr.contains("gemma4") || archStr.contains("gemma4") {
            return true
        }
        if nameLower.contains("think") || pathLower.contains("think") {
            return true
        }
        // Inspect small config files if path provided
        if let path = modelPath, !path.isEmpty {
            let fileMgr = FileManager.default
            let dirUrl = URL(fileURLWithPath: path)
            for fName in ["chat_template.jinja", "tokenizer_config.json"] {
                let fUrl = dirUrl.appendingPathComponent(fName)
                if fileMgr.fileExists(atPath: fUrl.path), let content = try? String(contentsOf: fUrl, encoding: .utf8) {
                    if content.contains("<think>") || content.contains("enable_thinking") || content.contains("<|thought|>") || content.contains("reasoning_content") {
                        return true
                    }
                }
            }
        }
        if summary?.maxExpertId == 0 && (
            summary?.layerCount == 22 ||
            (summary?.tensors.contains(where: { $0.name.contains("dense_gate_up_proj") }) == true) ||
            (summary?.tensors.contains(where: { $0.name.hasPrefix("model.layers.0.mlp.gate_proj") }) == true && summary?.layerCount == 22)
        ) {
            return true
        }
        return false
    }

    /// Whether a model exposes graded thinking levels on top of the on/off
    /// switch. Two dialects are implemented: DeepSeek V4.1 renders the
    /// checkpoint's own `Reasoning Effort:` line, and Spark exposes a
    /// `reasoning_effort` template knob. Spark detection requires its
    /// `config.json` plus a chat template that mentions `reasoning_effort`
    /// (`chat_template.jinja` is the authoritative template when present;
    /// otherwise the copy embedded in `tokenizer_config.json` is inspected),
    /// while DeepSeek V4.1 detection requires the family identity AND the
    /// advertised runtime, because the level menu is only honest while a text
    /// turn can actually run. Results are memoized per path because callers
    /// evaluate this while rendering.
    nonisolated public static func supportsThinkingLevels(modelPath: String?) -> Bool {
        guard let path = modelPath, !path.isEmpty else { return false }
        let key = path as NSString
        let directory = URL(fileURLWithPath: path)
        // A stat per call is what makes a NEGATIVE answer revocable here too:
        // the Inkling arm reads `chat_template.jinja`, which may not have landed
        // yet in a half-finished download, and without the stamp that `false`
        // stuck until relaunch (the same reason `supportsVision` is stamped).
        let stamp = snapshotStamp(directory)
        if let cached = thinkingLevelsCache.object(forKey: key) as? StampedSupportBox,
           cached.supported || (cached.stamp != nil && cached.stamp == stamp) {
            return cached.supported
        }
        let supported = (DeepSeekV41Availability.isRuntimeAvailable
                && isDeepSeekV41Directory(directory))
            || (NemoChonkAvailability.isRuntimeAvailable
                && isNemoChonkDirectory(directory)
                && nemoChonkPublishesReasoningEffort(directory))
            || (Inkling2Availability.isRuntimeAvailable
                && isInkling2Directory(directory)
                && chatTemplateText(in: directory)?.contains("reasoning_effort") == true)
            || (isSparkDirectory(directory)
                && chatTemplateText(in: directory)?.contains("reasoning_effort") == true)
        thinkingLevelsCache.setObject(
            StampedSupportBox(supported: supported, stamp: supported ? nil : stamp),
            forKey: key
        )
        return supported
    }

    /// Scan-time detection runs off the main actor, so the shared cache must be
    /// safe across threads; `NSCache` is.
    nonisolated(unsafe) private static let thinkingLevelsCache = NSCache<NSString, NSObject>()

    /// Whether a local checkpoint can be sent images.
    ///
    /// DeepSeek V4.1 and Inkling 2 qualify, and only when the family's
    /// `config.json` publishes a `vision_config` AND the tower's weights are
    /// actually in the snapshot: the flag makes the composer offer an attachment
    /// button, so a checkpoint whose vision shards are missing must not
    /// advertise it. This is the same family sniff `supportsThinkingLevels`
    /// uses, with a config decode instead of a template read, so both flags
    /// agree about what the family is.
    nonisolated public static func supportsVision(modelPath: String?) -> Bool {
        guard let path = modelPath, !path.isEmpty else { return false }
        let key = path as NSString
        let directory = URL(fileURLWithPath: path)
        // A stat per call is what makes a NEGATIVE answer revocable: the
        // modification stamp moves when files land in the snapshot directory, and a
        // download that finishes while the app is open has to turn the attachment
        // button on without a restart. A positive is not re-decided — a tower's
        // shards do not appear twice, and if they are removed the load fails by
        // name instead of the composer quietly closing.
        let stamp = snapshotStamp(directory)
        if let cached = visionCache.object(forKey: key) as? StampedSupportBox,
           cached.supported || (cached.stamp != nil && cached.stamp == stamp) {
            return cached.supported
        }
        var supported = false
        if DeepSeekV41Availability.isRuntimeAvailable, isDeepSeekV41Directory(directory),
           let config = try? DeepSeekV41Config.decode(
               contentsOf: directory.appendingPathComponent("config.json")
           ),
           config.vision != nil {
            // The config can promise a tower the snapshot does not ship, which is
            // exactly the half-downloaded case the load path refuses for the
            // backbone; here it must keep the composer closed instead.
            supported = DeepSeekV41VisionWeights.directoryHasTower(directory)
        } else if NemoChonkAvailability.isRuntimeAvailable, isNemoChonkDirectory(directory),
                  let config = try? NemoChonkConfig.decode(
                      contentsOf: directory.appendingPathComponent("params.json")
                  ),
                  let vision = config.vision {
            // The tower's own tensors must be in the snapshot: a config can
            // promise a tower the shards do not ship, and the composer's
            // attachment button must not advertise a picture the load refuses.
            supported = NemoChonkPreflight.visionTowerIsPresent(
                snapshotDir: directory, blockCount: vision.numHiddenLayers
            )
        } else if Inkling2Availability.isRuntimeAvailable, isInkling2Directory(directory),
                  let config = try? Inkling2Config.decode(
                      contentsOf: directory.appendingPathComponent("config.json")
                  ),
                  let vision = config.vision {
            // Same rule as above, and the required names are the catalog's own
            // table keyed by the declared block count, so the gate cannot ask for
            // a smaller tower than the load refuses.
            supported = Inkling2Preflight.visionTowerIsPresent(
                snapshotDir: directory,
                blockCount: vision.numHiddenLayers
            )
        }
        visionCache.setObject(
            StampedSupportBox(supported: supported, stamp: supported ? nil : stamp),
            forKey: key
        )
        return supported
    }

    /// Drops every memoized `supportsVision` answer, so the next call re-reads the
    /// snapshot. Used by tests and by anything that knows a snapshot changed.
    nonisolated public static func invalidateVisionCache() {
        visionCache.removeAllObjects()
    }

    /// A cheap fingerprint of a snapshot's current contents: the directory's own
    /// modification date, which is what a finished download moves. Nil when the
    /// directory cannot be stat'ed, and a nil stamp is never used to hold a negative
    /// (nothing would ever invalidate it).
    nonisolated private static func snapshotStamp(_ directory: URL) -> TimeInterval? {
        let attributes = try? FileManager.default.attributesOfItem(atPath: directory.path)
        guard let date = attributes?[.modificationDate] as? Date else { return nil }
        return date.timeIntervalSince1970
    }

    /// A memoized yes/no answer plus, for a NO, the stamp it was decided at.
    ///
    /// Shared by `supportsVision` and `isNanbeige43Snapshot` because both answer a
    /// question a half-finished download changes: a positive never needs
    /// revisiting, a negative does.
    private final class StampedSupportBox: NSObject {
        let supported: Bool
        /// Nil for a positive. For a negative this is the snapshot's stamp at the
        /// moment of the decision, so a later stamp makes the answer stale.
        let stamp: TimeInterval?

        init(supported: Bool, stamp: TimeInterval?) {
            self.supported = supported
            self.stamp = stamp
        }
    }

    nonisolated(unsafe) private static let visionCache = NSCache<NSString, NSObject>()

    /// The checkpoint's own vision plan, decoded once per path.
    ///
    /// `nil` for a model with no tower. Kept because pricing an attachment must not
    /// decode 970 MB of weights: the resize plan alone says what the prompt will
    /// pay and what the encode is expected to cost.
    nonisolated public static func visionSpec(modelPath: String?) -> DeepSeekV41VisionSpec? {
        guard let path = modelPath, !path.isEmpty else { return nil }
        let key = path as NSString
        if let cached = visionSpecCache.object(forKey: key) { return cached.spec }
        guard let config = try? DeepSeekV41Config.decode(
                  contentsOf: URL(fileURLWithPath: path).appendingPathComponent("config.json")
              ),
              let spec = config.vision else { return nil }
        visionSpecCache.setObject(VisionSpecBox(spec), forKey: key)
        return spec
    }

    /// What an attachment of this pixel size is expected to cost the vision tower,
    /// from the resize plan alone.
    ///
    /// The range across images a checkpoint accepts is wide (DeepSeek V4.1's
    /// device encode is 0.32 s for the smallest and 6.95 s for the largest,
    /// measured; Mistral 5 Nano's host tower is 0.19 s at 16 patches to
    /// 26.98 s at 4,144 and ~124 s at its 12,100-patch maximum, measured), so
    /// the composer shows this before the encode rather than letting a large
    /// photo look like a hang. Both families are priced from their own grid
    /// rule; nil for a model with no vision tower.
    nonisolated public static func visionCostEstimate(
        modelPath: String?,
        width: Int,
        height: Int
    ) -> DeepSeekV41VisionPricing.Estimate? {
        if let spec = visionSpec(modelPath: modelPath) {
            return DeepSeekV41VisionPricing.estimate(width: width, height: height, spec: spec)
        }
        guard nemoChonkVisionCostModelApplies(modelPath: modelPath) else { return nil }
        return NemoChonkVisionPricing.estimate(width: width, height: height)
    }

    /// What ONE attachment can cost, at either end of the images this checkpoint
    /// accepts, from the resize plan alone.
    ///
    /// The per-image `visionCostEstimate` above answers "what will this picture
    /// cost"; a client that has not been sent a picture yet needs "what can a
    /// picture cost me", which is a range because the resize plan prices an aspect
    /// ratio as well as a pixel count. Nil for a model with no tower and for a plan
    /// with no `max_image_tokens`, because an uncapped span has no upper bound to
    /// report rather than a large one.
    nonisolated public static func visionCostBounds(
        modelPath: String?
    ) -> DeepSeekV41VisionPricing.Bounds? {
        if let spec = visionSpec(modelPath: modelPath) {
            return DeepSeekV41VisionPricing.bounds(spec: spec)
        }
        guard nemoChonkVisionCostModelApplies(modelPath: modelPath) else { return nil }
        return NemoChonkVisionPricing.bounds()
    }

    /// Whether a path is a Mistral 5 Nano snapshot whose tower is really
    /// present -- the same gate `supportsVision` uses.
    nonisolated private static func nemoChonkVisionCostModelApplies(modelPath: String?) -> Bool {
        guard let path = modelPath, !path.isEmpty else { return false }
        return supportsVision(modelPath: path)
    }

    private final class VisionSpecBox: NSObject {
        let spec: DeepSeekV41VisionSpec
        init(_ spec: DeepSeekV41VisionSpec) { self.spec = spec }
    }

    nonisolated(unsafe) private static let visionSpecCache = NSCache<NSString, VisionSpecBox>()

    private nonisolated static func isSparkDirectory(_ directory: URL) -> Bool {
        let configUrl = directory.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: configUrl),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return false
        }
        let modelType = json["model_type"] as? String
        let architectures = json["architectures"] as? [String]
        return isSparkModel(modelType: modelType, architectures: architectures)
    }

    /// Whether the model directory holds a Mistral 5 Nano (NemoChonk)
    /// checkpoint. This family has no `config.json`; identity is `params.json`'s
    /// own shape (`hybrid_layer_pattern` plus `gdp`/`dsa`/`moe`).
    nonisolated static func isNemoChonkDirectory(_ directory: URL) -> Bool {
        let paramsUrl = directory.appendingPathComponent("params.json")
        guard let data = try? Data(contentsOf: paramsUrl),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return false
        }
        return NemoChonkConfig.identifies(json)
    }

    /// Whether the snapshot's `tekken.json` publishes a `reasoning_effort`
    /// model setting. The v15 template is GENERATED by mistral-common rather
    /// than shipped as a jinja file, so the tokenizer's own
    /// `model_settings_builder` is the authority on whether the level menu is
    /// honest for this checkpoint.
    nonisolated static func nemoChonkPublishesReasoningEffort(_ directory: URL) -> Bool {
        nemoChonkEffortLadder(directory) != nil
    }

    /// The `reasoning_effort` words the snapshot's `tekken.json` publishes, in
    /// the checkpoint's own order, or nil when it publishes none.
    ///
    /// This is the ladder the menu offers: the checkpoint's
    /// `model_settings_builder.reasoning_effort.values` is `["low", "high",
    /// "max"]` on the published snapshot, so a menu that offered only the
    /// engine's two levels would hide a level the model was trained to read.
    ///
    /// Gated on the FAMILY, not on the file: `tekken.json` is Mistral's own
    /// tokenizer format and another Mistral checkpoint could ship one whose
    /// `model_settings_builder` names a setting this app does not render. Only
    /// a NemoChonk snapshot's ladder is this family's.
    ///
    /// Memoized by path with the same stamp rule as `supportsVision`: a
    /// positive never needs revisiting, a negative does, because a
    /// half-finished download lands `tekken.json` later.
    nonisolated public static func nemoChonkEffortLadder(modelPath: String?) -> [String]? {
        guard let modelPath, !modelPath.isEmpty else { return nil }
        return nemoChonkEffortLadder(URL(fileURLWithPath: modelPath))
    }

    nonisolated static func nemoChonkEffortLadder(_ directory: URL) -> [String]? {
        let key = directory.path as NSString
        let stamp = snapshotStamp(directory)
        // The SAME rule as `supportsVision`: a POSITIVE (a non-empty ladder) is
        // kept -- the checkpoint's own `tekken.json` does not grow a ladder
        // twice -- and a NEGATIVE is only kept while the snapshot's stamp is
        // unchanged, because a half-finished download lands `tekken.json`
        // later. The condition used to be inverted (`cached.ladder.isEmpty ||
        // ...`), so a positive was never reused and the ~33 MB `tekken.json`
        // was re-read and JSON-parsed on every call (the menu reads this from
        // `ContentView.body`, and the server's `buildTurnPlan` reads it per
        // request), while a negative was returned forever.
        if let cached = nemoChonkLadderCache.object(forKey: key) as? StampedLadderBox,
           !cached.ladder.isEmpty || (cached.stamp != nil && cached.stamp == stamp) {
            return cached.ladder.isEmpty ? nil : cached.ladder
        }
        let ladder = isNemoChonkDirectory(directory)
            ? readNemoChonkEffortLadder(directory) : nil
        nemoChonkLadderCache.setObject(
            StampedLadderBox(
                ladder: ladder ?? [],
                stamp: ladder == nil ? stamp : nil
            ),
            forKey: key
        )
        return ladder
    }

    /// One read of `tekken.json`'s `model_settings_builder.reasoning_effort`.
    /// The file is ~33 MB, so this is called once per path, not per frame.
    nonisolated private static func readNemoChonkEffortLadder(_ directory: URL) -> [String]? {
        let tekkenUrl = directory.appendingPathComponent("tekken.json")
        guard let data = try? Data(contentsOf: tekkenUrl),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let builder = json["model_settings_builder"] as? [String: Any],
              let effort = builder["reasoning_effort"] as? [String: Any],
              let values = effort["values"] as? [String],
              !values.isEmpty else {
            return nil
        }
        return values
    }

    /// A memoized ladder plus, for a nil answer, the stamp it was decided at.
    private final class StampedLadderBox: NSObject {
        /// Empty for a negative; `stamp` then says when that was decided.
        let ladder: [String]
        let stamp: TimeInterval?

        init(ladder: [String], stamp: TimeInterval?) {
            self.ladder = ladder
            self.stamp = stamp
        }
    }

    nonisolated(unsafe) private static let nemoChonkLadderCache = NSCache<NSString, NSObject>()

    /// Drops every memoized effort ladder, so the next call re-reads the
    /// snapshot's `tekken.json`. Used by tests and by anything that knows a
    /// snapshot changed.
    nonisolated public static func invalidateNemoChonkLadderCache() {
        nemoChonkLadderCache.removeAllObjects()
    }

    /// Whether the model directory holds an Inkling 2 checkpoint. Uses the same
    /// identity probe as the full decode so discovery and load agree: the
    /// checkpoint's `model_type` is `inkling2_loop`, at the root and on the
    /// nested text tower.
    nonisolated static func isInkling2Directory(_ directory: URL) -> Bool {
        let configUrl = directory.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: configUrl),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return false
        }
        return Inkling2Config.identifies(json)
    }

    /// Whether the model directory holds a DeepSeek V4.1 checkpoint. Uses the
    /// same identity probe as the full decode so discovery and load agree.
    nonisolated static func isDeepSeekV41Directory(_ directory: URL) -> Bool {
        let configUrl = directory.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: configUrl),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return false
        }
        return DeepSeekV41Config.identifies(json)
    }

    /// `chat_template.jinja` wins when present: a stripped or repacked jinja
    /// template must not be masked by the template embedded in
    /// `tokenizer_config.json`.
    private nonisolated static func chatTemplateText(in directory: URL) -> String? {
        let jinja = directory.appendingPathComponent("chat_template.jinja")
        if let text = try? String(contentsOf: jinja, encoding: .utf8) {
            return text
        }
        let tokenizerConfig = directory.appendingPathComponent("tokenizer_config.json")
        return try? String(contentsOf: tokenizerConfig, encoding: .utf8)
    }
}
