//
//  Inkling2Config.swift
//  DynaMoE
//
//  Inkling 2 Mini ("Inkling2Loop") hyperparameters and the derived visit plan.
//
//  Phase 1 of the Inkling 2 port: pure data. No Metal, no tokenizer, no I/O
//  beyond decoding a `config.json` the caller already read. Everything the hot
//  path needs is resolved ONCE here -- the 48-visit schedule, which visits own a
//  full-attention cache, which layer's weights each visit runs, which physical
//  layers carry a cross-pass controller -- so the forward loop never re-derives
//  architecture strings per token.
//
//  Three things make this config unlike every other family in the repo:
//
//    1. It is NESTED three ways: `text_config`, `vision_config`, `mtp_config`,
//       each a full sub-config, plus a `loop_config` inside the text tower. A
//       flat read finds none of the geometry.
//    2. The model is a FIXED LOOP: 24 physical decoder layers executed as 48
//       visits (0...5 once, 6...17 three times, 18...23 once). Weights are shared
//       across the passes; KV and the four convolution states are NOT, so the
//       executor state is per VISIT while the weights are per PHYSICAL layer.
//    3. Attention has no RoPE. Positions enter through a relative-distance bias
//       bank and a logarithmic query scale on full-attention layers.
//
//  Field names are the checkpoint's own. The reference's `layer_types` is
//  derived when absent (`hybrid` every sixth layer, `hybrid_sliding` otherwise),
//  which is exactly what the published `local_layer_ids` says, so both spellings
//  decode to the same plan and a checkpoint that publishes neither still gets
//  the checkpoint's own answer.
//
//  Strictness: an unknown key anywhere in a config this decoder READS is refused
//  rather than ignored. `hf_quant_config.json`'s parameter groups and this config
//  are the only description of what the checkpoint contains, and a silently-
//  ignored key is how a new architecture feature (a new tensor role, a new loop
//  knob) turns into a graph that runs at full speed and computes something else.
//
//  One object is deliberately OPAQUE: `quantization_config`. Its keys are the
//  quantizer's own bookkeeping (`quant_method`, `quant_algo`, and whatever the
//  installed modelopt version adds), so a key allow-list there would refuse a
//  checkpoint that stores exactly the tensors this port reads. What the port
//  actually depends on is checked two other ways: the parameter groups in
//  `hf_quant_config.json` (which the model row and the arena's per-layer geometry
//  check both read) and the stored SHAPES, which `Inkling2WeightCatalog` and
//  `Inkling2SnapshotWeights` refuse when they disagree.
//

import Foundation

// MARK: - Errors

nonisolated public enum Inkling2ConfigError: Error, Equatable, CustomStringConvertible {
    case notInkling2
    case missingField(String)
    case invalidField(String, String)
    case unknownField(String, String)
    case inconsistentLayout(String)

    public var description: String {
        switch self {
        case .notInkling2:
            return "config.json does not describe an Inkling 2 model"
        case .missingField(let field):
            return "Inkling 2 config is missing '\(field)'"
        case .invalidField(let field, let detail):
            return "Inkling 2 config field '\(field)' is invalid: \(detail)"
        case .unknownField(let field, let where_):
            return "Inkling 2 config has an unknown field '\(field)' in \(where_)"
        case .inconsistentLayout(let detail):
            return "Inkling 2 config is inconsistent: \(detail)"
        }
    }
}

// MARK: - JSON access

/// Tolerant reader for HF config values, which mix `6`, `6.0`, `[1, 14]` and
/// strings freely. Mirrors `DSV41JSON` in shape so the two ports read a
/// checkpoint the same way.
nonisolated struct Inkling2JSON {
    let raw: [String: Any]

    init(_ raw: [String: Any]) { self.raw = raw }

    func has(_ key: String) -> Bool { raw[key] != nil }

    /// A JSON `null` is how a checkpoint spells an ABSENT optional field, so it
    /// is not a value of the wrong kind.
    func isNull(_ key: String) -> Bool { raw[key] is NSNull }

    var keys: Set<String> { Set(raw.keys) }

    func int(_ key: String) -> Int? {
        guard let value = raw[key] else { return nil }
        // A JSON `true` arrives as `__NSCFBoolean`, which bridges to the integer
        // 1 (`as? Int` includes it), so a boolean field in an integer's place is
        // refused before any numeric conversion rather than read as 1. A
        // malformed config should name the field, not quietly pick a number.
        if let n = value as? NSNumber, CFGetTypeID(n) == CFBooleanGetTypeID() { return nil }
        if let i = value as? Int { return i }
        if let d = value as? Double { return Int(exactly: d) }
        if let n = value as? NSNumber {
            let wide = n.int64Value
            guard wide >= Int64(Int.min), wide <= Int64(Int.max) else { return nil }
            return Int(wide)
        }
        if let s = value as? String { return Int(s) }
        return nil
    }

    func float(_ key: String) -> Float? {
        guard let value = raw[key] else { return nil }
        // Same rule as `int`: a JSON `true` arrives as `__NSCFBoolean`, which
        // bridges to 1.0 through `NSNumber.floatValue`, so `rms_norm_eps: true`
        // would run every RMS norm at eps 1.0 with nothing to validate it
        // against. A malformed field is refused, not coerced.
        if let n = value as? NSNumber, CFGetTypeID(n) == CFBooleanGetTypeID() { return nil }
        if let f = value as? Float { return f }
        if let d = value as? Double { return Float(d) }
        if let n = value as? NSNumber { return n.floatValue }
        if let s = value as? String, let f = Float(s) { return f }
        return nil
    }

    func bool(_ key: String) -> Bool? {
        guard let value = raw[key] else { return nil }
        // A real boolean, or the numeric `0`/`1` a config may write instead.
        if let b = value as? Bool { return b }
        // Everything else is REFUSED. The `NSNumber.boolValue` fallback that used
        // to follow read `2.5` and `0.5` as `true` (any non-zero number is
        // truthy), i.e. a boolean nobody wrote -- a malformed flag should be
        // refused by name, not coerced. The explicit 0/1 test also keeps a native
        // Swift `Int(1)` (which does not bridge through `as? Bool`) agreeing with
        // the `NSNumber` a JSON decoder produces for the same value.
        if let n = value as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() {
            if n.int64Value == 0, n.doubleValue == 0 { return false }
            if n.int64Value == 1, n.doubleValue == 1 { return true }
        }
        return nil
    }

    /// Every key this decoder reads OPTIONALLY, paired with the kind of value
    /// it means.
    ///
    /// The readers above answer nil for both "the key is absent" and "the value
    /// is the wrong kind", and every optional call site then takes `?? default`.
    /// That erased the refusal the readers were written to give: a real
    /// checkpoint with `route_scale: "8x"` loaded as 1.0 and every routed expert
    /// was scaled by one, `n_layers_per_attn_res_block: 5.5` loaded as 6 and
    /// moved the residual grouping and the visit plan, and
    /// `local_layer_ids: [1, 2.5, 3]` loaded as `[]` and reshaped the schedule.
    /// A per-call-site `??` cannot see the difference, so the difference is
    /// established ONCE here and the call sites stay as they are.
    static func refuseMalformedOptionalFields(in json: Inkling2JSON, where where_: String) throws {
        enum Kind {
            case int, float, bool, ints, strings, string, object
            var expected: String {
                switch self {
                case .int: return "an integer"
                case .float: return "a number"
                case .bool: return "a boolean"
                case .ints: return "a list of integers (or one integer)"
                case .strings: return "a list of strings"
                case .string: return "a string"
                case .object: return "an object"
                }
            }
        }
        let kinds: [String: Kind] = [
            // The loop's bounds are read from two spellings each; a malformed
            // one would otherwise be answered by the derived default.
            "core_start": .int, "core_end": .int, "num_passes": .int, "gate_rank": .int,
            "is_varloop": .bool,
            "loop_layer_index_start": .int, "loop_layer_index_end": .int,
            "loop_num_passes": .int, "loop_gate_rank": .int,
            // The schedule's own shape.
            "n_layers_per_attn_res_block": .int, "layer_types": .strings,
            "local_layer_ids": .ints, "number_of_conv_states": .int,
            "attn_res_normalize_values": .bool,
            // Context and vocabulary.
            "max_position_embeddings": .int, "model_max_length": .int,
            "unpadded_vocab_size": .int, "eos_token_id": .ints,
            // Attention geometry.
            "swa_num_attention_heads": .int, "swa_num_key_value_heads": .int,
            "swa_head_dim": .int, "sliding_window_size": .int, "sliding_window": .int,
            "q_bias": .bool, "o_bias": .bool, "use_value_norm_no_gamma": .bool,
            "log_scaling_n_floor": .int, "log_scaling_alpha": .float,
            "qk_l2_clip_threshold": .float, "rel_l2_clip_threshold": .float,
            "rms_norm_eps": .float, "d_rel": .int, "rel_extent": .int,
            "conv_kernel_size": .int, "sconv_kernel_size": .int,
            "final_logit_softcapping": .float, "hidden_act": .string,
            // The mixture.
            "n_routed_experts": .int, "num_local_experts": .int,
            "num_experts_per_tok": .int, "n_shared_experts": .int,
            "intermediate_size": .int, "moe_intermediate_size": .int,
            "route_scale": .float, "routed_scaling_factor": .float,
            "mlp_gate_softcap": .float, "mlp_up_softcap": .float,
            "scoring_func": .string, "use_gate_bias": .bool,
            // Root-level fields.
            "image_token_id": .int, "pad_token_id": .ints,
            "architectures": .strings, "model_type": .string,
            "dtype": .string, "torch_dtype": .string,
            "tie_word_embeddings": .bool,
            "vision_config": .object, "mtp_config": .object,
            "quantization_config": .object, "loop_config": .object,
            // `vision_config`'s own fields. They live in this ONE table rather
            // than in a second copy beside `Inkling2VisionSpec.decode`, and the
            // decode calls this check on the nested object: the two sub-specs
            // are decoded BEFORE the object is ever seen here, so without these
            // entries a `native_patch_size: 20.5` reached `?? 20` and loaded a
            // tower geometry the checkpoint never declared.
            "temporal_patch_size": .int, "native_patch_size": .int,
            "adapter_merge_size": .int, "projection_hidden_dim": .int,
            "projector_bias": .bool, "hidden_size": .int,
            "num_hidden_layers": .int, "num_attention_heads": .int,
            "mlp_ratio": .float, "posemb_grid_size": .int, "layer_norm_eps": .float,
            "text_hidden_size": .int,
            // `mtp_config`'s own fields, same rule. `max_position_embeddings` and
            // `local_layer_ids` are already above: the table is keyed by NAME and
            // applied to each object, so one entry serves both.
            "num_key_value_heads": .int, "head_dim": .int,
            "rope_theta": .float, "target_layer_ids": .ints,
            "block_size": .int, "markov_rank": .int, "markov_head_type": .string
        ]
        for (key, kind) in kinds.sorted(by: { $0.key < $1.key }) {
            guard json.has(key), !json.isNull(key) else { continue }
            let readable: Bool
            switch kind {
            case .int: readable = json.int(key) != nil
            case .float: readable = json.float(key) != nil
            case .bool: readable = json.bool(key) != nil
            case .ints: readable = json.ints(key) != nil
            case .strings: readable = json.strings(key) != nil
            case .string: readable = json.string(key) != nil
            case .object: readable = json.object(key) != nil
            }
            guard readable else {
                throw Inkling2ConfigError.invalidField(
                    "\(where_).\(key)",
                    "the value is not \(kind.expected); a malformed field is refused, not replaced by a default"
                )
            }
        }
    }

    func string(_ key: String) -> String? { raw[key] as? String }

    func ints(_ key: String) -> [Int]? {
        guard let value = raw[key] else { return nil }
        // A JSON boolean element bridges to 1/0 like the scalars above, so
        // `local_layer_ids: [true, false]` would silently become the two ids
        // [1, 0] and reshape the schedule. Refused whole-list, on the same rule
        // as a fractional entry.
        if let list = value as? [Any], list.contains(where: { element in
            guard let n = element as? NSNumber else { return false }
            return CFGetTypeID(n) == CFBooleanGetTypeID()
        }) {
            return nil
        }
        if let list = value as? [Int] { return list }
        // Every branch must either convert the WHOLE list or refuse it: a
        // `compactMap` silently drops a fractional entry, which shortens the
        // list and turns `local_layer_ids: [1, 2.5, 3]` into two ids rather
        // than an error.
        if let list = value as? [Double] {
            let converted = list.compactMap { Int(exactly: $0) }
            return converted.count == list.count ? converted : nil
        }
        if let list = value as? [NSNumber] {
            let converted = list.compactMap { Int(exactly: $0.doubleValue) }
            return converted.count == list.count ? converted : nil
        }
        if let single = int(key) { return [single] }
        return nil
    }

    func strings(_ key: String) -> [String]? { raw[key] as? [String] }

    func object(_ key: String) -> Inkling2JSON? {
        guard let nested = raw[key] as? [String: Any] else { return nil }
        return Inkling2JSON(nested)
    }

    /// Every key of `allowed`, checked against this object's own keys. Returns
    /// the unknown ones so a caller can refuse with a real message.
    func unknownKeys(allowing allowed: Set<String>) -> [String] {
        keys.subtracting(allowed).sorted()
    }
}

// MARK: - Visit plan

/// What one EXECUTED VISIT of the 48 does. `physicalLayer` is which weights it
/// runs; `pass` is which loop pass it belongs to (0 for the pre/loop-first/
/// post layers, 0...2 for the core's three passes); `cacheSlot` is which KV and
/// convolution-state bundle it owns, and it is unique per visit -- that is the
/// whole point of the plan.
nonisolated public struct Inkling2VisitPlan: Sendable, Equatable {
    /// 0...47: the visit's place in the schedule.
    public let visit: Int
    /// 0...23: the physical decoder layer whose weights this visit runs.
    public let physicalLayer: Int
    /// 1...3 for the core layers (the loop pass), 0 outside the looped range.
    public let pass: Int
    /// Unique per visit; the index into every per-visit state bundle.
    public let cacheSlot: Int
    /// True for the eight visits that own a growing full-attention cache.
    public let isFullAttention: Bool
    /// True when the physical layer carries cross-pass controllers (core only).
    public let hasMessageControllers: Bool
    /// The physical layer index this visit's block-attention residual queries
    /// belong to, or nil for the very first visit (layer 0 has no attention
    /// input read: `attention_input` is nil at `layer_idx == 0`).
    public let attentionInputLayer: Int?

    public init(
        visit: Int,
        physicalLayer: Int,
        pass: Int,
        cacheSlot: Int,
        isFullAttention: Bool,
        hasMessageControllers: Bool,
        attentionInputLayer: Int?
    ) {
        self.visit = visit
        self.physicalLayer = physicalLayer
        self.pass = pass
        self.cacheSlot = cacheSlot
        self.isFullAttention = isFullAttention
        self.hasMessageControllers = hasMessageControllers
        self.attentionInputLayer = attentionInputLayer
    }
}

// MARK: - Config

nonisolated public struct Inkling2Config: Sendable, Equatable {

    /// The most layer visits one schedule may execute.
    ///
    /// A visit is ONE layer pass, so this is the same bound `num_hidden_layers`
    /// is held to (1...1000): the schedule is an array of visits, `makeVisitPlan`
    /// builds it, and the MEMORY PLAN builds it before the checkpoint-identity
    /// gate runs. `num_passes` was checked for >= 1 and for overflow, and neither
    /// refuses a pass count whose product is merely enormous -- 100,000 passes
    /// over a legal 40-layer core is ~4 million visits, ~208 MB of schedule, for
    /// a model this engine could never run.
    public static let maximumExecutedVisits = 1_000

    // Identity
    public var architectures: [String]
    public var modelType: String
    public var textModelType: String
    public var dtype: String
    /// The quantizer's own recipe name, from `quantization_config.quant_method`.
    ///
    /// Nothing reads it, and it stays anyway: `Inkling2CheckpointIdentity`
    /// fingerprints this struct by REFLECTION, so removing a field changes
    /// `configStructure` and silently un-validates every checkout of the
    /// published checkpoint (the engine then refuses to load it until
    /// `dynamoe_inkling2_accept_unvalidated_checkpoint` is set). Deleting an
    /// unread field is therefore a change to the gate, not a tidy-up, and the
    /// same is true of `padTokenID` below.
    public var quantizationMethod: String?

    // Text geometry
    public var hiddenSize: Int
    public var numHiddenLayers: Int
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var headDim: Int
    public var swaNumAttentionHeads: Int
    public var swaNumKeyValueHeads: Int
    public var swaHeadDim: Int
    public var slidingWindowSize: Int
    public var vocabSize: Int
    public var unpaddedVocabSize: Int
    public var maxPositionEmbeddings: Int
    public var rmsNormEps: Float
    public var convKernelSize: Int
    /// Number of convolution state bundles per visit: K, V, post-attention, post-MLP.
    public var numberOfConvStates: Int
    /// Whether the Q/O projections carry a bias. False on this checkpoint, and
    /// the catalog has no slot for a bias tensor, so a checkpoint declaring one
    /// is refused rather than loaded without it.
    public var qBias: Bool
    public var oBias: Bool
    /// Value normalization is gamma-free in the reference
    /// (`use_value_norm_no_gamma`); a checkpoint with a learned gamma would need
    /// a tensor this catalog does not know.
    public var useValueNormNoGamma: Bool

    // Relative attention
    public var dRel: Int
    public var relExtent: Int
    public var logScalingNFloor: Int
    public var logScalingAlpha: Float
    public var qkL2ClipThreshold: Float
    public var relL2ClipThreshold: Float

    // Layer kinds
    public var layerTypes: [String]
    public var localLayerIDs: [Int]
    public var nLayersPerAttnResBlock: Int
    public var attnResNormalizeValues: Bool

    // Loop
    public var loopCoreStart: Int
    public var loopCoreEnd: Int
    public var numPasses: Int
    public var gateRank: Int
    /// The reference's own flag. False here: the VARIABLE-loop research
    /// checkpoint is a different model, and its config must be refused rather
    /// than run with a fixed schedule.
    public var isVariableLoop: Bool

    // MoE
    public var numRoutedExperts: Int
    public var numExpertsPerToken: Int
    public var numSharedExperts: Int
    /// The routed experts' intermediate width (the reference's
    /// `moe_intermediate_size`; the config's `intermediate_size`).
    public var moeIntermediateSize: Int
    public var routeScale: Float
    public var mlpGateSoftcap: Float
    public var mlpUpSoftcap: Float
    public var scoringFunction: String
    public var useGateBias: Bool

    // Output
    public var finalLogitSoftcapping: Float

    // Tokenizer
    //
    // `eos_token_id` and `image_token_id` are the two the graph needs: the first
    // ends a turn (every id it publishes does), the second is the placeholder
    // the vision expansion replaces. `pad_token_id` has no reader in this port
    // and is kept for the reason `quantizationMethod` documents: it is part of
    // the config fingerprint, so dropping it moves the identity of the
    // validated checkpoint.
    public var eosTokenIDs: [Int]
    public var padTokenID: Int
    public var imageTokenID: Int

    /// The FIRST end id, for callers that stop on one. The sampler reads
    /// every id in `eosTokenIDs`: a checkpoint may publish more than one.
    public var eosTokenID: Int { eosTokenIDs.first ?? -1 }

    // Vision (validated here, executed in a later phase)
    public var vision: Inkling2VisionSpec?

    // DSpark sidecar (validated here, executed in a later phase)
    public var mtp: Inkling2MTPSpec?

    // MARK: Derived counts

    /// Visits executed per token: 24 physical layers + 2 extra passes of 12 core layers.
    ///
    /// SATURATES rather than trapping: both terms come from a downloaded config,
    /// and `validate` refuses a schedule whose visit total does not fit a number
    /// by name. The subtraction is written as a comparison first because
    /// `Int.min - 1` is the trap this exists to avoid.
    public var executedVisitCount: Int {
        let extraPasses = numPasses > 0 ? numPasses - 1 : 0
        let (looped, loopedOverflow) = coreLayerCount.multipliedReportingOverflow(by: extraPasses)
        guard !loopedOverflow else { return Int.max }
        let (visits, sumOverflow) = numHiddenLayers.addingReportingOverflow(looped)
        return sumOverflow ? Int.max : visits
    }

    /// The core's span, saturating for the same reason: `validate` range-checks
    /// the bounds, but a caller holding an unvalidated config must not trap.
    public var coreLayerCount: Int {
        let (span, overflow) = loopCoreEnd.subtractingReportingOverflow(loopCoreStart)
        guard !overflow else { return Int.max }
        return max(0, span)
    }

    /// Every visit's plan, in execution order. Throws when the loop bounds are
    /// not on block boundaries, because a loop that starts mid-block would
    /// restart the residual stack from a state that is not a block boundary.
    public func makeVisitPlan() throws -> [Inkling2VisitPlan] {
        // The size is refused BEFORE anything is appended. `validate` holds a
        // decoded config to the same bound, and this is the arm for a caller
        // that skipped it: the memory plan builds the schedule before the
        // checkpoint-identity gate runs, so an absurd pass count used to be
        // allocated for a model that would never have loaded.
        guard executedVisitCount <= Self.maximumExecutedVisits else {
            throw Inkling2ConfigError.invalidField(
                "loop_config.num_passes",
                "\(numPasses) passes over \(loopCoreStart)...\(loopCoreEnd) execute "
                    + "\(executedVisitCount) layer visits; this engine runs at most "
                    + "\(Self.maximumExecutedVisits)"
            )
        }
        let block = max(1, nLayersPerAttnResBlock)
        guard loopCoreStart > 0, loopCoreStart % block == 0 else {
            throw Inkling2ConfigError.invalidField(
                "loop_config.core_start", "\(loopCoreStart) must be a positive multiple of \(block)"
            )
        }
        guard loopCoreEnd % block == 0 else {
            throw Inkling2ConfigError.invalidField(
                "loop_config.core_end", "\(loopCoreEnd) must be a multiple of \(block)"
            )
        }
        guard loopCoreEnd <= numHiddenLayers else {
            throw Inkling2ConfigError.inconsistentLayout(
                "loop_config.core_end \(loopCoreEnd) is past num_hidden_layers \(numHiddenLayers)"
            )
        }
        // A bound BELOW the start makes `loopCoreStart..<loopCoreEnd` trap as
        // soon as the range is formed. The bounds are public vars, so a decoded
        // config can be mutated into this after `validate` has seen it, and a
        // caller holding one must be refused by name instead.
        guard loopCoreEnd >= loopCoreStart else {
            throw Inkling2ConfigError.inconsistentLayout(
                "loop_config.core_end \(loopCoreEnd) is before core_start \(loopCoreStart)"
            )
        }
        guard numPasses >= 1 else {
            throw Inkling2ConfigError.invalidField("loop_config.num_passes", "must be at least 1")
        }
        var plan: [Inkling2VisitPlan] = []
        var slot = 0
        func append(_ layer: Int, pass: Int) {
            let inCore = layer >= loopCoreStart && layer < loopCoreEnd
            plan.append(
                Inkling2VisitPlan(
                    visit: plan.count,
                    physicalLayer: layer,
                    pass: inCore ? pass + 1 : 0,
                    cacheSlot: slot,
                    isFullAttention: !isLocalLayer(layer),
                    hasMessageControllers: inCore,
                    attentionInputLayer: layer > 0 ? layer : nil
                )
            )
            slot += 1
        }
        for layer in 0..<loopCoreStart { append(layer, pass: 0) }
        // An EMPTY core answers the same plan whatever the pass count, and
        // `numPasses` is bounded only through `executedVisitCount`, which is
        // `numHiddenLayers` when the span is zero -- so `Int.max` passes would
        // iterate for ever over an empty range. `end >= start` is deliberately
        // allowed above for a caller that skipped `validate`, which is exactly
        // the caller that can carry such a pair.
        if loopCoreStart < loopCoreEnd {
            for pass in 0..<numPasses {
                for layer in loopCoreStart..<loopCoreEnd { append(layer, pass: pass) }
            }
        }
        for layer in loopCoreEnd..<numHiddenLayers { append(layer, pass: 0) }
        return plan
    }

    /// True when a physical layer attends over a bounded window ring rather than
    /// a growing cache. `local_layer_ids` is the published authority; the
    /// derived `layer_types` default (`hybrid` every sixth layer) agrees with it,
    /// so a config that publishes only one of them still answers the same.
    public func isLocalLayer(_ layer: Int) -> Bool {
        if !localLayerIDs.isEmpty {
            return localLayerIDs.contains(layer)
        }
        if layer < layerTypes.count,
           let sliding = Inkling2Config.isSlidingLayerType(layerTypes[layer]) {
            return sliding
        }
        let block = max(1, nLayersPerAttnResBlock)
        return (layer + 1) % block != 0
    }

    /// The KV row width one visit holds: K and V are the same width, and a
    /// sliding layer packs its rows at the SWA geometry rather than the
    /// full-attention one.
    ///
    /// This is a rule and not an observation, which is why it lives here. A
    /// visit's ring is reserved at this width and its convolution history is
    /// pushed at this width, so a driver that used the full-attention width for
    /// a sliding visit would resize that ring and copy past the row it wrote --
    /// and the published checkpoint's two geometries are EQUAL, so the two
    /// spellings agree there and disagree only on the config that finds the
    /// bug.
    public func kvWidth(forLayer layer: Int) -> Int {
        isLocalLayer(layer)
            ? swaNumKeyValueHeads * swaHeadDim
            : numKeyValueHeads * headDim
    }

    /// Whether one `layer_types` entry names a bounded window ring, or nil for a
    /// spelling this port does not know.
    ///
    /// TWO vocabularies reach the field: the checkpoint's own (`hybrid` /
    /// `hybrid_sliding`) and HF's (`full_attention` / `sliding_attention`), and
    /// `validate` accepts all four. `isLocalLayer` used to test only the first,
    /// so a config written in the HF spelling loaded and ran as ALL full
    /// attention -- six times the KV, the wrong branch, and a `missingWeight`
    /// several layers later that named a projection nobody had asked for.
    public static func isSlidingLayerType(_ type: String) -> Bool? {
        switch type {
        case "hybrid_sliding", "sliding_attention": return true
        case "hybrid", "full_attention": return false
        default: return nil
        }
    }

    /// Physical layers that own a growing full-attention cache.
    public var fullAttentionLayers: [Int] {
        (0..<numHiddenLayers).filter { !isLocalLayer($0) }
    }

    /// The reference's derived `layer_types`, which is also what the checkpoint
    /// publishes as `local_layer_ids`.
    public var derivedLayerTypes: [String] {
        let block = max(1, nLayersPerAttnResBlock)
        return (0..<numHiddenLayers).map { (($0 + 1) % block == 0) ? "hybrid" : "hybrid_sliding" }
    }

    /// Bytes one token of KV costs a single FULL-ATTENTION visit: K and V, every
    /// KV head, `headDim` wide, at BF16/FP16.
    ///
    /// The `numKeyValueHeads` factor is not optional: this priced `2 * headDim *
    /// 2`, i.e. ONE head's K and V, which is eight times under at the published
    /// geometry (8 KV heads of 128). Nothing read it -- `Inkling2MemoryPlan`
    /// prices the same term with the head count in `bytesPerPosition` -- so the
    /// error could not surface, which is exactly why a dead figure that
    /// disagrees with the live one is worth correcting rather than leaving for
    /// the next reader to trust.
    public var kvBytesPerTokenPerFullVisit: Int { 2 * numKeyValueHeads * headDim * 2 }

    // MARK: Loading

    /// Cheap identity probe used by discovery before the full decode runs.
    public static func identifies(_ object: [String: Any]) -> Bool {
        let root = Inkling2JSON(object)
        let text = root.object("text_config")
        let types = [root.string("model_type"), text?.string("model_type")].compactMap { $0?.lowercased() }
        let archs = (root.strings("architectures") ?? []).map { $0.lowercased() }
        return types.contains { $0.hasPrefix("inkling2") || $0.hasPrefix("inkling_2") }
            || archs.contains { $0.contains("inkling2") || $0.contains("inkling_2") }
    }

    public static func decode(jsonData: Data) throws -> Inkling2Config {
        guard let object = try? JSONSerialization.jsonObject(with: jsonData) as? [String: Any] else {
            throw Inkling2ConfigError.invalidField("config.json", "not a JSON object")
        }
        return try decode(object: object)
    }

    public static func decode(contentsOf url: URL) throws -> Inkling2Config {
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw Inkling2ConfigError.missingField("config.json (\(error.localizedDescription))")
        }
        return try decode(jsonData: data)
    }

    public static func decode(object: [String: Any]) throws -> Inkling2Config {
        guard identifies(object) else { throw Inkling2ConfigError.notInkling2 }
        let root = Inkling2JSON(object)
        try refuseUnknownKeys(in: root, allowing: Self.rootKeys, where: "config.json")
        // A wrong-TYPED optional value used to be erased by the `?? default` at
        // the call site, so the field's refusal was unreachable. Checked here,
        // once per object, before any of those call sites runs.
        try Inkling2JSON.refuseMalformedOptionalFields(in: root, where: "config.json")
        guard let text = root.object("text_config") else {
            throw Inkling2ConfigError.missingField("text_config")
        }
        try refuseUnknownKeys(in: text, allowing: Self.textKeys, where: "text_config")
        try Inkling2JSON.refuseMalformedOptionalFields(in: text, where: "text_config")
        // Allow-listed because the checkpoint may carry it, but this graph has
        // SEPARATE embed and unembed tensors: a checkpoint that ties them is a
        // different model, and running it here would unembed with the
        // embedding's weights. Only `true` is refused; `false` and an absent
        // key are this model.
        if root.bool("tie_word_embeddings") == true || text.bool("tie_word_embeddings") == true {
            throw Inkling2ConfigError.invalidField(
                "tie_word_embeddings",
                "true: this checkpoint's embed and unembed tensors are separate"
            )
        }

        func requireInt(_ json: Inkling2JSON, _ key: String, where where_: String) throws -> Int {
            guard let value = json.int(key) else {
                throw Inkling2ConfigError.missingField("\(where_).\(key)")
            }
            return value
        }

        let loop = text.object("loop_config") ?? Inkling2JSON([:])
        try refuseUnknownKeys(in: loop, allowing: Self.loopKeys, where: "text_config.loop_config")
        try Inkling2JSON.refuseMalformedOptionalFields(in: loop, where: "text_config.loop_config")
        // The feed-forward is SwiGLU with softcaps, so the activation is not a
        // knob here. `hidden_act` is allow-listed because a real checkpoint
        // publishes it, but an allow-listed key nothing READS is exactly what
        // this file's header forbids: it would load clean, pass validation and
        // be answered by whatever this decoder happens to compute. Checked by
        // name instead, so a `gelu` checkpoint is a load error.
        if let activation = text.string("hidden_act") {
            guard Self.supportedActivations.contains(activation.lowercased()) else {
                throw Inkling2ConfigError.invalidField(
                    "hidden_act",
                    "'\(activation)' is not the SwiGLU activation this decoder implements"
                )
            }
        }

        let numHiddenLayers = try requireInt(text, "num_hidden_layers", where: "text_config")
        // Bounded BEFORE it sizes anything: a negative count traps in the
        // `0..<numHiddenLayers` default below (a Range needs lower <= upper) and
        // an absurd one is a corrupt file that would allocate for it, both
        // ahead of `validate`, which is where the count is otherwise checked.
        guard numHiddenLayers > 0, numHiddenLayers <= 1_000 else {
            throw Inkling2ConfigError.invalidField(
                "num_hidden_layers",
                "\(numHiddenLayers) is not a layer count this engine can run (1...1000)"
            )
        }
        let hiddenSize = try requireInt(text, "hidden_size", where: "text_config")
        let numAttentionHeads = try requireInt(text, "num_attention_heads", where: "text_config")
        let numKeyValueHeads = try requireInt(text, "num_key_value_heads", where: "text_config")
        let headDim = try requireInt(text, "head_dim", where: "text_config")
        let vocabSize = try requireInt(text, "vocab_size", where: "text_config")
        let blockSize = text.int("n_layers_per_attn_res_block") ?? 6
        let layerTypes = text.strings("layer_types")
            ?? (0..<numHiddenLayers).map { (($0 + 1) % max(1, blockSize) == 0) ? "hybrid" : "hybrid_sliding" }
        // Two fields can say which layers are local, and `isLocalLayer` prefers
        // `local_layer_ids`. Only checked when BOTH were published: the derived
        // default above is not a statement about the checkpoint, so a config
        // carrying only ids must not be refused against a guess.
        if text.has("layer_types"), let ids = text.ints("local_layer_ids"), !ids.isEmpty {
            let local = Set(ids)
            for (layer, type) in layerTypes.enumerated() {
                guard let sliding = Self.isSlidingLayerType(type) else { continue }
                if sliding != local.contains(layer) {
                    throw Inkling2ConfigError.inconsistentLayout(
                        "layer_types says layer \(layer) is \(type) but local_layer_ids "
                            + "says it is \(local.contains(layer) ? "local" : "full")"
                    )
                }
            }
        }

        var visionSpec: Inkling2VisionSpec?
        if let visionJSON = root.object("vision_config") {
            visionSpec = try Inkling2VisionSpec.decode(visionJSON, textHiddenSize: hiddenSize)
        }

        // Log-scaled attention's two numbers, resolved together because either
        // alone is a different model. `tau = 1 + alpha * log(max((p + 1) / floor, 1))`,
        // so `alpha == 0` is `tau == 1`: SCALING OFF. A checkpoint that declares
        // a floor (scaling is on) but no alpha used to take `?? 0` and quietly
        // run unscaled -- the published pair is `8192` and `0.1`, which is a
        // 1.2502 query scale at 100k positions. A floor of 0 is the checkpoint
        // saying it does not scale, and there alpha is meaningless.
        let logScalingNFloor = text.int("log_scaling_n_floor") ?? 0
        let publishedAlpha = text.float("log_scaling_alpha")
        let logScalingAlpha: Float
        if logScalingNFloor > 0 {
            guard let publishedAlpha else {
                throw Inkling2ConfigError.missingField(
                    "text_config.log_scaling_alpha (log_scaling_n_floor is "
                        + "\(logScalingNFloor), so attention IS log-scaled and a missing "
                        + "coefficient would run it unscaled)"
                )
            }
            logScalingAlpha = publishedAlpha
        } else {
            logScalingAlpha = publishedAlpha ?? 0
        }

        // The loop's bounds, resolved ONCE: they are the schedule's own numbers
        // and the sidecar's target ids are visit indices, so the two have to be
        // read from the same values.
        let coreStart = try Self.agreed(
            loop, "core_start", text, "loop_layer_index_start", { $0.int($1) }
        ) ?? 0
        let coreEnd = try Self.agreed(
            loop, "core_end", text, "loop_layer_index_end", { $0.int($1) }
        ) ?? numHiddenLayers
        let passes = try Self.agreed(
            loop, "num_passes", text, "loop_num_passes", { $0.int($1) }
        ) ?? 1
        let gateRank = try Self.agreed(
            loop, "gate_rank", text, "loop_gate_rank", { $0.int($1) }
        ) ?? 0
        // Checked arithmetic: a config is a downloaded file, and a value that
        // traps here is a crash on the load path instead of the named refusal
        // every other field gets.
        let (rawSpan, spanOverflow) = coreEnd.subtractingReportingOverflow(coreStart)
        let (rawTail, tailOverflow) = numHiddenLayers.subtractingReportingOverflow(coreEnd)
        let loopPasses = max(1, passes)
        let (coreVisits, coreOverflow) = max(0, rawSpan).multipliedReportingOverflow(by: loopPasses)
        let (withHead, headOverflow) = max(0, coreStart).addingReportingOverflow(coreVisits)
        let (executedVisits, sumOverflow) = withHead.addingReportingOverflow(max(0, rawTail))
        guard !spanOverflow, !tailOverflow, !coreOverflow, !headOverflow, !sumOverflow else {
            throw Inkling2ConfigError.invalidField(
                "loop_config",
                "the loop bounds (\(coreStart)...\(coreEnd) x \(loopPasses) passes over \(numHiddenLayers) layers) "
                    + "execute more visits than a number can represent"
            )
        }

        var mtpSpec: Inkling2MTPSpec?
        if let mtpJSON = root.object("mtp_config") {
            mtpSpec = try Inkling2MTPSpec.decode(mtpJSON, textVisits: executedVisits)
        }

        let config = Inkling2Config(
            architectures: root.strings("architectures") ?? ["Inkling2LoopForConditionalGeneration"],
            modelType: root.string("model_type") ?? "inkling2_loop",
            textModelType: text.string("model_type") ?? "inkling2_loop_text",
            dtype: root.string("dtype") ?? root.string("torch_dtype") ?? "bfloat16",
            quantizationMethod: root.object("quantization_config")?.string("quant_method"),
            hiddenSize: hiddenSize,
            numHiddenLayers: numHiddenLayers,
            numAttentionHeads: numAttentionHeads,
            numKeyValueHeads: numKeyValueHeads,
            headDim: headDim,
            swaNumAttentionHeads: text.int("swa_num_attention_heads") ?? numAttentionHeads,
            swaNumKeyValueHeads: text.int("swa_num_key_value_heads") ?? numKeyValueHeads,
            swaHeadDim: text.int("swa_head_dim") ?? headDim,
            slidingWindowSize: try Self.agreed(
                text, "sliding_window_size", text, "sliding_window", { $0.int($1) }
            ) ?? 0,
            vocabSize: vocabSize,
            unpaddedVocabSize: text.int("unpadded_vocab_size") ?? vocabSize,
            // NOT `agreed`. `max_position_embeddings` is a MODEL field and
            // `model_max_length` is a TOKENIZER field, so a checkpoint may publish
            // both with different values (trained at 131072 with a tokenizer that
            // reports 1048576) and refusing that pair as contradictory was wrong.
            // The model's own declaration wins; the tokenizer's is the fallback
            // because it is the only context a flat `inference/config.json` may
            // carry (the published checkpoint is exactly that case).
            maxPositionEmbeddings: text.int("max_position_embeddings")
                ?? text.int("model_max_length") ?? 0,
            rmsNormEps: text.float("rms_norm_eps") ?? 1e-6,
            convKernelSize: try Self.agreed(
                text, "conv_kernel_size", text, "sconv_kernel_size", { $0.int($1) }
            ) ?? 4,
            numberOfConvStates: text.int("number_of_conv_states") ?? 4,
            qBias: text.bool("q_bias") ?? false,
            oBias: text.bool("o_bias") ?? false,
            useValueNormNoGamma: text.bool("use_value_norm_no_gamma") ?? true,
            dRel: text.int("d_rel") ?? 0,
            relExtent: text.int("rel_extent") ?? 0,
            logScalingNFloor: logScalingNFloor,
            logScalingAlpha: logScalingAlpha,
            qkL2ClipThreshold: text.float("qk_l2_clip_threshold") ?? 0,
            relL2ClipThreshold: text.float("rel_l2_clip_threshold") ?? 0,
            layerTypes: layerTypes,
            localLayerIDs: text.ints("local_layer_ids") ?? [],
            nLayersPerAttnResBlock: blockSize,
            attnResNormalizeValues: text.bool("attn_res_normalize_values") ?? true,
            loopCoreStart: coreStart,
            loopCoreEnd: coreEnd,
            numPasses: passes,
            gateRank: gateRank,
            isVariableLoop: loop.bool("is_varloop") ?? false,
            numRoutedExperts: try Self.agreed(
                text, "n_routed_experts", text, "num_local_experts", { $0.int($1) }
            ) ?? 0,
            numExpertsPerToken: text.int("num_experts_per_tok") ?? 0,
            numSharedExperts: text.int("n_shared_experts") ?? 0,
            // Both spellings exist in the wild and they mean the same width here,
            // so they are resolved like every other alias: two that DISAGREE are
            // refused rather than silently preferring the dense name.
            moeIntermediateSize: try Self.agreed(
                text, "intermediate_size", text, "moe_intermediate_size", { $0.int($1) }
            ) ?? 0,
            routeScale: try Self.resolveRouteScale(text),
            mlpGateSoftcap: text.float("mlp_gate_softcap") ?? 4,
            mlpUpSoftcap: text.float("mlp_up_softcap") ?? 25,
            scoringFunction: text.string("scoring_func") ?? "sigmoid",
            useGateBias: text.bool("use_gate_bias") ?? true,
            finalLogitSoftcapping: text.float("final_logit_softcapping") ?? 30,
            eosTokenIDs: tokenIDs(root, "eos_token_id") ?? tokenIDs(text, "eos_token_id") ?? [-1],
            padTokenID: tokenID(root, "pad_token_id") ?? 0,
            imageTokenID: root.int("image_token_id") ?? 200054,
            vision: visionSpec,
            mtp: mtpSpec
        )
        try config.validate()
        return config
    }

    /// Every id under one token field, whether the checkpoint spells it as a
    /// list or a scalar. The whole list matters: `eos_token_id: [200006, 200007]`
    /// is a checkpoint with two end ids, and keeping only the first stops a turn
    /// on one of them.
    private static func tokenIDs(_ json: Inkling2JSON, _ key: String) -> [Int]? {
        if let list = json.ints(key), !list.isEmpty { return list }
        if let single = json.int(key) { return [single] }
        return nil
    }

    private static func tokenID(_ json: Inkling2JSON, _ key: String) -> Int? {
        tokenIDs(json, key)?.first
    }

    static func refuseUnknownKeys(in json: Inkling2JSON, allowing allowed: Set<String>, where where_: String) throws {
        let unknown = json.unknownKeys(allowing: allowed)
        if let first = unknown.first {
            throw Inkling2ConfigError.unknownField(first, where_)
        }
    }

    /// One value under two spellings.
    ///
    /// A checkpoint publishes either the family's name or the HF-style alias
    /// for several fields. Taking the first present spelling silently answered
    /// one of two stated values when both were there, so two that DISAGREE are
    /// refused: whichever the decoder picked would be a number the checkpoint
    /// did not unambiguously state.
    static func agreed<T: Equatable>(
        _ first: Inkling2JSON, _ firstKey: String,
        _ second: Inkling2JSON, _ secondKey: String,
        _ read: (Inkling2JSON, String) -> T?
    ) throws -> T? {
        let a = read(first, firstKey)
        let b = read(second, secondKey)
        if let a, let b, a != b {
            throw Inkling2ConfigError.invalidField(
                "\(firstKey)/\(secondKey)",
                "the checkpoint states both \(firstKey)=\(a) and \(secondKey)=\(b); one value is expected"
            )
        }
        return a ?? b
    }

    /// Hard invariants: anything failing here means no plan can be built.
    func validate() throws {
        guard hiddenSize > 0 else {
            throw Inkling2ConfigError.invalidField("hidden_size", "must be positive")
        }
        guard numHiddenLayers > 0 else {
            throw Inkling2ConfigError.invalidField("num_hidden_layers", "must be positive")
        }
        // The attention-residual block size drives every residual grouping and
        // the derived `layer_types`, so a zero or negative value would make
        // `% block` a trap or silently collapse the schedule.
        guard nLayersPerAttnResBlock >= 1 else {
            throw Inkling2ConfigError.invalidField(
                "n_layers_per_attn_res_block", "must be at least 1"
            )
        }
        // The loop's bounds are range-checked BEFORE anything derives from them:
        // `executedVisitCount` multiplies the core's span by the pass count, and
        // a bound at Int.min or Int.max trapped there before this check ran.
        guard numPasses >= 1, loopCoreStart > 0, loopCoreEnd > loopCoreStart, loopCoreEnd <= numHiddenLayers else {
            throw Inkling2ConfigError.invalidField(
                "loop_config",
                "core_start \(loopCoreStart) < core_end \(loopCoreEnd) <= \(numHiddenLayers) with num_passes >= 1"
            )
        }
        // The range check bounds the span but not its repetition, so the visit
        // total is computed with checked arithmetic and refused by name.
        let (loopedVisits, loopedOverflow) = (loopCoreEnd - loopCoreStart)
            .multipliedReportingOverflow(by: numPasses - 1)
        let (visitTotal, visitOverflow) = numHiddenLayers.addingReportingOverflow(loopedVisits)
        guard !loopedOverflow, !visitOverflow else {
            throw Inkling2ConfigError.invalidField(
                "loop_config",
                "\(loopCoreStart)...\(loopCoreEnd) x \(numPasses) passes over \(numHiddenLayers) layers "
                    + "execute more visits than a number can represent"
            )
        }
        // A representable total can still be absurd, and this is the field that
        // was never bounded while `num_hidden_layers` was: the schedule is one
        // entry a visit, `makeVisitPlan` builds it, and the memory plan builds
        // it BEFORE the checkpoint identity gate runs, so a pass count with a
        // legal floor for everything else allocated the schedule for a model
        // nobody could run.
        guard visitTotal <= Self.maximumExecutedVisits else {
            throw Inkling2ConfigError.invalidField(
                "loop_config.num_passes",
                "\(numPasses) passes over \(loopCoreStart)...\(loopCoreEnd) execute \(visitTotal) "
                    + "layer visits; this engine runs at most \(Self.maximumExecutedVisits)"
            )
        }
        // The convolution state is a fixed term that multiplies the visit count
        // by the kernel depth, so the depth is priced below too; a kernel shorter
        // than two taps is not a convolution at all.
        guard convKernelSize >= 2 else {
            throw Inkling2ConfigError.invalidField("conv_kernel_size", "must be at least 2")
        }
        // The context the plan prices and the cache is provisioned for, so it has
        // to be a STATED number, and one a plan can represent. A config declaring
        // neither spelling decodes to 0, and `affordableContextLength` clamps that
        // to ONE position: every turn is then refused with "shorten the prompt or
        // the attachments", advice that cannot help and names the wrong cause.
        guard maxPositionEmbeddings >= 1 else {
            throw Inkling2ConfigError.invalidField(
                "max_position_embeddings / model_max_length",
                "the checkpoint states neither, so no context length can be provisioned"
            )
        }
        // A declared context is multiplied by the visit count and a per-token
        // record before anything is allocated, and a value near `Int.max` trapped
        // inside `Inkling2MemoryPlan.make` rather than refusing. The bound is the
        // arithmetic: with the widest storage the plan prices (4 bytes an element)
        // and eight times headroom for the terms that are linear in the same
        // number (staging, rings, one chunk's messages), for the fixed terms
        // added to them, and for the convolution depth each visit multiplies
        // them by, a context that passes here cannot overflow that sum.
        //
        // Every factor is CHECKED, and both attention geometries are in it: the
        // head counts are only range-checked below, so `2 * kvHeads * headDim`
        // could overflow inside this guard, and the plan prices the sliding
        // window's record as well as the full one.
        func record(_ factors: [Int]) -> Int? {
            var product = 1
            for factor in factors {
                let (next, overflow) = product.multipliedReportingOverflow(by: factor)
                if overflow { return nil }
                product = next
            }
            return product
        }
        let widestRecord = record([
            2, max(1, numKeyValueHeads), max(1, headDim), MemoryLayout<Float>.stride
        ]).flatMap { full in
            record([
                2, max(1, swaNumKeyValueHeads), max(1, swaHeadDim), MemoryLayout<Float>.stride
            ]).flatMap { sliding in
                record([max(1, hiddenSize), 8, convKernelSize - 1]).map { hidden in
                    max(full, sliding, hidden)
                }
            }
        }
        guard let widestRecord,
              case let (perVisit, perVisitOverflow) = maxPositionEmbeddings
                .multipliedReportingOverflow(by: widestRecord),
              case let (growing, growingOverflow) = perVisit
                .multipliedReportingOverflow(by: max(1, visitTotal)),
              !perVisitOverflow, !growingOverflow, growing <= Int.max / 8 else {
            throw Inkling2ConfigError.invalidField(
                "max_position_embeddings",
                "\(maxPositionEmbeddings) positions price past what a memory plan can represent"
            )
        }
        guard headDim > 0, numAttentionHeads > 0, numKeyValueHeads > 0,
              numAttentionHeads % numKeyValueHeads == 0 else {
            throw Inkling2ConfigError.invalidField(
                "num_attention_heads/num_key_value_heads",
                "\(numAttentionHeads) heads over \(numKeyValueHeads) KV heads must be a positive multiple"
            )
        }
        guard swaHeadDim > 0, swaNumAttentionHeads > 0, swaNumKeyValueHeads > 0,
              swaNumAttentionHeads % swaNumKeyValueHeads == 0 else {
            throw Inkling2ConfigError.invalidField(
                "swa_num_attention_heads/swa_num_key_value_heads",
                "\(swaNumAttentionHeads) heads over \(swaNumKeyValueHeads) KV heads must be a positive multiple"
            )
        }
        guard vocabSize > 0, unpaddedVocabSize > 0, unpaddedVocabSize <= vocabSize else {
            throw Inkling2ConfigError.invalidField(
                "unpadded_vocab_size",
                "\(unpaddedVocabSize) must be in 1...\(vocabSize) (the checkpoint pads the unembedding)"
            )
        }
        guard layerTypes.count == numHiddenLayers else {
            throw Inkling2ConfigError.inconsistentLayout(
                "layer_types has \(layerTypes.count) entries for \(numHiddenLayers) layers"
            )
        }
        let known = Set(["hybrid", "hybrid_sliding", "full_attention", "sliding_attention"])
        if let bad = layerTypes.first(where: { !known.contains($0) }) {
            throw Inkling2ConfigError.invalidField("layer_types", "unknown layer type '\(bad)'")
        }
        if !localLayerIDs.isEmpty {
            if let bad = localLayerIDs.first(where: { $0 < 0 || $0 >= numHiddenLayers }) {
                throw Inkling2ConfigError.inconsistentLayout(
                    "local_layer_ids contains \(bad), outside 0..<\(numHiddenLayers)"
                )
            }
            if Set(localLayerIDs).count != localLayerIDs.count {
                throw Inkling2ConfigError.inconsistentLayout("local_layer_ids contains duplicates")
            }
        }
        // A local layer keeps a bounded ring and a zero window would make it
        // attend over nothing at all. A config with NO local layer provisions
        // no ring and never reads the window, so it need not publish one --
        // requiring it refused a legal fully-attentive checkpoint.
        if (0..<numHiddenLayers).contains(where: { isLocalLayer($0) }) {
            guard slidingWindowSize > 0 else {
                throw Inkling2ConfigError.invalidField("sliding_window_size", "must be positive")
            }
        }
        guard !qBias, !oBias else {
            throw Inkling2ConfigError.invalidField(
                "q_bias/o_bias",
                "a biased Q or O projection is not the checkpoint's shape and has no tensor role here"
            )
        }
        guard useValueNormNoGamma else {
            throw Inkling2ConfigError.invalidField(
                "use_value_norm_no_gamma",
                "false: a learned value-norm gamma is not in this checkpoint's tensor set"
            )
        }
        // Three allow-listed fields the graph has exactly one answer for. They
        // are decoded because a real checkpoint publishes them, and checked
        // here because a non-default value would otherwise load clean and be
        // answered by the fixed rule this decoder happens to implement.
        guard scoringFunction.lowercased() == "sigmoid" else {
            throw Inkling2ConfigError.invalidField(
                "scoring_func",
                "'\(scoringFunction)' is not the sigmoid router this decoder implements"
            )
        }
        guard useGateBias else {
            throw Inkling2ConfigError.invalidField(
                "use_gate_bias",
                "false: the router always applies its bias tensor in this graph"
            )
        }
        guard attnResNormalizeValues else {
            throw Inkling2ConfigError.invalidField(
                "attn_res_normalize_values",
                "false: the attention-residual read always RMS-normalizes its rows"
            )
        }
        guard numberOfConvStates == 4 else {
            throw Inkling2ConfigError.invalidField(
                "number_of_conv_states",
                "\(numberOfConvStates): the graph has exactly four (K, V, post-attention, post-MLP) and a different count means a different graph"
            )
        }
        // (A note that used to sit here said the head widths must be the
        // kernel's multiple. Nothing enforces that and the kernels do not need
        // it: the tap loops index `taps[gid * tapCount + tap]` and
        // `dynamicTaps[head * tapCount + lag]`, never a head-major stride.)
        //
        // `rel_extent` and `sliding_window_size` are NOT required to be equal
        // here: the forward strides a layer's relative-distance bank at its own
        // kind's extent, so what has to hold is that each layer's published bank
        // is that wide -- which `Inkling2WeightCatalog.validate` checks per
        // layer, naming both fields when it fails. Forcing equality instead
        // would refuse a checkpoint whose per-layer banks legitimately match
        // their kind.
        guard dRel > 0, relExtent > 0 else {
            throw Inkling2ConfigError.invalidField(
                "d_rel/rel_extent", "both must be positive: relative attention is this model's only position signal"
            )
        }
        // `alpha > 0` rather than `>= 0`: this guard asserts that attention IS
        // log-scaled (it requires a floor), and `alpha == 0` is the coefficient
        // that turns it off -- `tau = 1 + 0 * log(...)` is 1 at every position.
        // Allowing it here let a config state scaling was on and answer unscaled.
        // NaN is refused by the same comparison, which is why it is spelled
        // `> 0` rather than `!(alpha <= 0)`.
        // A floor of 0 is the checkpoint saying it does NOT scale -- decode
        // resolves alpha to 0 there and the formula's `max(1, floor)` never
        // reads it -- so requiring a positive floor made that branch
        // unreachable: every floor-0 config was refused here. The sign rules
        // apply only when a floor is published; alpha's finiteness is checked
        // either way, because a NaN coefficient is not a number the checkpoint
        // meant even where it is unread.
        guard logScalingNFloor >= 0, logScalingAlpha.isFinite,
              logScalingNFloor == 0 || logScalingAlpha > 0 else {
            throw Inkling2ConfigError.invalidField(
                "log_scaling_n_floor/log_scaling_alpha",
                "\(logScalingNFloor)/\(logScalingAlpha): a floor of 0 means log scaling is off; "
                    + "otherwise the floor and alpha must both be positive "
                    + "(zero alpha is log scaling turned off, which the floor contradicts)"
            )
        }
        // Finite as well as positive: `Inkling2JSON.float` turns an oversized
        // number (or the string "inf") into +infinity, and `min(inf / (norm +
        // eps), 1)` is always 1 -- a checkpoint that declared a clip would run
        // UNCLIPPED, silently. Every other float knob that divides or multiplies
        // (routeScale, the softcaps, rmsNormEps, logScalingAlpha) is checked the
        // same way.
        guard qkL2ClipThreshold.isFinite, qkL2ClipThreshold > 0,
              relL2ClipThreshold.isFinite, relL2ClipThreshold > 0 else {
            throw Inkling2ConfigError.invalidField(
                "qk_l2_clip_threshold/rel_l2_clip_threshold",
                "\(qkL2ClipThreshold)/\(relL2ClipThreshold): both must be positive and finite"
            )
        }
        guard numRoutedExperts > 0, numExpertsPerToken > 0, numExpertsPerToken <= numRoutedExperts else {
            throw Inkling2ConfigError.invalidField(
                "num_experts_per_tok", "must be in 1...\(numRoutedExperts)"
            )
        }
        guard numSharedExperts == 0 else {
            // The graph has no shared expert; a checkpoint that declares one is
            // a different graph and its extra tensors would be unconsumed.
            throw Inkling2ConfigError.invalidField(
                "n_shared_experts",
                "\(numSharedExperts): this checkpoint has none and the graph has no shared-expert path"
            )
        }
        guard moeIntermediateSize > 0, moeIntermediateSize % 2 == 0 else {
            // w13 interleaves gate and up along its output dimension, so the
            // logical width is even by construction.
            throw Inkling2ConfigError.invalidField(
                "intermediate_size", "\(moeIntermediateSize) must be a positive even width"
            )
        }
        // The routed scale is a multiplier on the normalized expert weights, so
        // zero, a negative and a NaN are all "a scale the checkpoint did not
        // mean" and each one reaches the router unexamined otherwise. The
        // published value is 8.0; `<= 0` is false for NaN, which is why the
        // finite test is separate.
        guard routeScale.isFinite, routeScale > 0 else {
            throw Inkling2ConfigError.invalidField(
                "route_scale",
                "\(routeScale): the routed experts are multiplied by this, so it must be "
                    + "a positive finite number (the checkpoint publishes 8.0)"
            )
        }
        guard gateRank > 0 else {
            throw Inkling2ConfigError.invalidField("loop_config.gate_rank", "must be positive")
        }
        guard !isVariableLoop else {
            throw Inkling2ConfigError.invalidField(
                "loop_config.is_varloop",
                "true: this is the variable-loop research checkpoint, not the fixed-loop one this runtime implements"
            )
        }
        // Against the UNPADDED width: the sampler only ever sees
        // `unpaddedVocabSize` logits, so an EOS in the padding band is accepted
        // here and can never be produced -- the turn then runs to its length cap.
        guard eosTokenID >= 0, eosTokenID < unpaddedVocabSize else {
            throw Inkling2ConfigError.invalidField(
                "eos_token_id",
                "\(eosTokenID) is outside the vocabulary the sampler reads (0..<\(unpaddedVocabSize))"
            )
        }
        // EVERY id, not only the first: the turn is handed the whole list
        // (`Inkling2Turn` stops on `eosTokenIds.contains`) and `CompletionEngine`
        // clamps each to UInt32, so a -1 became token 0 and the turn ended the
        // first time the model drew it. A list is legal and a bad entry in it
        // must be refused by name, not clamped into a real token.
        for id in eosTokenIDs where id < 0 || id >= unpaddedVocabSize {
            throw Inkling2ConfigError.invalidField(
                "eos_token_id",
                "\(id) is outside the vocabulary the sampler reads "
                    + "(0..<\(unpaddedVocabSize)); every id in \(eosTokenIDs) must be inside it"
            )
        }
        if let vision {
            guard vision.textHiddenSize == hiddenSize else {
                throw Inkling2ConfigError.inconsistentLayout(
                    "vision_config.text_hidden_size \(vision.textHiddenSize) != text hidden_size \(hiddenSize)"
                )
            }
            // The aligner's two projections are `projection_hidden_dim` wide,
            // and the field defaults to 0: a zero-width aligner produces
            // all-zero output rather than failing, so a tower that declares one
            // is refused by name.
            guard vision.projectionHiddenDim > 0 else {
                throw Inkling2ConfigError.invalidField(
                    "vision_config.projection_hidden_dim",
                    "\(vision.projectionHiddenDim) is not a width; the aligner would produce all-zero output"
                )
            }
        }
        // The numbers a kernel DIVIDES by. `softcap(x, 0)` is `tanh(x / 0) * 0`:
        // every positive logit becomes 0 and a zero logit becomes NaN, so the
        // sampler reads a distribution that is not the model's. The two MLP
        // softcaps are the same rule one layer down. They are checked as finite
        // as well, because a config that spells `Infinity` is not a width either.
        guard rmsNormEps.isFinite, rmsNormEps > 0 else {
            throw Inkling2ConfigError.invalidField(
                "rms_norm_eps",
                "\(rmsNormEps) must be a positive number: rsqrt(mean + eps) is infinite for a zero row otherwise"
            )
        }
        guard finalLogitSoftcapping.isFinite, finalLogitSoftcapping > 0,
              mlpGateSoftcap.isFinite, mlpGateSoftcap > 0,
              mlpUpSoftcap.isFinite, mlpUpSoftcap > 0 else {
            throw Inkling2ConfigError.invalidField(
                "final_logit_softcapping/mlp_gate_softcap/mlp_up_softcap",
                "a softcap of \(finalLogitSoftcapping)/\(mlpGateSoftcap)/\(mlpUpSoftcap) "
                    + "divides by zero: tanh(x / cap) * cap turns a positive value into 0 and 0 into NaN"
            )
        }
        // The image token is an EMBEDDING row the prompt expansion writes, so it
        // has to be a row the table has. The default is a hard-coded id from the
        // published checkpoint; a different checkpoint that publishes a tower and
        // not this id would otherwise read past the embedding on its first
        // picture, silently (the kernels clamp the index).
        if vision != nil {
            guard imageTokenID >= 0, imageTokenID < vocabSize else {
                throw Inkling2ConfigError.invalidField(
                    "image_token_id",
                    "\(imageTokenID) is outside the embedding table (0..<\(vocabSize))"
                )
            }
        }
    }

    // MARK: Allowed keys

    /// The top-level keys this decoder understands. Everything else is refused
    /// by name, so a new checkpoint key is a load error rather than a graph that
    /// silently ignores it.
    ///
    /// `bos_token_id` and `transformers_version` are deliberately INERT rather
    /// than silently ignored: this prompt starts with a pinned prefix and reads
    /// no BOS id, and the Transformers version describes the file's producer,
    /// not the model. They stay allow-listed because the published checkpoint
    /// carries them, and refusing a legal download would be worse.
    /// `tie_word_embeddings` is the one key here that is checked: `decode`
    /// refuses a TIED checkpoint, whose embed and unembed tensors are one.
    static let rootKeys: Set<String> = [
        "architectures", "model_type", "dtype", "torch_dtype", "eos_token_id", "pad_token_id",
        "bos_token_id", "image_token_id", "text_config", "vision_config", "mtp_config",
        "quantization_config", "tie_word_embeddings", "transformers_version"
    ]

    /// The activations the mixture and MLP kernels implement: `silu` under its
    /// own name, or the spelling MaxText and some HF conversions publish.
    static let supportedActivations: Set<String> = ["silu", "swish"]

    /// `route_scale` is the checkpoint's spelling and `routed_scaling_factor` is
    /// HF's; both name the same multiplier, so both are read. Two that DISAGREE
    /// is a refusal rather than a precedence rule, because whichever one a
    /// loader picked would be a scale the checkpoint did not mean -- and
    /// defaulting an HF-spelled checkpoint to 1.0 answers it in prose with every
    /// routed expert multiplied by one.
    ///
    /// NEITHER spelling is a refusal for that same reason, and this case used to
    /// answer `1`. The published value is `8.0`, so a checkpoint that lost the
    /// key (a converter, a hand-edited config) loaded clean, validated and ran
    /// with every routed expert multiplied by one -- precisely the model the
    /// paragraph above says a default must not answer. Nothing else in the file
    /// implies the scale, so there is no honest value to fall back to.
    static func resolveRouteScale(_ text: Inkling2JSON) throws -> Float {
        let own = text.float("route_scale")
        let hf = text.float("routed_scaling_factor")
        switch (own, hf) {
        case (nil, nil):
            throw Inkling2ConfigError.missingField(
                "text_config.route_scale (or its HF spelling routed_scaling_factor)"
            )
        case (let value?, nil), (nil, let value?):
            return value
        case (let own?, let hf?):
            guard abs(own - hf) <= max(1e-6 * max(abs(own), abs(hf)), 1e-6) else {
                throw Inkling2ConfigError.inconsistentLayout(
                    "text_config.route_scale \(own) != text_config.routed_scaling_factor \(hf)"
                )
            }
            return own
        }
    }

    /// `attention_dropout` and `initializer_range` are deliberately inert too:
    /// they describe TRAINING (a dropout rate and an initializer scale) and no
    /// inference path reads either. They stay allow-listed for the same reason
    /// as the root's inert keys.
    static let textKeys: Set<String> = [
        "model_type", "model_max_length", "torch_dtype", "hidden_size", "num_hidden_layers",
        "vocab_size", "num_attention_heads", "num_key_value_heads", "head_dim", "d_rel",
        "rel_extent", "q_bias", "o_bias", "log_scaling_n_floor", "log_scaling_alpha",
        "rms_norm_eps", "use_value_norm_no_gamma", "qk_l2_clip_threshold",
        "rel_l2_clip_threshold", "local_layer_ids", "sconv_kernel_size", "conv_kernel_size",
        "unpadded_vocab_size", "final_logit_softcapping", "swa_head_dim",
        "swa_num_attention_heads", "swa_num_key_value_heads", "sliding_window_size",
        "sliding_window", "n_layers_per_attn_res_block", "attn_res_normalize_values",
        "n_routed_experts", "num_local_experts", "num_experts_per_tok", "n_shared_experts",
        "intermediate_size", "moe_intermediate_size", "mlp_gate_softcap", "mlp_up_softcap",
        "route_scale", "routed_scaling_factor", "use_gate_bias", "scoring_func", "loop_config",
        "layer_types", "loop_layer_index_start", "loop_layer_index_end", "loop_num_passes",
        "loop_gate_rank", "number_of_conv_states", "max_position_embeddings",
        "eos_token_id", "attention_dropout", "initializer_range", "hidden_act",
        "tie_word_embeddings"
    ]

    static let loopKeys: Set<String> = [
        "core_start", "core_end", "num_passes", "gate_rank", "is_varloop"
    ]
}

// MARK: - Vision spec

/// `vision_config`: the tower's geometry and what it costs to price a picture.
/// Phase 1 validates it and derives the span arithmetic; the forward is a later
/// phase.
nonisolated public struct Inkling2VisionSpec: Sendable, Equatable {
    public var modelType: String
    public var textHiddenSize: Int
    public var temporalPatchSize: Int
    public var nativePatchSize: Int
    public var adapterMergeSize: Int
    public var projectionHiddenDim: Int
    public var projectorBias: Bool
    public var hiddenSize: Int
    public var numHiddenLayers: Int
    public var numAttentionHeads: Int
    public var mlpRatio: Float
    public var posembGridSize: Int
    public var layerNormEps: Float

    /// The image processor's fixed cell, in source pixels. The tower's own cell
    /// is `towerCellSize`; `decode` refuses a checkpoint where the two differ,
    /// because the prompt prices a picture with this one.
    public static let cellSize = 40

    /// The cell side this checkpoint's tower geometry implies:
    /// `adapterMergeSize` native patches of `nativePatchSize` pixels.
    ///
    /// Both factors come out of a downloaded `config.json`, so the product is
    /// SATURATED rather than multiplied: an `Int.max` in either field would trap
    /// in the multiply (a crash on the load path, not the named refusal every
    /// other field gets), and `Int.max` is never `cellSize`, so the guard that
    /// reads this still refuses the checkpoint by name.
    public var towerCellSize: Int {
        let merge = max(1, adapterMergeSize)
        let patch = max(1, nativePatchSize)
        let (product, overflow) = merge.multipliedReportingOverflow(by: patch)
        return overflow ? Int.max : product
    }

    /// Language positions one `width x height` picture occupies:
    /// `ceil(height / towerCellSize) * ceil(width / towerCellSize)`.
    public func languagePositions(width: Int, height: Int) -> Int {
        let cell = towerCellSize
        // `(n - 1) / cell + 1`, not `(n + cell - 1) / cell`: the latter adds
        // before it divides and traps for a cell near `Int.max`, which is exactly
        // what a corrupt config gives `towerCellSize`. Identical for every
        // positive cell and every n >= 0.
        func ceilDivide(_ value: Int) -> Int { value <= 0 ? 0 : (value - 1) / cell + 1 }
        let rows = ceilDivide(height)
        let columns = ceilDivide(width)
        // The doc's own formula: a zero side is zero positions, not one cell.
        // And the product is checked, like `Inkling2ImageGrid.languagePositions`:
        // both sides come from a caller, and a crafted pair must not trap.
        guard rows > 0, columns > 0 else { return 0 }
        let (positions, overflow) = rows.multipliedReportingOverflow(by: columns)
        return overflow ? Int.max : positions
    }

    /// ViT tokens the same picture produces: each language cell is
    /// `adapterMergeSize^2` native subpatches of `nativePatchSize` pixels.
    ///
    /// Saturated like `languagePositions`, and for the same reason: the
    /// positions count already answers `Int.max` for a crafted pair, and
    /// multiplying that by the merge area trapped -- re-introducing exactly the
    /// crash the saturation exists to prevent.
    public func towerTokens(width: Int, height: Int) -> Int {
        let positions = languagePositions(width: width, height: height)
        let merge = max(1, adapterMergeSize)
        let (perCell, mergeOverflow) = merge.multipliedReportingOverflow(by: merge)
        guard !mergeOverflow else { return Int.max }
        let (tokens, overflow) = positions.multipliedReportingOverflow(by: perCell)
        return overflow ? Int.max : tokens
    }

    /// Rows the tower emits per language position: one merged output row.
    public var rowsPerLanguagePosition: Int { 1 }

    static func decode(_ json: Inkling2JSON, textHiddenSize: Int) throws -> Inkling2VisionSpec {
        try Inkling2Config.refuseUnknownKeys(
            in: json,
            allowing: [
                "model_type", "text_hidden_size", "temporal_patch_size", "native_patch_size",
                "adapter_merge_size", "projection_hidden_dim", "projector_bias", "hidden_size",
                "num_hidden_layers", "num_attention_heads", "mlp_ratio", "posemb_grid_size",
                "layer_norm_eps"
            ],
            where: "vision_config"
        )
        // Before any `?? default` below sees them: `int()` refuses a fractional
        // value, so `native_patch_size: 20.5` used to arrive as nil and load the
        // 20 the fallback names -- a tower geometry the checkpoint never wrote,
        // and one that happens to satisfy the `cellSize` guard.
        try Inkling2JSON.refuseMalformedOptionalFields(in: json, where: "vision_config")
        guard let hidden = json.int("hidden_size"),
              let layers = json.int("num_hidden_layers"),
              let heads = json.int("num_attention_heads") else {
            throw Inkling2ConfigError.missingField(
                "vision_config.hidden_size / num_hidden_layers / num_attention_heads"
            )
        }
        let spec = Inkling2VisionSpec(
            modelType: json.string("model_type") ?? "inkling2_vision",
            textHiddenSize: json.int("text_hidden_size") ?? textHiddenSize,
            temporalPatchSize: json.int("temporal_patch_size") ?? 1,
            nativePatchSize: json.int("native_patch_size") ?? 20,
            adapterMergeSize: json.int("adapter_merge_size") ?? 2,
            projectionHiddenDim: json.int("projection_hidden_dim") ?? 0,
            projectorBias: json.bool("projector_bias") ?? false,
            hiddenSize: hidden,
            numHiddenLayers: layers,
            numAttentionHeads: heads,
            mlpRatio: json.float("mlp_ratio") ?? 4,
            posembGridSize: json.int("posemb_grid_size") ?? 32,
            layerNormEps: json.float("layer_norm_eps") ?? 1e-5
        )
        guard spec.temporalPatchSize >= 1 else {
            throw Inkling2ConfigError.invalidField(
                "vision_config.temporal_patch_size", "must be at least 1"
            )
        }
        // Every LayerNorm in the tower adds this to a variance, so 0, a
        // negative, inf and NaN are all a divisor-shaped constant the tower
        // would run with. Same rule as the text tower's `rms_norm_eps`.
        guard spec.layerNormEps.isFinite, spec.layerNormEps > 0 else {
            throw Inkling2ConfigError.invalidField(
                "vision_config.layer_norm_eps",
                "\(spec.layerNormEps) must be a positive finite number"
            )
        }
        // The merger's two projections are applied without a bias, and the
        // reference builds both `nn.Linear(..., bias=config.projector_bias)`.
        // A checkpoint that asks for the bias would load clean and silently
        // drop it, so it is refused by name instead -- the same rule the
        // routed-expert scale follows.
        guard !spec.projectorBias else {
            throw Inkling2ConfigError.invalidField(
                "vision_config.projector_bias",
                "the aligner's biases are not implemented; this checkpoint's tower would run without them"
            )
        }
        // A tower with no layers or no width is not a tower, and the catalog's
        // validation iterates `0..<num_hidden_layers` and divides by the hidden
        // width: zero is refused HERE, by name, rather than becoming an empty
        // loop that reports a complete tower. The upper bound is the text
        // tower's own: this count also comes from a downloaded file, and an
        // absurd one would have `validate` allocate for it before any identity
        // gate could refuse the checkpoint.
        guard hidden > 0, layers > 0, layers <= 1_000 else {
            throw Inkling2ConfigError.invalidField(
                "vision_config.hidden_size/num_hidden_layers",
                "\(hidden) hidden with \(layers) layer(s); the width must be positive and the count 1...1000"
            )
        }
        // `heads` before the division below, which traps on zero: a config that
        // omits the field is a checkpoint this port must refuse, not crash on.
        guard heads > 0, hidden % heads == 0 else {
            throw Inkling2ConfigError.invalidField(
                "vision_config.num_attention_heads", "\(heads) must divide \(hidden)"
            )
        }
        // The learned position table is square, so the side is both a dimension
        // and a divisor of the bilinear resample: a zero grid traps there.
        guard spec.posembGridSize > 0 else {
            throw Inkling2ConfigError.invalidField(
                "vision_config.posemb_grid_size", "\(spec.posembGridSize) must be positive"
            )
        }
        // The prompt prices a picture in `cellSize`-pixel cells (the image
        // processor's fixed side) while the tower cuts each cell into
        // `towerCellSize`-pixel ones. A checkpoint where they differ would be
        // priced against a grid it cannot be encoded at, so it is refused here
        // rather than after the tower has run.
        guard spec.nativePatchSize >= 1, spec.adapterMergeSize >= 1 else {
            throw Inkling2ConfigError.invalidField(
                "vision_config.native_patch_size/adapter_merge_size",
                "\(spec.nativePatchSize) x \(spec.adapterMergeSize); both must be at least 1"
            )
        }
        guard spec.towerCellSize == Self.cellSize else {
            throw Inkling2ConfigError.invalidField(
                "vision_config.native_patch_size/adapter_merge_size",
                "\(spec.nativePatchSize) x \(spec.adapterMergeSize) = \(spec.towerCellSize) pixels "
                    + "per cell, not the image processor's \(Self.cellSize)"
            )
        }
        return spec
    }
}

// MARK: - MTP spec

/// `mtp_config`: the optional DSpark sidecar. Validated here so a checkpoint
/// that ships it is either understood or refused by name; the draft runtime is
/// a later phase and nothing in the base turn reads it.
nonisolated public struct Inkling2MTPSpec: Sendable, Equatable {
    public var hiddenSize: Int
    public var numHiddenLayers: Int
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var headDim: Int
    public var intermediateSize: Int
    public var maxPositionEmbeddings: Int
    public var ropeTheta: Float
    public var localLayerIDs: [Int]
    public var slidingWindowSize: Int
    public var blockSize: Int
    public var markovRank: Int
    public var markovHeadType: String
    public var targetLayerIDs: [Int]

    static func decode(_ json: Inkling2JSON, textVisits: Int) throws -> Inkling2MTPSpec {
        try Inkling2Config.refuseUnknownKeys(
            in: json,
            allowing: [
                "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                "head_dim", "intermediate_size", "max_position_embeddings", "torch_dtype",
                "q_bias", "o_bias", "rms_norm_eps", "rope_theta", "local_layer_ids",
                "sliding_window_size", "block_size", "markov_rank", "markov_head_type",
                "target_layer_ids"
            ],
            where: "mtp_config"
        )
        // Same rule as `vision_config`: the sidecar's numbers size a draft
        // graph, and a malformed one would be answered by a default nobody
        // published.
        try Inkling2JSON.refuseMalformedOptionalFields(in: json, where: "mtp_config")
        guard let hidden = json.int("hidden_size"),
              let layers = json.int("num_hidden_layers"),
              let heads = json.int("num_attention_heads"),
              let kvHeads = json.int("num_key_value_heads"),
              let headDim = json.int("head_dim") else {
            throw Inkling2ConfigError.missingField(
                "mtp_config.hidden_size / num_hidden_layers / num_attention_heads / num_key_value_heads / head_dim"
            )
        }
        let spec = Inkling2MTPSpec(
            hiddenSize: hidden,
            numHiddenLayers: layers,
            numAttentionHeads: heads,
            numKeyValueHeads: kvHeads,
            headDim: headDim,
            intermediateSize: json.int("intermediate_size") ?? 0,
            maxPositionEmbeddings: json.int("max_position_embeddings") ?? 0,
            ropeTheta: json.float("rope_theta") ?? 10_000,
            localLayerIDs: json.ints("local_layer_ids") ?? [],
            slidingWindowSize: json.int("sliding_window_size") ?? 0,
            blockSize: json.int("block_size") ?? 0,
            markovRank: json.int("markov_rank") ?? 0,
            markovHeadType: json.string("markov_head_type") ?? "rnn_hidden",
            targetLayerIDs: json.ints("target_layer_ids") ?? []
        )
        // The modulo traps on a zero divisor, so both counts are checked first:
        // a sidecar declaring `num_key_value_heads: 0` is torn down at load with
        // a named message rather than at decode with a signal. The WIDTH and the
        // LAYER COUNT are checked for the same reason one step earlier -- a zero
        // either way is an empty block list, which validation would report as a
        // complete sidecar.
        guard hidden > 0, layers > 0, layers <= 1_000, headDim > 0 else {
            throw Inkling2ConfigError.invalidField(
                "mtp_config.hidden_size/num_hidden_layers/head_dim",
                "\(hidden) hidden, \(layers) layer(s), \(headDim)-wide head; all must be positive and the count 1...1000"
            )
        }
        guard heads > 0, kvHeads > 0, heads % kvHeads == 0 else {
            throw Inkling2ConfigError.invalidField(
                "mtp_config.num_attention_heads", "\(heads) must be a positive multiple of \(kvHeads)"
            )
        }
        guard spec.blockSize > 0, spec.markovRank > 0 else {
            throw Inkling2ConfigError.invalidField(
                "mtp_config.block_size/markov_rank", "both must be positive when the sidecar is declared"
            )
        }
        // The three fields with a silent zero default. A zero-width draft MLP or
        // a zero position table is not a sidecar this port understands, and the
        // window is only required when a local layer would read it -- so a
        // fully-attentive draft may leave it out.
        guard spec.intermediateSize > 0, spec.maxPositionEmbeddings > 0 else {
            throw Inkling2ConfigError.invalidField(
                "mtp_config.intermediate_size/max_position_embeddings",
                "\(spec.intermediateSize) wide MLP at \(spec.maxPositionEmbeddings) position(s); both must be positive"
            )
        }
        guard spec.localLayerIDs.isEmpty || spec.slidingWindowSize > 0 else {
            throw Inkling2ConfigError.invalidField(
                "mtp_config.sliding_window_size",
                "\(spec.slidingWindowSize) with \(spec.localLayerIDs.count) local layer(s); a window is required"
            )
        }
        guard spec.targetLayerIDs.count == 4 else {
            // The reference captures at three visits plus the final state.
            throw Inkling2ConfigError.invalidField(
                "mtp_config.target_layer_ids",
                "\(spec.targetLayerIDs.count) entries; the draft captures at three visits plus final hidden state"
            )
        }
        // The ids are POSITIONS and are indexed with: `local_layer_ids` into
        // the sidecar's own blocks, `target_layer_ids` into the text tower's
        // VISITS (not its physical layers -- the core repeats, and the published
        // ids reach past 24 on a 24-layer tower), where `textVisits` itself is
        // legal because it is the final hidden state after the last visit. An
        // unchecked id is an out-of-range read the moment the draft runs.
        if let bad = spec.localLayerIDs.first(where: { $0 < 0 || $0 >= layers }) {
            throw Inkling2ConfigError.invalidField(
                "mtp_config.local_layer_ids",
                "\(bad) is outside 0..<\(layers), the sidecar's own layer count"
            )
        }
        if let bad = spec.targetLayerIDs.first(where: { $0 < 0 || $0 > textVisits }) {
            throw Inkling2ConfigError.invalidField(
                "mtp_config.target_layer_ids",
                "\(bad) is outside 0...\(textVisits) (the tower's visits plus the final state)"
            )
        }
        return spec
    }
}
