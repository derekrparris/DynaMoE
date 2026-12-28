//
//  NemoChonkConfig.swift
//  DynaMoE
//
//  Mistral 5 Nano (NemoChonk) hyperparameters, decoded from `params.json`.
//
//  This family is unlike every other one in the repo in one structural way:
//  it ships NO `config.json`. Mistral's consolidated checkpoint carries a
//  `params.json` whose field names are the training config's own (`dim`,
//  `n_layers`, `head_dim`, `hidden_dim`, ...), a `hybrid_layer_pattern` string
//  that decides the whole block schedule, and a `tekken.json` tokenizer. So
//  `ModelConfig.load` returns nil for this snapshot, and every `modelConfig?.isX`
//  gate in the app is false until something bridges `params.json` into a
//  minimal `ModelConfig` (see `ModelConfig.nemoChonkBridge`).
//
//  The pattern is the other thing that must be read exactly:
//
//      M-M-M*EMEMEM*EMEMEMEM*...*EMEM-M-
//
//  Each CHARACTER is a SUBLAYER, not a layer. `M` is a Gated DeltaProduct
//  linear-attention mixer, `*` a sparse full-attention (DSA) mixer, `-` a dense
//  FFN and `E` a MoE FFN. A feed-forward belongs to the mixer immediately
//  before it; a mixer followed by another mixer has no FFN. The checkpoint's
//  `layers.N.*` tensor names use SUBLAYER indices, so the 72 characters map to
//  40 decoder blocks through `blocks_of_sublayers` -- the same function the
//  reference's `layer_pattern.py` implements.
//
//  Strictness: an unknown key anywhere this decoder READS is refused rather
//  than ignored. `params.json` is the only description of what the checkpoint
//  contains, and a silently-ignored key is how a new architecture feature turns
//  into a graph that runs at full speed and computes something else.
//

import Foundation

// MARK: - Errors

nonisolated public enum NemoChonkConfigError: Error, Equatable, CustomStringConvertible {
    case notNemoChonk
    case missingField(String)
    case invalidField(String, String)
    case unknownField(String, String)
    case inconsistentLayout(String)

    public var description: String {
        switch self {
        case .notNemoChonk:
            return "params.json does not describe a Mistral 5 NemoChonk model"
        case .missingField(let field):
            return "NemoChonk params.json is missing '\(field)'"
        case .invalidField(let field, let detail):
            return "NemoChonk params.json field '\(field)' is invalid: \(detail)"
        case .unknownField(let field, let where_):
            return "NemoChonk params.json has an unknown field '\(field)' in \(where_)"
        case .inconsistentLayout(let detail):
            return "NemoChonk params.json is inconsistent: \(detail)"
        }
    }
}

// MARK: - JSON access

/// Tolerant reader for `params.json` values, which mix ints, floats, nulls and
/// strings freely. Mirrors `Inkling2JSON` so the two ports read a checkpoint
/// the same way.
nonisolated struct NemoChonkJSON {
    let raw: [String: Any]

    init(_ raw: [String: Any]) { self.raw = raw }

    func has(_ key: String) -> Bool { raw[key] != nil }

    /// A JSON `null` is how a checkpoint spells an ABSENT optional field, so it
    /// is not a value of the wrong kind.
    func isNull(_ key: String) -> Bool { raw[key] is NSNull }

    var keys: Set<String> { Set(raw.keys) }

    /// An integer value, or nil when the JSON value is not one.
    ///
    /// Every numeric path goes through `Int(exactly:)` on the `Double` value:
    /// `NSNumber.int64Value` WRAPS an out-of-range double (1e30 becomes
    /// `Int64.min`), so a JSON number that no Int can hold would otherwise
    /// decode as a plausible negative geometry. A boolean, a fractional number
    /// and a non-finite number are all nil.
    func int(_ key: String) -> Int? {
        guard let value = raw[key] else { return nil }
        // A JSON `true` arrives as `__NSCFBoolean`, which bridges to the integer
        // 1 (`as? Int` includes it), so a boolean field in an integer's place is
        // refused before any numeric conversion rather than read as 1.
        if let n = value as? NSNumber, CFGetTypeID(n) == CFBooleanGetTypeID() { return nil }
        if let i = value as? Int { return i }
        if let n = value as? NSNumber {
            let d = n.doubleValue
            guard d.isFinite else { return nil }
            return Int(exactly: d)
        }
        if let d = value as? Double {
            guard d.isFinite else { return nil }
            return Int(exactly: d)
        }
        if let s = value as? String { return Int(s) }
        return nil
    }

    /// A float value, or nil when the JSON value is not a finite number.
    ///
    /// NaN and the infinities are refused: JSON has no spelling for them, so
    /// they can only come from a parser quirk or a string, and a geometry field
    /// set to `inf` would flow into every derived count unchecked.
    func float(_ key: String) -> Float? {
        guard let value = raw[key] else { return nil }
        if let n = value as? NSNumber, CFGetTypeID(n) == CFBooleanGetTypeID() { return nil }
        let parsed: Float?
        if let f = value as? Float {
            parsed = f
        } else if let n = value as? NSNumber {
            parsed = n.floatValue
        } else if let d = value as? Double {
            parsed = Float(d)
        } else if let s = value as? String {
            parsed = Float(s)
        } else {
            parsed = nil
        }
        guard let parsed, parsed.isFinite else { return nil }
        return parsed
    }

    /// Whether a JSON number is finite as a `Float` (not only as a `Double`).
    ///
    /// `1e39` is a finite JSON number that overflows `Float`; `float(_:)`
    /// answers nil for it and an optional field would silently take its
    /// published default even though the key is present. The type pass uses
    /// this so such a value is refused by name instead.
    static func isFiniteFloat(_ value: Any) -> Bool {
        if let n = value as? NSNumber, CFGetTypeID(n) == CFBooleanGetTypeID() { return false }
        let parsed: Float?
        if let f = value as? Float {
            parsed = f
        } else if let n = value as? NSNumber {
            parsed = n.floatValue
        } else if let d = value as? Double {
            parsed = Float(d)
        } else if let s = value as? String {
            parsed = Float(s)
        } else {
            parsed = nil
        }
        return parsed?.isFinite == true
    }

    func bool(_ key: String) -> Bool? {
        guard let value = raw[key] else { return nil }
        if let b = value as? Bool { return b }
        if let n = value as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() {
            if n.int64Value == 0, n.doubleValue == 0 { return false }
            if n.int64Value == 1, n.doubleValue == 1 { return true }
        }
        return nil
    }

    func string(_ key: String) -> String? { raw[key] as? String }

    func object(_ key: String) -> NemoChonkJSON? {
        guard let nested = raw[key] as? [String: Any] else { return nil }
        return NemoChonkJSON(nested)
    }

    func unknownKeys(allowing allowed: Set<String>) -> [String] {
        keys.subtracting(allowed).sorted()
    }

    /// The JSON type of a value, for a refusal that names what it found.
    ///
    /// `NSNumber` bridges a JSON `true` to `1` and `1` to `true` in Swift, so
    /// the CFBoolean type id is the only way to tell a boolean from a number.
    static func typeName(_ value: Any) -> String {
        if value is NSNull { return "null" }
        if let n = value as? NSNumber {
            return CFGetTypeID(n) == CFBooleanGetTypeID() ? "boolean" : "number"
        }
        if value is String { return "string" }
        if value is [Any] { return "array" }
        if value is [String: Any] { return "object" }
        return "\(type(of: value))"
    }

    /// Whether a value is a JSON boolean (not the number `1`/`0` it bridges to).
    static func isBoolean(_ value: Any) -> Bool {
        guard let n = value as? NSNumber else { return false }
        return CFGetTypeID(n) == CFBooleanGetTypeID()
    }

    /// Whether a value is a JSON number (not a boolean, and not a numeric
    /// string: `int(_:)` accepts `"1"`, which is a different file).
    static func isNumber(_ value: Any) -> Bool {
        guard let n = value as? NSNumber else { return false }
        return CFGetTypeID(n) != CFBooleanGetTypeID()
    }

    /// Whether a value is a JSON number with no fractional part that an `Int`
    /// can hold exactly.
    ///
    /// `isNumber` alone accepts `1.5`, and `int(_:)` answers nil for it -- so a
    /// fractional value in a count field passed the type check and then
    /// silently decoded to the field's published default.
    static func isInteger(_ value: Any) -> Bool {
        guard let n = value as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() else {
            return false
        }
        let d = n.doubleValue
        guard d.isFinite else { return false }
        return Int(exactly: d) != nil
    }
}

// MARK: - Block schedule

/// What one decoder block's mixer is.
nonisolated public enum NemoChonkMixerKind: String, Sendable, Equatable {
    /// `M`: Gated DeltaProduct linear attention (recurrent state, no KV cache).
    case gdp
    /// `*`: sparse full attention (DSA) with its own lightning indexer.
    case sparse
}

/// What one decoder block's feed-forward is.
nonisolated public enum NemoChonkFFNKind: String, Sendable, Equatable {
    /// No feed-forward at all (a mixer followed by another mixer).
    case none
    /// `-`: one dense clamped-ReLU² MLP.
    case dense
    /// `E`: latent shortcut MoE (512 routed + 1 shared).
    case moe
}

/// One decoder block: a mixer plus at most one feed-forward.
///
/// `mixerSublayer` and `ffnSublayer` are the checkpoint's own `layers.N.*`
/// indices. They are what every tensor lookup uses; `index` is the block's
/// position in the 40-block stack and is what the forward loop iterates.
nonisolated public struct NemoChonkBlock: Sendable, Equatable {
    public let index: Int
    public let mixer: NemoChonkMixerKind
    public let ffn: NemoChonkFFNKind
    public let mixerSublayer: Int
    public let ffnSublayer: Int?

    public init(
        index: Int,
        mixer: NemoChonkMixerKind,
        ffn: NemoChonkFFNKind,
        mixerSublayer: Int,
        ffnSublayer: Int?
    ) {
        self.index = index
        self.mixer = mixer
        self.ffn = ffn
        self.mixerSublayer = mixerSublayer
        self.ffnSublayer = ffnSublayer
    }

    public var hasFFN: Bool { ffn != .none }
    public var isSparse: Bool { mixer == .sparse }
    public var isMoE: Bool { ffn == .moe }
}

// MARK: - Sub-configs

nonisolated public struct NemoChonkDSAConfig: Sendable, Equatable {
    public let topk: Int
    public let nHeads: Int
    public let headDim: Int
    public let ropeHeadDim: Int
    public let matchNope: Bool
    public let ssmaxScaling: Bool
    public let normEps: Float
    /// Per-sublayer `"off"` / `"full"` sharing string, or nil when the
    /// checkpoint publishes none. The published file marks the 8 sparse
    /// sublayers `full` and every other sublayer `off`, which is the same
    /// answer the pattern gives; it is decoded so a checkpoint that shares
    /// indexers across layers is REFUSED rather than run as if each owned one.
    public let sharing: String?
    public let fp8Indexer: Bool
    public let fp8KVCache: Bool

    public init(
        topk: Int, nHeads: Int, headDim: Int, ropeHeadDim: Int, matchNope: Bool,
        ssmaxScaling: Bool, normEps: Float, sharing: String?, fp8Indexer: Bool,
        fp8KVCache: Bool
    ) {
        self.topk = topk
        self.nHeads = nHeads
        self.headDim = headDim
        self.ropeHeadDim = ropeHeadDim
        self.matchNope = matchNope
        self.ssmaxScaling = ssmaxScaling
        self.normEps = normEps
        self.sharing = sharing
        self.fp8Indexer = fp8Indexer
        self.fp8KVCache = fp8KVCache
    }
}

nonisolated public struct NemoChonkMoEConfig: Sendable, Equatable {
    public let numExperts: Int
    public let numExpertsPerTok: Int
    public let routedScale: Float
    public let expertHiddenDim: Int
    public let numSharedExperts: Int
    public let expertLatentDim: Int
    public let expertLatentRMSNorm: Bool
    public let shortcutMoEPos1: Bool
    public let expertsFakeQuant: String
    public let renormStrategy: String
    public let useLoadBalancingBias: Bool
    public let routerBiasSpace: String
    public let firstKDenseReplace: Int
    public let routeEveryN: Int

    public init(
        numExperts: Int, numExpertsPerTok: Int, routedScale: Float,
        expertHiddenDim: Int, numSharedExperts: Int, expertLatentDim: Int,
        expertLatentRMSNorm: Bool, shortcutMoEPos1: Bool, expertsFakeQuant: String,
        renormStrategy: String, useLoadBalancingBias: Bool, routerBiasSpace: String,
        firstKDenseReplace: Int, routeEveryN: Int
    ) {
        self.numExperts = numExperts
        self.numExpertsPerTok = numExpertsPerTok
        self.routedScale = routedScale
        self.expertHiddenDim = expertHiddenDim
        self.numSharedExperts = numSharedExperts
        self.expertLatentDim = expertLatentDim
        self.expertLatentRMSNorm = expertLatentRMSNorm
        self.shortcutMoEPos1 = shortcutMoEPos1
        self.expertsFakeQuant = expertsFakeQuant
        self.renormStrategy = renormStrategy
        self.useLoadBalancingBias = useLoadBalancingBias
        self.routerBiasSpace = routerBiasSpace
        self.firstKDenseReplace = firstKDenseReplace
        self.routeEveryN = routeEveryN
    }
}

nonisolated public struct NemoChonkGDPConfig: Sendable, Equatable {
    public let nQKHeads: Int
    public let nVHeads: Int
    public let qkHeadDim: Int
    public let vHeadDim: Int
    public let convKernelSize: Int
    public let outputGate: String
    public let decayActivation: String
    public let decayLowerBound: Float?
    public let numHouseholder: Int

    public init(
        nQKHeads: Int, nVHeads: Int, qkHeadDim: Int, vHeadDim: Int,
        convKernelSize: Int, outputGate: String, decayActivation: String,
        decayLowerBound: Float?, numHouseholder: Int
    ) {
        self.nQKHeads = nQKHeads
        self.nVHeads = nVHeads
        self.qkHeadDim = qkHeadDim
        self.vHeadDim = vHeadDim
        self.convKernelSize = convKernelSize
        self.outputGate = outputGate
        self.decayActivation = decayActivation
        self.decayLowerBound = decayLowerBound
        self.numHouseholder = numHouseholder
    }
}

nonisolated public struct NemoChonkWideResidualConfig: Sendable, Equatable {
    public let numResiduals: Int
    public let wideEmbedding: Bool
    public let writeInitScale: Float
    public let retentionInit: Float
    public let maxForget: Float

    public init(
        numResiduals: Int, wideEmbedding: Bool, writeInitScale: Float,
        retentionInit: Float, maxForget: Float
    ) {
        self.numResiduals = numResiduals
        self.wideEmbedding = wideEmbedding
        self.writeInitScale = writeInitScale
        self.retentionInit = retentionInit
        self.maxForget = maxForget
    }
}

nonisolated public struct NemoChonkQuantizationConfig: Sendable, Equatable {
    public let qschemeAct: String
    public let qformatWeight: String
    public let qdynamicAct: Bool
    public let qschemeWeight: String
    public let useUE8M0ForQScales: Bool
    public let blockSizeOut: Int
    public let blockSizeIn: Int
    public let quantizeKVA: Bool
    public let qformatAct: String
    public let quantizeAttnProjections: Bool
    public let quantizeIndexerQProjection: Bool

    public init(
        qschemeAct: String, qformatWeight: String, qdynamicAct: Bool,
        qschemeWeight: String, useUE8M0ForQScales: Bool, blockSizeOut: Int,
        blockSizeIn: Int, quantizeKVA: Bool, qformatAct: String,
        quantizeAttnProjections: Bool, quantizeIndexerQProjection: Bool
    ) {
        self.qschemeAct = qschemeAct
        self.qformatWeight = qformatWeight
        self.qdynamicAct = qdynamicAct
        self.qschemeWeight = qschemeWeight
        self.useUE8M0ForQScales = useUE8M0ForQScales
        self.blockSizeOut = blockSizeOut
        self.blockSizeIn = blockSizeIn
        self.quantizeKVA = quantizeKVA
        self.qformatAct = qformatAct
        self.quantizeAttnProjections = quantizeAttnProjections
        self.quantizeIndexerQProjection = quantizeIndexerQProjection
    }
}

nonisolated public struct NemoChonkVisionConfig: Sendable, Equatable {
    public let imageTokenID: Int
    public let imageBreakTokenID: Int
    public let imageEndTokenID: Int
    public let intermediateSize: Int
    public let numHiddenLayers: Int
    public let numAttentionHeads: Int
    public let mmProjectorID: String
    public let spatialMergeSize: Int
    public let hiddenSize: Int
    public let numChannels: Int
    public let imageSize: Int
    public let maxImageSize: Int
    public let patchSize: Int
    public let ropeTheta: Float
    public let addPreMMProjectorLayerNorm: Bool
    public let adapterBias: Bool
    public let projectorGeluTanhApproximate: Bool

    public init(
        imageTokenID: Int, imageBreakTokenID: Int, imageEndTokenID: Int,
        intermediateSize: Int, numHiddenLayers: Int, numAttentionHeads: Int,
        mmProjectorID: String, spatialMergeSize: Int, hiddenSize: Int,
        numChannels: Int, imageSize: Int, maxImageSize: Int, patchSize: Int,
        ropeTheta: Float, addPreMMProjectorLayerNorm: Bool, adapterBias: Bool,
        projectorGeluTanhApproximate: Bool
    ) {
        self.imageTokenID = imageTokenID
        self.imageBreakTokenID = imageBreakTokenID
        self.imageEndTokenID = imageEndTokenID
        self.intermediateSize = intermediateSize
        self.numHiddenLayers = numHiddenLayers
        self.numAttentionHeads = numAttentionHeads
        self.mmProjectorID = mmProjectorID
        self.spatialMergeSize = spatialMergeSize
        self.hiddenSize = hiddenSize
        self.numChannels = numChannels
        self.imageSize = imageSize
        self.maxImageSize = maxImageSize
        self.patchSize = patchSize
        self.ropeTheta = ropeTheta
        self.addPreMMProjectorLayerNorm = addPreMMProjectorLayerNorm
        self.adapterBias = adapterBias
        self.projectorGeluTanhApproximate = projectorGeluTanhApproximate
    }
}

nonisolated public struct NemoChonkMTPConfig: Sendable, Equatable {
    public let nLayers: Int
    public let depth: Int
    public let isMoE: Bool
    public let shortcutMoE: Bool
    public let normStrategy: String

    public init(nLayers: Int, depth: Int, isMoE: Bool, shortcutMoE: Bool, normStrategy: String) {
        self.nLayers = nLayers
        self.depth = depth
        self.isMoE = isMoE
        self.shortcutMoE = shortcutMoE
        self.normStrategy = normStrategy
    }
}

// MARK: - Config

nonisolated public struct NemoChonkConfig: Sendable, Equatable {
    // Root geometry
    public let dim: Int
    public let nLayers: Int
    public let headDim: Int
    public let hiddenDim: Int
    public let nHeads: Int
    public let nKVHeads: Int
    public let ropeTheta: Float
    public let normEps: Float
    public let vocabSize: Int
    public let tiedEmbeddings: Bool
    public let maxPositionEmbeddings: Int
    public let nope: String
    public let ffnType: String
    public let squaredReluTanhClampScale: Float
    public let unembLogitsInFP32: Bool
    public let hybridLayerPattern: String

    // Sub-configs
    public let dsa: NemoChonkDSAConfig
    public let moe: NemoChonkMoEConfig
    public let gdp: NemoChonkGDPConfig
    public let wideResidual: NemoChonkWideResidualConfig
    public let quantization: NemoChonkQuantizationConfig
    public let vision: NemoChonkVisionConfig?
    public let mtp: NemoChonkMTPConfig?

    // Derived schedule
    public let blocks: [NemoChonkBlock]
    /// Sublayer index -> block index, one entry per pattern character.
    public let blocksOfSublayers: [Int]

    // MARK: Derived counts

    public var numBlocks: Int { blocks.count }
    public var sparseBlockIndices: [Int] { blocks.filter(\.isSparse).map(\.index) }
    public var moeBlockIndices: [Int] { blocks.filter(\.isMoE).map(\.index) }
    public var denseBlockIndices: [Int] { blocks.filter { $0.ffn == .dense }.map(\.index) }
    public var gdpBlockIndices: [Int] { blocks.filter { $0.mixer == .gdp }.map(\.index) }

    /// Saturating product over `values`: validation refuses an overflowing
    /// geometry first, so this only keeps a directly constructed config
    /// (tests) from trapping in a derived byte formula.
    static func saturatingProduct(_ values: [Int]) -> Int {
        var total = 1
        for value in values {
            let (next, overflow) = total.multipliedReportingOverflow(by: value)
            if overflow { return Int.max }
            total = next
        }
        return total
    }

    static func saturatingSum(_ values: [Int]) -> Int {
        var total = 0
        for value in values {
            let (next, overflow) = total.addingReportingOverflow(value)
            if overflow { return Int.max }
            total = next
        }
        return total
    }

    /// K+V bytes one token costs across every sparse block: 1 KV head, 256-wide
    /// K and V, BF16. The growing part of the cache, which is what a context
    /// budget is spent on.
    public var kvBytesPerPosition: Int {
        Self.saturatingProduct([sparseBlockIndices.count, 2, nKVHeads, headDim, 2])
    }

    /// The GDP recurrent state per block: `[nVHeads, vHeadDim, qkHeadDim]` fp32.
    public var gdpStateBytesPerBlock: Int {
        Self.saturatingProduct([gdp.nVHeads, gdp.vHeadDim, gdp.qkHeadDim, 4])
    }

    /// The GDP convolution state per block: `(qDim + kDim + vDim) * (conv-1)` fp32.
    public var gdpConvStateBytesPerBlock: Int {
        let qDim = Self.saturatingProduct([gdp.nQKHeads, gdp.qkHeadDim])
        let kDim = Self.saturatingProduct([gdp.nQKHeads, gdp.numHouseholder, gdp.qkHeadDim])
        let vDim = Self.saturatingProduct([gdp.nVHeads, gdp.numHouseholder, gdp.vHeadDim])
        let total = Self.saturatingSum([qDim, kDim, vDim])
        return Self.saturatingProduct([total, gdp.convKernelSize - 1, 4])
    }

    // MARK: Loading

    /// Cheap identity probe used by discovery before the full decode runs.
    ///
    /// A NemoChonk snapshot is recognised by its `params.json` shape: the
    /// `hybrid_layer_pattern` string plus `gdp` / `dsa` / `moe` sub-objects.
    /// No `model_type` exists in this format, so the shape IS the identity.
    public static func identifies(_ object: [String: Any]) -> Bool {
        let root = NemoChonkJSON(object)
        guard root.string("hybrid_layer_pattern") != nil else { return false }
        return root.object("gdp") != nil && root.object("dsa") != nil && root.object("moe") != nil
    }

    public static func decode(jsonData: Data) throws -> NemoChonkConfig {
        guard let object = try? JSONSerialization.jsonObject(with: jsonData) as? [String: Any] else {
            throw NemoChonkConfigError.invalidField("params.json", "not a JSON object")
        }
        return try decode(object: object)
    }

    public static func decode(contentsOf url: URL) throws -> NemoChonkConfig {
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw NemoChonkConfigError.missingField("params.json (\(error.localizedDescription))")
        }
        return try decode(jsonData: data)
    }

    public static func decode(object: [String: Any]) throws -> NemoChonkConfig {
        guard identifies(object) else { throw NemoChonkConfigError.notNemoChonk }
        let root = NemoChonkJSON(object)
        try refuseUnknownKeys(in: root, allowing: Self.rootKeys, where: "params.json")
        try refuseWrongTypes(in: root)
        try refuseUnreadRootValues(in: root)

        func requireInt(_ json: NemoChonkJSON, _ key: String, where where_: String) throws -> Int {
            guard let value = json.int(key) else {
                throw NemoChonkConfigError.missingField("\(where_).\(key)")
            }
            return value
        }
        func requireFloat(_ json: NemoChonkJSON, _ key: String, where where_: String) throws -> Float {
            guard let value = json.float(key) else {
                throw NemoChonkConfigError.missingField("\(where_).\(key)")
            }
            return value
        }

        let dim = try requireInt(root, "dim", where: "params.json")
        let nLayers = try requireInt(root, "n_layers", where: "params.json")
        let headDim = try requireInt(root, "head_dim", where: "params.json")
        let hiddenDim = try requireInt(root, "hidden_dim", where: "params.json")
        let nHeads = try requireInt(root, "n_heads", where: "params.json")
        let nKVHeads = try requireInt(root, "n_kv_heads", where: "params.json")
        let vocabSize = try requireInt(root, "vocab_size", where: "params.json")
        let maxPositionEmbeddings = try requireInt(root, "max_position_embeddings", where: "params.json")
        let ropeTheta = try requireFloat(root, "rope_theta", where: "params.json")
        let normEps = try requireFloat(root, "norm_eps", where: "params.json")
        let tiedEmbeddings = root.bool("tied_embeddings") ?? false
        if tiedEmbeddings {
            throw NemoChonkConfigError.invalidField(
                "tied_embeddings",
                "true: this checkpoint's embed and unembed tensors are separate"
            )
        }
        // NoPE: the checkpoint declares `"nope": "nope"`. Anything else is a
        // different model whose attention this graph does not implement.
        let nope = root.string("nope") ?? ""
        guard nope == "nope" else {
            throw NemoChonkConfigError.invalidField("nope", "'\(nope)' is not the NoPE this decoder implements")
        }
        let ffnType = root.string("ffn_type") ?? "squared_relu"
        guard ffnType == "squared_relu" else {
            throw NemoChonkConfigError.invalidField("ffn_type", "'\(ffnType)' is not the clamped squared-ReLU this decoder implements")
        }
        let clampScale = root.float("squared_relu_tanh_clamp_scale") ?? 16.0
        let unembLogitsInFP32 = root.bool("unemb_logits_in_fp32") ?? true
        guard let pattern = root.string("hybrid_layer_pattern") else {
            throw NemoChonkConfigError.missingField("params.json.hybrid_layer_pattern")
        }

        // --- dsa ---
        guard let dsaJSON = root.object("dsa") else {
            throw NemoChonkConfigError.missingField("params.json.dsa")
        }
        try refuseUnknownKeys(in: dsaJSON, allowing: Self.dsaKeys, where: "params.json.dsa")
        let dsa = NemoChonkDSAConfig(
            topk: try requireInt(dsaJSON, "topk", where: "dsa"),
            nHeads: try requireInt(dsaJSON, "n_heads", where: "dsa"),
            headDim: try requireInt(dsaJSON, "head_dim", where: "dsa"),
            ropeHeadDim: dsaJSON.int("rope_head_dim") ?? 0,
            matchNope: dsaJSON.bool("match_nope") ?? true,
            ssmaxScaling: dsaJSON.bool("ssmax_scaling") ?? false,
            normEps: dsaJSON.float("norm_eps") ?? 1e-6,
            sharing: dsaJSON.string("sharing"),
            // Both default to the PUBLISHED value (`true`), so a file that
            // omits the key still loads: `validateImplementedValues` refuses
            // anything else, and an absent key must not decode to a value the
            // same pass would refuse.
            fp8Indexer: dsaJSON.bool("fp8_indexer") ?? true,
            fp8KVCache: dsaJSON.bool("fp8_kv_cache") ?? true
        )
        if dsa.ropeHeadDim != 0 {
            throw NemoChonkConfigError.invalidField("dsa.rope_head_dim", "\(dsa.ropeHeadDim): this decoder implements the NoPE indexer (rope_head_dim 0)")
        }
        if dsa.ssmaxScaling {
            throw NemoChonkConfigError.invalidField("dsa.ssmax_scaling", "true: this decoder implements the unscaled indexer")
        }

        // --- moe ---
        guard let moeJSON = root.object("moe") else {
            throw NemoChonkConfigError.missingField("params.json.moe")
        }
        try refuseUnknownKeys(in: moeJSON, allowing: Self.moeKeys, where: "params.json.moe")
        let moe = NemoChonkMoEConfig(
            numExperts: try requireInt(moeJSON, "num_experts", where: "moe"),
            numExpertsPerTok: try requireInt(moeJSON, "num_experts_per_tok", where: "moe"),
            routedScale: moeJSON.float("routed_scale") ?? 3.16,
            expertHiddenDim: try requireInt(moeJSON, "expert_hidden_dim", where: "moe"),
            // Default 1, the published value: the graph always requires the
            // shared expert's tensors, so a file that omits the key means the
            // one shared expert this decoder implements -- not zero, which
            // `validateImplementedValues` would refuse.
            numSharedExperts: moeJSON.int("num_shared_experts") ?? 1,
            expertLatentDim: try requireInt(moeJSON, "expert_latent_dim", where: "moe"),
            expertLatentRMSNorm: moeJSON.bool("expert_latent_rms_norm") ?? true,
            shortcutMoEPos1: moeJSON.bool("shortcut_moe_pos1") ?? true,
            expertsFakeQuant: moeJSON.string("experts_fake_quant") ?? "mxfp4",
            renormStrategy: moeJSON.string("renorm_strategy") ?? "NORMALIZED_SIGMOID",
            useLoadBalancingBias: moeJSON.bool("use_load_balancing_bias") ?? true,
            routerBiasSpace: moeJSON.string("router_bias_space") ?? "score",
            firstKDenseReplace: moeJSON.int("first_k_dense_replace") ?? 0,
            routeEveryN: moeJSON.int("route_every_n") ?? 1
        )
        guard moe.renormStrategy == "NORMALIZED_SIGMOID" else {
            throw NemoChonkConfigError.invalidField("moe.renorm_strategy", "'\(moe.renormStrategy)' is not the sigmoid renormalization this decoder implements")
        }
        guard moe.routerBiasSpace == "score" else {
            throw NemoChonkConfigError.invalidField("moe.router_bias_space", "'\(moe.routerBiasSpace)' is not the score-space bias this decoder implements")
        }
        guard moe.expertsFakeQuant == "mxfp4" else {
            throw NemoChonkConfigError.invalidField("moe.experts_fake_quant", "'\(moe.expertsFakeQuant)' is not the packed MXFP4 layout this decoder reads")
        }
        // Two allowed keys the decoder does not carry in the struct: they are
        // refused by name here rather than silently ignored, because a value
        // other than the published one describes a grouped router this graph
        // does not implement.
        if let groups = moeJSON.int("num_expert_groups"), groups != 1 {
            throw NemoChonkConfigError.invalidField(
                "moe.num_expert_groups",
                "\(groups): this decoder implements an ungrouped router"
            )
        }
        if let groupsPerTok = moeJSON.int("num_expert_groups_per_tok"), groupsPerTok != 1 {
            throw NemoChonkConfigError.invalidField(
                "moe.num_expert_groups_per_tok",
                "\(groupsPerTok): this decoder implements an ungrouped router"
            )
        }

        // --- gdp ---
        guard let gdpJSON = root.object("gdp") else {
            throw NemoChonkConfigError.missingField("params.json.gdp")
        }
        try refuseUnknownKeys(in: gdpJSON, allowing: Self.gdpKeys, where: "params.json.gdp")
        let decayJSON = gdpJSON.object("decay")
        if let decayJSON {
            try refuseUnknownKeys(
                in: decayJSON, allowing: ["activation", "lower_bound"],
                where: "params.json.gdp.decay"
            )
        }
        let gdp = NemoChonkGDPConfig(
            nQKHeads: try requireInt(gdpJSON, "n_qk_heads", where: "gdp"),
            nVHeads: try requireInt(gdpJSON, "n_v_heads", where: "gdp"),
            qkHeadDim: try requireInt(gdpJSON, "qk_head_dim", where: "gdp"),
            vHeadDim: try requireInt(gdpJSON, "v_head_dim", where: "gdp"),
            convKernelSize: try requireInt(gdpJSON, "conv_kernel_size", where: "gdp"),
            outputGate: gdpJSON.string("output_gate") ?? "mamba2",
            decayActivation: decayJSON?.string("activation") ?? "softplus",
            decayLowerBound: decayJSON?.float("lower_bound"),
            numHouseholder: try requireInt(gdpJSON, "num_householder", where: "gdp")
        )
        guard gdp.outputGate == "mamba2" else {
            throw NemoChonkConfigError.invalidField("gdp.output_gate", "'\(gdp.outputGate)' is not the mamba2 output gate this decoder implements")
        }
        guard gdp.decayActivation == "softplus" else {
            throw NemoChonkConfigError.invalidField("gdp.decay.activation", "'\(gdp.decayActivation)' is not the softplus decay this decoder implements")
        }

        // --- residual.wide_residual ---
        guard let residualJSON = root.object("residual"),
              let wideJSON = residualJSON.object("wide_residual") else {
            throw NemoChonkConfigError.missingField("params.json.residual.wide_residual")
        }
        try refuseUnknownKeys(in: residualJSON, allowing: ["wide_residual", "residual_discount"], where: "params.json.residual")
        try refuseUnknownKeys(in: wideJSON, allowing: ["num_residuals", "wide_embedding", "write_init_scale", "retention"], where: "params.json.residual.wide_residual")
        let retentionJSON = wideJSON.object("retention")
        if let retentionJSON {
            try refuseUnknownKeys(
                in: retentionJSON, allowing: ["init", "max_forget"],
                where: "params.json.residual.wide_residual.retention"
            )
        }
        let wideResidual = NemoChonkWideResidualConfig(
            numResiduals: try requireInt(wideJSON, "num_residuals", where: "residual.wide_residual"),
            wideEmbedding: wideJSON.bool("wide_embedding") ?? false,
            writeInitScale: wideJSON.float("write_init_scale") ?? 0.01,
            retentionInit: retentionJSON?.float("init") ?? 0.999,
            maxForget: retentionJSON?.float("max_forget") ?? 0.1
        )
        if wideResidual.wideEmbedding {
            throw NemoChonkConfigError.invalidField("residual.wide_residual.wide_embedding", "true: this decoder implements the shared-embedding stream layout")
        }
        // The published file spells this `null` (no discount). A number is a
        // residual-stream discount this decoder does not implement.
        if let discount = residualJSON.float("residual_discount") {
            throw NemoChonkConfigError.invalidField(
                "residual.residual_discount",
                "\(discount): this decoder implements the undiscounted residual stream"
            )
        }

        // --- quantization ---
        guard let quantJSON = root.object("quantization") else {
            throw NemoChonkConfigError.missingField("params.json.quantization")
        }
        try refuseUnknownKeys(in: quantJSON, allowing: Self.quantKeys, where: "params.json.quantization")
        let quantization = NemoChonkQuantizationConfig(
            qschemeAct: quantJSON.string("qscheme_act") ?? "BLOCK",
            qformatWeight: quantJSON.string("qformat_weight") ?? "fp8_e4m3",
            qdynamicAct: quantJSON.bool("qdynamic_act") ?? true,
            qschemeWeight: quantJSON.string("qscheme_weight") ?? "BLOCK",
            useUE8M0ForQScales: quantJSON.bool("use_ue8m0_for_qscales") ?? true,
            blockSizeOut: quantJSON.int("block_size_out") ?? 1,
            blockSizeIn: quantJSON.int("block_size_in") ?? 32,
            quantizeKVA: quantJSON.bool("quantize_kv_a") ?? false,
            qformatAct: quantJSON.string("qformat_act") ?? "fp8_e4m3",
            quantizeAttnProjections: quantJSON.bool("quantize_attn_projections") ?? true,
            quantizeIndexerQProjection: quantJSON.bool("quantize_indexer_q_projection") ?? true
        )

        // --- vision_encoder (optional) ---
        var vision: NemoChonkVisionConfig?
        if let v = root.object("vision_encoder") {
            try refuseUnknownKeys(in: v, allowing: Self.visionKeys, where: "params.json.vision_encoder")
            vision = NemoChonkVisionConfig(
                imageTokenID: try requireInt(v, "image_token_id", where: "vision_encoder"),
                imageBreakTokenID: try requireInt(v, "image_break_token_id", where: "vision_encoder"),
                imageEndTokenID: try requireInt(v, "image_end_token_id", where: "vision_encoder"),
                intermediateSize: try requireInt(v, "intermediate_size", where: "vision_encoder"),
                numHiddenLayers: try requireInt(v, "num_hidden_layers", where: "vision_encoder"),
                numAttentionHeads: try requireInt(v, "num_attention_heads", where: "vision_encoder"),
                mmProjectorID: v.string("mm_projector_id") ?? "patch_merge",
                spatialMergeSize: try requireInt(v, "spatial_merge_size", where: "vision_encoder"),
                hiddenSize: try requireInt(v, "hidden_size", where: "vision_encoder"),
                numChannels: v.int("num_channels") ?? 3,
                imageSize: v.int("image_size") ?? 1540,
                maxImageSize: v.int("max_image_size") ?? 1540,
                patchSize: try requireInt(v, "patch_size", where: "vision_encoder"),
                ropeTheta: v.float("rope_theta") ?? 10000.0,
                addPreMMProjectorLayerNorm: v.bool("add_pre_mm_projector_layer_norm") ?? true,
                adapterBias: v.bool("adapter_bias") ?? false,
                projectorGeluTanhApproximate: v.bool("projector_gelu_tanh_approximate") ?? true
            )
        }

        // --- mtp (optional) ---
        var mtp: NemoChonkMTPConfig?
        if let m = root.object("mtp") {
            try refuseUnknownKeys(in: m, allowing: Self.mtpKeys, where: "params.json.mtp")
            if let mtpDSA = m.object("dsa") {
                try refuseUnknownKeys(
                    in: mtpDSA, allowing: Self.dsaKeys, where: "params.json.mtp.dsa"
                )
            }
            mtp = NemoChonkMTPConfig(
                nLayers: m.int("n_layers") ?? 1,
                depth: m.int("depth") ?? 3,
                isMoE: m.bool("is_moe") ?? true,
                shortcutMoE: m.bool("shortcut_moe") ?? true,
                normStrategy: m.string("norm_strategy") ?? "megatron"
            )
        }

        // --- schedule ---
        let (blocks, blocksOfSublayers) = try parsePattern(pattern, sublayerCount: nLayers)
        if nLayers == 72 && blocks.count != 40 {
            throw NemoChonkConfigError.inconsistentLayout(
                "the published 72-sublayer pattern must yield 40 blocks, got \(blocks.count)"
            )
        }
        // The sparse sublayers must be exactly the ones the pattern marks `*`,
        // and the checkpoint's own `dsa.sharing` string (when present) must
        // agree: a `full` entry on a non-sparse sublayer or an `off` entry on a
        // sparse one is a checkpoint this decoder would run with the wrong
        // indexer wiring.
        if let sharing = dsa.sharing {
            let entries = sharing.split(separator: ",").map(String.init)
            if entries.count != nLayers {
                throw NemoChonkConfigError.inconsistentLayout(
                    "dsa.sharing has \(entries.count) entries for \(nLayers) sublayers"
                )
            }
            for (sublayer, entry) in entries.enumerated() {
                let blockIndex = blocksOfSublayers[sublayer]
                let isSparse = blocks[blockIndex].isSparse && blocks[blockIndex].mixerSublayer == sublayer
                if isSparse && entry != "full" {
                    throw NemoChonkConfigError.inconsistentLayout(
                        "sublayer \(sublayer) is a sparse mixer but dsa.sharing says '\(entry)'"
                    )
                }
                if !isSparse && entry != "off" {
                    throw NemoChonkConfigError.inconsistentLayout(
                        "sublayer \(sublayer) is not a sparse mixer but dsa.sharing says '\(entry)'"
                    )
                }
            }
        }

        let config = NemoChonkConfig(
            dim: dim, nLayers: nLayers, headDim: headDim, hiddenDim: hiddenDim,
            nHeads: nHeads, nKVHeads: nKVHeads, ropeTheta: ropeTheta, normEps: normEps,
            vocabSize: vocabSize, tiedEmbeddings: tiedEmbeddings,
            maxPositionEmbeddings: maxPositionEmbeddings, nope: nope, ffnType: ffnType,
            squaredReluTanhClampScale: clampScale, unembLogitsInFP32: unembLogitsInFP32,
            hybridLayerPattern: pattern, dsa: dsa, moe: moe, gdp: gdp,
            wideResidual: wideResidual, quantization: quantization, vision: vision,
            mtp: mtp, blocks: blocks, blocksOfSublayers: blocksOfSublayers
        )
        // Every derived count downstream (buffer sizes, loops, tensor shapes,
        // arena capacities) assumes a positive, in-range geometry. Validate it
        // here, by name, rather than letting a negative or absurd value trap
        // or hang later in the forward.
        try config.validate()
        return config
    }

    /// Refuses a geometry the forward cannot run, naming the field.
    ///
    /// The forward indexes arrays by these values and computes shapes from
    /// them, so a negative or zero width is a crash path and a bad divisor
    /// (`% 32`, `% 4`) is a shape disagreement between `requiredTensors` and
    /// the kernels. The published checkpoint satisfies every rule here; this
    /// is the fail-closed pass for a downloaded or hand-edited `params.json`.
    func validate() throws {
        func requirePositive(_ value: Int, _ field: String) throws {
            guard value > 0 else {
                throw NemoChonkConfigError.invalidField(field, "\(value): must be positive")
            }
        }
        func requirePositiveFloat(_ value: Float, _ field: String) throws {
            guard value.isFinite, value > 0 else {
                throw NemoChonkConfigError.invalidField(field, "\(value): must be positive")
            }
        }
        func requireMultiple(_ value: Int, of divisor: Int, _ field: String) throws {
            guard value > 0, value % divisor == 0 else {
                throw NemoChonkConfigError.invalidField(
                    field, "\(value): must be a positive multiple of \(divisor)"
                )
            }
        }
        /// A derived product that must fit an `Int`.
        ///
        /// The byte formulas (`kvBytesPerPosition`, `gdpStateBytesPerBlock`,
        /// `gdpConvStateBytesPerBlock`) and `requiredTensors`' shapes multiply
        /// these fields directly, and a Swift `Int` multiply TRAPS on overflow:
        /// a downloaded `params.json` with `n_heads: 2^40` would crash the
        /// process instead of being refused. Every product the graph computes
        /// is checked here, by the fields that make it.
        @discardableResult
        func requireProductFits(_ factors: [(value: Int, field: String)]) throws -> Int {
            var total = 1
            for factor in factors {
                let (next, overflow) = total.multipliedReportingOverflow(by: factor.value)
                guard !overflow else {
                    throw NemoChonkConfigError.invalidField(
                        factor.field,
                        "\(factor.value): the derived product does not fit in an Int"
                    )
                }
                total = next
            }
            return total
        }
        /// A derived sum that must fit an `Int` (the byte formulas add their
        /// terms after multiplying them).
        func requireSumFits(_ terms: [(value: Int, field: String)]) throws {
            var total = 0
            for term in terms {
                let (next, overflow) = total.addingReportingOverflow(term.value)
                guard !overflow else {
                    throw NemoChonkConfigError.invalidField(
                        term.field,
                        "\(term.value): the derived sum does not fit in an Int"
                    )
                }
                total = next
            }
        }
        try requirePositive(dim, "dim")
        try requirePositive(nLayers, "n_layers")
        try requirePositive(headDim, "head_dim")
        try requirePositive(hiddenDim, "hidden_dim")
        try requirePositive(nHeads, "n_heads")
        try requirePositive(nKVHeads, "n_kv_heads")
        try requirePositive(vocabSize, "vocab_size")
        try requirePositive(maxPositionEmbeddings, "max_position_embeddings")
        try requirePositiveFloat(ropeTheta, "rope_theta")
        try requirePositiveFloat(normEps, "norm_eps")
        try requirePositiveFloat(dsa.normEps, "dsa.norm_eps")
        try requirePositiveFloat(
            squaredReluTanhClampScale, "squared_relu_tanh_clamp_scale"
        )
        try requirePositiveFloat(moe.routedScale, "moe.routed_scale")
        try requirePositive(blocks.count, "hybrid_layer_pattern")
        try requireMultiple(dim, of: 32, "dim")
        try requireMultiple(hiddenDim, of: 32, "hidden_dim")
        // The MXFP8 qscale of `wo` is `[dim, (n_heads * head_dim) / 32]`, so
        // the query width is the multiple of 32 (head_dim itself need not be).
        let (queryWidth, queryOverflow) = nHeads.multipliedReportingOverflow(by: headDim)
        guard !queryOverflow else {
            throw NemoChonkConfigError.invalidField(
                "n_heads", "\(nHeads) * head_dim \(headDim) does not fit"
            )
        }
        try requireMultiple(queryWidth, of: 32, "n_heads * head_dim")
        // The sparse attention writes ONE KV head (`NemoChonkSparseState` sizes
        // k/v as `maxPositions * headDim` and the writer writes
        // `kvHeads * headDim` at `position * headDim`), and the Metal store-rows
        // kernel assumes it too.
        guard nKVHeads == 1 else {
            throw NemoChonkConfigError.invalidField(
                "n_kv_heads", "\(nKVHeads): this decoder implements single-KV-head (MQA) sparse attention"
            )
        }
        guard nHeads % nKVHeads == 0 else {
            throw NemoChonkConfigError.invalidField(
                "n_heads", "\(nHeads) is not a multiple of n_kv_heads \(nKVHeads)"
            )
        }
        try requirePositive(dsa.topk, "dsa.topk")
        try requirePositive(dsa.nHeads, "dsa.n_heads")
        try requirePositive(dsa.headDim, "dsa.head_dim")
        try requirePositive(moe.numExperts, "moe.num_experts")
        try requirePositive(moe.numExpertsPerTok, "moe.num_experts_per_tok")
        // `requiredTensors` loops `0..<num_experts` and the arena keys a pair
        // as `layer * 65_536 + expert`: a downloaded `num_experts` of 4e9 would
        // loop four billion times (and hang the load), and one past the radix
        // would alias two experts onto one slot. The published checkpoint has
        // 512.
        guard moe.numExperts <= 65_536 else {
            throw NemoChonkConfigError.invalidField(
                "moe.num_experts",
                "\(moe.numExperts): at most 65,536 routed experts (the arena's pair radix)"
            )
        }
        guard nLayers <= 4_096 else {
            throw NemoChonkConfigError.invalidField(
                "n_layers", "\(nLayers): at most 4,096 sublayers"
            )
        }
        // `requiredTensors` enumerates every routed expert's four tensors for
        // every MoE block, so the two caps above together still allowed
        // 4,096 sublayers x 65,536 experts -- hundreds of millions of tuples,
        // a hang/OOM before any catalog validation could run. Bound their
        // product too.
        let moeBlockCount = blocks.filter { $0.ffn == .moe }.count
        let (routedExpertTensors, routedOverflow) = moe.numExperts
            .multipliedReportingOverflow(by: max(1, moeBlockCount))
        guard !routedOverflow, routedExpertTensors <= 250_000 else {
            throw NemoChonkConfigError.invalidField(
                "moe.num_experts",
                "\(moe.numExperts) experts x \(moeBlockCount) MoE block(s) is "
                    + "\(routedOverflow ? "past Int.max" : "\(routedExpertTensors)") "
                    + "routed expert entries; at most 250,000 are supported"
            )
        }
        guard moe.numExpertsPerTok <= moe.numExperts else {
            throw NemoChonkConfigError.invalidField(
                "moe.num_experts_per_tok",
                "\(moe.numExpertsPerTok): cannot exceed moe.num_experts \(moe.numExperts)"
            )
        }
        try requirePositive(moe.expertHiddenDim, "moe.expert_hidden_dim")
        try requirePositive(moe.expertLatentDim, "moe.expert_latent_dim")
        try requireMultiple(moe.expertHiddenDim, of: 32, "moe.expert_hidden_dim")
        try requireMultiple(moe.expertLatentDim, of: 32, "moe.expert_latent_dim")
        // One routed expert's slot is the sum of four regions derived from
        // these two dims (`NemoChonkExpertSlotGeometry.make`):
        // hidden*latent/2 + hidden*latent/32 + latent*hidden/2 +
        // latent*hidden/32. Both the individual product AND their sum must
        // fit an Int: 3e9 x 3e9 fits as a product (9e18 < Int.max) while the
        // sum of its four regions does not, and that trapped in
        // `w2ScaleOffset` instead of being refused by name.
        let expertProduct = try requireProductFits([
            (moe.expertHiddenDim, "moe.expert_hidden_dim"),
            (moe.expertLatentDim, "moe.expert_latent_dim"),
        ])
        _ = expertProduct
        let expertRegionW1 = try requireProductFits([
            (moe.expertHiddenDim, "moe.expert_hidden_dim"),
            (moe.expertLatentDim / 2, "moe.expert_latent_dim"),
        ])
        let expertRegionScale1 = try requireProductFits([
            (moe.expertHiddenDim, "moe.expert_hidden_dim"),
            (moe.expertLatentDim / 32, "moe.expert_latent_dim"),
        ])
        let expertRegionW2 = try requireProductFits([
            (moe.expertLatentDim, "moe.expert_latent_dim"),
            (moe.expertHiddenDim / 2, "moe.expert_hidden_dim"),
        ])
        let expertRegionScale2 = try requireProductFits([
            (moe.expertLatentDim, "moe.expert_latent_dim"),
            (moe.expertHiddenDim / 32, "moe.expert_hidden_dim"),
        ])
        try requireSumFits([
            (expertRegionW1, "moe.expert_hidden_dim"),
            (expertRegionScale1, "moe.expert_latent_dim"),
            (expertRegionW2, "moe.expert_hidden_dim"),
            (expertRegionScale2, "moe.expert_latent_dim"),
        ])
        try requirePositive(gdp.nQKHeads, "gdp.n_qk_heads")
        try requirePositive(gdp.nVHeads, "gdp.n_v_heads")
        try requirePositive(gdp.qkHeadDim, "gdp.qk_head_dim")
        try requirePositive(gdp.vHeadDim, "gdp.v_head_dim")
        try requirePositive(gdp.numHouseholder, "gdp.num_householder")
        try requireMultiple(gdp.qkHeadDim, of: 4, "gdp.qk_head_dim")
        // The GDP output is written with `float4` stores (the vec4 Householder
        // and the gated norm), so the value head's width is a multiple of 4
        // too: `v_head_dim % 4` was unguarded and a width like 6 would have
        // written past the row.
        try requireMultiple(gdp.vHeadDim, of: 4, "gdp.v_head_dim")
        // The Householder loop reads one k per (vHead, step) and the state is
        // indexed `[vHeads][vHeadDim][qkHeadDim]`; the published geometry has
        // equal counts, and the Metal kernels assume it.
        guard gdp.nQKHeads == gdp.nVHeads else {
            throw NemoChonkConfigError.invalidField(
                "gdp.n_qk_heads", "\(gdp.nQKHeads): must equal gdp.n_v_heads \(gdp.nVHeads)"
            )
        }
        // The Metal convolution is hardcoded to a width-4 filter; the host form
        // reads `conv_kernel_size - 1` history slots.
        guard gdp.convKernelSize == 4 else {
            throw NemoChonkConfigError.invalidField(
                "gdp.conv_kernel_size", "\(gdp.convKernelSize): this decoder implements the width-4 convolution"
            )
        }
        try requirePositive(wideResidual.numResiduals, "residual.wide_residual.num_residuals")
        // The Metal wide-residual kernels hold `float factor[8]`.
        guard wideResidual.numResiduals <= 8 else {
            throw NemoChonkConfigError.invalidField(
                "residual.wide_residual.num_residuals",
                "\(wideResidual.numResiduals): at most 8 residual streams"
            )
        }
        // The retention is `1 - max_forget * sigmoid(-logit)`: a negative
        // `max_forget` makes it exceed 1, and a value above 1 can make it
        // negative. Both are checked by name.
        guard wideResidual.maxForget.isFinite,
              wideResidual.maxForget >= 0, wideResidual.maxForget <= 1 else {
            throw NemoChonkConfigError.invalidField(
                "residual.wide_residual.retention.max_forget",
                "\(wideResidual.maxForget): must be between 0 and 1"
            )
        }
        if let vision {
            // Token ids are compared against the tokenizer's UInt32 ids, so
            // negative values and values past UInt32 are refused by name. The
            // old `imageTokenID + 1` also trapped at Int.max.
            for (id, field) in [
                (vision.imageTokenID, "vision_encoder.image_token_id"),
                (vision.imageBreakTokenID, "vision_encoder.image_break_token_id"),
                (vision.imageEndTokenID, "vision_encoder.image_end_token_id"),
            ] {
                guard id >= 0, id <= Int(UInt32.max) else {
                    throw NemoChonkConfigError.invalidField(
                        field, "\(id): must be a token id between 0 and \(UInt32.max)"
                    )
                }
            }
            try requirePositive(vision.intermediateSize, "vision_encoder.intermediate_size")
            try requirePositive(vision.numHiddenLayers, "vision_encoder.num_hidden_layers")
            try requirePositive(vision.numAttentionHeads, "vision_encoder.num_attention_heads")
            try requirePositive(vision.spatialMergeSize, "vision_encoder.spatial_merge_size")
            try requirePositive(vision.hiddenSize, "vision_encoder.hidden_size")
            try requirePositive(vision.numChannels, "vision_encoder.num_channels")
            try requirePositive(vision.imageSize, "vision_encoder.image_size")
            try requirePositive(vision.maxImageSize, "vision_encoder.max_image_size")
            try requirePositive(vision.patchSize, "vision_encoder.patch_size")
        }
        // Every product and sum the byte formulas and the tensor shapes
        // compute.
        let sparseCount = sparseBlockIndices.count
        let gdpStateFactors = [
            (gdp.nVHeads, "gdp.n_v_heads"), (gdp.vHeadDim, "gdp.v_head_dim"),
            (gdp.qkHeadDim, "gdp.qk_head_dim"), (4, "gdpStateBytesPerBlock"),
        ]
        let gdpConvQ = try requireProductFits([
            (gdp.nQKHeads, "gdp.n_qk_heads"), (gdp.qkHeadDim, "gdp.qk_head_dim"),
        ])
        let gdpConvK = try requireProductFits([
            (gdp.nQKHeads, "gdp.n_qk_heads"), (gdp.numHouseholder, "gdp.num_householder"),
            (gdp.qkHeadDim, "gdp.qk_head_dim"),
        ])
        let gdpConvV = try requireProductFits([
            (gdp.nVHeads, "gdp.n_v_heads"), (gdp.numHouseholder, "gdp.num_householder"),
            (gdp.vHeadDim, "gdp.v_head_dim"),
        ])
        try requireSumFits([
            (gdpConvQ, "gdpConvStateBytesPerBlock"), (gdpConvK, "gdpConvStateBytesPerBlock"),
            (gdpConvV, "gdpConvStateBytesPerBlock"),
        ])
        try requireProductFits([
            (sparseCount, "hybrid_layer_pattern"), (nKVHeads, "n_kv_heads"),
            (headDim, "head_dim"), (2, "kvBytesPerPosition"), (2, "kvBytesPerPosition"),
        ])
        try requireProductFits(gdpStateFactors)
        try requireProductFits([
            (moe.numExperts, "moe.num_experts"), (moe.expertHiddenDim, "moe.expert_hidden_dim"),
        ])
        try requireProductFits([
            (moe.expertHiddenDim, "moe.expert_hidden_dim"),
            (moe.expertLatentDim, "moe.expert_latent_dim"),
        ])
        try requireProductFits([
            (vocabSize, "vocab_size"), (dim, "dim"),
        ])
        try requireProductFits([
            (moe.numExperts, "moe.num_experts"), (moeBlockIndices.count, "hybrid_layer_pattern"),
        ])
        try requireProductFits([
            (dsa.nHeads, "dsa.n_heads"), (dsa.headDim, "dsa.head_dim"),
        ])
        let hostKVFactors = try requireProductFits([
            (sparseCount, "hybrid_layer_pattern"), (2, "hostBytesPerPosition"),
            (nKVHeads, "n_kv_heads"), (headDim, "head_dim"), (4, "hostBytesPerPosition"),
        ])
        let hostIndexerFactors = try requireProductFits([
            (sparseCount, "hybrid_layer_pattern"), (dsa.headDim, "dsa.head_dim"),
            (4, "hostBytesPerPosition"),
        ])
        try requireSumFits([
            (hostKVFactors, "hostBytesPerPosition"),
            (hostIndexerFactors, "hostBytesPerPosition"),
        ])
        let stateFactors = [
            (gdp.nVHeads, "gdp.n_v_heads"), (gdp.vHeadDim, "gdp.v_head_dim"),
            (gdp.qkHeadDim, "gdp.qk_head_dim"), (4, "gdpStateBytesPerBlock"),
        ]
        let stateBytes = try requireProductFits(stateFactors)
        let convSum = gdpConvQ.addingReportingOverflow(gdpConvK)
        let convSum2 = convSum.partialValue.addingReportingOverflow(gdpConvV)
        guard !convSum.overflow, !convSum2.overflow else {
            throw NemoChonkConfigError.invalidField(
                "gdpConvStateBytesPerBlock", "the derived sum does not fit in an Int"
            )
        }
        let convBytes = try requireProductFits([
            (convSum2.partialValue, "gdpConvStateBytesPerBlock"),
            (gdp.convKernelSize - 1, "gdp.conv_kernel_size"),
            (4, "gdpConvStateBytesPerBlock"),
        ])
        let fixedSum = stateBytes.addingReportingOverflow(convBytes)
        guard !fixedSum.overflow else {
            throw NemoChonkConfigError.invalidField(
                "fixedStateBytes", "the derived sum does not fit in an Int"
            )
        }
        try requireProductFits([
            (gdpBlockIndices.count, "hybrid_layer_pattern"),
            (fixedSum.partialValue, "fixedStateBytes"),
        ])
        try validateImplementedValues()
    }

    /// Refuses a decoded value this decoder does not implement, BY FIELD NAME.
    ///
    /// `validate()` above covers the geometry the forward indexes by. This is
    /// the other half: fields that are decoded, that change the GRAPH or the
    /// arithmetic, and that no code path reads. A downloaded or hand-edited
    /// `params.json` with `expert_latent_rms_norm: false` or
    /// `vision_encoder.patch_size: 16` used to load clean and run a different
    /// graph than the file declared -- the kernels assume block 32, E4M3/E8M0,
    /// a 14-pixel patch merged 2x2, one shared expert, the shortcut read at
    /// position 1, and so on.
    ///
    /// The published checkpoint's values are the supported set. A field that is
    /// absent from `params.json` decodes to its default, which is the published
    /// value, so an older file with fewer keys still loads.
    func validateImplementedValues() throws {
        func refuse(_ field: String, _ value: String, _ detail: String) throws {
            throw NemoChonkConfigError.invalidField(field, "\(value): \(detail)")
        }
        func requireEqual<T: Equatable>(
            _ field: String, _ value: T, _ supported: T, _ detail: String
        ) throws {
            if value != supported {
                try refuse(field, "\(value)", detail)
            }
        }

        // --- wide residual: the stored init values are not read by the graph
        // (the per-block logit tensors carry the trained values), so a file that
        // changes them would run the published graph under a different declaration. ---
        try requireEqual("residual.wide_residual.write_init_scale", wideResidual.writeInitScale, 0.01,
                         "this decoder reads the trained per-block logits, not the init scale")
        try requireEqual("residual.wide_residual.retention.init", wideResidual.retentionInit, 0.999,
                         "this decoder reads the trained retention logits, not the init value")

        // --- quantization: the kernels hardcode block 32, E4M3, UE8M0 ---
        try requireEqual("quantization.block_size_in", quantization.blockSizeIn, 32,
                         "this decoder implements 32-element MXFP8 blocks")
        try requireEqual("quantization.block_size_out", quantization.blockSizeOut, 1,
                         "this decoder implements per-row output blocks")
        try requireEqual("quantization.qformat_weight", quantization.qformatWeight, "fp8_e4m3",
                         "this decoder implements E4M3 weights")
        try requireEqual("quantization.qscheme_weight", quantization.qschemeWeight, "BLOCK",
                         "this decoder implements block-scaled weights")
        try requireEqual("quantization.qformat_act", quantization.qformatAct, "fp8_e4m3",
                         "this decoder implements E4M3 activations")
        try requireEqual("quantization.qscheme_act", quantization.qschemeAct, "BLOCK",
                         "this decoder implements block-scaled activations")
        try requireEqual("quantization.use_ue8m0_for_qscales", quantization.useUE8M0ForQScales, true,
                         "this decoder implements UE8M0 block scales")
        try requireEqual("quantization.qdynamic_act", quantization.qdynamicAct, true,
                         "this decoder implements dynamic activation quantization")
        try requireEqual("quantization.quantize_kv_a", quantization.quantizeKVA, false,
                         "this decoder implements an unquantized KV-a projection")
        try requireEqual("quantization.quantize_attn_projections",
                         quantization.quantizeAttnProjections, true,
                         "this decoder implements quantized attention projections")
        try requireEqual("quantization.quantize_indexer_q_projection",
                         quantization.quantizeIndexerQProjection, true,
                         "this decoder implements a quantized indexer q projection")

        // --- moe: one shared expert, latent RMSNorm, shortcut read at pos 1 ---
        try requireEqual("moe.num_shared_experts", moe.numSharedExperts, 1,
                         "this decoder implements one shared expert per MoE block")
        try requireEqual("moe.expert_latent_rms_norm", moe.expertLatentRMSNorm, true,
                         "this decoder implements the latent RMSNorm")
        try requireEqual("moe.shortcut_moe_pos1", moe.shortcutMoEPos1, true,
                         "this decoder reads the shortcut at the block input (position 1)")
        try requireEqual("moe.use_load_balancing_bias", moe.useLoadBalancingBias, true,
                         "this decoder implements the router bias")
        try requireEqual("moe.first_k_dense_replace", moe.firstKDenseReplace, 0,
                         "this decoder implements the pattern's own dense/MoE schedule")
        try requireEqual("moe.route_every_n", moe.routeEveryN, 1,
                         "this decoder routes every position")

        // --- dsa: three decoded fields NO code path reads ---
        // `match_nope`, `fp8_indexer` and `fp8_kv_cache` are decoded into the
        // config and read by no code path, so a file that declares any of them
        // otherwise loaded clean and ran the published arithmetic under a
        // different declaration.
        //
        // The rule is the one the whole pass applies: the published
        // checkpoint's values are the supported set. For the two `fp8_*` flags
        // the published value is `true` while this decoder computes FP32
        // indexer scores and stores the sparse K/V cache in FP32 -- that
        // difference is the recorded gap (the plan's "Still open", the
        // `mxfp8Activation` conformance gate), not something a params.json can
        // opt out of. A file that declares `false` is not the checkpoint this
        // decoder was validated against, so it is refused rather than run as if
        // the flag were absent.
        try requireEqual("dsa.match_nope", dsa.matchNope, true,
                         "this decoder implements the NoPE indexer (match_nope true)")
        try requireEqual("dsa.fp8_indexer", dsa.fp8Indexer, true,
                         "the published checkpoint declares true; this decoder computes FP32 indexer scores")
        try requireEqual("dsa.fp8_kv_cache", dsa.fp8KVCache, true,
                         "the published checkpoint declares true; this decoder stores the sparse K/V cache in FP32")

        // --- the head: `unemb_logits_in_fp32` is decoded and never read ---
        // The head's logits are FP32 (`floatBuffer(config.vocabSize)`); a file
        // that declares the head in another precision would run different
        // arithmetic with nothing to notice it.
        try requireEqual("unemb_logits_in_fp32", unembLogitsInFP32, true,
                         "this decoder accumulates the head's logits in FP32")

        // --- gdp ---
        if let lower = gdp.decayLowerBound {
            try refuse("gdp.decay.lower_bound", "\(lower)",
                       "this decoder implements the unbounded softplus decay")
        }

        // --- vision: the pixel rule is hardcoded to 14 / 2 / 1540 ---
        if let vision {
            try requireEqual("vision_encoder.patch_size", vision.patchSize, 14,
                             "this decoder implements 14-pixel patches")
            try requireEqual("vision_encoder.spatial_merge_size", vision.spatialMergeSize, 2,
                             "this decoder implements a 2x2 spatial merge")
            try requireEqual("vision_encoder.image_size", vision.imageSize, 1540,
                             "this decoder implements the 1540-pixel image size")
            try requireEqual("vision_encoder.max_image_size", vision.maxImageSize, 1540,
                             "this decoder implements the 1540-pixel maximum image size")
            try requireEqual("vision_encoder.num_channels", vision.numChannels, 3,
                             "this decoder implements RGB input")
            try requireEqual("vision_encoder.mm_projector_id", vision.mmProjectorID, "patch_merge",
                             "this decoder implements the patch_merge projector")
            try requireEqual("vision_encoder.add_pre_mm_projector_layer_norm",
                             vision.addPreMMProjectorLayerNorm, true,
                             "this decoder implements the pre-projector layer norm")
            try requireEqual("vision_encoder.adapter_bias", vision.adapterBias, false,
                             "this decoder implements a bias-free adapter")
            try requireEqual("vision_encoder.projector_gelu_tanh_approximate",
                             vision.projectorGeluTanhApproximate, true,
                             "this decoder implements the tanh-approximate GELU projector")
            try requireEqual("vision_encoder.rope_theta", vision.ropeTheta, 10000.0,
                             "this decoder implements the 10000 rope theta")
            // The tower's RoPE is hardcoded to a 128-wide head (`applyRope`
            // indexes `0..<128`), while `headDim = hidden / heads` is read from
            // the config: `num_attention_heads: 32` passed validation and then
            // trapped (index out of range) in `applyRope`, and `8` silently
            // rotated half a head. Pin the geometry the tower implements.
            try requireEqual("vision_encoder.hidden_size", vision.hiddenSize, 2048,
                             "this decoder implements the 2048-wide tower")
            try requireEqual("vision_encoder.intermediate_size", vision.intermediateSize, 6144,
                             "this decoder implements the 6144-wide tower MLP")
            try requireEqual("vision_encoder.num_attention_heads", vision.numAttentionHeads, 16,
                             "this decoder implements the 16-head tower (128-wide heads)")
            try requireEqual("vision_encoder.num_hidden_layers", vision.numHiddenLayers, 30,
                             "this decoder implements the 30-layer tower")
        }
    }

    // MARK: Pattern

    /// Splits `hybrid_layer_pattern` into blocks, the way the reference's
    /// `parse_hybrid_layer_pattern` + `blocks_of_sublayers` do.
    ///
    /// Returns the 40 blocks and a per-sublayer map: one entry per pattern
    /// character, holding the index of the block it belongs to. A mixer
    /// sublayer maps to its own block; an FFN sublayer (`-`/`E`) maps to the
    /// block of the mixer before it.
    static func parsePattern(
        _ pattern: String,
        sublayerCount: Int
    ) throws -> ([NemoChonkBlock], [Int]) {
        guard pattern.count == sublayerCount else {
            throw NemoChonkConfigError.inconsistentLayout(
                "hybrid_layer_pattern has \(pattern.count) characters for n_layers=\(sublayerCount)"
            )
        }
        var blocks: [NemoChonkBlock] = []
        var blocksOfSublayers: [Int] = []
        for (sublayer, symbol) in pattern.enumerated() {
            switch symbol {
            case "M", "*":
                let mixer: NemoChonkMixerKind = symbol == "M" ? .gdp : .sparse
                blocks.append(NemoChonkBlock(
                    index: blocks.count, mixer: mixer, ffn: .none,
                    mixerSublayer: sublayer, ffnSublayer: nil
                ))
                blocksOfSublayers.append(blocks.count - 1)
            case "-", "E":
                guard let last = blocks.last, last.ffn == .none else {
                    throw NemoChonkConfigError.inconsistentLayout(
                        "unexpected '\(symbol)' at sublayer \(sublayer): blocks are a mixer (M or *) and at most one feed-forward (- or E)"
                    )
                }
                let ffn: NemoChonkFFNKind = symbol == "-" ? .dense : .moe
                blocks[blocks.count - 1] = NemoChonkBlock(
                    index: last.index, mixer: last.mixer, ffn: ffn,
                    mixerSublayer: last.mixerSublayer, ffnSublayer: sublayer
                )
                blocksOfSublayers.append(blocks.count - 1)
            default:
                throw NemoChonkConfigError.inconsistentLayout(
                    "unexpected '\(symbol)' at sublayer \(sublayer) of hybrid_layer_pattern"
                )
            }
        }
        return (blocks, blocksOfSublayers)
    }

    // MARK: Key allow-lists

    static let rootKeys: Set<String> = [
        "dim", "n_layers", "head_dim", "hidden_dim", "n_heads", "n_kv_heads",
        "rope_theta", "norm_eps", "vocab_size", "tied_embeddings",
        "max_position_embeddings", "ragged_attention", "nope", "softmax_tanh_gating",
        "llama_4_scaling", "q_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim",
        "kv_lora_rank", "v_head_dim", "ssmax_scaling", "lerope", "dsa", "yarn",
        "kv_sharing", "moe", "vision_encoder", "mtp", "hybrid_layer_pattern",
        "layer_naming_convention", "ffn_type", "squared_relu_tanh_clamp_scale",
        "unemb_logits_in_fp32", "gdp", "residual", "quantization", "converted",
    ]

    static let dsaKeys: Set<String> = [
        "topk", "n_heads", "head_dim", "rope_head_dim", "match_nope",
        "ssmax_scaling", "norm_eps", "sharing", "fp8_indexer", "fp8_kv_cache",
    ]

    static let moeKeys: Set<String> = [
        "expert_parallel", "expert_model_parallel", "route_every_n",
        "first_k_dense_replace", "num_experts", "num_experts_per_tok",
        "num_expert_groups", "num_expert_groups_per_tok", "routed_scale",
        "expert_hidden_dim", "num_shared_experts", "expert_latent_dim",
        "expert_latent_rms_norm", "shortcut_moe_pos1", "experts_fake_quant",
        "renorm_strategy", "use_load_balancing_bias", "router_bias_space",
    ]

    static let gdpKeys: Set<String> = [
        "n_qk_heads", "n_v_heads", "qk_head_dim", "v_head_dim", "conv_kernel_size",
        "output_gate", "decay", "num_householder",
    ]

    static let quantKeys: Set<String> = [
        "qscheme_act", "qformat_weight", "qdynamic_act", "qscheme_weight",
        "use_ue8m0_for_qscales", "block_size_out", "block_size_in", "quantize_kv_a",
        "qformat_act", "quantize_attn_projections", "quantize_indexer_q_projection",
    ]

    /// The published file's own MTP keys. The MTP head is not wired (Phase 7),
    /// so the block is decoded for the memory plan and the log only -- but a
    /// key this decoder does not know is still refused rather than ignored.
    static let mtpKeys: Set<String> = [
        "n_layers", "depth", "ragged_attention", "target_activation_layers",
        "norm_strategy", "dspark", "is_moe", "nope", "shortcut_moe", "dsa",
    ]

    static let visionKeys: Set<String> = [
        "image_token_id", "image_break_token_id", "image_end_token_id",
        "intermediate_size", "num_hidden_layers", "num_attention_heads",
        "mm_projector_id", "spatial_merge_size", "hidden_size", "num_channels",
        "image_size", "max_image_size", "patch_size", "rope_theta",
        "add_pre_mm_projector_layer_norm", "adapter_bias",
        "projector_gelu_tanh_approximate",
    ]

    /// The root keys this decoder ALLOW-LISTS but never reads.
    ///
    /// They are in `rootKeys` because the published `params.json` spells them,
    /// so refusing them as unknown would refuse the checkpoint itself. But an
    /// allow-listed key is not a read key: a file that sets one to a value the
    /// published snapshot does not carry is describing a graph this decoder
    /// would run as if the key were absent. `validateImplementedValues` covers
    /// the decoded fields; this is the other half, for the ones that are never
    /// decoded at all.
    ///
    /// The published values are `null` for the first group (a JSON null is how
    /// this format spells an absent optional), `false` for the two switches,
    /// `"megatron"` for the naming convention, and one `converted` flag. An
    /// ABSENT key is accepted: it decodes to the published value by definition.
    static let unreadRootNullKeys: [String] = [
        "ragged_attention", "softmax_tanh_gating", "llama_4_scaling",
        "q_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim", "kv_lora_rank",
        "v_head_dim", "yarn", "kv_sharing",
    ]

    /// The JSON TYPE every key this decoder reads must carry, by path.
    ///
    /// The typed accessors answer nil for a value of another type, and every
    /// decoded key used to be read as `x.bool(key) ?? publishedDefault`: a
    /// `"fp8_kv_cache": "false"` (a string) or a `"block_size_in": "thirty-two"`
    /// therefore decoded to the PUBLISHED default and passed
    /// `validateImplementedValues` -- the fail-closed pass never saw the file's
    /// value at all. The published `params.json`'s type is part of the
    /// published value, so a present, non-null key of the wrong JSON type is
    /// refused by name before anything is decoded.
    ///
    /// `null` is how this format spells an ABSENT optional field, so a null is
    /// accepted wherever the published file spells one (and only there: a null
    /// in a required field is refused by the decoder's own `missingField`, and a
    /// null in any other key is refused by `refuseWrongTypes`).
    ///
    /// `integer` is a JSON `number` with no fractional part: `jsonType` can
    /// only say `number`, so the whole-number test is the check's own.
    static let keyTypes: [String: String] = [
        // --- root ---
        "dim": "integer", "n_layers": "integer", "head_dim": "integer",
        "hidden_dim": "integer", "n_heads": "integer", "n_kv_heads": "integer",
        "vocab_size": "integer", "max_position_embeddings": "integer",
        "rope_theta": "number", "norm_eps": "number",
        "tied_embeddings": "boolean", "nope": "string", "ffn_type": "string",
        "squared_relu_tanh_clamp_scale": "number", "unemb_logits_in_fp32": "boolean",
        "hybrid_layer_pattern": "string", "layer_naming_convention": "string",
        "ssmax_scaling": "boolean", "lerope": "boolean",
        "ragged_attention": "null", "softmax_tanh_gating": "null",
        "llama_4_scaling": "null", "q_lora_rank": "null", "qk_rope_head_dim": "null",
        "qk_nope_head_dim": "null", "kv_lora_rank": "null", "v_head_dim": "null",
        "yarn": "null", "kv_sharing": "null",
        "dsa": "object", "moe": "object", "gdp": "object", "residual": "object",
        "quantization": "object", "vision_encoder": "object", "mtp": "object",
        "converted": "object",
        // --- dsa ---
        "dsa.topk": "integer", "dsa.n_heads": "integer", "dsa.head_dim": "integer",
        "dsa.rope_head_dim": "integer", "dsa.match_nope": "boolean",
        "dsa.ssmax_scaling": "boolean", "dsa.norm_eps": "number",
        "dsa.sharing": "string", "dsa.fp8_indexer": "boolean", "dsa.fp8_kv_cache": "boolean",
        // --- moe ---
        "moe.expert_parallel": "integer", "moe.expert_model_parallel": "integer",
        "moe.route_every_n": "integer", "moe.first_k_dense_replace": "integer",
        "moe.num_experts": "integer", "moe.num_experts_per_tok": "integer",
        "moe.num_expert_groups": "integer", "moe.num_expert_groups_per_tok": "integer",
        "moe.routed_scale": "number", "moe.expert_hidden_dim": "integer",
        "moe.num_shared_experts": "integer", "moe.expert_latent_dim": "integer",
        "moe.expert_latent_rms_norm": "boolean", "moe.shortcut_moe_pos1": "boolean",
        "moe.experts_fake_quant": "string", "moe.renorm_strategy": "string",
        "moe.use_load_balancing_bias": "boolean", "moe.router_bias_space": "string",
        // --- gdp ---
        "gdp.n_qk_heads": "integer", "gdp.n_v_heads": "integer",
        "gdp.qk_head_dim": "integer", "gdp.v_head_dim": "integer",
        "gdp.conv_kernel_size": "integer", "gdp.output_gate": "string",
        "gdp.num_householder": "integer", "gdp.decay": "object",
        "gdp.decay.activation": "string", "gdp.decay.lower_bound": "null",
        // --- residual ---
        "residual.wide_residual": "object", "residual.residual_discount": "null",
        "residual.wide_residual.num_residuals": "integer",
        "residual.wide_residual.wide_embedding": "boolean",
        "residual.wide_residual.write_init_scale": "number",
        "residual.wide_residual.retention": "object",
        "residual.wide_residual.retention.init": "number",
        "residual.wide_residual.retention.max_forget": "number",
        // --- quantization ---
        "quantization.qscheme_act": "string", "quantization.qformat_weight": "string",
        "quantization.qdynamic_act": "boolean", "quantization.qscheme_weight": "string",
        "quantization.use_ue8m0_for_qscales": "boolean",
        "quantization.block_size_out": "integer", "quantization.block_size_in": "integer",
        "quantization.quantize_kv_a": "boolean", "quantization.qformat_act": "string",
        "quantization.quantize_attn_projections": "boolean",
        "quantization.quantize_indexer_q_projection": "boolean",
        // --- vision_encoder ---
        "vision_encoder.image_token_id": "integer",
        "vision_encoder.image_break_token_id": "integer",
        "vision_encoder.image_end_token_id": "integer",
        "vision_encoder.intermediate_size": "integer",
        "vision_encoder.num_hidden_layers": "integer",
        "vision_encoder.num_attention_heads": "integer",
        "vision_encoder.mm_projector_id": "string",
        "vision_encoder.spatial_merge_size": "integer",
        "vision_encoder.hidden_size": "integer", "vision_encoder.num_channels": "integer",
        "vision_encoder.image_size": "integer", "vision_encoder.max_image_size": "integer",
        "vision_encoder.patch_size": "integer", "vision_encoder.rope_theta": "number",
        "vision_encoder.add_pre_mm_projector_layer_norm": "boolean",
        "vision_encoder.adapter_bias": "boolean",
        "vision_encoder.projector_gelu_tanh_approximate": "boolean",
        // --- mtp ---
        "mtp.n_layers": "integer", "mtp.depth": "integer", "mtp.ragged_attention": "null",
        "mtp.target_activation_layers": "string", "mtp.norm_strategy": "string",
        "mtp.dspark": "null", "mtp.is_moe": "boolean", "mtp.nope": "string",
        "mtp.shortcut_moe": "boolean", "mtp.dsa": "object",
        "mtp.dsa.topk": "integer", "mtp.dsa.n_heads": "integer",
        "mtp.dsa.head_dim": "integer", "mtp.dsa.rope_head_dim": "integer",
        "mtp.dsa.match_nope": "boolean", "mtp.dsa.ssmax_scaling": "boolean",
        "mtp.dsa.norm_eps": "number", "mtp.dsa.sharing": "null",
        "mtp.dsa.fp8_indexer": "boolean", "mtp.dsa.fp8_kv_cache": "boolean",
        // --- converted ---
        "converted.PackMxfp4RoutedExperts": "boolean",
    ]

    /// The JSON type of a value, as `keyTypes` spells it.
    static func jsonType(_ value: Any) -> String {
        if value is NSNull { return "null" }
        if let n = value as? NSNumber {
            return CFGetTypeID(n) == CFBooleanGetTypeID() ? "boolean" : "number"
        }
        if value is String { return "string" }
        if value is [Any] { return "array" }
        if value is [String: Any] { return "object" }
        return "other"
    }

    /// Refuses every present key whose JSON type is not the one the published
    /// file carries, and every integer key whose number is not a whole number.
    ///
    /// Walks the nested blocks the decoder reads (`dsa`, `moe`, `gdp`,
    /// `gdp.decay`, `residual`, `residual.wide_residual`,
    /// `residual.wide_residual.retention`, `quantization`, `vision_encoder`,
    /// `mtp`, `converted`). A key that is ABSENT is fine (it decodes to the
    /// published default). A key that is `null` is fine ONLY where the
    /// published file spells `null` (`keyTypes[path] == "null"`); anywhere else
    /// null is a value of the wrong type and is refused by name rather than
    /// silently taking the default. A key of the wrong type is refused by name,
    /// and so is a fractional number in a field the published file carries as
    /// an integer: both are JSON `number`, so the type alone cannot tell
    /// `num_expert_groups: 1.5` from `1`.
    static func refuseWrongTypes(in root: NemoChonkJSON) throws {
        func describe(_ expected: String) -> String {
            guard let first = expected.first else { return expected }
            return "aeiou".contains(first) ? "an \(expected)" : "a \(expected)"
        }
        func check(_ json: NemoChonkJSON, _ prefix: String) throws {
            for (key, value) in json.raw {
                let path = prefix.isEmpty ? key : "\(prefix).\(key)"
                guard let expected = keyTypes[path] else { continue }
                if value is NSNull {
                    guard expected == "null" else {
                        throw NemoChonkConfigError.invalidField(
                            path,
                            "null: must be \(describe(expected)), not a null"
                        )
                    }
                    continue
                }
                let actual = jsonType(value)
                if expected == "integer" {
                    guard NemoChonkJSON.isInteger(value) else {
                        throw NemoChonkConfigError.invalidField(
                            path,
                            actual == "number"
                                ? "number: must be an integer, not a fractional number"
                                : "\(actual): must be an integer, not a \(actual)"
                        )
                    }
                    continue
                }
                guard actual == expected else {
                    throw NemoChonkConfigError.invalidField(
                        path, "\(actual): must be a \(expected), not a \(actual)"
                    )
                }
                if expected == "number", !NemoChonkJSON.isFiniteFloat(value) {
                    throw NemoChonkConfigError.invalidField(
                        path,
                        "\(json.raw[key] ?? "?"): must be a finite number a Float can hold"
                    )
                }
            }
        }
        try check(root, "")
        for block in ["dsa", "moe", "gdp", "residual", "quantization", "vision_encoder", "mtp", "converted"] {
            guard let nested = root.object(block) else { continue }
            try check(nested, block)
            if let decay = nested.object("decay") { try check(decay, "\(block).decay") }
            if block == "mtp", let mtpDSA = nested.object("dsa") {
                try check(mtpDSA, "mtp.dsa")
            }
            if let wide = nested.object("wide_residual") {
                try check(wide, "\(block).wide_residual")
                if let retention = wide.object("retention") {
                    try check(retention, "\(block).wide_residual.retention")
                }
            }
        }
    }

    /// Refuses a root key that is allow-listed and never read but carries a
    /// value the published snapshot does not.
    ///
    /// `dsa.match_nope`/`fp8_indexer`/`fp8_kv_cache` and `unemb_logits_in_fp32`
    /// are decoded, so they are refused by `validateImplementedValues`; these
    /// are not decoded at all, so nothing else would ever look at them.
    static func refuseUnreadRootValues(in root: NemoChonkJSON) throws {
        func refuse(_ field: String, _ value: String, _ detail: String) throws {
            throw NemoChonkConfigError.invalidField(field, "\(value): \(detail)")
        }
        /// A present, non-null value of the wrong JSON type is refused too.
        ///
        /// The typed accessors answer nil for a value of another type, so
        /// `if let x = root.bool(key)` SKIPS the check entirely: a
        /// `converted.PackMxfp4RoutedExperts: "false"` (a string) or a
        /// `moe.expert_parallel: true` loaded clean and the decoder read the
        /// graph as if the key were absent. A key the published file carries
        /// must carry the published file's TYPE.
        func requireType(
            _ json: NemoChonkJSON, _ key: String, _ field: String,
            _ isExpected: (Any) -> Bool, _ expected: String
        ) throws {
            guard let value = json.raw[key], !(value is NSNull) else { return }
            guard isExpected(value) else {
                let actual = NemoChonkJSON.typeName(value)
                let want = expected == "integer" ? "an integer" : "a \(expected)"
                throw NemoChonkConfigError.invalidField(
                    field,
                    "\(actual): must be \(want), not a \(actual)"
                )
            }
        }
        // A key the published file spells `null` must stay null (or be absent):
        // a number, a string or an object there is a knob this graph does not
        // have.
        for key in unreadRootNullKeys where root.has(key) && !root.isNull(key) {
            try refuse(key, "\(root.raw[key] ?? "null")",
                       "this decoder implements no such field; the published checkpoint spells it null")
        }
        // Two switches the published file sets false. `ssmax_scaling` also
        // exists under `dsa` (where true is refused); this is the root copy.
        for key in ["ssmax_scaling", "lerope"] {
            try requireType(root, key, key, NemoChonkJSON.isBoolean, "boolean")
            guard let value = root.bool(key) else { continue }
            if value {
                try refuse(key, "true", "this decoder implements neither the scaled softmax nor LeRoPE")
            }
        }
        // Megatron naming is what the catalog's tensor paths assume: a MoE
        // block's FFN lives at the MIXER's sublayer index.
        try requireType(
            root, "layer_naming_convention", "layer_naming_convention",
            { $0 is String }, "string"
        )
        if let naming = root.string("layer_naming_convention"), naming != "megatron" {
            try refuse("layer_naming_convention", "'\(naming)'",
                       "this decoder implements the megatron naming the published checkpoint uses")
        }
        // `converted` records the load-time repacking the checkpoint has already
        // had done. `PackMxfp4RoutedExperts: false` means the routed experts are
        // NOT packed MXFP4, which is a different tensor layout entirely -- and
        // the decoder would read them as if they were.
        try requireType(
            root, "converted", "converted", { $0 is [String: Any] }, "object"
        )
        if let converted = root.object("converted") {
            let unknown = converted.unknownKeys(allowing: ["PackMxfp4RoutedExperts"])
            if let first = unknown.first {
                try refuse("converted.\(first)", "present",
                           "this decoder knows only converted.PackMxfp4RoutedExperts")
            }
            try requireType(
                converted, "PackMxfp4RoutedExperts", "converted.PackMxfp4RoutedExperts",
                NemoChonkJSON.isBoolean, "boolean"
            )
            if let packed = converted.bool("PackMxfp4RoutedExperts"), !packed {
                try refuse("converted.PackMxfp4RoutedExperts", "false",
                           "this decoder reads the routed experts as packed MXFP4")
            }
        }
        // The MoE block's two parallelism counts: allow-listed, never decoded,
        // and both 1 on the published checkpoint (a single-device graph).
        try requireType(root, "moe", "moe", { $0 is [String: Any] }, "object")
        if let moe = root.object("moe") {
            for key in ["expert_parallel", "expert_model_parallel"] {
                try requireType(
                    moe, key, "moe.\(key)", NemoChonkJSON.isInteger, "integer"
                )
                guard let value = moe.int(key) else { continue }
                if value != 1 {
                    try refuse("moe.\(key)", "\(value)",
                               "this decoder implements a single-device graph")
                }
            }
        }
    }

    /// Refuses a key this decoder does not know, so a new architecture knob
    /// cannot load clean and be answered by whatever the graph happens to do.
    static func refuseUnknownKeys(
        in json: NemoChonkJSON, allowing allowed: Set<String>, where where_: String
    ) throws {
        let unknown = json.unknownKeys(allowing: allowed)
        guard unknown.isEmpty else {
            throw NemoChonkConfigError.unknownField(unknown[0], where_)
        }
    }
}
