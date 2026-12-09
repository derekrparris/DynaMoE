//
//  Inkling2Weights.swift
//  DynaMoE
//
//  Tensor-name resolution for Inkling 2 Mini checkpoints.
//
//  Why this exists instead of reusing the generic binder:
//
//    1. Every name is prefixed `model.llm.` or `model.visual.`, and the text
//       tower's attention is not a conventional GQA block: it is
//       `wq_du` / `wk_dv` / `wv_dv` / `wr_du` / `wo_ud` plus a per-head sink and
//       a relative-logit projection, with the post-attention and post-MLP
//       convolutions as separate tensors.
//    2. Routed experts are FUSED banks: one `w13_weight` holds all 128 experts
//       (gate and up interleaved along the output dimension), with one scale
//       tensor per layout. There is no per-expert tensor to bind.
//    3. The same physical layer runs several times, so a role is addressed by
//       PHYSICAL layer and the visit schedule decides how often it is read.
//       Cross-pass controllers exist only on the core layers.
//    4. The vision tower lives in the same file under `model.visual.`, and the
//       DSpark sidecar in its own `mtp.safetensors` under a different root.
//
//  So the catalog does two jobs:
//    * resolve every name to an exact (scope, role, layer) slot, and
//    * FAIL CLOSED: a tensor it cannot place, a slot the plan requires and the
//      checkpoint lacks, a scale companion that should not be there, or a
//      dtype/shape that disagrees with the config is reported with its name.
//      A silently-ignored tensor is how a model runs at full speed and emits
//      the wrong distribution.
//
//  Classification is EXACT-MATCH on purpose. Tolerant suffix matching is right
//  for DeepSeek's converters, which spell scales three ways; here
//  `w13_weight` and `w13_weight_scale` are two different tensors of one bank,
//  and a suffix rule would fold the second into the first.
//

import Foundation

// MARK: - Scope

/// Which namespace a tensor name lives in.
nonisolated public enum Inkling2TensorScope: String, Sendable, Equatable {
    /// `model.llm.*` -- the text tower, its residual stack and the cross-pass
    /// queries.
    case text
    /// `model.visual.*` -- the vision tower and its projector.
    case vision
    /// The `mtp.safetensors` sidecar's rootless names (`layers.N.*`,
    /// `markov_head.*`, `fuse_weight`, ...).
    case sidecar

    public var isMainFile: Bool { self != .sidecar }

    /// This scope's position in the catalog's flat table.
    public var ordinal: Int {
        switch self {
        case .text: return 0
        case .vision: return 1
        case .sidecar: return 2
        }
    }

    /// Every scope, in `ordinal` order.
    public static let allScopes: [Inkling2TensorScope] = [.text, .vision, .sidecar]
}

// MARK: - Roles

nonisolated public enum Inkling2TensorRole: String, Sendable, Equatable, CaseIterable {
    // Model level
    case tokenEmbedding
    case embeddingNorm
    case finalNorm
    case lmHead

    // Block attention residuals and cross-pass queries
    case attnResAttnQuery
    case attnResMlpQuery
    case attnResOutputQuery
    case crossPassQuery
    case crossPassKVQuery

    // Per-layer attention
    case attnNorm
    case qInputNorm
    case kInputNorm
    case vInputNorm
    case attnWqDu
    case attnWkDv
    case attnWvDv
    case attnWrDu
    case attnWoUd
    case attnGate
    case attnSinkProj
    case attnRelLogitsProj
    case attnQL2ClipScale
    case attnRelL2ClipScale
    case attnKSconvWeight
    case attnKSconvStatic
    case attnKSconvProj
    case attnVSconvWeight
    case attnVSconvStatic
    case attnVSconvProj
    case attnSconv
    case mlpSconv

    // Per-layer feed-forward
    case mlpNorm
    case routerWeight
    case routerBias
    case expertW13
    case expertW13Scale
    case expertW13Amax
    case expertW13OuterScaleDenominator
    case expertW2
    case expertW2Scale
    case expertW2Amax
    case expertW2OuterScaleDenominator

    // Cross-pass message controllers (core layers only)
    case controllerAttnDown
    case controllerAttnForget
    case controllerAttnGain
    case controllerKDown
    case controllerKForget
    case controllerKGain
    case controllerVDown
    case controllerVForget
    case controllerVGain
    case controllerMlpDown
    case controllerMlpForget
    case controllerMlpGain

    // Vision
    case visionClassEmbedding
    case visionClsPositionEmbedding
    case visionPatchEmbedding
    case visionPositionEmbedding
    case visionNormPreWeight
    case visionNormPreBias
    case visionBlockLn1Weight
    case visionBlockLn1Bias
    case visionBlockLn2Weight
    case visionBlockLn2Bias
    case visionBlockScale1
    case visionBlockScale2
    case visionBlockQProjWeight
    case visionBlockQProjBias
    case visionBlockKProjWeight
    case visionBlockKProjBias
    case visionBlockVProjWeight
    case visionBlockVProjBias
    case visionBlockOutProjWeight
    case visionBlockOutProjBias
    case visionBlockFcWeight
    case visionBlockFcBias
    case visionBlockProjWeight
    case visionBlockProjBias
    case visionProjIn
    case visionProjOut

    // DSpark sidecar
    case draftFuseWeight
    case draftInputNorm
    case draftPostAttentionNorm
    case draftDflareNorm
    case draftQProj
    case draftKProj
    case draftVProj
    case draftOProj
    case draftQNorm
    case draftKNorm
    case draftKProjContext
    case draftVProjContext
    case draftKNormContext
    case draftGateProj
    case draftUpProj
    case draftDownProj
    case draftMarkovDflareNorm
    case draftMarkovHiddenOutWeight
    case draftMarkovHiddenOutBias
    case draftMarkovW1
    case draftMarkovRnnProjWeight
    case draftMarkovRnnProjBias
    case draftMaskEmbed
    case draftFinalNorm

    /// This role's position in `allCases`, as a plain integer.
    ///
    /// The catalog's fast path indexes a flat table with it, so it has to be a
    /// jump table rather than a search: a `firstIndex` over 104 cases would cost
    /// more than the string key it replaces. Spelled out case by case for that
    /// reason and pinned by `Inkling2TensorTableTests
    /// .testEveryRoleHasItsOwnOrdinal`, which asserts it EQUALS the case's index
    /// in `allCases` -- so adding a case without regenerating this switch fails
    /// instead of shifting the table under a role that already has a row.
    public var ordinal: Int {
        switch self {
        case .tokenEmbedding: return 0
        case .embeddingNorm: return 1
        case .finalNorm: return 2
        case .lmHead: return 3
        case .attnResAttnQuery: return 4
        case .attnResMlpQuery: return 5
        case .attnResOutputQuery: return 6
        case .crossPassQuery: return 7
        case .crossPassKVQuery: return 8
        case .attnNorm: return 9
        case .qInputNorm: return 10
        case .kInputNorm: return 11
        case .vInputNorm: return 12
        case .attnWqDu: return 13
        case .attnWkDv: return 14
        case .attnWvDv: return 15
        case .attnWrDu: return 16
        case .attnWoUd: return 17
        case .attnGate: return 18
        case .attnSinkProj: return 19
        case .attnRelLogitsProj: return 20
        case .attnQL2ClipScale: return 21
        case .attnRelL2ClipScale: return 22
        case .attnKSconvWeight: return 23
        case .attnKSconvStatic: return 24
        case .attnKSconvProj: return 25
        case .attnVSconvWeight: return 26
        case .attnVSconvStatic: return 27
        case .attnVSconvProj: return 28
        case .attnSconv: return 29
        case .mlpSconv: return 30
        case .mlpNorm: return 31
        case .routerWeight: return 32
        case .routerBias: return 33
        case .expertW13: return 34
        case .expertW13Scale: return 35
        case .expertW13Amax: return 36
        case .expertW13OuterScaleDenominator: return 37
        case .expertW2: return 38
        case .expertW2Scale: return 39
        case .expertW2Amax: return 40
        case .expertW2OuterScaleDenominator: return 41
        case .controllerAttnDown: return 42
        case .controllerAttnForget: return 43
        case .controllerAttnGain: return 44
        case .controllerKDown: return 45
        case .controllerKForget: return 46
        case .controllerKGain: return 47
        case .controllerVDown: return 48
        case .controllerVForget: return 49
        case .controllerVGain: return 50
        case .controllerMlpDown: return 51
        case .controllerMlpForget: return 52
        case .controllerMlpGain: return 53
        case .visionClassEmbedding: return 54
        case .visionClsPositionEmbedding: return 55
        case .visionPatchEmbedding: return 56
        case .visionPositionEmbedding: return 57
        case .visionNormPreWeight: return 58
        case .visionNormPreBias: return 59
        case .visionBlockLn1Weight: return 60
        case .visionBlockLn1Bias: return 61
        case .visionBlockLn2Weight: return 62
        case .visionBlockLn2Bias: return 63
        case .visionBlockScale1: return 64
        case .visionBlockScale2: return 65
        case .visionBlockQProjWeight: return 66
        case .visionBlockQProjBias: return 67
        case .visionBlockKProjWeight: return 68
        case .visionBlockKProjBias: return 69
        case .visionBlockVProjWeight: return 70
        case .visionBlockVProjBias: return 71
        case .visionBlockOutProjWeight: return 72
        case .visionBlockOutProjBias: return 73
        case .visionBlockFcWeight: return 74
        case .visionBlockFcBias: return 75
        case .visionBlockProjWeight: return 76
        case .visionBlockProjBias: return 77
        case .visionProjIn: return 78
        case .visionProjOut: return 79
        case .draftFuseWeight: return 80
        case .draftInputNorm: return 81
        case .draftPostAttentionNorm: return 82
        case .draftDflareNorm: return 83
        case .draftQProj: return 84
        case .draftKProj: return 85
        case .draftVProj: return 86
        case .draftOProj: return 87
        case .draftQNorm: return 88
        case .draftKNorm: return 89
        case .draftKProjContext: return 90
        case .draftVProjContext: return 91
        case .draftKNormContext: return 92
        case .draftGateProj: return 93
        case .draftUpProj: return 94
        case .draftDownProj: return 95
        case .draftMarkovDflareNorm: return 96
        case .draftMarkovHiddenOutWeight: return 97
        case .draftMarkovHiddenOutBias: return 98
        case .draftMarkovW1: return 99
        case .draftMarkovRnnProjWeight: return 100
        case .draftMarkovRnnProjBias: return 101
        case .draftMaskEmbed: return 102
        case .draftFinalNorm: return 103
        }
    }

    public var isExpertBank: Bool {
        switch self {
        case .expertW13, .expertW2:
            return true
        default:
            return false
        }
    }

    /// The scale/amax/denominator tensors that describe an expert bank.
    public var isExpertCompanion: Bool {
        switch self {
        case .expertW13Scale, .expertW13Amax, .expertW13OuterScaleDenominator,
             .expertW2Scale, .expertW2Amax, .expertW2OuterScaleDenominator:
            return true
        default:
            return false
        }
    }

    /// The companions whose bytes live INSIDE a resident expert slot.
    ///
    /// A slot is a byte copy of four per-expert ranges -- the two weight banks
    /// and the two scale banks -- so the scale banks are bytes an arena pays for
    /// per resident expert. The amax and outer-scale denominator are not: they
    /// are one scalar per expert, read once into a route entry rather than
    /// copied into the slot.
    public var isExpertScaleBank: Bool {
        switch self {
        case .expertW13Scale, .expertW2Scale:
            return true
        default:
            return false
        }
    }

    public var isVision: Bool {
        switch self {
        case .visionClassEmbedding, .visionClsPositionEmbedding, .visionPatchEmbedding,
             .visionPositionEmbedding, .visionNormPreWeight, .visionNormPreBias,
             .visionBlockLn1Weight, .visionBlockLn1Bias, .visionBlockLn2Weight,
             .visionBlockLn2Bias, .visionBlockScale1, .visionBlockScale2,
             .visionBlockQProjWeight, .visionBlockQProjBias, .visionBlockKProjWeight,
             .visionBlockKProjBias, .visionBlockVProjWeight, .visionBlockVProjBias,
             .visionBlockOutProjWeight, .visionBlockOutProjBias, .visionBlockFcWeight,
             .visionBlockFcBias, .visionBlockProjWeight, .visionBlockProjBias,
             .visionProjIn, .visionProjOut:
            return true
        default:
            return false
        }
    }

    public var isDraft: Bool {
        switch self {
        case .draftFuseWeight, .draftInputNorm, .draftPostAttentionNorm, .draftDflareNorm,
             .draftQProj, .draftKProj, .draftVProj, .draftOProj, .draftQNorm, .draftKNorm,
             .draftKProjContext, .draftVProjContext, .draftKNormContext, .draftGateProj,
             .draftUpProj, .draftDownProj, .draftMarkovDflareNorm,
             .draftMarkovHiddenOutWeight, .draftMarkovHiddenOutBias, .draftMarkovW1,
             .draftMarkovRnnProjWeight, .draftMarkovRnnProjBias, .draftMaskEmbed,
             .draftFinalNorm:
            return true
        default:
            return false
        }
    }

    /// Roles only the core (looped) layers carry.
    public var isCrossPassController: Bool {
        switch self {
        case .controllerAttnDown, .controllerAttnForget, .controllerAttnGain,
             .controllerKDown, .controllerKForget, .controllerKGain,
             .controllerVDown, .controllerVForget, .controllerVGain,
             .controllerMlpDown, .controllerMlpForget, .controllerMlpGain:
            return true
        default:
            return false
        }
    }

    /// Roles only full-attention layers carry: the separately normalized Q/K/V
    /// inputs and the dynamic convolution projections.
    public var isFullAttentionOnly: Bool {
        switch self {
        case .qInputNorm, .kInputNorm, .vInputNorm,
             .attnKSconvStatic, .attnVSconvStatic, .attnKSconvProj, .attnVSconvProj:
            return true
        default:
            return false
        }
    }

    /// Roles only sliding (local) layers carry: the single attention norm and
    /// the static K/V convolutions.
    public var isLocalOnly: Bool {
        switch self {
        case .attnNorm, .attnKSconvWeight, .attnVSconvWeight:
            return true
        default:
            return false
        }
    }

    /// Expert-bank companions, which only the NVFP4 layout publishes.
    public var isNVFP4OnlyCompanion: Bool {
        self == .expertW13Amax || self == .expertW13OuterScaleDenominator
            || self == .expertW2Amax || self == .expertW2OuterScaleDenominator
    }
}

// MARK: - Slots

/// One tensor as the catalog sees it: name, storage dtype and logical shape.
nonisolated public struct Inkling2TensorRef: Sendable, Equatable {
    public let name: String
    public let dtype: String
    public let shape: [Int]
    public let shardIndex: UInt32?
    public let byteOffset: UInt64?

    public init(
        name: String,
        dtype: String,
        shape: [Int],
        shardIndex: UInt32? = nil,
        byteOffset: UInt64? = nil
    ) {
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.shardIndex = shardIndex
        self.byteOffset = byteOffset
    }

    /// Parses the Rust summary's `shapeDisplay` ("[128, 2304, 1152]").
    public init(metadata: TensorMetadata) {
        let digits = metadata.shapeDisplay
            .split(whereSeparator: { $0 == "[" || $0 == "]" || $0 == "," || $0 == " " })
            .compactMap { Int($0) }
        self.init(
            name: metadata.name,
            dtype: metadata.dtype,
            shape: digits,
            shardIndex: metadata.shardIndex,
            byteOffset: metadata.offsetStart
        )
    }

    /// Whether the safetensors dtype is one the Inkling 2 kernels understand.
    /// `U8` is here because NVFP4 values and E8M0 scales are both stored as it.
    public var isSupportedDtype: Bool {
        let upper = dtype.uppercased()
        return upper.contains("BF16") || upper.contains("F32") || upper.contains("F16")
            || upper.contains("F8_E4M3") || upper == "U8" || upper.contains("F8_E8M0")
    }

    /// The tensor's element count, SATURATING rather than trapping.
    ///
    /// A shape comes out of a shard's header, and a corrupt header can name
    /// digits that multiply past `Int.max`. The catalog is ceilinged on layer
    /// numbers for exactly this reason (a name is not a bound); an unchecked
    /// reduce here turned the same class of input into an arithmetic trap inside
    /// the load, which is neither the named refusal the catalog exists to give
    /// nor something a caller can handle. A saturated count fails the
    /// shard-bounds check in `Inkling2SnapshotWeights` instead, which is where a
    /// wrong shape belongs.
    public var elementCount: Int {
        // A non-positive dimension is a malformed shape and is worth ZERO
        // elements, not one. The old `max(1, next)` folded `[128, 0, 1024]` into
        // a tensor with 128x1x1024 elements, so a corrupt header named a range
        // the shard does not have and the bounds check passed. The catalog
        // refuses the shape itself in `validate`; this is the saturating count a
        // caller can still price.
        shape.reduce(1) { partial, next in
            guard next > 0, partial > 0 else { return 0 }
            let (product, overflow) = partial.multipliedReportingOverflow(by: next)
            return overflow ? Int.max : product
        }
    }
}

/// Where a tensor lives in the model: a role, a scope and optionally a layer.
nonisolated public struct Inkling2TensorSlot: Sendable, Equatable {
    public let role: Inkling2TensorRole
    public let scope: Inkling2TensorScope
    /// Text/vision block index, or the draft layer for sidecar roles, or nil
    /// for model-level tensors.
    public let layer: Int?
    public let ref: Inkling2TensorRef

    public var key: String {
        "\(scope.rawValue)|\(role.rawValue)|\(layer.map(String.init) ?? "-")"
    }
}

// MARK: - Catalog

nonisolated public struct Inkling2WeightCatalog: Sendable {

    public let slots: [Inkling2TensorSlot]
    /// Names the catalog could not place. The load refuses when this is not empty.
    public let unconsumed: [String]
    /// Two different tensors that resolve to the same role.
    public let duplicateRoles: [String]
    /// Tensors naming a layer the config does not have.
    public let outOfRangeLayers: [String]

    private let index: [String: Inkling2TensorSlot]

    /// The same index, packed: an `Int32` slot index per (scope, role, layer),
    /// or -1.
    ///
    /// A position's encode looks a tensor up 2,086 times and the string key is
    /// what it costs: measured at `-O` on this machine a
    /// `"\(scope)|\(role)|\(layer)"` interpolated key hashes at 91.5 ns
    /// against 0.9 ns for two jump-table ordinals and one array. The layers are
    /// packed as `layer + 1` so a layerless tensor (the embedding, the head)
    /// shares the table with layer 0 instead of needing a second one.
    private let slotTable: [Int32]
    /// `Inkling2TensorRole.allCases.count`, the role axis of the table.
    private let roleCount: Int
    /// The layer axis: the deepest layer any slot names, plus one for layerless.
    private let layerStride: Int

    /// Whether `lookup` takes the packed table.
    ///
    /// On since slice 61; off is the string-keyed arm the flat table is measured
    /// against (`testWhatTheCatalogTableAndTheBankHeaderAreWorthToAPosition`),
    /// never a production setting.
    nonisolated(unsafe) public static var usesSlotTable = true

    /// Builds the catalog from every tensor in the main file and, when it is
    /// supplied, the DSpark sidecar. `layerCount` is the text tower's physical
    /// layer count; the vision block count is taken from the tensors themselves.
    public init(
        mainFile tensors: [Inkling2TensorRef],
        sidecar: [Inkling2TensorRef] = [],
        layerCount: Int
    ) {
        var collected: [Inkling2TensorSlot] = []
        var duplicates: [String] = []
        var outOfRange: [String] = []
        var unconsumed: [String] = []
        var byKey: [String: Inkling2TensorSlot] = [:]

        func place(_ tensor: Inkling2TensorRef, scope: Inkling2TensorScope) {
            guard let slot = Self.classify(name: tensor.name, ref: tensor, scope: scope) else {
                unconsumed.append(tensor.name)
                return
            }
            if slot.scope == .text, let layer = slot.layer, layer < 0 || layer >= max(0, layerCount) {
                outOfRange.append("\(tensor.name) names layer \(layer) of \(layerCount)")
            }
            if let existing = byKey[slot.key] {
                duplicates.append(
                    "\(existing.ref.name) and \(tensor.name) both resolve to "
                        + "\(slot.scope.rawValue) \(slot.role.rawValue)"
                        + (slot.layer.map { " layer \($0)" } ?? "")
                )
                collected.append(slot)
                return
            }
            collected.append(slot)
            byKey[slot.key] = slot
        }

        for tensor in Self.coalescingExpertBanks(tensors) {
            // The main file holds text and vision names; the `model.llm.` /
            // `model.visual.` prefix decides which, never a substring search.
            if tensor.name.hasPrefix("model.visual.") {
                place(tensor, scope: .vision)
            } else if tensor.name.hasPrefix("model.llm.") {
                place(tensor, scope: .text)
            } else {
                unconsumed.append(tensor.name)
            }
        }
        for tensor in sidecar {
            place(tensor, scope: .sidecar)
        }

        self.slots = collected
        self.unconsumed = unconsumed
        self.duplicateRoles = duplicates
        self.outOfRangeLayers = outOfRange
        self.index = byKey

        let roles = Inkling2TensorRole.allCases.count
        let scopes = Inkling2TensorScope.allScopes.count
        // A layerless slot sits at code 0 and layer L at L + 1. The table is
        // sized by the deepest layer any slot NAMES, so a lookup for a layer
        // past the checkpoint's own is a miss rather than an out-of-bounds.
        //
        // The axis is CEILINGED because a name is not a bound: a corrupt header
        // naming `layers.999999999.…` would size this table at 10^9 * scopes *
        // roles entries (terabytes) and `outOfRangeLayers` would refuse only
        // after the allocation. A slot past the ceiling is dropped from the
        // table -- a lookup there is a miss -- and `validate` is what refuses a
        // checkpoint that named it, so the ceiling changes nothing that loads.
        let namedDeepest = collected.compactMap(\.layer).max() ?? -1
        let deepest = min(namedDeepest, 4_096)
        let layers = max(1, deepest + 2)
        var table = [Int32](repeating: -1, count: scopes * roles * layers)
        // First occurrence wins, exactly as the string index above does: a
        // duplicate slot is collected (so a diagnostic can name both) but is not
        // what a lookup answers.
        var firstIndex: [String: Int32] = [:]
        for (index, slot) in collected.enumerated() where firstIndex[slot.key] == nil {
            firstIndex[slot.key] = Int32(index)
        }
        for slot in collected {
            guard let index = firstIndex[slot.key], index >= 0 else { continue }
            // `layer` comes from a tensor NAME, so it is checkpoint-controlled:
            // `layer + 1` on `Int.max` traps, and a corrupt name must be a miss.
            let code: Int
            if let layer = slot.layer {
                guard layer >= 0, layer < layers - 1 else { continue }
                code = layer + 1
            } else {
                code = 0
            }
            guard code >= 0, code < layers else { continue }
            let packed = (slot.scope.ordinal * roles + slot.role.ordinal) * layers + code
            if table[packed] < 0 { table[packed] = index }
        }
        self.slotTable = table
        self.roleCount = roles
        self.layerStride = layers
    }

    /// Reassembles the fused expert banks the Rust summary reports split.
    ///
    /// The generic loader expands every stacked 3D tensor whose first dimension
    /// is an expert count into one `TensorMetadata` per expert
    /// (`...mlp.experts.0.w13_weight_scale`, `...experts.1.w13_weight_scale`, ...),
    /// because the generic engine binds experts one at a time. This family's
    /// banks are read WHOLE -- one scale tensor serves all 128 experts' rows --
    /// so the split view is coalesced back to the checkpoint's own name, with
    /// the bank's shape restored from the sub-shape and its offset from expert 0
    /// (the entries are contiguous, which the per-expert offsets themselves are
    /// checked to confirm).
    static func coalescingExpertBanks(_ tensors: [Inkling2TensorRef]) -> [Inkling2TensorRef] {
        struct GroupKey: Hashable {
            let prefix: String
            let suffix: String
            let dtype: String
        }
        var order: [GroupKey] = []
        var groups: [GroupKey: [(index: Int, ref: Inkling2TensorRef, subshape: [Int])]] = [:]
        var passthrough: [Inkling2TensorRef] = []

        for tensor in tensors {
            guard let split = splitExpertEntry(tensor.name) else {
                passthrough.append(tensor)
                continue
            }
            let key = GroupKey(prefix: split.prefix, suffix: split.suffix, dtype: tensor.dtype)
            if groups[key] == nil { order.append(key) }
            groups[key, default: []].append((split.index, tensor, tensor.shape))
        }

        var reassembled: [Inkling2TensorRef] = passthrough
        for key in order {
            guard var entries = groups[key] else { continue }
            entries.sort { $0.index < $1.index }
            let indices = entries.map(\.index)
            let contiguous = indices == Array(0..<indices.count)
            let subshape = entries.first?.subshape ?? []
            // Every entry must describe the same sub-shape, and expert E must sit
            // exactly E banks after expert 0: otherwise this is a name family
            // that merely looks split, and fusing it would invent an offset.
            let uniform = entries.allSatisfy { $0.subshape == subshape }
            let firstOffset = entries.first?.ref.byteOffset ?? 0
            // The bank's byte width, not its element count times a width literal:
            // `byteCount` saturates, so a corrupt header cannot turn this stride
            // into a trap on a count that already saturated.
            let perExpertBytes = entries.first.map { Self.byteCount($0.ref) } ?? 0
            let stridesAgree = entries.allSatisfy { entry in
                // Checked: a saturated width times a large expert index would
                // trap here, during catalog construction, before `validate`
                // could refuse the header that produced it. An overflow means
                // "not a contiguous bank", which falls through to passthrough.
                let (stride, strideOverflow) = UInt64(entry.index)
                    .multipliedReportingOverflow(by: UInt64(perExpertBytes))
                guard !strideOverflow else { return false }
                let (expected, expectedOverflow) = firstOffset.addingReportingOverflow(stride)
                guard !expectedOverflow else { return false }
                return (entry.ref.byteOffset ?? 0) == expected
            }
            guard contiguous, uniform, stridesAgree, !subshape.isEmpty else {
                // Appended to `reassembled`, not to `passthrough`: that array
                // was copied into `reassembled` above, so an append to it after
                // the copy is lost -- and the tensors would vanish from the
                // catalog without even being reported as unconsumed.
                reassembled.append(contentsOf: entries.map(\.ref))
                continue
            }
            reassembled.append(
                Inkling2TensorRef(
                    name: key.prefix + key.suffix,
                    dtype: key.dtype,
                    shape: [entries.count] + subshape,
                    shardIndex: entries.first?.ref.shardIndex,
                    byteOffset: firstOffset
                )
            )
        }
        // Preserve the file's own order as far as the grouping allows: a
        // catalog is order-independent, but a diagnostic that prints an
        // unplaced name reads better beside its neighbours.
        return reassembled
    }

    /// `model.llm.layers.N.mlp.experts.E.<suffix>` -> (prefix, E, suffix), nil
    /// when the name is not a per-expert entry.
    static func splitExpertEntry(_ name: String) -> (prefix: String, index: Int, suffix: String)? {
        guard let range = name.range(of: ".mlp.experts.") else { return nil }
        let prefix = String(name[..<range.upperBound])
        let rest = name[range.upperBound...]
        let parts = rest.split(separator: ".", maxSplits: 1, omittingEmptySubsequences: false)
        guard parts.count == 2, let index = Int(parts[0]), index >= 0 else { return nil }
        return (prefix, index, String(parts[1]))
    }

    /// Bytes per stored element, for the contiguity check above.
    static func storageWidth(_ dtype: String) -> Int {
        let upper = dtype.uppercased()
        if upper == "U8" || upper.contains("F8") { return 1 }
        if upper.contains("BF16") || upper.contains("F16") { return 2 }
        if upper.contains("F32") { return 4 }
        return 2
    }

    public func tensor(
        _ role: Inkling2TensorRole,
        scope: Inkling2TensorScope? = nil,
        layer: Int? = nil
    ) -> Inkling2TensorRef? {
        guard Inkling2EncodeCensus.isEnabled else {
            return lookup(role, scope: scope, layer: layer)
        }
        let began = Inkling2EncodeCensus.began()
        let ref = lookup(role, scope: scope, layer: layer)
        Inkling2EncodeCensus.finished(.catalogLookups, since: began)
        return ref
    }

    /// The lookup itself. One call rather than a closure in `tensor`, because
    /// the key it builds is what the census is pricing.
    ///
    /// The packed path builds no string at all: two ordinals (both jump tables)
    /// and one array read, which is what took this from 0.26 ms of a position's
    /// 1.8 ms of encode to 0.002. The string arm stays for the packed table's own
    /// A/B and as the definition the packed table is pinned against.
    @inline(__always)
    func lookup(
        _ role: Inkling2TensorRole, scope: Inkling2TensorScope?, layer: Int?
    ) -> Inkling2TensorRef? {
        let resolved = scope ?? Self.defaultScope(role)
        guard Self.usesSlotTable else {
            return index[Self.key(role, scope: resolved, layer: layer)]?.ref
        }
        // `layer < 0` is a miss, not the layerless slot: the string path
        // answered `"…|-1"` and nothing else, and a caller that computed a
        // negative layer must not be handed the embedding. The upper bound is
        // checked BEFORE the add, because `Int.max + 1` traps.
        let code: Int
        if let layer {
            guard layer >= 0, layer < layerStride - 1 else { return nil }
            code = layer + 1
        } else {
            code = 0
        }
        guard code < layerStride else { return nil }
        let slot = slotTable[(resolved.ordinal * roleCount + role.ordinal) * layerStride + code]
        return slot < 0 ? nil : slots[Int(slot)].ref
    }

    /// Which scope a role lives in when the caller does not say. Vision and
    /// draft roles only ever exist in their own scope, and a lookup that named
    /// no scope defaulted to `.text` found nothing -- which is how
    /// `visionPatchEmbedding` came back missing from a checkpoint that has it.
    public static func defaultScope(_ role: Inkling2TensorRole) -> Inkling2TensorScope {
        if role.isVision { return .vision }
        if role.isDraft { return .sidecar }
        return .text
    }

    public static func key(
        _ role: Inkling2TensorRole,
        scope: Inkling2TensorScope? = nil,
        layer: Int? = nil
    ) -> String {
        let resolved = scope ?? defaultScope(role)
        return "\(resolved.rawValue)|\(role.rawValue)|\(layer.map(String.init) ?? "-")"
    }

    /// Slots of one role, ascending by layer, for the "which layers have this" checks.
    public func layers(of role: Inkling2TensorRole, scope: Inkling2TensorScope? = nil) -> [Int] {
        let resolved = scope ?? Self.defaultScope(role)
        return Set(slots.filter { $0.role == role && $0.scope == resolved }.compactMap(\.layer)).sorted()
    }

    /// Bytes of every tensor that is not an expert bank, i.e. what a dense pin
    /// or a residency plan would keep.
    public var nonExpertBytes: Int {
        slots.filter { !$0.role.isExpertBank && !$0.role.isExpertCompanion }
            .reduce(0) { $0 + Self.byteCount($1.ref) }
    }

    public var expertBankBytes: Int {
        slots.filter { $0.role.isExpertBank || $0.role.isExpertCompanion }
            .reduce(0) { $0 + Self.byteCount($1.ref) }
    }

    /// Bytes of one tensor, at the width its dtype stores.
    ///
    /// The width is applied with an overflow check, because `elementCount`
    /// SATURATES rather than trapping by design: a corrupt header can name digits
    /// that multiply past `Int.max`, and `Int.max * 2` traps in exactly the load
    /// the saturation exists to make survivable. A saturated byte count fails the
    /// shard-bounds check in `Inkling2SnapshotWeights`, which is where a wrong
    /// shape belongs, instead of killing the process on a number no plan can use.
    ///
    /// `storageWidth` is the same rule, so the two cannot disagree about what a
    /// dtype costs.
    public static func byteCount(_ ref: Inkling2TensorRef) -> Int {
        let values = ref.elementCount
        let width = storageWidth(ref.dtype)
        let (bytes, overflow) = values.multipliedReportingOverflow(by: width)
        return overflow ? Int.max : bytes
    }

    // MARK: Classification

    /// Resolves one tensor name within its scope.
    static func classify(
        name: String,
        ref: Inkling2TensorRef,
        scope: Inkling2TensorScope
    ) -> Inkling2TensorSlot? {
        func slot(_ role: Inkling2TensorRole, layer: Int? = nil) -> Inkling2TensorSlot {
            Inkling2TensorSlot(role: role, scope: scope, layer: layer, ref: ref)
        }
        switch scope {
        case .text:
            guard let rest = remainder(of: name, prefix: "model.llm.") else { return nil }
            switch rest {
            case "embed.weight": return slot(.tokenEmbedding)
            case "embed_norm.weight": return slot(.embeddingNorm)
            case "norm.weight": return slot(.finalNorm)
            case "unembed.weight": return slot(.lmHead)
            case "middle_cycle_cross_pass_queries": return slot(.crossPassQuery)
            case "middle_cycle_cross_pass_kv_queries": return slot(.crossPassKVQuery)
            default: break
            }
            if let queryRest = remainder(of: rest, prefix: "attn_res.attn_queries.") {
                guard let index = Int(queryRest) else { return nil }
                return slot(.attnResAttnQuery, layer: index)
            }
            if let queryRest = remainder(of: rest, prefix: "attn_res.mlp_queries.") {
                guard let index = Int(queryRest) else { return nil }
                return slot(.attnResMlpQuery, layer: index)
            }
            if rest == "attn_res.output_query" { return slot(.attnResOutputQuery) }
            guard let layerRest = remainder(of: rest, prefix: "layers.") else { return nil }
            let parts = layerRest.split(separator: ".", maxSplits: 1, omittingEmptySubsequences: false)
            guard parts.count == 2, let layer = Int(parts[0]), layer >= 0 else { return nil }
            guard let role = textLayerRole(String(parts[1])) else { return nil }
            return slot(role, layer: layer)

        case .vision:
            guard let rest = remainder(of: name, prefix: "model.visual.") else { return nil }
            if let entry = visionModelTensors.first(where: { $0.name == rest }) {
                return slot(entry.role)
            }
            guard let blockRest = remainder(of: rest, prefix: "backbone.layers.") else { return nil }
            let parts = blockRest.split(separator: ".", maxSplits: 1, omittingEmptySubsequences: false)
            guard parts.count == 2, let block = Int(parts[0]), block >= 0 else { return nil }
            guard let entry = visionBlockTensors.first(where: { $0.name == String(parts[1]) })
            else { return nil }
            return slot(entry.role, layer: block)

        case .sidecar:
            switch name {
            case "fuse_weight": return slot(.draftFuseWeight)
            case "mask_embed": return slot(.draftMaskEmbed)
            case "norm.weight": return slot(.draftFinalNorm)
            case "markov_head.dflare_norm.weight": return slot(.draftMarkovDflareNorm)
            case "markov_head.hidden_out.weight": return slot(.draftMarkovHiddenOutWeight)
            case "markov_head.hidden_out.bias": return slot(.draftMarkovHiddenOutBias)
            case "markov_head.markov_w1.weight": return slot(.draftMarkovW1)
            case "markov_head.rnn_proj.weight": return slot(.draftMarkovRnnProjWeight)
            case "markov_head.rnn_proj.bias": return slot(.draftMarkovRnnProjBias)
            default: break
            }
            guard let layerRest = remainder(of: name, prefix: "layers.") else { return nil }
            let parts = layerRest.split(separator: ".", maxSplits: 1, omittingEmptySubsequences: false)
            guard parts.count == 2, let layer = Int(parts[0]), layer >= 0 else { return nil }
            guard let role = sidecarLayerRole(String(parts[1])) else { return nil }
            return slot(role, layer: layer)
        }
    }

    /// The body of a `model.llm.layers.N.` name.
    static func textLayerRole(_ body: String) -> Inkling2TensorRole? {
        switch body {
        case "attn_norm.weight": return .attnNorm
        case "q_input_norm.weight": return .qInputNorm
        case "k_input_norm.weight": return .kInputNorm
        case "v_input_norm.weight": return .vInputNorm
        case "attn.wq_du.weight": return .attnWqDu
        case "attn.wk_dv.weight": return .attnWkDv
        case "attn.wv_dv.weight": return .attnWvDv
        case "attn.wr_du.weight": return .attnWrDu
        case "attn.wo_ud.weight": return .attnWoUd
        case "attn.gate_attn.weight": return .attnGate
        case "attn.attn_sink_proj.weight": return .attnSinkProj
        case "attn.rel_logits_proj.proj": return .attnRelLogitsProj
        case "attn.q_l2_clip.scale": return .attnQL2ClipScale
        case "attn.rel_l2_clip.scale": return .attnRelL2ClipScale
        case "attn.k_sconv.weight": return .attnKSconvWeight
        case "attn.k_sconv.static_w": return .attnKSconvStatic
        case "attn.k_sconv.weight_proj": return .attnKSconvProj
        case "attn.v_sconv.weight": return .attnVSconvWeight
        case "attn.v_sconv.static_w": return .attnVSconvStatic
        case "attn.v_sconv.weight_proj": return .attnVSconvProj
        case "attn_sconv.weight": return .attnSconv
        case "mlp_sconv.weight": return .mlpSconv
        case "mlp_norm.weight": return .mlpNorm
        case "mlp.gate.weight": return .routerWeight
        case "mlp.gate.bias": return .routerBias
        case "mlp.experts.w13_weight": return .expertW13
        case "mlp.experts.w13_weight_scale": return .expertW13Scale
        case "mlp.experts.w13_weight_amax": return .expertW13Amax
        case "mlp.experts.w13_weight_outer_scale_denominator": return .expertW13OuterScaleDenominator
        case "mlp.experts.w2_weight": return .expertW2
        case "mlp.experts.w2_weight_scale": return .expertW2Scale
        case "mlp.experts.w2_weight_amax": return .expertW2Amax
        case "mlp.experts.w2_weight_outer_scale_denominator": return .expertW2OuterScaleDenominator
        case "controllers.attn.down_weight": return .controllerAttnDown
        case "controllers.attn.forget_weight": return .controllerAttnForget
        case "controllers.attn.gain_weight": return .controllerAttnGain
        case "controllers.k.down_weight": return .controllerKDown
        case "controllers.k.forget_weight": return .controllerKForget
        case "controllers.k.gain_weight": return .controllerKGain
        case "controllers.v.down_weight": return .controllerVDown
        case "controllers.v.forget_weight": return .controllerVForget
        case "controllers.v.gain_weight": return .controllerVGain
        case "controllers.mlp.down_weight": return .controllerMlpDown
        case "controllers.mlp.forget_weight": return .controllerMlpForget
        case "controllers.mlp.gain_weight": return .controllerMlpGain
        default: return nil
        }
    }

    /// The vision tower's model-level tensors, in the checkpoint's own spelling
    /// after the `model.visual.` prefix.
    ///
    /// ONE table serves three readers: `classify` resolves a name through it,
    /// `validate` refuses a checkpoint that is missing any of its roles, and
    /// `Inkling2Preflight.visionTowerIsPresent` builds the composer's gate from
    /// the same names. That is the point: the gate used to be a hand-written
    /// subset (eight names, block 0 only) whose doc claimed it was "every tower
    /// tensor the catalog requires", so a partial publication opened the
    /// attachment button and the launch then refused the turn in `validate`.
    static let visionModelTensors: [(role: Inkling2TensorRole, name: String)] = [
        (.visionClassEmbedding, "backbone.embeddings.class_embedding"),
        (.visionClsPositionEmbedding, "backbone.embeddings.cls_position_embedding"),
        (.visionPatchEmbedding, "backbone.embeddings.patch_embedding.weight"),
        (.visionPositionEmbedding, "backbone.embeddings.position_embedding"),
        (.visionNormPreWeight, "backbone.ln_pre.weight"),
        (.visionNormPreBias, "backbone.ln_pre.bias"),
        (.visionProjIn, "proj_in.weight"),
        (.visionProjOut, "proj_out.weight")
    ]

    /// The vision tower's per-block tensors, in the checkpoint's own spelling
    /// after the `model.visual.backbone.layers.N.` prefix. Same three readers,
    /// so a block the tower cannot run without cannot be dropped from the gate.
    static let visionBlockTensors: [(role: Inkling2TensorRole, name: String)] = [
        (.visionBlockLn1Weight, "ln_1.weight"),
        (.visionBlockLn1Bias, "ln_1.bias"),
        (.visionBlockLn2Weight, "ln_2.weight"),
        (.visionBlockLn2Bias, "ln_2.bias"),
        (.visionBlockScale1, "ls_1.gamma"),
        (.visionBlockScale2, "ls_2.gamma"),
        (.visionBlockQProjWeight, "self_attn.q_proj.weight"),
        (.visionBlockQProjBias, "self_attn.q_proj.bias"),
        (.visionBlockKProjWeight, "self_attn.k_proj.weight"),
        (.visionBlockKProjBias, "self_attn.k_proj.bias"),
        (.visionBlockVProjWeight, "self_attn.v_proj.weight"),
        (.visionBlockVProjBias, "self_attn.v_proj.bias"),
        (.visionBlockOutProjWeight, "self_attn.out_proj.weight"),
        (.visionBlockOutProjBias, "self_attn.out_proj.bias"),
        (.visionBlockFcWeight, "mlp.c_fc.weight"),
        (.visionBlockFcBias, "mlp.c_fc.bias"),
        (.visionBlockProjWeight, "mlp.c_proj.weight"),
        (.visionBlockProjBias, "mlp.c_proj.bias")
    ]

    /// Every vision tensor name a checkpoint with `blockCount` tower blocks has
    /// to publish, in the index's spelling. The composer's gate asks for this
    /// whole list, so its answer cannot be weaker than `validate`'s.
    public static func visionTensorNames(blockCount: Int) -> [String] {
        var names = visionModelTensors.map { "model.visual." + $0.name }
        guard blockCount > 0 else { return names }
        for block in 0..<blockCount {
            for entry in visionBlockTensors {
                names.append("model.visual.backbone.layers.\(block).\(entry.name)")
            }
        }
        return names
    }

    /// The body of a sidecar `layers.N.` name.
    static func sidecarLayerRole(_ body: String) -> Inkling2TensorRole? {
        switch body {
        case "dflare_norm.weight": return .draftDflareNorm
        case "input_layernorm.weight": return .draftInputNorm
        case "post_attention_layernorm.weight": return .draftPostAttentionNorm
        case "mlp.down_proj.weight": return .draftDownProj
        case "mlp.gate_proj.weight": return .draftGateProj
        case "mlp.up_proj.weight": return .draftUpProj
        case "self_attn.k_norm.weight": return .draftKNorm
        case "self_attn.k_norm_ctx.weight": return .draftKNormContext
        case "self_attn.k_proj.weight": return .draftKProj
        case "self_attn.k_proj_ctx.weight": return .draftKProjContext
        case "self_attn.o_proj.weight": return .draftOProj
        case "self_attn.q_norm.weight": return .draftQNorm
        case "self_attn.q_proj.weight": return .draftQProj
        case "self_attn.v_proj.weight": return .draftVProj
        case "self_attn.v_proj_ctx.weight": return .draftVProjContext
        default: return nil
        }
    }

    private static func remainder(of name: String, prefix: String) -> String? {
        guard name.hasPrefix(prefix) else { return nil }
        return String(name.dropFirst(prefix.count))
    }
}

// MARK: - Query unpacking

/// How the checkpoint's packed query tensors map onto the reference's logical
/// parameters. Every one is pinned by a test: the counts alone would leave the
/// row order ambiguous, and a swapped row is a silent numeric error.
nonisolated public enum Inkling2QueryUnpacking {

    /// `attn_res.attn_queries.N` belongs to text layer `N + 1`: the reference
    /// gives layer 0 no attention-input read (`attention_input is None`), so
    /// there are 23 tensors for 24 layers. Full-attention layers publish THREE
    /// queries (Q, K, V of the block read) and sliding layers ONE.
    public static func attentionInputLayer(forQueryIndex index: Int) -> Int { index + 1 }

    /// `attn_res.mlp_queries.N` belongs to text layer `N`: every layer reads its
    /// MLP input, so there are 24, each one query.
    public static func mlpInputLayer(forQueryIndex index: Int) -> Int { index }

    /// Queries one attention-input read carries, by layer kind.
    public static func attentionInputQueryCount(isFullAttention: Bool) -> Int {
        isFullAttention ? 3 : 1
    }

    /// The four logical cross-pass messages of core layer `i`, in the
    /// reference's own order `(query, key, value, mlp)`.
    ///
    /// The checkpoint stores them in TWO 24-row tensors: rows `2i` and `2i + 1`
    /// of `middle_cycle_cross_pass_queries` are the Q and MLP queries, and the
    /// corresponding rows of `middle_cycle_cross_pass_kv_queries` are K and V.
    public struct CrossPassQueryRows: Sendable, Equatable {
        public let query: Int
        public let key: Int
        public let value: Int
        public let mlp: Int

        public init(coreLayer: Int) {
            let row = 2 * coreLayer
            self.query = row
            self.key = row
            self.value = row + 1
            self.mlp = row + 1
        }

        /// The row each logical message reads, in `(query, key, value, mlp)` order.
        public var rows: [Int] { [query, key, value, mlp] }

        /// Which tensor each logical message reads, in the same order: true for
        /// `middle_cycle_cross_pass_queries`, false for the `_kv_` one. Q and MLP
        /// come from the first, K and V from the second.
        public var fromMainTensor: [Bool] { [true, false, false, true] }
    }
}

// MARK: - Completeness

/// Why a checkpoint cannot be run, phrased for the load log.
nonisolated public enum Inkling2WeightError: Error, Equatable, CustomStringConvertible {
    case unconsumedTensors([String])
    case missingRequired([String])
    case unsupportedDtypes([String])
    case shapeMismatch([String])
    case quantCompanionMismatch([String])
    case duplicateRoles([String])

    public var description: String {
        switch self {
        case .unconsumedTensors(let names):
            let shown = names.prefix(6).joined(separator: ", ")
            let more = names.count > 6 ? " (+\(names.count - 6) more)" : ""
            return "Inkling 2 checkpoint carries \(names.count) tensor(s) this engine never reads: \(shown)\(more)"
        case .missingRequired(let names):
            let shown = names.prefix(8).joined(separator: ", ")
            let more = names.count > 8 ? " (+\(names.count - 8) more)" : ""
            return "Inkling 2 checkpoint is missing \(names.count) required tensor(s): \(shown)\(more)"
        case .unsupportedDtypes(let names):
            return "Inkling 2 checkpoint uses dtypes this engine has no kernel for: \(names.prefix(6).joined(separator: ", "))"
        case .shapeMismatch(let details):
            return "Inkling 2 checkpoint shapes disagree with its config: \(details.prefix(4).joined(separator: "; "))"
        case .quantCompanionMismatch(let details):
            return "Inkling 2 expert quantization metadata is inconsistent: \(details.prefix(4).joined(separator: "; "))"
        case .duplicateRoles(let details):
            return "Inkling 2 checkpoint has two tensors for one role: \(details.prefix(4).joined(separator: "; "))"
        }
    }
}

extension Inkling2WeightCatalog {

    /// Every requirement the config imposes on the checkpoint, checked against
    /// the catalog. Returns human-readable problems; empty means it can be run.
    public func validate(config: Inkling2Config) -> [String] {
        var problems: [String] = []
        problems.append(contentsOf: duplicateRoles.map { "two tensors claim one role: \($0)" })
        problems.append(contentsOf: outOfRangeLayers)
        problems.append(contentsOf: unconsumed.map { "unconsumed tensor: \($0)" })
        // A dimension of zero or less is a MALFORMED shape, and it used to be
        // folded into 1 by `elementCount`, so a corrupt header named a tensor
        // with elements the shard does not have and the bounds check passed. A
        // shape is a downloaded number, so it is refused by name here the way
        // an unrepresentable byte count is.
        for slot in slots {
            if let bad = slot.ref.shape.first(where: { $0 <= 0 }) {
                problems.append(
                    "non-positive dimension: \(slot.ref.name) is \(slot.ref.shape), not a shape "
                        + "(\(bad))"
                )
            }
        }
        // Byte counts are shard-header claims and saturate at Int.max, and the
        // memory plan accumulates them: a total that does not fit is refused
        // here by name rather than priced as a saturated slot.
        var pricedBytes = 0
        for slot in slots {
            let (next, overflow) = pricedBytes.addingReportingOverflow(Self.byteCount(slot.ref))
            guard !overflow else {
                problems.append("the checkpoint's tensor byte counts do not fit a number")
                break
            }
            pricedBytes = next
        }

        // Model level.
        for role in [Inkling2TensorRole.tokenEmbedding, .embeddingNorm, .finalNorm, .lmHead] {
            if tensor(role) == nil {
                problems.append("missing \(role.rawValue) (\(checkpointLabel(role)))")
            }
        }
        // The embedding and the head, the two model-level norms and the packed
        // query banks: the dense tensors whose WIDTHS nothing else bounds. A
        // wrong width here is the quiet kind of failure -- `rmsNorm` truncates
        // and `linear` strides by the wrong number of columns -- so the model
        // runs at full speed and emits a different distribution, which is
        // exactly what the fail-closed promise above is about.
        problems.append(contentsOf: modelDenseProblems(config: config))

        // Attention-residual queries, one per layer (attention read from layer 1).
        for layer in 1..<config.numHiddenLayers where tensor(.attnResAttnQuery, layer: layer - 1) == nil {
            problems.append("missing attn_res.attn_queries.\(layer - 1) for layer \(layer)")
        }
        for layer in 0..<config.numHiddenLayers where tensor(.attnResMlpQuery, layer: layer) == nil {
            problems.append("missing attn_res.mlp_queries.\(layer)")
        }
        // The output query collapses the streams after the last sub-layer on
        // every turn, so it is required at any pass count; the cross-pass pair
        // is only read when a layer runs more than once.
        if tensor(.attnResOutputQuery) == nil {
            problems.append("missing \(checkpointLabel(.attnResOutputQuery))")
        }
        if config.numPasses > 1 {
            for role in [Inkling2TensorRole.crossPassQuery, .crossPassKVQuery]
            where tensor(role) == nil {
                problems.append("missing \(checkpointLabel(role))")
            }
        }
        // The bank is read at indices 0 ..< numHiddenLayers - 1 (layer L reads
        // L - 1), so a tensor at the last index is one no layer reads: an
        // extra tensor used to be catalogued, shape-checked and silently
        // ignored, which is the failure the catalog exists to prevent.
        if config.numHiddenLayers > 0,
           tensor(.attnResAttnQuery, layer: config.numHiddenLayers - 1) != nil {
            problems.append(
                "attn_res.attn_queries.\(config.numHiddenLayers - 1) is present but unread: "
                    + "the last attention input is layer \(config.numHiddenLayers - 1), "
                    + "which reads index \(config.numHiddenLayers - 2)"
            )
        }
        // The published queries are [layers_with_attention_input][hidden] with
        // three rows on full layers; the row count is the check that catches a
        // swapped mapping.
        for layer in 1..<config.numHiddenLayers {
            let ref = tensor(.attnResAttnQuery, layer: layer - 1)
            let expectedRows = Inkling2QueryUnpacking.attentionInputQueryCount(
                isFullAttention: !config.isLocalLayer(layer)
            )
            // A single query is stored as a 1-D vector, a three-query read as [3, hidden].
            // `shape.first` rather than `shape[0]`: a safetensors tensor may be
            // rank 0, and indexing it here crashed at turn launch where the
            // shape checks a few lines below would have refused it by name.
            if let ref, (ref.shape.count == 1 ? 1 : ref.shape.first ?? 0) != expectedRows {
                problems.append(
                    "attn_res.attn_queries.\(layer - 1) is \(ref.shape), expected \(expectedRows) row(s): layer \(layer) is \(config.isLocalLayer(layer) ? "sliding" : "full") attention"
                )
            }
        }
        // Two rows per core layer, checked because the span is a config value.
        let (crossPassRows, crossPassOverflow) = config.coreLayerCount
            .multipliedReportingOverflow(by: 2)
        for (role, label) in [
            (Inkling2TensorRole.crossPassQuery, "middle_cycle_cross_pass_queries"),
            (.crossPassKVQuery, "middle_cycle_cross_pass_kv_queries")
        ] {
            guard let ref = tensor(role) else { continue }
            // `Inkling2Forward.messageInput` slices these as 2-D
            // unconditionally, so any other rank is a crash inside the forward
            // rather than a shape that can be skipped.
            guard ref.shape.count == 2 else {
                problems.append("\(label) is \(ref.shape), expected 2-D [2 x core layers, hidden]")
                continue
            }
            guard !crossPassOverflow else {
                problems.append(
                    "\(label) cannot be checked: \(config.coreLayerCount) core layers do not fit 2 x a row count"
                )
                continue
            }
            if ref.shape[0] != crossPassRows {
                problems.append(
                    "\(label) is \(ref.shape), expected \(crossPassRows) rows (two per core layer)"
                )
            }
        }

        // Per-layer requirements.
        for layer in 0..<config.numHiddenLayers {
            let isLocal = config.isLocalLayer(layer)
            let isCore = layer >= config.loopCoreStart && layer < config.loopCoreEnd
            var required: [Inkling2TensorRole] = [
                .attnWqDu, .attnWkDv, .attnWvDv, .attnWrDu, .attnWoUd, .attnGate,
                .attnSinkProj, .attnRelLogitsProj, .attnQL2ClipScale, .attnRelL2ClipScale,
                .attnSconv, .mlpSconv, .mlpNorm, .routerWeight, .routerBias
            ]
            if isLocal {
                required.append(contentsOf: [.attnNorm, .attnKSconvWeight, .attnVSconvWeight])
            } else {
                required.append(contentsOf: [
                    .qInputNorm, .kInputNorm, .vInputNorm,
                    .attnKSconvStatic, .attnVSconvStatic, .attnKSconvProj, .attnVSconvProj
                ])
            }
            if isCore {
                required.append(contentsOf: [
                    .controllerAttnDown, .controllerAttnForget, .controllerAttnGain,
                    .controllerKDown, .controllerKForget, .controllerKGain,
                    .controllerVDown, .controllerVForget, .controllerVGain,
                    .controllerMlpDown, .controllerMlpForget, .controllerMlpGain
                ])
            }
            for role in required where tensor(role, layer: layer) == nil {
                problems.append("layers.\(layer): missing \(checkpointLabel(role))")
            }

            // The relative-distance bank is one row of `extent` bias values per
            // `d_rel` dimension, and the forward strides it at the LAYER KIND's
            // extent (`rel_extent` on a full layer, `sliding_window_size` on a
            // sliding one). So the bank's own width is the only thing that says
            // whether those two fields agree, and it has to be checked per
            // layer: with `window > rel_extent` a local layer would index past
            // the array (a crash inside a turn) and with `window < rel_extent`
            // it would read every bias row at the wrong stride (silently wrong
            // attention on every ring visit). They are equal on the published
            // checkpoint, which is the only reason both spellings work there.
            let extent = isLocal ? config.slidingWindowSize : config.relExtent
            if let ref = tensor(.attnRelLogitsProj, layer: layer) {
                // Checked: `d_rel` and the extent are only bounded positive by
                // the config, and this runs at load, before the identity gate.
                let (expected, expectedOverflow) = config.dRel
                    .multipliedReportingOverflow(by: extent)
                guard !expectedOverflow else {
                    problems.append(
                        "layers.\(layer): \(checkpointLabel(.attnRelLogitsProj)) cannot be priced: "
                            + "d_rel \(config.dRel) x extent \(extent) does not fit a number"
                    )
                    continue
                }
                // `elementCount` saturates on a corrupt header rather than trapping,
                // which is what makes this a reportable mismatch.
                let actual = ref.elementCount
                // The forward strides this bank as `[d_rel][extent]`, so the
                // element count alone is not enough: a transposed
                // `[extent][d_rel]` bank has the same product and would give
                // every relative bias the wrong stride. A 2-D shape must be the
                // logical one exactly; the 1-D spelling is accepted at its
                // exact length.
                let expectedShape = [config.dRel, extent]
                let shapeMatches = (ref.shape.count == 2 && ref.shape == expectedShape)
                    || (ref.shape.count == 1 && actual == expected)
                if !shapeMatches {
                    problems.append(
                        "layers.\(layer): \(checkpointLabel(.attnRelLogitsProj)) is \(ref.shape) "
                            + "(\(actual) values), expected [\(config.dRel), \(extent)] "
                            + "(or a flat [\(expected)]): "
                            + "this layer is \(isLocal ? "sliding" : "full") attention, so its extent is "
                            + "\(isLocal ? "sliding_window_size" : "rel_extent") "
                            + "(rel_extent \(config.relExtent), sliding_window_size \(config.slidingWindowSize))"
                    )
                }
            }

            // The split must be exact in BOTH directions: a sliding layer
            // carrying a full-only tensor is as wrong as the reverse, and
            // would mean the layer-kind rule disagrees with the checkpoint.
            for role in [Inkling2TensorRole.attnNorm, .attnKSconvWeight, .attnVSconvWeight] {
                if !isLocal, tensor(role, layer: layer) != nil {
                    problems.append("layers.\(layer): full-attention layer publishes \(checkpointLabel(role))")
                }
            }
            for role in [Inkling2TensorRole.qInputNorm, .kInputNorm, .vInputNorm,
                         .attnKSconvStatic, .attnVSconvStatic, .attnKSconvProj, .attnVSconvProj] {
                if isLocal, tensor(role, layer: layer) != nil {
                    problems.append("layers.\(layer): sliding layer publishes \(checkpointLabel(role))")
                }
            }
            if !isCore {
                for role in Inkling2TensorRole.allCases where role.isCrossPassController {
                    if tensor(role, layer: layer) != nil {
                        problems.append("layers.\(layer): non-core layer publishes \(checkpointLabel(role))")
                        break
                    }
                }
            }
            problems.append(contentsOf: expertProblems(config: config, layer: layer))
            // The dense half of the layer -- norms, the five attention
            // projections and their companions, the sinks, the convolutions and
            // the router. The banks above are the only tensors with a PACKED
            // width, so everything here is stored at its logical shape and is
            // compared against it exactly.
            problems.append(contentsOf: layerDenseProblems(config: config, layer: layer))
        }

        // Vision: the tower is either complete or refused. The markers are one
        // added token (`<|unused_200054|>`) whose embedding lives in the main
        // embedding table, so the tower's own files are the check. The required
        // roles come from `Inkling2WeightCatalog.visionModelTensors` /
        // `visionBlockTensors`, the same tables `visionTowerIsPresent` builds the
        // composer's gate from.
        if let vision = config.vision {
            for role in Self.visionModelTensors.map(\.role)
            where tensor(role, scope: .vision) == nil {
                problems.append("vision: missing \(role.rawValue)")
            }
            for block in 0..<vision.numHiddenLayers {
                for role in Self.visionBlockTensors.map(\.role)
                where tensor(role, scope: .vision, layer: block) == nil {
                    problems.append("vision block \(block): missing \(role.rawValue)")
                }
            }
            // A block the config does not declare is not merely unused: it is
            // catalogued, priced by the memory plan and never read, so a
            // checkpoint that publishes `layers.23.*` against 0...22 loads clean
            // and pays for a tower nobody runs. Refused by name, like a text
            // tensor naming a layer past `num_hidden_layers`.
            for slot in slots where slot.scope == .vision {
                guard let block = slot.layer, block < 0 || block >= vision.numHiddenLayers
                else { continue }
                problems.append(
                    "vision: \(slot.ref.name) names block \(block) of "
                        + "\(vision.numHiddenLayers)"
                )
            }
        } else if !slots.filter({ $0.scope == .vision }).isEmpty {
            problems.append(
                "vision: the snapshot ships tower tensors but config.json declares no vision_config"
            )
        }

        // DSpark sidecar: only what the config declares AND what this catalog
        // was given. The production turn builds its catalog from the main file
        // alone (the draft block is not wired into a turn), so requiring these
        // roles unconditionally would refuse every checkpoint that declares
        // `mtp_config` -- including the published one -- for a phase nothing
        // runs. A catalog that DOES carry a sidecar is checked in full.
        let hasSidecar = !slots.filter({ $0.scope == .sidecar }).isEmpty
        // A sidecar tensor's layer is a DRAFT BLOCK index, and a block the
        // config does not declare is catalogued, priced and never read -- the
        // same defect the vision half is refused for above. Checked before the
        // role list because a malformed index is not a missing role.
        if let mtp = config.mtp {
            for slot in slots where slot.scope == .sidecar {
                guard let layer = slot.layer, layer < 0 || layer >= mtp.numHiddenLayers else {
                    continue
                }
                problems.append(
                    "mtp: \(slot.ref.name) names block \(layer) of \(mtp.numHiddenLayers)"
                )
            }
        }
        if let mtp = config.mtp, hasSidecar {
            for layer in 0..<mtp.numHiddenLayers {
                for role in [Inkling2TensorRole.draftInputNorm, .draftPostAttentionNorm,
                             .draftDflareNorm, .draftQProj, .draftKProj, .draftVProj,
                             .draftOProj, .draftQNorm, .draftKNorm, .draftKProjContext,
                             .draftVProjContext, .draftKNormContext, .draftGateProj,
                             .draftUpProj, .draftDownProj]
                where tensor(role, scope: .sidecar, layer: layer) == nil {
                    problems.append("mtp block \(layer): missing \(role.rawValue)")
                }
            }
            for role in [Inkling2TensorRole.draftFuseWeight, .draftMaskEmbed, .draftFinalNorm,
                         .draftMarkovDflareNorm, .draftMarkovHiddenOutWeight,
                         .draftMarkovHiddenOutBias, .draftMarkovW1,
                         .draftMarkovRnnProjWeight, .draftMarkovRnnProjBias]
            where tensor(role, scope: .sidecar) == nil {
                problems.append("mtp: missing \(role.rawValue)")
            }
        } else if hasSidecar {
            problems.append("mtp: the sidecar is present but config.json declares no mtp_config")
        }

        // Dtypes.
        let unsupported = slots.filter { !$0.ref.isSupportedDtype }
            .map { "\($0.ref.name) (\($0.ref.dtype))" }
        problems.append(contentsOf: unsupported.map { "unsupported dtype: \($0)" })
        return problems
    }

    /// Model-level dense shapes: the embedding and the head, the two norms, and
    /// the four packed query families.
    ///
    /// Nothing here is quantized: the only packed tensors this checkpoint stores
    /// are the expert banks, which carry their own `Inkling2ExpertQuantLayout`
    /// and are validated in `expertProblems`. The dense projections are BF16 in
    /// the file (the FP8 store `Inkling2QuantizedProjections` reads is built by
    /// quantizing them AT LOAD), so a dense tensor's stored shape IS its logical
    /// shape.
    func modelDenseProblems(config: Inkling2Config) -> [String] {
        var problems: [String] = []
        let hidden = config.hiddenSize
        // The unembedding is padded to vocab_size; the embedding table is
        // indexed by input ids and is the same width. Both are [vocab][hidden],
        // and the head is read at `hidden` per row, so a wrong width strides
        // every logit by the wrong number rather than failing.
        for (role, label) in [(Inkling2TensorRole.tokenEmbedding, "embed.weight"),
                              (.lmHead, "unembed.weight")] {
            guard let ref = tensor(role) else { continue }
            guard ref.shape.count == 2 else {
                problems.append("\(label) is \(ref.shape), expected [\(config.vocabSize), \(hidden)]")
                continue
            }
            if ref.shape[0] != config.vocabSize {
                problems.append("\(label) has \(ref.shape[0]) rows for vocab_size \(config.vocabSize)")
            }
            if ref.shape[1] != hidden {
                problems.append("\(label) has \(ref.shape[1]) columns, expected hidden_size \(hidden)")
            }
        }
        // The two model-level norms, applied as `rmsNorm`'s gain over a `hidden`
        // row: a short gain truncates the normalization.
        for role in [Inkling2TensorRole.embeddingNorm, .finalNorm] {
            guard let ref = tensor(role) else { continue }
            if ref.shape != [hidden] {
                problems.append("\(checkpointLabel(role)) is \(ref.shape), expected [\(hidden)]")
            }
        }
        // The residual-read queries. Their ROW counts are checked above (and are
        // what catches a swapped layer mapping); the WIDTH is what a wrong
        // `hidden_size` leaves unchecked, and `blockRead`/`unpackRows` slice
        // them by it.
        for (role, label) in [(Inkling2TensorRole.attnResAttnQuery, "attn_res.attn_queries"),
                              (.attnResMlpQuery, "attn_res.mlp_queries")] {
            for layer in layers(of: role) {
                guard let ref = tensor(role, layer: layer) else { continue }
                problems.append(contentsOf: queryShapeProblems(
                    ref, "\(label).\(layer)", hidden, singleRow: role == .attnResMlpQuery
                ))
            }
        }
        for role in [Inkling2TensorRole.attnResOutputQuery, .crossPassQuery, .crossPassKVQuery] {
            guard let ref = tensor(role) else { continue }
            problems.append(contentsOf: queryShapeProblems(
                ref, checkpointLabel(role), hidden, singleRow: role == .attnResOutputQuery
            ))
        }
        return problems
    }

    /// One query tensor's shape: a 1-D `[hidden]` read, or a packed
    /// `[rows][hidden]` bank. `hiddenSize` is the last axis in both.
    ///
    /// `singleRow` is for the roles the forward reads as ONE query
    /// (`attn_res.mlp_queries.N`, `attn_res.output_query`): a 2-D bank there
    /// must be exactly `[1, hidden]`, because only the first row is ever
    /// indexed and a second one would be loaded and silently ignored.
    private func queryShapeProblems(
        _ ref: Inkling2TensorRef, _ label: String, _ hidden: Int, singleRow: Bool = false
    ) -> [String] {
        guard ref.shape.count == 1 || ref.shape.count == 2 else {
            return ["\(label) is \(ref.shape), expected a [\(hidden)] read or a [rows, \(hidden)] bank"]
        }
        if singleRow, ref.shape.count == 2, ref.shape[0] != 1 {
            return [
                "\(label) is \(ref.shape), expected one row: a [\(hidden)] read or a [1, \(hidden)] bank"
            ]
        }
        guard let width = ref.shape.last, width != hidden else { return [] }
        return ["\(label) is \(ref.shape), expected rows \(hidden) wide (hidden_size)"]
    }

    /// One layer's dense (non-expert) shapes.
    ///
    /// The attention geometry is the LAYER KIND's, not one global width: a
    /// sliding layer packs its K/V at `swa_num_key_value_heads x swa_head_dim`
    /// and its Q at `swa_num_attention_heads x swa_head_dim`, so a checkpoint
    /// whose two geometries differ is refused here if a layer carries the other
    /// kind's width. That is why `kvWidth(forLayer:)` and the `swa` fields are
    /// the authority rather than `num_key_value_heads x head_dim`.
    func layerDenseProblems(config: Inkling2Config, layer: Int) -> [String] {
        var problems: [String] = []
        let isLocal = config.isLocalLayer(layer)
        let hidden = config.hiddenSize
        let kernel = config.convKernelSize
        let heads = isLocal ? config.swaNumAttentionHeads : config.numAttentionHeads
        let headDim = isLocal ? config.swaHeadDim : config.headDim
        let kvHeads = isLocal ? config.swaNumKeyValueHeads : config.numKeyValueHeads
        // K/V's stored row width, at this layer kind's geometry.
        let kvWidth = config.kvWidth(forLayer: layer)
        // Every expected width is a PRODUCT of config fields, and a config field
        // is checkpoint-controlled (`num_attention_heads` is only range-checked
        // positive), so each is computed checked: an unchecked multiply here
        // would trap at load, where this method exists to refuse by name.
        let qWidth = Self.checkedProduct([heads, headDim])
        let relWidth = Self.checkedProduct([heads, config.dRel])
        let projectedWidth = Self.checkedProduct([kvHeads, kernel])
        let expected: [(Inkling2TensorRole, [Int]?)] = [
            // The norm a layer carries: one shared one on a sliding layer, three
            // per-projection ones on a full layer. Absent roles are already
            // refused by the presence and split checks above, so a lookup that
            // misses here appends nothing.
            (.attnNorm, [hidden]),
            (.qInputNorm, [hidden]),
            (.kInputNorm, [hidden]),
            (.vInputNorm, [hidden]),
            (.mlpNorm, [hidden]),
            // The five projections and the gate.
            (.attnWqDu, qWidth.map { [$0, hidden] }),
            (.attnWkDv, [kvWidth, hidden]),
            (.attnWvDv, [kvWidth, hidden]),
            (.attnWoUd, qWidth.map { [hidden, $0] }),
            (.attnGate, qWidth.map { [$0, hidden] }),
            // The relative-distance projection carries `d_rel` per head.
            (.attnWrDu, relWidth.map { [$0, hidden] }),
            // The attention sink: one logit per head, read against the
            // pre-attention `hidden` row. A short one indexes past itself.
            (.attnSinkProj, [heads, hidden]),
            // The two learned scales, one value per (head, dimension).
            (.attnQL2ClipScale, [heads, headDim]),
            (.attnRelL2ClipScale, [heads, config.dRel]),
            // The convolutions. A short convolution's taps are stored as a
            // `[channels, 1, kernel]` conv1d weight, so the unit axis is part of
            // the stored shape; a static tap bank is `[kernel, channels]` and a
            // dynamic projection `[kvHeads * kernel, hidden]`.
            (.attnKSconvWeight, [kvWidth, 1, kernel]),
            (.attnVSconvWeight, [kvWidth, 1, kernel]),
            (.attnKSconvStatic, [kernel, kvWidth]),
            (.attnVSconvStatic, [kernel, kvWidth]),
            (.attnKSconvProj, projectedWidth.map { [$0, hidden] }),
            (.attnVSconvProj, projectedWidth.map { [$0, hidden] }),
            (.attnSconv, [hidden, 1, kernel]),
            (.mlpSconv, [hidden, 1, kernel]),
            // The router: one row per routed expert over the `hidden` row.
            (.routerWeight, [config.numRoutedExperts, hidden]),
            (.routerBias, [config.numRoutedExperts]),
            // The cross-pass message controllers (core layers only). `down`
            // reads the CONCATENATED normalized pair, which is `2 * hidden`
            // wide (`Inkling2MetalForward` binds it at `columns: 2 * hidden`);
            // `forget` and `gain` project the `gateRank` bottleneck back.
            (.controllerAttnDown, Self.checkedProduct([2, hidden]).map { [config.gateRank, $0] }),
            (.controllerKDown, Self.checkedProduct([2, hidden]).map { [config.gateRank, $0] }),
            (.controllerVDown, Self.checkedProduct([2, hidden]).map { [config.gateRank, $0] }),
            (.controllerMlpDown, Self.checkedProduct([2, hidden]).map { [config.gateRank, $0] }),
            (.controllerAttnForget, [hidden, config.gateRank]),
            (.controllerKForget, [hidden, config.gateRank]),
            (.controllerVForget, [hidden, config.gateRank]),
            (.controllerMlpForget, [hidden, config.gateRank]),
            (.controllerAttnGain, [hidden, config.gateRank]),
            (.controllerKGain, [hidden, config.gateRank]),
            (.controllerVGain, [hidden, config.gateRank]),
            (.controllerMlpGain, [hidden, config.gateRank]),
        ]
        for (role, shape) in expected {
            guard let ref = tensor(role, layer: layer) else { continue }
            guard let shape else {
                problems.append(
                    "layers.\(layer): \(checkpointLabel(role)) cannot be checked: the config's "
                        + "widths for it multiply past what a number can represent"
                )
                continue
            }
            if ref.shape != shape {
                problems.append(
                    "layers.\(layer): \(checkpointLabel(role)) is \(ref.shape), expected \(shape)"
                )
            }
        }
        return problems
    }

    /// A product of config widths, or nil when it does not fit a number.
    ///
    /// The same rule as `Inkling2Config`'s context pricing: a field read out of
    /// a `config.json` is checkpoint-controlled, so a multiply over fields is
    /// checked rather than trusted.
    static func checkedProduct(_ factors: [Int]) -> Int? {
        var product = 1
        for factor in factors {
            let (next, overflow) = product.multipliedReportingOverflow(by: factor)
            guard !overflow else { return nil }
            product = next
        }
        return product
    }

    /// One layer's expert banks: shapes, scale companions and quant metadata,
    /// all inferred from the tensors rather than from a parameter-group label.
    func expertProblems(config: Inkling2Config, layer: Int) -> [String] {
        var problems: [String] = []
        guard let w13 = tensor(.expertW13, layer: layer),
              let w13Scale = tensor(.expertW13Scale, layer: layer),
              let w2 = tensor(.expertW2, layer: layer),
              let w2Scale = tensor(.expertW2Scale, layer: layer) else {
            return ["layers.\(layer): expert banks are incomplete"]
        }
        guard w13.shape.count == 3, w2.shape.count == 3,
              w13Scale.shape.count == 3, w2Scale.shape.count == 3 else {
            return ["layers.\(layer): expert banks are not 3D"]
        }
        let experts = w13.shape[0]
        if experts != config.numRoutedExperts {
            problems.append("layers.\(layer): \(experts) routed experts, config says \(config.numRoutedExperts)")
        }
        // Every bank of a layer carries the SAME expert count and the SAME row
        // count: `w2` projects one expert's own intermediate rows, and a block
        // scale is one entry per (row, block), so a scale bank with fewer rows
        // than its weight bank indexes past itself. Both are read with one
        // expert index (`Inkling2SnapshotWeights.expertMatrix`), so a mismatch
        // is a fill that reads one expert's scales as another's rather than an
        // error -- which is why it is refused at LOAD.
        if w2.shape[0] != experts {
            problems.append("layers.\(layer): w2 has \(w2.shape[0]) routed experts, w13 has \(experts)")
        }
        if w13Scale.shape[0] != experts {
            problems.append(
                "layers.\(layer): w13 scale has \(w13Scale.shape[0]) experts, its weight bank has \(experts)"
            )
        }
        if w2Scale.shape[0] != experts {
            problems.append(
                "layers.\(layer): w2 scale has \(w2Scale.shape[0]) experts, its weight bank has \(experts)"
            )
        }
        if w13Scale.shape[1] != w13.shape[1] {
            problems.append(
                "layers.\(layer): w13 scale has \(w13Scale.shape[1]) rows, its weight bank has \(w13.shape[1])"
            )
        }
        if w2Scale.shape[1] != w2.shape[1] {
            problems.append(
                "layers.\(layer): w2 scale has \(w2Scale.shape[1]) rows, its weight bank has \(w2.shape[1])"
            )
        }
        let inter = config.moeIntermediateSize
        let hidden = config.hiddenSize
        // w13's logical output is gate and up interleaved: 2 * intermediate.
        let (interleaved, interleavedOverflow) = inter.multipliedReportingOverflow(by: 2)
        if interleavedOverflow {
            problems.append(
                "layers.\(layer): 2 x intermediate \(inter) does not fit a number"
            )
        } else if w13.shape[1] != interleaved {
            problems.append(
                "layers.\(layer): w13 output \(w13.shape[1]) != 2 x intermediate \(interleaved)"
            )
        }
        if w2.shape[1] != hidden || w2.shape[2] < 1 {
            problems.append("layers.\(layer): w2 is \(w2.shape), expected [\(experts), \(hidden), ...]")
        }
        // The scale banks' ROW counts, checked against the config's expected
        // output rows rather than only against their weight banks. An equality
        // check between the two passes when both banks are wrong the same way,
        // and the weight banks' expected rows are pinned just above -- so this is
        // the independent statement of the same invariant, and it is the one that
        // survives a checkpoint whose weight and scale banks drifted together.
        if !interleavedOverflow, w13Scale.shape[1] != interleaved {
            problems.append(
                "layers.\(layer): w13 scale has \(w13Scale.shape[1]) rows, expected "
                    + "2 x intermediate \(interleaved)"
            )
        }
        if w2Scale.shape[1] != hidden {
            problems.append(
                "layers.\(layer): w2 scale has \(w2Scale.shape[1]) rows, expected "
                    + "hidden_size \(hidden)"
            )
        }
        let layout = Inkling2ExpertQuantLayout.infer(
            w13: w13, w13Scale: w13Scale, w2: w2, w2Scale: w2Scale, config: config
        )
        switch layout {
        case .failure(let reason):
            problems.append("layers.\(layer): \(reason)")
        case .success(let quant):
            if w13.shape[2] != quant.packedInputWidth(hidden) {
                problems.append(
                    "layers.\(layer): w13 input stride \(w13.shape[2]) != \(quant.packedInputWidth(hidden)) for \(quant.rawValue)"
                )
            }
            if w2.shape[2] != quant.packedInputWidth(inter) {
                problems.append(
                    "layers.\(layer): w2 input stride \(w2.shape[2]) != \(quant.packedInputWidth(inter)) for \(quant.rawValue)"
                )
            }
            if w13Scale.shape[2] != quant.scaleInputWidth(hidden) {
                problems.append(
                    "layers.\(layer): w13 scale stride \(w13Scale.shape[2]) != \(quant.scaleInputWidth(hidden)) for \(quant.rawValue)"
                )
            }
            if w2Scale.shape[2] != quant.scaleInputWidth(inter) {
                problems.append(
                    "layers.\(layer): w2 scale stride \(w2Scale.shape[2]) != \(quant.scaleInputWidth(inter)) for \(quant.rawValue)"
                )
            }
            let companions = [
                Inkling2TensorRole.expertW13Amax, .expertW13OuterScaleDenominator,
                .expertW2Amax, .expertW2OuterScaleDenominator
            ]
            for role in companions {
                let present = tensor(role, layer: layer) != nil
                if quant.requiresAmaxDenominator && !present {
                    problems.append("layers.\(layer): \(quant.rawValue) expert is missing \(checkpointLabel(role))")
                }
                if !quant.requiresAmaxDenominator && present {
                    problems.append("layers.\(layer): \(quant.rawValue) expert publishes \(checkpointLabel(role))")
                }
            }
            if let amax = tensor(.expertW13Amax, layer: layer), amax.shape != [experts] {
                problems.append("layers.\(layer): w13 amax is \(amax.shape), expected [\(experts)]")
            }
            // ONE value, whatever it is spelled: the check used to be
            // `shape != [1]` AND `elementCount != 1`, so the shape test could
            // never decide and a `[1, 1]` denominator passed a message that says
            // "expected [1]". The count is the property this reads, so it is the
            // property asserted.
            if let denominator = tensor(.expertW13OuterScaleDenominator, layer: layer),
               denominator.elementCount != 1 {
                problems.append(
                    "layers.\(layer): w13 outer scale denominator is \(denominator.shape), "
                        + "expected one value"
                )
            }
            // `w2` publishes its OWN amax and denominator: the two banks are
            // folded with different outer scales, and a missing or short w2
            // amax bank is one expert's down projection scaled by another's.
            if let amax = tensor(.expertW2Amax, layer: layer), amax.shape != [experts] {
                problems.append("layers.\(layer): w2 amax is \(amax.shape), expected [\(experts)]")
            }
            // ONE value, whatever it is spelled: the check used to be
            // `shape != [1]` AND `elementCount != 1`, so the shape test could
            // never decide and a `[1, 1]` denominator passed a message that says
            // "expected [1]". The count is the property this reads, so it is the
            // property asserted.
            if let denominator = tensor(.expertW2OuterScaleDenominator, layer: layer),
               denominator.elementCount != 1 {
                problems.append(
                    "layers.\(layer): w2 outer scale denominator is \(denominator.shape), "
                        + "expected one value"
                )
            }
        }
        return problems
    }

    func checkpointLabel(_ role: Inkling2TensorRole) -> String {
        switch role {
        case .tokenEmbedding: return "model.llm.embed.weight"
        case .embeddingNorm: return "model.llm.embed_norm.weight"
        case .finalNorm: return "model.llm.norm.weight"
        case .lmHead: return "model.llm.unembed.weight"
        case .attnResAttnQuery: return "model.llm.attn_res.attn_queries.N"
        case .attnResMlpQuery: return "model.llm.attn_res.mlp_queries.N"
        case .attnResOutputQuery: return "model.llm.attn_res.output_query"
        case .crossPassQuery: return "model.llm.middle_cycle_cross_pass_queries"
        case .crossPassKVQuery: return "model.llm.middle_cycle_cross_pass_kv_queries"
        case .attnNorm: return "attn_norm.weight"
        case .qInputNorm: return "q_input_norm.weight"
        case .kInputNorm: return "k_input_norm.weight"
        case .vInputNorm: return "v_input_norm.weight"
        case .attnWqDu: return "attn.wq_du.weight"
        case .attnWkDv: return "attn.wk_dv.weight"
        case .attnWvDv: return "attn.wv_dv.weight"
        case .attnWrDu: return "attn.wr_du.weight"
        case .attnWoUd: return "attn.wo_ud.weight"
        case .attnGate: return "attn.gate_attn.weight"
        case .attnSinkProj: return "attn.attn_sink_proj.weight"
        case .attnRelLogitsProj: return "attn.rel_logits_proj.proj"
        case .attnQL2ClipScale: return "attn.q_l2_clip.scale"
        case .attnRelL2ClipScale: return "attn.rel_l2_clip.scale"
        case .attnKSconvWeight: return "attn.k_sconv.weight"
        case .attnKSconvStatic: return "attn.k_sconv.static_w"
        case .attnKSconvProj: return "attn.k_sconv.weight_proj"
        case .attnVSconvWeight: return "attn.v_sconv.weight"
        case .attnVSconvStatic: return "attn.v_sconv.static_w"
        case .attnVSconvProj: return "attn.v_sconv.weight_proj"
        case .attnSconv: return "attn_sconv.weight"
        case .mlpSconv: return "mlp_sconv.weight"
        case .mlpNorm: return "mlp_norm.weight"
        case .routerWeight: return "mlp.gate.weight"
        case .routerBias: return "mlp.gate.bias"
        case .expertW13: return "mlp.experts.w13_weight"
        case .expertW13Scale: return "mlp.experts.w13_weight_scale"
        case .expertW13Amax: return "mlp.experts.w13_weight_amax"
        case .expertW13OuterScaleDenominator: return "mlp.experts.w13_weight_outer_scale_denominator"
        case .expertW2: return "mlp.experts.w2_weight"
        case .expertW2Scale: return "mlp.experts.w2_weight_scale"
        case .expertW2Amax: return "mlp.experts.w2_weight_amax"
        case .expertW2OuterScaleDenominator: return "mlp.experts.w2_weight_outer_scale_denominator"
        case .controllerAttnDown: return "controllers.attn.down_weight"
        case .controllerAttnForget: return "controllers.attn.forget_weight"
        case .controllerAttnGain: return "controllers.attn.gain_weight"
        case .controllerKDown: return "controllers.k.down_weight"
        case .controllerKForget: return "controllers.k.forget_weight"
        case .controllerKGain: return "controllers.k.gain_weight"
        case .controllerVDown: return "controllers.v.down_weight"
        case .controllerVForget: return "controllers.v.forget_weight"
        case .controllerVGain: return "controllers.v.gain_weight"
        case .controllerMlpDown: return "controllers.mlp.down_weight"
        case .controllerMlpForget: return "controllers.mlp.forget_weight"
        case .controllerMlpGain: return "controllers.mlp.gain_weight"
        default: return role.rawValue
        }
    }
}

// MARK: - Expert quantization layout

/// Which packed arithmetic one layer's expert banks are stored in, INFERRED
/// from the tensors. `hf_quant_config.json` groups them by name, but the plan's
/// rule is that shapes and quant metadata are authoritative: the MXFP8 group's
/// declared `weight_block_shape` is [32, 32] while its stored scales are one per
/// output row per 32 inputs, so the declaration alone would mis-size the read.
nonisolated public enum Inkling2ExpertQuantLayout: String, Sendable, Equatable {
    /// E2M1 values, two per byte, with E4M3 scales every 16 inputs, a per-expert
    /// FP32 amax and one outer-scale denominator.
    case nvfp4
    /// E4M3 values with E8M0 scales every 32 inputs.
    case mxfp8

    public var blockSize: Int {
        switch self {
        case .nvfp4: return 16
        case .mxfp8: return 32
        }
    }

    public var valuesPerByte: Int {
        switch self {
        case .nvfp4: return 2
        case .mxfp8: return 1
        }
    }

    public var scaleFormat: Inkling2ElementFormat {
        switch self {
        case .nvfp4: return .e4m3
        case .mxfp8: return .e8m0
        }
    }

    public var valueFormat: Inkling2ElementFormat {
        switch self {
        case .nvfp4: return .e2m1
        case .mxfp8: return .e4m3
        }
    }

    public var requiresAmaxDenominator: Bool { self == .nvfp4 }

    /// Bytes one logical input row occupies, for `inputWidth` logical values.
    ///
    /// Rounded up with `addingReportingOverflow`, like every other product on
    /// this path: `inputWidth` comes out of `config.json`, so a hostile value
    /// must saturate into the shape check that refuses it rather than trap in
    /// the refusal path.
    public func packedInputWidth(_ inputWidth: Int) -> Int {
        let (sum, overflow) = inputWidth.addingReportingOverflow(valuesPerByte - 1)
        return overflow ? Int.max : sum / valuesPerByte
    }

    /// Scale entries one logical input row carries.
    public func scaleInputWidth(_ inputWidth: Int) -> Int {
        let (sum, overflow) = inputWidth.addingReportingOverflow(blockSize - 1)
        return overflow ? Int.max : sum / blockSize
    }

    /// Infers the layout from storage dtypes and shapes. The two layouts are
    /// told apart by what only one of them has: a U8 VALUE bank with an E4M3
    /// scale is NVFP4; an E4M3 value bank with a U8 scale is MXFP8.
    public static func infer(
        w13: Inkling2TensorRef,
        w13Scale: Inkling2TensorRef,
        w2: Inkling2TensorRef,
        w2Scale: Inkling2TensorRef,
        config: Inkling2Config
    ) -> Result<Inkling2ExpertQuantLayout, Inkling2WeightError> {
        func isU8(_ ref: Inkling2TensorRef) -> Bool { ref.dtype.uppercased() == "U8" }
        func isE4M3(_ ref: Inkling2TensorRef) -> Bool { ref.dtype.uppercased().contains("F8_E4M3") }

        let layout: Inkling2ExpertQuantLayout
        if isU8(w13), isU8(w2), isE4M3(w13Scale), isE4M3(w2Scale) {
            layout = .nvfp4
        } else if isE4M3(w13), isE4M3(w2), isU8(w13Scale), isU8(w2Scale) {
            layout = .mxfp8
        } else {
            return .failure(.quantCompanionMismatch([
                "expert banks are \(w13.dtype)/\(w13Scale.dtype) and \(w2.dtype)/\(w2Scale.dtype), "
                    + "which is neither NVFP4 (U8 values, E4M3 scales) nor MXFP8 (E4M3 values, U8 scales)"
            ]))
        }
        return .success(layout)
    }
}

// MARK: - Packed expert arithmetic (host reference)

/// One expert's stored bank: the packed weight, its block scales and (NVFP4
/// only) the per-expert amax and outer-scale denominator.
nonisolated public struct Inkling2PackedExpertMatrix: Sendable, Equatable {
    public let layout: Inkling2ExpertQuantLayout
    /// Raw stored bytes, row-major `[rows][packedColumns]`.
    public let weight: [UInt8]
    public let weightRowStride: Int
    /// Raw scale bytes, row-major `[rows][scaleColumns]`.
    public let scales: [UInt8]
    public let scaleRowStride: Int
    public let rows: Int
    public let logicalColumns: Int
    /// NVFP4 only: the expert's amax, folded in as `blockScale * (amax / denominator)`.
    public let expertAmax: Float
    public let outerScaleDenominator: Float

    public init(
        layout: Inkling2ExpertQuantLayout,
        weight: [UInt8],
        weightRowStride: Int,
        scales: [UInt8],
        scaleRowStride: Int,
        rows: Int,
        logicalColumns: Int,
        expertAmax: Float = 1,
        outerScaleDenominator: Float = 1
    ) {
        self.layout = layout
        self.weight = weight
        self.weightRowStride = weightRowStride
        self.scales = scales
        self.scaleRowStride = scaleRowStride
        self.rows = rows
        self.logicalColumns = logicalColumns
        self.expertAmax = expertAmax
        self.outerScaleDenominator = outerScaleDenominator
    }

    /// The dequantized value at (row, column), in FP32, before any BF16
    /// rounding: `code * blockScale * outerScale`.
    public func value(row: Int, column: Int) -> Float {
        guard row >= 0, row < rows, column >= 0, column < logicalColumns else { return 0 }
        let block = column / layout.blockSize
        guard block < scaleRowStride else { return 0 }
        let scale = Inkling2Element.decodeScale(scales[row * scaleRowStride + block], as: layout.scaleFormat)
        let outerScale = layout.requiresAmaxDenominator && outerScaleDenominator > 0
            ? expertAmax / outerScaleDenominator
            : 1
        switch layout {
        case .nvfp4:
            let byte = weight[row * weightRowStride + column / 2]
            let nibble = column % 2 == 0 ? byte & 0xF : byte >> 4
            return Inkling2Element.decodeE2M1(nibble) * scale * outerScale
        case .mxfp8:
            return Inkling2Element.decodeE4M3(weight[row * weightRowStride + column]) * scale
        }
    }

    /// One logical row, dequantized into FP32.
    ///
    /// The value is held at FP32 because that is what the released reference
    /// holds: Transformers maps the checkpoint's packed `w13_weight` /
    /// `w13_weight_scale` pair onto a dense `gate_up_proj` and dequantizes it in
    /// the LOAD dtype, which is FP32, so only a few hundred of a sampled 4,096
    /// values land on the BF16 grid (`Tools/inkling2_reference_profile.py` is
    /// the measurement). This port used to round every dequantized weight to
    /// BF16 so its device kernel and its host graph could not disagree; slice 37
    /// priced that round at a quarter of the mixture leg, slice 65 attributed it
    /// to 73-84% of the gap to a DeepSeek-layout twin of the same expert, and
    /// slice 66 removed it from BOTH sides at once -- which is the only way the
    /// two can stay equal AND move toward the reference.
    public func fp32Row(_ row: Int) -> [Float] {
        (0..<logicalColumns).map { value(row: row, column: $0) }
    }

    /// `y = W @ x` for one output row, in the reference's own arithmetic: the
    /// dequantized weight stays FP32 through the multiply.
    ///
    /// The block scale is decoded once per `blockSize` columns rather than per
    /// column: 32 consecutive values share one scale byte, and decoding it per
    /// column was the inner loop of every expert projection.
    ///
    /// `projectRoundedToBF16` is the rule this used to be; it is kept as the
    /// control the slice-66 answer gate walks beside this one.
    public func project(row: Int, input: [Float]) -> Float {
        project(row: row, input: input, roundsToBF16: false)
    }

    /// The pre-slice-66 rule: every dequantized weight rounded to the BF16 grid
    /// before the multiply. Not dispatched by the graph; it is the other arm of
    /// the answer gate, and the rule `Inkling2Element.roundToBF16`'s own test
    /// pins the rounding grid of.
    public func projectRoundedToBF16(row: Int, input: [Float]) -> Float {
        project(row: row, input: input, roundsToBF16: true)
    }

    private func project(row: Int, input: [Float], roundsToBF16: Bool) -> Float {
        guard row >= 0, row < rows else { return 0 }
        let count = min(input.count, logicalColumns)
        var total: Float = 0
        let outerScale = layout.requiresAmaxDenominator && outerScaleDenominator > 0
            ? expertAmax / outerScaleDenominator
            : 1
        let weightBase = row * weightRowStride
        let scaleBase = row * scaleRowStride
        var column = 0
        while column < count {
            let block = column / layout.blockSize
            let scale = block < scaleRowStride
                ? Inkling2Element.decodeScale(scales[scaleBase + block], as: layout.scaleFormat) * outerScale
                : 0
            let end = min(count, (block + 1) * layout.blockSize)
            switch layout {
            case .nvfp4:
                while column < end {
                    let byte = weight[weightBase + column / 2]
                    let nibble = column % 2 == 0 ? byte & 0xF : byte >> 4
                    total += Self.held(Inkling2Element.decodeE2M1(nibble) * scale, roundsToBF16)
                        * input[column]
                    column += 1
                }
            case .mxfp8:
                while column < end {
                    let value = Inkling2Element.decodeE4M3(weight[weightBase + column])
                    total += Self.held(value * scale, roundsToBF16) * input[column]
                    column += 1
                }
            }
        }
        return total
    }

    private static func held(_ value: Float, _ roundsToBF16: Bool) -> Float {
        roundsToBF16 ? Inkling2Element.roundToBF16(value) : value
    }

    /// The fused `w13` bank interleaves gate and up along its output dimension:
    /// even raw rows are gate, odd raw rows are up. The two logical matrices are
    /// therefore read by parity, never as two contiguous halves.
    public func gateUpRow(_ index: Int) -> (gate: Int, up: Int) {
        (gate: 2 * index, up: 2 * index + 1)
    }
}
