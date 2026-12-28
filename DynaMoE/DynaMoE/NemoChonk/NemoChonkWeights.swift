//
//  NemoChonkWeights.swift
//  DynaMoE
//
//  The Mistral 5 Nano tensor catalog: which names a checkpoint must contain,
//  what each one is for, and the shape it must have.
//
//  Unlike the other families the checkpoint's names are already fully
//  qualified (`layers.5.attention.wq.weight`), and the `layers.N` index is a
//  SUBLAYER index from `hybrid_layer_pattern`, not a block index. So the
//  catalog is name-based: `NemoChonkWeightCatalog.tensor(_:)` answers a ref for
//  a name, and the block schedule decides which names a block asks for.
//
//  Fail-closed: `validate` reports every tensor the checkpoint has that the
//  catalog does not know, and every tensor the catalog requires that the
//  checkpoint does not have. A renamed projection or a missing shard is a load
//  error naming the tensor, never a graph that runs with a zero matrix.
//

import Foundation

// MARK: - Errors

nonisolated public enum NemoChonkWeightError: Error, Equatable, CustomStringConvertible {
    case missingTensor(String)
    case shapeMismatch(String)
    case unknownTensor(String)
    case missingShard(String)

    public var description: String {
        switch self {
        case .missingTensor(let name):
            return "NemoChonk checkpoint is missing tensor '\(name)'"
        case .shapeMismatch(let detail):
            return "NemoChonk tensor shape mismatch: \(detail)"
        case .unknownTensor(let name):
            return "NemoChonk checkpoint has a tensor this engine does not know: '\(name)'"
        case .missingShard(let name):
            return "NemoChonk tensor '\(name)' names a shard that is not mapped"
        }
    }
}

// MARK: - Tensor reference

/// One tensor's location in the mapped shards.
nonisolated public struct NemoChonkTensorRef: Sendable, Equatable {
    public let name: String
    public let shardIndex: UInt32
    public let byteOffset: UInt64
    public let byteLength: UInt64
    public let dtype: String
    public let shape: [Int]

    public init(
        name: String, shardIndex: UInt32, byteOffset: UInt64, byteLength: UInt64,
        dtype: String, shape: [Int]
    ) {
        self.name = name
        self.shardIndex = shardIndex
        self.byteOffset = byteOffset
        self.byteLength = byteLength
        self.dtype = dtype
        self.shape = shape
    }

    /// Builds a ref from the Rust `TensorMetadata` the engine already returns.
    ///
    /// A header whose `data_offsets` are inverted (`end < start`) used to set
    /// `byteLength = 0` and load clean: the plan summed 0 for the tensor and a
    /// kernel read whatever was at `byteOffset`. It is refused here instead, so
    /// the tensor is reported missing rather than priced at nothing.
    public init?(metadata: TensorMetadata) {
        guard let shape = NemoChonkTensorRef.parseShape(metadata.shapeDisplay) else { return nil }
        guard metadata.offsetEnd >= metadata.offsetStart else { return nil }
        self.name = metadata.name
        self.shardIndex = metadata.shardIndex
        self.byteOffset = metadata.offsetStart
        self.byteLength = metadata.offsetEnd - metadata.offsetStart
        self.dtype = metadata.dtype
        self.shape = shape
    }

    /// `shape_display` is Rust's `format!("{:?}", shape)`, e.g. `[3072, 3072]`.
    static func parseShape(_ display: String) -> [Int]? {
        let trimmed = display.trimmingCharacters(in: CharacterSet(charactersIn: "[] "))
        guard !trimmed.isEmpty else { return [] }
        var result: [Int] = []
        for part in trimmed.split(separator: ",") {
            let text = part.trimmingCharacters(in: .whitespaces)
            guard let value = Int(text) else { return nil }
            result.append(value)
        }
        return result
    }

    /// Whether this tensor's dtype is one the engine reads.
    ///
    /// U8 is packed MXFP4 / e8m0 scales, BF16 is every dense weight, F32 the
    /// router biases and MXFP8 scale banks, F16 is read by the host decoder.
    /// Anything else is refused by `validate` rather than guessed at: the host
    /// decoder used to read an unknown dtype as U8 and `elementWidth` defaulted
    /// to 2, so a renamed or new format would have run with wrong bytes.
    public var isSupportedDType: Bool {
        let upper = dtype.uppercased()
        return upper == "U8" || upper == "BF16" || upper == "F16" || upper == "F32"
    }

    /// Bytes per element for the stored dtype. Unknown dtypes are 0 so no
    /// arithmetic can silently treat them as two bytes.
    public var elementWidth: Int {
        switch dtype.uppercased() {
        case "U8": return 1
        case "BF16", "F16": return 2
        case "F32": return 4
        default: return 0
        }
    }

    /// Number of elements the shape describes, or nil when the shape has a
    /// negative dimension or its product does not fit an `Int`.
    ///
    /// Checked rather than a plain multiply: the shape comes from a downloaded
    /// shard header, and `Int` overflow traps the process. Validation uses
    /// this to refuse an overflowed shape; `elementCount` below is the
    /// convenience form that reads an overflow as 0.
    public var elementCountChecked: Int? {
        var total = 1
        for factor in shape {
            guard factor >= 0 else { return nil }
            let (next, overflow) = total.multipliedReportingOverflow(by: factor)
            guard !overflow else { return nil }
            total = next
        }
        return total
    }

    /// Number of elements the shape describes, or 0 when the product overflows
    /// or the shape is not a positive one.
    public var elementCount: Int {
        elementCountChecked ?? 0
    }
}

// MARK: - Catalog

nonisolated public struct NemoChonkWeightCatalog: Sendable {
    /// Every tensor the checkpoint has, by name.
    public let tensors: [String: NemoChonkTensorRef]

    public init(mainFile: [NemoChonkTensorRef]) {
        var map: [String: NemoChonkTensorRef] = [:]
        map.reserveCapacity(mainFile.count)
        for ref in mainFile { map[ref.name] = ref }
        self.tensors = map
    }

    public init(metadata: [TensorMetadata]) {
        self.init(mainFile: metadata.compactMap { NemoChonkTensorRef(metadata: $0) })
    }

    public func tensor(_ name: String) -> NemoChonkTensorRef? {
        tensors[name]
    }

    public func has(_ name: String) -> Bool {
        tensors[name] != nil
    }
}

nonisolated extension NemoChonkWeightCatalog {

    /// Every tensor a checkpoint for `config` must contain, with the shape it
    /// must have.
    ///
    /// The list is built from the block schedule: a GDP block asks for its
    /// mixer tensors, a sparse block for its attention + indexer tensors, a
    /// dense block for its MLP, a MoE block for its router + latent
    /// projections + shared experts + every routed expert's packed bank.
    public static func requiredTensors(
        config: NemoChonkConfig
    ) -> [(name: String, shape: [Int])] {
        var required: [(String, [Int])] = []
        let dim = config.dim
        let gdp = config.gdp
        let dsa = config.dsa
        let moe = config.moe
        let qDim = gdp.nQKHeads * gdp.qkHeadDim
        let kDim = gdp.nQKHeads * gdp.numHouseholder * gdp.qkHeadDim
        let vDim = gdp.nVHeads * gdp.numHouseholder * gdp.vHeadDim
        let outDim = gdp.nVHeads * gdp.vHeadDim
        let qHeads = config.nHeads
        let kvHeads = config.nKVHeads

        required.append(("tok_embeddings.weight", [config.vocabSize, dim]))
        required.append(("norm.weight", [dim]))
        required.append(("output.weight", [config.vocabSize, dim]))
        required.append(("wide_residual_readout.read_logit", [config.wideResidual.numResiduals]))

        for block in config.blocks {
            let s = block.mixerSublayer
            required.append(("layers.\(s).attention_norm.weight", [dim]))
            required.append(("layers.\(s).attention_connection.reader.read_logit", [config.wideResidual.numResiduals]))
            required.append(("layers.\(s).attention_connection.writer.write_logit", [config.wideResidual.numResiduals]))
            required.append(("layers.\(s).attention_connection.writer.discount.retention_logit", [config.wideResidual.numResiduals]))

            switch block.mixer {
            case .gdp:
                required.append(("layers.\(s).attention.wq.weight", [qDim, dim]))
                required.append(("layers.\(s).attention.wk.weight", [kDim, dim]))
                required.append(("layers.\(s).attention.wv.weight", [vDim, dim]))
                required.append(("layers.\(s).attention.wo.weight", [dim, outDim]))
                required.append(("layers.\(s).attention.wo_gate.weight", [outDim, dim]))
                required.append(("layers.\(s).attention.w_beta.weight", [gdp.nVHeads * gdp.numHouseholder, dim]))
                required.append(("layers.\(s).attention.w_decay.weight", [gdp.nVHeads, dim]))
                required.append(("layers.\(s).attention.decay.A_log", [gdp.nVHeads]))
                required.append(("layers.\(s).attention.decay.dt_bias", [gdp.nVHeads]))
                required.append(("layers.\(s).attention.q_conv1d.weight", [qDim, gdp.convKernelSize]))
                required.append(("layers.\(s).attention.k_conv1d.weight", [kDim, gdp.convKernelSize]))
                required.append(("layers.\(s).attention.v_conv1d.weight", [vDim, gdp.convKernelSize]))
                required.append(("layers.\(s).attention.o_norm.weight", [outDim]))
            case .sparse:
                required.append(("layers.\(s).attention.wq.weight", [qHeads * config.headDim, dim]))
                required.append(("layers.\(s).attention.wk.weight", [kvHeads * config.headDim, dim]))
                required.append(("layers.\(s).attention.wv.weight", [kvHeads * config.headDim, dim]))
                required.append(("layers.\(s).attention.wo.weight", [dim, qHeads * config.headDim]))
                // MXFP8: these four projections (and the indexer's wq_b) carry
                // a UE8M0 block-32 weight scale, which is what makes them
                // quantized at load. The GDP mixers carry none and stay BF16.
                required.append(("layers.\(s).attention.wq.qscale_weight", [qHeads * config.headDim, dim / 32]))
                required.append(("layers.\(s).attention.wk.qscale_weight", [kvHeads * config.headDim, dim / 32]))
                required.append(("layers.\(s).attention.wv.qscale_weight", [kvHeads * config.headDim, dim / 32]))
                required.append(("layers.\(s).attention.wo.qscale_weight", [dim, (qHeads * config.headDim) / 32]))
                required.append(("layers.\(s).attention.indexer.wq_b.weight", [dsa.nHeads * dsa.headDim, dim]))
                required.append(("layers.\(s).attention.indexer.wq_b.qscale_weight", [dsa.nHeads * dsa.headDim, dim / 32]))
                required.append(("layers.\(s).attention.indexer.wk.weight", [dsa.headDim, dim]))
                required.append(("layers.\(s).attention.indexer.weights_proj.weight", [dsa.nHeads, dim]))
                required.append(("layers.\(s).attention.indexer.k_norm.weight", [dsa.headDim]))
                required.append(("layers.\(s).attention.indexer.k_norm.bias", [dsa.headDim]))
                required.append(("layers.\(s).attention.indexer.q_input_norm.weight", [dim]))
                required.append(("layers.\(s).attention.indexer.q_input_norm.bias", [dim]))
            }

            guard let f = block.ffnSublayer else { continue }
            // Megatron naming: a MoE block's feed-forward is stored under the
            // MIXER's sublayer index (one `layers.N` per transformer layer),
            // while a dense block's FFN gets its own index -- the `-`
            // character's position. The reference's `blocks_of_sublayers` maps
            // both to the same block, so the checkpoint is free to choose; the
            // published file chooses this, and a catalog that assumed the `E`
            // position would report 57,000 missing tensors.
            let ffnIndex = block.ffn == .moe ? s : f
            required.append(("layers.\(ffnIndex).ffn_norm.weight", [dim]))
            required.append(("layers.\(ffnIndex).ffn_connection.reader.read_logit", [config.wideResidual.numResiduals]))
            required.append(("layers.\(ffnIndex).ffn_connection.writer.write_logit", [config.wideResidual.numResiduals]))
            required.append(("layers.\(ffnIndex).ffn_connection.writer.discount.retention_logit", [config.wideResidual.numResiduals]))
            switch block.ffn {
            case .dense:
                required.append(("layers.\(ffnIndex).ffn.ffn.w1.weight", [config.hiddenDim, dim]))
                required.append(("layers.\(ffnIndex).ffn.ffn.w2.weight", [dim, config.hiddenDim]))
                required.append(("layers.\(ffnIndex).ffn.ffn.w1.qscale_weight", [config.hiddenDim, dim / 32]))
                required.append(("layers.\(ffnIndex).ffn.ffn.w2.qscale_weight", [dim, config.hiddenDim / 32]))
            case .moe:
                required.append(("layers.\(ffnIndex).gate.weight", [moe.numExperts, dim]))
                required.append(("layers.\(ffnIndex).router_biases", [moe.numExperts]))
                required.append(("layers.\(ffnIndex).routed_expert_down_proj.weight", [moe.expertLatentDim, dim]))
                required.append(("layers.\(ffnIndex).routed_expert_norm.weight", [moe.expertLatentDim]))
                required.append(("layers.\(ffnIndex).routed_expert_up_proj.weight", [dim, moe.expertLatentDim]))
                required.append(("layers.\(ffnIndex).shortcut_moe_pre_norm.weight", [dim]))
                required.append(("layers.\(ffnIndex).shortcut_moe_reader.read_logit", [config.wideResidual.numResiduals]))
                required.append(("layers.\(ffnIndex).shared_experts.w1.weight", [moe.expertHiddenDim, dim]))
                required.append(("layers.\(ffnIndex).shared_experts.w2.weight", [dim, moe.expertHiddenDim]))
                required.append(("layers.\(ffnIndex).shared_experts.w1.qscale_weight", [moe.expertHiddenDim, dim / 32]))
                required.append(("layers.\(ffnIndex).shared_experts.w2.qscale_weight", [dim, moe.expertHiddenDim / 32]))
                for expert in 0..<moe.numExperts {
                    // Packed MXFP4: 2 nibbles per byte, so the stored column
                    // count is half the logical one; the scale bank is one
                    // e8m0 byte per 32 logical elements.
                    required.append(("layers.\(ffnIndex).experts.\(expert).w1.weight", [moe.expertHiddenDim, moe.expertLatentDim / 2]))
                    required.append(("layers.\(ffnIndex).experts.\(expert).w1.weight_scale", [moe.expertHiddenDim, moe.expertLatentDim / 32]))
                    required.append(("layers.\(ffnIndex).experts.\(expert).w2.weight", [moe.expertLatentDim, moe.expertHiddenDim / 2]))
                    required.append(("layers.\(ffnIndex).experts.\(expert).w2.weight_scale", [moe.expertLatentDim, moe.expertHiddenDim / 32]))
                }
            case .none:
                break
            }
        }
        return required
    }

    /// The stored dtype a tensor's ROLE requires, or nil for a role that has
    /// no single answer.
    ///
    /// The kernels read a role's bytes in one fixed format: a routed expert's
    /// packed bank is U8 (two MXFP4 nibbles per byte) and its `weight_scale` is
    /// U8 (one e8m0 byte per 32 elements), an MXFP8 `qscale_weight` bank and a
    /// `router_biases` vector are F32, and every dense weight is BF16. A
    /// misdeclared dtype used to load clean and the device path read the raw
    /// bytes as packed MXFP4 anyway.
    static func expectedDType(for name: String) -> String? {
        if name.hasSuffix(".qscale_weight") { return "F32" }
        if name.hasSuffix("router_biases") { return "F32" }
        if name.contains(".experts.") && !name.contains(".shared_experts.") {
            if name.hasSuffix(".weight") || name.hasSuffix(".weight_scale") { return "U8" }
        }
        return "BF16"
    }

    /// The vision tower's required tensors and the shapes
    /// `NemoChonkVisionTower.encode` reads. Empty when the config publishes no
    /// `vision_encoder`.
    ///
    /// The vision sidecar used to be skipped by `validate` ("validated by its
    /// own preflight"), while `NemoChonkPreflight.visionTowerIsPresent` only
    /// checked that the NAMES were in the index: a mis-shaped or wrong-dtype
    /// vision tensor passed both and then reached `cblas_sgemv` out of bounds.
    public static func requiredVisionTensors(
        config: NemoChonkConfig
    ) -> [(name: String, shape: [Int])] {
        guard let vision = config.vision else { return [] }
        let hidden = vision.hiddenSize
        let intermediate = vision.intermediateSize
        let text = config.dim
        var required: [(name: String, shape: [Int])] = [
            ("vision_encoder.patch_conv.weight",
             [hidden, vision.numChannels, vision.patchSize, vision.patchSize]),
            ("vision_encoder.ln_pre.weight", [hidden]),
            ("pre_mm_projector_norm.weight", [hidden]),
            ("patch_merger.merging_layer.weight",
             [hidden, NemoChonkConfig.saturatingProduct([hidden, 4])]),
            ("vision_language_adapter.w_in.weight", [text, hidden]),
            ("vision_language_adapter.w_out.weight", [text, text]),
        ]
        for layer in 0..<vision.numHiddenLayers {
            let prefix = "vision_encoder.transformer.layers.\(layer)"
            required.append(("\(prefix).attention_norm.weight", [hidden]))
            required.append(("\(prefix).ffn_norm.weight", [hidden]))
            for projection in ["wq", "wk", "wv", "wo"] {
                required.append(("\(prefix).attention.\(projection).weight", [hidden, hidden]))
            }
            required.append(("\(prefix).feed_forward.w1.weight", [intermediate, hidden]))
            required.append(("\(prefix).feed_forward.w3.weight", [intermediate, hidden]))
            required.append(("\(prefix).feed_forward.w2.weight", [hidden, intermediate]))
        }
        return required
    }

    /// Every problem the vision tensors have against `config`: a required one
    /// that is missing, one whose shape disagrees with the tower's, one whose
    /// dtype is not BF16, or whose declared bytes do not cover its shape.
    public func visionProblems(config: NemoChonkConfig) -> [String] {
        var problems: [String] = []
        for (name, shape) in Self.requiredVisionTensors(config: config) {
            problems.append(contentsOf: Self.problems(for: name, expectedShape: shape,
                                                      expectedDType: "BF16", in: tensors))
        }
        return problems
    }

    /// The checks one required tensor gets, shared by the text catalog and the
    /// vision sidecar.
    static func problems(
        for name: String, expectedShape: [Int], expectedDType: String?,
        in tensors: [String: NemoChonkTensorRef]
    ) -> [String] {
        var problems: [String] = []
        guard let ref = tensors[name] else {
            return ["missing \(name)"]
        }
        if ref.shape != expectedShape {
            problems.append("\(name) is \(ref.shape), expected \(expectedShape)")
        }
        if !ref.isSupportedDType {
            problems.append("unsupported dtype \(name) (\(ref.dtype))")
        } else if let elements = ref.elementCountChecked, ref.elementWidth > 0 {
            let (bytes, overflow) = elements.multipliedReportingOverflow(by: ref.elementWidth)
            if overflow || bytes < 0 {
                problems.append("\(name) shape \(ref.shape) does not fit in memory")
            } else if UInt64(bytes) > ref.byteLength {
                // The shape says how many bytes the tensor IS; the header says
                // how many the shard reserves for it. A shard that reserves
                // fewer is a truncated or misdeclared tensor, and the
                // device/arena paths read the declared bytes as packed MXFP4
                // regardless -- a plausible number, not an error.
                problems.append(
                    "\(name) shape \(ref.shape) needs \(bytes) bytes but the shard "
                        + "declares \(ref.byteLength)"
                )
            }
        } else {
            problems.append("\(name) shape \(ref.shape) does not fit in memory")
        }
        if let expectedDType, ref.dtype.uppercased() != expectedDType {
            problems.append(
                "\(name) is \(ref.dtype), expected \(expectedDType): the kernels read this "
                    + "role's bytes as \(expectedDType)"
            )
        }
        return problems
    }

    /// Every problem this catalog has against `config`: a required tensor that
    /// is missing, a required tensor whose shape disagrees, or a tensor in the
    /// checkpoint that the catalog does not know.
    ///
    /// The unknown-tensor arm is what catches a renamed projection: a
    /// checkpoint that renames `attention.wq` to `attention.q_proj` would
    /// otherwise load clean and run with a zero matrix.
    public func validate(config: NemoChonkConfig) -> [String] {
        var problems: [String] = []
        let required = Self.requiredTensors(config: config)
        var known = Set<String>()
        for (name, shape) in required {
            known.insert(name)
            problems.append(contentsOf: Self.problems(
                for: name, expectedShape: shape,
                expectedDType: Self.expectedDType(for: name), in: tensors
            ))
        }
        // The vision tower is an optional sidecar, but when the config
        // publishes one its tensors are checked the same way: a mis-shaped or
        // wrong-dtype vision tensor used to pass the name-only preflight and
        // reach a BLAS call out of bounds.
        if config.vision != nil {
            problems.append(contentsOf: visionProblems(config: config))
        }
        // The MTP head is an optional sidecar: allowed to be present without
        // being required, and not validated here.
        for name in tensors.keys.sorted() where !known.contains(name) {
            if name.hasPrefix("vision_encoder.") || name.hasPrefix("vision_language_adapter.")
                || name.hasPrefix("patch_merger.") || name.hasPrefix("pre_mm_projector_norm.")
                || name.hasPrefix("mtp_") {
                continue
            }
            problems.append("unknown \(name)")
        }
        return problems
    }
}
