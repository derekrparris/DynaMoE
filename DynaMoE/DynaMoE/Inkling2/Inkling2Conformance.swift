//
//  Inkling2Conformance.swift
//  DynaMoE
//
//  Which parts of the Inkling 2 port have been matched against the
//  checkpoint's own reference implementation, and which are still inferred
//  from the architecture description.
//
//  The distinction exists because the two failure modes are not symmetric. A
//  wrong tensor name or a wrong dtype fails closed at load. A wrong NUMERIC rule
//  (a convolution's normalization, the router's renormalization, a query row
//  order, a prompt marker) runs at full speed and produces plausible text,
//  which is far worse: the model looks like it is working.
//
//  So each such rule carries a gate here, and `diagnosticLine` is the sentence
//  the load log prints for them. (It did not, until slice 81: this header
//  claimed the log printed the unverified gates and nothing called into the
//  ledger at all, so the port's mechanism for surfacing an unmatched numeric
//  rule was documentation. `CompletionEngine` now logs it once per checkpoint.)
//  Flipping a gate to `.verifiedAgainstReference` is a one-line change that
//  comes WITH a test carrying vectors from a real reference run. The gates are
//  diagnostics, not switches: a stage the port implements runs whether or not
//  its rule has been matched.
//

import Foundation

/// Whether the family can serve a turn.
///
/// TRUE, and every shipped capability behind it is named here so the flag is
/// not doing the talking on its own. `CompletionEngine.launchTurn` serves this
/// family from its own branch (`Inkling2/`), and a turn gets:
///
/// - TEXT: the 48-visit loop, prefill and decode, through `Inkling2TurnRunner`.
/// - THE DEVICE GRAPH: `Inkling2MetalForward` executes a visit, a whole
///   position, and a prefill chunk of up to eight positions on the GPU, with the
///   host graph keeping the schedule and standing as the reference the device
///   halves are compared against stage by stage. It degrades to the host walk by
///   name when Metal or the expert arena is unavailable, and logs which.
/// - IMAGES: the tower is built from the checkpoint's own vision tensors on the
///   first image turn, its span is priced before it is encoded, and the encoded
///   span is cached by `snapshot | sha256` so a picture kept in context is
///   encoded once.
/// - TOOLS: `Inkling2ToolDialect` is the family's own call contract, and an agent
///   turn freezes on a complete call through the engine's own path.
/// - INT8 KV as well as FP32: one signed byte plus an FP16 scale per KV head and
///   token, read directly by the device attention, with a bindable ring and a
///   chunk-prefill fill that quantizes on the device.
///
/// What is NOT here, recorded rather than implied: no speculative verify (the
/// checkpoint publishes a DSpark draft block and nothing of it is wired -- Phase 8's
/// own gate requires widths 2-8 measured against ordinary decode before any of it
/// ships, and nothing has been measured for THIS family; the sibling DeepSeek port's
/// narrow-verify measurement is the prior, not this family's result), and the two
/// ACTIVATION quantizers carry an `unverified` gate below -- transcribed and
/// mirrored, but not yet matched against a reference run of the checkpoint's own
/// quantized experts.
nonisolated public enum Inkling2Availability {
    public static let isRuntimeAvailable = true
}

nonisolated public enum Inkling2Conformance {

    public enum Gate: String, Sendable, Equatable {
        /// Inferred from the architecture description and the tensor shapes.
        case unverified
        /// Matched against the checkpoint's own reference implementation, with
        /// the reference vectors checked into the test suite -- so the
        /// comparison runs on a clean checkout.
        case verifiedAgainstReference
        /// Matched against the checkpoint's own reference implementation, but
        /// the vectors come from a dump `Tools/inkling2_goldens.py` writes
        /// beside the snapshot. The comparison is real and was run; it SKIPS on
        /// a machine without that dump, so nothing here re-proves it.
        ///
        /// This state exists because the ledger's sentence was claiming more
        /// than the suite could show: a gate that said "matched against the
        /// reference" while its only witness skipped unless a local dump
        /// happened to exist reads identically to a gate nothing ever checked.
        case verifiedAgainstLocalDump

        public var isVerified: Bool { self != .unverified }
    }

    /// The six-layer loop schedule and the 48 visits it produces.
    ///
    /// Derived from `loop_config` and the reference's own `total_num_hidden_layers`
    /// property, and pinned by the visit plan's tests (eight full-attention
    /// visits at slots 5, 11, 17, 23, 29, 35, 41, 47). The reference runs the
    /// core layers `num_passes` times and restarts each pass from the same
    /// pre-loop state, which is what makes a visit's KV distinct from its
    /// physical layer's.
    public static let loopSchedule: Gate = .verifiedAgainstReference

    /// Where the attention-residual block stack is read and written.
    ///
    /// The reference appends at `layer_idx % n_layers_per_attn_res_block == 0`
    /// and reads a query over the stack plus the current partial.
    ///
    /// MATCHED AGAINST THE REFERENCE'S OWN STACK READ on the published
    /// checkpoint: the final `attnResOutputQuery` output -- the one value that
    /// consumes every entry of the stack, in order -- agrees to 2.8e-2 relative
    /// (`Inkling2HostForwardTests`), and the per-visit outputs it feeds agree
    /// too. A boundary layer appending its OUTPUT instead of its INPUT, or
    /// appending twice, moves that vector. The queries' unpacking is pinned
    /// separately by `middleCycle`.
    ///
    /// The comparison runs off a reference dump
    /// (`/tmp/inkling2_host_goldens.json`), so the case SKIPS without one --
    /// hence `.verifiedAgainstLocalDump` rather than `.verifiedAgainstReference`.
    public static let blockResidual: Gate = .verifiedAgainstLocalDump

    /// The four logical cross-pass queries and how the checkpoint's two
    /// 24-row tensors unpack into them.
    ///
    /// `middle_cycle_cross_pass_queries` rows `2i`/`2i+1` are core layer `i`'s Q
    /// and MLP queries, and the `_kv_` tensor's same rows are its K and V.
    ///
    /// MATCHED AGAINST THE REFERENCE'S OWN MESSAGE DUMPS on the published
    /// checkpoint: all four channels of all 12 core layers on both
    /// message-carrying passes, 96 values, worst 1.6e-2 relative
    /// (`Inkling2HostForwardTests`). That comparison covers the row unpacking
    /// and everything that feeds the read -- the previous pass's stack slice,
    /// the partial state and the attention over them -- so a swapped row or a
    /// wrong slice could not agree.
    ///
    /// The comparison runs off a reference dump
    /// (`/tmp/inkling2_host_goldens.json`), so the case SKIPS without one --
    /// hence `.verifiedAgainstLocalDump` rather than `.verifiedAgainstReference`.
    public static let middleCycle: Gate = .verifiedAgainstLocalDump

    /// The short convolutions' normalization constants.
    ///
    /// `(conv(x) + x) / sqrt(kernel + 1)` for the static form and
    /// `(conv(x) + x) / sqrt(2 * kernel + 1)` for the dynamic one, transcribed
    /// from `Inkling2LoopShortConvolution.forward` and its dynamic sibling.
    ///
    /// The normalization is the reference's line verbatim, and the STORED
    /// weight order is pinned by a mirror written the reference's way
    /// (`Inkling2LayerRuleTests`): a per-channel cross-correlation in `conv1d`
    /// order, which the forward reverses once at its call site -- the mirror
    /// also asserts the unreversed order is a different number, so a missing
    /// reversal cannot cancel. The values themselves are exercised end to end
    /// by the per-visit outputs, whose post-attention convolution is one of
    /// them -- and that comparison runs off the reference dump, so this is a
    /// dump-backed gate like the two above: the committed witness is a mirror
    /// of the formula, not a reference vector.
    public static let shortConvolution: Gate = .verifiedAgainstLocalDump

    /// Relative-attention bias: `R @ bank`, gathered by backward distance and
    /// zeroed outside `0 <= distance < rel_extent`.
    ///
    /// MATCHED AGAINST THE REFERENCE'S OWN CAPTURED BIAS on the published
    /// checkpoint (`Inkling2HostForwardTests`, which hooks
    /// `Inkling2LoopRelativePositionBias` and compares head 0's last-query row
    /// at every visit): worst 4.8e-2 relative, in a post-loop layer whose
    /// residual is ~265, i.e. the same BF16 accumulation the visits show. The
    /// primitives it is built from (`l2Clip` with its `+1e-6` clamp, `logScale`'s
    /// `1 + alpha*log(max(ratio, 1))`) are transcribed from the reference's own
    /// classes and pinned by `Inkling2LayerRuleTests`.
    ///
    /// The captured-bias comparison needs the same reference dump as the two
    /// gates above, so it SKIPS without one -- `.verifiedAgainstLocalDump`.
    public static let relativeBias: Gate = .verifiedAgainstLocalDump

    /// The NVFP4 activation quantizer's two-candidate scale search.
    ///
    /// Transcribed from the vLLM `nvfp4.py` rule (candidates `amax/6` and
    /// `amax/4`, E4M3-rounded, lowest summed absolute reconstruction error wins,
    /// ties to 6.0) and pinned by a test against an independent Python mirror.
    ///
    /// Its outer-scale DENOMINATOR is now the checkpoint's own rather than a
    /// literal: `nvfp4OuterScaleDenominator` is derived as `448 * 6`, the same
    /// 2688.0 the published snapshot stores in
    /// `model.llm.layers.N.mlp.experts.w13_weight_outer_scale_denominator`. The
    /// constant this replaced was 1536, so the activation half of a dot product
    /// was divided by a denominator its weight half was not -- a mismatch no
    /// mirror generated from the same constant could see. What is still
    /// unverified is the quantizer against a REFERENCE RUN of the checkpoint's
    /// own quantized experts.
    public static let nvfp4Activation: Gate = .unverified

    /// The MXFP8 activation quantizer: power-of-two E8M0 scales.
    public static let mxfp8Activation: Gate = .unverified

    /// The router: FP32 sigmoid scores, the bias steering selection only,
    /// selected scores renormalized and scaled by `route_scale`.
    ///
    /// MATCHED AGAINST `Inkling2LoopTopKRouter.forward`, which is eight lines:
    /// `scores = sigmoid(logits)`, `topk(scores + bias)`, `weights = scores`
    /// at those indices, normalized by their sum, times `routed_scaling_factor`.
    /// The host rule is pinned by a test using the published geometry -- a
    /// mirror of the reference's formula, not a vector it produced -- and the
    /// end-to-end comparison is the dump-backed host forward.
    public static let router: Gate = .verifiedAgainstLocalDump

    /// The softcapped SwiGLU:
    /// `tanh(gate/4)*4 * sigmoid(gate) * tanh(up/25)*25`.
    ///
    /// Pinned against an independent Python mirror of the formula; the
    /// reference's own numbers come from the dump-backed host forward, so this
    /// is a dump-backed gate rather than a committed reference vector.
    public static let softcappedSwiGLU: Gate = .verifiedAgainstLocalDump

    /// The TEXT half of the prompt dialect, against the checkpoint's
    /// `chat_template.jinja`.
    ///
    /// Rendered by jinja2 itself (a pinned Python environment) and pinned by
    /// exact-string goldens that are LITERALS in the suite
    /// (`Inkling2LogicTests.testAUserTurnMatchesTheTemplate` and its siblings),
    /// so this half re-runs on a clean checkout.
    public static let promptText: Gate = .verifiedAgainstReference

    /// The TOOL half of the same template: declarations, call turns, results and
    /// the repeated role marker of a multi-part turn.
    ///
    /// `Tools/inkling2_tool_goldens.py` renders those cases through
    /// `transformers`' own `render_jinja_template` against the checkpoint's
    /// `chat_template.jinja`, and `Inkling2LogicTests`
    /// (`testToolDeclarationsMatchTheTemplate`, `testToolCallTurnsMatchTheTemplate`,
    /// `testToolResultsMatchTheTemplate`,
    /// `testMultiPartTurnsRepeatTheirRoleMarkerLikeTheTemplate`) compares the port
    /// against it. The goldens land in `/tmp/inkling2_tool_goldens.json`, so the
    /// cases SKIP without one -- `.verifiedAgainstLocalDump`.
    ///
    /// This gate did not exist until the eighth review, and the entry above
    /// claimed the tool half was "Phase 4" (i.e. unbuilt) while it had been
    /// shipping and golden-tested for several phases. `unverifiedSummary` could
    /// therefore say nothing about it in either direction, and the ledger's own
    /// promise -- that every rule matched against the reference carries a gate --
    /// was false for the one contract an agent turn depends on.
    public static let toolDialect: Gate = .verifiedAgainstLocalDump

    /// The vision tower, against the checkpoint's own `ViT` and `Aligner`.
    ///
    /// `Tools/inkling2_vision_goldens.py` runs the reference tower and writes
    /// `/tmp/inkling2_vision_goldens.json`; `Inkling2VisionTests` compares the
    /// port's patch projection, attention branch, chunk-gated MLP, block output,
    /// final norm, pixel-unshuffle and aligner rows against it, and
    /// `Inkling2PromptTests.testMarkersAreTheCheckpointsAddedTokenSpellings`
    /// pins the image marker's spelling against the tokenizer. Same dump rule
    /// as `toolDialect`: the comparison is real and was
    /// run, and it SKIPS on a machine without the dump -- `.verifiedAgainstLocalDump`.
    public static let vision: Gate = .verifiedAgainstLocalDump

    /// The expert layouts, inferred from stored shapes and dtypes.
    ///
    /// The plan's rule: shapes and quant metadata are authoritative, not the
    /// parameter-group labels. The two layouts are told apart by what only one
    /// of them has (a U8 value bank with E4M3 scales is NVFP4; the reverse is
    /// MXFP8), and the input strides are checked against that.
    ///
    /// The committed witness is the PUBLISHED CHECKPOINT's own declaration,
    /// not only the synthetic fixture this line used to rest on: the
    /// checkpoint's `hf_quant_config.json` names layers 0...19 `nvfp4` and
    /// 20...23 `mxfp8`, its shard headers carry the dtypes and the packed
    /// widths, and `Tools/inkling2_expert_layouts.py` prints the table
    /// `testThePublishedCheckpointsExpertLayoutsAreTheOnesItDeclares` carries.
    /// The two halves are uniform, which is why the table is two runs rather
    /// than twenty-four rows; the case still loops every layer so a checkpoint
    /// with a mixed half would be refused rather than measured by the first.
    public static let expertLayout: Gate = .verifiedAgainstReference

    /// Every gate in the ledger, so the summary cannot miss one.
    public static let all: [(name: String, gate: Gate)] = [
        ("loopSchedule", loopSchedule),
        ("blockResidual", blockResidual),
        ("middleCycle", middleCycle),
        ("shortConvolution", shortConvolution),
        ("relativeBias", relativeBias),
        ("nvfp4Activation", nvfp4Activation),
        ("mxfp8Activation", mxfp8Activation),
        ("router", router),
        ("softcappedSwiGLU", softcappedSwiGLU),
        ("promptText", promptText),
        ("toolDialect", toolDialect),
        ("vision", vision),
        ("expertLayout", expertLayout)
    ]

    public static var unverifiedSummary: [String] {
        all.filter { !$0.gate.isVerified }.map(\.name)
    }

    /// The matched gates whose evidence is a dump beside the snapshot rather
    /// than vectors in the suite, i.e. the ones a clean checkout cannot re-run.
    public static var localDumpSummary: [String] {
        all.filter { $0.gate == .verifiedAgainstLocalDump }.map(\.name)
    }

    /// The one sentence the load log prints for this ledger.
    ///
    /// A gate is only worth carrying if something says it out loud, and this is
    /// that something: `CompletionEngine` logs it once per checkpoint, at the
    /// same place it logs the plan and the device half. It names the rules
    /// rather than counting them, because the number is what a reader would have
    /// to go and resolve; the empty answer is deliberately not silence either,
    /// so "the log says nothing" can never mean "nobody wired the ledger".
    ///
    /// Matched-with-committed-vectors and matched-only-against-a-local-dump are
    /// COUNTED APART on purpose. The sentence used to call all of them "matched
    /// against the reference", which for the three dump-backed gates meant
    /// "matched on one machine, skipped everywhere else" -- and a reader (or a
    /// CI run) cannot tell that from "matched".
    public static var diagnosticLine: String {
        let unverified = unverifiedSummary
        let local = localDumpSummary
        let committed = all.count - unverified.count - local.count
        var line = "numeric rules: \(committed) of \(all.count) matched against the reference "
            + "with committed vectors"
        if !local.isEmpty {
            line += "; \(local.count) matched against a local reference dump "
                + "(Tools/inkling2_goldens.py beside the snapshot, skipped without it): "
                + local.joined(separator: ", ")
        }
        guard !unverified.isEmpty else {
            return line + "; UNVERIFIED none"
        }
        return line + "; UNVERIFIED \(unverified.joined(separator: ", ")) -- transcribed and "
            + "mirrored, not compared with a reference run of the checkpoint's own quantized experts"
    }
}
