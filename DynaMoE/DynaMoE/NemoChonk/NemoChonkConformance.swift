//
//  NemoChonkConformance.swift
//  DynaMoE
//
//  Which parts of the Mistral 5 Nano (NemoChonk) port have been matched
//  against the checkpoint's own reference implementation, and which are still
//  inferred from the architecture description.
//
//  The distinction exists because the two failure modes are not symmetric. A
//  wrong tensor name or a wrong dtype fails closed at load. A wrong NUMERIC
//  rule (the Householder update order, the wide-residual write formula, the
//  indexer's score formula, the router's score-space bias) runs at full speed
//  and produces plausible text, which is far worse: the model looks like it is
//  working.
//
//  So each such rule carries a gate here, and `diagnosticLine` is the sentence
//  the load log prints for them. Flipping a gate to
//  `.verifiedAgainstReference` is a one-line change that comes WITH a test
//  carrying vectors from a real reference run. The gates are diagnostics, not
//  switches: a stage the port implements runs whether or not its rule has been
//  matched.
//

import Foundation

/// Whether the family can serve a turn.
///
/// TRUE once the runtime is wired. `CompletionEngine.launchTurn` serves this
/// family from its own branch (`NemoChonk/`), and a turn gets:
///
/// - TEXT: the 40-block wide-residual trunk, prefill and decode, through
///   `NemoChonkTurnRunner`.
/// - THE DEVICE GRAPH: `NemoChonkMetalForward` executes a block on the GPU,
///   with the host graph keeping the schedule and standing as the reference the
///   device half is compared against stage by stage. It degrades to the host
///   walk by name when Metal or the expert arena is unavailable, and logs which.
/// - IMAGES: the Pixtral tower is built from the checkpoint's own vision
///   tensors on the first image turn, its span is priced before it is encoded,
///   and the encoded span is cached by `snapshot | sha256`.
/// - TOOLS: `NemoChonkToolDialect` is the family's own call contract
///   (`[TOOL_CALLS]name[ARGS]{json}`), and an agent turn freezes on a complete
///   call through the engine's own path.
///
/// What is NOT here, recorded rather than implied: no speculative verify (the
/// checkpoint publishes an MTP head and nothing of it is wired -- Phase 7's own
/// gate requires measured acceptance before any of it ships).
///
/// The conformance ledger below carries ONE unverified rule, and it is
/// deliberate rather than pending: `mxfp8Activation`. The host forward runs the
/// BF16-dequantized arm (the weight is the reference's load-time MXFP8 value,
/// the activation is FP32), and the activation-quantization difference has not
/// been measured against a reference run of the checkpoint's own quantized
/// projections. The load log names it (`NemoChonkConformance.diagnosticLine`),
/// so the fact is said out loud rather than left in a comment.
nonisolated public enum NemoChonkAvailability {
    public static let isRuntimeAvailable = true
}

nonisolated public enum NemoChonkConformance {

    public enum Gate: String, Sendable, Equatable {
        /// Inferred from the architecture description and the tensor shapes.
        case unverified
        /// Matched against the checkpoint's own reference implementation, with
        /// the reference vectors checked into the test suite -- so the
        /// comparison runs on a clean checkout.
        case verifiedAgainstReference
        /// Matched against the checkpoint's own reference implementation, but
        /// the vectors come from a dump `Tools/nemochonk_goldens.py` writes to
        /// `/tmp/nemochonk_host_goldens.json` (its default `--out`, not a file
        /// beside the snapshot). The comparison is real and was run; it SKIPS on
        /// a machine without that dump, so nothing here re-proves it.
        case verifiedAgainstLocalDump
    }

    /// One numeric rule, its gate and the sentence the load log prints.
    public struct Entry: Sendable, Equatable {
        public let name: String
        public let gate: Gate
        public let detail: String

        public init(name: String, gate: Gate, detail: String) {
            self.name = name
            self.gate = gate
            self.detail = detail
        }
    }

    /// Every rule that a wrong transcription would silently corrupt.
    public static let entries: [Entry] = [
        Entry(
            name: "wideResidualWrite",
            gate: .verifiedAgainstLocalDump,
            detail: "x = x*(1 - maxForget*sigmoid(-retentionLogit)) + update*2*sigmoid(writeLogit), rounded to the stream dtype"
        ),
        Entry(
            name: "wideResidualRead",
            gate: .verifiedAgainstLocalDump,
            detail: "mix = sum_s sigmoid(readLogit_s) * x_s, then RMSNorm"
        ),
        Entry(
            name: "gdpHouseholderOrder",
            gate: .verifiedAgainstLocalDump,
            detail: "one decay per token on the first of 3 Householder updates; q read on the last only"
        ),
        Entry(
            name: "gdpDecay",
            gate: .verifiedAgainstLocalDump,
            detail: "g = -exp(A_log) * softplus(decay + dt_bias), softplus linear above 20"
        ),
        Entry(
            name: "gdpConvSilu",
            gate: .verifiedAgainstLocalDump,
            detail: "causal width-4 conv over [q|k|v] then SiLU, fp32 accumulation"
        ),
        Entry(
            name: "gdpOutputGate",
            gate: .verifiedAgainstLocalDump,
            detail: "RMSNormGated(group 64, norm_before_gate=false, silu) on (output, gate)"
        ),
        Entry(
            name: "indexerScore",
            gate: .verifiedAgainstLocalDump,
            detail: "score = sum_h ReLU(q_h . k) * weight_h, weights_scale = 128^-0.5 * 4^-0.5"
        ),
        Entry(
            name: "indexerTopK",
            gate: .verifiedAgainstLocalDump,
            detail: "causal top-2048 by score; ties break by lower position"
        ),
        Entry(
            name: "sparseMQA",
            gate: .verifiedAgainstLocalDump,
            detail: "16 q heads x 256, 1 KV head x 256, NoPE, scale 256^-0.5, softmax over selected rows"
        ),
        Entry(
            name: "moeRouting",
            gate: .verifiedAgainstLocalDump,
            detail: "keys = sigmoid(logits) + bias (score space), top-10, weights = sigmoid(logits) renormalized, x routed_scale 3.16"
        ),
        Entry(
            name: "clampedRelu2",
            gate: .verifiedAgainstLocalDump,
            detail: "relu(16*tanh(x/16))^2 in fp32, rounded to BF16 at the OUTPUT (the dense/shared MLP kernel and the CuTe MoE; the BF16-after-clamp variant is the non-Blackwell fallback)"
        ),
        Entry(
            name: "mxfp8Activation",
            gate: .unverified,
            detail: "dynamic MXFP8 activation quant (block 32, UE8M0) on the projections whose weights carry qscale_weight"
        ),
        Entry(
            name: "mxfp4Experts",
            gate: .verifiedAgainstLocalDump,
            detail: "packed e2m1 nibbles (low = even index) with block-32 e8m0 weight_scale"
        ),
        Entry(
            name: "promptTemplate",
            gate: .verifiedAgainstReference,
            detail: "v15: <s> [SYSTEM_PROMPT] [AVAILABLE_TOOLS] [MODEL_SETTINGS]{\"reasoning_effort\": ...} [INST]...[/INST] ... </s>"
        ),
    ]

    /// The gates that have NOT been matched against a reference run.
    public static var unverified: [Entry] {
        entries.filter { $0.gate == .unverified }
    }

    /// The gates that have been matched.
    public static var verified: [Entry] {
        entries.filter { $0.gate != .unverified }
    }

    /// One line for the load log: how many rules are unverified, and which.
    public static var diagnosticLine: String {
        let pending = unverified.map(\.name)
        if pending.isEmpty {
            return "NemoChonk conformance: all \(entries.count) numeric rules verified against the reference"
        }
        return "NemoChonk conformance: \(pending.count) of \(entries.count) numeric rules unverified (\(pending.joined(separator: ", ")))"
    }

    /// Whether a named gate has been matched.
    ///
    /// An UNKNOWN name is false, not true: the old form compared an optional
    /// (`nil != .unverified` is true), so a typo or a renamed gate read as
    /// verified -- the one answer a ledger must never give.
    public static func isVerified(_ name: String) -> Bool {
        guard let entry = entries.first(where: { $0.name == name }) else { return false }
        return entry.gate != .unverified
    }
}
