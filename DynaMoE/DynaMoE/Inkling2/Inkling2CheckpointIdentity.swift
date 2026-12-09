//
//  Inkling2CheckpointIdentity.swift
//  DynaMoE
//
//  Phase 9, item 4: what identifies the checkpoint the port was validated
//  against, and what happens when the bytes that are loaded are not it.
//
//  Every rule in this port was read off ONE publication: the geometric
//  constants in `Inkling2Config`, the 1,244 tensor bindings
//  `Inkling2WeightCatalog` resolves, the marker literals in
//  `Inkling2ToolDialect`, and the reference vectors behind every
//  `.verifiedAgainstReference` gate in `Inkling2Conformance`. A republished
//  checkpoint can move any of those. Some of that motion fails closed on its own
//  (`Inkling2Config` refuses an unknown key anywhere in the tree, and the catalog
//  refuses a tensor it cannot place); the rest runs at full speed and answers
//  plausibly out of a graph nobody checked. This file closes the rest.
//
//  Three decisions worth stating, because each was made against the obvious
//  alternative:
//
//  1. THE IDENTITY IS CONTENT, NOT THE REVISION ID. On the machine this was
//     written on, `refs/main` is `ed40e7da...` while the validated snapshot
//     directory is `c9d02830...`, and the two are the SAME MODEL: every file the
//     port reads -- `config.json`, `tokenizer.json`, `chat_template.jinja`, the
//     19.5 GB of weights, `mtp.safetensors` -- is the same blob in both, and only
//     `README.md` differs (plus a `.eval_results/` directory the later revision
//     added). So a check keyed on the directory name would refuse the very
//     checkpoint the hub serves as `main`.
//
//  2. IT DOES NOT HASH THE WEIGHTS, and says so. 19.5 GB is seconds on every
//     load, and what the port's rules depend on is the GEOMETRY and the LAYOUT,
//     which the decoded config and the shard headers carry. What this cannot see:
//     a repack whose names, dtypes and shapes are identical. Do not read a green
//     verdict as "these exact bytes"; read it as "the graph built from these
//     files is the graph the port was checked on".
//
//  3. THE CONFIG'S RAW BYTES ARE ADVISORY; ITS DECODED MEANING IS NOT. A
//     whitespace change, or `6` respelled `6.0`, changes the file and not the
//     model, so it is reported (`republished`) rather than refused. Two things
//     are strictly load-bearing for it: the `chat_template.jinja` the dialect's
//     literals were read off, and the `tokenizer.json` that decides every token
//     id, because those change ANSWERS without changing a single tensor.
//
//  The verdict is computed where the forward is built, once per checkpoint, and
//  logged at the same place the plan and the conformance ledger are logged. Two
//  limits that follow from that placement, recorded rather than implied: a
//  cached forward is not re-checked (it was built from bytes that passed, and a
//  re-download under a resident mmap is already outside what the engine holds),
//  and a checkpoint whose files cannot be read is REFUSED rather than served,
//  because this family's failure mode is plausible text from an unchecked graph.
//

import CryptoKit
import Foundation

// MARK: - Identity

/// What a checkpoint's graph is, as separate from what its revision is called.
///
/// Every field is a sha256 hex string so a mismatch can be named in a log line
/// without dumping a config.
nonisolated public struct Inkling2CheckpointIdentity: Sendable, Equatable {

    /// sha256 over the DECODED config's canonical form: every stored value, by
    /// name, sorted. A change here is a change to the architecture the port
    /// derives its visit plan, its quant layout and its markers from.
    public let configStructure: String

    /// sha256 over the catalog's slot mapping: for every slot the port binds,
    /// its `scope|role|layer`, the tensor name it resolved to, that tensor's
    /// dtype and its shape.
    ///
    /// The shard index and the byte offset are deliberately NOT folded in. Those
    /// are a property of the MACHINE -- `segmentShardsForMetal` rewrites them per
    /// device, so a 16 GB M1 Pro and a 128 GB M5 Max index the same checkpoint
    /// differently -- and a fingerprint that moved with them would refuse a
    /// correct checkpoint on a different Mac.
    public let tensorLayout: String

    /// sha256 per checkpoint file the port reads, keyed by file name. A file
    /// that is absent records `absent` rather than failing, so its absence is
    /// reported as the drift it is instead of as an I/O error.
    public let files: [String: String]

    public init(configStructure: String, tensorLayout: String, files: [String: String]) {
        self.configStructure = configStructure
        self.tensorLayout = tensorLayout
        self.files = files
    }

    // MARK: Which files, and why

    /// Files whose bytes change what the model says, not merely how it is laid
    /// out on disk. A change to either refuses.
    ///
    /// - `tokenizer.json`: every token id, hence every prompt and every marker.
    /// - `chat_template.jinja`: the source the `Inkling2ToolDialect` and
    ///   `Inkling2Prompt` literals were read off. Nothing reads it at run time
    ///   (the literals are compiled in), which is exactly why it has to be
    ///   checked: a republished template would leave this port rendering the
    ///   previous conversation format at full speed.
    public static let loadBearingFiles = ["tokenizer.json", "chat_template.jinja"]

    /// Files whose bytes are a publication detail: `config.json`'s MEANING is
    /// covered by `configStructure`, and `hf_quant_config.json`'s groups are
    /// explicitly not authoritative for this port -- `Inkling2WeightCatalog` and
    /// the stored shapes are, which `tensorLayout` already covers.
    public static let advisoryFiles = ["config.json", "hf_quant_config.json"]

    /// Every file the identity records. `mtp.safetensors` (the DSpark sidecar) is
    /// NOT here: no shipped path opens it, so its drift cannot move an answer.
    /// Add it when Phase 8 wires the draft block.
    public static var recordedFiles: [String] { loadBearingFiles + advisoryFiles }

    // MARK: Computing one

    public enum IdentityError: Error, Equatable, CustomStringConvertible {
        case unreadableFile(String)

        public var description: String {
            switch self {
            case .unreadableFile(let name):
                return "checkpoint file '\(name)' could not be read"
            }
        }
    }

    /// The identity of the checkpoint at `snapshot`.
    ///
    /// Costs one small read each for `config.json`, `chat_template.jinja` and
    /// `hf_quant_config.json` plus the 26 MB `tokenizer.json` -- tens of
    /// milliseconds, and the only per-build cost that is not already being paid
    /// (`shasum` over that same file takes 0.05 s, three runs running) -- and no
    /// weight read at all: the tensor side comes from the catalog the caller
    /// already built from the shard headers. Called once per forward build, not
    /// once per turn.
    public static func compute(
        snapshot: URL,
        config: Inkling2Config,
        catalog: Inkling2WeightCatalog
    ) throws -> Inkling2CheckpointIdentity {
        var files: [String: String] = [:]
        for name in recordedFiles {
            let url = snapshot.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: url.path) else {
                files[name] = "absent"
                continue
            }
            files[name] = try digest(of: url, name: name)
        }
        return Inkling2CheckpointIdentity(
            configStructure: sha256(of: canonicalForm(of: config)),
            tensorLayout: sha256(of: layoutForm(of: catalog)),
            files: files
        )
    }

    private static func digest(of url: URL, name: String) throws -> String {
        guard let data = try? Data(contentsOf: url, options: .mappedIfSafe) else {
            throw IdentityError.unreadableFile(name)
        }
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    static func sha256(of text: String) -> String {
        SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    /// The port's own view of the config, as text.
    ///
    /// Reflected rather than hand-listed, so a field added to `Inkling2Config`
    /// joins this fingerprint by existing. A hand-written list is the drift this
    /// file is supposed to prevent: it would silently keep validating a config
    /// whose newest knob is not in it. Children are sorted by label so the digest
    /// does not depend on declaration order, and floats fold by `bitPattern` so
    /// the comparison is exact rather than a decimal round trip.
    static func canonicalForm(of value: Any) -> String {
        // Leaves FIRST. `Int` and `Double` are structs too, so asking the mirror
        // before this would fold every number in the config to the same empty
        // braces and call two different models identical.
        if let leaf = scalar(value) { return leaf }
        let mirror = Mirror(reflecting: value)
        switch mirror.displayStyle {
        case .optional:
            guard let wrapped = mirror.children.first?.value else { return "nil" }
            return "?" + canonicalForm(of: wrapped)
        case .collection, .set:
            return "[" + mirror.children.map { canonicalForm(of: $0.value) }.joined(separator: ",") + "]"
        case .dictionary:
            let pairs = mirror.children.compactMap { child -> String? in
                let pair = Mirror(reflecting: child.value).children.map(\.value)
                guard pair.count == 2 else { return nil }
                return canonicalForm(of: pair[0]) + ":" + canonicalForm(of: pair[1])
            }
            return "{" + pairs.sorted().joined(separator: ",") + "}"
        case .struct, .class, .enum, .tuple:
            let fields = mirror.children.compactMap { child -> String? in
                guard let label = child.label else { return nil }
                return label + "=" + canonicalForm(of: child.value)
            }
            return "{" + fields.sorted().joined(separator: ",") + "}"
        case .none:
            // `displayStyle` is Optional, so this is "no style" rather than a
            // type the switch does not know. Nothing in this config reaches it
            // (every leaf is caught above), and folding it as text keeps an
            // unforeseen value visible instead of empty.
            return "x'\(String(describing: value))'"
        case .foreignReference:
            // A reference into another runtime's object graph, whose children
            // are that runtime's business: no field of this config is one, so
            // it folds as opaque text rather than pretending to enumerate it.
            return "x'\(String(describing: value))'"
        @unknown default:
            return "x'\(String(describing: value))'"
        }
    }

    /// Leaves, tagged by type so `1` (an Int) and `"1"` (a String) cannot collide.
    /// `Bool` is matched before `Int` because `true as Any` bridges to `1`.
    /// Nil means "not a leaf", and the caller reflects it instead.
    private static func scalar(_ value: Any) -> String? {
        if let v = value as? Bool { return "b" + (v ? "1" : "0") }
        if let v = value as? Int { return "i\(v)" }
        if let v = value as? Float { return "f\(v.bitPattern)" }
        if let v = value as? Double { return "d\(v.bitPattern)" }
        if let v = value as? String { return "s'\(v)'" }
        return nil
    }

    /// The catalog as text: one line per slot the port can bind.
    static func layoutForm(of catalog: Inkling2WeightCatalog) -> String {
        catalog.slots
            .map { slot in
                slot.key + "|" + slot.ref.name + "|" + slot.ref.dtype + "|"
                    + slot.ref.shape.map(String.init).joined(separator: "x")
            }
            .sorted()
            .joined(separator: "\n")
    }

    // MARK: The validated one

    /// The publication the port's geometry, tensor bindings, dialect literals and
    /// conformance vectors were taken from.
    ///
    /// `deepseek-ai`-style provenance: the hub repository
    /// `thinkingmachines/Inkling-2-Mini`, revision
    /// `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` (and, byte for byte,
    /// `ed40e7da625f594fc9c4990f5f66be24873c22d7`, which is what `refs/main`
    /// names -- see the header). Re-validate by running the published cases in
    /// `Inkling2PublishedConfigTests`, `Inkling2PublishedTensorTests` and
    /// `Inkling2HostForwardTests` against the new bytes, then replacing this
    /// constant with what `Inkling2CheckpointIdentityTests` prints.
    public static let validated = Inkling2CheckpointIdentity(
        // Regenerated after `eosTokenID: Int` became `eosTokenIDs: [Int]`
        // (the checkpoint publishes a scalar, so the DECODED value is the same
        // one-element list): the fingerprint is reflected, so a renamed field
        // moves it even when the checkpoint's bytes do not. Reproduced from the
        // published `config.json` embedded in `Inkling2PublishedConfigTests`
        // with the same canonical-form rule, and the previous constant was
        // reproduced the same way before replacing it -- the two canonical forms
        // differ in exactly that one field.
        configStructure: "7c4be4342cdb2490eb0b01bc62599d10e8e4edab319c4194b87f25dda88bf0ca",
        tensorLayout: "82a23ae29f2d199104da38688fb2d0830d3ec3b7dfe7a7fbb6d9dc2ee2929ae2",
        files: [
            "chat_template.jinja": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
            "config.json": "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
            "hf_quant_config.json": "7c656207d3ce37879c7be209a036b0dde43bf01f78159bff06880b868ed57143",
            "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
        ]
    )

    // MARK: Verdict

    public enum Verdict: Sendable, Equatable {
        /// The graph built from these files is the one the port was checked on.
        case validated
        /// The graph is the same; a publication detail moved (a re-saved
        /// `config.json`, a changed quant group listing). Answers are unchanged,
        /// so this is reported and not refused.
        case republished(changedFiles: [String])
        /// Something the port derives its graph or its prompts from moved.
        case unvalidated(reasons: [String])
    }

    /// Compares this identity with the validated one.
    public func verdict(
        against validated: Inkling2CheckpointIdentity = .validated
    ) -> Verdict {
        var reasons: [String] = []
        if configStructure != validated.configStructure {
            reasons.append(
                "the decoded config differs, so the visit plan, the quant layout or a "
                    + "marker this port hardcodes may not be this model's"
            )
        }
        if tensorLayout != validated.tensorLayout {
            reasons.append(
                "the tensor catalog differs -- a name, dtype or shape the port binds is "
                    + "not the one its bindings were checked on"
            )
        }
        for name in Self.loadBearingFiles where files[name] != validated.files[name] {
            let what = name == "tokenizer.json"
                ? "every token id this port's prompts and markers use"
                : "the template this port's prompt and tool literals were read off"
            reasons.append("\(name) is not the validated file, which decides \(what)")
        }
        if !reasons.isEmpty { return .unvalidated(reasons: reasons) }
        let advisory = Self.advisoryFiles.filter { files[$0] != validated.files[$0] }
        return advisory.isEmpty ? .validated : .republished(changedFiles: advisory)
    }

    /// The refusal a caller throws when the verdict is `.unvalidated`. Nil when
    /// the checkpoint may be served, so a caller cannot refuse without a reason.
    public func refusal(against validated: Inkling2CheckpointIdentity = .validated) -> String? {
        guard case .unvalidated(let reasons) = verdict(against: validated) else { return nil }
        return Self.refusalSentence(reasons: reasons)
    }

    static func refusalSentence(reasons: [String]) -> String {
        "⚠️ Inkling 2 Mini's checkpoint is not the one this port was validated against, "
            + "so the graph it would build is not the graph its tensor bindings and numeric "
            + "rules were checked on: " + reasons.joined(separator: "; ") + ". "
            + "Load the validated checkpoint, or set "
            + "`dynamoe_inkling2_accept_unvalidated_checkpoint` to run it anyway."
    }

    /// What a caller should DO, as one value.
    ///
    /// `CompletionEngine` only reads the verdict through here. The four outcomes
    /// are the whole decision -- serve, serve and report, serve because the
    /// operator overrode the refusal, refuse -- and keeping them in one function
    /// is what makes the branch reachable by a test: the alternative is a
    /// throw buried in a launch path that only a wrong checkpoint could ever
    /// exercise.
    public enum Admission: Sendable, Equatable {
        case serve
        case serveRepublished(changedFiles: [String])
        /// Serving an unvalidated checkpoint because the debug seam is set. The
        /// reasons are carried so the caller can say what it is running.
        case serveUnvalidated(reasons: [String])
        case refuse(String)
    }

    public func admission(
        acceptingUnvalidated: Bool,
        against validated: Inkling2CheckpointIdentity = .validated
    ) -> Admission {
        switch verdict(against: validated) {
        case .validated:
            return .serve
        case .republished(let changed):
            return .serveRepublished(changedFiles: changed)
        case .unvalidated(let reasons):
            guard acceptingUnvalidated else {
                return .refuse(Self.refusalSentence(reasons: reasons))
            }
            return .serveUnvalidated(reasons: reasons)
        }
    }

    /// The line the load log prints, every build, whether or not it passes. It
    /// names both structure digests because a reader checking a new publication
    /// needs the numbers to compare, and `verdict` folds the same values.
    public var diagnosticLine: String {
        func short(_ value: String) -> String { String(value.prefix(12)) }
        let digests = Self.recordedFiles
            .sorted()
            .map { "\($0)=\(short(files[$0] ?? "-"))" }
            .joined(separator: " ")
        return "checkpoint identity: structure \(short(configStructure)) "
            + "layout \(short(tensorLayout)) (\(digests))"
    }
}
