//
//  CloudReasoning.swift
//  DynaMoE
//
//  Per-model reasoning-effort discovery and selection for connected cloud
//  providers. The OpenAI-compatible surface carries the choice as a
//  `reasoning_effort` string, but no provider has to publish which values it
//  accepts: this file holds what a provider's catalog said, what a refusal
//  taught us, what the operator typed, and the fallback table that supplies
//  the rest.
//
//  Deliberately NOT `ThinkingEffort`. That is the engine's two-level enum
//  (ChatModels.swift) and every family template plus the server turn-memory
//  digest is built around its two cases; a provider names values it cannot
//  represent (`max`, `none`, `xhigh`). Inkling 2 took the same road with its
//  own numeric `Inkling2Effort` scale rather than widening the shared enum.
//

import Combine
import Foundation

// MARK: - Vocabulary

/// The app's canonical order for provider effort words, low to high.
///
/// This is the cloud ladder's own order, not a copy of a family's. Two other
/// vocabularies exist and neither is extended here: `OpenAIAdapter`
/// `reasoningEffortVocabulary` is the four values this app's own server
/// accepts on the wire, and `Inkling2Effort.named` is Inkling 2's template
/// map (it gives `xhigh` and `max` the same 0.99, so their relative order
/// there is meaningless and must not be read into a provider's ladder).
nonisolated public enum CloudReasoningVocabulary {
    /// Low to high. `none` is an explicit "off" a provider may accept, which
    /// is why it is a value rather than the absence of the field.
    public static let canonical = [
        "none", "minimal", "low", "medium", "high", "xhigh", "max"
    ]

    /// Trims and lowercases one provider word. The provider's spelling is
    /// kept for display; only comparison is normalized.
    public static func normalized(_ value: String) -> String {
        value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    /// Deduplicated, normalized, known values in canonical order and unknown
    /// ones after them in the order they arrived.
    ///
    /// Unknown values are KEPT: a provider may publish a word this build has
    /// never heard of, and dropping it would silently shrink the ladder it
    /// just told us about. Ordering it last only says we cannot rank it.
    public static func canonicalOrder(_ values: [String]) -> [String] {
        var seen = Set<String>()
        var kept: [String] = []
        for value in values {
            let word = normalized(value)
            guard !word.isEmpty, seen.insert(word).inserted else { continue }
            kept.append(word)
        }
        let known = kept.filter { rank($0) < canonical.count }
        let unknown = kept.filter { rank($0) >= canonical.count }
        return known.sorted { rank($0) < rank($1) } + unknown
    }

    /// The rank of one normalized value, `canonical.count` when unknown.
    public static func rank(_ value: String) -> Int {
        canonical.firstIndex(of: normalized(value)) ?? canonical.count
    }

    /// What the menu and the row call one value. `none` is the provider's
    /// explicit "off", not a missing value, so it reads as Off.
    public static func displayName(for value: String) -> String {
        let word = normalized(value)
        if word == "none" { return "Off" }
        if word.isEmpty { return "Default" }
        return word.prefix(1).uppercased() + String(word.dropFirst())
    }
}

// MARK: - Ladder

/// One model's ladder: the effort values it accepts, in canonical order,
/// plus where that list came from.
nonisolated public struct CloudReasoningLadder: Codable, Equatable, Sendable {
    /// Where the ladder was learned. Persisted, so a newer build may write a
    /// case this one does not know; the decoder answers `.unknown` instead of
    /// failing the whole store.
    public enum Source: String, Codable, Sendable {
        /// The operator typed it in Settings.
        case override
        /// The provider's `/models` payload published it.
        case catalog
        /// One deliberately-refused request named it.
        case probe
        /// The shipped fallback table supplied it.
        case table
        /// Written by a build whose vocabulary this one does not share.
        case unknown
    }

    public let options: [String]
    public let source: Source

    public init(
        options: [String],
        source: Source = .unknown
    ) {
        self.options = CloudReasoningVocabulary.canonicalOrder(options)
        self.source = source
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.options = CloudReasoningVocabulary.canonicalOrder(
            try container.decodeIfPresent([String].self, forKey: .options) ?? []
        )
        let rawSource = try container.decodeIfPresent(String.self, forKey: .source) ?? ""
        self.source = Source(rawValue: rawSource) ?? .unknown
    }
}

// MARK: - Probe

/// What one probe request taught us about a model.
nonisolated public enum CloudReasoningProbeOutcome: Equatable, Sendable {
    /// The refusal named a ladder.
    case ladder([String])
    /// The request was accepted, or refused for a reason that says nothing
    /// about `reasoning_effort`. Unknown, never "any value".
    case noLadder
    /// Authentication, rate limiting or a server fault: stop asking this
    /// provider anything else this pass.
    case stopProbing
}

/// The sentinel-valued request and the refusal parser. Pure, so the parser
/// can be pinned with no network.
nonisolated public enum CloudReasoningProbe {
    /// A value no provider accepts. It has to be unmistakably not a real word,
    /// because a provider that accepts it proves only that it ignores the
    /// field, never which values it honours.
    public static let sentinel = "__dynamoe_probe__"

    /// Whether a body is talking about the field at all. Both spellings:
    /// providers write `reasoning_effort` and "reasoning effort".
    public static func namesReasoningEffortField(_ body: String) -> Bool {
        let lower = body.lowercased()
        return lower.contains("reasoning_effort") || lower.contains("reasoning effort")
    }

    /// The ladder a refusal body names, or nil.
    ///
    /// Only a body that names the field is read, and it must name at least two
    /// values: one token is as likely to be the model name or a stray word as
    /// an option, and inventing a ladder sends values the provider rejects.
    /// Tokens are accepted whether or not this build knows them; ordering
    /// unknown ones is `CloudReasoningVocabulary.canonicalOrder`'s job.
    public static func ladder(fromRefusalBody body: String) -> [String]? {
        let lower = body.lowercased()
        guard namesReasoningEffortField(lower),
              let field = lower.range(of: "reasoning_effort") ?? lower.range(of: "reasoning effort")
        else { return nil }
        let tail = String(lower[field.upperBound...])
        let separators = CharacterSet(charactersIn: ",|/ \n\t\r;:")
            .union(.punctuationCharacters.subtracting(CharacterSet(charactersIn: "-_\"'`")))
        let rawTokens = tail.components(separatedBy: separators)
        let noise: Set<String> = [
            "or", "and", "must", "be", "is", "are", "was", "not", "one", "of",
            "the", "a", "an", "for", "this", "that", "model", "reasoning",
            "effort", "supported", "support", "supports", "valid", "values",
            "value", "allowed", "choices", "choice", "options", "option",
            "invalid", "unsupported", "unknown", "only", "accepts", "accepted",
            "expects", "expected", "parameter", "field", "please", "use", "set",
            "to", "in", "range", "between", "level", "levels", "type"
        ]
        var tokens: [String] = []
        var quoted: Set<String> = []
        var sawSubject = false
        for raw in rawTokens {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            let wasQuoted = trimmed.first.map { "\"'`[]()<>".contains($0) } ?? false
            let word = trimmed.trimmingCharacters(in: CharacterSet(charactersIn: "\"'`[](){}<>"))
            guard word.count >= 2, word.count <= 24,
                  word.first?.isLetter == true,
                  word.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" }),
                  !noise.contains(word),
                  word != sentinel
            else { continue }
            // The FIRST non-noise token after the field name is the value the
            // provider just REJECTED in the shapes that matter ("Invalid value
            // for reasoning_effort: 'turbo'. Supported values are: low, ...").
            // Admitting it because it was quoted offered the offending value as
            // an option, and picking it re-sent what the endpoint had already
            // refused. A quoted UNKNOWN is therefore admitted only from the
            // second value onwards, inside the list the provider names; the cost
            // is that a ladder whose FIRST value this build has never heard of is
            // missed, which is the conservative direction (the probe, the
            // override and Test & Sync's re-probe all still answer).
            let isSubject = !sawSubject
            sawSubject = true
            if wasQuoted && !isSubject { quoted.insert(word) }
            tokens.append(word)
        }
        // At least two KNOWN values must be present before any ladder is
        // believed. Prose after the field name ("reasoning_effort is not
        // supported for deepseek-v4 flash") is otherwise indistinguishable
        // from a list, and an invented ladder sends values a provider rejects.
        // Unknown words are kept only when the provider itself quoted them from
        // the second value onwards, which is how a value this build has not
        // heard of is meant to arrive -- and how the one it just refused is kept
        // out.
        let known = tokens.filter { CloudReasoningVocabulary.rank($0) < CloudReasoningVocabulary.canonical.count }
        guard known.count >= 2 else { return nil }
        let kept = tokens.filter {
            CloudReasoningVocabulary.rank($0) < CloudReasoningVocabulary.canonical.count || quoted.contains($0)
        }
        let ordered = CloudReasoningVocabulary.canonicalOrder(kept)
        return ordered.count >= 2 ? ordered : nil
    }

    /// The probe's own request body: one short user turn, one output token,
    /// non-streaming, carrying the sentinel effort.
    public static func probeBody(model: String) -> Data? {
        let body: [String: Any] = [
            "model": model,
            "messages": [["role": "user", "content": "ok"]],
            "max_tokens": 1,
            "stream": false,
            "reasoning_effort": sentinel
        ]
        return try? JSONSerialization.data(withJSONObject: body, options: [.sortedKeys])
    }
}

// MARK: - Fallback table

/// Ladders this build assumes when nothing better is known.
///
/// A row is a claim, so the table stays small and every entry has to be
/// grounded in something the provider itself documents. Each row is labelled
/// `.table` and Settings says "assumed", so an assumed value is never mistaken
/// for a discovered one.
nonisolated public enum CloudReasoningFallback {
    public struct Row: Sendable {
        public let host: String
        public let modelPattern: String
        public let options: [String]

        public init(host: String, modelPattern: String, options: [String]) {
            self.host = host.lowercased()
            self.modelPattern = modelPattern.lowercased()
            self.options = options
        }
    }

    public static let rows: [Row] = [
        // SubQ's own model line-up names the savant chat models' effort
        // values as low/high/max. Its chat endpoint did not name them in a
        // refusal, so this is the only source until a probe or an override
        // answers.
        Row(host: "api.subq.ai", modelPattern: "subq-savant-*", options: ["low", "high", "max"])
    ]

    public static func ladder(provider: CloudProvider, modelId: String) -> CloudReasoningLadder? {
        let host = provider.openAIBaseURL.host?.lowercased() ?? ""
        let model = modelId.lowercased()
        for row in rows where row.host == host && globMatches(row.modelPattern, model) {
            return CloudReasoningLadder(options: row.options, source: .table)
        }
        return nil
    }

    /// A tiny glob for model-id patterns: `*` matches anything, everything
    /// else is literal. Built as an anchored regular expression from escaped
    /// literals, so a pattern cannot become one by accident.
    static func globMatches(_ pattern: String, _ value: String) -> Bool {
        let escaped = pattern
            .split(separator: "*", omittingEmptySubsequences: false)
            .map { NSRegularExpression.escapedPattern(for: String($0)) }
            .joined(separator: ".*")
        guard let regex = try? NSRegularExpression(pattern: "^" + escaped + "$") else { return false }
        let range = NSRange(value.startIndex..<value.endIndex, in: value)
        return regex.firstMatch(in: value, range: range) != nil
    }
}

// MARK: - Catalog ladders

/// What a provider's `/models` payload says about effort values, keyed by
/// upstream model id.
///
/// One converter for both readers -- the Settings sync and the composer's own
/// discovery -- because a second copy is how two paths start disagreeing about
/// the same payload. A model the catalog is silent about is simply absent from
/// the map, which is how a caller tells "no answer" from "an answer that names
/// no levels".
nonisolated public enum CloudReasoningCatalog {
    public static func ladders(
        from catalog: [CloudModelCatalogEntry]
    ) -> [String: CloudReasoningLadder] {
        var result: [String: CloudReasoningLadder] = [:]
        for entry in catalog {
            let model = entry.id.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !model.isEmpty, let values = entry.reasoningEffortValues else { continue }
            result[model] = CloudReasoningLadder(options: values, source: .catalog)
        }
        return result
    }
}

// MARK: - Policy store

/// What is known about each cloud model's reasoning ladder, and where the
/// answer for a send comes from.
///
/// Three UserDefaults keys per provider, each with its own lifetime:
/// - observed (`_reasoning`): what the catalog or a probe said. Replaced by a
///   sync, cleared when the endpoint changes.
/// - override (`_reasoning_override`): what the operator typed. Kept across
///   re-syncs and re-pointing, like a hand-recorded context window.
/// - refused (`_reasoning_refused`): models whose endpoint refused the field
///   by name. Cleared by Test & Sync or the Settings reset.
///
/// JSON rather than the `model=window` text of `CloudContextPolicy` because a
/// ladder is a list and model ids may contain every separator a text format
/// would need to escape. Single-model writes edit the raw JSON object so an
/// entry this build cannot decode is preserved rather than erased.
nonisolated public enum CloudReasoningPolicy {
    public static func observedKey(for providerId: String) -> String {
        "dynamoe_cloud_\(providerId)_reasoning"
    }

    public static func overrideKey(for providerId: String) -> String {
        "dynamoe_cloud_\(providerId)_reasoning_override"
    }

    public static func refusalKey(for providerId: String) -> String {
        "dynamoe_cloud_\(providerId)_reasoning_refused"
    }

    // MARK: Reads

    /// Every observed ladder for one provider, keyed by upstream model id.
    /// Entries this build cannot decode are skipped here and kept on disk.
    public static func observedLadders(
        forProviderId providerId: String,
        defaults: UserDefaults = .standard
    ) -> [String: CloudReasoningLadder] {
        let raw = rawObject(forKey: observedKey(for: providerId), defaults: defaults)
        var result: [String: CloudReasoningLadder] = [:]
        for (model, value) in raw {
            guard JSONSerialization.isValidJSONObject(value),
                  let data = try? JSONSerialization.data(withJSONObject: value),
                  let ladder = try? JSONDecoder().decode(CloudReasoningLadder.self, from: data)
            else { continue }
            result[model] = ladder
        }
        return result
    }

    /// One model's observed ladder, or nil.
    public static func observedLadder(
        forModelId modelId: String,
        providerId: String,
        defaults: UserDefaults = .standard
    ) -> CloudReasoningLadder? {
        observedLadders(forProviderId: providerId, defaults: defaults)[modelId]
    }

    /// Every operator override for one provider, keyed by upstream model id.
    public static func overrides(
        forProviderId providerId: String,
        defaults: UserDefaults = .standard
    ) -> [String: [String]] {
        let raw = rawObject(forKey: overrideKey(for: providerId), defaults: defaults)
        var result: [String: [String]] = [:]
        for (model, value) in raw {
            let words: [String]
            if let list = value as? [String] {
                words = list
            } else if let text = value as? String {
                words = text.split(whereSeparator: { $0 == "," || $0 == ";" || $0 == "|" })
                    .map(String.init)
            } else {
                continue
            }
            let ordered = CloudReasoningVocabulary.canonicalOrder(words)
            guard !ordered.isEmpty else { continue }
            result[model] = ordered
        }
        return result
    }

    /// Models whose endpoint refused `reasoning_effort` by name.
    public static func refusedModels(
        forProviderId providerId: String,
        defaults: UserDefaults = .standard
    ) -> Set<String> {
        let raw = rawObject(forKey: refusalKey(for: providerId), defaults: defaults)
        return Set(raw.compactMap { model, value in
            (value as? Bool) == true ? model : nil
        })
    }

    /// The ladder a send for this model should use, or nil when nothing is
    /// known and the composer keeps today's behaviour.
    ///
    /// Precedence: operator override, refusal, observed (catalog or probe),
    /// fallback table. A refusal outranks a published ladder because the
    /// provider itself said the field is unwelcome for this model.
    public static func resolve(
        modelId: String,
        provider: CloudProvider,
        defaults: UserDefaults = .standard
    ) -> CloudReasoningLadder? {
        let model = modelId.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !model.isEmpty else { return nil }
        return resolve(
            modelId: model,
            override: overrides(forProviderId: provider.id, defaults: defaults)[model],
            refused: refusedModels(forProviderId: provider.id, defaults: defaults).contains(model),
            observed: observedLadder(
                forModelId: model,
                providerId: provider.id,
                defaults: defaults
            ),
            fallback: CloudReasoningFallback.ladder(provider: provider, modelId: model)
        )
    }

    /// The precedence chain as a pure function of already-read facts, so a view
    /// that has read the three stores once per provider does not re-decode the
    /// same JSON for every row on every keystroke.
    public static func resolve(
        modelId: String,
        override: [String]?,
        refused: Bool,
        observed: CloudReasoningLadder?,
        fallback: CloudReasoningLadder?
    ) -> CloudReasoningLadder? {
        let model = modelId.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !model.isEmpty else { return nil }
        if let override, !override.isEmpty {
            return CloudReasoningLadder(options: override, source: .override)
        }
        // A refusal outranks a published ladder: the provider itself said the
        // field is unwelcome for this model.
        if refused { return nil }
        if let observed { return observed }
        return fallback
    }

    /// The models a Test & Sync pass should probe, in registration order.
    ///
    /// A model is a candidate when nothing is known about it, or when its
    /// endpoint REFUSED the field: `resolve` puts a refusal above a published
    /// ladder, so a model that has both would otherwise never be probed again,
    /// never be learned, and never have its refusal cleared -- the row would
    /// promise that Test & Sync clears it while nothing could. An operator
    /// override outranks both and needs no probe.
    ///
    /// Pure, so the "which models does the sync re-ask about" rule is pinned
    /// without a provider.
    public static func probeCandidates(
        registered: [String],
        observed: [String: CloudReasoningLadder],
        overrides: [String: [String]],
        refused: Set<String>
    ) -> [String] {
        registered.filter { modelId in
            guard overrides[modelId] == nil else { return false }
            return observed[modelId] == nil || refused.contains(modelId)
        }
    }

    // MARK: Writes

    /// Replaces one provider's observed ladders. A sync passes only the models
    /// it just registered, so a retired model loses its ladder with the
    /// registration; overrides are untouched because they are operator facts.
    public static func setObserved(
        _ ladders: [String: CloudReasoningLadder],
        forProviderId providerId: String,
        defaults: UserDefaults = .standard
    ) {
        let cleaned = ladders.filter { !$0.key.isEmpty }
        let key = observedKey(for: providerId)
        guard !cleaned.isEmpty else {
            defaults.removeObject(forKey: key)
            return
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(cleaned),
              data != defaults.data(forKey: key) else { return }
        defaults.set(data, forKey: key)
    }

    /// Stores ONE model's override, leaving every other entry -- including one
    /// this build cannot decode -- exactly as stored. An empty list removes it.
    ///
    /// Returns whether the store now holds the requested value, the same
    /// contract `CloudContextPolicy.setOverride` documents.
    @discardableResult
    public static func setOverride(
        model: String,
        options: [String],
        providerId: String,
        defaults: UserDefaults = .standard
    ) -> Bool {
        let model = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !model.isEmpty else { return false }
        let ordered = CloudReasoningVocabulary.canonicalOrder(options)
        let key = overrideKey(for: providerId)
        var raw = rawObject(forKey: key, defaults: defaults)
        if ordered.isEmpty {
            raw.removeValue(forKey: model)
        } else {
            raw[model] = ordered
        }
        writeRawObject(raw, forKey: key, defaults: defaults)
        if ordered.isEmpty { return raw[model] == nil }
        return (raw[model] as? [String]) == ordered
    }

    /// Remembers that this endpoint refused the field for this model by name.
    /// Returns whether the stored state changed.
    @discardableResult
    public static func recordRefusal(
        model: String,
        providerId: String,
        defaults: UserDefaults = .standard
    ) -> Bool {
        let model = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !model.isEmpty else { return false }
        let key = refusalKey(for: providerId)
        var raw = rawObject(forKey: key, defaults: defaults)
        guard (raw[model] as? Bool) != true else { return false }
        raw[model] = true
        writeRawObject(raw, forKey: key, defaults: defaults)
        return true
    }

    /// Forgets one model's refusal, so a re-probe can answer again.
    @discardableResult
    public static func clearRefusal(
        model: String,
        providerId: String,
        defaults: UserDefaults = .standard
    ) -> Bool {
        let key = refusalKey(for: providerId)
        var raw = rawObject(forKey: key, defaults: defaults)
        guard raw.removeValue(forKey: model) != nil else { return false }
        writeRawObject(raw, forKey: key, defaults: defaults)
        return true
    }

    /// Forgets every refusal for one provider.
    public static func clearRefusals(
        forProviderId providerId: String,
        defaults: UserDefaults = .standard
    ) {
        defaults.removeObject(forKey: refusalKey(for: providerId))
    }

    /// Drops the endpoint-derived reasoning state: observed ladders and
    /// refusals. Overrides survive, like hand-recorded windows: they describe
    /// the MODEL the operator chose, not the server that answered.
    public static func clearEndpointState(
        forProviderId providerId: String,
        defaults: UserDefaults = .standard
    ) {
        defaults.removeObject(forKey: observedKey(for: providerId))
        defaults.removeObject(forKey: refusalKey(for: providerId))
    }

    /// Drops every reasoning key for one provider, override included.
    public static func clearProviderState(
        forProviderId providerId: String,
        defaults: UserDefaults = .standard
    ) {
        clearEndpointState(forProviderId: providerId, defaults: defaults)
        defaults.removeObject(forKey: overrideKey(for: providerId))
    }

    /// Forgets one model's reasoning state from all three stores, leaving every
    /// neighbour -- including entries this build cannot decode -- as stored.
    /// Used when a model is unregistered, so a later re-add starts clean.
    public static func removeModel(
        _ model: String,
        providerId: String,
        defaults: UserDefaults = .standard
    ) {
        let model = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !model.isEmpty else { return }
        for key in [observedKey(for: providerId), overrideKey(for: providerId), refusalKey(for: providerId)] {
            var raw = rawObject(forKey: key, defaults: defaults)
            guard raw.removeValue(forKey: model) != nil else { continue }
            writeRawObject(raw, forKey: key, defaults: defaults)
        }
    }

    // MARK: Raw JSON

    /// The stored object as-is, including entries this build cannot decode.
    private static func rawObject(forKey key: String, defaults: UserDefaults) -> [String: Any] {
        guard let data = defaults.data(forKey: key),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return [:]
        }
        return object
    }

    private static func writeRawObject(
        _ object: [String: Any],
        forKey key: String,
        defaults: UserDefaults
    ) {
        guard !object.isEmpty else {
            defaults.removeObject(forKey: key)
            return
        }
        guard let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]),
              data != defaults.data(forKey: key) else { return }
        defaults.set(data, forKey: key)
    }
}

// MARK: - Change signal

/// One process-wide revision of the reasoning stores, so the composer can
/// CACHE a resolved ladder instead of re-decoding three per-provider JSON blobs
/// on every rendered frame.
///
/// `ContentView.body` re-evaluates on every streamed frame (the speed, token
/// count and off-disk indicators all move per push, throttled to 16 ms), and
/// `resolve` decodes the observed, override and refusal stores to answer for
/// ONE model. A gateway can publish hundreds of models, so that is milliseconds
/// of main-actor work per frame for an answer that changes only when something
/// writes. Reading `revision` is what tells SwiftUI to re-resolve; every write
/// below is paired with a `bump()` at its call site.
///
/// The stores themselves stay nonisolated, because a refusal is recorded from
/// the send path's detached task: that caller awaits this from the main actor
/// rather than making the store main-actor state.
final class CloudReasoningSignal: ObservableObject {
    static let shared = CloudReasoningSignal()

    @Published private(set) var revision: UInt64 = 0

    func bump() {
        revision &+= 1
    }
}

// MARK: - Refusal memory

/// Remembers, per endpoint and model, that `reasoning_effort` was refused by
/// name, so one refused request does not cost every later step of the same run
/// another upload.
///
/// Process lifetime only, like `CloudCacheHintMemory`: the durable record is
/// `CloudReasoningPolicy`'s refusal key, written for the next launch. This
/// latch is what makes the REST of the current turn stop sending the field
/// even though the turn's `CloudChatGenerationParams` was built before the
/// refusal arrived.
nonisolated final class CloudReasoningMemory: @unchecked Sendable {
    static let shared = CloudReasoningMemory()

    private let lock = NSLock()
    private var declined: Set<String> = []

    private func key(endpoint: String, model: String) -> String { "\(endpoint)|\(model)" }

    func acceptsReasoningEffort(endpoint: String, model: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return !declined.contains(key(endpoint: endpoint, model: model))
    }

    func declineReasoningEffort(endpoint: String, model: String) {
        lock.lock()
        declined.insert(key(endpoint: endpoint, model: model))
        lock.unlock()
    }

    /// Forgets one endpoint's refusals. Taking the operator's side is the
    /// point: a latch learned from one bad gateway minute is not a fact about
    /// the server forever.
    func allowReasoningEffort(endpoint: String) {
        lock.lock()
        declined = declined.filter { !$0.hasPrefix(endpoint + "|") }
        lock.unlock()
    }

    func reset() {
        lock.lock()
        declined.removeAll()
        lock.unlock()
    }
}
