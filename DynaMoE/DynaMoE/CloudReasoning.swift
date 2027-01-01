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

    /// Whether a provider word means "reasoning is off".
    ///
    /// Only `none` is canonical, but providers spell the same answer several
    /// ways (`off`, `disabled`), and the composer's pill lights up to mean
    /// "reasoning is on". Recognising one spelling rendered an explicit off as
    /// an enabled control with the word Off in it.
    public static func meansOff(_ value: String) -> Bool {
        ["none", "off", "disabled", "disable", "false"].contains(normalized(value))
    }

    /// What the menu and the row call one value. `none` is the provider's
    /// explicit "off", not a missing value, so it reads as Off.
    public static func displayName(for value: String) -> String {
        let word = normalized(value)
        switch word {
        case "none": return "Off"
        // The one canonical word no simple capitalisation reads: "Xhigh" is
        // not what a provider means by it.
        case "xhigh": return "Extra High"
        case "": return "Default"
        default: return word.prefix(1).uppercased() + String(word.dropFirst())
        }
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
    /// The endpoint refused the FIELD by name without naming a ladder, which is
    /// an answer rather than silence: this model does not take
    /// `reasoning_effort`. Recorded as a refusal, so the composer says "no
    /// reasoning control" and a later pass does not spend the same request
    /// again.
    case refused
    /// The endpoint ACCEPTED the field: it served the sentinel, or answered a
    /// refusal that is about the VALUE the probe sent rather than about the
    /// field (a value-level answer proves the parameter exists). The ladder is
    /// unknown, but a refusal recorded earlier is stale and must be cleared --
    /// which `.noLadder` could not say without also claiming an unrelated
    /// refusal had proven it.
    case accepted
    /// The request was refused for a reason that says nothing about
    /// `reasoning_effort` (a model gate, a malformed body). Unknown, never "any
    /// value", and never evidence about the field.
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

    /// Whether a body is talking about the field at all. Every spelling a
    /// provider has been seen to use: `reasoning_effort`, "reasoning effort",
    /// and the hyphenated/camel forms a JSON-schema validator prints.
    public static func namesReasoningEffortField(_ body: String) -> Bool {
        fieldRange(in: body.lowercased()) != nil
    }

    /// Every spelling of the field name. None is a substring of another, so the
    /// earliest occurrence decides which one a body mentioning two of them is
    /// read from.
    static let fieldSpellings = [
        "reasoning_effort", "reasoning effort", "reasoning-effort", "reasoningeffort"
    ]

    /// The EARLIEST occurrence of any spelling, not the first spelling that
    /// matches: a JSON refusal answers with its message first and the field
    /// name again in `param`, so reading from the later `param` occurrence
    /// found no ladder and recorded a durable refusal for a model whose menu
    /// the message had just named.
    static func fieldRange(in lower: String) -> Range<String.Index>? {
        var earliest: Range<String.Index>?
        for spelling in fieldSpellings {
            guard let found = lower.range(of: spelling) else { continue }
            if earliest.map({ found.lowerBound < $0.lowerBound }) ?? true {
                earliest = found
            }
        }
        return earliest
    }

    /// Phrases that introduce the LIST of accepted values, checked on the words
    /// that follow the subject rather than on the whole body: `"must be one of
    /// 'minimal' or 'max'"` announces its list BEFORE the first value, so its
    /// first value is an option and must survive.
    static let listIntroducingPhrases = [
        "supported values", "supported options", "valid values", "allowed values",
        "accepted values", "available values", "possible values", "values are",
        "options are", "choose from", "must be one of", "should be one of",
        "is one of", "use one of", "here are"
    ]

    /// The bare adjectives. On their own they introduce a list only when MORE
    /// than one value follows, because "supported on this endpoint" written
    /// after a legitimate first value says nothing about that value.
    static let listIntroducingWords = [
        "supported", "supports", "valid", "allowed", "accepted", "acceptable",
        "available", "possible", "choose", "options", "values"
    ]

    static func announcesList(_ tail: String, withValuesFollowing count: Int) -> Bool {
        if listIntroducingPhrases.contains(where: { tail.contains($0) }) { return count >= 1 }
        return count >= 2 && listIntroducingWords.contains(where: { tail.contains($0) })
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
        guard let field = fieldRange(in: lower) else { return nil }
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
            "to", "in", "range", "between", "level", "levels", "type",
            // JSON envelope keys. A raw error body is what this parser is fed,
            // and an envelope names its shape beside the message: without these
            // `{"code":"invalid_request", …}` offered its own housekeeping words
            // as effort values.
            "param", "code", "error", "message", "request", "response", "status"
        ]
        // A provider's own message quotes a value with a single quote or a
        // backtick; a raw JSON body quotes EVERY string the same way, including
        // the envelope's `"type"`/`"code"`. Double quotes therefore do not count
        // as quoting, so `invalid_request_error` is not offered as an effort
        // level. The cost is that an UNKNOWN value the provider wrapped in
        // double quotes is missed, which is the conservative direction: known
        // values never needed the marker, and the probe, the override and Test
        // & Sync's re-probe still answer for the rest.
        var tokens: [String] = []
        var quoted: Set<String> = []
        var subject: String?
        var subjectWasQuoted = false
        var subjectRawIndex = 0
        var afterSubject: [String] = []
        for (index, raw) in rawTokens.enumerated() {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            let wasQuoted = trimmed.first.map { $0 == "'" || $0 == "`" } ?? false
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
            if subject == nil {
                subject = word
                subjectWasQuoted = wasQuoted
                subjectRawIndex = index
            } else {
                afterSubject.append(word)
                if wasQuoted { quoted.insert(word) }
            }
            tokens.append(word)
        }
        // A QUOTED subject is the rejected value when the words after it
        // introduce a list: "Invalid value for reasoning_effort: 'high'.
        // Supported values are: low, medium." used to yield low, medium AND
        // high -- a KNOWN value the endpoint had just refused, so picking it
        // re-sent the failed request. The rule is deliberately narrow: the
        // subject must be quoted and the list must be announced AFTER it.
        if subjectWasQuoted,
           announcesList(
               rawTokens.dropFirst(subjectRawIndex + 1).joined(separator: " "),
               withValuesFollowing: afterSubject.count
           ),
           let subject, tokens.first == subject {
            tokens.removeFirst()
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

    /// Whether a body that names the field is talking about the VALUE it was
    /// sent, rather than about the field itself.
    ///
    /// The probe sends `sentinel`, which no provider accepts, so its own
    /// value-level answer ("Invalid value for reasoning_effort: …") proves the
    /// field EXISTS and says nothing about the values it honours. Recording
    /// that as "this model has no reasoning control" hid a working menu for
    /// good, and the ack path can make the same mistake: the operator's chosen
    /// value can itself be the thing an endpoint objects to, and a durable
    /// model-wide refusal is not what one rejected value means.
    ///
    /// The token-budget spellings are here for the same reason from the other
    /// direction: the probe's deliberately tiny reply budget can be what a
    /// strict endpoint objects to ("max_tokens must be at least 16 when
    /// reasoning_effort is set"), so a body naming another field the request
    /// sent is not a statement that the effort field is unwelcome.
    public static func refusalIsAboutTheValue(_ body: String) -> Bool {
        let lower = body.lowercased()
        if lower.contains(sentinel) { return true }
        if lower.contains("invalid value") { return true }
        // OpenAI-style validators answer `code: "unsupported_value"` with
        // "Unsupported value: 'high' for reasoning_effort. Supported values
        // are: ...". That is a value complaint, NOT a refusal of the field:
        // treating it as a schema refusal latched `reasoning_effort` off and
        // hid the composer's Reasoning menu across relaunches.
        if lower.contains("unsupported value") || lower.contains("unsupported_value") {
            return true
        }
        // "Invalid reasoning_effort" is the same answer with the word ORDER
        // flipped: the parameter is recognised and the value is what it
        // objects to. Checked per spelling so a JSON-schema validator's
        // hyphenated form counts too.
        for spelling in fieldSpellings where lower.contains("invalid " + spelling) {
            return true
        }
        // "'reasoning_effort' does not support 'none'" (or "reasoning_effort
        // does not support none") names the field as the subject and a value
        // as the object: the field exists, that value is refused. By contrast
        // "this model does not support reasoning_effort" has the model as the
        // subject and is a field-level refusal.
        if let range = lower.range(of: "does not support") {
            let before = String(lower[..<range.lowerBound])
            let after = String(lower[range.upperBound...])
            if namesReasoningEffortField(before) {
                let valueFollows = CloudReasoningVocabulary.canonical.contains { value in
                    let pattern = #"\b"# + NSRegularExpression.escapedPattern(for: value) + #"\b"#
                    return after.range(of: pattern, options: .regularExpression) != nil
                }
                if valueFollows { return true }
            }
        }
        return lower.contains("max_tokens")
            || lower.contains("max completion tokens")
            || lower.contains("max_completion_tokens")
    }

    /// Picks a `reasoning_effort` value from `options` for a summarizer pass,
    /// or nil when the ladder offers nothing to send.
    ///
    /// Summarization wants the least reasoning that still writes a faithful
    /// digest: reasoning tokens share `max_tokens` with the summary, and
    /// SubQ documents `low` for short answers and extraction. Preference
    /// order is `low`, then `minimal`, then `medium`, then `high`, then the
    /// first non-`none` option in canonical order (`none` is only used when
    /// it is the ONLY option). Never invents a value outside `options` --
    /// Synthetic's `["low", "medium", "xhigh"]` must never receive `"high"`.
    public static func summarizerEffort(fromOptions options: [String]) -> String? {
        let ordered = CloudReasoningVocabulary.canonicalOrder(options)
        guard !ordered.isEmpty else { return nil }
        for preferred in ["low", "minimal", "medium", "high"] where ordered.contains(preferred) {
            return preferred
        }
        if let nonOff = ordered.first(where: { !CloudReasoningVocabulary.meansOff($0) }) {
            return nonOff
        }
        return ordered.first
    }

    /// Picks a supported replacement when a refusal body (or a known ladder)
    /// names the values the endpoint accepts and `sentValue` is not one of them.
    ///
    /// Prefers `low` (or `minimal`) to keep reasoning cheap, otherwise the
    /// closest non-`none` rung to `sentValue` in canonical rank, otherwise the
    /// first option. Returns nil when `sentValue` is already in `options` (a
    /// refusal that lists the sent value among others is not a value mismatch
    /// switching values can fix) or when `options` is empty.
    public static func replacementEffort(
        in options: [String],
        forRejected sentValue: String?
    ) -> String? {
        let ordered = CloudReasoningVocabulary.canonicalOrder(options)
        guard !ordered.isEmpty else { return nil }
        if let sentValue {
            let normalized = CloudReasoningVocabulary.normalized(sentValue)
            if ordered.contains(normalized) { return nil }
        }
        for preferred in ["low", "minimal"] where ordered.contains(preferred) {
            return preferred
        }
        let nonOff = ordered.filter { !CloudReasoningVocabulary.meansOff($0) }
        let pool = nonOff.isEmpty ? ordered : nonOff
        guard let sentValue else { return pool.first }
        let targetRank = CloudReasoningVocabulary.rank(sentValue)
        return pool.min { lhs, rhs in
            let dl = abs(CloudReasoningVocabulary.rank(lhs) - targetRank)
            let dr = abs(CloudReasoningVocabulary.rank(rhs) - targetRank)
            return dl != dr ? dl < dr : CloudReasoningVocabulary.rank(lhs) < CloudReasoningVocabulary.rank(rhs)
        }
    }

    /// The accepted effort values a refusal body names, for RETRYING a
    /// rejected `reasoning_effort` value with a supported one.
    ///
    /// Distinct from `ladder(fromRefusalBody:)` (which builds a composer menu
    /// and therefore demands two known values and reads forward from the
    /// field name): a retry can use a single named supported value, a list
    /// that appears BEFORE `param: "reasoning_effort"` in a JSON envelope, or
    /// a template message like `Unexpected reasoning effort high. Supported
    /// types are xhigh (default), medium, and low.` where the rejected value
    /// is unquoted. Returns nil when the body names no accepted values.
    public static func acceptedEfforts(fromRefusalBody body: String) -> [String]? {
        let lower = body.lowercased()
        let messageText: String
        if let data = body.data(using: .utf8),
           let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            if let error = object["error"] as? [String: Any],
               let message = error["message"] as? String {
                messageText = message.lowercased()
            } else if let message = object["message"] as? String {
                messageText = message.lowercased()
            } else if let error = object["error"] as? String {
                messageText = error.lowercased()
            } else {
                messageText = lower
            }
        } else {
            messageText = lower
        }

        let listMarkers = [
            "supported values are", "supported values", "valid values are", "valid values",
            "allowed values are", "allowed values", "accepted values are", "accepted values",
            "supported types are", "supported types", "must be one of", "should be one of",
            "choose from", "one of"
        ]
        var candidates: [String] = []
        for marker in listMarkers {
            guard let range = messageText.range(of: marker) else { continue }
            let tail = String(messageText[range.upperBound...])
            let listPart: String
            if let stop = tail.firstIndex(where: { $0 == "." || $0 == ";" }) {
                listPart = String(tail[..<stop])
            } else {
                listPart = tail
            }
            let separators = CharacterSet(charactersIn: ",|/ \n\t\r;:")
                .union(.punctuationCharacters.subtracting(CharacterSet(charactersIn: "-_")))
            let words = listPart.components(separatedBy: separators).map {
                $0.trimmingCharacters(in: CharacterSet(charactersIn: " \t\n\r\"'`[](){}<>"))
            }
            let known = CloudReasoningVocabulary.canonicalOrder(words.filter {
                CloudReasoningVocabulary.canonical.contains($0)
            })
            if !known.isEmpty {
                candidates = known
                break
            }
        }
        if candidates.isEmpty, let parsed = ladder(fromRefusalBody: body) {
            candidates = parsed
        }
        guard !candidates.isEmpty else { return nil }

        // Never offer back the exact value the refusal just rejected.
        var rejected: String?
        let rejectedPatterns = [
            #"(?:invalid|unsupported)\s+value\s*:?\s*['"`]?([a-z][a-z0-9_-]*)"#,
            #"reasoning[_ -]?effort['"`]?\s*:?\s+['"`]?([a-z][a-z0-9_-]*)"#
        ]
        for pattern in rejectedPatterns {
            guard let regex = try? NSRegularExpression(pattern: pattern),
                  let match = regex.firstMatch(
                      in: messageText,
                      range: NSRange(messageText.startIndex..<messageText.endIndex, in: messageText)
                  ),
                  match.numberOfRanges > 1,
                  let wordRange = Range(match.range(at: 1), in: messageText)
            else { continue }
            let word = String(messageText[wordRange])
            if CloudReasoningVocabulary.canonical.contains(word) {
                rejected = word
                break
            }
        }
        if let rejected {
            let filtered = candidates.filter { $0 != rejected }
            if !filtered.isEmpty { candidates = filtered }
        }
        return candidates.isEmpty ? nil : candidates
    }

    /// The probe's own request body: one short user turn, one output token,
    /// non-streaming, carrying the sentinel effort.
    ///
    /// `max_tokens` is the older spelling and is what every OpenAI-compatible
    /// gateway this app talks to accepts. A newer reasoning model that rejects
    /// it in favour of `max_completion_tokens` therefore answers a 400 that does
    /// not name `reasoning_effort`, which reads as `.noLadder` -- the menu stays
    /// on Default and nothing is recorded, so the cost of the gap is the
    /// discovery it prevents and never a wrong answer. Sending BOTH spellings is
    /// not the workaround (a strict validator refuses the pair), and neither is
    /// switching to the newer one (the crypto-style gateways this probe exists
    /// for do not know it), so a fix has to be a second probe attempt keyed on a
    /// 400 that names `max_completion_tokens`.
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

// MARK: - Resolution

/// What the composer knows about ONE model's reasoning control.
///
/// Three states rather than an optional ladder, because "nothing discovered
/// yet" and "this model has no reasoning control" are DIFFERENT answers that
/// both used to arrive as an empty list: a catalog publishing `reasoning: false`
/// and an endpoint that refused the field by name are definite, so offering
/// "Configure in Settings…" for them was advice that could never change the
/// answer.
nonisolated public enum CloudReasoningChoices: Equatable, Sendable {
    /// Nothing is known yet. The menu keeps Default and points at Settings,
    /// where the ladder is discovered or typed.
    case unknown
    /// The model has no reasoning control: its catalog said so, or the endpoint
    /// refused `reasoning_effort` by name.
    case noControl
    /// The values this model accepts.
    case ladder(CloudReasoningLadder)

    /// The ladder a SEND should use, or nil when the field must be omitted.
    public var ladder: CloudReasoningLadder? {
        guard case .ladder(let ladder) = self else { return nil }
        return ladder
    }

    public var options: [String] { ladder?.options ?? [] }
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
    ///
    /// One decode for the whole blob, with the per-entry pass kept as the
    /// fallback for the case it exists for: a gateway can publish hundreds of
    /// models, and re-serializing and re-decoding each entry separately is
    /// hundreds of JSON round trips per resolve.
    public static func observedLadders(
        forProviderId providerId: String,
        defaults: UserDefaults = .standard
    ) -> [String: CloudReasoningLadder] {
        let key = observedKey(for: providerId)
        if let data = defaults.data(forKey: key),
           let decoded = try? JSONDecoder().decode([String: CloudReasoningLadder].self, from: data) {
            return decoded
        }
        let raw = rawObject(forKey: key, defaults: defaults)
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

    /// What the override EDITOR needs from the raw store, in one read: the
    /// text each model's entry should show, and which entries this build
    /// cannot decode.
    ///
    /// `overrides(forProviderId:)` is the SEND path's view and drops what it
    /// cannot read. An editor that showed only that view rendered an entry
    /// written by a newer build as an EMPTY field, and the next Save --
    /// resolving "nothing stored" from that empty field -- deleted it. The
    /// context-window editor already splits these views (`rawOverrides`); this
    /// is the reasoning half of the same invariant.
    public struct OverrideEditor: Sendable {
        public var texts: [String: String] = [:]
        public var unreadable: Set<String> = []
    }

    /// The editor's whole-provider read. One JSON parse per provider per body
    /// pass, because the Settings pane re-evaluates on every keystroke.
    public static func overrideEditor(
        forProviderId providerId: String,
        defaults: UserDefaults = .standard
    ) -> OverrideEditor {
        let raw = rawObject(forKey: overrideKey(for: providerId), defaults: defaults)
        var editor = OverrideEditor()
        for (model, value) in raw {
            if let list = value as? [String] {
                editor.texts[model] = list.joined(separator: ", ")
            } else if let text = value as? String {
                editor.texts[model] = text
            } else {
                // Visible rather than absent, so an untouched Save cannot read
                // the field as "clear it"; Save refuses an entry it cannot
                // rewrite unless the operator types a replacement.
                editor.unreadable.insert(model)
                if JSONSerialization.isValidJSONObject(value),
                   let data = try? JSONSerialization.data(withJSONObject: value, options: [.sortedKeys]),
                   let text = String(data: data, encoding: .utf8) {
                    editor.texts[model] = text
                }
            }
        }
        return editor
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
        resolveChoices(modelId: modelId, provider: provider, defaults: defaults).ladder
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
        resolveChoices(
            modelId: modelId,
            override: override,
            refused: refused,
            observed: observed,
            fallback: fallback
        ).ladder
    }

    /// The same answer with "definitely nothing to choose" kept apart from
    /// "nothing discovered", which is what the composer needs to stop offering
    /// a Settings shortcut for a model that is fixed.
    public static func resolveChoices(
        modelId: String,
        provider: CloudProvider,
        defaults: UserDefaults = .standard
    ) -> CloudReasoningChoices {
        let model = modelId.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !model.isEmpty else { return .unknown }
        return resolveChoices(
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

    public static func resolveChoices(
        modelId: String,
        override: [String]?,
        refused: Bool,
        observed: CloudReasoningLadder?,
        fallback: CloudReasoningLadder?
    ) -> CloudReasoningChoices {
        let model = modelId.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !model.isEmpty else { return .unknown }
        if let override, !override.isEmpty {
            return .ladder(CloudReasoningLadder(options: override, source: .override))
        }
        // A refusal outranks a published ladder: the provider itself said the
        // field is unwelcome for this model.
        if refused { return .noControl }
        // An observed ladder with no options is the catalog's own "no control",
        // not silence -- which is why it is a state rather than an empty list.
        if let observed {
            return observed.options.isEmpty ? .noControl : .ladder(observed)
        }
        if let fallback {
            return fallback.options.isEmpty ? .noControl : .ladder(fallback)
        }
        return .unknown
    }

    /// The stored effort a send or a menu should use: the value only when the
    /// ladder still offers it, nil otherwise.
    ///
    /// One rule for both readers, because a conversation written before its
    /// provider changed vocabulary must send nothing rather than a word the
    /// endpoint rejects -- and the menu must show Default rather than a
    /// selection the wire would drop.
    public static func offeredEffort(
        _ stored: String?,
        ladder: CloudReasoningLadder?
    ) -> String? {
        guard let stored, ladder?.options.contains(stored) == true else { return nil }
        return stored
    }

    /// The `reasoning_effort` a summarizer pass should send, chosen from the
    /// model's resolved choices rather than a fixed literal.
    ///
    /// `.noControl` (a durable refusal in `refusedModels` that the process-local
    /// `CloudReasoningMemory` latch does not know about after a relaunch, or a
    /// catalog `reasoning: false`) and `.unknown` (no ladder published or
    /// learned) both omit the field (`nil`). A known ladder picks a value it
    /// actually offers via `CloudReasoningProbe.summarizerEffort(fromOptions:)`
    /// -- `low` when offered, never `"high"` on a ladder like Synthetic's
    /// `["low", "medium", "xhigh"]` that does not contain `"high"`.
    public static func summarizerReasoningEffort(
        for choices: CloudReasoningChoices
    ) -> String? {
        switch choices {
        case .noControl, .unknown:
            return nil
        case .ladder(let ladder):
            return CloudReasoningProbe.summarizerEffort(fromOptions: ladder.options)
        }
    }

    /// Store-backed form of `summarizerReasoningEffort(for:)`: reads the same
    /// `CloudReasoningPolicy.resolveChoices` precedence chain the composer uses.
    public static func summarizerReasoningEffort(
        modelId: String,
        provider: CloudProvider,
        defaults: UserDefaults = .standard
    ) -> String? {
        summarizerReasoningEffort(
            for: resolveChoices(modelId: modelId, provider: provider, defaults: defaults)
        )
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

    /// Applies one probe's answer to the durable stores AND the process latch,
    /// so both callers (the composer's discovery and Test & Sync) cannot drift
    /// about what an outcome means. Returns whether anything durable changed,
    /// which is what decides a signal bump.
    ///
    /// `.accepted` is the half `.noLadder` could not express: a field the
    /// endpoint took makes a recorded refusal STALE, so it is cleared here.
    /// `.refused` is the only outcome that writes one.
    ///
    /// The process latch is released for the model the probe answered for, not
    /// for the endpoint. A ladder proves what THAT model accepts; a neighbour
    /// whose withdrawal is still backed by its own durable refusal has not been
    /// re-armed, and releasing it would teach the send path the same 400 twice.
    @discardableResult
    static func applyProbeOutcome(
        _ outcome: CloudReasoningProbeOutcome,
        model: String,
        providerId: String,
        endpoint: String,
        memory: CloudReasoningMemory = .shared,
        defaults: UserDefaults = .standard
    ) -> Bool {
        let model = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !model.isEmpty else { return false }
        switch outcome {
        case .ladder(let options):
            let merged = mergeObserved(
                [model: CloudReasoningLadder(options: options, source: .probe)],
                forProviderId: providerId,
                defaults: defaults
            )
            let cleared = clearRefusal(model: model, providerId: providerId, defaults: defaults)
            memory.allowReasoningEffort(endpoint: endpoint, model: model)
            return merged || cleared
        case .refused:
            let recorded = recordRefusal(model: model, providerId: providerId, defaults: defaults)
            memory.declineReasoningEffort(endpoint: endpoint, model: model)
            return recorded
        case .accepted:
            let cleared = clearRefusal(model: model, providerId: providerId, defaults: defaults)
            memory.allowReasoningEffort(endpoint: endpoint, model: model)
            return cleared
        case .noLadder, .stopProbing:
            return false
        }
    }

    // MARK: Writes

    /// Serializes every read-modify-write of the three stores.
    ///
    /// The send path records a refusal from its own detached task while
    /// Settings clears or rewrites the same key on the main actor, and both are
    /// read-modify-write sequences over ONE JSON object. `UserDefaults` is
    /// thread-safe per call, which is exactly what made a lost update possible:
    /// two callers could read the same map and the later write silently
    /// dropped the other's model. Every mutation below takes this lock, and
    /// the merge functions do their read INSIDE it.
    private static let storeLock = NSLock()

    /// Replaces one provider's observed ladders. A sync passes only the models
    /// it just registered, so a retired model loses its ladder with the
    /// registration; overrides are untouched because they are operator facts.
    public static func setObserved(
        _ ladders: [String: CloudReasoningLadder],
        forProviderId providerId: String,
        defaults: UserDefaults = .standard
    ) {
        storeLock.lock()
        defer { storeLock.unlock() }
        writeObserved(ladders, forProviderId: providerId, defaults: defaults)
    }

    /// Merges the models ONE pass learned about into the observed store,
    /// leaving every other entry exactly as stored. The read and the write are
    /// one locked operation, so a ladder another pass wrote while this one was
    /// awaiting its probe cannot be lost.
    ///
    /// Returns whether the store changed.
    @discardableResult
    public static func mergeObserved(
        _ ladders: [String: CloudReasoningLadder],
        forProviderId providerId: String,
        defaults: UserDefaults = .standard
    ) -> Bool {
        storeLock.lock()
        defer { storeLock.unlock() }
        var observed = observedLadders(forProviderId: providerId, defaults: defaults)
        var changed = false
        mergeObservedLocked(ladders, into: &observed, changed: &changed)
        guard changed else { return false }
        writeObserved(observed, forProviderId: providerId, defaults: defaults)
        return true
    }

    /// The models a Test & Sync pass must REMOVE from the observed store, split
    /// by how sure the pass can be: a retired model is gone whatever its
    /// source, while a ladder the provider stopped publishing is withdrawn only
    /// while the store still says the CATALOG supplied it.
    ///
    /// The split is a concurrency rule, not tidiness. The pass derives the
    /// silent set from a pre-probe SNAPSHOT and writes after up to forty
    /// probes; the composer's own discovery can answer for one of those models
    /// meanwhile (a catalog refresh withdraws the silent entry, then a probe
    /// records a `.probe` ladder). Re-checking the source under the store lock
    /// is what keeps that newer answer from being withdrawn by a snapshot that
    /// predates it.
    ///
    /// Pure, so the three-way rule (retired, silent, untouched) is pinned
    /// without a provider.
    public struct SyncWithdrawals: Sendable {
        public var retired: Set<String> = []
        public var silentCatalog: Set<String> = []
    }

    public static func syncWithdrawals(
        previous: [String: CloudReasoningLadder],
        published: [String: CloudReasoningLadder],
        registered: Set<String>
    ) -> SyncWithdrawals {
        var result = SyncWithdrawals()
        result.retired = Set(previous.keys).subtracting(registered)
        for model in registered where published[model] == nil {
            if previous[model]?.source == .catalog {
                result.silentCatalog.insert(model)
            }
        }
        return result
    }

    /// Applies one catalog read to the observed store: the ladders the
    /// provider publishes are written, and a CATALOG-sourced ladder the
    /// provider has stopped publishing for a model it still lists is
    /// WITHDRAWN. A probe's answer and the operator's override are left alone.
    ///
    /// A refresh could previously only add or overwrite, so a ladder a provider
    /// stopped publishing was served forever. Returns whether the store changed.
    @discardableResult
    public static func mergeCatalogObservations(
        _ ladders: [String: CloudReasoningLadder],
        withdrawingFor silentModels: Set<String>,
        forProviderId providerId: String,
        defaults: UserDefaults = .standard
    ) -> Bool {
        storeLock.lock()
        defer { storeLock.unlock() }
        var observed = observedLadders(forProviderId: providerId, defaults: defaults)
        var changed = false
        for model in silentModels where observed[model]?.source == .catalog {
            observed.removeValue(forKey: model)
            changed = true
        }
        mergeObservedLocked(ladders, into: &observed, changed: &changed)
        guard changed else { return false }
        writeObserved(observed, forProviderId: providerId, defaults: defaults)
        return true
    }

    /// A SYNC's whole-map write: the models this pass answered for are
    /// written, every model named in `withdrawals` is removed, and every other
    /// entry is left exactly as stored.
    ///
    /// This is a merge with a withdrawal list rather than a bare replace for
    /// one reason: Test & Sync reads the store, awaits up to forty probes,
    /// and then writes. A ladder the composer's own discovery stored during
    /// those awaits belongs to a model this pass was not told about, so a bare
    /// replace silently erased it (and writing the pass's pre-probe SNAPSHOT
    /// back overwrote it just the same). The withdrawals are named -- retired
    /// models and the catalog entries `syncWithdrawals` derives -- so they
    /// cannot also take a neighbour.
    ///
    /// Returns whether the store changed.
    @discardableResult
    public static func replaceObserved(
        _ ladders: [String: CloudReasoningLadder],
        withdrawing withdrawals: SyncWithdrawals,
        forProviderId providerId: String,
        defaults: UserDefaults = .standard
    ) -> Bool {
        storeLock.lock()
        defer { storeLock.unlock() }
        var observed = observedLadders(forProviderId: providerId, defaults: defaults)
        var changed = false
        for model in withdrawals.retired where observed.removeValue(forKey: model) != nil {
            changed = true
        }
        // Only while the CURRENT store still says the catalog supplied it: a
        // probe recorded during this pass is the newer answer.
        for model in withdrawals.silentCatalog where observed[model]?.source == .catalog {
            observed.removeValue(forKey: model)
            changed = true
        }
        mergeObservedLocked(ladders, into: &observed, changed: &changed)
        guard changed else { return false }
        writeObserved(observed, forProviderId: providerId, defaults: defaults)
        return true
    }

    /// The shared merge body. Assumes `storeLock` is held.
    private static func mergeObservedLocked(
        _ ladders: [String: CloudReasoningLadder],
        into observed: inout [String: CloudReasoningLadder],
        changed: inout Bool
    ) {
        for (model, ladder) in ladders where !model.isEmpty && observed[model] != ladder {
            observed[model] = ladder
            changed = true
        }
    }

    /// Encodes and stores the observed map. Assumes `storeLock` is held.
    private static func writeObserved(
        _ ladders: [String: CloudReasoningLadder],
        forProviderId providerId: String,
        defaults: UserDefaults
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
        return mutateObject(forKey: key, defaults: defaults) { raw in
            if ordered.isEmpty {
                raw.removeValue(forKey: model)
            } else {
                raw[model] = ordered
            }
            if ordered.isEmpty { return raw[model] == nil }
            return (raw[model] as? [String]) == ordered
        }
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
        return mutateObject(forKey: key, defaults: defaults) { raw in
            guard (raw[model] as? Bool) != true else { return false }
            raw[model] = true
            return true
        }
    }

    /// Forgets one model's refusal, so a re-probe can answer again.
    @discardableResult
    public static func clearRefusal(
        model: String,
        providerId: String,
        defaults: UserDefaults = .standard
    ) -> Bool {
        let key = refusalKey(for: providerId)
        return mutateObject(forKey: key, defaults: defaults) { raw in
            raw.removeValue(forKey: model) != nil
        }
    }

    /// Forgets every refusal for one provider.
    public static func clearRefusals(
        forProviderId providerId: String,
        defaults: UserDefaults = .standard
    ) {
        storeLock.lock()
        defer { storeLock.unlock() }
        defaults.removeObject(forKey: refusalKey(for: providerId))
    }

    /// Drops the endpoint-derived reasoning state: observed ladders and
    /// refusals. Overrides survive, like hand-recorded windows: they describe
    /// the MODEL the operator chose, not the server that answered.
    public static func clearEndpointState(
        forProviderId providerId: String,
        defaults: UserDefaults = .standard
    ) {
        storeLock.lock()
        defer { storeLock.unlock() }
        defaults.removeObject(forKey: observedKey(for: providerId))
        defaults.removeObject(forKey: refusalKey(for: providerId))
    }

    /// Drops every reasoning key for one provider, override included.
    public static func clearProviderState(
        forProviderId providerId: String,
        defaults: UserDefaults = .standard
    ) {
        // One lock for the pair, and no nested `clearEndpointState`: NSLock is
        // not recursive, so delegating while holding it would deadlock.
        storeLock.lock()
        defer { storeLock.unlock() }
        defaults.removeObject(forKey: observedKey(for: providerId))
        defaults.removeObject(forKey: refusalKey(for: providerId))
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
        storeLock.lock()
        defer { storeLock.unlock() }
        for key in [observedKey(for: providerId), overrideKey(for: providerId), refusalKey(for: providerId)] {
            var raw = rawObject(forKey: key, defaults: defaults)
            guard raw.removeValue(forKey: model) != nil else { continue }
            writeRawObject(raw, forKey: key, defaults: defaults)
        }
    }

    /// Runs one read-modify-write against a raw JSON object while the store
    /// lock is held.
    private static func mutateObject<T>(
        forKey key: String,
        defaults: UserDefaults,
        _ body: (inout [String: Any]) -> T
    ) -> T {
        storeLock.lock()
        defer { storeLock.unlock() }
        var raw = rawObject(forKey: key, defaults: defaults)
        let result = body(&raw)
        writeRawObject(raw, forKey: key, defaults: defaults)
        return result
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

    /// Forgets ONE endpoint's refusal for ONE model. A model that was
    /// unregistered, or whose durable record was cleared, must not be served
    /// the old latch when it comes back inside the same process.
    func allowReasoningEffort(endpoint: String, model: String) {
        lock.lock()
        declined.remove(key(endpoint: endpoint, model: model))
        lock.unlock()
    }

    func reset() {
        lock.lock()
        declined.removeAll()
        lock.unlock()
    }
}
