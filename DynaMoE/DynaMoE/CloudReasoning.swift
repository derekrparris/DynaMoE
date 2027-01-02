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
    /// and the hyphenated/camel forms a JSON-schema validator prints. JSON
    /// envelopes that name the field only in `error.param` or Pydantic's
    /// `detail[].loc` count too.
    public static func namesReasoningEffortField(_ body: String) -> Bool {
        if let envelope = reasoningEnvelope(from: body) {
            if envelope.detailExcludesField { return false }
            if envelope.locations.contains(where: { fieldRange(in: $0.lowercased()) != nil }) {
                return true
            }
            if envelope.scopedToDetailItems { return true }
            // JSON envelope without `detail[]`: read `message` (not raw JSON
            // keys or sibling `param` strings that were already extracted).
            return fieldRange(in: envelope.message.lowercased()) != nil
        }
        return fieldRange(in: body.lowercased()) != nil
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

    /// The human-readable parts of an error body, separated from JSON
    /// housekeeping (`param`, `code`, `loc`, `type`) so parsers never read
    /// envelope keys or `reasoning_effort.int` trailers as effort values.
    struct ErrorEnvelope {
        var message: String
        var code: String?
        var locations: [String]
        var inputs: [String]
        /// True when `detail[]` items were present and none named
        /// `reasoning_effort` (all named other fields).
        var detailExcludesField: Bool = false
        /// True when `detail[]` items named `reasoning_effort` and were used
        /// without merging top-level envelope fields.
        var scopedToDetailItems: Bool = false
    }

    /// Generic envelope parse (all `detail[]` items merged, `code` = first
    /// code/type). Used by callers that read a specific field's clause out of
    /// `message` (such as sampling recovery) and by
    /// `reasoningEnvelope(from:)` as the non-`detail` fallback.
    static func errorEnvelope(from body: String) -> ErrorEnvelope? {
        guard let data = body.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }
        var messages: [String] = []
        var codes: [String] = []
        var locations: [String] = []
        var inputs: [String] = []
        if let error = object["error"] as? [String: Any] {
            if let message = error["message"] as? String { messages.append(message) }
            if let code = error["code"] as? String { codes.append(code.lowercased()) }
            if let param = error["param"] as? String { locations.append(param) }
        } else if let error = object["error"] as? String {
            messages.append(error)
        }
        if let message = object["message"] as? String { messages.append(message) }
        if let code = object["code"] as? String { codes.append(code.lowercased()) }
        if let param = object["param"] as? String { locations.append(param) }
        if let detail = object["detail"] as? [[String: Any]] {
            for item in detail {
                if let msg = item["msg"] as? String { messages.append(msg) }
                if let type = item["type"] as? String { codes.append(type.lowercased()) }
                if let loc = item["loc"] as? [Any] {
                    locations.append(loc.map { String(describing: $0) }.joined(separator: "."))
                } else if let loc = item["loc"] as? String {
                    locations.append(loc)
                }
                if let input = item["input"] as? String { inputs.append(input.lowercased()) }
            }
        } else if let detail = object["detail"] as? String {
            messages.append(detail)
        }
        guard !messages.isEmpty || !locations.isEmpty || !codes.isEmpty else { return nil }
        return ErrorEnvelope(
            message: messages.joined(separator: "; "),
            code: codes.first,
            locations: locations,
            inputs: inputs
        )
    }

    /// Known request-field names that can appear in `detail[].loc` or `param`.
    private static let otherKnownFieldNames = [
        "max_tokens", "max_completion_tokens", "temperature", "top_p",
        "top_k", "presence_penalty", "frequency_penalty", "prompt_cache_key",
        "stream", "stream_options", "messages", "model", "tools", "tool_choice",
        "response_format", "stop", "n", "user", "seed", "logprobs", "logit_bias",
        "parallel_tool_calls", "enable_thinking", "thinking"
    ]

    private static func locationNamesOtherField(_ loc: String) -> Bool {
        let l = loc.lowercased()
        guard !l.isEmpty, fieldRange(in: l) == nil else { return false }
        let parts = l.split(separator: ".").map(String.init)
        let fieldPart = parts.first(where: {
            $0 != "body" && $0 != "query" && $0 != "header" && $0 != "path"
        }) ?? l
        return otherKnownFieldNames.contains {
            fieldPart == $0 || fieldPart.hasPrefix($0 + ".") || fieldPart.hasPrefix($0 + "[")
        }
    }

    /// Envelope scoped to `reasoning_effort`: when Pydantic `detail[]` items
    /// name `reasoning_effort` in `loc`, ONLY those items contribute `msg`,
    /// `type`, `loc`, and `input` (top-level `message`/`code` are not merged
    /// in). When `detail[]` items name only other fields, returns an envelope
    /// with `detailExcludesField = true` so reasoning parsers ignore sibling
    /// errors entirely. Items with no field-identifying `loc` are kept only
    /// when no item names `reasoning_effort` and they do not name another known
    /// field.
    static func reasoningEnvelope(from body: String) -> ErrorEnvelope? {
        guard let data = body.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }

        if let detail = object["detail"] as? [[String: Any]], !detail.isEmpty {
            func locString(_ item: [String: Any]) -> String? {
                if let loc = item["loc"] as? [Any] {
                    return loc.map { String(describing: $0) }.joined(separator: ".")
                }
                return item["loc"] as? String
            }
            let namingField = detail.filter { item in
                guard let loc = locString(item) else { return false }
                return fieldRange(in: loc.lowercased()) != nil
            }
            let selected: [[String: Any]]
            if !namingField.isEmpty {
                selected = namingField
            } else {
                selected = detail.filter { item in
                    guard let loc = locString(item) else { return true }
                    return !locationNamesOtherField(loc)
                }
            }
            if selected.isEmpty {
                return ErrorEnvelope(
                    message: "",
                    code: nil,
                    locations: [],
                    inputs: [],
                    detailExcludesField: true,
                    scopedToDetailItems: false
                )
            }
            var messages: [String] = []
            var codes: [String] = []
            var locations: [String] = []
            var inputs: [String] = []
            for item in selected {
                if let msg = item["msg"] as? String { messages.append(msg) }
                if let type = item["type"] as? String { codes.append(type.lowercased()) }
                if let loc = locString(item) { locations.append(loc) }
                if let input = item["input"] as? String {
                    inputs.append(input.lowercased())
                }
            }
            return ErrorEnvelope(
                message: messages.joined(separator: "; "),
                code: codes.first,
                locations: locations,
                inputs: inputs,
                detailExcludesField: false,
                scopedToDetailItems: !namingField.isEmpty
            )
        }
        return errorEnvelope(from: body)
    }

    /// The text generic refusal parsers read: JSON message strings when the
    /// body is a JSON envelope, otherwise the body itself.
    static func messageText(from body: String) -> String {
        if let envelope = errorEnvelope(from: body), !envelope.message.isEmpty {
            return envelope.message.lowercased()
        }
        return body.lowercased()
    }

    /// The message text `reasoning_effort` refusal parsers read: scoped to
    /// `reasoning_effort`'s `detail[]` items when `detail[]` is present, and
    /// empty when `detail[]` names only other fields.
    static func reasoningMessageText(from body: String) -> String {
        if let envelope = reasoningEnvelope(from: body) {
            if envelope.detailExcludesField { return "" }
            if !envelope.message.isEmpty {
                return envelope.message.lowercased()
            }
            if envelope.scopedToDetailItems || !envelope.locations.isEmpty {
                return envelope.locations.joined(separator: "; ").lowercased()
            }
        }
        return body.lowercased()
    }

    /// Words that are never effort values even when they appear inside a list
    /// segment (type names from Pydantic union errors, field spellings, JSON
    /// keys, and prose connectives).
    static let nonEffortTokens: Set<String> = [
        "or", "and", "must", "be", "is", "are", "was", "not", "one", "of",
        "the", "a", "an", "for", "this", "that", "model", "reasoning",
        "effort", "supported", "support", "supports", "valid", "values",
        "value", "allowed", "allow", "allows", "choices", "choice", "options",
        "option", "invalid", "unsupported", "unknown", "only", "accepts",
        "accept", "accepted", "expects", "expected", "parameter", "param",
        "field", "please", "use", "set", "to", "in", "range", "between",
        "level", "levels", "type", "types", "code", "error", "message",
        "request", "response", "status", "literal", "int", "integer", "bool",
        "boolean", "string", "str", "float", "number", "input", "should",
        "input_value", "default", "with", "on", "at", "by", "as", "from",
        "into", "than", "less", "greater", "equal", "permitted", "enable",
        "enabled", "disable", "disabled", "thinking", "least", "most",
        "does", "do", "did", "cannot", "may", "might", "would", "could",
        "got", "received", "instead", "rather", "which", "following",
        "either", "both", "these", "those", "such", "nor", "but", "no",
        "neither", "models", "endpoint", "endpoints", "all", "any", "choose", "chose"
    ]

    static func isExcludedToken(_ word: String) -> Bool {
        word.isEmpty
            || word == sentinel
            || nonEffortTokens.contains(word)
            || fieldSpellings.contains(word)
            || word.hasPrefix("reasoning_effort")
            || word.hasPrefix("reasoning-effort")
            || word == "reasoning_level"
            || word == "reasoning-level"
    }

    /// Boundaries that end an announced list: sentence/segment punctuation,
    /// a validator trailer (`field:`, `value:`, `input_value:`, `param`, `code`),
    /// or a rejection trailer naming what was REFUSED (`got 'high'`,
    /// `received high`, `not high`, `instead of 'high'`, `rather than 'high'`,
    /// `(got 'high')`, `, which is not ...`).
    static func cuttingAtBoundary(_ text: String) -> String {
        let lower = text.lowercased()
        var end = lower.endIndex
        for marker in [
            "field:", "field =", "value:", "value =", "input_value", "input value",
            "param:", "\"param\"", "\"code\"", "code:", ";", "\n"
        ] {
            if let range = lower.range(of: marker), range.lowerBound < end {
                end = range.lowerBound
            }
        }
        let rejectionTrailer = #"(?:,\s*|\(\s*|\s+)(?:got|received)\b|(?:,\s*|\(\s*|\s+)not\b|\s+(?:instead\s+of|rather\s+than)\b|,\s*which\s+is\s+not\b"#
        if let regex = try? NSRegularExpression(pattern: rejectionTrailer) {
            let searchRange = NSRange(lower.startIndex..<end, in: lower)
            if let match = regex.firstMatch(in: lower, range: searchRange),
               let range = Range(match.range, in: lower),
               range.lowerBound < end {
                end = range.lowerBound
            }
        }
        // A period ends the list unless it is a decimal point between digits.
        var index = lower.startIndex
        while index < lower.endIndex && index < end {
            if lower[index] == "." {
                let next = lower.index(after: index)
                let prevIsDigit = index > lower.startIndex && lower[lower.index(before: index)].isNumber
                let nextIsDigit = next < lower.endIndex && lower[next].isNumber
                if !(prevIsDigit && nextIsDigit) {
                    end = index
                    break
                }
            }
            index = lower.index(after: index)
        }
        return String(lower[..<end])
    }

    /// Phrases that introduce the LIST of accepted values. Matched with word
    /// boundaries (`\buse\b` never matches `because`, `\ballowed\b` never
    /// matches `disallowed`). Longest phrases are preferred at one position.
    static let listMarkers = [
        "supported values are", "supported values", "valid values are", "valid values",
        "allowed values are", "allowed values", "accepted values are", "accepted values",
        "available values are", "available values", "supported types are", "supported types",
        "must be one of", "should be one of", "expected one of", "must be", "should be",
        "input should be", "choose from", "use one of", "use", "expected:", "expected",
        "allowed:", "allowed", "supported:", "options are", "options:", "options",
        "choose", "one of", "only supports", "only support", "only allows", "only allow",
        "only accepts", "only accept", "accepts", "values are", "here are",
        "only"
    ]

    static func markerRegex(_ marker: String) -> NSRegularExpression? {
        let escaped = NSRegularExpression.escapedPattern(for: marker)
            .replacingOccurrences(of: " ", with: #"\s+"#)
        let trailingBoundary = marker.last?.isLetter == true ? #"\b"# : ""
        let leadingBoundary = marker.first?.isLetter == true ? #"\b"# : ""
        return try? NSRegularExpression(pattern: leadingBoundary + escaped + trailingBoundary)
    }

    /// Candidate list segments in `text`, in textual order: segments after
    /// list-introducing markers first, then (optionally) bounded tails after
    /// field mentions. Every segment is cut at sentence/trailer boundaries
    /// before any token is read.
    static func listSegments(in text: String, includeFieldTail: Bool) -> [(segment: String, explicit: Bool)] {
        let lower = text.lowercased()
        let fullRange = NSRange(lower.startIndex..<lower.endIndex, in: lower)
        var hits: [(range: Range<String.Index>, length: Int)] = []
        for marker in listMarkers.sorted(by: { $0.count > $1.count }) {
            guard let regex = markerRegex(marker) else { continue }
            for match in regex.matches(in: lower, range: fullRange) {
                guard let range = Range(match.range, in: lower) else { continue }
                let overlaps = hits.contains {
                    $0.range.lowerBound <= range.lowerBound && range.upperBound <= $0.range.upperBound
                }
                if !overlaps {
                    hits.append((range, marker.count))
                }
            }
        }
        hits.sort { lhs, rhs in
            lhs.range.lowerBound != rhs.range.lowerBound
                ? lhs.range.lowerBound < rhs.range.lowerBound
                : lhs.length > rhs.length
        }
        var result: [(String, Bool)] = []
        for hit in hits {
            // Never read a NEGATED marker as announcing accepted values:
            // `is not allowed to be 'none'` / `not allowed: low` names what is
            // forbidden, not what is accepted.
            let before = lower[..<hit.range.lowerBound]
            let trimmedBefore = before.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmedBefore.hasSuffix("not")
                || trimmedBefore.hasSuffix("never")
                || trimmedBefore.hasSuffix("n't")
                || trimmedBefore.hasSuffix("not allowed")
                || trimmedBefore.hasSuffix("not permitted")
                || trimmedBefore.hasSuffix("not supported") {
                continue
            }
            let cut = cuttingAtBoundary(String(lower[hit.range.upperBound...]))
            if !cut.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                result.append((cut, true))
            }
        }
        if includeFieldTail {
            // Field-tail segments come after every explicit marker segment.
            var tails: [(Int, String)] = []
            for spelling in fieldSpellings {
                var search = lower.startIndex
                while search < lower.endIndex,
                      let found = lower.range(of: spelling, range: search..<lower.endIndex) {
                    let offset = lower.distance(from: lower.startIndex, to: found.lowerBound)
                    let cut = cuttingAtBoundary(String(lower[found.upperBound...]))
                    let negated = [
                        "not allowed to be", "not permitted to be", "must not be",
                        "should not be", "cannot be", "can't be", "is not"
                    ].contains { cut.contains($0) }
                    if !negated, !cut.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        tails.append((offset, cut))
                    }
                    search = found.upperBound
                }
            }
            for (_, cut) in tails.sorted(by: { $0.0 < $1.0 }) {
                result.append((cut, false))
            }
        }
        return result
    }

    /// Tokens in one list segment: known canonical words anywhere in the
    /// segment, unknown words only when single-quoted/backticked (never
    /// double-quoted JSON envelope strings).
    static func tokens(in segment: String) -> (all: [String], known: [String]) {
        let rawPieces = segment.components(
            separatedBy: CharacterSet(charactersIn: ",|/ \n\t\r:()[]{}<>")
        )
        var all: [String] = []
        var known: [String] = []
        for piece in rawPieces {
            let trimmed = piece.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            let startsSingle = trimmed.first == "'" || trimmed.first == "`"
            let word = trimmed
                .trimmingCharacters(in: CharacterSet(charactersIn: "\"'`"))
                .trimmingCharacters(in: CharacterSet(charactersIn: ".,;!?"))
                .lowercased()
            guard word.count >= 2, word.count <= 24,
                  word.first?.isLetter == true,
                  word.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" }),
                  !isExcludedToken(word)
            else { continue }
            let isKnown = CloudReasoningVocabulary.canonical.contains(word)
            if isKnown {
                if !known.contains(word) { known.append(word) }
                if !all.contains(word) { all.append(word) }
            } else if startsSingle {
                if !all.contains(word) { all.append(word) }
            }
        }
        return (all, known)
    }

    /// Values the refusal explicitly says were rejected, from explicit
    /// rejection grammar only (`value: 'X'`, `input_value='X'`, `Invalid value:
    /// 'X'`, `Invalid value for reasoning_effort: 'X'`, `reasoning_effort='X'`,
    /// `does not support 'X'`, `'X' is not supported` / `not a supported value`,
    /// `Unexpected reasoning effort X`, `cannot be 'X'` / `must not be 'X'` /
    /// `should not be 'X'` / `not allowed to be 'X'`, `Invalid effort: X`,
    /// rejection trailers (`got 'X'`, `received 'X'`, `, not 'X'`, `instead of
    /// 'X'`, `rather than 'X'`), `<field> is not supported/invalid for 'X'`,
    /// Pydantic `input`), plus the probe sentinel. Never includes a field
    /// spelling, and never guesses from role-blind positions such as
    /// `for reasoning_effort: 'X'` or `reasoning_effort 'X'` that also appear
    /// in announcements of ACCEPTED values (`Allowed values for
    /// reasoning_effort: 'low'`). `streamTurn` separately filters the value
    /// actually sent before choosing a replacement.
    static func rejectedValues(message: String, envelope: ErrorEnvelope?) -> Set<String> {
        var rejected: Set<String> = [sentinel]
        let sources = [message.lowercased()]
        let fieldPat = quotedFieldPattern
        let valTok = valueTokenPattern
        let patterns = [
            #"(?:input_value|input\s+value|input|value)\s*[:=]\s*['"`]?([a-z][a-z0-9_-]*)['"`]?(?![a-z0-9_-])"#,
            #"\bvalue\s+(?:was|is)\s+['"`]?([a-z][a-z0-9_-]*)['"`]?(?![a-z0-9_-])"#,
            #"\b(?:actual|provided|given|sent|found|passed|supplied)\s*(?:[:=]|\s+(?:was|is))\s*['"`]?([a-z][a-z0-9_-]*)['"`]?(?![a-z0-9_-])"#,
            #"\bbut\s+(?:value\s+)?(?:was|is|found)\s+['"`]?([a-z][a-z0-9_-]*)['"`]?(?![a-z0-9_-])"#,
            #"\b(?:when|if)\s+set\s+to\s+['"`]?([a-z][a-z0-9_-]*)['"`]?(?![a-z0-9_-])"#,
            #"\b(?:when|if)\s+['"`]([a-z][a-z0-9_-]*)['"`]"#,
            #"(?:invalid|unsupported)\s+value(?:\s+for\s+['"`]?reasoning[_ -]?effort['"`]?)?\s*[:=]?\s*['"`]?([a-z][a-z0-9_-]*)"#,
            #"reasoning[_ -]?effort['"`]?\s*=\s*['"`]?([a-z][a-z0-9_-]*)['"`]?(?!\s+is\s+(?:required|allowed|supported|expected))"#,
            #"reasoning[_ -]?effort['"`]?\s*[:=]?\s*(?:value\s*[:=]?\s*)?(?!is\b|are\b|was\b|not\b|cannot\b|must\b|should\b|does\b)['"`]?([a-z][a-z0-9_-]*)['"`]?\s+is\s+(?:not\s+(?:a\s+)?(?:valid|supported|allowed)|invalid|unsupported)"#,
            #"reasoning[_ -]?effort['"`]?\s+(?:value\s+)?(?:is|are)\s+(?:invalid|not\s+valid|unsupported|not\s+supported)\s*[:=]\s*['"`]?([a-z][a-z0-9_-]*)['"`]?"#,
            #"(?:invalid|unsupported)\s+reasoning[_ -]?effort['"`]?\s*:\s*['"`]?([a-z][a-z0-9_-]*)"#,
            #"(?:invalid|unsupported|unknown|unrecognized)\s+(?:reasoning[_ -]?)?levels?\b\s*[:=]?\s*['"`]?([a-z][a-z0-9_-]*)['"`]?(?![a-z0-9_-])"#,
            quotedFieldPattern + #"\s*[:=]\s*(?:invalid|unsupported|unknown|unrecognized)\s+(?:reasoning[_ -]?)?levels?\b\s*[:=]?\s*['"`]?([a-z][a-z0-9_-]*)['"`]?(?![a-z0-9_-])"#,
            #"(?:does\s+not|doesn't)\s+(?:support|accept)\s+['"`]?([a-z][a-z0-9_-]*)['"`]?"#,
            #"(?:is|are)\s+(?:not\s+supported|invalid)\s+for\s+(?:(?:value|input(?:\s+value)?|input_value)\s*[:=]?\s*)?['"`]?([a-z][a-z0-9_-]*)['"`]?(?![a-z0-9_-])"#,
            #"\bgot\s*[:=]?\s*['"`]?([a-z][a-z0-9_-]*)['"`]?"#,
            #"\breceived\s*[:=]?\s*['"`]?([a-z][a-z0-9_-]*)['"`]?"#,
            #"\binstead\s+of\s+['"`]?([a-z][a-z0-9_-]*)['"`]?"#,
            #"\brather\s+than\s+['"`]?([a-z][a-z0-9_-]*)['"`]?"#,
            #",\s*not\s+['"`]?([a-z][a-z0-9_-]*)['"`]?"#,
            #"['"`]([a-z][a-z0-9_-]*)['"`](?:,\s*which\s+|\s+)is\s+(?:not\s+supported|unsupported|not\s+(?:a\s+)?valid|invalid|not\s+allowed|not\s+a\s+supported|not\s+permitted|not\s+one\s+of|not\s+among)"#,
            #"unexpected\s+reasoning\s+effort\s+['"`]?([a-z][a-z0-9_-]*)"#,
            #"(?:invalid|unsupported)\s+reasoning[_ -]?effort['"`]?\s+['"`]([a-z][a-z0-9_-]*)['"`]"#,
            #"(?:invalid|unsupported)\s+effort\s+value\s+['"`]([a-z][a-z0-9_-]*)['"`]"#,
            #"(?:invalid|unsupported)\s+effort\s*:\s*['"`]?([a-z][a-z0-9_-]*)"#,
            #"(?:cannot|can't|must\s+not|should\s+not)\s+be\s+(?:set\s+to\s+)?['"`]([a-z][a-z0-9_-]*)['"`]"#,
            #"(?:cannot|can't|must\s+not|should\s+not)\s+be\s+set\s+to\s+([a-z][a-z0-9_-]*)\b"#,
            #"(?:cannot|can't|must\s+not|should\s+not)\s+be\s+(none|minimal|low|medium|high|xhigh|max)\b"#,
            #"not\s+(?:allowed|permitted)\s+to\s+be\s+['"`]([a-z][a-z0-9_-]*)['"`]"#,
            #"not\s+(?:allowed|permitted)\s+to\s+be\s+(none|minimal|low|medium|high|xhigh|max)\b"#,
            // Round 9 value-complaint shapes mirrored so ladders never fold
            // the rejected value back into the retry/menu options.
            fieldPat + #"\s+(?:does\s+not|doesn't)\s+(?:support|accept)\s+"# + valueNounPhrasePattern + #"\s*[:=]?\s*("# + valTok + #")"#,
            #"(?:does\s+not|doesn't)\s+(?:support|accept)\s+['"`]?"# + fieldPat + #"['"`]?\s+"# + valueNounPhrasePattern + #"\s*[:=]?\s*("# + valTok + #")"#,
            #"("# + valTok + #")\s+is\s+not\s+(?:an?\s+)?(?:allowed|accepted|recognized|known)\s+value\b"#,
            #"("# + valTok + #")\s+(?:is\s+)?not\s+in\s+(?:[\[(]|['"`]|"# + plausibleBareEffortWordPattern + #")"#,
            fieldPat + #"\s*[:=]\s*(?:invalid|unsupported|unknown|unrecognized)(?:\s+|[:=]\s*)("# + valTok + #")"#,
            #"\b(?:unknown|unrecognized)\s+"# + fieldPat + #"\s+("# + valTok + #")"#,
            #"\b(?:unknown|unrecognized)\s+value\s+("# + valTok + #")\s+for\s+['"`]?"# + fieldPat,
            #"("# + valTok + #")\s+(?:is|are)\s+(?:not\s+(?:a\s+)?(?:supported|valid|allowed|permitted)|unsupported|invalid)\b"#
        ]
        for source in sources {
            let nsRange = NSRange(source.startIndex..<source.endIndex, in: source)
            for pattern in patterns {
                guard let regex = try? NSRegularExpression(pattern: pattern) else { continue }
                for match in regex.matches(in: source, range: nsRange) where match.numberOfRanges > 1 {
                    guard let range = Range(match.range(at: 1), in: source) else { continue }
                    let word = String(source[range])
                        .trimmingCharacters(in: CharacterSet(charactersIn: " \t\"'`"))
                        .lowercased()
                    if isRejectedValueCandidate(word) {
                        rejected.insert(word)
                    }
                }
            }
        }
        if let envelope {
            for input in envelope.inputs {
                let word = input.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                if !word.isEmpty, isRejectedValueCandidate(word) {
                    rejected.insert(word)
                }
            }
        }
        return rejected
    }

    /// Whether a token extracted by rejection grammar is a plausible effort
    /// value rather than a field spelling, scope noun (`streaming`, `tools`,
    /// `max_tokens`), or prose connective.
    private static func isRejectedValueCandidate(_ word: String) -> Bool {
        guard !isExcludedToken(word) else { return false }
        let scopePattern = "^(?:" + nonValueScopeAfterPrepositionPattern + "|" + fieldScopeAfterPrepositionPattern + ")$"
        return word.range(of: scopePattern, options: .regularExpression) == nil
    }

    /// The ladder a refusal body names, or nil.
    ///
    /// Only a body that names the field (in its message, `param`, or
    /// `detail[].loc`) is read. Candidates come ONLY from announced list
    /// segments or bounded tails after the field name — never from
    /// `field:`/`value:` trailers — and never include field spellings, type
    /// words, the sentinel, or the value the refusal just rejected. Returns
    /// nil for explicit field-level refusals even when they mention example
    /// values. Requires at least two known canonical values so prose is never
    /// mistaken for a menu; unknown words are kept only when single-quoted
    /// inside that list.
    public static func ladder(fromRefusalBody body: String) -> [String]? {
        guard namesReasoningEffortField(body) else { return nil }
        let envelope = reasoningEnvelope(from: body)
        let message = reasoningMessageText(from: body)
        // A body that explicitly refuses the FIELD never yields a ladder,
        // even if it mentions example values for other models.
        if isExplicitFieldRefusal(
            message: message,
            code: envelope?.code,
            locations: envelope?.locations ?? []
        ) {
            return nil
        }
        let rejected = rejectedValues(message: message, envelope: envelope)
        for (segment, _) in listSegments(in: message, includeFieldTail: true) {
            let parsed = tokens(in: segment)
            let kept = parsed.all.filter { !rejected.contains($0) }
            let knownCount = kept.filter { CloudReasoningVocabulary.canonical.contains($0) }.count
            guard knownCount >= 2 else { continue }
            let ordered = CloudReasoningVocabulary.canonicalOrder(kept)
            if ordered.count >= 2 { return ordered }
        }
        return nil
    }

    /// Explicit field-level refusal phrasing: the endpoint does not accept the
    /// `reasoning_effort` parameter itself, regardless of value. Checked
    /// BEFORE any value heuristic (including `code: "unsupported_value"`,
    /// which SubQ and gateways also attach to field-level refusals).
    /// Scope phrases that can follow `for`/`with` in a FIELD-level refusal
    /// (`is not supported for this model`, `is not supported for your model`,
    /// `is not supported for streaming`, `is not supported with tools`).
    private static let fieldScopeAfterPrepositionPattern =
        #"(?:(?:this|these|the|a|an|all|any|current|your|our)\s+(?:models?|endpoints?|providers?|servers?|apis?|deployments?|engines?|families|versions?|accounts?|plans?|tiers?|organizations?|workspaces?)\b|models?\s+(?:with|without|that|which|using)\b|(?:models?|endpoints?|providers?|accounts?|plans?|streaming(?:\s+mode)?|tools?|tool\s+use|function\s+calling|tool\s+calling|chat\s+completions?|completions?|responses\s+api|assistants?|batches|batch\s+api|fine[- ]tuning)\b)"#

    /// Non-value scopes that follow `for`/`with`/`in` in a FIELD-level or
    /// feature-compatibility refusal (`for max tokens`, `with max_completion_tokens`,
    /// `in streaming mode`, `with function calling`). Checked before reading a
    /// bare word after a preposition as an effort value.
    private static let nonValueScopeAfterPrepositionPattern =
        #"(?:max[\s_]+thinking[\s_]+tokens?|max[\s_]+tokens?|max[\s_]+completion[\s_]+tokens?|context[_ -]?(?:length|window|limit|size|range)|(?:input|prompt)[_ -]?(?:length|tokens?|limit)|sequence[_ -]?length|n_ctx|total[_ -]?tokens?|temperature|top[_ -]?p|presence[_ -]?penalty|frequency[_ -]?penalty|penalties|sampling(?:\s+parameters?)?|parameters?|params?|headers?|requests?|responses?|messages?|prompts?|tools?|tool[_ -]?(?:use|calling|calls?)|function[_ -]?calling|functions?|streaming(?:\s+mode)?|stream(?:ing)?|batch(?:es|\s+api)?|json(?:[_ -]?(?:mode|schema))?|structured[_ -]+outputs?|response[_ -]?format|thinking(?:\s+mode|\s+budget)?|thinking[_ .]budget(?:[_ .]tokens?)?|budget[_ ]tokens?|thinking[._ -]?type|extra[_ -]?body|reasoning(?:\s+mode|\s+tokens?)?|enable[_ -]?thinking|system\s+(?:prompts?|messages?)|assistant\s+(?:messages?|prefill)|prefill(?:ing)?|vision|images?|audio|multimodal|embeddings?|logprobs?|logit[_ -]?bias|stop(?:\s+sequences?)?|seed|n|user|metadata|store|parallel[_ -]?tool[_ -]?calls|service[_ -]?tier|safety[_ -]?identifiers?|prediction|web[_ -]?search(?:[_ -]?options)?|modalities|cache|prompt[_ -]?cache[_ -]?key|session(?:\s+affinity)?|rate\s+limits?|quotas?|billing|plans?|tiers?|accounts?|organizations?|workspaces?|regions?|deployments?|servers?|providers?|engines?|versions?|families|apis?|endpoints?|models?)\b"#

    /// Scope clauses introduced by `when`/`if`/`during`/`without`/`while`
    /// (`when streaming`, `when tools are enabled`, `if streaming is enabled`,
    /// `during streaming`, `without thinking`). These describe WHEN the field
    /// is refused, never a rejected effort value — unlike `when set to 'high'`
    /// or `when 'high'`, which name a value condition.
    private static var fieldScopeClausePattern: String {
        #"(?:when|if|during|without|while)\s+(?:using\s+|the\s+)?(?:"# + nonValueScopeAfterPrepositionPattern + #"|"# + fieldScopeAfterPrepositionPattern + #")(?:\s+(?:is|are)\s+(?:enabled|used|active|on|present|set|specified|provided))?"#
    }

    /// Noun phrase referring to the rejected value itself (`value`, `the value`,
    /// `this value`, `the given value`, `the provided value`, `the input value`).
    private static let valueNounPhrasePattern =
        #"(?:(?:the|this|that)\s+)?(?:(?:given|provided|specified|requested|input)\s+)?value\b"#

    /// Known non-canonical effort spellings providers use (`off`, `adaptive`,
    /// `turbo`, ...). Bare unquoted words after `for`/`with` or after
    /// `cannot be` must be one of these or a canonical rung — never an
    /// arbitrary English verb (`used`, `enabled`, `specified`, `combined`,
    /// `passed`, `set`). Quoted tokens (`'turbo'`, `'ultra'`) stay unrestricted.
    private static let knownNonCanonicalEffortWords = [
        "off", "adaptive", "turbo", "ultra", "auto", "automatic", "default",
        "standard", "fast", "slow", "disable", "false", "true"
    ]

    private static var plausibleBareEffortWordPattern: String {
        let words = (CloudReasoningVocabulary.canonical + knownNonCanonicalEffortWords).map {
            $0 == "max" ? #"max(?![\s_]+(?:tokens?|completion|thinking)\b)"# : NSRegularExpression.escapedPattern(for: $0)
        }
        return #"(?:"# + words.joined(separator: "|") + #")\b"#
    }

    /// Value specification after `for`/`with` in `is not supported for X` /
    /// `is invalid for X`: `value 'high'`, `input 'high'`, `input value 'high'`,
    /// `input_value 'high'`, a quoted token (`'off'`, `'turbo'`), or a plausible
    /// bare effort word (`off`, `adaptive`, `turbo`) that is neither a scope
    /// phrase (`your model`, `streaming`, `tools`) nor a parameter/feature noun
    /// (`max tokens`, `max thinking tokens`, `temperature`). Model ids with
    /// digits/hyphens (`deepseek-v4`) never match the bare-word branch.
    private static var valueAfterForWithPattern: String {
        #"(?:(?:value|input(?:\s+value)?|input_value)\s*[:=]?\s*['"`]?[a-z][a-z0-9_-]*['"`]?(?![a-z0-9_-])|['"`][a-z][a-z0-9_-]*['"`]|(?!"# + nonValueScopeAfterPrepositionPattern + #")"# + plausibleBareEffortWordPattern + #")"#
    }

    /// A value token in a value-level complaint: a canonical rung, a known
    /// non-canonical effort word (`off`, `adaptive`, `turbo`, ...), a quoted
    /// token (`'ultra'`), or a bare word that is not a preposition, article,
    /// field spelling, scope noun, or field-level verb (`used`, `enabled`,
    /// `specified`, `combined`, `passed`, `set`, `supported`, ...).
    private static let effortWordAlternation = #"(?:none|minimal|low|medium|high|xhigh|max(?![\s_]+(?:tokens?|completion|thinking)\b)|adaptive|off|disabled|turbo|ultra|auto)"#

    private static var valueTokenPattern: String {
        let bareEffort = #"['"`]?"# + effortWordAlternation + #"\b['"`]?"#
        let quotedValue = #"['"`](?!reasoning[_ -]?(?:effort|level)\b)[a-z][a-z0-9_-]*['"`]"#
        let bareValueWord = #"(?!"# + nonValueScopeAfterPrepositionPattern + #")(?!(?:level|levels)\b)(?!(?:for|with|on|in|by|from|to|the|a|an|this|these|those|all|any|models?|endpoints?|providers?|use|used|using|enable|enabled|disable|disabled|specify|specified|combine|combined|pass|passed|set|support|supported|supports|allow|allowed|allows|accept|accepted|accepts|permit|permitted|require|required|requires|expect|expected|expects|work|works|worked|apply|applied|applies|available|unavailable|compatible|incompatible|valid|invalid|string|integer|int|bool|boolean|number|float|literal|object|array|parameter|param|field|feature|option|options|value|values|max|tokens?|context|length|window|limit|temperature|top_p|top|presence_penalty|frequency_penalty|penalty|is|are|was|were|be|been|being|not|no|cannot|can't|must|should|may|might|will|would|shall|does|do|did|when|if|during|without|while|but|instead|rather|input|request|errors?|message|given|provided|actual|supplied|sent|found|effort)\b)(?!reasoning[_ -]?(?:effort|level)\b)(?<!reasoning\s)(?<!reasoning_)(?<!reasoning-)(?!max[_\s])['"`]?[a-z][a-z0-9_-]*['"`]?"#
        // The probe sentinel itself is always a VALUE token when quoted or
        // standing alone (`'reasoning_effort' does not support '__dynamoe_probe__'`):
        // without it, `isExplicitFieldRefusal`'s `fieldDoesNotSupportScope` runs
        // before `refusalIsAboutTheValue`'s sentinel shortcut and misreads a
        // value refusal of the sentinel as a field-level refusal.
        let sentinelToken = #"(?:['"`]"# + NSRegularExpression.escapedPattern(for: sentinel) + #"['"`]|"# + NSRegularExpression.escapedPattern(for: sentinel) + #"\b)"#
        return #"(?<![a-z0-9_-])(?:"# + sentinelToken + #"|"# + bareEffort + #"|"# + quotedValue + #"|"# + bareValueWord + #")"#
    }

    private static let fieldNamePattern = #"(?:reasoning[_ -]?effort|reasoningeffort)"#

    /// Field name with optional surrounding single/double quotes or backticks
    /// (`'reasoning_effort'`, `"reasoning_effort"`, `` `reasoning_effort` ``).
    /// Used in value-grammar patterns so a quoted field name followed by
    /// `does not support '<value>'` is read as value-level before
    /// `fieldDoesNotSupportScope` (which also allows quotes for scope objects
    /// like `'reasoning_effort' does not support streaming`) can claim it.
    private static let quotedFieldPattern = #"['"`]?"# + fieldNamePattern + #"['"`]?"#

    /// Explicit value grammar that proves a complaint is about the VALUE sent
    /// rather than the field itself, even when it sits next to words like
    /// `is not supported` or `is invalid` (`is not supported, got 'high'`,
    /// `is invalid. Expected: low, medium`, `is invalid. Only 'low' and
    /// 'medium' are supported`, `is not supported for off`, `reasoning_effort
    /// turbo is not supported`, `reasoning_effort value is invalid: ultra`,
    /// `reasoning_effort does not accept 'high'`, `Value: 'high'`,
    /// `when set to 'high'`, `does not support the value 'high'`,
    /// `'high' is not an allowed value`, `<field>: invalid 'high'`).
    private static func hasExplicitValueGrammar(_ lower: String) -> Bool {
        // Rejection trailers naming what was sent: `got 'high'`, `got: 'high'`,
        // `(got 'high')`, `, but got 'high'`, `received 'high'`, `input was 'high'`.
        // `got`/`received` value trailers with optional `:`/`=` and optional
        // leading punctuation/whitespace/dash, before OR after the field name
        // (`reasoning_effort: got 'high'`, `got 'high' for reasoning_effort`,
        // `<field> is not supported got 'high'`). Never matches prose like
        // `got rejected` / `got ignored` / `got an error`.
        let nonValueAfterTrailerVerb = #"(?!reject(?:ed|s|ion)?\b|ignor(?:e|ed|es)\b|omit(?:ted)?\b|drop(?:ped)?\b|missing\b|absent\b|empty\b|null\b|nil\b|wrong\b|bad\b|invalid\b|unsupported\b|unknown\b|unrecognized\b|error\b|errors\b|exception\b|failed\b|failure\b)"#
        let trailerPattern = #"\b(?:got|received)\b\s*[:=]?\s*"# + nonValueAfterTrailerVerb + #"(?:['"`][a-z0-9_-]+['"`]|['"`]?[a-z_][a-z0-9_-]*\b)|\binput\s+(?:was|is)\s+['"`]?[a-z0-9_-]+"#
        if lower.range(of: trailerPattern, options: .regularExpression) != nil {
            return true
        }
        // Pydantic `input_value='high'` validator trailer.
        if lower.range(of: #"input_value\s*[:=]"#, options: .regularExpression) != nil {
            return true
        }
        // Value trailers naming the rejected value after `is invalid` /
        // `is not supported` / `does not support`:
        // `Value: 'high'`, `Input: 'high'`, `Input value: 'high'`, `Given: 'high'`,
        // `value was 'high'`, `but value is 'high'`, `instead of 'high'`,
        // `when set to 'high'`, `when 'high'`, `if set to turbo`.
        let valueToken = valueTokenPattern
        let bareOrQuotedEffort = #"(?:['"`][a-z][a-z0-9_-]*['"`]|"# + plausibleBareEffortWordPattern + #")"#
        let valueTrailers = [
            #"\b(?:value|input|input\s+value|actual|provided|given|sent|found|passed|supplied)\s*[:=]\s*"# + valueToken,
            #"\b(?:value|input\s+value)\s+"# + bareOrQuotedEffort,
            #"\bvalue\s+(?:was|is)\s+"# + valueToken,
            #"\bbut\s+(?:value\s+(?:was|is)|was|is|found)\s+"# + valueToken,
            #"\b(?:instead\s+of|rather\s+than)\s+"# + valueToken,
            #"\b(?:when|if)\s+set\s+to\s+"# + bareOrQuotedEffort,
            #"\b(?:when|if)\s+"# + bareOrQuotedEffort
        ]
        for pattern in valueTrailers where lower.range(of: pattern, options: .regularExpression) != nil {
            return true
        }
        // Value specification after `for`/`with` (`for off`, `for 'adaptive'`,
        // `for value 'high'`, `for input 'high'`, `with 'none'`) that is not a
        // scope phrase. Strip scope prepositional phrases and `when`/`if`/
        // `during`/`without` scope clauses first so a `with` INSIDE a scope
        // phrase is never read as `with <value>`.
        var strippedScope = lower
        if let scopeRegex = try? NSRegularExpression(
            pattern: #"\b(?:for|with|in)\s+(?:the\s+)?(?:"# + fieldScopeAfterPrepositionPattern + #"|"# + nonValueScopeAfterPrepositionPattern + #")|\b"# + fieldScopeClausePattern
        ) {
            let nsRange = NSRange(strippedScope.startIndex..<strippedScope.endIndex, in: strippedScope)
            strippedScope = scopeRegex.stringByReplacingMatches(
                in: strippedScope,
                range: nsRange,
                withTemplate: " "
            )
        }
        let forWithValue = #"\b(?:for|with)\s+(?:the\s+)?(?!"# + nonValueScopeAfterPrepositionPattern + #")"# + valueAfterForWithPattern
        if strippedScope.range(of: forWithValue, options: .regularExpression) != nil {
            return true
        }
        // Negated value (`cannot be 'high'`, `must not be 'none'`, `is not
        // allowed to be 'none'`) — ONLY canonical/known effort words or quoted
        // tokens, never `cannot be used/enabled/specified/combined/passed` and
        // never `cannot be disabled` (field-level unless thinking context).
        let negatedValue = #"(?:cannot|can't|must\s+not|should\s+not)\s+be\s+(?:set\s+to\s+)?(?!disabled\b)(?:['"`][a-z][a-z0-9_-]*['"`]|"# + plausibleBareEffortWordPattern + #")|not\s+(?:allowed|permitted)\s+to\s+be\s+(?:['"`][a-z][a-z0-9_-]*['"`]|"# + plausibleBareEffortWordPattern + #")"#
        if lower.range(of: negatedValue, options: .regularExpression) != nil,
           !lower.contains("cannot be disabled") && !lower.contains("can't be disabled") {
            return true
        }
        // Value-as-subject: `'high' is not supported` / `'high' is invalid` /
        // `<valueToken> is not supported` (bare canonical/known effort words
        // like `default`/`fast`/`standard`, or non-scope bare words) /
        // `<field> <value> is not supported` / `<field>: <value> is not supported`.
        let valueSubject = #"(?:['"`](?!reasoning[_ -]?(?:effort|level)\b)[a-z][a-z0-9_-]*['"`]|"# + valueToken + #")\s*(?:,\s*which\s+)?is\s+(?:not\s+(?:an?\s+)?(?:supported|valid|allowed|permitted|accepted|recognized|known)(?:\s+value)?|unsupported|invalid)|\bthe\s+value\s+['"`][a-z][a-z0-9_-]*['"`]\s+for\s+(?:reasoning[_ -]?effort)"#
        if lower.range(of: valueSubject, options: .regularExpression) != nil {
            return true
        }
        let fieldValueRejected = quotedFieldPattern + #"\s*[:=]?\s*(?:value\s*[:=]?\s*)?"# + valueToken + #"\s+is\s+(?:not\s+(?:a\s+)?(?:supported|valid|allowed|permitted)|unsupported|invalid|not\s+one\s+of)"#
        if lower.range(of: fieldValueRejected, options: .regularExpression) != nil {
            return true
        }
        // `<value> is not an allowed/accepted/recognized/known value` and
        // `<value> (is) not in [...]` / `<value> is not in low, medium`.
        let notAllowedValue = valueToken + #"\s+is\s+not\s+(?:an?\s+)?(?:allowed|accepted|recognized|known)\s+value\b"#
        let notInList = valueToken + #"\s+(?:is\s+)?not\s+in\s+(?:[\[(]\s*['"`]?[a-z]|['"`][a-z]|"# + plausibleBareEffortWordPattern + #")"#
        if lower.range(of: notAllowedValue, options: .regularExpression) != nil
            || lower.range(of: notInList, options: .regularExpression) != nil {
            return true
        }
        // `<field> [value] is invalid/unsupported: <value>` and
        // `<field>: invalid/unsupported/unknown/unrecognized '<value>'`.
        let fieldInvalidColon = quotedFieldPattern + #"\s+(?:value\s+)?(?:is|are)\s+(?:invalid|unrecognized|unknown|not\s+valid|unsupported|not\s+supported|not\s+allowed)\s*[:=]\s*"# + valueToken
        let fieldColonAdjective = quotedFieldPattern + #"\s*[:=]\s*(?:invalid|unsupported|unknown|unrecognized)(?:\s+|[:=]\s*)"# + valueToken
        if lower.range(of: fieldInvalidColon, options: .regularExpression) != nil
            || lower.range(of: fieldColonAdjective, options: .regularExpression) != nil {
            return true
        }
        // `unknown/unrecognized reasoning_effort '<value>'` and
        // `unknown/unrecognized value '<value>' for reasoning_effort`.
        let unknownFieldValue = #"\b(?:unknown|unrecognized)\s+"# + quotedFieldPattern + #"\s+"# + valueToken
        let unknownValueForField = #"\b(?:unknown|unrecognized)\s+value\s+"# + valueToken + #"\s+for\s+"# + quotedFieldPattern
        if lower.range(of: unknownFieldValue, options: .regularExpression) != nil
            || lower.range(of: unknownValueForField, options: .regularExpression) != nil {
            return true
        }
        // `<field> does not support/accept <value>` (field-first), requiring a
        // value token after the verb — never `<field> does not support this
        // model` / `streaming` / `tools` / `max thinking tokens`. Also covers
        // `<field> does not support [the/this/given...] value '<value>'` and
        // `<subject> does not support <field> [the...] value[:=] '<value>'`.
        let doesNotSupportVerb = #"(?:does\s+not\s+(?:support|accept)|doesn't\s+(?:support|accept))"#
        let fieldDoesNotSupport = quotedFieldPattern + #"\s+"# + doesNotSupportVerb + #"\s+(?:"# + valueNounPhrasePattern + #"\s*[:=]?\s*)?"# + valueToken
        let subjectDoesNotSupportFieldValue = doesNotSupportVerb + #"\s+"# + quotedFieldPattern + #"\s*(?:"# + valueNounPhrasePattern + #"\s*[:=]?\s*|[:=]\s*)"# + valueToken
        if lower.range(of: fieldDoesNotSupport, options: .regularExpression) != nil
            || lower.range(of: subjectDoesNotSupportFieldValue, options: .regularExpression) != nil {
            return true
        }
        // `is invalid: high` / `is not supported: high` (colon followed by a
        // value token, not `:` introducing a list — lists are handled below).
        let colonValue = #"(?:is|are)\s+(?:invalid|unrecognized|unknown|not\s+supported|unsupported|not\s+allowed)\s*[:=]\s*"# + valueToken
        if lower.range(of: colonValue, options: .regularExpression) != nil {
            return true
        }
        // `reasoning level` / `reasoning_effort level` value complaints:
        // `Invalid reasoning level: 'high'`, `Unsupported reasoning level 'high'`,
        // `<field>: invalid/unsupported reasoning level '<value>'`. Never bare
        // `reasoning level is not supported` (a field-level statement).
        let reasoningLevelValue = #"(?:invalid|unsupported|unknown|unrecognized)\s+(?:reasoning[_ -]?)?levels?\b\s*[:=]?\s+"# + valueToken
            + #"|"# + quotedFieldPattern + #"\s*[:=]\s*(?:invalid|unsupported|unknown|unrecognized)\s+(?:reasoning[_ -]?)?levels?\b\s*[:=]?\s*"# + valueToken
            + #"|(?:reasoning[_ -]?)?levels?\s+"# + valueToken + #"\s+(?:is\s+)?(?:not\s+(?:supported|valid|allowed)|unsupported|invalid)\b"#
        if lower.range(of: reasoningLevelValue, options: .regularExpression) != nil {
            return true
        }
        return false
    }

    static func isExplicitFieldRefusal(message: String, code: String?, locations: [String]) -> Bool {
        let lower = message.lowercased()
        let fieldNamedInMessage = fieldRange(in: lower) != nil
        let fieldNamedInLocation = locations.contains { fieldRange(in: $0.lowercased()) != nil }

        // Unambiguous schema/parameter refusals win FIRST — even when the
        // message also mentions example values (`Unsupported parameter:
        // reasoning_effort (allowed values: low, medium)`). `code` is only
        // trusted when `reasoning_effort` is named in the message or in
        // `locations` (never from a sibling `detail[]` item).
        if (fieldNamedInMessage || fieldNamedInLocation),
           code == "unsupported_parameter" || code == "unknown_parameter"
            || code == "extra_forbidden" || code == "unrecognized_request_argument" {
            return true
        }

        let paramPhrases = [
            "unsupported parameter", "unsupported_parameter",
            "unrecognized request argument", "unrecognized parameter",
            "unknown parameter", "unknown field", "unexpected field",
            "extra fields not permitted", "extra_forbidden",
            "additional properties", "not a valid parameter",
            "no such parameter"
        ]
        if (fieldNamedInMessage || fieldNamedInLocation),
           paramPhrases.contains(where: { lower.contains($0) }) {
            return true
        }
        // `parameter is not supported` / `field is not supported` only when
        // they refer to the parameter itself, not `<field> is not supported`.
        if (fieldNamedInMessage || fieldNamedInLocation),
           lower.range(of: #"\b(?:parameter|field)\s+is\s+not\s+supported\b"#, options: .regularExpression) != nil,
           lower.range(of: #"(?:parameter|field)\s+['"`]?(?:reasoning[_ -]?effort)"#, options: .regularExpression) != nil
            || fieldRange(in: lower) == nil {
            return true
        }

        // Explicit value grammar beats `strictPattern` / `loosePattern` /
        // `modelRefusesPattern` (`reasoning_effort is not supported, got
        // 'high'`, `is invalid. Expected: low, medium`, `is not supported for
        // off`). Also any parseable accepted-value list proves a value
        // complaint (computed without calling back into this function).
        if hasExplicitValueGrammar(lower) {
            return false
        }

        let hasValueListPhrase = [
            "input should be", "must be one of", "supported values", "supported types",
            "allowed values", "valid values", "accepted values", "available values",
            "valid options", "allowed options", "supported options", "options are", "options:",
            "allowed:", "choose from", "choose low", "choose medium", "choose high",
            "use low", "use medium", "use high", "use none", "use 'low'", "use 'medium'",
            "invalid value", "unsupported value", "does not support '", "unexpected reasoning effort",
            "expected", "only '", "only \""
        ].contains { lower.contains($0) }

        // `<field> should be disabled` / `must be disabled` / `must be off`
        // (without a thinking-context phrase like `thinking should be
        // disabled`, and not part of a list like `must be off or low`) tells
        // the caller to turn reasoning OFF, not to pick another rung.
        if !lower.contains("thinking") {
            for spelling in fieldSpellings {
                let escaped = NSRegularExpression.escapedPattern(for: spelling)
                let disabledPattern = #"['"`]?\#(escaped)['"`]?\s+(?:should|must)\s+be\s+(?:disabled|off)\b(?!\s*(?:,|\s+or\s|\s+and\s))"#
                if lower.range(of: disabledPattern, options: .regularExpression) != nil {
                    return true
                }
            }
            // Bare `<field> cannot be disabled` tells the caller the parameter
            // cannot be turned off on this model — omitting it is the recovery.
            // Only `thinking ... cannot be disabled` is about a value (`none`).
            if lower.contains("cannot be disabled") || lower.contains("can't be disabled") {
                return true
            }
        }

        let valueAfterPrepositionGuard =
            #"(?!\s+(?:for|with)\s+(?:the\s+)?(?!\#(fieldScopeAfterPrepositionPattern)|\#(nonValueScopeAfterPrepositionPattern))\#(Self.valueAfterForWithPattern))"#
        // Trailers after `is not supported` / `is invalid` that indicate a
        // value complaint rather than a bare field refusal: `, got`, `(got`,
        // `; got`, `[got`, `, expected`, `. expected`, `. must be`, `. only`,
        // `: 'high'`, `= 'high'`, `to be`. Value-naming trailers (`value:`,
        // `actual:`, `instead of`, `when set to`, `but got`) are already
        // caught by `hasExplicitValueGrammar` above, and also guarded here.
        let valueTrailerGuard =
            #"(?!\s*(?:to\s+be\b|:|=)|\s*[,;.(\[\-]\s*(?:got|received|expected|must|only|use|input|choose|allowed|options|value|actual|provided|given|but)\b|\s*[:=]\s*(?:got|received|value|actual|provided|given|input)\b|\s+(?:got|received|value|actual|provided|given|instead|rather|but)\b)"#

        for spelling in fieldSpellings {
            let escaped = NSRegularExpression.escapedPattern(for: spelling)
            let strictPattern = #"['"`]?\#(escaped)['"`]?\s+(?:is|are)\s+(?:not\s+supported|unsupported|not\s+allowed|not\s+permitted)\b"# + valueTrailerGuard + valueAfterPrepositionGuard
            if lower.range(of: strictPattern, options: .regularExpression) != nil {
                return true
            }
            if !hasValueListPhrase {
                let loosePattern = #"['"`]?\#(escaped)['"`]?\s+(?:is|are)\s+(?:invalid|unrecognized|unknown)\b"# + valueTrailerGuard + valueAfterPrepositionGuard
                if lower.range(of: loosePattern, options: .regularExpression) != nil {
                    return true
                }
            }
            // `does not support reasoning_effort` is a field refusal only when
            // no specific value or value trailer follows the field name.
            let prepositionOnly = #"(?:for|with|on|in|by|from|to|the|a|an|when|if|during|without|while)\b"#
            let modelRefusesPattern = #"(?:does\s+not\s+(?:support|accept)|doesn't\s+(?:support|accept)|not\s+support)\s+['"`]?\#(escaped)\b(?!\s*[:=]\s*['"`]?\w|\s*[,;.(\[\-]|\s+['"`]?(?!\#(prepositionOnly))[a-z0-9_'"-]|\s+\#(Self.valueNounPhrasePattern)|\s+(?:for|with)\s+(?:the\s+)?(?!\#(Self.fieldScopeAfterPrepositionPattern)|\#(Self.nonValueScopeAfterPrepositionPattern))\#(Self.valueAfterForWithPattern))"#
            if lower.range(of: modelRefusesPattern, options: .regularExpression) != nil {
                return true
            }
            // `<field> does not support/accept ...` that did not match value
            // grammar above is refusing the field in a scope/feature context
            // (`reasoning_effort does not support streaming/tools/response_format`).
            let fieldDoesNotSupportScope = #"['"`]?\#(escaped)['"`]?\s+(?:does\s+not|doesn't)\s+(?:support|accept)\b"#
            if lower.range(of: fieldDoesNotSupportScope, options: .regularExpression) != nil {
                return true
            }
            // Field-level usage/compatibility prohibitions: `<field> cannot be
            // used/enabled/specified/combined/passed ...`, `<field> must not
            // be used ...`, `<field> is incompatible with ...`. These refuse
            // the parameter's presence on the request, never one value.
            let fieldUsageProhibition = #"['"`]?\#(escaped)['"`]?\s+(?:(?:cannot|can't|must\s+not|should\s+not)\s+be\s+(?:used|enabled|specified|combined|passed|provided|supplied|included|sent|applied|active|turned\s+on)\b|(?:is|are)\s+(?:incompatible\s+with|not\s+compatible\s+with)\b)"#
            if lower.range(of: fieldUsageProhibition, options: .regularExpression) != nil {
                return true
            }
        }
        return false
    }

    /// Whether a body that names the field is talking about the VALUE it was
    /// sent, rather than about the field itself.
    ///
    /// Value-level refusals prove the parameter exists: they must never write
    /// `CloudReasoningMemory.declineReasoningEffort` or
    /// `CloudReasoningPolicy.recordRefusal`. Recognises OpenAI `unsupported
    /// value` / `unsupported_value`, Pydantic/vLLM/Fireworks `Input should be`
    /// literal errors, `must be one of` / `must be <effort> or <effort>`,
    /// `expected one of` / `expected:`, `only supports` / `only allows` /
    /// `only accepts`, `unexpected reasoning effort`, `not a valid
    /// value/choice/option` and `not a valid <field>` / `invalid <field>` /
    /// `unsupported <field>` / `invalid effort` / `unsupported effort` /
    /// `invalid effort value`, value-as-subject `'<value>' is not supported` /
    /// `is invalid` / `is not a supported value`, `value of <field> is not
    /// valid`, negated values (`cannot be '<value>'`, `must not be` /
    /// `should not be '<value>'`, `is not allowed to be '<value>'`),
    /// `does not support` / `does not accept` `'<value>'` (and `doesn't`),
    /// `<field> <value> is not supported` / `<field> value is invalid: <value>`,
    /// `max_tokens` floor/requirement refusals (`max_tokens must be at least 16
    /// when reasoning_effort is set`), and thinking-only / disabling-thinking
    /// refusals (naming the field anywhere, including `error.param` /
    /// `detail[].loc`). Field-level usage prohibitions (`cannot be used`,
    /// `must not be specified`, `is incompatible with max_tokens`, `is not
    /// supported with max tokens`) are NOT value-level. A
    /// body whose accepted-value list parses (`acceptedEfforts`) is a value
    /// complaint by construction -- explicit field wording still wins first.
    public static func refusalIsAboutTheValue(_ body: String) -> Bool {
        let envelope = reasoningEnvelope(from: body)
        if envelope?.detailExcludesField == true { return false }
        let message = reasoningMessageText(from: body)
        let lowerBody = body.lowercased()
        let locations = envelope?.locations ?? []
        let fieldNamed = namesReasoningEffortField(body)
        guard fieldNamed else { return false }

        // Explicit field-refusal wording is checked BEFORE the sentinel
        // shortcut: a Pydantic `extra_forbidden` item for `reasoning_effort`
        // carries `input: "__dynamoe_probe__"`, and that input must not turn
        // a genuine field refusal into `.accepted`.
        if isExplicitFieldRefusal(message: message, code: envelope?.code, locations: locations) {
            return false
        }
        if lowerBody.contains(sentinel) || message.contains(sentinel) { return true }
        if hasExplicitValueGrammar(message) { return true }

        // A body that names an accepted-value list is complaining about the
        // value sent. `acceptedEfforts` never calls back into this function,
        // so this is not recursive.
        if acceptedEfforts(fromRefusalBody: body) != nil { return true }

        if message.contains("invalid value") || message.contains("unsupported value")
            || message.contains("not a supported value") {
            return true
        }
        // `code: "unsupported_value"` / `"invalid_value"` from the parsed
        // envelope (never a bare substring elsewhere in the JSON that could
        // belong to another field). When `param`/`loc` names a different field
        // (`temperature`), the code is about that field, not `reasoning_effort`.
        if envelope?.code == "unsupported_value" || envelope?.code == "invalid_value"
            || envelope?.code == "literal_error" {
            let paramNamesOtherField = locations.contains { loc in
                let l = loc.lowercased()
                return !l.isEmpty && fieldRange(in: l) == nil
                    && ["temperature", "top_p", "presence_penalty", "max_tokens"].contains(where: { l.contains($0) })
            }
            if !paramNamesOtherField { return true }
        } else if envelope == nil, lowerBody.contains("unsupported_value") {
            return true
        }

        for spelling in fieldSpellings where message.contains("invalid " + spelling)
            || message.contains("unsupported " + spelling) {
            return true
        }
        if message.contains("input should be")
            || message.contains("unexpected reasoning effort")
            || message.contains("invalid effort value")
            || message.contains("unsupported effort value")
            || message.contains("not a valid value")
            || message.contains("not a valid choice")
            || message.contains("not a valid option")
            || message.range(
                of: #"\b(?:invalid|unsupported)\s+effort\b"#,
                options: .regularExpression
            ) != nil {
            return true
        }

        let effortWords = Self.effortWordAlternation
        let bareEffort = #"['"`]?"# + effortWords + #"\b['"`]?"#
        let valueToken = Self.valueTokenPattern
        let scopeAfterPrep = Self.fieldScopeAfterPrepositionPattern
        let valueAfterForWithToken = #"(?:the\s+)?(?!(?:"# + scopeAfterPrep + #"|"# + Self.nonValueScopeAfterPrepositionPattern + #"))"# + valueToken
        let fieldPat = Self.fieldNamePattern
        let valueRejectedPred = #"(?:not\s+(?:a\s+|an\s+)?(?:supported|valid|allowed|permitted|accepted|recognized|known)|unsupported|invalid|not\s+allowed|not\s+one\s+of|not\s+among)"#
        let valuePatterns = [
            #"(?:must|should)\s+be\s+(?:one\s+of\s+(?:the\s+following\s+(?:values?\s*)?)?)?(?:either\s+|in\s+)?[:\[]?\s*"# + bareEffort,
            #"expected\s*(?:one\s+of\s*:?|:)\s*"# + bareEffort,
            #"expected\s+"# + bareEffort,
            #"only\s+(?:supports?|allows?|accepts?)\s+"# + bareEffort,
            #"only\s+['"`]"# + effortWords + #"['"`]\s+is\s+(?:supported|allowed)"#,
            #"['"`]?"# + effortWords + #"['"`]?(?:,\s*which\s+|\s+)is\s+"# + valueRejectedPred + #"\b"#,
            #"['"`](?!reasoning[_ -]?effort)[a-z][a-z0-9_-]*['"`](?:,\s*which\s+|\s+)is\s+"# + valueRejectedPred + #"\b"#,
            // `<field> <value> is not supported` / `<field>: <value> is invalid`
            quotedFieldPattern + #"\s*[:=]?\s*(?:value\s*[:=]?\s*)?"# + valueToken + #"\s+is\s+"# + valueRejectedPred + #"\b"#,
            // `<field> [value] is invalid/unsupported: <value>`
            quotedFieldPattern + #"\s+(?:value\s+)?(?:is|are)\s+(?:invalid|unrecognized|unknown|not\s+valid)\s*[:=(,]?\s*(?:got\s+|received\s+)?"# + valueToken,
            quotedFieldPattern + #"\s+(?:value\s+)?(?:is|are)\s+(?:invalid|unrecognized|unknown|not\s+valid|unsupported|not\s+supported|not\s+allowed)\s*[:=]\s*"# + valueToken,
            #"(?:is|are)\s+(?:not\s+(?:supported|allowed|permitted)|unsupported)\s+(?:for|with)\s+"# + valueAfterForWithToken,
            #"(?:is|are)\s+not\s+(?:supported|allowed|permitted)\s*[:=]\s*"# + valueToken,
            #"(?:does\s+not\s+(?:support|accept)|doesn't\s+(?:support|accept))\s+"# + quotedFieldPattern + #"\s*(?:"# + Self.valueNounPhrasePattern + #"\s*[:=]?\s*|[:=]\s*)"# + valueToken,
            quotedFieldPattern + #"\s+(?:does\s+not\s+(?:support|accept)|doesn't\s+(?:support|accept))\s+(?:"# + Self.valueNounPhrasePattern + #"\s*[:=]?\s*)?"# + valueToken,
            #"(?:does\s+not\s+(?:support|accept)|doesn't\s+(?:support|accept))\s+"# + quotedFieldPattern + #"\s+(?:for|with)\s+"# + valueAfterForWithToken,
            #"(?:is|are)\s+(?:invalid|unrecognized|unknown)\s+(?:for|with)\s+"# + valueAfterForWithToken,
            // Negated values: only plausible effort words or quoted tokens
            // (never `cannot be used/enabled/specified/combined/passed`), and
            // never `cannot be disabled` (thinking-only, handled below).
            #"(?:cannot|can't|must\s+not|should\s+not)\s+be\s+(?:set\s+to\s+)?(?!disabled\b)(?:['"`][a-z][a-z0-9_-]*['"`]|"# + Self.plausibleBareEffortWordPattern + #")"#,
            #"(?:is|are)\s+not\s+(?:allowed|permitted)\s+to\s+be\s+(?!disabled\b)(?:['"`][a-z][a-z0-9_-]*['"`]|"# + Self.plausibleBareEffortWordPattern + #")"#,
            #"(?:is|are)\s+not\s+(?:allowed|permitted)\s*:\s*"# + valueToken,
            #"not\s+(?:allowed|permitted)\s*:\s*"# + valueToken,
            #"(?:invalid|unsupported|unknown|unrecognized)\s+(?:reasoning[_ -]?)?levels?\b\s*[:=]?\s+"# + valueToken,
            quotedFieldPattern + #"\s*[:=]\s*(?:invalid|unsupported|unknown|unrecognized)\s+(?:reasoning[_ -]?)?levels?\b\s*[:=]?\s*"# + valueToken,
            #"(?:the\s+)?value\s+(?:of|for)\s+['"`]?(?:reasoning[_ -]?effort|reasoningeffort)['"`]?\s+is\s+(?:not\s+(?:a\s+)?valid|invalid|unsupported|not\s+supported)\b"#,
            #"\bthe\s+value\s+['"`][a-z][a-z0-9_-]*['"`]\s+for\s+(?:reasoning[_ -]?effort|reasoningeffort)\s+is\s+(?:not\s+(?:a\s+)?(?:valid|supported)|invalid|unsupported)"#,
            #"\binput\s+(?:was|is)\s+['"`][a-z][a-z0-9_-]*['"`]"#,
            #"\b(?:got|received)\s*[:=]?\s*['"`][a-z0-9_-]+['"`]"#,
            #"\b(?:got|received)\s*[:=]?\s*(?!reject|ignor|omit|drop|missing|absent|empty|null|nil\b|wrong|bad|invalid|unsupported|unknown|error)[a-z][a-z0-9_-]*\b"#
        ]
        for pattern in valuePatterns {
            if message.range(of: pattern, options: .regularExpression) != nil { return true }
        }

        if let doesNotSupportRegex = try? NSRegularExpression(
            pattern: #"(?:does\s+not|doesn't)\s+(?:support|accept)"#
        ) {
            let fullRange = NSRange(message.startIndex..<message.endIndex, in: message)
            for match in doesNotSupportRegex.matches(in: message, range: fullRange) {
                guard let range = Range(match.range, in: message) else { continue }
                let before = String(message[..<range.lowerBound])
                let after = String(message[range.upperBound...])
                // `<field> does not support <value>` (field before verb) or
                // `<subject> does not support <field> <value>` (field right
                // after verb, followed by a value token or `for <value>`).
                // Anchored at the start of `after` so a distant word later in
                // the sentence is never mistaken for the rejected value.
                let afterFieldValue = #"^\s*(?:['"`]?"# + fieldPat + #"['"`]?\s*[:=]?\s*)?(?:"# + valueToken + #"|(?:for|with)\s+"# + valueAfterForWithToken + #")"#
                if fieldRange(in: before) != nil,
                   after.range(of: #"^\s*(?:"# + valueToken + #"|(?:for|with)\s+"# + valueAfterForWithToken + #")"#, options: .regularExpression) != nil {
                    return true
                }
                if after.range(of: afterFieldValue, options: .regularExpression) != nil,
                   after.range(of: #"^\s*['"`]?"# + fieldPat + #"['"`]?\s*(?:$|[.;])"#, options: .regularExpression) == nil {
                    return true
                }
            }
        }

        if message.contains("thinking-only")
            || message.contains("thinking only")
            || message.contains("disabling thinking")
            || message.contains("cannot disable thinking")
            || ((message.contains("cannot be disabled") || message.contains("can't be disabled"))
                && message.contains("thinking")) {
            return true
        }

        // The probe's tiny reply budget (`max_tokens: 1`) can be what a strict
        // endpoint objects to (`max_tokens must be at least 16 when
        // reasoning_effort is set`). Only treat `max_tokens` as the subject of
        // a budget floor/requirement — never a blanket catch-all for any body
        // mentioning both `reasoning_effort` and `max_tokens` (e.g.
        // `reasoning_effort is incompatible with max_tokens`).
        let maxTokensRequirement = #"(?:max_tokens|max_completion_tokens|max\s+tokens|max\s+completion\s+tokens)\b[^.;\n]{0,60}?(?:must\s+be\s+(?:at\s+least|>=|greater\s+than|positive|non[- ]zero)|is\s+required|are\s+required|must\s+be\s+specified|cannot\s+be\s+(?:less\s+than|zero|0\b)|should\s+be\s+(?:at\s+least|>=|greater\s+than)|needs?\s+to\s+be\s+(?:at\s+least|>=|greater\s+than)|minimum\s+(?:of\s+)?\d+|>=\s*\d+|greater\s+than\s+(?:or\s+equal\s+to\s+)?\d+)"#
        return message.range(of: maxTokensRequirement, options: .regularExpression) != nil
    }

    /// Picks a `reasoning_effort` value from `options` for a summarizer pass,
    /// or nil when the ladder offers nothing to send.
    ///
    /// Summarization wants the least reasoning that still writes a faithful
    /// digest: reasoning tokens share `max_tokens` with the summary, and
    /// SubQ documents `low` for short answers and extraction. Preference
    /// order is `low`, then `medium`, then `minimal` (Fireworks' global enum
    /// omits `minimal` and 400s on it before mapping), then `high`, then the
    /// first non-`none` option in canonical order (`none` is only used when
    /// it is the ONLY option). Never invents a value outside `options` --
    /// Synthetic's `["low", "medium", "xhigh"]` must never receive `"high"`.
    public static func summarizerEffort(fromOptions options: [String]) -> String? {
        let ordered = CloudReasoningVocabulary.canonicalOrder(options)
        guard !ordered.isEmpty else { return nil }
        for preferred in ["low", "medium", "minimal", "high"] where ordered.contains(preferred) {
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
    /// and therefore demands two known values): a retry can use a single
    /// named supported value (`Input should be 'low'`, `Only 'low' is
    /// supported`, `Supported values are: max`), a list that appears before
    /// `param` in a JSON envelope, or a template message like `Unexpected
    /// reasoning effort high. Supported types are xhigh (default), medium,
    /// and low.` Candidates are read ONLY from list-introducing segments
    /// (never `field:`/`value:` trailers), exclude field spellings, type
    /// words, and the sentinel, and always have the rejected value removed.
    /// Returns nil when the body names no accepted values.
    public static func acceptedEfforts(fromRefusalBody body: String) -> [String]? {
        guard namesReasoningEffortField(body) else { return nil }
        let envelope = reasoningEnvelope(from: body)
        let message = reasoningMessageText(from: body)
        if isExplicitFieldRefusal(
            message: message,
            code: envelope?.code,
            locations: envelope?.locations ?? []
        ) {
            return nil
        }
        let rejected = rejectedValues(message: message, envelope: envelope)
        for (segment, explicit) in listSegments(in: message, includeFieldTail: true) {
            let parsed = tokens(in: segment)
            let kept = parsed.all.filter { !rejected.contains($0) }
            let knownKept = kept.filter { CloudReasoningVocabulary.canonical.contains($0) }
            // An explicitly announced list may name a single supported value
            // (including an unknown one the provider quoted); an unannounced
            // field tail still needs at least two known values so prose is
            // never mistaken for a ladder.
            if explicit {
                if !kept.isEmpty, (!knownKept.isEmpty || kept.count == 1) {
                    return CloudReasoningVocabulary.canonicalOrder(kept)
                }
            } else if knownKept.count >= 2 {
                return CloudReasoningVocabulary.canonicalOrder(kept)
            }
        }
        // "Only 'low' is supported" names one value without a list marker.
        if let regex = try? NSRegularExpression(
            pattern: #"only\s+['"`]([a-z][a-z0-9_-]*)['"`]\s+is\s+(?:supported|allowed)"#
        ) {
            let nsRange = NSRange(message.startIndex..<message.endIndex, in: message)
            if let match = regex.firstMatch(in: message, range: nsRange),
               match.numberOfRanges > 1,
               let range = Range(match.range(at: 1), in: message) {
                let word = String(message[range]).lowercased()
                if !isExcludedToken(word), !rejected.contains(word) {
                    return [word]
                }
            }
        }
        return nil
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
