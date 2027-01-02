//
//  CloudChatTypes.swift
//  DynaMoE
//
//  Wire types, stream parser, failures, and message assembly for connected
//  cloud providers. Pure values and pure functions only: the networking
//  lives in CloudChatClient.swift, so every mapping below is unit-testable
//  without a network or a running server.
//

import Foundation

// MARK: - Wire Messages

/// One assistant function call in the OpenAI Chat-Completions shape
/// (`{"id":"call_…","type":"function","function":{"name":…,"arguments":"<json>"}}`).
/// `arguments` is the provider's raw JSON string, exactly as emitted.
public nonisolated struct CloudChatToolCall: Codable, Equatable, Sendable {
    public struct Function: Codable, Equatable, Sendable {
        public let name: String
        public let arguments: String

        public init(name: String, arguments: String) {
            self.name = name
            self.arguments = arguments
        }
    }

    public let id: String
    public let type: String
    public let function: Function

    public init(id: String, name: String, arguments: String) {
        self.id = id
        self.type = "function"
        self.function = Function(name: name, arguments: arguments)
    }
}

/// One Chat-Completions message. `content` is nil for an assistant turn that
/// only issued tool calls, and `toolCalls`/`toolCallId` carry the OpenAI
/// tool-exchange shape so a reloaded conversation replays faithfully.
///
/// Images ride as `imageParts` (data URLs) and change only the *shape* of
/// `content` on the wire: with parts it is encoded as
/// `[{"type":"text",…},{"type":"image_url","image_url":{"url":…}}]`, without
/// them as a bare string, byte-identical to the pre-image request. That keeps
/// every text-only turn (and every existing request-shape test) unchanged.
public nonisolated struct CloudChatMessage: Codable, Equatable, Sendable {
    public let role: String
    public let content: String?
    public let toolCalls: [CloudChatToolCall]?
    public let toolCallId: String?
    /// Data URLs for images attached to this message, in display order.
    public let imageParts: [String]?
    /// Metadata-only labels (`"[image: shot.png 1024×768 412 KB]"`) for prompt
    /// renders and request logs. Deliberately **not** encoded onto the wire: the
    /// provider gets the bytes, not our filenames.
    public let imageDescriptions: [String]?

    public init(
        role: String,
        content: String?,
        toolCalls: [CloudChatToolCall]? = nil,
        toolCallId: String? = nil,
        imageParts: [String]? = nil,
        imageDescriptions: [String]? = nil
    ) {
        self.role = role
        self.content = content
        self.toolCalls = toolCalls
        self.toolCallId = toolCallId
        self.imageParts = imageParts
        self.imageDescriptions = imageDescriptions
    }

    enum CodingKeys: String, CodingKey {
        case role, content
        case toolCalls = "tool_calls"
        case toolCallId = "tool_call_id"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.role = try container.decode(String.self, forKey: .role)
        self.content = try container.decodeIfPresent(String.self, forKey: .content)
        self.toolCalls = try container.decodeIfPresent([CloudChatToolCall].self, forKey: .toolCalls)
        self.toolCallId = try container.decodeIfPresent(String.self, forKey: .toolCallId)
        // Wire-only type: image bytes are rebuilt per turn from the session's
        // attachment refs, so a decoded message carries none. `encode(to:)` also
        // omits them on purpose. Persisting this type would need its own coder,
        // not these keys, because the OpenAI request shape forbids extra fields.
        self.imageParts = nil
        self.imageDescriptions = nil
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(role, forKey: .role)
        if let imageParts, !imageParts.isEmpty {
            var parts = container.nestedUnkeyedContainer(forKey: .content)
            if let content, !content.isEmpty {
                try parts.encode(WireContentPart.text(content))
            }
            for url in imageParts {
                try parts.encode(WireContentPart.image(url))
            }
        } else {
            try container.encodeIfPresent(content, forKey: .content)
        }
        try container.encodeIfPresent(toolCalls, forKey: .toolCalls)
        try container.encodeIfPresent(toolCallId, forKey: .toolCallId)
    }
}

/// One entry in the multi-part `content` array. Optional fields are omitted by
/// the synthesized encoder, so a text part carries no `image_url` and an image
/// part carries no `text`.
private nonisolated struct WireContentPart: Encodable {
    struct ImageURL: Encodable {
        let url: String
    }

    let type: String
    let text: String?
    let imageURL: ImageURL?

    enum CodingKeys: String, CodingKey {
        case type, text
        case imageURL = "image_url"
    }

    static func text(_ text: String) -> WireContentPart {
        WireContentPart(type: "text", text: text, imageURL: nil)
    }

    static func image(_ url: String) -> WireContentPart {
        WireContentPart(type: "image_url", text: nil, imageURL: ImageURL(url: url))
    }
}

/// A tool call assembled from a streamed `delta.tool_calls[]` fragment
/// sequence. Arguments arrive split across chunks, so they are only decoded
/// once the stream ends.
public nonisolated struct CloudToolCall: Equatable, Sendable {
    public let id: String
    public let name: String
    public let argumentsJSON: String

    public init(id: String, name: String, argumentsJSON: String) {
        self.id = id
        self.name = name
        self.argumentsJSON = argumentsJSON
    }
}

// MARK: - Sampling

/// What a provider is willing to be told about prompt caching.
///
/// The prefix is byte-identical on every step of an agent run either way; the
/// difference is whether the request ASKS for the reuse. `affinity` is the
/// safe default: two custom `x-…` headers, which HTTP requires a server to
/// ignore when it does not know them, so under the protocol they change
/// nothing for an endpoint that does not route on them. A gateway that rejects
/// unrecognised headers anyway is not conforming, so the request path retries
/// once without them — but only when the rejection body NAMES a header, which
/// is the one signal that separates "we do not take this header" from every
/// other request-shape complaint. `none` is for an endpoint known to reject
/// them, and skips the wasted round trip. `openAI` adds `prompt_cache_key`,
/// the documented OpenAI routing hint, and is opt-in because a strict
/// compatible endpoint is allowed to reject unknown body fields (the request
/// path retries once without it if that happens).
public nonisolated enum CloudCacheHints: String, Codable, Equatable, Hashable, Sendable, CaseIterable {
    /// Send nothing. For an endpoint that is known to reject extra headers.
    case none
    /// Session-affinity headers only.
    case affinity
    /// Affinity headers plus `prompt_cache_key`.
    case openAI

    /// An unrecognised spelling decodes to the safe default rather than
    /// failing the whole provider record. The value lives in hand-editable
    /// JSON and a newer build may write one this build does not know; losing
    /// the provider from the list over a label is worse than falling back to
    /// headers every HTTP server is free to ignore. A value that is not even a
    /// string (`"cacheHints": 1`) takes the same path: refusing to decode it
    /// would drop the provider for a field the fallback already answers.
    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = (try? container.decode(String.self)) ?? ""
        self = CloudCacheHints(rawValue: raw) ?? .affinity
    }

    /// A session-affinity header is what lets a router keep one conversation on
    /// one replica, which is the only way an automatic per-instance prefix
    /// cache ever hits.
    public var sendsAffinityHeaders: Bool { self != .none }

    /// `prompt_cache_key` is an OpenAI-documented field; other compatible
    /// endpoints may ignore it or reject the body, so it is opt-in.
    public var sendsPromptCacheKey: Bool { self == .openAI }

    public var displayName: String {
        switch self {
        case .none: return "Off"
        case .affinity: return "Session affinity"
        case .openAI: return "Session affinity + cache key"
        }
    }
}

/// Sampling knobs the OpenAI-compatible surface understands. DynaMoE also
/// samples with Min-P, Top-K, and a repetition penalty; remote providers do
/// not expose those, so they are deliberately not forwarded (same silent-gap
/// contract the Apple Foundation Model path documents).
public nonisolated struct CloudChatGenerationParams: Equatable, Sendable {
    public var temperature: Double?
    public var topP: Double?
    public var presencePenalty: Double?
    public var maxTokens: Int?
    /// Optional stop sequences forwarded as the OpenAI-compatible `stop` field.
    public var stop: [String]?
    /// Stable per-conversation identifier carrying the cache hint. Hashed
    /// before it leaves the machine (see `CloudSessionKey`) so a provider never
    /// receives a raw DynaMoE session UUID.
    public var sessionKey: String?
    /// The provider's own reasoning-effort spelling ("low", "max", "none").
    /// nil omits the field entirely, which is the only correct meaning of
    /// "default": the provider decides, not a guessed value. Deliberately a
    /// string rather than `ThinkingEffort`: a provider names values the
    /// engine's two-level enum cannot represent.
    public var reasoningEffort: String?
    /// Where `reasoningEffort` came from, in the one case that matters: an
    /// operator override is a claim about the MODEL, so the process-lifetime
    /// latch learned from one earlier refusal must not quietly drop it. The
    /// menu would keep showing the override while the wire carried nothing,
    /// which is a disagreement no operator can see.
    public var reasoningEffortFromOverride: Bool

    public init(
        temperature: Double? = nil,
        topP: Double? = nil,
        presencePenalty: Double? = nil,
        maxTokens: Int? = nil,
        stop: [String]? = nil,
        sessionKey: String? = nil,
        reasoningEffort: String? = nil,
        reasoningEffortFromOverride: Bool = false
    ) {
        self.temperature = temperature
        self.topP = topP
        self.presencePenalty = presencePenalty
        self.maxTokens = maxTokens
        self.stop = stop
        self.sessionKey = sessionKey
        self.reasoningEffort = reasoningEffort
        self.reasoningEffortFromOverride = reasoningEffortFromOverride
    }
}

/// The opaque value a provider sees instead of a conversation UUID.
///
/// Cache affinity only needs the value to be stable for one conversation and
/// unlikely to collide, so it is a 64-bit FNV-1a digest in hex: no dependency,
/// no key material, and nothing that identifies the user or the machine. It is
/// deliberately not the session UUID — that would write the app's identifiers
/// into a third party's logs for no benefit.
public nonisolated enum CloudSessionKey {
    public static func hashed(_ sessionId: UUID) -> String {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        for byte in sessionId.uuidString.lowercased().utf8 {
            hash ^= UInt64(byte)
            hash = hash &* 0x0000_0100_0000_01B3
        }
        return String(hash, radix: 16)
    }
}

// MARK: - Usage & Results

/// The usage block a provider reports at the end of a stream.
///
/// `cachedTokens` is the part of `promptTokens` the provider served from its
/// prompt cache. It is the single number that tells a multi-step agent run
/// apart from a conversation that re-prefills everything: the same prompt
/// costs a fraction as much when most of it is a cache read. Three wire shapes
/// carry it — OpenAI's nested `prompt_tokens_details.cached_tokens`, DeepSeek's
/// top-level `prompt_cache_hit_tokens`, and Anthropic's
/// `cache_read_input_tokens` — so all three are decoded here rather than
/// guessed at the call site.
public nonisolated struct CloudUsage: Codable, Equatable, Sendable {
    public let promptTokens: Int?
    public let completionTokens: Int?
    public let totalTokens: Int?
    /// Input tokens served from the provider's prompt cache.
    public let cachedTokens: Int?
    /// Tokens written into the provider's cache by this request
    /// (Anthropic-style providers bill this separately from a cache read,
    /// and at a premium the price list can record as `cache_write_input`).
    public let cacheWriteTokens: Int?
    /// Completion tokens the provider spent on hidden reasoning.
    ///
    /// The wire spellings are OpenAI's
    /// `completion_tokens_details.reasoning_tokens`, the Responses shape's
    /// `output_tokens_details.reasoning_tokens`, and a top-level
    /// `reasoning_tokens` / `thinking_tokens` some compatible gateways publish.
    /// These tokens are part of the reply's BILLED completion, so pricing sees
    /// the full completion count. They are NOT part of the context the next
    /// request carries: the cloud assembler never replays prior
    /// `thinkingContent`, so `contextCompletionTokens` subtracts them and the
    /// header odometer reports what the provider will actually be sent.
    public let reasoningTokens: Int?

    /// Whether `promptTokens` was rebuilt from Anthropic's three-way split,
    /// i.e. whether the wire `input_tokens` column was the UNCACHED share
    /// rather than the prompt total.
    ///
    /// It describes how the block was DECODED, which is the one thing a stream
    /// holding several usage blocks has to know: a later block that repeats
    /// `input_tokens` without the cache columns cannot be compared with — or
    /// laid over — a total that included them (`merging`).
    var inputTokensExcludeCache: Bool

    /// Whether the prompt count came from the wire's `input_tokens` rather than
    /// from `prompt_tokens`. Both spellings exist, and only this one can be an
    /// uncached share; it is what lets `merging` recognise a later block that
    /// repeats the column without repeating the cache split.
    var inputTokensFromInputColumn: Bool

    public init(
        promptTokens: Int? = nil,
        completionTokens: Int? = nil,
        totalTokens: Int? = nil,
        cachedTokens: Int? = nil,
        cacheWriteTokens: Int? = nil,
        reasoningTokens: Int? = nil
    ) {
        self.promptTokens = promptTokens
        self.completionTokens = completionTokens
        self.totalTokens = totalTokens
        self.cachedTokens = cachedTokens
        self.cacheWriteTokens = cacheWriteTokens
        self.reasoningTokens = reasoningTokens
        self.inputTokensExcludeCache = false
        self.inputTokensFromInputColumn = false
    }

    /// The completion tokens that remain in the conversation for the next
    /// request: everything except reasoning the provider did not retain in its
    /// own history. Nil when the completion count itself is absent.
    ///
    /// The header odometer answers "how much of the window is used, so how much
    /// is left", so it must count what the NEXT request will carry. The cloud
    /// assembler never replays prior `thinkingContent`, so reasoning is not in
    /// that prompt and must not be in the figure.
    ///
    /// When the provider publishes a reasoning column, that count is used.
    /// Gateways that stream `reasoning_content` but report only
    /// `completion_tokens` leave the reasoning column absent; callers that
    /// know how much hidden reasoning the turn produced pass a scaled
    /// estimate through `carriedCompletionTokens(estimatedHiddenReasoningTokens:)`
    /// instead. An explicitly reported zero is trusted as zero.
    public var contextCompletionTokens: Int? {
        carriedCompletionTokens()
    }

    /// The carried completion with a fallback hidden-reasoning deduction for
    /// providers that omit a reasoning token count.
    public func carriedCompletionTokens(
        estimatedHiddenReasoningTokens: Int? = nil
    ) -> Int? {
        guard let completionTokens else { return nil }
        let hidden: Int
        if let reasoningTokens {
            hidden = max(0, reasoningTokens)
        } else if let estimatedHiddenReasoningTokens {
            hidden = max(0, estimatedHiddenReasoningTokens)
        } else {
            hidden = 0
        }
        return max(0, completionTokens - hidden)
    }

    /// Fraction of the prompt served from cache, 0...1, or nil when the
    /// provider reported no cache split at all. A reported zero is a real
    /// answer ("nothing was cached"); silence is not.
    public var cacheReadFraction: Double? {
        guard let promptTokens, promptTokens > 0, let cachedTokens else { return nil }
        return Double(min(cachedTokens, promptTokens)) / Double(promptTokens)
    }

    /// Equality is the NUMBERS, not the wire shape they arrived in.
    ///
    /// `inputTokensExcludeCache` and `inputTokensFromInputColumn` describe how a
    /// block was decoded, so two blocks carrying the same counts from different
    /// dialects are the same usage. The synthesized memberwise comparison made
    /// them unequal, which is a trap for the next test or dedupe that compares
    /// usage blocks instead of reading their columns.
    public static func == (lhs: CloudUsage, rhs: CloudUsage) -> Bool {
        lhs.promptTokens == rhs.promptTokens
            && lhs.completionTokens == rhs.completionTokens
            && lhs.totalTokens == rhs.totalTokens
            && lhs.cachedTokens == rhs.cachedTokens
            && lhs.cacheWriteTokens == rhs.cacheWriteTokens
            && lhs.reasoningTokens == rhs.reasoningTokens
    }

    /// This block with `newer`'s columns laid over it, field by field.
    ///
    /// A stream can report usage more than once, and the later block is not
    /// obliged to repeat every column: some endpoints send a running
    /// `output_tokens` mid-stream and the prompt count only at the end (or the
    /// other way round). Replacing the accumulated block with the newest one
    /// dropped the columns the newest omitted, which silently turned a
    /// measured prompt and its cache split into the app's estimate — exactly
    /// where the cache reporting matters. A nil column means "not reported
    /// here", so it inherits the earlier value instead of erasing it.
    ///
    /// The prompt count is the exception a nil check cannot cover. Anthropic's
    /// `message_start` carries the cache columns and its `message_delta` may
    /// repeat `input_tokens` alone, which decodes to the UNCACHED share; laying
    /// that over a total that included the cached and written tokens shrinks
    /// the prompt by exactly the cache split, so the billed total and the
    /// `cached` figure beside it stop adding up. A later block that names no
    /// cache columns therefore leaves an earlier three-way split's total alone.
    ///
    /// The reasoning column follows the decoder's preference for a positive
    /// reading: a later chunk that sends an explicit zero (or omits the
    /// column) cannot erase an earlier positive count.
    public func merging(_ newer: CloudUsage) -> CloudUsage {
        // A later block that repeats `input_tokens` without a non-zero cache
        // split (either omitting the cache keys or emitting them as zero)
        // cannot replace an earlier Anthropic total or zero out its split. An
        // OpenAI-shaped `prompt_tokens` IS the total and still wins, as does an
        // `input_tokens` block carrying a positive cache count.
        let newerRepeatsInputWithoutSplit = newer.inputTokensFromInputColumn
            && !newer.inputTokensExcludeCache
            && (newer.cachedTokens ?? 0) == 0
            && (newer.cacheWriteTokens ?? 0) == 0
        let keepsEarlierSplit = inputTokensExcludeCache && newerRepeatsInputWithoutSplit
        let keepsEarlierPrompt = newer.promptTokens == nil || keepsEarlierSplit
        var merged = CloudUsage(
            promptTokens: keepsEarlierPrompt ? promptTokens : newer.promptTokens,
            completionTokens: newer.completionTokens ?? completionTokens,
            totalTokens: newer.totalTokens ?? totalTokens,
            cachedTokens: keepsEarlierSplit ? (cachedTokens ?? newer.cachedTokens) : (newer.cachedTokens ?? cachedTokens),
            cacheWriteTokens: keepsEarlierSplit ? (cacheWriteTokens ?? newer.cacheWriteTokens) : (newer.cacheWriteTokens ?? cacheWriteTokens),
            reasoningTokens: Self.mergedReasoningTokens(earlier: reasoningTokens, newer: newer.reasoningTokens)
        )
        merged.inputTokensExcludeCache = keepsEarlierPrompt
            ? inputTokensExcludeCache
            : newer.inputTokensExcludeCache
        merged.inputTokensFromInputColumn = keepsEarlierPrompt
            ? inputTokensFromInputColumn
            : newer.inputTokensFromInputColumn
        return merged
    }

    private static func mergedReasoningTokens(earlier: Int?, newer: Int?) -> Int? {
        if let newer, newer > 0 { return newer }
        if let earlier, earlier > 0 { return earlier }
        return newer ?? earlier
    }

    enum CodingKeys: String, CodingKey {
        case promptTokens = "prompt_tokens"
        case completionTokens = "completion_tokens"
        case totalTokens = "total_tokens"
        case promptTokensDetails = "prompt_tokens_details"
        case inputTokensDetails = "input_tokens_details"
        case cachedTokens = "cached_tokens"
        case promptCacheHitTokens = "prompt_cache_hit_tokens"
        case cacheReadInputTokens = "cache_read_input_tokens"
        case cacheCreationInputTokens = "cache_creation_input_tokens"
        case cacheWriteTokens = "cache_write_tokens"
        case inputTokens = "input_tokens"
        case outputTokens = "output_tokens"
        case completionTokensDetails = "completion_tokens_details"
        case outputTokensDetails = "output_tokens_details"
        case reasoningTokens = "reasoning_tokens"
        case thinkingTokens = "thinking_tokens"
    }

    private struct TokenDetails: Decodable {
        let cachedTokens: Int?
        let reasoningTokens: Int?

        enum CodingKeys: String, CodingKey {
            case cachedTokens = "cached_tokens"
            case reasoningTokens = "reasoning_tokens"
            case thinkingTokens = "thinking_tokens"
        }

        /// The same tolerance as `firstInt`: one stringified number inside a
        /// detail object must not cost the whole nested block.
        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            cachedTokens = Self.flexibleInt(container, .cachedTokens)
            reasoningTokens = Self.flexibleInt(container, .reasoningTokens)
                ?? Self.flexibleInt(container, .thinkingTokens)
        }

        private static func flexibleInt(
            _ container: KeyedDecodingContainer<CodingKeys>,
            _ key: CodingKeys
        ) -> Int? {
            if let value = try? container.decodeIfPresent(Int.self, forKey: key) {
                return value
            }
            if let text = try? container.decodeIfPresent(String.self, forKey: key) {
                return Int(text.trimmingCharacters(in: .whitespaces))
            }
            if let number = try? container.decodeIfPresent(Double.self, forKey: key),
               number.isFinite,
               number.magnitude < 9e15 {
                return Int(number.rounded())
            }
            return nil
        }
    }

    /// The first key that yields a count. A provider that spells a field
    /// differently, or stringifies its numbers, should not cost the whole
    /// usage block, so an unreadable key falls through to the next spelling
    /// instead of throwing. Numbers written as strings matter in practice:
    /// losing them marks a measured usage block as estimated.
    private static func firstInt(
        _ container: KeyedDecodingContainer<CodingKeys>,
        _ keys: [CodingKeys]
    ) -> Int? {
        for key in keys {
            if let value = try? container.decodeIfPresent(Int.self, forKey: key) {
                return value
            }
            if let text = try? container.decodeIfPresent(String.self, forKey: key),
               let value = Int(text.trimmingCharacters(in: .whitespaces)) {
                return value
            }
            if let number = try? container.decodeIfPresent(Double.self, forKey: key),
               number.isFinite,
               number.magnitude < 9e15 {
                return Int(number.rounded())
            }
        }
        return nil
    }

    /// Adds wire counts without trapping. A broken or hostile usage block can
    /// carry `Int.max` in every column; an overflow is clamped, never a crash.
    private static func summed(_ values: [Int]) -> Int {
        values.reduce(0) { total, value in
            let (sum, overflow) = total.addingReportingOverflow(max(0, value))
            return overflow ? Int.max : sum
        }
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let details = try? container.decodeIfPresent(TokenDetails.self, forKey: .promptTokensDetails)
        let inputDetails = try? container.decodeIfPresent(TokenDetails.self, forKey: .inputTokensDetails)
        let completionDetails = try? container.decodeIfPresent(TokenDetails.self, forKey: .completionTokensDetails)
        let outputDetails = try? container.decodeIfPresent(TokenDetails.self, forKey: .outputTokensDetails)
        let openAIPrompt = Self.firstInt(container, [.promptTokens])
        let inputTokens = Self.firstInt(container, [.inputTokens])
        // The nested detail is the documented OpenAI spelling and wins over a
        // stray flat `cached_tokens`, which is a generic column some
        // compatible endpoints use for something else. DeepSeek's dedicated
        // top-level name still wins over both, and Anthropic's column is its
        // own protocol's only spelling. The Anthropic names are read once so
        // the dialect check below can ask what they SAY, not only whether the
        // keys exist.
        let anthropicCacheRead = Self.firstInt(container, [.cacheReadInputTokens])
        let anthropicCacheWrite = Self.firstInt(container, [.cacheCreationInputTokens])
        let cachedCandidates = [
            Self.firstInt(container, [.promptCacheHitTokens]),
            details?.cachedTokens,
            inputDetails?.cachedTokens,
            anthropicCacheRead,
            Self.firstInt(container, [.cachedTokens])
        ].compactMap { $0 }
        let cachedTokens = cachedCandidates.first(where: { $0 > 0 })
            ?? cachedCandidates.first(where: { $0 >= 0 })
            ?? cachedCandidates.first
        let cacheWriteCandidates = [
            anthropicCacheWrite,
            Self.firstInt(container, [.cacheWriteTokens])
        ].compactMap { $0 }
        let cacheWriteTokens = cacheWriteCandidates.first(where: { $0 > 0 })
            ?? cacheWriteCandidates.first(where: { $0 >= 0 })
            ?? cacheWriteCandidates.first
        // Anthropic splits the prompt three ways: `input_tokens` is only the
        // share that was neither read from nor written to its cache, and the
        // other two columns carry the rest. Its `usage` block is recognised by
        // those Anthropic-only cache keys, so a provider that publishes
        // `input_tokens` as the total (OpenAI's Responses shape) keeps that
        // meaning when no cache columns ride beside it. Normalising to the
        // total here is what lets `CloudPricing` subtract a cache read without
        // clamping the prompt to zero.
        //
        // The signal is a cache column with a NON-ZERO value, not the key's
        // presence. Some OpenAI-shaped gateways emit the Anthropic spelling as
        // an explicit zero while publishing `input_tokens` as the total;
        // treating that zero as proof normalised 1,000 (total) + 600 (cached
        // detail) + 0 into 1,600 and billed a prompt the provider never had.
        // A zero column also carries no split to normalise: the total is
        // already the answer. No transport this app speaks publishes
        // `input_tokens` as a total beside a POSITIVE Anthropic column:
        // Anthropic defines the field as the uncached share, and an
        // OpenAI-shaped response uses `prompt_tokens` for the total, which
        // wins above. A provider that ever does needs an explicit flavor
        // signal, not a second heuristic on which keys happen to be present.
        let usesAnthropicCacheColumns = openAIPrompt == nil
            && inputTokens != nil
            && ((anthropicCacheRead ?? 0) > 0 || (anthropicCacheWrite ?? 0) > 0)
        if usesAnthropicCacheColumns, let inputTokens {
            self.promptTokens = Self.summed([inputTokens, cachedTokens ?? 0, cacheWriteTokens ?? 0])
        } else {
            self.promptTokens = (openAIPrompt ?? inputTokens).map { max(0, $0) }
        }
        self.inputTokensExcludeCache = usesAnthropicCacheColumns
        self.inputTokensFromInputColumn = openAIPrompt == nil && inputTokens != nil
        self.completionTokens = Self.firstInt(container, [.completionTokens, .outputTokens])
            .map { max(0, $0) }
        self.totalTokens = Self.firstInt(container, [.totalTokens]).map { max(0, $0) }
        self.cachedTokens = cachedTokens.map { max(0, $0) }
        self.cacheWriteTokens = cacheWriteTokens.map { max(0, $0) }
        let reasoningCandidates = [
            completionDetails?.reasoningTokens,
            outputDetails?.reasoningTokens,
            Self.firstInt(container, [.reasoningTokens]),
            Self.firstInt(container, [.thinkingTokens])
        ].compactMap { $0 }
        self.reasoningTokens = reasoningCandidates.first(where: { $0 > 0 })
            ?? reasoningCandidates.first(where: { $0 >= 0 })
            ?? reasoningCandidates.first
            .map { max(0, $0) }
    }

    /// Encodes the canonical OpenAI shape. Nothing in the app persists a usage
    /// block, so this exists only so the type stays round-trippable in tests.
    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encodeIfPresent(promptTokens, forKey: .promptTokens)
        try container.encodeIfPresent(completionTokens, forKey: .completionTokens)
        try container.encodeIfPresent(totalTokens, forKey: .totalTokens)
        if let cachedTokens {
            var details = container.nestedContainer(keyedBy: TokenDetails.CodingKeys.self, forKey: .promptTokensDetails)
            try details.encode(cachedTokens, forKey: .cachedTokens)
        }
        if let reasoningTokens {
            var details = container.nestedContainer(keyedBy: TokenDetails.CodingKeys.self, forKey: .completionTokensDetails)
            try details.encode(reasoningTokens, forKey: .reasoningTokens)
        }
        try container.encodeIfPresent(cacheWriteTokens, forKey: .cacheCreationInputTokens)
    }
}

/// One streamed turn's collected result.
///
/// `terminated` says the stream reached a marker the protocol defines as the
/// end of a completion — the `[DONE]` sentinel or a non-nil `finish_reason`.
/// A connection that closes cleanly in the middle of a reply looks identical
/// to a finished one at the transport level, and the difference matters where
/// the text is about to delete something: a summary committed from a partial
/// answer permanently removes the messages it never covered.
public nonisolated struct CloudTurnResult: Equatable, Sendable {
    public let text: String
    public let thinking: String
    public let finishReason: String?
    public let usage: CloudUsage?
    public let toolCalls: [CloudToolCall]
    /// Whether the stream ended with a terminal marker. Defaults to true so a
    /// hand-built result in a test or a non-streaming source is not reported
    /// as truncated by omission.
    public let terminated: Bool

    public init(
        text: String,
        thinking: String,
        finishReason: String?,
        usage: CloudUsage?,
        toolCalls: [CloudToolCall] = [],
        terminated: Bool = true
    ) {
        self.text = text
        self.thinking = thinking
        self.finishReason = finishReason
        self.usage = usage
        self.toolCalls = toolCalls
        self.terminated = terminated
    }
}

/// One collected text completion (compaction's summarizer passes). The usage
/// rides along because those requests are billed like any other: a summary
/// whose cost vanished would make the session's spend disagree with the
/// provider's invoice.
///
/// `finishReason` is the provider's own reason for stopping. It exists so a
/// caller can tell a finished summary from one that was cut off: `length` and
/// `max_tokens` mean the text ran out of budget, and a compaction that
/// committed it would delete messages the summary never covered.
/// `CloudFinishDisposition` classifies the reason; `finishedCleanly` is the
/// allowlist the destructive path checks.
public nonisolated struct CloudTextCompletion: Equatable, Sendable {
    public let text: String
    public let usage: CloudUsage?
    public let finishReason: String?

    public init(text: String, usage: CloudUsage?, finishReason: String? = nil) {
        self.text = text
        self.usage = usage
        self.finishReason = finishReason
    }

    /// Whether the provider stopped because the reply ran out of budget.
    public var stoppedAtOutputLimit: Bool {
        CloudFinishDisposition(finishReason: finishReason) == .outputLimit
    }

    /// Whether the reply is known to be the whole answer.
    ///
    /// Deliberately the ALLOWLIST, not "anything but `length`": only the
    /// spellings this app recognises as a finished reply count, and an unknown
    /// reason is treated as a cut-off. That direction is the safe one where the
    /// answer decides whether a compaction may delete messages — a dialect that
    /// says `MAX_TOKENS` or `content_filter` must not be read as "done" just
    /// because it is not one of the two words the app knows.
    ///
    /// A nil reason counts as complete: a stream only yields a result once it
    /// saw `[DONE]` or a `finish_reason`, so an absent reason means the
    /// protocol's own end marker arrived, which is the strongest completion
    /// signal there is (`CloudTurnResult.terminated`). A connection that closed
    /// with neither is refused before a completion is built.
    public var finishedCleanly: Bool {
        finishReason == nil || CloudFinishDisposition(finishReason: finishReason) == .complete
    }
}

/// What a provider's `finish_reason` says about the text it accompanied.
///
/// Both wire dialects are covered (`length`/`max_tokens`, and Anthropic's
/// `end_turn`/`stop_sequence`/`tool_use`), matched case-insensitively after
/// trimming, because a compatible endpoint is free to spell its own reason and
/// the old exact-match test read `MAX_TOKENS` as a finished reply.
public nonisolated enum CloudFinishDisposition: Equatable, Sendable {
    /// The reply ended because the model finished (or handed off to a tool).
    case complete
    /// The reply ran out of its output budget.
    case outputLimit
    /// The provider stopped the reply for its own reason, so the text is not
    /// the answer that was asked for.
    case halted
    /// A reason this app does not recognise.
    case unrecognized

    /// The reasons on both protocols that mean "the model finished".
    static let completeReasons: Set<String> = [
        "stop", "end_turn", "stop_sequence", "tool_calls", "tool_use", "function_call"
    ]

    /// The reasons that mean the reply was stopped before the conversation
    /// ended, for a reason other than the output budget.
    static let haltedReasons: Set<String> = [
        "content_filter", "refusal", "pause_turn"
    ]

    static let outputLimitReasons: Set<String> = ["length", "max_tokens"]

    public init(finishReason: String?) {
        guard let finishReason else {
            self = .unrecognized
            return
        }
        let normalized = finishReason.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if Self.completeReasons.contains(normalized) {
            self = .complete
        } else if Self.outputLimitReasons.contains(normalized) {
            self = .outputLimit
        } else if Self.haltedReasons.contains(normalized) {
            self = .halted
        } else {
            self = .unrecognized
        }
    }
}

/// Everything one streamed cloud turn can report to the chat surface.
public nonisolated enum CloudTurnEvent: Equatable, Sendable {
    case started
    case thinkingDelta(String)
    case contentDelta(String)
    case finished(CloudTurnResult)
    case failed(CloudTurnFailure)

    /// Whether this event carries a failure.
    ///
    /// The chat loop reads a failure even after Stop, because a failure is the
    /// only thing that can say the request never left the Mac — and the cancel
    /// path prices everything it cannot prove was unsent. Text arriving after
    /// Stop belongs to a turn nobody is waiting for.
    public var isFailure: Bool {
        if case .failed = self { return true }
        return false
    }

    /// Whether this event ends a turn: a completed result or a failure.
    ///
    /// The chat loop treats these as readable after Stop, because a completed
    /// result still carries the provider's measured usage and a failure still
    /// carries the send classification. Deltas that arrive after Stop are not.
    public var isTerminal: Bool {
        if case .finished = self { return true }
        return isFailure
    }
}

// MARK: - Turn receipt

/// What the transport concluded about one turn, readable after its stream ends.
///
/// Stop cancels the consumer task, and a cancelled `for await` over an
/// `AsyncStream` ends immediately with no terminal event of any kind — the
/// repo's own cancellation case pins that. So the chat loop's only evidence
/// that a request never reached the provider (a 4xx refusal, an offline send,
/// a local encode fault) could not arrive exactly when the user pressed Stop,
/// and the cancel path priced the request anyway. A result that raced Stop was
/// dropped the same way, losing the provider's measured usage and cache split.
///
/// The transport writes its last classification here, and the caller reads it
/// after the loop instead of waiting for a delivery that may never happen. One
/// receipt belongs to one turn; every field is lock-guarded because the
/// transport writes from its own detached task. `spentRequest` is tri-state on
/// purpose: nil means the transport never reached a decision (a scripted one
/// that only yields events), which leaves the caller its conservative default.
public nonisolated final class CloudTurnReceipt: @unchecked Sendable {
    private let lock = NSLock()
    private var spent: Bool?
    private var terminalResult: CloudTurnResult?
    private var terminalFailure: CloudTurnFailure?
    private var retryAfter: Double?
    private var lastErrorBody: String?

    public init() {}

    /// The credential-redacted body of the terminal HTTP error (retained up
    /// to 64 KB, never cut to the display summary's 240 characters), when the
    /// failure came from a non-2xx response. `CloudTurnFailure.httpStatus`
    /// carries only the 240-character display summary for UI and logs; refusal
    /// parsers (output-cap recovery, reasoning ladders) read this so a cap or
    /// ladder past character 240 is not cut away. Nil for non-HTTP failures.
    public var errorBody: String? {
        lock.lock()
        defer { lock.unlock() }
        return lastErrorBody
    }

    /// Whether the request reached the provider's inference path, as far as
    /// the transport could tell. Nil when nothing decided it.
    public var spentRequest: Bool? {
        lock.lock()
        defer { lock.unlock() }
        return spent
    }

    /// The terminal result the provider produced, when it produced one before
    /// the stream was cut off. Present even when Stop discarded the event that
    /// carried it: the provider still measured the turn.
    public var result: CloudTurnResult? {
        lock.lock()
        defer { lock.unlock() }
        return terminalResult
    }

    /// The terminal failure the transport classified, when one arrived before
    /// the stream was cut off.
    public var failure: CloudTurnFailure? {
        lock.lock()
        defer { lock.unlock() }
        return terminalFailure
    }

    /// The provider's `Retry-After` for a refusal that carries one (a 429),
    /// already clamped by the transport. Nil when the header was absent or
    /// unparseable.
    public var retryAfterSeconds: Double? {
        lock.lock()
        defer { lock.unlock() }
        return retryAfter
    }

    func record(retryAfterSeconds seconds: Double) {
        lock.lock()
        retryAfter = seconds
        lock.unlock()
    }

    /// Records the redacted error body (up to 64 KB) for parser callers. Pass
    /// nil to clear it (e.g. when a later attempt succeeds). Call after
    /// `record(failure:)` so the failure does not clear it again.
    func record(errorBody body: String?) {
        lock.lock()
        lastErrorBody = body
        lock.unlock()
    }

    /// Records the transport's current answer. A later attempt or a terminal
    /// event can overwrite it; the last word describes the request the provider
    /// answered.
    func record(spent: Bool) {
        lock.lock()
        self.spent = spent
        lock.unlock()
    }

    /// Records a completed answer. A finished result is proof the prompt
    /// reached inference, so it also settles the billing question. Any failure
    /// an earlier attempt classified is cleared: a retry that succeeded ends
    /// the turn successfully, and a stale failure must not make the caller read
    /// a completed turn as an error.
    func record(result: CloudTurnResult) {
        lock.lock()
        spent = true
        terminalResult = result
        terminalFailure = nil
        lastErrorBody = nil
        lock.unlock()
    }

    /// Records a classified failure. `spentRequest` is the same distinction
    /// the event carries, so the receipt and the event cannot disagree. A
    /// stale error body from an earlier attempt is cleared; an HTTP failure's
    /// body is recorded AFTER this call via `record(errorBody:)`.
    func record(failure: CloudTurnFailure) {
        lock.lock()
        spent = failure.spentRequest
        terminalFailure = failure
        lastErrorBody = nil
        lock.unlock()
    }

    /// Whether this attempt already put text in front of the operator.
    ///
    /// A retry re-emits the turn from its beginning and the drawer only
    /// appends, so retrying over streamed text leaves a truncated prefix that
    /// is never corrected. The caller records a delta here as it forwards it,
    /// and refuses to retry once this is true.
    private var streamedText: Bool = false

    var streamedAnything: Bool {
        lock.lock()
        defer { lock.unlock() }
        return streamedText
    }

    func recordStreamedDelta() {
        lock.lock()
        streamedText = true
        lock.unlock()
    }
}

// MARK: - Failures

public nonisolated enum CloudTurnFailure: Equatable, Sendable, LocalizedError {
    case missingAPIKey(providerName: String)
    /// The key is stored but this build could not read it (dismissed dialog,
    /// locked keychain). Distinct from `missingAPIKey` because the fix differs.
    case credentialAccessDenied(providerName: String)
    /// The key still lives in the older keychain and has not been imported.
    case credentialNeedsImport(providerName: String)
    case unsupportedFlavor(flavor: String)
    case httpStatus(code: Int, summary: String)
    /// A failure below HTTP: no connection, a connection that died, or a local
    /// fault before the request could be encoded. `billed` says whether the
    /// provider could have processed the prompt. A transport error is not
    /// evidence of a send — the app produced one for "offline" and for a
    /// `JSONEncoder` throw before URLSession was touched — so the flag travels
    /// with the failure instead of being inferred from its case.
    case transport(String, billed: Bool)
    case invalidResponse(String)

    public var errorDescription: String? {
        switch self {
        case .missingAPIKey(let providerName):
            return "No API key is stored for \(providerName). Add one in Settings ▸ Cloud Providers."
        case .credentialAccessDenied(let providerName):
            return "DynaMoE could not read the stored \(providerName) API key. Approve the Keychain dialog (Always Allow) and send again, or re-enter the key in Settings ▸ Cloud Providers."
        case .credentialNeedsImport(let providerName):
            return "The \(providerName) API key is still in the older keychain. Open Settings ▸ Cloud Providers and choose Import stored credentials."
        case .unsupportedFlavor(let flavor):
            return "The \(flavor) API flavor is not implemented yet."
        case .httpStatus(let code, let summary):
            switch code {
            case 401, 403:
                return "Authentication failed (HTTP \(code)). Check the API key in Settings ▸ Cloud Providers."
            case 429:
                return "The provider is rate limiting requests (HTTP 429). Wait a moment, then send again."
            default:
                let detail = summary.trimmingCharacters(in: .whitespacesAndNewlines)
                return detail.isEmpty
                    ? "The provider returned HTTP \(code)."
                    : "The provider returned HTTP \(code): \(detail)"
            }
        case .transport(let message, let billed):
            // A failure the client classified as pre-send is not "reaching the
            // provider": the request never left the Mac, and saying otherwise
            // sends the reader looking at the wrong end of the connection.
            return billed
                ? "Network error reaching the provider: \(message)"
                : "The request could not be sent: \(message)"
        case .invalidResponse(let message):
            return message
        }
    }

    /// Whether this failure means the provider processed the prompt, and so
    /// billed for it.
    ///
    /// A missing or unreadable key, and a flavor with no implementation, fail
    /// before anything is built. A 4xx is a REJECTION: the provider refused the
    /// request without running the model — an expired key, an unknown model, a
    /// rate limit, a schema complaint — and none of those are invoiced. A 5xx
    /// and a malformed stream come back from a request the provider had
    /// already accepted, and a prompt that reached its inference path is
    /// charged whether or not the answer arrived. A transport failure carries
    /// its own answer because "the connection failed" can mean the request
    /// never left this Mac (`notConnectedToInternet`, a local encode throw) or
    /// that a request the provider had accepted died on the way back.
    ///
    /// The distinction is what stops the chat path reporting a spend for a turn
    /// the provider threw away — and, on the other side, from omitting the
    /// prompt of a turn it did process. It is the same posture the compaction
    /// path takes with `CloudCompactionFailure.spentRequest`.
    public var spentRequest: Bool {
        switch self {
        case .missingAPIKey, .credentialAccessDenied, .credentialNeedsImport, .unsupportedFlavor:
            return false
        case .httpStatus(let code, _):
            return code >= 500
        case .transport(_, let billed):
            return billed
        case .invalidResponse:
            return true
        }
    }

    /// Classifies an error thrown on the send path.
    ///
    /// The caller knows one thing this helper cannot: whether it had finished
    /// building and submitting the request. Before that point nothing left the
    /// Mac, so the request cannot have been billed; after it, only a failure
    /// that PROVES no connection was established is refunded. A timeout or a
    /// lost connection is billed, because both can happen after the provider
    /// accepted the prompt and under-reporting a real invoice is the error
    /// that cannot be corrected afterwards.
    public nonisolated static func transportFailure(
        _ error: Error,
        requestWasSent: Bool
    ) -> CloudTurnFailure {
        if let failure = error as? CloudTurnFailure { return failure }
        let billed = requestWasSent && !neverReachedProvider(error)
        return .transport(error.localizedDescription, billed: billed)
    }

    /// Whether a URL loading error happened before any HTTP request could be
    /// delivered: no route, no host, no DNS answer, no TLS session, or a
    /// connection policy that refused to open one at all. Each of these is a
    /// connection that never carried the prompt, so the provider had nothing to
    /// bill. Errors that can arrive after the request was sent (a timeout, a
    /// lost connection) are deliberately absent.
    ///
    /// The three policy codes — no cellular data, international roaming off,
    /// a call holding the connection — are pre-send on the same argument: the
    /// system declines to open a connection, so nothing reached the provider.
    /// Leaving them out priced each of those sends as if a prompt had arrived.
    nonisolated static func neverReachedProvider(_ error: Error) -> Bool {
        guard let urlError = error as? URLError else { return false }
        switch urlError.code {
        case .notConnectedToInternet,
             .cannotFindHost,
             .cannotConnectToHost,
             .dnsLookupFailed,
             .badURL,
             .unsupportedURL,
             .dataNotAllowed,
             .internationalRoamingOff,
             .callIsActive,
             .secureConnectionFailed,
             .serverCertificateUntrusted,
             .serverCertificateHasBadDate,
             .serverCertificateNotYetValid,
             .serverCertificateHasUnknownRoot,
             .clientCertificateRejected,
             .clientCertificateRequired,
             .appTransportSecurityRequiresSecureConnection:
            return true
        default:
            return false
        }
    }

    /// Whether any error a sent request can throw means it was billed.
    ///
    /// The summarizer path catches an arbitrary `Error`, not just this type:
    /// `completeText` reports a provider failure as `CloudTurnFailure` and an
    /// abandoned stream as `CancellationError`, and a pass that gave up
    /// mid-answer was still charged for its prompt. A raw URL loading error is
    /// classified the same way the transport classifies it — an offline or
    /// unroutable connection carried nothing — and everything else is treated
    /// as sent, because under-reporting a real invoice is the error that cannot
    /// be corrected afterwards.
    public nonisolated static func spentRequest(for error: Error) -> Bool {
        if let failure = error as? CloudTurnFailure { return failure.spentRequest }
        if let refusal = error as? CloudCompactionFailure { return refusal.spentRequest }
        // A `URLError` that proves the prompt never left the Mac was not
        // billed. This is the same predicate the transport uses, so a failure
        // that reached this path unclassified still gets the same answer.
        if let urlError = error as? URLError {
            return !neverReachedProvider(urlError)
        }
        return true
    }

    /// Whether a provider's 400/422 body is a context-window rejection rather
    /// than a schema or request-shape complaint. Providers word it differently,
    /// and the same status code covers "tools are unsupported", so the body has
    /// to decide which hint the chat surface shows.
    ///
    /// Combined prompt+output / total-token bounds and prompt-token bounds
    /// are read per clause (split on `;`, newlines, non-decimal periods, and
    /// parenthetical boundaries) so a trailing accounting note (`Total tokens
    /// include reasoning tokens.`) or schema complaint (`Input tokens must be
    /// a positive integer`) never turns a sampling/reasoning value refusal
    /// into a context overflow.
    public nonisolated static func indicatesContextOverflow(_ summary: String) -> Bool {
        let text = refusalMessageText(summary)
        let lower = text.lowercased()
        // Explicit overflow codes (`context_length_exceeded` in `error.code` or
        // in the message text) are unambiguous even when no message string is
        // present (`{"error":{"code":"context_length_exceeded"}}`).
        if lower.contains("context_length_exceeded") || lower.contains("context-length-exceeded") {
            return true
        }
        if let envelope = CloudReasoningProbe.errorEnvelope(from: summary),
           envelope.code == "context_length_exceeded" {
            return true
        }

        // Context markers are evaluated PER CLAUSE (`boundClauses` splits on
        // `;`, newlines, non-decimal periods, and parentheses), never over the
        // whole body: a trailing sentence or parenthetical stating the window
        // size (`Context window is 32768.`, `(context window is 32768)`,
        // `Maximum context length is 32768.`) after a sampling or
        // `reasoning_effort` value refusal is NOT an overflow complaint.
        let contextScopePattern = #"\bcontext[_ -]?(?:length|window|limit|range|size)\b|\bmaximum\s+context\b|\bsequence[_ -]?length\b|\bn_ctx\b"#
        let inputSumScopePattern = #"\b(?:input|prompt)[_ -]?(?:length|tokens?)\b[^.;\n]{0,40}?(?:and|plus|\+)\s*(?:max[_ -]?(?:completion[_ -]?)?tokens?)\b"#
        let overflowComplaintPattern = #"\bexceed(?:s|ed|ing)?\b|\btoo\s+(?:long|many|large)\b|\breduce\s+the\s+length\b|\bmaximum\s+context\s+(?:length|window|limit)\s+(?:is|of|:|=)\s*\d[\d,]*\s+tokens?\b|\bcontext[_ -]?(?:length|window|limit)\s+(?:must\s+be|cannot\s+exceed|can(?:not|'t)\s+exceed|should\s+not\s+exceed|is\s+limited\s+to)\b|\b(?:limit|maximum)\s+(?:of|is|:|=)\s*\d|\b(?:<=|=<|<|>=|=>|>|≤|≥)\s*\d|\b\d[\d,]*\s*(?:<=|=<|<|>=|=>|>|≤|≥)\s*\d|\bbetween\s+\d|\brange\b"#

        var previousClause: String? = nil
        for rawClause in boundClauses(in: lower) {
            // `output token limit` and `completion token limit` are reply-budget
            // caps, never context-window token limits.
            let clause = rawClause
                .replacingOccurrences(of: "output token limit", with: "output limit")
                .replacingOccurrences(of: "completion token limit", with: "completion limit")
            // Bare appositive context label `(context window)` right after
            // an explicit overflow/limit clause (`max_tokens exceeds the
            // limit of 8192 (context window)`) labels THAT limit as the
            // context window's limit. Never fires after a value refusal
            // (`Invalid value for temperature ... (context window)`).
            if clause.range(
                of: #"^\(?\s*context[_ -]?(?:window|length|limit)\s*\)?$"#,
                options: .regularExpression
            ) != nil {
                if let prev = previousClause,
                   prev.range(of: #"\bexceed(?:s|ed|ing)?\b|\btoo\s+(?:large|long|many)\b|\blimit\s+of\s+\d"#, options: .regularExpression) != nil,
                   prev.range(of: #"\b(?:temperature|top_p|presence_penalty|reasoning_effort)\b"#, options: .regularExpression) == nil {
                    return true
                }
                previousClause = clause
                continue
            }

            if namesCombinedTokenBound(clause) { return true }
            if namesInputScope(clause), hasTokenBoundMarker(clause) {
                // A bare `max_tokens is too large (input tokens limit: 8192)`
                // parenthetical with no comparison on input tokens is not an
                // input-token overflow complaint by itself unless it carries
                // an explicit bound/comparison on the input scope (`limit: N`
                // counts, bare `limit` after `max_tokens is too large` does not
                // unless input tokens are the subject of the bound).
                let inputSubjectBound = clause.range(
                    of: #"(?:input|prompt)\s+limit\s*(?:of|[:=]|is\b)|(?:input|prompt)[_ -]?(?:tokens?|length)\b[^.\n]{0,30}?(?:exceed|at\s+most|maximum|\bmax\b|<=|≥|≤|<|>(?!=)|less\s+than|no\s+more\s+than|up\s+to|too\s+long|too\s+large|too\s+many|between|\brange\b|\bsum\s+to\b|\bfit\s+within\b|limit\s+(?:of|is)\b)"#,
                    options: .regularExpression
                ) != nil
                if inputSubjectBound { return true }
            }

            // `prompt is too long` / `input is too long` / `too many tokens` /
            // `prompt token limit exceeded` name prompt overflow directly.
            if clause.range(
                of: #"\b(?:prompt|input)\s+(?:is\s+|was\s+)?too\s+long\b|\btoo\s+many\s+tokens\b|\b(?:prompt|input)\s+token\s+limit\s+(?:exceeded|reached)\b"#,
                options: .regularExpression
            ) != nil {
                return true
            }

            let hasContextScope = clause.range(of: contextScopePattern, options: .regularExpression) != nil
                || clause.range(of: inputSumScopePattern, options: .regularExpression) != nil
            previousClause = clause
            guard hasContextScope else { continue }
            // `context window exceeded` / `context length exceeded` / `context limit exceeded`.
            if clause.range(
                of: #"\bcontext[_ -]?(?:length|window|limit)\s+(?:is\s+|was\s+)?exceed(?:ed|s)?\b|\bexceed(?:s|ed)?\s+(?:the\s+)?(?:model'?s?\s+)?(?:maximum\s+)?context\b"#,
                options: .regularExpression
            ) != nil {
                return true
            }
            // A context scope word plus an overflow/bound complaint in the SAME clause.
            if clause.range(of: overflowComplaintPattern, options: .regularExpression) != nil {
                return true
            }
            // `token limit exceeded` / `token limit reached` (not output/completion).
            if clause.range(
                of: #"\btoken\s+limit\s+(?:exceeded|reached)\b|\bexceed(?:s|ed)?\s+(?:the\s+)?token\s+limit\b"#,
                options: .regularExpression
            ) != nil {
                return true
            }
        }
        return false
    }

    /// Human-readable message text for refusal classifiers: extracted
    /// `error.message` / `detail[].msg` strings when `summary` is a JSON error
    /// envelope (so `"param":"max_tokens"` or `loc` strings never license a
    /// match across JSON keys), otherwise `summary` itself. Preserves case
    /// because `messageText(from:)` lowercases.
    nonisolated static func refusalMessageText(_ summary: String) -> String {
        if let envelope = CloudReasoningProbe.errorEnvelope(from: summary),
           !envelope.message.isEmpty {
            return envelope.message
        }
        return summary
    }
    /// Budget-scoped text for `max_tokens` / `max_completion_tokens` refusal
    /// parsing, mirroring `CloudReasoningProbe.reasoningEnvelope` and
    /// `samplingFieldNamedInLocation`:
    /// - Non-JSON bodies are returned unchanged.
    /// - When `detail[]` items name `max_tokens` / `max_completion_tokens` in
    ///   `loc`, ONLY those items contribute (`max_tokens <msg>` per item, plus
    ///   `ctx.le` / `ctx.lt` when present). Sibling `temperature` / `top_p`
    ///   items never merge in, in either key order.
    /// - When `detail[]` items name only OTHER request fields, returns `""`
    ///   (never bridge `max_tokens` from a sibling or `param`).
    /// - For `error` / top-level envelopes: if `message` names a budget field,
    ///   returns `message`. Otherwise, when `param` names `max_tokens` /
    ///   `max_completion_tokens` and `message` names no OTHER request field,
    ///   prefixes the message with `max_tokens` so
    ///   `{"message":"Input should be less than or equal to 8192","param":"max_tokens"}`
    ///   recovers to 8,192. If `message` names another field, returns `message`
    ///   unchanged (unscoped).
    nonisolated static func budgetScopedMessageText(_ summary: String) -> String {
        guard let data = summary.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return summary }

        func locationString(_ item: [String: Any]) -> String? {
            if let loc = item["loc"] as? [Any] {
                return loc.map { String(describing: $0) }.joined(separator: ".")
            }
            return item["loc"] as? String
        }
        func namesBudgetField(_ text: String) -> Bool {
            let l = text.lowercased()
            return l.range(
                of: #"\bmax_tokens\b|\bmax_completion_tokens\b|\bmax[_ -]completion[_ -]tokens?\b|\bmax[_ -]tokens\b"#,
                options: .regularExpression
            ) != nil
        }
        func namesOtherRequestField(_ text: String) -> Bool {
            let l = text.lowercased()
            let others = [
                "temperature", "top_p", "top-p", "top p", "presence_penalty",
                "presence penalty", "frequency_penalty", "frequency penalty",
                "reasoning_effort", "reasoning effort", "prompt_cache_key",
                "stream_options", "tool_choice", "response_format"
            ]
            return others.contains { l.contains($0) }
        }

        if let detail = object["detail"] as? [[String: Any]], !detail.isEmpty {
            let namingBudget = detail.filter { item in
                guard let loc = locationString(item) else { return false }
                return namesBudgetField(loc)
            }
            if !namingBudget.isEmpty {
                var parts: [String] = []
                for item in namingBudget {
                    let msg = item["msg"] as? String ?? ""
                    var piece = "max_tokens \(msg)"
                    if let ctx = item["ctx"] as? [String: Any] {
                        if let le = ctx["le"] as? Int {
                            piece += " <= \(le)"
                        } else if let lt = ctx["lt"] as? Int {
                            piece += " < \(lt)"
                        }
                    }
                    parts.append(piece)
                }
                return parts.joined(separator: "; ")
            }
            let anyUnscoped = detail.contains { item in
                guard let loc = locationString(item), !loc.isEmpty else { return true }
                let l = loc.lowercased()
                let known = ["temperature", "top_p", "presence_penalty", "frequency_penalty",
                             "reasoning_effort", "messages", "model", "tools", "stream", "n", "stop"]
                return !known.contains(where: { l.contains($0) })
            }
            if !anyUnscoped { return "" }
        }

        var message = ""
        var param: String? = nil
        if let error = object["error"] as? [String: Any] {
            message = error["message"] as? String ?? ""
            param = error["param"] as? String
        } else if let error = object["error"] as? String {
            message = error
        }
        if message.isEmpty, let topMessage = object["message"] as? String {
            message = topMessage
        }
        if param == nil { param = object["param"] as? String }

        if namesBudgetField(message) {
            return message
        }
        if let param, namesBudgetField(param), !namesOtherRequestField(message) {
            return "max_tokens \(message)"
        }
        return message
    }

    /// Whether a budget-scoped clause states a FLOOR (`>= N`, `> N`,
    /// `greater than N`, `at least N`) rather than an upper cap. Floors are
    /// never output caps: halving `max_tokens` moves AWAY from a floor.
    nonisolated static func statesMaxTokensFloor(_ clause: String) -> Bool {
        let lower = clause.lowercased()
        let symbolicFloor = #"(?:max[_ -]?(?:completion[_ -]?)?tokens?|output\s+tokens?)\s*(?::|=|must\s+be|is|should\s+be)?\s*(?:>=|=>|>(?!=)|≥)\s*\d"#
        if lower.range(of: symbolicFloor, options: .regularExpression) != nil {
            return true
        }
        // `at least N` / `greater than N` / `more than N` after the budget field,
        // excluding negated upper bounds (`cannot be greater than N`).
        let floorTail = #"(?:at\s+least|greater\s+than|more\s+than)\s+\d"#
        guard let tailRange = lower.range(of: floorTail, options: .regularExpression) else { return false }
        let beforeTail = String(lower[..<tailRange.lowerBound])
        if beforeTail.range(
            of: #"(?:cannot|can't|must\s+not|should\s+not|may\s+not|not|no)\s+(?:be\s+)?$"#,
            options: .regularExpression
        ) != nil {
            return false
        }
        let fieldBefore = #"(?:max[_ -]?(?:completion[_ -]?)?tokens?|output\s+tokens?)\b[^.;\n()]{0,40}$"#
        return beforeTail.range(of: fieldBefore, options: .regularExpression) != nil
    }

    /// Whether a provider's 400/422 body is refusing the size of the REPLY
    /// budget rather than the prompt.
    ///
    /// `max_tokens` is a ceiling, so a provider that publishes no output cap
    /// can still refuse a number this app derived from the model's window:
    /// 20% of a 128k window is 25,600, while the model's real cap may be
    /// 16,384. Compacting the history cannot answer that (the prompt may be
    /// tiny), and the cache-field retry deliberately refuses it (the body
    /// names a sampling parameter), so without this predicate the turn simply
    /// fails.
    ///
    /// Deliberately narrow: the body has to name the reply-budget field or the
    /// model's output limit AND carry an over-limit marker. A plain
    /// "max_tokens must be a positive integer" has no marker and is not a
    /// number a retry can recover by guessing lower. Symbolic floors
    /// (`max_tokens >= 32768`, `max_tokens > 32768`, `at least N`, bare
    /// `greater than N`) are never output-cap refusals.
    ///
    /// A context refusal that also names `max_tokens` ("max_tokens is too
    /// large: 200000. This model's maximum context length is 128000 tokens")
    /// counts here rather than as an overflow: lowering the reply budget is
    /// what can make it fit, and a prompt that is genuinely too long will
    /// still be over the window on the retry, where the overflow path gets
    /// its turn. A body that only bounds the CONTEXT window, context limit, or context length
    /// ("context length must be between 1 and 32768 tokens", "input length and
    /// max_tokens exceed context limit: ...") or bounds prompt+output together
    /// ("input + output tokens cannot exceed 8192", "total tokens cannot exceed
    /// 8192") is NOT an output budget refusal: its numbers describe the window
    /// or combined token budget, never an output cap.
    public nonisolated static func indicatesOutputBudgetRejection(_ summary: String) -> Bool {
        let scoped = budgetScopedMessageText(summary)
        let lower = scoped.lowercased()
        let namesBudget = lower.contains("max_tokens")
            || lower.contains("max_completion_tokens")
            || lower.contains("max completion token")
            || lower.contains("max output token")
            || lower.contains("output token limit")
            || lower.contains("output limit")
            || lower.contains("completion token limit")
        guard namesBudget else { return false }
        let namesOutputCap = lower.contains("output token")
            || lower.contains("output limit")
            || lower.contains("max output")
            || lower.contains("maximum output")
            || lower.contains("completion token limit")
            || lower.contains("max completion token")
        let namesField = lower.contains("max_tokens")
            || lower.contains("max_completion_tokens")
            || lower.contains("max completion token")
        if indicatesContextOverflow(scoped), !namesOutputCap, !namesField { return false }

        if namesCombinedTokenBound(lower), !hasDirectMaxTokensBound(lower) {
            return false
        }

        let namesContext = Self.namesContextScope(lower)
        if namesContext, !namesOutputCap, !hasDirectMaxTokensBound(lower) {
            return false
        }
        if Self.namesInputScope(lower), !namesOutputCap, !hasDirectMaxTokensBound(lower) {
            return false
        }

        // Floors (`max_tokens >= N`, `max_tokens > N`, `at least N`, bare
        // `greater than N`) are never caps. Check per clause so a floor in one
        // clause cannot veto a real cap in another.
        let fieldMarkers = [
            "too large", "too long", "too high", "exceed", "less than",
            "at most", "up to", "valid range", "range", "between", "maximum",
            "limit", "≤", "<=", "<", "capped", "in [", "no more than",
            "cannot be greater than", "must not be greater than"
        ]
        for clause in boundClauses(in: lower) {
            if statesMaxTokensFloor(clause) { continue }
            let clauseHasField = clause.contains("max_tokens")
                || clause.contains("max_completion_tokens")
                || clause.contains("max completion token")
                || clause.contains("max output token")
                || clause.contains("max output")
                || clause.contains("output token")
                || clause.contains("completion token limit")
                || clause.contains("output token limit")
                || clause.contains("output limit")
            guard clauseHasField else { continue }
            let clauseWithoutGE = clause.replacingOccurrences(of: ">=", with: "")
            if clauseWithoutGE.contains(">") { return true }
            if fieldMarkers.contains(where: { clause.contains($0) }) {
                return true
            }
        }
        return false
    }

    /// Whether `text` names a context-window / context-length / context-limit
    /// scope (`context limit` is Anthropic/vLLM's spelling in `input length
    /// and max_tokens exceed context limit: ...`; also covers underscore and
    /// hyphen spellings like `context_window` / `context-length`, plus
    /// `context size`, `sequence length`, and `n_ctx`).
    nonisolated static func namesContextScope(_ text: String) -> Bool {
        let lower = text.lowercased()
        if lower.range(
            of: #"\bcontext[_ -]?(?:length|window|limit|range|size)\b|\bsequence[_ -]?length\b|\bn_ctx\b"#,
            options: .regularExpression
        ) != nil {
            return true
        }
        return lower.contains("input length and max_tokens")
            || lower.contains("input length and max_completion_tokens")
    }

    /// Whether `text` names an input-token / prompt-token / input-length /
    /// input-limit scope in space, underscore, or hyphen spelling.
    nonisolated static func namesInputScope(_ text: String) -> Bool {
        text.lowercased().range(
            of: #"\b(?:input|prompt)[_ -]?(?:tokens?|length|limit)\b"#,
            options: .regularExpression
        ) != nil
    }

    /// Whether `text` bounds prompt + output TOGETHER (or total / combined
    /// tokens) rather than `max_tokens` alone:
    /// `input + output tokens`, `prompt + completion tokens`,
    /// `input + max_tokens`, `input_tokens + max_tokens`,
    /// `input and output tokens must sum to at most N`, `total tokens cannot
    /// exceed N`, `combined input and max_tokens exceed N`, or numeric sum
    /// arithmetic with a comparison (`5000 + 16384 > 8192`).
    ///
    /// Bare `total tokens` (`Total tokens include reasoning tokens`) and bare
    /// arithmetic (`Billing uses 1 + 1 = 2 units`) are NOT bounds: a sum
    /// phrase must appear with a limit/comparison marker in the same clause,
    /// and `A + B` must be followed by `>` / `>=` / `exceed`.
    nonisolated static func namesCombinedTokenBound(_ text: String) -> Bool {
        let lower = text.lowercased()
        // Numeric sum arithmetic only counts with a comparison
        // (`5000 + 16384 > 8192`, `5000 + 16384 exceeds 8192`), never `1 + 1 = 2`.
        let numericSumComparison = #"\d[\d,]*\s*\+\s*(?:[a-z_]+\s+)*\d[\d,]*\s*(?:>=|=>|>|≥|exceeds?\b)"#
        if lower.range(of: numericSumComparison, options: .regularExpression) != nil {
            return true
        }

        let sumSubjectPatterns = [
            // total tokens / total token count / total_tokens (never `total output tokens`)
            #"\btotal[_ -]+(?:tokens?|token[_ -]+count)\b"#,
            // combined input / combined prompt / combined tokens
            #"\bcombined[_ -]+(?:input|prompt|tokens?)\b"#,
            // input/prompt (+|plus|and) output/completion/max_tokens
            #"\b(?:input|prompt)(?:[_ -]?(?:tokens?|length))?\s*(?:\+|plus)\s*(?:max[_ -]?(?:completion[_ -]?)?tokens?|output[_ -]?tokens?|completion[_ -]?tokens?)\b"#,
            #"\b(?:max[_ -]?(?:completion[_ -]?)?tokens?|output[_ -]?tokens?|completion[_ -]?tokens?)\s*(?:\+|plus)\s*(?:input|prompt)\b"#,
            // `input and output tokens must sum to ...` / `input and max_tokens ...`
            #"\b(?:input|prompt)(?:[_ -]?(?:tokens?|length))?\s+and\s+(?:output|completion|max[_ -]?tokens?)\b[^.;\n]{0,40}?\b(?:sum|total|combined|together|fit\s+within)\b"#
        ]
        guard sumSubjectPatterns.contains(where: {
            lower.range(of: $0, options: .regularExpression) != nil
        }) else { return false }
        return hasSumLimitMarker(lower)
    }

    /// Limit/comparison markers that turn a `total tokens` / combined-sum
    /// subject into an actual bound (`exceed`, `at most`, `<=`, `sum to`,
    /// `fit within`, `limit of`, `maximum`, ...). Never bare `must be` or
    /// `cannot` alone (`total tokens must be reported` is not a bound).
    private nonisolated static func hasSumLimitMarker(_ lower: String) -> Bool {
        let pattern = #"(?:exceed|cannot\s+exceed|must\s+not\s+exceed|must\s+not\s+be\s+(?:greater|more)\s+than|at\s+most|<=|≤|<|sum\s+to|fit\s+within|limit(?:ed)?\s+(?:of|to)|maximum|max(?:imum)?\s*[:=]|no\s+more\s+than|more\s+than|not\s+(?:exceed|surpass|go\s+over)|greater\s+than)"#
        return lower.range(of: pattern, options: .regularExpression) != nil
    }

    /// Bound markers for input-token / prompt-token overflow clauses. Never
    /// includes bare `"must be"` / `"cannot"` (which match schema/type errors
    /// like `Input tokens must be a positive integer` or `Input tokens cannot
    /// be negative`): requires a comparison, limit noun, or explicit
    /// length/limit complaint in the same clause.
    private nonisolated static func hasTokenBoundMarker(_ lower: String) -> Bool {
        let strictPattern = #"(?:exceed|at\s+most|maximum|\bmax\b|\blimit(?:ed)?\b|<=|≥|≤|<|>(?!=)|less\s+than|no\s+more\s+than|up\s+to|too\s+long|too\s+large|too\s+many|between|\brange\b|\bsum\s+to\b|\bfit\s+within\b)"#
        // `greater than` / `more than` after an input/prompt scope are floors,
        // not overflow bounds; `>` is an upper comparison only when not `>=`.
        return lower.range(of: strictPattern, options: .regularExpression) != nil
    }

    /// Splits `text` into clauses at `;`, newlines, non-decimal periods, AND
    /// parenthetical boundaries (`(`, `)`), so a parenthetical after a direct
    /// `max_tokens` cap (`max_tokens must be at most 8192 (context window is
    /// 32768)`) is evaluated separately from the cap itself.
    nonisolated static func boundClauses(in text: String) -> [String] {
        var expanded = ""
        expanded.reserveCapacity(text.count)
        for ch in text {
            if ch == "(" || ch == ")" {
                expanded.append(";")
            } else {
                expanded.append(ch)
            }
        }
        return nonDecimalClauses(in: expanded)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
    }

    /// Range of the parenthesis/period/semicolon-delimited bound clause
    /// containing `inner` inside `text`. Splits on `(`, `)`, `;`, newlines,
    /// and non-decimal periods (`1.5` stays inside its clause).
    nonisolated static func boundClauseRange(
        containing inner: Range<String.Index>,
        in text: String
    ) -> Range<String.Index> {
        var start = inner.lowerBound
        while start > text.startIndex {
            let prev = text.index(before: start)
            let ch = text[prev]
            if ch == "(" || ch == ")" || ch == ";" || ch == "\n" {
                break
            }
            if ch == "." {
                let next = text.index(after: prev)
                let prevDigit = prev > text.startIndex && text[text.index(before: prev)].isNumber
                let nextDigit = next < text.endIndex && text[next].isNumber
                if !(prevDigit && nextDigit) { break }
            }
            start = prev
        }
        var end = inner.upperBound
        while end < text.endIndex {
            let ch = text[end]
            if ch == "(" || ch == ")" || ch == ";" || ch == "\n" {
                break
            }
            if ch == "." {
                let next = text.index(after: end)
                let prevDigit = end > text.startIndex && text[text.index(before: end)].isNumber
                let nextDigit = next < text.endIndex && text[next].isNumber
                if !(prevDigit && nextDigit) { break }
            }
            end = text.index(after: end)
        }
        return start..<end
    }

    /// Whether `tail` (text immediately after a `max_tokens` bound clause)
    /// begins with a bare appositive context label like `(context window)` or
    /// `(context length)` — which labels the PRECEDING number as a context
    /// limit (`limit of 8192 (context window)`), unlike `(context window is
    /// 32768)` which states a separate window size after a real output cap.
    nonisolated static func startsWithBareContextLabel(_ tail: String) -> Bool {
        let trimmed = tail.drop(while: { $0.isWhitespace }).lowercased()
        for label in ["(context window)", "(context length)", "(context limit)"] {
            if trimmed.hasPrefix(label) { return true }
        }
        return false
    }

    /// Whether `lower` bounds `max_tokens` / `max_completion_tokens` directly
    /// by a number in a clause that is not itself bounding context length,
    /// context window, context limit, input/prompt tokens, or a combined
    /// prompt+output sum (so lowering the reply budget is justified).
    private nonisolated static func hasDirectMaxTokensBound(_ lower: String) -> Bool {
        let boundPattern = #"(?:max_tokens|max_completion_tokens|max\s+completion\s+tokens?)[^.;\n()]{0,60}?(?:<=|≤|<(?!=)|>(?!=)|at\s+most|up\s+to|less\s+than\s+\d|(?:cannot|must\s+not)\s+be\s+greater\s+than|no\s+more\s+than|between\s+\d|in\s*\[\s*\d|range\s*\[\s*\d|limit\s*(?:of\s+|[:=]\s*|is\s+)?\d|maximum\s*(?:of\s+|[:=]\s*|is\s+)?\d|max\s*(?:[:=]\s*)?\d|too\s+large\s*:?\s*\d|capped\s+at\s+\d)"#
        guard let regex = try? NSRegularExpression(pattern: boundPattern) else { return false }
        let fullRange = NSRange(lower.startIndex..<lower.endIndex, in: lower)
        for match in regex.matches(in: lower, range: fullRange) {
            guard let r = Range(match.range, in: lower) else { continue }
            let clauseRange = boundClauseRange(containing: r, in: lower)
            let segment = String(lower[clauseRange])
            if statesMaxTokensFloor(segment) { continue }
            // A bare `(context window)` label right after the number labels
            // that number as the context window's limit, not an output cap.
            if startsWithBareContextLabel(String(lower[clauseRange.upperBound...])) {
                continue
            }
            // A combined prompt+output sum in this clause bounds the sum,
            // never `max_tokens` alone — even if it says `output tokens`.
            if namesCombinedTokenBound(segment) {
                continue
            }
            let namesOutput = segment.contains("output token")
                || segment.contains("max output")
                || segment.contains("maximum output")
                || segment.contains("output limit")
                || segment.contains("completion token limit")
            if (namesContextScope(segment) || namesInputScope(segment)) && !namesOutput {
                continue
            }
            // Sum arithmetic (`5000 + 16384 > 8192`, `prompt + max_tokens >
            // 8192`) bounds the combined context, not `max_tokens` alone.
            if segment.range(of: #"\d\s*\+\s*\d"#, options: .regularExpression) != nil,
               !namesOutput {
                continue
            }
            // A comparison right after `prompt tokens` / `input tokens` bounds
            // the prompt (`prompt tokens > 32768`), not `max_tokens`.
            if let cmpRange = segment.range(
                of: #"(?:<=|≥|≤|>|<)\s*\d"#,
                options: .regularExpression
            ) {
                let beforeCmp = String(segment[..<cmpRange.lowerBound])
                if (beforeCmp.contains("prompt token") || beforeCmp.contains("input token")
                    || beforeCmp.contains("input length") || beforeCmp.contains("prompt length")),
                   !namesOutput {
                    continue
                }
            }
            return true
        }
        return false
    }

    /// Splits `text` at `;`, newlines, and non-decimal periods (`1.5` and `..`
    /// stay inside their clause).
    nonisolated static func nonDecimalClauses(in text: String) -> [String] {
        var clauses: [String] = []
        var current = ""
        var index = text.startIndex
        while index < text.endIndex {
            let ch = text[index]
            if ch == ";" || ch == "\n" {
                clauses.append(current)
                current = ""
            } else if ch == "." {
                let next = text.index(after: index)
                let prevDigit = index > text.startIndex && text[text.index(before: index)].isNumber
                let nextDigit = next < text.endIndex && text[next].isNumber
                if !(prevDigit && nextDigit) {
                    clauses.append(current)
                    current = ""
                } else {
                    current.append(ch)
                }
            } else {
                current.append(ch)
            }
            index = text.index(after: index)
        }
        clauses.append(current)
        return clauses
    }

    /// Whether a provider's 400/422 body is complaining about the image content
    /// parts rather than about tools, schemas, or the context window. Registration
    /// of vision capability is an editorial fact (no catalog publishes
    /// modalities), so a model we marked capable can still refuse; the chat path
    /// uses this to un-mark it and retry the turn once without the pixels instead
    /// of failing the conversation.
    public nonisolated static func indicatesImageRejection(_ summary: String) -> Bool {
        let lower = summary.lowercased()
        // Deliberately narrow: these phrases name the image content part itself.
        // Broad words like "vision", "modality", or "content parts" also appear in
        // unrelated 400 bodies, and a false match persists `supportsVision = false`
        // for a working model, so they are not markers.
        let markers = [
            "image_url", "image url", "image input", "image content", "image part",
            "images are not", "does not support image", "doesn't support image",
            "unsupported image", "not support vision", "invalid image", "image format",
            "no image"
        ]
        return markers.contains { lower.contains($0) }
    }
}

// MARK: - Subagent Relay
/// The coordinator directive that carries completed subagent reports into a
/// cloud agent turn. The cloud path rebuilds its messages from the session on
/// every step, so unlike the weights path the reports cannot be appended to a
/// rendered prompt: they travel as a TRAILING user message
/// (`CloudStepPrompt.assemble`), which keeps the transcript free of synthetic
/// turns and still leaves the leading cached prefix byte-identical.
public nonisolated enum CloudSubagentRelay {
    /// - Parameter allowsToolCalls: whether this step may still call tools.
    ///   A relay that rides a step's own tool round is a final-answer pass and
    ///   forbids them; the one injected at the START of a fresh operator turn
    ///   must not, because the user's new message may need them and the request
    ///   already offers them.
    public static func directive(reports: [String], allowsToolCalls: Bool = false) -> String {
        let context = reports.joined(separator: "\n\n")
        let instruction = allowsToolCalls
            ? "Using the report below, continue the user's request above. Call tools if the request still needs them, and fold the report into your answer where it is relevant."
            : "Using the report below, write your complete final answer to the user's original question NOW. Do not emit any tool calls."
        return """
        <system>
        A delegated subagent has finished its work. Its final report is below. You are the coordinator: the user only talks to you, and you are responsible for presenting subagent results.
        \(instruction)

        \(context)
        </system>
        """
    }
}

/// The tools-disabled final-answer pass a cloud agent run falls back to when
/// its loop guards trip (failures without progress, a repeated failing call, or
/// empty arguments) or the step budget runs out.
/// Without it the run ends on an assistant turn whose content is empty beside
/// its tool records, so the user is left with no answer at all.
public nonisolated enum CloudAgentSynthesis {
    public static let directive = """
    <system>
    IMPORTANT: All tool use is now DISABLED for this task. Your recent tool calls failed, repeated, or exhausted the step budget and could not advance the task, so the agent loop was forcibly ended.
    Using ONLY the tool outputs already shown above in this conversation (plus your own knowledge), write your complete, self-contained final answer to the user's original question NOW.
    Do not emit any tool calls. Do not call another tool. Just answer.
    </system>
    """
}

// MARK: - Stream Chunks

/// One decoded `chat.completion.chunk` frame. Both `reasoning_content` (the
/// extension DynaMoE's own server emits) and `reasoning` (other providers'
/// spelling) are accepted for the thinking channel.
nonisolated struct CloudChatStreamChunk: Decodable {
    struct Choice: Decodable {
        struct Delta: Decodable {
            struct ToolCall: Decodable {
                struct Function: Decodable {
                    let name: String?
                    let arguments: String?
                }

                let index: Int?
                let id: String?
                let function: Function?
            }

            let role: String?
            let content: String?
            let reasoning: String?
            let toolCalls: [ToolCall]?

            enum CodingKeys: String, CodingKey {
                case role, content, reasoning
                case reasoningContent = "reasoning_content"
                case toolCalls = "tool_calls"
            }

            init(from decoder: Decoder) throws {
                let container = try decoder.container(keyedBy: CodingKeys.self)
                self.role = try container.decodeIfPresent(String.self, forKey: .role)
                self.content = try container.decodeIfPresent(String.self, forKey: .content)
                self.reasoning = try container.decodeIfPresent(String.self, forKey: .reasoningContent)
                    ?? container.decodeIfPresent(String.self, forKey: .reasoning)
                self.toolCalls = try container.decodeIfPresent([ToolCall].self, forKey: .toolCalls)
            }
        }

        let delta: Delta?
        let finishReason: String?

        enum CodingKeys: String, CodingKey {
            case delta
            case finishReason = "finish_reason"
        }
    }

    struct WireError: Decodable {
        let message: String?

        enum CodingKeys: String, CodingKey {
            case message, detail, error
        }

        init(message: String?) {
            self.message = message
        }

        init(from decoder: Decoder) throws {
            if let single = try? decoder.singleValueContainer(),
               let text = try? single.decode(String.self) {
                self.message = text
                return
            }
            let container = try decoder.container(keyedBy: CodingKeys.self)
            self.message = (try? container.decodeIfPresent(String.self, forKey: .message))
                ?? (try? container.decodeIfPresent(String.self, forKey: .detail))
                ?? (try? container.decodeIfPresent(String.self, forKey: .error))
        }
    }

    let choices: [Choice]?
    let usage: CloudUsage?
    let error: WireError?

    enum CodingKeys: String, CodingKey {
        case choices, usage, error
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.choices = try container.decodeIfPresent([Choice].self, forKey: .choices)
        self.error = Self.decodeError(from: container)
        // Usage is also decoded leniently. It rides the last chunks of a stream,
        // and a provider that spells one column wrong (`"usage": "n/a"`, a
        // nested detail that is not an object) used to throw away the DELTAS in
        // the same chunk — the reply lost text because its token accounting was
        // malformed. An unreadable usage block costs the app's estimate and the
        // `(est.)` mark, nothing else.
        self.usage = (try? container.decodeIfPresent(CloudUsage.self, forKey: .usage)) ?? nil
    }

    private static func decodeError(from container: KeyedDecodingContainer<CodingKeys>) -> WireError? {
        guard container.contains(.error),
              (try? container.decodeNil(forKey: .error)) == false else {
            return nil
        }
        if let flag = try? container.decode(Bool.self, forKey: .error) {
            return flag ? WireError(message: nil) : nil
        }
        if let text = try? container.decode(String.self, forKey: .error) {
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? nil : WireError(message: text)
        }
        if let wire = try? container.decode(WireError.self, forKey: .error) {
            return wire
        }
        if let number = try? container.decode(Double.self, forKey: .error), number.isFinite {
            return WireError(message: String(number))
        }
        return nil
    }
}

// MARK: - Stream Parser

/// Accumulates SSE data payloads into turn text. One parser per turn; the
/// transport feeds it each dispatched `data:` line and relays whatever
/// deltas it returns. `[DONE]` detection and transport errors stay in the
/// transport, so this type remains pure.
nonisolated struct CloudStreamParser {
    private(set) var text: String = ""
    private(set) var thinking: String = ""
    private(set) var finishReason: String?
    private(set) var usage: CloudUsage?
    /// How many payloads carried something usable: a content or reasoning
    /// delta, a tool-call fragment, a finish reason, or usage. Zero after a
    /// clean stream end means the endpoint answered 200 with nothing usable —
    /// a case worth reporting instead of surfacing an empty reply. A chunk that
    /// merely decodes (`{"error":…}`, an unknown envelope) does not count.
    private(set) var decodedChunkCount: Int = 0

    /// Tool-call fragments accumulated by their stream `index`, plus the order
    /// in which each index first appeared (providers may repeat, omit, or
    /// interleave them; argument deltas are pure text to concatenate).
    private(set) var toolCalls: [CloudToolCall] = []
    private var toolCallOrder: [Int] = []
    private var toolCallIds: [Int: String] = [:]
    private var toolCallNames: [Int: String] = [:]
    private var toolCallArguments: [Int: String] = [:]

    init() {}

    /// One decoder per parser instead of one per SSE payload: a decode runs for
    /// every streamed token, and allocation showed up on that hot path.
    private let decoder = JSONDecoder()

    /// Decodes one payload and returns the deltas it introduced.
    mutating func consume(dataPayload: String) throws -> [CloudTurnEvent] {
        guard let data = dataPayload.data(using: .utf8) else {
            throw CloudTurnFailure.invalidResponse("The provider sent a response that was not valid UTF-8.")
        }
        let chunk: CloudChatStreamChunk
        do {
            chunk = try decoder.decode(CloudChatStreamChunk.self, from: data)
        } catch {
            throw CloudTurnFailure.invalidResponse(
                "The provider sent a response chunk DynaMoE could not decode."
            )
        }
        if let reported = chunk.error {
            let detail = reported.message?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            throw CloudTurnFailure.invalidResponse(
                detail.isEmpty
                    ? "The provider reported an error inside a 200 response."
                    : "The provider reported an error: \(detail)"
            )
        }

        var events: [CloudTurnEvent] = []
        if let delta = chunk.choices?.first?.delta {
            if let reasoning = delta.reasoning, !reasoning.isEmpty {
                thinking += reasoning
                events.append(.thinkingDelta(reasoning))
            }
            if let content = delta.content, !content.isEmpty {
                text += content
                events.append(.contentDelta(content))
            }
            if let fragments = delta.toolCalls, !fragments.isEmpty {
                absorb(fragments)
            }
        }
        var carriedPayload = !events.isEmpty || !(chunk.choices?.first?.delta?.toolCalls ?? []).isEmpty
        if let finish = chunk.choices?.first?.finishReason {
            finishReason = finish
            carriedPayload = true
        }
        if let reported = chunk.usage {
            // Merge rather than replace: a later chunk may carry only part of
            // the block (see `CloudUsage.merging`).
            usage = usage?.merging(reported) ?? reported
            carriedPayload = true
        }
        if carriedPayload { decodedChunkCount += 1 }
        return events
    }

    /// Folds one `delta.tool_calls[]` batch into the accumulators. Each entry
    /// carries a stream `index`; the first fragment for an index supplies the
    /// `id` and often only part of `function.name`, and every later fragment
    /// appends to `function.arguments`.
    private mutating func absorb(_ fragments: [CloudChatStreamChunk.Choice.Delta.ToolCall]) {
        for fragment in fragments {
            let index = fragment.index ?? unindexedFragmentIndex(
                fragment,
                continuing: toolCallOrder.last ?? -1
            )
            guard index >= 0 else { continue }
            if !toolCallOrder.contains(index) { toolCallOrder.append(index) }
            if let id = fragment.id, !id.isEmpty { toolCallIds[index] = id }
            if let name = fragment.function?.name, !name.isEmpty {
                // Name fragments normally arrive once, but some providers repeat
                // the whole name on every fragment; appending blindly then yields
                // "file_readfile_read". An identical repeat is not a new fragment.
                let existing = toolCallNames[index] ?? ""
                if existing.isEmpty {
                    toolCallNames[index] = name
                } else if existing != name {
                    toolCallNames[index] = existing + name
                }
            }
            if let arguments = fragment.function?.arguments, !arguments.isEmpty {
                toolCallArguments[index, default: ""] += arguments
            }
        }
        rebuildToolCalls()
    }

    /// Resolves the stream index for a fragment the provider sent without one.
    ///
    /// An index-less fragment normally continues the call before it (some
    /// providers omit `index` on argument continuations). A non-empty `id` that
    /// differs from the previous call's id is a NEW call starting in parallel
    /// though: folding it into the previous accumulator would append one call's
    /// arguments to another and overwrite its id, producing a call that cannot
    /// be executed. A fresh index keeps both intact.
    private func unindexedFragmentIndex(
        _ fragment: CloudChatStreamChunk.Choice.Delta.ToolCall,
        continuing previousIndex: Int
    ) -> Int {
        guard previousIndex >= 0 else { return 0 }
        if let id = fragment.id,
           !id.isEmpty,
           let existing = toolCallIds[previousIndex],
           !existing.isEmpty,
           existing != id {
            // Above every index seen so far, so it can never collide with one
            // the provider does send explicitly.
            return (toolCallOrder.max() ?? previousIndex) + 1
        }
        return previousIndex
    }

    private mutating func rebuildToolCalls() {
        toolCalls = toolCallOrder.compactMap { index in
            let name = (toolCallNames[index] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            guard !name.isEmpty else { return nil }
            let id = toolCallIds[index] ?? CloudToolCall.synthesizedId(index: index)
            return CloudToolCall(
                id: id,
                name: name,
                argumentsJSON: toolCallArguments[index] ?? ""
            )
        }
    }

    /// The accumulated turn. `terminated` comes from the transport, which is the
    /// only layer that sees the `[DONE]` sentinel; it defaults to true so a
    /// parser-level caller that never looks at the flag reads what it expects.
    func result(terminated: Bool = true) -> CloudTurnResult {
        CloudTurnResult(
            text: text,
            thinking: thinking,
            finishReason: finishReason,
            usage: usage,
            toolCalls: toolCalls,
            terminated: terminated
        )
    }
}

// MARK: - Tool Call Decoding

public extension CloudToolCall {
    /// Some OpenAI-compatible providers stream calls without an `id`. One is
    /// synthesized so the assistant call and its tool result can still be
    /// paired on the next request.
    nonisolated static func synthesizedId(index: Int) -> String {
        "call_cloud_\(index)"
    }

    /// Decodes the streamed `arguments` JSON object into the typed dictionary
    /// the harness executes. An empty string is a legitimate `{}` (a call with
    /// no parameters); anything malformed yields nil so the caller can report
    /// a broken call instead of executing it with guessed inputs.
    nonisolated var decodedArguments: [String: Any]? {
        let trimmed = argumentsJSON.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return [:] }
        guard let data = trimmed.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data),
              let dictionary = object as? [String: Any] else { return nil }
        return dictionary
    }
}

// MARK: - Agent Loop Policy

/// The rules that decide whether a native-function-calling agent step runs
/// another turn and what that turn is allowed to do. Kept pure so termination
/// is testable without a provider: a step continues only when the model
/// actually asked for tools, nothing else ended the run (`complete`, a
/// detected failure loop, cancellation), and a step remains in the budget.
public nonisolated enum CloudAgentLoopPolicy {
    public static func shouldContinue(
        stepCallCount: Int,
        step: Int,
        maxSteps: Int,
        ranComplete: Bool,
        failureLoop: Bool,
        cancelled: Bool
    ) -> Bool {
        guard !cancelled, !ranComplete, !failureLoop, stepCallCount > 0 else { return false }
        return step + 1 < maxSteps
    }

    /// Whether the run must spend one final tools-disabled turn instead of
    /// ending on a tool-only assistant message. `failureLoop` is the guard
    /// that stopped it; `budgetExhausted` means it still wanted another tool
    /// round but had no steps left.
    public static func shouldForceSynthesis(
        failureLoop: Bool,
        budgetExhausted: Bool,
        ranComplete: Bool,
        alreadyForced: Bool
    ) -> Bool {
        guard !ranComplete, !alreadyForced else { return false }
        return failureLoop || budgetExhausted
    }
}

/// The per-step request/execution decisions the cloud agent loop makes. Both
/// used to be implicit in the loop body, where a tools-disabled synthesis turn
/// could still execute streamed calls the request never asked for.
public nonisolated enum CloudAgentStepPlan {
    /// Tools ride the request only on an agent step that is not the final
    /// synthesis pass.
    public static func offersTools(agentTurn: Bool, isSynthesisTurn: Bool) -> Bool {
        agentTurn && !isSynthesisTurn
    }

    /// A provider can stream `tool_calls` even when the request carried no
    /// `tools` array. Executing those would let a tools-disabled synthesis turn
    /// re-enter the loop, so calls only run when the step actually offered tools.
    ///
    /// `streamTerminated` is the third condition, because a stream that closed
    /// without a terminal marker never proves it finished writing its call set.
    /// The parser hands back whole call objects either way, so a cut-off stream
    /// and a complete one are indistinguishable at that layer, and the calls
    /// this loop runs include irreversible writes. Refusing them costs a retry;
    /// running one the model had not finished can cost the file.
    public static func shouldExecuteToolCalls(
        offeredToolCount: Int,
        callCount: Int,
        streamTerminated: Bool
    ) -> Bool {
        offeredToolCount > 0 && callCount > 0 && streamTerminated
    }
}

// MARK: - Message Assembly

/// How much of a conversation's pictures one request carries.
///
/// A stateless API has to be told about an image on every step that should
/// still see it, and those tokens are billed every time. Attaching a picture
/// to one question and then asking ten follow-ups re-sends it ten times. The
/// cheaper policy sends the newest turn's pictures and replaces older ones
/// with a one-line notice, which is also prefix-stable: the choice depends on
/// the conversation, not on the step.
public nonisolated enum CloudImageDelivery: Equatable, Sendable {
    /// Every picture in the conversation rides every request (the default).
    case all
    /// Only the newest user turn's pictures ride; older ones become notices.
    case newestUserTurnOnly
}

/// Where a tool result's pictures ride on the wire.
///
/// A picture reaches a cloud provider as an `image_url` content part, and a
/// `role: "tool"` message is the one place providers disagree about accepting
/// one. OpenAI documents a parts array on a tool message; several providers
/// accept a parts array on `user` messages only. So the shape is a per-model
/// registration fact (`CloudModelRegistry.toolImageFollowUpDefaultsKey`) with a
/// refusal fallback, not a guess.
public nonisolated enum CloudToolImageDelivery: Equatable, Sendable {
    /// The parts array on the `tool` message itself. The default: it is the
    /// shape OpenAI documents, and it keeps the call/result pair one exchange.
    case toolMessageParts
    /// The `tool` message stays text-only and the pictures ride a `user`
    /// message immediately after it. For a provider that refuses a parts array
    /// on a tool message.
    case followUpUserMessage
}

/// Builds one agent step's request. The ordering is the whole point: the
/// system message is the request's first token, so a mid-run coordinator
/// directive is APPENDED as its own user turn rather than merged into the
/// system prompt. Rewriting the prefix would throw away the provider's cached
/// prompt for this step and the one after it; a trailing user turn extends the
/// prefix instead.
public nonisolated enum CloudStepPrompt {
    public static func assemble(
        persona: String,
        history: [CloudChatMessage],
        directive: String
    ) -> [CloudChatMessage] {
        var outbound: [CloudChatMessage] = []
        if !persona.isEmpty {
            outbound.append(CloudChatMessage(role: "system", content: persona))
        }
        outbound.append(contentsOf: history)
        if !directive.isEmpty {
            outbound.append(CloudChatMessage(role: "user", content: directive))
        }
        return outbound
    }
}

/// Builds the outbound messages array from a conversation. The provider owns
/// chat templating, so history travels as messages; tool turns are replayed in
/// the OpenAI exchange shape (assistant `tool_calls` followed by one `tool`
/// message per result) because a conversation that loses that shape — on a
/// reload, or on the next agent step — leaves the model unable to pair a call
/// with its output. System-role messages are UI notices (the same rule the
/// Apple Foundation Model path applies) and the in-flight assistant
/// placeholder is excluded by id.
public nonisolated enum CloudMessageAssembler {
    public static func assemble(
        from messages: [ChatMessage],
        excludingMessageIds: Set<UUID> = [],
        imageDataURLs: [UUID: [String]] = [:],
        imagesSupported: Bool = true,
        imageDelivery: CloudImageDelivery = .all,
        toolImageDataURLs: [UUID: [String]] = [:],
        toolImageDelivery: CloudToolImageDelivery = .toolMessageParts
    ) -> [CloudChatMessage] {
        // Resolved before the loop: "newest" must mean the newest in the
        // conversation, not the newest seen so far. An INDEX rather than an id,
        // because the policy also decides which TOOL results are old enough to
        // stop re-sending: a tool result belongs to the operator turn whose
        // assistant message holds it, so anything before the newest user turn
        // is an earlier turn.
        var newestUserTurnIndex: Int?
        if imageDelivery == .newestUserTurnOnly {
            // The NEWEST user turn, not the newest image-bearing one. Selecting
            // an older picture because a later question carried no file defeats
            // the setting: the user asked for text-only follow-ups not to keep
            // paying for a picture they already stopped asking about.
            //
            // Prompt-only rows are skipped for the same reason the loop below
            // skips them: a relay directive left by an earlier LOCAL send is
            // not a turn the provider sees, so letting it be "newest" would
            // omit the real turn's images and price zero attachments.
            newestUserTurnIndex = messages.lastIndex(where: { $0.role == .user && $0.isPromptOnly != true })
        }
        var assembled: [CloudChatMessage] = []
        for (index, message) in messages.enumerated() {
            if excludingMessageIds.contains(message.id) { continue }
            guard message.role != .system else { continue }
            // A prompt-only message is a LOCAL-render construct: the relay
            // directive exists so the local renderer can splice delivered
            // subagent reports into the prompt it builds itself. The cloud wire
            // has its own relay path, and a prompt-only directive left in the
            // session by an earlier LOCAL send would otherwise ship as a
            // visible user turn on every later cloud step of the conversation —
            // re-feeding reports the coordinator already saw and disturbing
            // the provider prefix cache with a turn that is not part of it.
            if message.isPromptOnly == true { continue }
            let content = AppleFoundationModelService.stripLeadingSpeakerLabel(message.content)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if message.role == .assistant, let records = message.toolCalls, !records.isEmpty {
                // A tool result's pictures ride the same way a user turn's do,
                // and are gated by the same two rules: `imagesSupported` (a
                // model that cannot take an image at all gets the notice
                // instead) and the delivery policy (a result from an EARLIER
                // operator turn is not re-sent under `.newestUserTurnOnly`).
                // Both must reach `toolExchange` as a notice rather than a
                // silent drop: the tool's own text says the picture is attached
                // and visible, so a model handed that text with no pixels is
                // told it can see something it never received.
                let omittedByPolicy = newestUserTurnIndex.map { index < $0 } ?? false
                assembled.append(contentsOf: toolExchange(
                    content: content,
                    records: records,
                    toolImageDataURLs: toolImageDataURLs,
                    imagesSupported: imagesSupported,
                    omittedForPolicy: omittedByPolicy,
                    toolImageDelivery: toolImageDelivery
                ))
                continue
            }
            let attachments = message.role == .user ? (message.attachments ?? []) : []
            let omittedByPolicy = newestUserTurnIndex.map { index != $0 } ?? false
            let resolvedURLs = (attachments.isEmpty || omittedByPolicy)
                ? []
                : (imageDataURLs[message.id] ?? [])
            let (text, parts, descriptions) = attachmentCarryingContent(
                content: content,
                attachments: attachments,
                resolvedURLs: resolvedURLs,
                imagesSupported: imagesSupported,
                omittedForPolicy: omittedByPolicy
            )
            // A user turn that carries only images is still a real turn: sending
            // nothing for it would silently drop the picture from the history.
            guard !text.isEmpty || !parts.isEmpty else { continue }
            assembled.append(CloudChatMessage(
                role: message.role == .user ? "user" : "assistant",
                content: text.isEmpty ? nil : text,
                imageParts: parts.isEmpty ? nil : parts,
                imageDescriptions: descriptions.isEmpty ? nil : descriptions
            ))
        }
        return assembled
    }

    /// How many images the first request of a turn will actually carry, before
    /// any bytes are encoded. Mirrors `assemble`'s rules: pictures travel on
    /// user turns and on tool results, only when the model takes images, and
    /// under `.newestUserTurnOnly` only from the newest operator turn (its own
    /// attachments and the tool results its assistant messages hold). A
    /// pre-turn estimate then prices what will be sent instead of every
    /// attachment the transcript happens to hold.
    public static func carriedImageCount(
        from messages: [ChatMessage],
        delivery: CloudImageDelivery,
        imagesSupported: Bool
    ) -> Int {
        guard imagesSupported else { return 0 }
        let newestUserTurnIndex: Int?
        switch delivery {
        case .all:
            newestUserTurnIndex = nil
        case .newestUserTurnOnly:
            newestUserTurnIndex = messages.lastIndex(where: { $0.role == .user && $0.isPromptOnly != true })
        }
        var total = 0
        for (index, message) in messages.enumerated() {
            // The same rows `assemble` skips: a system notice and a prompt-only
            // relay directive never reach the wire, so they carry nothing.
            guard message.role != .system, message.isPromptOnly != true else { continue }
            let omittedByPolicy = newestUserTurnIndex.map { index < $0 } ?? false
            if omittedByPolicy { continue }
            if message.role == .user {
                total += message.attachments?.count ?? 0
            } else if message.role == .assistant {
                for record in message.toolCalls ?? [] {
                    total += record.attachments?.count ?? 0
                }
            }
        }
        return total
    }

    /// Splits one user turn into the text the model reads and the image parts it
    /// is sent. History is rebuilt per step, so whether a historical turn's
    /// attachments ride again is decided by `CloudImageDelivery` (Request
    /// Behaviour → Re-send Images): `.all` keeps the model's visual context for
    /// the whole run, `.newestUserTurnOnly` sends only the newest user turn's
    /// pictures and turns older ones into the notice below rather than billing
    /// them on every step.
    ///
    /// When the model cannot take images — or an asset is missing on disk, or
    /// the turn is older than the delivery policy allows — the turn carries a
    /// metadata-only notice instead of silently losing the picture: a model
    /// told "an image was attached" answers about it, while a model that never
    /// hears about it invents an answer about nothing.
    static func attachmentCarryingContent(
        content: String,
        attachments: [ImageAttachmentRef],
        resolvedURLs: [String],
        imagesSupported: Bool,
        omittedForPolicy: Bool = false
    ) -> (text: String, parts: [String], descriptions: [String]) {
        guard !attachments.isEmpty else { return (content, [], []) }
        let descriptions = attachments.map(\.logDescription)
        guard imagesSupported else {
            return (appendingNotice(
                omittedImagesNotice(count: attachments.count, reason: "model has no vision support"),
                to: content
            ), [], descriptions)
        }
        if omittedForPolicy {
            return (appendingNotice(
                omittedImagesNotice(count: attachments.count, reason: "older turn, not re-sent"),
                to: content
            ), [], descriptions)
        }
        // A partially resolved turn (one asset pruned while another survives)
        // must say which pictures are missing rather than silently sending fewer
        // images than the transcript shows.
        if resolvedURLs.count < attachments.count {
            return (appendingNotice(
                omittedImagesNotice(
                    count: attachments.count - resolvedURLs.count,
                    reason: "image data unavailable"
                ),
                to: content
            ), resolvedURLs, descriptions)
        }
        return (content, resolvedURLs, descriptions)
    }

    /// Whether any TOOL message in an assembled request carries pictures.
    ///
    /// The refusal path needs to tell a tool-image refusal from a user-image
    /// one: they mean different things (a shape problem vs a vision problem)
    /// and take different recoveries. A `role: "tool"` message with image parts
    /// is the `.toolMessageParts` shape; the follow-up shape puts them on a
    /// user message, which this deliberately does not count.
    public static func carriesToolImages(_ messages: [CloudChatMessage]) -> Bool {
        messages.contains { message in
            message.role == "tool" && !(message.imageParts ?? []).isEmpty
        }
    }

    /// The text a turn carries in place of pixels it could not send.
    public static func omittedImagesNotice(count: Int, reason: String) -> String {
        let noun = count == 1 ? "image" : "images"
        return "[\(count) \(noun) omitted: \(reason)]"
    }

    private static func appendingNotice(_ notice: String, to content: String) -> String {
        content.isEmpty ? notice : content + "\n\n" + notice
    }

    /// One assistant turn that issued calls, followed by one `tool` message per
    /// call. Every call gets exactly one result — an unanswered `tool_calls`
    /// entry is a hard API error on the next request — so a record whose run
    /// never produced output (cancelled mid-flight) still reports its status.
    private static func toolExchange(
        content: String,
        records: [ToolCallRecord],
        toolImageDataURLs: [UUID: [String]] = [:],
        imagesSupported: Bool = true,
        omittedForPolicy: Bool = false,
        toolImageDelivery: CloudToolImageDelivery = .toolMessageParts
    ) -> [CloudChatMessage] {
        let calls = records.map { record in
            CloudChatToolCall(
                id: wireCallId(for: record),
                name: record.name,
                arguments: wireArguments(for: record)
            )
        }
        var exchange: [CloudChatMessage] = [
            CloudChatMessage(
                role: "assistant",
                content: content.isEmpty ? nil : content,
                toolCalls: calls
            )
        ]
        // The follow-up shape's user messages are collected here and appended
        // AFTER the last tool message. OpenAI-compatible APIs require every
        // `role: "tool"` message answering one assistant turn to be CONSECUTIVE
        // immediately after its `tool_calls` message: interleaving a `user`
        // message between two tool results leaves the second call unpaired,
        // which is a hard 400 on most providers — and it would land on the very
        // retry path meant to rescue the request.
        var followUps: [CloudChatMessage] = []
        for record in records {
            // The pictures this result may carry. A model that cannot take an
            // image, or a result from an earlier turn under
            // `.newestUserTurnOnly`, carries none — and the text says so.
            let attachmentCount = record.attachments?.count ?? 0
            let urls = (imagesSupported && !omittedForPolicy)
                ? (toolImageDataURLs[record.id] ?? [])
                : []
            var text = toolResultContent(for: record)
            if attachmentCount > 0 {
                if !imagesSupported {
                    text = appendingNotice(
                        omittedImagesNotice(count: attachmentCount, reason: "model has no vision support"),
                        to: text
                    )
                } else if omittedForPolicy {
                    text = appendingNotice(
                        omittedImagesNotice(count: attachmentCount, reason: "older turn, not re-sent"),
                        to: text
                    )
                } else if urls.count < attachmentCount {
                    // A partially resolved result (one asset pruned while
                    // another survives) must say which pictures are missing
                    // rather than silently sending fewer than the transcript
                    // shows — the same rule `attachmentCarryingContent` applies
                    // to a user turn.
                    text = appendingNotice(
                        omittedImagesNotice(
                            count: attachmentCount - urls.count,
                            reason: "image data unavailable"
                        ),
                        to: text
                    )
                }
            }
            switch toolImageDelivery {
            case .toolMessageParts:
                // The parts array on the tool message itself. `encode` emits
                // `[{"type":"text"},{"type":"image_url",…}]` when `imageParts`
                // is non-empty and a bare string otherwise, so a text-only
                // result is byte-identical to what it was before.
                exchange.append(CloudChatMessage(
                    role: "tool",
                    content: text,
                    toolCallId: wireCallId(for: record),
                    imageParts: urls.isEmpty ? nil : urls
                ))
            case .followUpUserMessage:
                // The tool message stays text-only and the pictures ride a
                // user message after the whole tool block. The result still
                // says what it is looking at, so a model that reads only the
                // text is not told a picture it cannot see was attached.
                exchange.append(CloudChatMessage(
                    role: "tool",
                    content: text,
                    toolCallId: wireCallId(for: record)
                ))
                if !urls.isEmpty {
                    let noun = urls.count == 1 ? "image" : "\(urls.count) images"
                    followUps.append(CloudChatMessage(
                        role: "user",
                        content: "[\(noun) from the tool result above]",
                        imageParts: urls
                    ))
                }
            }
        }
        exchange.append(contentsOf: followUps)
        return exchange
    }

    /// Stable per-record call id. `ToolCallRecord.id` is persisted, so a call
    /// and its result keep the same id across every re-render of the turn.
    public static func wireCallId(for record: ToolCallRecord) -> String {
        "call_" + record.id.uuidString.lowercased()
    }

    /// The arguments string replayed to the provider. The model's own raw JSON
    /// is preferred (it preserves numbers, booleans, and nesting); stored
    /// string arguments are only a fallback for records that lost it.
    public static func wireArguments(for record: ToolCallRecord) -> String {
        let raw = record.rawArguments.trimmingCharacters(in: .whitespacesAndNewlines)
        if !raw.isEmpty,
           let data = raw.data(using: .utf8),
           (try? JSONSerialization.jsonObject(with: data)) is [String: Any] {
            return raw
        }
        guard !record.arguments.isEmpty else { return "{}" }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        if let data = try? encoder.encode(record.arguments),
           let json = String(data: data, encoding: .utf8) {
            return json
        }
        return "{}"
    }

    /// What the model sees for one call's result.
    public static func toolResultContent(for record: ToolCallRecord) -> String {
        if let output = record.output, !output.isEmpty { return output }
        if let error = record.error, !error.isEmpty { return error }
        switch record.status {
        case .rejected: return "Action rejected by user."
        case .withheld: return "Withheld by the agent mode; this call was not executed."
        case .awaitingApproval: return "Awaiting approval."
        case .awaitingInput: return "Waiting for the user to answer."
        case .running: return "The call did not finish before the turn ended."
        case .error: return "The tool call failed."
        case .success: return "Completed."
        }
    }

    /// Character-based input estimate for the turn log (providers report real
    /// usage only in the final streamed chunk, which may never arrive). Images
    /// contribute a flat allowance rather than their base64 length: a data URL
    /// counted as text would report tens of thousands of phantom tokens.
    ///
    /// `tools` is not decoration. The provider serialises every schema into the
    /// prompt, so a loaded agent toolset adds one to three thousand tokens to
    /// EVERY request of the loop, and a pre-flight estimate that left them out
    /// read a tool-heavy run at 80% of the window while the real prompt was
    /// already past it. The schemas are counted at three characters per token
    /// rather than the prose ratio below, because they are JSON: the same
    /// density that makes a code block cost more than its length suggests, and
    /// erring high is what keeps the pre-flight on the safe side of the wall.
    public static func approximatePromptTokens(
        system: String?,
        messages: [CloudChatMessage],
        tools: [ToolDefinition]? = nil
    ) -> Int {
        let imageTokens = messages.reduce(0) { total, message in
            total + (message.imageParts?.count ?? 0) * ImageAttachmentPreparer.estimatedTokensPerImage
        }
        let characters = (system ?? "").count + messages.reduce(0) { total, message in
            total + (message.content ?? "").count
                + (message.toolCalls ?? []).reduce(0) { $0 + $1.function.name.count + $1.function.arguments.count }
        }
        return max(1, characters / 4 + toolSchemaCharacters(tools) / 3 + imageTokens)
    }

    /// Characters the `tools` array occupies in the encoded request body. Zero
    /// for no tools, and zero rather than a guess if the schemas cannot be
    /// encoded: an unencodable tool set fails the request itself, so the
    /// estimate must not invent a size for it.
    static func toolSchemaCharacters(_ tools: [ToolDefinition]?) -> Int {
        guard let tools, !tools.isEmpty else { return 0 }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(tools) else { return 0 }
        return data.count
    }

    /// The prompt as the provider sees it, for the Settings ▸ Server log's
    /// request-body column.
    public static func renderedPromptForLog(system: String?, messages: [CloudChatMessage]) -> String {
        var blocks: [String] = []
        let persona = (system ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if !persona.isEmpty { blocks.append(persona) }
        for message in messages {
            if message.role == "tool" {
                let content = (message.content ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                blocks.append("Tool result: \(content)")
                continue
            }
            let rawContent = (message.content ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            // Images are rendered as metadata only. A data URL here would put
            // megabytes of base64 into the request log's SQLite row.
            let imageLabels = message.imageDescriptions ?? []
            let content = ([rawContent] + imageLabels)
                .filter { !$0.isEmpty }
                .joined(separator: "\n")
            let label: String
            switch message.role {
            case "assistant": label = "Assistant"
            case "system": label = "System"
            default: label = "User"
            }
            if let calls = message.toolCalls, !calls.isEmpty {
                let names = calls.map { "\($0.function.name)(\($0.function.arguments))" }
                    .joined(separator: ", ")
                blocks.append("\(label) [tool calls: \(names)]\(content.isEmpty ? "" : "\n\(content)")")
            } else if !content.isEmpty {
                blocks.append("\(label): \(content)")
            }
        }
        return blocks.joined(separator: "\n\n")
    }
}
