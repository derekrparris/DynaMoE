//
//  CloudChatClient.swift
//  DynaMoE
//
//  Outbound streaming chat client for connected cloud providers.
//
//  This is the mirror of the app's inbound OpenAI/Anthropic adapters: the
//  same wire protocol, driven from the inside. The transport machine is
//  modeled on MCPHTTPTransport's streamable-HTTP path (a shared ephemeral
//  URLSession, byte-at-a-time SSE consumption through the shared MCPLineBuffer
//  and MCPSSEFrameParser, bounded events, error-body draining) with the
//  OpenAI `[DONE]` sentinel added on top.
//
//  Flavor seam: the OpenAI-compatible surface is implemented end to end;
//  the Anthropic-compatible surface is a stub that fails explicitly, so a
//  later branch can implement it without touching the registry, Settings, or
//  ContentView wiring.
//

import Foundation
import CoreFoundation

// MARK: - Connection Test

public nonisolated enum CloudConnectionTestResult: Equatable, Sendable {
    case success(modelCount: Int, sampleModelIds: [String])
    case failure(CloudTurnFailure)
}

// MARK: - Service Protocol

/// One entry from a provider's `GET /models` catalog, with the capacity facts
/// some endpoints publish beside the id.
///
/// The id alone is enough to register a model, which is why this started as a
/// string array. It is not enough to price a turn: a provider that publishes
/// `limit.context`/`limit.output` is stating the model's own capacity, and
/// discarding it left every such model on the conservative unrecorded-window
/// budget. Both facts are optional because a catalog is free to publish only
/// an id, and a missing fact must stay missing rather than becoming a guess.
public nonisolated struct CloudModelCatalogEntry: Equatable, Sendable {
    public let id: String
    public let contextWindowTokens: Int?
    public let maxOutputTokens: Int?
    /// The reasoning-effort values the provider publishes for this model, in
    /// canonical order; nil when the catalog is silent (unknown) and an EMPTY
    /// array when it states there is no reasoning control at all.
    public let reasoningEffortValues: [String]?

    public init(
        id: String,
        contextWindowTokens: Int? = nil,
        maxOutputTokens: Int? = nil,
        reasoningEffortValues: [String]? = nil
    ) {
        self.id = id
        self.contextWindowTokens = contextWindowTokens
        self.maxOutputTokens = maxOutputTokens
        self.reasoningEffortValues = reasoningEffortValues
    }
}

nonisolated protocol CloudChatServicing: Sendable {
    /// Streams one turn and records its terminal classification in `receipt`.
    ///
    /// The receipt is not an optimisation of the event stream: it is the only
    /// way a caller whose task was cancelled can learn whether the request was
    /// billed. A cancelled `for await` over an `AsyncStream` ends with no
    /// terminal event, so the same answer sent as an event is undeliverable
    /// exactly when it matters (see `CloudTurnReceipt`).
    func streamTurn(
        model: String,
        messages: [CloudChatMessage],
        params: CloudChatGenerationParams,
        tools: [ToolDefinition]?,
        receipt: CloudTurnReceipt?
    ) -> AsyncStream<CloudTurnEvent>

    /// GET the provider's model listing. Used by the Settings connection test
    /// and by the model-registration sync.
    func fetchModelIds() async throws -> [String]

    /// The same listing with every capacity fact it publishes. A service that
    /// only knows how to read ids inherits the default below and reports no
    /// limits, which keeps the registration behaviour it already had.
    func fetchModelCatalog() async throws -> [CloudModelCatalogEntry]

    /// Asks one model which reasoning-effort values it accepts.
    ///
    /// A provider is not obliged to publish a ladder anywhere, so the only
    /// universal source is its own refusal: the request carries a value no
    /// provider accepts and the error body usually names the real set. A
    /// service without this ability answers `.noLadder`, so the caller keeps
    /// whatever it already knew instead of inventing options.
    func probeReasoningLadder(model: String) async -> CloudReasoningProbeOutcome
}

extension CloudChatServicing {
    func fetchModelCatalog() async throws -> [CloudModelCatalogEntry] {
        try await fetchModelIds().map { CloudModelCatalogEntry(id: $0) }
    }

    func probeReasoningLadder(model: String) async -> CloudReasoningProbeOutcome {
        .noLadder
    }
}

// MARK: - Session Cache

/// One URLSession per (endpoint, timeout) pair. An ephemeral session created
/// per turn cannot reuse connections, so a multi-step agent run would open a
/// fresh TLS connection for every request. Auth rides each request's header,
/// so the key does not have to key the session.
private nonisolated final class CloudSessionCache: @unchecked Sendable {
    static let shared = CloudSessionCache()

    private let lock = NSLock()
    private var sessions: [String: URLSession] = [:]

    func session(for key: String, make: () -> URLSession) -> URLSession {
        lock.lock()
        defer { lock.unlock() }
        if let existing = sessions[key] { return existing }
        let created = make()
        sessions[key] = created
        return created
    }
}

// MARK: - Cache Hint Memory

/// Individual session-affinity HTTP headers sent to compatible routers.
/// Tracked independently so a gateway rejecting only `x-session-affinity`
/// keeps `x-session-id` working instead of dropping and latching both off.
enum CloudAffinityHeader: String, CaseIterable, Hashable, Sendable {
    case sessionId = "x-session-id"
    case sessionAffinity = "x-session-affinity"
}

/// Remembers that an optional cache field was refused, per endpoint AND model.
///
/// A provider that rejects `prompt_cache_key` rejects it on every request, and
/// paying a rejected round trip per agent step would cost a turn more than the
/// hint could ever save. The key is the model as well as the endpoint because a
/// compatible gateway fronts several backends under one base URL (the built-in
/// Synthetic provider says so in its own description): one model answering 400
/// says nothing about the model beside it, and latching the whole endpoint
/// switched the hint off for every one of them with no way back — built-ins are
/// read-only in Settings, so the control that clears a latch is not even
/// reachable there.
///
/// One entry per (endpoint, model), process lifetime. The lock is taken on
/// every read and write: the set is small and the reads happen once per
/// request, so a lock-free fast path would buy nothing and the old "lock only
/// on the miss path" claim was never what the code did. A rejection is only
/// recorded once a request WITHOUT the field has been accepted AND the refusal
/// named the field, because an unrelated 400 looks identical (see
/// `streamTurn`), and a vague or transient one must not disable the hint for
/// the rest of the process.
/// Internal rather than private so a test can pin the latch.
nonisolated final class CloudCacheHintMemory: @unchecked Sendable {
    static let shared = CloudCacheHintMemory()

    private let lock = NSLock()
    private var declined: [String: Set<String>] = [:]
    /// Which session-affinity HEADERS each endpoint rejected. Keyed by endpoint
    /// and header name: a header is answered by the gateway in front of every
    /// model, while tracking headers individually keeps a working
    /// `x-session-id` alive when a gateway rejects only `x-session-affinity`.
    private var declinedAffinity: [String: Set<CloudAffinityHeader>] = [:]

    func acceptsPromptCacheKey(endpoint: String, model: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return declined[endpoint]?.contains(model) != true
    }

    func declinePromptCacheKey(endpoint: String, model: String) {
        lock.lock()
        declined[endpoint, default: []].insert(model)
        lock.unlock()
    }

    func acceptsAffinityHeader(_ header: CloudAffinityHeader, endpoint: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return declinedAffinity[endpoint]?.contains(header) != true
    }

    func acceptsAffinityHeaders(endpoint: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return (declinedAffinity[endpoint] ?? []).isEmpty
    }

    func declineAffinityHeaders(_ headers: Set<CloudAffinityHeader>, endpoint: String) {
        guard !headers.isEmpty else { return }
        lock.lock()
        declinedAffinity[endpoint, default: []].formUnion(headers)
        lock.unlock()
    }

    func declineAffinityHeaders(endpoint: String) {
        declineAffinityHeaders(Set(CloudAffinityHeader.allCases), endpoint: endpoint)
    }

    /// Forgets one endpoint's refusals of both cache hints.
    ///
    /// A latch is a statement about what a SERVER accepts, and the operator can
    /// know better: changing the cache hint in Settings, or pointing the
    /// provider at a different base URL, describes a different server and
    /// therefore different answers. Without this a provider that refused a hint
    /// once kept it switched off for the life of the process, and the control
    /// that turns it back on did nothing until relaunch.
    func allowCacheHints(endpoint: String) {
        lock.lock()
        declined.removeValue(forKey: endpoint)
        declinedAffinity.removeValue(forKey: endpoint)
        lock.unlock()
    }

    /// Forgets every endpoint. Process lifetime is the shipping behaviour, and a
    /// service can now hold its OWN instance (`OpenAICloudChatService(cacheHintMemory:)`),
    /// so a test should prefer injection over this: a case that latched the
    /// shared latch would otherwise leave the next case — and a
    /// repeat-on-failure rerun of itself — starting from a state it did not set
    /// up.
    func reset() {
        lock.lock()
        declined.removeAll()
        declinedAffinity.removeAll()
        lock.unlock()
    }
}

// MARK: - OpenAI-Compatible Service

nonisolated final class OpenAICloudChatService: CloudChatServicing, @unchecked Sendable {
    /// Stream frames are small; bounding them tightly keeps a hostile or
    /// broken endpoint from assembling an unbounded event in memory.
    static let maxEventBytes = 4 * 1024 * 1024

    private let chatURL: URL
    private let modelsURL: URL
    private let apiKey: String
    private let session: URLSession
    private let cacheHints: CloudCacheHints
    /// The latch this service consults and updates. Injected rather than
    /// reached through the singleton so a case can hold a private one: a shared
    /// latch keyed by endpoint leaks state between tests and between cases of
    /// one test, which is why the singleton needed a `reset()` seam at all.
    private let cacheHintMemory: CloudCacheHintMemory
    /// The reasoning-refusal latch, injected for the same isolation reason.
    private let reasoningMemory: CloudReasoningMemory
    /// The provider this endpoint belongs to, so a refusal the provider states
    /// can be recorded where Settings and the send path will read it. nil in
    /// tests that build a bare service, which keeps them off UserDefaults.
    private let providerId: String?

    init(
        chatURL: URL,
        modelsURL: URL,
        apiKey: String,
        requestTimeout: TimeInterval,
        session: URLSession? = nil,
        cacheHints: CloudCacheHints = .affinity,
        cacheHintMemory: CloudCacheHintMemory = .shared,
        reasoningMemory: CloudReasoningMemory = .shared,
        providerId: String? = nil
    ) {
        self.chatURL = chatURL
        self.modelsURL = modelsURL
        self.apiKey = apiKey
        self.cacheHints = cacheHints
        self.cacheHintMemory = cacheHintMemory
        self.reasoningMemory = reasoningMemory
        self.providerId = providerId

        if let session {
            self.session = session
        } else {
            let configuration = URLSessionConfiguration.ephemeral
            configuration.timeoutIntervalForRequest = requestTimeout
            // A cloud generation can legitimately run for minutes; the resource
            // timeout only has to catch a wedged connection, not a long answer.
            configuration.timeoutIntervalForResource = max(requestTimeout * 20, 900)
            configuration.waitsForConnectivity = false
            configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
            configuration.httpShouldSetCookies = false
            let cacheKey = "\(chatURL.absoluteString)|\(requestTimeout)"
            self.session = CloudSessionCache.shared.session(for: cacheKey) {
                // The delegate is what refuses a redirect that would carry the
                // Bearer key to another host, another port or a plaintext hop;
                // a plain URLSession follows 3xx and would hand it over.
                URLSession(
                    configuration: configuration,
                    delegate: BearerRedirectGuard(),
                    delegateQueue: nil
                )
            }
        }
    }

    // MARK: Request construction

    private struct Body: Encodable {
        struct StreamOptions: Encodable {
            let includeUsage: Bool
            enum CodingKeys: String, CodingKey { case includeUsage = "include_usage" }
        }

        let model: String
        let messages: [CloudChatMessage]
        let stream: Bool
        let streamOptions: StreamOptions?
        let temperature: Double?
        let topP: Double?
        let presencePenalty: Double?
        let maxTokens: Int?
        let stop: [String]?
        let tools: [ToolDefinition]?
        let toolChoice: String?
        let promptCacheKey: String?
        let reasoningEffort: String?

        enum CodingKeys: String, CodingKey {
            case model, messages, stream, temperature, stop, tools
            case streamOptions = "stream_options"
            case topP = "top_p"
            case presencePenalty = "presence_penalty"
            case maxTokens = "max_tokens"
            case toolChoice = "tool_choice"
            case promptCacheKey = "prompt_cache_key"
            case reasoningEffort = "reasoning_effort"
        }
    }

    /// Headers every chat request carries. `x-session-id` and
    /// `x-session-affinity` are read by routers that keep one conversation on
    /// one replica; a provider that does not know them ignores them by the
    /// HTTP contract, so they are sent unless the provider opts out — or until
    /// this endpoint refuses them once and the retry proves that was the
    /// reason (see `shouldRetryWithoutAffinity`).
    ///
    /// An empty key sends nothing: an empty header value is not "no affinity",
    /// it is a value routers are free to treat as a real (and therefore
    /// shared) session, and `prompt_cache_key` is already withheld on the same
    /// condition.
    private func applyCacheAffinity(
        to request: inout URLRequest,
        params: CloudChatGenerationParams,
        sendSessionId: Bool,
        sendSessionAffinity: Bool
    ) {
        guard let sessionKey = params.sessionKey, !sessionKey.isEmpty else { return }
        if sendSessionId {
            request.setValue(sessionKey, forHTTPHeaderField: CloudAffinityHeader.sessionId.rawValue)
        }
        if sendSessionAffinity {
            request.setValue(sessionKey, forHTTPHeaderField: CloudAffinityHeader.sessionAffinity.rawValue)
        }
    }

    /// Whether the next request would carry a specific session-affinity header.
    ///
    /// The same resolved decision `makeRequest` applies, so the retry predicate
    /// can test the request it actually sent. A latch keyed by endpoint is
    /// process-wide, which is exactly why the answer is taken before the send
    /// rather than re-derived from the response.
    ///
    /// The empty-key rule lives here as well as in `applyCacheAffinity`: a
    /// request with no session key sends no header, so a body that happens to
    /// name `x-session-affinity` must not earn a retry (and, worse, a latch)
    /// for headers that never left the Mac.
    private func willSendAffinityHeader(
        _ header: CloudAffinityHeader,
        params: CloudChatGenerationParams
    ) -> Bool {
        guard let sessionKey = params.sessionKey, !sessionKey.isEmpty else { return false }
        return cacheHints.sendsAffinityHeaders
            && cacheHintMemory.acceptsAffinityHeader(header, endpoint: chatURL.absoluteString)
    }

    /// Whether the next request would actually carry `prompt_cache_key`.
    ///
    /// Shared by `makeRequest` and the retry predicate, which is the point: a
    /// retry can only be about the field if the rejected request carried it.
    /// After the process has latched the field off, every request is already
    /// key-free, so a 4xx must fail rather than re-upload the identical body.
    private func willSendCacheKey(params: CloudChatGenerationParams, model: String) -> Bool {
        Self.sendsCacheKey(
            hints: cacheHints,
            sessionKey: params.sessionKey,
            endpoint: chatURL.absoluteString,
            model: model,
            memory: cacheHintMemory
        )
    }

    /// The same rule as a pure function of its inputs, so a test can pin it
    /// without a live endpoint or a URLSession. `memory` is a parameter for the
    /// same reason the service holds one: a case that latches must not be seen
    /// by the next case or by the app's own requests. `model` is part of the
    /// latch key, not of the decision about the hint: one model on a shared
    /// gateway can refuse the field while its neighbours accept it.
    nonisolated static func sendsCacheKey(
        hints: CloudCacheHints,
        sessionKey: String?,
        endpoint: String,
        model: String,
        memory: CloudCacheHintMemory = .shared
    ) -> Bool {
        hints.sendsPromptCacheKey
            && !(sessionKey ?? "").isEmpty
            && memory.acceptsPromptCacheKey(endpoint: endpoint, model: model)
    }

    /// Whether this request carries `reasoning_effort`.
    ///
    /// One function for `makeRequest` and `streamTurn`: the two used to hold
    /// copies of the same expression, and the copy the real send path ran had
    /// no test proving an operator override survives the latch. The effort is
    /// resolved already; a latched refusal suppresses it UNLESS the value came
    /// from an override, which is a claim about the model rather than a guess.
    nonisolated static func sendsReasoningEffort(
        params: CloudChatGenerationParams,
        model: String,
        endpoint: String,
        memory: CloudReasoningMemory = .shared
    ) -> Bool {
        guard params.reasoningEffort != nil else { return false }
        if params.reasoningEffortFromOverride { return true }
        return memory.acceptsReasoningEffort(endpoint: endpoint, model: model)
    }

    /// Internal so a test can pin the request shape without a live endpoint.
    ///
    /// `cacheKeyIsSent` is the already-resolved decision. `streamTurn` passes
    /// the answer it took before the send so its retry predicate can test the
    /// request it actually made; re-deriving it there re-read a process-wide
    /// latch a concurrent request can flip in between, which suppressed the
    /// retry this request had earned and failed the turn instead.
    func makeRequest(
        model: String,
        messages: [CloudChatMessage],
        params: CloudChatGenerationParams,
        tools: [ToolDefinition]? = nil,
        includeUsage: Bool = true,
        includeCacheKey: Bool = true,
        includeAffinity: Bool = true,
        cacheKeyIsSent: Bool? = nil,
        affinityIsSent: Bool? = nil,
        sessionIdIsSent: Bool? = nil,
        sessionAffinityIsSent: Bool? = nil,
        reasoningEffortIsSent: Bool? = nil,
        reasoningEffortOverride: String? = nil,
        temperatureOverride: Double? = nil,
        omitTemperature: Bool = false,
        topPOverride: Double? = nil,
        omitTopP: Bool = false,
        presencePenaltyOverride: Double? = nil,
        omitPresencePenalty: Bool = false
    ) throws -> URLRequest {
        let wantsCacheKey = cacheKeyIsSent
            ?? (includeCacheKey && willSendCacheKey(params: params, model: model))
        let sendSessionId = sessionIdIsSent
            ?? affinityIsSent
            ?? (includeAffinity && willSendAffinityHeader(.sessionId, params: params))
        let sendSessionAffinity = sessionAffinityIsSent
            ?? affinityIsSent
            ?? (includeAffinity && willSendAffinityHeader(.sessionAffinity, params: params))
        // The effort is gated on the already-resolved decision for the same
        // reason the cache key is: a refusal latched mid-turn must stop the
        // field on the turn's LATER steps, even though the params value was
        // fixed when the run began. An operator OVERRIDE is exempt: it is a
        // claim about the model, so a latch learned from one earlier refusal
        // must not silently outvote the value the menu is showing.
        let sendReasoningEffort = reasoningEffortIsSent
            ?? Self.sendsReasoningEffort(
                params: params,
                model: model,
                endpoint: chatURL.absoluteString,
                memory: reasoningMemory
            )
        let body = Body(
            model: model,
            messages: messages,
            stream: true,
            streamOptions: includeUsage ? Body.StreamOptions(includeUsage: true) : nil,
            temperature: omitTemperature ? nil : (temperatureOverride ?? params.temperature),
            topP: omitTopP ? nil : (topPOverride ?? params.topP),
            presencePenalty: omitPresencePenalty ? nil : (presencePenaltyOverride ?? params.presencePenalty),
            maxTokens: params.maxTokens,
            stop: (params.stop?.isEmpty == false) ? params.stop : nil,
            tools: (tools?.isEmpty == false) ? tools : nil,
            toolChoice: (tools?.isEmpty == false) ? "auto" : nil,
            promptCacheKey: wantsCacheKey ? params.sessionKey : nil,
            reasoningEffort: sendReasoningEffort ? (reasoningEffortOverride ?? params.reasoningEffort) : nil
        )
        var request = URLRequest(url: chatURL)
        request.httpMethod = "POST"
        // Sorted keys is a cache requirement, not a style choice: the body is
        // the provider's token prefix once templated, and an unsorted
        // dictionary (`ToolDefinition.parameters` is a Swift dictionary) can
        // reorder a schema between requests and invalidate the whole prompt.
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        request.httpBody = try encoder.encode(body)
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        applyCacheAffinity(
            to: &request,
            params: params,
            sendSessionId: sendSessionId,
            sendSessionAffinity: sendSessionAffinity
        )
        return request
    }

    // MARK: Streaming

    func streamTurn(
        model: String,
        messages: [CloudChatMessage],
        params: CloudChatGenerationParams,
        tools: [ToolDefinition]?,
        receipt: CloudTurnReceipt?
    ) -> AsyncStream<CloudTurnEvent> {
        AsyncStream { continuation in
            // Framing and JSON decoding are CPU work on a per-token hot path;
            // detached keeps them off the main actor no matter the caller.
            let task = Task.detached(priority: .userInitiated) {
                continuation.yield(.started)

                var parser = CloudStreamParser()
                var sawFailure = false

                do {
                    // `stream_options.include_usage` is an OpenAI extension that
                    // some compatible endpoints reject with a 400. Retry once
                    // without it rather than failing the whole turn over usage
                    // stats (the turn then reports estimated token counts).
                    // `prompt_cache_key` gets the same treatment: a strict
                    // endpoint may reject the unknown body field, and the hint
                    // is worth one retry, never a failed turn.
                    var includeUsage = true
                    var includeCacheKey = true
                    var includeSessionId = true
                    var includeSessionAffinity = true
                    var includeReasoningEffort = true
                    var reasoningEffortOverride: String? = nil
                    var retriedReasoningEffortValue = false
                    var temperatureOverride: Double? = nil
                    var omitTemperature = false
                    var retriedTemperature = false
                    var temperatureRejectionStatus: Int? = nil
                    var topPOverride: Double? = nil
                    var omitTopP = false
                    var retriedTopP = false
                    var topPRejectionStatus: Int? = nil
                    var presencePenaltyOverride: Double? = nil
                    var omitPresencePenalty = false
                    var retriedPresencePenalty = false
                    var presencePenaltyRejectionStatus: Int? = nil
                    // Remembered only when the retry WITHOUT the field
                    // succeeds AND the refusal named the field. A 400 is not
                    // proof the field was the reason: an unknown model name, a
                    // malformed tools schema or a gateway's transient
                    // "concurrency limit exceeded" are answered the same way,
                    // and latching on one of those switched the hint off for
                    // the rest of the process — for a built-in provider the
                    // Settings row is read-only, so only a relaunch cleared it.
                    // The retry is free; the memory is not.
                    var retriedWithoutCacheKey = false
                    var cacheKeyRejectionStatus: Int?
                    var cacheKeyRejectionBody: String?
                    var retriedWithoutAffinity: Set<CloudAffinityHeader> = []
                    var affinityRejectionStatus: Int?
                    // The same discipline for `reasoning_effort`: a refusal is
                    // only remembered once a request WITHOUT it is accepted and
                    // the refusal named the field.
                    var retriedWithoutReasoningEffort = false
                    var reasoningRejectionStatus: Int?
                    var reasoningRejectionBody: String?
                    // Driven by `while` bounded by the per-flag booleans rather
                    // than a hardcoded attempt count: every `continue` below
                    // flips a one-shot flag (or drops a field permanently for
                    // this turn), so no combination of refusals (`stream_options`,
                    // `x-session-affinity`, `x-session-id`, `prompt_cache_key`,
                    // `reasoning_effort` value swap + field drop, `temperature`,
                    // `top_p`, `presence_penalty`) can exhaust the budget.
                    while true {
                        // Resolved BEFORE the send and reused by the retry
                        // predicate below: the latch is process-wide, so a
                        // concurrent request declaring this endpoint
                        // indifferent between now and the response would
                        // otherwise suppress the retry this request earned and
                        // fail the turn on a hint it had, in fact, sent.
                        let sentCacheKey = includeCacheKey && self.willSendCacheKey(params: params, model: model)
                        let sentSessionId = includeSessionId && self.willSendAffinityHeader(.sessionId, params: params)
                        let sentSessionAffinity = includeSessionAffinity && self.willSendAffinityHeader(.sessionAffinity, params: params)
                        let sentReasoningEffort = includeReasoningEffort
                            && Self.sendsReasoningEffort(
                                params: params,
                                model: model,
                                endpoint: self.chatURL.absoluteString,
                                memory: self.reasoningMemory
                            )
                        // Encoding happens before URLSession is touched: a
                        // throw here is a local fault with no request to bill.
                        let request: URLRequest
                        do {
                            request = try self.makeRequest(
                                model: model,
                                messages: messages,
                                params: params,
                                tools: tools,
                                includeUsage: includeUsage,
                                includeCacheKey: includeCacheKey,
                                cacheKeyIsSent: sentCacheKey,
                                sessionIdIsSent: sentSessionId,
                                sessionAffinityIsSent: sentSessionAffinity,
                                reasoningEffortIsSent: sentReasoningEffort,
                                reasoningEffortOverride: reasoningEffortOverride,
                                temperatureOverride: temperatureOverride,
                                omitTemperature: omitTemperature,
                                topPOverride: topPOverride,
                                omitTopP: omitTopP,
                                presencePenaltyOverride: presencePenaltyOverride,
                                omitPresencePenalty: omitPresencePenalty
                            )
                        } catch {
                            let failure = CloudTurnFailure.transport(
                                error.localizedDescription,
                                billed: false
                            )
                            receipt?.record(failure: failure)
                            continuation.yield(.failed(failure))
                            continuation.finish()
                            return
                        }
                        // `bytes(for:)` returns once the response HEADERS
                        // arrive. Until then the request may not have left the
                        // Mac at all (offline, no DNS, no TLS); afterwards it
                        // certainly did. The classifier separates those cases
                        // instead of calling every transport error billed.
                        let exchange: (URLSession.AsyncBytes, URLResponse)
                        do {
                            exchange = try await self.session.bytes(for: request)
                        } catch {
                            // Classified BEFORE the cancellation check, and
                            // recorded on the receipt: a Stream whose consumer
                            // was cancelled cannot deliver this event, so the
                            // cancel path would otherwise price a request the
                            // transport could prove never left the Mac.
                            let failure = CloudTurnFailure.transportFailure(
                                error,
                                requestWasSent: true
                            )
                            receipt?.record(failure: failure)
                            // A failure that PROVES the request never left the
                            // Mac is reported even when Stop has just arrived.
                            // The caller's cancel path prices everything it
                            // cannot prove was unsent, so swallowing this one
                            // turned a known-free request into a billed one.
                            // Every other failure under cancellation is the
                            // cancellation itself: nobody is waiting for it.
                            if Task.isCancelled,
                               !CloudTurnFailure.neverReachedProvider(error) {
                                continuation.finish()
                                return
                            }
                            continuation.yield(.failed(failure))
                            continuation.finish()
                            return
                        }
                        let (bytes, response) = exchange
                        guard let http = response as? HTTPURLResponse else {
                            let failure = CloudTurnFailure.invalidResponse(
                                "The provider returned a non-HTTP response."
                            )
                            receipt?.record(failure: failure)
                            continuation.yield(.failed(failure))
                            continuation.finish()
                            return
                        }
                        guard (200..<300).contains(http.statusCode) else {
                            let body = await Self.drain(bytes, limit: Self.errorBodyParseLimit)
                            // The status class is the billing answer this
                            // attempt produced: a 4xx was refused before
                            // inference and is not invoiced, a 5xx was
                            // accepted. Recorded BEFORE the cancellation check
                            // below, because Stop may have arrived while the
                            // error body drained and this is the only place the
                            // answer survives a cancelled stream.
                            receipt?.record(spent: http.statusCode >= 500)
                            // Stop may have arrived while the error body was
                            // draining. Either retry below re-uploads the whole
                            // prompt, which nobody is waiting for any more.
                            try Task.checkCancellation()
                            if includeUsage,
                               Self.shouldRetryWithoutStreamOptions(status: http.statusCode, body: body) {
                                includeUsage = false
                                continue
                            }
                            // Checked BEFORE the cache-key predicate: a body
                            // that names a header is about the headers, and
                            // only the header(s) named are dropped so a
                            // working `x-session-id` survives when only
                            // `x-session-affinity` is rejected.
                            let rejectedAffinity = Self.rejectedAffinityHeaders(
                                status: http.statusCode,
                                body: body,
                                sentSessionId: sentSessionId,
                                sentSessionAffinity: sentSessionAffinity
                            )
                            if !rejectedAffinity.isEmpty {
                                if rejectedAffinity.contains(.sessionId) {
                                    includeSessionId = false
                                    retriedWithoutAffinity.insert(.sessionId)
                                }
                                if rejectedAffinity.contains(.sessionAffinity) {
                                    includeSessionAffinity = false
                                    retriedWithoutAffinity.insert(.sessionAffinity)
                                }
                                affinityRejectionStatus = http.statusCode
                                continue
                            }
                            // A `temperature` value refusal (SubQ Savant fixes it
                            // at 1 and answers 400 `unsupported_value` for profile
                            // defaults like 0.6) is recovered by sending the fixed
                            // value the body names when it is not the rejected one,
                            // or omitting the field otherwise. Never latched.
                            let sentTemperature = omitTemperature
                                ? nil
                                : (temperatureOverride ?? params.temperature)
                            if !retriedTemperature,
                               Self.shouldRetryWithAdjustedTemperature(
                                   status: http.statusCode,
                                   body: body,
                                   sentTemperature: sentTemperature
                               ) {
                                retriedTemperature = true
                                let nextTemperature = Self.temperatureRetryValue(
                                    for: body,
                                    sentValue: sentTemperature
                                )
                                omitTemperature = nextTemperature == nil
                                temperatureOverride = nextTemperature
                                temperatureRejectionStatus = http.statusCode
                                continue
                            }
                            // Fixed-sampling recovery for `top_p` and
                            // `presence_penalty` (Moonshot/Kimi pin `top_p` at
                            // 0.95 and penalties at 0 right after pinning
                            // `temperature` at 1). Retries with the named fixed
                            // value when stated, else omits that field. Never
                            // latched; `reasoning_effort` and `prompt_cache_key`
                            // are untouched.
                            let sentTopP = omitTopP ? nil : (topPOverride ?? params.topP)
                            if !retriedTopP,
                               Self.shouldRetryWithAdjustedSampling(
                                   status: http.statusCode,
                                   body: body,
                                   field: "top_p",
                                   sentValue: sentTopP
                               ) {
                                retriedTopP = true
                                let nextTopP = Self.samplingRetryValue(
                                    for: body,
                                    field: "top_p",
                                    excluding: sentTopP
                                )
                                omitTopP = nextTopP == nil
                                topPOverride = nextTopP
                                topPRejectionStatus = http.statusCode
                                continue
                            }
                            let sentPresencePenalty = omitPresencePenalty
                                ? nil
                                : (presencePenaltyOverride ?? params.presencePenalty)
                            if !retriedPresencePenalty,
                               Self.shouldRetryWithAdjustedSampling(
                                   status: http.statusCode,
                                   body: body,
                                   field: "presence_penalty",
                                   sentValue: sentPresencePenalty
                               ) {
                                retriedPresencePenalty = true
                                let nextPenalty = Self.samplingRetryValue(
                                    for: body,
                                    field: "presence_penalty",
                                    excluding: sentPresencePenalty
                                )
                                omitPresencePenalty = nextPenalty == nil
                                presencePenaltyOverride = nextPenalty
                                presencePenaltyRejectionStatus = http.statusCode
                                continue
                            }
                            let parserBody = CloudChatClient.redactedErrorBody(body, apiKey: self.apiKey)
                            if sentReasoningEffort,
                               Self.shouldRetryWithoutReasoningEffort(status: http.statusCode, body: parserBody) {
                                // A VALUE-level refusal proves the FIELD exists.
                                // Prefer retrying with a supported rung from the
                                // ladder the refusal named so a reasoning-first
                                // model does not fall back to its expensive default
                                // effort -- and never latch the field off for it.
                                let sentEffort = reasoningEffortOverride ?? params.reasoningEffort
                                let normalizedSent = sentEffort.map {
                                    CloudReasoningVocabulary.normalized($0)
                                }
                                if CloudReasoningProbe.refusalIsAboutTheValue(parserBody),
                                   !retriedReasoningEffortValue,
                                   let accepted = CloudReasoningProbe.acceptedEfforts(fromRefusalBody: parserBody) {
                                    // Never offer back the value this request
                                    // actually sent, even if the parser missed
                                    // the provider's spelling of the rejection.
                                    let filtered = accepted.filter {
                                        CloudReasoningVocabulary.normalized($0) != normalizedSent
                                    }
                                    if let replacement = CloudReasoningProbe.replacementEffort(
                                        in: filtered,
                                        forRejected: sentEffort
                                    ) {
                                        retriedReasoningEffortValue = true
                                        reasoningEffortOverride = replacement
                                        DiagLog.info(
                                            "CloudReasoning",
                                            "endpoint=\(self.chatURL.host ?? "provider") refused reasoning_effort value status=\(http.statusCode); retrying with a supported value"
                                        )
                                        continue
                                    }
                                }
                                includeReasoningEffort = false
                                reasoningEffortOverride = nil
                                retriedWithoutReasoningEffort = true
                                reasoningRejectionStatus = http.statusCode
                                reasoningRejectionBody = parserBody
                                continue
                            }
                            if sentCacheKey,
                               Self.shouldRetryWithoutCacheKey(
                                   status: http.statusCode,
                                   body: body,
                                   reasoningEffortIsSent: sentReasoningEffort
                               ) {
                                includeCacheKey = false
                                retriedWithoutCacheKey = true
                                cacheKeyRejectionStatus = http.statusCode
                                cacheKeyRejectionBody = body
                                continue
                            }
                            let failure = CloudTurnFailure.httpStatus(
                                code: http.statusCode,
                                summary: CloudChatClient.redactedErrorSummary(body, apiKey: self.apiKey)
                            )
                            // A 429's Retry-After is the provider telling us
                            // exactly how long its window needs. The receipt
                            // carries it to the backend's retry, which used to
                            // ignore the header and sleep a fixed 0.75 s.
                            if let delay = CloudRetryAfter.seconds(from: http) {
                                receipt?.record(retryAfterSeconds: delay)
                            }
                            // Keep the untruncated redacted body on the receipt
                            // for refusal parsers (max_tokens caps, etc.); the
                            // failure itself carries only the 240-char summary.
                            receipt?.record(failure: failure)
                            receipt?.record(errorBody: CloudChatClient.redactedErrorBody(body, apiKey: self.apiKey))
                            continuation.yield(.failed(failure))
                            continuation.finish()
                            return
                        }
                        // The provider accepted the request, so the prompt
                        // reached its inference path from here on. Recorded as
                        // soon as the headers prove it, not when the answer
                        // completes: a Stop mid-answer is still billed.
                        receipt?.record(spent: true)

                        // The field is only proven unwelcome once a request
                        // without it is accepted AND the refusal names the
                        // field. Until then the rejection may have been about
                        // the body's model, tools, size, or a transient gateway
                        // condition; a vague 400 is not evidence about this
                        // endpoint's schema, and the latch outlives the turn.
                        //
                        // `recordsReasoningRefusal` is that whole rule, and it
                        // is shared with the probe: naming the field is
                        // necessary but not sufficient, because a body that also
                        // reports a rate limit or a temporary outage is a
                        // statement about the minute, not the schema.
                        if retriedWithoutReasoningEffort {
                            let named = CloudReasoningProbe.namesReasoningEffortField(
                                reasoningRejectionBody ?? ""
                            )
                            let latched = Self.recordsReasoningRefusal(
                                body: reasoningRejectionBody ?? ""
                            )
                            if latched {
                                self.reasoningMemory.declineReasoningEffort(
                                    endpoint: self.chatURL.absoluteString,
                                    model: model
                                )
                                if let providerId = self.providerId {
                                    CloudReasoningPolicy.recordRefusal(
                                        model: model,
                                        providerId: providerId
                                    )
                                }
                                // The composer CACHES the ladder it resolved, so
                                // this durable write has to invalidate it: the
                                // refusal hides the menu mid-turn, which is what
                                // makes the retry invisible to the operator. The
                                // store is nonisolated because this task records
                                // the refusal off the main actor.
                                await CloudReasoningSignal.shared.bump()
                            }
                            DiagLog.info(
                                "CloudReasoning",
                                "endpoint=\(self.chatURL.host ?? "provider") rejected reasoning_effort status=\(reasoningRejectionStatus ?? 0) retry_without_it_succeeded=true named=\(named) latched=\(latched)"
                            )
                        }
                        if retriedTemperature {
                            DiagLog.info(
                                "CloudSampling",
                                "endpoint=\(self.chatURL.host ?? "provider") refused temperature status=\(temperatureRejectionStatus ?? 0) retry_with_adjusted_temperature_succeeded=true"
                            )
                        }
                        if retriedTopP {
                            DiagLog.info(
                                "CloudSampling",
                                "endpoint=\(self.chatURL.host ?? "provider") refused top_p status=\(topPRejectionStatus ?? 0) retry_with_adjusted_top_p_succeeded=true"
                            )
                        }
                        if retriedPresencePenalty {
                            DiagLog.info(
                                "CloudSampling",
                                "endpoint=\(self.chatURL.host ?? "provider") refused presence_penalty status=\(presencePenaltyRejectionStatus ?? 0) retry_with_adjusted_presence_penalty_succeeded=true"
                            )
                        }
                        if retriedWithoutCacheKey {
                            let named = Self.namesCacheKeyField(cacheKeyRejectionBody ?? "")
                            if named {
                                self.cacheHintMemory.declinePromptCacheKey(
                                    endpoint: self.chatURL.absoluteString,
                                    model: model
                                )
                            }
                            // Metadata only, through the app's own log: the
                            // host and the HTTP status, never the request.
                            DiagLog.info(
                                "CloudCache",
                                "endpoint=\(self.chatURL.host ?? "provider") rejected prompt_cache_key status=\(cacheKeyRejectionStatus ?? 0) retry_without_it_succeeded=true latched=\(named)"
                            )
                        }
                        // Same rule for the affinity headers, and the same
                        // reason to latch only after the retry is accepted: the
                        // default hint sends them to every provider, so a
                        // non-conforming endpoint would otherwise fail every
                        // turn for a hint nobody chose.
                        if !retriedWithoutAffinity.isEmpty {
                            self.cacheHintMemory.declineAffinityHeaders(
                                retriedWithoutAffinity,
                                endpoint: self.chatURL.absoluteString
                            )
                            let dropped = retriedWithoutAffinity.map(\.rawValue).sorted().joined(separator: ",")
                            DiagLog.info(
                                "CloudCache",
                                "endpoint=\(self.chatURL.host ?? "provider") rejected session-affinity header(s)=\(dropped) status=\(affinityRejectionStatus ?? 0) retry_without_them_succeeded=true latched=true"
                            )
                        }

                        var lineBuffer = MCPLineBuffer(limit: Self.maxEventBytes)
                        var frames = MCPSSEFrameParser(limit: Self.maxEventBytes)

                        // Returns false when the stream is finished (either the
                        // `[DONE]` sentinel or a decode failure was reported).
                        func dispatch(_ event: (event: String?, data: String)?) -> Bool {
                            guard let event else { return true }
                            let payload = event.data.trimmingCharacters(in: .whitespacesAndNewlines)
                            guard !payload.isEmpty else { return true }
                            if payload.hasPrefix("[DONE]") { return false }
                            do {
                                for parsed in try parser.consume(dataPayload: payload) {
                                    continuation.yield(parsed)
                                }
                            } catch let failure as CloudTurnFailure {
                                sawFailure = true
                                let sanitized: CloudTurnFailure
                                if case .invalidResponse(let detail) = failure {
                                    sanitized = .invalidResponse(
                                        CloudChatClient.redactedErrorSummary(detail, apiKey: self.apiKey)
                                    )
                                } else {
                                    sanitized = failure
                                }
                                receipt?.record(failure: sanitized)
                                continuation.yield(.failed(sanitized))
                                return false
                            } catch {
                                sawFailure = true
                                let failure = CloudTurnFailure.invalidResponse(
                                    "The provider sent a response chunk DynaMoE could not decode."
                                )
                                receipt?.record(failure: failure)
                                continuation.yield(.failed(failure))
                                return false
                            }
                            return true
                        }

                        var finishedBySentinel = false
                        // Coalesce bytes into one buffer before handing them to
                        // the line splitter: a 1-byte `Data` per byte allocated
                        // once per token. The batch stays small enough that the
                        // line buffer's limit still bounds a hostile endpoint.
                        var batch = Data()
                        batch.reserveCapacity(8192)
                        streamLoop: for try await byte in bytes {
                            batch.append(byte)
                            if batch.count >= 8192 {
                                for line in lineBuffer.append(batch) {
                                    if !dispatch(frames.consume(line: line)) {
                                        finishedBySentinel = true
                                        break streamLoop
                                    }
                                }
                                batch.removeAll(keepingCapacity: true)
                                if lineBuffer.overflowed || frames.overflowed { break }
                            }
                        }
                        if !batch.isEmpty && !finishedBySentinel
                            && !lineBuffer.overflowed && !frames.overflowed {
                            for line in lineBuffer.append(batch) {
                                if !dispatch(frames.consume(line: line)) {
                                    finishedBySentinel = true
                                    break
                                }
                            }
                        }

                        // A stream left before EOF — `[DONE]`, a decode failure,
                        // an oversized frame, or Stop — still owns a running data
                        // task, which keeps the connection claimed until the
                        // server closes by itself. Cancelling settles both
                        // immediately; the bytes already parsed are unaffected.
                        if Task.isCancelled || finishedBySentinel || sawFailure
                            || lineBuffer.overflowed || frames.overflowed {
                            bytes.task.cancel()
                        }

                        if Task.isCancelled {
                            continuation.finish()
                            return
                        }

                        if !finishedBySentinel && !sawFailure {
                            if !lineBuffer.overflowed && !frames.overflowed {
                                // The tail is where a `[DONE]` that arrived in
                                // the final batch lands, so its answer has to be
                                // kept: discarding `false` here left
                                // `finishedBySentinel` unset and reported a
                                // complete answer as a connection that closed
                                // early (a spurious "cut off" row, and a
                                // compaction that refused its own summary).
                                if let trailing = lineBuffer.flush() {
                                    if !dispatch(frames.consume(line: trailing)) {
                                        finishedBySentinel = true
                                    }
                                }
                                if !finishedBySentinel && !sawFailure {
                                    if !dispatch(frames.finish()) {
                                        finishedBySentinel = true
                                    }
                                }
                            }
                        }

                        if !sawFailure {
                            if lineBuffer.overflowed || frames.overflowed {
                                let failure = CloudTurnFailure.invalidResponse(
                                    "The provider sent a stream event larger than \(Self.maxEventBytes) bytes."
                                )
                                receipt?.record(failure: failure)
                                continuation.yield(.failed(failure))
                            } else if parser.decodedChunkCount == 0 {
                                let failure = CloudTurnFailure.invalidResponse(
                                    "The provider closed the stream without sending any content."
                                )
                                receipt?.record(failure: failure)
                                continuation.yield(.failed(failure))
                            } else {
                                // A clean EOF is not a finished answer. The
                                // protocol marks the end with `[DONE]` or with
                                // a `finish_reason`, and a connection that
                                // closes mid-reply looks exactly like this; the
                                // flag travels with the result so the chat
                                // surface can say the reply was cut off and a
                                // compaction can refuse to commit it.
                                let result = parser.result(
                                    terminated: finishedBySentinel || parser.finishReason != nil
                                )
                                // Recorded before the event is yielded: the
                                // caller may be cancelled between the two, and
                                // the measured usage is still the provider's.
                                receipt?.record(result: result)
                                continuation.yield(.finished(result))
                            }
                        }
                        continuation.finish()
                        return
                    }
                } catch {
                    // A cancelled turn is the Stop button, not an error: the
                    // caller keeps whatever partial text already streamed.
                    // The receipt still carries whatever was classified before
                    // the cancellation, which is the only thing the cancel path
                    // can price from.
                    if !Task.isCancelled {
                        let failure: CloudTurnFailure
                        if let typed = error as? CloudTurnFailure {
                            failure = typed
                        } else {
                            // Reached only after a response was accepted: the
                            // prompt reached the provider's inference path, so
                            // this one is billed whatever the connection did.
                            failure = .transport(
                                error.localizedDescription,
                                billed: true
                            )
                        }
                        receipt?.record(failure: failure)
                        continuation.yield(.failed(failure))
                    }
                }
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// Whether a provider's rejection is the optional usage extension rather
    /// than a real problem with the turn.
    nonisolated static func shouldRetryWithoutStreamOptions(status: Int, body: String) -> Bool {
        guard status == 400 || status == 422 else { return false }
        let lower = body.lowercased()
        return lower.contains("stream_options") || lower.contains("include_usage")
    }

    /// Which sent session-affinity header(s) a 400/422 body specifically
    /// names as rejected.
    nonisolated static func rejectedAffinityHeaders(
        status: Int,
        body: String,
        sentSessionId: Bool,
        sentSessionAffinity: Bool
    ) -> Set<CloudAffinityHeader> {
        guard status == 400 || status == 422 else { return [] }
        let lower = body.lowercased()
        var rejected: Set<CloudAffinityHeader> = []
        if sentSessionAffinity, lower.contains(CloudAffinityHeader.sessionAffinity.rawValue) {
            rejected.insert(.sessionAffinity)
        }
        if sentSessionId, lower.contains(CloudAffinityHeader.sessionId.rawValue) {
            rejected.insert(.sessionId)
        }
        return rejected
    }


    nonisolated static func shouldRetryWithoutAffinity(status: Int, body: String) -> Bool {
        !rejectedAffinityHeaders(
            status: status,
            body: body,
            sentSessionId: true,
            sentSessionAffinity: true
        ).isEmpty
    }

    /// Whether a rejection is worth retrying without `prompt_cache_key`.
    ///
    /// Deliberately not keyed on the body naming the field: a provider
    /// rejecting an unknown body field usually words it vaguely ("invalid
    /// request", "unexpected property"), and a rejected request is not billed,
    /// so one blind retry costs nothing but the upload.
    ///
    /// The upload is the cost, and it is the whole prompt. A body that names
    /// another part of the request — the model, the tool schemas, the messages
    /// — is about that part, and re-sending the same megabytes would fail
    /// identically, so those are refused here. The two content refusals the
    /// chat path recovers from on its own (a context overflow, an image
    /// rejection) are refused for the same reason, and were already.
    ///
    /// A transient condition is refused too. A gateway answers "concurrency
    /// limit exceeded" or "rate limit, try again" with a 400 as readily as with
    /// a 429, and the retry neither clears it nor says anything about the
    /// field: dropping the hint because the provider was busy would disable the
    /// optimisation the hint exists for.
    ///
    /// A body that NAMES `prompt_cache_key` outranks both of those readings:
    /// "prompt_cache_key is unavailable for this model" contains a transient
    /// marker and a word from the model family, but the field it names is the
    /// one thing that can be dropped and retried. Refusing it left an endpoint
    /// that says exactly what is wrong failing every turn until the operator
    /// found the setting.
    ///
    /// The app sends a handful of sampling parameters too, and a 400 that names
    /// one of them is about that value, not about the cache field: retrying a
    /// "max_tokens too large" or "temperature must be between 0 and 2" without
    /// `prompt_cache_key` re-uploads the entire prompt (base64 images included)
    /// once per agent step and fails again. Those names are refused here for
    /// the same reason the model and tool names are.
    ///
    /// `reasoningEffortIsSent` is the resolved answer for the request that was
    /// just refused. A body about the reasoning effort is not about the cache
    /// key only while that field is actually in the request: once it is absent
    /// (no ladder, or already latched off) the reasoning retry cannot clear
    /// anything, and dropping the key is the only recovery left.
    nonisolated static func shouldRetryWithoutCacheKey(
        status: Int,
        body: String,
        reasoningEffortIsSent: Bool = false
    ) -> Bool {
        guard status == 400 || status == 422 else { return false }
        let lower = body.lowercased()
        if namesCacheKeyField(lower) { return true }
        // Retrying without the key re-uploads the whole prompt for nothing.
        // The reasoning retry (below) is the one that can clear this.
        if reasoningEffortIsSent, CloudReasoningProbe.namesReasoningEffortField(lower) { return false }
        if CloudTurnFailure.indicatesContextOverflow(lower) { return false }
        if CloudTurnFailure.indicatesImageRejection(lower) { return false }
        // Words that name a different part of the request. "function" is here
        // for the tool-calling refusals some endpoints answer with, not for the
        // field itself; a body that mentions it is not about the cache hint.
        let otherParts = [
            "invalid model", "unknown model", "model not found", "does not exist",
            "tool", "function", "schema", "messages",
            // Session-affinity headers handled by their own retry path: once
            // already dropped or withheld, a 400 naming them must fail rather
            // than re-upload the prompt without `prompt_cache_key`.
            "x-session-affinity", "x-session-id",
            // The sampling parameters this app actually sends. A 400 naming one
            // is a value problem no retry can fix.
            "max_tokens", "max_completion_tokens", "temperature", "top_p",
            "presence_penalty", "frequency_penalty", "tool_choice"
        ]
        if otherParts.contains(where: { lower.contains($0) }) { return false }
        return !reportsTransientCondition(lower)
    }

    /// Whether a rejection is worth retrying without `reasoning_effort`.
    ///
    /// The opposite posture to `shouldRetryWithoutCacheKey`'s blind retry: the
    /// field is only dropped when the body NAMES it. A vague 400 could be the
    /// model, the tools, the message shape or a gateway condition, and dropping
    /// the operator's chosen effort on one of those would silently change the
    /// answer they asked for. The two content refusals the chat path recovers
    /// from itself are refused for the same reason they are there: a context
    /// overflow or an image rejection is not about this field.
    ///
    /// Deliberately NOT gated on `reportsTransientCondition`: a body that names
    /// the field is at least partly about the field, the retry is one request,
    /// and dropping the effort is the only recovery that can turn a failing
    /// turn into an answer. What a transient marker must not do is LATCH --
    /// see `recordsReasoningRefusal` -- because that record outlives the
    /// gateway's bad minute and only Test & Sync or the Forget button clears it.
    nonisolated static func shouldRetryWithoutReasoningEffort(status: Int, body: String) -> Bool {
        guard status == 400 || status == 422 else { return false }
        let lower = body.lowercased()
        guard CloudReasoningProbe.namesReasoningEffortField(lower) else { return false }
        if CloudTurnFailure.indicatesContextOverflow(lower) { return false }
        if CloudTurnFailure.indicatesImageRejection(lower) { return false }
        return true
    }

    /// Whether a 400/422 is worth one retry with an adjusted `temperature`.
    ///
    /// SubQ Savant fixes `temperature` at 1 and rejects the generic cloud
    /// profile's 0.6/0.7 with `400 unsupported_value`; Moonshot/OpenAI
    /// reasoning endpoints likewise reject non-default sampling values.
    /// The body must NAME `temperature` and complain about its value or a
    /// fixed requirement -- a context-overflow or image refusal that merely
    /// mentions sampling is left to its own recovery path.
    nonisolated static func shouldRetryWithAdjustedTemperature(
        status: Int,
        body: String,
        sentTemperature: Double?
    ) -> Bool {
        shouldRetryWithAdjustedSampling(
            status: status,
            body: body,
            field: "temperature",
            sentValue: sentTemperature
        )
    }

    /// Regex fragment matching one sampling field's underscore, hyphen, or
    /// space spelling with word boundaries (`top_p` / `top-p` / `top p`).
    private nonisolated static func samplingFieldPattern(_ field: String) -> String {
        let parts = field.lowercased()
            .split(whereSeparator: { $0 == "_" || $0 == "-" || $0 == " " })
            .map { NSRegularExpression.escapedPattern(for: String($0)) }
        // `[_ -]?` covers `top_p`, `top-p`, `top p`, and camelCase `topP`
        // (matched case-insensitively) without matching unrelated words.
        return #"\b"# + parts.joined(separator: #"[_ -]?"#) + #"\b"#
    }

    private nonisolated static let otherSamplingFieldStems = [
        "temperature", "top_p", "presence_penalty", "frequency_penalty",
        "max_tokens", "max_completion_tokens", "reasoning_effort"
    ]

    private nonisolated static func samplingFieldRegexes(
        excluding field: String
    ) -> [NSRegularExpression] {
        let targetParts = field.lowercased()
            .split(whereSeparator: { $0 == "_" || $0 == "-" || $0 == " " })
            .map(String.init)
            .joined(separator: "_")
        return otherSamplingFieldStems.compactMap { stem in
            guard stem != targetParts else { return nil }
            return try? NSRegularExpression(
                pattern: samplingFieldPattern(stem),
                options: [.caseInsensitive]
            )
        }
    }

    private nonisolated static func targetFieldRegex(
        _ field: String
    ) -> NSRegularExpression? {
        try? NSRegularExpression(
            pattern: samplingFieldPattern(field),
            options: [.caseInsensitive]
        )
    }

    /// Clauses of the error message mentioning `field`: each slice starts at
    /// the sentence boundary before the field (so a complaint placed BEFORE
    /// the field, like `Invalid value for temperature: 0.6`, is included)
    /// unless another sampling field was mentioned earlier in the same
    /// sentence (its clause owns that prefix instead), and ends at the next
    /// sampling-field mention or segment boundary (`;`, newline, validator
    /// trailer). Field mentions are matched in underscore, hyphen, AND space
    /// spellings (`top_p` / `top-p` / `top p`, `presence_penalty` /
    /// `presence penalty`, `max_tokens` / `max tokens`), so another field's
    /// value never leaks into `temperature`.
    ///
    /// A period, semicolon, or newline ends the slice UNLESS it is followed
    /// by adjacent clauses that state a fixed-value/bound rule and name no
    /// other sampling field (`Invalid value for temperature: 0.6. Only 1 is
    /// allowed.`, `Invalid value for temperature: 0.6; must be 1`, Pydantic
    /// `detail[]` items joined with `; `). Extending
    /// even when the first sentence echoes the rejected number is safe
    /// because `samplingRetryValue` excludes both `sentValue` and echoed
    /// rejected values.
    nonisolated static func samplingFieldSlices(in body: String, field: String) -> [String] {
        let message = CloudReasoningProbe.messageText(from: body)
        let lower = message.lowercased()
        let otherFieldRegexes = samplingFieldRegexes(excluding: field)
        guard let fieldRegex = targetFieldRegex(field) else { return [] }

        func isNonDecimalPeriod(_ text: String, at index: String.Index) -> Bool {
            guard text[index] == "." else { return false }
            let next = text.index(after: index)
            if next < text.endIndex && text[next] == "." { return false }
            if index > text.startIndex && text[text.index(before: index)] == "." { return false }
            let prevDigit = index > text.startIndex && text[text.index(before: index)].isNumber
            let nextDigit = next < text.endIndex && text[next].isNumber
            return !(prevDigit && nextDigit)
        }
        func isValidatorTrailerAtComma(_ text: String, at index: String.Index) -> Bool {
            guard text[index] == "," else { return false }
            let rest = String(text[index...])
            return rest.range(
                of: #"^,\s*(?:field|input_value|input value|value)\s*[:=]"#,
                options: .regularExpression
            ) != nil
        }
        func namesOtherField(_ text: String) -> Bool {
            let range = NSRange(text.startIndex..<text.endIndex, in: text)
            return otherFieldRegexes.contains { $0.firstMatch(in: text, range: range) != nil }
        }

        var slices: [String] = []
        let fullNSRange = NSRange(lower.startIndex..<lower.endIndex, in: lower)
        for match in fieldRegex.matches(in: lower, range: fullNSRange) {
            guard let found = Range(match.range, in: lower) else { continue }
            // Walk back to the start of this sentence/clause.
            var scan = found.lowerBound
            while scan > lower.startIndex {
                let prev = lower.index(before: scan)
                let ch = lower[prev]
                if ch == ";" || ch == "\n" { break }
                if isNonDecimalPeriod(lower, at: prev) { break }
                scan = prev
            }
            let sentenceStart = scan
            let prefix = String(lower[sentenceStart..<found.lowerBound])
            let start = namesOtherField(prefix) ? found.lowerBound : sentenceStart

            var end = lower.endIndex
            // Stop at the next mention of a DIFFERENT sampling field in any spelling.
            let afterFieldNS = NSRange(found.upperBound..<lower.endIndex, in: lower)
            for regex in otherFieldRegexes {
                if let nextOther = regex.firstMatch(in: lower, range: afterFieldNS),
                   let r = Range(nextOther.range, in: lower),
                   r.lowerBound < end {
                    end = r.lowerBound
                }
            }

            // First find the end of the field's own sentence/segment.
            var ownSentenceEnd = end
            var index = found.upperBound
            while index < lower.endIndex && index < end {
                let ch = lower[index]
                if ch == ";" || ch == "\n" || isNonDecimalPeriod(lower, at: index)
                    || isValidatorTrailerAtComma(lower, at: index) {
                    ownSentenceEnd = index
                    break
                }
                index = lower.index(after: index)
            }

            let endedAtBoundary = ownSentenceEnd < lower.endIndex
                && (lower[ownSentenceEnd] == "." || lower[ownSentenceEnd] == ";"
                    || lower[ownSentenceEnd] == "\n")
            if endedAtBoundary {
                var extendedEnd = ownSentenceEnd
                var cursor = ownSentenceEnd
                while cursor < lower.endIndex {
                    // Advance past sentence/clause separators (`;`, newlines,
                    // periods), closing quotes, and whitespace.
                    while cursor < lower.endIndex {
                        let ch = lower[cursor]
                        if ch == "." || ch == ";" || ch == "\n" || ch.isWhitespace || ch == "\"" || ch == "'" {
                            cursor = lower.index(after: cursor)
                        } else {
                            break
                        }
                    }
                    guard cursor < lower.endIndex else { break }
                    var nextEnd = lower.endIndex
                    var scanNext = cursor
                    while scanNext < lower.endIndex {
                        let ch = lower[scanNext]
                        if ch == ";" || ch == "\n" || isNonDecimalPeriod(lower, at: scanNext)
                            || isValidatorTrailerAtComma(lower, at: scanNext) {
                            nextEnd = scanNext
                            break
                        }
                        scanNext = lower.index(after: scanNext)
                    }
                    let nextSentence = String(lower[cursor..<nextEnd])
                    if namesOtherField(nextSentence) { break }
                    let ruleMarkers = [
                        "only", "must", "should", "expected", "fixed", "allow",
                        "support", "permit", "require", "equal", "cannot", "can't",
                        "exceed", "at most", "at least", "between", "range"
                    ]
                    guard ruleMarkers.contains(where: { nextSentence.contains($0) }) else { break }
                    extendedEnd = nextEnd
                    cursor = nextEnd
                }
                end = max(ownSentenceEnd, min(extendedEnd, end))
            } else {
                end = ownSentenceEnd
            }
            slices.append(String(lower[start..<end]))
        }
        return slices
    }

    /// Whether a 400/422 naming `field` (`temperature`, `top_p`, or
    /// `presence_penalty`) is worth one retry with an adjusted or omitted
    /// value. Never latches anything and never touches other fields.
    nonisolated static func shouldRetryWithAdjustedSampling(
        status: Int,
        body: String,
        field: String,
        sentValue: Double?
    ) -> Bool {
        guard status == 400 || status == 422, sentValue != nil else { return false }
        let lower = body.lowercased()
        if CloudTurnFailure.indicatesContextOverflow(lower) { return false }
        if CloudTurnFailure.indicatesImageRejection(lower) { return false }
        if CloudTurnFailure.indicatesOutputBudgetRejection(lower) { return false }
        let slices = samplingFieldSlices(in: body, field: field)
        if slices.isEmpty {
            // JSON envelope where `param`/`loc` names the field and `message`
            // names only the fixed value (`only 1 is allowed`) or a generic
            // value complaint (`Invalid value` / `Unsupported value`).
            guard samplingFieldNamedInLocation(in: body, field: field) else { return false }
            if lower.contains("unsupported_value")
                || lower.contains("invalid_value")
                || lower.contains("invalid value")
                || lower.contains("unsupported value") {
                return true
            }
            let message = CloudReasoningProbe.messageText(from: body)
            let fallbackMarkers = [
                "only", "must", "should", "required", "fixed", "invalid", "unsupported",
                "cannot", "not allowed", "not permitted", "expected", "exceed", "at most", "at least"
            ]
            return fallbackMarkers.contains { message.contains($0) }
        }
        let markers = [
            "unsupported_value", "invalid_value", "unsupported value", "invalid value",
            "invalid", "fixed", "must be", "must equal", "should be", "should equal",
            "set to", "required", "only", "not support", "unsupported",
            "equal to", "allowed", "permitted", "between", "range", "cannot be changed",
            "must not", "should not", "cannot be", "not allowed", "not permitted", "not valid",
            "expected", "exceed", "at most", "at least", "cannot", "can't",
            "<=", ">=", "≤", "≥", "<", ">"
        ]
        if slices.contains(where: { slice in markers.contains { slice.contains($0) } }) {
            return true
        }
        // The body already names the field and states a fixed value the
        // extractor can read (`temperature must equal 1`, `top_p must equal
        // 0.95`): share the extractor instead of maintaining a second list.
        return samplingRetryValue(for: body, field: field, excluding: sentValue) != nil
    }

    /// Whether `field` is named in `param`/`loc` (or in the body when there is
    /// no JSON envelope), without requiring it in `message`.
    private nonisolated static func samplingFieldNamedInLocation(
        in body: String,
        field: String
    ) -> Bool {
        guard let regex = targetFieldRegex(field) else { return false }
        if let envelope = CloudReasoningProbe.errorEnvelope(from: body) {
            return envelope.locations.contains { loc in
                let range = NSRange(loc.startIndex..<loc.endIndex, in: loc)
                return regex.firstMatch(in: loc, range: range) != nil
            }
        }
        let lower = body.lowercased()
        let range = NSRange(lower.startIndex..<lower.endIndex, in: lower)
        return regex.firstMatch(in: lower, range: range) != nil
    }

    /// The fixed value a refusal names for `field` (`only 0.95 is allowed`,
    /// `fixed at 1`, `must be 0`, `should be 1`, `should equal 0.95`,
    /// `can only be 1`, `must only be 1`, `required to be 1`, `expected 1`,
    /// `expected: 1`, `expected temperature to be 1`, `must be set to 1`,
    /// `top_p=0.95`), or nil when no fixed value is stated (caller then omits
    /// the field on its one retry).
    ///
    /// A bound (`must be 1.5 or less`, `less than or equal to 2`, `greater than
    /// or equal to 0.5`, `at most 10`, `between 0 and 2`, `cannot exceed 1`,
    /// `must be 0 to 2`, `must be 0..2`, `must be 0-2`) or a negation
    /// (`must not be 1`) is not a fixed value and yields nil. Negative fixed
    /// values (`presence_penalty must be -1`) are honoured. `excluding` drops
    /// the value the rejected request actually sent: an error echoing it
    /// (`Invalid top_p: 0.9`) must not be read as the value to retry with --
    /// the caller omits the field instead.
    nonisolated static func samplingRetryValue(
        for body: String,
        field: String,
        excluding sentValue: Double? = nil
    ) -> Double? {
        var slices = samplingFieldSlices(in: body, field: field)
        if slices.isEmpty,
           samplingFieldNamedInLocation(in: body, field: field) {
            // Envelope where `param`/`loc` names the field and the message
            // only states the fixed value (`only 1 is allowed`, `Must be 1.`).
            // Read the message only when it does not mention a DIFFERENT
            // sampling field, and split at sentence/segment boundaries so a
            // trailing period (`Must be 1.`) never sticks to the number.
            let message = CloudReasoningProbe.messageText(from: body)
            let otherRegexes = samplingFieldRegexes(excluding: field)
            let msgNS = NSRange(message.startIndex..<message.endIndex, in: message)
            let namesOtherField = otherRegexes.contains {
                $0.firstMatch(in: message, range: msgNS) != nil
            }
            if !namesOtherField, !message.isEmpty {
                slices = CloudTurnFailure.nonDecimalClauses(in: message)
                    .map {
                        $0.trimmingCharacters(in: CharacterSet(charactersIn: " \t\r\n.\"'"))
                    }
                    .filter { !$0.isEmpty }
            }
        }
        let number = #"(?<![\d.])(-?(?:\d+(?:\.\d+)?|\.\d+))(?!\d|\.\d)"#
        let fieldPat = samplingFieldPattern(field)
        // A number sitting in the rejected-value position (`Invalid value:
        // 0.6 for temperature`, `temperature: 0.6 is not supported`,
        // `input_value: 0.6`) is the value that was REFUSED, never the fixed
        // value to retry with -- even when `sentValue` was nil or differs.
        let rejectedEchoPatterns = [
            #"(?:invalid|unsupported)\s+value\s*:\s*[`"']?"# + number,
            #"(?:invalid|unsupported)\s+value\s+for\s+"# + fieldPat + #"\s*[:=]\s*[`"']?"# + number,
            #"(?:invalid|unsupported)\s+"# + fieldPat + #"\s*[:=]\s*[`"']?"# + number,
            #"input_value\s*[:=]\s*[`"']?"# + number,
            #"\b(?:got|received)\s*[:=]?\s*[`"']?"# + number,
            fieldPat + #"\s*[:=]\s*[`"']?"# + number + #"\s+(?:is\s+)?(?:not\s+supported|unsupported|not\s+valid|invalid|not\s+allowed)"#
        ]
        var echoedValues: [Double] = []
        for slice in slices {
            let nsRange = NSRange(slice.startIndex..<slice.endIndex, in: slice)
            for pattern in rejectedEchoPatterns {
                guard let regex = try? NSRegularExpression(pattern: pattern) else { continue }
                for match in regex.matches(in: slice, range: nsRange) where match.numberOfRanges > 1 {
                    if let r = Range(match.range(at: 1), in: slice), let v = Double(slice[r]) {
                        echoedValues.append(v)
                    }
                }
            }
        }
        let patterns = [
            #"fixed\s+(?:at|to)\s*[`"']?"# + number,
            #"\b(?:is|are)\s+equal\s+to\s*[`"']?"# + number,
            #"(?:must|should)\s+(?:only\s+)?(?:be\s+(?:(?:exactly\s+)|(?:equal|set)\s+to\s*)?|equal(?:\s+to)?\s*)[`"']?"# + number,
            #"(?:can|could)\s+only\s+be\s*[`"']?"# + number,
            #"(?:is\s+)?required\s+to\s+be\s*[`"']?"# + number,
            #"\bset\s+to\s*[`"']?"# + number,
            #"only\s+"# + fieldPat + #"\s+[`"']?"# + number + #"\s*(?:is\s+)?(?:allowed|supported|permitted)"#,
            #"only\s+(?:supports?\s+|allows?\s+)?[`"']?"# + number + #"\s*(?:is\s+)?(?:allowed|supported|permitted)"#,
            #"only\s+[`"']?"# + number,
            #"\bexpected\s+"# + fieldPat + #"\s+to\s+be\s*[`"']?"# + number,
            #"\bexpected\s*(?:to\s+be\s*|[:=]\s*|\s+)[`"']?"# + number,
            fieldPat + #"\s*[=:]\s*[`"']?"# + number
        ]
        for slice in slices {
            let nsRange = NSRange(slice.startIndex..<slice.endIndex, in: slice)
            for pattern in patterns {
                guard let regex = try? NSRegularExpression(pattern: pattern) else { continue }
                for match in regex.matches(in: slice, range: nsRange)
                where match.numberOfRanges > 1 {
                    guard let range = Range(match.range(at: 1), in: slice),
                          let value = Double(slice[range]),
                          !isBoundValue(numberRange: match.range(at: 1), in: slice)
                    else { continue }
                    if let sentValue, abs(value - sentValue) < 1e-9 { continue }
                    if echoedValues.contains(where: { abs(value - $0) < 1e-9 }) { continue }
                    return value
                }
            }
        }
        return nil
    }

    /// Whether the number at `numberRange` is part of a comparison or range
    /// (`or less`, `less than or equal to`, `greater than or equal to`,
    /// `between 0 and 2`, `at most`, `max`, ...) or a negation (`must not be 1`)
    /// instead of standing alone as a fixed requirement. Checks BOTH the text
    /// before the number (`less than or equal to 2`) and after it (`1.5 or
    /// less`), so a bound never masquerades as a fixed value.
    private nonisolated static func isBoundValue(
        numberRange: NSRange,
        in slice: String
    ) -> Bool {
        guard let matched = Range(numberRange, in: slice) else { return true }
        let head = String(slice[..<matched.lowerBound])
            .trimmingCharacters(in: CharacterSet(charactersIn: " \t\n\r\"'`"))
            .lowercased()
        let tail = String(slice[matched.upperBound...])
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()

        let headBounds = [
            "less than", "less than or equal to", "greater than",
            "greater than or equal to", "at most", "at least", "more than",
            "no more than", "no less than", "fewer than", "under", "over",
            "below", "above", "<", "<=", ">", ">=", "≤", "≥", "not be", "not equal to",
            "cannot be", "can't be", "exceed", "exceeds", "cannot exceed",
            "between"
        ]
        if headBounds.contains(where: { head.hasSuffix($0) }) {
            return true
        }
        // `between 0 and 2` / `range [0, 2]` / `[0, 2]` for either endpoint.
        for pattern in [
            #"between\s+-?(?:\d+(?:\.\d+)?|\.\d+)\s+and\s*$"#,
            #"(?:range\s*)?\[\s*-?(?:\d+(?:\.\d+)?|\.\d+)\s*,\s*$"#,
            #"(?:range\s*)?\[\s*$"#
        ] where head.range(of: pattern, options: .regularExpression) != nil {
            return true
        }

        let tailBounds = [
            "or less", "or more", "or higher", "or lower", "or greater",
            "or equal", "or below", "or above", "or under", "or over",
            "at most", "at least", "maximum", "minimum", "max", "min"
        ]
        if tailBounds.contains(where: { tail.hasPrefix($0) }) {
            return true
        }
        // A list of allowed values (`must be 1 or 2`, `must be 0.7 or 0.6`,
        // `must be one of 1, 2`, `allowed values: 1, 2`) is NOT a single fixed
        // value: omit the field on retry rather than blindly taking the first
        // number. `, got 0.6` / `, received 0.6` trailers do NOT match because
        // they are followed by a word, not a number.
        if tail.range(
            of: #"^\s*(?:or\s+|,\s*)-?(?:\d|\.\d)"#,
            options: .regularExpression
        ) != nil {
            return true
        }
        if head.range(
            of: #"(?:one\s+of|allowed\s+values?|valid\s+values?|accepted\s+values?|supported\s+values?|options?)\s*[:=\[]?\s*$"#,
            options: .regularExpression
        ) != nil {
            return true
        }
        // Range tails after the lower endpoint: `0 to 2`, `0..2`, `0-2`,
        // `0 - 2`, `0 < temperature < 2`, `0 <= x <= 2`.
        let rangeTailPatterns = [
            #"^to\s+-?(?:\d|\.\d)"#,
            #"^\.\.\s*[=<]?\s*-?(?:\d|\.\d)"#,
            #"^-\s*(?:\d|\.\d)"#,
            #"^<\s*"#,
            #"^<=\s*"#,
            #"^>=\s*"#,
            #"^≤\s*"#,
            #"^≥\s*"#
        ]
        return rangeTailPatterns.contains {
            tail.range(of: $0, options: .regularExpression) != nil
        }
    }

    /// The `temperature` to send on that one retry: any fixed value the
    /// refusal names (`fixed at 1`, `must be 0.7 for this model`), excluding
    /// the value already sent. A bound (`must be 1.5 or less`, `between 0 and
    /// 2`) yields nil so the caller omits the field and lets the provider use
    /// its own default. `top_p must be 1` in a temperature error is ignored.
    nonisolated static func temperatureRetryValue(
        for body: String,
        sentValue: Double? = nil
    ) -> Double? {
        samplingRetryValue(for: body, field: "temperature", excluding: sentValue)
    }

    /// Whether a body that was already retried WITHOUT `reasoning_effort` is
    /// evidence about the endpoint's schema, i.e. whether the rejection may be
    /// recorded as a refusal for this model.
    ///
    /// Three conditions: the body must NAME the field (a vague 400 proves
    /// nothing), it must not be describing a condition that clears by itself,
    /// and it must not be complaining about the VALUE that was sent. The second
    /// is what a gateway "rate limit exceeded … reasoning_effort" 400 would
    /// otherwise turn into a durable UserDefaults refusal written on the
    /// strength of the retry having succeeded once the window reopened; the
    /// third is the same defect from the other direction, because one rejected
    /// value (or a reply budget the endpoint insists on) is not a model-wide
    /// "no reasoning control".
    ///
    /// Only the LATCH is guarded, not the retry: see
    /// `shouldRetryWithoutReasoningEffort` for why the retry stays generous.
    nonisolated static func recordsReasoningRefusal(body: String) -> Bool {
        let lower = body.lowercased()
        guard CloudReasoningProbe.namesReasoningEffortField(body) else { return false }
        guard !CloudReasoningProbe.refusalIsAboutTheValue(body) else { return false }
        // Transient markers are checked against the reasoning-scoped message
        // (plus the raw body only when no `detail[]` scoped the error), so a
        // sibling `max_tokens` error saying "try again" cannot mask a real
        // `extra_forbidden` refusal of `reasoning_effort`.
        let scopedMessage = CloudReasoningProbe.reasoningMessageText(from: body)
        let transientSource = scopedMessage.isEmpty ? lower : scopedMessage
        return !reportsTransientCondition(transientSource)
    }

    /// Whether a body reports a condition that clears by itself. Both retry
    /// paths and the probe read this one list, so "the gateway was busy" cannot
    /// be a reason in one place and evidence in another.
    nonisolated static func reportsTransientCondition(_ body: String) -> Bool {
        let lower = body.lowercased()
        return transientRefusalMarkers.contains { lower.contains($0) }
    }

    /// Phrases a gateway uses for a condition that clears by itself. Re-sending
    /// the request without a hint cannot fix any of them, and the refusal must
    /// never be read as a statement about the endpoint's schema.
    nonisolated static let transientRefusalMarkers = [
        "concurrency", "rate limit", "rate-limit", "rate_limit",
        "too many requests", "try again", "temporarily", "temporary",
        "overloaded", "quota", "busy", "unavailable", "timeout", "timed out"
    ]

    /// Whether a rejection body points at `prompt_cache_key` itself.
    ///
    /// This is the only evidence that lets the latch switch the field off for
    /// the rest of the process. A vague 400 proves nothing about the endpoint's
    /// schema, and a transient one is worse: the built-in providers' Settings
    /// row is read-only, so a wrongly latched hint stayed off until relaunch.
    nonisolated static func namesCacheKeyField(_ body: String) -> Bool {
        let lower = body.lowercased()
        return lower.contains("prompt_cache_key") || lower.contains("prompt cache key")
    }

    // MARK: Models

    /// Decodes a provider's `GET /models` payload. The OpenAI shape
    /// (`{"data":[{"id":…}]}`) is authoritative; the others are tolerated
    /// because a provider added in Settings may publish a bare array, a
    /// string array, or a `models` key, and failing a connection test over an
    /// envelope difference helps nobody.
    ///
    /// Capacity rides in the same payload on providers that publish it
    /// (OpenCode: `limit.context` / `limit.output`; vLLM and others:
    /// `max_model_len` / `max_output_tokens`). Those facts are read here and
    /// nowhere else, so every caller sees the same catalog.
    nonisolated static func decodeModelCatalog(from data: Data) -> [CloudModelCatalogEntry] {
        guard let object = try? JSONSerialization.jsonObject(with: data) else { return [] }

        var entries: [CloudModelCatalogEntry] = []
        func append(_ value: Any?) {
            if let id = value as? String {
                entries.append(CloudModelCatalogEntry(id: id))
            } else if let entry = value as? [String: Any], let id = entry["id"] as? String {
                entries.append(CloudModelCatalogEntry(
                    id: id,
                    contextWindowTokens: contextWindowTokens(in: entry),
                    maxOutputTokens: maxOutputTokens(in: entry),
                    reasoningEffortValues: reasoningEffortValues(in: entry)
                ))
            }
        }

        if let array = object as? [Any] {
            array.forEach(append)
        } else if let dictionary = object as? [String: Any] {
            if let list = dictionary["data"] as? [Any] {
                list.forEach(append)
            } else if let list = dictionary["models"] as? [Any] {
                list.forEach(append)
            }
        }

        var seen = Set<String>()
        return entries.compactMap { entry in
            let id = entry.id.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !id.isEmpty, seen.insert(id).inserted else { return nil }
            return CloudModelCatalogEntry(
                id: id,
                contextWindowTokens: entry.contextWindowTokens,
                maxOutputTokens: entry.maxOutputTokens,
                reasoningEffortValues: entry.reasoningEffortValues
            )
        }
    }

    /// The id-only view of the same payload, kept for callers and tests that
    /// only need the registration list.
    nonisolated static func decodeModelIds(from data: Data) -> [String] {
        decodeModelCatalog(from: data).map(\.id)
    }

    private nonisolated static func contextWindowTokens(in entry: [String: Any]) -> Int? {
        let limit = entry["limit"] as? [String: Any]
        let candidates: [Any?] = [
            limit?["context"],
            entry["context_length"],
            entry["max_model_len"],
            entry["context_window"],
            entry["max_context_tokens"]
        ]
        for candidate in candidates {
            if let window = positiveInt(candidate),
               window >= CloudContextPolicy.minimumPlausibleWindow {
                return window
            }
        }
        return nil
    }

    private nonisolated static func maxOutputTokens(in entry: [String: Any]) -> Int? {
        let limit = entry["limit"] as? [String: Any]
        let candidates: [Any?] = [
            limit?["output"],
            entry["max_output_tokens"],
            entry["max_completion_tokens"]
        ]
        for candidate in candidates {
            // The same plausibility rule the resolution applies, so a row can
            // never show a cap the budget silently ignores: a published `1`
            // would truncate every answer to one token.
            if let maxOutput = positiveInt(candidate),
               maxOutput >= CloudContextPolicy.minimumPlausibleOutputLimit {
                return maxOutput
            }
        }
        return nil
    }

    /// Reads whatever a catalog publishes about accepted effort values.
    ///
    /// Each shape below answers the SAME question for ONE model, so the first
    /// that names a ladder wins and the rest are not read. They used to be
    /// UNIONED, which offered values the model never published: a gateway that
    /// names a model's efforts in one field and its serving variants
    /// (`fp8`, `max`) in another produced a menu whose options the endpoint
    /// rejects, and "the whole range, including words that belong to some other
    /// model" is what that union reads as.
    ///
    /// Precedence, most model-specific first: models.dev's `reasoning_options`
    /// entries of type effort, Synthetic's `reasoning_parameters.efforts`,
    /// OpenCode Zen's `capabilities.reasoning.effort`(`s`), this app's own
    /// `capabilities.reasoning_effort_values` convention, a bare
    /// `reasoning_effort_values` array, and LAST a `variants` object (or array
    /// of variant records), which is the one shape that also carries things
    /// that are not effort levels at all.
    ///
    /// `reasoning: false` -- and a `capabilities.reasoning` object saying
    /// `supported: false` -- is a definite "no control" and answers an EMPTY
    /// list, which outranks any ladder beside it. A supported model with no
    /// values stays nil: unknown, never "any value".
    private nonisolated static func reasoningEffortValues(in entry: [String: Any]) -> [String]? {
        if let reasoning = entry["reasoning"] as? Bool, reasoning == false { return [] }
        let capabilities = entry["capabilities"] as? [String: Any]
        if let reasoning = capabilities?["reasoning"] as? [String: Any],
           let supported = reasoning["supported"] as? Bool,
           supported == false {
            return []
        }

        if let options = entry["reasoning_options"] as? [[String: Any]] {
            let values = options
                .filter { ($0["type"] as? String)?.lowercased() == "effort" }
                .flatMap { $0["values"] as? [String] ?? [] }
            if let ladder = ladder(from: values) { return ladder }
        }
        // Two gateways publish the ladder on the model entry itself rather
        // than in a field this app invented: Synthetic names it as
        // `reasoning_parameters.efforts`, OpenCode Zen nests it under
        // `capabilities.reasoning.effort`. Both are authoritative in a way a
        // probe cannot be -- a probe learns only from a refusal, so a provider
        // that ACCEPTS an unknown value teaches it nothing.
        if let parameters = entry["reasoning_parameters"] as? [String: Any],
           let ladder = ladder(from: effortWords(parameters["efforts"])) {
            return ladder
        }
        if let reasoning = capabilities?["reasoning"] as? [String: Any] {
            let values = effortWords(reasoning["effort"]) + effortWords(reasoning["efforts"])
            if let ladder = ladder(from: values) { return ladder }
        }
        if let list = capabilities?["reasoning_effort_values"] as? [String],
           let ladder = ladder(from: list) {
            return ladder
        }
        if let list = entry["reasoning_effort_values"] as? [String],
           let ladder = ladder(from: list) {
            return ladder
        }

        // The last resort, because this is the one field whose keys are not
        // necessarily effort levels: the same object carries a provider's
        // quantization and tuning variants (`fp8`, `bf16`, `instruct`), so only
        // keys that NAME a level are read. A word this build does not know is
        // dropped here rather than sent; the probe and the per-model override
        // are how a genuinely new value arrives. The array form needs no gate,
        // because each record says it carries a reasoning effort.
        if let variants = entry["variants"] as? [String: Any] {
            let keys = variants.keys.filter {
                CloudReasoningVocabulary.rank($0) < CloudReasoningVocabulary.canonical.count
            }
            if let ladder = ladder(from: Array(keys)) { return ladder }
        }
        if let variants = entry["variants"] as? [[String: Any]] {
            let ids = variants
                .filter { $0["reasoningEffort"] != nil || $0["reasoning_effort"] != nil }
                .compactMap { $0["id"] as? String }
            if let ladder = ladder(from: ids) { return ladder }
        }
        return nil
    }

    /// One published list in canonical order, or nil when it names nothing.
    private nonisolated static func ladder(from values: [String]) -> [String]? {
        let ordered = CloudReasoningVocabulary.canonicalOrder(values)
        return ordered.isEmpty ? nil : ordered
    }

    /// A published list of effort words, tolerating a lone string. Anything
    /// else (an object, a number) is not a ladder and contributes nothing.
    private nonisolated static func effortWords(_ value: Any?) -> [String] {
        if let list = value as? [String] { return list }
        if let single = value as? String { return [single] }
        return []
    }

    /// Reads a catalog number without inventing one. JSON bridges booleans as
    /// `NSNumber`, so the boolean check has to come first; a non-finite or
    /// oversized value is a units mistake, not capacity.
    private nonisolated static func positiveInt(_ value: Any?) -> Int? {
        switch value {
        case let string as String:
            return Int(string.trimmingCharacters(in: .whitespacesAndNewlines))
        case let number as NSNumber:
            guard CFGetTypeID(number) != CFBooleanGetTypeID() else { return nil }
            let double = number.doubleValue
            // A fractional token count is not capacity, and truncating it would
            // price a turn against a number the catalog never published.
            guard double.isFinite,
                  double >= 1,
                  double < Double(Int.max),
                  double == double.rounded(.towardZero) else { return nil }
            return Int(double)
        default:
            return nil
        }
    }

    func fetchModelCatalog() async throws -> [CloudModelCatalogEntry] {
        let data = try await fetchModelData()
        return Self.decodeModelCatalog(from: data)
    }

    func fetchModelIds() async throws -> [String] {
        try await fetchModelCatalog().map(\.id)
    }

    /// One deliberately-refused request, to learn a model's effort ladder.
    ///
    /// Its own tiny request rather than `makeRequest`: the turn body's shape is
    /// byte-pinned by tests and a probe must not be able to disturb it. A 4xx
    /// never reaches inference, so the normal outcome costs nothing; the
    /// exception is a provider that ACCEPTS the sentinel, which bills one
    /// output token and teaches us nothing.
    ///
    /// A cancelled pass (Test & Sync stopped mid-catalog) spends nothing: the
    /// caller's loop would otherwise keep asking one model at a time for a
    /// result nobody is waiting for.
    func probeReasoningLadder(model: String) async -> CloudReasoningProbeOutcome {
        guard !Task.isCancelled else { return .stopProbing }
        guard let body = CloudReasoningProbe.probeBody(model: model) else { return .noLadder }
        var request = URLRequest(url: chatURL)
        request.httpMethod = "POST"
        request.httpBody = body
        request.timeoutInterval = 8
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")

        do {
            let (bytes, response) = try await session.bytes(for: request)
            guard let http = response as? HTTPURLResponse else {
                bytes.task.cancel()
                return .noLadder
            }
            guard !(200..<300).contains(http.statusCode) else {
                // Accepted: the field exists but the ladder is unknown. Never
                // invent options from this. `.accepted` rather than `.noLadder`
                // because a stale refusal recorded for this model is now known
                // to be wrong, and only this outcome can say so.
                bytes.task.cancel()
                return .accepted
            }
            let body = await Self.drain(bytes, limit: Self.errorBodyParseLimit)
            // A cancelled pass has a PARTIAL body: a ladder cut in half would
            // read as absent (or worse, as a shorter set), and the caller's
            // loop is already stopping.
            guard !Task.isCancelled else { return .stopProbing }
            switch http.statusCode {
            case 400, 422:
                // The body, redacted but not summarized: the display summary is
                // capped at 240 characters, and a verbose gateway error whose
                // ladder sits past that cap used to be recorded as a refusal
                // for a model that had just named its menu. `drain` keeps up to
                // `errorBodyParseLimit` (64 KB) and consumes the rest to return
                // the connection.
                let parserBody = CloudChatClient.redactedErrorBody(body, apiKey: apiKey)
                // Explicit field refusals are checked BEFORE ladder parsing:
                // a gateway that says "unsupported parameter: reasoning_effort
                // (allowed values for other models: low, medium)" refuses the
                // field, and must never persist a `.probe` ladder or clear a
                // real refusal. `ladder(fromRefusalBody:)` also guards itself.
                if Self.recordsReasoningRefusal(body: parserBody) {
                    return .refused
                }
                if let ladder = CloudReasoningProbe.ladder(fromRefusalBody: parserBody) {
                    return .ladder(ladder)
                }
                // A refusal that NAMES the field without naming a ladder is an
                // answer, not silence: this endpoint does not take
                // reasoning_effort for this model. Reporting .noLadder left no
                // record at all, so every pass re-asked the same question and
                // the composer called a definite "no" undiscovered.
                //
                // Only while the body is about the schema: one that also
                // reports a rate limit or a temporary outage is a 400 the
                // gateway chose, and recording it would hide a working menu
                // until the operator found the Forget button. `.stopProbing` is
                // the honest outcome there -- nothing was learned, and the
                // caller must not spend the rest of the catalog on it.
                if CloudReasoningProbe.refusalIsAboutTheValue(parserBody) {
                    // "Invalid value for reasoning_effort: __dynamoe_probe__"
                    // proves the FIELD exists; the probe simply cannot learn
                    // the ladder from it. Recording it as a model-wide refusal
                    // hid a working menu, and answering `.noLadder` left an
                    // earlier refusal in place for a model the endpoint had
                    // just accepted.
                    return .accepted
                }
                if CloudReasoningProbe.namesReasoningEffortField(parserBody) {
                    return .stopProbing
                }
                return .noLadder
            case 401, 402, 403, 404, 408, 409, 425, 429, 500...599:
                // Credentials, payment, quota or the server itself: hammering
                // the rest of the catalog would only spend the same refusal
                // again.
                return .stopProbing
            default:
                return .noLadder
            }
        } catch {
            return .stopProbing
        }
    }

    private func fetchModelData() async throws -> Data {
        var request = URLRequest(url: modelsURL)
        request.httpMethod = "GET"
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")

        do {
            let (data, response) = try await session.data(for: request)
            guard let http = response as? HTTPURLResponse else {
                throw CloudTurnFailure.invalidResponse("The provider returned a non-HTTP response.")
            }
            guard (200..<300).contains(http.statusCode) else {
                let body = String(decoding: data.prefix(4096), as: UTF8.self)
                throw CloudTurnFailure.httpStatus(
                    code: http.statusCode,
                    summary: CloudChatClient.redactedErrorSummary(body, apiKey: self.apiKey)
                )
            }
            return data
        } catch let failure as CloudTurnFailure {
            throw failure
        } catch {
            // A model listing never reaches inference, so nothing here is billed.
            throw CloudTurnFailure.transportFailure(error, requestWasSent: false)
        }
    }

    /// Maximum bytes of a non-2xx error body retained for refusal parsers
    /// (`CloudTurnReceipt.errorBody`, `reasoningRejectionBody`, probe ladder
    /// parsing). Generous enough that verbose gateway envelopes do not push a
    /// named cap or ladder past the cut, while still bounded against an
    /// endpoint streaming an endless error page.
    private nonisolated static let errorBodyParseLimit = 65_536

    /// Reads an error body, keeping at most `limit` bytes.
    ///
    /// The sequence is consumed past the kept prefix instead of abandoned at
    /// it: a partially-read response stays claimed by the shared session (its
    /// data task alive, its connection unreusable) until the server closes on
    /// its own. Error bodies are short, so reading to EOF costs nothing and
    /// returns the connection to the pool. `hardCap` stops an endpoint that
    /// answers with an endless body; hitting it cancels the underlying task so
    /// nothing is left running.
    private static func drain(_ bytes: URLSession.AsyncBytes, limit: Int) async -> String {
        let hardCap = max(limit, 256 * 1024)
        var data = Data()
        var consumed = 0
        do {
            for try await byte in bytes {
                consumed += 1
                if data.count < limit { data.append(byte) }
                if consumed >= hardCap {
                    bytes.task.cancel()
                    break
                }
            }
        } catch {
            return String(decoding: data, as: UTF8.self)
        }
        return String(decoding: data, as: UTF8.self)
    }
}

// MARK: - Anthropic-Compatible Service (stub)

/// Placeholder for Synthetic's `/anthropic` surface. Declared against the
/// same seam as the OpenAI service so switching flavors later is a matter of
/// implementing this class, never rewiring call sites. Fails explicitly
/// rather than silently pretending to stream.
nonisolated final class AnthropicCloudChatService: CloudChatServicing, @unchecked Sendable {
    func streamTurn(
        model: String,
        messages: [CloudChatMessage],
        params: CloudChatGenerationParams,
        tools: [ToolDefinition]?,
        receipt: CloudTurnReceipt?
    ) -> AsyncStream<CloudTurnEvent> {
        AsyncStream { continuation in
            let failure = CloudTurnFailure.unsupportedFlavor(flavor: CloudApiFlavor.anthropic.rawValue)
            receipt?.record(failure: failure)
            continuation.yield(.failed(failure))
            continuation.finish()
        }
    }

    func fetchModelIds() async throws -> [String] {
        throw CloudTurnFailure.unsupportedFlavor(flavor: CloudApiFlavor.anthropic.rawValue)
    }
}

// MARK: - Client Facade

/// `Retry-After` in seconds, clamped to a minute.
///
/// The header comes in two spellings: delta-seconds, and an HTTP-date. A date
/// is converted against the local clock, which is the best a client can do; a
/// date already in the past is zero. The clamp keeps a provider that asks for
/// an hour from parking the run that long — one retry is the whole budget this
/// loop has.
nonisolated enum CloudRetryAfter {
    static func seconds(from response: HTTPURLResponse) -> Double? {
        guard let raw = response.value(forHTTPHeaderField: "Retry-After")?
            .trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else { return nil }
        let seconds: Double?
        if let delta = Double(raw) {
            seconds = delta
        } else {
            let formatter = DateFormatter()
            formatter.locale = Locale(identifier: "en_US_POSIX")
            formatter.timeZone = TimeZone(secondsFromGMT: 0)
            formatter.dateFormat = "EEE, dd MMM yyyy HH:mm:ss zzz"
            seconds = formatter.date(from: raw)?.timeIntervalSinceNow
        }
        guard let seconds, seconds.isFinite else { return nil }
        return min(max(seconds, 0), 60)
    }
}

/// One turn's worth of provider client. Construct per turn (or per
/// connection test): the underlying URLSession is shared per endpoint, so a
/// multi-step agent run reuses connections, while a per-turn client means a
/// rotated key is picked up without restarting anything.
public nonisolated final class CloudChatClient: @unchecked Sendable {
    /// Summarizes a non-2xx provider response body and redacts credentials
    /// before the text reaches run records, UI errors, or coordinator prompts.
    /// A proxy that echoes `Authorization: Bearer …` in a 400/5xx body must
    /// never leak the API key into durable state or `[SUBAGENT_RESULT]`.
    ///
    /// This is a DISPLAY summary: `SubQDecisionClient.redactedErrorDetail` caps
    /// it at 240 characters. Parsers must not read it -- a ladder at the end of
    /// a verbose gateway error would be cut off -- so they use
    /// `redactedErrorBody` instead.
    public static func redactedErrorSummary(_ rawBody: String, apiKey: String) -> String {
        // The same 240-character cap `SubQDecisionClient.redactedErrorDetail`
        // applies, kept here so a display summary does not grow: the point of
        // splitting the redaction out is that PARSERS can see the whole body,
        // not that run records should.
        var cleaned = redactedErrorBody(rawBody, apiKey: apiKey)
        let cap = SubQDecisionClient.maximumErrorDetailCharacters
        if cleaned.count > cap {
            cleaned = String(cleaned.prefix(cap)) + "… (truncated)"
        }
        return MCPHTTPTransport.summarizeErrorBody(cleaned)
    }

    /// The body itself with the credential removed and nothing truncated away.
    /// The refusal parsers read this: they must see the same text the provider
    /// sent, or a long gateway message loses the ladder it names and the two
    /// paths (probe and turn) can disagree about one response.
    public static func redactedErrorBody(_ rawBody: String, apiKey: String) -> String {
        // Redact BEFORE any truncation so a credential straddling a summary
        // boundary cannot leak its prefix.
        var cleaned = rawBody
        if !apiKey.isEmpty {
            for secret in [apiKey, "Bearer \(apiKey)"] where !secret.isEmpty {
                cleaned = cleaned.replacingOccurrences(of: secret, with: "[redacted]")
            }
        }
        return cleaned.replacingOccurrences(
            of: #"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{6,}"#,
            with: "Bearer [redacted]",
            options: .regularExpression
        )
    }
    /// Idle (between-bytes) timeout for a chat turn. Generous on purpose: a
    /// large prompt or a reasoning model can take longer than half a minute to
    /// first token, and the timeout only has to catch a wedged connection.
    public static let defaultRequestTimeout: TimeInterval = 120

    public let provider: CloudProvider
    public let flavor: CloudApiFlavor
    private let service: CloudChatServicing

    public init(
        provider: CloudProvider,
        flavor: CloudApiFlavor = .openAI,
        apiKey: String,
        requestTimeout: TimeInterval = CloudChatClient.defaultRequestTimeout
    ) {
        self.provider = provider
        self.flavor = flavor
        switch flavor {
        case .openAI:
            self.service = OpenAICloudChatService(
                chatURL: provider.chatCompletionsURL,
                modelsURL: provider.modelsURL,
                apiKey: apiKey,
                requestTimeout: requestTimeout,
                cacheHints: provider.resolvedCacheHints,
                providerId: provider.id
            )
        case .anthropic:
            self.service = AnthropicCloudChatService()
        }
    }

    /// The same facade over an injected transport, so a test can drive the
    /// terminal-event rules of `completeText` without a network.
    init(provider: CloudProvider, flavor: CloudApiFlavor = .openAI, service: CloudChatServicing) {
        self.provider = provider
        self.flavor = flavor
        self.service = service
    }

    /// Builds a client from the Keychain, or nil when the provider has no
    /// stored key — the send path turns that into an actionable chat error.
    public static func makeStored(
        provider: CloudProvider,
        flavor: CloudApiFlavor = .openAI
    ) -> CloudChatClient? {
        try? makeStoredResult(provider: provider, flavor: flavor).get()
    }

    /// The same lookup with the reason kept. A missing key, a refusal to read
    /// one, and a key that is still in the older keychain are three different
    /// things for the person reading the message.
    public static func makeStoredResult(
        provider: CloudProvider,
        flavor: CloudApiFlavor = .openAI
    ) -> Result<CloudChatClient, CloudTurnFailure> {
        let store = CloudSecretStore.shared
        switch storedKeyResult(
            providerName: provider.displayName,
            read: store.read(providerId: provider.id),
            // Evaluated only when the read established nothing: the existence
            // check is attributes-only (so it cannot prompt) but it is still a
            // keychain round trip per token, and a readable key settles it.
            existsInEitherKeychain: { store.exists(providerId: provider.id) }
        ) {
        case .success(let key):
            return .success(CloudChatClient(provider: provider, flavor: flavor, apiKey: key))
        case .failure(let failure):
            return .failure(failure)
        }
    }

    /// The lookup rule as a pure function of the two keychain answers, so each
    /// outcome can be exercised without a keychain.
    static func storedKeyResult(
        providerName: String,
        read: SecretAccessResult,
        existsInEitherKeychain: () -> Bool
    ) -> Result<String, CloudTurnFailure> {
        switch read {
        case .found(let key) where !key.isEmpty:
            return .success(key)
        case .found:
            // An empty stored item is not a credential. Asking `exists` here
            // would find that same empty item and report "still in the older
            // keychain, import it" about a key that could never work.
            return .failure(.missingAPIKey(providerName: providerName))
        case .missing:
            return existsInEitherKeychain()
                ? .failure(.credentialNeedsImport(providerName: providerName))
                : .failure(.missingAPIKey(providerName: providerName))
        case .accessDenied, .unavailable:
            return .failure(.credentialAccessDenied(providerName: providerName))
        }
    }

    public func streamTurn(
        model: String,
        messages: [CloudChatMessage],
        params: CloudChatGenerationParams,
        tools: [ToolDefinition]? = nil,
        receipt: CloudTurnReceipt? = nil
    ) -> AsyncStream<CloudTurnEvent> {
        service.streamTurn(
            model: model,
            messages: messages,
            params: params,
            tools: tools,
            receipt: receipt
        )
    }

    /// One deliberately-refused request, to learn a model's effort ladder.
    /// Transport details (and why a 4xx is normally unbilled) live on the
    /// service's implementation; the flavor stub answers `.noLadder`.
    public func probeReasoningLadder(model: String) async -> CloudReasoningProbeOutcome {
        await service.probeReasoningLadder(model: model)
    }

    /// One plain completion, collected with the usage it was billed at.
    ///
    /// This overload resolves the summarizer's `reasoning_effort` from the
    /// model's ladder via `CloudReasoningPolicy.summarizerReasoningEffort`
    /// (`low` when offered, a ladder-supported rung otherwise, and omitted
    /// for `.noControl` -- including durable refusals -- or `.unknown`).
    /// Use the sibling overload taking `reasoningEffort:` to pass a specific
    /// value or `nil` explicitly.
    ///
    /// Temperature is 1 (SubQ Savant rejects any temperature other than 1
    /// with 400 `unsupported_value`, and OpenAI-compatible providers accept
    /// 1). `reasoningEffortFromOverride` stays false so `CloudReasoningMemory`
    /// and `streamTurn`'s refusal recovery govern the field.
    ///
    /// The result carries the provider's usage block as well as the text: a
    /// summarizer pass is a billed request like any other, and dropping its
    /// usage made the session's spend understate the invoice.
    ///
    /// It also refuses to report a fragment as a completion. A `for await` over
    /// an `AsyncStream` ends the moment its task is cancelled, with no terminal
    /// event, so a Stop mid-summary used to return the characters collected so
    /// far as if the provider had finished them. Cancellation now throws, and a
    /// stream that ends without a terminal event throws instead of returning:
    /// a compaction that deletes the messages behind a half-written summary
    /// cannot be undone.
    ///
    /// "Terminal" is the protocol's own marker, not a clean EOF. A provider that
    /// closes the connection without `[DONE]` and without a `finish_reason` has
    /// written a prefix of an answer, and committing that would delete every
    /// message it never covered — which is exactly why the flag is checked here
    /// as well as in `CloudCompactionGate.refusal(for:)`.
    public func completeText(
        model: String,
        systemPrompt: String,
        userPrompt: String,
        budget: CloudSummarizerBudget,
        sessionKey: String?,
        receipt: CloudTurnReceipt? = nil
    ) async throws -> CloudTextCompletion {
        try await completeText(
            model: model,
            systemPrompt: systemPrompt,
            userPrompt: userPrompt,
            budget: budget,
            sessionKey: sessionKey,
            reasoningEffort: CloudReasoningPolicy.summarizerReasoningEffort(
                modelId: model,
                provider: provider
            ),
            receipt: receipt
        )
    }

    /// Explicit-effort form of `completeText`: `reasoningEffort: nil` omits
    /// `reasoning_effort` on the wire rather than resolving a default.
    public func completeText(
        model: String,
        systemPrompt: String,
        userPrompt: String,
        budget: CloudSummarizerBudget,
        sessionKey: String?,
        reasoningEffort: String?,
        receipt: CloudTurnReceipt? = nil
    ) async throws -> CloudTextCompletion {
        var messages: [CloudChatMessage] = []
        if !systemPrompt.isEmpty {
            messages.append(CloudChatMessage(role: "system", content: systemPrompt))
        }
        messages.append(CloudChatMessage(role: "user", content: userPrompt))
        let params = CloudChatGenerationParams(
            temperature: 1,
            maxTokens: budget.maxTokens,
            sessionKey: sessionKey,
            reasoningEffort: reasoningEffort,
            reasoningEffortFromOverride: false
        )
        var text = ""
        var usage: CloudUsage?
        var result: CloudTurnResult?
        var failure: CloudTurnFailure?
        for await event in streamTurn(
            model: model,
            messages: messages,
            params: params,
            tools: nil,
            receipt: receipt
        ) {
            if Task.isCancelled, !event.isTerminal { break }
            switch event {
            case .started, .thinkingDelta:
                break
            case .contentDelta(let delta):
                text += delta
            case .finished(let finished):
                // The parser's accumulated text and the result's text are the
                // same string; prefer the result because it is what the
                // transport certified as complete.
                if !finished.text.isEmpty { text = finished.text }
                usage = finished.usage
                result = finished
            case .failed(let reported):
                failure = reported
            }
        }
        // A cancelled consumer leaves the loop with CancellationError even if a
        // terminal event raced Stop: the caller reads `receipt` for billing
        // and usage, while the outcome still reports that the user stopped.
        try Task.checkCancellation()
        if let failure { throw failure }
        guard let result else {
            throw CloudTurnFailure.invalidResponse(
                "The provider's stream ended before the completion was finished."
            )
        }
        guard result.terminated else {
            throw CloudTurnFailure.invalidResponse(
                "The provider's stream closed before the completion was finished, so its text is only a fragment."
            )
        }
        return CloudTextCompletion(
            text: text.trimmingCharacters(in: .whitespacesAndNewlines),
            usage: usage,
            finishReason: result.finishReason
        )
    }

    public func testConnection() async -> CloudConnectionTestResult {
        do {
            let ids = try await service.fetchModelIds()
            return .success(modelCount: ids.count, sampleModelIds: Array(ids.prefix(5)))
        } catch let failure as CloudTurnFailure {
            return .failure(failure)
        } catch {
            // The model listing is not an inference request: no prompt ran.
            return .failure(CloudTurnFailure.transportFailure(error, requestWasSent: false))
        }
    }

    /// The provider's live model catalog, used by the Settings "Sync Models"
    /// action to register the provider's chat models and record the capacity
    /// facts the catalog publishes (callers filter the non-chat entries).
    public func fetchModelCatalog() async -> Result<[CloudModelCatalogEntry], CloudTurnFailure> {
        do {
            return .success(try await service.fetchModelCatalog())
        } catch let failure as CloudTurnFailure {
            return .failure(failure)
        } catch {
            // Same rule as the connection test: a catalog read is not billed.
            return .failure(CloudTurnFailure.transportFailure(error, requestWasSent: false))
        }
    }

    /// The id-only view of the same catalog.
    public func fetchModelIds() async -> Result<[String], CloudTurnFailure> {
        switch await fetchModelCatalog() {
        case .success(let catalog):
            return .success(catalog.map(\.id))
        case .failure(let failure):
            return .failure(failure)
        }
    }
}
