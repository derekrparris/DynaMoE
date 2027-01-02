//
//  PR158Round11ReviewTests.swift
//  DynaMoETests
//
//  Regression tests for the eleventh review round on PR #158 (at 59eb637):
//  1. Quoted field names (`'reasoning_effort' does not support 'high'`) and
//     `reasoning level` value phrasings never latch `reasoning_effort`
//     (process or durable) and never make `probeReasoningLadder` refuse.
//  2. `indicatesContextOverflow` context markers are clause-scoped so trailing
//     `Context window is 32768.` / `(context window is 32768)` notes after a
//     sampling or `reasoning_effort` value refusal never suppress retries or
//     trigger chat compaction, while genuine overflows still classify.
//  3. `max_tokens` cap recovery handles `param`/`loc`-scoped envelopes
//     (including multi-error `detail[]` in either order and `ctx.le`), missing
//     cap phrasings (`exceeds the maximum allowed value of N`, `completion
//     token limit exceeded: X > N`, `max completion tokens must be at most N`,
//     `limit of N`, `(max N)`), and never treats symbolic floors (`>=`, `>`)
//     as caps.
//  4. Strict `< N` / `less than N` caps yield `N - 1` (never `N`), and named
//     caps are persisted only after a request at `<= publishedLimit` succeeds.
//

import XCTest
@testable import DynaMoE

private final class Round11StatefulURLProtocol: URLProtocol {
    nonisolated(unsafe) static var handler: (([String: Any]) -> (Int, Data))?
    nonisolated(unsafe) static var receivedBodies: [[String: Any]] = []

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        var bodyData = Data()
        if let httpBody = request.httpBody {
            bodyData = httpBody
        } else if let stream = request.httpBodyStream {
            stream.open()
            var buffer = [UInt8](repeating: 0, count: 4096)
            while stream.hasBytesAvailable {
                let read = stream.read(&buffer, maxLength: buffer.count)
                if read <= 0 { break }
                bodyData.append(buffer, count: read)
            }
            stream.close()
        }
        let json = (try? JSONSerialization.jsonObject(with: bodyData) as? [String: Any]) ?? [:]
        Self.receivedBodies.append(json)
        let reply = Self.handler?(json) ?? (200, Self.sseOK)
        let response = HTTPURLResponse(
            url: request.url ?? URL(string: "https://example.invalid")!,
            statusCode: reply.0,
            httpVersion: "HTTP/1.1",
            headerFields: ["Content-Type": "text/event-stream"]
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: reply.1)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}

    static let sseOK = Data(
        "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".utf8
    )
}

private final class Round11MaxTokensBox: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [Int?] = []
    func append(_ value: Int?) {
        lock.lock()
        storage.append(value)
        lock.unlock()
    }
    var values: [Int?] {
        lock.lock()
        defer { lock.unlock() }
        return storage
    }
}

private final class Round11ScriptedService: CloudChatServicing, @unchecked Sendable {
    private let script: @Sendable (Int, Int?, CloudTurnReceipt?, AsyncStream<CloudTurnEvent>.Continuation) -> Void
    private let lock = NSLock()
    private var calls = 0

    init(script: @escaping @Sendable (Int, Int?, CloudTurnReceipt?, AsyncStream<CloudTurnEvent>.Continuation) -> Void) {
        self.script = script
    }

    func streamTurn(
        model: String,
        messages: [CloudChatMessage],
        params: CloudChatGenerationParams,
        tools: [ToolDefinition]?,
        receipt: CloudTurnReceipt?
    ) -> AsyncStream<CloudTurnEvent> {
        lock.lock()
        calls += 1
        let attempt = calls
        lock.unlock()
        let maxTokens = params.maxTokens
        return AsyncStream { continuation in
            self.script(attempt, maxTokens, receipt, continuation)
        }
    }

    func fetchModelIds() async throws -> [String] { [] }
}

final class PR158Round11ReviewTests: XCTestCase {
    override func setUp() {
        super.setUp()
        Round11StatefulURLProtocol.handler = nil
        Round11StatefulURLProtocol.receivedBodies = []
    }

    override func tearDown() {
        Round11StatefulURLProtocol.handler = nil
        Round11StatefulURLProtocol.receivedBodies = []
        super.tearDown()
    }

    private func makeService(
        host: String,
        memory: CloudReasoningMemory,
        providerId: String?
    ) -> OpenAICloudChatService {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [Round11StatefulURLProtocol.self]
        let base = "https://\(host)/openai/v1"
        return OpenAICloudChatService(
            chatURL: URL(string: "\(base)/chat/completions")!,
            modelsURL: URL(string: "\(base)/models")!,
            apiKey: "sk-test",
            requestTimeout: 5,
            session: URLSession(configuration: configuration),
            cacheHints: .none,
            cacheHintMemory: CloudCacheHintMemory(),
            reasoningMemory: memory,
            providerId: providerId
        )
    }

    private func makeClient(
        host: String,
        providerId: String,
        memory: CloudReasoningMemory = CloudReasoningMemory()
    ) -> CloudChatClient {
        let service = makeService(host: host, memory: memory, providerId: providerId)
        return CloudChatClient(
            provider: CloudProvider(
                id: providerId,
                displayName: "Round 11 Test",
                openAIBaseURL: URL(string: "https://\(host)/openai/v1")!
            ),
            flavor: .openAI,
            service: service
        )
    }

    private func runTurn(
        _ service: OpenAICloudChatService,
        model: String = "m",
        maxTokens: Int? = nil,
        temperature: Double? = nil,
        topP: Double? = nil,
        reasoningEffort: String? = nil
    ) async -> (events: [CloudTurnEvent], receipt: CloudTurnReceipt) {
        let receipt = CloudTurnReceipt()
        var events: [CloudTurnEvent] = []
        for await event in service.streamTurn(
            model: model,
            messages: [CloudChatMessage(role: "user", content: "hi")],
            params: CloudChatGenerationParams(
                temperature: temperature,
                topP: topP,
                maxTokens: maxTokens,
                reasoningEffort: reasoningEffort
            ),
            tools: nil,
            receipt: receipt
        ) {
            events.append(event)
        }
        return (events, receipt)
    }

    /// Mirrors `ContentView`'s chat-step recovery loop: up to 3 bounded
    /// lower-budget retries, persisting a named cap only once a request at
    /// `<= publishedLimit` succeeds, then overflow compaction once.
    private func runChatStepLoop(
        service: OpenAICloudChatService,
        window: Int,
        requestedMaxTokens: Int,
        temperature: Double? = nil,
        topP: Double? = nil,
        reasoningEffort: String? = nil,
        providerId: String,
        model: String = "m"
    ) async -> (finished: Bool, sentMaxTokens: [Int?], compactions: Int, storedLimit: Int?) {
        var activeBudget = CloudContextPolicy.replyBudgetResolution(
            requested: requestedMaxTokens,
            window: window,
            outputLimit: CloudContextPolicy.observedLimit(forModelId: model, providerId: providerId)?.maxOutput
        )
        var outputBudgetRetries = 0
        let maxOutputBudgetRetries = 3
        var pendingLimitToPersist: Int? = nil
        var compactionAttempts = CloudCompactionAttempts()
        var compactions = 0
        var sentMaxTokens: [Int?] = []

        for _ in 0..<16 {
            let sentBudget = activeBudget.effective > 0 ? activeBudget.effective : nil
            let (events, receipt) = await runTurn(
                service,
                model: model,
                maxTokens: sentBudget,
                temperature: temperature,
                topP: topP,
                reasoningEffort: reasoningEffort
            )
            sentMaxTokens.append(sentBudget)
            if case .finished? = events.last {
                if let pending = pendingLimitToPersist {
                    CloudContextPolicy.recordObservedOutputLimit(
                        min(pending, activeBudget.effective),
                        forModelId: model,
                        providerId: providerId
                    )
                }
                let stored = CloudContextPolicy.observedLimit(
                    forModelId: model,
                    providerId: providerId
                )?.maxOutput
                return (true, sentMaxTokens, compactions, stored)
            }
            guard let failure = events.compactMap({ event -> CloudTurnFailure? in
                if case .failed(let f) = event { return f }
                return nil
            }).last, case .httpStatus(let code, let summary) = failure,
                code == 400 || code == 422 else {
                return (false, sentMaxTokens, compactions, nil)
            }
            let body = receipt.errorBody ?? summary

            if outputBudgetRetries < maxOutputBudgetRetries,
               let recovery = CloudContextPolicy.replyBudgetRecovery(
                   afterRejectionOf: activeBudget,
                   body: body
               ) {
                outputBudgetRetries += 1
                activeBudget = recovery.budget
                if let published = recovery.publishedLimit {
                    pendingLimitToPersist = min(pendingLimitToPersist ?? published, published)
                }
                continue
            }

            if compactionAttempts.shouldAttemptOverflowRecovery,
               CloudTurnFailure.indicatesContextOverflow(body) {
                compactionAttempts.beginOverflowRecovery()
                compactions += 1
                continue
            }
            return (false, sentMaxTokens, compactions, nil)
        }
        return (false, sentMaxTokens, compactions, nil)
    }

    private func errorData(
        message: String,
        code: Any = "invalid_request_error",
        param: String? = "reasoning_effort"
    ) -> Data {
        var err: [String: Any] = ["message": message, "code": code]
        if let param { err["param"] = param }
        let envelope: [String: Any] = ["error": err]
        return (try? JSONSerialization.data(withJSONObject: envelope)) ?? Data(message.utf8)
    }

    // MARK: - Finding 1: quoted field names and `reasoning level` value refusals

    func testRound11QuotedFieldAndReasoningLevelValueRefusalsNeverLatchOrRefuseProbe() async {
        let messages = [
            "'reasoning_effort' does not support 'high'",
            "'reasoning_effort' does not support 'high'. Supported values are: low, medium.",
            "\"reasoning_effort\" does not support 'high'",
            "`reasoning_effort` does not support 'none'",
            "'reasoning_effort' does not accept 'high'",
            "\"reasoning_effort\" does not accept 'high'",
            "`reasoning_effort` does not accept 'high'",
            "'reasoning effort' does not support 'high'",
            "Invalid reasoning level: 'high'",
            "Unsupported reasoning level 'high'",
            "reasoning_effort: invalid reasoning level 'high'",
            "reasoning_effort: unsupported reasoning level 'high'",
            "'reasoning_effort': invalid reasoning level 'high'",
            "reasoning_effort level 'high' is not supported"
        ]
        let codes: [Any] = ["invalid_request_error", "unsupported_value"]

        for code in codes {
            for message in messages {
                let body = String(decoding: errorData(message: message, code: code), as: UTF8.self)
                XCTAssertTrue(CloudReasoningProbe.namesReasoningEffortField(body), body)
                XCTAssertTrue(CloudReasoningProbe.refusalIsAboutTheValue(body), "value-level: \(body)")
                XCTAssertFalse(
                    OpenAICloudChatService.recordsReasoningRefusal(body: body),
                    "never latch: \(body)"
                )
                XCTAssertTrue(
                    OpenAICloudChatService.shouldRetryWithoutReasoningEffort(status: 400, body: body),
                    body
                )
                // Rejected value must never be folded back into accepted lists.
                let accepted = CloudReasoningProbe.acceptedEfforts(fromRefusalBody: body) ?? []
                XCTAssertFalse(accepted.contains("high") && message.contains("'high'"), "rejected 'high' leaked into \(accepted) for \(body)")

                // Stateful server accepting `low` and `medium`, refusing `high` (and `none`).
                Round11StatefulURLProtocol.receivedBodies = []
                Round11StatefulURLProtocol.handler = { req in
                    if let effort = req["reasoning_effort"] as? String {
                        if effort == "low" || effort == "medium" {
                            return (200, Round11StatefulURLProtocol.sseOK)
                        }
                        return (400, self.errorData(message: message, code: code))
                    }
                    return (200, Round11StatefulURLProtocol.sseOK)
                }
                let host = "r11-val-\(UUID().uuidString).test"
                let providerId = "r11-val-\(UUID().uuidString)"
                let memory = CloudReasoningMemory()
                let service = makeService(host: host, memory: memory, providerId: providerId)

                let (events1, _) = await runTurn(service, reasoningEffort: "high")
                guard case .finished? = events1.last else {
                    XCTFail("expected turn 1 recovery for \(body), got \(String(describing: events1.last))")
                    continue
                }
                XCTAssertTrue(
                    memory.acceptsReasoningEffort(endpoint: "https://\(host)/openai/v1/chat/completions", model: "m"),
                    "process latch must stay open: \(body)"
                )
                XCTAssertFalse(
                    CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"),
                    "durable refusal must never be written: \(body)"
                )

                Round11StatefulURLProtocol.receivedBodies = []
                let (events2, _) = await runTurn(service, reasoningEffort: "low")
                guard case .finished? = events2.last else {
                    XCTFail("expected turn 2 to succeed for \(body)")
                    continue
                }
                XCTAssertEqual(Round11StatefulURLProtocol.receivedBodies.count, 1, body)
                XCTAssertEqual(
                    Round11StatefulURLProtocol.receivedBodies[0]["reasoning_effort"] as? String,
                    "low",
                    "turn 2 with low must still send reasoning_effort: \(body)"
                )

                // Probe on a fresh model: must NOT return `.refused`, and
                // `applyProbeOutcome` must leave both latches open.
                let probeHost = "r11-probe-\(UUID().uuidString).test"
                let probeProviderId = "r11-probe-\(UUID().uuidString)"
                let probeMemory = CloudReasoningMemory()
                let probeService = makeService(host: probeHost, memory: probeMemory, providerId: probeProviderId)
                Round11StatefulURLProtocol.handler = { req in
                    if let effort = req["reasoning_effort"] as? String {
                        if effort == "low" || effort == "medium" {
                            return (200, Round11StatefulURLProtocol.sseOK)
                        }
                        return (400, self.errorData(message: message, code: code))
                    }
                    return (200, Round11StatefulURLProtocol.sseOK)
                }
                let outcome = await probeService.probeReasoningLadder(model: "m")
                XCTAssertNotEqual(outcome, .refused, "probe must not refuse value body: \(body)")
                CloudReasoningPolicy.applyProbeOutcome(
                    outcome,
                    model: "m",
                    providerId: probeProviderId,
                    endpoint: "https://\(probeHost)/openai/v1/chat/completions",
                    memory: probeMemory
                )
                XCTAssertFalse(
                    CloudReasoningPolicy.refusedModels(forProviderId: probeProviderId).contains("m"),
                    "applyProbeOutcome must not persist refusal: \(body)"
                )
                XCTAssertTrue(
                    probeMemory.acceptsReasoningEffort(endpoint: "https://\(probeHost)/openai/v1/chat/completions", model: "m"),
                    "applyProbeOutcome must not close process latch: \(body)"
                )

                CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
                CloudReasoningPolicy.clearProviderState(forProviderId: probeProviderId)
                memory.reset()
                probeMemory.reset()
            }
        }
    }

    func testRound11QuotedFieldScopeRefusalsStayFieldLevelAndLatch() async {
        let fieldBodies = [
            "'reasoning_effort' does not support streaming",
            "'reasoning_effort' does not support tools",
            "'reasoning_effort' does not support response_format",
            "'reasoning_effort' does not support this model",
            "\"reasoning_effort\" does not support streaming",
            "`reasoning_effort` does not accept tools"
        ]
        for message in fieldBodies {
            let body = String(decoding: errorData(message: message), as: UTF8.self)
            XCTAssertFalse(CloudReasoningProbe.refusalIsAboutTheValue(body), "field-level: \(body)")
            XCTAssertTrue(OpenAICloudChatService.recordsReasoningRefusal(body: body), body)

            Round11StatefulURLProtocol.receivedBodies = []
            Round11StatefulURLProtocol.handler = { req in
                if req["reasoning_effort"] != nil {
                    return (400, self.errorData(message: message))
                }
                return (200, Round11StatefulURLProtocol.sseOK)
            }
            let host = "r11-field-\(UUID().uuidString).test"
            let providerId = "r11-field-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, memory: memory, providerId: providerId)
            let (events, _) = await runTurn(service, reasoningEffort: "high")
            guard case .finished? = events.last else {
                XCTFail("expected field-less retry to succeed for \(body)")
                continue
            }
            XCTAssertFalse(memory.acceptsReasoningEffort(endpoint: "https://\(host)/openai/v1/chat/completions", model: "m"), body)
            XCTAssertTrue(CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"), body)

            let outcome = await service.probeReasoningLadder(model: "m")
            XCTAssertEqual(outcome, .refused, body)
            CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
            memory.reset()
        }
    }

    // MARK: - Finding 2: clause-scoped context-overflow markers

    func testRound11TrailingContextWindowNotesNeverClassifyAsOverflow() async {
        let temperatureBodies = [
            "Invalid value for temperature: 0.6. Only 1 is allowed. Context window is 32768.",
            "Invalid value for temperature: 0.6. Only 1 is allowed (context window is 32768).",
            "Invalid value for temperature: 0.6. Only 1 is allowed. Maximum context length is 32768."
        ]
        for body in temperatureBodies {
            XCTAssertFalse(CloudTurnFailure.indicatesContextOverflow(body), body)
            XCTAssertFalse(
                OpenAICloudChatService.shouldRetryWithAdjustedTemperature(
                    status: 400,
                    body: body,
                    sentTemperature: 0.6
                ) == false,
                "temperature retry must not be suppressed: \(body)"
            )

            let envelope = String(decoding: errorData(message: body, code: "unsupported_value", param: "temperature"), as: UTF8.self)
            XCTAssertFalse(CloudTurnFailure.indicatesContextOverflow(envelope), envelope)
            XCTAssertTrue(
                OpenAICloudChatService.shouldRetryWithAdjustedTemperature(
                    status: 400,
                    body: envelope,
                    sentTemperature: 0.6
                ),
                body
            )

            Round11StatefulURLProtocol.receivedBodies = []
            Round11StatefulURLProtocol.handler = { req in
                let temp = req["temperature"] as? Double
                if temp == 1 { return (200, Round11StatefulURLProtocol.sseOK) }
                return (400, Data(envelope.utf8))
            }
            let host = "r11-temp-\(UUID().uuidString).test"
            let providerId = "r11-temp-\(UUID().uuidString)"
            let service = makeService(host: host, memory: CloudReasoningMemory(), providerId: providerId)
            let result = await runChatStepLoop(
                service: service,
                window: 128_000,
                requestedMaxTokens: 8_192,
                temperature: 0.6,
                providerId: providerId
            )
            XCTAssertTrue(result.finished, "chat turn must recover for \(body)")
            XCTAssertEqual(result.compactions, 0, "must trigger 0 compactions for \(body)")
            XCTAssertEqual(Round11StatefulURLProtocol.receivedBodies.count, 2, body)
            XCTAssertEqual(Round11StatefulURLProtocol.receivedBodies[0]["temperature"] as? Double, 0.6)
            XCTAssertEqual(Round11StatefulURLProtocol.receivedBodies[1]["temperature"] as? Double, 1)
        }

        let reasoningBodies = [
            "Invalid value for reasoning_effort: 'high'. Supported values are: low, medium. Context window is 32768.",
            "Invalid value for reasoning_effort: 'high'. Supported values are: low, medium. Maximum context length is 32768.",
            "Invalid value for reasoning_effort: 'high'. Supported values are: low, medium (context window is 32768)."
        ]
        for body in reasoningBodies {
            XCTAssertFalse(CloudTurnFailure.indicatesContextOverflow(body), body)
            XCTAssertTrue(
                OpenAICloudChatService.shouldRetryWithoutReasoningEffort(status: 400, body: body),
                body
            )

            Round11StatefulURLProtocol.receivedBodies = []
            Round11StatefulURLProtocol.handler = { req in
                if let effort = req["reasoning_effort"] as? String {
                    if effort == "low" || effort == "medium" {
                        return (200, Round11StatefulURLProtocol.sseOK)
                    }
                    return (400, self.errorData(message: body))
                }
                return (200, Round11StatefulURLProtocol.sseOK)
            }
            let host = "r11-re-\(UUID().uuidString).test"
            let providerId = "r11-re-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, memory: memory, providerId: providerId)
            let result = await runChatStepLoop(
                service: service,
                window: 128_000,
                requestedMaxTokens: 8_192,
                reasoningEffort: "high",
                providerId: providerId
            )
            XCTAssertTrue(result.finished, "reasoning turn must recover for \(body)")
            XCTAssertEqual(result.compactions, 0, body)
            XCTAssertTrue(memory.acceptsReasoningEffort(endpoint: "https://\(host)/openai/v1/chat/completions", model: "m"), body)
            XCTAssertFalse(CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"), body)
            memory.reset()
        }

        let topPBodies = [
            "Invalid value for top_p: 0.9. Only 0.95 is allowed. Context window: 32768.",
            "Invalid value for top_p: 0.9. Only 0.95 is allowed (context window is 32768)."
        ]
        for body in topPBodies {
            XCTAssertFalse(CloudTurnFailure.indicatesContextOverflow(body), body)
            XCTAssertTrue(
                OpenAICloudChatService.shouldRetryWithAdjustedSampling(
                    status: 400,
                    body: body,
                    field: "top_p",
                    sentValue: 0.9
                ),
                body
            )
            Round11StatefulURLProtocol.receivedBodies = []
            Round11StatefulURLProtocol.handler = { req in
                let topP = req["top_p"] as? Double
                if topP == 0.95 { return (200, Round11StatefulURLProtocol.sseOK) }
                return (400, self.errorData(message: body, code: "unsupported_value", param: "top_p"))
            }
            let host = "r11-topp-\(UUID().uuidString).test"
            let providerId = "r11-topp-\(UUID().uuidString)"
            let service = makeService(host: host, memory: CloudReasoningMemory(), providerId: providerId)
            let result = await runChatStepLoop(
                service: service,
                window: 128_000,
                requestedMaxTokens: 8_192,
                topP: 0.9,
                providerId: providerId
            )
            XCTAssertTrue(result.finished, body)
            XCTAssertEqual(result.compactions, 0, body)
            XCTAssertEqual(Round11StatefulURLProtocol.receivedBodies.count, 2, body)
            XCTAssertEqual(Round11StatefulURLProtocol.receivedBodies[1]["top_p"] as? Double, 0.95)
        }

        let genuineOverflows = [
            "context_length_exceeded",
            #"{"error":{"code":"context_length_exceeded"}}"#,
            "This model's maximum context length is 128000 tokens",
            "This model's maximum context length is 128000 tokens. Please reduce the length of the messages.",
            "context window exceeded",
            "context length exceeded",
            "input length and max_tokens exceed context limit: 5000 + 16384 > 8192",
            "prompt is too long: 210000 tokens > 128000 maximum",
            "This model's maximum context length is 131072 tokens, however you requested 140000 tokens."
        ]
        for body in genuineOverflows {
            XCTAssertTrue(CloudTurnFailure.indicatesContextOverflow(body), "genuine overflow: \(body)")
        }
    }

    // MARK: - Finding 3: param/loc envelopes, cap phrasings, symbolic floors

    private func budgetEnvelopeBodies() -> [(body: String, cap: Int)] {
        var result: [(String, Int)] = [
            (#"{"error":{"message":"Input should be less than or equal to 8192","param":"max_tokens","code":"invalid_request_error"}}"#, 8_192),
            (#"{"error":{"message":"must be at most 8192","param":"max_tokens","code":"invalid_request_error"}}"#, 8_192),
            (#"{"error":{"message":"Value must be <= 8192","param":"max_tokens"}}"#, 8_192),
            (#"{"error":{"message":"Input should be less than or equal to 8192","param":"max_completion_tokens","code":"invalid_request_error"}}"#, 8_192),
            (#"{"detail":[{"type":"less_than_equal","loc":["body","max_tokens"],"msg":"Input should be less than or equal to 8192","input":16384,"ctx":{"le":8192}}]}"#, 8_192),
            (#"{"detail":[{"type":"less_than_equal","loc":["body","max_completion_tokens"],"msg":"Input should be less than or equal to 8192","input":16384}]}"#, 8_192)
        ]
        let itemMax = #"{"type":"less_than_equal","loc":["body","max_tokens"],"msg":"Input should be less than or equal to 8192","input":16384,"ctx":{"le":8192}}"#
        let itemTemp = #"{"type":"float_parsing","loc":["body","temperature"],"msg":"Input should be a valid number","input":"abc"}"#
        result.append(("{\"detail\":[\(itemMax),\(itemTemp)]}", 8_192))
        result.append(("{\"detail\":[\(itemTemp),\(itemMax)]}", 8_192))
        return result
    }

    func testRound11ParamAndLocScopedBudgetEnvelopesRecoverEverywhere() async throws {
        for (body, cap) in budgetEnvelopeBodies() {
            XCTAssertTrue(CloudTurnFailure.indicatesOutputBudgetRejection(body), "outRej: \(body)")
            XCTAssertFalse(CloudTurnFailure.indicatesContextOverflow(body), "not overflow: \(body)")
            XCTAssertEqual(CloudContextPolicy.publishedOutputLimit(in: body), cap, "pub: \(body)")

            // Chat recovery loop over real streamTurn.
            do {
                let providerId = "r11-env-chat-\(UUID().uuidString)"
                let host = "r11-env-chat-\(UUID().uuidString).test"
                Round11StatefulURLProtocol.receivedBodies = []
                Round11StatefulURLProtocol.handler = { req in
                    let maxTokens = req["max_tokens"] as? Int ?? 0
                    if maxTokens <= cap { return (200, Round11StatefulURLProtocol.sseOK) }
                    return (400, Data(body.utf8))
                }
                let service = makeService(host: host, memory: CloudReasoningMemory(), providerId: providerId)
                let result = await runChatStepLoop(
                    service: service,
                    window: 128_000,
                    requestedMaxTokens: 32_768,
                    providerId: providerId
                )
                XCTAssertTrue(result.finished, "chat must recover for \(body)")
                XCTAssertEqual(result.sentMaxTokens.compactMap { $0 }, [25_600, cap], body)
                XCTAssertEqual(result.storedLimit, cap, body)
                XCTAssertEqual(result.compactions, 0, body)
                CloudContextPolicy.removeObservedLimit(model: "m", providerId: providerId)
            }

            // Summarizer via CloudSummarizerAttemptRunner + real completeText.
            do {
                let providerId = "r11-env-sum-\(UUID().uuidString)"
                let host = "r11-env-sum-\(UUID().uuidString).test"
                let client = makeClient(host: host, providerId: providerId)
                Round11StatefulURLProtocol.receivedBodies = []
                Round11StatefulURLProtocol.handler = { req in
                    let maxTokens = req["max_tokens"] as? Int ?? 0
                    if maxTokens <= cap { return (200, Round11StatefulURLProtocol.sseOK) }
                    return (400, Data(body.utf8))
                }
                var state = CloudSummarizerRunState(knownOutputLimit: nil)
                var sent: [Int] = []
                var persisted: [Int] = []
                let completion = try await CloudSummarizerAttemptRunner.run(
                    initialBudget: CloudSummarizerBudget(window: 128_000).withMaxTokens(16_384),
                    window: 128_000,
                    estimatedPromptTokens: 1_000,
                    pricing: nil,
                    state: &state,
                    isConversationLive: { true },
                    persistOutputLimit: { persisted.append($0) },
                    complete: { budget, receipt in
                        sent.append(budget.maxTokens)
                        return try await client.completeText(
                            model: "m",
                            systemPrompt: "summarize",
                            userPrompt: "chunk",
                            budget: budget,
                            sessionKey: nil,
                            reasoningEffort: nil,
                            receipt: receipt
                        )
                    }
                )
                XCTAssertEqual(completion.text, "ok", body)
                XCTAssertEqual(sent, [16_384, cap], body)
                XCTAssertEqual(persisted, [cap], body)
            }

            // Subagent CloudAgentBackend.runTurn over real transport.
            try await assertSubagentRecovers(body: body, cap: cap)
        }

        // Sibling-only detail[] (temperature only) must NEVER be treated as a max_tokens refusal.
        let siblingOnly = #"{"detail":[{"type":"float_parsing","loc":["body","temperature"],"msg":"Input should be a valid number","input":"abc"}]}"#
        XCTAssertFalse(CloudTurnFailure.indicatesOutputBudgetRejection(siblingOnly), siblingOnly)
        XCTAssertNil(CloudContextPolicy.publishedOutputLimit(in: siblingOnly), siblingOnly)
    }

    private func assertSubagentRecovers(
        body: String,
        cap: Int
    ) async throws {
        let defaultsName = "PR158Round11ReviewTests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: defaultsName)!
        defaults.removePersistentDomain(forName: defaultsName)
        defer { defaults.removePersistentDomain(forName: defaultsName) }

        let providerId = "r11-sub-\(UUID().uuidString)"
        CloudContextPolicy.setOverride(
            model: "m",
            window: 128_000,
            providerId: providerId,
            defaults: defaults
        )
        let host = "r11-sub-\(UUID().uuidString).test"
        let client = makeClient(host: host, providerId: providerId)
        Round11StatefulURLProtocol.receivedBodies = []
        Round11StatefulURLProtocol.handler = { req in
            let maxTokens = req["max_tokens"] as? Int ?? 0
            if maxTokens <= cap { return (200, Round11StatefulURLProtocol.sseOK) }
            return (400, Data(body.utf8))
        }
        let provider = CloudProvider(
            id: providerId,
            displayName: "Round 11 Subagent",
            openAIBaseURL: URL(string: "https://\(host)/openai/v1")!
        )
        let backend = CloudAgentBackend(
            provider: provider,
            providerModelId: "m",
            client: client,
            displayName: "Round 11 Model",
            defaults: defaults
        )
        let request = AgentBackendRequest(
            systemPrompt: "sys",
            messages: [.user("hi")],
            tools: [],
            sampling: .default,
            maxTokens: 32_768,
            stopSequences: [],
            thinking: false,
            sessionId: UUID()
        )
        let turn = try await backend.runTurn(request)
        XCTAssertEqual(turn.text, "ok", body)
        let sent = Round11StatefulURLProtocol.receivedBodies.compactMap { $0["max_tokens"] as? Int }
        XCTAssertEqual(sent.first, 25_600, body)
        XCTAssertEqual(sent.last, cap, body)
        XCTAssertEqual(sent.count, 2, body)
        let stored = CloudContextPolicy.observedLimit(
            forModelId: "m",
            providerId: providerId,
            defaults: defaults
        )?.maxOutput
        XCTAssertEqual(stored, cap, body)
        CloudContextPolicy.removeObservedLimit(model: "m", providerId: providerId)
    }

    func testRound11CommonCapPhrasingsRecoverWithoutOverflowCompaction() async throws {
        let cases: [(String, Int)] = [
            ("max_tokens exceeds the maximum allowed value of 8192", 8_192),
            ("max_tokens exceeds the maximum allowed limit of 8192", 8_192),
            ("completion token limit exceeded: 16384 > 8192", 8_192),
            ("max completion tokens must be at most 8192", 8_192),
            ("max_tokens limit of 8192", 8_192),
            ("max_tokens is too large (max 8192)", 8_192),
            ("max_tokens: maximum 8192", 8_192),
            ("completion token limit: 8192", 8_192),
            ("completion token limit of 8192", 8_192)
        ]
        for (body, cap) in cases {
            XCTAssertEqual(CloudContextPolicy.publishedOutputLimit(in: body), cap, "pub: \(body)")
            XCTAssertTrue(CloudTurnFailure.indicatesOutputBudgetRejection(body), "outRej: \(body)")
            XCTAssertFalse(CloudTurnFailure.indicatesContextOverflow(body), "not overflow: \(body)")

            let providerId = "r11-phr-chat-\(UUID().uuidString)"
            let host = "r11-phr-chat-\(UUID().uuidString).test"
            Round11StatefulURLProtocol.receivedBodies = []
            Round11StatefulURLProtocol.handler = { req in
                let maxTokens = req["max_tokens"] as? Int ?? 0
                if maxTokens <= cap { return (200, Round11StatefulURLProtocol.sseOK) }
                return (400, self.errorData(message: body, code: "invalid_request_error", param: "max_tokens"))
            }
            let service = makeService(host: host, memory: CloudReasoningMemory(), providerId: providerId)
            let result = await runChatStepLoop(
                service: service,
                window: 128_000,
                requestedMaxTokens: 32_768,
                providerId: providerId
            )
            XCTAssertTrue(result.finished, "chat must recover for \(body)")
            XCTAssertEqual(result.sentMaxTokens.compactMap { $0 }, [25_600, cap], body)
            XCTAssertEqual(result.storedLimit, cap, body)
            XCTAssertEqual(result.compactions, 0, body)
            CloudContextPolicy.removeObservedLimit(model: "m", providerId: providerId)

            try await assertSubagentRecovers(body: body, cap: cap)
        }
    }

    func testRound11SymbolicFloorsAreNeverOutputCapsOrHalvedDownward() async throws {
        let floorBodies = [
            "max_tokens >= 32768",
            "max_tokens > 32768",
            "max_tokens must be >= 32768",
            "max_tokens must be > 32768",
            "max_tokens must be at least 32768",
            "max_tokens must be greater than 32768",
            #"{"error":{"message":"max_tokens >= 32768","param":"max_tokens"}}"#
        ]
        let current = CloudContextPolicy.replyBudgetResolution(requested: 32_768, window: 128_000)
        for body in floorBodies {
            XCTAssertFalse(CloudTurnFailure.indicatesOutputBudgetRejection(body), "floor is not outRej: \(body)")
            XCTAssertNil(CloudContextPolicy.publishedOutputLimit(in: body), "floor has no output cap: \(body)")
            XCTAssertNil(
                CloudContextPolicy.summaryBudgetRecovery(
                    afterRejectionOf: 16_384,
                    window: 128_000,
                    outputLimit: nil,
                    body: body
                ),
                body
            )
            XCTAssertNil(
                CloudContextPolicy.replyBudgetRecovery(afterRejectionOf: current, body: body),
                body
            )

            var state = CloudSummarizerRunState(knownOutputLimit: nil)
            var sent: [Int] = []
            var persisted: [Int] = []
            do {
                _ = try await CloudSummarizerAttemptRunner.run(
                    initialBudget: CloudSummarizerBudget(window: 128_000).withMaxTokens(16_384),
                    window: 128_000,
                    estimatedPromptTokens: 1_000,
                    pricing: nil,
                    state: &state,
                    isConversationLive: { true },
                    persistOutputLimit: { persisted.append($0) },
                    complete: { budget, receipt in
                        sent.append(budget.maxTokens)
                        receipt.record(spent: false)
                        throw CloudTurnFailure.httpStatus(code: 400, summary: body)
                    }
                )
                XCTFail("expected floor refusal to throw without downward halving: \(body)")
            } catch {
                // Expected: floors never trigger budget halving.
            }
            XCTAssertEqual(sent, [16_384], "must not halve away from a floor: \(body)")
            XCTAssertEqual(persisted, [], body)
            XCTAssertNil(state.knownOutputLimit, body)
        }

        // A floor in one clause never vetoes a real cap in another clause.
        XCTAssertTrue(
            CloudTurnFailure.indicatesOutputBudgetRejection("max_tokens >= 1024; max_tokens must be at most 8192")
        )
        XCTAssertEqual(
            CloudContextPolicy.publishedOutputLimit(in: "max_tokens >= 1024; max_tokens must be at most 8192"),
            8_192
        )
    }

    // MARK: - Finding 4: strict `< N` caps and deferred persistence

    func testRound11StrictLessThanCapsYieldNMinusOneAndNeverPersistRejectedBoundary() async throws {
        let strictBodies = [
            "max_tokens must be < 8192",
            "max_tokens < 8192",
            "max_tokens must be less than 8192",
            "max_tokens must be less than 8192 tokens",
            #"{"error":{"message":"Input should be less than 8192","param":"max_tokens","code":"invalid_request_error"}}"#,
            #"{"detail":[{"type":"less_than","loc":["body","max_tokens"],"msg":"Input should be less than 8192","input":16384,"ctx":{"lt":8192}}]}"#
        ]
        for body in strictBodies {
            XCTAssertEqual(CloudContextPolicy.publishedOutputLimit(in: body), 8_191, body)
            XCTAssertTrue(CloudTurnFailure.indicatesOutputBudgetRejection(body), body)

            // Chat against a server enforcing STRICT max_tokens < 8192 (rejects 8192 itself).
            do {
                let providerId = "r11-strict-chat-\(UUID().uuidString)"
                let host = "r11-strict-chat-\(UUID().uuidString).test"
                Round11StatefulURLProtocol.receivedBodies = []
                Round11StatefulURLProtocol.handler = { req in
                    let maxTokens = req["max_tokens"] as? Int ?? 0
                    if maxTokens < 8_192 { return (200, Round11StatefulURLProtocol.sseOK) }
                    return (400, self.errorData(message: body, code: "invalid_request_error", param: "max_tokens"))
                }
                let service = makeService(host: host, memory: CloudReasoningMemory(), providerId: providerId)
                let result = await runChatStepLoop(
                    service: service,
                    window: 128_000,
                    requestedMaxTokens: 32_768,
                    providerId: providerId
                )
                XCTAssertTrue(result.finished, "chat must finish under strict < 8192 for \(body)")
                XCTAssertEqual(result.sentMaxTokens.compactMap { $0 }, [25_600, 8_191], body)
                XCTAssertEqual(result.storedLimit, 8_191, body)
                XCTAssertEqual(result.compactions, 0, body)

                // A subsequent chat turn starts at <= 8191 and succeeds on its first request.
                Round11StatefulURLProtocol.receivedBodies = []
                let next = await runChatStepLoop(
                    service: service,
                    window: 128_000,
                    requestedMaxTokens: 32_768,
                    providerId: providerId
                )
                XCTAssertTrue(next.finished, body)
                XCTAssertEqual(next.sentMaxTokens.compactMap { $0 }, [8_191], body)
                CloudContextPolicy.removeObservedLimit(model: "m", providerId: providerId)
            }

            // Summarizer against strict < 8192: recovers at 8191 and persists ONLY 8191.
            do {
                let providerId = "r11-strict-sum-\(UUID().uuidString)"
                let host = "r11-strict-sum-\(UUID().uuidString).test"
                let client = makeClient(host: host, providerId: providerId)
                Round11StatefulURLProtocol.receivedBodies = []
                Round11StatefulURLProtocol.handler = { req in
                    let maxTokens = req["max_tokens"] as? Int ?? 0
                    if maxTokens < 8_192 { return (200, Round11StatefulURLProtocol.sseOK) }
                    return (400, self.errorData(message: body, code: "invalid_request_error", param: "max_tokens"))
                }
                var state = CloudSummarizerRunState(knownOutputLimit: nil)
                var sent: [Int] = []
                var persisted: [Int] = []
                _ = try await CloudSummarizerAttemptRunner.run(
                    initialBudget: CloudSummarizerBudget(window: 128_000).withMaxTokens(16_384),
                    window: 128_000,
                    estimatedPromptTokens: 1_000,
                    pricing: nil,
                    state: &state,
                    isConversationLive: { true },
                    persistOutputLimit: { persisted.append($0) },
                    complete: { budget, receipt in
                        sent.append(budget.maxTokens)
                        return try await client.completeText(
                            model: "m",
                            systemPrompt: "summarize",
                            userPrompt: "chunk",
                            budget: budget,
                            sessionKey: nil,
                            reasoningEffort: nil,
                            receipt: receipt
                        )
                    }
                )
                XCTAssertEqual(sent, [16_384, 8_191], body)
                XCTAssertEqual(persisted, [8_191], body)
                XCTAssertTrue(persisted.allSatisfy { $0 < 8_192 }, body)
            }

            // Subagent against strict < 8192.
            try await assertSubagentRecovers(body: body, cap: 8_191)
        }

        // Inclusive bounds still yield N unchanged.
        for inclusive in [
            "max_tokens must be <= 8192",
            "max_tokens must be less than or equal to 8192",
            "max_tokens must be at most 8192"
        ] {
            XCTAssertEqual(CloudContextPolicy.publishedOutputLimit(in: inclusive), 8_192, inclusive)
        }
    }

    func testRound11NamedCapIsPersistedOnlyAfterASuccessfulRequestAtOrBelowIt() async throws {
        // Server refuses 8192 (despite naming it in the first message) and accepts 4096.
        var state = CloudSummarizerRunState(knownOutputLimit: nil)
        var sent: [Int] = []
        var persisted: [Int] = []
        _ = try await CloudSummarizerAttemptRunner.run(
            initialBudget: CloudSummarizerBudget(window: 128_000).withMaxTokens(16_384),
            window: 128_000,
            estimatedPromptTokens: 1_000,
            pricing: nil,
            state: &state,
            isConversationLive: { true },
            persistOutputLimit: { persisted.append($0) },
            complete: { budget, receipt in
                sent.append(budget.maxTokens)
                if budget.maxTokens > 4_096 {
                    receipt.record(spent: false)
                    let msg = budget.maxTokens == 16_384
                        ? "max_tokens must be at most 8192"
                        : "max_tokens is still too large for this model"
                    throw CloudTurnFailure.httpStatus(code: 400, summary: msg)
                }
                return CloudTextCompletion(
                    text: "summary",
                    usage: CloudUsage(promptTokens: 10, completionTokens: 5),
                    finishReason: "stop"
                )
            }
        )
        XCTAssertEqual(sent, [16_384, 8_192, 4_096])
        XCTAssertEqual(
            persisted,
            [4_096],
            "must persist only the budget the server actually accepted, never the refused 8192"
        )
        XCTAssertEqual(state.knownOutputLimit, 4_096)

        // Never persist a named cap when every attempt fails.
        var failState = CloudSummarizerRunState(knownOutputLimit: nil)
        var failPersisted: [Int] = []
        do {
            _ = try await CloudSummarizerAttemptRunner.run(
                initialBudget: CloudSummarizerBudget(window: 128_000).withMaxTokens(16_384),
                window: 128_000,
                estimatedPromptTokens: 1_000,
                pricing: nil,
                state: &failState,
                isConversationLive: { true },
                persistOutputLimit: { failPersisted.append($0) },
                complete: { budget, receipt in
                    receipt.record(spent: false)
                    let msg = budget.maxTokens == 16_384
                        ? "max_tokens must be at most 8192"
                        : "max_tokens is still too large for this model"
                    throw CloudTurnFailure.httpStatus(code: 400, summary: msg)
                }
            )
            XCTFail("expected persistent refusal to throw")
        } catch {
            // Expected.
        }
        XCTAssertEqual(failPersisted, [], "nothing may be persisted when no attempt succeeded")
        XCTAssertNil(failState.knownOutputLimit)
    }
}
