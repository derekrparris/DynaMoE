//
//  PR158Round10ReviewTests.swift
//  DynaMoETests
//
//  Regression tests for the tenth review round on PR #158 (at 82b5a1f):
//  1. `got`/`received` value trailers without a leading `,`/`(` never latch
//     `reasoning_effort` (process or durable) and never make the probe refuse.
//  2. Combined-token / input-token / context-window overflow and output-cap
//     guards are scoped to the clause that states the bound, so trailing token
//     accounting notes never suppress sampling/reasoning retries or trigger
//     chat compaction, and parenthetical notes after a direct `max_tokens` cap
//     never suppress output-budget recovery.
//  3. `publishedOutputLimit` and `indicatesOutputBudgetRejection` handle
//     `Output token limit exceeded: X > N`, JSON envelopes in any key order,
//     Pydantic `detail[]` envelopes, and common `max_tokens` cap phrasings.
//

import XCTest
@testable import DynaMoE

private final class Round10StatefulURLProtocol: URLProtocol {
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

private final class Round10ScriptedService: CloudChatServicing, @unchecked Sendable {
    private let script: @Sendable (Int, Int?, AsyncStream<CloudTurnEvent>.Continuation) -> Void
    private let lock = NSLock()
    private var calls = 0

    init(script: @escaping @Sendable (Int, Int?, AsyncStream<CloudTurnEvent>.Continuation) -> Void) {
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
            self.script(attempt, maxTokens, continuation)
        }
    }

    func fetchModelIds() async throws -> [String] { [] }
}

final class PR158Round10ReviewTests: XCTestCase {
    override func setUp() {
        super.setUp()
        Round10StatefulURLProtocol.handler = nil
        Round10StatefulURLProtocol.receivedBodies = []
    }

    override func tearDown() {
        Round10StatefulURLProtocol.handler = nil
        Round10StatefulURLProtocol.receivedBodies = []
        super.tearDown()
    }

    private func makeService(
        host: String,
        memory: CloudReasoningMemory,
        providerId: String?
    ) -> OpenAICloudChatService {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [Round10StatefulURLProtocol.self]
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
                displayName: "Round 10 Test",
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
        reasoningEffort: String? = nil
    ) async -> (events: [CloudTurnEvent], receipt: CloudTurnReceipt) {
        let receipt = CloudTurnReceipt()
        var events: [CloudTurnEvent] = []
        for await event in service.streamTurn(
            model: model,
            messages: [CloudChatMessage(role: "user", content: "hi")],
            params: CloudChatGenerationParams(
                temperature: temperature,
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

    /// Drives the chat-step recovery order from `ContentView` (budget recovery
    /// once, then overflow compaction once) over real `streamTurn` requests,
    /// counting how many overflow compactions were triggered.
    private func runChatStepLoop(
        service: OpenAICloudChatService,
        window: Int,
        requestedMaxTokens: Int,
        temperature: Double? = nil,
        reasoningEffort: String? = nil,
        providerId: String,
        model: String = "m"
    ) async -> (finished: Bool, sentMaxTokens: [Int?], compactions: Int, storedLimit: Int?) {
        var activeBudget = CloudContextPolicy.replyBudgetResolution(
            requested: requestedMaxTokens,
            window: window
        )
        var outputBudgetRetries = 0
        let maxOutputBudgetRetries = 3
        var pendingLimitToPersist: Int? = nil
        var compactionAttempts = CloudCompactionAttempts()
        var compactions = 0
        var sentMaxTokens: [Int?] = []
        let maxSteps = 12

        for _ in 0..<maxSteps {
            let sentBudget = activeBudget.effective > 0 ? activeBudget.effective : nil
            let (events, receipt) = await runTurn(
                service,
                model: model,
                maxTokens: sentBudget,
                temperature: temperature,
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

    private func errorData(message: String, code: Any = "invalid_request_error") -> Data {
        let envelope: [String: Any] = [
            "error": [
                "message": message,
                "param": "reasoning_effort",
                "code": code
            ]
        ]
        return (try? JSONSerialization.data(withJSONObject: envelope)) ?? Data(message.utf8)
    }

    // MARK: - Finding 1: got/received value trailers

    func testRound10GotReceivedTrailersAreValueLevelUnderGenericAndVLLMCodes() async {
        let messages = [
            "reasoning_effort: got 'high'",
            "reasoning_effort got 'high'",
            "reasoning_effort received 'high'",
            "reasoning_effort is not supported got 'high'",
            "reasoning_effort is not supported: got 'high'",
            "reasoning_effort is not supported: value 'high'",
            "got 'high' for reasoning_effort",
            "got: 'high' for reasoning_effort",
            "reasoning_effort received: high",
            "reasoning_effort - got 'high'",
            "reasoning_effort received high",
            "got high for reasoning_effort"
        ]
        let envelopes: [(String) -> Data] = [
            { self.errorData(message: $0, code: "invalid_request_error") },
            { message in
                let obj: [String: Any] = [
                    "object": "error",
                    "message": message,
                    "type": "BadRequestError",
                    "param": "reasoning_effort",
                    "code": 400
                ]
                return (try? JSONSerialization.data(withJSONObject: obj)) ?? Data()
            }
        ]

        for makeEnvelope in envelopes {
            for message in messages {
                let body = String(decoding: makeEnvelope(message), as: UTF8.self)
                XCTAssertTrue(CloudReasoningProbe.namesReasoningEffortField(body), body)
                XCTAssertTrue(CloudReasoningProbe.refusalIsAboutTheValue(body), "value-level: \(body)")
                XCTAssertFalse(OpenAICloudChatService.recordsReasoningRefusal(body: body), "never latch: \(body)")
                XCTAssertTrue(OpenAICloudChatService.shouldRetryWithoutReasoningEffort(status: 400, body: body), body)

                Round10StatefulURLProtocol.receivedBodies = []
                Round10StatefulURLProtocol.handler = { req in
                    if let effort = req["reasoning_effort"] as? String {
                        if effort == "high" {
                            return (400, makeEnvelope(message))
                        }
                        if ["low", "medium"].contains(effort) {
                            return (200, Round10StatefulURLProtocol.sseOK)
                        }
                        return (400, self.errorData(message: "unsupported effort '\(effort)'"))
                    }
                    return (200, Round10StatefulURLProtocol.sseOK)
                }
                let host = "r10-trailer-\(UUID().uuidString).test"
                let providerId = "r10-trailer-\(UUID().uuidString)"
                let memory = CloudReasoningMemory()
                let service = makeService(host: host, memory: memory, providerId: providerId)

                let (events, _) = await runTurn(service, reasoningEffort: "high")
                guard case .finished? = events.last else {
                    XCTFail("expected recovery for \(body), got \(String(describing: events.last))")
                    continue
                }
                XCTAssertEqual(Round10StatefulURLProtocol.receivedBodies.count, 2, body)
                XCTAssertTrue(
                    memory.acceptsReasoningEffort(endpoint: "https://\(host)/openai/v1/chat/completions", model: "m"),
                    "process latch must stay open: \(body)"
                )
                XCTAssertFalse(
                    CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"),
                    "durable refusal must never be written: \(body)"
                )

                Round10StatefulURLProtocol.receivedBodies = []
                let (second, _) = await runTurn(service, reasoningEffort: "low")
                guard case .finished? = second.last else {
                    XCTFail("expected turn 2 to succeed for \(body)")
                    continue
                }
                XCTAssertEqual(Round10StatefulURLProtocol.receivedBodies.count, 1, body)
                XCTAssertEqual(
                    Round10StatefulURLProtocol.receivedBodies[0]["reasoning_effort"] as? String,
                    "low",
                    "turn 2 must still send reasoning_effort: \(body)"
                )

                let probeHost = "r10-probe-\(UUID().uuidString).test"
                let probeProviderId = "r10-probe-\(UUID().uuidString)"
                let probeMemory = CloudReasoningMemory()
                let probeService = makeService(host: probeHost, memory: probeMemory, providerId: probeProviderId)
                Round10StatefulURLProtocol.handler = { _ in (400, makeEnvelope(message)) }
                let outcome = await probeService.probeReasoningLadder(model: "m")
                XCTAssertNotEqual(outcome, .refused, "probe must not refuse on value trailer: \(body)")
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
                CloudReasoningPolicy.clearProviderState(forProviderId: probeProviderId)
                probeMemory.reset()
                CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
                memory.reset()
            }
        }
    }

    func testRound10GotReceivedTrailersWithListsRetryWithListedRungAndProbeLadders() async {
        let bodies = [
            "reasoning_effort: got 'high'. Supported values are: low, medium.",
            "got 'high' for reasoning_effort; expected one of: low, medium",
            "reasoning_effort is not supported: value 'high'. Allowed values are low, medium."
        ]
        for message in bodies {
            let body = String(decoding: errorData(message: message), as: UTF8.self)
            XCTAssertTrue(CloudReasoningProbe.refusalIsAboutTheValue(body), body)
            XCTAssertFalse(OpenAICloudChatService.recordsReasoningRefusal(body: body), body)

            Round10StatefulURLProtocol.receivedBodies = []
            Round10StatefulURLProtocol.handler = { req in
                if let effort = req["reasoning_effort"] as? String {
                    if effort == "low" || effort == "medium" {
                        return (200, Round10StatefulURLProtocol.sseOK)
                    }
                    return (400, self.errorData(message: message))
                }
                return (200, Round10StatefulURLProtocol.sseOK)
            }
            let host = "r10-list-\(UUID().uuidString).test"
            let providerId = "r10-list-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, memory: memory, providerId: providerId)
            let (events, _) = await runTurn(service, reasoningEffort: "high")
            guard case .finished? = events.last else {
                XCTFail("expected listed-rung retry to finish for \(body)")
                continue
            }
            XCTAssertEqual(Round10StatefulURLProtocol.receivedBodies.count, 2, body)
            XCTAssertEqual(
                Round10StatefulURLProtocol.receivedBodies[1]["reasoning_effort"] as? String,
                "low",
                "value trailer with list must retry with a listed rung: \(body)"
            )
            XCTAssertTrue(memory.acceptsReasoningEffort(endpoint: "https://\(host)/openai/v1/chat/completions", model: "m"))
            XCTAssertFalse(CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"))

            Round10StatefulURLProtocol.handler = { _ in (400, self.errorData(message: message)) }
            let outcome = await service.probeReasoningLadder(model: "m")
            XCTAssertEqual(outcome, .ladder(["low", "medium"]), body)
            CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
            memory.reset()
        }
    }

    func testRound10GenuineFieldRefusalsStillLatchAlongsideTrailerFix() async {
        let fieldBodies = [
            "reasoning_effort is not supported",
            "reasoning_effort is not supported for this model",
            "reasoning_effort is not supported for streaming",
            "reasoning_effort is not supported with tools",
            "this model does not support reasoning_effort"
        ]
        for message in fieldBodies {
            let body = String(decoding: errorData(message: message), as: UTF8.self)
            XCTAssertFalse(CloudReasoningProbe.refusalIsAboutTheValue(body), body)
            XCTAssertTrue(OpenAICloudChatService.recordsReasoningRefusal(body: body), body)

            Round10StatefulURLProtocol.receivedBodies = []
            Round10StatefulURLProtocol.handler = { req in
                if req["reasoning_effort"] != nil {
                    return (400, self.errorData(message: message))
                }
                return (200, Round10StatefulURLProtocol.sseOK)
            }
            let host = "r10-field-\(UUID().uuidString).test"
            let providerId = "r10-field-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, memory: memory, providerId: providerId)
            let (events, _) = await runTurn(service, reasoningEffort: "high")
            guard case .finished? = events.last else {
                XCTFail("expected field-less retry to succeed for \(body)")
                continue
            }
            XCTAssertFalse(memory.acceptsReasoningEffort(endpoint: "https://\(host)/openai/v1/chat/completions", model: "m"), body)
            XCTAssertTrue(CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"), body)

            Round10StatefulURLProtocol.handler = { _ in (400, self.errorData(message: message)) }
            let outcome = await service.probeReasoningLadder(model: "m")
            XCTAssertEqual(outcome, .refused, body)
            CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
            memory.reset()
        }
    }

    // MARK: - Finding 2(a): non-overflow refusals never become context overflow

    func testRound10TokenAccountingAndSchemaNotesNeverClassifyAsOverflow() async {
        let nonOverflowBodies = [
            "Invalid value for temperature: 0.6. Only 1 is allowed. Total tokens include reasoning tokens.",
            "Invalid value for temperature: 0.6. Only 1 is allowed. Total tokens: 0.",
            "Invalid value for temperature: 0.6. Only 1 is allowed. Billing uses 1 + 1 = 2 units.",
            "Input tokens must be a positive integer",
            "Input tokens must be an integer",
            "Prompt tokens must be provided",
            "Input tokens cannot be negative"
        ]
        for body in nonOverflowBodies {
            XCTAssertFalse(CloudTurnFailure.indicatesContextOverflow(body), body)
            XCTAssertFalse(CloudTurnFailure.indicatesOutputBudgetRejection(body), body)
        }

        let reasoningBody = "Invalid value for reasoning_effort: 'high'. Supported values are: low, medium. Total tokens include reasoning tokens."
        XCTAssertFalse(CloudTurnFailure.indicatesContextOverflow(reasoningBody), reasoningBody)
        XCTAssertTrue(OpenAICloudChatService.shouldRetryWithoutReasoningEffort(status: 400, body: reasoningBody))

        for body in nonOverflowBodies where body.contains("temperature") {
            let envelope = String(decoding: {
                let obj: [String: Any] = ["error": ["message": body, "param": "temperature", "code": "unsupported_value"]]
                return (try? JSONSerialization.data(withJSONObject: obj)) ?? Data()
            }(), as: UTF8.self)
            XCTAssertTrue(OpenAICloudChatService.shouldRetryWithAdjustedTemperature(status: 400, body: envelope, sentTemperature: 0.6), body)

            Round10StatefulURLProtocol.receivedBodies = []
            Round10StatefulURLProtocol.handler = { req in
                let temp = req["temperature"] as? Double
                if temp == 1 { return (200, Round10StatefulURLProtocol.sseOK) }
                return (400, Data(envelope.utf8))
            }
            let host = "r10-temp-\(UUID().uuidString).test"
            let providerId = "r10-temp-\(UUID().uuidString)"
            let service = makeService(host: host, memory: CloudReasoningMemory(), providerId: providerId)
            let result = await runChatStepLoop(
                service: service,
                window: 128_000,
                requestedMaxTokens: 8_192,
                temperature: 0.6,
                providerId: providerId
            )
            XCTAssertTrue(result.finished, "chat turn must recover for \(body)")
            XCTAssertEqual(result.compactions, 0, "must not trigger overflow compaction for \(body)")
            // streamTurn recovers temperature internally, so the outer chat
            // step runs once and the wire sees [0.6, 1].
            XCTAssertEqual(result.sentMaxTokens.compactMap { $0 }, [8_192], body)
            XCTAssertEqual(Round10StatefulURLProtocol.receivedBodies.count, 2, body)
            XCTAssertEqual(Round10StatefulURLProtocol.receivedBodies[0]["temperature"] as? Double, 0.6)
            XCTAssertEqual(Round10StatefulURLProtocol.receivedBodies[1]["temperature"] as? Double, 1)
        }

        do {
            Round10StatefulURLProtocol.receivedBodies = []
            Round10StatefulURLProtocol.handler = { req in
                if let effort = req["reasoning_effort"] as? String {
                    if effort == "low" || effort == "medium" {
                        return (200, Round10StatefulURLProtocol.sseOK)
                    }
                    return (400, self.errorData(message: reasoningBody))
                }
                return (200, Round10StatefulURLProtocol.sseOK)
            }
            let host = "r10-re-\(UUID().uuidString).test"
            let providerId = "r10-re-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, memory: memory, providerId: providerId)
            let result = await runChatStepLoop(
                service: service,
                window: 128_000,
                requestedMaxTokens: 8_192,
                reasoningEffort: "high",
                providerId: providerId
            )
            XCTAssertTrue(result.finished, "reasoning value refusal must recover")
            XCTAssertEqual(result.compactions, 0, "must not trigger overflow compaction")
            XCTAssertTrue(memory.acceptsReasoningEffort(endpoint: "https://\(host)/openai/v1/chat/completions", model: "m"))
            XCTAssertFalse(CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"))
            memory.reset()
        }


        // top_p and presence_penalty with trailing token-accounting notes also
        // recover inside streamTurn without triggering overflow compaction.
        for (field, badValue, fixedValue, bodyText) in [
            ("top_p", 0.9, 0.95, "invalid top_p: only 0.95 is allowed for this model. Total tokens include reasoning tokens."),
            ("presence_penalty", 0.5, 0.0, "invalid presence_penalty: only 0 is allowed for this model. Total tokens: 0.")
        ] {
            let envelope: [String: Any] = ["error": ["message": bodyText, "param": field, "code": "unsupported_value"]]
            let data = (try? JSONSerialization.data(withJSONObject: envelope)) ?? Data()
            Round10StatefulURLProtocol.receivedBodies = []
            Round10StatefulURLProtocol.handler = { req in
                let v = req[field] as? Double
                if v == fixedValue { return (200, Round10StatefulURLProtocol.sseOK) }
                return (400, data)
            }
            let host = "r10-samp-\(UUID().uuidString).test"
            let providerId = "r10-samp-\(UUID().uuidString)"
            let service = makeService(host: host, memory: CloudReasoningMemory(), providerId: providerId)
            var events: [CloudTurnEvent] = []
            for await event in service.streamTurn(
                model: "m",
                messages: [CloudChatMessage(role: "user", content: "hi")],
                params: CloudChatGenerationParams(
                    temperature: 1,
                    topP: field == "top_p" ? badValue : nil,
                    presencePenalty: field == "presence_penalty" ? badValue : nil,
                    maxTokens: 8_192
                ),
                tools: nil,
                receipt: nil
            ) {
                events.append(event)
            }
            guard case .finished? = events.last else {
                XCTFail("expected \(field) recovery with trailing token note: \(bodyText)")
                continue
            }
            XCTAssertEqual(Round10StatefulURLProtocol.receivedBodies.count, 2, bodyText)
            XCTAssertEqual(Round10StatefulURLProtocol.receivedBodies[1][field] as? Double, fixedValue, bodyText)
        }

        let realOverflows = [
            "total tokens cannot exceed 8192",
            "input + output tokens cannot exceed 8192",
            "5000 + 16384 > 8192",
            "input tokens must be at most 8192",
            "input tokens must be less than 8192",
            "input tokens must be <= 8192",
            "prompt tokens exceed limit of 8192",
            "input length and max_tokens exceed context limit: 5000 + 16384 > 8192"
        ]
        for body in realOverflows {
            XCTAssertTrue(CloudTurnFailure.indicatesContextOverflow(body), "real overflow: \(body)")
        }
    }

    // MARK: - Finding 2(b): parenthetical notes after max_tokens caps

    func testRound10ParentheticalContextNotesAfterMaxTokensCapStillRecover() async throws {
        let recoverableBodies = [
            "max_tokens must be at most 8192",
            "max_tokens must be at most 8192. Context window is 32768.",
            "max_tokens must be at most 8192 (context window is 32768)",
            "max_tokens must be at most 8192 (context length is 32768)",
            "max_tokens must be between 1 and 8192 (context window is 32768)",
            "max_tokens must be at most 8192 (total tokens including prompt cannot exceed 32768)",
            "max_tokens must be at most 8192 (input tokens max 24576)"
        ]
        for body in recoverableBodies {
            XCTAssertTrue(CloudTurnFailure.indicatesOutputBudgetRejection(body), "outRej: \(body)")
            XCTAssertEqual(CloudContextPolicy.publishedOutputLimit(in: body), 8_192, "pub: \(body)")
            let summaryRecovery = CloudContextPolicy.summaryBudgetRecovery(
                afterRejectionOf: 16_384,
                window: 128_000,
                outputLimit: nil,
                body: body
            )
            XCTAssertEqual(summaryRecovery?.maxTokens, 8_192, body)
            XCTAssertEqual(summaryRecovery?.publishedLimit, 8_192, body)

            let providerId = "r10-cap-\(UUID().uuidString)"
            let host = "r10-cap-\(UUID().uuidString).test"
            let client = makeClient(host: host, providerId: providerId)
            Round10StatefulURLProtocol.receivedBodies = []
            Round10StatefulURLProtocol.handler = { req in
                let maxTokens = req["max_tokens"] as? Int ?? 0
                if maxTokens <= 8_192 {
                    return (200, Round10StatefulURLProtocol.sseOK)
                }
                let obj: [String: Any] = ["error": ["message": body, "param": "max_tokens", "code": "invalid_request_error"]]
                let data = (try? JSONSerialization.data(withJSONObject: obj)) ?? Data(body.utf8)
                return (400, data)
            }
            var state = CloudSummarizerRunState(knownOutputLimit: nil)
            var sentBudgets: [Int] = []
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
                    sentBudgets.append(budget.maxTokens)
                    return try await client.completeText(
                        model: "m",
                        systemPrompt: "summarize",
                        userPrompt: "chunk",
                        budget: budget,
                        sessionKey: nil,
                        receipt: receipt
                    )
                }
            )
            XCTAssertEqual(completion.text, "ok", body)
            XCTAssertEqual(sentBudgets, [16_384, 8_192], body)
            XCTAssertEqual(persisted, [8_192], body)
            CloudContextPolicy.removeObservedLimit(model: "m", providerId: providerId)
        }

        let contextControls = [
            "context_window must be between 1 and 8192 (max_tokens 16384)",
            "max_tokens is too large: context_window maximum: 8192",
            "max_tokens exceeds the limit of 8192 (context window)",
            "context length must be between 1 and 32768 tokens",
            "input length and max_tokens exceed context limit: 5000 + 16384 > 8192"
        ]
        for body in contextControls {
            XCTAssertFalse(CloudTurnFailure.indicatesOutputBudgetRejection(body), body)
            XCTAssertNil(CloudContextPolicy.publishedOutputLimit(in: body), body)
            XCTAssertTrue(CloudTurnFailure.indicatesContextOverflow(body), body)
        }
    }

    // MARK: - Finding 3: publishedOutputLimit and indicatesOutputBudgetRejection

    func testRound10OutputTokenLimitExceededComparisonCapturesRightHandSide() async throws {
        for body in [
            "Output token limit exceeded: 16384 > 8192",
            "output limit exceeded: 25600 > 8192",
            "max output tokens exceeded: 32768 > 8192"
        ] {
            XCTAssertEqual(CloudContextPolicy.publishedOutputLimit(in: body), 8_192, body)
            XCTAssertTrue(CloudTurnFailure.indicatesOutputBudgetRejection(body), body)
            XCTAssertFalse(CloudTurnFailure.indicatesContextOverflow(body), body)
        }

        for cap in [20_000, 6_000] {
            let body = "Output token limit exceeded: 65536 > \(cap)"
            XCTAssertEqual(CloudContextPolicy.publishedOutputLimit(in: body), cap, body)
            XCTAssertTrue(CloudTurnFailure.indicatesOutputBudgetRejection(body), body)

            let providerId = "r10-cmp-\(UUID().uuidString)"
            let host = "r10-cmp-\(UUID().uuidString).test"
            let client = makeClient(host: host, providerId: providerId)
            Round10StatefulURLProtocol.receivedBodies = []
            Round10StatefulURLProtocol.handler = { req in
                let maxTokens = req["max_tokens"] as? Int ?? 0
                if maxTokens <= cap {
                    return (200, Round10StatefulURLProtocol.sseOK)
                }
                let obj: [String: Any] = ["error": ["message": "Output token limit exceeded: \(maxTokens) > \(cap)"]]
                let data = (try? JSONSerialization.data(withJSONObject: obj)) ?? Data()
                return (400, data)
            }
            var state = CloudSummarizerRunState(knownOutputLimit: nil)
            var sentBudgets: [Int] = []
            var persisted: [Int] = []
            _ = try await CloudSummarizerAttemptRunner.run(
                initialBudget: CloudSummarizerBudget(window: 1_000_000),
                window: 1_000_000,
                estimatedPromptTokens: 1_000,
                pricing: nil,
                state: &state,
                isConversationLive: { true },
                persistOutputLimit: { persisted.append($0) },
                complete: { budget, receipt in
                    sentBudgets.append(budget.maxTokens)
                    return try await client.completeText(
                        model: "m",
                        systemPrompt: "summarize",
                        userPrompt: "chunk",
                        budget: budget,
                        sessionKey: nil,
                        receipt: receipt
                    )
                }
            )
            XCTAssertEqual(sentBudgets, [65_536, cap], "cap \(cap) must recover in 2 attempts")
            XCTAssertEqual(persisted, [cap], "cap \(cap) must be persisted")
            CloudContextPolicy.removeObservedLimit(model: "m", providerId: providerId)
        }

        do {
            let providerId = "r10-chatcmp-\(UUID().uuidString)"
            let host = "r10-chatcmp-\(UUID().uuidString).test"
            Round10StatefulURLProtocol.receivedBodies = []
            Round10StatefulURLProtocol.handler = { req in
                let maxTokens = req["max_tokens"] as? Int ?? 0
                if maxTokens <= 8_192 {
                    return (200, Round10StatefulURLProtocol.sseOK)
                }
                let obj: [String: Any] = ["error": ["message": "Output token limit exceeded: \(maxTokens) > 8192"]]
                let data = (try? JSONSerialization.data(withJSONObject: obj)) ?? Data()
                return (400, data)
            }
            let service = makeService(host: host, memory: CloudReasoningMemory(), providerId: providerId)
            let result = await runChatStepLoop(
                service: service,
                window: 128_000,
                requestedMaxTokens: 32_768,
                providerId: providerId
            )
            XCTAssertTrue(result.finished, "chat must recover from Output token limit exceeded")
            XCTAssertEqual(result.sentMaxTokens.compactMap { $0 }, [25_600, 8_192])
            XCTAssertEqual(result.storedLimit, 8_192)
            XCTAssertEqual(result.compactions, 0)
            CloudContextPolicy.removeObservedLimit(model: "m", providerId: providerId)
        }
    }

    func testRound10PublishedOutputLimitIsIndependentOfJSONKeyOrderAndLoc() {
        let raw1 = #"{"error":{"param":"max_tokens","code":"invalid_request_error","message":"Output token limit exceeded: 12800 > 8192"}}"#
        let raw2 = #"{"error":{"message":"Output token limit exceeded: 12800 > 8192","code":"invalid_request_error","param":"max_tokens"}}"#
        XCTAssertEqual(CloudContextPolicy.publishedOutputLimit(in: raw1), 8_192)
        XCTAssertEqual(CloudContextPolicy.publishedOutputLimit(in: raw2), 8_192)
        XCTAssertTrue(CloudTurnFailure.indicatesOutputBudgetRejection(raw1))
        XCTAssertTrue(CloudTurnFailure.indicatesOutputBudgetRejection(raw2))

        let longType = String(repeating: "x", count: 120)
        let pydantic1 = #"{"detail":[{"type":"value_error","loc":["body","max_tokens"],"msg":"Output token limit exceeded: 25600 > 8192","input":25600}]}"#
        let pydantic2 = "{\"detail\":[{\"type\":\"\(longType)\",\"loc\":[\"body\",\"max_tokens\"],\"msg\":\"Output token limit exceeded: 25600 > 8192\",\"input\":25600}]}"
        XCTAssertEqual(CloudContextPolicy.publishedOutputLimit(in: pydantic1), 8_192)
        XCTAssertEqual(CloudContextPolicy.publishedOutputLimit(in: pydantic2), 8_192)
        XCTAssertTrue(CloudTurnFailure.indicatesOutputBudgetRejection(pydantic1))
        XCTAssertTrue(CloudTurnFailure.indicatesOutputBudgetRejection(pydantic2))

        let paramOnly = #"{"error":{"param":"max_tokens","code":"invalid_request_error","message":"must be a positive integer"}}"#
        XCTAssertNil(CloudContextPolicy.publishedOutputLimit(in: paramOnly))
        XCTAssertFalse(CloudTurnFailure.indicatesOutputBudgetRejection(paramOnly))
    }

    func testRound10CommonMaxTokensCapPhrasingsRecoverInChatAndSummarizer() async throws {
        let cases: [(String, Int)] = [
            ("max_tokens must be at most 8192", 8_192),
            ("max_tokens must be between 1 and 8192", 8_192),
            ("max_tokens is too large: 25600. Maximum allowed is 8192.", 8_192),
            ("max_tokens is too large: 25600. Maximum is 8192.", 8_192),
            ("max_tokens is too large: 25600. Limit: 8192.", 8_192),
            ("max_tokens limit: 8192", 8_192),
            ("max_tokens capped at 8192", 8_192),
            ("max_tokens is capped at 8192", 8_192),
            ("max_tokens must be < 8192", 8_191),
            ("max_tokens < 8192", 8_191),
            ("max_tokens must be in [1, 8192]", 8_192),
            ("max_tokens cannot be greater than 8192", 8_192),
            ("max_tokens must be no more than 8192", 8_192),
            ("max_tokens limit is 8192", 8_192),
            ("max_tokens limit = 8192", 8_192)
        ]
        for (body, expectedCap) in cases {
            XCTAssertEqual(CloudContextPolicy.publishedOutputLimit(in: body), expectedCap, "pub: \(body)")
            XCTAssertTrue(CloudTurnFailure.indicatesOutputBudgetRejection(body), "outRej: \(body)")
            XCTAssertFalse(CloudTurnFailure.indicatesContextOverflow(body), "not overflow: \(body)")

            do {
                let providerId = "r10-chatphr-\(UUID().uuidString)"
                let host = "r10-chatphr-\(UUID().uuidString).test"
                Round10StatefulURLProtocol.receivedBodies = []
                Round10StatefulURLProtocol.handler = { req in
                    let maxTokens = req["max_tokens"] as? Int ?? 0
                    if maxTokens <= expectedCap {
                        return (200, Round10StatefulURLProtocol.sseOK)
                    }
                    let obj: [String: Any] = ["error": ["message": body]]
                    let data = (try? JSONSerialization.data(withJSONObject: obj)) ?? Data(body.utf8)
                    return (400, data)
                }
                let service = makeService(host: host, memory: CloudReasoningMemory(), providerId: providerId)
                let result = await runChatStepLoop(
                    service: service,
                    window: 128_000,
                    requestedMaxTokens: 32_768,
                    providerId: providerId
                )
                XCTAssertTrue(result.finished, "chat must recover for \(body)")
                XCTAssertEqual(result.sentMaxTokens.compactMap { $0 }, [25_600, expectedCap], body)
                XCTAssertEqual(result.storedLimit, expectedCap, body)
                XCTAssertEqual(result.compactions, 0, body)
                CloudContextPolicy.removeObservedLimit(model: "m", providerId: providerId)
            }

            do {
                let providerId = "r10-sumphr-\(UUID().uuidString)"
                let host = "r10-sumphr-\(UUID().uuidString).test"
                let client = makeClient(host: host, providerId: providerId)
                Round10StatefulURLProtocol.receivedBodies = []
                Round10StatefulURLProtocol.handler = { req in
                    let maxTokens = req["max_tokens"] as? Int ?? 0
                    if maxTokens <= expectedCap {
                        return (200, Round10StatefulURLProtocol.sseOK)
                    }
                    let obj: [String: Any] = ["error": ["message": body]]
                    let data = (try? JSONSerialization.data(withJSONObject: obj)) ?? Data(body.utf8)
                    return (400, data)
                }
                var state = CloudSummarizerRunState(knownOutputLimit: nil)
                var sentBudgets: [Int] = []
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
                        sentBudgets.append(budget.maxTokens)
                        return try await client.completeText(
                            model: "m",
                            systemPrompt: "summarize",
                            userPrompt: "chunk",
                            budget: budget,
                            sessionKey: nil,
                            receipt: receipt
                        )
                    }
                )
                XCTAssertEqual(sentBudgets, [16_384, expectedCap], "summarizer attempts for \(body)")
                XCTAssertEqual(persisted, [expectedCap], "summarizer persisted for \(body)")
                CloudContextPolicy.removeObservedLimit(model: "m", providerId: providerId)
            }
        }
    }


    func testRound10FloorsAndParentheticalBridgesAreNeverOutputCaps() {
        // Floors on max_tokens are not output caps (`at least` / `greater than`
        // without `cannot`/`no more than`).
        for body in [
            "max_tokens must be at least 8192",
            "max_tokens must be greater than 8192",
            "input tokens must be at least 1000"
        ] {
            XCTAssertFalse(CloudTurnFailure.indicatesOutputBudgetRejection(body), body)
            XCTAssertNil(CloudContextPolicy.publishedOutputLimit(in: body), body)
        }

        // `max_tokens` outside a parenthesis must never bridge into a
        // parenthesized context/input bound.
        let bridgeBodies = [
            "max_tokens is too large (context window maximum: 8192)",
            "max_tokens is too large (input tokens limit: 8192)",
            "max_tokens is too large (context window is 8192)",
            "max_tokens (input tokens must be at most 8192)",
            "max_tokens (context length must be between 1 and 8192)"
        ]
        for body in bridgeBodies {
            XCTAssertFalse(CloudTurnFailure.indicatesOutputBudgetRejection(body), body)
            XCTAssertNil(CloudContextPolicy.publishedOutputLimit(in: body), body)
        }
    }

    func testRound10SubagentBackendRecoversNewCapPhrasings() async throws {
        let defaultsName = "PR158Round10ReviewTests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: defaultsName)!
        defaults.removePersistentDomain(forName: defaultsName)
        defer { defaults.removePersistentDomain(forName: defaultsName) }

        CloudContextPolicy.setOverride(
            model: "test-model",
            window: 128_000,
            providerId: "test-provider",
            defaults: defaults
        )

        for body in [
            "max_tokens capped at 8192",
            "max_tokens must be in [1, 8192]",
            "max_tokens is too large: 25600. Maximum allowed is 8192.",
            "Output token limit exceeded: 25600 > 8192"
        ] {
            defaults.removeObject(forKey: CloudContextPolicy.observedLimitsKey(for: "test-provider"))
            let box = MaxTokensBox()
            let provider = CloudProvider(
                id: "test-provider",
                displayName: "Test Provider",
                openAIBaseURL: URL(string: "https://example.invalid/v1")!
            )
            let service = Round10ScriptedService { attempt, maxTokens, continuation in
                box.append(maxTokens)
                if attempt == 1 {
                    continuation.yield(.failed(.httpStatus(code: 400, summary: body)))
                } else {
                    continuation.yield(.finished(CloudTurnResult(text: "ok", thinking: "", finishReason: "stop", usage: nil)))
                }
                continuation.finish()
            }
            let client = CloudChatClient(provider: provider, service: service)
            let backend = CloudAgentBackend(
                provider: provider,
                providerModelId: "test-model",
                client: client,
                displayName: "Test Model",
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
            XCTAssertEqual(box.values.compactMap { $0 }, [25_600, 8_192], body)
            XCTAssertEqual(
                CloudContextPolicy.observedLimit(forModelId: "test-model", providerId: "test-provider", defaults: defaults)?.maxOutput,
                8_192,
                body
            )
        }
    }
}

private final class MaxTokensBox: @unchecked Sendable {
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
