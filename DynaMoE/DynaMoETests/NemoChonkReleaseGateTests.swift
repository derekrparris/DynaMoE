//
//  NemoChonkReleaseGateTests.swift
//  DynaMoE
//
//  Phase 8 (release hardening) on the published checkpoint: the dimensions a
//  release has to be able to state, over a real listening server and a real
//  socket.
//
//    * a resumed conversation reports the rows it skipped as
//      `usage.prompt_tokens_details.cached_tokens` (and the request log's
//      `cachedInputTokens`), on the non-streaming and streaming routes;
//    * a real turn cancelled through the engine's own slot gives the slot back;
//    * a prompt past the provisioned cache is refused as a CLIENT error on both
//      protocols (400 + `context_length_exceeded` on the OpenAI envelope).
//
//  OPT-IN: loads the 63 GB checkpoint. Touch
//  /tmp/dynamoe_nemochonk_tool_turn to run the gates.
//
//  The prompt is the reference's own worked example: a user turn, the v15
//  settings block, and the model's answer. The resumed session's turn two is
//  the same conversation with the assistant's answer echoed back, which is what
//  a stateless client sends.
//

import HTTPTypes
import Metal
import XCTest
@testable import DynaMoE

@MainActor
final class NemoChonkReleaseGateTests: XCTestCase {

    static let optInMarker = "/tmp/dynamoe_nemochonk_tool_turn"

    // MARK: - Fixture

    private func snapshot() throws -> URL {
        let hub = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(
                ".cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots"
            )
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: hub, includingPropertiesForKeys: nil
        ) else {
            throw XCTSkip("the NemoChonk hub directory is missing")
        }
        guard let snapshot = entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
            .first(where: {
                nemoChonkSnapshotIsComplete($0)
            }) else {
            throw XCTSkip("the NemoChonk snapshot is not downloaded")
        }
        return snapshot
    }

    private func bridgedConfig() throws -> ModelConfig {
        let json = "{\"model_type\":\"mistral_large5\",\"architectures\":[\"MistralLarge5ForConditionalGeneration\"]}"
        return try JSONDecoder().decode(ModelConfig.self, from: Data(json.utf8))
    }

    private func tokenizer(_ snapshot: URL) throws -> DynaMoeTokenizer {
        try DynaMoeTokenizer.newTekken(
            tekkenPath: snapshot.appendingPathComponent("tekken.json").path
        )
    }

    /// Configures the shared engine the way the app does, and returns the
    /// engine that owns the shard mappings (the buffers point into them).
    private func configureEngine(_ snapshot: URL) throws -> DynaMoeEngine {
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let indexed = try engine.getSummary()
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let segmented = try InferenceEngine.segmentShardsForMetal(
            indexed, maxBufferLength: UInt64(device.maxBufferLength)
        )
        var buffers: [UInt32: MTLBuffer] = [:]
        for shard in segmented.shards {
            let length = Int(shard.length)
            guard length > 0, length <= Int(device.maxBufferLength),
                  let pointer = UnsafeMutableRawPointer(bitPattern: UInt(shard.baseAddress)),
                  let buffer = device.makeBuffer(
                      bytesNoCopy: pointer, length: length, options: .storageModeShared,
                      deallocator: nil
                  ) else { continue }
            buffers[shard.index] = buffer
        }
        savedEngineConfiguration = CompletionEngine.shared.configurationSnapshot()
        savedOperatorDefaults = NemoChonkOperatorDefaults.neutralize()
        CompletionEngine.shared.configure(
            summary: segmented, modelConfig: try bridgedConfig(),
            tokenizer: try tokenizer(snapshot), shardBuffers: buffers,
            activeLoadedModelPath: snapshot.path
        )
        return engine
    }

    private var savedEngineConfiguration: CompletionEngine.ConfigurationSnapshot?
    private var savedOperatorDefaults: (() -> Void)?

    private func unconfigure() {
        savedOperatorDefaults?()
        savedOperatorDefaults = nil
        if let savedEngineConfiguration {
            CompletionEngine.shared.restoreConfiguration(savedEngineConfiguration)
            self.savedEngineConfiguration = nil
        } else {
            CompletionEngine.shared.configure(
                summary: nil, modelConfig: nil, tokenizer: nil,
                shardBuffers: [:], activeLoadedModelPath: nil
            )
        }
    }

    /// The server's own fixture: the checkpoint loaded the way the app loads
    /// it, the server listening on `port`, every default saved and restored.
    private func withServer(
        on port: Int,
        settings: [String: Any] = [:],
        _ body: (ServerRequestLogStore) async throws -> Void
    ) async throws {
        let snapshot = try snapshot()
        let engine = try configureEngine(snapshot)
        let defaults = UserDefaults.standard
        let baseKeys = [
            ServerController.enabledKey,
            ServerController.portKey,
            ServerController.apiKeyKey,
            ServerController.maxPromptTokensKey,
            ServerController.queueTimeoutKey,
            ServerRequestLogRecorder.captureBodiesKey,
            ServerController.inlineReasoningKey,
        ]
        let saved = (baseKeys + settings.keys.filter { !baseKeys.contains($0) })
            .map { (key: $0, value: defaults.object(forKey: $0)) }
        let store = ServerRequestLogStore.inMemory()

        func restore() {
            for (key, value) in saved {
                if let value { defaults.set(value, forKey: key) }
                else { defaults.removeObject(forKey: key) }
            }
            ServerRequestLogRecorder.shared.useOverrideStore(nil)
        }

        if ServerController.shared.isRunning { await ServerController.shared.stop() }
        // The app-hosted test host shares `UserDefaults.standard` with the
        // operator's installed app, so a run that left `dynamoe_server_port` set
        // to this suite's port makes the app bind it. A bare `/health` poll then
        // gets a 200 from the OTHER process and the suite asserts against a
        // different model. Name that instead of timing out.
        if await testServerPortIsListening(port) {
            restore()
            unconfigure()
            withExtendedLifetime(engine) {}
            throw LocalServerPortHeldByAnotherProcess(
                port: port, reportedModel: await testServerHealthModel(port)
            )
        }
        // NOT `dynamoe_server_enabled`: `start()` never reads it, and the
        // app-hosted test host shares this defaults domain with the operator's
        // installed app -- writing it wakes that app's Settings window, whose
        // `@AppStorage` observer calls `applyRequestedState()` and binds THIS
        // suite's port from the shared `dynamoe_server_port`. Written AFTER
        // the port check so a refused run leaves the defaults alone.
        defaults.set(port, forKey: ServerController.portKey)
        defaults.removeObject(forKey: ServerController.apiKeyKey)
        defaults.set(false, forKey: ServerController.inlineReasoningKey)
        defaults.set(true, forKey: ServerRequestLogRecorder.captureBodiesKey)
        for (key, value) in settings { defaults.set(value, forKey: key) }
        ServerRequestLogRecorder.shared.useOverrideStore(store)
        ServerController.shared.start()
        do {
            try await testServerWaitUntilListening(port: port)
            try await body(store)
        } catch {
            await ServerController.shared.stop()
            restore()
            unconfigure()
            withExtendedLifetime(engine) {}
            throw error
        }
        await ServerController.shared.stop()
        restore()
        unconfigure()
        withExtendedLifetime(engine) {}
    }

    // MARK: - Wire helpers

    private struct ChatReply {
        let status: Int
        let promptTokens: Int
        let completionTokens: Int
        let cachedTokens: Int?
        let content: String
        let reasoning: String
        let finishReason: String?
        /// The body as text, for the error envelopes a non-200 carries: their
        /// `error.type` and `error.message` are what a client classifies by.
        let rawBody: String
    }

    private func postChat(
        port: Int, body: [String: Any], timeout: TimeInterval = 1800
    ) async throws -> ChatReply {
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!
        )
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        request.timeoutInterval = timeout
        let (data, response) = try await URLSession.shared.data(for: request)
        let http = try XCTUnwrap(response as? HTTPURLResponse)
        let json = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any],
            "the chat route answered something other than a JSON object: "
                + String(decoding: data, as: UTF8.self)
        )
        let usage = json["usage"] as? [String: Any] ?? [:]
        let choice = (json["choices"] as? [[String: Any]])?.first ?? [:]
        let message = choice["message"] as? [String: Any] ?? [:]
        let details = usage["prompt_tokens_details"] as? [String: Any]
        return ChatReply(
            status: http.statusCode,
            promptTokens: usage["prompt_tokens"] as? Int ?? -1,
            completionTokens: usage["completion_tokens"] as? Int ?? -1,
            cachedTokens: details?["cached_tokens"] as? Int,
            content: message["content"] as? String ?? "",
            reasoning: message["reasoning_content"] as? String ?? "",
            finishReason: choice["finish_reason"] as? String,
            rawBody: String(decoding: data, as: UTF8.self)
        )
    }

    /// One streamed chat completion, with the usage tail the client asked for.
    private struct StreamedReply {
        let status: Int
        let promptTokens: Int?
        let cachedTokens: Int?
        let usageFrames: Int
        let body: String
    }

    private func postStreamingChat(
        port: Int, body: [String: Any], timeout: TimeInterval = 1800
    ) async throws -> StreamedReply {
        var payload = body
        payload["stream"] = true
        payload["stream_options"] = ["include_usage": true]
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!
        )
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        request.httpBody = try JSONSerialization.data(withJSONObject: payload)
        request.timeoutInterval = timeout
        let (data, response) = try await URLSession.shared.data(for: request)
        let http = try XCTUnwrap(response as? HTTPURLResponse)
        let text = String(decoding: data, as: UTF8.self)
        var promptTokens: Int?
        var cachedTokens: Int?
        var usageFrames = 0
        for block in text.components(separatedBy: "\n\n") {
            guard let line = block.split(separator: "\n").first(where: { $0.hasPrefix("data: ") }),
                  let json = try? JSONSerialization.jsonObject(
                      with: Data(line.dropFirst("data: ".count).utf8)
                  ) as? [String: Any],
                  let usage = json["usage"] as? [String: Any]
            else { continue }
            usageFrames += 1
            promptTokens = usage["prompt_tokens"] as? Int
            cachedTokens = (usage["prompt_tokens_details"] as? [String: Any])?["cached_tokens"] as? Int
        }
        return StreamedReply(
            status: http.statusCode, promptTokens: promptTokens,
            cachedTokens: cachedTokens, usageFrames: usageFrames, body: text
        )
    }

    /// The first `count` rows this suite's chat requests wrote, oldest first.
    private func chatRows(
        in store: ServerRequestLogStore, count: Int
    ) async throws -> [ServerRequestLog] {
        let deadline = Date().addingTimeInterval(10)
        while Date() < deadline {
            let rows = await store.fetch(limit: 50)
                .filter { $0.path == "/v1/chat/completions" }
                .sorted { $0.timestamp < $1.timestamp }
            if rows.count >= count { return rows }
            try await Task.sleep(nanoseconds: 50_000_000)
        }
        return await store.fetch(limit: 50)
            .filter { $0.path == "/v1/chat/completions" }
            .sorted { $0.timestamp < $1.timestamp }
    }

    // MARK: - The resumed session

    /// Turn two of a real conversation is served from turn one's pinned prefix,
    /// and the wire says how much of it: `usage.prompt_tokens_details.cached_tokens`.
    ///
    /// The number is the claim. `cached_tokens` counts rows the engine skipped;
    /// for a follow-up whose prompt really extends the pin it has to be at least
    /// the whole first prompt, because everything up to and including the first
    /// user turn is byte-identical in both renders.
    ///
    /// OPT-IN: ~4 minutes (two turns on the device graph).
    func testAResumedConversationReportsItsCachedTokens() async throws {
        guard FileManager.default.fileExists(atPath: Self.optInMarker) else {
            throw XCTSkip("opt-in: touch \(Self.optInMarker) to run the real-checkpoint gate")
        }
        let port = TestServerPort.nemochonkResumedSession
        // The prefix pin is process-global and no fixture resets it, so a case
        // that ran earlier could leave turn one reporting a cache split it did
        // not earn. Saved and restored so this case does not wipe another
        // case's pin.
        let priorPin = PrefixCacheManager.shared.stateSnapshot()
        defer { PrefixCacheManager.shared.restoreState(priorPin) }
        PrefixCacheManager.shared.invalidate()
        try await withServer(on: port) { store in
            let question = "Name three primary colours."
            // 128 tokens: this checkpoint always opens its reasoning channel
            // (`[MODEL_SETTINGS]` has no off switch -- low/high/max only), so a
            // 48-token budget is spent entirely in `[THINK]` and the visible
            // answer comes back empty. An empty assistant turn then renders as
            // nothing, turn two's prompt is SHORTER than the pin, and the reuse
            // rule answers "nothing" -- which is what the first run of this
            // case measured.
            let firstBody: [String: Any] = [
                "model": "any",
                "max_tokens": 128,
                "messages": [["role": "user", "content": question]],
            ]
            let first = try await postChat(port: port, body: firstBody)
            print(
                "🔎 [nemochonk resume] turn 1: \(first.status), prompt \(first.promptTokens), "
                    + "completion \(first.completionTokens), cached "
                    + "\(first.cachedTokens.map(String.init) ?? "none"), "
                    + "answer \(first.content.debugDescription)"
            )
            XCTAssertEqual(first.status, 200)
            XCTAssertFalse(
                (first.content + first.reasoning)
                    .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                "turn one must say something, or there is nothing for turn two to echo back"
            )
            XCTAssertNil(
                first.cachedTokens,
                "nothing is pinned before the first turn, so the route must report no cache split"
            )

            // The echo carries `reasoning_content` as well as `content`: this
            // checkpoint always opens its reasoning channel (the template has
            // low/high/max, no off switch), so the raw generation is
            // `[THINK]...[/THINK]answer`. A client that echoes only the visible
            // answer cannot reproduce that block, and the prompt diverges at
            // the first assistant turn. Both adapters fold echoed reasoning
            // back in as `reasoning + "</think>" + "\n\n" + answer`, which
            // the formatter splits back into the family's own `[THINK]` block.
            let secondBody: [String: Any] = [
                "model": "any",
                "max_tokens": 128,
                "messages": [
                    ["role": "user", "content": question],
                    [
                        "role": "assistant",
                        "content": first.content,
                        "reasoning_content": first.reasoning,
                    ],
                    ["role": "user", "content": "Now name three secondary colours."],
                ],
            ]
            let second = try await postChat(port: port, body: secondBody)
            print(
                "🔎 [nemochonk resume] turn 2: \(second.status), prompt \(second.promptTokens), "
                    + "completion \(second.completionTokens), cached "
                    + "\(second.cachedTokens.map(String.init) ?? "none"), "
                    + "answer \(second.content.debugDescription)"
            )
            XCTAssertEqual(second.status, 200)

            let cached = try XCTUnwrap(
                second.cachedTokens,
                "a follow-up whose history repeats the previous turn must reuse its pinned prefix"
            )
            XCTAssertGreaterThan(cached, 0)
            XCTAssertLessThan(
                cached, second.promptTokens,
                "the new user turn is not pinned, so the reuse cannot cover the whole prompt"
            )
            // The whole point: the pin holds the first prompt plus the answer
            // that followed it, so a follow-up must skip both. One token of
            // slack is the sampled token the runner never forwarded, which the
            // cache therefore does not hold.
            XCTAssertGreaterThanOrEqual(
                cached, first.promptTokens + first.completionTokens - 1,
                "reuse must reach through the assistant turn, not stop at the first prompt"
            )
            XCTAssertLessThanOrEqual(
                cached, first.promptTokens + first.completionTokens,
                "the pin holds the first prompt plus its generation, and nothing else"
            )

            // The row is the operator's copy of the same fact.
            let rows = try await chatRows(in: store, count: 2)
            XCTAssertEqual(rows.count, 2, "both turns are logged requests")
            XCTAssertNil(rows.first?.cachedInputTokens)
            XCTAssertEqual(
                rows.last?.cachedInputTokens, cached,
                "the log row must carry the same reuse the wire reported"
            )
            XCTAssertEqual(rows.last?.inputTokens, second.promptTokens)

            // The streaming transport reports the same fact, and only because
            // this request asked for it.
            let thirdBody: [String: Any] = [
                "model": "any",
                "max_tokens": 128,
                "messages": [
                    ["role": "user", "content": question],
                    [
                        "role": "assistant",
                        "content": first.content,
                        "reasoning_content": first.reasoning,
                    ],
                    ["role": "user", "content": "Now name three secondary colours."],
                    [
                        "role": "assistant",
                        "content": second.content,
                        "reasoning_content": second.reasoning,
                    ],
                    ["role": "user", "content": "Which of those is closest to violet?"],
                ],
            ]
            let streamed = try await postStreamingChat(port: port, body: thirdBody)
            print("🔎 [nemochonk resume] turn 2 reasoning chars: \(second.reasoning.count), "
                + "content chars: \(second.content.count)")
            print(
                "🔎 [nemochonk resume] turn 3 (streamed): \(streamed.status), prompt "
                    + "\(streamed.promptTokens.map(String.init) ?? "none"), cached "
                    + "\(streamed.cachedTokens.map(String.init) ?? "none"), usage frames "
                    + "\(streamed.usageFrames)"
            )
            XCTAssertEqual(streamed.status, 200)
            XCTAssertTrue(
                streamed.body.contains("[DONE]"),
                "the stream must terminate: \(streamed.body.suffix(200))"
            )
            XCTAssertEqual(
                streamed.usageFrames, 1,
                "exactly one usage tail, because the client asked for it"
            )
            let streamedCached = try XCTUnwrap(
                streamed.cachedTokens,
                "a streaming client learns about reuse from the usage tail or from nothing"
            )
            XCTAssertGreaterThanOrEqual(
                streamedCached, second.promptTokens + second.completionTokens - 1,
                "the third turn extends the second's pin, answer included"
            )
        }
    }

    // MARK: - Cancellation

    /// Cancelling a real NemoChonk turn stops it inside the turn runner and
    /// gives the single-flight slot back.
    ///
    /// The assertion is deliberately threefold, because each half fails
    /// differently: the terminal EVENT proves the loop noticed (a cancelled turn
    /// emits `.failedTurn` with kind `.cancelled` rather than `.finished`); the
    /// TOKEN COUNT proves the stop was cooperative rather than the model
    /// happening to finish; and `awaitIdle` proves the detached task released
    /// the slot, which is what lets the next turn launch at all.
    ///
    /// OPT-IN: the checkpoint is loaded for the case.
    func testCancellingARealTurnStopsItAndGivesTheSlotBack() async throws {
        guard FileManager.default.fileExists(atPath: Self.optInMarker) else {
            throw XCTSkip("opt-in: touch \(Self.optInMarker) to run the real-checkpoint gate")
        }
        let snapshot = try snapshot()
        let engine = try configureEngine(snapshot)
        defer {
            unconfigure()
            _ = engine
        }
        let tokenizer = try tokenizer(snapshot)
        // A prompt the model answers with a long stream: the reference prompt's
        // 16-token v15 prefix, whose argmax is 34 = `[THINK]`.
        let promptIds: [UInt32] = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449,
                                   1557, 1418, 34037, 23665, 37, 3, 21424, 4]
        let prompt = try tokenizer.decode(ids: promptIds)
        let budget = 128
        let request = CompletionTurnRequest(
            promptTokenIds: promptIds,
            formattedPrompt: prompt,
            sessionId: nil,
            sampling: TurnSampling(
                temperature: 0, topP: 1, minP: 0, topK: 1,
                repetitionPenalty: 1, maxTokens: budget
            ),
            memory: TurnMemorySettings(
                executionMode: .residentRAM, budgetMode: .unrestricted, kvPrecision: .fp32
            ),
            agentToolsEnabled: false,
            thinkingEnabled: true
        )
        let launch = try CompletionEngine.shared.launchTurn(request)
        let turnTask = launch.handle.task
        XCTAssertTrue(CompletionEngine.shared.isActive, "a launched turn must occupy the slot")

        // Cancel on the first frame the model emits, and keep a watchdog so a
        // turn that never frames cannot hang the suite.
        final class Watchdog: @unchecked Sendable {
            private let lock = NSLock()
            private var fired = false
            func noteFired() { lock.lock(); fired = true; lock.unlock() }
            var didFire: Bool { lock.lock(); defer { lock.unlock() }; return fired }
        }
        let watchdogState = Watchdog()
        let watchdog = Task.detached {
            do { try await Task.sleep(nanoseconds: 300_000_000_000) } catch { return }
            watchdogState.noteFired()
            turnTask.cancel()
        }
        var failure: TurnFailure?
        var finished: TurnResult?
        var frames = 0
        var firstFrameAt: CFAbsoluteTime?
        let startedAt = CFAbsoluteTimeGetCurrent()
        for await event in launch.stream {
            switch event {
            case .frame(_):
                frames += 1
                if firstFrameAt == nil {
                    firstFrameAt = CFAbsoluteTimeGetCurrent()
                    turnTask.cancel()
                }
            case let .failedTurn(candidate):
                failure = candidate
            case let .finished(result):
                finished = result
            default:
                continue
            }
        }
        watchdog.cancel()

        let seconds = CFAbsoluteTimeGetCurrent() - startedAt
        let stop = try XCTUnwrap(failure, "a cancelled turn must emit .failedTurn, never .finished")
        print(
            "🔎 [nemochonk dogfood] cancelled after \(frames) frame(s) in "
                + String(format: "%.1f s", seconds)
                + ", \(stop.tokensGenerated) of \(budget) tokens"
        )
        XCTAssertNil(finished, "a cancelled turn must not finalize")
        XCTAssertEqual(stop.kind, .cancelled)
        XCTAssertTrue(stop.cancelled)
        XCTAssertLessThan(stop.tokensGenerated, budget, "the turn ran to completion instead of being stopped")
        // A turn that never framed was stopped during prefill by the watchdog,
        // so the post-frame cancellation path this case exists for was never
        // exercised: fail rather than pass on the watchdog.
        XCTAssertGreaterThan(frames, 0, "the turn must emit at least one frame before cancellation")
        XCTAssertFalse(
            watchdogState.didFire,
            "the watchdog stopped this during prefill, so the post-frame cancellation path was not exercised"
        )
        XCTAssertNotNil(firstFrameAt, "a post-frame stop must have timed its first frame")
        let idle = await CompletionEngine.shared.awaitIdle(boundedBy: 15)
        XCTAssertTrue(idle, "a stopped turn must give the single-flight slot back")
        XCTAssertFalse(CompletionEngine.shared.isActive)
    }

    // MARK: - The prompt ceiling

    /// The refusal over the wire, on both protocols, from a real listening
    /// server: one ceiling, one status, one code.
    ///
    /// The threshold is lowered through its own setting
    /// (`dynamoe_server_max_prompt_tokens`) rather than by sending a genuinely
    /// huge prompt, so the case costs a turn plan and no generation. Eight
    /// tokens is below the app's own system block, so both requests are refused
    /// in the planner -- before the KV cache is provisioned, which is the point
    /// of having a cheap ceiling at all.
    ///
    /// The Anthropic envelope carries no `code` field (the protocol has none),
    /// so that half asserts the status and the error TYPE, and the OpenAI half
    /// asserts the code.
    ///
    /// OPT-IN: the checkpoint is loaded for the case.
    func testThePromptCeilingRefusesWithTheContextLengthCodeOnBothProtocols() async throws {
        guard FileManager.default.fileExists(atPath: Self.optInMarker) else {
            throw XCTSkip("opt-in: touch \(Self.optInMarker) to run the real-checkpoint gate")
        }
        let port = TestServerPort.nemochonkDogfood
        try await withServer(on: port, settings: [ServerController.maxPromptTokensKey: 8]) { _ in
            let body = """
            {"model":"any","max_tokens":8,"messages":[{"role":"user","content":"The capital of France is"}]}
            """

            var openAIRequest = URLRequest(
                url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!
            )
            openAIRequest.httpMethod = "POST"
            openAIRequest.setValue("application/json", forHTTPHeaderField: "Content-Type")
            openAIRequest.httpBody = Data(body.utf8)
            openAIRequest.timeoutInterval = 120
            let (openAIData, openAIResponse) = try await URLSession.shared.data(for: openAIRequest)
            let openAIHTTP = try XCTUnwrap(openAIResponse as? HTTPURLResponse)
            let openAIText = String(decoding: openAIData, as: UTF8.self)
            print("🔎 [nemochonk dogfood] openai ceiling \(openAIHTTP.statusCode): \(openAIText)")
            XCTAssertEqual(openAIHTTP.statusCode, 400, "a prompt past the ceiling is a client error")
            let openAIJSON = try XCTUnwrap(
                JSONSerialization.jsonObject(with: openAIData) as? [String: Any]
            )
            let openAIError = try XCTUnwrap(openAIJSON["error"] as? [String: Any])
            XCTAssertEqual(openAIError["type"] as? String, "invalid_request_error")
            XCTAssertEqual(
                openAIError["code"] as? String, "context_length_exceeded",
                "the code is what a client classifies this by"
            )
            XCTAssertTrue(
                (openAIError["message"] as? String ?? "").contains("Prompt is too long"),
                openAIText
            )

            var anthropicRequest = URLRequest(
                url: URL(string: "http://127.0.0.1:\(port)/v1/messages")!
            )
            anthropicRequest.httpMethod = "POST"
            anthropicRequest.setValue("application/json", forHTTPHeaderField: "Content-Type")
            anthropicRequest.setValue("2023-06-01", forHTTPHeaderField: "anthropic-version")
            anthropicRequest.httpBody = Data(body.utf8)
            anthropicRequest.timeoutInterval = 120
            let (anthropicData, anthropicResponse) = try await URLSession.shared.data(
                for: anthropicRequest
            )
            let anthropicHTTP = try XCTUnwrap(anthropicResponse as? HTTPURLResponse)
            let anthropicText = String(decoding: anthropicData, as: UTF8.self)
            print("🔎 [nemochonk dogfood] anthropic ceiling \(anthropicHTTP.statusCode): \(anthropicText)")
            XCTAssertEqual(anthropicHTTP.statusCode, 400)
            let anthropicJSON = try XCTUnwrap(
                JSONSerialization.jsonObject(with: anthropicData) as? [String: Any]
            )
            XCTAssertEqual(anthropicJSON["type"] as? String, "error")
            let anthropicError = try XCTUnwrap(anthropicJSON["error"] as? [String: Any])
            XCTAssertEqual(anthropicError["type"] as? String, "invalid_request_error")
            XCTAssertTrue(
                (anthropicError["message"] as? String ?? "").contains("Prompt is too long"),
                anthropicText
            )
        }
    }
    // MARK: - Images over the wire

    /// A 56x56 solid-colour PNG, built by hand so the gate needs no fixture.
    private static func solidPNG(side: Int, r: UInt8, g: UInt8, b: UInt8) -> Data {
        var raw = Data()
        for _ in 0..<side {
            raw.append(0) // filter: none
            for _ in 0..<side { raw.append(r); raw.append(g); raw.append(b) }
        }
        func chunk(_ type: String, _ payload: Data) -> Data {
            var out = Data()
            var length = UInt32(payload.count).bigEndian
            withUnsafeBytes(of: &length) { out.append(contentsOf: $0) }
            let typeBytes = Data(type.utf8)
            out.append(typeBytes)
            out.append(payload)
            var crc = crc32(typeBytes + payload).bigEndian
            withUnsafeBytes(of: &crc) { out.append(contentsOf: $0) }
            return out
        }
        var png = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
        var ihdr = Data()
        for value in [UInt32(side), UInt32(side)] {
            var big = value.bigEndian
            withUnsafeBytes(of: &big) { ihdr.append(contentsOf: $0) }
        }
        ihdr.append(contentsOf: [8, 2, 0, 0, 0]) // 8-bit, RGB
        png.append(chunk("IHDR", ihdr))
        var zlib = Data([0x78, 0x01])
        var offset = 0
        let bytes = [UInt8](raw)
        while offset < bytes.count {
            let length = min(65535, bytes.count - offset)
            let final: UInt8 = offset + length >= bytes.count ? 1 : 0
            zlib.append(final)
            zlib.append(UInt8(length & 0xFF))
            zlib.append(UInt8((length >> 8) & 0xFF))
            let complement = ~UInt16(length)
            zlib.append(UInt8(complement & 0xFF))
            zlib.append(UInt8((complement >> 8) & 0xFF))
            zlib.append(contentsOf: bytes[offset..<(offset + length)])
            offset += length
        }
        var s1: UInt32 = 1, s2: UInt32 = 0
        for byte in bytes {
            s1 = (s1 + UInt32(byte)) % 65521
            s2 = (s2 + s1) % 65521
        }
        var adler = ((s2 << 16) | s1).bigEndian
        withUnsafeBytes(of: &adler) { zlib.append(contentsOf: $0) }
        png.append(chunk("IDAT", zlib))
        png.append(chunk("IEND", Data()))
        return png
    }

    private static func crc32(_ data: Data) -> UInt32 {
        var crc: UInt32 = 0xFFFFFFFF
        for byte in data {
            crc ^= UInt32(byte)
            for _ in 0..<8 {
                crc = (crc & 1) != 0 ? (crc >> 1) ^ 0xEDB88320 : crc >> 1
            }
        }
        return crc ^ 0xFFFFFFFF
    }

    /// One image turn over `/v1/chat/completions`: the prompt grows by the
    /// picture's whole span (6 tokens for a 2x2 grid) and the answer names the
    /// colour.
    ///
    /// OPT-IN: ~2 minutes (the tower runs on the first image turn).
    func testAnImageTurnAnswersOverTheOpenAIRoute() async throws {
        guard FileManager.default.fileExists(atPath: Self.optInMarker) else {
            throw XCTSkip("opt-in: touch \(Self.optInMarker) to run the real-checkpoint gate")
        }
        let port = TestServerPort.nemochonkVisionChatOpenAI
        let png = Self.solidPNG(side: 56, r: 255, g: 0, b: 0)
        let base64 = png.base64EncodedString()
        try await withServer(on: port) { _ in
            let question = "What colour is this image? Answer with one word."
            let plainBody: [String: Any] = [
                "model": "any", "max_tokens": 96,
                "messages": [["role": "user", "content": question]],
            ]
            let plain = try await postChat(port: port, body: plainBody)
            XCTAssertEqual(plain.status, 200)

            let picturedBody: [String: Any] = [
                "model": "any", "max_tokens": 96,
                "messages": [[
                    "role": "user",
                    "content": [
                        [
                            "type": "image_url",
                            "image_url": ["url": "data:image/png;base64,\(base64)"],
                        ],
                        ["type": "text", "text": question],
                    ],
                ]],
            ]
            let pictured = try await postChat(port: port, body: picturedBody)
            print(
                "🔎 [nemochonk vision wire] openai: plain \(plain.promptTokens) prompt tokens, "
                    + "pictured \(pictured.promptTokens), answer "
                    + "\(pictured.content.debugDescription)"
            )
            XCTAssertEqual(pictured.status, 200)
            // A 56x56 picture is a 2x2 grid: its span is 6 tokens
            // (`[IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]`). The text-only body
            // carries NO placeholder at all, so the delta is the whole span.
            XCTAssertEqual(
                pictured.promptTokens - plain.promptTokens, 6,
                "a 2x2 grid's span is 6 tokens: "
                    + "\(plain.promptTokens) -> \(pictured.promptTokens)"
            )
            let visible = (pictured.content + " " + pictured.reasoning).lowercased()
            XCTAssertTrue(
                visible.contains("red"),
                "the answer must name the colour: \(pictured.content.debugDescription)"
            )
        }
    }

    /// The same picture over `/v1/messages`: the Anthropic envelope's
    /// `input_tokens` grows by the same span, and the answer names the colour.
    ///
    /// OPT-IN: ~2 minutes.
    func testAnImageTurnAnswersOverTheAnthropicRoute() async throws {
        guard FileManager.default.fileExists(atPath: Self.optInMarker) else {
            throw XCTSkip("opt-in: touch \(Self.optInMarker) to run the real-checkpoint gate")
        }
        let port = TestServerPort.nemochonkVisionChatAnthropic
        let png = Self.solidPNG(side: 56, r: 255, g: 0, b: 0)
        let base64 = png.base64EncodedString()
        try await withServer(on: port) { _ in
            let question = "What colour is this image? Answer with one word."
            let plainBody: [String: Any] = [
                "model": "any", "max_tokens": 96,
                "messages": [["role": "user", "content": question]],
            ]
            let plain = try await postMessages(port: port, body: plainBody)
            XCTAssertEqual(plain.status, 200)

            let picturedBody: [String: Any] = [
                "model": "any", "max_tokens": 96,
                "messages": [[
                    "role": "user",
                    "content": [
                        [
                            "type": "image",
                            "source": [
                                "type": "base64", "media_type": "image/png", "data": base64,
                            ],
                        ],
                        ["type": "text", "text": question],
                    ],
                ]],
            ]
            let pictured = try await postMessages(port: port, body: picturedBody)
            print(
                "🔎 [nemochonk vision wire] anthropic: plain \(plain.promptTokens) input tokens, "
                    + "pictured \(pictured.promptTokens), answer "
                    + "\(pictured.content.debugDescription)"
            )
            XCTAssertEqual(pictured.status, 200)
            XCTAssertEqual(
                pictured.promptTokens - plain.promptTokens, 6,
                "a 2x2 grid's span is 6 tokens: "
                    + "\(plain.promptTokens) -> \(pictured.promptTokens)"
            )
            let visible = (pictured.content + " " + pictured.reasoning).lowercased()
            XCTAssertTrue(
                visible.contains("red"),
                "the answer must name the colour: \(pictured.content.debugDescription)"
            )
        }
    }

    // MARK: - The Anthropic route

    private struct MessagesReply {
        let status: Int
        let promptTokens: Int
        let completionTokens: Int
        let content: String
        let reasoning: String
        let stopReason: String?
    }

    private func postMessages(
        port: Int, body: [String: Any], timeout: TimeInterval = 1800
    ) async throws -> MessagesReply {
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/messages")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("2023-06-01", forHTTPHeaderField: "anthropic-version")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        request.timeoutInterval = timeout
        let (data, response) = try await URLSession.shared.data(for: request)
        let http = try XCTUnwrap(response as? HTTPURLResponse)
        let json = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any],
            "the messages route answered something other than a JSON object: "
                + String(decoding: data, as: UTF8.self)
        )
        let blocks = json["content"] as? [[String: Any]] ?? []
        var content = ""
        var reasoning = ""
        for block in blocks {
            switch block["type"] as? String {
            case "text": content += block["text"] as? String ?? ""
            case "thinking": reasoning += block["thinking"] as? String ?? ""
            default: break
            }
        }
        let usage = json["usage"] as? [String: Any] ?? [:]
        return MessagesReply(
            status: http.statusCode,
            promptTokens: usage["input_tokens"] as? Int ?? -1,
            completionTokens: usage["output_tokens"] as? Int ?? -1,
            content: content,
            reasoning: reasoning,
            stopReason: json["stop_reason"] as? String
        )
    }

    // MARK: - Stop handling

    /// A client's stop sequence ends the turn and the wire says so.
    ///
    /// The prompt is the one the resumed-session gate measured: "Name three
    /// primary colours." answers "Red, yellow, and blue." A stop on "yellow"
    /// must cut the answer there, and the two protocols name the reason
    /// differently: OpenAI maps it to `stop`, Anthropic to `stop_sequence`.
    ///
    /// OPT-IN: ~1 minute (one turn).
    func testAStopSequenceEndsTheTurnOnBothProtocols() async throws {
        guard FileManager.default.fileExists(atPath: Self.optInMarker) else {
            throw XCTSkip("opt-in: touch \(Self.optInMarker) to run the real-checkpoint gate")
        }
        let port = TestServerPort.nemochonkStopSequence
        try await withServer(on: port) { _ in
            let question = "Name three primary colours."
            let stop = "yellow"

            let openAIBody: [String: Any] = [
                "model": "any", "max_tokens": 128, "stop": [stop],
                "messages": [["role": "user", "content": question]],
            ]
            let openAI = try await postChat(port: port, body: openAIBody)
            print(
                "🔎 [nemochonk dogfood] openai stop: finish=\(openAI.finishReason ?? "nil"), "
                    + "\(openAI.completionTokens) token(s), answer "
                    + "\(openAI.content.debugDescription)"
            )
            XCTAssertEqual(openAI.status, 200)
            XCTAssertEqual(openAI.finishReason, "stop", "a stop sequence maps to OpenAI's stop")
            // The stop matched inside the REASONING channel (this checkpoint
            // always opens one, and its reasoning discusses the colours), so the
            // visible answer is empty -- which is the honest report, not a
            // failure. What the gate asserts is the structural fact: the turn
            // ended EARLY, and the stop string is gone from everything returned.
            XCTAssertLessThan(
                openAI.completionTokens, 128,
                "the stop sequence must end the turn before its budget"
            )
            XCTAssertGreaterThan(openAI.completionTokens, 0, "the turn must have generated something")
            XCTAssertFalse(
                (openAI.content + openAI.reasoning).contains(stop),
                "the stop sequence must not appear in what was returned: "
                    + "\(openAI.content.debugDescription) / \(openAI.reasoning.debugDescription)"
            )

            let anthropicBody: [String: Any] = [
                "model": "any", "max_tokens": 128, "stop_sequences": [stop],
                "messages": [["role": "user", "content": question]],
            ]
            let anthropic = try await postMessages(port: port, body: anthropicBody)
            print(
                "🔎 [nemochonk dogfood] anthropic stop: stop=\(anthropic.stopReason ?? "nil"), "
                    + "\(anthropic.completionTokens) token(s), answer "
                    + "\(anthropic.content.debugDescription)"
            )
            XCTAssertEqual(anthropic.status, 200)
            XCTAssertEqual(
                anthropic.stopReason, "stop_sequence",
                "a stop sequence maps to Anthropic's stop_sequence"
            )
            XCTAssertLessThan(
                anthropic.completionTokens, 128,
                "the stop sequence must end the turn before its budget"
            )
            XCTAssertGreaterThan(anthropic.completionTokens, 0, "the turn must have generated something")
            XCTAssertFalse(
                (anthropic.content + anthropic.reasoning).contains(stop),
                "the stop sequence must not appear in what was returned: "
                    + "\(anthropic.content.debugDescription) / \(anthropic.reasoning.debugDescription)"
            )
        }
    }

    // MARK: - Queue behaviour

    /// A request that arrives while a real NemoChonk turn holds the engine
    /// queues, then answers **408** naming the generation queue, and the turn
    /// it waited behind is unharmed.
    ///
    /// The queue is family-neutral, so what this adds is the composition: a
    /// NemoChonk turn is long enough (a 128-token budget is ~20 s on the device
    /// graph) that a one-second queue budget always expires while it is still
    /// generating, and the winner must still answer 200 afterwards.
    ///
    /// OPT-IN: ~1 minute (one 128-token turn plus a one-second wait).
    func testARequestQueuedBehindARealNemoChonkTurnAnswers408() async throws {
        guard FileManager.default.fileExists(atPath: Self.optInMarker) else {
            throw XCTSkip("opt-in: touch \(Self.optInMarker) to run the real-checkpoint gate")
        }
        let port = TestServerPort.nemochonkQueueTimeout
        let queueWaitSeconds = 1.0
        try await withServer(
            on: port, settings: [ServerController.queueTimeoutKey: queueWaitSeconds]
        ) { _ in
            let winnerBody: [String: Any] = [
                "model": "any", "max_tokens": 128,
                "messages": [["role": "user", "content": "Name three primary colours."]],
            ]
            async let winner = postChat(port: port, body: winnerBody)

            // Wait for the winner to reach the engine slot. `isActive` counts an
            // outstanding claim as busy, so this can return before the first
            // token -- which is exactly the window a second request queues in.
            let deadline = Date().addingTimeInterval(30)
            var held = false
            while Date() < deadline {
                if await CompletionEngine.shared.isActive { held = true; break }
                try? await Task.sleep(nanoseconds: 20_000_000)
            }
            XCTAssertTrue(held, "the winner must reach the engine slot before a second request queues")

            let queuedBody: [String: Any] = [
                "model": "any", "max_tokens": 8,
                "messages": [["role": "user", "content": "The capital of France is"]],
            ]
            let startedAt = CFAbsoluteTimeGetCurrent()
            let queued = try await postChat(port: port, body: queuedBody)
            let waited = CFAbsoluteTimeGetCurrent() - startedAt
            print(
                "🔎 [nemochonk queue] queued request answered \(queued.status) after "
                    + String(format: "%.2f s", waited)
            )
            XCTAssertGreaterThanOrEqual(
                waited, queueWaitSeconds * 0.9,
                "the request must spend its queue budget waiting, not be refused on arrival"
            )
            XCTAssertEqual(queued.status, 408, "a request that waited out its budget is a timeout")
            XCTAssertTrue(
                queued.rawBody.contains("request_timeout"),
                "the wire type is what a client classifies this by: \(queued.rawBody)"
            )
            XCTAssertTrue(
                queued.rawBody.contains("generation queue"),
                "a request that waited behind ANOTHER REQUEST must be told so: \(queued.rawBody)"
            )
            XCTAssertFalse(
                queued.rawBody.contains("DynaMoE app"),
                "and must NOT be told an in-app generation blocked it: \(queued.rawBody)"
            )

            // The winner is unharmed and still answers.
            let answer = try await winner
            print(
                "🔎 [nemochonk queue] winner answered \(answer.status), "
                    + "\(answer.completionTokens) token(s), answer "
                    + "\(answer.content.debugDescription)"
            )
            XCTAssertEqual(answer.status, 200, "the turn that won the slot must still answer")
            XCTAssertGreaterThan(answer.completionTokens, 0)
            let depth = await ServerController.shared.pendingQueueDepth()
            XCTAssertEqual(depth, 0, "both requests have drained, so the queue must be empty")
        }
    }

}
