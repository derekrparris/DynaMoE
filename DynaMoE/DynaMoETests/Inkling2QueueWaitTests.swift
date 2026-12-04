//
//  Inkling2QueueWaitTests.swift
//  DynaMoE
//
//  Phase 9 item 2's third dimension: a request that has to WAIT for a busy
//  engine, observed over the wire instead of through an injected probe.
//
//  `ServerQueueLogicTests` has twenty-four cases for `TurnExecutionQueue`, and
//  every one of them hands the queue a `slotProbe:` closure the test flips by
//  hand. That is the right way to test the FIFO, and it means the shipped
//  behaviour "a request arriving while the app is generating waits, then
//  answers 408 `request_timeout` instead of 503" has never been observed end to
//  end: the queue's own wiring of `slotProbe` to `CompletionEngine.shared.isActive`,
//  the routes' `queueWaitTimeout` wiring and the two error SHAPES (a status code
//  on the non-streaming route, an error frame inside a 200 on the streaming one)
//  were each covered by construction rather than by observation.
//
//  So this file holds a REAL engine slot with a REAL Inkling 2 turn -- launched
//  the way the chat UI launches one, straight through
//  `CompletionEngine.launchTurn` -- and then sends real HTTP requests at it with
//  the queue timeout lowered to one second. Each case asserts three things the
//  unit tests cannot: the wait actually lasted about as long as the budget
//  (`elapsed`), the answer is the timeout the queue promises rather than the
//  503 this path used to return immediately, and the message names which of the
//  two things it waited on so a client debugging a 408 knows.
//

import HTTPTypes
import Metal
import XCTest
@testable import DynaMoE

/// A request that queues behind a generation the app started, on both
/// transports.
///
/// MainActor-isolated like the app target (`SWIFT_DEFAULT_ACTOR_ISOLATION =
/// MainActor`): everything here calls the engine's own isolation.
@MainActor
final class Inkling2QueueWaitTests: XCTestCase {

    // MARK: Fixture

    /// A port of its own, so a developer's app on 8787 or a leftover socket
    /// from another suite cannot decide this case's answer.
    private static let port = 8797

    /// One second: long enough that the wait is measurably a wait, short enough
    /// that a queued request costs the suite a second rather than two minutes.
    /// It must be stored as a `Double`, because `resolvedQueueWaitTimeout` reads
    /// the default as one — an `Int` there decodes as nil and silently restores
    /// the 120-second default.
    private static let queueWaitSeconds = 1.0

    /// The checkpoint installed in the shared engine, plus everything this
    /// suite changes and must put back.
    private struct Fixture {
        let loaded: (
            engine: DynaMoeEngine,
            directory: URL,
            tokenizer: DynaMoeTokenizer,
            config: Inkling2Config,
            modelConfig: ModelConfig
        )
        let savedDefaults: [(key: String, value: Any?)]
        let logStore: ServerRequestLogStore

        /// Stops the server, restores every default, gives the shared engine its
        /// empty state and keeps the shard mappings alive until the very end (an
        /// engine that deallocates unmaps the `bytesNoCopy` buffers out from
        /// under the runtime, which surfaces as a SIGSEGV far from here).
        func restore() async {
            await ServerController.shared.stop()
            let defaults = UserDefaults.standard
            for (key, value) in savedDefaults {
                if let value { defaults.set(value, forKey: key) }
                else { defaults.removeObject(forKey: key) }
            }
            ServerRequestLogRecorder.shared.useOverrideStore(nil)
            inkling2UnconfigureAppOrderEngine()
            withExtendedLifetime(loaded) {}
        }
    }

    private func makeFixture() async throws -> Fixture {
        let loaded = try inkling2ConfigureAppOrderEngine()
        let defaults = UserDefaults.standard
        let saved = [
            ServerController.enabledKey,
            ServerController.portKey,
            ServerController.apiKeyKey,
            ServerController.queueTimeoutKey
        ].map { (key: $0, value: defaults.object(forKey: $0)) }
        // The suite sends unauthenticated requests, so a key saved on the
        // developer's machine must not turn every expectation into a 401.
        defaults.set(true, forKey: ServerController.enabledKey)
        defaults.set(Self.port, forKey: ServerController.portKey)
        defaults.removeObject(forKey: ServerController.apiKeyKey)
        defaults.set(Self.queueWaitSeconds, forKey: ServerController.queueTimeoutKey)
        // Rows go to an in-memory store: this suite must never write to the
        // developer's real request log.
        let logStore = ServerRequestLogStore.inMemory()
        ServerRequestLogRecorder.shared.useOverrideStore(logStore)

        if ServerController.shared.isRunning { await ServerController.shared.stop() }
        ServerController.shared.start()

        let deadline = Date().addingTimeInterval(20)
        while Date() < deadline {
            if let (_, response) = try? await URLSession.shared.data(
                from: URL(string: "http://127.0.0.1:\(Self.port)/health")!
            ), (response as? HTTPURLResponse)?.statusCode == 200 {
                return Fixture(loaded: loaded, savedDefaults: saved, logStore: logStore)
            }
            try await Task.sleep(nanoseconds: 100_000_000)
        }
        await ServerController.shared.stop()
        inkling2UnconfigureAppOrderEngine()
        throw XCTSkip("the local server never answered /health on port \(Self.port)")
    }

    // MARK: Holding the slot the way the chat UI does

    /// Launches a real turn straight through the engine, exactly as
    /// `ContentView.startAutoregressiveGeneration` does, and hands back the
    /// handle so the case can stop it.
    ///
    /// The prompt is a counting task with a four-figure budget, so the turn
    /// cannot end on its own during the couple of seconds these cases take: the
    /// claim under test is about a BUSY engine, and a turn that finished early
    /// would prove nothing while looking like a passing run.
    private func holdTheSlot(tokenizer: DynaMoeTokenizer) throws -> CompletionLaunch {
        let rendered = try Inkling2Prompt().render(
            turns: [.user([.text("List the integers from 1 to 5000, one per line, with no other text:")])],
            effort: 0
        )
        let ids = try tokenizer.encode(text: rendered)
        let request = CompletionTurnRequest(
            promptTokenIds: ids,
            formattedPrompt: rendered,
            sessionId: nil,
            sampling: TurnSampling(
                temperature: 0, topP: 1, minP: 0, topK: 1,
                repetitionPenalty: 1, maxTokens: 1024
            ),
            memory: TurnMemorySettings(
                executionMode: .residentRAM, budgetMode: .unrestricted, kvPrecision: .fp32
            ),
            agentToolsEnabled: false,
            thinkingEnabled: false
        )
        let launch = try CompletionEngine.shared.launchTurn(request)
        XCTAssertTrue(
            CompletionEngine.shared.isActive,
            "a launched turn must occupy the single-flight slot every request has to wait for"
        )
        return launch
    }

    /// Stops a held turn and waits for the slot back, so a failure in the middle
    /// of a case cannot leave the next one queueing behind a ghost.
    private func release(_ launch: CompletionLaunch) async {
        launch.handle.cancel()
        _ = await launch.handle.task.result
        let idle = await CompletionEngine.shared.awaitIdle(boundedBy: 60)
        XCTAssertTrue(idle, "the stopped turn must give the single-flight slot back")
    }

    // MARK: The requests

    private func postChat(stream: Bool) async throws -> (status: Int, contentType: String, body: String, seconds: Double) {
        let body = """
        {"model":"any","max_tokens":8\(stream ? ",\"stream\":true" : ""),"messages":[{"role":"user","content":"The capital of France is"}]}
        """
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(Self.port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = Data(body.utf8)
        request.timeoutInterval = 120
        let startedAt = CFAbsoluteTimeGetCurrent()
        let (data, response) = try await URLSession.shared.data(for: request)
        let seconds = CFAbsoluteTimeGetCurrent() - startedAt
        let http = try XCTUnwrap(response as? HTTPURLResponse)
        return (
            http.statusCode,
            http.value(forHTTPHeaderField: "Content-Type") ?? "",
            String(decoding: data, as: UTF8.self),
            seconds
        )
    }

    // MARK: Cases

    // Neither case needs a watchdog, unlike slice 87's cancellation case: the
    // queue's deadline answers the request in one second whatever the held turn
    // is doing, so the only stopping these cases need is the teardown `release`
    // performs on every path.

    /// A request that arrives while the app is generating queues, then answers
    /// **408** rather than the 503 this path used to return before it waited.
    ///
    /// Three assertions, each of which fails differently: the elapsed time
    /// proves the request really waited out its budget instead of being refused
    /// on arrival; the status and `type` prove the wire carries the timeout a
    /// client can act on; and the message proves the CLIENT can tell which of
    /// the two things it waited on (a queue of requests, or a generation running
    /// in the app), which is the whole reason the queue distinguishes them.
    func testARequestQueuedBehindARealInAppGenerationAnswers408() async throws {
        let fixture = try await makeFixture()
        let launch = try holdTheSlot(tokenizer: fixture.loaded.tokenizer)
        do {
            let response = try await postChat(stream: false)
            print(
                "🔎 [inkling2 queue] non-streaming \(response.status) after "
                    + String(format: "%.2f s", response.seconds) + ": \(response.body)"
            )
            XCTAssertGreaterThanOrEqual(
                response.seconds, Self.queueWaitSeconds * 0.9,
                "the request must spend its queue budget waiting, not be refused on arrival"
            )
            XCTAssertEqual(response.status, 408, "a request that waited out its budget is a timeout")
            let json = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(response.body.utf8)) as? [String: Any])
            let error = try XCTUnwrap(json["error"] as? [String: Any])
            XCTAssertEqual(error["type"] as? String, "request_timeout")
            let message = try XCTUnwrap(error["message"] as? String)
            XCTAssertTrue(
                message.contains("DynaMoE app"),
                "the message must name the in-app generation, not a queue of other requests: \(message)"
            )
            XCTAssertTrue(message.contains("timed out"), message)

            // The row records the same condition, and nothing was billed as
            // queue wait because no turn ever claimed the slot.
            let row = try await waitForRow(in: fixture.logStore) { $0.path == "/v1/chat/completions" }
            let logged = try XCTUnwrap(row, "a refused request is still a logged request")
            XCTAssertEqual(logged.httpStatus, 408)
            XCTAssertTrue(logged.isError)
            XCTAssertNil(logged.queueWaitMs, "no turn ran, so no queue wait may be billed")
        } catch {
            await release(launch)
            await fixture.restore()
            throw error
        }
        await release(launch)
        await fixture.restore()
    }

    /// The same wait on the streaming route, where it cannot be a status code:
    /// the route answers `200 text/event-stream` before the turn is planned, so
    /// the refusal travels as an error frame and a terminal marker.
    ///
    /// This is the shape slice 80 recorded for a streamed content refusal; a
    /// case that asserted only "200 and some text" could not tell a request that
    /// waited and timed out from one the server served.
    func testThatSameWaitOnTheStreamingRouteIsAnErrorFrameInsideA200() async throws {
        let fixture = try await makeFixture()
        let launch = try holdTheSlot(tokenizer: fixture.loaded.tokenizer)
        do {
            let response = try await postChat(stream: true)
            print(
                "🔎 [inkling2 queue] streaming \(response.status) after "
                    + String(format: "%.2f s", response.seconds) + ": \(response.body)"
            )
            XCTAssertEqual(response.status, 200, "the stream route commits to 200 before the turn is queued")
            XCTAssertTrue(response.contentType.contains("text/event-stream"), response.contentType)
            XCTAssertGreaterThanOrEqual(
                response.seconds, Self.queueWaitSeconds * 0.9,
                "the streaming request must wait too, not fail fast"
            )
            XCTAssertTrue(response.body.contains("\"type\":\"request_timeout\""), response.body)
            XCTAssertTrue(
                response.body.contains("DynaMoE app"),
                "the frame must carry the same message the non-streaming route sends"
            )
            XCTAssertTrue(response.body.contains("[DONE]"), "the stream must still terminate")
            XCTAssertFalse(
                response.body.contains("chat.completion.chunk"),
                "a request that never got the slot must emit no choice frames: \(response.body)"
            )

            // The row carries the WIRE status, which this route committed to
            // before the turn was queued, and says the stream ended on an error
            // frame -- the pair is how the dashboard tells this apart from a
            // turn that ran.
            let row = try await waitForRow(in: fixture.logStore) { $0.path == "/v1/chat/completions" }
            let logged = try XCTUnwrap(row)
            XCTAssertEqual(logged.httpStatus, 200)
            XCTAssertTrue(logged.wasStreaming)
            XCTAssertEqual(logged.streamTermination, .errorFrame)
            XCTAssertTrue(logged.isError, "an error frame inside a 200 is still an error row")
            XCTAssertNil(logged.queueWaitMs, "no turn ran, so no queue wait may be billed")
        } catch {
            await release(launch)
            await fixture.restore()
            throw error
        }
        await release(launch)
        await fixture.restore()
    }

    /// The store appends on a background queue, so a row assertion polls.
    private func waitForRow(
        in store: ServerRequestLogStore,
        matching predicate: @escaping (ServerRequestLog) -> Bool
    ) async throws -> ServerRequestLog? {
        let deadline = Date().addingTimeInterval(5)
        while Date() < deadline {
            let rows = await store.fetch(limit: 50)
            if let hit = rows.first(where: predicate) { return hit }
            try await Task.sleep(nanoseconds: 50_000_000)
        }
        return nil
    }
}
