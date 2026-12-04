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

    /// The shared fixture: the checkpoint in the shared engine plus a real
    /// server on this suite's own port, with the queue budget this suite needs.
    /// `restore()` puts every default back and drops the checkpoint.
    private func makeFixture() async throws -> Inkling2ServerFixture {
        try await inkling2StartServerFixture(
            port: Self.port,
            settings: [ServerController.queueTimeoutKey: Self.queueWaitSeconds]
        )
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

    /// `prompt` is spliced into the JSON verbatim, so it may not contain a
    /// quote -- every caller here sends one plain sentence.
    private func postChat(
        stream: Bool,
        maxTokens: Int = 8,
        prompt: String = "The capital of France is"
    ) async throws -> (status: Int, contentType: String, body: String, seconds: Double) {
        let body = """
        {"model":"any","max_tokens":\(maxTokens)\(stream ? ",\"stream\":true" : ""),"messages":[{"role":"user","content":"\(prompt)"}]}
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

    // MARK: A request queued behind a SERVER turn

    // The two cases above hold the slot with an IN-APP turn, which is why they
    // see `.timedOutBehindInAppTurn` and a message naming the DynaMoE app. The
    // other half of `SlotWaitOutcome` — a request that waited behind an actual
    // SERVER turn — has never been observed: it needs a real turn the ROUTE
    // started to be holding the slot when a second request arrives, and the only
    // way to get one is to send it. That measurement is what these two cases
    // are, and the discriminator is the message: the queue distinguishes the
    // two waits precisely so a client debugging a 408 learns which one it hit.

    /// What one `winner then queued` probe observed.
    private struct ServerQueuedProbe {
        /// The turn the SERVER owns — the request the queue exists to run.
        let winner: (status: Int, contentType: String, body: String, seconds: Double)
        /// The request that queued behind it and spent its budget waiting.
        let queued: (status: Int, contentType: String, body: String, seconds: Double)
        /// Queue depth sampled with the queued request already counted and the
        /// winner still generating.
        let depthWhileQueued: Int
    }

    /// Sends a real server turn, waits until it holds the engine's slot, then
    /// sends the request under test at it.
    ///
    /// The winner's budget is deliberately tiny: what keeps it long-lived is its
    /// PREFILL (printed below), so the case pays one prefill rather than one full
    /// answer, and the queued request's one-second budget expires comfortably
    /// inside it. Both halves are asserted rather than assumed — a winner that
    /// finished early would leave the second request to be SERVED, which shows up
    /// as a different answer instead of as a quiet pass.
    private func queueBehindAServerTurn(stream: Bool) async throws -> ServerQueuedProbe {
        async let winner = postChat(stream: false)
        let held = await waitForTheEngineSlotToBeHeld()
        XCTAssertTrue(
            held,
            "the server's own turn has to reach the engine slot before a second request can queue behind it"
        )
        let queued = try await postChat(stream: stream)
        let depthWhileQueued = await ServerController.shared.pendingQueueDepth()
        let winnerResponse = try await winner
        return ServerQueuedProbe(
            winner: winnerResponse, queued: queued, depthWhileQueued: depthWhileQueued
        )
    }

    /// Polls until SOME generation holds the engine's slot.
    ///
    /// `isActive` counts an outstanding claim as busy, not only a running turn,
    /// so this can return a few hundred milliseconds before the winner's first
    /// token — which is exactly the window a second request has to queue in.
    private func waitForTheEngineSlotToBeHeld(seconds: Double = 30) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if await CompletionEngine.shared.isActive { return true }
            try? await Task.sleep(nanoseconds: 20_000_000)
        }
        return false
    }

    /// Stops the server (which cancels the turn it owns), waits for the engine
    /// slot back, then restores the fixture.
    ///
    /// The wait is load-bearing rather than tidy: `restore()` unconfigures the
    /// engine, and a turn still running against shard buffers that were just
    /// unmapped is a SIGSEGV far from here, not a test failure.
    private func tearDownAServerTurn(_ fixture: Inkling2ServerFixture) async {
        await ServerController.shared.stop()
        let idle = await CompletionEngine.shared.awaitIdle(boundedBy: 120)
        XCTAssertTrue(idle, "the server's own turn must give the single-flight slot back")
        await fixture.restore()
    }

    /// A request queued behind a real SERVER turn answers **408** with the
    /// QUEUE's message, not the in-app one, and the turn it waited behind is
    /// unharmed.
    ///
    /// Four things here are new coverage rather than a restatement of the cases
    /// above: the winner ANSWERS (slice 88's holder was an in-app turn it
    /// cancelled, so "the request that won still works" was never observed); the
    /// message names the generation queue and does NOT name the app, which is the
    /// whole reason `SlotWaitOutcome` has two timeout cases; the queue depth
    /// proves the timed-out request was counted and then left; and a request
    /// arriving AFTER a mid-chain timeout is still served, which is the invariant
    /// a timed-out middle turn could break — its chain element has to resolve for
    /// its successor.
    func testARequestQueuedBehindARealServerTurnAnswers408NamingTheQueue() async throws {
        let fixture = try await makeFixture()
        do {
            let probe = try await queueBehindAServerTurn(stream: false)
            print(
                "🔎 [inkling2 queue] server turn won in "
                    + String(format: "%.2f s", probe.winner.seconds) + ", the request queued behind it answered "
                    + "\(probe.queued.status) after "
                    + String(format: "%.2f s", probe.queued.seconds) + ": \(probe.queued.body)"
            )

            // The winner: a SERVER turn, completed, and it outlasted the other
            // request's budget -- otherwise nothing actually queued.
            XCTAssertEqual(probe.winner.status, 200, probe.winner.body)
            let winnerJSON = try XCTUnwrap(
                JSONSerialization.jsonObject(with: Data(probe.winner.body.utf8)) as? [String: Any]
            )
            XCTAssertNotNil(
                (winnerJSON["usage"] as? [String: Any])?["total_tokens"],
                "the turn that won the slot must be a completed chat reply: \(probe.winner.body)"
            )
            XCTAssertGreaterThan(
                probe.winner.seconds, Self.queueWaitSeconds,
                "the winner must still be generating when the other request's budget expires, or nothing queued"
            )

            // The request that waited.
            XCTAssertGreaterThanOrEqual(
                probe.queued.seconds, Self.queueWaitSeconds * 0.9,
                "the request must spend its queue budget waiting, not be refused on arrival"
            )
            XCTAssertEqual(probe.queued.status, 408, "a request that waited out its budget is a timeout")
            let json = try XCTUnwrap(
                JSONSerialization.jsonObject(with: Data(probe.queued.body.utf8)) as? [String: Any]
            )
            let error = try XCTUnwrap(json["error"] as? [String: Any])
            XCTAssertEqual(error["type"] as? String, "request_timeout")
            let message = try XCTUnwrap(error["message"] as? String)
            XCTAssertTrue(
                message.contains("generation queue"),
                "a request that waited behind ANOTHER REQUEST must be told so: \(message)"
            )
            XCTAssertFalse(
                message.contains("DynaMoE app"),
                "and must NOT be told an in-app generation blocked it, which is the other timeout's message: \(message)"
            )
            XCTAssertTrue(message.contains("timed out"), message)

            XCTAssertEqual(
                probe.depthWhileQueued, 1,
                "the timed-out request must have been COUNTED in the queue and then left it, leaving only the winner in flight"
            )

            // The row records the same condition, and nothing is billed as queue
            // wait because no turn ever claimed the slot.
            let row = try await waitForRow(in: fixture.logStore) { $0.httpStatus == 408 }
            let logged = try XCTUnwrap(row, "a refused request is still a logged request")
            XCTAssertTrue(logged.isError)
            XCTAssertNil(logged.queueWaitMs, "no turn ran, so no queue wait may be billed")

            // The winner's own row splits queue wait from generation time,
            // which is what `onSlotOpened` exists for: a turn that reached the
            // slot immediately waited microseconds for it, so its row must not
            // bill the answer as queue wait. `ServerRequestLogLogicTests` pins
            // the box's stamping; no case has observed it on a real turn.
            let winnerRow = try await waitForRow(in: fixture.logStore) { $0.httpStatus == 200 }
            let loggedWinner = try XCTUnwrap(winnerRow, "the turn that ran is logged too")
            let queueMs = try XCTUnwrap(
                loggedWinner.queueWaitMs,
                "a turn that reached the slot has a queue wait, however small"
            )
            print(
                "🔎 [inkling2 queue] winner row: queue wait "
                    + String(format: "%.1f ms", queueMs) + " of "
                    + String(format: "%.1f ms", loggedWinner.durationMs)
            )
            XCTAssertLessThan(
                queueMs, loggedWinner.durationMs,
                "queue wait is the wait FOR the slot, not the turn that ran on it"
            )

            // The chain survives a mid-chain timeout.
            let after = try await postChat(stream: false)
            print(
                "🔎 [inkling2 queue] the request after the timed-out one answered "
                    + "\(after.status) in " + String(format: "%.2f s", after.seconds)
            )
            XCTAssertEqual(
                after.status, 200,
                "a timed-out turn contributes no work, so its successor must still be served: \(after.body)"
            )
            let finalDepth = await ServerController.shared.pendingQueueDepth()
            XCTAssertEqual(finalDepth, 0, "both turns have drained, so the queue must be empty")
        } catch {
            await tearDownAServerTurn(fixture)
            throw error
        }
        await tearDownAServerTurn(fixture)
    }

    /// The same wait on the streaming route, where it cannot be a status code:
    /// the route answers `200 text/event-stream` before the turn is queued, so
    /// the refusal travels as an error frame carrying the QUEUE's message.
    func testThatSameQueueOnTheStreamingRouteIsAnErrorFrameNamingTheQueue() async throws {
        let fixture = try await makeFixture()
        do {
            let probe = try await queueBehindAServerTurn(stream: true)
            print(
                "🔎 [inkling2 queue] streaming request behind a server turn: "
                    + "\(probe.queued.status) after "
                    + String(format: "%.2f s", probe.queued.seconds) + ": \(probe.queued.body)"
            )
            XCTAssertEqual(probe.winner.status, 200, probe.winner.body)
            XCTAssertEqual(
                probe.queued.status, 200,
                "the stream route commits to 200 before the turn is queued"
            )
            XCTAssertTrue(probe.queued.contentType.contains("text/event-stream"), probe.queued.contentType)
            XCTAssertGreaterThanOrEqual(
                probe.queued.seconds, Self.queueWaitSeconds * 0.9,
                "the streaming request must wait too, not fail fast"
            )
            XCTAssertTrue(probe.queued.body.contains("\"type\":\"request_timeout\""), probe.queued.body)
            XCTAssertTrue(
                probe.queued.body.contains("generation queue"),
                "the frame must carry the queue's message: \(probe.queued.body)"
            )
            XCTAssertFalse(
                probe.queued.body.contains("DynaMoE app"),
                "and not the in-app one: \(probe.queued.body)"
            )
            XCTAssertTrue(probe.queued.body.contains("[DONE]"), "the stream must still terminate")
            XCTAssertFalse(
                probe.queued.body.contains("chat.completion.chunk"),
                "a request that never got the slot must emit no choice frames: \(probe.queued.body)"
            )
            XCTAssertEqual(
                probe.depthWhileQueued, 1,
                "the timed-out request must have been counted in the queue beside the winner, then left it"
            )

            let row = try await waitForRow(in: fixture.logStore) {
                $0.wasStreaming && $0.isError
            }
            let logged = try XCTUnwrap(row)
            XCTAssertEqual(logged.httpStatus, 200)
            XCTAssertEqual(logged.streamTermination, .errorFrame)
            XCTAssertNil(logged.queueWaitMs, "no turn ran, so no queue wait may be billed")
        } catch {
            await tearDownAServerTurn(fixture)
            throw error
        }
        await tearDownAServerTurn(fixture)
    }

    /// What an IDLE queue costs a request that never had to wait for anything.
    ///
    /// The witness above measured 33.4 ms of `queueWaitMs` on a turn that found
    /// the slot free, which is either the poll cadence showing through or the
    /// route's own arrival cost. Three sequential requests tell the two apart:
    /// a fixed cost stays put, a poll shows up as a bounded spread and would be
    /// paid by every request this server ever serves.
    func testAnIdleQueueBarelyDelaysARequest() async throws {
        let fixture = try await makeFixture()
        do {
            var waits: [Double] = []
            for index in 0..<3 {
                let response = try await postChat(stream: false)
                XCTAssertEqual(response.status, 200, response.body)
                let row = try await waitForRow(in: fixture.logStore) { $0.httpStatus == 200 && $0.queueWaitMs != nil }
                let logged = try XCTUnwrap(row)
                if let wait = logged.queueWaitMs {
                    waits.append(wait)
                    print(
                        "🔎 [inkling2 queue] idle request \(index + 1): queue wait "
                            + String(format: "%.1f ms", wait) + " of "
                            + String(format: "%.1f ms", logged.durationMs)
                    )
                }
            }
            XCTAssertEqual(waits.count, 3, "all three requests reached the slot and were logged")
            // The bound is what makes this a regression gate rather than a
            // measurement. Before the queue's chain element became a
            // synchronously-readable drain, every one of these read 33.5-34.2 ms
            // -- one poll interval charged to a request that never waited --
            // which is 7.5% of a prefix-resumed turn's 443 ms.
            for wait in waits {
                XCTAssertLessThan(
                    wait, 20,
                    "an IDLE queue must not charge a request a poll interval of queue wait"
                )
            }
        } catch {
            await tearDownAServerTurn(fixture)
            throw error
        }
        await tearDownAServerTurn(fixture)
    }

    /// The store appends on a background queue, so a row assertion polls.
    private func waitForRow(
        in store: ServerRequestLogStore,
        matching predicate: @escaping (ServerRequestLog) -> Bool
    ) async throws -> ServerRequestLog? {
        try await inkling2WaitForLoggedRow(in: store, matching: predicate)
    }
}
