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
//  Slice 93 finished the shapes that were still unwitnessed, and each one needs
//  a regime the default fixture cannot produce: TWO entries in the FIFO at once
//  (every earlier case enqueued one, including the case behind a server turn),
//  `stop()` arriving while a request is QUEUED (nothing had ever cancelled a
//  turn that had not started), a STREAMED turn's own `queueWaitMs` (stamped
//  through `streamTurn`'s hook rather than `perform`'s), and a budget LONGER
//  than the queue's five-second heartbeat (a one-second budget can never see
//  the keep-alive fire).
//
//  Slice 94 then took the same shutdown to the other side of the slot, where a
//  stream is already carrying tokens. That one needs what no earlier fixture
//  had: a body read INCREMENTALLY, because a buffered response cannot say
//  whether the turn had spoken before the stop, and "cancelled while RUNNING" is
//  the whole claim. Its drain therefore runs on its own task, so the case can
//  stop the server from a different one.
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
    private static let port = TestServerPort.inkling2QueueWait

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
        try await makeFixture(queueSeconds: Self.queueWaitSeconds)
    }

    /// The same fixture with a budget of the caller's choosing. The one-second
    /// default is what keeps the other cases cheap; a budget LONGER than the
    /// queue's own five-second heartbeat interval is the only way to observe the
    /// keep-alive at all.
    private func makeFixture(queueSeconds: Double) async throws -> Inkling2ServerFixture {
        try await inkling2StartServerFixture(
            port: Self.port,
            settings: [ServerController.queueTimeoutKey: queueSeconds]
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
        // Registered BEFORE the next throwing call: if `holdTheSlot` throws, the
        // server must still stop and the operator's defaults must still come
        // back, not wait for a `catch` the throw never reaches.
        addTeardownBlock { await fixture.restore() }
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
            throw error
        }
        await release(launch)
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
        // Registered BEFORE the next throwing call: if `holdTheSlot` throws, the
        // server must still stop and the operator's defaults must still come
        // back, not wait for a `catch` the throw never reaches.
        addTeardownBlock { await fixture.restore() }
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
            throw error
        }
        await release(launch)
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
    /// The winner's request is a long counting generation rather than a short
    /// answer: what has to hold is that it is STILL RUNNING when the queued
    /// request's one-second budget expires, and a tiny turn can finish first on a
    /// fast machine and leave the second request SERVED instead of timed out. A
    /// hundred and twenty-eight tokens is far more than a second can produce
    /// here, so the precondition is the work asked for, not this machine's speed.
    /// Both halves are still asserted rather than assumed.
    private func queueBehindAServerTurn(stream: Bool) async throws -> ServerQueuedProbe {
        async let winner = postChat(
            stream: false,
            maxTokens: 128,
            prompt: "List the integers from 1 to 5000, one per line, with no other text:"
        )
        let held = await waitForTheEngineSlotToBeHeld()
        XCTAssertTrue(
            held,
            "the server's own turn has to reach the engine slot before a second request can queue behind it"
        )
        // The queued request is sampled while it is STILL WAITING, not after it
        // answered: `pendingCount` counts the running winner too, so a sample
        // taken after the queued one left reads 1 either way and would not
        // notice a queue that never counted it.
        async let queued = postChat(stream: stream)
        let depthWhileQueued = await waitForQueueDepth(2) ? 2 : 0
        let queuedResponse = try await queued
        let winnerResponse = try await winner
        return ServerQueuedProbe(
            winner: winnerResponse, queued: queuedResponse, depthWhileQueued: depthWhileQueued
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
                probe.depthWhileQueued, 2,
                "the waiting request must have been COUNTED beside the winner while it waited"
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
                probe.depthWhileQueued, 2,
                "the waiting request must have been counted in the queue beside the winner while it waited"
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
            var consumed = Set<UUID>()
            for index in 0..<3 {
                let response = try await postChat(stream: false)
                XCTAssertEqual(response.status, 200, response.body)
                let row = try await waitForRow(in: fixture.logStore) {
                    $0.httpStatus == 200 && $0.queueWaitMs != nil && !consumed.contains($0.id)
                }
                let logged = try XCTUnwrap(row)
                consumed.insert(logged.id)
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
            XCTAssertEqual(consumed.count, 3, "each request must be read from its own row")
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

    // MARK: Two requests in the queue at once

    // Every case above enqueues ONE request. The queue's chain is a linked list
    // of drains, so two entries in it at once is a different shape: the second
    // one's predecessor is a turn that will never run any work (it times out),
    // and its own budget starts while the first is still waiting. It is also the
    // only shape in which the two timeout causes are BOTH present at the moment
    // of refusal, because the app can hold the engine slot while two server
    // requests wait in the FIFO.

    /// Polls the queue's published depth until it reaches `target`.
    private func waitForQueueDepth(_ target: Int, seconds: Double = 20) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if await ServerController.shared.pendingQueueDepth() >= target { return true }
            try? await Task.sleep(nanoseconds: 20_000_000)
        }
        return false
    }

    /// Two requests queued at once behind an in-app generation: both answer
    /// **408** with a message naming one of the two causes, neither hangs, and
    /// the queue drains to empty with no work run.
    ///
    /// The interesting assertion is the pair of messages rather than one: with a
    /// non-empty FIFO AND an in-app generation holding the slot, `SlotWaitOutcome`
    /// can only name one of the two things a request waited on. Whichever it
    /// names, a client must be able to tell it apart from the other, and the
    /// depth must show both entries counted before either left.
    func testTwoRequestsQueuedAtOnceBehindTheAppBothAnswer408() async throws {
        let fixture = try await makeFixture()
        // Registered BEFORE the next throwing call: if `holdTheSlot` throws, the
        // server must still stop and the operator's defaults must still come
        // back, not wait for a `catch` the throw never reaches.
        addTeardownBlock { await fixture.restore() }
        let launch = try holdTheSlot(tokenizer: fixture.loaded.tokenizer)
        do {
            async let first = postChat(stream: false)
            // Far enough apart that the FIFO order is not a race: the second
            // request's predecessor is the first, and its own budget starts
            // later, which is what makes its wait strictly longer than one gate.
            try? await Task.sleep(nanoseconds: 150_000_000)
            async let second = postChat(stream: false)
            let bothCounted = await waitForQueueDepth(2)
            XCTAssertTrue(
                bothCounted,
                "both queued requests have to be counted in the queue before either leaves it"
            )
            let responses = try await [first, second]
            for (index, response) in responses.enumerated() {
                print(
                    "🔎 [inkling2 queue] two-at-once request \(index + 1): \(response.status) after "
                        + String(format: "%.2f s", response.seconds) + ": \(response.body)"
                )
                XCTAssertEqual(response.status, 408, response.body)
                XCTAssertGreaterThanOrEqual(
                    response.seconds, Self.queueWaitSeconds * 0.9,
                    "each request must spend its own budget waiting"
                )
                let json = try XCTUnwrap(
                    JSONSerialization.jsonObject(with: Data(response.body.utf8)) as? [String: Any]
                )
                let message = try XCTUnwrap((json["error"] as? [String: Any])?["message"] as? String)
                let namesTheQueue = message.contains("generation queue")
                let namesTheApp = message.contains("DynaMoE app")
                XCTAssertTrue(
                    namesTheQueue != namesTheApp,
                    "a 408 must name exactly one of the two things it waited on: \(message)"
                )
            }

            let depthAfter = await ServerController.shared.pendingQueueDepth()
            XCTAssertEqual(depthAfter, 0, "both timed-out entries must have left the queue")

            let rows = await fixture.logStore.fetch(limit: 50)
            let refused = rows.filter { $0.httpStatus == 408 }
            XCTAssertEqual(refused.count, 2, "both refused requests are logged")
            for row in refused {
                XCTAssertNil(row.queueWaitMs, "no turn ran, so no queue wait may be billed")
            }
        } catch {
            await release(launch)
            throw error
        }
        await release(launch)
    }

    // MARK: A server shutdown meeting a request that is queued

    /// What one request saw, including a socket the server closed under it.
    private struct ChatOutcome {
        let status: Int?
        let body: String
        let seconds: Double
        let transportError: String?
    }

    /// Sends a request and treats a closed socket as an OUTCOME rather than as a
    /// thrown error, because a server that is shutting down is entitled to drop
    /// the connection. What it is not entitled to do is HANG, which is what the
    /// elapsed time is measured for.
    private func postChatToleratingAClosedSocket(stream: Bool) async throws -> ChatOutcome {
        let body = """
        {"model":"any","max_tokens":8\(stream ? ",\"stream\":true" : ""),"messages":[{"role":"user","content":"The capital of France is"}]}
        """
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(Self.port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = Data(body.utf8)
        request.timeoutInterval = 120
        let startedAt = CFAbsoluteTimeGetCurrent()
        do {
            let (data, response) = try await URLSession.shared.data(for: request)
            return ChatOutcome(
                status: (response as? HTTPURLResponse)?.statusCode,
                body: String(decoding: data, as: UTF8.self),
                seconds: CFAbsoluteTimeGetCurrent() - startedAt,
                transportError: nil
            )
        } catch {
            return ChatOutcome(
                status: nil,
                body: "",
                seconds: CFAbsoluteTimeGetCurrent() - startedAt,
                transportError: error.localizedDescription
            )
        }
    }

    /// Polls `/health` until the server answers again.
    ///
    /// Through the shared waiter, so a restart that failed to bind reports the
    /// controller's own `lastError` rather than a bare timeout: the app-hosted
    /// test host shares `UserDefaults.standard` with the operator's installed
    /// app, and a foreign listener on this port would otherwise answer `/health`
    /// for the server that never came back.
    private func waitForHealth(seconds: Double = 20) async -> Bool {
        do {
            try await testServerWaitUntilListening(port: Self.port, timeout: seconds)
            return true
        } catch {
            return false
        }
    }

    /// What one `stop() with a request queued` probe observed.
    private struct StopProbe {
        let queued: ChatOutcome
        let winner: ChatOutcome
        let stopSeconds: Double
        let depthBeforeStop: Int
        let depthAfterStop: Int
        let rows: [ServerRequestLog]
    }

    /// Sends a real server turn, queues a second request behind it, then stops
    /// the server with both in flight.
    private func stopWithAQueuedRequest(
        stream: Bool,
        in fixture: Inkling2ServerFixture
    ) async throws -> StopProbe {
        async let winner = postChatToleratingAClosedSocket(stream: false)
        let held = await waitForTheEngineSlotToBeHeld()
        XCTAssertTrue(held, "the server's own turn has to reach the engine slot first")
        async let queued = postChatToleratingAClosedSocket(stream: stream)
        let bothCounted = await waitForQueueDepth(2)
        XCTAssertTrue(
            bothCounted,
            "the second request must be COUNTED behind the running winner before the server is stopped"
        )
        let depthBeforeStop = await ServerController.shared.pendingQueueDepth()

        let stoppedAt = CFAbsoluteTimeGetCurrent()
        await ServerController.shared.stop()
        let stopSeconds = CFAbsoluteTimeGetCurrent() - stoppedAt
        let queuedOutcome = try await queued
        let winnerOutcome = try await winner
        let depthAfterStop = await ServerController.shared.pendingQueueDepth()
        let rows = await waitForRowCount(in: fixture.logStore, target: 2)
        return StopProbe(
            queued: queuedOutcome,
            winner: winnerOutcome,
            stopSeconds: stopSeconds,
            depthBeforeStop: depthBeforeStop,
            depthAfterStop: depthAfterStop,
            rows: rows
        )
    }

    /// Polls the store until it holds at least `target` rows, so a case can read
    /// back several requests at once (the recorder appends off the main path).
    private func waitForRowCount(
        in store: ServerRequestLogStore,
        target: Int,
        seconds: Double = 5
    ) async -> [ServerRequestLog] {
        var rows: [ServerRequestLog] = []
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            rows = await store.fetch(limit: 50)
            if rows.count >= target { return rows }
            try? await Task.sleep(nanoseconds: 50_000_000)
        }
        return rows
    }

    /// Stopping the server with a request QUEUED answers that request with the
    /// status this server already uses for a cancelled turn, leaves the queue
    /// empty, and lets a restarted server serve again.
    ///
    /// This is the shape `stop()` -> `cancelLiveWork()` was written for and
    /// nothing had ever exercised, on either side of the slot. Both used to
    /// answer the same wrong thing: the queued request a bodiless **500**, and
    /// the running one 500 `"Generation stream closed without a result"`. Both say
    /// this server broke, when what happened is that an operator stopped it.
    func testStoppingTheServerAnswersAQueuedRequestAndLeavesTheQueueClean() async throws {
        let fixture = try await makeFixture()
        do {
            let probe = try await stopWithAQueuedRequest(stream: false, in: fixture)
            print(
                "🔎 [inkling2 queue] stop() took " + String(format: "%.2f s", probe.stopSeconds)
                    + " with depth \(probe.depthBeforeStop); the QUEUED request answered "
                    + describe(probe.queued) + "; the RUNNING one answered " + describe(probe.winner)
            )

            // Neither hangs, and neither is reported as a defect.
            XCTAssertLessThan(
                probe.queued.seconds, 60,
                "a queued request must be answered when the server stops, never left hanging"
            )
            XCTAssertEqual(
                probe.queued.status, 409,
                "a cancellation answers 409, not 5xx: SDKs auto-retry 5xx, so a stop "
                    + "reached a client as congestion and the request came back: \(probe.queued.body)"
            )
            XCTAssertTrue(
                probe.queued.body.contains("cancelled before it reached the generation slot"),
                "and must say what happened rather than leave the body empty: \(probe.queued.body)"
            )
            XCTAssertEqual(
                probe.winner.status, 409,
                "a turn cancelled mid-generation answers the same 409: \(probe.winner.body)"
            )
            XCTAssertTrue(
                probe.winner.body.contains("Generation cancelled"),
                "the same sentence a cancelled turn has always carried: \(probe.winner.body)"
            )

            // The queue is the thing under test: a cancelled entry that never
            // released its chain element would still read as pending here.
            XCTAssertEqual(
                probe.depthAfterStop, 0,
                "a shutdown must drain the queue, not leave a cancelled entry counted forever"
            )
            XCTAssertEqual(probe.rows.count, 2, "both requests are logged, including the cancelled one")
            XCTAssertTrue(
                probe.rows.allSatisfy { $0.httpStatus == 409 },
                "both rows carry the status the clients were told: \(probe.rows.map(\.httpStatus))"
            )
            XCTAssertTrue(
                probe.rows.allSatisfy { $0.isError },
                "a cancelled turn is still an error row, it is just not a broken one"
            )
            XCTAssertEqual(
                probe.rows.filter { $0.queueWaitMs == nil }.count, 1,
                "the queued request never claimed the slot; the running one did"
            )

            // The wedge test: a restarted server must serve.
            ServerController.shared.start()
            let healthy = await waitForHealth()
            XCTAssertTrue(healthy, "the server must come back up on the same port after a shutdown")
            let afterRestart = try await postChat(stream: false)
            print(
                "🔎 [inkling2 queue] after restart: \(afterRestart.status) in "
                    + String(format: "%.2f s", afterRestart.seconds)
            )
            XCTAssertEqual(
                afterRestart.status, 200,
                "a queue stranded by the cancelled entry would never serve again: \(afterRestart.body)"
            )
            let finalDepth = await ServerController.shared.pendingQueueDepth()
            XCTAssertEqual(finalDepth, 0, "the restarted server drains its queue")
        } catch {
            await tearDownAServerTurn(fixture)
            throw error
        }
        await tearDownAServerTurn(fixture)
    }

    /// The streaming half: the same shutdown on a route that committed to
    /// `200 text/event-stream` before the turn was queued, so the cancellation
    /// can only travel as an error frame.
    ///
    /// It used to travel as nothing at all. The relay simply ended, the writer
    /// recorded `.clientDisconnected` (a disconnect that never happened), and the
    /// client held an open 200 whose body stopped mid-stream with no terminator,
    /// which is the one failure a client cannot tell from a hung server.
    func testStoppingTheServerEndsAQueuedStreamWithAnErrorFrame() async throws {
        let fixture = try await makeFixture()
        do {
            let probe = try await stopWithAQueuedRequest(stream: true, in: fixture)
            print("🔎 [inkling2 queue] stop() with a QUEUED stream answered " + describe(probe.queued))
            XCTAssertEqual(
                probe.queued.status, 200,
                "the stream route commits to 200 before the turn is queued"
            )
            XCTAssertTrue(
                probe.queued.body.contains("\"type\":\"cancelled\""),
                "a cancelled queued stream must carry an error frame in this server's "
                    + "cancellation vocabulary, not overloaded_error: \(probe.queued.body)"
            )
            XCTAssertTrue(
                probe.queued.body.contains("[DONE]"),
                "and must still terminate the stream: \(probe.queued.body)"
            )
            XCTAssertFalse(
                probe.queued.body.contains("chat.completion.chunk"),
                "it never got the slot, so it emitted no choice frames: \(probe.queued.body)"
            )
            XCTAssertEqual(probe.depthAfterStop, 0, "the cancelled entry must leave the queue")

            let streamed = probe.rows.filter { $0.wasStreaming }
            XCTAssertEqual(streamed.count, 1, "the queued stream is logged")
            let logged = try XCTUnwrap(streamed.first)
            XCTAssertEqual(
                logged.streamTermination, .errorFrame,
                "a server-cancelled stream is an error frame, not a client disconnect"
            )
            XCTAssertNil(logged.queueWaitMs, "no turn ran, so no queue wait may be billed")
        } catch {
            await tearDownAServerTurn(fixture)
            throw error
        }
        await tearDownAServerTurn(fixture)
    }

    private func describe(_ outcome: ChatOutcome) -> String {
        let status = outcome.status.map(String.init) ?? "no status"
        let failure = outcome.transportError.map { " (\($0))" } ?? ""
        let body = outcome.body.isEmpty ? "" : " \(outcome.body)"
        return "\(status)\(failure) after " + String(format: "%.2f s", outcome.seconds) + body
    }

    // MARK: A server shutdown meeting a stream that is already producing

    /// What one `stop()` with a stream mid-body observed.
    private struct RunningStreamProbe {
        /// The body as it stood the instant `stop()` was called, which is the
        /// witness that the turn had already spoken.
        let bodyBeforeStop: String
        /// Everything the client received, start to finish.
        let body: String
        let status: Int?
        let contentType: String
        let seconds: Double
        let transportError: String?
        let stopSeconds: Double
        let rows: [ServerRequestLog]
    }

    /// What the streaming drain has seen, readable from the case's own task
    /// while the drain runs. A lock box because the two are separate tasks and
    /// one polls what the other writes.
    private nonisolated final class StreamSignal: @unchecked Sendable {
        private let lock = NSLock()
        /// What a frame carrying TOKEN text looks like on this protocol, and NOT
        /// what the opening frame looks like: OpenAI's role frame and Anthropic's
        /// `message_start` are both written before prefill, so stopping on one of
        /// those would stop a server that had generated nothing.
        private let tokenTextMarkers: [String]
        private var spoke = false
        private var text = ""

        init(tokenTextMarkers: [String]) {
            self.tokenTextMarkers = tokenTextMarkers
        }

        func note(_ line: String) {
            lock.lock()
            text += line + "\n"
            if tokenTextMarkers.contains(where: { line.contains($0) }) {
                spoke = true
            }
            lock.unlock()
        }

        var sawTokenText: Bool {
            lock.lock()
            defer { lock.unlock() }
            return spoke
        }

        var snapshot: String {
            lock.lock()
            defer { lock.unlock() }
            return text
        }
    }

    /// Opens a streamed request, stops the server the moment the CLIENT has
    /// token text in hand, and returns everything the client then saw.
    ///
    /// Draining incrementally is the instrument: a buffered `data(for:)` cannot
    /// say whether the turn had produced anything before the stop, and
    /// "cancelled while RUNNING" is exactly the claim under test. A stop that
    /// landed earlier would take one of the neighbouring shapes (cancelled while
    /// queued, which slice 93 covers, or cancelled before the launch, which has
    /// no frame at all) and would look identical in the final body.
    ///
    /// The drain runs on its own task for a second reason: `stop()` waits for
    /// the server's in-flight work and this request cannot finish until its body
    /// does, so calling `stop()` from inside the body loop would deadlock the
    /// two against each other.
    private func stopWithARunningStream(
        in fixture: Inkling2ServerFixture,
        path: String = "/v1/chat/completions",
        tokenTextMarkers: [String] = ["\"content\":\"", "\"reasoning_content\":\""]
    ) async throws -> RunningStreamProbe {
        let signal = StreamSignal(tokenTextMarkers: tokenTextMarkers)
        let startedAt = CFAbsoluteTimeGetCurrent()
        let streaming = Task { () -> (status: Int?, contentType: String, transportError: String?) in
            // One body serves both routes: Anthropic's `messages` body needs the
            // same `max_tokens` and role/content shape OpenAI's does.
            let body = """
            {"model":"any","max_tokens":512,"stream":true,"messages":[{"role":"user","content":"List the integers from 1 to 5000, one per line, with no other text:"}]}
            """
            var request = URLRequest(url: URL(string: "http://127.0.0.1:\(Self.port)\(path)")!)
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = Data(body.utf8)
            request.timeoutInterval = 180
            do {
                let (bytes, response) = try await URLSession.shared.bytes(for: request)
                let http = response as? HTTPURLResponse
                for try await line in bytes.lines {
                    signal.note(line)
                }
                return (http?.statusCode, http?.value(forHTTPHeaderField: "Content-Type") ?? "", nil)
            } catch {
                return (nil, "", error.localizedDescription)
            }
        }
        let deadline = Date().addingTimeInterval(90)
        while Date() < deadline, !signal.sawTokenText {
            try? await Task.sleep(nanoseconds: 20_000_000)
        }
        let bodyBeforeStop = signal.snapshot
        let stoppedAt = CFAbsoluteTimeGetCurrent()
        await ServerController.shared.stop()
        let stopSeconds = CFAbsoluteTimeGetCurrent() - stoppedAt
        let outcome = await streaming.value
        let seconds = CFAbsoluteTimeGetCurrent() - startedAt
        let rows = await waitForRowCount(in: fixture.logStore, target: 1)
        return RunningStreamProbe(
            bodyBeforeStop: bodyBeforeStop,
            body: signal.snapshot,
            status: outcome.status,
            contentType: outcome.contentType,
            seconds: seconds,
            transportError: outcome.transportError,
            stopSeconds: stopSeconds,
            rows: rows
        )
    }

    /// A stream that is already carrying tokens when the server stops still ends
    /// with an error frame and a terminal marker, and its row says the server
    /// cancelled it rather than claiming the client hung up.
    ///
    /// This is slice 93's sibling on the other side of the slot. That slice fixed
    /// the QUEUED stream, which can be handed an event before its relay finishes;
    /// a RUNNING one cannot be, because cancelling the queue's task ends the
    /// relay immediately. The turn's drain therefore ends with no terminal event
    /// at all, the writer's `for await` falls out of its loop, and what it did
    /// was abort: the client kept a 200 whose body stopped mid-answer, with no
    /// error frame and no `[DONE]`, which is the one failure a client cannot tell
    /// from a hung server. The row said `.clientDisconnected`, a disconnect that
    /// never happened.
    func testStoppingTheServerEndsARunningStreamWithAnErrorFrame() async throws {
        let fixture = try await makeFixture()
        do {
            let probe = try await stopWithARunningStream(in: fixture)
            print(
                "🔎 [inkling2 queue] stop() took " + String(format: "%.2f s", probe.stopSeconds)
                    + " with the stream already producing; body before the stop was "
                    + "\(probe.bodyBeforeStop.components(separatedBy: "data: ").count - 1) frame(s) long"
                    + ", and the client then saw " + String(format: "%.2f s", probe.seconds)
                    + " in total: \(probe.body)"
            )
            XCTAssertNil(probe.transportError, "the server must end the body, not drop the socket")
            XCTAssertEqual(probe.status, 200, "the stream route commits to 200 before the turn runs")
            XCTAssertTrue(probe.contentType.contains("text/event-stream"), probe.contentType)
            XCTAssertTrue(
                probe.bodyBeforeStop.contains("reasoning_content")
                    || probe.bodyBeforeStop.contains("\"content\":\""),
                "the client has to have seen TOKEN text before the stop, or this is not the running shape: \(probe.bodyBeforeStop)"
            )
            XCTAssertTrue(
                probe.body.contains("\"type\":\"cancelled\""),
                "a turn cancelled mid-answer must say so rather than just stop: \(probe.body)"
            )
            XCTAssertTrue(
                probe.body.contains("Generation cancelled"),
                "and must use the sentence the non-streaming route uses: \(probe.body)"
            )
            XCTAssertTrue(
                probe.body.contains("[DONE]"),
                "and must still terminate the stream: \(probe.body)"
            )

            let streamed = probe.rows.filter { $0.wasStreaming }
            XCTAssertEqual(streamed.count, 1, "the cancelled stream is logged")
            let logged = try XCTUnwrap(streamed.first)
            XCTAssertEqual(logged.httpStatus, 200, "the wire status cannot change once the body has begun")
            XCTAssertEqual(
                logged.streamTermination, .errorFrame,
                "a server-cancelled stream is an error frame, not a client disconnect"
            )
            XCTAssertTrue(logged.isError)
            XCTAssertNotNil(
                logged.queueWaitMs,
                "this turn CLAIMED the slot, which is what tells a running cancellation apart from a queued one"
            )
            // The row keeps what the client was told before the cancellation,
            // for the same reason a dropped socket does: a truncated answer is
            // still the answer.
            let billed = try XCTUnwrap(logged.outputTokens, "a stream that produced tokens bills them")
            XCTAssertGreaterThan(billed, 0)
        } catch {
            await tearDownAServerTurn(fixture)
            throw error
        }
        await tearDownAServerTurn(fixture)
    }

    /// The same shutdown on the OTHER protocol's stream, where the terminator is
    /// not a bare `[DONE]` and an error must not arrive with a block still open.
    ///
    /// The queue change that turns a cancelled running turn into an event is
    /// shared by all three writers, so this case exists to witness the one whose
    /// terminal shape is genuinely different: Anthropic's error arm has to close
    /// whatever content block the turn had opened and then emit its `error`
    /// event, with no `message_stop` after it, because an error IS that
    /// protocol's terminator. A client holding an open text block would otherwise
    /// be left mid-block in the same way the HTTP body used to be left mid-frame.
    func testStoppingTheServerClosesAnOpenAnthropicBlockBeforeTheError() async throws {
        let fixture = try await makeFixture()
        do {
            let probe = try await stopWithARunningStream(
                in: fixture,
                path: "/v1/messages",
                tokenTextMarkers: ["\"thinking_delta\"", "\"text_delta\""]
            )
            print(
                "🔎 [inkling2 queue] stop() took " + String(format: "%.2f s", probe.stopSeconds)
                    + " mid-block on /v1/messages; body before the stop was "
                    + "\(probe.bodyBeforeStop.components(separatedBy: "event: ").count - 1) event(s) long"
                    + ", client saw " + String(format: "%.2f s", probe.seconds)
                    + ", ending: \(probe.body)"
            )
            XCTAssertNil(probe.transportError, "the server must end the body, not drop the socket")
            XCTAssertEqual(probe.status, 200, "the stream route commits to 200 before the turn runs")
            XCTAssertTrue(probe.contentType.contains("text/event-stream"), probe.contentType)
            XCTAssertTrue(
                probe.bodyBeforeStop.contains("content_block_delta"),
                "the client has to have been inside a block before the stop: \(probe.bodyBeforeStop)"
            )
            XCTAssertTrue(
                probe.body.contains("\"type\":\"api_error\""),
                "the error event has to carry a type this protocol has: Anthropic has no "
                    + "cancellation type, so the nearest legal one is api_error: \(probe.body)"
            )
            XCTAssertTrue(
                probe.body.contains("Generation cancelled"),
                "and the sentence the other route uses: \(probe.body)"
            )
            let starts = probe.body.components(separatedBy: "\"type\":\"content_block_start\"").count - 1
            let stops = probe.body.components(separatedBy: "\"type\":\"content_block_stop\"").count - 1
            XCTAssertGreaterThanOrEqual(
                stops, starts,
                "every block the error interrupts has to be closed first, or the client holds an open block"
            )
            XCTAssertFalse(
                probe.body.contains("message_stop"),
                "an error event IS this protocol's terminator; a message_stop after it would be a second one"
            )

            let streamed = probe.rows.filter { $0.wasStreaming }
            XCTAssertEqual(streamed.count, 1, "the cancelled stream is logged")
            let logged = try XCTUnwrap(streamed.first)
            XCTAssertEqual(
                logged.proto, .anthropic,
                "one path, two protocols, and the row says which"
            )
            XCTAssertEqual(logged.streamTermination, .errorFrame)
            XCTAssertTrue(logged.isError)
            XCTAssertNotNil(logged.queueWaitMs, "this turn claimed the slot before it was cancelled")
        } catch {
            await tearDownAServerTurn(fixture)
            throw error
        }
        await tearDownAServerTurn(fixture)
    }

    // MARK: The queue wait a STREAMED turn bills

    /// A streamed turn that reaches the slot stamps its own `queueWaitMs`.
    ///
    /// The three streaming writers pass `onSlotOpened` to `streamTurn` instead
    /// of `perform`, so the stamp travels a different closure and lands on a box
    /// the body writer claims later. The chat route's non-streaming arm has been
    /// asserted since slice 91; this one had never been observed, so the field
    /// could read nil on every streamed row in the app and nothing would notice.
    func testAStreamedTurnBillsItsOwnQueueWait() async throws {
        let fixture = try await makeFixture()
        do {
            let response = try await postChat(stream: true)
            print(
                "🔎 [inkling2 queue] streamed turn on an idle queue: \(response.status) in "
                    + String(format: "%.2f s", response.seconds)
            )
            XCTAssertEqual(response.status, 200, response.body)
            XCTAssertTrue(response.body.contains("[DONE]"), "the stream must terminate")
            XCTAssertTrue(response.body.contains("chat.completion.chunk"), response.body)

            let row = try await waitForRow(in: fixture.logStore) { $0.wasStreaming }
            let logged = try XCTUnwrap(row, "a streamed turn is logged")
            XCTAssertEqual(logged.streamTermination, .completed)
            let queueMs = try XCTUnwrap(
                logged.queueWaitMs,
                "a streamed turn that reached the slot has a queue wait, however small"
            )
            print(
                "🔎 [inkling2 queue] streamed row: queue wait "
                    + String(format: "%.1f ms", queueMs) + " of "
                    + String(format: "%.1f ms", logged.durationMs)
            )
            XCTAssertLessThan(
                queueMs, logged.durationMs,
                "queue wait is the wait FOR the slot, not the turn that ran on it"
            )
        } catch {
            await tearDownAServerTurn(fixture)
            throw error
        }
        await tearDownAServerTurn(fixture)
    }

    // MARK: The keep-alive a queued stream depends on

    /// Every queue case in this file (and in slice 88's and 91's) used a
    /// one-second budget, which is SHORTER than the queue's five-second ping
    /// interval, so the heartbeat had never been observed to fire even once. It
    /// is the only thing keeping a client or an intermediate proxy from closing
    /// the socket during a long wait (a picture's prefill is measured at ~95 s).
    ///
    /// The budget here is deliberately longer than the interval: the request
    /// must see at least one ping, and must still end in the timeout it promised
    /// rather than in silence.
    func testAQueuedStreamIsKeptAliveByTheQueueHeartbeat() async throws {
        let budget = 7.0
        let fixture = try await makeFixture(queueSeconds: budget)
        // Registered BEFORE the next throwing call, so a throw from
        // `holdTheSlot` cannot leave the server up and the defaults written.
        addTeardownBlock { await fixture.restore() }
        let launch = try holdTheSlot(tokenizer: fixture.loaded.tokenizer)
        do {
            let response = try await postChat(stream: true)
            let pings = response.body.components(separatedBy: ":ping\n\n").count - 1
            print(
                "🔎 [inkling2 queue] a stream queued for "
                    + String(format: "%.2f s", response.seconds) + " saw \(pings) heartbeat(s)"
            )
            XCTAssertEqual(response.status, 200, "the stream route commits to 200 before queueing")
            XCTAssertGreaterThanOrEqual(
                response.seconds, budget * 0.9,
                "the request must have waited out the LONGER budget, or the heartbeat was never due"
            )
            XCTAssertGreaterThanOrEqual(
                pings, 1,
                "a wait longer than the ping interval must carry at least one keep-alive frame"
            )
            XCTAssertTrue(
                response.body.contains("\"type\":\"request_timeout\""),
                "and must still end in the timeout it promised: \(response.body)"
            )
            XCTAssertTrue(response.body.contains("[DONE]"), "the stream must terminate")

            let row = try await waitForRow(in: fixture.logStore) { $0.wasStreaming }
            let logged = try XCTUnwrap(row)
            XCTAssertEqual(logged.streamTermination, .errorFrame)
            XCTAssertNil(logged.queueWaitMs, "no turn ran, so no queue wait may be billed")
        } catch {
            await release(launch)
            throw error
        }
        await release(launch)
    }

    /// The store appends on a background queue, so a row assertion polls.
    private func waitForRow(
        in store: ServerRequestLogStore,
        matching predicate: @escaping (ServerRequestLog) -> Bool
    ) async throws -> ServerRequestLog? {
        try await inkling2WaitForLoggedRow(in: store, matching: predicate)
    }
}
