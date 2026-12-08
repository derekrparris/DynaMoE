//
//  Inkling2DogfoodTests.swift
//  DynaMoE
//
//  Phase 9 item 2's two remaining dimensions that rest on nothing: a real turn
//  stopped through the engine's own cancellation check, and a prompt past the
//  budget refused as the client error it is.
//
//  Slice 86 (commit 04df912) retired seven live dogfood gates, so text turns on
//  both API protocols, an image turn, an image request over HTTP, two pictures
//  in one turn and the agent's own tool continuation all run by default. Two
//  dimensions the exit sentence names were still unwitnessed, and both were
//  resting on weaker evidence than prose made it sound:
//
//    * cancellation was covered only at the LOOP level, against a scripted
//      executor, so nothing proved `launchTurn`'s detached task, the cooperative
//      `isCancelled` closure the Inkling runner consults and the slot's release
//      agree on a real turn;
//    * the budget refusal was covered by asserting the ORDER of three source
//      substrings (`Inkling2ImagePromptBudgetTests`), so no request had ever
//      been refused on this family -- and, as it turned out, the refusal was
//      classified 503.
//
//  The measurement is what made the second one a fix rather than a witness. One
//  condition ("this prompt does not fit") had three answers: the server's own
//  `dynamoe_server_max_prompt_tokens` ceiling threw a plain 400 with no code,
//  the generic KV gate threw `promptTooLong` (400 plus `context_length_exceeded`)
//  and this family's branch threw `engineNotReady`, i.e. 503 -- a Retry-After
//  class of answer to a request that can never succeed however many times it is
//  sent, whose own message says "shorten the prompt or the attachments".
//

import HTTPTypes
import Metal
import XCTest
@testable import DynaMoE

/// One flag the cancellation watchdog sets and the test reads at the end.
///
/// The watchdog runs off the test's actor, so the handshake goes through a lock
/// rather than a captured `var`. It answers ONE question -- did the watchdog's
/// two-minute hang guard fire -- and the test uses it to tell a legitimately
/// slow PREFILL apart from a turn that hung. A frame means the loop cancelled
/// first and the watchdog did not decide the case.
final class Inkling2CancelWatchdog: @unchecked Sendable {
    private let lock = NSLock()
    private var fired = false

    func noteFired() {
        lock.lock()
        fired = true
        lock.unlock()
    }

    var didFire: Bool {
        lock.lock()
        defer { lock.unlock() }
        return fired
    }
}

/// A real turn, stopped and refused, through the app's own entry point.
///
/// MainActor-isolated like the app target: every call here is on the engine's
/// own isolation (the app builds with `SWIFT_DEFAULT_ACTOR_ISOLATION = MainActor`),
/// so an unannotated test class would hop off it and warn at every use.
@MainActor
final class Inkling2DogfoodTests: XCTestCase {

    // MARK: Cancellation

    /// Cancelling a real Inkling 2 turn stops it inside the visit loop and gives
    /// the generation slot back.
    ///
    /// The assertion is deliberately threefold, because each half fails
    /// differently. The terminal EVENT proves the loop noticed (a cancelled turn
    /// emits `.failedTurn` with kind `.cancelled` rather than `.finished`, so
    /// finalization never runs); the TOKEN COUNT proves the stop was cooperative
    /// rather than the model happening to finish (a 128-token budget cannot
    /// complete in the window this case cancels in); and `awaitIdle` proves the
    /// detached task released the single-flight slot, which is what lets the
    /// next turn launch at all.
    ///
    /// Not opt-in: the cancellation itself lands within a couple of seconds of
    /// the first frame, and one cancellation costs a prefill plus a few tokens
    /// (measured 4.8 s on an M5 Max).
    func testCancellingARealTurnStopsItAndGivesTheSlotBack() async throws {
        let loaded = try inkling2ConfigureAppOrderEngine()
        // The engine is held to the END of the case: `inkling2Unconfigure` drops
        // `shardBuffers`, and a turn still in flight reads those `bytesNoCopy`
        // mmaps. Reading `loaded.engine` inside the defer is what keeps it alive.
        defer {
            inkling2UnconfigureAppOrderEngine()
            _ = loaded.engine
        }

        let rendered = try Inkling2Prompt().render(
            turns: [.user([.text("Count upward from one, one number per line: 1, 2, 3,")])],
            effort: 0
        )
        let ids = try loaded.tokenizer.encode(text: rendered)
        let budget = 128
        let request = CompletionTurnRequest(
            promptTokenIds: ids,
            formattedPrompt: rendered,
            sessionId: nil,
            sampling: TurnSampling(
                temperature: 0, topP: 1, minP: 0, topK: 1,
                repetitionPenalty: 1, maxTokens: budget
            ),
            memory: TurnMemorySettings(
                executionMode: .residentRAM, budgetMode: .unrestricted, kvPrecision: .fp32
            ),
            agentToolsEnabled: false,
            thinkingEnabled: false
        )
        let launch = try CompletionEngine.shared.launchTurn(request)
        // The task VALUE, read on the engine's own isolation: the handle is
        // actor-isolated, so a detached closure must be handed the task rather
        // than reach through the handle.
        let turnTask = launch.handle.task
        XCTAssertTrue(CompletionEngine.shared.isActive, "a launched turn must occupy the slot")

        // Cancel on the first frame the model emits, and keep a watchdog so a
        // turn that never frames cannot hang the suite. The runner checks between
        // prefill chunks too, so a cancel during prefill is a legitimate stop:
        // this case must survive it rather than demand a frame. The watchdog
        // records that it fired so the assertions below can tell the two paths
        // apart -- a hang guard that cancels before any frame is a weaker proof,
        // not a failure, and the previous `frames > 0` assertion is exactly the
        // contradiction that made a slow-first-frame run read as red.
        let watchdogState = Inkling2CancelWatchdog()
        let watchdog = Task.detached {
            // `try?` here used to swallow the CANCELLATION of this very task and
            // then run `noteFired()`, so the hang guard reported that it fired on
            // every run -- the assertion below could never tell a slow first
            // frame from a 120 s hang. A cancelled sleep returns instead.
            do { try await Task.sleep(nanoseconds: 120_000_000_000) }
            catch { return }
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
            "🔎 [inkling2 dogfood] cancelled after \(frames) frame(s) in "
                + String(format: "%.1f s", seconds)
                + ", \(stop.tokensGenerated) of \(budget) tokens"
        )
        XCTAssertNil(finished, "a cancelled turn must not finalize")
        XCTAssertEqual(stop.kind, .cancelled)
        XCTAssertTrue(stop.cancelled)
        XCTAssertLessThan(stop.tokensGenerated, budget, "the turn ran to completion instead of being stopped")
        if watchdogState.didFire && frames == 0 {
            // The hang guard stopped a prefill: the turn never framed, which the
            // comment above calls a legitimate stop. Assert what that path
            // still proves and say so, rather than failing on the frame count.
            XCTAssertNil(firstFrameAt, "no frame arrived, so none could be timed")
            print(
                "🔎 [inkling2 dogfood] the watchdog stopped this during prefill, so the "
                    + "post-frame cancellation path was not exercised"
            )
        } else {
            XCTAssertGreaterThan(
                frames, 0,
                "no frame arrived and the watchdog did not fire, so nothing stopped the turn"
            )
            XCTAssertNotNil(firstFrameAt, "a post-frame stop must have timed its first frame")
        }
        let idle = await CompletionEngine.shared.awaitIdle(boundedBy: 15)
        XCTAssertTrue(idle, "a stopped turn must give the single-flight slot back")
        XCTAssertFalse(CompletionEngine.shared.isActive)
    }

    // MARK: The budget refusal

    /// A prompt past the provisioned cache is refused as a CLIENT error, before
    /// anything is allocated.
    ///
    /// The length is the checkpoint's own declared ceiling plus one, which no
    /// machine can provision: `affordableContextLength` never answers past
    /// `maxPositionEmbeddings` whatever the memory budget is, so one position
    /// past the declaration is past the provisioned cache. That makes the case
    /// independent of this machine's RAM, which a budget-derived length would
    /// not be.
    ///
    /// The classification IS the assertion. `engineNotReady` (503) tells an SDK
    /// to retry a request that can never succeed; `promptTooLong` reaches the
    /// wire as 400 plus `context_length_exceeded`, which is what the generic KV
    /// gate has always sent and what OpenAI clients act on.
    func testAPromptPastTheProvisionedCacheIsRefusedAsAClientError() throws {
        let loaded = try inkling2ConfigureAppOrderEngine()
        // The engine is held to the END of the case: `inkling2Unconfigure` drops
        // `shardBuffers`, and a turn still in flight reads those `bytesNoCopy`
        // mmaps. Reading `loaded.engine` inside the defer is what keeps it alive.
        defer {
            inkling2UnconfigureAppOrderEngine()
            _ = loaded.engine
        }

        let ceiling = loaded.config.maxPositionEmbeddings
        let tooLong = ceiling + 1
        let request = CompletionTurnRequest(
            // An ordinary id for the 201k vocabulary. It never reaches the model:
            // the budget guard runs before the forward is built. Deliberately NOT
            // the image marker, which the placeholder check counts.
            promptTokenIds: [UInt32](repeating: 42, count: tooLong),
            formattedPrompt: "",
            sessionId: nil,
            sampling: TurnSampling(
                temperature: 0, topP: 1, minP: 0, topK: 1,
                repetitionPenalty: 1, maxTokens: 8
            ),
            memory: TurnMemorySettings(
                executionMode: .residentRAM, budgetMode: .unrestricted, kvPrecision: .fp32
            ),
            agentToolsEnabled: false,
            thinkingEnabled: false
        )
        do {
            _ = try CompletionEngine.shared.launchTurn(request)
            XCTFail("a \(tooLong)-position prompt cannot fit any provisioned cache")
        } catch {
            print("🔎 [inkling2 dogfood] \(error.localizedDescription)")
            let launchError = try XCTUnwrap(error as? CompletionLaunchError)
            guard case let .promptTooLong(message) = launchError else {
                return XCTFail("expected .promptTooLong, got \(launchError)")
            }
            XCTAssertTrue(
                launchError.isClientError,
                "shortening the prompt is the caller's act, so this is a 4xx"
            )
            XCTAssertTrue(message.contains("positions for this prompt"), message)
            XCTAssertTrue(message.contains("provisioned for"), message)
            XCTAssertTrue(message.contains("\(tooLong)"), message)

            // And it reaches the wire as the code a client is written against.
            let wire = ServerController.wireLaunchError(error)
            print("🔎 [inkling2 dogfood] wire: \(wire.status.code) \(wire.wireType.rawValue) code=\(wire.code ?? "nil")")
            XCTAssertEqual(wire.status.code, 400)
            XCTAssertEqual(wire.wireType, .invalidRequest)
            XCTAssertEqual(wire.code, "context_length_exceeded")
        }
        // The refusal happens before the forward is built, so nothing is left
        // holding the slot.
        XCTAssertFalse(CompletionEngine.shared.isActive)
    }

    /// The refusal over the wire, on both protocols, from a real listening
    /// server: one ceiling, one status, one code.
    ///
    /// The threshold is lowered through its own setting (`dynamoe_server_max_
    /// prompt_tokens`) rather than by sending a genuinely huge prompt, so the
    /// case costs a turn plan and no generation. Eight tokens is below the app's
    /// own system block, so both requests are refused in the planner -- before
    /// the KV cache is provisioned, which is the point of having a cheap ceiling
    /// at all.
    ///
    /// The Anthropic envelope carries no `code` field (the protocol has none),
    /// so that half asserts the status and the error TYPE, and the OpenAI half
    /// asserts the code. Both are the same condition, and before this slice the
    /// OpenAI half answered `invalid_request_error` with NO code at all.
    func testThePromptCeilingRefusesWithTheContextLengthCodeOnBothProtocols() async throws {
        // The shared fixture rather than a hand-rolled start: it installs an
        // IN-MEMORY request log, so these two 400 rows do not land in the
        // operator's own `server-requests.sqlite`. This case used to copy the
        // start/restore dance without that one line, which is precisely the line
        // that keeps an app-hosted suite out of the developer's machine.
        let port = TestServerPort.inkling2Dogfood
        let fixture = try await inkling2StartServerFixture(
            port: port, settings: [ServerController.maxPromptTokensKey: 8]
        )
        do {
            let body = """
            {"model":"any","max_tokens":8,"messages":[{"role":"user","content":"The capital of France is"}]}
            """

            var openAIRequest = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
            openAIRequest.httpMethod = "POST"
            openAIRequest.setValue("application/json", forHTTPHeaderField: "Content-Type")
            openAIRequest.httpBody = Data(body.utf8)
            openAIRequest.timeoutInterval = 120
            let (openAIData, openAIResponse) = try await URLSession.shared.data(for: openAIRequest)
            let openAIHTTP = try XCTUnwrap(openAIResponse as? HTTPURLResponse)
            let openAIText = String(decoding: openAIData, as: UTF8.self)
            print("🔎 [inkling2 dogfood] openai ceiling \(openAIHTTP.statusCode): \(openAIText)")
            XCTAssertEqual(openAIHTTP.statusCode, 400, "a prompt past the ceiling is a client error")
            let openAIJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: openAIData) as? [String: Any])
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

            var anthropicRequest = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/messages")!)
            anthropicRequest.httpMethod = "POST"
            anthropicRequest.setValue("application/json", forHTTPHeaderField: "Content-Type")
            anthropicRequest.setValue("2023-06-01", forHTTPHeaderField: "anthropic-version")
            anthropicRequest.httpBody = Data(body.utf8)
            anthropicRequest.timeoutInterval = 120
            let (anthropicData, anthropicResponse) = try await URLSession.shared.data(for: anthropicRequest)
            let anthropicHTTP = try XCTUnwrap(anthropicResponse as? HTTPURLResponse)
            let anthropicText = String(decoding: anthropicData, as: UTF8.self)
            print("🔎 [inkling2 dogfood] anthropic ceiling \(anthropicHTTP.statusCode): \(anthropicText)")
            XCTAssertEqual(anthropicHTTP.statusCode, 400)
            let anthropicJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: anthropicData) as? [String: Any])
            XCTAssertEqual(anthropicJSON["type"] as? String, "error")
            let anthropicError = try XCTUnwrap(anthropicJSON["error"] as? [String: Any])
            XCTAssertEqual(anthropicError["type"] as? String, "invalid_request_error")
            XCTAssertTrue(
                (anthropicError["message"] as? String ?? "").contains("Prompt is too long"),
                anthropicText
            )
        } catch {
            await fixture.restore()
            throw error
        }
        await fixture.restore()
    }
}
