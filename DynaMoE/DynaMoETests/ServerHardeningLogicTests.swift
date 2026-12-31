//
//  ServerHardeningLogicTests.swift
//  DynaMoE
//
//  Pure-logic coverage for the server's hardening configuration resolvers:
//  queue-wait timeout and max prompt token cap defaults and overrides.
//

import XCTest
import HTTPTypes
@testable import DynaMoE

final class ServerHardeningLogicTests: XCTestCase {

    private var savedQueueTimeout: Any?
    private var savedMaxPromptTokens: Any?

    override func setUp() {
        super.setUp()
        let defaults = UserDefaults.standard
        savedQueueTimeout = defaults.object(forKey: ServerController.queueTimeoutKey)
        savedMaxPromptTokens = defaults.object(forKey: ServerController.maxPromptTokensKey)
        defaults.removeObject(forKey: ServerController.queueTimeoutKey)
        defaults.removeObject(forKey: ServerController.maxPromptTokensKey)
    }

    override func tearDown() {
        let defaults = UserDefaults.standard
        if let saved = savedQueueTimeout {
            defaults.set(saved, forKey: ServerController.queueTimeoutKey)
        } else {
            defaults.removeObject(forKey: ServerController.queueTimeoutKey)
        }
        if let saved = savedMaxPromptTokens {
            defaults.set(saved, forKey: ServerController.maxPromptTokensKey)
        } else {
            defaults.removeObject(forKey: ServerController.maxPromptTokensKey)
        }
        super.tearDown()
    }

    func testQueueWaitTimeoutDefaultsAndOverrides() {
        // Absent (first run) → 120 seconds.
        XCTAssertEqual(ServerController.resolvedQueueWaitTimeout, 120)

        UserDefaults.standard.set(5.0, forKey: ServerController.queueTimeoutKey)
        XCTAssertEqual(ServerController.resolvedQueueWaitTimeout, 5)

        // Explicit zero disables the timeout (wait indefinitely).
        UserDefaults.standard.set(0.0, forKey: ServerController.queueTimeoutKey)
        XCTAssertNil(ServerController.resolvedQueueWaitTimeout)
    }

    func testMaxPromptTokensDefaultsAndOverrides() {
        // Absent (first run) → 262,144 tokens.
        XCTAssertEqual(ServerController.resolvedMaxPromptTokens, 262_144)

        UserDefaults.standard.set(4096, forKey: ServerController.maxPromptTokensKey)
        XCTAssertEqual(ServerController.resolvedMaxPromptTokens, 4096)

        // Explicit zero lifts the cap entirely.
        UserDefaults.standard.set(0, forKey: ServerController.maxPromptTokensKey)
        XCTAssertEqual(ServerController.resolvedMaxPromptTokens, Int.max)
    }

    /// `/v1/models` advertises the SMALLER of the server's cap, the
    /// checkpoint's own position ceiling and the KV budget's provisioned
    /// length — because the engine refuses a prompt at or past those bounds.
    /// The server's own cap is INCLUSIVE (`buildTurnPlan` refuses only
    /// `promptTokenCount > promptTokenCap`), so it is advertised unchanged;
    /// only the engine bounds subtract the family's minimum prompt slack.
    func testAdvertisedMaxPromptTokensNeverExceedsTheCheckpointsContext() {
        XCTAssertEqual(
            ServerController.advertisedMaxPromptTokens(promptCap: 262_144, contextLength: 32_768),
            32_767
        )
        XCTAssertEqual(
            ServerController.advertisedMaxPromptTokens(promptCap: 262_144, contextLength: 1_048_576),
            262_144
        )
        XCTAssertEqual(
            ServerController.advertisedMaxPromptTokens(promptCap: 4_096, contextLength: 32_768),
            4_096
        )
        XCTAssertEqual(
            ServerController.advertisedMaxPromptTokens(promptCap: 262_144, contextLength: nil),
            262_144
        )
        XCTAssertEqual(
            ServerController.advertisedMaxPromptTokens(promptCap: 262_144, contextLength: 0),
            0
        )
        // A zero budget bound is a real bound too (nothing fits), not unknown.
        XCTAssertEqual(
            ServerController.advertisedMaxPromptTokens(
                promptCap: 262_144, contextLength: 262_144,
                provisionedContextLength: 0
            ),
            0
        )
        // A disabled server cap still advertises the checkpoint/budget bound
        // (the engine still refuses above it), and nil only when nothing bounds it.
        XCTAssertEqual(
            ServerController.advertisedMaxPromptTokens(promptCap: Int.max, contextLength: 32_768),
            32_767
        )
        XCTAssertNil(
            ServerController.advertisedMaxPromptTokens(promptCap: Int.max, contextLength: nil)
        )
        // A constrained machine's KV budget lowers `max_prompt_tokens` below
        // the policy ceiling so `/v1/models` never over-promises what the
        // engine's preflight will refuse.
        XCTAssertEqual(
            ServerController.advertisedMaxPromptTokens(
                promptCap: 262_144, contextLength: 262_144, provisionedContextLength: 60_000
            ),
            59_999
        )
        XCTAssertEqual(
            ServerController.advertisedMaxPromptTokens(
                promptCap: 262_144, contextLength: 262_144, provisionedContextLength: 300_000
            ),
            262_143
        )
        // Generic slack of 64: max accepted prompt is provisioned - 64.
        XCTAssertEqual(
            ServerController.advertisedMaxPromptTokens(
                promptCap: 262_144, contextLength: 262_144,
                provisionedContextLength: 60_000, minimumPromptSlack: 64
            ),
            59_936
        )
    }

    func testServerAPIErrorFactoryStatuses() {
        XCTAssertEqual(ServerAPIError.badRequest("m").status, .badRequest)
        XCTAssertEqual(ServerAPIError.badRequest("m").wireType, .invalidRequest)
        XCTAssertNil(ServerAPIError.badRequest("m").code)
        XCTAssertEqual(ServerAPIError.unauthorized("m").status, .unauthorized)
        XCTAssertEqual(ServerAPIError.unauthorized("m").wireType, .authentication)
        XCTAssertEqual(ServerAPIError.requestTimeout("m").status, .requestTimeout)
        XCTAssertEqual(ServerAPIError.serviceUnavailable("m").status, .serviceUnavailable)
        XCTAssertEqual(ServerAPIError.serviceUnavailable("m").wireType, .overloaded)
        XCTAssertEqual(ServerAPIError.internalError("m").status, .internalServerError)
        XCTAssertEqual(ServerAPIError.internalError("m").wireType, .api)
    }

    /// A stop is a decision, not congestion: 409 is outside every SDK's retry
    /// set, so a client does not re-send the request the operator cancelled.
    /// OpenAI gets this server's `cancelled` type and code; Anthropic has no
    /// such type, so its envelope carries the nearest legal one.
    func testCancellationIsNotReportedAsCongestion() {
        let cancelled = ServerAPIError.cancelled("Generation cancelled")
        XCTAssertEqual(cancelled.status, .conflict)
        XCTAssertEqual(cancelled.wireType, .cancelled)
        XCTAssertEqual(cancelled.openAIWireType, "cancelled")
        XCTAssertEqual(cancelled.openAICode, "cancelled")
        XCTAssertEqual(cancelled.anthropicWireType, "api_error")
        XCTAssertEqual(cancelled.message, "Generation cancelled")
        // The genuinely-unavailable case keeps the retryable shape: a model that
        // is still loading is congestion the client may come back from.
        XCTAssertEqual(ServerAPIError.serviceUnavailable("m").openAIWireType, "overloaded_error")
    }

    func testKVCapacityRejectionCarriesContextLengthCode() {
        // A prompt that cannot fit the KV cache is a context-length error, not a
        // generic bad request: clients classify on the code. The message comes
        // from the real builder, so this also pins that a budget/reserve bind is
        // never reported as prompt length. 2,000 tokens against the 910 rows the
        // budget affords is that bind: the reserve was capped, not the prompt.
        let message = KVCacheProvisioning.capacityMessage(
            promptTokens: 2_000,
            provisioned: 910,
            affordableRows: 910,
            budgetGB: 0.25,
            precision: .fp16,
            isAgentSession: true,
            sessionFloor: 8_192,
            modelFootprintGB: 8.75,
            physicalGB: 16
        )
        let error = ServerAPIError.contextLengthExceeded(message)
        XCTAssertEqual(error.status, .badRequest)
        XCTAssertEqual(error.wireType, .invalidRequest)
        XCTAssertEqual(error.code, "context_length_exceeded")

        let envelope = try? JSONEncoder().encode(OpenAIErrorEnvelope(
            error: .init(message: error.message, type: error.wireType.rawValue, code: error.code)
        ))
        let json = envelope.flatMap { String(data: $0, encoding: .utf8) } ?? ""
        XCTAssertTrue(json.contains("\"code\":\"context_length_exceeded\""), "envelope lost the code: \(json)")
        XCTAssertFalse(
            error.message.contains("Prompt too long"),
            "the message must not blame prompt length for a budget/reserve bind"
        )
        XCTAssertTrue(error.message.contains("Prompt does not fit"), error.message)
        XCTAssertTrue(error.message.contains("capped by the budget to 910"), error.message)
    }

    func testLaunchErrorMappingClassifiesKVCapacityRejections() {
        let mapped = ServerController.wireLaunchError(CompletionLaunchError.promptTooLong("context does not fit"))
        XCTAssertEqual(mapped.status, .badRequest)
        XCTAssertEqual(mapped.wireType, .invalidRequest)
        XCTAssertEqual(mapped.code, "context_length_exceeded")

        // Engine-state failures stay 503: the client cannot fix them by editing
        // the request.
        let busy = ServerController.wireLaunchError(CompletionLaunchError.engineNotReady("busy"))
        XCTAssertEqual(busy.status, .serviceUnavailable)
        XCTAssertNil(busy.code)

        // A request-SHAPE failure that is not about length (an image the loaded
        // checkpoint cannot see, a malformed buffer, a marker/attachment
        // mismatch) is a 400 the caller can fix, not a 503 it would retry -- and
        // it must not borrow the `context_length_exceeded` code, which says
        // something else.
        let shape = ServerController.wireLaunchError(
            CompletionLaunchError.invalidRequest("an attached image cannot be seen")
        )
        XCTAssertEqual(shape.status, .badRequest)
        XCTAssertEqual(shape.wireType, .invalidRequest)
        XCTAssertNil(shape.code)
    }

    func testLevelCapableTurnsDefaultToHighWhenTheClientOmitsAnEffort() {
        // The Spark X2.6 template defaults to high and always emits the
        // instruction, so an API turn that omits the knob must not fall back to
        // the no-instruction variant the in-app path used to render.
        XCTAssertEqual(
            ServerController.resolvedThinkingEffort(requested: nil, thinkingEnabled: true, levelCapable: true),
            .high
        )
        XCTAssertEqual(
            ServerController.resolvedThinkingEffort(requested: .low, thinkingEnabled: true, levelCapable: true),
            .low
        )
        XCTAssertNil(
            ServerController.resolvedThinkingEffort(requested: .low, thinkingEnabled: false, levelCapable: true)
        )
        XCTAssertNil(
            ServerController.resolvedThinkingEffort(requested: .low, thinkingEnabled: true, levelCapable: false)
        )
    }

    /// A malformed client tool declaration (or a marker in a tool name) is the
    /// client's request error: it used to escape as an unwrapped
    /// `NemoChonkPromptError` and reach the router as HTTP 500.
    func testAMalformedToolDeclarationIsAClientErrorNotAServerError() {
        for error in [
            NemoChonkPromptError.emptyToolName,
            NemoChonkPromptError.invalidArgumentsJSON("[]"),
            NemoChonkPromptError.markerInToolName("x[IMG]"),
        ] {
            let mapped = ServerController.wireLaunchError(error)
            XCTAssertEqual(mapped.status, .badRequest, "\(error)")
            XCTAssertEqual(mapped.wireType, .invalidRequest, "\(error)")
            XCTAssertTrue(mapped.message.contains("Invalid tool declaration"), mapped.message)
        }
        let planning = ServerController.mappingPlanningError(
            NemoChonkPromptError.invalidArgumentsJSON("[]")
        )
        XCTAssertTrue(planning is ServerAPIError)
        XCTAssertEqual((planning as? ServerAPIError)?.status, .badRequest)

        let vision = ServerController.wireLaunchError(
            NemoChonkVisionError.gridTooLarge(rows: 56, columns: 1)
        )
        XCTAssertEqual(vision.status, .badRequest)
        XCTAssertTrue(
            vision.message.contains("could not be placed in the prompt"), vision.message
        )
    }
}
