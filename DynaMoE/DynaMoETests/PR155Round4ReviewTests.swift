//
//  PR155Round4ReviewTests.swift
//  DynaMoE
//
//  Regression tests for the fourth review round on PR #155 (at dcc68d4):
//  DeepSeek's 2-position boundary, empty relay lists producing no pre-flight
//  suffix, the delivered-report filter shared with production, Inkling cached
//  graph budget reuse, advertised Inkling context length, OpenAI SSE failure
//  mapping preservation, hard-trim pairing under a tiny per-message budget,
//  overflow-safe window conversion, and the cached-above-cap DeepSeek clamp.
//

import XCTest
@testable import DynaMoE

@MainActor
final class LocalPreflightRelaySuffixTests: XCTestCase {

    /// The guard in `relayToolResponseSuffix` must be on the report list, not
    /// on the framed text: ChatML/Ling/Spark formatters emit a non-empty role
    /// frame (with an assistant prefix) even for zero responses, so testing
    /// the output for emptiness injected an empty turn into every rebuilt
    /// prompt of a tool continuation with no completed subagents.
    func testEmptyRelayResponsesNeverProduceASuffix() {
        var framingCalls = 0
        let suffix = LocalPromptContinuation.relayToolResponseSuffix(reports: []) { reports in
            framingCalls += 1
            return "framed \(reports.count)"
        }
        XCTAssertNil(suffix)
        XCTAssertEqual(framingCalls, 0, "an empty relay list must not even frame")

        // What the three affected formatters return for zero responses is NOT
        // empty -- this is the condition the old `.isEmpty` guard tripped on.
        XCTAssertFalse(AgentHarness.shared.formatToolResponseTurn(
            responses: [], includeThinkSuffix: true
        ).isEmpty)
        XCTAssertFalse(AgentHarness.shared.formatLingToolResponseTurn(
            responses: [], thinkingEnabled: true
        ).isEmpty)
        XCTAssertFalse(AgentHarness.shared.formatSparkToolResponseTurn(
            responses: [], includeAssistantPrefix: true, thinkingEnabled: true
        ).isEmpty)
    }

    func testNonEmptyRelayResponsesAreFramedOnceAndDeliverTheirMarker() {
        let runId = UUID()
        let report = "[SUBAGENT_RESULT] id=\(runId.uuidString) status=completed role=researcher\nReport body"
        var seen: [[String]] = []
        let suffix = LocalPromptContinuation.relayToolResponseSuffix(reports: [report]) { reports in
            seen.append(reports)
            return "<framed>\(reports.joined(separator: "|"))</framed>"
        }
        XCTAssertEqual(seen, [[report]])
        XCTAssertEqual(suffix?.kind, .toolResponse)
        XCTAssertEqual(suffix?.text, "<framed>\(report)</framed>")
        XCTAssertTrue(suffix.map {
            LocalPromptContinuation.promptDeliversReports($0.text, reports: [report])
        } ?? false)
    }

    /// `deliveredReports` is the production rule both the pre-flight filter and
    /// the post-launch marking use: only reports the prompt actually contains.
    func testDeliveredReportsKeepsOnlyReportsPresentInThePrompt() {
        let id1 = UUID()
        let id2 = UUID()
        let r1 = "[SUBAGENT_RESULT] id=\(id1.uuidString) status=completed role=researcher\nA"
        let r2 = "[SUBAGENT_RESULT] id=\(id2.uuidString) status=completed role=researcher\nB"
        let prompt = "history ... \(r1) ... tail"
        XCTAssertEqual(LocalPromptContinuation.deliveredReports([r1, r2], in: prompt), [r1])
        XCTAssertTrue(LocalPromptContinuation.promptDeliversReports(prompt, reports: [r1]))
        XCTAssertFalse(LocalPromptContinuation.promptDeliversReports(prompt, reports: [r1, r2]))
        XCTAssertEqual(
            LocalPromptContinuation.deliveredReports(["not a relay report"], in: "not a relay report"),
            []
        )
        // A rebuild re-attaches earlier reports but must not duplicate the
        // ones this step's own suffix already carries.
        XCTAssertEqual(
            LocalPromptContinuation.reportsNotAlreadyPresent(
                [r1, r2], inPrompt: "base", suffixText: prompt
            ),
            [r2]
        )
        XCTAssertEqual(
            LocalPromptContinuation.reportsNotAlreadyPresent(
                [r1, r2], inPrompt: "base", suffixText: "nothing"
            ),
            [r1, r2]
        )
        // A report already in the rendered base prompt (e.g. a start-of-turn
        // `isPromptOnly` relay row) is NOT re-attached either.
        XCTAssertEqual(
            LocalPromptContinuation.reportsNotAlreadyPresent(
                [r1, r2], inPrompt: prompt, suffixText: "nothing"
            ),
            [r2]
        )
    }
}

final class DeepSeekContextBoundaryRound4Tests: XCTestCase {

    /// The provisioning rule must never return a cached length above the cap.
    func testProvisioningClampsACachedLengthToTheCap() {
        XCTAssertEqual(
            DeepSeekV41ContextProvisioning.contextLength(
                needed: 10, cached: 1_048_576, cap: 32_768
            ),
            32_768
        )
        XCTAssertEqual(
            DeepSeekV41ContextProvisioning.contextLength(
                needed: 10, cached: 32_768, cap: 32_768
            ),
            32_768
        )
        XCTAssertEqual(
            DeepSeekV41ContextProvisioning.contextLength(
                needed: 40_000, cached: 32_768, cap: 262_144
            ),
            65_536
        )
    }

    /// When the provisioned budget cannot accept even a one-token prompt,
    /// `/v1/models` advertises 0 rather than promising a prompt the engine
    /// refuses.
    func testAdvertisedBoundIsZeroWhenNothingFits() {
        XCTAssertEqual(
            ServerController.advertisedMaxPromptTokens(
                promptCap: 262_144, contextLength: 1,
                provisionedContextLength: 1, minimumPromptSlack: 1
            ),
            0
        )
        XCTAssertEqual(
            ServerController.advertisedMaxPromptTokens(
                promptCap: 262_144, contextLength: 64,
                provisionedContextLength: 64, minimumPromptSlack: 64
            ),
            0
        )
    }

    /// DeepSeek reserves one position past the prompt in its runner, so the
    /// advertised/pre-flight boundary is `limit - 2` -- the largest prompt that
    /// still generates one token.
    func testAdvertisedBoundaryLeavesOneGeneratedToken() {
        var ds = ModelConfig()
        ds.modelType = "deepseek_v41"
        let slack = ServerController.minimumPromptSlack(config: ds)
        XCTAssertEqual(slack, 2)
        XCTAssertEqual(
            ServerController.advertisedMaxPromptTokens(
                promptCap: Int.max, contextLength: 1_048_576,
                provisionedContextLength: 1_048_576,
                minimumPromptSlack: slack
            ),
            1_048_574
        )
        XCTAssertFalse(LocalContextPolicy.shouldCompact(
            promptTokens: 1_048_574, window: 1_048_576, minimumPromptSlack: slack
        ))
        XCTAssertTrue(LocalContextPolicy.shouldCompact(
            promptTokens: 1_048_575, window: 1_048_576, minimumPromptSlack: slack
        ))
        XCTAssertEqual(
            LocalContextPolicy.effectiveReplyTokens(
                requested: 8_192, promptTokens: 1_048_574, window: 1_048_576,
                minimumPromptSlack: slack, reservesLastPosition: true
            ),
            1
        )
    }
}

final class InklingCachedGraphBudgetRound4Tests: XCTestCase {

    func testOversizedCachedInklingGraphIsNotReusedAfterABudgetDrop() {
        XCTAssertFalse(CompletionEngine.inklingCachedGraphIsReusable(
            cachedContextLength: 1_048_576, plannedContextLength: 262_144
        ))
        XCTAssertFalse(CompletionEngine.inklingCachedGraphIsReusable(
            cachedContextLength: 262_144, plannedContextLength: 1_048_576
        ))
        XCTAssertTrue(CompletionEngine.inklingCachedGraphIsReusable(
            cachedContextLength: 262_144, plannedContextLength: 262_144
        ))
        XCTAssertFalse(CompletionEngine.inklingCachedGraphIsReusable(
            cachedContextLength: 0, plannedContextLength: 0
        ))
    }
}

final class AdvertisedModelContextLengthRound4Tests: XCTestCase {

    private func writeConfig(_ json: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("PR155AdvCtx-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        try Data(json.utf8).write(to: dir.appendingPathComponent("config.json"))
        return dir
    }

    /// Inkling 2's window lives in `text_config.model_max_length`, not
    /// `max_position_embeddings`; `/v1/models`'s `context_length` must read it
    /// rather than the 262,144 fallback.
    func testInklingAdvertisedContextUsesItsOwnConfigWindow() throws {
        let json = Inkling2ConfigTests.smallJSON.replacingOccurrences(
            of: "\"model_max_length\": 4096", with: "\"model_max_length\": 1048576"
        )
        let dir = try writeConfig(json)
        var config = ModelConfig()
        config.modelType = "inkling2_loop"
        config.architectures = ["Inkling2LoopForConditionalGeneration"]
        XCTAssertEqual(
            CompletionEngine.advertisedModelContextLength(config: config, modelPath: dir.path),
            1_048_576
        )
        // ModelConfig's own fallback is deliberately unchanged (policy/Settings
        // never read the tokenizer field).
        XCTAssertEqual(config.effectiveMaxPositionEmbeddings, 262_144)
    }

    func testGenericAdvertisedContextUsesItsDeclaredWindow() {
        var qwen = ModelConfig()
        qwen.modelType = "qwen3"
        qwen.maxPositionEmbeddings = 131_072
        XCTAssertEqual(
            CompletionEngine.advertisedModelContextLength(config: qwen, modelPath: nil),
            131_072
        )
        var nilDeclared = ModelConfig()
        nilDeclared.modelType = "qwen3"
        XCTAssertEqual(
            CompletionEngine.advertisedModelContextLength(config: nilDeclared, modelPath: nil),
            262_144
        )
    }
}

final class OpenAIStreamingFailureMappingTests: XCTestCase {

    /// The new promptTooLong classification must not change the SSE frame of
    /// unrelated failures: ordinary failures stay `server_error` with no code,
    /// cancellations stay `cancelled` with no code.
    func testPromptTooLongIsClassifiedButOtherFailuresKeepTheirStreamingFrame() {
        let prompt = TurnFailure(kind: .promptTooLong, message: "too long", cancelled: false)
        let p = ServerController.openAIStreamingFailure(prompt)
        XCTAssertEqual(p.message, "too long")
        XCTAssertEqual(p.type, "invalid_request_error")
        XCTAssertEqual(p.code, "context_length_exceeded")

        let ordinary = TurnFailure(kind: .forwardPassFailed, message: "boom", cancelled: false)
        let o = ServerController.openAIStreamingFailure(ordinary)
        XCTAssertEqual(o.message, "boom")
        XCTAssertEqual(o.type, "server_error")
        XCTAssertNil(o.code)

        let cancelled = TurnFailure(kind: .forwardPassFailed, message: "stopped", cancelled: true)
        let c = ServerController.openAIStreamingFailure(cancelled)
        XCTAssertEqual(c.message, TurnExecutionQueue.cancelledDuringTheTurn)
        XCTAssertEqual(c.type, "cancelled")
        XCTAssertNil(c.code)
    }
}

final class HeadlessLoopRound4Tests: XCTestCase {

    /// A huge recorded cloud window must not trap in the Double→Int conversion;
    /// any window this large already yields the historical 160,000-char cap.
    func testHugeContextWindowDoesNotTrapAndKeepsTheHistoricalCap() {
        XCTAssertEqual(HeadlessAgentLoop.contextCharacterBudget(forContextWindow: Int.max), 160_000)
        XCTAssertEqual(HeadlessAgentLoop.contextCharacterBudget(forContextWindow: 1_000_000), 160_000)
        XCTAssertEqual(HeadlessAgentLoop.contextCharacterBudget(forContextWindow: 1_000_001), 160_000)
    }
}

@MainActor
final class PreflightParkRound4Tests: XCTestCase {

    /// `TurnStore.begin(isContinuation: true)` must build a tool set when the
    /// standing record (an ordinary park) has none — the fallback added for
    /// step-0 pre-flight parks is otherwise never exercised.
    func testBeginFromAParkWithoutAToolSetBuildsOne() {
        var store = TurnStore()
        let chat = UUID()
        _ = store.park(sessionId: chat, kind: .localWeights, runsAgentLoop: true)
        XCTAssertNil(store.toolSet(for: chat))
        _ = store.begin(
            sessionId: chat, isContinuation: true, kind: .localWeights,
            runsAgentLoop: true, agentMode: .code
        )
        XCTAssertNotNil(store.toolSet(for: chat))
    }
}
