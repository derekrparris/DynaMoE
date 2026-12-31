//
//  PR155Round6ReviewTests.swift
//  DynaMoE
//
//  Regression tests for the sixth review round on PR #155 (at 8a6259a):
//  start-of-turn relay reports not duplicated on a pre-flight rebuild (driven
//  through the real `renderLocalWeightsPrompt` body and the real compaction
//  boundary), `/v1/models` served-id and text/vision bound mapping, persistent
//  runner-side `promptTooLong` transcript trace, AFM/cloud guards on
//  `localToolOutputContextWindow`, Inkling 2 cached-graph release before
//  replacement, overflow-safe `effectiveReplyTokens`, `TurnStore` live-identity
//  pruning, and removal of dead `LocalContinuationSuffix` surface.
//

import XCTest
@testable import DynaMoE

@MainActor
final class PreflightRelayDedupRound6Tests: XCTestCase {

    private let dialect = DeepSeekV41PromptDialect()

    private func chatMLConfig() -> ModelConfig {
        var config = ModelConfig()
        config.modelType = "qwen3"
        config.architectures = ["Qwen3ForCausalLM"]
        return config
    }

    private func nemoConfig() -> ModelConfig {
        var config = ModelConfig()
        config.modelType = "mistral_large5"
        config.architectures = ["MistralLarge5ForConditionalGeneration"]
        return config
    }

    private func report(_ id: UUID, _ body: String) -> String {
        "[SUBAGENT_RESULT] id=\(id.uuidString) status=completed role=researcher\n\(body)"
    }

    /// Renders `session` through the REAL `renderLocalWeightsPrompt` body the
    /// pre-flight rebuild calls, then runs the REAL rebuild composition.
    private func renderAndRebuild(
        session: ChatSession,
        recordedReports: [String],
        relayedReports: [String],
        continuationSuffix: LocalContinuationSuffix?,
        config: ModelConfig,
        excludingMessageId: UUID? = nil
    ) -> (rendered: String, rebuilt: String, deliverable: [String]) {
        let rendered = ContentView.renderLocalWeightsPrompt(
            session: session,
            historyMessages: session.messages.filter { $0.id != excludingMessageId },
            sessionMode: .code,
            sendRunsAgentLoop: false,
            sessionModelName: nil,
            modelSupportsThinking: false,
            thinkingEnabled: false,
            thinkingEffortLevel: nil,
            userSystemPrompt: "You are a helpful assistant.",
            modelConfig: config,
            summary: nil,
            activeLoadedModelPath: nil,
            defaultAgentToolsEnabled: false,
            workingDirectory: nil,
            toolSet: nil,
            nemoChonkEffortLevel: nil,
            promptDialect: dialect
        ).prompt
        let result = ContentView.rebuiltLocalPreflightPrompt(
            renderedPrompt: rendered,
            recordedReports: recordedReports,
            relayedReports: relayedReports,
            continuationSuffix: continuationSuffix,
            modelConfig: config,
            modelSupportsThinking: false,
            thinkingEnabled: false,
            promptDialect: dialect
        )
        return (rendered, result.prompt, result.deliverableReports)
    }

    /// Finding 1: a start-of-turn relay report lives in an `isPromptOnly` user
    /// row that `renderLocalWeightsPrompt` renders into the base prompt. The
    /// pre-flight rebuild must NOT attach it a second time as an "Earlier
    /// delegated-subagent report(s)" directive, while a mid-run report that
    /// never entered `messages` IS still re-attached.
    func testStartOfTurnRelayReportInHistoryIsNotDuplicatedOnRebuild() {
        let startId = UUID()
        let midRunId = UUID()
        let startReport = report(startId, "Start-of-turn finding: alpha")
        let midRunReport = report(midRunId, "Mid-run finding: beta")

        // The exact row `insertStartOfTurnSubagentRelay` writes.
        let relayRow = ChatMessage(
            role: .user,
            content: LocalSubagentRelay.directive(reports: [startReport]),
            isPromptOnly: true
        )
        let userRow = ChatMessage(role: .user, content: "Please continue the investigation.")
        let placeholder = ChatMessage(role: .assistant, content: "", isThinking: true)
        let session = ChatSession(messages: [relayRow, userRow, placeholder])

        let out = renderAndRebuild(
            session: session,
            recordedReports: [startReport, midRunReport],
            relayedReports: [midRunReport],
            continuationSuffix: nil,
            config: chatMLConfig(),
            excludingMessageId: placeholder.id
        )

        // Precondition: the real renderer DOES render the hidden prompt-only row.
        XCTAssertTrue(
            out.rendered.contains("[SUBAGENT_RESULT] id=\(startId.uuidString)"),
            "renderLocalWeightsPrompt must render isPromptOnly relay rows into the prompt"
        )
        XCTAssertFalse(out.rendered.contains(midRunReport))

        // The start-of-turn report appears EXACTLY ONCE in the rebuilt prompt;
        // the mid-run report is re-attached exactly once.
        let startMarker = "[SUBAGENT_RESULT] id=\(startId.uuidString)"
        let midMarker = "[SUBAGENT_RESULT] id=\(midRunId.uuidString)"
        XCTAssertEqual(
            out.rebuilt.components(separatedBy: startMarker).count - 1, 1,
            "start-of-turn relay report must not be duplicated by pre-flight rebuild: \(out.rebuilt)"
        )
        XCTAssertEqual(out.rebuilt.components(separatedBy: midMarker).count - 1, 1)
        XCTAssertTrue(out.rebuilt.contains("Earlier delegated-subagent report(s)"))
        XCTAssertTrue(out.rebuilt.contains("Mid-run finding: beta"))
        // The earlier-reports directive must carry ONLY the mid-run report,
        // never the start-of-turn report already in history.
        guard let directiveRange = out.rebuilt.range(of: "Earlier delegated-subagent report(s)") else {
            return XCTFail("missing earlier-reports directive for the mid-run report")
        }
        let tail = String(out.rebuilt[directiveRange.lowerBound...])
        XCTAssertFalse(tail.contains(startMarker), tail)
        XCTAssertEqual(out.deliverable, [midRunReport])

        // A continuation suffix that ALSO carries the start-of-turn report must
        // not cause a second copy either.
        let suffix = LocalPromptContinuation.relayToolResponseSuffix(
            reports: [startReport],
            framing: { AgentHarness.shared.formatToolResponseTurn(responses: $0, includeAssistantPrefix: true) }
        )
        let withSuffix = renderAndRebuild(
            session: session,
            recordedReports: [startReport],
            relayedReports: [startReport],
            continuationSuffix: suffix,
            config: chatMLConfig(),
            excludingMessageId: placeholder.id
        )
        // Base prompt carries one copy (the start-of-turn row) and the step's
        // own continuation suffix carries its live copy; the rebuild adds NO
        // third copy via an earlier-reports directive.
        XCTAssertEqual(withSuffix.rebuilt.components(separatedBy: startMarker).count - 1, 2)
        XCTAssertFalse(withSuffix.rebuilt.contains("Earlier delegated-subagent report(s)"))
        XCTAssertEqual(withSuffix.deliverable, [startReport])
    }

    /// When compaction evicts the start-of-turn `isPromptOnly` row (or when it
    /// is not in `kept`), `localPreflightSnapshot` keeps it out of the summary
    /// and `messagesAdded` carries it forward — and if it is absent from the
    /// rebuilt base prompt, `rebuiltLocalPreflightPrompt` restores it once.
    func testPromptOnlyRelayRowSurvivesCompactionSnapshotAndIsRestoredIfMissing() throws {
        let startId = UUID()
        let startReport = report(startId, "Carried start-of-turn report")
        let relayRow = ChatMessage(
            role: .user,
            content: LocalSubagentRelay.directive(reports: [startReport]),
            isPromptOnly: true
        )
        var messages: [ChatMessage] = [relayRow]
        for i in 0..<14 {
            messages.append(ChatMessage(role: .user, content: "user turn \(i)"))
            messages.append(ChatMessage(role: .assistant, content: "assistant reply \(i)"))
        }
        let placeholder = ChatMessage(role: .assistant, content: "", isThinking: true)
        messages.append(placeholder)

        let snapshot = ContentView.localPreflightSnapshot(
            messages: messages, excludingMessageId: placeholder.id
        )
        XCTAssertFalse(snapshot.contains { $0.id == relayRow.id }, "prompt-only row is not summarized")
        XCTAssertFalse(snapshot.contains { $0.id == placeholder.id })
        XCTAssertEqual(snapshot.count, 28)

        let plan = try XCTUnwrap(CloudCompactionBoundary.plan(messages: snapshot, keepRecentMessages: 8))
        // Simulate `summarizeAndRewriteLocalHistory`'s rewrite: compacted card +
        // surviving kept + carried rows added since the snapshot.
        let liveAfterRewrite = ChatSession.compactedHistory(
            summary: "Earlier user turns discussed the task.",
            recap: "Working on the investigation.",
            evictedMessageCount: 20
        ) + plan.kept + ChatSession.messagesAdded(
            to: [relayRow] + plan.kept + [placeholder],
            since: snapshot,
            excluding: [placeholder.id]
        )
        XCTAssertTrue(liveAfterRewrite.contains { $0.id == relayRow.id }, "relay row carried forward")

        // If the relay row is NOT in the rebuilt prompt (e.g. removed), the
        // recorded report is restored exactly once.
        var session = ChatSession(messages: plan.kept + [placeholder])
        session.rollingSummary = "Summary"
        let out = renderAndRebuild(
            session: session,
            recordedReports: [startReport],
            relayedReports: [],
            continuationSuffix: nil,
            config: chatMLConfig(),
            excludingMessageId: placeholder.id
        )
        XCTAssertEqual(out.rebuilt.components(separatedBy: "[SUBAGENT_RESULT] id=\(startId.uuidString)").count - 1, 1)
    }

    /// NemoChonk's template has no assistant prefix; the dedup rule is
    /// template-independent because it matches the `[SUBAGENT_RESULT] id=`
    /// marker in the rendered prompt.
    func testStartOfTurnRelayDedupAlsoHoldsOnNemoChonk() {
        let startId = UUID()
        let startReport = report(startId, "Nemo start-of-turn body")
        let relayRow = ChatMessage(
            role: .user,
            content: LocalSubagentRelay.directive(reports: [startReport]),
            isPromptOnly: true
        )
        let userRow = ChatMessage(role: .user, content: "Next step")
        var session = ChatSession(messages: [relayRow, userRow])
        session.rollingSummary = "Prior summary"
        let out = renderAndRebuild(
            session: session,
            recordedReports: [startReport],
            relayedReports: [startReport],
            continuationSuffix: nil,
            config: nemoConfig()
        )
        XCTAssertEqual(
            out.rebuilt.components(separatedBy: "[SUBAGENT_RESULT] id=\(startId.uuidString)").count - 1,
            1,
            out.rebuilt
        )
        XCTAssertEqual(out.deliverable, [startReport])
    }
}

@MainActor
final class ToolWindowAndTurnPruningRound6Tests: XCTestCase {

    private func window(
        for session: ChatSession?,
        installedModelPath: String? = "/models/local-A",
        installedIsCloud: Bool = false,
        loadedEngineModelPath: String? = "/models/local-A",
        provisioned: Int = 65_536
    ) -> Int? {
        ContentView.localToolOutputContextWindow(
            for: session,
            installedModelPath: installedModelPath,
            installedIsCloud: installedIsCloud,
            loadedEngineModelPath: loadedEngineModelPath,
            provisionedWindow: { _ in provisioned }
        )
    }

    /// Finding 4: AFM conversations (pinned by path, pinned by id, or unpinned
    /// while AFM is installed) must get nil, never the loaded local checkpoint's
    /// window. Cloud and unresolved-cloud conversations get nil too.
    func testLocalToolOutputWindowIsNilForAFMAndCloudConversations() {
        let afmByPath = ChatSession(
            selectedModelId: AppleFoundationModelService.modelId,
            selectedModelPath: AppleFoundationModelService.modelPath
        )
        XCTAssertNil(window(for: afmByPath))

        let afmByIdOnly = ChatSession(selectedModelId: AppleFoundationModelService.modelId)
        XCTAssertNil(window(for: afmByIdOnly))

        let unpinnedWithAFMInstalled = ChatSession()
        XCTAssertNil(window(
            for: unpinnedWithAFMInstalled,
            installedModelPath: AppleFoundationModelService.modelPath
        ))
        XCTAssertNil(window(
            for: nil,
            installedModelPath: AppleFoundationModelService.modelPath
        ))

        let cloudPath = CloudModelAddress.sentinelPath(providerId: "openai", providerModelId: "gpt-5")
        let cloudSession = ChatSession(selectedModelId: nil, selectedModelPath: cloudPath)
        XCTAssertNil(window(for: cloudSession))

        let unpinnedWithCloudInstalled = ChatSession()
        XCTAssertNil(window(
            for: unpinnedWithCloudInstalled,
            installedModelPath: "cloud://openai/gpt-5",
            installedIsCloud: true
        ))

        // Unresolved cloud selection (unknown provider id) must not fall through.
        let unresolved = ChatSession(
            selectedModelId: "cloud-model-nonexistentprovider-foo",
            selectedModelPath: nil
        )
        XCTAssertNil(window(for: unresolved))
    }

    func testLocalToolOutputWindowStillReturnsLoadedWindowForMatchingLocalWeights() {
        let local = ChatSession(
            selectedModelId: "local-A",
            selectedModelPath: "/models/local-A"
        )
        XCTAssertEqual(window(for: local), 65_536)
        // Local-pinned chat while AFM is globally installed: still local weights.
        XCTAssertEqual(window(
            for: local,
            installedModelPath: AppleFoundationModelService.modelPath
        ), 65_536)
        // Pinned to a DIFFERENT local checkpoint than the loaded engine: nil.
        let otherLocal = ChatSession(selectedModelPath: "/models/local-B")
        XCTAssertNil(window(for: otherLocal))
    }

    /// Nit: `pruneLocalTurnState` must prune against live records/parks, not
    /// `TurnStore.identities` (which `end` deliberately retains).
    func testLiveAgentTurnIdsDropsEndedRunsEvenThoughIdentitiesSurvive() {
        var store = TurnStore()
        let sessionId = UUID()
        let turnId = store.continueIdentity(sessionId: sessionId, isContinuation: false)
        _ = store.begin(
            sessionId: sessionId, isContinuation: false,
            kind: .localWeights, runsAgentLoop: true, agentMode: .code
        )
        XCTAssertEqual(ContentView.liveAgentTurnIds(in: store), [turnId])

        store.end(sessionId)
        // `identities` still holds the ended run's identity...
        XCTAssertEqual(store.identity(sessionId)?.agentTurnId, turnId)
        // ...but live pruning ids do NOT, so its pre-flight count / relay cache
        // entries are pruned immediately on end.
        XCTAssertTrue(ContentView.liveAgentTurnIds(in: store).isEmpty)

        // A parked pre-flight IS live.
        _ = store.parkForPreflight(sessionId: sessionId, kind: .localWeights, runsAgentLoop: true)
        XCTAssertEqual(ContentView.liveAgentTurnIds(in: store), [turnId])
    }

    /// Nit: `effectiveReplyTokens` must not trap on `promptTokens = Int.max`.
    func testEffectiveReplyTokensIsOverflowSafeForExtremePromptCounts() {
        XCTAssertEqual(
            LocalContextPolicy.effectiveReplyTokens(
                requested: 8_192, promptTokens: Int.max, window: 32_768,
                minimumPromptSlack: 1, reservesLastPosition: false
            ),
            1
        )
        // headroom = Int.max - Int.max = 0 < slack 64 -> 1 (no overflow trap).
        XCTAssertEqual(
            LocalContextPolicy.effectiveReplyTokens(
                requested: 8_192, promptTokens: Int.max, window: Int.max,
                minimumPromptSlack: 64, reservesLastPosition: false
            ),
            1
        )
        // headroom = 10, reservesLastPosition -> min(8192, 10 - 1) = 9.
        XCTAssertEqual(
            LocalContextPolicy.effectiveReplyTokens(
                requested: 8_192, promptTokens: Int.max - 10, window: Int.max,
                minimumPromptSlack: 1, reservesLastPosition: true
            ),
            9
        )
        // Large headroom near Int.max still returns the requested budget.
        XCTAssertEqual(
            LocalContextPolicy.effectiveReplyTokens(
                requested: 8_192, promptTokens: Int.max - 10_000, window: Int.max,
                minimumPromptSlack: 1, reservesLastPosition: true
            ),
            8_192
        )
        // Negative promptTokens clamps to 0 without overflowing.
        XCTAssertEqual(
            LocalContextPolicy.effectiveReplyTokens(
                requested: 8_192, promptTokens: Int.min, window: 32_768,
                minimumPromptSlack: 1, reservesLastPosition: false
            ),
            8_192
        )
    }

    /// Nit: `LocalContinuationSuffix.directive("")` returns nil so an empty
    /// directive never becomes a non-empty turn, and there is no `.empty`
    /// singleton or unread `opensAssistantTurn` payload.
    func testDirectiveSuffixFactoryReturnsNilForEmptyText() {
        XCTAssertNil(LocalContinuationSuffix.directive(""))
        let suffix = LocalContinuationSuffix.directive("hello")
        XCTAssertEqual(suffix?.text, "hello")
        XCTAssertEqual(suffix?.kind, .directive)
    }
}

final class InklingCachedGraphReleaseRound6Tests: XCTestCase {

    /// Finding 5: any mismatch in path, context length or KV storage (or a
    /// host forward that is not being kept) makes the cached half non-reusable,
    /// which is the exact predicate `launchTurn` uses to drop the old cached
    /// references BEFORE building the replacement.
    func testCachedForwardReuseRequiresExactMatch() {
        XCTAssertTrue(CompletionEngine.inklingCachedForwardIsReusable(
            cachedPath: "/m/a", cachedContextLength: 65_536, cachedStorage: .float32,
            snapshotPath: "/m/a", plannedContextLength: 65_536, storage: .float32
        ))
        // Storage change (float32 -> int8) must NOT reuse.
        XCTAssertFalse(CompletionEngine.inklingCachedForwardIsReusable(
            cachedPath: "/m/a", cachedContextLength: 65_536, cachedStorage: .float32,
            snapshotPath: "/m/a", plannedContextLength: 65_536, storage: .int8
        ))
        // Budget change (context length change) must NOT reuse.
        XCTAssertFalse(CompletionEngine.inklingCachedForwardIsReusable(
            cachedPath: "/m/a", cachedContextLength: 131_072, cachedStorage: .float32,
            snapshotPath: "/m/a", plannedContextLength: 65_536, storage: .float32
        ))
        XCTAssertFalse(CompletionEngine.inklingCachedForwardIsReusable(
            cachedPath: "/m/b", cachedContextLength: 65_536, cachedStorage: .float32,
            snapshotPath: "/m/a", plannedContextLength: 65_536, storage: .float32
        ))
        XCTAssertFalse(CompletionEngine.inklingCachedForwardIsReusable(
            cachedPath: nil, cachedContextLength: nil, cachedStorage: nil,
            snapshotPath: "/m/a", plannedContextLength: 65_536, storage: .float32
        ))
    }

    func testCachedDeviceReuseRequiresHostForwardKeptAndMatchingHost() {
        let cachedPath: String? = "/m/a"
        let cachedContextLength: Int? = 65_536
        let cachedStorage: Inkling2KVStorage? = .float32
        XCTAssertTrue(CompletionEngine.inklingCachedDeviceIsReusable(
            hostForwardKept: true,
            cachedPath: cachedPath, cachedContextLength: cachedContextLength,
            cachedStorage: cachedStorage,
            snapshotPath: "/m/a", plannedContextLength: 65_536, storage: .float32,
            executorHostMatchesCachedForward: true
        ))
        // Host forward rebuilt -> device half must NOT be reused.
        XCTAssertFalse(CompletionEngine.inklingCachedDeviceIsReusable(
            hostForwardKept: false,
            cachedPath: cachedPath, cachedContextLength: cachedContextLength,
            cachedStorage: cachedStorage,
            snapshotPath: "/m/a", plannedContextLength: 65_536, storage: .float32,
            executorHostMatchesCachedForward: true
        ))
        // Executor bound to a different host graph -> must NOT be reused.
        XCTAssertFalse(CompletionEngine.inklingCachedDeviceIsReusable(
            hostForwardKept: true,
            cachedPath: cachedPath, cachedContextLength: cachedContextLength,
            cachedStorage: cachedStorage,
            snapshotPath: "/m/a", plannedContextLength: 65_536, storage: .float32,
            executorHostMatchesCachedForward: false
        ))
    }
}

@MainActor
final class RunnerRefusalAndModelsRouteRound6Tests: XCTestCase {

    /// Finding 3: a runner-side `.promptTooLong` failure writes its message
    /// (including the remedy) into the assistant placeholder's content, clears
    /// `isThinking` and `prefillStatus`, and leaves a persistent trace.
    func testRunnerPromptTooLongWritesPersistentMessageIntoPlaceholder() {
        let placeholderId = UUID()
        var messages = [
            ChatMessage(role: .user, content: "A very long prompt"),
            ChatMessage(
                id: placeholderId, role: .assistant, content: "",
                isThinking: true, prefillStatus: "Prefilling…"
            ),
        ]

        let runnerError = DeepSeekV41TurnError.promptTooLong(promptTokens: 300_000, limit: 262_144)
        let failure = TurnFailure.fromRunnerError(
            runnerError,
            familyLabel: "DeepSeek V4.1",
            fallbackPrefix: "❌ DeepSeek V4.1 turn failed: ",
            isCancelled: false
        )
        XCTAssertEqual(failure.kind, .promptTooLong)
        XCTAssertFalse(failure.cancelled)

        let updated = ContentView.applyRunnerFailureToPlaceholder(
            failure, messageId: placeholderId, in: &messages
        )
        XCTAssertTrue(updated)
        XCTAssertEqual(messages[1].content, failure.message)
        XCTAssertTrue(messages[1].content.contains("positions for this prompt"))
        XCTAssertTrue(messages[1].content.contains("Shorten the prompt or the attachments"))
        XCTAssertFalse(messages[1].isThinking)
        XCTAssertNil(messages[1].prefillStatus)

        // StatusNotice's pill auto-dismisses (6 s); the transcript content does not.
        XCTAssertTrue(StatusNotice.Kind.warning.autoDismisses)
        XCTAssertFalse(messages[1].content.isEmpty)

        // Non-promptTooLong failures keep their existing pill-only behavior.
        var other = [ChatMessage(role: .assistant, content: "partial", isThinking: true, prefillStatus: "x")]
        let otherId = other[0].id
        let prefillFailure = TurnFailure(
            kind: .prefillFailed, message: "❌ Ingestion failed during prefill.", cancelled: false
        )
        XCTAssertTrue(ContentView.applyRunnerFailureToPlaceholder(
            prefillFailure, messageId: otherId, in: &other
        ))
        XCTAssertEqual(other[0].content, "partial")
        XCTAssertFalse(other[0].isThinking)
        XCTAssertNil(other[0].prefillStatus)

        // Missing message id / missing row is a safe no-op.
        XCTAssertFalse(ContentView.applyRunnerFailureToPlaceholder(
            failure, messageId: nil, in: &messages
        ))
        XCTAssertFalse(ContentView.applyRunnerFailureToPlaceholder(
            failure, messageId: UUID(), in: &messages
        ))
    }

    /// Finding 2: `/v1/models` publishes `info.servedID` (the repository short
    /// name via `ModelServingID`, not the snapshot commit hash) and the
    /// text-only / image-bearing bounds computed from one snapshot. This is
    /// the exact mapping `OpenAIModelList.entry(for:...)` and
    /// `ServerController.advertisedModelLimits` run on the live route, verified
    /// here without the opt-in 475 GiB checkpoint gate so it always executes.
    func testModelsEntryPublishesServedIDAndSeparateTextAndVisionBounds() throws {
        let snapshotPath = "/Users/test/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170"
        let expectedServedID = ModelServingID.servedID(
            from: snapshotPath, fallback: "1bae0e1088993b9b82de08f59de5be5a34e42170"
        )
        XCTAssertEqual(expectedServedID, "DeepSeek-V4.1-Flash-1017")
        XCTAssertNotEqual(expectedServedID, "1bae0e1088993b9b82de08f59de5be5a34e42170")

        let info = CompletionEngine.LoadedModelInfo(
            displayName: "1bae0e1088993b9b82de08f59de5be5a34e42170",
            path: snapshotPath,
            supportsThinking: true,
            supportsThinkingLevels: true,
            supportsVision: true,
            visionCost: nil,
            toolResultsNameTheTool: false,
            weightsSizeGB: 475
        )
        XCTAssertEqual(info.servedID, expectedServedID)
        XCTAssertEqual(info.displayName, "1bae0e1088993b9b82de08f59de5be5a34e42170")

        // DeepSeek V4.1: slack 2, ceiling 1,048,576, provisioned 262,144, vision 262,144.
        // The server cap (262,144) is inclusive and not reduced by slack, while
        // the engine bounds subtract slack -> min(262144, 1048574, 262142) = 262142.
        let limits = ServerController.advertisedModelLimits(
            promptCap: 262_144,
            contextLength: 1_048_576,
            provisionedContextLength: 262_144,
            visionProvisionedContextLength: 262_144,
            supportsVision: true,
            minimumPromptSlack: 2
        )
        XCTAssertEqual(limits.maxPromptTokens, 262_142)
        XCTAssertEqual(limits.visionMaxPromptTokens, 262_142)

        let entry = OpenAIModelList.entry(
            for: info,
            contextLength: 1_048_576,
            maxPromptTokens: limits.maxPromptTokens,
            visionMaxPromptTokens: limits.visionMaxPromptTokens,
            created: 1_798_756_507
        )
        let encoded = try JSONEncoder().encode(entry)
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        XCTAssertEqual(json["id"] as? String, "DeepSeek-V4.1-Flash-1017")
        XCTAssertEqual(json["context_length"] as? Int, 1_048_576)
        XCTAssertEqual(json["max_prompt_tokens"] as? Int, 262_142)
        let caps = try XCTUnwrap(json["capabilities"] as? [String: Any])
        XCTAssertEqual(caps["vision"] as? Bool, true)
        XCTAssertEqual(caps["vision_max_prompt_tokens"] as? Int, 262_142)

        // NemoChonk: vision pricing reduces the image-bearing bound below the
        // text-only bound; text stays at its own bound.
        let nemoLimits = ServerController.advertisedModelLimits(
            promptCap: 262_144,
            contextLength: 262_144,
            provisionedContextLength: 200_000,
            visionProvisionedContextLength: 120_000,
            supportsVision: true,
            minimumPromptSlack: 1
        )
        XCTAssertEqual(nemoLimits.maxPromptTokens, 199_999)
        XCTAssertEqual(nemoLimits.visionMaxPromptTokens, 119_999)
    }
}
