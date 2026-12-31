//
//  LocalContextPreflightTests.swift
//  DynaMoE
//
//  Pure-logic coverage for the local context pre-flight, per-family provisioned
//  context lengths, continuation suffix preservation, pre-flight turn parking,
//  and the window-scaled tool-output cap.
//

import XCTest
@testable import DynaMoE

final class LocalContextPolicyTests: XCTestCase {

    func testTheWindowMustBeAPlausibleContext() {
        XCTAssertNil(LocalContextPolicy.effectiveWindow(provisioned: nil))
        XCTAssertNil(LocalContextPolicy.effectiveWindow(provisioned: 0))
        XCTAssertNil(LocalContextPolicy.effectiveWindow(provisioned: 1_023))
        XCTAssertEqual(LocalContextPolicy.effectiveWindow(provisioned: 1_024), 1_024)
        XCTAssertEqual(LocalContextPolicy.effectiveWindow(provisioned: 32_768), 32_768)
        XCTAssertEqual(LocalContextPolicy.effectiveWindow(provisioned: 262_144), 262_144)
    }

    /// Local engines clamp `max_tokens` and refuse only on prompt length (with
    /// `minimumPromptSlack` = 64 rows on generic). Pre-flight must NEVER fire
    /// on a prompt the engine would accept just because `prompt + maxTokens`
    /// exceeds the window, and `reservedTokens >= window` must NEVER disable it.
    func testTheLocalRuleFollowsLocalRefusalSemanticsNotCloud() {
        let window = 32_768
        // Prompt well inside the window, even with a huge reply reserve: NO compaction.
        XCTAssertFalse(LocalContextPolicy.shouldCompact(
            promptTokens: 20_000, window: window, reservedTokens: 8_192
        ))
        XCTAssertFalse(LocalContextPolicy.shouldCompact(
            promptTokens: 24_577, window: window, reservedTokens: 8_192
        ))
        XCTAssertFalse(LocalContextPolicy.shouldCompact(
            promptTokens: 30_000, window: window, reservedTokens: 200_000
        ))
        // Prompt leaves >= 64 positions of reply room: the engine accepts it.
        XCTAssertFalse(LocalContextPolicy.shouldCompact(
            promptTokens: window - 64, window: window, reservedTokens: 8_192
        ))
        // Prompt leaves < 64 positions: compact before the engine refuses.
        XCTAssertTrue(LocalContextPolicy.shouldCompact(
            promptTokens: window - 63, window: window, reservedTokens: 8_192
        ))
        XCTAssertTrue(LocalContextPolicy.shouldCompact(
            promptTokens: window, window: window, reservedTokens: 8_192
        ))
        // Oversized max_tokens (>= window) NEVER disables pre-flight.
        XCTAssertTrue(LocalContextPolicy.shouldCompact(
            promptTokens: 43_933, window: window, reservedTokens: 200_000
        ))
        XCTAssertTrue(LocalContextPolicy.shouldCompact(
            promptTokens: 40_000, window: window, reservedTokens: 32_768
        ))
        // An unknown window never triggers compaction.
        XCTAssertFalse(LocalContextPolicy.shouldCompact(
            promptTokens: 1_000_000, window: nil, reservedTokens: 1_000
        ))
    }

    /// Explicit disagreement with `CloudContextPolicy.shouldCompact` in the
    /// band `[window - reserve, window - 64]`: cloud compacts, local runs.
    func testTheLocalRuleDisagreesWithCloudInTheClampedReplyBand() {
        let window = 32_768
        let reserve = 8_192
        let prompt = 30_000 // 30,000 + 8,192 > 32,768, but 32,768 - 30,000 = 2,768 >= 64
        XCTAssertTrue(CloudContextPolicy.shouldCompact(
            promptTokens: prompt, window: window, reservedTokens: reserve
        ))
        XCTAssertFalse(LocalContextPolicy.shouldCompact(
            promptTokens: prompt, window: window, reservedTokens: reserve
        ))
        // And where cloud refuses to compact because reserve >= window, local still compacts.
        XCTAssertFalse(CloudContextPolicy.shouldCompact(
            promptTokens: 40_000, window: window, reservedTokens: 40_000
        ))
        XCTAssertTrue(LocalContextPolicy.shouldCompact(
            promptTokens: 40_000, window: window, reservedTokens: 40_000
        ))
    }

    func testEffectiveReplyTokensClampsToPromptHeadroom() {
        // NemoChonk / Inkling 2: 1-position slack, no reserved last position.
        XCTAssertEqual(
            LocalContextPolicy.effectiveReplyTokens(
                requested: 200_000, promptTokens: 10_000, window: 32_768,
                minimumPromptSlack: 1, reservesLastPosition: false
            ),
            22_768
        )
        // Generic `turnFit`: 64-position slack, 512-row headroom, 64 floor.
        XCTAssertEqual(
            LocalContextPolicy.effectiveReplyTokens(
                requested: 200_000, promptTokens: 10_000, window: 32_768,
                minimumPromptSlack: 64, reservesLastPosition: false
            ),
            22_256
        )
        // DeepSeek V4.1: 2-position slack, last position reserved.
        XCTAssertEqual(
            LocalContextPolicy.effectiveReplyTokens(
                requested: 200_000, promptTokens: 10_000, window: 32_768,
                minimumPromptSlack: 2, reservesLastPosition: true
            ),
            22_767
        )
        XCTAssertEqual(
            LocalContextPolicy.effectiveReplyTokens(
                requested: 8_192, promptTokens: 10_000, window: 32_768
            ),
            8_192
        )
        XCTAssertEqual(
            LocalContextPolicy.effectiveReplyTokens(
                requested: 8_192, promptTokens: 10_000, window: nil
            ),
            8_192
        )
        XCTAssertGreaterThanOrEqual(
            LocalContextPolicy.effectiveReplyTokens(
                requested: 8_192, promptTokens: 32_768, window: 32_768
            ),
            1
        )
    }
}

final class ToolOutputCapTests: XCTestCase {

    /// The operator's setting, clamped to a tenth of the model's context window.
    func testTheToolOutputBudgetIsScaledToTheContextWindow() {
        XCTAssertEqual(
            AgentHarness.effectiveToolOutputTokenBudget(configured: 4_000, contextWindow: 32_768),
            3_276
        )
        XCTAssertEqual(
            AgentHarness.effectiveToolOutputTokenBudget(configured: 16_000, contextWindow: 32_768),
            3_276
        )
        XCTAssertEqual(
            AgentHarness.effectiveToolOutputTokenBudget(configured: 16_000, contextWindow: 262_144),
            16_000
        )
        // No window known (including a cloud run with no recorded window):
        // the setting is untouched — never clamped to a local engine's window.
        XCTAssertEqual(
            AgentHarness.effectiveToolOutputTokenBudget(configured: 16_000, contextWindow: nil),
            16_000
        )
        // A small window clamps the share to 10% instead of a 600-token floor
        // that used to override it (1,024 tokens -> 102, not 600; 4,096 -> 409).
        XCTAssertEqual(
            AgentHarness.effectiveToolOutputTokenBudget(configured: 4_000, contextWindow: 1_024),
            102
        )
        XCTAssertEqual(
            AgentHarness.effectiveToolOutputTokenBudget(configured: 4_000, contextWindow: 4_096),
            409
        )
        // A configured setting below the share is not raised by a floor.
        XCTAssertEqual(
            AgentHarness.effectiveToolOutputTokenBudget(configured: 200, contextWindow: 32_768),
            200
        )
        // The floor is 64 tokens: a configured value below it (or a window so
        // small that 10% is below it) still keeps a usable 64-token result.
        XCTAssertEqual(
            AgentHarness.effectiveToolOutputTokenBudget(configured: 1, contextWindow: 1_024),
            64
        )
        XCTAssertEqual(
            AgentHarness.charBudget(forTokenBudget: AgentHarness.effectiveToolOutputTokenBudget(
                configured: 16_000, contextWindow: 32_768
            )),
            8_190
        )
    }

    /// A cloud subagent run's `AgentRunContext.make(contextWindow:)` must NOT
    /// read `CompletionEngine.shared.provisionedContextLength`: passing nil
    /// leaves the operator's setting untouched even when a tiny local window
    /// is passed as the local case.
    func testRunScopedHarnessUsesTheWindowItIsGiven() throws {
        let configured = UserDefaults.standard.object(forKey: "dynamoe_max_tool_output_length") as? Int ?? 4_000
        let cloudCtx = try AgentRunContext.make(
            runId: UUID(), sessionId: UUID(), toolNames: [],
            workingDirectory: URL(fileURLWithPath: "/tmp"),
            mode: .code, approvalPolicy: .auto,
            workspaceIsolated: false, contextWindow: nil,
            approvalHandler: nil
        )
        XCTAssertEqual(cloudCtx.harness.maxToolOutputLength, max(1, configured))

        let localCtx = try AgentRunContext.make(
            runId: UUID(), sessionId: UUID(), toolNames: [],
            workingDirectory: URL(fileURLWithPath: "/tmp"),
            mode: .code, approvalPolicy: .auto,
            workspaceIsolated: false, contextWindow: 32_768,
            approvalHandler: nil
        )
        XCTAssertEqual(
            localCtx.harness.maxToolOutputLength,
            AgentHarness.effectiveToolOutputTokenBudget(configured: configured, contextWindow: 32_768)
        )
    }

    /// The subagent in-loop compaction budget uses the app's 2.5 chars/token
    /// conversion, reserves room for the reply, and never exceeds the window's
    /// prompt share (even on tiny windows or with a 32,768-token reply budget).
    func testTheHeadlessLoopBudgetIsDerivedFromTheContextWindow() {
        // No window: the historical 160,000 characters.
        XCTAssertEqual(
            HeadlessAgentLoop.contextCharacterBudget(forContextWindow: nil), 160_000
        )
        // 32,768 tokens * 2.5 chars/token = 81,920 chars. Default 20% reply
        // reserve is Int(32768 * 0.2) = 6,553 tokens -> Int(6553 * 2.5) = 16,382
        // chars, leaving 81,920 - 16,382 = 65,538 characters for prompt+history.
        XCTAssertEqual(
            HeadlessAgentLoop.contextCharacterBudget(forContextWindow: 32_768), 65_538
        )
        // With the subagent default 32,768-token reply request on a 32,768
        // window, the reserve is capped at window/2 (16,384 tokens = 40,960
        // chars), leaving 40,960 chars — never 78,640 (which was 96% of window).
        XCTAssertEqual(
            HeadlessAgentLoop.contextCharacterBudget(
                forContextWindow: 32_768, reservedReplyTokens: 32_768
            ),
            40_960
        )
        // 262,144 tokens would derive >160,000 characters, capped at 160,000.
        XCTAssertEqual(
            HeadlessAgentLoop.contextCharacterBudget(forContextWindow: 262_144), 160_000
        )
        // A tiny window: the budget NEVER exceeds `window * 2.5 - reserve`.
        for window in [1_024, 2_048, 4_096, 8_192] {
            let budget = HeadlessAgentLoop.contextCharacterBudget(forContextWindow: window)
            let windowChars = Int(Double(window) * 2.5)
            XCTAssertLessThan(budget, windowChars, "budget must leave reply room on a \(window) window")
        }
        // And `compactContextIfNeeded` with a small window actually bounds the
        // result to that budget (no 24,000-char floor escaping a 4k window).
        let tinyWindow = 4_096
        let tinyBudget = HeadlessAgentLoop.contextCharacterBudget(forContextWindow: tinyWindow)
        let bigMessages: [AgentBackendMessage] = [
            .user(String(repeating: "task ", count: 2_000)),
            .assistant(text: String(repeating: "reply ", count: 2_000), thinking: "", calls: [], rawText: nil),
            .user(String(repeating: "more ", count: 2_000)),
        ]
        let compacted = HeadlessAgentLoop.compactContextIfNeeded(
            bigMessages, contextWindow: tinyWindow
        )
        let total = compacted.reduce(0) { acc, msg -> Int in
            switch msg {
            case .user(let t): return acc + t.count
            case .assistant(let t, let th, _, _): return acc + t.count + th.count
            case .toolResult(_, _, let c, _): return acc + c.count
            }
        }
        XCTAssertLessThanOrEqual(total, tinyBudget)
    }
}

/// Per-family `CompletionEngine.provisionedContextLength` must match what
/// `launchTurn` actually provisions/refuses against for THAT family — never a
/// generic `KVCacheProvisioning` number applied to Inkling 2 or DeepSeek V4.1.
final class ProvisionedContextLengthTests: XCTestCase {

    private func writeTempConfig(_ json: String, name: String = "config.json") throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ProvCtx-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        try Data(json.utf8).write(to: dir.appendingPathComponent(name))
        return dir
    }

    private func emptySummary(sizeGb: Double = 19.5) -> ModelSummary {
        ModelSummary(
            sizeGb: sizeGb, tensorCount: 0, layerCount: 24, maxExpertId: 0,
            shards: [], tensors: [], layers: []
        )
    }

    /// Inkling 2 Mini publishes `text_config.model_max_length` (1,048,576) and no
    /// `max_position_embeddings`. Its window must come from `Inkling2MemoryPlan`
    /// at `Inkling2Config.maxPositionEmbeddings` — never 32,768 from generic
    /// `policyMaxRows`.
    func testInkling2WindowComesFromItsOwnMemoryPlanNotGenericFloor() throws {
        let json = Inkling2ConfigTests.smallJSON.replacingOccurrences(
            of: "\"model_max_length\": 4096", with: "\"model_max_length\": 1048576"
        )
        let dir = try writeTempConfig(json)
        var modelConfig = ModelConfig()
        modelConfig.modelType = "inkling2_loop"
        modelConfig.architectures = ["Inkling2LoopForConditionalGeneration"]
        // ModelConfig only decodes max_position_embeddings (not model_max_length
        // for policyMaxRows), which used to give 32,768.
        modelConfig.maxPositionEmbeddings = nil

        let suite = "ProvCtxInkling-\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }

        let memory = TurnMemorySettings(
            executionMode: .residentRAM, budgetMode: .unrestricted, kvPrecision: .fp32
        )
        let window = try XCTUnwrap(CompletionEngine.provisionedContextLength(
            config: modelConfig, summary: emptySummary(),
            modelPath: dir.path, memory: memory, defaults: defaults
        ))
        // On a 128 GB machine this is hundreds of thousands of positions, and
        // in any case far above the 32,768 generic floor that caused false
        // compactions of a 30k / 52,429-token conversation.
        let physicalGB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824
        if physicalGB >= 64 {
            XCTAssertGreaterThan(window, 32_768)
            XCTAssertFalse(LocalContextPolicy.shouldCompact(
                promptTokens: 52_429, window: window, reservedTokens: 8_192
            ))
        }

        // INT8 KV storage (`dynamoe_inkling_kv_storage=int8`) affords at least as
        // many positions as FP32 (4 bytes/element vs 1 + scale).
        defaults.set("int8", forKey: "dynamoe_inkling_kv_storage")
        let int8Window = try XCTUnwrap(CompletionEngine.provisionedContextLength(
            config: modelConfig, summary: emptySummary(),
            modelPath: dir.path, memory: memory, defaults: defaults
        ))
        XCTAssertGreaterThanOrEqual(int8Window, window)
        XCTAssertLessThanOrEqual(int8Window, 1_048_576)
    }

    /// DeepSeek V4.1's window is `dsConfig.maxPositionEmbeddings` (its runtime
    /// provisioning rule), NOT generic `KVCacheProvisioning` with 189 GiB of
    /// streamed Engram tables charged as resident (which collapsed `budgetGB`
    /// to 0.25 GB and reported ~3,276 rows on a 128 GB machine).
    func testDeepSeekWindowUsesItsOwnProvisioningCapNotEngramChargedBudget() throws {
        let json = """
        {"model_type": "deepseek_v41", "architectures": ["DeepseekV41ForCausalLM"],
         "text_config": {"num_hidden_layers": 2, "hidden_size": 512, "num_attention_heads": 2,
           "head_dim": 512, "qk_rope_head_dim": 64, "vocab_size": 1000,
           "max_position_embeddings": 1048576,
           "n_routed_experts": 2, "n_activated_experts": 1}}
        """
        let dir = try writeTempConfig(json)
        var modelConfig = ModelConfig()
        modelConfig.modelType = "deepseek_v41"
        modelConfig.architectures = ["DeepseekV41ForCausalLM"]
        modelConfig.maxPositionEmbeddings = 1_048_576
        // Simulate a 475 GiB checkpoint with Engram tables in `summary.tensors`
        // that generic `streamedResidentFootprintGB` would wrongly charge.
        let summary = ModelSummary(
            sizeGb: 475, tensorCount: 1, layerCount: 40, maxExpertId: 255,
            shards: [],
            tensors: [TensorMetadata(
                name: "layers.1.engram.embed.weight", shapeDisplay: "[1]",
                dtype: "U8", sizeMb: 0, shardIndex: 0,
                offsetStart: 0, offsetEnd: 200_000_000_000,
                category: "other", layerIndex: 1, expertId: nil
            )],
            layers: []
        )
        let memory = TurnMemorySettings(
            executionMode: .dynamicStreaming, budgetMode: .balanced16GB, kvPrecision: .fp8
        )
        let window = try XCTUnwrap(CompletionEngine.provisionedContextLength(
            config: modelConfig, summary: summary,
            modelPath: dir.path, memory: memory
        ))
        XCTAssertEqual(window, 1_048_576)
        // Tool output budget on a 1M window is the full 16,000 setting, never 600.
        XCTAssertEqual(
            AgentHarness.effectiveToolOutputTokenBudget(configured: 16_000, contextWindow: window),
            16_000
        )
    }

    /// Ling forces FP16 KV even when FP8 is selected, and Gemma 4 prices its
    /// sliding layers as ring slots (and falls back to FP16 when the FP8 store
    /// kernel is missing).
    func testGenericLayoutHonorsLingAndGemmaOverrides() {
        var ling = ModelConfig()
        ling.modelType = "bailing_moe"
        ling.numKeyValueHeads = 4
        ling.headDim = 128
        let lingLayout = CompletionEngine.genericKVLayout(
            config: ling, summary: emptySummary(),
            requestedPrecision: .fp8, gemmaFP8Available: true
        )
        XCTAssertEqual(lingLayout.precision, .fp16)

        var gemma = ModelConfig()
        gemma.modelType = "gemma4"
        gemma.layerTypes = ["sliding_attention", "full_attention"]
        gemma.slidingWindow = 512
        let gemmaLayout = CompletionEngine.genericKVLayout(
            config: gemma, summary: ModelSummary(
                sizeGb: 10, tensorCount: 0, layerCount: 2, maxExpertId: 0,
                shards: [], tensors: [], layers: []
            ),
            requestedPrecision: .fp8, gemmaFP8Available: false
        )
        XCTAssertEqual(gemmaLayout.precision, .fp16, "missing FP8 kernel falls back to FP16")
        XCTAssertEqual(gemmaLayout.slidingRingLen, 512 + max(gemmaPrefillChunkCap, 16))
        XCTAssertEqual(gemmaLayout.slidingSlotFlags, [true, false])

        let gemmaFP8 = CompletionEngine.genericKVLayout(
            config: gemma, summary: ModelSummary(
                sizeGb: 10, tensorCount: 0, layerCount: 2, maxExpertId: 0,
                shards: [], tensors: [], layers: []
            ),
            requestedPrecision: .fp8, gemmaFP8Available: true
        )
        XCTAssertEqual(gemmaFP8.precision, .fp8)
    }

    /// `model_max_length` is a TOKENIZER field, not `max_position_embeddings`:
    /// `ModelConfig.declaredMaxPositionEmbeddings` (and `policyMaxRows` /
    /// Settings' `localCeilingBasis`) must NOT treat it as the checkpoint's
    /// declared position window. Inkling 2's own `Inkling2Config` still honors
    /// `model_max_length` for its memory plan.
    func testModelMaxLengthIsNotTreatedAsCheckpointDeclaredWindow() throws {
        let dir = try writeTempConfig(
            Inkling2ConfigTests.smallJSON.replacingOccurrences(
                of: "\"model_max_length\": 4096", with: "\"model_max_length\": 1048576"
            )
        )
        let config = try XCTUnwrap(ModelConfig.load(from: dir))
        XCTAssertNil(config.declaredMaxPositionEmbeddings)
        XCTAssertEqual(KVCacheProvisioning.policyMaxRows(config: config), 32_768)
        XCTAssertEqual(
            KVCacheProvisioning.localCeilingBasis(config: config),
            KVCacheProvisioning.localCeilingBasis(declaredMaxPositionEmbeddings: nil)
        )
        let inkling = try Inkling2Config.decode(
            contentsOf: dir.appendingPathComponent("config.json")
        )
        XCTAssertEqual(inkling.maxPositionEmbeddings, 1_048_576)
    }
}

/// Pre-flight lifecycle, continuation suffix preservation, and turn-store
/// pre-flight parking invariants (pure state machine, no model needed).
@MainActor
final class LocalPreflightLifecycleTests: XCTestCase {

    /// A pre-flight park keeps the turn's task handle on the record (so
    /// `stopGeneration` cancels the compaction task), marks `kind: .localWeights`
    /// (so `stopEngineTurn` / model swaps see it), and only ends on its own
    /// `preflightToken` — never on a stale outer park's token.
    func testPreflightParkIsStoppableAndTokenScoped() {
        var store = TurnStore()
        let chat = UUID()
        let priorGen = store.begin(
            sessionId: chat, isContinuation: true, kind: .localWeights,
            runsAgentLoop: true, agentMode: .code
        )
        let priorTask = Task<Void, Never> {}
        store.setTask(priorTask, for: chat)

        let token = store.parkForPreflight(
            sessionId: chat, kind: .localWeights, runsAgentLoop: true
        )
        XCTAssertTrue(store.isGenerating)
        XCTAssertEqual(store.record(chat)?.preflightToken, token)
        XCTAssertEqual(store.record(chat)?.task, priorTask)
        XCTAssertEqual(store.engineSessionIds, [chat])
        XCTAssertEqual(store.preflightSessionIds, [chat])
        // The turn that entered pre-flight still owns its park (`generationId`
        // is preserved on a pre-flight park so `ownsTurn` and Stop reach it),
        // while a different generation id does not.
        XCTAssertTrue(store.ownsTurn(sessionId: chat, generationId: priorGen))
        XCTAssertFalse(store.ownsTurn(sessionId: chat, generationId: priorGen &+ 999))

        // A stale outer park token cannot end this pre-flight park.
        let outerToken = UUID()
        XCTAssertFalse(store.endPark(sessionId: chat, token: outerToken))
        XCTAssertNotNil(store.record(chat))

        // Attaching the compaction task updates the record's task handle.
        let compactionTask = Task<Void, Never> {}
        store.setPreflightTask(compactionTask, for: chat, token: token)
        XCTAssertEqual(store.record(chat)?.task, compactionTask)

        // Ending with the right token clears the record so `isGenerating` is false
        // and `sendGateVerdict` allows a new send.
        XCTAssertTrue(store.endPark(sessionId: chat, token: token))
        XCTAssertNil(store.record(chat))
        XCTAssertFalse(store.isGenerating)
        XCTAssertTrue(store.preflightSessionIds.isEmpty)
        let admission = TurnAdmission(
            kind: .localWeights, runsAgentLoop: false
        )
        XCTAssertEqual(store.sendGateVerdict(for: admission, sessionId: chat), .allowed)
    }

    /// `TurnStore.end` clears a standing pre-flight record (what `endTurn` calls
    /// on Stop, launch refusal, and pre-launch early returns).
    func testEndTurnClearsPreflightRecordEvenWithoutLaunchedTurn() {
        var store = TurnStore()
        let chat = UUID()
        _ = store.parkForPreflight(sessionId: chat, kind: .localWeights, runsAgentLoop: false)
        XCTAssertTrue(store.isGenerating)
        store.end(chat)
        XCTAssertNil(store.record(chat))
        XCTAssertFalse(store.isGenerating)
    }

    /// A forced-synthesis directive (`afterSealedTurn`) is re-attached after
    /// the rebuilt compacted history with no duplicate assistant prefix.
    func testAppendingSynthesisDirectiveAfterCompactedHistory() {
        var config = ModelConfig()
        config.modelType = "mistral_large5"
        config.architectures = ["MistralLarge5ForConditionalGeneration"]
        let dialect = DeepSeekV41PromptDialect()
        let directive = ChatPromptFormatter.harnessInstructionSuffix(
            "IMPORTANT: All tool use is now DISABLED. Write your final answer.",
            modelConfig: config, in: .afterSealedTurn
        )
        let suffix = LocalPromptContinuation.directiveSuffix(
            directive, modelConfig: config, thinkingEnabled: true, promptDialect: dialect
        )
        let base = "<s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT][INST]hi[/INST]</s>[INST]next[/INST]"
        let rebuilt = LocalPromptContinuation.appendingSuffix(
            to: base, suffix: suffix, modelConfig: config,
            modelSupportsThinking: true, thinkingEnabled: true, promptDialect: dialect
        )
        XCTAssertTrue(rebuilt.contains("IMPORTANT: All tool use is now DISABLED"))
        XCTAssertTrue(rebuilt.hasSuffix("[/INST]"))
        // The directive is framed as its own [INST] block after the history.
        XCTAssertTrue(rebuilt.contains("[INST]IMPORTANT:"))
    }

    /// Mid-run relay reports framed as a tool-response turn survive the rebuild
    /// AND pass `promptDeliversReports` (so they are marked delivered only when
    /// the relaunched prompt actually contains them).
    func testRelayReportsSurviveRebuildAndAreVerifiedBeforeMarking() {
        var config = ModelConfig()
        config.modelType = "mistral_large5"
        config.architectures = ["MistralLarge5ForConditionalGeneration"]
        let dialect = DeepSeekV41PromptDialect()
        let runId = UUID()
        let report = "[SUBAGENT_RESULT] id=\(runId.uuidString) status=completed role=researcher\nFound the bug in foo.swift"
        let framed = AgentHarness.shared.formatNemoChonkToolResponseTurn(responses: [report])
        let suffix = LocalContinuationSuffix(text: framed, kind: .toolResponse)
        let base = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]q[/INST]"
        let rebuilt = LocalPromptContinuation.appendingSuffix(
            to: base, suffix: suffix, modelConfig: config,
            modelSupportsThinking: true, thinkingEnabled: true, promptDialect: dialect
        )
        XCTAssertTrue(rebuilt.contains(report))
        XCTAssertTrue(LocalPromptContinuation.promptDeliversReports(rebuilt, reports: [report]))
        // A prompt missing the report is NOT treated as delivering it.
        XCTAssertFalse(LocalPromptContinuation.promptDeliversReports(base, reports: [report]))
    }

    /// ChatML `insideAssistantTurn` directive (truncated-call / action-intent):
    /// the rebuilt prompt ends with ONE `<|im_start|>assistant` opener, not two.
    func testInsideAssistantDirectiveDoesNotDoubleAssistantPrefix() {
        let config = ModelConfig()
        let dialect = DeepSeekV41PromptDialect()
        let directive = ChatPromptFormatter.harnessInstructionSuffix(
            "Re-emit the call", modelConfig: config,
            in: .insideAssistantTurn, thinkingEnabled: true
        )
        let suffix = LocalPromptContinuation.directiveSuffix(
            directive, modelConfig: config, thinkingEnabled: true, promptDialect: dialect
        )
        // Realistic rebuilt base: system + user + the previous SEALED assistant
        // turn (from `messages`) + the template's trailing assistant opener.
        let base = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
            + "<|im_start|>assistant\n<think>\n\n</think>\n\nprior answer<|im_end|>\n"
            + "<|im_start|>assistant\n<think>\n"
        let rebuilt = LocalPromptContinuation.appendingSuffix(
            to: base, suffix: suffix, modelConfig: config,
            modelSupportsThinking: true, thinkingEnabled: true, promptDialect: dialect
        )
        let count = rebuilt.components(separatedBy: "<|im_start|>assistant").count - 1
        XCTAssertEqual(count, 2, "prior assistant turn + continuation opener, never a duplicate")
        XCTAssertTrue(rebuilt.contains("prior answer<|im_end|>\n<|im_start|>system\nRe-emit the call"), rebuilt)
        XCTAssertTrue(rebuilt.hasSuffix("<think>\n"))
    }

    /// Remedy text keeps API-actionable advice and only names `/compact` as
    /// available when Apple Intelligence is ready.
    func testRefusalRemedyKeepsPromptAdviceAndHonorsAFMAvailability() {
        let withAFM = CompletionLaunchError.localPromptTooLongRemedy(
            canCompactWithAppleFoundationModel: true
        )
        XCTAssertTrue(withAFM.contains("Shorten the prompt or the attachments"))
        XCTAssertTrue(withAFM.contains("max_tokens"))
        XCTAssertTrue(withAFM.contains("/compact"))

        let withoutAFM = CompletionLaunchError.localPromptTooLongRemedy(
            canCompactWithAppleFoundationModel: false
        )
        XCTAssertTrue(withoutAFM.contains("Shorten the prompt or the attachments"))
        XCTAssertTrue(withoutAFM.contains("unavailable"))
        XCTAssertFalse(withoutAFM.contains("run /compact"))

        let capMsg = KVCacheProvisioning.capacityMessage(
            promptTokens: 40_000, provisioned: 32_768, affordableRows: 32_768,
            budgetGB: 4, precision: .fp16, isAgentSession: false,
            sessionFloor: 2_048, modelFootprintGB: 10, physicalGB: 32,
            canCompactWithAppleFoundationModel: false
        )
        XCTAssertTrue(capMsg.contains("Shorten the prompt or attachments"))
        XCTAssertFalse(capMsg.contains("run /compact"))
    }

    /// `/v1/models` `max_prompt_tokens` never over-promises past what the KV
    /// budget affords on this machine.
    func testAdvertisedMaxPromptTokensRespectsProvisionedBudget() {
        XCTAssertEqual(
            ServerController.advertisedMaxPromptTokens(
                promptCap: 262_144, contextLength: 262_144, provisionedContextLength: 60_000
            ),
            59_999
        )
        XCTAssertEqual(
            ServerController.advertisedMaxPromptTokens(
                promptCap: 262_144, contextLength: 262_144, provisionedContextLength: nil
            ),
            262_143
        )
        // Even with the server cap disabled, the engine's own budget bound is
        // advertised so a client sending `max_prompt_tokens` is not refused.
        XCTAssertEqual(
            ServerController.advertisedMaxPromptTokens(
                promptCap: Int.max, contextLength: 262_144, provisionedContextLength: 60_000
            ),
            59_999
        )
    }
}
