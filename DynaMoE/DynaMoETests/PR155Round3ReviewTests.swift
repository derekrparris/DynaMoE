//
//  PR155Round3ReviewTests.swift
//  DynaMoE
//
//  Regression tests for the third review round on PR #155 (at ccc936f):
//  per-family pre-flight slack/reply clamp parity, continuation suffix byte
//  parity across every family and directive kind, hard-trim tool-call pairing
//  preservation, pre-flight park ownership/tool-set preservation, Inkling
//  carried-span pricing validation, and `/v1/models` boundary slack.
//

import XCTest
@testable import DynaMoE

final class LocalPreflightFamilySlackTests: XCTestCase {

    /// NemoChonk and Inkling 2 refuse `prompt >= contextLength` and return
    /// `contextLength - prompt` as the reply budget. Pre-flight must not
    /// compact a prompt of `window - 1` (which the engine accepts with a
    /// 1-token reply), and `effectiveReplyTokens` must return `window - prompt`
    /// (not `window - prompt - 1`).
    func testNemoAndInklingSlackMatchesTheirPreflightChecks() throws {
        let window = 32_768
        XCTAssertFalse(LocalContextPolicy.shouldCompact(
            promptTokens: window - 1, window: window, reservedTokens: 8_192,
            minimumPromptSlack: 1
        ))
        XCTAssertTrue(LocalContextPolicy.shouldCompact(
            promptTokens: window, window: window, reservedTokens: 8_192,
            minimumPromptSlack: 1
        ))
        let nemoBudget = try NemoChonkPreflight.check(
            promptTokens: window - 10, contextLength: window, requestedReplyTokens: 8_192
        )
        let inklingBudget = try Inkling2Preflight.check(
            promptTokens: window - 10, contextLength: window, requestedReplyTokens: 8_192
        ).replyBudget
        XCTAssertEqual(nemoBudget, 10)
        XCTAssertEqual(inklingBudget, 10)
        XCTAssertEqual(
            LocalContextPolicy.effectiveReplyTokens(
                requested: 8_192, promptTokens: window - 10, window: window,
                minimumPromptSlack: 1, reservesLastPosition: false
            ),
            10
        )
    }

    /// Generic `turnFit` refuses `headroom < 64` and clamps `max_tokens` to
    /// `max(64, headroom - turnHeadroomRows)` (512). Pre-flight's trigger and
    /// reply clamp must agree with `turnFit` at the boundary.
    func testGenericSlackAndReplyClampMatchTurnFit() {
        let window = 32_768
        XCTAssertFalse(LocalContextPolicy.shouldCompact(
            promptTokens: window - 64, window: window, reservedTokens: 8_192,
            minimumPromptSlack: 64
        ))
        XCTAssertTrue(LocalContextPolicy.shouldCompact(
            promptTokens: window - 63, window: window, reservedTokens: 8_192,
            minimumPromptSlack: 64
        ))
        // headroom = 1,768 -> turnFit clamps to 1,768 - 512 = 1,256 (not 1,767).
        XCTAssertEqual(
            LocalContextPolicy.effectiveReplyTokens(
                requested: 8_192, promptTokens: 31_000, window: window,
                minimumPromptSlack: 64, reservesLastPosition: false
            ),
            1_256
        )
        XCTAssertEqual(
            LocalContextPolicy.effectiveReplyTokens(
                requested: 8_192, promptTokens: 10_000, window: window,
                minimumPromptSlack: 64, reservesLastPosition: false
            ),
            8_192
        )
    }

    /// DeepSeek V4.1's runner caps generation at `limit - prompt - 1`, so
    /// `prompt = limit - 1` produces ZERO tokens. `/v1/models` must advertise
    /// at most `limit - 2` (leaving 1 reply token), pre-flight must fire at
    /// `limit - 1`, and the reply clamp must use `limit - prompt - 1`.
    func testDeepSeekBoundaryLeavesAtLeastOneGeneratedToken() {
        var ds = ModelConfig()
        ds.modelType = "deepseek_v41"
        let slack = ServerController.minimumPromptSlack(config: ds)
        XCTAssertEqual(slack, 2)
        XCTAssertTrue(ServerController.reservesLastCachePosition(config: ds))

        // With the server cap disabled, max_prompt_tokens is limit - 2 (leaving
        // one generated token); with the default 262,144 server cap it is 262,144.
        let advertised = ServerController.advertisedMaxPromptTokens(
            promptCap: Int.max, contextLength: 1_048_576,
            provisionedContextLength: 1_048_576,
            minimumPromptSlack: slack
        )
        XCTAssertEqual(advertised, 1_048_574)
        XCTAssertEqual(
            ServerController.advertisedMaxPromptTokens(
                promptCap: 262_144, contextLength: 1_048_576,
                provisionedContextLength: 1_048_576,
                minimumPromptSlack: slack
            ),
            262_144
        )
        // DeepSeek's runner caps max_tokens at limit - prompt - 1: at limit - 2
        // that is exactly 1 generated token.
        let prompt = 1_048_574
        XCTAssertEqual(
            LocalContextPolicy.effectiveReplyTokens(
                requested: 8_192, promptTokens: prompt, window: 1_048_576,
                minimumPromptSlack: slack, reservesLastPosition: true
            ),
            1
        )
        // `limit - 2` still leaves one reply token -> no compaction; `limit - 1`
        // leaves zero -> pre-flight fires before the zero-token turn.
        XCTAssertFalse(LocalContextPolicy.shouldCompact(
            promptTokens: 1_048_574, window: 1_048_576, minimumPromptSlack: slack
        ))
        XCTAssertTrue(LocalContextPolicy.shouldCompact(
            promptTokens: 1_048_575, window: 1_048_576, minimumPromptSlack: slack
        ))
        XCTAssertTrue(LocalContextPolicy.shouldCompact(
            promptTokens: 1_048_576, window: 1_048_576, minimumPromptSlack: slack
        ))
    }

    /// The server's own cap (`promptTokenCount > promptTokenCap`) accepts a
    /// prompt of EXACTLY `promptCap` tokens, so `max_prompt_tokens` must
    /// advertise `promptCap` itself (not `promptCap - 1`).
    func testServerCapBoundaryIsInclusive() {
        XCTAssertEqual(
            ServerController.advertisedMaxPromptTokens(
                promptCap: 4_096, contextLength: 32_768, minimumPromptSlack: 64
            ),
            4_096
        )
    }
}

final class LocalPromptContinuationAllFamiliesParityTests: XCTestCase {

    private let dialect = DeepSeekV41PromptDialect()

    private func config(_ type: String, arch: String) -> ModelConfig {
        var c = ModelConfig()
        c.modelType = type
        c.architectures = [arch]
        return c
    }

    /// Verifies `appendingSuffix` produces `rebuiltPriorBody + livePrefix + suffixText`
    /// (i.e. strips ONLY the trailing assistant prefix and appends the suffix
    /// verbatim, with no extra newline or assistant opener) for every family,
    /// thinking on/off, and every directive kind.
    func testDirectiveSuffixesAppendVerbatimToSealedHistoryAcrossAllFamilies() {
        let families: [(name: String, config: ModelConfig, supportsThinking: Bool)] = [
            ("ChatML", ModelConfig(), true),
            ("ChatML-nonThinking", ModelConfig(), false),
            ("DeepSeek", config("deepseek_v41", arch: "DeepseekV41ForCausalLM"), true),
            ("Spark", config("spark2_5", arch: "Spark2ForCausalLM"), true),
            ("Ling", config("bailing_moe", arch: "BailingMoeForCausalLM"), true),
            ("Gemma", config("gemma4", arch: "Gemma4ForConditionalGeneration"), true),
            ("NemoChonk", config("mistral_large5", arch: "MistralLarge5ForConditionalGeneration"), true),
            ("Inkling2", config("inkling2_loop", arch: "Inkling2LoopForConditionalGeneration"), true),
        ]

        for family in families {
            for thinking in [true, false] {
                let effectiveThinking = thinking && family.supportsThinking
                let livePrefix = LocalPromptContinuation.assistantGenerationPrefix(
                    modelConfig: family.config,
                    modelSupportsThinking: family.supportsThinking,
                    thinkingEnabled: effectiveThinking,
                    promptDialect: dialect
                )
                let rebuiltPriorBody: String
                if family.config.isNemoChonkModel {
                    rebuiltPriorBody = (effectiveThinking ? "[THINK]thought[/THINK]" : "") + "answer</s>"
                } else if family.config.isInkling2Model {
                    rebuiltPriorBody = "<|message_model|><|content_text|>answer<|end_message|><|content_model_end_sampling|>"
                } else if family.config.isGemma4Model {
                    rebuiltPriorBody = "<|turn>model\n"
                        + (effectiveThinking ? "<|channel>thought\nthought\n<channel|>" : "")
                        + "answer<turn|>\n"
                } else if family.config.isLingModel {
                    rebuiltPriorBody = "<role>ASSISTANT</role>\n<think>"
                        + (effectiveThinking ? "thought</think>" : "</think>")
                        + "answer<|role_end|>"
                } else if family.config.isSparkModel {
                    rebuiltPriorBody = ChatPromptFormatter.sparkStartOfSentence + ChatPromptFormatter.sparkBotMarker
                        + (effectiveThinking ? "<think>thought</think>" : "</think>")
                        + "answer" + ChatPromptFormatter.sparkEndOfSentence
                } else if family.config.isDeepSeekV41Model {
                    rebuiltPriorBody = dialect.markers.assistant
                        + (effectiveThinking ? "<think>thought</think>" : "</think>")
                        + "answer" + dialect.markers.endOfSentence
                } else {
                    rebuiltPriorBody = "<|im_start|>assistant\n"
                        + (family.supportsThinking
                            ? (effectiveThinking ? "<think>\nthought\n</think>\n\n" : "<think>\n\n</think>\n\n")
                            : "")
                        + "answer<|im_end|>\n"
                }
                let rebuiltBase = rebuiltPriorBody + livePrefix

                let afterSealed = ChatPromptFormatter.harnessInstructionSuffix(
                    "Write your final answer.", modelConfig: family.config, in: .afterSealedTurn
                )
                let inside = ChatPromptFormatter.harnessInstructionSuffix(
                    "Re-emit the call", modelConfig: family.config,
                    in: .insideAssistantTurn, thinkingEnabled: effectiveThinking
                )
                let lingNative = "\n" + AgentHarness.shared.formatLingTruncatedToolCallTurn(
                    thinkingEnabled: effectiveThinking
                )

                var cases: [String] = [afterSealed, inside]
                if family.config.isLingModel { cases.append(lingNative) }

                for suffixText in cases {
                    let suffix = LocalPromptContinuation.directiveSuffix(
                        suffixText, modelConfig: family.config,
                        thinkingEnabled: effectiveThinking, promptDialect: dialect
                    )
                    let rebuilt = LocalPromptContinuation.appendingSuffix(
                        to: rebuiltBase, suffix: suffix, modelConfig: family.config,
                        modelSupportsThinking: family.supportsThinking,
                        thinkingEnabled: effectiveThinking, promptDialect: dialect
                    )
                    if family.config.isNemoChonkModel || family.config.isInkling2Model {
                        // These families' `basePrompt` ends with `[/INST]` / `<|end_message|>`
                        // (no assistant prefix), so `appendingSuffix` appends directly.
                        XCTAssertEqual(rebuilt, rebuiltBase + suffixText)
                    } else {
                        // Live's `formattedPrompt + assistantTurnText + suffix` ends with
                        // `assistantTurnText + suffix`; `rebuiltPriorBody` ends with the
                        // same sealed turn (`<|im_end|>` / `<turn|>` with the newline dropped).
                        let expectedSealed = String(rebuiltPriorBody.dropLast(rebuiltPriorBody.hasSuffix("\n") ? 1 : 0))
                        XCTAssertEqual(
                            rebuilt, expectedSealed + suffixText,
                            "\(family.name) thinking=\(effectiveThinking) mismatch:\n\(rebuilt.suffix(200))\nvs\n\((expectedSealed + suffixText).suffix(200))"
                        )
                    }
                }
            }
        }
    }

    /// Mid-run relay `.toolResponse` suffixes match live's
    /// `assistantTurnText + continuationSeparator + toolResponseTurn` tail
    /// byte-for-byte on ChatML, DeepSeek, Ling and Spark (thinking on and off).
    func testRelayToolResponseSuffixMatchesLiveTail() {
        let families = [
            config("qwen3", arch: "Qwen3ForCausalLM"),
            config("deepseek_v41", arch: "DeepseekV41ForCausalLM"),
            config("bailing_moe", arch: "BailingMoeForCausalLM"),
            config("spark2_5", arch: "Spark2ForCausalLM"),
        ]
        let report = "relay report body"
        for cfg in families {
            for thinking in [true, false] {
                let turn: String
                let separator: String
                if cfg.isLingModel {
                    turn = AgentHarness.shared.formatLingToolResponseTurn(
                        responses: [report], thinkingEnabled: thinking
                    )
                    separator = "\n"
                } else if cfg.isSparkModel {
                    turn = AgentHarness.shared.formatSparkToolResponseTurn(
                        responses: [report], includeAssistantPrefix: true, thinkingEnabled: thinking
                    )
                    separator = "\n"
                } else if cfg.isDeepSeekV41Model {
                    turn = AgentHarness.shared.formatDeepSeekV41ToolResponseTurn(
                        responses: [report], thinkingEnabled: thinking, promptDialect: dialect
                    )
                    separator = ""
                } else {
                    turn = AgentHarness.shared.formatToolResponseTurn(
                        responses: [report], includeThinkSuffix: thinking
                    )
                    separator = "\n"
                }
                let prefix = LocalPromptContinuation.assistantGenerationPrefix(
                    modelConfig: cfg, modelSupportsThinking: true,
                    thinkingEnabled: thinking, promptDialect: dialect
                )
                let endTag = ChatPromptFormatter.assistantTurnTerminator(
                    modelConfig: cfg, promptDialect: dialect
                )
                let assistantTurnText = "answer" + endTag
                let liveTail = assistantTurnText + separator + turn

                let rebuiltBase: String
                if cfg.isLingModel {
                    rebuiltBase = "<role>ASSISTANT</role>\n<think></think>answer<|role_end|>" + prefix
                } else if cfg.isSparkModel {
                    rebuiltBase = ChatPromptFormatter.sparkStartOfSentence + ChatPromptFormatter.sparkBotMarker
                        + "</think>answer" + ChatPromptFormatter.sparkEndOfSentence + prefix
                } else if cfg.isDeepSeekV41Model {
                    rebuiltBase = dialect.markers.assistant + "</think>answer"
                        + dialect.markers.endOfSentence + prefix
                } else {
                    rebuiltBase = "<|im_start|>assistant\n<think>\n\n</think>\n\nanswer<|im_end|>\n" + prefix
                }
                let rebuilt = LocalPromptContinuation.appendingSuffix(
                    to: rebuiltBase,
                    suffix: LocalContinuationSuffix(text: turn, kind: .toolResponse),
                    modelConfig: cfg, modelSupportsThinking: true,
                    thinkingEnabled: thinking, promptDialect: dialect
                )
                XCTAssertTrue(
                    rebuilt.hasSuffix(liveTail),
                    "\(cfg.modelType ?? "") thinking=\(thinking) relay suffix mismatch:\nrebuilt: \(rebuilt.suffix(250))\nexpected tail: \(liveTail.suffix(250))"
                )
            }
        }
    }
}

final class HeadlessHardTrimPairingTests: XCTestCase {

    /// Even on tiny windows where per-message limits fall below tool-call
    /// argument overhead, `hardTrimIfNeeded` (via `compactContextIfNeeded`)
    /// must NEVER drop an assistant's `calls` while keeping its `.toolResult`
    /// messages — an orphan `tool` message is a hard 400 on cloud providers.
    func testHardTrimPreservesToolCallResultPairingOnTinyWindows() {
        let big = String(repeating: "x", count: 30_000)
        var messages: [AgentBackendMessage] = [.user("Task: " + big)]
        var expectedCallIds: [String] = []
        for i in 0..<10 {
            let id = "call_\(i)"
            expectedCallIds.append(id)
            messages.append(.assistant(
                text: big, thinking: big,
                calls: [AgentToolCall(
                    id: id, name: "file_write",
                    arguments: ["content": big], rawArguments: "{\"content\":\"\(big)\"}",
                    rawText: ""
                )],
                rawText: nil
            ))
            messages.append(.toolResult(
                callId: id, name: "file_write", content: big, isError: false
            ))
        }

        for window in [512, 1_024, 2_048, 4_096] {
            let compacted = HeadlessAgentLoop.compactContextIfNeeded(
                messages, overheadCharacters: 0,
                contextWindow: window, reservedReplyTokens: 64
            )
            var seenCallIds = Set<String>()
            for msg in compacted {
                switch msg {
                case .assistant(_, _, let calls, _):
                    for call in calls { seenCallIds.insert(call.id) }
                case .toolResult(let callId, _, _, _):
                    XCTAssertTrue(
                        seenCallIds.contains(callId),
                        "window=\(window): toolResult \(callId) has no preceding assistant tool_call"
                    )
                case .user:
                    break
                }
            }
            // Block dropping may drop whole (assistant + toolResults) blocks on
            // tiny windows — that is allowed because it drops the calls WITH
            // their results. What must never happen is an orphan tool result
            // (asserted above) or a dropped call whose result survived.
            var resultCallIds = Set<String>()
            for msg in compacted {
                if case .toolResult(let callId, _, _, _) = msg {
                    resultCallIds.insert(callId)
                }
            }
            for id in expectedCallIds where resultCallIds.contains(id) {
                XCTAssertTrue(seenCallIds.contains(id), "window=\(window): result for \(id) survived without its call")
            }
        }

        // The pass above never drives a per-message limit below the OLD drop
        // threshold (`fixedNames + 24` = 34 for one `file_write` call: the
        // smallest limit it passes is 280 at window 512, 400 at larger ones).
        // Overhead near the budget makes `targetHistory` tiny, so each call's
        // ceiling really falls below that threshold -- the state where the
        // pre-fix code dropped calls -- and pairing must still hold.
        for window in [512, 1_024] {
            let budget = HeadlessAgentLoop.contextCharacterBudget(
                forContextWindow: window, reservedReplyTokens: 64
            )
            let overhead = budget - 30
            let compacted = HeadlessAgentLoop.compactContextIfNeeded(
                messages, overheadCharacters: overhead,
                contextWindow: window, reservedReplyTokens: 64
            )
            var seenCallIds = Set<String>()
            for msg in compacted {
                switch msg {
                case .assistant(_, _, let calls, _):
                    for call in calls { seenCallIds.insert(call.id) }
                case .toolResult(let callId, _, _, _):
                    XCTAssertTrue(
                        seenCallIds.contains(callId),
                        "tight budget window=\(window): toolResult \(callId) has no preceding assistant tool_call"
                    )
                case .user:
                    break
                }
            }
            let historyChars = compacted.reduce(0) {
                $0 + HeadlessAgentLoop.contextCharacterCount(of: $1)
            }
            XCTAssertLessThanOrEqual(
                historyChars, max(0, budget - overhead),
                "tight budget window=\(window): history must fit the remaining budget"
            )
        }
    }
}

@MainActor
final class PreflightParkRound3Tests: XCTestCase {

    /// A step-0 pre-flight park (no prior `turns.begin` record) still builds
    /// the turn's tool set, and a step-1+ pre-flight park preserves
    /// `generationId` so `ownsTurn` holds.
    func testPreflightParkPreservesOwnershipAndBuildsToolSet() {
        var store = TurnStore()
        let chat = UUID()
        store.beginIdentity(sessionId: chat, agentTurnId: UUID())
        store.setMode(.plan, for: chat)

        let token0 = store.parkForPreflight(
            sessionId: chat, kind: .localWeights, runsAgentLoop: true
        )
        XCTAssertNotNil(store.toolSet(for: chat), "step-0 pre-flight park must have a tool set")
        XCTAssertEqual(store.record(chat)?.preflightToken, token0)

        let gen = store.begin(
            sessionId: chat, isContinuation: true, kind: .localWeights,
            runsAgentLoop: true, agentMode: .plan
        )
        let token1 = store.parkForPreflight(
            sessionId: chat, kind: .localWeights, runsAgentLoop: true
        )
        XCTAssertEqual(store.record(chat)?.generationId, gen)
        XCTAssertTrue(store.ownsTurn(sessionId: chat, generationId: gen))
        XCTAssertNotNil(store.toolSet(for: chat))
        XCTAssertNotEqual(token0, token1)
    }

    /// Omitted-image notice on rebuilt tool results: when a tool result had
    /// attachments that could not be rendered as pixels, the rebuild names
    /// what was omitted rather than dropping the picture silently.
    func testRebuiltToolResultTextNamesOmittedImages() {
        var call = ToolCallRecord(
            name: "view_image", arguments: [:], status: .success,
            output: "[view_image] success"
        )
        call.attachments = [
            ImageAttachmentRef(
                fileName: "a.png", pixelWidth: 10, pixelHeight: 10,
                byteCount: 100, sha256: "abc", relativePath: "a.png",
                mimeType: "image/png"
            )
        ]
        let text = ContentView.rebuiltToolResultText(for: call, renderedImageCount: 0)
        XCTAssertTrue(text.contains("[view_image] success"))
        XCTAssertTrue(text.contains("1 image omitted"), text)

        let allRendered = ContentView.rebuiltToolResultText(for: call, renderedImageCount: 1)
        XCTAssertEqual(allRendered, "[view_image] success")
    }
}
