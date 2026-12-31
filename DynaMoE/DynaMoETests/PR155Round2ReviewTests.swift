//
//  PR155Round2ReviewTests.swift
//  DynaMoE
//
//  Regression tests for the second review round on PR #155 (at 9f43f68):
//  image-expanded pre-flight pricing, continuation suffix framing across all
//  families, loop-guard synthesis suffix, NemoChonk `cached > affordable`
//  launchTurn reuse, pre-flight Stop subagent/approval cancellation, step-0
//  pre-flight identity/mode preservation, HeadlessAgentLoop reply reserve and
//  hard-trim bounds, `/v1/models` boundary slack, refusal remedies and
//  runner-side promptTooLong classification.
//

import XCTest
import HTTPTypes
@testable import DynaMoE

// MARK: - Blocking 1: image-expanded prompt pricing shared with launchTurn

final class LocalPreflightImagePricingTests: XCTestCase {

    private func writeTempConfig(_ json: String, name: String = "config.json") throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("PR155ImgPrice-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        try Data(json.utf8).write(to: dir.appendingPathComponent(name))
        return dir
    }

    private func nemoParamsJSON() -> String {
        """
        {
          "dim": 64, "n_layers": 2, "head_dim": 16, "hidden_dim": 128,
          "n_heads": 2, "n_kv_heads": 1, "vocab_size": 128,
          "max_position_embeddings": 262144, "rope_theta": 10000.0, "norm_eps": 1e-5,
          "nope": "nope", "ffn_type": "squared_relu",
          "hybrid_layer_pattern": "M*",
          "dsa": {"topk": 4, "n_heads": 2, "head_dim": 8},
          "moe": {"num_experts": 4, "num_experts_per_tok": 2,
                  "num_shared_experts": 1,
                  "expert_hidden_dim": 32, "expert_latent_dim": 32},
          "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 8,
                  "v_head_dim": 4, "conv_kernel_size": 4, "num_householder": 2},
          "residual": {"wide_residual": {"num_residuals": 3}},
          "quantization": {},
          "vision_encoder": {
            "image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
            "intermediate_size": 6144, "num_hidden_layers": 30, "num_attention_heads": 16,
            "mm_projector_id": "patch_merge", "spatial_merge_size": 2,
            "hidden_size": 2048, "num_channels": 3, "image_size": 1540,
            "max_image_size": 1540, "patch_size": 14, "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": true, "adapter_bias": false,
            "projector_gelu_tanh_approximate": true
          }
        }
        """
    }

    private func image(width: Int, height: Int) -> TurnImage {
        TurnImage(
            rgb: [UInt8](repeating: 128, count: width * height * 3),
            width: width, height: height, sha256: "test-\(width)x\(height)"
        )
    }

    /// Review repro: NemoChonk window = 32,768; 31,000 text tokens + one
    /// 1540x1540 image (55x56 = 3,080 positions). Unexpanded count (31,001)
    /// would NOT compact; expanded count (34,080) MUST compact, and the
    /// reply clamp must use the expanded count too.
    func testNemoChonkImageExpansionTriggersPreflightAtTheReviewBoundary() throws {
        let dir = try writeTempConfig(nemoParamsJSON(), name: "params.json")
        var config = ModelConfig()
        config.modelType = "mistral_large5"
        config.architectures = ["MistralLarge5ForConditionalGeneration"]
        let marker: UInt32 = 10
        var ids = [UInt32](repeating: 42, count: 31_000)
        ids.append(marker)
        let img = image(width: 1540, height: 1540)

        let priced = try LocalPromptImagePricing.pricedPromptTokens(
            modelConfig: config, modelPath: dir.path,
            promptTokenIds: ids, images: [img], carriedImageSpans: []
        )
        let grid = try NemoChonkVisionPixels.grid(width: 1540, height: 1540)
        XCTAssertEqual(grid.promptTokens, 3_080)
        XCTAssertEqual(priced, 31_000 + 3_080) // 31,000 text + 3,080 span = 34,080
        XCTAssertEqual(priced, 34_080)

        let window = 32_768
        // Unexpanded count would have missed pre-flight entirely:
        XCTAssertFalse(LocalContextPolicy.shouldCompact(
            promptTokens: ids.count, window: window, reservedTokens: 8_192
        ))
        // Expanded count triggers pre-flight:
        XCTAssertTrue(LocalContextPolicy.shouldCompact(
            promptTokens: priced, window: window, reservedTokens: 8_192
        ))
        // And when it fits inside the window, effectiveReplyTokens uses expanded
        // headroom. NemoChonk's own rule: 1-position slack and NO reserved last
        // position (`NemoChonkPreflight` returns `contextLength - prompt`), so
        // `window - smallerPriced` (688), not `window - smallerPriced - 1`.
        let smallerIds = [UInt32](repeating: 42, count: 29_000) + [marker]
        let smallerPriced = try LocalPromptImagePricing.pricedPromptTokens(
            modelConfig: config, modelPath: dir.path,
            promptTokenIds: smallerIds, images: [img], carriedImageSpans: []
        )
        XCTAssertEqual(smallerPriced, 32_080)
        XCTAssertEqual(
            LocalContextPolicy.effectiveReplyTokens(
                requested: 8_192, promptTokens: smallerPriced, window: window,
                minimumPromptSlack: 1, reservesLastPosition: false
            ),
            window - smallerPriced
        )
    }

    /// Inkling 2: one 4096x4096 image expands to 103x103 = 10,609 positions
    /// pre-flight must see. Also verifies
    /// carried spans (spliced continuation) are NOT double-counted.
    func testInkling2ImageExpansionAndCarriedSpansPricing() throws {
        let json = Inkling2ConfigTests.smallJSON
            .replacingOccurrences(of: "\"model_max_length\": 4096", with: "\"model_max_length\": 1048576")
            .replacingOccurrences(
                of: "\"text_config\": {",
                with: """
                "vision_config": {
                  "model_type": "inkling2_vision", "text_hidden_size": 64,
                  "temporal_patch_size": 2, "native_patch_size": 20,
                  "adapter_merge_size": 2, "projection_hidden_dim": 16,
                  "projector_bias": false, "hidden_size": 32, "num_hidden_layers": 1,
                  "num_attention_heads": 4, "mlp_ratio": 4.0, "posemb_grid_size": 4,
                  "layer_norm_eps": 1e-05
                },
                "text_config": {
                """
            )
        let dir = try writeTempConfig(json)
        var config = ModelConfig()
        config.modelType = "inkling2_loop"
        config.architectures = ["Inkling2LoopForConditionalGeneration"]
        let marker: UInt32 = 15 // from smallJSON image_token_id
        let big = image(width: 4096, height: 4096)
        let ids = [UInt32](repeating: 7, count: 30_000) + [marker]
        let freshPriced = try LocalPromptImagePricing.pricedPromptTokens(
            modelConfig: config, modelPath: dir.path,
            promptTokenIds: ids, images: [big], carriedImageSpans: []
        )
        XCTAssertEqual(freshPriced, 30_000 + 10_609)
        XCTAssertTrue(LocalContextPolicy.shouldCompact(
            promptTokens: freshPriced, window: 40_000, reservedTokens: 8_192
        ))
        XCTAssertFalse(LocalContextPolicy.shouldCompact(
            promptTokens: ids.count, window: 40_000, reservedTokens: 8_192
        ))

        // Carried span: prompt already holds the expanded tokens, so length is its own.
        let span = TurnImageSpan(sha256: big.sha256, width: 4096, height: 4096, range: 30_000..<(30_000 + 10_609))
        let carriedPriced = try LocalPromptImagePricing.pricedPromptTokens(
            modelConfig: config, modelPath: dir.path,
            promptTokenIds: [UInt32](repeating: 99, count: 40_609),
            images: [big], carriedImageSpans: [span]
        )
        XCTAssertEqual(carriedPriced, 40_609)
    }

    /// DeepSeek V4.1: `spanPositions` from `DeepSeekV41TurnImages.price` is what
    /// pre-flight compares, and carried spans are not double-counted.
    func testDeepSeekImageExpansionAndCarriedSpansPricing() throws {
        let json = """
        {"model_type": "deepseek_v41", "architectures": ["DeepseekV41ForCausalLM"],
         "image_token_id": 129264,
         "vision_config": {"num_hidden_layers": 2, "patch_size": 14, "downsample_ratio": 3,
                           "min_pixels": 65536, "max_image_tokens": 1024, "image_token_id": 129264},
         "text_config": {"num_hidden_layers": 2, "hidden_size": 512, "num_attention_heads": 2,
           "head_dim": 512, "qk_rope_head_dim": 64, "vocab_size": 130000,
           "max_position_embeddings": 1048576,
           "n_routed_experts": 2, "n_activated_experts": 1}}
        """
        let dir = try writeTempConfig(json)
        var config = ModelConfig()
        config.modelType = "deepseek_v41"
        config.architectures = ["DeepseekV41ForCausalLM"]
        let marker: UInt32 = 129_264
        let img = image(width: 512, height: 512)
        let ids: [UInt32] = [1, 2, marker, 3, 4]
        let dsInput = DeepSeekV41ImageInput(rgb: img.rgb, width: img.width, height: img.height, sha256: img.sha256)
        let dsConfig = try DeepSeekV41Config.decode(
            contentsOf: dir.appendingPathComponent("config.json")
        )
        let expected = try DeepSeekV41TurnImages.price(
            tokenIds: ids, images: [dsInput], spec: dsConfig.vision
        ).promptTokens
        let priced = try LocalPromptImagePricing.pricedPromptTokens(
            modelConfig: config, modelPath: dir.path,
            promptTokenIds: ids, images: [img], carriedImageSpans: []
        )
        XCTAssertEqual(priced, expected)
        XCTAssertGreaterThan(priced, ids.count)

        // Carried span covering the expanded positions:
        let expandedCount = expected
        let span = TurnImageSpan(
            sha256: img.sha256, width: img.width, height: img.height,
            range: 2..<(2 + (expandedCount - 4))
        )
        let carriedIds = [UInt32](repeating: marker, count: span.range.count)
        var fullIds: [UInt32] = [1, 2]
        fullIds.append(contentsOf: carriedIds)
        fullIds.append(contentsOf: [3, 4])
        XCTAssertEqual(fullIds.count, expandedCount)
        let carriedPriced = try LocalPromptImagePricing.pricedPromptTokens(
            modelConfig: config, modelPath: dir.path,
            promptTokenIds: fullIds, images: [img], carriedImageSpans: [span]
        )
        XCTAssertEqual(carriedPriced, expandedCount)
    }

    /// A re-encoded prompt (`promptTokens == nil`) drops carried spans in
    /// `CompletionTurnRequest.imageSpans`; the pre-flight's `effectiveCarriedSpans`
    /// rule must match that so re-encoded prompts price as `.fresh`.
    func testReencodedPromptPricesAsFreshNotCarried() throws {
        let dir = try writeTempConfig(nemoParamsJSON(), name: "params.json")
        var config = ModelConfig()
        config.modelType = "mistral_large5"
        let img = image(width: 56, height: 56) // 2x2 grid -> 2*3 = 6 positions
        let ids: [UInt32] = [1, 10, 2]
        // Re-encoded: carriedImageSpans passed as [] -> prices 3 - 1 + 6 = 8.
        let fresh = try LocalPromptImagePricing.pricedPromptTokens(
            modelConfig: config, modelPath: dir.path,
            promptTokenIds: ids, images: [img], carriedImageSpans: []
        )
        XCTAssertEqual(fresh, 8)
    }
}

// MARK: - Blocking 2 & 3: continuation suffix framing across families

final class LocalPromptContinuationFramingTests: XCTestCase {

    private let dialect = DeepSeekV41PromptDialect()

    private func config(_ type: String, arch: String? = nil) -> ModelConfig {
        var c = ModelConfig()
        c.modelType = type
        c.architectures = arch.map { [$0] }
        return c
    }

    private func append(
        _ base: String,
        _ suffix: LocalContinuationSuffix,
        config: ModelConfig?,
        supportsThinking: Bool = true,
        thinking: Bool
    ) -> String {
        LocalPromptContinuation.appendingSuffix(
            to: base, suffix: suffix, modelConfig: config,
            modelSupportsThinking: supportsThinking, thinkingEnabled: thinking,
            promptDialect: dialect
        )
    }

    /// (a) `afterSealedTurn` directives get NO assistant prefix appended after
    /// `</system>` and no extra newline after `<|im_end|>` — matching live's
    /// `formattedPrompt + assistantTurnText + synthesisDirective` byte-for-byte
    /// on ChatML (thinking on and off), DeepSeek and Spark.
    func testAfterSealedTurnDirectivesMatchLiveBytesAcrossFamilies() {
        let chatml = config("qwen3")
        let directive = ChatPromptFormatter.harnessInstructionSuffix(
            "Write your final answer.", modelConfig: chatml, in: .afterSealedTurn
        )
        let suffix = LocalPromptContinuation.directiveSuffix(
            directive, modelConfig: chatml, thinkingEnabled: true, promptDialect: dialect
        )
        XCTAssertEqual(suffix.kind, .directive(opensAssistantTurn: false))

        for thinking in [true, false] {
            // Live: formattedPrompt (ends with assistant prefix) + assistantTurnText + directive.
            let livePrefix = "<|im_start|>user\nhi<|im_end|>\n" + LocalPromptContinuation.assistantGenerationPrefix(
                modelConfig: chatml, modelSupportsThinking: true,
                thinkingEnabled: thinking, promptDialect: dialect
            )
            // `finalDecoded` is what the model generated AFTER `livePrefix`
            // (the prompt already opened `<think>`), so it carries no leading `<think>`.
            let assistantTurnText = thinking ? "reasoning\n</think>\n\nanswer<|im_end|>" : "answer<|im_end|>"
            let live = livePrefix + assistantTurnText + directive
            // Rebuilt base from renderLocalWeightsPrompt: prior assistant turn + trailing assistant prefix.
            // `renderLocalWeightsPrompt` writes `<think>\n\n</think>\n\n` whenever
            // `modelSupportsThinking` is true and `thinkingContent` is empty.
            let priorBody = thinking ? "<think>\nreasoning\n</think>\n\nanswer" : "<think>\n\n</think>\n\nanswer"
            let rebuiltBase = "<|im_start|>user\nhi<|im_end|>\n"
                + "<|im_start|>assistant\n" + priorBody + "<|im_end|>\n"
                + LocalPromptContinuation.assistantGenerationPrefix(
                    modelConfig: chatml, modelSupportsThinking: true,
                    thinkingEnabled: thinking, promptDialect: dialect
                )
            let rebuilt = append(rebuiltBase, suffix, config: chatml, thinking: thinking)
            XCTAssertEqual(rebuilt, live, "ChatML afterSealedTurn must match live byte-for-byte (thinking=\(thinking))")
            XCTAssertFalse(TurnTextSplitter.promptRequestsThinking(rebuilt), "directive must not request thinking")
        }

        // DeepSeek afterSealedTurn: no `<|Assistant|><think>` inserted after `</system>`.
        let ds = config("deepseek_v41", arch: "DeepseekV41ForCausalLM")
        let dsDirective = ChatPromptFormatter.harnessInstructionSuffix(
            "Write your final answer.", modelConfig: ds, in: .afterSealedTurn
        )
        let dsSuffix = LocalPromptContinuation.directiveSuffix(
            dsDirective, modelConfig: ds, thinkingEnabled: true, promptDialect: dialect
        )
        let dsBase = "<｜begin▁of▁sentence｜><｜User｜>hi<｜end▁of▁sentence｜><｜Assistant｜><think>\n"
            + "r</think>a<｜end▁of▁sentence｜>" + dialect.assistantPrefix(thinkingEnabled: true)
        let dsRebuilt = append(dsBase, dsSuffix, config: ds, thinking: true)
        XCTAssertTrue(dsRebuilt.hasSuffix("</system>"), dsRebuilt)
        XCTAssertFalse(dsRebuilt.contains("</system>" + dialect.assistantPrefix(thinkingEnabled: true)), dsRebuilt)
        XCTAssertFalse(TurnTextSplitter.promptRequestsThinking(dsRebuilt))
    }

    /// (b) Spark with `thinkingEnabled == false` strips `<|Bot|></think>` from
    /// `basePrompt` and recognizes `<|Bot|></think>` on tool-response suffixes
    /// and directives — never landing inside an unclosed `<|Bot|></think>` or
    /// emitting a duplicate `<|Bot|>` opener.
    func testSparkThinkingOffPrefixStrippingAndSuffixDetection() {
        let spark = config("spark2_5", arch: "Spark2ForCausalLM")
        let prefix = LocalPromptContinuation.assistantGenerationPrefix(
            modelConfig: spark, modelSupportsThinking: true, thinkingEnabled: false, promptDialect: dialect
        )
        let botBase = ChatPromptFormatter.sparkStartOfSentence + ChatPromptFormatter.sparkBotMarker
        XCTAssertEqual(prefix, botBase + "</think>")

        // Directive with opensAssistantTurn: true (insideAssistantTurn-style ending in Bot prefix).
        let dirText = "<system>Re-emit</system>" + botBase + "</think>"
        let dirSuffix = LocalPromptContinuation.directiveSuffix(
            dirText, modelConfig: spark, thinkingEnabled: false, promptDialect: dialect
        )
        XCTAssertEqual(dirSuffix.kind, .directive(opensAssistantTurn: true))
        let base = "<｜start▁of▁sentence｜><|User|>hi<｜end▁of▁sentence｜>" + prefix
        let rebuilt = append(base, dirSuffix, config: spark, supportsThinking: false, thinking: false)
        XCTAssertEqual(rebuilt.components(separatedBy: botBase).count - 1, 1, rebuilt)
        XCTAssertTrue(rebuilt.hasSuffix(botBase + "</think>"))

        // Tool response turn from `formatSparkToolResponseTurn` (thinking off).
        let toolTurn = AgentHarness.shared.formatSparkToolResponseTurn(
            responses: [#"{"tool":"shell_run","status":"success","result":{"output":"spark-result-body"}}"#],
            includeAssistantPrefix: true, thinkingEnabled: false
        )
        let toolSuffix = LocalContinuationSuffix(text: toolTurn, kind: .toolResponse)
        let toolRebuilt = append(base, toolSuffix, config: spark, supportsThinking: false, thinking: false)
        XCTAssertEqual(toolRebuilt.components(separatedBy: botBase).count - 1, 1, toolRebuilt)
        XCTAssertTrue(toolRebuilt.hasSuffix(botBase + "</think>"))
        XCTAssertTrue(toolRebuilt.contains("spark-result-body"), toolRebuilt)
        XCTAssertTrue(toolRebuilt.contains("tool_response"), toolRebuilt)
    }

    /// (c) Gemma `.toolResponse` keeps relay reports inside ONE `<|turn>model`
    /// block (no `<turn|>` between the prior model turn and `<|tool_response>`,
    /// and no fresh `<|turn>model` around bare `<|tool_response>` blocks).
    func testGemmaRelayToolResponseStaysInOneModelTurn() {
        let gemma = config("gemma4", arch: "Gemma4ForConditionalGeneration")
        let runId = UUID()
        let report = "[SUBAGENT_RESULT] id=\(runId.uuidString) status=completed role=researcher\nReport body"
        let framed = AgentHarness.shared.formatGemmaToolResponseTurn(
            responses: [report], toolNames: ["subagent"], thinkingEnabled: true
        )
        let suffix = LocalContinuationSuffix(text: framed, kind: .toolResponse)
        let base = "<bos><|turn>user\nhi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>calling tool"
            + AgentHarness.formatGemmaToolCall(name: "subagent", arguments: [:])
            + "<turn|>\n<|turn>model\n"
        let rebuilt = append(base, suffix, config: gemma, thinking: true)
        // Exactly one `<|turn>model` after `<|turn>user` (the re-opened model turn).
        XCTAssertEqual(rebuilt.components(separatedBy: "<|turn>model\n").count - 1, 1, rebuilt)
        // No `<turn|>` between the call and the `<|tool_response>` block.
        guard let callRange = rebuilt.range(of: "<tool_call|>"),
              let respRange = rebuilt.range(of: "<|tool_response>") else {
            return XCTFail("missing call or response block in \(rebuilt)")
        }
        let between = String(rebuilt[callRange.upperBound..<respRange.lowerBound])
        XCTAssertFalse(between.contains("<turn|>"), "Gemma must not seal between call and response: \(between)")
        XCTAssertFalse(between.contains("<|turn>model"), "must not open a fresh model turn for responses: \(between)")
        XCTAssertTrue(rebuilt.hasSuffix("<tool_response|><|channel>thought\n"), rebuilt)
        XCTAssertTrue(TurnTextSplitter.promptRequestsThinking(rebuilt))
        XCTAssertTrue(LocalPromptContinuation.promptDeliversReports(rebuilt, reports: [report]))

        // Thinking off: ends with `<tool_response|>` and does not request thinking.
        let framedOff = AgentHarness.shared.formatGemmaToolResponseTurn(
            responses: [report], toolNames: ["subagent"], thinkingEnabled: false
        )
        let rebuiltOff = append(
            base, LocalContinuationSuffix(text: framedOff, kind: .toolResponse),
            config: gemma, thinking: false
        )
        XCTAssertTrue(rebuiltOff.hasSuffix("<tool_response|>"), rebuiltOff)
        XCTAssertFalse(TurnTextSplitter.promptRequestsThinking(rebuiltOff))
    }

    /// (d) Ling truncated-call with `thinkingEnabled == false` produces ONE
    /// `<role>ASSISTANT</role>` opener and well-formed `<think></think>`.
    func testLingThinkingOffTruncatedCallHasSingleAssistantOpener() {
        let ling = config("bailing_moe", arch: "BailingMoeForCausalLM")
        let formatted = AgentHarness.shared.formatLingTruncatedToolCallTurn(thinkingEnabled: false)
        XCTAssertFalse(formatted.contains("<think</think>"), "typo must be fixed: \(formatted)")
        XCTAssertTrue(formatted.hasSuffix("<role>ASSISTANT</role>\n<think></think>"))
        let continuationTurn = "\n" + formatted
        let suffix = LocalPromptContinuation.directiveSuffix(
            continuationTurn, modelConfig: ling, thinkingEnabled: false, promptDialect: dialect
        )
        let base = "<role>HUMAN</role>hi<|role_end|><role>ASSISTANT</role>\n<think></think>"
        let rebuilt = append(base, suffix, config: ling, thinking: false)
        XCTAssertEqual(rebuilt.components(separatedBy: "<role>ASSISTANT</role>").count - 1, 1, rebuilt)
        XCTAssertTrue(rebuilt.hasSuffix("<role>ASSISTANT</role>\n<think></think>"))
    }

    /// ChatML `insideAssistantTurn` matches live byte-for-byte with ONE newline
    /// between `<|im_end|>` and `<|im_start|>system` (no double newline).
    func testChatMLInsideAssistantTurnMatchesLiveByteForByte() {
        let chatml = ModelConfig()
        for thinking in [true, false] {
            let directive = ChatPromptFormatter.harnessInstructionSuffix(
                "Re-emit the call", modelConfig: chatml,
                in: .insideAssistantTurn, thinkingEnabled: thinking
            )
            let suffix = LocalPromptContinuation.directiveSuffix(
                directive, modelConfig: chatml, thinkingEnabled: thinking, promptDialect: dialect
            )
            let prefix = LocalPromptContinuation.assistantGenerationPrefix(
                modelConfig: chatml, modelSupportsThinking: true,
                thinkingEnabled: thinking, promptDialect: dialect
            )
            // Live's `assistantTurnText` is the model's generation AFTER `prefix`
            // (which already opened `<think>` when thinking is on), closed with `<|im_end|>`.
            let assistantTurnText = thinking ? "prior thought\n</think>\n\nanswer<|im_end|>" : "answer<|im_end|>"
            let live = "<|im_start|>user\nhi<|im_end|>\n" + prefix + assistantTurnText + directive
            let rebuiltTurnBody = thinking
                ? "<think>\nprior thought\n</think>\n\nanswer"
                : "<think>\n\n</think>\n\nanswer"
            let base = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n" + rebuiltTurnBody + "<|im_end|>\n" + prefix
            let rebuilt = append(base, suffix, config: chatml, thinking: thinking)
            XCTAssertEqual(rebuilt, live, "insideAssistantTurn thinking=\(thinking)")
            XCTAssertTrue(rebuilt.contains("<|im_end|>\n<|im_start|>system\nRe-emit the call"))
        }
    }

    /// Blocking 2: the loop-guard synthesis pre-flight suffix is ONLY
    /// `synthesisDirective` — tool outputs already in `messages` are rendered
    /// ONCE by `renderLocalWeightsPrompt`, never duplicated by the suffix.
    func testLoopGuardSynthesisSuffixDoesNotDuplicateToolOutputs() throws {
        let chatml = ModelConfig()
        let toolOutput = "unique-tool-output-payload-12345"
        // Simulate what `renderLocalWeightsPrompt` produces for a message whose
        // `toolCalls[i].output` holds `toolOutput`.
        let renderedBase = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nq<|im_end|>\n"
            + "<|im_start|>assistant\n<think>\n\n</think>\n\n[tool_call]\n<function=shell_run>\n</function>\n[/tool_call]<|im_end|>\n"
            + AgentHarness.shared.formatToolResponseTurn(
                responses: [toolOutput], includeThinkSuffix: false, includeAssistantPrefix: false
            )
            + "<|im_start|>assistant\n<think>\n"
        let synthesisDirective = ChatPromptFormatter.harnessInstructionSuffix(
            "IMPORTANT: All tool use is now DISABLED for this task. Just answer.",
            modelConfig: chatml, in: .afterSealedTurn
        )
        // The fixed call site passes ONLY `synthesisDirective` (never `synthesisToolSuffix + synthesisDirective`).
        let suffix = LocalPromptContinuation.directiveSuffix(
            synthesisDirective, modelConfig: chatml, thinkingEnabled: true, promptDialect: dialect
        )
        let rebuilt = append(renderedBase, suffix, config: chatml, thinking: true)
        XCTAssertEqual(
            rebuilt.components(separatedBy: toolOutput).count - 1, 1,
            "tool output must appear exactly once after pre-flight rebuild"
        )
        XCTAssertTrue(rebuilt.contains("IMPORTANT: All tool use is now DISABLED"))
        XCTAssertFalse(TurnTextSplitter.promptRequestsThinking(rebuilt))
    }

    /// DeepSeek `.toolResponse` relay suffix replaces the trailing assistant
    /// prefix with `toolOutputBegin...toolOutputEnd` + assistant prefix, matching
    /// `formatDeepSeekV41ToolResponseTurn` live with no duplicate `<|Assistant|>`.
    func testDeepSeekRelayToolResponseFraming() {
        let ds = config("deepseek_v41", arch: "DeepseekV41ForCausalLM")
        let runId = UUID()
        let report = "[SUBAGENT_RESULT] id=\(runId.uuidString) status=completed role=researcher\nDS report"
        let framed = AgentHarness.shared.formatDeepSeekV41ToolResponseTurn(
            responses: [report], thinkingEnabled: true, promptDialect: dialect
        )
        let suffix = LocalContinuationSuffix(text: framed, kind: .toolResponse)
        let base = dialect.markers.beginOfSentence + dialect.markers.user + "hi"
            + dialect.markers.endOfSentence + "answer" + dialect.markers.endOfSentence
            + dialect.assistantPrefix(thinkingEnabled: true)
        let rebuilt = append(base, suffix, config: ds, thinking: true)
        XCTAssertEqual(rebuilt.components(separatedBy: dialect.markers.assistant).count - 1, 1, rebuilt)
        XCTAssertTrue(rebuilt.hasSuffix(dialect.assistantPrefix(thinkingEnabled: true)))
        XCTAssertTrue(LocalPromptContinuation.promptDeliversReports(rebuilt, reports: [report]))
    }
}

// MARK: - Blocking 4: NemoChonk cached > affordable in launchTurn reuse

final class NemoChonkCachedGraphReuseTests: XCTestCase {

    /// The exact scenario from the review: cached 160,000-row graph, budget
    /// drops `affordable` to 60,000. `provisionedRows` rebuilds at `required`
    /// (the 32,768 floor for this small prompt), and the reuse predicate MUST
    /// refuse the 160,000-row graph (both device and host) so `launchTurn`
    /// drops and rebuilds at `contextLength` before running.
    func testOversizedCachedGraphIsNotReusedWhenBudgetDrops() {
        let cached = 160_000
        let affordable = 60_000
        let contextLength = NemoChonkContextBudget.provisionedRows(
            promptTokens: 10_000, requestedReplyTokens: 1_024,
            affordable: affordable, cached: cached
        )
        XCTAssertEqual(contextLength, 32_768)
        // Device reuse check (with affordable bound) refuses the 160k graph:
        XCTAssertFalse(CompletionEngine.cachedNemoChonkDeviceIsUsable(
            deviceDisabled: false, cachedPath: "/snap", cachedContextLength: cached,
            snapshotPath: "/snap", contextLength: contextLength,
            affordableContextLength: affordable
        ))
        // Pure reuse helper (shared by device and host paths) agrees:
        XCTAssertFalse(CompletionEngine.nemoChonkCachedGraphIsReusable(
            cachedContextLength: cached,
            requiredContextLength: contextLength,
            affordableContextLength: affordable
        ))
    }

    /// Prompt between `affordable` and `cached` (80k prompt, 60k affordable,
    /// 160k cached): the oversized cached graph is NOT reused; `contextLength`
    /// is 60k and `NemoChonkPreflight.check` refuses against 60k (the budget's
    /// real answer), never silently running on an unbudgeted 160k graph.
    func testPromptBetweenAffordableAndCachedDoesNotReuseOverBudgetGraph() {
        let cached = 160_000
        let affordable = 60_000
        let contextLength = NemoChonkContextBudget.provisionedRows(
            promptTokens: 80_000, requestedReplyTokens: 4_096,
            affordable: affordable, cached: cached
        )
        XCTAssertEqual(contextLength, 60_000)
        XCTAssertFalse(CompletionEngine.nemoChonkCachedGraphIsReusable(
            cachedContextLength: cached,
            requiredContextLength: contextLength,
            affordableContextLength: affordable
        ))
        XCTAssertThrowsError(try NemoChonkPreflight.check(
            promptTokens: 80_000, contextLength: contextLength, requestedReplyTokens: 4_096
        )) { error in
            guard case NemoChonkPreflightError.promptTooLong(let p, let avail)? = error as? NemoChonkPreflightError else {
                return XCTFail("expected promptTooLong, got \(error)")
            }
            XCTAssertEqual(p, 80_000)
            XCTAssertEqual(avail, 60_000)
        }
    }

    /// Control: a cached graph that fits `affordable` AND covers `contextLength`
    /// IS still reused (geometric reuse preserved when budget allows).
    func testFittingCachedGraphIsStillReused() {
        XCTAssertTrue(CompletionEngine.nemoChonkCachedGraphIsReusable(
            cachedContextLength: 65_536,
            requiredContextLength: 32_768,
            affordableContextLength: 200_000
        ))
        XCTAssertTrue(CompletionEngine.cachedNemoChonkDeviceIsUsable(
            deviceDisabled: false, cachedPath: "/snap", cachedContextLength: 65_536,
            snapshotPath: "/snap", contextLength: 32_768,
            affordableContextLength: 200_000
        ))
        // Default parameter (callers that do not pass affordable) keeps old behavior:
        XCTAssertTrue(CompletionEngine.cachedNemoChonkDeviceIsUsable(
            deviceDisabled: false, cachedPath: "/snap", cachedContextLength: 65_536,
            snapshotPath: "/snap", contextLength: 32_768
        ))
        // Too small for required is still refused:
        XCTAssertFalse(CompletionEngine.nemoChonkCachedGraphIsReusable(
            cachedContextLength: 16_384,
            requiredContextLength: 32_768,
            affordableContextLength: 200_000
        ))
    }
}

// MARK: - Medium 5 & 6: Stop during pre-flight, step-0 identity/mode

@MainActor
final class PreflightLifecycleRound2Tests: XCTestCase {

    /// Medium 5: Stop during a pre-flight park must still report
    /// `stoppedLiveTurn == true` (so `ActionApprovalManager.cancel`,
    /// `UserQuestionCenter.cancel` and `SubagentManager.cancelTurnRuns` run)
    /// while `usedEngine == false` (a summarizer-only park publishes no engine
    /// teardown). A launched engine turn still reports `usedEngine == true`.
    func testStopTeardownPlanForPreflightParkCancelsSubagentsWithoutEngineTeardown() {
        var store = TurnStore()
        let chat = UUID()
        let turnId = UUID()
        store.beginIdentity(sessionId: chat, agentTurnId: turnId)
        _ = store.begin(
            sessionId: chat, isContinuation: true, kind: .localWeights,
            runsAgentLoop: true, agentMode: .plan
        )
        let priorTask = Task<Void, Never> {}
        store.setTask(priorTask, for: chat)

        // Before pre-flight: a normal local engine turn uses the engine.
        let normalPlan = ContentView.stopTeardownPlan(
            record: store.record(chat), identity: store.identity(chat)
        )
        XCTAssertTrue(normalPlan.usedEngine)
        XCTAssertTrue(normalPlan.stoppedLiveTurn)

        // Enter pre-flight park (as `handleLocalContextPreflight` does).
        let token = store.parkForPreflight(
            sessionId: chat, kind: .localWeights, runsAgentLoop: true
        )
        let compactionTask = Task<Void, Never> {}
        store.setPreflightTask(compactionTask, for: chat, token: token)

        // Read BEFORE `cancelLocalContextPreflights` (the fixed order in `stopGeneration`):
        let plan = ContentView.stopTeardownPlan(
            record: store.record(chat), identity: store.identity(chat)
        )
        XCTAssertTrue(plan.isPreflightPark)
        XCTAssertFalse(plan.usedEngine, "a summarizer-only pre-flight must not publish an engine teardown")
        XCTAssertTrue(plan.stoppedLiveTurn, "Stop during pre-flight must cancel subagents and approvals")
        XCTAssertEqual(plan.agentTurnId, turnId, "subagent cancellation is scoped to this turn's id")

        // What the OLD order (cancel first, read after) produced — pinned as broken:
        store.end(chat)
        let afterCancel = ContentView.stopTeardownPlan(
            record: store.record(chat), identity: store.identity(chat)
        )
        XCTAssertFalse(afterCancel.stoppedLiveTurn, "reading after cancel loses the turn (why order matters)")
    }

    /// Medium 6: a step-0 pre-flight relaunch preserves `agentTurnId` and
    /// `TurnIdentity.mode` (so `localPreflightCounts` is not orphaned and step 1
    /// keeps the pinned mode), and `TurnStore.begin` from a pre-flight park
    /// still builds a tool set for the turn.
    func testStep0PreflightRelaunchPreservesTurnIdentityAndMode() {
        XCTAssertFalse(ContentView.isTurnContinuation(
            agentStep: 0, isInThinkingContinuation: false, preservingTurnIdentity: false
        ))
        XCTAssertTrue(ContentView.isTurnContinuation(
            agentStep: 0, isInThinkingContinuation: false, preservingTurnIdentity: true
        ))

        var store = TurnStore()
        let chat = UUID()
        // Step 0 mints identity A and sets mode .plan.
        let idA = store.continueIdentity(sessionId: chat, isContinuation: false)
        store.setMode(.plan, for: chat)
        // Step-0 pre-flight parks (with no prior record, `parkForPreflight`
        // builds a tool set from the turn's pinned mode).
        let token = store.parkForPreflight(
            sessionId: chat, kind: .localWeights, runsAgentLoop: true
        )
        XCTAssertEqual(store.identity(chat)?.agentTurnId, idA)
        XCTAssertEqual(store.mode(chat), .plan)

        // Relaunch with `preservingTurnIdentity: true` -> isContinuation = true:
        let isContinuation = ContentView.isTurnContinuation(
            agentStep: 0, isInThinkingContinuation: false, preservingTurnIdentity: true
        )
        let idOnRelaunch = store.continueIdentity(sessionId: chat, isContinuation: isContinuation)
        XCTAssertEqual(idOnRelaunch, idA, "pre-flight relaunch must not mint a new agentTurnId")
        XCTAssertEqual(store.mode(chat), .plan, "pre-flight relaunch must keep pinned mode")

        // `turns.begin` replaces the park and keeps identity + builds a tool set:
        _ = store.begin(
            sessionId: chat, isContinuation: isContinuation, kind: .localWeights,
            runsAgentLoop: true, agentMode: .plan
        )
        XCTAssertNotNil(store.toolSet(for: chat), "continuation from a pre-flight park must have a tool set")
        XCTAssertEqual(store.mode(chat), .plan)
        XCTAssertNil(store.record(chat)?.preflightToken)
        _ = token
    }
}

// MARK: - Medium 7: HeadlessAgentLoop reply reserve & hard-trim bound

final class HeadlessLoopBudgetRound2Tests: XCTestCase {

    /// Cloud subagents reserve ~20% of window (not 50% from the raw 32,768
    /// default), so on a 32,768 window history gets ~65,538 chars (~80%).
    /// Local subagents reserve a usable share via
    /// `LocalContextPolicy.subagentReplyReserve` (at least 512 tokens, at most
    /// window/8) so history can still use ~87.5% of the window without leaving
    /// only a 64-token reply.
    func testEffectiveReplyReserveLeavesExpectedHistoryBudget() {
        // Cloud 20% reserve on 32,768: 6,554 tokens -> 16,385 chars reserve.
        let cloudReserve = CloudContextPolicy.replyBudgetResolution(
            requested: AgentSampling.defaultMaxTokens, window: 32_768, outputLimit: nil
        ).effective
        XCTAssertEqual(cloudReserve, 6_554)
        let cloudBudget = HeadlessAgentLoop.contextCharacterBudget(
            forContextWindow: 32_768, reservedReplyTokens: cloudReserve
        )
        XCTAssertEqual(cloudBudget, 65_535)
        XCTAssertGreaterThan(cloudBudget, 60_000, "cloud history must not be squeezed to 50% of window")

        // Local reserve: 4,096 tokens (window/8) -> 10,240 chars, leaving
        // 81,920 - 10,240 = 71,680 chars (~87.5% of the window).
        let localReserve = LocalContextPolicy.subagentReplyReserve(
            requestedReplyTokens: AgentSampling.defaultMaxTokens, window: 32_768
        )
        XCTAssertEqual(localReserve, 4_096)
        let localBudget = HeadlessAgentLoop.contextCharacterBudget(
            forContextWindow: 32_768, reservedReplyTokens: localReserve
        )
        XCTAssertEqual(localBudget, 71_680)
        XCTAssertGreaterThan(localBudget, 70_000, "local history can still use most of the window")
    }

    /// `hardTrimIfNeeded` is a REAL hard bound on small windows even when
    /// `budget < 400 * messageCount` or `overheadCharacters` is large: the
    /// returned history's counted characters never exceed `max(0, budget - overhead)`
    /// (and the template framing allowance is counted in that overhead).
    func testHardTrimBoundsHistoryOnTinyWindowsAndLargeOverhead() {
        let bigText = String(repeating: "x", count: 20_000)
        var messages: [AgentBackendMessage] = [.user("Task: " + bigText)]
        for i in 0..<12 {
            messages.append(.assistant(
                text: bigText, thinking: bigText,
                calls: [AgentToolCall(
                    id: "c\(i)", name: "file_write",
                    arguments: ["content": bigText], rawArguments: "{\"content\":\"\(bigText)\"}",
                    rawText: ""
                )],
                rawText: nil
            ))
            messages.append(.toolResult(
                callId: "c\(i)", name: "file_write", content: bigText, isError: false
            ))
        }

        for window in [1_024, 2_048, 4_096, 8_192, 16_384] {
            let reserve: Int = 512
            let budget = HeadlessAgentLoop.contextCharacterBudget(
                forContextWindow: window, reservedReplyTokens: reserve
            )
            for overhead in [0, budget / 2, max(0, budget - 100)] {
                let compacted = HeadlessAgentLoop.compactContextIfNeeded(
                    messages, overheadCharacters: overhead,
                    contextWindow: window, reservedReplyTokens: reserve
                )
                let historyChars = compacted.reduce(0) {
                    $0 + HeadlessAgentLoop.contextCharacterCount(of: $1)
                }
                XCTAssertLessThanOrEqual(
                    historyChars, max(0, budget - overhead),
                    "history must fit budget=\(budget) overhead=\(overhead) (window=\(window))"
                )
                XCTAssertFalse(compacted.isEmpty, "the task message is never dropped")
                if case .user = compacted[0] {} else {
                    XCTFail("the first message stays the user task")
                }
            }
        }
    }

    /// `contextCharacterBudget` has no floor above `promptBudget` (the old
    /// `max(min(24000, p), min(160000, p))` was a mathematical no-op).
    func testContextCharacterBudgetNeverExceedsPromptBudget() {
        for window in [1, 100, 512, 1_024, 4_096, 32_768, 262_144] {
            let budget = HeadlessAgentLoop.contextCharacterBudget(forContextWindow: window)
            let windowChars = Int(Double(window) * HeadlessAgentLoop.charactersPerToken)
            XCTAssertLessThanOrEqual(budget, windowChars)
            XCTAssertLessThanOrEqual(budget, HeadlessAgentLoop.contextCharacterBudget)
            XCTAssertGreaterThanOrEqual(budget, 0)
        }
    }
}

// MARK: - Low 8 & 9: `/v1/models` slack, refusal remedies, runner classification

final class RefusalAndServerBoundaryRound2Tests: XCTestCase {

    /// `/v1/models` `max_prompt_tokens` subtracts the family's minimum slack so
    /// a client sending exactly `max_prompt_tokens` is NOT refused at the boundary.
    func testAdvertisedMaxPromptTokensSubtractsFamilySlack() {
        // NemoChonk / Inkling / DeepSeek: refuse `prompt >= provisioned` -> max accepted is `provisioned - 1`.
        let nemo = ServerController.advertisedMaxPromptTokens(
            promptCap: 262_144, contextLength: 262_144,
            provisionedContextLength: 32_768, minimumPromptSlack: 1
        )
        XCTAssertEqual(nemo, 32_767)
        // Generic: refuses `headroom < 64` -> max accepted is `provisioned - 64`.
        let generic = ServerController.advertisedMaxPromptTokens(
            promptCap: 262_144, contextLength: 262_144,
            provisionedContextLength: 32_768, minimumPromptSlack: 64
        )
        XCTAssertEqual(generic, 32_704)
        // Disabled server cap still advertises the budget bound:
        XCTAssertEqual(
            ServerController.advertisedMaxPromptTokens(
                promptCap: Int.max, contextLength: 262_144,
                provisionedContextLength: 60_000, minimumPromptSlack: 1
            ),
            59_999
        )
        // Pure slack resolver per family:
        var nemoCfg = ModelConfig()
        nemoCfg.modelType = "mistral_large5"
        XCTAssertEqual(ServerController.minimumPromptSlack(config: nemoCfg), 1)
        var dsCfg = ModelConfig()
        dsCfg.modelType = "deepseek_v41"
        // DeepSeek's runner caps generation at limit - prompt - 1, so its
        // boundary keeps one extra position for a generated token.
        XCTAssertEqual(ServerController.minimumPromptSlack(config: dsCfg), 2)
        var qwenCfg = ModelConfig()
        qwenCfg.modelType = "qwen3"
        XCTAssertEqual(ServerController.minimumPromptSlack(config: qwenCfg), 64)
    }

    /// Runner-side `promptTooLong` errors map to `TurnFailureKind.promptTooLong`,
    /// and `ServerController.wireFailureError` maps that to HTTP 400 with code
    /// `context_length_exceeded` (never 500 / `server_error`), with actionable remedy text.
    func testRunnerPromptTooLongMapsToContextLengthExceededOnTheWire() {
        let dsError = DeepSeekV41TurnError.promptTooLong(promptTokens: 50_000, limit: 32_768)
        let failure = TurnFailure.fromRunnerError(
            dsError, familyLabel: "DeepSeek V4.1",
            fallbackPrefix: "❌ DeepSeek V4.1 turn failed: ", isCancelled: false
        )
        XCTAssertEqual(failure.kind, .promptTooLong)
        XCTAssertFalse(failure.cancelled)
        XCTAssertTrue(failure.message.contains("Shorten the prompt or the attachments"), failure.message)
        XCTAssertTrue(failure.message.contains("max_tokens"), failure.message)

        let apiError = ServerController.wireFailureError(failure)
        XCTAssertEqual(apiError.status, .badRequest)
        XCTAssertEqual(apiError.code, "context_length_exceeded")
        XCTAssertEqual(apiError.wireType, .invalidRequest)
        XCTAssertEqual(apiError.openAIWireType, "invalid_request_error")
        XCTAssertEqual(apiError.openAICode, "context_length_exceeded")
        XCTAssertEqual(apiError.anthropicWireType, "invalid_request_error")

        // NemoChonk and Inkling runner errors classify the same way:
        for err in [
            NemoChonkTurnError.promptTooLong(promptTokens: 40_000, limit: 32_768) as Error,
            Inkling2TurnError.promptTooLong(promptTokens: 40_000, limit: 32_768) as Error,
        ] {
            let f = TurnFailure.fromRunnerError(
                err, familyLabel: "Local", fallbackPrefix: "❌ ", isCancelled: false
            )
            XCTAssertEqual(f.kind, .promptTooLong)
            XCTAssertEqual(ServerController.wireFailureError(f).code, "context_length_exceeded")
        }

        // Ordinary forward failures remain 500 / server_error, cancellations stay cancelled:
        let fwd = TurnFailure(
            kind: .forwardPassFailed, message: "boom", cancelled: false
        )
        XCTAssertEqual(ServerController.wireFailureError(fwd).status, .internalServerError)
        let cancelled = TurnFailure(
            kind: .forwardPassFailed, message: "stopped", cancelled: true
        )
        XCTAssertEqual(ServerController.wireFailureError(cancelled).status, .conflict)
    }

    /// `capacityMessage` names `/compact` when AFM is ready and says it needs
    /// Apple Intelligence when not, always keeping prompt-shortening advice first.
    func testCapacityMessageHonorsAFMAvailabilityInBothBranches() {
        let ready = KVCacheProvisioning.capacityMessage(
            promptTokens: 40_000, provisioned: 32_768, affordableRows: 32_768,
            budgetGB: 4, precision: .fp16, isAgentSession: false,
            sessionFloor: 2_048, modelFootprintGB: 10, physicalGB: 32,
            canCompactWithAppleFoundationModel: true
        )
        XCTAssertTrue(ready.contains("Shorten the prompt or attachments"))
        XCTAssertTrue(ready.contains("/compact folds older history into a summary"), ready)

        let notReady = KVCacheProvisioning.capacityMessage(
            promptTokens: 40_000, provisioned: 32_768, affordableRows: 32_768,
            budgetGB: 4, precision: .fp16, isAgentSession: false,
            sessionFloor: 2_048, modelFootprintGB: 10, physicalGB: 32,
            canCompactWithAppleFoundationModel: false
        )
        XCTAssertTrue(notReady.contains("Shorten the prompt or attachments"))
        XCTAssertFalse(notReady.contains("/compact folds older history"), notReady)
        XCTAssertTrue(notReady.contains("needs Apple Intelligence, which is unavailable"), notReady)
    }

    /// `modelPathsMatch` resolves symlinks and `/var` vs `/private/var` spellings.
    func testModelPathsMatchResolvesSymlinksAndPrivateVar() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("PR155PathMatch-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: tmp) }
        let link = tmp.deletingLastPathComponent()
            .appendingPathComponent("PR155Link-\(UUID().uuidString)")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: tmp)
        addTeardownBlock { try? FileManager.default.removeItem(at: link) }

        XCTAssertTrue(ContentView.modelPathsMatch(tmp.path, tmp.path))
        XCTAssertTrue(ContentView.modelPathsMatch(link.path, tmp.path))
        if tmp.path.hasPrefix("/var/") {
            let privatePath = "/private" + tmp.path
            XCTAssertTrue(ContentView.modelPathsMatch(tmp.path, privatePath))
        }
        XCTAssertFalse(ContentView.modelPathsMatch(tmp.path, "/nonexistent/other"))
        XCTAssertFalse(ContentView.modelPathsMatch(nil, tmp.path))
    }
}
