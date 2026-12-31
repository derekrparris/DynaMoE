//
//  PR155Round5ReviewTests.swift
//  DynaMoE
//
//  Regression tests for the fifth review round on PR #155 (at d814fcd):
//  hard-trim pass 2 preserving a large task, NemoChonk host-cache vs device
//  build provisioning and release, the DeepSeek V4.1 runner's real
//  limit - 2 boundary, /v1/models text-vs-vision bounds and family-aware
//  advertised context, Gemma chained continuation framing, local subagent
//  reply reserve and framing allowance, cloud descriptor window hygiene,
//  and refusal-message punctuation.
//

import XCTest
@testable import DynaMoE

// MARK: - Blocking 1: hard trim pass 2 must not fold the task to 400 chars

final class HeadlessHardTrimRound5Tests: XCTestCase {

    /// A large task that is only slightly over budget keeps everything except
    /// the excess. The old `min(hardTrimTextLimit, task.count - excess)` cut it
    /// to 400 chars, and pass 3 only shrinks so the lost text never returned.
    func testASlightlyOversizedLargeTaskIsTrimmedByTheExcessOnly() {
        let task = String(repeating: "t", count: 39_000)
        let steering = String(repeating: "s", count: 400)
        var messages: [AgentBackendMessage] = [.user(task)]
        for _ in 0..<10 { messages.append(.user(steering)) }
        let window = 16_384
        let reserve = 512
        let budget = HeadlessAgentLoop.contextCharacterBudget(
            forContextWindow: window, reservedReplyTokens: reserve
        )
        let framing = HeadlessAgentLoop.framingAllowance(for: messages)
        let contentBefore = messages.reduce(0) {
            $0 + HeadlessAgentLoop.contextCharacterCount(of: $1)
        }
        XCTAssertGreaterThan(contentBefore + framing, budget, "precondition: over budget")
        let compacted = HeadlessAgentLoop.compactContextIfNeeded(
            messages,
            contextWindow: window,
            reservedReplyTokens: reserve
        )
        guard case .user(let shortenedTask)? = compacted.first else {
            return XCTFail("the task message must stay first")
        }
        let excess = contentBefore + framing - budget
        XCTAssertEqual(
            shortenedTask.count, task.count - excess,
            "only the excess is removed from the task"
        )
        XCTAssertGreaterThan(shortenedTask.count, 30_000)
        XCTAssertEqual(compacted.count, messages.count, "steering notes stay present")
        let historyAfter = compacted.reduce(0) {
            $0 + HeadlessAgentLoop.contextCharacterCount(of: $1)
        }
        XCTAssertLessThanOrEqual(historyAfter, budget - framing)
    }

    /// Chat-template framing is counted against the budget even though it is
    /// not part of any message's own text: a history that fits on content
    /// alone but not once framed must still be compacted.
    func testTemplateFramingIsCountedAgainstTheBudget() {
        let window = 1_024
        let reserve = 512
        let budget = HeadlessAgentLoop.contextCharacterBudget(
            forContextWindow: window, reservedReplyTokens: reserve
        )
        var messages: [AgentBackendMessage] = []
        for _ in 0..<5 {
            messages.append(.user(String(repeating: "x", count: 180)))
        }
        let content = messages.reduce(0) {
            $0 + HeadlessAgentLoop.contextCharacterCount(of: $1)
        }
        let framing = HeadlessAgentLoop.framingAllowance(for: messages)
        XCTAssertLessThanOrEqual(content, budget)
        XCTAssertGreaterThan(content + framing, budget)
        let compacted = HeadlessAgentLoop.compactContextIfNeeded(
            messages,
            contextWindow: window,
            reservedReplyTokens: reserve
        )
        let historyAfter = compacted.reduce(0) {
            $0 + HeadlessAgentLoop.contextCharacterCount(of: $1)
        }
        XCTAssertLessThanOrEqual(historyAfter, budget - framing)
    }
}

// MARK: - Blocking 2: host cache must not size a device build; budget cap

final class NemoChonkHostCacheRound5Tests: XCTestCase {

    /// A device turn must ignore the cached HOST forward's length. The old
    /// capture accepted it, so a 262,144-row host cache made a 10-token prompt
    /// build a 5.37 GB eager device graph.
    func testACachedHostForwardDoesNotSizeADeviceBuild() {
        let inherited = CompletionEngine.nemoChonkCachedContextLength(
            deviceDisabled: false,
            cachedDevicePath: nil,
            cachedDeviceContextLength: nil,
            cachedHostPath: "/snap",
            cachedHostContextLength: 262_144,
            snapshotPath: "/snap",
            affordableContextLength: 262_144
        )
        XCTAssertNil(inherited)
        XCTAssertEqual(
            NemoChonkContextBudget.provisionedRows(
                promptTokens: 10, requestedReplyTokens: 8_192,
                affordable: 262_144, cached: inherited
            ),
            32_768,
            "a short prompt on a device build must still cost the 32,768 floor"
        )
        // Control: passing the host length through is exactly what allocated
        // the whole 262,144-row graph.
        XCTAssertEqual(
            NemoChonkContextBudget.provisionedRows(
                promptTokens: 10, requestedReplyTokens: 8_192,
                affordable: 262_144, cached: 262_144
            ),
            262_144
        )
    }

    /// A device turn may still reuse a usable cached DEVICE graph's length.
    func testACachedDeviceLengthIsUsedForADeviceTurn() {
        XCTAssertEqual(
            CompletionEngine.nemoChonkCachedContextLength(
                deviceDisabled: false,
                cachedDevicePath: "/snap",
                cachedDeviceContextLength: 131_072,
                cachedHostPath: "/snap",
                cachedHostContextLength: 65_536,
                snapshotPath: "/snap",
                affordableContextLength: 262_144
            ),
            131_072
        )
        // An oversized cached device graph is not inherited either.
        XCTAssertNil(
            CompletionEngine.nemoChonkCachedContextLength(
                deviceDisabled: false,
                cachedDevicePath: "/snap",
                cachedDeviceContextLength: 160_000,
                cachedHostPath: nil,
                cachedHostContextLength: nil,
                snapshotPath: "/snap",
                affordableContextLength: 60_000
            )
        )
    }

    /// A host turn (device disabled or unavailable) may inherit the cached
    /// host forward's length, bounded by what this turn's budget affords.
    func testACachedHostLengthIsUsedOnlyWhenTheHostIsTheExecutorAndItFits() {
        XCTAssertEqual(
            CompletionEngine.nemoChonkCachedContextLength(
                deviceDisabled: true,
                cachedDevicePath: nil,
                cachedDeviceContextLength: nil,
                cachedHostPath: "/snap",
                cachedHostContextLength: 65_536,
                snapshotPath: "/snap",
                affordableContextLength: 262_144
            ),
            65_536
        )
        XCTAssertNil(
            CompletionEngine.nemoChonkCachedContextLength(
                deviceDisabled: true,
                cachedDevicePath: nil,
                cachedDeviceContextLength: nil,
                cachedHostPath: "/snap",
                cachedHostContextLength: 262_144,
                snapshotPath: "/snap",
                affordableContextLength: 60_000
            ),
            "a host cache above this turn's affordable window is not carried forward"
        )
        XCTAssertNil(
            CompletionEngine.nemoChonkCachedContextLength(
                deviceDisabled: true,
                cachedDevicePath: nil,
                cachedDeviceContextLength: nil,
                cachedHostPath: "/other",
                cachedHostContextLength: 65_536,
                snapshotPath: "/snap",
                affordableContextLength: 262_144
            )
        )
    }
}

// MARK: - Blocking 3: DeepSeek V4.1 runner boundary

private final class LimitForward: DeepSeekV41PositionForward, @unchecked Sendable {
    let positionLimit: Int
    private(set) var storedPositions: Int = 0

    init(positionLimit: Int) { self.positionLimit = positionLimit }

    func reusablePrefix(proposedPrefix: Int, promptTokenIds: [Int]) -> Int { 0 }
    func reset() { storedPositions = 0 }
    func resume(prefixTokenIds: [Int]) throws { storedPositions = prefixTokenIds.count }

    func forwardToken(_ token: Int, position: Int) throws -> [Float] {
        storedPositions = max(storedPositions, position + 1)
        return [0, 1, 2, 3]
    }

    func prefillChunk(_ tokens: [Int]) throws -> DeepSeekV41ChunkLogits {
        storedPositions = tokens.count
        return DeepSeekV41ChunkLogits(last: [0, 1, 2, 3])
    }
}

final class DeepSeekLimitBoundaryRound5Tests: XCTestCase {

    private func settings() -> DeepSeekV41TurnRunner.Settings {
        DeepSeekV41TurnRunner.Settings(
            temperature: 0, topP: 1, minP: 0, topK: 1, repetitionPenalty: 1,
            maxTokens: 8, eosTokenIds: [2], stopSequences: []
        )
    }

    private func prompt(_ count: Int) -> [UInt32] {
        [UInt32](repeating: 5, count: count)
    }

    /// `limit - 2` leaves one position for the sampled token and must run.
    func testAPromptAtLimitMinusTwoGeneratesOneToken() throws {
        let output = try DeepSeekV41TurnRunner.run(
            forward: LimitForward(positionLimit: 8),
            promptTokenIds: prompt(6),
            settings: settings(),
            sample: { _, _ in 7 },
            decode: { $0.map(String.init).joined(separator: " ") }
        )
        XCTAssertEqual(output.generatedTokenIds, [7])
        XCTAssertEqual(output.tokensGenerated, 1)
        XCTAssertEqual(output.finishReason, .lengthCapped)
    }

    /// `limit - 1` and `limit` used to be ACCEPTED and finish with zero tokens
    /// and `.lengthCapped` -- a successful turn with no answer. They must be
    /// refused by the runner itself, not only by the pre-flight.
    func testPromptsAtLimitMinusOneAndAtLimitAreRefused() {
        for count in [7, 8] {
            XCTAssertThrowsError(try DeepSeekV41TurnRunner.run(
                forward: LimitForward(positionLimit: 8),
                promptTokenIds: prompt(count),
                settings: settings(),
                sample: { _, _ in 7 },
                decode: { _ in "x" }
            )) { error in
                guard case .promptTooLong(let promptTokens, let limit)? =
                    error as? DeepSeekV41TurnError else {
                    return XCTFail("expected promptTooLong, got \(error)")
                }
                XCTAssertEqual(promptTokens, count)
                XCTAssertEqual(limit, 8)
            }
        }
    }
}

// MARK: - Blocking 4 + medium: advertised model context and prompt bounds

final class AdvertisedModelContextRound5Tests: XCTestCase {

    private func writeFile(_ json: String, name: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("PR155Round5-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        try Data(json.utf8).write(to: dir.appendingPathComponent(name))
        return dir
    }

    private func deepSeekJSON(_ extraField: String) -> String {
        """
        {"model_type": "deepseek_v41", "architectures": ["DeepseekV41ForCausalLM"],
         "text_config": {"num_hidden_layers": 2, "hidden_size": 512,
           "num_attention_heads": 2, "head_dim": 512, "qk_rope_head_dim": 64,
           "vocab_size": 1000, \(extraField)
           "n_routed_experts": 2, "n_activated_experts": 1}}
        """
    }

    private func nemoParams(maxPositionEmbeddings: Int) -> String {
        """
        {
          "dim": 64, "n_layers": 2, "head_dim": 16, "hidden_dim": 128,
          "n_heads": 2, "n_kv_heads": 1, "vocab_size": 128,
          "max_position_embeddings": \(maxPositionEmbeddings),
          "rope_theta": 10000.0, "norm_eps": 1e-5,
          "nope": "nope", "ffn_type": "squared_relu",
          "hybrid_layer_pattern": "M*",
          "dsa": {"topk": 4, "n_heads": 2, "head_dim": 8},
          "moe": {"num_experts": 4, "num_experts_per_tok": 2,
                  "num_shared_experts": 1,
                  "expert_hidden_dim": 32, "expert_latent_dim": 32},
          "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 8,
                  "v_head_dim": 4, "conv_kernel_size": 4, "num_householder": 2},
          "residual": {"wide_residual": {"num_residuals": 3}},
          "quantization": {}
        }
        """
    }

    /// DeepSeek's window accepts either `max_position_embeddings` or
    /// `context_length` and defaults to 1,048,576; `/v1/models` must read the
    /// same decoder `launchTurn` uses rather than ModelConfig's fallback.
    func testDeepSeekAdvertisedContextReadsItsOwnConfigIncludingContextLengthSpelling() throws {
        var config = ModelConfig()
        config.modelType = "deepseek_v41"
        config.architectures = ["DeepseekV41ForCausalLM"]
        let contextLengthDir = try writeFile(
            deepSeekJSON("\"context_length\": 131072,"), name: "config.json"
        )
        XCTAssertEqual(
            CompletionEngine.advertisedModelContextLength(
                config: config, modelPath: contextLengthDir.path
            ),
            131_072
        )
        let maxPosDir = try writeFile(
            deepSeekJSON("\"max_position_embeddings\": 200000,"), name: "config.json"
        )
        XCTAssertEqual(
            CompletionEngine.advertisedModelContextLength(
                config: config, modelPath: maxPosDir.path
            ),
            200_000
        )
        let defaultDir = try writeFile(deepSeekJSON(""), name: "config.json")
        XCTAssertEqual(
            CompletionEngine.advertisedModelContextLength(
                config: config, modelPath: defaultDir.path
            ),
            1_048_576
        )
    }

    /// NemoChonk's advertised window is `min(policyCeiling, params.json)` --
    /// the same pair the launch plan caps at -- so a params.json declaring
    /// below the 32,768 bridge floor is not advertised as 32,768 and a 1M
    /// declaration is advertised through the 262,144 policy maximum.
    func testNemoChonkAdvertisedContextHonorsParamsBelowTheFloorAndThePolicyCeiling() throws {
        let smallDir = try writeFile(nemoParams(maxPositionEmbeddings: 16_384), name: "params.json")
        let smallConfig = try XCTUnwrap(ModelConfig.nemoChonkBridge(smallDir))
        XCTAssertEqual(smallConfig.maxPositionEmbeddings, 32_768)
        XCTAssertEqual(
            CompletionEngine.advertisedModelContextLength(
                config: smallConfig, modelPath: smallDir.path
            ),
            16_384
        )
        let bigDir = try writeFile(nemoParams(maxPositionEmbeddings: 1_048_576), name: "params.json")
        let bigConfig = try XCTUnwrap(ModelConfig.nemoChonkBridge(bigDir))
        XCTAssertEqual(
            CompletionEngine.advertisedModelContextLength(
                config: bigConfig, modelPath: bigDir.path
            ),
            262_144
        )
    }

    /// `max_prompt_tokens` is the TEXT-only bound; the image-bearing bound is
    /// a separate capability so pricing a vision tower never zeroes or shrinks
    /// what a text request is allowed to send.
    func testTextAndVisionPromptBoundsAreAdvertisedSeparately() {
        let limits = ServerController.advertisedModelLimits(
            promptCap: 262_144,
            contextLength: 262_144,
            provisionedContextLength: 200_000,
            visionProvisionedContextLength: 60_000,
            supportsVision: true,
            minimumPromptSlack: 1
        )
        XCTAssertEqual(limits.maxPromptTokens, 199_999)
        XCTAssertEqual(limits.visionMaxPromptTokens, 59_999)
        let noTower = ServerController.advertisedModelLimits(
            promptCap: 262_144,
            contextLength: 262_144,
            provisionedContextLength: 200_000,
            visionProvisionedContextLength: 60_000,
            supportsVision: false,
            minimumPromptSlack: 1
        )
        XCTAssertEqual(noTower.maxPromptTokens, 199_999)
        XCTAssertNil(noTower.visionMaxPromptTokens)
        let unknownVision = ServerController.advertisedModelLimits(
            promptCap: 262_144,
            contextLength: 262_144,
            provisionedContextLength: 200_000,
            visionProvisionedContextLength: nil,
            supportsVision: true,
            minimumPromptSlack: 1
        )
        XCTAssertEqual(unknownVision.maxPromptTokens, 199_999)
        XCTAssertNil(unknownVision.visionMaxPromptTokens, "unknown vision bound is omitted, not guessed")
    }
}

// MARK: - Medium: NemoChonk pre-flight validation + text-only marker

final class NemoChonkPreflightPricingRound5Tests: XCTestCase {

    private func writeParams(_ json: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("PR155Nemo5-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        try Data(json.utf8).write(to: dir.appendingPathComponent("params.json"))
        return dir
    }

    private func config() -> ModelConfig {
        var config = ModelConfig()
        config.modelType = "mistral_large5"
        config.architectures = ["MistralLarge5ForConditionalGeneration"]
        return config
    }

    private func image() -> TurnImage {
        TurnImage(
            rgb: [UInt8](repeating: 128, count: 28 * 28 * 3),
            width: 28,
            height: 28,
            sha256: "nemo-test"
        )
    }

    private func paramsWithVision() -> String {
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

    /// The chat pre-flight now hands the Nemo marker to the shared pricer, so
    /// a stray `[IMG]` in a zero-image prompt is refused there too -- before
    /// this fix `nemoImageTokenID` was nil for text-only checkpoints and the
    /// guard never ran.
    func testZeroImageStrayPlaceholderIsRefusedWhenTheMarkerIsProvided() throws {
        let config = config()
        XCTAssertThrowsError(try LocalPromptImagePricing.pricedPromptTokens(
            modelConfig: config, modelPath: nil,
            promptTokenIds: [1, 10, 2], images: [], carriedImageSpans: [],
            nemoImageTokenID: 10
        )) { error in
            XCTAssertTrue("\(error)".contains("no image was attached"), "\(error)")
        }
        // Control: without the marker the same prompt is priced as text -- the
        // behavior the chat call site used to get.
        XCTAssertEqual(try LocalPromptImagePricing.pricedPromptTokens(
            modelConfig: config, modelPath: nil,
            promptTokenIds: [1, 10, 2], images: [], carriedImageSpans: [],
            nemoImageTokenID: nil
        ), 3)
    }

    /// `.carriedOnly` used to check only the grid, never the span's marker
    /// tokens or stray markers outside spans; launch's `place` checks both.
    func testCarriedOnlySpansAreValidatedLikeLaunch() throws {
        let dir = try writeParams(paramsWithVision())
        let config = config()
        let span = TurnImageSpan(sha256: "x", width: 28, height: 28, range: 1..<3)
        XCTAssertEqual(try LocalPromptImagePricing.pricedPromptTokens(
            modelConfig: config, modelPath: dir.path,
            promptTokenIds: [1, 10, 13, 2], images: [], carriedImageSpans: [span],
            nemoImageTokenID: 10
        ), 4)
        // Wrong marker inside the span (second image instead of end marker).
        XCTAssertThrowsError(try LocalPromptImagePricing.pricedPromptTokens(
            modelConfig: config, modelPath: dir.path,
            promptTokenIds: [1, 10, 10, 2], images: [], carriedImageSpans: [span],
            nemoImageTokenID: 10
        ))
        // An extra marker outside every span.
        XCTAssertThrowsError(try LocalPromptImagePricing.pricedPromptTokens(
            modelConfig: config, modelPath: dir.path,
            promptTokenIds: [1, 10, 13, 10, 2], images: [], carriedImageSpans: [span],
            nemoImageTokenID: 10
        ))
    }

    /// `.mixed` applies the same marker validation to carried spans and
    /// expands new placeholders after them.
    func testMixedSpansValidateCarriedMarkersBeforeExpandingNewPlaceholders() throws {
        let dir = try writeParams(paramsWithVision())
        let config = config()
        let span = TurnImageSpan(sha256: "x", width: 28, height: 28, range: 1..<3)
        let images = [image(), image()]
        XCTAssertEqual(try LocalPromptImagePricing.pricedPromptTokens(
            modelConfig: config, modelPath: dir.path,
            promptTokenIds: [1, 10, 13, 2, 3, 10, 4], images: images,
            carriedImageSpans: [span], nemoImageTokenID: 10
        ), 8)
        XCTAssertThrowsError(try LocalPromptImagePricing.pricedPromptTokens(
            modelConfig: config, modelPath: dir.path,
            promptTokenIds: [1, 11, 13, 2, 3, 10, 4], images: images,
            carriedImageSpans: [span], nemoImageTokenID: 10
        ))
    }
}

// MARK: - Medium: Gemma chained continuation framing

final class PromptContinuationChainingRound5Tests: XCTestCase {

    private let dialect = DeepSeekV41PromptDialect()

    private func config(_ type: String, _ arch: String) -> ModelConfig {
        var config = ModelConfig()
        config.modelType = type
        config.architectures = [arch]
        return config
    }

    private var families: [(name: String, config: ModelConfig)] {
        [
            ("ChatML", config("qwen3", "Qwen3ForCausalLM")),
            ("DeepSeek", config("deepseek_v41", "DeepseekV41ForCausalLM")),
            ("Spark", config("spark2_5", "Spark2ForCausalLM")),
            ("Ling", config("bailing_moe", "BailingMoeForCausalLM")),
            ("Gemma", config("gemma4", "Gemma4ForConditionalGeneration")),
            ("NemoChonk", config("mistral_large5", "MistralLarge5ForConditionalGeneration")),
            ("Inkling2", config("inkling2_loop", "Inkling2LoopForConditionalGeneration")),
        ]
    }

    private func basePrompt(for config: ModelConfig) -> String {
        let livePrefix = LocalPromptContinuation.assistantGenerationPrefix(
            modelConfig: config,
            modelSupportsThinking: true,
            thinkingEnabled: true,
            promptDialect: dialect
        )
        if config.isNemoChonkModel {
            return "[INST]hi[/INST]answer</s>" + livePrefix
        }
        if config.isInkling2Model {
            return "<|message_user|><|content_text|>hi<|end_message|>"
                + "<|message_model|><|content_text|>answer<|end_message|>"
                + "<|content_model_end_sampling|>" + livePrefix
        }
        if config.isGemma4Model {
            return "<bos><|turn>user\nhi<turn|>\n"
                + "<|turn>model\n<|channel>thought\n<channel|>answer<turn|>\n" + livePrefix
        }
        if config.isLingModel {
            return "<role>HUMAN</role>hi<|role_end|><role>ASSISTANT</role>\n<think></think>answer<|role_end|>"
                + livePrefix
        }
        if config.isSparkModel {
            return ChatPromptFormatter.sparkStartOfSentence + ChatPromptFormatter.sparkUserMarker
                + "hi" + ChatPromptFormatter.sparkEndOfSentence
                + ChatPromptFormatter.sparkBotMarker + "</think>answer"
                + ChatPromptFormatter.sparkEndOfSentence + livePrefix
        }
        if config.isDeepSeekV41Model {
            return dialect.markers.beginOfSentence + dialect.markers.user + "hi"
                + dialect.markers.endOfSentence + dialect.markers.assistant
                + "</think>answer" + dialect.markers.endOfSentence + livePrefix
        }
        return "<|im_start|>user\nhi<|im_end|>\n"
            + "<|im_start|>assistant\n<think>\n\n</think>\n\nanswer<|im_end|>\n" + livePrefix
    }

    /// The pre-flight rebuild composes earlier relay reports and the step's own
    /// continuation suffix. Every family must keep the report, then the suffix,
    /// in its own turn frame -- never a ChatML `<system>` block for Gemma.
    func testEarlierReportsAndContinuationSuffixComposeInOneFamilyFramedPrompt() {
        let reportId = UUID()
        let report = "[SUBAGENT_RESULT] id=\(reportId.uuidString) status=completed role=researcher\nEarlier report"
        let continuation = LocalContinuationSuffix(
            text: "CURRENT_STEP_SUFFIX",
            kind: .directive(opensAssistantTurn: false)
        )
        for family in families {
            let rebuilt = LocalPromptContinuation.appendingContinuation(
                to: basePrompt(for: family.config),
                earlierReports: [report],
                continuationSuffix: continuation,
                modelConfig: family.config,
                modelSupportsThinking: true,
                thinkingEnabled: true,
                promptDialect: dialect
            )
            XCTAssertTrue(
                LocalPromptContinuation.promptDeliversReports(rebuilt, reports: [report]),
                "\(family.name): earlier report was dropped"
            )
            XCTAssertTrue(
                rebuilt.hasSuffix("CURRENT_STEP_SUFFIX"),
                "\(family.name): continuation suffix was dropped"
            )
            guard let reportRange = rebuilt.range(of: report),
                  let suffixRange = rebuilt.range(of: "CURRENT_STEP_SUFFIX") else {
                XCTFail("\(family.name): missing report or suffix")
                continue
            }
            XCTAssertLessThan(reportRange.lowerBound, suffixRange.lowerBound, family.name)
            if family.config.isGemma4Model {
                XCTAssertFalse(
                    rebuilt.contains("\n\n<system>\n"),
                    "\(family.name): Gemma must not get a ChatML system frame: \(rebuilt)"
                )
                XCTAssertTrue(
                    rebuilt.contains("Earlier report<turn|>\n"),
                    "\(family.name): the report must sit in a sealed Gemma system turn: \(rebuilt)"
                )
            } else if family.config.isInkling2Model {
                XCTAssertTrue(
                    rebuilt.contains(Inkling2PromptMarkers.familyDefault.system),
                    family.name
                )
            } else if family.config.isNemoChonkModel {
                XCTAssertTrue(rebuilt.contains("[INST]"), family.name)
            } else {
                XCTAssertTrue(rebuilt.contains("\n\n<system>\n"), family.name)
            }
        }
    }

    /// The chained case the round-3 test missed: earlier reports first, then a
    /// Gemma `.toolResponse` suffix. The earlier reports must be a proper
    /// sealed `<|turn>system ...<turn|>` turn and the tool response must start
    /// after a reopened `<|turn>model`, with no raw `<system>` anywhere.
    func testGemmaEarlierReportsAndToolResponseSuffixKeepValidGemmaTurnFrames() {
        let gemma = config("gemma4", "Gemma4ForConditionalGeneration")
        let earlierId = UUID()
        let earlier = "[SUBAGENT_RESULT] id=\(earlierId.uuidString) status=completed role=researcher\nEarlier"
        let currentId = UUID()
        let current = "[SUBAGENT_RESULT] id=\(currentId.uuidString) status=completed role=researcher\nCurrent"
        let toolTurn = AgentHarness.shared.formatGemmaToolResponseTurn(
            responses: [current], toolNames: ["subagent"], thinkingEnabled: true
        )
        let rebuilt = LocalPromptContinuation.appendingContinuation(
            to: basePrompt(for: gemma),
            earlierReports: [earlier],
            continuationSuffix: LocalContinuationSuffix(text: toolTurn, kind: .toolResponse),
            modelConfig: gemma,
            modelSupportsThinking: true,
            thinkingEnabled: true,
            promptDialect: dialect
        )
        XCTAssertFalse(rebuilt.contains("<system>"), rebuilt)
        XCTAssertTrue(rebuilt.contains("<|turn>system\n"), rebuilt)
        XCTAssertTrue(
            LocalPromptContinuation.promptDeliversReports(rebuilt, reports: [earlier, current]),
            rebuilt
        )
        XCTAssertTrue(rebuilt.contains("Earlier<turn|>\n<|turn>model\n"), rebuilt)
        guard let modelRange = rebuilt.range(of: "<|turn>model\n", options: .backwards),
              let toolRange = rebuilt.range(of: "<|tool_response>") else {
            return XCTFail("missing the reopened model turn or the tool response")
        }
        XCTAssertLessThanOrEqual(modelRange.upperBound, toolRange.lowerBound, rebuilt)
        let between = String(rebuilt[modelRange.upperBound..<toolRange.lowerBound])
        XCTAssertFalse(between.contains("<turn|>"), between)
        XCTAssertFalse(between.contains("<|turn>system"), between)
    }
}

// MARK: - Medium: cloud descriptor window hygiene

final class SubagentCloudDescriptorRound5Tests: XCTestCase {

    private func makeDefaults() -> UserDefaults {
        let suite = "PR155CloudDesc-\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defaults.removePersistentDomain(forName: suite)
        addTeardownBlock { defaults.removePersistentDomain(forName: suite) }
        return defaults
    }

    /// An unknown descriptor must NOT fall back to the single global window.
    func testAnUnknownDescriptorDoesNotInheritTheGlobalWindow() {
        let defaults = makeDefaults()
        defaults.set(64_000, forKey: CloudContextPolicy.globalWindowKey)
        let unknown = AgentBackendDescriptor(
            kind: .cloud, providerId: nil, modelId: nil, displayName: "Cloud"
        )
        XCTAssertNil(unknown.cloudContextWindow(defaults: defaults))
        XCTAssertNil(unknown.cloudObservedOutputLimit(defaults: defaults))
        let partial = AgentBackendDescriptor(
            kind: .cloud, providerId: "p", modelId: nil, displayName: "Cloud"
        )
        XCTAssertNil(partial.cloudContextWindow(defaults: defaults))
    }

    /// A known descriptor resolves its own window and observed output limit,
    /// and the fallback reply-budget path honors that output limit.
    func testAKnownDescriptorResolvesItsWindowAndObservedOutputLimit() {
        let defaults = makeDefaults()
        defaults.set(64_000, forKey: CloudContextPolicy.globalWindowKey)
        CloudContextPolicy.setOverrides(["m": 200_000], for: "p", defaults: defaults)
        CloudContextPolicy.setObservedLimits(
            ["m": CloudContextPolicy.ModelLimits(contextWindow: 190_000, maxOutput: 2_048)],
            forProviderId: "p", defaults: defaults
        )
        let descriptor = AgentBackendDescriptor(
            kind: .cloud, providerId: "p", modelId: "m", displayName: "Cloud"
        )
        XCTAssertEqual(descriptor.cloudContextWindow(defaults: defaults), 200_000)
        XCTAssertEqual(descriptor.cloudObservedOutputLimit(defaults: defaults), 2_048)
        let resolution = CloudContextPolicy.replyBudgetResolution(
            requested: 32_768,
            window: descriptor.cloudContextWindow(defaults: defaults),
            outputLimit: descriptor.cloudObservedOutputLimit(defaults: defaults)
        )
        XCTAssertEqual(resolution.effective, 2_048)
        XCTAssertEqual(resolution.binding, .outputLimit)
    }
}

// MARK: - Medium: local subagent reserve + refusal punctuation

final class LocalSubagentReserveRound5Tests: XCTestCase {

    func testLocalSubagentReplyReserveIsAUsableShare() {
        XCTAssertEqual(
            LocalContextPolicy.subagentReplyReserve(requestedReplyTokens: 32_768, window: 32_768),
            4_096
        )
        XCTAssertEqual(
            LocalContextPolicy.subagentReplyReserve(requestedReplyTokens: 32_768, window: 1_024),
            512
        )
        XCTAssertEqual(
            LocalContextPolicy.subagentReplyReserve(requestedReplyTokens: 1_000, window: 262_144),
            1_000
        )
        // The reserve is a usable reply, not the old 64-token floor.
        XCTAssertGreaterThanOrEqual(
            LocalContextPolicy.subagentReplyReserve(requestedReplyTokens: 32_768, window: 32_768),
            LocalContextPolicy.minimumSubagentReplyReserve
        )
    }

    func testCapacityMessageDoesNotDoubleItsRecommendationPeriod() {
        for isAgent in [true, false] {
            for canCompact in [true, false] {
                let message = KVCacheProvisioning.capacityMessage(
                    promptTokens: 40_000, provisioned: 32_768, affordableRows: 32_768,
                    budgetGB: 4, precision: .fp16, isAgentSession: isAgent,
                    sessionFloor: 2_048, modelFootprintGB: 10, physicalGB: 32,
                    canCompactWithAppleFoundationModel: canCompact
                )
                XCTAssertFalse(message.contains(".."), message)
                XCTAssertTrue(message.contains("Shorten the prompt or attachments"), message)
                XCTAssertTrue(message.contains("In the DynaMoE app"), message)
            }
        }
    }
}
