//
//  NemoChonkToolTurnTests.swift
//  DynaMoE
//
//  Phase 4 exit gates on the published checkpoint: a tool call freezes the
//  turn at its own block through `CompletionEngine.launchTurn`'s own path, the
//  continuation after a tool result answers, and both API protocols answer a
//  tool request with correct follow-up history.
//
//  The real-checkpoint gates are OPT-IN on /tmp/dynamoe_nemochonk_tool_turn.
//  They run through the device graph when it is available (the host graph is
//  the fallback); the prompt-size case runs without the marker.
//
//  The SHORT prompt is the one the gates run: the v15 template's own
//  `[AVAILABLE_TOOLS]` block plus the user's ask, 96 tokens. The full
//  app-order prompt (the harness system prompt plus the same block) is 3,215
//  tokens -- ~85 minutes of host prefill -- and its shape is pinned by the
//  pure-logic cases in `NemoChonkToolDialectTests` instead.
//

import XCTest
import Metal
@testable import DynaMoE

final class NemoChonkToolTurnTests: XCTestCase {

    // MARK: - Fixtures

    private func snapshot() throws -> URL {
        let hub = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(
                ".cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots"
            )
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: hub, includingPropertiesForKeys: nil
        ) else {
            throw XCTSkip("the NemoChonk hub directory is missing")
        }
        guard let snapshot = entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
            .first(where: {
                nemoChonkSnapshotIsComplete($0)
            }) else {
            throw XCTSkip("the NemoChonk snapshot is not downloaded")
        }
        return snapshot
    }

    private func bridgedConfig() throws -> ModelConfig {
        let json = "{\"model_type\":\"mistral_large5\",\"architectures\":[\"MistralLarge5ForConditionalGeneration\"]}"
        return try JSONDecoder().decode(ModelConfig.self, from: Data(json.utf8))
    }

    private func tokenizer(_ snapshot: URL) throws -> DynaMoeTokenizer {
        try DynaMoeTokenizer.newTekken(
            tekkenPath: snapshot.appendingPathComponent("tekken.json").path
        )
    }

    /// The tool declaration the gates ask the model to call.
    private var readFileTool: NemoChonkToolDeclaration {
        NemoChonkToolDeclaration(
            name: "read_file",
            description: "Read a file from disk and return its contents.",
            parametersJSON: "{\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\"}}, \"required\": [\"path\"]}"
        )
    }

    private let ask = "Call read_file now with path /tmp/notes.txt, then tell me what it says."

    /// The SHORT tool prompt: the template's own `[AVAILABLE_TOOLS]` block and
    /// the user's ask, with no harness system prompt.
    private func shortToolPrompt(effort: NemoChonkEffort = .low) throws -> (text: String, ids: [UInt32]) {
        let snapshot = try snapshot()
        let text = try NemoChonkPrompt().render(
            turns: [.user(ask)],
            effort: effort,
            tools: [readFileTool]
        )
        return (text, try tokenizer(snapshot).encode(text: text))
    }

    /// The app-order prompt: the harness system prompt that teaches the v15
    /// call shape, plus the same declaration block.
    private func toolPrompt() throws -> (text: String, ids: [UInt32]) {
        let snapshot = try snapshot()
        let system = AgentHarness.shared.buildSystemPrompt(
            baseSystem: "You are a helpful assistant.",
            isNemoChonkModel: true
        )
        let text = try NemoChonkPrompt().render(
            turns: [.system(system), .user(ask)],
            effort: .high,
            tools: [readFileTool]
        )
        return (text, try tokenizer(snapshot).encode(text: text))
    }

    /// Configures the shared engine the way the app does, and returns the
    /// engine that owns the shard mappings (the buffers point into them).
    private func configureEngine(_ snapshot: URL) throws -> DynaMoeEngine {
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let indexed = try engine.getSummary()
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let segmented = try InferenceEngine.segmentShardsForMetal(
            indexed, maxBufferLength: UInt64(device.maxBufferLength)
        )
        var buffers: [UInt32: MTLBuffer] = [:]
        for shard in segmented.shards {
            let length = Int(shard.length)
            guard length > 0, length <= Int(device.maxBufferLength),
                  let pointer = UnsafeMutableRawPointer(bitPattern: UInt(shard.baseAddress)),
                  let buffer = device.makeBuffer(
                      bytesNoCopy: pointer, length: length, options: .storageModeShared,
                      deallocator: nil
                  ) else { continue }
            buffers[shard.index] = buffer
        }
        savedEngineConfiguration = CompletionEngine.shared.configurationSnapshot()
        savedOperatorDefaults = NemoChonkOperatorDefaults.neutralize()
        CompletionEngine.shared.configure(
            summary: segmented, modelConfig: try bridgedConfig(),
            tokenizer: try tokenizer(snapshot), shardBuffers: buffers,
            activeLoadedModelPath: snapshot.path
        )
        return engine
    }

    private var savedEngineConfiguration: CompletionEngine.ConfigurationSnapshot?
    private var savedOperatorDefaults: (() -> Void)?

    private func unconfigure() {
        savedOperatorDefaults?()
        savedOperatorDefaults = nil
        if let savedEngineConfiguration {
            CompletionEngine.shared.restoreConfiguration(savedEngineConfiguration)
            self.savedEngineConfiguration = nil
        } else {
            CompletionEngine.shared.configure(
                summary: nil, modelConfig: nil, tokenizer: nil,
                shardBuffers: [:], activeLoadedModelPath: nil
            )
        }
    }

    private func request(
        promptIds: [UInt32], prompt: String, maxTokens: Int, agentTools: Bool
    ) -> CompletionTurnRequest {
        CompletionTurnRequest(
            promptTokenIds: promptIds,
            formattedPrompt: prompt,
            sessionId: nil,
            sampling: TurnSampling(
                temperature: 0, topP: 1, minP: 0, topK: 1,
                repetitionPenalty: 1, maxTokens: maxTokens
            ),
            memory: TurnMemorySettings(
                executionMode: .residentRAM, budgetMode: .unrestricted, kvPrecision: .fp32
            ),
            agentToolsEnabled: agentTools,
            thinkingEnabled: true
        )
    }

    private func runTurn(_ request: CompletionTurnRequest) async throws -> TurnResult {
        var finished: TurnResult?
        for await event in try CompletionEngine.shared.launchTurn(request).stream {
            switch event {
            case .finished(let result): finished = result
            case .failedTurn(let failure): XCTFail("the turn failed: \(failure.message)")
            default: break
            }
        }
        return try XCTUnwrap(finished, "the turn produced no result")
    }

    // MARK: - Sizes

    /// Prints the prompt sizes. Not a gate: it is what tells a developer
    /// whether the real gates below are minutes or an hour.
    func testTheToolPromptSizes() throws {
        let (shortText, shortIds) = try shortToolPrompt()
        let (fullText, fullIds) = try toolPrompt()
        print("🔎 [nemochonk tool] short prompt \(shortIds.count) token(s), \(shortText.count) chars")
        print("🔎 [nemochonk tool] app-order prompt \(fullIds.count) token(s), \(fullText.count) chars")
        XCTAssertGreaterThan(shortIds.count, 0)
        XCTAssertGreaterThan(fullIds.count, shortIds.count)
    }

    // MARK: - The freeze gate

    /// A tool call freezes the turn at its own block through
    /// `CompletionEngine.launchTurn`'s own path: agent tools enabled, the
    /// checkpoint loaded the way the app loads it, and the `TurnResult` the
    /// harness reads carrying one actionable call.
    ///
    /// OPT-IN: ~2.5 minutes of host prefill for the 96-token prompt plus the
    /// 34-token call.
    @MainActor
    func testAnAgentTurnFreezesACompleteCallThroughTheEngine() async throws {
        guard FileManager.default.fileExists(atPath: "/tmp/dynamoe_nemochonk_tool_turn") else {
            throw XCTSkip("opt-in: touch /tmp/dynamoe_nemochonk_tool_turn")
        }
        let snapshot = try snapshot()
        let engine = try configureEngine(snapshot)
        defer {
            unconfigure()
            _ = engine
        }
        let (prompt, ids) = try shortToolPrompt()
        let started = CFAbsoluteTimeGetCurrent()
        let turn = try await runTurn(request(
            promptIds: ids, prompt: prompt, maxTokens: 96, agentTools: true
        ))
        let seconds = CFAbsoluteTimeGetCurrent() - started
        print("🔎 [nemochonk tool] freeze: \(seconds)s, \(turn.tokensGenerated) token(s), "
            + "finish=\(turn.finishReason.rawValue), calls=\(turn.parsedToolCalls.count)")
        print("🔎 [nemochonk tool] raw: \(turn.rawDecodedText.debugDescription)")
        print("🔎 [nemochonk tool] call: "
            + "\(turn.parsedToolCalls.first.map { "\($0.name) \($0.rawArguments)" } ?? "none")")

        // The gate: a complete call on the published checkpoint, frozen at its
        // own block, whose arguments are the ones the question named.
        XCTAssertEqual(turn.finishReason, .toolFreeze, "the call turn must freeze on its complete block")
        XCTAssertEqual(turn.parsedToolCalls.count, 1, "one call, not a fragment")
        let call = try XCTUnwrap(turn.parsedToolCalls.first)
        XCTAssertEqual(call.name, "read_file")
        XCTAssertEqual(call.arguments["path"] as? String, "/tmp/notes.txt")
        XCTAssertEqual(turn.actionableCallIndices, [0], "the call must be actionable")
        XCTAssertTrue(turn.brokenFragments.isEmpty, "no fragment: \(turn.brokenFragments)")
        // The reasoning block is the family's own and the visible answer is the
        // canonical call block, not the raw `[TOOL_CALLS]` text.
        XCTAssertTrue(turn.thinkingText.contains("read_file"), turn.thinkingText)
        XCTAssertTrue(turn.responseText.contains("<tool_call>"), turn.responseText)
        XCTAssertFalse(turn.responseText.contains("[TOOL_CALLS]"), "the v15 marker must be canonicalized")
        // A text turn has no image span, so its expanded prompt IS the caller's.
        // An image turn reports the expanded ids (see the vision gates); this
        // pins the no-image case.
        XCTAssertEqual(turn.promptTokenIds, ids, "a text turn's prompt ids are the caller's")
    }

    // MARK: - The continuation gate

    /// The continuation after a tool result answers: the prompt the pin
    /// recorded, the model's own call, the closer, then the result block, and
    /// the model reads the result and says what it found.
    ///
    /// OPT-IN: ~4 minutes (the continuation prompt is the 96-token prompt plus
    /// the call and the result block).
    @MainActor
    func testTheContinuationAfterAToolResultAnswers() async throws {
        guard FileManager.default.fileExists(atPath: "/tmp/dynamoe_nemochonk_tool_turn") else {
            throw XCTSkip("opt-in: touch /tmp/dynamoe_nemochonk_tool_turn")
        }
        let snapshot = try snapshot()
        let engine = try configureEngine(snapshot)
        defer {
            unconfigure()
            _ = engine
        }
        let (prompt, ids) = try shortToolPrompt()
        let call = try await runTurn(request(
            promptIds: ids, prompt: prompt, maxTokens: 96, agentTools: true
        ))
        XCTAssertEqual(call.finishReason, .toolFreeze, "precondition: the call turn froze")
        let parsed = try XCTUnwrap(call.parsedToolCalls.first)

        // The result the loop would hand back, rendered the way the harness
        // does: the tool's OWN envelope, not a hand-typed copy of it.
        let responseJSON = AgentHarness.toolSuccessJSON(
            tool: "read_file",
            data: ["path": "/tmp/notes.txt", "content": "the answer is 42"]
        )
        let payload = AgentHarness.renderToolResultForModel(responseJSON)
        let resultTurn = NemoChonkToolDialect.resultTurn(payload: payload)
        XCTAssertTrue(resultTurn.hasPrefix("[TOOL_RESULTS]"), resultTurn)
        XCTAssertTrue(resultTurn.hasSuffix("[/TOOL_RESULTS]"), resultTurn)

        // The live continuation: the prompt the pin recorded, the model's own
        // call, the closer, then the result block.
        let callText = call.rawDecodedText + "</s>"
        let continuation = prompt + callText + resultTurn
        let continuationIds = try tokenizer(snapshot).encode(text: continuation)
        print("🔎 [nemochonk tool] continuation prompt \(continuationIds.count) token(s)")

        let started = CFAbsoluteTimeGetCurrent()
        let answer = try await runTurn(request(
            promptIds: continuationIds, prompt: continuation, maxTokens: 48, agentTools: true
        ))
        let seconds = CFAbsoluteTimeGetCurrent() - started
        print("🔎 [nemochonk tool] continuation: \(seconds)s, \(answer.tokensGenerated) token(s), "
            + "finish=\(answer.finishReason.rawValue)")
        print("🔎 [nemochonk tool] answer: \(answer.rawDecodedText.debugDescription)")

        // The gate: the turn answers (it did not freeze on a second call, and
        // it did not stop at the token cap with nothing to say), and what it
        // says carries the result's content.
        XCTAssertGreaterThan(answer.tokensGenerated, 0)
        XCTAssertNotEqual(answer.finishReason, .toolFreeze, "the model must answer, not call again")
        let visible = (answer.thinkingText + " " + answer.responseText).lowercased()
        XCTAssertTrue(
            visible.contains("42") || visible.contains("answer"),
            "the answer must carry the result's content: \(answer.rawDecodedText.debugDescription)"
        )
        XCTAssertEqual(parsed.name, "read_file")
    }
}

// MARK: - The server's own tool prompt

extension NemoChonkToolTurnTests {

    /// The prompt the SERVER renders for a tool request: the temporal context
    /// as the system block, the v15 tools block, the settings block and the
    /// ask. Prints the size so the API gate's cost is known before it runs.
    func testTheServerToolPromptSize() throws {
        let snapshot = try snapshot()
        let model = try bridgedConfig()
        let cleanSystem = ModelConfig.buildEffectiveSystemPrompt(
            userPrompt: "",
            config: model,
            summary: nil,
            modelName: nil,
            modelPath: snapshot.path,
            currentDate: Date()
        ).trimmingCharacters(in: .whitespacesAndNewlines)
        let rendered = ChatPromptFormatter.formatPrompt(
            prompt: ask,
            cleanSystem: cleanSystem,
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: model,
            thinkingEffort: nil,
            nemoChonkTools: [readFileTool]
        )
        let ids = try tokenizer(snapshot).encode(text: rendered)
        print("🔎 [nemochonk tool] server prompt \(ids.count) token(s)")
        print("🔎 [nemochonk tool] server prompt text: \(rendered.debugDescription)")

        // A client that sends its own system prompt carrying the date skips the
        // prepended temporal block: that is the cheap shape a gate can use.
        let withDate = "Current Date & Time: 2026-12-22. You are a helpful assistant."
        let cheap = ChatPromptFormatter.formatPrompt(
            prompt: ask,
            cleanSystem: withDate,
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: model,
            thinkingEffort: nil,
            nemoChonkTools: [readFileTool]
        )
        let cheapIds = try tokenizer(snapshot).encode(text: cheap)
        print("🔎 [nemochonk tool] server prompt with client date \(cheapIds.count) token(s)")
        XCTAssertGreaterThan(ids.count, 0)
    }
}

// MARK: - The server-shaped prompt probe

extension NemoChonkToolTurnTests {

    /// What the checkpoint emits for the SERVER-shaped prompt: a system block
    /// that already carries the date (so the server prepends no temporal
    /// context), the v15 tools block, the settings block and the ask.
    ///
    /// OPT-IN: ~3 minutes of host prefill.
    func testWhatTheCheckpointEmitsForTheServerShapedPrompt() throws {
        guard FileManager.default.fileExists(atPath: "/tmp/dynamoe_nemochonk_tool_turn") else {
            throw XCTSkip("opt-in: touch /tmp/dynamoe_nemochonk_tool_turn")
        }
        let snapshot = try snapshot()
        let model = try bridgedConfig()
        let tokenizer = try tokenizer(snapshot)
        let cleanSystem = "Current Date & Time: 2026-12-22. You are a helpful assistant."
        let rendered = ChatPromptFormatter.formatPrompt(
            prompt: ask,
            cleanSystem: cleanSystem,
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: model,
            thinkingEffort: nil,
            nemoChonkTools: [readFileTool]
        )
        let ids = try tokenizer.encode(text: rendered)
        print("🔎 [nemochonk tool] server-shaped prompt \(ids.count) token(s)")

        let config = try NemoChonkConfig.decode(
            contentsOf: snapshot.appendingPathComponent("params.json")
        )
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let summary = try engine.getSummary()
        let catalog = NemoChonkWeightCatalog(metadata: summary.tensors)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let segmented = try InferenceEngine.segmentShardsForMetal(
            summary, maxBufferLength: UInt64(device.maxBufferLength)
        )
        var buffers: [UInt32: MTLBuffer] = [:]
        for shard in segmented.shards {
            let length = Int(shard.length)
            guard length > 0, length <= Int(device.maxBufferLength),
                  let pointer = UnsafeMutableRawPointer(bitPattern: UInt(shard.baseAddress)),
                  let buffer = device.makeBuffer(
                      bytesNoCopy: pointer, length: length, options: .storageModeShared,
                      deallocator: nil
                  ) else { continue }
            buffers[shard.index] = buffer
        }
        let source = NemoChonkSnapshotWeights(
            config: config, catalog: catalog, shardBuffers: buffers
        )
        let forward = NemoChonkCPUForward(
            config: config, weights: source,
            options: NemoChonkForwardOptions(maxPositions: 1024)
        )
        let settings = NemoChonkTurnRunner.Settings(
            temperature: 0, topP: 1, minP: 0, topK: 1, repetitionPenalty: 1,
            maxTokens: 96, eosTokenIds: [2]
        )
        let started = CFAbsoluteTimeGetCurrent()
        let output = try NemoChonkTurnRunner.run(
            forward: forward,
            promptTokenIds: ids.map { Int($0) },
            settings: settings,
            sample: { logits, _ in
                UInt32(logits.indices.max { logits[$0] < logits[$1] } ?? 0)
            },
            shouldFreeze: { text in NemoChonkToolDialect.shouldFreeze(text) },
            decode: { (try? tokenizer.decode(ids: $0)) ?? "" }
        )
        let seconds = CFAbsoluteTimeGetCurrent() - started
        print("🔎 [nemochonk tool] server-shaped probe \(seconds)s, "
            + "\(output.tokensGenerated) token(s), finish=\(output.finishReason.rawValue)")
        print("🔎 [nemochonk tool] server-shaped text: \(output.text.debugDescription)")
        XCTAssertGreaterThan(output.tokensGenerated, 0)
        withExtendedLifetime(engine) {}
    }
}

// MARK: - The server's default sampling probe

extension NemoChonkToolTurnTests {

    /// What the checkpoint emits for the server-shaped prompt under the
    /// SERVER's default sampling: temperature 0, topP 0.9, minP 0.05, topK 50,
    /// repetitionPenalty 1.1. The Anthropic route always gets that penalty
    /// (it has no field to override it), so the API gate's call turn depends on
    /// what it does.
    ///
    /// OPT-IN: ~4 minutes of host prefill.
    func testWhatTheServerDefaultSamplingEmits() throws {
        guard FileManager.default.fileExists(atPath: "/tmp/dynamoe_nemochonk_tool_turn") else {
            throw XCTSkip("opt-in: touch /tmp/dynamoe_nemochonk_tool_turn")
        }
        let snapshot = try snapshot()
        let model = try bridgedConfig()
        let tokenizer = try tokenizer(snapshot)
        let cleanSystem = "Current Date & Time: 2026-12-22. You are a helpful assistant."
        let rendered = ChatPromptFormatter.formatPrompt(
            prompt: ask,
            cleanSystem: cleanSystem,
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: model,
            thinkingEffort: nil,
            nemoChonkTools: [readFileTool]
        )
        let ids = try tokenizer.encode(text: rendered)
        let config = try NemoChonkConfig.decode(
            contentsOf: snapshot.appendingPathComponent("params.json")
        )
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let summary = try engine.getSummary()
        let catalog = NemoChonkWeightCatalog(metadata: summary.tensors)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let segmented = try InferenceEngine.segmentShardsForMetal(
            summary, maxBufferLength: UInt64(device.maxBufferLength)
        )
        var buffers: [UInt32: MTLBuffer] = [:]
        for shard in segmented.shards {
            let length = Int(shard.length)
            guard length > 0, length <= Int(device.maxBufferLength),
                  let pointer = UnsafeMutableRawPointer(bitPattern: UInt(shard.baseAddress)),
                  let buffer = device.makeBuffer(
                      bytesNoCopy: pointer, length: length, options: .storageModeShared,
                      deallocator: nil
                  ) else { continue }
            buffers[shard.index] = buffer
        }
        let source = NemoChonkSnapshotWeights(
            config: config, catalog: catalog, shardBuffers: buffers
        )
        let forward = NemoChonkCPUForward(
            config: config, weights: source,
            options: NemoChonkForwardOptions(maxPositions: 1024)
        )
        let settings = NemoChonkTurnRunner.Settings(
            temperature: 0, topP: 0.9, minP: 0.05, topK: 50, repetitionPenalty: 1.1,
            maxTokens: 96, eosTokenIds: [2]
        )
        let promptIds = ids.map { Int($0) }
        let started = CFAbsoluteTimeGetCurrent()
        let output = try NemoChonkTurnRunner.run(
            forward: forward,
            promptTokenIds: promptIds,
            settings: settings,
            sample: { logits, generated in
                var scratch = logits
                return scratch.withUnsafeMutableBufferPointer { buffer in
                    InferenceEngine.sampleNextToken(
                        logits: buffer.baseAddress!,
                        vocabSize: buffer.count,
                        contextTokens: promptIds.map { UInt32($0) } + generated,
                        temperature: 0, topP: 0.9, minP: 0.05, topK: 50,
                        repetitionPenalty: 1.1, presencePenalty: 0, frequencyPenalty: 0,
                        logitBias: [:], eosTokenIds: [2]
                    )
                }
            },
            shouldFreeze: { text in NemoChonkToolDialect.shouldFreeze(text) },
            decode: { (try? tokenizer.decode(ids: $0)) ?? "" }
        )
        let seconds = CFAbsoluteTimeGetCurrent() - started
        print("🔎 [nemochonk tool] server-sampling probe \(seconds)s, "
            + "\(output.tokensGenerated) token(s), finish=\(output.finishReason.rawValue)")
        print("🔎 [nemochonk tool] server-sampling text: \(output.text.debugDescription)")
        XCTAssertGreaterThan(output.tokensGenerated, 0)
        withExtendedLifetime(engine) {}
    }
}

// MARK: - The API protocols

extension NemoChonkToolTurnTests {

    /// The tool declaration as an OpenAI-route client sends it.
    private var openAIToolsJSON: String {
        #"{"type":"function","function":{"name":"read_file","description":"Read a file from disk and return its contents.","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}"#
    }

    /// The tool declaration as an Anthropic-route client sends it.
    private var anthropicToolsJSON: String {
        #"{"name":"read_file","description":"Read a file from disk and return its contents.","input_schema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}"#
    }

    /// A client-supplied system prompt that already carries the date, so the
    /// server prepends no temporal context: 117 tokens instead of 237.
    private var datedSystem: String {
        "Current Date & Time: 2026-12-22. You are a helpful assistant."
    }

    /// The server's own fixture: the checkpoint loaded the way the app loads
    /// it, the server listening on `port`, every default saved and restored.
    private func withServer(
        on port: Int,
        _ body: () async throws -> Void
    ) async throws {
        let snapshot = try snapshot()
        let engine = try configureEngine(snapshot)
        let defaults = UserDefaults.standard
        let savedEnabled = defaults.object(forKey: ServerController.enabledKey)
        let savedPort = defaults.object(forKey: ServerController.portKey)
        let savedKey = defaults.object(forKey: ServerController.apiKeyKey)
        let savedCapture = defaults.object(forKey: ServerRequestLogRecorder.captureBodiesKey)
        // The inline-reasoning switch is an operator setting: on this machine it
        // is ON, which folds the reasoning into `content` and leaves
        // `reasoning_content` nil. The gates pin it OFF so the out-of-band field
        // is what they read, and restore whatever the operator had.
        let savedInline = defaults.object(forKey: ServerController.inlineReasoningKey)
        let store = ServerRequestLogStore.inMemory()

        func restore() {
            if let savedEnabled { defaults.set(savedEnabled, forKey: ServerController.enabledKey) }
            else { defaults.removeObject(forKey: ServerController.enabledKey) }
            if let savedPort { defaults.set(savedPort, forKey: ServerController.portKey) }
            else { defaults.removeObject(forKey: ServerController.portKey) }
            if let savedKey { defaults.set(savedKey, forKey: ServerController.apiKeyKey) }
            else { defaults.removeObject(forKey: ServerController.apiKeyKey) }
            if let savedCapture { defaults.set(savedCapture, forKey: ServerRequestLogRecorder.captureBodiesKey) }
            else { defaults.removeObject(forKey: ServerRequestLogRecorder.captureBodiesKey) }
            if let savedInline { defaults.set(savedInline, forKey: ServerController.inlineReasoningKey) }
            else { defaults.removeObject(forKey: ServerController.inlineReasoningKey) }
            ServerRequestLogRecorder.shared.useOverrideStore(nil)
        }

        if ServerController.shared.isRunning { await ServerController.shared.stop() }
        // The app-hosted test host shares `UserDefaults.standard` with the
        // operator's installed app, so a run that left `dynamoe_server_port` set
        // to this suite's port makes the app bind it. A bare `/health` poll then
        // gets a 200 from the OTHER process and the suite asserts against a
        // different model. Name that instead of timing out.
        if await testServerPortIsListening(port) {
            restore()
            unconfigure()
            withExtendedLifetime(engine) {}
            throw LocalServerPortHeldByAnotherProcess(
                port: port, reportedModel: await testServerHealthModel(port)
            )
        }
        // NOT `dynamoe_server_enabled`: `start()` never reads it, and the
        // app-hosted test host shares this defaults domain with the operator's
        // installed app -- writing it wakes that app's Settings window, whose
        // `@AppStorage` observer calls `applyRequestedState()` and binds THIS
        // suite's port from the shared `dynamoe_server_port`. Written AFTER
        // the port check so a refused run leaves the defaults alone.
        defaults.set(port, forKey: ServerController.portKey)
        defaults.removeObject(forKey: ServerController.apiKeyKey)
        defaults.set(false, forKey: ServerController.inlineReasoningKey)
        defaults.set(true, forKey: ServerRequestLogRecorder.captureBodiesKey)
        ServerRequestLogRecorder.shared.useOverrideStore(store)
        ServerController.shared.start()
        do {
            try await testServerWaitUntilListening(port: port)
            try await body()
        } catch {
            await ServerController.shared.stop()
            restore()
            unconfigure()
            withExtendedLifetime(engine) {}
            throw error
        }
        await ServerController.shared.stop()
        restore()
        unconfigure()
        withExtendedLifetime(engine) {}
    }

    // MARK: - Wire helpers

    private struct WireTurn {
        var content: String
        var reasoning: String
        var toolCalls: [(name: String, arguments: String)]
        var finishReason: String?
        var promptTokens: Int
        var completionTokens: Int
    }

    /// POSTs a JSON body and returns the status and the parsed object.
    private func postJSON(
        port: Int, path: String, body: String, timeout: TimeInterval = 900
    ) async throws -> (status: Int, json: [String: Any]) {
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)\(path)")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = Data(body.utf8)
        request.timeoutInterval = timeout
        let (data, response) = try await URLSession.shared.data(for: request)
        let http = try XCTUnwrap(response as? HTTPURLResponse)
        let json = (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        return (http.statusCode, json)
    }

    /// POSTs a streaming body and returns the raw SSE transcript.
    private func postStreaming(port: Int, path: String, body: String) async throws -> String {
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)\(path)")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        request.httpBody = Data(body.utf8)
        request.timeoutInterval = 900
        let (data, response) = try await URLSession.shared.data(for: request)
        let http = try XCTUnwrap(response as? HTTPURLResponse)
        XCTAssertEqual(
            http.statusCode, 200,
            "streaming routes must answer 200: \(String(decoding: data, as: UTF8.self))"
        )
        return String(decoding: data, as: UTF8.self)
    }

    /// Splits an SSE body into its `(event, data)` frames.
    private func sseFrames(_ text: String) -> [(event: String?, data: String)] {
        var frames: [(event: String?, data: String)] = []
        for block in text.components(separatedBy: "\n\n") {
            var name: String?
            var payload: [String] = []
            var sawField = false
            for line in block.split(separator: "\n", omittingEmptySubsequences: false) {
                if line.hasPrefix("event:") {
                    name = line.dropFirst("event:".count).trimmingCharacters(in: .whitespaces)
                    sawField = true
                } else if line.hasPrefix("data:") {
                    payload.append(line.dropFirst("data:".count).trimmingCharacters(in: .whitespaces))
                    sawField = true
                }
            }
            if sawField { frames.append((name, payload.joined(separator: "\n"))) }
        }
        return frames
    }

    /// The OpenAI non-streaming response, read into a `WireTurn`.
    private func openAITurn(_ json: [String: Any]) -> WireTurn {
        let choice = (json["choices"] as? [[String: Any]])?.first ?? [:]
        let message = choice["message"] as? [String: Any] ?? [:]
        let usage = json["usage"] as? [String: Any] ?? [:]
        let calls = (message["tool_calls"] as? [[String: Any]] ?? []).compactMap { call -> (String, String)? in
            guard let fn = call["function"] as? [String: Any],
                  let name = fn["name"] as? String else { return nil }
            return (name, fn["arguments"] as? String ?? "")
        }
        return WireTurn(
            content: message["content"] as? String ?? "",
            reasoning: message["reasoning_content"] as? String ?? "",
            toolCalls: calls,
            finishReason: choice["finish_reason"] as? String,
            promptTokens: usage["prompt_tokens"] as? Int ?? -1,
            completionTokens: usage["completion_tokens"] as? Int ?? -1
        )
    }

    /// Whether `text` is a JSON object equal to `expected` by VALUE.
    ///
    /// The server serializes arguments with `JSONSerialization`, which escapes
    /// `/` as `\/`: valid JSON, the same value, a different spelling from the
    /// model's own `{"path": "/tmp/notes.txt"}`. Comparing spellings would fault
    /// the escaping rather than the call.
    private func jsonEquals(_ text: String, _ expected: [String: Any]) -> Bool {
        guard let data = text.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return false }
        return NSDictionary(dictionary: object).isEqual(to: expected)
    }

    /// The Anthropic non-streaming response, read into a `WireTurn`.
    private func anthropicTurn(_ json: [String: Any]) -> WireTurn {
        let blocks = json["content"] as? [[String: Any]] ?? []
        var content = ""
        var reasoning = ""
        var calls: [(name: String, arguments: String)] = []
        for block in blocks {
            switch block["type"] as? String {
            case "text": content += block["text"] as? String ?? ""
            case "thinking": reasoning += block["thinking"] as? String ?? ""
            case "tool_use":
                let name = block["name"] as? String ?? ""
                let input = block["input"] as? [String: Any] ?? [:]
                let data = (try? JSONSerialization.data(withJSONObject: input, options: [.sortedKeys])) ?? Data()
                calls.append((name, String(decoding: data, as: UTF8.self)))
            default: break
            }
        }
        let usage = json["usage"] as? [String: Any] ?? [:]
        return WireTurn(
            content: content,
            reasoning: reasoning,
            toolCalls: calls,
            finishReason: json["stop_reason"] as? String,
            promptTokens: usage["input_tokens"] as? Int ?? -1,
            completionTokens: usage["output_tokens"] as? Int ?? -1
        )
    }

    // MARK: - The OpenAI route

    /// The OpenAI route answers a tool request: a non-streaming
    /// `/v1/chat/completions` with a tool declaration returns the call in
    /// `tool_calls` with `finish_reason: "tool_calls"`.
    ///
    /// OPT-IN: ~4 minutes (117-token prompt, 71-token call).
    func testTheOpenAIRouteAnswersAToolRequest() async throws {
        guard FileManager.default.fileExists(atPath: "/tmp/dynamoe_nemochonk_tool_turn") else {
            throw XCTSkip("opt-in: touch /tmp/dynamoe_nemochonk_tool_turn")
        }
        try await withServer(on: TestServerPort.nemochonkToolChat) {
            let body = """
            {"model":"any","max_tokens":96,"messages":[
                {"role":"system","content":"\(datedSystem)"},
                {"role":"user","content":"\(ask)"}
            ],"tools":[\(openAIToolsJSON)]}
            """
            let (status, json) = try await postJSON(
                port: TestServerPort.nemochonkToolChat, path: "/v1/chat/completions", body: body
            )
            XCTAssertEqual(status, 200, "\(json)")
            let turn = openAITurn(json)
            print("🔎 [nemochonk api] openai non-stream: finish=\(turn.finishReason ?? "nil") "
                + "calls=\(turn.toolCalls.map { "\($0.name) \($0.arguments)" }) "
                + "prompt=\(turn.promptTokens) completion=\(turn.completionTokens)")
            print("🔎 [nemochonk api] openai content: \(turn.content.debugDescription)")

            XCTAssertEqual(turn.finishReason, "tool_calls")
            XCTAssertEqual(turn.toolCalls.count, 1)
            XCTAssertEqual(turn.toolCalls.first?.name, "read_file")
            XCTAssertTrue(
                jsonEquals(turn.toolCalls.first?.arguments ?? "", ["path": "/tmp/notes.txt"]),
                "arguments: \(turn.toolCalls.first?.arguments ?? "nil")"
            )
            XCTAssertFalse(turn.reasoning.isEmpty, "the reasoning is the family's own")
            XCTAssertGreaterThan(turn.promptTokens, 0)
            XCTAssertGreaterThan(turn.completionTokens, 0)
        }
    }

    // MARK: - The OpenAI route, streaming

    /// The OpenAI streaming route answers a tool request: the call arrives as
    /// a `tool_calls` delta and the stream ends with `finish_reason:
    /// "tool_calls"` and `[DONE]`.
    ///
    /// OPT-IN: ~4 minutes.
    func testTheOpenAIStreamingRouteAnswersAToolRequest() async throws {
        guard FileManager.default.fileExists(atPath: "/tmp/dynamoe_nemochonk_tool_turn") else {
            throw XCTSkip("opt-in: touch /tmp/dynamoe_nemochonk_tool_turn")
        }
        try await withServer(on: TestServerPort.nemochonkToolStreamChat) {
            let body = """
            {"model":"any","max_tokens":96,"stream":true,"messages":[
                {"role":"system","content":"\(datedSystem)"},
                {"role":"user","content":"\(ask)"}
            ],"tools":[\(openAIToolsJSON)]}
            """
            let raw = try await postStreaming(
                port: TestServerPort.nemochonkToolStreamChat,
                path: "/v1/chat/completions", body: body
            )
            var content = ""
            var reasoning = ""
            var calls: [(name: String, arguments: String)] = []
            var finishReason: String?
            var reachedDone = false
            for frame in sseFrames(raw) {
                if frame.data == "[DONE]" { reachedDone = true; continue }
                guard let data = frame.data.data(using: .utf8),
                      let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
                else { continue }
                guard let choice = (json["choices"] as? [[String: Any]])?.first else { continue }
                if let delta = choice["delta"] as? [String: Any] {
                    content += delta["content"] as? String ?? ""
                    reasoning += delta["reasoning_content"] as? String ?? ""
                    for call in delta["tool_calls"] as? [[String: Any]] ?? [] {
                        guard let fn = call["function"] as? [String: Any],
                              let name = fn["name"] as? String else { continue }
                        calls.append((name, fn["arguments"] as? String ?? ""))
                    }
                }
                if let reason = choice["finish_reason"] as? String { finishReason = reason }
            }
            print("🔎 [nemochonk api] openai stream: finish=\(finishReason ?? "nil") "
                + "calls=\(calls.map { "\($0.name) \($0.arguments)" }) done=\(reachedDone)")
            print("🔎 [nemochonk api] openai stream content: \(content.debugDescription)")

            XCTAssertTrue(reachedDone, "the stream must end with [DONE]")
            XCTAssertEqual(finishReason, "tool_calls")
            XCTAssertEqual(calls.count, 1)
            XCTAssertEqual(calls.first?.name, "read_file")
            XCTAssertTrue(
                jsonEquals(calls.first?.arguments ?? "", ["path": "/tmp/notes.txt"]),
                "arguments: \(calls.first?.arguments ?? "nil")"
            )
            XCTAssertFalse(reasoning.isEmpty, "the reasoning streams in its own field")
        }
    }

    // MARK: - The Anthropic route

    /// The Anthropic route answers a tool request: a non-streaming
    /// `/v1/messages` with a tool declaration returns a `tool_use` block with
    /// `stop_reason: "tool_use"`.
    ///
    /// OPT-IN: ~4 minutes.
    func testTheAnthropicRouteAnswersAToolRequest() async throws {
        guard FileManager.default.fileExists(atPath: "/tmp/dynamoe_nemochonk_tool_turn") else {
            throw XCTSkip("opt-in: touch /tmp/dynamoe_nemochonk_tool_turn")
        }
        try await withServer(on: TestServerPort.nemochonkToolMessages) {
            let body = """
            {"model":"any","max_tokens":96,"system":"\(datedSystem)","messages":[
                {"role":"user","content":"\(ask)"}
            ],"tools":[\(anthropicToolsJSON)]}
            """
            let (status, json) = try await postJSON(
                port: TestServerPort.nemochonkToolMessages, path: "/v1/messages", body: body
            )
            XCTAssertEqual(status, 200, "\(json)")
            let turn = anthropicTurn(json)
            print("🔎 [nemochonk api] anthropic non-stream: stop=\(turn.finishReason ?? "nil") "
                + "calls=\(turn.toolCalls.map { "\($0.name) \($0.arguments)" }) "
                + "prompt=\(turn.promptTokens) completion=\(turn.completionTokens)")
            print("🔎 [nemochonk api] anthropic content: \(turn.content.debugDescription)")

            XCTAssertEqual(turn.finishReason, "tool_use")
            XCTAssertEqual(turn.toolCalls.count, 1)
            XCTAssertEqual(turn.toolCalls.first?.name, "read_file")
            XCTAssertTrue(
                jsonEquals(turn.toolCalls.first?.arguments ?? "", ["path": "/tmp/notes.txt"]),
                "arguments: \(turn.toolCalls.first?.arguments ?? "nil")"
            )
            XCTAssertGreaterThan(turn.promptTokens, 0)
            XCTAssertGreaterThan(turn.completionTokens, 0)
        }
    }

    /// The Anthropic streaming route answers a tool request: a `tool_use`
    /// content block whose `input_json_delta` carries the arguments, and
    /// `message_delta` with `stop_reason: "tool_use"`.
    ///
    /// OPT-IN: ~4 minutes.
    func testTheAnthropicStreamingRouteAnswersAToolRequest() async throws {
        guard FileManager.default.fileExists(atPath: "/tmp/dynamoe_nemochonk_tool_turn") else {
            throw XCTSkip("opt-in: touch /tmp/dynamoe_nemochonk_tool_turn")
        }
        try await withServer(on: TestServerPort.nemochonkToolStreamMessages) {
            let body = """
            {"model":"any","max_tokens":96,"stream":true,"system":"\(datedSystem)","messages":[
                {"role":"user","content":"\(ask)"}
            ],"tools":[\(anthropicToolsJSON)]}
            """
            let raw = try await postStreaming(
                port: TestServerPort.nemochonkToolStreamMessages,
                path: "/v1/messages", body: body
            )
            var toolName: String?
            var toolInput = ""
            var stopReason: String?
            var reachedStop = false
            var visible = ""
            var reasoning = ""
            for frame in sseFrames(raw) {
                guard let data = frame.data.data(using: .utf8),
                      let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
                else { continue }
                switch frame.event {
                case "content_block_start":
                    if let block = json["content_block"] as? [String: Any],
                       block["type"] as? String == "tool_use" {
                        toolName = block["name"] as? String
                    }
                case "content_block_delta":
                    guard let delta = json["delta"] as? [String: Any] else { break }
                    switch delta["type"] as? String {
                    case "input_json_delta": toolInput += delta["partial_json"] as? String ?? ""
                    case "text_delta": visible += delta["text"] as? String ?? ""
                    case "thinking_delta": reasoning += delta["thinking"] as? String ?? ""
                    default: break
                    }
                case "message_delta":
                    if let delta = json["delta"] as? [String: Any] {
                        stopReason = delta["stop_reason"] as? String
                    }
                case "message_stop":
                    reachedStop = true
                default: break
                }
            }
            print("🔎 [nemochonk api] anthropic stream: stop=\(stopReason ?? "nil") "
                + "tool=\(toolName ?? "nil") input=\(toolInput) stopped=\(reachedStop)")
            print("🔎 [nemochonk api] anthropic stream text: \(visible.debugDescription)")

            XCTAssertTrue(reachedStop, "the stream must end with message_stop")
            XCTAssertEqual(stopReason, "tool_use")
            XCTAssertEqual(toolName, "read_file")
            XCTAssertTrue(
                jsonEquals(toolInput, ["path": "/tmp/notes.txt"]),
                "input: \(toolInput)"
            )
            XCTAssertFalse(reasoning.isEmpty, "the reasoning streams as a thinking block")
        }
    }

    // MARK: - The follow-up history

    /// The OpenAI route's follow-up: after the call turn, a client echoes the
    /// assistant's `tool_calls` and sends the tool result, and the server
    /// renders the v15 history (the recorded call, `</s>`, the
    /// `[TOOL_RESULTS]` block) and the model answers.
    ///
    /// OPT-IN: ~8 minutes (two turns: the call, then the continuation).
    func testTheOpenAIRouteAnswersAfterAToolResult() async throws {
        guard FileManager.default.fileExists(atPath: "/tmp/dynamoe_nemochonk_tool_turn") else {
            throw XCTSkip("opt-in: touch /tmp/dynamoe_nemochonk_tool_turn")
        }
        try await withServer(on: TestServerPort.nemochonkToolChatContinuation) {
            let firstBody = """
            {"model":"any","max_tokens":96,"messages":[
                {"role":"system","content":"\(datedSystem)"},
                {"role":"user","content":"\(ask)"}
            ],"tools":[\(openAIToolsJSON)]}
            """
            let (firstStatus, firstJSON) = try await postJSON(
                port: TestServerPort.nemochonkToolChatContinuation,
                path: "/v1/chat/completions", body: firstBody
            )
            XCTAssertEqual(firstStatus, 200, "\(firstJSON)")
            let call = openAITurn(firstJSON)
            XCTAssertEqual(call.finishReason, "tool_calls", "precondition: the call turn")
            let callID = ((firstJSON["choices"] as? [[String: Any]])?.first?["message"] as? [String: Any])?["tool_calls"] as? [[String: Any]]
            let id = (callID?.first?["id"] as? String) ?? "call_1"
            print("🔎 [nemochonk api] follow-up: call id \(id), "
                + "arguments \(call.toolCalls.first?.arguments ?? "nil")")

            // The result the loop would hand back, rendered the way the harness
            // does: the tool's OWN envelope, not a hand-typed copy of it.
            let responseJSON = AgentHarness.toolSuccessJSON(
                tool: "read_file",
                data: ["path": "/tmp/notes.txt", "content": "the answer is 42"]
            )
            let payload = AgentHarness.renderToolResultForModel(responseJSON)

            // The follow-up body is built as an OBJECT and serialized: the
            // payload carries quotes and newlines, and a hand-interpolated
            // string would have to re-escape them correctly to be the request
            // the test meant.
            let followUpObject: [String: Any] = [
                "model": "any",
                "max_tokens": 48,
                "messages": [
                    ["role": "system", "content": datedSystem],
                    ["role": "user", "content": ask],
                    [
                        "role": "assistant",
                        "content": NSNull(),
                        "tool_calls": [[
                            "id": id,
                            "type": "function",
                            "function": [
                                "name": "read_file",
                                "arguments": "{\"path\":\"/tmp/notes.txt\"}",
                            ],
                        ]],
                    ],
                    ["role": "tool", "tool_call_id": id, "content": payload],
                ],
                "tools": [try JSONSerialization.jsonObject(with: Data(openAIToolsJSON.utf8))],
            ]
            let followUp = String(
                decoding: try JSONSerialization.data(withJSONObject: followUpObject),
                as: UTF8.self
            )
            let (status, json) = try await postJSON(
                port: TestServerPort.nemochonkToolChatContinuation,
                path: "/v1/chat/completions", body: followUp
            )
            XCTAssertEqual(status, 200, "\(json)")
            let answer = openAITurn(json)
            print("🔎 [nemochonk api] follow-up answer: finish=\(answer.finishReason ?? "nil") "
                + "prompt=\(answer.promptTokens) completion=\(answer.completionTokens)")
            print("🔎 [nemochonk api] follow-up text: \(answer.content.debugDescription)")
            print("🔎 [nemochonk api] follow-up reasoning: \(answer.reasoning.debugDescription)")

            // The gate: the turn answers, and what it says carries the result.
            XCTAssertNotEqual(answer.finishReason, "tool_calls", "the model must answer, not call again")
            XCTAssertGreaterThan(answer.completionTokens, 0)
            let visible = (answer.content + " " + answer.reasoning).lowercased()
            XCTAssertTrue(
                visible.contains("42") || visible.contains("answer"),
                "the answer must carry the result's content: \(answer.content.debugDescription)"
            )
        }
    }
    /// The Anthropic route's follow-up: after the call turn, a client echoes the
    /// assistant's `tool_use` block and sends a `tool_result`, and the server
    /// renders the v15 history (the recorded call, `</s>`, the
    /// `[TOOL_RESULTS]` block) and the model answers.
    ///
    /// The OpenAI route has had this gate since Phase 4
    /// (`testTheOpenAIRouteAnswersAfterAToolResult`); the Anthropic route had
    /// only the call turn, so the follow-up history was never witnessed on this
    /// protocol.
    ///
    /// OPT-IN: ~8 minutes (two turns: the call, then the continuation).
    func testTheAnthropicRouteAnswersAfterAToolResult() async throws {
        guard FileManager.default.fileExists(atPath: "/tmp/dynamoe_nemochonk_tool_turn") else {
            throw XCTSkip("opt-in: touch /tmp/dynamoe_nemochonk_tool_turn")
        }
        try await withServer(on: TestServerPort.nemochonkToolMessagesContinuation) {
            let firstBody = """
            {"model":"any","max_tokens":96,"system":"\(datedSystem)","messages":[
                {"role":"user","content":"\(ask)"}
            ],"tools":[\(anthropicToolsJSON)]}
            """
            let (firstStatus, firstJSON) = try await postJSON(
                port: TestServerPort.nemochonkToolMessagesContinuation, path: "/v1/messages", body: firstBody
            )
            XCTAssertEqual(firstStatus, 200, "\(firstJSON)")
            let call = anthropicTurn(firstJSON)
            XCTAssertEqual(call.finishReason, "tool_use", "precondition: the call turn")
            XCTAssertEqual(call.toolCalls.count, 1)
            // The `tool_use` block's id, which the tool_result must name.
            let blocks = firstJSON["content"] as? [[String: Any]] ?? []
            let toolUse = blocks.first { ($0["type"] as? String) == "tool_use" }
            let useID = (toolUse?["id"] as? String) ?? "toolu_1"
            print("🔎 [nemochonk api] anthropic follow-up: tool_use id \(useID), "
                + "arguments \(call.toolCalls.first?.arguments ?? "nil")")

            // The result the loop would hand back, rendered the way the harness
            // does: the tool's OWN envelope, not a hand-typed copy of it.
            let responseJSON = AgentHarness.toolSuccessJSON(
                tool: "read_file",
                data: ["path": "/tmp/notes.txt", "content": "the answer is 42"]
            )
            let payload = AgentHarness.renderToolResultForModel(responseJSON)

            // The follow-up body is built as an OBJECT and serialized: the
            // payload carries quotes and newlines, and a hand-interpolated
            // string would have to re-escape them correctly to be the request
            // the test meant.
            let followUpObject: [String: Any] = [
                "model": "any",
                "max_tokens": 48,
                "system": datedSystem,
                "messages": [
                    ["role": "user", "content": ask],
                    [
                        "role": "assistant",
                        "content": [[
                            "type": "tool_use",
                            "id": useID,
                            "name": "read_file",
                            "input": ["path": "/tmp/notes.txt"],
                        ]],
                    ],
                    [
                        "role": "user",
                        "content": [[
                            "type": "tool_result",
                            "tool_use_id": useID,
                            "content": payload,
                        ]],
                    ],
                ],
                "tools": [try JSONSerialization.jsonObject(with: Data(anthropicToolsJSON.utf8))],
            ]
            let followUp = String(
                decoding: try JSONSerialization.data(withJSONObject: followUpObject),
                as: UTF8.self
            )
            let (status, json) = try await postJSON(
                port: TestServerPort.nemochonkToolMessagesContinuation, path: "/v1/messages", body: followUp
            )
            XCTAssertEqual(status, 200, "\(json)")
            let answer = anthropicTurn(json)
            print("🔎 [nemochonk api] anthropic follow-up answer: stop=\(answer.finishReason ?? "nil") "
                + "prompt=\(answer.promptTokens) completion=\(answer.completionTokens)")
            print("🔎 [nemochonk api] anthropic follow-up text: \(answer.content.debugDescription)")
            print("🔎 [nemochonk api] anthropic follow-up reasoning: \(answer.reasoning.debugDescription)")

            // The gate: the turn answers, and what it says carries the result.
            XCTAssertNotEqual(answer.finishReason, "tool_use", "the model must answer, not call again")
            XCTAssertGreaterThan(answer.completionTokens, 0)
            let visible = (answer.content + " " + answer.reasoning).lowercased()
            XCTAssertTrue(
                visible.contains("42") || visible.contains("answer"),
                "the answer must carry the result's content: \(answer.content.debugDescription)"
            )
        }
    }

}
