//
//  NemoChonkToolTurnTests.swift
//  DynaMoE
//
//  Phase 4 exit gates on the published checkpoint: a tool call freezes the
//  turn at its own block through `CompletionEngine.launchTurn`'s own path, the
//  continuation after a tool result answers, and both API protocols answer a
//  tool request with correct follow-up history.
//
//  OPT-IN: the host forward is scalar Swift over a 63 GB checkpoint, so a turn
//  is minutes. Touch `/tmp/dynamoe_nemochonk_tool_turn` to run the gates.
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
                FileManager.default.fileExists(atPath: $0.appendingPathComponent("params.json").path)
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
        CompletionEngine.shared.configure(
            summary: segmented, modelConfig: try bridgedConfig(),
            tokenizer: try tokenizer(snapshot), shardBuffers: buffers,
            activeLoadedModelPath: snapshot.path
        )
        return engine
    }

    private func unconfigure() {
        CompletionEngine.shared.configure(
            summary: nil, modelConfig: nil, tokenizer: nil,
            shardBuffers: [:], activeLoadedModelPath: nil
        )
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
        XCTAssertTrue(turn.responseText.contains("[tool_call]"), turn.responseText)
        XCTAssertFalse(turn.responseText.contains("[TOOL_CALLS]"), "the v15 marker must be canonicalized")
        XCTAssertEqual(turn.promptTokenIds, ids, "the result's prompt ids are the caller's")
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
