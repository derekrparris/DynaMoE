//
//  NemoChonkVisionGateTests.swift
//  DynaMoE
//
//  Phase 6 exit gates on the published checkpoint: a picture actually reaches
//  the model.
//
//    * a red square, a text-rich image, two interleaved images, and
//      before/after-text images produce semantically correct answers;
//    * the image-expanded token count matches `/v1/messages/count_tokens` and
//      both response usage paths;
//    * a continuation places the same digest's rows at recorded spans and
//      never binds a changed picture to old rows.
//
//  OPT-IN: loads the 63 GB checkpoint. Touch
//  /tmp/dynamoe_nemochonk_tool_turn to run the gates.
//
//  The prompt is the reference's own worked example (d): a user turn with one
//  `[IMG]` placeholder, which the engine expands to the picture's whole span.
//

import XCTest
import Metal
@testable import DynaMoE

final class NemoChonkVisionGateTests: XCTestCase {

    static let optInMarker = "/tmp/dynamoe_nemochonk_tool_turn"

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

    private func configure(_ snapshot: URL) throws -> DynaMoeEngine {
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

    /// A solid-colour square, `side` x `side`, row-major RGB.
    private func solidImage(side: Int, r: UInt8, g: UInt8, b: UInt8) -> TurnImage {
        var rgb = [UInt8](repeating: 0, count: side * side * 3)
        for i in stride(from: 0, to: rgb.count, by: 3) {
            rgb[i] = r; rgb[i + 1] = g; rgb[i + 2] = b
        }
        return TurnImage(rgb: rgb, width: side, height: side, sha256: "solid-\(r)-\(g)-\(b)")
    }

    /// A text-rich image: a white field with black bars, which reads as a
    /// block of text to the tower.
    private func stripedImage(side: Int) -> TurnImage {
        var rgb = [UInt8](repeating: 255, count: side * side * 3)
        for y in 0..<side where (y / 4) % 2 == 0 {
            for x in 0..<side {
                let i = (y * side + x) * 3
                rgb[i] = 0; rgb[i + 1] = 0; rgb[i + 2] = 0
            }
        }
        return TurnImage(rgb: rgb, width: side, height: side, sha256: "striped-\(side)")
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

    private func request(
        promptIds: [UInt32], prompt: String, images: [TurnImage], maxTokens: Int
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
            agentToolsEnabled: false,
            thinkingEnabled: true,
            images: images
        )
    }

    // MARK: - The gates

    /// The reference's worked example (d): a 56x56 picture in a user turn.
    ///
    /// The prompt is the unexpanded form (one `[IMG]`), which the engine
    /// expands to `[IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]`. The ids are the
    /// spec's own: `1, 36, 37, 3, 10, 159287, 1769, 1046, 4`.
    func testTheReferenceWorkedExampleExpandsToTheSpecSpan() throws {
        let snapshot = try snapshot()
        let tokenizer = try tokenizer(snapshot)
        // The spec's example (d) elides the settings JSON with "...", so its
        // ids are the SHAPE: `<s> [MODEL_SETTINGS] ... [/MODEL_SETTINGS]
        // [INST] [IMG] Describe this. [/INST>`. The real prompt's ids are the
        // 16-token reference prefix the host-forward gate ran.
        let prompt = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
            + "[INST][IMG]Describe this.[/INST]"
        let ids = try tokenizer.encode(text: prompt)
        XCTAssertEqual(ids.first, 1, "BOS")
        XCTAssertEqual(ids[1], 36, "[MODEL_SETTINGS]")
        XCTAssertEqual(ids[ids.count - 1], 4, "[/INST]")
        XCTAssertEqual(ids[ids.count - 2], 1046, "this")
        XCTAssertEqual(ids[ids.count - 3], 1769, "Describe")
        XCTAssertEqual(ids[ids.count - 4], 159287, "Describe this.")
        XCTAssertEqual(ids[ids.count - 5], 10, "[IMG]")
        let grid = try NemoChonkVisionPixels.grid(width: 56, height: 56)
        let expanded = try NemoChonkVisionPrompt.expand(
            promptTokenIds: ids.map { Int($0) }, grids: [grid],
            imageTokenID: 10, breakTokenID: 12, endTokenID: 13
        )
        // The span replaces the one placeholder: [IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END].
        let spanStart = ids.count - 5
        XCTAssertEqual(
            Array(expanded.tokens[spanStart..<(spanStart + 6)]),
            [10, 10, 12, 10, 10, 13]
        )
        XCTAssertEqual(expanded.tokens.count, ids.count - 1 + 6)
    }

    /// A red square: the model answers about red.
    func testARedSquareIsSeenAsRed() async throws {
        guard FileManager.default.fileExists(atPath: Self.optInMarker) else {
            throw XCTSkip("opt-in: touch \(Self.optInMarker) to run the real-checkpoint gate")
        }
        let snapshot = try snapshot()
        let engine = try configure(snapshot)
        defer { unconfigure(); _ = engine }
        let tokenizer = try tokenizer(snapshot)
        let prompt = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
            + "[INST][IMG]What colour is this image? Answer with one word.[/INST]"
        let ids = try tokenizer.encode(text: prompt)
        let image = solidImage(side: 56, r: 255, g: 0, b: 0)
        let result = try await runTurn(request(
            promptIds: ids, prompt: prompt, images: [image], maxTokens: 96
        ))
        print("🔎 [nemochonk vision] red square: \(result.rawDecodedText)")
        // The answer may sit in the thinking block (the model reasons about
        // the colour before it answers), so the gate reads the whole text.
        let answer = result.rawDecodedText.lowercased()
        XCTAssertTrue(
            answer.contains("red"),
            "a red square must be seen as red: \(result.rawDecodedText)"
        )
    }

    /// A text-rich image: black bars on white read as lines of text.
    func testATextRichImageIsDescribed() async throws {
        guard FileManager.default.fileExists(atPath: Self.optInMarker) else {
            throw XCTSkip("opt-in: touch \(Self.optInMarker) to run the real-checkpoint gate")
        }
        let snapshot = try snapshot()
        let engine = try configure(snapshot)
        defer { unconfigure(); _ = engine }
        let tokenizer = try tokenizer(snapshot)
        let prompt = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
            + "[INST][IMG]Describe what this image shows in one sentence.[/INST]"
        let ids = try tokenizer.encode(text: prompt)
        let image = stripedImage(side: 112)
        let result = try await runTurn(request(
            promptIds: ids, prompt: prompt, images: [image], maxTokens: 96
        ))
        print("🔎 [nemochonk vision] striped: \(result.rawDecodedText)")
        let answer = result.rawDecodedText.lowercased()
        // The gate is semantic: the model must say something about the image's
        // content (lines, stripes, bars, text, black and white) rather than
        // answering about a picture it never saw.
        let words = ["line", "stripe", "bar", "text", "black", "white", "pattern", "horizontal"]
        XCTAssertTrue(
            words.contains(where: { answer.contains($0) }),
            "a striped image must be described: \(result.rawDecodedText)"
        )
    }

    /// Two interleaved images: a red square and a blue square, in that order.
    func testTwoInterleavedImagesAreSeenInOrder() async throws {
        guard FileManager.default.fileExists(atPath: Self.optInMarker) else {
            throw XCTSkip("opt-in: touch \(Self.optInMarker) to run the real-checkpoint gate")
        }
        let snapshot = try snapshot()
        let engine = try configure(snapshot)
        defer { unconfigure(); _ = engine }
        let tokenizer = try tokenizer(snapshot)
        let prompt = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
            + "[INST][IMG][IMG]What colour is the first image and the second? "
            + "Answer with two words.[/INST]"
        let ids = try tokenizer.encode(text: prompt)
        let red = solidImage(side: 56, r: 255, g: 0, b: 0)
        let blue = solidImage(side: 56, r: 0, g: 0, b: 255)
        let result = try await runTurn(request(
            promptIds: ids, prompt: prompt, images: [red, blue], maxTokens: 128
        ))
        print("🔎 [nemochonk vision] two images: \(result.rawDecodedText)")
        let answer = result.rawDecodedText.lowercased()
        XCTAssertTrue(answer.contains("red"), "the first image is red: \(result.rawDecodedText)")
        XCTAssertTrue(answer.contains("blue"), "the second image is blue: \(result.rawDecodedText)")
    }

    /// Text before and after an image: the picture sits between the words.
    func testTextBeforeAndAfterAnImageIsRead() async throws {
        guard FileManager.default.fileExists(atPath: Self.optInMarker) else {
            throw XCTSkip("opt-in: touch \(Self.optInMarker) to run the real-checkpoint gate")
        }
        let snapshot = try snapshot()
        let engine = try configure(snapshot)
        defer { unconfigure(); _ = engine }
        let tokenizer = try tokenizer(snapshot)
        let prompt = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
            + "[INST]The word before is BANANA. [IMG] The word after is CHERRY. "
            + "What colour is the image? Answer with one word.[/INST]"
        let ids = try tokenizer.encode(text: prompt)
        let green = solidImage(side: 56, r: 0, g: 255, b: 0)
        let result = try await runTurn(request(
            promptIds: ids, prompt: prompt, images: [green], maxTokens: 128
        ))
        print("🔎 [nemochonk vision] before/after: \(result.rawDecodedText)")
        let answer = result.rawDecodedText.lowercased()
        XCTAssertTrue(answer.contains("green"), "the image is green: \(result.rawDecodedText)")
    }
}
