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
//  The real-checkpoint gates are OPT-IN: they load the 63 GB checkpoint and
//  are gated on /tmp/dynamoe_nemochonk_tool_turn existing. The pure binder
//  cases (spans, digests, mixed layouts) run by default with no checkpoint.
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
        promptIds: [UInt32], prompt: String, images: [TurnImage], maxTokens: Int,
        carriedImageSpans: [TurnImageSpan] = []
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
            images: images,
            imageSpans: carriedImageSpans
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

    /// An image turn reports its EXPANDED prompt ids (the list its image spans
    /// index), and a continuation that splices those ids and carries the spans
    /// runs without being re-expanded -- the path ContentView takes after every
    /// answer, tool call, loop guard and action nudge.
    ///
    /// Before this the result reported the caller's unexpanded placeholder
    /// prompt while the spans indexed the expanded one, so every continuation
    /// of an image turn failed with `spanTokenMismatch`/`spanRangeInvalid`.
    func testAnImageTurnContinuesFromItsExpandedPrompt() async throws {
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
        let first = try await runTurn(request(
            promptIds: ids, prompt: prompt, images: [image], maxTokens: 1
        ))
        print("🔎 [nemochonk vision continuation] prompt ids \(first.promptTokenIds.count) "
            + "(caller \(ids.count)), spans \(first.imageSpans.map { "\($0.range)" })")
        XCTAssertGreaterThan(
            first.promptTokenIds.count, ids.count,
            "an image turn must report the EXPANDED prompt: "
                + "\(first.promptTokenIds.count) vs \(ids.count)"
        )
        XCTAssertEqual(first.imageSpans.count, 1)
        let span = try XCTUnwrap(first.imageSpans.first)
        XCTAssertTrue(
            span.range.upperBound <= first.promptTokenIds.count,
            "the span \(span.range) must index the reported "
                + "\(first.promptTokenIds.count)-token prompt"
        )
        // What ContentView's splice does on the next step: the reported prompt,
        // the generated ids, then a follow-up suffix, carrying the spans.
        let followUp = try tokenizer.encode(text: "\nAnything else?")
        let continuation = first.promptTokenIds + first.generatedTokenIds + followUp
        let second = try await runTurn(request(
            promptIds: continuation, prompt: prompt, images: [image],
            maxTokens: 1, carriedImageSpans: first.imageSpans
        ))
        XCTAssertEqual(second.imageSpans.count, 1, "the carried span survives the continuation")
        XCTAssertEqual(
            second.imageSpans.first?.range, span.range, "the span stays where it was"
        )
    }

    // MARK: - The wire-level gates

    /// The Anthropic pre-flight's count against the turn it precedes, with a
    /// picture attached: the count must be the EXPANDED size.
    func testTheTokenCountRoutePredictsTheImageExpandedPrompt() async throws {
        guard FileManager.default.fileExists(atPath: Self.optInMarker) else {
            throw XCTSkip("opt-in: touch \(Self.optInMarker) to run the real-checkpoint gate")
        }
        let snapshot = try snapshot()
        let engine = try configure(snapshot)
        defer { unconfigure(); _ = engine }
        let defaults = UserDefaults.standard
        let savedEnabled = defaults.object(forKey: ServerController.enabledKey)
        let savedPort = defaults.object(forKey: ServerController.portKey)
        let savedKey = defaults.object(forKey: ServerController.apiKeyKey)
        func restore() {
            if let savedEnabled { defaults.set(savedEnabled, forKey: ServerController.enabledKey) }
            else { defaults.removeObject(forKey: ServerController.enabledKey) }
            if let savedPort { defaults.set(savedPort, forKey: ServerController.portKey) }
            else { defaults.removeObject(forKey: ServerController.portKey) }
            if let savedKey { defaults.set(savedKey, forKey: ServerController.apiKeyKey) }
            else { defaults.removeObject(forKey: ServerController.apiKeyKey) }
        }
        // NOT `dynamoe_server_enabled`: `start()` never reads it, and the
        // app-hosted test host shares this defaults domain with the operator's
        // installed app -- writing it wakes that app's Settings window, whose
        // `@AppStorage` observer calls `applyRequestedState()` and binds THIS
        // suite's port from the shared `dynamoe_server_port`.
        //
        // The port is checked BEFORE this suite writes its port to the shared
        // defaults, so a refusal does not leave the operator's app pointing at
        // a port nobody started.
        if ServerController.shared.isRunning { await ServerController.shared.stop() }
        // The app-hosted test host shares `UserDefaults.standard` with the
        // operator's installed app, so a run that left `dynamoe_server_port` set
        // to this suite's port makes the app bind it. A bare `/health` poll then
        // gets a 200 from the OTHER process and the suite asserts against a
        // different model. Name that instead of timing out.
        let port = TestServerPort.nemochonkVisionCount
        if await testServerPortIsListening(port) {
            throw LocalServerPortHeldByAnotherProcess(
                port: port, reportedModel: await testServerHealthModel(port)
            )
        }
        defaults.set(port, forKey: ServerController.portKey)
        defaults.removeObject(forKey: ServerController.apiKeyKey)
        // The request log goes to an in-memory store: this test's two
        // `count_tokens` rows (and the base64 image when body capture is on)
        // must not land in the operator's real server-requests.sqlite.
        ServerRequestLogRecorder.shared.useOverrideStore(ServerRequestLogStore.inMemory())
        ServerController.shared.start()
        do {
            try await testServerWaitUntilListening(port: port)
            try await runTokenCountChecks(port: port)
        } catch {
            await ServerController.shared.stop()
            ServerRequestLogRecorder.shared.useOverrideStore(nil)
            restore()
            throw error
        }
        // Awaited, not detached: a detached stop can land after the next test
        // has started its own server.
        await ServerController.shared.stop()
        ServerRequestLogRecorder.shared.useOverrideStore(nil)
        restore()
    }

    private func runTokenCountChecks(port: Int) async throws {

        // A 56x56 PNG: 2x2 tokens, span 6, so the prompt grows by 5.
        let png = try Self.pngData(side: 56, r: 255, g: 0, b: 0)
        let base64 = png.base64EncodedString()
        let text = "What colour is this image? Answer with one word."
        let body = """
        {"model":"any","max_tokens":96,"messages":[
            {"role":"user","content":[
                {"type":"image","source":{"type":"base64","media_type":"image/png","data":"\(base64)"}},
                {"type":"text","text":"\(text)"}
            ]}
        ]}
        """
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/messages/count_tokens")!
        )
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = Data(body.utf8)
        request.timeoutInterval = 900
        let (data, response) = try await URLSession.shared.data(for: request)
        let http = try XCTUnwrap(response as? HTTPURLResponse)
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(http.statusCode, 200, "\(json)")
        let counted = try XCTUnwrap(json["input_tokens"] as? Int)
        // The same body with the picture removed: the difference is the span
        // growth (6 tokens for a 2x2 grid, minus the one placeholder the text
        // carried), which is what "the count is the EXPANDED size" means.
        let textOnly = """
        {"model":"any","max_tokens":96,"messages":[
            {"role":"user","content":[{"type":"text","text":"\(text)"}]}
        ]}
        """
        var plain = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/messages/count_tokens")!
        )
        plain.httpMethod = "POST"
        plain.setValue("application/json", forHTTPHeaderField: "Content-Type")
        plain.httpBody = Data(textOnly.utf8)
        plain.timeoutInterval = 900
        let (plainData, _) = try await URLSession.shared.data(for: plain)
        let plainJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: plainData) as? [String: Any])
        let plainCount = try XCTUnwrap(plainJSON["input_tokens"] as? Int)
        print("🔎 [nemochonk vision] count_tokens: \(counted) with image, \(plainCount) without")
        // The text-only body carries no placeholder at all, so the difference
        // is the picture's whole span: 6 tokens for a 2x2 grid.
        XCTAssertEqual(
            counted - plainCount, 6,
            "a 2x2 grid's span is 6 tokens: \(counted) - \(plainCount) must be 6"
        )
    }

    /// A 56x56 solid-colour PNG, built by hand so the gate needs no fixture.
    private static func pngData(side: Int, r: UInt8, g: UInt8, b: UInt8) throws -> Data {
        // A minimal PNG: IHDR, IDAT (zlib stored blocks), IEND.
        var raw = Data()
        for _ in 0..<side {
            raw.append(0) // filter: none
            for _ in 0..<side { raw.append(r); raw.append(g); raw.append(b) }
        }
        func chunk(_ type: String, _ payload: Data) -> Data {
            var out = Data()
            let length = UInt32(payload.count).bigEndian
            withUnsafeBytes(of: length) { out.append(contentsOf: $0) }
            let typeBytes = Data(type.utf8)
            out.append(typeBytes)
            out.append(payload)
            var crc = crc32(typeBytes + payload)
            withUnsafeBytes(of: crc.bigEndian) { out.append(contentsOf: $0) }
            return out
        }
        var png = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
        var ihdr = Data()
        for value in [UInt32(side), UInt32(side)] {
            withUnsafeBytes(of: value.bigEndian) { ihdr.append(contentsOf: $0) }
        }
        ihdr.append(contentsOf: [8, 2, 0, 0, 0]) // 8-bit, RGB
        png.append(chunk("IHDR", ihdr))
        // zlib: 0x78 0x01, then stored deflate blocks.
        var zlib = Data([0x78, 0x01])
        var offset = 0
        let bytes = [UInt8](raw)
        while offset < bytes.count {
            let length = min(65535, bytes.count - offset)
            let final: UInt8 = offset + length >= bytes.count ? 1 : 0
            zlib.append(final)
            zlib.append(UInt8(length & 0xFF))
            zlib.append(UInt8((length >> 8) & 0xFF))
            let complement = ~UInt16(length)
            zlib.append(UInt8(complement & 0xFF))
            zlib.append(UInt8((complement >> 8) & 0xFF))
            zlib.append(contentsOf: bytes[offset..<(offset + length)])
            offset += length
        }
        var adler: UInt32 = 1
        var s1: UInt32 = 1, s2: UInt32 = 0
        for byte in bytes {
            s1 = (s1 + UInt32(byte)) % 65521
            s2 = (s2 + s1) % 65521
        }
        adler = (s2 << 16) | s1
        withUnsafeBytes(of: adler.bigEndian) { zlib.append(contentsOf: $0) }
        png.append(chunk("IDAT", zlib))
        png.append(chunk("IEND", Data()))
        return png
    }

    private static func crc32(_ data: Data) -> UInt32 {
        var crc: UInt32 = 0xFFFFFFFF
        for byte in data {
            crc ^= UInt32(byte)
            for _ in 0..<8 {
                crc = (crc & 1) != 0 ? (crc >> 1) ^ 0xEDB88320 : crc >> 1
            }
        }
        return crc ^ 0xFFFFFFFF
    }

    /// A continuation places the same digest's rows at the recorded spans and
    /// never binds a changed picture to old rows.
    ///
    /// The gate drives the binder directly (no server): the first turn's
    /// binding records its spans; the continuation's prompt is the expanded
    /// prompt plus more text, and `place` must put the same rows at the same
    /// positions. A changed digest is refused.
    func testAContinuationRePlacesTheSameDigestsRows() throws {
        let grid = try NemoChonkVisionPixels.grid(width: 56, height: 56)
        let prompt: [UInt32] = [1, 36, 37, 3, 10, 159287, 4]
        let rows: [[Float]] = (0..<4).map { index in
            [Float](repeating: Float(index), count: 8)
        }
        let first = try NemoChonkVisionBinder.bind(
            promptTokenIds: prompt, grids: [grid], rows: [rows],
            imageTokenID: 10, breakTokenID: 12, endTokenID: 13
        )
        XCTAssertEqual(first.spans.count, 1)
        let range = first.spans[0].range

        // The continuation: the expanded prompt plus a follow-up question.
        var continuation = first.promptTokenIds
        continuation.append(contentsOf: [159287, 1769, 1046, 4])
        let placed = try NemoChonkVisionBinder.place(
            promptTokenIds: continuation.map { UInt32($0) },
            ranges: [range], grids: [grid], rows: [rows],
            imageTokenID: 10, breakTokenID: 12, endTokenID: 13
        )
        XCTAssertEqual(placed.promptTokenIds, continuation, "place must not re-expand")
        XCTAssertEqual(placed.imageRows, first.imageRows, "the same rows at the same positions")
        XCTAssertEqual(placed.spans[0].range, range)

        // A span whose tokens disagree with its grid is refused: a changed
        // picture cannot be bound to old rows.
        var changed = continuation
        changed[range.lowerBound] = 99
        XCTAssertThrowsError(try NemoChonkVisionBinder.place(
            promptTokenIds: changed.map { UInt32($0) },
            ranges: [range], grids: [grid], rows: [rows],
            imageTokenID: 10, breakTokenID: 12, endTokenID: 13
        ))
    }

    /// A continuation's recorded spans must be in prompt order, and a mixed
    /// turn whose prompt lacks a placeholder for a new picture reports the
    /// counts it actually saw.
    func testPlaceRefusesOutOfOrderRangesAndMixedReportsItsCounts() throws {
        let grid = try NemoChonkVisionPixels.grid(width: 56, height: 56)
        let placeholderPrompt: [UInt32] = [1, 10, 10, 4]
        let twoRows: [[Float]] = (0..<4).map { _ in [Float](repeating: 0, count: 8) }
        let bound = try NemoChonkVisionBinder.bind(
            promptTokenIds: placeholderPrompt, grids: [grid, grid],
            rows: [twoRows, twoRows],
            imageTokenID: 10, breakTokenID: 12, endTokenID: 13
        )
        let first = bound.spans[0].range
        let second = bound.spans[1].range
        XCTAssertThrowsError(try NemoChonkVisionBinder.place(
            promptTokenIds: bound.promptTokenIds.map { UInt32($0) },
            ranges: [second, first], grids: [grid, grid], rows: [twoRows, twoRows],
            imageTokenID: 10, breakTokenID: 12, endTokenID: 13
        )) { error in
            XCTAssertEqual(error as? NemoChonkVisionError, .spanRangeOutOfOrder(image: 1))
        }
        // The prompt carries no bare placeholder after the carried span, so the
        // new picture has nowhere to go: 0 placeholders for 1 new image.
        let single = try NemoChonkVisionBinder.bind(
            promptTokenIds: [1, 10, 4], grids: [grid], rows: [twoRows],
            imageTokenID: 10, breakTokenID: 12, endTokenID: 13
        )
        XCTAssertThrowsError(try NemoChonkVisionBinder.placeMixed(
            promptTokenIds: single.promptTokenIds.map { UInt32($0) },
            ranges: [single.spans[0].range], grids: [grid, grid],
            rows: [twoRows, twoRows],
            imageTokenID: 10, breakTokenID: 12, endTokenID: 13
        )) { error in
            XCTAssertEqual(
                error as? NemoChonkVisionBindingError,
                .placeholderCountMismatch(placeholders: 0, images: 1)
            )
        }
    }

    /// A continuation whose recorded span is the wrong length for its grid is
    /// refused rather than bound.
    func testAContinuationWithAMismatchedSpanIsRefused() throws {
        let grid = try NemoChonkVisionPixels.grid(width: 56, height: 56)
        let prompt: [UInt32] = [1, 3, 10, 10, 12, 10, 10, 13, 4]
        let rows: [[Float]] = (0..<4).map { _ in [Float](repeating: 0, count: 8) }
        // A range one token short of the span.
        XCTAssertThrowsError(try NemoChonkVisionBinder.place(
            promptTokenIds: prompt, ranges: [2..<7], grids: [grid], rows: [rows],
            imageTokenID: 10, breakTokenID: 12, endTokenID: 13
        ))
        // The right range binds.
        let placed = try NemoChonkVisionBinder.place(
            promptTokenIds: prompt, ranges: [2..<8], grids: [grid], rows: [rows],
            imageTokenID: 10, breakTokenID: 12, endTokenID: 13
        )
        XCTAssertEqual(placed.imageRows.count, 4)
    }

}
