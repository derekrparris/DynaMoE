//
//  CloudViewImageTests.swift
//  DynaMoETests
//
//  `view_image` on a cloud turn: the tool result's pictures on the wire, the
//  per-model delivery shape, the availability gate, and the registry flag.
//  Pure logic — no network, no provider.
//

import XCTest
@testable import DynaMoE

final class CloudViewImageTests: XCTestCase {

    private func ref(name: String = "shot.png") -> ImageAttachmentRef {
        ImageAttachmentRef(
            fileName: name, pixelWidth: 1024, pixelHeight: 768, byteCount: 421_888,
            sha256: "sha-\(name)", relativePath: "session/\(name).png", mimeType: "image/png"
        )
    }

    private func record(attachments: [ImageAttachmentRef]?) -> ToolCallRecord {
        ToolCallRecord(
            name: "view_image", arguments: ["path": "/tmp/shot.png"], status: .success,
            output: "Viewed shot.png (1024x768).", attachments: attachments
        )
    }

    private func assistantWith(_ record: ToolCallRecord) -> ChatMessage {
        ChatMessage(role: .assistant, content: "", toolCalls: [record])
    }

    // MARK: - The wire shape

    func testAToolResultWithPicturesCarriesImagePartsOnTheToolMessage() throws {
        let record = record(attachments: [ref()])
        let assembled = CloudMessageAssembler.assemble(
            from: [assistantWith(record)],
            toolImageDataURLs: [record.id: ["data:image/png;base64,AAAA"]]
        )
        let toolMessage = try XCTUnwrap(assembled.first(where: { $0.role == "tool" }))
        XCTAssertEqual(toolMessage.imageParts, ["data:image/png;base64,AAAA"])
        XCTAssertEqual(toolMessage.toolCallId, CloudMessageAssembler.wireCallId(for: record))
        XCTAssertEqual(toolMessage.content, "Viewed shot.png (1024x768).")
    }

    func testAToolResultWithNoPicturesIsByteIdenticalToBefore() throws {
        let record = record(attachments: nil)
        let assembled = CloudMessageAssembler.assemble(from: [assistantWith(record)])
        let toolMessage = try XCTUnwrap(assembled.first(where: { $0.role == "tool" }))
        XCTAssertNil(toolMessage.imageParts)
        let encoded = try JSONEncoder().encode(toolMessage)
        let json = try XCTUnwrap(String(data: encoded, encoding: .utf8))
        XCTAssertTrue(json.contains("\"content\":\"Viewed shot.png (1024x768).\""))
        XCTAssertFalse(json.contains("image_url"))
    }

    func testTheToolMessageEncodesToAPartsArrayWhenItCarriesPictures() throws {
        let record = record(attachments: [ref()])
        let assembled = CloudMessageAssembler.assemble(
            from: [assistantWith(record)],
            toolImageDataURLs: [record.id: ["data:image/png;base64,AAAA"]]
        )
        let toolMessage = try XCTUnwrap(assembled.first(where: { $0.role == "tool" }))
        // Decoded rather than string-matched: JSONEncoder escapes the `/` in
        // `image/png` as `\/`, so a substring check on the raw bytes is a test
        // of the encoder's escaping, not of the wire shape.
        let encoded = try JSONEncoder().encode(toolMessage)
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: encoded) as? [String: Any]
        )
        let parts = try XCTUnwrap(object["content"] as? [[String: Any]])
        // The text part first, then the picture — the shape `encode` writes.
        XCTAssertEqual(parts.count, 2)
        XCTAssertEqual(parts[0]["type"] as? String, "text")
        XCTAssertEqual(parts[0]["text"] as? String, "Viewed shot.png (1024x768).")
        XCTAssertEqual(parts[1]["type"] as? String, "image_url")
        let imageURL = try XCTUnwrap(parts[1]["image_url"] as? [String: Any])
        XCTAssertEqual(imageURL["url"] as? String, "data:image/png;base64,AAAA")
    }

    /// A model that cannot take an image gets the metadata notice, not a
    /// silent drop: the tool's own text says the picture is attached and
    /// visible, so a text-only model handed that text with no pixels is told
    /// it can see something it never received.
    func testAnUnsupportedModelGetsNoToolImageParts() throws {
        let record = record(attachments: [ref()])
        let assembled = CloudMessageAssembler.assemble(
            from: [assistantWith(record)],
            imagesSupported: false,
            toolImageDataURLs: [record.id: ["data:image/png;base64,AAAA"]]
        )
        let toolMessage = try XCTUnwrap(assembled.first(where: { $0.role == "tool" }))
        XCTAssertNil(toolMessage.imageParts)
        XCTAssertTrue(
            toolMessage.content?.contains("1 image omitted: model has no vision support") == true,
            "a text-only model must be told the picture was not sent: \(toolMessage.content ?? "nil")"
        )
        XCTAssertTrue(toolMessage.content?.contains("Viewed shot.png") == true)
    }

    /// The same notice for a result whose asset is missing on disk: a partial
    /// resolution must say which pictures are missing rather than silently
    /// sending fewer than the transcript shows.
    func testAToolResultWithNoEncodedURLsGetsTheUnavailableNotice() throws {
        let record = record(attachments: [ref()])
        let assembled = CloudMessageAssembler.assemble(
            from: [assistantWith(record)],
            toolImageDataURLs: [:]
        )
        let toolMessage = try XCTUnwrap(assembled.first(where: { $0.role == "tool" }))
        XCTAssertNil(toolMessage.imageParts)
        XCTAssertTrue(
            toolMessage.content?.contains("1 image omitted: image data unavailable") == true,
            toolMessage.content ?? "nil"
        )
    }

    /// A result with NO attachments is byte-identical: no notice, no parts.
    func testATextOnlyToolResultGetsNoOmittedNotice() throws {
        let record = record(attachments: nil)
        let assembled = CloudMessageAssembler.assemble(from: [assistantWith(record)])
        let toolMessage = try XCTUnwrap(assembled.first(where: { $0.role == "tool" }))
        XCTAssertEqual(toolMessage.content, "Viewed shot.png (1024x768).")
    }

    // MARK: - The delivery policy applies to tool images too

    /// With "Re-send images" off, a tool result from an EARLIER operator turn
    /// is not re-sent on every later step — the setting's stated purpose is
    /// defeated for exactly the pictures this PR adds otherwise. The result
    /// carries the notice instead of its pixels.
    func testNewestUserTurnOnlyDropsOlderToolImagesWithANotice() throws {
        let oldRecord = record(attachments: [ref(name: "old.png")])
        let messages = [
            ChatMessage(role: .user, content: "first question"),
            ChatMessage(role: .assistant, content: "", toolCalls: [oldRecord]),
            ChatMessage(role: .user, content: "second question")
        ]
        let assembled = CloudMessageAssembler.assemble(
            from: messages,
            imageDelivery: .newestUserTurnOnly,
            toolImageDataURLs: [oldRecord.id: ["data:image/png;base64,AAAA"]]
        )
        let toolMessage = try XCTUnwrap(assembled.first(where: { $0.role == "tool" }))
        XCTAssertNil(toolMessage.imageParts)
        XCTAssertTrue(
            toolMessage.content?.contains("1 image omitted: older turn, not re-sent") == true,
            toolMessage.content ?? "nil"
        )
    }

    /// A tool result in the NEWEST operator turn still rides its pixels under
    /// the same policy: the setting is about older turns, not about tools.
    func testNewestUserTurnOnlyKeepsTheCurrentTurnsToolImages() throws {
        let record = record(attachments: [ref()])
        let messages = [
            ChatMessage(role: .user, content: "earlier"),
            ChatMessage(role: .assistant, content: "ok"),
            ChatMessage(role: .user, content: "look at this"),
            ChatMessage(role: .assistant, content: "", toolCalls: [record])
        ]
        let assembled = CloudMessageAssembler.assemble(
            from: messages,
            imageDelivery: .newestUserTurnOnly,
            toolImageDataURLs: [record.id: ["data:image/png;base64,AAAA"]]
        )
        let toolMessage = try XCTUnwrap(assembled.first(where: { $0.role == "tool" }))
        XCTAssertEqual(toolMessage.imageParts, ["data:image/png;base64,AAAA"])
        XCTAssertFalse(toolMessage.content?.contains("omitted") == true)
    }

    /// The drift check for tool images: the pre-turn count must equal the
    /// image parts `assemble` actually produces, under both policies and both
    /// vision answers. A policy added on one side but not the other fails here.
    func testCarriedImageCountMatchesTheAssembledToolImageParts() {
        let oldRecord = record(attachments: [ref(name: "old.png")])
        let currentRecord = record(attachments: [ref(name: "new.png")])
        let messages = [
            ChatMessage(role: .user, content: "first"),
            ChatMessage(role: .assistant, content: "", toolCalls: [oldRecord]),
            ChatMessage(role: .user, content: "second"),
            ChatMessage(role: .assistant, content: "", toolCalls: [currentRecord])
        ]
        let map: [UUID: [String]] = [
            oldRecord.id: ["data:image/png;base64,AAAA"],
            currentRecord.id: ["data:image/png;base64,BBBB"]
        ]
        for delivery in [CloudImageDelivery.all, .newestUserTurnOnly] {
            for supported in [true, false] {
                let assembled = CloudMessageAssembler.assemble(
                    from: messages,
                    imagesSupported: supported,
                    imageDelivery: delivery,
                    toolImageDataURLs: map
                )
                let carried = assembled.reduce(0) { $0 + ($1.imageParts?.count ?? 0) }
                XCTAssertEqual(
                    CloudMessageAssembler.carriedImageCount(
                        from: messages, delivery: delivery, imagesSupported: supported
                    ),
                    carried,
                    "delivery \(delivery), supported \(supported)"
                )
            }
        }
    }

    /// The pre-turn estimate mirrors the policy: a tool result the first
    /// request will not carry must not seed the odometer.
    func testCarriedImageCountMirrorsTheToolImagePolicy() {
        let oldRecord = record(attachments: [ref(name: "old.png")])
        let currentRecord = record(attachments: [ref(name: "new.png")])
        let messages = [
            ChatMessage(role: .user, content: "first"),
            ChatMessage(role: .assistant, content: "", toolCalls: [oldRecord]),
            ChatMessage(role: .user, content: "second"),
            ChatMessage(role: .assistant, content: "", toolCalls: [currentRecord])
        ]
        XCTAssertEqual(
            CloudMessageAssembler.carriedImageCount(
                from: messages, delivery: .all, imagesSupported: true
            ),
            2
        )
        XCTAssertEqual(
            CloudMessageAssembler.carriedImageCount(
                from: messages, delivery: .newestUserTurnOnly, imagesSupported: true
            ),
            1,
            "only the newest operator turn's tool result is carried"
        )
        XCTAssertEqual(
            CloudMessageAssembler.carriedImageCount(
                from: messages, delivery: .all, imagesSupported: false
            ),
            0
        )
    }

    // MARK: - The follow-up shape

    func testFollowUpShapeLeavesTheToolMessageTextOnlyAndAddsAUserMessage() throws {
        let record = record(attachments: [ref()])
        let assembled = CloudMessageAssembler.assemble(
            from: [assistantWith(record)],
            toolImageDataURLs: [record.id: ["data:image/png;base64,AAAA"]],
            toolImageDelivery: .followUpUserMessage
        )
        let toolMessage = try XCTUnwrap(assembled.first(where: { $0.role == "tool" }))
        XCTAssertNil(toolMessage.imageParts)
        let followUp = try XCTUnwrap(assembled.last(where: { $0.role == "user" }))
        XCTAssertEqual(followUp.imageParts, ["data:image/png;base64,AAAA"])
        XCTAssertTrue(followUp.content?.contains("tool result above") == true)
    }

    func testFollowUpShapeAddsNoUserMessageWhenTheResultHasNoPictures() {
        let record = record(attachments: nil)
        let assembled = CloudMessageAssembler.assemble(
            from: [assistantWith(record)],
            toolImageDelivery: .followUpUserMessage
        )
        XCTAssertFalse(assembled.contains { $0.role == "user" })
    }

    /// Every `role: "tool"` message answering one assistant turn must be
    /// CONSECUTIVE immediately after its `tool_calls` message. Interleaving the
    /// follow-up user message between two tool results leaves the second call
    /// unpaired — a hard 400 on most OpenAI-compatible providers, landing on the
    /// very retry path meant to rescue the request.
    func testFollowUpShapeKeepsEveryToolMessageConsecutive() throws {
        let first = record(attachments: [ref(name: "a.png")])
        let second = record(attachments: nil)
        let assembled = CloudMessageAssembler.assemble(
            from: [ChatMessage(role: .assistant, content: "", toolCalls: [first, second])],
            toolImageDataURLs: [first.id: ["data:image/png;base64,AAAA"]],
            toolImageDelivery: .followUpUserMessage
        )
        // assistant(tool_calls), tool, tool, user(image) — the user message last.
        XCTAssertEqual(assembled.map(\.role), ["assistant", "tool", "tool", "user"])
        XCTAssertEqual(assembled[1].toolCallId, CloudMessageAssembler.wireCallId(for: first))
        XCTAssertEqual(assembled[2].toolCallId, CloudMessageAssembler.wireCallId(for: second))
        XCTAssertEqual(assembled[3].imageParts, ["data:image/png;base64,AAAA"])
    }

    func testFollowUpShapeBatchesBothFollowUpsAfterTheToolBlock() throws {
        let first = record(attachments: [ref(name: "a.png")])
        let second = record(attachments: [ref(name: "b.png")])
        let assembled = CloudMessageAssembler.assemble(
            from: [ChatMessage(role: .assistant, content: "", toolCalls: [first, second])],
            toolImageDataURLs: [
                first.id: ["data:image/png;base64,AAAA"],
                second.id: ["data:image/png;base64,BBBB"]
            ],
            toolImageDelivery: .followUpUserMessage
        )
        XCTAssertEqual(assembled.map(\.role), ["assistant", "tool", "tool", "user", "user"])
        XCTAssertEqual(assembled[3].imageParts, ["data:image/png;base64,AAAA"])
        XCTAssertEqual(assembled[4].imageParts, ["data:image/png;base64,BBBB"])
    }

    // MARK: - Mid-turn records

    /// A `view_image` executed in step N writes a record with a fresh id. The
    /// turn's `toolImageDataURLs` map is seeded from the pre-turn snapshot, so
    /// the cloud loop has to notice the new record and encode it — otherwise
    /// step N+1 sends a text-only tool message and the model is told the image
    /// is attached while never receiving it.
    func testAStepRecordWithPicturesAndNoEncodedURLsIsPickedUp() {
        let fresh = record(attachments: [ref()])
        let alreadyEncoded = record(attachments: [ref(name: "old.png")])
        let textOnly = record(attachments: nil)
        let missing = ContentView.toolRecordsNeedingImageEncoding(
            [fresh, alreadyEncoded, textOnly],
            encoded: [alreadyEncoded.id: ["data:image/png;base64,AAAA"]]
        )
        XCTAssertEqual(missing.map(\.id), [fresh.id])
    }

    /// The local loop's persisted record must carry the pictures. The live
    /// continuation reads `execResult.record.attachments` directly, so a
    /// single-step test looks fine; the PERSISTED record is what the history
    /// rebuild and the asset store's orphan pass read.
    func testApplyExecutionOutcomeCopiesAttachmentsOntoThePersistedRecord() {
        let attachment = ref()
        var persisted = ToolCallRecord(
            name: "view_image", arguments: ["path": "/tmp/shot.png"], status: .running
        )
        let executed = ToolCallRecord(
            id: persisted.id, name: "view_image", arguments: ["path": "/tmp/shot.png"],
            status: .success, output: "Viewed shot.png (1024x768).",
            executionDurationSeconds: 0.25, attachments: [attachment]
        )
        ContentView.applyExecutionOutcome(&persisted, from: executed)
        XCTAssertEqual(persisted.status, .success)
        XCTAssertEqual(persisted.output, "Viewed shot.png (1024x768).")
        XCTAssertEqual(persisted.executionDurationSeconds, 0.25)
        XCTAssertEqual(persisted.attachments, [attachment])
    }

    /// The round trip the local loop's bug broke: a persisted record carrying
    /// its pictures must produce image parts on the next turn's assembled
    /// history, and its asset must stay in the retention live set.
    func testAPersistedToolImageSurvivesTheHistoryRebuildAndRetention() throws {
        let attachment = ref()
        var persisted = ToolCallRecord(
            name: "view_image", arguments: ["path": "/tmp/shot.png"], status: .running
        )
        let executed = ToolCallRecord(
            id: persisted.id, name: "view_image", arguments: ["path": "/tmp/shot.png"],
            status: .success, output: "Viewed shot.png (1024x768).", attachments: [attachment]
        )
        ContentView.applyExecutionOutcome(&persisted, from: executed)

        let message = ChatMessage(role: .assistant, content: "", toolCalls: [persisted])
        let assembled = CloudMessageAssembler.assemble(
            from: [message],
            toolImageDataURLs: [persisted.id: ["data:image/png;base64,AAAA"]]
        )
        let toolMessage = try XCTUnwrap(assembled.first(where: { $0.role == "tool" }))
        XCTAssertEqual(toolMessage.imageParts, ["data:image/png;base64,AAAA"])

        let session = ChatSession(
            id: UUID(), title: "t", messages: [message], createdAt: Date(), updatedAt: Date()
        )
        let live = ContentView.attachmentRelativePaths(in: [session])
        XCTAssertTrue(live.contains(attachment.relativePath), "the asset must stay in the retention live set")
    }

    func testCarriesToolImagesOnlyCountsAPartsArrayOnAToolMessage() {
        let withParts = CloudChatMessage(role: "tool", content: "x", imageParts: ["data:image/png;base64,AAAA"])
        let userWithParts = CloudChatMessage(role: "user", content: "x", imageParts: ["data:image/png;base64,AAAA"])
        XCTAssertTrue(CloudMessageAssembler.carriesToolImages([withParts]))
        XCTAssertFalse(CloudMessageAssembler.carriesToolImages([userWithParts]))
        XCTAssertFalse(CloudMessageAssembler.carriesToolImages([CloudChatMessage(role: "tool", content: "x")]))
    }

    // MARK: - Pricing

    func testAToolMessagesImagePartsAreCountedByTheEstimator() {
        let plain = CloudChatMessage(role: "tool", content: "x")
        let withImage = CloudChatMessage(role: "tool", content: "x", imageParts: ["data:image/png;base64,AAAA"])
        let plainTokens = CloudMessageAssembler.approximatePromptTokens(system: nil, messages: [plain])
        let imageTokens = CloudMessageAssembler.approximatePromptTokens(system: nil, messages: [withImage])
        // The estimator floors at 1 token, so the delta is the flat image
        // allowance minus that floor for a one-character message.
        XCTAssertGreaterThanOrEqual(imageTokens, ImageAttachmentPreparer.estimatedTokensPerImage)
        XCTAssertGreaterThan(imageTokens, plainTokens)
    }

    // MARK: - The gate

    /// Clears the shared engine so gate tests do not depend on whether an
    /// earlier test left a vision checkpoint configured.
    private func clearLoadedModel() {
        CompletionEngine.shared.configure(
            summary: nil, modelConfig: nil, tokenizer: nil,
            shardBuffers: [:], activeLoadedModelPath: nil
        )
    }

    func testTheGateIsOpenWhenTheCloudModelIsVisionCapable() {
        // No local tower is loaded for this test, so the cloud flag is the only
        // ground that can open the gate. Both cloud flags are bound: the turn
        // flag says "this is a cloud turn" (so the local tower is not
        // consulted), the capability flag says its model reads images.
        clearLoadedModel()
        defer { clearLoadedModel() }
        XCTAssertNotNil(AgentHarness.toolUnavailableReason("view_image"))
        let reason = AgentHarness.$executingCloudTurn.withValue(true) {
            AgentHarness.$executingCloudVisionCapable.withValue(true) {
                AgentHarness.toolUnavailableReason("view_image")
            }
        }
        XCTAssertNil(reason)
    }

    func testTheGateNamesBothGroundsWhenClosed() {
        clearLoadedModel()
        defer { clearLoadedModel() }
        let reason = AgentHarness.toolUnavailableReason("view_image")
        XCTAssertTrue(reason?.contains("vision") == true)
        XCTAssertTrue(reason?.contains("cloud") == true)
    }

    /// A loaded LOCAL vision tower must not open the gate for a TEXT-ONLY cloud
    /// turn. The local ground is the loaded checkpoint's capability, which says
    /// nothing about what THIS conversation's cloud model can see: offering
    /// `view_image` there runs the tool, stores the asset, and sends the tool
    /// message text-only — telling the model it can see a picture it never got.
    func testALoadedLocalTowerDoesNotOpenTheGateForATextOnlyCloudTurn() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("dsv41-cloud-gate-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer {
            CompletionEngine.shared.configure(
                summary: nil, modelConfig: nil, tokenizer: nil,
                shardBuffers: [:], activeLoadedModelPath: nil
            )
            ModelConfig.invalidateVisionCache()
            try? FileManager.default.removeItem(at: root)
        }
        ModelConfig.invalidateVisionCache()

        // A snapshot that advertises AND ships a tower, so `supportsVision` is
        // true for it — the local ground the gate used to prefer.
        let base = try XCTUnwrap(
            JSONSerialization.jsonObject(
                with: Data(DeepSeekV41DSparkBlockGoldenTests.configJSON.utf8)
            ) as? [String: Any]
        )
        var config = base
        config["vision_config"] = [
            "num_hidden_layers": 2,
            "hidden_size": 8,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "patch_size": 14,
            "downsample_ratio": 3,
            "image_token_id": 129_264
        ]
        try JSONSerialization.data(withJSONObject: config)
            .write(to: root.appendingPathComponent("config.json"))
        let weightMap: [String: Any] = [
            "weight_map": [
                "vision.blocks.0.attn.wqkv.weight": "model-00001-of-00001.safetensors",
                "vision.blocks.0.mlp.w2.weight": "model-00001-of-00001.safetensors",
                "aligner.w2.weight": "model-00001-of-00001.safetensors",
                "image_start": "model-00001-of-00001.safetensors",
                "image_end": "model-00001-of-00001.safetensors",
                "image_newline": "model-00001-of-00001.safetensors"
            ]
        ]
        try JSONSerialization.data(withJSONObject: weightMap)
            .write(to: root.appendingPathComponent("model.safetensors.index.json"))
        try Data().write(to: root.appendingPathComponent("model-00001-of-00001.safetensors"))
        XCTAssertTrue(ModelConfig.supportsVision(modelPath: root.path), "precondition: the local ground is open")

        CompletionEngine.shared.configure(
            summary: nil, modelConfig: nil, tokenizer: nil,
            shardBuffers: [:], activeLoadedModelPath: root.path
        )

        // A LOCAL turn: the tower is the ground, so the gate is open.
        XCTAssertNil(AgentHarness.toolUnavailableReason("view_image"))

        // A TEXT-ONLY cloud turn: the local tower must not leak in.
        let textOnlyCloud = AgentHarness.$executingCloudTurn.withValue(true) {
            AgentHarness.$executingCloudVisionCapable.withValue(false) {
                AgentHarness.toolUnavailableReason("view_image")
            }
        }
        XCTAssertNotNil(textOnlyCloud, "a text-only cloud turn must not see view_image just because a local tower is loaded")

        // A VISION cloud turn: open on its own ground.
        let visionCloud = AgentHarness.$executingCloudTurn.withValue(true) {
            AgentHarness.$executingCloudVisionCapable.withValue(true) {
                AgentHarness.toolUnavailableReason("view_image")
            }
        }
        XCTAssertNil(visionCloud)
    }

    /// The gate must also filter `view_image` out of the `tools` array a
    /// text-only cloud turn sends, even when the turn's set carries it (seeded
    /// from a process default that had a local tower loaded).
    func testAvailableToolDefinitionsDropsViewImageOnATextOnlyCloudTurn() {
        let harness = AgentHarness.shared
        let set = AgentTurnToolSet(tools: harness.tools)
        let cloud = AgentHarness.$executingCloudTurn.withValue(true) {
            AgentHarness.$executingCloudVisionCapable.withValue(false) {
                harness.availableToolDefinitions(mode: .code, toolSet: set).map(\.function.name)
            }
        }
        XCTAssertFalse(cloud.contains("view_image"))
        let vision = AgentHarness.$executingCloudTurn.withValue(true) {
            AgentHarness.$executingCloudVisionCapable.withValue(true) {
                harness.availableToolDefinitions(mode: .code, toolSet: set).map(\.function.name)
            }
        }
        XCTAssertTrue(vision.contains("view_image"))
    }

    // MARK: - The registry flag

    func testToolImageDeliveryDefaultsToTheToolMessageShape() {
        let provider = CloudProvider(
            id: "testprov", displayName: "Test", openAIBaseURL: URL(string: "https://example.test/v1")!
        )
        let defaults = UserDefaults(suiteName: "dynamoe-cloud-view-image-\(UUID().uuidString)")!
        XCTAssertEqual(
            CloudModelRegistry.toolImageDelivery(forModel: "m1", provider: provider, defaults: defaults),
            .toolMessageParts
        )
    }

    func testMarkingAModelForFollowUpFlipsItsDeliveryShape() {
        let provider = CloudProvider(
            id: "testprov", displayName: "Test", openAIBaseURL: URL(string: "https://example.test/v1")!
        )
        let defaults = UserDefaults(suiteName: "dynamoe-cloud-view-image-\(UUID().uuidString)")!
        CloudModelRegistry.setToolImageFollowUp(true, forModel: "m1", provider: provider, defaults: defaults)
        XCTAssertEqual(
            CloudModelRegistry.toolImageDelivery(forModel: "m1", provider: provider, defaults: defaults),
            .followUpUserMessage
        )
        XCTAssertEqual(
            CloudModelRegistry.toolImageDelivery(forModel: "m2", provider: provider, defaults: defaults),
            .toolMessageParts,
            "the flag is per model"
        )
        CloudModelRegistry.setToolImageFollowUp(false, forModel: "m1", provider: provider, defaults: defaults)
        XCTAssertEqual(
            CloudModelRegistry.toolImageDelivery(forModel: "m1", provider: provider, defaults: defaults),
            .toolMessageParts
        )
    }

    func testTheToolImageFlagIsSeparateFromTheVisionFlag() {
        let provider = CloudProvider(
            id: "testprov", displayName: "Test", openAIBaseURL: URL(string: "https://example.test/v1")!
        )
        let defaults = UserDefaults(suiteName: "dynamoe-cloud-view-image-\(UUID().uuidString)")!
        CloudModelRegistry.setVisionSupport(true, forModel: "m1", provider: provider, defaults: defaults)
        XCTAssertTrue(CloudModelRegistry.modelIdsWithVisionSupport(for: provider, defaults: defaults).contains("m1"))
        XCTAssertFalse(
            CloudModelRegistry.modelIdsNeedingToolImageFollowUp(for: provider, defaults: defaults).contains("m1"),
            "a vision mark says nothing about the tool-message shape"
        )
    }

    /// Re-pointing a provider at another base URL must not inherit a follow-up
    /// registration learned from the old endpoint.
    func testClearEndpointStateDropsTheToolImageFollowUpFlag() {
        let provider = CloudProvider(
            id: "testprov", displayName: "Test", openAIBaseURL: URL(string: "https://example.test/v1")!
        )
        let defaults = UserDefaults(suiteName: "dynamoe-cloud-view-image-\(UUID().uuidString)")!
        CloudModelRegistry.setToolImageFollowUp(true, forModel: "m1", provider: provider, defaults: defaults)
        XCTAssertTrue(CloudModelRegistry.modelIdsNeedingToolImageFollowUp(for: provider, defaults: defaults).contains("m1"))
        CloudModelRegistry.clearEndpointState(for: provider, defaults: defaults)
        XCTAssertTrue(
            CloudModelRegistry.modelIdsNeedingToolImageFollowUp(for: provider, defaults: defaults).isEmpty,
            "a different endpoint must not inherit the old one's follow-up shape"
        )
        XCTAssertEqual(
            CloudModelRegistry.toolImageDelivery(forModel: "m1", provider: provider, defaults: defaults),
            .toolMessageParts
        )
    }

    /// Removing one model drops its follow-up registration without disturbing
    /// its neighbours.
    func testRemoveRegisteredModelDropsItsToolImageFollowUpFlag() {
        let provider = CloudProvider(
            id: "testprov", displayName: "Test", openAIBaseURL: URL(string: "https://example.test/v1")!
        )
        let defaults = UserDefaults(suiteName: "dynamoe-cloud-view-image-\(UUID().uuidString)")!
        CloudModelRegistry.setToolImageFollowUp(true, forModel: "m1", provider: provider, defaults: defaults)
        CloudModelRegistry.setToolImageFollowUp(true, forModel: "m2", provider: provider, defaults: defaults)
        CloudModelRegistry.removeRegisteredModel("m1", for: provider, defaults: defaults)
        let remaining = CloudModelRegistry.modelIdsNeedingToolImageFollowUp(for: provider, defaults: defaults)
        XCTAssertFalse(remaining.contains("m1"))
        XCTAssertTrue(remaining.contains("m2"), "the flag is per model")
    }
}
