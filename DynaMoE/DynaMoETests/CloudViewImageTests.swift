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

    func testAnUnsupportedModelGetsNoToolImageParts() throws {
        let record = record(attachments: [ref()])
        let assembled = CloudMessageAssembler.assemble(
            from: [assistantWith(record)],
            imagesSupported: false,
            toolImageDataURLs: [record.id: ["data:image/png;base64,AAAA"]]
        )
        let toolMessage = try XCTUnwrap(assembled.first(where: { $0.role == "tool" }))
        XCTAssertNil(toolMessage.imageParts)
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

    func testTheGateIsOpenWhenTheCloudModelIsVisionCapable() {
        // No local tower is loaded in the test process, so the cloud flag is the
        // only ground that can open the gate.
        XCTAssertNotNil(AgentHarness.toolUnavailableReason("view_image"))
        let reason = AgentHarness.$executingCloudVisionCapable.withValue(true) {
            AgentHarness.toolUnavailableReason("view_image")
        }
        XCTAssertNil(reason)
    }

    func testTheGateNamesBothGroundsWhenClosed() {
        let reason = AgentHarness.toolUnavailableReason("view_image")
        XCTAssertTrue(reason?.contains("vision") == true)
        XCTAssertTrue(reason?.contains("cloud") == true)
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
}
