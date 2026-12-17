//
//  ViewImageToolTests.swift
//  DynaMoETests
//
//  `view_image`: the tool that turns an image file into an attachment the
//  renderer can write a placeholder for. Pure logic — no model, no tower.
//

import XCTest
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
@testable import DynaMoE

private enum ViewImageTestFactory {
    static func png(width: Int, height: Int) -> Data {
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let context = CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
            space: colorSpace, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return Data() }
        context.setFillColor(CGColor(colorSpace: colorSpace, components: [0.2, 0.4, 0.9, 1])!)
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        guard let image = context.makeImage() else { return Data() }
        let output = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(
            output as CFMutableData, UTType.png.identifier as CFString, 1, nil
        ) else { return Data() }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { return Data() }
        return output as Data
    }

    static func temporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("dynamoe-view-image-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }
}

final class ViewImageToolTests: XCTestCase {

    private func call(_ path: String) -> ParsedToolCall {
        ParsedToolCall(name: "view_image", arguments: ["path": path], rawArguments: "", rawText: "view_image")
    }

    // MARK: - Refusals

    func testMissingPathIsRefusedByName() async throws {
        let directory = try ViewImageTestFactory.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let result = try await ViewImageTool().executeProducingImages(
            arguments: ["path": directory.appendingPathComponent("nope.png").path],
            workingDirectory: directory, maxOutputLength: 4000
        )
        XCTAssertTrue(result.attachments.isEmpty)
        XCTAssertTrue(result.resultJSON.contains("not found"))
    }

    func testEmptyPathIsRefused() async throws {
        let result = try await ViewImageTool().executeProducingImages(
            arguments: [:], workingDirectory: nil, maxOutputLength: 4000
        )
        XCTAssertTrue(result.attachments.isEmpty)
        XCTAssertTrue(result.resultJSON.contains("missing 'path'"))
    }

    func testDirectoryIsRefused() async throws {
        let directory = try ViewImageTestFactory.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let result = try await ViewImageTool().executeProducingImages(
            arguments: ["path": directory.path], workingDirectory: directory, maxOutputLength: 4000
        )
        XCTAssertTrue(result.attachments.isEmpty)
        XCTAssertTrue(result.resultJSON.contains("directory"))
    }

    func testNonImageFileIsRefused() async throws {
        let directory = try ViewImageTestFactory.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let text = directory.appendingPathComponent("notes.txt")
        try "hello".write(to: text, atomically: true, encoding: .utf8)
        let result = try await ViewImageTool().executeProducingImages(
            arguments: ["path": text.path], workingDirectory: directory, maxOutputLength: 4000
        )
        XCTAssertTrue(result.attachments.isEmpty)
        XCTAssertTrue(result.resultJSON.contains("not an image"))
    }

    func testUndecodableImageIsRefused() async throws {
        let directory = try ViewImageTestFactory.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let broken = directory.appendingPathComponent("broken.png")
        try Data([0x89, 0x50, 0x4E, 0x47, 0x00, 0x01]).write(to: broken)
        let result = try await ViewImageTool().executeProducingImages(
            arguments: ["path": broken.path], workingDirectory: directory, maxOutputLength: 4000
        )
        XCTAssertTrue(result.attachments.isEmpty)
    }

    // MARK: - Success

    func testASuccessfulViewStoresAnAttachmentAndReportsItsSize() async throws {
        let directory = try ViewImageTestFactory.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let image = directory.appendingPathComponent("shot.png")
        try ViewImageTestFactory.png(width: 200, height: 100).write(to: image)

        let result = try await ViewImageTool().executeProducingImages(
            arguments: ["path": image.path], workingDirectory: directory, maxOutputLength: 4000
        )
        XCTAssertEqual(result.attachments.count, 1)
        let ref = try XCTUnwrap(result.attachments.first)
        XCTAssertEqual(ref.pixelWidth, 200)
        XCTAssertEqual(ref.pixelHeight, 100)
        XCTAssertEqual(ref.mimeType, "image/png")
        XCTAssertTrue(ImageAttachmentStore.shared.exists(ref))
        XCTAssertTrue(result.resultJSON.contains("\"status\" : \"success\""))
        XCTAssertTrue(result.resultJSON.contains("\"width\" : 200"))
        // The placeholder is the RENDERER's job: the tool's own text must not
        // carry one, or the sanitizer would neutralize it.
        XCTAssertFalse(result.resultJSON.contains(DeepSeekV41VisionMarkers.familyDefault.imagePlaceholder))
        XCTAssertFalse(result.resultJSON.contains(Inkling2PromptMarkers.familyDefault.imagePlaceholder))
        ImageAttachmentStore.shared.remove([ref])
    }

    func testARelativePathResolvesAgainstTheWorkingDirectory() async throws {
        let directory = try ViewImageTestFactory.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try ViewImageTestFactory.png(width: 40, height: 40)
            .write(to: directory.appendingPathComponent("rel.png"))
        let result = try await ViewImageTool().executeProducingImages(
            arguments: ["path": "rel.png"], workingDirectory: directory, maxOutputLength: 4000
        )
        XCTAssertEqual(result.attachments.count, 1)
        if let ref = result.attachments.first { ImageAttachmentStore.shared.remove([ref]) }
    }

    // MARK: - Availability

    func testViewImageIsUnavailableWithoutAVisionModel() {
        // No model loaded in the test process, so the gate answers with a reason.
        let reason = AgentHarness.toolUnavailableReason("view_image")
        XCTAssertNotNil(reason)
        XCTAssertTrue(reason?.contains("vision") == true)
    }

    func testViewImageIsForbiddenInARunScopedHarness() {
        XCTAssertTrue(AgentHarness.runScopedForbiddenToolNames.contains("view_image"))
    }

    func testViewImageIsAPathReadTool() {
        XCTAssertTrue(AgentHarness.pathReadToolNames.contains("view_image"))
    }

    func testViewImageIsAllowedInPlanMode() {
        XCTAssertFalse(PlanModePolicy.withholds("view_image", in: .plan))
        XCTAssertTrue(PlanModePolicy.allowedToolNames.contains("view_image"))
    }

    func testViewImageRequiresAPathArgument() {
        XCTAssertEqual(AgentHarness.requiredValueArgumentKeys["view_image"], ["path"])
    }

    // MARK: - Budget

    func testTheBudgetRefusesPastItsLimitAndDoesNotChargeARepeat() {
        var state = AgentRunGuardState()
        XCTAssertEqual(state.viewImageVerdict(digest: "aaa", budget: 2), .allowed)
        state.recordViewedImage(digest: "aaa")
        XCTAssertEqual(state.viewImageVerdict(digest: "aaa", budget: 2), .alreadyVisible)
        XCTAssertEqual(state.viewImageCount, 1, "a repeat view is not charged")
        state.recordViewedImage(digest: "bbb")
        XCTAssertEqual(state.viewImageVerdict(digest: "ccc", budget: 2), .budgetExhausted(limit: 2))
        XCTAssertEqual(state.viewImageCount, 2)
    }

    func testTheBudgetIsPerTurnNotPerSession() {
        // A fresh guard state is what `TurnStore.begin` mints for a new send, so a
        // second user message starts from zero.
        let first = AgentRunGuardState()
        var second = AgentRunGuardState()
        second.recordViewedImage(digest: "aaa")
        XCTAssertEqual(first.viewImageCount, 0)
        XCTAssertEqual(second.viewImageCount, 1)
    }

    func testAFileDigestIsStableAndContentAddressed() throws {
        let directory = try ViewImageTestFactory.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let a = directory.appendingPathComponent("a.png")
        let b = directory.appendingPathComponent("b.png")
        let bytes = ViewImageTestFactory.png(width: 20, height: 20)
        try bytes.write(to: a)
        try bytes.write(to: b)
        XCTAssertEqual(AgentHarness.fileDigest(at: a), AgentHarness.fileDigest(at: b))
        XCTAssertFalse(AgentHarness.fileDigest(at: a).isEmpty)
    }

    /// The size cap is checked BEFORE the read: a model-chosen path can name a
    /// multi-GB file with an image extension, and `ImageAttachmentPreparer`
    /// refuses anything over `maxSourceBytes` anyway. Hashing it first read the
    /// whole thing for an answer that was already "too large".
    func testAnOversizedFileIsNotHashed() throws {
        let directory = try ViewImageTestFactory.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let big = directory.appendingPathComponent("huge.png")
        // A sparse file: the size is what the cap reads, not the bytes on disk.
        FileManager.default.createFile(atPath: big.path, contents: nil)
        let handle = try FileHandle(forWritingTo: big)
        try handle.truncate(atOffset: UInt64(ImageAttachmentPreparer.maxSourceBytes) + 1)
        try handle.close()
        XCTAssertEqual(AgentHarness.fileDigest(at: big), "", "an oversized file must answer empty, not be hashed")
    }
}
