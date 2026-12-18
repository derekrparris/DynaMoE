//
//  ToolResultImagePromptTests.swift
//  DynaMoETests
//
//  A tool result that carries pictures: the mixed price/bind for a continuation
//  whose previous step called `view_image`, the prompt rendering that must agree
//  with it, and the record that persists the image. Pure logic — no tower, no GPU.
//

import XCTest
@testable import DynaMoE

final class ToolResultImagePromptTests: XCTestCase {

    private let imageTokenID = 129_264
    private let marker = UInt32(129_264)

    private func span(width: Int = 4) -> DeepSeekV41ImagePrompt.ImageSpan {
        DeepSeekV41ImagePrompt.ImageSpan(
            rows: (0..<4).map { index in
                [Float](repeating: Float(index) + 0.5, count: width)
            },
            columns: 1,
            gridRows: 1
        )
    }

    private func input(width: Int = 4, height: Int = 4, sha: String = "") -> DeepSeekV41ImageInput {
        DeepSeekV41ImageInput(
            rgb: [UInt8](repeating: 1, count: width * height * 3),
            width: width, height: height, sha256: sha
        )
    }

    private func spec() -> DeepSeekV41VisionSpec {
        DeepSeekV41VisionSpec(
            patchSize: 4, downsampleRatio: 1, minPixels: 0, maxImageTokens: 1024,
            numHiddenLayers: 1, hiddenSize: 4, numAttentionHeads: 1, intermediateSize: 4,
            imageTokenID: imageTokenID
        )
    }

    // MARK: - DeepSeek mixed price

    func testPriceMixedCountsOnlyTheNewImages() throws {
        // Prompt: text, carried span (4 markers), text, one bare placeholder.
        let carried = 1..<5
        let tokenIds: [UInt32] = [7] + Array(repeating: marker, count: 4) + [8, marker, 9]
        let price = try DeepSeekV41TurnImages.priceMixed(
            tokenIds: tokenIds,
            images: [input(), input()],
            carriedRanges: [carried],
            spec: spec()
        )
        // One new image, one placeholder: its span replaces the placeholder, so
        // the prompt grows by (spanPositions - 1).
        XCTAssertEqual(price.estimates.count, 1)
        XCTAssertEqual(price.extraPositions, 3)
        XCTAssertEqual(price.promptTokens, tokenIds.count + 3)
    }

    func testPriceMixedRefusesAPlaceholderCountMismatch() {
        let tokenIds: [UInt32] = [7] + Array(repeating: marker, count: 4) + [8, marker, marker, 9]
        XCTAssertThrowsError(try DeepSeekV41TurnImages.priceMixed(
            tokenIds: tokenIds,
            images: [input(), input()],
            carriedRanges: [1..<5],
            spec: spec()
        )) { error in
            XCTAssertEqual(error as? DeepSeekV41TurnImageError, .placeholderCountMismatch(images: 1, placeholders: 2))
        }
    }

    func testPriceMixedRefusesAPlaceholderBeforeTheCarriedRange() {
        // A placeholder BEFORE the carried span would have to be inserted in the
        // middle of an existing one.
        let tokenIds: [UInt32] = [7, marker] + Array(repeating: marker, count: 4) + [8]
        XCTAssertThrowsError(try DeepSeekV41TurnImages.priceMixed(
            tokenIds: tokenIds,
            images: [input(), input()],
            carriedRanges: [2..<6],
            spec: spec()
        ))
    }

    // MARK: - DeepSeek mixed bind

    func testBindMixedKeepsTheCarriedRowsAndExpandsTheNewPlaceholder() throws {
        let tokenIds: [UInt32] = [7] + Array(repeating: marker, count: 4) + [8, marker, 9]
        let carriedSpan = span()
        let bound = try DeepSeekV41TurnImages.bindMixed(
            tokenIds: tokenIds,
            images: [input(sha: "a"), input(sha: "b")],
            carriedRanges: [1..<5],
            carriedSpans: [carriedSpan],
            spec: spec(),
            rowWidth: 4,
            encode: { _ in self.span() }
        )
        // The carried span is not rewritten; the new placeholder expands in place.
        XCTAssertEqual(bound.tokenIds, [7] + Array(repeating: marker, count: 4) + [8] + Array(repeating: marker, count: 4) + [9])
        XCTAssertEqual(bound.spans, [1..<5, 6..<10])
        XCTAssertEqual(bound.rows.keys.sorted(), [1, 2, 3, 4, 6, 7, 8, 9])
        XCTAssertEqual(bound.rows[1]?.first, 0.5)
        XCTAssertEqual(bound.rows[6]?.first, 0.5)
    }

    func testBindMixedRefusesAStaleCarriedSpan() {
        let tokenIds: [UInt32] = [7] + Array(repeating: marker, count: 4) + [8, marker, 9]
        // A span of the wrong length for the recorded range.
        let stale = DeepSeekV41ImagePrompt.ImageSpan(
            rows: [[Float]](repeating: [0, 0, 0, 0], count: 2), columns: 1, gridRows: 1
        )
        XCTAssertThrowsError(try DeepSeekV41TurnImages.bindMixed(
            tokenIds: tokenIds,
            images: [input(), input()],
            carriedRanges: [1..<5],
            carriedSpans: [stale],
            spec: spec(),
            rowWidth: 4,
            encode: { _ in self.span() }
        ))
    }

    /// A stray marker BEFORE the carried range slips past `validateCarried(
    /// claimAll: false)` and `priceMixed` (which only counts placeholders after
    /// `lastCarriedEnd`). `bindMixed` is public and tested directly, so it must
    /// refuse on its own rather than return a prompt holding an unexpanded
    /// image token.
    func testBindMixedRefusesAStrayMarkerBeforeTheCarriedRange() {
        let tokenIds: [UInt32] = [7, marker] + Array(repeating: marker, count: 4) + [8, marker, 9]
        XCTAssertThrowsError(try DeepSeekV41TurnImages.bindMixed(
            tokenIds: tokenIds,
            images: [input(sha: "a"), input(sha: "b")],
            carriedRanges: [2..<6],
            carriedSpans: [span()],
            spec: spec(),
            rowWidth: 4,
            encode: { _ in self.span() }
        )) { error in
            guard case .carriedSpanMismatch = error as? DeepSeekV41TurnImageError else {
                return XCTFail("expected carriedSpanMismatch, got \(error)")
            }
        }
    }

    func testPriceMixedRefusesAStrayMarkerBeforeTheCarriedRange() {
        let tokenIds: [UInt32] = [7, marker] + Array(repeating: marker, count: 4) + [8, marker, 9]
        XCTAssertThrowsError(try DeepSeekV41TurnImages.priceMixed(
            tokenIds: tokenIds,
            images: [input(), input()],
            carriedRanges: [2..<6],
            spec: spec()
        ))
    }

    // MARK: - Inkling mixed place-and-expand

    private func inklingSpan(cells: Int = 1) -> Inkling2ImagePrompt.ImageSpan {
        Inkling2ImagePrompt.ImageSpan(
            rows: [[Float]](repeating: [0.5, 0.5], count: cells),
            grid: Inkling2ImageGrid(cellRows: 1, cellColumns: cells)
        )
    }

    func testPlaceAndExpandPlacesCarriedAndExpandsNew() throws {
        let inklingMarker = UInt32(200_054)
        let tokenIds: [UInt32] = [7] + Array(repeating: inklingMarker, count: 1) + [8, inklingMarker, 9]
        let plan = try Inkling2ImagePrompt.placeAndExpand(
            tokenIds: tokenIds,
            spans: [inklingSpan(), inklingSpan(cells: 2)],
            at: [1..<2],
            imageTokenID: 200_054,
            rowWidth: 2
        )
        XCTAssertEqual(plan.tokenIds, [7, inklingMarker, 8, inklingMarker, inklingMarker, 9])
        XCTAssertEqual(plan.spans, [1..<2, 3..<5])
        XCTAssertEqual(plan.rows.keys.sorted(), [1, 3, 4])
    }

    /// With no carried ranges `previousEnd` stays 0 and every marker becomes
    /// eligible — `expand` by another name. The engine only calls this when
    /// `carriedImageSpans` is non-empty, so the empty case is refused rather
    /// than silently degenerating.
    func testPlaceAndExpandRefusesEmptyRanges() {
        let inklingMarker = UInt32(200_054)
        let tokenIds: [UInt32] = [7, inklingMarker, 8]
        XCTAssertThrowsError(try Inkling2ImagePrompt.placeAndExpand(
            tokenIds: tokenIds,
            spans: [inklingSpan()],
            at: [],
            imageTokenID: 200_054,
            rowWidth: 2
        ))
    }

    func testPlaceAndExpandRefusesAMarkerOutsideEverySpan() {
        let inklingMarker = UInt32(200_054)
        // Two bare placeholders but only one new span.
        let tokenIds: [UInt32] = [7, inklingMarker, 8, inklingMarker, inklingMarker, 9]
        XCTAssertThrowsError(try Inkling2ImagePrompt.placeAndExpand(
            tokenIds: tokenIds,
            spans: [inklingSpan(), inklingSpan(cells: 2)],
            at: [1..<2],
            imageTokenID: 200_054,
            rowWidth: 2
        ))
    }

    // MARK: - Rendering

    func testDeepSeekToolResultPutsPlaceholdersBeforeThePayload() {
        let dialect = DeepSeekV41PromptDialect()
        let rendered = dialect.render(
            turns: [.init(isUser: false, text: "viewed shot.png", isToolOutput: true, imageCount: 2)],
            cleanSystem: "", thinkingEnabled: false, effort: nil
        )
        let placeholder = DeepSeekV41VisionMarkers.familyDefault.imagePlaceholder
        XCTAssertTrue(rendered.contains(placeholder + placeholder + "viewed shot.png"))
    }

    func testInklingToolResultWithGridsRendersATypedImageBlock() throws {
        let grid = Inkling2ImageGrid(cellRows: 1, cellColumns: 2)
        let rendered = try Inkling2ToolDialect.resultTurn(
            name: "view_image", payload: "viewed shot.png", grids: [grid]
        )
        XCTAssertTrue(rendered.contains(Inkling2PromptMarkers.familyDefault.contentImage))
        XCTAssertTrue(rendered.contains(Inkling2PromptMarkers.familyDefault.imagePlaceholder))
        XCTAssertTrue(rendered.contains("viewed shot.png"))
    }

    /// A grid the renderer refuses must THROW rather than fall back to a
    /// text-only result: the picture is still in the caller's `turnImages`, so
    /// a silent drop fails later as a placeholder-count mismatch that names
    /// nothing about the real cause.
    func testInklingToolResultWithAnInvalidGridThrows() {
        let invalid = Inkling2ImageGrid(cellRows: 0, cellColumns: 2)
        XCTAssertThrowsError(try Inkling2ToolDialect.resultTurn(
            name: "view_image", payload: "viewed shot.png", grids: [invalid]
        )) { error in
            XCTAssertEqual(error as? Inkling2PromptError, .invalidImageGrid(rows: 0, columns: 2))
        }
    }

    func testAToolResultWithNoImagesRendersExactlyAsBefore() {
        let dialect = DeepSeekV41PromptDialect()
        let rendered = dialect.render(
            turns: [.init(isUser: false, text: "plain", isToolOutput: true)],
            cleanSystem: "", thinkingEnabled: false, effort: nil
        )
        XCTAssertFalse(rendered.contains(DeepSeekV41VisionMarkers.familyDefault.imagePlaceholder))
    }

    /// A user attachment writes its marker into USER text, so the dialect's
    /// boundary escape must leave it intact. Escaping it inserts a BOM after
    /// `<`, splitting the added token and leaving the engine with 0
    /// placeholders for 1 image.
    func testAUserTurnsImagePlaceholderSurvivesTheRenderer() {
        let dialect = DeepSeekV41PromptDialect()
        let placeholder = DeepSeekV41VisionMarkers.familyDefault.imagePlaceholder
        let rendered = dialect.render(
            turns: [.init(isUser: true, text: placeholder + "\nwhat is this?")],
            cleanSystem: "", thinkingEnabled: false, effort: nil
        )
        XCTAssertEqual(
            rendered.components(separatedBy: placeholder).count - 1, 1,
            "the renderer must not split a user turn's attachment placeholder"
        )
    }

    /// The sanitizer tables still neutralize a literal placeholder in
    /// untrusted tool payloads, which is where hardening belongs.
    func testTheSanitizedToolPayloadCarriesNoExpandablePlaceholder() {
        let dialect = DeepSeekV41PromptDialect()
        let placeholder = DeepSeekV41VisionMarkers.familyDefault.imagePlaceholder
        let payload = AgentHarness.sanitizeToolPayload(
            "a file containing \(placeholder) inline", toolName: "file_read"
        )
        let rendered = dialect.render(
            turns: [.init(isUser: false, text: payload, isToolOutput: true)],
            cleanSystem: "", thinkingEnabled: false, effort: nil
        )
        XCTAssertFalse(rendered.contains(placeholder))
    }

    // MARK: - Hardening

    func testTheDeepSeekImagePlaceholderIsNeutralizedInAToolPayload() {
        let placeholder = DeepSeekV41VisionMarkers.familyDefault.imagePlaceholder
        let sanitized = AgentHarness.sanitizeToolPayload("a file containing \(placeholder) inline", toolName: "file_read")
        XCTAssertFalse(sanitized.contains(placeholder))
        XCTAssertTrue(sanitized.contains("[image_placeholder]"))
    }

    /// Inkling's placeholder is NOT in the narrow (local-file) pass on purpose:
    /// the literal appears in five tracked files in this repository, so
    /// neutralizing it would break a `file_edit` anchor on the family's own
    /// source. It is closed at the RENDER layer instead — `Inkling2Prompt.escaped`
    /// is what a tool payload crosses before it reaches the prompt.
    func testTheInklingImagePlaceholderIsNeutralizedAtTheRenderLayer() {
        let placeholder = Inkling2PromptMarkers.familyDefault.imagePlaceholder
        let escaped = Inkling2Prompt().escaped("a file containing \(placeholder) inline")
        XCTAssertFalse(escaped.contains(placeholder))
    }

    // MARK: - Layout dispatch

    /// The engine's price/bind dispatch for both families is this one rule.
    func testTheImageLayoutResolvesFreshCarriedAndMixed() {
        XCTAssertEqual(TurnImageLayout.resolve(imageCount: 0, carriedSpanCount: 0), .fresh)
        XCTAssertEqual(TurnImageLayout.resolve(imageCount: 2, carriedSpanCount: 0), .fresh)
        XCTAssertEqual(TurnImageLayout.resolve(imageCount: 2, carriedSpanCount: 2), .carriedOnly)
        XCTAssertEqual(TurnImageLayout.resolve(imageCount: 1, carriedSpanCount: 2), .carriedOnly)
        XCTAssertEqual(TurnImageLayout.resolve(imageCount: 3, carriedSpanCount: 2), .mixed)
    }

    // MARK: - Record persistence

    func testToolCallRecordRoundTripsItsAttachments() throws {
        let ref = ImageAttachmentRef(
            fileName: "shot.png", pixelWidth: 10, pixelHeight: 10, byteCount: 100,
            sha256: "abc", relativePath: "s/1.png", mimeType: "image/png",
            sourceDigest: "source-sha"
        )
        let record = ToolCallRecord(
            name: "view_image", arguments: ["path": "/tmp/shot.png"], status: .success,
            output: "viewed", attachments: [ref]
        )
        let data = try JSONEncoder().encode(record)
        let decoded = try JSONDecoder().decode(ToolCallRecord.self, from: data)
        XCTAssertEqual(decoded.attachments, [ref])
        XCTAssertEqual(decoded.attachments?.first?.sourceDigest, "source-sha")
    }

    func testAToolCallRecordWithoutAttachmentsStillDecodes() throws {
        let record = ToolCallRecord(name: "file_read", arguments: [:], status: .success, output: "x")
        let data = try JSONEncoder().encode(record)
        let decoded = try JSONDecoder().decode(ToolCallRecord.self, from: data)
        XCTAssertNil(decoded.attachments)
    }
}
