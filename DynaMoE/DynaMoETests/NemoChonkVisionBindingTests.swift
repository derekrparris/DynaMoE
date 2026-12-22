//
//  NemoChonkVisionBindingTests.swift
//  DynaMoE
//
//  Phase 6: the binder — pricing the expansion, binding the tower's rows to the
//  prompt's `[IMG]` positions, and the reference's own worked example.
//
//  The reference's example (d) (tokenizer.md 3.8) is a 56x56 image in a user
//  turn: the prompt is
//    `<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]`
//    `[IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]Describe this.[/INST]`
//  with ids `1, 36, ..., 37, 3, 10, 10, 12, 10, 10, 13, 159287, 1769, 1046, 4`.
//
//  Pure logic: no checkpoint, no GPU.
//

import XCTest
@testable import DynaMoE

final class NemoChonkVisionBindingTests: XCTestCase {

    private let imageToken = 10
    private let breakToken = 12
    private let endToken = 13

    /// The expansion of a 56x56 picture is the reference's own span.
    func testTheExpansionIsTheReferenceSpan() throws {
        let grid = try NemoChonkVisionPixels.grid(width: 56, height: 56)
        let prompt: [UInt32] = [1, 36, 37, 3, 10, 159287, 1769, 1046, 4]
        let expanded = try NemoChonkVisionPrompt.expand(
            promptTokenIds: prompt.map { Int($0) }, grids: [grid],
            imageTokenID: imageToken, breakTokenID: breakToken, endTokenID: endToken
        )
        XCTAssertEqual(
            expanded.tokens,
            [1, 36, 37, 3, 10, 10, 12, 10, 10, 13, 159287, 1769, 1046, 4]
        )
    }

    /// The priced length is the prompt's own minus the placeholder plus the
    /// span: 9 - 1 + 6 = 14.
    func testThePricedLengthIsTheExpandedLength() throws {
        let grid = try NemoChonkVisionPixels.grid(width: 56, height: 56)
        let prompt: [UInt32] = [1, 36, 37, 3, 10, 159287, 1769, 1046, 4]
        let priced = NemoChonkVisionBinder.pricedPromptTokens(
            promptTokenIds: prompt, grids: [grid], imageTokenID: imageToken
        )
        XCTAssertEqual(priced, 14)
    }

    /// The binder maps each `[IMG]` position to its row, in grid order, and
    /// leaves the markers alone.
    func testTheBinderMapsImagePositionsToRows() throws {
        let grid = try NemoChonkVisionPixels.grid(width: 56, height: 56)
        let prompt: [UInt32] = [1, 3, 10, 4]
        let rows: [[Float]] = (0..<4).map { index in
            [Float](repeating: Float(index), count: 8)
        }
        let binding = try NemoChonkVisionBinder.bind(
            promptTokenIds: prompt, grids: [grid], rows: [rows],
            imageTokenID: imageToken, breakTokenID: breakToken, endTokenID: endToken
        )
        XCTAssertEqual(binding.promptTokenIds, [1, 3, 10, 10, 12, 10, 10, 13, 4])
        XCTAssertEqual(binding.imageRows.count, 4, "four [IMG] positions")
        XCTAssertEqual(binding.imageRows[2]?[0], 0)
        XCTAssertEqual(binding.imageRows[3]?[0], 1)
        XCTAssertNil(binding.imageRows[4], "the break marker takes no row")
        XCTAssertEqual(binding.imageRows[5]?[0], 2)
        XCTAssertEqual(binding.imageRows[6]?[0], 3)
        XCTAssertNil(binding.imageRows[7], "the end marker takes no row")
        XCTAssertEqual(binding.spans.count, 1)
        XCTAssertEqual(binding.spans[0].range, 2..<8)
    }

    /// A row set whose count disagrees with the grid is refused.
    func testARowCountThatDisagreesWithTheGridIsRefused() throws {
        let grid = try NemoChonkVisionPixels.grid(width: 56, height: 56)
        let prompt: [UInt32] = [1, 3, 10, 4]
        XCTAssertThrowsError(try NemoChonkVisionBinder.bind(
            promptTokenIds: prompt, grids: [grid],
            rows: [[[Float]](repeating: [0], count: 3)],
            imageTokenID: imageToken, breakTokenID: breakToken, endTokenID: endToken
        ))
    }

    /// The marker strings are the checkpoint's own special tokens.
    func testTheMarkersAreTheCheckpointsSpecialTokens() {
        let markers = NemoChonkVisionMarkers.familyDefault
        XCTAssertEqual(markers.imagePlaceholder, "[IMG]")
        XCTAssertEqual(markers.imageToken, "[IMG]")
        XCTAssertEqual(markers.imageBreakToken, "[IMG_BREAK]")
        XCTAssertEqual(markers.imageEndToken, "[IMG_END]")
    }
}
