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
        let priced = try NemoChonkVisionBinder.pricedPromptTokens(
            promptTokenIds: prompt, grids: [grid], imageTokenID: imageToken
        )
        XCTAssertEqual(priced, 14)
    }

    /// A price is only meaningful when each picture replaces exactly one
    /// `[IMG]`; a stray or missing marker must be refused rather than priced.
    func testThePricedLengthRefusesAPlaceholderCountMismatch() throws {
        let grid = try NemoChonkVisionPixels.grid(width: 56, height: 56)
        let twoPlaceholders: [UInt32] = [1, 10, 10, 4]
        XCTAssertThrowsError(try NemoChonkVisionBinder.pricedPromptTokens(
            promptTokenIds: twoPlaceholders, grids: [grid], imageTokenID: imageToken
        )) { error in
            XCTAssertEqual(
                error as? NemoChonkVisionBindingError,
                .placeholderCountMismatch(placeholders: 2, images: 1)
            )
        }
        let noPlaceholder: [UInt32] = [1, 4]
        XCTAssertThrowsError(try NemoChonkVisionBinder.pricedPromptTokens(
            promptTokenIds: noPlaceholder, grids: [grid], imageTokenID: imageToken
        )) { error in
            XCTAssertEqual(
                error as? NemoChonkVisionBindingError,
                .placeholderCountMismatch(placeholders: 0, images: 1)
            )
        }
    }

    /// The row cache key is per (snapshot, digest, grid): the same digest bound
    /// at another grid is a different row set and must not collide.
    func testTheRowCacheKeyIncludesTheGrid() {
        let small = NemoChonkVisionGrid(tokenRows: 1, tokenColumns: 1)
        let large = NemoChonkVisionGrid(tokenRows: 2, tokenColumns: 2)
        let same = CompletionEngine.nemoChonkVisionRowKey(
            path: "/snap", sha256: "abc", grid: small
        )
        XCTAssertEqual(
            same,
            CompletionEngine.nemoChonkVisionRowKey(path: "/snap", sha256: "abc", grid: small)
        )
        XCTAssertNotEqual(
            same,
            CompletionEngine.nemoChonkVisionRowKey(path: "/snap", sha256: "abc", grid: large)
        )
        XCTAssertEqual(
            CompletionEngine.nemoChonkVisionRowKey(path: "/snap", sha256: "", grid: small), ""
        )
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

    /// The row cache evicts the OLDEST entry, never one this turn just
    /// encoded. The old form sorted the keys by string LENGTH (they are
    /// `snapshotPath|sha256`), so a turn with more than the limit could evict
    /// the picture it had just encoded and a carried-only continuation then
    /// hit `spanRowsUnavailable`.
    func testTheRowCacheEvictsOldestAndKeepsThisTurnsEncodes() {
        let limit = 3
        var cache: [String: [[Float]]] = [:]
        var order: [String] = []
        // Three old pictures, with keys of DIFFERENT lengths so a length sort
        // would pick a different victim than insertion order does.
        let old = ["a".padding(toLength: 40, withPad: "x", startingAt: 0),
                   "b", "c".padding(toLength: 30, withPad: "y", startingAt: 0)]
        for key in old {
            CompletionEngine.insertNemoChonkVisionRows(
                [key: [[Float]](repeating: [1], count: 1)], freshOrder: [key],
                into: &cache, order: &order, limit: limit
            )
        }
        XCTAssertEqual(Set(cache.keys), Set(old))
        // A turn that encodes two NEW pictures: the oldest old one goes, and
        // both fresh ones stay.
        let fresh = ["new-one", "new-two"]
        var freshSpans: [String: [[Float]]] = [:]
        for key in fresh { freshSpans[key] = [[Float]](repeating: [2], count: 1) }
        CompletionEngine.insertNemoChonkVisionRows(
            freshSpans, freshOrder: fresh, into: &cache, order: &order, limit: limit
        )
        XCTAssertEqual(cache.count, limit)
        for key in fresh {
            XCTAssertNotNil(cache[key], "this turn's encode was evicted: \(key)")
        }
        // Two fresh pictures into a cache of three at limit three: the two
        // OLDEST entries are the victims, and the newest old one survives.
        XCTAssertNil(cache[old[0]], "the oldest entry must be the victim")
        XCTAssertNil(cache[old[1]], "the second oldest is the next victim")
        XCTAssertNotNil(cache[old[2]], "the newest old entry survives")
        // A turn with MORE pictures than the limit evicts every non-fresh
        // entry first, then the oldest of its own encodes: the cache never
        // exceeds the limit, and what survives is the most recent pictures.
        var many: [String: [[Float]]] = [:]
        let manyKeys = (0..<5).map { "many-\($0)" }
        for key in manyKeys { many[key] = [[Float]](repeating: [3], count: 1) }
        CompletionEngine.insertNemoChonkVisionRows(
            many, freshOrder: manyKeys, into: &cache, order: &order, limit: limit
        )
        XCTAssertEqual(cache.count, limit, "the cache never exceeds the limit")
        for key in manyKeys.prefix(2) {
            XCTAssertNil(cache[key], "the oldest of a >limit turn's encodes is the victim: \(key)")
        }
        for key in manyKeys.suffix(3) {
            XCTAssertNotNil(cache[key], "the newest encodes survive: \(key)")
        }
    }

    /// The marker strings are the checkpoint's own special tokens.
    func testTheMarkersAreTheCheckpointsSpecialTokens() {
        let markers = NemoChonkVisionMarkers.familyDefault
        XCTAssertEqual(markers.imagePlaceholder, "[IMG]")
        XCTAssertEqual(markers.imageToken, "[IMG]")
        XCTAssertEqual(markers.imageBreakToken, "[IMG_BREAK]")
        XCTAssertEqual(markers.imageEndToken, "[IMG_END]")
    }

    // MARK: - The review at 569ba23: invalid grids and spans

    /// A zero or oversized grid is REFUSED by every throwing entry point, not
    /// silently dropped (the old `promptTokens` returned an empty span for one,
    /// and `gridTooLarge` compared token counts against 110 patches rather than
    /// 55 cells).
    func testAZeroOrOversizedGridIsRefusedNotDropped() throws {
        let prompt = [1, imageToken, 4]
        let badGrids = [
            NemoChonkVisionGrid(tokenRows: 0, tokenColumns: 2),
            NemoChonkVisionGrid(tokenRows: 2, tokenColumns: 0),
            NemoChonkVisionGrid(tokenRows: 56, tokenColumns: 1),
            NemoChonkVisionGrid(tokenRows: 1, tokenColumns: 56),
        ]
        for grid in badGrids {
            XCTAssertThrowsError(try NemoChonkVisionPrompt.expand(
                promptTokenIds: prompt, grids: [grid],
                imageTokenID: imageToken, breakTokenID: breakToken, endTokenID: endToken
            ), "expand accepted \(grid)")
            XCTAssertThrowsError(try NemoChonkVisionBinder.pricedPromptTokens(
                promptTokenIds: prompt.map { UInt32($0) }, grids: [grid],
                imageTokenID: imageToken
            ), "pricedPromptTokens accepted \(grid)")
            XCTAssertThrowsError(try NemoChonkVisionBinder.bind(
                promptTokenIds: prompt.map { UInt32($0) }, grids: [grid],
                rows: [[]],
                imageTokenID: imageToken, breakTokenID: breakToken, endTokenID: endToken
            ), "bind accepted \(grid)")
        }
        // A negative image token id is refused by name rather than clamped to 0.
        XCTAssertThrowsError(try NemoChonkVisionBinder.pricedPromptTokens(
            promptTokenIds: prompt.map { UInt32($0) },
            grids: [NemoChonkVisionGrid(tokenRows: 1, tokenColumns: 1)],
            imageTokenID: -1
        )) { error in
            XCTAssertEqual(error as? NemoChonkVisionError, .invalidImageTokenID(-1))
        }
    }

    /// `bind` runs the marker-outside-spans check that `validate`, `place` and
    /// `placeMixed` already ran: a stray `[IMG_BREAK]` next to the expanded
    /// placeholder must be refused.
    func testBindRefusesAMarkerOutsideItsSpan() throws {
        let grid = try NemoChonkVisionPixels.grid(width: 56, height: 56)
        let rows = [[Float]](repeating: [0], count: grid.imageTokens)
        XCTAssertThrowsError(try NemoChonkVisionBinder.bind(
            promptTokenIds: [1, UInt32(imageToken), UInt32(breakToken), 4],
            grids: [grid], rows: [rows],
            imageTokenID: imageToken, breakTokenID: breakToken, endTokenID: endToken
        )) { error in
            guard case NemoChonkVisionError.imageMarkerOutsideSpans = error else {
                return XCTFail("expected imageMarkerOutsideSpans, got \(error)")
            }
        }
    }

    /// `validate` compares `span.grid` with the supplied grid, and `place`
    /// refuses a span outside the embedding matrix instead of skipping it.
    func testValidateChecksTheSpansGridAndPlaceRefusesARangeOutsideTheMatrix() throws {
        let small = try NemoChonkVisionPixels.grid(width: 28, height: 28)
        let large = try NemoChonkVisionPixels.grid(width: 56, height: 56)
        let rows = [[Float]](repeating: [0], count: large.imageTokens)
        let span = NemoChonkVisionSpan(grid: large, range: 1..<7, rows: rows)
        let prompt = [1, 10, 10, 12, 10, 10, 13, 4]
        XCTAssertThrowsError(try NemoChonkVisionPrompt.validate(
            promptTokenIds: prompt, spans: [span], grids: [small, small],
            imageTokenID: imageToken, breakTokenID: breakToken, endTokenID: endToken
        )) { error in
            XCTAssertEqual(error as? NemoChonkVisionError, .spanCountMismatch(spans: 2, ranges: 1))
        }
        XCTAssertThrowsError(try NemoChonkVisionPrompt.validate(
            promptTokenIds: prompt, spans: [span], grids: [small],
            imageTokenID: imageToken, breakTokenID: breakToken, endTokenID: endToken
        )) { error in
            XCTAssertEqual(error as? NemoChonkVisionError, .spanGridMismatch(image: 0))
        }

        let outOfRange = NemoChonkVisionSpan(
            grid: small, range: 5..<7, rows: [[0], [0]]
        )
        XCTAssertThrowsError(try NemoChonkVisionPrompt.place(
            embeddings: [[0, 0], [0, 0]], spans: [outOfRange], imageTokenID: imageToken
        )) { error in
            guard case NemoChonkVisionError.spanRangeInvalid = error else {
                return XCTFail("expected spanRangeInvalid, got \(error)")
            }
        }
        let extraRows = NemoChonkVisionSpan(
            grid: small, range: 0..<2, rows: [[0], [0], [0]]
        )
        XCTAssertThrowsError(try NemoChonkVisionPrompt.place(
            embeddings: [[0, 0], [0, 0]], spans: [extraRows], imageTokenID: imageToken
        )) { error in
            guard case NemoChonkVisionError.spanLengthMismatch = error else {
                return XCTFail("expected spanLengthMismatch, got \(error)")
            }
        }
    }
}
