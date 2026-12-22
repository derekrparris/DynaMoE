//
//  NemoChonkVisionTests.swift
//  DynaMoE
//
//  Phase 6: the image token grid, the prompt layout, and the tower's
//  arithmetic, pinned against the reference's own table.
//
//  The grid rule is `mistral-common`'s ImageEncoder (`image.py:278-292`), and
//  the table below is the spec's section 3.6 -- six sizes whose `(wt, ht)` and
//  token counts are quoted there. A wrong rounding rule (half away from zero
//  instead of half to even) or a wrong stride (28 instead of 14) moves one of
//  these.
//
//  Pure logic: no checkpoint, no GPU.
//

import XCTest
@testable import DynaMoE

final class NemoChonkVisionTests: XCTestCase {

    private let imageToken = 10
    private let breakToken = 12
    private let endToken = 13

    // MARK: The grid rule

    /// The spec's own table (tokenizer.md 3.6): size -> (wt, ht) -> tokens.
    func testTheGridMatchesTheReferenceTable() throws {
        let cases: [(width: Int, height: Int, wt: Int, ht: Int, tokens: Int)] = [
            (1024, 768, 37, 28, 1064),
            (3000, 2000, 55, 37, 2072),
            (1540, 1540, 55, 55, 3080),
            (4000, 10, 55, 1, 56),
            (28, 28, 1, 1, 2),
            (29, 1, 2, 1, 3),
        ]
        for c in cases {
            let grid = try NemoChonkVisionPixels.grid(width: c.width, height: c.height)
            XCTAssertEqual(grid.tokenColumns, c.wt, "\(c.width)x\(c.height) wt")
            XCTAssertEqual(grid.tokenRows, c.ht, "\(c.width)x\(c.height) ht")
            XCTAssertEqual(grid.promptTokens, c.tokens, "\(c.width)x\(c.height) tokens")
        }
    }

    /// The resize target is `(28*wt, 28*ht)`, NOT the rounded source size: the
    /// rounded pair only chooses the grid.
    func testTheEncoderSizeIsTheGridsOwn() throws {
        let grid = try NemoChonkVisionPixels.grid(width: 1024, height: 768)
        XCTAssertEqual(grid.pixelWidth, 28 * 37)
        XCTAssertEqual(grid.pixelHeight, 28 * 28)
        XCTAssertEqual(grid.patchColumns, 74)
        XCTAssertEqual(grid.patchRows, 56)
    }

    /// `round` is Python's: half to even.
    func testTheRoundingIsHalfToEven() {
        XCTAssertEqual(NemoChonkVisionPixels.pythonRound(2.5), 2)
        XCTAssertEqual(NemoChonkVisionPixels.pythonRound(3.5), 4)
        XCTAssertEqual(NemoChonkVisionPixels.pythonRound(0.5), 0)
        XCTAssertEqual(NemoChonkVisionPixels.pythonRound(1.5), 2)
    }

    /// An image past 1540 on its longer side is scaled down until it fits, and
    /// the grid is counted from the scaled size.
    func testAnOversizeImageIsScaledDown() throws {
        let grid = try NemoChonkVisionPixels.grid(width: 3080, height: 3080)
        XCTAssertEqual(grid.tokenColumns, 55)
        XCTAssertEqual(grid.tokenRows, 55)
        XCTAssertEqual(grid.promptTokens, 3080)
    }

    func testAnEmptyImageIsRefused() {
        XCTAssertThrowsError(try NemoChonkVisionPixels.grid(width: 0, height: 10))
        XCTAssertThrowsError(try NemoChonkVisionPixels.grid(width: 10, height: 0))
    }

    // MARK: The prompt layout

    /// `([IMG] x wt + [IMG_BREAK]) x ht`, with the LAST token `[IMG_END]`.
    func testThePromptTokensAreTheReferenceLayout() throws {
        let grid = try NemoChonkVisionPixels.grid(width: 56, height: 56) // 2x2
        let tokens = NemoChonkVisionPixels.promptTokens(
            grid: grid, imageTokenID: imageToken, breakTokenID: breakToken, endTokenID: endToken
        )
        XCTAssertEqual(tokens, [10, 10, 12, 10, 10, 13])
        XCTAssertEqual(tokens.count, grid.promptTokens)
    }

    /// The `[IMG]` positions the tower's rows replace: every `[IMG]`, not the
    /// break or end markers.
    func testTheImagePositionsAreTheImageTokensOnly() throws {
        let grid = try NemoChonkVisionPixels.grid(width: 56, height: 56)
        let positions = NemoChonkVisionPixels.imagePositions(grid: grid, imageTokenID: imageToken)
        XCTAssertEqual(positions, [0, 1, 3, 4])
        XCTAssertEqual(positions.count, grid.imageTokens)
    }

    /// The spec's worked example (d): a 56x56 image in a user turn expands to
    /// `[IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]`.
    func testTheExpansionReplacesOnePlaceholderWithTheWholeSpan() throws {
        let grid = try NemoChonkVisionPixels.grid(width: 56, height: 56)
        let prompt = [1, 36, 37, 3, 10, 159287, 4]
        let expanded = try NemoChonkVisionPrompt.expand(
            promptTokenIds: prompt, grids: [grid],
            imageTokenID: imageToken, breakTokenID: breakToken, endTokenID: endToken
        )
        XCTAssertEqual(expanded.tokens, [1, 36, 37, 3, 10, 10, 12, 10, 10, 13, 159287, 4])
        XCTAssertEqual(expanded.ranges, [4..<10])
    }

    /// A placeholder count that disagrees with the image count is REFUSED:
    /// dropping either side silently shifts every later position.
    func testAPlaceholderCountMismatchIsRefused() throws {
        let grid = try NemoChonkVisionPixels.grid(width: 56, height: 56)
        XCTAssertThrowsError(try NemoChonkVisionPrompt.expand(
            promptTokenIds: [1, 10, 10, 4], grids: [grid],
            imageTokenID: imageToken, breakTokenID: breakToken, endTokenID: endToken
        ))
        XCTAssertThrowsError(try NemoChonkVisionPrompt.expand(
            promptTokenIds: [1, 10, 4], grids: [grid, grid],
            imageTokenID: imageToken, breakTokenID: breakToken, endTokenID: endToken
        ))
    }

    /// Two images expand in content order, each to its own grid.
    func testTwoImagesExpandInOrder() throws {
        let small = try NemoChonkVisionPixels.grid(width: 28, height: 28) // 1x1 -> [IMG][IMG_END]
        let large = try NemoChonkVisionPixels.grid(width: 56, height: 56) // 2x2
        let prompt = [1, 10, 5, 10, 4]
        let expanded = try NemoChonkVisionPrompt.expand(
            promptTokenIds: prompt, grids: [small, large],
            imageTokenID: imageToken, breakTokenID: breakToken, endTokenID: endToken
        )
        XCTAssertEqual(expanded.tokens, [1, 10, 13, 5, 10, 10, 12, 10, 10, 13, 4])
        XCTAssertEqual(expanded.ranges, [1..<3, 4..<10])
    }

    /// The tower's rows land at the `[IMG]` positions only; the markers keep
    /// their embeddings.
    func testTheRowsLandAtTheImagePositionsOnly() throws {
        let grid = try NemoChonkVisionPixels.grid(width: 56, height: 56)
        let prompt = [1, 10, 4]
        let expanded = try NemoChonkVisionPrompt.expand(
            promptTokenIds: prompt, grids: [grid],
            imageTokenID: imageToken, breakTokenID: breakToken, endTokenID: endToken
        )
        let width = 4
        let embeddings = expanded.tokens.map { token in
            [Float](repeating: Float(token), count: width)
        }
        let rows: [[Float]] = (0..<4).map { index in
            [Float](repeating: Float(100 + index), count: width)
        }
        let span = NemoChonkVisionSpan(grid: grid, range: expanded.ranges[0], rows: rows)
        let placed = try NemoChonkVisionPrompt.place(
            embeddings: embeddings, spans: [span], imageTokenID: imageToken
        )
        // Positions 1,2 are [IMG]; 3 is [IMG_BREAK]; 4,5 are [IMG]; 6 is [IMG_END].
        XCTAssertEqual(placed[1][0], 100)
        XCTAssertEqual(placed[2][0], 101)
        XCTAssertEqual(placed[3][0], Float(breakToken), "the break marker keeps its embedding")
        XCTAssertEqual(placed[4][0], 102)
        XCTAssertEqual(placed[5][0], 103)
        XCTAssertEqual(placed[6][0], Float(endToken), "the end marker keeps its embedding")
    }

    /// A recorded span whose tokens disagree with its grid is refused.
    func testASpanThatDisagreesWithItsGridIsRefused() throws {
        let grid = try NemoChonkVisionPixels.grid(width: 56, height: 56)
        let prompt = [1, 10, 10, 12, 10, 10, 13, 4]
        let span = NemoChonkVisionSpan(
            grid: grid, range: 1..<7,
            rows: [[Float]](repeating: [0], count: 4)
        )
        XCTAssertNoThrow(try NemoChonkVisionPrompt.validate(
            promptTokenIds: prompt, spans: [span], grids: [grid],
            imageTokenID: imageToken, breakTokenID: breakToken, endTokenID: endToken
        ))
        // A marker outside a span is refused.
        let withStray = [1, 10, 10, 12, 10, 10, 13, 10, 4]
        XCTAssertThrowsError(try NemoChonkVisionPrompt.validate(
            promptTokenIds: withStray, spans: [span], grids: [grid],
            imageTokenID: imageToken, breakTokenID: breakToken, endTokenID: endToken
        ))
    }

    // MARK: Pixels

    /// A solid red square normalizes to the CLIP red channel's value.
    func testASolidColourNormalizesPerChannel() throws {
        var rgb = [UInt8](repeating: 0, count: 28 * 28 * 3)
        for i in stride(from: 0, to: rgb.count, by: 3) {
            rgb[i] = 255
        }
        let image = NemoChonkVisionPixels.RGB(rgb: rgb, width: 28, height: 28)
        let patches = try NemoChonkVisionPixels.patches(from: image)
        XCTAssertEqual(patches.grid.tokenColumns, 1)
        XCTAssertEqual(patches.grid.tokenRows, 1)
        XCTAssertEqual(patches.values.count, 4, "1x1 tokens = 2x2 patches")
        // The red channel: (1 - 0.48145466) / 0.26862954 = 1.9304.
        let expectedRed = (Float(1) - 0.48145466) / 0.26862954
        XCTAssertEqual(patches.values[0][0], expectedRed, accuracy: 1e-4)
        // The green channel: (0 - 0.4578275) / 0.26130258 = -1.7521.
        let expectedGreen = (Float(0) - 0.4578275) / 0.26130258
        XCTAssertEqual(patches.values[0][196], expectedGreen, accuracy: 1e-4)
    }

    /// The patch vector is in `(c, i, j)` order: index `c*196 + i*14 + j`.
    func testThePatchOrderIsChannelMajor() throws {
        // A 28x28 image whose top-left 14x14 block is red and the rest black.
        var rgb = [UInt8](repeating: 0, count: 28 * 28 * 3)
        for y in 0..<14 {
            for x in 0..<14 {
                rgb[(y * 28 + x) * 3] = 255
            }
        }
        let image = NemoChonkVisionPixels.RGB(rgb: rgb, width: 28, height: 28)
        let patches = try NemoChonkVisionPixels.patches(from: image)
        // Patch 0 is the top-left block: its red channel is 255.
        XCTAssertGreaterThan(patches.values[0][0], 1.0)
        // Patch 1 (top-right) is black.
        XCTAssertLessThan(patches.values[1][0], -1.0)
    }

    /// A resize that is not needed is not done: a 56x56 image is already
    /// 28*2 by 28*2.
    func testAnExactGridImageIsNotResized() throws {
        let image = NemoChonkVisionPixels.RGB(
            rgb: [UInt8](repeating: 128, count: 56 * 56 * 3), width: 56, height: 56
        )
        let patches = try NemoChonkVisionPixels.patches(from: image)
        XCTAssertEqual(patches.grid.tokenColumns, 2)
        XCTAssertEqual(patches.grid.tokenRows, 2)
        XCTAssertEqual(patches.values.count, 16, "2x2 tokens = 4x4 patches")
    }

    /// An image whose size is not a multiple of 28 is resized to the grid's
    /// own `(28*wt, 28*ht)`.
    func testANonMultipleSizeIsResizedToTheGrid() throws {
        let image = NemoChonkVisionPixels.RGB(
            rgb: [UInt8](repeating: 200, count: 100 * 60 * 3), width: 100, height: 60
        )
        let patches = try NemoChonkVisionPixels.patches(from: image)
        // 100 -> wt = (100-1)/28+1 = 4; 60 -> ht = (60-1)/28+1 = 3.
        XCTAssertEqual(patches.grid.tokenColumns, 4)
        XCTAssertEqual(patches.grid.tokenRows, 3)
        XCTAssertEqual(patches.values.count, 8 * 6, "4x3 tokens = 8x6 patches")
        XCTAssertEqual(patches.values[0].count, 588)
    }

    // MARK: The tower's arithmetic

    /// The tanh GELU is the reference's formula.
    func testTheGeluIsTheTanhApproximation() {
        XCTAssertEqual(NemoChonkVisionTower.geluTanh(0), 0, accuracy: 1e-6)
        let expected = Float(0.5) * 1 * (1 + tanhf(sqrtf(2 / Float.pi) * (1 + 0.044715)))
        XCTAssertEqual(NemoChonkVisionTower.geluTanh(1), expected, accuracy: 1e-6)
    }

    /// RMSNorm Variant B rounds TWICE: `y = bf16(x * rsqrt)`, then
    /// `out = bf16(y * w)`.
    func testTheRmsNormIsVariantB() {
        let x: [Float] = [1, 2, 3, 4]
        let w: [Float] = [1, 1, 1, 1]
        let out = NemoChonkVisionTower.rmsNormVariantB(x, weight: w, eps: 1e-5)
        let sum = x.reduce(0) { $0 + $1 * $1 }
        let inv = 1 / sqrtf(sum / 4 + 1e-5)
        for i in 0..<4 {
            let y = NemoChonkElement.roundToBF16(x[i] * inv)
            XCTAssertEqual(out[i], NemoChonkElement.roundToBF16(y * w[i]))
        }
    }

    /// The RoPE table: rows use the even frequencies, columns the odd ones,
    /// and the pairs are interleaved.
    func testTheRopeTableUsesEvenFrequenciesForRows() {
        let freqs = NemoChonkVisionTower.ropeFrequencies()
        XCTAssertEqual(freqs.count, 64)
        XCTAssertEqual(freqs[0], 1.0, accuracy: 1e-6)
        let atOrigin = NemoChonkVisionTower.rope(row: 0, column: 0, freqs: freqs)
        XCTAssertEqual(atOrigin.cos[0], 1.0, accuracy: 1e-6)
        XCTAssertEqual(atOrigin.sin[0], 0.0, accuracy: 1e-6)
        // A row moves the even-frequency entries; a column moves the odd ones.
        let atRow = NemoChonkVisionTower.rope(row: 1, column: 0, freqs: freqs)
        XCTAssertNotEqual(atRow.sin[0], 0.0)
        XCTAssertEqual(atRow.sin[32], 0.0, accuracy: 1e-6)
        let atColumn = NemoChonkVisionTower.rope(row: 0, column: 1, freqs: freqs)
        XCTAssertEqual(atColumn.sin[0], 0.0, accuracy: 1e-6)
        XCTAssertNotEqual(atColumn.sin[32], 0.0)
    }
}
