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
//  Mixed: most cases are pure logic (no checkpoint, no GPU), but the
//  published-checkpoint cases need the snapshot (their skip predicates check it
//  is complete) and the tower-timing case is opt-in
//  (/tmp/dynamoe_nemochonk_vision_measure).
//

import XCTest
import Metal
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

    /// `place` refuses a span whose range does not match its grid's span (it used to
    /// drop leftover rows silently) and a negative image token id; `validate`
    /// reports a negative prompt token without trapping.
    func testPlaceRefusesASpanThatDoesNotMatchItsGrid() throws {
        let grid = try NemoChonkVisionPixels.grid(width: 56, height: 56)
        let rows: [[Float]] = (0..<4).map { _ in [0] }
        let embeddings = [[Float]](repeating: [0], count: 8)
        // The grid's span is 6 positions; a 5-position range would drop a row.
        let short = NemoChonkVisionSpan(grid: grid, range: 0..<5, rows: rows)
        XCTAssertThrowsError(try NemoChonkVisionPrompt.place(
            embeddings: embeddings, spans: [short], imageTokenID: imageToken
        )) { error in
            guard case NemoChonkVisionError.spanLengthMismatch = error else {
                return XCTFail("expected spanLengthMismatch, got \(error)")
            }
        }
        let valid = NemoChonkVisionSpan(grid: grid, range: 0..<6, rows: rows)
        XCTAssertThrowsError(try NemoChonkVisionPrompt.place(
            embeddings: embeddings, spans: [valid], imageTokenID: -1
        )) { error in
            XCTAssertEqual(error as? NemoChonkVisionError, .invalidImageTokenID(-1))
        }
        XCTAssertNoThrow(try NemoChonkVisionPrompt.place(
            embeddings: embeddings, spans: [valid], imageTokenID: imageToken
        ))
        XCTAssertThrowsError(try NemoChonkVisionPrompt.validate(
            promptTokenIds: [-1, 10, 10, 12, 10, 10, 13],
            spans: [valid], grids: [grid],
            imageTokenID: imageToken, breakTokenID: breakToken, endTokenID: endToken
        )) { error in
            guard case NemoChonkVisionError.spanTokenMismatch = error else {
                return XCTFail("expected spanTokenMismatch, got \(error)")
            }
        }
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

    // MARK: The batched tower primitives

    /// `linearBatched` (the GEMM the tower now runs) is the same product as
    /// the scalar `matvec` definition it replaced.
    func testTheBatchedLinearMatchesTheScalarMatvec() throws {
        let rows = 3, columns = 5, tokens = 4
        let weight = (0..<(rows * columns)).map { Float($0) * 0.125 - 0.5 }
        let inputs = (0..<tokens).map { token in
            (0..<columns).map { column in Float(token) * 0.25 + Float(column) * 0.125 }
        }
        let batched = try NemoChonkVisionTower.linearBatched(
            inputs, weight: weight, rows: rows, columns: columns
        )
        XCTAssertEqual(batched.count, tokens)
        for token in 0..<tokens {
            let scalar = NemoChonkMath.matvec(
                weight, inputs[token], rows: rows, columns: columns
            )
            XCTAssertEqual(batched[token].count, rows)
            for row in 0..<rows {
                XCTAssertEqual(batched[token][row], scalar[row], accuracy: 1e-5)
            }
        }
    }

    /// The tiled GEMM attention is the same as the scalar definition over a
    /// block of queries, including a head count above one.
    func testTheBatchedAttentionMatchesTheScalarDefinition() throws {
        let tokens = 7, heads = 2, headDim = 4
        let hidden = heads * headDim
        func rows(_ seed: Int) -> [[Float]] {
            (0..<tokens).map { token in
                (0..<hidden).map { column in
                    Float(sin(Double(token * 31 + column * 17 + seed))) * 0.5
                }
            }
        }
        let q = rows(1), k = rows(2), v = rows(3)
        let scale = 1 / sqrtf(Float(headDim))
        let batched = try NemoChonkVisionTower.attentionBatched(
            q: q, k: k, v: v, heads: heads, headDim: headDim, scale: scale
        )
        let scalar = NemoChonkVisionTower.attentionScalar(
            q: q, k: k, v: v, heads: heads, headDim: headDim, scale: scale
        )
        for token in 0..<tokens {
            for column in 0..<hidden {
                XCTAssertEqual(
                    batched[token][column], scalar[token][column], accuracy: 1e-5,
                    "token \(token) column \(column)"
                )
            }
        }
    }

    // MARK: The tower itself

    /// The tower end to end on a tiny synthetic checkpoint: 128-wide hidden, one
    /// head of 128, one layer, a 2x2 token grid (4x4 patches). The vision tower
    /// had no unit test at all -- only the opt-in real-checkpoint gates ran it.
    ///
    /// Also pins the shape validation: a mis-shaped weight is refused by name
    /// before any BLAS call, which is what replaces the out-of-bounds read a
    /// malformed vision shard used to reach.
    func testTheTinyTowerRunsAndRefusesAWrongShapedWeight() throws {
        let (tower, source) = try tinyTower()
        let grid = NemoChonkVisionGrid(tokenRows: 2, tokenColumns: 2)
        let patches = [[Float]](
            repeating: [Float](repeating: 0.1, count: 3 * 14 * 14),
            count: grid.patchRows * grid.patchColumns
        )
        let rows = try tower.encode(patches: patches, grid: grid)
        XCTAssertEqual(rows.count, 4, "2x2 token grid = 4 merged rows")
        XCTAssertEqual(rows.first?.count, 128)
        XCTAssertTrue(rows.allSatisfy { row in row.allSatisfy(\.isFinite) })
        XCTAssertTrue(rows.contains { row in row.contains { $0 != 0 } }, "the tower must compute")

        // A mis-shaped weight: the tower must refuse it rather than slice a
        // wrong width out of its flat array.
        source.shapes["vision_encoder.transformer.layers.0.attention.wq.weight"] = [128, 127]
        XCTAssertThrowsError(try tower.encode(patches: patches, grid: grid)) { error in
            guard case NemoChonkForwardError.shapeMismatch(let detail) = error else {
                XCTFail("expected shapeMismatch, got \(error)")
                return
            }
            XCTAssertTrue(detail.contains("attention.wq.weight"), detail)
        }

        // A crafted oversized grid is refused before the patch count multiply.
        let huge = NemoChonkVisionGrid(tokenRows: 56, tokenColumns: 1)
        XCTAssertThrowsError(try tower.encode(patches: patches, grid: huge)) { error in
            XCTAssertEqual(
                error as? NemoChonkVisionError,
                .gridTooLarge(rows: 56, columns: 1)
            )
        }
    }

    /// The tower end to end against a scalar transcription of the reference
    /// (one `matvec` per projection, scalar attention, BF16 rounding at every
    /// boundary the reference rounds). The batched/batched-attention primitives
    /// are tested separately; this case is the one that can see a rounding step
    /// dropped from the assembly itself (the review at `357b00d` found `v` no
    /// longer rounded to BF16 after the BLAS rewrite, and nothing compared the
    /// composed tower numerically).
    func testTheTinyTowerMatchesTheScalarReference() throws {
        let (tower, source) = try tinyTower()
        let grid = NemoChonkVisionGrid(tokenRows: 2, tokenColumns: 2)
        let patchColumns = 3 * 14 * 14
        let patches = (0..<(grid.patchRows * grid.patchColumns)).map { patch in
            (0..<patchColumns).map { column in
                Float(sin(Double(patch * 131 + column) * 0.11)) * 0.1
            }
        }
        let batched = try tower.encode(patches: patches, grid: grid)
        let scalar = try scalarTinyTower(source: source, tower: tower, patches: patches, grid: grid)
        XCTAssertEqual(batched.count, scalar.count)
        var worst: Float = 0
        for n in 0..<scalar.count {
            XCTAssertEqual(batched[n].count, scalar[n].count)
            for i in 0..<scalar[n].count {
                let difference = abs(batched[n][i] - scalar[n][i])
                if difference.isNaN {
                    XCTFail("tower output \(n)[\(i)] is NaN (batched \(batched[n][i]), scalar \(scalar[n][i]))")
                    return
                }
                worst = max(worst, difference)
            }
        }
        XCTAssertLessThanOrEqual(worst, 1e-3, "worst |batched - scalar| = \(worst)")
    }

    /// A scalar transcription of `NemoChonkVisionTower.encode` over the tiny
    /// tower's weight source: `matvec` per projection, scalar attention, and
    /// an explicit `roundToBF16` at every rounding point the reference has.
    private func scalarTinyTower(
        source: TinyVisionWeightSource,
        tower: NemoChonkVisionTower,
        patches: [[Float]],
        grid: NemoChonkVisionGrid
    ) throws -> [[Float]] {
        let config = tower.config
        let hidden = config.hiddenSize
        let heads = config.numAttentionHeads
        let headDim = hidden / heads
        let intermediate = config.intermediateSize
        let patchCount = grid.patchRows * grid.patchColumns
        let patchColumns = config.numChannels * config.patchSize * config.patchSize
        func vector(_ name: String) -> [Float] { source.values[name] ?? [] }
        func matrix(_ name: String) -> [Float] { source.values[name] ?? [] }
        func bf16(_ value: Float) -> Float { NemoChonkElement.roundToBF16(value) }
        func linear(_ inputs: [[Float]], _ weight: [Float], rows: Int, columns: Int) -> [[Float]] {
            inputs.map { NemoChonkMath.matvec(weight, $0, rows: rows, columns: columns) }
        }
        let eps = tower.textNormEps

        let patchWeight = matrix("vision_encoder.patch_conv.weight")
        var x = linear(patches, patchWeight, rows: hidden, columns: patchColumns)
            .map { row in row.map(bf16) }
        let lnPre = vector("vision_encoder.ln_pre.weight")
        for n in 0..<patchCount {
            x[n] = NemoChonkVisionTower.rmsNormVariantB(x[n], weight: lnPre, eps: eps)
        }
        let freqs = NemoChonkVisionTower.ropeFrequencies()
        var ropeTable: [(cos: [Float], sin: [Float])] = []
        for r in 0..<grid.patchRows {
            for q in 0..<grid.patchColumns {
                ropeTable.append(NemoChonkVisionTower.rope(row: r, column: q, freqs: freqs))
            }
        }
        for layer in 0..<config.numHiddenLayers {
            let prefix = "vision_encoder.transformer.layers.\(layer)"
            let attentionNorm = vector("\(prefix).attention_norm.weight")
            let ffnNorm = vector("\(prefix).ffn_norm.weight")
            let wq = matrix("\(prefix).attention.wq.weight")
            let wk = matrix("\(prefix).attention.wk.weight")
            let wv = matrix("\(prefix).attention.wv.weight")
            let wo = matrix("\(prefix).attention.wo.weight")
            let w1 = matrix("\(prefix).feed_forward.w1.weight")
            let w3 = matrix("\(prefix).feed_forward.w3.weight")
            let w2 = matrix("\(prefix).feed_forward.w2.weight")

            let a = x.map { NemoChonkVisionTower.rmsNormVariantB($0, weight: attentionNorm, eps: eps) }
            var q = linear(a, wq, rows: hidden, columns: hidden)
            var k = linear(a, wk, rows: hidden, columns: hidden)
            var v = linear(a, wv, rows: hidden, columns: hidden)
            for n in 0..<patchCount {
                for i in 0..<hidden {
                    q[n][i] = bf16(q[n][i])
                    k[n][i] = bf16(k[n][i])
                    v[n][i] = bf16(v[n][i])
                }
                for h in 0..<heads {
                    let base = h * headDim
                    var qh = Array(q[n][base..<(base + headDim)])
                    var kh = Array(k[n][base..<(base + headDim)])
                    NemoChonkVisionTower.applyRope(
                        &qh, cosines: ropeTable[n].cos, sines: ropeTable[n].sin
                    )
                    NemoChonkVisionTower.applyRope(
                        &kh, cosines: ropeTable[n].cos, sines: ropeTable[n].sin
                    )
                    for i in 0..<headDim {
                        q[n][base + i] = qh[i]
                        k[n][base + i] = kh[i]
                    }
                }
            }
            let scale = 1 / sqrtf(Float(headDim))
            let attention = NemoChonkVisionTower.attentionScalar(
                q: q, k: k, v: v, heads: heads, headDim: headDim, scale: scale
            )
            let outRows = linear(attention, wo, rows: hidden, columns: hidden)
            for n in 0..<patchCount {
                for i in 0..<hidden {
                    x[n][i] = bf16(x[n][i] + bf16(outRows[n][i]))
                }
            }
            let f = x.map { NemoChonkVisionTower.rmsNormVariantB($0, weight: ffnNorm, eps: eps) }
            let gateRows = linear(f, w1, rows: intermediate, columns: hidden)
            let upRows = linear(f, w3, rows: intermediate, columns: hidden)
            var mixed = [[Float]](
                repeating: [Float](repeating: 0, count: intermediate), count: patchCount
            )
            for n in 0..<patchCount {
                for i in 0..<intermediate {
                    let g = bf16(gateRows[n][i])
                    let u = bf16(upRows[n][i])
                    let s = bf16(g / (1 + expf(-g)))
                    mixed[n][i] = bf16(s * u)
                }
            }
            let outRow = linear(mixed, w2, rows: hidden, columns: intermediate)
            for n in 0..<patchCount {
                for i in 0..<hidden {
                    x[n][i] = bf16(x[n][i] + bf16(outRow[n][i]))
                }
            }
        }
        let preNorm = vector("pre_mm_projector_norm.weight")
        for n in 0..<patchCount {
            x[n] = NemoChonkVisionTower.rmsNormVariantB(x[n], weight: preNorm, eps: eps)
        }
        let mergeWeight = matrix("patch_merger.merging_layer.weight")
        let merged = grid.tokenRows * grid.tokenColumns
        var mergeInputs = [[Float]](
            repeating: [Float](repeating: 0, count: hidden * 4), count: merged
        )
        for I in 0..<grid.tokenRows {
            for J in 0..<grid.tokenColumns {
                let index = I * grid.tokenColumns + J
                for di in 0..<2 {
                    for dj in 0..<2 {
                        let patch = (2 * I + di) * grid.patchColumns + (2 * J + dj)
                        for d in 0..<hidden {
                            mergeInputs[index][d * 4 + di * 2 + dj] = x[patch][d]
                        }
                    }
                }
            }
        }
        let y = linear(mergeInputs, mergeWeight, rows: hidden, columns: hidden * 4)
            .map { row in row.map(bf16) }
        let wIn = matrix("vision_language_adapter.w_in.weight")
        let wOut = matrix("vision_language_adapter.w_out.weight")
        let adapterWidth = (source.shapes["vision_language_adapter.w_in.weight"] ?? [hidden])[0]
        let textWidth = (source.shapes["vision_language_adapter.w_out.weight"] ?? [hidden])[0]
        let t = linear(y, wIn, rows: adapterWidth, columns: hidden)
        let g = t.map { row in row.map { bf16(NemoChonkVisionTower.geluTanh($0)) } }
        let e = linear(g, wOut, rows: textWidth, columns: adapterWidth)
        return e.map { row in row.map(bf16) }
    }

    /// The catalog validates the vision tower's shapes, dtypes and byte
    /// lengths. `NemoChonkPreflight.visionTowerIsPresent` only checks names, so
    /// a mis-shaped or wrong-dtype vision tensor used to pass `validate` and
    /// reach `cblas_sgemv` out of bounds.
    func testTheCatalogValidatesVisionShapesDTypesAndBytes() throws {
        let json = """
        {
          "dim": 64, "n_layers": 2, "head_dim": 16, "hidden_dim": 128,
          "n_heads": 2, "n_kv_heads": 1, "vocab_size": 128,
          "max_position_embeddings": 256, "rope_theta": 10000.0, "norm_eps": 1e-5,
          "nope": "nope", "ffn_type": "squared_relu",
          "hybrid_layer_pattern": "M*",
          "dsa": {"topk": 4, "n_heads": 2, "head_dim": 8},
          "moe": {"num_experts": 4, "num_experts_per_tok": 2,
                  "num_shared_experts": 1,
                  "expert_hidden_dim": 32, "expert_latent_dim": 32},
          "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 8,
                  "v_head_dim": 4, "conv_kernel_size": 4, "num_householder": 2},
          "residual": {"wide_residual": {"num_residuals": 3}},
          "quantization": {},
          "vision_encoder": {
            "image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
            "intermediate_size": 6144, "num_hidden_layers": 30,
            "num_attention_heads": 16, "mm_projector_id": "patch_merge",
            "spatial_merge_size": 2, "hidden_size": 2048, "num_channels": 3,
            "image_size": 1540, "max_image_size": 1540, "patch_size": 14,
            "rope_theta": 10000.0, "add_pre_mm_projector_layer_norm": true,
            "adapter_bias": false, "projector_gelu_tanh_approximate": true
          }
        }
        """
        let config = try NemoChonkConfig.decode(jsonData: Data(json.utf8))
        let required = NemoChonkWeightCatalog.requiredVisionTensors(config: config)
        XCTAssertEqual(required.count, 276)
        func ref(
            _ name: String, _ shape: [Int], dtype: String = "BF16",
            byteLength: UInt64? = nil
        ) -> NemoChonkTensorRef {
            let elements = shape.reduce(1, *)
            let width = dtype == "F32" ? 4 : 2
            return NemoChonkTensorRef(
                name: name, shardIndex: 0, byteOffset: 0,
                byteLength: byteLength ?? UInt64(elements * width),
                dtype: dtype, shape: shape
            )
        }
        let good = NemoChonkWeightCatalog(mainFile: required.map { ref($0.name, $0.shape) })
        XCTAssertEqual(good.visionProblems(config: config), [])

        let wqName = "vision_encoder.transformer.layers.0.attention.wq.weight"
        let index = try XCTUnwrap(required.firstIndex { $0.name == wqName })

        var wrongShape = required.map { ref($0.name, $0.shape) }
        wrongShape[index] = ref(wqName, [2048, 1024])
        let shapeProblems = NemoChonkWeightCatalog(mainFile: wrongShape)
            .visionProblems(config: config)
        XCTAssertTrue(
            shapeProblems.contains {
                $0.contains("\(wqName) is [2048, 1024], expected [2048, 2048]")
            },
            "\(shapeProblems)"
        )

        var wrongType = required.map { ref($0.name, $0.shape) }
        wrongType[index] = ref(wqName, [2048, 2048], dtype: "F32")
        let typeProblems = NemoChonkWeightCatalog(mainFile: wrongType)
            .visionProblems(config: config)
        XCTAssertTrue(typeProblems.contains { $0.contains("expected BF16") }, "\(typeProblems)")

        var missing = required.map { ref($0.name, $0.shape) }
        missing.remove(at: index)
        let missingProblems = NemoChonkWeightCatalog(mainFile: missing)
            .visionProblems(config: config)
        XCTAssertTrue(
            missingProblems.contains { $0.contains("missing \(wqName)") }, "\(missingProblems)"
        )

        var short = required.map { ref($0.name, $0.shape) }
        short[index] = ref(wqName, [2048, 2048], byteLength: 2)
        let byteProblems = NemoChonkWeightCatalog(mainFile: short)
            .visionProblems(config: config)
        XCTAssertTrue(byteProblems.contains { $0.contains("declares 2") }, "\(byteProblems)")
    }

    /// A tiny but complete tower and its weight source.
    private func tinyTower() throws -> (NemoChonkVisionTower, TinyVisionWeightSource) {
        let hidden = 128, intermediate = 8, textWidth = 128
        let config = NemoChonkVisionConfig(
            imageTokenID: 10, imageBreakTokenID: 12, imageEndTokenID: 13,
            intermediateSize: intermediate, numHiddenLayers: 1, numAttentionHeads: 1,
            mmProjectorID: "patch_merge", spatialMergeSize: 2, hiddenSize: hidden,
            numChannels: 3, imageSize: 1540, maxImageSize: 1540, patchSize: 14,
            ropeTheta: 10000, addPreMMProjectorLayerNorm: true, adapterBias: false,
            projectorGeluTanhApproximate: true
        )
        let source = TinyVisionWeightSource()
        func fill(_ name: String, _ shape: [Int], scale: Float = 0.05, offset: Int = 0) {
            let count = shape.reduce(1, *)
            source.shapes[name] = shape
            source.values[name] = (0..<count).map { index in
                Float(sin(Double(index + offset) * 0.37)) * scale
            }
        }
        fill("vision_encoder.patch_conv.weight", [hidden, 3, 14, 14], scale: 0.01)
        fill("vision_encoder.ln_pre.weight", [hidden], scale: 0.1, offset: 1)
        let prefix = "vision_encoder.transformer.layers.0"
        fill("\(prefix).attention_norm.weight", [hidden], scale: 0.1, offset: 2)
        fill("\(prefix).ffn_norm.weight", [hidden], scale: 0.1, offset: 3)
        for (name, shape) in [
            ("attention.wq.weight", [hidden, hidden]),
            ("attention.wk.weight", [hidden, hidden]),
            ("attention.wv.weight", [hidden, hidden]),
            ("attention.wo.weight", [hidden, hidden]),
            ("feed_forward.w1.weight", [intermediate, hidden]),
            ("feed_forward.w3.weight", [intermediate, hidden]),
            ("feed_forward.w2.weight", [hidden, intermediate]),
        ] {
            fill("\(prefix).\(name)", shape, scale: 0.02, offset: 4)
        }
        fill("pre_mm_projector_norm.weight", [hidden], scale: 0.1, offset: 5)
        fill("patch_merger.merging_layer.weight", [hidden, hidden * 4], scale: 0.01, offset: 6)
        fill("vision_language_adapter.w_in.weight", [textWidth, hidden], scale: 0.02, offset: 7)
        fill("vision_language_adapter.w_out.weight", [textWidth, textWidth], scale: 0.02, offset: 8)
        let tower = NemoChonkVisionTower(config: config, weights: source, textNormEps: 1e-5)
        return (tower, source)
    }

    // MARK: The published tower's cost

    /// The cost model prices the grid rule's output and its range, and a
    /// malformed image has no estimate.
    func testTheVisionCostModelPricesTheGridAndBounds() throws {
        let estimate = try XCTUnwrap(NemoChonkVisionPricing.estimate(width: 56, height: 56))
        XCTAssertEqual(estimate.columns, 2)
        XCTAssertEqual(estimate.rows, 2)
        XCTAssertEqual(estimate.patchTokens, 16)
        XCTAssertEqual(estimate.spanPositions, 6)
        let bounds = NemoChonkVisionPricing.bounds()
        XCTAssertEqual(bounds.minPatchTokens, 4)
        XCTAssertEqual(bounds.maxPatchTokens, 110 * 110)
        XCTAssertEqual(bounds.minSpanPositions, 2)
        XCTAssertEqual(bounds.maxSpanPositions, 55 * 56)
        XCTAssertLessThan(bounds.minSeconds, estimate.seconds)
        XCTAssertLessThan(estimate.seconds, bounds.maxSeconds)
        XCTAssertNil(NemoChonkVisionPricing.estimate(width: 0, height: 10))
        let medium = try XCTUnwrap(NemoChonkVisionPricing.estimate(width: 512, height: 512))
        XCTAssertGreaterThan(medium.seconds, estimate.seconds)
    }

    /// `ModelConfig.visionCostEstimate` / `visionCostBounds` answer for a
    /// Mistral 5 Nano snapshot too, not only for DeepSeek V4.1's `config.json`.
    /// The vision tower's tensor names in the index are what `supportsVision`
    /// checks, so a temp snapshot with `params.json` plus the index is enough
    /// (no weights are read).
    func testTheModelConfigVisionCostAnswersForNemoChonk() throws {
        let snapshot = try publishedSnapshot()
        let params = try Data(contentsOf: snapshot.appendingPathComponent("params.json"))
        let config = try NemoChonkConfig.decode(jsonData: params)
        let required = NemoChonkWeightCatalog.requiredVisionTensors(config: config)
        XCTAssertEqual(required.count, 276)

        func makeSnapshot(withVision: Bool) throws -> URL {
            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("NemoChonkVisionCost-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true
            )
            addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
            try params.write(to: directory.appendingPathComponent("params.json"))
            var weightMap: [String: String] = [:]
            if withVision {
                for entry in required { weightMap[entry.name] = "model.safetensors" }
                // The probe requires the named shard file to exist, not only
                // the index entry.
                try Data().write(to: directory.appendingPathComponent("model.safetensors"))
            }
            try JSONSerialization.data(withJSONObject: ["weight_map": weightMap])
                .write(to: directory.appendingPathComponent("model.safetensors.index.json"))
            return directory
        }

        let withTower = try makeSnapshot(withVision: true)
        XCTAssertTrue(ModelConfig.supportsVision(modelPath: withTower.path))
        let estimate = try XCTUnwrap(
            ModelConfig.visionCostEstimate(modelPath: withTower.path, width: 56, height: 56)
        )
        XCTAssertEqual(estimate.patchTokens, 16)
        let bounds = try XCTUnwrap(ModelConfig.visionCostBounds(modelPath: withTower.path))
        XCTAssertEqual(bounds.maxPatchTokens, 110 * 110)

        let withoutTower = try makeSnapshot(withVision: false)
        XCTAssertFalse(ModelConfig.supportsVision(modelPath: withoutTower.path))
        XCTAssertNil(
            ModelConfig.visionCostEstimate(modelPath: withoutTower.path, width: 56, height: 56)
        )
        XCTAssertNil(ModelConfig.visionCostBounds(modelPath: withoutTower.path))
    }

    /// OPT-IN: times the host vision tower on the published weights at a few
    /// grid sizes, so the composer's estimate has a measured cost model.
    /// Touch `/tmp/dynamoe_nemochonk_vision_measure` to run it.
    func testWhatTheVisionTowerCostsOnThePublishedCheckpoint() throws {
        guard FileManager.default.fileExists(atPath: "/tmp/dynamoe_nemochonk_vision_measure") else {
            throw XCTSkip("opt-in: touch /tmp/dynamoe_nemochonk_vision_measure")
        }
        let directory = try publishedSnapshot()
        let engine = try DynaMoeEngine(filePath: directory.path)
        defer { withExtendedLifetime(engine) {} }
        let summary = try engine.getSummary()
        let config = try NemoChonkConfig.decode(
            contentsOf: directory.appendingPathComponent("params.json")
        )
        let vision = try XCTUnwrap(config.vision)
        let catalog = NemoChonkWeightCatalog(metadata: summary.tensors)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let segmented = try InferenceEngine.segmentShardsForMetal(
            summary, maxBufferLength: UInt64(device.maxBufferLength)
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
        let source = NemoChonkSnapshotWeights(
            config: config, catalog: catalog, shardBuffers: buffers
        )
        let tower = NemoChonkVisionTower(
            config: vision, weights: source, textNormEps: config.normEps
        )
        for (width, height) in [(28, 28), (56, 56), (112, 112), (512, 512), (1024, 768)] {
            let grid = try NemoChonkVisionPixels.grid(width: width, height: height)
            let patchCount = grid.patchRows * grid.patchColumns
            let patches = [[Float]](
                repeating: [Float](repeating: 0.1, count: 3 * 14 * 14),
                count: patchCount
            )
            let started = CFAbsoluteTimeGetCurrent()
            let rows = try tower.encode(patches: patches, grid: grid)
            let seconds = CFAbsoluteTimeGetCurrent() - started
            print(
                String(
                    format: "🔎 [nemochonk vision] %dx%d: %d patches, %d rows, %.3f s",
                    width, height, patchCount, rows.count, seconds
                )
            )
            XCTAssertEqual(rows.count, grid.tokenRows * grid.tokenColumns)
            XCTAssertEqual(rows.first?.count, config.dim)
        }
    }

    private func publishedSnapshot() throws -> URL {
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
}

/// A minimal in-memory weight source for the tiny vision tower test.
private nonisolated final class TinyVisionWeightSource: NemoChonkWeightSource {
    var values: [String: [Float]] = [:]
    var shapes: [String: [Int]] = [:]

    func vector(_ name: String) throws -> [Float] {
        guard let value = values[name] else {
            throw NemoChonkForwardError.missingWeight(name)
        }
        return value
    }

    func matrix(_ name: String) throws -> [Float] {
        guard let value = values[name] else {
            throw NemoChonkForwardError.missingWeight(name)
        }
        return value
    }

    func shape(_ name: String) throws -> [Int] {
        guard let shape = shapes[name] else {
            throw NemoChonkForwardError.missingWeight(name)
        }
        return shape
    }

    func expertMatrix(_ name: String) throws -> [Float] {
        throw NemoChonkForwardError.missingWeight(name)
    }

    func logits(_ hidden: [Float]) throws -> [Float] {
        hidden
    }

    func embeddingRow(_ token: Int) throws -> [Float] {
        throw NemoChonkForwardError.missingWeight("embedding")
    }
}
