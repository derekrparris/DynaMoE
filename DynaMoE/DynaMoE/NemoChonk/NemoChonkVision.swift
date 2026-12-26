//
//  NemoChonkVisionPixels.swift
//  DynaMoE
//
//  Mistral 5 Nano's image token grid, and where the picture's tokens land in
//  the prompt.
//
//  The grid is the one number the prompt, the span arithmetic and the tower
//  have to agree on. From the reference (`mistral-common`'s ImageEncoder,
//  `image.py:278-292`):
//
//      ratio = max(h / 1540, w / 1540)                       // double
//      if ratio > 1: w = max(round(w / ratio), 1); h = max(round(h / ratio), 1)
//      wt = (w - 1) / 28 + 1;  ht = (h - 1) / 28 + 1          // 28 = 14 patch x 2 merge
//      tokens = ([IMG] x wt + [IMG_BREAK]) x ht, last token [IMG_END]
//
//  Two things are easy to get wrong and both are silent:
//
//    * the resize target is `(28 * wt, 28 * ht)`, NOT the rounded `(w, h)`:
//      the rounded pair only chooses the grid, and the encoder sees
//      `2*ht x 2*wt` patches;
//    * `round` is Python's, half to even -- not Swift's `.rounded()`, which is
//      half away from zero.
//
//  The prompt layout is `([IMG] x wt + [IMG_BREAK]) x ht` with the LAST token
//  replaced by `[IMG_END]`. `[IMG_BREAK]` and `[IMG_END]` keep their token
//  embeddings; only the `[IMG]` positions are replaced by the tower's rows.
//

import Foundation

// MARK: - Errors

nonisolated public enum NemoChonkVisionError: Error, Equatable, CustomStringConvertible {
    case invalidImage(width: Int, height: Int)
    case invalidImageTokenID(Int)
    case gridTooLarge(rows: Int, columns: Int)
    case placeholderCountMismatch(placeholders: Int, images: Int)
    case spanLengthMismatch(image: Int, expected: Int, actual: Int)
    case rowWidthMismatch(image: Int, position: Int, expected: Int, actual: Int)
    case spanCountMismatch(spans: Int, ranges: Int)
    case spanRangeInvalid(image: Int, range: Range<Int>, promptTokens: Int)
    case spanRangeOutOfOrder(image: Int)
    case spanTokenMismatch(image: Int, position: Int, expected: Int, actual: UInt32)
    case imageMarkerOutsideSpans(markers: Int, covered: Int)

    public var description: String {
        switch self {
        case .invalidImage(let width, let height):
            return "an image of \(width)x\(height) has no pixels"
        case .invalidImageTokenID(let id):
            return "image token id \(id) is not a token id"
        case .gridTooLarge(let rows, let columns):
            return "an image grid of \(rows)x\(columns) cells is past the checkpoint's 110x110 patches"
        case .placeholderCountMismatch(let placeholders, let images):
            return "the prompt has \(placeholders) image placeholder(s) but \(images) image(s) were supplied"
        case .spanLengthMismatch(let image, let expected, let actual):
            return "image \(image) has \(actual) span rows where its grid needs \(expected)"
        case .rowWidthMismatch(let image, let position, let expected, let actual):
            return "image \(image) row \(position) is \(actual) wide, expected \(expected)"
        case .spanCountMismatch(let spans, let ranges):
            return "\(spans) image span(s) were supplied for \(ranges) recorded range(s)"
        case .spanRangeInvalid(let image, let range, let promptTokens):
            return "image \(image)'s recorded span \(range) is not inside a \(promptTokens)-token prompt"
        case .spanRangeOutOfOrder(let image):
            return "image \(image)'s recorded span is not after the previous image's"
        case .spanTokenMismatch(let image, let position, let expected, let actual):
            return "image \(image)'s span holds token \(actual) at position \(position), expected \(expected)"
        case .imageMarkerOutsideSpans(let markers, let covered):
            return "the prompt carries \(markers) image marker(s) but the recorded spans cover \(covered): "
                + "a marker outside a span would run as ordinary text"
        }
    }
}

// MARK: - Grid

/// The token grid a picture occupies: `ht` rows of `wt` image tokens.
///
/// `wt` and `ht` are the numbers of `[IMG]` tokens per row and rows of the
/// grid; the prompt also carries one `[IMG_BREAK]` per row (the last one is
/// `[IMG_END]`), so the span is `ht * (wt + 1)` tokens.
nonisolated public struct NemoChonkVisionGrid: Sendable, Equatable {
    public let tokenRows: Int
    public let tokenColumns: Int

    public init(tokenRows: Int, tokenColumns: Int) {
        self.tokenRows = tokenRows
        self.tokenColumns = tokenColumns
    }

    public var isValid: Bool { tokenRows > 0 && tokenColumns > 0 }

    /// Patch rows and columns: two patches per token side.
    ///
    /// Saturating rather than trapping: `NemoChonkVisionGrid` has a public
    /// initializer, so a crafted pair must not crash the process.
    public var patchRows: Int { tokenRows.multipliedReportingOverflow(by: 2).overflow ? Int.max : tokenRows * 2 }
    public var patchColumns: Int { tokenColumns.multipliedReportingOverflow(by: 2).overflow ? Int.max : tokenColumns * 2 }

    /// The pixel size the encoder is fed: `28 * wt` by `28 * ht`.
    public var pixelWidth: Int { tokenColumns.multipliedReportingOverflow(by: 28).overflow ? Int.max : tokenColumns * 28 }
    public var pixelHeight: Int { tokenRows.multipliedReportingOverflow(by: 28).overflow ? Int.max : tokenRows * 28 }

    /// Prompt tokens the picture costs: `ht * (wt + 1)`.
    ///
    /// Saturating rather than trapping: a crafted pair must not crash the
    /// process, and a saturated value still reads as "too many positions" to
    /// every budget below.
    public var promptTokens: Int {
        let (columns, columnOverflow) = tokenColumns.addingReportingOverflow(1)
        guard !columnOverflow else { return Int.max }
        let (rows, overflow) = tokenRows.multipliedReportingOverflow(by: columns)
        return overflow ? Int.max : rows
    }

    /// The `[IMG]` positions the tower's rows replace: `ht * wt`.
    public var imageTokens: Int {
        let (value, overflow) = tokenRows.multipliedReportingOverflow(by: tokenColumns)
        return overflow ? Int.max : value
    }
}

// MARK: - The grid rule

nonisolated public enum NemoChonkVisionPixels {

    /// The checkpoint's own limits, from `params.json`'s `vision_encoder`.
    public static let patchSize = 14
    public static let spatialMergeSize = 2
    public static let maxImageSize = 1540
    /// Pixels one token covers per side: `patch_size * spatial_merge_size`.
    public static let tokenStride = patchSize * spatialMergeSize
    /// The largest grid the checkpoint accepts: 110 x 110 patches.
    public static let maxPatchSide = maxImageSize / patchSize

    /// Python's `round`: half to even. Swift's `.rounded()` is half away from
    /// zero, which disagrees on exactly the halves this rule can hit.
    static func pythonRound(_ value: Double) -> Int {
        let rounded = value.rounded(.toNearestOrEven)
        return Int(rounded)
    }

    /// The token grid for an image of `width` x `height` pixels.
    ///
    /// The rule is the reference's (`mistral-common`'s ImageEncoder): scale the
    /// image down until its longer side fits `maxImageSize`, round half to
    /// even, then count 28-pixel cells. The encoder is fed `(28*wt, 28*ht)`,
    /// which can be larger or smaller than the source on either axis.
    public static func grid(width: Int, height: Int) throws -> NemoChonkVisionGrid {
        guard width > 0, height > 0 else {
            throw NemoChonkVisionError.invalidImage(width: width, height: height)
        }
        var w = Double(width)
        var h = Double(height)
        let ratio = max(h / Double(maxImageSize), w / Double(maxImageSize))
        if ratio > 1 {
            w = Double(max(pythonRound(w / ratio), 1))
            h = Double(max(pythonRound(h / ratio), 1))
        }
        let wt = (Int(w) - 1) / tokenStride + 1
        let ht = (Int(h) - 1) / tokenStride + 1
        guard wt > 0, ht > 0 else {
            throw NemoChonkVisionError.invalidImage(width: width, height: height)
        }
        guard wt <= maxPatchSide, ht <= maxPatchSide else {
            throw NemoChonkVisionError.gridTooLarge(rows: ht, columns: wt)
        }
        return NemoChonkVisionGrid(tokenRows: ht, tokenColumns: wt)
    }

    /// The prompt tokens one picture contributes, in order:
    /// `([IMG] x wt + [IMG_BREAK]) x ht`, with the LAST token `[IMG_END]`.
    ///
    /// `[IMG_BREAK]` and `[IMG_END]` keep their token embeddings; only the
    /// `[IMG]` positions are replaced by the tower's rows.
    public static func promptTokens(
        grid: NemoChonkVisionGrid,
        imageTokenID: Int, breakTokenID: Int, endTokenID: Int
    ) -> [Int] {
        // The grid's public initializer accepts any Int pair: refuse a
        // nonsensical one rather than trapping on the reserve or looping
        // forever.
        guard grid.tokenRows >= 0, grid.tokenColumns >= 0,
              grid.tokenRows <= maxPatchSide, grid.tokenColumns <= maxPatchSide else {
            return []
        }
        var tokens: [Int] = []
        tokens.reserveCapacity(grid.promptTokens)
        for row in 0..<grid.tokenRows {
            for _ in 0..<grid.tokenColumns { tokens.append(imageTokenID) }
            tokens.append(row == grid.tokenRows - 1 ? endTokenID : breakTokenID)
        }
        return tokens
    }

    /// The positions inside one picture's span that the tower's rows replace:
    /// every `[IMG]`, not the break or end markers.
    public static func imagePositions(
        grid: NemoChonkVisionGrid, imageTokenID: Int
    ) -> [Int] {
        guard grid.tokenRows >= 0, grid.tokenColumns >= 0,
              grid.tokenRows <= maxPatchSide, grid.tokenColumns <= maxPatchSide else {
            return []
        }
        var positions: [Int] = []
        positions.reserveCapacity(grid.imageTokens)
        for row in 0..<grid.tokenRows {
            let base = row * (grid.tokenColumns + 1)
            for column in 0..<grid.tokenColumns { positions.append(base + column) }
        }
        return positions
    }

    /// The CLIP normalization constants the checkpoint's processor uses.
    public static let mean: (Float, Float, Float) = (0.48145466, 0.4578275, 0.40821073)
    public static let std: (Float, Float, Float) = (0.26862954, 0.26130258, 0.27577711)

    /// Row-major 8-bit RGB, `width * height * 3` bytes, top row first.
    public struct RGB: Sendable, Equatable {
        public var rgb: [UInt8]
        public var width: Int
        public var height: Int

        public init(rgb: [UInt8], width: Int, height: Int) {
            self.rgb = rgb
            self.width = width
            self.height = height
        }

        public var isWellFormed: Bool {
            guard width > 0, height > 0 else { return false }
            let (pixels, overflow) = width.multipliedReportingOverflow(by: height)
            guard !overflow else { return false }
            let (expected, byteOverflow) = pixels.multipliedReportingOverflow(by: 3)
            return !byteOverflow && rgb.count == expected
        }
    }

    /// The tower's input for one picture: the grid it occupies and the patch
    /// vectors in row-major patch order, each 588 values in `(c, i, j)` order.
    public struct Patches: Sendable, Equatable {
        public var values: [[Float]]
        public var grid: NemoChonkVisionGrid

        public init(values: [[Float]], grid: NemoChonkVisionGrid) {
            self.values = values
            self.grid = grid
        }
    }

    /// The whole preprocessing: an RGB image to the patch vectors the tower
    /// reads, plus the grid the prompt pays for.
    public static func patches(from image: RGB) throws -> Patches {
        guard image.isWellFormed else {
            throw NemoChonkVisionError.invalidImage(width: image.width, height: image.height)
        }
        let grid = try NemoChonkVisionPixels.grid(width: image.width, height: image.height)
        let targetWidth = grid.pixelWidth
        let targetHeight = grid.pixelHeight
        let resized = resizeArea(
            image, targetWidth: targetWidth, targetHeight: targetHeight
        )
        let normalized = normalize(resized)
        let patchSide = NemoChonkVisionPixels.patchSize
        let patchColumns = grid.patchColumns
        let patchRows = grid.patchRows
        var patches: [[Float]] = []
        patches.reserveCapacity(patchRows * patchColumns)
        for r in 0..<patchRows {
            for q in 0..<patchColumns {
                var vector = [Float](repeating: 0, count: 3 * patchSide * patchSide)
                for c in 0..<3 {
                    for i in 0..<patchSide {
                        for j in 0..<patchSide {
                            let y = r * patchSide + i
                            let x = q * patchSide + j
                            vector[c * patchSide * patchSide + i * patchSide + j] =
                                normalized[(y * targetWidth + x) * 3 + c]
                        }
                    }
                }
                patches.append(vector)
            }
        }
        return Patches(values: patches, grid: grid)
    }

    /// `(x / 255 - mean) / std` per channel, in Float32, in that order.
    static func normalize(_ image: RGB) -> [Float] {
        var output = [Float](repeating: 0, count: image.rgb.count)
        let means = [mean.0, mean.1, mean.2]
        let stds = [std.0, std.1, std.2]
        for pixel in 0..<(image.width * image.height) {
            for c in 0..<3 {
                var x = Float(image.rgb[pixel * 3 + c]) / 255
                x = x - means[c]
                x = x / stds[c]
                output[pixel * 3 + c] = x
            }
        }
        return output
    }

    // MARK: Resize

    /// Area-average resize on float32 RGB.
    ///
    /// The reference uses OpenCV's INTER_AREA, whose four paths are
    /// bit-transcribed in the spec's `inter_area.py`. This is the same
    /// ALGORITHM (a separable box filter with fractional edge weights) but not
    /// bit-identical to cv2: the exit gates are semantic ("a red square is
    /// red"), and the spec's own bar for the encoder is BF16 tolerance. The
    /// one case that matters for exactness -- an image whose sides are already
    /// multiples of 28 -- does not resize at all.
    ///
    /// The filter is separable: horizontal weights per destination column,
    /// then vertical weights per destination row. Each axis's weights are
    /// computed from the source/destination ratio, with fractional coverage at
    /// the edges.
    static func resizeArea(_ image: RGB, targetWidth: Int, targetHeight: Int) -> RGB {
        if image.width == targetWidth && image.height == targetHeight { return image }
        let sourceWidth = image.width
        let sourceHeight = image.height
        let horizontal = axisWeights(source: sourceWidth, target: targetWidth)
        let vertical = axisWeights(source: sourceHeight, target: targetHeight)

        // Horizontal pass: [sourceHeight][targetWidth][3].
        var buffer = [Float](repeating: 0, count: sourceHeight * targetWidth * 3)
        for y in 0..<sourceHeight {
            for x in 0..<targetWidth {
                let (start, weights) = horizontal[x]
                for c in 0..<3 {
                    var sum: Float = 0
                    for (k, weight) in weights.enumerated() {
                        let sx = start + k
                        if sx >= 0 && sx < sourceWidth {
                            sum += Float(image.rgb[(y * sourceWidth + sx) * 3 + c]) * weight
                        }
                    }
                    buffer[(y * targetWidth + x) * 3 + c] = sum
                }
            }
        }
        // Vertical pass: [targetHeight][targetWidth][3].
        var output = [UInt8](repeating: 0, count: targetHeight * targetWidth * 3)
        for y in 0..<targetHeight {
            let (start, weights) = vertical[y]
            for x in 0..<targetWidth {
                for c in 0..<3 {
                    var sum: Float = 0
                    for (k, weight) in weights.enumerated() {
                        let sy = start + k
                        if sy >= 0 && sy < sourceHeight {
                            sum += buffer[(sy * targetWidth + x) * 3 + c] * weight
                        }
                    }
                    output[(y * targetWidth + x) * 3 + c] = UInt8(clamping: Int(sum.rounded()))
                }
            }
        }
        return RGB(rgb: output, width: targetWidth, height: targetHeight)
    }

    /// Per-destination-index `(start, weights)`: the source span a destination
    /// index covers and each source index's fractional weight.
    static func axisWeights(source: Int, target: Int) -> [(start: Int, weights: [Float])] {
        let scale = Double(source) / Double(target)
        var result: [(start: Int, weights: [Float])] = []
        result.reserveCapacity(target)
        for d in 0..<target {
            let begin = Double(d) * scale
            let end = min(Double(d + 1) * scale, Double(source))
            let first = Int(floor(begin))
            let last = min(Int(ceil(end)) - 1, source - 1)
            var weights: [Float] = []
            for i in first...max(first, last) {
                let lo = max(begin, Double(i))
                let hi = min(end, Double(i + 1))
                weights.append(Float(max(0, hi - lo) / (end - begin)))
            }
            result.append((first, weights))
        }
        return result
    }
}

// MARK: - Where a picture lands in the prompt

/// One image's contribution to the prompt: the span it occupies and the rows
/// the tower produced for it.
nonisolated public struct NemoChonkVisionSpan: Sendable, Equatable {
    /// The grid the span came from.
    public let grid: NemoChonkVisionGrid
    /// The span's positions in the turn's prompt ids, in prompt order.
    public let range: Range<Int>
    /// One row per `[IMG]` position, in grid order (row-major over the token
    /// grid). `textHiddenSize` wide.
    public let rows: [[Float]]

    public init(grid: NemoChonkVisionGrid, range: Range<Int>, rows: [[Float]]) {
        self.grid = grid
        self.range = range
        self.rows = rows
    }
}

nonisolated public enum NemoChonkVisionPrompt {

    /// Replaces the single `[IMG]` placeholder a rendered prompt carries for a
    /// picture with the picture's whole span, and returns the expanded ids.
    ///
    /// The rendered prompt stays exactly what the template writes (one `[IMG]`
    /// per image part), so its goldens and its digest do not move; the
    /// expansion is a separate value the cache and the sampler see. This is the
    /// same shape `Inkling2ImagePrompt` uses.
    ///
    /// Counts are REFUSED rather than reconciled: dropping either side silently
    /// shifts every position after it, which reads as the model answering about
    /// a different conversation.
    public static func expand(
        promptTokenIds: [Int],
        grids: [NemoChonkVisionGrid],
        imageTokenID: Int, breakTokenID: Int, endTokenID: Int
    ) throws -> (tokens: [Int], ranges: [Range<Int>]) {
        guard imageTokenID >= 0 else {
            throw NemoChonkVisionError.invalidImageTokenID(imageTokenID)
        }
        let placeholders = promptTokenIds.filter { $0 == imageTokenID }.count
        guard placeholders == grids.count else {
            throw NemoChonkVisionError.placeholderCountMismatch(
                placeholders: placeholders, images: grids.count
            )
        }
        var tokens: [Int] = []
        tokens.reserveCapacity(promptTokenIds.count)
        var ranges: [Range<Int>] = []
        var imageIndex = 0
        for token in promptTokenIds {
            guard token == imageTokenID else {
                tokens.append(token)
                continue
            }
            let grid = grids[imageIndex]
            let start = tokens.count
            let span = NemoChonkVisionPixels.promptTokens(
                grid: grid, imageTokenID: imageTokenID,
                breakTokenID: breakTokenID, endTokenID: endTokenID
            )
            tokens.append(contentsOf: span)
            ranges.append(start..<(start + span.count))
            imageIndex += 1
        }
        return (tokens, ranges)
    }

    /// Checks the recorded spans against the expanded prompt: each span is
    /// inside the prompt, in order, and holds exactly the markers its grid
    /// says it should.
    public static func validate(
        promptTokenIds: [Int],
        spans: [NemoChonkVisionSpan],
        grids: [NemoChonkVisionGrid],
        imageTokenID: Int, breakTokenID: Int, endTokenID: Int
    ) throws {
        guard spans.count == grids.count else {
            throw NemoChonkVisionError.spanCountMismatch(spans: spans.count, ranges: grids.count)
        }
        var previousEnd = 0
        for (image, span) in spans.enumerated() {
            guard span.range.lowerBound >= 0, span.range.upperBound <= promptTokenIds.count else {
                throw NemoChonkVisionError.spanRangeInvalid(
                    image: image, range: span.range, promptTokens: promptTokenIds.count
                )
            }
            guard span.range.lowerBound >= previousEnd else {
                throw NemoChonkVisionError.spanRangeOutOfOrder(image: image)
            }
            previousEnd = span.range.upperBound
            let grid = grids[image]
            guard span.rows.count == grid.imageTokens else {
                throw NemoChonkVisionError.spanLengthMismatch(
                    image: image, expected: grid.imageTokens, actual: span.rows.count
                )
            }
            let expected = NemoChonkVisionPixels.promptTokens(
                grid: grid, imageTokenID: imageTokenID,
                breakTokenID: breakTokenID, endTokenID: endTokenID
            )
            guard expected.count == span.range.count else {
                throw NemoChonkVisionError.spanLengthMismatch(
                    image: image, expected: expected.count, actual: span.range.count
                )
            }
            for (offset, token) in expected.enumerated() {
                let actual = promptTokenIds[span.range.lowerBound + offset]
                guard actual == token else {
                    throw NemoChonkVisionError.spanTokenMismatch(
                        image: image, position: span.range.lowerBound + offset,
                        expected: token, actual: UInt32(actual)
                    )
                }
            }
        }
        // Every marker in the prompt must sit inside a span: a marker outside
        // one would run as ordinary text.
        let markers = promptTokenIds.filter {
            $0 == imageTokenID || $0 == breakTokenID || $0 == endTokenID
        }.count
        let covered = spans.reduce(0) { $0 + $1.range.count }
        guard markers == covered else {
            throw NemoChonkVisionError.imageMarkerOutsideSpans(markers: markers, covered: covered)
        }
    }

    /// Writes the tower's rows into the prompt's embedding matrix at the
    /// `[IMG]` positions of each span.
    ///
    /// Returns a copy of `embeddings` with those rows replaced. `[IMG_BREAK]`
    /// and `[IMG_END]` keep their token embeddings.
    public static func place(
        embeddings: [[Float]],
        spans: [NemoChonkVisionSpan],
        imageTokenID: Int
    ) throws -> [[Float]] {
        var output = embeddings
        for (image, span) in spans.enumerated() {
            var rowIndex = 0
            for position in span.range {
                guard position < output.count else { continue }
                // The `[IMG]` positions are the first `wt` of each `wt + 1`
                // block; the trailing marker keeps its embedding.
                let offset = position - span.range.lowerBound
                let column = offset % (span.grid.tokenColumns + 1)
                guard column < span.grid.tokenColumns else { continue }
                guard rowIndex < span.rows.count else {
                    throw NemoChonkVisionError.spanLengthMismatch(
                        image: image, expected: span.grid.imageTokens, actual: rowIndex
                    )
                }
                let row = span.rows[rowIndex]
                guard row.count == output[position].count else {
                    throw NemoChonkVisionError.rowWidthMismatch(
                        image: image, position: position,
                        expected: output[position].count, actual: row.count
                    )
                }
                output[position] = row
                rowIndex += 1
            }
        }
        return output
    }
}

// MARK: - The tower

/// The Pixtral vision tower: patch conv, 30 encoder blocks, the pre-projector
/// norm, the 2x2 patch merger and the vision-language adapter.
///
/// The reference is `vllm/model_executor/models/pixtral.py` (P) with
/// `MistralLarge5ForConditionalGeneration`'s two changes: the adapter's GELU
/// is the tanh approximation, and `pre_mm_projector_norm` takes the TEXT
/// model's `rms_norm_eps` (1e-5).
///
/// Every rounding point is transcribed from the reference:
///
///   * `x0 = bf16(P . Wpatch^T)` -- BF16 operands, FP32 accumulation;
///   * RMSNorm is Variant B: `y = bf16(x * rsqrt(var + eps))`, then
///     `out = bf16(y * w)` -- TWO roundings;
///   * the residual adds round once: `bf16(x + Attention(a))`;
///   * the attention's `P` is kept in FP32 (the reference does, FlashAttention
///     would round it to BF16 -- the spec says the reference is FP32);
///   * the FFN rounds at `g`, `u`, `silu(g)`, `silu(g)*u` and the output;
///   * the merger's index order is `F.unfold(kernel 2, stride 2)` on the
///     `(D, Hp, Wp)` grid: channel-major, `d*4 + di*2 + dj`;
///   * the adapter's GELU is `0.5*t*(1 + tanh(sqrt(2/pi)*(t + 0.044715*t^3)))`.
///
/// 2D RoPE: the table is built once in FP32. `freqs[k] = 1 / 10000^(2k/128)`
/// for k = 0..63; rows use the EVEN frequencies, columns the ODD ones; the
/// pairs are interleaved `(x[2i], x[2i+1])`, not rotate-half.
nonisolated public final class NemoChonkVisionTower {
    public let config: NemoChonkVisionConfig
    public let weights: NemoChonkWeightSource
    /// The text model's `rms_norm_eps`, which `pre_mm_projector_norm` takes.
    public let textNormEps: Float

    public init(
        config: NemoChonkVisionConfig, weights: NemoChonkWeightSource,
        textNormEps: Float
    ) {
        self.config = config
        self.weights = weights
        self.textNormEps = textNormEps
    }

    /// The 2D RoPE table: `[maxPatches][64]` pairs of (cos, sin), FP32.
    public static let ropeHeadDim = 128
    public static let ropeHalf = 64

    public static func ropeFrequencies() -> [Float] {
        var freqs = [Float](repeating: 0, count: ropeHalf)
        for k in 0..<ropeHalf {
            freqs[k] = 1 / powf(10_000, Float(2 * k) / Float(ropeHeadDim))
        }
        return freqs
    }

    /// `(cos, sin)` for one patch at `(row, column)`, 64 pairs.
    public static func rope(row: Int, column: Int, freqs: [Float]) -> (cos: [Float], sin: [Float]) {
        var cosines = [Float](repeating: 0, count: ropeHalf)
        var sines = [Float](repeating: 0, count: ropeHalf)
        for i in 0..<32 {
            let angle = Float(row) * freqs[2 * i]
            cosines[i] = cosf(angle)
            sines[i] = sinf(angle)
        }
        for i in 32..<64 {
            let angle = Float(column) * freqs[2 * (i - 32) + 1]
            cosines[i] = cosf(angle)
            sines[i] = sinf(angle)
        }
        return (cosines, sines)
    }

    /// Applies the interleaved 2D RoPE to one head's 128 values in place.
    static func applyRope(
        _ values: inout [Float], cosines: [Float], sines: [Float]
    ) {
        for i in 0..<ropeHalf {
            let x0 = values[2 * i]
            let x1 = values[2 * i + 1]
            values[2 * i] = NemoChonkElement.roundToBF16(x0 * cosines[i] - x1 * sines[i])
            values[2 * i + 1] = NemoChonkElement.roundToBF16(x0 * sines[i] + x1 * cosines[i])
        }
    }

    /// RMSNorm, Variant B: `y = bf16(x * rsqrt(var + eps))`, then
    /// `out = bf16(y * w)`.
    static func rmsNormVariantB(
        _ x: [Float], weight: [Float], eps: Float
    ) -> [Float] {
        var sum: Float = 0
        for v in x { sum += v * v }
        let inv = 1 / sqrtf(sum / Float(x.count) + eps)
        var out = [Float](repeating: 0, count: x.count)
        for i in 0..<x.count {
            let y = NemoChonkElement.roundToBF16(x[i] * inv)
            out[i] = NemoChonkElement.roundToBF16(y * weight[i])
        }
        return out
    }

    /// The tanh-approximate GELU: `0.5*t*(1 + tanh(sqrt(2/pi)*(t + 0.044715*t^3)))`.
    static func geluTanh(_ t: Float) -> Float {
        let c = sqrtf(2 / Float.pi)
        return 0.5 * t * (1 + tanhf(c * (t + 0.044715 * t * t * t)))
    }

    /// Encodes one image: `patches` is `[patchRows * patchColumns][588]`, the
    /// patch vectors in `(c, i, j)` order (the conv weight's own order).
    ///
    /// Returns `ht * wt` rows of `textHiddenSize` (3072) values, row-major over
    /// the token grid.
    public func encode(patches: [[Float]], grid: NemoChonkVisionGrid) throws -> [[Float]] {
        let hidden = config.hiddenSize
        let layers = config.numHiddenLayers
        let heads = config.numAttentionHeads
        let headDim = hidden / max(1, heads)
        let intermediate = config.intermediateSize
        let patchCount = grid.patchRows * grid.patchColumns
        guard patches.count == patchCount else {
            throw NemoChonkVisionError.spanLengthMismatch(
                image: 0, expected: patchCount, actual: patches.count
            )
        }

        // 1. Patch embedding: x0 = bf16(P . Wpatch^T), then ln_pre.
        let patchWeight = try weights.matrix("vision_encoder.patch_conv.weight")
        let patchColumns = patchWeight.count / max(1, hidden)
        var x = [[Float]](repeating: [Float](repeating: 0, count: hidden), count: patchCount)
        for n in 0..<patchCount {
            let row = NemoChonkMath.matvec(
                patchWeight, patches[n], rows: hidden, columns: patchColumns
            )
            for i in 0..<hidden { x[n][i] = NemoChonkElement.roundToBF16(row[i]) }
        }
        let lnPre = try weights.vector("vision_encoder.ln_pre.weight")
        for n in 0..<patchCount {
            x[n] = Self.rmsNormVariantB(x[n], weight: lnPre, eps: textNormEps)
        }

        // 2. The 30 encoder blocks.
        let freqs = Self.ropeFrequencies()
        var ropeTable: [(cos: [Float], sin: [Float])] = []
        ropeTable.reserveCapacity(patchCount)
        for r in 0..<grid.patchRows {
            for q in 0..<grid.patchColumns {
                ropeTable.append(Self.rope(row: r, column: q, freqs: freqs))
            }
        }
        for layer in 0..<layers {
            let prefix = "vision_encoder.transformer.layers.\(layer)"
            let attentionNorm = try weights.vector("\(prefix).attention_norm.weight")
            let ffnNorm = try weights.vector("\(prefix).ffn_norm.weight")
            let wq = try weights.matrix("\(prefix).attention.wq.weight")
            let wk = try weights.matrix("\(prefix).attention.wk.weight")
            let wv = try weights.matrix("\(prefix).attention.wv.weight")
            let wo = try weights.matrix("\(prefix).attention.wo.weight")
            let w1 = try weights.matrix("\(prefix).feed_forward.w1.weight")
            let w3 = try weights.matrix("\(prefix).feed_forward.w3.weight")
            let w2 = try weights.matrix("\(prefix).feed_forward.w2.weight")

            // a = RMSNorm_attention_norm(x)
            let a = x.map { Self.rmsNormVariantB($0, weight: attentionNorm, eps: textNormEps) }
            // q, k, v = bf16(a . W^T), then RoPE on q and k.
            var q = [[Float]](repeating: [Float](repeating: 0, count: hidden), count: patchCount)
            var k = q
            var v = q
            for n in 0..<patchCount {
                let qRow = NemoChonkMath.matvec(wq, a[n], rows: hidden, columns: hidden)
                let kRow = NemoChonkMath.matvec(wk, a[n], rows: hidden, columns: hidden)
                let vRow = NemoChonkMath.matvec(wv, a[n], rows: hidden, columns: hidden)
                for i in 0..<hidden {
                    q[n][i] = NemoChonkElement.roundToBF16(qRow[i])
                    k[n][i] = NemoChonkElement.roundToBF16(kRow[i])
                    v[n][i] = NemoChonkElement.roundToBF16(vRow[i])
                }
                for h in 0..<heads {
                    let base = h * headDim
                    var qh = Array(q[n][base..<(base + headDim)])
                    var kh = Array(k[n][base..<(base + headDim)])
                    Self.applyRope(&qh, cosines: ropeTable[n].cos, sines: ropeTable[n].sin)
                    Self.applyRope(&kh, cosines: ropeTable[n].cos, sines: ropeTable[n].sin)
                    for i in 0..<headDim {
                        q[n][base + i] = qh[i]
                        k[n][base + i] = kh[i]
                    }
                }
            }
            // Attention: bidirectional over all patches, per head.
            let scale = 1 / sqrtf(Float(headDim))
            var attention = [[Float]](repeating: [Float](repeating: 0, count: hidden), count: patchCount)
            for h in 0..<heads {
                let base = h * headDim
                for n in 0..<patchCount {
                    var logits = [Float](repeating: 0, count: patchCount)
                    var maxLogit: Float = -Float.infinity
                    for m in 0..<patchCount {
                        var dot: Float = 0
                        for d in 0..<headDim { dot += q[n][base + d] * k[m][base + d] }
                        let value = dot * scale
                        logits[m] = value
                        maxLogit = max(maxLogit, value)
                    }
                    var sum: Float = 0
                    for m in 0..<patchCount {
                        logits[m] = expf(logits[m] - maxLogit)
                        sum += logits[m]
                    }
                    let inv = 1 / sum
                    for m in 0..<patchCount {
                        let weight = logits[m] * inv
                        for d in 0..<headDim {
                            attention[n][base + d] += weight * v[m][base + d]
                        }
                    }
                }
            }
            // out = bf16(o . Wo^T); h = bf16(x + Attention(a))
            for n in 0..<patchCount {
                let oRow = NemoChonkMath.matvec(wo, attention[n], rows: hidden, columns: hidden)
                for i in 0..<hidden {
                    let o = NemoChonkElement.roundToBF16(oRow[i])
                    x[n][i] = NemoChonkElement.roundToBF16(x[n][i] + o)
                }
            }
            // f = RMSNorm_ffn_norm(h); FFN; x' = bf16(h + FFN(f))
            for n in 0..<patchCount {
                let f = Self.rmsNormVariantB(x[n], weight: ffnNorm, eps: textNormEps)
                let gateRow = NemoChonkMath.matvec(w1, f, rows: intermediate, columns: hidden)
                let upRow = NemoChonkMath.matvec(w3, f, rows: intermediate, columns: hidden)
                var mixed = [Float](repeating: 0, count: intermediate)
                for i in 0..<intermediate {
                    let g = NemoChonkElement.roundToBF16(gateRow[i])
                    let u = NemoChonkElement.roundToBF16(upRow[i])
                    let s = NemoChonkElement.roundToBF16(g / (1 + expf(-g)))
                    mixed[i] = NemoChonkElement.roundToBF16(s * u)
                }
                let outRow = NemoChonkMath.matvec(w2, mixed, rows: hidden, columns: intermediate)
                for i in 0..<hidden {
                    x[n][i] = NemoChonkElement.roundToBF16(
                        x[n][i] + NemoChonkElement.roundToBF16(outRow[i])
                    )
                }
            }
        }

        // 3. pre_mm_projector_norm, then the 2x2 patch merger.
        let preNorm = try weights.vector("pre_mm_projector_norm.weight")
        for n in 0..<patchCount {
            x[n] = Self.rmsNormVariantB(x[n], weight: preNorm, eps: textNormEps)
        }
        let mergeWeight = try weights.matrix("patch_merger.merging_layer.weight")
        let merged = grid.tokenRows * grid.tokenColumns
        var y = [[Float]](repeating: [Float](repeating: 0, count: hidden), count: merged)
        for I in 0..<grid.tokenRows {
            for J in 0..<grid.tokenColumns {
                // m[d*4 + di*2 + dj] = z[(2I+di)*Wp + (2J+dj)][d]
                var m = [Float](repeating: 0, count: hidden * 4)
                for di in 0..<2 {
                    for dj in 0..<2 {
                        let patch = (2 * I + di) * grid.patchColumns + (2 * J + dj)
                        for d in 0..<hidden {
                            m[d * 4 + di * 2 + dj] = x[patch][d]
                        }
                    }
                }
                let row = NemoChonkMath.matvec(mergeWeight, m, rows: hidden, columns: hidden * 4)
                let index = I * grid.tokenColumns + J
                for i in 0..<hidden { y[index][i] = NemoChonkElement.roundToBF16(row[i]) }
            }
        }

        // 4. The adapter: w_in -> GELU(tanh) -> w_out.
        let wIn = try weights.matrix("vision_language_adapter.w_in.weight")
        let wOut = try weights.matrix("vision_language_adapter.w_out.weight")
        let adapterWidth = wIn.count / max(1, hidden)
        let textWidth = wOut.count / max(1, adapterWidth)
        var output = [[Float]](repeating: [Float](repeating: 0, count: textWidth), count: merged)
        for index in 0..<merged {
            let t = NemoChonkMath.matvec(wIn, y[index], rows: adapterWidth, columns: hidden)
            var g = [Float](repeating: 0, count: adapterWidth)
            for i in 0..<adapterWidth {
                g[i] = NemoChonkElement.roundToBF16(Self.geluTanh(t[i]))
            }
            let e = NemoChonkMath.matvec(wOut, g, rows: textWidth, columns: adapterWidth)
            for i in 0..<textWidth { output[index][i] = NemoChonkElement.roundToBF16(e[i]) }
        }
        return output
    }
}

// MARK: - Markers

/// How an image occupies the prompt.
///
/// The rendered prompt carries ONE `[IMG]` per attached picture -- the
/// placeholder the template writes -- and `NemoChonkVisionPrompt.expand` turns
/// it into the picture's whole span: `([IMG] x wt + [IMG_BREAK]) x ht` with the
/// last token `[IMG_END]`. The expansion is a token-id expansion rather than a
/// string edit, so the rendered prompt stays exactly what the template writes
/// and its goldens and its digest do not move.
///
/// The three ids are the checkpoint's own (`params.json`'s `vision_encoder`:
/// `image_token_id` 10, `image_break_token_id` 12, `image_end_token_id` 13),
/// and the strings are the tekken special tokens at those ranks.
nonisolated public struct NemoChonkVisionMarkers: Sendable, Equatable {
    /// What the chat UI/API writes where an image belongs.
    public let imagePlaceholder: String
    /// The token text of an image position.
    public let imageToken: String
    /// The token text of a row break.
    public let imageBreakToken: String
    /// The token text of the last token of a span.
    public let imageEndToken: String

    public init(
        imagePlaceholder: String, imageToken: String,
        imageBreakToken: String, imageEndToken: String
    ) {
        self.imagePlaceholder = imagePlaceholder
        self.imageToken = imageToken
        self.imageBreakToken = imageBreakToken
        self.imageEndToken = imageEndToken
    }

    /// The checkpoint's own spellings: tekken special tokens 10, 12 and 13.
    public static let familyDefault = NemoChonkVisionMarkers(
        imagePlaceholder: "[IMG]",
        imageToken: "[IMG]",
        imageBreakToken: "[IMG_BREAK]",
        imageEndToken: "[IMG_END]"
    )
}
