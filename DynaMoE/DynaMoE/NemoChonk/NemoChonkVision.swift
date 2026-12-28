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

import Accelerate
import Foundation

// MARK: - Errors

nonisolated public enum NemoChonkVisionError: Error, Equatable, CustomStringConvertible {
    case invalidImage(width: Int, height: Int)
    case invalidImageTokenID(Int)
    case invalidGrid(rows: Int, columns: Int)
    case gridTooLarge(rows: Int, columns: Int)
    case placeholderCountMismatch(placeholders: Int, images: Int)
    case spanLengthMismatch(image: Int, expected: Int, actual: Int)
    case spanGridMismatch(image: Int)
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
        case .invalidGrid(let rows, let columns):
            return "an image grid of \(rows)x\(columns) cells is not a positive grid"
        case .gridTooLarge(let rows, let columns):
            return "an image grid of \(rows)x\(columns) cells is past the checkpoint's 55x55 token grid (110x110 patches)"
        case .placeholderCountMismatch(let placeholders, let images):
            return "the prompt has \(placeholders) image placeholder(s) but \(images) image(s) were supplied"
        case .spanLengthMismatch(let image, let expected, let actual):
            return "image \(image) has \(actual) span rows where its grid needs \(expected)"
        case .spanGridMismatch(let image):
            return "image \(image)'s recorded span carries a different grid than the one supplied"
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
    /// The largest TOKEN grid: 55 x 55 cells, i.e. `maxPatchSide` patches per
    /// side divided by the 2x2 spatial merge. Comparing token counts against
    /// `maxPatchSide` itself let a 56..110-cell grid pass validation even
    /// though its patch grid is past 110.
    public static let maxTokenSide = maxPatchSide / spatialMergeSize

    /// Refuses a grid that is not positive or is past the checkpoint's 55x55
    /// token grid. Every throwing vision entry point (\(expand), validate,
    /// bind, place, the tower) shares this rule so a crafted
    /// `NemoChonkVisionGrid` can never be silently dropped.
    public static func validate(_ grid: NemoChonkVisionGrid) throws {
        guard grid.isValid else {
            throw NemoChonkVisionError.invalidGrid(rows: grid.tokenRows, columns: grid.tokenColumns)
        }
        guard grid.tokenRows <= maxTokenSide, grid.tokenColumns <= maxTokenSide else {
            throw NemoChonkVisionError.gridTooLarge(rows: grid.tokenRows, columns: grid.tokenColumns)
        }
    }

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
        guard wt <= maxTokenSide, ht <= maxTokenSide else {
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
              grid.tokenRows <= maxTokenSide, grid.tokenColumns <= maxTokenSide else {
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
              grid.tokenRows <= maxTokenSide, grid.tokenColumns <= maxTokenSide else {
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
        for grid in grids {
            try NemoChonkVisionPixels.validate(grid)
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
            throw NemoChonkVisionError.spanCountMismatch(
                spans: grids.count, ranges: spans.count
            )
        }
        var previousEnd = 0
        for (image, span) in spans.enumerated() {
            guard span.range.lowerBound >= 0, span.range.upperBound <= promptTokenIds.count,
                  span.range.lowerBound <= span.range.upperBound else {
                throw NemoChonkVisionError.spanRangeInvalid(
                    image: image, range: span.range, promptTokens: promptTokenIds.count
                )
            }
            guard span.range.lowerBound >= previousEnd else {
                throw NemoChonkVisionError.spanRangeOutOfOrder(image: image)
            }
            previousEnd = span.range.upperBound
            let grid = grids[image]
            try NemoChonkVisionPixels.validate(grid)
            guard span.grid == grid else {
                throw NemoChonkVisionError.spanGridMismatch(image: image)
            }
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
                        expected: token, actual: UInt32(clamping: actual)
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
    ///
    /// The embeddings carry no token ids, so `imageTokenID` can only be
    /// validated here (`>= 0`); `NemoChonkVisionBinder.place` / `placeMixed`
    /// are the entry points that verify the prompt's own markers. This checks
    /// that each span's range matches its grid's span and that every row is
    /// placed (nothing is dropped silently).
    public static func place(
        embeddings: [[Float]],
        spans: [NemoChonkVisionSpan],
        imageTokenID: Int
    ) throws -> [[Float]] {
        guard imageTokenID >= 0 else {
            throw NemoChonkVisionError.invalidImageTokenID(imageTokenID)
        }
        var output = embeddings
        for (image, span) in spans.enumerated() {
            try NemoChonkVisionPixels.validate(span.grid)
            guard span.range.lowerBound >= 0, span.range.upperBound <= output.count,
                  span.range.lowerBound <= span.range.upperBound else {
                throw NemoChonkVisionError.spanRangeInvalid(
                    image: image, range: span.range, promptTokens: output.count
                )
            }
            guard span.range.count == span.grid.promptTokens else {
                throw NemoChonkVisionError.spanLengthMismatch(
                    image: image, expected: span.grid.promptTokens, actual: span.range.count
                )
            }
            guard span.rows.count == span.grid.imageTokens else {
                throw NemoChonkVisionError.spanLengthMismatch(
                    image: image, expected: span.grid.imageTokens, actual: span.rows.count
                )
            }
            var rowIndex = 0
            for position in span.range {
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
            // Every row must have been placed: a range shorter than the grid's
            // span used to drop the leftover rows silently.
            guard rowIndex == span.grid.imageTokens else {
                throw NemoChonkVisionError.spanLengthMismatch(
                    image: image, expected: span.grid.imageTokens, actual: rowIndex
                )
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

    /// `y = x Wᵀ` for a whole block of tokens through one BLAS GEMM.
    ///
    /// `weight` is row-major `[rows][columns]`. The tower used to call the
    /// scalar `NemoChonkMath.matvec` once per patch per projection, which is
    /// what made an ordinary image cost minutes of host time on the main
    /// actor; this is the same arithmetic in one GEMM. The scalar form stays
    /// as the definition the tests compare against.
    static func linearBatched(
        _ inputs: [[Float]], weight: [Float], rows: Int, columns: Int
    ) throws -> [[Float]] {
        let tokens = inputs.count
        let (expected, overflow) = rows.multipliedReportingOverflow(by: columns)
        guard !overflow, rows > 0, columns > 0, weight.count == expected else {
            throw NemoChonkForwardError.shapeMismatch(
                "a linear of \(rows)x\(columns) was given \(weight.count) weight values"
            )
        }
        for (index, row) in inputs.enumerated() where row.count != columns {
            throw NemoChonkForwardError.shapeMismatch(
                "linear input row \(index) has \(row.count) values, expected \(columns)"
            )
        }
        guard tokens <= Int(Int32.max), rows <= Int(Int32.max), columns <= Int(Int32.max) else {
            throw NemoChonkForwardError.shapeMismatch(
                "a linear of \(tokens)x\(rows)x\(columns) is past cblas_sgemm's Int32 dimensions"
            )
        }
        guard tokens > 0 else { return [] }
        var source = [Float]()
        source.reserveCapacity(tokens * columns)
        for row in inputs { source.append(contentsOf: row) }
        var product = [Float](repeating: 0, count: tokens * rows)
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            Int32(tokens), Int32(rows), Int32(columns),
            1, source, Int32(columns),
            weight, Int32(columns),
            0, &product, Int32(rows)
        )
        var output: [[Float]] = []
        output.reserveCapacity(tokens)
        for token in 0..<tokens {
            output.append(Array(product[(token * rows)..<((token + 1) * rows)]))
        }
        return output
    }

    /// `softmax(x - max(x))` over one contiguous row, in place.
    static func softmaxRow(_ block: inout [Float], offset: Int, count: Int) {
        guard count > 0, offset >= 0, offset + count <= block.count else { return }
        block.withUnsafeMutableBufferPointer { buffer in
            guard let base = buffer.baseAddress else { return }
            let row = base + offset
            let length = vDSP_Length(count)
            var maximum: Float = -Float.infinity
            vDSP_maxv(row, 1, &maximum, length)
            var negativeMax = -maximum
            vDSP_vsadd(row, 1, &negativeMax, row, 1, length)
            var count32 = Int32(clamping: count)
            vvexpf(row, row, &count32)
            var sum: Float = 0
            vDSP_sve(row, 1, &sum, length)
            var inverse = sum > 0 ? 1 / sum : 0
            vDSP_vsmul(row, 1, &inverse, row, 1, length)
        }
    }

    /// Bidirectional attention over all patches, per head:
    /// `softmax(q kᵀ * scale) v`.
    ///
    /// `q`, `k` and `v` are `[patchCount][hidden]`, already RoPE'd for q and k,
    /// and `hidden == heads * headDim`. Two GEMMs per head per query tile, so
    /// the quadratic term is BLAS-bound instead of a scalar Swift triple loop.
    static func attentionBatched(
        q: [[Float]], k: [[Float]], v: [[Float]],
        heads: Int, headDim: Int, scale: Float
    ) throws -> [[Float]] {
        let tokens = q.count
        let hidden = heads * headDim
        guard tokens > 0, heads > 0, headDim > 0, k.count == tokens, v.count == tokens else {
            throw NemoChonkForwardError.shapeMismatch(
                "vision attention: \(tokens) queries, \(k.count) keys, \(v.count) values"
            )
        }
        guard tokens <= Int(Int32.max), headDim <= Int(Int32.max) else {
            throw NemoChonkForwardError.shapeMismatch(
                "vision attention: \(tokens) patches x \(headDim) dimensions is past Int32"
            )
        }
        for row in q + k + v where row.count != hidden {
            throw NemoChonkForwardError.shapeMismatch(
                "vision attention: a row is \(row.count) wide, expected \(hidden)"
            )
        }
        let queryTile = 256
        var output = [[Float]](
            repeating: [Float](repeating: 0, count: hidden), count: tokens
        )
        var queries = [Float](repeating: 0, count: tokens * headDim)
        var keys = [Float](repeating: 0, count: tokens * headDim)
        var values = [Float](repeating: 0, count: tokens * headDim)
        for head in 0..<heads {
            let base = head * headDim
            for token in 0..<tokens {
                let target = token * headDim
                for d in 0..<headDim {
                    queries[target + d] = q[token][base + d]
                    keys[target + d] = k[token][base + d]
                    values[target + d] = v[token][base + d]
                }
            }
            var queryStart = 0
            while queryStart < tokens {
                let rows = min(queryTile, tokens - queryStart)
                var scores = [Float](repeating: 0, count: rows * tokens)
                cblas_sgemm(
                    CblasRowMajor, CblasNoTrans, CblasTrans,
                    Int32(rows), Int32(tokens), Int32(headDim),
                    scale, queries.withUnsafeBufferPointer { $0.baseAddress! + queryStart * headDim },
                    Int32(headDim),
                    keys, Int32(headDim),
                    0, &scores, Int32(tokens)
                )
                for row in 0..<rows {
                    Self.softmaxRow(&scores, offset: row * tokens, count: tokens)
                }
                var attended = [Float](repeating: 0, count: rows * headDim)
                cblas_sgemm(
                    CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    Int32(rows), Int32(headDim), Int32(tokens),
                    1, scores, Int32(tokens),
                    values, Int32(headDim),
                    0, &attended, Int32(headDim)
                )
                for row in 0..<rows {
                    for d in 0..<headDim {
                        output[queryStart + row][base + d] = attended[row * headDim + d]
                    }
                }
                queryStart += rows
            }
        }
        return output
    }

    /// The scalar definition of `attentionBatched`, kept as the oracle the
    /// batched form is tested against. Never called by `encode`.
    static func attentionScalar(
        q: [[Float]], k: [[Float]], v: [[Float]],
        heads: Int, headDim: Int, scale: Float
    ) -> [[Float]] {
        let tokens = q.count
        let hidden = heads * headDim
        var attention = [[Float]](
            repeating: [Float](repeating: 0, count: hidden), count: tokens
        )
        for h in 0..<heads {
            let base = h * headDim
            for n in 0..<tokens {
                var logits = [Float](repeating: 0, count: tokens)
                var maxLogit: Float = -Float.infinity
                for m in 0..<tokens {
                    var dot: Float = 0
                    for d in 0..<headDim { dot += q[n][base + d] * k[m][base + d] }
                    let value = dot * scale
                    logits[m] = value
                    maxLogit = max(maxLogit, value)
                }
                var sum: Float = 0
                for m in 0..<tokens {
                    logits[m] = expf(logits[m] - maxLogit)
                    sum += logits[m]
                }
                let inverse = 1 / sum
                for m in 0..<tokens {
                    let weight = logits[m] * inverse
                    for d in 0..<headDim {
                        attention[n][base + d] += weight * v[m][base + d]
                    }
                }
            }
        }
        return attention
    }

    /// A weight whose stored shape must be exactly `[rows, columns]`.
    private func validatedMatrix(_ name: String, rows: Int, columns: Int) throws -> [Float] {
        let shape = try weights.shape(name)
        guard shape == [rows, columns] else {
            throw NemoChonkForwardError.shapeMismatch(
                "\(name) is \(shape), expected [\(rows), \(columns)]"
            )
        }
        let values = try weights.matrix(name)
        guard values.count == rows * columns else {
            throw NemoChonkForwardError.shapeMismatch(
                "\(name) decoded \(values.count) values, expected \(rows * columns)"
            )
        }
        return values
    }

    /// A weight whose stored shape must be exactly `[count]`.
    private func validatedVector(_ name: String, count: Int) throws -> [Float] {
        let shape = try weights.shape(name)
        guard shape == [count] else {
            throw NemoChonkForwardError.shapeMismatch(
                "\(name) is \(shape), expected [\(count)]"
            )
        }
        let values = try weights.vector(name)
        guard values.count == count else {
            throw NemoChonkForwardError.shapeMismatch(
                "\(name) decoded \(values.count) values, expected \(count)"
            )
        }
        return values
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
        guard heads > 0, hidden % heads == 0 else {
            throw NemoChonkForwardError.shapeMismatch(
                "vision tower: hidden size \(hidden) is not divisible by \(heads) heads"
            )
        }
        let headDim = hidden / heads
        guard headDim == Self.ropeHeadDim else {
            throw NemoChonkForwardError.shapeMismatch(
                "vision tower: head width \(headDim) is not the \(Self.ropeHeadDim) the 2D RoPE implements"
            )
        }
        let intermediate = config.intermediateSize
        try NemoChonkVisionPixels.validate(grid)
        let (patchCount, patchOverflow) = grid.patchRows.multipliedReportingOverflow(
            by: grid.patchColumns
        )
        guard !patchOverflow else {
            throw NemoChonkForwardError.shapeMismatch(
                "vision tower: \(grid.tokenRows)x\(grid.tokenColumns) patch count does not fit"
            )
        }
        guard patches.count == patchCount else {
            throw NemoChonkVisionError.spanLengthMismatch(
                image: 0, expected: patchCount, actual: patches.count
            )
        }
        let patchShape = try weights.shape("vision_encoder.patch_conv.weight")
        let patchColumns = NemoChonkConfig.saturatingProduct([
            config.numChannels, config.patchSize, config.patchSize,
        ])
        guard patchShape == [hidden, config.numChannels, config.patchSize, config.patchSize] else {
            throw NemoChonkForwardError.shapeMismatch(
                "vision_encoder.patch_conv.weight is \(patchShape), expected "
                    + "[\(hidden), \(config.numChannels), \(config.patchSize), \(config.patchSize)]"
            )
        }
        for (index, row) in patches.enumerated() where row.count != patchColumns {
            throw NemoChonkForwardError.shapeMismatch(
                "vision tower: patch \(index) is \(row.count) wide, expected \(patchColumns)"
            )
        }
        let patchWeight = try weights.matrix("vision_encoder.patch_conv.weight")
        guard patchWeight.count == hidden * patchColumns else {
            throw NemoChonkForwardError.shapeMismatch(
                "vision_encoder.patch_conv.weight decoded \(patchWeight.count) values, expected \(hidden * patchColumns)"
            )
        }

        // 1. Patch embedding: x0 = bf16(P . Wpatch^T), then ln_pre.
        var x = try Self.linearBatched(
            patches, weight: patchWeight, rows: hidden, columns: patchColumns
        ).map { row in row.map { NemoChonkElement.roundToBF16($0) } }
        let lnPre = try validatedVector("vision_encoder.ln_pre.weight", count: hidden)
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
            let attentionNorm = try validatedVector(
                "\(prefix).attention_norm.weight", count: hidden
            )
            let ffnNorm = try validatedVector("\(prefix).ffn_norm.weight", count: hidden)
            let wq = try validatedMatrix("\(prefix).attention.wq.weight", rows: hidden, columns: hidden)
            let wk = try validatedMatrix("\(prefix).attention.wk.weight", rows: hidden, columns: hidden)
            let wv = try validatedMatrix("\(prefix).attention.wv.weight", rows: hidden, columns: hidden)
            let wo = try validatedMatrix("\(prefix).attention.wo.weight", rows: hidden, columns: hidden)
            let w1 = try validatedMatrix(
                "\(prefix).feed_forward.w1.weight", rows: intermediate, columns: hidden
            )
            let w3 = try validatedMatrix(
                "\(prefix).feed_forward.w3.weight", rows: intermediate, columns: hidden
            )
            let w2 = try validatedMatrix(
                "\(prefix).feed_forward.w2.weight", rows: hidden, columns: intermediate
            )

            // a = RMSNorm_attention_norm(x)
            let a = x.map { Self.rmsNormVariantB($0, weight: attentionNorm, eps: textNormEps) }
            // q, k, v = bf16(a . W^T), then RoPE on q and k.
            var q = try Self.linearBatched(a, weight: wq, rows: hidden, columns: hidden)
            var k = try Self.linearBatched(a, weight: wk, rows: hidden, columns: hidden)
            var v = try Self.linearBatched(a, weight: wv, rows: hidden, columns: hidden)
            for n in 0..<patchCount {
                for i in 0..<hidden {
                    q[n][i] = NemoChonkElement.roundToBF16(q[n][i])
                    k[n][i] = NemoChonkElement.roundToBF16(k[n][i])
                    v[n][i] = NemoChonkElement.roundToBF16(v[n][i])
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
            let attention = try Self.attentionBatched(
                q: q, k: k, v: v, heads: heads, headDim: headDim, scale: scale
            )
            // out = bf16(o . Wo^T); h = bf16(x + Attention(a))
            let outRows = try Self.linearBatched(
                attention, weight: wo, rows: hidden, columns: hidden
            )
            for n in 0..<patchCount {
                for i in 0..<hidden {
                    let o = NemoChonkElement.roundToBF16(outRows[n][i])
                    x[n][i] = NemoChonkElement.roundToBF16(x[n][i] + o)
                }
            }
            // f = RMSNorm_ffn_norm(h); FFN; x' = bf16(h + FFN(f))
            let f = x.map { Self.rmsNormVariantB($0, weight: ffnNorm, eps: textNormEps) }
            let gateRows = try Self.linearBatched(
                f, weight: w1, rows: intermediate, columns: hidden
            )
            let upRows = try Self.linearBatched(
                f, weight: w3, rows: intermediate, columns: hidden
            )
            var mixed = [[Float]](repeating: [Float](repeating: 0, count: intermediate),
                                   count: patchCount)
            for n in 0..<patchCount {
                for i in 0..<intermediate {
                    let g = NemoChonkElement.roundToBF16(gateRows[n][i])
                    let u = NemoChonkElement.roundToBF16(upRows[n][i])
                    let s = NemoChonkElement.roundToBF16(g / (1 + expf(-g)))
                    mixed[n][i] = NemoChonkElement.roundToBF16(s * u)
                }
            }
            let outRow = try Self.linearBatched(
                mixed, weight: w2, rows: hidden, columns: intermediate
            )
            for n in 0..<patchCount {
                for i in 0..<hidden {
                    x[n][i] = NemoChonkElement.roundToBF16(
                        x[n][i] + NemoChonkElement.roundToBF16(outRow[n][i])
                    )
                }
            }
        }

        // 3. pre_mm_projector_norm, then the 2x2 patch merger.
        let preNorm = try validatedVector("pre_mm_projector_norm.weight", count: hidden)
        for n in 0..<patchCount {
            x[n] = Self.rmsNormVariantB(x[n], weight: preNorm, eps: textNormEps)
        }
        let (mergeColumns, mergeOverflow) = hidden.multipliedReportingOverflow(by: 4)
        guard !mergeOverflow else {
            throw NemoChonkForwardError.shapeMismatch("vision tower: 4x hidden does not fit")
        }
        let mergeWeight = try validatedMatrix(
            "patch_merger.merging_layer.weight", rows: hidden, columns: mergeColumns
        )
        let merged = grid.tokenRows * grid.tokenColumns
        var mergeInputs = [[Float]](
            repeating: [Float](repeating: 0, count: mergeColumns), count: merged
        )
        for I in 0..<grid.tokenRows {
            for J in 0..<grid.tokenColumns {
                // m[d*4 + di*2 + dj] = z[(2I+di)*Wp + (2J+dj)][d]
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
        let y = try Self.linearBatched(
            mergeInputs, weight: mergeWeight, rows: hidden, columns: mergeColumns
        ).map { row in row.map { NemoChonkElement.roundToBF16($0) } }

        // 4. The adapter: w_in -> GELU(tanh) -> w_out. Both widths come from
        // the stored shapes, which were validated: w_in is [adapter][hidden]
        // and w_out is [text][adapter].
        let wInShape = try weights.shape("vision_language_adapter.w_in.weight")
        guard wInShape.count == 2, wInShape[1] == hidden, wInShape[0] > 0 else {
            throw NemoChonkForwardError.shapeMismatch(
                "vision_language_adapter.w_in.weight is \(wInShape), expected [adapter, \(hidden)]"
            )
        }
        let adapterWidth = wInShape[0]
        let wIn = try validatedMatrix(
            "vision_language_adapter.w_in.weight", rows: adapterWidth, columns: hidden
        )
        let wOutShape = try weights.shape("vision_language_adapter.w_out.weight")
        guard wOutShape.count == 2, wOutShape[1] == adapterWidth, wOutShape[0] > 0 else {
            throw NemoChonkForwardError.shapeMismatch(
                "vision_language_adapter.w_out.weight is \(wOutShape), expected [text, \(adapterWidth)]"
            )
        }
        let textWidth = wOutShape[0]
        let wOut = try validatedMatrix(
            "vision_language_adapter.w_out.weight", rows: textWidth, columns: adapterWidth
        )
        let t = try Self.linearBatched(y, weight: wIn, rows: adapterWidth, columns: hidden)
        let g = t.map { row in row.map { NemoChonkElement.roundToBF16(Self.geluTanh($0)) } }
        let e = try Self.linearBatched(g, weight: wOut, rows: textWidth, columns: adapterWidth)
        return e.map { row in row.map { NemoChonkElement.roundToBF16($0) } }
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

// MARK: - What a picture costs

/// The host vision tower's measured cost as a function of the patch count.
///
/// Solves `fixed + perToken * t + perTokenSquared * t^2`, the same shape
/// `DeepSeekV41VisionCostModel` uses. The constants are the least-squares fit
/// over four measured points on the published checkpoint (`NEMOCHONK_SUPPORT_PLAN.md`,
/// `testWhatTheVisionTowerCostsOnThePublishedCheckpoint`): 16 patches 0.197 s,
/// 64 0.395 s, 1,444 7.642 s and 4,144 26.978 s. The fit predicts 7.64 s and
/// 26.98 s at the last two and 123.8 s at the 12,100-patch maximum. The first
/// image of a session additionally pays a one-time BF16->Float decode of the
/// 3.3 GB tower (~0.73 s, measured as 0.865 s at 4 patches).
///
/// A model of a machine class, not a promise; the estimate is shown as an
/// approximation and never used to refuse anything.
nonisolated public struct NemoChonkVisionCostModel: Sendable, Equatable {
    public let fixed: Double
    public let perToken: Double
    public let perTokenSquared: Double

    public init(fixed: Double, perToken: Double, perTokenSquared: Double) {
        self.fixed = fixed
        self.perToken = perToken
        self.perTokenSquared = perTokenSquared
    }

    public static let measured = NemoChonkVisionCostModel(
        fixed: 0.114,
        perToken: 0.00453,
        perTokenSquared: 4.70e-7
    )

    public func seconds(patchTokens: Int) -> Double {
        let tokens = Double(max(0, patchTokens))
        return fixed + perToken * tokens + perTokenSquared * tokens * tokens
    }
}

/// What an attachment will cost this family, priced from the grid rule alone
/// (no weight is read).
///
/// The return types are the protocol-neutral `DeepSeekV41VisionPricing`
/// shapes: they carry patch count, grid, span positions and seconds, and the
/// same types reach the composer chip and `/v1/models`'s `vision_cost` block.
nonisolated public enum NemoChonkVisionPricing {
    public typealias Estimate = DeepSeekV41VisionPricing.Estimate
    public typealias Bounds = DeepSeekV41VisionPricing.Bounds

    /// What one image of this size is expected to cost.
    public static func estimate(
        width: Int,
        height: Int,
        costModel: NemoChonkVisionCostModel = .measured
    ) -> Estimate? {
        guard let grid = try? NemoChonkVisionPixels.grid(width: width, height: height) else {
            return nil
        }
        let patchCount = grid.patchRows * grid.patchColumns
        guard patchCount > 0 else { return nil }
        return Estimate(
            patchTokens: patchCount,
            columns: grid.tokenColumns,
            rows: grid.tokenRows,
            spanPositions: grid.promptTokens,
            seconds: costModel.seconds(patchTokens: patchCount)
        )
    }

    /// What ONE attachment can cost, at either end of the images this
    /// checkpoint accepts: a 1x1-cell grid (2x2 patches, 2 prompt positions)
    /// up to the 55x55-cell maximum (110x110 patches, 3,080 positions).
    public static func bounds(
        costModel: NemoChonkVisionCostModel = .measured
    ) -> Bounds {
        let smallest = NemoChonkVisionGrid(tokenRows: 1, tokenColumns: 1)
        let largest = NemoChonkVisionGrid(
            tokenRows: NemoChonkVisionPixels.maxTokenSide,
            tokenColumns: NemoChonkVisionPixels.maxTokenSide
        )
        let smallestPatches = smallest.patchRows * smallest.patchColumns
        let largestPatches = largest.patchRows * largest.patchColumns
        return Bounds(
            minPatchTokens: smallestPatches,
            maxPatchTokens: largestPatches,
            minSpanPositions: smallest.promptTokens,
            maxSpanPositions: largest.promptTokens,
            minSeconds: costModel.seconds(patchTokens: smallestPatches),
            maxSeconds: costModel.seconds(patchTokens: largestPatches)
        )
    }
}
