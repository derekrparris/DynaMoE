//
//  NemoChonkVisionBinding.swift
//  DynaMoE
//
//  Where a turn's pictures become prompt positions: price the expansion, encode
//  each picture (or reuse its digest's rows), expand the placeholders, and
//  build the position -> row map the turn runner places.
//
//  The order matters. The expansion is priced BEFORE the tower runs: one
//  placeholder per picture becomes `ht * (wt + 1)` tokens, and the tower is
//  seconds per picture, so an impossible prompt must be refused now rather than
//  after it.
//
//  The cache is keyed `snapshot path | image sha256`, the same key Inkling 2
//  uses: a chat turn re-renders the whole conversation, so a picture that stays
//  in context would otherwise re-run the tower on every turn. A digest hit
//  skips the encode entirely; a continuation that carries spans re-places the
//  same rows at the recorded ranges and never binds a changed picture to old
//  rows (the digest is compared first).
//

import Foundation

nonisolated public enum NemoChonkVisionBindingError: Error, Equatable, CustomStringConvertible {
    case noVisionConfig
    case placeholderCountMismatch(placeholders: Int, images: Int)
    case spanCountExceedsImages(spans: Int, images: Int)
    case spanDigestMismatch(index: Int)
    case spanRowsUnavailable(index: Int)
    case promptTooLong(promptTokens: Int, available: Int)
    case promptLengthOverflow

    public var description: String {
        switch self {
        case .noVisionConfig:
            return "Mistral 5 Nano's checkpoint publishes no vision_encoder, so an attached image cannot be seen"
        case .placeholderCountMismatch(let placeholders, let images):
            return "the prompt has \(placeholders) image placeholder(s) but \(images) image(s) were attached"
        case .spanCountExceedsImages(let spans, let images):
            return "this continuation carries \(spans) image span(s) but \(images) image(s) were attached"
        case .spanDigestMismatch(let index):
            return "image \(index + 1) of this continuation is not the picture its prompt was built with"
        case .spanRowsUnavailable(let index):
            return "image \(index + 1)'s rows are no longer encoded and its pixels were not sent again"
        case .promptTooLong(let promptTokens, let available):
            return "the image-expanded prompt needs \(promptTokens) positions but the cache holds \(available)"
        case .promptLengthOverflow:
            return "the image-expanded prompt length does not fit in an Int"
        }
    }
}

/// What a turn's pictures became: the expanded prompt ids, the row each
/// `[IMG]` position takes, and the spans to record for a continuation.
nonisolated public struct NemoChonkVisionBinding: Sendable {
    public let promptTokenIds: [Int]
    public let imageRows: [Int: [Float]]
    public let spans: [NemoChonkVisionSpan]
    public let grids: [NemoChonkVisionGrid]

    public init(
        promptTokenIds: [Int], imageRows: [Int: [Float]],
        spans: [NemoChonkVisionSpan], grids: [NemoChonkVisionGrid]
    ) {
        self.promptTokenIds = promptTokenIds
        self.imageRows = imageRows
        self.spans = spans
        self.grids = grids
    }
}

nonisolated public enum NemoChonkVisionBinder {

    /// The grids a turn's pictures occupy, from their dimensions alone.
    ///
    /// This is what the expansion is priced from, before the tower runs.
    static func grids(for images: [TurnImage]) throws -> [NemoChonkVisionGrid] {
        try images.map { image in
            try NemoChonkVisionPixels.grid(width: image.width, height: image.height)
        }
    }

    /// The prompt length the expansion will produce: the prompt's own tokens
    /// minus one placeholder per picture, plus each picture's span.
    ///
    /// Re-checks the placeholder/image agreement: the count is only meaningful
    /// when each picture replaces exactly one `[IMG]`, so a prompt with a stray
    /// marker or a missing one is refused here rather than priced at a length
    /// the turn will never have.
    public static func pricedPromptTokens(
        promptTokenIds: [UInt32], grids: [NemoChonkVisionGrid], imageTokenID: Int
    ) throws -> Int {
        guard imageTokenID >= 0, let marker = UInt32(exactly: imageTokenID) else {
            throw NemoChonkVisionError.invalidImageTokenID(imageTokenID)
        }
        let placeholders = promptTokenIds.reduce(0) { $0 + ($1 == marker ? 1 : 0) }
        guard placeholders == grids.count else {
            throw NemoChonkVisionBindingError.placeholderCountMismatch(
                placeholders: placeholders, images: grids.count
            )
        }
        var expanded = 0
        for grid in grids {
            try NemoChonkVisionPixels.validate(grid)
            let (next, overflow) = expanded.addingReportingOverflow(grid.promptTokens)
            guard !overflow else { throw NemoChonkVisionBindingError.promptLengthOverflow }
            expanded = next
        }
        let (base, underflow) = promptTokenIds.count.subtractingReportingOverflow(placeholders)
        guard !underflow else { throw NemoChonkVisionBindingError.promptLengthOverflow }
        let (total, overflow) = base.addingReportingOverflow(expanded)
        guard !overflow else { throw NemoChonkVisionBindingError.promptLengthOverflow }
        return total
    }

    /// Expands the prompt and builds the position -> row map.
    ///
    /// `rows` is one row set per picture, in prompt order, each
    /// `grid.imageTokens` rows wide.
    public static func bind(
        promptTokenIds: [UInt32],
        grids: [NemoChonkVisionGrid],
        rows: [[[Float]]],
        imageTokenID: Int, breakTokenID: Int, endTokenID: Int
    ) throws -> NemoChonkVisionBinding {
        let ids = promptTokenIds.map { Int($0) }
        let expanded = try NemoChonkVisionPrompt.expand(
            promptTokenIds: ids, grids: grids,
            imageTokenID: imageTokenID, breakTokenID: breakTokenID, endTokenID: endTokenID
        )
        guard rows.count == grids.count else {
            throw NemoChonkVisionBindingError.placeholderCountMismatch(
                placeholders: grids.count, images: rows.count
            )
        }
        // Every marker in the expanded prompt must sit inside a span: a stray
        // `[IMG_BREAK]`/`[IMG_END]` in the prompt text would run as ordinary
        // text. `validate`, `place` and `placeMixed` already hold this rule;
        // `bind` was the one entry that did not.
        let markerCount = expanded.tokens.filter {
            $0 == imageTokenID || $0 == breakTokenID || $0 == endTokenID
        }.count
        let coveredPositions = expanded.ranges.reduce(0) { $0 + $1.count }
        guard markerCount == coveredPositions else {
            throw NemoChonkVisionError.imageMarkerOutsideSpans(
                markers: markerCount, covered: coveredPositions
            )
        }
        var imageRows: [Int: [Float]] = [:]
        var spans: [NemoChonkVisionSpan] = []
        for (index, grid) in grids.enumerated() {
            let range = expanded.ranges[index]
            guard rows[index].count == grid.imageTokens else {
                throw NemoChonkVisionError.spanLengthMismatch(
                    image: index, expected: grid.imageTokens, actual: rows[index].count
                )
            }
            let span = NemoChonkVisionSpan(grid: grid, range: range, rows: rows[index])
            spans.append(span)
            // The `[IMG]` positions inside the span, in grid order.
            let positions = NemoChonkVisionPixels.imagePositions(
                grid: grid, imageTokenID: imageTokenID
            )
            for (offset, position) in positions.enumerated() {
                imageRows[range.lowerBound + position] = rows[index][offset]
            }
        }
        return NemoChonkVisionBinding(
            promptTokenIds: expanded.tokens, imageRows: imageRows, spans: spans, grids: grids
        )
    }
}

// MARK: - A continuation's already-expanded prompt

nonisolated extension NemoChonkVisionBinder {

    /// Binds rows to an ALREADY-EXPANDED prompt: a continuation whose prompt
    /// carries the recorded spans rather than one placeholder per picture.
    ///
    /// The recorded ranges are validated against the prompt (each holds exactly
    /// the span its grid says, in order, and no marker sits outside a span), and
    /// the position -> row map is built from them. Nothing is re-expanded: a
    /// continuation's prompt is the previous turn's prompt plus more, so its
    /// spans are already the right length.
    ///
    /// - Parameters:
    ///   - promptTokenIds: the prompt as the caller sent it, already expanded.
    ///   - ranges: the recorded span ranges, in image order.
    ///   - grids: each picture's grid, in image order.
    ///   - rows: each picture's rows, in image order.
    public static func place(
        promptTokenIds: [UInt32],
        ranges: [Range<Int>],
        grids: [NemoChonkVisionGrid],
        rows: [[[Float]]],
        imageTokenID: Int, breakTokenID: Int, endTokenID: Int
    ) throws -> NemoChonkVisionBinding {
        guard ranges.count == grids.count else {
            throw NemoChonkVisionError.spanCountMismatch(
                spans: grids.count, ranges: ranges.count
            )
        }
        guard grids.count == rows.count else {
            throw NemoChonkVisionBindingError.placeholderCountMismatch(
                placeholders: grids.count, images: rows.count
            )
        }
        let ids = promptTokenIds.map { Int($0) }
        guard imageTokenID >= 0 else {
            throw NemoChonkVisionError.invalidImageTokenID(imageTokenID)
        }
        var spans: [NemoChonkVisionSpan] = []
        var imageRows: [Int: [Float]] = [:]
        var previousEnd = 0
        for (index, grid) in grids.enumerated() {
            try NemoChonkVisionPixels.validate(grid)
            let range = ranges[index]
            guard range.lowerBound >= 0, range.upperBound <= ids.count else {
                throw NemoChonkVisionError.spanRangeInvalid(
                    image: index, range: range, promptTokens: ids.count
                )
            }
            guard range.lowerBound >= previousEnd else {
                throw NemoChonkVisionError.spanRangeOutOfOrder(image: index)
            }
            previousEnd = range.upperBound
            guard rows[index].count == grid.imageTokens else {
                throw NemoChonkVisionError.spanLengthMismatch(
                    image: index, expected: grid.imageTokens, actual: rows[index].count
                )
            }
            let expected = NemoChonkVisionPixels.promptTokens(
                grid: grid, imageTokenID: imageTokenID,
                breakTokenID: breakTokenID, endTokenID: endTokenID
            )
            guard expected.count == range.count else {
                throw NemoChonkVisionError.spanLengthMismatch(
                    image: index, expected: expected.count, actual: range.count
                )
            }
            for (offset, token) in expected.enumerated() {
                let actual = ids[range.lowerBound + offset]
                guard actual == token else {
                    throw NemoChonkVisionError.spanTokenMismatch(
                        image: index, position: range.lowerBound + offset,
                        expected: token, actual: UInt32(actual)
                    )
                }
            }
            spans.append(NemoChonkVisionSpan(grid: grid, range: range, rows: rows[index]))
            let positions = NemoChonkVisionPixels.imagePositions(
                grid: grid, imageTokenID: imageTokenID
            )
            for (offset, position) in positions.enumerated() {
                imageRows[range.lowerBound + position] = rows[index][offset]
            }
        }
        // Every image marker in the prompt must sit inside a span: a marker
        // outside one would run as ordinary text. This is the invariant
        // `NemoChonkVisionPrompt.validate` states for a fresh expansion, and
        // `place` is where a continuation's recorded ranges are trusted.
        let markers = ids.filter {
            $0 == imageTokenID || $0 == breakTokenID || $0 == endTokenID
        }.count
        let covered = spans.reduce(0) { $0 + $1.range.count }
        guard markers == covered else {
            throw NemoChonkVisionError.imageMarkerOutsideSpans(markers: markers, covered: covered)
        }
        return NemoChonkVisionBinding(
            promptTokenIds: ids, imageRows: imageRows, spans: spans, grids: grids
        )
    }

    /// Binds rows to a prompt that already carries the first `ranges.count`
    /// pictures' spans and still has bare `[IMG]` placeholders after them for
    /// the remaining pictures (the `.mixed` layout: a continuation whose
    /// previous step called `view_image`).
    ///
    /// The carried spans are validated and copied verbatim; each bare `[IMG]`
    /// after the last carried range is expanded with the next new picture's
    /// span. `grids` and `rows` are the FULL list in prompt order: the carried
    /// pictures first, then the new ones.
    public static func placeMixed(
        promptTokenIds: [UInt32],
        ranges: [Range<Int>],
        grids: [NemoChonkVisionGrid],
        rows: [[[Float]]],
        imageTokenID: Int, breakTokenID: Int, endTokenID: Int
    ) throws -> NemoChonkVisionBinding {
        guard grids.count == rows.count else {
            throw NemoChonkVisionBindingError.placeholderCountMismatch(
                placeholders: grids.count, images: rows.count
            )
        }
        guard grids.count >= ranges.count else {
            throw NemoChonkVisionBindingError.spanCountExceedsImages(
                spans: ranges.count, images: grids.count
            )
        }
        let ids = promptTokenIds.map { Int($0) }
        guard imageTokenID >= 0 else {
            throw NemoChonkVisionError.invalidImageTokenID(imageTokenID)
        }
        let lastCarriedEnd = ranges.map(\.upperBound).max() ?? 0

        // Validate the carried spans the way `place` does.
        var spans: [NemoChonkVisionSpan] = []
        var imageRows: [Int: [Float]] = [:]
        var previousEnd = 0
        for (index, range) in ranges.enumerated() {
            let grid = grids[index]
            try NemoChonkVisionPixels.validate(grid)
            guard range.lowerBound >= 0, range.upperBound <= ids.count else {
                throw NemoChonkVisionError.spanRangeInvalid(
                    image: index, range: range, promptTokens: ids.count
                )
            }
            guard range.lowerBound >= previousEnd else {
                throw NemoChonkVisionError.spanRangeOutOfOrder(image: index)
            }
            previousEnd = range.upperBound
            guard rows[index].count == grid.imageTokens else {
                throw NemoChonkVisionError.spanLengthMismatch(
                    image: index, expected: grid.imageTokens, actual: rows[index].count
                )
            }
            let expected = NemoChonkVisionPixels.promptTokens(
                grid: grid, imageTokenID: imageTokenID,
                breakTokenID: breakTokenID, endTokenID: endTokenID
            )
            guard expected.count == range.count else {
                throw NemoChonkVisionError.spanLengthMismatch(
                    image: index, expected: expected.count, actual: range.count
                )
            }
            for (offset, token) in expected.enumerated() {
                let actual = ids[range.lowerBound + offset]
                guard actual == token else {
                    throw NemoChonkVisionError.spanTokenMismatch(
                        image: index, position: range.lowerBound + offset,
                        expected: token, actual: UInt32(actual)
                    )
                }
            }
            spans.append(NemoChonkVisionSpan(grid: grid, range: range, rows: rows[index]))
            let positions = NemoChonkVisionPixels.imagePositions(
                grid: grid, imageTokenID: imageTokenID
            )
            for (offset, position) in positions.enumerated() {
                imageRows[range.lowerBound + position] = rows[index][offset]
            }
        }

        // Walk the prompt: carried ranges are copied verbatim, every other
        // `[IMG]` AFTER the last carried range is expanded with the next new
        // picture's span.
        var out: [Int] = []
        out.reserveCapacity(ids.count)
        var nextNew = ranges.count
        var position = 0
        var carriedIndex = 0
        while position < ids.count {
            if carriedIndex < ranges.count, position == ranges[carriedIndex].lowerBound {
                let range = ranges[carriedIndex]
                out.append(contentsOf: ids[range])
                position = range.upperBound
                carriedIndex += 1
                continue
            }
            let id = ids[position]
            if id == imageTokenID, position >= lastCarriedEnd, nextNew < grids.count {
                let grid = grids[nextNew]
                try NemoChonkVisionPixels.validate(grid)
                guard rows[nextNew].count == grid.imageTokens else {
                    throw NemoChonkVisionError.spanLengthMismatch(
                        image: nextNew, expected: grid.imageTokens, actual: rows[nextNew].count
                    )
                }
                let expected = NemoChonkVisionPixels.promptTokens(
                    grid: grid, imageTokenID: imageTokenID,
                    breakTokenID: breakTokenID, endTokenID: endTokenID
                )
                let start = out.count
                out.append(contentsOf: expected)
                spans.append(NemoChonkVisionSpan(
                    grid: grid, range: start..<out.count, rows: rows[nextNew]
                ))
                let positions = NemoChonkVisionPixels.imagePositions(
                    grid: grid, imageTokenID: imageTokenID
                )
                for (offset, spanPosition) in positions.enumerated() {
                    imageRows[start + spanPosition] = rows[nextNew][offset]
                }
                nextNew += 1
                position += 1
                continue
            }
            out.append(id)
            position += 1
        }
        guard nextNew == grids.count else {
            throw NemoChonkVisionBindingError.placeholderCountMismatch(
                placeholders: nextNew - ranges.count, images: grids.count - ranges.count
            )
        }
        // Every image marker in the result must sit inside a span.
        let markers = out.filter {
            $0 == imageTokenID || $0 == breakTokenID || $0 == endTokenID
        }.count
        let covered = spans.reduce(0) { $0 + $1.range.count }
        guard markers == covered else {
            throw NemoChonkVisionError.imageMarkerOutsideSpans(markers: markers, covered: covered)
        }
        return NemoChonkVisionBinding(
            promptTokenIds: out, imageRows: imageRows, spans: spans, grids: grids
        )
    }
}
