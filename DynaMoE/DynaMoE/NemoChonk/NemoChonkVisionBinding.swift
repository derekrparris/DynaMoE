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
    public static func pricedPromptTokens(
        promptTokenIds: [UInt32], grids: [NemoChonkVisionGrid], imageTokenID: Int
    ) -> Int {
        let marker = UInt32(clamping: imageTokenID)
        let placeholders = promptTokenIds.reduce(0) { $0 + ($1 == marker ? 1 : 0) }
        let expanded = grids.reduce(0) { $0 + $1.promptTokens }
        return promptTokenIds.count - placeholders + expanded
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
