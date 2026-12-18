//
//  DeepSeekV41TurnImages.swift
//  DynaMoE
//
//  Phase: DeepSeek V4.1 vision, the composer's image path (slice #38)
//
//  The two halves of carrying an attachment into a turn, split so the engine can
//  provision its cache before the tower runs: `price` answers "how many prompt
//  positions will this become" from the resize plan alone, and `bind` runs the
//  tower and puts its rows at the placeholder positions. Both fail closed, because
//  every way they can go wrong (no tower, a placeholder with no image, an image
//  with no placeholder, a row list that does not match its grid) would otherwise
//  reach the model as a plausible but wrong prompt.
//

import Foundation

nonisolated public enum DeepSeekV41TurnImageError: LocalizedError, Equatable {
    case noTower(images: Int)
    case malformedImage(index: Int)
    case placeholderCountMismatch(images: Int, placeholders: Int)
    case bindingFailed(unusedImages: Int, unfilledPlaceholders: Int)
    /// A prompt that already carries its spans, whose recorded layout does not
    /// describe the ids it holds. Named rather than tolerated: the alternative is
    /// rows landing on one picture's span from another's encode.
    case carriedSpanMismatch(reason: String)
    case carriedSpanCountMismatch(spans: Int, images: Int)

    public var errorDescription: String? {
        switch self {
        case .noTower(let images):
            let noun = images == 1 ? "the attached image" : "the \(images) attached images"
            return "This checkpoint publishes no vision tower, so it cannot see \(noun)."
        case .malformedImage(let index):
            return "Image \(index + 1) decoded to a buffer that does not match its size."
        case .placeholderCountMismatch(let images, let placeholders):
            return "The prompt has \(placeholders) image placeholder(s) for \(images) image(s), "
                + "so the rows would land at the wrong positions."
        case .bindingFailed(let unusedImages, let unfilledPlaceholders):
            return "The image rows could not be bound: \(unusedImages) image(s) unused, "
                + "\(unfilledPlaceholders) placeholder(s) unfilled."
        case .carriedSpanMismatch(let reason):
            return "This continuation's image layout does not match its prompt: \(reason)."
        case .carriedSpanCountMismatch(let spans, let images):
            return "This continuation records \(spans) image span(s) for \(images) attached image(s)."
        }
    }
}

nonisolated public enum DeepSeekV41TurnImages {

    /// What the attachments will cost the prompt, before any weight is read.
    public struct Price: Sendable, Equatable {
        /// The prompt length once every placeholder is replaced by its span.
        public let promptTokens: Int
        /// Positions the spans add beyond the placeholders they replace.
        public let extraPositions: Int
        /// Per-image pricing for the images this call PRICED, in prompt order.
        ///
        /// `priceMixed` prices only the NEW images (the ones still bare
        /// placeholders after the carried prefix), so its `estimates` holds
        /// those and not the carried ones. `seconds` is the sum of this array,
        /// and neither is read by the engine today.
        public let estimates: [DeepSeekV41VisionPricing.Estimate]

        public var seconds: Double {
            estimates.reduce(0) { $0 + $1.seconds }
        }
    }

    /// Prices the attachments and checks that the prompt agrees with them.
    ///
    /// The tower is not needed: `DeepSeekV41VisionLayout.fit` is the same function
    /// the encode uses, so the length it returns is the length the bind produces.
    /// That is what lets the engine provision its KV cache for the expanded prompt
    /// before deciding whether it can afford it.
    public static func price(
        tokenIds: [UInt32],
        images: [DeepSeekV41ImageInput],
        spec: DeepSeekV41VisionSpec?,
        costModel: DeepSeekV41VisionCostModel = .measured
    ) throws -> Price {
        // A model with no tower prices nothing, but it must still refuse pixels:
        // dropping them would answer a question about a picture nobody saw.
        guard let spec else {
            guard images.isEmpty else {
                throw DeepSeekV41TurnImageError.noTower(images: images.count)
            }
            return Price(promptTokens: tokenIds.count, extraPositions: 0, estimates: [])
        }
        // A placeholder with no picture is a prompt-assembly bug, and it stays one
        // even when no picture was supplied at all: expanding it would leave an
        // image token whose row set never existed.
        let marker = UInt32(clamping: spec.imageTokenID)
        let placeholders = tokenIds.filter { $0 == marker }.count
        guard placeholders == images.count else {
            throw DeepSeekV41TurnImageError.placeholderCountMismatch(
                images: images.count, placeholders: placeholders
            )
        }
        guard !images.isEmpty else {
            return Price(promptTokens: tokenIds.count, extraPositions: 0, estimates: [])
        }
        var estimates: [DeepSeekV41VisionPricing.Estimate] = []
        estimates.reserveCapacity(images.count)
        for (index, image) in images.enumerated() {
            guard image.isWellFormed else {
                throw DeepSeekV41TurnImageError.malformedImage(index: index)
            }
            guard let estimate = DeepSeekV41VisionPricing.estimate(
                width: image.width, height: image.height, spec: spec, costModel: costModel
            ) else {
                throw DeepSeekV41TurnImageError.malformedImage(index: index)
            }
            estimates.append(estimate)
        }
        let spanPositions = estimates.reduce(0) { $0 + $1.spanPositions }
        // Every placeholder is already one token and is replaced by its whole span.
        let extra = spanPositions - images.count
        return Price(
            promptTokens: tokenIds.count + extra,
            extraPositions: extra,
            estimates: estimates
        )
    }

    /// Runs the tower for each attachment and binds its rows to the placeholders.
    ///
    /// `encode` is the tower call itself (`DeepSeekV41Runtime.imageSpan`), passed in
    /// so the binding can be tested without 970 MB of weights. The result is what
    /// the turn loop wants: the expanded ids, a position -> residual row map, and
    /// the range each image occupies — the last of which is what a continuation
    /// hands back so the NEXT turn can put the same rows at the same positions.
    public static func bind(
        tokenIds: [UInt32],
        images: [DeepSeekV41ImageInput],
        spec: DeepSeekV41VisionSpec?,
        rowWidth: Int,
        encode: (DeepSeekV41ImageInput) throws -> DeepSeekV41ImagePrompt.ImageSpan
    ) throws -> (tokenIds: [UInt32], rows: [Int: [Float]], spans: [Range<Int>]) {
        guard !images.isEmpty else { return (tokenIds, [:], []) }
        guard let spec else { throw DeepSeekV41TurnImageError.noTower(images: images.count) }
        var spans: [DeepSeekV41ImagePrompt.ImageSpan] = []
        spans.reserveCapacity(images.count)
        for (index, image) in images.enumerated() {
            guard image.isWellFormed else {
                throw DeepSeekV41TurnImageError.malformedImage(index: index)
            }
            spans.append(try encode(image))
        }
        let plan = try DeepSeekV41ImagePrompt.expand(
            tokenIds: tokenIds,
            spans: spans,
            imageTokenID: spec.imageTokenID,
            rowWidth: rowWidth
        )
        guard plan.report.unusedImageCount == 0,
              plan.report.unfilledPlaceholderCount == 0 else {
            throw DeepSeekV41TurnImageError.bindingFailed(
                unusedImages: plan.report.unusedImageCount,
                unfilledPlaceholders: plan.report.unfilledPlaceholderCount
            )
        }
        return (plan.tokenIds, plan.rows, plan.spans)
    }

    /// Prices a prompt that carries SOME of its images already expanded and the
    /// rest as bare placeholders — a continuation whose previous step called
    /// `view_image`.
    ///
    /// The carried ranges are validated exactly as `priceCarried` validates them,
    /// and every placeholder OUTSIDE those ranges must belong to one of the new
    /// images. A placeholder inside or before a carried range is refused: its
    /// span would have to be inserted in the middle of an existing one, shifting
    /// every row after it.
    public static func priceMixed(
        tokenIds: [UInt32],
        images: [DeepSeekV41ImageInput],
        carriedRanges: [Range<Int>],
        spec: DeepSeekV41VisionSpec?,
        costModel: DeepSeekV41VisionCostModel = .measured
    ) throws -> Price {
        guard let spec else {
            guard images.isEmpty else {
                throw DeepSeekV41TurnImageError.noTower(images: images.count)
            }
            return Price(promptTokens: tokenIds.count, extraPositions: 0, estimates: [])
        }
        guard !carriedRanges.isEmpty else {
            return try price(
                tokenIds: tokenIds, images: images, spec: spec, costModel: costModel
            )
        }
        _ = try validateCarried(
            tokenIds: tokenIds, ranges: carriedRanges, spec: spec, claimAll: false
        )
        guard images.count >= carriedRanges.count else {
            throw DeepSeekV41TurnImageError.carriedSpanCountMismatch(
                spans: carriedRanges.count, images: images.count
            )
        }
        let marker = UInt32(clamping: spec.imageTokenID)
        let newImages = Array(images[carriedRanges.count...])
        let lastCarriedEnd = carriedRanges.map(\.upperBound).max() ?? 0
        let placeholdersAfter = tokenIds[lastCarriedEnd...].filter { $0 == marker }.count
        guard placeholdersAfter == newImages.count else {
            throw DeepSeekV41TurnImageError.placeholderCountMismatch(
                images: newImages.count, placeholders: placeholdersAfter
            )
        }
        // The same coverage rule `bindMixed` closes with: a stray marker before
        // the carried range is not counted above and would be copied verbatim
        // into the expansion, so refuse it here too rather than price a prompt
        // that cannot be bound.
        let covered = carriedRanges.reduce(0) { $0 + $1.count } + newImages.count
        let markersInPrompt = tokenIds.reduce(0) { $0 + ($1 == marker ? 1 : 0) }
        guard markersInPrompt == covered else {
            throw DeepSeekV41TurnImageError.carriedSpanMismatch(
                reason: "the prompt carries \(markersInPrompt) image token(s) but its spans cover "
                    + "\(covered): an image token outside a span would run as ordinary text"
            )
        }
        var estimates: [DeepSeekV41VisionPricing.Estimate] = []
        estimates.reserveCapacity(newImages.count)
        for (index, image) in newImages.enumerated() {
            guard image.isWellFormed else {
                throw DeepSeekV41TurnImageError.malformedImage(index: carriedRanges.count + index)
            }
            guard let estimate = DeepSeekV41VisionPricing.estimate(
                width: image.width, height: image.height, spec: spec, costModel: costModel
            ) else {
                throw DeepSeekV41TurnImageError.malformedImage(index: carriedRanges.count + index)
            }
            estimates.append(estimate)
        }
        let spanPositions = estimates.reduce(0) { $0 + $1.spanPositions }
        let extra = spanPositions - newImages.count
        // The carried spans are already in the prompt; only the new ones grow it.
        return Price(
            promptTokens: tokenIds.count + extra,
            extraPositions: extra,
            estimates: estimates
        )
    }

    /// Binds rows for a prompt that carries some spans already and expands the
    /// rest. The mixed sibling of `bind` / `place`.
    ///
    /// `carriedSpans` are the already-encoded spans for `carriedRanges`, in the
    /// same order — the digest-keyed encodes `place` would have used. The new
    /// images are the tail of `images` (`images[carriedRanges.count...]`), which
    /// is what makes `images` the full list in prompt order.
    ///
    /// Returns the SAME ids it was given (the carried spans are not rewritten),
    /// the rows for every image position, and the full span list in prompt order
    /// — carried ranges first, then the newly expanded ones — so the next
    /// continuation can carry all of them and fall back to `place`.
    public static func bindMixed(
        tokenIds: [UInt32],
        images: [DeepSeekV41ImageInput],
        carriedRanges: [Range<Int>],
        carriedSpans: [DeepSeekV41ImagePrompt.ImageSpan],
        spec: DeepSeekV41VisionSpec?,
        rowWidth: Int,
        encode: (DeepSeekV41ImageInput) throws -> DeepSeekV41ImagePrompt.ImageSpan
    ) throws -> (tokenIds: [UInt32], rows: [Int: [Float]], spans: [Range<Int>]) {
        guard !carriedRanges.isEmpty else {
            return try bind(
                tokenIds: tokenIds, images: images, spec: spec, rowWidth: rowWidth, encode: encode
            )
        }
        guard let spec else { throw DeepSeekV41TurnImageError.noTower(images: images.count) }
        guard images.count >= carriedRanges.count else {
            throw DeepSeekV41TurnImageError.carriedSpanCountMismatch(
                spans: carriedRanges.count, images: images.count
            )
        }
        guard carriedSpans.count == carriedRanges.count else {
            throw DeepSeekV41TurnImageError.carriedSpanCountMismatch(
                spans: carriedRanges.count, images: carriedSpans.count
            )
        }
        let carriedCounts = try validateCarried(
            tokenIds: tokenIds, ranges: carriedRanges, spec: spec, claimAll: false
        )
        let marker = UInt32(clamping: spec.imageTokenID)
        let lastCarriedEnd = carriedRanges.map(\.upperBound).max() ?? 0

        // Rows for the carried positions, from the encodes the caller holds. The
        // recorded length and the encoded one have to agree, exactly as `place`
        // checks: a stale span would shift every row after it.
        var rows: [Int: [Float]] = [:]
        for (index, range) in carriedRanges.enumerated() {
            let span = carriedSpans[index]
            // A span whose row list does not match its own grid is a decoder bug,
            // not a layout to place — the same check `place` makes.
            guard span.rows.count == span.tokenCount else {
                throw DeepSeekV41ImagePromptError.spanLengthMismatch(
                    image: index, expected: span.tokenCount, actual: span.rows.count
                )
            }
            guard span.tokenCount == carriedCounts[index] else {
                throw DeepSeekV41TurnImageError.carriedSpanMismatch(
                    reason: "image \(index + 1) encodes \(span.tokenCount) positions but the prompt's "
                        + "span is \(carriedCounts[index]) long"
                )
            }
            for (position, row) in span.rows.enumerated() where row.count != rowWidth {
                throw DeepSeekV41ImagePromptError.rowWidthMismatch(
                    image: index, position: position, expected: rowWidth, actual: row.count
                )
            }
            let start = range.lowerBound
            for (offset, row) in span.rows.enumerated() {
                rows[start + offset] = row
            }
        }

        // The new images' spans, encoded in prompt order.
        var newSpans: [DeepSeekV41ImagePrompt.ImageSpan] = []
        newSpans.reserveCapacity(images.count - carriedRanges.count)
        for (offset, image) in images[carriedRanges.count...].enumerated() {
            guard image.isWellFormed else {
                throw DeepSeekV41TurnImageError.malformedImage(index: carriedRanges.count + offset)
            }
            newSpans.append(try encode(image))
        }

        // Walk the prompt once: copy carried ranges verbatim, expand each
        // placeholder after them with the next new span.
        var out: [UInt32] = []
        out.reserveCapacity(tokenIds.count + newSpans.reduce(0) { $0 + max(0, $1.tokenCount - 1) })
        var spans: [Range<Int>] = carriedRanges
        var next = 0
        var position = 0
        var carriedIndex = 0
        while position < tokenIds.count {
            if carriedIndex < carriedRanges.count,
               position == carriedRanges[carriedIndex].lowerBound {
                let range = carriedRanges[carriedIndex]
                out.append(contentsOf: tokenIds[range])
                position = range.upperBound
                carriedIndex += 1
                continue
            }
            let id = tokenIds[position]
            if id == marker, position >= lastCarriedEnd, next < newSpans.count {
                let span = newSpans[next]
                next += 1
                let start = out.count
                out.append(contentsOf: Array(repeating: marker, count: span.tokenCount))
                for (offset, row) in span.rows.enumerated() {
                    rows[start + offset] = row
                }
                spans.append(start..<out.count)
                position += 1
                continue
            }
            out.append(id)
            position += 1
        }
        guard next == newSpans.count else {
            throw DeepSeekV41TurnImageError.bindingFailed(
                unusedImages: newSpans.count - next, unfilledPlaceholders: 0
            )
        }
        // Every image token in the result must be covered by a span, the same
        // invariant `Inkling2ImagePrompt.placeAndExpand` closes with. A stray
        // marker BEFORE the carried range slips past `validateCarried(claimAll:
        // false)` and `priceMixed` (which only counts placeholders after
        // `lastCarriedEnd`), and the walk above copies it verbatim — so without
        // this the function would return a prompt holding an unexpanded image
        // token. The engine's `bound.tokenIds.count == pricedPromptTokens` guard
        // catches it and fails closed, but `bindMixed` is public and tested
        // directly, so it must refuse on its own.
        let covered = spans.reduce(0) { $0 + $1.count }
        let markersInPrompt = out.reduce(0) { $0 + ($1 == marker ? 1 : 0) }
        guard markersInPrompt == covered else {
            throw DeepSeekV41TurnImageError.carriedSpanMismatch(
                reason: "the prompt carries \(markersInPrompt) image token(s) but its spans cover "
                    + "\(covered): an image token outside a span would run as ordinary text"
            )
        }
        return (out, rows, spans)
    }

    /// Checks a prompt whose spans a previous turn already expanded, without
    /// reading a weight.
    ///
    /// A continuation reuses the previous turn's prompt ids verbatim — that is what
    /// keeps the pinned prefix byte-identical — so it carries the expanded spans
    /// with them. Nothing about those ids says how many pictures produced them, so
    /// the checks that `price` makes from a marker count have to be made from the
    /// recorded layout instead: every span in bounds and on the checkpoint's image
    /// token, and the layout accounting for EVERY image token the prompt holds. A
    /// prompt with an image token the layout does not claim is the one failure that
    /// reads as "the model answered about something else", so it is refused here,
    /// before a runtime is built.
    ///
    /// Returns the prompt length, which is what the cache is provisioned for.
    public static func priceCarried(
        tokenIds: [UInt32],
        ranges: [Range<Int>],
        spec: DeepSeekV41VisionSpec?
    ) throws -> Int {
        guard !ranges.isEmpty else { return tokenIds.count }
        guard let spec else {
            throw DeepSeekV41TurnImageError.noTower(images: ranges.count)
        }
        _ = try validateCarried(tokenIds: tokenIds, ranges: ranges, spec: spec)
        return tokenIds.count
    }

    /// Puts already-encoded spans back at the positions a previous turn recorded.
    ///
    /// The ids are not rewritten: they already hold the span, and replacing them
    /// with the same tokens is only a way to lose the rest of the prompt.
    public static func place(
        tokenIds: [UInt32],
        spans: [DeepSeekV41ImagePrompt.ImageSpan],
        at ranges: [Range<Int>],
        spec: DeepSeekV41VisionSpec?,
        rowWidth: Int
    ) throws -> (tokenIds: [UInt32], rows: [Int: [Float]]) {
        guard !ranges.isEmpty else { return (tokenIds, [:]) }
        guard let spec else {
            throw DeepSeekV41TurnImageError.noTower(images: ranges.count)
        }
        guard spans.count == ranges.count else {
            throw DeepSeekV41TurnImageError.carriedSpanCountMismatch(
                spans: ranges.count, images: spans.count
            )
        }
        let counts = try validateCarried(tokenIds: tokenIds, ranges: ranges, spec: spec)
        var rows: [Int: [Float]] = [:]
        for (index, span) in spans.enumerated() {
            guard span.rows.count == span.tokenCount else {
                throw DeepSeekV41ImagePromptError.spanLengthMismatch(
                    image: index, expected: span.tokenCount, actual: span.rows.count
                )
            }
            // The recorded length and the encoded one have to agree: a stale span
            // (an encode from a different grid) would shift every row after it.
            guard span.tokenCount == counts[index] else {
                throw DeepSeekV41TurnImageError.carriedSpanMismatch(
                    reason: "image \(index + 1) encodes \(span.tokenCount) positions but the prompt's "
                        + "span is \(counts[index]) long"
                )
            }
            for (position, row) in span.rows.enumerated() {
                guard row.count == rowWidth else {
                    throw DeepSeekV41ImagePromptError.rowWidthMismatch(
                        image: index, position: position, expected: rowWidth, actual: row.count
                    )
                }
            }
            let start = ranges[index].lowerBound
            for (offset, row) in span.rows.enumerated() {
                rows[start + offset] = row
            }
        }
        return (tokenIds, rows)
    }

    /// The shared half of the carried-prompt entry points: every span is in
    /// bounds and holds the image token, and — when `claimAll` — the prompt
    /// carries no image token the layout does not claim.
    ///
    /// `claimAll` is false for the MIXED path only: a continuation whose previous
    /// step called `view_image` carries its earlier spans expanded and leaves the
    /// new pictures as bare placeholders after them, so an unclaimed image token
    /// is expected there and is what `bindMixed` expands. Every other caller
    /// keeps the strict rule, which is what makes "the model answered about
    /// something else" impossible for a plain carried prompt.
    private static func validateCarried(
        tokenIds: [UInt32],
        ranges: [Range<Int>],
        spec: DeepSeekV41VisionSpec,
        claimAll: Bool = true
    ) throws -> [Int] {
        let marker = UInt32(clamping: spec.imageTokenID)
        var counts: [Int] = []
        counts.reserveCapacity(ranges.count)
        var claimed = 0
        var previousUpper = 0
        for (index, range) in ranges.enumerated() {
            guard !range.isEmpty else {
                throw DeepSeekV41TurnImageError.carriedSpanMismatch(
                    reason: "image \(index + 1) has an empty span"
                )
            }
            guard range.lowerBound >= 0, range.upperBound <= tokenIds.count else {
                throw DeepSeekV41TurnImageError.carriedSpanMismatch(
                    reason: "image \(index + 1) claims positions \(range.lowerBound)..<"
                        + "\(range.upperBound) of a \(tokenIds.count)-token prompt"
                )
            }
            guard range.lowerBound >= previousUpper else {
                throw DeepSeekV41TurnImageError.carriedSpanMismatch(
                    reason: "image \(index + 1) starts at \(range.lowerBound), before the previous "
                        + "span ended at \(previousUpper)"
                )
            }
            previousUpper = range.upperBound
            // A span must sit on the checkpoint's own image token; anything else
            // means the recorded range describes a different prompt.
            if let stray = range.first(where: { tokenIds[$0] != marker }) {
                throw DeepSeekV41TurnImageError.carriedSpanMismatch(
                    reason: "image \(index + 1)'s span holds token \(tokenIds[stray]) at position "
                        + "\(stray), which is not the checkpoint's image token \(marker)"
                )
            }
            counts.append(range.count)
            claimed += range.count
        }
        if claimAll {
            let present = tokenIds.reduce(into: 0) { count, id in if id == marker { count += 1 } }
            guard present == claimed else {
                throw DeepSeekV41TurnImageError.carriedSpanMismatch(
                    reason: "the prompt carries \(present) image token(s) but its recorded spans claim "
                        + "\(claimed)"
                )
            }
        }
        return counts
    }
}
