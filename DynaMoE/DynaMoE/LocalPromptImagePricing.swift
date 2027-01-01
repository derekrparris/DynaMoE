//
//  LocalPromptImagePricing.swift
//  DynaMoE
//
//  ONE image-expanded prompt-length pricer shared by `CompletionEngine.launchTurn`
//  and the chat's local context pre-flight (`LocalContextPolicy.shouldCompact` /
//  `effectiveReplyTokens`), so a prompt carrying pictures is compared against
//  the context window at the exact position count the engine will refuse on.
//

import Foundation

nonisolated enum LocalPromptImagePricing {
    private static func isNemo(_ c: ModelConfig) -> Bool { c.isNemoChonkModel }
    private static func isInkling(_ c: ModelConfig) -> Bool { c.isInkling2Model }
    private static func isDeepSeek(_ c: ModelConfig) -> Bool { c.isDeepSeekV41Model }

    /// The prompt's length AFTER image placeholders expand into their spans,
    /// using each family's own pricing helpers (`NemoChonkVisionBinder`,
    /// `Inkling2ImageGrid.languagePositions`, `DeepSeekV41TurnImages`).
    ///
    /// `carriedImageSpans` must be the SAME `imageSpans` the
    /// `CompletionTurnRequest` will carry (`promptTokens != nil ? spans : []`):
    /// a spliced continuation's prompt is already expanded, whereas a
    /// re-encoded prompt holds one bare placeholder per image again.
    ///
    /// Throws the family's own pricing/validation errors; `launchTurn` maps
    /// them to its `CompletionLaunchError` cases exactly as before.
    static func pricedPromptTokens(
        modelConfig: ModelConfig,
        modelPath: String?,
        promptTokenIds: [UInt32],
        images: [TurnImage],
        carriedImageSpans: [TurnImageSpan],
        nemoImageTokenID: Int? = nil
    ) throws -> Int {
        if Self.isNemo(modelConfig) {
            return try nemoPricedPromptTokens(
                modelPath: modelPath,
                promptTokenIds: promptTokenIds,
                images: images,
                carriedImageSpans: carriedImageSpans,
                imageTokenID: nemoImageTokenID
            )
        }
        if Self.isInkling(modelConfig) {
            return try inklingPricedPromptTokens(
                modelPath: modelPath,
                promptTokenIds: promptTokenIds,
                images: images,
                carriedImageSpans: carriedImageSpans
            )
        }
        if Self.isDeepSeek(modelConfig) {
            return try deepSeekPricedPromptTokens(
                modelPath: modelPath,
                promptTokenIds: promptTokenIds,
                images: images,
                carriedImageSpans: carriedImageSpans
            )
        }
        return promptTokenIds.count
    }

    private static func nemoPricedPromptTokens(
        modelPath: String?,
        promptTokenIds: [UInt32],
        images: [TurnImage],
        carriedImageSpans: [TurnImageSpan],
        imageTokenID: Int?
    ) throws -> Int {
        let nemoConfig = modelPath.flatMap {
            try? NemoChonkConfig.decode(
                contentsOf: URL(fileURLWithPath: $0).appendingPathComponent("params.json")
            )
        }
        let resolvedMarker: Int? = imageTokenID ?? nemoConfig?.vision?.imageTokenID
        if images.isEmpty && carriedImageSpans.isEmpty {
            // Zero-image turn: a literal `[IMG]` token in the prompt has no
            // tower rows behind it and must be refused by name (the exact
            // message `launchTurn` has always given for this case).
            if let markerID = resolvedMarker {
                let marker = UInt32(clamping: markerID)
                let placeholders = promptTokenIds.reduce(0) { $0 + ($1 == marker ? 1 : 0) }
                guard placeholders == 0 else {
                    throw CompletionLaunchError.invalidRequest(
                        "⚠️ Mistral 5 Nano's prompt has \(placeholders) image placeholder(s) "
                            + "but no image was attached."
                    )
                }
            }
            return promptTokenIds.count
        }
        guard let visionSpec = nemoConfig?.vision else {
            throw CompletionLaunchError.invalidRequest(
                "⚠️ Mistral 5 Nano's checkpoint publishes no vision_encoder, so an "
                    + "attached image cannot be seen."
            )
        }
        let layout = TurnImageLayout.resolve(
            imageCount: images.count, carriedSpanCount: carriedImageSpans.count
        )
        switch layout {
        case .fresh:
            let grids = try NemoChonkVisionBinder.grids(for: images)
            let marker = UInt32(clamping: visionSpec.imageTokenID)
            let placeholders = promptTokenIds.reduce(0) { $0 + ($1 == marker ? 1 : 0) }
            guard placeholders == images.count else {
                throw CompletionLaunchError.invalidRequest(
                    "⚠️ Mistral 5 Nano's prompt has \(placeholders) image placeholder(s) "
                        + "but \(images.count) image(s) were attached."
                )
            }
            return try NemoChonkVisionBinder.pricedPromptTokens(
                promptTokenIds: promptTokenIds, grids: grids,
                imageTokenID: visionSpec.imageTokenID
            )
        case .carriedOnly:
            // Validate the carried spans the way `launchTurn`'s `place` does:
            // grid, range bounds/order, the span's exact marker tokens, and
            // that no image marker sits outside a span. Placeholder rows keep
            // this cheap; no tower runs.
            let carriedGrids = try carriedImageSpans.map {
                try NemoChonkVisionPixels.grid(width: $0.width, height: $0.height)
            }
            let placeholderRows = carriedGrids.map { grid in
                [[Float]](repeating: [0], count: grid.imageTokens)
            }
            let bound = try NemoChonkVisionBinder.place(
                promptTokenIds: promptTokenIds,
                ranges: carriedImageSpans.map(\.range),
                grids: carriedGrids,
                rows: placeholderRows,
                imageTokenID: visionSpec.imageTokenID,
                breakTokenID: visionSpec.imageBreakTokenID,
                endTokenID: visionSpec.imageEndTokenID
            )
            return bound.promptTokenIds.count
        case .mixed:
            let carriedGrids = try carriedImageSpans.map {
                try NemoChonkVisionPixels.grid(width: $0.width, height: $0.height)
            }
            let newGrids = try NemoChonkVisionBinder.grids(
                for: Array(images.dropFirst(carriedImageSpans.count))
            )
            let allGrids = carriedGrids + newGrids
            let placeholderRows = allGrids.map { grid in
                [[Float]](repeating: [0], count: grid.imageTokens)
            }
            // `placeMixed` applies `launchTurn`'s own validation to the carried
            // spans (exact marker tokens, no stray markers) and expands the new
            // placeholders after them, so the priced length is the bound length.
            let bound = try NemoChonkVisionBinder.placeMixed(
                promptTokenIds: promptTokenIds,
                ranges: carriedImageSpans.map(\.range),
                grids: allGrids,
                rows: placeholderRows,
                imageTokenID: visionSpec.imageTokenID,
                breakTokenID: visionSpec.imageBreakTokenID,
                endTokenID: visionSpec.imageEndTokenID
            )
            return bound.promptTokenIds.count
        }
    }

    private static func inklingPricedPromptTokens(
        modelPath: String?,
        promptTokenIds: [UInt32],
        images: [TurnImage],
        carriedImageSpans: [TurnImageSpan]
    ) throws -> Int {
        guard let modelPath,
              let inklingConfig = try? Inkling2Config.decode(
                  contentsOf: URL(fileURLWithPath: modelPath).appendingPathComponent("config.json")
              )
        else {
            throw CompletionLaunchError.engineNotReady(
                "⚠️ Inkling 2 Mini config.json could not be decoded."
            )
        }
        if !images.isEmpty {
            guard inklingConfig.vision != nil else {
                throw CompletionLaunchError.invalidRequest(
                    "⚠️ Inkling 2 Mini's checkpoint publishes no vision_config, so an attached "
                        + "image cannot be seen."
                )
            }
            for (index, image) in images.enumerated() where !image.isWellFormed {
                throw CompletionLaunchError.invalidRequest(
                    "⚠️ Image \(index + 1) is \(image.width)x\(image.height) but carries "
                        + "\(image.rgb.count) bytes, so its pixels cannot be bound."
                )
            }
        }
        let cell = Inkling2VisionSpec.cellSize
        let imageGrids: [Inkling2ImageGrid] = images.map { image in
            Inkling2ImageGrid(
                cellRows: max(1, (image.height + cell - 1) / cell),
                cellColumns: max(1, (image.width + cell - 1) / cell)
            )
        }
        let newImageCount = images.count - carriedImageSpans.count
        let layout = TurnImageLayout.resolve(
            imageCount: images.count, carriedSpanCount: carriedImageSpans.count
        )
        let marker = UInt32(clamping: inklingConfig.imageTokenID)
        switch layout {
        case .fresh:
            let placeholders = promptTokenIds.reduce(0) { $0 + ($1 == marker ? 1 : 0) }
            guard placeholders == images.count else {
                throw CompletionLaunchError.invalidRequest(
                    "⚠️ Inkling 2's prompt has \(placeholders) image placeholder(s) but "
                        + "\(images.count) image(s) were attached, so the pictures "
                        + "have no place to go."
                )
            }
            return promptTokenIds.count - placeholders
                + imageGrids.reduce(0) { $0 + $1.languagePositions }
        case .carriedOnly:
            return promptTokenIds.count
        case .mixed:
            let lastCarriedEnd = carriedImageSpans.map(\.range.upperBound).max() ?? 0
            guard lastCarriedEnd <= promptTokenIds.count else {
                throw CompletionLaunchError.invalidRequest(
                    "⚠️ Inkling 2's recorded image spans run past its prompt."
                )
            }
            let placeholdersAfter = promptTokenIds[lastCarriedEnd...]
                .reduce(0) { $0 + ($1 == marker ? 1 : 0) }
            guard placeholdersAfter == newImageCount else {
                throw CompletionLaunchError.invalidRequest(
                    "⚠️ Inkling 2's prompt has \(placeholdersAfter) image placeholder(s) after "
                        + "its carried spans but \(newImageCount) new image(s) were attached."
                )
            }
            let newGrids = imageGrids.suffix(newImageCount)
            return promptTokenIds.count - newImageCount
                + newGrids.reduce(0) { $0 + $1.languagePositions }
        }
    }

    private static func deepSeekPricedPromptTokens(
        modelPath: String?,
        promptTokenIds: [UInt32],
        images: [TurnImage],
        carriedImageSpans: [TurnImageSpan]
    ) throws -> Int {
        guard let modelPath,
              let dsConfig = try? DeepSeekV41Config.decode(
                  contentsOf: URL(fileURLWithPath: modelPath).appendingPathComponent("config.json")
              )
        else {
            throw CompletionLaunchError.engineNotReady(
                "⚠️ DeepSeek V4.1 Flash config.json could not be decoded."
            )
        }
        let turnImages = images.map {
            DeepSeekV41ImageInput(
                rgb: $0.rgb, width: $0.width, height: $0.height, sha256: $0.sha256
            )
        }
        let layout = TurnImageLayout.resolve(
            imageCount: turnImages.count, carriedSpanCount: carriedImageSpans.count
        )
        switch layout {
        case .fresh:
            return try DeepSeekV41TurnImages.price(
                tokenIds: promptTokenIds, images: turnImages, spec: dsConfig.vision
            ).promptTokens
        case .carriedOnly:
            return try DeepSeekV41TurnImages.priceCarried(
                tokenIds: promptTokenIds,
                ranges: carriedImageSpans.map(\.range),
                spec: dsConfig.vision
            )
        case .mixed:
            return try DeepSeekV41TurnImages.priceMixed(
                tokenIds: promptTokenIds,
                images: turnImages,
                carriedRanges: carriedImageSpans.map(\.range),
                spec: dsConfig.vision
            ).promptTokens
        }
    }
}

