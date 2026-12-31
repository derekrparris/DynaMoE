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
    private static func isNemo(_ c: ModelConfig) -> Bool {
        ModelConfig.isNemoChonkIdentity(modelType: c.modelType, architectures: c.architectures)
    }

    private static func isInkling(_ c: ModelConfig) -> Bool {
        ModelConfig.isInkling2Identity(
            modelType: c.modelType, textModelType: c.textConfig?.modelType,
            architectures: c.architectures
        )
    }

    private static func isDeepSeek(_ c: ModelConfig) -> Bool {
        let raw = (c.modelType ?? "").lowercased()
        let text = (c.textConfig?.modelType ?? "").lowercased()
        let archs = (c.architectures ?? []).map { $0.lowercased() }
        return raw.contains("deepseek_v41") || raw.contains("deepseek_v4.1")
            || text.contains("deepseek_v41")
            || archs.contains(where: { $0.contains("deepseekv41") })
    }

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
        guard let visionSpec = nemoConfig?.vision, let markerID = resolvedMarker else {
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
            // Validate the carried spans' grids the way `launchTurn` does.
            for span in carriedImageSpans {
                _ = try NemoChonkVisionPixels.grid(width: span.width, height: span.height)
            }
            return promptTokenIds.count
        case .mixed:
            let newCount = images.count - carriedImageSpans.count
            let newGrids = try NemoChonkVisionBinder.grids(
                for: Array(images.dropFirst(carriedImageSpans.count))
            )
            let lastCarriedEnd = carriedImageSpans.map(\.range.upperBound).max() ?? 0
            guard lastCarriedEnd <= promptTokenIds.count else {
                throw CompletionLaunchError.invalidRequest(
                    "⚠️ Mistral 5 Nano's recorded image spans run past its prompt."
                )
            }
            let marker = UInt32(clamping: markerID)
            let tail = promptTokenIds[lastCarriedEnd...]
            let placeholders = tail.reduce(0) { $0 + ($1 == marker ? 1 : 0) }
            guard placeholders == newCount else {
                throw CompletionLaunchError.invalidRequest(
                    "⚠️ Mistral 5 Nano's prompt has \(placeholders) new image placeholder(s) "
                        + "after its carried spans but \(newCount) new image(s) were attached."
                )
            }
            let expandedTail = newGrids.reduce(0) { $0 + $1.promptTokens }
            return lastCarriedEnd + tail.count - newCount + expandedTail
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
