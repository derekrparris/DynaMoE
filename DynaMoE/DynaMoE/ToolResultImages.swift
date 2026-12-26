//
//  ToolResultImages.swift
//  DynaMoE
//
//  One owner for "a tool result that carries a picture".
//
//  A tool result is text. A picture reaches a turn through exactly one channel:
//  `CompletionTurnRequest.images` plus one family PLACEHOLDER token per image in
//  the prompt text, which the engine expands into a span of `image_token_id` and
//  binds the vision tower's rows to. So a tool that reads an image has to do two
//  things that must agree: hand the pixels to the engine, and have the renderer
//  write the placeholder where they belong.
//
//  The placeholder is written HERE rather than by the tool, and after the
//  sanitizer has run, because it is structural: a literal placeholder inside a
//  file the model reads is data and must be neutralized (`PromptMarkers`), while
//  the one we emit is the real thing.
//
//  Counts are what break a prompt. `DeepSeekV41TurnImages.price` and
//  `Inkling2ImagePrompt.expand` both refuse a prompt whose placeholder count
//  disagrees with the image list, so every caller here derives the count from
//  the images that actually decoded — never from the refs that were asked for.
//

import Foundation

/// Which image-expansion path a turn takes, from its full image list and the
/// already-expanded prefix its prompt carries.
///
/// One resolver for both families' engine branches so the price/bind dispatch
/// is a single tested rule rather than duplicated count arithmetic.
nonisolated enum TurnImageLayout: Equatable, Sendable {
    /// No carried spans: every picture is still a bare placeholder.
    case fresh
    /// The prompt already carries every picture's span; nothing new to expand.
    case carriedOnly
    /// Some spans are carried and pictures a `view_image` call just added are
    /// still bare placeholders after them.
    case mixed

    static func resolve(imageCount: Int, carriedSpanCount: Int) -> TurnImageLayout {
        if carriedSpanCount <= 0 { return .fresh }
        if imageCount <= carriedSpanCount { return .carriedOnly }
        return .mixed
    }
}

/// Which family's image channel a tool result can use.
nonisolated enum ToolResultImageFamily: Equatable, Sendable {
    case deepSeekV41
    case inkling2
    /// Mistral 5 Nano: its v15 template carries pictures as one `[IMG]`
    /// placeholder token in the tool result, which the engine expands to the
    /// picture's span -- the same text-marker shape DeepSeek V4.1 uses.
    case nemoChonk
    /// A family with no vision tower, or a checkpoint whose tower is not
    /// installed. The result keeps a metadata notice instead of pixels.
    case none

    /// Resolves the family from the same two facts the composer's attachment
    /// path uses: which family the loaded config is, and whether the snapshot
    /// actually ships a usable tower.
    static func resolve(
        isDeepSeekV41: Bool,
        isInkling2: Bool,
        supportsVision: Bool,
        isNemoChonk: Bool = false
    ) -> ToolResultImageFamily {
        guard supportsVision else { return .none }
        if isDeepSeekV41 { return .deepSeekV41 }
        if isInkling2 { return .inkling2 }
        if isNemoChonk { return .nemoChonk }
        return .none
    }
}

nonisolated enum ToolResultImages {

    /// Decodes a tool call's attachments into the RGB buffers the engine binds,
    /// in attachment order.
    ///
    /// A ref that cannot be read or decoded is DROPPED rather than replaced, and
    /// the caller must take its placeholder count from the returned array: a
    /// placeholder with no image behind it is the one mismatch both families
    /// refuse by name, and it would shift every position after it.
    static func turnImages(
        for refs: [ImageAttachmentRef],
        family: ToolResultImageFamily
    ) -> [TurnImage] {
        guard family != .none, !refs.isEmpty else { return [] }
        var out: [TurnImage] = []
        out.reserveCapacity(refs.count)
        for ref in refs {
            guard let data = ImageAttachmentStore.shared.data(for: ref) else { continue }
            switch family {
            case .deepSeekV41:
                guard let pixels = try? DeepSeekV41ImagePixels.decode(data) else { continue }
                out.append(TurnImage(
                    rgb: pixels.rgb, width: pixels.width, height: pixels.height, sha256: ref.sha256
                ))
            case .inkling2:
                guard let pixels = try? Inkling2ImagePixels.decode(data) else { continue }
                out.append(TurnImage(
                    rgb: pixels.rgb, width: pixels.width, height: pixels.height, sha256: ref.sha256
                ))
            case .nemoChonk:
                guard let pixels = try? DeepSeekV41ImagePixels.decode(data) else { continue }
                out.append(TurnImage(
                    rgb: pixels.rgb, width: pixels.width, height: pixels.height, sha256: ref.sha256
                ))
            case .none:
                break
            }
        }
        return out
    }

    /// The cell grid an image occupies on Inkling 2, from the SAME dimensions the
    /// engine derives its own grid from (`CompletionEngine`'s Inkling branch
    /// computes `ceil(h/40) x ceil(w/40)` from `TurnImage`). One formula, so the
    /// renderer's placeholder count and the engine's expansion cannot disagree.
    static func inklingGrid(for image: TurnImage) -> Inkling2ImageGrid {
        let cell = Inkling2VisionSpec.cellSize
        return Inkling2ImageGrid(
            cellRows: max(1, (image.height + cell - 1) / cell),
            cellColumns: max(1, (image.width + cell - 1) / cell)
        )
    }
}
