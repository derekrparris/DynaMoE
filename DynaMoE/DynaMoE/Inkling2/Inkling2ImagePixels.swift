//
//  Inkling2ImagePixels.swift
//  DynaMoE
//
//  Encoded image bytes to the buffer the vision tower reads.
//
//  This family's processor does NOT resize a picture. It keeps the source at
//  its own resolution, pads it up to a whole number of 40-pixel cells, and
//  normalizes `(x / 255 - 0.5) / 0.5`. Two consequences are easy to get wrong
//  and both are silent:
//
//    * the PAD VALUE is written in the 0-255 space (`-1.0`) BEFORE the rescale,
//      so a padded pixel normalizes to -1.0078 rather than -1.0;
//    * a picture with transparency is composited onto a 204/153 checkerboard in
//      8-pixel cells, because the processor converts RGBA to RGB rather than
//      dropping the alpha channel.
//
//  Cell count is what the prompt pays for (`Inkling2VisionSpec.languagePositions`),
//  so it is reported here rather than recomputed by a caller.
//

import CoreGraphics
import Foundation
import ImageIO

nonisolated public enum Inkling2ImagePixelsError: LocalizedError, Equatable {
    case undecodable
    case tooLarge(side: Int, limit: Int)
    /// The picture only decodes through a path that cannot apply its EXIF
    /// orientation, so it would reach the tower on its side. Refused rather than
    /// silently transposed.
    case orientationUnsupported

    public var errorDescription: String? {
        switch self {
        case .undecodable:
            return "That image could not be decoded."
        case .tooLarge(let side, let limit):
            return "That image is \(side) pixels on its longest side; the limit is \(limit)."
        case .orientationUnsupported:
            return "That image carries an orientation this decoder cannot apply without resizing it; re-save it upright."
        }
    }
}

// MARK: - Grid

/// The cell grid a picture occupies in the prompt: `ceil(height / 40)` by
/// `ceil(width / 40)`.
///
/// It is the one number the prompt, the span arithmetic and the tower's layout
/// have to agree on, so it is a type rather than a pair of ints. A grid with no
/// cells is refused by the prompt and by the expansion rather than shrinking a
/// picture's span to nothing, which would silently shift every later position.
nonisolated public struct Inkling2ImageGrid: Sendable, Equatable {
    public let cellRows: Int
    public let cellColumns: Int

    public init(cellRows: Int, cellColumns: Int) {
        self.cellRows = cellRows
        self.cellColumns = cellColumns
    }

    public var isValid: Bool { cellRows > 0 && cellColumns > 0 }
    /// Language-token positions the picture costs, one per cell.
    ///
    /// Saturating rather than trapping: the source decoder bounds a picture to
    /// `maximumSourceSide`, so a real grid never overflows, but this is a public
    /// computed property and a crafted pair must not crash the process. A
    /// saturating value still reads as "too many positions" to every budget
    /// below, which refuses the turn rather than admitting it.
    public var languagePositions: Int {
        let (value, overflow) = cellRows.multipliedReportingOverflow(by: cellColumns)
        return overflow ? Int.max : value
    }
}

nonisolated public enum Inkling2ImagePixels {
    /// One language-token cell, matching the image processor's fixed size.
    public static let cellSide = Inkling2VisionSpec.cellSize
    /// The padded region's value in the 0-255 space, before normalization. It
    /// is NEGATIVE on purpose: the processor writes it before the rescale, so a
    /// padded pixel normalizes to -1.0078, not to `0`.
    public static let padValue = -1
    /// A source larger than this is refused: past it the cell count alone makes
    /// the prompt unservable, and the RGB allocation is the thing that hurts.
    public static let maximumSourceSide = 4_096

    /// Row-major 8-bit RGB, `width * height * 3` bytes, top row first. Alpha has
    /// already been composited onto the checkerboard.
    public struct RGB: Sendable, Equatable {
        public var rgb: [UInt8]
        public var width: Int
        public var height: Int

        public var isWellFormed: Bool {
            // The product is checked, not multiplied: a caller-supplied pair of
            // dimensions could overflow before the count is compared, and this
            // is the predicate that is supposed to REFUSE that pair.
            guard width > 0, height > 0 else { return false }
            let (pixels, overflow) = width.multipliedReportingOverflow(by: height)
            guard !overflow else { return false }
            let (expected, byteOverflow) = pixels.multipliedReportingOverflow(by: 3)
            return !byteOverflow && rgb.count == expected
        }
    }

    /// The tower's input for one picture: how many cells it occupies and the
    /// normalized `[cell][40][40][3]` values, cell order row-major.
    public struct Cells: Sendable, Equatable {
        public var values: [Float]
        public var cellRows: Int
        public var cellColumns: Int

        public var grid: Inkling2ImageGrid {
            Inkling2ImageGrid(cellRows: cellRows, cellColumns: cellColumns)
        }

        public var languagePositions: Int { grid.languagePositions }
    }

    /// Whether the plain-image fallback can be used for a source whose
    /// thumbnail ImageIO refused: only when there is no rotation to apply.
    ///
    /// The fallback path (`CGImageSourceCreateImageAtIndex`) does not apply
    /// EXIF orientation, so anything but `1`/absent would reach the tower on its
    /// side. It is a function rather than an inline test because a picture
    /// ImageIO will not thumbnail is not something a test can manufacture on
    /// demand, and the refusal is the part worth witnessing: `1` is
    /// `kCGImagePropertyOrientation`'s own value for "as stored".
    static func fallbackAcceptsOrientation(_ orientation: Int?) -> Bool {
        (orientation ?? 1) == 1
    }

    /// Decodes `data` (any format ImageIO reads) into upright RGB, applying EXIF
    /// orientation and the alpha composite.
    ///
    /// The orientation transform comes from ImageIO's thumbnail path; the plain
    /// image fallback (taken only when ImageIO cannot make a thumbnail) does not
    /// apply it, so a rotated source would decode transposed there.
    public static func decode(_ data: Data) throws -> RGB {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              CGImageSourceGetCount(source) > 0 else {
            throw Inkling2ImagePixelsError.undecodable
        }
        // The size is read from the SOURCE before anything is decoded. Asking
        // ImageIO for a `maximumSourceSide` thumbnail instead made this
        // function resize a larger picture down to the limit and then hand back
        // a perfectly legal `RGB` -- so the limit never fired, and the cell
        // count the prompt pays for silently described a smaller picture than
        // the one attached. This family's processor does not resize, and the
        // refusal is what keeps that true.
        let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
        let sourceWidth = (properties?[kCGImagePropertyPixelWidth] as? NSNumber)?.intValue
        let sourceHeight = (properties?[kCGImagePropertyPixelHeight] as? NSNumber)?.intValue
        if let sourceWidth, let sourceHeight, sourceWidth > 0, sourceHeight > 0,
           max(sourceWidth, sourceHeight) > maximumSourceSide {
            // The check is on the longest SIDE, so the error carries one: an
            // area pair here told an operator a 5000x100 refusal was 500,000
            // pixels against a 16,777,216 limit, i.e. under the limit it was
            // refused for.
            throw Inkling2ImagePixelsError.tooLarge(
                side: max(sourceWidth, sourceHeight),
                limit: maximumSourceSide
            )
        }
        var options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true
        ]
        // The max-pixel option is what applies the orientation transform at a
        // legal size without touching the pixels -- but given an oversized
        // source, ImageIO downscales it to fit and hands back a perfectly legal
        // picture, which is the silent resize this function refuses. It is
        // therefore passed only when the size is KNOWN to be legal; with no
        // published dimensions the picture decodes at its own size and the
        // limit is checked on the result below.
        if sourceWidth != nil, sourceHeight != nil {
            options[kCGImageSourceThumbnailMaxPixelSize] = maximumSourceSide
        }
        let thumbnail = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
        let image: CGImage
        if let thumbnail {
            image = thumbnail
        } else {
            // The plain-image fallback does NOT apply EXIF orientation, so a
            // rotated source would decode transposed and the tower would see a
            // picture on its side. Rather than do that silently, accept the
            // fallback only for an upright source (orientation 1 or absent,
            // where there is nothing to apply) and refuse anything else.
            let orientation = (properties?[kCGImagePropertyOrientation] as? NSNumber)?.intValue
            guard Self.fallbackAcceptsOrientation(orientation) else {
                throw Inkling2ImagePixelsError.orientationUnsupported
            }
            // The orientation was not the reason the thumbnail failed, so a
            // plain decode that also fails is undecodable data -- reporting it
            // as a rotation problem told the user to re-save an image upright
            // when what they have is a truncated or corrupt one.
            guard let plain = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
                throw Inkling2ImagePixelsError.undecodable
            }
            image = plain
        }
        guard max(image.width, image.height) <= maximumSourceSide else {
            throw Inkling2ImagePixelsError.tooLarge(
                side: max(image.width, image.height),
                limit: maximumSourceSide
            )
        }
        return try decode(image)
    }

    public static func decode(_ image: CGImage) throws -> RGB {
        let width = image.width
        let height = image.height
        guard width > 0, height > 0 else { throw Inkling2ImagePixelsError.undecodable }
        // A SIDE limit, not just an area one: 8,000 x 2,000 is the same pixel
        // count as 4,000 x 4,000 and a different picture for this tower, whose
        // cell grid is derived per side. It comes BEFORE the area is computed,
        // because `width * height` on a crafted image is the trap: the side was
        // permitted to be arbitrary until this guard ran, so an image with two
        // 2^32-long sides crashed the process instead of being refused.
        guard max(width, height) <= maximumSourceSide else {
            throw Inkling2ImagePixelsError.tooLarge(
                side: max(width, height), limit: maximumSourceSide
            )
        }
        // Bounded by the guard above, so neither product can overflow.
        let pixels = width * height
        // A 24-bit sRGB context is refused on this OS, so the draw goes through
        // 32-bit and is compacted -- one extra copy next to a tower encode.
        var rgba = [UInt8](repeating: 0, count: pixels * 4)
        let drawn: Bool = rgba.withUnsafeMutableBytes { raw -> Bool in
            guard let base = raw.baseAddress,
                  let space = CGColorSpace(name: CGColorSpace.sRGB),
                  let context = CGContext(
                      data: base,
                      width: width,
                      height: height,
                      bitsPerComponent: 8,
                      bytesPerRow: width * 4,
                      space: space,
                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                  ) else { return false }
            context.interpolationQuality = .high
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { throw Inkling2ImagePixelsError.undecodable }
        return composite(rgba: rgba, width: width, height: height)
    }

    /// RGBA (premultiplied) to the processor's checkerboard composite. In
    /// premultiplied space the reference's
    /// `(rgb * alpha + background * (255 - alpha) + 127) / 255` is
    /// `premultiplied + background * (255 - alpha) / 255`, so the alpha
    /// multiply is already done by the draw.
    public static func composite(rgba: [UInt8], width: Int, height: Int) -> RGB {
        // A crafted pair must not trap or read past the buffer: this is public,
        // `width * height * 3` overflows for large dimensions, and the body
        // indexes `rgba[row * width * 4 + channel]`. An empty result is one
        // `isWellFormed` rejects, which is how every other refusal in this file
        // reads; the internal caller always passes a matching triple.
        let (pixels, overflow) = width.multipliedReportingOverflow(by: height)
        let (needed, rgbaOverflow) = pixels.multipliedReportingOverflow(by: 4)
        let (outputCount, rgbOverflow) = pixels.multipliedReportingOverflow(by: 3)
        guard !overflow, !rgbaOverflow, !rgbOverflow,
              width >= 0, height >= 0, rgba.count >= needed else {
            return RGB(rgb: [], width: max(0, width), height: max(0, height))
        }
        var rgb = [UInt8](repeating: 0, count: outputCount)
        for row in 0..<height {
            for column in 0..<width {
                let index = row * width + column
                let source = index * 4
                let alpha = Int(rgba[source + 3])
                let background = ((row / 8) + (column / 8)) % 2 == 0 ? 204 : 153
                let contribution = (background * (255 - alpha) + 127) / 255
                let target = index * 3
                for channel in 0..<3 {
                    let value = Int(rgba[source + channel]) + contribution
                    rgb[target + channel] = UInt8(min(255, max(0, value)))
                }
            }
        }
        return RGB(rgb: rgb, width: width, height: height)
    }

    /// Pads to whole cells and normalizes, in the processor's order: the pad is
    /// written on the 0-255 scale and then normalized with everything else.
    public static func cells(_ pixels: RGB) throws -> Cells {
        guard pixels.isWellFormed else { throw Inkling2ImagePixelsError.undecodable }
        let rows = (pixels.height + cellSide - 1) / cellSide
        let columns = (pixels.width + cellSide - 1) / cellSide
        let paddedSide = cellSide
        var values = [Float](repeating: 0, count: rows * columns * paddedSide * paddedSide * 3)
        for cellRow in 0..<rows {
            for cellColumn in 0..<columns {
                let cell = cellRow * columns + cellColumn
                for row in 0..<cellSide {
                    for column in 0..<cellSide {
                        let sourceRow = cellRow * cellSide + row
                        let sourceColumn = cellColumn * cellSide + column
                        let target = ((cell * cellSide + row) * cellSide + column) * 3
                        for channel in 0..<3 {
                            let raw: Int
                            if sourceRow < pixels.height && sourceColumn < pixels.width {
                                let index = (sourceRow * pixels.width + sourceColumn) * 3 + channel
                                raw = Int(pixels.rgb[index])
                            } else {
                                raw = padValue
                            }
                            // (x / 255 - 0.5) / 0.5
                            values[target + channel] = (Float(raw) / 255 - 0.5) / 0.5
                        }
                    }
                }
            }
        }
        return Cells(values: values, cellRows: rows, cellColumns: columns)
    }

    /// Bytes to the tower's input in one call, which is the path a turn takes.
    public static func cells(from data: Data) throws -> Cells {
        try cells(decode(data))
    }
}
