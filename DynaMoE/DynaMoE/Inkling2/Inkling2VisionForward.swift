//
//  Inkling2VisionForward.swift
//  DynaMoE
//
//  The still-image tower as a HOST reference graph.
//
//  Transcribed from the released `Inkling2VisionModel` rather than inferred
//  from the architecture name, because four of this tower's rules are not the
//  generic ViT's:
//
//    * the picture arrives already cut into LANGUAGE-token cells (40x40 pixels,
//      2x2 native patches of 20), and the patch order inside a cell is
//      (row-block, col-block, row-within, col-within) -- the same order the
//      merger later concatenates, so a transposed order still runs;
//    * every image starts with ONE class token that takes part in attention
//      but is dropped before the merger;
//    * the learned 32x32 position table is bilinearly resampled per patch with
//      align_corners=false, half-pixel centres and border padding -- not a
//      bicubic resize and not a crop;
//    * the 2D RoPE is axial over interleaved pairs: pairs 0..<dim/4 carry the
//      column coordinate, pairs dim/4..<dim/2 the row, each pair rotating with
//      its own frequency. It is NOT a rotate-half layout.
//
//  Everything is FP32 over the checkpoint's BF16 tensors, which is exactly the
//  reference's own FP32 load (BF16 -> FP32 is a bit shift), so this graph is
//  expected to match its goldens to rounding and is held to `1e-4` rather than
//  to the text path's BF16 band.
//

import Foundation

/// Where a picture's rows land for a given cell grid.
///
/// A grid with a non-positive side is NOT silently repaired: it used to be
/// clamped to 1x1 here, so a caller that asked for a picture with no cells got a
/// one-cell layout and an encode of the wrong shape instead of a refusal. The
/// grid is kept as given and `encode` refuses it by name ("a picture with no
/// patches") before anything is allocated.
///
/// The derived counts SATURATE rather than trapping, for the same reason
/// `Inkling2ImageGrid.languagePositions` does: this is a public value, a crafted
/// pair must not crash the process, and a saturated count reads as "too many"
/// to every budget below, which refuses the turn instead of admitting it.
nonisolated public struct Inkling2VisionLayout: Sendable, Equatable {
    public let cellRows: Int
    public let cellColumns: Int
    public let merge: Int
    public let patchSize: Int
    public let channels: Int

    public init(cellRows: Int, cellColumns: Int, spec: Inkling2VisionSpec) {
        self.cellRows = cellRows
        self.cellColumns = cellColumns
        // The spec's own numbers, floored: a zero merge or patch would make
        // `cellSize` zero and every offset below a division by it.
        self.merge = max(1, spec.adapterMergeSize)
        self.patchSize = max(1, spec.nativePatchSize)
        self.channels = 3
    }

    /// A grid with a positive side on both axes: the only one `encode` can run.
    public var isValid: Bool { cellRows > 0 && cellColumns > 0 }

    public var cellSize: Int {
        // Saturated like every other derived count here: both sides come from a
        // downloaded config and a crafted pair must not trap.
        let (value, overflow) = merge.multipliedReportingOverflow(by: patchSize)
        return overflow ? Int.max : value
    }
    public var cellCount: Int { product(cellRows, cellColumns) }
    public var patchRows: Int { product(cellRows, merge) }
    public var patchColumns: Int { product(cellColumns, merge) }
    public var patchCount: Int { product(patchRows, patchColumns) }
    /// One class token per image, then every patch.
    public var sequenceLength: Int {
        let (value, overflow) = patchCount.addingReportingOverflow(1)
        return overflow ? Int.max : value
    }
    public var pixelCount: Int {
        product(cellCount, cellSize, cellSize, channels)
    }

    /// A product of counts, saturated instead of trapping.
    private func product(_ factors: Int...) -> Int {
        var total = 1
        for factor in factors {
            let (next, overflow) = total.multipliedReportingOverflow(by: factor)
            if overflow { return Int.max }
            total = next
        }
        return total
    }

    /// The patch grid coordinate of the patch at `index` (0-based, cell-major
    /// then row-block then col-block), with the reference's 1-based numbering
    /// for patches and `(0, 0)` for the class token.
    public func position(ofPatch index: Int) -> (row: Int, column: Int) {
        // Both divisors and both products are guarded: this is a public value and
        // a crafted grid (`cellColumns == 0`, a saturated side) must not trap, the
        // same rule `languagePositions` states. A valid grid answers exactly what
        // it always did.
        let side = max(1, merge)
        let columns = max(1, cellColumns)
        let (perCell, overflow) = side.multipliedReportingOverflow(by: side)
        guard !overflow else { return (1, 1) }
        let cell = index / perCell
        let within = index % perCell
        let rowBlock = within / side
        let columnBlock = within % side
        return (
            saturatingSum(saturatingProduct(cell / columns, side), rowBlock, 1),
            saturatingSum(saturatingProduct(cell % columns, side), columnBlock, 1)
        )
    }

    /// The pixel offset of one 20x20 patch's first value inside `pixelValues`.
    public func pixelOffset(cell: Int, rowBlock: Int, columnBlock: Int) -> Int {
        // Every term is a checked product and the sum saturates (see
        // `position(ofPatch:)`); `product` already answers `Int.max` on
        // overflow, so the arithmetic below cannot trap.
        let perCell = product(cellSize, cellSize, channels)
        let rowStep = product(patchSize, cellSize, channels)
        let columnStep = product(patchSize, channels)
        var total = 0
        for term in [product(cell, perCell), product(rowBlock, rowStep), product(columnBlock, columnStep)] {
            let (value, overflow) = total.addingReportingOverflow(term)
            total = overflow ? Int.max : value
        }
        return total
    }

    /// `a * b`, saturated instead of trapping.
    private func saturatingProduct(_ a: Int, _ b: Int) -> Int {
        let (value, overflow) = a.multipliedReportingOverflow(by: b)
        return overflow ? Int.max : value
    }

    /// `a + b + c`, saturated instead of trapping.
    private func saturatingSum(_ a: Int, _ b: Int, _ c: Int) -> Int {
        var total = a
        for addend in [b, c] {
            let (value, overflow) = total.addingReportingOverflow(addend)
            total = overflow ? Int.max : value
        }
        return total
    }
}

nonisolated public enum Inkling2VisionError: Error, CustomStringConvertible {
    case invalidInput(String)
    case missingWeight(String)
    case shapeMismatch(String)

    public var description: String {
        switch self {
        case .invalidInput(let reason): return "Inkling 2 vision input: \(reason)"
        case .missingWeight(let name): return "Inkling 2 vision weight: \(name)"
        case .shapeMismatch(let reason): return "Inkling 2 vision shape: \(reason)"
        }
    }
}

/// The host tower. `encode` returns the rows the language model consumes: one
/// `textHiddenSize`-wide vector per language-token cell, in cell order.
nonisolated public final class Inkling2VisionForward {
    public let config: Inkling2Config
    public let spec: Inkling2VisionSpec
    private let weights: Inkling2WeightSource

    /// Fires after each named stage with that stage's rows. Named so a test can
    /// compare one layer without keeping the whole tower's intermediates.
    public var onStage: ((String, [[Float]]) -> Void)?

    private struct Block {
        let ln1Weight: [Float]
        let ln1Bias: [Float]
        let ln2Weight: [Float]
        let ln2Bias: [Float]
        let scale1: [Float]
        let scale2: [Float]
        let qWeight: [Float]
        let qBias: [Float]
        let kWeight: [Float]
        let kBiass: [Float]
        let vWeight: [Float]
        let vBias: [Float]
        let oWeight: [Float]
        let oBias: [Float]
        let fcWeight: [Float]
        let fcBias: [Float]
        let projWeight: [Float]
        let projBias: [Float]
    }

    private let patchEmbedding: [Float]
    private let positionEmbedding: [Float]
    private let classEmbedding: [Float]
    private let clsPositionEmbedding: [Float]
    private let preNormWeight: [Float]
    private let preNormBias: [Float]
    private let blocks: [Block]
    private let inWeight: [Float]
    private let outWeight: [Float]
    private let hidden: Int
    private let heads: Int
    private let headDim: Int

    public init(config: Inkling2Config, weights: Inkling2WeightSource) throws {
        guard let spec = config.vision else {
            throw Inkling2VisionError.invalidInput("the checkpoint publishes no vision_config")
        }
        self.config = config
        self.spec = spec
        self.weights = weights
        self.hidden = spec.hiddenSize
        self.heads = spec.numAttentionHeads
        guard hidden > 0, heads > 0, hidden % heads == 0 else {
            throw Inkling2VisionError.invalidInput(
                "\(hidden) hidden / \(heads) heads is not a whole head"
            )
        }
        self.headDim = hidden / heads

        // A shape is a shard header's own numbers, so its product is computed
        // checked: `shape.reduce(1, *)` traps on a header that declares them
        // large enough, and a downloaded header has to refuse rather than kill
        // the app.
        func priced(_ label: String, _ factors: [Int]) throws -> Int {
            var value = 1
            for factor in factors {
                let (next, overflow) = value.multipliedReportingOverflow(by: factor)
                guard !overflow else {
                    throw Inkling2VisionError.shapeMismatch(
                        "\(label) does not fit a number: "
                            + factors.map { String($0) }.joined(separator: " x ")
                    )
                }
                value = next
            }
            return value
        }

        func matrix(
            _ role: Inkling2TensorRole, _ layer: Int? = nil, expecting expected: [Int]? = nil
        ) throws -> [Float] {
            let shape = try weights.shape(role, layer: layer)
            let label = "\(role.rawValue)\(layer.map { " \($0)" } ?? "")"
            // The SHAPE, not only its product: a transposed projection has the
            // same element count, reads in full, and every count-based check
            // below passes it -- while `linear` reads it row-major as the other
            // orientation and the tower answers noise.
            if let expected, shape != expected {
                throw Inkling2VisionError.shapeMismatch(
                    "\(label) is \(shape), expected \(expected)"
                )
            }
            let count = try priced(label, shape)
            let values = try weights.matrix(role, layer: layer)
            guard values.count == count else {
                throw Inkling2VisionError.shapeMismatch(
                    "\(label) reads \(values.count) of \(count) values"
                )
            }
            return values
        }

        patchEmbedding = try matrix(.visionPatchEmbedding)
        // The position table's rank is the checkpoint's own business -- the
        // published tower stores it flattened -- so its element count is what is
        // checked (`require` below), unlike a projection, which is a matrix.
        positionEmbedding = try matrix(.visionPositionEmbedding)
        classEmbedding = try matrix(.visionClassEmbedding)
        clsPositionEmbedding = try matrix(.visionClsPositionEmbedding)
        preNormWeight = try matrix(.visionNormPreWeight)
        preNormBias = try matrix(.visionNormPreBias)
        var loaded: [Block] = []
        loaded.reserveCapacity(spec.numHiddenLayers)
        for layer in 0..<spec.numHiddenLayers {
            // The MLP's width is not in the config, and deriving it from the fc
            // WEIGHT's count cannot see a transposed weight (the product is the
            // same either way). The bias is one-dimensional, so it is the
            // authority, and both weights are then checked against the shape
            // they must have.
            let fcBias = try matrix(.visionBlockFcBias, layer)
            guard !fcBias.isEmpty else {
                throw Inkling2VisionError.shapeMismatch(
                    "block \(layer) fc bias is empty, so the MLP width is unknown"
                )
            }
            let feedWidth = fcBias.count
            loaded.append(Block(
                ln1Weight: try matrix(.visionBlockLn1Weight, layer),
                ln1Bias: try matrix(.visionBlockLn1Bias, layer),
                ln2Weight: try matrix(.visionBlockLn2Weight, layer),
                ln2Bias: try matrix(.visionBlockLn2Bias, layer),
                scale1: try matrix(.visionBlockScale1, layer),
                scale2: try matrix(.visionBlockScale2, layer),
                qWeight: try matrix(.visionBlockQProjWeight, layer, expecting: [hidden, hidden]),
                qBias: try matrix(.visionBlockQProjBias, layer),
                kWeight: try matrix(.visionBlockKProjWeight, layer, expecting: [hidden, hidden]),
                kBiass: try matrix(.visionBlockKProjBias, layer),
                vWeight: try matrix(.visionBlockVProjWeight, layer, expecting: [hidden, hidden]),
                vBias: try matrix(.visionBlockVProjBias, layer),
                oWeight: try matrix(.visionBlockOutProjWeight, layer, expecting: [hidden, hidden]),
                oBias: try matrix(.visionBlockOutProjBias, layer),
                fcWeight: try matrix(
                    .visionBlockFcWeight, layer, expecting: [feedWidth, hidden]
                ),
                fcBias: fcBias,
                projWeight: try matrix(
                    .visionBlockProjWeight, layer, expecting: [hidden, feedWidth]
                ),
                projBias: try matrix(.visionBlockProjBias, layer)
            ))
        }
        blocks = loaded
        // Same reasoning as the position table: the aligner's tensors are
        // published in whatever rank the checkpoint chose, and the count check
        // below is what validates them.
        inWeight = try matrix(.visionProjIn)
        outWeight = try matrix(.visionProjOut)

        // Every projection and norm is checked against the shape the GRAPH
        // needs, once, here. `matrix` only proves a tensor was read in full, so
        // a transposed or mis-shaped projection passes it: `linear` would then
        // sum a short row (silently, producing a smaller dot product) and the
        // biases and scales are indexed `0..<hidden` directly, which traps on a
        // short vector. Both are load-time facts, and a checkpoint that cannot
        // fill the shape is a tower that would answer with noise.
        func require(_ values: [Float], _ label: String, _ expected: Int) throws {
            guard values.count == expected else {
                throw Inkling2VisionError.shapeMismatch(
                    "\(label) has \(values.count) values, expected \(expected)"
                )
            }
        }
        func requireVector(_ values: [Float], _ label: String) throws {
            try require(values, label, hidden)
        }
        func requireProjection(_ weight: [Float], _ bias: [Float], _ label: String) throws {
            try require(weight, "\(label) weight", try priced("\(label) weight", [hidden, hidden]))
            try requireVector(bias, "\(label) bias")
        }

        try requireVector(preNormWeight, "pre-norm weight")
        try requireVector(preNormBias, "pre-norm bias")
        try requireVector(classEmbedding, "class embedding")
        try requireVector(clsPositionEmbedding, "class position embedding")
        let side = max(1, spec.posembGridSize)
        try require(
            positionEmbedding, "position embedding",
            try priced("position embedding", [side, side, hidden])
        )
        for (layer, block) in loaded.enumerated() {
            try requireVector(block.ln1Weight, "block \(layer) ln1 weight")
            try requireVector(block.ln1Bias, "block \(layer) ln1 bias")
            try requireVector(block.ln2Weight, "block \(layer) ln2 weight")
            try requireVector(block.ln2Bias, "block \(layer) ln2 bias")
            try requireVector(block.scale1, "block \(layer) scale1")
            try requireVector(block.scale2, "block \(layer) scale2")
            try requireProjection(block.qWeight, block.qBias, "block \(layer) q")
            try requireProjection(block.kWeight, block.kBiass, "block \(layer) k")
            try requireProjection(block.vWeight, block.vBias, "block \(layer) v")
            try requireProjection(block.oWeight, block.oBias, "block \(layer) o")
            try requireVector(block.projBias, "block \(layer) mlp proj bias")
            // The MLP's width is not in the config: `encode` derives it from
            // the fc weight (`count / hidden`), so the only thing to check is
            // that the three MLP tensors agree with that derivation.
            guard hidden > 0, block.fcWeight.count % hidden == 0 else {
                throw Inkling2VisionError.shapeMismatch(
                    "block \(layer) fc weight is \(block.fcWeight.count), not a multiple of \(hidden)"
                )
            }
            let feedWidth = block.fcWeight.count / hidden
            try require(block.fcBias, "block \(layer) fc bias", feedWidth)
            try require(
                block.projWeight, "block \(layer) mlp proj weight",
                try priced("block \(layer) mlp proj weight", [feedWidth, hidden])
            )
        }
        let merge = max(1, spec.adapterMergeSize)
        try require(
            inWeight, "pooler in weight",
            try priced("pooler in weight", [spec.projectionHiddenDim, merge, merge, hidden])
        )
        try require(
            outWeight, "pooler out weight",
            try priced("pooler out weight", [spec.textHiddenSize, spec.projectionHiddenDim])
        )
    }

    // MARK: Entry point

    /// `pixelValues` is the image processor's tensor: one 40x40x3 cell per
    /// language token, cells in raster order, rows of 40, channel last, values
    /// in `[-1, 1]` after `(x / 255 - 0.5) / 0.5`.
    public func encode(pixelValues: [Float], layout: Inkling2VisionLayout) throws -> [[Float]] {
        // Refused BEFORE the pixel-count check, which a 0xN grid passes for a
        // zero-row tensor: the layout no longer clamps such a grid to 1x1, so
        // this names the real defect ("a grid with no cells") instead of one
        // that reads like a mismatched tensor.
        guard layout.isValid else {
            throw Inkling2VisionError.invalidInput(
                "a \(layout.cellRows)x\(layout.cellColumns) cell grid has no cells"
            )
        }
        guard pixelValues.count == layout.pixelCount else {
            throw Inkling2VisionError.invalidInput(
                "\(pixelValues.count) pixel values for a \(layout.cellRows)x\(layout.cellColumns) cell grid "
                    + "(expected \(layout.pixelCount))"
            )
        }
        let patchCount = layout.patchCount
        guard patchCount > 0 else {
            throw Inkling2VisionError.invalidInput("a picture with no patches")
        }

        // 1. Patch projection. One patch is `patchSize x patchSize x channels`
        // read from its own row/column block, in (row-block, col-block) order.
        var patches = [[Float]](repeating: [], count: patchCount)
        let inFeatures = layout.patchSize * layout.patchSize * layout.channels
        guard patchEmbedding.count == hidden * inFeatures else {
            throw Inkling2VisionError.shapeMismatch(
                "patch embedding is \(patchEmbedding.count), expected \(hidden * inFeatures)"
            )
        }
        for cell in 0..<layout.cellCount {
            for rowBlock in 0..<layout.merge {
                for columnBlock in 0..<layout.merge {
                    let index = (cell * layout.merge + rowBlock) * layout.merge + columnBlock
                    var vector = [Float](repeating: 0, count: inFeatures)
                    let base = layout.pixelOffset(cell: cell, rowBlock: rowBlock, columnBlock: columnBlock)
                    for row in 0..<layout.patchSize {
                        for column in 0..<layout.patchSize {
                            for channel in 0..<layout.channels {
                                let source = base
                                    + row * layout.cellSize * layout.channels
                                    + column * layout.channels + channel
                                let target = (row * layout.patchSize + column) * layout.channels + channel
                                vector[target] = pixelValues[source]
                            }
                        }
                    }
                    patches[index] = Inkling2VisionMath.linear(
                        patchEmbedding, rows: hidden, columns: inFeatures, vector
                    )
                }
            }
        }

        // 2. Position embeddings: bilinear resample of the learned square table,
        // one gather per patch, weighted 2x2.
        // Floored exactly as the initializer's own check floors it: the table
        // was sized for `max(1, side)`, so reading the raw field here let a
        // mutated spec clamp every tap to -1 and index before the table.
        let side = max(1, spec.posembGridSize)
        for index in 0..<patchCount {
            let position = layout.position(ofPatch: index)
            let (tapIndices, tapWeights) = Inkling2VisionMath.interpolationTaps(
                row: position.row - 1, column: position.column - 1,
                rows: layout.patchRows, columns: layout.patchColumns, side: side
            )
            var embedding = [Float](repeating: 0, count: hidden)
            for tap in 0..<tapIndices.count {
                let base = tapIndices[tap] * hidden
                let weight = tapWeights[tap]
                for dimension in 0..<hidden {
                    embedding[dimension] += positionEmbedding[base + dimension] * weight
                }
            }
            for dimension in 0..<hidden { patches[index][dimension] += embedding[dimension] }
        }

        // 3. The class token in front of this image's patches.
        var sequence: [[Float]] = []
        sequence.reserveCapacity(patchCount + 1)
        var classToken = [Float](repeating: 0, count: hidden)
        for dimension in 0..<hidden {
            classToken[dimension] = classEmbedding[dimension] + clsPositionEmbedding[dimension]
        }
        sequence.append(classToken)
        sequence.append(contentsOf: patches)
        onStage?("embeddings", sequence)

        // 4. Pre-layernorm.
        var hiddenStates = sequence.map {
            Inkling2VisionMath.layerNorm($0, weight: preNormWeight, bias: preNormBias, eps: spec.layerNormEps)
        }
        onStage?("preLayernorm", hiddenStates)

        // 5. RoPE angles, one per token: the class token sits at (0, 0) and is
        // therefore unrotated.
        var positions: [(row: Int, column: Int)] = [(0, 0)]
        for index in 0..<patchCount { positions.append(layout.position(ofPatch: index)) }
        let angles = positions.map {
            Inkling2VisionMath.ropeAngles(
                row: $0.row, column: $0.column, headDim: headDim, theta: 10_000
            )
        }

        for (index, block) in blocks.enumerated() {
            // The tower is the most expensive step of an image turn (minutes on
            // the host graph, and the server accepts pictures far larger than
            // the composer's cap), so a stopped turn has to be able to stop it.
            // Between blocks is the only place a synchronous encode can be
            // interrupted without unwinding the caller's state mid-layer.
            try Task.checkCancellation()
            hiddenStates = runBlock(block, states: hiddenStates, angles: angles)
            onStage?("layer\(index)", hiddenStates)
        }

        // 6. Merger: the patch rows only, one merged cell at a time, in the same
        // (row-block, col-block) order the patches were built in.
        let merge = layout.merge
        let mergedWidth = merge * merge * hidden
        var merged: [[Float]] = []
        merged.reserveCapacity(layout.cellCount)
        for cell in 0..<layout.cellCount {
            var row = [Float](repeating: 0, count: mergedWidth)
            for slot in 0..<(merge * merge) {
                let patch = cell * merge * merge + slot
                // Sequence index: the class token precedes every patch.
                let source = hiddenStates[patch + 1]
                let base = slot * hidden
                for dimension in 0..<hidden { row[base + dimension] = source[dimension] }
            }
            var projected = Inkling2VisionMath.linear(
                inWeight, rows: spec.projectionHiddenDim, columns: mergedWidth, row
            )
            for value in projected.indices { projected[value] = Inkling2VisionMath.gelu(projected[value]) }
            merged.append(Inkling2VisionMath.linear(
                outWeight, rows: spec.textHiddenSize, columns: spec.projectionHiddenDim, projected
            ))
        }
        onStage?("pooler", merged)
        return merged
    }

    // MARK: One layer

    private func runBlock(
        _ block: Block,
        states: [[Float]],
        angles: [(cos: [Float], sin: [Float])]
    ) -> [[Float]] {
        let count = states.count
        let scaling = 1 / Float(headDim).squareRoot()

        var query = [[Float]](repeating: [], count: count)
        var key = [[Float]](repeating: [], count: count)
        var value = [[Float]](repeating: [], count: count)
        for token in 0..<count {
            let normed = Inkling2VisionMath.layerNorm(
                states[token], weight: block.ln1Weight, bias: block.ln1Bias, eps: spec.layerNormEps
            )
            var q = Inkling2VisionMath.linear(block.qWeight, rows: hidden, columns: hidden, normed)
            var k = Inkling2VisionMath.linear(block.kWeight, rows: hidden, columns: hidden, normed)
            for index in 0..<hidden {
                q[index] += block.qBias[index]
                k[index] += block.kBiass[index]
            }
            for head in 0..<heads {
                Inkling2VisionMath.rotateInPlace(
                    &q, head: head, headDim: headDim, cos: angles[token].cos, sin: angles[token].sin
                )
                Inkling2VisionMath.rotateInPlace(
                    &k, head: head, headDim: headDim, cos: angles[token].cos, sin: angles[token].sin
                )
            }
            var v = Inkling2VisionMath.linear(block.vWeight, rows: hidden, columns: hidden, normed)
            for index in 0..<hidden { v[index] += block.vBias[index] }
            query[token] = q
            key[token] = k
            value[token] = v
        }

        // Bidirectional attention over the image's own tokens.
        var attention = [[Float]](repeating: [Float](repeating: 0, count: hidden), count: count)
        var scores = [Float](repeating: 0, count: count)
        for head in 0..<heads {
            let base = head * headDim
            for token in 0..<count {
                for other in 0..<count {
                    var dot: Float = 0
                    for dimension in 0..<headDim {
                        dot += query[token][base + dimension] * key[other][base + dimension]
                    }
                    scores[other] = dot * scaling
                }
                let maximum = scores.max() ?? 0
                var total: Float = 0
                for other in 0..<count {
                    scores[other] = exp(scores[other] - maximum)
                    total += scores[other]
                }
                for other in 0..<count {
                    let weight = scores[other] / total
                    for dimension in 0..<headDim {
                        attention[token][base + dimension] += weight * value[other][base + dimension]
                    }
                }
            }
        }

        var output = [[Float]](repeating: [Float](repeating: 0, count: hidden), count: count)
        for token in 0..<count {
            var projected = Inkling2VisionMath.linear(block.oWeight, rows: hidden, columns: hidden, attention[token])
            for index in 0..<hidden { projected[index] += block.oBias[index] }
            for index in 0..<hidden {
                projected[index] = states[token][index] + block.scale1[index] * projected[index]
            }
            var normed = Inkling2VisionMath.layerNorm(
                projected, weight: block.ln2Weight, bias: block.ln2Bias, eps: spec.layerNormEps
            )
            let feedWidth = block.fcWeight.count / hidden
            var feed = Inkling2VisionMath.linear(
                block.fcWeight, rows: feedWidth, columns: hidden, normed
            )
            for index in feed.indices {
                feed[index] = Inkling2VisionMath.gelu(feed[index] + block.fcBias[index])
            }
            var mixed = Inkling2VisionMath.linear(block.projWeight, rows: hidden, columns: feedWidth, feed)
            for index in 0..<hidden { mixed[index] += block.projBias[index] }
            for index in 0..<hidden {
                output[token][index] = projected[index] + block.scale2[index] * mixed[index]
            }
        }
        return output
    }
}

// MARK: - Scalar rules

nonisolated public enum Inkling2VisionMath {
    /// `0.5 * x * (1 + erf(x / sqrt(2)))`, the exact form `hidden_act: "gelu"`
    /// selects -- not the tanh approximation.
    public static func gelu(_ value: Float) -> Float {
        0.5 * value * (1 + erf(value / Float(2).squareRoot()))
    }

    /// LayerNorm with a learned shift, which this tower's blocks use (the text
    /// path's normalizations are all RMS-style and carry no bias).
    public static func layerNorm(
        _ values: [Float], weight: [Float], bias: [Float], eps: Float
    ) -> [Float] {
        let n = values.count
        guard n > 0 else { return values }
        var mean: Float = 0
        for value in values { mean += value }
        mean /= Float(n)
        var variance: Float = 0
        for value in values {
            let centered = value - mean
            variance += centered * centered
        }
        variance /= Float(n)
        let inverse = 1 / (variance + eps).squareRoot()
        var output = [Float](repeating: 0, count: n)
        for index in 0..<n {
            let shift = index < bias.count ? bias[index] : 0
            let scale = index < weight.count ? weight[index] : 1
            output[index] = (values[index] - mean) * inverse * scale + shift
        }
        return output
    }

    /// `y = weight @ vector`, weight `[rows][columns]` row-major.
    ///
    /// A pair that cannot fill the shape answers zeros instead of reading out of
    /// bounds or summing a short row: the tower's initializer has already
    /// refused every such checkpoint, so this is the guard for a crafted direct
    /// call, and a short dot product would be the one failure that looks like a
    /// plausible number.
    public static func linear(
        _ weight: [Float], rows: Int, columns: Int, _ vector: [Float]
    ) -> [Float] {
        let (needed, overflow) = rows.multipliedReportingOverflow(by: columns)
        guard rows > 0, columns > 0, !overflow,
              weight.count >= needed, vector.count >= columns else {
            return [Float](repeating: 0, count: max(0, rows))
        }
        var output = [Float](repeating: 0, count: rows)
        vector.withUnsafeBufferPointer { input in
            weight.withUnsafeBufferPointer { matrix in
                for row in 0..<rows {
                    var total: Float = 0
                    let base = row * columns
                    for column in 0..<columns {
                        total += matrix[base + column] * input[column]
                    }
                    output[row] = total
                }
            }
        }
        return output
    }

    /// The 2x2 bilinear taps of one axis, matching `F.interpolate`'s
    /// `align_corners=false` half-pixel centres with border padding.
    ///
    /// A size of zero makes the centre infinite and a `side` at `Int.max` rounds
    /// past it, and both used to TRAP in the float-to-int conversion; this is
    /// public, and nothing sensible can be interpolated from either, so the
    /// answer is one tap at zero.
    static func axisTaps(index: Int, size: Int, side: Int) -> (taps: [Int], weights: [Float]) {
        guard size > 0, side > 0 else { return ([0, 0], [1, 0]) }
        let source = (Float(index) + 0.5) * Float(side) / Float(size) - 0.5
        guard source.isFinite else { return ([0, 0], [1, 0]) }
        // The DISTANCE stays in Float space, from the unclamped base: clamping
        // the base before subtracting moved a border tap's weight onto its
        // neighbour. Only the tap INDEX is converted, and only inside the table,
        // because `Int(Float)` traps past `Int.max`.
        let base = source.rounded(.down)
        var taps: [Int] = []
        var weights: [Float] = []
        for offset in 0...1 {
            let raw = base + Float(offset)
            let tap = raw <= 0
                ? 0
                : (raw >= Float(side - 1) ? side - 1 : Int(raw))
            taps.append(tap)
            weights.append(max(0, 1 - abs(source - raw)))
        }
        return (taps, weights)
    }

    /// The 2D separable resample: `(row0,col0), (row0,col1), (row1,col0),
    /// (row1,col1)`, indices into the flattened `side x side` table.
    public static func interpolationTaps(
        row: Int, column: Int, rows: Int, columns: Int, side: Int
    ) -> (indices: [Int], weights: [Float]) {
        let vertical = axisTaps(index: row, size: rows, side: side)
        let horizontal = axisTaps(index: column, size: columns, side: side)
        var indices: [Int] = []
        var weights: [Float] = []
        for verticalTap in 0..<2 {
            for horizontalTap in 0..<2 {
                let (rowBase, rowOverflow) = vertical.taps[verticalTap]
                    .multipliedReportingOverflow(by: side)
                let (index, indexOverflow) = rowBase
                    .addingReportingOverflow(horizontal.taps[horizontalTap])
                guard !rowOverflow, !indexOverflow else { return ([], []) }
                indices.append(index)
                weights.append(vertical.weights[verticalTap] * horizontal.weights[horizontalTap])
            }
        }
        return (indices, weights)
    }

    /// Axial 2D RoPE: `headDim / 2` interleaved pairs, the first half carrying
    /// the column coordinate and the second the row, each pair with its own
    /// frequency `theta^(-i / (headDim / 4))`.
    public static func ropeAngles(
        row: Int, column: Int, headDim: Int, theta: Float
    ) -> (cos: [Float], sin: [Float]) {
        // A negative width is not a shape: the arrays below would trap. The
        // caller has a validated head width, so this is the crafted-call guard.
        guard headDim > 0 else { return ([], []) }
        let spatial = headDim / 2
        let frequencies = max(1, spatial / 2)
        var cos = [Float](repeating: 1, count: headDim)
        var sin = [Float](repeating: 0, count: headDim)
        guard spatial > 0 else { return (cos, sin) }
        // Every pair, not `frequencies * 2`: an odd `spatial` (a head dim that is
        // 2 mod 4) used to leave its last pair at the identity, silently.
        for pair in 0..<spatial {
            let half = pair / frequencies
            let index = pair % frequencies
            let inverse = pow(theta, -Float(index) / Float(frequencies))
            // The first half carries the column coordinate, the second the row.
            let angle = (half == 0 ? Float(column) : Float(row)) * inverse
            cos[pair * 2] = Foundation.cos(angle)
            cos[pair * 2 + 1] = cos[pair * 2]
            sin[pair * 2] = Foundation.sin(angle)
            sin[pair * 2 + 1] = sin[pair * 2]
        }
        return (cos, sin)
    }

    /// Rotates one head's interleaved pairs `(x1, x2) -> (-x2, x1)`.
    ///
    /// Nothing happens when the head slice or the angle table is too short: a
    /// half-rotated head is worse than an unrotated one, and indexing `cos`
    /// without the check crashed the process.
    public static func rotateInPlace(
        _ values: inout [Float], head: Int, headDim: Int, cos: [Float], sin: [Float]
    ) {
        guard headDim > 0, head >= 0 else { return }
        let (base, multiplied) = head.multipliedReportingOverflow(by: headDim)
        let (end, added) = base.addingReportingOverflow(headDim)
        guard !multiplied, !added, end <= values.count,
              cos.count >= headDim, sin.count >= headDim else { return }
        var dimension = 0
        while dimension + 1 < headDim {
            let first = values[base + dimension]
            let second = values[base + dimension + 1]
            let cosine = cos[dimension]
            let sine = sin[dimension]
            values[base + dimension] = first * cosine - second * sine
            values[base + dimension + 1] = first * sine + second * cosine
            dimension += 2
        }
    }
}
