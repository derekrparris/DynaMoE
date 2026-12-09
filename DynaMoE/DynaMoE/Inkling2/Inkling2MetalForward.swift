//
//  Inkling2MetalForward.swift
//  DynaMoE
//
//  The Inkling 2 Mini device graph: the same 48-visit schedule the host
//  reference runs (`Inkling2Forward.swift`), expressed as Metal dispatches over
//  the checkpoint's own zero-copy shard buffers.
//
//  Built STAGE BY STAGE against the host graph, not ported wholesale: the host
//  graph is what matches the checkpoint's Transformers reference, so each
//  device stage is compared with the host's value for the same stage before the
//  next one is written. A whole-graph port that is 2% off somewhere is a week of
//  bisecting; a stage that is 2% off the moment it is written names itself.
//
//  This file starts with the weight binding and the attention half of one
//  visit, because that half is where a mistake is most likely (relative bias,
//  sink, grouped KV heads, two different head geometries) and it reads the
//  cache the position writes.
//
//  Layout rule, inherited from the DeepSeek executor: every "constant" is a
//  small buffer filled by the host, never a shader literal, so one pipeline
//  serves every layer and shape.
//

import Foundation
import Metal

// MARK: - Weight binding

/// Resolves a catalog role to the buffer and byte offset a kernel binds.
///
/// The shards are the app's existing zero-copy mappings, one `MTLBuffer` per
/// shard index, so a weight is `(buffer, offset)` and never a copy. A role that
/// is missing, or whose shard is not mapped, is an error that names it -- the
/// host weight source fails closed the same way.
nonisolated public final class Inkling2DeviceWeights {
    /// One expert's slice of a fused bank, as a kernel addresses it: the bank's
    /// buffer and base offset, plus this expert's own byte offset, row strides
    /// and outer scale.
    ///
    /// A tuple because every dispatch site binds the fields positionally; the
    /// alias exists so the mixture can carry eight of them through a resolution
    /// pass before encoding anything.
    ///
    /// `fileOffsetsAreValid` is false when a load passed no `shardFileOrigins`
    /// for one of the bank's two shards. The two offsets below are then
    /// meaningless, and a `pread` reader that used them would read a plausible
    /// range of the wrong bytes rather than failing -- so the expert arena
    /// refuses them instead of defaulting the origin to 0.
    public typealias ExpertBank = (
        buffer: MTLBuffer, baseOffset: UInt64, expertOffset: UInt64,
        rowStride: Int, scaleBuffer: MTLBuffer, scaleBaseOffset: UInt64,
        scaleExpertOffset: UInt64, scaleRowStride: Int,
        layout: Inkling2ExpertQuantLayout, amax: Float, denominator: Float,
        fileWeightOffset: UInt64, fileScaleOffset: UInt64, fileOffsetsAreValid: Bool
    )

    /// Everything `expertBank` derives that does not depend on the expert.
    ///
    /// The banks are uniform by construction -- a fused `[experts][rows][cols]`
    /// bank with one scale companion -- so the expert only decides a stride. A
    /// header is therefore the whole resolve minus two multiplies, and it is a
    /// pure function of `(role, layer)`.
    nonisolated public struct Inkling2BankHeader {
        public let expertCount: Int
        public let rows: Int
        public let columns: Int
        public let scaleRows: Int
        public let scaleColumns: Int
        public let weightWidth: Int
        public let scaleWidth: Int
        public let layout: Inkling2ExpertQuantLayout
        public let buffer: MTLBuffer
        public let baseOffset: UInt64
        public let scaleBuffer: MTLBuffer
        public let scaleBaseOffset: UInt64
        public let fileWeightBase: UInt64
        public let fileScaleBase: UInt64
        /// Whether the load passed an origin for both of this bank's shards.
        /// False makes the two offsets above meaningless, never zero-based.
        public let fileOffsetsAreValid: Bool
        /// NVFP4's per-expert amax, or nil for MXFP8 (which has none).
        public let amax: [Float]?
        /// NVFP4's one outer-scale denominator.
        public let denominator: Float

        /// Bytes one expert's weight bank occupies.
        public var expertWeightStride: UInt64 {
            UInt64(rows) &* UInt64(columns) &* UInt64(weightWidth)
        }

        /// Bytes one expert's scale companion occupies.
        public var expertScaleStride: UInt64 {
            UInt64(scaleRows) &* UInt64(scaleColumns) &* UInt64(scaleWidth)
        }
    }

    /// Whether `expertBank` answers from a header.
    ///
    /// On since slice 61; off is the per-call resolve the header is measured
    /// against (`testWhatTheCatalogTableAndTheBankHeaderAreWorthToAPosition`),
    /// never a production setting.
    nonisolated(unsafe) public static var cachesBankHeaders = true

    public let config: Inkling2Config
    public let catalog: Inkling2WeightCatalog
    private let shardBuffers: [UInt32: MTLBuffer]
    /// Where each shard's BUFFER starts inside its file.
    ///
    /// A buffer's offsets are relative to the buffer, and after segmentation
    /// that is not the file: a reader that opens the file itself (the expert
    /// arena's `pread`) needs the origin added back, or it reads a plausible
    /// range of the wrong bytes. Empty means "buffers are whole shards".
    private let fileOrigins: [UInt32: UInt64]
    /// Dequantized FP32 matrices, keyed by role and layer.
    ///
    /// The small vectors this graph needs as VALUES (the relative bank, the
    /// convolution taps, the clip scales) are read from the shards on the host,
    /// and a visit asks for the same ones on every position: without this, one
    /// turn re-decoded them 48 times per token.
    ///
    /// Guarded because the executor is reachable from more than one task: a
    /// turn runs on its own detached task, and the measurement probes (a profile
    /// pass, a parity capture) resolve matrices from the task that times them.
    /// The arenas and route tables below are NOT behind this lock because they
    /// are single-flight instead -- `installExpertArena` runs before a turn is
    /// registered and `mixtureTables` is only mutated from the visit that owns
    /// the executor -- and `Inkling2ExpertArena` carries its own lock rather than
    /// relying on that.
    private let cacheLock = NSLock()
    private var matrixCache: [String: [Float]] = [:]
    /// Bank headers, keyed by role and layer, under the same lock.
    ///
    /// A bank's shape, dtypes, offsets, layout and outer scales depend on
    /// `(role, layer)` and NOT on the expert, but `expertBank` re-derived all of
    /// them per call: six string-keyed catalog lookups, four `uppercased()`
    /// allocations in the layout inference and two locked matrix hits, 96 times a
    /// position, which the encode census billed at 0.19 ms (2 us a call). The
    /// header resolves that once; an expert slice is then its stride times the
    /// index.
    private var bankHeaders: [Int: Inkling2BankHeader] = [:]


    public init(
        config: Inkling2Config, catalog: Inkling2WeightCatalog, shardBuffers: [UInt32: MTLBuffer],
        fileOrigins: [UInt32: UInt64] = [:]
    ) {
        self.config = config
        self.catalog = catalog
        self.shardBuffers = shardBuffers
        self.fileOrigins = fileOrigins
    }

    /// One tensor's buffer and byte offset, for a kernel's `[[buffer(n)]]` plus
    /// its `weightOffset` constant.
    public func tensor(
        _ role: Inkling2TensorRole, layer: Int? = nil
    ) throws -> (buffer: MTLBuffer, offset: UInt64) {
        guard let ref = catalog.tensor(role, layer: layer) else {
            throw Inkling2ForwardError.missingWeight(
                "\(role.rawValue)\(layer.map { " layer \($0)" } ?? "")"
            )
        }
        guard let shard = ref.shardIndex, let buffer = shardBuffers[shard] else {
            throw Inkling2ForwardError.missingWeight("\(ref.name): its shard is not mapped")
        }
        guard let offset = ref.byteOffset else {
            throw Inkling2ForwardError.missingWeight("\(ref.name): no byte offset")
        }
        return (buffer, offset)
    }

    /// A role's stored shape, straight from the catalog.
    public func shape(_ role: Inkling2TensorRole, layer: Int? = nil) throws -> [Int] {
        guard let ref = catalog.tensor(role, layer: layer) else {
            throw Inkling2ForwardError.missingWeight("\(role.rawValue)")
        }
        return ref.shape
    }

    /// A weight as the host graph sees it: dequantized FP32. Used only for the
    /// small vectors the kernels need as VALUES (the relative bank, clip
    /// scales), never for a stage the port exists to move -- those read the
    /// stored bytes directly.
    public func hostMatrix(_ role: Inkling2TensorRole, layer: Int? = nil) throws -> [Float] {
        guard Inkling2EncodeCensus.isEnabled else { return try cachedMatrix(role, layer: layer) }
        let began = Inkling2EncodeCensus.began()
        let matrix = try cachedMatrix(role, layer: layer)
        Inkling2EncodeCensus.finished(.hostMatrices, since: began)
        return matrix
    }

    /// The locked cache `hostMatrix` bills. Split out so the census can time the
    /// lock and the key it hashes without a closure in the measured path.
    private func cachedMatrix(
        _ role: Inkling2TensorRole, layer: Int?
    ) throws -> [Float] {
        let key = "\(role.rawValue)|\(layer.map(String.init) ?? "-")"
        cacheLock.lock()
        if let cached = matrixCache[key] {
            cacheLock.unlock()
            return cached
        }
        cacheLock.unlock()
        let matrix = try Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        ).matrix(role, layer: layer)
        cacheLock.lock()
        matrixCache[key] = matrix
        cacheLock.unlock()
        return matrix
    }

    public func dtype(_ role: Inkling2TensorRole, layer: Int? = nil) throws -> String {
        guard let ref = catalog.tensor(role, layer: layer) else {
            throw Inkling2ForwardError.missingWeight("\(role.rawValue)")
        }
        return ref.dtype
    }

    /// Whether a shard's position inside its FILE is known.
    ///
    /// A reader that opens the file itself -- the expert arena's `pread` -- must
    /// have it: segmentation rewrites a tensor's offset to be segment-relative,
    /// so an empty origin set means "these buffers are whole shards", which a
    /// segmented model is not. A caller that segmented has to pass
    /// `fileOrigins`; an arena installed without one would fill its slots with
    /// plausible wrong bytes and report hits over them.
    public func knowsFileOrigin(of shard: UInt32) -> Bool {
        fileOrigins[shard] != nil
    }

    /// One expert's slice of a FUSED bank, resolved.
    ///
    /// The catalog holds a bank whole (`[experts][rows][columns]`), so expert
    /// `e` starts at `e * rows * columns * width`; a tensor offset inside a
    /// shard is not 256-byte aligned, so every one of these travels as a
    /// `constant` and the kernel adds it. The layout is inferred from the
    /// published dtypes exactly as the host source infers it -- a bank read as
    /// the wrong layout dequantizes to plausible numbers, not to a crash.
    public func expertBank(
        _ role: Inkling2TensorRole, layer: Int, expert: Int
    ) throws -> ExpertBank {
        guard Inkling2EncodeCensus.isEnabled else {
            return try expertBankShipped(role, layer: layer, expert: expert)
        }
        let began = Inkling2EncodeCensus.began()
        let bank = try expertBankShipped(role, layer: layer, expert: expert)
        Inkling2EncodeCensus.finished(.expertBanks, since: began)
        return bank
    }

    /// The shipped resolve: a cached header when the seam is on, the per-call
    /// derivation below when it is not.
    @inline(__always)
    private func expertBankShipped(
        _ role: Inkling2TensorRole, layer: Int, expert: Int
    ) throws -> ExpertBank {
        guard Self.cachesBankHeaders else {
            return try resolvedBank(role, layer: layer, expert: expert)
        }
        let header = try bankHeader(role, layer: layer)
        guard expert >= 0, expert < header.expertCount else {
            throw Inkling2ForwardError.missingWeight(
                "\(role.rawValue) layer \(layer) expert \(expert)"
            )
        }
        let weightOffset = UInt64(expert) &* header.expertWeightStride
        let scaleOffset = UInt64(expert) &* header.expertScaleStride
        var amax: Float = 1
        var denominator: Float = 1
        if let values = header.amax {
            amax = values[expert]
            denominator = header.denominator
        }
        return (
            header.buffer, header.baseOffset, weightOffset,
            header.columns,
            header.scaleBuffer, header.scaleBaseOffset,
            scaleOffset,
            header.scaleColumns, header.layout, amax, denominator,
            header.fileWeightBase &+ weightOffset, header.fileScaleBase &+ scaleOffset,
            header.fileOffsetsAreValid
        )
    }

    /// A bank's quantization layout without resolving an expert slice.
    ///
    /// What the mixture encode actually wants: it reads `layout` off expert 0
    /// twice a visit only because that was the cheapest way to ask.
    public func expertLayout(
        _ role: Inkling2TensorRole, layer: Int
    ) throws -> Inkling2ExpertQuantLayout {
        guard Self.cachesBankHeaders else {
            return try resolvedBank(role, layer: layer, expert: 0).layout
        }
        return try bankHeader(role, layer: layer).layout
    }

    /// The resolve `expertLayout` and the uncached arm bill: six catalog
    /// lookups, the layout inference and (NVFP4) two locked matrices.
    private func bankHeader(
        _ role: Inkling2TensorRole, layer: Int
    ) throws -> Inkling2BankHeader {
        let key = role.ordinal << 16 | (layer + 1)
        cacheLock.lock()
        if let cached = bankHeaders[key] {
            cacheLock.unlock()
            return cached
        }
        cacheLock.unlock()
        let header = try resolveBankHeader(role, layer: layer)
        cacheLock.lock()
        bankHeaders[key] = header
        cacheLock.unlock()
        return header
    }

    /// The per-expert NVFP4 amax table, checked against the bank's OWN expert
    /// count before anything indexes it.
    ///
    /// `expertBank` reads `amax[expert]` with `expert` bounded by the bank's
    /// `shape[0]` -- a count from the WEIGHT tensor -- and until this check the
    /// table's own length was never consulted, so a checkpoint that published
    /// fewer amax values than experts indexed past the end of the array: a
    /// Swift trap, which is the one failure this file answers by name
    /// everywhere else. Both resolutions go through here (the cached header and
    /// the per-call arm), so the two cannot disagree about which tables are
    /// usable.
    fileprivate func amaxTable(
        _ role: Inkling2TensorRole, layer: Int, experts: Int
    ) throws -> [Float] {
        let values = try hostMatrix(role, layer: layer)
        guard values.count >= experts else {
            throw Inkling2ForwardError.shapeMismatch(
                "\(role.rawValue) layer \(layer) publishes \(values.count) amax value(s) "
                    + "for \(experts) expert(s)"
            )
        }
        return values
    }

    /// One scalar companion tensor -- an outer-scale denominator the mixture
    /// divides an amax by -- read as a single value.
    ///
    /// `hostMatrix(role, layer: layer)[0]` was the read at every site, and an
    /// empty tensor is a Swift trap in the load path rather than the named
    /// refusal this file answers with everywhere else. The length is a
    /// checkpoint fact, like the amax table's, so it is checked rather than
    /// assumed.
    fileprivate func scalarCompanion(
        _ role: Inkling2TensorRole, layer: Int
    ) throws -> Float {
        let values = try hostMatrix(role, layer: layer)
        guard let first = values.first else {
            throw Inkling2ForwardError.shapeMismatch(
                "\(role.rawValue) layer \(layer) publishes no value where one scalar is read"
            )
        }
        return first
    }

    /// One `(role, layer)` bank derived from the catalog.
    private func resolveBankHeader(
        _ role: Inkling2TensorRole, layer: Int
    ) throws -> Inkling2BankHeader {
        let scaleRole: Inkling2TensorRole = role == .expertW13 ? .expertW13Scale : .expertW2Scale
        let ref = catalog.tensor(role, layer: layer)
        let scaleRef = catalog.tensor(scaleRole, layer: layer)
        guard let bank = ref, let scale = scaleRef, bank.shape.count == 3, scale.shape.count == 3
        else {
            throw Inkling2ForwardError.missingWeight("\(role.rawValue) layer \(layer)")
        }
        guard let shard = bank.shardIndex, let buffer = shardBuffers[shard],
              let baseOffset = bank.byteOffset else {
            throw Inkling2ForwardError.missingWeight("\(bank.name): its shard is not mapped")
        }
        guard let scaleShard = scale.shardIndex, let scaleBuffer = shardBuffers[scaleShard],
              let scaleBaseOffset = scale.byteOffset else {
            throw Inkling2ForwardError.missingWeight("\(scale.name): its shard is not mapped")
        }
        let w13 = catalog.tensor(.expertW13, layer: layer)
        let w13Scale = catalog.tensor(.expertW13Scale, layer: layer)
        let w2 = catalog.tensor(.expertW2, layer: layer)
        let w2Scale = catalog.tensor(.expertW2Scale, layer: layer)
        guard let w13, let w13Scale, let w2, let w2Scale else {
            throw Inkling2ForwardError.missingWeight("a bank or its scale is missing on layer \(layer)")
        }
        let layout: Inkling2ExpertQuantLayout
        switch Inkling2ExpertQuantLayout.infer(
            w13: w13, w13Scale: w13Scale, w2: w2, w2Scale: w2Scale, config: config
        ) {
        case .success(let inferred): layout = inferred
        case .failure(let error): throw Inkling2ForwardError.unsupported(error.description)
        }
        var amax: [Float]?
        var denominator: Float = 1
        if layout == .nvfp4 {
            let amaxRole: Inkling2TensorRole = role == .expertW13 ? .expertW13Amax : .expertW2Amax
            let denominatorRole: Inkling2TensorRole =
                role == .expertW13 ? .expertW13OuterScaleDenominator : .expertW2OuterScaleDenominator
            amax = try amaxTable(amaxRole, layer: layer, experts: bank.shape[0])
            denominator = try scalarCompanion(denominatorRole, layer: layer)
        }
        return Inkling2BankHeader(
            expertCount: bank.shape[0],
            rows: bank.shape[1],
            columns: bank.shape[2],
            scaleRows: scale.shape[1],
            scaleColumns: scale.shape[2],
            weightWidth: Inkling2SnapshotWeights.elementWidth(bank.dtype),
            scaleWidth: Inkling2SnapshotWeights.elementWidth(scale.dtype),
            layout: layout,
            buffer: buffer,
            baseOffset: baseOffset,
            scaleBuffer: scaleBuffer,
            scaleBaseOffset: scaleBaseOffset,
            fileWeightBase: (fileOrigins[shard] ?? 0) + baseOffset,
            fileScaleBase: (fileOrigins[scaleShard] ?? 0) + scaleBaseOffset,
            fileOffsetsAreValid: fileOrigins[shard] != nil && fileOrigins[scaleShard] != nil,
            amax: amax,
            denominator: denominator
        )
    }

    /// The resolve `expertBank` bills: four catalog lookups, the layout
    /// inference and the cached amax/denominator pair, per call.
    private func resolvedBank(
        _ role: Inkling2TensorRole, layer: Int, expert: Int
    ) throws -> ExpertBank {
        let scaleRole: Inkling2TensorRole = role == .expertW13 ? .expertW13Scale : .expertW2Scale
        let ref = catalog.tensor(role, layer: layer)
        let scaleRef = catalog.tensor(scaleRole, layer: layer)
        guard let bank = ref, let scale = scaleRef, bank.shape.count == 3, scale.shape.count == 3,
              expert >= 0, expert < bank.shape[0] else {
            throw Inkling2ForwardError.missingWeight("\(role.rawValue) layer \(layer) expert \(expert)")
        }
        guard let shard = bank.shardIndex, let buffer = shardBuffers[shard],
              let baseOffset = bank.byteOffset else {
            throw Inkling2ForwardError.missingWeight("\(bank.name): its shard is not mapped")
        }
        guard let scaleShard = scale.shardIndex, let scaleBuffer = shardBuffers[scaleShard],
              let scaleBaseOffset = scale.byteOffset else {
            throw Inkling2ForwardError.missingWeight("\(scale.name): its shard is not mapped")
        }
        let rows = bank.shape[1]
        let columns = bank.shape[2]
        let width = Inkling2SnapshotWeights.elementWidth(bank.dtype)
        let scaleRows = scale.shape[1]
        let scaleColumns = scale.shape[2]
        let scaleWidth = Inkling2SnapshotWeights.elementWidth(scale.dtype)

        let w13 = try catalog.tensor(.expertW13, layer: layer)
        let w13Scale = try catalog.tensor(.expertW13Scale, layer: layer)
        let w2 = try catalog.tensor(.expertW2, layer: layer)
        let w2Scale = try catalog.tensor(.expertW2Scale, layer: layer)
        guard let w13, let w13Scale, let w2, let w2Scale else {
            throw Inkling2ForwardError.missingWeight("a bank or its scale is missing on layer \(layer)")
        }
        let layout: Inkling2ExpertQuantLayout
        switch Inkling2ExpertQuantLayout.infer(
            w13: w13, w13Scale: w13Scale, w2: w2, w2Scale: w2Scale, config: config
        ) {
        case .success(let inferred): layout = inferred
        case .failure(let error): throw Inkling2ForwardError.unsupported(error.description)
        }

        var amax: Float = 1
        var denominator: Float = 1
        if layout == .nvfp4 {
            let amaxRole: Inkling2TensorRole = role == .expertW13 ? .expertW13Amax : .expertW2Amax
            let denominatorRole: Inkling2TensorRole =
                role == .expertW13 ? .expertW13OuterScaleDenominator : .expertW2OuterScaleDenominator
            amax = try amaxTable(amaxRole, layer: layer, experts: bank.shape[0])[expert]
            denominator = try scalarCompanion(denominatorRole, layer: layer)
        }
        let expertByteOffset = UInt64(expert) * UInt64(rows) * UInt64(columns) * UInt64(width)
        let expertScaleOffset = UInt64(expert) * UInt64(scaleRows) * UInt64(scaleColumns) * UInt64(scaleWidth)
        // The same two ranges as FILE offsets, which is what a `pread` reader
        // (the expert arena) needs: the buffer's offsets are relative to a
        // segment once the shard was segmented. They are only meaningful when
        // the load passed an origin for both shards, which is what the flag
        // reports: an unknown origin is NOT 0, because a reader would then read
        // a plausible range of the wrong bytes and report a hit over them.
        let origin = fileOrigins[shard]
        let scaleOrigin = fileOrigins[scaleShard]
        let fileWeight = (origin ?? 0) + baseOffset + expertByteOffset
        let fileScale = (scaleOrigin ?? 0) + scaleBaseOffset + expertScaleOffset
        return (
            buffer, baseOffset, expertByteOffset,
            columns,
            scaleBuffer, scaleBaseOffset,
            expertScaleOffset,
            scaleColumns, layout, amax, denominator, fileWeight, fileScale,
            origin != nil && scaleOrigin != nil
        )
    }
}

// MARK: - Workspace

/// How a visit's attention rows are split across threadgroups.
///
/// The single-threadgroup kernel gives one visit `numAttentionHeads`
/// threadgroups of 32 lanes and walks every row serially, so its cost is one
/// reduction and three barriers per row. Splitting the rows measured 13.5x at
/// 1,024 rows, 15.2x at 4,096 and 35.2x at 8,192, with a one-split control at
/// 1.00x -- the split, not the rewrite, is the win
/// (`Inkling2DeviceKernelTests.testWhatSplittingALongVisitRowsCostsAndWhetherItAgrees`).
///
/// Where the cut goes was swept over the whole surface in slice 52
/// (`Inkling2DeviceKernelTests.testWhereTheAttentionSplitShouldCutItsRows`, 512
/// to 32,768 rows against eleven split counts), and the curve is shallow: every
/// count from 32 to 256 lands within 1.2x of the best at any one length, so a
/// chunk of 64 is a fair cut and is exactly the best at 4,096 rows.
///
/// What the sweep did find is that a fixed CHUNK is the wrong rule at the SHORT
/// end. This stage is latency-bound there, so the split count has to stay up
/// while the chunk shrinks: the chunk rule gave the 1,024-row window -- every
/// sliding visit, and every full visit until the context passes the window --
/// only 16 splits where 32 measured 1.49x faster, and 512 rows only 8 where 32
/// measured 2.11x faster. So the split count has a floor of 32, which changes
/// nothing at 2,048 rows and above and is what fills the machine below it.
///
/// The sweep also prices the opposite move, and it is deliberately NOT taken: a
/// ceiling of 96 would be 1.16x faster at 16,384 rows and 1.08x at 32,768, but
/// 1.07x SLOWER at 4,096. That is a trade, while the floor is free.
///
/// Every plan gives every split at least one row, which is what lets the kernel
/// write its slot unconditionally. The floor can break that on its own -- at a
/// row count just under a multiple of the floor, the even chunk leaves the last
/// split empty, and an unwritten slot makes the combine read the PREVIOUS
/// position's statistics as a plausible score -- so the plan re-derives the
/// split count from the chunk when the floor would overrun.
nonisolated public enum Inkling2AttentionSplit {
    /// The partials buffer's bound, and the split count's hard cap.
    public static let maximumSplits = 256
    /// The fewest splits a visit takes, so a short row count still fills the
    /// machine: 24 heads x 32 splits is 768 threadgroups of 32 lanes.
    public static let minimumSplits = 32
    public static let targetChunk = 64
    /// The device's 32,768 B of threadgroup memory, less the 32 reduction slots,
    /// for a split that stages ONE row per chunk row.
    public static let maximumChunk = 8_160

    /// The same ceiling, measured in CHUNK rows for a split that stages
    /// `stagedRowsPerChunk` rows per chunk row.
    ///
    /// The per-head form stages one row; the grouped form stages one per query
    /// head in the group (three on this checkpoint), so its budget is a third of
    /// the rows. A caller that stages the wider shape has to ask for the
    /// narrower ceiling -- dispatching `32 + 3 * chunk` floats under the
    /// per-head guard overflowed the device's 32,768 bytes by 2 * chunk floats
    /// from chunk 2,721, which is a long context (a split count of 256 means
    /// ~697k rows) rather than an impossible one.
    public static func maximumChunk(stagedRowsPerChunk: Int) -> Int {
        let slack = 8_192 - 32
        return max(1, slack / max(1, stagedRowsPerChunk))
    }

    public static func plan(rowCount: Int) -> (splits: Int, chunk: Int) {
        let rows = max(1, rowCount)
        let wanted = (rows + targetChunk - 1) / targetChunk
        var splits = min(maximumSplits, max(minimumSplits, wanted))
        var chunk = (rows + splits - 1) / splits
        // A floor of `minimumSplits` can leave the last split no row, and a
        // split that publishes nothing leaves the previous position's partial
        // where the combine reads it. Deriving the split count from the chunk
        // cannot: the ceiling guarantees `splits * chunk >= rows` and
        // `(splits - 1) * chunk < rows` together.
        if (splits - 1) * chunk >= rows {
            splits = (rows + chunk - 1) / chunk
        }
        // No `precondition` here. `chunk` is the caller's row count over the split
        // count, so it grows with a checkpoint's window, and trapping on it killed
        // the process inside a budget calculation rather than naming the
        // configuration. The CEILING is `attention`'s to enforce, because only the
        // caller knows how many rows its threadgroup stages per chunk row, and it
        // does: `threadgroupFloats = 32 + plan.chunk` for the per-head form and
        // `maximumChunk(stagedRowsPerChunk:)` for the grouped one.
        return (splits, chunk)
    }
}

/// The pieces of an attention tail, in the order the tail encodes them.
///
/// The stage is ONE command buffer, so the profile can only bill its wall and
/// its device window; what fills that window is this list. The cut is the
/// tail's own structure -- one dispatch group each, plus the one stage that
/// folds into it -- so a difference against the unarmed arm prices a piece
/// without inventing an isolated fixture the production graph never runs.
///
/// `mlpFront` is in the list because it rides the same buffer, but its price is
/// read the other way: `foldsMLPFront` off moves it into a buffer of its own,
/// where the profile already bills it as `mlpFront`.
nonisolated public enum Inkling2AttentionTailPiece: String, Sendable, CaseIterable {
    /// The split attention kernel and its combine: the only piece that grows
    /// with the row count.
    case attention
    /// The output gate's projection, `heads * headDim` by `hidden`.
    case gate
    /// The gate multiply over `heads * headDim`.
    case gateMultiply
    /// The grouped output projection, `hidden` by `heads * headDim`. Together
    /// with `gate` this is the tail's weight traffic.
    case output
    /// The post-attention convolution, which writes the vector the MLP front
    /// reads.
    case convolution
    /// The MLP front (residual add, block read, controller gate, norm, router),
    /// folded into this buffer since slice 46.
    case mlpFront
}

/// The device buffers a visit's stages share.
///
/// Sized for ONE position and one visit: the staging vectors are
/// `hiddenSize`-wide (the widest a single stage produces), and the KV rows live
/// in the sequence's own per-visit buffers rather than here. A batched form
/// would replicate the staging by slot, which is why the vector strides are
/// explicit parameters on the kernels rather than assumed.
nonisolated public final class Inkling2DeviceWorkspace {
    public let hidden: MTLBuffer
    public let attentionInput: MTLBuffer
    public let query: MTLBuffer
    public let key: MTLBuffer
    public let value: MTLBuffer
    public let gate: MTLBuffer
    public let attentionOutput: MTLBuffer
    /// The convolved K/V, kept apart from the projections that feed them: the
    /// visit's convolution history advances by the PRE-convolution value, so
    /// the projection must survive the convolution to be pushed.
    public let convolvedKey: MTLBuffer
    public let convolvedValue: MTLBuffer
    /// The MLP half's staging: router scores, the top-k selection, one expert's
    /// gate/up rows and its down projection, and the running mixture.
    public let routerScores: MTLBuffer
    public let routeIndices: MTLBuffer
    public let routeWeights: MTLBuffer
    /// One visit's route plan (slice 48): the slot and outer scales of each
    /// routed expert, gathered out of its layer's table by the router's own
    /// indices so the host never reads the selection back. One entry per route.
    public let routePlan: MTLBuffer
    public let expertGateUp: MTLBuffer
    public let expertIntermediate: MTLBuffer
    public let expertDown: MTLBuffer
    /// One slice per routed expert (slice 56): the fused route form writes all
    /// `topK` routes' gate/up, intermediate and down rows side by side, so one
    /// dispatch per kernel covers the whole mixture. Allocated unconditionally
    /// -- 166 KB at the published widths -- and kept apart from the single-route
    /// buffers above so the per-route form and the fused form can never alias.
    public let expertGateUpRoutes: MTLBuffer
    public let expertIntermediateRoutes: MTLBuffer
    public let expertDownRoutes: MTLBuffer
    public let residualAccumulator: MTLBuffer
    public let projectionOutput: MTLBuffer
    /// One visit's key and value rows, staged from the sequence state before an
    /// attention dispatch. The state itself stays host-side (it is what makes a
    /// resume provable), so a device attention reads a copy; the rows are
    /// `kvWidth` wide and the buffer holds the checkpoint's maximum context.
    ///
    /// How the rows are held matches `stagedStorage`: FP32 rows for the
    /// reference path, one signed byte plus one FP16 scale per (row, KV head)
    /// for `.int8`. The INT8 staging is a quarter of the bytes, and it is also
    /// a straight byte copy -- the cache's own rows are already in the kernel's
    /// form, so the host never dequantizes to move them.
    public let stagedKeys: MTLBuffer
    public let stagedValues: MTLBuffer
    public let stagedKeyScales: MTLBuffer
    public let stagedValueScales: MTLBuffer
    public let stagedCapacity: Int
    /// The storage the staging buffers were laid out for. A visit whose own
    /// cache holds a different form cannot be staged into them (see `stage`):
    /// reading one-byte rows as floats is a wrong number, not an error the GPU
    /// would report.
    public let stagedStorage: Inkling2KVStorage
    /// The attention stage's remaining inputs, all small host-computed vectors:
    /// the three projection inputs, the post-clip relative states and the sink
    /// logits. `bank` keeps a buffer for the relative-bank staging a caller does
    /// itself; the graph binds a per-layer cached copy instead (slice 59), so a
    /// position stops re-copying the same checkpoint constants on every visit.
    public let queryInput: MTLBuffer
    public let keyInput: MTLBuffer
    public let valueInput: MTLBuffer
    public let relativeStates: MTLBuffer
    public let sinkLogits: MTLBuffer
    public let bank: MTLBuffer
    /// The attention's per-row scores, for a parity check of the stage inside.
    public let scoreDump: MTLBuffer
    /// One split's local max, denominator and unnormalized value fold, for every
    /// (split, head) pair the widest visit can dispatch. Laid out
    /// `[split][head][headDim + 2]` and sized for `maximumSplits` on the wider
    /// of the two head geometries.
    public let attentionPartials: MTLBuffer
    /// The unembedding's output: one FP32 logit per vocab row, so it is the one
    /// workspace buffer sized by the vocabulary rather than by the width.
    public let headLogits: MTLBuffer
    /// The MLP half's front, when a visit folds it into the attention half's
    /// last command buffer (slice 46). `mlpStack` holds the block-attention
    /// read's rows flattened one hidden-wide row each; `mlpResidual` is the
    /// residual the mixture adds AFTER its convolution; `mlpInput` is the
    /// read's output (the gate's input, then the router's input through the
    /// norm); the rest are the controller gate's joined input, its rank-wide
    /// projection and its two hidden-wide halves.
    public let mlpStack: MTLBuffer
    /// The most stack rows one visit can hand the read.
    public let mlpStackRows: Int
    public let mlpResidual: MTLBuffer
    public let mlpInput: MTLBuffer
    public let mlpQuery: MTLBuffer
    public let mlpMessage: MTLBuffer
    public let mlpJoined: MTLBuffer
    public let mlpGate: MTLBuffer
    public let mlpForget: MTLBuffer
    public let mlpGain: MTLBuffer
    /// The attention half's input rule when it runs on the device (slice 47):
    /// `attnReads` holds the host block read's three rows (the gates' `current`
    /// rows), `attnMessages` the three cross-pass messages (each gate's other
    /// half), and `attnGate` the rank-wide vector one gate computes before its
    /// apply. The gates write `attnReads` in place and the norms write
    /// `queryInput`/`keyInput`/`valueInput`, which the projections already bind.
    public let attnReads: MTLBuffer
    public let attnMessages: MTLBuffer
    public let attnGate: MTLBuffer
    /// A full layer's per-head dynamic convolution taps: `weight_proj` applied
    /// to the NORMED projection input, one `kernel`-wide row per KV head. Only
    /// used when the input rule ran on the device -- the host path projects and
    /// stages them itself -- so it is one small buffer for both geometries.
    public let convTaps: MTLBuffer

    /// Whether this workspace carries the chronological KV staging mirror.
    ///
    /// Every walk binds the visit's own ring (slice 44), so the mirror is read
    /// only by the A/B copy arm, the INT8 path and a test that dispatches the
    /// attention kernel directly. A PREFILL's second in-flight workspace
    /// (slice 67) takes none of those, and a staging mirror of a long prompt is
    /// RAM for rows nothing reads -- so it is built without one, and `stage`
    /// refuses by name rather than answering zero rows.
    public let includesKVStaging: Bool

    /// The most stack rows one visit's MLP read can be handed.
    ///
    /// The walk appends a block state at every boundary layer, resets the stack
    /// to the pre-loop entries at each pass, and the read of a boundary layer
    /// adds its seed on top -- so the deepest read is one row past every append
    /// the schedule makes, and one row of slack covers a config whose rates land
    /// exactly on the bound.
    ///
    /// It is a function of the config rather than of an instance so the bound
    /// can be asserted against a schedule with no device (slice 46).
    public static func mlpStackRows(config: Inkling2Config) -> Int {
        let block = max(1, config.nLayersPerAttnResBlock)
        func appends(_ layers: Range<Int>) -> Int {
            layers.reduce(0) { $0 + ($1 % block == 0 ? 1 : 0) }
        }
        let preLoop = appends(0..<config.loopCoreStart)
        let perPass = appends(config.loopCoreStart..<config.loopCoreEnd)
        let postLoop = appends(config.loopCoreEnd..<config.numHiddenLayers)
        return preLoop + perPass + postLoop + 2
    }

    /// `stagedPositions` bounds the KV staging, i.e. the longest sequence one
    /// attention dispatch can read. The default is the checkpoint's declared
    /// maximum, but a turn is capped by its KV budget, so the engine passes the
    /// cap it provisioned for -- the declared maximum at these widths is
    /// gigabytes of staging for rows that can never exist.
    ///
    /// `storage` is the form the KV staging buffers are laid out for, and the
    /// sequence this workspace serves must hold its rows the same way.
    public init(
        device: MTLDevice,
        config: Inkling2Config,
        stagedPositions: Int? = nil,
        storage: Inkling2KVStorage = .float32,
        includesKVStaging: Bool = true
    ) throws {
        self.includesKVStaging = includesKVStaging
        let hiddenBytes = config.hiddenSize * MemoryLayout<Float>.stride
        // Every buffer below is filled by whichever visit runs, and the two
        // attention geometries need not agree: a sliding visit uses
        // `swa_num_attention_heads` / `swa_head_dim` / `swa_num_key_value_heads`.
        // Sizing these from the full-attention side alone is a heap overflow
        // waiting for a checkpoint whose SWA geometry is the wider one, with no
        // dispatch changed -- the published config has them equal, which is why
        // it has never been seen. The rest of this initializer already takes the
        // max (`scaleHeads`, `partialHeads`, `tapHeads`); these join it.
        let attentionWidth = max(
            config.numAttentionHeads * config.headDim,
            config.swaNumAttentionHeads * config.swaHeadDim
        )
        let kvWidth = max(
            config.numKeyValueHeads * config.headDim,
            config.swaNumKeyValueHeads * config.swaHeadDim
        )
        let attentionHeads = max(config.numAttentionHeads, config.swaNumAttentionHeads)
        func make(_ length: Int, _ label: String) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(length: max(length, 16), options: .storageModeShared) else {
                throw Inkling2ForwardError.unsupported("could not allocate the workspace's \(label)")
            }
            return buffer
        }
        hidden = try make(hiddenBytes, "hidden staging")
        attentionInput = try make(hiddenBytes, "attention input")
        query = try make(attentionWidth * MemoryLayout<Float>.stride, "query")
        key = try make(kvWidth * MemoryLayout<Float>.stride, "key")
        value = try make(kvWidth * MemoryLayout<Float>.stride, "value")
        gate = try make(attentionWidth * MemoryLayout<Float>.stride, "output gate")
        attentionOutput = try make(attentionWidth * MemoryLayout<Float>.stride, "attention output")
        convolvedKey = try make(kvWidth * MemoryLayout<Float>.stride, "convolved key")
        convolvedValue = try make(kvWidth * MemoryLayout<Float>.stride, "convolved value")
        routerScores = try make(config.numRoutedExperts * MemoryLayout<Float>.stride, "router scores")
        routeIndices = try make(config.numExpertsPerToken * MemoryLayout<UInt32>.stride, "route indices")
        routeWeights = try make(config.numExpertsPerToken * MemoryLayout<Float>.stride, "route weights")
        routePlan = try make(
            config.numExpertsPerToken * MemoryLayout<Inkling2RouteEntry>.stride, "route plan"
        )
        expertGateUp = try make(2 * config.moeIntermediateSize * MemoryLayout<Float>.stride, "expert gate/up")
        expertIntermediate = try make(config.moeIntermediateSize * MemoryLayout<Float>.stride, "expert intermediate")
        expertDown = try make(hiddenBytes, "expert down")
        expertGateUpRoutes = try make(
            config.numExpertsPerToken * 2 * config.moeIntermediateSize
                * MemoryLayout<Float>.stride,
            "expert gate/up routes"
        )
        expertIntermediateRoutes = try make(
            config.numExpertsPerToken * config.moeIntermediateSize * MemoryLayout<Float>.stride,
            "expert intermediate routes"
        )
        expertDownRoutes = try make(
            config.numExpertsPerToken * hiddenBytes, "expert down routes"
        )
        residualAccumulator = try make(hiddenBytes, "residual accumulator")
        projectionOutput = try make(hiddenBytes, "projection output")
        // The attention reads at most the window plus the compressed rows; the
        // checkpoint's declared maximum is the safe bound and a few dozen MB at
        // FP32, which is the same order as the host's own rows.
        stagedStorage = storage
        stagedCapacity = includesKVStaging
            ? max(1, stagedPositions ?? config.maxPositionEmbeddings)
            : 1
        let stagedBytes = stagedCapacity * kvWidth * storage.bytesPerElement
        stagedKeys = try make(stagedBytes, "staged keys")
        stagedValues = try make(stagedBytes, "staged values")
        // A scale is per (row, KV head), and the two geometries may disagree
        // about how many KV heads a visit has, so the block is sized by the
        // wider one. In FP32 storage this is a placeholder byte range: the
        // kernel is never handed it.
        let scaleHeads = max(config.numKeyValueHeads, config.swaNumKeyValueHeads)
        let scaleBytes = max(1, stagedCapacity * scaleHeads * storage.scaleBytesPerHead)
        stagedKeyScales = try make(scaleBytes, "staged key scales")
        stagedValueScales = try make(scaleBytes, "staged value scales")
        queryInput = try make(hiddenBytes, "query input")
        keyInput = try make(hiddenBytes, "key input")
        valueInput = try make(hiddenBytes, "value input")
        relativeStates = try make(
            attentionHeads * config.dRel * MemoryLayout<Float>.stride, "relative states"
        )
        sinkLogits = try make(attentionHeads * MemoryLayout<Float>.stride, "sink logits")
        bank = try make(
            config.dRel * max(config.relExtent, config.slidingWindowSize) * MemoryLayout<Float>.stride,
            "relative bank"
        )
        // The attention's score dump is sized at the checkpoint's declared
        // maximum, not at the provisioned budget: `prefillPartner` builds a
        // workspace with `stagedPositions: 1` as the "no staging mirror"
        // sentinel, and a full-attention ring can still hold every row the KV
        // budget allows, so the smaller bound would let a score write run past
        // the buffer. The over-allocation is a few MB and harmless (slice 120
        // left it deliberately).
        scoreDump = try make(config.maxPositionEmbeddings * MemoryLayout<Float>.stride, "score dump")
        let partialHeads = max(config.numAttentionHeads, config.swaNumAttentionHeads)
        let partialHeadDim = max(config.headDim, config.swaHeadDim)
        attentionPartials = try make(
            Inkling2AttentionSplit.maximumSplits * partialHeads * (partialHeadDim + 2)
                * MemoryLayout<Float>.stride,
            "attention split partials"
        )
        headLogits = try make(
            config.unpaddedVocabSize * MemoryLayout<Float>.stride, "head logits"
        )
        mlpStackRows = Inkling2DeviceWorkspace.mlpStackRows(config: config)
        mlpStack = try make(mlpStackRows * hiddenBytes, "mlp stack")
        mlpResidual = try make(hiddenBytes, "mlp residual")
        mlpInput = try make(hiddenBytes, "mlp input")
        mlpQuery = try make(hiddenBytes, "mlp read query")
        mlpMessage = try make(hiddenBytes, "mlp message")
        mlpJoined = try make(2 * hiddenBytes, "mlp gate input")
        mlpGate = try make(config.gateRank * MemoryLayout<Float>.stride, "mlp gate rank")
        mlpForget = try make(hiddenBytes, "mlp forget")
        mlpGain = try make(hiddenBytes, "mlp gain")
        // Three rows each: the reads and the messages are one per projection
        // (q, k, v), and a gate's apply writes its row back in place.
        attnReads = try make(3 * hiddenBytes, "attention gate reads")
        attnMessages = try make(3 * hiddenBytes, "attention gate messages")
        attnGate = try make(config.gateRank * MemoryLayout<Float>.stride, "attention gate rank")
        let tapHeads = max(config.numKeyValueHeads, config.swaNumKeyValueHeads)
        convTaps = try make(
            tapHeads * config.convKernelSize * MemoryLayout<Float>.stride,
            "dynamic convolution taps"
        )
    }

    /// Copies one visit's retained key and value rows into the staging buffers.
    /// Returns the row count; the caller passes it to the attention kernel with
    /// the visit's `windowStart`.
    ///
    /// In `.float32` this is one or two `memcpy` spans per region, straight out
    /// of the visit's flat ring, where it used to be one `vDSP_mmov` per row.
    /// The bytes and their order are identical -- it is a copy -- and the
    /// isolation probe priced the per-row form at 34.5 GB/s against 57.3 for a
    /// contiguous move (slice 38). In place the stage went 1.54/1.28 ->
    /// 0.79/0.65 ms a visit (slice 39), which is where the 8.4 MB this moves at
    /// the published window is the stage's entire cost.
    ///
    /// In `.int8` storage there is nothing to decode: the cache's rows are
    /// already one signed byte per element plus one FP16 scale per KV head, so
    /// the staging is a memcpy of both. Decoding on the host instead would cost
    /// a multiply per element per position AND the 4x staging buffer that the
    /// quantized cache exists to avoid.
    public func stage(
        _ state: Inkling2VisitState, profile: Inkling2VisitProfile? = nil
    ) throws -> Int {
        guard includesKVStaging else {
            throw Inkling2ForwardError.unsupported(
                "this workspace was built without the KV staging mirror; the visit it "
                    + "serves must bind its own ring"
            )
        }
        guard state.storage == stagedStorage else {
            throw Inkling2ForwardError.unsupported(
                "this workspace stages \(stagedStorage.rawValue) KV rows but the visit holds "
                    + "\(state.storage.rawValue): build the workspace for the same storage"
            )
        }
        let rows = state.rowCount
        let width = state.rowWidth
        // The staging buffers hold `stagedCapacity` rows of the width they were
        // built for, so BOTH dimensions have to fit -- a visit whose row is
        // wider than the buffer's would overrun it by `rows * width`. Returning
        // 0 here (which is what this did) handed the attention kernel a row
        // count of zero and left the PREVIOUS position's rows in the staging
        // buffers, i.e. it attended over a different position's keys rather than
        // refusing.
        let capacity = stagedKeys.length
            / (max(1, stagedStorage.bytesPerElement) * max(1, width))
        guard rows <= capacity, stagedValues.length >= rows * width * stagedStorage.bytesPerElement
        else {
            throw Inkling2ForwardError.unsupported(
                "this visit holds \(rows) row(s) of \(width) values, which does not fit the "
                    + "workspace's \(capacity)-row staging buffer: build it for the geometry "
                    + "this sequence runs"
            )
        }
        guard rows > 0, width > 0 else { return 0 }
        profile?.recordStagedShape(rows: rows, width: width, storage: stagedStorage.rawValue)
        var stamp = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
        switch stagedStorage {
        case .float32:
            let keyPointer = stagedKeys.contents().bindMemory(to: Float.self, capacity: rows * width)
            let valuePointer = stagedValues.contents().bindMemory(to: Float.self, capacity: rows * width)
            _ = state.copyKeyRows(into: keyPointer)
            if let profile, stamp != 0 {
                profile.recordDetail(
                    .rowStagingKeys, nanoseconds: DispatchTime.now().uptimeNanoseconds - stamp
                )
                stamp = DispatchTime.now().uptimeNanoseconds
            }
            _ = state.copyValueRows(into: valuePointer)
            if let profile, stamp != 0 {
                profile.recordDetail(
                    .rowStagingValues, nanoseconds: DispatchTime.now().uptimeNanoseconds - stamp
                )
            }
        case .int8:
            // The kernel indexes a scale by (row, KV head), so the cache's own
            // per-head count has to be this visit's -- a sequence built with a
            // different count would misread a row that is otherwise the right
            // bytes.
            let heads = state.heads
            guard heads > 0 else {
                throw Inkling2ForwardError.unsupported("an INT8 visit holds a row with no KV heads")
            }
            // The scale staging is sized by the workspace's WIDEST geometry
            // (`stagedCapacity * scaleHeads`), while the row guard above derives
            // its capacity from the key buffer at THIS visit's width -- so a
            // visit narrower than the widest one can pass that guard with more
            // rows than the scale buffers hold. Both are checked here, against
            // their own lengths, before either is bound.
            let scaleRowBytes = heads * MemoryLayout<UInt16>.stride
            let scaleCapacity = stagedKeyScales.length / max(1, scaleRowBytes)
            guard rows <= scaleCapacity,
                  stagedValueScales.length >= rows * scaleRowBytes else {
                throw Inkling2ForwardError.unsupported(
                    "this INT8 visit holds \(rows) row(s) of \(heads) KV-head scale(s), which "
                        + "does not fit the workspace's \(scaleCapacity)-row scale staging: "
                        + "build it for the geometry this sequence runs"
                )
            }
            let keyPointer = stagedKeys.contents().bindMemory(to: Int8.self, capacity: rows * width)
            let valuePointer = stagedValues.contents().bindMemory(to: Int8.self, capacity: rows * width)
            let keyScalePointer = stagedKeyScales.contents().bindMemory(
                to: UInt16.self, capacity: rows * heads
            )
            let valueScalePointer = stagedValueScales.contents().bindMemory(
                to: UInt16.self, capacity: rows * heads
            )
            for row in 0..<rows {
                guard let key = state.quantizedKey(row), let value = state.quantizedValue(row) else {
                    throw Inkling2ForwardError.unsupported(
                        "row \(row) of this INT8 visit has no stored bytes"
                    )
                }
                let bytes = min(width, key.stored.count)
                key.stored.withUnsafeBytes { source in
                    memcpy(keyPointer + row * width, source.baseAddress!, bytes)
                }
                value.stored.withUnsafeBytes { source in
                    memcpy(valuePointer + row * width, source.baseAddress!, min(bytes, value.stored.count))
                }
                key.scales.withUnsafeBytes { source in
                    memcpy(
                        keyScalePointer + row * heads, source.baseAddress!,
                        min(heads, key.scales.count) * MemoryLayout<UInt16>.stride
                    )
                }
                value.scales.withUnsafeBytes { source in
                    memcpy(
                        valueScalePointer + row * heads, source.baseAddress!,
                        min(heads, value.scales.count) * MemoryLayout<UInt16>.stride
                    )
                }
            }
            // The FP32 arm reads the visit's flat ring directly, so its row
            // cost is the copy above and nothing else. INT8 has to gather a
            // dequantizable row (values plus per-head scales) out of the ring
            // first, and that extraction is what this bucket names.
            if let profile, stamp != 0 {
                profile.recordDetail(
                    .rowStagingRows, nanoseconds: DispatchTime.now().uptimeNanoseconds - stamp
                )
            }
        }
        return rows
    }
}

// MARK: - Scalar arguments

/// Keeps every `constant` argument buffer alive for as long as a command buffer
/// may read it.
///
/// A dispatch reads its arguments when the GPU RUNS it, not when the host
/// encodes it, so a scalar freed at the end of the helper that made it is a
/// use-after-free -- and the GPU reports that as an address fault, not as a
/// wrong number. Per-helper arrays were tried and every new helper forgot one;
/// one arena owned by the caller of the whole sequence cannot.
nonisolated public final class Inkling2ScalarArena {
    private let device: MTLDevice
    private var buffers: [MTLBuffer] = []

    public init(device: MTLDevice) { self.device = device }

    /// A copy of `value` as a buffer, retained until the arena dies.
    ///
    /// A SCALAR argument belongs in `bind` instead: this allocates a whole
    /// `MTLBuffer` to carry four bytes, which is a cost slice 43 measured at
    /// 1.01 us a bind. What is left here is the A/B's other arm and a caller
    /// that needs the buffer itself rather than an argument binding.
    public func make<T>(_ value: T) -> MTLBuffer? {
        var copy = value
        guard let buffer = device.makeBuffer(
            bytes: &copy, length: MemoryLayout<T>.stride, options: .storageModeShared
        ) else { return nil }
        buffers.append(buffer)
        return buffer
    }

    /// A staged copy of a host array (weights, history, anything a kernel reads
    /// that is not already in a workspace buffer), retained until the arena is
    /// cleared. The same lifetime rule as `make`: a buffer the GPU reads must
    /// outlive the commit.
    public func make<Element>(staging values: [Element]) -> MTLBuffer? {
        guard Inkling2EncodeCensus.isEnabled else { return staged(values) }
        let began = Inkling2EncodeCensus.began()
        let buffer = staged(values)
        Inkling2EncodeCensus.finished(
            .stagedArrays, since: began,
            bytes: buffer == nil ? 0 : values.count * MemoryLayout<Element>.stride
        )
        return buffer
    }

    /// A buffer from the pool, rewritten with `values`, when one of that exact
    /// length is free. An EMPTY staging never takes one: the pool's copy holds
    /// the previous tenant's bytes, and a reader that trusts "zeroed" must not
    /// meet them.
    private func reuse<Element>(_ values: [Element]) -> MTLBuffer? {
        guard let stagingPool, !values.isEmpty else { return nil }
        let length = values.count * MemoryLayout<Element>.stride
        guard let buffer = stagingPool.take(length: length) else { return nil }
        values.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            buffer.contents().copyMemory(from: base, byteCount: raw.count)
        }
        buffers.append(buffer)
        return buffer
    }

    /// The allocation and copy `make(staging:)` bills: the shape is one call so
    /// the census can time it without a closure in the path it measures.
    private func staged<Element>(_ values: [Element]) -> MTLBuffer? {
        if let reused = reuse(values) { return reused }
        if let stagingPool { stagingPool.allocations += 1 }
        // A zero-length `makeBuffer(bytes:)` is not allowed, and an empty
        // history reads no row, so one zeroed element is a safe stand-in.
        // `makeBuffer(length:)` returns UNDEFINED contents -- not zeroed ones
        // -- so the element is written explicitly or a reader that trusts the
        // stand-in reads whatever the allocator returned. The element type is
        // generic and has no `zero`, so the zero is written as zero BYTES;
        // `unsafeBitCast(0, to: Element.self)` is not the way to get the value,
        // because it traps for any element wider than an Int (a Float's zero
        // is four bytes and an Int's is eight).
        let buffer: MTLBuffer?
        if values.isEmpty {
            buffer = device.makeBuffer(
                length: MemoryLayout<Element>.stride, options: .storageModeShared
            )
            if let buffer {
                buffer.contents().initializeMemory(
                    as: UInt8.self, repeating: 0, count: MemoryLayout<Element>.stride
                )
            }
        } else {
            buffer = values.withUnsafeBytes { raw in
                device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)
            }
        }
        if let buffer { buffers.append(buffer) }
        return buffer
    }

    /// Binds one scalar kernel argument, carrying it in the command buffer's own
    /// argument storage rather than allocating a buffer for it.
    ///
    /// `setBytes` copies the value into the encoder, so nothing has to outlive
    /// the commit -- which is exactly what `make` was doing, at the price of a
    /// whole `MTLBuffer` per argument. That price is the reason this exists: a
    /// routed expert binds 23 scalars across its four dispatches and a visit
    /// routes eight experts, so the mixture allocated 184 buffers a visit to
    /// carry under a kilobyte, and slice 43 measured that allocation, not the
    /// encoding, as most of the stage's 0.22 ms encode.
    ///
    /// `make` stays for what still needs a buffer: a host ARRAY
    /// (`make(staging:)`), which cannot travel inline.
    public func bind<T>(_ value: T, to encoder: MTLComputeCommandEncoder, index: Int) {
        if allocatesForScalars {
            encoder.setBuffer(make(value), offset: 0, index: index)
            return
        }
        withUnsafeBytes(of: value) { raw in
            encoder.setBytes(raw.baseAddress!, length: raw.count, index: index)
        }
    }

    /// Carries scalars in a `MTLBuffer` each, the way every dispatch bound them
    /// before slice 43.
    ///
    /// Off in every production path. This is the A/B's other arm and the reason
    /// it can be exact: the same `bind` call, the same dispatch, differing only
    /// in how the four bytes travel. A measurement that reverted the call sites
    /// instead would be comparing two builds.
    public var allocatesForScalars = false

    /// An executor-owned pool that `clear` hands finished staging buffers back
    /// to and `make(staging:)` takes them from. Nil for an arena that was
    /// constructed directly (every test, and the A/B's alloc-per-call arm).
    var stagingPool: Inkling2StagingPool?

    /// Releases the retained buffers: call once the command buffer has
    /// completed. With a pool they become reusable instead of garbage, which is
    /// the point -- a position stages hundreds of these a token.
    ///
    /// `recycles` is false for an arena whose wait was DEFERRED (slice 67). The
    /// pool's contract is that a buffer comes back only once the GPU has
    /// finished with it, and a pipeline cannot keep that contract by
    /// construction: two positions' arenas are alive at once and the sibling's
    /// buffers are handed to a LATER position while an earlier commit is still
    /// un-waited. Measured, that is not hypothetical -- a pipelined prefill with
    /// the pool on diverged from the serial walk by up to 1.2 on some rounds and
    /// not others, and the same run with `reusesStagingBuffers` off was
    /// bit-identical in every round and cost 0.2 ms of the pipeline's 4.06. So a
    /// deferred arena drops its buffers: a prefill stages its rows once each
    /// anyway, and a walk (which still defers nothing) keeps the pool.
    public func clear(recycles: Bool = true) {
        if recycles, let stagingPool {
            for buffer in buffers { stagingPool.give(buffer) }
        }
        buffers.removeAll(keepingCapacity: true)
    }
}

/// The weight-derived staging buffers one executor binds, one per role and
/// layer.
///
/// The contract is the defect's opposite: `make` runs exactly once per
/// (role, layer) however many visits ask, and a THROW is not cached, so a load
/// that could not stage a layer retries rather than binding a buffer that was
/// never built. Nothing invalidates the entries: only the checkpoint's weights
/// decide them, and an executor is built per checkpoint.
nonisolated final class Inkling2StagedConstantStore {
    struct Key: Hashable {
        let role: Inkling2TensorRole
        let layer: Int
    }

    private var buffers: [Key: MTLBuffer] = [:]
    /// Buffers built. Instrumentation, and the number a test asserts does not
    /// move on a repeated ask.
    private(set) var makes = 0

    func buffer(
        _ role: Inkling2TensorRole, layer: Int, make: () throws -> MTLBuffer
    ) rethrows -> MTLBuffer {
        let key = Key(role: role, layer: layer)
        if let cached = buffers[key] { return cached }
        let made = try make()
        buffers[key] = made
        makes += 1
        return made
    }

    func reset() {
        buffers.removeAll()
        makes = 0
    }
}

/// The staging buffers a position's encode has finished with, by length.
///
/// `Inkling2ScalarArena.make(staging:)` allocated a fresh `MTLBuffer` for every
/// host array a dispatch reads, and the shipped schedule stages 336 of them a
/// position (slice 59's census): 2.17 ms of a 4.20 ms encode, and most of that
/// is the ALLOCATION rather than the copy. A buffer comes back here only from
/// `Inkling2ScalarArena.clear()`, which every production path calls after the
/// segment's `waitUntilCompleted`, so a handed-out buffer is one the GPU has
/// finished with. An arena without a pool -- every test that builds its own,
/// and the A/B arm -- allocates exactly as before.
nonisolated final class Inkling2StagingPool {
    private var free: [Int: [MTLBuffer]] = [:]

    /// Buffers handed out again instead of allocated, and buffers allocated
    /// because the pool had none of that length. Instrumentation only.
    var reuses = 0
    var allocations = 0

    func take(length: Int) -> MTLBuffer? {
        guard var available = free[length], let buffer = available.popLast() else { return nil }
        free[length] = available
        reuses += 1
        return buffer
    }

    func give(_ buffer: MTLBuffer) {
        free[buffer.length, default: []].append(buffer)
    }

    func reset() {
        free.removeAll()
        reuses = 0
        allocations = 0
    }
}

/// The Metal buffers one visit's FP32 KV ring lives in.
///
/// An `Inkling2FP32Ring` keeps this alive for the ring's life and the attention
/// binds these two buffers instead of a chronological copy of them: the host
/// append writes a row at its ring slot and the kernel maps the row it wants to
/// that slot. `.storageModeShared` is what makes the append a plain `memcpy`,
/// exactly as the host ring's own write is -- and, since slice 45, what lets a
/// blit fill a row inside the command buffer that attends over it.
nonisolated final class Inkling2DeviceRingOwner: Inkling2DeviceWritableRing {
    let keys: MTLBuffer
    let values: MTLBuffer

    init(keys: MTLBuffer, values: MTLBuffer) {
        self.keys = keys
        self.values = values
    }
}

/// The Metal buffers one visit's INT8 KV ring lives in: the byte rows and the
/// two per-slot FP16 scale regions.
///
/// The FP32 owner's twin, and it carries FOUR buffers where that one carries
/// two because a quantized row's scale is stored beside the row rather than
/// folded into it. Every one is `.storageModeShared`: the host append writes a
/// row in place, and a device position fills the slot with a quantize dispatch
/// encoded into the command buffer that then attends over it (slice 79).
nonisolated final class Inkling2DeviceINT8RingOwner: Inkling2DeviceWritableRing {
    let keys: MTLBuffer
    let values: MTLBuffer
    let keyScales: MTLBuffer
    let valueScales: MTLBuffer

    init(keys: MTLBuffer, values: MTLBuffer, keyScales: MTLBuffer, valueScales: MTLBuffer) {
        self.keys = keys
        self.values = values
        self.keyScales = keyScales
        self.valueScales = valueScales
    }
}

// MARK: - The device forward

/// One visit's device path. It owns the pipelines and the workspace; the turn
/// engine owns the sequence state and the weights.
nonisolated public final class Inkling2MetalForward {
    public let config: Inkling2Config
    public let weights: Inkling2DeviceWeights
    public let device: MTLDevice
    public let queue: MTLCommandQueue
    /// The host graph, used ONLY for the pieces this stage deliberately leaves
    /// on the host (two small vectors' worth of arithmetic) and as the oracle a
    /// parity test compares against. It reads the same weights.
    public let host: Inkling2CPUForward

    /// The five dense projections in weight-only FP8 (slice 57), or nil when
    /// the store is off: the `dynamoe_inkling2_projection_fp8_off` seam, a
    /// machine whose plan cannot afford the bytes, or a build that never ran.
    ///
    /// It is set by the turn engine after construction (the load decides, and
    /// logs why), and a test sets it directly to run both arms of an A/B.
    public var quantizedProjections: Inkling2QuantizedProjections?

    /// Touches every byte of a weight range on the HOST before a dispatch reads
    /// it, so the GPU meets resident pages instead of faulting them in.
    ///
    /// Off by default and a measurement seam only: this family has no expert
    /// arena, its banks are the shard `mmap`, and `Benchmarks/PERF_FINDINGS.md`
    /// "DSV4.1 #19" measured a fault path at 0.065-0.2 GB/s once it interleaves
    /// with GPU work. Whether that is what the mixture's in-situ rate is missing
    /// is a question this switch answers, not an assumption.
    public var prefaultsExpertBanks = false
    /// The bytes `prefaultsExpertBanks` read, accumulated so the loads cannot
    /// be eliminated as dead. Zero in every production path.
    public private(set) var touchedChecksum: UInt8 = 0

    /// Whether `runVisit` bills its stages into `visitProfile`.
    ///
    /// Off by default and off in every production path: the seam that turns it
    /// on is `dynamoe_inkling2_profile`, read once per turn. A nil profile at
    /// every call site is what keeps the cost of the instrument out of the
    /// shipping graph rather than a promise that it is cheap.
    public var recordsVisitTiming = false

    /// The per-stage table `runVisit` fills while `recordsVisitTiming` is on.
    /// Its owner calls `reset()` at the start of a turn and `describe()` at the
    /// end; a turn that is cancelled still leaves what it measured.
    public let visitProfile = Inkling2VisitProfile()

    /// Forces one BF16 GEMV form instead of asking `gemvForm`.
    ///
    /// Nil in every production path, so the rule decides. An INSTANCE property
    /// rather than a global because this type is `nonisolated`: an A/B that
    /// arms one arm and then the other in the same process (which is how the
    /// measurement avoids the clock-ramp artefact the head's A/B recorded)
    /// must not reach a second executor.
    public var gemvFormOverride: Inkling2MetalForward.GemvForm?

    /// Carries every dispatch's scalars in a `MTLBuffer` each, the way they were
    /// all bound before slice 43.
    ///
    /// Off in every production path. It exists so the A/B is one process and one
    /// build: the same walk, the same `bind` call sites, the same dispatches,
    /// differing only in whether four bytes travel inside the command buffer or
    /// in a buffer of their own. See `Inkling2ScalarArena.bind`.
    public var bindsScalarsThroughBuffers = false

    /// The arena a stage's dispatches bind through. One place to apply the
    /// measurement seam above, rather than six.
    func scalarArena() -> Inkling2ScalarArena {
        let arena = Inkling2ScalarArena(device: device)
        arena.allocatesForScalars = bindsScalarsThroughBuffers
        arena.stagingPool = reusesStagingBuffers ? stagingPool : nil
        return arena
    }

    /// The staging buffers this executor's arenas hand back and forth instead
    /// of allocating (slice 59). A position stages 336 arrays a token, so the
    /// pool is the difference between 336 allocations and the number of
    /// distinct lengths one segment holds.
    let stagingPool = Inkling2StagingPool()

    /// Whether the executor's arenas recycle staging buffers (the shipped form)
    /// or allocate one per call (the pre-slice-59 form, and the other arm of
    /// the same paired probe). It is the factory that decides, so no arena a
    /// caller builds itself ever changes behavior.
    public var reusesStagingBuffers = true

    /// Copies each visit's FP32 KV ring into the workspace's staging buffers
    /// before the attention reads it, the way every visit did before slice 44.
    ///
    /// Off in every production path. The ring a device walk writes its rows
    /// into is already memory Metal binds, so the attention reads it where the
    /// append put it; this seam restores the copy so the two paths can be
    /// measured in one process over the same bytes.
    public var copiesRingsToTheWorkspace = false

    /// Computes the relative states and the sink logits on the DEVICE, in the
    /// front's own encoder, instead of on the host between the halves.
    ///
    /// Both are projections of `queryInput` -- an array the front stages
    /// before it encodes anything -- so the GPU can produce them while the
    /// tail's own buffer is still being built, and the host stops holding a
    /// value the tail needs (slice 45). Off restores the host path so the two
    /// can be measured in one build.
    public var computesAttentionStateOnDevice = true

    /// Encodes the attention front and the tail into ONE command buffer when
    /// the compute seam above leaves nothing for the host to carry between
    /// them: the row's slot is reserved before the tail is encoded and a blit
    /// fills it in that same buffer.
    ///
    /// Off restores the two commits, which is what the walk paid before slice
    /// 45; the seam exists because the saving IS the second commit's pickup and
    /// a reader has to be able to price it against the same bytes.
    public var foldsAttentionCommits = true

    /// Encodes the MLP half's front -- the residual add, the block-attention
    /// read, the controller gate, the norm and the router -- into the attention
    /// half's last command buffer, so the visit waits once for the routing
    /// instead of twice: the front's only input from the buffer before it is
    /// the post-attention vector, and its outputs are two routing buffers the
    /// host reads at one point either way (slice 46).
    ///
    /// Off restores the pre-slice path exactly -- the host's read and gate, a
    /// command buffer of its own, its own wait, and the host's residual add --
    /// which is the arm the fold is measured against.
    public var foldsMLPFront = true

    /// Runs the attention half's input rule -- the three controller message
    /// gates and the three input norms -- in the attention half's own front
    /// buffer (slice 47).
    ///
    /// A gate is host arithmetic the GPU cannot overlap: it is 35.04 us at the
    /// published widths and runs three times on every message-carrying visit, so
    /// it is the largest host stage left in a position. Its inputs are the block
    /// read's output (a host array the visit already holds) and the three
    /// cross-pass messages, and its output is the three buffers the projections
    /// bind, so nothing crosses back.
    ///
    /// Off restores the pre-slice path exactly -- three `host.messageGate`
    /// calls and three host norms, staged by the attention half -- which is the
    /// arm the fold is measured against. A visit that builds no messages keeps
    /// the host path regardless: there is no gate to move.
    public var foldsMessageGates = true

    /// Runs the expert mixture in the attention half's own buffer (slice 48), so
    /// a visit commits once instead of twice.
    ///
    /// The second commit existed for one reason: the eight slots a mixture reads
    /// are the router's top-k, a DEVICE value, so the host had to stop the queue
    /// and read it back before it could bind them. With a fixed pair-to-slot map
    /// (a complete canonical arena) the slot is a function of an expert index the
    /// kernel can read for itself, and the host no longer needs the selection at
    /// all. Slice 45 priced the boundary this removes at 0.136-0.212 ms a visit.
    ///
    /// It requires a canonical arena that is COMPLETE. A device-addressed read of
    /// a pair that was never filled would serve another expert's bytes as a
    /// plausible number, so the fold refuses to engage rather than risk it, and
    /// `runVisit` falls back to the two-commit path.
    public var foldsMixtureIntoAttentionHalf = true

    /// Skips ONE piece of the attention tail, so that piece's cost inside the
    /// tail's single command buffer can be read as a difference (slice 53).
    ///
    /// The profile bills `attentionTail` one way only: a buffer's device
    /// window. That window covers the attention kernel and its combine, the
    /// output gate, the gate multiply, the grouped output projection, the
    /// post-attention convolution and -- when they fold -- the MLP front and
    /// the mixture, and this GPU offers no per-dispatch device timestamp
    /// (`Benchmarks/PERF_FINDINGS.md`: compute-encoder counter sampling aborts
    /// here even where it reports support). So the only honest way to split the
    /// stage is to leave one dispatch group out at a time and time the same
    /// buffer.
    ///
    /// Every arm keeps the same commits, the same binds and the same following
    /// stages, so the difference between two arms is one piece's device time.
    /// The arithmetic is deliberately WRONG in an armed run: this is a
    /// measurement seam, nil in every production path, and the unarmed arm is
    /// what the probe checks the walk's own answer against.
    public var ablatesAttentionTailPiece: Inkling2AttentionTailPiece?

    /// Scores a KV head's three query heads from ONE pass over its rows
    /// (slice 53), instead of one pass per query head.
    ///
    /// The per-head kernel gives every (query head, split) its own threadgroup,
    /// so the three heads of a group each read the same 8.4 MB of window: 25.2
    /// MB a visit at the published window. Slice 52 built the grouped twin and
    /// pinned it BIT-IDENTICAL, then priced it at 0.97x in an isolated probe
    /// whose 8.4 MB was resident, and left it unwired. In place, at a real
    /// position, the per-head kernel reads those rows at 168 GB/s -- so the
    /// question the isolated probe could not ask is whether a third of that
    /// traffic is worth more than the threadgroups it costs.
    ///
    /// Off in every production path until an in-place A/B says otherwise, and
    /// only reachable where the grouping is three (the published 24 heads over
    /// 8 KV heads); any other ratio keeps the per-head kernel because a group it
    /// did not score would leave a stale partial behind.
    public var groupsAttentionHeads = false

    /// Runs a split's row loop four rows at a time (slice 54), instead of one
    /// row per pass around a dependency the arithmetic does not have.
    ///
    /// At the published window a visit is 24 heads x 32 splits = 768
    /// threadgroups of ONE warp, 32 rows each. Slice 54 priced that shape on
    /// identical work: widening the threadgroup to 64/128/256 lanes costs 0.86x
    /// / 0.61x / 0.38x (fewer independent chains for a core to switch to),
    /// pointing every query head at one KV head moves it 2%, and removing the
    /// per-row barriers and the four-times-redundant exponential is worth 1.05x.
    /// What was left was the row loop itself, serial for no reason: the ring
    /// slot is an index, the max is a max, and each row's score goes to its own
    /// slot, so four rows can be in flight and their dots, biases and value
    /// reads interleave. That is 1.19-1.23x on the kernel, bit-identical.
    ///
    /// On in production. The seam exists so an in-place A/B can ask the same
    /// question again on a different machine, and so the per-head kernel the
    /// four-row form was measured against stays reachable from the graph rather
    /// than only from a test fixture.
    public var fourRowAttentionPasses = true

    /// Re-associates the relative bias's `dRel`-term dot across the warp
    /// (slice 60), instead of every lane computing the same sequential chain.
    ///
    /// Slice 54 left this as a row's longest serial piece: the quad pass
    /// interleaves four 16-term chains, so a lane issues 64 dependent FMAs and
    /// 64 bank loads for four values a warp only needs once. The lane form gives
    /// lane `l` term `l`, multiplies one term a lane, and folds the warp with a
    /// single `simd_sum` per row -- the same dot product in a tree order, so the
    /// answer is a rounding-class apart from the sequential form rather than its
    /// bits, and the visit parity bar is what holds it (slice 54's own note: a
    /// re-association needs its own arm, not a bit-equality assertion).
    ///
    /// On in production, and only on the quad kernel: the single-row split is
    /// the arm the four-row pass is measured against, and a one-row kernel's
    /// chain is not this slice's subject.
    public var lanesAttentionBias = true

    /// Counts the compute dispatches this graph issues, and a seam that repeats
    /// one trivial dispatch inside a visit's own buffer (slice 55).
    ///
    /// A per-visit cut bills one `stage` as ONE buffer window, and this port
    /// measures a SMALL dispatch at 7-9 us of that window (slice 47). Two
    /// different readings fit that number and they differ by 7x: if a fed queue
    /// charges 7-9 us a launch, a visit issuing 50-90 dispatches pays most of its
    /// device leg to launches and a fusion that removes dispatches beats every
    /// kernel left in the graph; if a follower in a fed queue costs about a
    /// microsecond (the DeepSeek port's answer, `Benchmarks/PERF_FINDINGS.md`
    /// "DSV4.1 #66"), then the 7-9 us is a dispatch waiting behind the one
    /// before it and fusion is closed. Measured, never assumed.
    ///
    /// Measured (slice 55): a launch inside a visit is **1.0-1.4 us** of device
    /// plus 0.09-0.19 us of encode, against 3.7 us in a fed queue of dependent
    /// trivial dispatches and 14.5 us starved. So removing EVERY dispatch is
    /// 8.8-12.4% of a position, and slice 53's 7-9 us per small dispatch was
    /// each kernel's own WORK rather than a launch.
    ///
    /// **Slice 56 corrected the COUNT, not the cost.** The two
    /// `Inkling2SlotProjection` binders were the only dispatch sites this
    /// counter could not reach, and they are where every per-route expert row
    /// is dispatched -- so a visit's real count is **65.7**, not 49.7, and the
    /// mixture is **33 of them, half** rather than 74%. The cost figure stands,
    /// and a dependent mixture dispatch costs the fed queue's ~3.7 us: fusing
    /// the mixture's route axis measured 43.35 -> 39.49 ms a position (9.0%).
    ///
    /// The counter is STATIC because the projection binder is static: a site
    /// that dispatches through `encodeProjection` has no instance to count on,
    /// and a census that skipped it would undercount exactly the six projections
    /// a visit is mostly made of. One graph runs at a time in this port (the
    /// engine is single-flight), so the instance accessors below are the seam's
    /// readable face and there is no second counter to drift from.
    nonisolated(unsafe) public static var countsDispatches = false
    nonisolated(unsafe) public private(set) static var dispatchCensus = 0
    public nonisolated static func resetDispatchCensus() { dispatchCensus = 0 }
    /// Nonisolated on purpose: the two slot projections are dispatched by
    /// `Inkling2SlotProjection`, a `nonisolated` enum, and a site the census
    /// cannot reach is a launch it does not count -- exactly the defect slice
    /// 56 found in slice 55's number.
    nonisolated static func bumpDispatch() { if countsDispatches { dispatchCensus += 1 } }

    public var countsDispatches: Bool {
        get { Self.countsDispatches }
        set { Self.countsDispatches = newValue }
    }
    public var dispatchCensus: Int { Self.dispatchCensus }
    public func resetDispatchCensus() { Self.resetDispatchCensus() }

    /// Repeats a trivial dispatch (a four-value vector add: three buffer binds
    /// and one scalar, the smallest shape this graph issues) inside the
    /// attention tail's own buffer, after the visit's last real dispatch and
    /// before its `endEncoding`. Its slope over K is what ONE INDEPENDENT
    /// dispatch costs inside a visit -- device AND encode. A mixture dispatch is
    /// DEPENDENT on the one before it and costs the fed queue's ~3.7 us instead
    /// (slice 56 fused 28 of them for 3.9 ms a position).
    /// Off in every production path; the arm it writes is scratch.
    public var injectedDispatchRepeats = 0

    /// Runs the expert mixture's ROUTE axis on the grid instead of in a host
    /// loop (slice 56).
    ///
    /// A visit's mixture was the census's concentration: the eight routes each
    /// dispatched gate/up, the softcapped SwiGLU, down and the weighted fold,
    /// which is 32 of a visit's 65.7 launches. With this on, those become FOUR
    /// dispatches over the whole mixture -- the route is the grid's y
    /// coordinate, the plan is read per threadgroup, and the fold keeps the
    /// routes' order -- so the visit issues 28 fewer launches. No thread's
    /// arithmetic moves: the fused expert body is the same
    /// `inkling_expert_row_group_body`, the fused SwiGLU is the per-route
    /// kernel's expressions in the same order, and the fused fold adds route r
    /// to the sum routes 0..r-1 built, in that order.
    /// `testTheFusedMixtureRoutesComputeThePerRouteBits` pins all three against
    /// the per-route form to the bit.
    ///
    /// Measured on the published checkpoint at one position, seven rotated
    /// pairs: **43.962 -> 39.931 ms, a 3.64 ms saving (8.3%)** -- larger than the
    /// launch count alone predicts, because a per-route mixture dispatch is
    /// DEPENDENT on the one before it, so it costs the fed queue's ~3.7 us
    /// rather than slice 55's injected ~1 us. The same run corrected slice 55's
    /// census: the two `Inkling2SlotProjection` binders were the only dispatch
    /// sites the counter could not reach, so the true count is 65.7 dispatches a
    /// visit (49.7 + 16 expert rows) and the mixture is 33 of them -- half, not
    /// 74%. The fused form removes all 28.
    public var fusesMixtureRoutes = true

    /// Which kernel a float32 visit's split pass runs. A pure function of the
    /// three seams so that a test can name the shipped choice and check that
    /// every name it can return is a pipeline this graph builds at load.
    nonisolated public static func floatSplitKernelName(
        grouped: Bool, fourRow: Bool, laneBias: Bool
    ) -> String {
        if grouped { return "inkling_attention_split_group_f32" }
        guard fourRow else { return "inkling_attention_split_f32" }
        return laneBias
            ? "inkling_attention_split_quad_lanes_f32"
            : "inkling_attention_split_quad_f32"
    }

    /// Rings a device visit appends its rows into: one pair of `.storageModeShared`
    /// buffers per ring, attached to a state before its first append.
    ///
    /// The attention kernel maps a chronological row to a ring slot instead of
    /// reading a chronological copy, which is what removes the 8.4 MB a visit
    /// the staging form moved (slice 43's walk profile put it at 0.11 ms of a
    /// 1.71 ms visit).
    lazy var fp32RingFactory: Inkling2FP32RingFactory = { [device, ringAllocationStats] capacity, width in
        let began = DispatchTime.now().uptimeNanoseconds
        let bytes = capacity * width * MemoryLayout<Float>.stride
        guard capacity > 0, width > 0, bytes > 0,
            let keys = device.makeBuffer(length: bytes, options: .storageModeShared),
            let values = device.makeBuffer(length: bytes, options: .storageModeShared)
        else { return nil }
        let ring = Inkling2FP32Ring(
            capacity: capacity, width: width,
            keys: keys.contents().bindMemory(to: Float.self, capacity: capacity * width),
            values: values.contents().bindMemory(to: Float.self, capacity: capacity * width),
            owner: Inkling2DeviceRingOwner(keys: keys, values: values)
        )
        ringAllocationStats.count += 1
        ringAllocationStats.bytes += 2 * bytes
        ringAllocationStats.nanoseconds += DispatchTime.now().uptimeNanoseconds - began
        return ring
    }

    /// Ring allocations and the seconds they took. Instrumentation only: two
    /// clock reads per allocation, and nothing in a production path reads it.
    /// A ring grows lazily, so a walk's first 1,024 positions pay every
    /// reallocation -- this is what says whether that churn is worth pricing.
    nonisolated final class Inkling2RingAllocationStats {
        var count = 0
        var bytes = 0
        var nanoseconds: UInt64 = 0
    }
    let ringAllocationStats = Inkling2RingAllocationStats()

    /// The INT8 twin of `fp32RingFactory`: two byte regions and two per-slot
    /// FP16 scale regions, all `.storageModeShared`.
    ///
    /// The scale count is `capacity * heads`, one FP16 a (slot, KV head), which
    /// is the shape `Inkling2KVQuantization` writes and the INT8 kernel reads.
    /// Four buffers a ring instead of two is what a quantized store costs: the
    /// row and the factor it was divided by cannot share a byte.
    lazy var int8RingFactory: Inkling2INT8RingFactory = {
        [device, ringAllocationStats] capacity, width, heads in
        let began = DispatchTime.now().uptimeNanoseconds
        let keyBytes = capacity * width * MemoryLayout<Int8>.stride
        let scaleBytes = capacity * heads * MemoryLayout<UInt16>.stride
        guard capacity > 0, width > 0, heads > 0, keyBytes > 0, scaleBytes > 0,
            let keys = device.makeBuffer(length: keyBytes, options: .storageModeShared),
            let values = device.makeBuffer(length: keyBytes, options: .storageModeShared),
            let keyScales = device.makeBuffer(length: scaleBytes, options: .storageModeShared),
            let valueScales = device.makeBuffer(length: scaleBytes, options: .storageModeShared)
        else { return nil }
        let ring = Inkling2INT8Ring(
            capacity: capacity, width: width, heads: heads,
            keys: keys.contents().bindMemory(to: Int8.self, capacity: capacity * width),
            values: values.contents().bindMemory(to: Int8.self, capacity: capacity * width),
            keyScales: keyScales.contents().bindMemory(
                to: UInt16.self, capacity: capacity * heads
            ),
            valueScales: valueScales.contents().bindMemory(
                to: UInt16.self, capacity: capacity * heads
            ),
            owner: Inkling2DeviceINT8RingOwner(
                keys: keys, values: values, keyScales: keyScales, valueScales: valueScales
            )
        )
        ringAllocationStats.count += 1
        ringAllocationStats.bytes += 2 * keyBytes + 2 * scaleBytes
        ringAllocationStats.nanoseconds += DispatchTime.now().uptimeNanoseconds - began
        return ring
    }

    /// The expert arena the mixture reads from, when one is installed.
    ///
    /// Nil in every production path -- this family's banks are the shard mmap
    /// until a residency policy is measured to pay. When it is set, the mixture
    /// asks it for each routed expert and projects that expert's SLOT; a miss
    /// preads the expert's four ranges into a slot before the dispatch encodes,
    /// so the mmap is never bound while an arena holds the bank's geometry (it
    /// is the binding of two whole segments that reads zeros here). The arena's
    /// own counters then reach the profile through `recordExperts`, so a
    /// cold/warm comparison is read from the same line as the stage table rather
    /// than a second instrument.
    ///
    /// One slot is a byte copy at FIXED strides, so an arena serves one packed
    /// LAYOUT. The published checkpoint mixes two -- NVFP4 for the first twenty
    /// layers and MXFP8 for the last four -- and `installExpertArena` therefore
    /// may be called twice; a bank goes to the arena whose geometry holds it.
    /// A capacity under the visit's own routing width (`numExpertsPerToken`)
    /// would alias two experts onto one slot, which is why
    /// `Inkling2ArenaCapacity` floors it there.
    public private(set) var expertArenas: [Inkling2InstalledExpertArena] = []

    /// The weight-derived staging buffers (slice 59), one per role and layer.
    let stagedConstants = Inkling2StagedConstantStore()

    /// Whether a weight-derived array is staged once and bound from its own
    /// buffer afterwards (slice 59, the shipped form) or re-staged into a fresh
    /// arena buffer on every visit (the pre-slice-59 form, and the arm a paired
    /// probe measures against it in one process).
    public var cachesStagedConstants = true

    /// One weight-derived array as a dispatch reads it.
    ///
    /// The relative bank and the four convolution taps are constants of the
    /// checkpoint. Every visit used to copy them into a fresh `MTLBuffer` --
    /// 240 allocations and 8.06 MB a position, 2.17 ms of the 4.20 ms encode --
    /// because one shared workspace buffer would be overwritten by the next
    /// visit before the GPU read it. The answer is one buffer per LAYER.
    func stagedConstant(
        _ role: Inkling2TensorRole, layer: Int, label: String, arena: Inkling2ScalarArena
    ) throws -> MTLBuffer {
        guard cachesStagedConstants else {
            let values = try hostMatrix(role, layer: layer)
            guard let buffer = arena.make(staging: values) else {
                throw Inkling2ForwardError.unsupported("could not stage \(label)")
            }
            return buffer
        }
        return try stagedConstants.buffer(role, layer: layer) {
            let values = try hostMatrix(role, layer: layer)
            guard !values.isEmpty, let buffer = values.withUnsafeBytes({ raw in
                device.makeBuffer(
                    bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared
                )
            }) else {
                throw Inkling2ForwardError.unsupported("could not stage \(label)")
            }
            return buffer
        }
    }

    /// Per-layer route tables (slice 48), keyed by layer and tagged with the
    /// arena capacity they were built against so a re-install rebuilds them: the
    /// slot map changes with the arena, and a stale table would address another
    /// expert's bytes while every shape still looked right.
    private var mixtureTables: [Int: (buffer: MTLBuffer, arenaIndex: Int)] = [:]

    /// Every arena's counters as they stand now. The profile reads the same
    /// snapshot per visit; this is what a walk takes once, at the end, when it
    /// wants the whole run's figures for a replay to reproduce.
    public var arenaStatistics: [Inkling2ArenaCounters] {
        expertArenas.map { $0.arena.statistics }
    }

    /// The routed experts a walk asked the arenas for, when a caller wants the
    /// routing to price an eviction policy offline (slice 36). Nil -- the
    /// shipping default -- records nothing.
    public var routingTrace: Inkling2RoutingTrace?

    /// The first installed arena. Callers that install one (every test) keep
    /// reading this; the mixture reads `expertArenas`.
    public var expertArena: Inkling2ExpertArena? { expertArenas.first?.arena }

    /// Installs a bounded expert arena and the reader that fills it.
    ///
    /// `capacity` is in experts, and the caller owns the budget decision: one
    /// slot is `geometry.slotBytes`, so `capacity * slotBytes` is the RAM the
    /// arena takes from everything else (the KV cache included). The slot
    /// buffer is allocated here at `capacity * slotBytes`, and a capacity the
    /// device refuses is thrown rather than silently reduced -- an arena that
    /// is smaller than asked for would change the hit rate under measurement.
    ///
    /// Installing the same geometry twice replaces the first arena of that
    /// layout (a re-install is a resize, not a second cache); a different
    /// geometry adds one beside it, because the two cannot share slots.
    ///
    /// `canonicalLayers` asks for a FIXED pair-to-slot map (slice 48), which is
    /// what lets a device resolve an expert's slot from the router's own index
    /// and removes the routing read-back from a visit. It is honoured only when
    /// the arena can hold every pair those layers pack; otherwise the arena
    /// keeps the recency rule and the fold stays off.
    public func installExpertArena(
        capacity: Int,
        geometry: Inkling2ExpertSlotGeometry,
        reader: Inkling2ArenaShardReader,
        admission: Inkling2ArenaAdmission = .byFrequency,
        canonicalLayers: [Int] = []
    ) throws {
        // A bypassed miss is READ and thrown away, so it still needs a slot that
        // outlives the fill -- and one fill carries a whole visit's routing.
        // Those slots sit on top of `capacity`, because the admission rule must
        // not cost the residency slice 26 priced.
        let scratch = admission == .byFrequency ? config.numExpertsPerToken : 0
        let bytes = (capacity + scratch) * geometry.slotBytes
        guard bytes > 0, bytes <= device.maxBufferLength,
              let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw Inkling2ForwardError.shapeMismatch(
                "an expert arena of \(capacity) slot(s) needs \(bytes) bytes, which this device will not allocate"
            )
        }
        let arena = Inkling2ExpertArena(
            capacity: capacity, geometry: geometry,
            scratchSlots: scratch, admission: admission,
            canonical: Inkling2CanonicalSlots.slots(
                for: canonicalLayers, experts: config.numRoutedExperts, capacity: capacity
            )
        )
        arena.attachSlotBuffer(buffer)
        expertArenas.removeAll { $0.geometry == geometry }
        expertArenas.append(Inkling2InstalledExpertArena(
            geometry: geometry, arena: arena, reader: reader
        ))
        // The route tables name a slot per expert, so they belong to the arena
        // that decided those slots: a re-install (the same geometry is replaced
        // above) can keep the capacity and change the map.
        mixtureTables.removeAll()
    }

    /// Fills every slot of every fixed-map arena, so the mixture may address an
    /// expert on the DEVICE.
    ///
    /// The gate the fold needs is "every pair this arena packs is resident", not
    /// "nothing was evicted lately": a device-addressed read of an unfilled pair
    /// serves whoever holds that slot, which is a plausible number rather than a
    /// crash. Filling up front is what makes the gate true, and it is why this
    /// runs at install rather than inside a turn -- the bytes are the ones the
    /// first positions would have read anyway, and reading them here keeps them
    /// off a position's critical path.
    ///
    /// Returns what it read, for the load log.
    @discardableResult
    public func preloadExpertArenas() throws -> (pairs: Int, bytes: UInt64, nanoseconds: UInt64) {
        var pairs = 0
        var bytes: UInt64 = 0
        let started = DispatchTime.now().uptimeNanoseconds
        for installed in expertArenas {
            guard let canonical = installed.arena.canonical else { continue }
            if installed.arena.isComplete { continue }
            var requests: [Inkling2ExpertArena.FillRequest] = []
            requests.reserveCapacity(canonical.pairCount)
            for layer in canonical.layers {
                for expert in 0..<canonical.experts where
                    installed.arena.canonicalSlot(layer: layer, expert: expert) != nil {
                    let gateUp = try weights.expertBank(.expertW13, layer: layer, expert: expert)
                    let down = try weights.expertBank(.expertW2, layer: layer, expert: expert)
                    // Same rule as the residency path: a range whose shard had
                    // no known origin is not a file range, and the arena reads
                    // ONE file. Refused rather than filled from offset 0.
                    guard gateUp.fileOffsetsAreValid, down.fileOffsetsAreValid
                    else { continue }
                    requests.append(Inkling2ExpertArena.FillRequest(
                        layer: layer, expert: expert,
                        gateUpSourceOffset: gateUp.fileWeightOffset,
                        gateUpScaleSourceOffset: gateUp.fileScaleOffset,
                        downSourceOffset: down.fileWeightOffset,
                        downScaleSourceOffset: down.fileScaleOffset
                    ))
                }
            }
            pairs += requests.count
            bytes &+= UInt64(try installed.arena.fill(requests, reader: installed.reader).count)
                &* UInt64(installed.geometry.slotBytes)
        }
        let elapsed = DispatchTime.now().uptimeNanoseconds - started
        return (pairs, bytes, elapsed)
    }

    /// True when the layer's mixture can be encoded with a device-resolved route:
    /// an arena holds every expert of this layer at a fixed slot, and the arena
    /// is complete.
    public func canonicalArena(forLayer layer: Int) -> Inkling2InstalledExpertArena? {
        for installed in expertArenas {
            guard installed.arena.isComplete,
                  installed.arena.canonicalSlot(layer: layer, expert: 0) != nil else { continue }
            return installed
        }
        return nil
    }

    /// Removes every arena, so the mixture goes back to the shard mmap.
    public func removeExpertArena() {
        for installed in expertArenas { installed.arena.evictAll() }
        expertArenas.removeAll()
        // Its route tables address slots that no longer exist.
        mixtureTables.removeAll()
    }

    private let pipelines: [String: MTLComputePipelineState]

    /// Every pipeline this graph dispatches, by kernel name. A missing one is
    /// a load-time failure that names it, not a crash at the first dispatch.
    public static let kernelNames: [String] = [
        "inkling_rmsnorm_f32",
        "inkling_rmsnorm_no_gain_f32",
        "inkling_softcapped_swiglu_f32",
        "inkling_softcapped_swiglu_interleaved_f32",
        "inkling_softcapped_swiglu_interleaved_routes_f32",
        "inkling_sigmoid_inplace_f32",
        "inkling_weighted_accumulate_f32",
        "inkling_short_conv_f32",
        "inkling_dynamic_conv_f32",
        "inkling_message_gate_f32",
        "inkling_gate_vector_f32",
        "inkling_gate_apply_f32",
        "inkling_l2_clip_scale_f32",
        "inkling_l2_clip_f32",
        "inkling_gate_multiply_f32",
        "inkling_copy_row_f32",
        "inkling_block_read_f32",
        "inkling_attention_f32",
        "inkling_attention_int8_f32",
        "inkling_attention_split_f32",
        "inkling_attention_split_quad_f32",
        "inkling_attention_split_quad_lanes_f32",
        "inkling_attention_split_group_f32",
        "inkling_attention_split_int8_f32",
        "inkling_attention_split_quad_lanes_int8_f32",
        "inkling_kv_store_int8_f32",
        "inkling_attention_split_combine_f32",
        "inkling_expert_row_f32",
        // Both arithmetic families are BUILT: the graph dispatches the round-free
        // three, and the rounded three are the control the slice-66 answer gate
        // walks. Building a pipeline is a load-time cost of milliseconds, and a
        // control that had to be compiled in a test would not be the production
        // pipeline.
        Inkling2ExpertRowDispatch.kernelName,
        Inkling2ExpertRowDispatch.planKernelName,
        Inkling2ExpertRowDispatch.plannedRoutesKernelName,
        Inkling2ExpertRowDispatch.arithmeticPlannedRoutesKernelName,
        Inkling2ExpertRowDispatch.roundedKernelName,
        Inkling2ExpertRowDispatch.roundedPlanKernelName,
        Inkling2ExpertRowDispatch.roundedPlannedRoutesKernelName,
        // Slice 70's decode ablations, for the mixture-union price probe only.
        Inkling2ExpertRowDispatch.noDecodePlannedRoutesKernelName,
        Inkling2ExpertRowDispatch.noLoadPlannedRoutesKernelName,
        // Slice 71's two FP4 decode lookups.
        Inkling2ExpertRowDispatch.pairTablePlannedRoutesKernelName,
        Inkling2ExpertRowDispatch.singleTablePlannedRoutesKernelName,
        // Slice 72's decode candidates: the branch-free arithmetic and the
        // threadgroup-resident table.
        Inkling2ExpertRowDispatch.foldedPlannedRoutesKernelName,
        Inkling2ExpertRowDispatch.laneTablePlannedRoutesKernelName,
        // Slice 73's: the same table in a REGISTER, read back with a shuffle.
        Inkling2ExpertRowDispatch.regTablePlannedRoutesKernelName,
        "inkling_route_plan_f32",
        "inkling_weighted_accumulate_plan_f32",
        "inkling_weighted_accumulate_plan_routes_f32",
        "inkling_router_topk_f32",
        "bf16_gemv_rows8",
        "bf16_gemv_rows",
        "bf16_gemv",
        Inkling2MetalForward.fp8ProjectionKernelName,
        Inkling2MetalForward.fp8ProjectionSlotKernelName,
        "vector_add_f32"
    ]

    /// The FP8 projections' kernel, and the width they dispatch.
    ///
    /// The decode is a table lookup per value (see the kernel), which is what
    /// turns weight-only FP8 from a loss into 1.44-1.76x on the five published
    /// shapes: the borrowed MXFP8 decode that calls `pow` per value measured
    /// 0.83-1.10x. Sixty-four lanes, matching the MXFP8 sibling's shipped
    /// width, was within 1% of 32 across the shapes and ahead in the sum.
    public static let fp8ProjectionKernelName = "inkling_fp8_block32_gemv_rows"
    public static let fp8ProjectionLanes = 64

    /// The slot form: one threadgroup per output row, eight positions inside.
    ///
    /// The per-position kernel derives the token from the group index, so a
    /// block of eight positions is `rows * 8` threadgroups that each re-read
    /// (and re-decode) the same weight row: measured at 0.68-1.61x the walk on
    /// the three published shapes the store carries, i.e. a wash. The slot form
    /// decodes the row once for all eight, which is `bf16_gemv_rows8`'s trade
    /// and measured 3.8-5.4x on the same shapes. Nothing dispatches it in a
    /// WALK -- a position is one position -- so it is the form a batched
    /// prefill's block driver would call.
    public static let fp8ProjectionSlotKernelName = "inkling_fp8_block32_gemv_rows8"

    /// The kernel a call of `positions` takes.
    ///
    /// Eight or more positions take the slot form, which reads and writes
    /// exactly eight rows; a shorter block keeps the per-position kernel,
    /// because the slot kernel has no token axis to shorten. `gemvForm` is the
    /// BF16 family's answer to the same question and its `blockEight` arm is
    /// the same eight-position ceiling.
    public static func fp8ProjectionKernelName(positions: Int) -> String {
        positions >= 8 ? fp8ProjectionSlotKernelName : fp8ProjectionKernelName
    }

    /// How many positions one threadgroup carries in the kernel above.
    public static func fp8ProjectionSlotPositions(positions: Int) -> Int {
        positions >= 8 ? 8 : 1
    }

    /// Whether the unembedding reads the FP8 store instead of the shard's BF16
    /// bytes (slice 62).
    ///
    /// The head is 921.9 MB of BF16 read in full once per decoded position, at
    /// the machine's own streaming rate -- 511-518 GB/s at every lane count from
    /// 32 to 256, which closes the form lever. The store's format halves those
    /// bytes and reads them at 451-464 GB/s, so the dispatch goes **1.77 ->
    /// 1.03 ms in place** (0.75 of the head, 0.42-0.82 of a position, 1.5-2.4%).
    ///
    /// **It is OFF, and the reason is the answer gate, not the arithmetic.** On
    /// the journal's 1,032-position walk the FP8 head moves 1 greedy token
    /// (position 14: 220 -> 149884) at a position whose BF16 top-1 leads its
    /// runner-up by **0.004**, against a worst top-1 drift of **0.466**. E4M3's
    /// three mantissa bits cannot be made to fit a 9e-4 relative tie, so no
    /// half-byte form of this tensor is shippable; the store therefore does not
    /// hold the head unless this seam says so, and a caller that turns it on is
    /// asking for a different answer.
    nonisolated(unsafe) public static var quantizesHead = false

    /// The lanes the quantized head dispatches.
    ///
    /// The head's row is 72 blocks of 32, so 32 lanes (2.25 blocks a lane, one
    /// SIMD group, no barrier between the two reductions) is the shape the
    /// sweep priced best: 1.0 ms against 1.1 at 128 lanes and 0.001 ms ahead of
    /// 64. It is NOT `fp8ProjectionLanes`: that width was chosen for a
    /// 3,072-row projection's input traffic, which this dispatch does not have.
    public static let headFP8Lanes = 32

    public init(
        device: MTLDevice,
        library: MTLLibrary,
        queue: MTLCommandQueue,
        weights: Inkling2DeviceWeights,
        host: Inkling2CPUForward
    ) throws {
        self.config = weights.config
        self.weights = weights
        self.device = device
        self.queue = queue
        self.host = host
        var built: [String: MTLComputePipelineState] = [:]
        for name in Self.kernelNames {
            guard let function = library.makeFunction(name: name) else {
                throw Inkling2ForwardError.unsupported("the shader library has no kernel '\(name)'")
            }
            built[name] = try device.makeComputePipelineState(function: function)
        }
        self.pipelines = built
    }

    func pipeline(_ name: String) throws -> MTLComputePipelineState {
        guard let pipeline = pipelines[name] else {
            throw Inkling2ForwardError.unsupported("no pipeline for '\(name)'")
        }
        return pipeline
    }

    /// The block's Q/K/V projections in ONE submission: position `p`'s row is
    /// slot `p` of `input`, and each projection streams its weight once for the
    /// whole block.
    ///
    /// This is the first stage that actually batches, and it is deliberately
    /// only the projections: everything after them reads the visit state's
    /// history per position, so the block driver still runs those one position
    /// at a time. It takes EIGHT slots (the kernel reads eight rows
    /// unconditionally), and a longer input is the caller's to split.
    ///
    /// `q`, `k` and `v` are one block-sized buffer each, `slots` rows wide; a
    /// caller that wants a short block pads its input and reads back only what
    /// it wrote.
    public func encodeBlockQKV(
        layer: Int,
        queryInput: MTLBuffer,
        keyInput: MTLBuffer,
        valueInput: MTLBuffer,
        query: MTLBuffer,
        key: MTLBuffer,
        value: MTLBuffer,
        slots: Int
    ) throws {
        let isFull = !config.isLocalLayer(layer)
        let heads = isFull ? config.numAttentionHeads : config.swaNumAttentionHeads
        let kvHeads = isFull ? config.numKeyValueHeads : config.swaNumKeyValueHeads
        let headDim = isFull ? config.headDim : config.swaHeadDim
        let hidden = config.hiddenSize
        guard slots == 8 else {
            throw Inkling2ForwardError.unsupported(
                "the batched projection runs exactly eight slots, got \(slots)"
            )
        }
        // The same three segments the single-position front binds, in one
        // command buffer: priced before the encoder exists, so a refusal cannot
        // leave one unclosed (Metal asserts on release, which is a process
        // abort rather than an error a caller can read).
        try guardDenseBinding(
            "batched attention front", roles: [.attnWqDu, .attnWkDv, .attnWvDv], layer: layer
        )
        guard let commandBuffer = queue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw Inkling2ForwardError.unsupported("could not make a command buffer")
        }
        let arena = scalarArena()
        defer { arena.clear() }
        var encoded = false
        defer { if !encoded { encoder.endEncoding() } }
        try gemm(
            encoder: encoder, role: .attnWqDu, layer: layer,
            input: queryInput, inputOffset: 0, output: query, outputOffset: 0,
            rows: heads * headDim, columns: hidden, positions: slots, arena: arena
        )
        try gemm(
            encoder: encoder, role: .attnWkDv, layer: layer,
            input: keyInput, inputOffset: 0, output: key, outputOffset: 0,
            rows: kvHeads * headDim, columns: hidden, positions: slots, arena: arena
        )
        try gemm(
            encoder: encoder, role: .attnWvDv, layer: layer,
            input: valueInput, inputOffset: 0, output: value, outputOffset: 0,
            rows: kvHeads * headDim, columns: hidden, positions: slots, arena: arena
        )
        encoder.endEncoding()
        encoded = true
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if let error = commandBuffer.error { throw error }
    }

    /// `y = W x` for a BF16 weight, dispatched through the wide-grid block form.
    ///
    /// The host's `linear` is FP32 over a dequantized matrix; the device reads
    /// the checkpoint's BF16 bytes, which is the same number widened, so the
    /// only difference is the accumulation order.
    func gemm(
        encoder: MTLComputeCommandEncoder,
        role: Inkling2TensorRole,
        layer: Int?,
        input: MTLBuffer,
        inputOffset: Int,
        output: MTLBuffer,
        outputOffset: Int,
        rows: Int,
        columns: Int,
        positions: Int = 1,
        arena: Inkling2ScalarArena
    ) throws {
        // A quantized projection reads the FP8 store instead of the shard's
        // BF16 bytes. The two forms compute the same dot product over different
        // values -- the store's are the checkpoint's own, rounded to E4M3 with a
        // 32x32 block scale -- so the seam is a numeric choice, which is why it
        // is measured and gated rather than assumed.
        if let store = quantizedProjections, let layer,
           let entry = store.entry(role, layer: layer) {
            guard entry.rows == rows, entry.columns == columns else {
                throw Inkling2ForwardError.shapeMismatch(
                    "\(role.rawValue) layer \(layer): the FP8 store is "
                        + "\(entry.rows)x\(entry.columns), the caller asked for \(rows)x\(columns)"
                )
            }
            // The kernels are 32-value blocks and RETURN EARLY on a width that is
            // not a multiple of 32 (`inDim % 32u != 0u`), which an MSL kernel
            // cannot refuse: the projection would answer ZEROS. The store refuses
            // such a shape when it is built, so this is the same invariant stated
            // where the dispatch is decided -- a silent zero is the one outcome a
            // shape check has to catch.
            guard rows % 32 == 0, columns % 32 == 0 else {
                throw Inkling2ForwardError.shapeMismatch(
                    "\(role.rawValue) layer \(layer): the FP8 projection is 32-value block "
                        + "scaled, so both sides must be a multiple of 32; got \(rows)x\(columns)"
                )
            }
            if positions > 8 {
                throw Inkling2ForwardError.unsupported(
                    "a batched projection is one to eight positions, got \(positions)"
                )
            }
            // The kernel reads the activation in `float4` chunks, and a vector
            // load on this hardware must be naturally aligned -- a misaligned
            // one returns garbage rather than failing. Its WEIGHT row is read
            // through unaligned helpers for exactly that reason (a tensor's
            // offset inside a shard is not buffer-aligned); the activation has
            // no such path, so a misaligned offset is refused by name instead of
            // answered with a wrong number.
            guard inputOffset % 16 == 0 else {
                throw Inkling2ForwardError.shapeMismatch(
                    "\(role.rawValue) layer \(layer): the FP8 projection reads its activation as "
                        + "float4, so the binding must be 16-byte aligned; got offset \(inputOffset)"
                )
            }
            Inkling2MetalForward.encodeFP8Projection(
                encoder,
                pipeline: try pipeline(Inkling2MetalForward.fp8ProjectionKernelName(positions: positions)),
                store: store, weightOffset: entry.weightOffset,
                scaleOffset: entry.scaleOffset,
                input: input, inputOffset: inputOffset,
                output: output, outputOffset: outputOffset,
                rows: rows, columns: columns, positions: positions,
                slotPositions: Inkling2MetalForward.fp8ProjectionSlotPositions(positions: positions),
                lanes: Inkling2MetalForward.fp8ProjectionLanes, arena: arena
            )
            return
        }
        // The BF16 GEMV family reads the shard's raw bytes as BF16, so a
        // checkpoint that stores this projection another way must not reach it:
        // an F16 or F32 tensor would be interpreted as BF16 bit patterns -- a
        // plausible wrong answer with no error. The catalog's dtype check is
        // the global "some kernel can read this" set, and this is the narrower
        // question the dispatch actually has to answer. The attention gate
        // makes the same check for its three matrices.
        let dtype = try weights.dtype(role, layer: layer)
        guard dtype.uppercased().contains("BF16") || dtype.uppercased().contains("BFLOAT16") else {
            throw Inkling2ForwardError.unsupported(
                "the projection kernel reads BF16 weights and \(role.rawValue) is \(dtype)"
            )
        }
        let (weightBuffer, weightOffset) = try weights.tensor(role, layer: layer)
        try gemv(
            encoder: encoder, weight: weightBuffer, weightOffset: weightOffset,
            input: input, inputOffset: inputOffset, output: output, outputOffset: outputOffset,
            rows: rows, columns: columns, positions: positions, arena: arena
        )
    }

    /// Binds and dispatches one quantized projection.
    ///
    /// The buffers are the FP8 projection kernels' own: the store's codes at 0
    /// and scales at 1, the activation and the output, the two entry offsets,
    /// the shape, and the two zero row strides. `slotPositions` is what a
    /// threadgroup carries -- one for the per-position kernel, which derives the
    /// token from the group index and therefore needs `rows * positions`
    /// threadgroups, and eight for the slot kernel, which derives all eight
    /// from its row. Extracted from `gemm` so a test dispatches exactly what the
    /// walk dispatches -- the bindings ARE what a parity case has to see.
    static func encodeFP8Projection(
        _ encoder: MTLComputeCommandEncoder,
        pipeline: MTLComputePipelineState,
        store: Inkling2QuantizedProjections,
        weightOffset: UInt64,
        scaleOffset: UInt64,
        input: MTLBuffer,
        inputOffset: Int,
        output: MTLBuffer,
        outputOffset: Int,
        rows: Int,
        columns: Int,
        positions: Int,
        slotPositions: Int,
        lanes: Int,
        arena: Inkling2ScalarArena
    ) {
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(store.codes, offset: 0, index: 0)
        encoder.setBuffer(store.scales, offset: 0, index: 1)
        encoder.setBuffer(input, offset: inputOffset, index: 2)
        encoder.setBuffer(output, offset: outputOffset, index: 3)
        arena.bind(weightOffset, to: encoder, index: 4)
        arena.bind(scaleOffset, to: encoder, index: 5)
        arena.bind(UInt32(columns), to: encoder, index: 6)
        arena.bind(UInt32(rows), to: encoder, index: 7)
        arena.bind(UInt32(0), to: encoder, index: 8)
        arena.bind(UInt32(0), to: encoder, index: 9)
        // A 256-entry decode table (indexed by the raw byte, so the sign is in
        // the entry), then the partials. The rows8 kernel keeps EIGHT per SIMD
        // group (`simdIdx * 8`), so the tail is sized from the lane count
        // rather than the single-position kernel's 32: at 256 lanes it needs 64
        // floats, and a fixed 32 is a write past the allocation. The
        // single-position kernel uses one float per group and fits the same
        // region.
        let simdGroups = (lanes + 31) / 32
        encoder.setThreadgroupMemoryLength(
            (256 + 8 * simdGroups) * MemoryLayout<Float>.stride, index: 0
        )
        Self.bumpDispatch()
        encoder.dispatchThreadgroups(
            MTLSize(width: rows * (positions / Swift.max(1, slotPositions)), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: lanes, height: 1, depth: 1)
        )
    }

    /// Which BF16 GEMV kernel a projection takes.
    ///
    /// Two kernels compute the same dot product with the parallelism in
    /// different places, and until slice 42 every projection of eight or fewer
    /// positions took the first:
    ///
    /// - `rowThread` (`bf16_gemv`) gives a thread a whole output row, so the
    ///   reduction is a serial loop and the grid is `outDim * positions`
    ///   threads. The lanes of one warp then read 32 rows 4,608 bytes apart --
    ///   32 sectors for 256 useful bytes per iteration of the published
    ///   `attn.wq_du` -- and each lane's sum is one dependent FMA chain.
    /// - `wideGrid` (`bf16_gemv_rows`) gives a row a threadgroup of 128 lanes
    ///   that stride the columns, so a lane's load is adjacent to its
    ///   neighbours' and the reduction is a `simd_sum`.
    ///
    /// The DeepSeek port measured this choice on ITS shapes: the wide grid wins
    /// a DECODE step at every row count (1.4x to 22x) and loses on a tall block
    /// above 8,192 threads, which is why `DeepSeekV41DevicePlan
    /// .bf16GemvWantsWideGrid` answers `true` for `rows == 1` unconditionally.
    /// This family's walk is a decode step with beds from 128 rows
    /// (`router.weight`) to 3,072 (`attn.wq_du`), and slice 41 left its five big
    /// projections at 107-177 GB/s against the 358 the head was measured at on
    /// the very same machine -- so the same rule was the hypothesis, and slice 42
    /// measured it on this checkpoint's own weights. `gemvForm` carries the table.
    public enum GemvForm: String, Sendable, CaseIterable {
        /// One thread per (row, position). The form every walk used before
        /// slice 42.
        case rowThread
        /// One threadgroup per (row, position), 128 lanes across the columns.
        case wideGrid
        /// `bf16_gemv_rows8`: one threadgroup per row, streaming the weight
        /// once for eight positions. Only a full block can take it, because the
        /// kernel reads and writes exactly eight rows.
        case blockEight

        /// The shader this form dispatches. Not `rawValue`, because the cases
        /// are named for the parallel decomposition and the kernels for their
        /// arity.
        public var kernelName: String {
            switch self {
            case .rowThread: return "bf16_gemv"
            case .wideGrid: return "bf16_gemv_rows"
            case .blockEight: return "bf16_gemv_rows8"
            }
        }
    }

    /// The form a projection of this shape takes.
    ///
    /// A full block of eight positions always takes `blockEight`: the weight is
    /// read once instead of eight times, which measured 4.9-8.3x on this
    /// checkpoint's own projection shapes, so there is no threshold to pick.
    ///
    /// A single position takes `wideGrid`, measured on the published weights at
    /// every shape a walk dispatches (slice 42). These are the same bytes into
    /// the same dot product, so the ratios are the whole result:
    ///
    /// | projection | rows x columns | rowThread | wideGrid | ratio |
    /// |---|---|---|---|---|
    /// | `attn.wq_du` | 3072x2304 | 0.0531 ms (267 GB/s) | 0.0175 (810) | 3.04x |
    /// | `attn.wk_dv` | 1024x2304 | 0.0535 (88) | 0.0089 (531) | 6.02x |
    /// | `attn.wv_dv` | 1024x2304 | 0.0535 (88) | 0.0091 (521) | 5.91x |
    /// | `attn.gate_attn` | 3072x2304 | 0.0531 (267) | 0.0178 (795) | 2.98x |
    /// | `attn.wo_ud` | 2304x3072 | 0.0699 (202) | 0.0180 (784) | 3.87x |
    /// | `router.weight` | 128x2304 | 0.0537 (11) | 0.0048 (123) | 11.21x |
    ///
    /// The router is the largest ratio and the reason is the row count: 128 rows
    /// is 128 THREADS in the one-thread form, a five-hundredth of the machine,
    /// so it read its own weight at 11 GB/s. Summed over a walk's 48 visits the
    /// six are 0.3368 -> 0.0761 ms a visit, i.e. **12.5 ms of a 107.2 ms
    /// position (11.7%)**.
    ///
    /// A short block of two to seven positions keeps `rowThread` because it has
    /// NOT been measured: the walk dispatches one position and a batched prefill
    /// is a path this slice did not price, so it keeps the form it had.
    public static func gemvForm(rows: Int, columns: Int, positions: Int) -> GemvForm {
        if positions >= 8 { return .blockEight }
        _ = rows
        _ = columns
        return positions <= 1 ? .wideGrid : .rowThread
    }

    /// The shared body of `gemm`, for a weight already resolved (a fused bank's
    /// expert slice has no single role).
    ///
    /// `positions` is a BLOCK: eight or more positions whose rows are already
    /// contiguous in `input`/`output` take `bf16_gemv_rows8`, which streams the
    /// weight row ONCE for all of them. That is the batched-prefill win -- the
    /// walk re-reads the weight per position (measured 4.9-8.3x on this
    /// checkpoint's own projection shapes). A shorter block falls back to
    /// `gemvForm`'s two-way rule with the token axis, because the eight-position
    /// kernel reads eight rows unconditionally.
    func gemv(
        encoder: MTLComputeCommandEncoder,
        weight: MTLBuffer, weightOffset: UInt64,
        input: MTLBuffer, inputOffset: Int,
        output: MTLBuffer, outputOffset: Int,
        rows: Int, columns: Int, positions: Int = 1,
        arena: Inkling2ScalarArena
    ) throws {
        // The eight-position form reads and writes exactly eight rows; a taller
        // block would silently run only its first eight, so it is refused.
        if positions > 8 {
            throw Inkling2ForwardError.unsupported(
                "a batched projection is one to eight positions, got \(positions)"
            )
        }
        // The override is a MEASUREMENT seam, not a licence to dispatch a shape
        // the kernel was not written for: `bf16_gemv_rows8` reads and writes
        // exactly eight position rows, so forcing it over a shorter block would
        // compute the one position and write seven rows of whatever the output
        // held -- a plausible wrong answer, which is the kind a build cannot
        // see. A block that is not a whole number of eights therefore degrades
        // to the rule's own answer, and the guard above makes eight the only
        // count that is ever one. The zero case is folded in because `% 8` alone
        // calls it a block: the kernel would still read eight rows for it.
        let forced = gemvFormOverride.flatMap { form in
            form == .blockEight && (positions < 8 || positions % 8 != 0) ? nil : form
        }
        let form = forced
            ?? Inkling2MetalForward.gemvForm(rows: rows, columns: columns, positions: positions)
        Inkling2MetalForward.encodeProjection(
            encoder, pipeline: try pipeline(form.kernelName),
            weight: weight, weightOffset: weightOffset,
            input: input, inputOffset: inputOffset,
            output: output, outputOffset: outputOffset,
            rows: rows, columns: columns, positions: positions,
            form: form, arena: arena
        )
    }

    /// Binds and dispatches one BF16 projection in `form`.
    ///
    /// Extracted from `gemv` so the form-parity test dispatches exactly what the
    /// walk dispatches: a second copy of these bindings in a test would let the
    /// two drift, and the thing under test IS the binding.
    static func encodeProjection(
        _ encoder: MTLComputeCommandEncoder,
        pipeline: MTLComputePipelineState,
        weight: MTLBuffer, weightOffset: UInt64,
        input: MTLBuffer, inputOffset: Int,
        output: MTLBuffer, outputOffset: Int,
        rows: Int, columns: Int, positions: Int,
        form: GemvForm,
        arena: Inkling2ScalarArena
    ) {
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(weight, offset: 0, index: 0)
        encoder.setBuffer(input, offset: inputOffset, index: 1)
        encoder.setBuffer(output, offset: outputOffset, index: 2)
        arena.bind(UInt64(weightOffset), to: encoder, index: 3)
        arena.bind(UInt32(columns), to: encoder, index: 4)
        arena.bind(UInt32(rows), to: encoder, index: 5)
        arena.bind(UInt32(0), to: encoder, index: 6)
        arena.bind(UInt32(0), to: encoder, index: 7)
        // The two threadgroup forms both reduce through `[[threadgroup(0)]]`,
        // which needs one float per 32 lanes of the group.
        if form != .rowThread {
            encoder.setThreadgroupMemoryLength(32 * MemoryLayout<Float>.stride, index: 0)
        }
        switch form {
        case .blockEight:
            Self.bumpDispatch()
            encoder.dispatchThreadgroups(
                MTLSize(width: rows, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        case .wideGrid:
            // `bf16_gemv_rows` reads `groupIdx % outDim` as the row, so the grid
            // is flat over (row, position).
            Self.bumpDispatch()
            encoder.dispatchThreadgroups(
                MTLSize(width: rows * positions, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        case .rowThread:
            Self.bumpDispatch()
            encoder.dispatchThreads(
                MTLSize(width: rows, height: positions, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(rows, 128), height: 1, depth: 1)
            )
        }
    }

    // MARK: - The output head

    /// Which kernel the unembedding dispatches.
    ///
    /// The head is the one stage where the two shipped forms differ by roughly
    /// an order of magnitude in COALESCING rather than in arithmetic: 200,058
    /// rows of 2,304, read once per token. `rowThread` gives a thread a row, so
    /// a warp's 32 lanes touch 32 rows at the same column and every 16-byte load
    /// lands in its own 128-byte sector; `coalesced` gives a threadgroup a row
    /// and strides the columns, so a warp reads one contiguous window. They are
    /// both kept so the choice stays a measurement (see
    /// `Inkling2DecodeMeasurementTests`) rather than a copied threshold.
    public enum HeadKernelForm: String, Sendable, CaseIterable {
        case coalesced
        case rowThread
    }

    /// The form the graph ships, chosen by the rotated A/B in
    /// `Inkling2PublishedHeadTests`: the coalesced form reads the 921 MB table
    /// at 358 GB/s against the one-thread form's 209, and the very first pass --
    /// on an idle GPU -- read the opposite. See the plan's Phase 6 slice-1
    /// record for the numbers and the trap.
    public static let shippedHeadForm: HeadKernelForm = .coalesced

    /// The lanes the shipped coalesced head dispatch asks for.
    ///
    /// A parameter rather than a literal because the head's row is 2,304 wide
    /// and its grid is 200,058 threadgroups -- 1.5x the row count of the
    /// largest dense projection and 20x the total bytes of all of them -- so
    /// the lane count that won there was measured on a 14 MB matrix that sits
    /// in cache, and the head reads 922 MB of DRAM. `headLogits(…, lanes:)`
    /// exists so the sweep that answers it dispatches exactly what a caller
    /// would: see the plan's slice-62 record.
    public static let headLanes = 128

    /// The unembedding on the device: `logits = lmHead * hidden`, the raw
    /// pre-softcap values for the first `unpaddedVocabSize` rows.
    ///
    /// One commit and one wait: the caller samples from the result, so there is
    /// nothing to overlap it with. The 922 MB read is the cost and the GPU's
    /// request rate is the point. The store's half-width form is priced beside
    /// it (1.8 ms of BF16 read at 511-518 GB/s against 1.0-1.1 of FP8 at
    /// 451-464, at the published shape with the arm order rotated) and is
    /// available behind `quantizesHead`, which ships off because that form moves
    /// one greedy token of 1,032.
    ///
    /// It stages the hidden row in `workspace.queryInput`, which is the right
    /// width and is not live here: the head runs after the last visit, and every
    /// visit re-stages that buffer before it reads it.
    public func headLogits(
        hidden: [Float],
        workspace: Inkling2DeviceWorkspace,
        form: HeadKernelForm = Inkling2MetalForward.shippedHeadForm,
        lanes requestedLanes: Int = Inkling2MetalForward.headLanes
    ) throws -> [Float] {
        let rows = config.unpaddedVocabSize
        let columns = config.hiddenSize
        guard hidden.count == columns else {
            throw Inkling2ForwardError.shapeMismatch(
                "the head wants a \(columns)-wide hidden row, got \(hidden.count)"
            )
        }
        try guardDenseBinding("head", roles: [.lmHead], layer: nil)
        let input = try staging(workspace.queryInput, hidden)
        let arena = scalarArena()
        var encoded = false
        let (commandBuffer, encoder) = try commandComponents()
        defer {
            if !encoded { encoder.endEncoding() }
            arena.clear()
        }
        // The quantized head, when the store holds one (slice 62): the same dot
        // product over the checkpoint's values rounded to E4M3 with a 32x32
        // block scale, reading 475.4 MB instead of 921.9. A store without a
        // head entry -- every fixture's, and the seam-off arm -- falls through
        // to the shard's BF16 bytes, so a caller that never built one sees no
        // change; a store that HAS an entry and cannot answer this shape is a
        // defect and is refused rather than silently downgraded.
        if Self.quantizesHead, let store = quantizedProjections,
           let entry = store.entry(.lmHead, layer: Inkling2QuantizedProjections.headLayer) {
            guard entry.columns == columns, entry.rows >= rows else {
                throw Inkling2ForwardError.shapeMismatch(
                    "the FP8 store's head is \(entry.rows)x\(entry.columns), "
                        + "the head wants at least \(rows)x\(columns)"
                )
            }
            Inkling2MetalForward.encodeFP8Projection(
                encoder, pipeline: try pipeline(Inkling2MetalForward.fp8ProjectionKernelName),
                store: store, weightOffset: entry.weightOffset, scaleOffset: entry.scaleOffset,
                input: input, inputOffset: 0, output: workspace.headLogits, outputOffset: 0,
                rows: rows, columns: columns, positions: 1, slotPositions: 1,
                lanes: Self.headFP8Lanes, arena: arena
            )
            encoder.endEncoding()
            encoded = true
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            return readBack(workspace.headLogits, count: rows)
        }
        let (weightBuffer, weightOffset) = try weights.tensor(.lmHead, layer: nil)
        encoder.setBuffer(weightBuffer, offset: 0, index: 0)
        encoder.setBuffer(input, offset: 0, index: 1)
        encoder.setBuffer(workspace.headLogits, offset: 0, index: 2)
        arena.bind(UInt64(weightOffset), to: encoder, index: 3)
        arena.bind(UInt32(columns), to: encoder, index: 4)
        arena.bind(UInt32(rows), to: encoder, index: 5)
        arena.bind(UInt32(0), to: encoder, index: 6)
        arena.bind(UInt32(0), to: encoder, index: 7)
        switch form {
        case .coalesced:
            let lanes = requestedLanes
            encoder.setComputePipelineState(try pipeline("bf16_gemv_rows"))
            // One float per 32 lanes, sized for the widest group a caller can
            // ask for rather than for this one.
            encoder.setThreadgroupMemoryLength(32 * MemoryLayout<Float>.stride, index: 0)
            Self.bumpDispatch()
            encoder.dispatchThreadgroups(
                MTLSize(width: rows, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: lanes, height: 1, depth: 1)
            )
        case .rowThread:
            encoder.setComputePipelineState(try pipeline("bf16_gemv"))
            Self.bumpDispatch()
            encoder.dispatchThreads(
                MTLSize(width: rows, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }
        encoder.endEncoding()
        encoded = true
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if let error = commandBuffer.error { throw error }
        return readBack(workspace.headLogits, count: rows)
    }

    /// The block read: `softmax(q . rmsnorm(row) / sqrt(width)) . rmsnorm(row)`
    /// over the stack plus the partial, one threadgroup per query.
    func blockRead(
        encoder: MTLComputeCommandEncoder,
        stack: MTLBuffer,
        stackOffset: Int = 0,
        stackRows: Int,
        partial: MTLBuffer,
        partialOffset: Int,
        queries: MTLBuffer,
        queryCount: Int,
        output: MTLBuffer,
        outputOffset: Int,
        arena: Inkling2ScalarArena
    ) throws {
        let width = config.hiddenSize
        // 32 floats of reduction scratch, then one weight and one inverse per
        // ROW (`stackRows + 1`, the partial is a row too). The kernel derives
        // both offsets from `stackRows`, so this is the same arithmetic; it used
        // to reserve a flat 64 slots for each and let a deeper stack overrun the
        // threadgroup allocation.
        let rows = stackRows + 1
        let threadgroupFloats = 32 + 2 * rows
        // Metal requires a threadgroup memory length that is a multiple of 16
        // bytes (MTL_DEBUG_LAYER rejects anything else by name), and
        // `32 + 2 * rows` floats is 8 mod 16 whenever `rows` is odd -- which is
        // every one-row visit, i.e. every turn's position 0. The kernel
        // addresses from the front and leaves the padding unused.
        let threadgroupBytes = (threadgroupFloats * MemoryLayout<Float>.stride + 15) / 16 * 16
        guard threadgroupBytes <= 16_384 else {
            throw Inkling2ForwardError.unsupported(
                "an attention-residual stack of \(rows) rows needs "
                    + "\(threadgroupBytes) bytes of threadgroup "
                    + "memory for the block read, past the 16 KB every Metal family supports"
            )
        }
        encoder.setComputePipelineState(try pipeline("inkling_block_read_f32"))
        encoder.setBuffer(stack, offset: stackOffset, index: 0)
        encoder.setBuffer(partial, offset: partialOffset, index: 1)
        encoder.setBuffer(queries, offset: 0, index: 2)
        encoder.setBuffer(output, offset: outputOffset, index: 3)
        arena.bind(UInt32(stackRows), to: encoder, index: 4)
        arena.bind(UInt32(width), to: encoder, index: 5)
        encoder.setThreadgroupMemoryLength(
            threadgroupBytes, index: 0
        )
        Self.bumpDispatch()
        encoder.dispatchThreadgroups(
            MTLSize(width: queryCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    /// The l2 clip with a learned scale, one threadgroup per head.
    func l2Clip(
        encoder: MTLComputeCommandEncoder,
        vector: MTLBuffer,
        vectorOffset: Int,
        scale: MTLBuffer,
        scaleOffset: Int,
        headDim: Int,
        heads: Int,
        threshold: Float,
        tau: Float,
        arena: Inkling2ScalarArena
    ) throws {
        encoder.setComputePipelineState(try pipeline("inkling_l2_clip_scale_f32"))
        encoder.setBuffer(vector, offset: vectorOffset, index: 0)
        // The scale's buffer at offset ZERO plus its byte offset as a constant:
        // a tensor's offset inside a shard is not buffer-aligned.
        encoder.setBuffer(scale, offset: 0, index: 1)
        arena.bind(UInt64(scaleOffset), to: encoder, index: 2)
        arena.bind(UInt32(headDim), to: encoder, index: 3)
        arena.bind(threshold, to: encoder, index: 4)
        arena.bind(tau, to: encoder, index: 5)
        encoder.setThreadgroupMemoryLength(32 * MemoryLayout<Float>.stride, index: 0)
        Self.bumpDispatch()
        encoder.dispatchThreadgroups(
            MTLSize(width: heads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    /// The plain per-head L2 clip (no learned scale), which is the key path.
    func l2ClipPlain(
        encoder: MTLComputeCommandEncoder,
        vector: MTLBuffer,
        headDim: Int,
        heads: Int,
        threshold: Float,
        arena: Inkling2ScalarArena
    ) throws {
        encoder.setComputePipelineState(try pipeline("inkling_l2_clip_f32"))
        encoder.setBuffer(vector, offset: 0, index: 0)
        arena.bind(UInt32(headDim), to: encoder, index: 1)
        arena.bind(threshold, to: encoder, index: 2)
        encoder.setThreadgroupMemoryLength(32 * MemoryLayout<Float>.stride, index: 0)
        Self.bumpDispatch()
        encoder.dispatchThreadgroups(
            MTLSize(width: heads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    /// One head's unweighted norm in place, which the value projection needs.
    func headNorm(
        encoder: MTLComputeCommandEncoder,
        vector: MTLBuffer,
        headDim: Int,
        heads: Int,
        arena: Inkling2ScalarArena
    ) throws {
        // In place: the kernel reads a row fully into its reduction before its
        // write loop touches it, and each threadgroup owns one head's row, so
        // no group reads another's.
        try noGainNorm(
            encoder: encoder, input: vector, inputOffset: 0,
            output: vector, outputOffset: 0, rowWidth: headDim, rows: heads, arena: arena
        )
    }

    /// An unweighted RMS norm, one threadgroup per row.
    ///
    /// The caller's offsets travel as bind offsets, not constants: the kernel
    /// indexes rows as `tgIdx * rowWidth`, so two rows can share one buffer --
    /// which is how the controller gate's joined input is built (current, then
    /// message) at the published width.
    ///
    /// In place is safe for the reason `headNorm` records: a threadgroup owns
    /// its row, and it reads the whole row into the reduction before its write
    /// loop runs.
    func noGainNorm(
        encoder: MTLComputeCommandEncoder,
        input: MTLBuffer, inputOffset: Int,
        output: MTLBuffer, outputOffset: Int,
        rowWidth: Int, rows: Int,
        arena: Inkling2ScalarArena
    ) throws {
        encoder.setComputePipelineState(try pipeline("inkling_rmsnorm_no_gain_f32"))
        encoder.setBuffer(input, offset: inputOffset, index: 0)
        encoder.setBuffer(output, offset: outputOffset, index: 1)
        arena.bind(UInt32(rowWidth), to: encoder, index: 2)
        arena.bind(config.rmsNormEps, to: encoder, index: 3)
        encoder.setThreadgroupMemoryLength(32 * MemoryLayout<Float>.stride, index: 0)
        Self.bumpDispatch()
        encoder.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    // MARK: Staging and host-side pieces

    /// Copies a host vector into a workspace buffer.
    func staging(_ buffer: MTLBuffer, _ values: [Float]) throws -> MTLBuffer {
        guard values.count * MemoryLayout<Float>.stride <= buffer.length else {
            throw Inkling2ForwardError.shapeMismatch(
                "staging \(values.count) values into a \(buffer.length)-byte buffer"
            )
        }
        let pointer = buffer.contents().bindMemory(to: Float.self, capacity: values.count)
        for index in values.indices { pointer[index] = values[index] }
        return buffer
    }

    /// Copies stacked host rows into one workspace buffer, row after row, with
    /// no intermediate flattened array: the stack is a handful of rows and this
    /// runs on a visit's critical path.
    func stagingRows(_ buffer: MTLBuffer, _ rows: [[Float]], width: Int) throws {
        guard rows.count * width * MemoryLayout<Float>.stride <= buffer.length else {
            throw Inkling2ForwardError.shapeMismatch(
                "staging \(rows.count) rows of \(width) into a \(buffer.length)-byte buffer"
            )
        }
        let pointer = buffer.contents().bindMemory(to: Float.self, capacity: rows.count * width)
        for (row, values) in rows.enumerated() {
            guard values.count >= width else {
                throw Inkling2ForwardError.shapeMismatch(
                    "row \(row) is \(values.count) wide, not \(width)"
                )
            }
            for index in 0..<width { pointer[row * width + index] = values[index] }
        }
    }

    func readBack(_ buffer: MTLBuffer, count: Int) -> [Float] {
        Array(UnsafeBufferPointer(
            start: buffer.contents().bindMemory(to: Float.self, capacity: count), count: count
        ))
    }

    /// A weight as the host sees it: the same dequantized matrix the host graph
    /// multiplies by. Used only for the small vectors the kernel needs as
    /// values (the relative bank), never for a stage the port is meant to move.
    func hostMatrix(_ role: Inkling2TensorRole, layer: Int?) throws -> [Float] {
        try weights.hostMatrix(role, layer: layer)
    }

    private func commandComponents(
        shared: MTLCommandBuffer? = nil
    ) throws -> (MTLCommandBuffer, MTLComputeCommandEncoder) {
        guard let commandBuffer = shared ?? queue.makeCommandBuffer() else {
            throw Inkling2ForwardError.unsupported("could not make a command buffer")
        }
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw Inkling2ForwardError.unsupported("could not make a compute encoder")
        }
        return (commandBuffer, encoder)
    }

    /// The relative states: `wr @ input`, per head scaled by the learned scale,
    /// L2-clipped, and (on a full layer) log-scaled. Host arithmetic, because it
    /// is two small vectors and the kernel consumes only the result.
    func relativeStates(
        layer: Int, queryInput: [Float], position: Int, isFull: Bool,
        profile: Inkling2VisitProfile? = nil
    ) throws -> [Float] {
        let heads = isFull ? config.numAttentionHeads : config.swaNumAttentionHeads
        var stamp = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
        let wr = try hostMatrix(.attnWrDu, layer: layer)
        let rScale = try hostMatrix(.attnRelL2ClipScale, layer: layer)
        if let profile, stamp != 0 {
            profile.recordDetail(
                .relativeLookup, nanoseconds: DispatchTime.now().uptimeNanoseconds - stamp
            )
            stamp = DispatchTime.now().uptimeNanoseconds
        }
        var relative = try host.linear(wr, queryInput, rows: heads * config.dRel)
        let tau = isFull
            ? Inkling2Math.logScale(position: position, alpha: config.logScalingAlpha, floor: config.logScalingNFloor)
            : 1
        for head in 0..<heads {
            var slice = Array(relative[(head * config.dRel)..<((head + 1) * config.dRel)])
            for dimension in 0..<config.dRel { slice[dimension] *= rScale[head * config.dRel + dimension] }
            slice = Inkling2Math.l2Clip(slice, threshold: config.relL2ClipThreshold)
            if isFull { slice = slice.map { $0 * tau } }
            for dimension in 0..<config.dRel { relative[head * config.dRel + dimension] = slice[dimension] }
        }
        if let profile, stamp != 0 {
            profile.recordDetail(
                .relativeMath, nanoseconds: DispatchTime.now().uptimeNanoseconds - stamp
            )
        }
        return relative
    }

    /// The sink logits: `sinkProj @ input`, one per head.
    func sinkLogits(
        layer: Int, queryInput: [Float], profile: Inkling2VisitProfile? = nil
    ) throws -> [Float] {
        let heads = !config.isLocalLayer(layer) ? config.numAttentionHeads : config.swaNumAttentionHeads
        let stamp = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
        let projection = try hostMatrix(.attnSinkProj, layer: layer)
        let logits = try host.linear(projection, queryInput, rows: heads)
        if let profile, stamp != 0 {
            profile.recordDetail(
                .sinkLogits, nanoseconds: DispatchTime.now().uptimeNanoseconds - stamp
            )
        }
        return logits
    }

    /// The short convolution on device, static or dynamic, for one of a visit's
    /// four convolution states.
    ///
    /// It stages what the dispatch reads and does NOT touch the host state:
    /// the state has to advance by the value the GPU actually produced, and
    /// that value does not exist until the command buffer completes. A first
    /// cut pushed the input here, which left the history one commit stale --
    /// exact for the first rows, wrong from the point the convolution reads
    /// them. The caller pushes after the wait.
    func convolve(
        encoder: MTLComputeCommandEncoder,
        state: Inkling2VisitState,
        index: Int,
        values: MTLBuffer,
        valuesCount: Int,
        dynamicInput: [Float],
        layer: Int,
        isFull: Bool,
        headDim: Int,
        output: MTLBuffer,
        // A full layer's dynamic taps: the NORMED projection input on the
        // device and the buffer the projected taps go into. Nil on every path
        // whose caller still holds that vector on the host (the A/B's arm, the
        // tests, the post-attention and post-MLP convolutions, which are static
        // either way).
        dynamicInputBuffer: MTLBuffer? = nil,
        dynamicTapsBuffer: MTLBuffer? = nil,
        dynamicInputWidth: Int = 0,
        // The history's device mirror (slice 49): a position loop blits each
        // push into its own buffer, so the convolution binds that buffer at the
        // row its oldest tap sits in instead of staging a copy.
        deviceHistory: Inkling2DeviceHistoryBinding? = nil,
        // Where this position's row sits in a chunk driver's slot buffer, in
        // bytes: the projections and the post-attention stream are the stages a
        // chunk batches, so the row it consumed or produced is slot `p` of one
        // buffer (slice 69).
        valuesOffset: Int = 0,
        dynamicInputOffset: Int = 0,
        arena: Inkling2ScalarArena
    ) throws {
        let kernelSize = config.convKernelSize
        let history = deviceHistory == nil ? state.history(index) : []
        // A full-attention layer's K/V convolutions are DYNAMIC: static taps
        // plus per-head taps projected from the projection's input, normalized
        // by `sqrt(2 * kernel + 1)`. The post-attention and post-MLP streams are
        // always the static form. One weight per stream: K and V have their
        // own, and the last two are DIFFERENT tensors (`attn_sconv` and
        // `mlp_sconv`) even though both are hidden-wide -- folding them onto
        // one made the post-MLP convolution read the attention's taps.
        let isDynamic = isFull && (index == 0 || index == 1)
        // A dynamic layer's taps are a projection of the SAME input the K/V
        // projection read, and that input is a DEVICE value once the attention
        // input rule runs on the device (slice 47) -- so the projection is a
        // dispatch here rather than a `host.linear` whose input the host does
        // not have. The host path stays for every caller that still holds the
        // normed vector (the A/B's arm, the tests).
        var deviceDynamicTaps: MTLBuffer?
        let tapsRole: Inkling2TensorRole
        switch index {
        case 0: tapsRole = isDynamic ? .attnKSconvStatic : .attnKSconvWeight
        case 1: tapsRole = isDynamic ? .attnVSconvStatic : .attnVSconvWeight
        case 2: tapsRole = .attnSconv
        default: tapsRole = .mlpSconv
        }
        // The static taps are constants of the checkpoint: staged once per
        // (role, layer) and bound from the same buffer on every visit after.
        let tapsBuffer = try stagedConstant(
            tapsRole, layer: layer, label: "the convolution taps", arena: arena
        )
        // The dynamic taps come from a projection of the SAME input the K/V
        // projection read, one `kernel`-wide vector per KV head.
        var dynamicTaps: [Float] = []
        if isDynamic, let dynamicInputBuffer, let tapBuffer = dynamicTapsBuffer {
            try gemm(
                encoder: encoder, role: index == 0 ? .attnKSconvProj : .attnVSconvProj,
                layer: layer, input: dynamicInputBuffer, inputOffset: dynamicInputOffset,
                output: tapBuffer, outputOffset: 0,
                rows: (valuesCount / headDim) * kernelSize, columns: dynamicInputWidth,
                arena: arena
            )
            deviceDynamicTaps = tapBuffer
        } else if isDynamic {
            // An EMPTY `dynamicInput` is the folded call's statement that the
            // normed vector lives on the device. Reaching the host path with it
            // would project a zero vector and compute plausible taps from
            // nothing, so it is refused rather than run.
            guard !dynamicInput.isEmpty else {
                throw Inkling2ForwardError.shapeMismatch(
                    "the dynamic convolution has no host input: pass its device buffer"
                )
            }
            let projection = try hostMatrix(
                index == 0 ? .attnKSconvProj : .attnVSconvProj, layer: layer
            )
            let projected = try host.linear(projection, dynamicInput, rows: (valuesCount / headDim) * kernelSize)
            dynamicTaps = projected
        }
        let historyRows: Int
        let historyBuffer: MTLBuffer
        let historyOffset: Int
        // The mirror is a RING whose oldest row is `historyBase`: a chronological
        // row is `(historyBase + i) % historyDepth`, which the kernels apply.
        // Sizing the offset by `baseRow` instead read a wrapped ring linearly --
        // past the mirror's last slot -- which is why a position loop agreed with
        // the walk for the three positions a depth-3 history stays linear and
        // parted company at the fourth (the published `sconv_kernel_size` is 4).
        var historyBase = 0
        var historyDepth = 0
        if let deviceHistory {
            historyRows = deviceHistory.rows
            historyBuffer = deviceHistory.buffer
            historyBase = deviceHistory.baseRow
            historyDepth = deviceHistory.depth
            historyOffset = 0
        } else {
            historyRows = history.count
            var flatHistory = [Float](repeating: 0, count: historyRows * valuesCount)
            for row in 0..<historyRows {
                for channel in 0..<valuesCount { flatHistory[row * valuesCount + channel] = history[row][channel] }
            }
            guard let staged = arena.make(staging: flatHistory) else {
                throw Inkling2ForwardError.unsupported("could not stage the convolution history")
            }
            historyBuffer = staged
            historyOffset = 0
        }
        if isDynamic {
            let dynamicBuffer: MTLBuffer?
            if let deviceDynamicTaps {
                dynamicBuffer = deviceDynamicTaps
            } else {
                dynamicBuffer = arena.make(staging: dynamicTaps)
            }
            guard let dynamicBuffer else {
                throw Inkling2ForwardError.unsupported("could not stage the dynamic convolution taps")
            }
            encoder.setComputePipelineState(try pipeline("inkling_dynamic_conv_f32"))
            encoder.setBuffer(values, offset: valuesOffset, index: 0)
            encoder.setBuffer(historyBuffer, offset: historyOffset, index: 1)
            encoder.setBuffer(tapsBuffer, offset: 0, index: 2)
            encoder.setBuffer(dynamicBuffer, offset: 0, index: 3)
            encoder.setBuffer(output, offset: 0, index: 4)
            arena.bind(UInt32(valuesCount), to: encoder, index: 5)
            arena.bind(UInt32(kernelSize), to: encoder, index: 6)
            arena.bind(UInt32(historyRows), to: encoder, index: 7)
            arena.bind(UInt32(headDim), to: encoder, index: 8)
            arena.bind(UInt32(historyBase), to: encoder, index: 9)
            arena.bind(UInt32(historyDepth), to: encoder, index: 10)
        } else {
            encoder.setComputePipelineState(try pipeline("inkling_short_conv_f32"))
            encoder.setBuffer(values, offset: valuesOffset, index: 0)
            encoder.setBuffer(historyBuffer, offset: historyOffset, index: 1)
            encoder.setBuffer(tapsBuffer, offset: 0, index: 2)
            encoder.setBuffer(output, offset: 0, index: 3)
            arena.bind(UInt32(valuesCount), to: encoder, index: 4)
            arena.bind(UInt32(kernelSize), to: encoder, index: 5)
            arena.bind(UInt32(historyRows), to: encoder, index: 6)
            arena.bind(UInt32(historyBase), to: encoder, index: 7)
            arena.bind(UInt32(historyDepth), to: encoder, index: 8)
        }
        Self.bumpDispatch()
        encoder.dispatchThreads(
            MTLSize(width: valuesCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
    }

    /// `output *= sigmoid(gate)`, elementwise.
    func gateMultiply(
        encoder: MTLComputeCommandEncoder, output: MTLBuffer, gate: MTLBuffer,
        count: Int, arena: Inkling2ScalarArena,
        outputOffset: Int = 0, gateOffset: Int = 0
    ) throws {
        encoder.setComputePipelineState(try pipeline("inkling_gate_multiply_f32"))
        encoder.setBuffer(output, offset: outputOffset, index: 0)
        encoder.setBuffer(gate, offset: gateOffset, index: 1)
        arena.bind(UInt32(count), to: encoder, index: 2)
        Self.bumpDispatch()
        encoder.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
    }

    // MARK: The attention half

    /// The attention half of one visit, stage for stage the host's
    /// `Inkling2CPUForward.attention`, returning the same vector the host
    /// returns (after the gate and the grouped output projection).
    ///
    /// Host arrays in, host array out: the sequence state is host-side (it is
    /// what makes a resume provable), so this stages what the kernels read and
    /// copies the result back. The staging is a few hundred KB against tens of
    /// GFLOP of work at these widths, so it is not what the port is for -- the
    /// port is the arithmetic.
    ///
    /// It is ONE command buffer when the state's rows live where a blit can
    /// write them: the relative states, the sink logits and the new KV row are
    /// all produced inside the buffer the attention reads (slice 45), so the
    /// host carries nothing between the halves and only the two convolution
    /// histories and the result cross back. A host ring -- `int8`, the A/B's
    /// copy arm, a caller that staged its own rows -- keeps the two commits,
    /// because the host would have to write that row itself.
    public func attentionHalf(
        layer: Int,
        state: Inkling2VisitState,
        queryInput: [Float],
        keyInput: [Float],
        valueInput: [Float],
        position: Int,
        workspace: Inkling2DeviceWorkspace,
        dumpsAttentionScores: Bool = false,
        // Folds the post-attention convolution into this half's last buffer, so
        // the visit pays one commit for both. Opt-in and off by default: the
        // caller then owns the wait, the history push and the read-back, which
        // is what `runVisit` does.
        foldsPostAttentionConvolution: Bool = false,
        // Folds the MLP half's front into the same buffer (slice 46). It needs
        // the post-attention convolution in that buffer because that is what
        // writes the only device value the front reads, so the pair is refused,
        // and it needs the host's own seed/stack/message, which the caller has
        // before the visit encodes.
        mlpFront: Inkling2MLPFrontInputs? = nil,
        // Runs the three controller gates and the three input norms in this
        // half's front buffer (slice 47). When it is set, the three vectors
        // above are the block read's outputs -- the gates' `current` rows --
        // and NOT normed inputs: the norm runs on the device, into the same
        // three workspace buffers the projections bind.
        messageGates: Inkling2AttentionGateInputs? = nil,
        // Runs the expert mixture in this half's last buffer too (slice 48), so a
        // visit commits once. It needs the MLP front for the same reason the
        // front needed the convolution: that is what writes the routing it reads,
        // and the fold's own gate -- a complete fixed-map arena -- is the
        // caller's to check.
        mixture: Inkling2AttentionHalfMixture? = nil,
        // The MLP front's device-fed form (slice 49). One of `mlpFront` and
        // `mlpFrontDevice` is set when the front folds; a device front needs
        // no seed or stack on the host at all.
        mlpFrontDevice: Inkling2MLPFrontDeviceInputs? = nil,
        // The position loop's seams (slice 49): its own command buffer and
        // arena (so a whole position commits once), a device-fed input rule,
        // and no read-backs/pushes -- the loop owns the histories and reads the
        // visit's output only at the end of the position.
        sharedBuffer: MTLCommandBuffer? = nil,
        sharedArena: Inkling2ScalarArena? = nil,
        deviceSource: Inkling2AttentionInputDeviceSource? = nil,
        // The four convolution histories' device mirrors (slice 49), in the
        // state's own order. A position loop pushes each visit's four rows by
        // blit, so the host arrays are stale while it owns them and a
        // convolution that staged one would read a row the device moved past.
        deviceHistories: [Inkling2DeviceHistoryBinding]? = nil,
        returnsHostOutput: Bool = true,
        // The batched loops clear both accumulators with an ordered blit fill
        // before a visit encodes (their `flushPending`), so the host clear this
        // encoder would otherwise do is a write into shared memory that can land
        // between a previous visit's fold and its history push. The per-visit
        // walk keeps it: there each visit is waited on before the next encodes.
        clearsAccumulatorsOnHost: Bool = true,
        profile: Inkling2VisitProfile? = nil
    ) throws -> [Float] {
        if mlpFront != nil || mlpFrontDevice != nil, !foldsPostAttentionConvolution {
            throw Inkling2ForwardError.unsupported(
                "the MLP front folds into the attention tail only behind the "
                    + "post-attention convolution that writes its input"
            )
        }
        if mixture != nil, mlpFront == nil, mlpFrontDevice == nil {
            throw Inkling2ForwardError.unsupported(
                "the mixture folds into the attention half only behind the MLP "
                    + "front whose routing it reads"
            )
        }
        let stageStart = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
        // This visit's rows will be appended below, and they go into memory the
        // attention can bind: the state is the host forward's, so this is the
        // one place the walk says "this cache lives on the device". A state that
        // already holds rows keeps its ring.
        switch state.storage {
        case .float32: state.attachRingFactory(fp32RingFactory)
        case .int8: state.attachInt8RingFactory(int8RingFactory)
        }
        let isFull = !config.isLocalLayer(layer)
        let heads = isFull ? config.numAttentionHeads : config.swaNumAttentionHeads
        let kvHeads = isFull ? config.numKeyValueHeads : config.swaNumKeyValueHeads
        let headDim = isFull ? config.headDim : config.swaHeadDim
        let hidden = config.hiddenSize

        // Price both command buffers' bindings before anything is staged: a
        // binding past the device's ceiling returns zeros with no error at all.
        //
        // The attention front buffer is not just the three projections: the
        // input-norm gains are bound there on every path, and when the message
        // gates fold in, `encodeAttentionGates` encodes NINE controller
        // matrices into the same encoder. Pricing only the projections left
        // those bindings unchecked, which fails exactly the silent way the guard
        // exists for. The MLP front prices its own controller trio the same way.
        var attentionFrontRoles: [Inkling2TensorRole] = [.attnWqDu, .attnWkDv, .attnWvDv]
        attentionFrontRoles += isFull
            ? [.qInputNorm, .kInputNorm, .vInputNorm]
            : [.attnNorm]
        if messageGates != nil || deviceSource?.messages != nil {
            attentionFrontRoles += [
                .controllerAttnDown, .controllerAttnForget, .controllerAttnGain,
                .controllerKDown, .controllerKForget, .controllerKGain,
                .controllerVDown, .controllerVForget, .controllerVGain,
            ]
        }
        try guardDenseBinding(
            "attention front", roles: attentionFrontRoles, layer: layer
        )
        try guardDenseBinding(
            "attention tail", roles: [.attnGate, .attnWoUd], layer: layer
        )

        // Inputs staged once; every stage reads them. With the gates folded the
        // three vectors are the pre-gate reads, so the buffers the projections
        // bind are written by the device instead (see `encodeAttentionGates`).
        let queryInputBuffer: MTLBuffer
        let keyInputBuffer: MTLBuffer
        let valueInputBuffer: MTLBuffer
        if deviceSource != nil {
            // The loop fed this visit: its three input buffers are written on
            // the device, from the stack the device holds.
            queryInputBuffer = workspace.queryInput
            keyInputBuffer = workspace.keyInput
            valueInputBuffer = workspace.valueInput
        } else if messageGates != nil {
            try stagingRows(
                workspace.attnReads, [queryInput, keyInput, valueInput], width: hidden
            )
            queryInputBuffer = workspace.queryInput
            keyInputBuffer = workspace.keyInput
            valueInputBuffer = workspace.valueInput
        } else {
            queryInputBuffer = try staging(workspace.queryInput, queryInput)
            keyInputBuffer = try staging(workspace.keyInput, keyInput)
            valueInputBuffer = try staging(workspace.valueInput, valueInput)
        }

        // Whether the halves can be ONE buffer, decided before anything is
        // encoded. It takes two things: the tail's host values computed on the
        // device (so the host carries nothing between the halves), and a KV row
        // the GPU can fill in place (a `.storageModeShared` ring with a
        // reservation for the slot this position goes into). A host ring -- the
        // A/B's copy arm, and every state that staged its own rows -- takes the
        // two-commit path, because the host would have to write the row before
        // the tail could read it. Both storages fold when their ring is a device
        // ring; an `int8` visit fills its slot with a quantize dispatch where an
        // FP32 one blits (slice 79).
        var reservation: Inkling2RingReservation?
        let positionsBeforeReservation = state.committedPositions
        if foldsAttentionCommits, computesAttentionStateOnDevice,
           !copiesRingsToTheWorkspace {
            // The host graph refuses here (`Inkling2Forward.forwardHidden` and
            // the per-visit backstop), and the device ring is the one that must
            // not be trusted: once a full visit is at `maxRows`,
            // `reserveRingAppend` cannot grow the ring and the append aliases
            // the OLDEST slot while `ringCount` exceeds capacity -- the newest
            // row attends twice and the oldest is lost, with no error.
            if state.isAtCapacity {
                throw Inkling2ForwardError.unsupported(
                    "position \(state.committedPositions) is past the KV budget: this visit holds "
                        + "\(state.committedPositions) positions and the plan provisions "
                        + "\(state.maxRows ?? 0). Start a new conversation or raise the context budget."
                )
            }
            reservation = try state.reserveRingAppend(width: kvHeads * headDim)
        }
        let folds = reservation != nil

        // A reservation advances the state at ENCODE time, and this function
        // throws from a dozen places after it -- a pipeline lookup, a staging
        // allocation, the second encoder, the buffer's own error. A throw that
        // left the booking standing would leave a phantom row: the counters
        // claim a position nothing wrote, the next position reuses its slot,
        // and the window the next visit attends over is one row wider than the
        // rows that exist. `forwardHidden` already refuses to resume from a
        // half-committed sequence for the same reason, so a throw here gives
        // the row back instead of trusting the count.
        //
        // `cancelRingReservation` and not `rollback`: a reservation pushes no
        // convolution row, and `rollback`'s clear of `historiesAreDeviceOwned`
        // would make the next position re-upload the HOST's copy -- which a
        // device-owned mirror has moved past -- over the rows the device wrote.
        var keptReservation = false
        defer {
            if reservation != nil, !keptReservation {
                state.cancelRingReservation(to: positionsBeforeReservation)
            }
        }

        // A SHARED buffer belongs to the position loop, which commits it once
        // for a whole segment -- so the two-commit path cannot run there: it
        // reads the front's key and value back on the HOST between the halves,
        // and nothing has committed them yet. That combination used to be
        // reachable (a shared buffer with a host ring, i.e. no reservation) and
        // it computed the tail from rows the GPU had not finished writing, so
        // it is refused by name rather than answered.
        if sharedBuffer != nil, !folds {
            throw Inkling2ForwardError.unsupported(
                "a shared command buffer needs the folded attention path, and this visit has no "
                    + "device ring to reserve its KV slot in: the split path reads the front's "
                    + "rows back on the host between the two commits"
            )
        }
        // The other host read: this visit's own rows, at the end. They are
        // written by the shared buffer, which its owner commits later, so a
        // read now is the PREVIOUS position's rows with no error anywhere.
        // Nothing can want that, so it is refused rather than answered.
        if sharedBuffer != nil, returnsHostOutput {
            throw Inkling2ForwardError.unsupported(
                "a shared command buffer is committed by its owner, so this visit cannot read "
                    + "its own rows back before that (pass returnsHostOutput: false)"
            )
        }

        let encodeStart = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
        let (commandBuffer, encoder) = try commandComponents(shared: sharedBuffer)
        // A dispatch's scalar arguments now travel inside the command buffer
        // (`Inkling2ScalarArena.bind`), so the arena's remaining job is the host
        // ARRAYS this stage stages -- which the GPU reads at run time, so they
        // must outlive the commit.
        let arena = sharedArena ?? scalarArena()
        let clearsArena = sharedArena == nil
        defer {
            // Recycled only when this visit committed its own buffer. A shared
            // one is committed later by its owner, so the GPU has not read
            // these buffers yet and handing them back to the pool would let the
            // next visit overwrite them mid-flight.
            if clearsArena { arena.clear(recycles: sharedBuffer == nil) }
        }
        // Every early throw below must still close the encoder: Metal asserts on
        // release, and that assertion is a process abort rather than an error a
        // caller can read (the same rule the vision kernels recorded).
        var encoded = false
        defer { if !encoded { encoder.endEncoding() } }

        // The input rule, when it is folded: the three controller gates and the
        // three input norms write `queryInput`/`keyInput`/`valueInput`, which
        // the three projections below read. It runs FIRST because those
        // projections bind its output, and on this encoder because a compute
        // encoder's dispatches run in the order they were encoded.
        if let deviceSource {
            try encodeAttentionInputs(
                encoder: encoder, layer: layer, isFull: isFull,
                source: deviceSource, workspace: workspace, arena: arena
            )
            if deviceSource.messages != nil { profile?.recordFoldedMessageGates() }
        } else if let messageGates {
            try encodeAttentionGates(
                encoder: encoder, layer: layer, isFull: isFull,
                messages: messageGates.messages, workspace: workspace, arena: arena
            )
            profile?.recordFoldedMessageGates()
        }

        // Q: project, then scale + L2 clip (+ log scale on a full layer).
        try gemm(
            encoder: encoder, role: .attnWqDu, layer: layer,
            input: queryInputBuffer, inputOffset: 0,
            output: workspace.query, outputOffset: 0,
            rows: heads * headDim, columns: hidden,
            arena: arena
        )
        let qScale = try weights.tensor(.attnQL2ClipScale, layer: layer)
        let tau = isFull
            ? Inkling2Math.logScale(position: position, alpha: config.logScalingAlpha, floor: config.logScalingNFloor)
            : 1
        try l2Clip(
            encoder: encoder, vector: workspace.query, vectorOffset: 0,
            scale: qScale.buffer, scaleOffset: Int(qScale.offset),
            headDim: headDim, heads: heads, threshold: config.qkL2ClipThreshold, tau: tau,
            arena: arena
        )

        // K: project into `key`, convolve into `convolvedKey`, L2 clip there.
        // The two buffers are separate because the visit's history advances by
        // the PRE-convolution value, which the convolution would overwrite.
        try gemm(
            encoder: encoder, role: .attnWkDv, layer: layer,
            input: keyInputBuffer, inputOffset: 0,
            output: workspace.key, outputOffset: 0,
            rows: kvHeads * headDim, columns: hidden,
            arena: arena
        )
        try convolve(
            encoder: encoder, state: state, index: 0,
            values: workspace.key, valuesCount: kvHeads * headDim,
            // A folded visit keeps NO normed vector on the host, so the dynamic
            // taps are projected from the device's own copy of it.
            dynamicInput: deviceSource == nil && messageGates == nil ? keyInput : [],
            layer: layer, isFull: isFull, headDim: headDim,
            output: workspace.convolvedKey,
            dynamicInputBuffer: deviceSource == nil && messageGates == nil ? nil : keyInputBuffer,
            dynamicTapsBuffer: deviceSource == nil && messageGates == nil ? nil : workspace.convTaps,
            dynamicInputWidth: hidden,
            deviceHistory: deviceHistories?[safe: 0],
            arena: arena
        )
        // The keys are clipped PLAINLY: the reference multiplies only the
        // queries by `q_l2_clip.scale`, so passing that scale here made K 0.47
        // off while Q was exact.
        try l2ClipPlain(
            encoder: encoder, vector: workspace.convolvedKey,
            headDim: headDim, heads: kvHeads, threshold: config.qkL2ClipThreshold,
            arena: arena
        )

        // V: project into `value`, convolve into `convolvedValue`, norm there.
        try gemm(
            encoder: encoder, role: .attnWvDv, layer: layer,
            input: valueInputBuffer, inputOffset: 0,
            output: workspace.value, outputOffset: 0,
            rows: kvHeads * headDim, columns: hidden,
            arena: arena
        )
        try convolve(
            encoder: encoder, state: state, index: 1,
            values: workspace.value, valuesCount: kvHeads * headDim,
            dynamicInput: deviceSource == nil && messageGates == nil ? valueInput : [],
            layer: layer, isFull: isFull, headDim: headDim,
            output: workspace.convolvedValue,
            dynamicInputBuffer: deviceSource == nil && messageGates == nil ? nil : valueInputBuffer,
            dynamicTapsBuffer: deviceSource == nil && messageGates == nil ? nil : workspace.convTaps,
            dynamicInputWidth: hidden,
            deviceHistory: deviceHistories?[safe: 1],
            arena: arena
        )
        try headNorm(encoder: encoder, vector: workspace.convolvedValue, headDim: headDim, heads: kvHeads, arena: arena)

        // The relative states and the sink logits were the tail's only HOST
        // values. Both are projections of `queryInput`, which was staged before
        // anything here was encoded, and `inkling_l2_clip_scale_f32` is the
        // host's own scale-then-clip-then-`tau` rule -- the query path already
        // uses it -- so the GPU can produce them while the front's buffer is
        // still open. What that leaves the tail is nothing but device memory,
        // which is what makes the two halves one commit (slice 45).
        if computesAttentionStateOnDevice {
            try gemm(
                encoder: encoder, role: .attnWrDu, layer: layer,
                input: queryInputBuffer, inputOffset: 0,
                output: workspace.relativeStates, outputOffset: 0,
                rows: heads * config.dRel, columns: hidden,
                arena: arena
            )
            let rScale = try weights.tensor(.attnRelL2ClipScale, layer: layer)
            try l2Clip(
                encoder: encoder, vector: workspace.relativeStates, vectorOffset: 0,
                scale: rScale.buffer, scaleOffset: Int(rScale.offset),
                headDim: config.dRel, heads: heads,
                threshold: config.relL2ClipThreshold, tau: tau,
                arena: arena
            )
            try gemm(
                encoder: encoder, role: .attnSinkProj, layer: layer,
                input: queryInputBuffer, inputOffset: 0,
                output: workspace.sinkLogits, outputOffset: 0,
                rows: heads, columns: hidden,
                arena: arena
            )
        }

        encoder.endEncoding()
        encoded = true
        let frontCommit = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
        // A folded visit has ONE buffer for both halves, so the front has
        // nothing to wait for: its stage is its own encode, and the tail below
        // bills the commit and the window (which now spans both halves).
        var frontWaitEnded = frontCommit
        if folds || sharedBuffer != nil {
            if let profile {
                profile.record(
                    stage: .attentionFront,
                    wallNanoseconds: frontCommit - stageStart,
                    buffers: Inkling2StageTiming()
                )
                profile.recordFoldedAttentionHalf()
            }
        } else {
            commandBuffer.commit()
            let frontWaitBegan = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
            commandBuffer.waitUntilCompleted()
            frontWaitEnded = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
            if let error = commandBuffer.error { throw error }
            if let profile {
                var billed = Inkling2StageTiming()
                billed.add(
                    Inkling2BufferClock(
                        encodeStart: encodeStart, commit: frontCommit, buffer: commandBuffer
                    ),
                    drainNanoseconds: frontWaitEnded - frontWaitBegan
                )
                profile.record(
                    stage: .attentionFront,
                    wallNanoseconds: frontWaitEnded - stageStart,
                    buffers: billed
                )
            }
        }

        // The host state advances: the convolution histories take the
        // pre-convolution rows, and the position's own K/V joins the cache
        // before the attention is encoded -- the host's `attention` appends at
        // exactly this point, and a row staged before the write would be the
        // previous position's.
        //
        // A FOLDED visit does the row with a blit into the slot the reservation
        // named and leaves the histories for after its single wait: they are
        // read by the NEXT visit, and the workspace buffers they read are
        // untouched by the tail, so nothing needs a round trip to push them.
        // What is left of this stage is the bank's staging -- the one host array
        // the tail still reads -- plus the blit's encode.
        var stateStamp = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
        func bill(_ detail: Inkling2VisitDetail) {
            guard let profile, stateStamp != 0 else { return }
            let now = DispatchTime.now().uptimeNanoseconds
            profile.recordDetail(detail, nanoseconds: now - stateStamp)
            stateStamp = now
        }
        // The pieces below bill themselves, so this only advances the stamp.
        func skip() {
            if stateStamp != 0 { stateStamp = DispatchTime.now().uptimeNanoseconds }
        }

        let relativeBuffer: MTLBuffer
        let sinkBuffer: MTLBuffer
        let bankBuffer: MTLBuffer
        let rows: Int
        var attentionRing: Inkling2FP32Ring?
        var attentionInt8Ring: Inkling2INT8Ring?
        var ringMapping: (slot: Int, slots: Int)?
        let tailBuffer: MTLCommandBuffer
        var tailEncoder: MTLComputeCommandEncoder
        if folds, let reservation {
            bankBuffer = try stagedConstant(
                .attnRelLogitsProj, layer: layer, label: "the relative bank", arena: arena
            )
            bill(.stateStaging)
            // The row this position just convolved goes into the slot the
            // reservation named, before the tail attends over it. FP32 rides a
            // blit; INT8 needs the store's arithmetic, so it is a dispatch into
            // the same command buffer -- which orders it before the attention
            // for the same reason the blit was ordered.
            switch state.storage {
            case .float32:
                guard let ring = state.fp32Ring,
                      let deviceRing = ring.owner as? Inkling2DeviceRingOwner else {
                    throw Inkling2ForwardError.unsupported(
                        "the reserved KV row has no Metal ring to write it into"
                    )
                }
                let rowBytes = kvHeads * headDim * MemoryLayout<Float>.stride
                guard let blit = commandBuffer.makeBlitCommandEncoder() else {
                    throw Inkling2ForwardError.unsupported("could not make a blit encoder")
                }
                blit.copy(
                    from: workspace.convolvedKey, sourceOffset: 0,
                    to: deviceRing.keys, destinationOffset: reservation.slot * rowBytes,
                    size: rowBytes
                )
                blit.copy(
                    from: workspace.convolvedValue, sourceOffset: 0,
                    to: deviceRing.values, destinationOffset: reservation.slot * rowBytes,
                    size: rowBytes
                )
                blit.endEncoding()
                attentionRing = ring
            case .int8:
                guard let ring = state.int8Ring,
                      ring.owner is Inkling2DeviceINT8RingOwner else {
                    throw Inkling2ForwardError.unsupported(
                        "the reserved INT8 KV row has no Metal ring to store it into"
                    )
                }
                guard let storeEncoder = commandBuffer.makeComputeCommandEncoder() else {
                    throw Inkling2ForwardError.unsupported("could not make a compute encoder")
                }
                do {
                    try encodeInt8KVStore(
                        encoder: storeEncoder,
                        convolvedKey: workspace.convolvedKey,
                        convolvedValue: workspace.convolvedValue,
                        ring: ring, slot: reservation.slot, arena: arena
                    )
                } catch {
                    // Metal asserts on a released, unended encoder, so a refusal
                    // in the middle of the store still has to close it.
                    storeEncoder.endEncoding()
                    throw error
                }
                storeEncoder.endEncoding()
                attentionInt8Ring = ring
            }
            relativeBuffer = workspace.relativeStates
            sinkBuffer = workspace.sinkLogits
            rows = reservation.rows
            // The reservation's base is the slot of the OLDEST row AFTER the
            // append, which is what the kernel maps chronological row 0 to; the
            // window it reports starts at the position the append advanced it to.
            ringMapping = (slot: reservation.base, slots: state.ringSlots)
            guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
                throw Inkling2ForwardError.unsupported("could not make a compute encoder")
            }
            tailEncoder = encoder
            tailBuffer = commandBuffer
            bill(.kvAppend)
            profile?.recordStagedShape(
                rows: rows, width: state.rowWidth, storage: state.storage.rawValue
            )
        } else {
            let keyValues = readBack(workspace.key, count: kvHeads * headDim)
            let valueValues = readBack(workspace.value, count: kvHeads * headDim)
            let convolvedKey = readBack(workspace.convolvedKey, count: kvHeads * headDim)
            let convolvedValue = readBack(workspace.convolvedValue, count: kvHeads * headDim)
            bill(.kvReadBack)
            state.pushConvolution(0, value: keyValues)
            state.pushConvolution(1, value: valueValues)
            _ = try state.append(key: convolvedKey, value: convolvedValue)
            bill(.kvAppend)

            // The relative states and the sink logits are small host-side
            // projections; the kernel only needs their results, and computing
            // them on the host keeps this stage's device part to what it is for.
            if computesAttentionStateOnDevice {
                relativeBuffer = workspace.relativeStates
                sinkBuffer = workspace.sinkLogits
            } else {
                let relative = try relativeStates(
                    layer: layer, queryInput: queryInput, position: position, isFull: isFull,
                    profile: profile
                )
                skip()
                relativeBuffer = try staging(workspace.relativeStates, relative)
                let sink = try sinkLogits(layer: layer, queryInput: queryInput, profile: profile)
                skip()
                sinkBuffer = try staging(workspace.sinkLogits, sink)
            }
            bankBuffer = try stagedConstant(
                .attnRelLogitsProj, layer: layer, label: "the relative bank", arena: arena
            )
            bill(.stateStaging)

            // The KV rows this position attends over. A device ring is already
            // in memory the attention binds, so there is nothing to move; a
            // host ring (the A/B's arm, and an `int8` visit with no factory) is
            // copied here first. A ring is bindable when its owner is the Metal
            // set this walk's factory makes; a state that already held rows
            // when the factory was attached (a caller staging its own rows,
            // which is how the stage's own tests fabricate one) keeps its host
            // ring and takes the copy path, so the two forms cannot be
            // confused.
            if state.storage == .float32, !copiesRingsToTheWorkspace {
                let ring = state.fp32Ring.flatMap {
                    $0.owner is Inkling2DeviceRingOwner ? $0 : nil
                }
                attentionRing = ring
                if let ring {
                    rows = state.rowCount
                    // The profile's staged-shape line is what a copy's rate is
                    // read against; a ring moves nothing, so it reports the
                    // shape only.
                    profile?.recordStagedShape(
                        rows: rows, width: state.rowWidth, storage: "float32"
                    )
                } else {
                    rows = try workspace.stage(state, profile: profile)
                }
            } else if state.storage == .int8, !copiesRingsToTheWorkspace {
                let ring = state.int8Ring.flatMap {
                    $0.owner is Inkling2DeviceINT8RingOwner ? $0 : nil
                }
                attentionInt8Ring = ring
                if let ring {
                    rows = state.rowCount
                    profile?.recordStagedShape(
                        rows: rows, width: state.rowWidth, storage: "int8"
                    )
                } else {
                    rows = try workspace.stage(state, profile: profile)
                }
            } else {
                rows = try workspace.stage(state, profile: profile)
            }
            bill(.rowStaging)
            let components = try commandComponents()
            tailBuffer = components.0
            tailEncoder = components.1
        }
        let tailStart = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
        if let profile {
            profile.record(
                stage: .attentionState,
                wallNanoseconds: tailStart - (folds ? frontCommit : frontWaitEnded),
                buffers: Inkling2StageTiming()
            )
        }
        let tailArena = sharedArena ?? scalarArena()
        let clearsTailArena = sharedArena == nil
        // The tail is the half that runs LAST, so a shared buffer is still
        // uncommitted when this scope ends: drop its staging rather than
        // recycle it (see the front half's clear).
        defer { if clearsTailArena { tailArena.clear(recycles: sharedBuffer == nil) } }
        var tailEncoded = false
        defer { if !tailEncoded { tailEncoder.endEncoding() } }

        let ablation = ablatesAttentionTailPiece
        // The front is what WRITES the routing the folded mixture reads, so
        // removing it would let the mixture address a slot from an unwritten
        // buffer -- a plausible expert, not an error. Refuse instead.
        if ablation == .mlpFront, mixture != nil {
            throw Inkling2ForwardError.unsupported(
                "the MLP front cannot be ablated while the mixture rides the same buffer"
            )
        }
        if ablation != .attention {
            try attention(
                encoder: tailEncoder, workspace: workspace, state: state, rows: rows,
                ring: attentionRing, int8Ring: attentionInt8Ring,
                ringMapping: ringMapping,
                position: position, relative: relativeBuffer, bank: bankBuffer,
                sink: sinkBuffer, output: workspace.attentionOutput, arena: tailArena,
                dumpsScores: dumpsAttentionScores
            )
        }

        // The output gate, then the grouped output projection.
        if ablation != .gate {
            try gemm(
                encoder: tailEncoder, role: .attnGate, layer: layer,
                input: queryInputBuffer, inputOffset: 0,
                output: workspace.gate, outputOffset: 0,
                rows: heads * headDim, columns: hidden,
                arena: tailArena
            )
        }
        if ablation != .gateMultiply {
            try gateMultiply(
                encoder: tailEncoder, output: workspace.attentionOutput,
                gate: workspace.gate, count: heads * headDim, arena: tailArena
            )
        }
        if ablation != .output {
            try gemm(
                encoder: tailEncoder, role: .attnWoUd, layer: layer,
                input: workspace.attentionOutput, inputOffset: 0,
                output: workspace.projectionOutput, outputOffset: 0,
                rows: hidden, columns: heads * headDim,
                arena: tailArena
            )
        }
        // The post-attention convolution rides this buffer when the caller asks
        // for it: it reads `projectionOutput` (this buffer's own last write) and
        // writes `workspace.hidden`, which nothing here touches, so the tail
        // pays one commit for both. Its history takes the pre-convolution value,
        // pushed by the caller after the wait; the next reader of that history
        // is the next visit.
        if foldsPostAttentionConvolution, ablation != .convolution {
            try encodePostAttentionConvolution(
                encoder: tailEncoder, state: state, values: workspace.projectionOutput,
                valuesCount: hidden, dynamicInput: [],
                layer: layer, output: workspace.hidden,
                deviceHistory: deviceHistories?[safe: 2], arena: tailArena
            )
        }
        // The MLP front rides the same buffer (slice 46), after the
        // convolution it reads and before the single commit.
        if let mlpFront, ablation != .mlpFront {
            try encodeMLPFront(
                encoder: tailEncoder, layer: layer, inputs: mlpFront,
                workspace: workspace, arena: tailArena,
                clearsResidualOnHost: clearsAccumulatorsOnHost
            )
            profile?.recordFoldedMLPFront()
        } else if let mlpFrontDevice, ablation != .mlpFront {
            try encodeMLPFront(
                encoder: tailEncoder, layer: layer, deviceInputs: mlpFrontDevice,
                workspace: workspace, arena: tailArena,
                clearsResidualOnHost: clearsAccumulatorsOnHost
            )
            profile?.recordFoldedMLPFront()
        }
        // The expert mixture rides it too (slice 48): the front above wrote the
        // routing, and the plan turns that device value into eight slots, so
        // nothing here needs the host to have read the selection.
        if let mixture {
            let bytes = try encodePlannedMixture(
                encoder: tailEncoder, layer: layer, state: state,
                installed: mixture.installed, table: mixture.table,
                addsFoldedResidual: mixture.addsFoldedResidual,
                workspace: workspace,
                deviceHistory: deviceHistories?[safe: 3], arena: tailArena,
                clearsAccumulatorOnHost: clearsAccumulatorsOnHost
            )
            profile?.recordFoldedMixture()
            profile?.recordExperts(count: config.numExpertsPerToken, bytes: bytes)
            if !expertArenas.isEmpty {
                profile?.recordArena(Inkling2ArenaCounters.merged(
                    expertArenas.map { $0.arena.statistics }
                ))
            }
        }

        // Slice 76's price probe for the attention HALF. The fold puts the
        // three Q/K/V projections, both input convolutions, the two
        // attention-state projections, the attention kernel, the gate multiply
        // and the grouped output in ONE command buffer, so `attentionFront`
        // books no device window on the shipped path and `attentionTail`'s
        // window holds all of them at once -- no stage cut can see a piece
        // inside it. A SLOPE can: each repetition re-runs the identical
        // dispatches on the values the graph has already consumed, so nothing
        // downstream reads a repeated result, and the probe asserts bit-identical
        // logits rather than assuming them.
        //
        // Every piece except the gate multiply writes a buffer nothing reads
        // again (the projections' `query`/`key`/`value` are re-written with the
        // same bytes; `convolvedKey`, `relativeStates`, `sinkLogits`,
        // `attentionOutput` and `projectionOutput` likewise, all of them already
        // consumed inside this buffer). The gate multiply is the one in-place
        // row, so its repetition writes scratch.
        //
        // This runs AFTER the folded mixture, so the visit's own output
        // (`workspace.hidden`) is never touched -- which is why the
        // post-attention convolution is NOT in the mask: it writes `hidden`, and
        // repeating it would overwrite the answer the mixture just folded in.
        let halfRepeats = repeatsVisitHalfRegion
        if halfRepeats > 0 {
            let mask = repeatsVisitHalfRegionMask
            let repeatsProjections = mask & 1 != 0
            let repeatsConvolutions = mask & 2 != 0
            let repeatsNorms = mask & 4 != 0
            let repeatsState = mask & 8 != 0
            let repeatsAttention = mask & 16 != 0
            let repeatsOutput = mask & 32 != 0
            let repeatsFloor = mask & 64 != 0
            let scratch = try visitHalfRepeatBuffers()
            let kvWidth = kvHeads * headDim
            let projectionRows = heads * headDim
            // The convolution's dynamic taps are the same expression the real
            // call used: a folded visit projects them from the device's copy of
            // the normed input rather than from a host array it does not have.
            let hasDeviceInput = deviceSource != nil || messageGates != nil
            for _ in 0..<halfRepeats {
                if repeatsProjections {
                    try gemm(
                        encoder: tailEncoder, role: .attnWqDu, layer: layer,
                        input: queryInputBuffer, inputOffset: 0,
                        output: workspace.query, outputOffset: 0,
                        rows: projectionRows, columns: hidden, arena: tailArena
                    )
                    try gemm(
                        encoder: tailEncoder, role: .attnWkDv, layer: layer,
                        input: keyInputBuffer, inputOffset: 0,
                        output: workspace.key, outputOffset: 0,
                        rows: kvWidth, columns: hidden, arena: tailArena
                    )
                    try gemm(
                        encoder: tailEncoder, role: .attnWvDv, layer: layer,
                        input: valueInputBuffer, inputOffset: 0,
                        output: workspace.value, outputOffset: 0,
                        rows: kvWidth, columns: hidden, arena: tailArena
                    )
                }
                if repeatsConvolutions {
                    try convolve(
                        encoder: tailEncoder, state: state, index: 0,
                        values: workspace.key, valuesCount: kvWidth,
                        dynamicInput: hasDeviceInput ? [] : keyInput,
                        layer: layer, isFull: isFull, headDim: headDim,
                        output: workspace.convolvedKey,
                        dynamicInputBuffer: hasDeviceInput ? keyInputBuffer : nil,
                        dynamicTapsBuffer: hasDeviceInput ? workspace.convTaps : nil,
                        dynamicInputWidth: hidden,
                        deviceHistory: deviceHistories?[safe: 0],
                        arena: tailArena
                    )
                    try convolve(
                        encoder: tailEncoder, state: state, index: 1,
                        values: workspace.value, valuesCount: kvWidth,
                        dynamicInput: hasDeviceInput ? [] : valueInput,
                        layer: layer, isFull: isFull, headDim: headDim,
                        output: workspace.convolvedValue,
                        dynamicInputBuffer: hasDeviceInput ? valueInputBuffer : nil,
                        dynamicTapsBuffer: hasDeviceInput ? workspace.convTaps : nil,
                        dynamicInputWidth: hidden,
                        deviceHistory: deviceHistories?[safe: 1],
                        arena: tailArena
                    )
                }
                if repeatsNorms {
                    try l2Clip(
                        encoder: tailEncoder, vector: workspace.query, vectorOffset: 0,
                        scale: qScale.buffer, scaleOffset: Int(qScale.offset),
                        headDim: headDim, heads: heads,
                        threshold: config.qkL2ClipThreshold, tau: tau, arena: tailArena
                    )
                    try l2ClipPlain(
                        encoder: tailEncoder, vector: workspace.convolvedKey,
                        headDim: headDim, heads: kvHeads,
                        threshold: config.qkL2ClipThreshold, arena: tailArena
                    )
                    try headNorm(
                        encoder: tailEncoder, vector: workspace.convolvedValue,
                        headDim: headDim, heads: kvHeads, arena: tailArena
                    )
                }
                if repeatsState {
                    try gemm(
                        encoder: tailEncoder, role: .attnWrDu, layer: layer,
                        input: queryInputBuffer, inputOffset: 0,
                        output: workspace.relativeStates, outputOffset: 0,
                        rows: heads * config.dRel, columns: hidden, arena: tailArena
                    )
                    let rScale = try weights.tensor(.attnRelL2ClipScale, layer: layer)
                    try l2Clip(
                        encoder: tailEncoder, vector: workspace.relativeStates, vectorOffset: 0,
                        scale: rScale.buffer, scaleOffset: Int(rScale.offset),
                        headDim: config.dRel, heads: heads,
                        threshold: config.relL2ClipThreshold, tau: tau, arena: tailArena
                    )
                    try gemm(
                        encoder: tailEncoder, role: .attnSinkProj, layer: layer,
                        input: queryInputBuffer, inputOffset: 0,
                        output: workspace.sinkLogits, outputOffset: 0,
                        rows: heads, columns: hidden, arena: tailArena
                    )
                }
                if repeatsAttention {
                    try attention(
                        encoder: tailEncoder, workspace: workspace, state: state,
                        rows: rows, ring: attentionRing, int8Ring: attentionInt8Ring,
                        ringMapping: ringMapping,
                        position: position, relative: relativeBuffer,
                        bank: bankBuffer, sink: sinkBuffer,
                        output: workspace.attentionOutput, arena: tailArena
                    )
                }
                if repeatsOutput {
                    try gemm(
                        encoder: tailEncoder, role: .attnGate, layer: layer,
                        input: queryInputBuffer, inputOffset: 0,
                        output: workspace.gate, outputOffset: 0,
                        rows: projectionRows, columns: hidden, arena: tailArena
                    )
                    try gateMultiply(
                        encoder: tailEncoder, output: scratch, gate: workspace.gate,
                        count: projectionRows, arena: tailArena
                    )
                    try gemm(
                        encoder: tailEncoder, role: .attnWoUd, layer: layer,
                        input: workspace.attentionOutput, inputOffset: 0,
                        output: workspace.projectionOutput, outputOffset: 0,
                        rows: hidden, columns: projectionRows, arena: tailArena
                    )
                }
                if repeatsFloor {
                    // Twelve DEPENDENT trivial dispatches, the same unit slice
                    // 74's chunk price and slice 75's gate floor both used, so
                    // the three floors are one measurement taken three times.
                    for _ in 0..<12 {
                        try vectorAdd(
                            encoder: tailEncoder, a: scratch, b: scratch,
                            output: scratch, count: hidden, arena: tailArena
                        )
                    }
                }
            }
        }

        // Slice 55's measurement seam: K trivial dispatches in this visit's own
        // buffer, between the last real dispatch and the close. `gate` is
        // scratch the gate multiply already consumed, so writing four of its
        // values here cannot change the answer.
        for _ in 0..<injectedDispatchRepeats {
            try vectorAdd(
                encoder: tailEncoder, a: workspace.attentionOutput,
                b: workspace.gate, output: workspace.gate, count: 4, arena: tailArena
            )
        }

        tailEncoder.endEncoding()
        tailEncoded = true
        let tailCommit = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
        // A shared buffer belongs to the position loop, which commits and waits
        // once for every visit it holds.
        let commitsHere = sharedBuffer == nil
        var tailWaitBegan = tailCommit
        var tailWaitEnded = tailCommit
        if commitsHere {
            tailBuffer.commit()
            tailWaitBegan = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
            tailBuffer.waitUntilCompleted()
            tailWaitEnded = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
            if let error = tailBuffer.error { throw error }
        }
        // The row is encoded (and, when this half owns the buffer, committed),
        // so the booking is real from here on.
        keptReservation = true
        if let profile, commitsHere {
            var billed = Inkling2StageTiming()
            billed.add(
                Inkling2BufferClock(encodeStart: tailStart, commit: tailCommit, buffer: tailBuffer),
                drainNanoseconds: tailWaitEnded - tailWaitBegan
            )
            profile.record(
                stage: .attentionTail,
                wallNanoseconds: tailWaitEnded - tailStart,
                buffers: billed
            )
        }
        // The position loop owns the histories and the output: it blits each
        // history's pre-convolution value into its mirror in this same buffer,
        // and it reads the running hidden once, at the end of the position.
        guard returnsHostOutput else { return [] }
        if folds {
            // The histories the fold deferred. The workspace still holds this
            // position's pre-convolution projections -- the tail never wrote
            // them -- so the read-backs happen here instead of in a round trip
            // before the tail, and the next visit's convolutions see the rows it
            // expects.
            state.pushConvolution(0, value: readBack(workspace.key, count: kvHeads * headDim))
            state.pushConvolution(1, value: readBack(workspace.value, count: kvHeads * headDim))
        }
        if foldsPostAttentionConvolution {
            state.pushConvolution(2, value: readBack(workspace.projectionOutput, count: hidden))
        }
        if mixture != nil {
            // The mixture's own history is the accumulator BEFORE its
            // convolution -- the same value the two-commit path pushes -- and the
            // visit's output is the folded residual the last dispatch wrote.
            state.pushConvolution(3, value: readBack(workspace.residualAccumulator, count: hidden))
            return readBack(workspace.hidden, count: hidden)
        }
        return readBack(workspace.projectionOutput, count: hidden)
    }

    /// The attention half's input rule with a device-fed stack (slice 49): the
    /// block read, the four cross-pass message reads, the three controller
    /// gates and the three input norms, in the host's own order.
    ///
    /// It writes exactly what the host's `runVisit` writes -- `attnReads` (the
    /// gates' `current` rows, then the gates in place), `attnMessages`, and the
    /// three buffers the projections bind -- so the rest of the visit is the
    /// same code on the same buffers.
    func encodeAttentionInputs(
        encoder: MTLComputeCommandEncoder,
        layer: Int, isFull: Bool,
        source: Inkling2AttentionInputDeviceSource,
        workspace: Inkling2DeviceWorkspace,
        arena: Inkling2ScalarArena,
        // Where the three normed rows go, in bytes, and which buffers hold
        // them. A chunk driver's slot `p` is row `p` of ONE buffer, so a whole
        // visit addresses eight rows of one buffer instead of one row of eight
        // (slice 69). Nil keeps the workspace's own three buffers.
        slotBase: Int = 0,
        slotOutputs: [MTLBuffer]? = nil
    ) throws {
        let hidden = config.hiddenSize
        let rowBytes = hidden * MemoryLayout<Float>.stride
        try encodeAttentionReads(
            encoder: encoder, source: source, workspace: workspace, arena: arena
        )
        if let messages = source.messages {
            try encodeAttentionGates(
                encoder: encoder, layer: layer, isFull: isFull,
                messages: messages, workspace: workspace, arena: arena,
                stagesPrivately: true, slotBase: slotBase,
                slotOutputs: slotOutputs
            )
            return
        }
        // No messages: the host's other branch -- three norms of the three read
        // rows, into the three buffers the projections read.
        let roles: [Inkling2TensorRole] = isFull
            ? [.qInputNorm, .kInputNorm, .vInputNorm]
            : [.attnNorm, .attnNorm, .attnNorm]
        let outputs = slotOutputs
            ?? [workspace.queryInput, workspace.keyInput, workspace.valueInput]
        for index in 0..<3 {
            let gain = try weights.tensor(roles[index], layer: layer)
            try rmsNorm(
                encoder: encoder,
                input: workspace.attnReads, inputOffset: index * rowBytes,
                gain: gain.buffer, gainOffset: Int(gain.offset),
                output: outputs[index], outputOffset: slotBase,
                width: hidden, arena: arena
            )
        }
    }

    /// Quantizes one position's convolved K/V rows into an INT8 ring's slot, on
    /// the device (slice 79).
    ///
    /// The FP32 folded path fills a reserved slot with a blit. An INT8 ring
    /// cannot take that blit: the row leaving the convolution is FP32 and the
    /// ring holds a signed byte plus a per-head factor, and reading the row back
    /// to the host to quantize it would cost the copy the ring exists to remove.
    /// The dispatch is encoded into the same command buffer between the
    /// convolution and the attention, so the slot is filled and read in one
    /// submission -- the same ordering the blit relied on.
    ///
    /// One threadgroup a KV head, both directions: `threadgroup_reduce_max` is a
    /// broadcast, so the factor each lane divides by is the row's own and no
    /// lane re-reads the row. The rule is `Inkling2KVQuantization` exactly --
    /// `max(abs(x), 1e-7) / 127`, half away from zero, clamped to +/-127, the
    /// factor as FP16 -- because the host graph's stored bytes and the device's
    /// must be the same bytes for a resumed prefix to dequantize identically.
    func encodeInt8KVStore(
        encoder: MTLComputeCommandEncoder,
        convolvedKey: MTLBuffer,
        convolvedValue: MTLBuffer,
        keyOffset: Int = 0,
        valueOffset: Int = 0,
        ring: Inkling2INT8Ring,
        slot: Int,
        arena: Inkling2ScalarArena
    ) throws {
        guard let deviceRing = ring.owner as? Inkling2DeviceINT8RingOwner else {
            throw Inkling2ForwardError.unsupported(
                "this INT8 KV ring is not backed by Metal buffers, so a row cannot be "
                    + "quantized into it"
            )
        }
        guard ring.heads > 0, ring.width >= ring.heads else {
            throw Inkling2ForwardError.unsupported(
                "an INT8 KV ring of \(ring.width) columns over \(ring.heads) heads has no "
                    + "head to quantize"
            )
        }
        let headDim = ring.width / ring.heads
        let width = min(1024, max(32, ((headDim + 31) / 32) * 32))
        encoder.setComputePipelineState(try pipeline("inkling_kv_store_int8_f32"))
        encoder.setBuffer(convolvedKey, offset: keyOffset, index: 0)
        encoder.setBuffer(convolvedValue, offset: valueOffset, index: 1)
        encoder.setBuffer(deviceRing.keys, offset: 0, index: 2)
        encoder.setBuffer(deviceRing.values, offset: 0, index: 3)
        encoder.setBuffer(deviceRing.keyScales, offset: 0, index: 4)
        encoder.setBuffer(deviceRing.valueScales, offset: 0, index: 5)
        arena.bind(UInt32(ring.width), to: encoder, index: 6)
        arena.bind(UInt32(ring.heads), to: encoder, index: 7)
        arena.bind(UInt32(slot), to: encoder, index: 8)
        // 32 floats of reduction scratch covers every width up to 1,024 lanes,
        // which is the same ceiling the attention's own staging uses.
        encoder.setThreadgroupMemoryLength(32 * MemoryLayout<Float>.stride, index: 0)
        Self.bumpDispatch()
        encoder.dispatchThreadgroups(
            MTLSize(width: ring.heads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1)
        )
    }

    /// The attention kernel over one visit's KV rows, in whatever form the
    /// visit's cache holds them.
    ///
    /// `ring` is the visit's own FP32 ring when the walk writes rows straight
    /// into memory the kernel can bind. The kernel then maps chronological row
    /// `i` to slot `(ringSlot + i) % ringSlots` and reads the ring; without one
    /// the rows come from the workspace's chronological staging copy (the A/B's
    /// arm, `int8` without a ring, and every test that dispatches the kernel
    /// directly). `int8Ring` is the same binding in the quantized storage.
    ///
    /// `ringMapping` overrides the mapping the STATE reports. A folded visit's
    /// reservation has already advanced the state, so the two agree today --
    /// the override is passed anyway so the mapping travels with the row the
    /// store filled, and a future booking that no longer mutates the state
    /// cannot silently leave the kernel reading a window one row behind.
    func attention(
        encoder: MTLComputeCommandEncoder,
        workspace: Inkling2DeviceWorkspace,
        state: Inkling2VisitState,
        rows: Int,
        ring: Inkling2FP32Ring? = nil,
        // The `int8` twin of `ring` (slice 79). A visit holds one storage form,
        // so at most one of the two is ever set; both are optional so a caller
        // that stages takes neither.
        int8Ring: Inkling2INT8Ring? = nil,
        ringMapping: (slot: Int, slots: Int)? = nil,
        position: Int,
        relative: MTLBuffer,
        bank: MTLBuffer,
        sink: MTLBuffer,
        output: MTLBuffer,
        arena: Inkling2ScalarArena,
        dumpsScores: Bool = false,
        // A chunk driver's slot `p` for the two rails it batches (slice 74):
        // the relative states and the sink logits become rows of block-sized
        // buffers instead of each position's own.
        relativeOffset: Int = 0,
        sinkOffset: Int = 0,
        // A chunk driver's slot `p`: the query is row `p` of one buffer and the
        // output row it writes is the same slot. `windowStart` is per position
        // there, because eight positions append to one ring inside one visit.
        queryOffset: Int = 0,
        outputOffset: Int = 0,
        windowStartOverride: Int? = nil,
        // A chunk driver's query slots. Nil keeps the workspace's own row.
        queryBuffer: MTLBuffer? = nil
    ) throws {
        let isFull = state.isFullAttention
        let heads = isFull ? config.numAttentionHeads : config.swaNumAttentionHeads
        let kvHeads = isFull ? config.numKeyValueHeads : config.swaNumKeyValueHeads
        let headDim = isFull ? config.headDim : config.swaHeadDim
        let kvWidth = kvHeads * headDim
        // The staging buffers were laid out for one storage form, and the two
        // are not interchangeable: a byte row read as floats is a plausible
        // number, not a fault. Refuse instead.
        guard workspace.stagedStorage == state.storage else {
            throw Inkling2ForwardError.unsupported(
                "the workspace stages \(workspace.stagedStorage.rawValue) KV rows but this visit "
                    + "holds \(state.storage.rawValue)"
            )
        }
        // The rows are split across threadgroups rather than walked serially in
        // one: one threadgroup per (head, split), then a combine pass. The
        // single-threadgroup kernels (`inkling_attention_f32` and its INT8
        // twin) stay in the shader as the reference this path is checked
        // against, and their per-head form is what the split was measured
        // against -- 24 threadgroups of 32 lanes, a reduction and three
        // barriers per row.
        let plan = Inkling2AttentionSplit.plan(rowCount: rows)
        // The staging ceiling, for the form that actually runs. The per-head form
        // stages one row per chunk row and the grouped form three, so the ceiling
        // is asked per form rather than once: a run past the device's 32,768 bytes
        // is a validation failure at encode time, and a checkpoint whose window is
        // long enough to reach it deserves a sentence instead.
        guard plan.chunk <= Inkling2AttentionSplit.maximumChunk else {
            throw Inkling2ForwardError.unsupported(
                "this visit attends over \(rows) row(s), which the split kernel stages as chunks "
                    + "of \(plan.chunk) -- past the \(Inkling2AttentionSplit.maximumChunk)-row "
                    + "threadgroup-memory ceiling"
            )
        }
        // The grouped form stages one row per (query head in the group), so its
        // threadgroup-memory budget is a THIRD of the per-head form's. The chunk
        // is chosen before the grouping is, so the ceiling is asked here: a
        // `chunk` the grouped split cannot stage falls back to the per-head
        // kernel, which always fits, rather than dispatching past the device's
        // 32,768 bytes (which overflows from chunk 2,721 and is a long-context
        // configuration, not an impossible one).
        let groups = heads / kvHeads
        let groupWidth = 3
        let groupedFits =
            plan.chunk <= Inkling2AttentionSplit.maximumChunk(stagedRowsPerChunk: groupWidth)
        let grouped = groupsAttentionHeads && groups == groupWidth && groupedFits
        let values: [UInt32] = [
            UInt32(heads), UInt32(heads / kvHeads), UInt32(headDim), UInt32(kvWidth),
            UInt32(rows), UInt32(windowStartOverride ?? state.windowStart), UInt32(position),
            UInt32(config.dRel), UInt32(isFull ? config.relExtent : config.slidingWindowSize),
            UInt32(plan.chunk), UInt32(plan.splits)
        ]
        // The grid and the threadgroup's staging, which the grouped form moves:
        // one threadgroup per (KV head, split) instead of per (query head, split).
        var gridHeads = heads
        var threadgroupFloats = 32 + plan.chunk
        // The split's threadgroup width. `threadgroup_reduce_sum3` -- the
        // grouped FP32 kernel's three-sum reduction -- stages THREE floats a
        // warp in the same 32-float region as the single-value helper, so the
        // grouped form is correct only while this is at most ten warps (320
        // lanes): past that it runs into `scores = shared + 32` and silently
        // corrupts the softmax denominator. One warp is dispatched today, and a
        // wider one is refused below rather than clamped -- a clamp would
        // change which lanes reduce, not just how many exist.
        let splitLanes = 32
        switch state.storage {
        case .float32:
            // The grouped form scores all three query heads that share a KV head
            // from ONE pass over that head's key and value rows, so the visit
            // reads 8.4 MB of window instead of 25.2. It is the published
            // grouping only: a group it did not score would leave a stale
            // partial, so any other ratio takes the per-head kernel.
            encoder.setComputePipelineState(
                try pipeline(
                    Inkling2MetalForward.floatSplitKernelName(
                        grouped: grouped, fourRow: fourRowAttentionPasses,
                        laneBias: lanesAttentionBias
                    )
                )
            )
            // A ring is bound where the host wrote it; a staged buffer is the
            // chronological copy and needs no mapping (capacity 0 means "row i
            // is row i", which is also what an un-updated caller gets).
            let deviceRing = ring?.owner as? Inkling2DeviceRingOwner
            guard ring == nil || deviceRing != nil else {
                throw Inkling2ForwardError.unsupported(
                    "this FP32 KV ring is not backed by Metal buffers, so the attention cannot bind it"
                )
            }
            encoder.setBuffer(queryBuffer ?? workspace.query, offset: queryOffset, index: 0)
            encoder.setBuffer(deviceRing?.keys ?? workspace.stagedKeys, offset: 0, index: 1)
            encoder.setBuffer(deviceRing?.values ?? workspace.stagedValues, offset: 0, index: 2)
            encoder.setBuffer(relative, offset: relativeOffset, index: 3)
            encoder.setBuffer(bank, offset: 0, index: 4)
            encoder.setBuffer(sink, offset: sinkOffset, index: 5)
            encoder.setBuffer(workspace.attentionPartials, offset: 0, index: 6)
            for (index, value) in values.enumerated() {
                arena.bind(value, to: encoder, index: 7 + index)
            }
            // An optional score dump, into the CALLER's workspace buffer: the host
            // captures `scores_head0`, and comparing them is what separates the bias
            // from the softmax from the value fold. It has to outlive this call for
            // the caller to read it, so it cannot be the arena's. Each split writes
            // its own row range, so head 0's slots are filled exactly once.
            let ringSlot = UInt32(ring == nil ? 0 : (ringMapping?.slot ?? state.ringSlot))
            let ringSlots = UInt32(ring == nil ? 0 : (ringMapping?.slots ?? state.ringSlots))
            if grouped {
                // The grouped kernel's tail bindings shift by one: its KV head
                // count comes first, and the ring moves to 21/22.
                arena.bind(UInt32(kvHeads), to: encoder, index: 18)
                encoder.setBuffer(workspace.scoreDump, offset: 0, index: 19)
                arena.bind(dumpsScores, to: encoder, index: 20)
                arena.bind(ringSlot, to: encoder, index: 21)
                arena.bind(ringSlots, to: encoder, index: 22)
                gridHeads = kvHeads
                threadgroupFloats = 32 + 3 * plan.chunk
                guard 3 * ((splitLanes + 31) / 32) <= 32 else {
                    throw Inkling2ForwardError.unsupported(
                        "the grouped attention split dispatches \(splitLanes) lanes, past "
                            + "the 320 its three-sum reduction can stage"
                    )
                }
            } else {
                encoder.setBuffer(workspace.scoreDump, offset: 0, index: 18)
                arena.bind(dumpsScores, to: encoder, index: 19)
                arena.bind(ringSlot, to: encoder, index: 20)
                arena.bind(ringSlots, to: encoder, index: 21)
            }
        case .int8:
            // A ring is bound where the store put it; a staged buffer is the
            // chronological copy. The ring form is the quad-lanes kernel -- the
            // FP32 shipped form's twin -- because the older `split_int8` has no
            // four-row pass and gives every lane the same sequential bias
            // chain, so binding a ring to it would trade the staging copy for a
            // slower schedule (slice 78).
            let deviceRing = int8Ring?.owner as? Inkling2DeviceINT8RingOwner
            guard int8Ring == nil || deviceRing != nil else {
                throw Inkling2ForwardError.unsupported(
                    "this INT8 KV ring is not backed by Metal buffers, so the attention "
                        + "cannot bind it"
                )
            }
            let ringSlot = UInt32(int8Ring == nil ? 0 : (ringMapping?.slot ?? state.ringSlot))
            let ringSlots = UInt32(
                int8Ring == nil ? 0 : (ringMapping?.slots ?? state.ringSlots)
            )
            if let deviceRing {
                encoder.setComputePipelineState(
                    try pipeline("inkling_attention_split_quad_lanes_int8_f32")
                )
                encoder.setBuffer(queryBuffer ?? workspace.query, offset: queryOffset, index: 0)
                encoder.setBuffer(deviceRing.keys, offset: 0, index: 1)
                encoder.setBuffer(deviceRing.values, offset: 0, index: 2)
                encoder.setBuffer(deviceRing.keyScales, offset: 0, index: 3)
                encoder.setBuffer(deviceRing.valueScales, offset: 0, index: 4)
                encoder.setBuffer(relative, offset: relativeOffset, index: 5)
                encoder.setBuffer(bank, offset: 0, index: 6)
                encoder.setBuffer(sink, offset: sinkOffset, index: 7)
                encoder.setBuffer(workspace.attentionPartials, offset: 0, index: 8)
                for (index, value) in values.enumerated() {
                    arena.bind(value, to: encoder, index: 9 + index)
                }
                encoder.setBuffer(workspace.scoreDump, offset: 0, index: 20)
                arena.bind(dumpsScores, to: encoder, index: 21)
                arena.bind(ringSlot, to: encoder, index: 22)
                arena.bind(ringSlots, to: encoder, index: 23)
            } else {
                encoder.setComputePipelineState(try pipeline("inkling_attention_split_int8_f32"))
                encoder.setBuffer(queryBuffer ?? workspace.query, offset: queryOffset, index: 0)
                encoder.setBuffer(workspace.stagedKeys, offset: 0, index: 1)
                encoder.setBuffer(workspace.stagedValues, offset: 0, index: 2)
                encoder.setBuffer(workspace.stagedKeyScales, offset: 0, index: 3)
                encoder.setBuffer(workspace.stagedValueScales, offset: 0, index: 4)
                encoder.setBuffer(relative, offset: relativeOffset, index: 5)
                encoder.setBuffer(bank, offset: 0, index: 6)
                encoder.setBuffer(sink, offset: sinkOffset, index: 7)
                encoder.setBuffer(workspace.attentionPartials, offset: 0, index: 8)
                for (index, value) in values.enumerated() {
                    arena.bind(value, to: encoder, index: 9 + index)
                }
                encoder.setBuffer(workspace.scoreDump, offset: 0, index: 20)
                arena.bind(dumpsScores, to: encoder, index: 21)
            }
        }
        // A split stages only its own chunk, so this is 1.2 KB at the widest
        // arm instead of the whole row count -- which is what let the shipped
        // form's 8,160-row threadgroup-memory ceiling disappear.
        //
        // Rounded up to a 16-byte multiple, which is what the device requires.
        // The staging is `32 + chunk` floats (or `32 + 3 * chunk` grouped), so it
        // is only a multiple of four floats at some chunk sizes: a one-row visit
        // stages 33 floats = 132 B, which the driver runs and `MTL_DEBUG_LAYER`
        // rejects by name. The kernel addresses its arrays from the front and
        // leaves the tail unused, so the rounding costs nothing but the padding
        // (slice 80 found this; it is the same class as the Engram gate's
        // partials being sized at `lanes / 32` floats).
        //
        // The WIDTH is inside the budget by construction: `grouped` is refused
        // when the chunk is longer than the grouped split can stage, so this is
        // at most 32,768 B for either form.
        let stagedBytes = threadgroupFloats * MemoryLayout<Float>.stride
        encoder.setThreadgroupMemoryLength((stagedBytes + 15) / 16 * 16, index: 0)
        Self.bumpDispatch()
        encoder.dispatchThreadgroups(
            MTLSize(width: gridHeads * plan.splits, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: splitLanes, height: 1, depth: 1)
        )
        // The combine runs in the same encoder: compute dispatches on one
        // encoder execute in order, so it reads the splits this encoder just
        // wrote.
        encoder.setComputePipelineState(try pipeline("inkling_attention_split_combine_f32"))
        encoder.setBuffer(workspace.attentionPartials, offset: 0, index: 0)
        encoder.setBuffer(output, offset: outputOffset, index: 1)
        arena.bind(UInt32(heads), to: encoder, index: 2)
        arena.bind(UInt32(headDim), to: encoder, index: 3)
        arena.bind(UInt32(plan.splits), to: encoder, index: 4)
        Self.bumpDispatch()
        encoder.dispatchThreadgroups(
            MTLSize(width: heads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
    }

    // MARK: The attention's input rule, on the device

    /// The three cross-pass messages a message-carrying visit gates its
    /// attention inputs with (slice 47), in q/k/v order.
    ///
    /// A gate is host arithmetic the GPU cannot overlap with anything, and it is
    /// the largest host stage left in a visit: two unweighted RMS norms, a
    /// rank-64 projection, two full-width projections and the rule itself, three
    /// times over -- measured at 35.04 us a gate, 2.7 ms of a position. The
    /// device form is two dispatches a gate: one per RMS-norm ephemeral (the host
    /// materializes a 2*width joined buffer, the kernel normalizes inline) and
    /// the same BF16 matrices already read for the dense stages.
    public struct Inkling2AttentionGateInputs {
        /// The three messages, one per projection. The host only builds them on
        /// a core layer's later passes, so a visit without them keeps the host
        /// rule entirely.
        public let messages: [[Float]]

        public init(messages: [[Float]]) {
            self.messages = messages
        }
    }

    /// Where a position's visits get the values a per-visit walk kept on the
    /// host (slice 49).
    ///
    /// Nil on every per-visit path, which keeps that path's code exactly as it
    /// was measured. When it is set, the attention half reads the residual
    /// stack and the visit's own input from DEVICE buffers and encodes the
    /// block read and the input norms itself -- the two pieces that had to run
    /// on the host only because the host held the stack.
    public struct Inkling2AttentionInputDeviceSource {
        /// The residual stack, `stackRows` rows of `hidden`, oldest first.
        public let stack: MTLBuffer
        public let stackRows: Int
        /// The visit's input vector: the block read's partial row.
        public let partial: MTLBuffer
        /// The packed `attn_res` query rows (one per query). Unread when
        /// `queryCount` is 0.
        public let queries: MTLBuffer
        /// Queries the read covers: 3 on a full layer, 1 on a sliding one, and
        /// **0** for the identity case (layer 0), where the caller has already
        /// written the three read rows -- the host's `hidden` used three times.
        public let queryCount: Int
        /// The three controller messages, when this visit carries them as HOST
        /// arrays: the per-visit path's form, where the caller built them.
        public let messages: [[Float]]?

        public init(
            stack: MTLBuffer, stackRows: Int, partial: MTLBuffer,
            queries: MTLBuffer, queryCount: Int, messages: [[Float]]?
        ) {
            self.stack = stack
            self.stackRows = stackRows
            self.partial = partial
            self.queries = queries
            self.queryCount = queryCount
            self.messages = messages
        }
    }

    /// The MLP front's inputs when the position loop feeds them (slice 49): the
    /// residual's seed and the block-attention stack are device buffers. The
    /// message stays a host array for the reason the attention source gives.
    public struct Inkling2MLPFrontDeviceInputs {
        /// The visit's INPUT vector. A boundary visit has already appended it
        /// to the stack, so `stackRows` counts it and `appendsSeed` says so.
        public let seed: MTLBuffer
        public let stack: MTLBuffer
        public let stackRows: Int
        public let appendsSeed: Bool
        public let message: [Float]?

        public init(
            seed: MTLBuffer, stack: MTLBuffer, stackRows: Int,
            appendsSeed: Bool, message: [Float]?
        ) {
            self.seed = seed
            self.stack = stack
            self.stackRows = stackRows
            self.appendsSeed = appendsSeed
            self.message = message
        }
    }

    /// One history's device mirror: the buffer, the row its OLDEST retained
    /// entry sits in, and how many rows it holds.
    ///
    /// The rotation is the host's `removeFirst` written as an index: the write
    /// row is `next % depth` (the oldest, overwritten in place) and the read
    /// base is `next - count`, so the rows are the same taps in the same order
    /// with one blit a push instead of a shift-down.
    public struct Inkling2DeviceHistoryBinding {
        public let buffer: MTLBuffer
        /// The mirror's OLDEST retained row. The mirror is a ring of `depth`
        /// rows, so a chronological row `i` of `rows` sits at
        /// `(baseRow + i) % depth`.
        public let baseRow: Int
        public let rows: Int
        /// Ring rows in the mirror. Zero means "linear": the buffer holds
        /// `rows` consecutive rows and the base is not wrapped.
        public let depth: Int

        public init(buffer: MTLBuffer, baseRow: Int, rows: Int, depth: Int) {
            self.buffer = buffer
            self.baseRow = baseRow
            self.rows = rows
            self.depth = depth
        }
    }

    /// Encodes one position's visits into ONE command buffer, with the
    /// cross-visit state on the device.
    ///
    /// Off restores the per-visit walk exactly -- every visit its own commit and
    /// its own wait -- which is the arm the fold is measured against. It
    /// requires the folded visit (slices 45-48); `runPosition` refuses rather
    /// than run a half-folded position.
    public var foldsPositionSchedule = true

    /// Whether this executor can run a whole position's schedule: every layer
    /// the schedule visits needs a COMPLETE fixed-map arena, because the loop
    /// addresses each routed expert through it.
    ///
    /// False is not an error -- the per-visit walk runs instead and produces the
    /// same numbers -- but it is a fact the caller should see, because a model
    /// that silently fell back would look like a slice that did not pay.
    public func canRunPositionSchedule() throws -> Bool {
        guard foldsPositionSchedule else { return false }
        var layers: Set<Int> = []
        for step in try host.schedule() {
            guard case .visit(let layer, _) = step.kind else { continue }
            layers.insert(layer)
        }
        for layer in layers.sorted() where try mixtureTable(layer: layer) == nil {
            return false
        }
        return true
    }

    /// Commits and reads back after EVERY visit of a position, which is how a
    /// parity case sees the loop's visit-by-visit output without a second graph.
    ///
    /// Off in every production path: it restores exactly the per-visit wait the
    /// loop exists to remove, and it is the A/B arm that separates "the state
    /// moved to the device" from "the position commits once".
    public var positionCommitEveryVisit = false

    /// The visit outputs `positionCommitEveryVisit` read back, by visit index.
    public private(set) var positionVisitOutputs: [Int: [Float]] = [:]

    /// The position loop's cross-visit state, built on first use: it is sized by
    /// the config and the visit count, neither of which changes after load.
    private var positionStateStorage: Inkling2DevicePositionState?

    func positionDeviceState() throws -> Inkling2DevicePositionState {
        if let positionStateStorage { return positionStateStorage }
        let state = try Inkling2DevicePositionState(
            device: device, config: config, visitCount: host.states.count
        )
        positionStateStorage = state
        return state
    }

    /// A layer's packed `attn_res` query rows as one staged buffer, cached: the
    /// read for visit `layer` takes the table of `layer - 1`, exactly as the
    /// host's `runVisit` asks for it.
    private var attentionQueryTables: [Int: MTLBuffer] = [:]

    func attentionQueryTable(layer: Int) throws -> MTLBuffer {
        if let cached = attentionQueryTables[layer] { return cached }
        let packed = try hostMatrix(.attnResAttnQuery, layer: layer - 1)
        // A sliding layer's table is ONE row and the host gives that row to all
        // three inputs, so the staged table repeats it: the read then runs ONCE
        // into the three rows instead of three times (slice 49 measured the
        // extra dispatches at ~8 us each).
        let values = config.isLocalLayer(layer) ? packed + packed + packed : packed
        guard let buffer = device.makeBuffer(
            length: values.count * MemoryLayout<Float>.stride, options: .storageModeShared
        ) else {
            throw Inkling2ForwardError.unsupported("could not stage the attention queries")
        }
        _ = try staging(buffer, values)
        attentionQueryTables[layer] = buffer
        return buffer
    }

    /// The final output read's query, staged once.
    private var outputQueryTable: MTLBuffer?

    func outputQuery() throws -> MTLBuffer {
        if let outputQueryTable { return outputQueryTable }
        let values = try hostMatrix(.attnResOutputQuery, layer: nil)
        guard let buffer = device.makeBuffer(
            length: values.count * MemoryLayout<Float>.stride, options: .storageModeShared
        ) else {
            throw Inkling2ForwardError.unsupported("could not stage the output query")
        }
        _ = try staging(buffer, values)
        outputQueryTable = buffer
        return buffer
    }

    /// The three block reads, which fill `workspace.attnReads` with the rows the
    /// gates and the norms consume.
    ///
    /// Split out of `encodeAttentionInputs` (slice 74) so a chunk driver can run
    /// the reads per position and the gates for the whole block: the reads are
    /// per position whatever the driver does (each position's read is its own
    /// residual stack), while the gates are three projections of a block-sized
    /// joined input.
    func encodeAttentionReads(
        encoder: MTLComputeCommandEncoder,
        source: Inkling2AttentionInputDeviceSource,
        workspace: Inkling2DeviceWorkspace,
        arena: Inkling2ScalarArena
    ) throws {
        let rowBytes = config.hiddenSize * MemoryLayout<Float>.stride
        if source.queryCount >= 3 {
            try blockRead(
                encoder: encoder, stack: source.stack, stackRows: source.stackRows,
                partial: source.partial, partialOffset: 0,
                queries: source.queries, queryCount: source.queryCount,
                output: workspace.attnReads, outputOffset: 0, arena: arena
            )
        } else if source.queryCount == 1 {
            // A sliding layer runs ONE read and the host gives the same vector
            // to all three inputs (`qRead = kRead = vRead = hidden`), so the
            // gates and the norms read three rows that are the same read. One
            // query in the packed table is one row, so the dispatch runs three
            // times into the three rows -- a copy would have to be a blit, and
            // a compute encoder cannot hold one.
            for index in 0..<3 {
                try blockRead(
                    encoder: encoder, stack: source.stack, stackRows: source.stackRows,
                    partial: source.partial, partialOffset: 0,
                    queries: source.queries, queryCount: 1,
                    output: workspace.attnReads, outputOffset: index * rowBytes, arena: arena
                )
            }
        }
    }

    /// The three controller gates for a whole BLOCK of positions: the shape
    /// slice 74 measured a chunk position spending 20.5% of its time in.
    ///
    /// The per-position form is nine dispatches a position and they are all
    /// small: `gateVector` runs `rank` threadgroups of 64 lanes (4,096 threads
    /// on a part that wants a hundred times that), the apply runs 2,304 threads
    /// and reads its two BF16 matrices with a 128-byte stride, and both re-read
    /// the same weights once per position. Given a block, each of those becomes
    /// one dispatch over a slot axis:
    ///
    ///   1. two UNWEIGHTED norms a gate a position (`noGainNorm`) into
    ///      `joined[gate][position] = [norm(current) | norm(message)]`, which is
    ///      the row `controllers.<gate>.down_weight` was trained against -- the
    ///      per-position kernel recomputes both inside every one of its
    ///      threadgroups, so this step is also where that redundancy goes;
    ///   2. one weight-stationary dispatch each for down, forget and gain
    ///      (`bf16_gemv_rows8`), so a block reads the weights ONCE;
    ///   3. per position the elementwise apply and the input norm, which are
    ///      per position because each reads its own row.
    ///
    /// The dispatch count goes UP (105 against 72 for eight positions) and the
    /// bytes go down by 7/8; which way that lands is what the A/B in
    /// `testWhatBatchingTheChunksRailsIsWorthInPlace` measures, not an
    /// argument.
    ///
    /// `messages` is the block's own message buffer: `positions` rows of three,
    /// `[position][gate][width]`.
    func encodeBlockGates(
        encoder: MTLComputeCommandEncoder,
        layer: Int, isFull: Bool,
        messages: MTLBuffer,
        workspaces: [Inkling2DeviceWorkspace],
        joined: MTLBuffer,
        vectors: MTLBuffer,
        forget: MTLBuffer,
        gain: MTLBuffer,
        applied: MTLBuffer,
        outputs: [MTLBuffer],
        slotBase: Int,
        arena: Inkling2ScalarArena
    ) throws {
        let hidden = config.hiddenSize
        let rank = config.gateRank
        let rowBytes = hidden * MemoryLayout<Float>.stride
        let joinedBytes = 2 * rowBytes
        let count = workspaces.count
        guard outputs.count == 3 else {
            throw Inkling2ForwardError.shapeMismatch(
                "the batched gate writes three normed rows, got \(outputs.count)"
            )
        }
        let gateRoles: [(down: Inkling2TensorRole, forget: Inkling2TensorRole, gain: Inkling2TensorRole)] = [
            (.controllerAttnDown, .controllerAttnForget, .controllerAttnGain),
            (.controllerKDown, .controllerKForget, .controllerKGain),
            (.controllerVDown, .controllerVForget, .controllerVGain),
        ]
        let normRoles: [Inkling2TensorRole] = isFull
            ? [.qInputNorm, .kInputNorm, .vInputNorm]
            : [.attnNorm, .attnNorm, .attnNorm]
        for (index, gate) in gateRoles.enumerated() {
            // 1. The joined norms for this gate, one row a position. The
            //    destination is interleaved (`[position][current|message]`)
            //    because that is the row `down` projects, so the two norms write
            //    halves of one slot.
            for position in 0..<count {
                let base = (index * count + position) * joinedBytes
                try noGainNorm(
                    encoder: encoder,
                    input: workspaces[position].attnReads,
                    inputOffset: index * rowBytes,
                    output: joined, outputOffset: base,
                    rowWidth: hidden, rows: 1, arena: arena
                )
                try noGainNorm(
                    encoder: encoder,
                    input: messages,
                    inputOffset: (position * 3 + index) * rowBytes,
                    output: joined, outputOffset: base + rowBytes,
                    rowWidth: hidden, rows: 1, arena: arena
                )
            }
            // 2. The three weight-stationary projections, each reading its
            //    weight row once for the whole block.
            try gemm(
                encoder: encoder, role: gate.down, layer: layer,
                input: joined,
                inputOffset: index * count * joinedBytes,
                output: vectors, outputOffset: 0,
                rows: rank, columns: 2 * hidden, positions: count, arena: arena
            )
            try gemm(
                encoder: encoder, role: gate.forget, layer: layer,
                input: vectors, inputOffset: 0,
                output: forget, outputOffset: 0,
                rows: hidden, columns: rank, positions: count, arena: arena
            )
            try gemm(
                encoder: encoder, role: gate.gain, layer: layer,
                input: vectors, inputOffset: 0,
                output: gain, outputOffset: 0,
                rows: hidden, columns: rank, positions: count, arena: arena
            )
            // 3. The rule and the input norm, per position.
            let normGain = try weights.tensor(normRoles[index], layer: layer)
            for position in 0..<count {
                try messageGate(
                    encoder: encoder,
                    current: workspaces[position].attnReads,
                    message: messages,
                    messageOffset: (position * 3 + index) * rowBytes,
                    forget: forget, gain: gain,
                    output: applied,
                    width: hidden, arena: arena,
                    currentOffset: index * rowBytes,
                    forgetOffset: position * rowBytes,
                    gainOffset: position * rowBytes,
                    outputOffset: position * rowBytes
                )
                try rmsNorm(
                    encoder: encoder,
                    input: applied, inputOffset: position * rowBytes,
                    gain: normGain.buffer, gainOffset: Int(normGain.offset),
                    output: outputs[index], outputOffset: slotBase + position * rowBytes,
                    width: hidden, arena: arena
                )
            }
        }
    }

    /// The attention half's input rule, encoded into a caller's buffer: the
    /// three controller gates and the three input norms, in the host's order
    /// (gate, then norm), writing the same three buffers the projections bind.
    ///
    /// The gates' `current` rows are the host's own block read output -- that
    /// read is 6.32 us a visit for all three queries and stays where it is,
    /// because moving it would buy nothing and the gate is the whole stage. The
    /// reads arrive in `workspace.attnReads` (staged by the caller) and each
    /// gate's apply writes its row back IN PLACE: the rule reads only element
    /// `i` of `current`, so a thread that owns `i` may overwrite it.
    func encodeAttentionGates(
        encoder: MTLComputeCommandEncoder,
        layer: Int, isFull: Bool,
        messages: [[Float]],
        workspace: Inkling2DeviceWorkspace,
        arena: Inkling2ScalarArena,
        // A position loop stages into the ARENA, so each visit's three messages
        // keep their own copy until the segment's wait. The workspace buffer is
        // single: 48 visits would overwrite one another's before the GPU read
        // them. Off for the per-visit path, which waits between visits.
        stagesPrivately: Bool = false,
        // Where the three normed rows go, in bytes, and which buffers hold
        // them: a chunk driver's slot `p` (slice 69).
        slotBase: Int = 0,
        slotOutputs: [MTLBuffer]? = nil
    ) throws {
        let hidden = config.hiddenSize
        guard messages.count == 3 else {
            throw Inkling2ForwardError.shapeMismatch(
                "the attention gate takes three messages, got \(messages.count)"
            )
        }
        let rank = config.gateRank
        // One geometry per projection: a full layer gates q, k and v; a sliding
        // one gates three reads that share the same norm gain but not the same
        // controller.
        let roles: [(down: Inkling2TensorRole, forget: Inkling2TensorRole, gain: Inkling2TensorRole)] = [
            (.controllerAttnDown, .controllerAttnForget, .controllerAttnGain),
            (.controllerKDown, .controllerKForget, .controllerKGain),
            (.controllerVDown, .controllerVForget, .controllerVGain),
        ]
        // The three input-norm gains, which is the host's `if isFull` branch.
        let normRoles: [Inkling2TensorRole] = isFull
            ? [.qInputNorm, .kInputNorm, .vInputNorm]
            : [.attnNorm, .attnNorm, .attnNorm]
        let outputs = slotOutputs
            ?? [workspace.queryInput, workspace.keyInput, workspace.valueInput]
        let rowBytes = hidden * MemoryLayout<Float>.stride
        let messageBuffer: MTLBuffer
        let messageOffset = 0
        if stagesPrivately {
            var flat = [Float](repeating: 0, count: 3 * hidden)
            for (row, values) in messages.enumerated() {
                guard values.count >= hidden else {
                    throw Inkling2ForwardError.shapeMismatch(
                        "message \(row) is \(values.count) wide, not \(hidden)"
                    )
                }
                guard row < 3 else { break }
                for index in 0..<hidden { flat[row * hidden + index] = values[index] }
            }
            guard let copy = arena.make(staging: flat) else {
                throw Inkling2ForwardError.unsupported("could not stage the attention messages")
            }
            messageBuffer = copy
        } else {
            try stagingRows(workspace.attnMessages, messages, width: hidden)
            messageBuffer = workspace.attnMessages
        }
        for (index, roles) in roles.enumerated() {
            let down = try weights.tensor(roles.down, layer: layer)
            let forget = try weights.tensor(roles.forget, layer: layer)
            let gain = try weights.tensor(roles.gain, layer: layer)
            // The kernels read BF16 bytes, so a checkpoint that stores these
            // another way must not be handed to them: the FP16 reader would
            // return plausible floats from the wrong bit pattern.
            for role in [roles.down, roles.forget, roles.gain] {
                let dtype = try weights.dtype(role, layer: layer)
                guard dtype.uppercased().contains("BF16") || dtype.uppercased().contains("BFLOAT16") else {
                    throw Inkling2ForwardError.unsupported(
                        "the attention gate reads BF16 weights and \(role.rawValue) is \(dtype)"
                    )
                }
            }
            try gateVector(
                encoder: encoder,
                current: workspace.attnReads, currentOffset: index * rowBytes,
                message: messageBuffer, messageOffset: messageOffset + index * rowBytes,
                down: down, output: workspace.attnGate,
                width: hidden, rank: rank, arena: arena
            )
            try gateApply(
                encoder: encoder,
                current: workspace.attnReads, currentOffset: index * rowBytes,
                message: messageBuffer, messageOffset: index * rowBytes,
                gate: workspace.attnGate,
                forget: forget, gain: gain,
                output: workspace.attnReads, outputOffset: index * rowBytes,
                width: hidden, rank: rank, arena: arena
            )
            let normGain = try weights.tensor(normRoles[index], layer: layer)
            try rmsNorm(
                encoder: encoder,
                input: workspace.attnReads, inputOffset: index * rowBytes,
                gain: normGain.buffer, gainOffset: Int(normGain.offset),
                output: outputs[index], outputOffset: slotBase,
                width: hidden, arena: arena
            )
        }
        // A price probe's repetitions (slice 75). The nine dispatches above ride
        // the attention half's own front buffer, so `attentionFront` books no
        // device window on the shipped path and only a slope can price them.
        // Every repetition writes SCRATCH, so the graph's answer is untouched --
        // `attnReads`, `workspace.attnGate` and the three normed rows the
        // projections read are what the unarmed call left. The rows the repeats
        // gate are the POST-gate ones (the apply writes `attnReads` in place),
        // which is the same buffer and the same volume: a probe cannot change
        // what a kernel costs by changing its values.
        let gateRepeats = repeatsVisitGateRegion
        let repeatsVector = repeatsVisitGateRegionMask & 1 != 0 ? gateRepeats : 0
        let repeatsApply = repeatsVisitGateRegionMask & 2 != 0 ? gateRepeats : 0
        let floorRepeats = repeatsVisitGateRegionMask & 4 != 0 ? gateRepeats : 0
        if repeatsVector > 0 || repeatsApply > 0 || floorRepeats > 0 {
            let scratch = try visitGateRepeatBuffers()
            // Both pieces set walks the production order -- projection, then
            // apply, then norm, gate by gate -- so the whole-set arm is the
            // sum its two halves have to explain rather than a rearrangement.
            for _ in 0..<max(repeatsVector, repeatsApply) {
                for (index, roles) in roles.enumerated() {
                    let down = try weights.tensor(roles.down, layer: layer)
                    let forget = try weights.tensor(roles.forget, layer: layer)
                    let gain = try weights.tensor(roles.gain, layer: layer)
                    if repeatsVector > 0 {
                        try gateVector(
                            encoder: encoder,
                            current: workspace.attnReads, currentOffset: index * rowBytes,
                            message: messageBuffer, messageOffset: messageOffset + index * rowBytes,
                            down: down, output: scratch.gate,
                            width: hidden, rank: rank, arena: arena
                        )
                    }
                    if repeatsApply > 0 {
                        try gateApply(
                            encoder: encoder,
                            current: workspace.attnReads, currentOffset: index * rowBytes,
                            message: messageBuffer, messageOffset: index * rowBytes,
                            gate: scratch.gate,
                            forget: forget, gain: gain,
                            output: scratch.applied, outputOffset: 0,
                            width: hidden, rank: rank, arena: arena
                        )
                        let normGain = try weights.tensor(normRoles[index], layer: layer)
                        try rmsNorm(
                            encoder: encoder,
                            input: scratch.applied, inputOffset: 0,
                            gain: normGain.buffer, gainOffset: Int(normGain.offset),
                            output: scratch.normed, outputOffset: 0,
                            width: hidden, arena: arena
                        )
                    }
                }
            }
            // Twelve dispatches a visit, the same unit slice 74's chunk price
            // used, so the two floors are the same measurement taken twice.
            for _ in 0..<floorRepeats {
                for _ in 0..<12 {
                    try vectorAdd(
                        encoder: encoder,
                        a: scratch.normed, b: scratch.normed, output: scratch.normed,
                        count: hidden, arena: arena
                    )
                }
            }
        }
    }

    // MARK: The MLP front, on the device

    /// The host values a visit's MLP front needs when it rides the attention
    /// half's command buffer instead of one of its own (slice 46).
    ///
    /// Every field is something the host already holds BEFORE the visit
    /// encodes: `seed` is the visit's own input, `stack` is the caller's
    /// residual stack with this visit's boundary append already made, and
    /// `message` is the controller's vector built from the previous pass. The
    /// one device value the front needs is `workspace.hidden`, which the
    /// attention half's post-attention convolution writes immediately before
    /// the front is encoded -- that is what lets the two share one buffer.
    public struct Inkling2MLPFrontInputs {
        /// The visit's input vector: the residual's block input, and the row a
        /// boundary layer appends to its own MLP stack.
        public let seed: [Float]
        /// The stack the MLP read attends over, boundary append included.
        public let stack: [[Float]]
        /// The controller's MLP message, when this pass builds one.
        public let message: [Float]?
        /// Whether the seed went into the stack (a block boundary), which is
        /// what decides the residual's own rule: `hidden` alone at a boundary,
        /// and `seed + hidden` elsewhere.
        public let appendsSeed: Bool

        public init(seed: [Float], stack: [[Float]], message: [Float]?, appendsSeed: Bool) {
            self.seed = seed
            self.stack = stack
            self.message = message
            self.appendsSeed = appendsSeed
        }
    }

    /// What the mixture needs when the DEVICE resolves its routing (slice 48).
    ///
    /// `installed` is the arena that holds every expert of this layer at a fixed
    /// slot -- the caller only builds one of these when that arena is COMPLETE,
    /// because an unfilled slot would serve another expert's bytes -- and `table`
    /// is the layer's own slot-and-outer-scale table the plan gathers from.
    public struct Inkling2AttentionHalfMixture {
        public let installed: Inkling2InstalledExpertArena
        public let table: MTLBuffer
        /// Whether the residual the mixture is added back to lives in
        /// `workspace.mlpResidual` (a folded front), which is the only form this
        /// fold supports.
        public let addsFoldedResidual: Bool

        public init(
            installed: Inkling2InstalledExpertArena, table: MTLBuffer,
            addsFoldedResidual: Bool
        ) {
            self.installed = installed
            self.table = table
            self.addsFoldedResidual = addsFoldedResidual
        }
    }

    /// The MLP half's front, encoded into a caller's buffer.
    ///
    /// The order is the host's: residual, block read, message gate, norm,
    /// router and selection. What that buys is not the arithmetic -- the same
    /// dispatches ran in a buffer of their own -- but the boundary: the front's
    /// only input from the buffer before it is `workspace.hidden`, and its
    /// outputs are two routing buffers, so the visit stops the queue once for
    /// the routing read-back instead of twice (slice 46).
    ///
    /// Every rule here is the host's own, with the device's summation order:
    /// - the residual is `seed + hidden`, or `hidden` alone at a boundary;
    /// - the read is `inkling_block_read_f32`, the same softmax-over-rows rule
    ///   `Inkling2Math.blockResidualReadVectorized` runs;
    /// - the gate is the joined `[norm(current); norm(message)]`, the rank-64
    ///   projection, the two hidden-wide halves and `inkling_message_gate_f32`;
    /// - the norm and the router are the same dispatches the front ran before.
    func encodeMLPFront(
        encoder: MTLComputeCommandEncoder,
        layer: Int,
        inputs: Inkling2MLPFrontInputs? = nil,
        deviceInputs: Inkling2MLPFrontDeviceInputs? = nil,
        workspace: Inkling2DeviceWorkspace,
        arena: Inkling2ScalarArena,
        // Where the router's normed input goes, in bytes, and whether the
        // router's own projection runs here. A chunk driver puts eight
        // positions' normed rows side by side and projects them once, then runs
        // the sigmoid and the top-k per position (slice 69).
        normOutputOffset: Int = 0,
        defersRouter: Bool = false,
        // A chunk driver's router-input slots. Nil keeps the workspace's row.
        normOutput: MTLBuffer? = nil,
        // The batched loops clear this buffer with an ordered blit fill before
        // the visit encodes; the per-visit walk is waited on, so only it needs
        // the host clear.
        clearsResidualOnHost: Bool = true
    ) throws {
        let appendsSeed: Bool
        let frontMessage: [Float]?
        switch (inputs, deviceInputs) {
        case (.some(let host), _):
            appendsSeed = host.appendsSeed
            frontMessage = host.message
        case (.none, .some(let device)):
            appendsSeed = device.appendsSeed
            frontMessage = device.message
        case (.none, .none):
            throw Inkling2ForwardError.unsupported("the MLP front needs inputs")
        }
        // A position loop reuses the workspace across visits without a wait, so
        // a buffer it stages per visit ALIASES the previous visit's input. The
        // arena's copies live until the segment's own wait, which is what makes
        // 48 visits' worth of staged vectors safe in one command buffer; the
        // per-visit path keeps the workspace buffers it was measured with.
        let stagesPrivately = deviceInputs != nil
        func staged(_ values: [Float], _ fallback: MTLBuffer) throws -> MTLBuffer {
            guard stagesPrivately else { return try staging(fallback, values) }
            guard let copy = arena.make(staging: values) else {
                throw Inkling2ForwardError.unsupported("could not stage a front vector")
            }
            return copy
        }
        let hidden = config.hiddenSize
        let experts = config.numRoutedExperts
        let topK = config.numExpertsPerToken
        try guardDenseBinding(
            "mlp front", roles: [.mlpNorm, .routerWeight, .routerBias], layer: layer
        )
        if frontMessage != nil {
            try guardDenseBinding(
                "mlp front gate",
                roles: [.controllerMlpDown, .controllerMlpForget, .controllerMlpGain],
                layer: layer
            )
        }

        // 1. The residual. A boundary visit's seed IS the stack's last row, so
        //    the add is the post-attention value alone; otherwise it is that
        //    plus the seed. Both land in `mlpResidual`, which the read takes as
        //    its partial row and the mixture adds back after its convolution.
        if appendsSeed {
            // A copy through the accumulator: `out = hidden` with no second
            // host vector to stage, and `1 * x + 0` is exact.
            if clearsResidualOnHost {
                memset(workspace.mlpResidual.contents(), 0, hidden * MemoryLayout<Float>.stride)
            }
            try weightedAccumulate(
                encoder: encoder, accumulator: workspace.mlpResidual,
                source: workspace.hidden, weight: 1, count: hidden, arena: arena
            )
        } else if let deviceInputs {
            try vectorAdd(
                encoder: encoder, a: deviceInputs.seed, b: workspace.hidden,
                output: workspace.mlpResidual, count: hidden, arena: arena
            )
        } else if let hostInputs = inputs {
            try staging(workspace.mlpResidual, hostInputs.seed)
            try vectorAdd(
                encoder: encoder, a: workspace.mlpResidual, b: workspace.hidden,
                output: workspace.mlpResidual, count: hidden, arena: arena
            )
        } else {
            throw Inkling2ForwardError.unsupported("a non-boundary front needs a seed")
        }

        // 2. The block-attention read: the stack's rows plus the residual.
        //
        // The read's query is a constant of the checkpoint, so it takes the same
        // cache the relative bank and the taps do: the position loop used to
        // stage it into a fresh arena buffer on every visit (slice 59's census
        // found it as the last per-visit staging of a WEIGHT, 48 a position).
        // The per-visit path keeps its workspace buffer, which is one memcpy
        // into a buffer the visit already owns and no allocation at all.
        let mlpQueryBuffer = stagesPrivately
            ? try stagedConstant(
                .attnResMlpQuery, layer: layer, label: "the MLP read's query", arena: arena
            )
            : try staging(workspace.mlpQuery, hostMatrix(.attnResMlpQuery, layer: layer))
        if let deviceInputs {
            guard deviceInputs.stackRows <= workspace.mlpStackRows else {
                throw Inkling2ForwardError.shapeMismatch(
                    "the MLP read takes \(workspace.mlpStackRows) stack rows, got \(deviceInputs.stackRows)"
                )
            }
            try blockRead(
                encoder: encoder, stack: deviceInputs.stack, stackRows: deviceInputs.stackRows,
                partial: workspace.mlpResidual, partialOffset: 0,
                queries: mlpQueryBuffer, queryCount: 1,
                output: workspace.mlpInput, outputOffset: 0, arena: arena
            )
        } else if let hostInputs = inputs {
            guard hostInputs.stack.count <= workspace.mlpStackRows else {
                throw Inkling2ForwardError.shapeMismatch(
                    "the MLP read takes \(workspace.mlpStackRows) stack rows, got \(hostInputs.stack.count)"
                )
            }
            try stagingRows(workspace.mlpStack, hostInputs.stack, width: hidden)
            try blockRead(
                encoder: encoder, stack: workspace.mlpStack, stackRows: hostInputs.stack.count,
                partial: workspace.mlpResidual, partialOffset: 0,
                queries: mlpQueryBuffer, queryCount: 1,
                output: workspace.mlpInput, outputOffset: 0, arena: arena
            )
        } else {
            throw Inkling2ForwardError.unsupported("the MLP read needs a stack")
        }

        // 3. The controller's gate, when this pass builds a message.
        if let message = frontMessage {
            let messageBuffer = try staged(message, workspace.mlpMessage)
            let messageOffset = 0
            try noGainNorm(
                encoder: encoder, input: workspace.mlpInput, inputOffset: 0,
                output: workspace.mlpJoined, outputOffset: 0,
                rowWidth: hidden, rows: 1, arena: arena
            )
            try noGainNorm(
                encoder: encoder, input: messageBuffer, inputOffset: messageOffset,
                output: workspace.mlpJoined, outputOffset: hidden * MemoryLayout<Float>.stride,
                rowWidth: hidden, rows: 1, arena: arena
            )
            try gemm(
                encoder: encoder, role: .controllerMlpDown, layer: layer,
                input: workspace.mlpJoined, inputOffset: 0,
                output: workspace.mlpGate, outputOffset: 0,
                rows: config.gateRank, columns: 2 * hidden, arena: arena
            )
            try gemm(
                encoder: encoder, role: .controllerMlpForget, layer: layer,
                input: workspace.mlpGate, inputOffset: 0,
                output: workspace.mlpForget, outputOffset: 0,
                rows: hidden, columns: config.gateRank, arena: arena
            )
            try gemm(
                encoder: encoder, role: .controllerMlpGain, layer: layer,
                input: workspace.mlpGate, inputOffset: 0,
                output: workspace.mlpGain, outputOffset: 0,
                rows: hidden, columns: config.gateRank, arena: arena
            )
            try messageGate(
                encoder: encoder, current: workspace.mlpInput,
                message: messageBuffer, messageOffset: messageOffset,
                forget: workspace.mlpForget, gain: workspace.mlpGain, output: workspace.mlpInput,
                width: hidden, arena: arena
            )
        }

        // 4. The norm, the router and the selection, exactly as the front ran
        //    them; `attentionInput` is also the mixture's expert input.
        let normGain = try weights.tensor(.mlpNorm, layer: layer)
        let normed = normOutput ?? workspace.attentionInput
        try rmsNorm(
            encoder: encoder, input: workspace.mlpInput, inputOffset: 0,
            gain: normGain.buffer, gainOffset: Int(normGain.offset),
            output: normed, outputOffset: normOutputOffset,
            width: hidden, arena: arena
        )
        guard !defersRouter else { return }
        try gemm(
            encoder: encoder, role: .routerWeight, layer: layer,
            input: normed, inputOffset: normOutputOffset,
            output: workspace.routerScores, outputOffset: 0,
            rows: experts, columns: hidden, arena: arena
        )
        try sigmoidInPlace(encoder: encoder, vector: workspace.routerScores, count: experts, arena: arena)
        let bias = try weights.tensor(.routerBias, layer: layer)
        try routerTopK(
            encoder: encoder, scores: workspace.routerScores,
            bias: bias.buffer, biasOffset: Int(bias.offset),
            indices: workspace.routeIndices, weights: workspace.routeWeights,
            numExperts: experts, topK: topK, routeScale: config.routeScale, arena: arena
        )
    }

    // MARK: The MLP half

    /// Where the MLP half's front ran.
    public enum Inkling2MLPHalfFront {
        /// The host computed it (the pre-slice path): the block read, the
        /// message gate, a command buffer of its own and a wait for the routing.
        case host(mlpInput: [Float], residual: [Float])
        /// The attention half's last buffer ran it (slice 46): the routing
        /// buffers are already written, the residual is in
        /// `workspace.mlpResidual`, and the mixture's own last dispatch adds it
        /// back after the convolution.
        case folded
    }

    /// The MLP half of one visit: the MLP front (host or folded), the expert
    /// mixture, the post-MLP convolution and the residual add.
    ///
    /// A `.host` front takes two vectors, not one: `mlpInput` is the block
    /// read's output (and its message gate) and `residual` is what the host adds
    /// back -- at a block boundary the read's stack carries the layer's input
    /// while the add is the post-attention value alone. A `.folded` front has
    /// neither on the host: `encodeMLPFront` already ran in the attention
    /// half's buffer, and its residual is added by this half's own last
    /// dispatch.
    public func mlpHalf(
        layer: Int,
        state: Inkling2VisitState,
        front: Inkling2MLPHalfFront,
        workspace: Inkling2DeviceWorkspace,
        profile: Inkling2VisitProfile? = nil
    ) throws -> [Float] {
        let stageStart = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
        let hiddenWidth = config.hiddenSize
        let intermediate = config.moeIntermediateSize
        let experts = config.numRoutedExperts
        let topK = config.numExpertsPerToken

        let mixtureStart: UInt64
        let indices: [Int]
        let routeWeights: [Float]
        let hostResidual: [Float]
        var mixtureDynamicInput: [Float] = []
        switch front {
        case .host(let mlpInput, let residual):
            hostResidual = residual
            mixtureDynamicInput = mlpInput
            // The front's own bindings, priced before it encodes; the mixture
            // prices itself once its eight experts are resolved.
            try guardDenseBinding(
                "mlp front", roles: [.mlpNorm, .routerWeight, .routerBias], layer: layer
            )

            // 1. The MLP norm, then the router and its selection, in one buffer.
            let mlpInputBuffer = try staging(workspace.hidden, mlpInput)
            let encodeStart = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
            let (commandBuffer, encoder) = try commandComponents()
            let arena = scalarArena()
            defer { arena.clear() }
            var encoded = false
            defer { if !encoded { encoder.endEncoding() } }
            let normGain = try weights.tensor(.mlpNorm, layer: layer)
            try rmsNorm(
                encoder: encoder, input: mlpInputBuffer, inputOffset: 0,
                gain: normGain.buffer, gainOffset: Int(normGain.offset),
                output: workspace.attentionInput, outputOffset: 0, width: hiddenWidth, arena: arena
            )
            try gemm(
                encoder: encoder, role: .routerWeight, layer: layer,
                input: workspace.attentionInput, inputOffset: 0,
                output: workspace.routerScores, outputOffset: 0,
                rows: experts, columns: hiddenWidth, arena: arena
            )
            try sigmoidInPlace(encoder: encoder, vector: workspace.routerScores, count: experts, arena: arena)
            let biasTensor = try weights.tensor(.routerBias, layer: layer)
            try routerTopK(
                encoder: encoder, scores: workspace.routerScores,
                bias: biasTensor.buffer, biasOffset: Int(biasTensor.offset),
                indices: workspace.routeIndices, weights: workspace.routeWeights,
                numExperts: experts, topK: topK, routeScale: config.routeScale, arena: arena
            )
            encoder.endEncoding()
            encoded = true
            let frontCommit = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
            commandBuffer.commit()
            let frontWaitBegan = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
            commandBuffer.waitUntilCompleted()
            let frontWaitEnded = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
            if let error = commandBuffer.error { throw error }
            if let profile {
                var billed = Inkling2StageTiming()
                billed.add(
                    Inkling2BufferClock(
                        encodeStart: encodeStart, commit: frontCommit, buffer: commandBuffer
                    ),
                    drainNanoseconds: frontWaitEnded - frontWaitBegan
                )
                profile.record(
                    stage: .mlpFront,
                    wallNanoseconds: frontWaitEnded - stageStart,
                    buffers: billed
                )
            }

            // The selection is a device value the host needs to address the
            // bank. The mixture's clock starts where the front's ended, so the
            // read-back and the accumulator clear are billed to the mixture
            // rather than falling between two stages.
            mixtureStart = frontWaitEnded
            indices = readBackIndices(workspace.routeIndices, count: topK)
            routeWeights = readBack(workspace.routeWeights, count: topK)
        case .folded:
            hostResidual = []
            // The attention half's buffer already ran the front and waited for
            // it, so this half starts at the routing read-back -- the same two
            // reads, one stage later.
            mixtureStart = stageStart
            indices = readBackIndices(workspace.routeIndices, count: topK)
            routeWeights = readBack(workspace.routeWeights, count: topK)
        }
        // 2. The experts. Each one is gate/up over the normed input, the
        //    softcapped SwiGLU, the down projection, and a weighted fold into
        //    the accumulator. All of it is ONE command buffer for the whole
        //    mixture: the dispatches of a compute encoder run in the order they
        //    were encoded, so the folds still land in route order, and nothing
        //    reads a value back between experts -- eight separate buffers meant
        //    eight commits and eight waits for arithmetic the queue had already
        //    serialized.
        //
        //    The eight are RESOLVED first (banks, residency, and the binding
        //    guard) so a mixture this device cannot wire is refused before any
        //    of it is encoded -- and so a slot fill runs once per expert.
        let mixture = try resolveMixture(layer: layer, experts: indices)
        let accumulatorPointer = workspace.residualAccumulator.contents()
            .bindMemory(to: Float.self, capacity: hiddenWidth)
        for index in 0..<hiddenWidth { accumulatorPointer[index] = 0 }
        var mixtureBytes: UInt64 = 0
        let mixtureEncodeStart = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
        let (mixtureBuffer, mixtureEncoder) = try commandComponents()
        let mixtureArena = scalarArena()
        var mixtureEncoded = false
        defer {
            if !mixtureEncoded { mixtureEncoder.endEncoding() }
            mixtureArena.clear()
        }
        for (slot, expert) in mixture.enumerated() {
            let routeWeight = routeWeights[slot]
            let gateUp = expert.gateUp
            let down = expert.down
            // A resident slot, when an arena is installed: one buffer holding
            // both banks, so the two projections read it at the slot's own
            // region offsets instead of the fused banks' expert offsets. The
            // layout comes from the MMAP banks (a slot is a byte copy of them),
            // so the two paths decode identically by construction.
            let resident = expert.resident
            if prefaultsExpertBanks {
                touchedChecksum &+= Self.touch(
                    gateUp.buffer, offset: gateUp.baseOffset + gateUp.expertOffset,
                    bytes: UInt64(2 * intermediate) * UInt64(gateUp.rowStride)
                )
                touchedChecksum &+= Self.touch(
                    gateUp.scaleBuffer, offset: gateUp.scaleBaseOffset + gateUp.scaleExpertOffset,
                    bytes: UInt64(2 * intermediate) * UInt64(gateUp.scaleRowStride)
                )
                touchedChecksum &+= Self.touch(
                    down.buffer, offset: down.baseOffset + down.expertOffset,
                    bytes: UInt64(hiddenWidth) * UInt64(down.rowStride)
                )
                touchedChecksum &+= Self.touch(
                    down.scaleBuffer, offset: down.scaleBaseOffset + down.scaleExpertOffset,
                    bytes: UInt64(hiddenWidth) * UInt64(down.scaleRowStride)
                )
            }
            if let resident {
                try slotExpertRow(
                    encoder: mixtureEncoder,
                    slot: resident.buffer, slotBaseOffset: resident.baseOffset,
                    address: resident.address, isGateUp: true,
                    input: workspace.attentionInput, output: workspace.expertGateUp,
                    rows: 2 * intermediate, logicalColumns: hiddenWidth,
                    layout: gateUp.layout,
                    outerScale: gateUp.layout.requiresAmaxDenominator && gateUp.denominator > 0
                        ? gateUp.amax / gateUp.denominator : 1,
                    arena: mixtureArena
                )
            } else {
                try expertRow(
                    encoder: mixtureEncoder,
                    weight: gateUp.buffer, weightOffset: gateUp.baseOffset + gateUp.expertOffset,
                    scales: gateUp.scaleBuffer, scaleOffset: gateUp.scaleBaseOffset + gateUp.scaleExpertOffset,
                    input: workspace.attentionInput, output: workspace.expertGateUp,
                    rows: 2 * intermediate, logicalColumns: hiddenWidth,
                    layout: gateUp.layout,
                    outerScale: gateUp.layout.requiresAmaxDenominator && gateUp.denominator > 0
                        ? gateUp.amax / gateUp.denominator : 1,
                    weightRowStride: gateUp.rowStride, scaleRowStride: gateUp.scaleRowStride,
                    arena: mixtureArena
                )
            }
            try softcappedSwiGLUInterleaved(
                encoder: mixtureEncoder, gateUp: workspace.expertGateUp,
                output: workspace.expertIntermediate, intermediate: intermediate, arena: mixtureArena
            )
            if let resident {
                try slotExpertRow(
                    encoder: mixtureEncoder,
                    slot: resident.buffer, slotBaseOffset: resident.baseOffset,
                    address: resident.address, isGateUp: false,
                    input: workspace.expertIntermediate, output: workspace.expertDown,
                    rows: hiddenWidth, logicalColumns: intermediate,
                    layout: down.layout,
                    outerScale: down.layout.requiresAmaxDenominator && down.denominator > 0
                        ? down.amax / down.denominator : 1,
                    arena: mixtureArena
                )
            } else {
                try expertRow(
                    encoder: mixtureEncoder,
                    weight: down.buffer, weightOffset: down.baseOffset + down.expertOffset,
                    scales: down.scaleBuffer, scaleOffset: down.scaleBaseOffset + down.scaleExpertOffset,
                    input: workspace.expertIntermediate, output: workspace.expertDown,
                    rows: hiddenWidth, logicalColumns: intermediate,
                    layout: down.layout,
                    outerScale: down.layout.requiresAmaxDenominator && down.denominator > 0
                        ? down.amax / down.denominator : 1,
                    weightRowStride: down.rowStride, scaleRowStride: down.scaleRowStride,
                    arena: mixtureArena
                )
            }
            try weightedAccumulate(
                encoder: mixtureEncoder, accumulator: workspace.residualAccumulator,
                source: workspace.expertDown, weight: routeWeight, count: hiddenWidth,
                arena: mixtureArena
            )
            if profile != nil {
                // The bank's own strides: a packed row is `rowStride` bytes and a
                // scale row is `scaleRowStride`, so this is what a residency
                // policy would have to move for this expert, not an estimate
                // from the logical shape.
                mixtureBytes += UInt64(2 * intermediate) &* UInt64(gateUp.rowStride &+ gateUp.scaleRowStride)
                mixtureBytes += UInt64(hiddenWidth) &* UInt64(down.rowStride &+ down.scaleRowStride)
            }
        }
        // 3. The post-MLP convolution rides this buffer too: it reads the
        //    accumulator the last expert wrote and writes `workspace.hidden`,
        //    which no expert touches. Its history takes the mixture
        //    (pre-convolution), pushed after the one wait -- the next reader of
        //    that history is the next visit.
        try convolve(
            encoder: mixtureEncoder, state: state, index: 3,
            values: workspace.residualAccumulator, valuesCount: hiddenWidth,
            dynamicInput: mixtureDynamicInput,
            layer: layer, isFull: false, headDim: config.headDim,
            output: workspace.hidden, arena: mixtureArena
        )
        // A folded front's residual was computed in the attention half's
        // buffer: the host's `residual + convolved` is this one dispatch, and
        // it runs after the convolution because the residual is added to its
        // OUTPUT, never to its input.
        if case .folded = front {
            try vectorAdd(
                encoder: mixtureEncoder, a: workspace.mlpResidual, b: workspace.hidden,
                output: workspace.hidden, count: hiddenWidth, arena: mixtureArena
            )
        }
        mixtureEncoder.endEncoding()
        mixtureEncoded = true
        let mixtureCommit = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
        mixtureBuffer.commit()
        let mixtureWaitBegan = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
        mixtureBuffer.waitUntilCompleted()
        let mixtureWaitEnded = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
        if let error = mixtureBuffer.error { throw error }
        state.pushConvolution(3, value: readBack(workspace.residualAccumulator, count: hiddenWidth))
        let convolved = readBack(workspace.hidden, count: hiddenWidth)
        if let profile {
            var billed = Inkling2StageTiming()
            billed.add(
                Inkling2BufferClock(
                    encodeStart: mixtureEncodeStart, commit: mixtureCommit, buffer: mixtureBuffer
                ),
                drainNanoseconds: mixtureWaitEnded - mixtureWaitBegan
            )
            profile.record(
                stage: .expertMixture,
                wallNanoseconds: DispatchTime.now().uptimeNanoseconds - mixtureStart,
                buffers: billed
            )
            profile.recordExperts(count: indices.count, bytes: mixtureBytes)
            if !expertArenas.isEmpty {
                profile.recordArena(Inkling2ArenaCounters.merged(
                    expertArenas.map { $0.arena.statistics }
                ))
            }
        }
        // A folded front's row already carries the residual: the mixture's last
        // dispatch added it, so the answer is the buffer as it stands.
        if case .folded = front { return convolved }
        return zip(hostResidual, convolved).map(+)
    }

    /// `out = rmsnorm(input, gain)`, one threadgroup over the row.
    func rmsNorm(
        encoder: MTLComputeCommandEncoder,
        input: MTLBuffer, inputOffset: Int,
        gain: MTLBuffer, gainOffset: Int,
        output: MTLBuffer, outputOffset: Int,
        width: Int,
        arena: Inkling2ScalarArena
    ) throws {
        encoder.setComputePipelineState(try pipeline("inkling_rmsnorm_f32"))
        encoder.setBuffer(input, offset: inputOffset, index: 0)
        // A tensor's offset inside its shard is not buffer-aligned, so the gain
        // binds at zero and its offset travels as a constant.
        encoder.setBuffer(gain, offset: 0, index: 1)
        encoder.setBuffer(output, offset: outputOffset, index: 2)
        arena.bind(UInt32(width), to: encoder, index: 3)
        arena.bind(config.rmsNormEps, to: encoder, index: 4)
        arena.bind(UInt64(gainOffset), to: encoder, index: 5)
        encoder.setThreadgroupMemoryLength(32 * MemoryLayout<Float>.stride, index: 0)
        Self.bumpDispatch()
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    func sigmoidInPlace(
        encoder: MTLComputeCommandEncoder, vector: MTLBuffer, count: Int,
        arena: Inkling2ScalarArena, offset: Int = 0
    ) throws {
        encoder.setComputePipelineState(try pipeline("inkling_sigmoid_inplace_f32"))
        encoder.setBuffer(vector, offset: offset, index: 0)
        arena.bind(UInt32(count), to: encoder, index: 1)
        Self.bumpDispatch()
        encoder.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
    }

    func weightedAccumulate(
        encoder: MTLComputeCommandEncoder, accumulator: MTLBuffer, source: MTLBuffer,
        weight: Float, count: Int, arena: Inkling2ScalarArena
    ) throws {
        encoder.setComputePipelineState(try pipeline("inkling_weighted_accumulate_f32"))
        encoder.setBuffer(accumulator, offset: 0, index: 0)
        encoder.setBuffer(source, offset: 0, index: 1)
        arena.bind(weight, to: encoder, index: 2)
        arena.bind(UInt32(count), to: encoder, index: 3)
        Self.bumpDispatch()
        encoder.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
    }

    /// The same fold, with the route's weight read from the plan (slice 48).
    ///
    /// Buffer 2 is skipped on purpose: the plan kernel declares no `weight`
    /// constant, and the scalar arena hands out slots in call order, so binding
    /// one anyway would make this dispatch's layout depend on the kernel chosen.
    func weightedAccumulatePlanned(
        encoder: MTLComputeCommandEncoder, accumulator: MTLBuffer, source: MTLBuffer,
        plan: MTLBuffer, planIndex: Int, count: Int, arena: Inkling2ScalarArena
    ) throws {
        encoder.setComputePipelineState(try pipeline("inkling_weighted_accumulate_plan_f32"))
        encoder.setBuffer(accumulator, offset: 0, index: 0)
        encoder.setBuffer(source, offset: 0, index: 1)
        arena.bind(UInt32(count), to: encoder, index: 3)
        encoder.setBuffer(plan, offset: 0, index: 4)
        arena.bind(UInt32(planIndex), to: encoder, index: 5)
        Self.bumpDispatch()
        encoder.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
    }

    /// The same fold over every route in ONE dispatch (slice 56), in route
    /// order: `sum` starts at the accumulated value and route 0's product lands
    /// on it, then route 1's, exactly as the eight per-route dispatches did.
    func weightedAccumulatePlannedRoutes(
        encoder: MTLComputeCommandEncoder, accumulator: MTLBuffer, source: MTLBuffer,
        plan: MTLBuffer, routeCount: Int, sourceRouteStride: Int,
        count: Int, arena: Inkling2ScalarArena
    ) throws {
        encoder.setComputePipelineState(try pipeline("inkling_weighted_accumulate_plan_routes_f32"))
        encoder.setBuffer(accumulator, offset: 0, index: 0)
        encoder.setBuffer(source, offset: 0, index: 1)
        arena.bind(UInt32(count), to: encoder, index: 3)
        encoder.setBuffer(plan, offset: 0, index: 4)
        arena.bind(UInt32(routeCount), to: encoder, index: 5)
        arena.bind(UInt32(sourceRouteStride), to: encoder, index: 6)
        Self.bumpDispatch()
        encoder.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
    }

    func softcappedSwiGLUInterleaved(
        encoder: MTLComputeCommandEncoder, gateUp: MTLBuffer, output: MTLBuffer,
        intermediate: Int, arena: Inkling2ScalarArena
    ) throws {
        encoder.setComputePipelineState(try pipeline("inkling_softcapped_swiglu_interleaved_f32"))
        encoder.setBuffer(gateUp, offset: 0, index: 0)
        encoder.setBuffer(output, offset: 0, index: 1)
        arena.bind(UInt32(intermediate), to: encoder, index: 2)
        arena.bind(config.mlpGateSoftcap, to: encoder, index: 3)
        arena.bind(config.mlpUpSoftcap, to: encoder, index: 4)
        Self.bumpDispatch()
        encoder.dispatchThreads(
            MTLSize(width: intermediate, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
    }

    /// The same softcapped SwiGLU over every route in one dispatch (slice 56),
    /// with the route on the grid's y axis. `gateUp` is bound at route 0's base
    /// and sliced by `2 * intermediate`; the output by `intermediate`.
    func softcappedSwiGLUInterleavedRoutes(
        encoder: MTLComputeCommandEncoder, gateUp: MTLBuffer, output: MTLBuffer,
        intermediate: Int, routeCount: Int, arena: Inkling2ScalarArena
    ) throws {
        encoder.setComputePipelineState(
            try pipeline("inkling_softcapped_swiglu_interleaved_routes_f32")
        )
        encoder.setBuffer(gateUp, offset: 0, index: 0)
        encoder.setBuffer(output, offset: 0, index: 1)
        arena.bind(UInt32(intermediate), to: encoder, index: 2)
        arena.bind(config.mlpGateSoftcap, to: encoder, index: 3)
        arena.bind(config.mlpUpSoftcap, to: encoder, index: 4)
        arena.bind(UInt32(2 * intermediate), to: encoder, index: 5)
        arena.bind(UInt32(intermediate), to: encoder, index: 6)
        Self.bumpDispatch()
        encoder.dispatchThreads(
            MTLSize(width: intermediate, height: routeCount, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
    }

    /// `out = a + b`, elementwise. In place (`out` one of the inputs) is safe:
    /// a thread reads its own index and writes it, and no element appears twice.
    func vectorAdd(
        encoder: MTLComputeCommandEncoder,
        a: MTLBuffer, b: MTLBuffer, output: MTLBuffer,
        count: Int, arena: Inkling2ScalarArena
    ) throws {
        encoder.setComputePipelineState(try pipeline("vector_add_f32"))
        encoder.setBuffer(a, offset: 0, index: 0)
        encoder.setBuffer(b, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        arena.bind(UInt32(count), to: encoder, index: 3)
        Self.bumpDispatch()
        encoder.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
    }

    /// The controller's mixture gate: `(1 - tanh(forget)) * current + tanh(gain) * message`.
    ///
    /// `current` and `output` may be one buffer (the elementwise rule above).
    func messageGate(
        encoder: MTLComputeCommandEncoder,
        current: MTLBuffer, message: MTLBuffer, messageOffset: Int = 0,
        forget: MTLBuffer, gain: MTLBuffer, output: MTLBuffer,
        width: Int, arena: Inkling2ScalarArena,
        // A chunk driver's slot `p` (slice 74): the gate's apply is the only
        // per-position stage left in a batched rail, and every one of its five
        // buffers is a row of a block-sized one.
        currentOffset: Int = 0,
        forgetOffset: Int = 0,
        gainOffset: Int = 0,
        outputOffset: Int = 0
    ) throws {
        encoder.setComputePipelineState(try pipeline("inkling_message_gate_f32"))
        encoder.setBuffer(current, offset: currentOffset, index: 0)
        encoder.setBuffer(message, offset: messageOffset, index: 1)
        encoder.setBuffer(forget, offset: forgetOffset, index: 2)
        encoder.setBuffer(gain, offset: gainOffset, index: 3)
        encoder.setBuffer(output, offset: outputOffset, index: 4)
        arena.bind(UInt32(width), to: encoder, index: 5)
        Self.bumpDispatch()
        encoder.dispatchThreads(
            MTLSize(width: width, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
    }

    /// The message gate's rank-wide vector, in ONE dispatch: both unweighted RMS
    /// norms of `current` and `message`, joined, times the controller's down
    /// projection -- what the host does in two norms and a GEMM.
    ///
    /// The projection is bound as BYTES with its shard offset as a constant
    /// (`gemm` does the same through `weights.tensor`), so the kernel reads the
    /// checkpoint's BF16 storage rather than a dequantized copy: the host's
    /// cache is FP32, which is twice the traffic for this shape and part of why
    /// a gate is 35 us there.
    func gateVector(
        encoder: MTLComputeCommandEncoder,
        current: MTLBuffer, currentOffset: Int,
        message: MTLBuffer, messageOffset: Int,
        down: (buffer: MTLBuffer, offset: UInt64),
        output: MTLBuffer,
        width: Int, rank: Int,
        arena: Inkling2ScalarArena
    ) throws {
        encoder.setComputePipelineState(try pipeline("inkling_gate_vector_f32"))
        encoder.setBuffer(current, offset: currentOffset, index: 0)
        encoder.setBuffer(message, offset: messageOffset, index: 1)
        encoder.setBuffer(down.buffer, offset: 0, index: 2)
        encoder.setBuffer(output, offset: 0, index: 3)
        arena.bind(UInt32(width), to: encoder, index: 4)
        arena.bind(config.rmsNormEps, to: encoder, index: 5)
        arena.bind(UInt64(down.offset), to: encoder, index: 6)
        arena.bind(UInt32(rank), to: encoder, index: 7)
        encoder.setThreadgroupMemoryLength(32 * MemoryLayout<Float>.stride, index: 0)
        Self.bumpDispatch()
        encoder.dispatchThreadgroups(
            MTLSize(width: rank, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
    }

    /// The message gate's apply, in ONE dispatch: both full-width projections
    /// and `(1 - tanh(forget)) * current + tanh(gain) * message`, one thread per
    /// element. `current` may be `output` (the host rule's in-place form).
    func gateApply(
        encoder: MTLComputeCommandEncoder,
        current: MTLBuffer, currentOffset: Int,
        message: MTLBuffer, messageOffset: Int,
        gate: MTLBuffer,
        forget: (buffer: MTLBuffer, offset: UInt64),
        gain: (buffer: MTLBuffer, offset: UInt64),
        output: MTLBuffer, outputOffset: Int,
        width: Int, rank: Int,
        arena: Inkling2ScalarArena
    ) throws {
        encoder.setComputePipelineState(try pipeline("inkling_gate_apply_f32"))
        encoder.setBuffer(current, offset: currentOffset, index: 0)
        encoder.setBuffer(message, offset: messageOffset, index: 1)
        encoder.setBuffer(gate, offset: 0, index: 2)
        encoder.setBuffer(forget.buffer, offset: 0, index: 3)
        encoder.setBuffer(gain.buffer, offset: 0, index: 4)
        encoder.setBuffer(output, offset: outputOffset, index: 5)
        arena.bind(UInt32(width), to: encoder, index: 6)
        arena.bind(UInt32(rank), to: encoder, index: 7)
        arena.bind(UInt64(forget.offset), to: encoder, index: 8)
        arena.bind(UInt64(gain.offset), to: encoder, index: 9)
        Self.bumpDispatch()
        encoder.dispatchThreads(
            MTLSize(width: width, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
    }

    func routerTopK(
        encoder: MTLComputeCommandEncoder, scores: MTLBuffer, bias: MTLBuffer, biasOffset: Int,
        indices: MTLBuffer, weights: MTLBuffer, numExperts: Int, topK: Int,
        routeScale: Float, arena: Inkling2ScalarArena, scoresOffset: Int = 0
    ) throws {
        encoder.setComputePipelineState(try pipeline("inkling_router_topk_f32"))
        encoder.setBuffer(scores, offset: scoresOffset, index: 0)
        encoder.setBuffer(bias, offset: 0, index: 1)
        encoder.setBuffer(indices, offset: 0, index: 2)
        encoder.setBuffer(weights, offset: 0, index: 3)
        arena.bind(UInt32(numExperts), to: encoder, index: 4)
        arena.bind(UInt32(topK), to: encoder, index: 5)
        arena.bind(routeScale, to: encoder, index: 6)
        // The bias binds at zero with its offset as a constant: a tensor's
        // offset inside its shard is not buffer-aligned.
        arena.bind(UInt64(biasOffset), to: encoder, index: 7)
        // 32 warp sums, the steered ranks padded to a threadgroup stride, the
        // chosen ids, then one (rank, id) pair per warp for the cross-warp merge.
        // 64 threads is two warps; the merge reads up to sixteen slots.
        let threadgroupBytes = (32 + ((numExperts + 63) / 64) * 64 + 32 + 16 + 16)
            * MemoryLayout<Float>.stride
        // Two limits this dispatch sits under, neither of which any Inkling file
        // used to read. `setThreadgroupMemoryLength` past what the device has is a
        // validation failure at encode time, and the chosen-id scratch is a fixed
        // 32 entries, so a checkpoint with enough routed experts or a top-k wider
        // than 32 would fail inside the kernel instead of telling a reader what
        // it is. The published shape is 128 experts and top-k 8.
        guard topK <= 32, numExperts >= topK else {
            throw Inkling2ForwardError.unsupported(
                "the router's top-k of \(topK) over \(numExperts) experts does not fit the "
                    + "kernel's 32-entry selection"
            )
        }
        guard threadgroupBytes <= device.maxThreadgroupMemoryLength else {
            throw Inkling2ForwardError.unsupported(
                "the router needs \(threadgroupBytes) bytes of threadgroup memory for "
                    + "\(numExperts) experts and this device has "
                    + "\(device.maxThreadgroupMemoryLength)"
            )
        }
        encoder.setThreadgroupMemoryLength(threadgroupBytes, index: 0)
        Self.bumpDispatch()
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
    }

    func expertRow(
        encoder: MTLComputeCommandEncoder,
        weight: MTLBuffer, weightOffset: UInt64,
        scales: MTLBuffer, scaleOffset: UInt64,
        input: MTLBuffer, output: MTLBuffer, rows: Int, logicalColumns: Int,
        layout: Inkling2ExpertQuantLayout, outerScale: Float,
        weightRowStride: Int, scaleRowStride: Int,
        rowsPerGroup: Int = Inkling2ExpertRowDispatch.rowsPerThreadgroup,
        arena: Inkling2ScalarArena
    ) throws {
        encoder.setComputePipelineState(try pipeline(Inkling2ExpertRowDispatch.resolvedKernelName))
        encoder.setBuffer(weight, offset: 0, index: 0)
        encoder.setBuffer(scales, offset: 0, index: 1)
        encoder.setBuffer(input, offset: 0, index: 2)
        encoder.setBuffer(output, offset: 0, index: 3)
        arena.bind(UInt32(logicalColumns), to: encoder, index: 4)
        arena.bind(UInt32(weightRowStride), to: encoder, index: 5)
        arena.bind(UInt32(scaleRowStride), to: encoder, index: 6)
        arena.bind(UInt32(layout.blockSize), to: encoder, index: 7)
        arena.bind(layout == .nvfp4, to: encoder, index: 8)
        arena.bind(outerScale, to: encoder, index: 9)
        arena.bind(weightOffset, to: encoder, index: 10)
        arena.bind(scaleOffset, to: encoder, index: 11)
        encoder.setThreadgroupMemoryLength(32 * MemoryLayout<Float>.stride, index: 0)
        arena.bind(UInt32(rows), to: encoder, index: 12)
        Self.bumpDispatch()
        encoder.dispatchThreadgroups(
            MTLSize(width: (rows + rowsPerGroup - 1) / rowsPerGroup, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: Inkling2ExpertRowDispatch.threadgroup, height: 1, depth: 1
            )
        )
    }

    /// One expert projection straight out of a RESIDENT slot: the arena's
    /// packed buffer, with each region addressed from the slot's own base.
    ///
    /// The binding itself is `Inkling2SlotProjection.encode`, which lives with
    /// the arena's geometry so the packed-slot layout and the way a kernel reads
    /// it cannot drift apart -- and so it can be run against the host rule with
    /// no checkpoint.
    ///
    /// `slotBaseOffset` is the slot index times `geometry.slotBytes`; it travels
    /// as a constant because a packed region's offset is not 256-byte aligned.
    func slotExpertRow(
        encoder: MTLComputeCommandEncoder,
        slot: MTLBuffer, slotBaseOffset: Int,
        address: Inkling2ExpertSlotGeometry.SlotAddress,
        isGateUp: Bool,
        input: MTLBuffer, output: MTLBuffer,
        rows: Int, logicalColumns: Int,
        layout: Inkling2ExpertQuantLayout, outerScale: Float,
        arena: Inkling2ScalarArena
    ) throws {
        Inkling2SlotProjection.encode(
            pipeline: try pipeline(Inkling2ExpertRowDispatch.resolvedKernelName),
            encoder: encoder, slot: slot, slotBaseOffset: slotBaseOffset,
            address: address, isGateUp: isGateUp,
            input: input, output: output, rows: rows, logicalColumns: logicalColumns,
            layout: layout, outerScale: outerScale,
            rowsPerGroup: Inkling2ExpertRowDispatch.rowsPerThreadgroup,
            arena: arena
        )
    }

    /// One expert projection whose slot the DEVICE resolves (slice 48).
    ///
    /// Nothing about the arithmetic moves -- this is the same
    /// `inkling_expert_row_group_body`, instantiated with a plan argument list --
    /// and the host only names the ROUTE's position, not the expert.
    func slotExpertRowPlanned(
        encoder: MTLComputeCommandEncoder,
        slot: MTLBuffer,
        plan: MTLBuffer, planIndex: Int, slotStride: Int,
        address: Inkling2ExpertSlotGeometry.SlotAddress,
        isGateUp: Bool,
        input: MTLBuffer, output: MTLBuffer, inputOffset: Int = 0,
        rows: Int, logicalColumns: Int,
        layout: Inkling2ExpertQuantLayout,
        arena: Inkling2ScalarArena
    ) throws {
        Inkling2SlotProjection.encodePlanned(
            pipeline: try pipeline(Inkling2ExpertRowDispatch.resolvedPlanKernelName),
            encoder: encoder, slot: slot, plan: plan, planIndex: planIndex,
            slotStride: slotStride,
            address: address, isGateUp: isGateUp,
            input: input, output: output, inputOffset: inputOffset,
            rows: rows, logicalColumns: logicalColumns,
            layout: layout,
            rowsPerGroup: Inkling2ExpertRowDispatch.rowsPerThreadgroup,
            arena: arena
        )
    }

    /// One expert projection for every route in ONE dispatch (slice 56): the
    /// route is the grid's y coordinate, so each threadgroup runs the same body
    /// on the same plan entry its per-route dispatch ran on.
    ///
    /// `inputRouteStride` is ZERO for gate/up (every route reads the one
    /// attention input) and `intermediate` for down (each route reads its own
    /// SwiGLU row). `outputRouteStride` slices the destination: `2 *
    /// intermediate` for gate/up, `hidden` for down.
    func slotExpertRowPlannedRoutes(
        encoder: MTLComputeCommandEncoder,
        slot: MTLBuffer,
        plan: MTLBuffer, slotStride: Int,
        address: Inkling2ExpertSlotGeometry.SlotAddress,
        isGateUp: Bool,
        input: MTLBuffer, output: MTLBuffer, inputOffset: Int = 0,
        inputRouteStride: Int, outputRouteStride: Int, routeCount: Int,
        rows: Int, logicalColumns: Int,
        layout: Inkling2ExpertQuantLayout,
        arena: Inkling2ScalarArena
    ) throws {
        Inkling2SlotProjection.encodePlannedRoutes(
            pipeline: try pipeline(Inkling2ExpertRowDispatch.resolvedPlannedRoutesKernelName),
            encoder: encoder, slot: slot, plan: plan,
            slotStride: slotStride,
            address: address, isGateUp: isGateUp,
            input: input, output: output, inputOffset: inputOffset,
            inputRouteStride: inputRouteStride, outputRouteStride: outputRouteStride,
            routeCount: routeCount,
            rows: rows, logicalColumns: logicalColumns,
            layout: layout,
            decodeTable: try expertDecodeTable(),
            rowsPerGroup: Inkling2ExpertRowDispatch.rowsPerThreadgroup,
            arena: arena
        )
    }

    /// The FP4 decode table slice 71's lookups read, built once: 2,112 bytes of
    /// the same eight magnitudes `inkling_e2m1_bits` computes. Built eagerly on
    /// first use rather than at load, because only a lookup mode reads it and a
    /// build that never dispatches one should not pay for it.
    func expertDecodeTable() throws -> MTLBuffer {
        if let mixtureDecodeTable { return mixtureDecodeTable }
        let values = Inkling2ExpertRowDispatch.decodeTableValues()
        let bytes = values.count * MemoryLayout<Float>.stride
        guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw Inkling2ForwardError.unsupported("could not allocate the FP4 decode table")
        }
        values.withUnsafeBytes { source in
            if let base = source.baseAddress {
                buffer.contents().copyMemory(from: base, byteCount: bytes)
            }
        }
        mixtureDecodeTable = buffer
        return buffer
    }
    var mixtureDecodeTable: MTLBuffer?

    /// The slots holding every routed expert of one mixture, filling the misses
    /// in ONE fan-out.
    ///
    /// Nil for an expert when no arena packs its bank -- the mixture then reads
    /// the shard mmap exactly as it always did. A fill reads the expert's four
    /// ranges out of the fused banks by pread; the offsets are the banks' own, so
    /// a slot is a byte-for-byte copy of what the mmap path would have read.
    ///
    /// The whole visit's routing is known before any expert is read, so the
    /// experts go to their arena in ONE batch: the shipped form filled them one
    /// call at a time, which asks this SSD for four concurrent reads when
    /// thirty-two are available. Slice 34 measured that shape at 4.8 GB/s
    /// against 8.0 GB/s batched over the same slots and the same bytes (1.68x
    /// on the probe, 1.34x inside a 1,032-position walk).
    func residentSlots(
        layer: Int,
        banks: [(
            gateUp: Inkling2DeviceWeights.ExpertBank,
            down: Inkling2DeviceWeights.ExpertBank
        )],
        experts: [Int]
    ) throws -> [(
        buffer: MTLBuffer, baseOffset: Int, address: Inkling2ExpertSlotGeometry.SlotAddress
    )?] {
        var residents = [(
            buffer: MTLBuffer, baseOffset: Int, address: Inkling2ExpertSlotGeometry.SlotAddress
        )?](repeating: nil, count: experts.count)
        guard !expertArenas.isEmpty else { return residents }
        var held = [Bool](repeating: false, count: experts.count)
        // A slot is a byte copy at FIXED strides, so a layer quantized another
        // way needs an arena of its own. The published checkpoint mixes NVFP4 and
        // MXFP8 layers, and a copy at the wrong strides would report hits over
        // the wrong bytes -- so each bank goes to the arena that HOLDS it, and a
        // bank no arena holds is refused (counted) and left on the mmap.
        for (arenaIndex, installed) in expertArenas.enumerated() {
            var indices: [Int] = []
            var requests: [Inkling2ExpertArena.FillRequest] = []
            for (index, bank) in banks.enumerated() where !held[index]
                && installed.geometry.holds(
                    weightRowStride: bank.gateUp.rowStride,
                    scaleRowStride: bank.gateUp.scaleRowStride,
                    downWeightRowStride: bank.down.rowStride,
                    downScaleRowStride: bank.down.scaleRowStride
                ) {
                // A range is only a FILE range when both of the bank's shards
                // had a known origin. Defaulting that to 0 fills the slot from a
                // plausible offset in the wrong place and reports a hit, so an
                // unreadable range is left on the mmap instead.
                guard bank.gateUp.fileOffsetsAreValid, bank.down.fileOffsetsAreValid
                else { continue }
                indices.append(index)
                requests.append(Inkling2ExpertArena.FillRequest(
                    layer: layer, expert: experts[index],
                    gateUpSourceOffset: bank.gateUp.fileWeightOffset,
                    gateUpScaleSourceOffset: bank.gateUp.fileScaleOffset,
                    downSourceOffset: bank.down.fileWeightOffset,
                    downScaleSourceOffset: bank.down.fileScaleOffset
                ))
            }
            guard !requests.isEmpty else { continue }
            for index in indices { held[index] = true }
            if let routingTrace {
                routingTrace.record(
                    arena: arenaIndex, layer: layer, experts: indices.map { experts[$0] }
                )
            }
            let slots = try installed.arena.fill(requests, reader: installed.reader)
            // A bookkeeping-only arena has nowhere to put the bytes: the caller
            // then fills the slots itself, exactly as the serial path allowed.
            guard let buffer = installed.arena.slotBuffer else { continue }
            for (position, index) in indices.enumerated() {
                residents[index] = (
                    buffer,
                    slots[position] * installed.geometry.slotBytes,
                    installed.geometry.slotAddress
                )
            }
        }
        for index in experts.indices where !held[index] {
            expertArenas[0].arena.recordIncompatible()
        }
        if let routingTrace, held.contains(false) {
            // A bank no arena packs: the mixture reads the shard mmap, which no
            // policy can change, so it is recorded and counted, not simulated.
            let bypassed = experts.indices.filter { !held[$0] }.map { experts[$0] }
            routingTrace.record(arena: -1, layer: layer, experts: bypassed)
        }
        return residents
    }

    /// Every routed expert resolved, and the mixture's binding refused when this
    /// device cannot wire it.
    ///
    /// The resolve pass is what makes the guard honest: a resident expert binds
    /// its slot, not the two mmap segments its banks live in, so the two paths
    /// are priced differently. Both are priced AFTER the arena has decided
    /// residency, which is where a miss costs its `pread` -- so the guard never
    /// reports a binding the mixture would not have made.
    func resolveMixture(
        layer: Int, experts: [Int]
    ) throws -> [Inkling2ResolvedExpert] {
        var banks: [(
            gateUp: Inkling2DeviceWeights.ExpertBank,
            down: Inkling2DeviceWeights.ExpertBank
        )] = []
        banks.reserveCapacity(experts.count)
        for expert in experts {
            banks.append((
                try weights.expertBank(.expertW13, layer: layer, expert: expert),
                try weights.expertBank(.expertW2, layer: layer, expert: expert)
            ))
        }
        let residents = try residentSlots(layer: layer, banks: banks, experts: experts)
        var resolved: [Inkling2ResolvedExpert] = []
        resolved.reserveCapacity(experts.count)
        for index in experts.indices {
            resolved.append(Inkling2ResolvedExpert(
                gateUp: banks[index].gateUp, down: banks[index].down,
                resident: residents[index]
            ))
        }
        try guardMixtureBinding(layer: layer, experts: resolved)
        return resolved
    }

    /// The bytes of bank this device will wire in one command buffer.
    ///
    /// `recommendedMaxWorkingSetSize` is Metal's own ceiling for resident
    /// buffers, so it is the line the guards draw rather than a number tuned to
    /// one machine. Measured on a 16 GB M1 Pro: layer 0's mixture binds 17.24 GB
    /// across two segments (8.66 GiB and 8.57 GiB) and reads zeros; each segment
    /// alone reads correctly, so the ceiling is the failure's own boundary and
    /// not an estimate. The dense stages draw the same line -- they bind
    /// segments rather than expert slices, so a segmentation that closes buffers
    /// near `maxBufferLength` can put two of them in one command buffer.
    public var mixtureBindingBudget: UInt64 {
        UInt64(device.recommendedMaxWorkingSetSize)
    }

    /// Prices the segments one DENSE stage's command buffer binds and refuses
    /// them past the device's ceiling.
    ///
    /// Each dense stage resolves its projections inside `gemm`, so the guard
    /// resolves them here first, prices them exactly as the kernels will bind
    /// them, and only then lets the stage encode. The roles passed are one
    /// command buffer's: the attention front and tail are priced separately
    /// because their buffers never coexist, and charging a stage for a binding
    /// it never makes would refuse a graph that runs.
    func guardDenseBinding(
        _ stage: String, roles: [Inkling2TensorRole], layer: Int?
    ) throws {
        var binding = Inkling2MixtureBinding()
        for role in roles {
            let tensor = try weights.tensor(role, layer: layer)
            binding.add(tensor.buffer, label: "the \(role.rawValue) weight")
        }
        try binding.refuse(
            over: mixtureBindingBudget,
            subject: "the \(stage) stage",
            remedy: "a dense stage can only run if the checkpoint's segments are closed "
                + "below this ceiling"
        )
    }

    func guardMixtureBinding(layer: Int, experts: [Inkling2ResolvedExpert]) throws {
        var binding = Inkling2MixtureBinding()
        for expert in experts {
            if let resident = expert.resident {
                binding.add(resident.buffer, label: "one resident slot bank")
            } else {
                binding.add(expert.gateUp.buffer, label: "the w13 bank of layer \(layer)")
                binding.add(expert.gateUp.scaleBuffer, label: "the w13 scales of layer \(layer)")
                binding.add(expert.down.buffer, label: "the w2 bank of layer \(layer)")
                binding.add(expert.down.scaleBuffer, label: "the w2 scales of layer \(layer)")
            }
        }
        try binding.refuse(over: mixtureBindingBudget)
    }

    // MARK: The mixture, addressed by the device

    /// One layer's route table: every expert's slot and its two outer scales, in
    /// expert order.
    ///
    /// The host can build this because a slot and an amax are properties of the
    /// EXPERT, which the host knows at load; only which eight the router picks is
    /// a device value. A dispatch gathers the eight out of this table by the
    /// router's own indices, so the host never reads the selection.
    ///
    /// Nil when no complete fixed-map arena holds this layer, which is the fold's
    /// own gate: an incomplete arena could serve another expert's bytes.
    func mixtureTable(
        layer: Int
    ) throws -> (buffer: MTLBuffer, installed: Inkling2InstalledExpertArena)? {
        guard let installed = canonicalArena(forLayer: layer) else { return nil }
        if let cached = mixtureTables[layer], cached.arenaIndex == installed.arena.capacity {
            return (cached.buffer, installed)
        }
        let count = config.numRoutedExperts
        var entries = [Inkling2RouteEntry](
            repeating: .init(slot: 0, outerGateUp: 1, outerDown: 1), count: count
        )
        let layout = try weights.expertLayout(.expertW13, layer: layer)
        var gateUpAmax: [Float] = []
        var gateUpDenominator: Float = 1
        var downAmax: [Float] = []
        var downDenominator: Float = 1
        if layout.requiresAmaxDenominator {
            gateUpAmax = try weights.amaxTable(.expertW13Amax, layer: layer, experts: count)
            gateUpDenominator = try weights.scalarCompanion(
                .expertW13OuterScaleDenominator, layer: layer
            )
            downAmax = try weights.amaxTable(.expertW2Amax, layer: layer, experts: count)
            downDenominator = try weights.scalarCompanion(
                .expertW2OuterScaleDenominator, layer: layer
            )
        }
        for expert in 0..<count {
            guard let slot = installed.arena.canonicalSlot(layer: layer, expert: expert) else {
                throw Inkling2ForwardError.unsupported(
                    "layer \(layer) expert \(expert) has no fixed slot in its arena"
                )
            }
            entries[expert] = Inkling2RouteEntry(
                slot: UInt32(slot),
                outerGateUp: layout.requiresAmaxDenominator && gateUpDenominator > 0
                    ? gateUpAmax[expert] / gateUpDenominator : 1,
                outerDown: layout.requiresAmaxDenominator && downDenominator > 0
                    ? downAmax[expert] / downDenominator : 1
            )
        }
        let bytes = entries.count * MemoryLayout<Inkling2RouteEntry>.stride
        guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw Inkling2ForwardError.shapeMismatch(
                "a route table of \(bytes) bytes for layer \(layer) was refused"
            )
        }
        entries.withUnsafeBytes { source in
            if let base = source.baseAddress {
                buffer.contents().copyMemory(from: base, byteCount: bytes)
            }
        }
        mixtureTables[layer] = (buffer, installed.arena.capacity)
        return (buffer, installed)
    }

    /// Gathers this visit's plan: the eight table entries the router selected,
    /// each carrying the weight its output is folded in with.
    func encodeRoutePlan(
        encoder: MTLComputeCommandEncoder, table: MTLBuffer,
        workspace: Inkling2DeviceWorkspace, arena: Inkling2ScalarArena
    ) throws {
        let topK = config.numExpertsPerToken
        encoder.setComputePipelineState(try pipeline("inkling_route_plan_f32"))
        encoder.setBuffer(workspace.routeIndices, offset: 0, index: 0)
        encoder.setBuffer(workspace.routeWeights, offset: 0, index: 1)
        encoder.setBuffer(table, offset: 0, index: 2)
        arena.bind(UInt32(topK), to: encoder, index: 3)
        encoder.setBuffer(workspace.routePlan, offset: 0, index: 4)
        Self.bumpDispatch()
        encoder.dispatchThreads(
            MTLSize(width: topK, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
    }

    /// The mixture encoded without the host knowing the routing: the plan, the
    /// eight routes, the post-MLP convolution and the folded residual, all in the
    /// caller's buffer.
    ///
    /// Every arithmetic step is the resolved path's, with the slot base and the
    /// route weight read from the plan instead of bound as constants, and the
    /// expert kernels are the same body instantiated twice.
    @discardableResult
    func encodePlannedMixture(
        encoder: MTLComputeCommandEncoder,
        layer: Int,
        state: Inkling2VisitState,
        installed: Inkling2InstalledExpertArena,
        table: MTLBuffer,
        addsFoldedResidual: Bool,
        workspace: Inkling2DeviceWorkspace,
        deviceHistory: Inkling2DeviceHistoryBinding? = nil,
        arena: Inkling2ScalarArena,
        // Where the expert input sits, in bytes, and which buffer holds it: a
        // chunk driver's slot `p`, which is that position's normed router row
        // (slice 69). Nil keeps the workspace's `attentionInput`.
        expertInputOffset: Int = 0,
        expertInput: MTLBuffer? = nil,
        // The batched loops clear this buffer with an ordered blit fill before
        // the visit encodes; the per-visit walk is waited on, so only it needs
        // the host clear.
        clearsAccumulatorOnHost: Bool = true
    ) throws -> UInt64 {
        let hiddenWidth = config.hiddenSize
        let intermediate = config.moeIntermediateSize
        let topK = config.numExpertsPerToken
        let expertRow = expertInput ?? workspace.attentionInput
        let slotStride = installed.geometry.slotBytes
        let address = installed.geometry.slotAddress
        // The layouts only: expert 0 was resolved twice a visit purely to read
        // them, which the header answers without an expert slice (slice 61).
        let gateUpLayout = try weights.expertLayout(.expertW13, layer: layer)
        let downLayout = try weights.expertLayout(.expertW2, layer: layer)
        guard let slotBuffer = installed.arena.slotBuffer else {
            throw Inkling2ForwardError.unsupported(
                "the arena for layer \(layer) has no slot buffer to address"
            )
        }
        try encodeRoutePlan(encoder: encoder, table: table, workspace: workspace, arena: arena)
        installed.arena.recordDeviceAddresses(topK)
        // The accumulator is `.storageModeShared`. A batched loop (the position
        // loop, the chunk driver) clears it with a blit fill ordered between two
        // visits -- after the previous visit's fold and its history push, before
        // this one's -- and passes `clearsAccumulatorOnHost: false`, because a
        // host write at encode time lands before the GPU runs ANY of the segment
        // and can equally land between those two dispatches. The per-visit walk
        // is waited on between visits, so there the host clear is ordered and
        // stays.
        if clearsAccumulatorOnHost {
            let accumulator = workspace.residualAccumulator.contents()
                .bindMemory(to: Float.self, capacity: hiddenWidth)
            for index in 0..<hiddenWidth { accumulator[index] = 0 }
        }
        if fusesMixtureRoutes {
            // Four dispatches over the whole mixture instead of four per route
            // (slice 56): the route is the grid's y coordinate, the plan is
            // read per threadgroup, and the fold adds the routes in order. The
            // per-route form stays below as the arm this is measured against
            // and as the path a seam can put back.
            try slotExpertRowPlannedRoutes(
                encoder: encoder, slot: slotBuffer,
                plan: workspace.routePlan, slotStride: slotStride,
                address: address, isGateUp: true,
                input: expertRow, output: workspace.expertGateUpRoutes,
                inputOffset: expertInputOffset,
                inputRouteStride: 0, outputRouteStride: 2 * intermediate,
                routeCount: topK,
                rows: 2 * intermediate, logicalColumns: hiddenWidth,
                layout: gateUpLayout, arena: arena
            )
            try softcappedSwiGLUInterleavedRoutes(
                encoder: encoder, gateUp: workspace.expertGateUpRoutes,
                output: workspace.expertIntermediateRoutes,
                intermediate: intermediate, routeCount: topK, arena: arena
            )
            try slotExpertRowPlannedRoutes(
                encoder: encoder, slot: slotBuffer,
                plan: workspace.routePlan, slotStride: slotStride,
                address: address, isGateUp: false,
                input: workspace.expertIntermediateRoutes,
                output: workspace.expertDownRoutes,
                inputRouteStride: intermediate, outputRouteStride: hiddenWidth,
                routeCount: topK,
                rows: hiddenWidth, logicalColumns: intermediate,
                layout: downLayout, arena: arena
            )
            try weightedAccumulatePlannedRoutes(
                encoder: encoder, accumulator: workspace.residualAccumulator,
                source: workspace.expertDownRoutes, plan: workspace.routePlan,
                routeCount: topK, sourceRouteStride: hiddenWidth,
                count: hiddenWidth, arena: arena
            )
        } else {
            for route in 0..<topK {
                try slotExpertRowPlanned(
                    encoder: encoder, slot: slotBuffer,
                    plan: workspace.routePlan, planIndex: route,
                    slotStride: slotStride, address: address, isGateUp: true,
                    input: expertRow, output: workspace.expertGateUp,
                    inputOffset: expertInputOffset,
                    rows: 2 * intermediate, logicalColumns: hiddenWidth,
                    layout: gateUpLayout, arena: arena
                )
                try softcappedSwiGLUInterleaved(
                    encoder: encoder, gateUp: workspace.expertGateUp,
                    output: workspace.expertIntermediate, intermediate: intermediate, arena: arena
                )
                try slotExpertRowPlanned(
                    encoder: encoder, slot: slotBuffer,
                    plan: workspace.routePlan, planIndex: route,
                    slotStride: slotStride, address: address, isGateUp: false,
                    input: workspace.expertIntermediate, output: workspace.expertDown,
                    rows: hiddenWidth, logicalColumns: intermediate,
                    layout: downLayout, arena: arena
                )
                try weightedAccumulatePlanned(
                    encoder: encoder, accumulator: workspace.residualAccumulator,
                    source: workspace.expertDown, plan: workspace.routePlan,
                    planIndex: route, count: hiddenWidth, arena: arena
                )
            }
        }
        try convolve(
            encoder: encoder, state: state, index: 3,
            values: workspace.residualAccumulator, valuesCount: hiddenWidth,
            dynamicInput: [], layer: layer, isFull: false, headDim: config.headDim,
            output: workspace.hidden, deviceHistory: deviceHistory, arena: arena
        )
        if addsFoldedResidual {
            try vectorAdd(
                encoder: encoder, a: workspace.mlpResidual, b: workspace.hidden,
                output: workspace.hidden, count: hiddenWidth, arena: arena
            )
        }
        let gateUpRegion = address.projection(isGateUp: true)
        let downRegion = address.projection(isGateUp: false)
        let perRoute = UInt64(2 * intermediate)
            &* UInt64(gateUpRegion.weightRowStride &+ gateUpRegion.scaleRowStride)
            &+ UInt64(hiddenWidth) &* UInt64(downRegion.weightRowStride &+ downRegion.scaleRowStride)
        return perRoute &* UInt64(topK)
    }

    // MARK: The whole visit

    /// One visit with both halves on the device: the host's own
    /// `Inkling2CPUForward.runVisit` with `attentionHalf` and `mlpHalf` in place
    /// of the two halves it calls.
    ///
    /// The SCHEDULE (the two block-read points, the boundary append, which
    /// residual the mixture is added to, the message gates before the norms) is
    /// transcribed from the host method line for line rather than re-derived:
    /// it is the part the reference is subtle about, and it has exactly one
    /// correct form. Everything this does NOT move -- the block reads, the
    /// message gates, the input norms -- is the host's own code, called on the
    /// same host graph object the device helper was built with.
    ///
    /// `position` is the absolute position, and the visit state it drives is
    /// the sequence's own: after a visit it holds the KV row and the four
    /// convolution histories the host would have left.
    public func runVisit(
        layer: Int,
        pass: Int,
        hidden initial: [Float],
        blockStates: inout [[Float]],
        messages: [[Float]]?,
        position: Int,
        workspace: Inkling2DeviceWorkspace
    ) throws -> (output: [Float], attentionQueries: Int) {
        let profile: Inkling2VisitProfile? = recordsVisitTiming ? visitProfile : nil
        let visitStart = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
        let visitIndex = try host.visitIndex(layer: layer, pass: pass)
        let state = host.states[visitIndex]
        // The host `runVisit` refuses to run on device-owned histories because
        // the rows it holds are a mirror the device has moved past, and this
        // walk is public and `nonisolated`, so a caller can reach it without
        // going through the host guard. Fail closed here for the same reason: a
        // stale tap computes a plausible number, not an error.
        guard !state.historiesAreDeviceOwned else {
            throw Inkling2ForwardError.unsupported(
                "visit \(visitIndex)'s convolution histories belong to the device "
                    + "position loop; write them back before running a device walk"
            )
        }
        let isFull = !config.isLocalLayer(layer)
        let blocks = config.nLayersPerAttnResBlock
        let blockResidual = initial
        let hidden = initial

        // 1. The attention input read, and the message gates on its results.
        var qRead = hidden
        var kRead = hidden
        var vRead = hidden
        var attentionQueries = 0
        if layer > 0 {
            let packed = try weights.hostMatrix(.attnResAttnQuery, layer: layer - 1)
            let queries = try host.unpackRows(packed, count: isFull ? 3 : 1)
            attentionQueries = queries.count
            let reads = host.blockRead(blockStates: blockStates, partial: hidden, queries: queries)
            qRead = reads[0]
            kRead = isFull && reads.count > 1 ? reads[1] : reads[0]
            vRead = isFull && reads.count > 2 ? reads[2] : reads[0]
        }
        // 2. The controller gates and the three input norms. The gates are three
        //    matrix projections the host runs serially while the GPU is idle --
        //    35.04 us each at the published widths -- so they ride the attention
        //    half's own front buffer when the fold is on (slice 47), together
        //    with the norms that read their output. The block read above stays
        //    host-side either way: it is 6.32 us for all three queries, and
        //    moving it would buy nothing the gate does not.
        let gateMessages = foldsMessageGates && messages != nil && messages!.count == 4
            ? Array(messages!.prefix(3))
            : nil
        let queryInput: [Float]
        let keyInput: [Float]
        let valueInput: [Float]
        if gateMessages != nil {
            // The three vectors the projections would have taken are the gate's
            // `current` rows here, and the norms run on the device.
            queryInput = qRead
            keyInput = kRead
            valueInput = vRead
        } else {
            var queryRead = qRead
            var keyRead = kRead
            var valueRead = vRead
            if let messages, messages.count == 4 {
                queryRead = try host.messageGate(role: .controllerAttnDown, layer: layer, current: queryRead, message: messages[0])
                keyRead = try host.messageGate(role: .controllerKDown, layer: layer, current: keyRead, message: messages[1])
                valueRead = try host.messageGate(role: .controllerVDown, layer: layer, current: valueRead, message: messages[2])
            }
            if isFull {
                queryInput = Inkling2Math.rmsNorm(
                    queryRead, gain: try weights.hostMatrix(.qInputNorm, layer: layer), eps: config.rmsNormEps
                )
                keyInput = Inkling2Math.rmsNorm(
                    keyRead, gain: try weights.hostMatrix(.kInputNorm, layer: layer), eps: config.rmsNormEps
                )
                valueInput = Inkling2Math.rmsNorm(
                    valueRead, gain: try weights.hostMatrix(.vInputNorm, layer: layer), eps: config.rmsNormEps
                )
            } else {
                let gain = try weights.hostMatrix(.attnNorm, layer: layer)
                queryInput = Inkling2Math.rmsNorm(queryRead, gain: gain, eps: config.rmsNormEps)
                keyInput = Inkling2Math.rmsNorm(keyRead, gain: gain, eps: config.rmsNormEps)
                valueInput = Inkling2Math.rmsNorm(valueRead, gain: gain, eps: config.rmsNormEps)
            }
        }

        // 3. The attention half, on the device. The MLP front rides its last
        //    buffer when the fold is on (slice 46): every value the front needs
        //    is already a host array here, and the only device value is the
        //    post-attention vector that buffer itself writes.
        let foldsFront = foldsMLPFront
        let mlpStack: [[Float]]
        if layer % blocks == 0 {
            // The boundary append is LOCAL to the MLP read: the walk appends
            // this visit's input after the visit, and the read needs it now.
            mlpStack = blockStates + [blockResidual]
        } else {
            mlpStack = blockStates
        }
        var mlpFrontInputs: Inkling2MLPFrontInputs?
        if foldsFront {
            mlpFrontInputs = Inkling2MLPFrontInputs(
                seed: blockResidual,
                stack: mlpStack,
                message: messages.flatMap { $0.count == 4 ? $0[3] : nil },
                appendsSeed: layer % blocks == 0
            )
        }
        if let profile {
            profile.record(
                stage: .hostPrep,
                wallNanoseconds: DispatchTime.now().uptimeNanoseconds - visitStart,
                buffers: Inkling2StageTiming()
            )
        }
        // The mixture rides this half too when the device can resolve its routing
        // (slice 48): a complete fixed-map arena is the gate, and its absence is
        // the two-commit path rather than a wrong number.
        var foldedMixture: Inkling2AttentionHalfMixture?
        if foldsMixtureIntoAttentionHalf, foldsFront,
           let resolved = try mixtureTable(layer: layer) {
            foldedMixture = Inkling2AttentionHalfMixture(
                installed: resolved.installed, table: resolved.buffer,
                addsFoldedResidual: true
            )
        }
        let attentionOutput = try attentionHalf(
            layer: layer, state: state, queryInput: queryInput, keyInput: keyInput,
            valueInput: valueInput, position: position, workspace: workspace,
            foldsPostAttentionConvolution: true, mlpFront: mlpFrontInputs,
            messageGates: gateMessages.map { Inkling2AttentionGateInputs(messages: $0) },
            mixture: foldedMixture,
            profile: profile
        )
        if foldedMixture != nil {
            // One commit covered both halves, so the mixture half has nothing
            // left to run: its output, its convolution history and the residual
            // add are all inside the attention half's own buffer.
            if let profile {
                profile.closeVisit(
                    wallNanoseconds: DispatchTime.now().uptimeNanoseconds - visitStart,
                    attentionQueries: attentionQueries
                )
            }
            return (attentionOutput, attentionQueries)
        }

        // 4. The post-attention convolution, already run inside the attention
        //    half's last buffer: it read that projection and wrote
        //    `workspace.hidden`, and the history took the pre-convolution value.
        //
        // 5. The residual, the block read and the message gate, whose rule is
        //    `Inkling2Math.blockResidualReadVectorized` over `blockStates` plus
        //    the appended seed. Folded, all three ran in that same buffer and
        //    the host carries none of them.
        let front: Inkling2MLPHalfFront
        if foldsFront {
            front = .folded
        } else {
            let postAttention = readBack(workspace.hidden, count: config.hiddenSize)
            let mlpReadStart = profile == nil ? 0 : DispatchTime.now().uptimeNanoseconds
            let residual = layer % blocks == 0
                ? postAttention
                : zip(blockResidual, postAttention).map(+)
            let mlpPacked = try weights.hostMatrix(.attnResMlpQuery, layer: layer)
            var mlpHidden = host.blockRead(
                blockStates: mlpStack, partial: residual, queries: [mlpPacked]
            )[0]
            if let messages, messages.count == 4 {
                mlpHidden = try host.messageGate(
                    role: .controllerMlpDown, layer: layer, current: mlpHidden, message: messages[3]
                )
            }
            if let profile {
                profile.record(
                    stage: .mlpRead,
                    wallNanoseconds: DispatchTime.now().uptimeNanoseconds - mlpReadStart,
                    buffers: Inkling2StageTiming()
                )
            }
            front = .host(mlpInput: mlpHidden, residual: residual)
        }
        // 6. The MLP half, on the device: the mixture and its convolution, plus
        //    the residual add -- the host's, or a folded front's own dispatch.
        let output = try mlpHalf(
            layer: layer, state: state, front: front,
            workspace: workspace, profile: profile
        )
        if let profile {
            profile.closeVisit(
                wallNanoseconds: DispatchTime.now().uptimeNanoseconds - visitStart,
                attentionQueries: attentionQueries
            )
        }
        return (output, attentionQueries)
    }

    // MARK: The whole position

    /// Copies one visit's histories into the device mirror, when the host has
    /// moved them since the mirror last saw them.
    ///
    /// The rows go in oldest-first at row 0, which is the layout a short
    /// history reads; from there the mirror's own rotation takes over. A host
    /// push, a reset or a rollback clears the state's ownership flag, so this
    /// runs again rather than trusting a rotation the other side invalidated.
    func uploadHistories(
        visit: Int, state: Inkling2VisitState,
        mirror: Inkling2DevicePositionState? = nil
    ) throws {
        let positionState = try mirror ?? positionDeviceState()
        for index in positionState.historyWidths.indices {
            let width = positionState.historyWidth(visit: visit, index: index)
            let depth = positionState.historyDepth
            let rows = state.history(index)
            let count = min(rows.count, depth)
            let mirror = positionState.historyMirrors[visit][index]
            let pointer = mirror.contents().bindMemory(to: Float.self, capacity: depth * width)
            for (row, values) in rows.suffix(count).enumerated() {
                guard values.count >= width else {
                    throw Inkling2ForwardError.shapeMismatch(
                        "history \(index) of visit \(visit) is \(values.count) wide, not \(width)"
                    )
                }
                for column in 0..<width { pointer[row * width + column] = values[column] }
            }
        }
        positionState.noteUploaded(visit: visit, state: state)
        state.noteHistoriesMirrored()
    }

    /// Writes every device-owned convolution history back into its sequence
    /// state, so a HOST visit that follows a device position reads the rows the
    /// device wrote instead of the ones the mirror moved past.
    ///
    /// A call is one 3.8 MB read at the published widths, and it belongs at a
    /// turn boundary -- never between two device positions, which is why the
    /// loop writes back nothing.
    public func syncHistoriesToHost() {
        guard let positionState = positionStateStorage else { return }
        for (visit, state) in host.states.enumerated()
        where visit < positionState.historyMirrors.count && state.historiesAreDeviceOwned {
            positionState.syncHistoryToHost(visit: visit, state: state)
            state.adoptHostHistories()
        }
    }

    /// One position's whole schedule, on ONE command buffer.
    ///
    /// The per-visit walk waits once per visit because the next visit's inputs
    /// are host arrays: the running hidden vector, the residual stack and the
    /// four convolution histories are all values the previous visit's GPU work
    /// produced, so the host cannot encode visit N+1 until visit N has
    /// completed. That wait is the queue pickup a visit pays, and it also puts
    /// every host stage outside the GPU's window.
    ///
    /// This owns those values on the device instead (`Inkling2DevicePositionState`)
    /// and encodes the visits back to back, so the GPU never idles inside a
    /// position and the host's own work rides the buffer's encode. Two stops
    /// remain and both are structural: a pass's cross-pass messages are built
    /// on the host from the previous pass's stack and hidden vector, so the
    /// position is committed as one segment per pass (three in all) and the two
    /// restarts read those two arrays back. Everything else -- the block reads,
    /// the input norms, the boundary append, the snapshot and its restores, the
    /// history pushes -- is a dispatch or a blit.
    ///
    /// Returns the final NORMED hidden row: the output residual read and the
    /// final norm have already run, so the caller's remaining step is the
    /// unembedding.
    public func runPosition(
        _ embedding: [Float],
        position: Int,
        workspace: Inkling2DeviceWorkspace,
        state: Inkling2DevicePositionState? = nil,
        // A prefill hands every position but its last one this `false`: the
        // caller samples from the final position alone, so a position that will
        // never be read must not wait for a read-back nobody makes.
        wantsOutput: Bool = true,
        // Further positions this call should leave room in every KV ring for,
        // so a block grows its rings once instead of reallocating under a
        // buffer that is in flight.
        reserveAhead: Int = 0,
        profile: Inkling2VisitProfile? = nil
    ) throws -> [Float] {
        guard foldsAttentionCommits, computesAttentionStateOnDevice, foldsMLPFront,
              foldsMessageGates, foldsMixtureIntoAttentionHalf,
              !copiesRingsToTheWorkspace else {
            throw Inkling2ForwardError.unsupported(
                "the position loop needs a fully folded visit (slices 45-48) and a "
                    + "device KV ring; turn `foldsPositionSchedule` off to walk with "
                    + "one commit a visit"
            )
        }
        guard embedding.count == config.hiddenSize else {
            throw Inkling2ForwardError.shapeMismatch(
                "the position loop takes a \(config.hiddenSize)-wide embedding, got \(embedding.count)"
            )
        }
        guard position == host.sequence.committedPositions else {
            throw Inkling2ForwardError.unsupported(
                "position \(position) is out of order: this sequence has committed "
                    + "\(host.sequence.committedPositions) positions and a walk appends the next one"
            )
        }
        let steps = try host.schedule()
        let positionState = try state ?? positionDeviceState()
        let hiddenWidth = config.hiddenSize
        let hiddenBytes = hiddenWidth * MemoryLayout<Float>.stride
        let hidden = workspace.hidden
        let coreStart = config.loopCoreStart
        let coreEnd = config.loopCoreEnd
        let block = max(1, config.nLayersPerAttnResBlock)
        let preLoopAppends = (0..<coreStart).reduce(0) { $0 + ($1 % block == 0 ? 1 : 0) }
        // The host's `previousBlocks = blockStates.dropFirst(preLoopBlockCount + 1)`.
        let stackBase = preLoopAppends + 1

        _ = try staging(hidden, embedding)
        positionState.beginPosition()
        positionVisitOutputs.removeAll()

        // Each state's ring has to hold every append this position makes: a
        // growth in the middle of the buffer would copy rows the GPU has not
        // written yet (see `reserveRing`).
        var appendsByVisit: [Int: Int] = [:]
        for step in steps {
            guard case .visit(let layer, let pass) = step.kind else { continue }
            appendsByVisit[try host.visitIndex(layer: layer, pass: pass), default: 0] += 1
        }
        for (visitIndex, state) in host.states.enumerated() {
            guard let appends = appendsByVisit[visitIndex] else { continue }
            switch state.storage {
            case .float32: state.attachRingFactory(fp32RingFactory)
            case .int8: state.attachInt8RingFactory(int8RingFactory)
            }
            let width = state.isFullAttention
                ? config.numKeyValueHeads * config.headDim
                : config.swaNumKeyValueHeads * config.swaHeadDim
            // A ring visit keeps only its WINDOW, so its reservation must not
            // follow `committedPositions` past it: the lazy growth this replaces
            // never did (it asked for `ringCount + 1`, and `ringCount` is
            // capped), and a 32K-position walk would otherwise reserve
            // thousands of rows a windowed state will never hold.
            //
            // `reserveAhead` is a prefill's: a pipelined block must grow every
            // ring BEFORE it encodes its first position, because a growth is a
            // reallocation and the in-flight buffer is bound to the old one.
            let needed = state.committedPositions + appends * (1 + reserveAhead)
            // A local ring never holds more than its window, so ONE chunk of
            // slack is all any driver can use -- the same `ringReserveRows` the
            // memory plan prices and `ensureRingCapacity` caps at, rather than
            // this driver's own `window + appends`.
            let capped = state.isFullAttention
                ? needed
                : min(needed, state.window + Inkling2MemoryPlan.ringReserveRows)
            try state.reserveRing(width: width, rows: capped)
        }

        // The four messages of each message-building pass, by core layer.
        // They are HOST arrays: a pass's messages are a block read over the
        // previous pass's stack and running hidden, and the position loop reads
        // both back at each restart to build them. `messageInput` is that read
        // and nothing else, which is why a device-side form was tried (slice 67)
        // -- it took a position from three segments to one and made the graph
        // disagree with the per-visit walk by 5e-2, so the read-back stays until
        // a form that answers the walk's numbers exists.
        var messages: [[[Float]]?] = Array(repeating: nil, count: max(0, coreEnd - coreStart))
        var passForMessages = 0

        var command: MTLCommandBuffer?
        var arena: Inkling2ScalarArena?
        var segmentStart: UInt64 = 0
        var pendingPushes: [(visit: Int, index: Int, source: MTLBuffer, width: Int)] = []
        var pendingSeed = false
        var pendingAppend = false
        var pendingReads = false

        func openSegment() throws {
            guard let made = queue.makeCommandBuffer() else {
                throw Inkling2ForwardError.unsupported("could not make a command buffer")
            }
            command = made
            arena = scalarArena()
            segmentStart = DispatchTime.now().uptimeNanoseconds
        }
        func closeSegment() throws {
            guard let closing = command else { return }
            let commit = DispatchTime.now().uptimeNanoseconds
            closing.commit()
            let finishedArena = arena
            arena = nil
            command = nil
            let waitBegan = DispatchTime.now().uptimeNanoseconds
            closing.waitUntilCompleted()
            let waitEnded = DispatchTime.now().uptimeNanoseconds
            if let error = closing.error { throw error }
            if let profile {
                var billed = Inkling2StageTiming()
                billed.add(
                    Inkling2BufferClock(encodeStart: segmentStart, commit: commit, buffer: closing),
                    drainNanoseconds: waitEnded - waitBegan
                )
                profile.record(
                    stage: .positionSchedule,
                    wallNanoseconds: waitEnded - segmentStart,
                    buffers: billed
                )
            }
            finishedArena?.clear()
        }
        func withBlit(_ body: (MTLBlitCommandEncoder) throws -> Void) throws {
            guard let command else { return }
            guard let blit = command.makeBlitCommandEncoder() else {
                throw Inkling2ForwardError.unsupported("could not make a blit encoder")
            }
            // A throw between make and end leaves the encoder OPEN, and Metal
            // asserts when it is released -- an assertion, not an error a caller
            // can handle, so it must be ended on every path.
            do {
                try body(blit)
            } catch {
                blit.endEncoding()
                throw error
            }
            blit.endEncoding()
        }
        /// Everything that must be ordered BEFORE the next visit's dispatches:
        /// the previous visit's history pushes, and this visit's seed copy, its
        /// boundary append or its three read rows.
        func flushPending() throws {
            guard !pendingPushes.isEmpty || pendingSeed || pendingAppend || pendingReads else {
                return
            }
            try withBlit { blit in
                for push in pendingPushes {
                    let mirror = positionState.historyMirrors[push.visit][push.index]
                    let row = positionState.historyWriteRow(visit: push.visit, index: push.index)
                    blit.copy(
                        from: push.source, sourceOffset: 0,
                        to: mirror,
                        destinationOffset: row * push.width * MemoryLayout<Float>.stride,
                        size: push.width * MemoryLayout<Float>.stride
                    )
                    positionState.noteDevicePush(visit: push.visit, index: push.index)
                }
                if pendingReads {
                    // Layer 0 reads its own input three times: the host's
                    // `qRead = kRead = vRead = hidden`, written into the rows
                    // the gates and norms read.
                    for index in 0..<3 {
                        blit.copy(
                            from: hidden, sourceOffset: 0,
                            to: workspace.attnReads,
                            destinationOffset: index * hiddenBytes,
                            size: hiddenBytes
                        )
                    }
                }
                if pendingSeed {
                    blit.copy(
                        from: hidden, sourceOffset: 0, to: positionState.seed,
                        destinationOffset: 0, size: hiddenBytes
                    )
                }
                if pendingAppend {
                    blit.copy(
                        from: hidden, sourceOffset: 0, to: positionState.blocks,
                        destinationOffset: positionState.blocksCount * hiddenBytes,
                        size: hiddenBytes
                    )
                    positionState.noteAppend()
                }
                // The two clears the mixture and the front do on the HOST are
                // encode-time writes into shared memory, and a loop's previous
                // visit is still in flight when the next one encodes -- so the
                // GPU saw every one of them before the first visit ran, and
                // eight visits' accumulations landed on one another. Ordering
                // the same clear as a blit is what makes it happen BETWEEN two
                // visits. The copies above read these buffers first, which is
                // why the fills come last.
                blit.fill(
                    buffer: workspace.residualAccumulator,
                    range: 0..<hiddenBytes, value: 0
                )
                if pendingAppend {
                    blit.fill(buffer: workspace.mlpResidual, range: 0..<hiddenBytes, value: 0)
                }
            }
            pendingPushes.removeAll(keepingCapacity: true)
            pendingSeed = false
            pendingAppend = false
            pendingReads = false
        }

        // A reservation advances a visit's ring at ENCODE time and this function
        // throws from a dozen places after the first one. `attentionHalf` gives
        // its OWN row back through a `defer`; the visits this position already
        // completed do not, so a throw would leave the counters claiming rows the
        // loop never wrote -- and the forward survives across turns, so the next
        // turn's resume would attend over a window one row wider than the rows
        // that exist. The chunk driver makes the same promise for the same
        // reason, and both ask the SEQUENCE: a per-visit `rollback` leaves a
        // rejected suffix's taps in the four convolution histories, and on a
        // wrapped ring it cannot restore the window the target begins with.
        let positionStarts = Dictionary(
            uniqueKeysWithValues: host.states.enumerated().map {
                ($0.offset, $0.element.committedPositions)
            }
        )
        var positionCompleted = false
        defer {
            if !positionCompleted, let target = positionStarts.values.min() {
                host.sequence.rollbackOrReset(to: target)
            }
        }
        try openSegment()
        for step in steps {
            switch step.kind {
            case .snapshot:
                // Settled first, the way `.restart` and every visit do it: this
                // is the only blit in the schedule that could leave the previous
                // visit's four history pushes queued BEHIND it, and their row
                // counters (`noteDevicePush`) are host state that advances at
                // flush time. `noteSnapshot` is the step that calls the loop's
                // state fixed, so a push still unsettled here is a mirror whose
                // counters describe rows the snapshot claims are already in
                // place -- and the next reader of that mirror is a convolution
                // that cannot tell a late row from a wrong one.
                try flushPending()
                try withBlit { blit in
                    blit.copy(
                        from: hidden, sourceOffset: 0,
                        to: positionState.snapshotHidden, destinationOffset: 0,
                        size: hiddenBytes
                    )
                    let rows = positionState.blocksCount
                    if rows > 0 {
                        blit.copy(
                            from: positionState.blocks, sourceOffset: 0,
                            to: positionState.snapshotBlocks, destinationOffset: 0,
                            size: rows * hiddenBytes
                        )
                    }
                }
                positionState.noteSnapshot()
            case .restart:
                try flushPending()
                try closeSegment()
                // The messages of the pass about to run come from the pass that
                // just ended, which exists only on the device: two read-backs
                // here buy all of this pass's messages, where the folded visit
                // spent five a visit.
                let previousHidden = readBack(hidden, count: hiddenWidth)
                let rows = positionState.blocksCount
                var previousBlocks: [[Float]] = []
                if rows > stackBase {
                    let pointer = positionState.blocks.contents()
                        .bindMemory(to: Float.self, capacity: rows * hiddenWidth)
                    previousBlocks.reserveCapacity(rows - stackBase)
                    for row in stackBase..<rows {
                        previousBlocks.append(
                            Array(UnsafeBufferPointer(
                                start: pointer + row * hiddenWidth, count: hiddenWidth
                            ))
                        )
                    }
                }
                passForMessages += 1
                for (offset, layer) in (coreStart..<coreEnd).enumerated() {
                    messages[offset] = try host.messageInput(
                        blockStates: previousBlocks, partial: previousHidden,
                        coreIndex: layer - coreStart, pass: passForMessages
                    )
                }
                try openSegment()
                try withBlit { blit in
                    blit.copy(
                        from: positionState.snapshotHidden, sourceOffset: 0,
                        to: hidden, destinationOffset: 0, size: hiddenBytes
                    )
                    let restore = positionState.snapshotCount
                    if restore > 0 {
                        blit.copy(
                            from: positionState.snapshotBlocks, sourceOffset: 0,
                            to: positionState.blocks, destinationOffset: 0,
                            size: restore * hiddenBytes
                        )
                    }
                }
                positionState.restoreSnapshot()
            case .visit(let layer, let pass):
                let visitIndex = try host.visitIndex(layer: layer, pass: pass)
                let state = host.states[visitIndex]
                if !state.historiesAreDeviceOwned || !positionState.isMirrored(visit: visitIndex) {
                    try uploadHistories(
                        visit: visitIndex, state: state, mirror: positionState
                    )
                }
                let isFull = !config.isLocalLayer(layer)
                // The visit's OWN KV row width: what its ring was reserved at,
                // and what the row it wrote actually spans. A sliding visit packs
                // at the SWA geometry, so a history push that took the
                // full-attention width copies past this visit's row and shifts
                // every later row of the mirror by the difference -- and the taps
                // are floats either way, so the convolution corrupts in silence.
                // The published checkpoint makes the two geometries equal, which
                // is exactly why this has to be derived per visit.
                let kvRowWidth = config.kvWidth(forLayer: layer)
                let visitMessages: [[Float]]? = step.buildsMessages
                    ? messages[layer - coreStart]
                    : nil
                // The host's own split: the gates take the first three, the MLP
                // front takes the fourth.
                let gateMessages = visitMessages.map { Array($0.prefix(3)) }
                let mlpMessage = visitMessages.flatMap { $0.count == 4 ? $0[3] : nil }
                let carriesMessages = gateMessages != nil
                pendingSeed = !step.appendsBoundary
                pendingAppend = step.appendsBoundary
                pendingReads = layer == 0
                try flushPending()
                guard let resolved = try mixtureTable(layer: layer) else {
                    throw Inkling2ForwardError.unsupported(
                        "the position loop needs a complete canonical expert arena "
                            + "for layer \(layer); install one with every pair resident"
                    )
                }
                let mixture = Inkling2AttentionHalfMixture(
                    installed: resolved.installed, table: resolved.buffer,
                    addsFoldedResidual: true
                )
                let front = Inkling2MLPFrontDeviceInputs(
                    seed: positionState.seed,
                    stack: positionState.blocks,
                    stackRows: positionState.blocksCount,
                    appendsSeed: step.appendsBoundary,
                    message: mlpMessage
                )
                // A visit's queries are the table of `layer - 1`; layer 0 does
                // no read at all, so the buffer is only there to be legal.
                let queries = layer == 0
                    ? try outputQuery()
                    : try attentionQueryTable(layer: layer)
                // The boundary append is this visit's INPUT, and it is in the
                // stack already because the MLP read needs it. The host appends
                // it AFTER the visit, so the attention's own read sees the stack
                // WITHOUT it: the last row is excluded here, not moved.
                let attentionStackRows = step.appendsBoundary
                    ? positionState.blocksCount - 1
                    : positionState.blocksCount
                let source = Inkling2AttentionInputDeviceSource(
                    stack: positionState.blocks,
                    stackRows: attentionStackRows,
                    partial: hidden,
                    queries: queries,
                    queryCount: layer == 0 ? 0 : 3,
                    messages: gateMessages
                )
                // The four mirrors as they stand BEFORE this visit's push: the
                // convolution reads the previous visits' rows, and the push that
                // adds this one is encoded after the visit.
                let histories = (0..<4).map { index in
                    Inkling2DeviceHistoryBinding(
                        buffer: positionState.historyMirrors[visitIndex][index],
                        baseRow: positionState.historyBase(visit: visitIndex, index: index),
                        rows: positionState.historyRows(visit: visitIndex, index: index),
                        depth: positionState.historyDepth
                    )
                }
                guard let command else {
                    throw Inkling2ForwardError.unsupported(
                        "the position loop lost its command buffer"
                    )
                }
                _ = try attentionHalf(
                    layer: layer, state: state,
                    queryInput: [], keyInput: [], valueInput: [],
                    position: position, workspace: workspace,
                    foldsPostAttentionConvolution: true,
                    mixture: mixture,
                    mlpFrontDevice: front,
                    sharedBuffer: command, sharedArena: arena,
                    deviceSource: source,
                    deviceHistories: histories,
                    returnsHostOutput: false,
                    clearsAccumulatorsOnHost: false
                )
                if let profile {
                    // The visit's cut is gone, so the fold counters are what
                    // keep "the fold engaged on every visit" assertable, and a
                    // closed visit is what a per-visit figure divides by.
                    profile.recordFoldedAttentionHalf()
                    profile.recordFoldedMLPFront()
                    profile.recordFoldedMixture()
                    if carriesMessages { profile.recordFoldedMessageGates() }
                    profile.closeVisit(
                        wallNanoseconds: 0,
                        attentionQueries: layer == 0 ? 0 : (isFull ? 3 : 1)
                    )
                }
                pendingPushes = [
                    (visit: visitIndex, index: 0, source: workspace.key, width: kvRowWidth),
                    (visit: visitIndex, index: 1, source: workspace.value, width: kvRowWidth),
                    (visit: visitIndex, index: 2, source: workspace.projectionOutput, width: hiddenWidth),
                    (visit: visitIndex, index: 3, source: workspace.residualAccumulator, width: hiddenWidth),
                ]
                if positionCommitEveryVisit {
                    try flushPending()
                    try closeSegment()
                    positionVisitOutputs[visitIndex] = readBack(hidden, count: hiddenWidth)
                    try openSegment()
                }
            }
        }
        try flushPending()

        // The final residual read and the final norm, in the segment already
        // open: the caller's only remaining step is the unembedding.
        guard let finalCommand = command, let finalArena = arena else {
            throw Inkling2ForwardError.unsupported("the position loop lost its command buffer")
        }
        guard let encoder = finalCommand.makeComputeCommandEncoder() else {
            throw Inkling2ForwardError.unsupported("could not make a compute encoder")
        }
        // Ended on every path: a throw from the read, the query or the norm
        // weight would otherwise leave the encoder open, and Metal asserts on
        // releasing one -- a Debug-build abort rather than the error the caller
        // can handle. `ended` keeps the success path's end from being a second
        // one, and `closeSegment` still runs after it, never with it open.
        var ended = false
        defer { if !ended { encoder.endEncoding() } }
        try blockRead(
            encoder: encoder, stack: positionState.blocks,
            stackRows: positionState.blocksCount,
            partial: hidden, partialOffset: 0,
            queries: try outputQuery(), queryCount: 1,
            output: workspace.attentionInput, outputOffset: 0, arena: finalArena
        )
        let finalGain = try weights.tensor(.finalNorm, layer: nil)
        try rmsNorm(
            encoder: encoder, input: workspace.attentionInput, inputOffset: 0,
            gain: finalGain.buffer, gainOffset: Int(finalGain.offset),
            output: workspace.projectionOutput, outputOffset: 0,
            width: hiddenWidth, arena: finalArena
        )
        encoder.endEncoding()
        ended = true
        try closeSegment()
        // Every visit wrote all of its rows, so the failure rollback above stands
        // down (this covers both the no-read-back arm and the read-back one).
        positionCompleted = true
        guard wantsOutput else { return [] }
        return readBack(workspace.projectionOutput, count: hiddenWidth)
    }

    // MARK: A block of positions, two in flight

    /// The other half of a block prefill: a workspace and a position mirror
    /// whose only job is to be the position that is NOT currently encoding.
    ///
    /// A prefill's positions are independent -- each has its own hidden vector,
    /// its own residual stack and its own snapshot -- so two of them can share
    /// one schedule only if they share no buffer. The one thing they DO share is
    /// the sequence: the KV rings and the four convolution histories per visit,
    /// and `Inkling2DeviceSequenceMirrors` is what carries those for both.
    private var prefillPartners: (workspace: Inkling2DeviceWorkspace,
                                  mirror: Inkling2DevicePositionState)?

    /// The slot-batched prefill's buffers, built on first use (slice 69): the
    /// eight-row scratch the five shared dispatches address, and the seven
    /// extra in-flight positions a chunk of eight needs.
    var chunkScratchBuffer: Inkling2ChunkScratch?
    var chunkPartnerCache: [(workspace: Inkling2DeviceWorkspace,
                             mirror: Inkling2DevicePositionState)]?
    /// A parity probe: read the running hidden back after every visit, which is
    /// what `positionCommitEveryVisit` does for the per-position loop. Off in
    /// production -- it costs a commit a visit.
    public var recordsChunkVisitOutputs = false
    public var chunkVisitOutputs: [Int: [Float]] = [:]
    /// A price probe: read every position's routing back after each visit, which
    /// is the one fact the host never holds on this path (a whole-set arena
    /// needs no selection to address a slot). Off in production -- it costs a
    /// commit a visit.
    public var recordsChunkRouting = false

    /// A price probe: how many EXTRA times a chunk visit re-encodes each of the
    /// two rails the driver still runs per position, so the slope over the
    /// repetitions is that rail's cost at a real visit's cache state instead of
    /// in an isolated window -- where a small dispatch costs several times what
    /// it costs here (slice 47's 7-9 us against slice 53's 1.0-1.4).
    ///
    /// Both rails are arithmetically IDEMPOTENT, which is what makes the slope
    /// sound without gating a numeric change: `encodeAttentionInputs` re-fills
    /// `attnReads` from the residual stack before the gates read it -- and the
    /// batched arm, whose gate applies IN PLACE, re-runs `encodeAttentionReads`
    /// before each repetition for the same reason -- and the relative/sink pair
    /// recomputes both projections from the normed input. A repetition writes
    /// exactly what the one before it wrote, so the graph's answer cannot move
    /// -- and the probe asserts that rather than assuming it.
    ///
    /// `repeatsChunkRailMask` selects which rail: bit 0 the relative/sink pair,
    /// bit 1 the three controller gates, bit 2 a launch-floor calibration of
    /// twelve trivial dispatches a position. Off in production.
    public var repeatsChunkRails = 0
    public var repeatsChunkRailMask = 0
    public var chunkRouting: [Int: [[Int]]] = [:]

    /// A price probe: how many EXTRA times a WALK visit re-encodes its three
    /// controller gates (slice 75), so the slope over the repetitions is the
    /// gate set's cost at a real visit's cache state.
    ///
    /// This is the same instrument as `repeatsChunkRails`, for a different
    /// reason it has to exist: a walk's gates ride the attention half's own
    /// front command buffer, so no stage window can be booked for them -- the
    /// profile's `attentionFront` bills NO device time on this path at all
    /// (slice 45 folds the half into the tail's buffer) and `attentionTail`'s
    /// window holds the projections, the convolutions, the attention kernel and
    /// the gates together. Slice 74 priced the same nine dispatches at a
    /// chunked position; a decoded position has never had them measured, and
    /// "3.5 ms of a 25.65 ms position" was an inference from the chunk.
    ///
    /// The repetitions write SCRATCH buffers, so `attnReads`, `workspace.attnGate`
    /// and the three normed rows the Q/K/V projections read are exactly what the
    /// unarmed graph leaves: the answer cannot move, and the probe asserts that
    /// against the control's logits rather than assuming it.
    ///
    /// `repeatsVisitGateRegionMask` selects which PIECE is repeated: bit 0 the
    /// rank-wide projection (`gateVector`, three dispatches a visit), bit 1 the
    /// apply and its input norm (`gateApply` + `rmsNorm`, six a visit), bit 2 a
    /// launch-floor calibration of twelve trivial dispatches a visit. Both of
    /// the first two set is the whole gate set in its production order, so the
    /// pieces can be priced against the sum they have to explain. Off in
    /// production.
    public var repeatsVisitGateRegion = 0
    public var repeatsVisitGateRegionMask = 0

    /// The attention half's own repetition probe (slice 76): `K` extra copies of
    /// a PIECE of `attentionHalf`, re-encoded at the end of the visit's single
    /// command buffer.
    ///
    /// Same instrument as `repeatsVisitGateRegion`, for the rest of the half.
    /// The fold that makes the gates unbucketable puts every other piece of the
    /// attention half in the same position: `attentionFront` bills NO device time
    /// and `attentionTail`'s window holds the three Q/K/V projections, both input
    /// convolutions, the relative-states and sink projections, the attention
    /// kernel, the gate multiply and the grouped output together. A window cannot
    /// be booked for a region inside a buffer, so the reading is a slope.
    ///
    /// `repeatsVisitHalfRegionMask` selects the piece: bit 0 the three Q/K/V
    /// projections (three dispatches a visit), bit 1 the two input convolutions
    /// (two, plus one dynamic-tap projection each on a full layer), bit 2 the
    /// three elementwise norms (`l2Clip` on the query, `l2ClipPlain` on the
    /// convolved key, `headNorm` on the convolved value), bit 3 the
    /// relative-states projection, its clip and the sink projection, bit 4 the
    /// attention kernel's split and combine, bit 5 the output gate's projection,
    /// the gate multiply (into scratch) and the grouped output projection, bit 6
    /// a launch-floor calibration of twelve dependent trivial dispatches. The
    /// post-attention convolution is deliberately absent: it writes
    /// `workspace.hidden`, and a repetition after the folded mixture would
    /// overwrite the visit's own answer. Off in production.
    public var repeatsVisitHalfRegion = 0
    public var repeatsVisitHalfRegionMask = 0

    /// The one buffer the half probe writes into: wide enough for the widest
    /// gate multiply the checkpoint runs. Zeroed when it is made, because the
    /// floor arm doubles `hidden` values of it and a buffer of whatever Metal
    /// left behind could double denormals.
    private var visitHalfRepeatScratch: MTLBuffer?

    func visitHalfRepeatBuffers() throws -> MTLBuffer {
        if let existing = visitHalfRepeatScratch { return existing }
        let widest = max(
            config.numAttentionHeads * config.headDim,
            config.swaNumAttentionHeads * config.swaHeadDim
        )
        guard let buffer = device.makeBuffer(
            length: widest * MemoryLayout<Float>.stride, options: .storageModeShared
        ) else {
            throw Inkling2ForwardError.unsupported(
                "could not make the \(widest)-wide attention-half repeat scratch"
            )
        }
        buffer.contents().initializeMemory(as: Float.self, repeating: 0, count: widest)
        visitHalfRepeatScratch = buffer
        return buffer
    }

    /// The three buffers the repeat probe writes into: one rank-wide vector and
    /// two width-wide rows, so a repetition can run the identical dispatches
    /// with the identical shapes and move no answer. Zeroed when it is made,
    /// because the floor arm doubles one of them and a buffer of whatever Metal
    /// left behind could double denormals.
    private var visitGateRepeatScratch: (gate: MTLBuffer, applied: MTLBuffer, normed: MTLBuffer)?

    func visitGateRepeatBuffers() throws -> (gate: MTLBuffer, applied: MTLBuffer, normed: MTLBuffer) {
        if let existing = visitGateRepeatScratch { return existing }
        func make(_ floats: Int) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(
                length: floats * MemoryLayout<Float>.stride, options: .storageModeShared
            ) else {
                throw Inkling2ForwardError.unsupported(
                    "could not make the \(floats)-wide gate-repeat scratch"
                )
            }
            buffer.contents().initializeMemory(
                as: Float.self, repeating: 0, count: floats
            )
            return buffer
        }
        let hidden = config.hiddenSize
        let made = (gate: try make(hidden), applied: try make(hidden), normed: try make(hidden))
        visitGateRepeatScratch = made
        return made
    }

    /// A prefill's second workspace. Built without the KV staging mirror for
    /// the reason `Inkling2DeviceWorkspace.includesKVStaging` gives: a block
    /// binds each visit's own ring, so the mirror is RAM for rows nothing reads.
    func prefillPartner(
        storage: Inkling2KVStorage
    ) throws -> (workspace: Inkling2DeviceWorkspace,
                 mirror: Inkling2DevicePositionState) {
        if let prefillPartners, prefillPartners.workspace.stagedStorage == storage {
            return prefillPartners
        }
        let sequence = try positionDeviceState().sequence
        let partner = try (
            workspace: Inkling2DeviceWorkspace(
                device: device, config: config, stagedPositions: 1,
                storage: storage, includesKVStaging: false
            ),
            mirror: Inkling2DevicePositionState(
                device: device, config: config, sequence: sequence
            )
        )
        prefillPartners = partner
        return partner
    }

    /// Runs a block of positions through the position loop, alternating two
    /// workspaces and two position mirrors.
    ///
    /// The alternation is what a prefill needs to run blocks at all: a block's
    /// positions are independent, so the buffers a position writes must not be
    /// the ones its predecessor wrote, and the two mirrors share the sequence's
    /// history rings because those ARE the sequence's. It is EXACT -- three arms
    /// over 130 chunks of a 1,040-position prompt, bit-identical in every round
    /// (`testAPipelinedPrefillIsTheSerialWalk`) -- and worth nothing on its own
    /// (23.62 against the walk's 23.72 ms/position, 0.4%).
    ///
    /// What it is FOR is the next step: with two workspaces a position's buffer
    /// can be committed and left un-waited while the next one encodes. That
    /// overlap is **2.77-4.09 ms of a 23.6-25.2 ms position (11.7-16.3%, TTFT
    /// 24.7-25.5 -> 21.8-22.0 s per 1,040)** and it is NOT DETERMINISTIC --
    /// over nine alternating rounds it answered the walk bit for bit in four and
    /// diverged in five, by up to 1.2e+01, one chunk at a time, with no arena
    /// evictions, the staging pool fixed and a single command queue. It also
    /// needed a one-segment position, which took the graph 5e-2 away from the
    /// per-visit walk. Both are recorded rather than shipped, so this driver
    /// waits every position.
    ///
    /// `wantsOutput` selects which offsets come back: the caller samples from
    /// the last position of a chunk, and a position nothing reads must not wait
    /// for a read-back nobody makes.
    public func runPositions(
        embeddings: [[Float]],
        positions: [Int],
        workspace: Inkling2DeviceWorkspace,
        storage: Inkling2KVStorage,
        wantsOutput: (Int) -> Bool,
        profile: Inkling2VisitProfile? = nil
    ) throws -> [Int: [Float]] {
        guard embeddings.count == positions.count else {
            throw Inkling2ForwardError.shapeMismatch(
                "a block of \(embeddings.count) embeddings names \(positions.count) positions"
            )
        }
        guard !embeddings.isEmpty else { return [:] }
        // Both storages take the chunk driver (slice 80): an INT8 visit's slot is
        // filled by the same store dispatch the walk encodes, where FP32's is a
        // blit. A chunk's batching is a projection saving and the two forms share
        // every projected rail, so the only thing the storage changes is how the
        // KV row reaches its ring.
        if Self.batchesPrefillProjections {
            // Slice 69: the block is cut into chunks of up to eight positions
            // and each chunk runs ONE schedule with five slot dispatches inside
            // every visit. The arithmetic is the same dot product in a
            // different reduction order, so the answer moves by the same kind
            // of amount the FP8 store's does and the greedy continuation is
            // what is gated.
            var chunked: [Int: [Float]] = [:]
            var start = 0
            while start < positions.count {
                let end = min(start + Inkling2ChunkScratch.slots, positions.count)
                let slice = try runChunkPositions(
                    embeddings: Array(embeddings[start..<end]),
                    positions: Array(positions[start..<end]),
                    workspace: workspace,
                    storage: storage,
                    wantsOutput: { wantsOutput(start + $0) },
                    profile: profile
                )
                for (offset, values) in slice { chunked[start + offset] = values }
                start = end
            }
            return chunked
        }
        let shared = try positionDeviceState()
        let partner = try prefillPartner(storage: storage)
        let workspaces = [workspace, partner.workspace]
        let mirrors = [shared, partner.mirror]
        var results: [Int: [Float]] = [:]
        for (offset, position) in positions.enumerated() {
            let wants = wantsOutput(offset)
            let normed = try runPosition(
                embeddings[offset], position: position,
                workspace: workspaces[offset % 2],
                state: mirrors[offset % 2],
                wantsOutput: wants,
                reserveAhead: positions.count - offset - 1,
                profile: profile
            )
            if wants { results[offset] = normed }
        }
        return results
    }

    /// The post-attention convolution, encoded into a caller's buffer.
    ///
    /// One dispatch, and the wait and the history push belong to the caller:
    /// folded into the attention tail it shares that buffer's single wait, and
    /// index 2's history is not read again until the NEXT visit, so pushing it
    /// after the tail's wait is the same ordering with one commit fewer.
    func encodePostAttentionConvolution(
        encoder: MTLComputeCommandEncoder,
        state: Inkling2VisitState, values: MTLBuffer, valuesCount: Int,
        dynamicInput: [Float], layer: Int,
        output: MTLBuffer,
        deviceHistory: Inkling2DeviceHistoryBinding? = nil,
        arena: Inkling2ScalarArena,
        valuesOffset: Int = 0
    ) throws {
        try convolve(
            encoder: encoder, state: state, index: 2,
            values: values, valuesCount: valuesCount, dynamicInput: dynamicInput,
            layer: layer, isFull: false, headDim: config.headDim,
            output: output, deviceHistory: deviceHistory,
            valuesOffset: valuesOffset, arena: arena
        )
    }

    /// The routing indices as integers, which the host needs to address a bank.
    func readBackIndices(_ buffer: MTLBuffer, count: Int) -> [Int] {
        Array(UnsafeBufferPointer(
            start: buffer.contents().bindMemory(to: UInt32.self, capacity: count), count: count
        )).map(Int.init)
    }

    /// Reads every page of a weight range on the host, one byte per page.
    /// Measurement only: a no-op unless `prefaultsExpertBanks` is set.
    ///
    /// The bytes go into `touchedChecksum` rather than being written back: a
    /// shard is a read-only mapping of the checkpoint, so storing into it is a
    /// bus error, and an unused read would be eliminated. The checksum makes
    /// the loads observable without writing anything.
    nonisolated static func touch(_ buffer: MTLBuffer, offset: UInt64, bytes: UInt64) -> UInt8 {
        guard bytes > 0, offset < UInt64(buffer.length) else { return 0 }
        let length = Int(min(bytes, UInt64(buffer.length) - offset))
        let base = buffer.contents().advanced(by: Int(offset))
        let page = max(1, Int(getpagesize()))
        var checksum: UInt8 = 0
        var index = 0
        while index < length {
            checksum = checksum &+ base.load(fromByteOffset: index, as: UInt8.self)
            index += page
        }
        return checksum
    }
}

nonisolated extension Array {
    /// A bounds-checked read, for a caller that hands four optional bindings and
    /// may hand none.
    subscript(safe index: Int) -> Element? {
        index >= 0 && index < count ? self[index] : nil
    }
}

// MARK: - What a mixture binds

/// One installed arena: its slot layout, the bookkeeping, and the reader that
/// fills a slot from the shard file.
nonisolated public struct Inkling2InstalledExpertArena {
    public let geometry: Inkling2ExpertSlotGeometry
    public let arena: Inkling2ExpertArena
    public let reader: Inkling2ArenaShardReader

    public init(
        geometry: Inkling2ExpertSlotGeometry,
        arena: Inkling2ExpertArena,
        reader: Inkling2ArenaShardReader
    ) {
        self.geometry = geometry
        self.arena = arena
        self.reader = reader
    }

    /// Slots times one slot's bytes: the RAM this arena holds.
    public var bytes: Int { arena.capacity * geometry.slotBytes }
}

/// One routed expert, resolved: its two mmap banks, and the resident slot that
/// will serve it instead when an arena holds it.
///
/// Resolution happens for all eight routings BEFORE the mixture's encoder is
/// used, because the binding guard has to price what the command buffer will
/// bind and a slot fill must not run twice for the same expert.
nonisolated public struct Inkling2ResolvedExpert {
    public let gateUp: Inkling2DeviceWeights.ExpertBank
    public let down: Inkling2DeviceWeights.ExpertBank
    /// `(buffer, byte offset, region address)` of the slot holding this expert,
    /// or nil when the mixture reads the shard mmap for it.
    public let resident: (buffer: MTLBuffer, baseOffset: Int,
                          address: Inkling2ExpertSlotGeometry.SlotAddress)?

    public init(
        gateUp: Inkling2DeviceWeights.ExpertBank,
        down: Inkling2DeviceWeights.ExpertBank,
        resident: (buffer: MTLBuffer, baseOffset: Int,
                   address: Inkling2ExpertSlotGeometry.SlotAddress)?
    ) {
        self.gateUp = gateUp
        self.down = down
        self.resident = resident
    }
}

/// What one mixture command buffer binds, priced the way the driver charges it:
/// every distinct buffer WHOLE, not the slice of it an expert reads.
///
/// A dispatch that binds a bank and its scales binds two buffers, and on a
/// segmented checkpoint those are two segments. The price is therefore the
/// segments' own lengths -- 17.24 GB for layer 0 of the published checkpoint on
/// a 16 GB M1 Pro, which is over `recommendedMaxWorkingSetSize` and, measured,
/// returns ZEROS for every row with no command-buffer error at all (see the
/// plan's Phase 6 slice 19). Segments are deduplicated by buffer identity, so an
/// eight-expert mixture over one layer's two segments is priced once.
nonisolated public struct Inkling2MixtureBinding: Equatable {
    public struct Segment: Equatable, CustomStringConvertible {
        public let label: String
        public let bytes: UInt64
        public var description: String { "\(label) \(Inkling2MixtureBinding.describe(bytes))" }
    }

    public private(set) var segments: [Segment] = []
    private var seen: Set<ObjectIdentifier> = []

    public init() {}

    /// The segments' total, i.e. what the device is asked to wire.
    public var bytes: UInt64 { segments.reduce(0) { $0 + $1.bytes } }

    public mutating func add(_ buffer: MTLBuffer, label: String) {
        guard seen.insert(ObjectIdentifier(buffer)).inserted else { return }
        segments.append(Segment(label: label, bytes: UInt64(buffer.length)))
    }

    /// Refuses a binding past `budget`, naming every segment it would bind.
    ///
    /// `subject` is what the message says was refused -- the mixture of experts,
    /// or one of the dense stages, which bind a projection's segment per command
    /// buffer and fail the same silent way. `remedy` is the clause that follows;
    /// the mixture's is the arena, a dense stage's is a finer segmentation.
    public func refuse(
        over budget: UInt64,
        subject: String = "the expert mixture",
        remedy: String = "an expert arena serves each expert from a slot of its own and "
            + "stays under the line"
    ) throws {
        guard bytes > budget else { return }
        throw Inkling2ForwardError.unsupported(
            "\(subject) would bind \(Self.describe(bytes)) of bank in one command "
                + "buffer (\(segments.map(\.description).joined(separator: " + "))), past the "
                + "\(Self.describe(budget)) this device will wire. A binding that large "
                + "returns zeros for every row and reports no error, so it is refused here "
                + "rather than served as logits; \(remedy)."
        )
    }

    public static func describe(_ bytes: UInt64) -> String {
        let gigabyte = Double(bytes) / 1_073_741_824
        return gigabyte >= 1
            ? String(format: "%.2f GB", gigabyte)
            : String(format: "%.2f MB", Double(bytes) / 1_048_576)
    }
}
