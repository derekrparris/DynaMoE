//
//  Inkling2ChunkDriver.swift
//  DynaMoE
//
//  Phase 7: a prefill chunk of up to eight positions, batched at the five
//  points a visit can share work across positions.
//
//  A prefill position is 23.45-23.63 ms and 48 visits of it are the same
//  schedule a decoded position runs. Six projections in that schedule read a
//  weight once per position: `attn.wq_du`, `attn.wk_dv`, `attn.wv_dv`,
//  `attn.gate_attn`, `attn.wo_ud` and `router.weight`. A chunk of eight
//  positions can read each of them ONCE for all eight, which is what the slot
//  kernels do (`inkling_fp8_block32_gemv_rows8` and `bf16_gemv_rows8`: one
//  threadgroup per output row, eight positions inside).
//
//  Slice 68 priced exactly that at a real visit's cache state: the eight
//  per-position dispatches cost 6.106 ms a position with the surrounding
//  35.8 MB of expert traffic interleaved, the slot form 4.222 -- **1.45x,
//  1.884-1.893 ms of a 23.5 ms position, 8.0-8.1% of time-to-first-token**
//  against 2.42x in a cache-warm window. This file is that build.
//
//  The batching is only possible where the input of the projection exists for
//  every position at once, and that is what fixes the visit's shape:
//
//  1. per position: the three controller gates and the three input norms;
//  2. one slot dispatch each for q, k, v and the output gate, which read the
//     normed rows phase 1 wrote (71.9% of the projection weight bytes);
//  3. per position: the two convolutions, the clips, the attention, the gate
//     multiply, and the push of this position's history rows;
//  4. one slot dispatch for `wo_ud`, which reads the attention's own output;
//  5. per position: the post-attention convolution and the MLP front, then one
//     slot dispatch for the router, then per position the top-k and the
//     mixture.
//
//  The per-position stages between them stay per position, which is why the
//  mixture's own union was left as a separate build -- and slice 70 then priced
//  it and REFUSED it: at a real chunk the routing shares far more than slice 64
//  assumed (27.0 distinct of 64 reads, not 51.6), but the mixture leg is flat in
//  the distinct count (a 0.0002 ms slope from 8 to 64) because 41% of it is the
//  E2M1 decode and 0% is the expert weight load, so reading each distinct expert
//  once is worth 0.8%. The decode was the lever, and slice 71 then measured how
//  much of it a table can take: 1.04-1.07x on the mixture leg, because a load
//  from DEVICE memory costs 84% of the arithmetic it replaces. Slice 72 then
//  moved the same table into threadgroup memory and got 1.22x, which is what
//  says the cost was the address space and not the lookup: the eight magnitudes
//  are staged into SRAM once a dispatch and read one load a value.
//
//  ## The history push is the reason this is a dispatch and not a blit
//
//  A visit's four convolution histories are ONE ring per visit for the whole
//  sequence, pushed once per (position, visit). Position `i`'s convolution
//  reads the last `convKernelSize - 1` pushes, i.e. positions `i-3 ... i-1` at
//  the same visit -- so position `i`'s push must land BEFORE position `i+1`'s
//  convolution and AFTER position `i`'s own. A walk gets that for free by
//  running one position at a time; a chunk runs all eight inside one command
//  buffer, so the push is `inkling_copy_row_f32` encoded between the two. A
//  blit would be the same copy but cannot be encoded inside the compute
//  encoder the convolutions run in.
//
//  ## A quantized slot is the one fill this file cannot blit (slice 80)
//
//  Every other storage fills its KV slot with a blit of the position's FP32 row,
//  which is why the driver refused `int8` until slice 79 gave it a device ring:
//  a byte row has to be quantized per (row, KV head) on the device, so its fill
//  is the same store dispatch the walk encodes (`inkling_kv_store_int8_f32`),
//  one position at a time, into a compute encoder between the convolutions and
//  the attention. The ordering is the blit's and for the blit's reason -- a row
//  staged before the write would be the previous position's -- and quantizing on
//  the host instead would read the row back and re-upload it, i.e. the copy the
//  ring exists to remove. Measured in place: 1.935x at the median round against
//  the INT8 walk, against FP32's 1.710x on the same machine, with its chunk arm
//  12.4% cheaper than FP32's; parity 4.2e-07 on a chunk of one and no greedy
//  token moved over 32 positions.
//

import Foundation
import Metal

/// The eight-slot buffers one chunk visit addresses.
///
/// A slot is one position's row. The five dispatches a chunk batches read and
/// write eight rows of ONE buffer instead of one row of eight, which is the
/// shape the slot kernels take; every per-position stage between them addresses
/// its own row by byte offset.
nonisolated public final class Inkling2ChunkScratch {
    /// Positions one chunk holds. The slot kernels read and write exactly eight
    /// rows, and `gemm` refuses more.
    public static let slots = 8

    /// Phase 1's three normed rows per position.
    public let queryInput: MTLBuffer
    public let keyInput: MTLBuffer
    public let valueInput: MTLBuffer
    /// Phase 2's four projection rows per position.
    public let query: MTLBuffer
    public let key: MTLBuffer
    public let value: MTLBuffer
    public let gate: MTLBuffer
    /// Phase 3's attention output per position, which phase 4 reads.
    public let attention: MTLBuffer
    /// Phase 4's `wo_ud` output per position, which phase 5 reads.
    public let projection: MTLBuffer
    /// Phase 5's normed router input per position, which the router slot
    /// dispatch and the mixture both read.
    public let routerInput: MTLBuffer
    /// Phase 5's router scores per position.
    public let routerScores: MTLBuffer
    /// The two rails a chunk batches (slice 74): the relative states and the
    /// sink logits, one row a position, and the controller gates' own scratch.
    ///
    /// `gateJoined` is `[gate][position][current | message]`, which is the row
    /// `controllers.<gate>.down_weight` projects, so three gates share one
    /// buffer at three byte offsets.
    public let relativeStates: MTLBuffer
    public let sinkLogits: MTLBuffer
    public let gateJoined: MTLBuffer
    public let gateVectors: MTLBuffer
    public let gateForget: MTLBuffer
    public let gateGain: MTLBuffer
    public let gateApplied: MTLBuffer

    public let hiddenBytes: Int
    public let attentionBytes: Int
    public let kvBytes: Int

    public init(device: MTLDevice, config: Inkling2Config) throws {
        let slots = Inkling2ChunkScratch.slots
        hiddenBytes = config.hiddenSize * MemoryLayout<Float>.stride
        // Sized for the WIDER of the two head geometries: a visit's row count is
        // its own layer's, and the two agree on the published checkpoint, but a
        // checkpoint where they did not would pack a sliding layer's rows at a
        // narrower stride than the buffer is indexed by.
        attentionBytes = max(
            config.numAttentionHeads * config.headDim,
            config.swaNumAttentionHeads * config.swaHeadDim
        ) * MemoryLayout<Float>.stride
        kvBytes = max(
            config.numKeyValueHeads * config.headDim,
            config.swaNumKeyValueHeads * config.swaHeadDim
        ) * MemoryLayout<Float>.stride
        func make(_ length: Int, _ label: String) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(
                length: max(length, 16), options: .storageModeShared
            ) else {
                throw Inkling2ForwardError.unsupported(
                    "could not allocate the chunk scratch's \(label)"
                )
            }
            return buffer
        }
        queryInput = try make(slots * hiddenBytes, "query input slots")
        keyInput = try make(slots * hiddenBytes, "key input slots")
        valueInput = try make(slots * hiddenBytes, "value input slots")
        query = try make(slots * attentionBytes, "query slots")
        key = try make(slots * kvBytes, "key slots")
        value = try make(slots * kvBytes, "value slots")
        gate = try make(slots * attentionBytes, "gate slots")
        attention = try make(slots * attentionBytes, "attention slots")
        projection = try make(slots * hiddenBytes, "projection slots")
        routerInput = try make(slots * hiddenBytes, "router input slots")
        routerScores = try make(
            slots * config.numRoutedExperts * MemoryLayout<Float>.stride,
            "router score slots"
        )
        // The batched rails (slice 74). The relative rows are sized for the
        // WIDER head geometry for the reason `attentionBytes` is.
        let relativeRows = max(
            config.numAttentionHeads * config.dRel,
            config.swaNumAttentionHeads * config.dRel
        )
        let sinkRows = max(config.numAttentionHeads, config.swaNumAttentionHeads)
        relativeStates = try make(
            slots * relativeRows * MemoryLayout<Float>.stride, "relative state slots"
        )
        sinkLogits = try make(
            slots * sinkRows * MemoryLayout<Float>.stride, "sink logit slots"
        )
        gateJoined = try make(
            3 * slots * 2 * hiddenBytes, "gate joined slots"
        )
        gateVectors = try make(
            slots * config.gateRank * MemoryLayout<Float>.stride, "gate vector slots"
        )
        gateForget = try make(slots * hiddenBytes, "gate forget slots")
        gateGain = try make(slots * hiddenBytes, "gate gain slots")
        gateApplied = try make(slots * hiddenBytes, "gate applied slots")
    }
}

nonisolated extension Inkling2MetalForward {
    /// Whether a prefill chunk batches the two rails slice 69 left per position
    /// (slice 74): the relative/sink projections and the three controller gates.
    ///
    /// Priced before it was built, in place, by repeating each rail inside the
    /// chunk it runs in (`testWhatTheChunksRemainingRailsCostInPlace`): the
    /// relative/sink rail is **0.366 ms of a 17.3 ms chunked position (2.1%)**
    /// and the controller gates **3.550 ms (20.5%)**, against a measured launch
    /// floor of 1.19 us a dispatch. The gates are the surprise: nine dispatches
    /// a position, each on a grid of 4-36 threadgroups, reading 138 MB a
    /// position at 39 GB/s -- latency-bound rather than launch- or
    /// bandwidth-bound, which is why the count going UP (105 against 72 for
    /// eight positions) does not decide it. `testWhatBatchingTheChunksRailsIsWorthInPlace`
    /// measures what the batch is worth -- **1.072x on a prefill position,
    /// 15.31 -> 14.29 ms, 6.7% of TTFT** -- and this flag is what it ships
    /// behind; off runs slice 69's driver byte for byte.
    public static var batchesChunkRelativeSink = true
    public static var batchesChunkGates = true

    /// Whether a prefill block batches its visits' projections (slice 69).
    ///
    /// Off, `runPositions` runs the per-position loop exactly as slice 67 left
    /// it. On, a block is cut into chunks of up to eight positions and each
    /// chunk runs one schedule with five slot dispatches inside every visit.
    /// The two answer the same numbers: the slot kernel computes the same dot
    /// product as its per-position sibling, so the difference is the reduction
    /// order and nothing else.
    nonisolated(unsafe) public static var batchesPrefillProjections = true

    /// The slot buffers, built on first use: 787 KB at the published widths.
    func chunkScratch() throws -> Inkling2ChunkScratch {
        if let chunkScratchBuffer { return chunkScratchBuffer }
        let scratch = try Inkling2ChunkScratch(device: device, config: config)
        chunkScratchBuffer = scratch
        return scratch
    }

    /// Seven more in-flight positions, so a chunk of eight has a workspace and
    /// a position mirror per position. Slot 0 is always the caller's.
    ///
    /// A workspace stages ONE storage form and `attention` refuses a mismatch by
    /// name, so the cache is keyed on the form it was built for: a forward whose
    /// storage changed would otherwise be served a partner that reads its KV
    /// rows as the other width.
    func chunkPartners(
        count: Int, storage: Inkling2KVStorage
    ) throws -> [(workspace: Inkling2DeviceWorkspace,
                  mirror: Inkling2DevicePositionState)] {
        // A one-position chunk needs no partner at all: slot 0 is the caller's
        // own workspace and mirror. Building the other seven anyway retained
        // their workspaces (each with a 4 MB score dump, the vocabulary-sized
        // head logits, split partials and route buffers) and position mirrors
        // for the executor's life, for a chunk that never indexed one.
        guard count > 0 else { return [] }
        if let chunkPartnerCache, chunkPartnerCache.count >= count,
           chunkPartnerCache.first?.workspace.stagedStorage == storage {
            return Array(chunkPartnerCache.prefix(count))
        }
        let sequence = try positionDeviceState().sequence
        var built: [(workspace: Inkling2DeviceWorkspace,
                     mirror: Inkling2DevicePositionState)] = []
        built.reserveCapacity(Inkling2ChunkScratch.slots - 1)
        for _ in 0..<(Inkling2ChunkScratch.slots - 1) {
            built.append(
                (
                    workspace: try Inkling2DeviceWorkspace(
                        device: device, config: config, stagedPositions: 1,
                        storage: storage, includesKVStaging: false
                    ),
                    mirror: try Inkling2DevicePositionState(
                        device: device, config: config, sequence: sequence
                    )
                )
            )
        }
        chunkPartnerCache = built
        return Array(built.prefix(count))
    }

    /// One row of floats from one buffer to another, at arbitrary offsets.
    func copyRow(
        encoder: MTLComputeCommandEncoder,
        source: MTLBuffer, sourceOffset: Int,
        destination: MTLBuffer, destinationOffset: Int,
        count: Int, arena: Inkling2ScalarArena
    ) throws {
        encoder.setComputePipelineState(try pipeline("inkling_copy_row_f32"))
        encoder.setBuffer(source, offset: sourceOffset, index: 0)
        encoder.setBuffer(destination, offset: destinationOffset, index: 1)
        arena.bind(UInt32(count), to: encoder, index: 2)
        Self.bumpDispatch()
        encoder.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
    }

    /// Pushes one history row and advances the mirror's counter.
    ///
    /// The counter advances at ENCODE time, in encode order, which is what
    /// makes the next position's read see this row: the mirror is a ring and
    /// the convolution reads it by `(baseRow + i) % depth`.
    func pushHistory(
        encoder: MTLComputeCommandEncoder,
        mirror: Inkling2DevicePositionState,
        visit: Int, index: Int,
        source: MTLBuffer, sourceOffset: Int, width: Int,
        arena: Inkling2ScalarArena
    ) throws {
        let row = mirror.historyWriteRow(visit: visit, index: index)
        try copyRow(
            encoder: encoder,
            source: source, sourceOffset: sourceOffset,
            destination: mirror.historyMirrors[visit][index],
            destinationOffset: row * width * MemoryLayout<Float>.stride,
            count: width, arena: arena
        )
        mirror.noteDevicePush(visit: visit, index: index)
    }

    /// Runs a block of one to eight positions as ONE schedule, with the five
    /// dispatches a chunk can share.
    ///
    /// Returns the final NORMED hidden row of every offset `wantsOutput`
    /// accepts, keyed by BLOCK OFFSET -- the same contract as `runPositions`.
    public func runChunkPositions(
        embeddings: [[Float]],
        positions: [Int],
        workspace: Inkling2DeviceWorkspace,
        storage: Inkling2KVStorage,
        wantsOutput: (Int) -> Bool,
        profile: Inkling2VisitProfile? = nil
    ) throws -> [Int: [Float]] {
        let count = embeddings.count
        guard count == positions.count else {
            throw Inkling2ForwardError.shapeMismatch(
                "a chunk of \(count) embeddings names \(positions.count) positions"
            )
        }
        guard count >= 1, count <= Inkling2ChunkScratch.slots else {
            throw Inkling2ForwardError.unsupported(
                "a chunk is one to \(Inkling2ChunkScratch.slots) positions, got \(count)"
            )
        }
        guard foldsAttentionCommits, computesAttentionStateOnDevice, foldsMLPFront,
              foldsMessageGates, foldsMixtureIntoAttentionHalf,
              !copiesRingsToTheWorkspace else {
            throw Inkling2ForwardError.unsupported(
                "the chunk driver needs a fully folded visit (slices 45-48) and a "
                    + "device KV ring; turn `foldsPositionSchedule` off to walk with "
                    + "one commit a visit"
            )
        }
        guard !positionCommitEveryVisit else {
            throw Inkling2ForwardError.unsupported(
                "the chunk driver commits once a pass, so the per-visit read-back "
                    + "`positionCommitEveryVisit` takes is not available"
            )
        }
        // A sequence is built for ONE storage form, and the scratch and partner
        // workspaces below are built for it, so a mixed set is a caller's bug
        // rather than something to patch per visit. Both forms fill their slot
        // here (slice 80): FP32 with a blit, `int8` with the store dispatch
        // slice 79 gave the walk -- a quantized ring cannot be blitted, and
        // quantizing on the host would cost the copy the ring exists to remove.
        guard host.states.allSatisfy({ $0.storage == storage }) else {
            throw Inkling2ForwardError.unsupported(
                "a chunk drives one KV storage form and these visits do not all hold "
                    + storage.rawValue
            )
        }
        let hiddenWidth = config.hiddenSize
        let hiddenBytes = hiddenWidth * MemoryLayout<Float>.stride
        let attentionWidth = config.numAttentionHeads * config.headDim
        let kvWidth = config.numKeyValueHeads * config.headDim
        // A visit's own row widths: the slot buffers are sized for the wider
        // geometry, and a visit packs its rows at its own. The WIDTH is carried
        // beside the byte count because a ring reservation and a history push
        // both take floats, and taking the full-attention width for a sliding
        // visit resizes its ring and over-copies its history -- which the
        // published checkpoint hides, because its two geometries are equal.
        var layerAttentionBytes = attentionWidth * MemoryLayout<Float>.stride
        var layerKvWidth = kvWidth
        var layerKvBytes = kvWidth * MemoryLayout<Float>.stride
        let experts = config.numRoutedExperts
        let topK = config.numExpertsPerToken
        let coreStart = config.loopCoreStart
        let coreEnd = config.loopCoreEnd
        let block = max(1, config.nLayersPerAttnResBlock)
        let preLoopAppends = (0..<coreStart).reduce(0) { $0 + ($1 % block == 0 ? 1 : 0) }
        let stackBase = preLoopAppends + 1

        let steps = try host.schedule()
        let shared = try positionDeviceState()
        let partners = try chunkPartners(count: count - 1, storage: storage)
        let scratch = try chunkScratch()
        var workspaces: [Inkling2DeviceWorkspace] = [workspace]
        var mirrors: [Inkling2DevicePositionState] = [shared]
        for partner in partners {
            workspaces.append(partner.workspace)
            mirrors.append(partner.mirror)
        }

        for index in 0..<count {
            guard embeddings[index].count == hiddenWidth else {
                throw Inkling2ForwardError.shapeMismatch(
                    "the chunk driver takes \(hiddenWidth)-wide embeddings, got "
                        + "\(embeddings[index].count)"
                )
            }
            _ = try staging(workspaces[index].hidden, embeddings[index])
            mirrors[index].beginPosition()
        }

        // Every ring has to hold every append this CHUNK makes: a growth in the
        // middle of a command buffer would copy rows the GPU has not written.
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
            let needed = state.committedPositions + appends * count
            // A LOCAL ring never holds more than its window -- `finishAppend`
            // trims to it on every push -- so `window + ringReserveRows` is all
            // the slack any chunk can use, and it is what the memory plan prices
            // and what `ensureRingCapacity` caps at. Reserving
            // `window + appends * count` laid the ring out past the budget (24
            // rows for a core visit against the 8 priced, ~3.75 MiB across the
            // 30 local visits) for slack no append can reach.
            let capped = state.isFullAttention
                ? needed
                : min(needed, state.window + Inkling2MemoryPlan.ringReserveRows)
            try state.reserveRing(width: width, rows: capped)
        }

        // A reservation advances the ring at ENCODE time, and everything below
        // throws from a dozen places after the first one -- a pipeline lookup, a
        // staging allocation, a guard. `attentionHalf` already gives its own row
        // back through a `defer`; this driver booked one row per position per
        // visit and gave none of them back, so a throw left the counters
        // claiming positions nothing wrote. That bites later rather than here:
        // the forward survives across turns, so the next turn's resume attends
        // over a window one row wider than the rows that exist. Every visit this
        // chunk touched goes back to where it started, on any exit that is not
        // the successful one.
        //
        // The undo is `rollbackOrReset` and not a per-visit `rollback`: a bare
        // truncation leaves a rejected suffix's taps in the four convolution
        // histories, and on a wrapped ring it cannot restore the window its
        // target begins with at all. The sequence is the object that knows both
        // halves, so it is what the failure path asks.
        let chunkStarts = Dictionary(
            uniqueKeysWithValues: host.states.enumerated().map {
                ($0.offset, $0.element.committedPositions)
            }
        )
        var chunkCompleted = false
        defer {
            if !chunkCompleted, let target = chunkStarts.values.min() {
                host.sequence.rollbackOrReset(to: target)
            }
        }

        // Per position: the cross-pass messages, the pass counter, and the
        // three pending blits. The history pushes are NOT pending -- a chunk
        // encodes each one inside the visit that produced it.
        var messages: [[[[Float]]?]] = Array(
            repeating: Array(repeating: nil, count: max(0, coreEnd - coreStart)),
            count: count
        )
        var passForMessages = Array(repeating: 0, count: count)
        var pendingSeed = Array(repeating: false, count: count)
        var pendingAppend = Array(repeating: false, count: count)
        var pendingReads = Array(repeating: false, count: count)

        var results: [Int: [Float]] = [:]
        var command: MTLCommandBuffer?
        var arena: Inkling2ScalarArena?
        var segmentStart: UInt64 = 0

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
                    Inkling2BufferClock(
                        encodeStart: segmentStart, commit: commit, buffer: closing
                    ),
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
        /// The three blits a position defers to the start of its next visit,
        /// plus the two clears of the mixture's and the front's accumulators --
        /// which is why both encoders are called with their host clear off
        /// here: this fill is the ordered clear, theirs would be a host write.
        ///
        /// The clears are the same fix slice 67 made: a host write at encode
        /// time lands before the GPU runs ANY of this segment, so eight
        /// positions' accumulations would land on one another. A blit fill
        /// happens between two positions instead.
        func flushPending(_ index: Int, _ blit: MTLBlitCommandEncoder) {
            if pendingReads[index] {
                for row in 0..<3 {
                    blit.copy(
                        from: workspaces[index].hidden, sourceOffset: 0,
                        to: workspaces[index].attnReads,
                        destinationOffset: row * hiddenBytes, size: hiddenBytes
                    )
                }
            }
            if pendingSeed[index] {
                blit.copy(
                    from: workspaces[index].hidden, sourceOffset: 0,
                    to: mirrors[index].seed, destinationOffset: 0, size: hiddenBytes
                )
            }
            if pendingAppend[index] {
                blit.copy(
                    from: workspaces[index].hidden, sourceOffset: 0,
                    to: mirrors[index].blocks,
                    destinationOffset: mirrors[index].blocksCount * hiddenBytes,
                    size: hiddenBytes
                )
                mirrors[index].noteAppend()
            }
            blit.fill(
                buffer: workspaces[index].residualAccumulator,
                range: 0..<hiddenBytes, value: 0
            )
            if pendingAppend[index] {
                blit.fill(
                    buffer: workspaces[index].mlpResidual,
                    range: 0..<hiddenBytes, value: 0
                )
            }
            pendingSeed[index] = false
            pendingAppend[index] = false
            pendingReads[index] = false
        }

        try openSegment()
        for step in steps {
            switch step.kind {
            case .snapshot:
                guard let command else {
                    throw Inkling2ForwardError.unsupported(
                        "the chunk loop lost its command buffer"
                    )
                }
                guard let blit = command.makeBlitCommandEncoder() else {
                    throw Inkling2ForwardError.unsupported("could not make a blit encoder")
                }
                for index in 0..<count {
                    blit.copy(
                        from: workspaces[index].hidden, sourceOffset: 0,
                        to: mirrors[index].snapshotHidden, destinationOffset: 0,
                        size: hiddenBytes
                    )
                    let rows = mirrors[index].blocksCount
                    if rows > 0 {
                        blit.copy(
                            from: mirrors[index].blocks, sourceOffset: 0,
                            to: mirrors[index].snapshotBlocks, destinationOffset: 0,
                            size: rows * hiddenBytes
                        )
                    }
                    mirrors[index].noteSnapshot()
                }
                blit.endEncoding()
            case .restart:
                try closeSegment()
                // The messages of the pass about to run come from the pass that
                // just ended, which exists only on the device: two read-backs a
                // position buy all of this pass's messages.
                for index in 0..<count {
                    let previousHidden = readBack(workspaces[index].hidden, count: hiddenWidth)
                    let rows = mirrors[index].blocksCount
                    var previousBlocks: [[Float]] = []
                    if rows > stackBase {
                        let pointer = mirrors[index].blocks.contents()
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
                    passForMessages[index] += 1
                    for (offset, layer) in (coreStart..<coreEnd).enumerated() {
                        messages[index][offset] = try host.messageInput(
                            blockStates: previousBlocks, partial: previousHidden,
                            coreIndex: layer - coreStart, pass: passForMessages[index]
                        )
                    }
                }
                try openSegment()
                guard let command else {
                    throw Inkling2ForwardError.unsupported(
                        "the chunk loop lost its command buffer"
                    )
                }
                guard let blit = command.makeBlitCommandEncoder() else {
                    throw Inkling2ForwardError.unsupported("could not make a blit encoder")
                }
                for index in 0..<count {
                    blit.copy(
                        from: mirrors[index].snapshotHidden, sourceOffset: 0,
                        to: workspaces[index].hidden, destinationOffset: 0,
                        size: hiddenBytes
                    )
                    let restore = mirrors[index].snapshotCount
                    if restore > 0 {
                        blit.copy(
                            from: mirrors[index].snapshotBlocks, sourceOffset: 0,
                            to: mirrors[index].blocks, destinationOffset: 0,
                            size: restore * hiddenBytes
                        )
                    }
                    mirrors[index].restoreSnapshot()
                }
                blit.endEncoding()
            case .visit(let layer, let pass):
                let visitIndex = try host.visitIndex(layer: layer, pass: pass)
                let state = host.states[visitIndex]
                if !state.historiesAreDeviceOwned || !mirrors[0].isMirrored(visit: visitIndex) {
                    try uploadHistories(
                        visit: visitIndex, state: state, mirror: mirrors[0]
                    )
                }
                let isFull = !config.isLocalLayer(layer)
                let heads = isFull ? config.numAttentionHeads : config.swaNumAttentionHeads
                let kvHeads = isFull ? config.numKeyValueHeads : config.swaNumKeyValueHeads
                let headDim = isFull ? config.headDim : config.swaHeadDim
                layerAttentionBytes = heads * headDim * MemoryLayout<Float>.stride
                layerKvWidth = config.kvWidth(forLayer: layer)
                layerKvBytes = layerKvWidth * MemoryLayout<Float>.stride
                let relativeRowBytes =
                    heads * config.dRel * MemoryLayout<Float>.stride
                let sinkRowBytes = heads * MemoryLayout<Float>.stride
                let qScale = try weights.tensor(.attnQL2ClipScale, layer: layer)
                let rScale = try weights.tensor(.attnRelL2ClipScale, layer: layer)
                let queries = layer == 0
                    ? try outputQuery()
                    : try attentionQueryTable(layer: layer)
                guard let command else {
                    throw Inkling2ForwardError.unsupported(
                        "the chunk loop lost its command buffer"
                    )
                }
                guard let arena else {
                    throw Inkling2ForwardError.unsupported(
                        "the chunk loop lost its scalar arena"
                    )
                }
                let bank = try stagedConstant(
                    .attnRelLogitsProj, layer: layer,
                    label: "the relative bank", arena: arena
                )
                guard let resolved = try mixtureTable(layer: layer) else {
                    throw Inkling2ForwardError.unsupported(
                        "the chunk driver needs a complete canonical expert arena for "
                            + "layer \(layer); install one with every pair resident"
                    )
                }
                try guardDenseBinding(
                    "attention front",
                    roles: [.attnWqDu, .attnWkDv, .attnWvDv], layer: layer
                )
                try guardDenseBinding(
                    "attention tail", roles: [.attnGate, .attnWoUd], layer: layer
                )
                // The block's controller messages, staged ONCE for the visit
                // when the gate rail is batched: the arena's own staging keeps
                // them alive until this segment's wait, and one copy of
                // `slots x 3` rows replaces eight private stagings and eight
                // scalar fill loops.
                //
                // Staged BEFORE the blit encoder exists, because this can throw
                // (a short message, a refused staging) and an encoder left open
                // by a throw blocks every later one on the command buffer.
                var blockMessages: MTLBuffer?
                if Self.batchesChunkGates, step.buildsMessages, count > 0,
                   let first = messages.first, let firstVisit = first[safe: layer - coreStart],
                   firstVisit?.count ?? 0 >= 3 {
                    var flat = [Float](repeating: 0, count: count * 3 * hiddenWidth)
                    for position in 0..<count {
                        guard let rows = messages[position][safe: layer - coreStart] ?? nil,
                              rows.count >= 3 else {
                            throw Inkling2ForwardError.shapeMismatch(
                                "position \(position) has no controller messages at layer \(layer)"
                            )
                        }
                        for gate in 0..<3 {
                            guard rows[gate].count >= hiddenWidth else {
                                throw Inkling2ForwardError.shapeMismatch(
                                    "a controller message is \(rows[gate].count) wide, not \(hiddenWidth)"
                                )
                            }
                            let base = (position * 3 + gate) * hiddenWidth
                            flat.replaceSubrange(
                                base..<(base + hiddenWidth), with: rows[gate][0..<hiddenWidth]
                            )
                        }
                    }
                    guard let staged = arena.make(staging: flat) else {
                        throw Inkling2ForwardError.unsupported(
                            "could not stage the block's controller messages"
                        )
                    }
                    blockMessages = staged
                }
                guard let blit = command.makeBlitCommandEncoder() else {
                    throw Inkling2ForwardError.unsupported("could not make a blit encoder")
                }
                for index in 0..<count {
                    pendingSeed[index] = !step.appendsBoundary
                    pendingAppend[index] = step.appendsBoundary
                    pendingReads[index] = layer == 0
                    flushPending(index, blit)
                }
                blit.endEncoding()
                var open: MTLComputeCommandEncoder? = command.makeComputeCommandEncoder()
                guard open != nil else {
                    throw Inkling2ForwardError.unsupported("could not make a compute encoder")
                }
                defer { open?.endEncoding() }
                // This position's row in every visit's ring. The append is a
                // BLIT for FP32 and a STORE DISPATCH for `int8` (slice 80), and
                // either way it has to land between the convolutions that
                // produce the row and the attention that reads it, so the visit
                // runs as front / append / tail.
                var reservations: [(slot: Int, base: Int, rows: Int, windowStart: Int)] = []
                var attentionRings: [Inkling2FP32Ring?] = []
                var attentionInt8Rings: [Inkling2INT8Ring?] = []
                do {
                    let encoder = open!
                    // 1. The gates and the input norms, per position.
                    for index in 0..<count {
                        let visitMessages: [[Float]]? = step.buildsMessages
                            ? messages[index][layer - coreStart]
                            : nil
                        let gateMessages = visitMessages.map { Array($0.prefix(3)) }
                        let attentionStackRows = step.appendsBoundary
                            ? mirrors[index].blocksCount - 1
                            : mirrors[index].blocksCount
                        let source = Inkling2AttentionInputDeviceSource(
                            stack: mirrors[index].blocks,
                            stackRows: attentionStackRows,
                            partial: workspaces[index].hidden,
                            queries: queries,
                            queryCount: layer == 0 ? 0 : 3,
                            messages: gateMessages
                        )
                        // A price probe's repetitions (slice 74). Every
                        // repetition re-runs the reads before it gates, so the
                        // work is the same each time and arming the knob cannot
                        // move the graph's answer.
                        let gateRepeats = (repeatsChunkRailMask & 2) != 0
                            ? repeatsChunkRails : 0
                        if blockMessages != nil {
                            // The batched rail: every position's reads here, and
                            // the block's gates once, after the loop.
                            try encodeAttentionReads(
                                encoder: encoder, source: source,
                                workspace: workspaces[index], arena: arena
                            )
                            for _ in 0..<gateRepeats {
                                // The apply writes `attnReads` IN PLACE, so a
                                // repetition that did not refill them would gate
                                // the already-gated row and write the norms of
                                // the wrong vector into scratch. Refilling makes
                                // each repetition the same work: the slope
                                // prices a read plus a gate, not the gate alone.
                                try encodeAttentionReads(
                                    encoder: encoder, source: source,
                                    workspace: workspaces[index], arena: arena
                                )
                                try encodeAttentionGates(
                                    encoder: encoder, layer: layer, isFull: isFull,
                                    messages: source.messages ?? [],
                                    workspace: workspaces[index], arena: arena,
                                    stagesPrivately: true, slotBase: index * hiddenBytes,
                                    slotOutputs: [
                                        scratch.queryInput, scratch.keyInput, scratch.valueInput
                                    ]
                                )
                            }
                        } else {
                            // `encodeAttentionInputs` refills `attnReads` itself,
                            // so this arm is idempotent by construction.
                            for _ in 0...gateRepeats {
                                try encodeAttentionInputs(
                                    encoder: encoder, layer: layer, isFull: isFull,
                                    source: source, workspace: workspaces[index], arena: arena,
                                    slotBase: index * hiddenBytes,
                                    slotOutputs: [
                                        scratch.queryInput, scratch.keyInput, scratch.valueInput
                                    ]
                                )
                            }
                        }
                        let floorRepeats = (repeatsChunkRailMask & 4) != 0
                            ? repeatsChunkRails : 0
                        for _ in 0..<floorRepeats {
                            for _ in 0..<12 {
                                // `scratch.attention` is written by phase 3 before
                                // anything reads it, so doubling it here moves no
                                // answer -- which is what lets the floor arm be a
                                // calibration instead of a different graph.
                                try vectorAdd(
                                    encoder: encoder,
                                    a: scratch.attention, b: scratch.attention,
                                    output: scratch.attention,
                                    count: hiddenWidth, arena: arena
                                )
                            }
                        }
                    }

                    // 1b. The block's three controller gates, in nine
                    //     weight-stationary dispatches instead of nine a
                    //     position (slice 74).
                    if let blockMessages {
                        try encodeBlockGates(
                            encoder: encoder, layer: layer, isFull: isFull,
                            messages: blockMessages, workspaces: workspaces,
                            joined: scratch.gateJoined, vectors: scratch.gateVectors,
                            forget: scratch.gateForget, gain: scratch.gateGain,
                            applied: scratch.gateApplied,
                            outputs: [
                                scratch.queryInput, scratch.keyInput, scratch.valueInput
                            ],
                            slotBase: 0, arena: arena
                        )
                    }
                    // `blockMessages` is nil when the seam is off or the visit
                    // carries no controller messages, and either way the
                    // per-position loop above already wrote the three normed
                    // rows. The two must NOT be spelled with one name: this
                    // branch was once `if gateMessages != nil`, which the loop's
                    // own host array shadowed, so the seam off skipped the gates
                    // entirely and the A/B compared a graph against itself.

                    // 2. q, k, v and the output gate, one dispatch each for the
                    //    whole chunk.
                    try gemm(
                        encoder: encoder, role: .attnWqDu, layer: layer,
                        input: scratch.queryInput, inputOffset: 0,
                        output: scratch.query, outputOffset: 0,
                        rows: heads * headDim, columns: hiddenWidth,
                        positions: count, arena: arena
                    )
                    try gemm(
                        encoder: encoder, role: .attnWkDv, layer: layer,
                        input: scratch.keyInput, inputOffset: 0,
                        output: scratch.key, outputOffset: 0,
                        rows: kvHeads * headDim, columns: hiddenWidth,
                        positions: count, arena: arena
                    )
                    try gemm(
                        encoder: encoder, role: .attnWvDv, layer: layer,
                        input: scratch.valueInput, inputOffset: 0,
                        output: scratch.value, outputOffset: 0,
                        rows: kvHeads * headDim, columns: hiddenWidth,
                        positions: count, arena: arena
                    )
                    try gemm(
                        encoder: encoder, role: .attnGate, layer: layer,
                        input: scratch.queryInput, inputOffset: 0,
                        output: scratch.gate, outputOffset: 0,
                        rows: heads * headDim, columns: hiddenWidth,
                        positions: count, arena: arena
                    )
                    // 2b. The relative/sink rail, once for the chunk (slice 74):
                    //     two weight-stationary dispatches where eight positions
                    //     issued sixteen. Both project the NORMED input phase 1
                    //     wrote, and the clip between them stays per position
                    //     below because `tau` is each position's own.
                    if Self.batchesChunkRelativeSink {
                        try gemm(
                            encoder: encoder, role: .attnWrDu, layer: layer,
                            input: scratch.queryInput, inputOffset: 0,
                            output: scratch.relativeStates, outputOffset: 0,
                            rows: heads * config.dRel, columns: hiddenWidth,
                            positions: count, arena: arena
                        )
                        try gemm(
                            encoder: encoder, role: .attnSinkProj, layer: layer,
                            input: scratch.queryInput, inputOffset: 0,
                            output: scratch.sinkLogits, outputOffset: 0,
                            rows: heads, columns: hiddenWidth,
                            positions: count, arena: arena
                        )
                    }

                    // 3a. Everything the projections feed up to the KV row, per
                    //     position, with each position's history push between it
                    //     and the next one.
                    for index in 0..<count {
                        let workspace = workspaces[index]
                        let mirror = mirrors[index]
                        let queryOffset = index * layerAttentionBytes
                        let kvOffset = index * layerKvBytes
                        let inputOffset = index * hiddenBytes
                        let tau = isFull
                            ? Inkling2Math.logScale(
                                position: positions[index], alpha: config.logScalingAlpha,
                                floor: config.logScalingNFloor
                            )
                            : 1
                        try l2Clip(
                            encoder: encoder, vector: scratch.query,
                            vectorOffset: queryOffset,
                            scale: qScale.buffer, scaleOffset: Int(qScale.offset),
                            headDim: headDim, heads: heads,
                            threshold: config.qkL2ClipThreshold, tau: tau, arena: arena
                        )
                        let keyHistory = Inkling2DeviceHistoryBinding(
                            buffer: mirror.historyMirrors[visitIndex][0],
                            baseRow: mirror.historyBase(visit: visitIndex, index: 0),
                            rows: mirror.historyRows(visit: visitIndex, index: 0),
                            depth: mirror.historyDepth
                        )
                        try convolve(
                            encoder: encoder, state: state, index: 0,
                            values: scratch.key, valuesCount: kvHeads * headDim,
                            dynamicInput: [], layer: layer, isFull: isFull, headDim: headDim,
                            output: workspace.convolvedKey,
                            dynamicInputBuffer: scratch.keyInput,
                            dynamicTapsBuffer: workspace.convTaps,
                            dynamicInputWidth: hiddenWidth,
                            deviceHistory: keyHistory,
                            valuesOffset: kvOffset, dynamicInputOffset: inputOffset,
                            arena: arena
                        )
                        try l2ClipPlain(
                            encoder: encoder, vector: workspace.convolvedKey,
                            headDim: headDim, heads: kvHeads,
                            threshold: config.qkL2ClipThreshold, arena: arena
                        )
                        let valueHistory = Inkling2DeviceHistoryBinding(
                            buffer: mirror.historyMirrors[visitIndex][1],
                            baseRow: mirror.historyBase(visit: visitIndex, index: 1),
                            rows: mirror.historyRows(visit: visitIndex, index: 1),
                            depth: mirror.historyDepth
                        )
                        try convolve(
                            encoder: encoder, state: state, index: 1,
                            values: scratch.value, valuesCount: kvHeads * headDim,
                            dynamicInput: [], layer: layer, isFull: isFull, headDim: headDim,
                            output: workspace.convolvedValue,
                            dynamicInputBuffer: scratch.valueInput,
                            dynamicTapsBuffer: workspace.convTaps,
                            dynamicInputWidth: hiddenWidth,
                            deviceHistory: valueHistory,
                            valuesOffset: kvOffset, dynamicInputOffset: inputOffset,
                            arena: arena
                        )
                        try headNorm(
                            encoder: encoder, vector: workspace.convolvedValue,
                            headDim: headDim, heads: kvHeads, arena: arena
                        )
                        // The relative states and the sink logits are projections
                        // of the NORMED input, which the slot dispatch produced.
                        // A price probe's repetitions re-derive both from that
                        // input, so the group is idempotent (slice 74).
                        let relativeRepeats = (repeatsChunkRailMask & 1) != 0
                            ? repeatsChunkRails : 0
                        if Self.batchesChunkRelativeSink {
                            // Phase 2b issued the block's two projections; what is
                            // per position here is the clip, because `tau` is
                            // this position's own. A probe repeat re-derives both
                            // projections first, so the group stays idempotent.
                            for _ in 0..<relativeRepeats {
                                try gemm(
                                    encoder: encoder, role: .attnWrDu, layer: layer,
                                    input: scratch.queryInput, inputOffset: inputOffset,
                                    output: workspace.relativeStates, outputOffset: 0,
                                    rows: heads * config.dRel, columns: hiddenWidth, arena: arena
                                )
                                try gemm(
                                    encoder: encoder, role: .attnSinkProj, layer: layer,
                                    input: scratch.queryInput, inputOffset: inputOffset,
                                    output: workspace.sinkLogits, outputOffset: 0,
                                    rows: heads, columns: hiddenWidth, arena: arena
                                )
                            }
                            try l2Clip(
                                encoder: encoder, vector: scratch.relativeStates,
                                vectorOffset: index * relativeRowBytes,
                                scale: rScale.buffer, scaleOffset: Int(rScale.offset),
                                headDim: config.dRel, heads: heads,
                                threshold: config.relL2ClipThreshold, tau: tau, arena: arena
                            )
                        } else {
                            for _ in 0...relativeRepeats {
                                try gemm(
                                    encoder: encoder, role: .attnWrDu, layer: layer,
                                    input: scratch.queryInput, inputOffset: inputOffset,
                                    output: workspace.relativeStates, outputOffset: 0,
                                    rows: heads * config.dRel, columns: hiddenWidth, arena: arena
                                )
                                try l2Clip(
                                    encoder: encoder, vector: workspace.relativeStates,
                                    vectorOffset: 0,
                                    scale: rScale.buffer, scaleOffset: Int(rScale.offset),
                                    headDim: config.dRel, heads: heads,
                                    threshold: config.relL2ClipThreshold, tau: tau, arena: arena
                                )
                                try gemm(
                                    encoder: encoder, role: .attnSinkProj, layer: layer,
                                    input: scratch.queryInput, inputOffset: inputOffset,
                                    output: workspace.sinkLogits, outputOffset: 0,
                                    rows: heads, columns: hiddenWidth, arena: arena
                                )
                            }
                        }
                        // This position's row in every visit's ring: a chunk
                        // appends one row per position inside one visit, so the
                        // row count and the window start are per position.
                        // The budget is checked first: past `maxRows` the ring
                        // cannot grow and the append would alias its oldest
                        // slot with no error (the host chunk refuses in
                        // `checkCapacity`).
                        if state.isAtCapacity {
                            throw Inkling2ForwardError.unsupported(
                                "position \(state.committedPositions) is past the KV budget: this "
                                    + "visit holds \(state.committedPositions) positions and the plan "
                                    + "provisions \(state.maxRows ?? 0). Start a new conversation or "
                                    + "raise the context budget."
                            )
                        }
                        guard let reservation = try state.reserveRingAppend(width: layerKvWidth) else {
                            throw Inkling2ForwardError.unsupported(
                                "the reserved KV row has no Metal ring to write it into"
                            )
                        }
                        switch state.storage {
                        case .float32:
                            guard let ring = state.fp32Ring,
                                  ring.owner is Inkling2DeviceRingOwner else {
                                throw Inkling2ForwardError.unsupported(
                                    "the reserved KV row has no Metal ring to write it into"
                                )
                            }
                            attentionRings.append(ring)
                            attentionInt8Rings.append(nil)
                        case .int8:
                            guard let ring = state.int8Ring,
                                  ring.owner is Inkling2DeviceINT8RingOwner else {
                                throw Inkling2ForwardError.unsupported(
                                    "the reserved INT8 KV row has no Metal ring to store it into"
                                )
                            }
                            attentionRings.append(nil)
                            attentionInt8Rings.append(ring)
                        }
                        reservations.append((
                            slot: reservation.slot, base: reservation.base,
                            rows: reservation.rows, windowStart: state.windowStart
                        ))
                        // The push the NEXT position's convolution reads.
                        try pushHistory(
                            encoder: encoder, mirror: mirror, visit: visitIndex, index: 0,
                            source: scratch.key, sourceOffset: kvOffset,
                            width: layerKvWidth, arena: arena
                        )
                        try pushHistory(
                            encoder: encoder, mirror: mirror, visit: visitIndex, index: 1,
                            source: scratch.value, sourceOffset: kvOffset,
                            width: layerKvWidth, arena: arena
                        )
                    }
                }
                // Nil, not just ended: the `defer` above ends whatever is
                // still open at exit, so leaving the ended encoder in place
                // would end it a second time on any throw below -- and a
                // double-ended encoder is a Metal assertion abort, not a
                // Swift error a caller could recover from.
                open?.endEncoding()
                open = nil

                // 3b. The new KV rows, into the slot the reservation named. A row
                //     staged before the write would be the previous position's,
                //     because the attention below reads the ring -- so the fill
                //     has to land here, between the convolutions and the
                //     attention.
                //
                //     FP32 is a blit (the per-position loop's own form). `int8`
                //     CANNOT be: the row has to be quantized per (row, head) on
                //     the device, so it is the same store dispatch slice 79 gave
                //     the walk, one position at a time, ordered before the
                //     attention by the encoder that carries it. Quantizing on
                //     the host instead would read the row back and re-upload it,
                //     which is the copy the ring exists to remove.
                //
                //     Both arms resolve everything they can REFUSE before they
                //     make an encoder: an encoder left open by a throw blocks
                //     every later one on the command buffer, and the failure
                //     then surfaces as a Metal assertion somewhere else.
                let kvRowBytes = layerKvBytes
                switch storage {
                case .float32:
                    let deviceRings = try (0..<count).map { index -> Inkling2DeviceRingOwner in
                        guard let deviceRing =
                                attentionRings[index]?.owner as? Inkling2DeviceRingOwner else {
                            throw Inkling2ForwardError.unsupported(
                                "the reserved KV row has no Metal ring to write it into"
                            )
                        }
                        return deviceRing
                    }
                    guard let blit = command.makeBlitCommandEncoder() else {
                        throw Inkling2ForwardError.unsupported("could not make a blit encoder")
                    }
                    for index in 0..<count {
                        let deviceRing = deviceRings[index]
                        blit.copy(
                            from: workspaces[index].convolvedKey, sourceOffset: 0,
                            to: deviceRing.keys,
                            destinationOffset: reservations[index].slot * kvRowBytes,
                            size: kvRowBytes
                        )
                        blit.copy(
                            from: workspaces[index].convolvedValue, sourceOffset: 0,
                            to: deviceRing.values,
                            destinationOffset: reservations[index].slot * kvRowBytes,
                            size: kvRowBytes
                        )
                    }
                    blit.endEncoding()
                case .int8:
                    let rings = try (0..<count).map { index -> Inkling2INT8Ring in
                        guard let ring = attentionInt8Rings[index] else {
                            throw Inkling2ForwardError.unsupported(
                                "the reserved INT8 KV row has no Metal ring to store it into"
                            )
                        }
                        return ring
                    }
                    guard let store = command.makeComputeCommandEncoder() else {
                        throw Inkling2ForwardError.unsupported(
                            "could not make a compute encoder"
                        )
                    }
                    // The store can still throw inside the loop (a staging
                    // refusal), so the encoder is ended by scope rather than by
                    // the last statement.
                    defer { store.endEncoding() }
                    for index in 0..<count {
                        try encodeInt8KVStore(
                            encoder: store,
                            convolvedKey: workspaces[index].convolvedKey,
                            convolvedValue: workspaces[index].convolvedValue,
                            ring: rings[index], slot: reservations[index].slot, arena: arena
                        )
                    }
                }

                open = command.makeComputeCommandEncoder()
                guard open != nil else {
                    throw Inkling2ForwardError.unsupported("could not make a compute encoder")
                }
                do {
                    let encoder = open!
                    // 3c. The attention, which reads the rows just written, and
                    //     the output gate.
                    for index in 0..<count {
                        let workspace = workspaces[index]
                        let queryOffset = index * layerAttentionBytes
                        try attention(
                            encoder: encoder, workspace: workspace, state: state,
                            rows: reservations[index].rows,
                            ring: attentionRings[index],
                            int8Ring: attentionInt8Rings[index],
                            ringMapping: (
                                slot: reservations[index].base, slots: state.ringSlots
                            ),
                            position: positions[index],
                            relative: Self.batchesChunkRelativeSink
                                ? scratch.relativeStates : workspace.relativeStates,
                            bank: bank,
                            sink: Self.batchesChunkRelativeSink
                                ? scratch.sinkLogits : workspace.sinkLogits,
                            output: scratch.attention, arena: arena,
                            relativeOffset: Self.batchesChunkRelativeSink
                                ? index * relativeRowBytes : 0,
                            sinkOffset: Self.batchesChunkRelativeSink
                                ? index * sinkRowBytes : 0,
                            queryOffset: queryOffset, outputOffset: queryOffset,
                            windowStartOverride: reservations[index].windowStart,
                            queryBuffer: scratch.query
                        )
                        try gateMultiply(
                            encoder: encoder, output: scratch.attention,
                            gate: scratch.gate,
                            count: heads * headDim, arena: arena,
                            outputOffset: queryOffset, gateOffset: queryOffset
                        )
                    }

                    // 4. The grouped output projection, once for the chunk.
                    try gemm(
                        encoder: encoder, role: .attnWoUd, layer: layer,
                        input: scratch.attention, inputOffset: 0,
                        output: scratch.projection, outputOffset: 0,
                        rows: hiddenWidth, columns: heads * headDim,
                        positions: count, arena: arena
                    )

                    // 5. The post-attention convolution, the MLP front and the
                    //    router, then the top-k and the mixture per position.
                    for index in 0..<count {
                        let workspace = workspaces[index]
                        let mirror = mirrors[index]
                        let projectionOffset = index * hiddenBytes
                        let visitMessages: [[Float]]? = step.buildsMessages
                            ? messages[index][layer - coreStart]
                            : nil
                        let mlpMessage = visitMessages.flatMap { $0.count == 4 ? $0[3] : nil }
                        let projectionHistory = Inkling2DeviceHistoryBinding(
                            buffer: mirror.historyMirrors[visitIndex][2],
                            baseRow: mirror.historyBase(visit: visitIndex, index: 2),
                            rows: mirror.historyRows(visit: visitIndex, index: 2),
                            depth: mirror.historyDepth
                        )
                        try encodePostAttentionConvolution(
                            encoder: encoder, state: state,
                            values: scratch.projection, valuesCount: hiddenWidth,
                            dynamicInput: [], layer: layer, output: workspace.hidden,
                            deviceHistory: projectionHistory, arena: arena,
                            valuesOffset: projectionOffset
                        )
                        try pushHistory(
                            encoder: encoder, mirror: mirror, visit: visitIndex, index: 2,
                            source: scratch.projection, sourceOffset: projectionOffset,
                            width: hiddenWidth, arena: arena
                        )
                        try encodeMLPFront(
                            encoder: encoder, layer: layer,
                            deviceInputs: Inkling2MLPFrontDeviceInputs(
                                seed: mirror.seed, stack: mirror.blocks,
                                stackRows: mirror.blocksCount,
                                appendsSeed: step.appendsBoundary, message: mlpMessage
                            ),
                            workspace: workspace, arena: arena,
                            normOutputOffset: index * hiddenBytes,
                            defersRouter: true,
                            normOutput: scratch.routerInput,
                            clearsResidualOnHost: false
                        )
                    }
                    try gemm(
                        encoder: encoder, role: .routerWeight, layer: layer,
                        input: scratch.routerInput, inputOffset: 0,
                        output: scratch.routerScores, outputOffset: 0,
                        rows: experts, columns: hiddenWidth,
                        positions: count, arena: arena
                    )
                    let bias = try weights.tensor(.routerBias, layer: layer)
                    for index in 0..<count {
                        let workspace = workspaces[index]
                        let mirror = mirrors[index]
                        let scoreOffset = index * experts * MemoryLayout<Float>.stride
                        try sigmoidInPlace(
                            encoder: encoder, vector: scratch.routerScores,
                            count: experts, arena: arena, offset: scoreOffset
                        )
                        try routerTopK(
                            encoder: encoder, scores: scratch.routerScores,
                            bias: bias.buffer, biasOffset: Int(bias.offset),
                            indices: workspace.routeIndices, weights: workspace.routeWeights,
                            numExperts: experts, topK: topK,
                            routeScale: config.routeScale, arena: arena,
                            scoresOffset: scoreOffset
                        )
                        let mixtureHistory = Inkling2DeviceHistoryBinding(
                            buffer: mirror.historyMirrors[visitIndex][3],
                            baseRow: mirror.historyBase(visit: visitIndex, index: 3),
                            rows: mirror.historyRows(visit: visitIndex, index: 3),
                            depth: mirror.historyDepth
                        )
                        _ = try encodePlannedMixture(
                            encoder: encoder, layer: layer, state: state,
                            installed: resolved.installed, table: resolved.buffer,
                            addsFoldedResidual: true,
                            workspace: workspace,
                            deviceHistory: mixtureHistory, arena: arena,
                            expertInputOffset: index * hiddenBytes,
                            expertInput: scratch.routerInput,
                            clearsAccumulatorOnHost: false
                        )
                        try pushHistory(
                            encoder: encoder, mirror: mirror, visit: visitIndex, index: 3,
                            source: workspace.residualAccumulator, sourceOffset: 0,
                            width: hiddenWidth, arena: arena
                        )
                    }
                }
                open?.endEncoding()
                open = nil
                if recordsChunkVisitOutputs {
                    try closeSegment()
                    chunkVisitOutputs[visitIndex] =
                        readBack(workspaces[0].hidden, count: hiddenWidth)
                    try openSegment()
                }
                if recordsChunkRouting {
                    try closeSegment()
                    chunkRouting[visitIndex] = (0..<count).map {
                        readBackIndices(workspaces[$0].routeIndices, count: topK)
                    }
                    try openSegment()
                }
            }
        }

        // The final residual read and the final norm, per position, in the
        // segment already open: the caller's only remaining step is the
        // unembedding.
        guard let finalCommand = command, let finalArena = arena else {
            throw Inkling2ForwardError.unsupported(
                "the chunk loop lost its command buffer"
            )
        }
        // Resolved before the encoder exists: both can throw, and an encoder
        // left open by a throw blocks every later one on the command buffer.
        let finalGain = try weights.tensor(.finalNorm, layer: nil)
        let outputQueries = try outputQuery()
        guard let encoder = finalCommand.makeComputeCommandEncoder() else {
            throw Inkling2ForwardError.unsupported("could not make a compute encoder")
        }
        do {
            defer { encoder.endEncoding() }
            for index in 0..<count {
                try blockRead(
                    encoder: encoder, stack: mirrors[index].blocks,
                    stackRows: mirrors[index].blocksCount,
                    partial: workspaces[index].hidden, partialOffset: 0,
                    queries: outputQueries, queryCount: 1,
                    output: workspaces[index].attentionInput, outputOffset: 0,
                    arena: finalArena
                )
                try rmsNorm(
                    encoder: encoder, input: workspaces[index].attentionInput,
                    inputOffset: 0,
                    gain: finalGain.buffer, gainOffset: Int(finalGain.offset),
                    output: workspaces[index].projectionOutput, outputOffset: 0,
                    width: hiddenWidth, arena: finalArena
                )
            }
        }
        try closeSegment()
        for index in 0..<count where wantsOutput(index) {
            results[index] = readBack(workspaces[index].projectionOutput, count: hiddenWidth)
        }
        // The rows are committed and every visit wrote all of them, so the
        // failure rollback above stands down.
        chunkCompleted = true
        return results
    }
}
