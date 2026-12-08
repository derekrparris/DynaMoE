//
//  Inkling2DevicePosition.swift
//  DynaMoE
//
//  Phase 7: a position's cross-visit state, held on the device.
//
//  A visit's inputs have always been host arrays: the running hidden vector,
//  the attention-residual stack, the pre-loop snapshot the loop core restarts
//  from, and the four convolution histories. Every one of them is a value a
//  PREVIOUS visit's GPU work produced, so the host could not encode the next
//  visit until the previous one had completed -- which is what made a position
//  48 commits and 48 queue pickups.
//
//  This file is the device mirror of that state. It is a mirror rather than a
//  replacement: `Inkling2VisitState` stays the sequence's own record (it is
//  what makes a resume provable and what the host graph runs on), and the
//  mirror is synchronised with it in both directions -- uploaded before a
//  position whose host histories changed, written back when a host turn needs
//  them. The one rule that makes that safe is fail-closed: while the device
//  loop owns the histories, the host graph REFUSES to run a visit on that state
//  rather than read rows the device has moved past (see
//  `Inkling2CPUForward.runVisit`).
//
//  The state is split in two because a prefill runs two positions at once
//  (slice 67). A position's own buffers -- hidden, seed, stack, snapshot -- are
//  PER POSITION, and so is the object that counts them. The four convolution
//  histories are the SEQUENCE's: they are one ring per visit that every position
//  of the sequence pushes into, so two in-flight positions must share them, and
//  `Inkling2DeviceSequenceMirrors` is what they share. Each position's push goes
//  at the row its own encode time assigned, and the queue runs the buffers in
//  commit order, so the second position reads the first one's rows.
//

import Foundation
import Metal

/// A sequence's four convolution histories per visit, in Metal buffers.
///
/// One ring of `convKernelSize - 1` rows per (visit, index), addressed by a
/// counter that only ever advances: the write row is `next % depth` (the oldest,
/// overwritten in place) and the read base is `next - count`, so the rows are the
/// host's `removeFirst` written as an index -- a push is one blit instead of a
/// shift-down.
///
/// The counters are HOST integers on purpose: every dispatch that reads them
/// takes them as a scalar argument, and the loop knows each step of the schedule
/// before it encodes it. Only the ROWS have to be device memory. That is also
/// what makes two positions in flight safe: the counters advance at encode time,
/// in encode order, so a position's push lands where the next one expects it.
nonisolated public final class Inkling2DeviceSequenceMirrors {
    /// Rows a convolution history keeps: `convKernelSize - 1`.
    public let historyDepth: Int
    /// The widest row a history can address, in the visit state's own order
    /// (`[kvWidth, kvWidth, hidden, hidden]`).
    ///
    /// This is not the allocation size: each visit's mirror is allocated at
    /// `historyWidth(visit:index:)`, which is the visit's OWN KV geometry for
    /// indexes 0 and 1 (a sliding visit is narrower). This array holds the
    /// widest KV geometry -- the fallback for a visit outside the plan -- and
    /// the hidden-shaped widths, which are the same for every visit.
    public let historyWidths: [Int]
    /// The KV row width of each visit, in plan order.
    public let visitKVWidths: [Int]

    /// One mirror per visit: four histories of `historyDepth` rows.
    public let historyMirrors: [[MTLBuffer]]
    /// Pushes the mirror has taken since it was last uploaded, per history.
    /// Only `min(next, historyDepth)` and `next % historyDepth` are ever read,
    /// which is what lets a rotation stand in for the host's shift-down.
    private var historyNext: [[Int]]
    /// Whether the mirror currently holds the state's histories, as far as the
    /// device loop knows. `noteUploaded` sets it and the write-back
    /// (`syncHistoryToHost`) clears it, because that is where the host takes
    /// its rows back.
    ///
    /// It is only CONSULTED while the visit state reports
    /// `historiesAreDeviceOwned`: the two are the halves of one guard (an
    /// upload happens when either says the mirror is stale), and a host
    /// mutation -- a push, a reset, a rollback -- clears that flag on the
    /// STATE, which this mirror cannot see.
    private var mirrored: [Bool]

    public init(
        device: MTLDevice,
        config: Inkling2Config,
        visitCount: Int
    ) throws {
        // The host's floor, not one higher: `max(0, convKernelSize - 1)` is what
        // `Inkling2Forward` keeps, and `conv_kernel_size` of 1 means the
        // convolution has no taps at all -- the host's histories stay empty and
        // its kernel reads none, where a floor of 1 made the device read one row
        // that never existed. Unreachable through a validated config
        // (`validate` refuses a kernel shorter than two), so this is the same
        // "a caller can mutate a validated config" hazard the memory plan
        // documents for the identical expression.
        historyDepth = max(0, config.convKernelSize - 1)
        // The two attention geometries need not be equal, and the KV-shaped
        // histories are addressed at the VISIT's own width: a full visit at the
        // full geometry, a sliding visit at the SWA one. `historyWidths` keeps
        // the widest as the fallback for a visit outside the plan; the mirrors
        // below are allocated per visit at `historyWidth(visit:index:)`, which
        // is the same rule the memory plan prices (a full visit at the full
        // width, a local one at the SWA width). Allocating the widest for all
        // visits over-sized every sliding visit by the difference, and the
        // published checkpoint -- whose two geometries are equal -- hides it.
        // The STRIDE was always the visit's own: the push blit and both
        // convolution kernels address a row at that width, so striding them at
        // the widest read the wrong row of every sliding history.
        let kvWidth = max(
            config.numKeyValueHeads * config.headDim,
            config.swaNumKeyValueHeads * config.swaHeadDim
        )
        historyWidths = [kvWidth, kvWidth, config.hiddenSize, config.hiddenSize]
        let plan = try config.makeVisitPlan()
        visitKVWidths = (0..<visitCount).map { visit in
            guard visit < plan.count else { return kvWidth }
            return config.kvWidth(forLayer: plan[visit].physicalLayer)
        }
        func make(_ bytes: Int, _ label: String) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(
                length: max(bytes, 16), options: .storageModeShared
            ) else {
                throw Inkling2ForwardError.unsupported(
                    "could not allocate the sequence mirror's \(label)"
                )
            }
            return buffer
        }
        var mirrors: [[MTLBuffer]] = []
        mirrors.reserveCapacity(visitCount)
        for visit in 0..<visitCount {
            var rows: [MTLBuffer] = []
            for index in historyWidths.indices {
                let width = Inkling2DeviceSequenceMirrors.historyWidth(
                    visitKVWidths: visitKVWidths, historyWidths: historyWidths,
                    visit: visit, index: index
                )
                rows.append(
                    try make(
                        historyDepth * width * MemoryLayout<Float>.stride,
                        "visit \(visit) history \(index)"
                    )
                )
            }
            mirrors.append(rows)
        }
        historyMirrors = mirrors
        historyNext = Array(repeating: Array(repeating: 0, count: historyWidths.count), count: visitCount)
        mirrored = Array(repeating: false, count: visitCount)
    }

    /// Floats per history row of THIS visit, which is the stride every writer
    /// and reader uses. Indexes 0 and 1 are the KV-shaped rows and follow the
    /// visit's own geometry; 2 and 3 are the hidden-shaped ones, which are the
    /// same for every visit.
    public func historyWidth(visit: Int, index: Int) -> Int {
        Self.historyWidth(
            visitKVWidths: visitKVWidths, historyWidths: historyWidths,
            visit: visit, index: index
        )
    }

    /// The rule above as a function of the two arrays, so `init` can size the
    /// mirrors with it before `self` is complete: one rule for the allocation,
    /// the stride and the memory plan's price.
    private static func historyWidth(
        visitKVWidths: [Int], historyWidths: [Int], visit: Int, index: Int
    ) -> Int {
        if index == 0 || index == 1 {
            return visit < visitKVWidths.count ? visitKVWidths[visit] : historyWidths[0]
        }
        guard index < historyWidths.count else { return historyWidths.last ?? 0 }
        return historyWidths[index]
    }

    /// How many rows `visit`'s `index` history has received, or nil when the
    /// pair names no history this mirror owns.
    ///
    /// `historyWidth` answered a FALLBACK for an unknown pair while these four
    /// indexed the array unguarded, so the same bad input was a quiet default in
    /// one accessor and a trap in the next. A visit/index out of range is a
    /// caller's bug that must not be a crash on the load path: every accessor
    /// below answers the same way `historyWidth` does.
    private func historyCount(visit: Int, index: Int) -> Int? {
        guard historyNext.indices.contains(visit),
              historyNext[visit].indices.contains(index) else { return nil }
        return historyNext[visit][index]
    }

    /// The rows a convolution of this history may read: the host's
    /// `history.count`, capped at the depth.
    public func historyRows(visit: Int, index: Int) -> Int {
        min(historyCount(visit: visit, index: index) ?? 0, historyDepth)
    }

    /// The first row of the mirror's rotation. With `next` rows pushed the
    /// newest sits at `(next - 1) % depth` and the oldest at `next - count`;
    /// below the depth that is row 0, which is why a short history is linear.
    public func historyBase(visit: Int, index: Int) -> Int {
        // A depth of zero is a convolution with no taps, so there is no row to
        // point at and nothing downstream asks for one (`historyRows` answers 0
        // there). The modulo is guarded rather than the caller, because this is
        // the one place both a zero depth and a non-zero `next` reach it.
        guard historyDepth > 0, let next = historyCount(visit: visit, index: index) else {
            return 0
        }
        guard next >= historyDepth else { return 0 }
        return (next - historyDepth) % historyDepth
    }

    /// The row a push writes: the oldest one, overwritten in place, exactly as
    /// the host's `removeFirst` drops it.
    public func historyWriteRow(visit: Int, index: Int) -> Int {
        guard historyDepth > 0, let next = historyCount(visit: visit, index: index) else {
            return 0
        }
        return next % historyDepth
    }

    public func noteDevicePush(visit: Int, index: Int) {
        guard let next = historyCount(visit: visit, index: index) else { return }
        historyNext[visit][index] = next + 1
    }

    public func isMirrored(visit: Int) -> Bool { mirrored[visit] }

    public func noteUploaded(visit: Int, state: Inkling2VisitState) {
        for index in historyWidths.indices {
            historyNext[visit][index] = min(state.history(index).count, historyDepth)
        }
        mirrored[visit] = true
    }

    /// Copies the mirror back into the host state's arrays, oldest row first, so
    /// a host turn that follows a device turn reads what the device wrote.
    public func syncHistoryToHost(visit: Int, state: Inkling2VisitState) {
        for index in historyWidths.indices {
            let rows = historyRows(visit: visit, index: index)
            guard rows > 0 else {
                state.replaceConvolutionHistory(index, with: [])
                continue
            }
            let width = historyWidth(visit: visit, index: index)
            let base = historyBase(visit: visit, index: index)
            let pointer = historyMirrors[visit][index].contents()
                .bindMemory(to: Float.self, capacity: historyDepth * width)
            var out: [[Float]] = []
            out.reserveCapacity(rows)
            for row in 0..<rows {
                let slot = (base + row) % historyDepth
                out.append(
                    Array(UnsafeBufferPointer(start: pointer + slot * width, count: width))
                )
            }
            state.replaceConvolutionHistory(index, with: out)
        }
        // The host owns its rows again, so the mirror stops being the
        // authority for this visit: a host push or rollback can move them from
        // here on, and the next device turn must re-upload rather than trust
        // this rotation.
        if mirrored.indices.contains(visit) { mirrored[visit] = false }
    }
}

/// One position's cross-visit state, in Metal buffers the loop's dispatches and
/// blits read and write directly.
///
/// Everything here is sized by the config, not by the context: the stack is
/// `mlpStackRows` rows of `hiddenSize`, the snapshot the same, and the histories
/// live in the sequence's own mirror. At the published widths the whole object is
/// under 1 MB, which is what lets a prefill keep two of them in flight.
nonisolated public final class Inkling2DevicePositionState {
    public let hiddenSize: Int
    /// Rows the attention-residual stack and its snapshot can hold.
    public let stackRows: Int

    /// The attention-residual stack: one convex-combination row per block
    /// boundary, oldest first, indexed exactly as the host's `blockStates`.
    public let blocks: MTLBuffer
    /// The stack as it stood at the snapshot step, restored at every pass
    /// restart.
    public let snapshotBlocks: MTLBuffer
    /// The hidden state as it stood at the snapshot step.
    public let snapshotHidden: MTLBuffer
    /// The visit's INPUT vector. The post-attention convolution overwrites the
    /// position's running hidden before the MLP front reads its seed, so a
    /// non-boundary visit needs the input copied aside first -- one blit a
    /// visit, and none at a boundary (there the seed is the stack's last row).
    public let seed: MTLBuffer

    public private(set) var blocksCount = 0
    public private(set) var snapshotCount = 0

    /// The four convolution histories per visit, shared with every other
    /// position the sequence has in flight.
    public let sequence: Inkling2DeviceSequenceMirrors

    /// A state that owns its own mirror: the walk's form, and every test's.
    public convenience init(
        device: MTLDevice,
        config: Inkling2Config,
        visitCount: Int
    ) throws {
        try self.init(
            device: device, config: config,
            sequence: Inkling2DeviceSequenceMirrors(
                device: device, config: config, visitCount: visitCount
            )
        )
    }

    /// A state that shares a sequence's mirror, which is what a prefill with two
    /// positions in flight needs.
    public init(
        device: MTLDevice,
        config: Inkling2Config,
        sequence: Inkling2DeviceSequenceMirrors
    ) throws {
        hiddenSize = config.hiddenSize
        stackRows = Inkling2DeviceWorkspace.mlpStackRows(config: config)
        self.sequence = sequence
        func make(_ bytes: Int, _ label: String) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(
                length: max(bytes, 16), options: .storageModeShared
            ) else {
                throw Inkling2ForwardError.unsupported(
                    "could not allocate the position state's \(label)"
                )
            }
            return buffer
        }
        let rowBytes = config.hiddenSize * MemoryLayout<Float>.stride
        let stackBytes = stackRows * rowBytes
        blocks = try make(stackBytes, "residual stack")
        snapshotBlocks = try make(stackBytes, "residual snapshot")
        snapshotHidden = try make(rowBytes, "hidden snapshot")
        seed = try make(rowBytes, "visit seed")
    }

    // MARK: Stack bookkeeping
    //
    // Counts are host integers on purpose: every dispatch that reads them takes
    // them as a scalar argument, and the loop knows each step of the schedule
    // before it encodes it. Only the ROWS have to be device memory.

    public func beginPosition() {
        blocksCount = 0
        snapshotCount = 0
    }

    public func noteAppend() { blocksCount += 1 }

    public func noteSnapshot() { snapshotCount = blocksCount }

    /// Restores the stack's count after the snapshot has been blitted back.
    public func restoreSnapshot() { blocksCount = snapshotCount }

    // MARK: Histories, through the sequence's mirror

    public var historyDepth: Int { sequence.historyDepth }
    public var historyWidths: [Int] { sequence.historyWidths }
    public var historyMirrors: [[MTLBuffer]] { sequence.historyMirrors }

    public func historyWidth(visit: Int, index: Int) -> Int {
        sequence.historyWidth(visit: visit, index: index)
    }

    public func historyRows(visit: Int, index: Int) -> Int {
        sequence.historyRows(visit: visit, index: index)
    }

    public func historyBase(visit: Int, index: Int) -> Int {
        sequence.historyBase(visit: visit, index: index)
    }

    public func historyWriteRow(visit: Int, index: Int) -> Int {
        sequence.historyWriteRow(visit: visit, index: index)
    }

    public func noteDevicePush(visit: Int, index: Int) {
        sequence.noteDevicePush(visit: visit, index: index)
    }

    public func isMirrored(visit: Int) -> Bool { sequence.isMirrored(visit: visit) }

    public func noteUploaded(visit: Int, state: Inkling2VisitState) {
        sequence.noteUploaded(visit: visit, state: state)
    }

    public func syncHistoryToHost(visit: Int, state: Inkling2VisitState) {
        sequence.syncHistoryToHost(visit: visit, state: state)
    }
}
