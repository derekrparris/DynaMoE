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

import Foundation
import Metal

/// One position's cross-visit state, in Metal buffers the loop's dispatches and
/// blits read and write directly.
///
/// Everything here is sized by the config, not by the context: the stack is
/// `mlpStackRows` rows of `hiddenSize`, the snapshot the same, and one history
/// mirror per visit state at three rows each. At the published widths the whole
/// object is under 1 MB.
nonisolated public final class Inkling2DevicePositionState {
    public let hiddenSize: Int
    /// Rows the attention-residual stack and its snapshot can hold.
    public let stackRows: Int
    /// Rows a convolution history keeps: `convKernelSize - 1`.
    public let historyDepth: Int
    /// Floats per history row, in the visit state's own order
    /// (`[kvWidth, kvWidth, hidden, hidden]`).
    public let historyWidths: [Int]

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

    /// One mirror per visit: four histories of `historyDepth` rows.
    public let historyMirrors: [[MTLBuffer]]
    /// Pushes the mirror has taken since it was last uploaded, per history.
    /// Only `min(next, historyDepth)` and `next % historyDepth` are ever read,
    /// which is what lets a rotation stand in for the host's shift-down.
    private var historyNext: [[Int]]
    /// Whether the mirror currently holds the state's histories. Cleared by any
    /// host-side mutation, so a mixed host/device sequence re-uploads instead of
    /// reading a row the other side has moved past.
    private var mirrored: [Bool]

    public init(
        device: MTLDevice,
        config: Inkling2Config,
        visitCount: Int
    ) throws {
        hiddenSize = config.hiddenSize
        stackRows = Inkling2DeviceWorkspace.mlpStackRows(config: config)
        historyDepth = max(1, config.convKernelSize - 1)
        historyWidths = [
            config.numKeyValueHeads * config.headDim,
            config.numKeyValueHeads * config.headDim,
            config.hiddenSize,
            config.hiddenSize,
        ]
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
        var mirrors: [[MTLBuffer]] = []
        mirrors.reserveCapacity(visitCount)
        for visit in 0..<visitCount {
            var rows: [MTLBuffer] = []
            for (index, width) in historyWidths.enumerated() {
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

    // MARK: Histories

    /// The rows a convolution of this history may read: the host's
    /// `history.count`, capped at the depth.
    public func historyRows(visit: Int, index: Int) -> Int {
        min(historyNext[visit][index], historyDepth)
    }

    /// The first row of the mirror's rotation. With `next` rows pushed the
    /// newest sits at `(next - 1) % depth` and the oldest at `next - count`;
    /// below the depth that is row 0, which is why a short history is linear.
    public func historyBase(visit: Int, index: Int) -> Int {
        let next = historyNext[visit][index]
        guard next >= historyDepth else { return 0 }
        return (next - historyDepth) % historyDepth
    }

    /// The row a push writes: the oldest one, overwritten in place, exactly as
    /// the host's `removeFirst` drops it.
    public func historyWriteRow(visit: Int, index: Int) -> Int {
        historyNext[visit][index] % historyDepth
    }

    public func noteDevicePush(visit: Int, index: Int) { historyNext[visit][index] += 1 }

    public func isMirrored(visit: Int) -> Bool { mirrored[visit] }

    public func noteUploaded(visit: Int, state: Inkling2VisitState) {
        for index in historyWidths.indices {
            historyNext[visit][index] = min(state.history(index).count, historyDepth)
        }
        mirrored[visit] = true
    }

    /// The mirror no longer holds this visit's histories: a host-side mutation
    /// (a push, a reset, a rollback) moved them.
    public func invalidate(visit: Int) { mirrored[visit] = false }

    /// Copies one mirror back into the host state's arrays, oldest row first, so
    /// a host turn that follows a device turn reads what the device wrote.
    public func syncHistoryToHost(visit: Int, state: Inkling2VisitState) {
        for index in historyWidths.indices {
            let rows = historyRows(visit: visit, index: index)
            guard rows > 0 else {
                state.replaceConvolutionHistory(index, with: [])
                continue
            }
            let width = historyWidths[index]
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
    }

    public var describedBytes: Int {
        let row = hiddenSize * MemoryLayout<Float>.stride
        let mirror = historyMirrors.first?.reduce(0) { $0 + $1.length } ?? 0
        return 4 * row + 3 * row + stackRows * row + historyMirrors.count * mirror
    }
}
