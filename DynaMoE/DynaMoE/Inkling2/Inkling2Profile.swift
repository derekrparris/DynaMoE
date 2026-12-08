//
//  Inkling2Profile.swift
//  DynaMoE
//
//  Phase 6 instrumentation: where one Inkling 2 visit's time goes.
//
//  The previous slice's measurement is the reason this file exists. A decoded
//  position at position 0 costs about 0.296 s and the output head is 0.9% of
//  it, so the position IS its 48 visits at about 6.2 ms each -- and one visit
//  is thirteen command buffers, each committed and then waited on: the
//  attention front, the attention tail, the post-attention convolution, the MLP
//  norm plus router, one buffer per routed expert, and the MLP tail. A single
//  per-visit total would leave a reader exactly where that slice left them.
//
//  So a stage is billed four ways, and the four are chosen because they are the
//  four different fixes:
//
//  - `encode` is host time building the command buffer. Encoder overhead, the
//    arena's scalar buffers and the dispatch setup live here, and only fewer
//    dispatches or a cheaper encode removes it.
//  - `queueWait` is how long the buffer sat committed before the GPU began it.
//    On a single in-order queue behind a previous wait this is the previous
//    stage's tail; a large value here is a scheduling question.
//  - `device` is the buffer's own `gpuStartTime`...`gpuEndTime` window, which
//    is the only honest answer to "how much arithmetic was this".
//  - `host` is what is left of the stage's wall: read-backs, host matrix
//    lookups, the KV staging copy, the relative-state and sink projections.
//    For `attentionState` that residue is most of the stage, and it is the one
//    bucket a kernel change cannot touch.
//
//  Off by default and off in every production path: a nil profile makes every
//  call site a branch that is never taken. `dynamoe_inkling2_profile` is the
//  seam a developer turns it on with, and it is read once per turn.
//

import Foundation
import Metal

// MARK: - Stages

/// The stages one visit is cut into, in the order they run.
///
/// The cut is the visit's OWN structure, not an invented one: each case is one
/// command buffer or one host interval between two of them, so a stage's wall
/// maps to a place in `Inkling2MetalForward.runVisit` a reader can open.
nonisolated public enum Inkling2VisitStage: String, Sendable, CaseIterable {
    /// The attention reads: the `attn_res` block reads, the four message gates
    /// and the three input norms. Host only, no command buffer.
    case hostPrep
    /// The Q/K/V projections, the two K/V convolutions and the two L2 clips,
    /// in one buffer.
    case attentionFront
    /// Between the two attention buffers: the K/V read-back and cache append,
    /// the relative-state and sink projections, and the staging copy of every
    /// KV row this position attends over. Host only, and the copy grows with
    /// the context.
    case attentionState
    /// The attention kernel, the output gate, the grouped output projection and
    /// -- since slice 5 -- the post-attention convolution, which shares this
    /// buffer rather than paying its own commit.
    case attentionTail
    /// The MLP block read, its message gate and the residual bookkeeping.
    case mlpRead
    /// The MLP norm, the router and its top-k selection, in one buffer.
    case mlpFront
    /// Every routed expert, in one buffer: gate/up, the softcapped SwiGLU, the
    /// down projection and the weighted fold -- and, since slice 6, the post-MLP
    /// convolution, which rides this buffer rather than paying its own commit.
    case expertMixture
    /// A whole POSITION's schedule, when the position loop encodes every visit
    /// into one command buffer (slice 49). It replaces every visit stage above
    /// for that walk -- the per-visit cut is what the loop removes -- and it is
    /// recorded once per SEGMENT (three a position: one per loop-core pass),
    /// because a pass's cross-pass messages are built on the host and that is
    /// where the loop has to stop.
    case positionSchedule

    /// The stages that commit at least one command buffer.
    public var commits: Bool {
        switch self {
        case .hostPrep, .attentionState, .mlpRead: return false
        case .attentionFront, .attentionTail,
             .mlpFront, .expertMixture, .positionSchedule: return true
        }
    }
}

/// The pieces a HOST-ONLY stage is made of.
///
/// `attentionState` is one bucket holding four different jobs -- four GPU
/// read-backs, an append into the sequence state, two host projections, three
/// small stagings and the staging copy of every KV row the position attends
/// over -- and the four-way split cannot say which of them is the 1.93 ms. They
/// are different fixes: a read-back wants fewer bytes, a projection wants a
/// kernel, and the row copy wants the cache on the device, so a resident row
/// copy is not improved by any of the others.
///
/// A detail is billed only when a profile is passed, so `nil` leaves every call
/// site a branch that is never taken.
nonisolated public enum Inkling2VisitDetail: String, Sendable, CaseIterable {
    /// The four `readBack` copies the GPU's K/V work is read back through.
    case kvReadBack
    /// `state.append`, which moves the position's K/V into the sequence state.
    case kvAppend
    /// The host matrix lookups `relativeStates` needs (`attnWrDu`, the L2 clip
    /// scale): a dequantized weight read on the host.
    case relativeLookup
    /// `wr @ input`, the per-head clip and the full-layer log scale.
    case relativeMath
    /// `sinkLogits`, lookup and projection together: it is one head per row.
    case sinkLogits
    /// Staging the relative states, the sink logits and the relative bank.
    case stateStaging
    /// `workspace.stage(state)`: the copy of every KV row this position
    /// attends over. This is the piece that grows with the context.
    case rowStaging
    /// Obtaining the rows the copy reads. It was two array references in FP32
    /// and is a dequantize of every row in INT8; slice 39 removed it from the
    /// FP32 path entirely, where the copy now reads the visit's flat ring
    /// directly, so a zero here is the improvement and not a missing bill.
    case rowStagingRows
    /// The key rows copied, and then the value rows, so a copy that is slow for
    /// one region cannot hide inside the other.
    case rowStagingKeys
    case rowStagingValues
}

// MARK: - What one buffer reports about itself

/// The clocks one committed command buffer reports about itself.
///
/// Taken only after `waitUntilCompleted`, because `gpuStartTime`/`gpuEndTime`
/// are documented as meaningful then. A window that came back empty is not
/// silently dropped: it counts as one empty window so a caller can tell a
/// device total that is a floor from one that is a measurement.
nonisolated public struct Inkling2BufferClock: Sendable, Equatable {
    /// Host time between the stage's encode stamp and the commit.
    public var encodeNanoseconds: UInt64
    /// Time the committed buffer waited before the GPU began it.
    public var queueWaitNanoseconds: UInt64
    /// The buffer's own device window.
    public var deviceNanoseconds: UInt64
    /// Whether the window was usable.
    public var windowed: Bool

    public init(
        encodeNanoseconds: UInt64,
        queueWaitNanoseconds: UInt64,
        deviceNanoseconds: UInt64,
        windowed: Bool
    ) {
        self.encodeNanoseconds = encodeNanoseconds
        self.queueWaitNanoseconds = queueWaitNanoseconds
        self.deviceNanoseconds = deviceNanoseconds
        self.windowed = windowed
    }

    /// - Parameters:
    ///   - encodeStart: when this stage's host encode began.
    ///   - commit: when the buffer was committed, from the same clock.
    ///   - buffer: the buffer, after `waitUntilCompleted`.
    public init(encodeStart: UInt64, commit: UInt64, buffer: MTLCommandBuffer) {
        encodeNanoseconds = commit >= encodeStart ? commit - encodeStart : 0
        let start = buffer.gpuStartTime
        let end = buffer.gpuEndTime
        windowed = end > start && start > 0
        deviceNanoseconds = windowed ? UInt64((end - start) * 1_000_000_000) : 0
        // `gpuStartTime` is host time in seconds since boot, the same clock the
        // stamps above come from, so the two are subtractable.
        let startedSeconds = max(0, start)
        let committedSeconds = Double(commit) / 1_000_000_000
        queueWaitNanoseconds = windowed && startedSeconds > committedSeconds
            ? UInt64((startedSeconds - committedSeconds) * 1_000_000_000)
            : 0
    }
}

// MARK: - One stage's totals

/// One stage's time over however many visits and buffers it was measured on.
nonisolated public struct Inkling2StageTiming: Sendable, Equatable {
    /// The stage's whole interval, both halves included.
    public var wallNanoseconds: UInt64 = 0
    public var encodeNanoseconds: UInt64 = 0
    /// Host time blocked in `waitUntilCompleted`.
    public var drainNanoseconds: UInt64 = 0
    /// The part of `drainNanoseconds` the queue spent before starting the work.
    public var queueWaitNanoseconds: UInt64 = 0
    /// Summed device windows.
    public var deviceNanoseconds: UInt64 = 0
    public var commits: Int = 0
    /// Buffers whose device window came back empty, so `deviceNanoseconds` is a
    /// floor for this stage.
    public var emptyWindows: Int = 0

    public init() {}

    /// What is left of the wall once encode and drain are billed: read-backs,
    /// host projections, staging copies, matrix lookups.
    public var hostNanoseconds: UInt64 {
        let billed = encodeNanoseconds + drainNanoseconds
        return wallNanoseconds > billed ? wallNanoseconds - billed : 0
    }

    /// Bills one buffer of this stage.
    public mutating func add(_ clock: Inkling2BufferClock, drainNanoseconds drain: UInt64) {
        encodeNanoseconds += clock.encodeNanoseconds
        queueWaitNanoseconds += clock.queueWaitNanoseconds
        deviceNanoseconds += clock.deviceNanoseconds
        drainNanoseconds += drain
        commits += 1
        if !clock.windowed { emptyWindows += 1 }
    }
}

// MARK: - The recorder

/// Accumulates a stream of visits into one per-stage table.
///
/// A class rather than a value because the visit's stage helpers all need to
/// bill the SAME table while `runVisit`'s locals stay untouched, and threading
/// an `inout` through three functions that each own a `defer` is worse than one
/// reference. It is confined to the thread walking the sequence -- the engine is
/// single-flight -- so the unchecked conformance is the same one the executor's
/// other mutable state carries.
nonisolated public final class Inkling2VisitProfile: @unchecked Sendable {
    public private(set) var stages: [Inkling2VisitStage: Inkling2StageTiming] = [:]
    /// The sub-stage pieces, for the stages a four-way split cannot explain.
    public private(set) var details: [Inkling2VisitDetail: UInt64] = [:]
    /// The last staged row shape, so a copy's rate can be read off its time.
    public private(set) var stagedShape: String = ""
    /// Visits closed, which is what a per-visit figure divides by.
    public private(set) var visits: Int = 0
    /// The visits' own wall time, from `runVisit`'s first statement to its
    /// return. It is recorded separately from the stage walls because a stage
    /// that forgot to bill itself would otherwise vanish; the difference is
    /// what `Inkling2VisitProfileTests` checks.
    public private(set) var wallNanoseconds: UInt64 = 0
    /// Routed experts the visits ran, summed.
    public private(set) var experts: Int = 0
    /// Bytes those experts' banks occupy, from the published strides: the WHOLE
    /// read volume a residency policy has to move, not a measured fault count.
    /// `arena` below is what the installed arena actually read.
    public private(set) var expertBytes: UInt64 = 0
    /// `attn_res` queries the visits asked for, summed.
    public private(set) var attentionQueries: Int = 0
    /// The expert arena's counters, when one is installed: hits, misses,
    /// evictions, bytes actually read and the time spent in pread. Nil is
    /// "no arena", which is every production path -- it is not the same as an
    /// arena with zero hits, and the two must not read alike.
    public private(set) var arena: Inkling2ArenaCounters?

    public init() {}

    public func reset() {
        stages.removeAll(keepingCapacity: true)
        details.removeAll(keepingCapacity: true)
        stagedShape = ""
        visits = 0
        wallNanoseconds = 0
        experts = 0
        expertBytes = 0
        attentionQueries = 0
        arena = nil
        foldedAttentionHalves = 0
        foldedMLPFronts = 0
        foldedMessageGates = 0
        foldedMixtures = 0
    }

    /// Takes the arena's counters as they stand. Cumulative on the arena's
    /// side, so the last call wins rather than summing.
    public func recordArena(_ counters: Inkling2ArenaCounters) {
        arena = counters
    }

    /// Bills one stage of one visit.
    public func record(
        stage: Inkling2VisitStage, wallNanoseconds wall: UInt64, buffers: Inkling2StageTiming
    ) {
        var total = stages[stage] ?? Inkling2StageTiming()
        total.wallNanoseconds += wall
        total.encodeNanoseconds += buffers.encodeNanoseconds
        total.drainNanoseconds += buffers.drainNanoseconds
        total.queueWaitNanoseconds += buffers.queueWaitNanoseconds
        total.deviceNanoseconds += buffers.deviceNanoseconds
        total.commits += buffers.commits
        total.emptyWindows += buffers.emptyWindows
        stages[stage] = total
    }

    /// Bills one piece of a host-only stage. Called only from a profile-armed
    /// path, so an unarmed visit never pays for the stamps.
    public func recordDetail(_ detail: Inkling2VisitDetail, nanoseconds: UInt64) {
        details[detail, default: 0] += nanoseconds
    }

    /// Records the shape the last staging copy moved.
    public func recordStagedShape(rows: Int, width: Int, storage: String) {
        stagedShape = "\(rows) x \(width) \(storage)"
    }

    /// Closes one visit.
    public func closeVisit(wallNanoseconds wall: UInt64, attentionQueries queries: Int) {
        visits += 1
        wallNanoseconds += wall
        attentionQueries += queries
    }

    /// Records that one visit's attention front and tail shared a buffer.
    ///
    /// Both stages still bill their own wall, but only the tail bills the
    /// COMMIT, so `attentionFront` legitimately has none -- and the stage gate
    /// that says a committing stage must bill a buffer has to be able to tell
    /// "this stage stopped measuring" from "this stage's buffer is the next
    /// stage's" (slice 45).
    public func recordFoldedAttentionHalf() {
        foldedAttentionHalves += 1
    }

    /// Visits whose attention front and tail rode ONE command buffer, so the
    /// front's stage legitimately bills no commit of its own.
    public private(set) var foldedAttentionHalves: Int = 0

    /// Records that one visit's MLP front rode the attention half's buffer.
    ///
    /// Both `mlpRead` and `mlpFront` then bill nothing at all -- their work is
    /// inside the tail's window -- so the stage gate that says a stage must be
    /// billed has to be able to tell "this stage stopped measuring" from "this
    /// stage is another stage's" (slice 46).
    public func recordFoldedMLPFront() {
        foldedMLPFronts += 1
    }

    /// Visits whose MLP front rode the attention half's command buffer, so
    /// `mlpRead` and `mlpFront` legitimately bill nothing.
    public private(set) var foldedMLPFronts: Int = 0

    /// Records that one visit's controller gates and input norms ran on the
    /// device (slice 47).
    public func recordFoldedMessageGates() {
        foldedMessageGates += 1
    }

    /// Visits whose three message gates rode the attention half's front buffer,
    /// so `hostPrep` should have shrunk by three gates' worth of host work.
    public private(set) var foldedMessageGates: Int = 0

    /// Records that one visit's expert mixture ran in the attention half's own
    /// command buffer (slice 48), so the visit paid ONE commit and not two.
    public func recordFoldedMixture() {
        foldedMixtures += 1
    }

    /// Visits whose expert mixture rode the attention half's commit. A run where
    /// this is not exactly the visit count is a fold that silently did not
    /// engage -- the two-commit path still runs, and it still bills correctly.
    public private(set) var foldedMixtures: Int = 0

    /// Bills the routed experts one visit ran, and the bytes their banks occupy.
    public func recordExperts(count: Int, bytes: UInt64) {
        experts += count
        expertBytes += bytes
    }

    public func timing(_ stage: Inkling2VisitStage) -> Inkling2StageTiming {
        stages[stage] ?? Inkling2StageTiming()
    }

    /// The stage walls summed, which should be the visit wall less the
    /// function-call seams between stages.
    public var billedWallNanoseconds: UInt64 {
        stages.values.reduce(0) { $0 + $1.wallNanoseconds }
    }

    /// One line, because a per-stage table in a log line is unreadable and a
    /// per-stage line would be nine of them.
    ///
    /// Every figure is per visit. `device` and `queue` are the sums over the
    /// visit's thirteen buffers, so `device` can exceed a stage's wall only if
    /// two of its buffers overlapped on the queue -- which they do not, and
    /// that is what the test asserts.
    public func describe(label: String = "turn") -> String {
        func rate(_ nanoseconds: UInt64) -> String {
            guard visits > 0 else { return "0.00" }
            return String(format: "%.2f", Double(nanoseconds) / Double(visits) / 1_000_000)
        }
        var parts: [String] = []
        for stage in Inkling2VisitStage.allCases {
            guard let time = stages[stage] else { continue }
            parts.append("\(stage.rawValue) \(rate(time.wallNanoseconds))")
        }
        let device = stages.values.reduce(0) { $0 + $1.deviceNanoseconds }
        let queueWait = stages.values.reduce(0) { $0 + $1.queueWaitNanoseconds }
        let drain = stages.values.reduce(0) { $0 + $1.drainNanoseconds }
        let commits = stages.values.reduce(0) { $0 + $1.commits }
        let empty = stages.values.reduce(0) { $0 + $1.emptyWindows }
        var line = "inkling2 profile [\(label)]: \(visits) visits at \(rate(wallNanoseconds)) ms"
        line += " (\(commits) commit(s), \(experts) experts, "
        line += String(format: "%.1f", Double(expertBytes) / 1_048_576) + " MB of expert banks)"
        // A folded visit's two attention stages share one buffer, so the commit
        // count alone cannot say whether the fold was taken or the path fell
        // back -- this names it (slice 45).
        if foldedAttentionHalves > 0 {
            line += ", \(foldedAttentionHalves) attention half(es) on one commit"
        }
        if foldedMLPFronts > 0 {
            line += ", \(foldedMLPFronts) MLP front(s) on the attention half's commit"
        }
        if foldedMessageGates > 0 {
            line += ", \(foldedMessageGates) message gate set(s) on the attention front"
        }
        if foldedMixtures > 0 {
            line += ", \(foldedMixtures) mixture(s) on the attention half's commit"
        }
        line += "; " + parts.joined(separator: " | ")
        line += "; drain \(rate(drain)) of which queue \(rate(queueWait)), device \(rate(device))"
        if let arena {
            // LIFETIME counters, and labelled so: the arena's figures are
            // cumulative over its whole life, so an unlabelled copy beside this
            // visit's per-turn stage table read as a per-position number.
            line += String(
                format: "; arena (lifetime) %d hit(s) / %d miss(es) / %d eviction(s), %.1f MB read in %.1f ms (%.1f%% hit)",
                arena.hits, arena.misses, arena.evictions,
                Double(arena.bytesRead) / 1_048_576,
                Double(arena.preadNanoseconds) / 1_000_000,
                100 * arena.hitRate
            )
            // A layout the slots cannot hold must not read as a low hit rate:
            // it is an expert that never entered the arena at all.
            // A bypassed miss is a read that was deliberately not kept, so it
            // must not be confused with an eviction (a resident made way) or
            // with a hit: it is the admission rule's own count.
            if arena.bypassed > 0 {
                line += ", \(arena.bypassed) bypassed (read, not kept)"
            }
            if arena.incompatible > 0 {
                line += ", \(arena.incompatible) refused (a bank this slot layout cannot hold)"
            }
        }
        if empty > 0 { line += ", \(empty) buffer(s) with no device window" }
        return line
    }

    /// The same table cut four ways per stage.
    ///
    /// `describe` answers "which stage", which is only half of where a visit's
    /// time goes: a stage is a host encode, a wait, and whatever its own wall
    /// leaves over, and each of the three is a different fix. `host` is the
    /// residue the stage spent between its stamps -- on `expertMixture` that is
    /// where a slot fill's `pread` lands, because the fill is host-serial
    /// between the router's read-back and the encode. The buckets recompose the
    /// wall whenever the bills fit inside it (`wall == encode + drain + host`),
    /// and a `drain` that is not accounted for by its own window is what the
    /// `device` and `queue` columns are for.
    public func describeTiming(label: String = "turn") -> String {
        func milli(_ nanoseconds: UInt64) -> String {
            guard visits > 0 else { return "0.00" }
            return String(format: "%.2f", Double(nanoseconds) / Double(visits) / 1_000_000)
        }
        var parts: [String] = []
        for stage in Inkling2VisitStage.allCases {
            guard let time = stages[stage] else { continue }
            parts.append(
                "\(stage.rawValue) \(milli(time.wallNanoseconds)) ="
                    + " encode \(milli(time.encodeNanoseconds))"
                    + " + drain \(milli(time.drainNanoseconds))"
                    + " (device \(milli(time.deviceNanoseconds)),"
                    + " queue \(milli(time.queueWaitNanoseconds)))"
                    + " + host \(milli(time.hostNanoseconds))"
            )
        }
        return "inkling2 profile timing [\(label)] per visit, ms: "
            + parts.joined(separator: " | ")
    }

    /// The host-only stages cut into their pieces, per visit. One line, in the
    /// order the pieces run, and only the pieces that were billed.
    public func describeDetails(label: String = "turn") -> String {
        func milli(_ nanoseconds: UInt64) -> String {
            guard visits > 0 else { return "0.00" }
            return String(format: "%.2f", Double(nanoseconds) / Double(visits) / 1_000_000)
        }
        var parts: [String] = []
        for detail in Inkling2VisitDetail.allCases {
            guard let time = details[detail] else { continue }
            parts.append("\(detail.rawValue) \(milli(time))")
        }
        let state = (details[.kvReadBack] ?? 0) + (details[.kvAppend] ?? 0)
            + (details[.relativeLookup] ?? 0) + (details[.relativeMath] ?? 0)
            + (details[.sinkLogits] ?? 0) + (details[.stateStaging] ?? 0)
            + (details[.rowStaging] ?? 0)
        var line = "inkling2 profile detail [\(label)] per visit, ms: "
        line += parts.joined(separator: " | ")
        line += "; attentionState pieces \(milli(state)) against its wall "
        line += milli(timing(.attentionState).wallNanoseconds)
        if !stagedShape.isEmpty { line += ", last staged \(stagedShape)" }
        return line
    }
}

// MARK: - The host encode's own census

/// The pieces a POSITION'S ENCODE is made of.
///
/// The position loop bills one `encode` per segment (slice 49), and that is the
/// host time between opening a command buffer and committing it: 4.29-4.65 ms of
/// a 33.15-33.64 ms position when slice 58 re-cut the budget. One number cannot
/// say whether it is the staging copies, the catalog lookups, or the dispatch
/// encoding itself, and each of the three is a different fix -- so this census
/// times the leaves that can be named and leaves the remainder derivable.
///
/// Off in every production path: the leaves branch on `isEnabled`, so the cost
/// when off is one bool.
nonisolated public enum Inkling2EncodeSection: String, Sendable, CaseIterable {
    /// Host arrays copied into a freshly allocated `MTLBuffer`
    /// (`Inkling2ScalarArena.make(staging:)`): the relative bank, the four
    /// convolution taps, the MLP read's query and the cross-pass messages.
    case stagedArrays
    /// `Inkling2WeightCatalog.tensor`: a string key interpolated and hashed on
    /// every lookup.
    case catalogLookups
    /// `Inkling2DeviceWeights.hostMatrix`: a locked cache hit, or a decode on
    /// the miss.
    case hostMatrices
    /// `Inkling2DeviceWeights.expertBank`: four catalog lookups, a layout
    /// inference and, for NVFP4, two cached matrices per call.
    case expertBanks
}

/// Accumulates `Inkling2EncodeSection` bills over one walk.
///
/// A shared instance rather than a threaded value, for the same reason
/// `Inkling2VisitProfile` is a class: the leaves that bill are static helpers
/// and a weight source with no path back to the caller's profile. This port is
/// single-flight, so the unchecked conformance is the executor's own.
nonisolated public final class Inkling2EncodeCensus: @unchecked Sendable {
    public struct Entry: Sendable, Equatable {
        public var calls = 0
        public var nanoseconds: UInt64 = 0
        public var bytes = 0
    }

    public static let shared = Inkling2EncodeCensus()

    /// Whether the leaves bill. The probe arms it around the positions it
    /// measures and disarms it afterwards.
    nonisolated(unsafe) public static var isEnabled = false

    public private(set) var entries: [Inkling2EncodeSection: Entry] = [:]

    public init() {}

    public func reset() { entries.removeAll(keepingCapacity: true) }

    public func record(_ section: Inkling2EncodeSection, nanoseconds: UInt64, bytes: Int = 0) {
        var entry = entries[section] ?? Entry()
        entry.calls += 1
        entry.nanoseconds += nanoseconds
        entry.bytes += bytes
        entries[section] = entry
    }

    /// Times one leaf into `section`. A leaf writes its own opening and closing
    /// stamp rather than passing a closure, because these are the hottest host
    /// paths in the encode and a closure would show up in the number it bills.
    @inline(__always)
    public static func began() -> UInt64 {
        DispatchTime.now().uptimeNanoseconds
    }

    @inline(__always)
    public static func finished(
        _ section: Inkling2EncodeSection, since began: UInt64, bytes: Int = 0
    ) {
        shared.record(
            section,
            nanoseconds: DispatchTime.now().uptimeNanoseconds - began,
            bytes: bytes
        )
    }

    /// The table, per position: every section's share of the encode it was
    /// billed inside. `positions` is the caller's, because the census counts
    /// calls and the caller knows how many positions produced them.
    public func describe(label: String, positions: Int) -> String {
        let count = Double(max(1, positions))
        var parts: [String] = []
        for section in Inkling2EncodeSection.allCases {
            guard let entry = entries[section] else { continue }
            parts.append(String(
                format: "%@ %.3f ms (%.1f calls, %.2f MB)",
                section.rawValue,
                Double(entry.nanoseconds) / count / 1_000_000,
                Double(entry.calls) / count,
                Double(entry.bytes) / count / 1_048_576
            ))
        }
        return "inkling2 encode census [\(label)] per position: " + parts.joined(separator: " | ")
    }
}
