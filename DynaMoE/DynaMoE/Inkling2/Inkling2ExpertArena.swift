//
//  Inkling2ExpertArena.swift
//  DynaMoE
//
//  Phase 6, item 6: an expert ARENA for Inkling 2, plus the instrument item 1
//  was missing because of it.
//
//  This family's routed experts are FUSED banks read straight out of the shard
//  mmap: expert (layer, e) is a contiguous run of `w13` and of `w2`, and the
//  GPU faults those pages in as it reads them. That is what made the profile
//  unable to report misses, hits, evictions or pread time -- there was no
//  residency policy to report on. An arena makes each slot a resident buffer
//  filled by explicit pread, so the same bytes are counted instead of faulted.
//
//  What is deliberately NOT here: a policy that beats the mmap. The DSV4.1
//  journal's #58/#59 measured a frequency rule beating LRU on warm passes, and
//  #21 measured a short run where every miss was a first touch -- both readings
//  are about a working set that does or does not fit. This family's working set
//  at the published schedule is 48 visits x top-k experts of a 38 GB
//  checkpoint, far past any 16 GB machine's arena, so the policy question has
//  to be asked again HERE with the arena's own counters rather than copied.
//
//  The geometry is pure arithmetic and is pinned without a model; the arena's
//  residency bookkeeping is a deterministic sequence over a small fixture.
//

import Foundation
import Metal

// MARK: - Geometry

/// Where one expert's bytes live inside a fused bank, and what a resident slot
/// must hold.
nonisolated public struct Inkling2ExpertSlotGeometry: Sendable, Equatable {
    /// Bytes of one expert's `w13` rows (interleaved gate/up).
    public let gateUpWeightBytes: Int
    /// Bytes of one expert's `w13` scale rows.
    public let gateUpScaleBytes: Int
    /// Bytes of one expert's `w2` rows.
    public let downWeightBytes: Int
    /// Bytes of one expert's `w2` scale rows.
    public let downScaleBytes: Int
    /// The packed row stride the kernel reads (weight and scale), which is the
    /// bank's own column count, not the logical width.
    public let weightRowStride: Int
    public let scaleRowStride: Int
    /// The down bank's own strides. They are NOT the gate/up ones: `w13` rows are
    /// `packedHidden` wide and `w2` rows are `packedIntermediate`, so one shared
    /// stride would read the down projection's scales off by the width ratio.
    public let downWeightRowStride: Int
    public let downScaleRowStride: Int

    /// One slot holds all four ranges, in this order.
    public var gateUpWeightOffset: Int { 0 }
    public var gateUpScaleOffset: Int { gateUpWeightBytes }
    public var downWeightOffset: Int { gateUpScaleOffset + gateUpScaleBytes }
    public var downScaleOffset: Int { downWeightOffset + downWeightBytes }
    public var slotBytes: Int { downScaleOffset + downScaleBytes }

    /// How the mixture kernel addresses a RESIDENT slot.
    ///
    /// A slot is one packed buffer, not four separate tensors, so every region
    /// is a byte offset from the slot's base and every row is a stride inside
    /// it -- there is no per-tensor bind offset to carry. This is the whole
    /// reason the mixture could not read a resident slot: its kernel takes a
    /// weight pointer and a scale pointer with independent strides, which a
    /// packed slot does not have.
    public struct SlotAddress: Sendable, Equatable {
        /// Byte offset of the expert's first `w13` weight row from the slot base.
        public let gateUpWeight: Int
        public let gateUpScale: Int
        public let downWeight: Int
        public let downScale: Int
        /// Rows of each region, so a caller projects exactly the range the
        /// geometry priced.
        public let gateUpRows: Int
        public let downRows: Int
        public let gateUpWeightRowStride: Int
        public let gateUpScaleRowStride: Int
        public let downWeightRowStride: Int
        public let downScaleRowStride: Int

        /// What one projection needs from the packed slot: where its weight and
        /// scale rows start, and the stride of each. They are per region on
        /// purpose -- `w13` and `w2` do not share a row width.
        public func projection(isGateUp: Bool) -> (weightOffset: Int, scaleOffset: Int, weightRowStride: Int, scaleRowStride: Int) {
            isGateUp
                ? (gateUpWeight, gateUpScale, gateUpWeightRowStride, gateUpScaleRowStride)
                : (downWeight, downScale, downWeightRowStride, downScaleRowStride)
        }
    }

    /// The published shape of the gate/up bank's rows: two rows per intermediate
    /// index, because the bank interleaves gate and up.
    public var gateUpLogicalRows: Int { gateUpWeightBytes / weightRowStride }
    public var downLogicalRows: Int { downWeightBytes / downWeightRowStride }

    /// Whether slots laid out this way can hold a bank read at these strides.
    ///
    /// A slot is a byte copy of four regions at FIXED strides, so an expert
    /// whose bank packs differently cannot be copied into it: the ranges come
    /// out the wrong length and no read reports an error. The published
    /// checkpoint is exactly this case -- NVFP4 for the first twenty layers
    /// (`w13` rows 1,152 B with 144 scale columns) and MXFP8 for the last four
    /// (2,304 B with 72) -- so the discriminating numbers are the strides; the
    /// ROW counts are the config's and agree across layouts.
    public func holds(
        weightRowStride: Int, scaleRowStride: Int,
        downWeightRowStride: Int, downScaleRowStride: Int
    ) -> Bool {
        weightRowStride == self.weightRowStride
            && scaleRowStride == self.scaleRowStride
            && downWeightRowStride == self.downWeightRowStride
            && downScaleRowStride == self.downScaleRowStride
    }

    /// The slot as the mixture kernel reads it.
    public var slotAddress: SlotAddress {
        SlotAddress(
            gateUpWeight: gateUpWeightOffset, gateUpScale: gateUpScaleOffset,
            downWeight: downWeightOffset, downScale: downScaleOffset,
            gateUpRows: gateUpLogicalRows, downRows: downLogicalRows,
            gateUpWeightRowStride: weightRowStride, gateUpScaleRowStride: scaleRowStride,
            downWeightRowStride: downWeightRowStride, downScaleRowStride: downScaleRowStride
        )
    }

    /// The geometry of the published bank shapes.
    ///
    /// `w13` is `[experts, 2 * intermediate, packedHidden]` and `w2` is
    /// `[experts, hidden, packedIntermediate]`; the scale banks carry the same
    /// expert count with the block-scaled column counts. Every stride is taken
    /// from the stored shape, so a layout change moves this with it.
    public static func make(
        gateUpRows: Int,
        gateUpRowStride: Int,
        gateUpScaleRowStride: Int,
        downRows: Int,
        downRowStride: Int,
        downScaleRowStride: Int
    ) -> Inkling2ExpertSlotGeometry? {
        guard gateUpRows > 0, gateUpRowStride > 0, gateUpScaleRowStride > 0,
              downRows > 0, downRowStride > 0, downScaleRowStride > 0 else { return nil }
        return Inkling2ExpertSlotGeometry(
            gateUpWeightBytes: gateUpRows * gateUpRowStride,
            gateUpScaleBytes: gateUpRows * gateUpScaleRowStride,
            downWeightBytes: downRows * downRowStride,
            downScaleBytes: downRows * downScaleRowStride,
            weightRowStride: gateUpRowStride,
            scaleRowStride: gateUpScaleRowStride,
            downWeightRowStride: downRowStride,
            downScaleRowStride: downScaleRowStride
        )
    }
}

// MARK: - The arena

/// What one slot is holding.
nonisolated public struct Inkling2ResidentExpert: Sendable, Equatable {
    public let layer: Int
    public let expert: Int
    /// Slot index in the arena's buffer.
    public let slot: Int
    /// The byte offset of this expert's first row inside its fused bank, so a
    /// hit can be checked against the source it claims to mirror.
    public let gateUpSourceOffset: UInt64
    public let downSourceOffset: UInt64
}

/// The arena's counters, which are item 1's missing fields.
nonisolated public struct Inkling2ArenaCounters: Sendable, Equatable {
    public var hits = 0
    public var misses = 0
    public var evictions = 0
    /// Bytes read from the shard (a miss only).
    public var bytesRead: UInt64 = 0
    /// Wall time spent in pread, in nanoseconds.
    public var preadNanoseconds: UInt64 = 0
    /// Slots allocated so far.
    public var slotsAllocated = 0
    /// Misses the arena READ but did not keep: the admission rule found the
    /// candidate less requested than the resident it would displace, so its
    /// bytes went through a scratch slot instead of taking a residency. Slice
    /// 36 measured this at 25% fewer fill bytes on the real routing.
    public var bypassed = 0
    /// Experts this arena could not hold at all: their bank's row strides are
    /// not the ones its slots were laid out with.
    ///
    /// A checkpoint can mix quantized layouts between layers (the published one
    /// is NVFP4 for the first twenty layers and MXFP8 for the last four, whose
    /// packed rows are twice as wide with half the scale rows), and a slot is a
    /// byte copy at FIXED strides. Counting the refusals keeps that visible:
    /// without it a mixed checkpoint fills slots with the wrong byte ranges and
    /// reports a hit rate over garbage.
    public var incompatible = 0

    public var hitRate: Double {
        let total = hits + misses
        return total == 0 ? 0 : Double(hits) / Double(total)
    }

    /// One set of counters over several arenas, which is how a checkpoint that
    /// mixes two packed layouts reaches the profile as ONE line: the NVFP4 slots
    /// and the MXFP8 ones are separate caches, but a hit rate per layout would
    /// be two numbers nobody wants to add up by hand mid-turn.
    public static func merged(_ counters: [Inkling2ArenaCounters]) -> Inkling2ArenaCounters {
        counters.reduce(into: Inkling2ArenaCounters()) { total, next in
            total.hits += next.hits
            total.misses += next.misses
            total.evictions += next.evictions
            total.bypassed += next.bypassed
            total.bytesRead += next.bytesRead
            total.preadNanoseconds += next.preadNanoseconds
            total.slotsAllocated += next.slotsAllocated
            total.incompatible += next.incompatible
        }
    }
}

// MARK: - Reading a shard

/// Errors an arena read can fail with, named rather than left as an errno.
nonisolated public enum Inkling2ArenaError: Error, Equatable, CustomStringConvertible {
    case cannotOpen(String)
    case shortRead(path: String, offset: Int, wanted: Int, got: Int)
    case rangeOutsideTheShard(path: String, offset: Int, length: Int, fileSize: Int)
    /// Two layers assigned to ONE quantized layout publish different expert
    /// strides, so a slot sized from the first is the wrong width for the second.
    /// The bucket is chosen positionally (`Inkling2MemoryPlan.expertLayout`), so
    /// this is what a checkpoint that moved the NVFP4/MXFP8 split looks like.
    case geometryDisagrees(layout: String, first: Int, other: Int)
    /// A fixed-map arena was asked for a pair its map does not pack and it has
    /// no scratch slot to read it through. A routing bug, refused by name rather
    /// than read into whoever holds that slot.
    case pairNotInFixedMap(layer: Int, expert: Int)

    public var description: String {
        switch self {
        case .cannotOpen(let detail):
            return "cannot open an expert shard: \(detail)"
        case let .shortRead(path, offset, wanted, got):
            return "expert read (\(path)) at \(offset) returned \(got) of \(wanted) bytes"
        case let .rangeOutsideTheShard(path, offset, length, fileSize):
            return "expert read (\(path)) at \(offset) for \(length) bytes runs past the \(fileSize)-byte shard"
        case let .geometryDisagrees(layout, first, other):
            return "\(layout) experts of layer \(other) do not match layer \(first)'s slot "
                + "geometry, so one arena cannot hold both"
        case let .pairNotInFixedMap(layer, expert):
            return "the expert arena's fixed map does not pack (\(layer), \(expert)) and it has "
                + "no scratch slot, so there is nowhere to read it"
        }
    }
}

/// POSIX `pread` into caller-chosen destinations, fanned out across a concurrent
/// queue when there is more than one range.
///
/// The same shape the DeepSeek V4.1 port ships, for the same reason: one read per
/// range is a round trip each, and a fill that misses one expert asks for a
/// handful of ranges, so the queue DEPTH rather than the range size is what turns
/// a round trip into throughput. Every range writes a disjoint destination, so
/// the fan-out needs no coordination. Deliberately no `F_NOCACHE`: the DSV4.1
/// journal measured that as a 2.2x LOSS through Metal's shared memory.
///
/// `chunkBytes` is that depth lever at the level BELOW the expert: a visit only
/// misses about two and a half experts, which is ten ranges, so splitting a wide
/// range into pieces asks the SSD for more reads in flight without moving a
/// different byte. Slice 40 PRICED that and shipped it OFF: on a temporary file
/// the pieces bought 0 to 1.4 GB/s at two and three experts and nothing at eight
/// (7.4-10.6 GB/s against 7.4-9.2 with one read per range, every arm inside the
/// run-to-run noise), and on the REAL shard the whole shape measures 4.71-6.34
/// GB/s cold against 5.49-5.69 for one contiguous read of the same bytes -- so
/// the scatter is nearly free and the depth is not what limits the fill. The
/// drive is. `shippedChunkBytes` is therefore zero and the seam stays as the way
/// a future machine's answer would be taken.
nonisolated public final class Inkling2ArenaShardReader: @unchecked Sendable {
    public struct Range {
        public let fileOffset: Int
        public let destination: UnsafeMutableRawPointer
        public let length: Int
        public init(fileOffset: Int, destination: UnsafeMutableRawPointer, length: Int) {
            self.fileOffset = fileOffset
            self.destination = destination
            self.length = length
        }
    }

    /// The largest contiguous `pread` the shipped reader issues: zero, one read
    /// per range. Slice 40 priced splitting a range into pieces and measured no
    /// gain, so the shipped shape is the unsplit one; see the class comment.
    nonisolated public static let shippedChunkBytes = 0

    public let path: String
    public let fileSize: Int
    /// Zero reads one range per `pread`; anything else caps a piece at that many
    /// bytes. A piece is never wider than the range it came from.
    public let chunkBytes: Int
    private let descriptor: Int32
    private let lock = NSLock()
    private var isClosed = false

    public init(url: URL, chunkBytes: Int = Inkling2ArenaShardReader.shippedChunkBytes) throws {
        let fd = open(url.path, O_RDONLY | O_CLOEXEC)
        guard fd >= 0 else {
            throw Inkling2ArenaError.cannotOpen("\(url.lastPathComponent): errno \(errno)")
        }
        var status = stat()
        guard fstat(fd, &status) == 0 else {
            let code = errno
            close(fd)
            throw Inkling2ArenaError.cannotOpen("\(url.lastPathComponent): fstat failed, errno \(code)")
        }
        self.descriptor = fd
        self.chunkBytes = chunkBytes
        self.path = url.lastPathComponent
        self.fileSize = Int(status.st_size)
    }

    deinit { closeNow() }

    public func closeNow() {
        lock.lock()
        defer { lock.unlock() }
        guard !isClosed else { return }
        isClosed = true
        close(descriptor)
    }

    /// Reads every range. Returns the bytes read, and throws the first failure
    /// with the range that caused it.
    @discardableResult
    public func read(_ ranges: [Range]) throws -> Int {
        guard !ranges.isEmpty else { return 0 }
        lock.lock()
        defer { lock.unlock() }
        guard !isClosed else { throw Inkling2ArenaError.cannotOpen("\(path) was closed") }
        // Checked before any read: a short read in the middle of a matrix is a
        // silently wrong weight row.
        for range in ranges {
            // The sum is checked, not assumed: both terms are header-controlled,
            // and `fileOffset + length` traps before the bounds compare could
            // refuse it.
            let (end, overflow) = range.fileOffset.addingReportingOverflow(range.length)
            guard range.fileOffset >= 0, range.length >= 0,
                  !overflow, end <= fileSize else {
                throw Inkling2ArenaError.rangeOutsideTheShard(
                    path: path, offset: range.fileOffset,
                    length: range.length, fileSize: fileSize
                )
            }
        }
        let fd = descriptor
        let path = self.path
        // A range wider than `chunkBytes` becomes several reads at the SAME
        // destination offset the range would have written, so the bytes are
        // identical to the unsplit read by construction.
        var builtPieces: [Inkling2ReadPiece] = []
        builtPieces.reserveCapacity(ranges.count * 2)
        for range in ranges {
            guard chunkBytes > 0, range.length > chunkBytes else {
                builtPieces.append(Inkling2ReadPiece(
                    fileOffset: range.fileOffset,
                    destination: range.destination,
                    length: range.length
                ))
                continue
            }
            var done = 0
            while done < range.length {
                let length = min(chunkBytes, range.length - done)
                builtPieces.append(Inkling2ReadPiece(
                    fileOffset: range.fileOffset + done,
                    destination: range.destination.advanced(by: done),
                    length: length
                ))
                done += length
            }
        }
        // Immutable before it is shared: the reads below run concurrently, and a
        // captured `var` is a mutable capture even when every access is a read.
        let pieces = builtPieces
        let failure = Inkling2ReadFailure()
        let readOne: @Sendable (Int) -> Void = { index in
            let piece = pieces[index]
            var total = 0
            while total < piece.length {
                let got = pread(
                    fd, piece.destination.advanced(by: total),
                    piece.length - total, off_t(piece.fileOffset + total)
                )
                if got < 0 {
                    if errno == EINTR { continue }
                    failure.record(.shortRead(
                        path: path, offset: piece.fileOffset + total,
                        wanted: piece.length - total, got: Int(got)
                    ))
                    return
                }
                if got == 0 {
                    failure.record(.shortRead(
                        path: path, offset: piece.fileOffset + total,
                        wanted: piece.length - total, got: 0
                    ))
                    return
                }
                total += got
            }
        }
        if pieces.count >= 2 {
            DispatchQueue.concurrentPerform(iterations: pieces.count, execute: readOne)
        } else if !pieces.isEmpty {
            readOne(0)
        }
        if let first = failure.first { throw first }
        return ranges.reduce(0) { $0 + $1.length }
    }
}

/// One contiguous `pread` the reader will issue, after chunking.
///
/// `@unchecked` because the destination is a raw pointer into a caller-owned
/// buffer: every piece writes a disjoint span, which is the property the fan-out
/// needs and the caller's reason for passing raw memory at all.
nonisolated private struct Inkling2ReadPiece: @unchecked Sendable {
    let fileOffset: Int
    let destination: UnsafeMutableRawPointer
    let length: Int

    init(fileOffset: Int, destination: UnsafeMutableRawPointer, length: Int) {
        self.fileOffset = fileOffset
        self.destination = destination
        self.length = length
    }
}

/// The series of `(arena, layer, expert)` requests a walk made, in order.
///
/// Slice 36 prices the arena's eviction policy on the REAL routing sequence
/// rather than on a synthetic one: a walk records what the mixture asked for,
/// and a replay feeds the same requests through the shipped arena, so an
/// alternative policy is compared on the workload the model actually generates
/// -- and the shipped policy's replay has to reproduce the walk's own hit,
/// miss and eviction counts, which is what makes the comparison trustworthy.
///
/// A request with `arena == -1` never reached an arena (no installed arena held
/// its bank), so it is not a caching event and the replay only counts it.
nonisolated public final class Inkling2RoutingTrace: @unchecked Sendable {
    public struct Request: Sendable, Equatable {
        public let arena: Int
        public let layer: Int
        public let expert: Int
    }

    /// What a replay needs to check itself: each installed arena's capacity and
    /// slot size, and the counters its arena ended the walk with.
    public struct Header: Sendable, Equatable {
        public var capacities: [Int] = []
        public var slotBytes: [Int] = []
        public var counters: [Inkling2ArenaCounters] = []
        /// The policy each arena ran, and its scratch slots, because a replay
        /// has to reproduce the arm that produced the counters. Comparing a
        /// replay under one rule with a walk under another is the one mistake
        /// this file cannot afford: it reads exactly like a policy result.
        public var admission: [Inkling2ArenaAdmission] = []
        public var scratchSlots: [Int] = []
    }

    public private(set) var requests: [Request] = []
    public init() {}

    public func record(arena: Int, layer: Int, experts: [Int]) {
        for expert in experts {
            requests.append(Request(arena: arena, layer: layer, expert: expert))
        }
    }

    /// Requests that never reached an arena (no installed arena held the bank),
    /// so no policy can change them. Named apart from `Inkling2ArenaCounters
    /// .bypassed`, which is the admission rule refusing to KEEP an expert.
    public var unheld: Int { requests.lazy.filter { $0.arena < 0 }.count }

    // MARK: The file

    /// A header line, then one `arena layer expert` line per request: readable
    /// with `grep`, and small enough (one line per routed expert) that a whole
    /// walk's routing is a few megabytes.
    ///
    /// The header's arrays are indexed by the CAPACITY list, so they have to
    /// describe the same arenas: a shorter `slotBytes` or `counters` used to be
    /// an out-of-bounds index, i.e. a trap on the diagnostic path of a run whose
    /// whole purpose was to explain a routing decision. Disagreement is refused
    /// by name here (the writer is where a malformed header is caught, not the
    /// reader that would otherwise replay half of it), while `scratchSlots` and
    /// `admission` are allowed to be absent: an older caller recorded neither,
    /// and the zeros they print are the pre-policy defaults.
    public func write(to url: URL, header: Header) throws {
        let arenas = header.capacities.count
        for (label, count) in [
            ("slotBytes", header.slotBytes.count), ("counters", header.counters.count)
        ] where count != arenas {
            throw Inkling2ForwardError.unsupported(
                "the routing trace's header describes \(arenas) arena(s) and \(count) "
                    + "\(label) entr\(count == 1 ? "y" : "ies"), so its counters cannot be "
                    + "written against the arenas that ran"
            )
        }
        var text = "# inkling2 routing trace\n"
        for index in header.capacities.indices {
            text += "arena \(index) capacity \(header.capacities[index])"
                + " slotBytes \(header.slotBytes[index])"
                + " hits \(header.counters[index].hits)"
                + " misses \(header.counters[index].misses)"
                + " evictions \(header.counters[index].evictions)"
                + " incompatible \(header.counters[index].incompatible)"
                + " scratch \(index < header.scratchSlots.count ? header.scratchSlots[index] : 0)"
                + " policy \(index < header.admission.count && header.admission[index] == .byFrequency ? "byFrequency" : "always")\n"
        }
        text += "# arena layer expert\n"
        for request in requests {
            text += "\(request.arena) \(request.layer) \(request.expert)\n"
        }
        try text.write(to: url, atomically: true, encoding: .utf8)
    }

    public static func read(from url: URL) throws -> (header: Header, requests: [Request]) {
        let text = try String(contentsOf: url, encoding: .utf8)
        var header = Header()
        var requests: [Request] = []
        requests.reserveCapacity(1 << 19)
        var inRequests = false
        for line in text.split(separator: "\n") {
            if line.hasPrefix("# arena layer expert") { inRequests = true; continue }
            if line.hasPrefix("#") { continue }
            if !inRequests {
                // arena N capacity C slotBytes B hits H misses M evictions E incompatible X
                let fields = line.split(separator: " ")
                guard fields.count >= 14, fields[0] == "arena" else { continue }
                header.capacities.append(Int(fields[3]) ?? 0)
                header.slotBytes.append(Int(fields[5]) ?? 0)
                var counters = Inkling2ArenaCounters()
                counters.hits = Int(fields[7]) ?? 0
                counters.misses = Int(fields[9]) ?? 0
                counters.evictions = Int(fields[11]) ?? 0
                counters.incompatible = Int(fields[13]) ?? 0
                header.counters.append(counters)
                let scratch = line.firstRange(of: " scratch ")
                if let scratch {
                    let tail = line[scratch.upperBound...].split(separator: " ")
                    header.scratchSlots.append(Int(tail.first ?? "0") ?? 0)
                    header.admission.append(tail.count >= 3 && tail[2] == "byFrequency"
                        ? .byFrequency : .always)
                } else {
                    header.scratchSlots.append(0)
                    header.admission.append(.always)
                }
                continue
            }
            let fields = line.split(separator: " ")
            guard fields.count == 3,
                  let arena = Int(fields[0]), let layer = Int(fields[1]),
                  let expert = Int(fields[2]) else { continue }
            requests.append(Request(arena: arena, layer: layer, expert: expert))
        }
        return (header, requests)
    }
}

/// The first failure of a fan-out, shared across its reads.
nonisolated private final class Inkling2ReadFailure: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: Inkling2ArenaError?
    func record(_ error: Inkling2ArenaError) {
        lock.lock()
        if stored == nil { stored = error }
        lock.unlock()
    }
    var first: Inkling2ArenaError? {
        lock.lock()
        defer { lock.unlock() }
        return stored
    }
}

/// Which expert-row kernel the mixture dispatches, and how wide.
///
/// One warp per output row, a BLOCK of sixteen values per lane iteration, and a
/// warp-scoped reduction. Slice 35 priced the shape over the published slot
/// shape against the row kernel it replaced: 1.00 ms against 3.30 ms (3.3x,
/// 35.8 GB/s against 10.8), with every decode identical.
///
/// Slice 37 priced the last lever the shape left -- one threadgroup per row
/// re-reads the row's whole activation vector per row -- by giving a warp
/// several rows and hoisting the activation block above the row loop. It LOSES,
/// monotonically: width 1 measured 1.005 ms, two rows 1.034, four 1.064, eight
/// 1.077, all bit-identical. The activation stream is therefore NOT what limits
/// this kernel, which is what the shape table says on its own; the same probe's
/// control, the width-1 shape with `inkling_round_bf16` dropped, measures
/// 0.728 ms, so that one required per-value step is a quarter of the leg.
///
/// The same probe found that the width-1 GROUP body, which computes the same
/// sums with the same lane map and reduces with a bare `simd_sum` instead of
/// `threadgroup_reduce_sum`'s three barriers, measured 0.967 ms against the
/// block kernel's 1.005 -- 4% for a bit-identical output (worst relative
/// 0.00e+00 over the mixture's 2,304 outputs). That is the shape that ships.
///
/// Slice 66 changed the ARITHMETIC, not the shape: every production form now
/// holds the dequantized weight at FP32 instead of rounding it to BF16 first.
/// Slice 37's control is why (0.728 ms against 1.005), slice 65 attributed it
/// (35% of the leg, 73-84% of the gap to an MXFP4 twin of the same expert), and
/// the rule is the REFERENCE's: Transformers dequantizes the packed pair in the
/// load dtype, i.e. FP32 (`Tools/inkling2_reference_profile.py`). The rounded
/// forms stay in the shader library as the gate's other arm, reachable through
/// `variant`, because the pre-slice-66 walk is what the answer gate compares
/// the new rule against (4 of 1,032 positions move, every one of them decided
/// by a margin inside the walk's own near-tie tail).
nonisolated public enum Inkling2ExpertRowDispatch {
    /// The production constant form: the mmap path's kernel, round-free.
    public static let kernelName = "inkling_expert_row_noround_f32"
    /// The same width-1 body addressed by a route plan (slice 48), for a mixture
    /// whose slots a device resolves. A second KERNEL rather than an optional
    /// binding on the first: the mmap path keeps the argument list it was
    /// measured with, and the two bodies cannot drift because they are one
    /// `inkling_expert_row_group_body`.
    public static let planKernelName = "inkling_expert_row_group1_plan_noround_f32"
    /// The same width-1 body with the ROUTE on the grid's y axis (slice 56).
    /// One dispatch covers every route, which is thirty-one fewer launches a
    /// visit than the per-route loop; a threadgroup's own work is identical, so
    /// the fused form is checked against the per-route form to the bit.
    ///
    /// As of slice 72 this is the THREADGROUP-TABLE form: the sixteen FP4
    /// magnitudes are staged into threadgroup memory once per dispatch, before
    /// the row loop, and the inner loop reads one SRAM value per code.
    ///
    /// Slice 71 shipped a table in DEVICE memory here and measured only
    /// 1.04-1.07x, because a 64-byte table is in every cache and what a device
    /// lookup actually pays for is the trip through the cache hierarchy: 0.412
    /// of the leg's 1.180 against the arithmetic's 0.484, i.e. a load costs 84%
    /// of the twelve-odd integer ops it replaces. A threadgroup load is an SRAM
    /// access inside the core and costs 0.286, so the shipped form is 1.220-1.227x
    /// on the leg against the arithmetic and 1.135-1.156x against the device
    /// table that shipped through slice 71.
    ///
    /// It is BIT-identical (0 of 2,304 values on both published layouts, at
    /// eight routes and three) because the staged values ARE the arithmetic's:
    /// one 4-byte SRAM load leaves the expression tree the compiler sees
    /// unchanged, so it contracts the same multiplies the same way. The fill is
    /// one `inkling_e2m1_bits` per lane in a 32-lane threadgroup, i.e. one
    /// value's work against the thirty-six an average lane projects.
    public static let plannedRoutesKernelName = laneTablePlannedRoutesKernelName
    /// Slice 71's control: the same body computing the decode, which is what
    /// shipped through slice 70. The gate walks it beside the lookup.
    public static let arithmeticPlannedRoutesKernelName
        = "inkling_expert_row_noround_plan_routes_f32"
    /// The pre-slice-66 family: the same three bodies with `inkling_round_bf16`
    /// kept. Nothing in the graph dispatches these; they are built (so the
    /// pipeline registry can hand one out) because the answer gate walks the old
    /// arithmetic beside the new one, and because a reinstated round has to be a
    /// `variant` rather than an edit to a name.
    public static let roundedKernelName = "inkling_expert_row_group1_f32"
    public static let roundedPlanKernelName = "inkling_expert_row_group1_plan_f32"
    public static let roundedPlannedRoutesKernelName = "inkling_expert_row_group1_plan_routes_f32"
    /// Slice 70's price arms: the same body with the E2M1 decode removed, and
    /// with the weight load removed as well. Built so the probe can time them;
    /// nothing in the graph dispatches either.
    public static let noDecodePlannedRoutesKernelName
        = "inkling_expert_row_nodecode_plan_routes_f32"
    public static let noLoadPlannedRoutesKernelName
        = "inkling_expert_row_noload_plan_routes_f32"
    /// Slice 71's two lookups: the same body with the FP4 decode read out of a
    /// table in DEVICE memory, two values per 8-byte load and one per 4-byte
    /// load. The pair form is the candidate; the single form is the arm that
    /// says whether the LOAD COUNT is what the pair table buys.
    ///
    /// As of slice 72 the single form is the CONTROL the mixture price and the
    /// fusion gate walk against the threadgroup table, which is the shipped
    /// form: it is the last measured step of the same idea, and keeping it named
    /// is what lets a later slice say "a device load, not a lookup, was the
    /// 84%". The pair form stays built and unshipped -- neither faster nor
    /// exact.
    public static let pairTablePlannedRoutesKernelName
        = "inkling_expert_row_pairtable_plan_routes_f32"
    public static let singleTablePlannedRoutesKernelName
        = "inkling_expert_row_singletable_plan_routes_f32"
    /// Slice 72's two candidates, both the SAME body, both 1.07x on the mixture
    /// leg and neither the cheapest form (see `plannedRoutesKernelName`):
    ///
    /// - `folded` drops the compare-and-select structure: the normal case is an
    ///   integer ADD that wraps into the subnormal block by itself, the
    ///   subnormal correction is an FMA keyed on an arithmetic shift, and the
    ///   sign rides in the result's bit pattern. Its sixteen VALUES are exact
    ///   and its ACCUMULATION is not -- 131 of 2,304 differ at 5.68e-07
    ///   relative, because the explicit FMA changes how the compiler contracts
    ///   `weight * scale * act` -- so it is measured with the pair table's
    ///   tolerance and does not ship.
    /// - `laneTable` stages the sixteen values into THREADGROUP memory once per
    ///   dispatch, which is the cheapest load a core has. Slice 71's device
    ///   table cost 84% of the arithmetic it replaced -- which slice 72 showed
    ///   to be its address space rather than its lookup, since 64 bytes are in every
    ///   cache, so what that table paid for was the trip through the cache
    ///   hierarchy rather than its bytes.
    public static let foldedPlannedRoutesKernelName
        = "inkling_expert_row_folded_plan_routes_f32"
    public static let laneTablePlannedRoutesKernelName
        = "inkling_expert_row_lanetable_plan_routes_f32"

    /// Slice 73's candidate: the SAME sixteen values in the third address space,
    /// one per LANE, read back with a `simd_shuffle`.
    ///
    /// It separates what slice 72 could not: a threadgroup load is SRAM, but it is
    /// still a load -- it queues on the memory unit beside the weight rows, and
    /// sixteen random nibbles across thirty-two lanes conflict in its banks. A
    /// shuffle is a register crossbar, so it has neither cost, and it is a
    /// group COLLECTIVE: the block loop is padded to a uniform trip count and the
    /// vector branch is gated on a full block, which the warp pays nothing for
    /// (its slowest lane already decided the trip count) and which keeps a partial
    /// warp from running the collective in a subset.
    ///
    /// Exact by construction: a padded lane re-reads the last block with its
    /// SCALE zeroed, so it adds `+0.0` to the same accumulator in the same order,
    /// and every real lane does the identical arithmetic.
    public static let regTablePlannedRoutesKernelName
        = "inkling_expert_row_regtable_plan_routes_f32"

    /// The decode table the two lookups read: 256 `float2` pairs -- entry `b`
    /// is byte `b`'s two nibbles, low one first -- then the sixteen single
    /// values. Built from the SAME rule `inkling_e2m1_bits` computes, so a
    /// lookup's result is bit-identical to the arithmetic's and the gate can
    /// assert equality rather than a tolerance.
    public static func decodeTableValues() -> [Float] {
        func magnitude(_ code: UInt32) -> Float {
            let exponent = (code >> 1) & 0x3
            let mantissa = code & 0x1
            let bits: UInt32 = exponent == 0
                ? (mantissa == 0 ? 0 : 0x3F00_0000)
                : (((126 + exponent) << 23) | (mantissa << 22))
            return Float(bitPattern: bits)
        }
        func decode(_ code: UInt32) -> Float {
            let value = magnitude(code & 0x7)
            return (code & 0x8) != 0 ? -value : value
        }
        var values = [Float](repeating: 0, count: 512 + 16)
        for byte in 0..<256 {
            values[2 * byte] = decode(UInt32(byte & 0xF))
            values[2 * byte + 1] = decode(UInt32(byte >> 4))
        }
        for code in 0..<16 {
            values[512 + code] = decode(UInt32(code))
        }
        return values
    }
    public static let threadgroup = 32
    /// Output rows one threadgroup projects. More than 1 is the priced shape
    /// that lost; it stays available so the table can be re-measured.
    public static let rowsPerThreadgroup = 1
    /// Which arithmetic the projection dispatches. `production` is the shipped
    /// rule; `rounded` is the control the slice-66 gate walks, and it exists so
    /// that a walk can be told which of the two it ran.
    public enum Variant: String, Sendable {
        case production
        case rounded
    }
    /// Test-only: the graph reads this on every mixture dispatch, so a gate can
    /// switch arithmetic between two walks of the same process. Production
    /// leaves it alone.
    nonisolated(unsafe) public static var variant: Variant = .production
    /// The three names the graph resolves through `variant`. They are read at
    /// DISPATCH time rather than captured, which is what lets the gate change
    /// arithmetic and rebuild nothing.
    public static var resolvedKernelName: String {
        variant == .rounded ? roundedKernelName : kernelName
    }
    public static var resolvedPlanKernelName: String {
        variant == .rounded ? roundedPlanKernelName : planKernelName
    }
    /// Slice 70's price seam: the fused route form's kernel, overridden so a
    /// probe can time the SAME four dispatches with the E2M1 decode removed
    /// (`inkling_expert_row_nodecode_plan_routes_f32`) and with the weight load
    /// removed as well (`..._noload_...`). Nil in production, and the two
    /// ablations' OUTPUT is not the model's, so only a timing arm may use them.
    nonisolated(unsafe) public static var plannedRoutesKernelOverride: String?
    public static var resolvedPlannedRoutesKernelName: String {
        if let plannedRoutesKernelOverride { return plannedRoutesKernelOverride }
        return variant == .rounded ? roundedPlannedRoutesKernelName : plannedRoutesKernelName
    }
    /// The group-family kernel of a given width. Width 1 is production; the
    /// wider forms are slice 37's measured losers and keep the rounded rule they
    /// were measured under, so the table stays comparable to its record.
    public static func groupKernelName(rowsPerGroup: Int) -> String? {
        switch rowsPerGroup {
        case 1: return kernelName
        case 2: return "inkling_expert_row_group2_f32"
        case 4: return "inkling_expert_row_group4_f32"
        case 8: return "inkling_expert_row_group8_f32"
        default: return nil
        }
    }
}

/// One expert projection straight out of a RESIDENT slot: the arena's packed
/// buffer, with each region addressed from the slot's own base.
///
/// This is the same dispatch the mmap path makes, with two differences and no
/// third: the weight and scale are the SAME buffer (a slot is packed), and each
/// region's offset is the slot's base plus the geometry's region offset rather
/// than a fused bank's expert offset. The row strides are per region -- `w13`
/// rows are `packedHidden` wide, `w2` rows `packedIntermediate` -- so a caller
/// passing the gate/up stride for both would read the down projection's scales
/// off by the width ratio, which is a plausible number rather than a crash.
///
/// It lives here rather than beside the other dispatch helpers because the
/// packed-slot layout is the arena's own, and this way the binding can be run
/// against the host rule with no checkpoint at all.
nonisolated public enum Inkling2SlotProjection {
    public static func encode(
        pipeline: MTLComputePipelineState,
        encoder: MTLComputeCommandEncoder,
        slot: MTLBuffer, slotBaseOffset: Int,
        address: Inkling2ExpertSlotGeometry.SlotAddress,
        isGateUp: Bool,
        input: MTLBuffer, output: MTLBuffer, inputOffset: Int = 0,
        rows: Int, logicalColumns: Int,
        layout: Inkling2ExpertQuantLayout, outerScale: Float,
        threadgroup: Int = Inkling2ExpertRowDispatch.threadgroup,
        rowsPerGroup: Int = 1,
        arena: Inkling2ScalarArena
    ) {
        let region = address.projection(isGateUp: isGateUp)
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(slot, offset: 0, index: 0)
        encoder.setBuffer(slot, offset: 0, index: 1)
        encoder.setBuffer(input, offset: inputOffset, index: 2)
        encoder.setBuffer(output, offset: 0, index: 3)
        arena.bind(UInt32(logicalColumns), to: encoder, index: 4)
        arena.bind(UInt32(region.weightRowStride), to: encoder, index: 5)
        arena.bind(UInt32(region.scaleRowStride), to: encoder, index: 6)
        arena.bind(UInt32(layout.blockSize), to: encoder, index: 7)
        arena.bind(layout == .nvfp4, to: encoder, index: 8)
        arena.bind(outerScale, to: encoder, index: 9)
        arena.bind(UInt64(slotBaseOffset + region.weightOffset), to: encoder, index: 10)
        arena.bind(UInt64(slotBaseOffset + region.scaleOffset), to: encoder, index: 11)
        encoder.setThreadgroupMemoryLength(32 * MemoryLayout<Float>.stride, index: 0)
        // The group kernels take the row count so their last group can be
        // partial. It is bound whatever the pipeline is: an index a pipeline
        // does not declare is ignored, which is what lets a caller pass a
        // width-1 group kernel here without having to say so.
        arena.bind(UInt32(rows), to: encoder, index: 12)
        Inkling2MetalForward.bumpDispatch()
        encoder.dispatchThreadgroups(
            MTLSize(width: (rows + rowsPerGroup - 1) / rowsPerGroup, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threadgroup, height: 1, depth: 1)
        )
    }

    /// The same projection over EVERY route in one dispatch (slice 56).
    ///
    /// `planIndex` is the grid's y coordinate here, so a route is issued by the
    /// grid rather than by a host constant -- the difference from `encodePlanned`
    /// and the whole of it. `outputRouteStride` slices the destination by route
    /// (`2 * intermediate` for gate/up, `hidden` for down) and
    /// `inputRouteStride` slices the source (`0` when every route reads the same
    /// vector, as gate/up does; `intermediate` for down).
    public static func encodePlannedRoutes(
        pipeline: MTLComputePipelineState,
        encoder: MTLComputeCommandEncoder,
        slot: MTLBuffer,
        plan: MTLBuffer,
        slotStride: Int,
        address: Inkling2ExpertSlotGeometry.SlotAddress,
        isGateUp: Bool,
        input: MTLBuffer, output: MTLBuffer, inputOffset: Int = 0,
        inputRouteStride: Int, outputRouteStride: Int,
        routeCount: Int,
        rows: Int, logicalColumns: Int,
        layout: Inkling2ExpertQuantLayout,
        // The FP4 decode table (slice 71). Nil for every arithmetic kernel,
        // which never reads index 19 -- the slot buffer is bound there instead
        // so no index is left unbound for the validation layer.
        decodeTable: MTLBuffer? = nil,
        threadgroup: Int = Inkling2ExpertRowDispatch.threadgroup,
        rowsPerGroup: Int = 1,
        arena: Inkling2ScalarArena
    ) {
        let region = address.projection(isGateUp: isGateUp)
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(slot, offset: 0, index: 0)
        encoder.setBuffer(slot, offset: 0, index: 1)
        encoder.setBuffer(input, offset: inputOffset, index: 2)
        encoder.setBuffer(output, offset: 0, index: 3)
        arena.bind(UInt32(logicalColumns), to: encoder, index: 4)
        arena.bind(UInt32(region.weightRowStride), to: encoder, index: 5)
        arena.bind(UInt32(region.scaleRowStride), to: encoder, index: 6)
        arena.bind(UInt32(layout.blockSize), to: encoder, index: 7)
        arena.bind(layout == .nvfp4, to: encoder, index: 8)
        arena.bind(Float(1), to: encoder, index: 9)
        arena.bind(UInt64(region.weightOffset), to: encoder, index: 10)
        arena.bind(UInt64(region.scaleOffset), to: encoder, index: 11)
        encoder.setThreadgroupMemoryLength(32 * MemoryLayout<Float>.stride, index: 0)
        arena.bind(UInt32(rows), to: encoder, index: 12)
        encoder.setBuffer(plan, offset: 0, index: 13)
        // Index 14 is the per-route plan index, which this kernel does not
        // declare: its route IS the grid's y coordinate. Binding it anyway would
        // be ignored, but leaving it unbound is what keeps the grid the only
        // source of a route.
        arena.bind(UInt64(slotStride), to: encoder, index: 15)
        arena.bind(isGateUp, to: encoder, index: 16)
        arena.bind(UInt32(outputRouteStride), to: encoder, index: 17)
        arena.bind(UInt32(inputRouteStride), to: encoder, index: 18)
        encoder.setBuffer(decodeTable ?? slot, offset: 0, index: 19)
        Inkling2MetalForward.bumpDispatch()
        encoder.dispatchThreadgroups(
            MTLSize(
                width: (rows + rowsPerGroup - 1) / rowsPerGroup,
                height: routeCount, depth: 1
            ),
            threadsPerThreadgroup: MTLSize(width: threadgroup, height: 1, depth: 1)
        )
    }

    /// The same projection with its slot and outer scale taken from a route plan
    /// entry instead of from constants (slice 48).
    ///
    /// `planIndex` is the ROUTE's position, which is a host value -- the host
    /// still encodes eight dispatches, it just no longer has to know which expert
    /// each one reads. `slotStride` turns the entry's slot index into a byte base.
    public static func encodePlanned(
        pipeline: MTLComputePipelineState,
        encoder: MTLComputeCommandEncoder,
        slot: MTLBuffer,
        plan: MTLBuffer,
        planIndex: Int,
        slotStride: Int,
        address: Inkling2ExpertSlotGeometry.SlotAddress,
        isGateUp: Bool,
        input: MTLBuffer, output: MTLBuffer, inputOffset: Int = 0,
        rows: Int, logicalColumns: Int,
        layout: Inkling2ExpertQuantLayout,
        threadgroup: Int = Inkling2ExpertRowDispatch.threadgroup,
        rowsPerGroup: Int = 1,
        arena: Inkling2ScalarArena
    ) {
        let region = address.projection(isGateUp: isGateUp)
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(slot, offset: 0, index: 0)
        encoder.setBuffer(slot, offset: 0, index: 1)
        encoder.setBuffer(input, offset: inputOffset, index: 2)
        encoder.setBuffer(output, offset: 0, index: 3)
        arena.bind(UInt32(logicalColumns), to: encoder, index: 4)
        arena.bind(UInt32(region.weightRowStride), to: encoder, index: 5)
        arena.bind(UInt32(region.scaleRowStride), to: encoder, index: 6)
        arena.bind(UInt32(layout.blockSize), to: encoder, index: 7)
        arena.bind(layout == .nvfp4, to: encoder, index: 8)
        // Index 9 is unread by the plan form -- the entry carries the outer scale
        // -- but the scalar arena hands out slots in call order, so it is bound
        // anyway: a conditional binding would make this dispatch's layout depend
        // on which kernel was selected.
        arena.bind(Float(1), to: encoder, index: 9)
        arena.bind(UInt64(region.weightOffset), to: encoder, index: 10)
        arena.bind(UInt64(region.scaleOffset), to: encoder, index: 11)
        encoder.setThreadgroupMemoryLength(32 * MemoryLayout<Float>.stride, index: 0)
        arena.bind(UInt32(rows), to: encoder, index: 12)
        encoder.setBuffer(plan, offset: 0, index: 13)
        arena.bind(UInt32(planIndex), to: encoder, index: 14)
        arena.bind(UInt64(slotStride), to: encoder, index: 15)
        arena.bind(isGateUp, to: encoder, index: 16)
        Inkling2MetalForward.bumpDispatch()
        encoder.dispatchThreadgroups(
            MTLSize(width: (rows + rowsPerGroup - 1) / rowsPerGroup, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threadgroup, height: 1, depth: 1)
        )
    }
}

/// Whether a miss is allowed to take a residency.
///
/// `always` is the rule every slice before 36 shipped: the least recently used
/// resident is evicted for any miss. `byFrequency` is an ADMISSION filter -- a
/// miss replaces a resident only when it has been requested more often than the
/// resident would be -- and its misses land in scratch slots instead.
///
/// Measured on the walk's own routing (slice 36): `always` 147,505 + 21,636
/// misses, `byFrequency` 110,764 + 16,102 -- 25% fewer bytes read, on both
/// halves of the walk and on both arenas, with no decay horizon to tune. What it
/// must NOT be confused with is frequency EVICTION, which measured far worse
/// than recency (45.4% and 11.9% hit rates): the win is refusing to install, not
/// choosing the victim by count.
nonisolated public enum Inkling2ArenaAdmission: Sendable, Equatable {
    case always
    case byFrequency
}

/// A whole-set arena: every (layer, expert) pair this arena packs has ONE fixed
/// slot for the arena's whole life.
///
/// That is what lets a device address an expert without the host knowing the
/// routing (slice 48). The router's top-k is a device value, so a host that
/// wanted to bind an expert's slot had to stop the queue and read it back -- a
/// commit per visit. With a fixed map the slot is a function of the pair, a
/// dispatch can compute it from the router's own index, and the host never has
/// to look.
///
/// The map is only sound when the arena can hold every pair it packs: with
/// `capacity < pairCount` two pairs would share a slot and a device-addressed
/// read would serve one expert's bytes as another's. `slots(for:)` returns nil
/// in that case, and the arena keeps the recency rule it always had.
nonisolated public struct Inkling2CanonicalSlots: Sendable, Equatable {
    /// The layers this arena packs, in slot-ordinal order.
    public let layers: [Int]
    /// Experts per layer.
    public let experts: Int

    public init(layers: [Int], experts: Int) {
        self.layers = layers
        self.experts = max(0, experts)
    }

    public var pairCount: Int {
        // A layer list and an expert count are both caller-supplied, and this
        // product sizes every slot index and buffer: saturating is a count that
        // can only fail `<= capacity` downstream, where a trap would be a signal.
        let (count, overflow) = layers.count.multipliedReportingOverflow(by: experts)
        return overflow ? Int.max : count
    }

    /// The whole-set map for `layers`, or nil when the arena is not big enough
    /// to give every pair a slot of its own.
    public static func slots(
        for layers: [Int], experts: Int, capacity: Int
    ) -> Inkling2CanonicalSlots? {
        guard !layers.isEmpty, experts > 0 else { return nil }
        let (pairs, overflow) = layers.count.multipliedReportingOverflow(by: experts)
        guard !overflow, pairs <= capacity else { return nil }
        return Inkling2CanonicalSlots(layers: layers, experts: experts)
    }
}

/// One routed expert's addressing, as `inkling_route_plan_f32` writes it and the
/// plan-form expert kernels read it.
///
/// The field order IS the shader's `struct InklingRouteEntry`; both are four
/// 4-byte fields with no padding, which `Inkling2RouteEntryTests` pins against
/// `MemoryLayout<Inkling2RouteEntry>.stride`.
nonisolated public struct Inkling2RouteEntry: Sendable, Equatable {
    /// The arena slot, not a byte offset: a kernel multiplies it by the slot
    /// stride in 64-bit, so the value stays small enough to be exact.
    public var slot: UInt32
    /// `amax[expert] / denominator` for the gate/up projection, 1 when the
    /// layout does not fold an outer scale (MXFP8).
    public var outerGateUp: Float
    /// The same for the down projection, which publishes its own amax.
    public var outerDown: Float
    /// The routing weight this route folds its output in with.
    public var weight: Float

    public init(slot: UInt32, outerGateUp: Float, outerDown: Float, weight: Float = 0) {
        self.slot = slot
        self.outerGateUp = outerGateUp
        self.outerDown = outerDown
        self.weight = weight
    }
}

/// A least-recently-used set of resident (layer, expert) pairs backed by
/// caller-provided slot buffers.
///
/// It owns the BOOKKEEPING only -- which pair occupies which slot, in what
/// order they were last used, and the counters -- and takes the fill as a
/// closure, so the same policy is exercised by a test with an in-memory fill and
/// by the executor with pread. That split is what makes the policy testable
/// without a checkpoint.
nonisolated public final class Inkling2ExpertArena: @unchecked Sendable {
    /// Guards every table below.
    ///
    /// `@unchecked Sendable` is a promise the compiler cannot check, and what it
    /// rests on -- a single-flight engine, so one turn owns the executor -- is a
    /// property of the CALLER and not of this type. The executor's own
    /// `matrixCache` and `bankHeaders` are locked for the same reason (a
    /// measurement probe resolves matrices from the task that times them), and a
    /// cache whose tables are only safe by convention is the sort of claim this
    /// port has had to withdraw before. A recursive lock, because the composed
    /// entries (`slot` asks `resident` then `didFill`) nest.
    private let lock = NSRecursiveLock()
    public let capacity: Int
    public let geometry: Inkling2ExpertSlotGeometry
    /// How many misses the admission rule may read without keeping them. A
    /// visit's fill carries up to `numExpertsPerToken` reroutes, and each needs a
    /// slot that survives until the mixture encodes it, so a caller that wants
    /// `byFrequency` must give it that many. Zero -- the default -- means every
    /// miss keeps its residency, which is what a caller with its own small slot
    /// buffer wants.
    public let scratchSlots: Int
    public let admission: Inkling2ArenaAdmission
    /// The fixed pair-to-slot map, when this arena has one. Nil keeps the
    /// recency rule, evictions included.
    public let canonical: Inkling2CanonicalSlots?
    /// Layer to slot ordinal, so a lookup is not a scan.
    private let canonicalOrdinals: [Int: Int]
    /// How many of the canonical slots hold their pair, so `isComplete` is not a
    /// 3,072-entry scan on every visit.
    private var canonicalFilled = 0
    private var residents: [Inkling2ResidentExpert?]
    /// Most recently used first.
    private var order: [(layer: Int, expert: Int)] = []
    /// Requests per (layer, expert) over the arena's whole life. This is what an
    /// admission filter needs and what frequency EVICTION would also need -- the
    /// difference is that this only decides whether a miss may install, so a
    /// resident is never displaced for a less-wanted expert.
    ///
    /// The key is the PAIR. It used to be `layer * 128 + expert`, which aliases
    /// as soon as one layer has more than 128 experts -- the published
    /// checkpoint routes over 512 -- so every decision past expert 127 was made
    /// with another pair's count.
    private var requests: [RequestKey: Int] = [:]

    private struct RequestKey: Hashable {
        let layer: Int
        let expert: Int
    }

    private var scratchCursor = 0
    private var counters = Inkling2ArenaCounters()

    public init(
        capacity: Int,
        geometry: Inkling2ExpertSlotGeometry,
        scratchSlots: Int = 0,
        admission: Inkling2ArenaAdmission = .always,
        canonical: Inkling2CanonicalSlots? = nil
    ) {
        self.capacity = max(1, capacity)
        self.geometry = geometry
        self.scratchSlots = max(0, scratchSlots)
        self.admission = scratchSlots > 0 ? admission : .always
        self.canonical = canonical
        self.canonicalOrdinals = canonical.map { slots in
            var ordinals: [Int: Int] = [:]
            for (ordinal, layer) in slots.layers.enumerated() { ordinals[layer] = ordinal }
            return ordinals
        } ?? [:]
        self.residents = Array(repeating: nil, count: max(1, capacity))
    }

    /// The slot a pair occupies for the arena's whole life, when there is a
    /// fixed map. Nil for an arena that evicts: there, a slot belongs to
    /// whichever pair reached it last.
    public func canonicalSlot(layer: Int, expert: Int) -> Int? {
        guard let canonical, let ordinal = canonicalOrdinals[layer],
              expert >= 0, expert < canonical.experts else { return nil }
        // Checked, not trusted: `pairCount` saturates on overflow, so a huge
        // layer list can still reach here and `ordinal * experts` would trap.
        let (base, overflow) = ordinal.multipliedReportingOverflow(by: canonical.experts)
        guard !overflow else { return nil }
        let (slot, addOverflow) = base.addingReportingOverflow(expert)
        guard !addOverflow else { return nil }
        return slot < capacity ? slot : nil
    }

    /// Every pair this arena packs is resident, so a device-addressed read
    /// cannot land on another expert's bytes.
    ///
    /// This is the fold's gate. It is deliberately a whole-set answer and not
    /// "no evictions yet": a pair that was never filled has no slot, and a
    /// dispatch that addressed it would compute a plausible number from whoever
    /// holds that slot -- the failure this port refuses to serve.
    public var isComplete: Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let canonical else { return false }
        return canonical.pairCount <= capacity && canonicalFilled >= canonical.pairCount
    }

    /// The slots the arena's buffer must hold: one per resident plus the scratch
    /// ones a bypassed miss is read through.
    public var slotCount: Int { capacity + scratchSlots }

    public var statistics: Inkling2ArenaCounters {
        lock.lock()
        defer { lock.unlock() }
        var snapshot = counters
        snapshot.slotsAllocated = residents.compactMap { $0 }.count
        return snapshot
    }

    /// The slot holding (layer, expert), if any, marking it most recently used.
    public func resident(layer: Int, expert: Int) -> Int? {
        lock.lock()
        defer { lock.unlock() }
        // A fixed map makes this a bounds check and a comparison instead of a
        // scan of the recency list -- the scan slice 47 priced at 10.29 us a
        // visit once the arena held its whole set.
        if canonical != nil {
            guard let slot = canonicalSlot(layer: layer, expert: expert),
                  let entry = residents[slot],
                  entry.layer == layer, entry.expert == expert else { return nil }
            counters.hits += 1
            return slot
        }
        guard let index = order.firstIndex(where: { $0.layer == layer && $0.expert == expert })
        else { return nil }
        let entry = order.remove(at: index)
        // A recency entry can outlive its resident when one oversized batch
        // reserves the same slot twice (the later request wins the slot). The
        // pair is then gone, so this must not count a hit -- it used to count
        // one and return nil, which made the counters and the eviction order
        // disagree with what was actually resident.
        guard let slot = residents.firstIndex(where: {
            $0?.layer == entry.layer && $0?.expert == entry.expert
        }) else { return nil }
        order.insert(entry, at: 0)
        counters.hits += 1
        if admission == .byFrequency { noteRequest(layer: layer, expert: expert) }
        return slot
    }

    /// One request for (layer, expert), for the admission filter. Its `false`
    /// verdict on a cold expert is only correct if a HIT counts as a request
    /// too, which is why `resident` calls this as well -- a filter that only
    /// counted misses would never learn that a resident is wanted.
    @discardableResult
    private func noteRequest(layer: Int, expert: Int) -> Int {
        let key = RequestKey(layer: layer, expert: expert)
        let next = (requests[key] ?? 0) + 1
        requests[key] = next
        return next
    }

    /// Whether `slot` is a scratch slot: a bypassed miss's landing place, which
    /// never holds a residency.
    public func isScratch(slot: Int) -> Bool { slot >= capacity }

    /// Whether (layer, expert) is resident, without asking the arena for it:
    /// `resident` is a REQUEST (it counts a hit and, under admission, a request),
    /// so an inspection that used it would change what it inspected.
    ///
    /// The answer comes from the SLOT MAP, not from the recency list: a
    /// canonical arena decides its slots by pair and keeps no recency (there is
    /// nothing to evict), so an `order` scan answered false for every pair a
    /// whole-set arena held.
    public func isResident(layer: Int, expert: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return residents.contains { $0?.layer == layer && $0?.expert == expert }
    }

    /// The slot to fill for (layer, expert): an empty one, a scratch one when
    /// the admission rule refuses the residency, or the least recently used one
    /// (counted as an eviction). The caller fills it and then calls `didFill`;
    /// `isScratch(slot:)` is the bypass signal -- a scratch slot keeps no
    /// expert, so `didFill` must be told `kept: false` for it.
    public func slotForFill(layer: Int, expert: Int) throws -> Int {
        lock.lock()
        defer { lock.unlock() }
        guard let taken = take(layer: layer, expert: expert) else {
            throw Inkling2ArenaError.pairNotInFixedMap(layer: layer, expert: expert)
        }
        return taken.slot
    }

    /// One miss's slot, and whether that slot KEEPS the expert.
    ///
    /// The residency is recorded HERE, before the bytes arrive, because a batch
    /// needs it: a fill resolves every request of one visit before reading any of
    /// them, and with nothing written into `residents` between two reservations
    /// every miss of the batch would pick the same free slot (slice 34).
    private func take(layer: Int, expert: Int) -> (slot: Int, kept: Bool)? {
        counters.misses += 1
        // A fixed map means the slot is decided by the PAIR, so there is nothing
        // to choose and nothing to evict: a whole-set arena never overflows, and
        // its recency list would be dead bookkeeping.
        if canonical != nil {
            guard let slot = canonicalSlot(layer: layer, expert: expert) else {
                // No rule can place a pair a fixed map does not hold. Falling
                // into the recency path below would either steal a canonical
                // slot (leaving a stale order entry that reports a hit for a
                // pair that is gone) or index an empty order when the arena is
                // full. This is a routing bug, not a cache miss, so the pair is
                // read once without being kept -- exactly the admission
                // filter's bypass -- or refused by name when there is nowhere
                // to put it.
                counters.bypassed += 1
                // A `preconditionFailure` here killed the process on a routing
                // bug from a type whose every other refusal is a named error.
                // The miss this call counted is given back: nothing was asked
                // of the arena that it could answer, so counting it would make a
                // refused request look like a cache miss. The bypass goes back
                // with it -- a bypass is a miss that was READ and not kept, and
                // a refusal reads nothing.
                guard scratchSlots > 0 else {
                    counters.misses -= 1
                    counters.bypassed -= 1
                    return nil
                }
                let slot = capacity + scratchCursor
                scratchCursor = (scratchCursor + 1) % scratchSlots
                return (slot, false)
            }
            if residents[slot] == nil { canonicalFilled += 1 }
            residents[slot] = Inkling2ResidentExpert(
                layer: layer, expert: expert, slot: slot,
                gateUpSourceOffset: 0, downSourceOffset: 0
            )
            return (slot, true)
        }
        let wanted = admission == .byFrequency ? noteRequest(layer: layer, expert: expert) : 0
        if let empty = residents.firstIndex(where: { $0 == nil }) {
            install(empty, layer: layer, expert: expert)
            return (empty, true)
        }
        // Which resident leaves. Recency is the shipped rule; an admission
        // filter has to look at the COLDEST resident rather than the oldest,
        // because the resident it wants to compare against is the one it would
        // actually displace -- evicting a frequent expert to refuse a cold one
        // would be the worse of both rules. The tie-break is recency, so the
        // scan starts at the oldest and keeps a strictly colder resident.
        var victim = order[order.count - 1]
        if admission == .byFrequency {
            func requested(_ entry: (layer: Int, expert: Int)) -> Int {
                requests[RequestKey(layer: entry.layer, expert: entry.expert)] ?? 0
            }
            var coldest = requested(victim)
            for entry in order.reversed() {
                let count = requested(entry)
                if count < coldest {
                    coldest = count
                    victim = entry
                }
            }
            if scratchSlots > 0, wanted <= coldest {
                // Read it, but do not keep it: the resident it would displace
                // has been asked for at least as often. The slot is scratch, so
                // no residency and no eviction -- the next visit misses it
                // again, which is the point.
                counters.bypassed += 1
                let slot = capacity + scratchCursor
                scratchCursor = (scratchCursor + 1) % scratchSlots
                return (slot, false)
            }
        }
        counters.evictions += 1
        order.removeAll { $0.layer == victim.layer && $0.expert == victim.expert }
        let slot = residents.firstIndex {
            $0?.layer == victim.layer && $0?.expert == victim.expert
        } ?? 0
        install(slot, layer: layer, expert: expert)
        return (slot, true)
    }

    private func install(_ slot: Int, layer: Int, expert: Int) {
        residents[slot] = Inkling2ResidentExpert(
            layer: layer, expert: expert, slot: slot,
            gateUpSourceOffset: 0, downSourceOffset: 0
        )
        order.removeAll { $0.layer == layer && $0.expert == expert }
        order.insert((layer, expert), at: 0)
    }

    /// Records a completed fill (and what it cost).
    ///
    /// `kept` false is a bypassed miss: its bytes were read and are billed, but
    /// it took a scratch slot, so it must not read as a resident expert.
    public func didFill(
        slot: Int, layer: Int, expert: Int,
        gateUpSourceOffset: UInt64, downSourceOffset: UInt64,
        bytes: UInt64, preadNanoseconds: UInt64,
        kept: Bool = true
    ) {
        lock.lock()
        defer { lock.unlock() }
        if kept, slot < capacity {
            residents[slot] = Inkling2ResidentExpert(
                layer: layer, expert: expert, slot: slot,
                gateUpSourceOffset: gateUpSourceOffset, downSourceOffset: downSourceOffset
            )
            // A fixed map needs no recency list: nothing in it can be evicted.
            if canonical == nil {
                order.removeAll { $0.layer == layer && $0.expert == expert }
                order.insert((layer, expert), at: 0)
            }
        }
        counters.bytesRead += bytes
        counters.preadNanoseconds += preadNanoseconds
    }

    /// Records a reserved slot's true source offsets and what its read cost.
    ///
    /// A bypassed miss still READ its bytes, so the byte and pread counters are
    /// billed either way; only the residency is skipped, and a scratch slot is
    /// never written into `residents` (`slot >= capacity` would be out of
    /// bounds, and a scratch slot that claimed an expert is exactly the false
    /// hit the arena's own contract forbids).
    private func recordFill(
        slot: Int, kept: Bool, gateUpSourceOffset: UInt64, downSourceOffset: UInt64,
        bytes: UInt64, preadNanoseconds: UInt64
    ) {
        if kept, slot < capacity, let entry = residents[slot] {
            residents[slot] = Inkling2ResidentExpert(
                layer: entry.layer, expert: entry.expert, slot: slot,
                gateUpSourceOffset: gateUpSourceOffset, downSourceOffset: downSourceOffset
            )
        }
        counters.bytesRead += bytes
        counters.preadNanoseconds += preadNanoseconds
    }

    /// The slot buffers, when the arena was given memory to fill. One buffer
    /// holds every slot, `geometry.slotBytes` apart.
    public private(set) var slotBuffer: MTLBuffer?

    /// The slot holding (layer, expert) as the mixture kernel binds it: the
    /// arena's buffer plus the byte offset of that slot's four regions. Nil on a
    /// miss or before a slot buffer was attached -- a caller must fill first, so
    /// a kernel is never handed a slot that holds another expert's bytes.
    public func residentSlot(layer: Int, expert: Int) -> (buffer: MTLBuffer, address: Inkling2ExpertSlotGeometry.SlotAddress, slot: Int)? {
        lock.lock()
        defer { lock.unlock() }
        guard let buffer = slotBuffer,
              let slot = residents.firstIndex(where: { $0?.layer == layer && $0?.expert == expert })
        else { return nil }
        return (buffer, geometry.slotAddress, slot)
    }

    /// Gives the arena a device buffer of `slotCount * geometry.slotBytes`.
    ///
    /// `slotCount` is `capacity + scratchSlots`, not `capacity`: a scratch slot
    /// is a real slot in the same buffer (a bypassed miss's landing place), so a
    /// buffer sized from the capacity alone is short by every scratch slot the
    /// policy asked for. The shipped caller already sizes it that way
    /// (`(capacity + scratch) * geometry.slotBytes`); this note is here because
    /// the doc said `capacity` and a reader sizing a buffer from it would be
    /// writing past the end.
    public func attachSlotBuffer(_ buffer: MTLBuffer) {
        lock.lock()
        defer { lock.unlock() }
        slotBuffer = buffer
    }

    /// The slot holding (layer, expert), filled from `reader` on a miss.
    ///
    /// A hit costs the bookkeeping above. A miss reads the expert's four ranges
    /// -- `w13` weight and scale, `w2` weight and scale -- out of the fused banks
    /// at this expert's offset into its slot, timed, and records what it cost.
    /// Returns the slot index; the caller binds `slotBuffer` at
    /// `slot * geometry.slotBytes`.
    @discardableResult
    public func slot(
        layer: Int, expert: Int, reader: Inkling2ArenaShardReader,
        gateUpSourceOffset: UInt64, gateUpScaleSourceOffset: UInt64,
        downSourceOffset: UInt64, downScaleSourceOffset: UInt64
    ) throws -> Int {
        lock.lock()
        defer { lock.unlock() }
        if let hit = resident(layer: layer, expert: expert) { return hit }
        guard let taken = take(layer: layer, expert: expert) else {
            throw Inkling2ArenaError.pairNotInFixedMap(layer: layer, expert: expert)
        }
        let slot = taken.slot
        guard let buffer = slotBuffer else {
            // Bookkeeping only: the caller fills the slot itself.
            didFill(
                slot: slot, layer: layer, expert: expert,
                gateUpSourceOffset: gateUpSourceOffset, downSourceOffset: downSourceOffset,
                bytes: 0, preadNanoseconds: 0, kept: taken.kept
            )
            return slot
        }
        let base = buffer.contents().advanced(by: slot * geometry.slotBytes)
        let ranges = [
            Inkling2ArenaShardReader.Range(
                fileOffset: Int(clamping: gateUpSourceOffset),
                destination: base.advanced(by: geometry.gateUpWeightOffset),
                length: geometry.gateUpWeightBytes
            ),
            Inkling2ArenaShardReader.Range(
                fileOffset: Int(clamping: gateUpScaleSourceOffset),
                destination: base.advanced(by: geometry.gateUpScaleOffset),
                length: geometry.gateUpScaleBytes
            ),
            Inkling2ArenaShardReader.Range(
                fileOffset: Int(clamping: downSourceOffset),
                destination: base.advanced(by: geometry.downWeightOffset),
                length: geometry.downWeightBytes
            ),
            Inkling2ArenaShardReader.Range(
                fileOffset: Int(clamping: downScaleSourceOffset),
                destination: base.advanced(by: geometry.downScaleOffset),
                length: geometry.downScaleBytes
            )
        ]
        let started = DispatchTime.now().uptimeNanoseconds
        let read: Int
        do {
            read = try reader.read(ranges)
        } catch {
            // `take` already recorded the residency before the bytes arrived.
            // A failed read must not leave it behind: the next lookup would be
            // a HIT and a kernel would read another expert's weights. `fill`
            // guards this the same way.
            evictAll()
            throw error
        }
        let elapsed = DispatchTime.now().uptimeNanoseconds - started
        didFill(
            slot: slot, layer: layer, expert: expert,
            gateUpSourceOffset: gateUpSourceOffset, downSourceOffset: downSourceOffset,
            bytes: UInt64(read), preadNanoseconds: elapsed, kept: taken.kept
        )
        return slot
    }

    /// One expert whose slot this arena is asked to hold, with the four source
    /// offsets its banks put it at.
    public struct FillRequest: Sendable, Equatable {
        public let layer: Int
        public let expert: Int
        public let gateUpSourceOffset: UInt64
        public let gateUpScaleSourceOffset: UInt64
        public let downSourceOffset: UInt64
        public let downScaleSourceOffset: UInt64

        public init(
            layer: Int, expert: Int,
            gateUpSourceOffset: UInt64, gateUpScaleSourceOffset: UInt64,
            downSourceOffset: UInt64, downScaleSourceOffset: UInt64
        ) {
            self.layer = layer
            self.expert = expert
            self.gateUpSourceOffset = gateUpSourceOffset
            self.gateUpScaleSourceOffset = gateUpScaleSourceOffset
            self.downSourceOffset = downSourceOffset
            self.downScaleSourceOffset = downScaleSourceOffset
        }
    }

    /// Fills every miss among `requests` in ONE fan-out, and returns the slots
    /// in request order.
    ///
    /// The mixture knows all of a visit's routed experts before it reads any of
    /// them, so filling them one call at a time asks this SSD for four
    /// concurrent reads when thirty-two are available. Slice 34 measured the
    /// difference at 1.6x on this machine (5.2 GB/s at the shipped depth of 4,
    /// 8.2 GB/s at 32), which is why the mixture calls this rather than `slot`
    /// in a loop.
    ///
    /// The residency bookkeeping is the serial path's, step for step: the same
    /// requests in the same order mark hits, reserve slots and evict the same
    /// victims, so the batch is a shape change and not a policy change. Time in
    /// `pread` is split evenly across the misses, because every miss reads the
    /// same `slotBytes`.
    @discardableResult
    public func fill(
        _ requests: [FillRequest], reader: Inkling2ArenaShardReader
    ) throws -> [Int] {
        lock.lock()
        defer { lock.unlock() }
        guard !requests.isEmpty else { return [] }
        var slots: [Int] = []
        slots.reserveCapacity(requests.count)
        var misses: [(request: FillRequest, slot: Int, kept: Bool)] = []
        for request in requests {
            if let hit = resident(layer: request.layer, expert: request.expert) {
                slots.append(hit)
            } else {
                guard let taken = take(layer: request.layer, expert: request.expert) else {
                    throw Inkling2ArenaError.pairNotInFixedMap(
                        layer: request.layer, expert: request.expert
                    )
                }
                slots.append(taken.slot)
                misses.append((request, taken.slot, taken.kept))
            }
        }
        guard !misses.isEmpty else { return slots }
        guard let buffer = slotBuffer else {
            // Bookkeeping only: the caller fills the slots itself, so there is no
            // read to race and every reservation is recorded.
            for miss in misses {
                recordFill(
                    slot: miss.slot, kept: miss.kept,
                    gateUpSourceOffset: miss.request.gateUpSourceOffset,
                    downSourceOffset: miss.request.downSourceOffset,
                    bytes: 0, preadNanoseconds: 0
                )
            }
            return slots
        }
        // A batch larger than the arena -- which the mixture cannot produce,
        // because it asks for one visit's routing and the arena's floor is that
        // width -- can reserve the same slot twice. Keep the later request, which
        // is the state the serial sequence ends in, and skip the bytes it evicted:
        // reading both into one slot would be a race whose winner is the order the
        // fan-out happened to run in.
        //
        // `slots`, the RETURNED list, still names the reused slot at the earlier
        // request's index: the serial path answers the same way (`take` handed
        // that request the slot before the later reservation evicted it), so this
        // is only "the same as serial" while the arena holds more slots than a
        // visit routes -- the case the caller already refuses. Do not relax that
        // guard; a batch at or past capacity would return a slot whose contents
        // are another expert's.
        var lastReservation: [Int: Int] = [:]
        for (index, miss) in misses.enumerated() { lastReservation[miss.slot] = index }
        for (index, miss) in misses.enumerated() where lastReservation[miss.slot] != index {
            // This pair's slot was taken by a later request of the same batch,
            // so it is no longer resident. Its recency entry has to go with it
            // or it outlives the resident it names.
            order.removeAll {
                $0.layer == miss.request.layer && $0.expert == miss.request.expert
            }
        }
        misses = misses.enumerated()
            .filter { lastReservation[$0.element.slot] == $0.offset }
            .map(\.element)
        var ranges: [Inkling2ArenaShardReader.Range] = []
        ranges.reserveCapacity(misses.count * 4)
        for miss in misses {
            let base = buffer.contents().advanced(by: miss.slot * geometry.slotBytes)
            let request = miss.request
            ranges.append(Inkling2ArenaShardReader.Range(
                fileOffset: Int(clamping: request.gateUpSourceOffset),
                destination: base.advanced(by: geometry.gateUpWeightOffset),
                length: geometry.gateUpWeightBytes
            ))
            ranges.append(Inkling2ArenaShardReader.Range(
                fileOffset: Int(clamping: request.gateUpScaleSourceOffset),
                destination: base.advanced(by: geometry.gateUpScaleOffset),
                length: geometry.gateUpScaleBytes
            ))
            ranges.append(Inkling2ArenaShardReader.Range(
                fileOffset: Int(clamping: request.downSourceOffset),
                destination: base.advanced(by: geometry.downWeightOffset),
                length: geometry.downWeightBytes
            ))
            ranges.append(Inkling2ArenaShardReader.Range(
                fileOffset: Int(clamping: request.downScaleSourceOffset),
                destination: base.advanced(by: geometry.downScaleOffset),
                length: geometry.downScaleBytes
            ))
        }
        let started = DispatchTime.now().uptimeNanoseconds
        let read: Int
        do {
            read = try reader.read(ranges)
        } catch {
            // A reservation whose bytes never arrived must not read as a
            // resident expert: the next call would hit a slot holding another
            // expert's weights, which is a plausible number rather than a crash.
            // The counters keep the misses; only the residency is dropped.
            evictAll()
            throw error
        }
        let elapsed = DispatchTime.now().uptimeNanoseconds - started
        let share = elapsed / UInt64(misses.count)
        let remainder = elapsed - share * UInt64(misses.count)
        // Bytes are split like the time is: the remainder goes to the first few
        // misses, so the per-fill sum is the read total instead of up to
        // `misses.count - 1` bytes short of it.
        let byteShare = read / misses.count
        let byteRemainder = read % misses.count
        for (index, miss) in misses.enumerated() {
            recordFill(
                slot: miss.slot, kept: miss.kept,
                gateUpSourceOffset: miss.request.gateUpSourceOffset,
                downSourceOffset: miss.request.downSourceOffset,
                bytes: UInt64(byteShare + (index < byteRemainder ? 1 : 0)),
                preadNanoseconds: index == 0 ? share + remainder : share
            )
        }
        return slots
    }

    public func evictAll() {
        lock.lock()
        defer { lock.unlock() }
        residents = Array(repeating: nil, count: capacity)
        order.removeAll()
        canonicalFilled = 0
    }

    /// Bills routes a DEVICE addressed itself (slice 48).
    ///
    /// A folded mixture never asks the host for a slot, so without this the
    /// arena's own line reads "0 hit(s)" on a walk that served 9,216 of them --
    /// a statement about host lookups that reads like the cache never ran.
    public func recordDeviceAddresses(_ count: Int) {
        lock.lock()
        defer { lock.unlock() }
        counters.hits += count
    }

    /// Records an expert whose bank this arena cannot hold (see
    /// `Inkling2ArenaCounters.incompatible`). The caller falls back to the mmap.
    public func recordIncompatible() {
        lock.lock()
        defer { lock.unlock() }
        counters.incompatible += 1
    }

    /// One line for the load log / the profile.
    public func describe() -> String {
        lock.lock()
        defer { lock.unlock() }
        let stats = statistics
        let gigabytes = Double(stats.bytesRead) / 1_073_741_824
        return "expert arena \(capacity) slot(s) of \(geometry.slotBytes) B: "
            + "\(stats.hits) hit(s), \(stats.misses) miss(es), \(stats.evictions) eviction(s), "
            + "\(stats.bypassed) bypassed (" + (admission == .byFrequency ? "admission" : "always")
            + (scratchSlots > 0 ? ", \(scratchSlots) scratch" : "") + "), "
            + String(format: "%.2f GB read in %.1f ms (%.1f GB/s), hit rate %.1f%%",
                     gigabytes, Double(stats.preadNanoseconds) / 1_000_000,
                     stats.preadNanoseconds > 0
                        ? gigabytes / (Double(stats.preadNanoseconds) / 1_000_000_000) : 0,
                     100 * stats.hitRate)
            + (stats.incompatible > 0 ? ", \(stats.incompatible) refused (a bank this slot cannot hold)" : "")
            + (canonical.map { slots in
                ", \(canonicalFilled)/\(slots.pairCount) pair(s) at a fixed slot"
                    + (isComplete ? " (complete, device-addressable)" : "")
            } ?? "")
    }
}
