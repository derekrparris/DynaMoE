//
//  NemoChonkExpertArena.swift
//  DynaMoE
//
//  The routed-expert arena for Mistral 5 Nano: 47.92 GB of packed MXFP4
//  experts, 0.936 GB touched per position, held in a bounded number of slots
//  and filled from the shard files (a `memcpy` from the already-mapped shards
//  when the process has them mapped, else `pread`).
//
//  The Inkling 2 arena (`Inkling2ExpertArena.swift`) is the precedent; this is
//  the same shape with the parts NemoChonk does not need removed. What is
//  different:
//
//    * Every routed expert in the checkpoint has the SAME geometry: w1 is
//      `[4096][384]` packed bytes with a `[4096][24]` scale bank, w2 is
//      `[768][2048]` with a `[768][128]` scale bank. There is no per-layer
//      layout to resolve and no fused bank to slice: one expert is four
//      tensors, so a slot is four ranges.
//    * The four tensors are separate entries in the catalog, so a fill is four
//      ranges per expert and the arena carries no bank header. When the shard
//      file is already mapped in the process (the engine's zero-copy Metal
//      buffers wrap the Rust `mmap`), the fill is a `memcpy` from that mapping;
//      otherwise it is four `pread`s. The mapped form measured 1.033x in situ
//      (`testTheMappedExpertFillAgainstThePreadOne`).
//
//  The admission policy is measured, not guessed. `NemoChonkExpertReuseTests`
//  ran the reference prompt and recorded 4,480 router selections over 16
//  positions: 2,071 distinct (block, expert) pairs, and an LRU of 2,048 slots
//  gets a 53.8% hit rate (512 slots: 36.8%; 256 or fewer: 0%, because one
//  position touches 280 experts and a smaller cache never survives to the next
//  position). So the arena is a plain LRU and the capacity is the caller's
//  budget: `NemoChonkMemoryPlan.affordableExpertSlots` prices it.
//
//  A failed read evicts everything rather than leaving a reservation behind:
//  a slot whose bytes never arrived would be a HIT on the next lookup, and a
//  kernel would read another expert's weights as a plausible number.
//

import Foundation
import Metal

// MARK: - Errors

nonisolated public enum NemoChonkArenaError: Error, Equatable, CustomStringConvertible {
    case cannotOpen(String)
    case rangeOutsideTheShard(path: String, offset: Int, length: Int, fileSize: Int)
    case shortRead(path: String, offset: Int, wanted: Int, got: Int)
    case unknownExpert(layer: Int, expert: Int)
    case noSlotBuffer
    /// Every slot is pinned by an in-flight fill, so there is nothing safe to
    /// evict.
    case allSlotsPinned
    /// This pair is already being filled by an in-flight fill: its bytes have
    /// not landed, so it is neither resident nor safe to reserve a second slot
    /// for.
    case pairPinned(layer: Int, expert: Int)
    /// A `(layer, expert)` pair that the arena's `layer * 65_536 + expert`
    /// key cannot represent (it would alias another pair).
    case pairNotRepresentable(layer: Int, expert: Int)
    /// A `PendingFill` was handed to an arena that did not create it.
    case fillBelongsToAnotherArena
    /// A `PendingFill` was finished twice (which would unpin another fill's
    /// slots).
    case fillAlreadyFinished

    public var description: String {
        switch self {
        case .cannotOpen(let detail):
            return "NemoChonk expert arena cannot open \(detail)"
        case .rangeOutsideTheShard(let path, let offset, let length, let fileSize):
            return "NemoChonk expert arena: \(path) range \(offset)+\(length) is outside the \(fileSize)-byte file"
        case .shortRead(let path, let offset, let wanted, let got):
            return "NemoChonk expert arena: \(path) read \(got) of \(wanted) bytes at \(offset)"
        case .unknownExpert(let layer, let expert):
            return "NemoChonk expert arena: no expert \(expert) in layer \(layer)"
        case .noSlotBuffer:
            return "NemoChonk expert arena has no slot buffer"
        case .allSlotsPinned:
            return "NemoChonk expert arena has every slot pinned by an in-flight fill"
        case .pairPinned(let layer, let expert):
            return "NemoChonk expert arena: expert \(expert) in layer \(layer) is being filled right now"
        case .pairNotRepresentable(let layer, let expert):
            return "NemoChonk expert arena: pair (\(layer), \(expert)) cannot be keyed"
        case .fillBelongsToAnotherArena:
            return "NemoChonk expert arena: that fill was created by another arena"
        case .fillAlreadyFinished:
            return "NemoChonk expert arena: that fill has already finished"
        }
    }
}

/// One-shot latch shared by every copy of a `PendingFill` value: a fill's
/// ranges and pins may be claimed once and only once.
nonisolated final class NemoChonkFillLatch: @unchecked Sendable {
    private let lock = NSLock()
    private var claimed = false

    func claim() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if claimed { return false }
        claimed = true
        return true
    }
}

// MARK: - Slot geometry

/// One expert's four regions inside a slot, in bytes.
///
/// The geometry is uniform across the checkpoint: every routed expert is the
/// same shape, so this is derived once from the config and the stored widths.
nonisolated public struct NemoChonkExpertSlotGeometry: Sendable, Equatable {
    /// `w1.weight`: `[expertHiddenDim][expertLatentDim / 2]` packed bytes.
    public let w1WeightBytes: Int
    /// `w1.weight_scale`: `[expertHiddenDim][expertLatentDim / 32]` e8m0 bytes.
    public let w1ScaleBytes: Int
    /// `w2.weight`: `[expertLatentDim][expertHiddenDim / 2]` packed bytes.
    public let w2WeightBytes: Int
    /// `w2.weight_scale`: `[expertLatentDim][expertHiddenDim / 32]` e8m0 bytes.
    public let w2ScaleBytes: Int

    public var w1WeightOffset: Int { 0 }
    public var w1ScaleOffset: Int { w1WeightBytes }
    public var w2WeightOffset: Int { w1ScaleOffset + w1ScaleBytes }
    public var w2ScaleOffset: Int { w2WeightOffset + w2WeightBytes }
    public var slotBytes: Int { w2ScaleOffset + w2ScaleBytes }

    /// Whether every region is non-negative and every offset and total fits
    /// in an `Int`.
    ///
    /// The offsets are sums of the four region widths, and `make` checks them
    /// so a geometry it returns cannot trap in `w2ScaleOffset` or
    /// `slotBytes`. `NemoChonkExpertArena.init` checks this too, because the
    /// memberwise initializer is public and a hand-built geometry could
    /// otherwise overflow `capacity * slotBytes` before Metal sees anything.
    public var offsetsFit: Bool {
        let parts = [w1WeightBytes, w1ScaleBytes, w2WeightBytes, w2ScaleBytes]
        guard parts.allSatisfy({ $0 >= 0 }) else { return false }
        var sum = 0
        for part in parts {
            let (next, overflow) = sum.addingReportingOverflow(part)
            if overflow { return false }
            sum = next
        }
        return true
    }

    public init(
        w1WeightBytes: Int, w1ScaleBytes: Int, w2WeightBytes: Int, w2ScaleBytes: Int
    ) {
        self.w1WeightBytes = w1WeightBytes
        self.w1ScaleBytes = w1ScaleBytes
        self.w2WeightBytes = w2WeightBytes
        self.w2ScaleBytes = w2ScaleBytes
    }

    /// The geometry the config implies: packed MXFP4 is two nibbles per byte,
    /// the scale bank is one e8m0 byte per 32 logical columns.
    public static func make(config: NemoChonkConfig) -> NemoChonkExpertSlotGeometry? {
        make(hidden: config.moe.expertHiddenDim, latent: config.moe.expertLatentDim)
    }

    /// The geometry for one expert's hidden and latent widths.
    ///
    /// Separate from the config overload so the overflow refusal can be tested
    /// without building a whole config.
    public static func make(hidden: Int, latent: Int) -> NemoChonkExpertSlotGeometry? {
        guard hidden > 0, latent > 0, latent % 32 == 0, hidden % 32 == 0 else { return nil }
        // Checked: the geometry is derived from a downloaded `params.json`, and
        // an unchecked product traps the process instead of refusing.
        func product(_ a: Int, _ b: Int) -> Int? {
            let (value, overflow) = a.multipliedReportingOverflow(by: b)
            return overflow ? nil : value
        }
        guard let w1Weight = product(hidden, latent / 2),
              let w1Scale = product(hidden, latent / 32),
              let w2Weight = product(latent, hidden / 2),
              let w2Scale = product(latent, hidden / 32) else { return nil }
        let geometry = NemoChonkExpertSlotGeometry(
            w1WeightBytes: w1Weight, w1ScaleBytes: w1Scale,
            w2WeightBytes: w2Weight, w2ScaleBytes: w2Scale
        )
        // The four regions individually fitting does not mean their sum does;
        // the offsets are checked additions.
        guard geometry.offsetsFit else { return nil }
        return geometry
    }
}

// MARK: - Counters

nonisolated public struct NemoChonkArenaCounters: Sendable, Equatable {
    public var hits: Int = 0
    public var misses: Int = 0
    public var evictions: Int = 0
    public var bytesRead: UInt64 = 0
    public var preadNanoseconds: UInt64 = 0
    /// Misses that were a pair this arena had never loaded, and misses that
    /// were a pair it had loaded, evicted and is loading again.
    ///
    /// The DeepSeek path measured the difference as the whole question of
    /// replacement policy (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #58"): a
    /// compulsory miss is a floor no policy can remove, and only the re-fetch
    /// column is what LFU could win back. Off unless `recordsMissComposition`
    /// is set, because classifying a miss costs a hash insert.
    public var firstTouchMisses: Int = 0
    public var refetchMisses: Int = 0
    /// Fills that could not reserve every expert they were asked for because
    /// the arena's capacity ran out mid-block. A non-zero count means a block
    /// ran with fewer slots than its own routing needed (the arena is below
    /// `NemoChonkArenaCapacity.minimumBlockSlots`), which is a configuration
    /// error the engine's floor is supposed to prevent.
    public var truncatedFills: Int = 0

    public init() {}

    public var hitRate: Double {
        let total = hits + misses
        return total > 0 ? Double(hits) / Double(total) : 0
    }
}

// MARK: - Shard reader

/// `pread` over the checkpoint's shard files, one descriptor per shard.
///
/// The arena reads ranges that are NOT 256-byte aligned (a tensor's offset is
/// whatever the safetensors header says), so the destination is a raw pointer
/// into a slot buffer and the offset is the file's own.
nonisolated public final class NemoChonkArenaShardReader: @unchecked Sendable {
    public struct Range {
        public let shard: Int
        public let fileOffset: Int
        public let destination: UnsafeMutableRawPointer
        public let length: Int
        public init(
            shard: Int, fileOffset: Int, destination: UnsafeMutableRawPointer, length: Int
        ) {
            self.shard = shard
            self.fileOffset = fileOffset
            self.destination = destination
            self.length = length
        }
    }

    /// A shard's bytes as this process already has them mapped: the engine's
    /// zero-copy Metal buffers wrap the Rust `mmap` of the shard file.
    ///
    /// `base` is the file at `fileOffset`, `length` bytes long. The reader
    /// keeps a mapping only when it covers the WHOLE file
    /// (`fileOffset == 0`, `length == fileSizes[shard]`), so a segmented
    /// model (whose buffers are slices) falls back to `pread` rather than
    /// addressing the wrong bytes.
    public struct MappedShard: @unchecked Sendable {
        /// The buffer whose storage `base` points into.
        ///
        /// Held (not just its pointer) so the mapping outlives the reader: a
        /// raw `UnsafeRawPointer` to an `MTLBuffer`'s contents dangles the
        /// moment the buffer is released, and a background fill would then
        /// `memcpy` from unmapped memory.
        public let buffer: MTLBuffer
        public let fileOffset: Int
        public let length: Int

        public var base: UnsafeRawPointer { UnsafeRawPointer(buffer.contents()) }

        /// Whether the declared window actually lies inside the buffer. A
        /// mapping whose `length` or `fileOffset` runs past its own
        /// `MTLBuffer` must never be `memcpy`'d from.
        public var isUsable: Bool {
            guard fileOffset >= 0, length >= 0 else { return false }
            let (end, overflow) = fileOffset.addingReportingOverflow(length)
            return !overflow && end <= buffer.length
        }

        public init(buffer: MTLBuffer, fileOffset: Int, length: Int) {
            self.buffer = buffer
            self.fileOffset = fileOffset
            self.length = length
        }
    }

    public let paths: [String]
    public let fileSizes: [Int]
    private let descriptors: [Int32]
    private let mappedShards: [Int: MappedShard]
    /// Diagnostic seam: fill from the mapped shards with `memcpy` instead of
    /// `pread`. Measured with `testTheMappedExpertFillAgainstThePreadOne`.
    /// Diagnostic seam: fill from the mapped shards with `memcpy` instead of
    /// `pread`. Read and written under the reader's lock, the same lock
    /// `read` holds while it copies from the mapping.
    public var usesMappedRead: Bool {
        get {
            lock.lock()
            defer { lock.unlock() }
            return mappedReadEnabled
        }
        set {
            lock.lock()
            mappedReadEnabled = newValue
            lock.unlock()
        }
    }
    private var mappedReadEnabled = true
    private let lock = NSLock()
    private var isClosed = false

    /// Opens one descriptor per shard, in shard-index order.
    ///
    /// `mappedShards` are the shards the process already has mapped (the
    /// engine's zero-copy Metal buffers); a range on such a shard is copied
    /// with `memcpy` instead of a `pread` syscall.
    public init(urls: [URL], mappedShards: [Int: MappedShard] = [:]) throws {
        var descriptors: [Int32] = []
        var sizes: [Int] = []
        for url in urls {
            let fd = open(url.path, O_RDONLY | O_CLOEXEC)
            guard fd >= 0 else {
                for openFd in descriptors { close(openFd) }
                throw NemoChonkArenaError.cannotOpen("\(url.lastPathComponent): errno \(errno)")
            }
            var status = stat()
            guard fstat(fd, &status) == 0 else {
                let code = errno
                close(fd)
                for openFd in descriptors { close(openFd) }
                throw NemoChonkArenaError.cannotOpen("\(url.lastPathComponent): fstat failed, errno \(code)")
            }
            descriptors.append(fd)
            sizes.append(Int(status.st_size))
        }
        self.descriptors = descriptors
        self.paths = urls.map(\.lastPathComponent)
        self.fileSizes = sizes
        var accepted: [Int: MappedShard] = [:]
        for (shard, mapped) in mappedShards
        where shard >= 0 && shard < sizes.count
            && mapped.isUsable
            && mapped.fileOffset == 0 && mapped.length == sizes[shard] {
            accepted[shard] = mapped
        }
        self.mappedShards = accepted
    }

    deinit { closeNow() }

    public func closeNow() {
        lock.lock()
        defer { lock.unlock() }
        guard !isClosed else { return }
        isClosed = true
        for fd in descriptors { close(fd) }
    }

    /// Reads every range, in parallel when there are several. Returns the
    /// bytes read.
    @discardableResult
    public func read(_ ranges: [Range]) throws -> Int {
        guard !ranges.isEmpty else { return 0 }
        lock.lock()
        defer { lock.unlock() }
        guard !isClosed else { throw NemoChonkArenaError.cannotOpen("the reader was closed") }
        for range in ranges {
            guard range.shard >= 0, range.shard < fileSizes.count else {
                throw NemoChonkArenaError.rangeOutsideTheShard(
                    path: "shard \(range.shard)", offset: range.fileOffset,
                    length: range.length, fileSize: 0
                )
            }
            let (end, overflow) = range.fileOffset.addingReportingOverflow(range.length)
            guard range.fileOffset >= 0, range.length >= 0, !overflow,
                  end <= fileSizes[range.shard] else {
                throw NemoChonkArenaError.rangeOutsideTheShard(
                    path: paths[range.shard], offset: range.fileOffset,
                    length: range.length, fileSize: fileSizes[range.shard]
                )
            }
        }
        let descriptors = self.descriptors
        let paths = self.paths
        let mappedShards = self.mappedShards
        let usesMappedRead = self.mappedReadEnabled
        let failure = NemoChonkReadFailure()
        let readOne: @Sendable (Int) -> Void = { index in
            let range = ranges[index]
            // A shard the process already has mapped: the bytes are at
            // `base + fileOffset` and the range was validated against the
            // file size, which the mapping covers in full.
            if usesMappedRead, let mapped = mappedShards[range.shard], mapped.isUsable,
               range.length <= mapped.length - range.fileOffset {
                memcpy(
                    range.destination,
                    mapped.base.advanced(by: range.fileOffset),
                    range.length
                )
                return
            }
            let fd = descriptors[range.shard]
            let path = paths[range.shard]
            var total = 0
            while total < range.length {
                let got = pread(
                    fd, range.destination.advanced(by: total),
                    range.length - total, off_t(range.fileOffset + total)
                )
                if got < 0 {
                    if errno == EINTR { continue }
                    failure.record(.shortRead(
                        path: path, offset: range.fileOffset + total,
                        wanted: range.length - total, got: Int(got)
                    ))
                    return
                }
                if got == 0 {
                    failure.record(.shortRead(
                        path: path, offset: range.fileOffset + total,
                        wanted: range.length - total, got: 0
                    ))
                    return
                }
                total += got
            }
        }
        if ranges.count >= 2 {
            DispatchQueue.concurrentPerform(iterations: ranges.count, execute: readOne)
        } else {
            readOne(0)
        }
        if let first = failure.first { throw first }
        return ranges.reduce(0) { $0 + $1.length }
    }
}

nonisolated private final class NemoChonkReadFailure: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: NemoChonkArenaError?

    func record(_ error: NemoChonkArenaError) {
        lock.lock()
        if stored == nil { stored = error }
        lock.unlock()
    }

    var first: NemoChonkArenaError? {
        lock.lock()
        defer { lock.unlock() }
        return stored
    }
}

// MARK: - Where one expert's four tensors live

/// One routed expert's four tensors, as (shard, file offset) pairs.
nonisolated public struct NemoChonkExpertOffsets: Sendable, Equatable {
    public let w1WeightShard: Int
    public let w1WeightOffset: Int
    public let w1ScaleShard: Int
    public let w1ScaleOffset: Int
    public let w2WeightShard: Int
    public let w2WeightOffset: Int
    public let w2ScaleShard: Int
    public let w2ScaleOffset: Int

    public init(
        w1WeightShard: Int, w1WeightOffset: Int,
        w1ScaleShard: Int, w1ScaleOffset: Int,
        w2WeightShard: Int, w2WeightOffset: Int,
        w2ScaleShard: Int, w2ScaleOffset: Int
    ) {
        self.w1WeightShard = w1WeightShard
        self.w1WeightOffset = w1WeightOffset
        self.w1ScaleShard = w1ScaleShard
        self.w1ScaleOffset = w1ScaleOffset
        self.w2WeightShard = w2WeightShard
        self.w2WeightOffset = w2WeightOffset
        self.w2ScaleShard = w2ScaleShard
        self.w2ScaleOffset = w2ScaleOffset
    }

    /// One contiguous file range covering all four tensors, when the
    /// checkpoint stores them that way.
    ///
    /// Every routed expert in the published checkpoint has its four tensors
    /// contiguous in the SAME shard, in exactly the slot layout's order
    /// (w1.weight, w1.weight_scale, w2.weight, w2.weight_scale) -- verified
    /// over the whole index. So a fill COULD be one `pread` of 3,342,336 bytes
    /// instead of four.
    ///
    /// **It is slower.** `testTheExpertFillCoalescesIntoOneRead`, 6 rounds
    /// interleaved, arena evicted per arm: one read 2.26 s against four reads
    /// 2.24 s, 0.995x. The four-range form runs `concurrentPerform` over the
    /// four ranges, and that parallelism is worth more than the syscalls. The
    /// seam is kept so the A/B can be re-run; the split read is the default.
    public func coalescedRange(
        geometry: NemoChonkExpertSlotGeometry
    ) -> (shard: Int, offset: Int, length: Int)? {
        guard w1WeightShard == w1ScaleShard,
              w1WeightShard == w2WeightShard,
              w1WeightShard == w2ScaleShard else { return nil }
        let (w1End, o1) = w1WeightOffset.addingReportingOverflow(geometry.w1WeightBytes)
        let (w1ScaleEnd, o2) = w1ScaleOffset.addingReportingOverflow(geometry.w1ScaleBytes)
        let (w2End, o3) = w2WeightOffset.addingReportingOverflow(geometry.w2WeightBytes)
        guard !o1, !o2, !o3,
              w1End == w1ScaleOffset,
              w1ScaleEnd == w2WeightOffset,
              w2End == w2ScaleOffset else { return nil }
        return (w1WeightShard, w1WeightOffset, geometry.slotBytes)
    }

    /// Resolves one expert's four tensors from the catalog.
    ///
    /// `shardFileOrigins` is where each mapped shard's buffer starts inside
    /// the file it came from (`InferenceEngine.shardFileOrigins`): after
    /// segmentation a tensor's catalog offset is segment-relative, and a
    /// `pread` addresses the FILE. A segmented shard's offsets therefore need
    /// the origin added back; an unsplit shard's origin is 0 and can be absent
    /// from the map.
    public static func resolve(
        layer: Int, expert: Int, catalog: NemoChonkWeightCatalog,
        shardFileOrigins: [UInt32: UInt64] = [:]
    ) -> NemoChonkExpertOffsets? {
        let base = "layers.\(layer).experts.\(expert)"
        guard let w1 = catalog.tensor("\(base).w1.weight"),
              let w1s = catalog.tensor("\(base).w1.weight_scale"),
              let w2 = catalog.tensor("\(base).w2.weight"),
              let w2s = catalog.tensor("\(base).w2.weight_scale") else { return nil }
        func fileOffset(_ ref: NemoChonkTensorRef) -> Int? {
            let origin = shardFileOrigins[ref.shardIndex] ?? 0
            let (offset, overflow) = ref.byteOffset.addingReportingOverflow(origin)
            guard !overflow else { return nil }
            return Int(exactly: offset)
        }
        guard let w1Shard = Int(exactly: w1.shardIndex),
              let w1sShard = Int(exactly: w1s.shardIndex),
              let w2Shard = Int(exactly: w2.shardIndex),
              let w2sShard = Int(exactly: w2s.shardIndex),
              let w1Offset = fileOffset(w1),
              let w1sOffset = fileOffset(w1s),
              let w2Offset = fileOffset(w2),
              let w2sOffset = fileOffset(w2s) else { return nil }
        return NemoChonkExpertOffsets(
            w1WeightShard: w1Shard, w1WeightOffset: w1Offset,
            w1ScaleShard: w1sShard, w1ScaleOffset: w1sOffset,
            w2WeightShard: w2Shard, w2WeightOffset: w2Offset,
            w2ScaleShard: w2sShard, w2ScaleOffset: w2sOffset
        )
    }
}

// MARK: - The arena

/// A bounded set of routed-expert slots, filled by `pread` and evicted LRU.
///
/// The capacity is the caller's: `NemoChonkMemoryPlan.affordableExpertSlots`
/// prices it from the machine's memory. The admission policy is plain LRU,
/// which is what the measured reuse supports (2,048 slots -> 53.8% hit rate on
/// the reference prompt; 512 -> 36.8%).
nonisolated public final class NemoChonkExpertArena: @unchecked Sendable {
    public let capacity: Int
    public let geometry: NemoChonkExpertSlotGeometry
    /// The buffer the slots live in: `capacity * geometry.slotBytes`, shared
    /// so a kernel reads it and `pread` writes it.
    public let slotBuffer: MTLBuffer
    private let lock = NSRecursiveLock()
    /// The (layer, expert) pair each slot holds, or -1 when the slot is free.
    /// Two flat arrays rather than an optional tuple so the LRU bookkeeping
    /// below is index arithmetic and not array-of-enum traffic.
    private var slotLayer: [Int]
    private var slotExpert: [Int]
    /// (layer, expert) -> slot. This is the O(1) half of the lookup: the
    /// previous form scanned `order` and `residents` linearly (2,048 entries
    /// each) on every call, which measured 0.5 ms/position of pure CPU inside
    /// a 3.26 s prefill -- 128 ms of the wall, for 42,112 lookups.
    private var slotByPair: [Int: Int] = [:]
    /// Intrusive LRU list over slot indices: `lruHead` is most recently used,
    /// `lruTail` least recently used, -1 at either end. `order.remove(at:)`
    /// plus `order.insert(at: 0)` was an O(n) memmove per hit.
    private var lruPrev: [Int]
    private var lruNext: [Int]
    private var lruHead = -1
    private var lruTail = -1
    /// Free slots as a stack, lowest index first, so the first fill is slot 0
    /// exactly as the old `firstIndex(where: { $0 == nil })` chose.
    private var freeSlots: [Int]
    private var counters = NemoChonkArenaCounters()
    /// How many in-flight fills hold each slot.
    ///
    /// A `beginPrefill` reservation is only a name in the slot table until the
    /// bytes arrive: a concurrent `slot()` or `evictAll()` could otherwise
    /// reuse a slot while the background read is still writing it (the lock is
    /// dropped for the read). A pinned slot is never chosen as an eviction
    /// victim, and `evictAll` leaves it alone.
    private var slotPins: [Int]

    /// Diagnostic seam: do the lookup the way the arena did before the
    /// index, with a linear scan of the slot table and an O(n) LRU move.
    ///
    /// The two arms are the same policy and the same slots -- only the
    /// bookkeeping differs -- so this is an A/B of the DATA STRUCTURE and
    /// nothing else, which is what makes the win measurable on a machine whose
    /// run-to-run drift (3.54-3.80 s for the same 256 positions) is wider than
    /// the win itself.
    /// Read and written under the arena's lock, and turning it ON rebuilds
    /// `linearOrder` from the slot table: the seam used to be a bare stored
    /// property, so flipping it on a POPULATED arena left the linear order
    /// empty while every slot was occupied -- `take` then found no free slot
    /// and no victim and refused every miss with `allSlotsPinned`.
    public var usesLinearLookup: Bool {
        get {
            lock.lock()
            defer { lock.unlock() }
            return linearLookupEnabled
        }
        set {
            lock.lock()
            defer { lock.unlock() }
            guard linearLookupEnabled != newValue else { return }
            linearLookupEnabled = newValue
            if newValue {
                // Most recently used first: the intrusive list's head is the
                // most recent, so walk it from the head.
                var order: [(layer: Int, expert: Int)] = []
                var slot = lruHead
                while slot >= 0 {
                    order.append((slotLayer[slot], slotExpert[slot]))
                    slot = lruNext[slot]
                }
                linearOrder = order
            } else {
                // Turning the seam OFF on a populated linear-run arena used to
                // leave `slotByPair`/`freeSlots`/the intrusive LRU list stale
                // (they are only updated by the indexed arm), so ownership was
                // corrupt: a pair the linear arm had evicted still read as
                // resident, a slot it had reused read as free, and the LRU list
                // was empty so every miss refused with `allSlotsPinned`. Rebuild
                // all three from `linearOrder` (most recently used first) and
                // the slot table, which is the one thing both arms keep in step.
                slotByPair.removeAll(keepingCapacity: true)
                for slot in 0..<capacity where slotLayer[slot] >= 0 {
                    slotByPair[pairKey(slotLayer[slot], slotExpert[slot])] = slot
                }
                freeSlots = Array(
                    (0..<capacity).filter { slotLayer[$0] < 0 }.reversed()
                )
                // `linearOrder` is most-recently-used first, so it IS the
                // intrusive list walked from the head.
                var previous = -1
                var head = -1
                for entry in linearOrder {
                    guard let slot = slotLayer.indices.first(where: {
                        slotLayer[$0] == entry.layer && slotExpert[$0] == entry.expert
                    }) else { continue }
                    lruPrev[slot] = previous
                    lruNext[slot] = -1
                    if previous >= 0 { lruNext[previous] = slot } else { head = slot }
                    previous = slot
                }
                lruHead = head
                lruTail = previous
            }
        }
    }
    private var linearLookupEnabled = false
    /// The linear arm's LRU order, most recently used first -- the array the
    /// arena kept before the intrusive list. Only touched while
    /// `usesLinearLookup` is on.
    private var linearOrder: [(layer: Int, expert: Int)] = []

    /// Diagnostic seam: read an expert's four tensors as ONE coalesced range
    /// instead of four.
    ///
    /// Measured SLOWER (0.995x, `testTheExpertFillCoalescesIntoOneRead`): the
    /// four-range form's `concurrentPerform` is worth more than the syscalls
    /// it costs. Off in every production path.
    ///
    /// Lock-guarded (like `usesLinearLookup`): these diagnostic flags are read
    /// from the arena's own methods and set from tests, and a bare stored var
    /// on an `@unchecked Sendable` type is a data race.
    private let flagsLock = NSLock()
    private var coalescedExpertReadEnabled = false
    private var skipsExpertFillEnabled = false
    private var recordsMissCompositionEnabled = false

    public var usesCoalescedExpertRead: Bool {
        get {
            flagsLock.lock()
            defer { flagsLock.unlock() }
            return coalescedExpertReadEnabled
        }
        set {
            flagsLock.lock()
            coalescedExpertReadEnabled = newValue
            flagsLock.unlock()
        }
    }

    /// Diagnostic seam: take the slot on a miss but do NOT `pread` the bytes.
    ///
    /// The output is wrong on purpose -- this is how the arena fill's share of
    /// the wall is measured rather than inferred from a pread timer that sits
    /// beside a GPU queue that may or may not be idle. The slot bookkeeping is
    /// unchanged, so the hit/miss pattern is the same and the only difference
    /// is the disk read.
    public var skipsExpertFill: Bool {
        get {
            flagsLock.lock()
            defer { flagsLock.unlock() }
            return skipsExpertFillEnabled
        }
        set {
            flagsLock.lock()
            skipsExpertFillEnabled = newValue
            flagsLock.unlock()
        }
    }

    /// Whether a miss is classified as a first touch or a re-fetch. Off in
    /// production: the `Set` only grows while it is on.
    public var recordsMissComposition: Bool {
        get {
            flagsLock.lock()
            defer { flagsLock.unlock() }
            return recordsMissCompositionEnabled
        }
        set {
            flagsLock.lock()
            recordsMissCompositionEnabled = newValue
            flagsLock.unlock()
        }
    }
    private var touchedPairs: Set<Int> = []
    /// Distinct (layer, expert) pairs touched since the last `resetCounters`.
    public var distinctPairs: Int {
        lock.lock()
        defer { lock.unlock() }
        return touchedPairs.count
    }

    public init(
        capacity: Int,
        geometry: NemoChonkExpertSlotGeometry,
        device: MTLDevice
    ) throws {
        let capacity = max(1, capacity)
        let (bytes, overflow) = capacity.multipliedReportingOverflow(by: geometry.slotBytes)
        guard geometry.offsetsFit, !overflow, bytes > 0 else {
            throw NemoChonkArenaError.noSlotBuffer
        }
        self.capacity = capacity
        self.geometry = geometry
        guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw NemoChonkArenaError.noSlotBuffer
        }
        self.slotBuffer = buffer
        self.slotLayer = Array(repeating: -1, count: capacity)
        self.slotExpert = Array(repeating: -1, count: capacity)
        self.lruPrev = Array(repeating: -1, count: capacity)
        self.lruNext = Array(repeating: -1, count: capacity)
        self.freeSlots = Array((0..<capacity).reversed())
        self.slotPins = Array(repeating: 0, count: capacity)
    }

    /// The dictionary key for one (layer, expert) pair.
    ///
    /// `layer * 65_536 + expert` aliases at `expert >= 65_536` (two different
    /// pairs would share a key and one expert's slot would answer the other's
    /// weights). The published checkpoint has 512 experts and 40 blocks, but
    /// `moe.num_experts` is a downloaded number: a value at or past the radix
    /// is refused by name rather than silently aliased.
    private func pairKey(_ layer: Int, _ expert: Int) -> Int {
        let radix = 65_536
        precondition(
            Self.pairKeyIsRepresentable(layer: layer, expert: expert),
            "NemoChonk arena pair (\(layer), \(expert)) aliases at radix \(radix)"
        )
        return layer * radix + expert
    }

    /// Whether a (layer, expert) pair can be keyed at all.
    static func pairKeyIsRepresentable(layer: Int, expert: Int) -> Bool {
        layer >= 0 && expert >= 0 && expert < 65_536 && layer < 65_536
    }

    /// Unlinks a slot from the LRU list.
    private func detach(_ slot: Int) {
        let p = lruPrev[slot]
        let n = lruNext[slot]
        if p >= 0 { lruNext[p] = n } else { lruHead = n }
        if n >= 0 { lruPrev[n] = p } else { lruTail = p }
        lruPrev[slot] = -1
        lruNext[slot] = -1
    }

    /// Puts a slot at the most-recently-used end.
    private func pushFront(_ slot: Int) {
        lruPrev[slot] = -1
        lruNext[slot] = lruHead
        if lruHead >= 0 { lruPrev[lruHead] = slot }
        lruHead = slot
        if lruTail < 0 { lruTail = slot }
    }

    /// Marks a slot most recently used. O(1): the list is intrusive.
    ///
    /// A slot that is NOT in the list is left alone. `detach` on an unlinked
    /// slot reads `lruPrev`/`lruNext` as -1 and sets `lruHead = lruTail = -1`,
    /// which DROPS every other slot from the list; `pushFront` then makes the
    /// stray slot the whole list. A caller that reaches here with a slot the
    /// arena no longer holds (a `PendingFill` that outlived its fill) would
    /// corrupt the eviction order rather than just answer nothing.
    private func touch(_ slot: Int) {
        if lruHead == slot { return }
        guard slot >= 0, slot < capacity, lruPrev[slot] >= 0 || lruNext[slot] >= 0 else {
            return
        }
        detach(slot)
        pushFront(slot)
    }

    public var statistics: NemoChonkArenaCounters {
        lock.lock()
        defer { lock.unlock() }
        return counters
    }

    /// The slot holding (layer, expert), if any, marking it most recently used.
    public func resident(layer: Int, expert: Int) -> Int? {
        resident(layer: layer, expert: expert, countingHit: true)
    }

    /// `resident(layer:expert:)`, optionally without counting a hit.
    ///
    /// The batched prefill path counts its misses and hits in `beginPrefill`
    /// (a miss for a reservation, a hit for an expert already resident), and
    /// the grouped encode that follows looks the same slots up again. Counting
    /// those second lookups too reported a cold block as 50% hit rate.
    public func resident(layer: Int, expert: Int, countingHit: Bool) -> Int? {
        guard Self.pairKeyIsRepresentable(layer: layer, expert: expert) else { return nil }
        lock.lock()
        defer { lock.unlock() }
        if linearLookupEnabled {
            guard let index = linearOrder.firstIndex(where: {
                $0.layer == layer && $0.expert == expert
            }) else { return nil }
            let entry = linearOrder.remove(at: index)
            linearOrder.insert(entry, at: 0)
            guard let slot = slotLayer.indices.first(where: {
                slotLayer[$0] == layer && slotExpert[$0] == expert
            }) else { return nil }
            // A PINNED slot is a reservation whose bytes have not landed: it
            // must not read as resident, or a concurrent lookup would read
            // another expert's weights as a plausible number.
            guard slotPins[slot] == 0 else { return nil }
            if countingHit { counters.hits += 1 }
            return slot
        }
        guard let slot = slotByPair[pairKey(layer, expert)] else { return nil }
        guard slotPins[slot] == 0 else { return nil }
        touch(slot)
        if countingHit { counters.hits += 1 }
        return slot
    }

    /// Whether (layer, expert) is resident, without counting a hit.
    public func isResident(layer: Int, expert: Int) -> Bool {
        guard Self.pairKeyIsRepresentable(layer: layer, expert: expert) else { return false }
        lock.lock()
        defer { lock.unlock() }
        if linearLookupEnabled {
            return slotLayer.indices.contains {
                slotLayer[$0] == layer && slotExpert[$0] == expert && slotPins[$0] == 0
            }
        }
        guard let slot = slotByPair[pairKey(layer, expert)] else { return false }
        return slotPins[slot] == 0
    }

    /// Whether (layer, expert) has a slot in the table, whether or not its
    /// bytes have landed.
    ///
    /// `isResident` answers false for a PINNED slot (a reservation whose bytes
    /// are still being read), so this is the separate question the callers
    /// below need: `beginPrefill` uses it to tell "another fill is already
    /// fetching this pair" from "the arena is out of slots", and `take` uses it
    /// to refuse a second slot for a pair that already owns one.
    private func hasSlot(layer: Int, expert: Int) -> Bool {
        if linearLookupEnabled {
            return linearOrder.contains { $0.layer == layer && $0.expert == expert }
        }
        return slotByPair[pairKey(layer, expert)] != nil
    }

    /// The slot to fill for (layer, expert): an empty one, or the least
    /// recently used one (counted as an eviction).
    /// The slot to fill for (layer, expert): an empty one, or the least
    /// recently used UNPINNED one (counted as an eviction).
    ///
    /// Returns nil only when every slot is pinned by an in-flight fill. Callers
    /// that hold no pins (the serial path) therefore never see nil.
    private func take(layer: Int, expert: Int) -> Int? {
        // A pair that already has a slot is either resident or PINNED by an
        // in-flight fill. `resident` answers nil for a pinned slot (its bytes
        // have not landed), so without this a second reservation for the same
        // pair would take a second slot and overwrite the pair's mapping,
        // orphaning the pinned one. Each arm keeps its own table.
        if hasSlot(layer: layer, expert: expert) { return nil }
        let slot: Int
        if linearLookupEnabled {
            // The old form: first free slot by scan, else the tail of an
            // array-ordered LRU list.
            if let empty = slotLayer.firstIndex(where: { $0 < 0 }) {
                slotLayer[empty] = layer
                slotExpert[empty] = expert
                linearOrder.insert((layer, expert), at: 0)
                return empty
            }
            // Walk the linear LRU order from its tail for the first entry
            // whose slot is not pinned.
            var victimIndex: Int?
            for index in stride(from: linearOrder.count - 1, through: 0, by: -1) {
                let entry = linearOrder[index]
                let slot = slotLayer.indices.first(where: {
                    slotLayer[$0] == entry.layer && slotExpert[$0] == entry.expert
                })
                if let slot, slotPins[slot] == 0 {
                    victimIndex = index
                    break
                }
            }
            guard let victimIndex else { return nil }
            let victim = linearOrder[victimIndex]
            guard let slot = slotLayer.indices.first(where: {
                slotLayer[$0] == victim.layer && slotExpert[$0] == victim.expert
                    && slotPins[$0] == 0
            }) else { return nil }
            linearOrder.remove(at: victimIndex)
            slotLayer[slot] = layer
            slotExpert[slot] = expert
            linearOrder.insert((layer, expert), at: 0)
            counters.evictions += 1
            return slot
        }
        if let free = freeSlots.popLast() {
            slot = free
        } else if let victim = leastRecentlyUsedUnpinnedSlot() {
            slot = victim
            slotByPair.removeValue(forKey: pairKey(slotLayer[slot], slotExpert[slot]))
            detach(slot)
            counters.evictions += 1
        } else {
            return nil
        }
        slotLayer[slot] = layer
        slotExpert[slot] = expert
        slotByPair[pairKey(layer, expert)] = slot
        pushFront(slot)
        return slot
    }

    /// The least recently used slot that no in-flight fill is holding, walking
    /// the LRU list from the tail. nil when every resident slot is pinned.
    private func leastRecentlyUsedUnpinnedSlot() -> Int? {
        var candidate = lruTail
        while candidate >= 0 {
            if slotPins[candidate] == 0 { return candidate }
            candidate = lruPrev[candidate]
        }
        return nil
    }

    /// One expert's slot, filling it from the shard files on a miss.
    ///
    /// `offsets` are the four tensors' file offsets: w1 weight, w1 scale, w2
    /// weight, w2 scale.
    public func slot(
        layer: Int, expert: Int,
        offsets: NemoChonkExpertOffsets,
        reader: NemoChonkArenaShardReader,
        countingHit: Bool = true
    ) throws -> Int {
        guard Self.pairKeyIsRepresentable(layer: layer, expert: expert) else {
            throw NemoChonkArenaError.pairNotRepresentable(layer: layer, expert: expert)
        }
        lock.lock()
        defer { lock.unlock() }
        if let hit = resident(layer: layer, expert: expert, countingHit: countingHit) { return hit }
        counters.misses += 1
        if recordsMissComposition {
            let key = layer * 65_536 + expert
            if touchedPairs.insert(key).inserted {
                counters.firstTouchMisses += 1
            } else {
                counters.refetchMisses += 1
            }
        }
        guard let slot = take(layer: layer, expert: expert) else {
            // Either this pair is already being filled (its bytes have not
            // landed, so it is neither resident nor safe to reserve a second
            // slot for), or every slot is pinned by an in-flight fill. Refuse
            // rather than evicting one: the background read is still writing it.
            counters.misses -= 1
            if hasSlot(layer: layer, expert: expert) {
                throw NemoChonkArenaError.pairPinned(layer: layer, expert: expert)
            }
            throw NemoChonkArenaError.allSlotsPinned
        }
        let base = slotBuffer.contents().advanced(by: slot * geometry.slotBytes)
        if usesCoalescedExpertRead, let one = offsets.coalescedRange(geometry: geometry) {
            if skipsExpertFill { return slot }
            let started = DispatchTime.now().uptimeNanoseconds
            let read: Int
            do {
                read = try reader.read([NemoChonkArenaShardReader.Range(
                    shard: one.shard, fileOffset: one.offset,
                    destination: base, length: one.length)])
            } catch {
                evictAll()
                throw error
            }
            counters.preadNanoseconds += DispatchTime.now().uptimeNanoseconds - started
            counters.bytesRead += UInt64(read)
            return slot
        }
        let ranges = [
            NemoChonkArenaShardReader.Range(
                shard: offsets.w1WeightShard, fileOffset: offsets.w1WeightOffset,
                destination: base.advanced(by: geometry.w1WeightOffset),
                length: geometry.w1WeightBytes
            ),
            NemoChonkArenaShardReader.Range(
                shard: offsets.w1ScaleShard, fileOffset: offsets.w1ScaleOffset,
                destination: base.advanced(by: geometry.w1ScaleOffset),
                length: geometry.w1ScaleBytes
            ),
            NemoChonkArenaShardReader.Range(
                shard: offsets.w2WeightShard, fileOffset: offsets.w2WeightOffset,
                destination: base.advanced(by: geometry.w2WeightOffset),
                length: geometry.w2WeightBytes
            ),
            NemoChonkArenaShardReader.Range(
                shard: offsets.w2ScaleShard, fileOffset: offsets.w2ScaleOffset,
                destination: base.advanced(by: geometry.w2ScaleOffset),
                length: geometry.w2ScaleBytes
            ),
        ]
        if skipsExpertFill { return slot }
        let started = DispatchTime.now().uptimeNanoseconds
        let read: Int
        do {
            read = try reader.read(ranges)
        } catch {
            // A reservation whose bytes never arrived must not read as a
            // resident expert: the next lookup would be a HIT on another
            // expert's weights.
            evictAll()
            throw error
        }
        counters.preadNanoseconds += DispatchTime.now().uptimeNanoseconds - started
        counters.bytesRead += UInt64(read)
        return slot
    }

    /// The ranges a `prefill` will read, after the slot reservation.
    ///
    /// Split out so a caller can run the read on a background queue while the
    /// host encodes the dispatches that will consume it, then wait before
    /// committing. `finishPrefill` performs the read and updates the counters.
    public struct PendingFill: @unchecked Sendable {
        let ranges: [NemoChonkArenaShardReader.Range]
        let reader: NemoChonkArenaShardReader
        /// The slots this fill reserved and pinned. `finishPrefill` unpins them
        /// when the read has landed (or failed).
        let slots: [Int]
        /// The arena that created this fill: a fill handed to another arena
        /// must not unpin that arena's slots.
        ///
        /// Held STRONGLY on purpose. `ranges` carries raw destination pointers
        /// into this arena's `slotBuffer`, so a fill that outlived its arena
        /// would write freed memory -- and `ObjectIdentifier` (an address) is
        /// reused as soon as the object is freed, so the ownership check
        /// could pass against an unrelated new arena at the same address.
        /// Retaining the arena keeps the buffer mapped and makes the identity
        /// comparison exact.
        let arena: NemoChonkExpertArena
        /// One-shot latch: a second `finishPrefill` must not unpin twice.
        let latch: NemoChonkFillLatch
        /// (layer, expert) -> slot for the pairs THIS fill reserved.
        ///
        /// `resident` answers nil for a pinned slot on purpose: its bytes have
        /// not landed, so a reader that is not part of the fill must not see
        /// it. The caller that TOOK the pin is the exception -- the overlapped
        /// fill reserves the block's slots in `beginPrefill` and then resolves
        /// the same pairs' banks while the read is still landing, so it has to
        /// find the slot it reserved rather than be told the pair is pinned
        /// (or take a second slot for it). Carrying the table on the fill is
        /// what makes that exception the fill owner's alone: a thread that
        /// does not hold this value cannot ask for a pinned slot.
        let reserved: [Int: Int]
    }

    /// The slot `fill` reserved for (layer, expert), or nil when the pair was a
    /// hit or was not part of the block.
    ///
    /// The fill's OWNER's lookup, and the only way to reach a pinned slot: the
    /// caller has to hold the `PendingFill` value. It does the same LRU move
    /// `resident` does, because the seam it serves is documented as "the bytes
    /// and the slots are the same either way" -- without the `touch` the
    /// overlapped arm's recency order diverged from the serial arm's and the
    /// next block evicted a different expert (measured: one slot, 3,342,336 B,
    /// of extra read).
    ///
    /// The caller must join the fill before the GPU reads the buffer: the
    /// slot's bytes are still landing while this answers.
    ///
    /// `PendingFill` is a VALUE that outlives `finishPrefill`, so the table on
    /// it can name a slot the arena has since evicted and handed to another
    /// expert. The answer is therefore checked against the slot table: the
    /// slot must still hold THIS pair. A finished fill whose slot is still
    /// resident answers it (it is a hit, and the `touch` is the one `resident`
    /// would do); a slot that has moved on answers nil, so a stale fill cannot
    /// hand back another expert's bytes.
    public func reservedSlot(
        _ fill: PendingFill, layer: Int, expert: Int
    ) -> Int? {
        guard fill.arena === self,
              Self.pairKeyIsRepresentable(layer: layer, expert: expert) else { return nil }
        lock.lock()
        defer { lock.unlock() }
        guard let slot = fill.reserved[pairKey(layer, expert)] else { return nil }
        guard slot >= 0, slot < capacity,
              slotLayer[slot] == layer, slotExpert[slot] == expert else {
            return nil
        }
        // The slot is pinned by this fill, so it is in the table and in the LRU
        // list; the move is the one `resident` would have done for a hit.
        if linearLookupEnabled {
            if let index = linearOrder.firstIndex(where: {
                $0.layer == layer && $0.expert == expert
            }) {
                let entry = linearOrder.remove(at: index)
                linearOrder.insert(entry, at: 0)
            }
        } else {
            touch(slot)
        }
        return slot
    }

    /// Reserves a slot for every miss of `experts` and returns the ranges to
    /// read, without reading them.
    ///
    /// The reservation is the same as `prefill`'s: `take`, the counters, the
    /// LRU push. Returns nil when there is nothing to read.
    public func beginPrefill(
        layer: Int, experts: [Int],
        offsets: (Int) -> NemoChonkExpertOffsets?,
        reader: NemoChonkArenaShardReader
    ) -> PendingFill? {
        lock.lock()
        var pending: [(slot: Int, expert: Int, offsets: NemoChonkExpertOffsets)] = []
        var truncated = false
        var seen = Set<Int>()
        let uniqueExperts = experts.filter { seen.insert($0).inserted }
        for expert in uniqueExperts {
            guard Self.pairKeyIsRepresentable(layer: layer, expert: expert) else { continue }
            guard let resolved = offsets(expert) else { continue }
            // Already resident: a hit, counted once here (the encode that
            // follows looks the slot up again without counting).
            if resident(layer: layer, expert: expert, countingHit: false) != nil {
                counters.hits += 1
                continue
            }
            // This pair is already being filled by another in-flight fill:
            // `resident` answers nil for it (its bytes have not landed), and
            // `take` refuses it. Skip it rather than breaking the loop -- the
            // rest of the block still needs its slots reserved.
            if hasSlot(layer: layer, expert: expert) { continue }
            // Never reserve more slots than the arena has: a reservation past
            // capacity would evict one of this same fill's earlier slots.
            // Truncating silently would leave the block's remaining experts
            // unfilled with no signal, so it is recorded.
            if pending.count >= capacity {
                truncated = true
                break
            }
            guard let slot = take(layer: layer, expert: expert) else {
                // Every slot is pinned by another in-flight fill: the block
                // cannot be fully reserved, which is a truncation like the
                // capacity case and must be counted.
                truncated = true
                break
            }
            // Pin the slot so no concurrent `slot()`/`evictAll()` can reuse it
            // while the background read writes it.
            slotPins[slot] += 1
            counters.misses += 1
            if recordsMissComposition {
                let key = layer * 65_536 + expert
                if touchedPairs.insert(key).inserted {
                    counters.firstTouchMisses += 1
                } else {
                    counters.refetchMisses += 1
                }
            }
            pending.append((slot, expert, resolved))
        }
        if truncated {
            counters.truncatedFills += 1
        }
        lock.unlock()
        guard !pending.isEmpty, !skipsExpertFill else {
            if !pending.isEmpty {
                // skipsExpertFill: the reservation is still a pin.
                unpin(pending.map(\.slot))
            }
            return nil
        }

        let base = slotBuffer.contents()
        var ranges: [NemoChonkArenaShardReader.Range] = []
        ranges.reserveCapacity(pending.count * 4)
        for entry in pending {
            let slotBase = base.advanced(by: entry.slot * geometry.slotBytes)
            let o = entry.offsets
            if usesCoalescedExpertRead, let one = o.coalescedRange(geometry: geometry) {
                ranges.append(NemoChonkArenaShardReader.Range(
                    shard: one.shard, fileOffset: one.offset,
                    destination: slotBase, length: one.length))
                continue
            }
            ranges.append(NemoChonkArenaShardReader.Range(
                shard: o.w1WeightShard, fileOffset: o.w1WeightOffset,
                destination: slotBase.advanced(by: geometry.w1WeightOffset),
                length: geometry.w1WeightBytes))
            ranges.append(NemoChonkArenaShardReader.Range(
                shard: o.w1ScaleShard, fileOffset: o.w1ScaleOffset,
                destination: slotBase.advanced(by: geometry.w1ScaleOffset),
                length: geometry.w1ScaleBytes))
            ranges.append(NemoChonkArenaShardReader.Range(
                shard: o.w2WeightShard, fileOffset: o.w2WeightOffset,
                destination: slotBase.advanced(by: geometry.w2WeightOffset),
                length: geometry.w2WeightBytes))
            ranges.append(NemoChonkArenaShardReader.Range(
                shard: o.w2ScaleShard, fileOffset: o.w2ScaleOffset,
                destination: slotBase.advanced(by: geometry.w2ScaleOffset),
                length: geometry.w2ScaleBytes))
        }
        var reserved: [Int: Int] = [:]
        reserved.reserveCapacity(pending.count)
        for entry in pending {
            reserved[pairKey(layer, entry.expert)] = entry.slot
        }
        return PendingFill(
            ranges: ranges, reader: reader, slots: pending.map(\.slot),
            arena: self, latch: NemoChonkFillLatch(),
            reserved: reserved
        )
    }

    /// Reads a pending fill's ranges and updates the arena's counters.
    ///
    /// A fill belongs to exactly one arena and finishes exactly once: finishing
    /// it against another arena used to unpin that arena's slots at the same
    /// indices, and finishing it twice unpinned twice.
    public func finishPrefill(_ fill: PendingFill) throws {
        guard fill.arena === self else {
            throw NemoChonkArenaError.fillBelongsToAnotherArena
        }
        guard fill.latch.claim() else {
            throw NemoChonkArenaError.fillAlreadyFinished
        }
        let started = DispatchTime.now().uptimeNanoseconds
        let read: Int
        do {
            read = try fill.reader.read(fill.ranges)
        } catch {
            // The fill failed: its slots are not residents and must not read
            // as such. Drop the pin and evict in ONE lock section: two
            // sections let a concurrent `resident()` see the slot unpinned but
            // still holding a half-written payload.
            lock.lock()
            for slot in fill.slots where slot >= 0 && slot < slotPins.count {
                if slotPins[slot] > 0 { slotPins[slot] -= 1 }
            }
            evictAllLocked()
            lock.unlock()
            throw error
        }
        lock.lock()
        counters.preadNanoseconds += DispatchTime.now().uptimeNanoseconds - started
        counters.bytesRead += UInt64(read)
        lock.unlock()
        unpin(fill.slots)
    }

    /// Releases the pins `beginPrefill` took on `slots`.
    private func unpin(_ slots: [Int]) {
        lock.lock()
        defer { lock.unlock() }
        for slot in slots where slot >= 0 && slot < slotPins.count {
            if slotPins[slot] > 0 {
                slotPins[slot] -= 1
            }
        }
    }

    /// Fills every expert of a block in ONE parallel read, so the existing
    /// `slot(...)` lookups then hit.
    ///
    /// `slot(...)` holds the arena lock across its `pread`, so a block's ~47
    /// experts fill one at a time: 9.45 GB at 34.6 GB/s against a 587 GB/s
    /// DRAM ceiling, with the GPU idle behind the router flush
    /// (`testTheArenaFillsShareOfTheWall`: 273 ms, 11.7% of the wall). The
    /// reader already parallelises the four ranges of ONE expert; collecting
    /// the ranges of every miss in the block and reading them in one
    /// `concurrentPerform` is the same bytes and the same slots, read at once.
    ///
    /// The slot bookkeeping is `slot(...)`'s own (`take`, the counters, the
    /// LRU push), so the hit/miss pattern and the eviction order are the
    /// serial path's. Only the disk read is batched.
    public func prefill(
        layer: Int, experts: [Int],
        offsets: (Int) -> NemoChonkExpertOffsets?,
        reader: NemoChonkArenaShardReader
    ) throws {
        guard let fill = beginPrefill(
            layer: layer, experts: experts, offsets: offsets, reader: reader) else { return }
        try finishPrefill(fill)
    }

    /// Drops every resident slot that no in-flight fill holds.
    ///
    /// A pinned slot (one a background `finishPrefill` is still writing) is
    /// kept: clearing it would hand its bytes to another expert while the
    /// read is landing.
    public func evictAll() {
        lock.lock()
        defer { lock.unlock() }
        evictAllLocked()
    }

    /// `evictAll`'s body, with the lock already held.
    private func evictAllLocked() {
        // Capture the kept (pinned) slots in their CURRENT recency order BEFORE
        // clearing: the clearing loop below severs the list at every unpinned
        // slot (`lruNext[slot] = -1`), so a walk from the head after it would
        // stop at the first unpinned slot and drop every pinned slot behind it.
        // Rebuilding in index order (the old form) made the eviction order
        // depend on slot index rather than on use.
        var kept: [Int] = []
        var cursor = lruHead
        while cursor >= 0 {
            if slotPins[cursor] > 0 { kept.append(cursor) }
            cursor = lruNext[cursor]
        }
        // A pinned slot the list did not reach (a corrupted list must not
        // silently drop a live pin) is appended.
        for slot in 0..<capacity where slotPins[slot] > 0 && !kept.contains(slot) {
            kept.append(slot)
        }
        for slot in 0..<capacity where slotPins[slot] == 0 {
            slotLayer[slot] = -1
            slotExpert[slot] = -1
            lruPrev[slot] = -1
            lruNext[slot] = -1
        }
        slotByPair = slotByPair.filter { slotPins[$0.value] > 0 }
        lruHead = kept.first ?? -1
        lruTail = kept.last ?? -1
        for (index, slot) in kept.enumerated() {
            lruPrev[slot] = index == 0 ? -1 : kept[index - 1]
            lruNext[slot] = index == kept.count - 1 ? -1 : kept[index + 1]
        }
        freeSlots = Array((0..<capacity).filter { slotPins[$0] == 0 }.reversed())
        // The linear arm's order is most-recently-used first, which is the
        // list walked from the head.
        linearOrder = kept.map { (layer: slotLayer[$0], expert: slotExpert[$0]) }
    }

    /// Zeroes the counters and the touched-pair set, so a warm pass can be
    /// measured on its own rather than against a cold one.
    public func resetCounters() {
        lock.lock()
        defer { lock.unlock() }
        counters = NemoChonkArenaCounters()
        touchedPairs.removeAll(keepingCapacity: true)
    }

    /// One line for the load log / the profile.
    public func describe() -> String {
        lock.lock()
        defer { lock.unlock() }
        let stats = counters
        let gigabytes = Double(stats.bytesRead) / 1_073_741_824
        let milliseconds = Double(stats.preadNanoseconds) / 1_000_000
        let bandwidth = stats.preadNanoseconds > 0
            ? gigabytes / (Double(stats.preadNanoseconds) / 1_000_000_000) : 0
        return "expert arena \(capacity) slot(s) of \(geometry.slotBytes) B: "
            + "\(stats.hits) hit(s), \(stats.misses) miss(es), \(stats.evictions) eviction(s), "
            + String(format: "%.2f GB read in %.1f ms (%.1f GB/s), hit rate %.1f%%",
                     gigabytes, milliseconds, bandwidth, 100 * stats.hitRate)
    }
}
