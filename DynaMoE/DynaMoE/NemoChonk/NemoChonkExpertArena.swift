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
        }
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
        let moe = config.moe
        let hidden = moe.expertHiddenDim
        let latent = moe.expertLatentDim
        guard hidden > 0, latent > 0, latent % 32 == 0, hidden % 32 == 0 else { return nil }
        return NemoChonkExpertSlotGeometry(
            w1WeightBytes: hidden * (latent / 2),
            w1ScaleBytes: hidden * (latent / 32),
            w2WeightBytes: latent * (hidden / 2),
            w2ScaleBytes: latent * (hidden / 32)
        )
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
        public let base: UnsafeRawPointer
        public let fileOffset: Int
        public let length: Int

        public init(base: UnsafeRawPointer, fileOffset: Int, length: Int) {
            self.base = base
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
    public var usesMappedRead = true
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
        let usesMappedRead = self.usesMappedRead
        let failure = NemoChonkReadFailure()
        let readOne: @Sendable (Int) -> Void = { index in
            let range = ranges[index]
            // A shard the process already has mapped: the bytes are at
            // `base + fileOffset` and the range was validated against the
            // file size, which the mapping covers in full.
            if usesMappedRead, let mapped = mappedShards[range.shard] {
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
        guard w1WeightOffset + geometry.w1WeightBytes == w1ScaleOffset,
              w1ScaleOffset + geometry.w1ScaleBytes == w2WeightOffset,
              w2WeightOffset + geometry.w2WeightBytes == w2ScaleOffset else { return nil }
        return (w1WeightShard, w1WeightOffset, geometry.slotBytes)
    }

    /// Resolves one expert's four tensors from the catalog.
    public static func resolve(
        layer: Int, expert: Int, catalog: NemoChonkWeightCatalog
    ) -> NemoChonkExpertOffsets? {
        let base = "layers.\(layer).experts.\(expert)"
        guard let w1 = catalog.tensor("\(base).w1.weight"),
              let w1s = catalog.tensor("\(base).w1.weight_scale"),
              let w2 = catalog.tensor("\(base).w2.weight"),
              let w2s = catalog.tensor("\(base).w2.weight_scale") else { return nil }
        return NemoChonkExpertOffsets(
            w1WeightShard: Int(w1.shardIndex), w1WeightOffset: Int(w1.byteOffset),
            w1ScaleShard: Int(w1s.shardIndex), w1ScaleOffset: Int(w1s.byteOffset),
            w2WeightShard: Int(w2.shardIndex), w2WeightOffset: Int(w2.byteOffset),
            w2ScaleShard: Int(w2s.shardIndex), w2ScaleOffset: Int(w2s.byteOffset)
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

    /// Diagnostic seam: do the lookup the way the arena did before the
    /// index, with a linear scan of the slot table and an O(n) LRU move.
    ///
    /// The two arms are the same policy and the same slots -- only the
    /// bookkeeping differs -- so this is an A/B of the DATA STRUCTURE and
    /// nothing else, which is what makes the win measurable on a machine whose
    /// run-to-run drift (3.54-3.80 s for the same 256 positions) is wider than
    /// the win itself.
    public var usesLinearLookup = false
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
    public var usesCoalescedExpertRead = false

    /// Diagnostic seam: take the slot on a miss but do NOT `pread` the bytes.
    ///
    /// The output is wrong on purpose -- this is how the arena fill's share of
    /// the wall is measured rather than inferred from a pread timer that sits
    /// beside a GPU queue that may or may not be idle. The slot bookkeeping is
    /// unchanged, so the hit/miss pattern is the same and the only difference
    /// is the disk read.
    public var skipsExpertFill = false

    /// Whether a miss is classified as a first touch or a re-fetch. Off in
    /// production: the `Set` only grows while it is on.
    public var recordsMissComposition = false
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
        self.capacity = capacity
        self.geometry = geometry
        let bytes = capacity * geometry.slotBytes
        guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw NemoChonkArenaError.noSlotBuffer
        }
        self.slotBuffer = buffer
        self.slotLayer = Array(repeating: -1, count: capacity)
        self.slotExpert = Array(repeating: -1, count: capacity)
        self.lruPrev = Array(repeating: -1, count: capacity)
        self.lruNext = Array(repeating: -1, count: capacity)
        self.freeSlots = Array((0..<capacity).reversed())
    }

    /// The dictionary key for one (layer, expert) pair.
    private func pairKey(_ layer: Int, _ expert: Int) -> Int {
        layer * 65_536 + expert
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
    private func touch(_ slot: Int) {
        if lruHead == slot { return }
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
        lock.lock()
        defer { lock.unlock() }
        if usesLinearLookup {
            guard let index = linearOrder.firstIndex(where: {
                $0.layer == layer && $0.expert == expert
            }) else { return nil }
            let entry = linearOrder.remove(at: index)
            linearOrder.insert(entry, at: 0)
            guard let slot = slotLayer.indices.first(where: {
                slotLayer[$0] == layer && slotExpert[$0] == expert
            }) else { return nil }
            counters.hits += 1
            return slot
        }
        guard let slot = slotByPair[pairKey(layer, expert)] else { return nil }
        touch(slot)
        counters.hits += 1
        return slot
    }

    /// Whether (layer, expert) is resident, without counting a hit.
    public func isResident(layer: Int, expert: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if usesLinearLookup {
            return slotLayer.indices.contains { slotLayer[$0] == layer && slotExpert[$0] == expert }
        }
        return slotByPair[pairKey(layer, expert)] != nil
    }

    /// The slot to fill for (layer, expert): an empty one, or the least
    /// recently used one (counted as an eviction).
    private func take(layer: Int, expert: Int) -> Int {
        let slot: Int
        if usesLinearLookup {
            // The old form: first free slot by scan, else the tail of an
            // array-ordered LRU list.
            if let empty = slotLayer.firstIndex(where: { $0 < 0 }) {
                slotLayer[empty] = layer
                slotExpert[empty] = expert
                linearOrder.insert((layer, expert), at: 0)
                return empty
            }
            let victim = linearOrder.removeLast()
            let slot = slotLayer.indices.first(where: {
                slotLayer[$0] == victim.layer && slotExpert[$0] == victim.expert
            }) ?? 0
            slotLayer[slot] = layer
            slotExpert[slot] = expert
            linearOrder.insert((layer, expert), at: 0)
            counters.evictions += 1
            return slot
        }
        if let free = freeSlots.popLast() {
            slot = free
        } else if lruTail >= 0 {
            slot = lruTail
            slotByPair.removeValue(forKey: pairKey(slotLayer[slot], slotExpert[slot]))
            detach(slot)
            counters.evictions += 1
        } else {
            // capacity is at least 1 and the free list is empty, so this is
            // unreachable; slot 0 keeps the reservation in range rather than
            // trapping.
            slot = 0
        }
        slotLayer[slot] = layer
        slotExpert[slot] = expert
        slotByPair[pairKey(layer, expert)] = slot
        pushFront(slot)
        return slot
    }

    /// One expert's slot, filling it from the shard files on a miss.
    ///
    /// `offsets` are the four tensors' file offsets: w1 weight, w1 scale, w2
    /// weight, w2 scale.
    public func slot(
        layer: Int, expert: Int,
        offsets: NemoChonkExpertOffsets,
        reader: NemoChonkArenaShardReader
    ) throws -> Int {
        lock.lock()
        defer { lock.unlock() }
        if let hit = resident(layer: layer, expert: expert) { return hit }
        counters.misses += 1
        if recordsMissComposition {
            let key = layer * 65_536 + expert
            if touchedPairs.insert(key).inserted {
                counters.firstTouchMisses += 1
            } else {
                counters.refetchMisses += 1
            }
        }
        let slot = take(layer: layer, expert: expert)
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
        var pending: [(slot: Int, offsets: NemoChonkExpertOffsets)] = []
        var seen = Set<Int>()
        for expert in experts where seen.insert(expert).inserted {
            if pending.count >= capacity { break }
            guard let resolved = offsets(expert) else { continue }
            if isResident(layer: layer, expert: expert) { continue }
            counters.misses += 1
            if recordsMissComposition {
                let key = layer * 65_536 + expert
                if touchedPairs.insert(key).inserted {
                    counters.firstTouchMisses += 1
                } else {
                    counters.refetchMisses += 1
                }
            }
            pending.append((take(layer: layer, expert: expert), resolved))
        }
        lock.unlock()
        guard !pending.isEmpty, !skipsExpertFill else { return nil }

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
        return PendingFill(ranges: ranges, reader: reader)
    }

    /// Reads a pending fill's ranges and updates the arena's counters.
    public func finishPrefill(_ fill: PendingFill) throws {
        let started = DispatchTime.now().uptimeNanoseconds
        let read: Int
        do {
            read = try fill.reader.read(fill.ranges)
        } catch {
            // A reservation whose bytes never arrived must not read as a
            // resident expert: the next lookup would be a HIT on another
            // expert's weights.
            evictAll()
            throw error
        }
        lock.lock()
        counters.preadNanoseconds += DispatchTime.now().uptimeNanoseconds - started
        counters.bytesRead += UInt64(read)
        lock.unlock()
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

    public func evictAll() {
        lock.lock()
        defer { lock.unlock() }
        slotLayer = Array(repeating: -1, count: capacity)
        slotExpert = Array(repeating: -1, count: capacity)
        slotByPair.removeAll(keepingCapacity: true)
        lruPrev = Array(repeating: -1, count: capacity)
        lruNext = Array(repeating: -1, count: capacity)
        lruHead = -1
        lruTail = -1
        freeSlots = Array((0..<capacity).reversed())
        linearOrder.removeAll(keepingCapacity: true)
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
