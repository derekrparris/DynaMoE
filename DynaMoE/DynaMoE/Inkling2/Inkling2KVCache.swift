//
//  Inkling2KVCache.swift
//  DynaMoE
//
//  Executor state for Inkling 2 Mini: what one visit keeps, and what a sequence
//  keeps across visits.
//
//  Two facts drive this file:
//
//    1. State is per EXECUTED VISIT, not per physical layer. Weights are shared
//       across the loop passes; KV and the four convolution histories are not.
//       At the published schedule that is 48 state bundles, eight of which own
//       a growing full-attention cache and forty of which are bounded rings.
//    2. A local visit is a CHRONOLOGICAL ring. Relative attention indexes a
//       key by backward distance, so a ring read newest-first would silently
//       misread every bias. The ring therefore drops from the front and keeps
//       its rows in position order, and `windowStart` is what turns a row index
//       back into a position.
//
//  The KV rows are FP32 by default because the host reference computes in
//  FP32; INT8 storage is opt-in per sequence (`Inkling2KVStorage.int8`), using
//  DynaMoE's existing KV contract, and it reuses the same addressing rule (a
//  ring read is chronological either way).
//
//  An FP32 visit keeps its rows in ONE flat ring rather than one array per row,
//  because the device attention reads a copy of the whole window every visit and
//  that copy is the stage's entire cost: 8.4 MB per visit at the published
//  1,032-row context, measured at 1.28-1.54 ms of host time a visit (slice 38).
//  A flat ring leaves in at most two contiguous moves instead of one call per
//  row, which the isolation probe priced at 1.6x (slice 38's 57.3 against
//  34.5 GB/s). `copyKeyRows`/`copyValueRows` are that path; `keys`/`values`
//  remain the row-at-a-time reader's form and are what the host reference uses.
//

import Foundation

// MARK: - Storage

/// How a visit's KV rows are held.
///
/// `float32` is what the host reference computes in and what every existing
/// path gets. `int8` is Phase 7's DynaMoE KV contract: per (token, KV head) for
/// K and V independently, `scale = max(abs(x), 1e-7) / 127`, the stored value
/// rounded and clamped to +/-127, the scale kept as FP16, and a read back is
/// `stored * scale`. It is NOT E4M3 and is independent of expert-activation
/// quantization.
///
/// The stored rows are exposed through the same `keys`/`values` accessors, so
/// every DEQUANTIZING reader -- attention, the profile dump -- sees FP32 and
/// none of them needs to know which storage is in use. The device staging copy
/// is the exception: it reads the compact form through
/// `quantizedKey(_:)`/`quantizedValue(_:)` and hands the stored bytes and
/// scales to the kernel.
nonisolated public enum Inkling2KVStorage: String, Sendable, Equatable {
    case float32
    case int8

    /// Bytes one stored element occupies, before the FP16 scale.
    public var bytesPerElement: Int {
        switch self {
        case .float32: return 4
        case .int8: return 1
        }
    }

    /// The FP16 scale one (token, head) carries in `int8`, zero otherwise.
    public var scaleBytesPerHead: Int {
        self == .int8 ? MemoryLayout<UInt16>.stride : 0
    }
}

/// The INT8 store/dequantize rule, in one place.
///
/// Written on the host exactly as `store_kv_cache_fp8` writes it on the device,
/// because the two are the same contract: a divergence here is a cache whose
/// bytes depend on which path wrote them, and a resumed prefix would then
/// dequantize differently than the turn that produced it.
nonisolated public enum Inkling2KVQuantization {
    /// `max(abs(x), 1e-7) / 127`: the smallest scale that keeps the row in range.
    public static func scale(_ row: ArraySlice<Float>) -> Float {
        var maximum: Float = 0
        for value in row { maximum = max(maximum, abs(value)) }
        return max(maximum, 1e-7) / 127
    }

    public static func scale(_ row: [Float]) -> Float { scale(row[...]) }

    /// Rounds half away from zero and clamps, then stores as a signed byte.
    /// `round` in MSL is half away from zero, and Swift's `.rounded()` is the
    /// same, so the two agree on the tie cases rather than only on the easy ones.
    public static func store(_ value: Float, inverseScale: Float) -> Int8 {
        let scaled = (value * inverseScale).rounded()
        return Int8(max(-127, min(127, scaled)))
    }

    /// The element range each of `heads` scales covers in a row of `width`.
    ///
    /// ONE scale per (token, KV HEAD) is the contract both writers use, and the
    /// spans are the part worth sharing: a row whose width is not a whole
    /// multiple of the head count puts the remainder on the LAST head, which is
    /// the same span the reader's `min(index / headWidth, heads - 1)` maps a
    /// trailing element into. A width smaller than the head count leaves the
    /// extra heads empty rather than reversing a range.
    public static func headSpans(width: Int, heads: Int) -> [Range<Int>] {
        let headCount = max(1, heads)
        guard width > 0 else { return Array(repeating: 0..<0, count: headCount) }
        let headWidth = max(1, width / headCount)
        var spans: [Range<Int>] = []
        spans.reserveCapacity(headCount)
        for head in 0..<headCount {
            let start = min(head * headWidth, width)
            let end = head == headCount - 1 ? width : min(width, (head + 1) * headWidth)
            spans.append(start < end ? start..<end : start..<start)
        }
        return spans
    }

    /// One row through the whole round trip at the width the ring stores it:
    /// one scale per KV head, the spans `headSpans` gives.
    ///
    /// `stored(_:)` below answers the ONE-scale form, which is what a one-head
    /// row carries and what the hand-computed golden has always asserted. That
    /// was the whole rule production ran nowhere: a golden built on it could not
    /// see a wrong head span or a wrong scale stride, which is exactly what a
    /// reader and a writer disagreeing about looks like. This form is the one
    /// the ring writer applies (through the same `headSpans`).
    public static func stored(
        _ row: [Float], heads: Int
    ) -> (values: [Int8], scales: [UInt16]) {
        var values = [Int8](repeating: 0, count: row.count)
        let spans = headSpans(width: row.count, heads: heads)
        var scales = [UInt16](repeating: 0, count: spans.count)
        for (head, range) in spans.enumerated() where !range.isEmpty {
            let factor = scale(row[range])
            let inverse = 1 / factor
            scales[head] = Float16(factor).bitPattern
            for element in range {
                values[element] = store(row[element], inverseScale: inverse)
            }
        }
        return (values, scales)
    }

    /// A stored byte and its FP16 scale, read back as the attention kernels read it.
    public static func load(_ stored: Int8, scale: UInt16) -> Float {
        Float(stored) * Float(Float16(bitPattern: scale))
    }

    /// One row through the whole round trip, for a golden that pins the rule.
    public static func stored(_ row: [Float]) -> (values: [Int8], scale: UInt16) {
        let factor = scale(row)
        let inverse = 1 / factor
        return (row.map { store($0, inverseScale: inverse) }, Float16(factor).bitPattern)
    }
}

// MARK: - The FP32 ring's memory

/// One FP32 ring's memory: two regions of `capacity * width` floats, keys and
/// values, plus whatever owns them.
///
/// A ring is where a visit's rows are WRITTEN one at a time and READ whole, and
/// the read has always been a copy into the device workspace. Holding the
/// regions by pointer is what lets the read skip the copy instead: a device
/// walk's `owner` is a pair of `.storageModeShared` Metal buffers, so the
/// attention kernel binds the rows where the host appended them and the
/// chronological view the kernel needs becomes a slot mapping
/// (`(ringSlot + row) % ringSlots`) rather than 8.4 MB of memcpy a visit.
nonisolated public final class Inkling2FP32Ring {
    public let capacity: Int
    public let width: Int
    public let keys: UnsafeMutablePointer<Float>
    public let values: UnsafeMutablePointer<Float>
    /// The allocation behind `keys`/`values`. Opaque here: a host ring owns its
    /// own memory, a device ring's owner is the Metal buffer pair the kernel is
    /// handed, and keeping it here is what keeps the pointers valid.
    public let owner: AnyObject?

    public init(
        capacity: Int,
        width: Int,
        keys: UnsafeMutablePointer<Float>,
        values: UnsafeMutablePointer<Float>,
        owner: AnyObject?
    ) {
        self.capacity = capacity
        self.width = width
        self.keys = keys
        self.values = values
        self.owner = owner
    }

    /// The default ring: memory this object owns and frees with the ring.
    public static func host(capacity: Int, width: Int) -> Inkling2FP32Ring? {
        // `capacity` and `width` are both downloaded or budget-derived numbers,
        // so their product is taken CHECKED: computing it first (the obvious
        // `let count = capacity * width` above a positivity guard) traps on the
        // multiply before the guard can refuse it, which is the exact case the
        // guard exists for.
        guard capacity > 0, width > 0 else { return nil }
        let (count, overflow) = capacity.multipliedReportingOverflow(by: width)
        guard !overflow, count > 0 else { return nil }
        let keys = UnsafeMutablePointer<Float>.allocate(capacity: count)
        let values = UnsafeMutablePointer<Float>.allocate(capacity: count)
        keys.initialize(repeating: 0, count: count)
        values.initialize(repeating: 0, count: count)
        return Inkling2FP32Ring(
            capacity: capacity, width: width, keys: keys, values: values,
            owner: Inkling2HostRingOwner(keys: keys, values: values, count: count)
        )
    }
}

/// Frees a host ring's two regions when the ring goes away.
nonisolated final class Inkling2HostRingOwner {
    private let keys: UnsafeMutablePointer<Float>
    private let values: UnsafeMutablePointer<Float>
    private let count: Int

    init(keys: UnsafeMutablePointer<Float>, values: UnsafeMutablePointer<Float>, count: Int) {
        self.keys = keys
        self.values = values
        self.count = count
    }

    deinit {
        keys.deinitialize(count: count)
        keys.deallocate()
        values.deinitialize(count: count)
        values.deallocate()
    }
}

/// Makes a ring of a given shape, or refuses it (nil). A host sequence gets the
/// malloc'd form; a device walk attaches one that allocates Metal buffers, so
/// the attention reads the rows rather than a copy of them.
public typealias Inkling2FP32RingFactory = (_ capacity: Int, _ width: Int) -> Inkling2FP32Ring?

// MARK: - The INT8 ring's memory

/// One INT8 ring's memory: two regions of `capacity * width` signed bytes,
/// keys and values, plus two of `capacity * heads` FP16 scale words.
///
/// The FP32 ring's sibling, and it exists for the reason slice 78 measured:
/// an `int8` visit kept `[[Int8]]` rows because "its staging is a quarter of
/// the bytes, so there is nothing for a flat ring to win". That is true of a
/// COPY and false of a BIND: with no ring a device walk has to stage the window
/// into the workspace before it can attend, which at the published window is
/// 13.03-13.15 ms of a 45.2 ms position (a 40% surcharge) and 6.17x the rows at
/// 32,768, projected at 121.2-121.9 ms a position. A ring whose owner is a set
/// of Metal buffers removes that copy for `int8` exactly as it did for FP32
/// (slice 44), and the kernel maps a chronological row to a slot instead of
/// reading a chronological copy.
///
/// The scale regions are per SLOT, not per retained row: a windowed visit drops
/// rows from the front by advancing `ringHead`, so the slot a row lives in is
/// the only stable address it has. A kernel therefore reads
/// `keyScales[slot * heads + kvHead]` -- the same per-(token, KV head) contract
/// `Inkling2KVQuantization` writes, which is `row * heads + kvHead` in the
/// STAGED form because staging is chronological.
nonisolated public final class Inkling2INT8Ring {
    public let capacity: Int
    public let width: Int
    /// KV heads one row carries a scale for. The host rule and the device store
    /// kernel both quantize per head, so a ring built under one count cannot be
    /// read under another.
    public let heads: Int
    public let keys: UnsafeMutablePointer<Int8>
    public let values: UnsafeMutablePointer<Int8>
    public let keyScales: UnsafeMutablePointer<UInt16>
    public let valueScales: UnsafeMutablePointer<UInt16>
    /// The allocation behind the four regions, kept for the same reason the
    /// FP32 ring keeps its own: a device ring's owner is the Metal buffer set
    /// the kernel is handed.
    public let owner: AnyObject?

    public init(
        capacity: Int,
        width: Int,
        heads: Int,
        keys: UnsafeMutablePointer<Int8>,
        values: UnsafeMutablePointer<Int8>,
        keyScales: UnsafeMutablePointer<UInt16>,
        valueScales: UnsafeMutablePointer<UInt16>,
        owner: AnyObject?
    ) {
        self.capacity = capacity
        self.width = width
        self.heads = heads
        self.keys = keys
        self.values = values
        self.keyScales = keyScales
        self.valueScales = valueScales
        self.owner = owner
    }

    /// The default ring: memory this object owns and frees with the ring.
    public static func host(capacity: Int, width: Int, heads: Int) -> Inkling2INT8Ring? {
        // Both regions are `capacity * x`, and both are taken CHECKED for the
        // reason the FP32 ring's is: a product computed before the guard traps
        // on the multiply instead of being refused.
        guard capacity > 0, width > 0, heads > 0 else { return nil }
        let (count, countOverflow) = capacity.multipliedReportingOverflow(by: width)
        let (scaleCount, scaleOverflow) = capacity.multipliedReportingOverflow(by: heads)
        guard !countOverflow, !scaleOverflow, count > 0, scaleCount > 0 else { return nil }
        let keys = UnsafeMutablePointer<Int8>.allocate(capacity: count)
        let values = UnsafeMutablePointer<Int8>.allocate(capacity: count)
        let keyScales = UnsafeMutablePointer<UInt16>.allocate(capacity: scaleCount)
        let valueScales = UnsafeMutablePointer<UInt16>.allocate(capacity: scaleCount)
        keys.initialize(repeating: 0, count: count)
        values.initialize(repeating: 0, count: count)
        keyScales.initialize(repeating: 0, count: scaleCount)
        valueScales.initialize(repeating: 0, count: scaleCount)
        return Inkling2INT8Ring(
            capacity: capacity, width: width, heads: heads,
            keys: keys, values: values,
            keyScales: keyScales, valueScales: valueScales,
            owner: Inkling2HostINT8RingOwner(
                keys: keys, values: values, keyScales: keyScales,
                valueScales: valueScales, count: count, scaleCount: scaleCount
            )
        )
    }
}

/// Frees a host INT8 ring's four regions when the ring goes away.
nonisolated final class Inkling2HostINT8RingOwner {
    private let keys: UnsafeMutablePointer<Int8>
    private let values: UnsafeMutablePointer<Int8>
    private let keyScales: UnsafeMutablePointer<UInt16>
    private let valueScales: UnsafeMutablePointer<UInt16>
    private let count: Int
    private let scaleCount: Int

    init(
        keys: UnsafeMutablePointer<Int8>, values: UnsafeMutablePointer<Int8>,
        keyScales: UnsafeMutablePointer<UInt16>, valueScales: UnsafeMutablePointer<UInt16>,
        count: Int, scaleCount: Int
    ) {
        self.keys = keys
        self.values = values
        self.keyScales = keyScales
        self.valueScales = valueScales
        self.count = count
        self.scaleCount = scaleCount
    }

    deinit {
        keys.deinitialize(count: count)
        keys.deallocate()
        values.deinitialize(count: count)
        values.deallocate()
        keyScales.deinitialize(count: scaleCount)
        keyScales.deallocate()
        valueScales.deinitialize(count: scaleCount)
        valueScales.deallocate()
    }
}

/// Makes an INT8 ring of a given shape, or refuses it (nil). `heads` is part of
/// the shape because the scale regions are sized by it.
public typealias Inkling2INT8RingFactory =
    (_ capacity: Int, _ width: Int, _ heads: Int) -> Inkling2INT8Ring?

/// Marks a ring whose memory a device can both read and WRITE.
///
/// The cache deliberately does not know what owns a ring's memory: a host ring
/// owns malloc'd pages, a device ring's owner is the Metal buffer pair the
/// attention binds. It only has to answer one question -- may a blit inside a
/// command buffer fill a row here? -- and this is that question, an empty
/// marker so the answer does not couple the cache to Metal.
public protocol Inkling2DeviceWritableRing: AnyObject {}

/// The slot a device-written row goes into, and the view a reader of the ring
/// will have once it is there.
///
/// A device visit's row is filled by a blit inside the command buffer that then
/// attends over it, so the host cannot be the one that copies it: the host
/// names the slot, the blit fills it, and the counts advance in the same call
/// so the attention's mapping and the cache's own bookkeeping describe the same
/// window (slice 45).
nonisolated public struct Inkling2RingReservation: Equatable, Sendable {
    /// The slot the new row occupies.
    public let slot: Int
    /// The slot the OLDEST row occupies after the append: the base a reader
    /// maps chronological row `i` from.
    public let base: Int
    /// Rows a reader sees after the append, capped at the ring's capacity.
    public let rows: Int

    public init(slot: Int, base: Int, rows: Int) {
        self.slot = slot
        self.base = base
        self.rows = rows
    }
}

// MARK: - Per-visit state

/// One visit's KV rows and four convolution histories.
///
/// Four states per visit, FP32, `kernel - 1` history values each:
///
///   0: post-K convolution   (width `kvHeads * headDim`)
///   1: post-V convolution   (same)
///   2: post-attention       (width `hidden`)
///   3: post-MLP             (width `hidden`)
nonisolated public final class Inkling2VisitState {
    public let isFullAttention: Bool
    public let window: Int
    public let historyDepth: Int
    /// Keys and values, one row per retained position, chronologically.
    /// How these rows are held. FP32 unless the sequence asked otherwise.
    public let storage: Inkling2KVStorage
    /// The FP32 rows, in `float32` storage, as ONE flat ring: `ringSlots` rows
    /// of `ringWidth` floats, row 0 of the window at `ringSlot`, row `i` at
    /// `(ringSlot + i) % ringSlots`.
    ///
    /// A flat ring rather than `[[Float]]` because the device attention reads
    /// the whole window: at the published 1,032-row context one visit reads
    /// 1,024 rows x 1,024 floats x 2 regions = 8.4 MB. A row-at-a-time copy out
    /// of it was measured at 1.28-1.54 ms of a 1.28-1.90 ms stage (slice 38)
    /// and the contiguous form at 0.11 ms a visit (slice 43's walk profile).
    /// The ring is ALSO where a device walk's rows live when `ringFactory`
    /// allocates Metal buffers: the attention kernel binds it and maps a
    /// chronological row to a slot, which is what removes that 0.11 ms
    /// altogether (slice 44).
    ///
    /// `int8` holds its rows in `int8Ring` for the same reason and on the same
    /// terms (slice 79): a ring whose owner is a Metal buffer set is what lets
    /// a device walk BIND the rows instead of staging them, and without one the
    /// staging copy was 13.03-13.15 ms of a 45.2 ms position at the window.
    ///
    /// The ring a device walk binds, once it has attached a factory. Nil before
    /// the first append of either storage.
    public private(set) var fp32Ring: Inkling2FP32Ring?
    /// The same ring for `int8` storage: one signed byte per element plus one
    /// FP16 scale per (row, KV head). Nil in `float32`, and in `int8` until the
    /// first append.
    public private(set) var int8Ring: Inkling2INT8Ring?
    /// Elements per row in the ring. Zero until the first append.
    private var ringWidth = 0
    /// Ring slot holding the oldest retained row, and the rows currently held.
    private var ringHead = 0
    private var ringCount = 0
    /// Where a new ring's memory comes from. The default is a host ring; a
    /// device walk attaches a Metal-backed one before the first append.
    private var ringFactory: Inkling2FP32RingFactory = { capacity, width in
        Inkling2FP32Ring.host(capacity: capacity, width: width)
    }
    /// The `int8` twin, selected by `storage`. Attached by a device walk the same
    /// way, and defaulted to a host ring so the host graph keeps working with no
    /// factory at all.
    private var int8Factory: Inkling2INT8RingFactory = { capacity, width, heads in
        Inkling2INT8Ring.host(capacity: capacity, width: width, heads: heads)
    }

    /// Slot the oldest held row occupies, and the slots the ring has. A reader
    /// that binds the ring maps row `i` to `(ringSlot + i) % ringSlots`.
    public var ringSlot: Int { ringHead }
    public var ringSlots: Int { ringCapacity }
    /// Rows the ring has room for. Reserved, not compacted: a windowed visit
    /// ends up at its window, a full visit grows as its positions arrive.
    /// `residentBytes` reports the rows HELD, not this reserve.
    private var ringCapacity: Int { fp32Ring?.capacity ?? int8Ring?.capacity ?? 0 }

    /// Grows the ring so a batch of appends cannot have to grow it in the
    /// middle of one command buffer.
    ///
    /// A device position encodes every visit's append into ONE buffer, and a
    /// re-layout copies the held rows out of the old ring with `memcpy` on the
    /// HOST -- rows the GPU has not written yet. Reserving before the position
    /// is what keeps the growth where the previous segment has already been
    /// waited for.
    public func reserveRing(width: Int, rows: Int) throws {
        guard width > 0, rows > 0 else { return }
        // The CAP is asked here too, not only once the ring exists:
        // `ensureRingCapacity` bounds a full-attention visit's growth at
        // `maxRows` -- the rows the KV budget priced for this visit -- while the
        // creation arms below laid the ring out at `rows` WITHOUT asking, so a
        // reservation could allocate past the budget it exists to respect.
        // CLAMPED rather than refused, which is what the growth path does: a
        // caller that reserves ahead of a block can legitimately ask for one row
        // past the cap on its last block, and the append that would actually
        // exceed it is where `checkAppendCapacity` names the cap.
        let rows = maxRows.map { min(rows, $0) } ?? rows
        switch storage {
        case .float32:
            if fp32Ring == nil {
                try resizeRing(toWidth: width, capacity: rows, rows: 0)
            } else {
                try ensureRingCapacity(rows)
            }
        case .int8:
            if int8Ring == nil {
                try resizeRing(toWidth: width, capacity: rows, rows: 0)
            } else {
                try ensureRingCapacity(rows)
            }
        }
    }

    /// Hands every later ring allocation to this factory. A visit whose rows
    /// already exist refuses it: moving live rows between allocations is the
    /// caller's bug, not something a cache should do behind a reader's back.
    public func attachRingFactory(_ factory: @escaping Inkling2FP32RingFactory) {
        guard storage == .float32, ringCount == 0, fp32Ring == nil else { return }
        ringFactory = factory
    }

    /// The `int8` twin of `attachRingFactory`. Kept a separate name rather than
    /// an overload so a call site cannot attach the wrong storage's factory by
    /// resolving the wrong closure type.
    public func attachInt8RingFactory(_ factory: @escaping Inkling2INT8RingFactory) {
        guard storage == .int8, ringCount == 0, int8Ring == nil else { return }
        int8Factory = factory
    }

    /// Keys and values as FP32, one row per retained position, chronologically.
    ///
    /// A row-at-a-time reader's form, not the staging form: in `float32` each
    /// row is copied out of the flat ring, so this allocates a row per call,
    /// and a caller that wants the whole window moved should use
    /// `copyKeyRows(into:)` (one or two contiguous moves) rather than ask for
    /// this and copy again. In `int8` the row is dequantized as it is asked for
    /// (`stored * scale`, per head): that costs a multiply per element per
    /// read, and it is the price of the cache actually being a quarter of the
    /// size.
    public var keys: [[Float]] {
        if storage == .float32 { return ringRows(fp32Ring?.keys) }
        return int8RingRows(int8Ring?.keys)
    }
    public var values: [[Float]] {
        if storage == .float32 { return ringRows(fp32Ring?.values) }
        return int8RingRows(int8Ring?.values)
    }

    /// Moves every retained key row into `destination`, in position order, and
    /// returns the row count. The staging form: at most two `memcpy` spans
    /// (a wrapped ring is contiguous from the head to the end, then from the
    /// start to the head again), where a row-at-a-time copy is one call per
    /// row. Zero rows in `int8`, whose staging walks stored bytes per row.
    @discardableResult
    public func copyKeyRows(into destination: UnsafeMutablePointer<Float>) -> Int {
        copyRingRows(fp32Ring?.keys, into: destination)
    }

    @discardableResult
    public func copyValueRows(into destination: UnsafeMutablePointer<Float>) -> Int {
        copyRingRows(fp32Ring?.values, into: destination)
    }

    /// The stored bytes of a row and its per-head scales, for a reader that
    /// wants the compact form (a device staging copy can hand these straight to
    /// a dequantizing kernel). Nil in `float32` storage.
    public func quantizedKey(_ row: Int) -> (stored: [Int8], scales: [UInt16])? {
        guard storage == .int8, row >= 0, row < rowCount,
              let ring = int8Ring, ring.capacity > 0, ring.width > 0 else { return nil }
        let slot = (ringHead + row) % ring.capacity
        let stored = Array(UnsafeBufferPointer(
            start: ring.keys + slot * ring.width, count: ring.width
        ))
        let scales = Array(UnsafeBufferPointer(
            start: ring.keyScales + slot * ring.heads, count: ring.heads
        ))
        return (stored, scales)
    }

    public func quantizedValue(_ row: Int) -> (stored: [Int8], scales: [UInt16])? {
        guard storage == .int8, row >= 0, row < rowCount,
              let ring = int8Ring, ring.capacity > 0, ring.width > 0 else { return nil }
        let slot = (ringHead + row) % ring.capacity
        let stored = Array(UnsafeBufferPointer(
            start: ring.values + slot * ring.width, count: ring.width
        ))
        let scales = Array(UnsafeBufferPointer(
            start: ring.valueScales + slot * ring.heads, count: ring.heads
        ))
        return (stored, scales)
    }

    /// Bytes the rows this cache HOLDS occupy: the stored rows plus their FP16
    /// scales in `int8`, which is what the tests' byte model compares against.
    ///
    /// Held rows, not reserved: the flat ring reserves up to twice the rows it
    /// holds while a full-attention visit is growing. No production budget
    /// reads this -- `Inkling2MemoryPlan` prices each visit's cap and ring
    /// reserve -- so it is a measurement, not a term in that plan.
    public var residentBytes: Int {
        if storage == .float32 {
            return ringCount * ringWidth * 2 * MemoryLayout<Float>.stride
        }
        guard let ring = int8Ring, ring.width > 0 else { return 0 }
        return ringCount * ring.width * 2 * MemoryLayout<Int8>.stride
            + ringCount * ring.heads * 2 * MemoryLayout<UInt16>.stride
    }
    /// Absolute position of the next row to be appended.
    public private(set) var committedPositions = 0
    /// Absolute position of `keys[0]`; a ring drops from the front.
    public private(set) var windowStart = 0
    public private(set) var convolutionHistory: [[[Float]]]

    /// True while a device position loop owns this visit's convolution
    /// histories: the rows above are then a mirror the device has moved past,
    /// and the host graph refuses to run a visit on them rather than compute
    /// from a stale tap (`Inkling2CPUForward.runVisit`). Cleared by every
    /// host-side mutation -- a push, a reset, a rollback, a write-back -- so a
    /// kind of interleaving the flag does not know about still re-uploads.
    public private(set) var historiesAreDeviceOwned = false
    /// True once a cut was taken that `rollbackIsExact` could not have reproduced.
    ///
    /// The predicates below read the COUNTS to decide whether anything has been
    /// dropped, and a count cannot see an earlier inexact cut: window 4 with five
    /// appended positions holds 1...4, a cut to 2 leaves row 1 at windowStart 1,
    /// and a later query for 1 then sees `committed <= window` and answers
    /// "exact" while a fresh run to 1 would hold position 0. A caller that
    /// ignored one `false` answer can never be told the truth by arithmetic
    /// again, so the fact is REMEMBERED instead: once a cut was inexact, every
    /// later answer is `false` until `reset()`, which is the one move the
    /// documentation says a `false` has.
    private var cutInexactly = false

    /// Marks this visit's histories as the device loop's, once it has mirrored
    /// them.
    public func noteHistoriesMirrored() { historiesAreDeviceOwned = true }

    /// Hands the histories back to the host graph, which the device loop calls
    /// when a host turn needs them (through `syncHistoriesToHost`).
    public func adoptHostHistories() { historiesAreDeviceOwned = false }

    /// Rows this visit may hold, or nil for no cap. A full-attention visit
    /// keeps every position, so this is the KV budget's cap on it; a ring visit
    /// drops from the front and never reaches it.
    public let maxRows: Int?

    public init(
        isFullAttention: Bool, window: Int, stateWidths: [Int], historyDepth: Int,
        maxRows: Int? = nil, storage: Inkling2KVStorage = .float32, heads: Int = 1
    ) {
        self.isFullAttention = isFullAttention
        self.window = max(1, window)
        self.historyDepth = max(0, historyDepth)
        self.maxRows = maxRows
        self.storage = storage
        self.heads = max(1, heads)
        self.convolutionHistory = stateWidths.map { _ in [] }
    }

    /// Whether one more row would exceed the cap, which the forward turns into
    /// a refusal by name rather than a process growing until it is killed.
    public var isAtCapacity: Bool {
        guard let maxRows else { return false }
        return committedPositions >= maxRows
    }

    /// Refuses a row the visit's cap has no room for: at `maxRows` a write
    /// would either alias the ring's oldest slot or exceed the KV budget.
    private func checkAppendCapacity() throws {
        if let maxRows, ringCount >= maxRows {
            throw Inkling2ForwardError.unsupported(
                "cannot append a row to a KV ring capped at \(maxRows)"
            )
        }
    }

    /// Appends one position's K/V and returns the absolute range of rows the
    /// position may attend over.
    ///
    /// Throws when a ring has to GROW and its factory refuses the new
    /// allocation -- a silently short ring would be a cache that lost a
    /// position -- or when the visit already holds its `maxRows` cap.
    public func append(key: [Float], value: [Float]) throws -> Range<Int> {
        // A zero-width row is not a position, and this is checked BEFORE the
        // resize rather than after it. `resizeRing` early-returns on a zero
        // width, so a pre-existing ring (nonzero `ringWidth`) receiving a
        // zero-width key would skip the resize, read the OLD `ringWidth` at the
        // guard below, pass it, and commit a zeroed row: the count advances while
        // nothing became addressable, which is the exact case the guard exists
        // to stop.
        guard key.count > 0 else { return windowStart..<(windowStart + rowCount) }
        switch storage {
        case .float32:
            if key.count != ringWidth { try resizeRing(toWidth: key.count) }
            guard ringWidth > 0 else {
                // A zero-width row is not a position: without this the row
                // count would advance while nothing became addressable.
                return windowStart..<(windowStart + rowCount)
            }
            try checkAppendCapacity()
            try ensureRingCapacity(ringCount + 1)
            writeRingRow(key, into: fp32Ring?.keys, at: ringCount)
            writeRingRow(value, into: fp32Ring?.values, at: ringCount)
            ringCount += 1
        case .int8:
            // Per KV head, both directions, as the device store kernel does it:
            // one factor per (token, head), the row read back as stored * scale.
            //
            // A host append quantizes on the host and writes the ring; a device
            // one reserves the slot and fills it with a dispatch (slice 79).
            // Both use `Inkling2KVQuantization`, so the bytes do not depend on
            // which side produced them -- a resumed prefix dequantizes the same
            // way whichever path wrote it.
            if key.count != ringWidth { try resizeRing(toWidth: key.count) }
            guard ringWidth > 0 else {
                return windowStart..<(windowStart + rowCount)
            }
            try checkAppendCapacity()
            try ensureRingCapacity(ringCount + 1)
            writeInt8RingRow(
                key, into: int8Ring?.keys, scales: int8Ring?.keyScales, at: ringCount
            )
            writeInt8RingRow(
                value, into: int8Ring?.values, scales: int8Ring?.valueScales, at: ringCount
            )
            ringCount += 1
        }
        return finishAppend()
    }

    /// Reserves the slot a DEVICE-written row goes into, growing the ring (and
    /// learning its width) first.
    ///
    /// The counts advance here rather than after the write, because everything a
    /// reader derives from them -- the ring's base slot, the rows it holds, the
    /// window that starts at this position, the kernel's own `windowStart` --
    /// has to describe the post-append window while the reader is being
    /// ENCODED, and the buffer that fills the slot may not have run yet. A blit
    /// or a quantize dispatch encoded into that same buffer is ordered before
    /// the dispatch that reads the row, which is the whole reason the append can
    /// leave the host.
    ///
    /// Nil when the rows are not in memory a device can write: a host ring, a
    /// zero-width row. The caller then takes `append`, which is the copy path.
    ///
    /// Throws when a growth's factory refuses the allocation, exactly as
    /// `append` does, or when the visit already holds its `maxRows` cap.
    public func reserveRingAppend(width: Int) throws -> Inkling2RingReservation? {
        guard width > 0 else { return nil }
        let hadRing = ringCapacity > 0
        if width != ringWidth { try resizeRing(toWidth: width) }
        try checkAppendCapacity()
        try ensureRingCapacity(ringCount + 1)
        let owner: AnyObject?
        switch storage {
        case .float32: owner = fp32Ring?.owner
        case .int8: owner = int8Ring?.owner
        }
        guard let owner, owner is Inkling2DeviceWritableRing, ringCapacity > 0 else {
            // A reservation that this call CREATED a ring for, and then could not
            // use, must not leave the visit holding a host ring it never asked
            // for: the host graph's rows are the `[[Float]]`/`[[Int8]]` form and
            // a caller that stages its own rows depends on that. Only a ring this
            // call made, and never wrote, is undone.
            if !hadRing, ringCount == 0 {
                fp32Ring = nil
                int8Ring = nil
                ringWidth = 0
                ringHead = 0
            }
            return nil
        }
        let slot = (ringHead + ringCount) % ringCapacity
        ringCount += 1
        _ = finishAppend()
        return Inkling2RingReservation(slot: slot, base: ringSlot, rows: rowCount)
    }

    /// Advances the position counters and drops what a ring no longer holds.
    /// Shared by `append` and `reserveRingAppend` so the two cannot disagree
    /// about where a window starts.
    @discardableResult
    private func finishAppend() -> Range<Int> {
        committedPositions += 1
        if !isFullAttention {
            let excess = max(0, rowCount - window)
            if excess > 0 {
                dropFirst(excess)
                windowStart += excess
            }
        }
        return windowStart..<(windowStart + rowCount)
    }

    /// Rows the cache holds, in either storage.
    public var rowCount: Int { ringCount }

    /// The width of one row (K and V have the same width here: both are
    /// `kvHeads * headDim`), without dequantizing anything.
    public var rowWidth: Int { ringWidth }

    /// KV heads, so a scale is per head and not per row.
    public var heads: Int = 1

    /// The width of one KV head's slice, which is what a scale covers.
    ///
    /// Exactly `heads` equal slices by construction -- `kvWidth` is
    /// `kvHeads * headDim` -- and the division is of the WIDTH, not of a padded
    /// stride: the device kernel takes a `simd_max` over one head's `headDim`
    /// values, so a host scale that covered a different span would be a
    /// different contract with the same name. The INT8 readers derive the span
    /// from the RING's head count; this accessor is the host's view of the same
    /// rule, and the device-kernel tests rebuild a row's per-head maxima with
    /// it.
    public var headWidth: Int {
        let width = rowWidth
        guard width > 0 else { return 1 }
        return max(1, width / max(1, heads))
    }

    private func dropFirst(_ count: Int) {
        let drop = min(count, ringCount)
        guard drop > 0 else { return }
        ringHead = (ringHead + drop) % max(1, ringCapacity)
        ringCount -= drop
    }

    /// Whether `rollback(to:)` reproduces EXACTLY the state a fresh run to
    /// `positions` would hold.
    ///
    /// A full-attention visit holds every row it ever wrote, so truncating it is
    /// exact by construction. A bounded store is the opposite, and there are two
    /// here: a ring keeps only the last `window` rows and a convolution history
    /// only the last `historyDepth`. Once either has wrapped, the rows a
    /// SHORTER target needs are the ones the tail already pushed out -- nine
    /// positions of a three-row window hold 6,7,8, and cutting to 8 leaves 6,7
    /// where that target's own window is 5,6,7 -- and no amount of truncating
    /// brings them back. Keeping the discarded rows does not help either:
    /// position 5 is gone precisely because 8 entered.
    ///
    /// So the honest answer is "only while nothing has been dropped". A caller
    /// that gets `false` has one correct move, which is `reset()` and a
    /// re-prefill: a cache cut to a target it cannot reconstruct makes the next
    /// position attend over history the model never had, and nothing downstream
    /// can tell that apart from a correct answer.
    ///
    /// A DEVICE-owned history is also `false`. The host's convolution rows are
    /// then behind the device's mirror, so a cut cannot be shown to reproduce
    /// the target -- and `rollback` hands ownership back, which makes the next
    /// position re-upload those stale rows over the mirror. The question is
    /// asked here rather than at each caller because a caller that forgets it
    /// (the resume path did) mixes two sequences with no error anywhere.
    public func rollbackIsExact(to positions: Int) -> Bool {
        // Removing no row is always exact: a count is not a value.
        guard positions < committedPositions else { return true }
        guard !historiesAreDeviceOwned else { return false }
        // The four histories take one row per append and are trimmed to
        // `historyDepth`, so an untrimmed visit holds every committed row and a
        // shallower target's taps are all inside it. The count itself is not
        // consulted: a visit whose histories were never pushed holds none of
        // them, and a fresh run to the target would hold none either -- what a
        // rollback cannot restore is a row a TRIM removed, which is exactly the
        // `committedPositions > historyDepth` case.
        let historiesHoldTarget = committedPositions <= historyDepth
        return ringCutIsExact(to: positions) && historiesHoldTarget
    }

    /// Whether the KV RING alone can be cut back to `positions` without
    /// inventing a window.
    ///
    /// The convolution histories are deliberately not consulted. A ring
    /// RESERVATION pushes none (see `reserveRingAppend`), so undoing one has to
    /// leave them where they are -- which is why `cancelRingReservation` asks
    /// this and not `rollbackIsExact`, whose history half would answer "no" for
    /// every position past `historyDepth` and reset a cache nothing was wrong
    /// with.
    public func ringCutIsExact(to positions: Int) -> Bool {
        // A cut that was already taken inexactly is not undone by a count.
        guard !cutInexactly else { return false }
        let target = max(0, min(positions, committedPositions))
        // Removing no row is always exact: a count is not a value.
        guard target < committedPositions else { return true }
        return isFullAttention || committedPositions <= window
    }

    /// Drops every row at or after `positions`: the rollback a rejected
    /// speculative suffix needs, and what a resumed prefix that is SHORTER than
    /// the cache requires. Returns the number of rows removed.
    ///
    /// This does NOT report whether the target is a state the model could have
    /// reached. `rollbackIsExact(to:)` is that question, and a caller that
    /// skips it can leave a wrapped ring holding the wrong window.
    ///
    /// `positions` past the committed count is clamped rather than obeyed: this
    /// cannot invent rows, and a caller that asked for more than exists is
    /// describing a cache it does not have.
    ///
    /// The window is re-derived, not left alone. A ring's retained rows are the
    /// LAST `ringCount` positions before the cut, so `committedPositions -
    /// rowCount` is where its window starts -- and for a full-attention visit
    /// the two are equal, so the same expression answers 0 there. Leaving
    /// `windowStart` stale after the ring had wrapped made every retained row
    /// read as a FUTURE position, which attention admits with bias 0.
    @discardableResult
    public func rollback(to positions: Int) -> Int {
        let target = max(0, min(positions, committedPositions))
        // Remember a cut that cannot be reproduced, so no later count-based
        // query can call this state exact. Asked BEFORE the cut, while the
        // answer still describes the state being cut.
        if !rollbackIsExact(to: target) { cutInexactly = true }
        let removed = truncateRing(to: target)
        // Only a cut that removed something moved the histories off the
        // device's mirror. Clearing the flag on a no-op would hand a
        // device-owned history back to the host for nothing, and the next
        // position would re-upload the stale host rows over it.
        if removed > 0 { historiesAreDeviceOwned = false }
        return removed
    }

    /// The visit's half of `Inkling2SequenceState.rollbackOrReset`, with the same
    /// rule: a cut that is not provably exact -- which includes one taken while
    /// a DEVICE owns the histories, since `rollbackIsExact` answers that -- is a
    /// `reset()`, because a truncation cannot reproduce it and a re-upload would
    /// overwrite the mirror with taps the model already moved past.
    public func rollbackOrReset(to positions: Int) {
        guard positions < committedPositions else { return }
        guard rollbackIsExact(to: positions) else {
            reset()
            return
        }
        rollbackConvolutions(dropping: rollback(to: positions))
    }

    /// Undoes a `reserveRingAppend` that wrote nothing, without claiming the
    /// convolution histories moved.
    ///
    /// A reservation advances the ring at ENCODE time and pushes no history row,
    /// so the undo must leave `historiesAreDeviceOwned` alone. Clearing it --
    /// which a plain `rollback` does -- makes the next position re-upload the
    /// HOST's copy over a device-owned mirror that has long since moved past it,
    /// and every later position then reads taps the model never had.
    ///
    /// The ring is the other half: a full visit holds every row it ever wrote so
    /// truncating it is exact, while a bounded one that has wrapped has already
    /// dropped the row a shorter target needs. `ringCutIsExact(to:)` is that
    /// question, and a `false` answer is reset: an inexact cut is a state the
    /// model could not have reached.
    public func cancelRingReservation(to positions: Int) {
        let target = max(0, min(positions, committedPositions))
        guard target < committedPositions else { return }
        guard ringCutIsExact(to: target) else {
            reset()
            return
        }
        truncateRing(to: target)
    }

    /// The counters and the ring, with no opinion about the histories. Shared by
    /// `rollback` and `cancelRingReservation` so the two cannot disagree about
    /// where a window starts.
    @discardableResult
    private func truncateRing(to target: Int) -> Int {
        let removed = committedPositions - target
        committedPositions = target
        if removed > 0 {
            ringCount -= min(removed, ringCount)
        }
        windowStart = max(0, committedPositions - ringCount)
        return removed
    }

    /// Drops the last `rows` convolution rows, matching a KV rollback.
    ///
    /// Rows removed, not an absolute position: a history is capped at
    /// `historyDepth`, so it holds `min(positions, historyDepth)` entries and
    /// comparing that count against a position is false for every rollback
    /// shallower than the kernel size -- which silently left a rejected
    /// suffix's taps in all four histories.
    public func rollbackConvolutions(dropping rows: Int) {
        let drop = max(0, rows)
        // Nothing dropped, nothing moved: leaving ownership alone is what keeps
        // a no-op from re-uploading the host's stale rows over the device.
        guard drop > 0 else { return }
        for index in convolutionHistory.indices {
            let count = convolutionHistory[index].count
            guard count > 0 else { continue }
            convolutionHistory[index].removeLast(min(drop, count))
        }
        historiesAreDeviceOwned = false
    }

    public func pushConvolution(_ index: Int, value: [Float]) {
        guard index >= 0, index < convolutionHistory.count else { return }
        convolutionHistory[index].append(value)
        let excess = convolutionHistory[index].count - historyDepth
        if excess > 0 { convolutionHistory[index].removeFirst(excess) }
        // A host push means the host's rows are the current ones again, so a
        // device mirror has to re-upload rather than keep its own rotation.
        historiesAreDeviceOwned = false
    }

    /// Replaces one history wholesale, which is how a device mirror writes its
    /// rows back into the sequence's own record.
    public func replaceConvolutionHistory(_ index: Int, with rows: [[Float]]) {
        guard index >= 0, index < convolutionHistory.count else { return }
        let trimmed = rows.count > historyDepth ? Array(rows.suffix(historyDepth)) : rows
        convolutionHistory[index] = trimmed
        historiesAreDeviceOwned = false
    }

    /// The history for a convolution, oldest first, newest last.
    public func history(_ index: Int) -> [[Float]] {
        guard index >= 0, index < convolutionHistory.count else { return [] }
        return convolutionHistory[index]
    }

    public func reset() {
        fp32Ring = nil
        int8Ring = nil
        ringWidth = 0
        ringHead = 0
        ringCount = 0
        committedPositions = 0
        windowStart = 0
        cutInexactly = false
        convolutionHistory = convolutionHistory.map { _ in [] }
        historiesAreDeviceOwned = false
    }

    // MARK: - The flat FP32 ring

    /// One row as `[[Float]]`, chronologically: the reader's form.
    private func ringRows(_ base: UnsafeMutablePointer<Float>?) -> [[Float]] {
        guard let base, ringWidth > 0, ringCount > 0, ringCapacity > 0 else { return [] }
        var rows = [[Float]]()
        rows.reserveCapacity(ringCount)
        for row in 0..<ringCount {
            let start = ((ringHead + row) % ringCapacity) * ringWidth
            rows.append(Array(UnsafeBufferPointer(start: base + start, count: ringWidth)))
        }
        return rows
    }

    /// One `int8` row as `[[Float]]`, chronologically: the reader's form, and
    /// `stored * scale` per head exactly as the kernel dequantizes.
    private func int8RingRows(_ base: UnsafeMutablePointer<Int8>?) -> [[Float]] {
        guard let base, let ring = int8Ring, ringWidth > 0, ringCount > 0, ringCapacity > 0
        else { return [] }
        let scales = base == ring.keys ? ring.keyScales : ring.valueScales
        let factor = max(1, ring.heads)
        let headWidth = max(1, ringWidth / factor)
        var rows = [[Float]]()
        rows.reserveCapacity(ringCount)
        for row in 0..<ringCount {
            let slot = (ringHead + row) % ringCapacity
            var dequantized = [Float](repeating: 0, count: ringWidth)
            for index in 0..<ringWidth {
                let head = min(index / headWidth, factor - 1)
                dequantized[index] = Inkling2KVQuantization.load(
                    base[slot * ringWidth + index],
                    scale: scales[slot * factor + head]
                )
            }
            rows.append(dequantized)
        }
        return rows
    }

    /// Writes one `int8` row (quantized on the host, by the same rule the
    /// device store kernel applies) at ring position `index`.
    private func writeInt8RingRow(
        _ row: [Float],
        into base: UnsafeMutablePointer<Int8>?,
        scales: UnsafeMutablePointer<UInt16>?,
        at index: Int
    ) {
        guard let base, let scales, ringWidth > 0, ringCapacity > 0 else { return }
        let slot = (ringHead + index) % ringCapacity
        // The RING's own head count, which `resizeRing` built from this visit's:
        // the scale region is addressed by (slot, head) and sized by it, so a
        // count taken from anywhere else could write past the end.
        let headCount = max(1, int8Ring?.heads ?? heads)
        // The spans come from `headSpans`, the same rule `stored(_:heads:)`
        // pins: the LAST head absorbs any remainder when the width is not a
        // whole multiple of `headCount` (the reader maps a trailing element
        // there too), and a width smaller than the head count leaves the extra
        // heads empty rather than reversing a range.
        for (head, range) in Inkling2KVQuantization.headSpans(
            width: ringWidth, heads: headCount
        ).enumerated()
        where !range.isEmpty {
            var factor: Float = 0
            for element in range {
                factor = max(factor, abs(element < row.count ? row[element] : 0))
            }
            factor = max(factor, 1e-7) / 127
            let inverse = 1 / factor
            for element in range {
                let value = element < row.count ? row[element] : 0
                base[slot * ringWidth + element] = Inkling2KVQuantization.store(
                    value, inverseScale: inverse
                )
            }
            scales[slot * headCount + head] = Float16(factor).bitPattern
        }
    }

    /// Every retained row into `destination`, in position order: one `memcpy`
    /// from the head to the end of the ring, then one more for the rows that
    /// wrapped to its start. Returns the row count.
    private func copyRingRows(
        _ base: UnsafeMutablePointer<Float>?, into destination: UnsafeMutablePointer<Float>
    ) -> Int {
        guard let base, ringWidth > 0, ringCount > 0, ringCapacity > 0 else { return 0 }
        let rowBytes = ringWidth * MemoryLayout<Float>.stride
        let leading = min(ringCount, ringCapacity - ringHead)
        if leading > 0 {
            memcpy(destination, base + ringHead * ringWidth, leading * rowBytes)
        }
        let wrapped = ringCount - leading
        if wrapped > 0 {
            memcpy(destination + leading * ringWidth, base, wrapped * rowBytes)
        }
        return ringCount
    }

    /// Writes one row at ring position `index` (0 is the oldest held row).
    /// A short row is copied as far as it goes and its tail zeroed, which is
    /// what the array ring left behind: a ragged row is a caller's bug, not a
    /// fault, and a peer's stale floats are worse than zeros.
    private func writeRingRow(
        _ row: [Float], into base: UnsafeMutablePointer<Float>?, at index: Int
    ) {
        guard let base, ringWidth > 0, ringCapacity > 0 else { return }
        let start = ((ringHead + index) % ringCapacity) * ringWidth
        let count = min(ringWidth, row.count)
        // An empty row has no base address to copy from, and `count` is 0
        // exactly then: the guard keeps `baseAddress!` a proof rather than a
        // trap on `append(key: [])`.
        if count > 0 {
            row.withUnsafeBufferPointer { source in
                memcpy(base + start, source.baseAddress!, count * MemoryLayout<Float>.stride)
            }
        }
        if count < ringWidth {
            memset(base + start + count, 0, (ringWidth - count) * MemoryLayout<Float>.stride)
        }
    }

    /// Grows the ring so it can hold `needed` rows.
    ///
    /// Geometric growth (1.5x) rather than a reserve of the whole window: a
    /// reserve would cost every visit 8 MB the moment it took its first row,
    /// and the growth copies are amortised to a few KB per position.
    ///
    /// A full-attention visit's growth is BOUNDED by `maxRows`, the KV budget's
    /// cap -- the number `Inkling2MemoryPlan` prices per visit. Unbounded, a
    /// context chosen to just fit could allocate half again as much at its last
    /// growth, memory the budget never granted. A ring visit needs no such cap:
    /// it holds at most its window, so its slack is a constant the plan's
    /// window term already covers.
    ///
    /// Throws when the ring's factory refuses the new allocation, because a
    /// ring that silently stayed at the old capacity would drop a position.
    private func ensureRingCapacity(_ needed: Int) throws {
        guard needed > ringCapacity else { return }
        let geometric = max(needed, ringCapacity + max(ringCapacity / 2, 16))
        if isFullAttention {
            // A full ring grows as its positions arrive, so the geometric step is
            // what keeps a fine-grained walk from re-laying out every position.
            try relayoutRing(to: min(geometric, max(1, maxRows ?? geometric)))
            return
        }
        // A LOCAL ring never holds more than its window, and its allocation is
        // priced as the window plus one chunk (`Inkling2MemoryPlan.ringReserveRows`),
        // so it is capped there instead of taking the geometric step. That step
        // used to allocate up to half again the window for a ring that can never
        // hold it, and the plan charged only the window. `max(needed, ...)` keeps
        // a caller that reserves a wider chunk correct rather than silently
        // short.
        try relayoutRing(to: min(geometric, max(needed, window + Inkling2MemoryPlan.ringReserveRows)))
    }

    /// Re-lays the ring out chronologically into a new buffer of `capacity`
    /// rows. Rare: once per growth of a full-attention visit's cache.
    private func relayoutRing(to capacity: Int) throws {
        guard ringWidth > 0 else { return }
        try resizeRing(toWidth: ringWidth, capacity: capacity, rows: ringCount)
    }

    /// Rebuilds the ring with a new row width and/or capacity, keeping the
    /// held rows in position order from slot 0.
    ///
    /// The allocation comes from the storage's own factory, so a device walk's
    /// growth is another set of shared Metal buffers and the old set is
    /// released with the old ring once its rows have been copied out.
    private func resizeRing(
        toWidth width: Int, capacity: Int? = nil, rows: Int? = nil
    ) throws {
        guard width > 0 else { return }
        let held = rows ?? ringCount
        let target = capacity ?? max(held, Inkling2MemoryPlan.ringAllocationFloorRows)
        // A ring is never re-laid out smaller than what it holds: the copy
        // below writes `held` rows into `target`, so a caller that asked for
        // less would write past the new allocation. The append paths refuse a
        // row past `maxRows` before they grow; this guard is the last line for
        // an explicit-capacity caller such as `reserveRing`.
        guard held <= target else {
            throw Inkling2ForwardError.unsupported(
                "cannot re-lay out a KV ring holding \(held) rows into \(target)"
            )
        }
        switch storage {
        case .float32:
            guard let next = ringFactory(target, width) else {
                throw Inkling2ForwardError.unsupported(
                    "could not allocate an FP32 KV ring of \(target) rows x \(width) floats"
                )
            }
            if let old = fp32Ring, old.width > 0, old.capacity > 0, held > 0 {
                let copyWidth = min(old.width, width)
                for row in 0..<held {
                    let from = ((ringHead + row) % old.capacity) * old.width
                    memcpy(
                        next.keys + row * width, old.keys + from,
                        copyWidth * MemoryLayout<Float>.stride
                    )
                    memcpy(
                        next.values + row * width, old.values + from,
                        copyWidth * MemoryLayout<Float>.stride
                    )
                    // A WIDER row leaves a tail the old ring never held: it is
                    // zeroed rather than left as whatever the allocation held,
                    // because a reader of the wider row would read it.
                    if copyWidth < width {
                        memset(
                            next.keys + row * width + copyWidth, 0,
                            (width - copyWidth) * MemoryLayout<Float>.stride
                        )
                        memset(
                            next.values + row * width + copyWidth, 0,
                            (width - copyWidth) * MemoryLayout<Float>.stride
                        )
                    }
                }
            }
            fp32Ring = next
        case .int8:
            let headCount = max(1, heads)
            guard let next = int8Factory(target, width, headCount) else {
                throw Inkling2ForwardError.unsupported(
                    "could not allocate an INT8 KV ring of \(target) rows x \(width) bytes"
                )
            }
            if let old = int8Ring, old.width > 0, old.capacity > 0, held > 0 {
                let copyWidth = min(old.width, width)
                // The scale regions are addressed by (slot, head), so a ring
                // grown under a different head count would move every scale to
                // the wrong column. The count is the sequence's own and does
                // not change under a ring, which is why this is a refusal and
                // not a conversion.
                guard old.heads == headCount else {
                    throw Inkling2ForwardError.unsupported(
                        "an INT8 KV ring of \(old.heads) heads cannot be re-laid out "
                            + "under \(headCount)"
                    )
                }
                for row in 0..<held {
                    let from = ((ringHead + row) % old.capacity) * old.width
                    memcpy(
                        next.keys + row * width, old.keys + from,
                        copyWidth * MemoryLayout<Int8>.stride
                    )
                    memcpy(
                        next.values + row * width, old.values + from,
                        copyWidth * MemoryLayout<Int8>.stride
                    )
                    if copyWidth < width {
                        memset(
                            next.keys + row * width + copyWidth, 0, width - copyWidth
                        )
                        memset(
                            next.values + row * width + copyWidth, 0, width - copyWidth
                        )
                    }
                    let fromScale = ((ringHead + row) % old.capacity) * headCount
                    memcpy(
                        next.keyScales + row * headCount, old.keyScales + fromScale,
                        headCount * MemoryLayout<UInt16>.stride
                    )
                    memcpy(
                        next.valueScales + row * headCount, old.valueScales + fromScale,
                        headCount * MemoryLayout<UInt16>.stride
                    )
                }
            }
            int8Ring = next
        }
        ringWidth = width
        ringHead = 0
        ringCount = held
    }
}

// MARK: - Sequence state

/// Every visit's state for one sequence, plus the token history that produced
/// it. The history is what makes a prefix reuse provable rather than guessed: a
/// session key or a matching id prefix is not evidence that this cache holds
/// those tokens, because two conversations can share a prefix.
nonisolated public final class Inkling2SequenceState {
    public let visits: [Inkling2VisitState]
    /// The committed token ids, one per forwarded position.
    public private(set) var tokenHistory: [Int] = []
    /// One leading block stack per committed position's final pass, only when
    /// a caller asks to keep them (a message read needs the previous pass's).
    public let plan: [Inkling2VisitPlan]

    /// Positions the sequence may hold. A full-attention visit keeps every
    /// position's K/V, so this is the KV budget's per-visit row cap; a ring
    /// visit never reaches it because it holds at most its window.
    public let maxPositions: Int

    /// `storage` is how every visit holds its KV rows, and `kvHeads` is what a
    /// per-head INT8 scale covers. Both default to the FP32 reference behavior,
    /// so every existing caller is unchanged and INT8 is an explicit choice.
    ///
    /// `headsByVisit` overrides `kvHeads` per visit when the two attention
    /// geometries disagree about how many KV heads a layer has: a scale is
    /// stored per (row, KV head), so a visit quantized under one count cannot be
    /// read under the other. Empty uses `kvHeads` for every visit.
    public init(
        plan: [Inkling2VisitPlan],
        window: Int,
        kvWidth: Int,
        hidden: Int,
        historyDepth: Int,
        maxPositions: Int,
        storage: Inkling2KVStorage = .float32,
        kvHeads: Int = 1,
        headsByVisit: [Int] = []
    ) {
        // The CLAMPED count, not the argument: a checkpoint that declares no
        // maximum length arrives as 0, and `max(1, ...)` is what makes it a
        // cache that can hold something. Passing the raw value to a visit made
        // `checkCapacity` refuse position 0 for ever.
        let clampedMaxPositions = max(1, maxPositions)
        self.maxPositions = clampedMaxPositions
        self.storage = storage
        self.plan = plan
        self.visits = plan.enumerated().map { index, visit in
            Inkling2VisitState(
                isFullAttention: visit.isFullAttention,
                window: window,
                stateWidths: [kvWidth, kvWidth, hidden, hidden],
                historyDepth: historyDepth,
                // Only a full-attention visit grows without bound; a ring is
                // capped at its window and must not be refused at the budget.
                maxRows: visit.isFullAttention ? clampedMaxPositions : nil,
                storage: storage,
                heads: index < headsByVisit.count ? headsByVisit[index] : kvHeads
            )
        }
    }

    /// How this sequence's KV rows are held.
    public let storage: Inkling2KVStorage

    /// Positions every visit agrees on. They advance together or not at all:
    /// a visit that committed more than another is a bug, and reporting the
    /// minimum keeps a resume from trusting the one that ran ahead.
    public var committedPositions: Int {
        visits.map(\.committedPositions).min() ?? 0
    }

    /// Whether every visit is at the same count, which a resume requires.
    public var isConsistent: Bool {
        Set(visits.map(\.committedPositions)).count <= 1 && tokenHistory.count == committedPositions
    }

    public func record(token: Int) {
        tokenHistory.append(token)
    }

    /// Refuses a position the KV budget cannot hold, before anything is
    /// written. A full-attention visit keeps every position, so the tightest
    /// one decides; ring visits are capped at their window and never refuse.
    ///
    /// `rows` is how many positions the caller is about to commit. A BLOCK
    /// commits several at once, and checking only that the last one's index fits
    /// let a block of eight start at 2,044 of a 2,048-row budget and end at
    /// 2,052 -- half the block inside the budget, the rest past it, with nothing
    /// to refuse it because each append is unconditional.
    public func checkCapacity(position: Int, rows: Int = 1) throws {
        let needed = max(1, rows)
        for (slot, visit) in visits.enumerated() where visit.isFullAttention {
            if visit.committedPositions + needed > (visit.maxRows ?? Int.max) {
                throw Inkling2ForwardError.unsupported(
                    "position \(position) is past the KV budget: this sequence holds "
                        + "\(visit.committedPositions) positions, this step needs \(needed), "
                        + "and the plan provisions \(visit.maxRows ?? 0) (visit \(slot)). "
                        + "Start a new conversation or raise the context budget."
                )
            }
        }
    }

    /// How much of `promptTokenIds` is provably resident: the longest common
    /// prefix of the history and the prompt, capped at what the caller
    /// proposed and by the committed count. Leaving the last position out is
    /// deliberate -- its logits are what the next turn needs to re-derive.
    public func reusablePrefix(proposedPrefix: Int, promptTokenIds: [Int]) -> Int {
        guard isConsistent else { return 0 }
        let cap = max(0, min(proposedPrefix, committedPositions, promptTokenIds.count - 1))
        var count = 0
        while count < cap, tokenHistory[count] == promptTokenIds[count] { count += 1 }
        return count
    }

    /// Whether `rollback(to:)` reproduces exactly the state a fresh run to
    /// `positions` would hold.
    ///
    /// Every visit has to answer yes: one wrapped ring is enough to make the
    /// cut a state the model could not have reached, and the visits are
    /// truncated together.
    public func rollbackIsExact(to positions: Int) -> Bool {
        visits.allSatisfy { $0.rollbackIsExact(to: positions) }
    }

    /// Drops everything past `positions`, in every visit and the history.
    ///
    /// Each visit reports the rows it actually removed, and the convolution
    /// histories drop that many -- not `positions`, which is a different number
    /// once a history has filled to `historyDepth`.
    ///
    /// `rollbackIsExact(to:)` is the question this cannot answer: read it
    /// first, because a wrapped ring cut to a shorter target is missing the
    /// rows that target's window begins with.
    public func rollback(to positions: Int) {
        // Clamped like the visit's own rollback: a negative target means "cut
        // everything", and using the raw value below would remove one history
        // row more than exists (a precondition failure, not a rollback).
        let target = max(0, positions)
        for visit in visits {
            let removed = visit.rollback(to: target)
            visit.rollbackConvolutions(dropping: removed)
        }
        if tokenHistory.count > target {
            tokenHistory.removeLast(tokenHistory.count - target)
        }
    }

    /// The rollback a FAILED run has to leave behind: the truncation when it is
    /// a state the model could have reached, and `reset()` when it is not.
    ///
    /// Three things are wrong with a bare `rollback(to:)` on a failure path, and
    /// the chunk driver and the position loop each did exactly that:
    ///
    /// - A visit's convolution histories are trimmed one row per append and are
    ///   NOT implied by the position count, so a rejected suffix's taps stayed
    ///   in all four of them (`Inkling2SequenceState.rollback` exists for this
    ///   reason and a per-visit call bypasses it).
    /// - A ring that has WRAPPED cannot be cut back to a shorter target at all:
    ///   the rows that target's window begins with left when the tail entered.
    ///   `rollbackIsExact(to:)` is that question, and a caller that skips it
    ///   leaves every later position attending over a window one row off.
    /// - A DEVICE-OWNED mirror is the authority on the histories while the loop
    ///   runs, and the host's rows are behind it. Truncating the host copy does
    ///   not repair it, and clearing the ownership flag makes the next position
    ///   re-upload those stale rows over the mirror.
    ///
    /// So the only exit that leaves both sides agreeing is `reset()` unless the
    /// cut is provably exact AND nobody owns the histories -- both of which
    /// `rollbackIsExact(to:)` answers, because it refuses a device-owned
    /// history on its own. The cost is a re-prefill on the next turn, which is
    /// why this belongs on failure paths and nowhere else.
    public func rollbackOrReset(to positions: Int) {
        // The guard is "does anything still hold rows past the target", and the
        // obvious spelling of that (`committedPositions`, the MINIMUM over the
        // visits) answers "no" on the one path this exists for: a run that throws
        // at visit k leaves THAT visit exactly at the target, because it never
        // appended, while every visit before it ran ahead. `isConsistent` absorbs
        // the resulting disagreement on the next turn, since a resume refuses a
        // sequence whose visits disagree, so nothing answered wrongly; the repair
        // just never ran, which is what both drivers' comments promise it does.
        //
        // The token history belongs to the same question. It is the third counter
        // a cut has to trim, and the one `isConsistent` compares against the
        // visits, so a history past the target is a repair even when no visit is
        // ahead of it.
        guard visits.contains(where: { $0.committedPositions > positions })
                || tokenHistory.count > positions else { return }
        guard rollbackIsExact(to: positions) else {
            reset()
            return
        }
        rollback(to: positions)
    }

    public func reset() {
        for visit in visits { visit.reset() }
        tokenHistory.removeAll()
    }
}
