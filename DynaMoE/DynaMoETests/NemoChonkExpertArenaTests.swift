//
//  NemoChonkExpertArenaTests.swift
//  DynaMoE
//
//  Phase 5: the routed-expert arena, measured on the published checkpoint.
//
//  The arena's admission policy is LRU and its capacity is the caller's
//  budget; `NemoChonkExpertReuseTests` measured what reuse is available (2,048
//  slots -> 53.8% hit rate on the reference prompt). This gate measures what
//  the arena actually does: the hit rate it reaches and the time its `pread`s
//  take, on the real shard files.
//
//  Mixed: the arena's pure bookkeeping cases (pinning, one-shot fills,
//  identity, LRU order, slot geometry) run by default with no checkpoint. The
//  real-checkpoint cases load the 63 GB snapshot and run the 16-token
//  reference prompt through the device graph with the arena installed; they
//  are opt-in on /tmp/dynamoe_nemochonk_tool_turn.
//

import XCTest
import Metal
@testable import DynaMoE

final class NemoChonkExpertArenaTests: XCTestCase {

    static let optInMarker = "/tmp/dynamoe_nemochonk_tool_turn"
    static let tokens = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 21424, 4]

    private var engine: DynaMoeEngine?

    private func snapshot() throws -> URL {
        let hub = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(
                ".cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots"
            )
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: hub, includingPropertiesForKeys: nil
        ) else {
            throw XCTSkip("the NemoChonk hub directory is missing")
        }
        guard let snapshot = entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
            .first(where: {
                nemoChonkSnapshotIsComplete($0)
            }) else {
            throw XCTSkip("the NemoChonk snapshot is not downloaded")
        }
        return snapshot
    }

    /// The arena's geometry is the config's, and one slot is one expert's four
    /// tensors.
    func testTheSlotGeometryIsTheCheckpointsOwn() throws {
        let directory = try snapshot()
        let config = try NemoChonkConfig.decode(
            contentsOf: directory.appendingPathComponent("params.json")
        )
        let geometry = try XCTUnwrap(NemoChonkExpertSlotGeometry.make(config: config))
        XCTAssertEqual(geometry.w1WeightBytes, 4096 * 384)
        XCTAssertEqual(geometry.w1ScaleBytes, 4096 * 24)
        XCTAssertEqual(geometry.w2WeightBytes, 768 * 2048)
        XCTAssertEqual(geometry.w2ScaleBytes, 768 * 128)
        // 3,342,336 B per expert, the number the memory plan prices.
        XCTAssertEqual(geometry.slotBytes, 3_342_336)
    }

    /// Flipping the linear-lookup seam ON on a POPULATED arena must not make
    /// every miss refuse: the seam used to be a bare stored property, so the
    /// linear order stayed empty while every slot was occupied and `take` found
    /// no free slot and no victim.
    func testTheLinearLookupSeamRebuildsItsOrderOnAPopulatedArena() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("no Metal device")
        }
        let geometry = NemoChonkExpertSlotGeometry(
            w1WeightBytes: 64, w1ScaleBytes: 8, w2WeightBytes: 64, w2ScaleBytes: 8
        )
        let arena = try NemoChonkExpertArena(capacity: 2, geometry: geometry, device: device)
        // No shard files: the slot bookkeeping is what this test measures.
        arena.skipsExpertFill = true
        let reader = try NemoChonkArenaShardReader(urls: [], mappedShards: [:])
        // Fill both slots through the indexed path.
        for expert in 0..<2 {
            _ = try arena.slot(
                layer: 0, expert: expert,
                offsets: NemoChonkExpertOffsets(
                    w1WeightShard: 0, w1WeightOffset: 0,
                    w1ScaleShard: 0, w1ScaleOffset: 0,
                    w2WeightShard: 0, w2WeightOffset: 0,
                    w2ScaleShard: 0, w2ScaleOffset: 0
                ),
                reader: reader
            )
        }
        // Flip the seam on the populated arena: the order must be rebuilt from
        // the slot table, so the next miss evicts instead of refusing.
        arena.usesLinearLookup = true
        XCTAssertNoThrow(try arena.slot(
            layer: 0, expert: 2,
            offsets: NemoChonkExpertOffsets(
                w1WeightShard: 0, w1WeightOffset: 0,
                w1ScaleShard: 0, w1ScaleOffset: 0,
                w2WeightShard: 0, w2WeightOffset: 0,
                w2ScaleShard: 0, w2ScaleOffset: 0
            ),
            reader: reader
        ))
        XCTAssertNotNil(arena.resident(layer: 0, expert: 2))
    }

    /// Turning the linear-lookup seam OFF on a populated linear-run arena must
    /// resync the indexed arm's bookkeeping: `slotByPair`/`freeSlots` are only
    /// updated by the indexed arm, so they used to be stale and ownership was
    /// corrupt (a pair the linear arm had evicted still read as resident, and a
    /// slot it had reused read as free).
    func testTurningTheLinearLookupSeamOffResyncsTheIndexedArm() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("no Metal device")
        }
        let geometry = NemoChonkExpertSlotGeometry(
            w1WeightBytes: 64, w1ScaleBytes: 8, w2WeightBytes: 64, w2ScaleBytes: 8
        )
        let arena = try NemoChonkExpertArena(capacity: 2, geometry: geometry, device: device)
        arena.skipsExpertFill = true
        let reader = try NemoChonkArenaShardReader(urls: [], mappedShards: [:])
        let offsets = NemoChonkExpertOffsets(
            w1WeightShard: 0, w1WeightOffset: 0,
            w1ScaleShard: 0, w1ScaleOffset: 0,
            w2WeightShard: 0, w2WeightOffset: 0,
            w2ScaleShard: 0, w2ScaleOffset: 0
        )
        // Run the LINEAR arm: fill two slots, then a third that evicts one.
        arena.usesLinearLookup = true
        for expert in 0..<3 {
            _ = try arena.slot(layer: 0, expert: expert, offsets: offsets, reader: reader)
        }
        let residentBefore = (0..<3).filter { arena.isResident(layer: 0, expert: $0) }
        XCTAssertEqual(residentBefore.count, 2, "the linear arm holds two of three")
        // Flip the seam off: the indexed arm must see the SAME residents.
        arena.usesLinearLookup = false
        let residentAfter = (0..<3).filter { arena.isResident(layer: 0, expert: $0) }
        XCTAssertEqual(
            residentAfter, residentBefore,
            "the indexed arm's slotByPair was stale after the seam was turned off"
        )
        // And a miss on the indexed arm still evicts rather than refusing.
        XCTAssertNoThrow(try arena.slot(layer: 0, expert: 3, offsets: offsets, reader: reader))
        XCTAssertNotNil(arena.resident(layer: 0, expert: 3))
    }

    /// A `PendingFill` is one-shot and belongs to the arena that created it:
    /// finishing it twice or against another arena must not unpin unrelated
    /// slots, and an out-of-radix pair is refused rather than aliased.
    func testAFillCannotBeFinishedTwiceOrByAnotherArena() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("no Metal device")
        }
        let geometry = NemoChonkExpertSlotGeometry(
            w1WeightBytes: 64, w1ScaleBytes: 8, w2WeightBytes: 64, w2ScaleBytes: 8
        )
        let first = try NemoChonkExpertArena(capacity: 2, geometry: geometry, device: device)
        let second = try NemoChonkExpertArena(capacity: 2, geometry: geometry, device: device)
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("NemoChonkArena-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        let shard = directory.appendingPathComponent("shard.bin")
        try Data(count: geometry.slotBytes * 2).write(to: shard)
        let reader = try NemoChonkArenaShardReader(urls: [shard], mappedShards: [:])
        let offsets = NemoChonkExpertOffsets(
            w1WeightShard: 0, w1WeightOffset: 0,
            w1ScaleShard: 0, w1ScaleOffset: geometry.w1WeightBytes,
            w2WeightShard: 0, w2WeightOffset: geometry.w1WeightBytes + geometry.w1ScaleBytes,
            w2ScaleShard: 0,
            w2ScaleOffset: geometry.w1WeightBytes + geometry.w1ScaleBytes + geometry.w2WeightBytes
        )
        let fill = try XCTUnwrap(first.beginPrefill(
            layer: 0, experts: [0, 1], offsets: { _ in offsets }, reader: reader
        ))
        XCTAssertThrowsError(try second.finishPrefill(fill)) { error in
            XCTAssertEqual(error as? NemoChonkArenaError, .fillBelongsToAnotherArena)
        }
        // A foreign arena's attempt must not have consumed the fill: this arena
        // can still finish it, and the slots become resident.
        try first.finishPrefill(fill)
        XCTAssertNotNil(first.resident(layer: 0, expert: 0))
        XCTAssertNotNil(first.resident(layer: 0, expert: 1))
        XCTAssertThrowsError(try first.finishPrefill(fill)) { error in
            XCTAssertEqual(error as? NemoChonkArenaError, .fillAlreadyFinished)
        }
        XCTAssertNil(second.resident(layer: 0, expert: 0))
        // An out-of-radix pair is refused by name, never aliased onto another
        // pair's key.
        XCTAssertNil(first.resident(layer: -1, expert: 0))
        XCTAssertNil(first.resident(layer: 0, expert: 65_536))
        XCTAssertThrowsError(try first.slot(
            layer: -1, expert: 0, offsets: offsets, reader: reader
        )) { error in
            XCTAssertEqual(
                error as? NemoChonkArenaError, .pairNotRepresentable(layer: -1, expert: 0)
            )
        }
        XCTAssertThrowsError(try first.slot(
            layer: 0, expert: 65_536, offsets: offsets, reader: reader
        )) { error in
            XCTAssertEqual(
                error as? NemoChonkArenaError, .pairNotRepresentable(layer: 0, expert: 65_536)
            )
        }
    }

    /// A slot a background fill has PINNED is not reported as resident until
    /// the bytes land: `resident` used to answer the slot as soon as `take`
    /// named it, so a concurrent lookup could read another expert's weights.
    func testAPinnedSlotIsNotReportedAsResident() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("no Metal device")
        }
        let geometry = NemoChonkExpertSlotGeometry(
            w1WeightBytes: 64, w1ScaleBytes: 8, w2WeightBytes: 64, w2ScaleBytes: 8
        )
        let arena = try NemoChonkExpertArena(capacity: 2, geometry: geometry, device: device)
        // A real shard file, so `beginPrefill` actually reserves (with
        // `skipsExpertFill` on it returns nil and unpins).
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("NemoChonkArena-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        let shard = directory.appendingPathComponent("shard.bin")
        try Data(count: geometry.slotBytes * 2).write(to: shard)
        let reader = try NemoChonkArenaShardReader(urls: [shard], mappedShards: [:])
        let offsets = NemoChonkExpertOffsets(
            w1WeightShard: 0, w1WeightOffset: 0,
            w1ScaleShard: 0, w1ScaleOffset: geometry.w1WeightBytes,
            w2WeightShard: 0, w2WeightOffset: geometry.w1WeightBytes + geometry.w1ScaleBytes,
            w2ScaleShard: 0,
            w2ScaleOffset: geometry.w1WeightBytes + geometry.w1ScaleBytes + geometry.w2WeightBytes
        )
        // A reservation that has not finished: the slot is pinned, not resident.
        let fill = try XCTUnwrap(arena.beginPrefill(
            layer: 0, experts: [0], offsets: { _ in offsets }, reader: reader
        ))
        XCTAssertNil(
            arena.resident(layer: 0, expert: 0),
            "a pinned slot's bytes have not landed, so it is not resident"
        )
        XCTAssertFalse(arena.isResident(layer: 0, expert: 0))
        // A second reservation for the SAME pair must not take a second slot.
        XCTAssertNil(arena.beginPrefill(
            layer: 0, experts: [0], offsets: { _ in offsets }, reader: reader
        ))
        // Once the fill finishes, it is resident.
        try arena.finishPrefill(fill)
        XCTAssertNotNil(arena.resident(layer: 0, expert: 0))
    }

    /// The fill's OWNER can look its reservation up on the fill, and nobody
    /// else can.
    ///
    /// `resident` answers nil for a pinned slot on purpose (its bytes have not
    /// landed), and `take` refuses a pair that already has a slot, so the
    /// overlapped-fill path -- which reserves the block's slots in
    /// `beginPrefill` and then resolves the SAME pairs' banks while the read is
    /// still landing -- used to throw `pairPinned` on its own reservation.
    /// `reservedSlot(_:layer:expert:)` is the lookup that answers it, and it
    /// takes the fill VALUE, so a thread that does not hold the fill cannot ask
    /// for a pinned slot.
    func testAFillsOwnerFindsItsOwnReservationAndNobodyElseDoes() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("no Metal device")
        }
        let geometry = NemoChonkExpertSlotGeometry(
            w1WeightBytes: 64, w1ScaleBytes: 8, w2WeightBytes: 64, w2ScaleBytes: 8
        )
        let arena = try NemoChonkExpertArena(capacity: 4, geometry: geometry, device: device)
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("NemoChonkArena-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        let shard = directory.appendingPathComponent("shard.bin")
        try Data(count: geometry.slotBytes * 4).write(to: shard)
        let reader = try NemoChonkArenaShardReader(urls: [shard], mappedShards: [:])
        let offsets = NemoChonkExpertOffsets(
            w1WeightShard: 0, w1WeightOffset: 0,
            w1ScaleShard: 0, w1ScaleOffset: geometry.w1WeightBytes,
            w2WeightShard: 0, w2WeightOffset: geometry.w1WeightBytes + geometry.w1ScaleBytes,
            w2ScaleShard: 0,
            w2ScaleOffset: geometry.w1WeightBytes + geometry.w1ScaleBytes + geometry.w2WeightBytes
        )
        let fill = try XCTUnwrap(arena.beginPrefill(
            layer: 0, experts: [0, 1], offsets: { _ in offsets }, reader: reader
        ))
        // The owner finds both reservations, and they are distinct slots.
        let first = try XCTUnwrap(arena.reservedSlot(fill, layer: 0, expert: 0))
        let second = try XCTUnwrap(arena.reservedSlot(fill, layer: 0, expert: 1))
        XCTAssertNotEqual(first, second)
        // A pair the fill did not reserve answers nil, not a slot.
        XCTAssertNil(arena.reservedSlot(fill, layer: 0, expert: 2))
        XCTAssertNil(arena.reservedSlot(fill, layer: 1, expert: 0))
        // The rest of the arena still refuses the pinned pairs: a reader that
        // is not the fill must not see the bytes, and must not take a second
        // slot for a pair that already owns one.
        XCTAssertNil(arena.resident(layer: 0, expert: 0))
        XCTAssertFalse(arena.isResident(layer: 0, expert: 0))
        XCTAssertThrowsError(try arena.slot(
            layer: 0, expert: 0, offsets: offsets, reader: reader
        )) { error in
            XCTAssertEqual(
                error as? NemoChonkArenaError, .pairPinned(layer: 0, expert: 0),
                "a pinned pair must refuse a second slot, not take one"
            )
        }
        // Once the fill lands, the same slots are resident and the fill's own
        // answer is unchanged.
        try arena.finishPrefill(fill)
        XCTAssertEqual(arena.resident(layer: 0, expert: 0), first)
        XCTAssertEqual(arena.resident(layer: 0, expert: 1), second)
        XCTAssertEqual(arena.reservedSlot(fill, layer: 0, expert: 0), first)
    }

    /// A `PendingFill` is a VALUE that outlives `finishPrefill`, so its table
    /// can name a slot the arena has since evicted and handed to another
    /// expert. `reservedSlot` must not hand that slot back -- and the `touch`
    /// it does must not corrupt the LRU list.
    ///
    /// Production joins the fill before the function returns so this is not
    /// reachable today, but the API is public and the fill is a value.
    func testAStaleFillDoesNotAnswerAnotherExpertsSlot() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("no Metal device")
        }
        let geometry = NemoChonkExpertSlotGeometry(
            w1WeightBytes: 64, w1ScaleBytes: 8, w2WeightBytes: 64, w2ScaleBytes: 8
        )
        // Two slots, so the second fill evicts the first fill's slot.
        let arena = try NemoChonkExpertArena(capacity: 2, geometry: geometry, device: device)
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("NemoChonkArena-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        let shard = directory.appendingPathComponent("shard.bin")
        try Data(count: geometry.slotBytes * 4).write(to: shard)
        let reader = try NemoChonkArenaShardReader(urls: [shard], mappedShards: [:])
        let offsets = NemoChonkExpertOffsets(
            w1WeightShard: 0, w1WeightOffset: 0,
            w1ScaleShard: 0, w1ScaleOffset: geometry.w1WeightBytes,
            w2WeightShard: 0, w2WeightOffset: geometry.w1WeightBytes + geometry.w1ScaleBytes,
            w2ScaleShard: 0,
            w2ScaleOffset: geometry.w1WeightBytes + geometry.w1ScaleBytes + geometry.w2WeightBytes
        )
        let first = try XCTUnwrap(arena.beginPrefill(
            layer: 0, experts: [0], offsets: { _ in offsets }, reader: reader
        ))
        let slot = try XCTUnwrap(arena.reservedSlot(first, layer: 0, expert: 0))
        try arena.finishPrefill(first)
        XCTAssertEqual(arena.reservedSlot(first, layer: 0, expert: 0), slot)

        // Fill the other slot, then evict the first fill's slot by taking a
        // third pair: capacity is 2, so the LRU tail (the first fill's slot,
        // touched above) is the victim.
        try arena.prefill(layer: 0, experts: [1], offsets: { _ in offsets }, reader: reader)
        try arena.prefill(layer: 0, experts: [2], offsets: { _ in offsets }, reader: reader)
        // The stale fill's slot now belongs to another expert, so the lookup
        // answers nil rather than that expert's bytes.
        XCTAssertNil(
            arena.reservedSlot(first, layer: 0, expert: 0),
            "a stale fill must not answer a slot that has moved on"
        )
        // And the LRU list is intact: the two live pairs are still resident and
        // the arena still evicts rather than refusing every miss.
        XCTAssertNotNil(arena.resident(layer: 0, expert: 2))
        XCTAssertNotNil(arena.resident(layer: 0, expert: 1))
        XCTAssertNoThrow(try arena.prefill(
            layer: 0, experts: [3], offsets: { _ in offsets }, reader: reader
        ))
    }

    /// A segmented Metal shard's catalog offset is segment-relative;
    /// `NemoChonkExpertOffsets.resolve` adds the shard's file origin back so
    /// the arena's `pread` addresses the FILE.
    func testResolveAddsTheShardFileOrigin() throws {
        let catalog = NemoChonkWeightCatalog(mainFile: [
            NemoChonkTensorRef(
                name: "layers.0.experts.7.w1.weight", shardIndex: 3, byteOffset: 100,
                byteLength: 64, dtype: "U8", shape: [4, 16]
            ),
            NemoChonkTensorRef(
                name: "layers.0.experts.7.w1.weight_scale", shardIndex: 3, byteOffset: 200,
                byteLength: 4, dtype: "U8", shape: [4, 1]
            ),
            NemoChonkTensorRef(
                name: "layers.0.experts.7.w2.weight", shardIndex: 4, byteOffset: 300,
                byteLength: 64, dtype: "U8", shape: [4, 16]
            ),
            NemoChonkTensorRef(
                name: "layers.0.experts.7.w2.weight_scale", shardIndex: 4, byteOffset: 400,
                byteLength: 4, dtype: "U8", shape: [4, 1]
            ),
        ])
        let plain = try XCTUnwrap(
            NemoChonkExpertOffsets.resolve(layer: 0, expert: 7, catalog: catalog)
        )
        XCTAssertEqual(plain.w1WeightOffset, 100)
        XCTAssertEqual(plain.w2ScaleOffset, 400)

        let shifted = try XCTUnwrap(NemoChonkExpertOffsets.resolve(
            layer: 0, expert: 7, catalog: catalog,
            shardFileOrigins: [3: 1_000, 4: 2_000]
        ))
        XCTAssertEqual(shifted.w1WeightShard, 3)
        XCTAssertEqual(shifted.w1WeightOffset, 1_100)
        XCTAssertEqual(shifted.w1ScaleOffset, 1_200)
        XCTAssertEqual(shifted.w2WeightShard, 4)
        XCTAssertEqual(shifted.w2WeightOffset, 2_300)
        XCTAssertEqual(shifted.w2ScaleOffset, 2_400)

        // An offset that cannot be represented is refused rather than trapped.
        let huge = NemoChonkWeightCatalog(mainFile: [
            NemoChonkTensorRef(
                name: "layers.0.experts.7.w1.weight", shardIndex: 3, byteOffset: UInt64.max,
                byteLength: 64, dtype: "U8", shape: [4, 16]
            ),
            NemoChonkTensorRef(
                name: "layers.0.experts.7.w1.weight_scale", shardIndex: 3, byteOffset: 200,
                byteLength: 4, dtype: "U8", shape: [4, 1]
            ),
            NemoChonkTensorRef(
                name: "layers.0.experts.7.w2.weight", shardIndex: 4, byteOffset: 300,
                byteLength: 64, dtype: "U8", shape: [4, 16]
            ),
            NemoChonkTensorRef(
                name: "layers.0.experts.7.w2.weight_scale", shardIndex: 4, byteOffset: 400,
                byteLength: 4, dtype: "U8", shape: [4, 1]
            ),
        ])
        XCTAssertNil(NemoChonkExpertOffsets.resolve(
            layer: 0, expert: 7, catalog: huge, shardFileOrigins: [3: 1]
        ))
    }

    /// A `PendingFill` keeps its arena -- and therefore the slot buffer its raw
    /// destination pointers point into -- alive. An identity by address could
    /// be reused after deallocation; a retained arena cannot be.
    func testAPendingFillKeepsItsArenaAlive() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("no Metal device")
        }
        let geometry = NemoChonkExpertSlotGeometry(
            w1WeightBytes: 64, w1ScaleBytes: 8, w2WeightBytes: 64, w2ScaleBytes: 8
        )
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("NemoChonkArena-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        let shard = directory.appendingPathComponent("shard.bin")
        try Data(count: geometry.slotBytes * 2).write(to: shard)
        let reader = try NemoChonkArenaShardReader(urls: [shard], mappedShards: [:])
        let offsets = NemoChonkExpertOffsets(
            w1WeightShard: 0, w1WeightOffset: 0,
            w1ScaleShard: 0, w1ScaleOffset: geometry.w1WeightBytes,
            w2WeightShard: 0, w2WeightOffset: geometry.w1WeightBytes + geometry.w1ScaleBytes,
            w2ScaleShard: 0,
            w2ScaleOffset: geometry.w1WeightBytes + geometry.w1ScaleBytes + geometry.w2WeightBytes
        )
        weak var weakArena: NemoChonkExpertArena?
        var held: NemoChonkExpertArena.PendingFill?
        do {
            let arena = try NemoChonkExpertArena(capacity: 2, geometry: geometry, device: device)
            weakArena = arena
            held = try XCTUnwrap(arena.beginPrefill(
                layer: 0, experts: [0], offsets: { _ in offsets }, reader: reader
            ))
            XCTAssertTrue(held?.arena === arena)
        }
        XCTAssertNotNil(
            weakArena,
            "the fill must hold the arena that owns the slot buffer it writes into"
        )
        held = nil
        XCTAssertNil(weakArena, "and release it when the fill is gone")
    }

    /// A block that cannot reserve every expert because the arena is full of
    /// pinned slots is counted as a truncated fill, not silently dropped.
    func testAFillBlockedByPinnedSlotsCountsAsTruncated() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("no Metal device")
        }
        let geometry = NemoChonkExpertSlotGeometry(
            w1WeightBytes: 64, w1ScaleBytes: 8, w2WeightBytes: 64, w2ScaleBytes: 8
        )
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("NemoChonkArena-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        let shard = directory.appendingPathComponent("shard.bin")
        try Data(count: geometry.slotBytes * 2).write(to: shard)
        let reader = try NemoChonkArenaShardReader(urls: [shard], mappedShards: [:])
        let offsets = NemoChonkExpertOffsets(
            w1WeightShard: 0, w1WeightOffset: 0,
            w1ScaleShard: 0, w1ScaleOffset: geometry.w1WeightBytes,
            w2WeightShard: 0, w2WeightOffset: geometry.w1WeightBytes + geometry.w1ScaleBytes,
            w2ScaleShard: 0,
            w2ScaleOffset: geometry.w1WeightBytes + geometry.w1ScaleBytes + geometry.w2WeightBytes
        )
        let arena = try NemoChonkExpertArena(capacity: 1, geometry: geometry, device: device)
        let pin = try XCTUnwrap(arena.beginPrefill(
            layer: 0, experts: [0], offsets: { _ in offsets }, reader: reader
        ))
        XCTAssertNil(arena.beginPrefill(
            layer: 0, experts: [1], offsets: { _ in offsets }, reader: reader
        ))
        XCTAssertEqual(
            arena.statistics.truncatedFills, 1,
            "a fill that could not reserve every expert must be counted"
        )
        try arena.finishPrefill(pin)
        XCTAssertNotNil(arena.resident(layer: 0, expert: 0))
    }

    /// The arena, measured on the published checkpoint: hit rate and pread
    /// time over the 16-token reference prompt.
    func testTheArenaMeasuresItsHitRateAndPreadTime() throws {
        guard FileManager.default.fileExists(atPath: Self.optInMarker) else {
            throw XCTSkip("opt-in: touch \(Self.optInMarker) to run the real-checkpoint gate")
        }
        let directory = try snapshot()
        let engine = try DynaMoeEngine(filePath: directory.path)
        self.engine = engine
        let summary = try engine.getSummary()
        let config = try NemoChonkConfig.decode(
            contentsOf: directory.appendingPathComponent("params.json")
        )
        let catalog = NemoChonkWeightCatalog(metadata: summary.tensors)
        guard let device = MTLCreateSystemDefaultDevice(),
              let library = device.makeDefaultLibrary(),
              let queue = device.makeCommandQueue() else {
            throw XCTSkip("no Metal device")
        }
        let segmented = try InferenceEngine.segmentShardsForMetal(
            summary, maxBufferLength: UInt64(device.maxBufferLength)
        )
        var buffers: [UInt32: MTLBuffer] = [:]
        for shard in segmented.shards {
            let length = Int(shard.length)
            guard length > 0, length <= Int(device.maxBufferLength),
                  let pointer = UnsafeMutableRawPointer(bitPattern: UInt(shard.baseAddress)),
                  let buffer = device.makeBuffer(
                      bytesNoCopy: pointer, length: length, options: .storageModeShared,
                      deallocator: nil
                  ) else { continue }
            buffers[shard.index] = buffer
        }
        // The shard files, in shard-index order, for the arena's pread.
        let shardURLs = summary.shards.sorted { $0.index < $1.index }
            .map { directory.appendingPathComponent($0.filename) }

        let forward = try NemoChonkMetalForward(
            config: config, catalog: catalog, shardBuffers: buffers,
            device: device, commandQueue: queue, library: library, maxPositions: 64
        )
        // 2,048 slots is the capacity the reuse measurement says pays (53.8%).
        try forward.installExpertArena(capacity: 2048, shardURLs: shardURLs)
        let arena = try XCTUnwrap(forward.expertArena)

        let started = CFAbsoluteTimeGetCurrent()
        for (position, token) in Self.tokens.enumerated() {
            _ = try forward.forwardToken(token, position: position)
        }
        let elapsed = CFAbsoluteTimeGetCurrent() - started
        let stats = arena.statistics
        print("🔎 [nemochonk arena] \(arena.describe())")
        print(String(format: "🔎 [nemochonk arena] 16 tokens in %.2f s (%.2f s/token)", elapsed, elapsed / 16))
        XCTAssertGreaterThan(stats.hits, 0, "the arena never hit: the reuse measurement says it should")
        XCTAssertGreaterThan(stats.bytesRead, 0, "the arena read nothing")
        // The reuse measurement (NemoChonkExpertReuseTests) says an LRU of
        // 2,048 slots gets 53.8% on this prompt. The arena is a plain LRU, so
        // it must reach the same rate.
        XCTAssertGreaterThanOrEqual(
            stats.hitRate, 0.50,
            "hit rate \(stats.hitRate) is below the measured 53.8%"
        )

        // The arena is a RESIDENCY layer, not a different graph: the same 16
        // tokens through the same executor with no arena must produce the same
        // logits. A slot read at the wrong offset would be a plausible number,
        // so this is the gate that catches it.
        let bare = try NemoChonkMetalForward(
            config: config, catalog: catalog, shardBuffers: buffers,
            device: device, commandQueue: queue, library: library, maxPositions: 64
        )
        var arenaLogits: [Float] = []
        var bareLogits: [Float] = []
        forward.reset()
        for (position, token) in Self.tokens.enumerated() {
            arenaLogits = try forward.forwardToken(token, position: position)
        }
        for (position, token) in Self.tokens.enumerated() {
            bareLogits = try bare.forwardToken(token, position: position)
        }
        var worst: Float = 0
        XCTAssertEqual(arenaLogits.count, bareLogits.count, "arenaLogits and bareLogits differ in length")
        for i in 0..<min(arenaLogits.count, bareLogits.count) {

            worst = nemoWorstMagnitude(worst, abs(arenaLogits[i] - bareLogits[i]))
        }
        print("🔎 [nemochonk arena] arena vs bare logits max abs \(worst)")
        XCTAssertEqual(worst, 0, "the arena path and the mmap path must be the same bytes")
    }
}
