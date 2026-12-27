//
//  NemoChonkMemoryPlanTests.swift
//  DynaMoE
//
//  Phase 5: where a Mistral 5 Nano turn's bytes go. The arithmetic is pure;
//  the published-checkpoint cases read the snapshot's own catalog.
//

import XCTest
@testable import DynaMoE

final class NemoChonkMemoryPlanTests: XCTestCase {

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
                FileManager.default.fileExists(atPath: $0.appendingPathComponent("params.json").path)
            }) else {
            throw XCTSkip("the NemoChonk snapshot is not downloaded")
        }
        return snapshot
    }

    private func publishedConfig() throws -> NemoChonkConfig {
        try NemoChonkConfig.decode(
            contentsOf: try snapshot().appendingPathComponent("params.json")
        )
    }

    /// The published checkpoint's plan, from its own catalog.
    private func publishedPlan() throws -> NemoChonkMemoryPlan {
        let directory = try snapshot()
        let engine = try DynaMoeEngine(filePath: directory.path)
        let summary = try engine.getSummary()
        let catalog = NemoChonkWeightCatalog(metadata: summary.tensors)
        let config = try publishedConfig()
        let plan = NemoChonkMemoryPlan.make(config: config, catalog: catalog, contextLength: 32_768)
        withExtendedLifetime(engine) {}
        return plan
    }

    // MARK: - The published checkpoint

    func testThePublishedPlanPricesTheHostForm() throws {
        let plan = try publishedPlan()
        XCTAssertNil(plan.refusal)
        XCTAssertEqual(plan.contextLength, 32_768)
        // 8 sparse blocks x 2 (K and V) x 1 KV head x 256 x 4 bytes = 16,384,
        // plus the indexer's own K row: 8 x 128 x 4 = 4,096.
        XCTAssertEqual(plan.bytesPerPosition, 20_480)
        // 32 GDP blocks x (recurrent + convolution history).
        XCTAssertEqual(plan.fixedStateBytes, 31_653_888)
        // The plan document quotes DECIMAL GB (10^9); the code divides by GiB
        // (2^30), which is the unit the load log prints. 9.453 GiB = 10.15 GB.
        let denseGiB = Double(plan.denseWeightBytes) / 1_073_741_824
        XCTAssertEqual(denseGiB, 9.453, accuracy: 0.05, "dense \(denseGiB) GiB")
        XCTAssertEqual(denseGiB * 1.073_741_824, 10.15, accuracy: 0.05, "dense in decimal GB")
        // 44.625 GiB = 47.92 GB of routed experts.
        let routedGiB = Double(plan.routedExpertBytes) / 1_073_741_824
        XCTAssertEqual(routedGiB, 44.625, accuracy: 0.1, "routed \(routedGiB) GiB")
        XCTAssertEqual(routedGiB * 1.073_741_824, 47.92, accuracy: 0.1, "routed in decimal GB")
        // One expert's slot: w1 (4096 x 384 packed) + w2 (768 x 2048 packed)
        // plus both scale banks. 44.625 GiB / (512 x 28) experts.
        XCTAssertEqual(plan.bytesPerExpertSlot, 3_342_336)
        // The unembedding: 262,144 x 3,072 BF16.
        XCTAssertEqual(plan.headWeightBytes, 1_610_612_736)
        // The MXFP8 weights' converted BF16 buffers: 112 tensors, 2.61 GB.
        // They are real allocations the device graph holds for the session, so
        // the plan charges them as a fixed term.
        // 2.30 GiB / 2.47 GB: the plan's catalog walk covers the REQUIRED
        // tensors, so the MTP head's own `mtp_linear.qscale_weight` (0.035 GiB)
        // is not in it -- the MTP head is a sidecar the text turn never reads.
        XCTAssertEqual(
            Double(plan.convertedWeightBytes) / 1_073_741_824, 2.2969, accuracy: 0.02,
            "converted \(plan.convertedWeightBytes) B"
        )
        XCTAssertEqual(
            Double(plan.convertedWeightBytes) / 1_000_000_000, 2.466, accuracy: 0.02
        )
        // The vision tower and the MTP head are sidecars.
        XCTAssertEqual(
            Double(plan.visionWeightBytes) / 1_073_741_824 * 1.073_741_824, 3.339, accuracy: 0.05
        )
        XCTAssertEqual(
            Double(plan.mtpWeightBytes) / 1_073_741_824 * 1.073_741_824, 1.878, accuracy: 0.05
        )
    }

    func testTheGrowingCacheIsTheHostRowsTimesTheContext() throws {
        let plan = try publishedPlan()
        XCTAssertEqual(plan.cacheBytes(positions: 32_768), 32_768 * 20_480)
        XCTAssertEqual(plan.cacheBytes, 32_768 * 20_480)
        XCTAssertEqual(plan.cacheBytes(positions: 0), 0)
    }

    func testTheFixedBytesAreTheCacheTheStateAndTheDenseWeights() throws {
        let plan = try publishedPlan()
        XCTAssertEqual(
            plan.fixedBytes(positions: 100),
            100 * 20_480 + plan.fixedStateBytes + plan.denseWeightBytes
                + plan.convertedWeightBytes
        )
        XCTAssertEqual(plan.fixedBytes, plan.fixedBytes(positions: 32_768))
    }

    func testRequiredBytesAddsTheArena() throws {
        let plan = try publishedPlan()
        XCTAssertEqual(
            plan.requiredBytes(expertSlots: 10),
            plan.fixedBytes + 10 * plan.bytesPerExpertSlot
        )
        XCTAssertEqual(
            plan.requiredBytes(expertSlots: 0),
            plan.fixedBytes + plan.bytesPerExpertSlot,
            "a zero slot count is one slot, not an arena of nothing"
        )
    }

    // MARK: - Affordability

    func testTheAffordableContextIsClampedToTheCeiling() throws {
        let plan = try publishedPlan()
        // A budget far past the ceiling answers the ceiling.
        XCTAssertEqual(plan.affordableContextLength(budgetGB: 1_000_000), 32_768)
        // A budget of zero answers the floor.
        XCTAssertEqual(plan.affordableContextLength(budgetGB: 0), 1)
        // NaN is not "past the ceiling": it is a budget nobody computed.
        XCTAssertEqual(plan.affordableContextLength(budgetGB: .nan), 1)
        // A finite budget: the dense weights are not charged (the caller
        // already took them off the top), so the answer is the rows the budget
        // affords after the fixed state and the converted MXFP8 buffers. 2.6 GB
        // is chosen so the answer lands strictly inside [1, contextLength]:
        // the converted buffers alone are 2.30 GiB, so a 0.5 GB budget now
        // affords nothing and answers the floor.
        let budgetGB = 2.6
        let expected = Int(
            (budgetGB * 1_073_741_824 - Double(plan.fixedStateBytes)
                - Double(plan.convertedWeightBytes)) / Double(plan.bytesPerPosition)
        )
        XCTAssertGreaterThan(expected, 1)
        XCTAssertLessThan(expected, plan.contextLength)
        XCTAssertEqual(plan.affordableContextLength(budgetGB: budgetGB), expected)
    }

    func testTheAffordableExpertSlotsAreABinarySearchOverRequiredBytes() throws {
        let plan = try publishedPlan()
        let physicalGB = 128.0
        let slots = plan.affordableExpertSlots(physicalGB: physicalGB)
        // 60% of 128 GB is 76.8 GB; the fixed terms at 32,768 positions are
        // ~0.67 GB of cache + 0.03 GB of state + 10.15 GB dense = ~10.85 GB,
        // leaving ~65.9 GB for slots of 3.19 MB each -> ~20,700.
        XCTAssertGreaterThan(slots, 10_000)
        XCTAssertLessThan(slots, 30_000)
        XCTAssertLessThanOrEqual(
            Double(plan.requiredBytes(expertSlots: slots)),
            physicalGB * 0.6 * 1_073_741_824
        )
        XCTAssertGreaterThan(
            Double(plan.requiredBytes(expertSlots: slots + 1)),
            physicalGB * 0.6 * 1_073_741_824
        )
        // A machine that cannot hold the fixed terms answers the floor.
        XCTAssertEqual(plan.affordableExpertSlots(physicalGB: 0.01), 1)
    }

    /// The arena's capacity is the measured saturation point, not the plan's
    /// 21,425 slots: past 2,048 the arena reads the same bytes and costs more,
    /// and 21,425 (71.6 GB) alongside the 63 GB of mapped shards failed the
    /// first engine turn with an out-of-memory command buffer.
    func testTheArenaCapacityIsCappedAtItsMeasuredSaturation() throws {
        let plan = try publishedPlan()
        let planned = plan.affordableExpertSlots(physicalGB: 128)
        XCTAssertGreaterThan(planned, NemoChonkArenaCapacity.measuredSaturationSlots)
        let slots = NemoChonkArenaCapacity.slots(
            planned: planned, ceilingSlots: 24_000, minimum: 10
        )
        XCTAssertEqual(slots, NemoChonkArenaCapacity.measuredSaturationSlots)
        // A machine that cannot afford the saturation point gets what it can.
        XCTAssertEqual(
            NemoChonkArenaCapacity.slots(planned: 512, ceilingSlots: 24_000, minimum: 10),
            512
        )
        // The ceiling wins over the plan.
        XCTAssertEqual(
            NemoChonkArenaCapacity.slots(planned: 21_425, ceilingSlots: 100, minimum: 10),
            100
        )
        // The floor is one visit's routing: below it the arena would alias two
        // experts of one block onto one slot.
        XCTAssertEqual(
            NemoChonkArenaCapacity.slots(planned: 1, ceilingSlots: 24_000, minimum: 10),
            10
        )
        // An override is honoured, still held under the ceiling.
        XCTAssertEqual(
            NemoChonkArenaCapacity.slots(
                planned: 21_425, ceilingSlots: 24_000, override: 4096, minimum: 10
            ),
            4096
        )
        XCTAssertEqual(
            NemoChonkArenaCapacity.slots(
                planned: 21_425, ceilingSlots: 100, override: 4096, minimum: 10
            ),
            100
        )
        XCTAssertTrue(NemoChonkArenaCapacity.holdsOneVisit(ceilingSlots: 10, minimum: 10))
        XCTAssertFalse(NemoChonkArenaCapacity.holdsOneVisit(ceilingSlots: 9, minimum: 10))
    }

    func testTheDescriptionNamesEveryTerm() throws {
        let plan = try publishedPlan()
        let line = plan.describe(expertSlots: 100)
        for term in ["position", "KV", "fixed state", "dense", "routed experts", "head", "vision", "mtp"] {
            XCTAssertTrue(line.contains(term), "\(term) missing from: \(line)")
        }
    }
}
