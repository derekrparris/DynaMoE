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
//  Opt-in: it loads the 63 GB checkpoint and runs the 16-token reference
//  prompt through the device graph with the arena installed.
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
                FileManager.default.fileExists(atPath: $0.appendingPathComponent("params.json").path)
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
        for i in 0..<min(arenaLogits.count, bareLogits.count) {
            worst = max(worst, abs(arenaLogits[i] - bareLogits[i]))
        }
        print("🔎 [nemochonk arena] arena vs bare logits max abs \(worst)")
        XCTAssertEqual(worst, 0, "the arena path and the mmap path must be the same bytes")
    }
}
