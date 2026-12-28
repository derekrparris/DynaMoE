//
//  NemoChonkExpertReuseTests.swift
//  DynaMoE
//
//  Phase 5: how much a routed-expert cache would pay. A position touches 280
//  experts (10 of 512 x 28 MoE blocks); the host forward dequantizes each one
//  per position, and `expertMatrix` is 76% of a position's time. This measures
//  the reuse ACROSS positions on the published checkpoint: the hit rate of an
//  LRU cache of N experts over a 16-token sequence.
//
//  OPT-IN: ~30 s of host forward on the 16-token reference prompt.
//

import XCTest
import Metal
@testable import DynaMoE

final class NemoChonkExpertReuseTests: XCTestCase {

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

    /// The reference 16-token v15 prefix for "Hello".
    private let referenceTokens = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449,
                                   1557, 1418, 34037, 23665, 37, 3, 21424, 4]

    /// The hit rate of an LRU cache of `capacity` experts over the sequence's
    /// selections, in order.
    private func lruHitRate(_ selections: [[(block: Int, expert: Int)]], capacity: Int) -> Double {
        var cache: [(block: Int, expert: Int)] = []
        var hits = 0
        var total = 0
        for position in selections {
            for item in position {
                total += 1
                if let index = cache.firstIndex(where: { $0.block == item.block && $0.expert == item.expert }) {
                    hits += 1
                    cache.remove(at: index)
                    cache.append(item)
                } else {
                    cache.append(item)
                    if cache.count > capacity { cache.removeFirst() }
                }
            }
        }
        return total > 0 ? Double(hits) / Double(total) : 0
    }

    /// Measures the reuse: prints the hit rate for several cache sizes.
    ///
    /// OPT-IN: ~30 s of host forward.
    func testWhatAnExpertCacheWouldPay() throws {
        guard FileManager.default.fileExists(atPath: "/tmp/dynamoe_nemochonk_tool_turn") else {
            throw XCTSkip("opt-in: touch /tmp/dynamoe_nemochonk_tool_turn")
        }
        let directory = try snapshot()
        let config = try NemoChonkConfig.decode(
            contentsOf: directory.appendingPathComponent("params.json")
        )
        let engine = try DynaMoeEngine(filePath: directory.path)
        let summary = try engine.getSummary()
        let catalog = NemoChonkWeightCatalog(metadata: summary.tensors)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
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
        let source = NemoChonkSnapshotWeights(
            config: config, catalog: catalog, shardBuffers: buffers
        )
        let forward = NemoChonkCPUForward(
            config: config, weights: source,
            options: NemoChonkForwardOptions(maxPositions: 64)
        )
        // Record every position's router selections.
        var selections: [[(block: Int, expert: Int)]] = []
        var current: [(block: Int, expert: Int)] = []
        forward.onRouterSelected = { block, experts, _ in
            for expert in experts { current.append((block, expert)) }
        }
        for (position, token) in referenceTokens.enumerated() {
            current = []
            _ = try forward.forwardToken(token, position: position)
            selections.append(current)
        }
        let total = selections.reduce(0) { $0 + $1.count }
        print("🔎 [nemochonk reuse] \(selections.count) positions, \(total) selections, "
            + "\(Set(selections.flatMap { $0.map { "\($0.block):\($0.expert)" } }).count) distinct")
        for capacity in [0, 64, 256, 512, 1024, 2048, 4096, 8192] {
            let rate = lruHitRate(selections, capacity: capacity)
            print("🔎 [nemochonk reuse] LRU \(capacity) slots: \(String(format: "%.1f", rate * 100))% hit")
        }
        // Every position routes to `num_experts_per_tok` experts in each MoE
        // block: the seam must have fired for all of them, or the measured
        // hit rate is over a partial selection.
        let expectedPerPosition = config.moeBlockIndices.count * config.moe.numExpertsPerTok
        XCTAssertEqual(selections.count, referenceTokens.count)
        for (position, selection) in selections.enumerated() {
            XCTAssertEqual(
                selection.count, expectedPerPosition,
                "position \(position) routed \(selection.count) experts, expected "
                    + "\(config.moeBlockIndices.count) MoE blocks x \(config.moe.numExpertsPerTok)"
            )
        }
        XCTAssertGreaterThan(total, 0)
        XCTAssertEqual(total, selections.count * expectedPerPosition)
        withExtendedLifetime(engine) {}
    }

    /// How much expert reuse a BLOCK of eight positions has.
    ///
    /// The dense half of the graph now runs once per block of eight positions
    /// (`forwardBlock`). The routed experts still run per position: each
    /// position routes to its own ten of 512. If a block's eight positions
    /// shared most of their experts, the routed experts could be batched the
    /// same way; this measures the overlap rather than assuming it.
    ///
    /// OPT-IN: ~30 s of device forward on the 16-token reference prompt.
    func testWhatABlockOfEightSharesInItsExperts() throws {
        guard FileManager.default.fileExists(atPath: "/tmp/dynamoe_nemochonk_tool_turn") else {
            throw XCTSkip("opt-in: touch /tmp/dynamoe_nemochonk_tool_turn")
        }
        let directory = try snapshot()
        let config = try NemoChonkConfig.decode(
            contentsOf: directory.appendingPathComponent("params.json")
        )
        let engine = try DynaMoeEngine(filePath: directory.path)
        let summary = try engine.getSummary()
        let catalog = NemoChonkWeightCatalog(metadata: summary.tensors)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let library = try XCTUnwrap(device.makeDefaultLibrary())
        let queue = try XCTUnwrap(device.makeCommandQueue())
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
        let forward = try NemoChonkMetalForward(
            config: config, catalog: catalog, shardBuffers: buffers,
            device: device, commandQueue: queue, library: library, maxPositions: 64
        )
        // One selection list per position, in position order.
        var perPosition: [[(block: Int, expert: Int)]] = []
        var current: [(block: Int, expert: Int)] = []
        forward.onRouterSelected = { block, experts, _ in
            for expert in experts { current.append((block, expert)) }
        }
        let width = NemoChonkMetalForward.maxBlockSlots
        var start = 0
        while start < referenceTokens.count {
            let end = min(start + width, referenceTokens.count)
            for position in start..<end {
                current = []
                // A block of one per position: the seam fires once per MoE
                // block per position, so the lists line up with positions.
                _ = try forward.forwardBlock(
                    tokens: [referenceTokens[position]], needsLogits: false
                )
                perPosition.append(current)
            }
            start = end
        }
        XCTAssertEqual(perPosition.count, referenceTokens.count)
        let expectedPerPosition = config.moeBlockIndices.count * config.moe.numExpertsPerTok
        for (position, selection) in perPosition.enumerated() {
            XCTAssertEqual(
                selection.count, expectedPerPosition,
                "position \(position) routed \(selection.count) experts"
            )
        }

        // Within a block of eight, how many distinct (block, expert) pairs?
        var distinctSum = 0
        var totalSum = 0
        var blocks = 0
        var i = 0
        while i + width <= perPosition.count {
            let chunk = perPosition[i..<(i + width)].flatMap { $0 }
            let distinct = Set(chunk.map { "\($0.block):\($0.expert)" }).count
            distinctSum += distinct
            totalSum += chunk.count
            blocks += 1
            i += width
        }
        let meanDistinct = Double(distinctSum) / Double(max(1, blocks))
        let meanTotal = Double(totalSum) / Double(max(1, blocks))
        print(String(format: "🔎 [nemochonk block reuse] %d blocks of %d: mean %.0f selections, "
                     + "mean %.0f distinct (%.1f%% reuse within the block)",
                     blocks, width, meanTotal, meanDistinct,
                     100 * (1 - meanDistinct / max(1, meanTotal))))

        // The slot-count histogram: how many experts are shared by 1, 2, ...
        // positions of a block. A slot-axis GEMV pays only when an expert is
        // shared, so this is what sizes the win.
        var histogram = [Int](repeating: 0, count: width + 1)
        i = 0
        while i + width <= perPosition.count {
            let chunk = perPosition[i..<(i + width)].flatMap { $0 }
            var counts: [String: Int] = [:]
            for item in chunk { counts["\(item.block):\(item.expert)", default: 0] += 1 }
            for (_, n) in counts { histogram[min(n, width)] += 1 }
            i += width
        }
        let totalDistinct = histogram.reduce(0, +)
        print("🔎 [nemochonk block reuse] slot-count histogram: "
            + (1...width).map { "\($0):\(histogram[$0])" }.joined(separator: " ")
            + String(format: " (mean %.2f)", Double(histogram.enumerated().reduce(0) { $0 + $1.offset * $1.element }) / Double(max(1, totalDistinct))))
        XCTAssertGreaterThan(blocks, 0)
        XCTAssertGreaterThan(distinctSum, 0)
        XCTAssertLessThanOrEqual(distinctSum, totalSum)
        XCTAssertGreaterThan(totalSum, 0)
        withExtendedLifetime(engine) {}
    }

}
