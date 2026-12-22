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
                FileManager.default.fileExists(atPath: $0.appendingPathComponent("params.json").path)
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
        XCTAssertGreaterThan(total, 0)
        withExtendedLifetime(engine) {}
    }
}
