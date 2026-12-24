//
//  NemoChonkStageTimingTests.swift
//  DynaMoE
//
//  Where a Mistral 5 Nano position's time actually goes, measured rather than
//  assumed.
//
//  The device graph commits and waits 37 times per position: once per sparse
//  block's indexer top-k (8), once per MoE block's router top-k (28), and once
//  for the head. Each of those is a host round trip. This instrument separates
//  the GPU window (`gpuStartTime`/`gpuEndTime`) from the wall time spent
//  blocked in `waitUntilCompleted`, so "the decode is slow" becomes a number
//  for each half.
//
//  Opt-in: it loads the 63 GB checkpoint. Gated on
//  /tmp/dynamoe_nemochonk_tool_turn, like the other real-checkpoint gates.
//

import XCTest
import Metal
@testable import DynaMoE

final class NemoChonkStageTimingTests: XCTestCase {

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
        ) else { throw XCTSkip("the NemoChonk hub directory is missing") }
        guard let snapshot = entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
            .first(where: {
                FileManager.default.fileExists(atPath: $0.appendingPathComponent("params.json").path)
            }) else { throw XCTSkip("the NemoChonk snapshot is not downloaded") }
        return snapshot
    }

    /// GPU window vs host wait, per position, with the arena installed.
    func testWhereAPositionsTimeGoes() throws {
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
              let queue = device.makeCommandQueue() else { throw XCTSkip("no Metal device") }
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
        let shardURLs = summary.shards.sorted { $0.index < $1.index }
            .map { directory.appendingPathComponent($0.filename) }

        let forward = try NemoChonkMetalForward(
            config: config, catalog: catalog, shardBuffers: buffers,
            device: device, commandQueue: queue, library: library, maxPositions: 64
        )
        try forward.installExpertArena(capacity: 2048, shardURLs: shardURLs)
        forward.recordsStageTiming = true

        // Warm the shard mappings and the arena once, then measure.
        for (position, token) in Self.tokens.enumerated() {
            _ = try forward.forwardToken(token, position: position)
        }
        forward.reset()
        forward.resetStageTiming()
        let arenaBefore = try XCTUnwrap(forward.expertArena).statistics

        let started = CFAbsoluteTimeGetCurrent()
        for (position, token) in Self.tokens.enumerated() {
            _ = try forward.forwardToken(token, position: position)
        }
        let elapsed = CFAbsoluteTimeGetCurrent() - started
        let stats = try XCTUnwrap(forward.expertArena).statistics

        print("🔎 [nemochonk timing] 16 tokens in \(String(format: "%.2f", elapsed)) s "
            + "(\(String(format: "%.1f", elapsed / 16 * 1000)) ms/position)")
        print("🔎 [nemochonk timing] \(forward.describeStageTiming())")
        print("🔎 [nemochonk timing] flushes/position \(Double(forward.flushCount) / 16)")
        print("🔎 [nemochonk timing] arena \(stats.hits) hit / \(stats.misses) miss, "
            + "\(String(format: "%.2f", Double(stats.preadNanoseconds) / 1e6)) ms pread")
        let arenaAfter = try XCTUnwrap(forward.expertArena).statistics
        let preadMs = Double(arenaAfter.preadNanoseconds - arenaBefore.preadNanoseconds) / 1e6
        let resolveMs = Double(forward.hostArenaNanoseconds) / 1e6
        print(String(format: "🔎 [nemochonk timing] host top-k %.1f ms, router readback %.1f ms, "
                      + "arena resolve %.1f ms (pread %.1f ms, placement %.1f ms)",
                      Double(forward.hostTopKNanoseconds) / 1e6,
                      Double(forward.hostRouterNanoseconds) / 1e6,
                      resolveMs, preadMs, resolveMs - preadMs))
        XCTAssertGreaterThan(forward.flushCount, 0)
    }
    /// What a prompt costs: prefill is `forwardToken` once per position, so it
    /// is N x the decode cost. This measures that claim at 16, 64 and 256
    /// positions and reports the per-position rate.
    func testWhatAPrefillCosts() throws {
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
              let queue = device.makeCommandQueue() else { throw XCTSkip("no Metal device") }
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
        let shardURLs = summary.shards.sorted { $0.index < $1.index }
            .map { directory.appendingPathComponent($0.filename) }
        let forward = try NemoChonkMetalForward(
            config: config, catalog: catalog, shardBuffers: buffers,
            device: device, commandQueue: queue, library: library, maxPositions: 512
        )
        try forward.installExpertArena(capacity: 2048, shardURLs: shardURLs)

        // A repeating token stream: the prompt's own ids cycled, so every
        // position is a real token id.
        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        for positions in [16, 64, 256] {
            forward.reset()
            let tokens = (0..<positions).map { base[$0 % base.count] }
            let started = CFAbsoluteTimeGetCurrent()
            for (position, token) in tokens.enumerated() {
                _ = try forward.forwardToken(token, position: position)
            }
            let elapsed = CFAbsoluteTimeGetCurrent() - started
            let stats = try XCTUnwrap(forward.expertArena).statistics
            print(String(format: "🔎 [nemochonk prefill] %d positions in %.2f s "
                         + "(%.1f ms/position, %.1f pos/s), arena %.1f%% hit, %.2f GB read",
                         positions, elapsed, elapsed / Double(positions) * 1000,
                         Double(positions) / elapsed, 100 * stats.hitRate,
                         Double(stats.bytesRead) / 1e9))
        }
    }

}
