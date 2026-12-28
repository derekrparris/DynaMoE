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

    /// A stage-timing run must have counted dispatches and flushes and charged
    /// a positive GPU window: `flushCount > 0` alone could not tell a working
    /// instrument from a mis-wired one.
    private func assertInstrumentRecorded(
        _ forward: NemoChonkMetalForward, file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertGreaterThan(forward.dispatchCount, 0, "no dispatch was counted", file: file, line: line)
        XCTAssertGreaterThan(forward.flushCount, 0, "no flush was counted", file: file, line: line)
        XCTAssertFalse(forward.stageTiming.isEmpty, "no stage timing was recorded", file: file, line: line)
        XCTAssertGreaterThan(
            forward.stageTiming.values.reduce(0, +), 0, "the GPU window was zero",
            file: file, line: line
        )
    }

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
                nemoChonkSnapshotIsComplete($0)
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
        assertInstrumentRecorded(forward)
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
        // The two arms share one arena, so the second arm of each pair is
        // WARM where the first is cold. The 16-position pair is therefore
        // confounded (the arena is 53.7% hit cold and ~93% warm) and only the
        // 64- and 256-position pairs compare like with like; the head's own
        // contribution is the 2.9-4.3 ms the isolated table measures.
        for positions in [16, 64, 256] {
            let tokens = (0..<positions).map { base[$0 % base.count] }
            // The head at every position: what a caller that does not use the
            // skip pays.
            forward.reset()
            let started = CFAbsoluteTimeGetCurrent()
            for (position, token) in tokens.enumerated() {
                _ = try forward.forwardToken(token, position: position)
            }
            let elapsed = CFAbsoluteTimeGetCurrent() - started
            let stats = try XCTUnwrap(forward.expertArena).statistics
            print(String(format: "🔎 [nemochonk prefill] %d positions, head everywhere: %.2f s "
                         + "(%.1f ms/position, %.1f pos/s), arena %.1f%% hit, %.2f GB read",
                         positions, elapsed, elapsed / Double(positions) * 1000,
                         Double(positions) / elapsed, 100 * stats.hitRate,
                         Double(stats.bytesRead) / 1e9))
            // The head skipped at every position but the last: what the turn
            // runner does for a prompt.
            forward.reset()
            let started2 = CFAbsoluteTimeGetCurrent()
            for (position, token) in tokens.enumerated() {
                if position == positions - 1 {
                    _ = try forward.forwardToken(token, position: position)
                } else {
                    try forward.forwardTokenWithoutHead(token, position: position)
                }
            }
            let elapsed2 = CFAbsoluteTimeGetCurrent() - started2
            print(String(format: "🔎 [nemochonk prefill] %d positions, head skipped: %.2f s "
                         + "(%.1f ms/position, %.1f pos/s)",
                         positions, elapsed2, elapsed2 / Double(positions) * 1000,
                         Double(positions) / elapsed2))
            // The skip is a skip, not a different graph: the head-skipped arm
            // must have run exactly the positions the full arm did, and its
            // arena work must not be zero (the routed experts still run).
            XCTAssertEqual(
                forward.storedPositions, positions,
                "both arms must have forwarded every position"
            )
            XCTAssertGreaterThan(elapsed, 0)
            XCTAssertGreaterThan(elapsed2, 0)
        }
    }

    /// Whether the arena's misses are compulsory or re-fetches, on a warm pass.
    ///
    /// A compulsory miss is a pair the arena has never loaded and no policy can
    /// remove; a re-fetch is a pair it loaded, evicted and is loading again,
    /// which is what LFU wins back on the DeepSeek path ("DSV4.1 #58").
    func testTheArenaMissComposition() throws {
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
        let arena = try XCTUnwrap(forward.expertArena)
        arena.recordsMissComposition = true

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 128
        let tokens = (0..<positions).map { base[$0 % base.count] }

        // Pass 1: cold. Pass 2: warm, on the same arena.
        forward.reset()
        for (position, token) in tokens.enumerated() {
            _ = try forward.forwardToken(token, position: position)
        }
        let cold = arena.statistics
        print(String(format: "🔎 [nemochonk arena] cold: %d hit / %d miss, %d first-touch, "
                     + "%d re-fetch, %.1f%% hit, %.2f GB read",
                     cold.hits, cold.misses, cold.firstTouchMisses, cold.refetchMisses,
                     100 * cold.hitRate, Double(cold.bytesRead) / 1e9))
        forward.reset()
        arena.resetCounters()
        for (position, token) in tokens.enumerated() {
            _ = try forward.forwardToken(token, position: position)
        }
        let warm = arena.statistics
        print(String(format: "🔎 [nemochonk arena] warm: %d hit / %d miss, %d first-touch, "
                     + "%d re-fetch, %.1f%% hit, %.2f GB read, %d distinct pairs",
                     warm.hits, warm.misses, warm.firstTouchMisses, warm.refetchMisses,
                     100 * warm.hitRate, Double(warm.bytesRead) / 1e9, arena.distinctPairs))
        // A warm pass must hit: the arena was just filled by the cold pass.
        XCTAssertGreaterThan(warm.hits, 0, "the warm pass never hit")
        XCTAssertGreaterThan(
            warm.hitRate, 0.3,
            "the warm pass should mostly hit; got \(warm.hitRate)"
        )
        XCTAssertEqual(
            warm.firstTouchMisses + warm.refetchMisses, warm.misses,
            "every miss is classified as first-touch or re-fetch"
        )
        XCTAssertGreaterThan(arena.distinctPairs, 0)
    }

    /// The head skip is a skip and nothing else: the same prompt through
    /// `forwardToken` at every position and through `forwardTokenWithoutHead`
    /// at every position but the last must leave the same state and the same
    /// final logits.
    func testTheHeadSkipLeavesTheSameStateAndLogits() throws {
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
        let tokens = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                      34037, 23665, 37, 3, 21424, 4]
        let full = try NemoChonkMetalForward(
            config: config, catalog: catalog, shardBuffers: buffers,
            device: device, commandQueue: queue, library: library, maxPositions: 64
        )
        let skip = try NemoChonkMetalForward(
            config: config, catalog: catalog, shardBuffers: buffers,
            device: device, commandQueue: queue, library: library, maxPositions: 64
        )
        var fullLogits: [Float] = []
        for (position, token) in tokens.enumerated() {
            fullLogits = try full.forwardToken(token, position: position)
        }
        var skipLogits: [Float] = []
        for (position, token) in tokens.enumerated() {
            if position == tokens.count - 1 {
                skipLogits = try skip.forwardToken(token, position: position)
            } else {
                try skip.forwardTokenWithoutHead(token, position: position)
            }
        }
        var worst: Float = 0
        XCTAssertEqual(fullLogits.count, skipLogits.count, "fullLogits and skipLogits differ in length")
        for i in 0..<min(fullLogits.count, skipLogits.count) {

            worst = nemoWorstMagnitude(worst, abs(fullLogits[i] - skipLogits[i]))
        }
        print("🔎 [nemochonk headskip] logits max abs \(worst), "
            + "stored \(full.storedPositions) vs \(skip.storedPositions)")
        XCTAssertEqual(worst, 0, "the head skip must not change the logits")
        XCTAssertEqual(full.storedPositions, skip.storedPositions)
        XCTAssertEqual(full.tokenHistory, skip.tokenHistory)
        XCTAssertEqual(full.lastHidden, skip.lastHidden)
    }


    /// Where a prefill position's time goes at 256 positions, with the stage
    /// instrument on.
    ///
    /// The per-position path flushes 37 times a position and reads every dense
    /// weight once per position. This is the number the block form has to move:
    /// the GPU window per stage, the host wait, the arena's pread, and the
    /// flush count, all at the prompt length the operator named.
    func testWhereAPrefillPositionsTimeGoes() throws {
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
        forward.recordsStageTiming = true

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }

        // Warm the mappings and the arena once, then measure.
        for (position, token) in tokens.enumerated() {
            if position == positions - 1 {
                _ = try forward.forwardToken(token, position: position)
            } else {
                try forward.forwardTokenWithoutHead(token, position: position)
            }
        }
        forward.reset()
        forward.resetStageTiming()
        let arenaBefore = try XCTUnwrap(forward.expertArena).statistics

        let started = CFAbsoluteTimeGetCurrent()
        for (position, token) in tokens.enumerated() {
            if position == positions - 1 {
                _ = try forward.forwardToken(token, position: position)
            } else {
                try forward.forwardTokenWithoutHead(token, position: position)
            }
        }
        let elapsed = CFAbsoluteTimeGetCurrent() - started
        let arenaAfter = try XCTUnwrap(forward.expertArena).statistics
        let preadMs = Double(arenaAfter.preadNanoseconds - arenaBefore.preadNanoseconds) / 1e6
        let resolveMs = Double(forward.hostArenaNanoseconds) / 1e6

        print(String(format: "🔎 [nemochonk prefill timing] %d positions in %.2f s "
                     + "(%.1f ms/position, %.1f pos/s)",
                     positions, elapsed, elapsed / Double(positions) * 1000,
                     Double(positions) / elapsed))
        print("🔎 [nemochonk prefill timing] \(forward.describeStageTiming())")
        print(String(format: "🔎 [nemochonk prefill timing] flushes/position %.1f, "
                     + "arena resolve %.1f ms/position (pread %.1f ms, placement %.1f ms), "
                     + "host top-k %.1f ms, router readback %.1f ms",
                     Double(forward.flushCount) / Double(positions),
                     resolveMs / Double(positions), preadMs / Double(positions),
                     (resolveMs - preadMs) / Double(positions),
                     Double(forward.hostTopKNanoseconds) / 1e6,
                     Double(forward.hostRouterNanoseconds) / 1e6))
        assertInstrumentRecorded(forward)
    }


    /// The prefill through the BLOCK path: the same 256 positions and the same
    /// instrument as `testWhereAPrefillPositionsTimeGoes`, driven by
    /// `forwardBlock` instead of one position at a time.
    ///
    /// The baseline to beat is 31.9 ms/position (31.3 pos/s), 37 flushes per
    /// position, and a GPU window of 5,652 ms. The block path reads each dense
    /// weight once per eight positions, so the GPU window is the number that
    /// should move; the flush count should fall with it, because the router and
    /// indexer top-k run once per block rather than once per position.
    func testWhatABlockedPrefillCosts() throws {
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
        forward.recordsStageTiming = true

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        // Warm the mappings and the arena once, then measure.
        try run()
        forward.reset()
        forward.resetStageTiming()
        let arenaBefore = try XCTUnwrap(forward.expertArena).statistics

        let started = CFAbsoluteTimeGetCurrent()
        try run()
        let elapsed = CFAbsoluteTimeGetCurrent() - started
        let arenaAfter = try XCTUnwrap(forward.expertArena).statistics
        let preadMs = Double(arenaAfter.preadNanoseconds - arenaBefore.preadNanoseconds) / 1e6
        let resolveMs = Double(forward.hostArenaNanoseconds) / 1e6

        print(String(format: "🔎 [nemochonk blocked prefill] %d positions in %.2f s "
                     + "(%.1f ms/position, %.1f pos/s)",
                     positions, elapsed, elapsed / Double(positions) * 1000,
                     Double(positions) / elapsed))
        print("🔎 [nemochonk blocked prefill] \(forward.describeStageTiming())")
        print(String(format: "🔎 [nemochonk blocked prefill] flushes/position %.1f, "
                     + "arena resolve %.1f ms/position (pread %.1f ms, placement %.1f ms), "
                     + "host top-k %.1f ms, router readback %.1f ms",
                     Double(forward.flushCount) / Double(positions),
                     resolveMs / Double(positions), preadMs / Double(positions),
                     (resolveMs - preadMs) / Double(positions),
                     Double(forward.hostTopKNanoseconds) / 1e6,
                     Double(forward.hostRouterNanoseconds) / 1e6))
        assertInstrumentRecorded(forward)
    }

    /// The routed experts' two schedules, INTERLEAVED in one process.
    ///
    /// `testWhatABlockedPrefillCosts` compares two runs an hour apart, and this
    /// machine's run-to-run drift on the same binary is 3.54-3.80 s for the
    /// same 256 positions -- wider than the win the slot kernels are worth.
    /// The two arms here are bit-identical (the slot kernel's accumulation
    /// order is the per-position kernel's), so alternating them in one process
    /// is an A/B of the SCHEDULE and nothing else.
    func testTheSlotExpertScheduleAgainstThePerPositionOne() throws {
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

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        // Warm the mappings, the arena and the GPU clocks.
        try run()
        forward.reset()

        var perPosition: [Double] = []
        var bySlot: [Double] = []
        var perPositionStages: [String: UInt64] = [:]
        var bySlotStages: [String: UInt64] = [:]
        var perPositionDispatches = 0
        var bySlotDispatches = 0
        // The grouped kernels are the default (`usesGroupedExpertKernels =
        // true`) and supersede the per-group slot form, so both are turned off
        // here: the A/B is per-position against per-group, and with the
        // grouped path left on BOTH arms ran the grouped kernels (the dispatch
        // counts were identical, 52,441 each, and the "win" was noise).
        forward.usesGroupedExpertKernels = false
        for round in 0..<6 {
            for arm in [false, true] {
                forward.reset()
                forward.usesSlotExpertKernels = arm
                forward.recordsStageTiming = round == 0
                forward.resetStageTiming()
                let started = CFAbsoluteTimeGetCurrent()
                try run()
                let elapsed = CFAbsoluteTimeGetCurrent() - started
                if arm {
                    bySlot.append(elapsed)
                    if round == 0 {
                        bySlotStages = forward.stageTiming
                        bySlotDispatches = forward.dispatchCount
                    }
                } else {
                    perPosition.append(elapsed)
                    if round == 0 {
                        perPositionStages = forward.stageTiming
                        perPositionDispatches = forward.dispatchCount
                    }
                }
            }
            let a = perPosition.min()!, b = bySlot.min()!
            print(String(format: "🔎 [nemochonk slot schedule] round %d: per-position %.2f s, "
                         + "by-slot %.2f s, %.3fx", round, a, b, a / b))
        }
        // Where the delta lands: the stage labels are the flush boundaries, so
        // "gdp/moe:router" is the WHOLE MoE body (the routed experts, the
        // shared expert, the routed norm and up projection, the latent down
        // projection) -- not the routed experts alone.
        let keys = Set(perPositionStages.keys).union(bySlotStages.keys).sorted()
        for key in keys {
            let a = Double(perPositionStages[key] ?? 0) / 1e6
            let b = Double(bySlotStages[key] ?? 0) / 1e6
            print(String(format: "🔎 [nemochonk slot schedule] stage %@: per-position %.1f ms, "
                         + "by-slot %.1f ms, delta %+.1f ms", key, a, b, b - a))
        }
        print("🔎 [nemochonk slot schedule] dispatches: per-position \(perPositionDispatches), "
              + "by-slot \(bySlotDispatches)")
        XCTAssertNotEqual(perPositionDispatches, bySlotDispatches,
                           "the two arms must run different schedules")

        // The routed experts' share of the window, measured rather than
        // inferred: the same run with the routed experts skipped. The output is
        // wrong on purpose; only the clock is read.
        forward.reset()
        forward.usesSlotExpertKernels = true
        forward.skipsRoutedExperts = true
        let skippedStarted = CFAbsoluteTimeGetCurrent()
        try run()
        let skipped = CFAbsoluteTimeGetCurrent() - skippedStarted
        forward.skipsRoutedExperts = false
        // Keep the grouped kernels OFF for the bit-identity comparison below:
        // production dispatch checks `usesGroupedExpertKernels` first, so with
        // it on both arms run `encodeRoutedExpertsGrouped` and the assertion
        // compares the grouped path with itself. Restored to the default after.
        forward.usesGroupedExpertKernels = false
        let withExperts = bySlot.min()!
        print(String(format: "🔎 [nemochonk slot schedule] routed experts: %.2f s of %.2f s "
                     + "(%.1f%% of the wall), %.2f s without them",
                     withExperts - skipped, withExperts,
                     100 * (withExperts - skipped) / withExperts, skipped))
        let a = perPosition.min()!, b = bySlot.min()!
        print(String(format: "🔎 [nemochonk slot schedule] min of 6: per-position %.2f s "
                     + "(%.1f ms/position), by-slot %.2f s (%.1f ms/position), %.3fx",
                     a, a / Double(positions) * 1000, b, b / Double(positions) * 1000, a / b))
        // NEGATIVE RESULT, recorded: with the grouped kernels turned off, the
        // per-group slot schedule is NOT faster than per-position any more
        // (measured 0.998x, 2.42 s against 2.43 s). It was 1.016x when it
        // landed, before the grouped kernels superseded both; its remaining
        // value is fewer dispatches and bit-identity. The assertion is on
        // those, not on the clock.
        XCTAssertLessThan(bySlotDispatches, perPositionDispatches,
                           "the slot schedule must dispatch fewer kernels")

        // The two arms must be the same arithmetic: the slot kernel's
        // accumulation order is the per-position kernel's, so the logits must
        // be bit-identical.
        forward.reset()
        forward.usesSlotExpertKernels = false
        var perPositionLogits: [Float] = []
        for (position, token) in tokens.enumerated() {
            if position == positions - 1 {
                perPositionLogits = try forward.forwardToken(token, position: position)
            } else {
                try forward.forwardTokenWithoutHead(token, position: position)
            }
        }
        forward.reset()
        forward.usesSlotExpertKernels = true
        var bySlotLogits: [Float] = []
        for (position, token) in tokens.enumerated() {
            if position == positions - 1 {
                bySlotLogits = try forward.forwardToken(token, position: position)
            } else {
                try forward.forwardTokenWithoutHead(token, position: position)
            }
        }
        var worst: Float = 0
        XCTAssertEqual(perPositionLogits.count, bySlotLogits.count, "perPositionLogits and bySlotLogits differ in length")
        for i in 0..<min(perPositionLogits.count, bySlotLogits.count) {

            worst = nemoWorstMagnitude(worst, abs(perPositionLogits[i] - bySlotLogits[i]))
        }
        print("🔎 [nemochonk slot schedule] logits max abs \(worst)")
        XCTAssertEqual(worst, 0, "the slot schedule must be bit-identical")
        forward.usesSlotExpertKernels = true
        forward.usesGroupedExpertKernels = true
    }

    /// The indexer's identity skip, INTERLEAVED in one process.
    ///
    /// `dsa.topk` is 2,048 and a 256-position prefill never reaches it, so for
    /// every position of the prefill `topk = min(2048, count) = count`: the
    /// selection is the IDENTITY and the scores cannot change it. The graph
    /// still dispatched `nemo_indexer_scores`, flushed, read the scores back
    /// and sorted them -- 8 sparse blocks x 256 positions = 2,048 dispatches
    /// and 2,048 command buffer round trips that changed nothing.
    ///
    /// The two arms are bit-identical (the sort keeps every position), so this
    /// is an A/B of the SCHEDULE and nothing else.
    func testTheRedundantIndexerTopK() throws {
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

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        // Warm the mappings, the arena and the GPU clocks.
        try run()
        forward.reset()

        var skip: [Double] = []
        var redundant: [Double] = []
        var skipSelections: [Int: [Int]] = [:]
        var redundantSelections: [Int: [Int]] = [:]
        var skipFlushes = 0
        var redundantFlushes = 0
        var skipDispatches = 0
        var redundantDispatches = 0
        var skipStages: [String: UInt64] = [:]
        var redundantStages: [String: UInt64] = [:]
        var skipWait: UInt64 = 0
        var redundantWait: UInt64 = 0
        for round in 0..<6 {
            for arm in [false, true] {
                forward.reset()
                forward.usesRedundantIndexerTopK = arm
                forward.recordsStageTiming = round == 0
                forward.resetStageTiming()
                let started = CFAbsoluteTimeGetCurrent()
                try run()
                let elapsed = CFAbsoluteTimeGetCurrent() - started
                if arm {
                    redundant.append(elapsed)
                    if round == 0 {
                        redundantSelections = forward.indexerSelections
                        redundantFlushes = forward.flushCount
                        redundantDispatches = forward.dispatchCount
                        redundantStages = forward.stageTiming
                        redundantWait = forward.waitNanoseconds
                    }
                } else {
                    skip.append(elapsed)
                    if round == 0 {
                        skipSelections = forward.indexerSelections
                        skipFlushes = forward.flushCount
                        skipDispatches = forward.dispatchCount
                        skipStages = forward.stageTiming
                        skipWait = forward.waitNanoseconds
                    }
                }
            }
            let a = redundant.min()!, b = skip.min()!
            print(String(format: "🔎 [nemochonk indexer skip] round %d: with the top-k %.2f s, "
                         + "identity-skipped %.2f s, %.3fx", round, a, b, a / b))
        }
        // The two arms must select the same rows: the skip is only legal
        // because the identity selection is what the sort returns.
        XCTAssertEqual(skipSelections.count, redundantSelections.count)
        for (block, rows) in skipSelections {
            XCTAssertEqual(rows, redundantSelections[block],
                           "block \(block) selected different rows")
        }
        print("🔎 [nemochonk indexer skip] flushes: with the top-k \(redundantFlushes), "
              + "identity-skipped \(skipFlushes); dispatches: \(redundantDispatches) -> \(skipDispatches)")
        // Where the delta lands: the stage labels are the flush boundaries, so
        // "sparse/moe:indexer" is the whole sparse block's per-position span.
        let keys = Set(redundantStages.keys).union(skipStages.keys).sorted()
        for key in keys {
            let a = Double(redundantStages[key] ?? 0) / 1e6
            let b = Double(skipStages[key] ?? 0) / 1e6
            print(String(format: "🔎 [nemochonk indexer skip] stage %@: with the top-k %.1f ms, "
                         + "identity-skipped %.1f ms, delta %+.1f ms", key, a, b, b - a))
        }
        print(String(format: "🔎 [nemochonk indexer skip] host wait: with the top-k %.1f ms, "
                     + "identity-skipped %.1f ms, delta %+.1f ms",
                     Double(redundantWait) / 1e6, Double(skipWait) / 1e6,
                     Double(Int64(skipWait) - Int64(redundantWait)) / 1e6))
        let a = redundant.min()!, b = skip.min()!
        print(String(format: "🔎 [nemochonk indexer skip] min of 6: with the top-k %.2f s "
                     + "(%.1f ms/position), identity-skipped %.2f s (%.1f ms/position), %.3fx",
                     a, a / Double(positions) * 1000, b, b / Double(positions) * 1000, a / b))
        XCTAssertLessThan(b, a, "the identity skip must be the faster arm")
    }


    /// The arena's lookup, INTERLEAVED in one process: the O(1) index against
    /// the linear scan it replaced.
    ///
    /// The arena's bookkeeping was 0.5 ms/position of pure CPU inside a 3.26 s
    /// prefill -- 128 ms of the wall, for 42,112 lookups (28 MoE blocks x 47
    /// expert groups x 32 blocks-of-8). `resident` scanned `order` and
    /// `residents` linearly (2,048 entries each) and then did an O(n)
    /// `remove(at:)` + `insert(at: 0)`; `take` scanned for a free slot and
    /// again for the victim's slot.
    ///
    /// The two arms are the same policy and the same slots -- only the
    /// bookkeeping differs -- so this is an A/B of the DATA STRUCTURE and
    /// nothing else. The hit rate and the bytes read must be identical.
    func testTheArenaIndexAgainstTheLinearScan() throws {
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
        let arena = try XCTUnwrap(forward.expertArena)

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        // Warm the mappings, the arena and the GPU clocks.
        try run()
        forward.reset()

        var indexed: [Double] = []
        var linear: [Double] = []
        var indexedStats = NemoChonkArenaCounters()
        var linearStats = NemoChonkArenaCounters()
        var indexedResolve: UInt64 = 0
        var linearResolve: UInt64 = 0
        for round in 0..<6 {
            for arm in [false, true] {
                forward.reset()
                arena.evictAll()
                arena.resetCounters()
                arena.usesLinearLookup = arm
                forward.recordsStageTiming = round == 0
                forward.resetStageTiming()
                let started = CFAbsoluteTimeGetCurrent()
                try run()
                let elapsed = CFAbsoluteTimeGetCurrent() - started
                if arm {
                    linear.append(elapsed)
                    if round == 0 {
                        linearStats = arena.statistics
                        linearResolve = forward.hostArenaNanoseconds
                    }
                } else {
                    indexed.append(elapsed)
                    if round == 0 {
                        indexedStats = arena.statistics
                        indexedResolve = forward.hostArenaNanoseconds
                    }
                }
            }
            let a = linear.min()!, b = indexed.min()!
            print(String(format: "🔎 [nemochonk arena index] round %d: linear %.2f s, "
                         + "indexed %.2f s, %.3fx", round, a, b, a / b))
        }
        // The two arms must be the same policy: same hits, same misses, same
        // bytes read. Only the bookkeeping differs.
        XCTAssertEqual(indexedStats.hits, linearStats.hits, "the arms must agree on hits")
        XCTAssertEqual(indexedStats.misses, linearStats.misses, "the arms must agree on misses")
        XCTAssertEqual(indexedStats.evictions, linearStats.evictions)
        XCTAssertEqual(indexedStats.bytesRead, linearStats.bytesRead)
        print(String(format: "🔎 [nemochonk arena index] hits %d/%d, misses %d/%d, "
                     + "evictions %d/%d, bytes %.2f/%.2f GB",
                     indexedStats.hits, linearStats.hits,
                     indexedStats.misses, linearStats.misses,
                     indexedStats.evictions, linearStats.evictions,
                     Double(indexedStats.bytesRead) / 1e9,
                     Double(linearStats.bytesRead) / 1e9))
        print(String(format: "🔎 [nemochonk arena index] arena resolve: linear %.1f ms, "
                     + "indexed %.1f ms, delta %+.1f ms",
                     Double(linearResolve) / 1e6, Double(indexedResolve) / 1e6,
                     Double(Int64(indexedResolve) - Int64(linearResolve)) / 1e6))
        let a = linear.min()!, b = indexed.min()!
        print(String(format: "🔎 [nemochonk arena index] min of 6: linear %.2f s "
                     + "(%.1f ms/position), indexed %.2f s (%.1f ms/position), %.3fx",
                     a, a / Double(positions) * 1000, b, b / Double(positions) * 1000, a / b))
        XCTAssertLessThan(b, a, "the O(1) index must be the faster arm")
    }


    /// The routed experts' grouped schedule, INTERLEAVED in one process: one
    /// dispatch per slot count S against one dispatch per expert group.
    ///
    /// The per-group form dispatches w1 and w2 once per group -- 47 groups a
    /// block of eight, ~84,000 dispatches over a 256-position prefill -- and a
    /// launch costs ~3.6 us (w1) / ~5.3 us (w2) of GPU window against 0.63 us
    /// of host encode time. The grouped form is bit-identical (the arithmetic
    /// is the slot kernel's exactly), so this is an A/B of the SCHEDULE.
    func testTheGroupedExpertScheduleAgainstThePerGroupOne() throws {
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

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        // Warm the mappings, the arena and the GPU clocks.
        try run()
        forward.reset()

        var perGroup: [Double] = []
        var grouped: [Double] = []
        var perGroupDispatches = 0
        var groupedDispatches = 0
        var perGroupStages: [String: UInt64] = [:]
        var groupedStages: [String: UInt64] = [:]
        for round in 0..<6 {
            for arm in [false, true] {
                forward.reset()
                forward.usesGroupedExpertKernels = arm
                forward.recordsStageTiming = round == 0
                forward.resetStageTiming()
                let started = CFAbsoluteTimeGetCurrent()
                try run()
                let elapsed = CFAbsoluteTimeGetCurrent() - started
                if arm {
                    grouped.append(elapsed)
                    if round == 0 {
                        groupedDispatches = forward.dispatchCount
                        groupedStages = forward.stageTiming
                    }
                } else {
                    perGroup.append(elapsed)
                    if round == 0 {
                        perGroupDispatches = forward.dispatchCount
                        perGroupStages = forward.stageTiming
                    }
                }
            }
            let a = perGroup.min()!, b = grouped.min()!
            print(String(format: "🔎 [nemochonk grouped experts] round %d: per-group %.2f s, "
                         + "grouped %.2f s, %.3fx", round, a, b, a / b))
        }
        print("🔎 [nemochonk grouped experts] dispatches: per-group \(perGroupDispatches), "
              + "grouped \(groupedDispatches), delta \(groupedDispatches - perGroupDispatches)")
        // The two arms must be the same arithmetic: the grouped kernel is the
        // slot kernel's dot product, the same lane order and the same lane-0
        // pass, so the logits must be bit-identical. This is the gate that
        // catches a group reading another group's bytes -- the first version
        // wrote the shared slot and differed on 4,608 of 6,144 floats.
        forward.reset()
        forward.usesGroupedExpertKernels = false
        var perGroupLogits: [Float] = []
        for (position, token) in tokens.enumerated() {
            if position == positions - 1 {
                perGroupLogits = try forward.forwardToken(token, position: position)
            } else {
                try forward.forwardTokenWithoutHead(token, position: position)
            }
        }
        forward.reset()
        forward.usesGroupedExpertKernels = true
        var groupedLogits: [Float] = []
        for (position, token) in tokens.enumerated() {
            if position == positions - 1 {
                groupedLogits = try forward.forwardToken(token, position: position)
            } else {
                try forward.forwardTokenWithoutHead(token, position: position)
            }
        }
        var worst: Float = 0
        XCTAssertEqual(perGroupLogits.count, groupedLogits.count, "perGroupLogits and groupedLogits differ in length")
        for i in 0..<min(perGroupLogits.count, groupedLogits.count) {

            worst = nemoWorstMagnitude(worst, abs(perGroupLogits[i] - groupedLogits[i]))
        }
        print("🔎 [nemochonk grouped experts] logits max abs \(worst)")
        XCTAssertEqual(worst, 0, "the grouped schedule must be bit-identical")
        let keys = Set(perGroupStages.keys).union(groupedStages.keys).sorted()
        for key in keys {
            let a = Double(perGroupStages[key] ?? 0) / 1e6
            let b = Double(groupedStages[key] ?? 0) / 1e6
            print(String(format: "🔎 [nemochonk grouped experts] stage %@: per-group %.1f ms, "
                         + "grouped %.1f ms, delta %+.1f ms", key, a, b, b - a))
        }
        let a = perGroup.min()!, b = grouped.min()!
        print(String(format: "🔎 [nemochonk grouped experts] min of 6: per-group %.2f s "
                     + "(%.1f ms/position), grouped %.2f s (%.1f ms/position), %.3fx",
                     a, a / Double(positions) * 1000, b, b / Double(positions) * 1000, a / b))
        XCTAssertLessThan(b, a, "the grouped schedule must be the faster arm")
    }

    /// Where the 196,025 dispatches actually are, by kernel name.
    ///
    /// `dispatchCount` says how many launches the graph pays for; it does not
    /// say which kernels they are, and the stage labels are flush boundaries
    /// that cover whatever the flush happened to close. This counts each
    /// dispatch under the kernel `pipeline(_:)` resolved for it, so a
    /// per-dispatch cost can be attributed to a stage rather than inferred.
    ///
    /// The question it answers: the dense half is 1.37 s of the 2.33 s GPU
    /// window, but its GEMV is only ~230 ms of that (108 GB of BF16 weights at
    /// the 450-500 GB/s the 8-slot kernel reaches). The rest has to be the
    /// per-position small kernels -- the wide-residual read alone is one
    /// threadgroup per position, 808 dispatches per block of eight.
    func testWhereTheDispatchesAre() throws {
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

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        try run()
        forward.reset()
        forward.recordsStageTiming = true
        forward.resetStageTiming()
        try run()

        let byKernel = forward.dispatchesByKernel.sorted { $0.value > $1.value }
        let total = forward.dispatchCount
        print("🔎 [nemochonk dispatches] \(total) dispatch(es) over \(positions) positions")
        for (name, count) in byKernel {
            print(String(format: "🔎 [nemochonk dispatches] %-34@ %7d  (%.1f%%), %.2f/position",
                         name as NSString, count, 100 * Double(count) / Double(total),
                         Double(count) / Double(positions)))
        }
        XCTAssertEqual(byKernel.reduce(0) { $0 + $1.value }, total,
                       "every dispatch must be attributed to a kernel")
        XCTAssertGreaterThan(total, 0)
    }

    /// The wide-residual read batched across the block's positions, INTERLEAVED
    /// in one process.
    ///
    /// The attribution (`testWhereTheDispatchesAre`) is what found this: 87% of
    /// the graph's 196,025 dispatches are per-position elementwise kernels and
    /// the dense GEMV is only 7%. The largest single consumer was this kernel
    /// at 25,856 dispatches, each of ONE threadgroup on a 40-core GPU. Batching
    /// it to one dispatch of `slots` threadgroups is the same arithmetic and
    /// measured 7.83x on the isolated shape.
    ///
    /// The two arms are bit-identical, so this is an A/B of the SCHEDULE.
    func testTheBatchedWideResidualRead() throws {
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

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        try run()
        forward.reset()

        var perPosition: [Double] = []
        var batched: [Double] = []
        var perPositionDispatches = 0
        var batchedDispatches = 0
        for round in 0..<6 {
            for arm in [true, false] {
                forward.reset()
                forward.usesPerPositionWideResidualRead = arm
                forward.usesPerPositionWideResidualWrite = arm
                forward.usesPerPositionL2Normalize = arm
                forward.usesPerPositionGDPGates = arm
                forward.usesPerPositionStoreRows = arm
                forward.usesPerPositionVectorAdd = arm
                forward.usesPerPositionClampedRelu2 = arm
                forward.usesPerPositionRMSNorm = arm
                forward.usesPerPositionGDPGatedNorm = arm
                forward.usesPerPositionClear = arm
                forward.usesPerPositionGDPConv = arm
                forward.usesPerPositionHouseholder = arm
                forward.usesPerPositionRouter = arm
                forward.usesPerPositionLayerNorm = arm
                forward.recordsStageTiming = round == 0
                forward.resetStageTiming()
                let started = CFAbsoluteTimeGetCurrent()
                try run()
                let elapsed = CFAbsoluteTimeGetCurrent() - started
                if arm {
                    perPosition.append(elapsed)
                    if round == 0 { perPositionDispatches = forward.dispatchCount }
                } else {
                    batched.append(elapsed)
                    if round == 0 { batchedDispatches = forward.dispatchCount }
                }
            }
            let a = perPosition.min()!, b = batched.min()!
            print(String(format: "🔎 [nemochonk wide residual] round %d: per-position %.2f s, "
                         + "batched %.2f s, %.3fx", round, a, b, a / b))
        }
        print("🔎 [nemochonk wide residual] dispatches: per-position \(perPositionDispatches), "
              + "batched \(batchedDispatches), delta \(batchedDispatches - perPositionDispatches)")

        // The two arms must be the same arithmetic: each threadgroup owns its
        // own reduction and its own `shared` array, and the slot is a byte
        // offset either way, so the logits must be bit-identical.
        forward.reset()
        forward.usesPerPositionWideResidualRead = true
        forward.usesPerPositionWideResidualWrite = true
        forward.usesPerPositionL2Normalize = true
        forward.usesPerPositionGDPGates = true
        forward.usesPerPositionStoreRows = true
        forward.usesPerPositionVectorAdd = true
        forward.usesPerPositionClampedRelu2 = true
        forward.usesPerPositionRMSNorm = true
        forward.usesPerPositionGDPGatedNorm = true
        forward.usesPerPositionClear = true
        forward.usesPerPositionGDPConv = true
        forward.usesPerPositionHouseholder = true
        forward.usesPerPositionRouter = true
        forward.usesPerPositionLayerNorm = true
        var perPositionLogits: [Float] = []
        for (position, token) in tokens.enumerated() {
            if position == positions - 1 {
                perPositionLogits = try forward.forwardToken(token, position: position)
            } else {
                try forward.forwardTokenWithoutHead(token, position: position)
            }
        }
        forward.reset()
        forward.usesPerPositionWideResidualRead = false
        forward.usesPerPositionWideResidualWrite = false
        forward.usesPerPositionL2Normalize = false
        forward.usesPerPositionGDPGates = false
        forward.usesPerPositionStoreRows = false
        forward.usesPerPositionVectorAdd = false
        forward.usesPerPositionClampedRelu2 = false
        forward.usesPerPositionRMSNorm = false
        forward.usesPerPositionGDPGatedNorm = false
        forward.usesPerPositionClear = false
        forward.usesPerPositionGDPConv = false
        forward.usesPerPositionHouseholder = false
        forward.usesPerPositionRouter = false
        forward.usesPerPositionLayerNorm = false
        var batchedLogits: [Float] = []
        for (position, token) in tokens.enumerated() {
            if position == positions - 1 {
                batchedLogits = try forward.forwardToken(token, position: position)
            } else {
                try forward.forwardTokenWithoutHead(token, position: position)
            }
        }
        var worst: Float = 0
        XCTAssertEqual(perPositionLogits.count, batchedLogits.count, "perPositionLogits and batchedLogits differ in length")
        for i in 0..<min(perPositionLogits.count, batchedLogits.count) {

            worst = nemoWorstMagnitude(worst, abs(perPositionLogits[i] - batchedLogits[i]))
        }
        print("🔎 [nemochonk wide residual] logits max abs \(worst)")
        XCTAssertEqual(worst, 0, "the batched schedule must be bit-identical")
        let a = perPosition.min()!, b = batched.min()!
        print(String(format: "🔎 [nemochonk wide residual] min of 6: per-position %.2f s "
                     + "(%.1f ms/position), batched %.2f s (%.1f ms/position), %.3fx",
                     a, a / Double(positions) * 1000, b, b / Double(positions) * 1000, a / b))
        XCTAssertLessThan(b, a, "the batched schedule must be the faster arm")
    }

    /// Which of the six batched kernels actually pays, one at a time.
    ///
    /// The all-toggles A/B went 2.47 -> 2.55 s when the sparse cache writes,
    /// the MoE shared-expert fold and the MoE output store were batched too,
    /// despite 17,920 fewer dispatches. A dispatch count is not a clock, so
    /// this reverts ONE toggle at a time from the all-batched arm and reports
    /// what each is worth on its own.
    func testWhichBatchedKernelPays() throws {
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

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        // The six toggles, by the name of the kernel each one batches.
        let toggles: [(String, ReferenceWritableKeyPath<NemoChonkMetalForward, Bool>)] = [
            ("wide_residual_read", \.usesPerPositionWideResidualRead),
            ("wide_residual_write", \.usesPerPositionWideResidualWrite),
            ("l2_normalize", \.usesPerPositionL2Normalize),
            ("gdp_gates", \.usesPerPositionGDPGates),
            ("store_rows", \.usesPerPositionStoreRows),
            ("vector_add", \.usesPerPositionVectorAdd),
            ("clamped_relu2", \.usesPerPositionClampedRelu2),
            ("rms_norm", \.usesPerPositionRMSNorm),
            ("gdp_gated_norm", \.usesPerPositionGDPGatedNorm),
            ("clear", \.usesPerPositionClear),
            ("gdp_conv", \.usesPerPositionGDPConv),
            ("householder", \.usesPerPositionHouseholder),
            ("router", \.usesPerPositionRouter),
            ("layer_norm", \.usesPerPositionLayerNorm),
        ]

        func arm(_ revert: String?) throws -> (Double, Int) {
            for (name, key) in toggles { forward[keyPath: key] = (name == revert) }
            forward.reset()
            forward.recordsStageTiming = false
            forward.resetStageTiming()
            let started = CFAbsoluteTimeGetCurrent()
            try run()
            return (CFAbsoluteTimeGetCurrent() - started, forward.dispatchCount)
        }

        try run()
        forward.reset()

        var best: [String: Double] = [:]
        var counts: [String: Int] = [:]
        for round in 0..<4 {
            for revert in [nil] + toggles.map(\.0) {
                let key = revert ?? "all-batched"
                let (elapsed, dispatches) = try arm(revert)
                best[key] = min(best[key] ?? .infinity, elapsed)
                counts[key] = dispatches
                if round == 0 {
                    print(String(format: "🔎 [nemochonk revert] %@: %.2f s, %d dispatches",
                                 key, elapsed, dispatches))
                }
            }
        }
        let baseline = best["all-batched"]!
        print("🔎 [nemochonk revert] min of 4, reverting one toggle at a time:")
        for (name, _) in toggles {
            let t = best[name]!
            print(String(format: "🔎 [nemochonk revert]   revert %-22@ %.2f s (%.3fx of all-batched), "
                         + "%d dispatches", name as NSString, t, t / baseline, counts[name]!))
        }
        print(String(format: "🔎 [nemochonk revert] all-batched %.2f s, %d dispatches",
                     baseline, counts["all-batched"]!))
        XCTAssertGreaterThan(counts["all-batched"]!, 0)
    }

    /// The GDP Householder's share of the wall, MEASURED rather than inferred.
    ///
    /// `nemo_gdp_householder` is the last per-position dispatch consumer at
    /// 8,192 launches, and the plan has it down as bound by its own 128-deep
    /// dependent chain (13 GB/s isolated, 0.061 ms a dispatch). 8,192 x 0.061
    /// would be ~500 ms of a 2.35 s wall -- a fifth -- which is exactly the
    /// kind of arithmetic the plan's own lesson says to distrust: a dispatch
    /// count times an isolated per-dispatch cost is not a share. This skips
    /// the kernel and reads the clock.
    func testTheGDPHouseholdersShare() throws {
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

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        try run()
        forward.reset()

        var withKernel: [Double] = []
        var without: [Double] = []
        for round in 0..<6 {
            for skip in [false, true] {
                forward.reset()
                forward.skipsGDPHouseholder = skip
                forward.recordsStageTiming = false
                let started = CFAbsoluteTimeGetCurrent()
                try run()
                let elapsed = CFAbsoluteTimeGetCurrent() - started
                if skip { without.append(elapsed) } else { withKernel.append(elapsed) }
            }
            let a = withKernel.min()!, b = without.min()!
            print(String(format: "🔎 [nemochonk householder] round %d: with %.2f s, "
                         + "skipped %.2f s, delta %.0f ms", round, a, b, (a - b) * 1000))
        }
        let a = withKernel.min()!, b = without.min()!
        print(String(format: "🔎 [nemochonk householder] %.2f s of %.2f s (%.1f%% of the wall), "
                     + "%.2f s without it", a - b, a, 100 * (a - b) / a, b))
        forward.skipsGDPHouseholder = false
        XCTAssertGreaterThan(a, 0)
    }

    /// The arena fill's share of the wall, MEASURED rather than inferred.
    ///
    /// `testWhatABlockedPrefillCosts` prints `arena resolve 0.8 ms/position
    /// (pread 0.8 ms, placement 0.1 ms)` -- 205 ms over 256 positions, which is
    /// more than the 164 ms of round-trip overhead the plan calls the last
    /// lever. But a pread timer beside a GPU queue says nothing about whether
    /// the queue was idle while it ran, and the plan's own lesson is that a
    /// timer is not a share. This skips the read (the slot bookkeeping is
    /// unchanged, so the hit/miss pattern is the same) and reads the clock.
    func testTheArenaFillsShareOfTheWall() throws {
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
        let arena = try XCTUnwrap(forward.expertArena)

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        try run()
        forward.reset()

        // Four arms, interleaved in one process:
        //   0  batched fill + shared expert committed before the fill (new)
        //   1  fill skipped entirely (the fill's share)
        //   2  serial fill + shared expert after the routed experts (old)
        //   3  batched fill + shared expert after the routed experts
        //      (isolates the OVERLAP from the fill batching)
        var arms: [[Double]] = [[], [], [], []]
        var withBytes: UInt64 = 0
        for round in 0..<6 {
            for arm in 0..<4 {
                forward.reset()
                arena.evictAll()
                arena.resetCounters()
                arena.skipsExpertFill = arm == 1
                forward.usesSerialExpertFill = arm == 2
                forward.usesSerialSharedExpertOrder = arm == 2 || arm == 3
                forward.recordsStageTiming = false
                let started = CFAbsoluteTimeGetCurrent()
                try run()
                let elapsed = CFAbsoluteTimeGetCurrent() - started
                arms[arm].append(elapsed)
                if arm == 0 { withBytes = arena.statistics.bytesRead }
            }
            let m = arms.map { $0.min()! }
            print(String(format: "🔎 [nemochonk arena fill] round %d: overlap %.2f s, "
                         + "batched %.2f s, serial %.2f s, skipped %.2f s",
                         round, m[0], m[3], m[2], m[1]))
        }
        let m = arms.map { $0.min()! }
        let gigabytes = Double(withBytes) / 1_073_741_824
        print(String(format: "🔎 [nemochonk arena fill] overlap %.2f s, batched %.2f s, "
                     + "serial %.2f s, skipped %.2f s; %.2f GB read",
                     m[0], m[3], m[2], m[1], gigabytes))
        print(String(format: "🔎 [nemochonk arena fill] fill batching %.3fx (%.0f ms), "
                     + "shared-expert overlap %.3fx (%.0f ms), fill share %.0f ms of %.2f s",
                     m[2] / m[3], (m[2] - m[3]) * 1000,
                     m[3] / m[0], (m[3] - m[0]) * 1000,
                     (m[0] - m[1]) * 1000, m[0]))
        arena.skipsExpertFill = false
        forward.usesSerialExpertFill = false
        forward.usesSerialSharedExpertOrder = false
        let a = m[0]
        XCTAssertGreaterThan(a, 0)
    }

    /// The router flush's share of the wall, MEASURED rather than inferred.
    ///
    /// The plan has carried "928 flushes at 0.138 ms = 128 ms" since the
    /// indexer skip, when the queue was EMPTY behind the flush. The shared
    /// expert is now committed before the arena fill, so the queue is busy and
    /// the round trip is what is left. This skips the flush (the router GEMV
    /// is still encoded, so the GPU window is unchanged) and reads the clock.
    func testTheRouterFlushShareOfTheWall() throws {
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

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        try run()
        forward.reset()

        let arena = try XCTUnwrap(forward.expertArena)
        // Record the reference routing ONCE, then replay it in the skip arm:
        // both arms then route to the same experts and the arena traffic is
        // identical, so the delta is the round trip alone. (Reusing the
        // previous block's selection instead changed the hit rate -- 9.55 GB
        // read against 4.79 GB -- and the delta was not the flush.)
        forward.reset()
        forward.recordsRouterSelections = true
        try run()
        forward.recordsRouterSelections = false
        let recorded = forward.recordedRouterSelectionCount
        let recordedSelections = forward.recordedRouterSelectionsSnapshot
        print("🔎 [nemochonk router flush] recorded \(recorded) MoE block selections")

        var withFlush: [Double] = []
        var without: [Double] = []
        var bytes: [UInt64] = [0, 0]
        for round in 0..<6 {
            for skip in [false, true] {
                forward.reset()
                // `reset()` clears the recording (it belongs to the sequence),
                // so put the captured routing back for both arms to replay.
                forward.recordedRouterSelectionsSnapshot = recordedSelections
                arena.evictAll()
                arena.resetCounters()
                forward.skipsRouterFlush = skip
                forward.recordsStageTiming = false
                let started = CFAbsoluteTimeGetCurrent()
                try run()
                let elapsed = CFAbsoluteTimeGetCurrent() - started
                if skip {
                    without.append(elapsed)
                    bytes[1] = arena.statistics.bytesRead
                } else {
                    withFlush.append(elapsed)
                    bytes[0] = arena.statistics.bytesRead
                }
            }
            let a = withFlush.min()!, b = without.min()!
            print(String(format: "🔎 [nemochonk router flush] round %d: with %.2f s, "
                         + "skipped %.2f s, delta %.0f ms", round, a, b, (a - b) * 1000))
        }
        let a = withFlush.min()!, b = without.min()!
        print(String(format: "🔎 [nemochonk router flush] %.0f ms of %.2f s (%.1f%% of the wall), "
                     + "%.2f s without it; %.3f ms a flush over 928",
                     (a - b) * 1000, a, 100 * (a - b) / a, b, (a - b) * 1000 / 928))
        print(String(format: "🔎 [nemochonk router flush] bytes read %.2f GB with the flush, "
                     + "%.2f GB without (must match: the same experts either way)",
                     Double(bytes[0]) / 1_073_741_824, Double(bytes[1]) / 1_073_741_824))
        forward.skipsRouterFlush = false
        XCTAssertEqual(bytes[0], bytes[1], "the two arms must route to the same experts")
        XCTAssertGreaterThan(a, 0)
    }

    /// The expert fill's four ranges do NOT coalesce -- measured, and slower.
    ///
    /// Every routed expert in the published checkpoint has its four tensors
    /// contiguous in the same shard, in exactly the slot layout's order, so a
    /// fill looked like one `pread` of 3,342,336 bytes instead of four. It is
    /// not: the four-range form runs `concurrentPerform` over the four ranges,
    /// and that parallelism is worth more than the syscalls. The seam is kept
    /// so the A/B can be re-run; the split read is the default.
    func testTheExpertFillCoalescesIntoOneRead() throws {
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
        let arena = try XCTUnwrap(forward.expertArena)

        // Every routed expert's four tensors are contiguous in one shard, in
        // the slot layout's order.
        var coalesced = 0
        var split = 0
        for layer in 0..<config.blocks.count {
            for expert in 0..<config.moe.numExperts {
                guard let offsets = NemoChonkExpertOffsets.resolve(
                    layer: layer, expert: expert, catalog: catalog) else { continue }
                if offsets.coalescedRange(geometry: arena.geometry) != nil {
                    coalesced += 1
                } else {
                    split += 1
                }
            }
        }
        print("🔎 [nemochonk coalesce] \(coalesced) expert(s) coalesce, \(split) do not")
        XCTAssertEqual(split, 0, "the published checkpoint's experts are contiguous")

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        try run()
        forward.reset()

        var coalescedArm: [Double] = []
        var splitArm: [Double] = []
        for round in 0..<6 {
            for coalesce in [false, true] {
                forward.reset()
                arena.evictAll()
                arena.resetCounters()
                arena.usesCoalescedExpertRead = coalesce
                forward.recordsStageTiming = false
                let started = CFAbsoluteTimeGetCurrent()
                try run()
                let elapsed = CFAbsoluteTimeGetCurrent() - started
                if coalesce { coalescedArm.append(elapsed) } else { splitArm.append(elapsed) }
            }
            let a = coalescedArm.min()!, b = splitArm.min()!
            print(String(format: "🔎 [nemochonk coalesce] round %d: one read %.2f s, "
                         + "four reads %.2f s, %.3fx", round, a, b, b / a))
        }
        let a = coalescedArm.min()!, b = splitArm.min()!
        print(String(format: "🔎 [nemochonk coalesce] one read %.2f s vs four reads %.2f s: "
                     + "%.3fx, %.0f ms saved", a, b, b / a, (b - a) * 1000))
        arena.usesCoalescedExpertRead = false
        XCTAssertGreaterThan(a, 0)
    }

    /// The MoE router is selected and committed BEFORE the mixer, so the
    /// mixer + shared expert run on the GPU behind the router buffer while the
    /// host waits for the selection, fills the arena and encodes the routed
    /// experts -- INTERLEAVED in one process.
    ///
    /// The timeline (`testWhereTheGPUIsIdle`) showed 294 ms of GPU idle, of
    /// which 192 ms was the gap between the router buffer ending and the
    /// shared buffer starting. The router reads only `shortcut` (read at block
    /// input), so it can run before the mixer. `usesSerialRouterOrder` is the
    /// revert toggle; the two arms must be bit-identical because a commit is
    /// not a wait and the queue is in-order.
    func testTheRouterRunsBeforeTheMixer() throws {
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
        let arena = try XCTUnwrap(forward.expertArena)

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        try run()
        forward.reset()

        var hoisted: [Double] = []
        var serial: [Double] = []
        var bytes: [UInt64] = [0, 0]
        for round in 0..<6 {
            for useSerial in [true, false] {
                forward.reset()
                arena.evictAll()
                arena.resetCounters()
                forward.usesSerialRouterOrder = useSerial
                forward.recordsStageTiming = false
                let started = CFAbsoluteTimeGetCurrent()
                try run()
                let elapsed = CFAbsoluteTimeGetCurrent() - started
                if useSerial {
                    serial.append(elapsed)
                    bytes[0] = arena.statistics.bytesRead
                } else {
                    hoisted.append(elapsed)
                    bytes[1] = arena.statistics.bytesRead
                }
            }
            let a = serial.min()!, b = hoisted.min()!
            print(String(format: "🔎 [nemochonk router order] round %d: serial %.2f s, "
                         + "hoisted %.2f s, %.3fx", round, a, b, a / b))
        }
        let a = serial.min()!, b = hoisted.min()!
        print(String(format: "🔎 [nemochonk router order] serial %.2f s vs hoisted %.2f s: "
                     + "%.3fx, %.0f ms saved; bytes read %.2f GB vs %.2f GB",
                     a, b, a / b, (a - b) * 1000,
                     Double(bytes[0]) / 1_073_741_824, Double(bytes[1]) / 1_073_741_824))
        forward.usesSerialRouterOrder = false
        XCTAssertEqual(bytes[0], bytes[1], "the two arms must read the same experts")
        XCTAssertLessThan(b, a, "the hoisted router must be the faster arm")

        // The two arms must be the same arithmetic: a commit is not a wait and
        // the queue is in-order, so the logits must be bit-identical.
        forward.reset()
        forward.usesSerialRouterOrder = true
        var serialLogits: [Float] = []
        for (position, token) in tokens.enumerated() {
            if position == positions - 1 {
                serialLogits = try forward.forwardToken(token, position: position)
            } else {
                try forward.forwardTokenWithoutHead(token, position: position)
            }
        }
        forward.reset()
        forward.usesSerialRouterOrder = false
        var hoistedLogits: [Float] = []
        for (position, token) in tokens.enumerated() {
            if position == positions - 1 {
                hoistedLogits = try forward.forwardToken(token, position: position)
            } else {
                try forward.forwardTokenWithoutHead(token, position: position)
            }
        }
        var worst: Float = 0
        XCTAssertEqual(serialLogits.count, hoistedLogits.count, "serialLogits and hoistedLogits differ in length")
        for i in 0..<min(serialLogits.count, hoistedLogits.count) {

            worst = nemoWorstMagnitude(worst, abs(serialLogits[i] - hoistedLogits[i]))
        }
        print("🔎 [nemochonk router order] logits max abs \(worst)")
        XCTAssertEqual(worst, 0, "the hoisted router must be bit-identical")
    }

    /// The routed experts are committed as soon as they are encoded, so the
    /// GPU starts the 0.84 s expert window while the host encodes the rest of
    /// the block and the next block's mixer and router -- INTERLEAVED in one
    /// process.
    ///
    /// The router flush blocks the host until the queue drains, so right after
    /// it the GPU only has the shared expert's ~0.14 ms window while the host
    /// has the arena fill plus the encode of the rest of the block. The
    /// routed-expert window is ~4x that encode, so committing the expert
    /// buffer early overlaps them. A commit is not a wait and the queue is
    /// in-order, so the two arms must be bit-identical.
    func testTheRoutedExpertsAreCommittedBeforeTheRestOfTheBlock() throws {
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
        let arena = try XCTUnwrap(forward.expertArena)

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        try run()
        forward.reset()

        var early: [Double] = []
        var serial: [Double] = []
        var bytes: [UInt64] = [0, 0]
        for round in 0..<6 {
            for useSerial in [true, false] {
                forward.reset()
                arena.evictAll()
                arena.resetCounters()
                forward.usesSerialRoutedExpertCommit = useSerial
                forward.recordsStageTiming = false
                let started = CFAbsoluteTimeGetCurrent()
                try run()
                let elapsed = CFAbsoluteTimeGetCurrent() - started
                if useSerial {
                    serial.append(elapsed)
                    bytes[0] = arena.statistics.bytesRead
                } else {
                    early.append(elapsed)
                    bytes[1] = arena.statistics.bytesRead
                }
            }
            let a = serial.min()!, b = early.min()!
            print(String(format: "🔎 [nemochonk expert commit] round %d: serial %.2f s, "
                         + "early commit %.2f s, %.3fx", round, a, b, a / b))
        }
        let a = serial.min()!, b = early.min()!
        print(String(format: "🔎 [nemochonk expert commit] serial %.2f s vs early commit %.2f s: "
                     + "%.3fx, %.0f ms saved; bytes read %.2f GB vs %.2f GB",
                     a, b, a / b, (a - b) * 1000,
                     Double(bytes[0]) / 1_073_741_824, Double(bytes[1]) / 1_073_741_824))
        forward.usesSerialRoutedExpertCommit = false
        XCTAssertEqual(bytes[0], bytes[1], "the two arms must read the same experts")
        // The early commit was 1.014x when it landed; after the router hoist
        // and the float4 Householder shrank the wall it is 1.001-1.016x across
        // runs (1.004x on the final build), so a strict `b < a` is a coin
        // flip. The assertion is that it does not REGRESS, and the printed
        // ratio is the measurement.
        XCTAssertLessThanOrEqual(b, a * 1.01,
                                   "the early commit must not be slower than the serial order")

        // The two arms must be the same arithmetic: a commit is not a wait and
        // the queue is in-order, so the logits must be bit-identical.
        forward.reset()
        forward.usesSerialRoutedExpertCommit = true
        var serialLogits: [Float] = []
        for (position, token) in tokens.enumerated() {
            if position == positions - 1 {
                serialLogits = try forward.forwardToken(token, position: position)
            } else {
                try forward.forwardTokenWithoutHead(token, position: position)
            }
        }
        forward.reset()
        forward.usesSerialRoutedExpertCommit = false
        var earlyLogits: [Float] = []
        for (position, token) in tokens.enumerated() {
            if position == positions - 1 {
                earlyLogits = try forward.forwardToken(token, position: position)
            } else {
                try forward.forwardTokenWithoutHead(token, position: position)
            }
        }
        var worst: Float = 0
        XCTAssertEqual(serialLogits.count, earlyLogits.count, "serialLogits and earlyLogits differ in length")
        for i in 0..<min(serialLogits.count, earlyLogits.count) {

            worst = nemoWorstMagnitude(worst, abs(serialLogits[i] - earlyLogits[i]))
        }
        print("🔎 [nemochonk expert commit] logits max abs \(worst)")
        XCTAssertEqual(worst, 0, "the early commit must be bit-identical")
    }

    /// Where the GPU is idle, from a real command-buffer timeline.
    ///
    /// `gpuStartTime`/`gpuEndTime` share the `mach_absolute_time` clock with
    /// `DispatchTime.now()`, so each buffer's GPU window can be laid over the
    /// host's own work. This prints the GPU busy time, the idle gaps grouped
    /// by the label of the buffer the GPU was waiting for, and the host spans
    /// inside a MoE block.
    func testWhereTheGPUIsIdle() throws {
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
        let arena = try XCTUnwrap(forward.expertArena)

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        try run()
        forward.reset()
        arena.evictAll()
        arena.resetCounters()
        forward.recordsTimeline = true
        forward.resetStageTiming()
        let started = DispatchTime.now().uptimeNanoseconds
        try run()
        let finished = DispatchTime.now().uptimeNanoseconds
        forward.recordsTimeline = false

        let entries = forward.timeline
        XCTAssertGreaterThan(entries.count, 0)
        for entry in entries {
            XCTAssertGreaterThanOrEqual(
                entry.hostDone, entry.hostCommit, "a buffer finished before it was committed"
            )
            XCTAssertTrue(
                entry.gpuEnd == 0 || entry.gpuEnd >= entry.gpuStart,
                "a GPU window ended before it started: \(entry.gpuStart)..\(entry.gpuEnd)"
            )
        }
        if ProcessInfo.processInfo.environment["NEMOCHONK_TIMELINE_DUMP"] != nil {
            // One line per command buffer and per host span, in ns since boot
            // on the shared `mach_absolute_time` clock, for an offline read.
            var lines: [String] = []
            for (i, entry) in entries.enumerated() {
                lines.append(String(format: "BUF %d %@ %llu %llu %llu %llu",
                                     i, entry.label, entry.hostCommit, entry.hostDone,
                                     entry.gpuStart, entry.gpuEnd))
            }
            for span in forward.hostSpans {
                lines.append(String(format: "SPAN %@ %llu %llu", span.name, span.start, span.end))
            }
            try lines.joined(separator: "\n").write(
                toFile: "/tmp/nc_timeline.tsv", atomically: true, encoding: .utf8)
        }
        // The GPU busy time is the union of the windows, clipped to the run.
        let windows: [(UInt64, UInt64)] = entries
            .filter { $0.gpuEnd > $0.gpuStart }
            .map { (max($0.gpuStart, started), min($0.gpuEnd, finished)) }
            .sorted { $0.0 < $1.0 }
        var merged: [(UInt64, UInt64)] = []
        for window in windows {
            if let last = merged.last, window.0 <= last.1 {
                merged[merged.count - 1] = (last.0, max(last.1, window.1))
            } else {
                merged.append(window)
            }
        }
        let busy = merged.reduce(UInt64(0)) { $0 + ($1.1 - $1.0) }
        let wall = finished - started
        print(String(format: "🔎 [nemochonk timeline] %d command buffers, wall %.0f ms, "
                     + "GPU busy %.0f ms (%.1f%%), GPU idle %.0f ms",
                     entries.count, Double(wall) / 1e6, Double(busy) / 1e6,
                     100 * Double(busy) / Double(wall), Double(wall - busy) / 1e6))

        // Attribute every idle gap to the label of the buffer the GPU waited
        // for and whether the host had already committed it when the GPU went
        // idle (host was encoding) or not (driver / queue latency).
        var idleByLabel: [String: UInt64] = [:]
        var countByLabel: [String: Int] = [:]
        var hostLateByLabel: [String: UInt64] = [:]
        for i in 1..<merged.count {
            let gapStart = merged[i - 1].1
            let gapEnd = merged[i].0
            let gap = gapEnd - gapStart
            guard gap > 0 else { continue }
            // The first buffer whose GPU window starts at gapEnd.
            let next = entries.first(where: {
                $0.gpuEnd > $0.gpuStart && $0.gpuStart <= gapEnd && $0.gpuEnd >= gapEnd
            })
            let label = next?.label ?? "unknown"
            idleByLabel[label, default: 0] += gap
            countByLabel[label, default: 0] += 1
            if let next, next.hostCommit > gapStart {
                hostLateByLabel[label, default: 0] += min(gapEnd, next.hostCommit) - gapStart
            }
        }
        let totalIdle = merged.count > 1 ? merged.last!.1 - merged.first!.0 - busy : 0
        print(String(format: "🔎 [nemochonk timeline] idle between first and last GPU window: %.0f ms",
                     Double(totalIdle) / 1e6))
        for (label, ns) in idleByLabel.sorted(by: { $0.value > $1.value }).prefix(12) {
            print(String(format: "🔎 [nemochonk timeline]   idle before %-22@ %.0f ms in %d gap(s), "
                         + "host still encoding %.0f ms",
                         label as NSString, Double(ns) / 1e6, countByLabel[label]!,
                         Double(hostLateByLabel[label] ?? 0) / 1e6))
        }
        var spansByName: [String: (count: Int, total: UInt64)] = [:]
        for span in forward.hostSpans {
            var entry = spansByName[span.name] ?? (0, 0)
            entry.count += 1
            entry.total += span.end - span.start
            spansByName[span.name] = entry
        }
        for (name, entry) in spansByName.sorted(by: { $0.value.total > $1.value.total }) {
            print(String(format: "🔎 [nemochonk timeline]   host span %-16@ %.0f ms over %d call(s), "
                         + "%.3f ms each", name as NSString, Double(entry.total) / 1e6,
                         entry.count, Double(entry.total) / 1e6 / Double(entry.count)))
        }
        let arenaStats = arena.statistics
        print(String(format: "🔎 [nemochonk timeline] host wait %.0f ms, router readback %.1f ms, "
                     + "arena fill %.0f ms (pread %.0f ms)",
                     Double(forward.waitNanoseconds) / 1e6,
                     Double(forward.hostRouterNanoseconds) / 1e6,
                     Double(forward.hostArenaNanoseconds) / 1e6,
                     Double(arenaStats.preadNanoseconds) / 1e6))
        XCTAssertGreaterThan(wall, 0)
    }

    /// The arena fill from the ALREADY-MAPPED shards (`memcpy`) against the
    /// `pread` one -- INTERLEAVED in one process.
    ///
    /// The engine's zero-copy Metal buffers wrap the Rust `mmap` of each shard
    /// file, so the arena's bytes are already in the address space: a fill can
    /// be a `memcpy` instead of a syscall. The timeline
    /// (`testWhereTheGPUIsIdle`) shows the fill outrunning the shared expert's
    /// GPU window, so this is the remaining idle before the routed experts.
    ///
    /// Both arms read the same bytes into the same slots (the slot bookkeeping
    /// is `prefill`'s own), so the logits must be bit-identical.
    func testTheMappedExpertFillAgainstThePreadOne() throws {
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
        let arena = try XCTUnwrap(forward.expertArena)

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        try run()
        forward.reset()

        var mappedArm: [Double] = []
        var preadArm: [Double] = []
        var bytes: [UInt64] = [0, 0]
        for round in 0..<6 {
            for useMapped in [false, true] {
                forward.reset()
                arena.evictAll()
                arena.resetCounters()
                forward.usesMappedExpertFill = useMapped
                forward.recordsStageTiming = false
                let started = CFAbsoluteTimeGetCurrent()
                try run()
                let elapsed = CFAbsoluteTimeGetCurrent() - started
                if useMapped {
                    mappedArm.append(elapsed)
                    bytes[1] = arena.statistics.bytesRead
                } else {
                    preadArm.append(elapsed)
                    bytes[0] = arena.statistics.bytesRead
                }
            }
            let a = preadArm.min()!, b = mappedArm.min()!
            print(String(format: "🔎 [nemochonk mapped fill] round %d: pread %.2f s, "
                         + "mapped %.2f s, %.3fx", round, a, b, a / b))
        }
        let a = preadArm.min()!, b = mappedArm.min()!
        print(String(format: "🔎 [nemochonk mapped fill] pread %.2f s vs mapped %.2f s: "
                     + "%.3fx, %.0f ms saved; bytes read %.2f GB vs %.2f GB",
                     a, b, a / b, (a - b) * 1000,
                     Double(bytes[0]) / 1_073_741_824, Double(bytes[1]) / 1_073_741_824))
        forward.usesMappedExpertFill = true
        XCTAssertEqual(bytes[0], bytes[1], "the two arms must read the same experts")
        XCTAssertLessThan(b, a, "the mapped fill must be the faster arm")

        // Bit-identity: the same bytes into the same slots.
        forward.reset()
        forward.usesMappedExpertFill = false
        var preadLogits: [Float] = []
        for (position, token) in tokens.enumerated() {
            if position == positions - 1 {
                preadLogits = try forward.forwardToken(token, position: position)
            } else {
                try forward.forwardTokenWithoutHead(token, position: position)
            }
        }
        forward.reset()
        forward.usesMappedExpertFill = true
        var mappedLogits: [Float] = []
        for (position, token) in tokens.enumerated() {
            if position == positions - 1 {
                mappedLogits = try forward.forwardToken(token, position: position)
            } else {
                try forward.forwardTokenWithoutHead(token, position: position)
            }
        }
        var worst: Float = 0
        XCTAssertEqual(preadLogits.count, mappedLogits.count, "preadLogits and mappedLogits differ in length")
        for i in 0..<min(preadLogits.count, mappedLogits.count) {

            worst = nemoWorstMagnitude(worst, abs(preadLogits[i] - mappedLogits[i]))
        }
        print("🔎 [nemochonk mapped fill] logits max abs \(worst)")
        XCTAssertEqual(worst, 0, "the mapped fill must be bit-identical")
    }

    /// The Householder's threadgroup width, INTERLEAVED in one process.
    ///
    /// `nemo_gdp_householder_slots` is one thread per (head, row) -- 1,536
    /// threads -- with no threadgroup-level work. At the default 256 that is 6
    /// threadgroups on a 40-core GPU; at 32 it is 48. Isolated, 32 measured
    /// 0.371 ms against 0.406 ms at 256. The arithmetic is per-thread and
    /// unchanged, so the logits must be bit-identical.
    func testTheHouseholderThreadgroupWidth() throws {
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
        let arena = try XCTUnwrap(forward.expertArena)

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        try run()
        forward.reset()

        var narrow: [Double] = []
        var wide: [Double] = []
        var bytes: [UInt64] = [0, 0]
        for round in 0..<6 {
            for perGroup in [256, 32] {
                forward.reset()
                arena.evictAll()
                arena.resetCounters()
                forward.householderThreadsPerGroup = perGroup
                forward.recordsStageTiming = false
                let started = CFAbsoluteTimeGetCurrent()
                try run()
                let elapsed = CFAbsoluteTimeGetCurrent() - started
                if perGroup == 32 {
                    narrow.append(elapsed)
                    bytes[1] = arena.statistics.bytesRead
                } else {
                    wide.append(elapsed)
                    bytes[0] = arena.statistics.bytesRead
                }
            }
            let a = wide.min()!, b = narrow.min()!
            print(String(format: "🔎 [nemochonk householder lanes] round %d: 256/group %.2f s, "
                         + "32/group %.2f s, %.3fx", round, a, b, a / b))
        }
        let a = wide.min()!, b = narrow.min()!
        print(String(format: "🔎 [nemochonk householder lanes] 256/group %.2f s vs 32/group %.2f s: "
                     + "%.3fx, %.0f ms saved; bytes read %.2f GB vs %.2f GB",
                     a, b, a / b, (a - b) * 1000,
                     Double(bytes[0]) / 1_073_741_824, Double(bytes[1]) / 1_073_741_824))
        forward.householderThreadsPerGroup = 32
        XCTAssertEqual(bytes[0], bytes[1], "the two arms must read the same experts")

        forward.reset()
        forward.householderThreadsPerGroup = 256
        var wideLogits: [Float] = []
        for (position, token) in tokens.enumerated() {
            if position == positions - 1 {
                wideLogits = try forward.forwardToken(token, position: position)
            } else {
                try forward.forwardTokenWithoutHead(token, position: position)
            }
        }
        forward.reset()
        forward.householderThreadsPerGroup = 32
        var narrowLogits: [Float] = []
        for (position, token) in tokens.enumerated() {
            if position == positions - 1 {
                narrowLogits = try forward.forwardToken(token, position: position)
            } else {
                try forward.forwardTokenWithoutHead(token, position: position)
            }
        }
        var worst: Float = 0
        XCTAssertEqual(wideLogits.count, narrowLogits.count, "wideLogits and narrowLogits differ in length")
        for i in 0..<min(wideLogits.count, narrowLogits.count) {

            worst = nemoWorstMagnitude(worst, abs(wideLogits[i] - narrowLogits[i]))
        }
        print("🔎 [nemochonk householder lanes] logits max abs \(worst)")
        XCTAssertEqual(worst, 0, "the threadgroup width must not change the arithmetic")
    }

    /// The two-row-per-threadgroup BF16 GEMV against the one-row form,
    /// INTERLEAVED in one process.
    ///
    /// `nemo_bf16_gemv_rows8` loads the block's eight input vectors once per
    /// four weight elements -- eight `float4` loads per `ushort4` of weight --
    /// so its input traffic is sixteen times its weight traffic and it measured
    /// ~290 GB/s where a weight-only control reaches ~600 GB/s.
    /// `nemo_bf16_gemv_rows8_x2` gives a threadgroup two consecutive output
    /// rows and hoists the input loads over both. Each row's accumulation order
    /// is the one-row kernel's, so the logits must be bit-identical.
    ///
    /// NEGATIVE RESULT: 1.147x isolated but **0.994x in situ** (one row
    /// 1.56 s, two rows 1.57 s), so the seam is off by default.
    func testTheTwoRowGemvAgainstTheOneRowOne() throws {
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
        let arena = try XCTUnwrap(forward.expertArena)

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        try run()
        forward.reset()

        var pairArm: [Double] = []
        var singleArm: [Double] = []
        var bytes: [UInt64] = [0, 0]
        var pairGpu: [Double] = []
        var singleGpu: [Double] = []
        for round in 0..<6 {
            for usePair in [false, true] {
                forward.reset()
                arena.evictAll()
                arena.resetCounters()
                forward.usesTwoRowGemv = usePair
                forward.recordsStageTiming = true
                forward.recordsTimeline = true
                forward.resetStageTiming()
                let started = CFAbsoluteTimeGetCurrent()
                try run()
                let elapsed = CFAbsoluteTimeGetCurrent() - started
                forward.recordsTimeline = false
                if round == 0 {
                    print("🔎 [nemochonk two-row gemv] arm \(usePair ? "two rows" : "one row"): "
                          + "rows8 \(forward.dispatchesByKernel[NemoChonkKernels.bf16GemvRows8] ?? 0), "
                          + "rows8_x2 \(forward.dispatchesByKernel[NemoChonkKernels.bf16GemvRows8Pair] ?? 0)")
                }
                let gpuBusy = forward.timeline.reduce(0.0) {
                    $0 + max(0.0, Double($1.gpuEnd) - Double($1.gpuStart))
                } / 1e9
                if usePair {
                    pairArm.append(elapsed)
                    pairGpu.append(gpuBusy)
                    bytes[1] = arena.statistics.bytesRead
                } else {
                    singleArm.append(elapsed)
                    singleGpu.append(gpuBusy)
                    bytes[0] = arena.statistics.bytesRead
                }
            }
            let a = singleArm.min()!, b = pairArm.min()!
            print(String(format: "🔎 [nemochonk two-row gemv] round %d: one row %.2f s "
                         + "(gpu %.2f s), two rows %.2f s (gpu %.2f s), %.3fx", round,
                         a, singleGpu.min()!, b, pairGpu.min()!, a / b))
        }
        let a = singleArm.min()!, b = pairArm.min()!
        print(String(format: "🔎 [nemochonk two-row gemv] one row %.2f s vs two rows %.2f s: "
                     + "%.3fx, %.0f ms saved; bytes read %.2f GB vs %.2f GB",
                     a, b, a / b, (a - b) * 1000,
                     Double(bytes[0]) / 1_073_741_824, Double(bytes[1]) / 1_073_741_824))
        forward.usesTwoRowGemv = false
        XCTAssertEqual(bytes[0], bytes[1], "the two arms must read the same experts")

        // Bit-identity: each row's accumulation order is the one-row kernel's.
        // The BLOCK path is the one that dispatches the two-row kernel --
        // `forwardToken` is slots = 1 and runs `bf16_gemv_rows` instead -- so
        // the comparison runs the 256 tokens through `forwardBlock`.
        func blockLogits() throws -> [Float] {
            forward.reset()
            var logits: [Float] = []
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                if let output = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                ) {
                    logits = output
                }
                start = end
            }
            return logits
        }
        forward.usesTwoRowGemv = false
        let singleLogits = try blockLogits()
        forward.usesTwoRowGemv = true
        let pairLogits = try blockLogits()
        var worst: Float = 0
        XCTAssertEqual(singleLogits.count, pairLogits.count, "singleLogits and pairLogits differ in length")
        for i in 0..<min(singleLogits.count, pairLogits.count) {

            worst = nemoWorstMagnitude(worst, abs(singleLogits[i] - pairLogits[i]))
        }
        print("🔎 [nemochonk two-row gemv] logits max abs \(worst)")
        XCTAssertEqual(worst, 0, "the two-row GEMV must be bit-identical")
    }

    /// The `float4`-load Householder against the scalar one, INTERLEAVED in
    /// one process.
    ///
    /// `nemo_gdp_householder_slots_vec4` is the same arithmetic in the same
    /// summation order -- the row state is read and written as `float4` -- so
    /// the logits must be bit-identical. Isolated it is 2.82x faster (0.131 ms
    /// against 0.370 ms for a block of eight at 32 threads per threadgroup).
    func testTheVectorizedHouseholder() throws {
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
        let arena = try XCTUnwrap(forward.expertArena)

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        try run()
        forward.reset()

        // The register-resident form is the default and would win the kernel
        // selection for the published 128-wide head at BOTH useVec arms, so
        // the scalar and vectorized forms would never run. Turn it off for
        // this comparison and restore it afterwards.
        forward.usesRegisterHouseholder = false
        var vectorized: [Double] = []
        var scalar: [Double] = []
        var bytes: [UInt64] = [0, 0]
        for round in 0..<6 {
            for useVec in [false, true] {
                forward.reset()
                arena.evictAll()
                arena.resetCounters()
                forward.usesVectorizedHouseholder = useVec
                forward.recordsStageTiming = false
                let started = CFAbsoluteTimeGetCurrent()
                try run()
                let elapsed = CFAbsoluteTimeGetCurrent() - started
                if useVec {
                    vectorized.append(elapsed)
                    bytes[1] = arena.statistics.bytesRead
                } else {
                    scalar.append(elapsed)
                    bytes[0] = arena.statistics.bytesRead
                }
            }
            let a = scalar.min()!, b = vectorized.min()!
            print(String(format: "🔎 [nemochonk householder vec4] round %d: scalar %.2f s, "
                         + "float4 %.2f s, %.3fx", round, a, b, a / b))
        }
        let a = scalar.min()!, b = vectorized.min()!
        print(String(format: "🔎 [nemochonk householder vec4] scalar %.2f s vs float4 %.2f s: "
                     + "%.3fx, %.0f ms saved; bytes read %.2f GB vs %.2f GB",
                     a, b, a / b, (a - b) * 1000,
                     Double(bytes[0]) / 1_073_741_824, Double(bytes[1]) / 1_073_741_824))
        forward.usesVectorizedHouseholder = true
        XCTAssertEqual(bytes[0], bytes[1], "the two arms must read the same experts")
        // The float4 arm was 1.154x when it landed; after the register-resident
        // form superseded it and the wall shrank, the two are within noise
        // (measured 0.999x, 1.4983 s against 1.4974 s on the final build), so a
        // strict `b < a` is a coin flip. The assertion is that it does not
        // REGRESS, and the printed ratio is the measurement.
        XCTAssertLessThanOrEqual(b, a * 1.01,
                                   "the float4 Householder must not be slower than the scalar one")

        forward.reset()
        forward.usesVectorizedHouseholder = false
        var scalarLogits: [Float] = []
        for (position, token) in tokens.enumerated() {
            if position == positions - 1 {
                scalarLogits = try forward.forwardToken(token, position: position)
            } else {
                try forward.forwardTokenWithoutHead(token, position: position)
            }
        }
        forward.reset()
        forward.usesVectorizedHouseholder = true
        var vectorizedLogits: [Float] = []
        for (position, token) in tokens.enumerated() {
            if position == positions - 1 {
                vectorizedLogits = try forward.forwardToken(token, position: position)
            } else {
                try forward.forwardTokenWithoutHead(token, position: position)
            }
        }
        var worst: Float = 0
        XCTAssertEqual(scalarLogits.count, vectorizedLogits.count, "scalarLogits and vectorizedLogits differ in length")
        for i in 0..<min(scalarLogits.count, vectorizedLogits.count) {

            worst = nemoWorstMagnitude(worst, abs(scalarLogits[i] - vectorizedLogits[i]))
        }
        print("🔎 [nemochonk householder vec4] logits max abs \(worst)")
        XCTAssertEqual(worst, 0, "the float4 Householder must be bit-identical")
        forward.usesRegisterHouseholder = true
    }


    /// The batched wide-residual read's threadgroup width, INTERLEAVED in one
    /// process.
    ///
    /// The kernel runs one threadgroup per position (eight for a block) and
    /// reduces a 3,072-wide mix. Isolated, 256 lanes is 0.0119 ms a dispatch
    /// and 1,024 lanes is 0.0062 ms; the graph measures 0.035 ms.
    ///
    /// NEGATIVE RESULT: 1,024 lanes is only 1.011x faster in situ and is NOT
    /// bit-identical (logits max abs 0.577, bytes read 9.54 GB against 9.55
    /// GB) -- the summation stride IS the threadgroup size, so the reduction
    /// order changes. The width stays at 256; the seam is kept so the A/B can
    /// be re-run.
    func testTheWideResidualReadThreadgroupWidth() throws {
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
        let arena = try XCTUnwrap(forward.expertArena)

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        try run()
        forward.reset()

        var arms: [Int: [Double]] = [:]
        var bytes: [UInt64] = [0, 0]
        let widths = [256, 512, 1024]
        for round in 0..<6 {
            for lanes in widths {
                forward.reset()
                arena.evictAll()
                arena.resetCounters()
                forward.wideResidualThreadsPerGroup = lanes
                forward.recordsStageTiming = false
                let started = CFAbsoluteTimeGetCurrent()
                try run()
                let elapsed = CFAbsoluteTimeGetCurrent() - started
                arms[lanes, default: []].append(elapsed)
                if lanes == 256 { bytes[0] = arena.statistics.bytesRead }
                if lanes == 1024 { bytes[1] = arena.statistics.bytesRead }
            }
            print(String(format: "🔎 [nemochonk wide residual lanes] round %d: 256 %.2f s, 512 %.2f s, 1024 %.2f s",
                         round, arms[256]!.min()!, arms[512]!.min()!, arms[1024]!.min()!))
        }
        let a = arms[256]!.min()!, b = arms[512]!.min()!, c = arms[1024]!.min()!
        print(String(format: "🔎 [nemochonk wide residual lanes] 256 %.2f s, 512 %.2f s (%.3fx), 1024 %.2f s (%.3fx); "
                     + "bytes read %.2f GB vs %.2f GB",
                     a, b, a / b, c, a / c,
                     Double(bytes[0]) / 1_073_741_824, Double(bytes[1]) / 1_073_741_824))
        forward.wideResidualThreadsPerGroup = 256
        XCTAssertGreaterThan(a, 0)

        func blockLogits(_ lanes: Int) throws -> [Float] {
            forward.reset()
            forward.wideResidualThreadsPerGroup = lanes
            var logits: [Float] = []
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                if let output = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                ) {
                    logits = output
                }
                start = end
            }
            return logits
        }
        let logits256 = try blockLogits(256)
        let logits1024 = try blockLogits(1024)
        var worst: Float = 0
        XCTAssertEqual(logits256.count, logits1024.count, "logits256 and logits1024 differ in length")
        for i in 0..<min(logits256.count, logits1024.count) {

            worst = nemoWorstMagnitude(worst, abs(logits256[i] - logits1024[i]))
        }
        print("🔎 [nemochonk wide residual lanes] logits max abs \(worst)")
        forward.wideResidualThreadsPerGroup = 256
        // Recorded, not asserted: the widths change the reduction order, so
        // this is a measurement of how far the arms diverge, not a gate.
        XCTAssertGreaterThan(worst, 0, "the threadgroup width changes the summation order")
    }

    /// The arena fill on a background queue, overlapped with the host encode
    /// of the routed-expert dispatches -- INTERLEAVED in one process.
    ///
    /// The GPU timeline showed ~34 ms of idle before the experts because the
    /// fill outruns the shared expert's GPU window. The read and the host
    /// encode are independent, so overlapping them looked like a win -- but it
    /// measured **1.000x** (serial 1.56 s, overlapped 1.56 s): in the blocks
    /// that have a gap the fill is ~1.4 ms while the host encode it could
    /// overlap is only ~0.06 ms, so the fill itself is the long pole. The
    /// seam defaults to false; the bytes and the slots are the same either way
    /// and the logits are bit-identical.
    func testTheExpertFillOverlapsTheExpertEncode() throws {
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
        let arena = try XCTUnwrap(forward.expertArena)

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        try run()
        forward.reset()

        var overlapped: [Double] = []
        var serial: [Double] = []
        var bytes: [UInt64] = [0, 0]
        for round in 0..<6 {
            for overlap in [false, true] {
                forward.reset()
                arena.evictAll()
                arena.resetCounters()
                forward.overlapsExpertFill = overlap
                forward.recordsStageTiming = false
                let started = CFAbsoluteTimeGetCurrent()
                try run()
                let elapsed = CFAbsoluteTimeGetCurrent() - started
                if overlap {
                    overlapped.append(elapsed)
                    bytes[1] = arena.statistics.bytesRead
                } else {
                    serial.append(elapsed)
                    bytes[0] = arena.statistics.bytesRead
                }
            }
            let a = serial.min()!, b = overlapped.min()!
            print(String(format: "🔎 [nemochonk fill overlap] round %d: serial %.2f s, "
                         + "overlapped %.2f s, %.3fx", round, a, b, a / b))
        }
        let a = serial.min()!, b = overlapped.min()!
        print(String(format: "🔎 [nemochonk fill overlap] serial %.2f s vs overlapped %.2f s: "
                     + "%.3fx, %.0f ms saved; bytes read %.2f GB vs %.2f GB",
                     a, b, a / b, (a - b) * 1000,
                     Double(bytes[0]) / 1_073_741_824, Double(bytes[1]) / 1_073_741_824))
        forward.overlapsExpertFill = false
        XCTAssertEqual(bytes[0], bytes[1], "the two arms must read the same experts")

        func blockLogits(_ overlap: Bool) throws -> [Float] {
            forward.reset()
            forward.overlapsExpertFill = overlap
            var logits: [Float] = []
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                if let output = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                ) {
                    logits = output
                }
                start = end
            }
            return logits
        }
        let serialLogits = try blockLogits(false)
        let overlappedLogits = try blockLogits(true)
        forward.overlapsExpertFill = false
        var worst: Float = 0
        XCTAssertEqual(serialLogits.count, overlappedLogits.count, "serialLogits and overlappedLogits differ in length")
        for i in 0..<min(serialLogits.count, overlappedLogits.count) {

            worst = nemoWorstMagnitude(worst, abs(serialLogits[i] - overlappedLogits[i]))
        }
        print("🔎 [nemochonk fill overlap] logits max abs \(worst)")
        XCTAssertEqual(worst, 0, "the overlapped fill must be bit-identical")
    }

    /// The register-resident Householder against the float4 one, INTERLEAVED
    /// in one process.
    ///
    /// `nemo_gdp_householder_slots_vec4` re-reads and re-writes the 128-wide
    /// row state from device memory for every slot; the register-resident form
    /// holds the 32 `float4`s in registers across the block. Bit-identical and
    /// 1.248x faster isolated (0.105 ms against 0.131 ms).
    func testTheRegisterResidentHouseholder() throws {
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
        let arena = try XCTUnwrap(forward.expertArena)

        let base = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                    34037, 23665, 37, 3, 21424, 4]
        let positions = 256
        let tokens = (0..<positions).map { base[$0 % base.count] }
        let width = NemoChonkMetalForward.maxBlockSlots

        func run() throws {
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                _ = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                )
                start = end
            }
        }

        try run()
        forward.reset()

        var registerArm: [Double] = []
        var float4Arm: [Double] = []
        var bytes: [UInt64] = [0, 0]
        for round in 0..<6 {
            for useRegister in [false, true] {
                forward.reset()
                arena.evictAll()
                arena.resetCounters()
                forward.usesRegisterHouseholder = useRegister
                forward.recordsStageTiming = false
                let started = CFAbsoluteTimeGetCurrent()
                try run()
                let elapsed = CFAbsoluteTimeGetCurrent() - started
                if useRegister {
                    registerArm.append(elapsed)
                    bytes[1] = arena.statistics.bytesRead
                } else {
                    float4Arm.append(elapsed)
                    bytes[0] = arena.statistics.bytesRead
                }
            }
            let a = float4Arm.min()!, b = registerArm.min()!
            print(String(format: "🔎 [nemochonk householder registers] round %d: float4 %.2f s, "
                         + "registers %.2f s, %.3fx", round, a, b, a / b))
        }
        let a = float4Arm.min()!, b = registerArm.min()!
        print(String(format: "🔎 [nemochonk householder registers] float4 %.2f s vs "
                     + "registers %.2f s: %.3fx, %.0f ms saved; bytes read %.2f GB vs %.2f GB",
                     a, b, a / b, (a - b) * 1000,
                     Double(bytes[0]) / 1_073_741_824, Double(bytes[1]) / 1_073_741_824))
        forward.usesRegisterHouseholder = true
        XCTAssertEqual(bytes[0], bytes[1], "the two arms must read the same experts")
        // 1.248x isolated when it landed; in situ the margin is narrower and
        // run-to-run drift is wider than it, so the assertion is that it does
        // not REGRESS and the printed ratio is the measurement (the same rule
        // the early-commit and slot-schedule gates use).
        XCTAssertLessThanOrEqual(b, a * 1.01,
                                   "the register-resident Householder must not be slower than float4")

        func blockLogits(_ useRegister: Bool) throws -> [Float] {
            forward.reset()
            forward.usesRegisterHouseholder = useRegister
            var logits: [Float] = []
            var start = 0
            while start < tokens.count {
                let end = min(start + width, tokens.count)
                if let output = try forward.forwardBlock(
                    tokens: Array(tokens[start..<end]), needsLogits: end == tokens.count
                ) {
                    logits = output
                }
                start = end
            }
            return logits
        }
        let float4Logits = try blockLogits(false)
        let registerLogits = try blockLogits(true)
        forward.usesRegisterHouseholder = true
        var worst: Float = 0
        XCTAssertEqual(float4Logits.count, registerLogits.count, "float4Logits and registerLogits differ in length")
        for i in 0..<min(float4Logits.count, registerLogits.count) {

            worst = nemoWorstMagnitude(worst, abs(float4Logits[i] - registerLogits[i]))
        }
        print("🔎 [nemochonk householder registers] logits max abs \(worst)")
        XCTAssertEqual(worst, 0, "the register-resident Householder must be bit-identical")
    }
}
