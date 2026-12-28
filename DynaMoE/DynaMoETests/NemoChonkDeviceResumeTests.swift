//
//  NemoChonkDeviceResumeTests.swift
//  DynaMoE
//
//  Phase 5's remaining exit gates, on the device graph:
//
//    * a follow-up turn resumes its prefix and matches a fresh prefill,
//    * a cancelled turn resumes exactly its committed prefix.
//
//  Both are the same claim from two directions: the state a resumed turn
//  starts from is the state a fresh run to the same position holds. The device
//  graph's `reusablePrefix` is the host sequence state's rule (the token
//  history is the authority, the answer is the whole stored sequence or
//  nothing), so a resume is only correct if the logits at the resumed position
//  equal the logits a fresh prefill produces there.
//
//  Opt-in: loads the 63 GB checkpoint.
//

import XCTest
import Metal
@testable import DynaMoE

final class NemoChonkDeviceResumeTests: XCTestCase {

    static let optInMarker = "/tmp/dynamoe_nemochonk_tool_turn"
    /// A short prompt: the reference prompt's first 6 tokens.
    static let prompt = [1, 36, 3745, 69242, 1322, 7435]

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

    private struct Loaded {
        let config: NemoChonkConfig
        let catalog: NemoChonkWeightCatalog
        let buffers: [UInt32: MTLBuffer]
        let device: MTLDevice
        let library: MTLLibrary
        let queue: MTLCommandQueue
    }

    private func load() throws -> Loaded {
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
        return Loaded(
            config: config, catalog: catalog, buffers: buffers,
            device: device, library: library, queue: queue
        )
    }

    private func makeForward(_ loaded: Loaded) throws -> NemoChonkMetalForward {
        try NemoChonkMetalForward(
            config: loaded.config, catalog: loaded.catalog, shardBuffers: loaded.buffers,
            device: loaded.device, commandQueue: loaded.queue, library: loaded.library,
            maxPositions: 64
        )
    }

    private func absDiff(_ actual: [Float], _ expected: [Float]) -> Float {
        var worst: Float = 0
        XCTAssertEqual(actual.count, expected.count, "actual and expected differ in length")
        for i in 0..<min(actual.count, expected.count) {

            worst = nemoWorstMagnitude(worst, abs(actual[i] - expected[i]))
        }
        return worst
    }

    /// A follow-up turn resumes its prefix and matches a fresh prefill.
    ///
    /// Turn 1 prefills `prompt` and generates two tokens. Turn 2's prompt is
    /// the stored sequence plus one more token. The resumed forward must skip
    /// the stored prefix, and the logits it produces at the new position must
    /// equal a FRESH forward's logits at that same position.
    func testAFollowUpTurnResumesItsPrefixAndMatchesAFreshPrefill() throws {
        guard FileManager.default.fileExists(atPath: Self.optInMarker) else {
            throw XCTSkip("opt-in: touch \(Self.optInMarker) to run the real-checkpoint gate")
        }
        let loaded = try load()
        let resumed = try makeForward(loaded)

        // Turn 1: prefill the prompt, then two generated tokens.
        var logits: [Float] = []
        for (position, token) in Self.prompt.enumerated() {
            logits = try resumed.forwardToken(token, position: position)
        }
        let first = UInt32(try XCTUnwrap(
            logits.indices.max(by: { logits[$0] < logits[$1] }), "empty logits"
        ))
        logits = try resumed.forwardToken(Int(first), position: Self.prompt.count)
        let second = UInt32(try XCTUnwrap(
            logits.indices.max(by: { logits[$0] < logits[$1] }), "empty logits"
        ))
        logits = try resumed.forwardToken(Int(second), position: Self.prompt.count + 1)
        let stored = resumed.storedPositions
        XCTAssertEqual(stored, Self.prompt.count + 2, "turn 1 stored its prompt and two tokens")

        // Turn 2's prompt extends the stored sequence by one token.
        let followUp = Self.prompt + [Int(first), Int(second), 21424]
        let proposal = stored
        let reusable = resumed.reusablePrefix(
            proposedPrefix: proposal, promptTokenIds: followUp
        )
        XCTAssertEqual(reusable, stored, "the whole stored sequence is provably resident")

        // The resumed forward runs only the last prompt position.
        let resumedLogits = try resumed.forwardToken(21424, position: stored)
        XCTAssertEqual(resumed.storedPositions, followUp.count)

        // A fresh forward over the same follow-up prompt.
        let fresh = try makeForward(loaded)
        var freshLogits: [Float] = []
        for (position, token) in followUp.enumerated() {
            freshLogits = try fresh.forwardToken(token, position: position)
        }

        let difference = absDiff(resumedLogits, freshLogits)
        print("🔎 [nemochonk resume] follow-up vs fresh logits max abs \(difference)")
        XCTAssertLessThanOrEqual(
            difference, 0.5,
            "a resumed turn must match a fresh prefill: max abs \(difference)"
        )
        let resumedArgmax = try XCTUnwrap(
            resumedLogits.indices.max(by: { resumedLogits[$0] < resumedLogits[$1] }),
            "empty resumed logits"
        )
        let freshArgmax = try XCTUnwrap(
            freshLogits.indices.max(by: { freshLogits[$0] < freshLogits[$1] }),
            "empty fresh logits"
        )
        XCTAssertEqual(resumedArgmax, freshArgmax, "argmax after a resume")
    }

    /// A cancelled turn resumes exactly its committed prefix.
    ///
    /// The turn runner cancels between draws, so the committed prefix is the
    /// positions the sequence actually forwarded. A resumed turn from that
    /// prefix must match a fresh run to the same position.
    func testACancelledTurnResumesExactlyItsCommittedPrefix() throws {
        guard FileManager.default.fileExists(atPath: Self.optInMarker) else {
            throw XCTSkip("opt-in: touch \(Self.optInMarker) to run the real-checkpoint gate")
        }
        let loaded = try load()
        let forward = try makeForward(loaded)

        // A turn that cancels after the prompt and one generated token.
        var cancelledAt = 0
        let settings = NemoChonkTurnRunner.Settings(maxTokens: 8, eosTokenIds: [2])
        let output = try NemoChonkTurnRunner.run(
            forward: forward,
            promptTokenIds: Self.prompt,
            settings: settings,
            sample: { logits, _ in
                let index = logits.indices.max(by: { logits[$0] < logits[$1] })
                return UInt32(index ?? 0)
            },
            decode: { ids in ids.map { String($0) }.joined(separator: ",") },
            isCancelled: {
                // Cancel once the prompt and one generated token are committed.
                if forward.storedPositions >= Self.prompt.count + 1 {
                    cancelledAt = forward.storedPositions
                    return true
                }
                return false
            }
        )
        XCTAssertTrue(output.cancelled, "the turn must report cancellation")
        let committed = forward.storedPositions
        XCTAssertGreaterThanOrEqual(committed, Self.prompt.count, "the prompt is committed")
        XCTAssertEqual(committed, cancelledAt, "the committed prefix is what was forwarded")

        // The committed prefix is the sequence's own token history: the prompt
        // plus whatever the turn drew before it cancelled.
        let committedTokens = forward.tokenHistory
        XCTAssertEqual(committedTokens.count, committed)
        // The resume prompt EXTENDS the committed prefix by the token to run:
        // the last prompt position is always run, so a prompt equal to the
        // stored sequence gets nothing.
        let nextToken = 21424
        let resumePrompt = committedTokens + [nextToken]
        XCTAssertEqual(
            forward.reusablePrefix(proposedPrefix: committed, promptTokenIds: resumePrompt),
            committed,
            "the committed prefix must be provably resident"
        )

        // Resume from the committed prefix: the next position's logits must
        // equal a fresh run to that position.
        let resumedLogits = try forward.forwardToken(nextToken, position: committed)

        let fresh = try makeForward(loaded)
        var freshLogits: [Float] = []
        for (position, token) in resumePrompt.enumerated() {
            freshLogits = try fresh.forwardToken(token, position: position)
        }
        let difference = absDiff(resumedLogits, freshLogits)
        print("🔎 [nemochonk resume] cancelled-resume vs fresh logits max abs \(difference)")
        XCTAssertLessThanOrEqual(
            difference, 0.5,
            "a cancelled turn must resume exactly its committed prefix: max abs \(difference)"
        )
    }

    /// An error path invalidates the sequence without zeroing the buffers: the
    /// next turn must see an empty sequence (`reusablePrefix` 0,
    /// `storedPositions` 0, no stale selections) and, after the `reset()` the
    /// turn runner performs for a zero reusable prefix, compute the same
    /// logits as a fresh executor.
    func testAnInvalidatedSequenceDropsItsStateAndTheNextTurnStartsFresh() throws {
        guard FileManager.default.fileExists(atPath: Self.optInMarker) else {
            throw XCTSkip("opt-in: touch \(Self.optInMarker) to run the real-checkpoint gate")
        }
        let loaded = try load()
        let forward = try makeForward(loaded)
        forward.reset()
        _ = try forward.forwardBlock(tokens: Self.prompt, needsLogits: false)
        XCTAssertEqual(forward.storedPositions, Self.prompt.count)
        XCTAssertEqual(
            forward.reusablePrefix(
                proposedPrefix: Self.prompt.count, promptTokenIds: Self.prompt + [21424]
            ),
            Self.prompt.count
        )
        XCTAssertFalse(forward.routerSelections.isEmpty)
        XCTAssertFalse(forward.indexerSelections.isEmpty)

        forward.invalidateSequence()
        XCTAssertEqual(forward.storedPositions, 0)
        XCTAssertTrue(forward.tokenHistory.isEmpty)
        XCTAssertTrue(forward.routerSelections.isEmpty)
        XCTAssertTrue(forward.indexerSelections.isEmpty)
        XCTAssertTrue(forward.lastHidden.isEmpty)
        XCTAssertEqual(
            forward.reusablePrefix(
                proposedPrefix: Self.prompt.count, promptTokenIds: Self.prompt + [21424]
            ),
            0
        )

        // What the turn runner does for a zero reusable prefix: reset, then
        // prefill from position 0. It must match a fresh executor.
        forward.reset()
        let logits = try forward.forwardToken(Self.prompt[0], position: 0)
        let fresh = try makeForward(loaded)
        fresh.reset()
        let freshLogits = try fresh.forwardToken(Self.prompt[0], position: 0)
        let difference = absDiff(logits, freshLogits)
        print("🔎 [nemochonk resume] invalidated vs fresh logits max abs \(difference)")
        XCTAssertLessThanOrEqual(
            difference, 1e-4,
            "an invalidated sequence must compute like a fresh one: max abs \(difference)"
        )
    }
}
