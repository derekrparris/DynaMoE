//
//  NemoChonkHostForwardTests.swift
//  DynaMoE
//
//  The Mistral 5 Nano host forward against the checkpoint's own reference.
//
//  The reference is `Tools/nemochonk_goldens.py`: an independent NumPy
//  transcription of the vLLM reference graph (`ml5_model.py` / `ml5_gdp.py` /
//  `ml5_smq.py` / `ml5_moe.py` / `ml5_wr.py`) reading the published shards
//  directly. It shares no code with `NemoChonkForward.swift`, so this is a
//  comparison between two implementations rather than a graph against itself.
//
//  The dump is `/tmp/nemochonk_host_goldens.json`, written beside the snapshot.
//  Every case SKIPS when it is absent: the comparison is real and was run, but
//  nothing here re-proves it on a machine without the dump.
//
//  The bar is the plan's: `abs(actual - reference) <= 5e-4 + 5e-4 * abs(reference)`
//  per logit. The selected expert ids and the indexer's top-k rows must match
//  EXACTLY -- a routing difference is a graph difference, not a rounding one.
//

import XCTest
import Metal
@testable import DynaMoE

final class NemoChonkHostForwardTests: XCTestCase {

    static let dumpPath = "/tmp/nemochonk_host_goldens.json"

    /// The engine owns the shard mappings, and the zero-copy buffers point into
    /// them: letting it go out of scope unmaps the weights under the runtime,
    /// so the test holds it.
    private var engine: DynaMoeEngine?

    private func dump() throws -> [String: Any] {
        guard FileManager.default.fileExists(atPath: Self.dumpPath),
              let data = try? Data(contentsOf: URL(fileURLWithPath: Self.dumpPath)),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw XCTSkip("no reference dump at \(Self.dumpPath): run Tools/nemochonk_goldens.py")
        }
        return object
    }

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
                FileManager.default.fileExists(
                    atPath: $0.appendingPathComponent("params.json").path
                )
            }) else {
            throw XCTSkip("the NemoChonk snapshot is not downloaded")
        }
        return snapshot
    }

    /// The host forward over the real snapshot: the engine's shard mappings,
    /// the catalog, and the snapshot weight source.
    private func makeForward() throws -> NemoChonkCPUForward {
        let directory = try snapshot()
        let engine = try DynaMoeEngine(filePath: directory.path)
        self.engine = engine
        let summary = try engine.getSummary()
        let config = try NemoChonkConfig.decode(
            contentsOf: directory.appendingPathComponent("params.json")
        )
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
        return NemoChonkCPUForward(
            config: config, weights: source,
            options: NemoChonkForwardOptions(maxPositions: 64)
        )
    }

    private func relative(_ actual: [Float], _ expected: [Float]) -> Float {
        var worst: Float = 0
        for i in 0..<min(actual.count, expected.count) {
            let d = abs(actual[i] - expected[i])
            let bar = 5e-4 + 5e-4 * abs(expected[i])
            worst = max(worst, d / bar)
        }
        return worst
    }

    /// One replay of the reference's token sequence, checked against every
    /// capture the dump holds: the logits, the final hidden row, the three
    /// residual streams after each of the 40 blocks, the 28 router selections
    /// and the 8 indexer selections.
    ///
    /// ONE replay, not one per capture: the host forward is scalar Swift over
    /// a 63 GB checkpoint, so a second pass over the same 16 tokens costs
    /// minutes for nothing.
    func testTheHostForwardMatchesTheReference() throws {
        let dump = try dump()
        let tokens = try XCTUnwrap(dump["tokens"] as? [Int])
        let expectedLogits = try XCTUnwrap(dump["logits"] as? [NSNumber]).map { $0.floatValue }
        let expectedHidden = try XCTUnwrap(dump["hidden"] as? [NSNumber]).map { $0.floatValue }
        let expectedBlocks = try XCTUnwrap(dump["blocks"] as? [[String: Any]])
        let expectedRouters = try XCTUnwrap(dump["routers"] as? [[String: Any]])
        let expectedIndexers = try XCTUnwrap(dump["indexers"] as? [[String: Any]])

        let forward = try makeForward()
        var captured: [Int: [Float]] = [:]
        forward.onBlockComplete = { index, streams in captured[index] = streams }
        var logits: [Float] = []
        for (position, token) in tokens.enumerated() {
            logits = try forward.forwardToken(token, position: position)
        }

        // 1. Logits at the last position.
        XCTAssertEqual(logits.count, expectedLogits.count)
        let worstLogit = relative(logits, expectedLogits)
        XCTAssertLessThanOrEqual(worstLogit, 1.0, "logits: worst ratio to the bar is \(worstLogit)")
        let argmax = logits.enumerated().max(by: { $0.element < $1.element })!.offset
        let expectedArgmax = expectedLogits.enumerated().max(by: { $0.element < $1.element })!.offset
        XCTAssertEqual(argmax, expectedArgmax, "argmax")

        // 2. The final hidden row (after the readout and the final norm).
        let hidden = forward.lastHidden
        XCTAssertEqual(hidden.count, expectedHidden.count)
        let worstHidden = relative(hidden, expectedHidden)
        XCTAssertLessThanOrEqual(worstHidden, 1.0, "hidden: worst ratio to the bar is \(worstHidden)")

        // 3. The three residual streams after every block.
        XCTAssertEqual(expectedBlocks.count, 40)
        for (index, block) in expectedBlocks.enumerated() {
            let expected = try XCTUnwrap(block["streams"] as? [NSNumber]).map { $0.floatValue }
            let actual = try XCTUnwrap(captured[index], "block \(index) did not complete")
            let worst = relative(actual, expected)
            XCTAssertLessThanOrEqual(
                worst, 1.0, "block \(index) streams: worst ratio to the bar is \(worst)"
            )
        }

        // 4. The router's selected experts and weights.
        XCTAssertEqual(expectedRouters.count, 28)
        for router in expectedRouters {
            let block = try XCTUnwrap(router["block"] as? Int)
            let experts = try XCTUnwrap(router["experts"] as? [Int])
            let weights = try XCTUnwrap(router["weights"] as? [NSNumber]).map { $0.floatValue }
            let actual = try XCTUnwrap(forward.routerSelections[block], "block \(block) routed")
            XCTAssertEqual(actual.experts, experts, "block \(block) expert ids")
            let worst = relative(actual.weights, weights)
            XCTAssertLessThanOrEqual(worst, 1.0, "block \(block) expert weights: \(worst)")
        }

        // 5. The indexer's causal top-k rows.
        XCTAssertEqual(expectedIndexers.count, 8)
        for indexer in expectedIndexers {
            let block = try XCTUnwrap(indexer["block"] as? Int)
            let selected = try XCTUnwrap(indexer["selected"] as? [Int])
            let actual = try XCTUnwrap(forward.indexerSelections[block], "block \(block) indexed")
            XCTAssertEqual(actual, selected, "block \(block) indexer selection")
        }
    }
}
