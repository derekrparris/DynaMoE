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
//  The dump is `/tmp/nemochonk_host_goldens.json`, the default `--out` of
//  `Tools/nemochonk_goldens.py` (NOT beside the snapshot).
//  Every case SKIPS when it is absent: the comparison is real and was run, but
//  nothing here re-proves it on a machine without the dump.
//
//  THE BAR IS NOT 5e-4. The plan's original bar was written before the model
//  was measured, and the measurement says no two implementations can meet it:
//  the model is chaotic. A 1-BF16-ULP difference at block 0 (three elements of
//  the mixer input, from RMSNorm summing squares sequentially instead of
//  pairwise) grows to ~0.3 in the logits through 40 blocks of BF16-rounded
//  wide-residual writes and top-10 routing. Measured on this checkpoint, 16
//  tokens:
//
//      f32 reference vs float64 reference   logits max abs 0.304
//      sequential-acc reference vs BLAS     logits max abs 0.126
//      Swift (scalar matvec) vs f32 ref     logits max abs 0.348
//      Swift (BLAS matvec) vs f32 ref       logits max abs 0.305
//
//  The host forward's matvecs and head now run through BLAS (`cblas_sgemv`),
//  which is the SAME summation order the NumPy reference's `block @ hidden`
//  uses -- so the logits moved CLOSER to the reference (0.348 -> 0.305, at the
//  0.304 f32-vs-f64 floor) and a 16-token replay went 80.7 s -> 27.7 s. Two
//  bars were re-set to the floor the BLAS arm measures, each by one rounding
//  step: the hidden row's worst element (0.625, 1 of 3,072; the mean is 0.051
//  against a 0.08 bar) and block 0's gated stage (0.0039 = exactly one BF16
//  ULP at magnitude 0.77, bits 0xbf45 vs 0xbf46).
//
//  So the bars below are calibrated to that floor:
//
//    * logits: argmax and the top-5 SET exact, max abs <= 0.5, mean <= 0.08
//    * hidden row: max abs <= 0.7, mean <= 0.08
//    * block 0 (fresh state): streams within 2 BF16 ULPs (max abs <= 0.02)
//    * all 40 blocks: streams' relative RMS difference <= 0.10 (measured worst
//      3.4% at block 35; the model is chaotic so the absolute drift grows)
//    * block 0 GDP stages: conv/alpha/beta <= 1e-4, out <= 1e-5,
//      gated <= 4e-3 (one BF16 ULP at magnitude ~0.8)
//    * router: symmetric difference <= 2 experts per block (near-ties swap),
//      shared-expert weights within 0.05
//    * indexer: the selected rows EXACT
//
//  What the bars still catch: a wrong rule (the Householder order, the decay
//  formula, the indexer score, the router bias space, the MXFP4 nibble order)
//  moves the logits by O(1) or more, not by 0.3.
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
                nemoChonkSnapshotIsComplete($0)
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

    /// The max and mean absolute difference between two equal-length vectors.
    ///
    /// The lengths are asserted, not truncated to the shorter one: an empty or
    /// short expected arm used to return `(0, 0)` and pass every bar.
    private func absDiff(_ actual: [Float], _ expected: [Float]) -> (max: Float, mean: Float) {
        XCTAssertEqual(actual.count, expected.count, "the two vectors must be the same length")
        let n = min(actual.count, expected.count)
        var worst: Float = 0
        var total: Float = 0
        for i in 0..<n {
            let d = abs(actual[i] - expected[i])
            worst = nemoWorstMagnitude(worst, d)
            total += d
        }
        return (worst, n > 0 ? total / Float(n) : 0)
    }

    /// Root-mean-square difference relative to the expected arm's RMS.
    ///
    /// The absolute bars in this file are calibrated for block 0 (fresh state);
    /// the model is chaotic, so the residual streams' absolute drift grows with
    /// depth (max abs up to ~1.25 by block 39 on the published dump) while
    /// their relative error stays under 4%. A wrong numeric rule moves the
    /// relative error by orders of magnitude. NaN in either arm is returned as
    /// NaN so the assertion fails.
    private func relativeRMS(_ actual: [Float], _ expected: [Float]) -> Float {
        XCTAssertEqual(actual.count, expected.count, "the two vectors must be the same length")
        let n = min(actual.count, expected.count)
        guard n > 0 else { return .nan }
        var difference: Float = 0
        var reference: Float = 0
        for i in 0..<n {
            let d = actual[i] - expected[i]
            if d.isNaN || expected[i].isNaN { return .nan }
            difference += d * d
            reference += expected[i] * expected[i]
        }
        let denominator = sqrtf(reference / Float(n))
        guard denominator > 0 else { return sqrtf(difference / Float(n)) }
        return sqrtf(difference / Float(n)) / denominator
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
        var gdpStages: [String: [Float]] = [:]
        forward.onGDPStage = { index, stage, values in
            if index == 0 { gdpStages[stage] = values }
        }
        var sparseStages: [String: [Float]] = [:]
        forward.onSparseStage = { index, stage, values in
            if index == 3 { sparseStages[stage] = values }
        }
        var logits: [Float] = []
        for (position, token) in tokens.enumerated() {
            logits = try forward.forwardToken(token, position: position)
        }

        // 1. Logits at the last position: argmax and the top-5 SET exact,
        //    then the calibrated absolute/mean bars (see the header).
        XCTAssertEqual(logits.count, expectedLogits.count)
        let argmax = try XCTUnwrap(logits.indices.max(by: { logits[$0] < logits[$1] }), "empty logits")
        let expectedArgmax = try XCTUnwrap(
            expectedLogits.indices.max(by: { expectedLogits[$0] < expectedLogits[$1] }),
            "empty expected logits"
        )
        XCTAssertEqual(argmax, expectedArgmax, "argmax")
        let top5 = Set(logits.enumerated().sorted { $0.element > $1.element }.prefix(5).map(\.offset))
        let expectedTop5 = Set(expectedLogits.enumerated().sorted { $0.element > $1.element }.prefix(5).map(\.offset))
        XCTAssertEqual(top5, expectedTop5, "top-5 set")
        let logitDiff = absDiff(logits, expectedLogits)
        XCTAssertLessThanOrEqual(logitDiff.max, 0.5, "logits: max abs diff \(logitDiff.max)")
        XCTAssertLessThanOrEqual(logitDiff.mean, 0.08, "logits: mean abs diff \(logitDiff.mean)")

        // 2. The final hidden row (after the readout and the final norm).
        let hidden = forward.lastHidden
        XCTAssertEqual(hidden.count, expectedHidden.count)
        let hiddenDiff = absDiff(hidden, expectedHidden)
        XCTAssertLessThanOrEqual(hiddenDiff.max, 0.7, "hidden: max abs diff \(hiddenDiff.max)")
        XCTAssertLessThanOrEqual(hiddenDiff.mean, 0.08, "hidden: mean abs diff \(hiddenDiff.mean)")

        // 3. Block 0, where the state is fresh: the streams must be within
        //    2 BF16 ULPs. This is the gate that catches a wrong GDP rule --
        //    a wrong Householder order or decay formula moves block 0 by O(1),
        //    not by 0.02.
        let block0 = try XCTUnwrap(captured[0], "block 0 did not complete")
        let expectedBlock0 = try XCTUnwrap(expectedBlocks[0]["streams"] as? [NSNumber]).map { $0.floatValue }
        let block0Diff = absDiff(block0, expectedBlock0)
        XCTAssertLessThanOrEqual(block0Diff.max, 0.02, "block 0 streams: max abs diff \(block0Diff.max)")

        // 3a. EVERY block, not only block 0: the dump carries the three
        //     residual streams after all 40 blocks and the header promises
        //     that coverage. The bar is relative because the model is chaotic
        //     (measured worst relative RMS 3.4% at block 35); a wrong rule
        //     moves it far past 10%.
        XCTAssertEqual(expectedBlocks.count, 40, "the dump must carry 40 blocks")
        for block in 0..<expectedBlocks.count {
            let expectedStreams = try XCTUnwrap(
                expectedBlocks[block]["streams"] as? [NSNumber],
                "the dump's block \(block) has no streams"
            ).map { $0.floatValue }
            let actualStreams = try XCTUnwrap(
                captured[block], "block \(block) did not complete"
            )
            let relative = relativeRMS(actualStreams, expectedStreams)
            XCTAssertFalse(relative.isNaN, "block \(block) produced a NaN")
            XCTAssertLessThanOrEqual(
                relative, 0.10,
                "block \(block) streams: relative RMS \(relative)"
            )
        }

        // 3b. Block 0's GDP stages, the finest localization the dump holds.
        let stages = try XCTUnwrap(
            dump["gdpStages"] as? [String: Any],
            "the dump has no gdpStages: regenerate it with Tools/nemochonk_goldens.py"
        )
        for (stage, bar) in [("conv", 1e-4), ("alpha", 1e-4), ("beta", 1e-4),
                             ("out", 1e-5), ("gated", 4e-3)] {
            // Every stage the dump carries must have been captured; a missing
            // key used to `continue` silently and skip the gate.
            let expected = try XCTUnwrap(
                stages[stage] as? [NSNumber], "the dump's gdpStages has no '\(stage)'"
            )
            let actual = try XCTUnwrap(
                gdpStages[stage], "block 0 GDP stage '\(stage)' was not captured"
            )
            let diff = absDiff(actual, expected.map { $0.floatValue })
            XCTAssertLessThanOrEqual(diff.max, Float(bar), "block 0 GDP \(stage): max \(diff.max)")
        }

        // 4. The router: the selected SET may differ by at most 2 experts (a
        //    near-tie swap), and a shared expert's weight must agree within
        //    0.05. A wrong routing rule (bias on logits instead of scores,
        //    no renormalization, the wrong routed_scale) changes the set by
        //    far more than 2 and the weights by far more than 0.05.
        XCTAssertEqual(expectedRouters.count, 28)
        for router in expectedRouters {
            let block = try XCTUnwrap(router["block"] as? Int)
            let experts = try XCTUnwrap(router["experts"] as? [Int])
            let weights = try XCTUnwrap(router["weights"] as? [NSNumber]).map { $0.floatValue }
            let actual = try XCTUnwrap(forward.routerSelections[block], "block \(block) routed")
            let symmetric = Set(actual.experts).symmetricDifference(Set(experts))
            XCTAssertLessThanOrEqual(symmetric.count, 2, "block \(block) expert set: \(symmetric)")
            for (i, expert) in experts.enumerated() where actual.experts.contains(expert) {
                let j = actual.experts.firstIndex(of: expert)!
                XCTAssertLessThanOrEqual(
                    abs(actual.weights[j] - weights[i]), 0.05,
                    "block \(block) expert \(expert) weight"
                )
            }
        }

        // 4b. The indexer's SCORES at the first sparse block (block 3), where
        //     the state is still fresh: the score formula is
        //     sum_h ReLU(q_h . k) * (w_h * 128^-0.5 * 4^-0.5). A wrong formula
        //     (no ReLU, the wrong weights_scale, a missing LayerNorm) moves the
        //     scores by O(1), not by 1e-3.
        let sparseDump = try XCTUnwrap(
            dump["sparseStages"] as? [String: Any],
            "the dump has no sparseStages: regenerate it with Tools/nemochonk_goldens.py"
        )
        let expectedScores = try XCTUnwrap(
            sparseDump["scores"] as? [NSNumber],
            "the dump's sparseStages has no scores"
        )
        let actualScores = try XCTUnwrap(sparseStages["scores"], "block 3 indexer scores not captured")
        // RELATIVE, not absolute: block 3 is four blocks deep, so its input
        // already carries the block-0 RMSNorm accumulation-order drift. The
        // measured agreement is 0.1-0.3% relative; a wrong score formula (no
        // ReLU, the wrong weights_scale, a missing LayerNorm) is O(1).
        let expectedScoreValues = expectedScores.map { $0.floatValue }
        var worstScoreRelative: Float = 0
        XCTAssertEqual(actualScores.count, expectedScoreValues.count, "actualScores and expectedScoreValues differ in length")
        for i in 0..<min(actualScores.count, expectedScoreValues.count) {
            let relative = abs(actualScores[i] - expectedScoreValues[i])
                / max(abs(expectedScoreValues[i]), 1e-3)
            // `max` swallows NaN (`max(0, .nan) == 0`), so a NaN in either
            // arm used to pass this bar. `nemoWorstMagnitude` keeps it.
            worstScoreRelative = nemoWorstMagnitude(worstScoreRelative, relative)
        }
        XCTAssertLessThanOrEqual(
            worstScoreRelative, 1e-2,
            "block 3 indexer scores: worst relative \(worstScoreRelative)"
        )

        // 5. The indexer's causal top-k rows: EXACT.
        XCTAssertEqual(expectedIndexers.count, 8)
        for indexer in expectedIndexers {
            let block = try XCTUnwrap(indexer["block"] as? Int)
            let selected = try XCTUnwrap(indexer["selected"] as? [Int])
            let actual = try XCTUnwrap(forward.indexerSelections[block], "block \(block) indexed")
            XCTAssertEqual(actual, selected, "block \(block) indexer selection")
        }

        // Diagnostic capture: written beside the dump (at /tmp/nc_swift_capture.json)
        // so a mismatch can be compared block by block in Python. String keys only --
        // JSONSerialization rejects an Int-keyed dictionary.
        //
        // Opt-in with `/tmp/dynamoe_nemochonk_capture` so a normal test run does
        // not leave a file in /tmp.
        guard FileManager.default.fileExists(atPath: "/tmp/dynamoe_nemochonk_capture") else {
            return
        }
        var routers: [String: Any] = [:]
        for (block, selection) in forward.routerSelections {
            routers[String(block)] = [
                "experts": selection.experts,
                "weights": selection.weights.map { Double($0) },
            ] as [String: Any]
        }
        var indexers: [String: Any] = [:]
        for (block, selected) in forward.indexerSelections {
            indexers[String(block)] = selected
        }
        var mixers: [String: Any] = [:]
        for (block, output) in forward.mixerOutputs { mixers[String(block)] = output.map { Double($0) } }
        var ffns: [String: Any] = [:]
        for (block, output) in forward.ffnOutputs { ffns[String(block)] = output.map { Double($0) } }
        let capture: [String: Any] = [
            "gdpStages": gdpStages.mapValues { $0.map { Double($0) } },
            "sparseStages": sparseStages.mapValues { $0.map { Double($0) } },
            "tokens": tokens,
            "logits": logits.map { Double($0) },
            "hidden": hidden.map { Double($0) },
            "blocks": (0..<40).map { captured[$0]?.map { Double($0) } ?? [] },
            "mixers": mixers,
            "ffns": ffns,
            "routers": routers,
            "indexers": indexers,
        ]
        if let data = try? JSONSerialization.data(withJSONObject: capture) {
            try? data.write(to: URL(fileURLWithPath: "/tmp/nc_swift_capture.json"))
        }
    }
}
