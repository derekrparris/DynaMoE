//
//  NemoChonkPrefixReuseTests.swift
//  DynaMoE
//
//  Phase 5: prefix reuse on the host. The sequence's own token history is the
//  authority, and the answer is either the whole stored sequence or nothing --
//  the GDP recurrence cannot be unwound.
//
//  Pure logic: a synthetic config, no checkpoint, no GPU.
//

import XCTest
@testable import DynaMoE

final class NemoChonkPrefixReuseTests: XCTestCase {

    /// A minimal synthetic `params.json`: two blocks (one GDP, one sparse), no
    /// FFN, small widths. The decoder's strict field checks are what this has
    /// to satisfy, not the published geometry.
    private func syntheticConfig() throws -> NemoChonkConfig {
        let json = """
        {
          "dim": 64, "n_layers": 2, "head_dim": 16, "hidden_dim": 128,
          "n_heads": 2, "n_kv_heads": 1, "vocab_size": 128,
          "max_position_embeddings": 256, "rope_theta": 10000.0, "norm_eps": 1e-5,
          "nope": "nope", "ffn_type": "squared_relu",
          "hybrid_layer_pattern": "M*",
          "dsa": {"topk": 4, "n_heads": 2, "head_dim": 8},
          "moe": {"num_experts": 4, "num_experts_per_tok": 2,
                  "num_shared_experts": 1,
                  "expert_hidden_dim": 32, "expert_latent_dim": 32},
          "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 8,
                  "v_head_dim": 4, "conv_kernel_size": 4, "num_householder": 2},
          "residual": {"wide_residual": {"num_residuals": 3}},
          "quantization": {}
        }
        """
        return try NemoChonkConfig.decode(jsonData: Data(json.utf8))
    }

    private func state() throws -> NemoChonkSequenceState {
        NemoChonkSequenceState(config: try syntheticConfig(), maxPositions: 64)
    }

    /// A sequence that forwarded a prompt reuses it when the next prompt is an
    /// extension of it.
    func testAStoredSequenceIsReusedWhenThePromptExtendsIt() throws {
        let sequence = try state()
        for (position, token) in [1, 36, 3745, 3].enumerated() {
            sequence.tokenHistory.append(token)
            sequence.positions = position + 1
        }
        XCTAssertEqual(
            sequence.reusablePrefix(proposedPrefix: 4, promptTokenIds: [1, 36, 3745, 3, 21424, 4]),
            4,
            "the stored sequence is a prefix of the prompt"
        )
    }

    /// A prompt that diverges inside the stored sequence gets NOTHING: the GDP
    /// recurrence cannot be unwound, so a partial cut would be a state the
    /// model could not have reached.
    func testAPromptThatDivergesInsideTheStoredSequenceGetsNothing() throws {
        let sequence = try state()
        for (position, token) in [1, 36, 3745, 3].enumerated() {
            sequence.tokenHistory.append(token)
            sequence.positions = position + 1
        }
        XCTAssertEqual(
            sequence.reusablePrefix(proposedPrefix: 4, promptTokenIds: [1, 36, 9999, 3, 21424]),
            0,
            "a divergence at index 2 must not reuse the first two positions"
        )
    }

    /// A prompt SHORTER than the stored sequence cannot be a prefix of it: the
    /// last prompt position is always run, so there is nothing to skip.
    func testAPromptShorterThanTheStoredSequenceGetsNothing() throws {
        let sequence = try state()
        for (position, token) in [1, 36, 3745, 3].enumerated() {
            sequence.tokenHistory.append(token)
            sequence.positions = position + 1
        }
        XCTAssertEqual(
            sequence.reusablePrefix(proposedPrefix: 4, promptTokenIds: [1, 36]),
            0
        )
    }

    /// The proposal is advisory: a caller that proposes less than the stored
    /// sequence gets nothing (the whole sequence or nothing), and a caller that
    /// proposes more is capped by the stored count.
    func testTheProposalIsAdvisory() throws {
        let sequence = try state()
        for (position, token) in [1, 36, 3745, 3].enumerated() {
            sequence.tokenHistory.append(token)
            sequence.positions = position + 1
        }
        XCTAssertEqual(
            sequence.reusablePrefix(proposedPrefix: 2, promptTokenIds: [1, 36, 3745, 3, 21424]),
            0,
            "a smaller proposal cannot cut the sequence: the recurrence cannot be unwound"
        )
        XCTAssertEqual(
            sequence.reusablePrefix(proposedPrefix: 99, promptTokenIds: [1, 36, 3745, 3, 21424]),
            4,
            "a larger proposal is capped by the stored count"
        )
    }

    /// An empty sequence reuses nothing, and a reset sequence forgets its
    /// history.
    func testAnEmptyOrResetSequenceReusesNothing() throws {
        let sequence = try state()
        XCTAssertEqual(sequence.reusablePrefix(proposedPrefix: 4, promptTokenIds: [1, 2, 3]), 0)
        for (position, token) in [1, 36, 3745, 3].enumerated() {
            sequence.tokenHistory.append(token)
            sequence.positions = position + 1
        }
        XCTAssertEqual(sequence.reusablePrefix(proposedPrefix: 4, promptTokenIds: [1, 36, 3745, 3, 5]), 4)
        sequence.reset()
        XCTAssertEqual(sequence.positions, 0)
        XCTAssertTrue(sequence.tokenHistory.isEmpty)
        XCTAssertEqual(sequence.reusablePrefix(proposedPrefix: 4, promptTokenIds: [1, 36, 3745, 3, 5]), 0)
    }

    /// A history that disagrees with the position count is not evidence: the
    /// sequence refuses rather than trusting a half-written state.
    func testAHistoryThatDisagreesWithThePositionCountIsRefused() throws {
        let sequence = try state()
        sequence.tokenHistory = [1, 36, 3745, 3]
        sequence.positions = 3
        XCTAssertEqual(
            sequence.reusablePrefix(proposedPrefix: 4, promptTokenIds: [1, 36, 3745, 3, 5]),
            0
        )
    }

    /// Only the no-op rollback is exact: the GDP recurrence cannot be unwound.
    func testOnlyTheNoOpRollbackIsExact() throws {
        let sequence = try state()
        for (position, token) in [1, 36, 3745, 3].enumerated() {
            sequence.tokenHistory.append(token)
            sequence.positions = position + 1
        }
        XCTAssertTrue(sequence.rollbackIsExact(to: 4))
        XCTAssertFalse(sequence.rollbackIsExact(to: 2))
        XCTAssertFalse(sequence.rollbackIsExact(to: 0))
    }

    /// A prompt of EXACTLY the stored length gets nothing: the last prompt
    /// position is always run, and skipping the rest would need an exact
    /// rewind to `stored - 1` that the product state cannot provide.
    func testAPromptEqualToTheStoredSequenceGetsNothing() throws {
        let sequence = try state()
        for (position, token) in [1, 36, 3745, 3].enumerated() {
            sequence.tokenHistory.append(token)
            sequence.positions = position + 1
        }
        XCTAssertEqual(
            sequence.reusablePrefix(proposedPrefix: 4, promptTokenIds: [1, 36, 3745, 3]),
            0,
            "an equal-length prompt is not a strict prefix extension"
        )
    }

    // MARK: - The host forward's guards

    /// A tiny zero-valued weight source for the host forward's position guards:
    /// enough to run one synthetic position, no checkpoint needed.
    private final class TinyHostWeights: NemoChonkWeightSource {
        let shapes: [String: [Int]]

        init(config: NemoChonkConfig) {
            var map: [String: [Int]] = [:]
            for (name, shape) in NemoChonkWeightCatalog.requiredTensors(config: config) {
                map[name] = shape
            }
            shapes = map
        }

        func vector(_ name: String) throws -> [Float] {
            guard let shape = shapes[name] else {
                throw NemoChonkForwardError.missingWeight(name)
            }
            return [Float](repeating: 1, count: max(0, shape.first ?? 0))
        }

        func matrix(_ name: String) throws -> [Float] {
            guard let shape = shapes[name] else {
                throw NemoChonkForwardError.missingWeight(name)
            }
            let count = shape.reduce(1, *)
            return [Float](repeating: 0, count: count)
        }

        func shape(_ name: String) throws -> [Int] {
            guard let shape = shapes[name] else {
                throw NemoChonkForwardError.missingWeight(name)
            }
            return shape
        }

        func expertMatrix(_ name: String) throws -> [Float] {
            throw NemoChonkForwardError.missingWeight(name)
        }

        func logits(_ hidden: [Float]) throws -> [Float] {
            [Float](repeating: 0, count: hidden.count)
        }

        func embeddingRow(_ token: Int) throws -> [Float] {
            throw NemoChonkForwardError.missingWeight("tok_embeddings.weight")
        }
    }

    /// `forwardHidden(position:)` is public and must refuse a position that is
    /// not the sequence tail or is past the provisioned limit instead of
    /// trapping inside sparse attention.
    func testForwardHiddenGuardsItsPosition() throws {
        let config = try syntheticConfig()
        let weights = TinyHostWeights(config: config)
        let forward = NemoChonkCPUForward(
            config: config, weights: weights,
            options: NemoChonkForwardOptions(maxPositions: 8)
        )
        XCTAssertThrowsError(try forward.forwardHidden(position: 1)) { error in
            guard case NemoChonkForwardError.unsupported(let detail) = error else {
                return XCTFail("expected unsupported, got \(error)")
            }
            XCTAssertTrue(detail.contains("not the sequence tail"), detail)
        }
        let limited = NemoChonkCPUForward(
            config: config, weights: weights,
            options: NemoChonkForwardOptions(maxPositions: 0)
        )
        XCTAssertThrowsError(try limited.forwardHidden(position: 0)) { error in
            guard case NemoChonkForwardError.unsupported(let detail) = error else {
                return XCTFail("expected unsupported, got \(error)")
            }
            XCTAssertTrue(detail.contains("past the provisioned limit"), detail)
        }
    }

    /// `reset()` clears `lastHidden` as well as the sequence, and a throw from
    /// the middle of the trunk drops the sequence instead of leaving a torn
    /// state `reusablePrefix` could certify.
    func testResetClearsLastHiddenAndAMidTrunkThrowDropsTheSequence() throws {
        let config = try syntheticConfig()
        let weights = TinyHostWeights(config: config)
        let forward = NemoChonkCPUForward(
            config: config, weights: weights,
            options: NemoChonkForwardOptions(maxPositions: 8)
        )
        try forward.forwardEmbeddingRowWithoutHead(
            [Float](repeating: 0, count: config.dim), token: 1, position: 0
        )
        XCTAssertEqual(forward.storedPositions, 1)
        XCTAssertEqual(forward.lastHidden.count, config.dim)
        forward.reset()
        XCTAssertEqual(forward.storedPositions, 0)
        XCTAssertTrue(forward.lastHidden.isEmpty)

        // Throw at the final norm, after every block has already mutated the
        // streams and recurrent state.
        final class ThrowingNormWeights: NemoChonkWeightSource {
            let base: TinyHostWeights
            init(_ base: TinyHostWeights) { self.base = base }
            func vector(_ name: String) throws -> [Float] {
                if name == "norm.weight" {
                    throw NemoChonkForwardError.missingWeight(name)
                }
                return try base.vector(name)
            }
            func matrix(_ name: String) throws -> [Float] { try base.matrix(name) }
            func shape(_ name: String) throws -> [Int] { try base.shape(name) }
            func expertMatrix(_ name: String) throws -> [Float] { try base.expertMatrix(name) }
            func logits(_ hidden: [Float]) throws -> [Float] { try base.logits(hidden) }
            func embeddingRow(_ token: Int) throws -> [Float] { try base.embeddingRow(token) }
        }
        let broken = NemoChonkCPUForward(
            config: config, weights: ThrowingNormWeights(weights),
            options: NemoChonkForwardOptions(maxPositions: 8)
        )
        XCTAssertThrowsError(try broken.forwardEmbeddingRowWithoutHead(
            [Float](repeating: 0, count: config.dim), token: 1, position: 0
        ))
        XCTAssertEqual(broken.storedPositions, 0, "a mid-trunk throw must drop the sequence")
        XCTAssertEqual(
            broken.reusablePrefix(proposedPrefix: 1, promptTokenIds: [1, 2]), 0,
            "a torn sequence must not be certifiable as reusable"
        )
    }
}
