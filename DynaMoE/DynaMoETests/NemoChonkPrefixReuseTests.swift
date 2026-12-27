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
}
