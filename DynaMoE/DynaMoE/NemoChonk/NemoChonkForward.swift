//
//  NemoChonkForward.swift
//  DynaMoE
//
//  The host reference graph for Mistral 5 Nano (NemoChonk), shared by tests
//  and by the device comparison.
//
//  One control flow drives everything: `forwardHidden` runs ONE position
//  through the 40-block trunk, and the block loop is the reference's
//  `MistralLarge5Model.forward` transcribed line for line:
//
//    * The residual is THREE streams (`num_residuals: 3`), not one. A block
//      reads its mixer input by mixing the streams with `sigmoid(read_logit)`
//      and RMS-norming the mix; it writes its mixer output back with
//      `x = x * (1 - max_forget * sigmoid(-retention_logit)) + update * 2 *
//      sigmoid(write_logit)`.
//    * A block with an FFN writes the mixer update FIRST, reads the FFN input
//      from the updated streams, then writes the FFN update. A block with no
//      FFN writes the mixer update once.
//    * A MoE block reads its ROUTER input from a SECOND wide-residual read
//      (`shortcut_moe_reader.read_logit` + `shortcut_moe_pre_norm`), not from
//      the FFN-normed input: the shared experts see the FFN input, the router
//      and the routed experts see the shortcut.
//
//  Everything numeric is FP32 except where the reference rounds to BF16 (the
//  stream writes, the read factors, the RMSNorm outputs, the clamped-ReLU²
//  clamp). Those rounding points are the difference between "matches the
//  reference" and "matches to 1e-2", so they are transcribed rather than
//  "cleaned up".
//
//  This file is not wired to Metal. A later phase runs the same per-block graph
//  on the device and is checked against this one; a CPU reference that is only
//  ever compared with itself proves nothing.
//

import Foundation
import Accelerate

// MARK: - Options

nonisolated public struct NemoChonkForwardOptions: Sendable, Equatable {
    /// Positions the sequence may hold, or nil for the checkpoint's declared
    /// maximum. A sparse block keeps every position's K/V, so this is what
    /// turns a KV BUDGET into a refusal by name instead of a process that
    /// grows until it is killed.
    public var maxPositions: Int?
    /// Whether the MXFP8 projections quantize their ACTIVATION to MXFP8
    /// (block 32, UE8M0) before the GEMM, the way the reference's
    /// `kMxfp8Dynamic` does. Off is the BF16-dequantized arm the plan defers
    /// to a greedy-token gate.
    public var quantizeActivations: Bool
    /// Whether the sparse attention's indexer scores are computed on the FP8
    /// indexer cache the reference uses (`fp8_indexer: true`). Off is the
    /// fp32 indexer, which is what the host reference compares against.
    public var fp8Indexer: Bool

    public init(
        maxPositions: Int? = nil,
        quantizeActivations: Bool = true,
        fp8Indexer: Bool = false
    ) {
        self.maxPositions = maxPositions
        self.quantizeActivations = quantizeActivations
        self.fp8Indexer = fp8Indexer
    }
}

// MARK: - Sequence state

/// One sparse block's KV cache: K and V rows for every position, plus the
/// indexer's own K rows.
nonisolated public final class NemoChonkSparseState {
    public var k: [Float]
    public var v: [Float]
    public var indexerK: [Float]
    public var count: Int = 0
    public let headDim: Int
    public let indexerHeadDim: Int

    public init(maxPositions: Int, headDim: Int, indexerHeadDim: Int) {
        self.headDim = headDim
        self.indexerHeadDim = indexerHeadDim
        self.k = [Float](repeating: 0, count: maxPositions * headDim)
        self.v = [Float](repeating: 0, count: maxPositions * headDim)
        self.indexerK = [Float](repeating: 0, count: maxPositions * indexerHeadDim)
    }
}

/// One GDP block's recurrent state and convolution history.
nonisolated public final class NemoChonkGDPState {
    /// `[nVHeads, vHeadDim, qkHeadDim]` fp32.
    public var recurrent: [Float]
    /// `(qDim + kDim + vDim) * (convKernelSize - 1)` fp32: the last three
    /// inputs of every convolution channel.
    public var conv: [Float]
    public let channels: Int
    public let convKernelSize: Int

    public init(nVHeads: Int, vHeadDim: Int, qkHeadDim: Int, channels: Int, convKernelSize: Int) {
        self.recurrent = [Float](repeating: 0, count: nVHeads * vHeadDim * qkHeadDim)
        self.channels = channels
        self.convKernelSize = convKernelSize
        self.conv = [Float](repeating: 0, count: channels * (convKernelSize - 1))
    }
}

/// Everything one sequence holds: the wide-residual streams and every block's
/// state.
nonisolated public final class NemoChonkSequenceState {
    public let config: NemoChonkConfig
    public let maxPositions: Int
    /// The three residual streams, `[numResiduals][dim]`, BF16-rounded.
    public var streams: [Float]
    public var gdp: [NemoChonkGDPState]
    public var sparse: [NemoChonkSparseState]
    public var positions: Int = 0
    /// The token ids this sequence actually forwarded, one per position.
    ///
    /// The history is what `reusablePrefix` compares a new prompt against: a
    /// session key or a matching id prefix is not evidence that the state is
    /// the same sequence (two conversations can share one), so the history is
    /// the authority. Appended by `forwardToken`; cleared by `reset`.
    public var tokenHistory: [Int] = []

    public init(config: NemoChonkConfig, maxPositions: Int) {
        self.config = config
        self.maxPositions = maxPositions
        let streams = config.wideResidual.numResiduals
        self.streams = [Float](repeating: 0, count: streams * config.dim)
        let gdp = config.gdp
        let channels = gdp.nQKHeads * gdp.qkHeadDim
            + gdp.nQKHeads * gdp.numHouseholder * gdp.qkHeadDim
            + gdp.nVHeads * gdp.numHouseholder * gdp.vHeadDim
        self.gdp = config.blocks.map { block in
            block.mixer == .gdp
                ? NemoChonkGDPState(
                    nVHeads: gdp.nVHeads, vHeadDim: gdp.vHeadDim, qkHeadDim: gdp.qkHeadDim,
                    channels: channels, convKernelSize: gdp.convKernelSize
                )
                : NemoChonkGDPState(
                    nVHeads: 0, vHeadDim: 0, qkHeadDim: 0, channels: 0, convKernelSize: 0
                )
        }
        self.sparse = config.blocks.map { block in
            block.mixer == .sparse
                ? NemoChonkSparseState(
                    maxPositions: maxPositions, headDim: config.headDim,
                    indexerHeadDim: config.dsa.headDim
                )
                : NemoChonkSparseState(maxPositions: 0, headDim: 0, indexerHeadDim: 0)
        }
    }

    /// Drops the sequence so the next forward starts at position 0.
    public func reset() {
        for i in streams.indices { streams[i] = 0 }
        for state in gdp where state.channels > 0 {
            for i in state.recurrent.indices { state.recurrent[i] = 0 }
            for i in state.conv.indices { state.conv[i] = 0 }
        }
        for state in sparse where state.headDim > 0 {
            state.count = 0
        }
        positions = 0
        tokenHistory.removeAll(keepingCapacity: true)
    }

    /// How much of `promptTokenIds` is provably resident: the sequence's own
    /// token history against the prompt.
    ///
    /// The history is the authority, not the session key or a matching id
    /// prefix -- two conversations can share one. And the answer is either the
    /// WHOLE stored sequence or nothing: the sparse K/V rows are position-
    /// indexed and could be truncated, but the GDP recurrence and its
    /// convolution history cannot be unwound (the state after N tokens is not
    /// recoverable from the ids without replaying them). So a prompt that
    /// diverges anywhere inside the stored sequence gets 0 and the turn
    /// re-prefills in full, which is merely slower; the alternative is a cache
    /// holding two sequences with no error anywhere.
    ///
    /// The last prompt position is always run (its logits are the first draw's),
    /// so the answer is `stored` only when the stored sequence is a STRICT
    /// prefix of the prompt (at least one new position follows). A prompt of
    /// exactly the stored length returns 0: skipping all but its last position
    /// would need an exact rewind to `stored - 1`, which `rollbackIsExact`
    /// cannot provide.
    public func reusablePrefix(proposedPrefix: Int, promptTokenIds: [Int]) -> Int {
        let stored = positions
        guard stored > 0, tokenHistory.count == stored else { return 0 }
        // The caller's proposal is advisory; the sequence's own history decides.
        let cap = max(0, min(proposedPrefix, stored, promptTokenIds.count - 1))
        guard cap == stored else { return 0 }
        for index in 0..<stored where tokenHistory[index] != promptTokenIds[index] {
            return 0
        }
        return stored
    }

    /// Whether `rollback(to:)` would leave EXACTLY the state a fresh run to
    /// `positions` holds.
    ///
    /// Only the no-op target is exact: the GDP recurrence cannot be unwound, so
    /// any shorter target would be a state the model could not have reached.
    public func rollbackIsExact(to positions: Int) -> Bool {
        positions == self.positions
    }
}

// MARK: - Numeric primitives

/// The small vector operations the reference uses, in FP32.
nonisolated public enum NemoChonkMath {

    @inline(__always)
    public static func sigmoid(_ x: Float) -> Float {
        1 / (1 + expf(-x))
    }

    @inline(__always)
    public static func silu(_ x: Float) -> Float {
        x * sigmoid(x)
    }

    /// `softplus(x)` with the linear arm above 20, as FLA's fused gating does.
    @inline(__always)
    public static func softplus(_ x: Float) -> Float {
        x <= 20 ? log1pf(expf(x)) : x
    }

    /// RMSNorm: `x * rsqrt(mean(x^2) + eps) * weight`, with the output rounded
    /// to BF16 when the reference's weight is BF16.
    public static func rmsNorm(
        _ x: [Float], weight: [Float], eps: Float, roundToBF16: Bool = true
    ) -> [Float] {
        var sum: Float = 0
        for v in x { sum += v * v }
        let inv = 1 / sqrtf(sum / Float(x.count) + eps)
        var out = [Float](repeating: 0, count: x.count)
        for i in 0..<x.count {
            let value = x[i] * inv * weight[i]
            out[i] = roundToBF16 ? NemoChonkElement.roundToBF16(value) : value
        }
        return out
    }

    /// LayerNorm with bias: `(x - mean) * rsqrt(var + eps) * weight + bias`.
    public static func layerNorm(
        _ x: [Float], weight: [Float], bias: [Float], eps: Float
    ) -> [Float] {
        var mean: Float = 0
        for v in x { mean += v }
        mean /= Float(x.count)
        var variance: Float = 0
        for v in x {
            let d = v - mean
            variance += d * d
        }
        variance /= Float(x.count)
        let inv = 1 / sqrtf(variance + eps)
        var out = [Float](repeating: 0, count: x.count)
        for i in 0..<x.count {
            out[i] = (x[i] - mean) * inv * weight[i] + bias[i]
        }
        return out
    }

    /// `y = W x` for a row-major `[rows][columns]` weight.
    ///
    /// The dot products run through BLAS (`cblas_sgemv`) rather than a scalar
    /// loop. The host graph is the reference the device half is compared
    /// against, and a scalar 3072-wide dot per row was the whole cost of a
    /// position (~5 s/position measured, 59% of it in these loops). The
    /// summation order is BLAS's, which is also what the NumPy reference's
    /// `block @ hidden` uses, so this is CLOSER to the reference than the
    /// scalar loop was; the host-forward gate re-measures every bar.
    public static func matvec(_ weight: [Float], _ x: [Float], rows: Int, columns: Int) -> [Float] {
        var out = [Float](repeating: 0, count: rows)
        guard rows > 0, columns > 0 else { return out }
        weight.withUnsafeBufferPointer { w in
            x.withUnsafeBufferPointer { xb in
                out.withUnsafeMutableBufferPointer { o in
                    cblas_sgemv(
                        CblasRowMajor, CblasNoTrans,
                        Int32(rows), Int32(columns),
                        1, w.baseAddress!, Int32(columns),
                        xb.baseAddress!, 1,
                        0, o.baseAddress!, 1
                    )
                }
            }
        }
        return out
    }

    /// The clamped squared ReLU: `relu(16 * tanh(x / 16))^2`, rounded to BF16
    /// at the OUTPUT.
    ///
    /// The reference's dense/shared MLP kernel (`_clamped_relu2_kernel` in
    /// `mlp.py`) and the CuTe MoE's ClampedRelu2 compute the clamp, the relu
    /// and the square in fp32 and cast only the result to BF16. The
    /// BF16-after-the-clamp variant is `clamped_relu2` in `moe.py`, which is
    /// the non-Blackwell Triton FALLBACK -- not the path that runs.
    public static func clampedRelu2(_ x: [Float], clampScale: Float) -> [Float] {
        var out = [Float](repeating: 0, count: x.count)
        for i in 0..<x.count {
            let clamped = clampScale * tanhf(x[i] / clampScale)
            let relu = max(0, clamped)
            out[i] = NemoChonkElement.roundToBF16(relu * relu)
        }
        return out
    }

    /// L2-normalizes a vector with the kernel's epsilon: `v / sqrt(|v|^2 + 1e-6)`.
    public static func l2Normalize(_ v: [Float], eps: Float = 1e-6) -> [Float] {
        var sum: Float = 0
        for value in v { sum += value * value }
        let inv = 1 / sqrtf(sum + eps)
        return v.map { $0 * inv }
    }
}

// MARK: - Wide residual

/// The three-stream wide residual: read a mixer/FFN input, write an update.
nonisolated public struct NemoChonkWideResidual {

    /// `mix = sum_s sigmoid(read_logit_s) * x_s`, then RMSNorm.
    ///
    /// The read factor is rounded to the stream dtype (BF16) before the FMA,
    /// which is what the reference's fused kernel does (`factor.to(x.dtype)`).
    public static func read(
        streams: [Float], dim: Int, readLogit: [Float], normWeight: [Float],
        eps: Float, roundToBF16: Bool = true
    ) -> [Float] {
        let count = readLogit.count
        var mix = [Float](repeating: 0, count: dim)
        for s in 0..<count {
            // The fused kernel rounds the factor to the stream dtype before
            // the FMA: `factor.to(x.dtype).to(tl.float32)`.
            let factor = NemoChonkElement.roundToBF16(NemoChonkMath.sigmoid(readLogit[s]))
            let base = s * dim
            for i in 0..<dim { mix[i] += factor * streams[base + i] }
        }
        // ...and rounds the MIX to the stream dtype before the norm:
        // `x = mix.to(w.dtype).to(tl.float32)` in `_rms_norm_store`.
        for i in 0..<dim { mix[i] = NemoChonkElement.roundToBF16(mix[i]) }
        return NemoChonkMath.rmsNorm(mix, weight: normWeight, eps: eps, roundToBF16: roundToBF16)
    }

    /// `x_s = x_s * (1 - max_forget * sigmoid(-retention_logit_s)) + update *
    /// 2 * sigmoid(write_logit_s)`, rounded to BF16.
    public static func write(
        streams: inout [Float], dim: Int, update: [Float],
        writeLogit: [Float], retentionLogit: [Float], maxForget: Float
    ) {
        let count = writeLogit.count
        for s in 0..<count {
            // The fused kernel computes both gates in FP32 and rounds only the
            // RESULT to the stream dtype (`tl.fma(update, write, x*retention)
            // .to(x.dtype)`). The non-fused `write()` method rounds the gates
            // too; the fused path is the one that runs on CUDA, so it is the
            // one this reference matches.
            let write = 2 * NemoChonkMath.sigmoid(writeLogit[s])
            let retention = 1 - maxForget * NemoChonkMath.sigmoid(-retentionLogit[s])
            let base = s * dim
            for i in 0..<dim {
                let x = update[i] * write + streams[base + i] * retention
                streams[base + i] = NemoChonkElement.roundToBF16(x)
            }
        }
    }

    /// The final readout: `mix = sum_s sigmoid(read_logit_s) * x_s`, then the
    /// model's final RMSNorm. No BF16 rounding on the factor here: the
    /// reference's `WideResidualReadout.read` multiplies in the stream dtype
    /// and `read_normed` casts to the norm's dtype.
    public static func readout(
        streams: [Float], dim: Int, readLogit: [Float], normWeight: [Float], eps: Float
    ) -> [Float] {
        let count = readLogit.count
        var mix = [Float](repeating: 0, count: dim)
        for s in 0..<count {
            let factor = NemoChonkElement.roundToBF16(NemoChonkMath.sigmoid(readLogit[s]))
            let base = s * dim
            for i in 0..<dim { mix[i] += factor * streams[base + i] }
        }
        for i in 0..<dim { mix[i] = NemoChonkElement.roundToBF16(mix[i]) }
        return NemoChonkMath.rmsNorm(mix, weight: normWeight, eps: eps, roundToBF16: true)
    }
}

// MARK: - GDP mixer

/// Gated DeltaProduct: a width-4 causal convolution over `[q|k|v]`, then three
/// Householder delta-rule updates per token, then a gated RMSNorm.
nonisolated public struct NemoChonkGDP {

    /// Runs one position through a GDP block.
    ///
    /// The order is the reference's `MistralGDPAttention.forward`:
    ///
    ///   1. `wqkv_gate` splits into q (3072), k (9216), v (4608) and the
    ///      output gate (1536).
    ///   2. `w_decay_beta` splits into decay (24) and beta (72 = 24 heads x 3).
    ///   3. The convolution runs over the concatenated `[q|k|v]` channels with
    ///      its own width-4 filter, then SiLU.
    ///   4. `g = -exp(A_log) * softplus(decay + dt_bias)`; `beta = sigmoid`.
    ///   5. For each Householder step j: `S = alpha * S` on the FIRST step
    ///      only; `kq = l2norm(k_j)`; `u = S kq`; `S += beta_j * (v_j - u) (x) kq`.
    ///   6. `out = S (l2norm(q) * scale)`; `o_norm(out, gate)`; `wo`.
    public static func forward(
        hidden: [Float], state: NemoChonkGDPState, block: NemoChonkBlock,
        config: NemoChonkConfig, weights: NemoChonkWeightSource,
        capture: ((_ stage: String, _ values: [Float]) -> Void)? = nil
    ) throws -> [Float] {
        let s = block.mixerSublayer
        let gdp = config.gdp
        let dim = config.dim
        let qHeads = gdp.nQKHeads
        let vHeads = gdp.nVHeads
        let qkDim = gdp.qkHeadDim
        let vDim = gdp.vHeadDim
        let householder = gdp.numHouseholder
        let qDim = qHeads * qkDim
        let kDim = qHeads * householder * qkDim
        let vDimTotal = vHeads * householder * vDim
        let outDim = vHeads * vDim

        capture?("mixerIn", hidden)
        // 1. qkv + gate
        let wq = try weights.matrix("layers.\(s).attention.wq.weight")
        let wk = try weights.matrix("layers.\(s).attention.wk.weight")
        let wv = try weights.matrix("layers.\(s).attention.wv.weight")
        let woGate = try weights.matrix("layers.\(s).attention.wo_gate.weight")
        let q = NemoChonkMath.matvec(wq, hidden, rows: qDim, columns: dim)
        let k = NemoChonkMath.matvec(wk, hidden, rows: kDim, columns: dim)
        let v = NemoChonkMath.matvec(wv, hidden, rows: vDimTotal, columns: dim)
        let gate = NemoChonkMath.matvec(woGate, hidden, rows: outDim, columns: dim)
        capture?("q", q)
        capture?("k", k)
        capture?("v", v)

        // 2. decay + beta
        let wDecay = try weights.matrix("layers.\(s).attention.w_decay.weight")
        let wBeta = try weights.matrix("layers.\(s).attention.w_beta.weight")
        let decay = NemoChonkMath.matvec(wDecay, hidden, rows: vHeads, columns: dim)
        let betaLogits = NemoChonkMath.matvec(wBeta, hidden, rows: vHeads * householder, columns: dim)
        let aLog = try weights.vector("layers.\(s).attention.decay.A_log")
        let dtBias = try weights.vector("layers.\(s).attention.decay.dt_bias")

        // 3. convolution over [q|k|v], then SiLU
        let convQ = try weights.matrix("layers.\(s).attention.q_conv1d.weight")
        let convK = try weights.matrix("layers.\(s).attention.k_conv1d.weight")
        let convV = try weights.matrix("layers.\(s).attention.v_conv1d.weight")
        let width = gdp.convKernelSize
        let channels = qDim + kDim + vDimTotal
        var convolved = [Float](repeating: 0, count: channels)
        let qConv = convolve(q, convQ, channels: qDim, width: width, state: state, offset: 0)
        let kConv = convolve(k, convK, channels: kDim, width: width, state: state, offset: qDim)
        let vConv = convolve(v, convV, channels: vDimTotal, width: width, state: state, offset: qDim + kDim)
        for i in 0..<qDim { convolved[i] = NemoChonkMath.silu(qConv[i]) }
        for i in 0..<kDim { convolved[qDim + i] = NemoChonkMath.silu(kConv[i]) }
        for i in 0..<vDimTotal { convolved[qDim + kDim + i] = NemoChonkMath.silu(vConv[i]) }

        capture?("conv", convolved)
        // 4. gates
        var alpha = [Float](repeating: 0, count: vHeads)
        for h in 0..<vHeads {
            let x = decay[h] + dtBias[h]
            alpha[h] = expf(-expf(aLog[h]) * NemoChonkMath.softplus(x))
        }
        var beta = [Float](repeating: 0, count: vHeads * householder)
        for i in 0..<(vHeads * householder) {
            beta[i] = NemoChonkMath.sigmoid(betaLogits[i])
        }

        capture?("alpha", alpha)
        capture?("beta", beta)
        // 5. Householder delta rule
        let scale = 1 / sqrtf(Float(qkDim))
        var output = [Float](repeating: 0, count: outDim)
        let stateStride = vDim * qkDim
        for h in 0..<vHeads {
            let stateBase = h * stateStride
            // Decay on the FIRST step only.
            for i in 0..<stateStride { state.recurrent[stateBase + i] *= alpha[h] }
            for j in 0..<householder {
                let kOffset = qDim + (h * householder + j) * qkDim
                let vOffset = qDim + kDim + (h * householder + j) * vDim
                let kq = NemoChonkMath.l2Normalize(Array(convolved[kOffset..<(kOffset + qkDim)]))
                let vj = Array(convolved[vOffset..<(vOffset + vDim)])
                let betaJ = beta[h * householder + j]
                // u = S kq  (S is [vDim][qkDim])
                var u = [Float](repeating: 0, count: vDim)
                for r in 0..<vDim {
                    var total: Float = 0
                    let rowBase = stateBase + r * qkDim
                    for c in 0..<qkDim { total += state.recurrent[rowBase + c] * kq[c] }
                    u[r] = total
                }
                // S += beta * (v - u) (x) kq
                for r in 0..<vDim {
                    let delta = betaJ * (vj[r] - u[r])
                    let rowBase = stateBase + r * qkDim
                    for c in 0..<qkDim { state.recurrent[rowBase + c] += delta * kq[c] }
                }
            }
            // 6. read with q (last step only)
            let qOffset = h * qkDim
            let qh = NemoChonkMath.l2Normalize(Array(convolved[qOffset..<(qOffset + qkDim)]))
            for r in 0..<vDim {
                var total: Float = 0
                let rowBase = stateBase + r * qkDim
                for c in 0..<qkDim { total += state.recurrent[rowBase + c] * qh[c] }
                output[h * vDim + r] = total * scale
            }
        }

        capture?("out", output)
        // 7. gated RMSNorm: RMSNormGated(group 64, norm_before_gate=false, silu)
        let oNormWeight = try weights.vector("layers.\(s).attention.o_norm.weight")
        var normed = [Float](repeating: 0, count: outDim)
        for h in 0..<vHeads {
            let base = h * vDim
            var gated = [Float](repeating: 0, count: vDim)
            for i in 0..<vDim { gated[i] = output[base + i] * NemoChonkMath.silu(gate[base + i]) }
            var sum: Float = 0
            for value in gated { sum += value * value }
            let inv = 1 / sqrtf(sum / Float(vDim) + config.normEps)
            for i in 0..<vDim {
                normed[base + i] = NemoChonkElement.roundToBF16(gated[i] * inv * oNormWeight[base + i])
            }
        }

        capture?("gated", normed)
        // 8. wo
        let wo = try weights.matrix("layers.\(s).attention.wo.weight")
        return NemoChonkMath.matvec(wo, normed, rows: dim, columns: outDim)
    }

    /// One channel's width-4 causal convolution with the state's history.
    ///
    /// The state holds the last `width - 1` inputs per channel; the filter is
    /// `[channels][width]` row-major. The accumulation is FP32, as the
    /// reference's `_causal_conv1d_update_kernel` does.
    static func convolve(
        _ x: [Float], _ weight: [Float], channels: Int, width: Int,
        state: NemoChonkGDPState, offset: Int
    ) -> [Float] {
        var out = [Float](repeating: 0, count: channels)
        let history = width - 1
        for c in 0..<channels {
            let stateBase = (offset + c) * history
            var acc: Float = 0
            for t in 0..<history {
                acc += state.conv[stateBase + t] * weight[c * width + t]
            }
            acc += x[c] * weight[c * width + history]
            out[c] = acc
            // Shift the history: drop the oldest, append the current input.
            for t in 0..<(history - 1) {
                state.conv[stateBase + t] = state.conv[stateBase + t + 1]
            }
            state.conv[stateBase + history - 1] = x[c]
        }
        return out
    }
}

// MARK: - Sparse MQA (DSA)

/// Sparse multi-query attention with its lightning indexer.
nonisolated public struct NemoChonkSparseMQA {

    /// Runs one position through a sparse block.
    ///
    /// The reference's `MistralSparseMQAAttention.forward`:
    ///
    ///   1. `wq` (4096 x 3072) -> 16 heads of 256; `wk` / `wv` (256 x 3072) ->
    ///      ONE KV head of 256 each.
    ///   2. The indexer scores every causal position: `q_in = LayerNorm(x)`,
    ///      `q = wq_b(q_in)` (4 x 128), `k = k_norm(wk(x))` (128),
    ///      `w = weights_proj(x) * weights_scale`, and
    ///      `score = sum_h ReLU(q_h . k) * w_h`.
    ///   3. The top-`topk` (2048) scores are kept, and the main attention runs
    ///      over those rows only.
    ///   4. `wo` (3072 x 4096).
    public static func forward(
        hidden: [Float], state: NemoChonkSparseState, block: NemoChonkBlock,
        config: NemoChonkConfig, weights: NemoChonkWeightSource, position: Int,
        capture: ((_ stage: String, _ values: [Float]) -> Void)? = nil
    ) throws -> (output: [Float], selected: [Int]) {
        let s = block.mixerSublayer
        let dim = config.dim
        let headDim = config.headDim
        let nHeads = config.nHeads
        let kvHeads = config.nKVHeads
        let dsa = config.dsa

        // 1. q, k, v
        let wq = try weights.matrix("layers.\(s).attention.wq.weight")
        let wk = try weights.matrix("layers.\(s).attention.wk.weight")
        let wv = try weights.matrix("layers.\(s).attention.wv.weight")
        let q = NemoChonkMath.matvec(wq, hidden, rows: nHeads * headDim, columns: dim)
        let k = NemoChonkMath.matvec(wk, hidden, rows: kvHeads * headDim, columns: dim)
        let v = NemoChonkMath.matvec(wv, hidden, rows: kvHeads * headDim, columns: dim)

        // Store this position's K/V rows.
        let rowBase = position * headDim
        for i in 0..<(kvHeads * headDim) {
            state.k[rowBase + i] = k[i]
            state.v[rowBase + i] = v[i]
        }

        // 2. indexer
        let qInputNormW = try weights.vector("layers.\(s).attention.indexer.q_input_norm.weight")
        let qInputNormB = try weights.vector("layers.\(s).attention.indexer.q_input_norm.bias")
        let wqB = try weights.matrix("layers.\(s).attention.indexer.wq_b.weight")
        let wkIndexer = try weights.matrix("layers.\(s).attention.indexer.wk.weight")
        let weightsProj = try weights.matrix("layers.\(s).attention.indexer.weights_proj.weight")
        let kNormW = try weights.vector("layers.\(s).attention.indexer.k_norm.weight")
        let kNormB = try weights.vector("layers.\(s).attention.indexer.k_norm.bias")

        let qIn = NemoChonkMath.layerNorm(hidden, weight: qInputNormW, bias: qInputNormB, eps: dsa.normEps)
        let indexerQ = NemoChonkMath.matvec(wqB, qIn, rows: dsa.nHeads * dsa.headDim, columns: dim)
        let indexerKRaw = NemoChonkMath.matvec(wkIndexer, hidden, rows: dsa.headDim, columns: dim)
        let indexerK = NemoChonkMath.layerNorm(indexerKRaw, weight: kNormW, bias: kNormB, eps: dsa.normEps)
        let indexerW = NemoChonkMath.matvec(weightsProj, hidden, rows: dsa.nHeads, columns: dim)
        let weightsScale = (1 / sqrtf(Float(dsa.headDim))) * (1 / sqrtf(Float(dsa.nHeads)))

        // Store the indexer's K row for this position.
        let indexerBase = position * dsa.headDim
        for i in 0..<dsa.headDim { state.indexerK[indexerBase + i] = indexerK[i] }

        // 3. scores over every causal position
        let count = position + 1
        var scores = [Float](repeating: 0, count: count)
        for p in 0..<count {
            let kBase = p * dsa.headDim
            var total: Float = 0
            for h in 0..<dsa.nHeads {
                let qBase = h * dsa.headDim
                var dot: Float = 0
                for d in 0..<dsa.headDim {
                    dot += indexerQ[qBase + d] * state.indexerK[kBase + d]
                }
                total += max(0, dot) * (indexerW[h] * weightsScale)
            }
            scores[p] = total
        }
        capture?("scores", scores)
        capture?("indexerQ", indexerQ)
        capture?("indexerW", indexerW)

        // 4. top-k (causal: only positions <= current exist)
        let topk = min(dsa.topk, count)
        var selected = Array(0..<count)
        if topk < count {
            selected.sort { a, b in
                if scores[a] != scores[b] { return scores[a] > scores[b] }
                return a < b
            }
            selected = Array(selected.prefix(topk))
        }
        selected.sort()

        // 5. main attention over the selected rows
        let scale = 1 / sqrtf(Float(headDim))
        var attention = [Float](repeating: 0, count: nHeads * headDim)
        for h in 0..<nHeads {
            let qBase = h * headDim
            var logits = [Float](repeating: 0, count: selected.count)
            var maxLogit: Float = -Float.infinity
            for (i, p) in selected.enumerated() {
                let kBase = p * headDim
                var dot: Float = 0
                for d in 0..<headDim { dot += q[qBase + d] * state.k[kBase + d] }
                let value = dot * scale
                logits[i] = value
                maxLogit = max(maxLogit, value)
            }
            var sum: Float = 0
            for i in 0..<logits.count {
                logits[i] = expf(logits[i] - maxLogit)
                sum += logits[i]
            }
            let inv = 1 / sum
            for (i, p) in selected.enumerated() {
                let weight = logits[i] * inv
                let vBase = p * headDim
                for d in 0..<headDim { attention[qBase + d] += weight * state.v[vBase + d] }
            }
        }

        // 6. wo
        let wo = try weights.matrix("layers.\(s).attention.wo.weight")
        return (NemoChonkMath.matvec(wo, attention, rows: dim, columns: nHeads * headDim), selected)
    }
}

// MARK: - Feed-forward

/// The latent shortcut MoE and the dense clamped-ReLU² MLP.
nonisolated public struct NemoChonkFFN {

    /// Runs one position through a MoE block's feed-forward.
    ///
    /// `ffnInput` is the FFN-normed read (the shared experts see it);
    /// `shortcut` is the shortcut-normed read taken at the BLOCK INPUT
    /// (`shortcut_moe_pos1`), which is what the router and the routed experts
    /// see. Returns `routed + shared`.
    public static func moe(
        ffnInput: [Float], shortcut: [Float], block: NemoChonkBlock,
        config: NemoChonkConfig, weights: NemoChonkWeightSource
    ) throws -> (output: [Float], experts: [Int], weights: [Float]) {
        let s = block.mixerSublayer
        let dim = config.dim
        let moe = config.moe
        let latent = moe.expertLatentDim
        let hidden = moe.expertHiddenDim

        // Router: score-space bias, top-k, renormalize, x routed_scale.
        let gateW = try weights.matrix("layers.\(s).gate.weight")
        let logits = NemoChonkMath.matvec(gateW, shortcut, rows: moe.numExperts, columns: dim)
        let biases = try weights.vector("layers.\(s).router_biases")
        var scores = [Float](repeating: 0, count: moe.numExperts)
        var keys = [Float](repeating: 0, count: moe.numExperts)
        for e in 0..<moe.numExperts {
            scores[e] = NemoChonkMath.sigmoid(logits[e])
            keys[e] = scores[e] + biases[e]
        }
        var order = Array(0..<moe.numExperts)
        order.sort { a, b in
            if keys[a] != keys[b] { return keys[a] > keys[b] }
            return a < b
        }
        let selected = Array(order.prefix(moe.numExpertsPerTok))
        var weightSum: Float = 0
        for e in selected { weightSum += scores[e] }
        var expertWeights = [Float](repeating: 0, count: selected.count)
        for (i, e) in selected.enumerated() {
            expertWeights[i] = scores[e] / weightSum * moe.routedScale
        }

        // Routed path: down_proj -> experts -> norm -> up_proj.
        let downW = try weights.matrix("layers.\(s).routed_expert_down_proj.weight")
        let routedInput = NemoChonkMath.matvec(downW, shortcut, rows: latent, columns: dim)
        var routed = [Float](repeating: 0, count: latent)
        for (i, expert) in selected.enumerated() {
            let w1 = try weights.expertMatrix("layers.\(s).experts.\(expert).w1.weight")
            let w2 = try weights.expertMatrix("layers.\(s).experts.\(expert).w2.weight")
            let pre = NemoChonkMath.matvec(w1, routedInput, rows: hidden, columns: latent)
            let act = NemoChonkMath.clampedRelu2(pre, clampScale: config.squaredReluTanhClampScale)
            let post = NemoChonkMath.matvec(w2, act, rows: latent, columns: hidden)
            let w = expertWeights[i]
            for j in 0..<latent { routed[j] += w * post[j] }
        }
        let normW = try weights.vector("layers.\(s).routed_expert_norm.weight")
        let normed = NemoChonkMath.rmsNorm(routed, weight: normW, eps: config.normEps)
        let upW = try weights.matrix("layers.\(s).routed_expert_up_proj.weight")
        let routedOut = NemoChonkMath.matvec(upW, normed, rows: dim, columns: latent)

        // Shared path: the FFN-normed input through one clamped-ReLU² MLP.
        let sharedW1 = try weights.matrix("layers.\(s).shared_experts.w1.weight")
        let sharedW2 = try weights.matrix("layers.\(s).shared_experts.w2.weight")
        let sharedPre = NemoChonkMath.matvec(sharedW1, ffnInput, rows: hidden, columns: dim)
        let sharedAct = NemoChonkMath.clampedRelu2(sharedPre, clampScale: config.squaredReluTanhClampScale)
        let sharedOut = NemoChonkMath.matvec(sharedW2, sharedAct, rows: dim, columns: hidden)

        var out = [Float](repeating: 0, count: dim)
        for i in 0..<dim { out[i] = routedOut[i] + sharedOut[i] }
        return (out, selected.map { Int($0) }, expertWeights)
    }

    /// Runs one position through a dense clamped-ReLU² MLP.
    public static func dense(
        input: [Float], block: NemoChonkBlock, config: NemoChonkConfig,
        weights: NemoChonkWeightSource
    ) throws -> [Float] {
        let f = block.ffnSublayer ?? block.mixerSublayer
        let dim = config.dim
        let hidden = config.hiddenDim
        let w1 = try weights.matrix("layers.\(f).ffn.ffn.w1.weight")
        let w2 = try weights.matrix("layers.\(f).ffn.ffn.w2.weight")
        let pre = NemoChonkMath.matvec(w1, input, rows: hidden, columns: dim)
        let act = NemoChonkMath.clampedRelu2(pre, clampScale: config.squaredReluTanhClampScale)
        return NemoChonkMath.matvec(w2, act, rows: dim, columns: hidden)
    }
}

// MARK: - The host graph

nonisolated public final class NemoChonkCPUForward {
    public let config: NemoChonkConfig
    public let weights: NemoChonkWeightSource
    public let options: NemoChonkForwardOptions
    public let sequence: NemoChonkSequenceState
    /// Called after each block completes, for the golden comparison. Off in
    /// production: it is a diagnostic seam, like Inkling's `onVisitComplete`.
    public var onBlockComplete: ((_ blockIndex: Int, _ output: [Float]) -> Void)?
    /// Called when a MoE block's router has selected its experts, with the
    /// ids and their renormalized weights. A diagnostic seam.
    public var onRouterSelected: ((_ blockIndex: Int, _ experts: [Int], _ weights: [Float]) -> Void)?
    /// Called when a sparse block's indexer has selected its causal top-k rows.
    public var onIndexerSelected: ((_ blockIndex: Int, _ selected: [Int]) -> Void)?
    /// Called with a block's mixer output, before it is written to the streams.
    public var onMixerComplete: ((_ blockIndex: Int, _ output: [Float]) -> Void)?
    /// Called with a GDP block's intermediate stages (conv, alpha, beta, out,
    /// gated), for the golden comparison. A diagnostic seam.
    public var onGDPStage: ((_ blockIndex: Int, _ stage: String, _ values: [Float]) -> Void)?
    /// Called with a sparse block's indexer stages (scores, indexerQ,
    /// indexerW), for the golden comparison. A diagnostic seam.
    public var onSparseStage: ((_ blockIndex: Int, _ stage: String, _ values: [Float]) -> Void)?
    /// Called with a block's FFN output, before it is written to the streams.
    public var onFFNComplete: ((_ blockIndex: Int, _ output: [Float]) -> Void)?
    /// The last mixer and FFN output of each block, for the golden comparison.
    public private(set) var mixerOutputs: [Int: [Float]] = [:]
    public private(set) var ffnOutputs: [Int: [Float]] = [:]
    /// The last selection each MoE block's router made, for the golden
    /// comparison. Cleared by `reset()`.
    public private(set) var routerSelections: [Int: (experts: [Int], weights: [Float])] = [:]
    /// The last selection each sparse block's indexer made.
    public private(set) var indexerSelections: [Int: [Int]] = [:]
    /// The final hidden row (after the readout and the final norm) the last
    /// `forwardToken` produced. A diagnostic seam.
    public private(set) var lastHidden: [Float] = []

    public init(
        config: NemoChonkConfig,
        weights: NemoChonkWeightSource,
        options: NemoChonkForwardOptions = NemoChonkForwardOptions()
    ) {
        self.config = config
        self.weights = weights
        self.options = options
        let limit = options.maxPositions ?? config.maxPositionEmbeddings
        self.sequence = NemoChonkSequenceState(config: config, maxPositions: limit)
    }

    /// Positions the cache was provisioned for.
    public var positionLimit: Int {
        options.maxPositions ?? config.maxPositionEmbeddings
    }

    /// Positions the sequence already holds.
    public var storedPositions: Int { sequence.positions }

    /// Drops the sequence so the next forward starts at position 0.
    public func reset() {
        sequence.reset()
        routerSelections.removeAll()
        indexerSelections.removeAll()
        mixerOutputs.removeAll()
        ffnOutputs.removeAll()
        lastHidden = []
    }

    /// Runs one position and returns its logits.
    ///
    /// `position` must equal `sequence.positions`: a forward appends at the
    /// tail, so a gap would leave rows between the kept prefix and the new
    /// position that attention would read as one sequence.
    public func forwardToken(_ token: Int, position: Int) throws -> [Float] {
        guard position == sequence.positions else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is not the sequence tail \(sequence.positions)"
            )
        }
        guard position < positionLimit else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is past the provisioned limit \(positionLimit)"
            )
        }
        guard token >= 0, token < config.vocabSize else {
            throw NemoChonkForwardError.unsupported("token id \(token) is outside the vocabulary")
        }
        // Embedding: one row of tok_embeddings, widened to Float.
        let dim = config.dim
        let embedding = try weights.embeddingRow(token)
        // The residual starts as the embedding repeated across the streams.
        let streams = config.wideResidual.numResiduals
        for s in 0..<streams {
            for i in 0..<dim { sequence.streams[s * dim + i] = embedding[i] }
        }
        let hidden = try forwardHidden(position: position)
        sequence.positions = position + 1
        sequence.tokenHistory.append(token)
        lastHidden = hidden
        return try weights.logits(hidden)
    }

    /// Runs one position WITHOUT the output head, for a prefill position whose
    /// logits are never sampled.
    ///
    /// The head is the `vocabSize` projection; a prompt of N positions samples
    /// only the last one's logits. Everything else is identical to
    /// `forwardToken`: the trunk runs, the position and the token history
    /// advance, and `lastHidden` is kept.
    public func forwardTokenWithoutHead(_ token: Int, position: Int) throws {
        guard position == sequence.positions else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is not the sequence tail \(sequence.positions)"
            )
        }
        guard position < positionLimit else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is past the provisioned limit \(positionLimit)"
            )
        }
        guard token >= 0, token < config.vocabSize else {
            throw NemoChonkForwardError.unsupported("token id \(token) is outside the vocabulary")
        }
        let dim = config.dim
        let embedding = try weights.embeddingRow(token)
        let streams = config.wideResidual.numResiduals
        for s in 0..<streams {
            for i in 0..<dim { sequence.streams[s * dim + i] = embedding[i] }
        }
        lastHidden = try forwardHidden(position: position)
        sequence.positions = position + 1
        sequence.tokenHistory.append(token)
    }

    /// The same skip for an image row.
    public func forwardEmbeddingRowWithoutHead(
        _ row: [Float], token: Int, position: Int
    ) throws {
        guard position == sequence.positions else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is not the sequence tail \(sequence.positions)"
            )
        }
        guard position < positionLimit else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is past the provisioned limit \(positionLimit)"
            )
        }
        guard row.count == config.dim else {
            throw NemoChonkForwardError.shapeMismatch(
                "an image row is \(row.count) wide, expected \(config.dim)"
            )
        }
        let dim = config.dim
        let streams = config.wideResidual.numResiduals
        for s in 0..<streams {
            for i in 0..<dim { sequence.streams[s * dim + i] = row[i] }
        }
        lastHidden = try forwardHidden(position: position)
        sequence.positions = position + 1
        sequence.tokenHistory.append(token)
    }

    /// Runs one position from an explicit embedding row -- an image row the
    /// vision tower produced -- instead of a token's embedding.
    ///
    /// The reference replaces the `[IMG]` positions of the embedding matrix
    /// with the tower's rows before the three-stream repeat; nothing else in
    /// the text model knows about images (no position ids, no masks -- the
    /// trunk is NoPE). `token` is still recorded in the token history so the
    /// prefix rule sees the same ids the prompt carried.
    public func forwardEmbeddingRow(
        _ row: [Float], token: Int, position: Int
    ) throws -> [Float] {
        guard position == sequence.positions else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is not the sequence tail \(sequence.positions)"
            )
        }
        guard position < positionLimit else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is past the provisioned limit \(positionLimit)"
            )
        }
        guard row.count == config.dim else {
            throw NemoChonkForwardError.shapeMismatch(
                "an image row is \(row.count) wide, expected \(config.dim)"
            )
        }
        let dim = config.dim
        let streams = config.wideResidual.numResiduals
        for s in 0..<streams {
            for i in 0..<dim { sequence.streams[s * dim + i] = row[i] }
        }
        let hidden = try forwardHidden(position: position)
        sequence.positions = position + 1
        sequence.tokenHistory.append(token)
        lastHidden = hidden
        return try weights.logits(hidden)
    }

    /// Runs the 40-block trunk for one position and returns the final hidden
    /// row (after the wide-residual readout and the final norm).
    ///
    /// `position` must equal the sequence tail and be inside the provisioned
    /// limit -- the same guard the token entry points apply, so a direct call
    /// cannot index `NemoChonkSparseMQA`'s row storage out of range. A throw
    /// mid-trunk resets the sequence: the recurrent and cache state may be half
    /// advanced while `positions`/`tokenHistory` still describe the old prefix,
    /// and a later `reusablePrefix` must not certify that torn state.
    public func forwardHidden(position: Int) throws -> [Float] {
        guard position == sequence.positions else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is not the sequence tail \(sequence.positions)"
            )
        }
        guard position < positionLimit else {
            throw NemoChonkForwardError.unsupported(
                "position \(position) is past the provisioned limit \(positionLimit)"
            )
        }
        do {
            return try forwardHiddenUnchecked(position: position)
        } catch {
            sequence.reset()
            routerSelections.removeAll()
            indexerSelections.removeAll()
            mixerOutputs.removeAll()
            ffnOutputs.removeAll()
            lastHidden = []
            throw error
        }
    }

    /// The trunk loop itself, with the position already checked by
    /// `forwardHidden(position:)`.
    private func forwardHiddenUnchecked(position: Int) throws -> [Float] {
        let dim = config.dim
        let eps = config.normEps
        let maxForget = config.wideResidual.maxForget

        for block in config.blocks {
            let s = block.mixerSublayer
            // Read the mixer input from the streams.
            let attnReadLogit = try weights.vector("layers.\(s).attention_connection.reader.read_logit")
            let attnNorm = try weights.vector("layers.\(s).attention_norm.weight")
            let mixerInput = NemoChonkWideResidual.read(
                streams: sequence.streams, dim: dim, readLogit: attnReadLogit,
                normWeight: attnNorm, eps: eps
            )
            // A MoE block's shortcut read is taken from the streams AT BLOCK
            // INPUT (`input_reads()` returns it beside the mixer read), so it
            // must be read BEFORE the mixer write lands.
            var shortcut: [Float] = []
            if block.ffn == .moe {
                let shortcutReadLogit = try weights.vector("layers.\(s).shortcut_moe_reader.read_logit")
                let shortcutNorm = try weights.vector("layers.\(s).shortcut_moe_pre_norm.weight")
                shortcut = NemoChonkWideResidual.read(
                    streams: sequence.streams, dim: dim, readLogit: shortcutReadLogit,
                    normWeight: shortcutNorm, eps: eps
                )
            }
            // Mixer.
            let mixerOutput: [Float]
            switch block.mixer {
            case .gdp:
                mixerOutput = try NemoChonkGDP.forward(
                    hidden: mixerInput, state: sequence.gdp[block.index], block: block,
                    config: config, weights: weights,
                    capture: onGDPStage.map { sink in { stage, values in sink(block.index, stage, values) } }
                )
            case .sparse:
                let sparse = try NemoChonkSparseMQA.forward(
                    hidden: mixerInput, state: sequence.sparse[block.index], block: block,
                    config: config, weights: weights, position: position,
                    capture: onSparseStage.map { sink in { stage, values in sink(block.index, stage, values) } }
                )
                mixerOutput = sparse.output
                indexerSelections[block.index] = sparse.selected
                onIndexerSelected?(block.index, sparse.selected)
            }
            mixerOutputs[block.index] = mixerOutput
            onMixerComplete?(block.index, mixerOutput)
            // Write the mixer update.
            let attnWriteLogit = try weights.vector("layers.\(s).attention_connection.writer.write_logit")
            let attnRetention = try weights.vector("layers.\(s).attention_connection.writer.discount.retention_logit")
            NemoChonkWideResidual.write(
                streams: &sequence.streams, dim: dim, update: mixerOutput,
                writeLogit: attnWriteLogit, retentionLogit: attnRetention, maxForget: maxForget
            )

            // FFN, when the block has one. Megatron naming: a MoE block's
            // feed-forward is stored under the MIXER's sublayer index, a dense
            // block's under its own `-` position -- the same rule the catalog
            // uses.
            if block.hasFFN, let f = block.ffnSublayer {
                let ffnIndex = block.ffn == .moe ? s : f
                let ffnReadLogit = try weights.vector("layers.\(ffnIndex).ffn_connection.reader.read_logit")
                let ffnNorm = try weights.vector("layers.\(ffnIndex).ffn_norm.weight")
                let ffnInput = NemoChonkWideResidual.read(
                    streams: sequence.streams, dim: dim, readLogit: ffnReadLogit,
                    normWeight: ffnNorm, eps: eps
                )
                let ffnOutput: [Float]
                if block.ffn == .moe {
                    // The router and routed experts read the SHORTCUT stream
                    // (read at the block input), not the FFN-normed input.
                    let moe = try NemoChonkFFN.moe(
                        ffnInput: ffnInput, shortcut: shortcut, block: block,
                        config: config, weights: weights
                    )
                    ffnOutput = moe.output
                    routerSelections[block.index] = (moe.experts, moe.weights)
                    onRouterSelected?(block.index, moe.experts, moe.weights)
                } else {
                    ffnOutput = try NemoChonkFFN.dense(
                        input: ffnInput, block: block, config: config, weights: weights
                    )
                }
                ffnOutputs[block.index] = ffnOutput
                onFFNComplete?(block.index, ffnOutput)
                let ffnWriteLogit = try weights.vector("layers.\(ffnIndex).ffn_connection.writer.write_logit")
                let ffnRetention = try weights.vector("layers.\(ffnIndex).ffn_connection.writer.discount.retention_logit")
                NemoChonkWideResidual.write(
                    streams: &sequence.streams, dim: dim, update: ffnOutput,
                    writeLogit: ffnWriteLogit, retentionLogit: ffnRetention, maxForget: maxForget
                )
            }
            onBlockComplete?(block.index, sequence.streams)
        }

        // Final readout + norm.
        let readoutLogit = try weights.vector("wide_residual_readout.read_logit")
        let finalNorm = try weights.vector("norm.weight")
        return NemoChonkWideResidual.readout(
            streams: sequence.streams, dim: dim, readLogit: readoutLogit,
            normWeight: finalNorm, eps: eps
        )
    }
}
