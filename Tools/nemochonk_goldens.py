#!/usr/bin/env python3
"""Dump the reference vectors the NemoChonk host-forward gate reads.

`NemoChonkHostForwardTests` skips unless `/tmp/nemochonk_host_goldens.json`
exists, and the conformance gates it backs are `verifiedAgainstLocalDump` on
the strength of values in it. This script is the only producer of that file.

WHAT THE REFERENCE IS. The checkpoint's own implementation is a vLLM fork
(`ml5_model.py`, `ml5_gdp.py`, `ml5_smq.py`, `ml5_moe.py`, `ml5_wr.py`), which
needs CUDA and cannot run here. So the reference this tool runs is an
INDEPENDENT NumPy transcription of that graph, written from the reference
sources and reading the PUBLISHED shards directly -- the same role
`Tools/dsv41_layer_reference.py` plays for DeepSeek V4.1. It shares no code
with the Swift host forward, so a rule both of them got wrong the same way is
the only thing it cannot catch; every layout, dtype and dequantization bug is
caught by construction.

THE ARM. The reference's GEMMs are MXFP8 x MXFP8 with a dynamic activation
quant (`kMxfp8Dynamic`). The host forward runs the BF16-dequantized arm: the
weight is the reference's load-time MXFP8 value (`e4m3(clamp(w/scale)) *
scale`), the activation is FP32. This tool runs that same arm, so the two are
comparable; the activation-quantization difference is the `mxfp8Activation`
gate and is NOT measured here.

What it emits, and which Swift capture each key is compared against:

    tokens      the ids the reference ran on.
    logits      the last position's logits, all 262,144.
    hidden      the last position's final hidden row (after readout + norm).
    blocks      40 entries, `{streams, mixer, ffn}`: the three residual
                streams after the block, the mixer output, and the FFN output
                (absent when the block has no FFN), all at the last position.
                The Swift `onBlockComplete` seam captures the streams; the
                mixer/FFN outputs are captured by the test's own probe.
    routers     28 entries, `{block, experts, weights}`: the selected expert
                ids and their weights at the last position.
    indexers    8 entries, `{block, selected}`: the causal top-k rows the
                indexer selected at the last position.

    python3 Tools/nemochonk_goldens.py
    python3 Tools/nemochonk_goldens.py --prompt "Hello"
    python3 Tools/nemochonk_goldens.py --selftest
"""
import argparse
import json
import math
import os
import struct
import sys

import numpy as np

DEFAULT_SNAPSHOT = os.path.expanduser(
    "~/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview"
    "/snapshots/001e8a39c5a0559a4da5683056bcc5547f0a2a18"
)
OUT_PATH = "/tmp/nemochonk_host_goldens.json"


# --------------------------------------------------------------------------
# Element formats
# --------------------------------------------------------------------------

def bf16_to_f32(raw):
    """Widen a uint16 BF16 array to float32 (a shift, not a conversion)."""
    return (raw.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_round(x):
    """Round float32 to BF16 (round-to-nearest-even), returned as float32."""
    x = np.asarray(x, dtype=np.float32)
    bits = x.view(np.uint32)
    # NaN stays NaN (quieted); everything else rounds half-to-even.
    nan = (bits & 0x7FFFFFFF) > 0x7F800000
    rounding = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    rounded = ((bits + rounding) >> np.uint32(16)) << np.uint32(16)
    out = np.where(nan, (bits >> np.uint32(16) | np.uint32(0x0040)) << np.uint32(16), rounded)
    return out.astype(np.uint32).view(np.float32)


def _e4m3_positive_values():
    """The 127 finite non-negative E4M3 values, in code order (index == code)."""
    values = []
    for code in range(127):
        e = (code >> 3) & 0x0F
        m = code & 0x07
        if e == 0:
            values.append(m * 2.0 ** -9)
        else:
            values.append((1 + m / 8.0) * 2.0 ** (e - 7))
    return np.array(values, dtype=np.float32)


E4M3_VALUES = _e4m3_positive_values()  # 127 entries, code 0..126


def e4m3_round(x):
    """Round float32 to the nearest E4M3 value (RNE, saturating at 448)."""
    x = np.asarray(x, dtype=np.float32)
    sign = np.signbit(x)
    a = np.minimum(np.abs(x), np.float32(448.0))
    # searchsorted finds the first value >= a; pick the nearer of it and the
    # one below, ties to the EVEN code (index == code for positive values).
    hi = np.searchsorted(E4M3_VALUES, a, side="left")
    hi = np.clip(hi, 0, len(E4M3_VALUES) - 1)
    lo = np.maximum(hi - 1, 0)
    v_hi = E4M3_VALUES[hi]
    v_lo = E4M3_VALUES[lo]
    d_hi = np.abs(v_hi - a)
    d_lo = np.abs(a - v_lo)
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((hi % 2) == 0))
    out = np.where(choose_hi, v_hi, v_lo)
    # exact hits: searchsorted(side="left") lands on the equal value, d_hi == 0
    out = np.where(a == v_hi, v_hi, out)
    return np.where(sign, -out, out).astype(np.float32)


def e8m0_to_f32(raw):
    """UE8M0 byte -> float32 scale (byte 0 is 0, else 2^(b-127))."""
    b = raw.astype(np.int32)
    return np.where(b == 0, np.float32(0.0), np.exp2((b - 127).astype(np.float32))).astype(np.float32)


E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def e2m1_unpack(packed, logical_cols):
    """Unpack MXFP4 bytes: low nibble = even index, high nibble = odd."""
    b = packed.astype(np.uint8)
    lo = b & 0x0F
    hi = (b >> 4) & 0x0F
    def val(nib):
        mag = E2M1[nib & 0x07]
        return np.where(nib & 0x08, -mag, mag).astype(np.float32)
    out = np.empty((packed.shape[0], logical_cols), dtype=np.float32)
    out[:, 0::2] = val(lo)
    out[:, 1::2] = val(hi)
    return out


# --------------------------------------------------------------------------
# Snapshot reader
# --------------------------------------------------------------------------

class Snapshot:
    """Reads tensors out of the published shards by name, with a small cache.

    The shards are memory-mapped, so a tensor is a view and not a copy; the
    cache only holds the DECODED float32 arrays, which is what the reference
    arithmetic needs. A dense weight is decoded once per process.
    """

    def __init__(self, directory):
        self.directory = directory
        self.headers = {}
        self.files = {}
        self.index = {}
        self.data_base = {}
        for i in range(1, 5):
            name = f"consolidated-0000{i}-of-00004.safetensors"
            path = os.path.join(directory, name)
            with open(path, "rb") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(header_len))
            self.headers[name] = header
            self.data_base[name] = 8 + header_len
            self.files[name] = np.memmap(path, dtype=np.uint8, mode="r")
            for key, meta in header.items():
                if key != "__metadata__":
                    self.index[key] = (name, meta)
        self._cache = {}

    def meta(self, name):
        if name not in self.index:
            raise KeyError(name)
        return self.index[name][1]

    def raw(self, name):
        shard, meta = self.index[name]
        start, end = meta["data_offsets"]
        base = self.data_base[shard]
        return self.files[shard][base + start: base + end]

    def shape(self, name):
        return self.meta(name)["shape"]

    def dtype(self, name):
        return self.meta(name)["dtype"]

    def decode(self, name):
        """The tensor as float32, widened from its stored dtype."""
        if name in self._cache:
            return self._cache[name]
        meta = self.meta(name)
        raw = self.raw(name)
        dt = meta["dtype"]
        shape = meta["shape"]
        if dt == "BF16":
            arr = bf16_to_f32(np.frombuffer(raw, dtype=np.uint16)).reshape(shape)
        elif dt == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        elif dt == "U8":
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()
        else:
            raise ValueError(f"{name}: unsupported dtype {dt}")
        self._cache[name] = arr
        return arr

    def vector(self, name):
        return self.decode(name).astype(np.float32, copy=False)

    def matrix(self, name):
        """A 2-D weight, MXFP8-dequantized when it has a qscale_weight partner."""
        arr = self.decode(name)
        scale_name = name.replace(".weight", ".qscale_weight")
        if scale_name != name and scale_name in self.index:
            scale = self.decode(scale_name)
            arr = mxfp8_dequant(arr, scale)
        return arr.astype(np.float32, copy=False)

    def expert(self, name):
        """One routed expert's packed MXFP4 matrix, dequantized."""
        packed = self.decode(name)
        scales = self.decode(name + "_scale")
        logical = packed.shape[1] * 2
        values = e2m1_unpack(packed, logical)
        # one e8m0 byte per 32 logical columns
        s = e8m0_to_f32(scales)  # [rows, blocks]
        expanded = np.repeat(s, 32, axis=1)[:, :logical]
        return (values * expanded).astype(np.float32)


def mxfp8_dequant(weight, scale):
    """The reference's load-time MXFP8 conversion: e4m3(clamp(w/scale)) * scale.

    `scale` is F32, one power-of-two per (row, 32-column block).
    """
    rows, cols = weight.shape
    blocks = cols // 32
    w = weight.reshape(rows, blocks, 32)
    s = scale.reshape(rows, blocks, 1)
    q = e4m3_round(w / s)
    return (q * s).reshape(rows, cols)


# --------------------------------------------------------------------------
# The reference graph
# --------------------------------------------------------------------------

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    """FLA's softplus: linear above 20."""
    return np.where(x <= 20.0, np.log1p(np.exp(np.minimum(x, 20.0))), x)


def rms_norm(x, weight, eps):
    """RMSNorm in fp32, output rounded to BF16 (the reference's dtype)."""
    inv = 1.0 / np.sqrt(np.mean(x * x) + eps)
    return f32_to_bf16_round(x * inv * weight)


def layer_norm(x, weight, bias, eps):
    mean = x.mean()
    var = np.mean((x - mean) ** 2)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def clamped_relu2(x, scale):
    """relu(scale * tanh(x / scale)) ** 2, rounded to BF16 at the OUTPUT.

    The reference's dense/shared MLP kernel (`_clamped_relu2_kernel` in
    mlp.py) and the CuTe MoE's ClampedRelu2 both compute the clamp, the relu
    and the square in fp32 and cast only the result to BF16. The
    BF16-after-the-clamp variant is `clamped_relu2` in moe.py, which is the
    non-Blackwell Triton FALLBACK -- not the path that runs.
    """
    clamped = scale * np.tanh(x / scale)
    return f32_to_bf16_round(np.maximum(clamped, 0.0) ** 2)


def l2_normalize(v, eps=1e-6):
    return v / np.sqrt(np.sum(v * v) + eps)


def parse_pattern(pattern):
    """`hybrid_layer_pattern` -> the block list, the way the Swift config does."""
    blocks = []
    for s, ch in enumerate(pattern):
        if ch in "M*":
            blocks.append({"mixer": "gdp" if ch == "M" else "sparse",
                           "ffn": "none", "s": s, "f": None})
        else:
            b = blocks[-1]
            b["ffn"] = "dense" if ch == "-" else "moe"
            b["f"] = s
    return blocks


class Reference:
    """The Mistral 5 Nano graph, transcribed from the reference sources.

    One position at a time (the host forward's `forwardToken`), with the
    per-block state the reference keeps: GDP's convolution history and
    recurrent state, and the sparse blocks' K/V and indexer K rows.
    """

    def __init__(self, snap, params, capture=False):
        self.snap = snap
        self.p = params
        self.capture = capture
        self.dim = params["dim"]
        self.eps = params["norm_eps"]
        self.blocks = parse_pattern(params["hybrid_layer_pattern"])
        self.n_streams = params["residual"]["wide_residual"]["num_residuals"]
        self.max_forget = params["residual"]["wide_residual"]["retention"]["max_forget"]
        self.clamp_scale = params["squared_relu_tanh_clamp_scale"]
        self.streams = np.zeros(self.n_streams * self.dim, dtype=np.float32)
        self.gdp_state = {}
        self.sparse_state = {}
        self.positions = 0
        self._m = {}
        # When a dict, `gdp()` records its intermediate stages here (the last
        # GDP block to run wins). A diagnostic, like the Swift `onGDPStage`.
        self.stages = None

    # -- tensor access -----------------------------------------------------

    def vec(self, name):
        return self.snap.vector(name)

    def mat(self, name):
        if name not in self._m:
            self._m[name] = self.snap.matrix(name)
        return self._m[name]

    # -- wide residual -----------------------------------------------------

    def read(self, logit_name, norm_name):
        logit = self.vec(logit_name)
        norm = self.vec(norm_name)
        factors = f32_to_bf16_round(sigmoid(logit))
        x = self.streams.reshape(self.n_streams, self.dim)
        mix = (factors[:, None] * x).sum(axis=0)
        mix = f32_to_bf16_round(mix)
        return rms_norm(mix, norm, self.eps)

    def write(self, update, write_name, retention_name):
        write_logit = self.vec(write_name)
        retention_logit = self.vec(retention_name)
        write = 2.0 * sigmoid(write_logit)
        retention = 1.0 - self.max_forget * sigmoid(-retention_logit)
        x = self.streams.reshape(self.n_streams, self.dim)
        x = f32_to_bf16_round(x * retention[:, None] + update[None, :] * write[:, None])
        self.streams = x.reshape(-1).astype(np.float32)

    # -- GDP mixer ---------------------------------------------------------

    def gdp(self, hidden, s):
        g = self.p["gdp"]
        dim = self.dim
        q_heads, v_heads = g["n_qk_heads"], g["n_v_heads"]
        qk_dim, v_dim = g["qk_head_dim"], g["v_head_dim"]
        nh = g["num_householder"]
        q_dim = q_heads * qk_dim
        k_dim = q_heads * nh * qk_dim
        v_dim_total = v_heads * nh * v_dim
        out_dim = v_heads * v_dim
        width = g["conv_kernel_size"]

        q = self.mat(f"layers.{s}.attention.wq.weight") @ hidden
        k = self.mat(f"layers.{s}.attention.wk.weight") @ hidden
        v = self.mat(f"layers.{s}.attention.wv.weight") @ hidden
        gate = self.mat(f"layers.{s}.attention.wo_gate.weight") @ hidden
        decay = self.mat(f"layers.{s}.attention.w_decay.weight") @ hidden
        beta_logits = self.mat(f"layers.{s}.attention.w_beta.weight") @ hidden
        a_log = self.vec(f"layers.{s}.attention.decay.A_log")
        dt_bias = self.vec(f"layers.{s}.attention.decay.dt_bias")

        st = self.gdp_state.setdefault(s, {
            "conv": np.zeros((q_dim + k_dim + v_dim_total, width - 1), dtype=np.float32),
            "rec": np.zeros((v_heads, v_dim, qk_dim), dtype=np.float32),
        })
        # causal conv over [q|k|v], then SiLU
        def conv(x, w_name, channels, offset):
            w = self.vec(w_name)  # [channels, width]
            hist = st["conv"][offset:offset + channels]
            acc = (hist * w[:, :width - 1]).sum(axis=1) + x * w[:, width - 1]
            hist[:, :-1] = hist[:, 1:]
            hist[:, -1] = x
            return acc
        qc = conv(q, f"layers.{s}.attention.q_conv1d.weight", q_dim, 0)
        kc = conv(k, f"layers.{s}.attention.k_conv1d.weight", k_dim, q_dim)
        vc = conv(v, f"layers.{s}.attention.v_conv1d.weight", v_dim_total, q_dim + k_dim)
        conv_all = np.concatenate([silu(qc), silu(kc), silu(vc)])

        alpha = np.exp(-np.exp(a_log) * softplus(decay + dt_bias))
        beta = sigmoid(beta_logits)
        stages = self.stages if s == 0 else None
        if stages is not None:
            stages["mixerIn"] = hidden.tolist()
            stages["q"] = q.tolist()
            stages["k"] = k.tolist()
            stages["v"] = v.tolist()
            stages["conv"] = conv_all.tolist()
            stages["alpha"] = alpha.tolist()
            stages["beta"] = beta.tolist()

        scale = 1.0 / math.sqrt(qk_dim)
        out = np.zeros((v_heads, v_dim), dtype=np.float32)
        for h in range(v_heads):
            rec = st["rec"][h]
            rec *= alpha[h]
            for j in range(nh):
                ko = q_dim + (h * nh + j) * qk_dim
                vo = q_dim + k_dim + (h * nh + j) * v_dim
                kq = l2_normalize(conv_all[ko:ko + qk_dim])
                vj = conv_all[vo:vo + v_dim]
                u = rec @ kq
                rec += beta[h * nh + j] * np.outer(vj - u, kq)
            qo = h * qk_dim
            qh = l2_normalize(conv_all[qo:qo + qk_dim])
            out[h] = (rec @ qh) * scale

        if stages is not None:
            stages["out"] = out.reshape(-1).tolist()
        # RMSNormGated(group 64, norm_before_gate=False, silu)
        onw = self.vec(f"layers.{s}.attention.o_norm.weight").reshape(v_heads, v_dim)
        gated = out * silu(gate.reshape(v_heads, v_dim))
        inv = 1.0 / np.sqrt(np.mean(gated * gated, axis=1, keepdims=True) + self.eps)
        normed = f32_to_bf16_round(gated * inv * onw)
        if stages is not None:
            stages["gated"] = normed.reshape(-1).tolist()
        return self.mat(f"layers.{s}.attention.wo.weight") @ normed.reshape(-1)

    # -- sparse MQA --------------------------------------------------------

    def sparse(self, hidden, s, position):
        p = self.p
        dsa = p["dsa"]
        dim = self.dim
        head_dim = p["head_dim"]
        n_heads = p["n_heads"]
        kv_heads = p["n_kv_heads"]

        q = self.mat(f"layers.{s}.attention.wq.weight") @ hidden
        k = self.mat(f"layers.{s}.attention.wk.weight") @ hidden
        v = self.mat(f"layers.{s}.attention.wv.weight") @ hidden

        st = self.sparse_state.setdefault(s, {"k": [], "v": [], "ik": []})
        st["k"].append(k)
        st["v"].append(v)

        # indexer
        q_in = layer_norm(hidden, self.vec(f"layers.{s}.attention.indexer.q_input_norm.weight"),
                          self.vec(f"layers.{s}.attention.indexer.q_input_norm.bias"), dsa["norm_eps"])
        iq = (self.mat(f"layers.{s}.attention.indexer.wq_b.weight") @ q_in).reshape(dsa["n_heads"], dsa["head_dim"])
        ik_raw = self.mat(f"layers.{s}.attention.indexer.wk.weight") @ hidden
        ik = layer_norm(ik_raw, self.vec(f"layers.{s}.attention.indexer.k_norm.weight"),
                        self.vec(f"layers.{s}.attention.indexer.k_norm.bias"), dsa["norm_eps"])
        iw = self.mat(f"layers.{s}.attention.indexer.weights_proj.weight") @ hidden
        weights_scale = (dsa["head_dim"] ** -0.5) * (dsa["n_heads"] ** -0.5)
        st["ik"].append(ik)

        count = position + 1
        ik_all = np.stack(st["ik"])  # [count, head_dim]
        dots = np.maximum(iq @ ik_all.T, 0.0)  # [n_heads, count]
        scores = (dots * (iw * weights_scale)[:, None]).sum(axis=0)

        # Block 3's mixer sublayer is 5 (the pattern's `*` position), not 3.
        stages = self.stages if s == 5 else None
        if stages is not None:
            stages["scores"] = scores.tolist()
            stages["indexerQ"] = iq.reshape(-1).tolist()
            stages["indexerW"] = iw.tolist()
        topk = min(dsa["topk"], count)
        if topk < count:
            # ties break by lower position: stable sort on -score
            order = np.argsort(-scores, kind="stable")[:topk]
            selected = np.sort(order)
        else:
            selected = np.arange(count)

        # main attention over the selected rows
        k_all = np.stack(st["k"])  # [count, head_dim]
        v_all = np.stack(st["v"])
        scale = 1.0 / math.sqrt(head_dim)
        qh = q.reshape(n_heads, head_dim)
        logits = (qh @ k_all[selected].T) * scale  # [n_heads, topk]
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        w /= w.sum(axis=1, keepdims=True)
        attn = (w @ v_all[selected]).reshape(-1)
        return self.mat(f"layers.{s}.attention.wo.weight") @ attn, selected

    # -- feed-forward ------------------------------------------------------

    def moe(self, ffn_input, shortcut, s):
        moe = self.p["moe"]
        dim = self.dim
        latent = moe["expert_latent_dim"]
        hidden = moe["expert_hidden_dim"]

        logits = self.mat(f"layers.{s}.gate.weight") @ shortcut
        bias = self.vec(f"layers.{s}.router_biases")
        scores = sigmoid(logits)
        keys = scores + bias  # router_bias_space == "score"
        order = np.argsort(-keys, kind="stable")
        selected = order[:moe["num_experts_per_tok"]]
        w = scores[selected]
        w = w / w.sum() * moe["routed_scale"]

        down = self.mat(f"layers.{s}.routed_expert_down_proj.weight") @ shortcut
        routed = np.zeros(latent, dtype=np.float32)
        for i, e in enumerate(selected):
            w1 = self.snap.expert(f"layers.{s}.experts.{int(e)}.w1.weight")
            w2 = self.snap.expert(f"layers.{s}.experts.{int(e)}.w2.weight")
            pre = w1 @ down
            act = clamped_relu2(pre, self.clamp_scale)
            routed += w[i] * (w2 @ act)
        normed = rms_norm(routed, self.vec(f"layers.{s}.routed_expert_norm.weight"), self.eps)
        routed_out = self.mat(f"layers.{s}.routed_expert_up_proj.weight") @ normed

        shared_pre = self.mat(f"layers.{s}.shared_experts.w1.weight") @ ffn_input
        shared_act = clamped_relu2(shared_pre, self.clamp_scale)
        shared_out = self.mat(f"layers.{s}.shared_experts.w2.weight") @ shared_act
        return routed_out + shared_out, selected, w

    def dense(self, x, f):
        w1 = self.mat(f"layers.{f}.ffn.ffn.w1.weight")
        w2 = self.mat(f"layers.{f}.ffn.ffn.w2.weight")
        pre = w1 @ x
        act = clamped_relu2(pre, self.clamp_scale)
        return w2 @ act

    # -- one position ------------------------------------------------------

    def forward(self, token, position):
        dim = self.dim
        emb = embedding_row(self.snap, token)
        self.streams = np.tile(emb, self.n_streams).astype(np.float32)
        record = {"blocks": [], "routers": [], "indexers": []}
        for bi, b in enumerate(self.blocks):
            s = b["s"]
            mixer_in = self.read(f"layers.{s}.attention_connection.reader.read_logit",
                                 f"layers.{s}.attention_norm.weight")
            shortcut = None
            if b["ffn"] == "moe":
                shortcut = self.read(f"layers.{s}.shortcut_moe_reader.read_logit",
                                     f"layers.{s}.shortcut_moe_pre_norm.weight")
            if b["mixer"] == "gdp":
                mixer_out = self.gdp(mixer_in, s)
            else:
                mixer_out, selected = self.sparse(mixer_in, s, position)
                record["indexers"].append({"block": bi, "selected": selected.tolist()})
            self.write(mixer_out, f"layers.{s}.attention_connection.writer.write_logit",
                       f"layers.{s}.attention_connection.writer.discount.retention_logit")
            ffn_out = None
            if b["ffn"] != "none":
                f = b["f"]
                fi = s if b["ffn"] == "moe" else f
                ffn_in = self.read(f"layers.{fi}.ffn_connection.reader.read_logit",
                                   f"layers.{fi}.ffn_norm.weight")
                if b["ffn"] == "moe":
                    ffn_out, selected, w = self.moe(ffn_in, shortcut, s)
                    record["routers"].append({"block": bi, "experts": selected.tolist(),
                                              "weights": w.tolist()})
                else:
                    ffn_out = self.dense(ffn_in, fi)
                self.write(ffn_out, f"layers.{fi}.ffn_connection.writer.write_logit",
                           f"layers.{fi}.ffn_connection.writer.discount.retention_logit")
            if self.capture:
                record["blocks"].append({
                    "streams": self.streams.tolist(),
                    "mixer": mixer_out.tolist(),
                    "ffn": None if ffn_out is None else ffn_out.tolist(),
                })
        # readout + final norm
        rl = self.vec("wide_residual_readout.read_logit")
        factors = f32_to_bf16_round(sigmoid(rl))
        x = self.streams.reshape(self.n_streams, dim)
        mix = f32_to_bf16_round((factors[:, None] * x).sum(axis=0))
        hidden = rms_norm(mix, self.vec("norm.weight"), self.eps)
        logits = head_logits(self.snap, hidden)
        self.positions = position + 1
        return logits, hidden, record


# --------------------------------------------------------------------------
# Chunked head / embedding reads (the tables are 3.2 GB as float32)
# --------------------------------------------------------------------------

def embedding_row(snap, token):
    """One row of tok_embeddings.weight, widened from BF16."""
    meta = snap.meta("tok_embeddings.weight")
    raw = snap.raw("tok_embeddings.weight")
    rows, cols = meta["shape"][0], meta["shape"][1]
    # The token id comes from a prompt or a CLI argument, so it is range
    # checked: an out-of-range id would slice past the tensor and read zeros
    # (or a short slice) rather than refusing.
    if not isinstance(token, int) or token < 0 or token >= rows:
        raise ValueError(f"token id {token} is outside the {rows}-row embedding table")
    start = token * cols * 2
    return bf16_to_f32(np.frombuffer(raw[start:start + cols * 2], dtype=np.uint16)).astype(np.float32)


def head_logits(snap, hidden, chunk_rows=8192):
    """output.weight @ hidden, a chunk of rows at a time."""
    meta = snap.meta("output.weight")
    raw = snap.raw("output.weight")
    rows, cols = meta["shape"]
    out = np.empty(rows, dtype=np.float32)
    for start in range(0, rows, chunk_rows):
        n = min(chunk_rows, rows - start)
        block = bf16_to_f32(
            np.frombuffer(raw[start * cols * 2:(start + n) * cols * 2], dtype=np.uint16)
        ).reshape(n, cols)
        out[start:start + n] = block @ hidden
    return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def load_params(directory):
    with open(os.path.join(directory, "params.json")) as f:
        return json.load(f)


def run(directory, tokens, capture=True):
    snap = Snapshot(directory)
    params = load_params(directory)
    ref = Reference(snap, params, capture=capture)
    ref.stages = {}
    logits = hidden = record = None
    for position, token in enumerate(tokens):
        logits, hidden, record = ref.forward(token, position)
    return snap, params, ref, logits, hidden, record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default=DEFAULT_SNAPSHOT)
    ap.add_argument("--prompt", default=None, help="text to tokenize with tekken")
    ap.add_argument("--tokens", default="1,36,3745,69242,1322,7435,1719,1449,1557,1418,34037,23665,37,3,21424,4",
                    help="comma-separated token ids (default: the v15 prefix for 'Hello')")
    ap.add_argument("--out", default=OUT_PATH)
    ap.add_argument("--no-capture", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    tokens = [int(t) for t in args.tokens.split(",")]
    if args.prompt is not None:
        tokens = tokenize_with_tekken(args.snapshot, args.prompt)

    snap, params, ref, logits, hidden, record = run(
        args.snapshot, tokens, capture=not args.no_capture
    )
    sparse_keys = {"scores", "indexerQ", "indexerW"}
    payload = {
        "snapshot": os.path.basename(os.path.normpath(args.snapshot)),
        "gdpStages": {k: v for k, v in ref.stages.items() if k not in sparse_keys},
        "sparseStages": {k: v for k, v in ref.stages.items() if k in sparse_keys},
        "tokens": tokens,
        "logits": logits.tolist(),
        "hidden": hidden.tolist(),
        "blocks": record["blocks"],
        "routers": record["routers"],
        "indexers": record["indexers"],
    }
    with open(args.out, "w") as f:
        json.dump(payload, f)
    print(f"wrote {args.out}: {len(tokens)} tokens, argmax {int(np.argmax(logits))}, "
          f"logit range [{logits.min():.4f}, {logits.max():.4f}]")
    return 0


def tokenize_with_tekken(directory, text):
    """Tokenize with the checkpoint's tekken.json through mistral-common."""
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    tokenizer = MistralTokenizer.from_file(os.path.join(directory, "tekken.json"))
    return tokenizer.encode(text, add_special_tokens=False)


def selftest():
    """Exercise the element formats and the pattern parser with no snapshot."""
    rng = np.random.default_rng(7)
    x = rng.normal(0, 1, 1000).astype(np.float32) * 50
    # E4M3 round-trip: every value must be exactly representable afterwards.
    y = e4m3_round(x)
    assert np.array_equal(y, e4m3_round(y)), "e4m3 round is not idempotent"
    assert np.all(np.abs(y) <= 448.0)
    # BF16 round-trip.
    b = f32_to_bf16_round(x)
    assert np.array_equal(b, f32_to_bf16_round(b)), "bf16 round is not idempotent"
    # MXFP4 unpack: low nibble is the even index.
    packed = np.array([[0x21]], dtype=np.uint8)  # low=1 -> 0.5, high=2 -> 1.0
    vals = e2m1_unpack(packed, 2)
    assert vals[0, 0] == 0.5 and vals[0, 1] == 1.0, vals
    # Pattern: the published pattern yields 40 blocks, 8 sparse, 28 MoE.
    pattern = ("M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*"
               "EMEMEM*EMEM-M-")
    blocks = parse_pattern(pattern)
    assert len(blocks) == 40, len(blocks)
    assert sum(1 for b in blocks if b["mixer"] == "sparse") == 8
    assert sum(1 for b in blocks if b["ffn"] == "moe") == 28
    assert [i for i, b in enumerate(blocks) if b["ffn"] == "dense"] == [0, 1, 38, 39]
    print("selftest ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
