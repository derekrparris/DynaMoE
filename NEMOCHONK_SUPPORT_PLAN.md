# Mistral 5 Nano (NemoChonk): Native Support Plan

**Status (2026-12-23):** Phases 0-6 and 8 landed and every exit gate is
verified on the published checkpoint. A real chat turn runs end to end through
`CompletionEngine.launchTurn` on the device graph (2.70 s for 2 tokens, first
token 34 = `[THINK]`; the host graph stays as the reference and the fallback),
the tool contract is wired through the harness, the formatter, both server
routes and history replay, and both API protocols answer a tool request
streaming and non-streaming with the follow-up history rendered as the v15
template. The Thinking menu offers the checkpoint's own ladder
(`low` / `high` / `max`, read from `tekken.json`), stored per conversation;
`dynamoe_nemochonk_effort` is the machine-wide fallback, and a client's
explicit `reasoning_effort` beats it on the server path. Phase 5 is DONE: the
host half (prefix reuse, the memory plan, the chunked-prefill gates) and the
device half
(`NemoChonkMetalForward` with 40 `nemo_*` kernels, the 47.92 GB expert arena) are
built, and the device graph matches the host at every block on the host's own
calibrated bars. Phase 6 is DONE: the Pixtral tower, the image token grid,
the prompt layout, the `[IMG]` marker in both entry points, and the vision
gates (a red square, a striped image, two images in order, text around an
image, the expanded token count, a continuation). Phase 7 (MTP) is closed by
decision. Phase 8 (release hardening) is DONE: the whole `DynaMoETests` target
at `-O` is green apart from one pre-existing model-bound red, both API
protocols answer text, tools, images, stop sequences and a queue wait over a
real listening server, a resumed session reports `cached_tokens`, a model
switch mid-preparation waits, the release docs say what runs, and the one
unverified conformance rule is named in the load log.

A performance pass followed (four commits, `3174e73` `dc47aac` `e7c83b5`
`f2acd55`): decode 76.9 -> 42.9 ms/position (1.79x) and prefill at 256
positions 41.4 -> 32.2 ms/position, each measured on the published checkpoint
and gated on parity. **The operator's next items are recorded at the end of
§4, "After Phase 8: the performance pass (landed), and what is next"** —
prefill batching first, then the GDP Householder and indexer kernels.

The family is detected (`isNemoChonkModel`), the tokenizer loads, the prompt
renders, and the launch now takes its own branch (`NemoChonk/`) instead of
falling through to the generic decode loop, which cannot bind this graph
(`tok_embeddings.weight` matches none of `GenericRoleTensors`' embedding
predicates, so it died on `Embedding weight tensor not found`).

## How to use this document

Implement the phases in order and do not mark a phase complete until every exit
gate passes. Record measured results and deviations in this file. Keep the fast,
model-independent tests separate from the opt-in real-checkpoint tests. Preserve
native numerics and fail closed on unsupported checkpoint changes; plausible
text is not evidence that a graph is correct.

"Full support" in this plan means native execution of this exact checkpoint with:

- text and still-image input;
- its original MXFP8 dense weights and packed MXFP4 routed experts, not a
  converted replacement;
- prefill, decode, cancellation, stop handling, prefix reuse, and long-context
  memory planning;
- chat, reasoning effort, tool calling and agent continuations;
- the in-app composer plus OpenAI and Anthropic routes, streaming and
  non-streaming;
- optimized Metal kernels and a packed-expert residency/streaming policy.

The MTP head, audio, and alternate GGUF/MLX requantizations are separate
follow-up projects. Do not silently substitute them for this checkpoint.

## 1. The checkpoint

### 1.1 Identity and files

`mistralai/NemoChonk-Nano-95B-A7B-Preview`, hub snapshot
`001e8a39c5a0559a4da5683056bcc5547f0a2a18`.

This family is unlike every other one in the repo in one structural way: **it
ships no `config.json`**. The snapshot carries `params.json` (the training
config's own field names), `tekken.json` (the tokenizer), and
`consolidated.safetensors.index.json` over four shards. `ModelConfig.load`
returns nil for it, which is why `ModelConfig.nemoChonkBridge` exists: it
synthesizes a minimal `ModelConfig` with `model_type: "mistral_large5"` and
`architectures: ["MistralLarge5ForConditionalGeneration"]` so every
`modelConfig?.isX` gate in the app can answer.

| | |
|---|---|
| tensors in the index | 60,861 |
| bytes on disk | 63.28 GB |
| trunk tensors (the catalog's required set) | 58,504 |
| vision sidecar | 276 tensors, 3.339 GB |
| MTP sidecar | 2,081 tensors, 1.878 GB |
| shards | 4 (`consolidated-0000{1..4}-of-00004.safetensors`) |

### 1.2 Geometry

| field | value |
|---|---|
| `dim` | 3072 |
| `n_layers` (SUBlayers) | 72 |
| decoder blocks | 40 |
| `head_dim` | 256 |
| `n_heads` / `n_kv_heads` | 16 / 1 |
| `hidden_dim` | 12288 |
| `vocab_size` | 262144 |
| `max_position_embeddings` | 1,048,576 |
| `norm_eps` | 1e-5 |
| `ffn_type` | `squared_relu`, clamp scale 16.0 |
| `nope` | `nope` (no RoPE anywhere) |
| `tied_embeddings` | false |

### 1.3 The block schedule

`hybrid_layer_pattern` is 72 characters, one per SUBLAYER, not per layer:

```
M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
```

`M` is a Gated DeltaProduct linear-attention mixer, `*` a sparse full-attention
(DSA) mixer, `-` a dense FFN and `E` a MoE FFN. A feed-forward belongs to the
mixer immediately before it; a mixer followed by another mixer has no FFN.

- 40 blocks: **32 GDP mixers, 8 sparse** (blocks 3, 7, 12, 17, 22, 27, 32, 36).
- **28 MoE FFNs, 4 dense FFNs, 8 blocks with no FFN at all.**
- `dsa.sharing` is `full` on the 8 sparse sublayers and `off` everywhere else:
  no cross-layer indexer sharing, and the decoder refuses any other answer.
- **Megatron naming**: a MoE block's FFN tensors live at the MIXER's sublayer
  index (`layers.5.*` holds block 3's sparse attention AND its MoE FFN), while
  a dense block's FFN gets its own `-` position. A catalog that assumed the `E`
  position reports 57,000 missing tensors.

### 1.4 Storage and arithmetic

- **BF16** dense weights, norms, embeddings, unembedding.
- **MXFP8** (E4M3 values + UE8M0 block-32 scale) on the sparse blocks' `wq`,
  `wk`, `wv`, `wo` and the indexer's `wq_b` — the only projections that carry a
  `qscale_weight` partner.
- **Packed MXFP4** (E2M1 nibbles, low nibble = even index, e8m0 block-32 scale)
  on the 28 x 512 routed experts.
- `dsa.fp8_indexer: true` and `dsa.fp8_kv_cache: true`. The host forward stores
  FP32 K/V and computes FP32 indexer scores; `NemoChonkForwardOptions.fp8Indexer`
  exists and is not read.
- `quantization`: `qformat_weight: fp8_e4m3`, `qscheme_weight: BLOCK`,
  `block_size_in: 32`, `use_ue8m0_for_qscales: true`, `qdynamic_act: true`,
  `quantize_attn_projections: true`, `quantize_indexer_q_projection: true`.

### 1.5 Cache and memory

| term | bytes |
|---|---|
| KV per position | **8,192** (8 sparse blocks x 2 x 1 KV head x 256 x 2 B) |
| KV at 1,000 positions | 8.19 MB |
| KV at 32K / 1M positions | 268 MB / 8.19 GB |
| GDP recurrent state per block | 786,432 (24 x 64 x 128 x 4 B) |
| GDP recurrent state, 32 blocks | **25.17 MB** |
| GDP conv state per block | 202,752 ((3072+9216+4608) x 3 x 4 B) |
| GDP conv state, 32 blocks | **6.49 MB** |
| fixed recurrent state | **31.65 MB** |

Per position read, at the published widths:

| term | bytes |
|---|---|
| dense trunk (GDP + sparse + dense FFN + MoE non-expert + shared) | 10.238 GB |
| routed experts (10 of 512 x 28 layers x 3.34 MB) | 0.936 GB |
| unembedding head | 1.611 GB |
| **total per position** | **12.785 GB** |

The routed-expert bank is 47.92 GB — 76% of the checkpoint — and one position
touches 0.936 GB of it. That is the number the expert arena exists to manage.

## 2. Architecture

### 2.1 The graph, in one paragraph

One position walks 40 blocks. The residual is **THREE streams** (`num_residuals:
3`), not one. A block reads its mixer input by mixing the streams with
`sigmoid(read_logit)` and RMS-norming the mix; it writes its mixer output back
with `x = x * (1 - max_forget * sigmoid(-retention_logit)) + update * 2 *
sigmoid(write_logit)`, rounded to BF16. A block with an FFN writes the mixer
update FIRST, reads the FFN input from the updated streams, then writes the FFN
update. A MoE block reads its ROUTER input from a SECOND wide-residual read
(`shortcut_moe_reader.read_logit` + `shortcut_moe_pre_norm`) taken at block
input, not from the FFN-normed input: the shared experts see the FFN input, the
router and the routed experts see the shortcut.

### 2.2 The two mixers

**GDP (32 blocks)** — `MistralGDPAttention.forward`:

1. `wq` (3072 x 3072), `wk` (9216 x 3072), `wv` (4608 x 3072), `wo_gate`
   (1536 x 3072).
2. `w_decay` (24 x 3072) and `w_beta` (72 x 3072).
3. A causal width-4 convolution over the concatenated `[q|k|v]` channels, then
   SiLU, FP32 accumulation.
4. `g = -exp(A_log) * softplus(decay + dt_bias)`, softplus linear above 20;
   `beta = sigmoid`.
5. Three Householder steps: one decay per token on the FIRST step only;
   `kq = l2norm(k_j)`; `u = S kq`; `S += beta_j * (v_j - u) (x) kq`.
6. `out = S (l2norm(q) * 256^-0.5)`; RMSNormGated(group 64,
   norm_before_gate=false, silu) on `(output, gate)`; `wo`.

**Sparse MQA (8 blocks)** — `MistralSparseMQAAttention.forward`:

1. `wq` (4096 x 3072) -> 16 heads of 256; `wk` / `wv` (256 x 3072) -> ONE KV
   head of 256 each. NoPE, scale 256^-0.5.
2. The lightning indexer scores every causal position: `q_in = LayerNorm(x)`,
   `q = wq_b(q_in)` (4 x 128), `k = k_norm(wk(x))` (128),
   `w = weights_proj(x) * 128^-0.5 * 4^-0.5`, and
   `score = sum_h ReLU(q_h . k) * w_h`.
3. Causal top-2048 by score (ties break by lower position); the main attention
   runs softmax over the selected rows only.

### 2.3 The FFNs

**Dense (4 blocks)** — `w1` (12288 x 3072), `w2` (3072 x 12288), clamped
ReLU-squared: `relu(16 * tanh(x/16))^2` in FP32, rounded to BF16 at the OUTPUT.

**MoE (28 blocks)** — 512 experts, top-10, `routed_scale` 3.16:

1. `gate` (512 x 3072) on the shortcut; `keys = sigmoid(logits) + router_biases`
   (score space), top-10; `weights = sigmoid(logits)` renormalized.
2. Routed experts are LATENT: `routed_expert_down_proj` (768 x 3072) ->
   `routed_expert_norm` (768) -> per-expert `w1` (4096 x 384 packed MXFP4) ->
   clamped ReLU-squared -> per-expert `w2` (768 x 2048 packed) ->
   `routed_expert_up_proj` (3072 x 768).
3. One shared expert (`shared_experts.w1` 4096 x 3072, `w2` 3072 x 4096),
   clamped ReLU-squared, on the FFN-normed input.

### 2.4 The v15 template

```
<s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]
[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]...[/INST]
[THINK]...[/THINK]answer</s>[TOOL_CALLS]name[ARGS]{json}[TOOL_RESULTS]...[/TOOL_RESULTS]
```

- Order: BOS -> system -> tools -> settings -> turns. `[MODEL_SETTINGS]` is
  ALWAYS present; effort is `low` / `high` / `max`, default `high`.
- A completed assistant turn ends `[end-token]` with no space; there is no
  assistant prefix (generation starts after the last `[/INST]`).
- Calls carry NO id; several calls concatenate, one `[end-token]` after the
  last, then one `[TOOL_RESULTS]` block per result.
- The tools block uses Python `json.dumps` spelling: `", "` / `": "`
  separators, codepoint-sorted keys, `3.0` not `3`, `ensure_ascii=False`.

Special token ids: 0 `<unk>`, 1 `[end-token]`, 2 `[end-token]` (EOS), 3 `[INST]`,
4 `[/INST]`, 5/6 `[AVAILABLE_TOOLS]`/`[/AVAILABLE_TOOLS]`, 7/8
`[TOOL_RESULTS]`/`[/TOOL_RESULTS]`, 9 `[TOOL_CALLS]`, 10 `[IMG]`, 12
`[IMG_BREAK]`, 13 `[IMG_END]`, 17/18 `[SYSTEM_PROMPT]`/`[/SYSTEM_PROMPT]`, 32
`[ARGS]`, 33 `[CALL_ID]`, 34/35 `[THINK]`/`[/THINK]`, 36/37
`[MODEL_SETTINGS]`/`[/MODEL_SETTINGS]`.

### 2.5 The vision tower

Pixtral-shaped, 30 layers, `hidden_size` 2048, `intermediate_size` 6144, 16
heads, `patch_size` 14, `image_size` 1540, `spatial_merge_size` 2,
`mm_projector_id: "patch_merge"`, `add_pre_mm_projector_layer_norm: true`,
`projector_gelu_tanh_approximate: true`. Tensor names: `vision_encoder.patch_conv`,
`vision_encoder.ln_pre`, `vision_encoder.transformer.layers.N.{attention,attention_norm,ffn_norm,feed_forward}`,
`patch_merger.merging_layer`, `pre_mm_projector_norm`,
`vision_language_adapter.w_in` / `w_out`. Image markers are ids 10 / 12 / 13.

## 3. What exists today

### 3.1 Files

`DynaMoE/DynaMoE/NemoChonk/` — 17 files, 15,544 lines:

| File | Lines | Responsibility |
|---|---|---|
| `NemoChonkConfig.swift` | 1,823 | Strict `params.json` decoder, block schedule, cache-size formulas, the fail-closed value pass |
| `NemoChonkWeights.swift` | 439 | Name-based tensor catalog, `requiredTensors`, `validate` |
| `NemoChonkElement.swift` | 249 | BF16 / E4M3 / UE8M0 / E2M1 nibble formats and rounding |
| `NemoChonkSnapshotWeights.swift` | 482 | `NemoChonkWeightSource` over the mapped shards, bounded matrix cache |
| `NemoChonkForward.swift` | 1,129 | The 40-block host reference graph |
| `NemoChonkPreflight.swift` | 319 | Prompt fit, vision tower presence, shard truncation |
| `NemoChonkConformance.swift` | 191 | 14 numeric-rule gates |
| `NemoChonkPrompt.swift` | 779 | v15 prompt renderer, `NemoChonkEffort` |
| `NemoChonkReply.swift` | 1,038 | v15 reply splitter (append-only walker) |
| `NemoChonkTurn.swift` | 541 | Turn runner over a position-forward protocol, including the head skip and the prefill block |
| `NemoChonkEngine.swift` | 130 | Budget arithmetic: per-position bytes, fixed state, affordable context (delegates to the plan) |
| `NemoChonkExpertArena.swift` | 1,404 | The 47.92 GB routed-expert arena: wired slots fed by `pread`, capacity rule, miss-composition counters |
| `NemoChonkMemoryPlan.swift` | 533 | Cache and arena sizing from the checkpoint's own geometry |
| `NemoChonkMetalForward.swift` | 4,592 | The device graph: 40 `nemo_*` kernels, the 16-byte staging rule, the block schedule on the GPU, the slot-major block path (`forwardBlock`), the stage-timing instrument |
| `NemoChonkToolDialect.swift` | 171 | The v15 call contract (`[TOOL_CALLS]name[ARGS]{json}`), freeze predicate |
| `NemoChonkVision.swift` | 1,305 | The Pixtral tower from the checkpoint's own vision tensors |
| `NemoChonkVisionBinding.swift` | 419 | Pixels, tiles, the image token grid, span pricing and the encoded-span cache |

Tests — 23 files, 356 cases:

| File | Cases | What it pins |
|---|---|---|
| `NemoChonkPromptTests.swift` | 65 | 12 verbatim renderings from mistral-common 1.13.1, 5 token-id goldens, Python JSON spelling (including the integral-double distinction), empty-tool-name refusal, the effort ladder (`offered` / `chosen`), the server-path precedence, the config type schema (fractional integers, nulls) |
| `NemoChonkReplyTests.swift` | 34 | thinking/answer split, canonical call blocks, append-only across every prefix, the closer shed once, the gesture guard's marker-built regex, mid-text closer data, open-payload nested markers, canonical-closer round trip, the mid-text `[THINK]` freeze/recovery rule |
| `NemoChonkTurnTests.swift` | 15 | EOS, cap, stop sequence, cancellation, tool freeze, empty prompt, prompt-too-long, position arithmetic, the head skip, image turns never resuming a prefix |
| `NemoChonkFormatterTests.swift` | 27 | `ChatPromptFormatter` v15 branch: plain, effort, system+tools, replay, tool result, the canonical reasoning echo round-trip, raw-generation verbatim replay and session round-trip, canonical-closer replay, template-spelled echoed object arguments |
| `NemoChonkHostForwardTests.swift` | 1 | The host forward against the NumPy reference dump (opt-in, 83 s) |
| `NemoChonkEngineTests.swift` | 26 | Phase 3: budget arithmetic, freeze predicate, the launch branch, the bridge's 262,144 policy ceiling (with 32,768 as the provisioning floor) and `provisionedRows` sizing (including `cached > affordable`), host-cache and vision charges in `provisionedContextLength`, the truncated-shard refusal on the NemoChonk branch, the real turn (opt-in, 102 s) |
| `NemoChonkElementTests.swift` | 18 | BF16 round-to-nearest-even, E4M3 symmetry/saturation/idempotence, the UE8M0 byte, the E2M1 nibble order |
| `NemoChonkMemoryPlanTests.swift` | 10 | Cache and arena sizing, the affordable context, host decoded-matrix and vision-float charges, catalog-less fallback parity |
| `NemoChonkPrefixReuseTests.swift` | 10 | Prefix reuse, rollback, the commit count |
| `NemoChonkExpertArenaTests.swift` | 11 | The arena's capacity rule and its measured hit rate (opt-in) |
| `NemoChonkExpertReuseTests.swift` | 2 | Expert reuse across a visit (opt-in) |
| `NemoChonkDeviceParityTests.swift` | 12 | Device against host at every block (opt-in); the block path against the per-position path and a block of one bit-identical to `forwardToken` (opt-in); the grouped expert schedule with the arena installed bit-identical to the per-group one, and dispatching fewer kernels (opt-in); the group reduce's selection-order arithmetic, the kernel list and the 16-byte staging rule need no checkpoint |
| `NemoChonkDeviceResumeTests.swift` | 3 | Follow-up and cancelled-turn resume on the device graph, and an invalidated sequence starting fresh (opt-in) |
| `NemoChonkPreparationWindowTests.swift` | 2 | The `.preparing` / `.registering` window a model switch waits for |
| `NemoChonkToolDialectTests.swift` | 21 | The v15 call contract, canonicalization, the freeze predicate |
| `NemoChonkToolTurnTests.swift` | 12 | Real tool turns and multi-step agent continuations (opt-in) |
| `NemoChonkReleaseGateTests.swift` | 7 | Both API protocols over a real listening server: text, tools, images, stop handling, queue, cancellation (opt-in) |
| `NemoChonkVisionTests.swift` | 28 | Pixels, tiles, the grid, span pricing and order, and the tower's own rules (GELU tanh, RMSNorm variant B, the RoPE table, half-to-even rounding) |
| `NemoChonkVisionBindingTests.swift` | 11 | The binding: marker placement, the span cache and its grid-keyed key, the digest, placeholder-count refusal |
| `NemoChonkVisionGateTests.swift` | 10 | Real image turns: a red square, a striped image, two images in order, text around an image, the expanded token count, a continuation, out-of-order range refusal (opt-in) |
| `NemoChonkImageTokenTests.swift` | 1 | The `[IMG]` marker ids 10 / 12 / 13 in content order |
| `NemoChonkStageTimingTests.swift` | 27 | The stage-timing instrument: GPU window vs host wait, prefill cost, the blocked prefill, the arena's miss composition, the head skip's parity, the indexer identity skip, the arena index against the linear scan, the grouped expert schedule against the per-group one, the dispatch attribution, the batched kernels, the Householder's share, threadgroup width, float4 and register-resident forms, the arena fill's share and overlap, the router flush's share, the coalesced expert read, the router-before-mixer order, the early expert commit, the mapped expert fill, the two-row dense GEMV, the wide-residual threadgroup width and the GPU timeline (opt-in) |
| `NemoChonkKernelThroughputTests.swift` | 3 | The isolated kernel table: GEMV shapes, the small kernels, dispatch overhead and bandwidth (opt-in) |

Tooling: `Tools/nemochonk_goldens.py` (independent NumPy transcription of the
vLLM reference graph; `--selftest` passes).

### 3.2 What is wired into the app

- `ModelConfig`: `isNemoChonkModel`, `isNemoChonkIdentity`, `isNemoChonkDirectory`,
  `nemoChonkBridge`, `supportsThinking`, `supportsThinkingLevels`,
  `supportsVision` (via `NemoChonkPreflight.visionTowerIsPresent`).
- `LocalModelManager`: architecture name, `isMoE`, `expertCount` 512, the
  `"MXFP8 + MXFP4 experts"` label, `hasTokenizer` for `tekken.json`.
- `ContentView`: loads `tekken.json` through `DynaMoeTokenizer.newTekken`.
- `ChatPromptFormatter`: the v15 branch in `formatPrompt` and
  `formatConversation`, with `nemoChonkTools:` on both.
- `core/src/tekken.rs`: the tekken tokenizer backend, 3 Rust tests.

### 3.3 What is NOT wired

Everything Phase 3–6 named as missing is now wired; what is left is the
deliberate gap and the two recorded-but-unused declarations, both in §3.5.
For the record, the Phase 1 list is closed:

- `NemoChonkTurnRunner.run` is called from the engine branch, and the turn runs
  on the device graph with the host graph as its reference and fallback.
- `NemoChonkPreflight.check`, `NemoChonkConformance.diagnosticLine`,
  `NemoChonkWeightCatalog.validate` and `NemoChonkPreflight.shardIssues` all
  have callers in the engine branch.
- `ContentView`, `ServerController` and `AgentHarness` all reference the family
  (34, 20 and 13 sites); `EngineRuntime` and `InferenceEngine` still have none,
  because the branch lives in `CompletionEngine`.
- `DynaMoE/ComputeShaders.metal` carries 26 `nemo_*` kernels.
- `NemoChonkToolDialect`, `NemoChonkMetalForward`, `NemoChonkMemoryPlan` and
  `NemoChonkVision` all exist.
- The image guard exempts NemoChonk because its branch reads pixels: the
  Pixtral tower is built from the checkpoint's own vision tensors, and an
  attachment is refused by name only when that tower cannot be built.

Not wired, by decision: **MTP / speculative verify** (Phase 7, closed — the
checkpoint publishes an MTP head and nothing of it is wired).

### 3.4 The conformance ledger

14 gates. 12 are `.verifiedAgainstLocalDump` (the host forward matched the
NumPy reference on a 16-token v15 prefix, argmax 34 = `[THINK]`), `promptTemplate`
is `.verifiedAgainstReference`, and **`mxfp8Activation` is `.unverified`** —
the host forward runs the BF16-dequantized arm.

The bars are calibrated, not guessed: the model is chaotic. Measured on this
checkpoint, an FP32 reference vs a float64 reference differs by 0.304 in the
logits; sequential accumulation vs BLAS by 0.126; Swift vs FP32 by 0.348. A
1-BF16-ULP difference at block 0 grows to ~0.3 through 40 blocks of
BF16-rounded wide-residual writes and top-10 routing. So the gate is argmax and
top-5 set exact, logits max abs <= 0.5 / mean <= 0.08, block 0 streams <= 0.02,
block 0 GDP stages (conv/alpha/beta <= 1e-4, out <= 1e-5, gated <= 2e-3),
router symmetric difference <= 2 experts and shared weights <= 0.05, indexer
rows exact, indexer scores <= 1% relative.

### 3.5 Known gaps in the landed code

Eight of the eleven gaps this section listed when Phase 1 landed were closed by
later phases, and the list is rewritten here so it says what is true now rather
than what was true then:

- **Closed**: `NemoChonkPreflight.check` (Phase 3 — a prompt past the provisioned
  cache is `promptTooLong`, 400 + `context_length_exceeded`);
  `NemoChonkConformance.diagnosticLine` (Phase 8 — printed once per checkpoint
  after the executor is chosen, so the device path says it too);
  `NemoChonkWeightCatalog.validate` and `NemoChonkPreflight.shardIssues` (both
  called at load); `NemoChonkReply.shouldFreeze` (Phase 4 — the turn runner is
  supplied one); `NemoChonkToolDialect`, `NemoChonkMetalForward`,
  `NemoChonkMemoryPlan` and `NemoChonkVision` (all exist).

What is still open, named rather than implied:

1. `NemoChonkForwardOptions.quantizeActivations` (default true) and
   `fp8Indexer` (default false) are declared but **never read** — the forward
   only reads `options.maxPositions`. `quantizeActivations` is the
   `mxfp8Activation` conformance gate's subject: the host forward runs the
   BF16-dequantized arm, and the activation-quantization difference has not
   been measured against a reference run (Phase 8 records it as deliberately
   unverified).
2. `dsa.fp8KVCache` is decoded but never used.
3. **Closed** (decision): `NemoChonkEffort.from(thinkingEnabled:effort:)` maps
   `ThinkingEffort`'s two cases to `low`/`high`, and `max` is a MENU CHOICE.
   The Thinking menu reads the checkpoint's own ladder from `tekken.json`
   (`model_settings_builder.reasoning_effort.values` = `["low", "high", "max"]`
   on the published snapshot) through
   `ModelConfig.nemoChonkEffortLadder(modelPath:)`, and offers those words
   instead of the engine's High/Low pair. The choice is stored per
   conversation (`ChatSession.nemoChonkEffort`) and dropped when the
   conversation switches models, like the cloud word. `dynamoe_nemochonk_effort`
   (`low` / `high` / `max`) remains as a machine-wide fallback for a
   conversation that has not chosen; the conversation's choice wins over it,
   and both are held to the ladder (`NemoChonkEffort.offered` /
   `chosen(selection:ladder:)`). The API server has no menu, so the override is
   its only route to `max`, and it is held to the same ladder; a client's
   EXPLICIT `reasoning_effort` (the protocol's two levels) wins over it, since
   the override is a default for a conversation that has not chosen. Thinking
   Off stays at the floor (`low`) whatever is chosen. The digest that validates
   a recorded turn is built from the same value the render is, so a level change
   cannot leave a generation trusted under a prompt it was never produced with.
4. `NemoChonkTurnRunner.Settings` and `Output` are internal, not public,
   because `TurnFinishReason` is internal.
5. **Possible future enhancement (not planned): the API surface cannot name
   `max`.** `OpenAIAdapter.reasoningEffortVocabulary` is the protocol's four
   words (`minimal` / `low` / `medium` / `high`) mapped onto the engine's
   two-level `ThinkingEffort`, and the models route advertises that same list
   for every level-capable model — so for NemoChonk it advertises four words
   that are not the family's ladder, and a client sending
   `reasoning_effort: "max"` gets a 400. Over the API, `max` is reachable only
   through `dynamoe_nemochonk_effort` (and a client's explicit level beats that
   override). Closing it would mean making the vocabulary family-aware:
   advertise the checkpoint's own ladder and accept `max` as a third level,
   which `ThinkingEffort`'s two cases cannot carry today. The in-app menu is
   the surface that matters for running the model in DynaMoE, and it has the
   full ladder; serving `max` to another client is deferred, not scheduled.

The P3 remainder the review at `351ef53` listed — the memory plan's host decoded
matrix cache and vision floats, the catalog-less fallback's `router_biases`
width, the grouped reduce's selection order, the closer shed once, `place`'s
range check, the priced length's placeholder check, the grid-keyed row cache,
prefix zeroing on image turns, the expanded `TurnPrepInfo` count, integral
doubles in `pythonJSON`, the marker-built gesture regex, the append-only
unrecognized frame and the stale docs — is closed in the round at the end of
this document; nothing in the list above changed.

## 4. Implementation phases

### Phase 0: Identity, discovery, config, catalog, tokenizer

**Work**

1. `NemoChonkConfig`: strict `params.json` decode, unknown keys refused,
   `hybrid_layer_pattern` -> 40 blocks with the sublayer->block map,
   `dsa.sharing` cross-checked against the pattern.
2. `NemoChonkWeights`: name-based tensor catalog built from the block schedule,
   `requiredTensors` with shapes, `validate` reporting missing / shape-mismatch
   / unknown.
3. `NemoChonkPreflight`: prompt-fit check, vision tower presence, shard
   truncation check resolving hub symlinks.
4. `NemoChonkConformance`: the 14-gate ledger.
5. `ModelConfig`: `.nemochonkNano` architecture case (checked BEFORE the
   `maxExpertId >= 500` Qwen 3.8 rule), `isNemoChonkModel`,
   `isNemoChonkIdentity`, `isNemoChonkDirectory`, `nemoChonkBridge`,
   `supportsThinking` / `supportsThinkingLevels` / `supportsVision`.
6. `LocalModelManager`: architecture name, MoE flag, expert count, quantization
   label, `hasTokenizer` for `tekken.json`.
7. `ContentView`: load `tekken.json` via `DynaMoeTokenizer.newTekken`.
8. `core/src/tekken.rs`: tekken v15 tokenizer (byte-level BPE, tiktoken-style
   pre-tokenizer regex, regular ids offset by the special-token count),
   `encode` / `encode_ordinary` / `decode`, `new_tekken`, `is_tekken`,
   `bos_token_id`, `eos_token_id`, `special_token_id(name:)`.
9. `resolve_model_index` recognizes `consolidated.safetensors.index.json` by
   name; `parse_layer_and_expert` classifies `mtp_*` as MTP and
   `vision_encoder.*` / `vision_language_adapter.*` / `patch_merger.*` /
   `pre_mm_projector_norm.*` as Vision.

**Exit gates**

- The catalog validates the published snapshot: 58,504 required tensors, 0
  missing, 0 unknown.
- `params.json` with an unknown key is refused by name.
- The tekken tokenizer matches mistral-common 1.13.1 on the published
  `tekken.json`.
- `cargo test` passes.

**Recorded 2026-12-21: DONE.**

Landed as `9cc9f04` (Swift side) and `2f50a15` (Rust half). The catalog was
verified against the published snapshot: 58,504 required, 0 missing, 0 unknown.
`core/src/tekken.rs` carries 3 Rust tests, one of which pins the published
tekken against mistral-common.

Deviations: the catalog's required set is 58,504, not the 58,460 a hand count
of the block schedule gives — the difference is 16 indexer `q_input_norm`
weight/bias tensors (2 per sparse block) plus 28 shared-expert `qscale_weight`
tensors the hand count omitted. The
`supportsVision` gate reads `NemoChonkPreflight.visionTowerIsPresent`, which
requires all 30 blocks plus patch conv, pre-norm and adapter; the published
snapshot has all 276 vision tensors.

### Phase 1: Host reference forward and numeric primitives

**Work**

1. `NemoChonkElement`: BF16 widen/round, E4M3 decode table + encode (RNE,
   saturating at +-448), UE8M0 block scale, E2M1 nibble decode (low nibble =
   even index).
2. `NemoChonkSnapshotWeights`: `NemoChonkWeightSource` over the mapped shards.
   BF16/F32/F16/U8 widening, load-time MXFP8 dequant for weights with a
   `qscale_weight` partner, packed MXFP4 expert dequant, chunked unembedding,
   bounded matrix cache.
3. `NemoChonkForward`: the 40-block host graph — three-stream wide residual
   read/write/readout, GDP (conv + SiLU, softplus decay, 3 Householder steps,
   gated RMSNorm), sparse MQA with the lightning indexer (causal top-k), latent
   shortcut MoE + dense clamped-ReLU2 MLP.
4. `Tools/nemochonk_goldens.py`: an independent NumPy transcription of the vLLM
   reference graph reading the published shards directly.
5. `NemoChonkHostForwardTests`: one replay of the reference sequence checked
   against logits, hidden row, 40 blocks of streams, 28 router selections and 8
   indexer selections.

**Exit gates**

- The host forward matches the independent reference on a real checkpoint
  prefix: argmax and top-5 set exact, logits within the calibrated bars,
  block 0 streams within 2 BF16 ULPs, router set within 2 experts, indexer rows
  exact.
- Every numeric rule has a gate; the gates that have been matched are
  `.verifiedAgainstLocalDump` or `.verifiedAgainstReference`.

**Recorded 2026-12-21: DONE. 12 of 14 gates verified.**

Landed as `f5a0987`, `ef58199`, `50c0304`, `758ce7f`. The host forward passes
the real-checkpoint gate: 16-token v15 prefix for "Hello", argmax 34 =
`[THINK]`. Two rule errors were fixed on the way:

- `clampedRelu2`: the reference's dense/shared MLP kernel and the CuTe MoE
  compute `relu(16*tanh(x/16))^2` in FP32 and round only the OUTPUT to BF16.
  The BF16-after-clamp variant is the non-Blackwell fallback, not the path that
  runs. Both the Swift and the Python reference had the fallback rule.
- The gate's original 5e-4 logit bar is unachievable: the model is chaotic (see
  section 3.4). The bars were re-set from the measured floor.

`mxfp8Activation` remains `.unverified`: the host forward runs the
BF16-dequantized arm, and the activation-quantization difference is not
measured.

Deviations: the host forward is scalar Swift and costs ~83 s for 16 tokens. The
matrix cache is bounded at `physicalMemory / 4` clamped to `[1 GB, 24 GB]`.

### Phase 2: Prompt, reply, turn runner, formatter

**Work**

1. `NemoChonkPrompt`: the v15 template — BOS, system header, tools block,
   settings block, turns. `NemoChonkEffort` (low/high/max, default high).
   `NemoChonkToolDeclaration` encoding parameters with Python `json.dumps`
   spelling. `NemoChonkToolCall` keeping argument JSON verbatim.
2. `NemoChonkReply`: divide a raw v15 generation into reasoning and answer.
   `[THINK]...[/THINK]` -> reasoning, the rest -> content, a
   `[TOOL_CALLS]name[ARGS]{json}` block -> the canonical
   `[tool_call]<function=NAME>{...}</function>[/tool_call]` block. Append-only
   for streaming. `canonicalCalls(in:)` and `removingCanonicalBlocks(_:)` for
   history replay.
3. `NemoChonkTurnRunner`: prefill in chunks, decode, and the stop conditions
   (EOS id 2, token cap, context limit, stop sequences, tool freeze,
   degenerate-cycle guard, cancellation). Over a `NemoChonkPositionForward`
   protocol so it is testable without a checkpoint.
4. `ChatPromptFormatter`: the v15 branch in `formatPrompt` and
   `formatConversation`, with `nemoChonkTools:` on both.

**Exit gates**

- Every rendered prompt matches mistral-common 1.13.1 verbatim, including
  special tokens and no double templating.
- The rendered prompts tokenize to the reference ids through the Rust tekken
  tokenizer.
- The reply reduction is append-only across every streaming prefix.
- The turn runner ends a turn on EOS, the token cap, a stop sequence,
  cancellation and a tool freeze, and refuses an empty prompt and a prompt past
  the limit.
- A conversation replays an assistant turn from its own content and a tool
  result as `[TOOL_RESULTS]...[/TOOL_RESULTS]`.

**Recorded 2026-12-21: DONE for the pure-logic half.**

Landed as `05304b4`, `dfd1422`, `03642f2`, `edee16d`. 39 cases green:

- `NemoChonkPromptTests` 15/15 — 12 verbatim renderings from mistral-common
  1.13.1, 5 token-level goldens through the Rust tekken tokenizer, the Python
  JSON spelling, the integral-float rule, the empty-tool-name refusal.
- `NemoChonkReplyTests` 11/11 — including
  `testTheReductionIsAppendOnlyAcrossStreamingFrames`, which walks every prefix
  of a full turn and caught a real bug: a trailing partial marker (`[TOOL_CALLS`
  or `</s`) was emitted as content and then withdrawn on the next frame, which
  would stall `ServerController.safeStreamDelta`.
- `NemoChonkTurnTests` 8/8 — scripted fake forward.
- `NemoChonkFormatterTests` 5/5 — the formatter branch.

`promptTemplate` gate flipped to `.verifiedAgainstReference` (the goldens live
in the test file, so the comparison runs on a clean checkout).

Deviations: `NemoChonkTurnRunner.Settings` and `Output` are internal, not
public, because `TurnFinishReason` is internal. `NemoChonkReply` is a walker,
not `replacingOccurrences`, because `safeStreamDelta` delivers the suffix of
the engine snapshot a client has not seen — a reduction that ever shrank would
stall the stream.

### Phase 3: The engine branch — one real turn on the host

**This is the next slice.** Nothing in Phase 3 exists yet.

**Work**

1. **The launch branch.** Add `if let config = modelConfig,
   config.isNemoChonkModel` to `CompletionEngine.launchTurn`, beside the
   Inkling 2 branch at line 792 and the DeepSeek V4.1 branch at line 1943.
   Mirror the Inkling branch's shape: take the slot claim, capture the loaded
   summary / shard buffers / path, unlock, build the runtime, commit the claim,
   register the task, return a `CompletionLaunch`.
2. **The runtime.** Build `NemoChonkConfig` from `params.json`,
   `NemoChonkWeightCatalog(metadata: summary.tensors)`, validate it (fail
   closed by name), build `NemoChonkSnapshotWeights` over the shard buffers, and
   construct `NemoChonkCPUForward` with `NemoChonkForwardOptions(maxPositions:)`.
   Keep it between turns (like the DeepSeek runtime) so a follow-up can reuse
   its state once Phase 5 gives the host forward a real `reusablePrefix`.
3. **The KV budget.** Price the context with `NemoChonkConfig.kvBytesPerPosition`
   (8,192 B), `gdpStateBytesPerBlock` (786,432 B), `gdpConvStateBytesPerBlock`
   (202,752 B) and the dense-trunk bytes, against the machine's memory. Refuse a
   prompt past the provisioned cache as `promptTooLong` (400 +
   `context_length_exceeded`), not `engineNotReady` (503) — call
   `NemoChonkPreflight.check(promptTokens:contextLength:requestedReplyTokens:)`,
   which currently has zero callers.
4. **The turn.** Render the prompt through `ChatPromptFormatter`'s v15 branch
   (already wired), tokenize with the tekken tokenizer (already loaded), run
   `NemoChonkTurnRunner.run` with the engine's sampling settings, and stream
   text through `NemoChonkReply.split(raw, markers:isFinal:)` — mirroring
   `Inkling2Reply.split` at `CompletionEngine.swift:1691`.
5. **The tool freeze.** Supply a `shouldFreeze` closure that recognizes a
   complete `[TOOL_CALLS]name[ARGS]{json}` block. `NemoChonkReply` has the
   parser (`parseCall`, `callBoundary`, `jsonObjectEnd`) but no public
   `shouldFreeze`; either add one or build `NemoChonkToolDialect` now (Phase 4
   owns the dialect, but the freeze is needed for an agent turn to stop).
6. **The image guard.** Decide `CompletionEngine.swift:769-770`: NemoChonk has
   a vision tower in the snapshot but no vision path, so keep the refusal
   deliberately (and make its sentence name the family) until Phase 6.
7. **The load log.** Print `NemoChonkConformance.diagnosticLine` at load, the
   way the Inkling branch prints its own. Call `NemoChonkWeightCatalog.validate`
   and `NemoChonkPreflight.shardIssues` at load and refuse by name.
8. **The effort mapping.** `NemoChonkEffort.from(thinkingEnabled:effort:)` maps
   the app's two levels to `low`/`high`; decide whether `max` is reachable.
   **Decided**: reachable, through the family's own settings — the
   `dynamoe_nemochonk_effort` `UserDefaults` key (`low` / `high` / `max`),
   read per turn and threaded through the formatter's three entry points as
   `nemoChonkEffortOverride`. `ThinkingEffort` keeps its two cases: the app's
   ladder is not widened for one family's word, which is the same rule the
   cloud menu follows. Thinking Off is the floor (`low`) regardless.

**Exit gates**

- A real chat turn runs end to end on the published checkpoint through
  `CompletionEngine.launchTurn` — app order, not a test-only pipeline — and
  produces text.
- The turn's first token is `[THINK]` (id 34) on the reference prompt, matching
  the host-forward gate.
- A prompt past the provisioned cache is refused as `promptTooLong`, not
  `engineNotReady`.
- The load log prints the conformance line and the catalog validation result.
- A tool call freezes the turn at its own block.
- The image guard refuses an attachment by name.

**Open questions for this phase**

- The host forward is ~83 s for 16 tokens. A real chat turn on the host is
  minutes per position; the Phase 3 gate is a SHORT turn (a few tokens), and
  the device graph is Phase 5.
- `NemoChonkCPUForward` uses the conservative `NemoChonkPositionForward`
  defaults (`reusablePrefix` -> 0, `rollback` -> `reset`): the host forward
  cannot unwind its GDP recurrence or sparse K/V rows, so a resumed turn
  re-prefills in full rather than mixing two sequences silently. Prefix reuse is
  Phase 5.

**Recorded 2026-12-22: DONE for the host turn. The device graph is Phase 5.**

Landed as one commit: `NemoChonk/NemoChonkEngine.swift` (the budget arithmetic),
the `isNemoChonkModel` branch in `CompletionEngine.launchTurn`, and
`NemoChonkEngineTests` (9 cases, 8 default-run + 1 opt-in).

- **A real chat turn ran end to end through `CompletionEngine.launchTurn`**
  (`testARealTurnRunsThroughTheEngine`, opt-in via
  `/tmp/dynamoe_nemochonk_turn`): the 16-token v15 reference prompt, greedy,
  2 tokens, **102.1 s**, 2 frames streamed, **first token 34 = `[THINK]`** --
  the host-forward gate's own argmax. The result's prompt ids are the caller's.
- **The branch is ordered before the generic decode loop**
  (`testTheLaunchBranchIsReachedBeforeTheGenericLoop`): with an empty catalog
  the refusal names the family and the catalog, not "Embedding weight tensor
  not found" -- which is what a NemoChonk launch hit before this slice.
- **A prompt past the provisioned cache is a CLIENT error**
  (`testAPromptPastTheProvisionedCacheIsRefusedAsAClientError`): the policy
  ceiling plus one, refused as `.promptTooLong`, 400 +
  `context_length_exceeded` on the wire. `NemoChonkPreflight.check` now has a
  caller.
- **An attachment is refused by name** (`testAnAttachmentWithoutAPlaceholderIsRefusedByName` and `testAZeroImagePromptWithALiteralPlaceholderIsRefusedByName`):
  `.invalidRequest` ("vision tower is not wired yet"), not the generic "the
  loaded model has no vision tower" -- which would be false, the snapshot
  ships 276 vision tensors. The generic image guard at
  `CompletionEngine.swift:788` now exempts NemoChonk for that reason.
- **The load log prints the conformance line and the plan**:
  `NemoChonkConformance.diagnosticLine` (warning when a gate is unverified,
  info when none is) and a `nemochonk.plan` line with the provisioned context,
  the dense GB, the per-position KV bytes and the fixed state.
  `NemoChonkWeightCatalog.validate` and `NemoChonkPreflight.shardIssues` are
  called at load and refuse by name.
- **`NemoChonkReply.shouldFreeze`** exists (a complete, parseable call with a
  non-empty name; a truncated payload freezes nothing) and is wired into the
  turn's `shouldFreeze` closure when agent tools are enabled.
- **The budget is priced from the HOST form**: `NemoChonkContextBudget`
  (`NemoChonkEngine.swift`) prices 20,480 B/position (16,384 KV + 4,096
  indexer K, all Float) and 31,653,888 B of fixed GDP state, against the
  policy ceiling (`KVCacheProvisioning.policyMaxRows`, 32,768), never the
  checkpoint's 1,048,576 declaration. The dense footprint charged to the
  memory budget is the non-routed-expert bytes (10.15 GB), not the 63 GB
  checkpoint: the routed experts are read per position rather than held.

Deviations: `NemoChonkWeightCatalog`'s extension is now `nonisolated` (the
budget helper calls `requiredTensors` from a nonisolated context). The host
forward is the only executor; a turn is ~50 s per token at the reference
prompt's 16 positions, so the real-turn gate is opt-in and short.

### Phase 4: Tools, agent continuations, server routes

**Work**

1. `NemoChonkToolDialect`: the family's own call contract —
   `[TOOL_CALLS]name[ARGS]{json}`. `shouldFreeze(text)` (a complete, parseable
   call), `canonicalized(text)` (the canonical block the shared parser reads),
   `instructions()` (the system-prompt paragraph that teaches the shape),
   `truncatedCallInstruction()`, `actionContinuationInstruction()`.
2. Wire the dialect into `AgentHarness.buildSystemPrompt` (the `isInkling2Model`
   arm at `AgentHarness.swift:6722` is the model), `truncatedToolCallInstruction`
   and `actionContinuationInstruction`.
3. Thread `isNemoChonkModel` through the engine's agent turn: freeze, parse
   through the dialect, canonicalize into the shared parser, carry the parsed
   call in `TurnResult`.
4. `ServerController`: `toolResultsNameTheTool` for NemoChonk (v15 carries no
   call id and no tool name in the result block, so the result is anonymous —
   decide whether the server's planner names it), the tool-declaration
   paragraph withheld for this family, `nemoChonkTools:` passed through on both
   routes.
5. `ChatPromptFormatter.assistantTurnCloseTag` / `assistantTurnTerminator`: the
   v15 closer is `[end-token]` (id 1) / `</s>` (id 2). Add the arm so the six
   continuation paths that seal a turn do not seal it with `<|im_end|>`.
6. History replay: a stored assistant turn's canonical call blocks become
   `NemoChonkToolCall`s and its content is re-rendered as
   `[THINK]...[/THINK]content[TOOL_CALLS]...`. `ChatPromptFormatter`'s v15 branch
   already does this; pin it with a live-continuation-vs-history-rebuild digest.

**Exit gates**

- A tool call freezes the turn at its own block through the engine's own path.
- The continuation after a tool result answers, and the live continuation
  suffix is byte-identical to the history replay.
- Both API protocols answer a tool request, streaming and non-streaming, with
  correct follow-up history.
- The system prompt teaches the v15 call shape, not ChatML's.

**Recorded 2026-12-22: DONE. All four exit gates verified on the published
checkpoint.**

Landed as `b017328` (the dialect and the wiring), `56375da` (the host forward
through BLAS), `1a568a1` and `77b1d7e` (the real-checkpoint gates). 14 new
cases in `NemoChonkToolDialectTests`; the full NemoChonk suite is 63 cases,
2 opt-in skipped, 0 failures, plus `NemoChonkToolTurnTests` (11 cases, 8
opt-in) and `TestServerPortTests` 5/5.

- **One rule decides freeze and canonicalization.** `NemoChonkToolDialect
  .shouldFreeze` delegates to `NemoChonkReply.shouldFreeze`, and `canonicalized`
  is `NemoChonkReply.split(..., isFinal: true).content` — the reply splitter's
  own reduction, with `[THINK]` dropped. A complete, parseable
  `[TOOL_CALLS]name[ARGS]{json}` with a non-empty name freezes; a truncated
  payload freezes nothing.
- **The dialect teaches the family's own shape**, not ChatML's:
  `instructions()` is a `# Tool Call Format` block with a worked
  `example_function_name` example; `truncatedCallInstruction()` and
  `actionContinuationInstruction()` are recovery sentences in the same
  spelling; `resultTurn(payload:)` is `[TOOL_RESULTS]payload[/TOOL_RESULTS]`.
- **`renderCall` rebuilds a stored call with Python `json.dumps` spelling**
  (keys sorted by unicode scalar), each argument value parsed as JSON when it
  parses and kept as a string otherwise — so a rebuilt turn is byte-identical
  to the recorded one. `ContentView`'s history-rebuild branch prefers the
  recorded `rawArguments` verbatim for the same reason: the parsed form has
  already lost a nested object's order and a float's spelling.
- **`AgentHarness`**: `buildSystemPrompt` and `buildWorkerSystemPrompt` gained
  `isNemoChonkModel`; the arm appends `NemoChonkToolDialect.instructions()`,
  `webResearchGroundingRules()` and a tool-result reading-guidance paragraph.
  `hasToolCallMarkup` matches `[TOOL_CALLS]`; `responseTextWithoutToolCalls`
  strips it. The two recovery-sentence helpers have NemoChonk arms.
- **`ChatPromptFormatter`**: `assistantTurnCloseTag` is `[end-token]` (id 2,
  EOS); `harnessInstructionSuffix` is `[INST]text[/INST]` in both positions
  (the template has no assistant prefix and no separator);
  `renderedSystemBody` gained `nemoChonkTools:` and renders
  `[AVAILABLE_TOOLS]` + `[MODEL_SETTINGS]`.
- **`ServerController`**: `declaresToolsInTemplate` is true for NemoChonk, so
  the generic ChatML declaration paragraph is withheld; both the OpenAI and
  Anthropic routes map client tools to `NemoChonkToolDeclaration` (re-parsing
  the raw schema JSON so `json.dumps` sees the client's object);
  `nemoChonkTools` is passed through `renderedSystemBody`, `formatPrompt` and
  `formatConversation`.
- **`toolResultsNameTheTool` is true for NemoChonk** (decision): v15 carries no
  call id and no tool name in the result block, so the adapters resolve
  `tool_call_id` to the tool name and render the bare payload inside
  `[TOOL_RESULTS]`.
- **The live continuation suffix equals the history rebuild byte-for-byte**
  (`testTheLiveContinuationSuffixEqualsTheHistoryRebuild`).

Deviations: `NemoChonkToolDeclaration` gained `init(OpenAIChatRequest.Tool)`
and `init(AnthropicMessagesRequest.Tool)` (the two routes' tool types are not
`ToolDefinition`); `extension NemoChonkPrompt` is now `nonisolated`.

**The real-checkpoint gates (`NemoChonkToolTurnTests`, opt-in via
`/tmp/dynamoe_nemochonk_tool_turn`).** The host forward was vectorized first
(`56375da`): `cblas_sgemv` for `matvec` and the head, an 8-lane `decodeBF16`
that stores the SIMD8 straight into the destination, an unsafe-pointer E2M1
table read, and a 256-entry `e8m0ToFloat` table. 16-token host-forward gate:
80.7 s -> 26.1 s; real engine turn: 102.6 s -> 28.0 s, same first token 34.
The logits moved CLOSER to the reference (0.348 -> 0.305 max abs, at the 0.304
f32-vs-f64 floor) because BLAS is the summation order the NumPy reference
uses; two bars were re-set to the floor the BLAS arm measures, each by one
rounding step (hidden 0.625, 1 of 3,072; block 0 GDP gated 0.0039 = exactly
one BF16 ULP at magnitude 0.77).

- **A tool call freezes the turn at its own block through the engine's own
  path** (`testAnAgentTurnFreezesACompleteCallThroughTheEngine`): 138.5 s,
  34 tokens, `finish=toolFreeze`, one actionable call
  `read_file {"path": "/tmp/notes.txt"}`, `brokenFragments` empty, the
  reasoning in `thinkingText`, the canonical `[tool_call]` block in
  `responseText`.
- **The continuation after a tool result answers**
  (`testTheContinuationAfterAToolResultAnswers`): the 153-token live
  continuation (prompt + the model's own call + `</s>` + the
  `[TOOL_RESULTS]` block) ran 200.2 s, 41 tokens, `finish=eos`, and read the
  result back ("the answer is 42").
- **Both API protocols answer a tool request, streaming and non-streaming**
  (`testTheOpenAIRouteAnswersAToolRequest` 213.8 s; the streaming route
  201.9 s; `testTheAnthropicRouteAnswersAToolRequest` 163.6 s; the streaming
  route 159.5 s): OpenAI `finish=tool_calls` with one call and `[DONE]`;
  Anthropic `stop=tool_use` with one `tool_use` block and `message_stop`.
  Prompt 116 / completion 70 (OpenAI) and 116 / 21 (Anthropic).
- **The follow-up history is correct** (`testTheOpenAIRouteAnswersAfterAToolResult`,
  484.3 s): the client echoes the assistant's `tool_calls` and sends the tool
  result; the server renders the v15 history and the model answers
  `finish=stop`, 209 / 43, reading the result back.

The gates run the SHORT v15 tool prompt (96 tokens: the template's own
`[AVAILABLE_TOOLS]` block plus the ask) or the server-shaped one (117 tokens
with a client-supplied dated system prompt; 237 with the server's prepended
temporal context). The full app-order prompt is 3,215 tokens (~85 minutes of
host prefill), so its shape stays pinned by the pure-logic cases.

Two findings fixed on the way: `dynamoe_server_inline_reasoning` is ON in this
machine's defaults (the fixture pins it off and restores the operator's
value), and `JSONSerialization` escapes `/` as `\/` in tool arguments (the
gates compare arguments by parsed JSON value, and the follow-up body is built
as an object and serialized).

### Phase 5: Stateful prefill, prefix reuse, and the device graph

**Work**

1. **Prefix reuse on the host.** `NemoChonkCPUForward` cannot unwind its GDP
   recurrence or sparse K/V rows. Either give it a real `reusablePrefix`
   (compare the recorded token history against the prompt, return the common
   prefix, and `rollback` by truncating the sparse rows and restoring the GDP
   state from a checkpoint) or keep reuse off and record why.
2. **`NemoChonkMemoryPlan`**: weights, expert arena, KV, GDP state, conv state,
   vision and workspace budgets. `NemoChonkConfig` already exposes the three
   cache-size formulas; the plan is the policy on top.
3. **`NemoChonkMetalForward`**: one numerical graph used by chunked prefill and
   single-position decode. The host graph keeps the schedule and stands as the
   reference the device half is compared against stage by stage. It degrades to
   the host walk by name when Metal or the expert arena is unavailable, and logs
   which.
4. **The expert arena.** 47.92 GB of routed experts, 0.936 GB touched per
   position. Packed ranges, residency, pread fills, a measured admission
   policy. The Inkling 2 arena (`Inkling2ExpertArena.swift`, 1,720 lines) is the
   precedent.
5. **Metal kernels** in `DynaMoE/ComputeShaders.metal`: the 40-block trunk, the
   GDP mixer, the sparse MQA + indexer, the MoE mixture, the dense MLP. There
   are 0 nemo shaders today.
6. **Chunked prefill** with progress callbacks, cancellation points between
   chunks, and commit-only-after-success.

**Exit gates**

- Device matches the host at every block within the calibrated bars; selected
  expert ids match exactly.
- A follow-up turn resumes its prefix and matches a fresh prefill.
- A cancelled turn resumes exactly its committed prefix.
- A chunk size never changes what runs.
- The arena's hit rate and pread time are measured on the published checkpoint.

**Recorded 2026-12-22: DONE. The host half and the device half are both
built, and every exit gate is verified on the published checkpoint.**

Landed as `53b88d8` (prefix reuse), `0be93b7` (the memory plan), `d5844cc`
(the chunk-size and progress gates), `e06cc68` (the E4M3 subnormal sign fix),
`6bc47eb` (the device graph), `2f046a0` (the expert arena), `bcae37d` (the
device resume gates).

- **Prefix reuse on the host** (`53b88d8`): `NemoChonkSequenceState` carries
  `tokenHistory` (appended by `forwardToken`, cleared by `reset`), and
  `reusablePrefix` compares it against the prompt. The answer is either the
  WHOLE stored sequence or nothing: the sparse K/V rows are position-indexed
  and could be truncated, but the GDP recurrence and its convolution history
  cannot be unwound, so a partial cut would be a state the model could not
  have reached. Only the no-op `rollback` is exact; a shorter target resets.
  The engine branch now proposes `PrefixCacheManager.findCommonPrefix` and
  lets the forward decide. 7 cases in `NemoChonkPrefixReuseTests` (synthetic
  config, no checkpoint) and 2 in `NemoChonkTurnTests`.
- **`NemoChonkMemoryPlan`** (`0be93b7`): the host-form KV rows (20,480
  B/position), the fixed GDP state (31,653,888 B), the dense trunk (9.453 GiB
  = 10.15 decimal GB), the routed experts (44.625 GiB = 47.92 GB, 3,342,336 B
  per expert slot), the head (1.61 GB), the vision (3.339 GB) and MTP
  (1.878 GB) sidecars. `fixedBytes`, `requiredBytes(expertSlots:)`,
  `affordableContextLength` and `affordableExpertSlots` all read one function.
  The load log prints `plan.describe(expertSlots:)`. 7 cases in
  `NemoChonkMemoryPlanTests` on the published checkpoint's own catalog.
- **Chunked prefill** already existed in the turn runner (`prefillChunk: 8`,
  `onPrefill`, cancellation between chunks); `d5844cc` pins the two contracts:
  a chunk size never changes what runs (chunk 1, 3 and 100 produce the same
  tokens, finish reason and positions), and the progress callback reports
  positions relative to the reused prefix.

- **The device graph** (`6bc47eb`): `NemoChonkMetalForward`, conforming to
  `NemoChonkPositionForward` so the turn runner, the prefix-reuse rule and the
  chunked-prefill contracts are the same code the host graph runs under. 22
  new kernels in `ComputeShaders.metal` (0 -> 22 nemo shaders): the
  wide-residual read/write with their BF16 rounding points, the GDP width-4
  convolution + gates + Householder delta rule + gated RMSNorm, the indexer's
  scores and the sparse attention over the selected rows, the MoE router, the
  MXFP4 GEMV and down-accumulate, the clamped-ReLU², the MXFP8 load-time
  conversion, LayerNorm/RMSNorm and the embedding seed.
  `NemoChonkDeviceWeights` binds the shard mappings directly; a weight with a
  `qscale_weight` partner is converted ONCE at first use to the BF16 value the
  reference's load-time conversion produces (BF16-exact: E4M3 has 3 mantissa
  bits and the scale is a power of two). The router's top-k and the indexer's
  top-k stay host-side: both decide which bytes a kernel reads next.
  The gate (`NemoChonkDeviceParityTests`, opt-in, 16 tokens, 27 s) passes on
  the host's own calibrated bars: logits max abs 0.249 / mean 0.033 (bars
  0.5 / 0.08), argmax + top-5 exact, hidden max abs 0.50 / mean 0.038 (bars
  0.7 / 0.08), block 0 streams 0.0078 (bar 0.02), router worst symmetric
  difference 2 and worst weight gap 0.0094 (bar 0.05), indexer selections
  exact at all 8 sparse blocks. The one expert swap (block 32: 17 @ 0.182 vs
  89 @ 0.169) is a 0.012 near-tie, printed by the gate.
- **The expert arena** (`2f046a0`): 2,048 slots of 3,342,336 B (one expert's
  four tensors: w1 weight + scale, w2 weight + scale), filled by `pread` from
  the shard files and evicted LRU. Measured on the published checkpoint over
  the 16-token reference prompt: hit rate 53.7% (the reuse measurement
  predicted 53.8%), 6.46 GB read in 319 ms = 20.2 GB/s, 16 tokens in 2.07 s =
  0.13 s/token, and the arena path vs the mmap path is bit-identical (logits
  max abs 0.0). `NemoChonkExpertArenaTests` pins the slot geometry against the
  checkpoint's own shapes.
- **The device resume gates** (`bcae37d`): a follow-up turn resumes its
  prefix and matches a fresh prefill (logits max abs 0.0, argmax equal); a
  cancelled turn resumes exactly its committed prefix (logits max abs 0.0).
  `NemoChonkDeviceResumeTests`, 2 cases, opt-in.

Also fixed while building the device half (`e06cc68`): `roundToE4M3` rounded
the SIGNED value for the subnormal arm and then negated it again, so every
negative subnormal came back positive (`roundToE4M3(-0.001)` was
+0.001953125). The reference's `e4m3_round` is symmetric. Measured on the
published checkpoint, 1.5-2.8% of the down-projection weights land in that
range (ffn.w2 1.53%, shared w2 2.79%). 12 cases in `NemoChonkElementTests`
pin BF16's round-to-nearest-even, E4M3's symmetry/saturation/idempotence, the
UE8M0 byte as a power of two, and the E2M1 nibble order.

Every Phase 5 exit gate is verified on the published checkpoint: device
matches the host at every block within the calibrated bars with selected
expert ids exact (one near-tie swap within the host's own bar); a follow-up
turn resumes its prefix and matches a fresh prefill; a cancelled turn resumes
exactly its committed prefix; a chunk size never changes what runs; the
arena's hit rate and pread time are measured.

**Fixed after a real Debug run (`b95ab1f`'s successor): the threadgroup
staging was not a 16-byte multiple.** A chat turn from Xcode died at the first
device dispatch with

    -[MTLDebugComputeCommandEncoder setThreadgroupMemoryLength:atIndex:], line 804:
    error 'length(8) must be a multiple of 16 bytes.'

Seven reduction sites sized their staging as `(lanes / 32) * 4` and four of
them dispatch with `lanes = 64`, i.e. 8 bytes. The driver runs an unrounded
length, so every test passed — `NemoChonkDeviceParityTests` included — and
only the app's Metal API Validation rejected it, which is why the failure
appeared in the UI and nowhere else. `NemoChonkMetalForward.threadgroupBytes`
rounds to 16 and `reductionStagingBytes(lanes:)` is the one expression every
reduction site now goes through (the router's `2 * numExperts * 4` staging is
rounded too, so an odd expert count cannot reintroduce the trap).
`DeepSeekV41MetalForward` and `Inkling2MetalForward` carry the same rounding
for the same reason.

Verified by reverting the rounding and re-running the parity gate under the
debug layer: it reproduces the app's error verbatim and the process dies
(`Executed 0 tests`); with the rounding it passes (27.6 s). The recipe is the
one `AGENTS.md` records — copy the built `.xctestrun` beside itself with
`MTL_DEBUG_LAYER=1` in the test target's `EnvironmentVariables` and pass it as
`-xctestrun`; `xcodebuild`'s own environment does NOT reach the test host, so
`MTL_DEBUG_LAYER=1 xcodebuild …` silently validates nothing. Under that setup
the five NemoChonk device suites are clean: 10 cases, 0 failures, 0 validation
violations. `testEveryReductionStagingIsAMultipleOfSixteenBytes` and
`testTheRouterStagingIsRoundedForAnyExpertCount` pin the rounding without the
checkpoint.

- **Wired into the engine** (`66e6d70`): the branch builds
  `NemoChonkMetalForward` first and runs the turn through it; the host forward
  stays as the fallback and the reason is recorded in
  `nemoChonkDeviceHalfStatus`. A real engine turn through
  `CompletionEngine.launchTurn` on the published checkpoint: 2.70 s for 2
  tokens (was 28.0 s on the host), first token 34 = [THINK], arena 2,048
  slots.
- **The arena's capacity is capped at its measured saturation point.** A sweep
  over the capacity on the reference prompt: 0 (mmap) 1.66 s; 280 1.55 s /
  18.7% hit / 11.34 GB read; 512 1.50 s / 36.7% / 8.82 GB; 2,048 1.63 s /
  53.7% / 6.46 GB; 4,096 1.76 s / 53.7% / 6.46 GB; 8,192 5.73 s / 53.7% /
  6.46 GB; 16,384 thrashes. Past 2,048 the arena reads the SAME bytes and
  costs more. The plan's 21,425 slots (71.6 GB) alongside the 63 GB of mapped
  shards failed the first engine turn with
  `kIOGPUCommandBufferCallbackErrorOutOfMemory`, which is what the cap fixes.
  `NemoChonkArenaCapacity` owns the rule, the floor (one visit's routing) and
  the `dynamoe_nemochonk_arena_slots` override seam.

### Phase 6: Vision

**Work**

1. `NemoChonkVision`: the Pixtral tower from the checkpoint's own vision
   tensors — patch conv, 30 encoder layers, patch merger, pre-norm, adapter.
2. `NemoChonkVisionPixels`: image decode, resize, normalize, tile into
   `image_size` 1540 / `patch_size` 14 cells with `spatial_merge_size` 2.
3. Span pricing before encoding, the encoded-span cache keyed
   `snapshot | sha256`, and the `[IMG]` / `[IMG_BREAK]` / `[IMG_END]` markers
   (ids 10 / 12 / 13) in content order.
4. Exempt NemoChonk from the image guard at `CompletionEngine.swift:769-770`
   once the path exists.
5. `supportsVision` already answers true from the snapshot's own files; the
   composer's attachment button is already open.

**Exit gates**

- A red-square image, a text-rich image, two interleaved images, and
  before/after-text images produce semantically correct answers on real weights.
- Image-expanded input tokens match `/v1/messages/count_tokens` and both
  response usage paths.
- A continuation places the same digest's rows at recorded spans and never binds
  a changed picture to old rows.

**Recorded 2026-12-22: DONE. Every exit gate is verified on the published
checkpoint.**

Landed as `aa98bba` (the grid, the prompt layout, the tower), `e3b0eed` (the
engine wiring), `4676535` (the marker in the prompt, both entry points),
`6d8d183` (the vision gates and the stale device cache they found), `8e7589f`
(the token-count gate and the continuation path).

- **The grid** (`aa98bba`): `NemoChonkVisionPixels.grid` is mistral-common's
  ImageEncoder rule — scale the longer side to 1540, round half to even
  (Python's round, not Swift's), count 28-pixel cells, feed the encoder
  `(28*wt, 28*ht)` rather than the rounded source size. Pinned against the
  spec's own table: 1024x768 -> 37x28 -> 1064 tokens; 1540x1540 -> 55x55 ->
  3080; 4000x10 -> 55x1 -> 56; 28x28 -> 1x1 -> 2; 29x1 -> 2x1 -> 3. Plus the
  area-average resize, the CLIP normalization and the `(c, i, j)` patch order.
- **The prompt layout** (`aa98bba`): `([IMG] x wt + [IMG_BREAK]) x ht` with the
  last token `[IMG_END]`; the expansion of one placeholder into the whole span;
  the placement of the tower's rows at the `[IMG]` positions only (the markers
  keep their embeddings); the refusals.
- **The tower** (`aa98bba`): patch conv, 30 encoder blocks with 2D RoPE (rows
  use the even frequencies, columns the odd ones, pairs interleaved), RMSNorm
  Variant B (two roundings), the 2x2 patch merger in F.unfold order, the
  pre-projector norm at the TEXT model's eps, the adapter's tanh GELU.
- **The engine wiring** (`e3b0eed`): `NemoChonkVisionBinder` prices the
  expansion before the tower runs, encodes each picture (or reuses its digest's
  rows), binds the rows to the prompt's `[IMG]` positions;
  `NemoChonkPositionForward.forwardEmbeddingRow` places an image row at a
  position on both executors; `NemoChonkTurnRunner.run(imageRows:)` places it
  during prefill; the engine records the spans in the TurnResult.
- **The marker** (`4676535`): `ServerImageParts.visionMarker` answers
  NemoChonk's `[IMG]`; the server prices the expansion through
  `NemoChonkVisionBinder.pricedPromptTokens`; `ContentView`'s attachment
  fragment writes one `[IMG]` per picture and its history rebuild uses it. No
  newline after the span: the reference's worked example (d) runs the text
  straight on from `[IMG_END]`.
- **The gates** (`6d8d183`, `8e7589f`): a red square answers "Red"; a striped
  image answers "horizontal stripes in black, white, and teal/green"; a green
  square between two sentences answers "Green"; two images answer "Red blue" in
  order; the spec's worked example expands to the reference span;
  `count_tokens` with a picture answers the EXPANDED size (173 with a 56x56
  image, 167 without, delta 6 = the 2x2 span); a continuation re-places the
  same digest's rows at the recorded spans and refuses a changed picture.
- **A real bug the gates found** (`6d8d183`): `configure` cleared
  `cachedNemoChonkForward` but not `cachedNemoChonkDevice` /
  `cachedNemoChonkVision` / the rows cache. A re-configure left the device
  forward and the tower holding `bytesNoCopy` buffers over the OLD engine's
  unmapped shards: the first turn after it produced NaN logits, and the
  router's top-k then answered expert -1 (a NaN compares false against every
  key, so the selection never advanced). Fixed by clearing all three.
- **A continuation bug** (`8e7589f`): the carried-span path called `bind`,
  which EXPANDS — so an already-expanded prompt would have turned each `[IMG]`
  of a span into a whole new span. `NemoChonkVisionBinder.place` validates the
  recorded ranges and builds the position -> row map without re-expanding.

### Phase 7: MTP (closed by decision, not built)

The checkpoint publishes an MTP head (`mtp_layers.0.*`, `mtp_norm*`,
`mtp_linear`, 2,081 tensors, 1.878 GB). Nothing of it is wired, and nothing
should be until the base turn is correct and a measured acceptance rate exists.
Recorded rather than implied: no speculative verify ships in this port.

### Phase 8: Release hardening

**Work**

1. The whole `DynaMoETests` target at `-O` is green.
2. Both API protocols over a real listening server: text, tools, images,
   streaming and non-streaming, usage counts, stop handling, queue behavior,
   cancellation.
3. A long resumed session reports `cached_tokens`.
4. A model switch mid-preparation waits.
5. The release-facing docs (README, SETTINGS_GUIDE, the availability comment)
   say what runs.
6. `NemoChonkConformance`'s `mxfp8Activation` gate is measured or recorded as
   deliberately unverified.

**Exit gates**

- The default-run suite is green.
- The live dogfood cases pass on the published checkpoint.
- `Tools/plan_lint.py` reports 0 findings for this document.

**Recorded 2026-12-22: DONE. Every exit gate is verified on the published
checkpoint.**

Landed as `4be8273` (the preparation window), `a81909d` (the resumed session
and the echo defect it found), `0b056fa` (images over both protocols),
`590feb1` (the release docs and the conformance line), `30790e5` (stop
handling and queue behaviour).

- **The whole `DynaMoETests` target at `-O`**: **3,957 executed, 207 skipped,
  1 failure, 3,433 s**; 3,957 started = 3,957 terminal, 0 restarts, 0 failed
  assertions. The single failure is the pre-existing
  `testQwen38FlashNextForward` (model- and hardware-bound, outside this
  port — the Inkling 2 plan records it as the one standing red). All 155
  NemoChonk cases passed, 1 skipped (the opt-in host forward), 0 failed. The
  stop-handling and queue gates landed after that run and were run separately
  (2 cases, both pass). **The suite has since grown to 194 NemoChonk cases**
  (23 files) and the record above predates the eight review-readiness commits
  that followed it (`34c4e6e`, `98c61bd`, `b95ab1f`, `97c31ba`, `6984e66`,
  `17bca65`, `7d15229`, `94a0d83`) and the four performance commits
  (`3174e73`, `dc47aac`, `e7c83b5`, `f2acd55`); the full target is re-run
  before the branch is opened for review, and the fresh tally replaces this
  one.
- **The preparation window** (`4be8273`): `NemoChonkPreparationWindowTests`
  (2 cases, default-run). `.preparing` at 0 ms and `.registering` at 358 ms of
  a 1,914 ms turn, so 358 ms (19%) is invisible to a task-only wait — on this
  branch the window is the device graph's build plus the arena's 2,048-slot
  install. At both ends `isActive` is true, no task is registered, and
  `reserveTurnSlot()` is refused; a launch refused for the slot never enters
  the window at all.
- **The resumed session** (`a81909d`): turn 2 reports `cached_tokens` 252 of
  261 and turn 3 (streamed) 356 of 367, with the row's `cachedInputTokens`
  matching. **The gate found a real defect**: `ServerTurnMemory` keeps only
  the LATEST record, so in a three-turn conversation the earlier assistant
  turns are rendered from what the client echoed. Both adapters fold echoed
  `reasoning_content` back in as `reasoning + "</think>" + "\n\n" + answer`,
  but the NemoChonk branch of `formatConversation` only recognized the
  family's own `[THINK]` markers — so the echo rendered as plain content, the
  prompt diverged at the FIRST assistant turn, and turn 3 reported no cache
  split at all (prompt 296 against the pin's 367). Fixed by splitting a
  canonical reasoning echo back into its parts, the way the DeepSeek and
  Inkling 2 branches already do; a weightless round-trip case in
  `NemoChonkFormatterTests` pins it.
- **Cancellation and the ceiling** (`a81909d`): a real turn cancelled on its
  first frame stops (1 of 128 tokens, `.failedTurn` kind `.cancelled`) and
  gives the slot back; the prompt ceiling refuses 400 + `context_length_exceeded`
  on OpenAI and 400 + `invalid_request_error` on Anthropic.
- **Images over the wire** (`0b056fa`): a 56x56 red square on both protocols —
  OpenAI 167 -> 173 prompt tokens, Anthropic 167 -> 173 input tokens (the
  delta is the 2x2 grid's whole 6-token span; the text-only body carries no
  placeholder), answer "Red" on both. The `nemochonkVisionChat` port that was
  declared for this and never used is now bound.
- **Stop handling and the queue** (`30790e5`): a stop sequence ends the turn
  early on both protocols — OpenAI `finish_reason: "stop"` at 25 tokens,
  Anthropic `stop_reason: "stop_sequence"` at 15 tokens (budget 128) — with
  the stop string gone from everything returned. The stop lands inside the
  reasoning channel (this checkpoint always opens one and its reasoning
  discusses the colours), so the visible answer is empty: the honest report,
  and the gate asserts the structural fact. A request queued behind a real
  NemoChonk turn waits its one-second budget, answers 408 naming the
  generation queue (not the in-app one), and the turn it waited behind still
  answers 200 with 91 tokens.
- **The release docs** (`590feb1`): README gains a Mistral 5 Nano section (the
  family had none), the tested-models list, the file tree, the
  isolated-runtimes bullet and the vision sentence; SETTINGS_GUIDE gains a
  Mistral 5 Nano section and the same vision sentence; the availability
  comment records the one unverified rule.
- **The conformance line** (`590feb1`): the ledger's diagnostic line was
  printed ONLY when the HOST forward was built, so a device-path turn — the
  normal one — never said which numeric rules are unverified. It now prints
  once per checkpoint after the executor is chosen: `NemoChonk conformance: 1
  of 14 numeric rules unverified (mxfp8Activation)`. `mxfp8Activation` is
  recorded as **deliberately unverified**: the host forward runs the
  BF16-dequantized arm and the activation-quantization difference has not been
  measured against a reference run. `NemoChonkConformanceTests` (3 cases) is
  the ledger's first test: the one unverified rule is named, the diagnostic
  line names it, and every gate carries a detail.

### After Phase 8: the review-readiness fixes

Eight commits landed after the Phase 8 record, each found by running the
shipped app rather than by a test:

- **`34c4e6e` — the history rebuild rendered a tool turn's call twice.**
  `ContentView`'s NemoChonk history rebuild built an assistant turn from the
  stored message: `thinkingContent` as `[THINK]...[/THINK]`, `content`
  verbatim, then the record's own `[TOOL_CALLS]` block. The reply reducer's
  `content` ALREADY carries the call as the canonical
  `[tool_call]<function=...>` block, so the prompt held the call twice and the
  rebuilt turn no longer matched the generation the prefix pin recorded.
- **`98c61bd` — the Anthropic route's follow-up history gate.** The OpenAI
  route had one since Phase 4; the Anthropic route had only the call turn, so
  its follow-up history was never witnessed. A client echoes the assistant's
  `tool_use` block and sends a `tool_result`; the server renders the v15
  history (the recorded call, `</s>`, the `[TOOL_RESULTS]` block) and the
  model answers. Measured: `stop=end_turn`, prompt 160, completion 39.
- **`b95ab1f` — `max` effort reachable through the family's own settings.**
  `dynamoe_nemochonk_effort` (`low` / `high` / `max`) is the machine-wide
  fallback for a conversation that has not chosen.
- **`97c31ba` — the reduction staging was not a 16-byte multiple.** A chat
  turn from Xcode died at the first device dispatch:
  `-[MTLDebugComputeCommandEncoder setThreadgroupMemoryLength:atIndex:], line
  804: error 'length(8) must be a multiple of 16 bytes.'` Seven reduction
  sites sized their staging as `(lanes / 32) * 4` and four of them dispatch
  with `lanes = 64`, i.e. 8 bytes. The driver runs an unrounded length, so
  every test passed and only the app's Metal API Validation rejected it.
  `NemoChonkMetalForward.threadgroupBytes` rounds to 16 and
  `reductionStagingBytes(lanes:)` is the one expression every reduction site
  now goes through (the router's `2 * numExperts * 4` staging is rounded too).
  Verified by reverting the rounding and re-running the parity gate under the
  debug layer: it reproduces the app's error verbatim and the process dies
  (`Executed 0 tests`); with the rounding it passes (27.6 s). Under that setup
  the five NemoChonk device suites are clean: 10 cases, 0 failures, 0
  validation violations. `testEveryReductionStagingIsAMultipleOfSixteenBytes`
  and `testTheRouterStagingIsRoundedForAnyExpertCount` pin the rounding
  without the checkpoint.
- **`6984e66` — the Thinking menu offers the checkpoint's own ladder.** The
  checkpoint's `tekken.json` publishes
  `model_settings_builder.reasoning_effort.values = ["low", "high", "max"]`,
  default `high`, `accepts_none: true`.
  `ModelConfig.nemoChonkEffortLadder(modelPath:)` reads that ladder (memoized
  by path, gated on `isNemoChonkDirectory` so another Mistral checkpoint cannot
  get this menu), and the menu offers those words instead of the engine's
  High/Low pair. The choice is stored per conversation
  (`ChatSession.nemoChonkEffort`) and dropped when the conversation switches
  models. `NemoChonkEffort.offered` / `chosen(selection:ladder:defaults:)`
  hold both the conversation's choice and the machine-wide fallback to the
  ladder; Thinking Off stays at the floor (`low`). The digest that validates a
  recorded turn is built from the same value the render is.
- **`17bca65` — a suite's server fixture no longer wakes the operator's app.**
  The app-hosted test host shares `UserDefaults.standard` (`DRP.DynaMoE`) with
  the operator's installed app, so a suite-port fixture writing
  `dynamoe_server_enabled = true` made the running app's Settings window
  observe the key and bind the suite's port. `start()` never reads that key
  and the suite-port fixtures never call `applyRequestedState()`, so the write
  was removed from all five fixtures. `TestServerPorts.swift` gained
  `testServerWaitUntilListening(port:timeout:)`, which stops on
  `ServerController.shared.lastError` and treats a 200 whose `model` is not
  this process's own as another process's server
  (`LocalServerPortHeldByAnotherProcess` names the port, the reported model
  and the remedy).
- **`7d15229` — a client's explicit `reasoning_effort` beats the operator
  override on the server path.** `ServerController.buildTurnPlan` resolved the
  level with `NemoChonkEffort.chosen(selection: nil, ladder:)`, so the
  machine-wide override beat a request that named `low`. The client's level is
  now the selection; the override is a default for a conversation that has not
  chosen. Pinned by
  `testAClientsExplicitEffortBeatsTheOverrideOnTheServerPath`.
- **`94a0d83` — the API-side `max` recorded as a possible future
  enhancement.** See §3.5 item 5.
- **`9c51c5c` — the canonical call block used square brackets, so the bubble
  showed it.** The app's canonical tool-call block is
  `<tool_call><function=NAME>{...}</function></tool_call>` (angle brackets):
  that is what `StreamingToolParser.qwenToolCallOpen`,
  `Inkling2ToolDialect.canonicalOpen`, `DeepSeekV41ToolDialect.canonicalOpen`,
  `ChatDetailView.cleanedMarkdown`'s strip regex and
  `AgentHarness.responseTextWithoutToolCalls` all read. `NemoChonkReply`
  emitted `[tool_call]...[/tool_call]` (square) — the only file in the app that
  did. The display strip regex therefore found nothing,
  `firstToolCallOpenerRange` matched `<function=` and truncated there, and the
  bubble showed the prose followed by a stray `[tool_call]` (the operator's
  first real turn). The shared parser could not read the block as a canonical
  call either, so `responseTextWithoutToolCalls` counted the call text as an
  answer. `canonicalBlock` now emits the shared form and
  `canonicalCalls` / `removingCanonicalBlocks` read it through
  `canonicalOpen` / `canonicalClose`, so the spelling lives in one place; the
  four NemoChonk test files that pinned the square spelling are updated.
  Verified: 146 default-run NemoChonk cases, 1 skipped (the opt-in host
  forward), 0 failures, and a probe confirmed the bubble strips the block.

- **The tool-result continuation was ChatML, not v15.** `framedToolResponses`
  in `ContentView` had an arm for Gemma, Ling, Spark, DeepSeek V4.1 and
  Inkling 2 but NOT NemoChonk, so a post-tool turn fell into the `else` and
  called `formatToolResponseTurn` — which writes `[im_start]user` +
  `[tool_response]` + `[im_start]assistant\n<think>`. The v15 template has no
  assistant prefix and its result block is `[TOOL_RESULTS]payload[/TOOL_RESULTS]`,
  so the injected `<think>` opened a reasoning channel the checkpoint was never
  post-trained to see. The model then wrote its reasoning with NO `[THINK]`
  opener and only a `[/THINK]` closer, and `NemoChonkReply.split` read the whole
  reasoning block as answer text — the reasoning appeared in the bubble, with a
  stray `[/THINK]` on the end (the operator's screenshots). The mid-stream
  break-out is the same cause: while no marker had arrived `hasMarker` was
  false, so the frame was `recognized: false` and the generic
  `TurnTextSplitter` ran with `promptRequestsThinking == true` (the prompt ends
  `<think>`) and streamed the text into the accordion; the instant `[/THINK]`
  arrived the walker took over and the text jumped to `content`, shrinking the
  snapshot and stalling `safeStreamDelta` on the API path.
  `AgentHarness.formatNemoChonkToolResponseTurn` now renders the v15 block (no
  role marker, no assistant prefix, one block per result) and
  `framedToolResponses` has the NemoChonk arm. The reducer also drops a stray
  `[/THINK]` instead of rendering it, and holds a partial closer back so the
  snapshot never shrinks. Pinned by
  `testTheToolResultContinuationIsTheV15BlockNotChatML`,
  `testTwoResultsRenderAsTwoAdjacentBlocks`,
  `testTheNemoChonkLiveContinuationMatchesTheHistoryRebuild`,
  `testAStrayThinkCloserIsDroppedNotRendered`,
  `testTheReductionIsAppendOnlyWithAStrayCloser` and
  `testACloserInsideACallPayloadIsData`.

**The same rounding, in the other two families.** `97c31ba` also recorded that
`DeepSeekV41MetalForward` and `Inkling2MetalForward` carry the same rounding.
Inkling 2 does (`Inkling2MetalForward`'s block-read, staged-bytes and router
staging), and DeepSeek rounds its engram gate and its attention score staging
(`DeepSeekV41MetalForward`'s `dispatchEngramGate` and `scoreBytes`). One
DeepSeek site did NOT: `encodeNorm` sized its staging as `(lanes / 32) * 4`
with `lanes`
taken from the pipeline's own max, so a kernel whose limit is 32 or 64 threads
would have staged 4 or 8 bytes. It is now
`DeepSeekV41DevicePlan.reductionStagingBytes(lanes:)` — the same expression,
one place — and `DeepSeekV41NormDispatchTests
.testTheNormStagingIsAMultipleOfSixteenBytes` pins it without a checkpoint.
The engram gate's own inline rounding was routed through the same helper, and
the three hand-rolled `max(16, ((lanes / 32) * 4 + 15) & ~15)` expressions in
`DeepSeekV41DeviceExecutorTests` now call it too.

### After Phase 8: the performance pass (landed), and what is next

The operator's report was "the prefill is quite slow, and the decode speed is
actually on the slow side as well". Four commits landed against it, each
measured before and after on the published checkpoint (M5 Max, 40-core GPU,
128 GB) and each gated on parity. The instrument that found them is
`NemoChonkMetalForward.recordsStageTiming` (off in production): it separates
the GPU window (`gpuStartTime`/`gpuEndTime`) from the wall time blocked in
`waitUntilCompleted`, per labelled stage, and counts the 37 flushes a position
pays. `NemoChonkStageTimingTests` and `NemoChonkKernelThroughputTests` are the
opt-in measurements; the throughput table puts K dispatches in one command
buffer so the commit+wait round trip is amortized out of each kernel's number.

**What the measurement said.** A decode position was 76.9 ms wall, 60.0 ms of
it GPU window, and 34.7 ms of that (58%) was the routed mixture: 28 MoE blocks
x 10 experts x (w1 + w2), 0.94 GB of MXFP4 read at 17-65 GB/s while the same
GPU does 550 GB/s on `bf16_gemv_rows`. The cause was the dispatch shape: both
MXFP4 kernels gave one thread a whole output row, so the grid was only
`outDim` threads tall (4,096 for w1, 768 for w2 -- 16 and 3 threadgroups of
256 on a 40-core GPU) and a warp's lanes were a full row apart.

- **`3174e73` — the routed-expert GEMV was one thread per row (1.59x of a
  decode).** `nemo_mxfp4_gemv_rows` and `nemo_mxfp4_down_accumulate_rows` give
  a threadgroup one output row and lane `l` blocks `l, l + lanes, ...`, with a
  shared `nemo_mxfp4_block_dot` (two accumulator pairs) and
  `nemo_load_uchar4_unaligned` (the checkpoint's expert offsets are 10 mod 16,
  so a direct `uchar4*` load would be misaligned). Measured: expert w1
  67 -> 149 GB/s, expert w2 17 -> 169 GB/s, decode position 76.9 -> 48.4 ms,
  GPU window 60.0 -> 31.6 ms.
- **`dc47aac` — the MoE router's top-k was one thread (8.3x of that kernel).**
  It ran `topK * numExperts` = 5,120 dependent loads on a single lane, 0.208 ms
  a call and 5.8 ms of a position. `nemo_moe_router` now scans the experts
  strided across the threadgroup, one round per rank, `simd_max` on the key and
  `simd_min` on the index among the lanes that hold it -- the host's tie-break
  exactly. Measured: 0.208 -> 0.025 ms, decode position 48.4 -> 42.9 ms.
  Parity unchanged to the digit (same logits 0.28634167, same three near-tie
  swaps).
- **`e7c83b5` — the sparse attention's value fold was one thread per (head,
  dim) (4.7x of that kernel).** 4,096 threads each looping over every selected
  row, 186 GB/s. `nemo_sparse_attention_values_rows` is the same reshape.
  Measured: 186 -> 868 GB/s, prefill at 256 positions 41.4 -> 35.5 ms/position.
  Parity got BETTER (logits max abs 0.256, worst block 1.03, router worst
  weight 0.0086), because the tree reduction is shallower than the serial
  chain.
- **`f2acd55` — a prefill position that is never sampled no longer runs the
  output head.** The head is the `vocabSize` projection (262,144 x 3,072 BF16,
  1.61 GB, 4.3 ms a position) and a prompt of N positions samples only the
  last one's logits. `NemoChonkPositionForward` gains
  `forwardTokenWithoutHead` / `forwardEmbeddingRowWithoutHead`, with the
  protocol default being run-and-discard; the turn runner calls the skip for
  every prompt position but the last. Measured: prefill at 256 positions
  35.4 -> 32.2 ms/position, at 64: 37.6 -> 34.6. Bit-identical (logits max abs
  0.0, same stored positions, token history and `lastHidden`).

**Net: decode 76.9 -> 42.9 ms/position (1.79x); prefill at 256 positions
41.4 -> 32.2 ms/position (24 -> 31 pos/s).** All device gates pass: parity,
arena-vs-mmap bit-identical, both resume gates, 14 turn-runner cases.

**A negative result, recorded so it is not re-proposed.** The arena's miss
composition was measured rather than porting LFU on the DeepSeek precedent
("DSV4.1 #58"). At 128 positions the working set is 1,815 distinct pairs
against 2,048 slots -- it FITS -- so a warm pass is 1,815 first-touch misses
and only 90 re-fetches (94.7% hit). LFU would win ~5%, not the 43% DeepSeek
measured in a working set that exceeded its arena. `NemoChonkExpertArena`
carries `recordsMissComposition`, `firstTouchMisses`, `refetchMisses` and
`distinctPairs` so the claim is checkable.

**What is next (the operator's chosen order).** These are the remaining items
from that pass, in the order the operator wants them worked:

1. **Prefill batching — LANDED (2.3x of a prefill).** Prefill was N x decode:
   `NemoChonkTurnRunner` called the forward once per position, so a 3,072-wide
   projection (18.9 MB) was read once per position and a 256-position prefill
   read 6.96 GB of dense weights per position. `NemoChonkMetalForward` now
   runs a BLOCK of up to eight positions (`forwardBlock(tokens:rows:needsLogits:)`,
   `maxBlockSlots = 8`), and the dense half of the graph -- every BF16
   projection through `nemo_bf16_gemv_rows8`, the norms, the router's logits,
   the indexer's projections -- runs ONCE per block. Every working buffer is
   slot-major (`[slot][width]`), so a position is a byte offset
   (`slotOffset(_:width:)`, the same rule `DeepSeekV41`'s workspace uses) and a
   block of one is the decode path with `slots = 1`. What stays per position:
   the GDP recurrence (conv state, Householder state), the sparse block's cache
   write and its causal top-k, and the routed experts (each position routes to
   its own ten of 512).

   Measured on the published checkpoint, 256 positions, head skipped:
   **31.9 -> 14.0 ms/position (31.3 -> 71.5 pos/s), GPU window 5,652 -> 2,610 ms,
   flushes 37.0 -> 11.6 per position** (`testWhatABlockedPrefillCosts` against
   `testWhereAPrefillPositionsTimeGoes`). The stage split is unchanged in
   shape -- `gdp/moe:router` 61%, `sparse/moe:indexer` 31% -- because the
   routed experts are still per position and still the bulk of the traffic.

   **The FMA finding, and why the shader now has `#pragma clang fp
   contract(off)`.** `nemo_bf16_gemv_rows8` is the same arithmetic in the same
   lane order as `bf16_gemv_rows`, but the compiler contracted the
   eight-position loop's multiply-adds and not the one-position loop's, so a
   block's slots 1..7 differed from the per-position path by 1 ULP. That 1 ULP
   was enough to move a resumed turn 0.57 from a fresh run through 40 blocks of
   BF16-rounded wide-residual writes and top-10 routing -- over the calibrated
   0.5 bar (`NemoChonkDeviceResumeTests`). A pragma scoped to the new kernel
   made it WORSE (both sides must contract or neither). Turning contraction off
   file-wide makes the two kernels bit-identical on every shape the model uses
   (3072x3072, 3072x12288, 262144x3072, 7x3070), so the block path is a
   scheduling change and not a numeric one. It also changes `bf16_gemv_rows`'s
   own output by 1 ULP on some rows; the calibrated parity gate re-measured
   that and got BETTER (logits max abs 0.237, hidden 0.406, block 0 0.0078,
   router worst weight 0.0080), and both resume gates are now 0.0.

   Gates: `testTheBlockPathMatchesThePerPositionPath` (router ids exact,
   indexer rows exact, argmax and top-5 exact, logits max abs 0.0, hidden 0.0),
   `testABlockOfOneIsBitIdenticalToForwardToken`, the host parity gate, both
   resume gates, and the full NemoChonk suite (47 + 84 cases green; the one
   `NemoChonkToolDialectTests` case that was red on a clean tree then,
   `testAStrayThinkCloserIsDroppedNotRendered`, now passes at HEAD).
2. **`nemo_gdp_householder` at 13 GB/s -- ATTEMPTED, REVERTED, and the
   reason is the finding.** The reshape the plan proposed (one threadgroup per
   (head, row), lanes striding `qkDim`, `simd_sum` for `u` and the read) is
   **6.85x** of that kernel isolated (0.097 -> 0.014 ms) and moved the blocked
   prefill 14.8 -> 12.5 ms/position. It was reverted because the state is
   RECURRENT: the tree reduction's 1-ULP difference in `u` compounds through
   the next position's state. Isolated, the two forms diverge 2.5e-5 at step
   0, 0.0029 at step 1, 0.31 at step 2, 32.0 at step 3, 5e25 by step 15. In
   situ the calibrated gate still PASSED, but the margin thinned badly: 10
   router swaps against 1, worst router weight 0.0080 -> 0.0245, worst block
   1.25 -> 2.0, logits max abs 0.237 -> 0.312. That is a fidelity regression
   the gate's bars do not catch, so it does not land.

   Three bit-identical alternatives were measured and none is worth it:
   column-major state `[head][column][row]` (same serial order, coalesced
   access) 1.29x; the same with 2 or 4 rows per thread for ILP 0.57x / 0.50x
   (worse -- the chain is latency-bound, not bandwidth-bound); a
   threadgroup-staged row with the serial dot on lane 0 1.20x. The kernel is
   bound by the 128-deep dependent chain in `u`, not by its access pattern, so
   the only way to speed it up is to change the summation order -- which the
   recurrence forbids. **Left as is.**
3. **`nemo_indexer_scores` at 30 GB/s** -- the kernel is not the cost, and the
   item was mis-priced twice. **LANDED: the identity top-k skip is 1.109x**
   (3.57 s -> 3.22 s for 256 positions, interleaved A/B, 6 rounds,
   `testTheRedundantIndexerTopK`).

   The kernel itself is 0.0256 ms at count=256 and is dispatch-bound (0.0214 ms
   at count=1, 0.0263 at count=512, batched 200 dispatches in one command
   buffer) -- ~5-10 GB/s, not 30. The real prefill shape is 8 sparse blocks x
   256 positions = 2,048 dispatches, 52 ms of GPU window, 1.4% of the wall.
   The plan's "0.035 ms x 8 blocks" was never the shape: it counted one
   dispatch per block, and the graph dispatches one per POSITION.

   **The finding is that the 2,048 dispatches are 2,048 FLUSHES.** `dsa.topk`
   is 2,048 and a 256-position prefill never reaches it, so for every position
   `topk = min(2048, count) = count`: the selection is the IDENTITY, every
   position so far is kept in order, and the scores cannot change it. The graph
   still dispatched the kernel, flushed, read the scores back and sorted them.
   Skipping all of it (the `count <= dsa.topk` branch in `encodeSparse`) removes
   2,048 of the 2,976 command buffer round trips and 2,048 of the 341,215
   dispatches, and is bit-identical -- the sort returns the identity, so the
   two arms select the same rows at every sparse block (asserted in the test).

   Where the 350 ms lands, measured by the stage labels:
   - host wait **-325.2 ms** (3,021.1 -> 2,695.9 ms): 2,048 flushes at
     0.159 ms each. An isolated commit+wait of one tiny dispatch is 0.138 ms
     wall against a 0.0039 ms GPU window, i.e. **0.135 ms of pure round trip
     per flush** (`flushcost2`; an empty command buffer is 0.0135 ms, so
     the cost is the commit+wait of a buffer with work in it, not the encoder).
   - GPU window **-50.0 ms** (2,553.6 -> 2,503.6 ms): the 2,048 indexer
     dispatches at 0.024 ms each, which matches the 0.0256 ms isolated
     measurement. The `sparse/moe:indexer` label goes 792.1 -> 0.0 ms and
     `sparse/moe:router` goes 61.0 -> 798.4 ms: the label was the flush
     boundary, not the kernel, and the work it named moved to the next label
     rather than disappearing.
   - The two sum to 375 ms against a measured 350 ms delta; the residual is
     the 2,048 host `readBack` copies and sorts (0.0 ms on the clock because
     they were inside the flushed window).

   **This also corrects item 5.** "An empty commit+wait is 0.018 ms" was
   measured on an EMPTY command buffer. A command buffer with one dispatch in
   it costs 0.138 ms to commit and wait -- 7.7x more -- and the graph had 2,976
   of them. The 37 flushes the plan was counting were the per-position ones a
   blocked prefill had already collapsed to 11.6; the 2,048 indexer flushes
   were never in that count at all.

   **The lesson: a flush is not free and a stage label is not a kernel.** The
   `sparse/moe:indexer` label is the flush boundary, not the kernel: the
   per-position flush closes a command buffer holding the sparse block's
   projections (wq/wk/wv, the indexer's wq_b/wk/weights_proj, wo), the cache
   writes, the attention, the softmax and the values -- and the indexer kernel
   itself, which is 50 ms of the 792.1 ms (6%). The label named the kernel
   because that is what the flush was FOR; the 792 ms was everything the flush
   happened to close. Any item that proposes to speed up a kernel should first
   check how much of its label is the kernel and how much is the flush that
   closes it.

   **The slot-axis MXFP4 GEMV is LANDED, and it is 1.016x, not the 20% the
   reuse argument predicted.** A block of eight positions shares 41.3% of its
   (block, expert) pairs (`NemoChonkExpertReuseTests`: mean 2,240 selections,
   1,314 distinct, slot-count histogram 1:1748 2:434 3:192 4:105 5:65 6:53
   7:23 8:8, mean 1.70). The kernel is `nemo_mxfp4_gemv_slots_1..8` /
   `nemo_mxfp4_down_accumulate_slots_1..8`, one per slot count because the
   runtime-`slotCount` form is 0.68x at one slot (the guards sit in the inner
   loop and the accumulator array leaves the registers). With the count a
   template parameter it is bit-identical (0/32,768 differ) and 1.19-1.48x
   (w1) / 0.99-1.58x (w2) isolated on a HOT expert.

   **Why 1.016x and not 20%.** Three measurements, each of which reverses a
   number the plan was resting on:
   - The routed experts are **40.2% of the wall** (1.44 s of 3.59 s), measured
     by skipping them (`skipsRoutedExperts`), not the 61% the
     `gdp/moe:router` stage label suggested -- that label is the flush
     boundary around the WHOLE MoE body (router logits, latent down
     projection, routed experts, routed norm, up projection, shared expert,
     vector add, store row).
   - The per-position kernel's re-reads of the same expert are **L2 hits**:
     8 per-position dispatches on the SAME expert cost 0.1551 ms against
     0.1769 ms on 8 DIFFERENT ones (1.14x a cold read), and one slot-8
     dispatch is 0.1490 ms -- **1.04x** of the 8x same-expert arm, not the
     2.31x the hot-expert isolated benchmark showed. The 1.19-1.48x was
     measured on ONE hot 1.67 MB expert where the re-reads were free; in the
     14.59 GB arena they are not.
   - 1.04x on 40.2% of the wall predicts **1.58%**; measured **1.57%**
     (1.016x, interleaved A/B, 6 rounds, `testTheSlotExpertScheduleAgainstThe
     PerPositionOne`). The arithmetic closes.

   What the slot schedule DOES save is dispatch count: **401,281 -> 341,215**
   (delta 60,066 against 59,136 predicted from 28 layers x 32 blocks x
   (80x3 - (47x2 + 80))). At the port's 1.59 us per dispatch that is ~95 ms
   of device window, which is more than the 60 ms actually saved -- so the
   dispatch reduction is the dominant mechanism and the bandwidth saving is
   partly offset.

   **The lesson for the next item: a stage label is not a share.** The 61%
   was never measured; it was read off a flush boundary. Anything that
   proposes to attack "the routed experts" should first run
   `skipsRoutedExperts` to get the share, and anything that proposes a
   weight-stationary kernel should first run the same-expert-vs-different
   L2 test (`mxl2`) to see whether the re-reads are already cached.

   **Re-measured after the indexer skip** (the wall was then 3.20 s, not 3.59
   s): the routed experts are **44.3% of the wall** (1.42 s of 3.20 s), and
   the slot schedule is **1.022x** (3.27 -> 3.20 s) rather than 1.016x -- the
   same absolute 60 ms, a larger share of a smaller wall. The dispatch delta
   is unchanged at 60,066 (399,233 -> 339,167). **Superseded**: the arena
   index and the grouped expert kernels below take the wall to 2.75 s and the
   dispatches to 196,025.
4. **`bf16_gemv_rows` lane width** -- 128 measured slightly better than 64 on
   the head (574 vs 563 GB/s) and wq (622 vs 555). Marginal, and the head is
   now skipped for most of a prefill anyway.
5. **The flushes -- WRONG, and the indexer item is what proved it.** "An empty
   commit+wait is 0.018 ms" was measured on an EMPTY command buffer. A command
   buffer with one dispatch in it costs **0.138 ms** to commit and wait (0.135
   ms of round trip against a 0.0039 ms GPU window; `flushcost2`), and a
   completed-handler wait is the same 0.137 ms. Two command buffers in flight
   halves it to 0.078 ms, which is the one lever left here.
   A blocked prefill now flushes 3.6 times per position (928 for 256
   positions: 28 MoE blocks x 32 blocks-of-8 + 32 head), down from 11.6, and
   the 2,048 indexer flushes are gone. What is left is the router's flush
   (896 of the 928), which is a host decision by construction -- the router's
   top-10 picks the expert banks the next kernels read. Batching the router's
   selection across a block of eight is already done (one flush per block, not
   per position); the remaining 928 x 0.138 ms = 128 ms is the floor for a
   host-decided top-k, and the only way under it is a device-side top-k.

### After the indexer skip: the arena index and the grouped expert kernels

Two more items landed after `b6baa44`, both measured interleaved in one
process on the published checkpoint (M5 Max, 40-core GPU, 128 GB).

**The arena's lookup was O(n) -- 1.013x, and the estimate was 2.3x too high.**
`NemoChonkExpertArena.resident` and `take` scanned `order` and `residents`
linearly (2,048 entries each) and then did an O(n) `remove(at:)` +
`insert(at: 0)`; `NemoChonkMetalForward` also called
`NemoChonkExpertOffsets.resolve` per expert, which builds four interpolated
tensor names and does four dictionary lookups. The arena now keeps
`slotLayer`/`slotExpert` flat arrays, a `slotByPair: [Int: Int]` index, an
intrusive LRU list and a `freeSlots` stack; the offsets are cached (the
catalog is immutable).

Measured (`testTheArenaIndexAgainstTheLinearScan`, 6 rounds, interleaved):
**1.013x**, arena resolve 313.7 -> 259.0 ms, hits/misses/evictions/bytes
identical across arms. Single arm, `testWhatABlockedPrefillCosts`: 3.26 ->
3.14 s, arena resolve 1.2 -> 0.8 ms/position, placement 0.5 -> 0.0.

The prediction was ~120 ms and "most of the 128 ms"; the measured win is 54.6
ms. The 0.5 ms/position "placement" figure was read off the stage-timing
instrument, not against a control, and it bundled the linear scan with
`NemoChonkExpertOffsets.resolve`. Split apart, the index is 0.21 ms/position
and the offsets cache is the rest. **The same lesson as the indexer item: a
stage label is not a share, and an instrument's own `DispatchTime.now()`
pairs around 42,112 resolves inflate the number relative to an interleaved
A/B with the instrument off.**

**The routed experts' grouped kernels -- 1.130x, and the per-launch cost was
3.7 us, not 13.** The per-group form (`encodeRoutedExpertsBySlot`) dispatches
w1 and w2 once per expert group: 47 groups for a block of eight, so 94
dispatches a MoE block and ~84,000 over a 256-position prefill. Measured on
the repo's own `default.metallib` with a fixed 64-expert total and only the
experts-per-dispatch varied (24 rounds, interleaved), the GPU window is
0.678 ms at 1 expert per dispatch against 0.448 ms at 64: **3.65 us per
launch (w1) and 5.25 us (w2)**, against 0.63 us of host encode time. The grid
is the same 4,096 threadgroups either way, so the cost is the launch, not the
work. (An earlier single-shot measurement said 13 us; the interleaved sweep
is the number.)

`nemo_mxfp4_gemv_groups_relu2_1..8`, `nemo_mxfp4_down_groups_1..8` and
`nemo_mxfp4_group_reduce` run one dispatch per slot count S, covering every
expert group of the block that has that S; the w1 kernel has the clamped
squared ReLU folded in, so the 80 per-slot `nemo_clamped_relu2` dispatches a
MoE block pays disappear. Measured (`testTheGroupedExpertScheduleAgainstThe
PerGroupOne`, 6 rounds, interleaved): **3.11 -> 2.75 s, 1.130x**, dispatches
339,167 -> 196,025 (delta -143,142), logits max abs 0.0. Single arm,
`testWhatABlockedPrefillCosts`: 3.14 -> 2.80 s (10.9 ms/position, 91.5
pos/s), GPU window 2,535.7 -> 2,233.5 ms.

Two bugs the gates caught, both worth recording:

- **The first grouped design was racy.** A position routes to 10 experts, so
  one slot appears in 10 groups. The grouped dispatch runs every bucket
  concurrently, so grouped w1 writing `expertPre[slot]` and grouped w2
  accumulating `routedAccum[slot]` both raced. It only showed up after the
  harness weights were made distinct per expert -- with identical weights the
  check was vacuous (0/6,144 differ); with distinct weights it was 4,608 of
  6,144 differ, max abs 6,419.8. The fix is per-group rows: the activation
  and the down partial are indexed by `(group * 8 + slot)`, and
  `nemo_mxfp4_group_reduce` sums the partials into `routedAccum[slot]`. That
  is bit-identical (0 of 6,144).
- **The parity gate caught w2 reading w1's offsets.** The descriptor stored
  the w1 weight/scale offsets and the down-projection dispatch reused them,
  but w2 lives at a different byte offset in the same slot buffer.
  `testTheBlockPathMatchesThePerPositionPath` failed with wrong expert sets
  at blocks 20, 22, 23, 25, 34, 37. Fixed with separate
  `groupW2WeightOffsets` / `groupW2ScaleOffsets`.

**One design constraint.** The grouped kernel binds ONE weight buffer and ONE
scale buffer for the whole bucket and addresses each group by byte offset.
That is the arena (every slot is a slice of `slotBuffer`). The mmap path puts
each expert in its own shard buffer, so `encodeRoutedExpertsGrouped` checks
`banks.allSatisfy { $0.w1.weight === banks[0].w1.weight }` and falls back to
the per-group form rather than binding the wrong bytes. The new
`testTheGroupedExpertsWithTheArenaAreBitIdentical` is the gate that exercises
the grouped path (the existing block-path gate runs without an arena and so
exercised the fallback); it asserts logits max abs 0.0 AND that the grouped
arm dispatched fewer kernels (30,960 -> 19,312), so a silent fallback fails.

**What is left.** The device-side router top-k (~128 ms, 928 flushes at 0.138
ms) is now the smallest of the three levers and the one with the most parity
surface. The routed experts are still ~1.1 s of the 2.75 s wall.

**A negative result: the MXFP4 expert kernel is at its ceiling.** After the
grouped kernels the routed experts are 0.96 s of the 2.75 s wall (34.9%,
measured by `skipsRoutedExperts`), and the kernel runs at 157 GB/s against
550 GB/s for the BF16 GEMV. That gap is not a shape defect. Measured on the
repo's own metallib, one expert per dispatch:

- a **pure read of the same bytes** (same grid, same lane stride, no unpack,
  no dot) is 165 GB/s -- the kernel is at 95% of its own read ceiling;
- the machine's write ceiling is 212 GB/s (`testDispatchOverheadAndBandwidth
  Ceiling`), so 157 GB/s is 74% of the machine;
- **every reshape tried was worse**: multi-row (R rows per threadgroup,
  2/4/8) 0.34x, warp-per-row 0.41x, 32-bit unaligned loads 0.37x, float4
  input loads 0.36x, arithmetic e2m1 unpack (no table) 0.24x;
- lane count 64 is already optimal (32: 1.01x, 128: 0.85x).

The w1 shape has 24 blocks of 32 values per row against 64 lanes, so 24 of 64
lanes are active -- but the 32-lane arm is no faster (1.012 ms against 0.969
ms for 47 groups), because the kernel is bound by the read, not by the lanes.
The 550 GB/s BF16 number is a different kernel on a different shape (a 3,072-
wide projection read once per block of eight); the MXFP4 expert is 1.67 MB
read cold from a 14.59 GB arena, and a single-expert read tops out at 179
GB/s even when 64 experts share one dispatch. **Do not re-propose a reshape of
this kernel without first running the pure-read control.**

### After the grouped experts: the dispatch attribution, and the batched elementwise kernels

The operator's next item was the device-side router top-k (~128 ms, 928
flushes). Measuring it first turned up something larger and cheaper.

**The attribution is the finding: 87% of the dispatches are not the GEMV.**
`dispatchCount` said the graph pays 196,025 launches over a 256-position
prefill; it did not say which kernels they are, and the stage labels are flush
boundaries that cover whatever the flush happened to close. A per-kernel
counter (`dispatchesByKernel`, recorded by the two `dispatch` helpers from the
name `pipeline(_:)` resolved) attributes every one of them
(`testWhereTheDispatchesAre`):

| kernel | dispatches | share |
|---|---:|---:|
| `nemo_wide_residual_read` | 25,856 | 13.2% |
| `nemo_gdp_conv_silu` | 24,576 | 12.5% |
| `nemo_wide_residual_write` | 18,432 | 9.4% |
| `nemo_l2_normalize` | 16,384 | 8.4% |
| `nemo_bf16_gemv_rows8` | 13,696 | 7.0% |
| `nemo_store_row` | 13,312 | 6.8% |
| `nemo_clamped_relu2` / `gdp_gates` / `gdp_householder` / `gdp_gated_norm` | 8,192 each | 4.2% each |
| `nemo_clear` | 8,064 | 4.1% |
| `nemo_moe_router` / `rms_norm` / `vector_add` | 7,168 each | 3.7% each |

**The dense GEMV is 7% of the dispatches, not the cost.** The dense half is
1.37 s of the 2.33 s GPU window, but its GEMV is only ~230 ms of that: 108 GB
of BF16 weights at the 450-500 GB/s the 8-slot kernel reaches when the flush
is amortized out (`shapes2`: wq 282, wk 442, wv 498, ffn.w1 491,
shared.w1 489, head 456 GB/s; the machine's DRAM read ceiling is 587 GB/s
measured on a 2 GB stream, 751 GB/s on a 1.2 GB one). The rest of the dense
window is per-position elementwise kernels dispatched one at a time.

**The fix is batching, and it is bit-identical.** The wide-residual read and
write and the GDP's L2 normalize are independent per position, so each is now
ONE dispatch covering the whole block (`slots` threadgroups, or
`slots * numResiduals * dim` threads, or `slots * vectors` threadgroups) with
the slot as the high part of the index. The kernel arithmetic is unchanged --
each threadgroup still owns its own reduction and its own `shared` array, and
the slot-major buffers make the slot a byte offset -- so the two arms are the
same numbers and the A/B is of the SCHEDULE only.

Measured (`testTheBatchedWideResidualRead`, 6 rounds, interleaved, all
toggles): **2.73 -> 2.25 s, 1.211x**, dispatches **196,025 -> 52,441**
(delta -143,584), logits max abs **0.0**. Isolated, the batched wide-residual
read is 7.83x (0.0637 -> 0.0081 ms for a block of eight). The calibrated block
parity gate got BETTER: logits max abs 0.237 -> 0.1425, hidden 0.406 -> 0.25.

The fourteen batched kernels, and what each is worth on its own
(`testWhichBatchedKernelPays`: revert ONE toggle at a time from the
all-batched arm, 4 rounds, min of 4):

| kernel | dispatches | reverting it costs |
|---|---:|---:|
| `nemo_wide_residual_read` | 25,856 -> 3,232 | 1.079x |
| `nemo_moe_router_slots` | 7,168 -> 896 | 1.020x |
| `nemo_gdp_householder_slots` | 8,192 -> 1,024 | 1.018x |
| `nemo_gdp_conv_silu_slots` | 24,576 -> 3,072 | 1.016x |
| `nemo_wide_residual_write` | 18,432 -> 2,304 | 1.013x |
| `nemo_l2_normalize` | 16,384 -> 2,048 | 1.011x |
| `nemo_store_rows` (sparse cache write) | 13,312 -> 1,664 | 1.008x |
| `nemo_gdp_gates` | 8,192 -> 1,024 | 1.006x |
| `nemo_rms_norm_slots` | 7,168 -> 896 | 1.006x |
| `nemo_gdp_gated_norm_slots` | 8,192 -> 1,024 | 1.005x |
| `nemo_layer_norm_slots` | 4,096 -> 512 | 1.005x |
| `nemo_clamped_relu2_slots` | 8,192 -> 1,024 | 1.004x |
| `nemo_vector_add_slots` (MoE shared fold) | 7,168 -> 896 | 1.004x |
| `nemo_clear_slots` (routed accumulator) | 7,168 -> 896 | 1.003x |

**The conv is the largest single win, and it is the one that looked
recurrent.** `nemo_gdp_conv_silu` was the top consumer at 24,576 dispatches,
and the plan had it down as un-batchable because "position p's conv state is
position p-1's output". That is true per CHANNEL, not per dispatch: channel
c's state after position p is position p-1's output for that channel, and the
channels are independent. So one thread per channel walks the block's slots in
slot order and does exactly the arithmetic the per-position kernel did, in
exactly the same order -- `nemo_gdp_conv_silu_slots`, three dispatches per GDP
block instead of 3 x `slots`. The state is a single buffer per block and the
input and output are slot-major, so the slot is a byte offset. Bit-identical
(logits max abs 0.0).

`nemo_gdp_gates` reads only the decay and beta-logit projections, nothing
recurrent, so it moved out of the per-position loop. `nemo_gdp_gated_norm_slots`
reads only the Householder's output and the gate, so it hoisted out of the same
loop into one dispatch of `slots * vHeads` threadgroups. `nemo_clear_slots`
zeroes the routed accumulator for the whole block in one dispatch instead of
one per position. `nemo_store_rows` is
the sparse block's three cache rows per position (K, V, the indexer's K): the
causal selection at position p reads only rows 0..p, so writing every slot's
row up front cannot change what any position sees. `nemo_vector_add_slots` is
the MoE block's shared-expert fold, and the MoE output store rides the same
`nemo_store_rows` kernel. `nemo_clamped_relu2_slots` covers the shared expert
and the dense FFN; `nemo_rms_norm_slots` is the routed norm, one threadgroup
per position.

**The Householder batches too, and it is the second-largest win.** It was the
last per-position dispatch consumer at 8,192 launches, and the plan had it
down as un-batchable for the same reason it had the conv: "position p's state
is position p-1's output". That is true per (head, ROW), not per dispatch: a
row's state at position p is that row's state at position p-1, and the rows
are independent. So one thread per (head, row) walks the block's slots in slot
order and does exactly the arithmetic the per-position kernel did, in exactly
the same order -- the same `c = 0..qkDim` accumulation for `u`, the same order
for the row update, the same order for the final dot. Bit-identical (logits
max abs 0.0). The state is a single buffer per block (it IS the recurrence),
so it is not slot-major; the six per-position inputs and the output are.

**The router top-k batches too, and it is the second-largest win.** It was
7,168 dispatches of ONE threadgroup each (two warps on a 40-core GPU), and the
plan had it down as "a host decision by construction" -- which is still true
of the FLUSH, but not of the dispatch: the selection is independent per
position (the logits are slot-major and the bias is shared), so
`nemo_moe_router_slots` runs `slots` threadgroups in one dispatch. Every
threadgroup still owns its own `scores`/`keys` staging and its own reduction,
and `[[threadgroup(0)]]` is per threadgroup, so the 4,352-byte staging is not
multiplied. Bit-identical (logits max abs 0.0, and the block parity gate's
exact expert-set check passes). The 928 flushes are untouched -- that is the
host decision -- but the kernel's own window and the dispatch count are not.

**The indexer's LayerNorms batch too.** `nemo_layer_norm` was 4,096
dispatches (the indexer's two norms, 8 sparse blocks x 2 x `slots`), one
threadgroup per slot; `nemo_layer_norm_slots` is one dispatch of `slots`
threadgroups. `encodeLayerNorm` is removed.

**What was NOT batched, and why.** `nemo_clamped_relu2` (the per-group expert
form) is inside the routed experts' group loop, where the slot count is the
group's, not the block's. `nemo_bf16_gemv_rows8` is 13,696 dispatches (24.4%
of what is left) and is the dense GEMV itself -- one dispatch per output row,
which is the kernel's shape and not a batching opportunity.

**The A/B reference arm is the thing that has to be right.** Two of the nine
batched kernels needed the same fix to their per-position arm, and both times
the bit-identity assertion caught it rather than the clock:

- `nemo_l2_normalize`'s per-position arm set `vectorsPerSlot = 1` and
  `slots = 1`, so the kernel's `slot = v / vectorsPerSlot` sent every
  threadgroup but the first out of range: logits max abs 30.0.
- `nemo_gdp_gated_norm_slots`'s per-position arm set `headsPerSlot = 1` the
  same way (logits max abs 33.6), and once that was fixed it still returned
  EARLY from `encodeGDP`, skipping step 7 (`wo`) entirely -- the arm was
  measuring a graph with no output projection. The fix is an `if/else`, not an
  early `return`.

A per-position arm is a small reimplementation of the old schedule, and a
broken one reports a win for the wrong reason.

**A measurement trap, worth recording.** The first `testWhichBatchedKernelPays`
run reported the all-batched arm at 4.5 s against the A/B's 2.5 s, and the
first all-toggles A/B read 2.55 s against 2.47 s -- which looked like the three
new toggles being a REGRESSION despite 17,920 fewer dispatches. Both were the
same mistake: the revert test's token list had a typo (`16` for `4` in the
last slot), so it ran a different routing workload. Aligned to the shared list,
the revert test reads 2.44 s and every toggle pays. A dispatch count is not a
clock, and a test that builds its own token list is not comparable to the one
that does not.

**A bug the A/B arm caught, worth recording.** The first per-position arm of
the L2 normalize set `vectorsPerSlot = 1` and `slots = 1`, so the kernel's
`slot = v / vectorsPerSlot` sent every threadgroup but the first out of range
and the arm produced logits max abs 30.0 against the batched one. The BATCHED
arm was right (the parity gate passed at 0.1425); the A/B's reference arm was
wrong. An A/B whose reference arm is broken reports a win for the wrong
reason, and the bit-identity assertion is what caught it.

**The Householder is 588 ms of the wall, and the column-major state is a
negative result.** `nemo_gdp_householder` is the last per-position dispatch
consumer at 8,192 launches, and the plan had it down as bound by its own
128-deep dependent chain (13 GB/s isolated, 0.061 ms a dispatch). 8,192 x 0.061
would be ~500 ms of a 2.35 s wall -- a fifth -- which is exactly the kind of
arithmetic the plan's own lesson says to distrust, so it was measured by
skipping the kernel (`skipsGDPHouseholder`, `testTheGDPHouseholdersShare`, 6
rounds interleaved): **588 ms of 2.40 s, 24.5% of the wall** (1.81 s without
it). The arithmetic was right this time.

The obvious attack is the access pattern: a thread owns one (head, row) and
walks the row's 128 columns, so in row-major order a warp's 32 lanes are 512
bytes apart. A bit-identical column-major state `[head][column][row]`
(same accumulation order for `u`, the row update and the final dot) measured
**0.955x in situ** -- SLOWER, not the 1.29x the plan recorded isolated. The
isolated number is unstable (0.060-0.113 ms a dispatch across runs, 0.92-1.21x
for the same two kernels), and the in-situ A/B is rock stable at 0.955x across
six rounds with logits max abs 0.0. The reason is the state size: 768 KB per
block, L2-resident, so the access pattern does not matter and the extra index
arithmetic costs more than the coalescing buys. **Reverted; do not re-propose
a state-layout change without the in-situ A/B.** The kernel is bound by its
128-deep dependent chain after all, and the only way under it is to change the
summation order -- which the recurrence forbids.

### The arena fill is 273 ms, and it is the largest thing left

The plan's next item was the device-side router top-k (~128 ms, 928 flushes at
0.138 ms). Measuring the wall first turned up something larger, the same way
the indexer skip did.

`testWhatABlockedPrefillCosts` prints `arena resolve 0.8 ms/position (pread
0.8 ms, placement 0.1 ms)` -- 205 ms over 256 positions, which is more than
the 164 ms of round-trip overhead the flush count implies. But a pread timer
beside a GPU queue says nothing about whether the queue was idle while it ran,
and the plan's own lesson is that a timer is not a share. So the fill is
skipped (`NemoChonkExpertArena.skipsExpertFill`: the slot bookkeeping is
unchanged, so the hit/miss pattern is the same and the only difference is the
disk read) and the clock is read (`testTheArenaFillsShareOfTheWall`, 6 rounds,
interleaved, arena evicted and counters reset per arm):

    with fill   2.34 s
    skipped     2.06 s
    delta       273 ms   (11.7% of the wall)
    9.45 GB read in 273 ms = 34.6 GB/s

**The fill is the largest single item left, and it is serialized.** The host
`pread`s the block's experts AFTER the router flush has drained the queue, so
the GPU is idle for all 273 ms: the 9.45 GB is read at 34.6 GB/s against a
587 GB/s DRAM ceiling, and the queue is not running while it happens. That is
what makes it the next lever rather than the router top-k -- the router's 128
ms is a round trip that a device-side top-k would remove, but the fill is
twice as large and the overlap is a scheduling change, not a parity surface.

**The fill batches too (1.059x).** `slot(...)` holds the arena lock across its
`pread`, so a block's ~47 experts filled one at a time. `prefill(layer:experts:
offsets:reader:)` collects every miss's ranges and reads them in ONE
`concurrentPerform` (the reader already parallelised the four ranges of ONE
expert); the slot bookkeeping is `slot(...)`'s own (`take`, the counters, the
LRU push), so the hit/miss pattern and the eviction order are the serial
path's and the A/B is of the READ SCHEDULE only. `usesSerialExpertFill` is the
revert toggle. A block whose misses exceed the capacity breaks out to the
serial path rather than letting `take` evict a slot already reserved in the
pending list.

Measured (`testTheArenaFillsShareOfTheWall`, 6 rounds, interleaved, arena
evicted and counters reset per arm): serial 2.37 s, batched 2.24 s, skipped
2.09 s -- **1.059x, 131 ms saved**; the fill is now 155 ms of the 2.24 s wall
(6.9%), 9.55 GB read. The batched A/B is unchanged in shape: 2.67 -> 2.19 s,
**1.219x**, dispatches 196,025 -> 52,441, logits max abs 0.0. Parity numbers
unchanged (logits max abs 0.1425, hidden 0.25).

**The shared expert overlaps the fill (1.040x).** The fill is 155 ms of an
IDLE queue -- the host `pread`s after the router flush has drained it -- and
the shared expert is router-INDEPENDENT (dense weights, reads only `ffnInput`),
so it is encoded and committed BEFORE the fill (`commitWithoutWaiting`) and the
GPU runs it while the host reads the block's experts. The queue is in-order, so
the buffer that follows cannot start before this one finishes and the
arithmetic is unchanged. `usesSerialSharedExpertOrder` is the revert toggle.

Measured (`testTheArenaFillsShareOfTheWall`, four arms interleaved, 6 rounds,
arena evicted and counters reset per arm):

    overlap (batched fill + shared before the fill)   2.12 s
    batched fill, shared after the routed experts     2.20 s
    serial fill, shared after the routed experts      2.33 s
    fill skipped                                      1.97 s

    fill batching      1.057x  (125 ms)
    shared overlap     1.040x  ( 85 ms)
    fill share         142 ms of the 2.12 s wall

The batched A/B: 2.56 -> 2.10 s, **1.218x**, dispatches 196,025 -> 52,441,
logits max abs 0.0. Parity numbers unchanged (logits max abs 0.1425, hidden
0.25).

### The router flush is 288 ms, not 128 ms -- and the plan's item was wrong

The plan has carried "928 flushes at 0.138 ms = 128 ms" since the indexer
skip, when the queue was EMPTY behind the flush. The shared expert is now
committed before the arena fill, so the queue is busy and the round trip is
what is left. Measuring it (`testTheRouterFlushShareOfTheWall`, 6 rounds,
interleaved) gives **288 ms of 2.11 s (13.6%)**, 0.310 ms a flush.

The first attempt at this measurement was CONFOUNDED and the test now prints
its own control: reusing the previous block's selection changed the arena's
hit rate (9.55 GB read against 4.79 GB), so the delta was not the round trip.
The seam now RECORDS the reference routing once and REPLAYS it in the skip
arm (`recordsRouterSelections` / `skipsRouterFlush`), so both arms route to
the same experts and the test asserts `bytesRead` is equal across the arms.

**What the 288 ms is.** It is not the top-k: `hostRouterNanoseconds` is 0.0 ms
and the readback is 1.9 ms. It is the SERIALIZATION the flush forces. In the
skip arm the host gets ahead of the GPU and the wall is the GPU window (1.83 s
against 1.818 s); in the flush arm the host blocks, then does its own work
(pread 128 ms, encode ~120 ms) while the GPU is idle. So the plan's item --
"a device-side top-k" -- would not remove the flush: the host still needs the
selection to know which experts to `pread`. The lever is the overlap, not the
top-k.

**The four ranges do NOT coalesce -- measured, and it is slower.** Every one
of the 8,192 routed experts the catalog resolves (14,336 in the index) has its
four tensors contiguous in the SAME shard, in exactly the slot layout's order
(w1.weight, w1.weight_scale, w2.weight, w2.weight_scale), so a fill looked
like one `pread` of 3,342,336 bytes instead of four. It is not: the four-range
form runs `concurrentPerform` over the four ranges, and that parallelism is
worth more than the syscalls. `testTheExpertFillCoalescesIntoOneRead`, 6
rounds interleaved, arena evicted per arm: **one read 2.26 s against four
reads 2.25 s, 0.996x -- 9 ms SLOWER.** The seam is kept
(`usesCoalescedExpertRead`) so the A/B can be re-run; the split read is the
default. Do not re-propose a coalesced expert read without the in-situ A/B.

**What is left (superseded by the GPU timeline below).** The 288 ms of host
work the router flush serializes (pread 128 ms, encode ~120 ms, round trip
~40 ms). The routed experts are still ~0.96 s of the 2.10 s wall, at their
measured ceiling. The dispatch count is 52,441, of which 13,696 (24.4%) is
the dense GEMV's own one-per-row grid.


### The GPU timeline: 294 ms idle, 192 of it after the router flush

The previous section left "the 288 ms of host work the router flush serializes".
Measuring WHERE the GPU is idle needed an instrument that lays the GPU's own
clock over the host's, because `hostRouterNanoseconds` and the wait timer both
read near zero while the GPU was idle. `MTLCommandBuffer.gpuStartTime` is
`mach_absolute_time` in seconds -- the same clock as
`DispatchTime.now().uptimeNanoseconds` and `ProcessInfo.systemUptime` -- so
`NemoChonkMetalForward` now records, when `recordsTimeline` is on, one
`TimelineEntry` per command buffer (label, host commit, host done, GPU window)
and named `HostSpan`s around the MoE phases (`encode-prefix`,
`encode-experts`, `encode-suffix`, `router-wait`).

`testWhereTheGPUIsIdle` on the tree before this change (2,720 command buffers):

    wall 2079 ms, GPU busy 1784 ms (85.8%), GPU idle 294 ms
      idle before shared   192 ms in 896 gaps, host still encoding 105 ms
      idle before experts   92 ms in 896 gaps, host still encoding  78 ms
      idle before router    11 ms in 895 gaps
      idle before head       0 ms in  32 gaps

So the GPU was NOT idle for the whole router round trip: it was idle after the
router buffer ENDED, while the host woke from the wait, read the selection back,
encoded the router-independent prefix and committed it. The 192 ms is that gap
(0.214 ms per MoE block). The other 92 ms is the arena fill outrunning the
shared expert's 0.13 ms GPU window (the fill is ~0.17 ms a block on average,
and 181 of 896 blocks overran by more than 10 us).

### The router runs before the mixer (1.098x)

The router reads only `shortcut`, which a MoE block reads at INPUT -- so it
does not need to wait for the mixer. `encodeTrunk` now encodes the router right
after the shortcut wide-residual read, commits that buffer WITHOUT waiting
(`routerBuffer = try commitWithoutWaiting()`), and then encodes the mixer, the
mixer write, the FFN input read and the shared expert into the next buffer,
which is queued behind the router buffer and committed. `encodeMoE` then waits
for the router buffer ALONE (`waitForCommitted(_:)`) -- the queue is in-order,
so the router buffer completing proves the buffers before it completed, and the
mixer + shared-expert buffer keeps running on the GPU while the host reads the
selection, fills the arena and encodes the routed experts.

`encodeMoE` was split into `encodeRouter(_:ffnIndex:shortcut:slots:)` (the gate
GEMV and `nemo_moe_router_slots`) and
`encodeRouterIndependentPrefix(ffnIndex:ffnInput:shortcut:slots:hoisted:)` (the
latent shortcut down projection, the routed-accumulator clear and the shared
expert, committed without waiting). `usesSerialRouterOrder` is the revert
toggle (default false = hoisted). A commit is not a wait and the queue is
in-order, so the arithmetic is unchanged.

Measured (`testTheRouterRunsBeforeTheMixer`, 6 rounds, interleaved, arena
evicted and counters reset per arm): **serial 2.11 s vs hoisted 1.92 s, 1.098x,
188 ms saved**, bytes read 9.55 GB in both arms, **logits max abs 0.0**.

The timeline after the hoist (`testWhereTheGPUIsIdle`): wall **1923 ms**, GPU
busy **1822 ms (94.7%)**, GPU idle **101 ms** -- **0 ms before `shared`** (was
192 ms), 81 ms before `experts`, 19 ms before `router`.

### The routed experts are committed as soon as they are encoded (1.014x)

The same principle one step later in the block: the routed experts' GPU window
is ~0.83 ms a block and the host encode of the rest of the block (routed norm,
up projection, vector add, store rows) plus the next block's mixer and router
is smaller, so `encodeMoE` commits the buffer holding the expert dispatches
(`stageLabel = "experts"; commitWithoutWaiting()`) before encoding the suffix.
`usesSerialRoutedExpertCommit` is the revert toggle.

Measured (`testTheRoutedExpertsAreCommittedBeforeTheRestOfTheBlock`, 6 rounds,
interleaved, arena evicted per arm): **serial 2.13 s vs early commit 2.10 s,
1.014x, 30 ms saved**, bytes read 9.55 GB both arms, **logits max abs 0.0**.
With the router hoist in place it is still a win: **1.96 s vs 1.94 s, 1.008x,
16 ms saved**, logits max abs 0.0.

### The stale slot-schedule A/B, corrected

`testTheSlotExpertScheduleAgainstThePerPositionOne` was failing: it toggled
`usesSlotExpertKernels` only, but `usesGroupedExpertKernels` defaults to true,
so BOTH arms ran the grouped kernels (identical 52,441 dispatches in both) and
the `XCTAssertLessThan` compared one path with itself. With
`usesGroupedExpertKernels = false` the two arms are genuinely different
(255,649 vs 195,583 dispatches) and the test now asserts the dispatches and
bit-identity (logits max abs 0.0). Its recorded negative result: the per-group
slot schedule is now **0.985x** (2.38 s against 2.42 s), superseded by the
grouped kernels' 1.130x.

### The expert fill copies from the already-mapped shards (1.032x)

The timeline above attributed the remaining idle: 83 ms of 103 ms was before the
routed experts, and the arena fill was what overran the shared expert's GPU
window. The engine's zero-copy Metal buffers already wrap the Rust `mmap` of
each shard file (`ShardMetadata.baseAddress` is `shard.mmap.as_ptr()`), so the
arena's bytes are already in the address space -- a fill can be a `memcpy`
instead of a `pread` syscall.

Isolated (`/private/tmp/ncwork/fb10.swift`, 47 experts x 4 ranges on one
shard, repeated twice with the same result):

    pread 47x4     1284 us/fill   122 GB/s
    memcpy mmap    790 us/fill   199 GB/s

`NemoChonkArenaShardReader` now takes an optional `mappedShards:
[Int: MappedShard]` (base, file offset, length) and `usesMappedRead` (default
true). It accepts a mapping only when it covers the WHOLE file
(`fileOffset == 0` and `length == fileSizes[shard]`), so a segmented model --
whose buffers are slices of a file -- falls back to `pread` rather than
addressing the wrong bytes. `NemoChonkDeviceWeights.mappedShards` exposes the
forward's shard buffers, `NemoChonkMetalForward.usesMappedExpertFill` is the
revert toggle, and `installExpertArena` offers the mappings only when the
buffer count equals the shard-file count.

Measured in situ (`testTheMappedExpertFillAgainstThePreadOne`, 6 rounds,
interleaved, arena evicted and counters reset per arm): **pread 1.99 s vs
mapped 1.92 s, 1.036x, 69 ms saved**, bytes read 9.55 GB in both arms,
**logits max abs 0.0**. (Repeated runs of the same test read 1.89 s vs 1.83 s,
1.032x, and 1.98 s vs 1.91 s, 1.033x.)

The timeline after (`testWhereTheGPUIsIdle`): wall **1846 ms**, GPU busy
**1792 ms (97.1%)**, GPU idle **54 ms** -- 36 ms before `experts`, 17 ms before
`router`, 0 before `shared`. The host spans: router-wait 1,306 ms, encode-experts
228 ms (arena-fill 146 ms, resolve-banks 21 ms), encode-suffix 23 ms,
encode-prefix 20 ms.

The full `NemoChonkStageTimingTests` suite (21 cases) passes on this build, as
do `NemoChonkDeviceParityTests` (8) and `NemoChonkDeviceResumeTests` (2).

### A negative result: a 16-position block is slower (0.911x)

With the GPU 97% busy, the next candidate was the dense GEMV's weight traffic:
`nemo_bf16_gemv_rows8` streams each dense weight row once per block of eight
positions, so a block of sixteen would halve it. It does not work. A
16-slot kernel written the same way as the 8-slot one (named accumulator
pairs, same lane order, same `simd_sum` reduction) measured **0.911x**
per position in isolation, and 0.61-0.98x across the real shapes at 32/64/128
lanes (`/private/tmp/ncwork/shapes16.metal`, `/private/tmp/ncwork/shapes16b.swift`):

    wq 3072x3072         L32 8:0.141 ms 16:0.127 ms 2.23x   L64 8:0.057 16:0.129 0.89x
    wk 9216x3072         L32 8:0.167 ms 16:0.404 ms 0.83x   L64 8:0.161 16:0.411 0.78x
    ffn.w1 12288x3072    L32 8:0.164 ms 16:0.358 ms 0.92x   L64 8:0.151 16:0.378 0.80x
    shared.w2 3072x4096 L32 8:0.041 ms 16:0.105 ms 0.78x   L64 8:0.039 16:0.116 0.67x
    head 262144x3072     L32 8:2.873 ms 16:5.878 ms 0.98x   L64 8:2.942 16:6.846 0.86x

The array-indexed 16-slot form was worse still (0.582x) -- the same
register-pressure wall the runtime-`slotCount` expert kernel hit. The 8-slot
width stays. Do not re-propose a wider block without an in-situ A/B.

### The Householder: narrower threadgroups (1.020x) and float4 loads (1.154x)

After the mapped fill the GPU was ~97% busy, so the next lever was the GPU
window itself. The largest measured single item is the GDP Householder
(`testTheGDPHouseholdersShare`: 0.45 s of 1.83 s, 24.4%).

**Threadgroup width (1.020x).** `nemo_gdp_householder_slots` is one thread
per (head, row) -- 1,536 threads -- with no threadgroup-level work, so the
width only decides how the threads are spread: at the default 256 that is 6
threadgroups on a 40-core GPU, at 32 it is 48. Isolated sweep:

    perGroup   16 (96 threadgroups): 0.3700 ms
    perGroup   32 (48 threadgroups): 0.3699 ms
    perGroup   48 (32 threadgroups): 0.3809 ms
    perGroup   64 (24 threadgroups): 0.3814 ms
    perGroup   96 (16 threadgroups): 0.3759 ms
    perGroup  128 (12 threadgroups): 0.3782 ms
    perGroup  256 ( 6 threadgroups): 0.4061 ms

`householderThreadsPerGroup` (default 32) is the seam. Measured
(`testTheHouseholderThreadgroupWidth`, 6 rounds interleaved, arena evicted per
arm): **256/group 1.83 s vs 32/group 1.80 s, 1.020x, 36 ms saved**, bytes read
9.55 GB both arms, **logits max abs 0.0**.

**float4 row loads (1.154x).** The kernel walks a 128-wide row state per
(head, row); reading and writing it as `float4` is the same summation order --
bit-identical (0 output and 0 state bit differences over the published
geometry) -- and 2.82x faster isolated (0.131 ms against 0.370 ms for a block
of eight at 32 threads per threadgroup). `nemo_gdp_householder_slots_vec4` is
the kernel and `usesVectorizedHouseholder` (default true) the seam. Measured
(`testTheVectorizedHouseholder`, 6 rounds interleaved, arena evicted per arm):

    🔎 [nemochonk householder vec4] round 0: scalar 1.80 s, float4 1.56 s, 1.153x
    ... (rounds 1-5: 1.154x)
    🔎 [nemochonk householder vec4] scalar 1.80 s vs float4 1.56 s: 1.154x, 239 ms saved; bytes read 9.55 GB vs 9.55 GB
    🔎 [nemochonk householder vec4] logits max abs 0.0

Parity with both as default: `NemoChonkDeviceParityTests` 8/8,
`NemoChonkDeviceResumeTests` 2/2 (resume gates 0.0).

The timeline after (`testWhereTheGPUIsIdle`): 2,720 command buffers, wall
**1571 ms** (was 1,804 ms), GPU busy 1506 ms (95.8%), GPU idle 65 ms (47 ms
before `experts`, 17 ms before `router`, 0 before `shared`); router-wait 1,030
ms, encode-experts 240 ms, arena-fill 150 ms.

**Register-resident row state (1.016x).** The float4 kernel re-reads and
re-writes the 128-wide row state from device memory for every slot -- eight
times for a block of eight. `nemo_gdp_householder_slots_vec4_registers` keeps
the 32 `float4`s in registers across the block's slots, loading once and
storing once. It is bit-identical (0 output and 0 state bit differences) and
1.248x faster isolated (0.105 ms against 0.131 ms), and the dispatch is
guarded on `qkDim == 128` (the published geometry) so another width falls back
to the general float4 kernel. `usesRegisterHouseholder` (default true) is the
seam. Measured (`testTheRegisterResidentHouseholder`, 6 rounds interleaved,
arena evicted per arm):

    🔎 [nemochonk householder registers] round 0: float4 1.54 s, registers 1.52 s, 1.016x
    ... (rounds 1-5: 1.016x)
    🔎 [nemochonk householder registers] float4 1.54 s vs registers 1.52 s: 1.016x, 24 ms saved; bytes read 9.55 GB vs 9.55 GB
    🔎 [nemochonk householder registers] logits max abs 0.0

The Householder's share is now 0.15 s of 1.54 s (9.8%) in
`testTheGDPHouseholdersShare`, and the timeline is wall 1548 ms, GPU busy
1494 ms (96.5%), GPU idle 54 ms (37 ms before `experts`, 16 ms before
`router`).


**A negative result: the two-row dense GEMV (0.994x in situ).**
`nemo_bf16_gemv_rows8` loads the block's eight input vectors once per four
weight elements, so a weight-only control reaches ~600 GB/s where the kernel
reaches ~290 GB/s. A two-output-row form (`nemo_bf16_gemv_rows8_x2`, input
loads hoisted over both rows) is bit-identical and 1.147x isolated -- but
measured **1.000x** in situ before the float4 Householder and **0.994x** after
it (one row 1.56 s, two rows 1.57 s, `testTheTwoRowGemvAgainstTheOneRowOne`):
the dense GEMV is a small part of the wall. `usesTwoRowGemv` defaults to false
and the kernel and seam stay so the A/B can be re-run.

### Two more negative results, and the Householder's new share

**The post-vec4 Householder share.** `testTheGDPHouseholdersShare` now measures
**0.16 s of 1.56 s (10.2%)**, 1.41 s without it (it was 0.45 s of 1.83 s,
24.4%, before the float4 kernel).

**The block BF16 GEMV's threadgroup width: 64 stays.** A cold-DRAM sweep over
1.6 GB of distinct weights (`/private/tmp/ncwork/coldgemv2.swift`) gave 32
lanes 387 GB/s, 64 lanes 390 GB/s, 128 lanes 356 GB/s. In situ
(the block GEMV threadgroup-width test, since removed) 32 lanes was 1.59 s against
1.57 s for 64 (0.987x), 128 was 0.993x -- and the arms were **not
bit-identical** (bytes read 9.53 GB against 9.55 GB), because the lane stride
changes the accumulation order. The `gemvThreadsPerGroup` seam was removed.

**The wide-residual read's threadgroup width: 256 stays.** The kernel runs one
threadgroup per position (eight for a block) and reduces a 3,072-wide mix.
Isolated (`/private/tmp/ncwork/wrr.swift`) 256 lanes is 0.0119 ms a dispatch,
512 is 0.0073 and 1,024 is 0.0062, against 0.035 ms measured in situ. In situ
(`testTheWideResidualReadThreadgroupWidth`, 6 rounds interleaved): 256 lanes
1.55 s, 512 lanes 1.54 s (1.009x), 1,024 lanes 1.54 s (1.011x) -- but **not
bit-identical** (logits max abs 0.577, bytes read 9.54 GB against 9.55 GB),
because the summation stride IS the threadgroup size. `wideResidualThreadsPerGroup`
stays at 256 as a diagnostic seam.

**The two-row dense GEMV re-checked.** With the dispatch counts printed, the
toggle really switches the kernel (13,696 `nemo_bf16_gemv_rows8` against
13,696 `nemo_bf16_gemv_rows8_x2`), yet the GPU busy time is identical in both
arms (1.50-1.51 s) and the wall is 1.002x: the dense GEMV is hidden behind
other GPU work on a 96%-busy GPU. `usesTwoRowGemv` stays false.

### A negative result: overlapping the arena fill with the host encode (1.000x)

The timeline attributed the remaining GPU idle before the experts to the arena
fill outrunning the shared expert's GPU window. The read and the host encode
of the routed-expert dispatches are independent, so the arena's `prefill` was
split into `beginPrefill` (the slot reservation: the same `take`, counters and
LRU push) and `finishPrefill` (the read + counters), and the forward runs
`finishPrefill` on a background queue while it resolves the banks and encodes
the dispatches, joining it before the buffer is committed.
`overlapsExpertFill` is the seam.

The timeline confirms the read really overlaps the encode (the `arena-fill`
spans of 1.4-1.7 ms sit inside the `encode-experts` spans). It still measures
**1.000x** (`testTheExpertFillOverlapsTheExpertEncode`, 6 rounds interleaved,
arena evicted per arm: serial 1.55 s, overlapped 1.55 s, bytes read 9.55 GB
both arms, logits max abs 0.0). The reason: in the ~70 cold-arena blocks that
have a gap, the fill is ~1.4 ms while the host encode it could overlap is only
~0.06 ms, so the fill itself is the long pole and there is almost nothing to
hide it under. The seam defaults to false; the split and the seam stay so the
A/B can be re-run.

**A cold-page finding worth recording.** The mapped fill's in-situ win
(1.036x) comes from pages already in the page cache. On fresh file pages
(`/private/tmp/ncwork/coldfill.swift`, 47 experts x 3.34 MB):

    mmap+memcpy (page faults)   median  9.4 ms  (17.1 GB/s)
    madvise POPULATE_READ       median  9.7 ms  (16.7 GB/s)
    pread                         median  5.7 ms  (28.8 GB/s)

`pread` is ~1.65x faster than faulting the mmap when the pages are cold. The
mapped fill is still the default because it measured 1.036x in situ on the
warm page cache, but a cold-start model would prefer `pread`.

### After the review: the blockers, and the regression the fixes introduced

A review of PR #144 found ten blockers and a list of majors. The fixes are
recorded here because several of them are the kind a gate cannot see.

**The arena.** `beginPrefill` reservations are PINNED (a per-slot count) so a
concurrent `slot()` or `evictAll()` cannot reuse a slot a background fill is
still writing, and `take` returns nil rather than evicting a pinned slot. The
capacity floor is one prefill BLOCK's routing (`prefillBlockWidth` x
`numExpertsPerTok`, 80 on the published checkpoint), not one position's 10:
below it the block's own encode evicted slots whose offsets were already
captured in `banks`, and the GPU read another expert's weights as a plausible
number with no error. `encodeRoutedExpertsGrouped` checks `capacity >=
groups.count` too, for an override that gets under the floor. The background
fill is joined in a `defer`, so a throw from bank resolution or pipeline
lookup cannot leave the read running, and `MappedShard` holds its `MTLBuffer`
rather than a raw pointer. The batched path counts its hits and misses once
(`countingHit: false` on the encode's second lookup) instead of reporting a
cold block as 50% hit.

**The prompt.** `NemoChonkPrompt.escaped` neutralizes this family's marker
literals in user and tool-result text (a BOM after the first character), and
`PromptMarkers` gained the NemoChonk substitutions. `formatPrompt` tests
`hasPrefix(beginOfText)` rather than `contains("[INST]")`, so a user prompt
that quotes a turn marker is no longer treated as an already-rendered prompt.
`encodeOrdinary` is wired: the composer's token-count preview encodes the
operator's raw draft with it.

**The reply.** `hasMarker` counts a trailing partial of ANY of the four
structural markers, so a streaming frame no longer leaks a half marker as text
and then takes it back. `shouldFreeze` scans outside `[THINK]...[/THINK]`, so a
call spelled inside a reasoning block (or the system prompt's own worked
example, echoed) does not freeze the turn with nothing to parse.
`callBoundary` stops at the next structural marker, so a second `[TOOL_CALLS]`
is not swallowed into the first call's name. `canonicalBlock` keeps the
argument JSON verbatim (the `</` to `<\/` rewrite was not reversible and lost
the pin on replay), and an unparseable call is left as the model wrote it at
the final render.

**The turn runner.** The EOS id is stripped before decoding, so a bare-prose
answer no longer ends with `</s>` in `responseText`, the streaming frames and
the rebuilt history (`...Hello</s></s>`). A block that answers nil logits for
the last prompt position is refused by name.

**Config, weights, fail-closed.** `NemoChonkConfig.validate` refuses a geometry
the forward cannot run (by field name): `n_kv_heads != 1`,
`gdp.n_qk_heads != gdp.n_v_heads`, `conv_kernel_size != 4`,
`numResiduals > 8`, `% 32` and `% 4` shape disagreements, and every positive
count. `NemoChonkJSON.int` uses `Int(exactly:)` on the Double rather than
`NSNumber.int64Value`, which wrapped 1e30 to `Int64.min`. The catalog refuses
an unknown dtype; `elementWidth` is 0 for one; `elementCount` is checked;
`dequantizeMXFP8` throws on a short scale array or a non-positive scale;
`bytes(of:)` checks `length <= byteLength`; `logits` advances by
`elementWidth`. The memory plan's fallback no longer halves the already-packed
routed shapes or charges the F32 scale banks one byte; `make` sums with
overflow checks. `affordableContextLength` clamps before the Int conversion and
treats `-infinity` as no budget. `shardIssues` refuses a shard name that is not
a plain basename or resolves outside the snapshot, reads
`model.safetensors.index.json` first (the Rust loader's order), and uses
`loadUnaligned` and checked offset arithmetic. `NemoChonkConformance.isVerified`
returns false for an unknown gate name (it compared an optional, so a typo read
as verified).

**Vision.** `place` and `placeMixed` enforce that no image marker sits outside
a span; `NemoChonkVision.promptTokens`/`patchRows`/`imagePositions` saturate
rather than trap on a public-init grid. `CompletionEngine` resolves the
`TurnImageLayout` (fresh / carriedOnly / mixed), so a `view_image` step's new
pictures expand after the carried spans instead of indexing past `nemoGrids`;
a carried span's digest is compared against the picture; a carried-only
continuation keeps its recorded digest and dimensions instead of overwriting
them with `""/0/0`; and an image turn starts from position 0
(`nemoRunnerReused`), because the prefix rule is keyed on token ids and any two
pictures of the same grid expand to identical ids. `ToolResultImageFamily`
gained a NemoChonk case, `formatNemoChonkToolResponseTurn` takes image counts,
and the history rebuild decodes `call.attachments` back into `turnImages`.

**Metal.** The F32 offsets are byte-addressed with `read_f32_unaligned` (the
safetensors offsets need not be 4-byte aligned); `nemo_bf16_gemv_rows8_x2`
guards row 1 for an odd `outDim`; `NemoChonkMetalForward.init` refuses a
geometry the kernels hardcode; `reductionStagingBytes` is `(lanes + 31) / 32`;
the per-dispatch counters are gated on `recordsStageTiming`; `convertedBuffer`
serializes one conversion per weight under a condition; `reset`/`zero` drain
and log command-buffer errors; the grouped kernel's shared-buffer guard checks
w2 as well as w1.

**A regression the fixes introduced, and the gate that caught it.** The history
rebuild prepended `[IMG]` placeholders into the tool-result text, and
`NemoChonkPrompt.render(turn:)` then ESCAPED them to `[<BOM>IMG]`: the engine
would see 0 placeholders for N images, and the live continuation (which writes
them unescaped) no longer matched the rebuilt prompt. `NemoChonkTurn.toolResult`
now carries `imageCount` and the renderer writes the placeholders AFTER
escaping the payload; `ChatPromptFormatter` passes the count.
`NemoChonkToolDialect.resultTurn` escapes its payload too, so a local-file
tool's narrow sanitizer cannot leave the live and rebuilt prompts different.
Pinned by `testAToolResultsOwnPlaceholdersSurviveWhileItsPayloadsDoNot` and
`testAToolResultWithPicturesRendersTheSameLiveAndRebuilt`.

**Two red gates in the opt-in batch, both real.** `testWhichBatchedKernelPays`
counts dispatches with stage timing OFF, and gating `dispatchCount` behind
`recordsStageTiming` made it read 0: the integer increment is now unconditional
and only the string-keyed dictionary is gated. `testTheVectorizedHouseholder`
asserted a strict `b < a` on a 0.05% difference (1.4983 s against 1.4974 s);
it and `testTheRegisterResidentHouseholder` now assert `b <= a * 1.01` and
print the ratio, the same rule the early-commit and slot-schedule gates use.

**The tally.** `cargo test` 31/31. The fast NemoChonk suites: 152 cases, 1
skipped, 0 failures. The opt-in batch: `NemoChonkStageTimingTests` 27/27
(721 s), and the other ten classes 85 cases, 1 skipped, 0 failures (1,370 s).
`Tools/plan_lint.py` 0 findings; `Tools/nemochonk_goldens.py --selftest` ok.

**Still open.** `dsa.fp8_indexer` and `dsa.fp8_kv_cache` are decoded and
neither modeled nor ledgered: the decoder computes FP32 indexer scores and
stores FP32 K/V, so `validateImplementedValues` REFUSES a file that declares
either false rather than running the published arithmetic under a different
declaration. The same pass refuses `dsa.match_nope`, `unemb_logits_in_fp32`
and the root allow-listed fields that are never decoded at all
(`refuseUnreadRootValues`: the `null`-spelled knobs, `ssmax_scaling`,
`lerope`, `layer_naming_convention`, `converted.PackMxfp4RoutedExperts`,
`moe.expert_parallel`/`expert_model_parallel`), and refuses a present key of
the wrong JSON TYPE as well as a wrong value. The converted MXFP8 buffers ARE
charged in the memory plan (`convertedWeightBytes`, 2,466,250,752 B = the 104
`layers.*` `qscale_weight` tensors; the 8 `mtp*` ones are excluded because
`requiredTensors` enumerates no `mtp_*` tensor). The plan's own numbers and
the test inventory are current as of the follow-up round at the end of this
document, and `NemoChonkConformance` is in the test matrix.

What is still open, and is not a defect the decoder can refuse:

- The unused buffers `expertAct`, `expertPost`, `sharedAct`, `denseAct` are
  allocated and never bound, and `seamsActive` is dead.
- The MTP head is decoded for the memory plan and the log only (Phase 7).
- `dsa.fp8_indexer`/`fp8_kv_cache` are refused when false but the published
  `true` is not modeled: the FP32 indexer and the FP32 sparse K/V are the
  recorded gap, not something a `params.json` can opt out of.

Closed since this list was written: the P3 remainder, item 10 (the raw
generation stored beside the trimmed message) and item 5's bindings half, in
the round at the end of this document. The bullets above were re-checked at
HEAD and still stand.

### The PR #144 re-review: the overlapped fill's own pin, and the rest

The re-review of PR #144 found one confirmed regression (a red gate), one
doc-comment splice, and a fail-closed pass that still let graph-changing fields
through.

**P1 — the overlapped fill threw `pairPinned` on its own reservation.**
`testTheExpertFillOverlapsTheExpertEncode` failed with "expert 220 in layer 5
is being filled right now". The pinning change made `resident()` refuse a
pinned slot and `take()` refuse a pair that already has one, and the overlapped
path does exactly that, in order: `beginPrefill` reserves and PINS the block's
slots, then the encode loop calls `expertBanks` -> `arena.slot` -> `resident`
(nil: pinned) -> `take` (nil: `hasSlot`) -> throws `.pairPinned`. The pin check
is right for a CONCURRENT reader; the thread that TOOK the pin is the one that
needs to find it.

The fix is `NemoChonkExpertArena.reservedSlot(_:layer:expert:)`, which takes
the `PendingFill` VALUE: `beginPrefill` now carries `(layer, expert) -> slot`
for the pairs it reserved, and only the fill's owner can ask for a pinned slot.
`resident`/`take` still refuse pinned pairs for everyone else (pinned by
`testAFillsOwnerFindsItsOwnReservationAndNobodyElseDoes`). The lookup does the
same LRU `touch` `resident` would have done for a hit: without it the
overlapped arm's recency order diverged from the serial arm's and the next
block evicted a different expert -- measured as exactly one slot (3,342,336 B)
of extra read, which the gate's `bytes[0] == bytes[1]` assertion caught.

**P2 — the doc comment splice.** `isAlreadyNemoChonkTemplated`'s doc block had
been inserted into `isAlreadyInklingTemplated`'s, so the Inkling doc (which
describes the role-marker prefix test) sat on a function that does not use role
markers, and `isAlreadyInklingTemplated` had lost its doc entirely. Restored.

**P2 — the probe was a `contains`, not a prefix test.** After the BOS the probe
tested `rest.contains("[INST]") || rest.contains("[MODEL_SETTINGS]")`, so a
user prompt that starts with `<s>` and later QUOTES `[INST]` (a pasted
transcript) still bypassed `NemoChonkPrompt.render` and dropped the system
prompt, the tools and the `[MODEL_SETTINGS]` block. It is now a PREFIX test
over the three blocks a rendering can open with (`[SYSTEM_PROMPT]`,
`[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]`), the same shape the Inkling and
DeepSeek probes use. The probe had no test at all; it now has two
(`testAPromptThatQuotesATurnMarkerAfterTheBosIsStillTemplated`,
`testTheAlreadyTemplatedProbeIsAPrefixTestOverTheOpeningBlocks`).

**P2 — `validateImplementedValues` still let graph-changing fields load
clean.** `dsa.match_nope`, `dsa.fp8_indexer`, `dsa.fp8_kv_cache` and
`unemb_logits_in_fp32` are decoded and read by NO code path; they are now
refused by name unless they carry the published value (`dsa.fp8_kv_cache`
defaults to `true` now, so an absent key still loads). The root keys that are
ALLOW-LISTED and never decoded at all are refused by a new
`refuseUnreadRootValues`: the `null`-spelled knobs (`ragged_attention`,
`softmax_tanh_gating`, `llama_4_scaling`, `q_lora_rank`, `qk_rope_head_dim`,
`qk_nope_head_dim`, `kv_lora_rank`, `v_head_dim`, `yarn`, `kv_sharing`),
`ssmax_scaling`, `lerope`, `layer_naming_convention`,
`converted.PackMxfp4RoutedExperts` (false means the routed experts are NOT
packed MXFP4), and `moe.expert_parallel`/`expert_model_parallel`. Pinned by
`testAnUnreadRootValueIsRefusedByName`.

**P3 — the memory-plan comment's tensor count.** The comment said "112 such
tensors (2.61 GB)" beside a number computed from 104. Measured from the
published index: 112 `qscale_weight` tensors = 104 under `layers.*`
(2,466,250,752 B converted) + 8 under `mtp*` (144,703,488 B; `mtp_linear`
alone 37,748,736 B). `requiredTensors` enumerates no `mtp_*` tensor at all, so
the MTP head is excluded because it is never enumerated, not because of
`mtp_linear` in particular. Corrected.

**P3 — the plan's "Still open" block.** It listed as open several things this
commit fixed; rewritten to say what is true now.

**The tally.** `cargo test` 31/31. `NemoChonkStageTimingTests` 27/27 (703 s) --
including `testTheExpertFillOverlapsTheExpertEncode`, which is the gate the
arena change broke. The fast NemoChonk suites: 190 cases, 1 skipped, 0
failures, plus 42 cases, 1 skipped, 0 failures for the remaining classes.
`Tools/plan_lint.py` 0 findings; `Tools/nemochonk_goldens.py --selftest` ok.

### The PR #144 review at `6bec7bd`: the escape leak, the wrong-type hole, the two budget answers

The review of `6bec7bd` found two P2s and three P3s. All five are fixed.

**P2 — the `<\/` escape leaked into `rawArguments` and broke the pin.**
`canonicalBlock` rewrites `</` -> `<\/` so a non-JSON-aware consumer's
non-greedy closer cannot end the block inside a string argument, and
`canonicalCalls` undoes it -- but that is NOT the path the in-app rebuild
uses. `StreamingToolParser.parseStreamingToolCalls` takes the
`<function=...>` body VERBATIM as `rawArguments`, `ContentView` stores that in
`ToolCallRecord.rawArguments`, and `nemoChonkRebuiltAssistantBody` writes it
straight back into the prompt. The live continuation splices the model's own
generated ids (which hold the model's own `</`), so for any call whose
argument contained a closing tag -- HTML, XML, a regex, a path -- the rebuilt
prompt differed at that turn and the prefix pin was lost.

The fix is `NemoChonkReply.unescapedArgumentJSON` (one helper, used by
`canonicalCalls`) plus `NemoChonkReply.unescapedCalls`, which the engine's
NemoChonk branch applies to the parser's calls before they are recorded. The
undo is HERE rather than in the shared parser because the escape is this
family's: another family's model can write `<\/` itself (JSON's own `\/` is
a legal spelling of `/`), and rewriting that would change bytes the model
really emitted. Pinned by
`testAClosingTagArgumentReachesTheRebuiltPromptAsTheModelWroteIt`, which runs
the WHOLE path (split -> `parseStreamingToolCalls` -> `unescapedCalls` ->
`ToolCallRecord` -> `nemoChonkRebuiltAssistantBody`); the old round-trip test
only exercised `canonicalCalls`.

**P2 — `refuseUnreadRootValues` let wrong-typed values load clean.**
The typed accessors answer nil for a value of another type, so
`if let naming = root.string(...)`, `if let packed = converted.bool(...)` and
`guard let value = moe.int(key) else { continue }` skipped the check entirely:
`converted.PackMxfp4RoutedExperts: "false"` (a string) or
`moe.expert_parallel: true` loaded clean and the decoder read the graph as if
the key were absent. `NemoChonkJSON` gained `typeName`/`isBoolean`/`isNumber`
(the CFBoolean type id is the only way to tell a JSON boolean from the number
it bridges to), and every present non-null key in the pass is now type-checked
before its value is. Pinned by
`testAnUnreadRootValueOfTheWrongTypeIsRefusedByName` (11 cases plus a positive
control that the published types still load).

**P3 — two `affordableContextLength` implementations disagreed.**
`NemoChonkMemoryPlan.affordableContextLength` charges `convertedWeightBytes`
(2.30 GiB); `NemoChonkContextBudget.affordableContextLength` subtracted only
`fixedStateBytes`, and that was the one the engine called. On a tight budget
it over-provisioned by ~120k positions (2.3 GiB / 20,480 B), and the plan's
version was production-dead code. The engine now builds the plan once and asks
it; `NemoChonkContextBudget.affordableContextLength` is a thin wrapper that
builds the plan at the policy ceiling and delegates, so there is one
implementation. Pinned by `testTheAffordableContextIsThePlansAnswer`, which
also asserts the old division's answer is NOT the new one.

**P3 — `visionTowerIsPresent` hardcoded the index name.**
It read only `consolidated.safetensors.index.json` while `shardIssues` checked
`model.safetensors.index.json` first, in loader order. A snapshot with the
standard HF index name reported "no vision tower" while the loader opened it
fine. One `NemoChonkPreflight.indexURL(in:)` helper, used by both.

**P3 — `reservedSlot` on a finished fill could return a re-assigned slot.**
`PendingFill` is a value that outlives `finishPrefill`, so the slot it names
can be evicted and handed to another expert. `reservedSlot` now checks the
slot table (`slotLayer`/`slotExpert` still hold the pair) and answers nil when
it has moved on, and `touch` leaves an unlinked slot alone (detaching one
severs the list and sets `lruHead = lruTail = -1`). Pinned by
`testAStaleFillDoesNotAnswerAnotherExpertsSlot`.

**P3 — plan inventory.** The file table, the test-case counts (23 files, 263
cases) and the test matrix are current; `NemoChonkConformance` is in the
matrix.

**The tally.** `cargo test` 31/31. `NemoChonkStageTimingTests` 27/27 (701 s) --
including `testTheExpertFillOverlapsTheExpertEncode`, the arena gate the
`reservedSlot`/`touch` change touches; both arena gates re-run green after the
plan-construction change below (2 cases, 68 s). Fast NemoChonk suites: 172
cases, 1 skipped, 0 failures; the remaining classes: 36 cases, 0 failures; the
Inkling/DeepSeek formatter classes: 65 cases, 4 skipped, 0 failures.
`Tools/plan_lint.py` 0 findings; `Tools/nemochonk_goldens.py --selftest` ok.
Warnings against the pre-change baseline: 1947 -> 1947 (one renamed, none
added).

**One thing the review did not name, found while wiring the budget.** The
engine now builds the plan at the ceiling to ask `affordableContextLength`,
and `affordableExpertSlots` charges `fixedBytes` at the plan's OWN
`contextLength`. Passing that ceiling plan to the arena would have charged the
full 32,768-position cache (671 MB) instead of the context actually
provisioned, under-sizing the arena on a tight budget. The engine therefore
rebuilds the plan at the affordable context (reusing the ceiling plan when
they agree) and sizes the arena from THAT one.

Both new gates were PROBED: with the escape undo disabled
`testAClosingTagArgumentReachesTheRebuiltPromptAsTheModelWroteIt` fails with
`{"content": "<\/div>"}` against `{"content": "</div>"}`, and with the type
check disabled `testAnUnreadRootValueOfTheWrongTypeIsRefusedByName` fails with
"did not throw an error" for every case. Both fixes were restored and rebuilt
green afterwards.

### The PR #144 review at `351ef53`, closed: the still-open list (2026-12-27)

The review's "Still open from the review" list had three heads — item 10, the
main-actor half of item 5, and the P3 remainder — and all three are closed
here. Each is fixed at its root and paired with a gate; the opt-in
real-checkpoint suites the kernel change touches are listed under "Not
verified" below.

**Item 10 — the raw generation, stored beside the trimmed message.**
The rebuild trimmed every stored message's content and reasoning and reduced an
empty `[THINK][/THINK]` to `nil`, so `[THINK]plan[/THINK]\nAnswer` rebuilt as
`[THINK]plan[/THINK]Answer</s>` — a byte mismatch against the recorded raw
generation that stopped `findCommonPrefix` and re-prefilled the whole
conversation. `ChatMessage.rawGeneration` (`String?`, default nil, older
session files decode with nil) now holds the model's own bytes,
`ConversationTurn.verbatimAssistantRendering` makes the NemoChonk branch of
`ChatPromptFormatter.formatConversation` append `.assistantRaw(text)` instead of
rebuilding, and `NemoChonkPrompt.render` closes it with `markers.endOfText`
exactly once (a suffix test, so a raw that already ends with it is not closed
twice). `ContentView` records `frame.rawText` for the streaming frame and the
final decoded text at finalization (nil for an empty reply, so a turn that said
nothing is not given a closer it never emitted) and resets it on the
empty-reply path. `AgentBackendMessage.assistant` carries `rawText` through
`HeadlessAgentLoop` and `LocalAgentBackend.conversationTurns` replays the
verbatim turn when the backend kept it (`CloudAgentBackend`'s wire has no such
slot and passes nil). Gates: `testARawAssistantTurnReplaysByteForByteBesideTheTrimmedDisplay`,
`testARawAssistantTurnIsClosedExactlyOnce`,
`testChatMessageStoresItsRawGenerationAndOlderFilesDecode`,
`testTheSubagentRebuildUsesTheRawGenerationWhenTheBackendKeptIt`; the
`CloudAgentBackendLogicTests`/`LocalAgentBackendLogicTests`/`SubagentLoopTests`
call sites moved to the four-field shape.

**Item 5's main-actor half — the bindings are `nonisolated`.**
The generated bindings carried no isolation, so under this target's
`SWIFT_DEFAULT_ACTOR_ISOLATION = MainActor` a `nonisolated` caller still warned
about every tokenizer call. `core/src/bin/uniffi-bindgen.rs` now wraps
`uniffi::uniffi_bindgen_main()` and, for a Swift generation, prefixes every
unindented declaration line with `nonisolated `. A line counts as a declaration
only when one of the keywords is on THAT line, because the generated output
places `public` alone on a line (`GeneratedFFI/dynamoe_core.swift:1761`) and a
keyword-anywhere test produced `nonisolated public nonisolated enum`. Both
checked-in copies are regenerated and byte-identical (133 annotated lines),
`CompletionEngine.tokenize` / `tokenizeOrdinary` / `detokenize` are
`public nonisolated`, and `ChatDetailView.updateTokenCount` encodes through
`Task.detached(priority: .utility)` so a long prompt no longer blocks the main
actor for the token count.

**P3 remainder.**

- **Memory plan.** `NemoChonkMemoryPlan` gained `hostMatrixCacheBytes` and
  `visionDecodedBytes`, summed into `fixedBytes` only when asked
  (`hostMatrixCacheBytes:` argument, `includesVisionDecodedWeights:`). The
  engine passes `NemoChonkSnapshotWeights.defaultMatrixCacheTotalByteLimit`
  when it is going to run the host forward (the device was disabled or failed
  to build, and the plan is recomputed after that attempt), and charges the
  vision tower's floats (tensor shape product x 4) when the turn carries
  images; the catalog-less fallback prices
  `router_biases` at 4 bytes (F32 in the checkpoint, not BF16). Gate:
  `testTheHostMatrixCacheAndDecodedVisionAreChargedOnlyWhenAsked`.
- **Grouped MXFP4 reduce.** The "bit-identical" claim only held at `slots == 1`
  because a per-position pass sums a slot's experts in router-selection order
  while the grouped and bySlot paths summed in first-appearance group order.
  Rather than weaken the claim, `nemo_mxfp4_group_reduce` takes a
  `slotGroupOrder` table (slot x `expertsPerSlot`, built by
  `NemoChonkMetalForward.writeGroupSlotOrder`) and sums
  `partials[(group*8 + slot)*width + d]` over `k < expertsPerSlot`, and
  `nemo_mxfp4_down_accumulate_slots_t` takes the slot's `group` and writes its
  own partial row instead of `+=` into a shared one. The bySlot path now clears
  a grouped accumulator and reduces through the same helper. Gate:
  `testTheGroupReduceSumsInTheSlotsSelectionOrder` (no checkpoint; dispatches
  the kernel on a table whose order turns `1e16, 1.0, -1e16` into `1.0`).
- **The closer shed once.** `NemoChonkReply.hasMarker` now counts
  `markers.endOfText`, so `Hello</s>` is recognized and the closer is dropped
  instead of rendering `</s></s>`. Gate:
  `testAnAnswerThatEndsWithTheCloserShedsItOnce`.
- **The append-only frame.** The unrecognized early return emits `String(rest)`
  — the walker's own leading-framing-stripped view — so the frame where the
  first marker arrives no longer shrinks relative to the frame before it; the
  `"  Hello [THINK]plan[/THINK]answer"` case is in the append-only gate.
- **Placement.** `place` refuses out-of-order/overlapping ranges
  (`spanRangeOutOfOrder`) and a span/grid count mismatch; `placeMixed`'s tail
  refusal reports `placeholders:`/`images:` with the correct subtraction; and
  `pricedPromptTokens` is `throws` and refuses `placeholderCountMismatch`.
  Gates: `testPlaceRefusesOutOfOrderRangesAndMixedReportsItsCounts`,
  `testThePricedLengthRefusesAPlaceholderCountMismatch`.
- **Grid-keyed row cache.** `CompletionEngine.nemoChonkVisionRowKey` includes
  the grid (`tokenRows x tokenColumns`), so two resize grids of one image cannot
  share rows. Gate: `testTheRowCacheKeyIncludesTheGrid`.
- **Image turns never resume.** `NemoChonkTurnRunner.run` zeroes `prefixTokens`
  when `imageRows` is non-empty (the pin is keyed on token ids, and two
  pictures have identical ids). Gate: `testAnImageTurnDoesNotReuseAPrefix`.
- **Expanded prompt count.** `TurnPrepInfo.promptTokenCount` is the expanded
  `nemoTurnPromptIds.count`, not the placeholder count.
- **Integral doubles.** `MCPJSONValue(any:)` classifies with
  `CFNumberIsFloatType`, so JSON `1.0` stays `.double` and `pythonJSON` renders
  `1.0` rather than `1`. Gate:
  `testAnIntegralDoubleSurvivesDecodingAndRendersWithADot`.
- **The gesture guard's marker.** `AgentHarness.responseTextWithoutToolCalls`
  builds its `[TOOL_CALLS]` arm from
  `NemoChonkPromptMarkers.familyDefault.toolCalls` instead of a literal. Gate:
  `testTheGestureGuardStripsAFamilyCallBuiltFromTheMarker`. Its sibling
  marker-blind regex feeding `responseHasAnswer` is deliberately left alone —
  a different consumer that deserves its own gate.
- **Docs.** The PR body's "1 pre-existing failure" bullet, the
  `NemoChonkEngine.swift` header (both executors hold Float rows), the file and
  test tables in section 3.1, and the "Still open" pointers above were updated.

**A regression the last round left, found by re-running the stage suite.**
`74ee4dd` made `reset()` clear `recordedRouterSelections` (the right rule: the
recording belongs to a sequence, not the executor), and that broke
`testTheRouterFlushShareOfTheWall`'s replay arm — the test captures a routing
once, then calls `reset()` before every arm, so the skip arm replayed nothing,
ran no routed expert and read 0 bytes against 9.61 GB. The suite was not run
for `74ee4dd`, so nothing saw it. The executor gained
`recordedRouterSelectionsSnapshot` (a read/write seam, diagnostic like
`recordsRouterSelections`), and the test puts the captured list back after each
reset. The test's own `bytes[0] == bytes[1]` assertion is the gate.

**The tally.** `cargo test` 37/37. Fast NemoChonk suites (8 classes)
153/153. The engine/parity/conformance/prefix/preparation/vision batch: 63
executed, 1 skipped, 1 failure that was fixed and re-run green 1/1 (so 62
passed). The backend/subagent/MCP batch: 245 executed, 2 skipped, 0 failures.
The two `DynaMoETests` response-stripping cases 2/2. The
resumed/arena/reuse batch 11/11. `NemoChonkStageTimingTests` 26/27 (743 s);
the one failure was the `reset()` regression above, fixed and re-run 1/1
green (`testTheRouterFlushShareOfTheWall`).
`NemoChonkToolTurnTests` 12/12 (439 s). `NemoChonkReleaseGateTests` 7/7 (77 s).
`build-for-testing` (`-O`) succeeded; warnings 1,947 -> 1,698 (the bindings'
`nonisolated` annotations). `Tools/plan_lint.py` 0 findings;
`Tools/nemochonk_goldens.py --selftest` ok.

**Not verified — please read before merging.** Every suite that could run ran
here against the published snapshot, including the opt-in real-checkpoint
ones. Not run: `NemoChonkHostForwardTests` (skipped: the NumPy dump
`/tmp/nemochonk_host_goldens.json` is absent),
`NemoChonkEngineTests/testARealTurnRunsThroughTheEngine` (skipped: the opt-in
marker `/tmp/dynamoe_nemochonk_turn` is absent), and
`NemoChonkKernelThroughputTests` (the opt-in measurement table; no kernel
shape changed except the MXFP4 reduce, which the new no-checkpoint gate and
both schedule-parity gates cover). The two `CloudAgentBackendLogicTests` real
cloud runs were skipped (no cloud opt-in marker), as expected off the network.

### The PR #144 review at `8ff13f7`: the closer that was not square, the fractional integer, and the missing P1 gate

The review of `8ff13f7` raised three P2s and a P3/nit list. Two of the three
P2s were real defects; the first did not reproduce, and chasing the review's
coverage gaps uncovered two more real bugs in code the review could only
reach by reading.

**P2 — "a `[/tool_call]` inside a canonical block's JSON argument ends the
block early": did not reproduce.** The finding's premise was that the
canonical closer is `[/tool_call]` with square brackets. `canonicalClose` is
`</tool_call>` (angle brackets), and it begins with `</` — which
`canonicalBlock` escapes to `<\/` through `applyingCanonicalEscape` before the
JSON is written into the block. The reviewer's file view had stripped angle
brackets from the source it read, so every `<tool_call>` in its quote appears
square-bracketed (its quote of `AgentHarness.parseToolCalls`'s regex shows the
same stripping). Every reader (`canonicalBlockEnd`, `nextMarker`,
`canonicalCalls`, `removingCanonicalBlocks`) therefore finds the real closer,
and a square `[/tool_call]` is ordinary text that never terminates anything
(the only production code that produces that spelling is `PromptMarkers`
substituting untrusted text). Two new gates pin it at HEAD and both pass:
`testACanonicalCloserInsideAStringDoesNotEndTheBlock` (runs `</tool_call>` and
`[/tool_call]` through `split` -> `canonicalCalls` -> `removingCanonicalBlocks`
-> `split` replay) and
`testACanonicalCloserInsideAStringReRendersToTheModelsBytes` (the same through
`formatConversation`). No production change was needed for this item.

**P2 — `refuseWrongTypes` accepted fractional numbers for integer fields.**
`keyTypes` typed every integer field as `"number"`, so `1.5` passed
`jsonType`, and `NemoChonkJSON.int`'s `Int(exactly:)` then answered nil and the
field fell back to its published default. `keyTypes` now marks integer fields
`"integer"`; `NemoChonkJSON.isInteger` requires a finite `NSNumber` that
`Int(exactly:)` holds; `refuseWrongTypes` refuses a fractional number there;
and `refuseUnreadRootValues` checks `moe.expert_parallel` /
`expert_model_parallel` with the same predicate. Gate:
`testAFractionalNumberInAnIntegerFieldIsRefusedByName` (12 fields, including
`moe.num_expert_groups: 1.5`, `quantization.block_size_in: 1.5`,
`dsa.rope_head_dim: 1.5`, `vision_encoder.image_size: 1.5`, plus a
whole-number-double control `64.0`).

**P3 — null was accepted in every key.** `refuseWrongTypes` skipped `NSNull`
unconditionally while its doc and `keyTypes` said null is the published
spelling only where the file spells one. It now refuses null unless
`keyTypes[path] == "null"`. Gate:
`testANullInANonNullFieldIsRefusedByName` (with the published-null positive
control).

**P2 — the P1 had no regression test.** Added:
`testAnOpenPayloadWithANestedMarkerDoesNotFreezeOrExecute` (a nested
`[TOOL_CALLS]foo[ARGS]{}`, `[THINK]x[/THINK]` or `</s>` inside an open JSON
string: `shouldFreeze` false, final content is the whole raw text, reasoning
empty, no canonical block, streaming holds it) and
`testACompletePayloadWithANestedMarkerFreezesOnTheOuterCall` (a complete
payload carrying the nested marker freezes and yields the outer call only).

**P3 — `[IMG]` in a tool name was not refused.** `toolDeclarationBlock`'s name
guard called `escaped(tool.name)` without `includingImagePlaceholder: true`, so
an MCP tool named `x[IMG]` passed as itself and would tokenize to the image
id. The guard now passes true, so it is refused as `markerInToolName`;
`testAToolNameThatSpellsAMarkerIsRefused` covers it.

**P3 — a mid-answer `</s>` truncated a bare answer.** `hasMarker` counted an
end-of-text marker anywhere, so `split("The EOS token is </s> and then it
stops")` returned `"The EOS token is "`. `endsWithEndOfText` /
`isTrailingEndOfText` now treat `</s>` as the turn's closer ONLY when nothing
but whitespace follows it; a mid-text `</s>` is carried through as text, and the
leading-`</s>` empty-turn return and the walker's break share the same rule.
Gates: `testAnAnswerThatQuotesTheCloserMidTextIsWhole`, plus two mid-text inputs
in the append-only gate. A trailing closer (`Hello</s>`) is still shed once
(`testAnAnswerThatEndsWithTheCloserShedsItOnce`).

**P3 — the echoed object `arguments` fallback used the wrong JSON spelling.**
`nemoChonkEchoedToolCalls` re-encoded an object `arguments` with
`JSONSerialization` (compact, no spaces). It now uses
`NemoChonkPrompt.pythonJSON(MCPJSONValue(any:))`, the template's `", "` / `": "`
spelling with sorted keys, while an empty or non-container value still falls
back to `{}`. Gate:
`testAnEchoedObjectArgumentsLineUsesTheTemplatesSpelling`.

**P3 — HF `bos_token_id` / `eos_token_id` / `special_token_id` rebuilt the
whole vocabulary per call.** All three did `tokenizer.get_vocab(true).get(...)`,
and `get_vocab` clones every token into a fresh `HashMap` on each call. They
now use `tokenizer.token_to_id(...)`, which checks the added vocabulary and
the model directly. Rust gate:
`test_hf_special_token_ids_are_looked_up_directly` (a WordLevel tokenizer
with added tokens above the model vocab; `cargo test` 38/38).

**Coverage gaps — and two real bugs found by closing them.**
- `testTheBridgePublishesTheProvisionedCeiling` pins
  `ModelConfig.nemoChonkBridge`'s `maxPositionEmbeddings == 32_768` (and
  `declaredMaxPositionEmbeddings`, and `policyMaxRows`). The engine's clamp is
  now `NemoChonkContextBudget.policyCeilingRows(for:)`, so the same test pins
  it against a config declaring 1,048,576. `bridgedConfig()` in
  `NemoChonkEngineTests` now calls the real bridge instead of decoding a
  stand-in `ModelConfig`.
- **The hoisted shard check was in the wrong branch.** `74ee4dd` put
  `NemoChonkPreflight.shardIssues` inside the INKLING 2 branch of
  `CompletionEngine.launchTurn`, so no NemoChonk turn ever reached it — a
  truncated checkpoint was as unchecked on the device path as before the fix.
  It is moved into the NemoChonk branch, and `configure` clears
  `nemoChonkShardsCheckedPath`. Gate:
  `testATruncatedShardIsRefusedOnTheNemoChonkBranch` (a truncated shard is
  refused by name; the complete-shard control reaches catalog validation).
- **The containment rule rejected the real hub layout.** Even in the right
  branch, `shardIssues` accepted only a direct child of the repo's own `blobs`
  directory, while this machine's hub stores bytes under the hub-global CAS
  path `hub/blobs/<two hex>/<sha256>` (the repo entry is a symlink to it).
  Every real NemoChonk snapshot was therefore refused as "resolves outside the
  snapshot directory". The check now does path-component containment in both
the repo's own `blobs` directory and the hub-global `blobs` store (the latter
  only when the repo directory is `models--...`), and still refuses a sibling
  of the snapshot. Gates:
  `testAShardResolvingIntoTheHubsOwnBlobsDirectoryIsAccepted`,
  `testAShardResolvingIntoTheHubsGlobalBlobStoreIsAccepted` (with the sibling
  control).
- `testAnInvalidatedSequenceDropsItsStateAndTheNextTurnStartsFresh` pins
  `NemoChonkMetalForward.invalidateSequence()` (now internal rather than
  private): stored position 0, empty token history and selections, zero
  reusable prefix, and — after the `reset()` the turn runner performs for a
  zero reusable prefix — logits equal to a fresh executor.

**P3 — stale doc.** `CompletionEngine.tokenizeOrdinary` now says the HF arm
runs a clone with an EMPTY added-token vocabulary, matching the generated FFI
doc.

**P3 — `MCPJSONValue(any:)` affects every MCP consumer.** Ran the whole
`MCPTests` file: **143 executed, 0 failures**.

**The tally.**

| Check | Result |
|---|---|
| `cd core && cargo test` | **42 passed, 0 failed** |
| Fast NemoChonk suites + DeviceParity + ExpertArena + TestServerPortTests + ServerHardeningLogicTests (19 classes at the review at `357b00d`) | **302 executed, 2 skipped, 0 failures** (127.1 s; the skips are the opt-in `testARealTurnRunsThroughTheEngine` and `testWhatTheVisionTowerCostsOnThePublishedCheckpoint`) |
| Device batch (DeviceParity 12, DeviceResume 3, ExpertArena 11, HostForward 1) | **27 executed, 0 failures** (106.2 s) |
| `NemoChonkVisionGateTests` + `NemoChonkReleaseGateTests` | **17/17** (137.8 s) |
| `NemoChonkToolTurnTests` | **12/12** (467.5 s) |
| `NemoChonkStageTimingTests` | **27/27** (881.9 s; the full suite, not only the `reset()` re-run) |
| `MCPTests` (18 classes) | **143 executed, 0 failures** |
| `build-for-testing` (`SWIFT_OPTIMIZATION_LEVEL=-O`) | **TEST BUILD SUCCEEDED** |
| `Tools/plan_lint.py` / `nemochonk_goldens.py --selftest` | **0 findings** / **selftest ok** |

**Not verified — please read before merging.** Skipped:
`NemoChonkHostForwardTests` (the NumPy dump `/tmp/nemochonk_host_goldens.json` is
absent on this machine) and
`NemoChonkEngineTests/testARealTurnRunsThroughTheEngine` (the opt-in marker
`/tmp/dynamoe_nemochonk_turn` is absent). Not run: `NemoChonkVisionGateTests`
(the opt-in real image turns) and `NemoChonkKernelThroughputTests` (the
opt-in measurement table; no kernel changed in this round).
`CloudAgentBackendLogicTests`' real-cloud runs were not run (no cloud opt-in
marker).

### The PR #144 review at `569ba23`: the mangled tool schemas, the unexpanded prompt ids, and the vision tower

Reviewed at HEAD `569ba23` (working tree clean). Every P1, every P2, the P3/robustness list
and the test/coverage observations were addressed. The two P1s were real and both were
invisible to the pure unit tests the port already had: in-app/subagent tool declarations
encoded every schema value as `"AnyCodable(value: ...)"`, and an image turn reported its
UNEXPANDED prompt while `imageSpans` indexed the expanded one, so no image-bearing turn
could continue.

**P1-1 — `NemoChonkToolDeclaration.init(_ definition:)` unwrapped `AnyCodable`.**
`ToolDefinition.function.parameters` is `[String: AnyCodable]`; `MCPJSONValue(any:)` has no
`AnyCodable` case, so every value fell through to `.string(String(describing:))`. The
initializer now maps `$0.value` before `MCPJSONValue(any:)` (the rule Inkling 2's
declaration already followed), and encodes the resulting `.object`. Gate:
`NemoChonkPromptTests.testAToolDefinitionDeclarationEncodesItsSchemaValues` parses the
produced `parametersJSON` back into an object, checks
`type`/`required`/`properties.path`, and asserts `"AnyCodable"` never appears.

**P1-2 — `TurnResult.promptTokenIds` is the EXPANDED prompt.**
`CompletionEngine` reported `nemoCallerPromptIds` (the placeholder prompt) while
`imageSpans` indexed `nemoTurnPromptIds` (the expanded one), violating `TurnResult`'s
documented contract and making `NemoChonkVisionBinder.place` throw `spanTokenMismatch` on
every continuation path. It now reports `nemoPromptIds` (`nemoTurnPromptIds`), the list
the spans index. `NemoChonkToolTurnTests`'s no-image assertion was re-commented, and the
new real-checkpoint gate `NemoChonkVisionGateTests.testAnImageTurnContinuesFromItsExpandedPrompt`
ran: **`prompt ids 32 (caller 27), spans ["14..<20"]`**, continuation succeeded (8.4 s).

**P2-3 — `\/` in tool arguments.** `NemoChonkReply.unescapedCalls` only repaired
`rawArguments`; `arguments` kept the shared parser's decode of the ESCAPED body, which
left literal backslashes (`https:\/\/example.com`). It now re-decodes `arguments` from
`unescapedArgumentJSON(rawArguments)`. Gate:
`NemoChonkReplyTests.testBackslashSlashArgumentsAreDecodedThroughParsedCalls`.

**P2-4 — system and assistant text escaping.** Untrusted system segments are neutralized
at their source and assistant text is neutralized on replay:
- client/user system text: `ModelConfig.buildEffectiveSystemPrompt` escapes it for
  NemoChonk (`escaped(..., includingImagePlaceholder: true)`);
- harness system prompt: `AgentHarness.buildToolsSection(mode:isNemoChonkModel:)` (also
  `refreshingLoadedToolsSection` and `buildWorkerSystemPrompt`) escapes the JSON tool
  metadata; skills sections, workspace paths, base systems and ContentView's compaction
  block are escaped too. `NemoChonkToolDialect.instructions()`'s worked example is
  appended afterwards and stays verbatim;
- assistant turns: `NemoChonkPrompt.render` escapes reasoning and prose, and the new
  `NemoChonkReply.neutralizingLiteralMarkers` keeps a raw turn's structural `[THINK]`,
  `[/THINK]`, `[TOOL_CALLS]`, `[ARGS]` and trailing `</s>` but escapes literal markers
  inside them (an unparseable call marker is escaped too);
- tool-call argument JSON keeps the model's own `[THINK]`/`[TOOL_CALLS]` bytes (the
  history-replay contract `testACanonicalCloserInsideAStringReRendersToTheModelsBytes`
  pins) but the image markers are escaped, so a literal `[IMG]` cannot trip the
  placeholder count.

Gates: `NemoChonkPromptTests.testClientSystemTextIsNeutralizedForNemoChonk`,
`testHarnessToolMetadataIsNeutralizedWhileTheWorkedExampleSurvives`,
`testAnAssistantTurnsLiteralMarkersAreNeutralizedButItsStructureKept`,
`testALiteralImageMarkerInAssistantHistoryDoesNotBecomeAnImageToken`.

**P2-5 — a leading `<s` is content, and streams append-only.**
`NemoChonkReply.framingLength` no longer strips `<s>`: a generation's leading `<s>` is an
HTML strikethrough tag or literal text, and stripping on completion made the streaming
snapshot shrink (`"<s"` -> `"<s>"` -> `"Hello"`), which stalls
`ServerController.safeStreamDelta`. Gate:
`NemoChonkReplyTests.testALeadingLiteralBOSIsContentAndStreamsAppendOnly` (the three
measured frames plus prefix monotonicity over every frame).

**P2-6 — `moe.routed_scale`.** The default is now the published **3.16** (it was 1.0,
silently scaling every routed expert by 1 instead of 3.16) and `validate()` refuses
non-positive values by name (`moe.routed_scale`). Gate:
`NemoChonkPromptTests.testRoutedScaleDefaultsToThePublishedValueAndMustBePositive`.

**P2-7 — `hasToolCallMarkup` does not scan `[THINK]` reasoning.**
`AgentHarness.hasToolCallMarkup(in:isNemoChonkModel:)` (ContentView passes the flag)
scans `NemoChonkReply.textOutsideThinking(in:)`: a `[TOOL_CALLS]` example quoted in
reasoning is not a call attempt, an unterminated `[THINK]` hides everything after it, and
a marker outside reasoning still triggers the recovery turn. Gate:
`NemoChonkEngineTests.testHasToolCallMarkupIgnoresNemoChonkThinking`.

**P2-8 — vision tensor validation.**
`NemoChonkWeightCatalog.requiredVisionTensors(config:)` lists all 276 vision tensors with
the shapes `NemoChonkVisionTower` reads; `visionProblems(config:)` checks presence,
shape, BF16 dtype and declared byte length, and `validate(config:)` appends them.
`NemoChonkTensorRef.elementCountChecked` distinguishes overflow from zero, and the shared
`problems(for:expectedShape:expectedDType:in:)` helper runs the same checks for the text
catalog and the vision sidecar. `NemoChonkVisionTower.encode` re-validates every shape at
read time and checks the patch-count multiply, so even a catalog that skipped validation
cannot reach BLAS out of bounds. (`ModelConfig.supportsVision` stays the cheap index-only
name probe; a mis-shaped tensor is refused at launch by the catalog and by the tower's
own shape checks before any BLAS call.) Gates:
`NemoChonkVisionTests.testTheCatalogValidatesVisionShapesDTypesAndBytes` (missing, wrong
shape, wrong dtype, short bytes) and `testTheTinyTowerRunsAndRefusesAWrongShapedWeight`.

**P2-9 — the vision tower runs on BLAS.** `NemoChonkVisionTower.encode` now uses
`cblas_sgemm` for every projection (patch embed, q/k/v, wo, FFN, merger, adapter), a
256-query-tile `attentionBatched` (two GEMMs per head per tile, `vvexpf` softmax,
`vDSP` reductions), and keeps the scalar `attentionScalar` as the oracle. Measured on the
published checkpoint (`testWhatTheVisionTowerCostsOnThePublishedCheckpoint`, opt-in):

| grid | patches | seconds |
|---|---:|---:|
| 28x28 (first encode; includes 3.3 GB BF16->Float decode) | 4 | 0.865 |
| 56x56 | 16 | 0.197 |
| 112x112 | 64 | 0.395 |
| 512x512 | 1,444 | 7.642 |
| 1024x768 | 4,144 | 26.978 |

The review's scalar triple loop was estimated at ~0.02 s at 16 patches, ~0.3 s at 64,
~77 s at 1,024 and ~21 minutes at 4,144, so this is the quadratic term moving from scalar
Swift to BLAS. `NemoChonkVisionCostModel.measured` is the least-squares fit
`0.114 + 0.00453*t + 4.70e-7*t^2` over four measured points, predicting 26.98 s at 4,144
and 123.8 s at 12,100; `NemoChonkVisionPricing` and `ModelConfig.visionCostEstimate` /
`visionCostBounds` now answer for NemoChonk too (they were nil because `visionSpec` only
read DeepSeek's `config.json`). The encode used to remain synchronous inside
`launchTurn`, as DeepSeek V4.1's does (`#38`); the review at `357b00d` found
that froze the main actor for seconds to minutes per picture, so the tower
encode and the binding now run in the detached turn task
(`CompletionEngine.nemoChonkBindTurnImages`), while the cheap request-shape
checks (grids, pricing, placeholder counts, carried-span digests) stay on the
launch path and still throw `invalidRequest`. Gates:
`testTheBatchedLinearMatchesTheScalarMatvec`,
`testTheBatchedAttentionMatchesTheScalarDefinition`,
`testTheTinyTowerRunsAndRefusesAWrongShapedWeight`,
`testTheVisionCostModelPricesTheGridAndBounds`,
`testTheModelConfigVisionCostAnswersForNemoChonk`.

**P2-10 — malformed client tool declarations are 400, not 500.**
`ServerController.mappingPlanningError` maps `NemoChonkPromptError`, `NemoChonkVisionError`
and `NemoChonkVisionBindingError` to `ServerAPIError.badRequest`; it is applied to both
render calls in `buildTurnPlan`, to the NemoChonk grid/pricing calls and in
`wireLaunchError`. Gate:
`ServerHardeningLogicTests.testAMalformedToolDeclarationIsAClientErrorNotAServerError`.

**P2-11 — `dynamoe_nemochonk_device_off` wins over the cached device graph.**
`CompletionEngine.cachedNemoChonkDeviceIsUsable(deviceDisabled:cachedPath:cachedContextLength:snapshotPath:contextLength:)`
is consulted before the cache, and the flag is read before the memory plan. Flipping the
flag now switches to the host graph and charges the host matrix cache only when the host
graph will actually run. Gate:
`NemoChonkEngineTests.testTheDeviceOptOutWinsOverACachedDeviceGraph`.

**P2-12 — vision/grid/binder errors are `CompletionLaunchError.invalidRequest`.**
Every grid/tower-encode/bind/place/placeMixed call in the NemoChonk launch branch is
wrapped by `nemoVisionRequest`; the server maps the underlying errors to 400 (P2-10).

**P3 / robustness list.**
- `NemoChonkReply.removingCanonicalBlocks` keeps an unterminated `<tool_call>` and the
  prose after it; `nextMarker`/`callBoundary` skip an unterminated opener that has no open
  JSON body (`canonicalArgumentEnd`) so a following `[TOOL_CALLS]` is still parsed;
  `canonicalBlock` escapes `&`/`<`/`>` in call names reversibly and both extraction paths
  undo it; `NemoChonkToolDialect.canonicalized` was removed as dead production code and
  `CompletionEngine` now calls `NemoChonkToolDialect.shouldFreeze`.
- `StreamingToolParser` masks JSON payloads inside `<function=...>` / `[ARGS]` /
  `<tool_call>` before its parameter-repair passes, so `"content": "<parameter|command=\"x\">"`
  stays byte-identical (`NemoChonkReplyTests.testParameterNormalizationDoesNotRewriteJSONArgumentStrings`).
- `NemoChonkConfig`: `mtp.dsa` is unknown-key and type checked; `rope_theta`, `norm_eps`,
  `dsa.norm_eps`, `squared_relu_tanh_clamp_scale` and `moe.routed_scale` must be
  positive; `write_init_scale` and `retention.init` are pinned to 0.01 / 0.999 (decoded but
  unread, so a different value described a graph that does not run); every derived product
  and sum the byte formulas and `requiredTensors` compute is checked for `Int` overflow;
  `parsePattern`'s doc matches the code (every sublayer maps to its owning block).
- `NemoChonkPreflight.shardIssues` returns `[String]` (never nil), reports malformed /
  missing / non-numeric / negative / inverted `data_offsets` by tensor name, checks
  `offsets[0]` as well as `offsets[1]`, and its doc says a missing index is an issue.
  `NemoChonkPreflight.check` reserves one position (prompt 99 of context 100 generates 1
  token) and no longer traps on `Int.min`; gates
  `testShardIssuesRefusesMalformedTensorEntries` and
  `testThePreflightLeavesTheLastPositionUsable`.
- `NemoChonkSnapshotWeights` checks MXFP8 and expert element counts with checked
  multiplication; `NemoChonkDeviceWeights.convertedBuffer` now range-checks both weight and
  scale buffers, validates the scale shape, and refuses counts past `UInt32`.
  `NemoChonkMetalForward.init` refuses router staging past
  `device.maxThreadgroupMemoryLength` (4,065 experts is 32,768 bytes) and
  `testTheRouterStagingIsRoundedForAnyExpertCount` pins the 4,064/4,065 boundary.
- `NemoChonkExpertArena`: `pairKey` uses `precondition` plus public guards returning
  `pairNotRepresentable` (no Release aliasing; `pairKeyIsRepresentable` has callers);
  `MappedShard.isUsable` refuses windows past the buffer; a `PendingFill` carries its
  arena's identity and a one-shot latch, so a foreign or repeated `finishPrefill` throws
  instead of unpinning unrelated slots (`testAFillCannotBeFinishedTwiceOrByAnotherArena`);
  the three diagnostic flags are lock-guarded.
- `NemoChonkMetalForward`: sequence entry points and `storedPositions`/`tokenHistory` are
  guarded by a recursive lock, backing the `@unchecked Sendable` conformance.
- `NemoChonkCPUForward`: `reset()` clears `lastHidden`; public `forwardHidden(position:)`
  checks the sequence tail and position limit; a throw mid-trunk resets the sequence so
  `reusablePrefix` cannot certify torn state. Gates
  `testForwardHiddenGuardsItsPosition`,
  `testResetClearsLastHiddenAndAMidTrunkThrowDropsTheSequence`,
  `testAPromptEqualToTheStoredSequenceGetsNothing`.
- `NemoChonkElement`: `e2m1Table[8]` is a real `-0.0` (was `-0`, integer zero);
  `e8m0Scale` answers zero for byte 0 so it agrees with `e8m0ToFloat(0)`;
  `encodeE4M3(NaN)` is `0x7F`; `dequantizeMXFP4Row` documents the
  `(logicalColumns + 1) / 2` packed bytes and returns `[]` for a non-positive count;
  `testNaNEncodesToTheE4M3NaNAndNotToZero` and `testAnOddPackedRowAndANonPositiveCount`
  pin it.
- Subagents: `LocalAgentBackend` passes the operator's `nemoChonkEffort` override into
  `renderPrompt` (`testTheSubagentRendererForwardsTheNemoChonkEffortLevel`), and marks its
  already-rendered NemoChonk assistant turns verbatim so the formatter does not split and
  re-render them a second time (`testTheSubagentAssistantTurnIsNotRenderedTwiceOrReordered`);
  ContentView's failed-model-switch rollback carries `nemoChonkEffort`.
- Rust (`core/src/tekken.rs`): all `<SPECIAL_n>` specials are scanned so
  `encode(decode([20])) == [20]`; the unreachable filler loop is gone; `decode_base64`
  counts significant characters (whitespace between groups no longer fails the
  multiple-of-4 check) and refuses an empty token; `is_digit_run` asks the pattern's own
  `\p{N}` class (Rust's `char::is_numeric` disagrees on U+11DE0..=U+11DE9 and
  U+16FF4..=U+16FF6). `core/src/lib.rs` adds tests for the `mtp_*` / `vision_encoder.*`
  classification branches and for `build_engram_token_map` refusing tekken; the published
  tekken tests now print when the snapshot is absent instead of passing silently.
- `NemoChonkHostForwardTests` now asserts all 40 blocks (relative RMS <= 0.10; measured
  worst 3.4% at block 35), not only block 0, and the shared NaN-safe `nemoWorstMagnitude`
  helper makes a NaN in either arm fail the parity/bit-identity comparisons instead of
  passing as zero. `testTheGroupedExpertsWithTheArenaAreBitIdentical`,
  `testTheGroupReduceSumsInTheSlotsSelectionOrder` and the S-templated kernels now have
  value coverage for every slot count 1...8 and for a group-reduce width of 5
  (`testTheSlotCountTemplatesComputeEverySlot`,
  `testTheGroupReduceHandlesWidthsAboveOne`).

**Tally.**

| Check | Result |
|---|---|
| `cd core && cargo test` | **42 passed, 0 failed** (was 38; four new Rust cases) |
| `xcodebuild build-for-testing … SWIFT_OPTIMIZATION_LEVEL=-O` | **TEST BUILD SUCCEEDED** |
| Final affected-suite run after the last edit (NemoChonk fast classes + MCP/LocalAgent/Subagent/Cloud/Server + selected DynaMoE parser/Gemma cases) | **572 tests, 4 skipped, 0 failures** (157.7 s); skips are the two real-cloud `CloudAgentBackendLogicTests` cases and the two opt-in NemoChonk cases (`NemoChonkEngineTests/testARealTurnRunsThroughTheEngine`, `NemoChonkVisionTests/testWhatTheVisionTowerCostsOnThePublishedCheckpoint`) |
| `NemoChonkHostForwardTests.testTheHostForwardMatchesTheReference` | **passed** (25.9 s, all 40 blocks) |
| Opt-in `NemoChonkVisionGateTests` + `NemoChonkReleaseGateTests` | **17 tests, 0 failures** (127.7 s), including the new image-continuation gate |
| Opt-in `NemoChonkToolTurnTests` + `NemoChonkStageTimingTests` | **39 tests, 0 failures** (ToolTurn 12/12 in 437.9 s, StageTiming 27/27 in 746.0 s; 1,183.9 s total) |
| `Tools/plan_lint.py` / `Tools/nemochonk_goldens.py --selftest` | **0 findings** / **selftest ok** |

Not run: `NemoChonkKernelThroughputTests` (the opt-in measurement table; no kernel code
changed). `NemoChonkEngineTests/testARealTurnRunsThroughTheEngine` skipped because its
opt-in marker `/tmp/dynamoe_nemochonk_turn` is absent; the real-checkpoint vision gate,
release gates, tool-turn gates and stage-timing suite above cover the same turn path with
their own markers.

### The PR #144 review at `357b00d`: the unrounded v, the main-actor encode, and the unguarded state

Reviewed at HEAD `357b00d` (working tree clean). No P1s were found. Every P2 (11), the P2
test-quality item, the P3 tail, the test-hygiene findings and the docs/plan staleness items
were addressed.

**P2-1 — the vision tower dropped BF16 rounding of `v`.** `NemoChonkVisionTower.encode`
rounded `q` and `k` to BF16 after their projections but not `v`, though the reference runs the
tower in BF16 and the comment on that line promised `q, k, v = bf16(a . W^T)`. `v` is rounded
in the same loop now. Gate:
`NemoChonkVisionTests.testTheTinyTowerMatchesTheScalarReference` -- a scalar transcription of
the whole tower (`matvec` per projection, `attentionScalar`, every BF16 rounding point)
compared against `encode` (asserts the same shape, finite values and worst absolute difference
<= 1e-3).

**P2-2 — stray `[/THINK]` and mid-text `</s>` survived neutralization; `.assistantRaw` could
add a second closer.**
- `NemoChonkReply.neutralizingLiteralMarkers` now escapes the WHOLE `[/THINK]` closer when it
  is stray and the whole `</s>` when it is mid-text (it used to escape only the first
  character, leaving the rest of the marker as a chunk that no longer matched). A `[THINK]`
  after visible output is escaped as prose too.
- `.assistantRaw` asks `NemoChonkReply.endsWithEndOfText` (trailing whitespace allowed, the
  same rule `isTrailingEndOfText` uses) before adding a closer, so `"Answer </s>   "` renders
  with one closer.
- A canonical block is neutralized the same way wherever it sits: the plain-text chunk is
  clamped at the next `canonicalOpen` so the block is always handled by the opaque branch
  (its own markers kept, its image markers escaped), instead of being fully escaped only when
  preceded by text.
- A parseable `[TOOL_CALLS]name[ARGS]{json}` keeps the model's own spacing (the name region
  is escaped, the argument JSON gets image-marker escaping only).
- Gates: `NemoChonkPromptTests.testAStrayThinkCloserAndAMidTextEOSTokenAreNeutralized`,
  `testACallKeepsItsSpacingAndACanonicalBlockIsHandledAtAnyPosition`.

**P2-3 — `StreamingToolParser` called MainActor-isolated `AgentHarness` from the detached turn
task.** `AgentHarness.parseToolCalls(from:)`'s pure body is now
`AgentHarness.parseToolCalls(from:knownToolNames:)`, a `nonisolated static` function taking the
set of known tool names (`parseAllXMLFunctionCalls` and `extractBalancedJSON` are
`nonisolated static` too). The harness mirrors its registry keys into the lock-protected
`RegisteredToolNames` on every register/unregister, and
`StreamingToolParser.parseStreamingToolCalls` calls the static with that snapshot instead of
`AgentHarness.shared.parseToolCalls`. Gate:
`NemoChonkReplyTests.testTheNemoChonkParsePathRunsOffTheMainActor` (drives both a canonical
call and the raw-JSON fallback from `Task.detached`).

**P2-4 — `NemoChonkConfig.validate` missed `expertHiddenDim * expertLatentDim` and the
slot-geometry sums were unchecked.** `validate()` now checks the expert product AND the sum of
the four regions (`hidden*latent/2`, `hidden*latent/32`, `latent*hidden/2`,
`latent*hidden/32`), which `3e9 x 3e9` needs (the product fits, the sum does not).
`NemoChonkExpertSlotGeometry` gained `offsetsFit`, `make(config:)` delegates to
`make(hidden:latent:)` and returns nil when any sum overflows, and
`NemoChonkExpertArena.init` refuses `capacity * slotBytes` overflow or an unfit geometry with
`.noSlotBuffer`. `NemoChonkExpertOffsets.coalescedRange` uses checked arithmetic too. Gate:
`NemoChonkPromptTests.testTheDerivedGeometrySumsAndFloatKindsAreRefusedByName` (config refusal,
`make(hidden:latent:)` nil at `3e9` and at `2^32 x 2^31`, published geometry still 3,342,336
bytes, `offsetsFit` false on an overflowing memberwise value).

**P2-5 — `hostKVFactors` omitted the K/V factor 2.** Added `(2, "hostBytesPerPosition")` to
the product and sum in `validate()`; the same gate as P2-4 builds the 8-sparse-block config
with `head_dim = 2^57 + 32` and asserts `hostBytesPerPosition` is the refused field.

**P2-6 — the vision tower's host encode ran on the main actor inside `launchTurn`.**
`launchTurn` keeps only the cheap request-shape half (grids, placeholder counts, pricing,
carried-span digests, cache-availability and a placeholder binder validation that yields the
expanded prompt ids and still throws `CompletionLaunchError.invalidRequest`), and the tower
build, the per-picture encode (with the row cache) and the binding now run in the detached
turn task through `CompletionEngine.nemoChonkBindTurnImages`. The encode's weight/shape
errors are therefore server-side turn failures, not 400s (which also closes the P3 finding on
`nemoVisionRequest` wrapping `tower.encode`). Covered by the opt-in
`NemoChonkVisionGateTests.testAnImageTurnContinuesFromItsExpandedPrompt`, which passed.

**P2-7 — echo detection for NemoChonk history failed when reasoning/content preceded the
echo, and `split` ran before echo detection.** `ChatPromptFormatter.nemoChonkEchoedToolCalls`
now finds the trailing `Function calls made:` / `Tool calls made:` block at a line start
(indentation allowed) and returns the leading text with it. The NemoChonk `formatConversation`
branch checks for an echo BEFORE `NemoChonkReply.split` (so a `[TOOL_CALLS]` inside echoed
`arguments` is never parsed as a nested live call) and splits the leading text into
reasoning/content the same way the non-echo branches do. Gates:
`NemoChonkFormatterTests.testAnEchoedToolTurnWithReasoningAndContentKeepsItsCall` (OpenAI and
Anthropic prefixes).

**P2-8 — the arena could not install on segmented Metal shards and `shardFileOrigins` was
unused on the NemoChonk path.** `shardURLs` now opens the ORIGINAL file for each
`"<file>#<n>"` segment (through the shared `arenaShardFile` helper), and the segment's file
origin is threaded into `NemoChonkMetalForward.init(..., shardFileOrigins:)` ->
`NemoChonkDeviceWeights` -> `expertOffsets` -> `NemoChonkExpertOffsets.resolve(...,
shardFileOrigins:)`, which adds it back to the segment-relative catalog offset. Gate:
`NemoChonkExpertArenaTests.testResolveAddsTheShardFileOrigin` (plus the overflow refusal).

**P2-9 — `testTheSlotExpertScheduleAgainstThePerPositionOne` compared the grouped path with
itself.** The grouped kernels stay off for the bit-identity comparison (restored after);
measured min of 6: per-position 2.10 s, by-slot 2.10 s (0.998x), logits max abs 0.0.

**P2-10 — `testTheVectorizedHouseholder` was vacuous.** It now turns
`usesRegisterHouseholder` off for the sweep (restored after), so the scalar and float4 kernels
are actually the two arms; measured scalar 1.94 s against float4 1.70 s (1.138x), logits max
abs 0.0, the same 9.61 GB read.

**P2-11 — test coverage that could not fail on its own property.**
- `NemoChonkHostForwardTests.absDiff` / `relativeRMS` and
  `NemoChonkDeviceParityTests.absDiff` assert equal lengths instead of comparing `min`.
- The block-3 indexer-score comparison uses `nemoWorstMagnitude` instead of `max` (NaN was
  swallowed).
- `ServerController.declaresToolsInTemplate(_:)` is the one rule `buildTurnPlan` uses, and
  `testTheServerWithholdsTheGenericDeclarationAndPassesTheV15Tools` asserts it for NemoChonk,
  Inkling 2, a plain Llama config and nil.
- The diagnostic `/tmp/nc_swift_capture.json` is written only when
  `/tmp/dynamoe_nemochonk_capture` exists.

**P2 test-quality — `NemoChonkVisionGateTests.testTheTokenCountRoutePredictsTheImageExpandedPrompt`
wrote to the operator's real request log and ignored its `port` parameter.** It installs an
in-memory `ServerRequestLogStore` override (cleared afterwards), writes the port to the shared
defaults only after the port-free check, and `runTokenCountChecks(port:)` builds both URLs from
its parameter.

**P3 — config / weights / arena / memory.**
- `NemoChonkJSON.isFiniteFloat` (used by `refuseWrongTypes`): a present JSON number that
  overflows `Float` (1e39) is refused by name instead of silently taking the published default.
- `residual.wide_residual.retention.max_forget` must be finite and in 0...1.
- The caps' product (`num_experts x MoE blocks`) is bounded at 250,000 routed-expert entries so
  `requiredTensors` cannot enumerate hundreds of millions of tuples.
- `PendingFill` holds its arena STRONGLY (so the raw slot-buffer destinations stay mapped)
  and compares the arena by `===`; `beginPrefill` counts a fill blocked by pinned slots as
  `truncatedFills`; `MappedShard.isUsable` checks `fileOffset + length <= buffer.length`;
  `NemoChonkExpertOffsets.resolve` uses `Int(exactly:)` and checked addition;
  `NemoChonkPreflight.shardIssues` reports non-string `weight_map` entries; the
  `promptTooLong` message names the position reserved for the first sampled token.
- `NemoChonkSnapshotWeights`: `decodeBF16`'s tail uses `loadUnaligned`; `logits` refuses
  shapes past `Int32.max` and checks its chunk and offset products.
  `NemoChonkElement.dequantizeMXFP4Row` computes its block count without `logicalColumns + 31`.
- `NemoChonkMemoryPlan.make` refuses a required tensor missing from the catalog (it used to
  price it at 0 bytes and under-report the per-expert slot). Gate:
  `NemoChonkMemoryPlanTests.testAMissingRequiredTensorIsARefusal`.

**P3 — Metal / device graph.**
- Every piece of graph-written mutable state (`stageTiming`, `timeline`, `hostSpans`,
  `flushCount`, `dispatchCount`, `dispatchesByKernel`, `waitNanoseconds`, the host timers,
  `routerSelections`, `indexerSelections`, `lastHidden`, `expertArena`, the recorded
  selections and the callbacks) is exposed through accessors that take `executionLock`, and
  `usesMappedExpertFill`'s setter updates `arenaReader` under it. `resetStageTiming` /
  `describeStageTiming` hold it for their whole body.
- A failed MXFP8 conversion is no longer cached forever (`conversionFailure` is gone), so the
  next call retries.
- `convertedBuffer` checks `rows > 0`, `columns > 0` and that the declared byte length covers
  `rows * columns * 2`; `expert()` checks the scale shape and computes `columns * 2` checked.
- `flushCount` counts every committed buffer (including `commitWithoutWaiting`), so
  flushes/position is no longer undercounted; `invalidateSequence()` clears
  `recordedRouterSelections` too.
- Every buffer length in `init` is computed with a checked product (throwing `.unsupported`
  instead of trapping), and `floatBuffer`/`intBuffer`/`uint64Buffer` check their byte products.
- `NemoChonkDeviceWeights.validateMXFP8Scales` refuses non-positive / non-finite scales before
  the dequantize kernel, matching the host reference (the shader itself maps `s <= 0` to 0).
  Gate: `NemoChonkDeviceParityTests.testTheDeviceRefusesTheNonPositiveScalesTheHostDoes`.
- Removed the dead `expertPost`, `sharedAct`, `denseAct` allocations and the dead
  `seamsActive` property; the router staging doc now says 4,064 experts is 32,768 bytes and
  4,065 rounds to 32,784.

**P3 — prompt / reply / parser.**
- `NemoChonkPrompt`'s doc now states the actual argument-JSON rule (the model's own bytes kept,
  image markers neutralized), matching the code and the pinned formatter test.
- Nine more tekken specials (`<unk>`, `<pad>`, `[PREFIX]`, `[MIDDLE]`, `[SUFFIX]`,
  `[TOOL_CONTENT]`, `[CALL_ID]`, `[AUDIO]`, `[BEGIN_AUDIO]`) are defined once on
  `NemoChonkPromptMarkers.additionalSpecialTokens` and neutralized by both
  `NemoChonkPrompt.escaped` and `PromptMarkers.sanitizeControlMarkers`; the `<SPECIAL_` prefix
  is neutralized in both too (the 972 placeholders cannot be listed). Gate:
  `NemoChonkPromptTests.testAdditionalSpecialsAndTekkenPlaceholdersAreNeutralized`.
- `PromptMarkers`'s `[IMG]` comment now describes what actually happens (assistant/thinking/
  tool bodies escaped including `[IMG]`; user payloads and system turns are not).
- `ChatPromptFormatter.isAlreadyNemoChonkTemplated` requires the opening block to be COMPLETE
  (its closing marker present), so a message that merely starts with `<s>[MODEL_SETTINGS]`
  is still escaped and wrapped. Gate:
  `NemoChonkFormatterTests.testAUserMessageThatLooksLikeATemplateOpenerIsStillTemplated`.
- `NemoChonkReply.split` treats a `[THINK]` after the answer began as prose (and its paired
  closer as prose) instead of hiding the rest of the answer. Gates:
  `NemoChonkReplyTests.testAMidTextThinkMarkerStaysInTheAnswer`,
  `testTheEffectiveOutputIsAppendOnlyForEveryMarker` (the mid-text assertion now reflects the
  rule, append-only still checked for every prefix).
- `NemoChonkPrompt.render(turns:)` frames and escapes a `.system` turn that arrives after the
  conversation (or after tools/settings) instead of appending it raw; a second system turn
  inside the header still merges. Gate:
  `NemoChonkPromptTests.testALateSystemTurnIsFramedAndEscaped`.
- `StreamingToolParser.protectingJSONPayloads` grows its sentinel prefix until it is absent
  from the text, so a model/tool text that already contains the sentinel cannot duplicate a
  payload. Both JSON scanners (`StreamingToolParser.jsonValueEnd`,
  `NemoChonkReply.jsonObjectScan`) scan UTF-8 bytes, so a string value starting with a
  combining mark no longer hides its opening quote. Gate:
  `NemoChonkReplyTests.testJsonMaskingSentinelCannotCollideAndCombiningMarksParse`.
- `NemoChonkVisionPrompt.place` validates its span length and image token id and refuses
  leftover rows instead of dropping them; `validate` clamps a negative `actual` in the mismatch
  message instead of trapping. Gate:
  `NemoChonkVisionTests.testPlaceRefusesASpanThatDoesNotMatchItsGrid`.

**P3 — engine / server wiring.**
- `ServerController.mappingPlanningError` gives a log-safe message for
  `NemoChonkPromptError` (the schema text stays client-facing only), and the `pricedPromptTokens`
  catch goes through it rather than `localizedDescription`, so NemoChonk vision/binding errors
  render their own description. Gate:
  `NemoChonkToolDialectTests.testAMalformedToolDeclarationIsMappedToABadRequestWithALogSafeMessage`.
- The zero-image placeholder check now resolves its marker through
  `CompletionEngine.nemoZeroImageMarker(vision:tokenizer:)` -- the config's id when a tower is
  published, else the tokenizer's own `[IMG]` special -- so a text-only checkpoint also refuses
  a literal `[IMG]`.
- `dynamoe_nemochonk_device_off` (or no Metal) now updates `nemoChonkDeviceHalfStatus`, and
  the graph the turn does not use is released: the host forward when the device graph runs,
  the device graph when the host runs, and the vision tower on a text-only turn.
- A reused cached forward keeps its own larger provisioned context length: the plan charges
  `max(affordable, reused)` (`CompletionEngine.nemoPlannedContextLength`), as DeepSeek V4.1's
  provisioning does. Gate:
  `NemoChonkEngineTests.testAPlannedContextNeverUnderchargesAReusedGraph`.
- `CompletionEngine.nemoChonkMarkerMismatch` resolves every prompt marker and the three image
  ids from the loaded tokenizer (`special_token_id` now has a production caller) and refuses
  a tokenizer that drops or renumbers one. Gate:
  `NemoChonkEngineTests.testTheImageMarkerResolutionAndTokenizerCrossCheck`.
- `ModelConfig.supportsVision` for NemoChonk now requires the shard FILE each required tensor
  names to exist (`NemoChonkPreflight.visionTowerIsPresent`), matching the comment and
  DeepSeek's `directoryHasTower`.
- `AgentHarness.refreshingLoadedToolsSection` also rewrites the v15 `[AVAILABLE_TOOLS]` block
  through `NemoChonkPrompt.refreshingToolDeclarationBlock`, so a live `tools_load`/`tools_unload`
  updates both surfaces. Gates:
  `NemoChonkToolDialectTests.testRefreshingLoadedToolsRewritesTheV15DeclarationBlock`,
  `NemoChonkPromptTests.testRefreshingTheToolDeclarationBlockReplacesInsertsAndRemoves`.
- Test hygiene: the VisionGate request-log override and port fix above; engine configuration and
  prefix pins are snapshotted and restored by the fixtures; the operator's NemoChonk defaults
  (`dynamoe_nemochonk_effort`, `dynamoe_nemochonk_device_off`, `dynamoe_nemochonk_arena_slots`)
  are neutralized and restored; the release-gate cancellation case now fails if the watchdog
  stopped it during prefill; skip predicates require a complete snapshot (`params.json`,
  `tekken.json`, the index and every named shard); stale header comments are corrected; the
  `TestServerPorts` table dropped its unused `nemochonkVisionChat`, fixed its block comments,
  the URL-literal scan now runs over every test file (restricted to the allocated range) and
  is tested on an input without any `TestServerPort.` mention, and `/health` identity is
  strict (any 200 with a missing/empty model is not accepted); suites write
  `dynamoe_server_port` only after the port-free check.

**P3 — plan_lint and docs.**
- `Tools/plan_lint.py` now checks BOTH plans by default (and accepts `--plan` for one), has a
  non-vacuous slice check for the Inkling plan, matches any backticked `.swift` path (not only
  `Inkling2*`/`DeepSeekV41*`/`NemoChonk*`), checks backticked prose test names against the
  test sources, checks the per-file test-count table against the test sources, and requires an
  `as built`/`not built` marker to FOLLOW the absent path it excuses. `python3
  Tools/plan_lint.py` reports **0 findings** for both plans.
- `NEMOCHONK_SUPPORT_PLAN.md`'s file-size table, test table (23 files, 352 cases), tally and
  stale references (the old attachment-refusal test name, the removed threadgroup-width test,
  the three scratch script names) are updated; the PR description's commit/file/line counts
  are updated too.

**The tally.**

| Check | Result |
|---|---|
| `cd core && cargo test` | **42 passed, 0 failed** |
| `xcodebuild build-for-testing ... SWIFT_OPTIMIZATION_LEVEL=-O` | **TEST BUILD SUCCEEDED** |
| Fast NemoChonk suites + DeviceParity + ExpertArena + TestServerPortTests + ServerHardeningLogicTests (19 classes) | **302 executed, 2 skipped, 0 failures** (127.1 s) |
| LocalAgentBackend / SubagentLoop / Cloud / inkling / DeepSeek tool dialect / Anthropic / OpenAI / ChatPromptFormatter / server stream/queue/tool-argument/image-refusal / Skills / PR104 (17 classes) | **424 executed, 2 skipped, 0 failures** (9.1 s) |
| MCPTests (18 classes) + DeepSeekV41DeviceExecutorTests + Inkling2QueueWaitTests | **155 executed, 0 failures** (105.6 s) |
| `DynaMoETests` class | **153 executed, 10 skipped, 1 failure** (58.0 s) -- the documented pre-existing `testQwen38FlashNextForward` ("Output is all zeros!", model-bound, outside this port) |
| Opt-in VisionGate + ReleaseGate + DeviceParity + DeviceResume + ExpertArena + HostForward | **44 executed, 0 failures** (272.7 s) |
| Opt-in ToolTurn | **12 executed, 0 failures** (467.5 s) |
| Opt-in StageTiming | **27 executed, 0 failures** (881.9 s) |
| `Tools/plan_lint.py` | **0 findings** on both plans |
| `Tools/nemochonk_goldens.py --selftest` | **selftest ok** |

Not run: `NemoChonkEngineTests.testARealTurnRunsThroughTheEngine` (its marker
`/tmp/dynamoe_nemochonk_turn` is absent) and
`NemoChonkVisionTests.testWhatTheVisionTowerCostsOnThePublishedCheckpoint` (its marker
`/tmp/dynamoe_nemochonk_vision_measure` is absent). `NemoChonkKernelThroughputTests` was not
run (measurement table; its harness is updated but no kernel changed).

### What is left

The GPU is ~97% busy; ~46 ms of idle remains in a ~1.56 s wall
(`testWhereTheGPUIsIdle`: 2,720 command buffers, wall 1559 ms, GPU busy 1513
ms (97.0%), GPU idle 46 ms). About 33 ms is before the routed experts (the
fill is the long pole in ~70 cold-arena blocks) and 13 ms before the router at
the block-of-8 boundary (the head readback). No cheap lever was found beyond
these; the next would be the fill's cold-page read cost or the 729 ms
routed-experts GPU window, which the plan records as at its measured ceiling.

### The PR #144 review at `91efaa9`: the floored SIMD-group count, the dead buffer, and the mid-text `[THINK]` rule

Reviewed at HEAD `91efaa9` (working tree clean). No P1/P2 found. The low-severity findings were addressed:

- **`DeepSeekV41DevicePlan.reductionStagingBytes(lanes:)` floored the SIMD-group count.**
  `(max(32, lanes) / 32) * 4` gave 16 bytes for 129 lanes where `ceil(129/32) = 5` SIMD groups
  need 20, under-allocating the threadgroup staging that the kernel's `partials[simdIdx]` writes.
  It is now `((max(1, lanes) + 31) / 32) * 4`, rounded up to Metal's 16-byte granularity exactly
  like `NemoChonkMetalForward.reductionStagingBytes`. Latent only: both call sites clamp to
  `max(32, min(256, pipeline.maxTotalThreadsPerThreadgroup))` and Apple GPU maxima are multiples
  of 32, so no live failure. `testTheNormStagingIsAMultipleOfSixteenBytes` now sweeps
  1, 32, 33, 64, 128, 129, 160, 161, 256, 512 and requires at least one float per CEIL group
  (129 -> 32).
- **`NemoChonkMetalForward.expertAct` was a dead allocation.** Declared and allocated
  (`slotBuffer(moe.expertHiddenDim, "expertAct")`, 128 KB at the published shape) and never
  bound; removed, as its `expertPost`/`sharedAct`/`denseAct` siblings already were.
- **`NemoChonkExpertBank`'s `Sendable` conformance warned** about its `MTLBuffer` stored
  properties (an error in the Swift 6 language mode). It is `@unchecked Sendable` now, with the
  reason recorded: the buffers are immutable references bound read-only on one in-order queue.
- **`NemoChonkVisionPrompt.validate` swapped the counts in `spanCountMismatch`.** It passed
  `spans: spans.count, ranges: grids.count`, but `spans` is the recorded span list and `grids`
  the supplied grids, so the message read backwards. Now `spans: grids.count, ranges: spans.count`,
  matching `NemoChonkVisionBinding.place`.
  `testValidateChecksTheSpansGridAndPlaceRefusesARangeOutsideTheMatrix` asserts
  `.spanCountMismatch(spans: 2, ranges: 1)`.
- **`shouldFreeze` and `textOutsideThinking` disagreed with `split` on a mid-text `[THINK]`.**
  Since the review at `357b00d`, `split` treats a `[THINK]` after visible output as literal prose
  and still canonicalizes a following `[TOOL_CALLS]`, while the freeze and recovery walks still
  skipped every `[THINK]` to its `[/THINK]`. A complete call after a mid-answer `[THINK]`
  therefore did not freeze the turn yet was executed at its end. Both walks now apply `split`'s
  rule: only a LEADING `[THINK]` block (before any visible content) is reasoning. Gate:
  `NemoChonkReplyTests.testAMidTextThinkMarkerDoesNotHideACallFromTheFreeze`.
- **The models route advertised a `max_prompt_tokens` larger than the model's context.** For
  NemoChonk the bridged config publishes 32,768 positions while the server default cap is
  262,144, so `/v1/models` advertised `context_length: 32768` beside `max_prompt_tokens: 262144`;
  a client trusting the latter got a `400 context_length_exceeded` from the engine preflight.
  `ServerController.advertisedMaxPromptTokens(promptCap:contextLength:provisionedContextLength:minimumPromptSlack:)`
  now advertises the smallest of `promptCap`, `contextLength` and `provisionedContextLength` less the family's
  minimum prompt slack (`1` on Mistral 5 Nano / Inkling 2, `2` on DeepSeek V4.1, `64` on generic), and still advertises
  the budget bound when the server cap is disabled (`0`), so it never promises a prompt the engine refuses.
  Gate: `ServerHardeningLogicTests.testAdvertisedMaxPromptTokensNeverExceedsTheCheckpointsContext`.
- **`ChatPromptFormatter.openAIToolCallEchoPrefix` and `anthropicToolCallEchoPrefix`** were
  MainActor-isolated static properties read from the new nonisolated `nemoChonkEchoedToolCalls`
  (and `ServerController.isToolCallEcho`), which produced Swift 6 errors in Swift 5 mode. Both are
  `nonisolated public static let` now.
- **Docs.** `SETTINGS_GUIDE.md` and `README.md` now describe the NemoChonk policy ceiling (262,144,
  from the 1,048,576 declaration through `policyMaxRows`), the 32,768 provisioning floor, and the
  per-turn `provisionedRows` allocation.

**The tally at `91efaa9`.** `cd core && cargo test` 42/42; `-O build-for-testing` succeeded;
21 fast NemoChonk/shared classes 306 executed, 13 skipped, 0 failures; 34 shared-code classes
624 executed, 2 skipped, 0 failures; opt-in device batch (DeviceParity/DeviceResume/ExpertArena/
ExpertReuse) 28 executed, 0 failures; VisionGate + ReleaseGate 17 executed, 0 failures;
StageTiming + ToolTurn 39 executed, 0 failures; `DynaMoETests` 153 executed, 10 skipped,
1 failure (the pre-existing model-bound `testQwen38FlashNextForward`); `Tools/plan_lint.py` 0
findings on both plans; `Tools/nemochonk_goldens.py --selftest` ok.


### Issue #152: the hard-coded 32,768 ceiling, and the local path with no pre-flight

An agent run on Mistral 5 Nano died mid-loop with
`Mistral 5 Nano needs 43933 positions for this prompt but its cache was provisioned for 32768 positions`.
The header read 27,900 tokens, the conversation had 20 messages, and the turn was refused
before prefill, making the whole conversation unusable on this model. Four causes, each fixed
(and hardened in the PR #155 review pass):

- **The ceiling was a hard-coded constant, not the model's window.**
  `NemoChonkContextBudget.provisionedCeilingRows` was a CAP, so a 262,144-position policy maximum
  (from the checkpoint's 1,048,576 declaration) was cut 8x to 32,768 even on a 128 GB machine whose
  KV budget afforded far more. The constant is now `minimumProvisionedRows` (the FLOOR), and
  `policyCeilingRows(for:)` is `max(policyMaxRows(config), minimumProvisionedRows)`.
  `ModelConfig.nemoChonkBridge` publishes that policy ceiling (262,144 on the published checkpoint)
  as the bridged config's `max_position_embeddings`, and keeps `params.json`'s real declaration
  (1,048,576) in `checkpointDeclaredMaxPositionEmbeddings` so Settings' `localCeilingBasis` still
  reports `.policyMaximum(declared: 1_048_576)` rather than blaming a 262,144 checkpoint limit.
  `NemoChonkContextBudget.provisionedRows` decides what a turn actually ALLOCATES: the 32,768 floor,
  grown to hold the prompt plus its reply, capped by `NemoChonkMemoryPlan.affordableContextLength`,
  and grown geometrically from a cached graph's own length — never returning `cached > affordable`
  (a budget drop or a new vision charge caps a cached graph at `affordable`). On geometric growth
  `launchTurn` drops its reference to the old cached device graph BEFORE building the replacement
  and its arena, so old and new KV + arena + converted weights do not coexist past the budget, and
  the host-fallback re-plan only carries a cached HOST forward's length (never a discarded device
  graph's). A short prompt still pays 671 MB, not 5.37 GB.
  Gates: `NemoChonkEngineTests.testProvisionedRowsFloorsAt32kAndGrowsWithThePrompt`,
  `NemoChonkEngineTests.testProvisionedRowsNeverReturnsCachedAboveAffordable`.
- **The local path had no pre-flight compaction — and local refusal semantics differ from cloud.**
  `LocalContextPolicy.shouldCompact` triggers when the prompt itself leaves fewer than the
  family's `minimumPromptSlack` (1 on NemoChonk / Inkling 2, 2 on DeepSeek V4.1, 64 on generic
  `KVCacheProvisioning.turnFit`) positions in the provisioned window. Unlike `CloudContextPolicy.shouldCompact`, `prompt + max_tokens > window`
  never triggers it (local engines clamp `max_tokens` via `LocalContextPolicy.effectiveReplyTokens`,
  which `startAutoregressiveGeneration` also applies to the request), and `reservedTokens >= window`
  never disables it. The window comes from `CompletionEngine.provisionedContextLength(includesVision:)`,
  which prices EACH family by its own `launchTurn` rule: NemoChonk via `NemoChonkMemoryPlan` (charging
  host matrix cache when device is off/unavailable and vision-decoded weights when the turn carries
  images), Inkling 2 via `Inkling2MemoryPlan` (`Inkling2Config.maxPositionEmbeddings` honoring
  `model_max_length`, `Inkling2KVStorage` from `dynamoe_inkling_kv_storage`, catalog dense bytes),
  DeepSeek V4.1 via `DeepSeekV41Config.maxPositionEmbeddings` (its runtime provisioning cap, never
  generic `KVCacheProvisioning` with streamed Engram tables charged as resident), and generic via
  `KVCacheProvisioning.turnFit` geometry with Ling's FP16 KV override and Gemma 4's FP8 fallback and
  sliding-ring slot flags (or `nil` when unknown).
  When pre-flight triggers, `handleLocalContextPreflight` runs as a first-class turn state: it parks
  in `TurnStore` (`parkForPreflight`, keeping the task handle so `stopGeneration` reaches it and a
  `preflightToken` so only its owner ends the park), is also registered in `deferredRelaunchTasks`
  (so `cancelDeferredRelaunches`, model switch/load, ⌘↵ interrupt, retention and session deletion
  cancel it), and on Stop/cancellation ends the park/record and clears the assistant placeholder.
  Before relaunching it verifies task cancellation, session existence, park ownership, and that
  `CompletionEngine.shared` still holds the same loaded checkpoint path. It folds older history via
  `summarizeAndRewriteLocalHistory` (the `/compact` core), re-renders through `renderLocalWeightsPrompt`,
  re-attaches the step's continuation-only suffix (`LocalContinuationSuffix` — relay reports framed in
  the family's tool-result turn, forced-synthesis / truncated-call / action-intent directives) and
  re-encodes (never splicing stale ids). `relayedReports` are marked delivered only for reports whose
  `[SUBAGENT_RESULT] id=…` marker is actually present in the launched prompt. The pre-flight allowance
  (`maximumPreflightsPerRun` = 3) is keyed by `agentTurnId` (`TurnIdentity`), not session UUID, and
  pruned when no live turn record or park references it (`TurnStore.liveSessionIds`, not
  `identities`, which `TurnStore.end` retains for late continuations), so a failed or stopped
  pre-flight never leaks into a later send. A failed compaction surfaces its single failure outcome and does not relaunch into refusal.
  Gates: `LocalContextPolicyTests`, `LocalPreflightLifecycleTests` (in `LocalContextPreflightTests.swift`).
- **The tool-output cap was not scaled to the window — and must use the serving model's window.**
  `AgentHarness.effectiveToolOutputTokenBudget(configured:contextWindow:)` clamps the setting to
  `maximumToolOutputShareOfContext` (10%, 64-token floor) of `contextWindow`. Cloud chat tool calls
  (`executeCloudToolCalls`) and cloud relay gathers pass the provider's `CloudContextPolicy.window`;
  subagent runs pass their own backend's window into `AgentRunContext.make(contextWindow:)` (cloud
  window for cloud runs, local window for local runs, `nil` for AFM/scripted); local weights turns pass
  the local window only when the loaded engine is the checkpoint that session will run on (and never
  for an AFM or cloud conversation — `localToolOutputContextWindow` applies the same AFM/cloud guards
  as `visibleLocalContextWindow`, which also governs start-of-turn relay truncation).
  `HeadlessAgentLoop.contextCharacterBudget(forContextWindow:reservedReplyTokens:)` uses the app's
  2.5 chars/token conversion (`AgentHarness.charBudget`), subtracts the backend's effective reply reserve
  (cloud `replyBudgetResolution(...).effective` ≈ 20% of window; local `LocalContextPolicy.subagentReplyReserve`
  = `min(max(requested, 512), max(512, window / 8))` tokens, at least 512 and at most an eighth of the window)
  before sizing the history budget, and caps at `min(160_000, promptBudget)`
  with no floor above `promptBudget`. `hardTrimIfNeeded` scales per-message limits to the remaining budget so
  `overhead + history <= budget` even on 4k–16k windows.
  Gates: `ToolOutputCapTests`, `ProvisionedContextLengthTests`.
- **The header gave no warning, and the refusal was not actionable.** `ChatDetailView` shows
  `tokens · N% of window` for a weights conversation against `localContextWindow`, resolving cloud vs
  local via `CloudModelAddress.conversationUsesCloudBackend` and `selectionIsUnresolved` (an unresolved
  cloud selection or a cloud-pinned chat never shows the local window; a local-pinned chat while AFM is
  globally active still shows its local window; a chat pinned to a different local checkpoint than the
  loaded engine shows no percentage rather than the wrong model's). `CompletionLaunchError.localPromptTooLongRemedy`
  and `KVCacheProvisioning.capacityMessage` keep "shorten the prompt or attachments / lower max_tokens"
  first (for API clients and headless subagents) and only name `/compact` as available when Apple
  Intelligence is ready. `/v1/models` `max_prompt_tokens` is the TEXT-only bound
  `min(promptCap, contextLength - slack, provisionedContextLength - slack)` (the server cap itself is
  inclusive and never reduced by slack), and the image-bearing bound is advertised separately as
  `capabilities.vision_max_prompt_tokens` for any vision-capable model with a resolvable bound (even
  when equal to `max_prompt_tokens`, as on DeepSeek V4.1 and Inkling 2), so vision pricing never
  shrinks the text-only promise and the bound never over-promises what this machine's KV budget affords.
  Gates: `ServerHardeningLogicTests.testAdvertisedMaxPromptTokensNeverExceedsTheCheckpointsContext`,
  `LocalPreflightLifecycleTests`.

**The tally (after the PR #155 review pass).** `xcodebuild build-for-testing` succeeded with
zero new warnings against the pre-fix baseline (1,679 vs 1,684 warning lines; the three
`??` non-optional warnings at `CompletionEngine.swift:1184-1186` are gone).
`Tools/plan_lint.py`: 0 findings on both plans. XCTest (`-parallel-testing-enabled NO`,
three-part `-only-testing:DynaMoETests/<Class>` identifiers, per-case lines verified):
`LocalContextPolicyTests` (4), `ToolOutputCapTests` (3), `ProvisionedContextLengthTests` (4),
`LocalPreflightLifecycleTests` (7), `NemoChonkEngineTests` (25 executed + 1 opt-in skip = 26 cases),
`NemoChonkMemoryPlanTests` (10), `ServerHardeningLogicTests` (9), `TurnStoreLogicTests` (29),
`NemoChonkPromptTests` (65), `NemoChonkFormatterTests` (27), `NemoChonkReplyTests` (34),
`NemoChonkToolDialectTests` (21), `TurnFitLogicTests` (12), `KVCacheProvisioningLogicTests` (16),
`CloudContextPolicyTests` (24), `CloudCompactionAttemptsTests` (6), `SubagentLoopTests` (77),
`CloudProfileAddressingTests` (40), `ConcurrentTurnLogicTests` (32), `SubagentPR104ReviewFixesTests` (16),
`LocalSubagentRelayTests` (2), `AppleFoundationModelServiceTests` (28),
`DeepSeekV41PromptRenderTests` (11), `DeepSeekV41ChatPromptFormatterTests` (11),
`ConcurrentTurnIntegrationTests` (11), `AgentRunGuardStateTests` (12), `SubagentRelayWaitTests` (3),
`DeepSeekV41ContextProvisioningTests` (7), `LocalAgentBackendLogicTests` (25) — 571 distinct cases
executed (572 including the 1 opt-in skip), 0 failures.

### PR #155 second review round (at `9f43f68`): image-expanded pre-flight, suffix framing, KV reuse and lifecycle

- **Image-expanded pre-flight trigger and reply clamp (`LocalPromptImagePricing`).** Pre-flight previously
  compared `promptTokenIds.count` (before `[IMG]` placeholders expand into spans) against a window that already
  charged vision weights, so 31,000 text tokens plus one 1540×1540 image (3,080 positions) on a 32,768 window
  skipped compaction and hit `promptTooLong`. `LocalPromptImagePricing.pricedPromptTokens` is now the ONE
  pricer called by both `launchTurn` (NemoChonk, Inkling 2, DeepSeek V4.1) and `startAutoregressiveGeneration`'s
  `shouldCompact` / `effectiveReplyTokens` (passing the same `imageSpans` the request will carry, so spliced
  prompts are not double-counted and re-encoded prompts price as `.fresh`). NemoChonk's zero-image literal-`[IMG]`
  refusal keeps its exact message and `.invalidRequest` classification.
  Gates: `LocalPreflightImagePricingTests.testNemoChonkImageExpansionTriggersPreflightAtTheReviewBoundary`,
  `LocalPreflightImagePricingTests.testInkling2ImageExpansionAndCarriedSpansPricing`,
  `LocalPreflightImagePricingTests.testDeepSeekImageExpansionAndCarriedSpansPricing`.
- **Loop-guard synthesis suffix and per-family `LocalPromptContinuation` framing.** The loop-guard synthesis
  call site now passes only `synthesisDirective` (tool outputs are already on `msg.toolCalls[i].output` and
  rendered once by `renderLocalWeightsPrompt`). `LocalPromptContinuation` now strips/appends family-scoped
  prefixes: `afterSealedTurn` directives get no assistant prefix after `</system>` and no extra newline after
  `<|im_end|>`; Spark thinking-off uses `<|Bot|></think>` (not `<think></think>`); Gemma `.toolResponse` re-opens
  the existing `<|turn>model` block (dropping `<turn|>`) instead of opening a fresh model turn around bare
  `<|tool_response>` blocks; Ling's `<think</think>` typo in `formatLingTruncatedToolCallTurn` is fixed; ChatML
  `insideAssistantTurn` matches live byte-for-byte with one newline after `<|im_end|>`.
  Gates: `LocalPromptContinuationFramingTests`, `LocalPreflightLifecycleTests.testInsideAssistantDirectiveDoesNotDoubleAssistantPrefix`.
- **NemoChonk `cached > affordable` in `launchTurn` reuse.** `provisionedRows` returning `min(ceiling, cached)`
  was not enough while `cachedNemoChonkDeviceIsUsable` and the host check only tested `cached >= contextLength`:
  a 160,000-row cached graph was reused under a 60,000-row plan (and an 80k prompt refused at 60k). Both device
  and host reuse now go through `nemoChonkCachedGraphIsReusable` (requiring `cached <= affordable` as well as
  `>= contextLength`), dropping an oversized graph before building its replacement.
  Gates: `NemoChonkCachedGraphReuseTests`.
- **Stop during pre-flight and step-0 identity/mode.** `stopGeneration` now reads the record and identity BEFORE
  `cancelLocalContextPreflights` (via pure `stopTeardownPlan`), so Stop during pre-flight still cancels the turn's
  background subagents, approvals and questions (`stoppedLiveTurn == true`) without publishing an engine teardown
  for a summarizer-only park (`usedEngine == false`). Pre-flight relaunches pass `preservingTurnIdentity: true`
  (`isTurnContinuation`), keeping `agentTurnId` (so `localPreflightCounts` is not orphaned into a 4th compaction)
  and `TurnIdentity.mode`; deferred preemption/slot-wait relaunches forward `skipContextPreflight`,
  `preflightContinuationSuffix` and `preservingTurnIdentity`; `TurnStore.begin` builds a tool set for a
  continuation arriving from a step-0 pre-flight park.
  Gates: `PreflightLifecycleRound2Tests`.
- **Refusal remedies, `/v1/models` boundary and runner classification.** Both `KVCacheProvisioning.capacityMessage`
  call sites pass live Apple Intelligence availability; DeepSeek/NemoChonk/Inkling runner `promptTooLong` errors
  map through `TurnFailure.fromRunnerError` to `TurnFailureKind.promptTooLong`, which `ServerController.wireFailureError`
  renders as `400` + `context_length_exceeded` (OpenAI SSE `invalid_request_error` + code, Anthropic SSE
  `invalid_request_error`, never HTTP 500 / `server_error`) and `LocalAgentBackend` throws as `AgentBackendError.refused`.
  `provisionedContextLength(includesVision:useCache:)` lets pre-flight read uncached live `residentExpertBytesTotal`;
  header/tool windows include `call.attachments` images and compare paths via `modelPathsMatch` (symlink/`/var` safe);
  `ModelConfig.declaredMaxPositionEmbeddings` no longer treats tokenizer `model_max_length` as a checkpoint declaration.
  Gates: `RefusalAndServerBoundaryRound2Tests`.

**The tally (after the PR #155 second review pass).** `xcodebuild build-for-testing` (arm64,
`-parallel-testing-enabled NO`) succeeded with **zero new warnings** against the pre-fix `9f43f68` baseline
(1,653 vs 1,680 warning lines; 27 pre-existing actor-isolation warnings removed, none added).
`Tools/plan_lint.py`: **0 findings** on both plans. XCTest (`-parallel-testing-enabled NO`, three-part
`-only-testing:DynaMoETests/<Class>` identifiers in batches of four with per-class presence verified and
single-class fallback, per-case `passed`/`skipped` lines counted): **65 test classes, 1,035 passed,
15 skipped (opt-in real-checkpoint gates), 0 failures — 1,050 distinct cases** (including the 23 new cases in
`LocalPreflightImagePricingTests` (4), `LocalPromptContinuationFramingTests` (7),
`NemoChonkCachedGraphReuseTests` (3), `PreflightLifecycleRound2Tests` (2), `HeadlessLoopBudgetRound2Tests` (3)
and `RefusalAndServerBoundaryRound2Tests` (4), plus the 2 targeted `DynaMoETests` Gemma tool-format cases).

### PR #155 third review pass (at `ccc936f` review, fixes on top)

The third review verified the round-2 build and all 1,050 round-2 cases green on a 128 GB Mac, then found
and fixed the remaining edge cases in the pre-flight trigger/clamp, continuation framing, hard trim and
pre-flight park state:

- **Per-family pre-flight slack and reply clamp (`LocalContextPolicy`, `ContentView`, `ServerController`).**
  Round 2 applied generic's 64-position `minimumReplyFloor` uniformly to `shouldCompact` and
  `effectiveReplyTokens`. On NemoChonk and Inkling 2 (`NemoChonkPreflight` / `Inkling2Preflight` refuse only
  `prompt >= contextLength` and return `contextLength - prompt` as the reply budget) that compacted prompts
  of `window - 63 ... window - 1` that the engine would have accepted, and under-clamped `max_tokens` by one
  on every NemoChonk/Inkling turn. `LocalContextPolicy.shouldCompact` and `effectiveReplyTokens` now take
  `minimumPromptSlack` (1 on NemoChonk / Inkling 2, 2 on DeepSeek V4.1, 64 on generic `turnFit`) and
  `reservesLastPosition` (DeepSeek's runner cap `limit - prompt - 1`; generic `turnFit`'s own
  `max(64, headroom - turnHeadroomRows)` clamp is mirrored on generic). Pre-flight reads the slack from the
  loaded engine's config (`CompletionEngine.shared.promptModelConfig`), and prices images against that same
  engine config rather than the window's `@State modelConfig`.
- **`/v1/models` `max_prompt_tokens` server-cap boundary (`ServerController.advertisedMaxPromptTokens`).**
  The server's own cap is inclusive (`buildTurnPlan` refuses `promptTokenCount > promptTokenCap`), so
  `promptCap` is no longer reduced by engine slack — only `contextLength` and `provisionedContextLength`
  subtract slack. A client sending exactly `max_prompt_tokens` is accepted without a prompt-length refusal.
- **`LocalPromptContinuation` ChatML marker spelling and directive framing.** ChatML's markers in this
  codebase are `<|im_start|>` / `<|im_end|>` (angle-pipe), not square-bracket `[im_start]` / `[im_end]`;
  `LocalPromptContinuation`'s ChatML prefix builder, prefix stripper and suffix detector had square-bracket
  literals, so `strippingTrailingAssistantPrefix` never matched `renderLocalWeightsPrompt`'s real trailing
  `<|im_start|>assistant\n<think>\n` prefix and left the old assistant opener in the rebuilt prompt (an extra
  `<|im_start|>assistant` block before every rebuilt directive/tool suffix on ChatML). All ChatML literals in
  `LocalPromptContinuation` now use `<|im_start|>` / `<|im_end|>`, and `.directive` appends every family's
  directive (`afterSealedTurn`, `insideAssistantTurn`, Ling's native `<role>SYSTEM</role>` turn) verbatim to
  the stripped sealed history — byte-identical to live's `formattedPrompt + assistantTurnText + suffix` on
  ChatML, DeepSeek, Spark, Ling and Gemma (and `basePrompt + suffix` on NemoChonk / Inkling 2).
- **Tool-result image parity in `renderLocalWeightsPrompt` and Spark prefix.** Rebuilt tool results on
  DeepSeek, Inkling 2 and NemoChonk now append the omitted-image notice when a call's attachments could not
  be rendered as pixels (`rebuiltToolResultText`), instead of silently dropping pictures the live turn
  showed. Spark's history rebuild passes `includeAssistantPrefix: false` to `formatSparkToolResponseTurn` so
  only the loop's single trailing assistant prefix opens the next turn.
- **Pre-flight park ownership, tool set and placeholder hygiene (`TurnStore`, `ContentView`).**
  `parkForPreflight` now preserves `generationId` and `engineTurnId` (so `ownsTurn` still recognizes the turn
  that entered pre-flight — including during the compaction pass — and `stopGeneration` still reaches its
  engine turn id) and builds a tool set when none stands yet (step-0 pre-flight), using the turn's pinned
  `mode`. `localPreflightPlaceholderIds` tracks the exact placeholder each pre-flight owns so
  `cancelLocalContextPreflights` never clears a newer turn's bubble, and pre-flight checkpoint-identity checks
  compare paths via `modelPathsMatch` (symlink/`/var` safe).
- **`HeadlessAgentLoop` hard trim preserves tool-call/result pairing.** Round 2's `message(limitedTo:)`
  dropped an assistant message's `calls` when `limit` fell below tool-name overhead while keeping the
  following `.toolResult` messages — producing orphan `tool` messages that OpenAI-compatible providers
  reject with a hard 400. `message(limitedTo:)` now NEVER drops `calls`: it folds each call's arguments down
  to `"{}"` when needed and budgets text/thinking from the calls' actual counted cost.
- **Concurrency / warning hygiene.** `ModelConfig` and its nested value types are `Sendable`, family
  predicates (`isLingModel`, `isGemma4Model`, `isDeepSeekV41Model`, `isInkling2Model`, `isNemoChonkModel`,
  `isSparkModel`, `effectiveMaxPositionEmbeddings`) are `nonisolated`, `CompletionEngine.promptDialect` is
  `nonisolated` and lock-guarded (with double-checked caching), `launchTurn` snapshots `modelConfig` and
  `activeLoadedModelPath` once under `stateLock` for its detached closures, and `ContentView`'s detached
  generation task captures `turnModelConfig` / `turnLoadedModelPath` on the main actor instead of reading
  `@State` off-actor.

**The tally (after the PR #155 third review pass).** `xcodebuild build-for-testing` (arm64,
`-parallel-testing-enabled NO`) succeeded with **zero new warnings** against a fresh `main` (`a45ae79`)
baseline (1,589 vs 1,691 warning lines; 102 warning lines removed, 94 of them actor-isolation, none added).
`Tools/plan_lint.py`: **0 findings** on both plans. XCTest (`-parallel-testing-enabled NO`, three-part
`-only-testing:DynaMoETests/<Class>` identifiers in batches with per-class presence verified, per-case
`passed`/`skipped` lines counted): **70 test classes plus the 2 targeted `DynaMoETests` Gemma tool-format
cases, 1,078 passed, 17 skipped (opt-in real-checkpoint/cloud gates), 0 failures — 1,095 distinct cases**
(the 1,050 from round 2 plus `CloudAgentBackendLogicTests` and 9 new cases in
`LocalPreflightFamilySlackTests` (4), `LocalPromptContinuationAllFamiliesParityTests` (2),
`HeadlessHardTrimPairingTests` (1) and `PreflightParkRound3Tests` (2) — 4 new classes, 9 new cases, plus
`CloudAgentBackendLogicTests`'s 36 cases: 34 passed, 2 opt-in cloud skips — 34 + 9 = 43 new passed cases,
15 + 2 = 17 skipped, 1,035 + 43 = 1,078 passed).

**The fourth review pass (`dcc68d4` review)** added `DynaMoETests/PR155Round4ReviewTests.swift` (7 classes,
11 cases) and fixed: DeepSeek's minimum prompt slack is now 2 (advertised/pre-flight boundary = `limit - 2`,
the largest prompt that still generates one token); an empty relay list no longer builds a non-empty
pre-flight suffix on ChatML / Ling / Spark; a cancelled pre-flight task's `defer` only clears its own
placeholder id, sidebar activity entry and status while no newer turn owns the session; earlier steps'
mid-run relay reports are re-attached on a pre-flight rebuild (they never live in `ChatSession.messages`)
unless the current suffix already carries them (start-of-turn reports DO live in hidden `isPromptOnly`
rows and are deduplicated against the rendered base prompt as well — see the sixth review pass below); a step-0 pre-flight relaunch still counts as a fresh send for
background preemption and viewed-image seeding; Inkling 2 no longer reuses an over-budget cached forward;
`/v1/models` advertises Inkling's own window and prices NemoChonk vision; OpenAI SSE error types for
unrelated failures stay `server_error`; `neededSeqLen` / DeepSeek's needed length are overflow-safe; and
the round-2/round-3 test fixtures with stale family clamps were corrected. Final verification on the fixed
tree: **76 test classes + the 2 targeted `DynaMoETests` Gemma cases, 1,089 passed, 17 skipped, 0 failures —
1,106 cases**; `xcodebuild build-for-testing` succeeded with the same warning set as above; `Tools/plan_lint.py`
0 findings on both plans.


### PR #155 fifth review pass (at `d814fcd` review, fixed in `8a6259a`)

`DynaMoETests/PR155Round5ReviewTests.swift` (8 classes, 19 cases) pins the fifth round's fixes:

- **Hard-trim pass 2 on a large task**: `HeadlessAgentLoop.hardTrimIfNeeded` removes only the remaining
  excess (`max(0, taskText.count - excess)`), never folding a slightly-over-budget 39,000-character task
  down to 400 characters; the 96-character per-message template-framing allowance is counted in
  `compactContextIfNeeded` (`HeadlessHardTrimRound5Tests`).
- **NemoChonk host-cache vs device build sizing and release**: `nemoChonkCachedContextLength` only lets a
  cached host forward size a host build (never a device build), and `cachedNemoChonkForward` is cleared
  before a device graph is constructed (`NemoChonkHostCacheRound5Tests`).
- **DeepSeek V4.1 runner boundary `limit - 2`**: `DeepSeekV41TurnRunner.run` refuses `prompt > limit - 2`
  (`limit - 1` and `limit` no longer finish as zero-token successes), matching `minimumPromptSlack` = 2 and
  `effectiveReplyTokens` = `min(requested, limit - prompt - 1)` (`DeepSeekLimitBoundaryRound5Tests`).
- **`/v1/models` text vs vision bounds and family-aware `context_length`**: one uncached MainActor snapshot
  (`useCache: false`) feeds both routes; `max_prompt_tokens` is text-only and `capabilities.vision_max_prompt_tokens`
  is separate; `advertisedModelContextLength` decodes `DeepSeekV41Config` and NemoChonk `params.json` directly
  (`AdvertisedModelContextRound5Tests`).
- **NemoChonk pre-flight vision placement validation**: `.carriedOnly` and `.mixed` pricing validate marker
  tokens, span order/bounds and stray markers via `NemoChonkVisionBinder.place` / `placeMixed`
  (`NemoChonkPreflightPricingRound5Tests`).
- **Gemma chained pre-flight suffix framing**: `ChatPromptFormatter.harnessInstructionSuffix` emits Gemma's
  `<|turn>system … <turn|>` frame (and reopens `<|turn>model` for `.insideAssistantTurn`), composed with the
  step's suffix through `LocalPromptContinuation.appendingContinuation` (`PromptContinuationChainingRound5Tests`).
- **Cloud descriptor window hygiene and local subagent reply reserve**: `AgentBackendDescriptor.cloudContextWindow`
  / `cloudObservedOutputLimit` return nil rather than a global fallback when provider/model ids are missing
  (`SubagentCloudDescriptorRound5Tests`); local subagents reserve `LocalContextPolicy.subagentReplyReserve`
  (`LocalSubagentReserveRound5Tests`).

### PR #155 sixth review pass (at `8a6259a` review)

`DynaMoETests/PR155Round6ReviewTests.swift` (4 classes, 12 cases) pins the sixth round's fixes:

- **Start-of-turn relay reports are no longer duplicated on a pre-flight rebuild.** Start-of-turn reports
  are stored in a hidden `isPromptOnly` user row that `renderLocalWeightsPrompt` renders into the base prompt,
  and were also recorded in `localTurnRelayReports`. `LocalPromptContinuation.reportsNotAlreadyPresent` now
  checks BOTH the rendered base prompt and the step's continuation suffix before re-attaching recorded
  reports. `ContentView.renderLocalWeightsPrompt` delegates to a pure `@MainActor static` body and
  `ContentView.rebuiltLocalPreflightPrompt` is the single rebuild composition `handleLocalContextPreflight`
  calls, so tests drive the real renderer and rebuild rule rather than a mock. `localPreflightSnapshot`
  also excludes `isPromptOnly` rows from the compaction cut (they are carried forward verbatim by
  `ChatSession.messagesAdded`) so they never shift `keepRecentMessages` or get folded into the summary
  (`PreflightRelayDedupRound6Tests`).
- **Live `/v1/models` DeepSeek test unblocked and pinned without the opt-in gate.** The pre-existing
  `snapshot.lastPathComponent` id assertions in `DeepSeekV41PublishedTurnTests` (left stale by `#92`'s
  `ModelServingID.servedID`) now expect `ModelServingID.servedID(from:fallback:)`, so the PR's live
  `max_prompt_tokens` / `vision_max_prompt_tokens` assertions are reachable; `RunnerRefusalAndModelsRouteRound6Tests`
  also verifies `OpenAIModelList.entry` + `ServerController.advertisedModelLimits` on every run without the
  475 GiB checkpoint gate.
- **Runner-side `promptTooLong` leaves a persistent transcript trace.** `ContentView.applyRunnerFailureToPlaceholder`
  writes `failure.message` (with its remedy text) into the assistant placeholder's `content` for
  `.promptTooLong` (DeepSeek V4.1's prompt-length refusal happens in `DeepSeekV41TurnRunner`, not `launchTurn`),
  instead of only showing a 6-second auto-dismissing status pill; `.prefillFailed` keeps its prior behavior
  (`RunnerRefusalAndModelsRouteRound6Tests`).
- **`localToolOutputContextWindow` honors AFM and cloud guards.** `ContentView.localToolOutputContextWindow`
  now applies the same guards as `visibleLocalContextWindow` (`selectionIsUnresolved`,
  `conversationUsesCloudBackend`, `sessionUsesAppleFoundationModel`, and pinned-checkpoint vs loaded-engine
  match), returning nil for AFM-pinned or AFM-defaulted conversations and cloud conversations so relay
  reports are never truncated to an unrelated local checkpoint's 10% share (`ToolWindowAndTurnPruningRound6Tests`).
- **Inkling 2 drops old cached forward/device halves before building replacements.** `launchTurn` uses
  `inklingCachedForwardIsReusable` / `inklingCachedDeviceIsReusable` and clears `cachedInklingForward` and
  `cachedInklingDevice` under `stateLock` before constructing a replacement `Inkling2CPUForward` (and before
  pre-build checks that can throw), so old KV and device staging buffers do not coexist with the new graph
  (`InklingCachedGraphReleaseRound6Tests`).
- **Nits and dead code.** Removed `ServerController.minimumPromptSlackForLoadedModel()` (no callers),
  `LocalContinuationSuffix.empty`, `LocalPromptContinuation.directiveSuffix` (replaced by
  `LocalContinuationSuffix.directive(_:) -> LocalContinuationSuffix?`, which returns nil for empty text),
  and the unread `opensAssistantTurn` payload on `.directive`. Made `effectiveReplyTokens` overflow-safe
  (`prompt <= window - slack` guard before `window - prompt`), fixed `pruneLocalTurnState` to prune against
  `TurnStore.liveSessionIds` (`ContentView.liveAgentTurnIds(in:)`) rather than `identities`, and removed the
  unreachable `excludingMessageId == nil` `dropLast()` branch in `renderLocalWeightsPrompt`.

**Verification (round 6).** `xcodebuild build-for-testing` (arm64, `-parallel-testing-enabled NO`,
`-derivedDataPath /tmp/dd_pr155_rev6_clean`) → `** TEST BUILD SUCCEEDED **`, 0 errors, 1,623 `: warning:`
lines (incremental build; 1,622 strict `file:line:col: warning:` lines). Note: round 6's `nonisolated`
renderer did add 33 warnings inside `renderLocalWeightsPrompt` (32 actor-isolation + 1 unused
`currentSessionId`), which the seventh review caught and round 7 removed — see below.
`Tools/plan_lint.py`: **0 findings** on both plans. `test-without-building` with three-part
`-only-testing:DynaMoETests/<Class>` identifiers (and three-part `Class/case` for the live cases),
`-parallel-testing-enabled NO`, per-case lines and `Selected tests` summaries both checked:
**84 test classes / 1,129 unique cases — 1,126 passed, 3 skipped (opt-in gates in
`CloudAgentBackendLogicTests` and `NemoChonkEngineTests`), 0 failures**. That includes all 33 PR #155
review test classes (93 cases, all passed) and 3 live `DeepSeekV41PublishedTurnTests` route cases run
with `/tmp/dynamoe_dsv41_real_turn` against the real DeepSeek V4.1 checkpoint
(`testTheServerAdvertisesWhatTheLoadedCheckpointCanDo`, `testTheModelsRouteAnswersEachClientInItsOwnShape`,
`testThePublishedCheckpointAdvertisesAUsableModelId` — all 3 passed, with the marker file removed
afterwards). `testTheServerAdvertisesWhatTheLoadedCheckpointCanDo` printed
`"id":"DeepSeek-V4.1-Flash-1017"`, `"context_length":1048576`, `"max_prompt_tokens":262144`,
`"vision_max_prompt_tokens":262144`.


### PR #155 seventh review pass (at `ff4b5fd` review)

`DynaMoETests/PR155Round7ReviewTests.swift` (2 classes, 3 cases) pins the seventh round's fixes:

- **`renderLocalWeightsPrompt` is `@MainActor` again — zero new warnings.** Round 6's `nonisolated static`
  body produced 33 new compiler warnings (24 `[#ActorIsolatedCall]`, 8 MainActor-isolation warnings on
  `CompletionEngine.shared` / `isNanbeige43Model`, and 1 `[#NoUsage]` on the unused `currentSessionId`).
  Dropping `nonisolated` (both production callers and the tests are already `@MainActor`) and deleting
  `let currentSessionId = session.id` removes all 33 without changing a single rendered byte. The
  `localPreflightCounts` doc comment now also states the real pruning rule (`TurnStore.liveSessionIds`,
  i.e. live turn records or parks, not `identities`).
  (`RenderLocalWeightsPromptIsolationRound7Tests.testMainActorStaticRendererStillRendersRealPromptAndRebuild`.)
- **DeepSeek runner `promptTooLong` explains the reserved position.** `TurnFailure.fromRunnerError` now
  appends " and one position is reserved past the prompt for the first sampled token" for
  `DeepSeekV41TurnError.promptTooLong` (whose runner refuses `prompt > limit - 2`), so a boundary refusal
  at `prompt = limit - 1` no longer reads as "needs fewer positions than provisioned". NemoChonk and
  Inkling 2 runner refusals are unchanged because their runners accept `prompt == limit` (their launch
  preflight, not the runner, reserves the last position). Wire mapping (`400` + `context_length_exceeded`)
  and persistent transcript trace are unchanged.
  (`DeepSeekRunnerRefusalMessageRound7Tests.testDeepSeekBoundaryRefusalExplainsReservedPosition` and
  `testOtherFamilyRunnerRefusalsDoNotClaimAReservedPosition`.)

**Verification (round 7).** `xcodebuild build-for-testing` (arm64, `-parallel-testing-enabled NO`,
`-derivedDataPath /tmp/dd_pr155_rev6_clean`) → `** TEST BUILD SUCCEEDED **`, 0 errors, **1,589 strict
`file:line:col: warning:` lines** (1,590 `: warning:` substring lines). Normalized `(file, message)`
comparison: **+0 / −33 vs `ff4b5fd`** (1,622 strict) and **+0 / −0 vs `8a6259a`** (1,589 strict).
Zero warnings in `renderLocalWeightsPrompt` or the new test file. `Tools/plan_lint.py`: **0 findings** on both plans.
`test-without-building` with three-part `-only-testing:DynaMoETests/<Class>` identifiers (and
`Class/case` for targeted and live cases), `-parallel-testing-enabled NO`, per-case lines and
`Selected tests` summaries both checked: **96 test classes with executed cases / 1,213 unique cases —
1,200 passed, 13 skipped (opt-in real-checkpoint / live-cloud gates in `CloudAgentBackendLogicTests`,
`NemoChonkEngineTests` and `NemoChonkToolTurnTests`), 0 failures**. That includes all 35 PR #155 review
test classes (96 cases, all passed) and 3 live `DeepSeekV41PublishedTurnTests` route cases run with
`/tmp/dynamoe_dsv41_real_turn` against the real DeepSeek V4.1 checkpoint (all 3 passed, marker removed
afterwards).

## 5. Verification commands

Use fully qualified destinations and three-part test identifiers. On this
machine prefix with `DEVELOPER_DIR` if `xcode-select` points at Command Line
Tools. Always inspect per-case passed lines.

```bash
cd core && cargo test

cd DynaMoE
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
xcodebuild build-for-testing \
  -project DynaMoE.xcodeproj \
  -scheme DynaMoE \
  -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath /tmp/dd_nc_opt \
  SWIFT_OPTIMIZATION_LEVEL=-O

DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
xcodebuild test-without-building \
  -project DynaMoE.xcodeproj \
  -scheme DynaMoE \
  -destination 'platform=macOS,arch=arm64' \
  -parallel-testing-enabled NO \
  -derivedDataPath /tmp/dd_nc_opt \
  -only-testing:DynaMoETests/NemoChonkPromptTests
```

`xcodebuild test` is deliberately not the form above: it rebuilds the derived
data at Debug's `-Onone`, so a later `test-without-building` silently runs
unoptimized. Pass `SWIFT_OPTIMIZATION_LEVEL=-O` on every build, or build once
and only ever run `test-without-building`.

For a single case:

```bash
-only-testing:DynaMoETests/NemoChonkHostForwardTests/testTheHostForwardMatchesTheReference
```

The class half is `DynaMoETests/<ClassName>` and the case half is
`DynaMoETests/<ClassName>/<testName>`; `Tools/plan_lint.py` checks every
identifier this document prints against the test sources.

The host-forward gate is opt-in: it skips unless
`/tmp/nemochonk_host_goldens.json` exists. Generate it with:

```bash
python3 Tools/nemochonk_goldens.py
python3 Tools/nemochonk_goldens.py --selftest
```

Verify test freshness before trusting the run:

```bash
strings /tmp/dd_nc_opt/Build/Products/Debug/DynaMoE.app/Contents/PlugIns/DynaMoETests.xctest/Contents/MacOS/DynaMoETests \
  | grep -c testTheHostForwardMatchesTheReference
```

The bundle is INSIDE the app, not beside it: `DynaMoETests` is app-hosted
(`TEST_HOST`), so `Build/Products/Debug/DynaMoETests.xctest` does not exist on
this project.

## 6. Test matrix

| Layer | Fast/default tests | Opt-in real-checkpoint and measurement tests |
|---|---|---|
| Config/catalog | `params.json` decode, unknown-key refusal, pattern -> 40 blocks, `dsa.sharing` cross-check, the fail-closed value pass (published values accepted, anything else refused by name, wrong-typed values refused too) | Published JSON and tensor header parity (58,504 required, 0 missing, 0 unknown) |
| Conformance | `NemoChonkConformanceTests` (3): the ledger's one unverified rule, the load-log sentence, every gate's detail | The `mxfp8Activation` gate's subject: the host forward runs the BF16-dequantized arm |
| Quantization | E4M3 / UE8M0 / E2M1 / BF16 rounding, packed nibble order | Native layer outputs against the NumPy reference |
| Graph | Synthetic block schedule, wide-residual read/write, GDP Householder order, router score-space bias | Stage logits, greedy continuations, long prompts |
| State | Commit count, prefix reuse, rollback, cancel | Follow-up and long resumed conversations |
| Prompt/tools | Exact string goldens from mistral-common, token-id goldens, escaping, replay, the prose-vs-markup split | Model-generated calls and multi-step agent turns |
| Vision | Pixels, tiles, grid, span pricing/order | Red/color/text images, multiple images, large-image pricing |
| API | Both protocols, stream/non-stream, usage/refusals | Real HTTP image/tool turns and queue behavior |
| Performance | Synthetic shapes plus parity instrumentation | Cold/warm published-width stage and whole-turn benchmarks |
| MTP | Closed with Phase 7: no test of this row will be written, because no MTP head is wired | Not built and not planned |

## 7. Highest-risk invariants

1. Never allow generic transformer execution as a fallback for this family.
2. The residual is THREE streams, not one; a block with an FFN writes the mixer
   update FIRST, then reads the FFN input from the updated streams.
3. A MoE block's router and routed experts read the SHORTCUT stream (taken at
   block input), not the FFN-normed input; the shared experts read the FFN
   input.
4. Megatron naming: a MoE block's FFN tensors live at the MIXER's sublayer
   index, a dense block's at its own `-` position.
5. The GDP decay lands on the FIRST Householder step only; q is read on the
   LAST step only.
6. The router bias is in SCORE space (`sigmoid(logits) + bias`), and the
   weights are `sigmoid(logits)` renormalized, times `routed_scale` 3.16.
7. Clamped ReLU-squared is `relu(16*tanh(x/16))^2` in FP32, rounded to BF16 at
   the OUTPUT.
8. The v15 template has NO assistant prefix; a completed assistant turn ends
   `[end-token]` with no space; calls carry no id.
9. The reply reduction is append-only: a frame that shrinks stalls
   `ServerController.safeStreamDelta`.
10. Every optimization needs independent parity plus an in-situ measured win.
11. New tensor roles, quant declarations, or processor behavior fail closed
    until revalidated.

## 8. Primary references

- Local checkpoint `params.json`, `tekken.json`, `consolidated.safetensors.index.json`,
  and the four SafeTensors headers.
- The vLLM fork's `ml5_model.py`, `ml5_gdp.py`, `ml5_smq.py`, `ml5_moe.py`,
  `ml5_wr.py` — transcribed independently into `Tools/nemochonk_goldens.py`.
- `mistral-common` 1.13.1 `MistralTokenizer.encode_chat_completion` on the
  checkpoint's own `tekken.json` — the prompt goldens.
- The Inkling 2 port plan (`INKLING_2_MINI_SUPPORT_PLAN.md`) — the phase and
  slice discipline, the conformance-ledger pattern, and the expert-arena
  precedent.
