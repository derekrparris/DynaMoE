# DynaMoE Settings & User Guide

A comprehensive, practical guide to configuring, tuning, and operating DynaMoE on Apple Silicon. This document details every section of the **Settings** window (`⌘,`) — which presents a sidebar of sections on the left and their controls on the right, matching the macOS System Settings layout — explains the underlying mathematics and runtime mechanics, provides battle-tested presets for coding versus conversational assistance, and offers memory budgeting advice for Mac hardware configurations.

---

## Table of Contents
1. [Overview & Accessing Settings](#1-overview--accessing-settings)
2. [General: Updates & Chat History](#2-general-updates--chat-history)
3. [Models & Binary Repackaging](#3-models--binary-repackaging)
   - [Local Model Discovery](#local-model-discovery)
   - [Default & Last Used Model](#default--last-used-model)
   - [Apple Foundation Model (On-Device System Model)](#apple-foundation-model-on-device-system-model)
   - [Conversation Compaction (`/compact`)](#conversation-compaction-compact)
   - [MoE Contiguous Binary Repackaging (Flash-MoE)](#moe-contiguous-binary-repackaging-flash-moe)
   - [Dense Weight Quantization (Q4 / Q8)](#dense-weight-quantization-q4--q8)
   - [Model-Specific Profiles ("Coder" & "Assistant")](#model-specific-profiles-coder--assistant)
4. [Generation & Sampling Hyperparameters](#4-generation--sampling-hyperparameters)
   - [Active Profile Banner & Fast Switching](#active-profile-banner--fast-switching)
   - [Sampling Parameters (Math & Practical Tuning)](#sampling-parameters-math--practical-tuning)
   - [System Prompts & Conjunction Merging](#system-prompts--conjunction-merging)
   - [JetSpec Speculative Tree Acceleration](#jetspec-speculative-tree-acceleration)
5. [Memory & SSD Management](#5-memory--ssd-management)
   - [Memory Execution Modes (Auto, Full RAM, SSD Streaming)](#memory-execution-modes)
   - [Memory Budget Modes & Limits](#memory-budget-modes--limits)
   - [KV Cache Precision (FP32, FP16, FP8 E4M3/E5M2)](#kv-cache-precision)
   - [Inkling 2 KV Format (FP32 / INT8)](#inkling-2-kv-format)
   - [Mistral 5 Nano (NemoChonk)](#mistral-5-nano-nemochonk)
   - [Speculative MoE Lookahead Prefetching](#speculative-moe-lookahead-prefetching)
   - [Live Diagnostics & Working Set Metrics](#live-diagnostics--working-set-metrics)
   - [Cache Maintenance: Flush vs. Pre-Fault](#cache-maintenance-flush-vs-pre-fault)
6. [Agent & Tools](#6-agent--tools)
   - [Global Agent Enablement & Sandbox Directory](#global-agent-enablement--sandbox-directory)
   - [Safety Limits (Max Output & Max Steps)](#safety-limits)
   - [Search Integrations (Headless Chrome & Brave Search)](#search-integrations)
   - [Built-In Local Tools Reference](#built-in-local-tools-reference)
   - [Model Context Protocol (MCP) Servers](#model-context-protocol-mcp-servers)
   - [Skills](#skills)
7. [Local Inference Server](#7-local-inference-server)
   - [Enabling the Server](#enabling-the-server)
   - [Live Status](#live-status)
   - [Endpoints & Authentication](#endpoints--authentication)
   - [Reasoning in Content](#reasoning-in-content)
   - [Queueing & Guardrails](#queueing--guardrails)
   - [Client Setup](#client-setup)
8. [Cloud Providers](#8-cloud-providers)
   - [API Key & Connection Test](#api-key--connection-test)
   - [Registering Cloud Models](#registering-cloud-models)
   - [Request Behaviour](#request-behaviour)
   - [Image Input (Vision-Capable Cloud Models)](#image-input-vision-capable-cloud-models)
   - [What a Cloud Turn Supports](#what-a-cloud-turn-supports)
9. [Hardware Profiles & Recommended Configurations](#9-hardware-profiles--recommended-configurations)
   - [16 GB Unified RAM (M1/M2/M3/M4)](#16-gb-unified-ram-m1m2m3m4)
   - [24 GB – 36 GB Unified RAM](#24-gb--36-gb-unified-ram)
   - [64 GB – 128 GB+ Unified RAM (M-Max / M-Ultra)](#64-gb--128-gb-unified-ram-m-max--m-ultra)
10. [Frequently Asked Questions & Troubleshooting](#10-frequently-asked-questions--troubleshooting)

---

## 1. Overview & Accessing Settings

DynaMoE provides centralized control over model inference, GPU shader dispatch, unified memory allocation, and agent autonomy.

### How to Open Settings
- **Keyboard Shortcut**: Press `⌘,` (Command + Comma) from any window.
- **Application Menu**: Navigate to **DynaMoE $\to$ Settings…** in the top macOS menu bar.
- **Chat Header**: Click the **Settings** slider icon in the upper right toolbar of the chat interface.

### How to Open this Guide in the App
- **Help Menu**: Select **Help $\to$ DynaMoE Help & Settings Guide** (or press `⌘?`).
- **Settings Window**: Click the **Help & Guide** button located in the top-right of the Settings window. Sections are selected from the sidebar on the left.

---

## 2. General: Updates & Chat History

The **General** section covers app-wide housekeeping: software updates, and how conversations and reasoning displays behave.

### Updates
- **Enable Auto-Updates**: DynaMoE checks the Sparkle update feed in the background; new releases are verified and installed safely. You can always check manually with `⌘U`.
- **Check for Updates Now**: Queries the update feed on demand, regardless of the automatic setting.
- **Current Version**: The DynaMoE release and build currently installed.

### Chat & Reasoning
- **Expand Thinking by Default**: Show the thinking/reasoning accordion expanded when a message first appears. When off, reasoning starts collapsed and can be opened manually.
- **Auto-Delete Old Conversations**: Conversations are kept between launches, with the oldest removed automatically once the limit below is reached. Turn this off to keep every conversation forever.
- **Conversations to Keep**: How many of the most-recently-updated conversations are retained (1–100). The conversation you have open is always kept.

---

## 3. Models & Binary Repackaging

The **Models** section acts as your local model registry and management hub.

```text
┌────────────────────────────────────────────────────────────────────────┐
│  Models Section                                                        │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │ 📦 ornith-ai/Ornith-1.5-9B                  [Active] [⋯] [Loaded] │  │
│  │    Architecture: Hybrid GDN + GQA | Precision: BF16 | 19.3 GB    │  │
│  └──────────────────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │ 📦 Qwen/Qwen3.8-Flash-Next-FP8              [Default] [⋯]  [Load] │  │
│  │    Architecture: MoE 512 Experts | Precision: FP8 | 48.2 GB      │  │
│  └──────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────────────┘
```

### Local Model Discovery
Upon startup, DynaMoE automatically scans your Hugging Face cache directory (`~/.cache/huggingface/hub`).
- Every discovered model snapshot is inspected for `config.json`, SafeTensors index files (`model.safetensors.index.json`), and tokenizer configs (`tokenizer.json`, `tokenizer_config.json`).
- DynaMoE displays each model's detected architecture (e.g. *Hybrid GatedDeltaNet + GQA*, *MoE 512 Experts*, *Dense Transformer*), parameter count, total disk footprint in GB, and quantization type.

### Default & Last Used Model
- **Set as Default**: Setting a model as the default ensures it is selected automatically when DynaMoE launches fresh (the same menu item reads **Clear Default** while it is the default).
- **Automatic Fallback**: If no default model is specified, DynaMoE restores the **Last Used Model** across app restarts.

### Apple Foundation Model (On-Device System Model)

On macOS 26 or later with Apple Intelligence enabled, DynaMoE surfaces Apple's built-in on-device Foundation Model as a first-class chat backend alongside your local weights models:

- **Zero-Install**: it appears as *Apple Foundation Model (On-Device)* under **System Models** in the chat model picker and in the Models settings list. Selecting it takes effect instantly — nothing is loaded from disk, so any resident weights engine is released and the working-set memory budget is freed.
- **Availability States**: if Apple Intelligence is turned off, still downloading its model, or the Mac is ineligible, selecting the model or sending a message surfaces the exact remediation in the chat status area.
- **Profiles Still Apply**: the Coder/Assistant profile's system prompt and temperature drive the turn (temperature is clamped to the on-device model's 0–1 range; repetition/presence penalties and Top-P/Min-P/Top-K have no system-model equivalent and are ignored).
- **Plain Chat Only**: reasoning/thinking blocks, agent tools, JetSpec, and KV/prefix-cache acceleration are local-weights features; the system model runs as a direct conversationalist. Each turn carries as much conversation history as the system model's small context window can spare after the profile's persona and response budget — oldest turns drop first.

> [!NOTE]
> Token counts and tok/s shown for Apple Foundation Model turns are character-based approximations; the system API does not report per-chunk token usage.

### Conversation Compaction (`/compact`)

Typing `/compact` in the composer — on **any** backend, with optional extra emphasis such as `/compact keep the pread-streaming decisions` — manually summarizes and compacts the conversation. A cloud conversation is summarized by the provider model already answering it; every other conversation uses the Apple Foundation Model. The command is refused while a turn is running in that conversation, and while another compaction of it is still going.

- The entire conversation is folded into two digests that persist with the session and are injected into every later prompt on both chat backends: a rolling **general summary** (goals, decisions, paths, commands, blockers, open threads) that merges forward at each subsequent compaction, and a **detailed recap of the most recently compacted work** at full fidelity (files, commands, errors), replaced wholesale by each new pass.
- The chat keeps a **summary card** at the top afterwards: an expandable card showing the general summary and the detailed recap, followed by a marker naming how many messages were compacted. Earlier turns vanish from the screen, but the card is display-only (the digests reach the model through the system block), so it never counts against the context window and never double-counts what the model already knows.
- The history rewrite is transactional: the conversation is only replaced once both summaries exist, so a failed or cancelled pass — an unavailable on-device model, a missing provider key, a truncated summary — leaves everything untouched. Compaction never degrades into silent truncation.
- The compacted prefix no longer matches the pinned KV state, so the next turn on a weights model pays one full re-prefill by design.
- `/compact` is the manual pass. A cloud turn also compacts **automatically**: before a step whose prompt plus the request's own reply budget would not fit inside the model's recorded window, and once more if the provider still answers with a context-length rejection. A local weights turn compacts automatically too, on local refusal semantics rather than cloud's: local engines clamp `max_tokens` to what fits after the prompt and refuse only when the prompt itself leaves too little room, so `LocalContextPolicy.shouldCompact` fires when the image-expanded prompt (priced by the same `LocalPromptImagePricing` helper `launchTurn` uses, so picture spans are counted rather than bare `[IMG]` placeholders) leaves fewer than the family's minimum prompt slack (1 position on Mistral 5 Nano / Inkling 2, which refuse `prompt >= provisioned`; 2 on DeepSeek V4.1, whose runner caps generation at `limit - prompt - 1`; and 64 on generic `turnFit`) in the context the engine will provision for that model (`CompletionEngine.provisionedContextLength` — each family's own memory plan / runtime rule, including Ling's FP16 KV override and Gemma 4's sliding rings). An oversized Max Output Tokens setting never triggers or disables local pre-flight: the turn's `max_tokens` is clamped to the remaining headroom (`LocalContextPolicy.effectiveReplyTokens`). Older history is folded into the rolling summary with the on-device Apple Foundation Model (up to three pre-flights per run, when Apple Intelligence is available), and the step is re-rendered from the compacted transcript with any pending subagent relay reports and harness directives preserved. Stop, ⌘↵ interrupt, model switches/loads and deleting the chat cancel the pre-flight and clear its placeholder immediately (Stop also cancels the turn's background subagents and pending approvals without publishing a spurious engine teardown, and a step-0 pre-flight relaunch keeps the run's turn identity and pinned mode). The header shows `tokens · N% of window` for a weights conversation against that same provisioned context (never for a cloud-pinned or unresolved-cloud chat, and not when the chat is pinned to a different local checkpoint than the one loaded), so the percentage is visible before the wall. With the default reply budget (20% of the window) that lands just past 80% of the window; lowering Max Output Tokens shrinks the reserve and moves the compaction threshold later (8,192 on a 128k window moves it to 93.6%), so the conversation keeps more usable context before compacting, while sending no reply budget (a setting of 0) keeps the 80% safety margin. The reply budget is itself capped to 20% of the window, so a Max Output Tokens setting larger than a small window's room (a 16k window leaves 3,200) is lowered instead of making every send impossible. With no recorded window the pre-flight check is skipped and only the rejection path runs, and the reply budget is held to 16,384 rather than sent unbounded. See **Request Behaviour → Context Window**.

### MoE Contiguous Binary Repackaging (Flash-MoE)
Sparse MoE models with hundreds of experts (e.g., Qwen 3.8 Flash Next with 512 routed experts) distribute their tensor weights across dozens of multi-gigabyte `.safetensors` shard files. During token-by-token generation under SSD streaming:
- Loading non-contiguous expert slices causes random file seeks across multiple shard files, severely throttling NVMe read throughput.
- **The Solution**: DynaMoE implements contiguous binary repackaging adapted from Dan Woods' Flash-MoE specification.
- Clicking **FlashMoE Repack** restructures all expert projections (`gate_proj`, `up_proj`, `down_proj`) into contiguous per-layer binary files (`packed_experts/layer_XX.bin` + `layout.json`).
- Once repacked, an 8-thread POSIX `pread` pool streams the exact active expert bytes directly into shared Metal staging buffers in a single sequential I/O read, achieving peak SSD read performance (>3.5 GB/s on Apple internal SSDs).

> [!TIP]
> Repackaging is recommended for large MoE models that will run in **SSD Streaming** mode. For models that fit entirely into physical RAM (like Ornith 1.5 9B), repackaging is not required.

### Dense Weight Quantization (Q4 / Q8)
A dense model has no routed experts to repack around, and a token reads the *whole* weight set, so decode throughput tracks the bytes on disk rather than which expert the router picked. The Models tab therefore offers **Quantize to Q8** and **Quantize to Q4** for a dense checkpoint (a model with no `num_experts`), which rewrites its weights into one contiguous quantized blob next to the snapshot:

- `dense_weights.bin` holds every tensor back to back; `dense_weights.json` records each one's dtype, shape and byte range.
- Weights are quantized to MLX-style affine 4-bit or 8-bit with a group size of 64: every group of 64 values keeps a scale and an offset, which is what the engine's GEMV kernels read. Perplexity loss is the usual 4-bit/8-bit trade; the quantization is lossy, and a repack is not reversible — delete the two files to go back to the full-precision checkpoint.
- The token embedding and output head stay at full precision: the embedding is read one row at a time and the head is what the sampler reads.
- Nanbeige 4.3's 66 GB becomes about **34 GB at Q8** and **22 GB at Q4**. A Q4 repack of that checkpoint still answers its published turn, with the same opening tokens as the full-precision run.
- The repack is a one-time, minutes-long job (it reads every shard and writes the blob). An interrupted run leaves an incomplete manifest, which the engine detects and ignores: it falls back to the original safetensors, so a half-written repack can never load as a broken model.

#### Model-Specific Profiles ("Coder" & "Assistant")
Different workloads demand opposite sampling behaviors. Coding requires precision, structural consistency, and low entropy, while assistant conversations require natural flow, topic freshness, and conversational variety.

DynaMoE automatically defaults to and persists the official publisher-tuned profiles for each model family:

#### Ornith-1.5-9B Official Profiles
- **Precise Coding & Tool Calling (`Coder`)**:
  - **Temperature**: $0.60$ (low entropy, deterministic syntax)
  - **Top-P**: $0.95$ | **Top-K**: $20$ | **Min-P**: $0.00$
  - **Repetition Penalty**: $1.00$ (disabled to preserve code braces/keywords)
  - **Presence Penalty**: $0.00$ (strict schema & JSON compliance)
  - **Max Tokens**: $8,192$ | **JetSpec**: Disabled (linear recurrent GDN)
- **General Chat / Agent Loops (`Assistant`)**:
  - **Temperature**: $1.00$ (creative conversational pacing)
  - **Top-P**: $0.95$ | **Top-K**: $20$ | **Min-P**: $0.00$
  - **Repetition Penalty**: $1.00$
  - **Presence Penalty**: $1.50$ (fresh vocabulary, prevents looping)
  - **Max Tokens**: $4,096$ | **JetSpec**: Disabled (linear recurrent GDN)

#### Qwen 3.8 Flash Next FP8 Official Profiles
- **Coding & Agentic Profile (Thinking Mode - `Coder`)**:
  - **Temperature**: $1.00$ (high-entropy exploration for SWE-bench & reasoning)
  - **Top-P**: $0.95$ | **Top-K**: $20$ | **Min-P**: $0.00$
  - **Repetition Penalty**: $1.00$
  - **Presence Penalty**: $0.00$ (code consistency)
  - **Max Tokens**: $8,192$ | **JetSpec**: Enabled (draft speculative decoding)
- **General Assistant Profile (Instruct / Direct Mode - `Assistant`)**:
  - **Temperature**: $0.70$ (balanced direct responses without reasoning overhead)
  - **Top-P**: $0.80$ | **Top-K**: $20$ | **Min-P**: $0.00$
  - **Repetition Penalty**: $1.00$
  - **Presence Penalty**: $1.50$ (fresh conversational flow)
  - **Max Tokens**: $4,096$ | **JetSpec**: Enabled (draft speculative decoding)

#### Generic Profile (Every Cloud Model, and Ungated Local Checkpoints)
**Every cloud model runs on the generic profile**, and it does so because the family gate above skips cloud addresses — not because a provider's model id happens to match no family name. Providers ship family-named ids as first-class entries (`qwen3-coder` on Zen, `hf:Qwen/...` on Synthetic), and a name match there would hand a remote model a local checkpoint's 8,192-token budget *and* its sampling tuning. The gate is a statement about models this app runs locally, so the whole thing is bypassed for a cloud id:

- **Coder**: Temperature $0.60$, Top-P $0.95$, Top-K $20$, Min-P $0.00$, Repetition Penalty $1.00$, **Max Tokens $16,384$**
- **Assistant**: Temperature $0.70$, Top-P $0.90$, Top-K $50$, Min-P $0.05$, Repetition Penalty $1.10$, **Max Tokens $8,192$**

For a model with no capacity facts, the coder budget sits exactly at the **16,384-token ceiling applied to a provider with no recorded context window** — it is that constant, not a second copy of the number. A model whose capacity is known, from the provider's catalog or a hand-recorded window, seeds its unsaved profile to the resulting ceiling; a saved profile still wins. A model with a 200,000-token window is allowed 40,000.

The same generic profile is also the default for a **local checkpoint that is not Ornith, Qwen, or Nanbeige** — Llama, Gemma, Spark, DeepSeek. For those, the raised budget is a real change too, but what it costs is a **KV reservation**, not a shorter reply: the turn reserves up to 8,192 more rows whenever the budget affords them, so the allocation `turnFit` settles on is equal to or larger than the old default's, never smaller. When the machine cannot afford the larger reservation, the same arithmetic settles on the same floor and reports the reduction (`.maxTokensReduced`) a little more often. It exists for the cloud case, and the local case pays a little memory for it.

> **Already-saved profiles keep the value they were saved with.** These are *defaults*, so they reach a model that has no profile stored for it. The Generation tab's Max Output Tokens is a single stored setting (`dynamoe_max_tokens`, default 8,192), and pressing **Save** on a profile writes the current value under that model's key. A model you have saved before therefore still carries its stored budget — open its profile and press **Reset to Defaults** (or raise the slider) to take the new one. A saved value is never rewritten behind your back, but it is also not what every turn sends: a turn lowers it to whatever ceiling applies (20% of a cloud model's recorded window, or the local KV budget), which is exactly what the warning under the slider explains.

#### Profile Customization & Persistence
1. Open the **Models** section, click the **⋯** (ellipsis) menu on your model, and choose **"Configure Profiles…"**.
2. Switch between the **Coder** and **Assistant** segments in the inspector.
3. Customize hyperparameters specifically for that model (Temperature, Top-P, Min-P, Top-K, Repetition Penalty, Presence Penalty, Max Tokens, JetSpec, System Prompt).
4. Click **Save [Coder/Assistant] Profile** to persist these settings permanently to `UserDefaults`.
5. In the chat interface, toggle between **[ 💻 Coder ▾ ]** and **[ 💬 Assistant ▾ ]** right next to the model selector with zero friction.

#### Thinking Levels (per conversation)

Next to the profile selector, the **[ 🧠 Thinking ▾ ]** dropdown controls reasoning per conversation. For a CLOUD model it is a **Reasoning** menu listing the provider's own effort values plus **Default** (which omits the field); when no ladder is known yet it offers only Default and a shortcut to the Cloud Providers settings, where one is discovered or typed. Selecting the model reads the provider's `/models` catalog first — a `GET`, so unbilled — because that is where Synthetic and OpenCode Zen publish theirs. For models whose chat template only has the on/off switch (most models), it offers **Thinking On / Off**. For level-capable models whose chat template exposes a graded reasoning effort, such as Spark X2.6's `reasoning_effort`, it offers **High (full reasoning)**, **Low (brief reasoning)**, and **Off (direct response)** instead. The chosen level is stored per conversation and defaults to High. Changing it mid-conversation starts a fresh prompt prefix, so the next turn re-reads the conversation before generating. Level capability is detected from the model's Spark family config and chat template rather than its name, so repacked or quantized copies of a level-capable checkpoint stay detected, and plain on/off models are unaffected.

---

## 4. Generation & Sampling Hyperparameters

The **Generation** section configures the mathematical sampling engine used during autoregressive token decoding.

```text
┌────────────────────────────────────────────────────────────────────────┐
│  Generation Section                                                    │
│  Active Profile: [ Coder ]  [ Assistant ]              [ Save ]       │
│                                                                        │
│  Temperature: 0.60 ────────●──────────────  Top-P: 0.95 ───────────●── │
│  Min-P: 0.00 ●────────────────────────────  Top-K: 20   ─────●──────── │
│  Repetition Pen: 1.00 ●───────────────────  Presence Pen: 0.00 ●────── │
│  Max Tokens: 8192 ────────────────●───────                             │
└────────────────────────────────────────────────────────────────────────┘
```

### Active Profile Banner & Fast Switching
At the top of the Generation section, an active profile banner indicates which profile is currently governing the session. Any adjustments made here can be saved back to that profile using the **"Save"** button.

### Sampling Parameters (Math & Practical Tuning)

#### 1. Temperature ($T$)
- **What it does**: Controls the sharpness of the probability distribution by scaling raw logits $z_i$ before the Softmax function:
  $$P(w_i) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$
- **Low Values ($0.0 \le T \le 0.4$)**: Collapses probability mass onto the highest-scoring tokens. Ideal for deterministic coding, formal syntax, JSON generation, and mathematical reasoning.
- **Medium Values ($0.6 \le T \le 0.7$)**: Balanced distribution. Retains logical coherence while avoiding robotic repetition. Recommended for code explanations and structured assistant tasks.
- **High Values ($0.8 \le T \le 1.2$)**: Flattens distribution, encouraging creative vocabulary and diverse phrasing. May cause syntax errors if used for programming.

#### 2. Top-P (Nucleus Sampling)
- **What it does**: Truncates the vocabulary tail by dynamically keeping only the smallest subset of candidate tokens whose cumulative Softmax probability reaches threshold $P$:
  $$\sum_{w \in V^{(P)}} P(w) \ge P$$
- **Recommended Values**: $0.90\text{–}0.95$. A value of $0.95$ allows healthy vocabulary variation while discarding extremely unlikely hallucinated tokens.

#### 3. Min-P (Dynamic Truncation)
- **What it does**: Discards any candidate token whose probability is less than a fraction of the single most probable candidate ($P_{\text{max}}$):
  $$\text{Keep } w_i \iff P(w_i) \ge \text{Min-}P \times P_{\text{max}}$$
- **Why it is superior to Top-P in coding**: When the model is 99% confident in a syntax token (e.g., closing parenthesis or keyword), Min-$P$ automatically prunes all alternatives. When the model is genuinely uncertain among several valid identifiers, Min-$P$ gracefully widens the candidate pool.
- **Recommended Values**: $0.00$ (disabled) or $0.05$ (standard).

#### 4. Top-K
- **What it does**: Enforces a strict upper bound on the number of candidate tokens evaluated during sampling using an $O(\log K)$ vectorized min-heap in Apple Accelerate.
- **Recommended Values**:
  - **Coder**: $20\text{–}40$ (prevents wild token divergence in syntax).
  - **Assistant**: $40\text{–}60$ (encourages richer phrasing).

#### 5. Repetition Penalty (Multiplicative)
- **What it does**: Scales logits of previously generated tokens: divides positive logits and multiplies negative logits by factor $r$:
  $$z'_i = \begin{cases} z_i / r & \text{if } z_i > 0 \\ z_i \times r & \text{if } z_i \le 0 \end{cases}$$
- **Recommended Values**:
  - **Coder**: $1.00$ (disabled). **Never set repetition penalty $> 1.0$ when writing code**, as programming languages require repeating variable names, structural brackets, and boilerplate keywords.
  - **Assistant**: $1.05\text{–}1.12$. Moderately penalizes repetitive phrasing in prose.

#### 6. Presence Penalty (Additive)
- **What it does**: Applies an additive flat penalty subtracted from the logit of any unique token that has appeared within the recent context window (sliding window of 256 tokens):
  $$z'_i = z_i - (\text{presencePenalty} \times \mathbb{I}[w_i \in \text{recentTokens}])$$
- **Why it matters**: Unlike multiplicative repetition penalty, presence penalty applies equally regardless of token magnitude, effectively encouraging the model to introduce new topics and vocabulary without distorting grammatical punctuation.
- **Recommended Values**: $0.00$ for coding; $0.10\text{–}0.40$ for open conversation.

#### 7. Max Tokens
- **What it does**: Hard ceiling on the maximum number of new tokens generated per turn. It is the **upper bound of the slider**, and it is not one number: it depends on which backend the selected model runs on.
  - **Local checkpoint**: 32 to the checkpoint's own `max_position_embeddings`, floored at 32,768 so no model loses range and capped at 262,144 rows. This is `policyMaxRows`, the same figure the launch path uses. The KV cache budget can lower the effective ceiling further for a long prompt, and the turn logs the clamp rather than failing: `⚠️ [KVCACHE] clamping max_tokens 16384 -> 9216: <N>-token prompt fits a <M>-token KV provision (budget <B> GB)` in the Console.
    - Because that figure is a floor *and* a cap, the line under the slider names which of the three binds. An 8k checkpoint shows **32,768** — the policy floor, 24,576 rows *above* what it declared — and says so, rather than claiming the checkpoint's own limit is what caps it. A checkpoint declaring 131,072 is capped by its own positions and says that. One claiming 524,288 is capped at the 262,144-row policy maximum, and says that instead.
  - **Cloud model**: the smaller of 20% of the model's **recorded or provider-published context window** and its published output limit — the room the default reply budget leaves below the 80% compaction threshold, so a prompt plus this reply always fits under that threshold. Lowering Max Output Tokens below this ceiling moves the compaction threshold later, allowing more of the window for the prompt before compacting. A model with **no recorded or published window** is held to 16,384 tokens instead of being sent an arbitrary `max_tokens`, unless its catalog publishes an output limit, which then is the ceiling; run **Test & Sync Models** or record its window in Settings ▸ Cloud Providers ▸ Request Behaviour to raise it further. If the provider refuses the reply budget anyway (a window is published but the model's own output cap is not), the step retries once with a lower budget; a cap the refusal names is recorded as observed capacity, so the next turn asks for a number the model has already accepted.
- **Setting it high is safe but is not a promise.** The number is a ceiling. A local turn is ratcheted down by the KV budget; a cloud turn by the model's window and its published output limit. Nothing generates past what the backend can hold.
- **Recommended Values**: $8192$ for Coder; $4096$ for Assistant. The generic profile — which is what every cloud model uses, and what an ungated local checkpoint uses — ships $16384$ / $8192$.
  - **The Apple Foundation Model is a third ceiling**: $2{,}048$ tokens, enforced by the on-device framework before the request leaves the app (`AppleFoundationModelService.maxResponseTokenCeiling`). Selecting it on the on-device backend shows that number, not the local 32,768 floor, because it has no checkpoint and no position limit of its own.

---

### System Prompts & Conjunction Merging
DynaMoE features an intelligent **System Prompt Conjunction Engine**:
- A few families require a specific system instruction (Ornith, DeepSeek-R1). Nanbeige 4.3 does not: its template has a Chinese default line, but that line is only the fallback for a conversation with no system message, and DynaMoE always sends one, so the persona is deliberately not injected.
- In DynaMoE, your custom system prompt entered in Settings is never overwritten; instead, it is merged *in conjunction* with the model's mandatory instruct requirements.
- **Which prompt is used.** The Generation tab's **User Default System Prompt** is the persona for every conversation. A profile (Models ▸ Configure Profiles) carries its own **Profile System Prompt**: if you customized that prompt, the profile's prompt wins; if the profile is still on its shipped prompt, the saved User Default System Prompt is used instead. With no saved default, the shipped Coder/Assistant prompts apply unchanged. Pressing **Save** in the Generation tab's Active Profile banner stores the shipped prompt (not the live default) when the profile was still on its shipped prompt, so the profile keeps deferring to the User Default System Prompt.
- Example merged prompt:
  ```text
  [Model Instruct Persona: You are Ornith, a helpful AI assistant developed by...]
  
  [User Guidelines: Respond concisely in clean GitHub Flavored Markdown. Prioritize idiomatic Swift code.]
  ```

---

### JetSpec Speculative Tree Acceleration
JetSpec accelerates token generation by proposing structured trees of candidate tokens in parallel and scoring them all at once using **tree-causal attention masking**.

- **Enable JetSpec**: Toggles the speculative drafting engine.
- **Tree Depth ($D$)**: How many speculative sequential steps ahead to draft ($1\text{–}5$). Recommended: $2\text{–}3$.
- **Branching Factor ($B$)**: How many alternative candidate paths to expand per node ($1\text{–}4$). Recommended: $2$.
- **Max Active Expert Cap ($E_{\text{max}}$)**: Dynamic pruning threshold for MoE models. When the union of active experts across candidate tree branches exceeds $E_{\text{max}}$, low-confidence speculative branches are pruned to protect SSD streaming bandwidth. Recommended: $8\text{–}12$.

> [!IMPORTANT]
> JetSpec requires a routed-expert (MoE) model. It is ineligible for dense checkpoints (a dense checkpoint has one expert and no routing, so every draft node would be verified against a topology that does not exist), for linear-recurrence models such as Ornith 1.5's Gated DeltaNet layers (state updates are already $O(1)$ and state branching adds memory), for Spark models, and for any FP8 KV cache.

---

## 5. Memory & SSD Management

The **Memory & SSD** section controls how model weights and runtime caches are allocated across Apple Silicon's Unified Memory Architecture (UMA) and NVMe storage.

```text
┌────────────────────────────────────────────────────────────────────────┐
│  Memory & SSD Section                                                  │
│  Memory Execution Mode:  [ Auto (Smart) ]  [ Full RAM ]  [ SSD Stream ]│
│  Memory Budget Mode:     [ Balanced (16GB) ▾ ]                         │
│  KV Cache Precision:     [ FP16 ▾ ]                                    │
│  Lookahead Prefetching:  [ON]  Depth: 2 layers                         │
│                                                                        │
│  Live Working Set:                                                     │
│  • Resident RSS: 5.42 GB / 16.0 GB      • Cache Hit Rate: 98.4%        │
│  • Resident Experts: 512 / 512           • Paging Latency: 0.12 ms      │
└────────────────────────────────────────────────────────────────────────┘
```

### Memory Execution Modes
- **Auto (Smart)** *(Recommended)*: DynaMoE calculates the model footprint against total unified RAM. If sufficient RAM headroom exists ($\ge 25\%$), it pins the model in memory. If the model exceeds available RAM, it automatically engages SSD streaming.
- **Full RAM**: Locks the entire model backbone and all MoE experts into physical memory via `posix_madvise(POSIX_MADV_WILLNEED)`. Guarantees maximum token throughput without disk reads.
- **SSD Streaming**: Keeps only embedding tables, normalizations, and routing networks in RAM while streaming active MoE experts on demand from SSD storage.

### Memory Budget Modes & Limits
Sets the memory envelope for the process to avoid triggering macOS system-wide memory compression or paging:
- **8 GB**: Best for 16GB Macs with heavy background multitasking (about a 6.5 GB working-set target, 480 resident experts).
- **16 GB**: Default (about an 11.5 GB working-set target, 1,280 resident experts).
- **Unrestricted**: No expert-eviction target, but the KV budget is still capped at 75% of physical RAM.

### KV Cache Precision
Controls the floating-point representation of the autoregressive key-value cache:
- **FP32**: Full 32-bit precision. Highest numerical fidelity, largest memory footprint.
- **FP16**: Half precision. 50% memory reduction compared to FP32 with zero noticeable degradation in generation quality. Default for most configurations.
- **FP8**: 8-bit quantized KV cache with one FP16 scale per (token, KV head) for K and V. Reduces KV cache memory by 75%, enabling 32k+ token contexts on 16GB Macs without memory pressure.
- **Family overrides**: Ling models (Ling 3.0 Tiny and the MLA family) are FP16-only: any other choice is overridden to FP16, because their MLA KV kernels are F16-only. Gemma 4 falls back from FP8 to FP16 when its FP8 kernels are unavailable.

**Long context needs FP8 KV.** The row ceiling is derived from the checkpoint's own `max_position_embeddings` (floored at 32,768 rows and capped at 262,144) instead of a flat 32,768, so a long-context model can be driven past 32k when the machine affords it, and the KV budget, not that ceiling, is what decides. The bytes are what bind. A 52-layer dense model with 8 KV heads of 128 costs 4 KB per layer per logical token at FP16 (1024 stride x 2 tensors x 2 bytes), i.e. about 208 KB per token across the 52 layers (52 slots x 1024 stride x 2 tensors x 2 bytes). So a 66 GB checkpoint on a 128 GB Mac leaves roughly 27 GB of KV budget in Unrestricted mode: about 130k rows at FP16, versus about 260k at FP8 (the FP8 cache also carries one FP16 scale per (token, KV head) for K and V, about 1.6% on top). That FP8 figure sits within a few percent of the 262,144-row policy ceiling, so at FP8 the KV budget stops being the binding constraint before the ceiling does. Past roughly 100k rows, switch the KV cache to FP8 E4M3; below that FP16 is the better trade.

### Inkling 2 KV Format
Shown only while an Inkling 2 Mini checkpoint is loaded. Inkling 2 keeps its own KV store rather than the generic FP8 cache above, because the sequence and the GPU staging buffers are built for one form per turn:
- **FP32**: The reference graph's own form. Default, and what every parity test compares against.
- **INT8**: One signed byte per element plus an FP16 scale per KV head and token, using DynaMoE's `scale = max(abs(x), 1e-7) / 127` rule. 75% less KV memory, which is what makes a long conversation affordable on a 16 GB Mac - and it is the faster form at depth, not the cheaper-but-slower one: at 32,768 positions a walk runs 56.6 ms per position at INT8 against 59.8-60.2 at FP32, with the same greedy continuation.

The choice applies to the next turn: the cache, the device staging buffers, and the reported context budget are all priced at the form it selects. Switching mid-conversation re-prefills, because the pinned prefix's bytes are only valid in the form that wrote them. Both forms batch their prefill - up to eight positions per schedule - so choosing INT8 costs nothing at the front of a long prompt either.

### Mistral 5 Nano (NemoChonk)
Shown only while a `NemoChonk-Nano-95B-A7B-Preview` checkpoint is loaded. The family ships no `config.json` (its snapshot carries `params.json`), so the app identifies it from that file and its own `tekken.json` tokenizer.

- **KV cache**: the family keeps its own per-block state (32 GDP blocks' recurrent and convolution state, 8 sparse blocks' K/V and indexer rows) rather than the generic FP8 cache above, so the generic KV precision selector does not apply to it. Its context is what the machine's RAM budget affords, inside a policy ceiling of 262,144 positions and above a 32,768-position floor (or what the machine's RAM budget affords, if less): the checkpoint's architectural window is 1,048,576 positions, and `ModelConfig.nemoChonkBridge` publishes `NemoChonkContextBudget.policyCeilingRows` (the declared window through the policy's 262,144 absolute maximum, never below 32,768) as the bridged config's `max_position_embeddings` so the Settings slider, the `/v1/models` `context_length` and the prompt-fit refusal agree on the ceiling. What a turn ALLOCATES is the 32,768-position floor (671 MB) grown to hold the prompt plus its reply and capped by the budget (`NemoChonkContextBudget.provisionedRows`), so a short prompt does not pay for a 262,144-row cache (5.37 GB) and a long one is not refused at 32,768. A prompt past the provisioned cache is refused as `400` + `context_length_exceeded` rather than run.
- **Routed-expert arena**: the 47.92 GB routed-expert bank streams through an arena of wired slots fed by `pread` (the mapped-shard fast path is the default), capped at its measured saturation point (2,048 slots, 53.7% hit rate on the reference prompt). `dynamoe_nemochonk_arena_slots` overrides the capacity; the floor is one prefill BLOCK's routing (`prefillBlockWidth` positions x `num_experts_per_tok`, 80 experts on the published checkpoint) — below that the block's own encode would evict slots it still holds. When the arena cannot be installed the routed experts read from the shard mappings instead and the log says so; the device graph still runs.
- **Device graph**: `NemoChonkMetalForward` runs the 40-block trunk on the GPU. If Metal is unavailable the turn falls back to the host graph by name and logs which; `dynamoe_nemochonk_device_off` forces the host graph.
- **Thinking**: the template's `reasoning_effort` is low/high/max (default high), and the Thinking menu offers exactly those three words — the ladder is read from the checkpoint's own `tekken.json` (`model_settings_builder.reasoning_effort.values`), so `max` is a menu choice like any other. Choosing a level turns thinking on; "Thinking Off" stays at the floor (`low`), because the template has no "off" value and a turn that asked for no reasoning must not be handed the top effort. The choice is stored per conversation and dropped when the conversation switches models (it was chosen against the previous one). `defaults write DRP.DynaMoE dynamoe_nemochonk_effort -string max` (also `low` / `high`) sets a machine-wide fallback for conversations that have not chosen; the conversation's own choice wins over it, and a word the checkpoint's ladder does not publish is ignored either way. Because the effort is part of the prompt, changing it re-prefills and invalidates a recorded turn's prefix pin. The local API server has no per-conversation menu: over the wire, `max` is reachable only through the `dynamoe_nemochonk_effort` fallback (a client's explicit `reasoning_effort` wins over it, and the protocol's vocabulary is the two levels `low`/`high`).
- **Images**: the Pixtral tower is built from the checkpoint's own vision tensors on the first image turn; the span is priced before it is encoded and an encoded span is cached by content digest.

### Speculative MoE Lookahead Prefetching
When running sparse MoE models in SSD streaming mode:
- **Lookahead Prefetching**: Predicts upcoming layer expert activations and triggers asynchronous kernel paging (`POSIX_MADV_WILLNEED`) via a background thread pool before the GPU finishes the current layer.
- **Prefetch Depth**: Number of layers ahead to issue prefetch instructions ($1\text{–}2$, default $1$). Recommended: $2$.

### Live Diagnostics & Working Set Metrics
- **DynaMoE Memory**: Total RAM attributable to DynaMoE — Darwin's `phys_footprint` (dirty heap, compressed memory, IOKit/GPU, including the FlashMoE pinned backbone) **plus** the clean file-backed model weights held in the Unified Memory Buffer Cache. Activity Monitor's *Memory* column shows only the footprint, so it omits those multi-GB weight pages; the cache share is reclaimable under memory pressure. The tooltip breaks the total into footprint, cache, and resident pages (RSIZE).
- **Cache Hit Rate**: Percentage of expert routing requests served directly from RAM without SSD I/O.
- **Prefetch Efficiency**: Ratio of prefetched pages that were successfully utilized.

### Cache Maintenance: Flush vs. Pre-Fault
- **Flush Cache**: Invokes `posix_madvise(POSIX_MADV_DONTNEED)` across all unpinned expert buffers, freeing system RAM immediately.
- **Pre-Fault All**: Pre-reads all SafeTensors or packed binary shards sequentially into system file cache, warming the model before timing-critical benchmarks.

---

## 6. Agent & Tools

The **Agent & Tools** section configures DynaMoE's autonomous agent engine, tool-calling loop, and external search integrations.

```text
┌────────────────────────────────────────────────────────────────────────┐
│  Agent & Tools Section                                                 │
│  Autonomous Tool Calling:  [ON]                                        │
│  Working Directory:        [/Users/username/Workspace/Projects] [Pick] │
│  Max Tool Output:          [4000 characters ▾]                         │
│  Max Agent Steps:          [15 steps ▾]  No limit [ ]                  │
│                                                                        │
│  Search Providers:                                                     │
│  • Headless Chrome: [Active - Local Browser Automation]                │
│  • Custom Chrome Binary: [/Applications/Google Chrome.app/...]         │
│  • Brave Search API Key: [••••••••••••••••••••••••••••••••]            │
└────────────────────────────────────────────────────────────────────────┘
```

### Global Agent Enablement & Sandbox Directory
- **Enable Agent Tools**: When active, DynaMoE detects JSON tool-calling syntax in model responses and automatically executes local system functions, returning the tool result back into the prompt context for multi-turn reasoning.
- **Agent Working Directory**: Defines the sandboxed local filesystem directory for file read/write operations and terminal command execution. DynaMoE restricts file modifications to this directory to protect your operating system.
- **Toolbar Pull Request Lookup** (`dynamoe_git_pull_request_lookup`, default on): the toolbar's git pill runs `gh pr list` for the checked-out branch, using the GitHub credentials `gh` stores in `~/.config/gh`, to show the open PR number. Turn it off to keep the branch chip only and never spawn `gh`; a cached PR chip is dropped on the next probe without a relaunch. `gh` is found through the same curated PATH as the agent's shell tools (Homebrew, `/usr/local/bin`, `~/.local/bin`, `~/.cargo/bin`, then the inherited PATH), so an install outside those directories degrades silently to the branch chip. An operator who authenticates `gh` through a `GH_TOKEN` / `GITHUB_TOKEN` environment variable instead of `~/.config/gh` gets the branch chip only: the app strips credential-shaped variables from every child process it spawns, so `gh` never sees the token.

### Safety Limits
- **Max Tool Output (tokens)**: Token budget per tool result (1,000 to 16,000 tokens, `dynamoe_max_tool_output_length`). Observations are rendered as plain text and truncated head/tail at line boundaries, which prevents large file dumps from exhausting the context window. The effective budget is also clamped to 10% of the context window of the model actually serving the turn (`AgentHarness.maximumToolOutputShareOfContext`): a local weights turn uses its local provisioned context, a cloud chat uses its provider's recorded window, and a subagent run uses its own backend's window (never a local checkpoint's window for a cloud run). On a 32,768-position model a 16,000-token setting becomes 3,276 tokens, so one result can never take half of a small model's window.
- **Max Autonomous Steps**: Hard limit on sequential tool execution cycles (1 to 100 steps) per user prompt. Prevents infinite tool-calling loops. Past about 40 steps a local model usually exhausts the KV budget first, so the run stops with a capacity error rather than the step limit.
- **Turbo Mode** (`dynamoe_agent_turbo_mode`): when on, state-changing tool calls run without an approval card. It never bypasses a call that edits DynaMoE's own preferences (`defaults write` on the app's domain, a `plutil` edit of its plist, `killall cfprefsd`), and an MCP call is always state-changing.
- **Grammar-Constrained Tool Sampling** (`dynamoe_agent_grammar_masking`, default on): masks impossible tokens so a tool call cannot be emitted malformed.
- **Subagents** (`dynamoe_subagents_enabled` and `dynamoe_subagent_*`): **Enable background subagents** is the master switch and is **off by default**. An install that used subagents before this switch existed is migrated once at launch: if any `dynamoe_subagent_*` setting was changed or a stored run exists, the switch is seeded **on**, and an explicitly stored value is never overridden, so a fresh install still starts off. While it is off, the four delegation tools (`spawn_subagent`, `get_subagent_status`, `send_subagent_message`, `list_subagents`) are withheld from discovery, loading and execution, and the coordinator prompt carries no delegation duties on either backend. `apply_subagent_changes` stays available on purpose: it never spawns, so a run that finishes after the switch goes off can still land its isolated changes (or the operator can apply them in the Inspector). Plan mode still withholds it, and the prompt says so rather than promising it. The switch is read at use time, so it applies on the next turn without a relaunch; a run already in flight still finishes, its report is relayed, and the prompt says to present it, and stored history stays in the Inspector. Turning it on exposes the delegated-run backend and cloud model, per-provider and per-session cost caps, the local cost limit, queue and approval timeouts, and AFM capacity; retention (days and run count) and notifications stay live either way, because they govern stored runs rather than delegation. See SUBAGENTS.md for what each one bounds.
- **Codebase Indexing**: builds the local semantic index (Apple `NaturalLanguage` embeddings, a Metal cosine kernel, BM25 and Reciprocal Rank Fusion) that `codebase_search` reads.
- **Custom Paths & Fallbacks**: loads a model from a folder or a single safetensors file outside the Hugging Face cache, e.g. from an external SSD.
- **No Limit**: turns the step ceiling off (`dynamoe_agent_max_steps_unlimited`). The slider keeps your last finite number and goes inert, so switching back restores it; the step value label is hidden while the switch is on, since the switch itself says the run is uncapped. A run is then bounded only by the model calling `complete`, a tool loop guard (a failed-call streak, a repeated failing call, or the web-search budget of 12 per run), the model's context limit (the KV budget for local weights, the context window for a cloud provider), or **Stop**. Use it for long autonomous work — a large refactor or a multi-file migration — where a fixed count would cut the agent off mid-task. The cost is transcript growth: every extra step appends an assistant message and lengthens the prompt, so a local model on a small machine will usually hit its KV ceiling long before any count would have stopped it. The loop guard is progress-aware: successful calls, including repeated status polls, are never counted as repeats, and a successful write/edit clears the failure window, so a long build + run + tests cycle is not cut off. Also settable via `defaults write DRP.DynaMoE dynamoe_agent_max_steps_unlimited -bool true`.

### Plan Mode (Read-Only Architect)
Plan Mode makes the agent investigate and propose instead of acting. It is a per-conversation mode, so one chat can be planning while another is coding.

- **Enter**: click the mode pill beside Turbo, press **⇧⌘P**, or type `/plan`. `/plan off` (or clicking the pill again) returns to Code Mode. Entering Plan Mode turns Agent Tools on, because planning needs something to read with — and turning Agent Tools off leaves Plan Mode with them, since the directive, the read tools and the handoff all belong to the agent surface. A backend with no tool loop cannot run the mode, so entry is refused with a message rather than flipping a mode its turns cannot carry: the Apple Foundation Model (plain chat), and any cloud provider registered without tool support. A cloud model that does call tools plans normally — the same directive, read tools and marker contract go out in its system prompt, with the withheld tools absent from its `tools` array.
- **What it withholds**: `file_write`, `file_edit`, `shell_run`, `git_commit`, `complete`, and every `mcp__*` tool. That is enforced in three places rather than merely asked of the model: the tools are absent from the prompt and the cloud `tools` array, they are withheld from the constrained-sampling grammar, and `executeTool` refuses them if one is somehow emitted.
- **What it keeps**: file reads, glob/grep, codebase search, symbol and reference lookup, `git_status`/`git_diff`, web search and fetch, lint diagnostics, and the tool-discovery tools. Entering the mode loads a small read core (`file_read`, `grep_search`, `find_files`, `codebase_search`, `ask_user`) so an investigation does not open with a discovery step; the rest is one `tools_load` away, which keeps each plan prompt's schema block small. Subagents spawned in Plan Mode inherit the restriction, so delegation cannot route around it — including the Test Runner archetype, whose shell pipeline is withheld rather than lifting a command out of the task text and running it.
- **Refining questions**: after the initial analysis and before writing the final plan, a Plan Mode turn can call `ask_user` with 1–5 structured questions (`yes_no`, `single_choice`, `multi_choice`, `free_text`) when the answers would change the plan. The directive orders it to investigate first and never ask what the code, tests or docs already answer. The call parks the turn and renders a question card under the tool call in the transcript (`Send answers` once every question has an answer, or `Skip`); the answers come back as the tool's result in the SAME turn, so the agent folds them into the plan without spending a user turn. The sidebar row shows a question-mark icon and the notice line names the question count while it waits. **Skip** lets the agent continue with explicitly stated assumptions; **Stop** (or interrupt-and-send) cancels the waiting question and ends the turn. A question left pending when the app quits is marked interrupted on the next launch. Background subagents can never ask the user: `ask_user` is forbidden in their run-scoped harness. In Code Mode the tool is installed but not loaded by default; it is one `tools_load` away.
- **The deliverable**: the model opens its final reply with `<!-- DYNAMOE_PLAN_START -->` and ends it with `<!-- DYNAMOE_PLAN_READY -->`. That reply renders as an **Implementation Plan** card, and a handoff bar offers **Start coding**, **Code with Turbo**, or **Revise plan**. Approving switches the conversation to Code Mode, re-arms the write tools, and sends "Implement the plan." as a normal user turn. The marker lines stay in the committed history (they are stripped at render time only), so later turns keep seeing the convention the model was taught; a model that echoes an old marker in an ordinary reply can therefore raise a plan card without having planned, which is why the card is presentation and the handoff bar plus the mode pill remain the controls.
- **Turbo** has nothing to auto-approve while planning, because no write tools exist. The handoff asks explicitly, and "Code with Turbo" is how it gets turned on for the implementation turn.
- **Failure states**: a plan that never reaches the end marker shows no handoff, and the mode pill is always the way back. Dismissing the bar and pressing Return in an empty composer brings it back. The bar only describes the newest plan no later user turn has overtaken, so a follow-up question answered without markers does not resurrect an older plan. Leaving Plan Mode by any route restores the coder surface.
- **The mode belongs to the turn as well as the conversation**: the pill, `/plan` and the handoff are all refused while a turn is running, because the live turn's prompt, grammar and tool surface were built for the mode it started in. The handoff bar is hidden until the plan's turn finishes, and its approve buttons are disabled while another turn holds the engine. An approval whose send is refused (no engine slot, an unusable cloud client) puts the conversation back in Plan Mode with the transcript unchanged rather than leaving it in Code Mode with nothing sent or a dangling "Implement the plan." turn. Switching to a backend that cannot call tools — the Apple Foundation Model, or a cloud model registered without tool support — ends Plan Mode on the conversations that backend serves rather than stranding them in a mode whose pill is hidden. A `/plan` argument that is neither `on` nor `off` (a typo such as `/plan off.`) is sent as ordinary text instead of being guessed at, and `/plan` is still available while a `/compact` pass runs (only `/compact` collides with itself).

### Search Integrations
- **Headless Chrome Web Search (De Facto Built-In)**: Built-in, privacy-preserving web search executed via a local sandboxed browser instance (`--headless=new --dump-dom`). Automatically executes client-side JavaScript, renders complex web pages, and extracts structured titles, URLs, and real-time snippets with **zero API keys or external tracking**. Automatically detects Google Chrome, Chromium, Brave, or Microsoft Edge, with an optional user override for custom binary paths.
- **Brave Search API**: Optional cloud search integration. Enter your Brave Search API key to route queries through Brave's structured search API.

### Built-In Local Tools Reference
DynaMoE equips models with the following native tools:
1. `shell_run(command)`: Executes shell commands in the sandboxed directory with timeout and exit code monitoring.
2. `file_read(path, start_line, end_line)`: Reads files line-by-line with bounds checking.
3. `file_write(path, content)`: Creates or updates files with automated parent directory creation and compiler feedback.
4. `file_edit(path, target_content, replacement_content)`: High-precision search-and-replace code editing with self-healing compiler feedback.
5. `find_files(pattern, max_depth)` & `grep_search(query, regex)`: Fast glob discovery and ripgrep text/regex search.
6. `codebase_search(query)`: Hybrid BM25 & Metal GPU vector embeddings search across AST code chunks.
7. `spawn_subagent(role, goal)`: Spawns isolated background subagents for parallel research, test running, or optimization.
8. `git_status`, `git_diff`, `git_commit`: Complete Git version control management.
9. `lint_diagnostics(file_path)`: Native compiler error detection and self-healing diagnostics.
10. `web_search(query)`: Live web search via local Headless Chrome browser automation (with Brave fallback).
11. `web_fetch(url)`: Fetches web pages with client-side JavaScript execution via Headless Chrome DOM dumping and markdown extraction.
12. `skill_load(name, file, offset)`: Reads an installed skill's `SKILL.md` or one of its support files; with no arguments it lists every installed skill. See [Skills](#skills).
13. `subq_decide(state, questions, images)`: Asks SubQ's decisions-only model for probabilities and confidence on yes/no, choice and score questions. Requires a SubQ key.

### Model Context Protocol (MCP) Servers
MCP lets DynaMoE use tools that ship as separate programs or remote services instead of compiled-in Swift. Servers are declared in one JSON file; the **MCP Servers** card in this section shows their live status and lets you add, edit, enable, restart, and remove them.

```text
┌────────────────────────────────────────────────────────────────────────┐
│  MCP Servers                                                           │
│  Enable MCP Servers: [ON]                                              │
│  ~/Library/Application Support/DynaMoE/mcp.json                        │
│  [Open Config File] [Reveal] [Reload] [Edit as JSON]                   │
│                                                                        │
│  Configured Servers (2)                                                │
│  ● filesystem   [Ready · 11]        stdio   [ON]                       │
│      npx -y @modelcontextprotocol/server-filesystem ${workspace}       │
│      ▸ 11 tools discovered                                             │
│  ● linear       [Failed]            http    [ON]                       │
│      https://mcp.linear.app/mcp                                        │
│      HTTP 401: unauthorized                                            │
│  [+ Add Server…]  [Restart All]                                        │
└────────────────────────────────────────────────────────────────────────┘
```

#### Configuration File

The file at `~/Library/Application Support/DynaMoE/mcp.json` is the single source of truth. Editing it by hand is fully supported: a watcher picks up the change and reconciles live connections (an edit that lands mid-generation waits for the turn to end, so a running tool call is never killed).

```json
{
  "version": 1,
  "mcpServers": {
    "filesystem": {
      "enabled": true,
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "${workspace}"],
      "env": { "LOG_LEVEL": "warn" },
      "cwd": "${workspace}",
      "startupTimeoutSec": 30,
      "toolTimeoutSec": 120
    },
    "linear": {
      "enabled": true,
      "url": "https://mcp.linear.app/mcp",
      "headers": { "Authorization": "${keychain:dynamoe.mcp.linear.Authorization}" }
    }
  }
}
```

- **Transport is inferred**: a `command` means **stdio** (DynaMoE launches the program as a child process and speaks JSON-RPC over its stdin/stdout); a `url` means **Streamable HTTP**. Declare exactly one of the two.
- **`enabled`** defaults to `true` when omitted, so a config pasted from another client works as-is.
- **Server names** may contain letters, digits, `-` and `_`. They may not contain `__` or end with `_`, because tool names are built as `mcp__<server>__<tool>`: a name ending in `_` would run into that separator and share tool names with the name without it.
- **Secrets**: any env value or header may be a `${keychain:...}` token instead of plaintext. The Settings form has a per-field **Keychain** checkbox that stores the value in the Keychain and writes only the token to disk.
- **Keychain access**: shipped builds keep these items in the data protection keychain, where access is granted by the app's code-signing identity rather than by a per-item prompt, so an update never asks again. "Is a credential stored?" is answered from item attributes, which macOS returns without a dialog, so nothing here asks for access at launch. If a token still lives in the keychain an older version wrote, the **Stored Credentials** card (Agent & Tools, and Cloud Providers) copies it forward with one system prompt per credential.
- **Other tokens**: `${env:NAME}` reads an environment variable; `${workspace}` is the agent working directory. Tokens are expanded when a server connects and are never written back, so changing the workspace reconnects every server that uses `${workspace}` instead of leaving it scoped to the previous project.

#### Tool Discovery & Loading

Discovered tools are added to the tool catalog as `mcp__<server>__<tool>` but are **not loaded into the prompt**. This is deliberate: loaded schemas cost prefill tokens on every turn, and DynaMoE's agent keeps only a small core set loaded. The model calls `tools_discover` (filter by category `mcp`), then `tools_load` with the tools a task needs.

Each server's row has a disclosure listing its tools with a **Load** button, which does the same thing without spending a model turn.

#### Safety Model

- **Every MCP tool call requires confirmation**, even for tools a server marks read-only, unless **Turbo Mode** is on. A remote server can do anything, including writing files and spending money, and its annotations are claims rather than guarantees.
- **MCP servers are unsandboxed local programs or network endpoints.** They run with the same privileges as `shell_run`. Only add servers you trust.
- Removing a server from Settings stops it and deletes its Keychain entries. Editing it out of the JSON by hand stops it but leaves the secrets, so a transient edit cannot lose a credential.
- Failures are terminal: a server that cannot start stays `Failed` with its error (and the tail of its stderr) shown until you press **Restart** or change its config. Nothing retries in a loop.

#### Troubleshooting

- **`Failed` with `env: npx: No such file or directory`**: the command is not on the app's PATH. DynaMoE injects `/opt/homebrew/bin`, `/usr/local/bin`, `~/.cargo/bin` and `~/.local/bin`, so installing via Homebrew is usually enough. Otherwise use an absolute path.
- **First start is slow**: `npx -y` downloads the package on first use. Raise `startupTimeoutSec` if the default 30 s is not enough.
- **`HTTP 404` after it worked before**: the HTTP session expired. Press **Restart**.
- **Tools exist but the model never calls them**: MCP tools are lazily loaded by design. Ask the model to discover tools, or press **Load** on the tool in this card.

### Skills

Skills are procedure documents the agent carries without paying for them on every turn. A skill is a folder containing a `SKILL.md`: a short frontmatter block (name and description) followed by the procedure as Markdown. The system prompt lists only the name and description; the model reads the procedure with `skill_load` when a description matches the task. Scripts, references and assets live in the same folder and are read on demand.

DynaMoE scans three locations by default, in this order (a later folder wins a name collision):

1. `~/.agents/skills` — shared with other Agent Skills hosts
2. `~/.claude/skills` — shared with Claude Code
3. `~/Library/Application Support/DynaMoE/skills` — app-managed; **Install Starter** writes here

The app-managed folder comes last on purpose: installing a starter is an explicit choice, so it takes effect even when an older copy of the same skill is still in a shared folder. A project folder added through `extraRoots` comes after all three, so it can override the app copy. A skill reached through two roots (the common `~/.claude/skills` → `~/.agents/skills` symlink layout) is scanned once and is not reported as a collision.

Additional folders (a workspace's `.agents/skills`, for example) go in `extraRoots`. Nothing outside these folders is scanned, and a folder of scripts without a `SKILL.md` is silently ignored.

```text
┌────────────────────────────────────────────────────────────────────────┐
│  Skills                                                                │
│  Enable Skills: [ON]                                                   │
│  ~/Library/Application Support/DynaMoE/skills.json                     │
│  [Open Config File] [Reveal] [Reload] [Edit as JSON]                   │
│  3 folder(s) scanned · 2 skill(s) found · 2 enabled                    │
│                                                                        │
│  Installed Skills (2)                                                  │
│  * subq-decisions   [ALWAYS]  Application Support  [eye] [folder] [ON] │
│      Use when a judgment reduces to a structured question …            │
│  * pdf-tools        ~/.agents/skills              [eye] [folder] [ON]  │
│      Use when the task needs forms, extraction or page rendering …     │
│  [Install Starter] [Add Root Folder…] [App Skills Folder]              │
└────────────────────────────────────────────────────────────────────────┘
```
(An example list: `subq-decisions` is the one bundled starter; other skills are installed by you.)

#### The SKILL.md Format

```markdown
---
name: subq-decisions
description: "Use when a judgment reduces to a structured question — a yes/no gate, routing, triage, classification, or scoring — using SubQ's decisions-only model."
always: true
user-invocable: true
metadata:
  version: 1.0.0
---

# SubQ Decisions

The procedure. Any supporting files sit beside this file in `scripts/`,
`reference/` or `assets/`.
```

| Field | Required | Meaning |
|---|---|---|
| `name` | yes | The skill's address. Letters, digits and single dashes, at most 64 characters, and it **must match the folder name**. |
| `description` | yes | What tells the model **when** the skill applies. Clipped to 320 characters in the prompt, so keep the trigger inside that budget. Write it as a trigger, not a summary of the procedure. |
| `always` | no | Renders an "Always invoke" rule into every **agent** prompt (the local agent turn and the cloud tool-calling turn). A plain chat with Agent Tools off has no skills section and no `skill_load`, so the rule has no effect there. At most three skills may use it; a fourth is reported in the card instead of silently bloating the prompt. |
| `user-invocable` | no | Accepted for parity with other Agent Skills hosts. DynaMoE has no user-invocation command yet, so it has no effect. |
| `disable-model-invocation` | no | `true` means the author forbids the model from invoking the skill on its own. Because this build's only invocation surface is the model's, such a skill is not advertised and `skill_load` refuses it. |
| `metadata` | no | Free-form map for other hosts. DynaMoE reads nothing from it. |

Values may be plain, single-quoted, double-quoted, or block scalars (`|` and `>` with chomping indicators). CRLF line endings are accepted. An unknown field is reported as a warning rather than silently ignored, because a field another host honours (for example `allowed-tools`) is *not* enforced here.

#### The `skills.json` File

`~/Library/Application Support/DynaMoE/skills.json` is the source of truth for the folder list and the enable state. It is created on first launch and can be hand-edited; a watcher picks up external edits without a restart.

```json
{
  "version": 1,
  "enabled": true,
  "extraRoots": ["~/Workspace/my-project/.agents/skills"],
  "disabledSkills": ["noisy-skill"],
  "maxAdvertised": 25,
  "advertisedCharacters": 6000
}
```

- **`extraRoots`** — whole folders whose immediate subfolders are skills. `~` is expanded and every entry must be an absolute path; a relative path is ignored with a warning (the app has no working directory to resolve it against). A missing folder is a warning, not an error.
- **`disabledSkills`** — names hidden from the prompt and refused by `skill_load`. A disabled skill stays visible in the card so it can be re-enabled.
- **`maxAdvertised`** / **`advertisedCharacters`** — the prompt budget for the section. When the list is trimmed the model is told how many skills were omitted and that `skill_load` with no arguments lists them all.

#### How a Skill Reaches the Model

`skill_load` is a core tool, present from the first turn (it is unloaded while the master switch is off, so its schema is not paid for):

1. **`skill_load` with no arguments** lists every enabled skill with its base directory. This is how the model recovers the list after `/compact` truncates older tool results.
2. **`skill_load` with a `name`** returns the `SKILL.md` body, the skill's absolute base directory, and a listing of its support files. The base directory matters: a shell-backed skill resolves its own launcher relative to `<base-dir>`.
3. **`skill_load` with `name` and `file`** reads one support file. Paths are relative to the skill folder; anything that escapes it (`..`, an absolute path, a symlink pointing outside) is refused.

Long bodies are paged exactly like `file_read`: the result reports `next_offset` and a continuation hint, and passing `offset` returns the next slice.

**Changing a skill costs a re-prefill.** The `# Skills` block is part of the system prompt, and the prompt is pinned for the conversation's KV prefix. Enabling a skill, adding a folder, or dropping in a new skill changes that block, so the next turn re-prefills the conversation. Nothing is lost, but on a large local checkpoint the first token after the change is slow. Editing a `SKILL.md` body does *not* change the block, so it costs nothing until the skill is loaded again.

#### Always-On Skills

`always: true` is the file-based equivalent of writing "always use this skill" into the system prompt. It renders as:

```text
## Always invoke
- subq-decisions: any judgment that reduces to a structured question — yes/no gate,
  routing, triage, classification, guardrail, scoring — even when not asked.
```

Use it sparingly. Every always-on line is paid on every turn of every conversation, and at most three are rendered.

#### SubQ Decisions (`subq_decide`)

The first skill that needs a real capability. SubQ's `subq-snap-preview` is a **decisions-only** model: it answers typed questions about a `state` (yes/no gates, routing, triage, ordered scoring) with probabilities and confidence. It is not a chat model and cannot be registered in Cloud Providers as one.

Two ways to give it a key, tried in this order:

1. **A Cloud Provider for SubQ.** Add a provider with base URL `https://api.subq.ai/v1` and a key. `subq_decide` reuses that key; no chat model has to be registered for it. (The same provider serves chat if SubQ publishes a chat model.)
2. **The key field in this card**, stored in the Keychain under the service `DRP.DynaMoE.skills` with account `dynamoe.skill.subq-decisions.apikey`. Nothing is written to `skills.json`.

Create a key at [console.subq.ai](https://console.subq.ai). Pricing is $0.05 per 1M input tokens; output is free. Use **Test** to spend one tiny decision and confirm the key works.

The **Install subq-decisions Starter** button writes the canonical skill into the app skills folder. An existing copy is never overwritten.

`subq_decide` is seeded into the prompt only when a key resolves, so a machine without a key pays zero tokens for it. Adding a SubQ Cloud Provider or saving a key arms it immediately; no relaunch is needed. The endpoint must be `https://` unless it is a loopback host (a local proxy), because the key is sent as a Bearer token, and a redirect that would drop TLS is refused rather than followed. A call that uploads local images, or that talks to a host other than `api.subq.ai`, asks for approval first. When the key is missing, rejected (401), out of credit (402), rate-limited (429) or SubQ is down (503), the tool refuses with the fix rather than falling back silently, and the skill tells the model to decide itself and say the decision was not SubQ-verified.

#### Shell-Backed Design Skills

DynaMoE ships exactly one skill, the `subq-decisions` starter; everything else is installed by you. A shell-backed design skill (the external `impeccable` skill is one example) keeps its workflow in `<base-dir>/scripts/`, so it needs `shell_run`. Plan Mode withholds `shell_run`, so a plan turn can read the skill but cannot run its detector; switch to Code Mode before using it.

Skills are otherwise runtime-agnostic: whatever the `SKILL.md` tells the model to run goes through `shell_run`, with the curated PATH (Homebrew, cargo, `~/.local/bin`) and the same approval rules as any other command.

#### Safety Model

- **A skill is text.** Loading one executes nothing. Its scripts run only when the model calls `shell_run`, which is approval-gated unless Turbo Mode is on.
- **Credentials stay in the Keychain.** A skill may instruct the model to use a tool that needs a secret (`subq_decide`), but no secret is written to `skills.json`, a prompt, or a log line. `SUBQ_API_KEY` is also removed from every process `shell_run` spawns, so `printenv` cannot read the environment fallback.
- **Skills are scanned from three fixed locations plus the folders you list.** Adding a root is deliberate; there is no implicit workspace scan.
- **Skill files are readable without approval, like any other file.** A skill can point the model at commands; review third-party skills before installing them, the same way you would review an MCP server.

#### Troubleshooting

- **A skill I edited is not listed**: check the folder's immediate contents have a `SKILL.md`, that `name` matches the folder exactly, and that the root is one of the three built-in paths or in `extraRoots`. The card shows the reason for each refused item (the first ten, then a count; the rest are still enforced).
- **The model never loads a skill**: confirm **Enable Skills** is on and the skill is enabled; ask for the task the description covers. The prompt tells the model to call `skill_load` before acting on a matching description.
- **My edit had no effect**: two folders may define the same name. The later root wins and the card reports the shadowed copy with both paths.
- **A skill is silently ignored**: `name` that does not match its folder is an error, and the skill is not loaded at all. The card says which folder it expected.
- **`subq_decide` says no key**: add a Cloud Provider for `api.subq.ai` or paste a key in this card; the status badge reads **No Key** until one resolves.
- **The first turn after adding a skill is slow**: the skills block is in the system prompt, so the pinned KV prefix is invalidated and the conversation re-prefills once.

---

## 7. Local Inference Server

The **Local Inference Server** section turns DynaMoE into a local API server: the model loaded in the app answers OpenAI Chat Completions and Anthropic Messages requests from any client on your Mac, with no external service and no network egress. It drives the same headless engine as the chat UI, so a client gets what the app would have generated: the same chat templates, samplers, KV-cache prefix reuse, grammar-constrained tool calls, reasoning splitting and stop-sequence handling.

```text
┌────────────────────────────────────────────────────────────────────────┐
│  Local Inference Server Section                                        │
│  Live Status:                                                          │
│  Server State:      [● Running]                                        │
│  Endpoint:          [http://127.0.0.1:8787/v1] [Copy]                  │
│  Serving Model:     [Qwen3.8-Flash-Next] [Copy]                        │
│  Engine Activity:   [Generating | Idle]                                │
│  Queued Turns:      [1]     Requests In Flight: [1]                    │
│  Total Requests:    [42]    Authentication: [Open Access | API Key]    │
│                                                                        │
│  Control:                                                              │
│  Enable Local Server:  [ON]                                            │
│  Port:                 [8787]  [Restart]                               │
│  Reasoning in Content: [OFF]                                           │
│                                                                        │
│  Connecting Clients:                                                   │
│  Available Endpoints: POST /v1/chat/completions (OpenAI) and           │
│                       POST /v1/messages (Anthropic), streaming +       │
│                       non-streaming. GET /v1/models, GET /health.      │
│  Model Name:          [loaded model name] [Copy]                       │
│  Max Tokens Default:  [Generation tab value]                           │
└────────────────────────────────────────────────────────────────────────┘
```

### Enabling the Server
- **Enable Local Server**: Starts the server immediately and automatically on every subsequent launch. Toggling it off stops the server at once and drops any in-flight SSE streams (an in-progress in-app response is left alone).
- **Port**: The TCP port the server listens on (default 8787). A changed port takes effect after a restart, which the **Restart** button performs without touching the enable setting.
- The server binds to `127.0.0.1` only, so nothing outside your Mac can reach it, and only locally loaded weights are servable (the Apple system model is a separate, chat-only backend).

### Live Status
- **Server State** and **Engine Activity**: Whether the server is listening, and whether a completion turn is generating on the GPU right now.
- **Endpoint** and **Serving Model**: The base URL and the model id clients should reference (also what `GET /v1/models` returns). Both have copy buttons. Requests are rejected with `503` until a model is loaded.
- **Queued Turns**, **Requests In Flight**, **Total Requests**: The in-process queue depth (including the running turn), the completions being handled right now, and the total accepted since launch. **Authentication** reports whether an API key is required.

### Endpoints & Authentication
- `POST /v1/chat/completions` and `POST /v1/completions` (OpenAI), `POST /v1/messages` and `POST /v1/messages/count_tokens` (Anthropic), each streaming (SSE) or non-streaming where the protocol allows, plus `GET /v1/models`, `GET /v1/models/:model_id` and `GET /health` (`status`, `model_loaded`, `model`, `engine_active`). `/v1/responses` and `/v1/embeddings` are deliberately not served and answer 404.
- Set an API key to require it as `Authorization: Bearer <key>` (OpenAI convention) or `x-api-key: <key>` (Anthropic convention). An empty key accepts any local process. Changes apply immediately.

### Reasoning in Content
- **Reasoning in Content** (OpenAI endpoint only): When on, reasoning is folded into `content` inside the model's own reasoning tags instead of being reported as `reasoning_content` deltas, so clients that ignore that extension still display it, and they echo it back on the next turn.

### Queueing & Guardrails
- **One turn at a time**: The engine is single-flight, so concurrent requests queue in arrival order and queued streaming clients receive SSE heartbeats so they never idle-timeout while waiting. A request that arrives while an in-app response is generating WAITS for the slot, and is rejected with `408` only when the queue deadline expires.
- **Queue deadline**: `dynamoe_server_queue_timeout` (default 120 seconds) rejects requests that wait too long with `408` (or an SSE error). `0` waits indefinitely.
- **Prompt ceiling**: `dynamoe_server_max_prompt_tokens` (default 262,144 tokens) rejects oversized prompts with `400` (`context_length_exceeded`) before prefill. `0` disables the server cap (the engine's own KV-budget limit still applies). `/v1/models` `max_prompt_tokens` is the text-only bound: the smallest of the server cap, the checkpoint's position ceiling and what this machine's KV budget affords, less the family's minimum prompt slack (1 on Mistral 5 Nano / Inkling 2, 2 on DeepSeek V4.1, 64 on generic), so a client sending exactly `max_prompt_tokens` is accepted without a prompt-length refusal (the server cap itself is inclusive and is never reduced by engine slack). The image-bearing bound is advertised separately as `capabilities.vision_max_prompt_tokens` for every vision-capable model with a resolvable bound (even when it equals `max_prompt_tokens`, as on DeepSeek V4.1 and Inkling 2), so a picture's extra cost on a family that charges decoded vision weights never shrinks the text-only limit.
- **KV capacity**: before prefill, the turn is priced against the KV cache this machine can actually provision (RAM minus the model footprint minus a 2.5 GB working reserve, at the configured KV precision and the model's real sliding-window layout). A prompt that cannot fit is rejected with `400` and `"code": "context_length_exceeded"`; the message names the budget, the affordable rows and the reserve involved. The memory budget always wins, so a tools-enabled turn's session reserve is capped to what the machine affords rather than refusing prompts it could serve.
- **Agent session reserve**: `dynamoe_agent_session_floor` (default 8,192 rows) is the KV headroom a tools-enabled turn keeps for its multi-step loop, in-app and for API clients alike; plain chat turns reserve 2,048. Lower it on a memory-constrained Mac with `defaults write DRP.DynaMoE dynamoe_agent_session_floor -int 4096`. `0` restores the default, and values above the turn's row ceiling are clamped to it.
- **Request log**: every request writes one row to `~/Library/Application Support/DynaMoE/logs/server-requests.sqlite` (30-day / 20,000-row retention). **Store Request Content** (`dynamoe_server_log_store_bodies`, default off) additionally records request and response bodies; a client that sends `store: false` is never retained regardless of the switch. Authorization headers and the API key never reach a row.
- **Multi-turn prefix reuse**: A client resends the whole conversation every turn, so the server records the last completed turn (reasoning included) and replays it whenever the echoed history matches, letting a follow-up extend the pinned prompt instead of re-prefilling it. Reuse is refused whenever the history, rendered system prompt or echoed answer no longer match.

### Client Setup
- Point an OpenAI-compatible client at `http://127.0.0.1:8787/v1` or an Anthropic client at `http://127.0.0.1:8787`. Any `model` string is accepted; the loaded model answers every request.
- Anthropic requests must send `max_tokens`; an OpenAI request that omits it falls back to the **Max Tokens Default** shown above (the Generation tab value).
- Reasoning-capable models separate their thinking into `reasoning_content` (OpenAI) or thinking blocks (Anthropic): pass `"enable_thinking": false` on the OpenAI endpoint to disable it, or leave `thinking` unset on the Anthropic endpoint.
- Tool schemas sent in `tools` are honored: calls return as `tool_calls` (OpenAI) or `tool_use` blocks (Anthropic), and sending the results back continues the loop. `tool_choice` accepts `auto` and `none`; forced choices are rejected with `400`, and an Anthropic request that ends with assistant text (a response prefill) is rejected as well.

---

## 8. Cloud Providers

The **Cloud Providers** section connects remote inference providers. **Synthetic** ships built in, and **Add Provider…** registers any other OpenAI-compatible endpoint at runtime. A configured provider's models appear in the chat composer under **Cloud Models**, alongside local weights and the Apple on-device model. In agent mode a cloud turn uses the provider's native function calling, while DynaMoE's local engine, KV cache, grammar mask, JetSpec, and memory/SSD machinery stay out of the path.

```text
┌────────────────────────────────────────────────────────────────────────┐
│  Cloud Providers Section                                               │
│  Synthetic (built in)                                                  │
│  API Key:          [••••••••••••]  [Save]  [Remove]                    │
│  Connection:       [Test & Sync Models] Connected ✓ 14 registered      │
│  Documentation:    [Open API Docs]                                     │
│  Provider:         Identifier synthetic · base https://api.synthetic…  │
│                                                                        │
│  Models:           [Sync Models] [Clear]  14 registered                │
│                                                                        │
│  Add a Provider                                                        │
│  OpenAI-Compatible Endpoint                          [Add Provider…]   │
│                                                                        │
│  Registered Cloud Models                                               │
│  Synthetic:        DeepSeek-V4.1-Flash-1017 (Synthetic)  ·  …          │
└────────────────────────────────────────────────────────────────────────┘
```

### Adding & Removing Providers
- **Add Provider…** opens a form for any endpoint that speaks `POST <base>/chat/completions` with an `Authorization: Bearer <key>` header (SSE streaming) and lists its catalog at `GET <base>/models`. The key never rides the URL.
- **Display name** is what the composer shows as `model (name)`. The **identifier** is a lowercase slug derived from it; it becomes the Keychain account suffix (`dynamoe.cloud.<identifier>.apikey`) and the `cloud://<identifier>/<model>` address saved with each conversation, so it cannot be changed later.
- **API base URL** includes the version segment (`https://opencode.ai/zen/v1`). `https://` is required, except that plain `http://` is accepted on `127.0.0.1`, `localhost`, and `::1` for a local server. Enter the base, not `…/chat/completions` or `…/models`. A missing scheme defaults to `https`, a trailing slash is removed, and the scheme and host are lowercased. A URL carrying `user:password@` is refused with an inline message instead of being saved or silently stripped: the key belongs in the API Key field and rides the `Authorization` header. A query string is refused for the same reason it cannot be honoured: the app appends the endpoint path, so an Azure-style `?api-version=…` would be dropped and the request would fail later. Editing a saved provider's base URL drops the facts that describe the OLD server — registered models, no-tools list, vision marks, and capacity facts learned from its catalog — because they name ids, capabilities and limits the new endpoint may not offer; press **Test & Sync Models** afterwards. **Hand-typed context windows and prices are kept**: a window and a price describe the model, not the endpoint, and re-pointing a base URL must not cost an operator work that no re-sync can restore.
- **Built-in providers cannot be edited or removed**, so the registry is never empty. **Remove** on a custom provider deletes its Keychain key, its registered model list, its no-tools list, its vision marks, its context windows, its catalog-learned capacity facts, and its prices; conversations pinned to its models then refuse the send with a reselect message rather than falling back to local weights. Removing and re-adding the same identifier therefore starts clean, with no remembered window or price list.
- The list persists as a JSON array under `dynamoe_cloud_custom_providers`. A hand-edited entry that cannot be decoded costs only that provider; the rest of the list is kept. Stored URLs are re-validated when the list is read, so a record written by an older build (or edited by hand) with plain `http://`, an embedded `user:password@`, or a query string is dropped instead of being displayed and used for turns.
- **OpenCode Zen** (hosted gateway): name `OpenCode Zen`, identifier `opencode-zen`, base `https://opencode.ai/zen/v1`, key from `console.opencode.ai`. Its `/models` catalog lists models served on other endpoints too: the `gpt-5.x` family uses `/zen/v1/responses` and Claude models use `/zen/v1/messages` (the Anthropic wire, currently a stub), so only the OpenAI-compatible ids answer here (`qwen3-coder`, `kimi-k2`, `kimi-k2-thinking`, `glm-4.6`, `glm-4.7-free`, `grok-code`, `big-pickle`, and their current `-free` variants). The **−** button beside a registered model prunes the rest; sending to one returns the gateway's own "Model … is not supported" error, which the turn surfaces.

### API Key & Connection Test
- **API Key**: Paste a key from the provider's dashboard and press **Save**. It is written only to the Keychain (service `DRP.DynaMoE.cloud`, account `dynamoe.cloud.<provider>.apikey`) — never to UserDefaults, logs, or a config file. The field never pre-fills an existing key; the placeholder says "Stored" and typing a new value replaces it. **Remove** deletes the item from both the current and the older keychain.
- **Stored Credentials**: shows up only when a credential is still in the keychain an older version wrote; press **Import** in that card. Importing copies each one across (read back and verified) and then removes the older copy, so a new version stops asking for keychain access. macOS asks once per credential during the import; choose **Always Allow**.
- **Test & Sync Models**: Calls the provider's `GET /models` endpoint with the stored key. A good key validates the credential **and** registers the provider's current chat models, then rescans so the composer's **Cloud Models** section updates immediately. Embeddings, rerankers, speech, moderation, and image generators in the same catalog are skipped (falling back to the unfiltered list only if the filter would register nothing). A bad key returns `401`, a rate-limited endpoint `429`, and an unreachable endpoint a network error — all shown inline. The test spends no completion tokens.
- **Documentation**: Opens the provider's API reference. The link must be `http(s)`, and because it is stored in plain text with the provider record, `user:password@` and query strings are refused rather than written to disk.
- **Prompt Caching**: each provider card has its own row — a built-in shows the capability it ships with, and a custom provider gets a picker: `Off`, `Session affinity` (the default: two opaque `x-…` headers, which no HTTP server is obliged to understand), or `Session affinity + cache key` (adds OpenAI's `prompt_cache_key`). Synthetic is registered with the cache key. A provider that rejects the field is retried once without it, and the field is remembered as refused **per model**, for the process, only if that retry succeeds **and the refusal names the field** — a vague or transient `400` (a gateway's "concurrency limit exceeded", for example) never switches caching off, and one model's refusal does not silence its neighbours on the same gateway. A built-in's row is read-only, so it also offers **Forget Refusals**, which clears any remembered rejection for that endpoint. Editing a provider's name, base URL, or documentation link never changes this choice.

### Registered Models
- **Sync Models** re-runs the catalog fetch and replaces the registered list, which is how provider-side additions and retirements reach the picker. **Clear** unregisters the provider's list.
- The **Registered Cloud Models** card lists what will appear in the composer, one provider per row. `hf:` models show their model tail (`DeepSeek-V4.1-Flash-1017 (Synthetic)`); provider aliases such as `syn:large:text` are humanized (`Syn Large Text (Synthetic)`).
- The list persists in `dynamoe_cloud_<provider>_models`. Manual overrides still work when you want a narrower or pinned set:

  ```bash
  defaults write DRP.DynaMoE dynamoe_cloud_synthetic_models \
    "hf:deepseek-ai/DeepSeek-V4.1-Flash-1017; hf:moonshotai/Kimi-K2-Thinking"
  ```

  Entries are separated by `;`, `,`, or newlines and duplicates are dropped. A hand-written value may not reach an already-running app because of preference caching — quit and relaunch, or just press **Sync Models**.
- A single-model development hook exists: `defaults write DRP.DynaMoE dynamoe_cloud_debug_model "hf:org/model"` registers one model when the main list is empty. It is one global value rather than a per-provider one, so the minus button does not clear it; remove it with `defaults delete DRP.DynaMoE dynamoe_cloud_debug_model`.

### Request Behaviour

The **Request Behaviour** card holds the provider-independent settings that decide what every cloud request asks for and how its cost is reported.

- **Re-send Images** (default on): a stateless provider must be re-told about a picture on every request that should still see it, and those tokens are billed every time. Off sends only the newest user turn's pictures and replaces pictures from earlier turns in the request with `[N images omitted: older turn, not re-sent]`, so a text follow-up does not keep paying for a picture attached to an earlier question. The choice depends on the conversation, not the step, so it stays prefix-stable.
- **Context Window**: one editable field per registered model, saved to `dynamoe_cloud_<provider>_context` as `model=window` entries separated by `;` (the field is the supported path; `defaults write` still works and is picked up the next time the pane appears). **Test & Sync Models** records `limit.context` / `limit.output` from the provider's `/models` payload in a separate observed store; the field overrides it. A single `dynamoe_cloud_context_window_tokens` value stands in for every model that records or publishes no window of its own. The window is load-bearing twice: it triggers compaction, and it sets the **Max Output Tokens ceiling** for that model at 20% of the window. With no window recorded or published, the turn skips the pre-flight check — so it cannot compact BEFORE a request would overflow, and instead compacts once after the provider refuses it — the reply budget is held to 16,384 tokens (or to the catalog's own published output limit, when it declares one), and the chat header shows the plain token total. With one, the header's figure is the context the last request carried (the whole prompt, cached reads included) plus the tokens generated after it — not a running sum of what each step billed, so a long cached re-send cannot read as several conversations' worth. Between provider measurements the figure stays anchored to the last measured prompt and adds only the calibrated estimate of what was appended since then (the character estimate is learned per provider/model from usage, because a tokenizer's chars-per-token ratio is content-dependent); the generated part counts only the completion the next request will carry — reasoning a provider does not resend is excluded, or estimated from the streamed thinking when the provider omits a reasoning token count. Emptying a field clears that model's window rather than storing a zero: "no recorded window" is a distinct state with its own budget. A value the app cannot read as a token count (a typo such as `12k`) is shown in the field as you typed it, with a note that it is not a usable window, and **Save** refuses it rather than storing it or quietly deleting it — the entry is yours to correct. Saving one model's row never rewrites another's, including one that does not parse.
- **Prices**: `dynamoe_cloud_<provider>_pricing`, JSON in USD per million tokens (`input`, optional `cached_input`, optional `cache_write_input`, `output`). A malformed or negative entry costs that model's price, not the provider's whole list. Without one, no cost is reported. Summarizer requests spent by a compaction are counted in the conversation's spend and in the run's status line like any other provider request.
- Both registrations are hand-typed and describe the MODEL, not the endpoint: re-pointing the provider's base URL keeps them. **Remove** deletes them, and so does the **−** prune beside a registered model (the note under the list says so): that model's window and price are facts about an id you just said this wire does not serve, so re-adding the same id starts clean rather than inheriting a ceiling and a rate nobody re-entered.

### Image Input (Vision-Capable Cloud Models)

Each row in the **Registered Cloud Models** card carries a per-model **switch** that marks it as accepting images. Vision is opt-in because no provider catalog publishes modalities: a model left off the list is treated as text-only, and the composer refuses an attachment with a notice instead of sending pixels it would never receive. The list persists in `dynamoe_cloud_<provider>_vision` (`;`/`,`/newline separated):

```bash
# Mark DeepSeek V4.1 Flash 1017 as accepting images
defaults write DRP.DynaMoE dynamoe_cloud_synthetic_vision "hf:deepseek-ai/DeepSeek-V4.1-Flash-1017"
```

To attach an image to a turn: paste a screenshot (⌘V), drag an image file onto the composer, use **+ → Attach Image…**, or type an absolute path to an image file — the path is replaced by an attachment chip. The app reads the file itself because the model has no file system access (the agent's `file_read` tool refuses binary content).

Preparation policy: EXIF orientation is baked into the pixels, metadata is stripped, the longest edge is downscaled to 1024 px, and the bytes are re-encoded as PNG for screenshots, including TIFF clipboard captures, so text stays legible, or JPEG for photos. Limits are 4 MB per image, 6 images per message, and 32 MB per source file; anything else is refused with a message. The same picture attached twice is stored once per message.

On the wire an attached user turn becomes `content: [{"type":"text",…}, {"type":"image_url","image_url":{"url":"data:image/png;base64,…"}}]`. Text-only turns keep the bare-string `content` they always had. Images are re-sent with their original message on every later request (including each agent step), so the model keeps its visual context; each later turn therefore pays that image's tokens again, and the pre-turn estimate prices each image as a flat allowance until the provider reports real usage. **Request Behaviour → Re-send Images** turns that off: only the newest user turn's pictures then ride the request, and pictures from earlier turns become a one-line notice instead of a repeated charge.

A model marked capable that rejects the image part is un-marked automatically (the Settings switch turns off), the turn is retried once without the picture, and a system message records it in the transcript. Only error bodies that name the image part itself trigger this, so an unrelated `400` never disables a working model. Re-mark it only after confirming the model really accepts images. Attachment files live at `~/Library/Application Support/DynaMoE/sessions/assets/<session>/`; deleting a conversation or letting auto-deletion prune it removes its images too.

For local weights, vision is a property of the checkpoint rather than a switch: a family whose snapshot ships an image tower (`DeepSeek-V4.1-Flash-1017`, `Inkling-2-Mini` and `NemoChonk-Nano-95B-A7B-Preview` today) takes images in the chat window and over the local inference server, and every other family plus the Apple on-device model is text-only, so attaching an image there is refused with a notice and the disabled attach menu items say why. The composer writes one image marker per attachment and prices the expanded prompt before the tower runs, so the chip's estimate is the encode it will pay. The local inference server answers an `image_url` / `image` content part with `400` and `"code": "unsupported_content"` when the loaded checkpoint publishes no tower, rather than silently stripping it, and the models list advertises `capabilities.vision`, what an image costs, and `capabilities.vision_max_prompt_tokens` (published for every vision-capable model with a resolvable bound, even when equal to `max_prompt_tokens`) so a client can discover all three without sending one.

### What a Cloud Turn Supports
- **Streaming** SSE text and, when the model reports it, `reasoning_content` thinking deltas in the usual accordion. Token counts come from the provider's `usage` when reported and fall back to character estimation. The provider's optional `stream_options.include_usage` field is retried without it if the endpoint rejects it.
- **Sampling**: `temperature`, `top_p`, `presence_penalty`, and `max_tokens` forward; Min-P, Top-K, and the repetition penalty have no remote equivalent and are ignored (the same documented gap as the on-device model). Stop sequences are not forwarded — the provider owns templating and its own end-of-turn marker. A 400/422 that names `temperature`, `top_p`, or `presence_penalty` as an unsupported, invalid, or fixed value (such as SubQ Savant's `temperature` fixed at 1 rejecting profile defaults like 0.6, or Moonshot/Kimi pinning `temperature` at 1, `top_p` at 0.95, and `presence_penalty` at 0) is retried once per field: a complaint placed before the field name (`Invalid value for temperature: 0.6`) counts as naming the field, the retry carries the fixed value the body names (`only X is allowed`, `fixed at X`, `must be X`, `should be X`, `must equal X`, `should equal X`, `set to X`, `X is required`, including negative values like `-1`, `expected X` / `expected: X` / `expected=X` / `expected <field> to be X` (with `got`/`received` echoes excluded), a fixed value stated in a following period-, semicolon-, or newline-separated clause of the same complaint (`Invalid value for temperature. Only 1 is allowed.`, `Invalid value for temperature: 0.6. Only 1 is allowed.`, `Invalid value for temperature: 0.6; must be 1`, Pydantic `detail[]` items joined with `; `) when that clause names no other sampling field (in any spelling: `top_p`/`top-p`/`top p`, `presence penalty`, `max tokens`, ...), `can only be X` / `must only be X` / `required to be X`, and a JSON envelope whose `message` states the fixed value (`Must be 1.`, `Expected: 0.95.`) and whose `param` names the field, scoped to that field's clause so a bound like `must be 1.5 or less`, `less than or equal to 2`, `greater than or equal to 0.5`, or `between 0 and 2`, `cannot exceed 1` / `should not exceed 1` / `at most 1` / `at least 0.5`, or range spellings like `must be 0 to 2`, `must be 0..2`, `must be 0..=2`, `must be 0-2`, `must be 0 < temperature < 2`, `≤`/`>=` bounds, bare symbolic bounds (`temperature <= 1`, `temperature ≥ 0.5`, `temperature < 1`), or multi-value lists (`must be 1 or 2`, `must be one of 1, 2`) is never mistaken for a fixed value — bounds and lists retry once with the field omitted — and `top_p must be 1` never sets `temperature`) unless that value is the one just rejected, and otherwise omits the field. Nothing is latched and `reasoning_effort` / `prompt_cache_key` are untouched; the retry loop is bounded by its per-field one-shot flags rather than a fixed attempt count.
- **Agent tools**: with the toolbar switch on (the default for a cloud model), the request carries the loaded tool schemas and the provider's native `tool_calls` are executed through the same harness as a local agent turn — HITL approvals, Turbo Mode, empty-argument rejection, the repeated/failed-call loop guards, and the subagent report relay all apply. Tool results replay as a `tool` message per call. Turn the switch off for plain chat.
- **Models without tool support**: list them under `dynamoe_cloud_<provider>_no_tools` (`;`/`,`/newline separated); that model then runs plain chat with a visible notice instead of failing mid-loop on an HTTP 400.
- **Reasoning control**: a cloud model always gets a **Reasoning** menu, and **Default** there omits `reasoning_effort` so the provider decides. The ladder comes from the provider's `/models` payload when it publishes one (`reasoning_parameters.efforts` on Synthetic, `capabilities.reasoning.effort` on OpenCode Zen, `reasoning_options` on models.dev-style catalogs), from a deliberately-refused probe request (**Test & Sync** runs it), or from the per-model override in **Cloud Providers**. Selecting a cloud model reads that catalog itself — once per process, and unbilled, because it is a `GET` — and probes only when the catalog is silent about the model (an endpoint that accepts reasoning without naming levels, or one where the ladder is only ASSUMED from the app's own table); a catalog that declares reasoning unsupported counts as an answer, and a probe never replaces a ladder the catalog published. The chosen value is stored **per conversation**: a new chat starts on Default rather than inheriting the previous chat's value, and switching the conversation to a different model clears it, because a provider word only means something against one model's ladder. A rejection that names `reasoning_effort` (in the message, `error.param`, or Pydantic `detail[].loc`) is retried: when it is a value-level complaint (`invalid value`, `unsupported value` / envelope `code: "unsupported_value"`, `Input should be` literal errors, `must be one of:` / `must be one of the following values:` / `must be either` / `must be in [...]` / `must be <effort> or <effort>`, `expected one of`, `only supports` / `only accepts`, `unexpected reasoning effort`, `<value> is not supported` / `not a valid value` / `not a valid <field>` / `invalid <field>` / `unsupported <field>` / `invalid effort value`, `does not support '<value>'` (including field-first `<field> does not support 'off'` / `'adaptive'` / `'turbo'` and quoted field names `'reasoning_effort' does not support 'high'` / `"reasoning_effort" does not accept 'high'` / `` `reasoning_effort` does not support 'none' `` — while `'reasoning_effort' does not support streaming` / `tools` / `response_format` / `this model` stays field-level), `invalid`/`unsupported reasoning level '<value>'` / `<field>: invalid reasoning level '<value>'`, `this model does not support <field> '<value>'`, `<field> is not supported for <value>` / `<field> is invalid for <value>` for non-model value words (value trailers such as `value:`/`input:`/`given:`/`actual:`/`provided:`, `value was`, `but got`/`but value was`, `instead of`/`rather than`, `when set to`/`when 'high'`, `for input 'high'`, `does not support the value 'high'`, `<value> is not an allowed value`, `<value> is not in [...]`, `<field>: invalid '<value>'`, `unknown <field> '<value>'`, and bare non-canonical value subjects (`default is not supported for reasoning_effort`) also stay value-level, while `<field> is not supported for this model` / `for this endpoint` / `for your model` / `for streaming` / `with tools` / `with max tokens` / `with max thinking tokens` / `with max_completion_tokens` / `for deepseek-v4`, `<field> does not support streaming` / `tools` / `response_format` / `this model`, `<field> is not supported when streaming` / `if streaming is enabled` / `during streaming`, `<field> cannot be used` / `must not be used` / `cannot be enabled` / `cannot be combined` / `cannot be passed` / `is incompatible with max_tokens` / `thinking_budget`, and `<field> should be disabled` or bare `<field> cannot be disabled` (outside a `thinking` context) remain field-level, and `got 'high'`/`(got 'high')`/`, got: 'high'`/`reasoning_effort: got 'high'`/`got 'high' for reasoning_effort`/`reasoning_effort is not supported: value 'high'` trailers or following accepted-value sentences (`Expected: low, medium`, `Only 'low' and 'medium' are supported`) stay value-level), `not a supported value`, `invalid`/`unsupported effort`, `cannot be`/`must not be`/`should not be`/`not allowed to be <value>` for canonical or known effort words or quoted tokens, `value of <field> is not valid`, `<field> <value> is not supported` / `<field>: <value> is not supported` / `<field> value is invalid: <value>` (any value word such as `turbo` or `ultra`), `does not accept` / `doesn't accept '<value>'`, `invalid_value` envelope code, thinking-only / `disabling thinking` refusals even when the field is named only in `error.param` or `detail[].loc`, the probe's `max_tokens` floor/requirement (`max_tokens must be at least 16 when reasoning_effort is set`), or ANY body whose accepted-value list parses (including `allowed`/`valid`/`accepted values`) — explicit field wording still wins first) and names accepted values that do not include the one sent, the retry sends a supported rung from that list (preferring `low`, else the nearest non-`none` rung) rather than dropping reasoning control; otherwise it retries once without the field. Accepted values are parsed only from the announced list segment — never from `field:`/`value:` trailers or rejection trailers (`got 'high'`, `received high`, `, not high`, `instead of 'high'`, `rather than 'high'`, `(got 'high')`, `, which is not ...`) — and exclude field spellings, type words, the probe sentinel, and the rejected value (including values named after `got`/`received`/`instead of`/`rather than`/`, not` or after `is not supported for`/`is invalid for`). `<field> should be disabled` / `must be disabled` / `must be off` or bare `<field> cannot be disabled` (outside a thinking-only context) is treated as a field-level instruction to omit the field, so a model that genuinely lacks reasoning control still latches and does not pay a 400 + retry on every turn. The refusal is recorded — and so hides the menu — only when the body is about the FIELD rather than the value that was sent: explicit field refusals (`reasoning_effort is not supported for this model`, `unsupported parameter`, `unrecognized request argument`) still record even if a gateway attaches `code: "unsupported_value"` (and never produce a probe ladder even when they mention example values), while a rate limit, temporary outage, or value complaint proves the parameter exists and never becomes a durable record that outlives it. Pydantic `detail[]` envelopes are scoped to items whose `loc` names `reasoning_effort`, so a sibling `max_tokens` or `temperature` validation error never clears a real `reasoning_effort` refusal or contributes its rejected `input`. With no known ladder — or a recorded refusal — the menu offers Default plus a shortcut to those settings, where a typed override outranks the refusal. Reported reasoning still renders in the accordion.
- **History**: the conversation is sent as a standard `messages` array, with the persona as the leading system message and UI notice messages skipped.
- **Images**: only when the model is marked vision-capable. The request carries a multi-part `content` array with `image_url` data URLs; earlier images are re-sent with their message on every step so the model keeps its visual context. **Request Behaviour → Re-send Images** (Cloud Providers) can switch that to newest-turn-only, where pictures from earlier turns become a one-line notice instead of being billed on every step. A model that rejects an image is un-marked and the step retries once without it.
- **Prompt caching**: unless the provider's **Prompt Caching** row is `Off`, every request carries `x-session-id` / `x-session-affinity` (a hash of the conversation, not the UUID) so a router can keep the conversation on one replica. Each provider card has a **Prompt Caching** row: `Session affinity` (headers only) or `Session affinity + cache key`, the latter adding OpenAI's `prompt_cache_key`. A provider that rejects the field is retried once without it; the refusal is remembered for the process only when the retry succeeds **and the body names the field** (or one of the headers), so a vague or transient `400` — a gateway's concurrency limit, a rate-limit message — cannot disable caching. That retry is skipped for a context-overflow, image-rejection, transient or another-part `400` (re-uploading the same prompt proves nothing), including one that names a sampling parameter the app sent (`max_tokens`, `temperature`, `top_p`). A `prompt_cache_key` refusal is remembered **per endpoint and model**, so one model on a gateway that fronts several backends does not switch the hint off for its neighbours; an affinity-header refusal is keyed by **endpoint alone**, because a gateway answers headers for every model behind it. Changing the provider's **Prompt Caching** row forgets both, and a built-in — whose row is read-only — offers **Forget Refusals** for the same purpose. Cache reads are decoded from `prompt_tokens_details.cached_tokens`, `prompt_cache_hit_tokens`, or `cache_read_input_tokens`, shown on the Request Log row (`1000→50 tok · 800 cached`) and in its detail sheet (`800 cached, 100 cache write, 600 billable`), and the console line carries `cached=800`. Anthropic reports `input_tokens` as the uncached share, so its total is `input_tokens + cache_read_input_tokens + cache_creation_input_tokens`; the app normalises to that total before pricing only when one of those columns carries a non-zero count — an OpenAI-shaped gateway that emits them as explicit zeroes keeps `input_tokens` as the total instead of double-counting its cached detail. That decoding is ready for the Anthropic cloud flavor, which is still a stub, so a turn today always uses the OpenAI-compatible surface.
- **Context window**: record it per model in `dynamoe_cloud_<provider>_context` (`model=window`, `;` separated), or let **Test & Sync Models** record a window (and output limit) the provider's `/models` payload publishes. A hand-recorded value wins. A single `dynamoe_cloud_context_window_tokens` default stands in for every provider that records or publishes nothing per model, so a value borrowed from a large-window model can under-compact a smaller-window one: the turn then runs until the provider refuses it and the overflow path compacts and retries that step once. Record a per-model value wherever that difference matters. With a window known, the chat header shows `tokens · N% of window`, where the figure is the context the last request carried rather than a sum of billed steps (the percentage stops at 100 even when a conversation carried over from a larger-window model holds more than the new ceiling); a send whose prompt plus its reply budget would exceed the window compacts older history with the active provider model first (the default 20% reply reserve puts that threshold just past 80%; lowering Max Output Tokens moves it later, and sending no reply budget keeps the 80% margin), and a provider context-overflow rejection compacts and retries that step once more. The reply budget is capped to 20% of the window, the room the default reserve leaves below that threshold, so a Max Output Tokens setting larger than a small model's window can no longer make every send impossible — and no longer pays for a summarizer pass that could not have helped. A run may compact more than once as it refills its window (up to three pre-flight rewrites, and only after the conversation has grown past the digest the previous pass wrote), and the overflow path keeps its own attempt. One compaction is bounded at a fixed number of summarizer passes: a transcript too long for that budget is summarized as a head-and-tail excerpt, and the transcript carries an explicit note naming how much middle history was omitted, so the summary never claims to have covered what it never saw. A summary that came back empty, or without a finish reason this app reads as a clean stop, is refused (it would delete messages it never covered), and an overflow that follows a compaction already made in the same turn says so instead of claiming none was attempted. A compaction that cannot run names its own cause — no stored key, too few messages, nothing older to fold away — rather than blaming the provider. `/compact` uses the active provider model for a cloud conversation (and honors `/compact <focus>`), so it no longer requires Apple Intelligence. Summarizer requests send `temperature: 1` (for models like SubQ Savant that fix temperature at 1) and choose `reasoning_effort` from the model's resolved ladder — `low` when offered, another value the ladder actually lists otherwise, and omitted entirely when no ladder is known or the model has a recorded refusal (including refusals persisted across relaunches). The summarizer `max_tokens` budget scales with the chunk (16,384 floor, 65,536 ceiling, bounded by 25% of the window and the model's published output limit); a `max_tokens` 400/422 retries that pass at a lower budget up to three times (four attempts total), reading the full redacted error body (retained up to 64 KB) from the attempt's receipt so caps named past the 240-character display summary (or past 4 KB) are still used and recorded for later passes, and halving an unnamed budget (65,536 → 32,768 → 16,384 → 8,192) so gateways capped below 16,384 still recover. A pass that stops on `length` / `max_tokens` with empty text is reported as a truncated summary rather than an empty one. A smaller unnamed budget that gets past the provider's budget gate (on success or on a later non-budget failure) is remembered run-locally for later passes of the same compaction, never persisted. Context-window / context-length / context-limit and input-token / prompt-token bounds in space, underscore, or hyphen spellings (`context_window`, `context-length`, `input-tokens`, `input-length`, `context size`, `sequence length`, `n_ctx`, `input limit`, `context length must be between 1 and 32768`, `context window maximum: 8192`, `limit of 8192 (context window)`, `input length and max_tokens exceed context limit: ...`, `max_tokens exceeds the limit of 8192 for input tokens`, `max_tokens too large: prompt tokens plus max_tokens exceeds 8192`) and combined prompt+output / total-token bounds (`input + output tokens cannot exceed 8192`, `prompt + completion tokens cannot exceed 8192`, `total tokens cannot exceed 8192`, `input and output tokens must sum to at most 8192`, `5000 + 16384 > 8192`) are never treated as output caps or persisted as `maxOutput` (context-limit / context-window / combined-sum phrases such as `context limit` / `context_window` / `input length and max_tokens` / `total tokens cannot exceed` are recognized as context overflow so chat compacts and retries the step, and the deliberate `max_tokens is too large: 200000. This model's maximum context length is 128000 tokens` shape still halves without extracting 128,000). Those context/input/combined checks are scoped to the clause stating the bound, so trailing token-accounting notes (`Total tokens include reasoning tokens`, `Total tokens: 0`, `Billing uses 1 + 1 = 2 units`) or input-token schema/type errors (`Input tokens must be a positive integer`, `Input tokens cannot be negative`) never classify a sampling/reasoning value refusal as context overflow, while a direct `max_tokens` cap followed by a parenthetical note (`max_tokens must be at most 8192 (context window is 32768)`, `max_tokens must be at most 8192 (total tokens including prompt cannot exceed 32768)`) still retries and persists 8,192 (a bare `(context window)` label like `limit of 8192 (context window)` still labels 8,192 as a context limit). Output-cap extraction runs on budget-scoped message text (`error.message` / `detail[].msg`, scoped to `max_tokens` / `max_completion_tokens` in `param` or `detail[].loc` when the message omits the field name — including `ctx.le`/`ctx.lt` and multi-error `detail[]` arrays without merging sibling `temperature` items — and never raw JSON `param`/`loc` strings or key order), reads the right-hand side of `X > N` comparisons (`Output token limit exceeded: 16384 > 8192` and `completion token limit exceeded: 16384 > 8192` yield 8,192, never 16,384), and covers `capped at N`, `must be in [1, N]`, `no more than N`, `cannot be greater than N` / `must not be greater than N` (negated upper bounds, never bare `greater than N`), `limit: N` / `limit of N` / `limit is N`, `max N`, `exceeds the maximum allowed value of N`, `max completion tokens must be at most N`, and second-sentence `Maximum allowed is N` / `Maximum is N` / `Limit: N` continuations. Strict `< N` / `less than N` (not `<=` / `less than or equal to`) yields `N - 1` (for example `max_tokens must be < 8192` → 8,191), never the rejected boundary `N`. Symbolic floors (`max_tokens >= 32768`, `max_tokens > 32768`) and bare `at least N` / `greater than N` are never output caps and never trigger downward halving. A named cap is persisted to `maxOutput` only after a request at `<= publishedLimit` succeeds (clamped to the budget that succeeded), never on the refused attempt. Context-overflow markers (`context window`, `context length`, `token limit`, `exceeds the maximum`) are also evaluated per clause and require an overflow/bound complaint in that clause — so `Invalid value for temperature: 0.6. Only 1 is allowed. Context window is 32768.` (or `(context window is 32768)`, or `Invalid value for reasoning_effort: 'high'. Supported values are: low, medium. Maximum context length is 32768.`) still retries the sampling/reasoning value with 0 compactions, while `context_length_exceeded`, `This model's maximum context length is 128000 tokens`, `context window exceeded`, and `input length and max_tokens exceed context limit: ...` still classify as overflow (`completion token limit` and `output token limit` are output caps, never bare `token limit` overflows). Subagent reply-budget recovery also reads the full receipt body (`receipt.errorBody ?? summary`).
- **Cost**: record prices in `dynamoe_cloud_<provider>_pricing` (JSON, USD per million tokens, `{"model":{"input":0.27,"cached_input":0.07,"cache_write_input":0.34,"output":1.1}}`; `cached_input` is the cache-read rate and `cache_write_input` the cache-write rate, which Anthropic bills at 1.25× input). A malformed or negative entry costs that model's price, not the provider's whole list. A run's final status line then ends with the whole run's totals — the sum of every agent step's provider-reported tokens and cost, plus the summarizer requests a compaction spent, whose tokens join the run's counts exactly as their cost joins its spend — e.g. `1,204 billed in (1,000 of it cached) / 56 out · $0.0031`; a step that COMPLETED and reported no usage is counted from the app's own estimate and marked `(est.)`, and no cost is invented for it from estimated tokens, because a price needs the provider's own count. A request that was SENT and then cancelled, failed, or was cut off before its usage chunk arrived is the opposite case: the provider billed the prompt it received, so it is counted and priced from the same estimate (marked `(est.)`), and a cancelled `/compact` says so instead of reporting spend it did not account for. It also commits that prompt to the header's context figure, so the two figures describe the same interrupted request and may disagree by the estimate. The requests that are never charged are the ones that never reached the provider: no stored key, a key this build cannot read, a local failure before the request is submitted, and a connection that provably never opened (offline, no DNS, no TLS). A timeout or a lost connection after the request was submitted stays billed, because the provider may already have processed it. Cache columns are clamped to the prompt they belong to, so a gateway reporting more cached than prompt tokens cannot print more cached than input. A figure below a ten-thousandth of a dollar prints `<$0.0001` rather than a `$0.0000` that reads as free.
- **Logging**: every cloud turn records a row in **Settings → Server → Request Log**, with the rendered prompt (system + messages) under the content-capture toggle. An agent run writes one row per step.
- **Timeouts**: the idle (between-bytes) timeout is 120 s, so a large prompt or a reasoning model can take its time to first token; a connection that stops sending bytes for two minutes fails with "The request timed out."
- **Not supported in this phase**: grammar masking, JetSpec, local KV prefix pinning, and the memory budgets. Switching to a cloud model releases any resident local engine so the RAM budget is not held.

---

## 9. Hardware Profiles & Recommended Configurations

### 16 GB Unified RAM (M1/M2/M3/M4)
- **Primary Model**: `ornith-ai/Ornith-1.5-9B` (Dense Hybrid GDN; BF16 weights stream from SSD).
- **Memory Execution Mode**: `Auto (Smart)` (the BF16 model exceeds 16 GB, so weights stream from SSD).
- **KV Cache Precision**: `FP16` or `FP8 E4M3` (FP8 recommended for $>8,000$ token contexts).
- **JetSpec**: Disabled (`false`).
- **Coder Profile**: $T=0.60$, $\text{Top-}P=0.95$, $\text{Top-}K=20$, $\text{RepPen}=1.00$, $\text{PresPen}=0.00$.
- **Assistant Profile**: $T=1.00$, $\text{Top-}P=0.95$, $\text{Top-}K=20$, $\text{RepPen}=1.00$, $\text{PresPen}=1.50$.

### 24 GB – 36 GB Unified RAM
- **Primary Models**: Ornith 1.5 9B (Full RAM) or Ornith 1.5 35B A3B / Qwen 3.8 Flash Next (SSD Streaming).
- **Qwen 3.8 Flash Next Profiles**:
  - **Thinking Mode (Coder)**: $T=1.00$, $\text{Top-}P=0.95$, $\text{Top-}K=20$, $\text{RepPen}=1.00$, $\text{PresPen}=0.00$.
  - **Instruct Mode (Assistant)**: $T=0.70$, $\text{Top-}P=0.80$, $\text{Top-}K=20$, $\text{RepPen}=1.00$, $\text{PresPen}=1.50$.
- **Memory Execution Mode**: `Auto (Smart)`.
- **Memory Budget Mode**: `16 GB`.
- **KV Cache Precision**: `FP16`.
- **Speculative Prefetching**: Enabled (`true`), Lookahead Depth: `2`.

### 64 GB – 128 GB+ Unified RAM (M-Max / M-Ultra)
- **Primary Models**: Full MoE models resident in RAM without SSD streaming.
- **Memory Execution Mode**: `Full RAM`.
- **KV Cache Precision**: `FP16` (or `FP32` for research validation).
- **JetSpec**: Enabled (`true`), Depth: `3`, Branching: `2`, Expert Cap: `16`.

---

## 10. Frequently Asked Questions & Troubleshooting

#### Q: Why does token generation speed gradually decrease over a long thinking chain?
**A:** This occurs primarily because of the model's hybrid architecture. For example, Ornith 1.5 9B has 24 Gated DeltaNet layers (which run in constant $O(1)$ time) and 8 full Grouped-Query Attention (GQA) layers (which must scan all previous tokens in the KV cache on every step, scaling $O(T)$). Additionally, the displayed tokens/sec is a cumulative running average from token 1, meaning as instantaneous speed naturally drops at 4,000+ tokens, the displayed average will gradually slide toward 1.5–2.0 tok/s.

#### Q: Why is repetition penalty set to 1.0 in the Coder profile?
**A:** In programming, repeating variable names, structural brackets, indentations, and language keywords is required. Applying a repetition penalty $> 1.0$ forces the model to invent erroneous synonyms for identifiers and omit required syntax. Use **Presence Penalty ($0.0\text{–}0.1$)** instead if you want mild topic variety.

#### Q: What does "FlashMoE Repack" do?
**A:** It converts scattered expert weights across multiple SafeTensors shards into contiguous per-layer binary files (`packed_experts/layer_XX.bin`), enabling DynaMoE to stream active MoE experts via high-speed POSIX direct I/O without disk seek latency.

#### Q: How do I restore default settings?
**A:** Open **Settings $\to$ Models**, click the **⋯** (ellipsis) menu on your active model, choose **"Configure Profiles…"**, and click **Reset to Defaults**. This restores factory-tuned parameters for the profile you are currently editing (Coder **or** Assistant), not both at once; repeat for the other profile if needed. If the model is the one currently loaded and you are resetting its active profile, the running session's sampling settings and Max Output Tokens are updated to match immediately — otherwise the button would say "Reset to Defaults" while the session kept the old budget. That write is the same one **Apply to Session** makes, so Max Output Tokens lands on the single stored `dynamoe_max_tokens` setting rather than on a per-model value: "Reset" restores the *profile*, and the live slider it moves is global. The **system prompt** is deliberately not overwritten: the Generation tab's prompt box has its own **Reset to Default** / **Save as Default** controls, so a prompt you typed there survives a profile reset. Use **Apply to Session** to copy the whole profile, prompt included.
