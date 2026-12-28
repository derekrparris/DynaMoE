//
//  DeepSeekV41MetalForward.swift
//  DynaMoE
//
//  The device executor: `DeepSeekV41ForwardStages.layerPipeline` bound to the
//  Metal kernels, position by position.
//
//  It is deliberately a translation, not a second design. Everything that decides
//  *what* happens (stage order, which cache rows a position reads, when a
//  compressed row is produced, which residual a sub-layer writes) comes from the
//  same helpers the CPU reference uses, so a disagreement between the two
//  backends is a kernel bug rather than two graphs that drifted. The three shared
//  pieces are:
//
//    * `DeepSeekV41ForwardStages.layerPipeline` — the stage order,
//    * `DeepSeekV41CacheAddressing.attentionRowPlan` — the rows a position reads,
//      resolved on the host so the number of gathered rows is known before any
//      dispatch (no device-to-host readback of a count, which would be a sync
//      point per layer),
//    * `DeepSeekV41CacheAddressing.compressedRowCount` / `poolRange` — when a
//      compressed row exists and which positions it pools.
//
//  Weight formats are resolved per tensor rather than per model, because one
//  checkpoint mixes three: dense linears are E4M3 with ue8m0 scales on a 32x32
//  grid, routed experts are MXFP4, and norms / some embeddings are BF16. A format
//  with no kernel is reported at load (fail closed) instead of being dispatched to
//  a kernel that would read it at the wrong stride.
//
//  Two things are host-side by design:
//
//    * the routing top-k, because resolving an expert's tensor to a
//      `(buffer, byte offset)` pair is a host decision and the mixture needs the
//      weights as dispatch constants. One wait per layer, the same shape the
//      generic MoE loop already uses.
//    * the Engram rows. The table is a ~100 GB pread stream, not a buffer, and the
//      hash ids for a position are known before its layer runs, so the rows are
//      read host-side into a per-table staging block and everything after that
//      (`wkv`, the gate, the residual add) is a kernel. The stage order puts it
//      first in the layer because `Engram.forward` writes into the residual stream
//      ahead of the attention sub-layer.
//
//  Synchronization follows from that: the only point in a token where the CPU has
//  to see device output is the routing readback, so a layer commits its back half
//  and moves on. One command queue runs buffers in commit order, so the next
//  layer's front half is ordered behind the previous layer's experts without a
//  wait of its own; `settlePending` catches up, and surfaces any failure, at each
//  readback and at the end of the token. Waiting on every buffer instead makes the
//  host the bottleneck at two stalls per layer.
//

import Foundation
import Metal

// MARK: - Weight formats

/// One linear's on-disk format, which is what picks the kernel.
nonisolated public enum DeepSeekV41LinearFormat: String, Sendable, Equatable {
    /// E4M3 values with one E8M0 scale per 32 on a 32x32 grid.
    case fp8Block32
    /// E2M1 values, two per byte, with one E8M0 scale per 32.
    case mxfp4
    /// Plain bfloat16, no scales.
    case bf16
    /// No kernel reads this format.
    case unsupported

    public var isSupported: Bool { self != .unsupported }

    /// Values per quantization block, or 0 for an unquantized format.
    public var blockWidth: Int {
        switch self {
        case .fp8Block32, .mxfp4: return 32
        case .bf16, .unsupported: return 0
        }
    }

    /// Bytes one value occupies on disk. MXFP4 packs two per byte.
    public var bytesPerValue: Int {
        switch self {
        case .fp8Block32: return 1
        case .mxfp4: return 1
        case .bf16: return 2
        case .unsupported: return 0
        }
    }
}

// MARK: - Kernel selection

/// Every kernel the executor binds, by name. Names are strings on the Swift side
/// (that is how `ComputeShaders.metal` is wired in this project), so they live in
/// one place that a test can check against the pipeline list.
nonisolated public enum DeepSeekV41Kernels {
    public static let fp8Gemv = "dsv41_fp8_block32_gemv"
    /// The same dot product with one output row per threadgroup, so a warp's loads
    /// are adjacent instead of a row apart.
    public static let fp8GemvRows = "dsv41_fp8_block32_gemv_rows"
    /// Two output rows per threadgroup, sharing one input load. Kept as the baseline
    /// the FP8 form sweep A/Bs against: it measured a wash everywhere (0.85-1.10x of
    /// the one-row form on the published shapes), so nothing dispatches it and it is
    /// not in `DeepSeekV41Pipelines` (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #21").
    public static let fp8GemvRows2 = "dsv41_fp8_block32_gemv_rows2"
    public static let fp8SwiGLU = "dsv41_fp8_block32_swiglu_gate_up"
    public static let fp8DownAccumulate = "dsv41_fp8_block32_down_accumulate"
    /// The shared expert's two kernels with one output row per threadgroup, so a
    /// warp's 32 E4M3 bytes per block are adjacent instead of a row apart.
    public static let fp8SwiGLURows = "dsv41_fp8_block32_swiglu_gate_up_rows"
    public static let fp8DownAccumulateRows = "dsv41_fp8_block32_down_accumulate_rows"
    /// The same pair over a BLOCK of positions, with the row's weight requested once:
    /// the shared expert is the one weight every position of a block reads, so a
    /// per-position dispatch re-reads it `slotCount` times (`#72`).
    public static let fp8SwiGLURowsSlots = "dsv41_fp8_block32_swiglu_gate_up_rows_slots"
    public static let fp8DownAccumulateRowsSlots =
        "dsv41_fp8_block32_down_accumulate_rows_slots"
    /// The plain FP8 projection over a BLOCK of positions, from one request for the
    /// weight row (`#73`).
    public static let fp8Block32GemvRowsSlots = "dsv41_fp8_block32_gemv_rows_slots"
    public static let mxfp4Gemv = "dsv41_mxfp4_gemv"
    public static let mxfp4SwiGLU = "dsv41_mxfp4_swiglu_gate_up"
    public static let mxfp4DownAccumulate = "dsv41_mxfp4_down_accumulate"
    /// The routed mixture's two kernels with one output row per threadgroup, so a
    /// warp's 16-byte weight blocks are adjacent instead of a row apart.
    public static let mxfp4SwiGLURows = "dsv41_mxfp4_swiglu_gate_up_rows"
    public static let mxfp4DownAccumulateRows = "dsv41_mxfp4_down_accumulate_rows"
    public static let bf16Gemv = "bf16_gemv"
    public static let bf16GemvRows = "bf16_gemv_rows"
    public static let bf16GemvBlock = "bf16_gemv_rows8"
    /// The same block form over two output rows per threadgroup.
    public static let bf16GemvBlockPair = "bf16_gemv_rows8x2"
    public static let bf16SwiGLU = "bf16_swiglu_gate_up"
    public static let bf16DownAccumulate = "bf16_down_proj_accumulate"
    public static let bf16Embedding = "lookup_embeddings_bf16"
    public static let mxfp8Embedding = "lookup_embeddings_mxfp8"
    public static let rmsNorm = "dsv41_rmsnorm_f32_gain"
}

/// The shapes of one BF16 dot product: one thread per output row, one threadgroup
/// per (row, position), one threadgroup per row covering a whole block, or one
/// threadgroup per PAIR of rows covering a whole block.
nonisolated public enum DeepSeekV41BF16GemvForm: Equatable, Sendable {
    case perRow
    case wideGrid
    case block
    case blockPair
}

/// Swift mirror of `Dsv41AttentionSlotPlan` in `ComputeShaders.metal`, bound at buffer
/// 9 of `dsv41_attention_csa2_f32`. One launch covers `slotCount` positions of a
/// block: slot `s` reads its gathered rows at `s * keyRowStride`, and the per-slot row
/// counts are bound separately at buffer 10 because the positions of a block do not
/// all read the same number of rows.
nonisolated public struct DeepSeekV41AttentionSlotPlan: Equatable, Sendable {
    public var slotCount: UInt32
    public var keyRowStride: UInt32

    public init(slotCount: UInt32, keyRowStride: UInt32) {
        self.slotCount = slotCount
        self.keyRowStride = keyRowStride
    }
}

/// The pure half of the executor: tensor format to kernel, and the planning rules
/// that can be checked without a GPU or a checkpoint.
nonisolated public enum DeepSeekV41DevicePlan {

    /// Which format a linear resolved to.
    ///
    /// The scale companion decides between the two fp8 families the engine
    /// carries: an E8M0 scale is the 32x32 ue8m0 grid this architecture ships, a
    /// bf16 scale belongs to the 128x128 V3 grid, which has no kernel here. Both
    /// would "work" if mis-dispatched and produce plausible numbers, so the
    /// mismatch is a load-time problem instead.
    ///
    /// A quantized weight can also be published as RAW BYTES rather than as a typed
    /// float format. This checkpoint's routed experts are exactly that: the
    /// safetensors header says `I8` and the row width is already packed, so the
    /// dtype alone cannot say whether a row holds one value per byte (E4M3) or two
    /// (E2M1). The published row width against the scale row does say it, because
    /// both are derived from the same logical input width: a packed MXFP4 row is
    /// `in/2` bytes and its scale row `in/32` entries, i.e. exactly 16 scale entries
    /// per weight byte, while an E4M3 row is `in` bytes, i.e. 32. Reading that ratio
    /// is what keeps the MXFP4 kernels from being dispatched on an int8 matrix (a
    /// factor-of-two error in every row) and the reverse.
    public static func linearFormat(
        tensor: DeepSeekV41DeviceTensor?,
        scale: DeepSeekV41DeviceTensor?
    ) -> DeepSeekV41LinearFormat {
        guard let tensor else { return .unsupported }
        let dtype = tensor.dtype.uppercased()
        if dtype.contains("E2M1") || dtype.contains("MXFP4") || dtype == "FP4" || dtype.hasPrefix("F4") {
            return .mxfp4
        }
        if tensor.isFP8 {
            guard let scale, scale.isScaleCompanion, !scale.isBF16, !scale.isF16 else {
                return .unsupported
            }
            return .fp8Block32
        }
        if tensor.isBF16 { return .bf16 }
        // Unannotated bytes with a block scale are a quantized weight whose dtype the
        // writer did not spell out.
        let isRawByte = dtype == "I8" || dtype == "U8" || dtype == "INT8"
            || dtype.contains("UINT8")
        if isRawByte, let scale, scale.isScaleCompanion, !scale.isBF16, !scale.isF16,
           scale.columns > 0 {
            if tensor.columns == scale.columns * 16 { return .mxfp4 }
            if tensor.columns == scale.columns * 32 { return .fp8Block32 }
        }
        return .unsupported
    }

    public static func gemvKernel(_ format: DeepSeekV41LinearFormat) -> String? {
        switch format {
        case .fp8Block32: return DeepSeekV41Kernels.fp8Gemv
        case .mxfp4: return DeepSeekV41Kernels.mxfp4Gemv
        case .bf16: return DeepSeekV41Kernels.bf16Gemv
        case .unsupported: return nil
        }
    }

    /// Whether a BF16 projection should spread one output row over a threadgroup.
    ///
    /// Two kernels compute the same dot product with the parallelism in different
    /// places. `bf16_gemv` gives a thread a whole row and keeps the grid at
    /// `outDim * rows` threads; `bf16_gemv_rows` gives a row a threadgroup. Neither
    /// dominates, and which wins is decided by how much work the grid has
    /// (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #10"):
    ///
    /// - A hundred-odd rows of a wide reduction starve the first form. `attn.wo_a`
    ///   is eight bands of 128 rows over 8,192 columns, so a block of eight
    ///   positions is 1,024 threads; the row-per-threadgroup form is 10.7x faster
    ///   there and 5.2x faster on `attn.wkv` (448 rows).
    /// - A tall, narrow projection has plenty of rows and the reverse holds: at
    ///   73,728 rows the first form is 2.4x faster, because a 64-lane threadgroup
    ///   with three float4 loads each spends more time at its barrier than on the
    ///   reduction.
    ///
    /// The threshold is where the measured crossover sits: the row-per-threadgroup
    /// form still wins by 2.3x at 6,144 threads and loses by 10% at 12,288. A decode
    /// step is the exception and takes the row-per-threadgroup form at any row
    /// count, because with one row there is no second position to reuse a row's
    /// bytes and the one-thread form was slower at every shape measured (1.4x to
    /// 22x).
    public static func bf16GemvWantsWideGrid(outDim: Int, rows: Int) -> Bool {
        let height = max(1, rows)
        guard height > 1 else { return true }
        return outDim * height <= 8_192
    }

    /// Input width at which one output row stops being the cheapest unit of work.
    ///
    /// A threadgroup reading one output row loads every position's vector for the
    /// length of that row, so a block of eight re-reads its activations once per row
    /// and there are tens of thousands of rows. Sharing that load between two rows
    /// halves it, and whether that beats the extra accumulators depends only on how
    /// long the row is: swept across input widths at a fixed 7,168-row output the
    /// pair form measured 0.94x at 1,024, 1.00x at 1,536, 1.06x at 2,048, 1.05x at
    /// 3,072, 0.97x at 4,096, 1.20x at 6,144 and 1.20-1.34x at 8,192. A second run
    /// put 3,072 and 4,096 at 1.22x and 1.32x, so the crossover is somewhere between
    /// 2,048 and 6,144 and this line errs to the conservative side of it. The
    /// published `attn.wq_b` (1,536 wide) keeps the one-row form either way and
    /// `attn.wo_a`, `attn.wo_b` and `attn.wq_a` (7,168-8,192) take the pair
    /// (`DeepSeekV41PrefillMeasurementTests.testWhatAWiderBlockSavesOnAWeightRead`).
    /// Four rows per threadgroup was measured too and lost everywhere (0.82x, 0.82x,
    /// 1.30x), because thirty-two accumulators cost more than the input they save.
    public static let rowSharingWidth = 6_144

    /// Which BF16 GEMV kernel a projection gets.
    ///
    /// A full block of eight positions — `chunkSlots`' ceiling — takes
    /// `bf16_gemv_rows8`, which gives a threadgroup one output row and streams it once
    /// for every position, so the weight is read as often as it changes instead of once
    /// per position. It measured faster than both other forms at every published shape,
    /// from 448 rows to 73,728, so there is no threshold to pick: an eight-position
    /// block always wants a block form. Which of the two, `rowSharingWidth` decides. A
    /// shorter batch has neither and falls back to the two-way rule in
    /// `bf16GemvWantsWideGrid`.
    public static func bf16GemvForm(
        outDim: Int,
        inDim: Int,
        rows: Int
    ) -> DeepSeekV41BF16GemvForm {
        if max(1, rows) == 8 {
            return max(1, inDim) >= rowSharingWidth ? .blockPair : .block
        }
        return bf16GemvWantsWideGrid(outDim: outDim, rows: rows) ? .wideGrid : .perRow
    }

    /// Which FP8 block-scaled GEMV kernel a projection gets.
    ///
    /// `dsv41_fp8_block32_gemv` gives a thread a whole output row: with `outDim * rows`
    /// threads the grid is wide, but every lane walks its own row, so a warp's 32 loads
    /// land 32 row-widths apart and each one pulls a sector for a single byte.
    /// `dsv41_fp8_block32_gemv_rows` gives the row a threadgroup and strides the
    /// reduction across its lanes, which turns those 32 scattered sectors into one
    /// contiguous 1 KB window per step, and pays for it with a reduction barrier per
    /// row.
    ///
    /// The barrier is the whole cost, so what decides is how many blocks a lane gets.
    /// At 64 lanes a row of 1,024-1,536 values is 32-48 blocks, i.e. fewer than one
    /// block per lane; a row of 4,096 is 128 and wins 2-3.9x. The measured crossover
    /// is `inDim` 2,048, exactly one block per lane, and
    /// `testWhatTwoRowsPerThreadgroupSavesOnTheFP8Gemv` sweeps 1,024-4,096 at a fixed
    /// row count. `attn.wq_b` is the published shape on the losing side: 32,768 rows
    /// over 1,280 columns is 40 blocks, so the one-thread form is 1.07-1.6x faster
    /// there (a block of positions included) and this rule sends it that way. The
    /// numbers are in `Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #20" and "#21".
    ///
    /// A row shorter than 2,048 columns is not automatically the one-thread form's:
    /// that argument assumes the weft is wide enough to run the block, and
    /// `attn.indexer.wq_b` (4,096 rows over 1,280) is not (`#74`). See
    /// `fp8WideGridThreadThreshold`.
    /// Threads, in the one-thread-per-row form, below which the grid cannot fill the
    /// machine and the coalesced form's reduction barrier is worth paying instead.
    ///
    /// `#74` measured both forms on the indexer's `attn.indexer.wq_b` (4,096 rows over
    /// 1,280 columns, one position per dispatch): the coalesced form is 1.65x faster,
    /// 0.741 -> 0.450 ms/position for the stage that encodes it. The same comparison on
    /// `attn.wq_b` (32,768 rows over the same 1,280 columns) has the one-thread form
    /// ahead (`#21`). Both shapes give a thread one FP8 row, so the difference is how
    /// many threads there are to run them: 4,096 starves the machine, 32,768 does not.
    /// This sits between the two on a log scale and errs conservative, the direction
    /// `#18` chose for `rowSharingWidth`.
    public static let fp8WideGridThreadThreshold = 16_384

    public static func fp8GemvWantsWideGrid(outDim: Int, inDim: Int, rows: Int) -> Bool {
        guard outDim >= 32 else { return false }
        if inDim >= 2_048 { return true }
        // A short row is the lane-per-block side of the argument and is unchanged; the
        // clause below is the OCCUPANCY side, which only matters for a row too short to
        // reach 2,048 columns and an `outDim` too small to fill the machine.
        return outDim * max(1, rows) < fp8WideGridThreadThreshold
    }

    /// Whether an FP8 projection over a BLOCK of positions takes the slot form.
    ///
    /// Both existing forms carry a token axis, so a block of eight positions is eight
    /// visits per output row and each of them re-requests the same 1.25-8 KB. At the
    /// checkpoint's three large attention projections that repetition is 58% of the
    /// dense half and is flat between widths four and eight, i.e. exactly a per-position
    /// byte cost (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #73"). The slot form keeps the
    /// row's bytes in registers across the whole block instead, which is
    /// `bf16_gemv_rows8`'s trade in the FP8 block-scaled shape.
    ///
    /// MEASURED AND REJECTED: enabling it takes the dense half from 15.1 to 36.6
    /// ms/position at block width eight, so the repetition the form removes is served
    /// by the caches and the threadgroups it consumes are what the stages wanted. The
    /// rule still describes which shapes WOULD qualify, and `enablesFP8SlotGemv` is the
    /// only way to reach it, because a rule nobody can run is not a rule.
    public static func fp8GemvWantsSlotForm(outDim: Int, inDim: Int, rows: Int) -> Bool {
        rows > 1 && outDim >= 32 && inDim >= 32
    }

    /// Which shape of the routed mixture's kernels a dispatch gets.
    ///
    /// The one-thread forms give a thread a whole row and walk it block by block, so
    /// a warp's lanes are a full weight row apart; the `_rows` forms give the row a
    /// threadgroup and stride its blocks across the lanes. Measured on the published
    /// expert (2,304 x 5,120 gate and up, 5,120 x 2,304 down), the coalesced forms
    /// are 3-5x faster, which is the whole routed half of a decoded token
    /// (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #20"). The rule is a threshold rather
    /// than a constant so a shape whose row is only a couple of blocks wide keeps
    /// the form that has no reduction to pay for.
    public static func mixtureWantsWideGrid(inDim: Int, outDim: Int) -> Bool {
        outDim >= 32 && inDim >= 1_024
    }

    /// The lanes the shared expert's coalesced fused pair dispatches at.
    ///
    /// 32 is one SIMD group, so `simd_sum` finishes the reduction and the kernel
    /// returns without touching threadgroup memory or paying a barrier. Measured on
    /// the checkpoint's own shapes: the fused gate+up is a tie (0.123 ms at 32 lanes,
    /// 0.122 at 64, 4.1x the one-thread form either way) and the down projection is
    /// 9% better at 32 (0.084 against 0.092, 1.81x), which in situ over a 128-position
    /// walk is 4.05 against 4.25 ms/position for the pair. The plain
    /// `gemvLaneWidth` 64 stays what the FP8 GEMV uses: that kernel measured the other
    /// way round (`#20`), and it reduces ONE matrix rather than a fused pair.
    public static let fp8FusedLaneWidth = 32

    /// The lanes the mHC coefficient projection dispatches at, which depends on how
    /// many threadgroups the grid has.
    ///
    /// The projection is `(2 + mult) * mult` = 24 logits over a `mult * hidden` =
    /// 20,480-wide stack, so a WALK's grid is 24 threadgroups: the machine is covered
    /// by 24 x `lanes` threads and nothing else is in the buffer. `#9` swept the lane
    /// width at a BLOCK's occupancy (8 slots = 192 threadgroups) and picked 256, which
    /// is still the right answer there — with the four-chain form the re-run at the
    /// checkpoint's 5,120 width is 0.015 ms at 256, 0.014 at 512 and 0.015 at 1,024,
    /// i.e. flat inside a block's eight-way amortization. One slot is the opposite:
    /// 0.008 ms at 256 against **0.006 at 1,024**, 240 against 337 GB/s, because 24
    /// threadgroups of 256 is 6,144 threads and not enough of them to cover a 2 MB
    /// read's latency, while 24,576 is.
    ///
    /// `testWhatOneHyperConnectionProjectionCostsAtThePublishedWidths` is the sweep.
    /// Its arms cycle 40 distinct weight regions (79 MB, near the 157 MB a position
    /// reads), so the rate is a read rather than one region's cache hit; the in-situ
    /// result is `#62`'s `hcAttentionCoefficients` window, which `#60` measured at 4.09
    /// ms per walked position, i.e. 102 us per layer against 19 GB/s.
    public static func hyperConnectionLaneWidth(slots: Int) -> Int {
        slots <= 1 ? 1_024 : 256
    }

    /// The shared expert's block width and every other constant above were measured on
    /// one machine; this one errs the same way — a wider threadgroup at a walk costs
    /// one barrier past 32 SIMD groups and buys 4x the memory-level parallelism.
    public static let hyperConnectionMaxLaneWidth = 1_024

    /// Whether the router's top-k runs as one SIMD group per position or as one
    /// thread.
    ///
    /// The scan's per-expert score is `sqrtsoftplus` — three transcendentals — and
    /// `#63` measured the one-thread form at **72 us per position** for 384 experts,
    /// 6.6% of a decode's device time, while the projection beside it is 6. The lane
    /// form keeps `count` candidates per lane in fixed-size registers and merges
    /// them with the same total order, so it is exact rather than approximate.
    ///
    /// The cap is the merge's fixed register list: the published top-k is 6 and eight
    /// is where the per-lane list still unrolls. A checkpoint with a wider top-k keeps
    /// the one-thread scan rather than spilling.
    public static func routerTopKWantsLanes(topK: Int) -> Bool {
        topK >= 1 && topK <= 8
    }

    /// The fused gate+up kernel, or nil when the format's kernel cannot apply the
    /// checkpoint's `swiglu_limit`. The clip is part of the trained function, so a
    /// kernel without it is a wrong answer rather than a rougher approximation.
    public static func swigluKernel(
        _ format: DeepSeekV41LinearFormat,
        swigluLimit: Float
    ) -> String? {
        switch format {
        case .fp8Block32: return DeepSeekV41Kernels.fp8SwiGLU
        case .mxfp4: return DeepSeekV41Kernels.mxfp4SwiGLU
        case .bf16: return swigluLimit > 0 ? nil : DeepSeekV41Kernels.bf16SwiGLU
        case .unsupported: return nil
        }
    }

    public static func downKernel(_ format: DeepSeekV41LinearFormat) -> String? {
        switch format {
        case .fp8Block32: return DeepSeekV41Kernels.fp8DownAccumulate
        case .mxfp4: return DeepSeekV41Kernels.mxfp4DownAccumulate
        case .bf16: return DeepSeekV41Kernels.bf16DownAccumulate
        case .unsupported: return nil
        }
    }

    /// The embedding lookup. A packed-MXFP4 table cannot be looked up by the
    /// existing kernels (they expect one byte per value), so it is unsupported
    /// rather than silently dequantized as E4M3.
    public static func embeddingKernel(
        tensor: DeepSeekV41DeviceTensor?,
        scale: DeepSeekV41DeviceTensor?
    ) -> String? {
        guard let tensor else { return nil }
        switch linearFormat(tensor: tensor, scale: scale) {
        case .bf16: return DeepSeekV41Kernels.bf16Embedding
        case .fp8Block32: return DeepSeekV41Kernels.mxfp8Embedding
        case .mxfp4, .unsupported: return nil
        }
    }

    /// Grid one RMSNorm row needs. `dsv41_rmsnorm_f32_gain` treats
    /// `threadgroup_position_in_grid` as the row index, so exactly one threadgroup
    /// may be dispatched per row: a grid of `width` threads would let Metal launch
    /// several threadgroups for a wide row and the extras would read and write past
    /// the row they were meant to normalize.
    public static func normDispatch(
        width: Int,
        lanes: Int
    ) -> (threadgroups: MTLSize, threadsPerThreadgroup: MTLSize) {
        let laneCount = max(32, lanes)
        return (
            MTLSize(width: 1, height: 1, depth: 1),
            MTLSize(width: laneCount, height: 1, depth: 1)
        )
    }

    /// The threadgroup staging a reduction over `lanes` threads needs: one
    /// float per SIMD group, rounded up to Metal's 16-byte granularity.
    ///
    /// `setThreadgroupMemoryLength` refuses a length that is not a multiple of
    /// 16 bytes, and `lanes` is the pipeline's own max: a kernel whose limit is
    /// 32 or 64 threads would otherwise stage 4 or 8 bytes. The driver runs an
    /// unrounded length, so only the debug layer names it.
    ///
    /// The SIMD-group count is CEIL(lanes / 32), not `lanes / 32`: a
    /// threadgroup whose lane count is not a multiple of 32 still has a
    /// trailing partial SIMD group, and `simdIdx` can reach it. Flooring the
    /// count under-allocated the staging for e.g. 129 lanes (16 bytes for 5
    /// groups = 20 bytes).
    public static func reductionStagingBytes(lanes: Int) -> Int {
        let partials = ((max(1, lanes) + 31) / 32) * MemoryLayout<Float>.stride
        return (partials + 15) & ~15
    }

    /// Bytes one VALUE occupies in a stored weight, which is what an address needs.
    ///
    /// This is not `DeepSeekV41DtypeWidth.bytesPerValue`: that one prices memory and
    /// folds the scale payload into the value (E4M3 -> 1 + 1/32). Using it to advance
    /// a band inflated the stride by 3.125%, so each group started 32 weight rows
    /// late and read the previous group's scales.
    public static func storedBytesPerValue(_ format: DeepSeekV41LinearFormat) -> Double {
        switch format {
        case .fp8Block32: return 1
        case .mxfp4: return 0.5
        case .bf16: return 2
        case .unsupported: return 0
        }
    }

    /// Byte strides between the head groups of a block-diagonal projection.
    ///
    /// A block-diagonal matrix is one band per head group stacked along the output
    /// rows, so band `g` starts `perGroupOut` rows into the weight. Its scale
    /// companion is NOT necessarily one row per weight row: the block-scaled FP8
    /// form stores one per 32, and `attn.wo_a` publishes `[256, 128]` scales for an
    /// `[8192, 4096]` weight. Advancing the companion by weight rows then walked
    /// past its end after the first group, so groups 1..7 read whatever bytes came
    /// next in the shard as E8M0 exponents. That is a wrong answer with no error
    /// anywhere: the model ran, and every prompt came out degraded.
    ///
    /// A per-row companion (the MXFP4 expert layout) keeps one scale row per weight
    /// row, so the stride is the whole band. Both are derived from the companion's
    /// own row count so a checkpoint cannot be read with the other one's rule.
    public static func blockDiagonalStrides(
        outDim: Int,
        inDim: Int,
        scaleRows: Int?,
        groups: Int,
        storedBytesPerValue: Double
    ) -> (weight: Int, scale: Int) {
        let groupCount = max(1, groups)
        let perGroupOut = max(1, outDim / groupCount)
        let perGroupIn = max(1, inDim / groupCount)
        let scaleRowsPerWeightRow = max(1, outDim / max(1, scaleRows ?? outDim))
        return (
            Int((Double(perGroupOut * perGroupIn) * storedBytesPerValue).rounded()),
            max(1, perGroupOut / scaleRowsPerWeightRow) * max(1, perGroupIn / 32)
        )
    }

    /// Rows one position may gather: its window plus the compressed rows the
    /// addressing rule reads.
    ///
    /// A layer that runs an indexer keeps `min(index_topk, produced)` compressed
    /// rows, so `index_topk` is the bound there — it is not "0 means every row".
    /// A compressed layer with no indexer (`index_topk == 0`) falls back to the
    /// "all rows the candidate mask can expose" rule, which the block counts
    /// bound; pricing the indexed case off those counts instead allocated ~25×
    /// the buffer this checkpoint needs (16,512 rows for what is really 640) and
    /// made the readiness line misleading.
    ///
    /// This bounds the attention as well as the gather: the kernel keeps one score
    /// per gathered row in threadgroup memory, so a budget past
    /// `device.maxThreadgroupMemoryLength` / 4 is refused when the first position
    /// decodes rather than gathered into a buffer nothing can read.
    public static func gatherRowBudget(config: DeepSeekV41Config) -> Int {
        let window = max(1, config.windowSize)
        if config.indexTopK > 0 { return window + config.indexTopK }
        let candidates = max(1, config.candidateTopKBlocks) * max(1, config.candidateBlockSize)
        return window + candidates
    }

    /// How many positions one prefilled block runs at once.
    ///
    /// Bounded three ways. By the window, because the ring holds exactly `window`
    /// rows: writing position `p + 1` evicts `p + 1 - window`, which a query at `p`
    /// still needs, so a block wider than the window would read a row its own
    /// successors had overwritten. By the context, which may be shorter. And by a
    /// ceiling, because every per-position vector is replicated: at the published
    /// widths a slot is a few hundred kilobytes, so eight of them cost a couple of
    /// megabytes against a checkpoint that streams hundreds of gigabytes.
    public static func chunkSlots(config: DeepSeekV41Config, contextLength: Int) -> Int {
        let window = max(1, config.windowSize)
        let ceiling = 8
        return max(1, min(ceiling, min(window, max(1, contextLength))))
    }

    /// How many positions one prefill block carries: the workspace's width, at every
    /// prompt length.
    ///
    /// `#70` shipped a threshold here (the workspace width below 64 positions, four
    /// above) on the theory that a short prompt's routed experts fit the arena, so
    /// per-layer overhead dominates and the widest block wins. That sweep, and every
    /// prefill table before it, ran with the arena UNWIRED (the harness's `wireArena:
    /// false`, so `#20`-`#56` compare like with like), a regime the app never runs in:
    /// production `mlock`s every slot when the memory plan grants it, and `#56` measured
    /// the same bytes into the same slots at 4.6-6.7 GB/s unwired against 13.0 wired.
    /// With the arena wired the fill runs at the disk's own ceiling, and the width is
    /// worth 0.2-4.5% instead of the 6-24% the unwired sweep saw (`Benchmarks/PERF_FINDINGS.md`,
    /// "DSV4.1 #71"). The same text stream, cold arena, rotated rounds, shipping arena,
    /// three processes, ms per position:
    ///
    ///     positions   walk     width 4           width 8          runs
    ///     128         121.5    102.6 (101.6-114.0)  99.7 (97.8-112.2)  3, eight ahead in 3
    ///     64          154.5    133.7            133.4            1, tied
    ///     31          190.4    173.6 (179.9-182.3)  165.7 (179.2-187.4)  3, eight ahead in 2
    ///
    /// Eight is ahead in five of the six comparisons and behind once, by 2.7% on the
    /// app's own 31-token prompt in the run whose machine state was slowest. So the
    /// answer is the widest block the workspace holds, which is what the engine ran
    /// before `#70` and what this returns: the seam stays so a future sweep can move it
    /// without touching `prefillChunk`, and `promptTokens` stays in the signature because
    /// a width rule is about a prompt's length even when the answer does not depend on it.
    public static func prefillBlockWidth(
        config: DeepSeekV41Config,
        contextLength: Int,
        promptTokens: Int
    ) -> Int {
        return chunkSlots(config: config, contextLength: contextLength)
    }

    /// Wiring problems the executor can see without touching a weight: a dimension
    /// a kernel cannot chew, a compress ratio wider than the window ring, the
    /// stages only the reference implements.
    public static func problems(
        config: DeepSeekV41Config,
        plan: [DeepSeekV41LayerPlan]
    ) -> [String] {
        var problems: [String] = []

        let budget = gatherRowBudget(config: config)
        for layer in plan where layer.flavor == .compressed {
            if layer.compressRatio > max(1, config.windowSize) {
                problems.append(
                    "layers.\(layer.index): compress_ratio \(layer.compressRatio) is wider than the "
                        + "\(config.windowSize)-row window ring, so its pool block is not resident"
                )
            }
            if config.indexTopK <= 0 && config.candidateTopKBlocks <= 0 {
                problems.append(
                    "layers.\(layer.index): no index_topk or candidate_topk_blocks, so a compressed "
                        + "layer would have to gather its whole compressed cache"
                )
            }
            if layer.compressedKVSource < 0 {
                problems.append("layers.\(layer.index): compressed layer has no cache owner")
            }
        }
        for layer in plan where layer.engramTable != nil {
            let table = layer.engramTable ?? -1
            guard table >= 0, table < config.engramTables.count else {
                problems.append(
                    "layers.\(layer.index): Engram table index \(table) has no entry in "
                        + "engram_layer_ids (\(config.engramTables.count) tables)"
                )
                continue
            }
            let spec = config.engramTables[table]
            if spec.maxNgramSize < 2 || spec.headCount <= 0 {
                problems.append(
                    "layers.\(layer.index): Engram table \(table) has no hash columns to read "
                        + "(max_ngram_size \(spec.maxNgramSize), n_heads \(spec.headCount))"
                )
            }
            if spec.headDimension <= 0 {
                problems.append(
                    "layers.\(layer.index): Engram table \(table) publishes no head dimension"
                )
            }
            if spec.rowCount <= 0 {
                problems.append("layers.\(layer.index): Engram table \(table) publishes no rows")
            }
            if spec.layer != layer.index {
                problems.append(
                    "layers.\(layer.index): Engram table \(table) belongs to layer \(spec.layer)"
                )
            }
        }
        let widest = max(
            config.hiddenSize,
            config.cacheRecordWidth,
            config.qLoraRank,
            config.oLoraRank,
            max(1, config.moeIntermediateSize),
            config.numAttentionHeads * config.qkHeadDim
        )
        if widest % 32 != 0 {
            problems.append(
                "a \(widest)-wide projection is not a multiple of 32, which the block-scaled kernels require"
            )
        }
        if budget < max(1, config.windowSize) {
            problems.append("gather budget \(budget) cannot hold the window")
        }
        // The router kernel keeps its top-k in a 64-entry stack array and clears the
        // readback buffers when it cannot, so a larger top-k would silently zero the
        // mixture instead of routing.
        if config.numActivatedExperts > 64 {
            problems.append(
                "n_activated_experts = \(config.numActivatedExperts) exceeds the router kernel's 64-way bound"
            )
        }
        return problems
    }

    /// Every stage this executor encodes. The switch in `encode` is exhaustive, so
    /// this set exists purely so a test can assert full coverage of the shared
    /// layer pipeline.
    public static let encodedStages: Set<DeepSeekV41ForwardStages.Stage> = [
        .engram,
        .hcAttentionCoefficients,
        .mixAttentionStreams,
        .attnNorm,
        .queryDown,
        .queryUp,
        .queryNorm,
        .ropeQuery,
        .latentProject,
        .latentNorm,
        .ropeLatent,
        .indexer,
        .writeLatent,
        .compressPool,
        .attention,
        .ropeOutput,
        .outputDown,
        .outputUp,
        .writeAttentionStreams,
        .hcFFNCoefficients,
        .mixFFNStreams,
        .ffnNorm,
        .router,
        .sharedExpert,
        .routedExperts,
        .writeFFNStreams,
        .collapseStreams
    ]

    /// The stages that run before the routing readback, and the ones that run
    /// after it. The split is the one host round trip a layer needs: the expert
    /// mixture binds per-expert byte offsets, which are host values.
    public static let frontHalf: [DeepSeekV41ForwardStages.Stage] = {
        let pipeline = DeepSeekV41ForwardStages.layerPipeline
        guard let split = pipeline.firstIndex(of: .router) else { return pipeline }
        return Array(pipeline[...split])
    }()

    public static let backHalf: [DeepSeekV41ForwardStages.Stage] = {
        let pipeline = DeepSeekV41ForwardStages.layerPipeline
        guard let split = pipeline.firstIndex(of: .router) else { return [] }
        return Array(pipeline[(split + 1)...])
    }()
}

// MARK: - Vector bank

/// The small FP32 vectors a layer needs as kernels' arguments: norm gains, the
/// sink logits, the router bias, and the hyper-connection read/scale/base triples.
///
/// They are resolved once, at load, by reading the mapped shard bytes on the host
/// (the shard buffers are `storageModeShared`) and decoding by dtype. Reading them
/// through per-dtype kernels instead would mean the norm gain's stride had to
/// match a kernel's assumption, and a bf16 gain read at an f16 stride is a
/// silently-wrong result rather than a crash. A few hundred KB per model buys
/// dtype-agnosticism and one binding per kernel argument.
nonisolated final class DeepSeekV41VectorBank: @unchecked Sendable {

    private let device: MTLDevice
    private let buffers: [UInt32: MTLBuffer]
    private var bank: [String: MTLBuffer] = [:]
    private var constants: [String: MTLBuffer] = [:]

    init(device: MTLDevice, buffers: [UInt32: MTLBuffer]) {
        self.device = device
        self.buffers = buffers
    }

    /// Keyed by namespace as well as role and layer: a draft stage's `attn_norm` is
    /// `mtp.N.attn_norm`, not `layers.N.attn_norm`, and the two would otherwise share
    /// one buffer.
    static func key(_ role: DeepSeekV41TensorRole, scope: DeepSeekV41TensorScope, layer: Int?) -> String {
        "\(scope.rawValue)|\(role.rawValue)|\(layer.map(String.init) ?? "-")"
    }

    func store(
        _ role: DeepSeekV41TensorRole,
        scope: DeepSeekV41TensorScope = .backbone,
        layer: Int?,
        ref: DeepSeekV41TensorRef?,
        resizeTo count: Int? = nil
    ) -> Bool {
        guard let ref, let values = read(ref, resizeTo: count) else { return false }
        guard let buffer = makeBuffer(values) else { return false }
        bank[Self.key(role, scope: scope, layer: layer)] = buffer
        return true
    }

    func buffer(
        _ role: DeepSeekV41TensorRole,
        scope: DeepSeekV41TensorScope = .backbone,
        layer: Int?
    ) -> MTLBuffer? {
        bank[Self.key(role, scope: scope, layer: layer)]
    }

    /// The gain for a norm, falling back to ones. The reference's `rmsNorm` treats
    /// a gain whose width disagrees with the input as "no gain", and a slot the
    /// checkpoint does not publish is the same case.
    func gain(
        _ role: DeepSeekV41TensorRole,
        scope: DeepSeekV41TensorScope = .backbone,
        layer: Int?,
        width: Int
    ) -> MTLBuffer? {
        if let stored = buffer(role, scope: scope, layer: layer), stored.length >= width * 4 {
            return stored
        }
        return constant(1, count: width)
    }

    /// A uniform vector, cached per `(value, count)`.
    func constant(_ value: Float, count: Int) -> MTLBuffer? {
        let key = "\(value)|\(count)"
        if let existing = constants[key] { return existing }
        guard let buffer = makeBuffer([Float](repeating: value, count: max(1, count))) else {
            return nil
        }
        constants[key] = buffer
        return buffer
    }

    private func makeBuffer(_ values: [Float]) -> MTLBuffer? {
        guard !values.isEmpty else { return nil }
        return values.withUnsafeBytes { raw in
            device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)
        }
    }

    private func read(_ ref: DeepSeekV41TensorRef, resizeTo count: Int?) -> [Float]? {
        guard let shard = ref.shardIndex,
              let offset = ref.offset,
              let buffer = buffers[UInt32(shard)],
              buffer.storageMode == .shared else { return nil }
        let elementCount = max(1, ref.shape.reduce(1, *))
        guard elementCount > 0, offset >= 0 else { return nil }
        let dtype = ref.dtype.uppercased()
        let contents = buffer.contents()

        var values: [Float]
        if dtype.contains("BF16") {
            guard offset + elementCount * 2 <= buffer.length else { return nil }
            let pointer = contents.advanced(by: offset).assumingMemoryBound(to: UInt16.self)
            values = (0..<elementCount).map { Float(bitPattern: UInt32(pointer[$0]) << 16) }
        } else if dtype.contains("F16") {
            guard offset + elementCount * 2 <= buffer.length else { return nil }
            let pointer = contents.advanced(by: offset).assumingMemoryBound(to: UInt16.self)
            values = (0..<elementCount).map { Float(Float16(bitPattern: pointer[$0])) }
        } else if dtype.contains("F32") {
            guard offset + elementCount * 4 <= buffer.length else { return nil }
            let pointer = contents.advanced(by: offset).assumingMemoryBound(to: Float.self)
            values = Array(UnsafeBufferPointer(start: pointer, count: elementCount))
        } else {
            return nil
        }

        guard let count, count > 0, values.count != count else { return values }
        if values.count > count { return Array(values.prefix(count)) }
        return values + [Float](repeating: 0, count: count - values.count)
    }
}

// MARK: - Parity probes

/// Buffers the device writes its intermediates into, so a parity harness can read
/// what a stage computed after the workspace has reused the buffer.
///
/// Every field is nil in production, and a nil probe is skipped rather than bound:
/// the copy is one dispatch per set field and nothing reads the result.
nonisolated public struct DeepSeekV41ParityProbes {
    /// The stack the attention coefficients are projected from (`mult * hidden`).
    public var beforeAttention: MTLBuffer?
    /// `(2 + mult) * mult` logits for each sub-layer's projection.
    public var attentionLogits: MTLBuffer?
    public var feedForwardLogits: MTLBuffer?
    /// The layer the two coefficient captures are taken at. Nil copies them at every
    /// layer, which leaves the LAST layer's values — forty layers of amplification
    /// away from the projection that is being compared. A lane-width or reduction-order
    /// change has to be read at the layer it happens in.
    public var hyperConnectionCaptureLayer: Int?
    /// The stack after the attention sub-layer's `hc_post` (`mult * hidden`).
    public var afterAttention: MTLBuffer?
    /// The FFN's normed input (`hidden`), captured at `sharedExpertCaptureLayer`.
    public var ffnNormed: MTLBuffer?
    /// The shared expert's fused gate/up output (`sharedIntermediate`), captured at
    /// `sharedExpertCaptureLayer` — the one buffer that depends on nothing but the
    /// normed input and the expert's own weights, so two kernel forms can be compared
    /// on real activations rather than through forty layers of amplification.
    public var sharedIntermediate: MTLBuffer?
    /// The layer the two feed-forward captures are taken at. Nil disables them.
    public var sharedExpertCaptureLayer: Int?

    public init(
        beforeAttention: MTLBuffer? = nil,
        attentionLogits: MTLBuffer? = nil,
        feedForwardLogits: MTLBuffer? = nil,
        hyperConnectionCaptureLayer: Int? = nil,
        afterAttention: MTLBuffer? = nil,
        ffnNormed: MTLBuffer? = nil,
        sharedIntermediate: MTLBuffer? = nil,
        sharedExpertCaptureLayer: Int? = nil
    ) {
        self.beforeAttention = beforeAttention
        self.attentionLogits = attentionLogits
        self.feedForwardLogits = feedForwardLogits
        self.hyperConnectionCaptureLayer = hyperConnectionCaptureLayer
        self.afterAttention = afterAttention
        self.ffnNormed = ffnNormed
        self.sharedIntermediate = sharedIntermediate
        self.sharedExpertCaptureLayer = sharedExpertCaptureLayer
    }
}

// MARK: - Executor

/// One index-source layer's sparse-attention choice, kept so a probe can read it.
///
/// `producedRows` is how many compressed rows exist behind the query, `visibleRows`
/// how many of them the position may see, and `topK` how many the cut may keep. The
/// three differ once the row count passes `index_topk`, which is the case the rule
/// exists for: `selected` is then a SCORED subset of the reachable rows rather than
/// the newest `topK` of them. `scores` is one value per produced row, in row order,
/// carrying `-inf` for the rows past the frontier.
nonisolated public struct DeepSeekV41IndexSelectionRecord: Sendable {
    public var layer: Int
    public var position: Int
    public var producedRows: Int
    public var visibleRows: Int
    public var topK: Int
    public var selected: [Int]
    public var scores: [Float]

    public init(
        layer: Int,
        position: Int,
        producedRows: Int,
        visibleRows: Int,
        topK: Int,
        selected: [Int],
        scores: [Float]
    ) {
        self.layer = layer
        self.position = position
        self.producedRows = producedRows
        self.visibleRows = visibleRows
        self.topK = topK
        self.selected = selected
        self.scores = scores
    }
}

// MARK: - Indexer sections

/// The three unrelated things one `.indexer` stage encodes, so a stage table can
/// bill each of them (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #74").
///
/// The stage is one command buffer in every production path, and splitting it is a
/// measurement instrument: `recordsStageTiming` gives each section its own buffer,
/// which adds a submission per section that the shipped layout does not pay. The
/// RATIO between the sections is the result; the sum is not the shipped wall.
enum DeepSeekV41IndexerSection: String, CaseIterable {
    /// The compressor's two block-scaled projections plus its pool, on the four
    /// layers that own a compressed KV cache. Runs for every slot, because the pool
    /// kernel itself is gated on the group completing, not the projections.
    case pool
    /// The indexer's own two projections and its query rope, on the eight layers that
    /// own a compressed index. Per position, and between them they re-read
    /// `attn.indexer.wq_b` (1280 x 4096 of E4M3) once for every position of a block.
    case project
    /// The row scores: `index_topk`-capped rows, one thread each, every one of them a
    /// `headCount * headWidth` dot product against the compressed key cache.
    case select
}

// MARK: - Indexer input probe

/// Asks the executor to keep what one index-source layer's indexer was given.
///
/// `Indexer.forward` derives its key cache from one pooled latent per compressed
/// row, so a parity harness cannot reconstruct the layer from the query side alone:
/// the latents are the input. `latents` is a caller-provided buffer of
/// `contextLength * cacheRecordWidth` floats, one row per position, written as each
/// group completes; the query-side vectors come back in `indexerInputDump`.
nonisolated public struct DeepSeekV41IndexerInputRequest: Sendable {
    /// The layer whose pooled latent is kept. It must be a compressed-KV owner,
    /// because only that layer runs the compressor and the index-key write.
    public var layer: Int
    /// The position whose `x` and `qr` are kept, and whose scores are dumped.
    public var position: Int
    /// One `cacheRecordWidth`-wide latent per position, `0 ..< contextLength`.
    public var latents: MTLBuffer

    public init(layer: Int, position: Int, latents: MTLBuffer) {
        self.layer = layer
        self.position = position
        self.latents = latents
    }
}

/// What the indexer was given at one position, plus the scores it produced.
///
/// `input` and `queryInput` are the two vectors the reference projects itself:
/// `weights_proj` reads the NORMED layer input and `wq_b` reads the rank-normed
/// query, so dumping those rather than the projected heads is what lets the
/// reference's own `wq_b` / `weights_proj` run on the checkpoint's tensors.
nonisolated public struct DeepSeekV41IndexerInputDump: Sendable {
    public var layer: Int
    public var position: Int
    /// The normed layer input at `position`, `hidden` wide.
    public var input: [Float]
    /// The rank-normed query at `position`, `q_lora_rank` wide.
    public var queryInput: [Float]
    /// One score per produced compressed row.
    public var scores: [Float]
    /// The rows the port selected, ascending.
    public var selected: [Int]

    public init(
        layer: Int,
        position: Int,
        input: [Float],
        queryInput: [Float],
        scores: [Float],
        selected: [Int]
    ) {
        self.layer = layer
        self.position = position
        self.input = input
        self.queryInput = queryInput
        self.scores = scores
        self.selected = selected
    }
}

/// Where a block's per-layer time goes, in nanoseconds.
///
/// Three buckets rather than a profiler because the question is narrow: after the
/// mixture was batched, a block still costs ~0.14 ms/position/layer, and the fix
/// depends on whether that is host encode (fewer dispatches over more positions),
/// device time (fewer or cheaper kernels), or the mixture's own encode. Zero unless
/// `DeepSeekV41MetalForward.recordsBlockTiming` is on.
nonisolated public struct DeepSeekV41BlockTiming: Sendable, Equatable {
    /// Host time encoding every stage of the dense half, batched and per slot.
    ///
    /// Net of `indexerWaitNanoseconds`, so it means the same thing the walk's
    /// `frontEncodeNanoseconds` does. The indexer split is a second submission plus a
    /// host readback inside the dense half, and folding it in here is what made a
    /// block read 28.6 ms of "encode" per position against a walked position's ~3.5.
    public var denseEncodeNanoseconds: UInt64 = 0
    /// Host time in the indexer split: the drain of the dense half up to the indexer,
    /// which `encodeBlockStage` submits on its own because the selection is a HOST
    /// value, and the score readback plus the two selections inside it.
    ///
    /// The walk keeps this apart in `DeepSeekV41WalkTiming.indexerWaitNanoseconds`
    /// for the same reason: it is not host work, it is another round trip, and a
    /// bucket that folded it into an encode would overstate what a batching change
    /// could remove.
    public var indexerWaitNanoseconds: UInt64 = 0
    /// Host time blocked on the dense half, which is the routing readback's wait:
    /// device time plus the commit — INCLUDING whatever the queue had not finished,
    /// which is the previous layer's mixture. That is why the two device fields
    /// below exist rather than trusting this one.
    public var frontWaitNanoseconds: UInt64 = 0
    /// Host time encoding the mixture half.
    public var mixtureEncodeNanoseconds: UInt64 = 0
    /// Device time the dense half's command buffers actually occupied, summed from
    /// their own `gpuStartTime`/`gpuEndTime`. A previous half still running on the
    /// queue is not counted here, so this and `mixtureDeviceNanoseconds` are the
    /// split that says which half to work on.
    public var denseDeviceNanoseconds: UInt64 = 0
    /// The same for the mixture half.
    public var mixtureDeviceNanoseconds: UInt64 = 0
    /// Layers measured, so a caller divides by layers rather than by blocks.
    public var layers: Int = 0
    /// Positions measured, i.e. the sum of every measured block's width OVER EVERY
    /// LAYER, so the per-layer buckets divide by it and a per-position figure divides by
    /// `positionCount`.
    public var positions: Int = 0

    /// Wall time the measured blocks took end to end, embedding pass included.
    ///
    /// The four buckets above are HOST intervals and `mixtureEncodeNanoseconds` carries
    /// more than an encode, so on their own they cannot say whether a block's wall time
    /// is accounted for. The walk got that from `#50`'s whole-vs-parts control, which
    /// tiled 96-97% of a position; a block had no equivalent until this field, and at a
    /// published span it is the one that separates "the buckets explain it" from "the
    /// block is mostly idle".
    public var wallNanoseconds: UInt64 = 0
    /// Host time in the embedding pass, which runs once per block rather than per layer
    /// and therefore belongs in `wallNanoseconds` and not in any per-layer bucket.
    public var embeddingNanoseconds: UInt64 = 0
    /// Host time reading a block's routing scores back, one `readRouting` per slot.
    public var routingReadbackNanoseconds: UInt64 = 0
    /// Host time filling the block's deduplicated expert union from the shards.
    ///
    /// Split out of `mixtureEncodeNanoseconds` because it is the disk, not an encode:
    /// a union fill reads up to `count * topK` experts where a walk's fill reads the
    /// misses among six, and at a span whose working set is several times the arena
    /// that is the whole difference between the two layouts (`Benchmarks/PERF_FINDINGS.md`,
    /// "DSV4.1 #46").
    public var expertFillNanoseconds: UInt64 = 0
    /// Arena misses and bytes the union fills actually read, so a block's I/O can be
    /// compared with a walk's without a second instrument.
    public var fillMisses: Int = 0
    public var fillBytes: Int = 0
    /// Wall time blocked inside `waitUntilCompleted` on a dense buffer, and on a mixture
    /// buffer. The mixture half is committed without a wait, so its drain lands in the
    /// NEXT layer's settle: that is the block's hand-off, and a bucket total that folds
    /// it into `frontWaitNanoseconds` cannot say so.
    public var frontDrainNanoseconds: UInt64 = 0
    public var mixtureDrainNanoseconds: UInt64 = 0
    /// How long after the host began waiting a buffer's own device window started.
    /// A drain is late start + device window + tail; a large late start means the queue
    /// had not begun the buffer when the host asked for it.
    public var frontLateStartNanoseconds: UInt64 = 0
    public var mixtureLateStartNanoseconds: UInt64 = 0
    /// How much of `frontWaitNanoseconds` was draining the PREVIOUS layer's mixture.
    ///
    /// `frontWait` is one `settlePending`, and the queue is in order, so the mixture the
    /// layer before committed is drained inside it and then the dense half is. That work
    /// is already billed as `mixtureDeviceNanoseconds` and named in `mixtureDrain`, so a
    /// bucket list that adds `frontWait` to `mixtureDrain` counts it twice, and one that
    /// reads `frontWait` as idle reads real device time as a stall
    /// (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #75"). This is the part to subtract.
    public var frontBusyNanoseconds: UInt64 = 0
    /// The union of every measured device window, so a block's wall can be split into
    /// busy and idle rather than into host buckets that overlap each other.
    ///
    /// The half sums above are sums of BUSY TIME, not of busy SPAN: a block's mixture of
    /// one layer can still be running while the next layer's dense half sits queued
    /// behind it, and `sum - union` is that overlap. `wall - union` is the one number no
    /// host bucket names.
    public var deviceUnionNanoseconds: UInt64 = 0
    /// Measured buffers whose device window came back empty, so the union is a floor
    /// whenever either is non-zero.
    public var frontUnwindowedBuffers: Int = 0
    public var mixtureUnwindowedBuffers: Int = 0

    public init() {}

    /// The part of `frontDrainNanoseconds` that is neither the queue starting the dense
    /// half late nor the dense half running: the host noticing it had finished, plus
    /// whatever the tail of the drain cannot attribute.
    public var frontTailNanoseconds: UInt64 {
        let accounted = frontLateStartNanoseconds
            + min(denseDeviceNanoseconds, frontDrainNanoseconds)
        guard frontDrainNanoseconds > accounted else { return 0 }
        return frontDrainNanoseconds - accounted
    }

    /// The dense half's own share of `frontWaitNanoseconds`: the wait minus the previous
    /// layer's mixture that was drained inside it.
    public var frontOwnDrainNanoseconds: UInt64 {
        frontWaitNanoseconds > frontBusyNanoseconds
            ? frontWaitNanoseconds - frontBusyNanoseconds : 0
    }

    /// The same three terms for the mixture half.
    public var mixtureTailNanoseconds: UInt64 {
        let accounted = mixtureLateStartNanoseconds
            + min(mixtureDeviceNanoseconds, mixtureDrainNanoseconds)
        guard mixtureDrainNanoseconds > accounted else { return 0 }
        return mixtureDrainNanoseconds - accounted
    }

    public var encodedNanoseconds: UInt64 { denseEncodeNanoseconds + mixtureEncodeNanoseconds }

    /// Per-position cost of every bucket, in milliseconds, plus the block's own wall
    /// time so the parts can be checked against the whole.
    public func millisecondsPerPosition() -> (
        wall: Double,
        embedding: Double,
        denseEncode: Double,
        indexerWait: Double,
        frontWait: Double,
        routing: Double,
        expertFill: Double,
        mixtureEncode: Double,
        denseDevice: Double,
        mixtureDevice: Double
    ) {
        let divisor = Double(max(1, positionCount))
        func milliseconds(_ nanoseconds: UInt64) -> Double {
            Double(nanoseconds) / divisor / 1_000_000
        }
        return (
            milliseconds(wallNanoseconds),
            milliseconds(embeddingNanoseconds),
            milliseconds(denseEncodeNanoseconds),
            milliseconds(indexerWaitNanoseconds),
            milliseconds(frontWaitNanoseconds),
            milliseconds(routingReadbackNanoseconds),
            milliseconds(expertFillNanoseconds),
            milliseconds(mixtureEncodeNanoseconds),
            milliseconds(denseDeviceNanoseconds),
            milliseconds(mixtureDeviceNanoseconds)
        )
    }

    /// Positions the measured blocks actually carried.
    ///
    /// Kept as its own field rather than derived from `positions / layers`: the last
    /// block of a prefill is short, so that division truncates and reported every bucket
    /// of a 1,004-position arm 14% high.
    public var positionCount: Int = 0
    /// Blocks measured, so the average width is readable off the table.
    public var blocks: Int = 0

    /// The block's own whole-vs-parts line: how much of a position the buckets explain,
    /// what the union fill read and missed on, and how much of the wait was the queue
    /// rather than the host.
    public func describe() -> String {
        let per = millisecondsPerPosition()
        let blockDivisor = Double(max(1, positionCount)) * 1_000_000
        let host = Double(
            embeddingNanoseconds + denseEncodeNanoseconds + indexerWaitNanoseconds
                + frontWaitNanoseconds + routingReadbackNanoseconds + expertFillNanoseconds
                + mixtureEncodeNanoseconds
        ) / blockDivisor
        let device = per.denseDevice + per.mixtureDevice
        let share = per.wall > 0 ? host / per.wall * 100 : 0
        let missesPerFill = layers > 0 ? Double(fillMisses) / Double(layers) : 0
        let seconds = Double(expertFillNanoseconds) / 1_000_000_000
        let rate = seconds > 0 ? Double(fillBytes) / 1_073_741_824 / seconds : 0
        // The front wait read three ways, because the same total means three different
        // things: `busy` is the previous layer's mixture still on the queue, `own drain`
        // is this layer's dense half plus the hand-off, and the three terms after it are
        // the hand-off's own split — over EVERY dense drain, including the ones the
        // indexer split takes out of this wait, which is why they are labelled apart
        // (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #75").
        let waitBreakdown = String(
            format: "front wait %.1f = busy %.1f + own %.1f; over every dense drain, "
                + "late start %.1f, window %.1f, tail %.1f; mixture drain %.1f = late "
                + "start %.1f, window %.1f, tail %.1f",
            per.frontWait,
            Double(frontBusyNanoseconds) / blockDivisor,
            Double(frontOwnDrainNanoseconds) / blockDivisor,
            Double(frontLateStartNanoseconds) / blockDivisor,
            per.denseDevice,
            Double(frontTailNanoseconds) / blockDivisor,
            Double(mixtureDrainNanoseconds) / blockDivisor,
            Double(mixtureLateStartNanoseconds) / blockDivisor,
            per.mixtureDevice,
            Double(mixtureTailNanoseconds) / blockDivisor
        )
        let union = String(
            format: "device union %.1f of a %.1f wall (idle %.1f, overlap %.1f, %d/%d "
                + "unwindowed)",
            Double(deviceUnionNanoseconds) / blockDivisor,
            per.wall,
            per.wall - Double(deviceUnionNanoseconds) / blockDivisor,
            device - Double(deviceUnionNanoseconds) / blockDivisor,
            frontUnwindowedBuffers,
            mixtureUnwindowedBuffers
        )
        return String(
            format: "block %.1f ms/position over %d position(s) in %d block(s) of %.1f, "
                + "%d layer pass(es): embedding %.2f, dense encode %.2f, indexer wait %.2f, "
                + "front wait %.2f, routing %.2f, expert fill %.2f, mixture encode %.2f, "
                + "device %.2f (dense %.2f, mixture %.2f); host sums to %.0f%% of wall; "
                + "drained front %.1f, mixture %.1f, late start front %.1f, mixture %.1f "
                + "(per position); fill %.1f misses/layer at %.1f GB/s (%.1f GB, %d misses);"
                + " %@; %@",
            per.wall,
            positionCount,
            blocks,
            blocks > 0 ? Double(positionCount) / Double(blocks) : 0,
            layers,
            per.embedding,
            per.denseEncode,
            per.indexerWait,
            per.frontWait,
            per.routing,
            per.expertFill,
            per.mixtureEncode,
            device,
            per.denseDevice,
            per.mixtureDevice,
            share,
            Double(frontDrainNanoseconds) / blockDivisor,
            Double(mixtureDrainNanoseconds) / blockDivisor,
            Double(frontLateStartNanoseconds) / blockDivisor,
            Double(mixtureLateStartNanoseconds) / blockDivisor,
            missesPerFill,
            rate,
            Double(fillBytes) / 1_073_741_824,
            fillMisses,
            waitBreakdown,
            union
        )
    }

    /// Per-position, per-layer cost of each bucket, in milliseconds. `positions`
    /// already counts every measured block's width, so this is `layers * block
    /// width` and dividing by it needs no further factor.
    public func millisecondsPerPositionLayer() -> (
        denseEncode: Double,
        wait: Double,
        mixtureEncode: Double,
        denseDevice: Double,
        mixtureDevice: Double
    ) {
        let divisor = Double(max(1, positions))
        func milliseconds(_ nanoseconds: UInt64) -> Double {
            Double(nanoseconds) / divisor / 1_000_000
        }
        return (
            milliseconds(denseEncodeNanoseconds),
            milliseconds(frontWaitNanoseconds),
            milliseconds(mixtureEncodeNanoseconds),
            milliseconds(denseDeviceNanoseconds),
            milliseconds(mixtureDeviceNanoseconds)
        )
    }
}

/// One block layer pass's clock, end to end, so a bucket that spans two layers can be
/// divided by the layer boundary it actually crossed.
///
/// `DeepSeekV41BlockTiming` bills host intervals, and a block's host intervals do not
/// tile: the wait that opens a layer drains the mixture the PREVIOUS layer committed, so
/// "front wait" as a total is one settle that contains another bucket's device time
/// (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #75"). Summing cannot undo that, because the
/// overlap is per layer and the layers differ (eight of forty split their dense half at
/// the indexer, which changes which settle drains what). This record is one layer pass
/// with its marks and its own buffers' windows attached, so the partition can be taken
/// per layer and then aggregated.
///
/// Every field is an absolute `DispatchTime` reading or a sum of device windows, so two
/// records can be compared without knowing when they started. Zero unless
/// `DeepSeekV41MetalForward.recordsBlockGaps` is on, and off in every production path:
/// it retains a command buffer per layer until `recordDeviceTiming` reads its window.
nonisolated public struct DeepSeekV41BlockGap: Sendable, Equatable {
    public let layer: Int
    /// The block's first position, and its width, so a per-position figure divides by
    /// `count` and a per-layer one does not.
    public let position: Int
    public let count: Int
    /// Host marks, in the order they were taken: the layer's start, the end of the dense
    /// encode, the end of the settle that drains the dense half, the end of the routing
    /// readback, the end of the fill, and the end of the mixture encode.
    public let layerStartNanoseconds: UInt64
    public let denseEncodedNanoseconds: UInt64
    public let frontWaitedNanoseconds: UInt64
    public let routingDoneNanoseconds: UInt64
    public let fillDoneNanoseconds: UInt64
    public let mixtureEncodedNanoseconds: UInt64
    /// The indexer split's drain plus its host readback, taken out of the dense encode
    /// because it is a round trip and not the host's own work.
    public let indexerWaitNanoseconds: UInt64
    /// What this layer pass's fill actually read.
    ///
    /// The mixture's pickup is the price of reading at all (`#50`), so it can only be
    /// read per layer if the bytes that layer read are beside it: `#50` priced a walked
    /// position's hand-off at 0.088-0.117 ms of GPU idle per MB read, and a block reads an
    /// order of magnitude more per layer pass (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1
    /// #76").
    public let fillBytes: Int
    public let fillMisses: Int
    /// The trivial buffers committed immediately before this layer pass's mixture, in
    /// commit order, when `recordsMixtureStartProbe` is on. Their windows are filled in by
    /// `recordDeviceTiming`, the same way the two halves' windows are.
    public var probes: [DeepSeekV41GapProbe] = []
    /// Window of the FIRST dense buffer and of the LAST one. A compressed layer splits
    /// its dense half into two submissions, so the span and the sum differ by whatever
    /// ran in the gap between them.
    public var frontWindowStartNanoseconds: UInt64 = 0
    public var frontWindowEndNanoseconds: UInt64 = 0
    public var frontWindowNanoseconds: UInt64 = 0
    public var frontBufferCount: Int = 0
    /// The same for the mixture half, which the block commits as one buffer per stage in
    /// the split layout and one per layer otherwise.
    public var mixtureWindowStartNanoseconds: UInt64 = 0
    public var mixtureWindowEndNanoseconds: UInt64 = 0
    public var mixtureWindowNanoseconds: UInt64 = 0
    public var mixtureBufferCount: Int = 0

    public init(
        layer: Int,
        position: Int,
        count: Int,
        layerStartNanoseconds: UInt64,
        denseEncodedNanoseconds: UInt64,
        frontWaitedNanoseconds: UInt64,
        routingDoneNanoseconds: UInt64,
        fillDoneNanoseconds: UInt64,
        mixtureEncodedNanoseconds: UInt64,
        indexerWaitNanoseconds: UInt64,
        fillBytes: Int,
        fillMisses: Int,
        probes: [DeepSeekV41GapProbe] = []
    ) {
        self.layer = layer
        self.position = position
        self.count = count
        self.layerStartNanoseconds = layerStartNanoseconds
        self.denseEncodedNanoseconds = denseEncodedNanoseconds
        self.frontWaitedNanoseconds = frontWaitedNanoseconds
        self.routingDoneNanoseconds = routingDoneNanoseconds
        self.fillDoneNanoseconds = fillDoneNanoseconds
        self.mixtureEncodedNanoseconds = mixtureEncodedNanoseconds
        self.indexerWaitNanoseconds = indexerWaitNanoseconds
        self.fillBytes = fillBytes
        self.fillMisses = fillMisses
        self.probes = probes
    }

    /// Host time blocked on this layer's dense half: one settle, which drains the
    /// previous layer's mixture first when that mixture is still on the queue.
    public var frontWaitNanoseconds: UInt64 {
        frontWaitedNanoseconds > denseEncodedNanoseconds
            ? frontWaitedNanoseconds - denseEncodedNanoseconds : 0
    }

    /// The dense half's span on the device, first buffer's start to last buffer's end.
    public var frontSpanNanoseconds: UInt64 {
        frontWindowEndNanoseconds > frontWindowStartNanoseconds
            ? frontWindowEndNanoseconds - frontWindowStartNanoseconds : 0
    }

    /// The mixture half's span on the device.
    public var mixtureSpanNanoseconds: UInt64 {
        mixtureWindowEndNanoseconds > mixtureWindowStartNanoseconds
            ? mixtureWindowEndNanoseconds - mixtureWindowStartNanoseconds : 0
    }

    /// Commit to device start for this layer pass's mixture, in milliseconds: the number
    /// a probe committed in front of it has to be compared against.
    public var mixturePickupMilliseconds: Double {
        Double(mixtureLateStartNanoseconds()) / 1_000_000
    }

    /// The same for each probe, in commit order, so a depth-three arm can say whether the
    /// queue starts the first buffer quickly and the cadence is the problem, or stalls all
    /// of them.
    public var probePickupMilliseconds: [Double] {
        probes.map(\.pickupMilliseconds)
    }

    /// Megabytes this layer pass's fill read, so the pickup behind it can be priced per
    /// byte instead of per layer.
    public var fillMegabytes: Double {
        Double(fillBytes) / 1_048_576
    }

    /// The previous layer's mixture still running when this layer asked for its dense
    /// half: the part of `frontWaitNanoseconds` another bucket already bills.
    ///
    /// `upstream` is the previous record's `mixtureWindowEndNanoseconds`; nil for the
    /// first layer of a block, whose front wait has nothing in front of it in this block.
    public func priorWorkNanoseconds(upstream: UInt64?) -> UInt64 {
        guard let upstream, upstream > denseEncodedNanoseconds else { return 0 }
        return upstream - denseEncodedNanoseconds
    }

    /// The queue's own cost to start the dense half, counted only from the moment
    /// nothing was left running: a late start that is prior work is not a pickup.
    public func pickupNanoseconds(upstream: UInt64?) -> UInt64 {
        let ready = max(denseEncodedNanoseconds, upstream ?? 0)
        guard frontWindowStartNanoseconds > ready else { return 0 }
        return frontWindowStartNanoseconds - ready
    }

    /// Host time after the dense half's last buffer retired, i.e. how long the host took
    /// to notice.
    public func frontTailNanoseconds() -> UInt64 {
        guard frontWaitedNanoseconds > frontWindowEndNanoseconds else { return 0 }
        return frontWaitedNanoseconds - frontWindowEndNanoseconds
    }

    /// Wall time inside `waitUntilCompleted` on the mixture half's last buffer, counted
    /// from the commit because a block does not wait for it: the next layer's settle does.
    public func mixtureLateStartNanoseconds() -> UInt64 {
        guard mixtureWindowStartNanoseconds > mixtureEncodedNanoseconds else { return 0 }
        return mixtureWindowStartNanoseconds - mixtureEncodedNanoseconds
    }

    /// The GPU idle between the dense half retiring (or the mixture being committed, if
    /// later) and the mixture starting. `DeepSeekV41LayerGapSample.idleMilliseconds` is
    /// the same figure for a walked position; this is the block's.
    public func mixtureIdleNanoseconds() -> UInt64 {
        let ready = max(frontWindowEndNanoseconds, mixtureEncodedNanoseconds)
        guard mixtureWindowStartNanoseconds > ready else { return 0 }
        return mixtureWindowStartNanoseconds - ready
    }

    /// The layer's wall, first mark to last commit, so the partition can be checked
    /// against it.
    public var wallNanoseconds: UInt64 {
        mixtureEncodedNanoseconds > layerStartNanoseconds
            ? mixtureEncodedNanoseconds - layerStartNanoseconds : 0
    }
}

/// Where ONE decoded position's forty layers go, in nanoseconds.
///
/// The block path has `DeepSeekV41BlockTiming`; a decode step runs the walk, which
/// commits two buffers per layer and blocks on the host twice (the attention half,
/// then the routing readback). That makes it possible for a token to cost far more
/// than the sum of its kernels, so the split here is the one that says which:
/// host encode, host wait, the expert fill, and each half's own device window.
/// Zero unless `DeepSeekV41MetalForward.recordsWalkTiming` is on.
nonisolated public struct DeepSeekV41WalkTiming: Sendable, Equatable {
    /// Host time encoding the dense half, every layer.
    public var frontEncodeNanoseconds: UInt64 = 0
    /// Host time blocked committing the dense half, which is the routing readback.
    public var frontWaitNanoseconds: UInt64 = 0
    /// Host time blocked filling arena slots from the shards.
    ///
    /// It is placement plus the read, because the arena decides every slot before a byte
    /// moves. A gated arm (`gatesMixtureOnExpertFill`) moves the read behind the commit,
    /// so the two host buckets are still the same two intervals, just ordered the other
    /// way round.
    public var expertFillNanoseconds: UInt64 = 0
    /// Host time blocked on the INDEXER split, which is a second round trip inside the
    /// dense half for the layers that own a compressed index.
    ///
    /// Kept out of `frontEncodeNanoseconds` because it is not encode time: it is another
    /// `waitUntilCompleted`, so a bucket that folded it into the host's own work would
    /// overstate what a batching change could remove.
    public var indexerWaitNanoseconds: UInt64 = 0

    /// The HOST part of the indexer's round trip: the score readback plus the two
    /// selections. It is subtracted from `indexerWaitNanoseconds` at the print so the
    /// GPU drain and the host's own work can be told apart — a device-side selection
    /// could only remove this part.
    public var indexerSelectNanoseconds: UInt64 = 0
    /// Host time encoding the mixture half.
    public var mixtureEncodeNanoseconds: UInt64 = 0
    /// Device time the dense halves occupied, from their own windows.
    public var frontDeviceNanoseconds: UInt64 = 0
    /// The same for the mixture halves.
    public var mixtureDeviceNanoseconds: UInt64 = 0
    /// Wall time blocked inside `waitUntilCompleted` on a dense buffer.
    ///
    /// `frontWaitNanoseconds` is the whole routing round trip: it drains the
    /// PREVIOUS layer's mixture and then this layer's dense half. Splitting the
    /// two waits, and comparing each with the window of the buffer it waited on,
    /// is what separates "the GPU was still working" from "the CPU and the GPU
    /// spent the gap handing the queue back and forth".
    public var frontDrainNanoseconds: UInt64 = 0
    /// The same for a mixture buffer, which is drained by a later layer's commit.
    public var mixtureDrainNanoseconds: UInt64 = 0
    /// How long after the host began waiting a buffer's own device window started,
    /// summed over the dense halves.
    ///
    /// A drain is `late start + device window + tail`. A large late start means the
    /// queue had not begun the buffer when the host asked for it, which is either
    /// prior work still running or the driver deferring the submission; the two
    /// want different fixes, and only the clock separates them.
    public var frontLateStartNanoseconds: UInt64 = 0
    /// The same for the mixture halves.
    public var mixtureLateStartNanoseconds: UInt64 = 0
    /// Committed dense buffers whose device window came back empty. `gpuStartTime`
    /// is documented as valid only after completion, so a non-zero count here means
    /// `frontDeviceNanoseconds` is a floor rather than a measurement.
    public var frontUnwindowedBuffers: Int = 0
    /// The same for the mixture halves.
    public var mixtureUnwindowedBuffers: Int = 0
    /// Layers measured, so a caller divides by layers rather than by tokens.
    public var layers: Int = 0
    /// Positions measured.
    public var positions: Int = 0

    public init() {}

    public var hostNanoseconds: UInt64 {
        frontEncodeNanoseconds + frontWaitNanoseconds + expertFillNanoseconds
            + mixtureEncodeNanoseconds + indexerWaitNanoseconds
    }

    /// Per-position time blocked on the indexer split, in milliseconds.
    public func millisecondsPerPositionIndexerWait() -> Double {
        Double(indexerWaitNanoseconds) / Double(max(1, positions)) / 1_000_000
    }

    public func millisecondsPerPositionIndexerSelect() -> Double {
        Double(indexerSelectNanoseconds) / Double(max(1, positions)) / 1_000_000
    }

    /// Per-position cost of each bucket, in milliseconds.
    public func millisecondsPerPosition() -> (
        frontEncode: Double,
        frontWait: Double,
        expertFill: Double,
        mixtureEncode: Double,
        frontDevice: Double,
        mixtureDevice: Double
    ) {
        let divisor = Double(max(1, positions))
        func milliseconds(_ nanoseconds: UInt64) -> Double {
            Double(nanoseconds) / divisor / 1_000_000
        }
        return (
            milliseconds(frontEncodeNanoseconds),
            milliseconds(frontWaitNanoseconds),
            milliseconds(expertFillNanoseconds),
            milliseconds(mixtureEncodeNanoseconds),
            milliseconds(frontDeviceNanoseconds),
            milliseconds(mixtureDeviceNanoseconds)
        )
    }

    public func describe() -> String {
        let per = millisecondsPerPosition()
        let divisor = Double(max(1, positions)) * 1_000_000
        let missing = frontUnwindowedBuffers + mixtureUnwindowedBuffers
        return String(
            format: "walk %.1f ms/position over %d position(s), %d layer(s): "
                + "front encode %.1f, front wait %.1f, indexer wait %.1f, expert fill %.1f, "
                + "mixture encode %.1f, front device %.1f, mixture device %.1f; "
                + "indexer host %.1f of that wait, "
                + "drained front %.1f, mixture %.1f, late start front %.1f, mixture %.1f"
                + (missing > 0 ? " (%d/%d buffers with no window)" : ""),
            Double(hostNanoseconds) / Double(max(1, positions)) / 1_000_000,
            positions,
            layers,
            per.frontEncode,
            per.frontWait,
            millisecondsPerPositionIndexerWait(),
            per.expertFill,
            per.mixtureEncode,
            per.frontDevice,
            per.mixtureDevice,
            millisecondsPerPositionIndexerSelect(),
            Double(frontDrainNanoseconds) / divisor,
            Double(mixtureDrainNanoseconds) / divisor,
            Double(frontLateStartNanoseconds) / divisor,
            Double(mixtureLateStartNanoseconds) / divisor,
            missing,
            frontUnwindowedBuffers
        )
    }
}

/// One committed walk buffer's place in time, for the question a bucket total cannot
/// answer: WHERE the idle is.
///
/// `DeepSeekV41WalkTiming` says a walked position at the largest image span spends
/// 160.6 ms blocked in `waitUntilCompleted` and that the mixture half's own device window
/// had not started for 129.7 of them, but "the buffer had not started" is a fact about a
/// queue, not a cause:
/// the GPU can be idle because the host had not committed the work yet (the fill), or
/// because the driver had not picked a committed buffer up, or because the queue was
/// still draining the half before it. Those want different fixes, and only the clocks
/// separate them, so each buffer keeps the moment it was committed, the moment the host
/// began waiting on it, and its own device window.
///
/// Off unless `DeepSeekV41MetalForward.recordsWalkTimeline` is on, and capped at
/// `walkTimelineLimit` positions: a thousand walked positions is 80,000 entries.
nonisolated public struct DeepSeekV41WalkTimelineEntry: Sendable, Equatable {
    /// The `commit(stage:)` label, which names the layer and the half.
    public let stage: String
    /// When `commit()` returned, i.e. when the work was handed to the driver.
    public let commitNanoseconds: UInt64
    /// When the host began `waitUntilCompleted` on it. Zero when nothing waited on it.
    public let waitBeginNanoseconds: UInt64
    /// When that wait returned. Only then is the host free to encode the next buffer,
    /// so this is what turns "the GPU was idle" into "the host was blocked".
    public let waitEndNanoseconds: UInt64
    /// The buffer's own device window, zero when Metal reported none.
    public let windowStartNanoseconds: UInt64
    public let windowEndNanoseconds: UInt64

    public init(
        stage: String,
        commitNanoseconds: UInt64,
        waitBeginNanoseconds: UInt64,
        waitEndNanoseconds: UInt64,
        windowStartNanoseconds: UInt64,
        windowEndNanoseconds: UInt64
    ) {
        self.stage = stage
        self.commitNanoseconds = commitNanoseconds
        self.waitBeginNanoseconds = waitBeginNanoseconds
        self.waitEndNanoseconds = waitEndNanoseconds
        self.windowStartNanoseconds = windowStartNanoseconds
        self.windowEndNanoseconds = windowEndNanoseconds
    }

    /// How long the host spent inside this buffer's `waitUntilCompleted`.
    public var waitMilliseconds: Double {
        guard waitEndNanoseconds > waitBeginNanoseconds else { return 0 }
        return Double(waitEndNanoseconds - waitBeginNanoseconds) / 1_000_000
    }

    public var pickupMilliseconds: Double {
        guard windowStartNanoseconds > commitNanoseconds else { return 0 }
        return Double(windowStartNanoseconds - commitNanoseconds) / 1_000_000
    }

    public var windowMilliseconds: Double {
        guard windowEndNanoseconds > windowStartNanoseconds else { return 0 }
        return Double(windowEndNanoseconds - windowStartNanoseconds) / 1_000_000
    }
}

/// One trivial command buffer committed beside a layer's expert half, so the delay a
/// commit waits before the device runs it can be told from the delay a *particular*
/// buffer waits.
///
/// Measurement only (`#50`): `#49` compared a one-dispatch probe against the expert
/// half and found 0.10 ms against 1.57 ms, which localized the stall to the expert
/// buffer rather than the queue. What it could not say is whether the stall is the
/// buffer at all, or the *cadence* of committing one buffer behind another into an
/// empty queue -- so the probe count and what a probe binds are knobs, and `#50`
/// answered no to the cadence, to the work in the buffer, to an arena binding, to a
/// long resource list, and to CPU-dirtied shared memory.
nonisolated public struct DeepSeekV41GapProbe: Sendable, Equatable {
    public let commitNanoseconds: UInt64
    public let windowStartNanoseconds: UInt64
    public let windowEndNanoseconds: UInt64

    public init(
        commitNanoseconds: UInt64,
        windowStartNanoseconds: UInt64,
        windowEndNanoseconds: UInt64
    ) {
        self.commitNanoseconds = commitNanoseconds
        self.windowStartNanoseconds = windowStartNanoseconds
        self.windowEndNanoseconds = windowEndNanoseconds
    }

    public var hasWindow: Bool {
        windowEndNanoseconds > windowStartNanoseconds
    }

    public var windowMilliseconds: Double {
        guard hasWindow else { return 0 }
        return Double(windowEndNanoseconds - windowStartNanoseconds) / 1_000_000
    }

    /// Commit to device start, in the same empty queue the expert half was given.
    public var pickupMilliseconds: Double {
        guard windowStartNanoseconds > commitNanoseconds else { return 0 }
        return Double(windowStartNanoseconds - commitNanoseconds) / 1_000_000
    }
}

/// One walked position's wall time beside the parts its layer records add up to.
///
/// Measurement only (`#50`), and it is the control `#49` never had: a layer record
/// explains a layer, but nothing had checked that forty of them add up to the position
/// they were taken from. Without that, a double count between `hostGapMilliseconds` and
/// `idleMilliseconds` is invisible, and the size of the GPU's genuine idle is an
/// assumption rather than a measurement.
nonisolated public struct DeepSeekV41GapPositionSample: Sendable, Equatable {
    public let position: Int
    public let wallNanoseconds: UInt64
    public let layerCount: Int

    public init(position: Int, wallNanoseconds: UInt64, layerCount: Int) {
        self.position = position
        self.wallNanoseconds = wallNanoseconds
        self.layerCount = layerCount
    }

    public var wallMilliseconds: Double {
        Double(wallNanoseconds) / 1_000_000
    }
}

/// One layer's hand-off from its dense half to its expert half, with what the layer
/// had to read to get there.
///
/// Off unless `DeepSeekV41MetalForward.recordsLayerGaps` is on. `#48` located the
/// walk's only genuine idle at this boundary: 2.1-2.3 ms per layer with the queue
/// empty, while a submission handed to an idle queue starts in a tenth of a
/// millisecond in every shape a probe can hold. A probe beside the walk cannot
/// explain that, because the one thing it cannot reproduce is the layer. This record
/// is one boundary with the layer's own numbers attached, so 40 of them can be
/// correlated with what each layer did rather than averaged into "2.2 ms per layer".
///
/// `idleMilliseconds` is the GPU doing nothing, counted from the later of the dense
/// half's retirement and the expert half's commit: work queued behind the dense half
/// is a queue wait, which is real GPU time and not idle.
nonisolated public struct DeepSeekV41LayerGapSample: Sendable, Equatable {
    public let layer: Int
    public let position: Int
    /// The layer's dense half's own device window. Its end is when the GPU became free
    /// for the expert half; its start is what makes the two halves' device time
    /// separable from the hand-off between them.
    public let frontWindowStartNanoseconds: UInt64
    public let frontWindowEndNanoseconds: UInt64
    /// When the host handed the expert half to the driver.
    public let mixtureCommitNanoseconds: UInt64
    /// The expert half's own device window, zero when Metal reported none.
    public let mixtureWindowStartNanoseconds: UInt64
    public let mixtureWindowEndNanoseconds: UInt64
    /// What the fill pulled off disk for this layer's routed experts.
    public let fillBytes: Int
    public let fillMisses: Int
    public let fillSlotsAllocated: Int
    /// Wall time inside the fill's `pread` batches, and inside the arena's placement.
    public let fillReadSeconds: Double
    public let fillPlacementSeconds: Double
    /// Host time the fill spent inside `placeResident` short of the arena's own
    /// placement: creating the slot buffer, wiring it, and resolving the six tensor refs
    /// and read ranges a missed expert needs (`#67`). The three are recorded apart
    /// because only the last is per MISS:
    ///
    ///   * `fillAllocateSeconds` and `fillWireSeconds` are paid once per slot the arena
    ///     has never held, so they belong to a cold arena and to nothing else;
    ///   * `fillResolveSeconds` is catalog lookups, range construction and binding
    ///     assembly, which every miss pays whether its slot is new or recycled.
    public let fillPrepareSeconds: Double
    public let fillAllocateSeconds: Double
    public let fillWireSeconds: Double
    /// Host time in the routing readback and in encoding the expert half.
    public let routingNanoseconds: UInt64
    public let mixtureEncodeNanoseconds: UInt64
    /// How many experts the router selected.
    public let expertCount: Int
    /// Whether this layer runs the compressed half (compressor and indexer).
    public let compressed: Bool
    /// The one-dispatch buffers committed immediately before the expert half, in
    /// commit order, when `recordsMixtureStartProbe` is on. Their pickups are what
    /// separates "this process will not start work quickly" from "this buffer will not
    /// start quickly", and a second one separates the cadence from the buffer.
    public let probes: [DeepSeekV41GapProbe]

    public init(
        layer: Int,
        position: Int,
        frontWindowStartNanoseconds: UInt64,
        frontWindowEndNanoseconds: UInt64,
        mixtureCommitNanoseconds: UInt64,
        mixtureWindowStartNanoseconds: UInt64,
        mixtureWindowEndNanoseconds: UInt64,
        fillBytes: Int,
        fillMisses: Int,
        fillSlotsAllocated: Int,
        fillReadSeconds: Double,
        fillPlacementSeconds: Double,
        fillPrepareSeconds: Double,
        fillAllocateSeconds: Double,
        fillWireSeconds: Double,
        routingNanoseconds: UInt64,
        mixtureEncodeNanoseconds: UInt64,
        expertCount: Int,
        compressed: Bool,
        probes: [DeepSeekV41GapProbe]
    ) {
        self.layer = layer
        self.position = position
        self.frontWindowStartNanoseconds = frontWindowStartNanoseconds
        self.frontWindowEndNanoseconds = frontWindowEndNanoseconds
        self.mixtureCommitNanoseconds = mixtureCommitNanoseconds
        self.mixtureWindowStartNanoseconds = mixtureWindowStartNanoseconds
        self.mixtureWindowEndNanoseconds = mixtureWindowEndNanoseconds
        self.fillBytes = fillBytes
        self.fillMisses = fillMisses
        self.fillSlotsAllocated = fillSlotsAllocated
        self.fillReadSeconds = fillReadSeconds
        self.fillPlacementSeconds = fillPlacementSeconds
        self.fillPrepareSeconds = fillPrepareSeconds
        self.fillAllocateSeconds = fillAllocateSeconds
        self.fillWireSeconds = fillWireSeconds
        self.routingNanoseconds = routingNanoseconds
        self.mixtureEncodeNanoseconds = mixtureEncodeNanoseconds
        self.expertCount = expertCount
        self.compressed = compressed
        self.probes = probes
    }

    /// The part of `fillPrepareSeconds` that is per miss rather than per new slot.
    public var fillResolveSeconds: Double {
        max(0, fillPrepareSeconds - fillAllocateSeconds - fillWireSeconds)
    }

    /// How long the layer's dense half ran on the device.
    public var frontWindowMilliseconds: Double {
        guard frontWindowEndNanoseconds > frontWindowStartNanoseconds else { return 0 }
        return Double(frontWindowEndNanoseconds - frontWindowStartNanoseconds) / 1_000_000
    }

    /// Whether Metal reported a window for the expert half at all.
    public var hasWindow: Bool {
        mixtureWindowEndNanoseconds > mixtureWindowStartNanoseconds
    }

    /// How long the expert half itself ran on the device.
    public var mixtureWindowMilliseconds: Double {
        guard hasWindow else { return 0 }
        return Double(mixtureWindowEndNanoseconds - mixtureWindowStartNanoseconds) / 1_000_000
    }

    /// The GPU doing nothing between the dense half retiring and the expert half
    /// starting, counted from the later of the two.
    public var idleMilliseconds: Double {
        let ready = max(frontWindowEndNanoseconds, mixtureCommitNanoseconds)
        guard mixtureWindowStartNanoseconds > ready else { return 0 }
        return Double(mixtureWindowStartNanoseconds - ready) / 1_000_000
    }

    /// Commit to device start. This is `#48`'s per-buffer figure, which on this
    /// boundary is the idle above, because the host waits for the dense half before
    /// it can encode the expert half at all.
    public var pickupMilliseconds: Double {
        guard mixtureWindowStartNanoseconds > mixtureCommitNanoseconds else { return 0 }
        return Double(mixtureWindowStartNanoseconds - mixtureCommitNanoseconds) / 1_000_000
    }

    /// How long the host spent between the dense half retiring and committing the
    /// expert half: the routing readback, the fill and the encode.
    public var hostGapMilliseconds: Double {
        guard mixtureCommitNanoseconds > frontWindowEndNanoseconds else { return 0 }
        return Double(mixtureCommitNanoseconds - frontWindowEndNanoseconds) / 1_000_000
    }

    /// The first probe's window, for the common one-probe arm.
    public var probeWindowMilliseconds: Double {
        probes.first?.windowMilliseconds ?? 0
    }

    /// The first probe's own commit-to-start. It reads 0.10 ms in every arm `#50` built
    /// -- one buffer or three, one dispatch or eight, nothing bound or thirty allocations
    /// -- while the expert half committed behind it waits 1.3-1.8 ms, so the stall is
    /// neither the queue's willingness nor anything a command buffer carries.
    public var probePickupMilliseconds: Double {
        probes.first?.pickupMilliseconds ?? 0
    }
}

/// One loaded DeepSeek-V4.1 checkpoint, driven one position at a time.
///
/// `forwardToken` appends exactly one position (the cache holds every position the
/// turn has seen, ring-buffered) and returns the logits the sampler needs;
/// `prefill` walks a prompt through it. Both are synchronous: the caller is
/// already inside the engine's detached turn task, and the only waits are the
/// per-layer routing readback and the final logits readback.
nonisolated public final class DeepSeekV41MetalForward: DeepSeekV41PositionForward, @unchecked Sendable {

    public let config: DeepSeekV41Config
    public let plan: [DeepSeekV41LayerPlan]
    public let shapes: DeepSeekV41TensorShapes
    public let geometry: DeepSeekV41CacheGeometry
    /// Non-empty means the executor will not run. Reported by the load log and by
    /// the launch refusal, so an unwired stage reads as itself rather than as a
    /// generic "not ported".
    public let problems: [String]

    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let pipelines: DeepSeekV41Pipelines
    private let weights: DeepSeekV41DeviceWeights
    private let cache: DeepSeekV41KVCache
    private let workspace: DeepSeekV41Workspace
    private let shardBuffers: [UInt32: MTLBuffer]
    private let vectors: DeepSeekV41VectorBank
    /// Query and latent rails have different widths, so their tables differ.
    private let queryFrequencies: [DeepSeekV41RopeTable: MTLBuffer]
    private let latentFrequencies: [DeepSeekV41RopeTable: MTLBuffer]
    /// Substitutes for the optional kernel inputs, so an absent tensor is a bound
    /// identity value rather than an unbound buffer. Metal leaves an unbound slot
    /// undefined; the kernels test for `nullptr`, which an unbound buffer is not.
    private let zeros: MTLBuffer?
    /// The identity for a multiplicative slot, which is ones rather than zeros.
    private let ones: MTLBuffer?
    /// `attn_sink` absent means "no sink entry", which the kernel spells `-1e30`.
    private let sinkDisabled: MTLBuffer?
    private let mult: Int
    /// `(2 + mult) * mult`: how many logits `hc_*_fn` produces per position.
    private let mixCount: Int
    private let recordElements: Int
    private let swigluLimit: Float
    private let gatherRows: Int
    private let contextLength: Int
    /// Debug opt-out: run an Engram layer with no memory read instead of reading it.
    private let skipEngram: Bool
    /// Where each Engram table stages one position's rows. Indexed by
    /// `layer.engramTable`, which is `config.engramTables` order.
    private let engramSlots: [DeepSeekV41EngramSlot]
    private let engramReaders: [Int: DeepSeekV41EngramReader]
    private let engramLayouts: [Int: DeepSeekV41EngramLayout]
    /// The compressed vocabulary the hashes are drawn from, built at load.
    private let engramTokenMap: DeepSeekV41EngramTokenMap?
    /// Why the map is missing, so the readiness line names a reason.
    private let engramProblem: String?
    /// The token stream ending at the position being run, oldest first. The Engram
    /// hash reads look-backs from it, so the executor keeps it the way the
    /// reference forward does.
    private var tokenHistory: [Int32] = []
    /// One dead flag per history entry. A dead position (an image span) takes no
    /// part in an n-gram and its gate is zero.
    private var deadTokens: [Bool] = []
    private var pendingDead = false
    /// The compressed rows the indexer selected, per position. Value-dependent, so
    /// it is read back from the device after the score kernel and reused by every
    /// layer between two index sources.
    ///
    /// Holds the CURRENT run's positions only (`pruneIndexState`): an entry is
    /// wanted for the position being computed and never afterwards, and a whole
    /// sequence's worth is quadratic in the sequence length.
    private var indexSelectionsByPosition: [Int: [Int]] = [:]
    /// The block mask the candidate-source layer published, per position, for the
    /// layers after it to score inside. Bounded to the current run for the same
    /// reason as the selections, and it matters more: this one is one flag per
    /// compressed row produced so far, so its retention grew with the square of the
    /// sequence length.
    private var indexMasksByPosition: [Int: [Bool]] = [:]
    /// Which block of the compressor scratch each owner fills. Divided from the
    /// plan at load, because the block a layer writes is a property of the layer
    /// rather than of the position being run.
    private let compressorOwnerSlots: [Int: Int]
    /// Fills the arena slots from the shards. Nil means the routed experts are read
    /// through the zero-copy shard mappings, which is correct but pays a page fault
    /// per 16 KB and collapses to ~0.065 GB/s once it interleaves with GPU work.
    private let streamer: DeepSeekV41ExpertStreamer?
    /// Committed command buffers whose results the host has not needed yet. Drained
    /// by `settlePending` at every readback and at the end of a token.
    private var pending: [(buffer: MTLCommandBuffer, stage: String, isMixture: Bool)] = []

    /// Command buffers whose device time `recordDeviceTiming` still has to read, with
    /// the half they belong to (0 dense, 1 mixture, 2 a mixture-start probe) and, when
    /// `recordsBlockGaps` is on, the `blockGaps` record whose window they belong to. A
    /// probe also carries its index within that record's `probes`, because its commit
    /// stamp is the reference its pickup is measured from.
    private var timingBuffers: [
        (buffer: MTLCommandBuffer, bucket: Int, gap: Int?, probe: Int?)
    ] = []
    /// One front-half buffer per stage, filled only while `recordsStageTiming` is on.
    private var stageBuffers: [(stage: String, buffer: MTLCommandBuffer)] = []
    /// Measurement-only scratch the calibration stage dispatches into.
    private var calibrationScratch: MTLBuffer?
    /// A probe-owned shared buffer the host can dirty on demand (`#50`), allocated only by
    /// the probe arm that asks for one.
    private var probeScratch: MTLBuffer?

    /// Diagnostic readback, off in every production path.
    ///
    /// The intermediates a layer derives live in buffers a later stage of the SAME
    /// layer reuses: the feed-forward's coefficient projection overwrites the
    /// attention's logits, and the collapse overwrites the stack. A parity harness
    /// that compares this port with its host reference needs to see what the device
    /// computed and what it computed FROM; without that a disagreement can only be
    /// reported, not attributed to a stage.
    public var parityProbes = DeepSeekV41ParityProbes()

    /// Diagnostic readback, off in every production path: what each index-source
    /// layer's query scored and which compressed rows it took from those scores.
    ///
    /// Which rows a query reads is a top-k over numbers the device computed, so it
    /// has no closed form on the host and cannot be checked from a config. The
    /// selection is also the one piece of per-position state a gather binds from a
    /// HOST value, which makes it the only place a device run can silently read a
    /// different row set than the rule named. Keeping the scores beside the rows is
    /// deliberate: a row list that is not the newest window is only evidence if the
    /// scores say it should not be (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #28" and
    /// "#29", which is the published-checkpoint run this readback exists for).
    public var recordsIndexSelections = false
    public private(set) var indexSelectionRecords: [DeepSeekV41IndexSelectionRecord] = []

    /// Opt-in dump of one layer's indexer inputs, so `Tools/dsv41_goldens.py` can
    /// run the reference's own `Indexer.forward` on what the port actually fed it.
    /// Nil in every production path.
    public var indexerInputRequest: DeepSeekV41IndexerInputRequest?
    public private(set) var indexerInputDump: DeepSeekV41IndexerInputDump?

    /// How many positions' indexer state the executor is holding, as
    /// `(selections, candidate masks)`.
    ///
    /// Both maps are private, and what matters about them is not their contents but
    /// their SIZE: the retention must be the run's width (one entry per position
    /// being computed, so at most `chunkSlots`) rather than the sequence length.
    /// Each candidate mask is one `Bool` per compressed row produced so far, so an
    /// unbounded map is quadratic in the sequence and reached tens of gigabytes at
    /// the checkpoint's 262,144-token cap. This is the assertion surface for that.
    public var retainedIndexPositionCounts: (selections: Int, masks: Int) {
        (indexSelectionsByPosition.count, indexMasksByPosition.count)
    }

    /// Where a block's per-layer time goes, accumulated while `recordsBlockTiming`
    /// is on. Off in every production path.
    ///
    /// The split is deliberately coarse: host time encoding the dense half, host
    /// time blocked on the dense half's wait, and host time encoding the mixture.
    /// Those three want opposite fixes — a per-slot kernel turned into a grid over
    /// positions only helps if encode time is what dominates, and it costs nothing
    /// if the wait is — so the number decides the next change instead of a dispatch
    /// census (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #3").
    public var recordsBlockTiming = false
    public private(set) var blockTiming = DeepSeekV41BlockTiming()

    /// One clock record per block LAYER pass, with the layer's own buffers' windows.
    ///
    /// Off by default and off in every production path. `recordsBlockTiming` bills host
    /// intervals, and in a block those do not tile: a layer's front wait drains the
    /// previous layer's mixture, so a total cannot say which layer is idle and which is
    /// paying for its predecessor. This retains one command buffer per layer until the
    /// block's `recordDeviceTiming` reads its window, which is why it is a separate
    /// switch rather than part of `recordsBlockTiming`.
    public var recordsBlockGaps = false
    public private(set) var blockGaps: [DeepSeekV41BlockGap] = []
    /// How many layer passes to record before it stops. A block is forty; the default
    /// holds one block, so a probe reads a timeline rather than a megabyte of windows.
    public var blockGapLimit = 40
    /// Layer passes recorded so far, so the limit is not re-derived from the array.
    public private(set) var blockGapCount = 0
    /// Mixture drain inside the settle that just finished, so a front wait can be read
    /// as `busy + its own drain` for the ONE settle it measured rather than as a sum over
    /// every settle the layer made (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #75").
    private var lastSettleMixtureDrainNanoseconds: UInt64 = 0

    /// Device time per dense-half stage, in nanoseconds, by stage name.
    ///
    /// Off unless `recordsStageTiming` is on, which changes the LAYOUT rather than
    /// the work: each stage is committed in its own command buffer (submission order
    /// on the queue is unchanged, and Metal tracks the buffers) so every stage
    /// reports its own `gpuStartTime`/`gpuEndTime`. That is the only way to say which
    /// stage holds the dense half's device time, which after the mixture was batched
    /// is the largest single block of a block's cost.
    public var recordsStageTiming = false
    public private(set) var stageTiming: [String: UInt64] = [:]

    /// How each block layer's mixture ran: one submission over the block's expert
    /// union, or one per position because the union did not fit the arena.
    ///
    /// The two layouts differ by 2-4x, so which one ran is not a detail of a
    /// measurement, it is the measurement. Counted always (two integers), because a
    /// batching change that silently fell back to the per-position layout would
    /// otherwise look like a batching change that did not help.
    public private(set) var blockMixtureSubmissions = 0
    public private(set) var perPositionMixtureSubmissions = 0

    // MARK: Diagnostic hooks

    /// Called once a block's embedding is complete, with the GPU idle, when set.
    ///
    /// A repeated prefill that disagrees has to be narrowed before it can be fixed:
    /// a difference already present here cannot come from any layer, and one that is
    /// not cannot come from the embedding. Nil in every production path
    /// (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #30" and "#31").
    public var onBlockEmbedded: ((_ startPosition: Int, _ count: Int) -> Void)?

    /// Called after each layer of a block, once the GPU is idle, when set.
    ///
    /// Diagnostic only, and it costs one wait per layer: the block path's mixture
    /// half is otherwise still in flight at this point. Nil in every production path.
    public var onBlockLayerFinished: ((_ layer: Int, _ startPosition: Int, _ count: Int) -> Void)?

    /// Called after each stage of a block's dense half, with the GPU idle, when set.
    ///
    /// Only the `recordsStageTiming` layout can answer it, because every other layout
    /// encodes a whole half into one command buffer and nothing is complete between
    /// two stages. That layout gives each stage its own buffer, so this waits on it
    /// and hands over: the cost is one wait per stage, which is why it is diagnostic
    /// only. Nil in every production path.
    public var onBlockStageFinished: ((_ layer: Int, _ startPosition: Int, _ stage: String) -> Void)?

    /// Clears the accumulated timing, so a measurement times one prompt rather than
    /// everything the executor has ever run.
    public func resetBlockTiming() {
        blockTiming = DeepSeekV41BlockTiming()
        blockGaps.removeAll(keepingCapacity: true)
        blockGapCount = 0
        timingBuffers.removeAll(keepingCapacity: true)
        stageBuffers.removeAll(keepingCapacity: true)
    }

    /// Captures the DSpark conditioning row as the walk and the block run.
    ///
    /// `main_hidden` is the mean over the hyper-connection copies of the BLOCK INPUT
    /// at each `dspark_target_layer_ids` layer, concatenated in ascending layer
    /// order — `DSparkBlock.forward_embed` projects exactly that (`h.mean(dim=2)`).
    /// The capture point is the whole rule: the block input is what the reference
    /// appends to `main_hiddens` between the Engram write and the layer's own work,
    /// so a capture from the layer's OUTPUT would condition every draft on a state
    /// the target had already moved past.
    ///
    /// Off by default. Three dispatches per position on the published checkpoint
    /// (one per target layer), and nothing reads the buffer until a draft runs.
    public var capturesDraftInput = false

    /// `[ring][target][hidden]`, in the same target order `mainHidden` concatenates.
    /// Indexed by POSITION rather than by block slot: the drafter's ring cache is
    /// seeded from the last `window_size` positions' block inputs, so the capture has
    /// to keep a window's worth of them.
    private var draftInput: MTLBuffer?
    /// `[ring][hidden]`: `main_norm(main_proj(captured row))`, which is the draft
    /// stages' actual input. Wider than the capture in one direction only — the
    /// projection reads all of `draftWidth` and writes `hidden`.
    private var draftMain: MTLBuffer?
    /// Width of one captured row, i.e. `main_proj`'s input dimension.
    private let draftWidth: Int
    /// Ring slots, i.e. `window_size`: how many positions the capture keeps.
    private let draftRingSlots: Int
    /// Positions written into the ring so far. A read of a slot older than the live
    /// window returns nil rather than a row from a previous turn.
    private var draftCapturedThrough = 0
    /// Draft stages the checkpoint publishes, in `mtp.N.*` order. Taken from the
    /// catalog rather than the config, so a checkpoint that publishes the stages
    /// without declaring them still runs them.
    private let draftStages: [Int]
    /// The geometry every draft stage runs under: window-only, base theta, no YaRN.
    private let draftShape: DeepSeekV41AttentionShape?
    /// `[stage][ring][latentWidth]`: the TARGET's latents, seeded from its own
    /// projections. This is what a draft round attends over, and it is the one piece
    /// of draft state that survives between rounds.
    private var draftRing: MTLBuffer?
    /// `[ring][latentWidth]`: one stage's latents before they land in its ring. Shared
    /// by every stage because the copy into the ring is the next dispatch.
    private var draftLatent: MTLBuffer?
    /// Prefix positions the draft rings hold, so a round only projects the positions
    /// it has not seen. Monotonic; `reset()` clears it.
    public private(set) var draftSeededPositions = 0
    /// `[ring + block][latentWidth]`: the key block one draft attention reads. The
    /// reference concatenates the stage's whole live ring with the block's own rows,
    /// and every query reads that one list, so this is contiguous by construction
    /// rather than gathered through a row index.
    private var draftKeys: MTLBuffer?
    /// Rows `draftKeys` holds: a full window plus one block.
    private let draftKeyRows: Int
    /// `[block][hidden]`: the last stage's collapsed stream, which is what the head
    /// normalizes AND what the confidence head reads next to the Markov embedding.
    private var draftCollapsed: MTLBuffer?
    /// `[block][vocab]`: the head's own logits, before any Markov bias.
    private var draftHeadLogits: MTLBuffer?
    /// `[vocab]`: one step's Markov bias.
    private var draftMarkovBias: MTLBuffer?
    /// `[hidden + rank]`: one step's confidence input, the collapse and the Markov
    /// embedding laid end to end.
    private var draftConfidenceInput: MTLBuffer?
    /// `[rank]`: the Markov head's embedding of one token.
    private var draftMarkovEmbedRow: MTLBuffer?
    /// `[1]`: one step's confidence.
    private var draftConfidenceOut: MTLBuffer?
    /// `1 / hcMult` over `hcMult` entries: `hc_pre` with a uniform mix IS the mean
    /// over copies, so the capture is the same kernel the sub-layer uses.
    private var draftMeanMix: MTLBuffer?
    /// Target layers, ascending, and where each one's row goes in the buffer.
    private let draftTargets: [Int]
    private let draftTargetIndex: [Int: Int]

    /// Where a decoded position's time went. Off by default: it reads the clock six
    /// times per layer and retains two command buffers per layer for their device
    /// windows, neither of which a turn should pay for.
    public var recordsWalkTiming = false
    public private(set) var walkTiming = DeepSeekV41WalkTiming()
    /// Every walk buffer committed while `recordsWalkTiming` is on, with the half it
    /// belongs to and — in the `recordsWalkStageTiming` layout — the stage it holds, so
    /// `recordWalkDeviceTiming` can divide the device time by half and by stage.
    private var walkBuffers: [(buffer: MTLCommandBuffer, isMixture: Bool, stage: String?)] = []

    /// Device time per stage of a WALKED position, in nanoseconds, by stage name.
    ///
    /// Off unless `recordsWalkStageTiming` is on, which changes the LAYOUT rather than
    /// the work: every stage of a layer's dense half and of its expert half is
    /// committed in its own command buffer, in the same submission order on the same
    /// queue, so each reports its own `gpuStartTime`/`gpuEndTime`. The block path's
    /// `recordsStageTiming` does the same for a batched prefill; a walked position has
    /// never been attributed at the published widths, and the block's own table is not
    /// a substitute: its three biggest dense stages are GEMV projections whose cost is
    /// the per-position activation traffic a block re-requests once per output row,
    /// while a walk asks for one position's worth (`Benchmarks/PERF_FINDINGS.md`,
    /// "DSV4.1 #60").
    public var recordsWalkStageTiming = false
    public private(set) var walkStageTiming: [String: UInt64] = [:]
    /// Positions the walk stage table was accumulated over, so a caller divides by
    /// positions rather than by layers.
    public private(set) var walkStagePositions = 0

    /// Measurement only: refuses the shared expert's coalesced FP8 forms so a probe can
    /// time the one-thread forms on the same runtime, over the same token stream, with
    /// the same arena. Off in every production path — the shipped choice is
    /// `DeepSeekV41DevicePlan.fp8GemvWantsWideGrid`'s.
    public var disablesFP8FusedRows = false

    /// Measurement only: gives EVERY FP8 block-scaled projection the coalesced form, so
    /// a probe can price that form on a shape the plan rule refuses without changing what
    /// the rule decides. Off in every production path (`Benchmarks/PERF_FINDINGS.md`,
    /// "DSV4.1 #74").
    ///
    /// The rule's `inDim >= 2,048` clause is a lane-per-block argument, and it was
    /// measured on shapes whose `outDim` alone already fills the machine. The indexer's
    /// `attn.indexer.wq_b` is 4,096 rows over 1,280 columns: 4,096 threads is a tenth of
    /// what a prefill reads the dense projections with, so the clause is asked a question
    /// it was never measured on.
    public var forcesFP8WideGrid = false

    /// Measurement only: lets a probe time the FP8 projection's slot form on the same
    /// runtime, over the same token stream, with the same arena.
    ///
    /// Off in every production path, and that default is a RESULT rather than a
    /// conservative choice: at block width eight the slot form costs 2.42x the
    /// per-(token, row) form's dense device time (36.57 against 15.12 ms/position), i.e.
    /// the weight repetition it removes was never what the stage was paying for
    /// (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #73").
    public var enablesFP8SlotGemv = false

    /// Measurement only: the lane width the coalesced FP8 fused forms dispatch at, or 0
    /// for the shipped `gemvLaneWidth`. Two widths reduce in two different tree shapes,
    /// so a probe can separate a form's arithmetic from the graph's own sensitivity to
    /// a rounding-level difference, which no single A/B can.
    public var fp8FusedLaneWidthOverride = 0

    /// Measurement only: the lane width the mHC coefficient projection dispatches at,
    /// or 0 for the shipped `DeepSeekV41DevicePlan.hyperConnectionLaneWidth`. A walk's
    /// 24-threadgroup grid and a block's 192 want different widths, so a probe has to
    /// be able to hold one while varying the other.
    public var hyperConnectionLaneWidthOverride = 0

    /// Measurement only: refuses the mHC projection's four-accumulator form, so a
    /// probe can time the one-chain reduction on the same runtime over the same token
    /// stream. Off in every production path.
    public var disablesHyperConnectionX4 = false

    /// Measurement only: how many times a stage repeats the mHC projection's dispatch
    /// (1 in every production path). Two identical dispatches write the same logits, so
    /// the graph's answer is unchanged and the slope of the stage window IS the
    /// in-situ cost of one dispatch — the number an isolated kernel table cannot give,
    /// because in situ the read competes with everything else a walk streams.
    public var hyperConnectionProjectionRepeats = 1

    /// Measurement only: the same repeats for the mHC split, which is ONE thread per
    /// position running a 20-iteration Sinkhorn. Its slope is what a stage window
    /// spends on that chain rather than on the 2 MB projection beside it.
    public var hyperConnectionSplitRepeats = 1

    /// Measurement only: the lane count the mHC split dispatches at, or 0 for the
    /// shipped `max(1, min(32, slots))`. A walk hands it one thread, so the grid is a
    /// single lane on a single core; this separates "the chain is long" from "one
    /// threadgroup of one lane is a cheap dispatch".
    public var hyperConnectionSplitLanesOverride = 0

    /// Measurement only: the Sinkhorn iterations the split runs, or nil for the
    /// checkpoint's. The schedule is serial, so the cost should scale with this; the
    /// probe uses it to price one iteration of the chain.
    public var hyperConnectionSinkhornIterationsOverride: Int?

    /// Whether a walk commits its expert half BEFORE the arena slots hold the bytes.
    ///
    /// The expert kernels bind arena slots, and the arena decides every one of them at
    /// PLACEMENT (`DeepSeekV41ExpertStreamer.placeResident`), so the half can be encoded
    /// and committed against them while the disk is still filling, gated on a shared
    /// event the read signals. The hope was that the commit's pickup would then be paid
    /// under the fill instead of after it.
    ///
    /// **It is not, and that is measured** (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #65").
    /// At matched read volume the gated arm's wall is the same (63.8 against 63.5
    /// ms/position over the same 1,559 misses and 27.3 GB) and so is
    /// `mixtureLateStartNanoseconds` (11.7 against 11.6), because the GPU's cost from
    /// "the host hands the work over" to "the kernels start" is the same whether the
    /// handover is a commit or an event signal: a gated buffer does not park on its
    /// event, it resumes through the same driver path. Off in every production path, and
    /// left here with its probe because it is the baseline the next deferred-bind idea
    /// has to beat.
    ///
    /// Only the single-buffer layout can gate: `recordsWalkStageTiming` splits the half
    /// into one buffer per stage to TIME them, and a layout that exists to be measured
    /// must not also change what it is measuring.
    public var gatesMixtureOnExpertFill = false

    /// The gate's event and its value. One event with a rising value is enough for a
    /// queue that is in-order, and only the walk's own thread ever touches these.
    private var expertGateEvent: MTLSharedEvent?
    private var expertGateValue: UInt64 = 0

    /// Measurement only: refuses the split's register-resident Sinkhorn, so a probe
    /// can time the device-memory schedule it replaces. Off in every production path.
    public var disablesHyperConnectionSplitRegisters = false

    /// Measurement only: how many times a router stage repeats its BF16 projection
    /// (1 in every production path). The dispatch writes the same logits twice, so the
    /// slope of the stage window IS the projection's in-situ cost — the router is
    /// 384 rows over a 5,120-wide input, the smallest GEMV grid in the graph, and the
    /// top-k scan beside it is one thread.
    public var routerProjectionRepeats = 1

    /// Measurement only: the same repeats for the router's top-k scan.
    public var routerTopKRepeats = 1

    /// Measurement only: refuses the router's lane-parallel top-k, so a probe can
    /// time the one-thread scan it replaces. Off in every production path.
    public var disablesRouterTopKLanes = false

    /// Where a walked position's idle time sits, buffer by buffer. Off by default and
    /// off in every production path: it retains a timeline entry per committed buffer.
    public var recordsWalkTimeline = false
    /// Positions the timeline is kept for. Two is enough to see a steady-state position
    /// and a wrapped cache; a thousand would be 80,000 entries.
    public var walkTimelineLimit = 2
    public private(set) var walkTimeline: [DeepSeekV41WalkTimelineEntry] = []
    /// Positions recorded so far, so the limit is not re-derived from the array.
    public private(set) var walkTimelinePositions = 0
    /// Commit labels and times, keyed by the buffer they were recorded for.
    private var walkTimelineCommits: [
        ObjectIdentifier: (stage: String, commit: UInt64, waitBegin: UInt64, waitEnd: UInt64)
    ] = [:]

    /// One record per layer hand-off, with the layer's own fill numbers attached. Off
    /// by default and off in every production path: it retains a command buffer per
    /// layer until that layer's expert half is drained.
    public var recordsLayerGaps = false
    public private(set) var layerGaps: [DeepSeekV41LayerGapSample] = []
    /// One record per recorded position: its wall time beside the layer records taken
    /// during it, so the parts can be checked against the whole (`#50`).
    public private(set) var layerGapPositions: [DeepSeekV41GapPositionSample] = []
    /// Commits a one-dispatch buffer immediately before each layer's expert half, so a
    /// gap that belongs to the PROCESS can be told from one that belongs to the BUFFER.
    /// Measurement only; it adds two submissions per layer.
    public var recordsMixtureStartProbe = false
    /// How many trivial buffers `recordsMixtureStartProbe` commits back to back. One is
    /// `#49`'s probe; two or more separate the cost of committing a buffer into an empty
    /// queue from the cost of the buffer that follows it (`#50`).
    public var mixtureStartProbeDepth = 1
    /// How many trivial dispatches each probe buffer holds. One is a probe that is
    /// nothing but a submission; several separate "the device will not start" from "the
    /// device will not start a buffer with work in it" (`#50`).
    public var mixtureStartProbeDispatches = 1
    /// What a probe binds besides its own scratch buffer: `0` nothing, `1` the first
    /// resident expert's arena slot, `2` the workspace's gathered rows, `3` as many
    /// distinct shard allocations as fit the slot list. `#50` measured the probes
    /// themselves starting in a tenth of a millisecond while the expert half behind them
    /// waited milliseconds, which leaves the expert buffer's own resource list as the
    /// difference -- so the probe has to be able to grow one.
    public var mixtureStartProbeBinding = 0
    /// Bytes of a probe-owned buffer written by the HOST just before the probe is
    /// committed, for `mixtureStartProbeBinding == 4`. That is the one thing the expert
    /// half's arena slots have that no probe above reproduces: the CPU wrote them.
    public var mixtureStartProbeDirtyBytes = 0

    /// Counts, per stage, how many dispatches a walked position's encoder issues.
    ///
    /// `#65`'s driver sweep priced a trivial dispatch's own WINDOW at ~3.5 us and turned
    /// the "dispatch floor" into the next named lever, but its ~1,080 dispatches/position
    /// is 27 pipeline stages x 40 layers — a stage is not a dispatch. `.routedExperts`
    /// issues one clear plus two per active expert (13 at six), `.sharedExpert` two,
    /// `.router` two (a GEMV and the top-k scan), a norm one per row, and the mHC
    /// coefficient stage two. This counts what `encode` actually issues, so a fusion
    /// candidate can be ranked by the dispatches it would remove rather than by the
    /// stages it names. It only increments an integer; no dispatch does different work.
    public var countsDispatches = false
    /// Dispatches issued for each stage name, accumulated until `resetDispatchCensus`.
    public private(set) var dispatchCensus: [String: Int] = [:]
    /// Positions the census covers, so the table reads as dispatches per POSITION.
    public private(set) var dispatchCensusPositions = 0
    /// Where the next dispatch's count goes.
    private var dispatchCensusStage = ""

    /// Measurement only: extra no-op dispatches per stage (0 in every production path).
    ///
    /// It is how the driver-level ~3.5 us per dispatch behind `#65` is checked IN SITU
    /// rather than assumed: that sweep timed a buffer of trivial dispatches into an
    /// EMPTY queue, while a walk's dispatches share a buffer with real work the GPU is
    /// already saturated by, so an added dispatch may cost nothing at all. Clearing a
    /// 4-float scratch buffer is the cheapest real dispatch the runtime can issue;
    /// repeating it K times per stage and reading the slope of the wall and of the
    /// device window is what says whether removing dispatches is worth a fusion.
    public var injectedDispatchRepeats = 0
    private var dispatchProbeScratch: MTLBuffer?

    /// Reads every page of a layer's fill back on the thread that commits its expert
    /// half. Measurement only (`#49`): it is what separates a gap that is the pread
    /// itself from a gap that is the writeback the pread left on other cores.
    public var touchesFilledRanges: Bool {
        get { streamer?.touchesFilledRanges ?? false }
        set { streamer?.touchesFilledRanges = newValue }
    }
    /// Host-side fields for a layer whose expert half has been committed but not yet
    /// drained. Keyed by the expert half's buffer, because that is the buffer whose
    /// completion closes the record.
    private var pendingLayerGaps: [
        ObjectIdentifier: PendingLayerGap
    ] = [:]

    /// When the most recent `commit()` handed its buffer to the driver. Recorded only
    /// while `recordsLayerGaps` is on, so a turn reads no extra clock.
    private var lastCommitNanoseconds: UInt64 = 0

    /// One snapshot of the expert streamer's own counters, so a layer's fill is
    /// measured as a delta rather than as a running total.
    private func streamerCounters()
        -> (bytes: Int, misses: Int, slots: Int, reading: Double, placing: Double,
            preparing: Double, allocating: Double, wiring: Double) {
        guard let streamer else { return (0, 0, 0, 0, 0, 0, 0, 0) }
        let timing = streamer.timing
        let placement = streamer.placementTiming
        return (
            streamer.bytesRead,
            streamer.expertsLoaded,
            timing.slotsAllocated,
            timing.reading,
            placement.seconds,
            streamer.prepareTiming.seconds,
            timing.allocating,
            timing.wiring
        )
    }

    /// The half of a layer record that is known before the GPU has run it.
    private struct PendingLayerGap {
        let layer: Int
        let position: Int
        let frontWindowStartNanoseconds: UInt64
        let frontWindowEndNanoseconds: UInt64
        let commitNanoseconds: UInt64
        let fillBytes: Int
        let fillMisses: Int
        let fillSlotsAllocated: Int
        let fillReadSeconds: Double
        let fillPlacementSeconds: Double
        let fillPrepareSeconds: Double
        let fillAllocateSeconds: Double
        let fillWireSeconds: Double
        let routingNanoseconds: UInt64
        let mixtureEncodeNanoseconds: UInt64
        let expertCount: Int
        let compressed: Bool
        /// Held only so their windows can be read once the queue has run them.
        let probes: [(buffer: MTLCommandBuffer, commitNanoseconds: UInt64)]
    }

    /// Clears the walk accumulation.
    public func resetWalkTiming() {
        walkTiming = DeepSeekV41WalkTiming()
        walkBuffers.removeAll(keepingCapacity: true)
        walkStageTiming.removeAll(keepingCapacity: true)
        walkStagePositions = 0
        walkTimeline.removeAll(keepingCapacity: true)
        walkTimelinePositions = 0
        walkTimelineCommits.removeAll(keepingCapacity: true)
        layerGaps.removeAll(keepingCapacity: true)
        layerGapPositions.removeAll(keepingCapacity: true)
        pendingLayerGaps.removeAll(keepingCapacity: true)
    }

    /// Clears the dispatch census (`countsDispatches`).
    public func resetDispatchCensus() {
        dispatchCensus.removeAll(keepingCapacity: true)
        dispatchCensusPositions = 0
        dispatchCensusStage = ""
    }

    /// The walk's per-stage device time, biggest first, as milliseconds per position
    /// and share of the whole measured half.
    ///
    /// A table rather than a `describe()` line because the interesting shape is the
    /// ranking: a stage that holds 20% of a decoded position is the next kernel to
    /// attack and one that holds 1% is not, and neither is visible in a sum.
    public func walkStageTable()
        -> [(stage: String, millisecondsPerPosition: Double, share: Double)] {
        let divisor = Double(max(1, walkStagePositions))
        let total = walkStageTiming.values.reduce(0, +)
        return walkStageTiming.map { entry in
            (
                stage: entry.key,
                millisecondsPerPosition: Double(entry.value) / divisor / 1_000_000,
                share: total > 0 ? Double(entry.value) / Double(total) : 0
            )
        }
        .sorted { $0.millisecondsPerPosition > $1.millisecondsPerPosition }
    }

    /// Clears the per-stage accumulation.
    public func resetStageTiming() {
        stageTiming.removeAll(keepingCapacity: true)
    }

    public init(runtime: DeepSeekV41Runtime, shardBuffers: [UInt32: MTLBuffer]) {
        self.config = runtime.config
        self.plan = runtime.plan
        self.shapes = DeepSeekV41TensorShapes(config: runtime.config)
        self.geometry = runtime.cache.layout.geometry
        self.device = runtime.device
        self.commandQueue = runtime.commandQueue
        self.pipelines = runtime.pipelines
        self.weights = runtime.weights
        self.cache = runtime.cache
        self.workspace = runtime.workspace
        self.shardBuffers = shardBuffers
        self.mult = max(1, runtime.config.hcMult)
        self.mixCount = (2 + self.mult) * self.mult
        self.recordElements = max(
            1,
            runtime.cache.layout.geometry.recordBytes
                / max(1, runtime.cache.layout.geometry.precision.valueBytesPerElement)
        )
        self.swigluLimit = runtime.config.swigluLimit ?? 0
        self.gatherRows = runtime.workspace.gatherRows
        self.compressorOwnerSlots = DeepSeekV41CacheAddressing.compressorOwnerSlots(
            plan: runtime.plan
        )
        self.contextLength = runtime.contextLength
        self.skipEngram = runtime.allowEngramSkip
        self.streamer = runtime.expertStreamer
        self.engramSlots = runtime.workspace.engramSlots
        self.engramReaders = runtime.weights.engramReaders
        self.engramLayouts = runtime.weights.engramLayouts
        self.engramTokenMap = runtime.engramTokenMap
        self.engramProblem = runtime.engramProblem

        // The drafter's conditioning row: one capture buffer per position slot, wide
        // enough for every target layer's mean laid end to end.
        let targets = runtime.config.dsparkTargetLayerIDs.sorted()
        self.draftTargets = targets
        self.draftWidth = max(0, targets.count * runtime.config.hiddenSize)
        self.draftRingSlots = max(1, runtime.config.windowSize)
        self.draftKeyRows = self.draftRingSlots + max(1, runtime.config.dsparkBlockSize)
        self.draftStages = Set(
            runtime.catalog.slots
                .filter { $0.scope == .draft && $0.role == .attnNorm }
                .compactMap(\.layer)
        ).sorted()
        self.draftShape = self.draftStages.isEmpty
            ? nil
            : DeepSeekV41AttentionShape.draftShape(config: runtime.config)
        var indices: [Int: Int] = [:]
        for (position, layer) in targets.enumerated() { indices[layer] = position }
        self.draftTargetIndex = indices
        if let first = targets.first, first >= 0, runtime.config.hiddenSize > 0 {
            let width = targets.count * runtime.config.hiddenSize
            let capacity = self.draftRingSlots * width
            self.draftInput = runtime.device.makeBuffer(
                length: max(16, capacity * MemoryLayout<Float>.stride),
                options: .storageModeShared
            )
            self.draftMain = runtime.device.makeBuffer(
                length: max(
                    16,
                    self.draftRingSlots * runtime.config.hiddenSize
                        * MemoryLayout<Float>.stride
                ),
                options: .storageModeShared
            )
            // The rings only exist when there is something to seed them from and a
            // stage to read them, and every slot is `window` rows of the record.
            let latentWidth = runtime.config.cacheRecordWidth
            if !self.draftStages.isEmpty, latentWidth > 0 {
                self.draftRing = runtime.device.makeBuffer(
                    length: max(
                        16,
                        self.draftStages.count * self.draftRingSlots * latentWidth
                            * MemoryLayout<Float>.stride
                    ),
                    options: .storageModeShared
                )
                self.draftLatent = runtime.device.makeBuffer(
                    length: max(
                        16,
                        self.draftRingSlots * latentWidth * MemoryLayout<Float>.stride
                    ),
                    options: .storageModeShared
                )
                self.draftKeys = runtime.device.makeBuffer(
                    length: max(
                        16,
                        (self.draftRingSlots + max(1, runtime.config.dsparkBlockSize))
                            * latentWidth * MemoryLayout<Float>.stride
                    ),
                    options: .storageModeShared
                )
                // The head's buffers exist only where a head does: the last stage's
                // `norm`, the Markov pair and the confidence projection.
                let block = max(1, runtime.config.dsparkBlockSize)
                let hidden = runtime.config.hiddenSize
                let last = self.draftStages.last ?? 0
                let rank = runtime.weights
                    .tensor(.draftMarkovEmbed, scope: .draft, layer: last)?.columns ?? 0
                if rank > 0, runtime.config.vocabSize > 0 {
                    let floatBytes = MemoryLayout<Float>.stride
                    self.draftCollapsed = runtime.device.makeBuffer(
                        length: max(16, block * hidden * floatBytes),
                        options: .storageModeShared
                    )
                    self.draftHeadLogits = runtime.device.makeBuffer(
                        length: max(16, block * runtime.config.vocabSize * floatBytes),
                        options: .storageModeShared
                    )
                    self.draftMarkovBias = runtime.device.makeBuffer(
                        length: max(16, runtime.config.vocabSize * floatBytes),
                        options: .storageModeShared
                    )
                    self.draftMarkovEmbedRow = runtime.device.makeBuffer(
                        length: max(16, rank * floatBytes),
                        options: .storageModeShared
                    )
                    self.draftConfidenceInput = runtime.device.makeBuffer(
                        length: max(16, (hidden + rank) * floatBytes),
                        options: .storageModeShared
                    )
                    self.draftConfidenceOut = runtime.device.makeBuffer(
                        length: max(16, floatBytes),
                        options: .storageModeShared
                    )
                }
            }
            self.draftMeanMix = runtime.device.makeBuffer(
                length: max(16, self.mult * MemoryLayout<Float>.stride),
                options: .storageModeShared
            )
            if let mix = self.draftMeanMix {
                let pointer = mix.contents().assumingMemoryBound(to: Float.self)
                let share = 1 / Float(self.mult)
                for copy in 0..<self.mult { pointer[copy] = share }
            }
        }

        var problems = DeepSeekV41DevicePlan.problems(
            config: runtime.config,
            plan: runtime.plan
        )
        // An Engram layer needs four pieces before it can serve a position: the
        // table file (a reader), the bucket arithmetic (a layout), the compressed
        // vocabulary (the token map) and the `wkv` projection. Each missing piece
        // is named, because the failure mode of guessing is text that reads fine.
        for layer in runtime.plan where layer.engramTable != nil && !runtime.allowEngramSkip {
            let table = layer.engramTable ?? -1
            guard table >= 0, table < runtime.workspace.engramSlots.count else {
                problems.append(
                    "layers.\(layer.index): Engram table index \(table) is outside "
                        + "the \(runtime.workspace.engramSlots.count) tables the plan carries"
                )
                continue
            }
            let slot = runtime.workspace.engramSlots[table]
            if runtime.engramTokenMap == nil {
                problems.append(
                    "layers.\(layer.index): "
                        + (runtime.engramProblem ?? "the Engram token map is unavailable")
                )
            }
            if runtime.weights.engramReaders[layer.index] == nil {
                problems.append(
                    runtime.weights.engramReaderProblems[layer.index]
                        ?? "layers.\(layer.index): the Engram table file could not be opened, "
                        + "so its rows cannot be read"
                )
            }
            if runtime.weights.engramLayouts[layer.index] == nil {
                problems.append(
                    "layers.\(layer.index): the Engram bucket layout could not be resolved"
                )
            }
            if slot.flatWidth % 32 != 0 {
                problems.append(
                    "layers.\(layer.index): the Engram rows flatten to \(slot.flatWidth) values, "
                        + "which is not the multiple of 32 the block-scaled projections read"
                )
            }
            if let wkv = runtime.weights.tensor(.engramWkv, layer: layer.index) {
                let expectedRows = runtime.config.hiddenSize * (max(1, runtime.config.hcMult) + 1)
                if wkv.rows != expectedRows || wkv.columns != slot.flatWidth {
                    problems.append(
                        "layers.\(layer.index): engram.wkv is \(wkv.rows)x\(wkv.columns), "
                            + "but the gate needs \(expectedRows)x\(slot.flatWidth) "
                            + "((hc_mult + 1) * hidden by columns * head_dim)"
                    )
                }
            }
        }
        if runtime.cachePrecision != .fp16 {
            problems.append(
                "the cache is allocated at \(runtime.cachePrecision.rawValue), but the store/gather "
                    + "kernels are the FP16 pair"
            )
        }
        if runtime.workspace.gatherRows < DeepSeekV41DevicePlan.gatherRowBudget(config: runtime.config) {
            problems.append(
                "the workspace holds \(runtime.workspace.gatherRows) gathered rows for a "
                    + "\(DeepSeekV41DevicePlan.gatherRowBudget(config: runtime.config))-row budget"
            )
        }

        // RoPE tables: the query and latent rails rotate over different widths,
        // so each gets its own table per rail the plan uses.
        var queries: [DeepSeekV41RopeTable: MTLBuffer] = [:]
        var latents: [DeepSeekV41RopeTable: MTLBuffer] = [:]
        var seen = Set<DeepSeekV41RopeTable>()
        for layer in runtime.plan where !seen.contains(layer.ropeTable) {
            seen.insert(layer.ropeTable)
            let shape = DeepSeekV41AttentionShape.make(config: runtime.config, layer: layer)
            func buffer(_ values: [Float]) -> MTLBuffer? {
                guard !values.isEmpty else { return nil }
                return values.withUnsafeBytes { raw in
                    runtime.device.makeBuffer(
                        bytes: raw.baseAddress!,
                        length: raw.count,
                        options: .storageModeShared
                    )
                }
            }
            if let query = buffer(
                DeepSeekV41RoPE.queryFrequencies(for: shape)
            ) {
                queries[layer.ropeTable] = query
            }
            if let latent = buffer(
                DeepSeekV41RoPE.latentFrequencies(for: shape)
            ) {
                latents[layer.ropeTable] = latent
            }
        }
        self.queryFrequencies = queries
        self.latentFrequencies = latents

        // Identity buffers for the optional kernel slots, sized for every place one
        // is substituted: router bias (one per expert), the engram per-copy weights
        // (one per copy and dimension), and the attention sink (one per head).
        let zeroCount = max(
            16,
            max(
                max(runtime.config.numRoutedExperts, runtime.config.hiddenSize),
                max(max(1, runtime.config.hcMult), runtime.config.numAttentionHeads)
            )
        )
        func fill(_ value: Float, count: Int) -> MTLBuffer? {
            let values = [Float](repeating: value, count: max(1, count))
            return values.withUnsafeBytes { raw in
                runtime.device.makeBuffer(
                    bytes: raw.baseAddress!,
                    length: raw.count,
                    options: .storageModeShared
                )
            }
        }
        self.zeros = fill(0, count: zeroCount)
        self.ones = fill(1, count: max(1, runtime.config.hcMult))
        self.sinkDisabled = fill(-1e30, count: max(1, runtime.config.numAttentionHeads))

        // The per-layer scalars and gains, resolved once.
        let bank = DeepSeekV41VectorBank(device: runtime.device, buffers: shardBuffers)
        let catalog = runtime.catalog
        func store(
            _ role: DeepSeekV41TensorRole,
            _ layer: Int?,
            scope: DeepSeekV41TensorScope = .backbone,
            resizeTo count: Int? = nil
        ) {
            // `hc_*_scale` and the quantized companions classify with `isScale`
            // set, so the plain lookup misses them. Try the scale slot too; a
            // scalar that exists but cannot be decoded is reported rather than
            // silently replaced by its identity value.
            let ref = catalog.tensor(role, scope: scope, layer: layer)
                ?? catalog.tensor(role, scope: scope, layer: layer, scale: true)
            guard let ref else { return }
            if !bank.store(role, scope: scope, layer: layer, ref: ref, resizeTo: count) {
                problems.append(
                    "\(role.rawValue)\(layer.map { " layer \($0)" } ?? "") could not be decoded"
                )
            }
        }
        store(.finalNorm, nil)
        for layer in runtime.plan {
            let l = layer.index
            store(.attnNorm, l)
            store(.ffnNorm, l)
            store(.attnWqANorm, l)
            store(.attnKvNorm, l)
            store(.attnSink, l)
            store(.compressorNorm, l)
            store(.indexerKNorm, l)
            store(.routerBias, l)
            // The projection itself is read from the shard bytes by
            // `encodeHyperConnectionCoefficients` (it is FP32, which the quantized
            // GEMV kernels do not cover), so only the two small companions are
            // staged here. `hc_*_scale` keeps all three values: they scale the
            // pre, post and comb sections, not the copies.
            store(.hcAttnScale, l)
            store(.hcAttnBase, l)
            store(.hcFfnScale, l)
            store(.hcFfnBase, l)
            // `q_weight` and `k_weight` are ones-initialized per-copy parameters
            // that only ever appear multiplied together (`Engram.forward`), so they
            // are resolved to one FP32 vector instead of being read per token.
            if layer.engramTable != nil && !runtime.allowEngramSkip {
                let width = max(1, runtime.config.hcMult) * runtime.config.hiddenSize
                store(.engramQuery, l, resizeTo: width)
                store(.engramKey, l, resizeTo: width)
            }
        }
        // The DSpark stages are full blocks in their own namespace: `mtp.N.attn_norm`
        // is a different tensor from `layers.N.attn_norm`, and a bank keyed only by
        // role and layer would hand a draft stage the backbone's gain. Only stage 0
        // carries `main_norm` and only the last carries the output `norm`, so both
        // are asked for on every stage and the absent ones no-op.
        for stage in self.draftStages {
            store(.attnNorm, stage, scope: .draft)
            store(.ffnNorm, stage, scope: .draft)
            store(.attnWqANorm, stage, scope: .draft)
            store(.attnKvNorm, stage, scope: .draft)
            store(.attnSink, stage, scope: .draft)
            store(.routerBias, stage, scope: .draft)
            store(.hcAttnScale, stage, scope: .draft)
            store(.hcAttnBase, stage, scope: .draft)
            store(.hcFfnScale, stage, scope: .draft)
            store(.hcFfnBase, stage, scope: .draft)
            store(.draftMainNorm, stage, scope: .draft)
            store(.draftNorm, stage, scope: .draft)
        }
        self.vectors = bank

        // The embedding and the head are model-level, so their absence is a
        // different failure from a per-layer one.
        if let embed = weights.tensor(.tokenEmbedding) {
            let scale = weights.scaleTensor(.tokenEmbedding)
            if DeepSeekV41DevicePlan.embeddingKernel(tensor: embed, scale: scale) == nil {
                problems.append(
                    "embed.weight has dtype '\(embed.dtype)', which has no device lookup kernel"
                )
            }
        }
        if weights.tensor(.lmHead) == nil && !runtime.config.tieWordEmbeddings {
            problems.append("head.weight is missing and the embedding is not tied")
        }
        self.problems = problems
    }

    public var isRunnable: Bool { problems.isEmpty }

    /// Positions the cache was provisioned for. The turn loop sizes its token cap
    /// from this so the last position cannot land past the cache.
    public var positionLimit: Int { contextLength }

    /// One-line readiness report for the load log.
    public func describe() -> String {
        var lines = [
            "device forward: \(isRunnable ? "ready" : "not runnable") at "
                + "\(DeepSeekV41DevicePlan.gatherRowBudget(config: config)) gathered rows/position"
        ]
        if skipEngram {
            let skipped = plan.filter { $0.engramTable != nil }.map(\.index)
            if !skipped.isEmpty {
                lines.append(
                    "  ENGRAM SKIPPED on layers \(skipped.map(String.init).joined(separator: ", ")): "
                        + "they run with no memory read at all (\(DeepSeekV41Runtime.engramOffDefaultKey))"
                )
            }
        } else {
            let served = plan.filter { $0.engramTable != nil }
            if !served.isEmpty {
                let rows = served.map { layer -> String in
                    let table = layer.engramTable ?? -1
                    let columns = table >= 0 && table < engramSlots.count
                        ? engramSlots[table].columns : 0
                    return "\(layer.index):\(columns)"
                }
                lines.append(
                    "  ENGRAM rows/position on layers " + rows.joined(separator: ", ")
                )
            }
        }
        lines.append(contentsOf: problems.map { "  \($0)" })
        return lines.joined(separator: "\n")
    }

    /// Drops the sequence so the next `forwardToken` starts at position 0.
    ///
    /// The token history goes with the cache: an n-gram must never span the seam
    /// between two prompts. A resumed turn skips this, which is why `resume` checks
    /// that the history it keeps really is the prompt's.
    public func reset() {
        cache.reset()
        indexSelectionsByPosition.removeAll(keepingCapacity: true)
        indexMasksByPosition.removeAll(keepingCapacity: true)
        indexSelectionRecords.removeAll(keepingCapacity: true)
        // The REQUEST survives a reset: it is the caller's declaration of what to
        // capture, and the harness sets it once before prefilling.
        indexerInputDump = nil
        tokenHistory.removeAll(keepingCapacity: true)
        deadTokens.removeAll(keepingCapacity: true)
        pendingDead = false
        // The captured rows describe positions the cache no longer holds, so they are
        // stale in exactly the way a ring read cannot detect on its own. The seeded
        // rings are stale with them: they are projections of those rows.
        draftCapturedThrough = 0
        draftSeededPositions = 0
    }

    /// Positions the cache already holds.
    public var storedPositions: Int { cache.storedPositions }

    // MARK: Diagnostic probes

    /// One digest per position slot for each replicated buffer.
    ///
    /// Diagnostic only. A block-level difference has to name the POSITION it started
    /// at before it can name a stage, and only the buffers that carry one copy per
    /// position can answer that; the ones allocated a single copy (the pooled row, the
    /// compressor block, the Engram staging) are shared by the whole block, which is
    /// what `engramDigests` covers. A digest is FNV-1a over a slot's bytes, so two runs
    /// compare equal only when every value in that slot is bit-identical.
    public func slotDigests(names: Set<String>? = nil) -> [String: [UInt64]] {
        let replicated: [(String, MTLBuffer)] = [
            ("hidden", workspace.hidden),
            ("normed", workspace.normed),
            ("query", workspace.query),
            ("latent", workspace.latent),
            ("attentionOut", workspace.attentionOut),
            ("output", workspace.output),
            ("routerLogits", workspace.routerLogits),
            ("expertWeights", workspace.expertWeights),
            ("indexQuery", workspace.indexQuery),
            ("indexWeights", workspace.indexWeights),
            ("reduced", workspace.reduced),
            ("moeOut", workspace.moeOut),
            ("streams", workspace.streams),
            ("hcLogits", workspace.hcLogits),
            ("hcMix", workspace.hcMix),
            ("hcAttentionPre", workspace.hcAttentionPre),
            ("hcAttentionPost", workspace.hcAttentionPost),
            ("hcAttentionComb", workspace.hcAttentionComb),
            ("hcFFNPre", workspace.hcFFNPre),
            ("hcFFNPost", workspace.hcFFNPost),
            ("hcFFNComb", workspace.hcFFNComb),
            ("hcResidual", workspace.hcResidual),
            ("engramKV", workspace.engramKV),
            ("engramGates", workspace.engramGates),
            ("tokenIDs", workspace.tokenIDs)
        ]
        let slotCount = max(1, workspace.slots)
        var out: [String: [UInt64]] = [:]
        for (name, buffer) in replicated {
            if let names, !names.contains(name) { continue }
            let perSlot = buffer.length / slotCount
            guard perSlot > 0 else { continue }
            var digests: [UInt64] = []
            digests.reserveCapacity(slotCount)
            for slot in 0..<slotCount {
                digests.append(
                    digest(buffer, offset: slot * perSlot, length: perSlot)
                )
            }
            out[name] = digests
        }
        return out
    }

    /// One digest per position slot for each Engram table's staging blocks.
    ///
    /// The raw block is what the HOST pread wrote and the value block is what the
    /// dequant kernel made of it, so the pair separates "the rows were different" from
    /// "the same rows were decoded differently". Neither is visible to `slotDigests`,
    /// which only sees buffers replicated per position as a whole. Diagnostic only.
    public func engramDigests() -> [String: [UInt64]] {
        var out: [String: [UInt64]] = [:]
        for staging in workspace.engramSlots where staging.positionSlots > 0 {
            var raw: [UInt64] = []
            var values: [UInt64] = []
            raw.reserveCapacity(staging.positionSlots)
            values.reserveCapacity(staging.positionSlots)
            for slot in 0..<staging.positionSlots {
                raw.append(digest(
                    workspace.engramRaw,
                    offset: staging.rawBytes(atPositionSlot: slot),
                    length: staging.rawByteCount
                ))
                values.append(digest(
                    workspace.engramValues,
                    offset: staging.valueBytes(atPositionSlot: slot),
                    length: staging.valueCount * MemoryLayout<Float>.stride
                ))
            }
            out["engramRaw[\(staging.table)]"] = raw
            out["engramValues[\(staging.table)]"] = values
        }
        return out
    }

    private func digest(_ buffer: MTLBuffer, offset: Int, length: Int) -> UInt64 {
        guard length > 0, offset >= 0, offset + length <= buffer.length else { return 0 }
        var hash: UInt64 = 0xcbf29ce484222325
        let bytes = UnsafeRawBufferPointer(
            start: buffer.contents().advanced(by: offset), count: length
        )
        for byte in bytes { hash = (hash ^ UInt64(byte)) &* 0x100000001b3 }
        return hash
    }

    /// How much of `promptTokenIds` this cache can skip.
    ///
    /// The count arithmetic is `reusablePrefix`'s; what the count cannot say is
    /// whether the resident positions are these tokens. The pin that proposed the
    /// length belongs to the app, not to this cache: another model's turn, or an
    /// older turn of this one, can leave a pin whose length happens to fit a sequence
    /// this cache never saw. So the history is compared, and a mismatch is a full
    /// prefill rather than a wrong one.
    public func reusablePrefix(proposedPrefix: Int, promptTokenIds: [Int]) -> Int {
        let stored = cache.storedPositions
        guard deadTokens.count == stored else { return 0 }
        return DeepSeekV41CacheAddressing.reusablePrefix(
            proposed: proposedPrefix,
            storedPositions: stored,
            promptTokenIds: promptTokenIds,
            residentTokens: tokenHistory
        )
    }

    /// Keeps the resident sequence so the next `forwardToken` may continue it.
    ///
    /// Nothing is cleared: the window ring, the compressed rows, every owner's
    /// half-filled compressor group and the token stream the Engram layers hash are
    /// all addressed by position, so they describe exactly the sequence that produced
    /// them. What this does is refuse to pretend: if the resident history is not this
    /// prompt's tokens, continuing would mix two conversations inside an n-gram, and
    /// an idle cache has nothing to continue from.
    public func resume(prefixTokenIds: [Int]) throws {
        let stored = cache.storedPositions
        guard prefixTokenIds.count == stored else {
            throw DeepSeekV41EngineError.outOfOrderPosition(prefixTokenIds.count, stored)
        }
        guard tokenHistory.count == stored, deadTokens.count == stored else {
            throw DeepSeekV41EngineError.prefixStateMismatch(
                position: min(tokenHistory.count, stored)
            )
        }
        for (position, token) in prefixTokenIds.enumerated() {
            guard tokenHistory[position] == Int32(truncatingIfNeeded: token) else {
                throw DeepSeekV41EngineError.prefixStateMismatch(position: position)
            }
        }
        // A dead marker the last turn left pending belongs to that turn.
        pendingDead = false
    }

    /// Marks the next position as taking no part in an n-gram, so an Engram lookup
    /// cannot span it and contributes nothing there. An image span is the caller
    /// that needs this.
    public func markNextTokenDead() {
        pendingDead = true
    }

    /// Runs a prompt and returns the logits after the last position.
    public func prefill(tokens: [Int]) throws -> [Float] {
        var logits: [Float] = []
        for (offset, token) in tokens.enumerated() {
            logits = try forwardToken(token, position: offset)
        }
        return logits
    }

    /// Runs `tokens` as blocks, appending them to whatever the cache already holds.
    ///
    /// The tokens are run in blocks of `workspace.slots` positions, each block as one
    /// pass: the dense stages dispatch over every position at once (the kernels read
    /// the token from `thread_position_in_grid.y`), and the stages that cannot —
    /// the cache write, the attention that reads it, the routed mixture, whose
    /// experts are streamed into an arena that holds a handful — run per position
    /// inside the same command buffer. The mix of the two is the block's contract:
    /// it must return exactly what the walk returns, which
    /// `DeepSeekV41DeviceGraphParityTests` checks against the host reference.
    ///
    /// The block starts at the cache's own position, so a chunk continues a sequence
    /// rather than only opening one. That is the shape a speculative verify needs:
    /// the drafted run is appended in one pass, and the position decides everything
    /// the block would otherwise have to be told — the ring slot, the compressor's
    /// group slot (`position % compressRatio`, filled by the positions that ran
    /// before this call) and whether the group completes here. A fresh cache starts
    /// the block at 0, which is the shape the reference's own prompt prefill takes.
    public func prefillChunk(_ tokens: [Int]) throws -> DeepSeekV41ChunkLogits {
        try prefillChunk(tokens, embeddings: [:], capturingLogitsAt: [])
    }

    /// The same pass, reporting positions as each block lands.
    ///
    /// A block is one command buffer that drains every layer, so the host has nothing
    /// finer to report: this fires once per `runBlock`, with the number of positions
    /// the cache holds afterwards. That is the granularity that makes a prompt longer
    /// than one block visible in the composer while it runs, and it is also what a
    /// prefill measurement reads its columns off.
    public func prefillChunk(
        _ tokens: [Int],
        onProgress: (Int) -> Void
    ) throws -> DeepSeekV41ChunkLogits {
        try prefillChunk(
            tokens, embeddings: [:], capturingLogitsAt: [], onProgress: onProgress
        )
    }

    /// The chunk form with an image span in it: a supplied residual row replaces the
    /// token lookup at the position it names, and that position is DEAD for the n-gram
    /// hashes.
    ///
    /// Before this existed an image prompt could only be WALKED, one position per layer
    /// pass and one expert set per position, because the block path had no way to take
    /// a row and because a dead flag was a single pending mark (`encodeEngram` gated a
    /// whole block on its LAST position's flag, which a mixed block cannot express).
    ///
    /// It is a capability with a measured table rather than the shipped path, and every
    /// figure in that table moved once the passes were repeated inside one process: the
    /// block form is **1.05x** the walk at 128 text positions, **1.24x** at 1,005, and
    /// **0.96x** on the largest picture the composer accepts, whose ~12,200 distinct
    /// `(layer, expert)` pairs against 3,760 slots make every union fill evict. A pass
    /// that runs FIRST in a young process is 1.3-1.6x faster in every bucket of this
    /// arm, which is what "1.92x at 128" and `#46`'s "0.74x" each measured; the
    /// single-digit table above is the steady state (`Benchmarks/PERF_FINDINGS.md`,
    /// "DSV4.1 #53"). The rows are the tower's own output, so nothing here resamples or
    /// reshapes them; a row of the wrong width is refused rather than projected.
    public func prefillChunk(
        _ tokens: [Int],
        embeddings: [Int: [Float]]
    ) throws -> DeepSeekV41ChunkLogits {
        try prefillChunk(tokens, embeddings: embeddings, capturingLogitsAt: [])
    }

    /// The same pass, keeping the logits of named positions.
    ///
    /// A verify needs the target's choice at EVERY drafted position, not only after
    /// the last one: the draft at position `p` is checked against the logits a token
    /// earlier left. Those positions are relative to this chunk, like the CPU
    /// forward's `capturingLogitsAt`, and a chunk that spans several blocks maps
    /// them into the block that owns each one.
    ///
    /// The head is the one stage whose cost grows with this set, because it is a
    /// `vocabSize` projection per position. A capture therefore runs the head as one
    /// grid over every slot of the block, so the weight is read once for the block
    /// rather than once per position; a plain prefill, which captures nothing, still
    /// projects only the last slot.
    public func prefillChunk(
        _ tokens: [Int],
        capturingLogitsAt capture: Set<Int>
    ) throws -> DeepSeekV41ChunkLogits {
        try prefillChunk(tokens, embeddings: [:], capturingLogitsAt: capture)
    }

    /// The same pass at an explicit block width, for a measurement that has to compare
    /// widths against `prefillBlockWidth`'s choice. Production never calls it.
    public func prefillChunk(_ tokens: [Int], blockWidth: Int) throws -> DeepSeekV41ChunkLogits {
        try prefillChunk(
            tokens, embeddings: [:], capturingLogitsAt: [], blockWidth: blockWidth
        )
    }

    /// The one chunk pass: tokens, the positions that carry a supplied row, the
    /// positions whose logits are kept, an optional block width, and an optional
    /// per-block progress hook.
    private func prefillChunk(
        _ tokens: [Int],
        embeddings: [Int: [Float]],
        capturingLogitsAt capture: Set<Int>,
        blockWidth: Int? = nil,
        onProgress: (Int) -> Void = { _ in }
    ) throws -> DeepSeekV41ChunkLogits {
        guard !tokens.isEmpty else { return DeepSeekV41ChunkLogits(last: []) }
        // A row outside the prompt or of the wrong width would be dropped or read as
        // the residual, and both look like a model that ignores pictures.
        if let stray = embeddings.keys.first(where: { $0 < 0 || $0 >= tokens.count }) {
            throw DeepSeekV41TurnError.imagePositionOutOfRange(
                position: stray, promptTokens: tokens.count
            )
        }
        if let narrow = embeddings.first(where: { $0.value.count != shapes.hidden }) {
            throw DeepSeekV41EngineError.embeddingWidthMismatch(
                expected: shapes.hidden, actual: narrow.value.count
            )
        }
        let keep = capture.filter { $0 >= 0 && $0 < tokens.count }
        var last: [Float] = []
        var captured: [Int: [Float]] = [:]
        // The plan's width, capped by what the workspace holds: a block larger than the
        // replicated slots would bind a slot no buffer was allocated for. A caller may
        // name its own, which is how `#70` swept widths.
        let planned = blockWidth ?? DeepSeekV41DevicePlan.prefillBlockWidth(
            config: config, contextLength: contextLength, promptTokens: tokens.count
        )
        let width = max(1, min(planned, max(1, workspace.slots)))
        let startPosition = cache.storedPositions
        var offset = 0
        while offset < tokens.count {
            let end = min(offset + width, tokens.count)
            let block = Array(tokens[offset..<end])
            let blockKeep = Set(keep.filter { $0 >= offset && $0 < end }.map { $0 - offset })
            // Rows are handed over per block: a block's positions are the only ones
            // its embedding pass writes, so a row from a later block would be a slot
            // offset no dispatch binds.
            var blockRows: [Int: [Float]] = [:]
            if !embeddings.isEmpty {
                for (position, row) in embeddings where position >= offset && position < end {
                    blockRows[position - offset] = row
                }
            }
            let result = try runBlock(
                block,
                startPosition: startPosition + offset,
                embeddings: blockRows,
                capturingLogitsAt: blockKeep
            )
            last = result.last
            for (position, logits) in result.captured {
                captured[offset + position] = logits
            }
            offset = end
            onProgress(end)
        }
        return DeepSeekV41ChunkLogits(last: last, captured: captured)
    }

    // MARK: One block

    /// One block of consecutive positions, appended to the cache and the history.
    ///
    /// The block is `workspace.slots` wide at most (see
    /// `DeepSeekV41DevicePlan.chunkSlots`), and its positions are consecutive, which
    /// is what lets the rope and norm kernels address them with a grid height.
    private func runBlock(
        _ tokens: [Int],
        startPosition: Int,
        embeddings: [Int: [Float]] = [:],
        capturingLogitsAt capture: Set<Int> = []
    ) throws -> DeepSeekV41ChunkLogits {
        guard problems.isEmpty else {
            throw DeepSeekV41EngineError.modelNotRunnable(problems)
        }
        guard startPosition >= 0, startPosition + tokens.count <= contextLength else {
            throw DeepSeekV41EngineError.contextTooLong(startPosition + tokens.count, contextLength)
        }
        guard cache.storedPositions == startPosition else {
            throw DeepSeekV41EngineError.outOfOrderPosition(startPosition, cache.storedPositions)
        }

        for (index, token) in tokens.enumerated() {
            tokenHistory.append(Int32(truncatingIfNeeded: token))
            // A dead flag belongs to ONE position, so it cannot be a block-wide mark:
            // a supplied residual row IS an image position and takes no part in an
            // n-gram, while the text positions beside it do. Reading the flag off the
            // row map is what keeps an image span from reaching the memory layers.
            deadTokens.append(embeddings[index] != nil || (index == 0 && pendingDead))
        }
        pendingDead = false

        let measuring = recordsBlockTiming
        if countsDispatches { dispatchCensusPositions += tokens.count }
        let wallStart = measuring ? DispatchTime.now().uptimeNanoseconds : 0
        try encodeEmbeddingBlock(tokens, startPosition: startPosition, embeddings: embeddings)
        let embedded = measuring ? DispatchTime.now().uptimeNanoseconds : 0
        if let hook = onBlockEmbedded {
            try settlePending()
            hook(startPosition, tokens.count)
        }
        for layer in plan {
            try runBlockLayer(layer, startPosition: startPosition, count: tokens.count)
        }
        // A plain prefill reads only the last position. A capture runs the head for
        // every slot at once, so the weight is read once for the block rather than
        // once per position; the rows that were not asked for are computed and
        // dropped, which is cheaper than a second weight read.
        let keep = capture.filter { $0 >= 0 && $0 < tokens.count }
        if keep.isEmpty {
            try finishBlock(firstSlot: tokens.count - 1)
        } else {
            try finishBlock(rows: tokens.count)
        }
        try settlePending()
        if recordsBlockTiming { recordDeviceTiming() }
        cache.noteStored(startPosition + tokens.count)

        func logits(slot: Int) -> [Float] {
            let available = workspace.logits.length / MemoryLayout<Float>.stride
            let offset = slot * config.vocabSize
            let count = max(0, min(config.vocabSize, available - offset))
            let pointer = workspace.logits.contents()
                .assumingMemoryBound(to: Float.self)
                .advanced(by: offset)
            return Array(UnsafeBufferPointer(start: pointer, count: count))
        }

        var captured: [Int: [Float]] = [:]
        for slot in keep {
            captured[slot] = logits(slot: slot)
        }
        if measuring {
            blockTiming.embeddingNanoseconds += embedded - wallStart
            blockTiming.wallNanoseconds += DispatchTime.now().uptimeNanoseconds - wallStart
            blockTiming.blocks += 1
            blockTiming.positionCount += tokens.count
        }
        return DeepSeekV41ChunkLogits(
            last: logits(slot: tokens.count - 1),
            captured: captured
        )
    }

    /// One layer over a block: the dense half as one pass, then the mixture as one
    /// pass when the block's experts are all resident at once.
    private func runBlockLayer(
        _ layer: DeepSeekV41LayerPlan,
        startPosition: Int,
        count: Int
    ) throws {
        // Measurement only (`recordsBlockTiming`): named marks rather than an array,
        // because a block has six host intervals that want different fixes — the dense
        // encode, the wait that drains the previous mixture, the routing readback, the
        // union fill, the mixture encode, and the block's own wall time. Folding the
        // last three into one bucket, which the first version did, is what left ~215
        // ms/position of a published span unexplained (`Benchmarks/PERF_FINDINGS.md`,
        // "DSV4.1 #52").
        let measuring = recordsBlockTiming
        let layerStart = measuring ? DispatchTime.now().uptimeNanoseconds : 0
        let missesBefore = measuring ? streamer?.expertsLoaded ?? 0 : 0
        let bytesBefore = measuring ? streamer?.bytesRead ?? 0 : 0
        var denseEncoded = layerStart
        var frontWaited = layerStart
        var indexerWaited: UInt64 = 0

        // Engram rows are host reads, one position at a time, and each goes into the
        // table's staging block before the layer's command buffer exists.
        if layer.engramTable != nil {
            for index in 0..<count {
                try readEngramRows(
                    layer: layer, position: startPosition + index, positionSlot: index
                )
            }
        }

        // The routing readback needs this half finished, for every position of the
        // block at once: one wait instead of one per position. `recordsStageTiming`
        // keeps that single wait but gives each stage its own command buffer, so the
        // queue's submission order (and every hazard it protects) is unchanged while
        // each stage reports its own device window.
        //
        // Every front buffer is collected in BOTH layouts, because the shipped one
        // submits twice on the layers that split at the indexer and only the second half
        // used to reach `timingBuffers` -- so `denseDeviceNanoseconds` omitted the work
        // in front of the split on eight of forty layers (`Benchmarks/PERF_FINDINGS.md`,
        // "DSV4.1 #75").
        var frontBuffers: [MTLCommandBuffer] = []
        // The record is only appended while the marks are being taken, so a runtime with
        // the gap switch on and the timing switch off would index the same slot forty
        // times; the `measuring` clause is what keeps the two switches in step.
        let gapIndex = (measuring && recordsBlockGaps && blockGapCount < blockGapLimit)
            ? blockGapCount : nil
        if recordsStageTiming {
            for stage in DeepSeekV41DevicePlan.frontHalf {
                if stage == .indexer {
                    // `.indexer` is three unrelated rails in one buffer (`#74`): the
                    // compressor's pool, the indexer's projections, and the row scores.
                    // Each gets its own buffer here so the table can bill them apart,
                    // and each is ALSO recorded under the stage's own name because a
                    // table read across slices must still find an `indexer` row.
                    //
                    // A rail gets a buffer only on the layers that run it. Thirty-two of
                    // forty layers run none of them, and giving those an empty conditional
                    // buffer would bill a window with no dispatch to the stage -- which is
                    // what `#73`'s single `indexer` window did, and it is most of why that
                    // row read 1.7 ms/position. Those layers are labelled `indexer.idle`
                    // instead, so the amortised cost of an empty window stays visible
                    // rather than being hidden by omitting it.
                    let shape = DeepSeekV41AttentionShape.make(config: config, layer: layer)
                    let sections = DeepSeekV41IndexerSection.allCases.filter { section in
                        switch section {
                        case .pool:
                            return layer.ownsCompressedKV
                        case .project, .select:
                            return layer.ownsCompressedIndex
                        }
                    }
                    let labels = sections.isEmpty
                        ? ["indexer.idle"]
                        : sections.map { "indexer.\($0.rawValue)" }
                    for (offset, label) in labels.enumerated() {
                        let buffer = try makeCommandBuffer()
                        let encoder = try makeEncoder(buffer)
                        if !sections.isEmpty {
                            try encodeIndexerSection(
                                sections[offset],
                                layer: layer,
                                startPosition: startPosition,
                                count: count,
                                encoder: encoder,
                                shape: shape
                            )
                        }
                        encoder.endEncoding()
                        buffer.commit()
                        pending.append((
                            buffer: buffer,
                            stage: "layer \(layer.index) \(label) (block \(count))",
                            isMixture: false
                        ))
                        stageBuffers.append((stage: stage.rawValue, buffer: buffer))
                        stageBuffers.append((stage: label, buffer: buffer))
                        frontBuffers.append(buffer)
                    }
                } else {
                    let buffer = try makeCommandBuffer()
                    let encoder = try makeEncoder(buffer)
                    try encodeBlockStage(
                        stage,
                        layer: layer,
                        startPosition: startPosition,
                        count: count,
                        encoder: encoder
                    )
                    encoder.endEncoding()
                    buffer.commit()
                    pending.append((
                        buffer: buffer,
                        stage: "layer \(layer.index) \(stage.rawValue) (block \(count))",
                        isMixture: false
                    ))
                    stageBuffers.append((stage: stage.rawValue, buffer: buffer))
                    frontBuffers.append(buffer)
                }
                if let hook = onBlockStageFinished {
                    try settlePending()
                    hook(layer.index, startPosition, stage.rawValue)
                }
                if stage == .indexer, layer.ownsCompressedIndex {
                    let splitBegan = measuring ? DispatchTime.now().uptimeNanoseconds : 0
                    try settlePending()
                    try readIndexSelections(
                        layer: layer, startPosition: startPosition, count: count
                    )
                    if measuring {
                        indexerWaited += DispatchTime.now().uptimeNanoseconds - splitBegan
                    }
                }
            }
            // Calibration: what `count` trivial dispatches cost with nothing to
            // compute, so the stage table can be read as dispatch overhead against
            // real work instead of guessed at. The scratch buffer is measurement-only
            // and one dispatch writes 16 bytes.
            if calibrationScratch == nil {
                calibrationScratch = device.makeBuffer(length: 1024, options: .storageModeShared)
            }
            if let scratch = calibrationScratch {
                let calibration = try makeCommandBuffer()
                let calibrationEncoder = try makeEncoder(calibration)
                for _ in 0..<count {
                    try encodeClear(calibrationEncoder, buffer: scratch, count: 4)
                }
                calibrationEncoder.endEncoding()
                calibration.commit()
                pending.append((
                    buffer: calibration,
                    stage: "layer \(layer.index) calibration",
                    isMixture: false
                ))
                stageBuffers.append((
                    stage: "calibration(\(count) dispatch)",
                    buffer: calibration
                ))
            }
            if measuring { denseEncoded = DispatchTime.now().uptimeNanoseconds }
            try settlePending()
            recordStageTiming()
            if measuring {
                frontWaited = DispatchTime.now().uptimeNanoseconds
                // The mixture the layer before committed is drained INSIDE this settle,
                // so it is part of the wait without being part of the dense half
                // (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #75").
                blockTiming.frontBusyNanoseconds += lastSettleMixtureDrainNanoseconds
                for buffer in frontBuffers {
                    timingBuffers.append((buffer: buffer, bucket: 0, gap: gapIndex, probe: nil))
                }
            }
        } else {
            var commandBuffer = try makeCommandBuffer()
            var encoder = try makeEncoder(commandBuffer)
            for stage in DeepSeekV41DevicePlan.frontHalf {
                try encodeBlockStage(
                    stage,
                    layer: layer,
                    startPosition: startPosition,
                    count: count,
                    encoder: encoder
                )
                // The selection is a host value, so the dense half stops after the
                // indexer and starts a second submission once the rows are known.
                if stage == .indexer, layer.ownsCompressedIndex {
                    let splitBegan = measuring ? DispatchTime.now().uptimeNanoseconds : 0
                    encoder.endEncoding()
                    try commit(
                        commandBuffer,
                        stage: "layer \(layer.index) indexer (block \(count))"
                    )
                    frontBuffers.append(commandBuffer)
                    try readIndexSelections(
                        layer: layer, startPosition: startPosition, count: count
                    )
                    if measuring {
                        indexerWaited += DispatchTime.now().uptimeNanoseconds - splitBegan
                    }
                    commandBuffer = try makeCommandBuffer()
                    encoder = try makeEncoder(commandBuffer)
                }
            }
            encoder.endEncoding()
            if measuring { denseEncoded = DispatchTime.now().uptimeNanoseconds }
            try commit(commandBuffer, stage: "layer \(layer.index) attention (block \(count))")
            frontBuffers.append(commandBuffer)
            if measuring {
                frontWaited = DispatchTime.now().uptimeNanoseconds
                // The mixture the layer before committed is drained INSIDE this settle,
                // so it is part of the wait without being part of the dense half
                // (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #75").
                blockTiming.frontBusyNanoseconds += lastSettleMixtureDrainNanoseconds
                for buffer in frontBuffers {
                    timingBuffers.append((buffer: buffer, bucket: 0, gap: gapIndex, probe: nil))
                }
            }
        }

        let routings = (0..<count).map { readRouting(slot: $0) }
        let routingDone = measuring ? DispatchTime.now().uptimeNanoseconds : 0

        // The union fill, on its own clock: it is a disk read of up to `count * topK`
        // experts, and at a span whose working set is a multiple of the arena it is the
        // one term that can make a block SLOWER than a walk despite doing less work.
        let residents = try blockResidents(layer: layer, routings: routings)
        let fillDone = measuring ? DispatchTime.now().uptimeNanoseconds : 0

        // Measurement only (`recordsMixtureStartProbe`): the same trivial buffers the walk
        // commits in front of its expert half, committed here in front of the block's
        // mixture. `#75` measured this hand-off at ~2.4 ms per layer pass, about twice what
        // `#22` measured on a walked position's ~1.2, after a 34 ms fill gap instead of a
        // 2 ms one; a probe handed the same empty queue a few microseconds earlier is what
        // separates "the queue will not start anything" from "it will not start this"
        // (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #76").
        var probes: [(buffer: MTLCommandBuffer, commitNanoseconds: UInt64)] = []
        if measuring, recordsBlockGaps, recordsMixtureStartProbe, let gapIndex {
            probes = try commitMixtureStartProbes(residents: residents?.first ?? nil)
            for (index, probe) in probes.enumerated() {
                timingBuffers.append((
                    buffer: probe.buffer, bucket: 2, gap: gapIndex, probe: index
                ))
            }
        }
        let fillBytes = measuring
            ? (streamer?.bytesRead ?? 0) - bytesBefore : 0
        let fillMisses = measuring
            ? (streamer?.expertsLoaded ?? 0) - missesBefore : 0

        // The mixture as one submission, which is what makes a block cheaper than a
        // walk: one arena fill for the block's expert union instead of one per
        // position, one command buffer, and no round trip between positions. The
        // fill is safe here because the front half above was just waited on, so the
        // GPU is idle and no kernel is reading the slots about to be overwritten.
        if let residents {
            var mixtureBuffers: [MTLCommandBuffer] = []
            if recordsStageTiming {
                // One buffer per mixture stage, the layout the dense half already has
                // under this switch, so a stage table can say which of the four owns
                // the half's device time. The order is stage-major rather than
                // position-major and that is safe rather than equivalent-by-luck: the
                // slots are disjoint, and the only cross-stage hazard (`routedExperts`
                // clears and accumulates `moeOut`, `writeFFNStreams` reads it) stays
                // ordered because every buffer here is on one in-order queue.
                for stage in DeepSeekV41DevicePlan.backHalf {
                    let buffer = try makeCommandBuffer()
                    let encoder = try makeEncoder(buffer)
                    try encodeBlockMixtureStage(
                        stage,
                        layer: layer,
                        count: count,
                        encoder: encoder,
                        routings: routings,
                        residents: residents
                    )
                    encoder.endEncoding()
                    buffer.commit()
                    pending.append((
                        buffer: buffer,
                        stage: "layer \(layer.index) \(stage.rawValue) (block \(count))",
                        isMixture: true
                    ))
                    stageBuffers.append((stage: stage.rawValue, buffer: buffer))
                    mixtureBuffers.append(buffer)
                }
            } else {
                let expertCommand = try makeCommandBuffer()
                let expertEncoder = try makeEncoder(expertCommand)
                for stage in DeepSeekV41DevicePlan.backHalf {
                    try encodeBlockMixtureStage(
                        stage,
                        layer: layer,
                        count: count,
                        encoder: expertEncoder,
                        routings: routings,
                        residents: residents
                    )
                }
                expertEncoder.endEncoding()
                // Nothing of this half is read back on the host, so it is ordered rather
                // than waited for: the next layer's front half commits behind it, and
                // that wait drains this one (`runLayer` orders its experts half the same
                // way). The last layer lands in `settlePending` before the logits.
                try commit(
                    expertCommand,
                    stage: "layer \(layer.index) experts (block \(count))",
                    waiting: false,
                    mixture: true
                )
                mixtureBuffers.append(expertCommand)
            }
            let mixtureEncoded = measuring ? DispatchTime.now().uptimeNanoseconds : 0
            if measuring {
                for buffer in mixtureBuffers {
                    timingBuffers.append((buffer: buffer, bucket: 1, gap: gapIndex, probe: nil))
                }
            }
            if recordsStageTiming {
                // A stage window is only meaningful once its buffer finished, so this
                // layout spends the layer's hand-off rather than passing it on. That
                // inflates nothing the table reports (the windows are the stages' own)
                // but it does mean the split arm's WALL is not the shipped layout's
                // (`#60` measured the same +14.6% bias on the dense half).
                try settlePending()
                recordStageTiming()
            }
            blockMixtureSubmissions += 1
            recordBlockGap(
                index: gapIndex,
                layer: layer,
                startPosition: startPosition,
                count: count,
                layerStart: layerStart,
                denseEncoded: denseEncoded,
                frontWaited: frontWaited,
                routingDone: routingDone,
                fillDone: fillDone,
                mixtureEncoded: mixtureEncoded,
                indexerWaited: indexerWaited,
                fillBytes: fillBytes,
                fillMisses: fillMisses,
                probes: probes
            )
            recordLayerTiming(
                from: layerStart,
                denseEncoded: denseEncoded,
                frontWaited: frontWaited,
                routingDone: routingDone,
                fillDone: fillDone,
                mixtureEncoded: mixtureEncoded,
                count: count,
                missesBefore: missesBefore,
                bytesBefore: bytesBefore,
                indexerWaited: indexerWaited
            )
            if let hook = onBlockLayerFinished {
                try settlePending()
                hook(layer.index, startPosition, count)
            }
            return
        }
        perPositionMixtureSubmissions += 1

        // A union too large for the arena stays per position: fill the slots this
        // position routes, submit, and wait, because the next position's fill
        // would otherwise land under a kernel still reading them.
        var perPositionFillNanoseconds: UInt64 = 0
        for index in 0..<count {
            let routing = routings[index]
            var residents: [DeepSeekV41ResidentExpert]?
            let fillBegan = measuring ? DispatchTime.now().uptimeNanoseconds : 0
            if let streamer, !routing.expertIDs.isEmpty {
                residents = try streamer.ensureResident(
                    layer: layer.index, experts: routing.expertIDs
                )
            }
            if measuring {
                perPositionFillNanoseconds += DispatchTime.now().uptimeNanoseconds - fillBegan
            }
            let expertCommand = try makeCommandBuffer()
            let expertEncoder = try makeEncoder(expertCommand)
            for stage in DeepSeekV41DevicePlan.backHalf {
                try encodeBlockExpertStage(
                    stage,
                    layer: layer,
                    slot: index,
                    encoder: expertEncoder,
                    routing: routing,
                    residents: residents
                )
            }
            expertEncoder.endEncoding()
            try commit(
                expertCommand,
                stage: "layer \(layer.index) experts",
                waiting: true,
                mixture: true
            )
            if measuring {
                timingBuffers.append((buffer: expertCommand, bucket: 1, gap: gapIndex, probe: nil))
            }
        }
        let mixtureEncoded = measuring ? DispatchTime.now().uptimeNanoseconds : 0
        recordBlockGap(
            index: gapIndex,
            layer: layer,
            startPosition: startPosition,
            count: count,
            layerStart: layerStart,
            denseEncoded: denseEncoded,
            frontWaited: frontWaited,
            routingDone: routingDone,
            fillDone: fillDone,
            mixtureEncoded: mixtureEncoded,
            indexerWaited: indexerWaited,
            fillBytes: fillBytes,
            fillMisses: fillMisses,
            probes: probes
        )
        recordLayerTiming(
            from: layerStart,
            denseEncoded: denseEncoded,
            frontWaited: frontWaited,
            routingDone: routingDone,
            fillDone: fillDone,
            mixtureEncoded: mixtureEncoded,
            count: count,
            missesBefore: missesBefore,
            bytesBefore: bytesBefore,
            indexerWaited: indexerWaited,
            extraFillNanoseconds: perPositionFillNanoseconds
        )
        if let hook = onBlockLayerFinished {
            try settlePending()
            hook(layer.index, startPosition, count)
        }
    }

    /// Appends one layer pass's clock record, unless the gap switch is off or the limit
    /// is spent.
    ///
    /// The windows are filled in later, by `recordDeviceTiming`, because
    /// `gpuStartTime`/`gpuEndTime` are only meaningful once the queue has run the
    /// buffer. That is why the record is appended here (the marks are only in scope at
    /// this point) but completed there.
    private func recordBlockGap(
        index: Int?,
        layer: DeepSeekV41LayerPlan,
        startPosition: Int,
        count: Int,
        layerStart: UInt64,
        denseEncoded: UInt64,
        frontWaited: UInt64,
        routingDone: UInt64,
        fillDone: UInt64,
        mixtureEncoded: UInt64,
        indexerWaited: UInt64,
        fillBytes: Int,
        fillMisses: Int,
        probes: [(buffer: MTLCommandBuffer, commitNanoseconds: UInt64)]
    ) {
        guard let index, layerStart > 0 else { return }
        blockGaps.append(DeepSeekV41BlockGap(
            layer: layer.index,
            position: startPosition,
            count: count,
            layerStartNanoseconds: layerStart,
            denseEncodedNanoseconds: denseEncoded,
            frontWaitedNanoseconds: frontWaited,
            routingDoneNanoseconds: routingDone,
            fillDoneNanoseconds: fillDone,
            mixtureEncodedNanoseconds: mixtureEncoded,
            indexerWaitNanoseconds: indexerWaited,
            fillBytes: fillBytes,
            fillMisses: fillMisses,
            probes: probes.map {
                DeepSeekV41GapProbe(
                    commitNanoseconds: $0.commitNanoseconds,
                    windowStartNanoseconds: 0,
                    windowEndNanoseconds: 0
                )
            }
        ))
        blockGapCount += 1
    }

    /// Folds one layer's measurement marks into `blockTiming`.
    ///
    /// `frontWaited` is read after the commit that waits on the dense half, so
    /// `frontWait` includes draining the PREVIOUS layer's mixture — which is the
    /// block's hand-off and the reason `frontDrain`/`mixtureDrain` exist beside it.
    private func recordLayerTiming(
        from layerStart: UInt64,
        denseEncoded: UInt64,
        frontWaited: UInt64,
        routingDone: UInt64,
        fillDone: UInt64,
        mixtureEncoded: UInt64,
        count: Int,
        missesBefore: Int,
        bytesBefore: Int,
        indexerWaited: UInt64,
        extraFillNanoseconds: UInt64 = 0
    ) {
        guard layerStart > 0 else { return }
        // The indexer split is a drain plus a host readback, not host encoding, so it
        // is taken out of this bucket and kept beside it: the walk reports it as its
        // own column, and a block that folded it into an encode would read 5x a
        // walked position's encode per position.
        blockTiming.denseEncodeNanoseconds += (denseEncoded - layerStart) - indexerWaited
        blockTiming.indexerWaitNanoseconds += indexerWaited
        blockTiming.frontWaitNanoseconds += frontWaited - denseEncoded
        blockTiming.routingReadbackNanoseconds += routingDone - frontWaited
        blockTiming.expertFillNanoseconds += fillDone - routingDone + extraFillNanoseconds
        blockTiming.mixtureEncodeNanoseconds += mixtureEncoded - fillDone
        blockTiming.layers += 1
        blockTiming.positions += count
        if let streamer {
            blockTiming.fillMisses += streamer.expertsLoaded - missesBefore
            blockTiming.fillBytes += streamer.bytesRead - bytesBefore
        }
    }

    /// Reads the device time of every command buffer the measured layers committed.
    ///
    /// `gpuStartTime`/`gpuEndTime` are only meaningful once a buffer has finished, so
    /// this runs after the block's `settlePending`. The windows overlap nothing —
    /// a buffer that started early because the queue was still draining the previous
    /// layer reports its own window, which is exactly the attribution a host-side
    /// wait cannot give.
    ///
    /// It computes the union of the windows as well as their sum, because in a block the
    /// two are different questions: the sum is how much device work a position contains,
    /// the union is how much of the wall the queue was busy for. `wall - union` is the
    /// only bucket no host interval names, and it is what says whether a block is
    /// throughput-bound or has a hole in it (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #75").
    private func recordDeviceTiming() {
        var windows: [(start: UInt64, end: UInt64)] = []
        windows.reserveCapacity(timingBuffers.count)
        for entry in timingBuffers {
            let start = entry.buffer.gpuStartTime
            let end = entry.buffer.gpuEndTime
            guard end > start else {
                if entry.bucket == 0 {
                    blockTiming.frontUnwindowedBuffers += 1
                } else if entry.bucket == 1 {
                    blockTiming.mixtureUnwindowedBuffers += 1
                }
                continue
            }
            let nanoseconds = UInt64((end - start) * 1_000_000_000)
            let startNanoseconds = UInt64(max(0, start) * 1_000_000_000)
            // A probe carries no work of its own, so it is neither half's device time nor
            // part of the busy union: it exists only to say when the queue was willing to
            // begin (`#50`, `#76`).
            if entry.bucket == 2 {
                if let gap = entry.gap, gap < blockGaps.count,
                   let index = entry.probe,
                   index < blockGaps[gap].probes.count {
                    var record = blockGaps[gap]
                    let probe = record.probes[index]
                    record.probes[index] = DeepSeekV41GapProbe(
                        commitNanoseconds: probe.commitNanoseconds,
                        windowStartNanoseconds: startNanoseconds,
                        windowEndNanoseconds: startNanoseconds + nanoseconds
                    )
                    blockGaps[gap] = record
                }
                continue
            }
            if entry.bucket == 0 {
                blockTiming.denseDeviceNanoseconds += nanoseconds
            } else {
                blockTiming.mixtureDeviceNanoseconds += nanoseconds
            }
            windows.append((start: startNanoseconds, end: startNanoseconds + nanoseconds))
            guard let gap = entry.gap, gap < blockGaps.count else { continue }
            if entry.bucket == 0 {
                var record = blockGaps[gap]
                if record.frontBufferCount == 0
                    || startNanoseconds < record.frontWindowStartNanoseconds {
                    record.frontWindowStartNanoseconds = startNanoseconds
                }
                let recordEnd = startNanoseconds + nanoseconds
                if recordEnd > record.frontWindowEndNanoseconds {
                    record.frontWindowEndNanoseconds = recordEnd
                }
                record.frontWindowNanoseconds += nanoseconds
                record.frontBufferCount += 1
                blockGaps[gap] = record
            } else {
                var record = blockGaps[gap]
                if record.mixtureBufferCount == 0
                    || startNanoseconds < record.mixtureWindowStartNanoseconds {
                    record.mixtureWindowStartNanoseconds = startNanoseconds
                }
                let recordEnd = startNanoseconds + nanoseconds
                if recordEnd > record.mixtureWindowEndNanoseconds {
                    record.mixtureWindowEndNanoseconds = recordEnd
                }
                record.mixtureWindowNanoseconds += nanoseconds
                record.mixtureBufferCount += 1
                blockGaps[gap] = record
            }
        }
        blockTiming.deviceUnionNanoseconds += Self.unionNanoseconds(windows)
        timingBuffers.removeAll(keepingCapacity: true)
    }

    /// The length of the union of a set of intervals: how much wall the device was busy
    /// for, counted once even when two windows touch or overlap.
    ///
    /// A walk's two halves never overlap, so for a walked position this equals the sum
    /// and there was never a question to ask. In a block the mixture of one layer and the
    /// dense half of the next are both on the queue at the same time, so the two differ
    /// and the difference is the overlap the sum overstates by.
    static func unionNanoseconds(_ windows: [(start: UInt64, end: UInt64)]) -> UInt64 {
        guard !windows.isEmpty else { return 0 }
        let sorted = windows.sorted { $0.start < $1.start }
        var total: UInt64 = 0
        var cursor = sorted[0].start
        var end = sorted[0].end
        for window in sorted.dropFirst() {
            if window.start > end {
                total += end - cursor
                cursor = window.start
                end = window.end
            } else if window.end > end {
                end = window.end
            }
        }
        return total + (end - cursor)
    }

    /// Reads each stage's own device window, after the wait that covered them all.
    /// Called only from the `recordsStageTiming` layout, which is the only one that
    /// gives a stage a buffer of its own: the dense half does it per layer, and so does
    /// a block's mixture.
    private func recordStageTiming() {
        for entry in stageBuffers {
            let start = entry.buffer.gpuStartTime
            let end = entry.buffer.gpuEndTime
            guard end > start else { continue }
            stageTiming[entry.stage, default: 0] += UInt64((end - start) * 1_000_000_000)
        }
        stageBuffers.removeAll(keepingCapacity: true)
    }

    /// Every position's routed experts resident at the same time, or nil when that
    /// does not fit and the block has to be streamed per position.
    ///
    /// A block routes at most `count * topK` experts before deduplication, which is
    /// well under the arena the memory plan sizes for this checkpoint (hundreds of
    /// slots even on 16 GB) but not under an arena that was deliberately kept small.
    /// The distinction is not cosmetic: a slot filled while a kernel is still reading
    /// it is a wrong answer with no error, so "does not fit" has to be a different
    /// layout rather than a bigger grid.
    ///
    /// No streamer is not a failure either — the experts are then read through the
    /// shard mappings, nothing is refilled, and the block still batches.
    private func blockResidents(
        layer: DeepSeekV41LayerPlan,
        routings: [DeepSeekV41Routing]
    ) throws -> [[DeepSeekV41ResidentExpert]?]? {
        guard let streamer else {
            return Array(repeating: nil, count: routings.count)
        }
        var union: [Int] = []
        var seen: Set<Int> = []
        for routing in routings {
            for expert in routing.expertIDs where seen.insert(expert).inserted {
                union.append(expert)
            }
        }
        guard !union.isEmpty else { return Array(repeating: nil, count: routings.count) }
        guard union.count <= streamer.capacity else { return nil }

        let filled = try streamer.ensureResident(layer: layer.index, experts: union)
        var byExpert: [Int: DeepSeekV41ResidentExpert] = [:]
        byExpert.reserveCapacity(union.count)
        for (position, expert) in union.enumerated() {
            byExpert[expert] = filled[position]
        }
        // The bindings are indexed by rank within a position's routing, so this has
        // to keep `expertIDs` order rather than follow the union's.
        var residents: [[DeepSeekV41ResidentExpert]?] = Array(
            repeating: nil, count: routings.count
        )
        for (slot, routing) in routings.enumerated() where !routing.expertIDs.isEmpty {
            var ranked: [DeepSeekV41ResidentExpert] = []
            ranked.reserveCapacity(routing.expertIDs.count)
            for expert in routing.expertIDs {
                guard let resident = byExpert[expert] else {
                    throw DeepSeekV41EngineError.missingTensor(
                        "layers.\(layer.index).ffn.experts.\(expert) in the arena"
                    )
                }
                ranked.append(resident)
            }
            residents[slot] = ranked
        }
        return residents
    }

    /// One stage of a block's dense half.
    ///
    /// A stage is either ONE dispatch over every position — the kernels that read
    /// the token from `thread_position_in_grid.y`, or a grid height of rows — or a
    /// loop over the positions' slots, for the stages whose input or output is a
    /// single-position buffer (the mHC logits, the Engram staging, the compressor's
    /// group state, the gathered rows).
    private func encodeBlockStage(
        _ stage: DeepSeekV41ForwardStages.Stage,
        layer: DeepSeekV41LayerPlan,
        startPosition: Int,
        count: Int,
        encoder: MTLComputeCommandEncoder
    ) throws {
        let index = layer.index
        let shape = DeepSeekV41AttentionShape.make(config: config, layer: layer)
        // Labelled `block …` so a census over a batched prefill cannot be read as a
        // walked position's. The block path dispatches the stages that cannot batch
        // once per SLOT, so its dispatch count per position is exactly what a width
        // sweep of this table exists to answer.
        if countsDispatches { dispatchCensusStage = "block \(stage.rawValue)" }

        func eachSlot(_ body: (Int) throws -> Void) rethrows {
            for slot in 0..<count { try body(slot) }
        }

        switch stage {
        case .hcAttentionCoefficients:
            for slot in 0..<count {
                try encodeDraftInput(
                    encoder, layer: index, slot: slot, position: startPosition + slot
                )
            }
            try encodeHyperConnectionCoefficients(
                encoder,
                layer: index,
                function: .hcAttnFn,
                base: .hcAttnBase,
                scale: .hcAttnScale,
                pre: workspace.hcAttentionPre,
                post: workspace.hcAttentionPost,
                comb: workspace.hcAttentionComb,
                count: count
            )

        case .mixAttentionStreams:
            try eachSlot { slot in
                try encodeHyperConnectionPre(
                    encoder,
                    mix: workspace.hcMix,
                    output: workspace.normed,
                    snapshotting: true,
                    slot: slot
                )
            }

        case .attnNorm:
            try encodeNorm(
                encoder,
                input: workspace.normed,
                gain: vectors.gain(.attnNorm, layer: index, width: shapes.hidden),
                output: workspace.normed,
                width: shapes.hidden,
                rows: count
            )

        case .queryDown:
            if config.qLoraRank > 0, let down = weights.tensor(.attnWqA, layer: index) {
                try encodeGemv(
                    encoder,
                    weight: down,
                    scale: weights.scaleTensor(.attnWqA, layer: index),
                    inDim: shapes.hidden,
                    outDim: max(1, config.qLoraRank),
                    input: workspace.normed,
                    output: workspace.reduced,
                    rows: count
                )
            }

        case .queryNorm:
            if config.qLoraRank > 0 {
                let hasDown = weights.tensor(.attnWqA, layer: index) != nil
                let width = hasDown ? max(1, config.qLoraRank) : shapes.hidden
                try encodeNorm(
                    encoder,
                    input: hasDown ? workspace.reduced : workspace.normed,
                    gain: vectors.gain(.attnWqANorm, layer: index, width: width),
                    output: hasDown ? workspace.reduced : workspace.normed,
                    width: width,
                    rows: count
                )
            }

        case .queryUp:
            let hasDown = config.qLoraRank > 0 && weights.tensor(.attnWqA, layer: index) != nil
            guard let up = weights.tensor(.attnWqB, layer: index) else {
                throw DeepSeekV41EngineError.missingTensor("attn.wq_b")
            }
            try encodeGemv(
                encoder,
                weight: up,
                scale: weights.scaleTensor(.attnWqB, layer: index),
                inDim: hasDown ? max(1, config.qLoraRank) : shapes.hidden,
                outDim: shapes.queryWidth,
                input: hasDown ? workspace.reduced : workspace.normed,
                output: workspace.query,
                rows: count
            )

        case .ropeQuery:
            try encodeRope(
                encoder,
                vector: workspace.query,
                rowWidth: shapes.queryWidth,
                headDim: shape.qkHeadDim,
                sliceStart: shape.queryRopeStart,
                sliceLength: shape.queryRopeWidth,
                table: layer.ropeTable,
                latent: false,
                position: startPosition,
                batch: count
            )

        case .latentProject:
            guard let wkv = weights.tensor(.attnWkv, layer: index) else {
                throw DeepSeekV41EngineError.missingTensor("attn.wkv")
            }
            try encodeGemv(
                encoder,
                weight: wkv,
                scale: weights.scaleTensor(.attnWkv, layer: index),
                inDim: shapes.hidden,
                outDim: shapes.latentWidth,
                input: workspace.normed,
                output: workspace.latent,
                rows: count
            )

        case .latentNorm:
            try encodeNorm(
                encoder,
                input: workspace.latent,
                gain: vectors.gain(.attnKvNorm, layer: index, width: shapes.latentWidth),
                output: workspace.latent,
                width: shapes.latentWidth,
                rows: count
            )

        case .ropeLatent:
            try encodeRope(
                encoder,
                vector: workspace.latent,
                rowWidth: shapes.latentWidth,
                headDim: 0,
                sliceStart: shape.latentRopeStart,
                sliceLength: shape.latentRopeWidth,
                table: layer.ropeTable,
                latent: true,
                position: startPosition,
                batch: count
            )

        case .indexer:
            try encodeIndexerStage(
                layer: layer,
                startPosition: startPosition,
                count: count,
                encoder: encoder,
                shape: shape
            )

        case .writeLatent:
            // The ring is why the cache write and the gather stay in one loop:
            // writing position `p + 1` evicts `p + 1 - window`, which a query at `p`
            // still needs, so each position must gather before its successor
            // writes. The pool moved to `.indexer`, which runs first: the row a
            // group produces at `p` is visible to `p`, so the selection has to see
            // it. Only the attention itself is hoisted out of the loop: it reads
            // the gathered blocks and nothing else, so the whole block attends in ONE
            // dispatch of `count * heads` threadgroups instead of `count` dispatches
            // of `heads` — each of which is a fifth of the machine
            // (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #14" and "#15").
            var attentionRows: [Int] = []
            attentionRows.reserveCapacity(count)
            try eachSlot { slot in
                try encodeStore(
                    encoder,
                    latent: workspace.latent,
                    latentOffset: workspace.slotOffset(slot, width: shapes.latentWidth),
                    cacheBuffer: cache.windowBuffer,
                    byteOffset: DeepSeekV41CacheAddressing.windowByteOffset(
                        layer: index,
                        position: startPosition + slot,
                        layout: cache.layout
                    ) ?? -1,
                    physicalRow: 0
                )
                attentionRows.append(
                    try encodeAttentionGather(
                        layer: layer,
                        position: startPosition + slot,
                        encoder: encoder,
                        shape: shape,
                        slotIndex: slot
                    )
                )
            }
            try encodeAttentionDispatch(
                encoder: encoder,
                shape: shape,
                layerIndex: index,
                slots: Array(0..<count),
                rowCounts: attentionRows
            )

        case .compressPool, .attention:
            // Both run inside `.writeLatent`: the ring forces the interleave.
            break

        case .ropeOutput:
            if shape.outputCarriesRope {
                try encodeRope(
                    encoder,
                    vector: workspace.attentionOut,
                    rowWidth: shapes.attentionOutputWidth,
                    headDim: shape.vHeadDim,
                    sliceStart: shape.outputRopeStart,
                    sliceLength: shape.latentRopeWidth,
                    table: layer.ropeTable,
                    latent: true,
                    position: startPosition,
                    inverse: true,
                    batch: count
                )
            }

        case .outputDown:
            if config.oLoraRank > 0, let down = weights.tensor(.attnWoA, layer: index) {
                // One dispatch per head group for the WHOLE block, not one per group per
                // position: `attn.wo_a` is 65,536 columns wide and every position of a
                // block reads the same bytes, so the per-slot loop this replaces read
                // all of it once per position (`Benchmarks/PERF_FINDINGS.md`,
                // "DSV4.1 #7"). The block's rows are contiguous at the full widths,
                // which is what the row strides say.
                try encodeBlockDiagonalProjection(
                    encoder,
                    weight: down,
                    scale: weights.scaleTensor(.attnWoA, layer: index),
                    groups: shape.outputGroups,
                    inDim: shapes.attentionOutputWidth,
                    outDim: shapes.outputReducedWidth,
                    input: workspace.attentionOut,
                    output: workspace.reduced,
                    rows: count
                )
            }

        case .outputUp:
            guard let up = weights.tensor(.attnWoB, layer: index) else {
                throw DeepSeekV41EngineError.missingTensor("attn.wo_b")
            }
            let hasDown = config.oLoraRank > 0 && weights.tensor(.attnWoA, layer: index) != nil
            try encodeGemv(
                encoder,
                weight: up,
                scale: weights.scaleTensor(.attnWoB, layer: index),
                inDim: hasDown ? shapes.outputReducedWidth : shapes.attentionOutputWidth,
                outDim: shapes.hidden,
                input: hasDown ? workspace.reduced : workspace.attentionOut,
                output: workspace.output,
                rows: count
            )

        case .writeAttentionStreams:
            try eachSlot { slot in
                try encodeHyperConnectionPost(
                    encoder,
                    output: workspace.output,
                    gains: workspace.hcAttentionPost,
                    comb: workspace.hcAttentionComb,
                    slot: slot
                )
            }
            // Slot 0's copy, which is the position a block is most likely to get wrong:
            // its attention dispatch is not the last one in the block. Without this the
            // probe is written only by the walk, so a parity check over a block reads a
            // buffer nothing filled.
            if let probe = parityProbes.afterAttention {
                try encodeCopy(
                    encoder, from: workspace.streams, to: probe, count: mult * shapes.hidden
                )
            }

        case .hcFFNCoefficients:
            try encodeHyperConnectionCoefficients(
                encoder,
                layer: index,
                function: .hcFfnFn,
                base: .hcFfnBase,
                scale: .hcFfnScale,
                pre: workspace.hcFFNPre,
                post: workspace.hcFFNPost,
                comb: workspace.hcFFNComb,
                count: count
            )

        case .mixFFNStreams:
            try eachSlot { slot in
                try encodeHyperConnectionPre(
                    encoder,
                    mix: workspace.hcAttentionPre,
                    output: workspace.normed,
                    snapshotting: true,
                    slot: slot
                )
            }

        case .ffnNorm:
            try encodeNorm(
                encoder,
                input: workspace.normed,
                gain: vectors.gain(.ffnNorm, layer: index, width: shapes.hidden),
                output: workspace.normed,
                width: shapes.hidden,
                rows: count
            )

        case .engram:
            try eachSlot { slot in
                // The dead test is PER POSITION. It used to be the block's last flag,
                // which was right while a block was always all-text or all-image; a
                // batched image span mixes the two, and a block-level gate would take
                // the live positions' memory contribution away with the dead ones'
                // (`#46`).
                try encodeEngram(
                    encoder, layer: layer, slot: slot, position: startPosition + slot
                )
            }

        case .router:
            guard let gate = weights.tensor(.routerWeight, layer: index) else {
                throw DeepSeekV41EngineError.missingTensor("ffn.gate")
            }
            for _ in 0..<max(1, routerProjectionRepeats) {
                try encodeGemv(
                    encoder,
                    weight: gate,
                    scale: weights.scaleTensor(.routerWeight, layer: index),
                    inDim: shapes.hidden,
                    outDim: config.numRoutedExperts,
                    input: workspace.normed,
                    output: workspace.routerLogits,
                    rows: count
                )
            }
            encoder.memoryBarrier(scope: .buffers)
            try encodeRouter(encoder, layer: index, count: count)

        case .sharedExpert, .routedExperts, .writeFFNStreams, .collapseStreams:
            throw DeepSeekV41EngineError.unsupportedStage(
                "\(stage.rawValue) is a mixture stage, not a dense one"
            )
        }
    }

    /// One stage of a block's mixture, for one position.
    private func encodeBlockExpertStage(
        _ stage: DeepSeekV41ForwardStages.Stage,
        layer: DeepSeekV41LayerPlan,
        slot: Int,
        encoder: MTLComputeCommandEncoder,
        routing: DeepSeekV41Routing,
        residents: [DeepSeekV41ResidentExpert]?
    ) throws {
        switch stage {
        case .routedExperts:
            try encodeRoutedExperts(
                layer: layer.index,
                encoder: encoder,
                routing: routing,
                residents: residents,
                slot: slot
            )
        case .sharedExpert:
            try encodeSharedExpert(layer: layer.index, encoder: encoder, slot: slot)
        case .writeFFNStreams:
            try encodeHyperConnectionPost(
                encoder,
                output: workspace.moeOut,
                gains: workspace.hcFFNPost,
                comb: workspace.hcFFNComb,
                slot: slot
            )
            // The mix the NEXT layer's attention collapse uses is this FFN's `pre`,
            // which is `hc_mult` wide per position: `Block.forward` returns
            // `ffn_pre`, not the split. `mixCount` is the projection's ROW count
            // (pre + post + comb), so copying that many floats per position both
            // overran `hcMix` (which holds `mult` per position) and wrote several
            // positions' worth into one.
            try encodeCopy(
                encoder,
                from: workspace.hcFFNPre,
                to: workspace.hcMix,
                count: mult,
                sourceByteOffset: workspace.slotOffset(slot, width: mult),
                destinationByteOffset: workspace.slotOffset(slot, width: mult)
            )
        case .collapseStreams:
            try encodeHyperConnectionPre(
                encoder,
                mix: workspace.hcMix,
                output: workspace.hidden,
                snapshotting: false,
                slot: slot
            )
        default:
            throw DeepSeekV41EngineError.unsupportedStage("stage \(stage.rawValue) in a mixture")
        }
    }

    /// One mixture stage for a whole block, in the order the four must run.
    ///
    /// Stage-major rather than position-major, because the shared expert is ONE weight
    /// that every position of a block multiplies by its own normed input: a per-position
    /// dispatch re-reads it `count` times, which `#72` measured as 3.66 ms/position and
    /// 22.6% of the mixture half at the machine's ceiling, i.e. all of it redundant
    /// (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #72"). Running it once for the block also
    /// fixes where it has to sit: after EVERY position's routed half, because
    /// `encodeRoutedExperts` clears `moeOut` for its slot before accumulating.
    private func encodeBlockMixtureStage(
        _ stage: DeepSeekV41ForwardStages.Stage,
        layer: DeepSeekV41LayerPlan,
        count: Int,
        encoder: MTLComputeCommandEncoder,
        routings: [DeepSeekV41Routing],
        residents: [[DeepSeekV41ResidentExpert]?]
    ) throws {
        if stage == .sharedExpert, count > 1 {
            try encodeSharedExpert(layer: layer.index, encoder: encoder, rows: count)
            return
        }
        for index in 0..<count {
            try encodeBlockExpertStage(
                stage,
                layer: layer,
                slot: index,
                encoder: encoder,
                routing: routings[index],
                residents: residents[index]
            )
        }
    }

    // MARK: One position

    /// Appends one position and returns its logits.
    public func forwardToken(_ token: Int, position: Int) throws -> [Float] {
        guard problems.isEmpty else {
            throw DeepSeekV41EngineError.modelNotRunnable(problems)
        }
        guard position >= 0, position < contextLength else {
            throw DeepSeekV41EngineError.contextTooLong(position + 1, contextLength)
        }
        guard cache.storedPositions == position else {
            throw DeepSeekV41EngineError.outOfOrderPosition(position, cache.storedPositions)
        }

        // The Engram layers hash the token stream, so the history is appended here
        // rather than recomputed per layer. It is cleared by `reset`, which is what
        // keeps one turn's n-grams out of the next one's.
        tokenHistory.append(Int32(truncatingIfNeeded: token))
        deadTokens.append(pendingDead)
        pendingDead = false

        // Measurement only (`recordsLayerGaps`): the position's own wall time beside
        // the layer records taken during it. A layer record explains a layer; this is
        // what says whether forty of them add up to the position they came from.
        let positionStarted = recordsLayerGaps ? DispatchTime.now().uptimeNanoseconds : 0
        if recordsLayerGaps {
            layerGaps.removeAll(keepingCapacity: true)
        }

        try encodeEmbedding(token)
        for layer in plan {
            try runLayer(layer, at: position)
        }
        try finishBlock()
        // Every buffer committed by this token, including the deferred experts
        // halves and the output head, has to be complete before the logits are read.
        try settlePending()
        if recordsLayerGaps {
            layerGapPositions.append(DeepSeekV41GapPositionSample(
                position: position,
                wallNanoseconds: DispatchTime.now().uptimeNanoseconds - positionStarted,
                layerCount: layerGaps.count
            ))
        }
        if recordsWalkTiming || recordsWalkStageTiming {
            recordWalkDeviceTiming()
            if recordsWalkTiming { walkTiming.positions += 1 }
        }
        if countsDispatches { dispatchCensusPositions += 1 }

        var logits = [Float](repeating: 0, count: config.vocabSize)
        let count = min(config.vocabSize, workspace.logits.length / MemoryLayout<Float>.stride)
        let pointer = workspace.logits.contents().assumingMemoryBound(to: Float.self)
        logits.withUnsafeMutableBufferPointer { destination in
            destination.baseAddress?.update(from: pointer, count: count)
        }
        cache.noteStored(position + 1)
        return logits
    }

    /// Appends one position whose residual input the caller supplies.
    ///
    /// The vision tower runs on the host, so an image span reaches this executor as
    /// one `[Float]` per position: the row is uploaded into the workspace's embedding
    /// slot and the streams are seeded from it, exactly where `encodeEmbedding` would
    /// have written the token lookup. `Model.merge_image_embeddings` does the same
    /// thing before the layers run, which is why a span position is a normal position
    /// in every other respect.
    ///
    /// The position is recorded DEAD for the Engram hashes rather than live: the
    /// reference excludes image positions from an n-gram, and a live one would hash
    /// pad rows into the residual at both memory layers.
    public func forwardEmbedding(
        _ embedding: [Float],
        token: Int,
        position: Int
    ) throws -> [Float] {
        guard problems.isEmpty else {
            throw DeepSeekV41EngineError.modelNotRunnable(problems)
        }
        guard position >= 0, position < contextLength else {
            throw DeepSeekV41EngineError.contextTooLong(position + 1, contextLength)
        }
        guard cache.storedPositions == position else {
            throw DeepSeekV41EngineError.outOfOrderPosition(position, cache.storedPositions)
        }
        guard embedding.count == shapes.hidden else {
            throw DeepSeekV41EngineError.embeddingWidthMismatch(
                expected: shapes.hidden, actual: embedding.count
            )
        }

        tokenHistory.append(Int32(truncatingIfNeeded: token))
        deadTokens.append(true)
        pendingDead = false

        let positionStarted = recordsLayerGaps ? DispatchTime.now().uptimeNanoseconds : 0
        if recordsLayerGaps {
            layerGaps.removeAll(keepingCapacity: true)
        }

        let commandBuffer = try makeCommandBuffer()
        let encoder = try makeEncoder(commandBuffer)
        // A host write into a shared buffer is not ordered against Metal work that
        // has not executed yet, so the upload goes first and the barrier after it is
        // what the seeding reads.
        embedding.withUnsafeBytes { source in
            guard let base = source.baseAddress else { return }
            workspace.hidden.contents().copyMemory(
                from: base, byteCount: shapes.hidden * MemoryLayout<Float>.stride
            )
        }
        encoder.memoryBarrier(scope: .buffers)
        try encodeStreamSeeding(encoder: encoder, count: 1)
        encoder.endEncoding()
        // Nothing reads the embedding on the host, so this does not wait: the first
        // layer's front half is ordered behind it on the same queue.
        try commit(commandBuffer, stage: "embedding (supplied row)", waiting: false)

        for layer in plan {
            try runLayer(layer, at: position)
        }
        try finishBlock()
        try settlePending()
        if recordsLayerGaps {
            layerGapPositions.append(DeepSeekV41GapPositionSample(
                position: position,
                wallNanoseconds: DispatchTime.now().uptimeNanoseconds - positionStarted,
                layerCount: layerGaps.count
            ))
        }
        if recordsWalkTiming || recordsWalkStageTiming {
            recordWalkDeviceTiming()
            if recordsWalkTiming { walkTiming.positions += 1 }
        }
        if countsDispatches { dispatchCensusPositions += 1 }

        var logits = [Float](repeating: 0, count: config.vocabSize)
        let count = min(config.vocabSize, workspace.logits.length / MemoryLayout<Float>.stride)
        let pointer = workspace.logits.contents().assumingMemoryBound(to: Float.self)
        logits.withUnsafeMutableBufferPointer { destination in
            destination.baseAddress?.update(from: pointer, count: count)
        }
        cache.noteStored(position + 1)
        return logits
    }

    /// Every hyper-connection copy of a position starts as that position's embedding
    /// (`Array(repeating: hidden, count: mult)`), and the stack's first collapse is
    /// the identity mix (`make_identity_pre_mix`).
    private func encodeStreamSeeding(encoder: MTLComputeCommandEncoder, count: Int) throws {
        try encodeClear(encoder, buffer: workspace.streams, count: count * mult * shapes.hidden)
        for index in 0..<count {
            for copy in 0..<mult {
                try encodeCopy(
                    encoder,
                    from: workspace.hidden,
                    to: workspace.streams,
                    count: shapes.hidden,
                    sourceByteOffset: workspace.slotOffset(index, width: shapes.hidden),
                    destinationByteOffset: workspace.slotOffset(
                        index, width: mult * shapes.hidden
                    ) + copy * shapes.hidden * MemoryLayout<Float>.stride
                )
            }
        }
        encoder.setComputePipelineState(pipelines.hcIdentityMix)
        var copies = UInt32(mult)
        encoder.setBytes(&copies, length: 4, index: 1)
        for index in 0..<count {
            encoder.setBuffer(
                workspace.hcMix,
                offset: workspace.slotOffset(index, width: mult),
                index: 0
            )
            dispatch(encoder, threads:
                MTLSize(width: mult, height: 1, depth: 1),
                threadsPerThreadgroup: threadgroup(mult)
            )
        }
        encoder.memoryBarrier(scope: .buffers)
    }

    // MARK: Block

    /// Embedding into `hidden`, then every hyper-connection stream starts as a copy
    /// of it (the reference's `Array(repeating: hidden, count: mult)`).
    /// Every position's embedding into its own slot, in one pass.
    ///
    /// `lookup_embeddings_bf16` already addresses a block: it reads
    /// `tokenIds[id / hiddenDim]`, so a grid `count` rows tall embeds a whole block
    /// with one dispatch.
    private func encodeEmbeddingBlock(
        _ tokens: [Int],
        startPosition: Int,
        embeddings: [Int: [Float]] = [:]
    ) throws {
        let count = tokens.count
        if countsDispatches { dispatchCensusStage = "embedding (block)" }
        // Every position's id goes into one entry of `tokenIDs`, and each dispatch
        // binds its own entry, so a block wider than the workspace would both write
        // past the buffer and bind an offset outside it (Metal refuses the second,
        // the first would corrupt the neighbouring allocation).
        let tokenCapacity = workspace.tokenIDs.length / MemoryLayout<UInt32>.stride
        guard count <= tokenCapacity else {
            throw DeepSeekV41EngineError.unsupportedStage(
                "embedding a \(count)-position block into the \(tokenCapacity) token ids "
                    + "the workspace holds"
            )
        }
        // A supplied row goes in from the host, so it is copied BEFORE this block's
        // command buffer exists: `forwardEmbedding` needs a barrier to order its
        // upload against work it has not committed, and here the copy simply precedes
        // every dispatch that reads the slot. The seeding below then starts the block's
        // streams from the row exactly as it would from a token lookup.
        for (index, row) in embeddings {
            row.withUnsafeBytes { source in
                guard let base = source.baseAddress else { return }
                workspace.hidden.contents().advanced(
                    by: workspace.slotOffset(index, width: shapes.hidden)
                ).copyMemory(from: base, byteCount: shapes.hidden * MemoryLayout<Float>.stride)
            }
        }
        let commandBuffer = try makeCommandBuffer()
        let encoder = try makeEncoder(commandBuffer)

        let tokenPointer = workspace.tokenIDs.contents().assumingMemoryBound(to: UInt32.self)
        for (index, token) in tokens.enumerated() {
            tokenPointer[index] = UInt32(max(0, token))
        }

        guard let embed = weights.tensor(.tokenEmbedding),
              let kernel = DeepSeekV41DevicePlan.embeddingKernel(
                tensor: embed,
                scale: weights.scaleTensor(.tokenEmbedding)
              ),
              let embedBuffer = shardBuffer(embed) else {
            throw DeepSeekV41EngineError.missingTensor("embed.weight")
        }
        var weightOffset = UInt64(embed.byteOffset)
        var hiddenDim = UInt32(shapes.hidden)

        for index in 0..<count {
            // An image position already holds its residual: the tower computed it, so
            // the embedding table has nothing to add.
            if embeddings[index] != nil { continue }
            let hiddenOffset = workspace.slotOffset(index, width: shapes.hidden)
            if kernel == DeepSeekV41Kernels.bf16Embedding {
                encoder.setComputePipelineState(pipelines.embeddingBF16)
                encoder.setBuffer(embedBuffer, offset: 0, index: 0)
                encoder.setBuffer(
                    workspace.tokenIDs, offset: index * MemoryLayout<UInt32>.stride, index: 1
                )
                encoder.setBuffer(workspace.hidden, offset: hiddenOffset, index: 2)
                encoder.setBytes(&weightOffset, length: 8, index: 3)
                encoder.setBytes(&hiddenDim, length: 4, index: 4)
            } else {
                guard let scale = weights.scaleTensor(.tokenEmbedding),
                      let scaleBuffer = shardBuffer(scale) else {
                    throw DeepSeekV41EngineError.missingTensor("embed.weight scale")
                }
                var scaleOffset = UInt64(scale.byteOffset)
                encoder.setComputePipelineState(pipelines.embeddingMXFP8)
                encoder.setBuffer(embedBuffer, offset: 0, index: 0)
                encoder.setBuffer(
                    workspace.tokenIDs, offset: index * MemoryLayout<UInt32>.stride, index: 1
                )
                encoder.setBuffer(workspace.hidden, offset: hiddenOffset, index: 2)
                encoder.setBuffer(scaleBuffer, offset: 0, index: 3)
                encoder.setBytes(&weightOffset, length: 8, index: 4)
                encoder.setBytes(&scaleOffset, length: 8, index: 5)
                encoder.setBytes(&hiddenDim, length: 4, index: 6)
            }
            dispatch(encoder, threads:
                MTLSize(width: shapes.hidden, height: 1, depth: 1),
                threadsPerThreadgroup: threadgroup(shapes.hidden)
            )
        }
        encoder.memoryBarrier(scope: .buffers)

        // Every hyper-connection copy of every position starts as that position's
        // embedding (`Array(repeating: hidden, count: mult)`), and the stack's first
        // collapse is the identity mix (`make_identity_pre_mix`).
        try encodeClear(encoder, buffer: workspace.streams, count: count * mult * shapes.hidden)
        for index in 0..<count {
            for copy in 0..<mult {
                try encodeCopy(
                    encoder,
                    from: workspace.hidden,
                    to: workspace.streams,
                    count: shapes.hidden,
                    sourceByteOffset: workspace.slotOffset(index, width: shapes.hidden),
                    destinationByteOffset: workspace.slotOffset(
                        index, width: mult * shapes.hidden
                    ) + copy * shapes.hidden * MemoryLayout<Float>.stride
                )
            }
        }
        // `dsv41_hc_identity_mix_f32` is one scalar thread, so each slot gets its
        // own dispatch rather than a grid height it would ignore.
        encoder.setComputePipelineState(pipelines.hcIdentityMix)
        var copies = UInt32(mult)
        for index in 0..<count {
            encoder.setBuffer(
                workspace.hcMix,
                offset: workspace.slotOffset(index, width: mult),
                index: 0
            )
            encoder.setBytes(&copies, length: 4, index: 1)
            dispatch(encoder, threads:
                MTLSize(width: mult, height: 1, depth: 1),
                threadsPerThreadgroup: threadgroup(mult)
            )
        }
        encoder.memoryBarrier(scope: .buffers)
        encoder.endEncoding()
        try commit(commandBuffer, stage: "embedding (block \(count))", waiting: false)
    }

    private func encodeEmbedding(_ token: Int) throws {
        if countsDispatches { dispatchCensusStage = "embedding" }
        let commandBuffer = try makeCommandBuffer()
        let encoder = try makeEncoder(commandBuffer)

        let tokenPointer = workspace.tokenIDs.contents().assumingMemoryBound(to: UInt32.self)
        tokenPointer[0] = UInt32(max(0, token))

        guard let embed = weights.tensor(.tokenEmbedding),
              let kernel = DeepSeekV41DevicePlan.embeddingKernel(
                tensor: embed,
                scale: weights.scaleTensor(.tokenEmbedding)
              ),
              let embedBuffer = shardBuffer(embed) else {
            throw DeepSeekV41EngineError.missingTensor("embed.weight")
        }
        var weightOffset = UInt64(embed.byteOffset)
        var hiddenDim = UInt32(shapes.hidden)

        if kernel == DeepSeekV41Kernels.bf16Embedding {
            encoder.setComputePipelineState(pipelines.embeddingBF16)
            encoder.setBuffer(embedBuffer, offset: 0, index: 0)
            encoder.setBuffer(workspace.tokenIDs, offset: 0, index: 1)
            encoder.setBuffer(workspace.hidden, offset: 0, index: 2)
            encoder.setBytes(&weightOffset, length: 8, index: 3)
            encoder.setBytes(&hiddenDim, length: 4, index: 4)
        } else {
            guard let scale = weights.scaleTensor(.tokenEmbedding),
                  let scaleBuffer = shardBuffer(scale) else {
                throw DeepSeekV41EngineError.missingTensor("embed.weight scale")
            }
            var scaleOffset = UInt64(scale.byteOffset)
            encoder.setComputePipelineState(pipelines.embeddingMXFP8)
            encoder.setBuffer(embedBuffer, offset: 0, index: 0)
            encoder.setBuffer(workspace.tokenIDs, offset: 0, index: 1)
            encoder.setBuffer(workspace.hidden, offset: 0, index: 2)
            encoder.setBuffer(scaleBuffer, offset: 0, index: 3)
            encoder.setBytes(&weightOffset, length: 8, index: 4)
            encoder.setBytes(&scaleOffset, length: 8, index: 5)
            encoder.setBytes(&hiddenDim, length: 4, index: 6)
        }
        dispatch(encoder, threads:
            MTLSize(width: shapes.hidden, height: 1, depth: 1),
            threadsPerThreadgroup: threadgroup(shapes.hidden)
        )
        encoder.memoryBarrier(scope: .buffers)

        // Every hyper-connection copy starts as this position's embedding
        // (`Array(repeating: hidden, count: mult)`), and the stack's first collapse
        // is the identity mix (`make_identity_pre_mix`), so the mix a forward pass
        // carries is reset here beside the streams it belongs to.
        try encodeClear(encoder, buffer: workspace.streams, count: mult * shapes.hidden)
        for copy in 0..<mult {
            try encodeCopy(
                encoder,
                from: workspace.hidden,
                to: workspace.streams,
                count: shapes.hidden,
                destinationByteOffset: copy * shapes.hidden * MemoryLayout<Float>.stride
            )
        }
        encoder.setComputePipelineState(pipelines.hcIdentityMix)
        encoder.setBuffer(workspace.hcMix, offset: 0, index: 0)
        var copies = UInt32(mult)
        encoder.setBytes(&copies, length: 4, index: 1)
        dispatch(encoder, threads:
            MTLSize(width: mult, height: 1, depth: 1),
            threadsPerThreadgroup: threadgroup(mult)
        )
        encoder.memoryBarrier(scope: .buffers)
        encoder.endEncoding()
        // Nothing reads the embedding on the host, so this does not wait: the first
        // layer's front half is ordered behind it on the same queue.
        try commit(commandBuffer, stage: "embedding", waiting: false)
    }

    /// The block's output: collapse the streams, final norm, head.
    ///
    /// `rows` runs the norm and the head over that many consecutive positions from
    /// `firstSlot`. A decode step and a plain prefill want one row, the last
    /// position; a capture wants every position of the block. The head is one
    /// dispatch even when it is several rows, because it projects `vocabSize` outputs
    /// per position and a per-position dispatch would read the same matrix once per
    /// row.
    private func finishBlock(firstSlot: Int = 0, rows: Int = 1) throws {
        let count = max(1, rows)
        let slot = max(0, firstSlot)
        let hiddenOffset = workspace.slotOffset(slot, width: shapes.hidden)
        let logitsOffset = workspace.slotOffset(slot, width: config.vocabSize)
        if countsDispatches { dispatchCensusStage = "output head" }
        let commandBuffer = try makeCommandBuffer()
        let encoder = try makeEncoder(commandBuffer)

        // `.collapseStreams` already collapsed the stack with the mix the last
        // block produced (`layer.hc_pre(h, pre_mix)`), and it wrote that vector into
        // `hidden`; this normalizes it and projects the head.
        try encodeNorm(
            encoder,
            input: workspace.hidden,
            gain: vectors.gain(.finalNorm, layer: nil, width: shapes.hidden),
            output: workspace.output,
            width: shapes.hidden,
            rows: count,
            inputByteOffset: hiddenOffset,
            outputByteOffset: hiddenOffset
        )
        encoder.memoryBarrier(scope: .buffers)

        let head = weights.tensor(.lmHead)
            ?? (config.tieWordEmbeddings ? weights.tensor(.tokenEmbedding) : nil)
        guard let head else { throw DeepSeekV41EngineError.missingTensor("head.weight") }
        try encodeGemv(
            encoder,
            weight: head,
            scale: weights.scaleTensor(.lmHead),
            inDim: shapes.hidden,
            outDim: config.vocabSize,
            input: workspace.output,
            output: workspace.logits,
            inputByteOffset: hiddenOffset,
            outputByteOffset: logitsOffset,
            rows: count,
            inputRowStride: shapes.hidden,
            outputRowStride: config.vocabSize
        )
        encoder.endEncoding()
        // The caller reads the logits, so this is where the token's queue catches up.
        try commit(commandBuffer, stage: "output head", waiting: false)
    }

    // MARK: One layer

    private func runLayer(_ layer: DeepSeekV41LayerPlan, at position: Int) throws {
        let measuring = recordsWalkTiming
        let gapMeasuring = recordsLayerGaps
        let started = measuring ? DispatchTime.now().uptimeNanoseconds : 0
        // Engram rows are host reads, so they are issued before the layer's command
        // buffer exists rather than in the middle of an encode. Each table has its
        // own staging block, so this read cannot land under a kernel that is still
        // reading another table's rows.
        if layer.engramTable != nil {
            try readEngramRows(layer: layer)
        }

        // `recordsWalkStageTiming` gives every stage its own command buffer, the way
        // the block path's `recordsStageTiming` does: the submission order on the queue
        // is unchanged, so every hazard is protected exactly as before, while each
        // stage reports its own device window. It is a layout flag, not a work flag.
        let splittingStages = recordsWalkStageTiming
        var frontBuffers: [MTLCommandBuffer] = []
        var frontBuffer = try makeCommandBuffer()
        var frontEncoder = try makeEncoder(frontBuffer)
        var frontEncoderOpen = true
        var indexerWaits: UInt64 = 0
        for (index, stage) in DeepSeekV41DevicePlan.frontHalf.enumerated() {
            try encode(
                stage,
                layer: layer,
                position: position,
                encoder: frontEncoder
            )
            // The indexer's selection is a HOST value: the scores have to come back
            // before the gather can bind the rows they name, so the dense half stops
            // here rather than carrying the gather in the same submission.
            let splitsForIndexer = stage == .indexer && layer.ownsCompressedIndex
            guard splittingStages || splitsForIndexer else { continue }
            frontEncoder.endEncoding()
            frontEncoderOpen = false
            let splitEncoded = measuring ? DispatchTime.now().uptimeNanoseconds : 0
            if splittingStages {
                try commit(
                    frontBuffer,
                    stage: "layer \(layer.index) \(stage.rawValue)",
                    waiting: false
                )
            } else {
                try commit(frontBuffer, stage: "layer \(layer.index) indexer")
            }
            if measuring || splittingStages {
                if splittingStages {
                    walkBuffers.append((
                        buffer: frontBuffer, isMixture: false, stage: stage.rawValue
                    ))
                } else {
                    // The split's wait is a second round trip inside the dense half, so
                    // it is kept out of the encode bucket rather than counted as the
                    // host's own work.
                    indexerWaits += DispatchTime.now().uptimeNanoseconds - splitEncoded
                    walkBuffers.append((buffer: frontBuffer, isMixture: false, stage: nil))
                }
            }
            frontBuffers.append(frontBuffer)
            if splitsForIndexer {
                // The score readback needs everything committed so far retired. The
                // single-buffer layout waited on its own commit above; the split
                // layout has one buffer per stage, so it waits here and books the time
                // the same way.
                if splittingStages {
                    let before = measuring ? DispatchTime.now().uptimeNanoseconds : 0
                    try settlePending()
                    if measuring {
                        indexerWaits += DispatchTime.now().uptimeNanoseconds - before
                    }
                }
                let selectionStart = measuring ? DispatchTime.now().uptimeNanoseconds : 0
                try readIndexSelections(layer: layer, startPosition: position, count: 1)
                if measuring {
                    walkTiming.indexerSelectNanoseconds += DispatchTime.now().uptimeNanoseconds
                        - selectionStart
                }
            }
            if index + 1 < DeepSeekV41DevicePlan.frontHalf.count {
                frontBuffer = try makeCommandBuffer()
                frontEncoder = try makeEncoder(frontBuffer)
                frontEncoderOpen = true
            }
        }
        if frontEncoderOpen { frontEncoder.endEncoding() }
        let frontEncoded = (measuring || gapMeasuring)
            ? DispatchTime.now().uptimeNanoseconds : 0
        // The routing readback below needs this half finished on the host. It also
        // drains the previous layer's expert half, which is what makes the arena
        // slots free to overwrite: a pread here can never land under a kernel that
        // is still reading the slot it replaces.
        if splittingStages {
            // Every stage was submitted without waiting, so this is that one wait.
            try settlePending()
        } else {
            try commit(frontBuffer, stage: "layer \(layer.index) attention")
            frontBuffers.append(frontBuffer)
        }

        // The dense half is drained above, so its device window is final: this is the
        // moment the GPU became free for the expert half. The split layout's dense half
        // is many buffers, so it is the first one's start to the last one's end; the
        // single-buffer layout keeps the window of the one that carried the readback.
        let windowStart = splittingStages ? frontBuffers.first : frontBuffers.last
        let frontStart = (measuring || gapMeasuring)
            ? UInt64((windowStart?.gpuStartTime ?? 0) * 1_000_000_000) : 0
        let frontEnd = (measuring || gapMeasuring)
            ? UInt64((frontBuffers.last?.gpuEndTime ?? 0) * 1_000_000_000) : 0

        // The mixture binds per-expert byte offsets, which are host values.
        let streamedBefore = gapMeasuring ? streamerCounters() : nil
        let routingStarted = gapMeasuring ? DispatchTime.now().uptimeNanoseconds : 0
        let routing = readRouting()
        let routingEnded = gapMeasuring ? DispatchTime.now().uptimeNanoseconds : 0
        let fillStarted = (measuring || gapMeasuring)
            ? DispatchTime.now().uptimeNanoseconds : 0

        // Filled from disk before the expert half is encoded, so the kernels read
        // the slots rather than faulting the shard mapping a page at a time.
        //
        // `gatesMixtureOnExpertFill` splits that in two. PLACEMENT resolves every
        // binding the expert half needs, so the half is encoded and committed against
        // the slots below; only then does the read run, and the commit is gated on the
        // event the read signals. The GPU is therefore parked on the work when the last
        // byte lands instead of being handed it afterwards (`#65`).
        var residents: [DeepSeekV41ResidentExpert]?
        var pendingFill: DeepSeekV41ExpertStreamer.DeepSeekV41PendingFill?
        let gating = gatesMixtureOnExpertFill && !splittingStages
            && makeExpertGate() != nil
        if let streamer, !routing.expertIDs.isEmpty {
            if gating {
                let placed = try streamer.placeResident(
                    layer: layer.index, experts: routing.expertIDs
                )
                residents = placed.residents
                pendingFill = placed
            } else {
                residents = try streamer.ensureResident(
                    layer: layer.index,
                    experts: routing.expertIDs
                )
            }
        }
        let placedAt = (measuring || gapMeasuring)
            ? DispatchTime.now().uptimeNanoseconds : 0
        var filled = (measuring || gapMeasuring) && pendingFill == nil
            ? DispatchTime.now().uptimeNanoseconds : 0
        var streamedAfter = gapMeasuring ? streamerCounters() : nil

        var probes: [(buffer: MTLCommandBuffer, commitNanoseconds: UInt64)] = []
        if gapMeasuring, recordsMixtureStartProbe {
            probes = try commitMixtureStartProbes(residents: residents)
        }

        // The layout flag splits this half too, which is the only way to say whether a
        // position's mixture is its routed experts or its shared one: they are separate
        // stages in one submission otherwise.
        var mixtureBuffers: [MTLCommandBuffer] = []
        var mixtureBuffer = try makeCommandBuffer()
        // The gate goes in BEFORE the first encoder, because that is the only place it
        // holds: `encodeWaitForEvent` orders everything encoded AFTER it in the buffer,
        // so a wait encoded at the end of an encoder sequence would leave every dispatch
        // in front of it free to read slots the fill has not written yet (`#65`).
        if pendingFill != nil, let gate = expertGateEvent {
            expertGateValue += 1
            mixtureBuffer.encodeWaitForEvent(gate, value: expertGateValue)
        }
        var mixtureEncoder = try makeEncoder(mixtureBuffer)
        var mixtureEncoderOpen = true
        for (index, stage) in DeepSeekV41DevicePlan.backHalf.enumerated() {
            try encode(
                stage,
                layer: layer,
                position: position,
                encoder: mixtureEncoder,
                routing: routing,
                residents: residents
            )
            guard splittingStages else { continue }
            mixtureEncoder.endEncoding()
            mixtureEncoderOpen = false
            try commit(
                mixtureBuffer,
                stage: "layer \(layer.index) \(stage.rawValue)",
                waiting: false,
                mixture: true
            )
            if measuring || splittingStages {
                walkBuffers.append((
                    buffer: mixtureBuffer, isMixture: true, stage: stage.rawValue
                ))
            }
            mixtureBuffers.append(mixtureBuffer)
            if index + 1 < DeepSeekV41DevicePlan.backHalf.count {
                mixtureBuffer = try makeCommandBuffer()
                mixtureEncoder = try makeEncoder(mixtureBuffer)
                mixtureEncoderOpen = true
            }
        }
        if mixtureEncoderOpen { mixtureEncoder.endEncoding() }
        let mixtureEncoded = (measuring || gapMeasuring)
            ? DispatchTime.now().uptimeNanoseconds : 0
        // No readback of this half exists, so it is only ordered: the next layer's
        // front half commits behind it on the same queue. When the fill is deferred the
        // gate encoded at the head of this buffer is the ONLY thing ordering these
        // kernels against the bytes they read.
        if !splittingStages {
            try commit(
                mixtureBuffer,
                stage: "layer \(layer.index) experts",
                waiting: false,
                mixture: true
            )
            mixtureBuffers.append(mixtureBuffer)
        }
        // Now the bytes. The gate fires on every path, including a failed read: a
        // committed buffer waiting on an event that never signals would stop the queue.
        if let fill = pendingFill {
            defer { expertGateEvent?.signaledValue = expertGateValue }
            try fill.read()
            if measuring || gapMeasuring {
                filled = DispatchTime.now().uptimeNanoseconds
            }
            if gapMeasuring { streamedAfter = streamerCounters() }
        }
        // The buffer whose completion closes the layer's hand-off record: the one that
        // carries the last stage of the expert half, whichever layout built it.
        let mixtureTail = mixtureBuffers.last ?? mixtureBuffer

        if gapMeasuring {
            pendingLayerGaps[ObjectIdentifier(mixtureTail)] = PendingLayerGap(
                layer: layer.index,
                position: position,
                frontWindowStartNanoseconds: frontStart,
                frontWindowEndNanoseconds: frontEnd,
                commitNanoseconds: lastCommitNanoseconds,
                fillBytes: (streamedAfter?.bytes ?? 0) - (streamedBefore?.bytes ?? 0),
                fillMisses: (streamedAfter?.misses ?? 0) - (streamedBefore?.misses ?? 0),
                fillSlotsAllocated: (streamedAfter?.slots ?? 0) - (streamedBefore?.slots ?? 0),
                fillReadSeconds: (streamedAfter?.reading ?? 0) - (streamedBefore?.reading ?? 0),
                fillPlacementSeconds: (streamedAfter?.placing ?? 0)
                    - (streamedBefore?.placing ?? 0),
                fillPrepareSeconds: (streamedAfter?.preparing ?? 0)
                    - (streamedBefore?.preparing ?? 0),
                fillAllocateSeconds: (streamedAfter?.allocating ?? 0)
                    - (streamedBefore?.allocating ?? 0),
                fillWireSeconds: (streamedAfter?.wiring ?? 0)
                    - (streamedBefore?.wiring ?? 0),
                routingNanoseconds: routingEnded - routingStarted,
                mixtureEncodeNanoseconds: pendingFill == nil
                    ? mixtureEncoded - filled
                    : mixtureEncoded - placedAt,
                expertCount: routing.expertIDs.count,
                compressed: layer.compressRatio > 1,
                probes: probes
            )
        }

        if measuring {
            // The indexer split's wait is measured inside the encode loop, so it is
            // removed here rather than being counted as the host's own work.
            walkTiming.frontEncodeNanoseconds += (frontEncoded - started) - indexerWaits
            walkTiming.indexerWaitNanoseconds += indexerWaits
            walkTiming.frontWaitNanoseconds += fillStarted - frontEncoded
            if pendingFill == nil {
                walkTiming.expertFillNanoseconds += filled - fillStarted
                walkTiming.mixtureEncodeNanoseconds += mixtureEncoded - filled
            } else {
                // The gate puts the encode IN FRONT of the read, so the fill bucket is
                // placement + read and the encode bucket runs from placement's end to the
                // commit. The two still tile the same interval, so a gated arm and a
                // control arm stay comparable bucket by bucket.
                walkTiming.expertFillNanoseconds += (placedAt - fillStarted)
                    + (filled - mixtureEncoded)
                walkTiming.mixtureEncodeNanoseconds += mixtureEncoded - placedAt
            }
            walkTiming.layers += 1
        }
        if !splittingStages, measuring {
            // Both halves already appended one buffer per stage as they committed it,
            // so the single-buffer layout is the only one that collects its two here.
            walkBuffers.append((buffer: frontBuffer, isMixture: false, stage: nil))
            walkBuffers.append((buffer: mixtureTail, isMixture: true, stage: nil))
        }
    }

    /// Sums the device windows of every walk buffer committed since the last settle.
    ///
    /// Called after `settlePending`, because `gpuStartTime`/`gpuEndTime` are only
    /// meaningful once a buffer has finished. A buffer that started early because the
    /// queue was still draining the previous layer reports its own window, which is
    /// exactly the attribution a host-side wait cannot give.
    private func recordWalkDeviceTiming() {
        let stageMeasuring = recordsWalkStageTiming
        for entry in walkBuffers {
            let start = entry.buffer.gpuStartTime
            let end = entry.buffer.gpuEndTime
            guard end > start else {
                // In the split layout a stage with nothing to dispatch (an `.engram` on
                // a layer with no table, an `.indexer` on a layer with no compressed
                // index) commits an empty buffer, whose window is absent. That is not a
                // missing measurement, so only a buffer that carries a whole half counts
                // as one.
                if recordsWalkTiming, entry.stage == nil {
                    if entry.isMixture {
                        walkTiming.mixtureUnwindowedBuffers += 1
                    } else {
                        walkTiming.frontUnwindowedBuffers += 1
                    }
                }
                continue
            }
            let nanoseconds = UInt64((end - start) * 1_000_000_000)
            if recordsWalkTiming {
                if entry.isMixture {
                    walkTiming.mixtureDeviceNanoseconds += nanoseconds
                } else {
                    walkTiming.frontDeviceNanoseconds += nanoseconds
                }
            }
            // The same window, divided by stage instead of by half. Both totals cover
            // exactly the buffers of one position, so their sums must agree.
            if stageMeasuring, let stage = entry.stage {
                walkStageTiming[stage, default: 0] += nanoseconds
            }
        }
        if stageMeasuring { walkStagePositions += 1 }
        if recordsWalkTimeline, walkTimelinePositions < walkTimelineLimit {
            for entry in walkBuffers {
                guard let recorded = walkTimelineCommits[ObjectIdentifier(entry.buffer)]
                else { continue }
                walkTimeline.append(DeepSeekV41WalkTimelineEntry(
                    stage: recorded.stage,
                    commitNanoseconds: recorded.commit,
                    waitBeginNanoseconds: recorded.waitBegin,
                    waitEndNanoseconds: recorded.waitEnd,
                    windowStartNanoseconds: entry.buffer.gpuStartTime > 0
                        ? UInt64(entry.buffer.gpuStartTime * 1_000_000_000) : 0,
                    windowEndNanoseconds: entry.buffer.gpuEndTime > 0
                        ? UInt64(entry.buffer.gpuEndTime * 1_000_000_000) : 0
                ))
            }
            walkTimelinePositions += 1
            walkTimelineCommits.removeAll(keepingCapacity: true)
        }
        walkBuffers.removeAll(keepingCapacity: true)
    }

    /// Every stage the shared pipeline lists. Exhaustive on purpose: a stage added
    /// to `DeepSeekV41ForwardStages` fails to compile here rather than being
    /// silently skipped on device.
    private func encode(
        _ stage: DeepSeekV41ForwardStages.Stage,
        layer: DeepSeekV41LayerPlan,
        position: Int,
        encoder: MTLComputeCommandEncoder,
        routing: DeepSeekV41Routing? = nil,
        residents: [DeepSeekV41ResidentExpert]? = nil
    ) throws {
        let index = layer.index
        let shape = DeepSeekV41AttentionShape.make(config: config, layer: layer)
        if countsDispatches { dispatchCensusStage = stage.rawValue }

        switch stage {
        case .hcAttentionCoefficients:
            if let probe = parityProbes.beforeAttention {
                try encodeCopy(
                    encoder, from: workspace.streams, to: probe, count: mult * shapes.hidden
                )
            }
            try encodeDraftInput(encoder, layer: index, position: position)
            try encodeHyperConnectionCoefficients(
                encoder,
                layer: index,
                function: .hcAttnFn,
                base: .hcAttnBase,
                scale: .hcAttnScale,
                pre: workspace.hcAttentionPre,
                post: workspace.hcAttentionPost,
                comb: workspace.hcAttentionComb
            )

        case .mixAttentionStreams:
            // The sub-layer reads the stack collapsed with the mix the PREVIOUS
            // sub-layer produced. `hc_pre` also snapshots the block input, because
            // `hc_post` mixes it back in and cannot read the streams in place.
            try encodeHyperConnectionPre(
                encoder,
                mix: workspace.hcMix,
                output: workspace.normed,
                snapshotting: true
            )

        case .attnNorm:
            try encodeNorm(
                encoder,
                input: workspace.normed,
                gain: vectors.gain(.attnNorm, layer: index, width: shapes.hidden),
                output: workspace.normed,
                width: shapes.hidden
            )

        case .queryDown:
            // A checkpoint with no `wq_a` feeds the normed hidden state straight to
            // `wq_b`, which is what the reference does when the down projection is
            // absent.
            if config.qLoraRank > 0, let down = weights.tensor(.attnWqA, layer: index) {
                try encodeGemv(
                    encoder,
                    weight: down,
                    scale: weights.scaleTensor(.attnWqA, layer: index),
                    inDim: shapes.hidden,
                    outDim: max(1, config.qLoraRank),
                    input: workspace.normed,
                    output: workspace.reduced
                )
            }

        case .queryNorm:
            // A rank-normed down projection only exists with a rank; a checkpoint
            // that publishes the norm without `wq_a` still runs the norm (with a
            // ones gain, because the reference treats a gain whose width disagrees
            // with the input as absent).
            if config.qLoraRank > 0 {
                let hasDown = weights.tensor(.attnWqA, layer: index) != nil
                let width = hasDown ? max(1, config.qLoraRank) : shapes.hidden
                try encodeNorm(
                    encoder,
                    input: hasDown ? workspace.reduced : workspace.normed,
                    gain: vectors.gain(.attnWqANorm, layer: index, width: width),
                    output: hasDown ? workspace.reduced : workspace.normed,
                    width: width
                )
            }

        case .queryUp:
            let hasDown = config.qLoraRank > 0 && weights.tensor(.attnWqA, layer: index) != nil
            guard let up = weights.tensor(.attnWqB, layer: index) else {
                throw DeepSeekV41EngineError.missingTensor("attn.wq_b")
            }
            try encodeGemv(
                encoder,
                weight: up,
                scale: weights.scaleTensor(.attnWqB, layer: index),
                inDim: hasDown ? max(1, config.qLoraRank) : shapes.hidden,
                outDim: shapes.queryWidth,
                input: hasDown ? workspace.reduced : workspace.normed,
                output: workspace.query
            )

        case .ropeQuery:
            try encodeRope(
                encoder,
                vector: workspace.query,
                rowWidth: shapes.queryWidth,
                headDim: shape.qkHeadDim,
                sliceStart: shape.queryRopeStart,
                sliceLength: shape.queryRopeWidth,
                table: layer.ropeTable,
                latent: false,
                position: position
            )

        case .latentProject:
            guard let wkv = weights.tensor(.attnWkv, layer: index) else {
                throw DeepSeekV41EngineError.missingTensor("attn.wkv")
            }
            try encodeGemv(
                encoder,
                weight: wkv,
                scale: weights.scaleTensor(.attnWkv, layer: index),
                inDim: shapes.hidden,
                outDim: shapes.latentWidth,
                input: workspace.normed,
                output: workspace.latent
            )

        case .latentNorm:
            try encodeNorm(
                encoder,
                input: workspace.latent,
                gain: vectors.gain(.attnKvNorm, layer: index, width: shapes.latentWidth),
                output: workspace.latent,
                width: shapes.latentWidth
            )

        case .ropeLatent:
            try encodeRope(
                encoder,
                vector: workspace.latent,
                rowWidth: shapes.latentWidth,
                headDim: 0,
                sliceStart: shape.latentRopeStart,
                sliceLength: shape.latentRopeWidth,
                table: layer.ropeTable,
                latent: true,
                position: position
            )

        case .indexer:
            try encodeIndexerStage(
                layer: layer,
                startPosition: position,
                count: 1,
                encoder: encoder,
                shape: shape
            )

        case .writeLatent:
            try encodeStore(
                encoder,
                latent: workspace.latent,
                cacheBuffer: cache.windowBuffer,
                byteOffset: DeepSeekV41CacheAddressing.windowByteOffset(
                    layer: index,
                    position: position,
                    layout: cache.layout
                ) ?? -1,
                physicalRow: 0
            )

        case .compressPool:
            // Both run inside `.indexer`: the pool has to precede the selection.
            break

        case .attention:
            try encodeAttention(layer: layer, position: position, encoder: encoder, shape: shape)

        case .ropeOutput:
            // The keys stay in the cache rotated, so the output's rope payload comes
            // back out here, before the projection. Skipping this feeds rotated values
            // into `attn.wo_a`, which is the shape of bug a parity test cannot see.
            if shape.outputCarriesRope {
                try encodeRope(
                    encoder,
                    vector: workspace.attentionOut,
                    rowWidth: shapes.attentionOutputWidth,
                    headDim: shape.vHeadDim,
                    sliceStart: shape.outputRopeStart,
                    sliceLength: shape.latentRopeWidth,
                    table: layer.ropeTable,
                    latent: true,
                    position: position,
                    inverse: true
                )
            }
        case .outputDown:
            if config.oLoraRank > 0, let down = weights.tensor(.attnWoA, layer: index) {
                try encodeBlockDiagonalProjection(
                    encoder,
                    weight: down,
                    scale: weights.scaleTensor(.attnWoA, layer: index),
                    groups: shape.outputGroups,
                    inDim: shapes.attentionOutputWidth,
                    // `outDim` is the CONCATENATED total, `groups * o_lora_rank`,
                    // and `inDim` is the width of all the heads: the published
                    // matrix is `groups` blocks stacked along the rows, each
                    // `heads * head_dim / groups` columns wide. Passing the
                    // per-group rank here splits the rows a second time, so every
                    // group reads a quarter of its own rows and writes them at a
                    // quarter of the stride.
                    outDim: shapes.outputReducedWidth,
                    input: workspace.attentionOut,
                    output: workspace.reduced
                )
            }

        case .outputUp:
            guard let up = weights.tensor(.attnWoB, layer: index) else {
                throw DeepSeekV41EngineError.missingTensor("attn.wo_b")
            }
            let hasDown = config.oLoraRank > 0 && weights.tensor(.attnWoA, layer: index) != nil
            // `wo_b` reads the CONCATENATED groups, so its input width is
            // `o_groups * o_lora_rank`, not the per-group rank.
            let reducedWidth = hasDown ? shapes.outputReducedWidth : shapes.attentionOutputWidth
            try encodeGemv(
                encoder,
                weight: up,
                scale: weights.scaleTensor(.attnWoB, layer: index),
                inDim: reducedWidth,
                outDim: shapes.hidden,
                input: hasDown ? workspace.reduced : workspace.attentionOut,
                output: workspace.output
            )

        case .writeAttentionStreams:
            try encodeHyperConnectionPost(
                encoder,
                output: workspace.output,
                gains: workspace.hcAttentionPost,
                comb: workspace.hcAttentionComb
            )
            if let probe = parityProbes.afterAttention {
                try encodeCopy(
                    encoder, from: workspace.streams, to: probe, count: mult * shapes.hidden
                )
            }

        case .hcFFNCoefficients:
            try encodeHyperConnectionCoefficients(
                encoder,
                layer: index,
                function: .hcFfnFn,
                base: .hcFfnBase,
                scale: .hcFfnScale,
                pre: workspace.hcFFNPre,
                post: workspace.hcFFNPost,
                comb: workspace.hcFFNComb
            )

        case .mixFFNStreams:
            // The feed-forward reads its stack collapsed with ATTENTION's `pre`.
            try encodeHyperConnectionPre(
                encoder,
                mix: workspace.hcAttentionPre,
                output: workspace.normed,
                snapshotting: true
            )

        case .ffnNorm:
            try encodeNorm(
                encoder,
                input: workspace.normed,
                gain: vectors.gain(.ffnNorm, layer: index, width: shapes.hidden),
                output: workspace.normed,
                width: shapes.hidden
            )

        case .engram:
            try encodeEngram(encoder, layer: layer)

        case .router:
            guard let gate = weights.tensor(.routerWeight, layer: index) else {
                throw DeepSeekV41EngineError.missingTensor("ffn.gate")
            }
            for _ in 0..<max(1, routerProjectionRepeats) {
                try encodeGemv(
                    encoder,
                    weight: gate,
                    scale: weights.scaleTensor(.routerWeight, layer: index),
                    inDim: shapes.hidden,
                    outDim: config.numRoutedExperts,
                    input: workspace.normed,
                    output: workspace.routerLogits
                )
            }
            encoder.memoryBarrier(scope: .buffers)
            try encodeRouter(encoder, layer: index)

        case .sharedExpert:
            try encodeSharedExpert(layer: index, encoder: encoder)
            // The one place a shared expert's own arithmetic can be read back without
            // moving a probe into `encodeSharedExpert`: the fused pair ends with a
            // buffer barrier, so a copy here sees what it wrote and nothing else.
            if parityProbes.sharedExpertCaptureLayer == index,
               parityProbes.ffnNormed != nil || parityProbes.sharedIntermediate != nil {
                if let probe = parityProbes.ffnNormed {
                    try encodeCopy(
                        encoder,
                        from: workspace.normed,
                        to: probe,
                        count: shapes.hidden
                    )
                }
                if let probe = parityProbes.sharedIntermediate {
                    try encodeCopy(
                        encoder,
                        from: workspace.sharedIntermediate,
                        to: probe,
                        count: shapes.sharedIntermediate
                    )
                }
            }

        case .routedExperts:
            try encodeRoutedExperts(
                layer: index, encoder: encoder, routing: routing, residents: residents
            )

        case .writeFFNStreams:
            try encodeHyperConnectionPost(
                encoder,
                output: workspace.moeOut,
                gains: workspace.hcFFNPost,
                comb: workspace.hcFFNComb
            )
            // Whatever this feed-forward decided is what the NEXT layer's attention
            // collapses with, and after the last layer what the head collapses with
            // (`Transformer.forward` returns `ffn_pre` up the stack). That is one
            // coefficient per copy, which is all `hcMix` holds; copying `mixCount`
            // floats read past the split's `pre` section and into `hcMix`'s other
            // positions.
            try encodeCopy(
                encoder, from: workspace.hcFFNPre, to: workspace.hcMix, count: mult
            )

        case .collapseStreams:
            // The block collapses once, after the last layer, so a later stage can
            // never observe a half-collapsed state; `finishBlock` then normalizes and
            // projects this vector.
            try encodeHyperConnectionPre(
                encoder,
                mix: workspace.hcMix,
                output: workspace.hidden,
                snapshotting: false
            )
        }
        // Measurement only: the census and the injected no-ops are both keyed on the
        // stage name set above, so they see exactly the dispatches this stage issued.
        try injectProbeDispatches(encoder)
    }

    // MARK: Engram stage

    /// Preads one position's Engram rows into the owning table's staging block.
    ///
    /// A position reads `(max_ngram_size - 1) * n_heads` rows of ~264 bytes, which
    /// is why the whole batch goes out at once: 24 serial small reads would spend
    /// the decode step waiting on seek latency instead of using queue depth.
    ///
    /// A dead position reads nothing: `Engram.forward` zeroes the gate wherever
    /// `token_mask` is false, so the residual passes through untouched rather than
    /// taking pad rows into the stream.
    private func readEngramRows(
        layer: DeepSeekV41LayerPlan,
        position: Int? = nil,
        positionSlot: Int = 0
    ) throws {
        guard !skipEngram, let table = layer.engramTable else { return }
        // A walk reads the newest position; a block names the one it is on, because
        // the whole block's tokens are already in the history.
        let end = position.map { min($0 + 1, tokenHistory.count) } ?? tokenHistory.count
        guard end > 0 else { return }
        guard deadTokens[..<end].last != true else { return }
        guard table >= 0, table < engramSlots.count else {
            throw DeepSeekV41EngineError.unsupportedStage("engram table \(table)")
        }
        let slot = engramSlots[table]
        guard let reader = engramReaders[layer.index],
              let layout = engramLayouts[layer.index],
              let tokenMap = engramTokenMap else {
            throw DeepSeekV41EngineError.missingTensor("engram.embed (layer \(layer.index))")
        }
        let requests = DeepSeekV41Engram.rowRequests(
            layer: layer.index,
            history: Array(tokenHistory[0..<end]),
            dead: Array(deadTokens[0..<end]),
            tokenMap: tokenMap,
            layout: layout
        )
        // The staging block is exactly one position's rows, so a request set of any
        // other size would write past it. That can only mean the plan and the
        // layout disagree about the table, which is a load-time defect the caller
        // must not discover as a heap overflow.
        guard requests.count == slot.columns else {
            throw DeepSeekV41EngineError.unsupportedStage(
                "engram rows for layer \(layer.index): \(requests.count) of \(slot.columns) columns"
            )
        }
        let destination = workspace.engramRaw.contents()
            .advanced(by: slot.rawBytes(atPositionSlot: positionSlot))
        try reader.readRows(requests, into: destination)
    }

    /// The Engram write: `wkv` over the retrieved rows, then the gate into the
    /// residual.
    ///
    /// This is `Engram.forward` end to end. The rows concatenate into one
    /// `columns * head_dim` vector, `engram.wkv` turns it into one key per
    /// hyper-connection copy followed by the one value every copy shares, and the
    /// gate kernel mixes the value into each copy by how well that copy matches its
    /// own key.
    ///
    /// No output projection follows, because the value is already `hidden` wide.
    /// The stage runs at the TOP of the layer (first in the pipeline), before the
    /// attention sub-layer reads the residual, which is where `Model.forward` calls
    /// `layer.engram(h, ...)`.
    private func encodeEngram(
        _ encoder: MTLComputeCommandEncoder,
        layer: DeepSeekV41LayerPlan,
        slot: Int = 0,
        position: Int? = nil
    ) throws {
        guard !skipEngram, let table = layer.engramTable else { return }
        // A walk names no position and reads the one it is on; a block names each
        // position it carries, because a batched image span holds both dead and live
        // positions in the same command buffer.
        if let position {
            guard deadTokens.indices.contains(position), deadTokens[position] != true else {
                return
            }
        } else {
            guard deadTokens.last != true else { return }
        }
        guard table >= 0, table < engramSlots.count else {
            throw DeepSeekV41EngineError.unsupportedStage("engram table \(table)")
        }
        // The staging block is the TABLE's, not this position's slot index: the two
        // Engram layers are far apart in the stack and each owns its own block.
        let staging = engramSlots[table]
        guard staging.columns > 0, staging.headDimension > 0 else { return }
        guard let wkv = weights.tensor(.engramWkv, layer: layer.index) else {
            throw DeepSeekV41EngineError.missingTensor("engram.wkv")
        }

        var rowCount = UInt32(staging.columns)
        var headDimension = UInt32(staging.headDimension)
        encoder.setComputePipelineState(pipelines.engramDequantRows)
        encoder.setBuffer(
            workspace.engramRaw, offset: staging.rawBytes(atPositionSlot: slot), index: 0
        )
        encoder.setBuffer(
            workspace.engramValues, offset: staging.valueBytes(atPositionSlot: slot), index: 1
        )
        encoder.setBytes(&rowCount, length: 4, index: 2)
        encoder.setBytes(&headDimension, length: 4, index: 3)
        dispatch(encoder, threads:
            MTLSize(width: staging.headDimension, height: staging.columns, depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: threadgroup(staging.headDimension).width, height: 1, depth: 1
            )
        )
        encoder.memoryBarrier(scope: .buffers)

        // `kv.split([hc_mult * dim, dim])` is the GEMV's own row order, so the one
        // projection covers both halves.
        try encodeGemv(
            encoder,
            weight: wkv,
            scale: weights.scaleTensor(.engramWkv, layer: layer.index),
            inDim: staging.flatWidth,
            outDim: shapes.hidden * (mult + 1),
            input: workspace.engramValues,
            output: workspace.engramKV,
            inputByteOffset: staging.valueBytes(atPositionSlot: slot),
            outputByteOffset: workspace.slotOffset(slot, width: shapes.hidden * (mult + 1))
        )

        // `q_weight * k_weight`, elementwise per copy. Both are ones-initialized
        // parameters in the checkpoint and the reference treats an absent pair as
        // "no reweighting", so a missing one binds an explicit ones vector rather
        // than leaving the slot unbound: Metal leaves an unbound slot undefined,
        // and the kernel's `nullptr` test would not catch that.
        let weightWidth = shapes.hidden * mult
        let query: MTLBuffer
        let key: MTLBuffer
        if let storedQuery = vectors.buffer(.engramQuery, layer: layer.index),
           let storedKey = vectors.buffer(.engramKey, layer: layer.index) {
            query = storedQuery
            key = storedKey
        } else {
            guard let identity = vectors.constant(1, count: weightWidth) else {
                throw DeepSeekV41EngineError.allocationFailed("the Engram weight identity")
            }
            query = identity
            key = identity
        }
        try dispatchEngramGate(encoder, dim: shapes.hidden, query: query, key: key, slot: slot)
    }

    /// One threadgroup per hyper-connection copy: the score is a reduction over the
    /// whole stream before the value can be written back.
    private func dispatchEngramGate(
        _ encoder: MTLComputeCommandEncoder,
        dim: Int,
        query: MTLBuffer,
        key: MTLBuffer,
        slot: Int = 0
    ) throws {
        guard dim > 0 else { return }
        var width = UInt32(dim)
        var streams = UInt32(mult)
        var epsilon = config.rmsNormEps
        encoder.setComputePipelineState(pipelines.engramGate)
        encoder.setBuffer(
            workspace.streams,
            offset: workspace.slotOffset(slot, width: mult * dim),
            index: 0
        )
        encoder.setBuffer(
            workspace.engramKV,
            offset: workspace.slotOffset(slot, width: dim * (mult + 1)),
            index: 1
        )
        encoder.setBuffer(query, offset: 0, index: 2)
        encoder.setBuffer(key, offset: 0, index: 3)
        encoder.setBuffer(
            workspace.engramGates, offset: workspace.slotOffset(slot, width: mult), index: 4
        )
        encoder.setBytes(&width, length: 4, index: 5)
        encoder.setBytes(&streams, length: 4, index: 6)
        encoder.setBytes(&epsilon, length: 4, index: 7)
        let lanes = max(32, min(256, pipelines.engramGate.maxTotalThreadsPerThreadgroup))
        encoder.setThreadgroupMemoryLength(
            DeepSeekV41DevicePlan.reductionStagingBytes(lanes: lanes), index: 0
        )
        dispatch(encoder, threadgroups:
            MTLSize(width: mult, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: lanes, height: 1, depth: 1)
        )
        encoder.memoryBarrier(scope: .buffers)
    }

    // MARK: Attention stages

    /// Pools a completed block of latents into the owner's compressed row.
    ///
    /// A row exists only when the whole block has been seen, i.e. when
    /// `position + 1` is a multiple of the ratio. Pooling on later positions would
    /// append the same row again and let the cache grow with the context rather
    /// than with the context / ratio.
    /// Fills this position's slot in the compressor's group, and pools the group
    /// the moment it completes.
    ///
    /// `Compressor.forward(x)` projects the layer's post-`attn_norm` input through
    /// `attn.compressor.wkv` and `attn.compressor.wgate`, keeps the group in
    /// `kv_state` / `score_state`, and only emits a row once the group is full. The
    /// rows it pools are therefore NOT the ones the window cache holds: those have
    /// been through this layer's own `wkv` and rope.
    ///
    /// Slot addressing is `position % ratio`, which is what makes a decode step's
    /// partial group survive into the next step without a separate state machine.
    private func encodePoolIfComplete(
        layer: DeepSeekV41LayerPlan,
        position: Int,
        encoder: MTLComputeCommandEncoder,
        shape: DeepSeekV41AttentionShape,
        slotIndex: Int = 0
    ) throws {
        guard layer.ownsCompressedKV else { return }
        let ratio = max(1, layer.compressRatio)
        // The slot is the position's offset inside its own group, exactly as
        // `Compressor.forward` addresses `kv_state[:, start_pos % ratio]`.
        guard let slot = DeepSeekV41CacheAddressing.compressorSlot(
            position: position, ratio: ratio
        ) else { return }
        let width = shapes.latentWidth
        guard slot < ratio else { return }
        guard let owner = compressorOwnerSlots[layer.index] else {
            throw DeepSeekV41EngineError.allocationFailed(
                "layers.\(layer.index): no compressor slot block was allocated for this owner"
            )
        }
        let groupWidth = workspace.compressorGroupWidth
        guard let groupByteOffset = DeepSeekV41CacheAddressing.compressorSlotByteOffset(
                  owner: owner, slot: 0, groupWidth: groupWidth, width: width
              ),
              let slotByteOffset = DeepSeekV41CacheAddressing.compressorSlotByteOffset(
                  owner: owner, slot: slot, groupWidth: groupWidth, width: width
              ) else {
            throw DeepSeekV41EngineError.allocationFailed(
                "layers.\(layer.index): the compressor group is \(groupWidth) slots wide"
            )
        }

        guard let kvWeight = weights.tensor(.compressorWkv, layer: layer.index) else {
            throw DeepSeekV41EngineError.missingTensor("attn.compressor.wkv")
        }
        try encodeGemv(
            encoder,
            weight: kvWeight,
            scale: weights.scaleTensor(.compressorWkv, layer: layer.index),
            inDim: shapes.hidden,
            outDim: width,
            input: workspace.normed,
            output: workspace.compressorLatents,
            inputByteOffset: workspace.slotOffset(slotIndex, width: shapes.hidden),
            outputByteOffset: slotByteOffset
        )
        // A ratio of 1 is a plain projection: nothing to pool, and the checkpoint
        // publishes no gate for those layers.
        if ratio > 1 {
            guard let gateWeight = weights.tensor(.compressorWgate, layer: layer.index) else {
                throw DeepSeekV41EngineError.missingTensor("attn.compressor.wgate")
            }
            try encodeGemv(
                encoder,
                weight: gateWeight,
                scale: weights.scaleTensor(.compressorWgate, layer: layer.index),
                inDim: shapes.hidden,
                outDim: width,
                input: workspace.normed,
                output: workspace.compressorScores,
                inputByteOffset: workspace.slotOffset(slotIndex, width: shapes.hidden),
                outputByteOffset: slotByteOffset
            )
        }

        guard DeepSeekV41CacheAddressing.compressorCompletesGroup(
            position: position, ratio: ratio
        ) else { return }
        let rows = DeepSeekV41CacheAddressing.compressedRowCount(afterPosition: position, ratio: ratio)
        guard rows > 0 else { return }
        let block = DeepSeekV41CacheAddressing.poolRange(row: rows - 1, ratio: ratio)
        guard block.upperBound <= position + 1 else { return }
        guard let compressedBuffer = cache.compressedBuffer,
              let destinationRow = DeepSeekV41CacheAddressing.compressedByteOffset(
                  ownerLayer: layer.index,
                  row: rows - 1,
                  layout: cache.layout
              ) else {
            throw DeepSeekV41EngineError.allocationFailed("the compressed cache")
        }

        encoder.setComputePipelineState(pipelines.poolLatents)
        // Bound at this owner's block: the pool reads the group from row 0 of the
        // buffers it is given, and another owner's block is not part of it.
        encoder.setBuffer(workspace.compressorLatents, offset: groupByteOffset, index: 0)
        encoder.setBuffer(workspace.compressorScores, offset: groupByteOffset, index: 1)
        encoder.setBuffer(workspace.pooled, offset: 0, index: 2)
        var poolWidth = UInt32(width)
        var blockSize = UInt32(ratio)
        encoder.setBytes(&poolWidth, length: 4, index: 3)
        encoder.setBytes(&blockSize, length: 4, index: 4)
        dispatch(encoder, threads:
            MTLSize(width: width, height: 1, depth: 1),
            threadsPerThreadgroup: threadgroup(width)
        )
        encoder.memoryBarrier(scope: .buffers)

        // `Compressor.forward` returns `norm(kv)`; `_compress_kv` rotates that row
        // afterwards, at the position of the FIRST token of the group, which is
        // `row * ratio`.
        try encodeNorm(
            encoder,
            input: workspace.pooled,
            gain: vectors.gain(.compressorNorm, layer: layer.index, width: width),
            output: workspace.pooled,
            width: width
        )
        // The index key is `k_norm(wk(latent))` off the SAME un-rotated latent, and
        // then rotated at the group's first position — so it is taken here, between
        // the norm and the rotation the compressed cache row gets.
        try encodeIndexKey(
            layer: layer, row: rows - 1, position: max(0, rows - 1) * ratio, encoder: encoder
        )
        // The probe's row is the un-rotated, normed latent — exactly what
        // `Indexer.forward` is handed — so it is copied here rather than after the
        // rope, and at the FIRST position of the group because that is the position
        // the reference attributes the latent to.
        let latentRow = max(0, rows - 1) * ratio
        if let request = indexerInputRequest, request.layer == layer.index {
            let latentRows = request.latents.length / (width * MemoryLayout<Float>.stride)
            if latentRow < latentRows {
                try encodeCopy(
                    encoder,
                    from: workspace.pooled,
                    to: request.latents,
                    count: width,
                    destinationByteOffset: latentRow * width * MemoryLayout<Float>.stride
                )
            }
        }
        try encodeRope(
            encoder,
            vector: workspace.pooled,
            rowWidth: width,
            headDim: 0,
            sliceStart: shape.latentRopeStart,
            sliceLength: shape.latentRopeWidth,
            table: layer.ropeTable,
            latent: true,
            position: max(0, rows - 1) * ratio
        )
        try encodeStore(
            encoder,
            latent: workspace.pooled,
            cacheBuffer: compressedBuffer,
            byteOffset: destinationRow,
            physicalRow: 0
        )
    }

    /// Publishes the index key for a compressed row.
    ///
    /// `Indexer.owns_k` holds only for a `kv_source_layer`, and the key is built from
    /// the compressor's RoPE-free latent (`k_norm(wk(latent))`) then rotated at the
    /// position of the group's FIRST token. Layers between two index sources re-score
    /// this same cache with their own query, so it is written once, here.
    private func encodeIndexKey(
        layer: DeepSeekV41LayerPlan,
        row: Int,
        position: Int,
        encoder: MTLComputeCommandEncoder
    ) throws {
        guard layer.ownsCompressedIndex, layer.ownsCompressedKV,
              config.indexHeadDim > 0,
              let indexBuffer = cache.indexerBuffer,
              let destination = DeepSeekV41CacheAddressing.indexerByteOffset(
                  layer: layer.index, row: row, layout: cache.layout
              ),
              let wk = weights.tensor(.indexerWk, layer: layer.index),
              let gain = vectors.gain(.indexerKNorm, layer: layer.index, width: config.indexHeadDim)
        else { return }
        try encodeGemv(
            encoder,
            weight: wk,
            scale: weights.scaleTensor(.indexerWk, layer: layer.index),
            inDim: shapes.latentWidth,
            outDim: config.indexHeadDim,
            input: workspace.pooled,
            output: workspace.indexKey
        )
        try encodeNorm(
            encoder,
            input: workspace.indexKey,
            gain: gain,
            output: workspace.indexKey,
            width: config.indexHeadDim
        )
        let ropeWidth = min(config.qkRopeHeadDim, config.indexHeadDim)
        try encodeRope(
            encoder,
            vector: workspace.indexKey,
            rowWidth: config.indexHeadDim,
            headDim: 0,
            sliceStart: config.indexHeadDim - ropeWidth,
            sliceLength: ropeWidth,
            table: layer.ropeTable,
            latent: true,
            position: position
        )
        try encodeCopy(
            encoder,
            from: workspace.indexKey,
            to: indexBuffer,
            count: config.indexHeadDim,
            destinationByteOffset: destination
        )
    }

    /// The compressor's pool for the whole block, then the indexer's scores.
    ///
    /// The pool runs first and for EVERY slot because `_compress_kv` pools a chunk's
    /// completed groups before any query in it scores, and because the row a group
    /// completes at position `p` is visible to `p`. The scores then land in
    /// `workspace.indexScores`, which the caller reads back to resolve the row list.
    private func encodeIndexerStage(
        layer: DeepSeekV41LayerPlan,
        startPosition: Int,
        count: Int,
        encoder: MTLComputeCommandEncoder,
        shape: DeepSeekV41AttentionShape
    ) throws {
        for section in DeepSeekV41IndexerSection.allCases {
            try encodeIndexerSection(
                section,
                layer: layer,
                startPosition: startPosition,
                count: count,
                encoder: encoder,
                shape: shape
            )
        }
    }

    /// One rail of the stage. `#73` billed the whole `.indexer` window at 1.7
    /// ms/position with only eight of forty layers owning a compressed index, and the
    /// three rails have nothing in common: the pool is four layers' worth of
    /// block-scaled projections, the projections re-read one matrix per position, and
    /// the scores are the only dispatch whose cost depends on how many rows a position
    /// can see.
    private func encodeIndexerSection(
        _ section: DeepSeekV41IndexerSection,
        layer: DeepSeekV41LayerPlan,
        startPosition: Int,
        count: Int,
        encoder: MTLComputeCommandEncoder,
        shape: DeepSeekV41AttentionShape
    ) throws {
        switch section {
        case .pool:
            for slot in 0..<count {
                try encodePoolIfComplete(
                    layer: layer,
                    position: startPosition + slot,
                    encoder: encoder,
                    shape: shape,
                    slotIndex: slot
                )
            }
            return
        case .project, .select:
            break
        }
        guard layer.ownsCompressedIndex,
              config.indexNHeads > 0,
              config.indexHeadDim > 0,
              layer.compressedKVSource >= 0,
              let indexBuffer = cache.indexerBuffer,
              let indexBase = cache.layout.indexerBase[layer.compressedKVSource],
              let wqB = weights.tensor(.indexerWqB, layer: layer.index),
              let weightsProj = weights.tensor(.indexerWeights, layer: layer.index) else { return }

        let headCount = config.indexNHeads
        let headWidth = config.indexHeadDim
        let ownerRows = min(
            workspace.indexerRows,
            cache.layout.indexerRowsByOwner[layer.compressedKVSource] ?? workspace.indexerRows
        )
        let ratio = max(1, layer.compressRatio)
        let hasDown = config.qLoraRank > 0 && weights.tensor(.attnWqA, layer: layer.index) != nil
        let queryInputWidth = hasDown ? max(1, config.qLoraRank) : shapes.hidden

        for slot in 0..<count {
            if section == .project {
                // `weights_proj(x)`, one weight per index head. The scale lands on the
                // weights in the reference, so the kernel multiplies by it.
                try encodeGemv(
                    encoder,
                    weight: weightsProj,
                    scale: weights.scaleTensor(.indexerWeights, layer: layer.index),
                    inDim: shapes.hidden,
                    outDim: headCount,
                    input: workspace.normed,
                    output: workspace.indexWeights,
                    inputByteOffset: workspace.slotOffset(slot, width: shapes.hidden),
                    outputByteOffset: workspace.slotOffset(slot, width: headCount)
                )
                try encodeGemv(
                    encoder,
                    weight: wqB,
                    scale: weights.scaleTensor(.indexerWqB, layer: layer.index),
                    inDim: queryInputWidth,
                    outDim: headCount * headWidth,
                    input: hasDown ? workspace.reduced : workspace.normed,
                    output: workspace.indexQuery,
                    inputByteOffset: workspace.slotOffset(
                        slot, width: hasDown ? max(1, config.qLoraRank) : shapes.hidden
                    ),
                    outputByteOffset: workspace.slotOffset(slot, width: headCount * headWidth)
                )
                // `Indexer.forward` rotates the tail of every index head at this
                // position, using the layer's own table (the compressed one).
                try encodeRope(
                    encoder,
                    vector: workspace.indexQuery,
                    rowWidth: headCount * headWidth,
                    headDim: headWidth,
                    sliceStart: headWidth - min(config.qkRopeHeadDim, headWidth),
                    sliceLength: min(config.qkRopeHeadDim, headWidth),
                    table: layer.ropeTable,
                    latent: false,
                    position: startPosition + slot,
                    byteOffset: workspace.slotOffset(slot, width: headCount * headWidth)
                )
                continue
            }

            let position = startPosition + slot
            let produced = min(
                ownerRows,
                DeepSeekV41CacheAddressing.compressedRowCount(afterPosition: position, ratio: ratio)
            )
            guard produced > 0 else { continue }
            let visible = min(produced, (position + 1) / ratio)
            encoder.setComputePipelineState(pipelines.indexerScores)
            encoder.setBuffer(
                workspace.indexQuery,
                offset: workspace.slotOffset(slot, width: headCount * headWidth),
                index: 0
            )
            encoder.setBuffer(indexBuffer, offset: indexBase, index: 1)
            encoder.setBuffer(
                workspace.indexWeights,
                offset: workspace.slotOffset(slot, width: headCount),
                index: 2
            )
            encoder.setBuffer(
                workspace.indexScores,
                offset: workspace.slotOffset(slot, width: workspace.indexerRows),
                index: 3
            )
            var heads = UInt32(headCount)
            var width = UInt32(headWidth)
            var rows = UInt32(produced)
            var reachable = UInt32(visible)
            var scale = 1 / Float(headWidth).squareRoot() / Float(headCount).squareRoot()
            encoder.setBytes(&heads, length: 4, index: 4)
            encoder.setBytes(&width, length: 4, index: 5)
            encoder.setBytes(&rows, length: 4, index: 6)
            encoder.setBytes(&reachable, length: 4, index: 7)
            encoder.setBytes(&scale, length: 4, index: 8)
            dispatch(encoder, threads:
                MTLSize(width: produced, height: 1, depth: 1),
                threadsPerThreadgroup: threadgroup(produced)
            )
            encoder.memoryBarrier(scope: .buffers)
        }
    }

    /// Drops the per-position indexer state a run no longer needs.
    ///
    /// The selection is value-dependent device output, so it has to be read back
    /// and kept in host memory — but only for the positions being computed RIGHT
    /// NOW. A run's positions all need their entry at once (the block path writes
    /// every position's mask and rows before any attention reads them) and nothing
    /// outside the run is ever looked up again: a query gathers the rows it
    /// selected and the cache, not a neighbour's list. Keeping the whole sequence
    /// instead retains one entry per position whose candidate mask is one `Bool`
    /// per compressed row produced so far, i.e. a `[Bool]` that grows with its own
    /// position: at the checkpoint's 262,144-token cap that is tens of gigabytes of
    /// masks for a prefill that never reaches its KV budget.
    ///
    /// Called from the one place that stores a selection, so the retained window
    /// and the written window cannot drift.
    private func pruneIndexState(keepingPositions start: Int, count: Int) {
        guard !indexSelectionsByPosition.isEmpty || !indexMasksByPosition.isEmpty else { return }
        let window = start..<(start + count)
        if !indexSelectionsByPosition.isEmpty {
            indexSelectionsByPosition = indexSelectionsByPosition.filter { window.contains($0.key) }
        }
        if !indexMasksByPosition.isEmpty {
            indexMasksByPosition = indexMasksByPosition.filter { window.contains($0.key) }
        }
    }

    /// Resolves the rows the indexer selected, from the scores just read back.
    ///
    /// The scores are the only value-dependent state the port keeps per position:
    /// which compressed rows a query reads is a top-k over them, which is not
    /// expressible on the host without the numbers (`Benchmarks/PERF_FINDINGS.md`,
    /// "DSV4.1 #28"). A layer that is not an index source reuses its source's
    /// selection, which is what `_compress_topk_idxs` does.
    private func readIndexSelections(
        layer: DeepSeekV41LayerPlan,
        startPosition: Int,
        count: Int
    ) throws {
        guard config.indexTopK > 0 || config.candidateTopKBlocks > 0 else { return }
        guard layer.ownsCompressedIndex, config.indexNHeads > 0, layer.compressedKVSource >= 0 else {
            return
        }
        pruneIndexState(keepingPositions: startPosition, count: count)
        let ownerRows = min(
            workspace.indexerRows,
            cache.layout.indexerRowsByOwner[layer.compressedKVSource] ?? workspace.indexerRows
        )
        let ratio = max(1, layer.compressRatio)
        let pointer = workspace.indexScores.contents().assumingMemoryBound(to: Float.self)
        for slot in 0..<count {
            let position = startPosition + slot
            let produced = min(
                ownerRows,
                DeepSeekV41CacheAddressing.compressedRowCount(afterPosition: position, ratio: ratio)
            )
            let visible = min(produced, (position + 1) / ratio)
            let base = workspace.slotOffset(slot, width: workspace.indexerRows)
                / MemoryLayout<Float>.stride
            let scores = produced > 0
                ? Array(UnsafeBufferPointer(start: pointer + base, count: produced))
                : []
            let topK = min(config.indexTopK, produced)
            if layer.isCandidateSource {
                indexMasksByPosition[position] = DeepSeekV41Indexer.candidateBlocks(
                    scores: scores,
                    visibleRows: visible,
                    blockSize: max(1, config.candidateBlockSize),
                    topKBlocks: max(0, config.candidateTopKBlocks)
                )
                indexSelectionsByPosition[position] = DeepSeekV41Indexer.selectedRows(
                    scores: scores, visibleRows: visible, topK: topK
                )
            } else {
                let candidateSource = config.candidateSourceLayerID
                let published: [Bool]? = candidateSource >= 0 && candidateSource < layer.index
                    ? indexMasksByPosition[position]
                    : nil
                indexSelectionsByPosition[position] = DeepSeekV41Indexer.selectedRows(
                    scores: scores,
                    visibleRows: visible,
                    topK: topK,
                    candidates: published
                )
            }
            if recordsIndexSelections {
                indexSelectionRecords.append(
                    DeepSeekV41IndexSelectionRecord(
                        layer: layer.index,
                        position: position,
                        producedRows: produced,
                        visibleRows: visible,
                        topK: topK,
                        selected: indexSelectionsByPosition[position] ?? [],
                        scores: scores
                    )
                )
            }
            if let request = indexerInputRequest, request.layer == layer.index,
               request.position == position {
                // The two query-side inputs, read from the slot this position still
                // occupies: `wq_b` reads the rank-normed query when the layer has a
                // down projection and the normed hidden otherwise, which is the same
                // choice `encodeIndexerStage` makes.
                let hasDown = config.qLoraRank > 0
                    && weights.tensor(.attnWqA, layer: layer.index) != nil
                let inputFloats = hasDown ? max(1, config.qLoraRank) : shapes.hidden
                let inputBuffer = hasDown ? workspace.reduced : workspace.normed
                let inputBase = workspace.slotOffset(slot, width: inputFloats)
                    / MemoryLayout<Float>.stride
                let inputPointer = inputBuffer.contents()
                    .assumingMemoryBound(to: Float.self)
                let normedBase = workspace.slotOffset(slot, width: shapes.hidden)
                    / MemoryLayout<Float>.stride
                let normedPointer = workspace.normed.contents()
                    .assumingMemoryBound(to: Float.self)
                indexerInputDump = DeepSeekV41IndexerInputDump(
                    layer: layer.index,
                    position: position,
                    input: Array(
                        UnsafeBufferPointer(start: normedPointer + normedBase, count: shapes.hidden)
                    ),
                    queryInput: Array(
                        UnsafeBufferPointer(start: inputPointer + inputBase, count: inputFloats)
                    ),
                    scores: scores,
                    selected: indexSelectionsByPosition[position] ?? []
                )
            }
        }
    }

    /// The row list one position's gather binds.
    private func indexSelection(for layer: DeepSeekV41LayerPlan, position: Int) throws -> [Int]? {
        guard layer.flavor == .compressed, layer.compressedKVSource >= 0 else { return nil }
        guard config.indexTopK > 0 else { return nil }
        guard let rows = indexSelectionsByPosition[position] else {
            throw DeepSeekV41EngineError.allocationFailed(
                "position \(position) reached the gather before its compressed rows were selected"
            )
        }
        return rows
    }

    /// Gathers the window plus the selected compressed rows into one dense block and
    /// attends over it. Gathering first is what lets a single kernel serve both
    /// halves of CSA2.
    private func encodeAttention(
        layer: DeepSeekV41LayerPlan,
        position: Int,
        encoder: MTLComputeCommandEncoder,
        shape: DeepSeekV41AttentionShape,
        slotIndex: Int = 0
    ) throws {
        let rowCount = try encodeAttentionGather(
            layer: layer,
            position: position,
            encoder: encoder,
            shape: shape,
            slotIndex: slotIndex
        )
        try encodeAttentionDispatch(
            encoder: encoder,
            shape: shape,
            layerIndex: layer.index,
            slots: [slotIndex],
            rowCounts: [rowCount]
        )
    }

    /// Gathers one position's window and compressed rows into ITS block of the
    /// gathered buffer, and writes its row list into its own slice of `rowIndices`.
    ///
    /// Both are per position rather than shared, and the row list is why: it is a
    /// host fill, and a host fill is not ordered against a dispatch that has not
    /// executed yet. One shared list meant every gather in a block read the list of
    /// the block's LAST position, so a chunk's intermediate positions attended over
    /// their successors' rows (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #15").
    ///
    /// Returns the number of rows the position attends over.
    private func encodeAttentionGather(
        layer: DeepSeekV41LayerPlan,
        position: Int,
        encoder: MTLComputeCommandEncoder,
        shape: DeepSeekV41AttentionShape,
        slotIndex: Int = 0
    ) throws -> Int {
        let rowPlan = DeepSeekV41CacheAddressing.attentionRowPlan(
            layer: layer,
            position: position,
            config: config,
            plan: plan,
            geometry: geometry,
            ownerRowLimit: cache.layout.compressedRowsByOwner[layer.compressedKVSource]
                ?? geometry.compressedRows,
            selection: try indexSelection(for: layer, position: position)
        )
        let windowCount = rowPlan.windowRows.count
        let compressedCount = rowPlan.compressedRows.count
        let rowCount = windowCount + compressedCount
        guard rowCount > 0 else {
            throw DeepSeekV41EngineError.allocationFailed("attention needed zero rows")
        }
        guard rowCount <= gatherRows else {
            throw DeepSeekV41EngineError.allocationFailed(
                "position \(position) reads \(rowCount) rows but the gather buffer holds \(gatherRows)"
            )
        }
        guard let windowBuffer = cache.windowBuffer,
              let windowBase = cache.layout.windowBase[layer.index] else {
            throw DeepSeekV41EngineError.allocationFailed("the window ring")
        }

        let rowOffset = workspace.gatheredRowOffset(slotIndex)
        try encodeRowIndices(rowPlan.windowRows, into: workspace.rowIndices, at: rowOffset)
        try encodeGather(
            encoder,
            cacheBuffer: windowBuffer,
            byteOffset: windowBase,
            rowIndices: workspace.rowIndices,
            rowIndexOffset: rowOffset,
            rowCount: windowCount,
            destinationRowOffset: rowOffset
        )
        if compressedCount > 0 {
            guard let compressedBuffer = cache.compressedBuffer,
                  let compressedBase = cache.layout.compressedBase[layer.compressedKVSource] else {
                throw DeepSeekV41EngineError.allocationFailed("the compressed cache")
            }
            let cursor = rowOffset + windowCount
            try encodeRowIndices(rowPlan.compressedRows, into: workspace.rowIndices, at: cursor)
            try encodeGather(
                encoder,
                cacheBuffer: compressedBuffer,
                byteOffset: compressedBase,
                rowIndices: workspace.rowIndices,
                rowIndexOffset: cursor,
                rowCount: compressedCount,
                destinationRowOffset: cursor
            )
        }
        encoder.memoryBarrier(scope: .buffers)
        return rowCount
    }

    /// One attention dispatch over `slots` already-gathered positions.
    ///
    /// Each slot's query and output are its own copy of the per-position vectors, and
    /// slot `s` reads its gathered rows at `s * workspace.gatherRows`; the per-slot row
    /// counts travel in the same buffer shape the kernel reads. A single slot is the
    /// per-position form every caller used before the slot dimension existed.
    private func encodeAttentionDispatch(
        encoder: MTLComputeCommandEncoder,
        shape: DeepSeekV41AttentionShape,
        layerIndex: Int,
        slots: [Int],
        rowCounts: [Int]
    ) throws {
        guard let first = slots.first, let maxRows = rowCounts.max() else { return }
        guard slots.count == rowCounts.count else {
            throw DeepSeekV41EngineError.allocationFailed(
                "\(slots.count) attention slots against \(rowCounts.count) row counts"
            )
        }

        encoder.setComputePipelineState(pipelines.attention)
        encoder.setBuffer(
            workspace.query,
            offset: workspace.slotOffset(first, width: shape.queryWidth),
            index: 0
        )
        // The gathered block holds FP16 records, the cache's own width, so the
        // kernel that reads it is the half-key form. The row strides below are in
        // rows, which is why nothing else about the dispatch changed.
        encoder.setBuffer(workspace.gathered, offset: 0, index: 1)
        // The slot is always bound: an absent sink becomes a buffer of `-1e30`, the
        // kernel's own "disabled" spelling, instead of an undefined slot.
        let sink = vectors.buffer(.attnSink, layer: layerIndex)
            .flatMap { $0.length >= shape.numHeads * MemoryLayout<Float>.stride ? $0 : nil }
            ?? sinkDisabled
        if let sink {
            encoder.setBuffer(sink, offset: 0, index: 2)
        } else {
            throw DeepSeekV41EngineError.allocationFailed("the attention sink placeholder")
        }
        encoder.setBuffer(
            workspace.attentionOut,
            offset: workspace.slotOffset(first, width: shape.outputWidth),
            index: 3
        )
        var rows = UInt32(rowCounts[0])
        var heads = UInt32(shape.numHeads)
        var qkHeadDim = UInt32(shape.qkHeadDim)
        var valueDim = UInt32(shape.vHeadDim)
        var width = UInt32(shapes.latentWidth)
        encoder.setBytes(&rows, length: 4, index: 4)
        encoder.setBytes(&heads, length: 4, index: 5)
        encoder.setBytes(&qkHeadDim, length: 4, index: 6)
        encoder.setBytes(&valueDim, length: 4, index: 7)
        encoder.setBytes(&width, length: 4, index: 8)
        // One threadgroup per head, wide enough to fill the die: the row loop is a
        // serial chain over `window + index_topk` records, so a grid as wide as the
        // head count leaves most of the GPU idle while one lane per head walks 1.3
        // million multiply-adds. The scores live in threadgroup memory, one float
        // per gathered row, which is the same bound the gather buffer already
        // enforces, plus the tail the threadgroup reduction writes its partials to.
        let scoreBytes = (
            (maxRows + Self.attentionReductionSlots) * MemoryLayout<Float>.stride + 15
        ) & ~15
        guard scoreBytes <= device.maxThreadgroupMemoryLength else {
            throw DeepSeekV41EngineError.allocationFailed(
                "\(maxRows) rows of attention scores need \(scoreBytes) bytes of "
                    + "threadgroup memory against a \(device.maxThreadgroupMemoryLength)-byte limit"
            )
        }
        encoder.setThreadgroupMemoryLength(scoreBytes, index: 0)
        if slots.count > 1 {
            // The slot-major layout the kernel derives from its threadgroup index
            // only holds when the slots are a contiguous run starting at slot 0 of
            // the workspace, which is the only form the block loop asks for.
            guard slots.enumerated().allSatisfy({ $0.element == $0.offset }) else {
                throw DeepSeekV41EngineError.allocationFailed(
                    "batched attention needs the block's slots in order from 0"
                )
            }
        }
        // The plan is bound even for ONE position, where the kernel takes the
        // single-position path anyway: a `constant Dsv41AttentionSlotPlan*` left
        // unbound is a binding error under Metal's validation layer, and a decode
        // step would trip it on every token.
        var plan = DeepSeekV41AttentionSlotPlan(
            slotCount: UInt32(slots.count),
            keyRowStride: UInt32(gatherRows)
        )
        encoder.setBytes(
            &plan, length: MemoryLayout<DeepSeekV41AttentionSlotPlan>.stride, index: 9
        )
        let counts = rowCounts.map { UInt32($0) }
        counts.withUnsafeBytes { bytes in
            encoder.setBytes(bytes.baseAddress!, length: bytes.count, index: 10)
        }
        dispatch(encoder, threadgroups:
            MTLSize(width: shape.numHeads * slots.count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: Self.attentionThreadgroupWidth, height: 1, depth: 1
            )
        )
        encoder.memoryBarrier(scope: .buffers)
    }

    /// Threads one head's attention runs on.
    ///
    /// The kernel gives one thread a whole row for its dot products and strides the
    /// output dimensions by `threads_per_threadgroup`, so this is the parallelism
    /// one head gets; the reduction across the threadgroup is what the scratch tail
    /// of the score block is for. Four SIMD groups is enough to cover a 640-row
    /// attention's rows and a 512-wide record's dimensions with room to spare,
    /// without costing a wide threadgroup that a two-head model would idle.
    private static let attentionThreadgroupWidth = 128

    /// Floats reserved after the score block for the threadgroup reduction, one per
    /// SIMD group in the widest threadgroup `attentionThreadgroupWidth` could
    /// become.
    private static let attentionReductionSlots = 32

    /// Partials the mHC projection's reduction writes: one slot per SIMD group, for
    /// the squares and for the dot product. Sized for the widest threadgroup
    /// `DeepSeekV41DevicePlan.hyperConnectionMaxLaneWidth` allows, which is why that
    /// constant is 1,024 and not more.
    private static let hyperConnectionReductionSlots = 32

    /// Lanes one output row of a BF16 projection's reduction runs on, when the row
    /// is a threadgroup.
    ///
    /// The widest band the checkpoint asks for is 8,192 values over these lanes,
    /// which is 32 float4 loads each. Measured at the published shapes: 64 and 128
    /// lanes are within noise of each other, 32 lanes costs the narrow bands up to
    /// 11%, and 256 lanes up to 50% (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #10").
    private static let gemvLaneWidth = 64

    /// Partials a BF16 projection's reduction writes: one slot per SIMD group.
    private static let gemvReductionSlots = 32

    /// Positions the FP8 projection's slot form carries at once, which is the width
    /// `DeepSeekV41DevicePlan.chunkSlots` caps a prefill block at: the kernel holds one
    /// accumulator pair per position in registers, so the bound is a compile-time
    /// constant in the shader rather than a runtime count.
    private static let fp8SlotGemvMaxSlots = 8
    /// Partials the slot form's reduction writes per position: one slot per SIMD group,
    /// sized for the widest threadgroup that form dispatches at.
    private static let fp8SlotGemvReductionSlots = 8

    /// Lanes the routed mixture's row-per-threadgroup kernels run, and the partials
    /// they size threadgroup memory to.
    ///
    /// 32 is one SIMD group, so those kernels' reduction is a `simd_sum` and nothing
    /// else; 64 measured slower on the fused gate+up (0.092 against 0.075 ms at the
    /// published expert) and on the down accumulate (0.059 against 0.057), which is
    /// the barrier the wider group pays for (`Benchmarks/PERF_FINDINGS.md`,
    /// "DSV4.1 #20").
    private static let mixtureLaneWidth = 32
    private static let mixtureReductionSlots = 32

    // MARK: Feed-forward stages

    private func encodeSharedExpert(
        layer index: Int,
        encoder: MTLComputeCommandEncoder,
        scope: DeepSeekV41TensorScope = .backbone,
        slot: Int = 0,
        rows: Int = 1
    ) throws {
        // The shared expert runs for every token, unscaled, and accumulates into the
        // same vector the routed experts do. A checkpoint that declares no shared
        // expert does not run one, so its absence is not a missing tensor.
        guard config.sharedExpertCount > 0 else { return }
        guard let w1 = weights.tensor(.sharedExpertW1, scope: scope, layer: index),
              let w3 = weights.tensor(.sharedExpertW3, scope: scope, layer: index),
              let w2 = weights.tensor(.sharedExpertW2, scope: scope, layer: index) else {
            throw DeepSeekV41EngineError.missingTensor("ffn.shared_experts")
        }
        let width = shapes.sharedIntermediate
        guard width <= max(1, config.intermediateSize) || config.intermediateSize == 0 else {
            throw DeepSeekV41EngineError.allocationFailed("the shared expert intermediate")
        }
        let buffer = workspace.sharedIntermediate
        guard buffer.length >= width * MemoryLayout<Float>.stride else {
            throw DeepSeekV41EngineError.allocationFailed("the shared expert intermediate")
        }
        // The shared expert is the ONE weight in a block's mixture that every position
        // reads, so a prefill block can project all of its slots in one dispatch and
        // request each row once instead of `rows` times. `#72` measured the per-position
        // form at 3.66 ms/position, 22.6% of the mixture half, at the machine's ceiling,
        // i.e. all of it redundant repetition
        // (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #72"). Only the coalesced FP8 form has
        // a slot kernel; every other format keeps the per-position loop.
        let batchable = rows > 1
            && DeepSeekV41DevicePlan.linearFormat(
                tensor: w1,
                scale: weights.scaleTensor(.sharedExpertW1, scope: scope, layer: index)
            ) == .fp8Block32
            && !disablesFP8FusedRows
            && DeepSeekV41DevicePlan.fp8GemvWantsWideGrid(
                outDim: width, inDim: shapes.hidden, rows: 1
            )
        if batchable {
            try encodeSwiGLU(
                encoder,
                gate: w1,
                gateScale: weights.scaleTensor(.sharedExpertW1, scope: scope, layer: index),
                up: w3,
                upScale: weights.scaleTensor(.sharedExpertW3, scope: scope, layer: index),
                inDim: shapes.hidden,
                outDim: width,
                input: workspace.normed,
                output: buffer,
                inputByteOffset: 0,
                rows: rows
            )
            try encodeDown(
                encoder,
                weight: w2,
                scale: weights.scaleTensor(.sharedExpertW2, scope: scope, layer: index),
                inDim: width,
                outDim: shapes.hidden,
                activation: buffer,
                output: workspace.moeOut,
                weightToAdd: 1,
                byteOffset: 0,
                rows: rows
            )
            return
        }
        for positionSlot in slot..<(slot + max(1, rows)) {
            try encodeSwiGLU(
                encoder,
                gate: w1,
                gateScale: weights.scaleTensor(.sharedExpertW1, scope: scope, layer: index),
                up: w3,
                upScale: weights.scaleTensor(.sharedExpertW3, scope: scope, layer: index),
                inDim: shapes.hidden,
                outDim: width,
                input: workspace.normed,
                output: buffer,
                inputByteOffset: workspace.slotOffset(positionSlot, width: shapes.hidden)
            )
            try encodeDown(
                encoder,
                weight: w2,
                scale: weights.scaleTensor(.sharedExpertW2, scope: scope, layer: index),
                inDim: width,
                outDim: shapes.hidden,
                activation: buffer,
                output: workspace.moeOut,
                weightToAdd: 1,
                byteOffset: workspace.slotOffset(positionSlot, width: shapes.hidden)
            )
        }
    }

    /// The routed mixture.
    ///
    /// `residents` is aligned with `routing.expertIDs` and non-nil only when the
    /// expert streamer is running: each entry is the arena slot holding that
    /// expert's bytes, already filled. Without it the weights are read through the
    /// shard mappings, which is correct and much slower (`PERF_FINDINGS.md`).
    private func encodeRoutedExperts(
        layer index: Int,
        encoder: MTLComputeCommandEncoder,
        scope: DeepSeekV41TensorScope = .backbone,
        routing: DeepSeekV41Routing?,
        residents: [DeepSeekV41ResidentExpert]?,
        slot: Int = 0
    ) throws {
        let outputOffset = workspace.slotOffset(slot, width: shapes.hidden)
        // The mixture always starts from zero: every expert accumulates into the
        // same vector.
        try encodeClear(
            encoder, buffer: workspace.moeOut, count: shapes.hidden, byteOffset: outputOffset
        )
        guard let routing, !routing.expertIDs.isEmpty else { return }
        let buffer = workspace.intermediate
        for (rank, expert) in routing.expertIDs.enumerated() {
            let weight = rank < routing.weights.count ? routing.weights[rank] : 0
            if weight == 0 { continue }
            let resident = residents.flatMap { rank < $0.count ? $0[rank] : nil }
            guard let w1 = weights.tensor(.expertW1, scope: scope, layer: index, expert: expert),
                  let w3 = weights.tensor(.expertW3, scope: scope, layer: index, expert: expert),
                  let w2 = weights.tensor(.expertW2, scope: scope, layer: index, expert: expert) else {
                throw DeepSeekV41EngineError.missingTensor(
                    "\(scope.rawValue) layer \(index).ffn.experts.\(expert)"
                )
            }
            try encodeSwiGLU(
                encoder,
                gate: w1,
                gateScale: weights.scaleTensor(
                    .expertW1, scope: scope, layer: index, expert: expert
                ),
                up: w3,
                upScale: weights.scaleTensor(
                    .expertW3, scope: scope, layer: index, expert: expert
                ),
                inDim: shapes.hidden,
                outDim: shapes.expertIntermediate,
                input: workspace.normed,
                output: buffer,
                resident: resident,
                inputByteOffset: workspace.slotOffset(slot, width: shapes.hidden)
            )
            try encodeDown(
                encoder,
                weight: w2,
                scale: weights.scaleTensor(
                    .expertW2, scope: scope, layer: index, expert: expert
                ),
                inDim: shapes.expertIntermediate,
                outDim: shapes.hidden,
                activation: buffer,
                output: workspace.moeOut,
                weightToAdd: weight,
                resident: resident,
                byteOffset: outputOffset
            )
        }
    }

    /// The router's top-k, read back so the mixture can bind each expert's byte
    /// offset. `normalise` is on: the checkpoint scales the normalized scores by
    /// `routed_scaling_factor`, which the kernel applies after normalizing.
    ///
    /// One thread per position: the expert scan and its insertion sort are serial,
    /// so a block runs its positions as grid rows rather than one dispatch each.
    private func encodeRouter(
        _ encoder: MTLComputeCommandEncoder,
        layer: Int,
        scope: DeepSeekV41TensorScope = .backbone,
        expertCount: Int? = nil,
        activated: Int? = nil,
        count: Int = 1
    ) throws {
        guard config.scoringFunction != .softmax else {
            // `softmax` normalizes over every expert, so it cannot be evaluated one
            // expert at a time the way this single-thread scan does. Refusing is
            // the honest answer; silently routing on the wrong scores is not.
            throw DeepSeekV41EngineError.unsupportedStage(
                "scoring_func softmax (the kernel implements sigmoid and sqrtsoftplus)"
            )
        }
        let slots = max(1, count)
        // The DSpark stages route under their own counts (`draftExpertCounts`), which
        // the checkpoint makes different from the backbone's.
        let routed = max(1, expertCount ?? config.numRoutedExperts)
        let topKCount = max(1, activated ?? config.numActivatedExperts)
        // The readback buffer pads each slot to at least four entries, so the kernel
        // is told that stride rather than assuming `topK`.
        let indexStride = max(4 * topKCount, 16)  // bytes per slot
        encoder.setBuffer(workspace.routerLogits, offset: 0, index: 0)
        // An absent bias is a bound zero vector, not an unbound slot: the kernel
        // checks the pointer against `nullptr` and then dereferences it.
        let bias = vectors.buffer(.routerBias, scope: scope, layer: layer)
            .flatMap { $0.length >= routed * MemoryLayout<Float>.stride ? $0 : nil }
            ?? zeros
        if let bias {
            encoder.setBuffer(bias, offset: 0, index: 1)
        } else {
            throw DeepSeekV41EngineError.allocationFailed("the router bias placeholder")
        }
        encoder.setBuffer(workspace.expertIndices, offset: 0, index: 2)
        encoder.setBuffer(workspace.expertWeights, offset: 0, index: 3)
        var routedCount = UInt32(routed)
        var topK = UInt32(topKCount)
        var scaling = config.routedScalingFactor
        var normalise: UInt32 = config.normalizeTopKProb ? 1 : 0
        var scoring: UInt32 = config.scoringFunction == .sigmoid ? 0 : 1
        var temperature = config.gateTemp
        encoder.setBytes(&routedCount, length: 4, index: 4)
        encoder.setBytes(&topK, length: 4, index: 5)
        encoder.setBytes(&scaling, length: 4, index: 6)
        encoder.setBytes(&normalise, length: 4, index: 7)
        encoder.setBytes(&scoring, length: 4, index: 8)
        encoder.setBytes(&temperature, length: 4, index: 9)
        var strideInIndices = UInt32(indexStride / MemoryLayout<UInt32>.stride)  // bytes -> entries
        var slotCount = UInt32(slots)
        encoder.setBytes(&strideInIndices, length: 4, index: 10)
        encoder.setBytes(&slotCount, length: 4, index: 11)
        // The lane form is one threadgroup of 32 per position, and the merge's
        // candidate tables are `lanes x 8` entries each in threadgroup memory. Every
        // binding above is shared with the one-thread form, which is why the choice
        // is the pipeline and the dispatch shape and nothing else.
        let lanes = 32
        if !disablesRouterTopKLanes,
           DeepSeekV41DevicePlan.routerTopKWantsLanes(topK: topKCount) {
            encoder.setComputePipelineState(pipelines.routerTopKLanes)
            let tableBytes = lanes * 8 * MemoryLayout<Float>.stride
            encoder.setThreadgroupMemoryLength(tableBytes, index: 0)
            encoder.setThreadgroupMemoryLength(tableBytes, index: 1)
            encoder.setThreadgroupMemoryLength(tableBytes, index: 2)
            for _ in 0..<max(1, routerTopKRepeats) {
                dispatch(encoder, threadgroups:
                    MTLSize(width: slots, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: lanes, height: 1, depth: 1)
                )
            }
            return
        }
        encoder.setComputePipelineState(pipelines.router)
        for _ in 0..<max(1, routerTopKRepeats) {
            dispatch(encoder, threads:
                MTLSize(width: slots, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: max(1, min(32, slots)), height: 1, depth: 1)
            )
        }
    }

    /// The routing the router kernel wrote. `bias` is per layer, so it is bound from
    /// the layer's slot by the caller before this runs.
    private func readRouting(
        slot: Int = 0,
        activated: Int? = nil
    ) -> DeepSeekV41Routing {
        let topK = max(0, activated ?? config.numActivatedExperts)
        let count = max(0, min(topK, workspace.expertIndices.length / 4))
        let indexPointer = workspace.expertIndices.contents()
            .advanced(by: slot * max(4 * topK, 16))
            .assumingMemoryBound(to: UInt32.self)
        let weightPointer = workspace.expertWeights.contents()
            .advanced(by: workspace.slotOffset(slot, width: topK))
            .assumingMemoryBound(to: Float.self)
        var ids: [Int] = []
        var weights: [Float] = []
        ids.reserveCapacity(count)
        weights.reserveCapacity(count)
        for rank in 0..<count {
            ids.append(Int(indexPointer[rank]))
            weights.append(weightPointer[rank])
        }
        return DeepSeekV41Routing(expertIDs: ids, weights: weights, scores: weights)
    }

    // MARK: Encoders

    private func shardBuffer(_ tensor: DeepSeekV41DeviceTensor?) -> MTLBuffer? {
        guard let tensor else { return nil }
        return shardBuffers[tensor.shardIndex]
    }

    private func makeCommandBuffer() throws -> MTLCommandBuffer {
        guard let buffer = commandQueue.makeCommandBuffer() else {
            throw DeepSeekV41EngineError.allocationFailed("a command buffer")
        }
        return buffer
    }

    private func makeEncoder(_ commandBuffer: MTLCommandBuffer) throws -> MTLComputeCommandEncoder {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw DeepSeekV41EngineError.allocationFailed("a compute encoder")
        }
        return encoder
    }

    /// The two dispatch forms the graph uses, wrapped so `countsDispatches` can count
    /// them and `injectedDispatchRepeats` can add to them.
    ///
    /// Every dispatch in this file goes through one of these, which is what makes the
    /// census a count of what the encoder issues rather than of what the stage switch
    /// happens to call: `encodeRoutedExperts` issues a clear plus two per active expert,
    /// a norm issues one per row, and the mHC coefficient stage issues two. Off in every
    /// production path, where each of these is a load, a compare, and the call it wraps.
    private func dispatch(
        _ encoder: MTLComputeCommandEncoder,
        threads: MTLSize,
        threadsPerThreadgroup: MTLSize
    ) {
        if countsDispatches { dispatchCensus[dispatchCensusStage, default: 0] += 1 }
        encoder.dispatchThreads(threads, threadsPerThreadgroup: threadsPerThreadgroup)
    }

    /// The threadgroup form; see the `threads:` overload.
    private func dispatch(
        _ encoder: MTLComputeCommandEncoder,
        threadgroups: MTLSize,
        threadsPerThreadgroup: MTLSize
    ) {
        if countsDispatches { dispatchCensus[dispatchCensusStage, default: 0] += 1 }
        encoder.dispatchThreadgroups(threadgroups, threadsPerThreadgroup: threadsPerThreadgroup)
    }

    /// Adds `injectedDispatchRepeats` clears of a 4-float scratch buffer to `encoder`.
    ///
    /// A probe-only instrument (`#66`): it must be a real dispatch, so it is a clear of a
    /// buffer nobody reads rather than a call the driver can elide, and it lands in the
    /// same command buffer as the stage's own work, which is where a fused kernel would
    /// have removed one. It deliberately carries NO barrier between repeats, so the
    /// slope it measures is a dispatch's own cost rather than a dispatch plus a fence;
    /// the #65 sweep's trivial arm was the same shape.
    private func injectProbeDispatches(_ encoder: MTLComputeCommandEncoder) throws {
        let repeats = injectedDispatchRepeats
        guard repeats > 0 else { return }
        if dispatchProbeScratch == nil {
            dispatchProbeScratch = device.makeBuffer(length: 16, options: .storageModeShared)
        }
        guard let scratch = dispatchProbeScratch else { return }
        encoder.setComputePipelineState(pipelines.clear)
        encoder.setBuffer(scratch, offset: 0, index: 0)
        for _ in 0..<repeats {
            dispatch(
                encoder,
                threads: MTLSize(width: 4, height: 1, depth: 1),
                threadsPerThreadgroup: threadgroup(4)
            )
        }
    }

    /// Commits one or more trivial buffers immediately before an expert half, and returns
    /// each one's commit stamp in commit order.
    ///
    /// Measurement only (`recordsMixtureStartProbe`). If a probe waits as long as the
    /// expert half behind it, the delay belongs to the queue or to the machine's state; if
    /// it starts at once, the delay belongs to the expert half itself. More than one
    /// separates the cadence from the buffer, and what a probe BINDS separates the
    /// buffer's content from the machine (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #50" and
    /// "#65").
    ///
    /// Shared by the walk and the block on purpose: `#76` asks whether a mixture committed
    /// behind a block's 34 ms fill gap starts as quickly as a walked position's does behind
    /// a 2 ms one, and the two regimes can only be compared if the probe between them is
    /// the same code.
    private func commitMixtureStartProbes(
        residents: [DeepSeekV41ResidentExpert]?
    ) throws -> [(buffer: MTLCommandBuffer, commitNanoseconds: UInt64)] {
        var probes: [(buffer: MTLCommandBuffer, commitNanoseconds: UInt64)] = []
        if calibrationScratch == nil {
            calibrationScratch = device.makeBuffer(length: 1024, options: .storageModeShared)
        }
        guard let scratch = calibrationScratch else { return probes }
        // What the probe BINDS is the question (`#50`). A probe that binds only its own
        // scratch starts in a tenth of a millisecond while the expert half behind it waits
        // milliseconds, so the difference is somewhere in the expert buffer's resource
        // list; a probe that binds one of those resources and does nothing with it is what
        // says so.
        var bound: (buffer: MTLBuffer, offset: Int)?
        if mixtureStartProbeBinding == 1, let first = residents?.first {
            bound = (first.buffer, Int(first.gateWeightOffset))
        } else if mixtureStartProbeBinding == 2 {
            bound = (workspace.gathered, 0)
        }
        // `3`: a long resource list, which is the one difference between the probes above
        // and the expert half that no single binding reproduces.
        let wideBuffers: [MTLBuffer] = mixtureStartProbeBinding == 3
            ? shardBuffers.sorted { $0.key < $1.key }.map(\.value)
            : []
        // `4`: a large shared buffer the HOST just wrote. The arena slots are the same kind
        // of memory in the same state, and no other probe is.
        if mixtureStartProbeBinding == 4, probeScratch == nil {
            probeScratch = device.makeBuffer(length: 16 << 20, options: .storageModeShared)
        }
        if mixtureStartProbeBinding == 4, let dirty = probeScratch {
            let bytes = min(max(0, mixtureStartProbeDirtyBytes), dirty.length)
            if bytes > 0 { memset(dirty.contents(), 0x5a, bytes) }
            bound = (dirty, 0)
        }
        for _ in 0..<max(1, mixtureStartProbeDepth) {
            let probe = try makeCommandBuffer()
            let probeEncoder = try makeEncoder(probe)
            for _ in 0..<max(1, mixtureStartProbeDispatches) {
                if let bound {
                    // Copy rather than clear: an 8-float read leaves the expert's own
                    // bytes alone, and it binds the allocation the way the mixture does.
                    try encodeCopy(
                        probeEncoder,
                        from: bound.buffer,
                        to: scratch,
                        count: 8,
                        sourceByteOffset: bound.offset
                    )
                } else {
                    try encodeClear(probeEncoder, buffer: scratch, count: 4)
                }
                // Indices the copy/clear kernels do not declare: the encoder still records
                // the resource, which is the point of the arm.
                for (slot, buffer) in wideBuffers.enumerated().prefix(28) {
                    probeEncoder.setBuffer(buffer, offset: 0, index: slot + 2)
                }
            }
            probeEncoder.endEncoding()
            probe.commit()
            lastCommitNanoseconds = DispatchTime.now().uptimeNanoseconds
            probes.append((buffer: probe, commitNanoseconds: lastCommitNanoseconds))
        }
        return probes
    }

    private func commit(
        _ commandBuffer: MTLCommandBuffer,
        stage: String,
        waiting: Bool = true,
        mixture: Bool = false
    ) throws {
        commandBuffer.commit()
        if recordsLayerGaps {
            lastCommitNanoseconds = DispatchTime.now().uptimeNanoseconds
        }
        if recordsWalkTimeline, walkTimelinePositions < walkTimelineLimit {
            walkTimelineCommits[ObjectIdentifier(commandBuffer)] = (
                stage: stage,
                commit: DispatchTime.now().uptimeNanoseconds,
                waitBegin: 0,
                waitEnd: 0
            )
        }
        // Held until it completes: the queue keeps a committed buffer alive, but ARC
        // would drop our reference and with it the error still to be reported.
        pending.append((buffer: commandBuffer, stage: stage, isMixture: mixture))
        guard waiting else { return }
        try settlePending()
    }

    /// The event an expert half waits on, made on first use so a runtime that never
    /// walks allocates nothing. `nil` only if the device refuses to make one, in which
    /// case the caller reads the fill BEFORE it commits instead of gating.
    private func makeExpertGate() -> MTLSharedEvent? {
        if let expertGateEvent { return expertGateEvent }
        let event = device.makeSharedEvent()
        expertGateEvent = event
        return event
    }

    /// Waits for every buffer committed so far and reports the first failure.
    ///
    /// The queue is in-order, so the last buffer completing means the earlier ones
    /// did and their waits return immediately. Called wherever the host reads device
    /// memory (routing, logits).
    private func settlePending() throws {
        let outstanding = pending
        pending.removeAll(keepingCapacity: true)
        var settleMixtureDrain: UInt64 = 0
        for entry in outstanding {
            let begin = (recordsWalkTiming || recordsWalkTimeline || recordsBlockTiming)
                ? DispatchTime.now().uptimeNanoseconds : 0
            if recordsWalkTimeline,
               let recorded = walkTimelineCommits[ObjectIdentifier(entry.buffer)] {
                walkTimelineCommits[ObjectIdentifier(entry.buffer)] = (
                    stage: recorded.stage,
                    commit: recorded.commit,
                    waitBegin: begin,
                    waitEnd: 0
                )
            }
            entry.buffer.waitUntilCompleted()
            if recordsWalkTimeline,
               let recorded = walkTimelineCommits[ObjectIdentifier(entry.buffer)] {
                walkTimelineCommits[ObjectIdentifier(entry.buffer)] = (
                    stage: recorded.stage,
                    commit: recorded.commit,
                    waitBegin: recorded.waitBegin,
                    waitEnd: DispatchTime.now().uptimeNanoseconds
                )
            }
            if recordsWalkTiming {
                let end = DispatchTime.now().uptimeNanoseconds
                // `gpuStartTime` shares mach's clock, which `DispatchTime` reads.
                let windowStart = Double(entry.buffer.gpuStartTime) * 1_000_000_000
                let lateStart = windowStart > Double(begin)
                    ? UInt64(windowStart - Double(begin)) : 0
                if entry.isMixture {
                    walkTiming.mixtureDrainNanoseconds += end - begin
                    walkTiming.mixtureLateStartNanoseconds += lateStart
                } else {
                    walkTiming.frontDrainNanoseconds += end - begin
                    walkTiming.frontLateStartNanoseconds += lateStart
                }
            }
            if recordsBlockTiming {
                // The block path commits its mixture without a wait, so a mixture's
                // drain here is the block's hand-off and the front's is its dense wait
                // behind it. Same attribution the walk gets, so the two layouts are
                // comparable bucket by bucket (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1
                // #52").
                let end = DispatchTime.now().uptimeNanoseconds
                let windowStart = Double(entry.buffer.gpuStartTime) * 1_000_000_000
                let lateStart = windowStart > Double(begin)
                    ? UInt64(windowStart - Double(begin)) : 0
                if entry.isMixture {
                    blockTiming.mixtureDrainNanoseconds += end - begin
                    blockTiming.mixtureLateStartNanoseconds += lateStart
                    settleMixtureDrain += end - begin
                } else {
                    blockTiming.frontDrainNanoseconds += end - begin
                    blockTiming.frontLateStartNanoseconds += lateStart
                }
            }
            if let error = entry.buffer.error {
                throw DeepSeekV41EngineError.commandFailed("\(entry.stage): \(error)")
            }
            // The expert half has now run, so its window is final and the layer's
            // hand-off can be closed. Reading it here rather than in the layer loop is
            // the whole point: this buffer has no host reader, so it is only ever
            // drained by the NEXT layer's dense half.
            if let gap = pendingLayerGaps.removeValue(forKey: ObjectIdentifier(entry.buffer)) {
                let start = entry.buffer.gpuStartTime
                let finish = entry.buffer.gpuEndTime
                func stamp(_ seconds: CFTimeInterval) -> UInt64 {
                    seconds > 0 ? UInt64(seconds * 1_000_000_000) : 0
                }
                layerGaps.append(DeepSeekV41LayerGapSample(
                    layer: gap.layer,
                    position: gap.position,
                    frontWindowStartNanoseconds: gap.frontWindowStartNanoseconds,
                    frontWindowEndNanoseconds: gap.frontWindowEndNanoseconds,
                    mixtureCommitNanoseconds: gap.commitNanoseconds,
                    mixtureWindowStartNanoseconds: stamp(start),
                    mixtureWindowEndNanoseconds: stamp(finish),
                    fillBytes: gap.fillBytes,
                    fillMisses: gap.fillMisses,
                    fillSlotsAllocated: gap.fillSlotsAllocated,
                    fillReadSeconds: gap.fillReadSeconds,
                    fillPlacementSeconds: gap.fillPlacementSeconds,
                    fillPrepareSeconds: gap.fillPrepareSeconds,
                    fillAllocateSeconds: gap.fillAllocateSeconds,
                    fillWireSeconds: gap.fillWireSeconds,
                    routingNanoseconds: gap.routingNanoseconds,
                    mixtureEncodeNanoseconds: gap.mixtureEncodeNanoseconds,
                    expertCount: gap.expertCount,
                    compressed: gap.compressed,
                    probes: gap.probes.map {
                        DeepSeekV41GapProbe(
                            commitNanoseconds: $0.commitNanoseconds,
                            windowStartNanoseconds: stamp($0.buffer.gpuStartTime),
                            windowEndNanoseconds: stamp($0.buffer.gpuEndTime)
                        )
                    }
                ))
            }
        }
        if recordsBlockTiming {
            lastSettleMixtureDrainNanoseconds = settleMixtureDrain
        }
    }

    private func threadgroup(_ width: Int) -> MTLSize {
        MTLSize(width: max(1, min(width, 64)), height: 1, depth: 1)
    }

    private func encodeClear(
        _ encoder: MTLComputeCommandEncoder,
        buffer: MTLBuffer,
        count: Int,
        byteOffset: Int = 0
    ) throws {
        guard count > 0 else { return }
        encoder.setComputePipelineState(pipelines.clear)
        encoder.setBuffer(buffer, offset: byteOffset, index: 0)
        dispatch(encoder, threads:
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: threadgroup(count)
        )
        encoder.memoryBarrier(scope: .buffers)
    }

    /// One row, or a block of rows: `dsv41_rmsnorm_f32_gain` reads
    /// `threadgroup_position_in_grid` as the row index and rows are `width` apart,
    /// so a block of consecutive slots is a grid height rather than a loop.
    private func encodeNorm(
        _ encoder: MTLComputeCommandEncoder,
        input: MTLBuffer,
        gain: MTLBuffer?,
        output: MTLBuffer,
        width: Int,
        rows: Int = 1,
        inputByteOffset: Int = 0,
        outputByteOffset: Int = 0
    ) throws {
        guard width > 0, rows > 0 else { return }
        guard let gain else {
            throw DeepSeekV41EngineError.allocationFailed("a \(width)-wide norm gain")
        }
        let lanes = max(32, min(256, pipelines.rmsNormGain.maxTotalThreadsPerThreadgroup))
        // One threadgroup per row, and one dispatch per row: `tgIdx` is a SCALAR
        // `threadgroup_position_in_grid`, which MSL takes from the grid's X axis
        // alone, so a taller grid would normalize row 0 once per row.
        let grid = DeepSeekV41DevicePlan.normDispatch(width: width, lanes: lanes)
        var dim = UInt32(width)
        var epsilon = config.rmsNormEps
        let stride = width * MemoryLayout<Float>.stride
        encoder.setThreadgroupMemoryLength(
            DeepSeekV41DevicePlan.reductionStagingBytes(lanes: lanes), index: 0
        )
        for row in 0..<max(1, rows) {
            encoder.setComputePipelineState(pipelines.rmsNormGain)
            encoder.setBuffer(input, offset: inputByteOffset + row * stride, index: 0)
            encoder.setBuffer(gain, offset: 0, index: 1)
            encoder.setBuffer(output, offset: outputByteOffset + row * stride, index: 2)
            encoder.setBytes(&dim, length: 4, index: 3)
            encoder.setBytes(&epsilon, length: 4, index: 4)
            dispatch(encoder, threadgroups:
                grid.threadgroups,
                threadsPerThreadgroup: grid.threadsPerThreadgroup
            )
        }
        encoder.memoryBarrier(scope: .buffers)
    }

    private func encodeGemv(
        _ encoder: MTLComputeCommandEncoder,
        weight: DeepSeekV41DeviceTensor,
        scale: DeepSeekV41DeviceTensor?,
        inDim: Int,
        outDim: Int,
        input: MTLBuffer,
        output: MTLBuffer,
        weightByteOffset: UInt64 = 0,
        scaleByteOffset: UInt64 = 0,
        inputByteOffset: Int = 0,
        outputByteOffset: Int = 0,
        rows: Int = 1,
        inputRowStride: Int = 0,
        outputRowStride: Int = 0
    ) throws {
        guard inDim > 0, outDim > 0 else {
            throw DeepSeekV41EngineError.allocationFailed("a \(outDim)x\(inDim) projection")
        }
        guard let weightBuffer = shardBuffer(weight) else {
            throw DeepSeekV41EngineError.missingTensor("a projection's shard")
        }
        let format = DeepSeekV41DevicePlan.linearFormat(tensor: weight, scale: scale)
        guard DeepSeekV41DevicePlan.gemvKernel(format) != nil else {
            throw DeepSeekV41EngineError.unsupportedDtype("a projection", weight.dtype)
        }
        var inDimension = UInt32(inDim)
        var outDimension = UInt32(outDim)

        switch format {
        case .fp8Block32, .mxfp4:
            guard let scale, let scaleBuffer = shardBuffer(scale) else {
                throw DeepSeekV41EngineError.missingTensor("a projection's scale companion")
            }
            let wideGrid = format == .fp8Block32
                && (forcesFP8WideGrid
                    || DeepSeekV41DevicePlan.fp8GemvWantsWideGrid(
                        outDim: outDim, inDim: inDim, rows: rows
                    ))
            let slotForm = format == .fp8Block32
                && enablesFP8SlotGemv
                && DeepSeekV41DevicePlan.fp8GemvWantsSlotForm(
                    outDim: outDim, inDim: inDim, rows: rows
                )
            switch (format, slotForm, wideGrid) {
            case (.fp8Block32, true, _):
                encoder.setComputePipelineState(pipelines.fp8Block32GemvRowsSlots)
            case (.fp8Block32, false, true):
                encoder.setComputePipelineState(pipelines.fp8Block32GemvRows)
            case (.fp8Block32, false, false):
                encoder.setComputePipelineState(pipelines.fp8Block32Gemv)
            default: encoder.setComputePipelineState(pipelines.mxfp4Gemv)
            }
            encoder.setBuffer(weightBuffer, offset: 0, index: 0)
            encoder.setBuffer(scaleBuffer, offset: 0, index: 1)
            encoder.setBuffer(input, offset: inputByteOffset, index: 2)
            encoder.setBuffer(output, offset: outputByteOffset, index: 3)
            var weightOffset = UInt64(weight.byteOffset) + weightByteOffset
            var scaleOffset = UInt64(scale.byteOffset) + scaleByteOffset
            var inStride = UInt32(inputRowStride)
            var outStride = UInt32(outputRowStride)
            encoder.setBytes(&weightOffset, length: 8, index: 4)
            encoder.setBytes(&scaleOffset, length: 8, index: 5)
            encoder.setBytes(&inDimension, length: 4, index: 6)
            encoder.setBytes(&outDimension, length: 4, index: 7)
            // Zero lets the kernel use the dimension, so only a caller batching rows
            // out of a wider row layout has to think about these.
            encoder.setBytes(&inStride, length: 4, index: 8)
            encoder.setBytes(&outStride, length: 4, index: 9)
            if slotForm {
                // The slot kernel's position loop is its own axis, so the grid is ONE
                // threadgroup per output row rather than `outDim * rows`. Its partials
                // are indexed per (position, SIMD group), which is the widest shape
                // `fp8SlotGemvMaxSlots` allows.
                var slots = UInt32(rows)
                encoder.setBytes(&slots, length: 4, index: 10)
                encoder.setThreadgroupMemoryLength(
                    Self.fp8SlotGemvMaxSlots * Self.fp8SlotGemvReductionSlots
                        * MemoryLayout<Float>.stride,
                    index: 0
                )
                dispatch(encoder, threadgroups:
                    MTLSize(width: outDim, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(
                        width: Self.gemvLaneWidth, height: 1, depth: 1
                    )
                )
                encoder.memoryBarrier(scope: .buffers)
                return
            }
            if wideGrid {
                encoder.setThreadgroupMemoryLength(
                    Self.gemvReductionSlots * MemoryLayout<Float>.stride, index: 0
                )
                dispatch(encoder, threadgroups:
                    MTLSize(width: outDim * max(1, rows), height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(
                        width: Self.gemvLaneWidth, height: 1, depth: 1
                    )
                )
                encoder.memoryBarrier(scope: .buffers)
                return
            }
        case .bf16:
            // Three shapes of the same dot product, and which one is cheaper depends
            // on how much work the grid has and on whether a whole block is running, so
            // the choice is a plan rule rather than a constant.
            let form = DeepSeekV41DevicePlan.bf16GemvForm(
                outDim: outDim, inDim: inDim, rows: max(1, rows)
            )
            let wideGrid = form != .perRow
            switch form {
            case .block: encoder.setComputePipelineState(pipelines.bf16GemvBlock)
            case .blockPair: encoder.setComputePipelineState(pipelines.bf16GemvBlockPair)
            case .wideGrid: encoder.setComputePipelineState(pipelines.bf16GemvRows)
            case .perRow: encoder.setComputePipelineState(pipelines.bf16Gemv)
            }
            encoder.setBuffer(weightBuffer, offset: 0, index: 0)
            encoder.setBuffer(input, offset: inputByteOffset, index: 1)
            encoder.setBuffer(output, offset: outputByteOffset, index: 2)
            var weightOffset = UInt64(weight.byteOffset) + weightByteOffset
            var inStride = UInt32(inputRowStride)
            var outStride = UInt32(outputRowStride)
            encoder.setBytes(&weightOffset, length: 8, index: 3)
            encoder.setBytes(&inDimension, length: 4, index: 4)
            encoder.setBytes(&outDimension, length: 4, index: 5)
            encoder.setBytes(&inStride, length: 4, index: 6)
            encoder.setBytes(&outStride, length: 4, index: 7)
            if form == .block || form == .blockPair {
                // One threadgroup per output row (or per pair of rows), each streaming
                // its rows once for all eight positions: the partials are eight floats
                // per warp, or sixteen when the threadgroup carries two rows.
                let rowsPerGroup = form == .blockPair ? 2 : 1
                encoder.setThreadgroupMemoryLength(
                    32 * 8 * rowsPerGroup * MemoryLayout<Float>.stride, index: 0
                )
                dispatch(encoder, threadgroups:
                    MTLSize(
                        width: (outDim + rowsPerGroup - 1) / rowsPerGroup, height: 1, depth: 1
                    ),
                    threadsPerThreadgroup: MTLSize(
                        width: Self.gemvLaneWidth, height: 1, depth: 1
                    )
                )
                encoder.memoryBarrier(scope: .buffers)
                return
            }
            if wideGrid {
                encoder.setThreadgroupMemoryLength(
                    Self.gemvReductionSlots * MemoryLayout<Float>.stride, index: 0
                )
                dispatch(encoder, threadgroups:
                    MTLSize(width: outDim * max(1, rows), height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(
                        width: Self.gemvLaneWidth, height: 1, depth: 1
                    )
                )
                encoder.memoryBarrier(scope: .buffers)
                return
            }
        case .unsupported:
            throw DeepSeekV41EngineError.unsupportedDtype("a projection", weight.dtype)
        }
        dispatch(encoder, threads:
            MTLSize(width: outDim, height: max(1, rows), depth: 1),
            threadsPerThreadgroup: threadgroup(outDim)
        )
        encoder.memoryBarrier(scope: .buffers)
    }

    /// A projection whose weight is block-diagonal over `groups` head groups.
    ///
    /// `attn.wo_a` is published as `groups` dense blocks stacked along the rows
    /// (`[o_groups * o_lora_rank][heads * head_dim / o_groups]`, 8192 x 4096 at 8
    /// groups) and the reference reads it with a per-group einsum. One dense GEMV
    /// over it would read every column, which is a different matrix. Each group is
    /// therefore its own dispatch, offset into the weight, its scale, the input and
    /// the output; a single group degenerates to the ordinary GEMV.
    ///
    /// `inDim` and `outDim` are both TOTALS. The column count the checkpoint
    /// publishes is one group's share of the input, and the row count is every
    /// group's share summed, so only the two quotients are per group — dividing
    /// `outDim` a second time by `groups` at the call site reads a quarter of each
    /// block and writes it at a quarter of the stride.
    private func encodeBlockDiagonalProjection(
        _ encoder: MTLComputeCommandEncoder,
        weight: DeepSeekV41DeviceTensor,
        scale: DeepSeekV41DeviceTensor?,
        groups: Int,
        inDim: Int,
        outDim: Int,
        input: MTLBuffer,
        output: MTLBuffer,
        inputByteOffset: Int = 0,
        outputByteOffset: Int = 0,
        rows: Int = 1
    ) throws {
        let groupCount = max(1, groups)
        guard groupCount > 1 else {
            try encodeGemv(
                encoder, weight: weight, scale: scale, inDim: inDim, outDim: outDim,
                input: input, output: output,
                inputByteOffset: inputByteOffset, outputByteOffset: outputByteOffset,
                rows: rows, inputRowStride: inDim, outputRowStride: outDim
            )
            return
        }
        guard inDim % groupCount == 0, outDim % groupCount == 0 else {
            throw DeepSeekV41EngineError.unsupportedStage(
                "attn.wo_a: \(outDim)x\(inDim) does not split into \(groupCount) head groups"
            )
        }
        let perGroupIn = inDim / groupCount
        let perGroupOut = outDim / groupCount
        let strides = DeepSeekV41DevicePlan.blockDiagonalStrides(
            outDim: outDim,
            inDim: inDim,
            scaleRows: scale?.rows,
            groups: groupCount,
            storedBytesPerValue: DeepSeekV41DevicePlan.storedBytesPerValue(
                DeepSeekV41DevicePlan.linearFormat(tensor: weight, scale: scale)
            )
        )
        for group in 0..<groupCount {
            try encodeGemv(
                encoder,
                weight: weight,
                scale: scale,
                inDim: perGroupIn,
                outDim: perGroupOut,
                input: input,
                output: output,
                weightByteOffset: UInt64(strides.weight * group),
                scaleByteOffset: UInt64(strides.scale * group),
                inputByteOffset: inputByteOffset
                    + group * perGroupIn * MemoryLayout<Float>.stride,
                outputByteOffset: outputByteOffset
                    + group * perGroupOut * MemoryLayout<Float>.stride,
                rows: rows,
                // A band reads `perGroupIn` of the caller's `inDim` columns and writes
                // `perGroupOut` of its `outDim` rows, so one dispatch can carry every
                // row of the batch when the caller lays those rows out at the full
                // widths.
                inputRowStride: inDim,
                outputRowStride: outDim
            )
        }
    }

    /// Fused gate+up projection.
    ///
    /// `resident` binds a streamed expert's slot instead of the shard mapping: one
    /// buffer holds the pair, and the six byte offsets come from its slot geometry,
    /// so the weights are read from the bytes `pread` just wrote rather than by
    /// faulting the shard in page by page.
    private func encodeSwiGLU(
        _ encoder: MTLComputeCommandEncoder,
        gate: DeepSeekV41DeviceTensor,
        gateScale: DeepSeekV41DeviceTensor?,
        up: DeepSeekV41DeviceTensor,
        upScale: DeepSeekV41DeviceTensor?,
        inDim: Int,
        outDim: Int,
        input: MTLBuffer,
        output: MTLBuffer,
        resident: DeepSeekV41ResidentExpert? = nil,
        inputByteOffset: Int = 0,
        rows: Int = 1
    ) throws {
        let format = DeepSeekV41DevicePlan.linearFormat(tensor: gate, scale: gateScale)
        guard DeepSeekV41DevicePlan.swigluKernel(format, swigluLimit: swigluLimit) != nil else {
            throw DeepSeekV41EngineError.unsupportedDtype("a feed-forward gate", gate.dtype)
        }
        let gateBuffer = resident?.buffer ?? shardBuffer(gate)
        let upBuffer = resident?.buffer ?? shardBuffer(up)
        guard let gateBuffer, let upBuffer else {
            throw DeepSeekV41EngineError.missingTensor("a feed-forward gate")
        }
        var inDimension = UInt32(inDim)
        var outDimension = UInt32(outDim)

        var wideGrid = false
        // The coalesced family's lanes. FP8 and MXFP4 disagree, so the dispatch reads
        // this rather than a constant: 32 for the mixture, 64 for FP8
        // (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #20").
        var wideLaneWidth = Self.mixtureLaneWidth
        switch format {
        case .fp8Block32, .mxfp4:
            guard let gateScale, let upScale else {
                throw DeepSeekV41EngineError.missingTensor("a feed-forward scale companion")
            }
            let gateScaleBuffer = resident?.buffer ?? shardBuffer(gateScale)
            let upScaleBuffer = resident?.buffer ?? shardBuffer(upScale)
            guard let gateScaleBuffer, let upScaleBuffer else {
                throw DeepSeekV41EngineError.missingTensor("a feed-forward scale companion")
            }
            if format == .fp8Block32 {
                wideGrid = !disablesFP8FusedRows
                    && DeepSeekV41DevicePlan.fp8GemvWantsWideGrid(
                        outDim: outDim, inDim: inDim, rows: 1
                    )
                wideLaneWidth = fp8FusedLaneWidthOverride > 0
                    ? fp8FusedLaneWidthOverride
                    : DeepSeekV41DevicePlan.fp8FusedLaneWidth
            } else {
                wideGrid = DeepSeekV41DevicePlan.mixtureWantsWideGrid(
                    inDim: inDim, outDim: outDim
                )
            }
            encoder.setComputePipelineState(
                format == .fp8Block32
                    ? (rows > 1 && wideGrid
                        ? pipelines.fp8SwiGLURowsSlots
                        : (wideGrid ? pipelines.fp8SwiGLURows : pipelines.fp8SwiGLU))
                    : (wideGrid ? pipelines.mxfp4SwiGLURows : pipelines.mxfp4SwiGLU)
            )
            encoder.setBuffer(gateBuffer, offset: 0, index: 0)
            encoder.setBuffer(gateScaleBuffer, offset: 0, index: 1)
            encoder.setBuffer(upBuffer, offset: 0, index: 2)
            encoder.setBuffer(upScaleBuffer, offset: 0, index: 3)
            encoder.setBuffer(input, offset: inputByteOffset, index: 4)
            encoder.setBuffer(output, offset: 0, index: 5)
            var gateWeightOffset = resident?.gateWeightOffset ?? UInt64(gate.byteOffset)
            var gateScaleOffset = resident?.gateScaleOffset ?? UInt64(gateScale.byteOffset)
            var upWeightOffset = resident?.upWeightOffset ?? UInt64(up.byteOffset)
            var upScaleOffset = resident?.upScaleOffset ?? UInt64(upScale.byteOffset)
            var limit = swigluLimit
            encoder.setBytes(&gateWeightOffset, length: 8, index: 6)
            encoder.setBytes(&gateScaleOffset, length: 8, index: 7)
            encoder.setBytes(&upWeightOffset, length: 8, index: 8)
            encoder.setBytes(&upScaleOffset, length: 8, index: 9)
            encoder.setBytes(&inDimension, length: 4, index: 10)
            encoder.setBytes(&outDimension, length: 4, index: 11)
            encoder.setBytes(&limit, length: 4, index: 12)
            if rows > 1 && format == .fp8Block32 && wideGrid {
                // The slot kernel projects every position of a block from ONE read of
                // the row; the token axis is its own loop rather than a grid height.
                var slotCount = UInt32(rows)
                encoder.setBytes(&slotCount, length: 4, index: 13)
            }
        case .bf16:
            encoder.setComputePipelineState(pipelines.bf16SwiGLU)
            encoder.setBuffer(gateBuffer, offset: 0, index: 0)
            encoder.setBuffer(upBuffer, offset: 0, index: 1)
            encoder.setBuffer(input, offset: inputByteOffset, index: 2)
            encoder.setBuffer(output, offset: 0, index: 3)
            var gateWeightOffset = resident?.gateWeightOffset ?? UInt64(gate.byteOffset)
            var upWeightOffset = resident?.upWeightOffset ?? UInt64(up.byteOffset)
            encoder.setBytes(&gateWeightOffset, length: 8, index: 4)
            encoder.setBytes(&upWeightOffset, length: 8, index: 5)
            encoder.setBytes(&inDimension, length: 4, index: 6)
            encoder.setBytes(&outDimension, length: 4, index: 7)
        case .unsupported:
            throw DeepSeekV41EngineError.unsupportedDtype("a feed-forward gate", gate.dtype)
        }
        // The slot form exists for the coalesced FP8 pair only. Anything else would
        // dispatch the one-position kernel `rows` times into slot 0, which is a wrong
        // answer rather than a slow one.
        if rows > 1 && !(format == .fp8Block32 && wideGrid) {
            throw DeepSeekV41EngineError.unsupportedStage(
                "a \(rows)-position shared expert gate over \(format)"
            )
        }
        if wideGrid {
            // One threadgroup per output row, so the row's weight blocks are adjacent
            // across the lanes and the reduction is a `simd_sum` plus one lane-0 pass.
            // Measured 6.3x the one-thread form on the routed mixture
            // (`DeepSeekV41PrefillMeasurementTests.testWhatTheCoalescedMixtureIsWorth`)
            // and, for the FP8 shared expert, what `#61` wires.
            encoder.setThreadgroupMemoryLength(
                Self.mixtureReductionSlots * 2 * MemoryLayout<Float>.stride, index: 0
            )
            dispatch(encoder, threadgroups:
                MTLSize(width: outDim, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(
                    width: wideLaneWidth, height: 1, depth: 1
                )
            )
            encoder.memoryBarrier(scope: .buffers)
            return
        }
        dispatch(encoder, threads:
            MTLSize(width: outDim, height: 1, depth: 1),
            threadsPerThreadgroup: threadgroup(outDim)
        )
        encoder.memoryBarrier(scope: .buffers)
    }

    /// Weighted down-projection accumulate. `resident` binds a streamed expert's
    /// slot, exactly as `encodeSwiGLU` does.
    private func encodeDown(
        _ encoder: MTLComputeCommandEncoder,
        weight: DeepSeekV41DeviceTensor,
        scale: DeepSeekV41DeviceTensor?,
        inDim: Int,
        outDim: Int,
        activation: MTLBuffer,
        output: MTLBuffer,
        weightToAdd: Float,
        resident: DeepSeekV41ResidentExpert? = nil,
        byteOffset: Int = 0,
        rows: Int = 1
    ) throws {
        let format = DeepSeekV41DevicePlan.linearFormat(tensor: weight, scale: scale)
        guard DeepSeekV41DevicePlan.downKernel(format) != nil else {
            throw DeepSeekV41EngineError.unsupportedDtype("a feed-forward down projection", weight.dtype)
        }
        let weightBuffer = resident?.buffer ?? shardBuffer(weight)
        guard let weightBuffer else {
            throw DeepSeekV41EngineError.missingTensor("a feed-forward down projection")
        }
        var inDimension = UInt32(inDim)
        var outDimension = UInt32(outDim)
        var routing = weightToAdd

        var wideGrid = false
        var wideLaneWidth = Self.mixtureLaneWidth
        switch format {
        case .fp8Block32, .mxfp4:
            guard let scale else {
                throw DeepSeekV41EngineError.missingTensor("a down projection's scale companion")
            }
            let scaleBuffer = resident?.buffer ?? shardBuffer(scale)
            guard let scaleBuffer else {
                throw DeepSeekV41EngineError.missingTensor("a down projection's scale companion")
            }
            if format == .fp8Block32 {
                wideGrid = !disablesFP8FusedRows
                    && DeepSeekV41DevicePlan.fp8GemvWantsWideGrid(
                        outDim: outDim, inDim: inDim, rows: 1
                    )
                wideLaneWidth = fp8FusedLaneWidthOverride > 0
                    ? fp8FusedLaneWidthOverride
                    : DeepSeekV41DevicePlan.fp8FusedLaneWidth
            } else {
                wideGrid = DeepSeekV41DevicePlan.mixtureWantsWideGrid(
                    inDim: inDim, outDim: outDim
                )
            }
            encoder.setComputePipelineState(
                format == .fp8Block32
                    ? (rows > 1 && wideGrid
                        ? pipelines.fp8DownAccumulateRowsSlots
                        : (wideGrid ? pipelines.fp8DownAccumulateRows
                            : pipelines.fp8DownAccumulate))
                    : (wideGrid ? pipelines.mxfp4DownAccumulateRows
                        : pipelines.mxfp4DownAccumulate)
            )
            encoder.setBuffer(weightBuffer, offset: 0, index: 0)
            encoder.setBuffer(scaleBuffer, offset: 0, index: 1)
            encoder.setBuffer(activation, offset: 0, index: 2)
            encoder.setBuffer(output, offset: byteOffset, index: 3)
            var weightOffset = resident?.downWeightOffset ?? UInt64(weight.byteOffset)
            var scaleOffset = resident?.downScaleOffset ?? UInt64(scale.byteOffset)
            encoder.setBytes(&weightOffset, length: 8, index: 4)
            encoder.setBytes(&scaleOffset, length: 8, index: 5)
            encoder.setBytes(&inDimension, length: 4, index: 6)
            encoder.setBytes(&outDimension, length: 4, index: 7)
            encoder.setBytes(&routing, length: 4, index: 8)
            if rows > 1 && format == .fp8Block32 && wideGrid {
                var slotCount = UInt32(rows)
                encoder.setBytes(&slotCount, length: 4, index: 9)
            }
        case .bf16:
            encoder.setComputePipelineState(pipelines.bf16DownAccumulate)
            encoder.setBuffer(weightBuffer, offset: 0, index: 0)
            encoder.setBuffer(activation, offset: 0, index: 1)
            encoder.setBuffer(output, offset: byteOffset, index: 2)
            var weightOffset = resident?.downWeightOffset ?? UInt64(weight.byteOffset)
            encoder.setBytes(&weightOffset, length: 8, index: 3)
            encoder.setBytes(&inDimension, length: 4, index: 4)
            encoder.setBytes(&outDimension, length: 4, index: 5)
            encoder.setBytes(&routing, length: 4, index: 6)
        case .unsupported:
            throw DeepSeekV41EngineError.unsupportedDtype("a down projection", weight.dtype)
        }
        // As in `encodeSwiGLU`: the slot form is the coalesced FP8 pair's alone.
        if rows > 1 && !(format == .fp8Block32 && wideGrid) {
            throw DeepSeekV41EngineError.unsupportedStage(
                "a \(rows)-position shared expert down projection over \(format)"
            )
        }
        if wideGrid {
            encoder.setThreadgroupMemoryLength(
                Self.mixtureReductionSlots * MemoryLayout<Float>.stride, index: 0
            )
            dispatch(encoder, threadgroups:
                MTLSize(width: outDim, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(
                    width: wideLaneWidth, height: 1, depth: 1
                )
            )
            encoder.memoryBarrier(scope: .buffers)
            return
        }
        dispatch(encoder, threads:
            MTLSize(width: outDim, height: 1, depth: 1),
            threadsPerThreadgroup: threadgroup(outDim)
        )
        encoder.memoryBarrier(scope: .buffers)
    }

    /// `hc_*_fn` applied to the FLATTENED stack, split into the three coefficient
    /// sets.
    ///
    /// The projection is FP32 in the checkpoint — `layers.N.hc_attn_fn` is published
    /// as `[24, 20480]` — so it reads the shard bytes directly instead of going
    /// through the quantized GEMV kernels, and a checkpoint that published it at a
    /// quantized or bf16 width is refused rather than read at the wrong stride.
    private func encodeHyperConnectionCoefficients(
        _ encoder: MTLComputeCommandEncoder,
        layer: Int,
        scope: DeepSeekV41TensorScope = .backbone,
        function: DeepSeekV41TensorRole,
        base: DeepSeekV41TensorRole,
        scale: DeepSeekV41TensorRole,
        pre: MTLBuffer,
        post: MTLBuffer,
        comb: MTLBuffer,
        count: Int = 1
    ) throws {
        // Slots are an offset INSIDE the kernel, not a binding, so a block of
        // positions is one dispatch for the projection and one for the split. The
        // split's Sinkhorn is serial per position, which is exactly why the block
        // runs its positions side by side as grid rows instead of one chain after
        // another.
        let slots = max(1, count)
        guard let projection = weights.tensor(function, scope: scope, layer: layer),
              let buffer = shardBuffer(projection) else {
            throw DeepSeekV41EngineError.missingTensor(function.rawValue)
        }
        guard DeepSeekV41DtypeWidth.bytesPerValue(dtype: projection.dtype) == 4 else {
            throw DeepSeekV41EngineError.unsupportedDtype(
                "\(function.rawValue) (expected FP32)", projection.dtype
            )
        }
        guard let baseBuffer = vectors.buffer(base, scope: scope, layer: layer),
              let scaleBuffer = vectors.buffer(scale, scope: scope, layer: layer) else {
            throw DeepSeekV41EngineError.missingTensor(base.rawValue)
        }

        encoder.setComputePipelineState(
            disablesHyperConnectionX4 ? pipelines.hcProject : pipelines.hcProjectX4
        )
        encoder.setBuffer(buffer, offset: 0, index: 0)
        encoder.setBuffer(workspace.streams, offset: 0, index: 1)
        encoder.setBuffer(workspace.hcLogits, offset: 0, index: 2)
        var weightOffset = UInt64(projection.byteOffset)
        var normalizationEpsilon = config.rmsNormEps
        var width = UInt32(mult * shapes.hidden)
        var outDim = UInt32(mixCount)
        var slotCount = UInt32(slots)
        encoder.setBytes(&weightOffset, length: 8, index: 3)
        encoder.setBytes(&normalizationEpsilon, length: 4, index: 4)
        encoder.setBytes(&width, length: 4, index: 5)
        encoder.setBytes(&outDim, length: 4, index: 6)
        encoder.setBytes(&slotCount, length: 4, index: 7)
        // One threadgroup per (slot, logit), because the reduction is the work: the
        // output is only `(2 + mult) * mult` rows, so a thread per row left each
        // position on a single warp while it walked `mult * hidden` values twice
        // (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #9"). How many lanes that threadgroup
        // gets depends on how many of them the grid has: a walk's 24 against a block's
        // 192 (`hyperConnectionLaneWidth`).
        let laneWidth = hyperConnectionLaneWidthOverride > 0
            ? hyperConnectionLaneWidthOverride
            : DeepSeekV41DevicePlan.hyperConnectionLaneWidth(slots: slots)
        let lanes = max(
            32,
            min(
                laneWidth,
                DeepSeekV41DevicePlan.hyperConnectionMaxLaneWidth,
                pipelines.hcProject.maxTotalThreadsPerThreadgroup
            )
        )
        encoder.setThreadgroupMemoryLength(
            Self.hyperConnectionReductionSlots * 2 * MemoryLayout<Float>.stride, index: 0
        )
        for _ in 0..<max(1, hyperConnectionProjectionRepeats) {
            dispatch(encoder, threadgroups:
                MTLSize(width: mixCount * slots, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: lanes, height: 1, depth: 1)
            )
        }
        encoder.memoryBarrier(scope: .buffers)

        encoder.setComputePipelineState(
            disablesHyperConnectionSplitRegisters ? pipelines.hcSplit : pipelines.hcSplitRegs
        )
        encoder.setBuffer(workspace.hcLogits, offset: 0, index: 0)
        encoder.setBuffer(scaleBuffer, offset: 0, index: 1)
        encoder.setBuffer(baseBuffer, offset: 0, index: 2)
        encoder.setBuffer(pre, offset: 0, index: 3)
        encoder.setBuffer(post, offset: 0, index: 4)
        encoder.setBuffer(comb, offset: 0, index: 5)
        var copies = UInt32(mult)
        var iterations = UInt32(
            max(0, hyperConnectionSinkhornIterationsOverride ?? config.hcSinkhornIterations)
        )
        var epsilon = config.hcEps
        encoder.setBytes(&copies, length: 4, index: 6)
        encoder.setBytes(&iterations, length: 4, index: 7)
        encoder.setBytes(&epsilon, length: 4, index: 8)
        encoder.setBytes(&slotCount, length: 4, index: 9)
        // One thread per position: `hc_mult` is 4 and the schedule is serial, so a
        // slot's chain cannot be split, but a block's slots run concurrently.
        let splitLanes = hyperConnectionSplitLanesOverride > 0
            ? hyperConnectionSplitLanesOverride
            : max(1, min(32, slots))
        for _ in 0..<max(1, hyperConnectionSplitRepeats) {
            dispatch(encoder, threads:
                MTLSize(width: slots, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: splitLanes, height: 1, depth: 1)
            )
        }
        encoder.memoryBarrier(scope: .buffers)

        // The probe is a single-position diagnostic, so it reads the first slot. An
        // unset capture layer means every layer.
        let capturesHere = parityProbes.hyperConnectionCaptureLayer.map { $0 == layer }
            ?? (parityProbes.attentionLogits != nil || parityProbes.feedForwardLogits != nil)
        if capturesHere,
           let probe = function == .hcAttnFn
            ? parityProbes.attentionLogits
            : parityProbes.feedForwardLogits {
            try encodeCopy(encoder, from: workspace.hcLogits, to: probe, count: mixCount)
        }
    }

    /// `hc_pre`: collapse the stack with `mix` into `output`, optionally snapshotting
    /// the stack into `workspace.hcResidual` for the `hc_post` that follows.
    /// Captures one position's DSpark conditioning row: the mean over the
    /// hyper-connection copies of that layer's block input.
    ///
    /// Encoded at the top of `.hcAttentionCoefficients`, the first stage that READS
    /// the streams without writing them, so the buffer still holds exactly what the
    /// reference records — the block input, after the Engram write and before the
    /// layer's own work. `hc_pre` with a uniform mix is the mean, so this is the
    /// same kernel the attention sub-layer already runs.
    private func encodeDraftInput(
        _ encoder: MTLComputeCommandEncoder,
        layer: Int,
        slot: Int = 0,
        position: Int
    ) throws {
        guard capturesDraftInput,
              let target = draftTargetIndex[layer],
              let buffer = draftInput,
              let mix = draftMeanMix,
              draftWidth > 0,
              shapes.hidden > 0 else { return }
        // The streams are read at the BLOCK slot and the row is written at the
        // POSITION's ring slot: a block's positions are consecutive but its slots
        // are not the ring's.
        let ringSlot = max(0, position) % draftRingSlots
        let offset = (ringSlot * draftWidth + target * shapes.hidden)
            * MemoryLayout<Float>.stride
        try encodeHyperConnectionPre(
            encoder,
            mix: mix,
            output: buffer,
            snapshotting: false,
            slot: slot,
            mixByteOffset: 0,
            outputByteOffset: offset
        )
        draftCapturedThrough = max(draftCapturedThrough, position + 1)
    }

    /// The captured row for one POSITION, in `mainHidden`'s order.
    ///
    /// Nil for a position the ring no longer holds, which is every position more than
    /// `window_size` behind the newest one. Only meaningful once the token or block
    /// that wrote it has been settled, which is where every caller reads it:
    /// `forwardToken` and `prefillChunk` both return after `settlePending`.
    public func capturedDraftInput(atPosition position: Int) -> [Float]? {
        guard capturesDraftInput else { return nil }
        guard let buffer = draftInput, draftWidth > 0, shapes.hidden > 0,
              position >= 0, position < draftCapturedThrough,
              position >= draftCapturedThrough - draftRingSlots else { return nil }
        let slot = position % draftRingSlots
        let pointer = buffer.contents()
            .advanced(by: slot * draftWidth * MemoryLayout<Float>.stride)
            .assumingMemoryBound(to: Float.self)
        return Array(UnsafeBufferPointer(start: pointer, count: draftWidth))
    }

    /// Runs `main_x` for a run of captured rows and hands them back.
    ///
    /// The draft round reads `main_x` on the DEVICE (it is the input to the seeded
    /// ring and the draft stack's attention), so this exists for a parity harness
    /// rather than for the graph. `slots` rows are projected in one dispatch: the
    /// capture is slot-major, so a run of slots is one GEMV with a `draftWidth`
    /// input stride.
    public func draftMainX(slots: Int = 1, firstSlot: Int = 0) throws -> [[Float]] {
        guard slots > 0, firstSlot >= 0, draftWidth > 0,
              let output = draftMain, shapes.hidden > 0 else { return [] }
        let commandBuffer = try makeCommandBuffer()
        let encoder = try makeEncoder(commandBuffer)
        try encodeDraftMainX(encoder, slots: slots, firstSlot: firstSlot)
        encoder.endEncoding()
        try commit(commandBuffer, stage: "draftMainX")
        let pointer = output.contents().assumingMemoryBound(to: Float.self)
        return (0..<slots).map { slot in
            Array(
                UnsafeBufferPointer(
                    start: pointer + (firstSlot + slot) * shapes.hidden,
                    count: shapes.hidden
                )
            )
        }
    }

    /// `DSparkBlock.forward_embed`'s `main_x = main_norm(main_proj(main_hidden))`.
    ///
    /// `main_proj` reads every target layer's mean laid end to end, which is exactly
    /// how the capture stores them, and the published matrix is FP8 block-scaled
    /// (5 120 x 15 360), so it goes through the same GEMV the backbone uses. The norm
    /// that follows is `main_norm`, a plain RMSNorm over `hidden`, applied in place.
    private func encodeDraftMainX(
        _ encoder: MTLComputeCommandEncoder,
        slots: Int,
        firstSlot: Int = 0
    ) throws {
        guard slots > 0, firstSlot >= 0, draftWidth > 0,
              let input = draftInput, let output = draftMain else { return }
        guard let projection = weights.tensor(.draftMainProj, scope: .draft, layer: 0) else {
            throw DeepSeekV41EngineError.missingTensor("mtp.0.main_proj")
        }
        let inputOffset = firstSlot * draftWidth * MemoryLayout<Float>.stride
        let outputOffset = firstSlot * shapes.hidden * MemoryLayout<Float>.stride
        try encodeGemv(
            encoder,
            weight: projection,
            scale: weights.scaleTensor(.draftMainProj, scope: .draft, layer: 0),
            inDim: draftWidth,
            outDim: shapes.hidden,
            input: input,
            output: output,
            inputByteOffset: inputOffset,
            outputByteOffset: outputOffset,
            rows: slots,
            inputRowStride: draftWidth,
            outputRowStride: shapes.hidden
        )
        try encodeNorm(
            encoder,
            input: output,
            gain: vectors.gain(
                .draftMainNorm, scope: .draft, layer: 0, width: shapes.hidden
            ),
            output: output,
            width: shapes.hidden,
            rows: slots,
            inputByteOffset: outputOffset,
            outputByteOffset: outputOffset
        )
    }

    /// Seeds every stage's ring from the target's own latents.
    ///
    /// This is `DSparkAttention.forward`'s `start_pos == 0` branch, and it is all that
    /// branch does: each ring row is `kv_norm(wkv(main_x))` with its trailing rope
    /// payload rotated at its own position, stored at slot `position % window`. The
    /// reference's `seqlen % window` rotation for an over-long prefix is the same rule
    /// once positions are walked in order, so the wrap needs no case of its own — but
    /// a run IS contiguous in both the ring and the positions, so a seed that crosses
    /// the end of the ring is two runs.
    ///
    /// The result is the one piece of draft state that survives between rounds: a
    /// draft attends over these rows plus its own, and it never reads the target's
    /// cache directly (the ring is `wkv` of `main_x`, not the target's keys).
    private func encodeDraftSeed(
        _ encoder: MTLComputeCommandEncoder,
        firstPosition: Int,
        count: Int,
        firstSlot: Int
    ) throws {
        guard count > 0, firstSlot >= 0, let shape = draftShape,
              let latent = draftLatent, let ring = draftRing,
              let main = draftMain, draftWidth > 0 else { return }
        let latentWidth = shape.latentWidth
        guard latentWidth > 0, firstSlot + count <= draftRingSlots else { return }
        let floatBytes = MemoryLayout<Float>.stride
        try encodeDraftMainX(encoder, slots: count, firstSlot: firstSlot)
        let latentOffset = firstSlot * latentWidth * floatBytes
        let mainOffset = firstSlot * shapes.hidden * floatBytes
        for (index, stage) in draftStages.enumerated() {
            guard let wkv = weights.tensor(.attnWkv, scope: .draft, layer: stage) else {
                throw DeepSeekV41EngineError.missingTensor("mtp.\(stage).attn.wkv")
            }
            try encodeGemv(
                encoder,
                weight: wkv,
                scale: weights.scaleTensor(.attnWkv, scope: .draft, layer: stage),
                inDim: shapes.hidden,
                outDim: latentWidth,
                input: main,
                output: latent,
                inputByteOffset: mainOffset,
                outputByteOffset: latentOffset,
                rows: count
            )
            try encodeNorm(
                encoder,
                input: latent,
                gain: vectors.gain(
                    .attnKvNorm, scope: .draft, layer: stage, width: latentWidth
                ),
                output: latent,
                width: latentWidth,
                rows: count,
                inputByteOffset: latentOffset,
                outputByteOffset: latentOffset
            )
            try encodeRope(
                encoder,
                vector: latent,
                rowWidth: latentWidth,
                headDim: 0,
                sliceStart: shape.latentRopeStart,
                sliceLength: shape.latentRopeWidth,
                table: .window,
                latent: true,
                position: firstPosition,
                batch: count,
                byteOffset: latentOffset
            )
            try encodeCopy(
                encoder,
                from: latent,
                to: ring,
                count: count * latentWidth,
                sourceByteOffset: latentOffset,
                destinationByteOffset: (index * draftRingSlots + firstSlot)
                    * latentWidth * floatBytes
            )
        }
    }

    /// Brings the draft rings up to `positions` and returns how many rows it added.
    ///
    /// Only the positions the rings do not already hold are projected, so a live turn
    /// adds one row per decoded token and a turn that starts with the drafter enabled
    /// seeds the whole window once. `positions` is clamped to what the cache holds:
    /// a ring row for a position the target never ran would be attended over as if it
    /// were real.
    @discardableResult
    public func seedDraftRings(through positions: Int) throws -> Int {
        guard capturesDraftInput else { return 0 }
        guard draftShape != nil, !draftStages.isEmpty,
              draftWidth > 0, draftRing != nil, draftLatent != nil else { return 0 }
        let target = max(0, min(positions, cache.storedPositions, draftCapturedThrough))
        let first = max(draftSeededPositions, max(0, target - draftRingSlots))
        guard target > first else { return 0 }
        let commandBuffer = try makeCommandBuffer()
        let encoder = try makeEncoder(commandBuffer)
        var position = first
        while position < target {
            let slot = position % draftRingSlots
            let run = min(target - position, draftRingSlots - slot)
            try encodeDraftSeed(
                encoder, firstPosition: position, count: run, firstSlot: slot
            )
            position += run
        }
        encoder.endEncoding()
        try commit(commandBuffer, stage: "draftSeed")
        draftSeededPositions = target
        return target - first
    }

    /// One stage's seeded ring, slot 0 first. For a parity harness: the graph reads
    /// the ring on the device and never needs it back.
    public func draftRing(index: Int) -> [[Float]] {
        guard let shape = draftShape, let ring = draftRing,
              draftStages.indices.contains(index) else { return [] }
        let latentWidth = shape.latentWidth
        guard latentWidth > 0 else { return [] }
        let pointer = ring.contents().assumingMemoryBound(to: Float.self)
        return (0..<draftRingSlots).map { slot in
            Array(
                UnsafeBufferPointer(
                    start: pointer + (index * draftRingSlots + slot) * latentWidth,
                    count: latentWidth
                )
            )
        }
    }

    /// Which ring belongs to a stage. The rings are indexed by the stage's position in
    /// `draftStages`, not by its layer id, so a `mtp.N` numbering that does not start
    /// at zero still lands in its own ring.
    private func draftRingIndex(of stage: Int) -> Int? {
        draftStages.firstIndex(of: stage)
    }

    /// The block's tokens: the token being drafted from, then `dspark_noise_token_id`
    /// to fill the block (`DSparkBlock.forward_embed`).
    private func draftStackTokens(seed token: Int) -> [Int] {
        let size = max(1, config.dsparkBlockSize)
        let noise = config.dsparkNoiseTokenID >= 0 ? config.dsparkNoiseTokenID : 0
        return [token] + Array(repeating: noise, count: size - 1)
    }

    /// One draft stage's attention sub-layer, over the block's positions.
    ///
    /// Unlike every other attention in this file it reads no cache. The keys are the
    /// stage's own ring — the target's latents, seeded by `seedDraftRings` — followed
    /// by the block's own rows, and ONE index list serves every query: the block is
    /// not causal inside itself, so draft position 0 sees draft position 4. A port
    /// that masked siblings from each other computes a different graph, and the
    /// difference is invisible in the logit magnitudes (`Tools/dsv41_goldens.py
    /// dspark_block`).
    ///
    /// Query and output positions are `startPosition + 1 + offset`: the ring row for
    /// `startPosition` was written by the seed, so the block occupies the positions
    /// AFTER it.
    private func encodeDraftAttentionStage(
        _ encoder: MTLComputeCommandEncoder,
        stage: Int,
        startPosition: Int,
        count: Int
    ) throws {
        guard let shape = draftShape, count > 0,
              let ringIndex = draftRingIndex(of: stage),
              let ring = draftRing, let keys = draftKeys,
              draftRingSlots > 0, draftKeyRows > 0 else { return }
        let latentWidth = shape.latentWidth
        guard latentWidth > 0, shapes.hidden > 0 else { return }
        let first = startPosition + 1
        let floatBytes = MemoryLayout<Float>.stride

        // The coefficients the collapse uses, then the collapse itself. On the first
        // stage the mix is the identity the embedding block wrote.
        try encodeHyperConnectionCoefficients(
            encoder,
            layer: stage,
            scope: .draft,
            function: .hcAttnFn,
            base: .hcAttnBase,
            scale: .hcAttnScale,
            pre: workspace.hcAttentionPre,
            post: workspace.hcAttentionPost,
            comb: workspace.hcAttentionComb,
            count: count
        )
        for slot in 0..<count {
            try encodeHyperConnectionPre(
                encoder,
                mix: workspace.hcMix,
                output: workspace.normed,
                snapshotting: true,
                slot: slot
            )
        }
        try encodeNorm(
            encoder,
            input: workspace.normed,
            gain: vectors.gain(
                .attnNorm, scope: .draft, layer: stage, width: shapes.hidden
            ),
            output: workspace.normed,
            width: shapes.hidden,
            rows: count
        )

        // The query rail: down to the lora rank, normed there, back up to every head,
        // then its own rope payload rotated at the block's positions.
        let rank = max(0, config.qLoraRank)
        if rank > 0 {
            guard let down = weights.tensor(.attnWqA, scope: .draft, layer: stage) else {
                throw DeepSeekV41EngineError.missingTensor("mtp.\(stage).attn.wq_a")
            }
            try encodeGemv(
                encoder,
                weight: down,
                scale: weights.scaleTensor(.attnWqA, scope: .draft, layer: stage),
                inDim: shapes.hidden,
                outDim: rank,
                input: workspace.normed,
                output: workspace.reduced,
                rows: count
            )
            try encodeNorm(
                encoder,
                input: workspace.reduced,
                gain: vectors.gain(
                    .attnWqANorm, scope: .draft, layer: stage, width: rank
                ),
                output: workspace.reduced,
                width: rank,
                rows: count
            )
        }
        guard let up = weights.tensor(.attnWqB, scope: .draft, layer: stage) else {
            throw DeepSeekV41EngineError.missingTensor("mtp.\(stage).attn.wq_b")
        }
        try encodeGemv(
            encoder,
            weight: up,
            scale: weights.scaleTensor(.attnWqB, scope: .draft, layer: stage),
            inDim: rank > 0 ? rank : shapes.hidden,
            outDim: shapes.queryWidth,
            input: rank > 0 ? workspace.reduced : workspace.normed,
            output: workspace.query,
            rows: count
        )
        try encodeRope(
            encoder,
            vector: workspace.query,
            rowWidth: shape.queryWidth,
            headDim: shape.qkHeadDim,
            sliceStart: shape.queryRopeStart,
            sliceLength: shape.queryRopeWidth,
            table: .window,
            latent: false,
            position: first,
            batch: count
        )

        // The block's OWN latents come from the draft stack, not from the ring: the
        // ring holds what the TARGET saw, these are what the drafter is adding.
        guard let wkv = weights.tensor(.attnWkv, scope: .draft, layer: stage) else {
            throw DeepSeekV41EngineError.missingTensor("mtp.\(stage).attn.wkv")
        }
        try encodeGemv(
            encoder,
            weight: wkv,
            scale: weights.scaleTensor(.attnWkv, scope: .draft, layer: stage),
            inDim: shapes.hidden,
            outDim: latentWidth,
            input: workspace.normed,
            output: workspace.latent,
            rows: count
        )
        try encodeNorm(
            encoder,
            input: workspace.latent,
            gain: vectors.gain(
                .attnKvNorm, scope: .draft, layer: stage, width: latentWidth
            ),
            output: workspace.latent,
            width: latentWidth,
            rows: count
        )
        try encodeRope(
            encoder,
            vector: workspace.latent,
            rowWidth: latentWidth,
            headDim: 0,
            sliceStart: shape.latentRopeStart,
            sliceLength: shape.latentRopeWidth,
            table: .window,
            latent: true,
            position: first,
            batch: count
        )

        // Keys: the ring's live prefix in slot order, then the block's rows. The ring
        // is contiguous from slot 0 for exactly `min(window, startPosition + 1)` rows
        // because the seed writes `position % window` in position order.
        let live = min(draftRingSlots, max(0, startPosition + 1))
        guard live + count <= draftKeyRows else {
            throw DeepSeekV41EngineError.allocationFailed(
                "a draft attention reads \(live + count) rows against the "
                    + "\(draftKeyRows) the key block holds"
            )
        }
        if live > 0 {
            try encodeCopy(
                encoder,
                from: ring,
                to: keys,
                count: live * latentWidth,
                sourceByteOffset: ringIndex * draftRingSlots * latentWidth * floatBytes
            )
        }
        try encodeCopy(
            encoder,
            from: workspace.latent,
            to: keys,
            count: count * latentWidth,
            destinationByteOffset: live * latentWidth * floatBytes
        )
        encoder.memoryBarrier(scope: .buffers)

        try encodeDraftAttentionDispatch(
            encoder,
            shape: shape,
            stage: stage,
            slots: count,
            rows: live + count
        )

        // The output's rope payload is conjugated back out at ITS OWN position, then
        // the grouped `wo_a` and `wo_b` project it home.
        if shape.outputCarriesRope {
            try encodeRope(
                encoder,
                vector: workspace.attentionOut,
                rowWidth: shapes.attentionOutputWidth,
                headDim: shape.vHeadDim,
                sliceStart: shape.outputRopeStart,
                sliceLength: shape.latentRopeWidth,
                table: .window,
                latent: true,
                position: first,
                inverse: true,
                batch: count
            )
        }
        if config.oLoraRank > 0,
           let down = weights.tensor(.attnWoA, scope: .draft, layer: stage) {
            try encodeBlockDiagonalProjection(
                encoder,
                weight: down,
                scale: weights.scaleTensor(.attnWoA, scope: .draft, layer: stage),
                groups: shape.outputGroups,
                inDim: shapes.attentionOutputWidth,
                outDim: shapes.outputReducedWidth,
                input: workspace.attentionOut,
                output: workspace.reduced,
                rows: count
            )
        }
        guard let output = weights.tensor(.attnWoB, scope: .draft, layer: stage) else {
            throw DeepSeekV41EngineError.missingTensor("mtp.\(stage).attn.wo_b")
        }
        let hasDown = config.oLoraRank > 0
        try encodeGemv(
            encoder,
            weight: output,
            scale: weights.scaleTensor(.attnWoB, scope: .draft, layer: stage),
            inDim: hasDown ? shapes.outputReducedWidth : shapes.attentionOutputWidth,
            outDim: shapes.hidden,
            input: hasDown ? workspace.reduced : workspace.attentionOut,
            output: workspace.output,
            rows: count
        )
        for slot in 0..<count {
            try encodeHyperConnectionPost(
                encoder,
                output: workspace.output,
                gains: workspace.hcAttentionPost,
                comb: workspace.hcAttentionComb,
                slot: slot
            )
        }
    }

    /// One attention dispatch over the draft key block, every slot reading the SAME
    /// rows.
    ///
    /// The kernel's slot dimension exists so a block's positions can share one launch;
    /// its `keyRowStride` is what separates them. Zero is the draft's case: the index
    /// list is identical for every query, so the stride is zero and the per-slot row
    /// count repeats.
    private func encodeDraftAttentionDispatch(
        _ encoder: MTLComputeCommandEncoder,
        shape: DeepSeekV41AttentionShape,
        stage: Int,
        slots: Int,
        rows: Int
    ) throws {
        guard let keys = draftKeys, rows > 0, slots > 0 else { return }
        encoder.setComputePipelineState(pipelines.attentionF32)
        encoder.setBuffer(workspace.query, offset: 0, index: 0)
        encoder.setBuffer(keys, offset: 0, index: 1)
        let sink = vectors.buffer(.attnSink, scope: .draft, layer: stage)
            .flatMap { $0.length >= shape.numHeads * MemoryLayout<Float>.stride ? $0 : nil }
            ?? sinkDisabled
        guard let sink else {
            throw DeepSeekV41EngineError.allocationFailed("the attention sink placeholder")
        }
        encoder.setBuffer(sink, offset: 0, index: 2)
        encoder.setBuffer(workspace.attentionOut, offset: 0, index: 3)
        var rowCount = UInt32(rows)
        var heads = UInt32(shape.numHeads)
        var qkHeadDim = UInt32(shape.qkHeadDim)
        var valueDim = UInt32(shape.vHeadDim)
        var width = UInt32(shape.latentWidth)
        encoder.setBytes(&rowCount, length: 4, index: 4)
        encoder.setBytes(&heads, length: 4, index: 5)
        encoder.setBytes(&qkHeadDim, length: 4, index: 6)
        encoder.setBytes(&valueDim, length: 4, index: 7)
        encoder.setBytes(&width, length: 4, index: 8)
        let scoreBytes = (
            (rows + Self.attentionReductionSlots) * MemoryLayout<Float>.stride + 15
        ) & ~15
        guard scoreBytes <= device.maxThreadgroupMemoryLength else {
            throw DeepSeekV41EngineError.allocationFailed(
                "\(rows) rows of draft attention scores need \(scoreBytes) bytes against "
                    + "a \(device.maxThreadgroupMemoryLength)-byte limit"
            )
        }
        encoder.setThreadgroupMemoryLength(scoreBytes, index: 0)
        var plan = DeepSeekV41AttentionSlotPlan(
            slotCount: UInt32(slots),
            keyRowStride: 0
        )
        encoder.setBytes(
            &plan, length: MemoryLayout<DeepSeekV41AttentionSlotPlan>.stride, index: 9
        )
        let counts = [UInt32](repeating: UInt32(rows), count: slots)
        counts.withUnsafeBytes { bytes in
            encoder.setBytes(bytes.baseAddress!, length: bytes.count, index: 10)
        }
        dispatch(encoder, threadgroups:
            MTLSize(width: shape.numHeads * slots, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: Self.attentionThreadgroupWidth, height: 1, depth: 1
            )
        )
        encoder.memoryBarrier(scope: .buffers)
    }

    /// One draft stage's attention sub-layer, as the stack it leaves behind.
    ///
    /// Returns `[position][copy][hidden]`, which is what the host block records as
    /// `Trace.postAttention` — the residual after `hc_post` has mixed the projected
    /// attention output back in. Stage 0 only: every later stage reads the FFN output
    /// of the one before it, which does not exist until the mixture is built.
    public func draftAttentionStack(
        token: Int,
        startPosition: Int,
        stage: Int? = nil
    ) throws -> [[[Float]]] {
        guard let first = draftStages.first, let shape = draftShape,
              draftSeededPositions >= startPosition + 1 else { return [] }
        let target = stage ?? first
        guard target == first else { return [] }
        let tokens = draftStackTokens(seed: token)
        try encodeEmbeddingBlock(tokens, startPosition: startPosition + 1)
        let commandBuffer = try makeCommandBuffer()
        let encoder = try makeEncoder(commandBuffer)
        try encodeDraftAttentionStage(
            encoder, stage: target, startPosition: startPosition, count: tokens.count
        )
        encoder.endEncoding()
        try commit(commandBuffer, stage: "draftAttention")
        let pointer = workspace.streams.contents().assumingMemoryBound(to: Float.self)
        let stride = mult * shapes.hidden
        return (0..<tokens.count).map { slot in
            (0..<mult).map { copy in
                Array(
                    UnsafeBufferPointer(
                        start: pointer + slot * stride + copy * shapes.hidden,
                        count: shapes.hidden
                    )
                )
            }
        }
    }

    /// One draft stage's feed-forward, over the block's positions.
    ///
    /// The shape is a backbone layer's (`hc_ffn_fn` coefficients, `ffn_norm`, the
    /// router, the mixture), with two differences that are the whole of DSpark's
    /// feed-forward story: the mix the collapse uses is the ATTENTION sub-layer's
    /// `pre` (a backbone layer does exactly the same), and the router runs under
    /// `draftExpertCounts` — 128 routed and 3 active on the published checkpoint
    /// against the backbone's 384 and 6.
    ///
    /// The experts are read through the shard mappings rather than the arena. The
    /// arena is keyed by `(layer, expert)`, and a draft stage's layer 0 is the
    /// BACKBONE's layer 0, so sharing it would serve one model's expert to the other.
    private func encodeDraftFeedForwardFront(
        _ encoder: MTLComputeCommandEncoder,
        stage: Int,
        count: Int
    ) throws {
        guard count > 0, shapes.hidden > 0 else { return }
        try encodeHyperConnectionCoefficients(
            encoder,
            layer: stage,
            scope: .draft,
            function: .hcFfnFn,
            base: .hcFfnBase,
            scale: .hcFfnScale,
            pre: workspace.hcFFNPre,
            post: workspace.hcFFNPost,
            comb: workspace.hcFFNComb,
            count: count
        )
        for slot in 0..<count {
            try encodeHyperConnectionPre(
                encoder,
                mix: workspace.hcAttentionPre,
                output: workspace.normed,
                snapshotting: true,
                slot: slot
            )
        }
        try encodeNorm(
            encoder,
            input: workspace.normed,
            gain: vectors.gain(.ffnNorm, scope: .draft, layer: stage, width: shapes.hidden),
            output: workspace.normed,
            width: shapes.hidden,
            rows: count
        )
    }

    /// The mixture half, which reads the routing the host read back out of
    /// `ffnNorm`'s output.
    private func encodeDraftFeedForwardMixture(
        _ encoder: MTLComputeCommandEncoder,
        stage: Int,
        routing: [DeepSeekV41Routing],
        count: Int
    ) throws {
        guard count > 0, shapes.hidden > 0 else { return }
        for slot in 0..<count {
            try encodeRoutedExperts(
                layer: stage,
                encoder: encoder,
                scope: .draft,
                routing: routing.indices.contains(slot) ? routing[slot] : nil,
                residents: nil,
                slot: slot
            )
            try encodeSharedExpert(
                layer: stage, encoder: encoder, scope: .draft, slot: slot
            )
        }
        for slot in 0..<count {
            try encodeHyperConnectionPost(
                encoder,
                output: workspace.moeOut,
                gains: workspace.hcFFNPost,
                comb: workspace.hcFFNComb,
                slot: slot
            )
            // The mix the NEXT stage's attention collapses with is this FFN's `pre`,
            // which is `mult` wide per position — not the projection's row count.
            try encodeCopy(
                encoder,
                from: workspace.hcFFNPre,
                to: workspace.hcMix,
                count: mult,
                sourceByteOffset: workspace.slotOffset(slot, width: mult),
                destinationByteOffset: workspace.slotOffset(slot, width: mult)
            )
        }
    }

    /// The draft block's router, for one stage, over the block's positions.
    private func encodeDraftRouter(
        _ encoder: MTLComputeCommandEncoder,
        stage: Int,
        count: Int
    ) throws {
        let counts = config.draftExpertCounts
        guard let gate = weights.tensor(.routerWeight, scope: .draft, layer: stage) else {
            throw DeepSeekV41EngineError.missingTensor("mtp.\(stage).ffn.gate")
        }
        try encodeGemv(
            encoder,
            weight: gate,
            scale: weights.scaleTensor(.routerWeight, scope: .draft, layer: stage),
            inDim: shapes.hidden,
            outDim: counts.routed,
            input: workspace.normed,
            output: workspace.routerLogits,
            rows: count
        )
        encoder.memoryBarrier(scope: .buffers)
        try encodeRouter(
            encoder,
            layer: stage,
            scope: .draft,
            expertCount: counts.routed,
            activated: counts.activated,
            count: count
        )
    }

    /// One full draft round's hidden states: every stage in order, over the block's
    /// positions, starting from the draft stack.
    ///
    /// Returns `[stage][position][copy][hidden]`, which is what the host block records
    /// as `Trace.stageOutputs` — the residual each stage leaves behind, after both of
    /// its sub-layers. The head is NOT run: it is the last stage's `hc_pre`, a norm, a
    /// 129,280-row projection and the Markov chain, and the chain needs one round trip
    /// per drawn token, which makes it a seam of its own.
    public func draftStageOutputs(
        token: Int,
        startPosition: Int
    ) throws -> [[[[Float]]]] {
        try runDraftStages(token: token, startPosition: startPosition, collecting: true)
    }

    /// The stack every position left after the last stage, `[position][copy][hidden]`.
    private func draftStackSnapshot(count: Int) -> [[[Float]]] {
        let pointer = workspace.streams.contents().assumingMemoryBound(to: Float.self)
        let stride = mult * shapes.hidden
        return (0..<count).map { slot in
            (0..<mult).map { copy in
                Array(
                    UnsafeBufferPointer(
                        start: pointer + slot * stride + copy * shapes.hidden,
                        count: shapes.hidden
                    )
                )
            }
        }
    }

    /// Runs every draft stage for the block and leaves `streams` and `hcMix` holding
    /// what the last stage produced.
    @discardableResult
    private func runDraftStages(
        token: Int,
        startPosition: Int,
        collecting: Bool = false
    ) throws -> [[[[Float]]]] {
        guard !draftStages.isEmpty, draftShape != nil,
              draftSeededPositions >= startPosition + 1 else { return [] }
        let tokens = draftStackTokens(seed: token)
        let count = tokens.count
        try encodeEmbeddingBlock(tokens, startPosition: startPosition + 1)
        let activated = config.draftExpertCounts.activated
        var outputs: [[[[Float]]]] = []

        for stage in draftStages {
            var command = try makeCommandBuffer()
            var encoder = try makeEncoder(command)
            try encodeDraftAttentionStage(
                encoder, stage: stage, startPosition: startPosition, count: count
            )
            encoder.endEncoding()
            try commit(command, stage: "draft attention (stage \(stage))")

            // The router's readback is what binds each expert's bytes, so it sits
            // between the two halves exactly as it does in a backbone layer.
            command = try makeCommandBuffer()
            encoder = try makeEncoder(command)
            try encodeDraftFeedForwardFront(encoder, stage: stage, count: count)
            try encodeDraftRouter(encoder, stage: stage, count: count)
            encoder.endEncoding()
            try commit(command, stage: "draft ffn front (stage \(stage))")
            let routings = (0..<count).map { readRouting(slot: $0, activated: activated) }

            command = try makeCommandBuffer()
            encoder = try makeEncoder(command)
            try encodeDraftFeedForwardMixture(
                encoder, stage: stage, routing: routings, count: count
            )
            encoder.endEncoding()
            try commit(command, stage: "draft ffn (stage \(stage))")

            if collecting { outputs.append(draftStackSnapshot(count: count)) }
        }
        return outputs
    }

    /// The last draft stage's head: `hc_pre` with the final mix, `norm`, and the
    /// model's own vocabulary projection.
    ///
    /// `DSparkBlock.forward_head` normalizes the COLLAPSE of the last stage's stack
    /// with the mix that stage's feed-forward handed on, then projects with the shared
    /// `head` — the backbone's module, aliased into every draft stage rather than
    /// published under `mtp.N`. The logits are kept for every position here (a verify
    /// needs all of them), unlike `finishBlock`, which only ever reads the last.
    private func encodeDraftHead(
        _ encoder: MTLComputeCommandEncoder,
        stage: Int,
        count: Int
    ) throws {
        guard count > 0, let collapsed = draftCollapsed, let logits = draftHeadLogits else {
            return
        }
        for slot in 0..<count {
            try encodeHyperConnectionPre(
                encoder,
                mix: workspace.hcMix,
                output: collapsed,
                snapshotting: false,
                slot: slot
            )
        }
        // NOT in place: `forward_head` scores the confidence head on the collapse
        // BEFORE the norm, so the pre-norm vector has to survive.
        try encodeNorm(
            encoder,
            input: collapsed,
            gain: vectors.gain(.draftNorm, scope: .draft, layer: stage, width: shapes.hidden),
            output: workspace.output,
            width: shapes.hidden,
            rows: count
        )
        let head = weights.tensor(.lmHead)
            ?? (config.tieWordEmbeddings ? weights.tensor(.tokenEmbedding) : nil)
        guard let head else { throw DeepSeekV41EngineError.missingTensor("head.weight") }
        try encodeGemv(
            encoder,
            weight: head,
            scale: weights.scaleTensor(.lmHead),
            inDim: shapes.hidden,
            outDim: config.vocabSize,
            input: workspace.output,
            output: logits,
            rows: count
        )
    }

    /// One row of the Markov head's embedding table, by token id.
    ///
    /// The same lookup kernel the model's own embedding uses: a table is a table, and
    /// the Markov table is BF16 rows of `dspark_markov_rank` values.
    private func encodeDraftMarkovRow(
        _ encoder: MTLComputeCommandEncoder,
        token: Int,
        stage: Int
    ) throws {
        guard let output = draftMarkovEmbedRow else { return }
        guard let table = weights.tensor(.draftMarkovEmbed, scope: .draft, layer: stage) else {
            throw DeepSeekV41EngineError.missingTensor("mtp.\(stage).markov_head.embed")
        }
        let scale = weights.scaleTensor(.draftMarkovEmbed, scope: .draft, layer: stage)
        guard let kernel = DeepSeekV41DevicePlan.embeddingKernel(tensor: table, scale: scale),
              let buffer = shardBuffer(table) else {
            throw DeepSeekV41EngineError.unsupportedDtype(
                "mtp.\(stage).markov_head.embed", table.dtype
            )
        }
        let pointer = workspace.tokenIDs.contents().assumingMemoryBound(to: UInt32.self)
        pointer[0] = UInt32(max(0, min(token, table.rows - 1)))
        var weightOffset = UInt64(table.byteOffset)
        var width = UInt32(table.columns)
        if kernel == DeepSeekV41Kernels.bf16Embedding {
            encoder.setComputePipelineState(pipelines.embeddingBF16)
            encoder.setBuffer(buffer, offset: 0, index: 0)
            encoder.setBuffer(workspace.tokenIDs, offset: 0, index: 1)
            encoder.setBuffer(output, offset: 0, index: 2)
            encoder.setBytes(&weightOffset, length: 8, index: 3)
            encoder.setBytes(&width, length: 4, index: 4)
        } else {
            guard let scale, let scaleBuffer = shardBuffer(scale) else {
                throw DeepSeekV41EngineError.missingTensor(
                    "mtp.\(stage).markov_head.embed scale"
                )
            }
            var scaleOffset = UInt64(scale.byteOffset)
            encoder.setComputePipelineState(pipelines.embeddingMXFP8)
            encoder.setBuffer(buffer, offset: 0, index: 0)
            encoder.setBuffer(workspace.tokenIDs, offset: 0, index: 1)
            encoder.setBuffer(output, offset: 0, index: 2)
            encoder.setBuffer(scaleBuffer, offset: 0, index: 3)
            encoder.setBytes(&weightOffset, length: 8, index: 4)
            encoder.setBytes(&scaleOffset, length: 8, index: 5)
            encoder.setBytes(&width, length: 4, index: 6)
        }
        dispatch(encoder, threads:
            MTLSize(width: table.columns, height: 1, depth: 1),
            threadsPerThreadgroup: threadgroup(table.columns)
        )
        encoder.memoryBarrier(scope: .buffers)
    }

    /// One drafting round's head logits: every block position, unbiased.
    ///
    /// The Markov bias is NOT applied here because it depends on the token drawn at the
    /// previous step, which is the caller's to decide (`draftStep`).
    public func draftHeadLogits(
        token: Int,
        startPosition: Int
    ) throws -> [[Float]] {
        try runDraftStages(token: token, startPosition: startPosition)
        guard let stage = draftStages.last, let logits = draftHeadLogits else { return [] }
        let count = draftStackTokens(seed: token).count
        let commandBuffer = try makeCommandBuffer()
        let encoder = try makeEncoder(commandBuffer)
        try encodeDraftHead(encoder, stage: stage, count: count)
        encoder.endEncoding()
        try commit(commandBuffer, stage: "draft head")
        let pointer = logits.contents().assumingMemoryBound(to: Float.self)
        return (0..<count).map { slot in
            Array(
                UnsafeBufferPointer(
                    start: pointer + slot * config.vocabSize, count: config.vocabSize
                )
            )
        }
    }

    /// One drafting step's Markov bias and confidence, for the token the chain is at.
    ///
    /// `DSparkBlock.forward_head` adds `markov_head(embed(token_i))` to step `i`'s draft
    /// logits and scores `confidence_head([x_i, markov_embed(token_i)])`, where
    /// `token_i` is the token the chain consumed at that step — the seed for step 0 and
    /// the DRAFT's own choice afterwards. Both read the embedding of that one token, so
    /// they cost one round trip, not two.
    public func draftStep(
        index: Int,
        previousToken: Int
    ) throws -> (bias: [Float], confidence: Float)? {
        guard let stage = draftStages.last,
              let bias = draftMarkovBias,
              let embedRow = draftMarkovEmbedRow,
              let confidenceInput = draftConfidenceInput,
              let confidenceOut = draftConfidenceOut,
              let collapsed = draftCollapsed,
              index >= 0, index < max(1, config.dsparkBlockSize) else { return nil }
        guard let head = weights.tensor(.draftMarkovHead, scope: .draft, layer: stage),
              let projection = weights.tensor(.draftConfidence, scope: .draft, layer: stage) else {
            throw DeepSeekV41EngineError.missingTensor("mtp.\(stage).markov_head.head")
        }
        let rank = embedRow.length / MemoryLayout<Float>.stride
        let commandBuffer = try makeCommandBuffer()
        let encoder = try makeEncoder(commandBuffer)
        try encodeDraftMarkovRow(encoder, token: previousToken, stage: stage)
        try encodeGemv(
            encoder,
            weight: head,
            scale: weights.scaleTensor(.draftMarkovHead, scope: .draft, layer: stage),
            inDim: rank,
            outDim: config.vocabSize,
            input: embedRow,
            output: bias
        )
        // `cat([hidden, markov_embed])` then one row: the projection is [1][hidden + rank].
        try encodeCopy(
            encoder,
            from: collapsed,
            to: confidenceInput,
            count: shapes.hidden,
            sourceByteOffset: workspace.slotOffset(index, width: shapes.hidden)
        )
        try encodeCopy(
            encoder,
            from: embedRow,
            to: confidenceInput,
            count: rank,
            destinationByteOffset: shapes.hidden * MemoryLayout<Float>.stride
        )
        encoder.memoryBarrier(scope: .buffers)
        try encodeGemv(
            encoder,
            weight: projection,
            scale: weights.scaleTensor(.draftConfidence, scope: .draft, layer: stage),
            inDim: min(shapes.hidden + rank, projection.columns),
            outDim: 1,
            input: confidenceInput,
            output: confidenceOut
        )
        encoder.endEncoding()
        try commit(commandBuffer, stage: "draft step")
        let biasPointer = bias.contents().assumingMemoryBound(to: Float.self)
        let confidencePointer = confidenceOut.contents().assumingMemoryBound(to: Float.self)
        return (
            Array(UnsafeBufferPointer(start: biasPointer, count: config.vocabSize)),
            confidencePointer[0]
        )
    }

    private func encodeHyperConnectionPre(
        _ encoder: MTLComputeCommandEncoder,
        mix: MTLBuffer,
        output: MTLBuffer,
        snapshotting: Bool,
        slot: Int = 0,
        mixByteOffset: Int? = nil,
        outputByteOffset: Int? = nil
    ) throws {
        let mixOffset = mixByteOffset ?? workspace.slotOffset(slot, width: mult)
        encoder.setComputePipelineState(pipelines.hcPre)
        encoder.setBuffer(
            workspace.streams,
            offset: workspace.slotOffset(slot, width: mult * shapes.hidden),
            index: 0
        )
        encoder.setBuffer(mix, offset: mixOffset, index: 1)
        encoder.setBuffer(
            output,
            offset: outputByteOffset ?? workspace.slotOffset(slot, width: shapes.hidden),
            index: 2
        )
        encoder.setBuffer(
            workspace.hcResidual,
            offset: workspace.slotOffset(slot, width: mult * shapes.hidden),
            index: 3
        )
        var width = UInt32(shapes.hidden)
        var copies = UInt32(mult)
        var snapshot = UInt32(snapshotting ? 1 : 0)
        encoder.setBytes(&width, length: 4, index: 4)
        encoder.setBytes(&copies, length: 4, index: 5)
        encoder.setBytes(&snapshot, length: 4, index: 6)
        dispatch(encoder, threads:
            MTLSize(width: shapes.hidden, height: 1, depth: 1),
            threadsPerThreadgroup: threadgroup(shapes.hidden)
        )
        encoder.memoryBarrier(scope: .buffers)
    }

    /// `hc_post`: expand `output` to every copy and mix the snapshotted block input
    /// back in through `comb`.
    private func encodeHyperConnectionPost(
        _ encoder: MTLComputeCommandEncoder,
        output: MTLBuffer,
        gains: MTLBuffer,
        comb: MTLBuffer,
        slot: Int = 0
    ) throws {
        let stackOffset = workspace.slotOffset(slot, width: mult * shapes.hidden)
        encoder.setComputePipelineState(pipelines.hcPost)
        encoder.setBuffer(
            output, offset: workspace.slotOffset(slot, width: shapes.hidden), index: 0
        )
        encoder.setBuffer(workspace.hcResidual, offset: stackOffset, index: 1)
        encoder.setBuffer(gains, offset: workspace.slotOffset(slot, width: mult), index: 2)
        encoder.setBuffer(
            comb, offset: workspace.slotOffset(slot, width: mult * mult), index: 3
        )
        encoder.setBuffer(workspace.streams, offset: stackOffset, index: 4)
        var width = UInt32(shapes.hidden)
        var copies = UInt32(mult)
        encoder.setBytes(&width, length: 4, index: 5)
        encoder.setBytes(&copies, length: 4, index: 6)
        dispatch(encoder, threads:
            MTLSize(width: shapes.hidden, height: mult, depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: threadgroup(shapes.hidden).width, height: 1, depth: 1
            )
        )
        encoder.memoryBarrier(scope: .buffers)
    }

    private func encodeCopy(
        _ encoder: MTLComputeCommandEncoder,
        from source: MTLBuffer,
        to destination: MTLBuffer,
        count: Int,
        sourceByteOffset: Int = 0,
        destinationByteOffset: Int = 0
    ) throws {
        guard count > 0 else { return }
        encoder.setComputePipelineState(pipelines.copy)
        encoder.setBuffer(source, offset: sourceByteOffset, index: 0)
        encoder.setBuffer(destination, offset: destinationByteOffset, index: 1)
        var length = UInt32(count)
        encoder.setBytes(&length, length: 4, index: 2)
        dispatch(encoder, threads:
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: threadgroup(count)
        )
        encoder.memoryBarrier(scope: .buffers)
    }

    /// Rotates the rope slice of every `headDim`-wide block in `vector`.
    ///
    /// `sliceStart`/`sliceLength` select the rotated slice inside each block, which is
    /// how the decoupled payload keeps the `d_nope` prefix out of the rotation, and
    /// `inverse` conjugates it so the attention output can be returned to the
    /// unrotated frame its projection was trained on.
    private func encodeRope(
        _ encoder: MTLComputeCommandEncoder,
        vector: MTLBuffer,
        rowWidth: Int,
        headDim: Int,
        sliceStart: Int,
        sliceLength: Int,
        table: DeepSeekV41RopeTable,
        latent: Bool,
        position: Int,
        inverse: Bool = false,
        batch: Int = 1,
        byteOffset: Int = 0
    ) throws {
        let tables = latent ? latentFrequencies : queryFrequencies
        guard let frequencies = tables[table] else {
            throw DeepSeekV41EngineError.allocationFailed("a RoPE frequency table")
        }
        let pairCount = max(0, sliceLength) / 2
        guard pairCount > 0 else { return }
        encoder.setComputePipelineState(pipelines.rope)
        encoder.setBuffer(vector, offset: byteOffset, index: 0)
        encoder.setBuffer(frequencies, offset: 0, index: 1)
        var width = UInt32(rowWidth)
        var localHeadDim = UInt32(max(0, headDim))
        var pairs = UInt32(min(pairCount, frequencies.length / MemoryLayout<Float>.stride))
        var base = UInt32(max(0, position))
        // One row per consecutive position: the kernel reads the token from
        // `thread_position_in_grid.y` and rotates at `basePosition + tokenIdx`.
        var batchCount = UInt32(max(1, batch))
        var offset = UInt32(max(0, sliceStart))
        var conjugate: UInt32 = inverse ? 1 : 0
        encoder.setBytes(&width, length: 4, index: 2)
        encoder.setBytes(&localHeadDim, length: 4, index: 3)
        encoder.setBytes(&pairs, length: 4, index: 4)
        encoder.setBytes(&base, length: 4, index: 5)
        encoder.setBytes(&batchCount, length: 4, index: 6)
        encoder.setBytes(&offset, length: 4, index: 7)
        encoder.setBytes(&conjugate, length: 4, index: 8)
        dispatch(encoder, threads:
            MTLSize(width: Int(pairs), height: max(1, batch), depth: 1),
            threadsPerThreadgroup: threadgroup(Int(pairs))
        )
        encoder.memoryBarrier(scope: .buffers)
    }

    /// `byteOffset` is a byte offset into the cache buffer; the kernels address half
    /// elements, so it is divided here rather than at every call site.
    private func encodeStore(
        _ encoder: MTLComputeCommandEncoder,
        latent: MTLBuffer,
        latentOffset: Int = 0,
        cacheBuffer: MTLBuffer?,
        byteOffset: Int,
        physicalRow: Int
    ) throws {
        guard byteOffset >= 0, let cacheBuffer else {
            throw DeepSeekV41EngineError.allocationFailed("a cache row")
        }
        let elementOffset = byteOffset / max(1, geometry.precision.valueBytesPerElement)
        encoder.setComputePipelineState(pipelines.storeLatent)
        encoder.setBuffer(latent, offset: latentOffset, index: 0)
        encoder.setBuffer(cacheBuffer, offset: 0, index: 1)
        var offset = UInt64(elementOffset)
        var width = UInt32(shapes.latentWidth)
        var row = UInt32(max(0, physicalRow))
        encoder.setBytes(&offset, length: 8, index: 2)
        encoder.setBytes(&width, length: 4, index: 3)
        encoder.setBytes(&row, length: 4, index: 4)
        dispatch(encoder, threads:
            MTLSize(width: shapes.latentWidth, height: 1, depth: 1),
            threadsPerThreadgroup: threadgroup(shapes.latentWidth)
        )
        encoder.memoryBarrier(scope: .buffers)
    }

    private func encodeGather(
        _ encoder: MTLComputeCommandEncoder,
        cacheBuffer: MTLBuffer,
        byteOffset: Int,
        rowIndices: MTLBuffer,
        rowIndexOffset: Int,
        rowCount: Int,
        destinationRowOffset: Int
    ) throws {
        guard rowCount > 0 else { return }
        // The kernel indexes `rowIndices[row]` from zero, so the bound buffer has
        // to start at this gather's first row. Binding offset 0 here is what made
        // the compressed gather re-read the window rows: the compressed indices
        // are written after the window's in the shared list.
        let indexByteOffset = rowIndexOffset * MemoryLayout<UInt32>.stride
        let elementOffset = byteOffset / max(1, geometry.precision.valueBytesPerElement)
        encoder.setComputePipelineState(pipelines.gatherLatents)
        encoder.setBuffer(cacheBuffer, offset: 0, index: 0)
        encoder.setBuffer(rowIndices, offset: indexByteOffset, index: 1)
        encoder.setBuffer(workspace.gathered, offset: 0, index: 2)
        var offset = UInt64(elementOffset)
        var width = UInt32(shapes.latentWidth)
        var rows = UInt32(rowCount)
        var destination = UInt64(max(0, destinationRowOffset))
        encoder.setBytes(&offset, length: 8, index: 3)
        encoder.setBytes(&width, length: 4, index: 4)
        encoder.setBytes(&rows, length: 4, index: 5)
        encoder.setBytes(&destination, length: 8, index: 6)
        dispatch(encoder, threads:
            MTLSize(width: shapes.latentWidth, height: rowCount, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threadgroup(shapes.latentWidth).width, height: 1, depth: 1)
        )
    }

    /// Writes the gather's row list. The indices are cache rows (already ring
    /// mapped), which is why this is a host fill: the ring mapping is a pure
    /// function of the position.
    private func encodeRowIndices(
        _ rows: [Int],
        into buffer: MTLBuffer,
        at offset: Int
    ) throws {
        guard !rows.isEmpty else { return }
        guard offset + rows.count <= buffer.length / MemoryLayout<UInt32>.stride else {
            throw DeepSeekV41EngineError.allocationFailed(
                "\(offset + rows.count) gather rows against a "
                    + "\(buffer.length / MemoryLayout<UInt32>.stride)-row buffer"
            )
        }
        let pointer = buffer.contents().assumingMemoryBound(to: UInt32.self)
        for (index, row) in rows.enumerated() {
            pointer[offset + index] = UInt32(max(0, row))
        }
    }
}
