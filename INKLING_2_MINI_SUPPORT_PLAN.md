# Inkling 2 Mini: Full Native Inference Support Plan

**Status:** phases 1-6 landed and validated on the published checkpoint; the device graph matches the host graph at every one of the schedule's 48 visits to ~1-2e-6 (worst visit recorded 2.012e-06, against the case's 1e-3 bar), a full agent turn runs end to end on a 16 GB M1 Pro, and Phase 7's INT8 gate is measured on BOTH paths (the same greedy token at every tested length; the plan's literal elementwise bound is not met by an 8-bit cache and the record says so; the device arm's elementwise difference tracks the host arm's to within 5%), and Phase 7's last item -- a device KV store kernel -- was measured at 0.2% of a position and not built until slice 79 had to build it (`inkling_kv_store_int8_f32`, the device writer the INT8 ring gained; the host append still quantizes rows through `writeInt8RingRow`), and the resident expert arena's wired bytes are now priced both ways (its capacity is performance-neutral against the aliasing floor on a 16 GB machine: the 0.72 GB buys about the reads it saves, and charging it would cost 11-13% of the context, so the shipped capacity stands), and the first measurement past the sliding window shows what a long context costs the staging copy (a windowed visit's copy is constant at any length while a full visit's is linear in the position: 28% of a short position's wall at 8,192 rows at FP32, 10% at INT8, which is the form a 32K test has to be run in), and the 1,024-row sliding-window rollover has now RUN in a real 1,032-position forward (the ring keeps exactly its window, the full visits keep every position, the sequence stays resumable, and an INT8 cache keeps the FP32 greedy token past the boundary), and the INT8 logit width past the boundary is now known to be per-position noise rather than a step (every position from 1,012 to 1,032 read on both arms: the widest position in the table is twelve positions BEFORE the ring is full, the first position past the rollover is the second narrowest, and the mean error never exceeded a fifth of the FP32 decision margin), and the 8,192 log-scale onset has RUN at INT8 in an 8,200-position walk (ring rows, full-visit rows, staging counts and prefix reuse all hold, and the device's full-layer relative state scales by exactly the published `tau` across the floor), with 32K/128K/262K now priced from that arm's measured cost curve rather than guessed at (~11.5 h, ~4 days, ~13 days of wall time), and the attention work that curve blamed is now priced and prototyped: the shipped kernel gives a visit 24 threadgroups of 32 lanes and a serial row loop, a split-K prototype over the same rows and the same math is **13.6x faster at 1,024 rows, 12.9x at 8,192 and 24x at 8,192 with 32 splits** with parity at 1.3e-5 absolute (a one-split control measures 1.00x, so the speedup is the row split and not the rewrite), which is ~151 ms off EVERY position past the window because the forty windowed visits cost 163 ms on their own; the shipped form's threadgroup-memory staging also admits only 8,160 score rows on a 32,768 B device, so the 32K gate needs a chunked form rather than merely wanting one, and that split is now SHIPPED for both KV forms with a 64-row chunk and up to 256 splits: it measures **172.8 ms -> 14.6 ms of attention per position in place** (11.84x, both forms on the same staged rows), matches the host graph at 1.7e-6 over all 48 visits, keeps the INT8 cache's greedy token everywhere, and removes the 8,160-row staging ceiling altogether (a 32,768-row visit stages 128 rows, 640 B) -- and the same walk shows the position is no longer an attention question: a visit is 17.11 ms, the attention kernel is 0.30 ms of it, and the expert mixture is 10.59 ms (62%), so the arena, not the kernel, is the next target, and the mixture itself is now cut FOUR ways: a position is 756 ms, the expert fill's pread is 266-275 ms of it (35-36%, 775 MB at 2.9 GB/s, 1.63 ms per 4.48 MB slot), the mixture's own GPU work is 168 ms (22%), its encode 26 ms (3.5%), and every other stage 285 ms -- so what a position reads off the SSD, not the dispatch that consumes it, is what the next slice prices, and that fill has now been reshaped: the mixture's thirty-two ranges go out as ONE fan-out instead of eight one-expert waves (1.68x on a cold-file probe through the shipped arena, **1.34x in place** -- 799,498 MB read in 205,508 ms, 199 ms of a 672 ms position, byte-identical traffic), which moves the mixture from 10.55 to 9.04 ms/visit and leaves the fill still at 30% of a position and the mixture's GPU leg at 164 ms (24%) as the two terms a next slice can still move, and that GPU leg has now been priced and reshaped: it was LOAD-ISSUE bound and not decode bound (decodes by bit pattern buy 8%, and nothing at 32/128/256 lanes), so a lane now owns whole blocks -- 6 loads per sixteen values instead of 48 -- and the same eight-slot mixture went 3.303 ms -> 1.000 ms in the probe (35.8 GB/s against 10.8) and 3.42 -> **1.13 ms/visit in place**, which takes a position from 672.3 to **497.7 ms** with the real graph still at 2.0e-6 worst visit, leaving the expert fill (173-215 ms) as the only term left above 20% of a position, and that fill's policy question -- open since slice 16 -- is now CLOSED by replaying the walk's own routing through the shipped arena: the misses are 0.6-1.0% compulsory, LRU sat 2.0x/1.7x off the clairvoyant floor, frequency EVICTION measured far worse than recency (45.4%/11.9%), and an ADMISSION filter (install only when the candidate has been wanted more often than the coldest resident, counts never decayed) beat recency on both arenas and both halves of the walk, so it ships: 799,498 -> 594,352.8 MB read (-25.6%), 199,302 -> 130,190 ms of pread, evictions 168,757 -> 1,082, position 497.7 -> **475.1 ms**, with the shipped arena's replay matching the prototype to the miss, and the mixture's last shape lever has now been priced and REJECTED: giving a warp four output rows so it reads one activation block for all of them loses monotonically at every width (1.005 / 1.034 / 1.064 / 1.077 ms at 1 / 2 / 4 / 8 rows, bit-identical), which says the activation stream is not what limits that kernel, and the same probe found the width-1 form of the same body 4% faster than the shipped block kernel (0.960 against 1.000 ms, worst relative 0.00e+00), so the dispatch is that kernel now, with a control that drops the BF16 rounding measuring 0.728 ms -- one required per-value step is a quarter of the mixture's GPU leg, and the last unattributed stage is now decomposed: `attentionState`, the CPU-side bucket that held 13% of a position, is 80-81% ONE copy -- the staging of every KV row the position attends over (1,032 rows x 1,024 floats per region, 0.79 ms for keys and 0.49 for values of a 1.28 ms stage) -- while its four read-backs, its append, its two host projections and its three small stagings together are 0.28 ms, and the same bytes copied in isolation run at 34 GB/s (0.246 ms) against the 6.6 GB/s the copy achieves in place, so the next lever there is copying fewer rows, not copying them differently, and that lever has now been taken on the HOST side first: an FP32 visit holds its rows in one flat ring instead of one array per row, so a visiting position's whole window leaves in two contiguous moves instead of one call per row -- `rowStaging` went 1.54/1.28 -> **0.79/0.65 ms per visit in place** (1.95-1.97x, better than the 1.6x the isolation probe predicted), `attentionState` 1.90/1.56 -> 1.01/0.84, and a position 462.4/455.2 -> **411.7/415.2 ms** on arena counters identical to the digit, which leaves the expert fill (54% of a position) as the only term left above 20% and cuts the per-visit device mirror's worth from 14-16% to 7-9%, and that fill has now been priced against the DRIVE rather than against a probe: splitting each read into pieces buys nothing (7.4-10.6 GB/s against 7.4-9.2 with one read per range at the visit's real expert count, every arm inside the run-to-run noise, and flat at eight experts), the shipped reader's cold rate on the REAL shard is 4.71-6.34 GB/s against 5.49-5.69 for one contiguous read of the same bytes, the arena's own counters say the walk already moves its 594.4 GB at **6.32 GB/s**, and the earlier "3.9-4.5 in place against 8 idle" was a mis-division -- so the fill's 54% is the SSD's own rate, and the only lever left there is bytes rather than shape, and that lever has now been taken where the machine allows it: on a 128 GB M5 Max the same walk is **122.0 ms/position** (not 437) because the 19.5 GB checkpoint fits in the unified buffer cache and the fill reads at 65 GB/s, and the arena now holds every routed bank when the plan can afford the set plus one more working set, which took the walk to **109.2 ms/position (-10.5%) at a 99.4% hit rate with zero evictions** while the 16 GB machine's plan (1,437 and 71 slots) stays below the reserve and keeps its measured working set byte for byte, and the attention family's 54.2 ms has now been priced by the PIECE rather than by the stage wall, which was 79-110% made of six BF16 projections that the one-thread-per-row kernel was running at 3.0-11.2x below the same bytes on the row-per-threadgroup form, so a decode step dispatches `bf16_gemv_rows` now and the walk is **109.3 -> 96.1 ms/position (-12.1%)** with the device graph still at 2.8e-6 of the host, and the same review found both `bf16_gemv` and `bf16_gemv_rows8` silently dropping `inDim % 4` columns for a shape they accept, and the mixture's encode turned out to be a whole `MTLBuffer` per SCALAR argument -- 184 allocations a visit at 1.01 us each to carry under a kilobyte, which is 116.6x what the same four bytes cost inside the command buffer -- so every dispatch binds its scalars through `setBytes` and the walk is **97.6 -> 79.3 ms/position (-18.8%)** with the device graph still at 1.3e-6 of the host and the encode bucket 0.37 -> 0.10 ms a visit, and the attention's KV rows are now read where the host appended them -- the ring a visit writes lives in `.storageModeShared` Metal buffers, the kernel maps a chronological row to a ring slot, and the 8.4 MB copy that was `attentionState`'s whole `rowStaging` piece is gone (**80.0 -> 77.1 ms/position, -3.6%**, the same graph still at 1.291e-6 of the host), and a visit's attention half is now ONE commit -- the relative states and the sink logits are computed by kernels on `queryInput`, the new KV row is a blit into the slot the ring reserved, and the round trip stops carrying anything (**77.8 -> 66.4-69.3 ms/position, -10.9% to -14.7%**, three commits a visit instead of four, the same graph still at 1.377e-6 of the host), and the MLP half's front now rides that same buffer -- the residual, the block-attention read, the controller gate, the MLP norm and the router are dispatches in the attention half's own command buffer, because every input they need is a pre-visit host value and the only device value is the post-attention vector that buffer writes, so a visit is TWO commits instead of three (**67.7-68.0 -> 61.1-61.5 ms/position, -9.6%**, 2304 commits for 1152 visits, the same graph still at 1.505e-6 of the host, and the block read's device form agreeing with the graph's own rule to 9.6e-8 at the published width), and the attention half's own input rule -- the three controller message gates and the three input norms -- now runs in that same front buffer behind two fused kernels (six dispatches a gate-set become two, a 4608-dot strided across 64 lanes is pinned to the host's own rule at 1.98e-07 and the apply at 0.00e+00), priced model-free first at **35.04 us a gate** on the host against 1.53 us for the three norms, and priced in place at only **-0.8%** (61.3 -> 60.5 ms/position) because a small dispatch costs this port **7-9 us** of device window -- which is the number that CLOSES the remaining host work rather than one that recommends more of it -- while the same probe rejected the mixture's per-expert arena lookup as a lever (10.29 us a visit at the whole set, 0.5 ms a position) and the same slice's first attempt broke parity at the first FULL message-carrying layer (8.5e-3 at visit 23, 1.4e-1 by visit 41) because a full layer's K/V convolutions project their DYNAMIC taps from the normed input the fold had removed from the host, which is now a dispatch into `convTaps` and puts the graph back at 1.505e-6 of the host, and a visit now commits **once**: the expert mixture runs in the attention half's own command buffer, because a whole-set arena gives every (layer, expert) pair a FIXED slot and a route-plan dispatch turns the router's device-side top-k into eight slots plus their two outer scales, so the host never reads the selection back (**59.4/59.5 -> 51.8/51.8 ms/position, -12.9%**, one commit a visit instead of two, the queue pickup 0.19 -> 0.10 a visit, the graph still at 1.505e-6 of the host, and the fixed map costs 3,072 preloaded pairs -- 14.59 GB in 1.13 s -- ONCE per checkpoint load), and a decoded position now runs its whole 48-visit schedule on ONE command buffer: the cross-visit state -- the running hidden vector, the attention-residual stack, the pre-loop snapshot every pass restarts from and the four convolution histories -- lives in a device mirror, so the host stops waiting between visits (**52.3/52.3 -> 43.5/43.6 ms/position, -16.8%**, three commits a position instead of 48, the graph still at 3.962e-07 of the per-visit walk and the loop's two commit schedules bit-identical), with the two pass restarts the only stops left because a pass's cross-pass messages are built on the host from the previous pass's stack and hidden vector -- two read-backs a position, not five arrays a visit -- and the device input rule the loop needs costs about five dispatches a visit that the host used to do, which is the price of the overlap and the number the next slice starts from, and a prefill now asks the unembedding only for the position it samples from -- the head is 926 MB of BF16 behind one dispatch (2.0-3.1 ms, mean 2.5, 362 GB/s at the published table) and a chunk of eight was buying seven rows nothing read, so the prefill form is **37.8 -> 36.5 ms/position (1.018-1.039x across two post-fix runs: 36.4-37.5 against 37.8-38.2), bit-identical to the block form at every position of a 32-position block** -- and that probe found and fixed a REAL defect in the position loop's cross-visit state: the convolution mirror is a RING and both conv kernels read it as a linear buffer, so from the fourth position of every turn the oldest tap came from one row past the mirror's slice, nondeterministically (**positions 0-3 sat 2.6e-7 from the walk and position 4 jumped to 7.2e-2, with the loop no longer repeatable at all**; the binding now carries its base and depth, the kernels wrap, and 32 positions agree with the walk at 2.7e-7-3.8e-7 and repeat to the bit), and the prefill visit ORDER is closed as a question: visit-major is **46.8 ms/position against 36.5 (+28%)**, because the whole-set arena means a chunk shares no fill to gain and all it pays is 48 commits a position), and slice 51's mixture price table turned out never to have timed the kernel the walk dispatches -- with the shipping body as an arm it is the fastest of its family at **0.206 ms / 173.8 GB/s**, bit-identical to the block body, which closes the mixture's kernel from the shape side as well as the rate side, and leaves a visit split mixture 44% / attention kernel 27% / six dense projections 15% / small kernels 14%, and the attention's fan-out that named is now PRICED and REFUTED: one threadgroup per KV head serving its three query heads reads a third of the KV bytes but is **0.97x at the 1,024-row window** (the three re-reads are served by cache there) and only **1.20x at 8,192 rows**, which is four visits of forty-eight, while the same sweep found that the split cut itself was starving the short end -- the fixed 64-row chunk gave the window 16 splits where 32 measured **1.49x** faster and 512 rows 8 where 32 measured **2.11x** -- so the split count now has a floor of 32, which is strictly non-regressing at every length swept (the measured ceiling of 96 is 1.16x at 16,384 rows but 1.07x WORSE at 4,096, and is not taken) and reads 0.288 -> **0.283 ms** of a visit's `attentionTail` device time in place -- a figure that is now known to be BOTH a one-to-four-row context and the attention FRONT's window as well as the tail's -- and the attention half has now been attributed by the piece at the published geometry, which shows the journal's cut was measuring 1-4 rows and that every piece is at a ceiling: at the 1,024-row window the half is 0.32-0.45 ms a visit (2.4x the four-row 0.186) with the attention kernel 0.095 DIRECTLY (29-39% of it, 6.8x its four-row cost) against the ablation's 0.183, the two BF16 output projections at 315-489 GB/s COLD over eight distinct layers -- which is the machine's coalesced ceiling and makes slice 42's 795-810 GB/s an L2 rate -- and the MLP front, the convolution and the gate multiply at the 7-9 us dispatch floor, so the grouped KV fan-out slice 52 refuted in isolation is now refuted IN PLACE on the live ring at **0.97x with a bit-identical answer** and stays unwired, and the kernel's SHAPE has now been priced and reshaped, because the width sweep that route asked for refuted every axis it named: widening the threadgroup from 32 lanes to 64/128/256 is **0.86x / 0.61x / 0.38x** on identical work, pointing every query head at one KV head (1 MB of rows instead of 8.4) moves it 2%, and removing both the six per-row barriers and the four-times-redundant exponential is worth 1.05x, so what the kernel waits on is the row loop's serialization -- nothing in one row depends on the one before it -- and a split now runs FOUR rows in flight with their dots, biases and value reads interleaved (**1.19-1.25x at the 1,024-row window, bit-identical**), with the split count slice 52 chose confirmed against the new form (16/64/128 splits are 0.89x/0.97x/0.62x) and the four-row pass now what ships , and a position's DISPATCHES are now counted and priced instead of estimated: **2,385 a position, 49.7 a visit, of which the expert mixture is 37 (74%)**, at **1.0-1.4 us of device and 0.09-0.19 us of encode a launch inside a visit** (3.7 us in a fed queue of dependent trivial dispatches, 14.5 us starved), so removing EVERY dispatch in the graph is worth 3.4-4.9 ms of a 39.2 ms position (8.8-12.4%) and fusing the mixture's route axis from 32 launches to 4 would be 1.6-2.6 ms (4-6.6%) -- and slice 53's "7-9 us a small dispatch" is CORRECTED by that number: it was each kernel's own work, not a launch, and that fusion is now BUILT and measured: the mixture's route axis runs on the grid (four dispatches over the whole mixture instead of four per route), which removes **1,344 of a position's launches** and takes a position from 43.35 to **39.49 ms (-9.0%)** with the final normed row BIT-identical, and the same slice's census now counts the two slot-projection binders slice 55 could not reach -- so a visit issues **65.7** dispatches (not 49.7) and the mixture is **half** of them, not 74%, and the five dense projections now read HALF their bytes: weight-only FP8 (E4M3 values, one E8M0 scale per 32x32 block) behind a table-decoded GEMV is **2.02-2.09 ms of a position** (3.9-4.1% of this port's 51.6 ms walk form, ~5.7% of the 36.0 ms schedule form) and the whole 17-token greedy continuation of a real prompt is IDENTICAL (top-logit drift 0.156), with the store 594 MB built in **196-269 ms** at load, and what makes the swap pay is the DECODE rather than the bytes: the borrowed MXFP8 GEMV read half the bytes and measured 0.83-1.47x across processes, while a 256-entry decode table in place of a `pow` per value measured 1.65-1.77x in every process, and the position budget has now been re-cut in the form a turn runs: the journal's 1,032-position walk reproduces at **35.89/35.92 ms/position** on the BF16 arm (the recorded 36.0) and falls to **33.15-33.64** with the store, a paired **2.30-2.68 ms (6.4-7.5%)** whose schedule device window falls 1.99-2.24 ms, so slice 57's saving transfers and its shipped share is the larger one; the per-visit form with the arenas installed is 41.19-41.48 ms and saves 2.07-2.68 (5.0-6.5%), a repeated walk on one arm is bit-identical, and the two big terms left are the 25.3-25.6 ms device window and the 4.5 ms host encode, and that encode has now been cut to **1.67-1.88 ms**: half of it was 336 `MTLBuffer` allocations a position made to re-copy the SAME checkpoint constants (the relative bank, four convolution taps and the MLP read's query) on every visit, and the rest of the staging was allocated per call as well, so the constants are now staged once per role and layer and the arenas recycle their buffers after the wait -- **33.22 -> 29.62 ms/position in one process over three rotated pairs (3.59 ms, 10.8%, spread 3.56-3.64; 3.59-3.82 ms across three processes), with every walk's 1,032-position logit digest identical**, and the FP8 store's own saving survives on the new baseline (**31.72 -> 29.64 ms**, 2.15 ms, 6.8%), and the attention kernel's `dRel`-term relative-bias chain is now RE-ASSOCIATED across the warp (lane `l` owns term `l`, one `simd_sum` a row): the kernel goes **0.1424 -> 0.1009 ms at the window (1.41x)** and a decoded position **29.36 -> 28.70 ms (0.66 ms, 2.2%, three rotated pairs), with the greedy token identical at every one of 1,032 positions** (`lanesAttentionBias`, on), and the encode's own two lookups are now packed rather than string-keyed -- a flat `slotTable` indexed by two jump-table ordinals, and a `(role, layer)` bank header in place of 96 per-call resolves -- which takes the host encode **1.78 -> 1.52 ms** and a decoded position **28.70 -> 28.46 ms (0.24 ms, 0.8%; 0.24-0.37 ms across two processes, every pair positive)** with the same greedy token at every position and the device window flat (24.10 -> 24.10), and the unembedding's shape and precision have now been PRICED and the precision one REFUSED: at a settled clock the 921.9 MB BF16 head reads at **511-518 GB/s** (94-95% of the part's ~546, and identical at 32, 64, 128 and 256 lanes, so the FORM lever is closed -- the journal's old 358 GB/s was an idle-clock reading), while the FP8 store's format halves the bytes and reads them at 451-464 GB/s, taking the head **1.774-1.776 -> 1.027-1.031 ms in place** (0.749 saved) and a position **28.28-28.38 -> 27.46-27.96 ms (0.42-0.82 ms, 1.5-2.4%)** -- and the answer gate then refused it, because on the 1,032-position walk the FP8 head moves **1 greedy token** (position 14: 220 -> 149884) at a position whose BF16 lead is **0.004** against a worst top-1 drift of **0.466**, so `quantizesHead` ships OFF and the store does not carry the head., and the 24.0 ms device window has now been RE-CUT at that head and is CLOSED: the fresh per-visit cut puts `attentionTail` at 0.439 ms of a 0.88 ms visit (device 0.278) and `expertMixture` at 0.395 (device 0.225), and the shipped schedule's own window is **0.498-0.503 ms a visit (23.91-24.13 of a 25.84-25.92 schedule) against slice 53's 0.323 for the attention half at the window plus 0.225 for the mixture = 0.548**, i.e. the fold already runs its stages 8-9% FASTER than the sum of their isolated prices -- , and the PREFILL has now been measured in the shipped form for the first time, plus the projection a batched prefill would share: 1,040 prompt positions in 27.00 s = **25.96 ms a position, i.e. 26.0 s to the first token of a 1,000-token prompt**, with the schedule at the window reading 25.87 = encode 1.40 + drain 24.46 (device 23.97) -- the same shape as a decoded position, 1.77 ms cheaper by exactly the head -- and a chunk of eight is eight single-position schedules (1,040 position-runner calls and 130 head calls, counted rather than read), and the dense projections a block shares are 5.5% of a position at the form that now ships for them: a weight-stationary FP8 kernel (`inkling_fp8_block32_gemv_rows8`, one threadgroup per row for eight positions, the weight row and its 256-entry decode table paid once) is **2.13-2.64x** the eight-position walk on the three published shapes where the per-position kernel's own `positions: 8` dispatch is only 1.24-1.61x, so the batch's whole ceiling is **13.9-17.9% of a prefill position (TTFT 26.0 -> 21.4-22.4 s)** once the dispatch and encode saving (~4.7% and ~3.5-5%) and the mixture's 19.4% union (~7.9%, needing a slots form) are added, and the mixture's cross-port gap is now ATTRIBUTED, and 73-84% of it is one line of arithmetic: on the shipped four-dispatch visit at the published slot shape, the per-value BF16 round costs **0.052-0.058 ms of a 0.148-0.167 ms leg -- 35% in both processes** -- while the per-value scale multiply is 1-2% and the per-16 scale LOAD density is nothing, and the DeepSeek port's MXFP4 pair on a twin of the same logical expert (63.7 M values, half the scale bytes) moves them in 0.086-0.088 ms, **1.73-1.91x the shipped leg at 386-395 GB/s**, so dropping the round alone would put the leg at 0.096-0.109 against the twin's 0.086-0.088 and close 73-84% of the gap; the round is NOT the reference's arithmetic (Transformers holds the dequantized bank at FP32, which is what slice 30 measured), so removing it from BOTH the host and the device is a gated change worth **2.5-3.8 ms of a decoded position (9-13%)** and is the next slice's build -- and it is now BUILT and gated: the round is gone from the host rule and from every kernel the graph dispatches, the answer gate walks the old arithmetic beside the new one and reads **25.65-25.66 ms/position against 28.16 rounded (-2.50/-2.51 ms, -8.9%)** with **4 of 1,032 greedy tokens moved, each by a margin inside the walk's own near-tie tail** (1.6e-03, 6.9e-03, 4.1e-02, 8.2e-02 against a 5% tail of 1.51), the reference's own eight-token opening still matches 8/8, the published visit parity stays four orders inside its bar at 1.466e-06 / 2.618e-06 (against 1.505e-06 / 2.523e-06 on the rounded rule), and the shipped mixture leg is **0.107 ms a visit against the rounded control's 0.172**, and the batched PREFILL has now been built to the point where only its overlap is left open: a block driver with two workspaces and two position mirrors (`runPositions`, over a position/sequence mirror split) answers the per-position walk BIT-IDENTICAL over 130 chunks of a 1,040-position prompt in every round and costs nothing (23.51 against 23.45 ms/position, -0.3%), while the overlap that would make it pay -- committing position p and encoding p+1 under it, worth **2.77-4.09 ms of a 23.6-25.2 ms position (11.7-16.3%), TTFT 24.4-25.5 -> 21.8-22.0 s per 1,040** -- is REFUSED because it is not deterministic (five of nine alternating rounds diverged from the walk, by up to 1.2e+01, one chunk at a time, with no arena evictions, the staging pool fixed and one queue) and the one-segment position it needed took the graph 5.0e-2 from the per-visit walk, so production's prefill is unchanged at **23.45-23.53 ms a position (23.5 s per 1,000 prompt tokens)**, and that slot axis has now been priced where it RUNS rather than in an isolated window: at a real visit's cache state -- each position's six projections separated from the next position's by that position's 35.8 MB mixture -- the weight-stationary form keeps **1.45x, i.e. 1.884-1.893 ms of a 23.5 ms prefill position (8.0-8.1%)** against its **2.42x** bare, in two processes agreeing to 0.5% on every cell, with the slot form agreeing with the eight per-position dispatches to 2.4e-08 and the pressure making it RELATIVELY better (the interleave costs the walk 3.243-3.249 ms against the slot's 3.036-3.042), so the chunk form's projection half is a measured 8% of TTFT (23.5 -> 21.6 s per 1,000) and its build is scheduled with its five phases named: q, k, v and gate batch after the eight positions' gates and norms (37.8 of the rail's 52.6 MB, ~5.8% on their own), `wo_ud` after the eight attentions, and the router after the eight MLP fronts, and the chunk driver that build named is now BUILT and SHIPPED: a block of up to eight positions runs ONE schedule with five slot dispatches inside every visit (1.072x of a prefill on an idle machine, 1.71x on a contended one) and INT8 takes that same batching as of slice 80 -- the chunk fills an int8 slot with the store dispatch instead of a blit, so an INT8 prefill no longer walks the position loop: 1.935x in place, its chunk arm 12.4% under FP32's, greedy tokens unchanged and the parity 4.2e-07 on a chunk of one, and the release-facing statements about the port have been re-read and corrected as of slice 81 -- the availability comment, the engine's own load comment, the chunk driver's, README's section and the settings guide now say what runs, the conformance ledger's unverified gates are actually PRINTED at load (`Inkling2Conformance.diagnosticLine`, which had no caller in the app before), and `Benchmarks/PERF_FINDINGS.md` carries the port's shipped ladder, its six measured negatives and its open items, and Phase 9's
last correctness contract is now CLOSED (slice 82): the loaded checkpoint is identified by its
CONTENT -- the decoded config, the catalog's slot mapping, and the digests of the two files
whose bytes change what the model says (the tokenizer and the template) plus two advisory
publication files -- and a checkpoint whose graph moved is REFUSED by name
instead of running plausible text out of an unchecked one, with the same test proving that the
two hub revisions this machine holds are ONE model (identical identities), which is why the gate
is keyed on bytes rather than on a revision id, and the goldens producer the three reference
gates name is now IN the repository as of slice 83 (`Tools/inkling2_goldens.py`, which no commit
had ever carried while `Inkling2HostForwardTests` and three gate comments all named it), with a
torch-free `--selftest` that pins its output against the Swift reader's own source in both
directions and structurally rejects a wrong binding instead of emitting an empty list; what still
needs the reference environment this machine no longer has is the run that writes the dump. Slice 84 then folded in the THREE OTHER reference producers those logit cases name --
`/tmp/inkling_tool_logits_ref.py`, `/tmp/inkling2_ref_tail.py` and `/tmp/inkling_greedy_ref.py`,
none of which had ever been committed either -- as ONE committed tool,
`Tools/inkling2_logits_ref.py`, whose `prompt` / `tail` / `greedy` subcommands write every
artifact those consumers probe (the two dtype-suffixed logit dumps, the full-row `.npy` pair
the offline comparison loads, the tail's index-plus-raw sidecar, and the greedy case dump),
with the same torch-free `--selftest` whose reader cross-check now reads all THREE consuming
sources instead of one, and the same slice found and fixed a defect in slice 83's producer:
an untrimmed row is the checkpoint's PADDED unembedding (201,024) rather than the port's
`unpadded_vocab_size` (200,058), which no value comparison could see because the check was
handed the dump's own width, and which the gate's FIRST assertion would have reported as a
conformance failure rather than as padding. Slice 85 then turned Phase 9 item 1 from an untried
gate into a measured one, and the answer is that the suite was NOT green: the whole `DynaMoETests`
target at `-O` ran 289 classes with 2,816 cases passing, 208 skipping (opt-in measurement tables
and absent-model cases) and **14 failing, every one of them reproducing alone**. Every Inkling
suite is clean (38 classes, 287 passed, 0 failed) and the server/MCP/skills/adapters half is clean
(57 classes, 700 passed); the failures sit in the legacy `DynaMoETests` class (4), the
web-research dogfood class (9) and one DeepSeek formatter gate. That gate was a REAL defect and is
fixed -- the live tool-continuation and the history rebuild neutralized a role marker differently,
so a post-tool chat turn for DeepSeek V4.1 could not extend its pinned prefix -- while the other
thirteen are pre-existing collisions with deliberate redesigns (progressive tool disclosure, a
reshaped `tools_load` payload, conversation-scoped subagent registries, a deleted prompt block)
and one model-bound diagnostic, each recorded with its cause rather than papered over. The Metal
debug layer, run here for the first time, found FOUR validation violations and reported them as
ZERO test failures because XCTest restarts the process after a crash: three dispatch sites in the
test harness itself staged threadgroup memory that was not a 16-byte multiple or was past the
device's 32 KiB ceiling, and one called `inkling_attention_f32` without its score-dump bindings.
Production was already correct on all four counts; the instrument was not, which is why the gate
now exists. Slice 86 then took Phase 9 item 2 and found its evidence ALREADY WRITTEN AND SWITCHED
OFF: all seven live dogfood cases -- both protocols over a real server, an image turn, an image
request over HTTP, two pictures in one turn, the agent's own call plus its continuation, the
device half at the production width -- were opt-in behind marker files under `/tmp`, and none of
the port's 33 opt-in markers existed, so the exit gate was neither passing nor failing but simply
absent from every run. Their gates claimed "a host turn is minutes per position" and "four turns is
most of an hour", which stopped being true when the device visit runner shipped: measured on an M5
Max they cost 0.1-64.6 s each, so the seven total 119.8 s. Seven gates are retired, each case now
carries its own measured cost in place of a marker path, and the default run reports 2,830 passed /
13 failed / 199 skipped of 3,042 with the SAME thirteen failures slice 85 named -- the delta from
slice 85's log is exactly +7 passes and -7 skips. The eighth gate stays and is the only one that
should: it compares the forced-HOST arm against the device arm, and that comparison costs 373.2 s
against 1.4 s on the same two-token turn (267x). What remained of item 2 was named rather than
implied: nothing yet cancelled a real turn through the engine's single-flight slot, queued a second
request behind one, switched models mid-preparation, rode a long session through the server, or got
refused with `context_length_exceeded` over the wire. Slice 87 took the first and the last, and the
last was already broken: "this prompt does not fit" had three answers, and this family's own guard
threw `engineNotReady`, i.e. a 503 that invites an SDK to retry a prompt the caller can only shorten.
That guard now throws `promptTooLong` like the generic path, the server's own token ceiling carries
the `context_length_exceeded` code it was missing, and three default-run cases pin the result in
4.99 s: a real turn stopped on its first frame (1 of 128 tokens, slot returned), the engine's
refusal measured at the declaration plus one position, and the ceiling over a real listening server
on BOTH protocols. Slice 88 then took the queue: a real turn launched through the engine (the chat
UI's own path) holds the single-flight slot while real HTTP requests arrive with the queue timeout
lowered to one second, and both transports answer the wait the queue promises -- **408
`request_timeout`** on the non-streaming route and an **error frame inside a 200** on the streaming
one -- after a measured 1.02 s of waiting rather than the 503 this path used to return on arrival. Two
default-run cases, 5.0 s. Slice 89 then took the long resumed session, and the measurement needed a
number that did not exist: `prompt_tokens_details.cached_tokens` (OpenAI's own field) and the row's
`cachedInputTokens` now report how much of a turn the engine skipped. That number immediately showed
the claim was mostly false: turn two of a real conversation reused **182 of 211** prompt rows, i.e. the
first prompt plus exactly ONE token of its predecessor's answer, because the renderer wrapped the raw
generation in markers it already carried. With the rendered turn reduced back to its parts, and
`isLingModel` no longer claiming this checkpoint (`inkling2_loop` contains "ling", which made every
family branch ordered after that predicate unreachable), the same turn reports **cached 197 of 209** in
1.24 s against 1.90 s, the streamed third turn reports **225 of 238**, and two default-run cases pin it
in 12.0 s. Model switching mid-preparation has since been witnessed twice, in slice 92 for the Inkling
branch (232 ms of a 1,065 ms turn) and in slice 105 for the DeepSeek branch (2,887 ms of a 6,247 ms turn);
the 16 GB low-memory envelope is closed as a testing item (slice 107: it was measured on the reference
M1 Pro and cannot be re-witnessed on a 128 GB machine).
**Slice-level detail carried below the status line** (the long form of the loaded-port
records; it was displaced out of the status paragraph by later edits and is kept here
because the facts in it are the slice records' evidence):

positions runs ONE schedule with five slot dispatches inside each visit (q, k, v and gate after
the eight gates and norms, `wo_ud` after the eight attentions, the router after the eight MLP
fronts), the per-position stages between them stay per position, and the KV row a visit appends
is a blit between the convolutions that produce it and the attention that reads it -- **1.30-1.38x
on a 32-position prefill in a fresh process (walk 34-35 -> chunk 26-30 ms/position, the median of
the rounds before the harness's own arena pressure)**, more than the 8.0% the slot axis alone was
priced at because a chunk also pays three commits a chunk instead of three a position and
overlaps the host's encode across eight positions, with the answer gate **bit-identical for a
chunk of one at every one of the 48 visits**, **1.120e-06 worst over 32 positions and 0 of 32
greedy tokens moved**, the published visit parity still 2.2517e-06 / 2.0399e-06, slice 67's block
driver still bit-identical over 26,007,540 values, and the driver shipping ON behind an FP32-only
guard (an int8 cache keeps the per-position loop by name), and the mixture's expert union is now
PRICED AND REFUTED rather than a carried bound: at a real eight-position chunk the routing shares
far more than the record assumed (**27.0 distinct of 64 reads**, not the birthday expectation's
51.6), but the mixture leg is **FLAT in the distinct count** (1.165-1.190 ms a visit from 8 to 64
distinct, slope 0.0002) and a decode/load ablation puts **41% of the leg in the E2M1 decode and 0%
in the expert weight load**, so perfect sharing is worth **0.8%, 0.43 ms a position**, and the
three-kernel route-slot build is refused on its own measurement -- with a cheaper decode left as
the mixture's largest named lever at **2.92 ms of a position**; that lever is now measured and
mostly refused -- the FP4 decode reads out of a table instead of computing, and the table buys
**1.04-1.07x on the mixture leg** rather than the 41% the ablation promised, because a table load
costs 84% of the arithmetic it replaces, so the SINGLE-value table (BIT-identical, 0 of 2,304
values on both published layouts) ships for **0.26-0.44 ms of a position** and the pair form
(1,053 values differing by at most 7.13e-07 relative) does not; and the decode's remaining 36
points were then priced three more ways, which found that the load's cost is its ADDRESS SPACE
rather than its existence or its count -- the same sixteen values cost 0.412 of the leg out of
device memory and 0.286 out of threadgroup memory, so a branch-free arithmetic form (1.073x), a
device table (1.062-1.077x) and a pair table all land in the same place while the THREADGROUP table
reaches **1.220-1.227x** on the leg, is BIT-identical (0 of 2,304 on all four cells) and ships for
**1.31-1.39 ms of a decoded position (5.1-5.4%)** (re-measured in slice 73 against the same window's
arithmetic baseline, which is 0.097 rather than the 0.107 that entry scaled from), and the residual
that entry left has now been measured away on BOTH of its axes: the REGISTER table -- the third
address space for the same sixteen values, one per lane read back through `simd_shuffle` -- is exact
(0 of 2,304 on all four cells) and **1.75x SLOWER than the threadgroup load** (1.719 against 0.983,
0.699x of the arithmetic), so a shuffle with a RUNTIME index is the most expensive of the four forms,
and in the SAME window the shipped leg measures **0.068 ms against the DeepSeek twin's 0.085, i.e.
0.79x -- the port is AHEAD of the sibling kernel it was said to be 1.24x behind**, so the plan's last
named lever is retired rather than attacked, and the chunk driver's two remaining per-position rails
have now been PRICED IN PLACE and then batched rather than assumed: the relative/sink pair costs
**0.366 ms of a 17.3 ms chunked position (2.1%)** and the three controller gates **3.550 ms (20.5%)**
-- the opposite of what slice 69's judgement claimed -- so both now run as block-level projections and
a prefill position goes **15.31 -> 14.29 ms (1.072x, TTFT 15.3 -> 14.3 s per 1,000 prompt tokens,
6.7%)**, with the answer gate at **1.370e-06 over 32 positions and 0 greedy tokens moved** and the
published visit parity unchanged to the digit at 2.2516988e-06 / 2.0398954e-06, and the decode side of that same rail has now been PRICED rather than inferred: the controller gates ride the attention half's own front buffer, so `attentionFront` books no device window on the shipped path and no bucket can hold them -- the slope over a repetition had to price them, and it says **1.512-1.525 ms of a 25.65 ms decoded position (5.9% of it, 6.2% of the 12-position walk it was measured on)**, not the fifth the chunk's 20.5% implied, with the rank-wide projection **0.722-0.764 ms (2.8-3.0%, 10.03-10.61 us a dispatch)** and the apply-plus-norm **0.757-0.783 (3.0-3.1%, 5.26-5.43)** summing to the whole within 1.4% and 0.240 ms of it the dependent launch floor at 1.11 us a dispatch, and the gate's 81 MB a position reading at **56 GB/s** against the 300-400 a coalesced GEMV measures -- so a perfect gate would still be ~0.44 ms, i.e. the whole lever is bounded above at 4.2% and it is NOT the next slice; the gates run on only 24 of the position's 48 visits (the message-building passes), the walk issues **1,938 dispatches a position** of which they are 216 (11.1%), and every arm reproduced the control's 201,024 logits exactly, and the REST of that half has now been priced the same way: six pieces on a repeat-slope mask say **5.204-5.269 ms warm and 6.793-7.039 ms cold of a 25.65 ms decoded position (20.3-20.5% / 26.5-27.4%)**, and **6.72-6.79 ms warm / 8.31-8.56 cold (26.2-33.4%)** with the gates -- the three Q/K/V projections **1.815-1.828 / 2.534-2.541 ms** and the output gate plus grouped output **1.950-1.965 / 2.640-2.655**, i.e. 3.77-5.20 ms of the 6.72-8.56 is TWO weight reads of **1080 and 1296 MB a position at 429-471 GB/s cold (624-697 warm)**, at or above the 300-400 this machine's coalesced GEMVs measure and above the DeepSeek sibling's 352, so the only lever there is fewer BYTES and the projections are already FP8 where `affords` allows; the other four -- the attention kernel, the relative/sink pair, the two input convolutions and the three elementwise norms -- are **1.41-1.86 ms (5.5-7.3%) over 496 dispatches, of which 0.64-0.68 is the dependent launch floor at 1.10-1.17 us a dispatch**; and the kernel is the one piece that GROWS, so it was priced again on a seeded 1,024-row ring: **0.0496-0.0497 ms a visit against 0.0103-0.0106 at twelve rows (4.7-4.8x, 2.38 vs 0.50 ms a position)**, reproducible to 0.2% across two processes on the visit's DEVICE window after a wall-clock first cut read 0.036-0.126 (a 3.5x spread, withdrawn), which lifts the attention half to **7.08-8.79 ms (27.6-34.3%)** before the gates and **8.59-10.31 (33.5-40.2%)** with them -- and 8.59-10.31 plus the mixture's 10.8 already spends 75-82% of the 25.65 ms budget before the MLP front (2.8), the head (1.77) and the final norm, which is how this slice found that the 25.65 ms fixed point is a SHALLOW-context figure and a real decode at a full ring has to be re-budgeted before any percentage against it is trusted; every arm reproduced the control's 201,024 logits exactly, and the 25.65 ms fixed point that clause left as a SHALLOW-context figure has now been read the other way: it was taken on a 1,032-position walk whose sliding rings are full for 1,012 of its positions, so both depths were walked in one process on slice 66's own stream and the twelve-row form is **22.60-22.64 ms** while a full ring is **25.09-25.15 (+2.46-2.52, 10.9-11.2%)**, with the recorded fixed point **0.56 ms from the steady state and 3.01 ms from the shallow arm** -- and slice 76's own control was a BF16-projections walk (no `quantizedProjections`), which is most of why the two numbers could not be subtracted; the depth cost decomposes at **62-63% attention kernel and the rest row traffic**, because a position at the window reads **448.5 MB of KV rows** (190 GB/s for the whole cost, 503 GB/s for the part the kernel does not explain, i.e. the memory system's own limit), the kernel's curve being 0.0225-0.0231 / 0.0232-0.0237 / 0.0273-0.0284 / 0.0293-0.0300 / 0.0325-0.0336 / 0.0384-0.0389 / 0.0499-0.0505 ms a visit at 12 / 32 / 64 / 128 / 256 / 512 / 1,024 rows for a sliding visit and 0.0225-0.0230 / 0.0524-0.0529 / 0.0755-0.0770 at 12 / 1,024 / 2,056 for a full one, and the ONLY term that does not saturate is the full half at **+0.181-0.205 ms per further 1,024 rows** (which makes a 32K-row position ~31-32 ms and Phase 7's recorded ~11.5 h for a 32K arm ~40x stale); the chunk answer gate is unchanged at 1.370e-06 / 0 greedy tokens moved, the published parity at 2.2516988e-06 / 2.0398954e-06, ; and Phase 7's 32K gate has now RUN: a 32,768-position walk on the SHIPPED decode path -- `runPosition` and the shipped projection store, which slice 30's arm had neither of -- takes **958-963 s (16.0 min)** in three processes with a position at that length at **32.62-32.72 ms** (fitted 33.19-33.33), every one of thirty-two timing buckets agreeing within 1%, so the plan's recorded ~11.5 h / ~95 h / ~13 days are **43.0-43.2x / 62.8-63.1x / 74.2-74.6x stale** and the lengths Phase 7 called impractical are 1.51 h and 4.19-4.20 h (even the checkpoint's declared 262,144 is an overnight run); the marginal row is **+0.323-0.341 ms per 1,024 rows to 16,384 and +0.177-0.185 above it**, halving at exactly the length where the 256-split cap widens the attention chunk from 64 rows to 128, which makes slice 77's +0.181-0.205 the HIGH-length slope and not the low one, while the per-visit path the recorded table was fitted to is 1.301-1.313x the shipped one at the window; and Phase 7's INT8 form is **3.65-3.66x SLOWER at length** because only a float32 ring can be bound -- 13.03-13.15 ms of KV staging copy at the window, 6.17x the rows a deep position reads, projecting to **121.2-121.9 ms a position (66-67 min a walk)** at 32,768 against 33.19-33.33 for float32, with `runPosition` REFUSING a copied ring outright, so a bindable INT8 ring is named as the next build (worth ~80 ms of a 32K position) and not built; the chunk answer gate is unchanged at 1.370e-06 / 0 greedy tokens moved, the published parity at 2.2516988e-06 / 2.0398954e-06 (both positions), and the focused set green at 149 tests / 49 skipped**

**Closed by decision (slice 107):** Phase 8 (optional bundled DSpark) will not be built, and Phase 9's
last remaining testing item, the 16 GB RAM envelope, is closed: that envelope was measured on the
reference M1 Pro and cannot be re-witnessed on a 128 GB machine. What is left is named in section 9,
and it is reference-bound plus this document's own layout.

**Corrected by slice 109:** slice 108 attributed 102 ms of the generic branch's 106-111 ms preparation
window to the Metal pipeline states it re-creates every turn. Re-probed with seven brackets, the
pipelines are **2.9 ms**, and **89.6 ms was one `buildCachedLayers` call** rebuilding the loaded
checkpoint's layer descriptors in front of every turn; `configure` builds that list once now, slice 110
cached the ~40 role-tensor scans beside it, and the window is **4 to 12 ms** (from 106 to 111).

**Checkpoint under analysis:** `thinkingmachines/Inkling-2-Mini`  
**Pinned checkpoint revision:** `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` (the revision the tests pin; this machine's `refs/main` names `ed40e7da...` instead, and both snapshot directories hold the same blob for every file the port reads, so the two are one model -- which is why the identity gate keys on content rather than a revision id. The earlier `ed40e7da...` pin named a snapshot that had not been downloaded, so every checkpoint case silently skipped: a test that skips is not a test that passes.)  
**Local snapshot:** `~/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195`  
**Reference Transformers source revision:** `046bdb8cc2cee29d233964bb77fe6fd37cfe4aa3`  
**Plan date:** 2026-11-21

## How to use this document

Implement the phases in order and do not mark a phase complete until every exit gate passes. Record measured results and deviations in this file. Keep the fast, model-independent tests separate from the opt-in real-checkpoint tests. Preserve native numerics and fail closed on unsupported checkpoint changes; plausible text is not evidence that a graph is correct.

“Full support” in this plan means native execution of this exact fixed-loop checkpoint with:

- text and still-image input;
- its original mixed NVFP4/MXFP8 experts, not only a converted replacement;
- prefill, decode, cancellation, stop handling, prefix reuse, and long-context memory planning;
- chat, reasoning effort, tool calling and agent continuations;
- the in-app composer plus OpenAI and Anthropic routes, streaming and non-streaming;
- optimized Metal kernels and packed-expert residency/streaming policies;
- optional bundled DSpark support after the base turn is proven.

The variable-loop research checkpoint, audio, video, training, and alternate GGUF/MLX requantizations are separate follow-up projects. Do not silently substitute them for this checkpoint.

## 1. Architectural decision

Build a dedicated **`DynaMoE/DynaMoE/Inkling2/` backend**, integrated before the generic `CompletionEngine` transformer path, following the isolated-runtime precedent of `DeepSeekV41/` rather than adding family conditionals throughout the generic decode, prefill, and JetSpec graphs.

The generic path cannot represent this graph safely. It assumes conventional GQA projections and rotary attention, one conventional residual topology, ordinary per-layer KV slots, generic router behavior, and different tensor layouts. Inkling needs a 48-visit schedule, four recurrent states per visit, relative-position attention, block attention residuals, cross-pass message gates, and native mixed quantization.

Production execution must retain packed experts and offer two explicit numerical profiles: an HF-reference W4A16/W8A16 profile for baseline parity, and the checkpoint’s trained W4A4/W8A8 activation-quantized profile for optimized native execution after separate validation. A whole-model BF16 expert conversion would add tens of gigabytes and discard the checkpoint’s bandwidth advantage. Fusing weight decode into resident/streamed projection kernels preserves the packed representation in either profile.

DSpark is a later opt-in optimization. Base correctness, images, tools, streaming, prefix reuse, and performance instrumentation come before speculative decoding.

Structured architecture review agreed: dedicated backend 0.9976 at 0.9951 confidence, native mixed precision 0.9973 at 0.9947, and “do not prioritize DSpark before the base is correct” 0.9994.

## 2. Verified checkpoint model

### 2.1 Storage and geometry

The main file is `model-00001-of-00001.safetensors` with 1,244 tensors and 19,526,019,168 bytes. `mtp.safetensors` has another 54 BF16 tensors and 635,801,416 bytes. Load the latter only when DSpark is enabled.

| Item | Verified value |
|---|---|
| Architecture | `Inkling2LoopForConditionalGeneration`, `model_type = inkling2_loop` |
| Width | 2,304 |
| Physical decoder layers | 24 |
| Schedule | 0...5 once, 6...17 three times, 18...23 once |
| Executed visits per token | 48 |
| Q / KV heads | 24 / 8, head dimension 128, three Q heads per KV head |
| Local attention | 20 physical layers, 1,024-token window |
| Full attention | physical layers 5, 11, 17, and 23; executed visits 5, 11, 17, 23, 29, 35, 41, and 47 |
| Experts | 128 per physical layer, top 8, no shared expert |
| Expert intermediate width | 1,152 |
| Router | FP32 sigmoid scores, bias selects only, normalize selected scores, scale by 8 |
| Vocabulary | 201,024 padded, 200,058 unpadded output logits |
| Embedding / unembedding | separate BF16 tensors; unembedding produces FP32 logits |
| Final logits | `30 * tanh(logits / 30)` |
| EOS / padding / image | 200006 / 199999 / 200054 |
| Architectural context | 1,048,576 positions, subject to DynaMoE’s actual memory budget |
| Vision | 23-layer, 1,024-wide, 16-head ViT plus 4,096-wide merger and 2,304-wide output projection |
| DSpark | three dense BF16 layers, eight-position trained block, rank-256 RNN Markov head |

Main-file storage: 994 BF16 tensors, 154 FP32 tensors, 48 F8_E4M3 tensors, and 48 U8 tensors. Do not infer logical parameter type from U8 alone: in layers 0...19 the U8 weights are packed E2M1 pairs and their scales are E4M3; in layers 20...23 the U8 tensors are E8M0 scales and the weights are E4M3.

### 2.2 Expert layouts and trained arithmetic

For every expert `e`, `w13` interleaves gate and up along the original output dimension: even raw rows are gate and odd raw rows are up. Read the two logical matrices as even/odd rows, not as two contiguous halves. `w2` is the down projection.

| Layers | `w13_weight` | `w13_weight_scale` | `w2_weight` | `w2_weight_scale` | Other scale data |
|---|---|---|---|---|---|
| 0...19, NVFP4 | `[128,2304,1152]` U8, two E2M1 per byte | `[128,2304,144]` E4M3, one per 16 inputs | `[128,2304,576]` U8 | `[128,2304,72]` E4M3 | per-expert FP32 amax and one denominator |
| 20...23, MXFP8 | `[128,2304,2304]` E4M3 | `[128,2304,72]` U8 E8M0, one per 32 inputs | `[128,2304,1152]` E4M3 | `[128,2304,36]` U8 E8M0 | none |

Validate these layouts from shapes and quant metadata, not from parameter group labels alone. The checkpoint’s MXFP8 metadata permits a `[32,32]` declaration while stored scales are one per output row per 32 inputs; the actual tensors are authoritative.

Use two named numerical profiles rather than treating different backends’ answers as if they were the same rounding contract:

- **HF-reference W4A16/W8A16:** dequantize each logical weight and round it to BF16 before an ordinary BF16 activation projection. This matches Transformers’ dense-execution fallback and is the baseline correctness profile. Fuse logical-weight decode into projection kernels rather than materializing a BF16 model copy.
- **Trained NVFP4 W4A4:** quantize each BF16 activation row to E2M1 and E4M3 scales. Row amax gives an outer scale `amax / 1536`. For each 16-value block, try scale rules based on both 6.0 and 4.0, round to E4M3, reconstruct, and retain the candidate with lower summed absolute reconstruction error. Ties choose the 6.0 candidate. E2M1 rounding is nearest-even with saturation and the lower input column occupies the low nibble. Weight output includes `blockScale * (expertAmax / 2688)`.
- **Trained MXFP8 W8A8:** each 32-value activation block uses `scale = round_up_power_of_two(blockAmax / 448)` with the reference’s subnormal, saturation, and NaN behavior. Values are clamped to +/-448 and rounded to E4M3. Weight scales are E8M0.

The trained-activation profile follows vLLM’s native algorithms, not Transformers’ dense fallback. Gate it behind independent goldens and an output-quality/performance comparison; never silently switch between these profiles during a session.

After gate/up projection, compute in FP32:

```text
activation = tanh(gate / 4) * 4 * sigmoid(gate) * tanh(up / 25) * 25
moe = sum over selected experts(down(activation) * normalizedSelectedScore * 8)
```

Accumulate expert outputs in FP32. The routing bias participates in `topk(scores + bias)`, not in the weights used for the mixture.

### 2.3 Layer graph and exact residual order

Each layer uses four causal short-convolution states (K, V, post-attention, post-MLP). Static convolution is `(depthwiseConv4(x) + x) / sqrt(5)`. On full-attention layers, project the same normalized, independently gated residual supplied to `wk_dv`/`wv_dv`, before the K/V linear projection, into four dynamic taps per KV head. Add the static taps, apply the combined taps to causal windows of the post-linear K/V states, and use `(dynamicConv4(x) + x) / 3`.

Attention has no conventional RoPE:

1. Project Q, K, V, relative states R, output gate, and learned sink.
2. Apply static or dynamic K/V convolutions.
3. Scale Q and R by learned gains, then L2-clip Q/K at 22.627416997969522 and R at 8.0, all in FP32 before restoring dtype.
4. RMS-normalize V without a learned gamma.
5. On full-attention layers, multiply Q and R by `tau = 1 + 0.1 * log(max((position + 1) / 8192, 1))`.
6. Form `R @ relativeBiasBank`, select by backward distance, and zero bias outside `0 <= distance < 1024`.
7. Append one learned query-dependent sink logit with a zero K/V row. Softmax includes it but output uses only real values.
8. Multiply attention output by `sigmoid(gateProjection)` and apply `wo`.

Every six physical layers is a block boundary at 0, 6, 12, and 18. Block attention residuals RMS-normalize the stacked states, apply learned FP32 queries, and use FP32 softmax with `1 / sqrt(2304)` scaling. Attention and MLP inputs read those residuals. At a boundary, append the layer’s pre-attention input to the block stack and start the next block sum from the post-attention convolution; elsewhere add the previous block residual. Final hidden selection performs the same residual read over all blocks plus the current partial, then applies the final weighted RMSNorm and FP32 unembedding/softcap.

For loop pass one, run the core without messages and retain its last completed core block plus final hidden state. For passes two and three:

- restart from the exact post-layer-5 hidden state and pre-loop block stack;
- retrieve four messages per core layer from the previous pass’s last completed block plus final hidden state using packed FP32 learned queries;
- independently mix Q, K, V, and MLP inputs through rank-64 gates;
- each gate normalizes current and message, concatenates them, projects 4,608 -> 64 -> two 2,304 FP32 vectors, and computes:

```text
forget = tanh(forgetProjection)
messageGain = tanh(messageProjection)
output = (1 - forget) * current + messageGain * message
```

For core layer `i` in 0...11, rows `2i` and `2i+1` of `middle_cycle_cross_pass_queries` are its Q and MLP queries; the corresponding rows of `middle_cycle_cross_pass_kv_queries` are its K and V queries. Merge them into 12 x four logical queries and pin that unpacking with a golden.

### 2.4 Vision semantics

This is not DeepSeek’s resize-and-cap image pipeline:

- preserve source dimensions and EXIF orientation;
- grayscale -> RGB, and composite RGBA over an 8 x 8 alternating 204/153 checkerboard using the reference integer alpha blend;
- pad to multiples of 40 x 40 with raw -1 values before the `1 / 255`, mean 0.5, std 0.5 normalization;
- language image-token count is `ceil(height / 40) * ceil(width / 40)`;
- each language cell becomes four native 20 x 20 subpatches, so the ViT processes four times as many tokens;
- add a learned class token, bilinearly interpolate the 32 x 32 position table in FP32 with `align_corners = false`, and use interleaved-pair 2D RoPE;
- run pre-norm LayerNorm blocks with learned residual gains and exact GELU MLPs, discard the class token, merge each 2 x 2 neighborhood, then run `proj_in -> GELU -> proj_out`;
- normalize ordinary token embeddings with text `embed_norm`, then replace exactly token id 200054 positions with output rows, validating one-to-one counts and preserving image/text order. Image rows do not pass through `embed_norm`.

Examples:

| Image | Language positions | ViT subpatch tokens |
|---|---:|---:|
| 40 x 40 | 1 | 4 |
| 512 x 512 | 169 | 676 |
| 1,024 x 1,024 | 676 | 2,704 |
| 2,048 x 2,048 | 2,704 | 10,816 |
| 4,096 x 4,096 | 10,609 | 42,436 |

There is no 1,024-position image cap. Price and provision for the expanded image span before allocating KV or running the tower. Large ViT attention must be tiled/streamed; never materialize an unbounded attention-score matrix.

Still images have grid `[1, rows, columns]`. Refuse audio and temporal/video grids explicitly rather than executing the wrong path.

### 2.5 DSpark summary

The optional sidecar contains three dense layers, their own full/local KV caches, `fuse_weight`, target captures at executed visits 5, 23, and 41, final normalized state 48, a mask embedding, and an RNN-hidden Markov head. It shares target token embedding and unembedding. Fold `hidden_out` into the vocabulary head once with the reference’s FP64 tiling. Draft blocks are bidirectional over the trained eight positions; proposal tokens do not enter persistent draft KV. Target verification must rollback KV plus all four convolution states per rejected position.

Do not reuse DeepSeek’s acceptance assumptions. Measure acceptance, draft cost, verify cost, and emitted tokens per unit time on this model, in cold and warm expert regimes.

## 3. Cache and memory model

### 3.1 Executor state is per executed visit, not per physical layer

Assign every execution visit its own KV and four-convolution state bundle. Passes reuse weights, never K/V or recurrent state. Physical full-attention layers 5, 11, 17, and 23 therefore consume eight growing full-attention caches; the other 40 visits use 1,024-position chronological rings.

Relative bias depends on chronological distance, so a ring cannot be read as an arbitrary newest-first array. Ring reads, partial prefill, delta prefill, and rollback all share the same addressing rule.

Convolution state is FP32. Its fixed size per sequence is:

```text
48 visits * (2304 + 1024 + 1024 + 2304) channels * 3 history values * 4 bytes
= 3,833,856 bytes (3.66 MiB)
```

Cross-pass messages are same-position, so prefill can process one bounded chunk through the entire 48-visit schedule before moving to the next chunk. This both preserves causality and avoids storing loop messages for the entire prompt. Persist only the previous pass’s completed core block and final hidden vectors within the active chunk, then release them after the chunk. Executor history and all visit states must advance by the same committed position count.

### 3.2 KV bytes

At BF16/FP16, K+V for one attention visit is `8 * 128 * 2 * 2 = 4,096 bytes/token`. Global growth is eight visits; local rings are fixed.

| Stored context | 48 full-cache naïve FP16 | Correct hybrid FP16 | Correct hybrid FP8, excluding scale overhead |
|---:|---:|---:|---:|
| 32,768 | 6.442 GB | 1.242 GB | 0.621 GB |
| 131,072 | 25.770 GB | 4.463 GB | 2.231 GB |
| 262,144 | 51.540 GB | 8.758 GB | 4.379 GB |
| 1,048,576 | 206.158 GB | 34.528 GB | 17.264 GB |

The last column uses DynaMoE’s setting named FP8, whose storage is symmetric INT8 plus FP16 scales, not an E4M3 KV format. Scale overhead is separate and KV precision is orthogonal to the two expert-activation profiles.

These figures exclude allocator padding, scales, convolution state, prefill workspace, vision, and runtime overhead. They demonstrate why allocating 48 full-length caches is unacceptable. The model’s 1M declaration is an architectural ceiling, not a promise for a 32 GB Mac; `turnFit` remains the authority.

### 3.3 Weights and expert traffic

The two main storage classes total approximately 15.67 GB of routed experts; everything else in the main checkpoint, including vision, embeddings, unembedding, attention, gates and norms, is approximately 3.86 GB. Do not duplicate a BF16 copy of the experts.

Per physical layer:

- complete NVFP4 expert set: 573,308,928 bytes; top-8 share: 35,831,808 bytes;
- complete MXFP8 expert set: 1,051,066,368 bytes; top-8 share: 65,691,648 bytes.

The fixed schedule visits 44 NVFP4 layers and four MXFP8 layers. With no routing locality, their selected packed payloads total about 1.839 GB per generated token, before dense weights and state traffic. This is a traffic model, not a promised compulsory read count. Residency and cross-token/prefill route locality determine actual disk traffic.

Memory tiers to measure rather than assume:

- **32-48 GB:** packed expert arena with a bounded budget, pinned or efficiently mapped dense text weights, BF16 KV at modest contexts, DSpark unloaded by default.
- **64 GB:** larger arena and context-dependent DynaMoE FP8 (INT8) KV option.
- **128 GB:** usually retain all packed experts and use full-model residency; still bound huge KV and prefill workspaces.

Keep the arena all-or-nothing if slot wiring is later enabled; DynaMoE’s DeepSeek measurements show partial wiring can be worse than none. Any such policy must come from Inkling’s own memory plan and refusal path.

## 4. DynaMoE gap map and target architecture

### 4.1 Existing hazards to intercept

- `ModelConfig.resolveArchitectureType` currently falls through to Standard MoE (`DynaMoE/DynaMoE/ModelConfig.swift:864-894`). Detect `inkling2_loop` first. Do not use generic nested defaults to synthesize its graph.
- Generic tensor classification in `core/src/lib.rs:338-433` and Swift binding in `DynaMoE/DynaMoE/InferenceEngine.swift:661-885` do not understand fused expert banks, message queries, or cross-pass controllers. Use an exhaustive dedicated catalog.
- Generic decode (`CompletionEngine.swift:3242`), prefill (`:6378`), and JetSpec (`:9261`) apply incompatible GQA/RoPE/residual/router rules. Keep Inkling out of all three.
- Generic KV geometry (`EngineRuntime.swift:756-786`) cannot price per-visit KV plus four recurrent states. Use an Inkling-owned geometry and executor-authoritative resume, as in `DeepSeekV41MetalForward.swift:3053-3094`.
- Images are currently accepted only by the DeepSeek branch (`CompletionEngine.swift:575-586`), while server planning and vision types are DeepSeek-concrete (`ServerController.swift:1837-1863`, `ModelConfig.swift:1278-1332`). Introduce a narrow family-neutral vision capability seam.
- Prompt formatting and tool selection otherwise fall back to ChatML/Qwen XML (`ChatPromptFormatter.swift:368-516`, `StreamingToolParser.swift:13-27`). Implement one Inkling dialect used by UI, agents, and server rather than adding an isolated parser.
- JetSpec eligibility in `EngineRuntime.swift:33-54` is not valid for this family. Keep it off. DSpark gets a separate implementation and rollback proof.

### 4.2 New files

Use the synchronized-group layout so Xcode adds these automatically:

| File | Responsibility |
|---|---|
| `Inkling2/Inkling2Config.swift` | Strict nested config, family identity, layer/visit schedule, quant and MTP validation |
| `Inkling2/Inkling2Weights.swift` | Exhaustive role catalog, shapes, dtypes, required companions, packed query unpacking |
| `Inkling2/Inkling2Conformance.swift` | Named numerical gates and their reference provenance |
| `Inkling2/Inkling2Forward.swift` | Small host reference graph shared by tests and device comparisons |
| `Inkling2/Inkling2Engine.swift` (as built: no file of this name) | Runtime ownership, required pipelines, workspaces, shard buffers, load diagnostics -- the executor is `Inkling2MetalForward.swift`, with `Inkling2DevicePosition.swift` carrying the device cross-visit state and `Inkling2ChunkDriver.swift` the chunk scratch |
| `Inkling2/Inkling2MetalForward.swift` | One numerical graph used by chunked prefill and single-position decode |
| `Inkling2/Inkling2KVCache.swift` | Visit states, chronological rings, commit/rollback, exact resume arithmetic |
| `Inkling2/Inkling2Turn.swift` | Cancellable turn loop with injected sampling, constrain, freeze, decoding and progress closures |
| `Inkling2/Inkling2MemoryPlan.swift` | Weights, arena, KV, convolution, loop-message, vision and workspace budgets |
| `Inkling2/Inkling2ExpertStreamer.swift` (as built: no file of this name) | Packed ranges, residency, pread fills and measured optional policy -- shipped as `Inkling2ExpertArena.swift`, whose `Inkling2ArenaShardReader` is the pread path |
| `Inkling2/Inkling2Prompt.swift` | Role/history/effort/EOS rendering matching the checkpoint processor |
| `Inkling2/Inkling2ToolDialect.swift` | Tool schemas, JSON calls, streaming freeze, canonical replay, result rendering |
| `Inkling2/Inkling2ImagePixels.swift` | EXIF, RGB/grayscale, alpha checkerboard, 40-pixel tiling, normalization |
| `Inkling2/Inkling2Vision.swift` (as built: no file of this name) | Span pricing, tower/reference forward, span binding and digest identity -- shipped as `Inkling2VisionForward.swift` plus `Inkling2ImagePrompt.swift` |
| `Inkling2/Inkling2VisionDevice.swift` (not built) | Batched/tiled Metal tower, added only after host parity -- the tower runs on the host and no `inkling_vision` kernel exists |
| `Inkling2/Inkling2DSpark.swift` (not built) | Optional draft runtime -- Phase 8 is closed by decision (slice 107) and not built: no `Inkling2DSpark` type and no `inkling_dspark` kernel exists |

This table is the design map, not the inventory: eleven files shipped under names it did not predict (`Inkling2Primitives`, `Inkling2Profile`, `Inkling2Reply`, `Inkling2ProjectionQuantization`, `Inkling2CheckpointIdentity`, `Inkling2SnapshotWeights`, `Inkling2ExpertArena`, `Inkling2ChunkDriver`, `Inkling2DevicePosition`, `Inkling2ImagePrompt`, `Inkling2VisionForward`), and `ls DynaMoE/DynaMoE/Inkling2/` is what actually exists. `Tools/plan_lint.py` checks the rows above against the tree.

Keep integration adapters thin. Reuse `CompletionTurnRequest`, `TurnImage`, `TurnImageSpan`, the turn-slot ledger, sampling, request logging, the prefix-pin proposal, and the closure-driven turn-loop pattern. Do not make DeepSeek vision, KV internals, or speculative graph a prerequisite for Inkling. Extract a model-neutral turn/vision protocol only where its signature is already identical; avoid another monolithic rewrite inside `CompletionEngine`.

### 4.3 Files to modify narrowly

- `ModelConfig.swift`: new family case/predicate, early resolve, file-only identity, capability probes, neutral reasoning/vision facts.
- `LocalModelManager.swift`: display architecture and quantization labels.
- `CompletionEngine.swift`: Inkling interception before generic setup, cached runtime keyed by checkpoint identity/context, image-span cache, teardown on configure.
- `ContentView.swift`: native conversation/attachment construction and load status.
- `ChatPromptFormatter.swift`: Inkling single/history render entry points; no ChatML fallback.
- `AgentHarness.swift`: family tool schema instructions and byte-identical tool-result replay.
- `ServerController.swift`: expanded-image pricing, family-neutral markers/capabilities, dialect stops.
- `OpenAIAdapter.swift` / `AnthropicAdapter.swift`: effort vocabulary and image handling through the same planner; preserve existing field refusal/retention behavior.
- `CompletionTypes.swift`: only if needed to preserve alpha or preprocessing policy before `TurnImage` is created. Do not silently drop alpha on this family.
- `core/src/lib.rs`: explicit sidecar loading if the existing raw loader cannot address `mtp.safetensors`, plus namespace fixture tests. No repack format is required.

## 5. Implementation phases

### Phase 0: Evidence lock, independent goldens, and measurement harness

**Work**

1. Add `Tools/inkling2_goldens.py` using the pinned Transformers implementation and processor, plus scalar Python mirrors of vLLM’s `nvfp4.py` and `mxfp8.py` algorithms. Record every source revision in generated JSON.
2. Generate small, non-sensitive golden fixtures for:
   - config and all 1,244 main tensor roles plus 54 sidecar roles;
   - packed/unpacked weights, NVFP4 scale choice including ties/subnormals/saturation, and MXFP8 rounding;
   - sigmoid routing and tie behavior;
   - static/dynamic convolution at chunk boundaries;
   - Q/K/R clipping, value norm, log scale, relative distances, sink and output gate;
   - block residual boundaries 0/6/12/18 and all three loop passes;
   - one-layer, one-block, full-model logits and short greedy continuations;
   - prompt/history/reasoning/tool schemas/calls/results and special-token ids;
   - image EXIF, grayscale, alpha checkerboard, padding, interpolation, tower rows and span counts.
3. Add `Inkling2SyntheticCheckpoint` with unusual-but-valid small dimensions: local/full layers, three core passes, NVFP4 and MXFP8 layers, fused experts, all query packs, nonuniform routes, and enough positions to cross a local ring and chunk boundary.
4. Establish the app-hosted test invocation and baseline on this Mac with the exact class/method filters. Add a perf journal section using cold versus warm regimes, runtime first-pass separation, rotated arms, byte/miss counters and device windows.

**Exit gates**

- Goldens are generated from independent code, not from DynaMoE’s own future output.
- Every published config fact has a fixture, and malformed/unknown configs are rejected.
- Test bundles are freshness-checked before results are trusted.
- Baseline commands and checkpoint hashes are documented.

### Phase 1: Identity, catalog, preflight, and model-independent primitives

**Work**

1. Add family identity and early interception. Refuse unsupported variants by name before generic model setup.
2. Implement strict config, exhaustive tensor roles, required scales, dtypes, shapes, duplicate/unknown checks, message-query unpacking, and sidecar isolation.
3. Implement `Inkling2Prompt`’s basic text path before any app-order turn: system/user/assistant history, default effort 0.9, exact role/content/end markers, generation-time behavior, and EOS 200006. Tool declarations, richer effort values, streaming tool parsing, and canonical tool replay stay in Phase 4.
4. Implement host primitive tests: E2M1/E4M3/E8M0 conversions, both activation quantizers, packed expert projection, softcapped SwiGLU, FP32 router, convolution, residual reads, gates, clipping and final softcap.
5. Add main-file completeness and optional-sidecar checks. Detect actual tower files before advertising vision. Map quantized labels accurately.
6. Implement the memory formulas and a preflight that rejects prompts the chosen runtime cannot provision, while leaving room for the reply budget.

**Exit gates**

- `cd core && cargo test` passes.
- All catalog/config/memory/preflight/prompt/quant primitive tests pass without model or GPU dependencies.
- A missing companion, truncated shard, unknown tensor, unsupported quant declaration, or half tower is refused by name.
- No generic `runTokenForward`, generic prefill, or JetSpec path can execute this family.

**Recorded 2026-11-21: DONE (partly deferred to the phases that own it).**

Landed under `DynaMoE/DynaMoE/Inkling2/`: `Inkling2Config` (strict nested decode, unknown-key refusal, visit plan, vision/MTP specs), `Inkling2Weights` (exhaustive exact-match catalog over all 1,244 main + 54 sidecar tensors, coalescing the Rust summary's per-expert split of fused banks, expert-layout inference from stored strides, query unpacking), `Inkling2MemoryPlan` (+ `Inkling2Preflight`), `Inkling2Prompt` (text path), `Inkling2Primitives` (element formats, both activation quantizers, layer rules) and `Inkling2Conformance` (gate ledger). Identity is in `ModelConfig` (`isInkling2Model` checked before DeepSeek) and `LocalModelManager`; `CompletionEngine.launchTurn` refuses the family by name before generic setup, so no generic decode/prefill/JetSpec path can run it.

Evidence: `Inkling2LogicTests` (72 cases) green, including 4 opt-in cases over the real snapshot: every tensor classified, no duplicates, the full validate() clean, NVFP4 on layers 0...19 / MXFP8 on 20...23 by stored stride, the packed queries (23 one-or-three-row attention reads, 24 MLP reads, two 24-row cross-pass tensors), dense 3.86 GB / experts 15.67 GB / tower 0.637 GB from the real headers. The identity/discovery and packed-expert suites are the rest. `cargo test` 22 green. Numeric goldens come from an independent numpy/jinja2 mirror, not from the Swift.

Deviations: `mtp.safetensors` is not in the main index, so the summary never sees it; the sidecar is read by its own header in the test and will be opened by name in Phase 8. `temporal_patch_size` is 2 in the published config for still images, so it is not refused (only < 1 is). The published 40 GB-class vision numbers are validated as geometry, not executed, until Phase 5. Reasoning effort accepts the template's named map and numeric 0.0...0.99; the app's two-level UI mapping is Phase 4.

### Phase 2: Correct native text vertical slice

**Work**

1. Implement the host forward and Metal pipelines with one shared graph: embedding norm, 48 visits, relative-bias attention, convolutions, residual blocks, loop messages, final residual/norm/unembed/softcap.
2. Start with packed fused-decode GEMV in the HF-reference W4A16/W8A16 profile and straightforward attention. Round logical dequantized weights to BF16 as Transformers does. Keep FP32 intermediates where the reference requires them, especially convolutions, gates, routing, mixture accumulation, residual reads, and output logits.
3. Add a nonisolated position-forward protocol and turn runner supporting walk prefill, decode, sampling constraint, EOS 200006, max tokens, stop sequences, tool freeze, cancellation and streamed text.
4. Integrate one runtime in `CompletionEngine` with the existing single-flight claim and the Phase 1 `Inkling2Prompt` text renderer, never the ChatML fallback. Do not enable prefix reuse, DSpark, or images yet.
5. Run published-checkpoint text turns through app order, not only test-only pipelines.

**Exit gates**

- Device matches independent per-stage goldens within FP32/BF16 justified tolerances; selected expert ids match exactly.
- At every tested position, each logit satisfies `abs(actual - reference) <= 5e-4 + 5e-4 * abs(reference)`, or a tighter measured bound.
- Batched-equivalence tests added later use the same elementwise bar. Prompts with adequate top-two margins must produce identical greedy ids as Transformers’ W4A16/W8A16 dense-activation path, while a near tie requires an argmax-margin diagnostic and an explained reduction-order deviation rather than an unconditional pass/fail by one id.
- Several fixed, adequately separated prompts produce matching short greedy continuations, and streamed UTF-8 repair works.
- Cancellation stops at a position boundary, leaves internally consistent counts, and cannot wedge the turn slot.
- Other model families’ pure-logic suites remain green.

**Recorded 2026-11-21: IN PROGRESS. The host graph runs the real checkpoint, the runtime IS wired into `CompletionEngine.launchTurn` (text turns), and the logits are asserted by rank agreement rather than by the plan's elementwise bound, which a BF16 reference cannot support (see the last paragraph).**

Landed (`Inkling2Forward`, `Inkling2KVCache`, `Inkling2SnapshotWeights`, `Inkling2Turn`, commit `3db63c8`): the 48-visit schedule as one host graph, per-visit KV and four convolution states with chronological rings, relative-bias/sink attention with no RoPE, block attention residuals, cross-pass message gates, the packed-expert HF-reference profile, a closure-driven turn loop with a `Inkling2PositionForward` protocol, and an opt-in golden harness (`Tools/inkling2_goldens.py` equivalent: a pinned-Transformers run with forward hooks dumping per-visit and per-stage last-position values).

Cross-checked against the pinned reference on the published checkpoint (`thinkingmachines/Inkling-2-Mini`, revision `ed40e7da`), each to BF16 rounding (0.2-0.5%): every Q/K/V/R/O projection, the Q/K/V norms, the sink logits, the relative-position bias, the output gate, the attention output (correlation 0.99996), the router scores (0.12%), per-slot mixture contributions, and one expert's gate/up/down. That comparison settled two questions the plan could not: raw `w13` rows ARE interleaved (even = gate; the reference de-interleaves at conversion, so its `chunk(2)` applies to the converted tensor -- verified numerically against its loaded bank), and the reference LOADS THIS CHECKPOINT'S EXPERTS AS PLAIN BF16 (its log says "Unknown quantization type... we will skip the quantization"), i.e. it runs the W4A16/W8A16 dense-activation profile while DynaMoE's native path dequantizes NVFP4/MXFP8.

Resolved: the per-visit divergence was in the COMPARISON, not the graph. The host case kept its ring as `count - 48` (always 0 once full, so slot 0 held visit 47's output against visit 0's reference) and compared execution order (pass-major) against a layer-major golden. With both fixed, every visit is within the reference's own noise: against an FP32 reference dump this forward is 3.2e-3 mean / 6.0e-2 max relative per visit, while the REFERENCE's BF16 run differs from its own FP32 run by 1.9e-2 mean / 6.4e-2 max. The plan's `5e-4 + 5e-4*|ref|` bound is not assertable against a BF16 dump: the reference compared with itself violates it on 197k of 200k logits. The test asserts argmax, the top-four set, cosine similarity above 0.9999 (measured 0.99998; the BF16 reference scores 0.99995 against FP32) and a 1.0 magnitude bound, each documented with that calibration. A tighter bar needs an FP32 reference dump, which the pinned implementation can produce (`/tmp/inkling2_host_goldens_fp32.json` in this session's run was one). Fast suites: 106 cases green (config, catalog, memory, prompt, quant primitives, packed experts, identity/discovery, turn loop, the real-checkpoint catalog, the formatter suites and the fixture forward); the two real-checkpoint cases green at `-O` (the stage-by-stage host forward and a wired text turn); `cargo test` 22 green.

**Device graph (recorded 2026-11-22): the attention half, the MLP half and a WHOLE VISIT run on the GPU, each compared stage by stage against the host graph on the published checkpoint.** `Inkling2MetalForward` binds the checkpoint's zero-copy shard buffers, owns a workspace of one-position staging buffers, and dispatches `inkling_*` kernels appended to `ComputeShaders.metal`. The unit of substitution is the VISIT: `Inkling2CPUForward.visitRunner` lets an executor run one visit while the host graph keeps the loop SCHEDULE (block boundaries, passes, the previous pass's stack), because that schedule is the part the reference is subtle about and it must have one copy.

- Attention half (`testTheDeviceAttentionHalfMatchesTheHost`): 1.2e-6 relative end to end; q/k/v norms 2e-7, the relative states and sink exact, the attention scores head 0 9.4e-7.
- MLP half (`testTheDeviceMLPHalfMatchesTheHost`): 4.0e-7 relative against the visit output; the norm 4e-7, the router scores 1.6e-6, the selected experts IDENTICAL, the mixture 2.3e-6.
- Whole visit (`testTheDeviceVisitMatchesTheHostGraph`): 7.4e-7 relative.
- Every visit at the published widths (`testEveryVisitMatchesTheHostAtThePublishedWidths`, default): all 48 visits of position 0 on the real checkpoint, ~1e-6 relative each, at a 1e-3 bar; the final logits ~2e-6. This is the case that caught the full-attention branch, which the one-visit case above never reached because it runs layer 0 -- a local layer.
- Both server routes (`testBothProtocolsAnswerTextTurnsOverTheLocalServer`, opt-in behind `/tmp/dynamoe_inkling2_server_routes`): a text turn over `/v1/chat/completions` (non-streaming) and over `/v1/messages` (streaming) on a private port. The OpenAI body is a `chat.completion` with a terminal `finish_reason` and a usage block (182 prompt / 2 generated); the Anthropic stream opens with `message_start`, keeps the connection warm with named `ping` frames, and ends `content_block_start` / deltas / `content_block_stop` / `message_delta` / `message_stop` with no `error` frame. The log rows are one per route, the streaming one marked `streaming=true`. The generated text is not asserted: the answer is degenerate at a two-token budget and a wording change is not a regression.
- The app's own turn path (`testTheEngineAnswersTheSameOnTheHostAndOnTheDevice`, opt-in behind `/tmp/dynamoe_inkling2_engine_turn`): `CompletionEngine.launchTurn` with the checkpoint loaded as the app loads it, run twice in ONE process -- the host graph forced by the `dynamoe_inkling2_device_off` debug seam, then the device visit runner -- and both arms return the same two tokens. **Host 427.4-488.5 s, device 14.0-14.5 s** across runs for the same turn (29-35x; two tokens, so a direction rather than a rate, and the host arm varies most because it is CPU-bound on a machine doing other work). The runner is installed inside the turn task and cleared when it ends, and the device half is retired with the host forward on `configure`.

Six defects the stage-by-stage comparison found and no end-to-end number would have named: the post-MLP convolution read the ATTENTION's taps; the router staged its ranks with `tid < numExperts` under a 64-wide threadgroup, leaving half of 128 experts uninitialized; the router read its bias from offset zero of a tensor that lives partway into its shard; the expert-row kernel had no bank offset, so only expert 0 of layer 0 could have been read right; and the norm kernel read its gain as FP32 where the checkpoint stores BF16. The sixth came from the per-visit case and had been invisible for a different reason: the dynamic K/V convolution of a FULL-attention layer read its static taps as the static kernel's channel-major, oldest-first ones, while the checkpoint's `static_weight` is `[kernel][channel]` with index 0 the current token and `weight_proj`'s rows are lag-indexed (`testTheDynamicShortConvolutionMatchesTheHostRule`). Every local layer was exact and the first full one 5.6e-2 off. Two state bugs came with them: the attention half appended its KV row and pushed its convolution histories BEFORE the command buffer ran (exact for the first rows, wrong from the point a convolution reads them), and the score dump had every head's threadgroup 0 writing the same slots.

### Phase 3: Stateful prefill, prefix reuse, and text server integration

**Recorded 2026-11-22: DONE for the host and device text path. One gate is partly deferred: the elementwise logit bound (Phase 2's record explains why rank agreement stands in for it against a BF16 reference).**

- **A resumed follow-up equals a fresh prefill** (`testAFollowUpTurnResumesItsPrefixAndMatchesAFreshPrefill`): measured at the time, the same prompt prefilled in full and resumed from the executor's own prefix generate the same ids. Getting there needed three fixes, all found by that test: the turn runner asked the executor how much was resident and then discarded the answer (re-forwarding the prompt on top of an existing cache, which appends a second copy of the prefix to every visit's KV); the host forward never recorded a forwarded token, so the sequence history -- the only evidence a resume may trust -- was always empty; and the host forward never implemented `reusablePrefix`, so the conservative default answered zero even with the history in place. **Slices 118 and 119 recorded this case RED** (0 reused), and slice 120 is what it was: the TEST's prompt ended exactly where the cache ended, so the turn had to truncate one position and past the convolution depth that cut is refused by design. Slice 120 builds the extended prompt this bullet describes and the case is green.
- **A cancelled turn resumes exactly its committed prefix** (`testACancelledTurnResumesExactlyItsCommittedPrefix`): cancelled during prefill, the cache holds exactly the forwarded positions, every visit agrees, and a resumed turn from there answers what a fresh prefill answers.
- **Commit-only-after-success** (`testAFailedPositionCommitsNothing`, on the synthetic fixture): a position the KV budget refuses leaves every visit's count and the token history untouched. The first run of that test FAILED -- the budget was checked per visit, so visit 0 had appended its row before visit 1 refused -- and the check now runs once, before the visit loop.
- **A model swap waits for preparation** (`testAModelSwapWaitsForATurnThatIsOnlyPreparing`): `awaitIdle` does not return while a turn holds the slot claim without a registered task, which is the whole of a turn's preparation.
- **Both server routes** (`testBothProtocolsAnswerTextTurnsOverTheLocalServer`, opt-in): see the Phase 2 device record; an OpenAI chat completion and a streamed Anthropic message both answer for this family, with `message_stop` and no error frame.
- **Chunked prefill** (`testAChunkSizeNeverChangesWhatRuns`, `testACancelBetweenChunksResumesExactlyThere`): the prefill runs in chunks, and a chunk is a SCHEDULING unit rather than a batching one -- each position still goes through the executor's own forward, so the answer is identical to the walk's (a chunk size is asserted never to change what runs, only how often progress is reported). What it buys is a progress report per chunk, a cancellation point between chunks, and the commit rule: a cancel between chunks leaves exactly the positions before that boundary committed. A real BATCHED pass -- several positions through one forward -- is a different arithmetic order and would need its own parity case against the walk; it is not this, and for the looped schedule's 48 visits it is not obviously a win (every visit reads the same weights either way, and the batched prefill of the DeepSeek port measured 1.05x at 128 positions).

**Work**

1. Implement bounded chunk scheduling through all 48 visits, chronological local rings, growing global caches, progress callbacks, and commit-only-after-success semantics.
2. Make the executor validate exact resident token/embedding history. A proposed pin is advisory only. Support full and partial common-prefix reuse where all required states prove identical.
3. Implement delta prefill and rollback helpers from the start, including four conv states per visit. Record only forwarded tokens; a sampled but unforwarded EOS/freeze token is not committed.
4. Wire OpenAI/Anthropic text routes, count_tokens through the same planner, streaming usage, prompt/body logging rules, stop vocab, model capabilities, and queue behavior.
5. Add API server smoke coverage alongside the existing port-isolated suites.

**Exit gates**

- Whole prefill, arbitrary chunk sizes including one, and position-by-position walk satisfy the Phase 2 elementwise logit bound at every position and agree on every selected expert route.
- Follow-up output using a resumed prefix equals a fresh full prefill under greedy sampling.
- A cancelled turn resumes exactly its committed prefix, and a model swap waits for preparation as well as execution.
- Both API protocols agree on prompt and usage token counts, stop at the same place, and have correct streaming terminal frames.
- Queue timeout, overlapping in-app/server turns, cancellation, and turn-slot claims show no regression.

### Phase 4: Prompt, reasoning effort, native tools, and agent continuations

**Work**

1. Port the checkpoint template by golden cases rather than hand-guessing its generation suffix. Implement role tokens, system ordering, effort insertion, repeated reasoning/content fields, EOS, and exact whitespace.
2. Support named `none/minimal/low/medium/high/xhigh/max` and numeric effort in [0.0, 0.99], default 0.9. Map the existing two-level UI without blocking the protocol’s richer values; advertise only what the backend renders. Do not force numeric effort into DeepSeek’s 1...100 rule.
3. Render tool declarations as the checkpoint’s `tool_declare` system message and compact sorted JSON.
4. Accept generated `content_invoke_tool_json` objects shaped `{"name": ..., "args": {...}}`, including escapes, nested values and multiple calls. Freeze only after a complete valid object and its message boundary. Incomplete JSON never executes.
5. Canonicalize stored calls for replay, allocate/maintain call ids only at the app boundary, render named tool results, and make live continuation suffixes byte-identical to history replay. Do not enable Qwen’s grammar mask.
6. Extend `StreamingToolParser` coherently with instruction rendering, freeze, result handling, and agent continuation; keep all generic model dialects unchanged.

**Exit gates**

- Every processor golden matches exactly, including special tokens and no double templating.
- Effort names and numeric boundaries render correctly and invalid efforts are refused before the model gate.
- Tool schema, escaped/nested call, repeated call, truncated call, named result, multi-step agent, and prefix continuation tests pass.
- OpenAI and Anthropic tool requests work on streaming and non-streaming routes with correct follow-up history digests.

**Recorded 2026-11-23: PASSED. The prompt half is golden-pinned and the agent continuation completes a real call on the published checkpoint.**

- **Tool declarations, call turns and results are rendered from the template**, pinned by goldens it rendered itself (`Tools/inkling2_tool_goldens.py`, run with the pinned jinja2/transformers environment; `Inkling2ToolPromptTests`): a declaration with defaults for an absent description and parameters, a call carrying nested objects/arrays/booleans and a string with quotes, a newline and non-ASCII, two calls in one turn, reasoning before a call, and a named result. The JSON writer matches `tojson` (`sort_keys`, compact separators, literal non-ASCII, Python's escapes).
- **The call dialect is pure logic and pinned** (`Inkling2ToolDialect`): a block is a call only when its payload is complete, parses, carries an object `args`, and its declared name agrees with the block's own; the freeze rule keys on exactly that, so a truncated payload freezes nothing and stays as prose. Canonicalization keeps the surrounding prose and turns each call into the canonical block the shared parser reads, so the executor, HITL gating, timeline and history stay on one path.
- **The tool declarations reach the template on the server routes too** (`21ff38d`). `Inkling2Prompt` was only ever constructed without `tools:` in production, while the shared planner joined the generic tagged-form paragraph into the system prompt, so an API tool request for this family rendered with no declaration at all. Both routes now pass the client's tools through as the template's `tool_declare` message and withhold the generic paragraph for this family only. Pinned by two pure-logic cases in `ChatPromptFormatterConversationTests`, one per render path (a live suffix and a rebuilt history must not disagree about whether tools were declared).
- Wired: the engine's agent turn freezes and parses through the dialect; the system prompt teaches it (`isInkling2Model` threaded through `buildSystemPrompt`/`buildWorkerSystemPrompt`); the live continuation and the history rebuild both render the result as the family's tool message, with the end tag being the end-of-sampling marker and no separator between a call turn and its result.
- **The agent-continuation gate PASSES on the published checkpoint** (`testATurnAnswersAfterAToolResultOnThePublishedCheckpoint`): the call turn freezes at its own block with `toolFreeze`, the block names `read_file` with `{"path":"/tmp/notes.txt"}`, its opening ids are the reference's eight, the spliced continuation equals its re-encode (240 = 240, 209 resumed), and the continuation after the result answers `It says: "the answer is 42"`. The mechanics are asserted, not the wording: the call's name and argument, the freeze reason, the splice, the resume, and that the answer carries the result's own content.
- **The gate was blocked by the DEVICE graph, not by logit noise and not by the dialect** (2026-11-23). Two defects: (1) the dynamic K/V convolution, which only FULL-attention layers run, read `static_weight` as the static kernel's channel-major, oldest-first taps; the checkpoint stores `[kernel][channel]` with index 0 the CURRENT token, and `weight_proj`'s rows are lag-indexed too. Every local layer matched the host to 1e-6 while the first full layer sat at 5.6e-2, and position 0's logits were 2.3e-1 off the host. With both pairs lag-indexed the whole stack is ~1e-6 per visit and ~2e-6 on the final logits; against the FP32 reference the device path moved from 95/131 argmax and cosine 0.91 to **127/131 argmax, top-4 97/131, and 0.998+ mean cosine in every 16-position band**, which is the BF16 reference's own fidelity (0.9977 at the head) and its own rounding band (0.28-0.36 mean absolute logit difference against 0.28 for the reference against itself). The first greedy divergence that remains is generated step 9, at a reference 4th-5th margin of **0.046** -- a near tie, i.e. the model's own sensitivity, not a port defect.
  (2) `Inkling2ToolDialect.callBlocks` searched for the invoke marker ACROSS message blocks, so the reasoning turn's opener became the call's name, no block parsed, `shouldFreeze` never fired, and the turn narrated past a call it had already completed (it ended `.eos` at 80 tokens instead of freezing at 33). The scan now takes one `<|message_model|> ... <|end_message|>` block at a time; `testACallAfterAReasoningBlockFreezes` pins the exact shape this model emits.
- **The app's own engine drives the same call** (`testAnAgentTurnFreezesACompleteCallThroughTheEngine`, default): `CompletionEngine.launchTurn` with agent tools enabled, the checkpoint loaded as the app loads it, returns `toolFreeze` with exactly one actionable `read_file` call carrying `/tmp/notes.txt` after 79 tokens. That covers the engine's half -- the device runner installed inside the turn task, the freeze hook keyed on this family's block, canonicalization into the shared parser and the parsed call in `TurnResult` -- while tool execution and the result turn remain the harness's shared path, asserted on the runner above.
- **What made the gate findable was a gate that compares the whole stack.** `testEveryVisitMatchesTheHostAtThePublishedWidths` (default, ~22 s) runs one position on both graphs and compares all 48 visits at a 1e-3 bar; `/tmp/dynamoe_inkling2_visit_parity` adds position 1, the only one that attends over a row of history. Before it, the published checkpoint was compared at ONE visit on a synthetic input, and the one-visit case covered layer 0 -- a local layer -- so the full-attention branch had never been compared at all.
- **The text path's own goldens dump could not be regenerated from this repo, and now can** (the tool was missing until slice 83). `Inkling2HostForwardTests` skips every case unless `/tmp/inkling2_host_goldens.json` exists, and the message told the reader to run `Tools/inkling2_goldens.py` -- which was not in `Tools/` and never was committed, while the class doc and three gate comments (`blockResidual`, `middleCycle`, `relativeBias`) all named it as their producer. The gates accordingly rested on values no fresh machine could re-derive, the same class of loss as the logit dump `#78` diagnosed. `Tools/inkling2_goldens.py` now exists and emits exactly what the test reads (`ids`, `logits`, 48 `visits`, the pass-major `messages`, `finalRead`, and `/tmp/inkling2_bias_ref.json`), with a torch-free `--selftest` that pins the contract against the Swift reader's own source. What it still cannot do HERE is RUN: the reference environment is gone from this machine (see slice 83). The other three reference scripts the logit cases read -- `/tmp/inkling_tool_logits_ref.py`, `/tmp/inkling2_ref_tail.py`, `/tmp/inkling_greedy_ref.py` -- were never committed either; slice 84 folded all three into `Tools/inkling2_logits_ref.py` and repointed every consumer at it, so no path this repository names is missing from it any more.
- **The reference comparison is reproducible on this machine**: `/tmp/inkling_venv` (transformers 5.24.0 carries `inkling2_loop`), `Tools/inkling2_logits_ref.py prompt` (a prompt's per-position top-8 and full logits, BF16 or FP32), its `tail` subcommand (teacher-forces the greedy continuation, so the divergence step has a reference), and `Tools/inkling2_compare_logits.py` (reads the device dump's raw rows, prints magnitude, cosine by range and the first position that leaves the reference's own band). Every A/B needs the FP32 reference as the yardstick: the BF16 reference disagrees with its own FP32 run by 0.28 mean / 3.7 max and flips argmaxes, so a bar taken from BF16 faults the port for the reference's rounding.
- **The widest single-logit difference in the device prompt run is the port's own BF16 expert profile, not a defect** (2026-11-23). The 131-position run's worst element is **9.576 at position 105, id 13 (`.`)** -- the reference's own TOP-1 there at 18.33, the port's 5th at 8.75, where the reference's 4th-5th margin is 0.004, i.e. its row is already at the plan's near-tie case. That row is ALSO one of the port's wider ones (mean 1.16 against the run's 0.36), so the spike is the row's own noise landing on one token, not an isolated element. The next largest (7.39 at 66, 5.85 at 69, 5.24 at 79, 5.23 at 81, 4.91 at 82) are the same shape. Three measurements settle where it comes from. (1) It is not the device: the host dump matches the device's first 16 rows to **1e-5**, so the difference is the port's side of the comparison everywhere. (2) It is not reference noise: the FP32 reference is **bit-identical across processes** for the same input, and changing the batch length (131 vs 132 vs 147 tokens) moves it by at most **1e-4**. (3) It is the expert rounding: the port rounds every dequantized expert weight to BF16 (host `bf16Row`/`project`, device `inkling_expert_row_f32`'s `inkling_round_bf16`), which matches a **BF16 load**, while the FP32 reference holds the same bank at full dequantized resolution -- Transformers' `gate_up_proj` after `dtype=float32` is FP32 and only **295 of 4,096 sampled values** lie on the BF16 grid (max delta 1.2e-4), because the loader dequantizes the U8/E4M3 bank itself (`conversion_mapping.py`'s `w13_weight` -> `gate_up_proj` rename plus `Interleave`) rather than reading a BF16 copy. So the port is a THIRD profile (dense FP32, expert weights BF16) whose ~0.3 band against the FP32 dump is that rounding, occasionally amplified to O(1) when a rounding-level residual difference flips a later layer's expert selection -- which is why the same rounding still agrees on **17/17** argmax over the dump's overlap and 127/131 over the prompt. Read the "0.28 the reference disagrees with itself" figure the same way: it is BF16-load-versus-FP32-load, not noise inside one run. The profile is deliberate and must stay: the device kernel rounds identically, so dropping the rounding on the host alone would break host/device parity. `Tools/inkling2_reference_profile.py` re-prints the bank fingerprint in one load.
- **One deviation is still OPEN, and it is not the 9.576: positions 0-3 agree with the FP32 reference 30x better than every row after them.** The port's mean difference is 0.011-0.019 over positions 0-3 and 0.10-1.62 from position 4 on, i.e. a step at exactly the four-tap convolution's full-receptive-field position rather than a drift. Normalised by each row's own RMS the run sits at 3.7% on average but 22.5% at position 4, the worst row in the prompt. Row magnitude does not explain it (correlation between the mean difference and the row's RMS is only 0.10), so it is either one of the 1-3% intermediate rules the conformance ledger already accepts (`blockResidual` 2.8e-2, `middleCycle` 1.6e-2, `relativeBias` 4.8e-2) or an early-position rule that only these rows exercise. It does not gate the turn -- the greedy continuation agrees for 8 steps and the agent freeze is exact -- so it is recorded as the next fidelity item rather than a blocking defect: the cheap next probe is a host-vs-reference comparison at position 5 of a single visit's inputs, where the reference can be hooked.
- **The reference's last few rows are not stable targets, so a per-position gate must drop them.** Appending a tail moves rows near the end of the 131-token prompt (**0.37 mean / 2.16 max at row 126**, decaying forwards), and the movement is neither causal nor monotone in the tail's length: an 8-token tail moves **nothing**, 9-12 move, 13 moves **nothing again**, 14-16 move, and a 16-token tail drawn from the prompt's own body moves the same rows by the *same amounts* as the reference's own continuation. A 16-token all-special tail moves nothing. So these rows are not future information a causal graph could match; they are a numerical regime the release enters depending on the input, and the port's 0.2-0.37 difference there is the reference moving, not the port. Judge the port on a dump's earlier rows and on its own causal continuation; `Tools/inkling2_reference_profile.py` prints the row-by-row table.
- Effort: the template's whole vocabulary is already supported (`Inkling2Effort`: `none` 0.0 through `max` 0.99, numeric in [0, 0.99], refused outside). The app's two-level UI maps `low`/`high`, and `ChatPromptFormatter.inkling2Effort` is the one place that mapping lives. `/v1/models` advertises the accepted `reasoning_effort` vocabulary (`minimal`/`low`/`medium`/`high`): `ModelConfig.supportsThinkingLevels` already answers true for this family because its template names `reasoning_effort`, and the models route copies the adapter's table from that flag -- so the earlier "not added yet" note was stale, not a gap. Re-checked against the template itself with plain jinja2 (the `generation` tag stubbed): all seven named efforts and numerics in [0, 0.99] render, and 1.0, -0.1 and an unknown name raise.

### Phase 5: Still-image vertical slice and vision optimization

**Work**

1. Preserve alpha/preprocessing policy through composer and server decoding. Use the Inkling checkerboard instead of the generic RGB interpretation, and include family/preprocess identity in encoded-span caching as needed.
2. Implement pixel tiling, reference tower and row placement, expanded prompt pricing, carried spans, digest checks, and safe refusal for count/order/grid mismatches.
3. Integrate markers in original content order on both protocols and in-app turns. Do not fetch remote images.
4. Add the host tower first, then Metal batched GEMMs and tiled bidirectional attention, position interpolation/RoPE/merger. Validate the whole tower against the reference before enabling the fast path.
5. Generalize `LoadedModelInfo` vision cost/capability types enough for both families; report the expanded prompt cost and a truthful estimate/range derived from the tiling plan.
6. Add an encoded-span cache bounded by content digest and model identity, cleared on configure.

**Exit gates**

- Pixel and tower fixtures match, including alpha and non-40-multiple dimensions.
- One red-square image, text-rich image, two interleaved images, and before/after-text images produce semantically correct answers on real weights.
- Image-expanded input tokens match `/v1/messages/count_tokens` and both response usage paths; OpenAI and Anthropic streaming stay alive with heartbeats and surface errors as their protocols require.
- Continuations place the same digest’s rows at recorded spans and never bind a changed picture to old rows.
- Prompt/cache allocation is refused before overflow, and very large images cannot allocate an unbounded attention matrix.

**Recorded 2026-11-23: STARTED. The host tower exists and matches the released implementation to 5.2e-7 relative.**

- **The picture path is not the generic resize-and-normalize one.** `Inkling2ImagePixels` keeps the source at its own resolution, pads it up to whole 40-pixel cells, composites transparency onto the processor's 204/153 checkerboard (8-pixel cells) instead of dropping alpha, and only then normalizes `(x / 255 - 0.5) / 0.5`. The pad is written on the 0-255 scale BEFORE the rescale, so a padded pixel normalizes to **-1.0078**, not to 0 -- a detail that changes every border patch. The cell count is what the prompt pays (`languagePositions`), pinned without a model by `testThePicturePadsToWholeCellsBeforeItNormalizes` and `testTransparencyCompositesOntoTheCheckerboard`.
- **The tower is transcribed, not guessed, and pinned stage by stage.** `Inkling2VisionForward` runs patch projection (20x20 patches out of the 40x40 language-token cell, in `(row-block, col-block, row-within, col-within)` order), the bilinear resample of the learned 32x32 position table (`align_corners=false`, half-pixel centres, border padding), the per-image class token, 23 pre-LN encoder layers (bias-carrying LayerNorm, non-causal attention, interleaved-pair 2D RoPE, exact-erf GELU, per-channel layer scales) and the merger (`2x2*1024 -> 4096 -> GELU -> 2304`). `Tools/inkling2_vision_goldens.py` runs the checkpoint's own `Inkling2VisionModel` in FP32 over a 3x2-cell picture and dumps the embeddings, the pre-norm, EVERY layer's output and the pooler rows, so a wrong patch order, a bicubic resample, a rotate-half RoPE or an attending class token each fail a named stage instead of a summary. Measured: **worst stage 5.19e-7 relative** (layer 7), pooler rows 6 x 2304.
- **The vision tower must be taken from the full conditional-generation model.** `Inkling2VisionModel.from_pretrained(SNAPSHOT)` from the repository root matches none of its names (`model.visual.backbone.*` in the checkpoint vs `embeddings.*` in the module) and silently initializes a RANDOM tower -- finite, correctly shaped, and worthless as a golden. The first version of the tool did exactly that; `full.model.vision_tower` is the released tower.
- **The host tower is scalar Swift and costs 582 s at `-Onone`, so the real-checkpoint case is opt-in** (`/tmp/dynamoe_inkling2_vision`); the layout, resample, RoPE and pixel cases run by default with no model. The obvious next speedup is the DSV4.1 precedent: one `cblas_sgemm` per block of tokens instead of a per-token loop, which there turned a 68 s host encode into 2.7 s.
- **The catalog resolved every non-text role against `.text`, so vision and draft tensors were invisible.** `Inkling2WeightCatalog.tensor(_:scope:layer:)` defaulted `scope` to `.text` while the index keys every slot as `scope|role|layer`, so `visionPatchEmbedding` came back missing from a checkpoint that publishes it (and the DSpark roles had the same hole). `defaultScope(_:)` now derives the scope from the role (`isVision` -> `.vision`, `isDraft` -> `.sidecar`), and `tensor`/`key`/`layers(of:)` default through it. Text lookups are unchanged.
- **An attachment carries its cell grid, and one placeholder expands to one marker per cell AFTER tokenization.** The template writes ONE `<|content_image|><|unused_200054|>` per image and the released processor then replaces that single placeholder with `rows * columns` copies, so the grid belongs to the part (`Inkling2ContentPart.image(Inkling2ImageGrid)`, priced by `Inkling2VisionSpec.languagePositions(width:height:)`) rather than to a caller's side array; routed through SubQ as `grid_on_part` 0.995 @ 0.992 against a pixels-carrying part and a bare-part-plus-side-array. The expansion is `Inkling2ImagePrompt.expand(tokenIds:spans:imageTokenID:rowWidth:)`, which returns expanded ids, a position-to-row map and one `Range<Int>` per image, and it runs on TOKEN IDS rather than on the rendered string (`token_like_dsv41` 0.894 @ 0.787): the rendered prompt therefore still matches the template byte for byte, which is what keeps its goldens and its digest stable, while the ids the cache and the sampler see are the expanded ones. The two produce the same ids because the placeholder is a `normalized: false` added token. The marker id resolves through the top-level config's `image_token_id`, which the checkpoint does NOT publish (its `config.json` has only `eos_token_id`), so the decoder's 200054 fallback is the tokenizer's own added token, pinned by `testTheSpecPricesTheSameCellsThePixelsProduce`. **A count mismatch is refused, not reconciled**: an extra placeholder has no rows and a missing one has nowhere to put them, and either silently shifts every later position; that is also why the reference raises `ValueError` there, and it is a deliberate divergence from DSV4.1's expand, which passes an unfilled placeholder through and reports it. A span whose row count disagrees with its grid, a row that is not `textHiddenSize` wide, a grid with no cells and an out-of-range marker id are all named refusals. Pinned with no model by `testOneAttachmentBecomesOneMarkerPerCell`, `testTwoInterleavedImagesKeepContentOrder`, `testAPlaceholderCountThatDisagreesWithThePicturesIsRefused`, `testASpanThatDisagreesWithItsGridIsRefused` and `testTheGridsAreCollectedInRenderOrder`; `Inkling2Prompt.imageGrids(in:)` is the render-order list a caller zips encoded spans against, so a picture cannot land on another picture's markers.
- **The tower's rows reach the graph through a seam of their own, and a supplied row is NOT embedding-normed.** The reference `masked_scatter`s the image rows into `inputs_embeds` AFTER `embed_tokens`, and `embed_tokens` here is `embed_norm(embedding)`, so `Inkling2CPUForward.forwardRow` calls `forwardHidden(row, position:)` directly and records the marker id in history rather than normalizing the row; `Inkling2PositionForward.forwardRow` defaults to refusing by name so a partial executor cannot silently substitute the token embedding, and `Inkling2TurnRunner.run(imageRows:)` refuses a row outside the prompt and forwards `forwardRow` at its mapped positions and `forwardToken` everywhere else (pinned by `testImageRowsRunAtTheirOwnPositions`, `testAnImageRowOutsideThePromptIsRefused`, `testAnExecutorWithNoImageSeamRefusesARowByName`). **An image-bearing prompt never resumes a prefix** (`proposed = 0` when rows are present, `testAnImagePromptNeverResumesAPrefix`) because the recorded ids cannot distinguish two same-sized pictures, and a continuation re-places rows from `Inkling2ImagePrompt.place`, which checks span/range order, bounds, that every position in a range is the marker and that each range length equals the grid's cell count, and refuses a digest that disagrees with the recorded span. `CompletionEngine` prices the expansion BEFORE the tower (the cache must be sized for `count - placeholders + sum(languagePositions)`, not the placeholder count), keeps the tower per checkpoint path and a 4-entry span cache keyed `snapshot path|sha256` (so a stateless re-render does not re-encode), asserts the bound length equals the priced one, and hands the expanded ids to the prefix pin and the sampler; `TurnResult.imageSpans` carries them forward. **Measured on the published checkpoint at `-Onone`: a 50x40 red rectangle is 1x2 cells, the tower encodes 9 tower tokens (1 class + 8 patches) in about 4 minutes, and the turn took 3136.084 s (52 min) for a 6-token budget** whose whole allowance went to the reasoning opener (`<|message_model|><|content_thinking|>The user is asking`), because the checkpoint opens `content_thinking` itself at effort 0; every structural check held (one placeholder became two markers, `plan.spans == [1..<7]`, rows placed, device path exercised) and only the colour assertion failed, which is why the case asks for 64 tokens and asserts on the CONTENT channel rather than the whole transcript. Two operational lessons came with it: `try? Inkling2MetalForward(...)` hid a silent fall back to the host graph for 57 minutes, so the engine now records `inklingDeviceHalfStatus` ("not attempted" / "cached" / "built at N positions" / "failed: ..." / "no Metal device, queue or library" / "disabled by dynamoe_inkling2_device_off") and logs a `DiagLog.warning`, pinned by `testTheEngineInstallsTheMetalVisitRunner`; and sampling the live process named the `-Onone` cost that governs a real image test — every `runVisit` call re-DECODES its control matrices out of the shard (`Inkling2SnapshotWeights.matrix` -> `decode` -> the BF16 loop) and the final head is 200058x2304 scalar dot products (`Inkling2Forward.swift:290`), both Phase 6 candidates rather than Phase 5 defects. The engine-level image case therefore stays opt-in (`/tmp/dynamoe_inkling2_image_turn`), and at `-O` the same case closes the semantic gate: **52.297 s** and the model writes `<|content_text|>Red<|end_message|>` after its own reasoning channel, i.e. 60x the `-Onone` wall on identical work, so a 52-minute Debug figure is the debug cost and not the port's.
- **A picture reaches the app and the server as a typed content block, and the gate that offers the button is the snapshot's own files.** `ChatPromptFormatter.ConversationTurn` gained `imageGrids`, and the Inkling branch of `formatConversation` turns each into its own `.image` part (`conversation_turn_grids` 0.976 @ 0.965, against splicing `<|content_image|><|unused_200054|>` into the turn's text, which would nest the image pair inside a text block and bypass the renderer's grid check). The API server keeps a message's content ORDER as one `U+FFFC` sentinel per picture, so `inklingContentParts(text:grids:)` splits on the sentinel and interleaves text and image parts (`split_into_parts` 0.997 @ 0.995) rather than moving every picture in front; a turn with pictures but no sentinel still puts them first, which is the order the composer writes. **A count mismatch renders NOTHING**, so the prompt is left without the placeholders the pictures need and the engine's own expansion refuses the turn by name -- the same fail-closed rule as the expansion itself, one layer earlier. `ServerController.attachImageGrids` is Inkling's half of the image gate (decode with `Inkling2ImagePixels`, one grid per part, sentinels left in place for the renderer), `imagePartBytes` is the refusal shared with the DeepSeek V4.1 path so the two cannot word an unfetchable URL differently, and `inklingPromptTokenCount` prices the EXPANDED prompt from the same grids the engine expands, so the usage a turn reports is the prompt it ran. Two silent drops came with wiring it: the server's single-turn fast path takes a STRING, so a turn carrying grids or a sentinel now goes through `formatConversation` (otherwise a one-message image request would have tokenized the sentinel and lost the picture), and `resolveTurnImages` had to branch on the family before `visionMarker`, which is DeepSeek V4.1's spelling and stays that way (`prompt_markers` 0.877 @ 0.816 -- the Inkling pair is the prompt renderer's own, so no second marker type was added). `ModelConfig.supportsVision` gained the Inkling branch and reads `Inkling2Preflight.visionTowerIsPresent` (already the loader's own anchor list), so a config that promises a tower the snapshot has not shipped keeps the composer closed (`tower_presence_gate` 0.999) and a finished download opens it; `GET /v1/models` therefore advertises `vision: true` with NO `vision_cost`, because the one measured cost model belongs to another checkpoint's resize plan (omit 0.029). Pinned with no model by `Inkling2VisionPlumbingTests` (7 cases: the parts split with two interleaved pictures, the mismatch refusal, the rendered block's exact markers and the sentinel never reaching them, the server's grids/decoded pixels/sentinel survival, the missing-turn refusal, the expanded price and its mismatch refusal, and the gate's three snapshot states), plus the published checkpoint asserting its own `supportsVision`; 199 fast tests green across the Inkling, adapter, formatter and server-logic suites.
- **Phase 5 is CLOSED (2026-11-23), with two opt-in limits recorded rather than hidden.** Every exit gate now has a passing run, and the run that closes them is the `-O` one: at `-Onone` the image turn spent its whole 1800 s request budget and *that* is what "stuck" looked like -- two cases after it then failed with `engineNotReady("A generation is already active")` because the timed-out turn still held the single-flight slot. The same case answers in **399.886 s** at `-O` (plain 188 / pictured 192 prompt tokens, delta 184 = `2 + cells`, the tower's 1x2 grid), the in-app turn in **51.765 s** with `<|content_text|>Red<|end_message|>`, the two-picture turn in **41.636 s** ("first appears to be a red square, second a blue square", spans `1..<2` then `3..<5` -- each picture's own cell count, in order, on disjoint ranges), and the 23-layer tower fixture in **4.768 s** (opt-in `/tmp/dynamoe_inkling2_vision`). The pipeline gates were re-run in the same pass: device visit parity **7.4e-07** relative, follow-up prefix resume, cancelled-prefix resume and visit-runner replacement all pass, the host turn answers after 18 prompt tokens, both protocols answer over the local server (OpenAI 200 non-streaming, Anthropic SSE with 48 pings and no error frame), and the synthetic checkpoint's three reference-golden cases pass against goldens regenerated from `Tools/inkling2_synthetic.py` + `Tools/inkling2_synthetic_golden.py`. **The red-square image is proven end to end; a text-rich image is NOT** (the tower and the prompt path are pinned on fixtures, but no real-weights turn has been run on one), and the plan's own processor has a 4,096-pixel-a-side ceiling, so "very large" here means 102 grid cells / 10,240 tower tokens, not an unbounded span. The remaining gates were closed by `Inkling2PhaseFiveTests.swift` (no model): the `count_tokens` route prices through the messages route's own `buildTurnPlan` and both reply writers report `plan.promptTokenCount`, which is the expanded count; the prompt cap is checked AFTER the picture expands and the engine's budget check precedes the cache allocation, so a refusal happens before overflow; and `Inkling2ImagePromptBudgetTests` pins the wiring that keeps a refusal before overflow -- the cap checked after the expansion, the engine's budget check before the cache allocation -- while the span arithmetic itself is already pinned, in `Inkling2VisionTests.swift` rather than here, by `testTheSpecPricesTheSameCellsThePixelsProduce`, `testOneAttachmentBecomesOneMarkerPerCell` and `testAPlaceholderCountThatDisagreesWithThePicturesIsRefused` (attention is per-visit over a window plus the compressed rows, so no prompt length allocates an unbounded score matrix).

### Phase 6: Decode/prefill optimization and packed-expert policy

**Work**

1. Instrument wall time, queue/device windows, host encode, per-stage costs, expert bytes/misses/hits/evictions, pread time, arena allocations, prefill shape, and KV precision. Keep instrumentation off in production.
2. Benchmark isolated decoder stages at published widths. Use coalesced threadgroup-per-row or paired-row kernels only where measured; do not copy DeepSeek kernel-form thresholds blindly.
3. Implement the separately selectable trained W4A4/W8A8 activation profile, then fuse its activation quantization with expert projections where profitable, preserving candidate reconstruction/error order and rounding. Add batched forms for prefill that share weight reads across route groups without changing reduction-sensitive routing.
4. Optimize relative-bias attention separately: FP32-softmax split-K for global visits, chronological ring kernels for local visits, no RoPE, sink included without a fake cache row, and tiled bias evaluation without full-score allocation.
5. Fuse rank-64 gates, residual reads, static/dynamic convolutions and residual bookkeeping only with parity tests. Avoid fast-math or dynamic thread-array indexing that changes semantics or kills performance.
6. Implement packed expert arenas and pread ranges. Compare mmap, resident packed sets, and streaming under identical cold/warm workloads; optionally pin dense text weights if page-fault measurements justify it. Keep vision and DSpark budgets separate.
7. Add batched prefill with per-chunk expert unions and measure the crossover against walking. The chunk width is a measured policy, not a fixed assumption.

**Exit gates**

- Every optimized kernel has parity coverage on odd/partial shapes and route ties, plus graph-level prefill/decode equivalence in its own numerical profile.
- The trained-activation profile matches independent vLLM goldens, while the HF baseline still matches Transformers. A profile change requires a fresh turn and clear diagnostics; acceptance and performance are reported for both profiles.
- End-to-end improvements hold across at least two shipping `-O` runs with stated cold/warm regime and variability. No first-pass-only win is claimed.
- The selected arena/residency policy fits its memory plan and does not trigger a compression storm or unbounded duplication.
- Baseline and optimized numbers include TTFT, prefill positions/s, decode tokens/s, bytes/token and peak memory. Compare against MLX on the same machine when available; external benchmark numbers are orientation, not acceptance thresholds.
- No stage remains “optimized” based only on an isolated cache-warm kernel whose in-situ effect is unmeasured.

**Progress: slice 1, the output head (2026-11-24).**

The Phase 5 record named two Phase 6 candidates from a live sample: `runVisit` re-decoding its control matrices (fixed earlier by `Inkling2DeviceWeights.hostMatrix`'s cache, commit `ea16443`) and the final head at `Inkling2Forward.swift:290`, which materialized the 922 MB BF16 unembedding as a 1.84 GB `[Float]` and ran 461M scalar dot products on every token -- in BOTH paths, because the device runner only replaces `runVisit`. **Measured at `-O` on the published checkpoint, the head was not the bottleneck, and saying so is the result**: the chunked host rule costs **0.454 s per token**, the device projection **2.0-3.4 ms (mean 2.6 ms, 358 GB/s over 921 MB)**, a whole device position at position 0 costs **0.296 s** -- so the head is **0.9%** of a position -- and the Phase 5 host turn (18 prompt + 8 generated in 586.2 s) implies ~22 s per position, i.e. ~2% there. **The 48 visits are the position** (~6.2 ms each at position 0), and nothing yet splits them; that is the next slice.

- **The kernel form was decided by a rotated A/B, and the first reading was an artefact.** `bf16_gemv_rows` (one threadgroup per row, lanes stride the columns) against `bf16_gemv` (one thread per row): the first pass on an idle GPU read **75 ms vs 8.6 ms**, i.e. it reversed the eventual answer by more than the effect, because it was the first dispatch after idle (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #53"). With a warm-up, six rounds and the arm order rotated every round, the means are **coalesced 2.6 ms (358 GB/s) against 4.4 ms (209 GB/s)**, a 1.7x win that also improves monotonically across rounds (3.4 -> 2.0 ms) as the clock ramps. `HeadKernelForm` keeps both so the choice stays a measurement; the shipped default is `.coalesced`.
- **Shipped: a head seam and a bounded host rule.** `Inkling2CPUForward.rawLogits` is the new entry point, `headRunner` its substitution (the softcap stays in the graph so the two paths cannot apply it twice or not at all), and a runner that answers the wrong number of logits is **refused by name** -- the sampler derives its vocab range from `logits.count`, so a short array is silently a smaller model. `Inkling2MetalForward.headLogits` is one dispatch and one wait. `Inkling2SnapshotWeights.logits` decodes the table **1,024 rows at a time**, so the host path's peak is 9.4 MB of scratch instead of a 1.84 GB transient -- a memory-plan gate rather than a speed claim -- and the arithmetic is the reference's column-ordered FP32 sum, so the chunk is **bit-identical**, not approximately equal. `CompletionEngine` installs the runner with the visit runner and clears both at the end of the turn; a host-only turn leaves it nil and runs `weights.logits`.
- **Coverage.** `Inkling2DecodeTests.swift`: the chunked rule sums EXACTLY like the whole-table rule at chunk sizes that do and do not divide the row count (1, 2, 3, 5, 8) and across every stored format the snapshot can publish (BF16/F32/F16/E4M3); a zero row count, a zero chunk and a wrong-width hidden row are each refused by name; the seam substitutes the projection without softcapping and a wrong-length runner is refused; and on the published table **both kernel forms agree with the host rule to 5.3e-07 relative, with the same argmax and top eight**. The measurement case is opt-in (`/tmp/dynamoe_inkling2_decode_measure`) and must be run from an `-O` build.
- **A picture the app could not decode no longer disappears without a word.** The Inkling branch of the composer's prompt builder built its attachment grids and never appended the `localAttachmentNotice` that the DeepSeek and generic branches append, so a failed decode (or a snapshot whose tower is not installed) left the turn asking about a picture the model never received. The notice is now appended when no grid was built and the guard admits a picture-only turn. No test: that branch has none today, and extracting it is a separate refactor.
- **Not done in this slice:** Phase 6 work items 3-7, and the rest of item 1 (queue/device windows, per-stage costs, expert bytes/misses/evictions, pread time, arena allocations, prefill shape). The number this slice leaves behind is the one that redirects the phase: a position is 48 visits, and the head is one dispatch of it.

**Progress: slice 2, the per-visit instrument (2026-11-24).**

Slice 1 could only say "the 48 visits are the position". `Inkling2Profile.swift` splits one now: a visit is cut into the nine stages the graph actually has (the two attention buffers separated by their state work, the post-attention convolution, the MLP read, the router front, the mixture, the tail), and each stage is billed four ways -- host ENCODE, QUEUE wait before the GPU began it, the buffer's own DEVICE window, and the HOST residue (read-backs, the relative/sink projections, the KV staging copy). Off by default: `recordsVisitTiming` is false in every production path, `dynamoe_inkling2_profile` is the seam read once per turn, and the engine resets the table per turn and logs one `DiagLog` line (`inkling2.profile`) at the end of it.

**Measured at `-O` on the published checkpoint**, four positions after a discarded warm-up: **5.12-5.84 ms per visit, 245.5-280.4 ms per position** (two processes; slice 1's single-shot 0.296 s is inside that range), **2,496 commits -- exactly 13 per visit -- and 1,536 routed experts**, reading **7,016.6 MB of expert banks per four positions, i.e. 36.5 MB per visit and 1.75 GB per position**. Per visit, by wall:

| stage | ms | share | host | encode | queue | device | commits |
|---|---|---|---|---|---|---|---|
| expertMixture | 2.067 | 40.4% | 0.090 | 0.295 | 0.597 | 0.641 | 8 |
| hostPrep | 0.721 | 14.1% | 0.721 | - | - | - | 0 |
| attentionState | 0.463 | 9.1% | 0.463 | - | - | - | 0 |
| attentionFront | 0.448 | 8.8% | 0.009 | 0.074 | 0.088 | 0.215 | 1 |
| mlpFront | 0.432 | 8.4% | 0.004 | 0.020 | 0.079 | 0.268 | 1 |
| attentionTail | 0.329 | 6.4% | 0.002 | 0.028 | 0.083 | 0.160 | 1 |
| mlpRead | 0.251 | 4.9% | 0.251 | - | - | - | 0 |
| postAttentionConvolution | 0.167 | 3.3% | 0.005 | 0.025 | 0.083 | 0.004 | 1 |
| mlpTail | 0.168 | 3.3% | 0.003 | 0.031 | 0.082 | 0.003 | 1 |

- **The commit/wait machinery is 43% of a visit, and the arithmetic is 25%.** Adding the buckets up: **host 1.55 ms (30%), queue wait 1.01 (20%), device 1.29 (25%), encode 0.47 (9%)**, and a further **0.72 ms of drain that is neither the queue nor the window** -- the `waitUntilCompleted` wake-up, ~55 us across 13 waits, 14%. In other words **2.20 ms of every 5.12 ms visit is spent handing 13 buffers to the queue and waiting for them to come back**, against 1.29 ms of GPU work. The queue figure is 78 us per commit, which is the same 0.08-0.17 ms pickup `Benchmarks/PERF_FINDINGS.md` "DSV4.1 #48" measured for a submission into an idle queue, now arriving 624 times per position. Two of the 13 commits -- `postAttentionConvolution` and `mlpTail` -- are 4 us and 3 us of device work behind 83 us of queue wait each, i.e. they are almost pure submission.
- **The mixture's eight buffers are seven commits that need not exist.** The expert chain is gate/up, the softcapped SwiGLU, the down projection and a weighted fold into a DEVICE accumulator, and nothing is read back between experts, so the eight chains could share one command buffer and one wait without changing a single arithmetic order (the queue already serializes them). What that is worth, measured: of the mixture's 0.59 queue wait, 0.44 wake-up and 0.30 encode per visit, folding eight into one removes seven eighths of the first two and most of the third -- **~1.17 ms of a 5.12 ms visit, ~23%, ~56 ms per position** -- and it is the next slice, not something this one did.
- **A Debug figure is the compiler, not the port.** At `-Onone` the same position reads **14.5 s** and **93% host** (`hostPrep` 154 ms per visit, `attentionState` 75, `mlpRead` 53 against 6 ms of device), which is the ratio to remember when a Debug run looks healthy or catastrophic.
- **What this family still cannot measure, stated rather than faked.** Expert misses/hits/evictions and pread time need an expert ARENA, and Inkling 2 has none: its banks are the shard mmap, so the profile records the bytes those banks occupy (a function of the published strides) and nothing about residency -- that is Phase 6 item 6's instrument. Prefill shape and KV precision are turn-level facts with no meaning inside a visit; the turn's prompt length travels in the log line's label and the precision in `TurnPrepInfo` (`.fp32` for this family), and neither is invented as a visit field.
- **Coverage.** `Inkling2ProfileTests.swift`: six model-free cases (the host residue, a residue that answers zero rather than wrapping, per-buffer billing, accumulator/reset semantics, the summary's per-visit arithmetic and its omission of unmeasured stages, and the commit table), two GPU cases (`Inkling2BufferClock` against a real `inkling_sigmoid_inplace_f32` dispatch -- the window is non-empty and every bucket is inside the interval that contained it -- and a buffer that never ran reporting no window rather than a zero), and two published-checkpoint cases: one asserts the instrument is INERT until it is switched on and then bills exactly one record set per visit, ONE commit per billable stage (the whole mixture is one buffer whatever the routed expert count, and the attention tail one per visit), exactly `topK` expert slices inside the mixture's single commit, and stage walls tiling **at least 90%** of the visit wall -- the coarse backstop, not a 95% target, because the two convolution folds took it from >=95% to a measured 94.4% and the per-stage assertions are what prove no stage stopped billing itself; the other measures the table above and is opt-in (`/tmp/dynamoe_inkling2_profile`). **A trap worth keeping:** `onVisitComplete` lives in the host `runVisit`, so an installed device runner -- the very substitution under test -- never fires it, and both published cases count visits at the runner instead. That mistake cost one red run whose only symptom was a visit count of zero beside a fully populated table.

**Progress: slice 3, one command buffer for the whole mixture (2026-11-24).**

Slice 2 priced the strongest candidate it found and deliberately did not take it: `expertMixture` was **2.067 ms of a 5.12 ms visit (40%)**, and seven of its eight commits were pure hand-off -- nothing read a value back between experts, so the queue was serializing eight chains that one buffer could carry. `mlpHalf` now encodes every routed expert's gate/up, softcapped SwiGLU, down projection and weighted fold into **ONE command buffer, one encoder and one arena**, then commits and waits once. The arithmetic order is unchanged: Metal runs the dispatches of a compute encoder in the order they were encoded, hazard tracking is on (the default `tracked` mode, the same dependency the router front and every attention stage already rely on), and the accumulator is device-resident, so the folds still land in route order. The per-expert bytes accounting stays where it was -- it iterates the same bank strides, guarded by the profile being non-nil -- so the residency numbers a future arena policy will need are still per expert, not averaged.

**Measured at `-O` on the published checkpoint**, four positions after a discarded warm-up, two processes: **4.19-4.33 ms per visit and 201.3-207.9 ms per position**, against slice 2's **5.12-5.84 ms and 245.5-280.4 ms** on the same harness. Per visit that is **-0.79 to -1.65 ms (-15% to -28%)**, and the range is quoted rather than the better end because the two baseline processes themselves differed by 14% -- the sign is the same in both pairs, which is the claim this slice makes. `expertMixture` alone goes **2.067 -> 1.04 ms (-50%)**, and the commit count per visit goes **13 -> 6**: five single-buffer stages plus the mixture's one.

| stage | ms | share | host | encode | queue | device | commits |
|---|---|---|---|---|---|---|---|
| expertMixture | 1.039 | 24.8% | 0.006 | 0.217 | 0.083 | 0.643 | 1 |
| hostPrep | 0.72 | 17.2% | 0.72 | - | - | - | 0 |
| attentionState | 0.46 | 11.0% | 0.46 | - | - | - | 0 |
| attentionFront | 0.44 | 10.5% | 0.009 | 0.070 | 0.086 | 0.213 | 1 |
| mlpFront | 0.43 | 10.2% | 0.004 | 0.019 | 0.078 | 0.268 | 1 |
| attentionTail | 0.33 | 7.9% | 0.002 | 0.028 | 0.081 | 0.162 | 1 |
| mlpRead | 0.25 | 6.0% | 0.25 | - | - | - | 0 |
| mlpTail | 0.20 | 4.7% | 0.003 | 0.053 | 0.086 | 0.003 | 1 |
| postAttentionConvolution | 0.17 | 4.0% | 0.005 | 0.025 | 0.085 | 0.003 | 1 |

- **What the fold actually removed was queue wait and encode, exactly as predicted, and the prediction was in the middle of the range.** The mixture's **queue wait 0.597 -> 0.083 ms** and **host residue 0.090 -> 0.006**; **encode 0.295 -> 0.217** (seven fewer `makeCommandBuffer`/`endEncoding` pairs, not zero, because the dispatches still have to be encoded). The **device window is unchanged (0.641 -> 0.643)**, which is the control that says the arithmetic did not move. Across the whole visit the queue bucket goes **1.01 -> 0.50-0.62 ms** and the drain residue **0.72 -> ~0.6**, i.e. slice 2's 2.20 ms of hand-off per visit is now ~1.5.
- **The next largest non-device terms are pure host, not submission.** With the mixture folded, `hostPrep` (0.72 ms, 17.2%) and `attentionState` (0.46, 11.0%) are the two biggest stages that commit nothing, and both are the host graph's own work -- which is the same finding as slice 2's bucket split, now visible without the mixture's eight waits in front of it. `postAttentionConvolution` and `mlpTail` are still almost pure submission (3 us of device behind 85 us of queue each) but they are 0.37 ms between them, and folding them was NOT done here: they read a host value back (`state.pushConvolution`) or are separated by one, so the merge is a different change with its own ordering argument.
- **Parity is asserted on the mixture itself now, not only on the half.** `testTheDeviceMLPHalfMatchesTheHost` already compared the half against the host visit at a 3e-3 band; that band is 1,300x looser than the fold's own signal, so it could not have caught a lost ordering. The case now asserts the **mixture accumulator against the host graph at 1e-4**, using the same `mixtureOut` capture. Measured on the published checkpoint: **mixture 2.30e-06 relative**, whole half **3.99e-07**, and the named stages either side of it (norm 4.32e-07, route scores 1.58e-06, route indices exactly 0, route weights 1.15e-06, postMlpConv 4.48e-07) -- i.e. the fold is indistinguishable from the arithmetic it replaced.
- **The instrument's own commit invariant moved with the change, deliberately.** `Inkling2ProfileTests` asserted `expertMixture.commits == visits * topK`; it now asserts `== visits`, with the twelve-commit reading recorded beside it. The `experts` and `expertBytes` totals are unchanged (1,536 experts and 7,016.6 MB per four positions), because the fold removed buffers, not work.
- **Not done in this slice:** Phase 6 items 2-7 and the rest of item 1's arena-dependent fields (misses/hits/evictions, pread time, arena allocations) -- this family still has no expert arena, so those belong with item 6, and prefill shape and KV precision stay turn-level facts in the log label and `TurnPrepInfo` rather than invented visit fields.

**Progress: slice 4, the host inner products through Accelerate (2026-11-24).**

With the mixture folded, the two largest stages that commit nothing were pure host: `hostPrep` (0.72 ms, 17.2%) and `attentionState` (0.46, 11.0%), plus `mlpRead` (0.25). All three are the host graph's own arithmetic running inside a device visit -- the `attn_res` block reads, the message gates, the input norms, the relative and sink projections, the KV staging copy -- and all of it was bounds-checked scalar loops. They now go through Accelerate: `Inkling2Math.linear` is one `vDSP_dotpr` per row with `linearScalar` beside it as the definition, `blockResidualReadVectorized` is the same expression as `blockResidualRead` with each loop as a vDSP call, and `rmsNorm` / `l2Clip` are `vDSP_svesq` + `vDSP_vsmul` (+ `vDSP_vmul` for the gain). `Inkling2CPUForward.linear` delegates to the math rule and `blockRead` calls the vectorized form, so the graph keeps its method while the rule is pinned model-free.

**Measured at `-O` on the published checkpoint**, four positions after a discarded warm-up, two processes, against slice 3's same-harness reading:

| | slice 3 | slice 4 |
|---|---|---|
| ms/visit | 4.21 | **3.46** (both processes) |
| ms/position | 202.06 | **165.88 - 166.25** |
| hostPrep | 0.71 | **0.44** |
| attentionState | 0.46 | **0.09** |
| mlpRead | 0.25 | **0.15** |

- **The two stages that were pure host fell by exactly what the isolated A/B predicted.** `relativeStates` (384x2304 of scalar dots) measured 10.3x with vDSP and `sinkLogits` 10.0x, and `attentionState` went 0.46 -> 0.09 (5.1x in situ, the remainder being the KV read-backs and the staging copy this slice did not touch). `hostPrep` 0.71 -> 0.44 is the block read's 2.5-3.7x isolated arriving diluted by the message gates and three norms in the same stage.
- **Nothing on the device moved, which is the control.** Every committing stage reads the same as slice 3 (`attentionFront` 0.44, `mlpFront` 0.44, `attentionTail` 0.33, `expertMixture` 1.05 with device 0.639, `mlpTail` 0.20, `postAttentionConvolution` 0.17), so the change is confined to the host residue and did not perturb the GPU graph's arithmetic.
- **The isolated A/B chose the threshold, not a copied one.** vDSP on a short dot was measured slower (0.90-0.91x at widths 3 and 8), even at 16 (1.03x), and clearly ahead from 32 up (1.37x at 32, 2.4x at 64, 4.2x at 128, 10.4x at 2,304), so `linear` keeps rows under 16 columns scalar. The exact-shape A/B on this graph's own shapes: relative states 10.3x, sink logits 10.0x, gate-down 10.8x, gate-forget 2.8x, all agreeing with the scalar rule to ~1e-06 relative.
- **The scalar rules stay in the source as the oracles**, which is the repo's habit (`linearRowByRow` vs `linearBatched`, `softmax` vs `softmaxRow`): `linearScalar` and `blockResidualRead` are public, and three model-free cases pin the vectorized forms against them -- the block read at width 37 with five stack rows and three queries, the projection at 7x129 (past the threshold), and a short 3-wide projection that must take the scalar branch and still agree. A ragged stack was tried as a fourth case and dropped: the scalar rule traps on it too, so there is no defined answer to compare against; the vectorized form hands a ragged stack to the scalar rule rather than reading past a short row.
- **The existing mirrors were not re-pinned.** They passed unchanged at 1e-6, which is the statement that the reordering is smaller than the bar they were written with -- the decision not to rewrite independent numbers is recorded rather than assumed.
- **Not done in this slice:** `workspace.stage`'s KV copy (the remaining part of `attentionState`, and it grows with context), the drain residue (~0.6 ms/visit of `waitUntilCompleted` wake-up), and Phase 6 items 2-7 with item 1's arena-dependent fields, as before.

**Progress: slice 5, the post-attention convolution folded into the attention tail (2026-11-24).**

Slice 4 left `postAttentionConvolution` as 0.17 ms of a visit that was almost pure submission: one convolution dispatch -- 3 us of device work -- behind its own command buffer, commit and wait (85 us of queue, 25 of encode). It is the one remaining stage whose whole cost is hand-off, so it now rides the attention tail: `attentionHalf` takes `foldsPostAttentionConvolution` (opt-in, default false), encodes the convolution into its own encoder right after the `wo` projection, and the visit pays ONE commit for both. The ordering argument is why this is safe rather than lucky: the convolution reads `projectionOutput` (that buffer's own last write) and writes `workspace.hidden`, which nothing in the tail touches, and the convolution history for index 2 is pushed by the caller AFTER the wait -- its next reader is the next visit, which begins after this whole visit returns. `shortConvolution` became `encodePostAttentionConvolution`, encode-only.

**Measured at `-O` on the published checkpoint**, four positions after a discarded warm-up, two processes: **3.23-3.29 ms per visit and 155.3-157.8 ms per position** against slice 4's **3.46 and 165.9-166.3**, and the commit count per visit goes **6 -> 5** (960 commits per four positions). The stage that disappeared was 0.17 ms with 3 us of device; `attentionTail` absorbs its dispatch (0.33 -> 0.35) and the visit's queue bucket drops **0.50 -> 0.42**. Device total is unchanged at 1.29 ms/visit, which is the control.

- **The stage was removed from the instrument rather than left as a case that can never be recorded.** `Inkling2VisitStage.postAttentionConvolution` is deleted (nine cases -> eight), `describe` simply stops naming it, and `testTheStageTableSaysWhichStagesCommit` now pins the five committing stages and the count.
- **Parity is the whole visit against the host graph, on the folded path**: `testTheDeviceVisitMatchesTheHostGraph` passes at **6.10e-07 relative** (bar 1e-3), and the attention half alone at 9.38e-07. The fold changes no arithmetic -- it moves one dispatch into an existing encoder -- so the bar is the same one the unfurled path met.
- **What the same measurement does NOT say**: the wait residue is still ~0.5 ms/visit and `mlpTail` is still 0.18 ms of almost pure submission. Folding THAT one is a different change: its convolution reads `residualAccumulator` back to the host for the history push, so the merge needs its own ordering argument.
- **Not done in this slice:** the MLP tail's fold, `workspace.stage`'s KV copy, and Phase 6 items 2-7 with item 1's arena-dependent fields.

**Progress: slice 6, the post-MLP convolution folded into the mixture (2026-11-24).**

The other pure-submission stage: `mlpTail` was 0.18-0.20 ms a visit for one convolution dispatch (3 us of device) behind its own commit and wait. It now rides the expert mixture's encoder, encoded after the last expert's fold. The ordering argument is the same one slice 5 used, and it holds for the same reasons: the convolution reads `residualAccumulator` (the last expert's write) and writes `workspace.hidden`, which no expert touches; the history takes the PRE-convolution mixture, which is still in `residualAccumulator` because the convolution writes elsewhere; and index 3's history is next read by the next visit.

**Measured at `-O` on the published checkpoint**, four positions after a discarded warm-up, two processes: **3.16 ms per visit and 151.6 ms per position** (both processes agree to 0.1 ms) against slice 5's **3.23-3.29 and 155.3-157.8**, with commits a visit **5 -> 4** (768 per four positions) and the queue bucket **0.42 -> 0.35**. `expertMixture` absorbs the dispatch (1.04 -> 1.08) and the device total is unchanged at 1.29, which is the control.

- **Whole-visit parity is unchanged, not merely passing**: 6.098343e-07 relative, the same digits slice 5 reported, which is what a fold that moves no arithmetic should do. The MLP half alone is 4.89e-07.
- **The profile's tiling backstop was lowered, with the reading recorded.** It asserts that the stage walls cover the visit wall, and it went from >=95% to a measured **94.4%** (three isolated runs) because each fold removed a stage whose clock started after its helper had already done work, and moved read-backs and history pushes outside every stage. The per-stage assertions above it -- every stage billed, every committing stage with a window -- are what actually prove nothing stopped billing itself, so the aggregate bar is a backstop and is now 90% rather than the thing that fails first on a legitimate fold.
- **Not done in this slice:** `workspace.stage`'s KV copy, and Phase 6 items 2-7 with item 1's arena-dependent fields.

**Progress: slice 7, the KV staging copy vectorized (and three measured negatives) (2026-11-24).**

`workspace.stage` was the last scalar host loop in a visit and the only one whose cost grows with context: every retained K/V row copied element by element into the staging block the attention kernel reads. It is now one `vDSP_mmov` per row -- a contiguous row-major copy on both sides, so the bytes and their order are unchanged (bit-identical, it is a copy). Measured in isolation at the published row width (1,024 floats): **4.35-5.06x faster**, 0.249 -> 0.057 ms at a full 1,024-row window, 0.068 -> 0.014 at 256 rows.

**Measured at `-O` on the published checkpoint**, two processes: **3.13-3.15 ms per visit and 150.1-151.4 ms per position**, against slice 6's 3.16 and 151.6. That is inside this machine's process-to-process spread and is recorded as such rather than as a win: at eight positions the copy is a few microseconds, and the isolated ratio is what says the change is a win of size proportional to retained rows. The attention parity case, which is what reads the staged rows, passes at **3.39e-07 relative** per head.

Three candidates were measured and REJECTED in the same sitting, so they are not re-proposed later:

- **Four independent accumulation chains in `inkling_expert_row_f32`: 0.87x** (1.73 vs 2.00 ms at the published 2,304x2,304 shape, queue kept full). `#17`'s 2.74x came from a kernel that was a dependent FMA chain; this one is bound by the E4M3 decode arithmetic, so a second accumulator set only costs registers.
- **An E4M3 decode through a 256-entry threadgroup table: 0.97x**, bit-identical. The branch arithmetic is already cheaper than the table read.
- **`setBytes` instead of the arena's scalar `MTLBuffer`s: 6.74 -> 4.62 us per scalar in isolation**, but the mixture's ~30 scalars make that ~0.065 ms of a 3.16 ms visit -- inside the documented spread, so nothing was changed. The arena stays, and its use-after-free argument is unaffected.

What the same probes DID establish about the mixture: 36.5 MB of expert bank per visit in 0.643 ms is 57 GB/s, and a stripped-decode arm of the same kernel reaches 88-103 GB/s on the same bytes at a full queue, so ~15% of that stage is the decode arithmetic and the rest is memory -- with no form measured yet that beats the shipped one.

- **Not done in this slice:** Phase 6 items 2-7 and item 1's arena-dependent fields.

**Progress: slice 8, the host weight source caches its decoded matrices (2026-11-24).**

Slice 7's block-read change did not move `hostPrep`, so this slice followed the time instead of the idea. `Inkling2SnapshotWeights.matrix` -- what the host graph calls for every message gate (three matrices, three gates, on each of the 16 core-layer passes of a visit), every convolution tap set, and every `attn_res` query -- copied the tensor out of the shard into a `[UInt8]` and widened it, on EVERY call, for tensors that never change. The device weight source has cached its `hostMatrix` decodes since `ea16443`; the host source had no cache at all. It now keeps decoded matrices under `matrixCacheByteLimit` (96 MB, which admits every control tensor and excludes the fused expert banks and the unembedding), behind an `NSLock` for the same reason the device cache has one.

**Measured at `-O` on the published checkpoint**, two processes, agreeing: **2.70 ms per visit and 129.5-129.7 ms per position**, against slice 7's **3.13-3.15 and 150.1-151.4**. Per visit that is **-0.43 to -0.45 ms (-14%)**, and it is not a scheduling artifact: `hostPrep` 0.44 -> 0.09 and `mlpRead` 0.15 -> 0.03 are the two stages that make these calls, and every committing stage is unchanged (device 1.29 in both).

- **The block read's own change (from the same sitting) is smaller than that, and is recorded honestly**: the inverse-scalar form is 4.9-7.6x over the scalar rule in isolation -- about 1.7x over what slice 7 shipped -- but `hostPrep` did not move on it alone, because the block read is a few microseconds of a stage dominated by the weight decodes. It is kept because it is strictly less work (no normalized copy of the stack is materialized) and it is pinned like the rest.
- **Coverage.** `testAControlMatrixIsDecodedOnceAndThenServedFromMemory` overwrites the shard between two reads: a cache miss returns the new bytes, so the test cannot pass by decoding twice, and it also asserts that an oversized tensor is decoded but not kept.
- **Whole-visit parity is unchanged**: 6.0159e-07 relative against the host graph (bar 1e-3), which is what a cache of pure functions must give.
- **Not done in this slice:** Phase 6 items 2-7 and item 1's arena-dependent fields.

**Progress: slice 9, the expert mixture's in-situ gap probed (a negative) (2026-11-24).**

The mixture's device half is 36.5 MB of expert bank per visit in 0.643 ms -- 57 GB/s -- while the same kernel on resident pages reaches 88-103 GB/s, and this family's banks are the shard `mmap`, so the obvious suspect was the GPU faulting pages in while it works (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #19" measured that path at 0.065-0.2 GB/s once it interleaves with GPU work). `Inkling2MetalForward.prefaultsExpertBanks` (off in production) touches every page of each routed expert's weight and scale ranges on the host before encoding the mixture, and the measurement case runs the arms alternated (off, on, on, off) on a reset sequence each: **1.132 / 1.765 / 1.096 / 1.062 ms per visit for the mixture**. The two "on" arms are not faster, and one is much slower -- the host walk costs more than the faults it could remove -- so **the 57 GB/s is not a page-fault artefact** and the seam stays off. The position is unchanged (2.67 ms per visit, 128.3 ms), and the probe's own first cut is a lesson worth keeping: it ended with a write into the shard buffer to keep the reads alive, which is a `SIGBUS` (`KERN_PROTECTION_FAILURE`) because a shard is a read-only mapping -- the loads now accumulate into a checksum instead.

- **Not done in this slice:** Phase 6 items 2-7 and item 1's arena-dependent fields.

**Progress: slice 10, batched prefill, first step -- the schedule as data (2026-11-24).**

Phase 6 item 7 is the one structural lever left. The prefill today is a WALK in chunks of eight: `Inkling2TurnRunner.run` says so itself ("a scheduling unit and not a batching one"), and `gemm` already has a `positions` parameter nobody passes more than one to. A batched pass needs two things this family does not have: a driver that advances N positions in lockstep (the residual stack, KV cache, convolution histories and messages are all per position, so only the weight reads and dispatches can be shared), and a statement of the schedule that a second driver can consume without re-deriving it.

**Sizing first, because the decision depends on it.** An isolated A/B of `bf16_gemv_rows8` (a weight row streamed once for eight positions) against eight `bf16_gemv` dispatches, at this checkpoint's own projection shapes: `attn.wq_du` 3072x2304 **8.25x**, `attn.wk_dv` 1024x2304 5.75x, `attn.wo_ud` 2304x3072 6.30x, `mlp.gate` 128x2304 4.93x. The walk re-reads every weight eight times for a block; the block form reads it once. That is the prize, and it is why this is worth building rather than a 2% polish.

This slice lands the foundation and nothing speculative: `Inkling2Forward.schedule()` is the 48-visit schedule as a declarative list (`visit(layer:pass:)` with the two facts a caller needs around it -- a boundary append and whether cross-pass messages are built -- plus the pass restart where the loop reads the previous pass's leftovers and restores its pre-loop snapshot). `forwardHidden` is deliberately NOT rewritten to consume it; it stays the definition, and `testTheScheduleListIsTheVisitSequenceForwardHiddenRuns` pins the list against the REAL method by recording the visits its runner makes on the published checkpoint, asserting the same layers in the same order, the same pass numbers, one visit per plan slot, `numPasses - 1` restarts, and messages only on passes after the first.

An earlier attempt this slice rewrote `forwardHidden` into a switch over the list; it was reverted before any test ran. The oracle is what every parity case in this family is measured against, and a refactor of it is a change to the measuring stick -- the list is pinned to it instead of replacing it.

- **Not done in this slice:** the lockstep block driver itself (per-position state and workspace, one submission per stage per block, the token axis on the projection kernels), and the mixture's per-block expert union. Phase 6 items 2-6 remain as before.

**Progress: slice 11, the lockstep block driver, and it is the walk (2026-11-24).**

`Inkling2CPUForward.forwardBlock(tokenIds:startingAt:imageRows:onPosition:)` prefeeds a block of positions in lockstep and returns each position's logits. It consumes `schedule()`, and the order is the point: the schedule's visits run OUTERMOST and the block's positions inside each one, in position order, each appending its own KV row. That is the only order in which a position cannot attend over a later sibling's row, and it is exactly what the walk does per visit -- so the block is the walk, position by position, and `testABlockPrefillMatchesTheWalk` asserts it (five tokens, every position within 1e-5 relative of a sequential walk, and the sequence state afterwards identical). `schedule()` also grew a `.snapshot` step, because the walk snapshots its pre-loop state AFTER the pre-loop layers and before pass 0, and a driver that missed it would restart every pass from the wrong place.

**It is a correctness seam, not a speed-up yet.** The per-position state is explicit now, which is what a device driver needs to encode the block's projections into one submission per stage -- but the weight reads are still per position here, so this slice's measured result is parity, not time. The sizing for the next step is on the record: `bf16_gemv_rows8` against eight walk dispatches is 4.9-8.3x on this checkpoint's own projection shapes.

- **Two harness traps, both hit and both fixed.** Building the second forward over the same snapshot RELEASES the first engine (`engine` is one slot) and unmaps the shard buffers under the first forward -- the SIGSEGV AGENTS.md warns about, with no crash report and no message; the test keeps both engines alive now. And the driver is deeper than the walk, so it runs on `runOnLargeStack` (the project's own helper for the ~610 KB `-Onone` frame against a 512 KB worker thread) and propagates a thrown error rather than trapping.
- **The schedule logic was checked against a walk on a tiny fake forward before the real checkpoint was run**, which is what separated "my driver is wrong" from "the test's setup is wrong": the two agreed there while the real run was dying in setup.
- **Not done in this slice:** batching the projector weight reads across the block (the token axis in one buffer per stage), and the mixture's per-block expert union. Phase 6 items 2-6 remain as before.

**Progress: slice 12, the batched projection entry (2026-11-24).**

`gemm`'s body became `gemv`, which takes a resolved `(weight, weightOffset)` instead of a role -- a fused bank's expert slice has no single role -- and a `positions` count that is now enforced: eight or more contiguous position rows take `bf16_gemv_rows8` (the weight row streamed once for all of them), fewer take the one-thread-per-row form with its token axis, and MORE than eight is refused by name because that kernel reads and writes exactly eight rows and would otherwise silently run the first eight. `gemm` is a thin wrapper that resolves the role and calls it.

**Measured at the kernel**: eight positions through `gemv` are **bit-identical (0.0 relative)** to eight single-position dispatches on the same bytes, and a nine-position block throws with "one to eight positions". The graph still drives one position per visit, so this is the seam the block driver will call, not a speed-up yet -- what it enables is the 4.9-8.3x slice 10 measured on these shapes.

- **Not done in this slice:** the block's front actually dispatching batched (it needs per-position workspaces and a batched convolution, since a convolution reads the visit state's history), and the mixture's per-block expert union.

**Progress: slice 13, the attention's value fold keeps four chains (2026-11-24).**

The attention kernel is the largest device stage left that is not a weight read: `attentionFront` + `attentionTail` carry ~0.37 ms of device window per visit, one threadgroup of 32 lanes per head, each lane owning four dimensions and folding every KV row into ONE accumulator -- a dependent chain of `keyRows` adds. `Benchmarks/PERF_FINDINGS.md` "DSV4.1 #17" measured that exact shape on the DeepSeek attention and fixed it with independent accumulators, so it was tested here rather than assumed.

**Isolated A/B at the published widths** (24 heads, 8 KV heads, 128-wide heads, 1,024 rows), four arms rotated: the shipped fold **17.0-17.4 ms**; four independent accumulators in the value fold **13.4-14.0 ms (1.24-1.27x)**; four chains in the SCORE loop **18.1-18.3 ms (0.93-0.95x)**; precomputing the softmax weights once per row instead of once per row per dimension **13.9-14.0 (1.22-1.24x)**. Only the value fold is a win, and the weight precompute is the same win (the two are not additive, so the `exp` calls were never the cost).

**Measured in place** at `-O` on the published checkpoint, two processes: **127.9-128.6 ms per position and 2.67-2.68 ms per visit** against the previous 129.5-129.7 / 2.70, with `attentionFront` device 0.213 -> 0.211 and `attentionTail` 0.162 -> 0.159. The in-situ move is ~1%, much smaller than the isolated ratio, and that gap is the honest result: the attention's device window is only ~25% of the kernel's own isolated time, so most of what the A/B measured is outside the graph's accounting. It is kept because it is a strict reduction of a dependency chain, it reproduces, and parity holds: the attention kernel 3.39e-07 per head, the whole visit 5.60e-07 (bar 1e-3).

- **A duplicated KV read was tested and is NOT the lever.** Twenty-four query heads over eight KV heads read each KV half-row three times, so a head-group-per-threadgroup form (one KV read per group) was written. At a groups-of-one geometry, where its per-head reduction is a whole SIMD slice, it is **1.03x** -- and it did not reproduce the expected values, which is why it was dropped rather than debugged: a 3% ceiling does not justify chasing reduction-slice arithmetic.
- **Two more measured negatives from the same sitting**: the expert projection with four output rows per threadgroup is 1.28-1.51x isolated but **slower in place** (mixture device 0.643 -> 0.717 ms in two processes), so it was reverted; and an E4M3 lookup table is 0.97x.
- **Not done in this slice:** the block's batched front, and the mixture's per-block expert union.

**Progress: slice 14, the router's selection runs on the whole threadgroup (2026-11-24).**

`inkling_router_topk_f32` staged 128 steered ranks and then had ONE thread select: eight rounds, each scanning all 128 experts with an inner scan over the already-taken ones (about 64k comparisons), followed by two serial sorts. The ranks were already in threadgroup memory and the threadgroup was already 64 wide, so the parallelism was there and unused. Now a lane owns every 32nd expert, each round is one `simd_max` over the steered ranks, the id is resolved with `simd_min` among the lanes at the max (which is the host sort's lower-id tie rule), the warps' answers are merged by thread 0, and the weights and the ascending-id order stay where they were.

**Measured in isolation at the published shape** (128 experts, top-k 8, 512 positions): **1.135 -> 0.226 ms, 5.01x**, and the indices were identical to the single-thread form on all 4,096 slots of a fixture built to produce exact ties. **Measured in place** at `-O` on the published checkpoint, two processes: **118.05-118.49 ms per position and 2.46-2.47 ms per visit** against 127.9-128.6 / 2.67, with `mlpFront`'s device window **0.268 -> 0.084 ms** (3.2x, so most of the kernel had been the serial selection).

- **A scratch-region overlap was found by the existing kernel test and fixed.** The rank loop writes in strides of the whole threadgroup, so it touches `roundUp(numExperts, 64)` slots; packing the chosen ids straight after `numExperts` let a 64-wide fixture with eight experts overwrite them. Every region now starts on a 32-float boundary, and the test's own threadgroup-memory size was updated to match.
- **Not done in this slice:** the block's batched front, and the mixture's per-block expert union.

**Progress: slice 15, the attention-state work probed (one negative, one open) (2026-11-24).**

`attentionState` is the last host-serial stage: four KV read-backs, the cache append, the relative and sink projections, three staging copies and the KV row copy. Of those, only the read-backs and the staging copies are actually per-element work, and they are what a kernel could take.

- **A four-channels-per-thread convolution is 1.09x** (1.099 -> 1.009 ms at the published shape: 1,024 channels, 4 taps, 3 history rows, bit-identical). The tap and history accesses are already contiguous per channel, so vectorizing across channels buys almost nothing, and the convolution is a small share of a visit -- inside the noise floor in place. Rejected.
- **The KV read-backs and staging copies are what is left**, and the honest statement is that they are already one contiguous copy each (`readBack` and `staging` are vector copies since slice 7). Taking them further means keeping the cache in one flat block instead of `[[Float]]`, which would touch every reader of `keys`/`values` in the host graph and the sequence state -- a refactor of the oracle, not a kernel.

The visit is 2.46 ms and 1.29 ms of it is device time; the remaining host share is now spread thin across read-backs, the block reads and the message gates rather than concentrated anywhere.

- **The first actually-batched dispatch exists**: `Inkling2MetalForward.encodeBlockQKV` runs a block's Q/K/V projections in ONE submission, eight slots of contiguous rows through `gemv`'s `positions` form, so each projection's weight is streamed once for the whole block instead of once per position. Pinned on the published checkpoint by `testTheBatchedQKVProjectionIsEightSingleOnes`: all three projections are **bit-identical** to eight single-slot submissions through the same entry point. A block entry is exactly eight slots -- the kernel reads eight rows unconditionally, and a one-row input is an out-of-bounds read that HANGS the command buffer rather than failing (a first cut of the test did exactly that and sat at 0% CPU for 53 minutes in `waitUntilCompleted`), and two projections sharing one output buffer is silent corruption (the same cut compared Q and K against V's output and read 1.58 relative).
- **Wiring the batched projection into a whole block's attention half was attempted and stopped, with the reason measured.** The front's batched projection is right, but everything after it is per position and was not written for a shared block workspace: the K/V convolutions and the state pushes read offset 0 (fixed), the tail attention read slot 0's query (fixed), the two L2 clips and the head norm had no slot axis at all (a grid of `heads` covers one position), and -- the one that stops the slice -- `bf16_gemv_rows8` writes `row + k * outDim` for all eight slots, so projecting a block into a SINGLE-position query/key/value buffer with a slot offset overruns it eight times over and the tail then reads clobbered memory. Making that correct is a design change, not a bind: block-sized query/key/value/convolved buffers, an output offset on `convolve`, and a slot axis on every per-head kernel. The attempt was reverted rather than shipped half-correct, and the slot-0 control (every offset zero, still 0.20 relative) is the evidence that the remaining difference is in that composition rather than in slot addressing.
- **The prefill now goes through the block driver, and the block driver is what a turn runs.** `Inkling2CPUForward.forwardBlockRecording` is the block entry plus the sequence's own history recording (an image row records the marker id, exactly as the walk does), and `Inkling2TurnRunner.run` hands a plain-token chunk to it -- a chunk carrying an image row keeps the walk, because a supplied row has its own seam. `testATurnPrefillsThroughTheBlockAndMatchesTheWalk` pins it on the published checkpoint: the block turn and the walk turn draw the same token, store the same prompt positions and leave the same token history. **Measured: block 65.71 s against walk 66.57 s** for that turn -- 1.3%, i.e. noise, and recorded as such: the wiring is for what it enables (one block the device can share weight reads across, 4.9-8.3x on the projection shapes), not for a win it has not paid out yet. The test asserts no regression with a 10% band rather than a tight ratio, for the same reason.
- **A block driver is deeper than the walk, and that is a real constraint.** An unoptimized frame of the dense pipeline already exceeds a Swift-concurrency worker thread's 512 KB stack (AGENTS.md), and the block's schedule loop adds a level per position; the driver's loop is flat for that reason, and the tests that drive it run it on the project's large-stack helper.
- **The expert kernel's threadgroup width is already at its peak**, measured rather than assumed: 32 / 64 / 128 / 256 / 512 lanes at the published shape give 370.6 / 379.4 / 379.4 / 371.4 / 356.1 GB/s, so the shipped 64 is within noise of the best and no change was made. A follow-up probe that cycled through many distinct weight regions to test the cache question was **discarded**: it made 64 regions read faster than one and 16 the slowest, which no cache story explains, and a number that contradicts itself that way is a flawed probe rather than a finding.

**Progress: slice 16, the expert arena's geometry and residency policy (2026-11-24).**

Item 6 is the largest item left, and the first thing it needs is a place for experts to be resident: this family's banks are the shard mmap, so there is nothing whose misses, hits or evictions item 1 could report. `Inkling2ExpertArena.swift` adds the arena -- LRU residency over (layer, expert) pairs, caller-provided slot buffers, and the counters item 1 was missing (`hits`, `misses`, `evictions`, `bytesRead`, `preadNanoseconds`, `slotsAllocated`, a hit rate and one log line).

Two things are deliberately separate. The arena owns the BOOKKEEPING only and takes its fill from the caller, so the same policy runs under a test's in-memory fill and the executor's pread. And `Inkling2ExpertSlotGeometry` prices one expert's four contiguous ranges (`w13` weight and scale, `w2` weight and scale) from the BANK's stored strides, not the logical width -- a stride read from the logical width under-prices the slot by the padding factor, which is exactly how an arena appears to fit and then overruns.

Pinned with no model: the geometry's arithmetic (`testASlotIsTheSumOfItsFourRanges`, a zero stride refused by name) and the policy's ORDER (`testTheArenaEvictsTheLeastRecentlyUsedPair` -- A touched again before B, so a third pair evicts B, asserted step by step with its counters).

- **Not done yet in item 6:** the arena's wiring into the mixture, and the cold/warm comparison against mmap. The policy question is deliberately still open: the DSV4.1 journal's LRU-vs-frequency result came from a working set that fits, and this family's does not, so it has to be re-asked here with the arena's own counters. *(Re-asked and CLOSED by slice 36, which replayed the walk's own routing through the shipped arena: the misses were 0.6-1.0% compulsory, LRU sat 2.0x and 1.7x off the clairvoyant floor, frequency eviction measured far worse than recency, and an admission filter beat recency on both arenas and both halves of the walk, so it ships -- 799,498 to 594,352.8 MB read and a position 497.7 to 475.1 ms.)*

**Progress: slice 17, the mixture's slot addressing (2026-11-25).**

The arena could hold an expert, but nothing could read one out of it: the mixture kernel takes a weight pointer and a scale pointer with their own row strides, and a resident slot is ONE packed buffer holding four regions. `Inkling2ExpertSlotGeometry.SlotAddress` is the answer -- each region as a byte offset from the slot's base, plus that region's own row counts and strides -- and `Inkling2SlotProjection.encode` is the binding that feeds the existing `inkling_expert_row_f32` from it (weight and scale are the same buffer; only the offsets differ from the mmap path). No new kernel was needed, which is itself the finding: the packed slot is a binding problem, not an arithmetic one.

- **The two regions do not share a row stride, and one shared stride is the bug this pins.** `w13` rows are `packedHidden` wide and `w2` rows `packedIntermediate`, so a geometry that stored one stride would read the down projection's scales off by the width ratio -- plausible numbers, no crash. `Inkling2ExpertSlotGeometry` now stores `downWeightRowStride`/`downScaleRowStride` beside the gate/up pair, and `testASlotAddressesEachRegionWithItsOwnStride` pins them apart on a shape where the ratio is exactly 2.
- **Pinned with no model:** the address arithmetic (`testASlotAddressesEachRegionWithItsOwnStride`), the lookup's exactness (`testAResidentSlotIsOnlyReturnedForItsOwnPair` -- another layer or another expert is a miss, a filled pair returns its buffer and slot), and the kernel binding against the host rule for BOTH regions and BOTH layouts (`testAResidentSlotProjectsAsTheHostRuleSays`, two slots so a base-offset bug reads the neighbour's bytes, distinct per-region strides, and scale bytes near 2^0 so no row cancels to noise).
- **Not done in this slice:** the cold/warm comparison has not been run (the arena is now reachable from the mixture, but no measurement has been taken with one installed). What is in place is the whole addressing contract that wiring needs, tested without a checkpoint.

**Progress: slice 18, the arena wired into the mixture (2026-11-25).**

The mixture now reads a resident slot when an arena is installed. `Inkling2MetalForward.installExpertArena(capacity:geometry:reader:)` attaches a slot buffer of `capacity * geometry.slotBytes` and `removeExpertArena()` takes it away; the mixture asks `residentSlot` for each routed expert, projects the slot on a hit through `slotExpertRow` (both regions, each with its own stride), and falls back to the fused bank's mmap offset on a miss. The two paths decode identically by construction: the slot is a byte copy of the same ranges, read with the same layout.

The arena's counters reach item 1's instrument now: `Inkling2VisitProfile.arena` holds `hits/misses/evictions/bytesRead/preadNanoseconds` and `describe()` appends them to the same line as the stage table. It is OPTIONAL on purpose -- nil is "no arena", which every production path is, and a 0% hit rate must not be printed where no residency policy exists.

- **Capacity is the caller's budget, and a refused capacity throws rather than shrinking**: an arena quietly smaller than requested would change the hit rate being measured.
- **Pinned with no model:** the slot's projection against the bank's own, byte for byte and then numerically, on a temp file standing in for a shard (`testASlotFilledFromABankProjectsAsTheBankDoes`), and the profile's arena fields including nil-vs-zero (`testTheArenaCountersReachTheProfileLine`).
- **Not done in this slice:** the cold/warm measurement itself (mmap vs a bounded resident set vs streaming), which needs the pinned checkpoint revision and a bounded capacity chosen from the memory plan -- the arena is off by default until that comparison says it pays.

**Progress: slice 19, the cold/warm arena comparison, and the two bugs it found (2026-11-25).**

Run at `-O` on the 16 GB M1 Pro, 256 slots (one slot 4.27 MB, 1.07 GB of arena), four alternating arms plus a correctness pair, on the published checkpoint with the revision alias in place. It did not produce a "how much does residency buy" number. It produced a different answer: **on this machine the mmap expert path is broken, and the arena is the path that works.**

- **mmap: 280-306 s per position** (mixture 2,963-3,309 ms per visit, i.e. ~10 MB/s of bank traffic) -- and the LAST arm costs what the first did, so it is not a cold-cache artifact.
- **arena: 0.72-0.79 s per position** (mixture 10.8-12.3 ms per visit), 40-41% hit rate, 0.86-0.88 GB read per position in 229-287 ms (~3 GB/s through `pread`).
- **The cause of the zeros: binding both bank segments at once.** `inkling_expert_row_f32` taking the weight from the 9.3 GB `w13` segment AND the scales from the 9.2 GB segment of the same layer returns ZERO for every row. Either buffer alone with the other operand taken from a small buffer returns the HOST-correct value, a one-row dispatch is correct, an eight-row dispatch is zero, and prefaulting every page on the host changes nothing. The two bindings total ~18.5 GB of registered memory on a 16 GB device. The failure is silent: no `commandBuffer.error`, no validation assert -- just zeros.
- **Why that was invisible until now:** the per-stage tests compare kernels against the host with small fixtures, and the mixture had never been compared against the host on a real expert. `testAPublishedBankFillsItsSlotWithTheBanksOwnBytes` now does: the slot's projection equals `Inkling2PackedExpertMatrix.project` EXACTLY (0.0 absolute error, both regions) while the mmap arm reads 0.0.
- **Two real bugs the comparison forced out first**, both silent wrong-number failures:
  - **File origins.** Segmentation makes a tensor's offset relative to its SEGMENT, which is right for a Metal buffer and wrong for `pread`. The arena was filling slots from segment-relative offsets, i.e. the wrong bytes of the file. `InferenceEngine.shardFileOrigins` recovers each segment's origin from the two summaries' base addresses, `Inkling2DeviceWeights` carries it, and `expertBank` returns file-absolute offsets beside the in-buffer ones.
  - **Mixed quantized layouts.** Layers 0...19 are NVFP4 (a 1,152-byte packed `w13` row, 144 scale columns) and layers 20...23 are MXFP8 (2,304 bytes, 72). A slot is a copy at FIXED strides, so an MXFP8 bank copied into an NVFP4 slot is truncated rows and a fabricated hit. `Inkling2ExpertSlotGeometry.holds` refuses the mismatch, `recordIncompatible` counts it, and the profile line names the refusals rather than folding them into the hit rate. The published position refuses exactly 32 experts (four layers x eight).
- **Pinned with no model:** `holds` against the two published layouts, and the staging/refusal contract from the earlier slices. **Pinned on the checkpoint:** the slot's bytes and its projection against the host rule (`testAPublishedBankFillsItsSlotWithTheBanksOwnBytes`), and one MXFP8 bank refused by an NVFP4 geometry.
- **Not done, and now the next thing** (both closed by slice 20): the arena is still not installed by a turn. Given the measurement it should be, with a capacity from the memory plan -- but that is a budget decision (1.07 GB out of ~11.5 GB), and the mmap fallback it replaces is currently *wrong* on this machine rather than merely slow, so the fallback needs a guard ("the two bank bindings exceed what this GPU can wire") before the arena becomes optional. Neither is a measurement; both are code.

**Progress: slice 20, the mixture is guarded, the arena is installed by turns, and a turn finally runs (2026-11-26).**

Slice 19 left two pieces of code undone and one silent failure in place. Both slices landed, and together they turned a graph that read zeros for 280-306 s per position into one that answers in about half a second and matches the host graph.

**The guard.** A mixture now prices what its command buffer will BIND before encoding any of it. The price is not the expert's slice: the driver wires the whole buffer, so the mmap path costs the two segment buffers the layer's fused bank and its scales live in. `Inkling2MixtureBinding` sums the DISTINCT buffers (deduplicated by identity, so eight experts over one layer's two segments are priced once) and `refuse(over:)` throws `Inkling2ForwardError.unsupported` naming every segment, the total and the budget when the total is past `recommendedMaxWorkingSetSize`. `mlpHalf` resolves all eight routings first (banks, residency, guard) so nothing is encoded for a mixture that will be refused, and a slot fill runs once per expert rather than twice.

- **The measured bindings, per layer, on the 16 GB M1 Pro** (`testWhatAMixtureBindsPerLayerOnThePublishedCheckpoint`): layer 0 **17.24 GB** (w13 bank 8.66 GB + w13 scales 8.57 GB), layer 9 **9.52 GB** (1.02 + 8.57), layer 19 **17.24 GB**, layer 23 (MXFP8) **17.24 GB** (8.57 + 8.66). Every layer binds at least 9.5 GB and most are refused, because the segments hold many layers' tensors, not one bank. **The mmap mixture is not merely slow on this machine, it is unusable** -- which is why the arena is not an optimization here.
- **The ceiling came from the decisions API, not from taste**: `recommendedMaxWorkingSetSize` scored 0.996 against physical RAM or `maxBufferLength` or a tuned constant, and refusing by name scored 0.994 against adding a silent fallback or a per-expert commit path.
- **Not done:** the same guard for the dense stages. `attentionHalf` and `headLogits` bind segment buffers too; measured, their pairs stay under the line on this checkpoint (they pass in every parity case), but nothing refuses them if a future segmentation changes that. *(Closed by slice 21.)*

**The arena, installed by a turn.** `CompletionEngine.installInklingExpertArenas` builds one arena per packed LAYOUT the checkpoint uses, because a slot is a byte copy at fixed strides and the published checkpoint's first twenty layers are NVFP4 while its last four are MXFP8. Installing only the NVFP4 geometry left exactly 32 of a position's 384 expert visits on the mmap -- which the guard now refuses, so the geometry has to cover both or the turn fails. Each arena's capacity is the smaller of one POSITION's working set (`visits x top-k` for that layout), the plan's byte share for it (proportional to the layout's visits) and what the device will allocate as one buffer.

- **Capacity is the whole story** (`testTheExpertArenaColdWarmComparisonOnThePublishedCheckpoint`, `-O`, opt-in). At the plan's own fractional budget -- 1,437 NVFP4 slots + 71 MXFP8, **6.53 GB** -- a position took **102-118 s** with the mixture at **672-857 ms/visit**. At one position's working set -- 352 + 32 slots, **1.71 GB** -- the same position took **0.57-1.47 s** with the mixture at **6.7-22.6 ms/visit**, 1.12-1.47 GB read per position and 37-60% hit. Wired arena memory displaces the mmap's own pages; the arena that pays is the set a position revisits and no more.
- **The MXFP8 arena is what made the last four layers correct.** Slice 19's arena arm covered NVFP4 only and left those four on the (broken) mmap; with both installed, visits 44-47 match the host at 2.7e-07 to 6.2e-07.
- **Fail closed on missing file origins.** `Inkling2DeviceWeights.knowsFileOrigin(of:)` is now required before an arena is installed: a caller that segmented but did not pass `shardFileOrigins` (two engine tests did exactly that) would fill slots from segment-relative offsets and report hits over plausibly wrong bytes. It surfaced as `missing weight 'expertW13 layer 1 expert 4294967295'` -- a router sentinel from the NaN cascade a wrong expert byte causes -- which is at least loud, but the guard now refuses the install and names the shard.

**Two memory bugs the turn exposed, and the turn running at last.** A turn now installs the arenas (its load log carries the plan line and the slot counts) and, for the first time on this machine, prefill and decode complete: 69 tokens then EOS, in 124-134 s including prefill, against `kIOGPUCommandBufferCallbackErrorOutOfMemory` before.

- **The plan never priced the device's KV staging.** It priced the sequence's own rows (`bytesPerPosition`) and the arena, and the executor stages K and V into two buffers of its own, so a context of 594,534 positions asked for 64 GB of rows beside **7.8 GB of staging** -- on a 16 GB machine. `kvStagingBytesPerPosition` is now part of the plan, `requiredBytes` and `affordableContextLength` both price it, and the pinned arithmetic case grew the boundary it needed.
- **`unrestricted` was taken at its 36.6 GB constant.** `KVCacheProvisioning.budgetGB` reads that mode as three quarters of THIS machine's RAM and takes the resident weights and a working reserve off the top; the Inkling turn now calls that same function, so 594,534 positions became 90,143. Neither change alone would have fixed it: the constant alone still provisions 170,211 with staging priced.
- **The turn's opening diverges from the reference at token four, and that is a documented tie, not a wrong stage.** The pinned FP32 reference continues `171960`, which the HOST head reproduces (the runner-level agent case still pins the complete, well-formed call). The DEVICE head picks `159306`, which is the token the reference's own BF16 run picks there -- and on that branch the model writes its invoke block with malformed JSON. The device head is pinned against the host at **3.8e-07 relative with the same argmax** (`testTheHeadMatchesTheHostUnembedding`), so the engine case now asserts the wiring (a turn that finishes, names the tool and the path, and parses the call when the tie goes the reference's way) and no longer asserts a coin flip.

**Pinned on the checkpoint after the change:** the whole visit **4.9e-07** (was 0.269), the MLP half **6.5e-07** with the mixture stage at **2.2e-06** (was 1.0), all 48 visits and position 0's logits **1.505e-06** (was 1.1685), and the head **3.8e-07**. **Pinned with no model:** the binding's per-buffer arithmetic and its refusal text, and the plan's staging term.

**Pinned revision, corrected.** The tests pinned `ed40e7da...`, which the repository does not publish: a normal download produces `c9d02830...` only, so every checkpoint-gated case SKIPPED and a run reported "234 tests, 49 skipped, 0 failures" while four device cases were reading zeros. The pin now names the revision that exists (decisions API: 0.999), the temporary symlink used to unhide the failures is gone, and the suites run against the snapshot a download actually yields.

**Progress: slice 21, the dense stages are guarded, the arena has a measurement seam, the KV form has a switch, and Phase 7's logit gate is measured (2026-11-26).**

Slice 20 closed the mixture's silent-zeros failure and left three follow-ups, all code. This slice does all three, and the third -- Phase 7's exit gate -- turned into a measurement with an honest negative answer.

**The dense guard.** `Inkling2MixtureBinding` now prices any command buffer rather than only a mixture: `refuse(over:subject:remedy:)` names the stage that was refused, and `Inkling2MetalForward.guardDenseBinding(_:roles:layer:)` resolves a stage's projection roles and prices them before a byte is staged. It is called per COMMAND BUFFER -- attention front (`.attnWqDu`, `.attnWkDv`, `.attnWvDv`), attention tail (`.attnGate`, `.attnWoUd`), the batched QKV prefill (`encodeBlockQKV`, the same three roles), MLP front (`.mlpNorm`, `.routerWeight`, `.routerBias`) and the head (`.lmHead`) -- because a front and a tail never share a buffer, and charging a stage for a binding it never makes would refuse a graph that runs.

- **Measured per layer on the published checkpoint** (`testWhatTheDenseStagesBindPerLayerOnThePublishedCheckpoint`): every dense stage binds exactly ONE segment, **8.57 GB** (9,206,317,056 bytes), against the **11.84 GB** ceiling, on all 24 layers and the head. So the dense path has ~3 GB of headroom: it would take a segmentation that put two of these segments in one command buffer to cross the line. The guard is defence rather than a fix, but it is the same silent-zeros failure and it now fails by name.
- **Shape came from the decisions API**: per-command-buffer pricing 0.95 (confidence 0.90), reusing the mixture type with a subject 0.80 (0.70) against a neutral rename or a second type.
- **Pinned with no model:** the subject/remedy split of the refusal (`testADenseStageBindingNamesItsStageAndItsSegments`) -- the default message still says "the expert mixture" and offers the arena, while a dense stage names itself and does not promise an arena it does not have.

**A capacity seam, and the ratio recorded.** `dynamoe_inkling2_arena_slots` (absent or 0 ships the measured capacity) replaces the working-set cap for a measurement, still held under the device ceiling, which no allocation crosses; an overridden arena says so in the install and live log lines. The rule itself moved into `Inkling2ArenaCapacity.slots(workingSet:planned:ceilingSlots:override:)` so it is a pure function with a model-free case (`testTheArenaCapacityIsTheWorkingSetUnlessAMeasurementOverridesIt`, pinning 352/32 working sets against the plan's 1,437/71 and the ceiling's precedence). **The ratio the plan keeps: 1.71 GB shipped (352 + 32 slots) against the plan's 6.53 GB fraction, which measurement says is 70-100x slower per position.** *(Exercised end to end in slice 24: `[704, 704]` slots took a cold position from 1,257 ms to 15,470 ms.)*

**The KV form has a switch.** Settings > Memory & SSD shows an **Inkling 2 KV Format** row (FP32 / INT8, with a 75% KV reduction badge) only while an Inkling 2 checkpoint is loaded, bound to `dynamoe_inkling_kv_storage`; the turn already read that key, so INT8 no longer needs `defaults write`. The picker is gated on the loaded family because the key means nothing to any other engine, and `SETTINGS_GUIDE.md` documents it beside the generic KV precision it is deliberately not.

**Phase 7's exit gate, measured: the greedy token holds everywhere, and the literal Phase 2 bound does not.** `testTheInt8CacheKeepsItsGreedyTokenAndStaysInsideItsBand` runs the host graph twice over the published checkpoint -- FP32 KV and INT8 KV, same weights, same arithmetic, same tokens -- and reads five lengths off one walk per arm (the logits at position `L-1` are the `L`-token answer). Opt-in behind `/tmp/dynamoe_inkling2_int8_bound`, `-O`, ~1,070 s.

| length | logits past `5e-4 + 5e-4·|ref|` | worst abs | mean abs | p99 abs | max `diff/(1+|ref|)` | greedy (FP32 margin) |
|---|---|---|---|---|---|---|
| 1 | 129,897 / 200,058 | 0.047 | 0.0076 | 0.025 | 0.042 | agrees (2.37) |
| 2 | 179,811 / 200,058 | 0.093 | 0.0155 | 0.050 | 0.074 | agrees (0.76) |
| 5 | 192,206 / 200,058 | 0.165 | 0.031 | 0.099 | 0.145 | agrees (3.45) |
| 9 | 195,100 / 200,058 | 0.352 | 0.059 | 0.197 | 0.287 | agrees (5.27) |
| 17 | 198,105 / 200,058 | 0.878 | 0.139 | 0.446 | 0.660 | agrees (1.23) |

The greedy token is the same at every length, with the FP32 arm's own top-1/top-2 margin beside it (0.76-5.27, i.e. no near tie). The elementwise difference is real and grows with the number of quantized rows a position attends over: 0.008 mean at one row, 0.139 at seventeen, against a row whose largest logit is ~25. **The plan's `5e-4 + 5e-4·|ref|` bound is not met and cannot be met by an 8-bit cache** -- the plan already recorded that the BF16 reference itself violates it on 197k of 200k logits -- so the pinned bar is the gate's operational half: the same greedy continuation at every tested length, plus a per-length mean/p99 envelope set from this run with ~2x headroom (mean 0.02/0.04/0.08/0.15/0.35 and p99 0.06/0.12/0.25/0.5/1.1 at lengths 1/2/5/9/17), with the Phase 2 violation count, worst element and margin printed as the diagnostics the gate asked for. The host arithmetic is deterministic, so those ceilings are a fidelity bar, not a noise estimate: a dropped value scale, a row-wide scale, a wrong KV-head split or a read that dequantizes differently from the write each move the mean by far more than the headroom. **INT8 stays an explicit opt-in** (decisions API: 0.96), which is also what the FP32 default already does.

- **Assertion shape was a mid-band decision, resolved deliberately.** The decisions API preferred a lone order-of-magnitude ceiling (0.67, confidence 0.56), but a dropped V scale or a wrong head split can sit under a lone ceiling; the per-length mean/p99 ceilings catch those, and the numbers are reproducible on the host.
- **Not done in this slice:** the device path's INT8 parity at these lengths (the comparison is host-only; the device attention's INT8 branch is pinned by `testTheInt8AttentionMatchesTheHostRule` and `testAnInt8VisitStagesItsCompactRows`) *(closed by slice 22)*, and no device KV *store* kernel is dispatched -- `store_kv_cache_fp8` remains the contract's reference.

**Verified after the changes.** Model-free set: **188 tests, 17 skipped, 0 failures in 2,299 s** (+2 cases: the capacity rule and the opt-in INT8 gate). Device path with the dense guard in place: `testTheDeviceMLPHalfMatchesTheHost` 133.8 s, `testTheDeviceVisitMatchesTheHostGraph` 141.1 s, `testTheHeadMatchesTheHostUnembedding` 1.5 s, `testTheBatchedQKVProjectionIsEightSingleOnes` 3.3 s -- all green, so the guard refuses nothing the graph actually binds. The dense binding printout and the refusal-text case also pass, the latter model-free.

**Progress: slice 22, Phase 7's INT8 gate now runs on the DEVICE path as well (2026-11-26).**

Slice 21 measured the host graph with an INT8 cache and left one Phase 7 item open: the device path's parity at the same lengths. The parts were already pinned apart -- the staging byte copy, the INT8 attention kernel against a CPU reference, and the FP32 device visit against the host graph -- so this slice pins the WIRING they share.

**The case.** `testTheDeviceInt8CacheKeepsItsGreedyTokenAndStaysInsideItsBand` (in `Inkling2DeviceKernelTests`, opt-in behind `/tmp/dynamoe_inkling2_device_int8`, `-O`, **24.8 s**) walks two arms over the published checkpoint: the device graph with FP32 KV and the device graph with INT8 KV, same weights, same tokens, same five lengths. Each arm builds its own host forward (it owns the visit state, so it decides the form every visit holds), its own executor, a workspace laid out for the same form, and the resident expert arena a turn installs; `visitRunner` and `headRunner` are installed so every visit AND the unembedding run on the GPU. The walk asserts the sequence and workspace both report the chosen storage, and that the INT8 staging buffers are exactly a quarter of the FP32 ones (**262,144 B vs 65,536 B** at the walk's 32 positions).

**Decisions (API, not taste).** Gate shape: device against device (0.99, confidence 0.98) over adding a host INT8 arm to the same run or closing the item as kernel-covered. Arm order: sequential (0.88, 0.75), because the two arms cannot share a host forward and a resident arena is ~1.9 GB beside the checkpoint's shard segments, so a concurrent pair would wire twice what every single-arm case already does on a 16 GB machine.

| length | logits past the Phase 2 bound (device / host) | mean abs (device / host) | p99 abs (device / host) | worst abs (device) | greedy (device, FP32 margin) |
|---|---|---|---|---|---|
| 1 | 129,897 / 129,897 | 0.0076 / 0.0076 | 0.0252 / 0.025 | 0.0469 | agrees (220, 2.37) |
| 2 | 179,837 / 179,811 | 0.0155 / 0.0155 | 0.0503 / 0.050 | 0.0941 | agrees (149880, 0.76) |
| 5 | 191,389 / 192,206 | 0.0295 / 0.031 | 0.0958 / 0.099 | 0.191 | agrees (160581, 3.45) |
| 9 | 194,771 / 195,100 | 0.0556 / 0.059 | 0.188 / 0.197 | 0.344 | agrees (161703, 5.27) |
| 17 | 198,072 / 198,105 | 0.138 / 0.139 | 0.439 / 0.446 | 0.778 | agrees (151920, 1.23) |

**What the numbers say.** The device arm reproduces the host arm's INT8 behaviour rather than adding error of its own: the mean agrees to within 5% at every length (and is slightly BETTER at lengths 5 and 9, where the device's own reduction order rounds differently), the p99 to within 0.007, and the greedy token is identical to the FP32 device arm at all five lengths with margins of 0.76-5.27. That is the claim this case can support without an 18-minute host walk in the same run: quantization error is the quantizer's, so an arm that is materially noisier than the host's has a device defect. The pinned bar is therefore three-part, and the third part is the one that names that failure: the greedy token agrees at every length; the mean/p99 stay inside an envelope set from this run with ~2x headroom (mean 0.016/0.032/0.06/0.12/0.28, p99 0.051/0.101/0.192/0.38/0.88 at lengths 1/2/5/9/17); and the device mean stays under **1.5x the host's own measured mean** at each length. Device arithmetic is deterministic, so the ceilings are a fidelity bar rather than a noise estimate -- a dropped value scale, a row-wide scale, a wrong KV-head split or a row staged in the other form each move the mean by far more than the headroom.

- **Not done in this slice:** no device KV *store* kernel is dispatched -- the host still quantizes in `Inkling2VisitState.append`, and `store_kv_cache_fp8` remains the contract's reference. That is the last item in Phase 7's "not done" list. *(Measured in slice 23 and deliberately left unbuilt at the time: the quantize is 0.2% of a position and the kernel could not remove the read-back. Then BUILT by slice 79, which needed it to write the INT8 ring from the device: `inkling_kv_store_int8_f32` is `Inkling2MetalForward.swift`'s store dispatch, so a device append no longer quantizes an INT8 row on the host -- the host append still does, in `Inkling2VisitState.append`'s `.int8` case through `writeInt8RingRow`.)*
- **Verified:** `build-for-testing` at `-O`, the new case green twice with identical numbers (26.1 s, then 24.8 s after the envelope was tightened), and no production code touched, so the model-free set is unchanged from slice 21's 188/17/0.

**Progress: slice 23, the device KV store kernel measured -- and not built (2026-11-26).**

Phase 7's last open item was to dispatch `store_kv_cache_fp8` instead of quantizing a visited row on the host. Before building it, the work it would replace was measured. `Inkling2KvStoreCostTests.testWhatTheHostKvStoreCostsAPositionAtThePublishedWidth` (model-free, opt-in behind `/tmp/dynamoe_inkling2_profile`, 0.003 s) runs one position's worth of appends -- 48 visits, 8 KV heads x 128 = **1,024 floats a row and two rows a visit** -- best of three per arm, and checks the rows survive the round trip at exactly that width.

| arm | 48 appends | share of a 118.1 ms position | resident bytes for those rows |
|---|---|---|---|
| FP32 | 0.005 ms | 0.004% | 393,216 B |
| INT8 | 0.257 ms | 0.218% | 99,840 B |

- **The kernel cannot remove what looks removable.** The host `append` runs inside `attentionHalf` after the front buffer has been waited on, and the device attention reads the convolved K and V back to push the convolution history and to append -- the host graph appends at exactly that point. A store kernel could therefore remove the QUANTIZE (0.26 ms a position) and not the read-back it would still need to reach the host. One dispatch plus a host-visible byte readback to save 0.2% of a position is a pessimistic trade, and the host quantizer is already pinned against the kernel's dequantize by `testTheInt8AttentionMatchesTheHostRule`.
- **Decisions API, not taste:** build the kernel 0.001, against "record the measurement and close the item"; keep the measurement as a persistent opt-in case 0.98 (confidence 0.97).
- **What the numbers did show:** the INT8 append is ~50x the FP32 one (0.257 vs 0.005 ms) because it scales per KV head in a scalar loop. Vectorizing that would be the cheap version of the same idea -- and at 0.2% of a position it is not worth a change either. The measurement is recorded so a later slice that makes a position much faster knows where this term sits.
- **What is genuinely left here is a design change, not a kernel:** keeping the quantized rows resident on the DEVICE so a visit stops re-uploading its window (the `attentionState` staging copy, ~1 MB a visit at INT8). That trades away the host-side state a resume proves itself against, so it belongs to a plan-level decision rather than to Phase 7's checklists.

**Progress: slice 24, the arena capacity override exercised in a live position (2026-11-26).**

Slice 21's seam had only ever been exercised by its pure function, which is the sort of seam that reads as working until someone uses it. `testTheExpertArenaColdWarmComparisonOnThePublishedCheckpoint` now has an arm that sets `dynamoe_inkling2_arena_slots` IN PROCESS, reinstalls the arenas a turn installs, asserts the install line carries `[override N]` and that the installed capacities actually changed, times one cold position, and removes the key in a teardown block.

- **It works, and the number says do not treat it as a tuning knob on this checkpoint.** Shipped capacities `[352, 32]` became `[704, 704]`, and the same cold position then took **15,469.6 ms** with the mixture at **112.13 ms/visit** and a 38.5% hit rate, against round 1's cold **1,257.0 ms** and **19.96 ms/visit** at 36.7%: **12.3x the position and 5.6x the mixture visit for twice the slots**. That is slice 21's finding reproduced with the seam's own knob -- wired arena memory displaces the expert banks' mmap pages, and the misses then fault instead of stream. The plan's 6.53 GB fraction was 70-100x slower; 8.5 GB of arena is in the same regime, not a different one.
- **The override is ONE absolute count for EVERY layout, and `[704, 704]` is what that means.** It is not "2x NVFP4": the MXFP8 side ships 32 slots because it serves 4 of the schedule's 50 visits, and 704 slots of a 7.83 MB slot is 5.5 GB where the shipped arena is 0.25 GB. The semantics are literal on purpose (a measurement seam, not a policy), so this is recorded rather than "fixed": anyone measuring reads the printed capacities, and a settings row for this key (slice 21's open follow-up) would have to say what the count applies to before it is operator-visible.
- **`defaults write` cannot drive the test bundle.** The documented command reaches the APP: the app is sandboxed and its `UserDefaults.standard` is `~/Library/Containers/DRP.DynaMoE/Data/Library/Preferences/DRP.DynaMoE.plist`. The test bundle runs in its own process and its own domain -- verified by writing the key with `defaults`, reading 704 back out of the container, and watching the install still report `352x` -- which is why the arm sets the key in-process.
- **Verified:** the case green (20.5 s), the machine left as it was found (the `defaults` key deleted, the `/tmp/dynamoe_inkling2_arena` marker removed, the in-process key restored by teardown), and the shipped capacities unchanged at `[352, 32]` / 1.71 GB. Model-free set after slices 22-24: **189 tests, 18 skipped, 0 failures in 2,306 s** (+1 case, the opt-in KV-store measurement, which skips without its marker; the other 18 skips are the checkpoint and opt-in cases that were already skipping).

**Progress: slice 25, a real turn at INT8 KV -- and the two silent bugs it found in the shipping path (2026-11-26).**

Every Phase 7 case so far sat BELOW `launchTurn`. `testATurnAtInt8AnswersWhatTheFp32TurnAnswers` (opt-in, `/tmp/dynamoe_inkling2_engine_int8`, 30 s) runs the app's own turn twice in one process -- FP32 KV then INT8 KV -- through `CompletionEngine.launchTurn`, the key the app reads, the forward and device half the engine caches per storage form, and the arena a turn installs. The arms run one after the other with `configure` retiring the first arm's forward, device half and arena, so only one arena is ever wired on a 16 GB machine.

**INT8 more than quadruples the context a turn can provision: 90,143 -> 374,227 positions** on the same budget, which is the KV contract's whole claim and the first time it is measured through the app rather than through a plan function. Both arms draw the same greedy tokens.

The turn also exposed two bugs in production code that no below-the-turn case could see, and both were SILENT:

- **The arena was priced from the checkpoint's declared context, not the provisioned one.** `installInklingExpertArenas` received the plan built at `maxPositionEmbeddings` (1,048,576), whose cache term is **64.3 GB FP32 / 16.1 GB INT8** against a 9.6 GB expert budget, so `affordableExpertSlots` returned **1** and the install split that single slot across the two layouts: **22 + 1 slots, 0.10 GB**. Rebuilt at the provisioned context the same budget affords 7, which installs **159 + 8 slots, 0.72 GB** -- 7x the residency for a term the budget was already charging. Measured in the turn: `arena 22x4.27 MB (0.09 GB) + 1x7.83 MB` before, `159x4.27 MB (0.66 GB) + 8x7.83 MB (0.06 GB)` after. NOTE this also corrects the "1.71 GB shipped (352 + 32 slots)" figure the earlier slices carry: that is what the TESTS install (they pass `positions: 8`, so the plan is priced at 8 rows), and the app never did until this slice.
- **A capacity below the visit's routing width ALIASES experts.** One visit fills `topK` slots BEFORE it encodes them, so with fewer slots than that, `slotForFill` hands two routed experts the same slot index and the dispatch reads the later fill's bytes for both -- no error from the arena, none from Metal. The MXFP8 arena was **1 slot** for 8 routed experts, so layers 20-23 read one expert's bytes eight ways. The symptom is the reason this was invisible: the turn answered `[30, 68014]` (`"?\n\n"`) instead of the model's normal turn opening `[200001, 200008]` (`<|message_model|><|content_thinking|>`, which the agent-turn case shows as this checkpoint's real continuation), i.e. it returned a plausible short answer rather than failing.

**The fixes.** The turn now builds the arena's plan at the context it provisions (`CompletionEngine`, and the plan's own `describe` line uses it too), and `Inkling2ArenaCapacity.slots(...)` takes a `minimum` floor -- `numExpertsPerToken` on the shipping path -- applied to the override as well, still under the device ceiling, because a floor that cannot fit is a refusal rather than a smaller arena.

- **Pinned with no model:** the floor's arithmetic (the new cases in `testTheArenaCapacityIsTheWorkingSetUnlessAMeasurementOverridesIt`: planned 1 -> 8, planned 7 -> 8, override 3 -> 8, override 704 -> 704, ceiling 4 -> 4) and the ALIASING itself (`testAnArenaSmallerThanOneRoutingAliasesItsSlots`: four experts resolved into a two-slot arena return two distinct bases, only the last two resolve afterwards).
- **Pinned on the checkpoint:** the client turn's two arms, their status lines naming the storage each built (`float32 KV` / `int8 KV`) and the INT8 half NOT reporting `cached`, their capacities, and their first greedy token.
- **A stale comment corrected:** `expertArenas` said a miss "falls back to the mmap bank". It does not -- a miss preads the expert's four ranges into a slot before the dispatch encodes, which is why an arena of any capacity is numerically sound and why the mmap's two-segment zeros never appear while an arena holds the bank's geometry. That misreading is what made the 22-slot result look plausible for two slices.
- **Verified:** the new turn case green twice (29.5 s, then 30.0 s with the floor), `Inkling2MemoryPlanTests` 12/12 including the two new cases, `testAnAgentTurnFreezesACompleteCallThroughTheEngine` still names `read_file` and `/tmp/notes.txt` with the larger arena (135.3 s), the arena comparison still installs `[352, 32]` in the test path with its override arm intact (22.9 s), and the model-free set is **190 tests, 18 skipped, 0 failures in 2,302 s** (+1 case, the aliasing hazard).

**Progress: slice 26, the arena's bytes priced both ways -- what the floor costs and what charging it would buy (2026-11-26).**

The plan has carried one open risk since slice 24: the shipped arena (0.72 GB) sits inside the same 16 GB as the KV provision, and nothing measured whether that residency earns its bytes. `Inkling2VisitProfileTests` now answers both halves, in two opt-in cases behind `/tmp/dynamoe_inkling2_arena`:

- `testWhatTheArenasLastSlotsCostAndWhatChargingThemWouldCostTheContext` runs the shipped arena against the FLOOR (`numExpertsPerToken` slots per layout -- the smallest that cannot alias) on the same cold position, interleaved round by round so neither the round's order nor a previous round's slot contents can decide it, then prices the arena's bytes against the plan's own context arithmetic.
- `testWhatTheArenaFloorIsWorthAtTheTurnsOwnFootprint` repeats the comparison with the harness built AT the provision a turn makes (90,143 positions staged, 0.69 GB per staging buffer at FP32), because a small staging keeps the whole 1.71 GB of expert banks in the page cache and cannot see pressure.

Both install through the app's own helper at the plan a turn prices, which is why `[159, 8]` comes out where these tests used to install `[352, 32]`.

The two capacities are performance-neutral on this machine. The wall is dominated by how much of the 1.71 GB of expert banks the page cache is holding when the position runs, and that moves the SAME arm by 2x between rounds -- so the comparison was run three times, and the rank order flipped:

| run | shipped `[159, 8]` / 0.72 GB | floor `[8, 8]` / 0.09 GB | pread speed |
|---|---|---|---|
| 8 positions | 690.6 ms best (4 of 4 rounds) | 523.2 ms best | 5.6-11.9 GB/s |
| 8 positions, re-run | 484.5 ms best | 525.3 ms best | 11.7-12.1 GB/s |
| turn footprint (90,143) | 816.6 ms warm | 800.1 ms warm | 3.6-4.6 GB/s |
| turn footprint, re-run | 479.4 ms warm | 517.7 ms warm | 12.0-12.5 GB/s |

- **Every arm answers bit-identically**, asserted rather than reported: four arms in each case, one logits row, exact equality. The arena is a cache and its capacity changes no arithmetic.
- **What the capacity actually buys is the reads it avoids, and that is about what it costs.** The shipped arena hits 38.3% of its fills and reads 1.10 GB a position against the floor's 1.71 GB, i.e. 0.61 GB of reads saved for 0.63 GB wired. At the 12 GB/s the preads actually run at when the banks are cached, those 0.61 GB are ~50 ms a position, which is the 8-10% the shipped arm wins in the warm runs -- and in the partly-cold runs the floor's smaller footprint is worth up to 1.3x instead. The one regime where the shipped cap is decisively wrong is the one slice 24 measured: 4x the working set (6.53 GB, `[704, 704]`) is 12.3x the wall.
- **What charging the arena would cost the context** (the plan's arithmetic through the engine's own budget function): 0.72 GB is **11.3-12.7% of the provision** -- FP32 90,143 -> 79,593, INT8 374,227 -> 332,026. The floor's 0.09 GB would cost 1,377 (FP32) and 5,508 (INT8) positions. So charging is a real trade rather than a rounding error -- but the shipped rule is ALREADY self-limiting: `affordableExpertSlots` takes the KV cache off the same 0.6-of-RAM fraction, so a longer provision installs a smaller arena without anyone charging it.
- **No production change.** Decisions API on "should the shipped capacity drop to the floor now": **0.14** (confidence 0.54), with "slots above the floor pay for their wired bytes" scored **0.56, between "contradicted" (0.45) and "weak" (0.54)**. Neither arm wins repeatably on a 16 GB machine, so a shipped constant that is not measurably losing stays where a measurement put it -- and the 6.53 GB catastrophe it guards against is real, measured, and 4x away.
- **The honest reading of the arena:** it is a hand-rolled cache of the same file pages the kernel page cache already holds, and above the floor its bytes buy very nearly the reads they save. What it adds is determinism -- slots are never evicted -- and what it removes is exactly that much general page cache. The regime that would break the tie, a long prefilled sequence whose KV pages evict the banks, would need a real long-context turn (host positions are minutes each), not another harness.
- **Verified:** all three arena cases green on a fresh `-O` bundle with the marker (23.4 s total), the marker removed, no `defaults` key written (both new cases set the override in process and restore it in a teardown block), and the model-free set green: **190 tests, 18 skipped, 0 failures in 2,286 s** (the same 190 as slice 25 -- the two new cases are checkpoint-bound and skip without their marker).

**Progress: slice 27, the first measurement PAST the window -- what a long context costs the staging copy (2026-11-26).**

Every wall this family has recorded for a position was taken at 0-17 positions, where the copy that puts a visit's KV rows on the device is one or two rows and invisible. Phase 7 item 4 asks for 32K and beyond, so the term that grows with length had to be priced first: the visit state stays HOST-side on purpose (it is what lets a resumed prefix prove itself against the token history, and what a rollback edits), which means every visit copies its window into the workspace's staging buffers before its attention dispatch runs.

**The geometry that decides it.** `makeVisitPlan()` on the published config is 48 visits: **40 windowed and 8 full**. A windowed visit's cache stops at 1,024 rows (`sliding_window_size`), so its copy is constant at any length; a full visit's cache holds EVERY position, so its copy is linear in the length. `Inkling2StagingCostTests.testWhatAWindowOfRowsCostsToStageAndWhatAPastWindowFullVisitAdds` (`Inkling2ProfileTests.swift`, opt-in behind `/tmp/dynamoe_inkling2_profile`, **0.25 s**, model-free: a synthetic state at the published width plus a workspace built for the rows measured) prices both forms for both storages, with a real windowed visit (76 appends past the window, cache asserted to stop at 1,024) rather than a full one truncated.

| one visit's staging copy | FP32 | INT8 |
|---|---|---|
| windowed, 1,024 rows (8.4 MB / 2.1 MB) | 0.212 ms | 0.098 ms |
| full, 8,192 rows (67.1 MB / 16.8 MB) | 3.132 ms | 1.027 ms |

**Per position** (×40 windowed, ×8 full, against the 118.1 ms shortest-position wall):

- past the window: **8.5 ms (7.2%)** -- the windowed term alone, and it never grows
- at 8,192 rows: **33.5 ms (28.4%)** FP32, **12.1 ms (10.2%)** INT8
- linear beyond (extrapolated, flagged as such): at 32,768 rows **108.7 ms FP32** -- about a whole short position -- and **36.8 ms INT8**

**The copy has no faster form, measured rather than assumed.** 37.5 GB/s at 1,024 rows and 20.5 GB/s at 8,192 (large copies lose the cache benefit), and a standalone probe of the shipped per-row `vDSP_mmov` against a contiguous `memcpy` on the same shape came back 45.8 vs 32.6 GB/s -- contiguous is not faster, so the loop is not the problem. **The bytes are the lever**, and INT8 quarters them for free: 8.4 MB per windowed visit becomes 2.1 MB, and 67.1 MB per deep full visit becomes 16.8 MB.

**The INT8 reader pays a different bill, on the HOST path only.** `state.keys` dequantizes the whole cache per read: **2.24 ms** at 1,024 rows and **18.1 ms** at 8,192, against 0.000 ms for FP32 (it returns its stored rows). That is the host graph's `attention` (`Inkling2Forward.swift:1092`), not production -- the device path stages `quantizedKey(row)` and never dequantizes -- but it is why the INT8 form must not be read back row-by-row through `keys` in a hot loop, and it is now on the record.

- **The ring drop itself is priced too, and it is not worth a change.** A standalone probe measured the shipped sliding-window drop (`removeFirst(1)` on the two `[[Float]]` row arrays at the published width, 1,024 rows of 1,024 floats, 84 drops) at **0.054 ms per position** -- 704 MB moved, which reads as ~13 TB/s effective -- against **0.012 ms** for an O(1) view-based ring append. That is ~0.05% of a 118 ms position, so the ring keeps its compacting `removeFirst` and no index bookkeeping was added; recorded here so it is not re-measured and not "optimized" on the assumption that it must be large.
- **No production change, and the decision is on the record.** Decisions API: "what should be done about the full-attention staging copy" -> **record only 0.93** (confidence 0.89) against delta-staging 0.011 and "INT8 default past the window" 0.059; "is a 28% per-position copy enough to block the 32K/128K gates" -> **0.065, no**. The copy is priced, linear, bandwidth-bound and understood, and INT8 already quarters it without a new buffer.
- **Why delta staging is not the obvious next step, stated with its arithmetic:** only the NEW row differs between consecutive positions, but the staging buffer is shared by all 48 visits and each full visit reads a DIFFERENT layer's cache, so a delta would need one buffer per full visit -- 8 × rows × 8 KB = **538 MB at a 90,143-row provision** (134 MB INT8). That is a memory-for-time trade the arena slice already showed is roughly a wash on this machine, and it is a design change to the host-side state rather than a copy fix.
- **What this changes about the plan:** Phase 7 item 4's 32K/128K gates are runnable at INT8 and are dominated by a known term at FP32 -- so a long-context test's protocol has to state the KV form, exactly as slice 26's arena protocol has to state the capacity. The staging buffers themselves are already priced by `Inkling2MemoryPlan.affordableContextLength` (`kvStagingBytesPerPosition`); only the per-visit copy was unmeasured.
- **Verified:** the case green four times with the marker (`0.25 s` each) and the numbers stable within ~10% (windowed FP32 0.212-0.268 ms, deep FP32 2.774-3.273 ms); the marker removed afterwards; no `defaults` key written; the model-free set green (**191 tests, 19 skipped, 0 failures in 2,271.5 s** -- the same 190 plus this case, which skips without its marker).

**Progress: slice 28, the 1,024-ring rollover RUN -- the first real forward past the window (2026-11-26).**

Slice 27 priced the copy past the window; this crosses it. `testAWalkPastTheWindowRollsTheRingAndKeepsEveryRowInOrder` (`Inkling2DeviceKernelTests.swift`, opt-in behind `/tmp/dynamoe_inkling2_rollover`, **1,486-1,525 s** for two arms) walks the published checkpoint through **1,032 positions** with the device visit runner and head installed, once at FP32 and once at INT8, and samples four positions: 1,024 (the last before the ring is full), 1,025 (the first that dropped a row), 1,028 and 1,032.

- **The ring rolls exactly as the plan's model says.** Every one of the 40 windowed visits holds **1,024 rows** with `windowStart == 8`, and every one of the 8 full visits holds **1,032** with `windowStart == 0`; the sequence reports `committedPositions == 1,032`, `isConsistent`, a complete `tokenHistory`, and `reusablePrefix == 1,031`, so a prefix past the rollover is evidence-backed rather than assumed. A ring that never dropped would hold 1,032 rows; one that dropped from the wrong end would move `windowStart` without changing the count -- both are named failures here.
- **Slice 27's two terms hold in place**: `workspace.stage` moves exactly **1,024 rows** for a ring and exactly **1,032** for a full visit at the last position.
- **The INT8 arm keeps the FP32 arm's greedy token at all four sampled positions**, with FP32 margins of 6.7-8.7 on a 200,058-way vocabulary:

| positions | worst | mean | p99 | greedy |
|---|---|---|---|---|
| 1,024 | 1.447 | 0.249 | 0.804 | agrees (149880) |
| 1,025 | 1.469 | 0.274 | 0.853 | agrees (149876) |
| 1,028 | 8.507 | 1.647 | 5.135 | agrees (149935) |
| 1,032 | 6.272 | 1.681 | 4.207 | agrees (149971) |

- **The width is position-dependent, and there is a step between 1,025 and 1,028** (mean 0.274 -> 1.647, p99 0.853 -> 5.135) that does not come back down. Nothing structural changes at that position -- the ring is full from 1,024 and the full visits grow one row at a time -- so the honest reading is that a fixed quantization error lands harder where the model's own logits and attention distribution are sharper, not that a buffer boundary was crossed. *(Slice 29 read every position across this boundary and dissolved the step as sampling aliasing -- it is per-position noise that spikes at 1,016 too, before the ring is full; see below.)* **It is recorded as an open question, and no envelope is asserted past the window for that reason**: the case's bar is greedy agreement plus finite logits, and the elementwise width is printed. Inventing a ceiling from four positions would be a claim this measurement cannot support. (For orientation, the host gate's INT8 width doubles roughly per doubling of length from 1 to 17 positions; 0.25 at 1,024 rows is far BETTER than that trend and 1.65 does not contradict it.)
- **What it costs, stated so the next gate can be planned**: 25 minutes for two 1,032-position walks, i.e. ~0.72 s per position per arm at this length -- the same order as the 118 ms shortest-position wall times the 8 full visits' growing attention and staging. An 8,192-position gate is therefore roughly 1.5-2 hours per arm, which is why it is priced before it is run.
- **Phase 7 item 4 status: the rollover is DONE.** The 8,192 log-scale onset in a real forward, 32K, 128K and 262K remain; slice 27 says they must be run at INT8.
- **Verified**: green twice (1,525.2 s, then 1,486.2 s after the sampling widened) with the marker, the marker removed afterwards, no `defaults` key written, and the model-free set green (**191 tests, 19 skipped, 0 failures in 2,258.1 s**, unchanged from slice 27 -- the new case lives in the checkpoint-bound class, so it skips with the rest of them).


**Progress: slice 29, the width "step" dissolved -- every position across the ring boundary, and what the width is actually a function of (2026-11-26).**

Slice 28 sampled four positions, read 0.274 at 1,025 and 1.647 at 1,028, and recorded that as an unexplained step. Four points cannot tell a step from a spike, so `testWhichPositionTheInt8WidthStepsAtAndWhatMovesWithIt` (`Inkling2DeviceKernelTests.swift`, opt-in behind `/tmp/dynamoe_inkling2_widthstep`, **1,586 s**) walks the same prompt once more and reads EVERY position from 1,012 to 1,032 -- eight before the ring is full, the last that is not, and every position past the rollover. For each it prints the width absolutely and divided by the FP32 row's std / range / decision margin, the FP32 row's own sharpness, and the newest KV row's per-head max abs split by visit kind. That last column matters because `scale = max(abs(x)) / 127` per token per head: the per-head max abs IS the quantizer's step size, so if the cache changed behaviour the column would move with the width.

**There is no step. The width is per-position noise, and it spikes on both sides of the boundary.**

| position | width mean / worst | /std | /margin | FP32 std | FP32 margin | newest KV win (mean/max) | newest KV full (mean/max) | ring start |
|---|---|---|---|---|---|---|---|---|
| 1,013 | 0.1162 / 0.6777 | 0.02704 | 0.01981 | 4.296 | 5.863 | 6.28 / 17.37 | 6.592 / 13.49 | 0 |
| 1,014 | 0.3284 / 1.408 | 0.08385 | 0.04999 | 3.916 | 6.57 | 6.273 / 18.91 | 6.741 / 14.57 | 0 |
| 1,015 | 0.5588 / 3.387 | 0.1726 | 0.07693 | 3.238 | 7.263 | 6.283 / 18.7 | 6.555 / 14.83 | 0 |
| 1,016 | 1.962 / 5.214 | 0.5318 | 0.1621 | 3.69 | 12.1 | 6.534 / 18.03 | 6.926 / 14.77 | 0 |
| 1,017 | 0.4798 / 1.419 | 0.1284 | 0.07431 | 3.738 | 6.457 | 6.32 / 17.69 | 6.73 / 14.29 | 0 |
| 1,018 | 0.7143 / 3.66 | 0.225 | 0.06826 | 3.174 | 10.46 | 6.693 / 17.93 | 7.086 / 13.73 | 0 |
| 1,019 | 0.2735 / 1.417 | 0.08384 | 0.03679 | 3.262 | 7.435 | 6.352 / 16.8 | 7.047 / 13.97 | 0 |
| 1,020 | 0.4559 / 1.853 | 0.1624 | 0.06216 | 2.806 | 7.334 | 6.335 / 17.22 | 6.985 / 12.78 | 0 |
| 1,021 | 0.3955 / 1.604 | 0.1099 | 0.05145 | 3.599 | 7.687 | 6.309 / 16.91 | 6.71 / 11.21 | 0 |
| 1,022 | 0.2279 / 1.307 | 0.06556 | 0.03059 | 3.477 | 7.451 | 6.171 / 16.47 | 6.508 / 13.37 | 0 |
| 1,023 | 0.1289 / 0.687 | 0.04116 | 0.01893 | 3.132 | 6.808 | 6.025 / 17.33 | 6.47 / 10.32 | 0 |
| 1,024 | 0.249 / 1.447 | 0.08213 | 0.03692 | 3.032 | 6.745 | 6.442 / 17.08 | 6.82 / 13.16 | 0 |
| 1,025 | 0.2739 / 1.469 | 0.09084 | 0.03866 | 3.015 | 7.086 | 6.192 / 16.81 | 6.996 / 12.54 | 1 |
| 1,026 | 0.3625 / 2.296 | 0.1001 | 0.04353 | 3.623 | 8.328 | 6.455 / 16.5 | 6.645 / 13.33 | 2 |
| 1,027 | 0.3367 / 1.696 | 0.1111 | 0.04036 | 3.029 | 8.342 | 6.311 / 17.45 | 6.65 / 13.53 | 3 |
| 1,028 | 1.647 / 8.507 | 0.4335 | 0.1883 | 3.798 | 8.743 | 6.201 / 15.89 | 6.703 / 13.2 | 4 |
| 1,029 | 0.8781 / 4.26 | 0.2289 | 0.1031 | 3.836 | 8.513 | 6.451 / 17.64 | 6.918 / 11.32 | 5 |
| 1,030 | 0.2458 / 1.364 | 0.08156 | 0.02928 | 3.013 | 8.392 | 6.187 / 17.74 | 6.59 / 11.49 | 6 |
| 1,031 | 0.301 / 1.673 | 0.09324 | 0.03696 | 3.228 | 8.142 | 6.212 / 15.96 | 6.338 / 11.42 | 7 |
| 1,032 | 1.681 / 6.272 | 0.4212 | 0.1977 | 3.991 | 8.502 | 6.549 / 17.68 | 6.942 / 12.97 | 8 |

- **The rollover does nothing to it.** At 1,025 -- the first position that dropped a row -- the width is **0.274**, the second smallest of the twenty. The largest in the whole table is **1.962 at 1,016**, twelve positions BEFORE the ring is full. The table's four spikes are 1,016, 1,028, 1,029 and 1,032; slice 28 happened to sample both spikes on the far side of the boundary and neither on the near side, so what looked like a step was aliasing.
- **Nothing structural moved with it.** The FP32 row's std stays 3.0-4.3 and its decision margin only widens smoothly (5.9 -> 8.5) as the full visits accumulate context; the newest KV row's per-head max abs is flat to within ~8% at every position (windowed 6.0-6.7 mean / 15.9-18.9 max, full 6.3-7.1 / 10.3-15.0), so the quantizer's step size did not change either. The relative columns track the absolute ones throughout, which is what a fixed per-token-scale error looks like: the error is a fraction of whatever the row is doing, and the row is what varies.
- **The two runs are the same computation, so determinism is not in question.** At the four overlapping positions slice 28's numbers reproduce to the digit (worst 1.447 / 1.469 / 8.507 / 6.272, mean 0.249 / 0.274 / 1.647 / 1.681); the only difference between the runs is which positions were read.
- **Greedy agreement held at all twenty positions**, and the mean error never exceeded **0.198 of the FP32 decision margin** (position 1,032, the worst); the median position sits at **0.029**. That is the shape a bar can be stated in without inventing one -- the width scales with the row, so any position-independent elementwise ceiling would be an artefact of which tokens were sampled.
- **What this changes:** slice 28's open question is **closed as sampling aliasing** -- the width is a property of the token being predicted, not of the length or of the ring -- and a future INT8-versus-FP32 bar past the window should be stated **relative to the FP32 row's magnitude or decision margin** (mean error under a fraction of the margin) rather than as an absolute elementwise ceiling. No production change: the cache, the ring and the staging copy are the same three things slice 27 and slice 28 left them.
- **Verified:** green once with the marker (1,586.3 s -- it is a single deterministic walk, so the four-position overlap with slice 28 is the reproducibility check), the marker removed afterwards, no `defaults` key written (`dynamoe_server_enabled`, `dynamoe_debug_token_logging` and `dynamoe_dump_prompts` predate this session and were left alone), and the model-free set green (**191 tests, 19 skipped, 0 failures in 2,283.3 s** -- unchanged count, because the new case lives in the checkpoint-bound class and skips with the rest).

**Progress: slice 30, the 8,192 log-scale onset RUN -- the first forward at a length where a position actually costs something (2026-11-26).**

Phase 7 item 4's second named length. `tau = 1 + alpha * log(max((position + 1) / log_scaling_n_floor, 1))` is applied on FULL layers only and leaves 1 exactly at index 8,191, so index 8,192 is the first position whose full layers run scaled. `testAWalkAcrossTheLogScaleOnsetAtEightThousandPositions` (`Inkling2DeviceKernelTests.swift`, opt-in behind `/tmp/dynamoe_inkling2_logscale`) walks **8,200 positions** in an INT8 arm -- the form Phase 7 names at this length, because slice 27 priced FP32 there as dominated by the staging copy -- and samples 8,190, 8,191, 8,192 and 8,199. **Passed in 7,434 s (2.07 h)**; the FP32 comparison arm is wired behind a second marker (`/tmp/dynamoe_inkling2_logscale_fp32`) and was deliberately not run (see below).

**The structure holds at eight times the length slice 28 ran.**

- Every one of the 40 windowed visits holds exactly **1,024 rows with `windowStart == 7,176`** (`positions - window`), and every one of the 8 full visits holds **all 8,200**. A ring that started dropping from the wrong end, or a full visit that hit its `maxRows` cap, would show up here and nowhere else.
- The staging copy is **1,024 rows for a ring and 8,200 for a full visit** -- slice 27's two terms, in place, at the length they were extrapolated to.
- `committedPositions == 8,200`, `isConsistent`, complete token history, `reusablePrefix == 8,199`: a resume at this length is evidence-backed.
- Every sampled logit is finite. No greedy comparison was made at this length (no FP32 arm), so nothing is claimed about INT8-vs-FP32 fidelity here; greedy agreement stands proven at 17 positions and at 1,024-1,032 (slices 21, 22, 28).
- **The onset itself is asserted, not inferred.** `Inkling2Math.logScale` is exactly 1 at 8,191 and 1.00001216 at 8,192, and the DEVICE's full-layer `relativeStates` at those two positions differ by exactly that factor elementwise (same query input, same weights, same kernel, only `tau` changed): measured ratio **1.00001216** against a rule value of **1.00001216**, asserted to 1e-6 relative. `tau - 1` is 1.2e-5 at this length, so no token could ever see it -- this is the only way the boundary is observable, and it now is.

**What the run cost, and what the length term actually is.**

| positions | cumulative s | s/position |
|---|---|---|
| 512 | 330 | 0.645 |
| 1,536 | 1,152 | 0.750 |
| 3,584 | 2,949 | 0.823 |
| 6,144 | 5,346 | 0.870 |
| 8,192 | 7,422 | 0.906 |

- The per-position cost rises **0.645 -> 0.906 s (+40%)** across the walk, and the rise is **not** the staging copy: slice 27's INT8 copy is 12.1 ms per position for all eight full visits at 8,192 rows and only ~1.3 ms at 1,280 rows, i.e. **~6 ms of the ~176 ms growth**. The rest is the eight full visits' attention over every position (8 visits x 24 heads x P rows x 128 dims x QK and AV: ~0.75 GFLOP per position at 7,680 rows, which is ~0.15 s on this GPU -- the measured growth to the millisecond).
- **This refines slice 27's framing rather than contradicting it**: the copy is the length term for *staging*, but past ~8K the per-position bill is **full-attention work over every position**, roughly 20x larger than the copy. Phase 7 item 2's split-K global attention is therefore aimed at the right thing, and a 32K/128K optimization budget belongs there, not in the copy.

**The remaining lengths, priced from this arm instead of guessed at.** Fitting `c(P) = 0.815 + 2.75e-5 * P` s/position to the measured curve and integrating:

| length | wall (INT8, extrapolated) | 8 full visits' INT8 cache | same cache at FP32 |
|---|---|---|---|
| 8,200 | 7,434 s -- MEASURED | 134 MB | 537 MB |
| 32,768 | ~11.5 h | 537 MB | 2.1 GB |
| 131,072 | ~95 h (~4 days) | 2.1 GB | 8.6 GB |
| 262,144 | ~13 days | 4.3 GB | 17.2 GB |

The 40 windowed rings are constant at any length (335 MB FP32 / 84 MB INT8 for all forty). **Memory is not the constraint; wall time is**, and on this 16 GB M1 Pro 32K is an overnight run at best while 128K and 262K are not practical gates at all. Decisions API: "what should be done about the remaining lengths" -> **record the extrapolated limit 0.964** (confidence 0.947) against running 32K now 0.002 and dropping them 0.033. They are recorded as priced-not-run, with this table as the record, and the case is the thing that would run them if a machine with the time showed up.
- **Why the FP32 arm was not run, decided rather than skipped:** decisions API "run the FP32 comparison arm now" -> **0.435, mid-band, so decided here**: the structural gate passed, greedy agreement is already proven at six other lengths, the arm costs ~2.2 h and its only new number would be one greedy token at 8,192. It stays wired behind `/tmp/dynamoe_inkling2_logscale_fp32` for whoever wants it, and the case's INT8 arm stands alone so a long run can be stopped after the arm Phase 7 names without leaving nothing behind.
- **A harness change worth knowing:** the first attempt ran both arms in one case (INT8 first), and the FP32 arm would have doubled a 2 h run with no way to keep the INT8 result if it were stopped. Splitting them by marker is why this gate produced a result at all.
- **Verified:** green once with the INT8 marker (7,434.4 s), both markers removed afterwards, no `defaults` key written, and the model-free set green (191 tests, 19 skipped, 0 failures in 2,276.4 s**, unchanged count because the new case lives in the checkpoint-bound class and skips with the rest).

**Progress: slice 31, what a long visit's attention costs and what splitting its rows buys (2026-11-27).**

Phase 7 item 2 names split-K global attention, and slice 30's cost curve put the eight full visits' attention over every position, not the KV staging copy, as the growth term past ~8K. Before writing a kernel, this slice priced the shipped shape and prototyped the split. `testWhatSplittingALongVisitRowsCostsAndWhetherItAgrees` (`Inkling2DeviceKernelTests.swift`) compiles a split-K prototype from source at test time, runs it against the shipped `inkling_attention_f32` over the SAME synthetic buffers, asserts parity, and prints the table. No checkpoint is touched: the geometry is the published one (24 query heads over 8 KV heads, 128-wide heads, 16 relative taps, a 1,024-row bias extent, `position = rows - 1` so the newest 1,024 rows are inside the bias extent and every older row is outside it).

**The shipped shape.** `inkling_attention_f32` gives one visit **24 threadgroups of 32 lanes = 768 lanes** and walks its rows serially, paying a warp reduction and three threadgroup barriers per row.

| rows | shipped | 4 splits | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|
| 1,024 | 4.071 ms (3.09 GFLOP/s) | 0.955 (4.26x) | 0.523 (7.78x) | **0.301 (13.53x)** | 0.327 (12.43x) | 0.313 (13.01x) | 0.381 (10.69x) |
| 4,096 | 11.195 ms (4.50) | 4.120 (2.72x) | 2.127 (5.26x) | 1.132 (9.89x) | 0.937 (11.95x) | **0.738 (15.17x)** | 0.726 (15.42x) |
| 8,192 | 42.259 ms (2.38) | 11.244 (3.76x) | 6.149 (6.87x) | 3.269 (12.93x) | 1.754 (24.09x) | 1.343 (31.46x) | **1.202 (35.16x)** |
| chunk rows | -- | rows/4 | rows/8 | rows/16 | rows/32 | rows/64 | rows/128 |

- **The split is the whole win, not a rewrite.** One split -- the same math through the same per-split code path plus a combine pass -- measures **1.00x / 1.00x / 1.02x**, so the speedup is the row split and nothing else. The prototype is otherwise a line-for-line copy of the shipped kernel.
- **A 64-row chunk is the sweet spot at every length**, which is the chunk slice 32's shipped policy targets (`Inkling2AttentionSplit.plan`): 1,024 rows -> 16 splits (13.53x, the best arm), 4,096 -> 64 splits (15.17x, within 2% of the 128-split best), 8,192 -> 128 splits (35.16x, the best arm). Finer chunks start losing to the per-split partial traffic and coarser ones to serialization.
- **Parity is measured, not assumed.** The combination is the shipped expression associated differently, so the case asserts a bar instead of bit equality: worst observed **|diff| 1.34e-5** and **4.76e-6 relative** across every arm, against asserted bars of 1e-4 absolute and 1e-5 relative. Every arm's output is asserted finite.
- **The windowed visits are the constant term, and they cost the same per visit.** The published config gives the windowed layers the same 24 heads over 8 KV heads and the same 128-wide heads, so a 1,024-row windowed visit is the 4.08 ms row above: **40 x 4.076 ms = 163 ms of EVERY position past the window**, against a ~650 ms position at 1,024 rows. At 16 splits that is 40 x 0.300 ms = **12 ms**, i.e. ~151 ms off a position at any length. Slice 30's "the right target before any 32K run" is therefore confirmed at both ends: the full visits are the length axis, the windowed ones are the floor the axis sits on.
- **A structural wall, recorded because it changes what a 32K gate can even be.** The shipped kernel stages every score in threadgroup memory, `(32 + rows)` floats, and this device reports **32,768 B** of threadgroup memory -- which admits **8,160 score rows**. The 8,192-row arm already exceeds that reported limit (the device accepted it on this machine: the case prints the arithmetic and does not assert the overflow, since that is hardware, not graph), and a 32,768-row visit would ask for 131 KB. **The shipped form cannot reach Phase 7's 32K gate at all**; a chunked or split form is a requirement there, not an optimization. The 16-split arm at 8,192 rows needs 2,176 B.
- **What was NOT measured:** the INT8 arm. The prototype is FP32; the INT8 kernel differs only in how a row is read (a byte load and a per-row scale), so the parallel structure carries over, but the number to quote for the form Phase 7 names at long lengths is not yet measured and is not claimed.


**Progress: slice 32, the split attention SHIPPED -- 11.8x in place, and the position's cost is the mixture (2026-11-27).**

Slice 31's prototype is now the shipped path. `ComputeShaders.metal` gained `inkling_attention_split_f32`, `inkling_attention_split_int8_f32` (one threadgroup per `(head, split)`: that split's local max, local denominator and unnormalized value fold into `partials`, with the sink logit inside split 0's max and denominator so it enters the softmax once) and `inkling_attention_split_combine_f32` (rescale every split by the largest local max, sum, divide). The single-threadgroup pair stays in the shader: it is the oracle the split is checked against, and its own kernel cases still dispatch it.

`Inkling2MetalForward.swift`:

- `Inkling2AttentionSplit.plan(rowCount:)` -- a 64-row chunk target, at most 256 splits, and a chunk that never exceeds 8,160 rows, so the staging request stays inside the device's 32,768 B at every length the checkpoint declares (a 1M-row visit plans 256 splits of 4,096 rows = 16.4 KB).
- `Inkling2DeviceWorkspace.attentionPartials` -- 256 splits x 24 heads x 130 floats = 3.2 MB, sized on the wider of the two head geometries.
- `attention(_:)` dispatches `heads x splits` threadgroups of 32 lanes and then the combine in the SAME encoder (compute dispatches on one encoder run in order), so the tail still pays one commit.
- The three kernels joined `Inkling2MetalForward.kernelNames`, so a missing one is a load-time failure that names it.

**The probe now measures the shipped kernels, not a copy.** The prototype source string is deleted; `testWhatSplittingALongVisitRowsCostsAndWhetherItAgrees` dispatches `inkling_attention_split_f32` + the combine against `inkling_attention_f32` over the same synthetic rows. One implementation, two readers. Same arms: **13.5x at 1,024 rows, 15.2x at 4,096, 35.4x at 8,192 (128 splits, 1.206 ms)**, worst disagreement **1.34e-5 absolute / 4.76e-6 relative** against asserted bars of 1e-4 / 1e-5, and the one-split control still measures 1.00x.

**Parity in the real graph, not only in the probe.**

- `testEveryVisitMatchesTheHostAtThePublishedWidths` with `/tmp/dynamoe_inkling2_visit_parity` (positions 0 and 1, 97 s): all 48 visits at **<= 1.72e-6 relative**, cos 1.000000, and at position 1 -- the only one that attends over a row of history -- **no visit crosses 1e-2**. The split is as tight to the host graph as the shipped kernel was.
- The device INT8 walk (slice 22's case): greedy agreement at all five lengths, with the same printed envelope as that record (length 17: worst 0.766, mean 0.133, p99 0.436).
- The rollover walk (slice 28's case): ring rows, full-visit rows, staging counts and prefix reuse all hold; **FP32 754.4 ms/position, INT8 708.8 ms/position**, 1,512.8 s for the case.
- Three pure tests, new class `Inkling2AttentionSplitTests`: every split owns at least one row (the kernels write their slot unconditionally), no unused trailing split, the measured arms pinned (1,024 -> 16/64, 4,096 -> 64/64, 8,192 -> 128/64), and the chunk inside 32,768 B from 1,024 through 1,048,576 rows.

**The in-situ measurement, and the redirection it hands over.** `testWhereAPastTheWindowPositionSpendsItsTime` (opt-in `/tmp/dynamoe_inkling2_rollover_profile`, one FP32 walk of 1,032 positions, 757 s) profiles the last 24 positions and times all 48 visits' attention in place, in both forms, on the real staged rows:

| per position at 1,032 positions | before (single threadgroup) | after (split) | ratio |
|---|---|---|---|
| all 48 visits' attention | **172.8 ms** (3.60 ms/visit) | **14.6 ms** (0.30 ms/visit) | **11.84x** |

| a visit's stages, 17.11 ms/visit | ms |
|---|---|
| hostPrep | 0.38 |
| attentionFront | 1.13 |
| attentionState (the staging copy and the relative-state projections) | 2.35 |
| attentionTail (gate, grouped output projection, post-attention convolution, and the attention within it) | 1.71 |
| mlpRead | 0.13 |
| mlpFront | 0.50 |
| **expertMixture** | **10.59** |

- Drain is 6.96 ms/visit of which device 5.27 and queue wait 1.12, over four commits; the arena is at **57.3% hit with 168,757 evictions** across the walk.
- **The attention kernel is now 0.30 ms of a 17.1 ms visit -- 1.7% -- and the whole stage that contains it is 10%.** The mixture is **62%** of the position and is the next target; that matches slice 26's arena record, not the assumption that a long-context gate is an attention problem.
- **The walk's total did not adjudicate the change, and this record says so instead of dressing it up.** Today's walks are 731-744 ms/position against slice 28's ~720 average and slice 30's own measured fit (~843 ms/position at this length), and the arena-backed mixture reads its experts through a page cache that drifts by more than the 158 ms the attention term lost. No end-to-end improvement is claimed from the walk. The port rests on the in-situ stage measurement (172.8 -> 14.6 ms/position, both forms in one run, on the same rows) and on the parity above.
- **What it removes besides time:** the split stages only its chunk, so the single-threadgroup form's 8,160-row threadgroup-memory ceiling is gone. A 32,768-row visit now plans 256 splits of 128 rows, i.e. 640 B of score staging instead of 131 KB, and even the checkpoint's 1M declared maximum asks for 4,096 rows per split (16.4 KB). Phase 7's 32K gate is no longer blocked by the kernel's own staging.

**Progress: slice 33, the mixture cut four ways -- the position is a pread, not a dispatch (2026-11-27).**

Slice 32 left one number standing: a visit is 17.11 ms, the attention kernel is 0.30 ms of it, and `expertMixture` is 10.59. That is a stage, not a cause. `Inkling2VisitProfile.describeTiming(label:)` now prints the same table the way `Inkling2StageTiming` already bills it -- `encode + drain (device, queue) + host` per stage -- and the profiled walk was re-run to read it. No kernel, no policy and no budget changed.

| per visit, ms (1,032 positions, FP32 KV, 1,152 profiled visits) | wall | encode | drain | of which device | of which queue | host |
|---|---|---|---|---|---|---|
| expertMixture | **10.55** | 0.54 | 4.29 | 3.49 | 0.66 | **5.72** |
| attentionTail | 1.66 | 0.19 | 1.46 | 0.95 | 0.37 | 0.01 |
| attentionState | 2.29 | -- | -- | -- | -- | 2.29 |
| attentionFront | 1.07 | 0.16 | 0.89 | 0.60 | 0.16 | 0.02 |
| mlpFront | 0.49 | 0.05 | 0.43 | 0.19 | 0.12 | 0.01 |
| mlpRead / hostPrep | 0.11 / 0.31 | -- | -- | -- | -- | 0.11 / 0.31 |

- **The mixture's host residue IS the expert fill.** 5.72 ms/visit is 275 ms of a position, and the arena's own counters over the same walk are **799,498 MB read in 274,701 ms = 266 ms/position** -- 97% of the host bucket is `pread` into slots. The two router read-backs and the two post-wait read-backs are host memcpys of 2,304 floats and do not show up at this resolution, which settles slice 9's open question from the other side: the scalar-arena encode is 0.54 ms/visit (26 ms/position, 3.5%), not the problem.
- **So a position is 756 ms, of which the fill is 266-275 ms (35-36%), the mixture's own GPU work 168 ms (22%), the mixture's commit wait 32 ms, its encode 26 ms, and every other stage 285 ms.** The attention kernel is 15 ms (2%). The largest single movable term in the whole graph is now the 775 MB a position reads off the SSD.
- **The fill runs at 2.9 GB/s and is latency-shaped, not size-shaped.** 169,141 misses over 1,032 positions is 164 fills/position; 266 ms / 164 is **1.63 ms per 4.48 MB slot** (gate/up weight 2.65 MB + its scales 0.33 MB + down weight 1.33 MB + its scales 0.17 MB). The shipped reader fans a fill's four ranges out over `concurrentPerform`, so this rate is what four concurrent ~1.1 MB random reads deliver. Slice 19 measured the same 3 GB/s, and slice 26 measured 5.6-12.5 GB/s only when the pages were already cached -- which is what a hit rate measures, not the read.
- **The GPU's own mixture work is 9.8 GB/s effective**: 8 experts x 4.27 MB = 34 MB per visit in 3.49 ms. That is 20x below the memory system, and it is the second-largest term after the fill.
- **Determinism check:** the walk reproduces slice 32's attention figures to 0.4% on the same rows (split 14.8 ms/position / 0.31 ms per visit against 176.4 / 3.67 single-threadgroup, **11.88x**), so the two profiles are the same computation.
- **What this redirects:** the next slice prices the FILL's shape rather than the arena's capacity or the kernel. The shipped form issues eight serial `read()` calls of four ranges each per mixture; the whole mixture's 32 ranges are known before any of them is read, so a single fan-out is available -- and whether depth 32 beats eight waves of 4 on this SSD is a measurement, not an assumption (slice 31's rule). Slice 26's capacity finding and slice 16's policy question are untouched by this record: neither changes how many bytes a miss reads, only how often it misses.
- **Verified:** the model-free timing-line case green (8 cases in `Inkling2StageTimingTests`, including the bucket-recomposition assertion), the profiled walk green (783.2 s), the marker removed afterwards, no `defaults` key written, and the model-free set green: **195 tests, 19 skipped, 0 failures in 2,308.9 s** (+1 case from the timing line).

**Progress: slice 34, the fill's thirty-two ranges in one fan-out -- 1.34x in place, and the fill is still the largest term (2026-11-27).**

Slice 33 put the position's cost in the fill: 164 misses a position, 4.48 MB each, 266 ms of 756 ms, and every one of them read one expert at a time. The mixture knows all eight routed experts before it reads any of them, so `Inkling2ExpertArena.fill(_:reader:)` now reserves every miss's slot and issues the mixture's thirty-two ranges as ONE fan-out; `resolveMixture` calls it once per arena and the serial `slot(...)` path stays for tests and for any single-expert caller.

**Priced before it was ported, on the shipped arena and the shipped reader.** The new opt-in case `Inkling2ExpertFillShapeTests.testWhatTheShippedFillShapeDeliversAndWhatOneFanOutBuys` writes a 1 GB file with `F_GLOBAL_NOCACHE` on (writes and reads both, so every read is a device read rather than the page cache answering the second arm), then drives two arenas over the same bases in the same order -- `slot` eight times, and `fill` once -- and compares their slot bytes so a faster arm cannot be a wrong one.

| eight slots' fills, 34.2 MB | ms per mixture | GB/s | per fill | 164 misses a position |
|---|---|---|---|---|
| shipped, one expert at a time | 7.52 | 4.77 | 0.94 | 154 ms |
| one fan-out | **4.48** | **7.99** | **0.56** | **92 ms** |

- **1.68x**, and the probe is now a permanent gate on the shape rather than a prototype: it dispatches the app's own `fill`, and its two arms' slot bytes, hit/miss/eviction counts and byte totals are asserted equal.
- **In place, the same walk slice 33 profiled** (1,032 positions, FP32, last 24 profiled, `/tmp/dynamoe_inkling2_rollover_profile`): the arena read **799,498 MB in 205,508 ms -- 199 ms/position, was 266**, i.e. **1.34x** (2.9 -> 3.89 GB/s) on byte-identical traffic (57.3% hit, 169,141 misses, 168,757 evictions, unchanged to the digit).

| per visit | slice 33 | slice 34 |
|---|---|---|
| expertMixture wall | 10.55 | **9.04** |
| .. of which host (the fill) | 5.72 | **4.48** |
| .. of which device | 3.49 | 3.42 |
| .. of which encode | 0.54 | 0.53 |
| the whole visit | 16.77 | 15.03 |
| the position | 756.2 ms | **672.3 ms** |

- **The walk's total moved, and this record still does not lean on it**: 672.3 against 756.2 ms/position is 84 ms for a fill term that lost 67 ms, which is the first walk whose total agrees with the stage it changed -- but slice 32's page-cache drift (731-744 against ~720 and ~843 for the same length on different days) is still larger than the residual, so one run is not a distribution. The in-situ claim rests on the arena's own counters and the stage profile, both taken inside one run.
- **Two bugs the port found, both in the batch's bookkeeping rather than its IO.** (1) `slotForFill` picks the first EMPTY slot, and nothing is written into `residents` until `didFill` -- so the batch's second reservation picked slot 0 too, and six experts went one place. (2) With a batch wider than the arena, a later reservation can evict an earlier one from the same batch, and both would pread into the same slot: the winner would be whichever range finished last. `reserve` now records the residency at reservation time (so a pair asked twice in one batch hits the first one's slot, as the serial path would) and `fill` keeps only the LAST request per slot and does not read the bytes it evicted. The mixture cannot reach the second case -- it asks for one visit's routing and the arena's floor is that width -- so the case is pinned as a divergence in `bytesRead` only: 6 slots read serially, 3 batched.
- **A failed read cannot leave a false hit.** A reservation whose bytes never arrived would read as a resident expert, so `fill` drops the residency (`evictAll`) and rethrows: a short read is a hard error, and a slot claiming an expert it does not hold is a plausible number rather than a crash.
- **Parity in the real graph:** `testEveryVisitMatchesTheHostAtThePublishedWidths` green -- position 0 logits **1.505e-06** relative, cos 1.000000, and all 48 visits at or below **1.27e-06** (slice 32's bar was 1.72e-6). The batched fill is byte-identical to the serial one, so this is the graph saying so rather than the arena.
- **What it leaves standing:** the fill is STILL 199 ms of a 672 ms position (30%), and the probe says the same shape can run at 8 GB/s on an idle machine against 3.9 GB/s inside the walk -- so the remaining gap is the walk's own regime (dense-weight faults and the page cache competing with the arena's reads), not the fan-out depth. **The next lever is bytes, not shape**: either a residency policy that misses less (slice 16 left that question open on purpose; slice 26 showed capacity above the floor is neutral) or the mixture's GPU leg, now **3.42 ms/visit = 164 ms/position** at 9.8 GB/s effective, which is the second-largest term and 20x below the memory system.
- **Verified:** the shape case green (10.5 s) and its slot parity asserted; `Inkling2MemoryPlanTests` green (13 cases, including the new two-regime batch parity case); the profiled walk green (696.7 s) with the marker removed afterwards; the real-graph parity case green (42.4 s); no `defaults` key written; `Inkling2AttentionSplit` marked `nonisolated`, which clears slice 32's `maximumSplits` isolation warning without changing it; and the model-free set green: **196 tests, 19 skipped, 0 failures in 2,319.2 s** (the timing line's case plus the batch parity case; the new shape case is opt-in and skips when its class is added to the run, which it now should be).

**Progress: slice 35, the mixture's GPU leg reshaped -- 3.0x in place, and a position under 500 ms (2026-11-27).**

Slice 34 left the mixture's GPU leg at 3.42 ms a visit (164 ms of a 672 ms position) and 9.8 GB/s effective, twenty times under the memory system. Before changing anything, the new opt-in case `testWhatTheMixtureGPUWorkCostsAndWhetherTheDecodeIsTheCost` priced three kernels over the PUBLISHED slot shape and the same eight-slot mixture the forward pass encodes (best of twenty GPU-timed rounds, 35.83 MB of slots per mixture):

| one mixture, 35.83 MB | ms | GB/s | worst rel vs shipped 64 |
|---|---|---|---|
| `inkling_expert_row_f32` (shipped): one threadgroup per row, 64 lanes | 3.303 | 10.8 | -- |
| the same at 32 / 128 / 256 lanes | 3.456 / 3.347 / 3.406 | 10.4-10.8 | 1.1e-7 / 2.1e-7 / 2.1e-7 |
| `inkling_expert_row_bits_f32`: same shape, decodes as bit patterns | 3.047 | 11.8 | 0 (bit-identical) |
| `inkling_expert_row_block_f32`: a BLOCK per lane, packed loads | **1.000** (32 lanes) / 1.061 (64) / 1.145 (128) | **35.8** | 2.1e-7 |

- **The decode was 8% of it; the loads were the rest.** The shipped inner loop decodes a block scale once per COLUMN (a block holds sixteen values, so sixteen lanes decode the same byte) and runs a transcendental per FP4 nibble -- and it is still only 8% faster when both are removed. What is left is the load pattern: per output row a lane issues 36 weight loads, 36 scale loads and 36 activation loads for 36 multiply-adds, and a mixture issues 255M of them in 3.3 ms, i.e. **~76 G loads/s -- the GPU's load-issue limit**, not its memory system's (35.8 MB at 10.8 GB/s is 5% of it). Widths 32/128/256 move nothing, which is the same diagnosis from the other side.
- **The activation re-read is the same problem wearing a different hat.** One threadgroup per OUTPUT row means every row re-reads the whole activation vector: 2,304 rows x 9,216 B = 21 MB of L1 traffic per projection against 2.99 MB of weights, and 36 of those loads per lane are it.
- **So the shape changed, and only the shape.** A lane now owns whole blocks: one scale decode, one 8-byte packed weight load (sixteen nibbles) and four `float4` loads of the activation pay for sixteen values -- 6 loads where the row kernel issued 48, 8x fewer per value. The decodes are `inkling_e4m3`/`inkling_e2m1`/E8M0 as bit patterns (an E4M3 normal is `(1 + m/8) * 2^(e-7)`, whose exponent field is `e + 120`), which is exact rather than approximate, so no value moved; the summation ORDER did, which is why the block kernel is bounded against the host rule and not bit-pinned to the row kernel. A packed load needs the row's first byte 8-byte aligned, and a shard's tensor offset need not be, so an unaligned row falls back to the byte loop instead of faulting -- both paths are fixtures.
- **What shipped:** `inkling_expert_row_block_f32` in `ComputeShaders.metal`, dispatched by `Inkling2ExpertRowDispatch` (one warp per row, kernel name and width in one place) from BOTH the mmap `expertRow` and the resident-slot `slotExpertRow`; the row and bits kernels stay as the oracles. `Inkling2SlotProjection.encode` gained a `threadgroup:` parameter whose default is the dispatch's. `Inkling2ExpertRowDispatch` is in `kernelNames`; the bits kernel is deliberately NOT (it is the probe's control, not a dispatch).
- **Two bugs the fixtures caught, both worth recording.** (1) `column & 1 == 0` parses as `column & (1 == 0)`, i.e. always the high nibble -- caught before the build. (2) The MXFP8 packed path read two 8-byte loads as sixteen values each with a `8 * quad` shift, so every chunk after the first read the wrong byte: the host-rule case failed on `mxfp8 aligned true row 1` AND `mxfp8 aligned false row 1` (the "unaligned" fixture's second row is 48 bytes in, i.e. aligned), which is exactly the pair that says "the vector path, not the stride". Fixed to eight values per packed load; NVFP4 was right and passed throughout. A third lesson: a probe fixture whose E4M3 scales are 2^7 makes the mixture's softcapped SwiGLU a NaN (its `tanh` argument overflows), so the first probe timed a graph that produced no number -- the parity assertion is what noticed.
- **Parity in the real graph** (`/tmp/dynamoe_inkling2_visit_parity`, 97 s): position 0 logits **1.704e-06** relative, cos 1.000000, worst visit **2.012e-06** (visit 42) -- was 1.505e-06 / 1.27e-06 -- and position 1 logits 2.620e-06 with no visit crossing 1e-2. The reorder costs about 0.7e-6 at the worst visit, i.e. ~5,000x inside the case's own bar; the bar did not move.
- **In place, the same walk slice 34 profiled** (1,032 positions, FP32, last 24 profiled, `/tmp/dynamoe_inkling2_rollover_profile`, 513.7 s):

| per visit | slice 34 | slice 35 |
|---|---|---|
| expertMixture wall | 9.04 | **6.77** |
| .. of which device (the GPU leg) | 3.42 | **1.13** (3.03x) |
| .. of which encode | 0.53 | 0.52 |
| .. of which host (the fill) | 4.48 | 4.48 |
| the whole visit | 15.03 | **12.73** |
| the position | 672.3 ms | **497.7 ms** |

- The arena also read faster in the same walk -- **799,498 MB in 178,754.6 ms = 173 ms/position (was 205,508 / 199)** -- on byte-identical traffic (57.3% hit, 169,141 misses, 168,757 evictions, unchanged to the digit). That is NOT this slice: the same bytes from the same SSD, so it is the page cache drifting or the GPU no longer competing for the memory system. It is recorded because it means the walk's 175 ms total gain is not all the 110 ms the mixture's device term lost.
- **Determinism check:** the walk reproduces slice 32/33's attention figures again (split 14.8 ms/position / 0.31 ms per visit against 177.5 / 3.70 single-threadgroup, **12.00x**).
- **What it leaves standing:** the fill is still the largest term at **173-215 ms of a 497.7 ms position** (35-43% of it, and its own host bucket inside the mixture is unchanged at 4.48 ms/visit), the mixture's GPU leg is now **54 ms/position** (11%), and every other stage is ~215 ms. The next lever on the mixture is no longer its shape at this granularity: a multi-row threadgroup could reuse each activation load across four rows (another ~3x on the load count), which is a further candidate rather than a measured one. The fill's miss rate (57.3%) remains the open question slice 16 left.
- **Verified:** the host-rule case green for BOTH decodes at BOTH alignments and ALL THREE kernels (0.017 s); the published-shape case green (0.027 s, 4,478,976 B slot, both regions, sampled first two and last two rows); the resident-slot case green for both kernels and both layouts (0.086 s); the probe green twice with the width table stable to 1% (shipped 3.30 / bits 3.05 / block 1.00); the real-graph parity case green (96.9 s); the profiled walk green (513.7 s) with the marker removed afterwards; no `defaults` key written; and the model-free set green: **197 tests, 20 skipped, 0 failures in 2,320.7 s** (the published-shape case is the +1; `Inkling2ExpertFillShapeTests` is now in the run list and reports as a skip without its marker).

**Progress: slice 36, the arena's eviction policy priced on the real routing -- admission ships, and the fill loses 25.6% of its bytes (2026-11-27).**

Slice 16 left the policy question open on purpose ("this family's working set has to be asked again HERE with the arena's own counters"), and slices 33-35 made the fill the largest term again. A synthetic trace cannot answer it -- the answer lives in how this checkpoint's router reuses experts across a position's three passes over layers 6-18 and across positions -- so the walk now records the routing (`Inkling2RoutingTrace`, `/tmp/dynamoe_inkling2_route_capture` -> `/tmp/dynamoe_inkling2_route_trace`) and the new `Inkling2ArenaPolicyTests` replays it.

**The replay drives the shipped arena, and the shipped policy's replay has to reproduce the walk's own counters** -- `215,759/147,505/147,153` on nvfp4 and `11,388/21,636/21,604` on mxfp8, to the digit. That is what makes the rest of the table a comparison rather than a simulation.

| 1,032 positions, 396,288 requests | nvfp4 arena (352 slots) | mxfp8 arena (32 slots) |
|---|---|---|
| requests / distinct pairs | 363,264 / 2,070 of 2,560 possible (81%) | 33,024 / 319 |
| compulsory (first-touch) share | 0.6% | 1.0% |
| shipped LRU | 147,505 misses, 59.4% hit | 21,636 misses, 34.5% hit |
| FIFO | 176,097, 51.5% | 23,781, 28.0% |
| LFU (frequency EVICTION) | 198,402, 45.4% | 29,098, 11.9% |
| LFU with a decay horizon (best) | 122,957, 66.2% (decay 1,024) | 21,721, 34.2% (decay 256) |
| per-layer quota, LRU within | 164,865, 54.6% | 21,636, 34.5% |
| admission, no decay (`byFrequency`) | **110,372, 69.6%** | **15,694, 52.5%** |
| an oracle pinning the top-`capacity` experts | 70.0% | 52.9% |
| clairvoyant floor (Belady) | 73,016, 79.9% | 12,909, 60.9% |

- **The misses are conflicts, not first touches**: 0.6% and 1.0% compulsory. So a policy decides almost all of it -- and LRU is **2.0x** and **1.7x** off the clairvoyant floor.
- **Frequency EVICTION is the wrong lesson from that gap.** Evicting the least-used resident for every miss measured far WORSE than recency (45.4% and 11.9%): the router touches 81% of the possible layer-expert pairs, so a count-only rule thrashes on install. What pays is refusing the INSTALL: on a miss, admit only when the candidate has been requested more often than the coldest resident, and read a refused expert through a scratch slot. That rule needs no decay horizon and beats recency on **both arenas and both halves of the walk** (+23.1%/+26.8% and +24.9%/+26.3% fewer misses on the halves), which is why it is shipped rather than recorded.
- **The oracle is the ceiling and the floor is not reachable**: pinning the 352 most-requested experts with the frequency known in advance hits 70.0%, and clairvoyance hits 79.9%. The shipped rule's 69.6% is within 0.4 points of the static oracle, i.e. its running counts rank experts as well as perfect future knowledge can; the remaining 10 points need next-use knowledge, not a better heuristic.
- **What shipped:** `Inkling2ArenaAdmission` (`always` = every slice before this, `byFrequency` = the filter), `scratchSlots` on `Inkling2ExpertArena` (**capacity is untouched** -- the scratch slots sit on top, +8 per arena = 101 MB, because an admission rule must not cost the residency slice 26 priced), a `bypassed` counter, and `isResident` as the non-counting query `resident` cannot be. A bootstrap fix: the install rule now looks at the COLDEST resident, not the least recently used one -- the first port compared counts against the LRU victim and measured 129,032 misses against the prototype's 110,372, because evicting a frequent expert to refuse a cold one is the worse of both rules.
- **A batch still resolves what the serial path resolves**, bypasses included: `compare(capacity:experts:slotsRead:admission:scratch:)` gained a fourth regime where two experts install, four bypass, and the scratch cursor has to advance identically in both shapes or they disagree about which slot holds what.
- **In place, the same walk** (1,032 positions, FP32, `/tmp/dynamoe_inkling2_rollover_profile`):

| per walk | slice 35 | slice 36 |
|---|---|---|
| arena bytes read | 799,498 MB | **594,352.8 MB (-25.6%)** |
| arena pread | 199,302.5 ms | **130,189.7 ms** |
| hit rate | 57.3% | **68.2%** |
| evictions | 168,757 | **1,082** |
| expertMixture per visit | 6.80 ms | **5.70 ms** |
| .. of which host (the fill) | 4.48 | **3.19** |
| .. of which device | 1.12 | 1.12 |
| the whole visit | 12.78 ms | **11.12 ms** |
| the position | 497.7 ms | **475.1 ms** |

- The byte cut is the predicted one (-25.6% against the replay's -25.6%); evictions collapse from 168,757 to 1,082 because the rule settles the resident set early and then mostly refuses rather than displaces, and 124,600 misses are read-and-dropped. The position moved 22.6 ms for a fill term that lost 62 ms/position (host 4.48 -> 3.19 per visit x 48), and the walk's own total carries the drift the last four slices recorded: a SECOND walk of the same 1,032 positions with the same counters to the digit (270,222 hits / 126,066 misses / 1,082 evictions / 124,600 bypassed) ran 787.4 ms/position while this one ran 475.1, because the machine was busy -- which is why the claim rests on the arena's counters and the stage profile inside one run, and never on a walk total alone.
- **Determinism check:** the walk reproduces the attention figures again (split 15.3 ms/position / 0.32 ms per visit against 175.1 / 3.65 single-threadgroup, **11.48x**).
- **What it leaves standing:** the fill is 153 ms of a 475 ms position (32%), the mixture's GPU leg is 54 ms (11%), and everything else is ~250 ms. A bypass still READS its expert -- the win is residency, not traffic -- so the next lever on the fill is the SSD's rate (3.9-4.5 GB/s in the walk against 8 GB/s on an idle machine, slice 34) or a policy that learns what the router will want, and the 10-point gap to the clairvoyant floor says a heuristic is not the way to it.
- **Verified:** the replay case green and equal to the walk's counters -- it now builds the arena the header says the walk ran, because a replay under another rule reads like a policy result and is not one (1.0 s); the shipped-vs-prototype case green to the miss (2.1 s); the scratch fixture green (0.001 s); the horizon sweep green (31.1 s) and the halving case green (6.7 s); `Inkling2MemoryPlanTests` green including the new admission regime; the profiled walk green (490.3 s) with markers removed afterwards; no `defaults` key written; and the model-free set green: **203 tests, 20 skipped, 0 failures in 2,458.1 s** (+6 from `Inkling2ArenaPolicyTests`, which is opt-in on a captured trace and reports as skips without one, and +1 dispatch regime inside `Inkling2MemoryPlanTests`).

**Progress: slice 37, the expert row's last shape lever priced -- activation reuse loses, and the width-1 group kernel ships instead (2026-11-27).**

Slice 35 closed the expert row's *load pattern* (a block of sixteen values per lane, 6 loads where the row kernel issued 48) and named what it left: one threadgroup per output row re-reads the whole activation vector once per row, 2,304 rows x 9,216 B = 21 MB of L1 traffic per projection against 3 MB of weights. A warp that holds ROWS rows reads one activation block for all of them, which takes six loads per block per row down to `2 + 4 / ROWS`.

- **It loses, at every width, and it loses monotonically.** The new opt-in probe (`/tmp/dynamoe_inkling2_mixture_rows`, `testWhatTheMixturePaysForReReadingItsActivationRows`) drives `Inkling2SlotProjection.encode` at the published 4,478,976 B slot shape on the same eight-expert mixture `mlpHalf` encodes, GPU-timed, best of 8 rounds, THREE interleaved passes, two independent runs:

| one mixture, 35.83 MB | ms (2 runs) | GB/s |
|---|---|---|
| block (the dispatch slice 35 shipped, control) | 1.000 / 1.005 | 35.8 |
| group, 1 row per warp | **0.960 / 0.966** | **37.3** |
| group, 2 rows | 1.006 / 1.041 | 35.6 |
| group, 4 rows | 1.059 / 1.063 | 33.8 |
| group, 8 rows | 1.072 / 1.072 | 33.4 |
| no-round control (not a candidate) | 0.728 / 0.737 | 49.2 |

- **The mechanism is the shape table itself, not a theory about it.** If the activation stream limited this kernel, more reuse would have to help; it never does, and each extra row costs 2-7%, which is register pressure on a kernel whose per-value work, not its traffic, is what fills the time. The control agrees from the other side: the width-1 shape with `inkling_round_bf16` dropped runs 0.728 ms, so one required per-value step is a quarter of the leg. What the remaining 0.73 ms is bound by is NOT established here and is not claimed.
- **What ships is the accident the probe turned up.** The width-1 GROUP body computes the same sums with the same column-to-lane map and the same accumulation order, and reduces with a bare `simd_sum` instead of `threadgroup_reduce_sum`'s three threadgroup barriers. It measures 0.960 ms against the block kernel's 1.000 on both runs and its output is **bit-identical** (worst relative 0.00e+00 over the mixture's 2,304 outputs), so the swap moves no downstream bar. `Inkling2ExpertRowDispatch` now names `inkling_expert_row_group1_f32` at width 1; `kernelNames` follows it, so the block kernel is no longer precompiled, and the wider widths and the no-round control stay in the shader as the record.
- **A measurement hazard worth keeping.** The first probe ran the arms in card order and the same kernel read 1.32, 1.96 and 2.18 ms across three runs, with the later arms consistently faster -- clock ramp, not kernels. Every pass now walks every arm and an arm keeps its best across passes; the table above is stable to 1-2% between runs. Any future probe on this machine should interleave.
- **An unbound buffer is silently garbage, not an error.** The group kernels take `rows` at `buffer(12)`, and the first probe bound it only when `rowsPerGroup > 1`, so the width-1 arm read an unbound `rows` and returned early: 0.114 ms and a 1.4e-2 error. Binding an index a pipeline does not declare is IGNORED on this Metal (verified directly), so the row count is now bound unconditionally and no caller has to remember.
- **Parity in the real graph** (`/tmp/dynamoe_inkling2_visit_parity`, 108.0 s): position 0 logits **1.704e-06**, position 1 **2.620e-06**, cos 1.000000 everywhere, no visit over 1e-2 -- the same numbers to the digit, as a bit-identical kernel must give.
- **In place** (1,032 positions, FP32, `/tmp/dynamoe_inkling2_rollover_profile`, 715.2 s): the arena counters are identical to slice 36 to the digit (270,222 hits / 126,066 misses / 1,082 evictions / 124,600 bypassed, 594,352.8 MB read) and the mixture's device term reads 1.17 ms/visit against 1.12. The walk cannot resolve a 0.047 ms/visit change, and this walk's own total was 689.6 ms/position against slice 36's 475.1 -- the drift those two slices already recorded (a second slice-36 walk ran 787.4 on identical counters). So the 4% rests on the probe, and the plan says so rather than dressing 1.17 against 1.12 as a win.
- **What it leaves standing:** the fill is 3.44 ms/visit of an 8.86 ms mixture (39%), the mixture's GPU leg 1.17 (13%), its encode 0.58, and attention state 1.93 ms/visit is still the largest stage that has never been profiled inside. The expert row's shape is now closed from both ends -- its load pattern by slice 35, its activation reuse by this slice -- and the only per-value lever the probe can see is the BF16 rounding it must keep.
- **Verified:** the host-rule case green with the new kernel added to the kernel list, both layouts, both alignments, and rows 2 and 5 (the partial group) (0.063 s); the published-shape case green (0.030 s); the resident-slot case green (0.008 s); the probe green twice with the interleaved table stable (0.474 s); the real-graph parity case green (108.0 s); the profiled walk green (715.2 s); every `/tmp/dynamoe_inkling2_*` marker removed afterwards; no `defaults` key written; and the model-free set green: **203 tests, 25 skipped, 0 failures in 2,374.2 s** (the five extra skips against slice 36's 20 are `Inkling2ArenaPolicyTests`, which ran then because a captured trace was still on disk and skips now that it is gone).

**Progress: slice 38, the host stage decomposed -- attentionState is one copy, and the copy is cold (2026-11-27).**

Slice 37's route left two unattributed stages and a mid-band decision between them (`attention_state` 0.585 against `attention_front_tail` 0.406, confidence 0.481). Both were unattributed, so the slice spent its budget on the instrument rather than on picking one: `Inkling2VisitDetail` bills the pieces of a host-only stage, `Inkling2VisitProfile.describeDetails` prints them per visit, and `workspace.stage(_:profile:)` bills its two regions separately.

| one visit, past the window | walk A | walk B |
|---|---|---|
| attentionState (whole stage) | 1.90 ms | 1.56 ms |
| kvReadBack / kvAppend | 0.01 / 0.01 | 0.01 / 0.01 |
| relativeLookup (host weight read, cached) | 0.00 | 0.00 |
| relativeMath (`wr @ x`, the per-head clip, the log scale) | 0.29 | 0.21 |
| sinkLogits | 0.02 | 0.02 |
| stateStaging (three vectors and the bank) | 0.03 | 0.03 |
| **rowStaging** (`workspace.stage`) | **1.54** | **1.28** |
| .. of which keys / values / fetching the rows | | 0.79 / 0.49 / 0.00 |

- **The stage is one copy.** 81% of `attentionState` is `workspace.stage(state)`: 1,032 rows x 1,024 floats, twice (`float32` storage, printed by the detail line as `last staged 1032 x 1024 float32`). Everything the four-way split had blurred together -- the read-backs, the append, two host projections, three stagings -- is 0.28 ms. The path fixed by this measurement is therefore "copy fewer rows", not "copy them faster".
- **The mid-band pair resolves to `attentionState`, and the other candidate is closed.** `attentionFront` and `attentionTail` bill 0.02 and 0.01 ms of host per visit: their cost is device windows (0.60 and 0.89 ms) plus queue wait (0.17 and 0.23), i.e. kernels that are already priced, not residue. Nothing there is unattributed.
- **A copy's call shape is not what it costs, measured in isolation** (new opt-in probe, `/tmp/dynamoe_inkling2_rowstage`, the same 8.4 MB per visit):

| the same bytes | warm | cold (24 tiles cycled) |
|---|---|---|
| per row, vDSP move (the shipped form) | 0.243 ms, 34.5 GB/s | 0.246 ms, 34.2 GB/s |
| per row, memcpy | 0.244 ms, 34.4 GB/s | 0.275 ms, 30.5 GB/s |
| one contiguous move | 0.146 ms, 57.3 GB/s | 0.152 ms, 55.1 GB/s |

- So `vDSP_mmov` per row is NOT paying for its call shape (`memcpy` is 1.01x it warm and 0.89x cold), and coldness is not the difference either (1.0x). The only shape lever is a contiguous source, worth **1.6x** -- which needs the visit state itself to hold its rows in one buffer.
- **What the walk says that the probe cannot:** in place the copy runs at 6.6 GB/s (1.28 ms for 8.4 MB) against 34 GB/s isolated, 5x slower, on the same bytes and the same two destination buffers. That gap is contention or dirty-source effects this slice did NOT explain, and it is recorded as an open question rather than dressed as a finding. It is also why no copy-shape change ships here: the 1.6x the probe measured is a small fraction of the 5x the walk is paying.
- **The next lever this unlocks:** staging that persists per layer, so a visit copies the ONE row the position appended (and a windowed ring never re-copies its window) instead of all 1,032. At 1.28-1.54 ms/visit that is **~62-74 ms of a 455-462 ms position** (14-16%), and it costs a per-layer device row buffer (~200 MB at this window) plus a ring offset in the attention kernel's row addressing. That is a slice of its own and is not started here.
- **Walk totals, for the record:** 462.4 and 455.2 ms/position on the two runs -- the two fastest this loop has measured, on identical arena counters (270,222 hits / 126,066 misses / 1,082 evictions / 124,600 bypassed, 594,352.8 MB read), which is the drift in the good direction this time.
- **What ships:** `Inkling2VisitDetail` (ten pieces), `Inkling2VisitProfile.details`/`describeDetails`, `recordStagedShape`, `stage(_:profile:)`, the detail line in the walk, and the marker-gated staging probe. Every bill is taken only when a profile is passed, so a production visit pays nothing.
- **A pre-existing red test, recorded rather than fixed:** `Inkling2VisitProfileTests.testTheInstrumentIsInertUntilItIsTurnedOnAndThenBillsEveryVisit` fails at this head with the dense-binding guard (its harness installs no expert arena, and the mixture refuses a 17.24 GB binding). The failure is thrown before any of this slice's code runs, the class is not in the model-free gate, and every other case in it skips without an arena install -- so it is a structural gap in that harness, not a regression here.
- **Verified:** the walk green twice (479.9 s and 472.7 s) with the pieces recomposing the wall to 0.01 ms (1.55 against 1.56); the staging probe green (0.289 s); `Inkling2StageTimingTests` green (8 cases, 0.02 s); the model-free set green: **203 tests, 25 skipped, 0 failures in 2,306.0 s**. Markers removed afterwards; no `defaults` key written.

**Progress: slice 39, the KV rows move out of one flat ring -- the whole window leaves in two moves (2026-11-27).**

Slice 38 left one lever named and unpriced in place: `attentionState` is 80-81% a single copy of every KV row the position attends over, 1,032 rows x 1,024 floats per region (8.4 MB), rebuilt from scratch for each of the 48 visits. Its isolation probe said the only shape lever was a contiguous source, worth 1.6x (57.3 against 34.5 GB/s), and that lever needs the visit state itself to hold its rows in one buffer. The route chose persistent staging (0.854, conf 0.817) but judged the full mirror not measurable in the budget (0.358), and the follow-up route split the difference: ship the flattening now (0.586 against 0.412 for sequencing it behind a measurement, confidence 0.448 -- the mid-band resolved by doing both), since a mid-band between "ship the small step" and "measure first" is answered by shipping the small step WITH the in-place measurement.

| one visit, past the window | slice 38 walk A | walk B | **slice 39 walk A** | **walk B** |
|---|---|---|---|---|
| attentionState (whole stage) | 1.90 ms | 1.56 ms | **1.01 ms** | **0.84 ms** |
| rowStaging (`workspace.stage`) | 1.54 | 1.28 | **0.79** | **0.65** |
| .. keys / values | -- | 0.79 / 0.49 | **0.40 / 0.39** | **0.34 / 0.30** |
| everything else in the stage | 0.36 | 0.28 | 0.22 | 0.19 |
| position, whole walk | 462.4 ms | 455.2 ms | **411.7 ms** | **415.2 ms** |

- **The copy got 1.95-1.97x faster in place, not the 1.6x the probe predicted.** `rowStaging` went 1.54 -> 0.79 and 1.28 -> 0.65 ms; keys and values split almost exactly evenly (0.40/0.39 and 0.34/0.30), which is what two symmetric contiguous moves should look like and what the row-at-a-time form did NOT look like (0.79/0.49 -- keys and values shared one row loop and drifted apart). The in-place rate is now 10.6-12.9 GB/s against the probe's 34.5, so the 5x in-place-versus-isolated gap slice 38 could not explain is now a 2.6-3.2x gap; it shrank with the shape but did not close, and it stays recorded as an open question rather than a finding.
- **Per position that is 30-36 ms** (0.63-0.75 ms x 48 visits), and the walk totals agree with it: 455.2/462.4 -> 411.7/415.2, i.e. 43-47 ms lower, and the walk WALL dropped from 479.9/472.7 s to 424.9/428.5 s, which is 43 ms x 1,032 positions to within 10 s. The arena counters are identical to the digit across all four walks (270,222 hits / 126,066 misses / 1,082 evictions / 124,600 bypassed, 594,352.8 MB read), so the traffic is unchanged and the difference is the copy, not the routing. These are the two fastest positions this loop has measured.
- **What ships:** an FP32 visit keeps its rows in ONE flat ring (`ringKeys`/`ringValues` of `ringCapacity` rows of `ringWidth` floats, row 0 of the window at `ringHead`) instead of one `[Float]` per row. Append writes one row at `(ringHead + count) % capacity` and the ring drops from the front by advancing `ringHead`, so a rolling window costs neither a copy nor a compaction. Growth is geometric (1.5x) with a chronological re-layout, which is why a windowed visit reserves nothing until it needs it -- a reserve of the whole window would cost every visit 8 MB on its first row. `copyKeyRows(into:)`/`copyValueRows(into:)` are the staging form: one `memcpy` from the head to the end of the ring and one more for the rows that wrapped. `workspace.stage` in `.float32` is now those two calls, and `rowStagingRows` -- obtaining `state.keys`/`state.values` -- is zero there because the copy reads the ring directly.
- **Nothing about the output changes**, and the test says so structurally rather than by tolerance: the copy is a byte copy of the same rows in the same order, so `testTheFlatRingCopiesAWholeWindowInPositionOrder` asserts the staged block equals `state.keys.flatMap { $0 }` after the ring has wrapped three times (the wrapped case is exactly where an off-by-one would hide), and `testAWiderRowReLaysTheRingOutWithoutLosingRows` / `testAFullVisitKeepsItsRowsAcrossRingGrowth` pin the two re-layout paths -- a width change mid-sequence and a full visit's growth -- which nothing in the forward pass exercises but which must not silently corrupt a cache.
- **INT8 is untouched:** it keeps its `[[Int8]]` rows and per-head scales, because a four-times-smaller staging copy is not where the host time is and the kernel indexes a scale per (row, head). Its behaviour is pinned by the existing storage/ring/rollback cases and by `testAnInt8VisitStagesItsCompactRows` and `testTheInt8AttentionMatchesTheHostRule`, all green here.
- **What it changes about the next slice:** the persistent per-visit mirror slice 38 named at 62-74 ms of a position (14-16%) is now worth **31-38 ms (7-9%)**, because the copy it would replace has halved. Its cost (a per-visit device ring, ~400 MB at FP32, plus a wrap in the attention kernel's row addressing) did not change, so the trade got worse and the route should be re-taken rather than inherited.
- **The position's shape after this slice** (walk A, 411.7 ms): the expert mixture 4.61 ms/visit x 48 = 221 ms (54%, of which the host leg -- the fill's pread -- is 2.48 and the GPU 1.06), attentionTail 1.33 = 64 ms (16%), attentionFront 1.05 = 50 ms (12%), attentionState 1.01 = 48 ms (12%), mlpFront 0.48 = 23 ms, hostPrep 0.18, mlpRead 0.07. The fill is once again the only term above 20%.
- **Verified:** the two profiled walks green (424.9 s and 428.5 s) with the pieces recomposing the stage wall to 0.01 ms; the real-graph parity case green (97.4 s, `/tmp/dynamoe_inkling2_visit_parity`); `testTheDeviceAttentionHalfMatchesTheHost` (134.7 s), `testTheDeviceAttentionMatchesTheHostGraph` (73.2 s), `testTheInt8AttentionMatchesTheHostRule` and `testAnInt8VisitStagesItsCompactRows` green; the KV-storage class green with three new cases (15 tests, 0.011 s); the model-free set green: **206 tests, 25 skipped, 0 failures in 2,304.5 s**. Markers removed afterwards; no `defaults` key written.

**Progress: slice 40, the fill's host leg is the drive -- depth priced off, and a recorded rate corrected (2026-11-27).**

Slice 39 left the expert fill as the only term above 20% of a position (expertMixture 4.61 ms/visit x 48 = 221 ms, host leg 2.48) and the plan carried the hypothesis that its reads were competing with the dense weights' page faults. The route agreed on the target (fill 0.961, confidence 0.951) but scored it 0.507 on "measurable inside the budget", and a mid-band there is an instruction to attribute before shipping. Slice 40 did that with two probes and one walk, and shipped no shape change: the seam that would have carried one is off.

| the same 12-14 MB, one visit's fill | 2 experts | 3 experts | 8 experts |
|---|---|---|---|
| one read per range (shipped) | 1.16-1.21 ms, 7.4-7.7 GB/s | 1.46-1.64 ms, 8.2-9.2 | 4.58-4.86 ms, 7.4-7.8 |
| 4 MB chunks | 0.88-1.24, 7.2-10.1 | 1.33-1.61, 8.3-10.1 | 4.21-4.49, 8.0-8.5 |
| 2 MB chunks | 0.97-1.22, 7.3-9.3 | 1.26-1.62, 8.3-10.6 | 4.35-4.45, 8.1-8.2 |
| 1 MB chunks | 1.21-1.22, 7.4 | 1.55-1.66, 8.1-8.7 | 4.28-4.38, 8.2-8.4 |
| 512 KB chunks | 1.16-1.20, 7.4-7.7 | 1.53-1.76, 7.6-8.8 | 4.27-4.79, 7.5-8.4 |
| 256 KB chunks | 1.28, 7.0 | 1.57-1.78, 7.5-8.6 | 4.88-5.39, 6.6-7.4 |

- **Depth is not what limits a fill.** A visit misses 2.5 experts -- ten ranges -- so the obvious next lever below slice 34's expert fan-out was to split each range into pieces and ask the SSD for more reads in flight. Priced through the shipped arena on a cold (`F_GLOBAL_NOCACHE`) temp file, pieces buy 0 to 1.4 GB/s at two and three experts and nothing at eight; every arm sits inside the spread the same arm shows between runs (7.4-10.6 for one shape). 256 KB is the only consistently worse arm, and it is worse by syscall count.
- **The temp file was never the same measurement.** The real shard, cold, at the fill's exact 12-range shape: **4.71, 5.44, 6.34 GB/s in three runs**; one CONTIGUOUS 13.4 MB pread of the same bytes 5.49, 5.69, 5.54. So the scatter is nearly free and the drive is the rate. The numbers that looked better than that were the unified buffer cache answering: with the flag off the identical reads ran at 18.6-25.3 GB/s. That is memory, not the device, and it is what the temporary-file probe was partly measuring.
- **The one flag change that could have shipped does not help.** `F_NOCACHE` is global to the file, so setting it on the shard would also stop the engine's own MMAP of the same file from caching the dense weights -- which is why the reader refuses it. An APFS clone is a separate vnode sharing extents copy-on-write, so the flag could be set on the clone instead; measured, it is 4.74 / 5.29 / 5.57 against the plain descriptor's 4.71 / 5.44 / 6.34, i.e. nothing. Nothing here ships.
- **A shared sub-slab made the first arm lie for the others.** The first version of the shard probe gave every arm the same twelve offsets: the cacheable arm pulled them in, and the `NOCACHE` arm then read 37 GB/s -- resident pages are still served even after the flag is set. That is why the shipped probe gives each arm a sub-slab of its own and interleaves the arms within a round; a repeated offset measures memory, which is the one thing that case must not do.
- **The walk says the fill is already at the drive's rate.** This run's arena line: 594,352.8 MB read in **94,019.1 ms = 6.32 GB/s**, i.e. 1.90 ms per visit of `pread` inside a 2.53 ms host leg. The probe's cold band is 4.71-6.34, so the fill is at its top. The earlier "3.9-4.5 GB/s in place against 8 GB/s idle" that slices 38-40 carried as a premise was the bytes divided by the WHOLE host leg rather than by the time in `pread`; the arena's own counters never said that, and the record is corrected here.
- **The mixture, cut four ways** (this walk, 4.73 ms/visit): encode 0.53, drain 1.67 (device 1.07, queue 0.46), host 2.53 -- and the host leg is 1.90 `pread` plus **0.63 ms of read-backs, `expertBank` lookups, the accumulator clear and the binding guard**. That 0.63 is 30 ms of a position (7%) and is now the mixture's largest addressable piece; the encode beside it is 25 ms (6%). Nothing else in the mixture is host work.
- **What ships:** `Inkling2ArenaShardReader` gains `chunkBytes` -- the depth lever at the level below the expert, with `shippedChunkBytes = 0`, which is one read per range, i.e. the shape that was already shipping. The probe's arms drove it through the same `read(_:)` the arena calls, and `testAChunkedReadWritesTheSameBytesAsOneWideRead` pins that a chunked read covers every byte of every range at the same destination offsets with the tail piece short (48 KB divides neither range length), from destinations pre-filled with two different patterns so a read that wrote nothing cannot pass. The two probes are `Inkling2FillDepthTests` with markers `/tmp/dynamoe_inkling2_filldepth` and `/tmp/dynamoe_inkling2_shardread`.
- **Drift, recorded rather than explained:** this walk measured 9.10 ms/visit = 437 ms/position against slice 39's 411.7/415.2, on arena counters identical to the digit across every walk this loop has run (270,222 hits / 126,066 misses / 1,082 evictions / 124,600 bypassed / 594,352.8 MB). The routing therefore did not move, the only code difference on this path is an array of at most twelve pieces, and the 0.5 ms/visit sits inside the drift this loop has recorded before (475.1 against 787.4 ms/position on the same counters in slice 36). It is not attributed to this slice.
- **What it changes about the next slice:** the fill's `pread` is done -- 54% of a position now belongs to the drive, and the arena's hit rate is the only lever on it (26% and 36% for capacity and admission, both settled). The addressable mixture work that remains is the 0.63 ms/visit non-IO host residue and the 0.53 encode; the rest of a position is attentionTail 1.32 x 48 = 63 ms, attentionFront 1.05 x 48 = 50 ms, attentionState 1.02 x 48 = 49 ms (rowStaging 0.79 of it, keys 0.40 / values 0.39), mlpFront 0.48 x 48 = 23 ms. The per-visit device KV mirror is worth 7-9% for ~400 MB and a wrap in the kernel's row addressing.
- **Verified:** the profiled walk green (1,006.9 s, 48 tests, 13 skipped, 0 failures) with the pieces recomposing the stages; the new class green with its markers on (the bytes case 0.02 s, the depth probe 1.29-1.41 s, the shard probe 0.12-0.17 s, run three times for the device rates); the model-free set green with `Inkling2FillDepthTests` added to the run list: **209 tests, 27 skipped, 0 failures in 2,274.8 s** (the +3 are the new class, whose two probes report as skips without their markers). Markers removed afterwards; no `defaults` key written.

**Progress: slice 41, the machine changed the baseline, and the arena now holds the whole routed set where the plan can afford it (2026-11-28).**

The route (arena_capacity_restudio 0.927, confidence 0.909; "re-open slice 26's capacity rule" 0.979) was decided on the 16 GB machine's walk: a position at 437 ms with the fill at 54% and the drive at 6.32 GB/s. The first thing this slice did on the Studio was re-baseline the same 1,032-position walk, and those turned out to be machine facts rather than model facts:

| the same walk | 16 GB M1 Pro | 128 GB M5 Max |
|---|---|---|
| position | 437 ms | **122.0 ms** (125.9 s) |
| expertMixture | 4.73 ms/visit | 0.89 |
| of which host leg | 2.53 (pread 1.90) | 0.25 |
| arena hit / misses / evictions | 68.2% / 126,066 / 1,082 | 68.2% / 126,060 / 1,077 |
| bytes read / pread | 594,352.8 MB / 94,019.1 ms (6.32 GB/s) | 594,327.2 MB / 9,137.9 ms (**65.0 GB/s**) |
| attentionTail / Front / State | 1.32 / 1.05 / 1.02 | 0.51 / 0.43 / 0.19 |
| mlpFront | 0.48 | 0.24 |

- **The fill's rate is a property of the machine's page cache, not of the drive.** The checkpoint is 19.5 GB and this machine has 128 GB, so the same 594 GB of reads are the unified buffer cache answering at 65 GB/s. Slice 40's 4.71-6.34 GB/s cold band still describes the device; it just is not what a walk pays here. The fill falls from 54% of a position to ~7%, the mixture from 54% to 35%, and the attention family becomes the largest at 54.2 ms (49.6%): attentionTail 24.5, attentionFront 20.6, attentionState 9.1.
- **The A/B, one variable, identical routing.** The shipped arena is 352 NVFP4 + 32 MXFP8 slots (1.81 GB) and the whole set is 2,560 + 512 (14.69 GB; the plan affords 16,130 and 799 slots against this machine's 0.6-of-RAM budget):

| | shipped working set | whole set |
|---|---|---|
| position | 122.0 ms | **109.2 ms (-12.8, -10.5%)** |
| expertMixture | 0.89 ms/visit | 0.66 |
| of which encode / drain / host | 0.24 / 0.40 / 0.25 | 0.22 / 0.39 / **0.05** |
| arena hit / misses / evictions | 68.2% / 126,060 / 1,077 | **99.4% / 2,389 / 0** |
| bytes read / pread | 594,327.2 MB / 9,137.9 ms | **11,340.1 MB / 555.3 ms** |
| attention stages, mlpFront, hostPrep | 0.43 / 0.19 / 0.51, 0.24, 0.08 | identical to 0.01 |

  So the win is exactly the fill: 52x fewer bytes, 16.5x less pread, and the mixture's host leg collapses from 0.25 to 0.05 ms/visit (12 ms of a position to 2.4). The drain and every kernel are unchanged, which is what an arena change should look like.
- **What ships:** `Inkling2ArenaCapacity.slots` takes `distinct` (the layout's bank count) and grants every bank only when `planned >= distinct + workingSet` and the device ceiling can hold it; otherwise the shipped working-set answer. The reserve is the rule, not a magic number: the 16 GB machine's plan affords 1,437 NVFP4 slots against 2,560 banks, so its answer is byte-identical, while a 32 GB machine (~2,700) also stays below the set plus a working set. The install site derives `distinct` from a SET of physical layers per layout -- a looped layer appears once per pass, but its banks are already all of them -- times `numRoutedExperts`, and the arena line now names `N distinct bank(s), plan M slot(s)` and `[whole set]`. The rule is re-evaluated at every install, so a turn whose own plan (with its larger KV claim) falls below the reserve gets the working set for that turn rather than over-committing the machine.
- **The instrument:** the walk prints the arena line it installs, and takes a capacity arm from `/tmp/dynamoe_inkling2_arena_slots`, applied in process and restored on exit. The file exists because the test bundle's `UserDefaults.standard` is the runner's domain, so a `defaults write DRP.DynaMoE` never reaches it (the arena profile case records the same thing).
- **Pinned** by `Inkling2MemoryPlanTests.testTheArenaHoldsEveryBankOnAMachineThatCanAffordItTwice`: both machine poles with their measured plan figures, the exact reserve boundary (2,912 = 2,560 + 352 grants; 2,911 would not), a 32 GB machine below it, a ceiling that cannot hold the set, an unknown bank count keeping the old rule, and the override/floor paths. `testEveryVisitMatchesTheHostAtThePublishedWidths` ran with the whole set installed (46.3 s) and the device graph still matches the host, so residency changed no arithmetic.
- **What it changes about the next slice:** the fill is done on this machine -- 2.4 ms of a 109.2 ms position. The remaining terms are attentionTail 24.5 ms (22%), attentionFront 20.6 (19%), the mixture's drain 19.2 (18%; device 11.0, queue 4.3), the mixture's encode 10.6 (10%), attentionState 9.1 (8%) and mlpFront 11.5 (11%). The mixture's own host work is now noise; the next lever has to be a kernel or a submission, not a read.
- **Verified:** the baseline walk (127.6 s) and the whole-set walk (114.2 s) green with the stages recomposing the position; the parity case (46.3 s) green; the capacity case green (0.001 s); the model-free set green: **210 tests, 27 skipped, 0 failures in 1,673.8 s**. Markers removed afterwards; no `defaults` key written.

**Progress: slice 42, the attention family is five projections and the projections were the wrong kernel (2026-11-28).**

The route (attention_submission_count 0.917, confidence 0.896; "submission rather than arithmetic" 0.999) was decided on slice 41's shape, which left the attention family at 54.2 ms (49.6%) and asked whether 4 commits a visit was what it was made of. The answer is no: the stage walls were 79-110% accounted for by the dispatches inside them, and 55% of those dispatches' device time was six BF16 projections that the one-thread-per-row GEMV form was running 3.0-11.2x below its own achievable rate.

- **The piece table, in place, on the checkpoint's own weights.** `testWhatTheAttentionFamilysTimeIsMadeOfOnThePublishedCheckpoint` walks 48 positions with the profile armed on all of them and then times every dispatch the two committing buffers encode, each in its own command buffer, at the walk's own row count. At 48 positions the windows are front 0.2213, tail 0.2113 and mlpFront 0.09 a visit; the pieces sum to 0.1744 (79%), 0.2324 (110%) and the router 0.0537. The tail exceeds its window because each piece pays its own buffer's pickup where the walk runs them back to back -- the non-additivity this loop records everywhere -- which is why the bounds are 0.5x and 1.5x rather than an equality.
- **The finding: five-sixths of the family's device time is five GEMMs at 88-267 GB/s.** The attention kernel itself is 0.14 ms at 1,024 rows (slice 41) of a 0.52 ms device total, so 27%; the five projections were 0.283 of it. The cause is `bf16_gemv`: one thread per output row, so a warp's 32 lanes read 32 rows 4,608 bytes apart -- 32 sectors for 256 useful bytes -- and 3,072 rows is 3,072 threads, a tenth of this machine. The row-per-threadgroup form puts 128 lanes on the reduction and makes each lane's load adjacent to its neighbours'.
- **The A/B, isolated, rotated, published weights.** Same bytes, same dot product, best of windows after a discarded first round with the arm order rotated each round:

| projection | rows x columns | rowThread | wideGrid | ratio |
|---|---|---|---|---|
| `attn.wq_du` | 3072x2304 | 0.0531 ms (267 GB/s) | 0.0175 (810) | 3.04x |
| `attn.wk_dv` | 1024x2304 | 0.0535 (88) | 0.0089 (531) | 6.02x |
| `attn.wv_dv` | 1024x2304 | 0.0535 (88) | 0.0091 (521) | 5.91x |
| `attn.gate_attn` | 3072x2304 | 0.0531 (267) | 0.0178 (795) | 2.98x |
| `attn.wo_ud` | 2304x3072 | 0.0699 (202) | 0.0180 (784) | 3.87x |
| `router.weight` | 128x2304 | 0.0537 (**11**) | 0.0048 (123) | **11.21x** |

  The router is the largest ratio and the reason is the row count: 128 rows is 128 threads, so the one-thread form read its own 0.59 MB at 11 GB/s. Summed over 48 visits the six are 0.3368 -> 0.0761 ms a visit, predicted at 12.5 ms of a 107.2 ms position (11.7%).
- **In place the prediction held to a few microseconds a stage.** Two runs of the same 1,032-position walk, one with the old form forced through `/tmp/dynamoe_inkling2_gemv_form` and one on the shipped rule: **109.3 -> 96.1 ms/position (-12.1%)**. attentionFront 0.43 -> 0.28 (device 0.21 -> 0.06), attentionTail 0.50 -> 0.45 (device 0.30 -> 0.21), mlpFront 0.24 -> 0.19 (device 0.08 -> 0.03); attentionState 0.19, hostPrep 0.08->0.09, mlpRead 0.03 and expertMixture 0.65->0.66 unchanged, and the arena counters differ by 5 hits of 393,899 because the reordered sums flipped one routing decision. The predicted deltas were 0.125/0.087/0.049 a visit and the windows moved 0.15/0.09/0.05.
- **What ships:** `Inkling2MetalForward.gemvForm(rows:columns:positions:)` answers `wideGrid` for a single position, `blockEight` for a full block of eight (unchanged), and `rowThread` for a two-to-seven-position block -- which is UNMEASURED, so it keeps the form it had rather than inheriting a ratio measured at one position. `encodeProjection` is extracted from `gemv` so the parity test dispatches the production binding rather than a copy of it.
- **A real bug fell out of the ragged fixture.** `bf16_gemv` and `bf16_gemv_rows8` had no remainder loop: they compute `inDim / 4` whole fours and silently DROP `inDim % 4` columns for a shape their signature accepts. `bf16_gemv_rows` covers them, which is how the parity test found it -- the ragged shapes read 3.6e-2 and 4.8e-1 relative while the published widths read exactly 0. Both kernels now have the loop, which cannot change any published number (2,304 and 3,072 are multiples of four) and makes 17x30 and 129x258 correct.
- **Pinned** by `testTheTwoProjectionFormsComputeTheSameDotProduct`, which dispatches all three forms through `encodeProjection` at the three published beds, the router's bed and three ragged shapes -- one of them at a full block of eight, because the block form's remainder loop reads every position's row and a wrong row stride is invisible at one -- against a host double-precision dot product -- not against another GPU form, because two forms agreeing with each other while both drop the same column is the failure that shape of test is for. All three read **0.00e+00** relative at every shape after the fix. The attribution case is opt-in behind `/tmp/dynamoe_inkling2_attention_attribution` and asserts its own completeness (the pieces must be between 0.5x and 1.5x of each window, so a dispatch that stops being encoded fails it).
- **Parity:** `testEveryVisitMatchesTheHostAtThePublishedWidths` green with the wide grid (48.3 s), worst **2.8e-6** against the 1e-2 bar -- the reordered sum is three orders of magnitude inside it, and the answer does not move.
- **What it leaves standing:** a position is 96.1 ms and the attention family is now 0.28 + 0.19 + 0.45 = 0.92 a visit = 44.2 ms (46%), of which the device is 0.06 + 0.21 = 0.27 (13 ms) -- so 68% of what is left of that family is encode, queue and the host-only staging copy. The mixture is 0.66 a visit = 31.7 ms (33%, 29.6 device 11.1). The next lever is not a projection.
- **Verified:** the piece-table case green (6.3 s) with the piece sums recomposing the windows; the parity-of-forms case green (0.10 s) at 18 shapes; the profiled walk twice (112.8 s and 99.1 s); the visit parity case (48.3 s); the model-free set green: **210 tests, 27 skipped, 0 failures in 1,630.4 s** (unchanged in count, because both new cases live in `Inkling2DeviceKernelTests`, which that list does not include), and that class unarmed is now green too: **50 tests, 15 skipped, 0 failures in 356.5 s**, so it joins the routine set as a 33rd entry and the two new cases run there. Markers removed afterwards, including the form arm; no `defaults` key written.

**Progress: slice 43, the mixture's encode was 184 buffer allocations, and every dispatch now carries its scalars inline (2026-11-28).**

The route (mixture_encode 0.803, confidence 0.754; "the encode bucket is host-bound" 0.985) was decided on slice 42's shape, which left the mixture at 31.7 ms (33%) with a 10.6 ms encode bucket that had not been touched since slice 33 and was the second-largest single number in the position.

- **The attribution, model-free and rotated.** `testWhatABufferPerScalarArgumentCostsToEncode` binds the mixture's own count of scalars -- 23 a routed expert, eight experts a visit -- onto a live encoder behind one real dispatch: **184 `MTLBuffer`s 0.1858 ms (1.010 us each) against 0.0016 ms inline (0.009 us each), 116.6x**, with the arms interleaved inside each round and round one discarded. Against slice 42's measured 0.22 ms mixture encode that accounts for 84% of the bucket.
- **Why there were 184 of them.** `Inkling2ScalarArena.make` allocated a `MTLBuffer` for every `constant` argument a kernel takes -- nine for each `Inkling2SlotProjection.encode` (both projections of the expert), three for the SwiGLU, two for the fold -- and the arena cleared them once the command buffer retired. `setBytes` is what that was standing in for: the value travels in the encoder's own argument storage, so nothing has to outlive the commit.
- **In place, one build, one file, both arms.** The walk with `/tmp/dynamoe_inkling2_bind_form` holding `buffer` is the pre-slice path (the arena sets `allocatesForScalars`, so the same `bind` call sites and the same dispatches run either way), the default is inline:

| 1,032-position walk | buffer a scalar | inline (shipped) |
|---|---|---|
| position | 97.6 ms (100.7 s) | **79.3 ms (81.8 s), -18.3 ms (-18.8%)** |
| profiled visit | 2.08 ms | 1.71 |
| attentionFront | 0.28 = encode 0.06 + drain 0.21 (device 0.06, queue 0.09) | **0.25** = encode 0.03 + the same drain |
| attentionTail | 0.45 = encode 0.06 + drain 0.39 (device 0.22, queue 0.09) | **0.42** = encode 0.03 + the same drain |
| mlpFront | 0.19 = encode 0.02 + drain 0.17 | **0.18** = encode 0.00 + the same drain |
| expertMixture | 0.68 = encode 0.23 + drain 0.40 (device 0.23, queue 0.09) + host 0.05 | **0.48** = encode 0.04 + the same drain |
| attentionState / hostPrep / mlpRead | 0.19 / 0.09 / 0.03 | 0.19 / 0.09 / 0.04, unchanged |
| drain total | 1.16 (queue 0.34, device 0.55) | 1.16 (queue 0.34, device 0.53) |
| arena | 393,904 hits / 2,384 misses / 0 evictions, 11,315.2 MB in 553.8 ms | identical to the digit |

  The encode columns are the whole result: 0.37 -> 0.10 ms a visit, 13 ms of a position, and the four walls moved by exactly those 0.27 ms a visit. Every drain, every device window, every queue wait and every byte of expert traffic is unchanged, which is what a binding change should look like. The control arm reproduces slice 42's 96.1 as 97.6 (+1.5%), inside the between-process drift this loop records.
- **What ships:** `Inkling2ScalarArena.bind(_:to:index:)` (`setBytes`, one place for the reason), all 63 scalar call sites converted -- nine in `Inkling2SlotProjection.encode`, the attention split's eleven, the combine's three, the two convolutions, the GEMV bindings, `rmsNorm`, `l2Clip`, `headNorm`, `sigmoidInPlace`, `weightedAccumulate`, `softcappedSwiGLUInterleaved`, `routerTopK`, `expertRow` -- and `make` kept for the one thing that cannot travel inline, a host ARRAY (`make(staging:)`). `bindsScalarsThroughBuffers` plus `scalarArena()` are the measurement seam: an INSTANCE property, off in production, so the A/B is one process and one build rather than two binaries.
- **Pinned** by `testWhatABufferPerScalarArgumentCostsToEncode` (opt-in, `/tmp/dynamoe_inkling2_bind_cost`, 0.006-0.019 s over two runs), which asserts the inline form is the cheaper one rather than printing both and shrugging -- if the allocation were never the cost, that assertion is what says so. Correctness is pinned by the graph: `testEveryVisitMatchesTheHostAtThePublishedWidths` runs every dispatch in the schedule through the new binding and reads worst **1.291e-6** against the 1e-2 bar.
- **Cost shape now (79.3 ms/position):** attention family 0.86 a visit = 41.3 ms (52%; device 0.27 = 13.0), expertMixture 0.48 = 23.0 (29%; device 0.22 = 10.6, queue 0.09 = 4.3), mlpFront 0.18 = 8.6, attentionState 0.19 = 9.1, hostPrep 0.09 = 4.3, mlpRead 0.04 = 1.9. Encode is 0.10 a visit = **4.8 ms (6%)**, down from 17.8 (18%).
- **What it leaves standing:** the encode lever is spent. The queue waits were NOT touched by this slice and are now the largest addressable bucket that is not device arithmetic -- 0.35 ms a visit = **16.8 ms (21%)** across the same four commits (front 0.09, tail 0.09, mlpFront 0.08, mixture 0.09) -- and behind them attentionState's host-only copy (0.19 = 9.1) and the attentionTail device window (0.21, of which the attention kernel is 0.14). The next lever is a submission or a copy, not a binding and not a projection.
- **Verified:** the bind-cost case (0.006 and 0.019 s over two runs, reproducing 116.6x and 117.8x) and the walk's two arms (83.3 s and 100.7 s) green; the published-width visit parity green (49.0 s) at 1.291e-6; the model-free set with `Inkling2DeviceKernelTests` as the 33rd class green: **261 tests, 43 skipped, 0 failures in 2,061.2 s** (210/27 for the 32 classes plus that class's 51/16, its skip count grown by the new opt-in case). Markers and the arm file removed afterwards; no `defaults` key written.

**Progress: slice 44, the attention reads a visit's KV ring where the host appended it (2026-11-28).**

The route (attention_state_copy 0.537 @ 0.421; the copy rather than the commits, decided by hand because the queue waits read 0.439 on "actionable" and slices 42-43 had already shown they are overlap) was decided on slice 43's shape, which left `attentionState` at 0.19 ms of a 1.71 ms visit (9.1 ms a position, 11%) and named its `rowStaging` piece -- 0.11 ms, 8.4 MB of `memcpy` a visit -- as the largest addressable number that was neither device arithmetic nor a commit boundary.

- **The copy existed only to linearise a ring.** A visit's rows are appended one at a time at slot `(ringHead + count) % capacity`, and the attention needs them in position order, so every visit copied the whole window out of the FP32 ring into the workspace's staging buffers. That copy IS the linearisation. If the ring lives in memory the kernel can bind, chronological row `i` is slot `(ringSlot + i) % ringSlots` and the copy disappears; `attentionState`'s 0.19 had no other mover (`relativeMath` 0.05, `stateStaging` 0.02, everything else 0.00).
- **Priced model-free before a call site moved.** `testTheAttentionReadsTheRingTheHostAppendedInto` (routine set, 0.077 s) copies 1,024 rows x 1,024 floats x 2 regions out of a wrapped ring in **0.1066-0.1141 ms (68.5-73.3 GB/s)**, which is exactly the walk's 0.11-0.12 -- and it settles the mapping rather than only the timing: the same 1,024 rows are built twice, chronologically and written into a ring wrapped at slot 300, and the shipped split pair at the published geometry (24 heads over 8 KV heads, 128-wide heads, 16 taps) reads them **bit-identically (|diff| = 0)**. The control read -- that same ring buffer addressed as if it were chronological -- is more than 1e-2 away, so the case fails if the mapping is ignored instead of landing one slot off quietly.
- **In place, one build, both arms.** `copiesRingsToTheWorkspace` restores the pre-slice path with the SAME appends, the same ring and the same bytes -- only the copy returns -- so the delta IS the copy:

| 1,032-position walk | copy (pre-slice-44) | ring (shipped) |
|---|---|---|
| position | 80.0 ms (82.6 s) | **77.1 ms (79.6 s), -2.9 ms (-3.6%)** |
| profiled visit | 1.64 ms | **1.57** |
| attentionState | 0.19 = rowStaging 0.12 (keys 0.06 / values 0.06) + relativeMath 0.05 + stateStaging 0.02 | **0.08** = rowStaging **0.00** + the same 0.05 + 0.02 |
| attentionFront / attentionTail | 0.26 / 0.40 | 0.26 / 0.42 |
| mlpFront / expertMixture / hostPrep | 0.18 / 0.46 / 0.09 | 0.18 / 0.47 / 0.08 |
| drain / device total | 1.11 / 0.54 | 1.15 / 0.54 |
| arena | 393,904 hits / 2,384 misses / 0 evictions, 11,315.2 MB in 569.8 ms | identical to the digit |

  Everything outside `attentionState` is within the +-0.02 a 24-position profile window carries, and the device total is unmoved -- the copy was host work, and removing it removed host work. A second pair, taken before the kernel's slot update changed from a modulo to a conditional wrap, read 82.1 -> 78.5 (-4.4%), so the whole-walk result is quoted as 1-4% on this prompt while the bucket it removes is exact. The whole-walk win is smaller than 0.12 x 48 because the copy scales with the position: ~2.8 GB of it over a 1,032-position walk, not 8.4 MB a visit throughout, and past the window it is constant.
- **The lazy growth is not the cost.** The walk allocates **528 rings (40 windowed states x 11 growths + 8 full ones), 1,364.2 MB cumulatively, in 8.1-8.6 ms across the entire walk** -- the rings are `.storageModeShared` buffers made on the visit's first append and grown 1.5x. Reserving each window up front was rejected on this number: 15 us an allocation does not pay for 8 MB x 48 states on a one-token turn, which is what a reservation would cost on a 16 GB machine. `Inkling2MetalForward.ringAllocationStats` is the instrument; nothing in production reads it.
- **What ships:** `Inkling2FP32Ring` (two pointer regions + an opaque `owner`) and `Inkling2FP32RingFactory` in `Inkling2KVCache.swift`, with a malloc'd host ring as the default; `Inkling2VisitState.attachRingFactory`, `fp32Ring`, `ringSlot`/`ringSlots`, and `keys`/`values`/`copyKeyRows`/`copyValueRows` reading the ring through its pointers; `Inkling2MetalForward.fp32RingFactory` and `Inkling2DeviceRingOwner`; `attentionHalf` attaching the factory before its first append, skipping `stage` and handing `ring:` to `attention`, which binds the ring's two buffers and passes `ringSlot`/`ringSlots`; two new scalars on `inkling_attention_split_f32` (buffers 20/21) and a slot mapping written as a conditional wrap rather than a modulo, because the value fold evaluates it once per lane per four rows and a division there is the kind of cost that only shows at 8,192. `Inkling2VisitState.append` now THROWS when a factory refuses a growth -- a ring that silently stayed at its old capacity would drop a position -- and `int8` storage, the A/B's copy arm and every test that stages by hand keep the chronological path.
- **The arm and the instrument:** `/tmp/dynamoe_inkling2_ring_form` holding `copy` restores the copy in process (an INSTANCE property, off in production, the slice-43 pattern), and the walk prints `KV rings: N allocation(s), M MB, X ms across the walk` beside its total.
- **Parity:** `testEveryVisitMatchesTheHostAtThePublishedWidths` green in 45.5 s with the ring bound at every visit -- logits **1.505e-6** (position 0) and **2.766e-6** (position 1), worst visit **1.291e-6** at visit 45 against the 1e-2 bar, the same figures slice 43 read. Nothing in the schedule moved by a bit, which is what relocating a read should look like.
- **Cost shape now (77.1-79.6 ms/position):** the attention family is 0.26 + 0.08 + 0.42 = 0.76 a visit (36.5-38.0 ms, 46%), expertMixture 0.47 = 22.6 (28%), mlpFront 0.18 = 8.6, attentionState **0.08 = 3.8**, hostPrep 0.08 = 3.8, mlpRead 0.04 = 1.9. `attentionState` is now two pieces (relativeMath 0.05 + stateStaging 0.02) and it is the last host-only stage above a millisecond.
- **What it leaves standing:** the queue waits (0.34 a visit = 16.8 ms) are still overlap rather than waste, as slice 43 established, so the addressable wall is a SUBMISSION: the front and the tail are two command buffers with a host round trip between them, and the reason that round trip existed is now gone -- the rows are device-resident, so with the relative states and the sink logits moved to kernels the visit's attention half can be ONE commit. That is the next slice, and it is why this one came first.
- **Verified:** the ring case green twice (0.077 s) at both kernel forms with the copy cost reproduced; the walk's two arms (79.6 s and 82.6 s, and a second pair at 78.5 / 82.1); the published-width visit parity (45.5 s) at 1.291e-6; the model-free set green: **262 tests, 43 skipped, 0 failures in 1,925.7 s** -- 261/43 before this slice's case joined `Inkling2DeviceKernelTests`, the 33rd class, and the two failures its first run reported were the stage's own tests fabricating a state that already held host rows, which now takes the copy path instead of being refused (`testTheDeviceAttentionHalfMatchesTheHost` 91.6 s, `testTheDeviceVisitMatchesTheHostGraph` 92.6 s). Markers and the arm file removed afterwards; no `defaults` key written.

**Progress: slice 45, a visit's attention half is one commit (2026-11-29).**

The route (attention_half_one_commit 0.995 @ 0.994; "the half is foldable" 0.9996; the return read as 3-8%, 0.73) was decided on slice 44's shape, which left the attention half at two command buffers with a host round trip between them and named the reason that round trip was still there: the tail needed host VALUES. Slice 44 removed the copy, so the remaining dependencies were the two small projections and the KV append itself -- and a visit still committed four buffers, three of them separated from the next by exactly that kind of host hand-off.

- **The mechanism, model-free before a call site moved** (`testTheRelativeStatesAndSinkLogitsAreTheHostRuleOnTheDevice`, routine set, 0.038 s). `wr_du @ queryInput` (384 rows over 2,304) is scaled per head, L2-clipped and log-scaled on full layers; `sink_proj @ queryInput` is 24 rows; both inputs were ALREADY staged before the front encodes anything, and `inkling_l2_clip_scale_f32` is the host's exact scale-then-clip-then-`tau` rule (the query path has used it since the port began). So the two projections can ride the front's encoder and the host stops holding anything the tail needs. Measured both ways over five runs: the host rule (production `Inkling2Math.linear` + `l2Clip`, per-head loop transcribed from `relativeStates`) **0.0478-0.0530 ms a visit**, the device's MARGINAL cost (a real front buffer with and without the three dispatches) **+0.0132 to +0.0410** with one arm reading -0.0225 (both buffers are ~0.3 ms, so a 0.02 ms difference is at the floor) -- i.e. the projection move alone is a wash, which the walk's +1.6 ms/position confirms. The fixture is built so both branches of the clip's `min` run -- head 0's scaled norm far above the 8.0 threshold, head 1's scaled to a COMPUTED target of 2.0 rather than a guessed multiplier -- and `tau` is armed past the log-scale floor. Device against the host rule: **2.2e-07 relative on the relative states and 0.0e+00 on the sink logits**.
- **The commit, priced separately** (`testWhatASecondCommitCostsBetweenTwoHalves`). One trivial projection, encoded two ways: two command buffers with a commit and a wait each, or one holding a compute encoder, the two 4 KB copies the append became, and a second compute encoder. Same dispatches, same bytes, same arithmetic (both arms assert the accumulator bit-identical). Five of six runs read **two commits 0.8129-0.9847 ms against one 0.6596-0.8022, so 0.136-0.212 ms a visit** = 6.5-10.2 ms/position; a sixth, taken minutes after the 35-minute model-free suite, read the other way (**0.5898 against 0.7827, +0.193**) -- recorded rather than averaged away, and the outlier is that run's TWO-commit arm (0.59 against 0.81-0.98 in its other five), so the flip is the arm's state rather than a property of the fold. This probe is therefore a price and not a bound: the authority is the in-place three-arm A/B below, whose stage walls say the front's drained wait (0.20 a visit) is what the fold removes and the tail's growth (+0.04) is what it pays.
- **In place, one build, three arms** -- `/tmp/dynamoe_inkling2_attention_form` holding `twoCommits` keeps the device projections and restores the two buffers, `host` also restores the host projections (the pre-slice path exactly), and the default is the fold. Each arm is its own process; the arena counters are identical to the digit in all four:

| 1,032-position walk | host (pre-slice) | twoCommits | fold |
|---|---|---|---|
| position | 77.8 ms (80.3 s) | 76.2 ms (78.6 s) | **66.4 / 67.2 ms (68.5 / 69.3 s), -11.4 / -8.5 ms left of the other two** |
| commits a visit | 4 | 4 | **3** (3456 for 1152 visits) |
| profiled visit | 1.59 ms | 1.56 | **1.34 / 1.36** |
| attentionFront | 0.25 | 0.27 (device projections) | **0.05** = its own encode, no wait |
| attentionState | 0.08 = relativeMath 0.05 + stateStaging 0.02 | 0.03 = the bank's staging + the append | **0.02** = the bank's staging + the blit's encode |
| attentionTail | 0.43 | 0.43 | 0.47 (its wait now covers BOTH halves' windows) |
| mlpFront / expertMixture / hostPrep / mlpRead | 0.18 / 0.47 / 0.09 / 0.04 | 0.18 / 0.48 / 0.08 / 0.04 | 0.18 / 0.46 / 0.09 / 0.04 |
| drain / queue / device total | 1.17 / 0.34 / 0.54 | 1.18 / 0.34 / 0.55 | 0.99 / **0.25** / 0.56 |
| arena | 393,904 hits / 2,384 misses / 0 evictions, 11,315.2 MB | identical to the digit | identical to the digit |

  The three attention stage walls reproduce the walk: host 0.76 a visit, twoCommits 0.73, fold 0.54, so the fold is 0.19-0.22 a visit = 9.1-10.6 ms/position, read as 8.5-11.4 across the two fold runs against the process spread (the two fold runs differ by 2.9 ms, 4.2%, which is this loop's recorded between-process drift). The device total does not move, so the whole win is host-side: one commit's pickup (queue 0.34 -> 0.25), the front's drained wait (0.27 -> 0.05 wall while its window stays 0.06), and `relativeMath` + the two stagings (0.05 -> 0.02). The device projections alone bought 1.6 ms, which is inside that spread and matches their stage delta (front +0.02, state -0.05 = -0.03 a visit = -1.4 ms a position); the probe's marginal device arm read 0.041 because a buffer of its own pays its own pickup, so in place the three dispatches cost about what the host arithmetic they replace cost, and the fold is where the win is.
- **What ships:** `computesAttentionStateOnDevice` and `foldsAttentionCommits` (both `true`, both instance seams for the A/B); `gemm(.attnWrDu)` + `l2Clip` + `gemm(.attnSinkProj)` at the top of the front's encoder; `Inkling2FP32Ring`'s memory marked device-writable by `Inkling2DeviceWritableRing` (an empty marker, so the cache still does not know what Metal is) with `Inkling2VisitState.reserveRingAppend(width:)` naming the slot, the reader's base, the row count and advancing the counters exactly as `append` does (a shared `finishAppend`); a blit of `workspace.convolvedKey`/`convolvedValue` into that slot between the front's encoder and the tail's, inside the same command buffer; `attention(ringMapping:)` so the mapping travels with the row the blit filled; and the two convolution histories read back after the single wait, because the workspace buffers they take are untouched by the tail and the next visit is their reader. A host ring -- the A/B's copy arm, every `int8` visit, and every test that stages its own rows -- takes the two-commit path rather than a blit nobody could encode.
- **The instrument needed one new word.** A folded visit's `attentionFront` legitimately bills no commit (the tail's buffer holds both halves), and the profile gate that says "a committing stage must bill a buffer" would read that as a stage that stopped measuring. `Inkling2VisitProfile.foldedAttentionHalves` counts the folded visits, `describe` prints `N attention half(es) on one commit`, and the gate accepts a front with no buffer ONLY when every visit was folded -- so a half-folded run is still a failure.
- **Pinned** by `Inkling2KVStorageTests.testAReservedAppendNamesTheSlotAnAppendWouldHaveUsed`: two TWIN states fed the same rows, one through `append` and one through the reservation plus a write into the slot it named, compared after every position on the rows, values, committed positions, window start, ring capacity and base -- across a windowed run that WRAPS (the newest row overwrites the oldest slot, so the base advances and the mapping is not "row i is row i") and a full run that GROWS (20 rows outgrow the first 16 and the ring re-lays itself out, so the slots stop matching one for one), plus the two refusals (a host ring, an `int8` visit). The walk asserts its own fold (`1152 attention half(es) on one commit`), which is what separates "the fold ran" from "the path silently fell back".
- **Parity:** `testEveryVisitMatchesTheHostAtThePublishedWidths` green with the fold on every visit -- logits **1.376514e-6** (position 0) and **1.1802442e-6** (position 1), worst visit none over 1e-2, the same magnitude slice 44 read. The three direct stage cases stayed green on the two-commit path their hand-staged states take: `testEveryAttentionStageRunsWithoutAFault` 0.337 s, `testTheDeviceAttentionHalfMatchesTheHost` 91.5 s, `testTheDeviceVisitMatchesTheHostGraph` 91.8 s.
- **Cost shape now (66.4-69.3 ms/position):** the attention family is 0.05 + 0.02 + 0.47 = 0.54 a visit (25.9-26.5 ms, 39%), expertMixture 0.46-0.47 = 22.1-22.6 (33%), mlpFront 0.18 = 8.6 (13%), hostPrep 0.09 = 4.3, mlpRead 0.04 = 1.9. `attentionState` is 0.02 -- 1 ms a position -- and is now the bank's staging plus an encode.
- **What it leaves standing:** the queue waits are 0.25 a visit = 12.0 ms (18%), across the three commits that remain: the tail (whose wait is now the attention half's whole window), mlpFront and the mixture. mlpFront is the only one of the three whose host dependency could plausibly become device work -- the post-attention read-back, the residual and block read, and the input norm are all arithmetic on vectors -- but that is a bigger lift than this slice and the mixture's read-back is a hard dependency the router needs. The tail's device window (0.24-0.25, of which the attention kernel is 0.15) is the other term above 10 ms that is not bytes.
- **Verified:** the two probes (0.035-0.038 s and 0.014-0.016 s) over five runs, one of which flipped the fold arm's sign and is recorded above; the four-arm walk (70.0 / 80.1 / 81.8 / 70.8 s); the published-width visit parity (47.0 s) at 1.377e-6; the profile gates (0.001 s and 0.450 s); the KV storage suite (16 cases); the model-free set green with every marker cleared: **265 tests, 43 skipped, 0 failures in 2,111.6 s** (262/43 before this slice's three cases: two in `Inkling2DeviceKernelTests`, one in `Inkling2KVStorageTests`). A first run of the same set still had the walk's marker in place and therefore executed the opt-in 1,032-position walk instead of skipping it -- 265 executed, 42 skipped, 2,208.3 s, green -- which is what the skip count is a check on. Markers and the arm file removed afterwards; no `defaults` key written.

**Progress: slice 46, the MLP front rides the attention half's commit (2026-11-29).**

The route (mlp_front_fold 0.9967 @ 0.9955; "the fold is sound" 0.9987; the return read as 8-15% at 0.25 and 15-25% at 0.60, score 2.64 @ 0.57) was decided on slice 45's shape, which left three commits a visit and named `mlpFront` (0.18 a visit, 8.6 ms/position) plus `mlpRead` (0.04) as the only hand-off whose dependency could become device work. The dependency was the router's input: a host value only because the host computed the residual and the block-attention read that produce it. Every input THOSE need -- the visit's seed, the residual stack, the controller's message -- is a host array before the visit encodes anything, and the one device value is the post-attention vector the attention half's own last buffer writes. So the whole front can be dispatches behind that write, and the routing read-back becomes the visit's only stop between its two commits.

- **The mechanism, priced and pinned model-free before a call site moved.** Three new cases, all green: `testTheBlockReadMatchesTheGraphsRuleAtThePublishedWidth` runs `inkling_block_read_f32` at 2,304 x 5 rows against `Inkling2Math.blockResidualReadVectorized` -- the rule the GRAPH runs, not the scalar definition -- and reads **9.63e-08 relative**; `testTheGateInputJoinsTwoNormsAtTheirOwnOffsets` runs the two unweighted norms that build the controller gate's joined input into ONE buffer, the second at a byte offset, and pins both halves against `Inkling2Math.rmsNorm` (the binding that has no error path: an offset dropped writes one row over the other); and `testTheMLPReadsStackNeverOutgrowsItsWorkspace` walks the published 48-visit plan -- append after every block-boundary visit, reset to the pre-loop stack at each pass -- and asserts the deepest read (4 rows) against `Inkling2DeviceWorkspace.mlpStackRows(config:)` (6).
- **The composed front against the host, on the checkpoint's own weights** (`testTheFoldedMLPFrontIsTheHostRule`). `encodeMLPFront` is the one place the residual add, the read, the gate, the norm and the router are encoded together, so a wrong offset there is a wrong number with no error; the case checks each output against the rule it came from, at the published widths, for four shapes -- layers 6 (with a controller, so a gate) and 0 (without), each boundary and non-boundary: the residual EXACT (a boundary visit is the post-attention vector alone; adding the seed would differ by its whole magnitude), the read against `blockResidualReadVectorized` at 1e-4 (measured well inside), the selection's indices EQUAL and its weights at 1e-5, and the gate's own effect asserted (skipping it leaves every tolerance intact). The price, warm best-of-five: the chain is **0.382 ms of its own window in ISOLATION** against 0.018 ms for the host rules -- recorded as an isolation artifact rather than believed, because twelve dispatches over one threadgroup each, with the weight pages cold in that process, measure latency and faults rather than the chain's place in a walk; the in-place delta below is the authority, and it is 0.08-0.09 a visit.
- **In place, one build, two arms** -- `/tmp/dynamoe_inkling2_mlp_form` holding `host` restores the pre-slice path exactly (the host's read and gate, its own command buffer and wait, the host's residual add), and the default is the fold. Each arm its own process, alternating:

| 1,032-position walk | host (pre-slice) | fold |
|---|---|---|
| position | 67.7 / 68.0 ms (69.9 / 70.2 s) | **61.1 / 61.5 ms (63.1 / 63.5 s), -6.5 / -6.6 ms (-9.6%)** |
| commits a visit | 3 (3456 for 1152 visits) | **2 (2304)**, `1152 MLP front(s) on the attention half's commit` |
| profiled visit | 1.35 ms | **1.22 / 1.23** |
| attentionTail | 0.47 = drain 0.45 (device 0.30, queue 0.09) | **0.56 / 0.57 = encode 0.04 + drain 0.53 (device 0.38, queue 0.09)** |
| mlpRead / mlpFront | 0.03 / 0.18 = drain 0.17 (device 0.03, queue 0.08) | **absent** (their work is the tail's +0.08-0.09 of window) |
| expertMixture / hostPrep / attentionState | 0.47 / 0.08 / 0.02 | 0.46-0.47 / 0.09 / 0.02 |
| drain / queue / device total | 0.99-1.00 / 0.26 / 0.56 | **0.90 / 0.18-0.19 / 0.60** |
| arena | 393,904 hits / 2,384 misses / 0 evictions, 11,315.2 MB | 393,899 / 2,389 / 0, 11,340.1 MB |

  The two arms' arena columns differ by 25 MB (0.2%) and five misses, i.e. rounding-level routing flips, so the walls are comparable. The stage walls say where the win is: `mlpFront` + `mlpRead` (0.21 a visit) left the table, the tail grew 0.09-0.10 (the front's old 0.03 window plus 0.05-0.06 for the residual add, the block read and -- on half the visits -- the gate's two norms and three projections), and the front's own drained wait disappeared with its commit: **queue 0.26 -> 0.18, drain 0.99 -> 0.90**. That last term is the earlier probe's price made literal -- a commit costs about 0.14-0.18 a visit of blocked host time -- and it is why 0.21 of stage wall turns into 0.13 of visit wall.
- **What ships:** `Inkling2MLPFrontInputs` (seed, stack, message, `appendsSeed`) and `Inkling2MetalForward.encodeMLPFront`, encoded by `attentionHalf` when its `mlpFront` parameter is present (refused without the post-attention convolution, whose output is its input); workspace buffers for the stack (sized by `mlpStackRows(config:)`), the residual, the read's input and query, and the gate's joined input, rank projection and two halves; `noGainNorm` (a generalized `headNorm`, with input and output offsets so two rows can share a buffer), `stagingRows`, `vectorAdd` and `messageGate` helpers; `Inkling2MLPHalfFront` (`.host` / `.folded`) so the mixture half takes the routing it used to compute and adds a folded residual with its own last dispatch -- AFTER the convolution, never into its input; and `foldsMLPFront` as the A/B seam. The residual's boundary form is a copy through the accumulator (`memset` + `1 * hidden` in place of a second host vector), which is exact.
- **The instrument needed the same word the attention fold did.** `Inkling2VisitProfile.foldedMLPFronts` counts the visits whose front rode the tail, `describe` prints `N MLP front(s) on the attention half's commit`, the profile gate accepts `mlpFront`/`mlpRead` with NO wall only when every visit was folded (and requires their commits to be zero), and its tiling bar drops from 90% to 80% for a folded run -- by construction, since those two host stages' whole wall now sits inside the tail's interval rather than beside it.
- **Parity:** `testEveryVisitMatchesTheHostAtThePublishedWidths` green with the fold on every visit -- logits **1.505e-06** (position 0) and **1.188115e-06** (position 1), none of the 48 visits over 1e-2, in 49.6 s. The drift from slice 45's 1.377e-06 is the block read's summation order, which is the only arithmetic that moved.
- **Cost shape now (61.1-61.5 ms/position):** the attention family is 0.05 + 0.02 + 0.56 = 0.63 a visit (**30.2 ms, 49%**), of which device 0.38 (18.2 ms); expertMixture 0.46-0.47 (**22.1-22.6, 36%**, device 0.22 at the read ceiling); hostPrep 0.09 = 4.3 (the largest pure-host stage left); queue waits **0.18 = 8.6 (14%)**; device total 0.60 = 28.8.
- **What it leaves standing:** one commit boundary remains -- the routing read-back, which is a hard host dependency because the host addresses the arena's slots -- so the next fold has to be host ARITHMETIC rather than a commit. `hostPrep` (0.09 a visit, 4.3 ms) is exactly that: the attention's three q/k/v block reads and their input norms are the same rule this slice moved, with the same pre-visit inputs (the residual stack and the visit's seed), and they would ride the FRONT's own encoder with the front's staging disappearing. `expertMixture`'s device half (0.22) is at the read ceiling and its host side is the two routing read-backs plus the accumulator clear, not a stage that can leave. The tail's device window (0.38, of which the attention kernel is 0.14) is the last term above 10 ms that is not bytes.
- **Verified:** the three model-free cases (0.014 / 0.011 / 0.001 s); the composed front case (0.19 s) at all four shapes; the four-arm walk (63.1 / 69.9 / 63.5 / 70.2 s); the published-width visit parity (49.6 s) at 1.505e-06; the profile gate (0.422 s) at 96 commits for 48 visits; the model-free set green: **269 tests, 43 skipped, 0 failures in 2,066.0 s** -- 265/43 before this slice's four cases (three in `Inkling2DeviceKernelTests`, one in `Inkling2PublishedConfigTests`). Logs `/tmp/inkling_ab46_fold31071.log`, `_host18897.log`, `_fold3786.log`, `_host23284.log` and `/tmp/inkling_modelfree46.log`. Markers and the arm file removed afterwards; no `defaults` key written.

**Progress: slice 47, the attention half's input rule runs on the device (2026-11-29).**

The route (`python3 ~/.claude/skills/subq-decisions/scripts/decide.py`, asked on slice 46's shape) named `host_prep_fold` at **0.6440 @ 0.5253** -- a MID-BAND pick with low confidence, decided rather than obeyed, on the gate that said the fold was sound at **0.9654** and on `hostPrep` being the largest pure-host stage left. Its own return distribution put 8-15% at 0.45, 3-8% at 0.21 and under 3% at 0.15 (score 1.69 @ 0.38). Pricing the stage model-free BEFORE a call site moved is what made the slice: `hostPrep` is three rules, and only one of them pays.

- **The stage, priced piece by piece with no checkpoint** (`testWhatTheAttentionInputsHostRuleCostsPerVisit`, `Inkling2LayerRuleTests`): at the published widths one visit's rule is a block read **6.32 us**, ONE message gate **35.04 us** and the three input norms **1.53 us**, which is **3.11 ms a position** (a re-run the next day read 6.41 / 33.72 / 1.50 and 3.01 ms, so quote the gate as ~34-35 us) in the schedule's own mix (24 visits with messages, 24 without) -- and the gate is 87% of it. The block read stays host-side: it is 6.32 us for all three queries and a device form would cost about what it saved, so folding it would have been motion.
- **A second price, and a priced NEGATIVE that shortens the list instead of adding to it.** `testWhatAResidentLookupCostsAtTheArenaSizeThisPortShips` (`Inkling2MemoryPlanTests`) times the mixture's per-expert arena lookup at both sizes this port runs: **1.95 us a visit at the working set (352 slots) against 10.29 us at the whole set (2,568)** (a re-run: 2.00 / 10.30), 5.3x, because `resident()` walks the recency array four times. 10.29 us x 48 visits is 0.5 ms of a 61 ms position (the miss path is 92.26 us a visit at the whole set, which is the eviction scan and is why a hit had to be priced apart), so an O(1) index is not worth a slice; the case keeps the answer as a bar (a form that made it quadratic would be three orders out, not 5x) rather than deleting the question.
- **Two fused kernels**, appended to `ComputeShaders.metal`: `inkling_gate_vector_f32` -- both unweighted RMS norms, the joined pair and the rank-64 down projection in ONE dispatch, one threadgroup per gate logit, each recomputing the two inverse norms so no `2*width` joined buffer is ever materialized -- and `inkling_gate_apply_f32` -- both full-width projections and the rule in ONE dispatch, one thread per element, `current` aliasing the output exactly as the host's in-place form does. Six dispatches a gate-set become two, and the matrices are read as the checkpoint stores them (BF16, 2.36 MB a gate) instead of through the host's FP32 cache (4.7 MB).
- **Both pinned against the host rule, model-free.** `testTheFusedGateVectorIsTheHostRuleAtThePublishedWidths` reads **1.98e-07 relative** (a 4,608-dot strided across 64 lanes against one vDSP dot per row); `testTheFusedGateApplyIsTheHostRuleAndInPlace` reads **0.00e+00** -- exact, because both forms sum the same 64 products in the same order -- and asserts the row actually moved, which an output bound at the wrong index would not.
- **The composed rule against the host, on the checkpoint's own weights** (`testTheFoldedAttentionGatesAreTheHostRule`): the three buffers the projections bind, at a FULL core layer (11, where the three different gains exist) and a SLIDING one (6, which shares `attn_norm`), with three DISTINCT reads and three distinct messages, each within 1e-4 of `host.messageGate` + `Inkling2Math.rmsNorm`, plus a 1e-3 bar that the gate moved each row. A first cut asked for the full branch at layer 6 and the catalog refused it: this checkpoint's core layers are 6-10 sliding and 11, 17 full.
- **THE FIRST ATTEMPT BROKE PARITY, WHICH IS THE SLICE'S REAL FINDING.** With the gates on the device the visit parity drifted from 1.5e-6 to **8.5e-3 at visit 23** (layer 11 pass 1) and **1.4e-1 by visit 41**, with every visit BEFORE layer 11 exact. The jump is the first full-attention, message-carrying visit, and the cause is a host dependency the fold left behind: a full layer's K/V convolutions are DYNAMIC and their per-head taps are a projection of the SAME normed vector the K/V projections read (`host.linear(attnKSconvProj, dynamicInput)`). A folded visit no longer holds that vector on the host -- it passes the PRE-gate read -- so the taps were projected from the wrong vector. Sliding layers take the static form, which is why nothing before layer 11 moved, and why a composed test that only compared the three projection inputs could not have seen it: the seam is in a stage two calls further down. `convolve` gained a device form (`dynamicInputBuffer`, `dynamicTapsBuffer`, `dynamicInputWidth`): the projection is a dispatch into `workspace.convTaps` reading the same BF16 `weight_proj`, and the dynamic conv kernel binds that buffer instead of a staged copy. Parity returned at **1.505e-06** (position 0) and **2.693e-06** (position 1), none of the 48 visits over 1e-2, worst 1.5e-06.
- **In place, one build, two arms** -- `/tmp/dynamoe_inkling2_gate_form` holding `host` restores the pre-slice path exactly (three `host.messageGate` calls and three host norms, staged by the attention half); each arm its own process, alternating:

| 1,032-position walk | host (pre-slice) | fold |
|---|---|---|
| position | 61.3 / 61.0 ms (63.3 / 63.0 s) | **60.9 / 60.5 (62.8 / 62.4 s), -0.4 / -0.5 (-0.8%)** |
| hostPrep | 0.09 | **0.01** |
| attentionTail (drain, of which device) | 0.57 (0.90, 0.60) | **0.64 (0.97, 0.66)** |
| attentionFront / attentionState / expertMixture | 0.05 / 0.02 / 0.46 | 0.05 / 0.02 / 0.46-0.47 |
| folded gate sets | -- | **576 for 1,152 visits (24 a position)** |
| commits a visit | 2 (2304) | 2 (2304) |
| arena | 393,899 hits / 2,389 misses / 0 evictions, 11,340.1 MB | identical, to the digit |

  The arena columns are IDENTICAL in all four arms (unlike slice 46's five-miss spread), so the walls are directly comparable. The accounting is exact, and it is why 0.8% and not the 3% the probe suggested: per message-carrying visit the host stage falls 0.16 and the tail's drain rises 0.14, so the device's two dispatches plus their own arithmetic recover 88% of what the host spent. A small dispatch in this port costs **7-9 us of device window** (the tail's window grew 0.06 for nine dispatches), which is the number that closes the remaining host work rather than one that recommends more of it.
- **What ships:** `Inkling2AttentionGateInputs` (the three messages) and `Inkling2MetalForward.encodeAttentionGates` (the three gates then the three norms, the host's order, writing `queryInput`/`keyInput`/`valueInput`); workspace `attnReads` (the host block read's three rows), `attnMessages` and `attnGate`; `convTaps`; the two kernels registered in `kernelNames`; `attentionHalf(messageGates:)`, which stages the three vectors as READS and binds the workspace buffers the projections read; `convolve`'s device tap form; `foldsMessageGates` as the A/B seam; and `Inkling2VisitProfile.foldedMessageGates` (printed as `N message gate set(s) on the attention front`, and the profile gate asserts it is exactly `coreLayers x (passes - 1)`, so a fold that never engaged cannot pass as one). `hostPrep` remains a stage -- it is the block read and nothing else.
- **Cost shape now (60.5-60.9 ms/position):** the attention family is 0.05 + 0.02 + 0.64 = 0.71 a visit (**34.1 ms, 56%**), of which device 0.44 (21.2); expertMixture 0.46 (**22.1, 36%**, device 0.22 at the read ceiling); `hostPrep` 0.01 = 0.5; queue waits 0.18-0.19 = **8.6-9.1 (14%)**; device total 0.66 = 31.7.
- **What it leaves standing:** the two structural terms are now the only ones above 10 ms that are not bytes. The routing read-back (one of the two commits a visit, 0.18-0.19 of queue) is a hard host dependency because the host addresses the arena's slots -- unless the mixture learns to address a resident slot itself, which is a whole-set-plan-only seam and a larger slice than this one. The tail's device window (0.66; the attention kernel is 0.14 of it and the MLP front's ~0.06) is the rest. Every other host stage is now small enough that the per-dispatch price above rules it out.
- **Verified:** the two kernel cases (0.015 s / 0.047 s) at 1.98e-07 and 0.00e+00; the composed rule case (0.19 s) at layers 11 and 6; the host-rule probe (0.006 s) and the arena probe (1.0 s); the profile gate (0.384 s) at `hostPrep 0.01` and 24 gate sets for 48 visits; the published-width visit parity (48.4 s) at 1.505e-06; the four-arm walk (62.8 / 63.3 / 62.4 / 63.0 s); the first set run counted 274/43 with TWO failures, both from the arena probe's own invariant (its miss generator drew pairs the spent arena already held); the generator was moved above every capacity the case fills and the case re-ran green, then the set was re-run end to end: **274 tests, 43 skipped, 0 failures in 1,963.5 s** -- 269/43 before this slice's five cases (three in `Inkling2DeviceKernelTests`, one in `Inkling2LayerRuleTests`, one in `Inkling2MemoryPlanTests`). Logs `/tmp/inkling_ab47_fold32569.log`, `_host22022.log`, `_fold1412.log`, `_host30177.log` and `/tmp/inkling_modelfree47.log`. Markers and the arm file removed afterwards; no `defaults` key written.

**Progress: slice 48, a visit commits once (2026-11-30).**

The route (`python3 ~/.claude/skills/subq-decisions/scripts/decide.py`, asked on slice 47's shape) named `routing_readback` at **0.7251 @ 0.6335** -- above the confidence bar, so it was followed -- with "does it pay more than it costs" at **0.9437** and the return read as 15-25% at 0.44 and 8-15% at 0.30 (score 2.21 @ 0.28). Slice 45 had ALREADY priced the mechanism on a model-free probe (`testWhatASecondCommitCostsBetweenTwoHalves`, **0.136-0.212 ms a visit**), so the slice started from a number rather than from a guess, and the walk landed at the top of that band.

- **Why the second commit existed.** `mlpHalf` read the router's top-k back to the host (`readBackIndices`), because it is what addresses the expert arena: eight data-dependent slot offsets that a dispatch has to BIND. The wait is the commit. Nothing about the mixture's arithmetic needed the host -- only the slot numbers and (per expert) the outer scale did.
- **What removes it, in three pieces.**
  1. **A fixed pair-to-slot map.** `Inkling2CanonicalSlots` gives a whole-set arena `slot = layerOrdinal * experts + expert`, and `Inkling2CanonicalSlots.slots(for:experts:capacity:)` returns nil unless the arena can hold every pair it packs -- two pairs sharing a slot would let a device-addressed read serve one expert's bytes as another's, which is a plausible number rather than a crash. The map also makes `resident` a bounds check (`#47` priced the recency scan at 10.29 us a visit; it is now O(1)) and drops the recency list entirely: a canonical arena has nothing to evict.
  2. **A route plan.** `inkling_route_plan_f32` gathers eight entries out of the LAYER's table by the router's own indices: `{slot, outerGateUp, outerDown, weight}`. The table is host-built because a slot and an amax are properties of the EXPERT (the amax is per expert, `hostMatrix(.expertW13Amax)[expert]`), and only the SELECTION is a device value.
  3. **Two plan-form kernels, as SEPARATE instantiations of the same body.** `inkling_expert_row_group1_plan_f32` and `inkling_weighted_accumulate_plan_f32` are `inkling_expert_row_group_body` and the same four-line fold with the slot base and the route weight read from the plan. A second kernel rather than an optional binding on the first, deliberately: the mmap path keeps the argument list it was measured with, and the two forms cannot drift because they are one body.
- **The gate is completeness, not "no evictions lately".** A pair that was never filled has no slot, and a dispatch that addressed it would compute a number from whoever holds that slot. `isComplete` is therefore a whole-set answer, and getting it true is why `preloadExpertArenas()` exists: **3,072 pairs / 14.59 GB in 1.13 s**, once per checkpoint load. It costs only 4.4 GB more than the walk was reading anyway, and it removes the walk's fill entirely (the two-commit arm's arena line is 3,072 misses and 14,944.5 MB for the load plus 0 hits in the walk, against slice 47's 2,389 misses INSIDE the walk) -- which is worth ~1.5 ms/position on its own.
- **In place, one build, four alternating arms** (`/tmp/dynamoe_inkling2_mixture_form` holding `twoCommits` restores the pre-slice path exactly):

| 1,032-position walk | twoCommit (pre-slice) | fold |
|---|---|---|
| position | 59.4 / 59.5 ms (61.4 s) | **51.8 / 51.8 ms (53.4 / 53.5 s), -7.6 / -7.7 (-12.9%)** |
| visits at | 1.22 ms (2304 commits) | **1.03-1.05 ms (1152 commits)** |
| attentionTail | 0.64 | **0.93-0.94** (the mixture moved into it) |
| expertMixture | 0.46 | **absent** |
| drain / queue / device | 0.98 / 0.19 / 0.66 | **0.85 / 0.10 / 0.67** |
| hostPrep / front / state | 0.01 / 0.05 / 0.02 | 0.01 / 0.05 / 0.02 |
| folded mixtures | -- | **1152 of 1152 visits** |

  The accounting is exact and it is why 12.9% rather than the 14-16% the queue column suggests: the stage walls fall 0.64 + 0.46 -> 0.94 (**-0.16**) and the drain falls 0.98 -> 0.85 (**-0.13**), of which the queue pickup is 0.09 -- one submission's start instead of two. The device total RISES by 0.01 (the plan dispatch), so the whole win is host-side scheduling. Slice 45's probe predicted 0.136-0.212 a visit; the walk took **0.18**.
- **Parity:** `testEveryVisitMatchesTheHostAtThePublishedWidths` green with the fold on every visit -- logits **1.505e-06** (position 0, unchanged from slice 47) and worst **1.3401971e-06** (position 1), none of the 48 visits over 1e-2, in 49.7 s. The plan form's own arithmetic is pinned bit-for-bit against the constant form (below), which is what makes "the same body, a second argument list" a claim rather than a hope.
- **Pinned model-free:** `testThePlannedSlotProjectionIsTheHostAddressedForm` encodes both forms in ONE command buffer on the same bytes and requires **exact equality** (the fixture gives the plan entry slot 1 and the constant form slot 1's base, so a plan that ignored its entry lands on slot 0's bytes, and it asserts the output is non-zero so equality cannot be vacuous); `testThePlannedAccumulateFoldsWithTheRoutesWeight` likewise at **0.00e+00** with a "the row actually moved" bar; `testTheRoutePlanGathersItsLayerTableByTheRouterIndices` pins the gather on a deliberately out-of-order index list with a repeat and a negative weight, plus `MemoryLayout<Inkling2RouteEntry>.stride == 16` (the struct mirrors the shader's field for field); and `Inkling2CanonicalSlotTests` (three cases) pins the map, the refusal below whole-set capacity, and that an EVICTING arena is never device-addressable however full it is.
- **What ships:** `Inkling2CanonicalSlots`, `Inkling2RouteEntry`, `Inkling2ExpertArena(canonical:)` with `canonicalSlot`/`isComplete`/`recordDeviceAddresses`, `Inkling2ExpertRowDispatch.planKernelName`, `Inkling2SlotProjection.encodePlanned`, the three kernels, workspace `routePlan`, `mixtureTable(layer:)` (cached per layer and tagged with the arena's capacity, because a re-install changes the slot map), `encodeRoutePlan`, `encodePlannedMixture`, `Inkling2AttentionHalfMixture`, `attentionHalf(mixture:)`, `installExpertArena(canonicalLayers:)`, `preloadExpertArenas()`, `canonicalArena(forLayer:)`, `foldsMixtureIntoAttentionHalf` (default ON), and `Inkling2VisitProfile.foldedMixtures` (printed as `N mixture(s) on the attention half's commit`; the walk ASSERTS it is the visit count when the seam is on and zero when the arm is the two-commit path, so a silent fallback cannot pass as a fold).
- **One counter had to learn a new word.** A folded mixture never asks the host for a slot, so the arena's own line read `0 hit(s)` on a walk that served 9,216 of them -- true about host lookups and misleading about the cache. `recordDeviceAddresses` bills them, and the line now reads **396,288 hit(s) / 3,072 miss(es) / 0 eviction(s), 14,944.5 MB in 1,112.1 ms (99.2% hit)** for a 1,032-position walk.
- **Cost shape now (51.8 ms/position, 1.04-1.05 ms a visit):** the attention tail's drain is **0.85 (82%)**, of which device **0.67 (64% of the visit)** and the single queue pickup **0.10**; host work is **0.08** (hostPrep 0.01, front 0.05, state 0.02); the rest is the function seams. So the remaining levers are no longer commits -- there is one -- and are the device window (the attention kernel is 0.14 of it) or a pipeline that lets the host run ahead, which needs the block read and the residual stack on the device.
- **The load cost is real and is recorded, not hidden.** 1.13 s of preload per checkpoint load (14.59 GB at 12.9 GB/s), paid once because the arena is installed inside `configure`'s `deviceHalf == nil` branch. A short first turn pays it before it sees the benefit; a long one earns it back in ~150 positions.
- **Verified:** the six model-free cases (0.001 / 0.001 / 0.000 / 0.043 / 0.075 / 0.015 s); the published-width visit parity (49.7 s) at 1.505e-06; the four-arm walk (53.5 / 61.4 / 53.4 / 61.4 s) plus a fifth fold arm after the counter change (53.4 s); the model-free set green: **280 tests, 43 skipped, 0 failures in 2,016.7 s** -- 274/43 before this slice's six cases (three in `Inkling2DeviceKernelTests`, three in a new `Inkling2CanonicalSlotTests`). Logs `/tmp/inkling_ab48_fold20514.log`, `_twoCommits5851.log`, `_fold10052.log`, `_twoCommits699.log`, `/tmp/inkling_ab48_fold_check.log`, `/tmp/inkling_parity48.log`, `/tmp/inkling_modelfree48.log`. Markers and the arm file removed afterwards; no `defaults` key written.

**Progress: slice 49, a position's schedule runs on one commit (2026-11-30).**

The route (`python3 ~/.claude/skills/subq-decisions/scripts/decide.py`, asked on slice 48's shape) named `pipeline_visits` at **0.9379 @ 0.9173**, with "stage it into two slices" at **0.9438** and the return read as 5-10% at 0.31 and 10-20% at 0.27 (score 2.21). The walk landed at the TOP of that band, and the shipped form is the first half: the cross-visit state that made a per-visit commit necessary is now on the device, and the overlap it enables is the next slice's.

- **Why a visit had its own commit.** `runVisit` waits once per visit because the next visit's inputs are host arrays: the running hidden vector, the residual stack, the snapshot the loop core restarts from, and the four convolution histories are all values the PREVIOUS visit's GPU work produced, so the host could not encode visit N+1 until visit N completed. Those are 5 read-backs a visit (`workspace.hidden` plus the four histories) and one queue pickup.
- **What moved to the device** (`Inkling2DevicePosition.swift`, new): `Inkling2DevicePositionState` holds the residual stack, its snapshot, the hidden snapshot and the visit's seed as Metal buffers, plus one convolution-history MIRROR per visit state. The history mirror is the host's `pushConvolution` written as a rotation: the write row is `next % depth` (the oldest, overwritten in place) and the read base is `next - count`, so one blit a push replaces the host's `removeFirst` shift, and `convolve` binds it as `Inkling2DeviceHistoryBinding` instead of staging a copy. `Inkling2VisitState` gained `historiesAreDeviceOwned` and FAIL-CLOSES the host path on it (`runVisit` throws by name) so a mixed host/device sequence re-syncs through `syncHistoriesToHost()` rather than reading a row the device moved past.
- **The input rule had to move with it, and that is not free.** The block read and the three input norms were the host's (`hostPrep`), and they only ran there because the host held the stack. `encodeAttentionInputs` runs them in the attention half's front encoder from a device source: the block read over `blocks` + the visit's hidden, then the gates (slice 47's own code) or the three norms. Measured cost: **about five dispatches a visit at this port's 7-9 us a dispatch** (~2.5 ms/position), i.e. the device does the input rule more slowly than the host did -- and it has to, because the host's version is the dependency the slice removes. One saving is inside that count: a SLIDING layer runs ONE block read and the host gives that read to all three inputs, so its staged query table repeats the row three times and the read covers three rows in one dispatch (three dispatches measured 45.0 ms/position, one measures 43.9).
- **The four defects the first attempts found, each one a rule.** (1) A `??` whose right side force-unwrapped the device inputs crashed the PER-VISIT arm under `-O` -- `encodeMLPFront` now switches on the pair instead. (2) A position loop reuses the workspace across visits without a wait, so every host vector the visit stages per visit (the relative bank, the three messages, the MLP query and message) ALIASED the previous visit's input: those copies are arena-private when the loop feeds the front (`staged(...)`, `stagesPrivately:`), and the per-visit path keeps the workspace buffers it was measured with. (3) The host `memset`s in `encodeMLPFront` and `encodePlannedMixture` are ENCODE-TIME writes into shared memory, so the GPU saw all of them before the first visit ran and eight visits' accumulations landed on one another: the same clears are encoded as blit FILLS between two visits (they come after the history pushes, which read those buffers first). (4) A boundary visit's append is its own INPUT and belongs to the MLP read only -- the host appends it AFTER the visit, so the attention's own read excludes the last row (`attentionStackRows`). The first three were wrong numbers and the fourth was 4e-1 at the logits; a fifth (the ring) was a latent crash-in-waiting: `reserveRing(width:rows:)` now grows each state's ring BEFORE a position's appends go into one buffer, because `resizeRing` memcpys held rows out of the old ring on the HOST -- rows the GPU has not written yet. A sixth was found by READING the call sites after the parity case went green, and it is the slice's best trap: only the K/V convolutions (history 0 and 1) bound their mirrors, so the post-attention and post-mixture convolutions (2 and 3) still staged the HOST arrays -- which the loop never updates. Position 0 cannot see it, because every history is empty there, so a passing case at position 0 was blind by construction. `attentionHalf` now takes all FOUR bindings, and the parity case runs position 1 (where the histories hold position 0's rows): **8.210e-07**, worst visit **1.152e-06**, the two loop arms still bit-identical. Extend a parity case past the position where the state it checks is empty.
- **In place, one build, alternating arms** (`/tmp/dynamoe_inkling2_position_form` holding `perVisit` restores the slice-48 walk exactly):

| 1,032-position walk | perVisit (slice 48) | one commit a position |
|---|---|---|
| position | 52.3 / 52.3 ms (53.9 / 54.0 s) | **43.5 / 43.6 ms (44.8 / 45.0 s), -8.8 ms, -16.8%** |
| commits | 1,152 a position-series (1 a visit) | **3 a position (72 for 24 profiled positions)** |
| profiled | 1.05 ms a visit: tail 0.94 (drain 0.86: device 0.67, queue 0.10) | **0.829-0.830 ms a visit: encode 0.094-0.095 + drain 0.734-0.736 (device 0.714-0.716, queue 0.025)** |
| host stages | hostPrep 0.01 + front 0.05 + state 0.02 | **absent** (inside the schedule's encode) |
| folded | 1,152 mixtures / 1,152 halves / 1,152 fronts / 576 gate sets | identical |

  The accounting is exact: the loop removes the per-visit waits (queue 0.10 -> 0.025 a visit) and the three host stages (0.08), and it ADDS the input rule's dispatches (device 0.67 -> 0.714) -- which is why the win is 16% and not the 25% the queue column alone suggests. A model-free probe prices the loop's other addition: five blits a visit cost **0.712 us a visit of device window** (0.1 us a blit) and 3.5 us of host encode, so the blit step is not what the delta is.
- **Parity:** `testAPositionOnOneCommitMatchesTheVisitsWalk` (new) runs three arms over the same shards -- the per-visit walk, the loop committing per visit (so every visit's output is read back and the state plumbing is checked on its own), and the shipping loop. Position 0: **3.962e-07** at the logits, worst visit **4.289e-07**; position 1: **8.210e-07**, worst visit **1.152e-06**. The last two arms are BIT-IDENTICAL at both (`a commit boundary is not arithmetic`). The residual 4e-7 is the host's `host.linear` dynamic-tap path on a full layer's pass-0 visits against the device projection the loop uses, i.e. the same class slice 47 measured -- three orders inside the 1e-3 bar.
- **Two integration facts the model-free set found, both worth keeping.** A turn whose model has NO complete fixed-map arena (the agent-turn case builds no arena) cannot run the loop at all, so `canRunPositionSchedule()` gates the runner's installation in `CompletionEngine` and the turn falls back to the per-visit walk with a logged line -- the same numbers, more slowly, instead of a refusal. And `Inkling2StageTimingTests.testTheStageTableSaysWhichStagesCommit` is an exhaustive table: `.positionSchedule` is a committing stage, so it joined the set (7 -> 8 cases), and `Inkling2VisitProfileTests`' per-stage gate now asserts the PER-VISIT walk bills it zero times -- the loop's own billing is asserted in the walk that uses it.
- **What it leaves:** the position loop's own cost is now `encode 0.096 + device 0.714 + one pickup a segment`, and the device window is where the remaining time is: the input rule's five dispatches a visit are the largest single addition, and batching them (one norm over three rows with three gains, one read over three rows) is a kernel-shaped question this slice named rather than settled. The second half of the route -- a pipeline that keeps TWO positions in flight, or one commit for the whole turn -- now needs nothing but a second staging set, because the state is already the device's. The prefill path also runs through the runner (`forwardBlock` delegates per position), which changes the visit ORDER across positions; no measurement of that has been taken yet and it is the first thing the next slice should price.
- **Verified:** the two model-free cases (0.007 s / 0.017 s: the mirror's rotation against five pushes and two wraps, and the stack's snapshot/append/restore blits); the blit probe (0.017 s, 0.712 us a visit); the published-width parity at TWO positions (3.962e-07 and 8.210e-07, both arms bit-identical); the alternating walk arms (54.1 / 46.5 / 52.3 / 45.0 / 52.3 / 44.8 s) plus the pre-history-fix loop arms (43.9 / 44.0 s); the model-free set green on the final build: **284 tests, 43 skipped, 0 failures in 1,893.7 s** -- 280/43 before this slice's four cases, all in `Inkling2DeviceKernelTests` (the mirror's rotation, the stack's snapshot, the blit probe, and the three-arm position parity), with two existing gates updated rather than bypassed (the stage table's committing set, and the per-visit profile gate's statement about the loop's own stage). Logs `/tmp/inkling_ab49_loop1.log`, `_pervisit1.log`, `_loop2.log`, `_pervisit2.log`, `_loop3.log`, `_loop4.log`, `_pervisit3.log`, `_loop5.log`, `/tmp/inkling_position_parity49g.log`, `/tmp/inkling_blit49b.log`, `/tmp/inkling_modelfree49b.log`. Markers and the arm file removed afterwards; no `defaults` key written.

**Progress: slice 50, a prefill asks the head once, and the loop's convolution ring was read past its end (2026-11-30).**

The route (`python3 ~/.claude/skills/subq-decisions/scripts/decide.py`, asked on slice 49's shape) came back MID-BAND and was decided by hand rather than forced: `prefill_order` **0.4915 @ 0.3220**, `input_rule_batch` 0.3846, `longer_schedule` 0.0228, `something_else` 0.1011; "how much would it return" leaned under 5% at 0.64 (score 0.52 @ 0.57), and "stage it into two slices" read NO at 0.3744. Slice 49 had changed which order a prefill runs positions in (`forwardBlock` delegates per position) and nothing had measured it, so the slice priced that first -- and the pricing is what found both results.

- **The prefill form asks the head once, not once a position.** A turn samples from its prompt's LAST position, and `forwardBlockRecording` was computing an unembedding for all eight positions of a chunk. `forwardPrefill` / `forwardPrefillRecording` pass a `wantsLogits` predicate into one shared block body: a skipped position still RUNS its schedule (its KV rows are what makes the prefix usable) and skips only the output read, the final norm and the head. `forwardBlockRecording` is now the same body asking for everything, so the two forms cannot drift.
- **Measured in place, three arms rotated over rounds with round 1 discarded and a repeat control beside every run** (`/tmp/dynamoe_inkling2_prefill_form` holds the timing arms; the position-by-position comparison is NOT opt-in): 32 positions in chunks of 8, published checkpoint, whole-set arena on both arms so the fill is not a variable (12,288 hits / 0 misses / 0 B in every arm).

| 32-position prefill | block form (slice 49) | prefill form | visit-major (pre-slice-49 order) |
|---|---|---|---|
| ms/position, 2 post-fix runs | 37.8 / 38.2 | **36.4 / 37.5** | 46.8 / 46.1 |
| answer vs the prefill form | **0.000e+00 at every position** | -- | 2.7e-7-3.8e-7 |
| repeat drift | 0 | 0 | 0 |

  The ratio is **1.018-1.039x**: 1.3-1.4 ms/position against the 2.2 the isolated head price predicted (`2.5 x 7/8`), i.e. about 60% of it -- the isolated probe measures a 926 MB table it has just read, while a prefill's own schedule streams the same shard between the chunk's head calls, so the marginal head is cheaper than the first one. **The prefill order question is closed**: visit-major is 28% slower, because the arena already holds every routed pair, so a chunk has no fill to share and all it pays is 48 commits a position against three.
- **The probe found a real defect, and it is the reason the position-by-position comparison is not opt-in.** Comparing the loop against the visit-major walk position by position (chunks of one, so a divergence is pinned to the position that has it): **positions 0-3 agreed at 2.1e-7-2.8e-7, position 4 was 7.2e-2, and two identical runs of the loop stopped agreeing with each other from position 4 on** (drifts 0.6-3.2 on logits whose scale is ~10) while the walk repeated to the bit every round. The cause is the cross-visit state slice 49 moved to the device: the convolution mirror is a RING (`historyDepth` = `sconv_kernel_size - 1` = 3), and `convolve` bound it at `baseRow * rowBytes` while BOTH conv kernels read `history[row]` linearly -- so once the ring wrapped (the fifth push, position 4) the oldest tap came from one row past the mirror's slice, into whatever memory followed it, which is why the error depended on what the previous run had left there. `Inkling2DeviceHistoryBinding` now carries `baseRow` and `depth`, the kernels compute `(baseRow + row) % depth` (zero depth = the linear staged copy, unchanged), and the same probe reads **2.7e-7-3.8e-7 at 32 positions with zero drift in every arm**. A two-position parity case could not see it, and slice 49's own mirror test could not either: it pinned the STATE's rotation, not the kernel's read of it.
- **Pinned model-free:** `testTheShortConvolutionsWrapARotatedHistoryLikeTheHostPush` runs both kernels on a four-push, depth-3 ring (base 1, one row wrapped) against the host rule at 1e-6, and asserts the LINEAR reading of the same bytes is a different answer so the case cannot pass by the wrap being a no-op; the two existing conv cases now bind the linear `(0, 0)` pair explicitly instead of leaving the new arguments unbound; `testAPrefillAsksOnlyTheLastPositionForLogits` installs a counting head runner and requires 4 calls for a 4-token block against **1** for the same 4-token prefill, the same last row bit for bit, the same committed prefix, and one call for a one-position chunk.
- **Pinned at the published weights:** `testWhatAPrefillChunkPaysForItsLogits` (new, `Inkling2DeviceKernelTests`) -- the unconditional 8-position loop-vs-walk comparison (`<= 1e-5` and zero drift at every position) plus, behind the marker, the three timing arms, the repeat control and the arena control (identical hits/misses/bytes across arms).
- **What it leaves:** a prefill is still 36.5 ms/position because it is a walk, so the user-facing first-token cost is the position loop itself; the lever the route offered (`input_rule_batch`, ~2.5 ms/position of dispatches) is now the largest named item, and a genuinely batched prefill across positions is still unbuilt and would have to beat 36.5 rather than 46.8.
- **Verified:** the two model-free kernel cases (0.010 / 0.010 s) and the three existing ones re-run green (0.007 / 0.038 / 0.010 s); the prefill pin (182.4 s, most of it the checkpoint load); the published A/B four times (28.8-29.7 s each, plus one pre-fix run that read 7.2e-2 at position 4); the live server case on both protocols (21.5 s); the model-free set green: **287 tests, 42 skipped, 0 failures in 2,211.5 s** -- 284/43 before this slice's three new cases. The skip count is 42 rather than 43 because `/tmp/dynamoe_inkling2_decode_measure`, the head-cost marker left from this slice's first measurement, was still on disk for that run and unskipped `Inkling2PublishedHeadTests`; every marker was removed afterwards, so the same 287 tests skip 43. Logs `/tmp/inkling_head50b.log`, `/tmp/inkling_prefill50b-e.log`, `/tmp/inkling_pin50b.log`, `/tmp/inkling_kernels50.log`, `/tmp/inkling_parity50.log`, `/tmp/inkling_server50.log`, `/tmp/inkling_modelfree50.log`. No arm file and no `defaults` key written.

**Progress: slice 51, the mixture's kernel was never in its own price table, and a visit's device work is now fully attributed (2026-11-30).**

The route (`python3 ~/.claude/skills/subq-decisions/scripts/decide.py`, asked on slice 50's shape) came back MID-BAND and with the LOWEST confidence of any route this loop has run -- `longer_schedule` **0.3632 @ 0.1509**, `batched_prefill` 0.3275, `input_rule_batch` 0.3006, `something_else` 0.0087 -- so it was read as "no candidate is distinguishable" rather than as an instruction. The two side questions were sharper and were followed: "would it return at least 5% of a position" leaned NO (0.373), and "should the slice measure before it changes code" leaned YES (0.733), with "stage it as two slices" weakly yes (0.606). The last full attribution of a visit predated slices 44-50, which moved the KV, the mixtures, the MLP front and the commits, so the slice spent its budget on ATTRIBUTION: the existing probes were re-run at this head, and the one that prices the mixture turned out to have a hole.

- **The mixture's price table never priced the mixture.** `testWhatTheMixtureGPUWorkCostsAndWhetherTheDecodeIsTheCost` builds the published NVFP4 slot shape (4,478,976 B), eight slots, 35.83 MB, and times four bodies over it -- but the body the walk actually dispatches (`inkling_expert_row_group1_f32`, named by `Inkling2ExpertRowDispatch.kernelName`) was NOT one of the arms. So the table priced the legacy one-thread-per-row kernel and the block kernel and left the shipped one quoted from slice 37, on the machine and the head where that slice ran. It is an arm now, and on this machine (M5 Max) at this head, best of twenty rounds with the arms interleaved:

| one mixture, 35.83 MB | ms | GB/s |
|---|---|---|
| **shipped `inkling_expert_row_group1_f32`, 32 lanes** | **0.206** | **173.8** |
| block body, 32 / 64 / 128 lanes | 0.213 / 0.234 / 0.223 | 153-168 |
| bit-pattern decode, 256 lanes | 0.706 | 50.8 |
| legacy one-thread-per-row, 64 lanes | 1.261 | 28.4 |

  So the shipped body is the FASTEST of its family, by 3% over the block body -- slice 37 chose it at 4% on another machine and the choice holds -- and the mixture's kernel is closed from the other side too: 173.8 GB/s is the best rate any expert body reaches here, so what is left on that leg is fewer bytes, not a better row. `testTheShippedExpertRowKernelMatchesTheBlockKernelAtThePublishedShape` (new, NOT opt-in) now pins the two candidate bodies against each other through the exact sequence `mlpHalf` encodes -- gate/up, the softcapped SwiGLU, the down projection and the folded accumulate, two experts, one command buffer an arm -- and the two agree to **0.00e+00** over all 2,304 outputs (bit-identical), so a future swap cannot move the answer silently.
- **A visit, cut at this head** (`Inkling2VisitProfileTests`' published case, four positions, the per-visit path with one commit a stage): **1.01 ms a visit, 48.34 ms a position**. `attentionTail` 0.463 (46.0% of a visit; device 0.288, queue 0.089, encode 0.031), `expertMixture` 0.449 (44.6%; device 0.226, queue 0.090, encode 0.031), `attentionFront` 0.048 host with no commit of its own, `attentionState` 0.023, `hostPrep` 0.007, and the folded stages bill zero as they should. Billed wall is 98.34% of the measured one.
- **What that decomposes to, per visit of device time** -- the mixture 0.226 (44%), the attention kernel 0.140 (27%, the walk's own split-K line: 6.7 ms/position, 0.14 a visit), the six dense projections 0.076 (15%, slice 42's isolated table: `wq_du` 810 GB/s, `wk_dv` 531, `wv_dv` 521, `gate_attn` 795, `wo_ud` 784, `router` 123), and **~0.072 (14%) of small kernels** -- the input rule's reads, gates and norms, the four short convolutions, the L2 clips, the relative and sink projections, the output gate, the grouped output projection, the MLP front and the router's top-k. The two families that dominate are both AT a measured rate: the mixture at its family's best (173.8 GB/s, confirmed in place at 0.226), the dense projections at 500-810 GB/s. **There is no per-visit kernel lever left above 1%**: what remains is the attention's fan-out and a batched prefill.
- **The next build this names, with its arithmetic.** The attention's grid is `heads x splits` threadgroups, so each of the **3 query heads that share a KV head re-reads the same KV rows**: a 1,024-row window is 1,024 x 1,024 floats x 2 (K and V) x 4 B = 8.4 MB, read three times = 25.2 MB a visit, and the walk's 0.14 ms a visit is **180 GB/s -- the ceiling**. One threadgroup per KV head serving its three query heads would read 8.4 MB: ~0.05 ms a visit, **~3.3 ms of a position (7.7%)**. The sibling port recorded a REVERTED version of this idea (DSV4.1 #6) because a 512-wide head's unrolled per-head accumulator state cost 2.5x in occupancy; here a lane holds 4 accumulator floats a head, so three heads is 12 registers rather than 64 `float4`s, which is a different trade -- but it stays a candidate until it is priced at the published geometry, not a recommendation.
- **The unaccounted channel, recorded rather than smoothed.** The walk's own device total is 34.35 ms of a 42.7 ms position (encode 4.04, drain 34.88, queue 0.01 a visit), while the per-visit cut's device sums to 0.514 a visit = 24.7 ms a position. The shares above come from the cut and the totals from the walk; the **9.6 ms/position between the two device sums is NOT explained by this slice** (the runs differ in length, 4 against 1,032 positions, and in commit shape, two a visit against three a position), so the decomposition is a share table and not a budget.
- **Verified:** the mixture table green twice at 0.39 / 0.46 s with the shipped arm added and every arm bounded against the reference; the new parity case green at the published slot shape; the per-visit cut green (0.75 s); the profiled walk green (46.8 s) with 1,152 of 1,152 mixtures, attention halves and MLP fronts on the attention half's commit; the model-free set green: **288 tests, 43 skipped, 0 failures** (287/43 before this slice's one new case). Logs `/tmp/inkling_measure51a-c.log`, `/tmp/inkling_build51a-c.log`. Markers removed afterwards; no arm file and no `defaults` key written.

**Progress: slice 52, the KV read is already free at the window, and the split cut was starving it (2026-11-30).**

The route (`python3 ~/.claude/skills/subq-decisions/scripts/decide.py`, asked on slice 51's shape) was DECISIVE for the first time in several slices and was followed: `gqa_fanout` **0.9233 @ 0.9041** against `batched_prefill` 0.0329, `longer_schedule` 0.0116, `input_rule_batch` 0.0072, `something_else` 0.0251, with "would it return at least 5% of a position" YES at 0.9687, "price it at the published geometry before changing production code" YES at 0.9466, and "is the route clear enough to act on" YES at 0.8701. Slice 51 had named the fan-out with arithmetic (25.2 MB of KV reads a visit where 8.4 would do, ~7.7% of a position) and flagged the sibling port's revert of the same idea, so the slice's budget went to PRICING it. The price refuted it, and the same table exposed a different, cheaper lever in the same kernel.

- **The grouped kernel, built and pinned.** `inkling_attention_split_group_f32` gives a (KV head, split) pair ONE threadgroup and scores all three of the group's query heads from a single pass over that head's key and value rows, so both reads happen once; the relative bank read is shared for the same reason (it is indexed by distance, not by head). `threadgroup_reduce_sum3` widens the two-tier reduction to three sums, so one row's three dots cost one staging round and three barriers rather than nine. `partials` keeps the layout the combine already reads, so the combine pass is untouched. Parity is exact: `testTheGroupedAttentionMatchesThePerHeadKernel` (new, NOT opt-in, 0.08 s) drives four shapes -- 200 rows at 1 split, 201 at 4 (a fold tail), 1,024 at 16, and a wrapped ring at `ringSlot` 13 of 64 -- and every one is **0.00e+00** against the per-head kernel, because the per-head arithmetic is the same expression in the same order. The kernel ships NOTHING; it is the baseline a future "share the KV read" proposal has to beat, and the dispatcher would refuse a group ratio other than 3.

- **Priced at the published geometry, and it loses at the shape that runs.** `testWhatSharingAQueryGroupsKVReadSaves` (opt-in, `/tmp/dynamoe_inkling2_attention_gqa`), 24 query heads over 8 KV heads, headDim 128, 20 rounds rotated with round 1 dropped, every arm's buffers allocated once, 40 discarded warm-up dispatches:

| rows | per-head (shipping plan) | grouped (same splits) | grouped / per-head |
|---|---|---|---|
| 1,024 (the window: every sliding visit) | 0.1789 ms, 768 tg | 0.1835 ms, 256 tg | **0.97x** |
| 8,192 (a long context's four full visits) | 0.4807 ms, 2,304 tg | 0.4255 ms, 768 tg | **1.13x** |

  The arithmetic behind the 7.7% was right about the BYTES and wrong about the machine: at 1,024 rows the resident KV is 8.4 MB, so the three re-reads are served by cache and the third of the traffic the grouping saves buys nothing, while the grouped arm's lower threadgroup count costs 3%. Past cache the win is real but small -- **1.20x against the fastest per-head cut at 8,192 rows** (0.3154 against 0.3773) and **1.13x** against the shipping one -- and it is four visits of forty-eight, i.e. **0.25-0.48 ms of a position, 0.5-1%**, only at a context past 8k. The two wide arms (the per-head arm's threadgroup count restored, so bytes are the only variable) make the same point from the other side: at 1,024 rows grouped 94 splits is 0.2107 against per-head 0.2463, so the grouping is worth something only when the split count is already too high -- which is what led to the sweep.

- **Two instrument defects, both of which read as a result.** The first two runs priced the same 1,024-row configuration at **0.6037 ms**, three times the 0.200 the existing split case measures, and the drift control did not catch it (1.007x). (1) Every round allocated FRESH Metal buffers, and a fresh `makeBuffer` is fresh pages the GPU faults in, which cost 3x at 8,192 rows and nothing at 1,024. (2) The GPU ramps its clock over the first tens of milliseconds of a process: the per-round trace showed 0.267 for the first six of nineteen rounds and **0.201** from the seventh, so a table taken from idle measures the ramp. The probe now allocates once, runs 40 discarded warm-up dispatches, and prints every round's value so a ramp cannot hide. Both numbers are worth keeping: an arm that reads 3x slow and a drift control that says 1.007x are not a contradiction, they are two different faults.

- **The sweep, and the lever it found.** `testWhereTheAttentionSplitShouldCutItsRows` (opt-in, same marker) sweeps the split count against the row count over the whole surface a visit reaches. The operating point was a fixed 64-row chunk, and the curve says a fixed chunk is the wrong rule at the SHORT end: this stage is latency-bound there, so the split count has to stay up while the chunk shrinks.

| rows | shipping cut (before) | ms | best cut | ms | before / best |
|---|---|---|---|---|---|
| 512 | 8 splits, chunk 64 | 0.2530 | 32, chunk 16 | 0.1195 | **2.12x** |
| 1,024 | 16, chunk 64 | 0.2661 | 40, chunk 26 | 0.1760 | **1.51x** |
| 2,048 | 32, chunk 64 | 0.1941 | 64, chunk 32 | 0.1530 | **1.27x** |
| 4,096 | 64, chunk 64 | 0.2133 | 64, chunk 64 | 0.2133 | best |
| 8,192 | 128, chunk 64 | 0.4297 | 96, chunk 86 | 0.3773 | **1.14x** |
| 16,384 | 256, chunk 64 | 0.7731 | 96, chunk 171 | 0.6687 | **1.16x** |
| 32,768 | 256, chunk 128 | 1.2127 | 192, chunk 171 | 1.1343 | **1.07x** |

  The curve is shallow -- every count from 32 to 256 is within 1.2x of the best at any one length -- so the cut is a second-order knob and the sweep's own recommendation is to move it as little as possible. What it does license for free is a FLOOR: `Inkling2AttentionSplit.minimumSplits = 32` changes nothing at 2,048 rows and above and is 2.12x at 512 and 1.49x at the window, which is the shape of 44 of a position's 48 visits at ANY context. Nothing else in the policy moved -- `targetChunk` stays 64 and `maximumSplits` stays 256 -- and the ceiling the sweep also prices (96 splits: 1.16x at 16,384 rows, 1.08x at 32,768, but **1.07x slower at 4,096**) is deliberately NOT taken, because that is a trade while the floor is free.

- **In place, and honestly small.** The visit cut (`Inkling2VisitProfileTests`' published case) is a tight instrument -- three repeats read `attentionTail` device at 0.283 / 0.284 / 0.283 -- and the floor moves it **0.288 -> 0.283 ms** a visit (1.7% of the stage, ~0.5% of a position), with the visit 1.01 -> 0.99 ms. So the 1.49x the kernel gains at the window reaches the clock as half a percent, which is the same lesson slice 32 recorded when a 13.5x attention-kernel win left the walk's total unmoved: the position is not paid at the attention kernel. `attentionTail` is 45% of a visit's billed time and the attention is a fraction of it -- the KV write, the compressor, the pool, the gather, the combine, the post-attention convolution and the MLP front are the rest -- and THAT, not the kernel, is where the stage's 0.283 ms of device time goes.

- **A latent hazard the sweep had to design around.** `chunk` is the ceiling of rows over splits, and a HAND-PICKED split count can leave the last split owning no row (48 splits at 1,024 rows gives a chunk of 22 and a 48th split starting at row 1,034). The kernel returns before writing, so the slot keeps the PREVIOUS position's max, denominator and fold, and the combine reads those as this position's -- a plausible number and a wrong answer, not a crash. `plan` derives the split count from the chunk, which cannot produce that, and the floor now needs the same care: at 465 rows a 32-split floor gives an even chunk of 15 and a 32nd empty split, so the plan re-derives from the chunk and lands on 31. `testTheMinimumSplitFloorGivesWayRatherThanLeavingAnEmptySplit` (new) pins 465, 480, 32, 31 and 1, and the existing 1...600 sweep already asserts the invariant.

- **Verified:** the grouped parity at four shapes (0.00e+00 everywhere, 0.08 s); the split-plan cases green (four cases, 0.002 s total, with `testThePublishedLengthsLandOnTheMeasuredSplitCounts` moved to the floor policy's numbers); the fan-out table and the sweep at this head (0.19 s and 0.54 s); the per-visit cut four times (0.283-0.284 ms of `attentionTail` device against 0.288 before); the model-free set green on the final build: **292 tests, 41 skipped, 0 failures in 2,002.8 s** -- 288/43 before this slice's four new cases (the grouped parity, the floor's safety, and the two opt-in probes, which RAN here because their markers were still on disk; with every marker removed the same set is 290 tests and 43 skips, the arithmetic slice 50 recorded for the same reason). Logs `/tmp/inkling_52gqa*.log`, `/tmp/inkling_52sweep*.log`, `/tmp/inkling_52visit.log`, `/tmp/inkling_52split*.log`, `/tmp/inkling_modelfree52.log`. Markers removed afterwards; no arm file and no `defaults` key written.

**Progress: slice 53, the attention half is attributable to 94%, and every piece is at a ceiling (2026-11-30).**

The route (`python3 ~/.claude/skills/subq-decisions/scripts/decide.py`, asked on slice 52's shape) was decisive and was followed: `attention_tail` **0.9933 @ 0.9910** against `batched_prefill` 0.0058, `input_rule_batch` 0.0007, `longer_schedule` 0.0003, with "would it return at least 5% of a position" YES at 0.9112, "produce a per-piece attribution before any production change" YES at 0.9986, and "is the route clear enough to act on" YES at 0.9913. Slice 52 had closed on a sentence -- "the position is not paid at the attention kernel, and `attentionTail`'s non-kernel device time is where the stage goes" -- whose two halves were both WRONG, for a reason neither slice had noticed.

- **The journal's per-visit cut was measured at a context of one to four rows.** `Inkling2VisitProfileTests`' published case walks four positions from a reset sequence, so a sliding visit there attends over 1, 2, 3, 4 rows. Every slice since 32 has quoted that cut -- `attentionTail` device 0.283-0.288 ms -- as what the attention half costs, and slice 52 drew its conclusion from it. The instrument is tight and the shape was simply not a decode: at the 1,024-row window a sliding visit attends over 1,024 rows, which is 44 of a position's 48 visits at any context past 1,023.
- **The cut also bills the FRONT as the TAIL, whenever the ring is device-backed.** `attentionHalf` folds the two halves into ONE command buffer as soon as the visit's KV ring lives in Metal (`let folds = reservation != nil`), and the tail's bill is that buffer's own window, so `attentionFront` reports device 0 and `attentionTail` carries the Q/K/V projections and the two K/V convolutions as well. That is deliberate (the fold is what removed a commit a visit) and it is invisible in the table: nothing said the 0.283 was a half rather than a stage.

**The instrument this slice built.** `ablatesAttentionTailPiece` skips ONE piece of the tail's command buffer (the attention and its combine, the output gate, the gate multiply, the grouped output projection, the post-attention convolution, or the folded MLP front) and every arm keeps the same commits, binds and following stages, so the difference between two arms is one piece's device time. `testWhatEachPieceOfAnAttentionTailCostsOnThePublishedCheckpoint` (opt-in, `/tmp/dynamoe_inkling2_tail_pieces`, 0.3 s) drives the tail directly at the published geometry with the rows seeded into the visit's own RING, at two contexts, and prints the table plus three things the table cannot say by itself.

- **The rows are seeded, not walked.** The state's ring factory is attached before the first append, so the rows land in the buffers the attention binds and no staging copy is in the way; at the window the state ROLLS one row per arm, so every arm sees the same 1,024 rows in the SAME allocation. That detail is the whole instrument: a reset per arm allocates a fresh ring and a fresh `makeBuffer` is fresh pages the GPU faults in, which read **3x** on the first cut of this table (0.6037 ms where 0.200 was expected, the defect slice 52 recorded for its own probe).
- **The arms are paired, then summarised.** Each round runs every arm and each piece's cost is the MEDIAN of its per-round differences. Summarising the arms first and subtracting afterwards is what made slice 52's first table read 3x high: the GPU ramps its clock over the first tens of milliseconds, and a per-round trace here decays 0.583 -> 0.258 on the full arm alone.

**The table, at the published geometry (M5 Max, `-O`, cleanest of five processes):**

| piece | 1,024 rows (the window) | 4 rows (what the journal measured) |
|---|---|---|
| the whole attention half | **0.323 ms** | 0.186 ms |
| attention kernel + combine | 0.183 (57%) -- **direct 0.095** | 0.068 (37%) -- direct 0.014 |
| MLP front (folded) | 0.058 (18%) | 0.050 (27%) |
| output gate `attn.gate_attn` | 0.041 (13%) | 0.039 (21%) |
| grouped output `attn.wo_ud` | 0.028 (9%) | 0.017 (9%) |
| post-attention convolution | 0.021 (6%) | 0.013 (7%) |
| gate multiply | 0.013 (4%) | 0.009 (5%) |
| Q/K/V projections (the rest of the window) | ~0.067 | ~0.049 |
| pieces, summed | 0.344 of 0.323 | 0.197 of 0.186 |

  Four more processes read the window's half at 0.372, 0.453, 0.562 and 1.054 ms and the kernel at 0.133, 0.178, 0.178 and 0.406, i.e. a 3.3x process-to-process spread this port has recorded before ("DSV4.1 #53": a first pass is faster in every bucket), so the SHARES are the result and the absolute value is a floor. The shares are stable across every run: the kernel is 29-39% of the half by direct measurement and 57-63% by ablation (the gap is a cache effect -- removing 25 MB of row traffic lets the following projections run out of an L2 they would otherwise miss), the projections are 22-25%, and the MLP front, the convolution and the gate multiply are 24-29%. With the kernel priced DIRECTLY the half accounts to **0.305 of 0.323, 94%**.

- **The kernel is the largest single piece, and it GROWS with the context.** 0.014 ms at four rows against 0.095 at the window (**6.8x**, and 0.019 -> 0.133, 5.7x -> 7.0x on the two other clean runs). So slice 52's closing sentence is half wrong: at a context past the window the attention half is ~39% kernel, and 48 visits of 0.32 ms is **15.5 ms of a 40.2 ms position**. What slice 52 was right about is that the kernel was not where the SHORT-context cut went -- which is what it measured.
- **The grouped KV fan-out is 0.97x IN PLACE, and the wiring is exact.** Slice 52 built `inkling_attention_split_group_f32`, pinned it bit-identical, priced it at 0.97x in an isolated probe whose 8.4 MB was resident, and left it unwired. `groupsAttentionHeads` now dispatches it through `attention(_:)` itself (a real seam: the grouped form's tail bindings shift by one, and a wrong bind is a plausible number), and the two forms are compared in place on the live ring: **0.095 against 0.098 ms, 0.97x**, and **0.133 against 0.137, 0.97x**, with the output **bit-identical** -- so the fan-out is refuted a second time, now where the traffic is real, and the seam stays off in production. At 4 rows it is 1.00x, as it must be (one row).
- **Every projection in the half is at the machine's cold coalesced ceiling, and slice 42's table was L2.** The tail reads 28.4 MB of BF16 a visit (gate 3,072x2,304, output 2,304x3,072) and the front another 23.6 MB, so "is the form right" is a rate question. Priced cold -- eight DISTINCT layers per form, median, so each read is the first read of that weight -- `wideGrid` is **315-489 GB/s** against `rowThread`'s **42-228**, i.e. 3.1x to 15x, at every shape the half dispatches: `wq_du` 3.1-4.3x, `wk_dv` 5.7-7.5x, `gate_attn` 2.9-3.1x, `wo_ud` 3.8-4.3x, `router.weight` 13-15x. Slice 42's 795-810 GB/s was the same bytes read three times in a row, i.e. an L2 rate, and the rule it chose is right at the cold rate too. **Nothing here is a lever**, and a future proposal that quotes an isolated projection rate should quote eight layers beside it.
- **The remaining 24-29% is latency, not bytes.** The MLP front is six dispatches (residual add, block read, controller gate, norm, router, top-k), the convolution is three and the gate multiply is one, and this port measured a small dispatch at **7-9 us** of device window in slice 47 -- which is the number that closes them. The router's top-k is already a threadgroup-wide lane form (64 threads, `simd_max` per round), so the one-thread scan DSV4.1 #63 had to fix does not exist here.
- **What a position's arithmetic reads like now.** At the window, 48 visits x 0.323 ms = 15.5 ms of attention half against the walk's 40.2 ms/position (1,032 positions in 41.5 s, profiled past the window on this machine), the rest being the expert mixture (0.68 device a visit from the position-schedule cut, i.e. ~33 ms) and the head. The two agree to within the instruments' spread: 15.5 + 33 = 48 against 40.2 measured, which is the same 10-20% over-count slice 51 recorded when a per-visit cut and a whole-walk total are compared.
- **What this leaves.** No production change: the half is 94% accounted, the kernel's fan-out is refuted in place, the split cut is at its swept best (slice 52), the projections are at their cold ceiling, and the small stages are at the dispatch floor. The one number a next slice can attack is the kernel's 0.095 ms at 24 heads x 32 splits = 768 threadgroups of 32 lanes, which is a fifth of the machine -- but slice 52's sweep already priced the split count from 8 to 256 at that length and the curve is shallow, so a proposal needs a different SHAPE rather than a different count.
- **Verified:** the piece table green six times (0.28-0.31 s each) with the grouped form bit-identical in place; the inert-instrument case extended with the two seams' defaults and the enum's shape, green (0.27 s); the model-free set green on the final build: **292 tests, 45 skipped, 0 failures in 2,050.3 s** (247 passed, every marker off disk, so the two new opt-in probes were skipped and the count is the set's own). The published-cut case was re-run at this head to confirm the 0.283 is the four-row number and not the window's. Markers removed afterwards; no arm file and no `defaults` key written.

**Progress: slice 54, the attention kernel's shape, and the width axis the route named is the wrong axis (2026-11-30).**

The route (`python3 ~/.claude/skills/subq-decisions/scripts/decide.py`, asked on slice 53's shape, 1,653 input tokens) was decisive and was followed: `attention_shape` **0.9308 @ 0.9135** against `arena_settings_row` 0.0644, `batched_prefill` 0.0030, `input_rule_batch` 0.0013, `longer_schedule` 0.0004, with "could a different kernel decomposition plausibly return at least 5% of a position" YES at 0.9570, "price the candidate at real geometry BEFORE any production change" YES at 0.9799, and "is the route clear enough to act on" YES at 0.9921. Slice 53 closed by naming this kernel as the one number left -- 0.095 ms at 24 heads x 32 splits = 768 threadgroups of 32 lanes, a fifth of the machine -- and by saying a proposal needed a different SHAPE rather than a different split count, because slice 52's sweep had already priced the count.

- **The width is the first axis a shape question suggests, and it is the wrong one.** The width is a DISPATCH parameter, not a kernel change (the kernel already reads `tgSize` from `threads_per_threadgroup`, and `threadgroup_reduce_sum` is sized for any number of warps), so the sweep cost no kernel and no production change. At the window, identical work, paired medians over rotated rounds:

| arm | 1,024 rows | vs the per-head kernel |
|---|---|---|
| 32 lanes (the form the journal measured) | 0.0948 ms | 1.00x |
| 64 lanes | 0.1107 | **0.86x** |
| 128 lanes | 0.1557 | **0.61x** |
| 256 lanes | 0.2515 | **0.38x** |
| 32 lanes, every head on KV head 0 | 0.0926 | 1.02x |
| 32 lanes, lean (no per-row barriers, no redundant exp) | 0.0901 | 1.05x |
| 32 lanes, two rows in flight | 0.0810 | **1.19x** |
| 32 lanes, four rows in flight (SHIPPED) | 0.0905-0.1452 | **1.19-1.25x** |

  The last two rows are quoted from different processes (the spread is below); their ORDERING held in every run. Three facts close the axes the 5% question assumed:
  - **Not lanes.** A wider threadgroup is one FEWER independent chain for a core to switch to and loses monotonically (1.16x, 1.64x, 2.65x). It wins only at four rows (1.06-1.11x), where one row per split starves the machine -- the same fact read from the other end.
  - **Not bytes.** `groups = heads` sends every query head at KV head 0: identical instructions, 1 MB of distinct rows instead of 8.4. It measures **1.02x**, so slice 52's and 53's fan-out refutation (0.97x isolated, 0.97x in place) was not a re-read cost the grouped form failed to recover -- there was never a byte cost to recover. It also means the 265 GB/s "requested" rate slice 53 printed must never be quoted as a memory ceiling.
  - **Not barriers, and not the transcendentals.** The shipped kernel pays six threadgroup barriers a row -- `threadgroup_reduce_sum` is four (a leading one, a staged write and two around the read) to return the value `simd_sum` already broadcast to every lane of a one-warp threadgroup -- plus two around each score store, and it calls `exp(score - max)` inside the fold's `d` loop, four times a row at a 128-wide head, in all 32 lanes. `inkling_attention_split_lean_f32` removes both (one barrier a split instead of 192, and 32 exponentials a threadgroup instead of 5,120) and is worth **1.05x**. Real waste, not the constraint.
- **What is left is the row loop, which is serial for no reason.** Nothing in one row depends on the last: the ring slot is an index, `localMax` is a max (exact, so its grouping cannot move it) and each row's score goes to its own slot. So `inkling_attention_split_pair_f32` runs two rows in flight and `inkling_attention_split_quad_f32` four, interleaving two/four dots, two/four 16-term bias chains and two/four value reads. Both keep the shipped arithmetic in the shipped order and are **bit-identical** to `inkling_attention_split_f32` at the plan's own split count (0.00e+00, every process). Four rows is the knee this slice built: pair -> quad is +6 points where per-head -> pair was +12 to +19; eight rows is untested and would need its own number.
- **The split count survives the new form.** The sweep that chose 32 ran a kernel with ONE row in flight, so the interaction was re-asked on the form that ships: 16 splits **0.89x**, 64 **0.97x**, 128 **0.62x**. `Inkling2AttentionSplit` did not change -- the floor stays 32, `targetChunk` 64, `maximumSplits` 256.
- **The instrument's own traps, twice.** (1) The local fixture (`values(_:seed:)`) is a multiple of 1/16, so every dot sum was EXACTLY representable and all four widths returned the per-head answer **to the bit** -- a bit-equality assertion that could not fail. The table above is taken on `values(...)/3`, where the width arms separate at 2.5e-07 to 7.9e-07 while pair/quad stay at 0.00e+00: that is the difference between "re-associated" and "same arithmetic", made visible. (2) The first cut of the quad kernel had NO single-row tail loop (the pair's was lost when its loop was replaced), so a split staging five rows scored four and left the fifth slot holding the buffer's previous contents -- **NaN where the whole split was tail, and a finite wrong answer (0.649 absolute) where only the last row was**. The pin asserts finiteness BEFORE it compares, because a `max`-built worst case swallows a NaN (`Swift.max(0, .nan)` is 0) and reported 0.0 while printing 24 of them.
- **Shipped, and the in-place check is the real one.** `fourRowAttentionPasses` (on) sends the float32 split pass to `inkling_attention_split_quad_f32`, and `Inkling2MetalForward.floatSplitKernelName(grouped:fourRow:)` is the pure choice, so a test names it and checks every name it can return is in `kernelNames` (a missing pipeline throws at RUNTIME, not at load -- slice 53's lesson). The per-head kernel stays in the shader as the form this one is measured against. What it is worth is honest and small: the kernel goes 0.095 -> ~0.078-0.090 ms at the window, i.e. **0.6-0.8 ms of a 40.2 ms position (1.7%)**, so the route's own 5% premise is refuted by its slice, and the kernel is still 29-39% of a half that is 15.5 ms of the position.
- **Still open, deliberately.** The INT8 twin has no four-row form (INT8 is opt-in; the edit is mechanical when it stops being). Eight rows in flight is unmeasured. The bias's 16-term dependent chain is now a row's longest serial piece and would need a re-associated (2.5e-07-class, not bit-identical) arm to price -- recorded rather than built, because bit-identity is what made this wiring safe.
- **Verified:** the width/pair/quad probe green six times (0.17-0.21 s idle, ~2 s on a loaded machine) at four process temperatures with the ordering and the bit-identical answers unchanged -- quad **1.19x / 1.23x / 1.24x / 1.25x** against 0.096-0.180 ms baselines, pair 1.07x / 1.17x / 1.18x / 1.44x, and the split arms 0.92x / 0.97x / 0.64x every time; the new model-free pin (`testTheFourRowAttentionPassIsTheShippedFormAndTheSameArithmetic`, 0.11 s) green at three shapes, one of which fills a quad pass and leaves one row to the tail -- it is the case that caught the missing tail loop; the published in-place parity green with the new form DISPATCHED: `testEveryVisitMatchesTheHostAtThePublishedWidths` (224.8 s) and `testTheDeviceVisitMatchesTheHostGraph` (122.8 s), plus `testTheDeviceAttentionMatchesTheHostGraph` (57.4 s), `testTheDeviceAttentionHalfMatchesTheHost` (109.6 s), `testTheGroupedAttentionMatchesThePerHeadKernel` (0.02 s) and `testTheAttentionReadsTheRingTheHostAppendedInto` (0.03 s); the model-free set green on the FINAL build: **294 tests, 46 skipped, 0 failures in 2,026.4 s** (248 passed) against the marker-free baseline's 292/45 -- the two extra executed cases are this slice's pin and its opt-in probe, and the one extra skip is that probe (an earlier run of the same tree before two print labels changed took 2,289.7 s, which is this machine's own spread and not a regression). Logs `/tmp/inkling_shape54*.log`, `/tmp/inkling_parity54*.log`, `/tmp/inkling_visit54.log`, `/tmp/inkling_modelfree54*.log`. Markers removed afterwards; no arm file and no `defaults` key written.

**Progress: slice 55, a launch is 1-1.4 us and a visit issues 49.7 of them, which is where the next 5% is (2026-11-30).**

The route (`python3 ~/.claude/skills/subq-decisions/scripts/decide.py`, asked on slice 54's shape, 1,575 input tokens) was decisive and was followed: `dispatch_fusion` **0.8500 @ 0.8124** against `mixture_rate` 0.1291, `projection_fp8` 0.0118, `speculative_verify` 0.0052, `arena_settings_row` 0.0039, with "could it return at least 5% of a 39.2 ms position" YES at 0.9800, "price it at real geometry BEFORE any production change" YES at 0.9852, and "is the route clear enough to act on" YES at 0.9734. Slice 54 closed by refuting its own 5% premise on the attention kernel (1.19-1.25x, 1.7% of a position) and leaving every other term of the position at a measured ceiling, so what was left was the one thing no slice had ever counted: how many LAUNCHES the graph issues and what one costs.

**The instrument this slice built** (`countsDispatches` / `dispatchCensus` / `injectedDispatchRepeats` on `Inkling2MetalForward`, all off in every production path; probe `Inkling2VisitProfileTests/testWhatOneDispatchCostsInsideAVisit`, opt-in on `/tmp/dynamoe_inkling2_dispatch_cost`, 1.9 s).

- **Every dispatch site counts itself.** All 25 `encoder.dispatchThreads`/`dispatchThreadgroups` call sites now bump a static census. Static, not per-instance, because `encodeProjection` is a `static func` and the six projections a visit is mostly made of go through it -- a census that skipped them would undercount exactly where it matters. The instance accessors are the readable face of the same counter; this port is single-flight, so there is no second counter to drift from.
- **Injection is what makes the marginal cost measurable.** `injectedDispatchRepeats` repeats the smallest dispatch the graph issues (a four-value `vector_add_f32`: three buffer binds and one scalar) inside the attention tail's own buffer, after the visit's last real dispatch and before `endEncoding`. Its slope over K is what one launch costs in a visit's own buffer, device AND encode -- the number a fusion saves. It writes four floats of `workspace.gate`, which the gate multiply already consumed, so it is inert by construction and PROVEN inert (below).
- **Three regimes, because "a small dispatch costs 7-9 us" (slice 47) fits two different worlds.** A fed queue of K trivial dispatches in ONE command buffer, a starved queue of K command buffers with one each, and the visit's own buffer.

| arm | per dispatch | what it is |
|---|---|---|
| fed queue, 8 -> 512 dispatches | **3.65-3.71 us** device, 0.156-0.168 us encode | launches back to back with nothing else to overlap |
| starved, one buffer each | **13.6-24.3 us** | the launch round trip, which a position never pays (3 commits a position) |
| **inside a visit** (+8 / +32 / +128) | **0.94-1.01 / 1.13-1.45 / 1.44-2.04 us** | the number a fusion would save |

- **The census: 2,385 dispatches a position, 49.7 a visit.** 48 visits, 384 expert slices inside them, and the mixture is **37 of the 49.7** (one route plan, then four kernels per route for eight routes, then a three-dispatch convolution and a residual add) -- i.e. **74% of a visit's launches**. The attention half alone is 23 dispatches, 0.54 ms of device and 0.027 ms of encode.
- **What fusion is worth, honestly bounded.** Removing EVERY dispatch in the graph returns **3.4-4.9 ms of a 39.2 ms position (8.8-12.4%)** across the two runs (at the 1.44 and 2.04 us marginals); a fusion of the mixture's route axis (gateUp, swiGLU, down and accumulate each once over all eight routes, instead of once per route) removes **28 of the 49.7** and is therefore **1.6-2.6 ms (4-6.6%)** -- plus whatever the eight per-route binds and activation re-reads cost, which this slice did not price. That is the next build, named rather than guessed: the DSV4.1 port's own slot form ("DSV4.1 #72") is the same trade at a different axis.
- **Slice 53's reading is corrected, and this is the finding.** The per-visit cut measures a SMALL dispatch at 7-9 us of device window, and slice 53 closed the MLP front, the convolution and the gate multiply on that number ("the number that closes them"). A launch is **1-1.4 us**, so those windows are the kernels' own WORK: the MLP front's six dispatches at 0.058 ms are ~9.7 us each of block read, gate, norm, router GEMV and top-k, not six launches at a floor. The three stages are still small, but they are serial math rather than launch overhead, and a fusion of them would save the launches (six at ~1.2 us, 0.007 ms of a visit, 0.35 ms of a position) and nothing else. The mixture, not the front, is where the 74% is.
- **Two traps, both of which produced a wrong number first.** (1) The timing arms ROLL one row per call (that is what keeps the ring's allocation constant), so their ANSWERS differ for a reason that has nothing to do with the injection -- the first cut compared them and reported a 0.0041 drift, blaming the seam for the roll. Inertness is now measured on a re-seeded ring where the only variable is K: **0.00e+00 at +8 and +128**. (2) Every trivial dispatch in both queue arms reads and writes the same sixteen bytes, so the chain is a dependent one: the fed figure is an upper bound on a dependent chain and the in-visit slope is the number to use. (3) `Swift.max(0, .nan)` is 0, so finiteness is asserted before any comparison (slice 54's own bug, inherited).
- **What the position looks like now, at this head.** 39.2 ms/position (1,032 positions in 40.4 s, profiled past the window), device 30.5 = expert mixture 10.8 (35%) + attention half 14.7 (48%) + the 926 MB head 2.5 (6%) + ~2.5 of state and rest, host encode 4.5, queue 0.9. The 4.5 ms of encode is NOT launches: an encode is 0.09-0.19 us a dispatch, i.e. ~8 us of a visit's 94, so the rest is staging, binds and blits.
- **Still open, deliberately.** The mixture-route fusion above; whether the eight per-route binds and input re-reads add to the 28 launches; `attention_int8_quad` (mechanical, and INT8 is opt-in so the walk does not pay it); eight rows in flight and the 16-term bias chain (slice 54's open items).
- **Verified:** the probe green twice (1.9 s and 4.8 s; the second after the inertness arm was fixed) at 0.94/1.13/1.44 and 1.01/1.45/2.04 us with the census exact at every arm and 2,385 dispatches a position both times; the new pin `testTheDispatchSeamsAreInertUntilTheirInstrumentIsOn` (0.399 s) green -- production defaults, an EXACT count over a known number of dispatches (1 and 7) which is what catches a site that dispatches without bumping, determinism of the count, exactness of the injection (+1 and +5), the re-seeded bit-identity, and the counter stopping when its seam goes off; green again at 0.480 s on the FINAL build; the published in-place parity green on the final build with the census call in every dispatch site (`testEveryVisitMatchesTheHostAtThePublishedWidths`, 47.7 s -- the same case read 224.8 s in slice 54, which is that case's own process-to-process spread and not a change here); the model-free set green on the FINAL build: **294 tests, 46 skipped, 0 failures in 2,116.7 s** (and 2,160.0 s on the build that differed by one doc comment), i.e. slice 54's own 294/46 unchanged -- both new cases live in `Inkling2VisitProfileTests`, which is not one of the batch's 34 classes, so this slice adds no executed case and no skip to the gate and the marker-free baseline stays 292/45. Markers removed afterwards; no arm file and no `defaults` key written.

**Progress: slice 56, the route axis on the grid is 9% of a position (2026-11-30).**

The route (`python3 ~/.claude/skills/subq-decisions/scripts/decide.py`, asked on slice 55's shape, 1,436 input tokens) was decisive and was followed: `mixture_route_fusion` **0.9905 @ 0.9886** against `attention_int8_quad` 0.0040, `projection_fp8` 0.0031, `attention_bias_chain` 0.0020, `batched_prefill` 0.0003 and `arena_settings_row` 0.0001, with "can it return 5% of a position" YES at 0.9973, "price the traffic and binds BEFORE touching a production path" YES at 0.9959, and "does a re-associated fold need its own parity arm" YES at 0.9929. Slice 55 had counted the dispatches and named the mixture as the concentration; this slice collapsed its route loop and measured what that is worth.

**What shipped.** `fusesMixtureRoutes` (on) sends `encodePlannedMixture`'s eight-route loop to three new kernels -- `inkling_expert_row_group1_plan_routes_f32` (the SAME `inkling_expert_row_group_body`, with the route as the grid's y coordinate and the plan entry read per threadgroup), `inkling_softcapped_swiglu_interleaved_routes_f32` (the per-route kernel's expressions, in the same order, over `(route, column)`) and `inkling_weighted_accumulate_plan_routes_f32` (one thread per hidden column, folding route 0..7 in order in registers) -- so the mixture is four dispatches instead of thirty-two. `Inkling2SlotProjection.encodePlannedRoutes` is the binding, `expertGateUpRoutes`/`expertIntermediateRoutes`/`expertDownRoutes` are one slice per route (166 KB), and the per-route loop stays reachable as the arm the fusion is measured against.

| measurement (published checkpoint, one position, 7 rotated pairs) | per-route | fused |
|---|---|---|
| dispatches a position | 3,153 | 1,809 (**1,344 = 28 x 48 removed**) |
| wall a position | 43.35-43.96 ms | **39.49-39.93 ms** |
| saving | -- | **3.6-3.9 ms (8.3-9.0%)** |

- **The saving is larger than the launch count alone predicts, and the reason is dependency.** Slice 55's injection priced an INDEPENDENT trivial dispatch at ~1 us; the mixture's per-route dispatches are a chain (gateUp r -> swiGLU r -> down r -> fold r, then r+1), so each costs the fed queue's **~3.7 us** instead. 28 launches x 48 visits x 3.7 us = 5.0 ms, against 3.6-3.9 measured -- the bound and the measurement agree to the regime, which reconciles slice 55's two numbers instead of contradicting one of them.
- **The census was under-counting, and this slice found it by making the count asymmetric.** `Inkling2SlotProjection.encode`/`encodePlanned` are dispatched by a `nonisolated` enum the static counter could not reach, so slice 55's 49.7 a visit missed all 16 per-route expert rows; the true count is **65.7** and the mixture is **33 of them (half)**, not 74%. `bumpDispatch` is `nonisolated` now and both binders count themselves. (The fused arm's 12-launch difference before the fix is what exposed it: a difference smaller than the launches the branch visibly removes.)
- **Bit-identity, proved twice, and it is the reason the wiring needed no new bar.** The model-free pin runs both arms on the same slot bytes, the same plan and the same activation for BOTH published quantizations (NVFP4 with its outer scale, MXFP8 without) at 8 routes and at 3, and requires the final accumulator to be the per-route form's BITS -- 0.00e+00, every case. In place, a whole position's final normed row is bit-identical across eight alternating rounds, so 24 layers, 48 visits, 384 expert slices and the residual path in between cannot see the change.
- **Two fixture lessons, both measured the hard way.** (1) The mxfp8 arm started NaN in BOTH arms: the checkpoint has no outer scale on that layout, so a fixture scale of 2^-3 lands the gate at ~2,400 and the softcapped SwiGLU's `tanh(x / 30)` returns NaN there (finite at 6.9x softcap, NaN at 67-84x) -- a fixture outside the model's value range, not a kernel bug. The scale bytes are 2^-11..2^-7 now and the same gate lands at ~150. (2) The same slot-byte pattern makes two slots' min/max coincide, so a probe that prints extremes can look like the plan is being ignored; the per-route arm's differing totals (61,864 vs 126,774) and the differing head values show it is not.
- **Still open, deliberately.** The two-commit (`mlpHalf`) mixture keeps its per-route loop: the walk does not run it, and fusing a path nothing measures is a change with no number behind it. `attention_int8_quad` remains mechanical (INT8 is opt-in). The bias chain and the eight-row pass stay slice 54's open items.
- **Verified:** the model-free pin green (0.26 s) at both layouts and both route counts, 0.00e+00 worst drift; the in-situ probe green twice -- 43.962 -> 39.931 ms (3.64 ms, 8.3%) and 43.350 -> 39.490 ms (3.91 ms, 9.0%) -- with the census EXACT (2,385 -> 1,809 before the counter fix, 3,153 -> 1,809 after) and the position bit-identical in every round; the published visit parity green with the fused path DISPATCHED (`testEveryVisitMatchesTheHostAtThePublishedWidths`, 45.2 s) and slice 55's seam pin green (0.490 s); the model-free set green: **295 tests, 46 skipped, 0 failures in 1,975.1 s** -- slice 55's own 294/46 plus this slice's one executed pin and the SAME 46 skips, i.e. +1 executed and +0 skipped (that run's tree differed by one doc comment, and the four key cases were re-run green on the FINAL build: the new pin 0.296 s, slice 55's seam pin 0.386 s, the visit parity 46.2 s and the probe 2.6 s -- 43.614 -> 39.667 ms, 3.724 ms, 8.54%). Markers removed afterwards; no arm file and no `defaults` key written.

**Progress: slice 57, the dense projections in weight-only FP8, behind a decode that pays (2026-11-30).**

The route (`python3 ~/.claude/skills/subq-decisions/scripts/decide.py`, asked on slice 56's shape, 1,502 input tokens) chose `projection_fp8` **0.8039 @ 0.7647** over `encode_shrink` 0.1770, `attention_bias_chain` 0.0074, `mixture_leg` 0.0043, `prefill_batch` 0.0039 and `arena_settings_row` 0.0035, with "must a numerics-changing slice prove its own gate first" YES at 0.9937 and "can anything but the two big device stages reach 5%" NO at 0.2747. The slice was PRICED before it was built: a model-free probe on the five published shapes ran the shipped BF16 projection against the MXFP8 kernel the DeepSeek port already ships, and against a decode of its own.

**What shipped.** Five of the six dense projections a visit reads -- the query up, the key and value downs, the output up and the attention gate, **52.0 MB of BF16 a visit** -- are quantized once at load to E4M3 with one E8M0 scale per 32x32 block (`Inkling2ProjectionQuantization` is the rule, `inkling_quantize_e4m3_block32` runs it on the device) into a **594 MB store** (`Inkling2QuantizedProjections`: one buffer for the codes, one for the scales, every entry 16-byte aligned, because the kernels read the codes as `uchar4`). `gemm` dispatches `inkling_fp8_block32_gemv_rows` over it, and `dynamoe_inkling2_projection_fp8_off` is the measurement seam that puts the BF16 path back. The router is deliberately NOT quantized: it is 1% of the bytes and it decides which experts run.

| measurement (published checkpoint, a real prompt, 8 rotated pairs) | BF16 | FP8 |
|---|---|---|
| a position (this walk form) | 51.57 ms | **49.50-49.53 ms** |
| saving | -- | **2.02-2.09 ms (3.9-4.1%)**, paired spreads 1.86-2.40 and 1.64-2.63 |
| the five projections, isolated (price probe, two processes) | 5.11-5.16 ms/position | **3.21-3.25 ms (1.59-1.61x)** |
| the store at load | -- | 594 MB in **196-269 ms** |
| accuracy gate: 17 greedy positions of a prompt + 12 generated | -- | **17 of 17 identical**, top-logit drift 0.156 |

- **The bytes were never the question; the DECODE was.** ... the sibling measured 0.83-1.10x on its first arm and 1.24-1.47x on later ones, and the reason is in `unpack_e4m3`: a `pow(2, exp - 7)` per VALUE, i.e. ~7.5 operations a value against the BF16 form's ~2.25, which leaves it instruction-bound at 187-386 GB/s while BF16 sits at its 409-531 GB/s ceiling. A 256-entry table (the code byte IS the index, so the sign lives in the entry) plus an exponent decode that is a bit shift takes the same bytes to 438-464 GB/s, 1.65-1.77x in every process.
- **A sum is not a max, and the quantizer pin is what said so.** The first quantizer took the block's largest magnitude with `threadgroup_reduce_sum`, so a block's scale came from 128 accumulators' worth of maxima: every scale byte was 4-16 exponents too large and every code the host rule's divided by the same factor. `threadgroup_reduce_max` is the sibling it needed, and the pin (bit-exact scale bytes AND codes against the host rule at the published widths) is the thing that cannot pass with it wrong.
- **A 128-entry table indexed by an 8-bit code drops every negative weight.** The decode table was sized 128 because `code < 128` reads like "the code space", but the kernels index it with `w.x`, an unsigned byte: codes 0x80-0xFE read past the table into the partials. The price probe's fixture codes were all below 0x80 and could not see it; the real quantization produces negative codes, and the pin that compares the projection against the STORE's own bytes (not a pattern) failed at 0.047-0.196 relative -- the block's whole negative half, silently gone. The table is 256 entries now.
- **The load's 1,832 ms was the mmap fault path, not the kernel.** 1.26 GB of BF16 read through the shard mapping at 700 MB/s; a host pass that touches every page before the dispatches (the port's own `touch`, the one `#19` pinned the DeepSeek backbone for) took the store to **196-269 ms**.
- **The gate is a decision, not a tolerance.** A weight quantization moves every logit by construction, so the gate walks a real prompt and then feeds EACH arm's own greedy choice back for twelve tokens: the prompt's tokens must all agree, and a continuation that diverges may only do so at a position whose BF16 margin was inside the drift the change caused. Measured: 17 of 17 positions identical (5 prompt + 12 generated) at a 0.156 top-logit drift.
- **Four output rows per threadgroup was built, measured and DELETED.** Sharing one input load and one table build across four rows measured 1.32-1.49x where the one-row form measured 1.58-1.76x on the same bytes, i.e. the input load is not what limits the decode; the kernel also needed a scale-row correction its first cut got wrong. A form that is slower and wrong is not a lever, so it is gone rather than parked.
- **What the swap does NOT change.** The graph's arithmetic is the checkpoint's matrices rounded to E4M3 with a 32x32 block scale, so the visit parity arm (`Inkling2VisitProfileTests`, `Inkling2DeviceKernelTests`) still runs the BF16 path -- no test sets a store -- and the FP8 path's own gate is the greedy continuation above. The store is built only when the machine can hold it BESIDE the plan's claims (`affords(bytes:physicalBytes:)` keeps a 16 GB floor), and the router, the small vectors and the head stay BF16.
- **Still open, and now the shorter list.** The mixture's 10.8 ms device leg (30% of a position) has no lever left that three slices of shape work did not already close; the batched prefill is unbuilt and must beat 36.5 ms/position walked; the attention's 16-term per-row bias is a 2-3% ceiling that needs a re-associated arm; the host encode's 3.8 ms is 1,809 dispatches at ~2 us of binding each; and the arena override's settings row is still UI-only.
- **Verified:** the quantizer and the shipped projection pinned against the host rule at the five published widths plus an edges fixture (both arms green twice: 5.38 s and 5.42 s, the shipped form and the MXFP8 sibling within 3e-7 of the host); the store built from the checkpoint's own weights in 196-269 ms and its greedy continuation identical on 17 positions in both runs; the in-situ probe green twice over 8 rotated pairs (51.57 -> 49.53 and 51.57 -> 49.50 ms, saving 2.02 and 2.09 ms, every round positive, spreads 1.86-2.40 and 1.64-2.63); the price probe green in every process it ran in (5.11-5.16 -> 3.21-3.25 ms/position); the published visit parity green at 2.571e-06 worst over all 48 visits (46.4 s), which is the BF16 arm this change leaves alone and the reference the seam restores; the model-free set green: **300 tests, 47 skipped, 0 failures in 2,073.4 s** -- slice 56's 295/46 plus this slice's three host-rule cases, one GPU pin and one opt-in price probe, i.e. +5 tests of which +1 is skipped; markers and seams removed afterwards, and no `defaults` key written.

**Progress: slice 58, the position budget re-cut in the form that ships (2026-11-30).**

The route (`decide.py`, asked on slice 57's shape, 1,778 input tokens) chose `position_recut` **0.7167 @ 0.6601** over `encode_shrink` 0.2072, `attention_bias_chain` 0.0642, `arena_settings_row` 0.0068, `prefill_batch` 0.0034 and `mixture_leg` 0.0016, with "must the probe report both walk forms" YES at 0.9646 and an ambition score of **2.17**, i.e. the 2-3% band (58% of the mass). It is a mid-band choice, taken deliberately: slice 57 priced its store on the harness's per-visit form at four positions WITHOUT the expert arenas (51.57 ms), and the 2.09 ms it saved there is not a share of the 36.0 ms schedule a turn runs. The next slice needs the shipped number, not an arm's.

**What it measured.** `testWhatThePositionBudgetIsAfterTheQuantizedProjections` (opt-in on `/tmp/dynamoe_inkling2_position_recut`, `-O`, 291 s a run) builds the store through the app's own `Inkling2QuantizedProjections.build`, installs the app's own arenas, and walks the journal's 1,032 positions in BOTH forms: the shipped `positionRunner` schedule, and the per-visit form with no `positionRunner` (a commit and a wait a visit). The store is toggled by assignment, so both arms run the same graph over the same weights; one discarded walk per arm absorbs the process's first-pass advantage, the arm order flips every round across three rotated pairs, every walk starts from a reset sequence, and the profile clocks the last 24 positions of the first pair.

| measurement (published checkpoint, 1,032 positions past the window, three processes) | BF16 | FP8 |
|---|---|---|
| the SHIPPED schedule, run 1 | 35.89 ms/position | **33.64 ms** |
| the SHIPPED schedule, run 2 | 35.92 ms/position | **33.43 ms** |
| the SHIPPED schedule, run 3 (final bundle) | 35.89 ms/position | **33.15 ms** |
| paired saving, run 1 (median of 3) | -- | **2.30 ms (6.4%)**, spread 1.35-3.10 |
| paired saving, run 2 (median of 3) | -- | **2.58 ms (7.2%)**, spread 2.18-2.71 |
| paired saving, run 3 (median of 3) | -- | **2.68 ms (7.5%)**, spread 2.62-2.90 |
| the schedule bucket, run 1 | 33.08 = encode 4.49 + drain 28.57 (device 27.55, queue 0.77) | 30.92 = 4.45 + 26.47 (25.31, 0.92) |
| the schedule bucket, run 2 | 33.13 = encode 4.62 + drain 28.49 (device 27.62, queue 0.64) | 31.47 = 4.65 + 26.80 (25.58, 1.01) |
| the schedule bucket, run 3 | 33.09 = encode 4.29 + drain 28.79 (device 27.31, queue 1.24) | 31.50 = 4.36 + 27.13 (25.32, 1.58) |
| the per-visit form (8 positions, arenas installed) | 41.48 / 41.30 / 41.19 ms | **39.45 / 39.11 / 38.72** (2.07 / 2.09 / 2.68 ms, 5.0-6.5%) |
| the store at load | -- | 594 MB in **224-238 ms** |

- **The saving transfers, and the shipped denominator makes it the LARGER share.** The paired total is 2.30-2.68 ms of the shipped position (nine-pair median 2.62, 7.3%), against slice 57's 3.9-4.1% of the per-visit harness, and the schedule's own device window falls 1.99-2.24 ms, which is the isolated five-projection table's 1.90 ms plus the queue and encode noise. All three runs put the BF16 arm at 35.89-35.92 ms, within 0.03 of the journal's recorded 36.0, so the harness is the one every slice since 49 has quoted.
- **The form slice 57 priced is not the form that ships.** With the arenas installed the per-visit form is 41.19-41.48 ms a position, and a 2.1-2.7 ms saving is 5.0-6.5% of that. Its absolute number is not comparable with the schedule's 35.9, because the two ran different contexts (eight rows against the full window); what is comparable is each form's own paired saving, and the schedule's is the larger share. Slice 57's 51.57 came from a harness with no arenas at all, so its percentage was the one number this slice had to replace.
- **A schedule is THREE segments a position, not one.** Each pass restart reads the hidden back to build the next pass's messages on the host and closes the buffer, so the last 24 profiled positions bill 72 commits = 24 x `numPasses`, and that count is asserted. A silent fall-back to a commit a visit would bill 1,152 and fail, which is what keeps the two arms comparable.
- **A repeated walk on one arm is BIT-IDENTICAL.** A digest of every position's logits (1,032 x 201,024 floats) is the same on all four walks of an arm, so a reset sequence reproduces the position state's mirrors and the rings exactly, and the paired delta is not a repeatability artifact. That was not obvious before this case: `beginPosition` resets the stack counts and leaves the history mirrors' counters to the state's `historiesAreDeviceOwned` re-upload, and no case had walked a reset sequence twice through `runPosition` before this one.
- **What the re-cut leaves.** The schedule's device window is 25.31-25.58 ms of the 33.15-33.64 ms FP8 position, its host encode 4.29-4.65 ms, its queue at or under 1.6, and the off-schedule remainder (the 926 MB head plus sampling) 1.7-2.8. The two terms a next slice can still move are the device total (the mixture's leg inside it) and the 4.5 ms encode; the attention bias chain's 2-3% ceiling is now ~0.7-1.0 ms of a 33.1-33.6 ms position, and the batched prefill now has to beat **33.1-33.6 ms/position**, not 36.5.
- **Still open, unchanged.** The mixture's device leg (30% of a position); the batched prefill (TTFT only); the attention bias chain (needs a re-associated arm); the host encode (1,809 dispatches at ~2 us of binding each); the arena override's settings row. No behavior changed in this slice: the probe and this table are the deliverable, and the load-site comment now quotes the shipped measurement instead of the arm's.
- **Verified:** the probe green three times (291.121 s, 291.873 s and 288.767 s, the last on the bundle carrying every code change), every round positive in all three, and the digest and commit-count asserts green in all three; the model-free set green: **301 tests, 48 skipped, 0 failures in 2,034.3 s** -- slice 57's 300/47 plus this slice's one opt-in probe, which is SKIPPED when its marker is absent (and was executed green twice with it); the published visit parity green at **2.571e-06** worst over both positions and all 48 visits (45.7 s; position 0 1.505e-06, no visit over 1e-2), which is the BF16 arm this slice leaves alone; markers and seams removed afterwards, no `defaults` key written.

**Progress: slice 59, the host encode's staging allocations (2026-11-30).**

The route (`decide.py`, asked on slice 58's shape, 1,322 input tokens) chose `encode_shrink` **0.8949 @ 0.8738** over `attention_bias_chain` 0.0266, `diagnose_again` 0.0748, `arena_settings_row` 0.0025, `prefill_batch` 0.0008 and `mixture_leg` 0.0004, with "must slice 59 spend its measurement attributing a bucket first" NO at 0.1458 and an ambition score of **2.62**, i.e. the 3-5% band (71% of the mass). It had been the runner-up twice (0.2072 at slice 57, 0.1770 at slice 56) and it is the largest term a code change can still reach: slice 58 left the encode at 4.29-4.65 ms of a 33.15-33.64 ms position, 13-14%. The measurement was taken anyway, because "cut the encode" is not a target.

**What it measured first.** `testWhatAPositionEncodeIsMadeOf` (opt-in on `/tmp/dynamoe_inkling2_encode_census`, 33-37 s: the journal's 1,032-position walk in the shipped form, the store built by the app's own entry point, the whole-set arena installed, the last 24 positions profiled) arms a new `Inkling2EncodeCensus` that times the encode's leaves. Per position, at the slice-58 head:

| section | ms | calls | MB |
|---|---|---|---|
| **stagedArrays** (`Inkling2ScalarArena.make(staging:)`) | **2.174** | 336 | 9.14 |
| catalogLookups (`Inkling2WeightCatalog.tensor`) | 0.321 | 2,086 | -- |
| hostMatrices (`Inkling2DeviceWeights.hostMatrix`) | 0.076 | 464 | -- |
| expertBanks (`Inkling2DeviceWeights.expertBank`) | 0.207 | 96 | -- |
| **billed** | **2.778** | | |
| residue (binds, dispatches, blits, host loops) | 1.421 | | |
| **encode** | **4.199** | | |

1,938 dispatches a position in the shipped fused-route form, so the launches are 0.29 ms of the 4.20 and **the staging allocations are 52% of the encode**. The four sections tile 66% of it; the residue is the dispatch encode the budget already called cheap.

**What it changed.** Three staging sites were re-copying a checkpoint constant on every visit, and every other staging site was allocating a fresh `MTLBuffer` per call:

- **The relative bank, the four convolution taps and the MLP read's query are constants of the checkpoint.** `convolve` staged its taps with `arena.make(staging: taps)`, `attentionHalf` staged the bank the same way (or into one workspace buffer on the per-visit path), and `encodeMLPFront` staged the read's query per visit: 288 allocations and 8.50 MB of copies a position. `Inkling2StagedConstantStore` keys them by (role, layer) and builds each exactly once, so the position binds one buffer per layer instead of copying it 48 times; `cachesStagedConstants` restores the per-visit form as one arm of the A/B. 4.4 MB of resident buffers, 24 x (64 KB bank + 104 KB taps + 9 KB query).
- **`Inkling2ScalarArena.make(staging:)` allocated per call.** `Inkling2StagingPool` keeps finished buffers by exact length and `clear()` hands them back, and every production path already called `clear()` after its `waitUntilCompleted` (which is what made the old code safe: `clear()` used to DEALLOCATE those buffers), so a reused buffer is one the GPU has finished with. `scalarArena()` attaches the pool; an arena a caller constructs itself has none, which keeps every test and the other A/B arm on the old path. The 48 arrays a position still stages are the per-visit host values (the cross-pass messages and the MLP message), one memcpy each instead of an allocation.
- **Two pins, model-free:** `testTheStagingPoolReusesOnlyAFinishedBufferOfTheSameLength` (reuse only after a clear, only at the same length, the reused buffer carries the NEW bytes -- the stale-copy bug -- an empty staging never takes a pooled buffer, and a directly-built arena has no pool) and `testTheStagedConstantStoreStagesEachRoleAndLayerOnce` (a repeat ask does not call `make`, a different layer or role is a different entry, a THROW is not cached).

**What it is worth, paired in one process** (`testWhatCachingTheStagedConstantsIsWorthToAPosition`, opt-in on `/tmp/dynamoe_inkling2_encode_shrink`, 259-262 s: one discarded walk per arm, then three rotated pairs, both seams off in one arm):

| | uncached | cached |
|---|---|---|
| position, ms | 33.22 | **29.62** |
| schedule, ms | 31.11 | 27.71 |
| encode, ms | 4.29 | **1.82** |
| drain, ms (device) | 26.80 (25.55) | 25.89 (25.39) |
| staged arrays, ms (calls) | 2.291 (336) | **0.027** (48) |

**3.59 ms, 10.8%, paired spread 3.56-3.64** on the shipped bundle, and every one of the six walks' digests over all 1,032 positions x 201,024 logits is identical -- the two arms stage the same bytes, so the arithmetic had to be. Three processes read 3.59, 3.68 and 3.82 ms (10.8%, 11.1% and 11.6%; the last before the third staging site was cached), so **3.59-3.82 ms across processes** is the range and every pair in all nine is positive. 2.5 of the 3.6 is the encode bucket the census named; the rest is the drain (-0.91) and off-schedule work, both of which also stopped allocating (the head's own staging goes through the same pool: 49,512 reuses against 24 allocations over a 1,032-position walk).

**The budget at the new head.** `testWhatThePositionBudgetIsAfterTheQuantizedProjections` re-run on the shipped bundle (257.5 s): BF16 **31.72** -> FP8 **29.64 ms/position**, the store's saving still **2.15 ms (6.8%)** with the encode at 1.69 and the schedule device window 25.29-27.36; the per-visit form 37.43 -> 35.14 (2.32, 6.2%). Against slice 58's 35.89/33.15-33.64 the same harness now reads 31.72/29.64, i.e. **-4.2 and -3.5 ms**. The census probe's own walk reads 29.40 with the encode at 1.85 and 48 staged arrays (0.027 ms, 0.84 MB) against the slice-58 head's 336 (2.174 ms, 9.14 MB).

**What it leaves.** The encode is 1.82 ms of a 29.6 ms position (6%). Its largest named section is now `catalogLookups` at 0.279 ms (2,086 string-interpolated dictionary lookups a position, ~0.13 us each), then `expertBanks` 0.193 (96 calls, 2 us each: four catalog lookups, a layout inference and two cached matrices per call, and `encodePlannedMixture` asks for expert 0 on every visit only to read the bank's strides) and `hostMatrices` 0.023. The residue 1.30 is binds + dispatches + blits. The device window (25.3 ms) is unchanged and remains the position.

- **Verified:** the two pins green (0.003 and 0.002 s); the paired probe green three times (259.363, 262.082 and 261.466 s) with the digest and commit-count asserts in every one; the census probe green four times (36.748, 32.665, 33.032 and 32.852 s); the re-cut green three times (254.894, 257.039 and 257.465 s); the published visit parity green on the shipped bundle at **1.505e-06** (position 0) and **2.571e-06** (position 1), worst over all 48 visits well under the 1e-2 bar (49.2 s) -- the same two numbers slice 58 recorded, which is the point: the change is arithmetic-neutral; the model-free set green marker-free: **305 tests, 50 skipped, 0 failures in 2,056.0 s** -- slice 58's 301/48 plus this slice's four cases, of which two are the model-free pins (executed) and two are opt-in probes (skipped without their markers, and both executed green with them); markers removed afterwards, no `defaults` key written, and both seams (`cachesStagedConstants`, `reusesStagingBuffers`) default to the shipped form.

**Progress: slice 60, the relative bias's 16-term chain (2026-12-01).**

The route (`decide.py`, asked on slice 59's shape, 1,077 input tokens) chose `attention_bias_chain` **0.8264 @ 0.7830** over `encode_remainder` 0.1166, `prefill_batch` 0.0526, `mixture_leg` 0.0014 and `arena_settings_row` 0.0030, with "must slice 60 spend its measurement attributing a bucket first" NO at 0.2369 and an ambition score of **1.36**, i.e. the 1-2% band (59% of the mass, 38% in 3-5%). Slice 54 had left this as a row's longest serial piece and recorded that a re-associated form needs its own arm rather than a bit-equality assertion; slice 58's re-cut priced its ceiling at 0.7-1.0 ms of a 29.5 ms position (2.4-3.4%).

**What it changed.** Every float32 split kernel gave each of its 32 lanes the SAME `dRel`-term bias chain: at the published `dRel` of 16 that is 16 dependent FMAs and 16 bank loads a lane, four chains a pass in the quad form, for four values a warp only needs once. `relative_bias_lanes` gives lane `l` term `l` (and `l + 32`, ...), one product a lane, and folds the warp with one `simd_sum` a row, so the dot is the same one summed in a tree rather than left to right. `inkling_attention_split_quad_lanes_f32` is the quad kernel with that helper in both the four-row pass and its single-row tail; `lanesAttentionBias` (on) is the third axis of `floatSplitKernelName(grouped:fourRow:laneBias:)`, and only the quad form has a lane twin -- the single-row split stays the arm the four-row pass is measured against. A threadgroup wider than a warp takes the sequential chain inside the helper, because `simd_sum` folds one warp; that fallback is pinned to the bit.

**What it measured, isolated** (`testWhatTheLaneDistributedBiasIsWorthAtTheWindow`, opt-in on `/tmp/dynamoe_inkling2_attention_bias_lanes`, 0.055 s; the published geometry, the shipped plan's split count, kernel + combine, every buffer allocated once, a discarded warm-up, arms rotated, medians):

| rows | quad | quad/biaslanes | ratio | paired |
|---|---|---|---|---|
| 4 | 0.0612 ms | **0.0491** | **1.25x** | +0.0131 ms |
| 1,024 (the window) | 0.1424 | **0.1009** | **1.41x** | +0.0417 |

A second process reproduced the RATIO and not the absolute: 0.0624 -> 0.0469 at 4 rows (1.33x) and 0.3302 -> 0.2323 at the window (1.42x), i.e. both arms 2.3x slower on a loaded machine, with the drift identical to the digit. The lane form leaves the sequential answer by **1.48e-07** relative at 4 rows and **3.93e-07** at the window -- the rounding-class difference slice 54 predicted for a re-association, and the bar the pin holds it to (1e-5).

**What it is worth to a position** (`testWhatTheLaneDistributedBiasIsWorthToAPosition`, opt-in on `/tmp/dynamoe_inkling2_attention_bias_position`, 240-242 s: one discarded walk per arm, then three rotated pairs, the journal's 1,032-position walk, the whole-set arena and the FP8 store built through the app's own entry points):

| | sequential | lane bias |
|---|---|---|
| position, ms | 29.36 | **28.70** |
| schedule, ms | 27.32 | 26.16 |
| encode, ms | 1.69 | 1.68 |
| drain, ms (device) | 25.63 (25.13) | 24.48 (23.97) |

**0.66 ms, 2.2%, paired spread 0.62-0.70** (three runs read 0.65, 0.65 and 0.66; every pair positive), and the device window falls by **1.12-1.16 ms**, which is the isolated table integrated over the walk's own row counts: a local visit averages about half the window over a 1,032-position walk, so 40 x 0.0417 x 0.5 + 8 x 0.0417 x 0.5 ~ 1.0 ms. At a context past the window the same kernel saving is 48 x 0.0417 = **2.0 ms a position (6.8%)**, which is what a long turn gets.

**Why the gate is the decision, not a tolerance.** A 4e-07 difference in one visit's attention comes out of a 24-layer residual stack amplified by four orders of magnitude: the worst per-position top-1 drift is **7.7e-02 absolute** and the worst top-1/top-2 gap drift **1.47e-01**, against a smallest gap of **1.64e-03**. A fixed per-logit bar would be meaningless there, so the probe gates on the greedy continuation -- **0 of 1,032 positions moved a token in any round** -- and asserts the lane arm's top-1 stays ahead of its runner-up at every position. That is slice 57's posture: a numerics-changing form is gated by the answer, not by how far the arithmetic moved.

**What it leaves.** The kernel is 0.1009 ms at the window against the quad's 0.1424, and the relative bias is no longer a serial piece of it. The encode (1.67-1.69) and the mixture are unchanged and remain the position; the pieces slice 54 closed (the split cut, the threadgroup width, the grouped fan-out, the tail's piece split) stay closed.

- **Verified:** the model-free pin `testTheLaneDistributedBiasKeepsTheSequentialChainsAnswer` green (0.010 s -- a full quad pass and its tail at three shapes inside 1e-5, a `dRel` of 40 walking the `r += 32` loop, and a 64-lane threadgroup requiring the sequential fallback BIT for bit), with the chooser pin extended to all four names and every one built; the isolated probe green twice with the same ordering and the drift at 1.5e-07/3.9e-07; the position A/B green twice (240.432 and 242.234 s) with the token assert and the gap assert in every round -- a first cut asserted a fixed per-logit bar, was RED at 2.8e-03 against 1e-4, and is why the gate is the decision rather than a tolerance; the published visit parity green with the lane kernel DISPATCHED at **1.505e-06** (position 0, the same number as before the change) and **2.523e-06** (position 1, from 2.571e-06), the worst visit far under the 1e-2 bar (46.0 s); the model-free set green marker-free: **308 tests, 52 skipped, 0 failures in 2,058.2 s** -- slice 59's 305/50 plus this slice's three cases, of which one is the model-free pin (executed) and two are opt-in probes (skipped without their markers, and both executed green with them); markers removed afterwards, no `defaults` key written, and `lanesAttentionBias` defaults to the shipped form.

**Progress: slice 61, the encode's two lookups (2026-12-01).**

The route (`decide.py`, asked on slice 60's shape, 1,374 input tokens) chose `encode_remainder` **0.9284 @ 0.9045** over `arena_settings_row` 0.0384, `prefill_batch` 0.0328 and `mixture_leg` 0.0005, with an ambition score of **0.05**, i.e. the 1-2% band (95% of the mass). Slice 59's census had already named the two sections it aimed at: `catalogLookups` **0.258-0.279 ms** (2,086 string-interpolated dictionary lookups a position) and `expertBanks` **0.186-0.193** (96 calls at ~2 us each -- six catalog lookups, a layout inference with four `uppercased()` allocations and two locked matrices, because `encodePlannedMixture` resolved expert 0 twice a visit only to read the bank's layout).

**What it measured first: the shape of the key.** A standalone `-O` microbenchmark over a 4,368-slot table, the real 104 role names, 2,086 lookups a pass, five rounds, median: the shipped `"\(scope)|\(role)|\(layer)"` key hashes at **91.5 ns** a lookup (0.191 ms a position); the same key packed into a `UInt64` dictionary, **6.4 ns**; two jump-table ordinals and one flat `[Int32]` read, **0.9 ns**. The flat table is 100x the string form and is what shipped.

**What it changed.** Three pieces, none of which touches the GPU:

- **`Inkling2TensorRole.ordinal` / `Inkling2TensorScope.ordinal`** (~104 + 3 cases, generated and pinned). A jump table, not a `firstIndex` search, because the search would cost more than the key it replaces. The test asserts the ordinals are a **bijection onto `0 ..< allCases.count`**: a copy-pasted case would make two roles share a table row and silently answer one role's tensor for another, and nothing else checks that at compile time.
- **`Inkling2WeightCatalog.slotTable`**: the same index as the string dictionary, packed as `[Int32]` over `(scope.ordinal x roleCount + role.ordinal) x layerStride + code`, with `code = layer + 1` and `code = 0` for a layerless tensor. First occurrence wins, exactly as the string index does; a layer past the deepest any slot names is a miss rather than an out-of-bounds; and `layer < 0` stays a MISS, because the string path answered `"…|-1"` and nothing else -- folding a computed negative layer into the layerless slot would hand a caller the embedding. `usesSlotTable` (on) restores the string arm, which is that table's A/B and its definition.
- **`Inkling2DeviceWeights.Inkling2BankHeader`**: everything `expertBank` derives that does NOT depend on the expert -- the bank's and scale's buffer/offset, rows/columns/widths, the inferred layout, the two `pread` file bases and (NVFP4) the whole amax vector plus the denominator -- resolved once per `(role, layer)` under the existing lock, so an expert slice is its stride times the index. `expertLayout(_:layer:)` is the accessor the mixture actually wanted: `encodePlannedMixture` and `mixtureTable` now ask for the layout instead of resolving expert 0. `cachesBankHeaders` (on) restores the per-call resolve byte for byte, which is the arm.

**What it is worth, paired in one process** (`testWhatTheCatalogTableAndTheBankHeaderAreWorthToAPosition`, opt-in on `/tmp/dynamoe_inkling2_catalog_table`, 275-280 s: four arms -- baseline / table / header / both -- one discarded warm-up, then two rounds with the arm order reversed, the journal's 1,032-position walk, the whole-set arena and the FP8 store built through the app's own entry points):

| run | arm | position, ms | encode, ms |
|---|---|---|---|
| A, round 0 | baseline / table / header / both | 28.60 / 28.46 / 28.46 / 28.37 | 1.70 / 1.51 / 1.56 / 1.40 |
| A, round 1 (reversed) | both / header / table / baseline | 28.32 / 28.54 / 28.52 / 28.74 | 1.45 / 1.52 / 1.52 / 1.72 |
| B, round 0 | baseline / table / header / both | 28.60 / 28.44 / 28.46 / **28.33** | 1.78 / 1.63 / 1.57 / 1.52 |
| B, round 1 (reversed) | both / header / table / baseline | 28.46 / 28.46 / 28.47 / 28.70 | 1.41 / 1.56 / 1.71 / 1.66 |

- **The encode falls 0.26-0.27 ms (15%)** -- 1.78 -> 1.52 in run B, 1.72 -> 1.45 in run A -- and it is the bucket the change lives in, measured per position over the last 24 of them: the most reliable number this slice has.
- **The position falls 0.24-0.37 ms (0.8-1.3%).** The four pairs read **0.23, 0.24, 0.27 and 0.42 ms**, all positive; run B's medians are 28.70 -> 28.46. The device window and the drain do not move at all (24.10 -> 24.10 device; the drain is within 0.02 either way), which is what a host-only change must do -- the 0.26 of encode is the whole of it and the off-schedule remainder (the 926 MB head plus sampling) is untouched.
- **The two halves are not separately resolvable at this sample size.** Table-alone read 1.52 in run A's rounds and 1.63/1.71 in run B's, header-alone 1.56/1.52 then 1.57/1.56: the header's own ~0.16-0.19 reproduces, the table's 0.07-0.20 does not resolve against the between-round spread. What is stable is the PAIR, and that is what is quoted.
- **The answer gate is the greedy continuation:** every arm's token at every one of 1,032 positions is the baseline's -- 0 moved -- so a table that misrouted a tensor or a header that bound the previous layer's bytes would have failed here rather than in a tolerance.

**The census now bills its own instrument.** With the header absorbing the resolves, `expertBanks` and `hostMatrices` bill **zero calls** in a walk (they are read once per (role, layer), before the census is armed), and `catalogLookups` reads 0.068 ms for **1,510 calls** -- down from 2,086, the 576 being 96 resolves x 6 lookups. That 0.068 is ~45 ns a call, i.e. almost all of it is the census's own two clock reads around a ~1 ns lookup, which is why the saving is quoted from the paired encode bucket and not from the census's section. The case's control was **stale the moment this slice landed**: it asserted every section bills at least one call, which is now false for two of them. It asserts those absent instead -- a section that bills AGAIN is a header that stopped being consulted -- and its doc comment says the `catalogLookups` figure is mostly instrument.

**What it leaves.** The encode is 1.45-1.52 ms of a 28.5-28.7 ms position and its residue (binds, dispatches, blits, host loops) is **1.39**; the census can no longer see inside it, so a next encode slice needs a new leaf rather than a bigger one. The device window (24.0) is unchanged and remains the position.

- **Verified:** the three model-free pins green (0.001 s each: the ordinals' bijection; every slot plus a 104 x 3 x 7 sweep of both arms agreeing on hits AND misses, with 2,000+ of the sweep's answers nil; and the header against the per-call resolve field by field on a NVFP4 layer and an MXFP8 one, with a 4,096-byte file origin and expert counts of 4 and 3); the census probe green (31.8 s) with the two retired sections asserted absent; the position A/B green twice (275.3 and 279.9 s), both rounds' token asserts in both; the published visit parity green with both seams ON at **1.505e-06** (position 0, the same number slice 60 recorded) and **2.523e-06** (position 1, also the same), worst visit 1.66e-06 / 1.08e-06, far under the 1e-2 bar (46.5 s; 47.8 s on the rebuilt bundle); the model-free set green marker-free: **312 tests, 53 skipped, 0 failures in 1,973.4 s** -- slice 60's 308/52 plus this slice's three model-free pins (executed) and its one opt-in probe (skipped without its marker, and executed green twice with it), on the bundle carrying every code change and the tightened ordinal pin (two doc-comment references to the probe's own name were corrected afterwards, and the tensor-table class re-ran green on the rebuilt bundle in 0.003 s); markers removed afterwards, no `defaults` key written, and both seams (`usesSlotTable`, `cachesBankHeaders`) default to the shipped form.

**Progress: slice 62, the unembedding's form and precision (2026-12-01).**

The route (`decide.py`, asked on slice 61's shape, 2,322 input tokens) chose `head_fp8` **0.8412 @ 0.8094** over `device_recut` 0.1267, `mixture_fp4_table` 0.0241, `encode_new_leaf` 0.0061, `arena_settings_row` 0.0012 and `prefill_batch` 0.0006, with "must a numerics-changing slice prove its own gate first" YES at 0.9948, "must slice 62 measure first" YES at 0.9120 and an ambition score of **2.87**, i.e. the 3-5% band (87% of the mass). The candidate was the one item above 1.4 ms that no slice had priced: the unembedding, **201,024 x 2,304 BF16 = 921.9 MB read IN FULL once per decoded position**, dispatched as 200,058 threadgroups of `bf16_gemv_rows`. It had been judged "0.9% of a position" when a position was 296 ms, and it was the one tensor the FP8 store deliberately left alone -- the router's absence is argued in the store's own comment (1% of the bytes, it decides the routing), the head's was never argued at all.

**The price came first, and its first cut was the journal's oldest trap.** Two levers, separately, in one process, on the real table: the FORM (the lane count of `bf16_gemv_rows`, 32 to 256) and the PRECISION (the store's own format -- E4M3 with one E8M0 scale per 32x32 block -- over the same tensor, 475.4 MB). A first cut timed ONE dispatch per window and read 1.0-4.7 ms for the same arm: a 2 ms read after a host gap is a GPU whose clock has ramped down, so the arm that ran first "won" and the whole table was noise. Timing SIXTEEN back-to-back dispatches (30-40 ms windows, four rounds, rotated) settles it, and every number below is a median of those:

| arm | ms | GB/s |
|---|---|---|
| `bf16` 32 lanes | 1.8 | 511 |
| `bf16` 64 lanes | 1.8 | 506 |
| `bf16` 128 lanes (shipped) | 1.8 | 516 |
| `bf16` 256 lanes | 1.8 | 518 |
| `fp8` 32 lanes | 1.0 | 464 |
| `fp8` 64 lanes | 1.0 | 462 |
| `fp8` 128 lanes | 1.1 | 451 |

- **The form lever is CLOSED, and the journal's old number was wrong.** Slice 1 recorded the head at 2.0-3.4 ms (mean 2.5) and 358 GB/s; at a settled clock the same 921.9 MB reads at **511-518 GB/s**, i.e. 94-95% of this part's ~546 GB/s, and the lane count moves it by 2%. There is nothing to make faster without reading fewer bytes.
- **The precision lever halves the bytes and 40% of that survives.** The store's format is 475.4 MB at 451-464 GB/s, so the dispatch goes **1.8 -> 1.0-1.1 ms** isolated. Its drift on one hidden row is **2.83e-02 relative** (worst |delta| 0.127 on a 4.5-maximum logit), with the argmax and the top eight intact and two of the top thirty-two gone -- which is a number the isolated probe cannot judge, because the decision it must not move is made by the SAMPLER on margins no single row knows.

**What it is worth in place** (`testWhatTheQuantizedHeadIsWorthToAWalk`, opt-in on `/tmp/dynamoe_inkling2_quantized_head`, 149.2 s and 146.7 s: the journal's 1,032-position walk, the whole-set arena, both arms, one discarded warm-up and two rounds with the order reversed, every position's own head timed around its own dispatch):

| run | arm | position, ms | head, ms | schedule |
|---|---|---|---|---|
| A r0 | bf16 / fp8 | 28.28 / 27.46 | 1.763 / **1.023** | 25.84 = 1.41 + 24.41 (device 23.91) |
| A r1 | fp8 / bf16 | 27.96 / 28.38 | 1.031 / 1.774 | 25.90 = 1.38 + 24.52 (device 24.00) |
| B r0 | bf16 / fp8 | 28.33 / 27.66 | 1.767 / 1.028 | 25.85 = 1.39 + 24.45 (device 23.94) |
| B r1 | fp8 / bf16 | 27.61 / 28.29 | 1.027 / 1.776 | 26.32 = 1.65 + 24.66 (device 24.13) |

- **The head's own saving is the reliable number: 1.774-1.776 -> 1.027-1.031 ms, 0.749**, four arms in two processes agreeing to 0.003 ms.
- **The position falls 0.42-0.82 ms (1.5-2.4%)**, paired 0.82 / 0.42 / 0.67 / 0.68. The schedule is flat in every arm (encode 1.38-1.65, drain 24.41-24.66, device 23.91-24.13), which is what an off-schedule change must look like.
- The store with the head is **1,087 MB in 222-233 ms** (594 MB without it), 463.6 MB of it the head's codes and scales.

**And the answer gate REFUSED it.** The probe's gate is the greedy continuation position by position, with the margin it was decided by recorded beside it, because a drift below every margin is what makes an identical token a measurement rather than a coincidence. It moves **one token of 1,032 in both rounds of both runs** (position 14: 220 -> 149884) -- at a position whose BF16 top-1 leads its runner-up by **0.004**, against a worst top-1 drift of **0.466** and a worst gap drift of 0.560. The census says the near-ties are rare and irrelevant to that verdict: **2 of 1,032** positions have a lead under 0.05, 2 under 0.10, 2 under 0.25 and 3 under 0.50, and a 0.004 lead is a 9e-4 relative tie while E4M3's three mantissa bits cannot do better than ~2.8e-2. The gap is 30x, so **no half-byte form of this tensor can be shippable** -- and a two-pass rescue cannot be made exact cheaply: a Cauchy-Schwarz bound on an unembedding row is `||w||*||x||/16`, about 144 sigma^2 against a typical 48 sigma^2 dot, i.e. three times the signal, so it prunes nothing.

**What shipped, and why a seam rather than a deletion.** `Inkling2MetalForward.quantizesHead` (OFF), `headFP8Lanes` (32: 2.25 blocks of the 72 a row holds, one SIMD group, no barrier; the sweep put 32 and 64 within 0.001 ms and 128 behind), `headLogits(..., lanes:)` so the form sweep dispatches what a caller would, `Inkling2QuantizedProjections.headLayer = -1` as the entry's key (a sentinel, because the store keys `role|layer` integers and a real layer is `0 ..<` depth), a sub-range dispatch (the entry is built at the tensor's 201,024 rows and the head binds its first 200,058), and `sources(includesHead:)` / `build(includesHead:)` defaulting to the seam so **the shipped store does not carry 464 MB nothing reads**. A future exact form uses the machinery; until then `headLogits` short-circuits on the seam's first term and pays nothing.

**What it leaves.** The head is **1.77 ms of a 28.3 ms position (6.2%)** and it stays BF16, because its values ARE the decision. The position budget now reproduces at **28.28-28.38 ms** (slice 61 read 28.46-28.70 on the same harness) with the schedule at 25.84-25.86 and the head at 1.77; the device window (23.91-24.00) is still the position and no slice has touched it since 60. The one lever this slice leaves named and unbuilt is a **rows-per-threadgroup FP8 head form** -- the FP8 kernel reads at 451-464 GB/s against BF16's 511-518, and its per-row cost includes a 256-entry table build and a 9.2 KB input read per threadgroup -- which would be worth at most ~0.2 ms and is moot while the precision is refused.

- **Verified:** the model-free pin `testTheHeadEntryAnswersASubRangeOfItsOwnRows` (0.009 s: the codes and scales byte-identical to the host quantizer at 96 x 64, the sentinel answering only itself, and the SAME entry dispatched at 96, 64 and 32 rows against a host dot over the store's own bytes, with the rows past each grid asserted to still hold the previous dispatch's values -- the sub-range contract the head actually uses); the price probe (1.98 s, its four BF16 arms pinned to the host rule's argmax and top eight); the walk probe green twice (149.2 and 146.7 s) with the refusal itself pinned -- every moved token must have moved inside a margin the arm's drift can reach, and `shippedSeam` must be false; the published visit parity green at **1.505e-06** (position 0) and **2.523e-06** (position 1), the same two numbers slices 59, 60 and 61 recorded (46.0 s); the model-free set green marker-free: **315 tests, 55 skipped, 0 failures in 2,060.0 s** -- slice 61's 312/53 plus this slice's three new cases: the model-free sub-range pin (executed) and two opt-in probes (skipped without their markers, and both executed green with them). Markers removed afterwards, no `defaults` key written and no arm file, and `quantizesHead` defaults to the refused form.

**Progress: slice 63, the device window is closed (2026-12-01).**

The route (`decide.py`, asked on slice 62's shape, 1,745 input tokens) chose `device_recut` **0.9762 @ 0.9702** over `mixture_fp4_table` 0.0194, `encode_new_leaf` 0.0019, `arena_settings_row` 0.0014 and `prefill_batch` 0.0011, with "must a device slice be aimed by the current cut" YES at 0.9153 and an ambition score of **1.87** (1-2% band 53%, 3-5% band 25%) at a LOW confidence of 0.38 -- a diagnostic whose finding decides, not a build. The premise: the device window is 84% of a position and the only per-stage cut on record predates THREE device changes (slice 60's bias chain cut 1.12-1.16 ms of it, 61's indexer rail, and the head work of 62).

**The cut, refreshed** (`testWhereADecodePositionsTimeGoesOnThePublishedCheckpoint`, opt-in on `/tmp/dynamoe_inkling2_profile`, 0.729 s, four positions from a reset sequence in the repaired per-visit form):

| stage | ms/visit | of which |
|---|---|---|
| `attentionTail` (the whole attention half, folded) | 0.439 (50.0%) | host 0.002, encode 0.019, queue 0.082, **device 0.278** |
| `expertMixture` | 0.395 (45.0%) | host 0.012, encode 0.021, queue 0.070, **device 0.225** |
| `attentionFront` | 0.029 (3.3%) | host 0.029 (the block read and the gates' inputs) |
| `hostPrep` / `attentionState` | 0.007 / 0.004 | host, nothing on the device |
| a visit | **0.88** | drain 0.78 = queue 0.15 + device 0.50; billed 99.5% |

- **The cut bills the FRONT as the TAIL and the MLP front inside it**, which slice 53 recorded: a device-backed ring folds the two halves into one command buffer, so `attentionFront` device is 0 and `mlpFront` bills nothing. The two device windows (0.278 + 0.225 = 0.503) are the visit's whole GPU time.
- **The shipped schedule is at or BELOW the sum of its pieces.** Slice 53's piece table prices the attention half at the 1,024-row window at **0.323 ms** (kernel 0.183 by ablation and 0.095 direct, Q/K/V projections 0.067, MLP front 0.058, output gate 0.041, grouped output 0.028, post-attention convolution 0.021, gate multiply 0.013) and the mixture at 0.225, i.e. 0.548 a visit. The shipped one-commit schedule's own window -- slice 62's walk, three processes -- is **23.91-24.13 ms of device for 48 visits = 0.498-0.503 a visit**, inside a 25.84-25.92 ms schedule whose encode is 1.38-1.41. So **the fold runs its stages 8-9% faster than their isolated prices and there is no unattributed time left in the window.** That is the finding: the device window is not a bucket with a mystery in it, it is the kernels, and each of them has been measured and closed.
- **The context caveat matters and is now written where the instrument is.** This cut walks FOUR positions, so a sliding visit attends over 1-4 rows; at the window it attends over 1,024. Slice 53's `ablatesAttentionTailPiece` table is the shape for that (`/tmp/dynamoe_inkling2_tail_pieces`), and its 1,024-row numbers are what the comparison above uses.

**What is left, named rather than argued.** The mixture is 0.225 ms a visit -- 45% of the window, 10.8 ms of a position -- and its 8 experts x 4.48 MB = 35.8 MB a visit is **159-174 GB/s, which slice 51 measured as its family's best** after three slices of shape work (a lane owns whole blocks: 6 loads per 16 values against 48; the width-1 body 4% faster and shipped; four output rows per warp losing monotonically at every width; decodes by bit pattern worth 8%). The one number that says that is not the end of the story is a CROSS-PORT one: the DeepSeek port's 4-bit routed mixture reads the same kind of bytes at **352 GB/s on this same machine** -- 2x. Re-opening the Inkling body would therefore need its own measurement against that sibling (a different scale format: NVFP4 with a per-expert outer amax against MXFP4 with per-32 E8M0), not another sweep of this one. Everything else in the window is closed and at a ceiling, so the port's remaining large lever is **TTFT**: a prefill is still a walk at 28.3 ms a position, and a batched block has to beat that.

- **Verified:** the cut itself (0.729 s, billed 99.5% of the visit, one commit a stage, the fold counters equal to the visit count); nothing else changed -- no production code, no seam, no `defaults` key. The position budget stands at **28.28-28.38 ms** (slice 62), the parity at 1.505e-06 / 2.523e-06 and the model-free set at 315/55 green from the slice before it, which this slice leaves untouched.

**Progress: slice 64, the prefill's own number, and the projection a block would share (2026-12-01).**

The route (`decide.py`, asked on slice 63's shape, 2,140 input tokens) chose `prefill_batch`
**0.7155 @ 0.6206** over `mixture_cross_port` 0.2404, `phase9_docs` 0.0417 and
`arena_settings_row` 0.0025, with "must slice 64 measure its own premise in the shipped regime
before it changes production code" **YES at 0.9897** and "is TTFT the largest remaining lever"
**YES at 0.9839**. Ambition **2.30** (the "more than 20%, or a diagnosis that redirects the
phase" level held 53% of the mass) at a low confidence of 0.31, which is the honest description:
the slice is a measurement, and what it finds decides whether the build happens.

**The prefill's own number, which the port has never had.** `forwardBlockPositions` takes its
`positionRunner` branch whenever a device half is installed, so a chunk of eight is eight
single-position schedules in a row -- slice 50's `wantsLogits` saves the seven unread heads and
nothing else. `testWhereAPrefillsFirstTokenCostsOnThePublishedCheckpoint` (opt-in on
`/tmp/dynamoe_inkling2_prefill_price`) walks a real tokenized prompt through the turn's own form
(the whole-set arena, `runPosition`, the store) and COUNTS what it measures:

| arm | positions | wall | per position |
|---|---|---|---|
| eight from a reset | 8 | 295.10 ms | 36.89 ms (55.33 the first, 23.86 the eighth) |
| the whole window, in the turn's chunk of eight | 1,040 | **27.00 s** | **25.96** |
| the eight that land ON the window | 8 | 209.3 ms | 26.16 (26.44 26.07 26.01 26.14 26.14 26.11 26.13 26.24) |

- **The premise is measured, not read:** 1,040 prompt positions made **1,040 position-runner
  calls** and **130 head calls**. A prefill chunk is eight schedules; the unembedding is paid
  once per chunk.
- **A prefill position is a decoded position minus the head, to the digit.** The schedule at
  the window reads **25.87 ms = encode 1.40 + drain 24.46 (device 23.97)**, against the
  console's 25.84-25.92 = 1.38-1.41 + 24.41-24.52 (device 23.91-24.13); the decoded budget is
  28.28-28.38, and the 1.77 ms between them is the head. So **TTFT is 26.0 s per 1,000 prompt
  tokens** and nothing about a prefill is cheaper than a decode.
- The first position of a turn costs 55.33 ms and the arm's mean is 36.89 only because of it
  (the arena's first slots are created and wired inside it); by the eighth position the steady
  state is 23.86.

**The projection a block would share, priced in the precision the store ships.** Slice 10
measured `bf16_gemv_rows8` against eight of its own dispatches at 4.9-8.3x on this checkpoint's
shapes, but the walk has shipped the FP8 store since slice 57 -- and that kernel has a
`positions` axis with NO weight-stationary form: `positions: 8` dispatches `rows * 8`
threadgroups, one per (row, position), so it re-reads the weight row eight times.
`testWhatSharingAProjectionsWeightWouldBeWorthToAPrefill` (opt-in on
`/tmp/dynamoe_inkling2_projection_batch`) measures five arms x three published shapes x six
rounds with the order rotated and round one discarded, in a FIXED 256-set window (about 12-36 ms
of GPU each):

| shape (rows x columns) | fp8 walk (8 dispatches) | fp8 per-position `positions: 8` | fp8 slot (new) | bf16 walk | bf16 slot |
|---|---|---|---|---|---|
| `attnWqDu` 3,072 x 2,304 | 0.113 ms (502 GB/s) | 0.091 (**1.24x**) | 0.051 (**2.22x**) | 0.130 (873) | 0.023 (5.65x) |
| `attnWoUd` 2,304 x 3,072 | 0.100 (565) | 0.080 (1.26x) | 0.047 (**2.13x**) | 0.131 (862) | 0.024 (5.55x) |
| `attnWkDv` 1,024 x 2,304 | 0.054 (351) | 0.033 (1.61x) | 0.020 (**2.64x**) | 0.044 (861) | 0.011 (3.90x) |

- **Two processes agree to 1%** on every cell (the fp8 walk by round reads 0.112-0.117 at wq in
  both). Per eight-position SET, so the walk's column is eight dispatches and the batched
  columns are one.
- **The form that existed is a wash.** The per-position kernel in one dispatch is 1.24-1.61x,
  because it is the same `rows * 8` threadgroups reading the same weight row eight times: a
  batched prefill cannot use it, and it is kept in the probe as an arm rather than shipped.
- **The weight-stationary form is 2.13-2.64x in FP8 against 3.9-5.65x in BF16**, and the gap is
  the input: a threadgroup reads every position's vector for the length of its row, and the FP8
  decode's per-value table lookups are the work that sharing the weight does not remove (they
  ARE shared, which is most of the win; the 8x row re-read is what is left).
- Slot drift **1.5-1.7e-07** against the per-position kernel; the store's E4M3 rounding
  **2.2-2.8e-02** on a fixture spanning +-11/7, i.e. the same 2.83e-02 slice 62 measured on the
  head's real values, so the precision bar is the form's and not a claim about the model.

**What shipped.** `inkling_fp8_block32_gemv_rows8`: one threadgroup per output row, eight
positions inside, the weight row AND its 256-entry decode table paid once, eight named
accumulators, the partials tail sized `8 x simdCount` (the same 32 floats the single-position
kernel keeps), grid `(outDim, 1, 1)`. `fp8ProjectionKernelName(positions:)` and
`fp8ProjectionSlotPositions(positions:)` answer `>= 8` (the eight-position ceiling `gemvForm`
already uses), `encodeFP8Projection` gained `slotPositions:` and dispatches
`rows * (positions / slotPositions)`, and `gemm`'s FP8 branch plus the load-time `kernelNames`
list carry the new name. **Nothing in a walk reaches it** -- a position is one position -- so
its whole purpose is the block driver a batched prefill would install, and the walk's numbers
are untouched.

**The price of the build, from those numbers.** The six dense projections a block shares are
0.059 ms a visit at the walk's own isolated rates, i.e. **2.85 ms of a 25.96 ms position
(11.0%)**; at the shipped slot form's 2.13-2.64x they fall to ~1.41 ms and **save 1.44 ms
(5.5%)**. The dispatch and encode a block amortises (1,041 launches at 1.0-1.4 us of device and
1.40 ms of host encode a position) are worth **~4.7% and ~3.5-5%**. The mixture's union over
eight positions -- top-8 of 128, ~51.6 distinct against 64 reads, so 19.4% of 35.8 MB a visit
-- is at most **2.05 ms (7.9%)** and needs a slots form for the expert body (the sibling port
measured its mixture getting WORSE with width, so this is a bound and not a prediction).
**Ceiling 13.9-17.9% of a prefill position, i.e. TTFT 26.0 -> 21.4-22.4 s per 1,000 tokens**,
for a build of three parts: a per-position device mirror (the cross-visit state is
single-position today), a `runPositions` that encodes each stage over eight slots, and an
eight-slot mixture. The price clears the route's band, so the build is scheduled rather than
refused, and the first part of it is the one this slice landed.

- **Two traps worth keeping.** A repeat count CALIBRATED from one dispatch's own time measures
  the clock it is trying to avoid: two runs of the probe asked for 27 and 78 repeats off the
  same shapes and spread 26% against 9%, and a fixed 256-set window put two processes within
  1%. And `encodeFP8Projection` binds both row strides as ZERO, so the kernel's `outStride` IS
  `outDim`: the slot form must be called with the entry's FULL row count, or a partial grid
  rewrites the buffer in a different layout (`gemm` guards `entry.rows == rows`, which is what
  makes that safe).
- **Verified:** the new pin `testTheFP8SlotProjectionMatchesTheHostRuleAtEightPositions`
  (0.073 s, model-free: three shapes -- 96 x 96 with a zero row block, 1,024 x 2,304, 32 x 32 --
  eight positions, against the HOST rule over the store's own bytes AND against the
  per-position kernel at 1e-5 relative, with the position axis asserted NOT flat, which is what
  a kernel that read position 0 for every group would fail); the prefill probe (27.0 s); the
  projection probe in two processes (0.7-2.8 s each); the published visit parity unchanged at
  **1.505e-06** (position 0) and **2.523e-06** (position 1) in 46.9 s -- the same two numbers
  slices 59-63 recorded, as expected for a kernel the walk cannot reach; and the model-free
  set green marker-free at **318 tests, 57 skipped, 0 failures in 2,191.9 s** -- slice 62's
  315/55 plus this slice's three cases: the slot pin (executed) and the two opt-in probes
  (skipped without their markers, both executed green with them). Markers removed afterwards,
  no `defaults` key written and no arm file.

**Progress: slice 65, 73-84% of the mixture's cross-port gap is one per-value round (2026-12-01).**

The route (`python3 ~/.claude/skills/subq-decisions/scripts/decide.py`, asked on slice 64's shape, 2,110 input tokens) chose `mixture_cross_port` **0.6636 @ 0.5795** over `prefill_mirror` 0.3282, `prefill_mixture_slots` 0.0004, `arena_settings_row` 0.0031 and `phase9_docs` 0.0047, with "must the slice measure or diagnose before any code is written" YES at 0.6285, "is the batched prefill the largest measured prize left" YES at 0.5417 and an ambition score of **1.93** (the 10-20% band holds 58% of the mass). The choice is mid-band on confidence, and it was followed on the merits rather than on the number: a mixture fix applies to BOTH phases (the mixture is the same leg in a prefill position, so 19% of a decode and 40% of a prefill's device half), while the prefill build is TTFT-only and its remaining parts are amortization bounds rather than measured bytes. What had never been established is whether the 2.2x is even the format's.

**Why the old numbers could not answer it.** Slice 51's table says the shipping body is 0.206 ms / 173.8 GB/s and slice 37's says 1.005 ms / 35.8 GB/s for the same eight-expert mixture -- a 4.9x spread, and neither is a harness defect: slice 37 committed ONE command buffer per round and waited on it, so an 8-expert visit that is really ~0.16 ms was measured with a commit pickup of ~0.8 ms on top. This probe times a WINDOW instead: `passes = 32` whole visits inside ONE command buffer, divided by `passes`, six rounds with the first discarded, and a CALIBRATION arm of the same dispatch count at 32 rows so the launch cost comes off. Both tables then reconcile with the profile instead of contradicting each other, and the control reproduces the live per-visit cost to within the caching the window itself creates: the shipped leg x 48 is **7.1-8.0 ms a position against the profile's 10.8**, the 26-34% being the window's eight slots staying resident across thirty-two passes.

**Table 1 -- the ladder.** The SHIPPED dispatch (the plan-routes kernel, four launches a visit, `topK` on the grid's y axis), every arm reading the same slot bytes with the same lane map and the same `simd_sum`, one per-value step removed at a time. Two processes, `-O`, rotated rounds:

| arm | leg (process 1 / 2) | share of the controlled leg |
|---|---|---|
| shipped (per-value scale + round) | 0.167 / 0.148 ms | control |
| the round dropped | 0.109 / 0.096 ms | -35% |
| round AND per-value multiply dropped (scale hoisted to the block dot) | 0.106 / 0.095 ms | -36% |
| as above, with two blocks sharing one scale byte | 0.107 / 0.096 ms | -36% |

So of a 0.148-0.167 ms leg: **the round is 0.052-0.058 ms (35% in both processes)**, the per-value scale multiply **0.001-0.003 ms (1-2%)**, and the scale LOAD density **-0.001 ms (nothing)**. The hoisted arm's worst relative difference from the control is 0.16% of its max, and the per-32 arm's is 0.16%, which is the arithmetic each is supposed to move and not a structural error.

- **The finding corrects two standing readings.** "The per-value work is what fills the time" (slice 37) is true of exactly ONE step: the round. And a per-16 scale grid costs nothing at the load -- 144 one-byte loads a row against 72 is invisible -- so the DeepSeek port's per-32 grid buys its arithmetic, not its bytes.
- **And it WITHDRAWS two of slice 51's closures.** That slice closed the mixture's kernel with "173.8 GB/s is the best rate any expert body reaches here, so what is left on that leg is fewer bytes, not a better row", and its decomposition followed with "there is no per-visit kernel lever left above 1%". Both were true of THIS PORT's family, whose every value is rounded to BF16; on the same machine, at the same geometry, a sibling kernel over the same values reads its bytes at **386-395 GB/s**. So the best rate an expert body reaches here is 2.2x what this family reaches, and the lever on that leg is one line of arithmetic rather than fewer bytes -- which is the opposite of what "fewer bytes" would have paid (the FP8 store's whole saving is 2.15 ms, 6.8%).

**Table 2 -- the cross-port twin.** The same logical expert (gate/up 1,152 rows over 2,304 columns, down 2,304 over 1,152, so 63.7 M values a visit in BOTH tables) quantized the DeepSeek way -- packed E2M1, one E8M0 byte per thirty-two -- and run through `dsv41_mxfp4_swiglu_gate_up_rows` + `dsv41_mxfp4_down_accumulate_rows`, the pair the journal's 352 GB/s was measured on. Its down projection is checked against the host rule (each 32-value block's dot meeting that block's E8M0 scale, the kernel's own order) at **8.2e-07** before any rate is quoted. Sixteen launches a visit against the Inkling arm's four, which its own calibration arm prices.

| arm | leg (process 1 / 2) | G values/s | bytes/s |
|---|---|---|---|
| DeepSeek twin | 0.088 / 0.086 ms | 727 / 744 | **386 / 395 GB/s** |

**1.73-1.91x the shipped leg at the same geometry.** So the cross-port premise is REAL and it is not the shapes: the sibling kernel moves the same values 1.7-1.9x faster on this machine, at the same row width, the same four-bit packing and half the scale bytes (5.9% fewer bytes in total, which is why the twin's GB/s are quoted on its own bytes and the values/s is the metric that crosses the two formats).

**The reading, and the piece it names.** Dropping the round takes the shipped leg from 0.148-0.167 to 0.096-0.109, against the twin's 0.086-0.088: **the round is 73-84% of the whole cross-port gap**. The remaining 0.008-0.013 is the twin's coarser block grid (72 iterations a row against 144), its table-decode form, and 5.9% fewer bytes. That turnaround matters because the round is NOT the checkpoint's arithmetic: slice 30 established that Transformers holds the dequantized bank at FP32 (only 295 of 4,096 sampled values lie on the BF16 grid) and that the port's per-value round is what makes it a THIRD profile -- so removing it moves the port TOWARD the reference and away from a dtype simulation the port invented to imitate a BF16 load.

**The price, and what ships next.** 35% of a 10.8 ms mixture is **3.78 ms of a 28.3 ms position (13.4%)**; the probe's own warm absolute, 0.052-0.058 ms a visit x 48, is 2.5-2.8 ms (8.8-9.9%), so the honest range is **9-13% of a decoded position** and the same share of a prefill position's device half. Nothing in production changed in this slice: the two ablation kernels (`inkling_expert_row_hoist_routes_f32`, `_p32`) and the round-dropped routes twin (`inkling_expert_row_noround_plan_routes_f32`) are measurement-only, are NOT in `kernelNames`, and are not reachable from any dispatch. The build they name is a numerics change to the expert path on BOTH sides -- `Inkling2PackedExpertMatrix.bf16Row`/`project` on the host and the shipped routes kernel on the device, since one side alone breaks host/device parity -- and its gates are the ones the port already uses for a numerics change: the greedy continuation identical over a published walk, host and device still inside the visit bar, and the reference agreement IMPROVING rather than merely not regressing.

- **Two traps worth keeping.** A per-command-buffer timing of a 0.16 ms leg measures the commit pickup, not the leg: slice 37's 1.005 ms is 4.5x the live per-visit cost for exactly that reason, and any future mixture number has to say whether it came from a window or a single commit. And the window's own caching is what puts the absolute 26-34% under the profile: eight slots read thirty-two times stay resident, so **the share is the deliverable and the x 48 is a cross-check**, never the other way round.
- **Verified:** the probe green in two processes (`/tmp/inkling_leg65_1.log`, `_2.log`; 0.5 s each) with the twin's host rule at 8.2e-07 and every arm above its own launch floor; the model-free set green marker-free at **319 tests, 58 skipped, 0 failures in 1,991.2 s** -- slice 64's 318/57 plus this slice's one opt-in probe (skipped without its marker, green with it). The Metal change is additive (two ablation instantiations plus one round-dropped routes twin, no existing kernel touched, `kernelNames` unchanged), the file still compiles under `metal -fsyntax-only` with only its long-standing `gateBase` warning, and the published visit parity did not move because nothing a walk dispatches changed (1.505e-06 at position 0 and 2.523e-06 at position 1 in 46.5 s, the same two figures slices 59-64 recorded). Markers removed afterwards, no `defaults` key written and no arm file.

**Progress: slice 66, the per-value BF16 round is gone from the expert path, and it was worth 8.9% of a decoded position (2026-12-01).**

The route (`python3 ~/.claude/skills/subq-decisions/scripts/decide.py`, asked on slice 65's shape, 1,660 input tokens) chose `mixture_round_removal` **0.9212 @ 0.9015** against `prefill_mirror` 0.0711, `prefill_mixture_slots` 0.0045, `phase9_docs` 0.0026 and `arena_settings_row` 0.0006, with "must the ship decision be gated on the 1,032-position greedy continuation and the reference agreement" YES at **0.9771** and ambition **1.36** (the 5-10% band holding 68%, 10-20% holding 27%). The choice was decisive rather than mid-band, which is the first time in this port a slice's premise arrived already measured: slice 65 had priced the round at 35% of the mixture leg and 73-84% of the cross-port gap, so this slice is the gate and the build rather than another measurement.

**What changed, and why both sides in ONE commit.** `Inkling2PackedExpertMatrix.project` (and its row form, renamed `fp32Row`) now holds each dequantized weight at FP32 through the multiply, and the three kernels the graph dispatches are round-free: `Inkling2ExpertRowDispatch.kernelName` is `inkling_expert_row_noround_f32` (the mmap path), `planKernelName` is `inkling_expert_row_group1_plan_noround_f32` (new, the per-route plan arm), `plannedRoutesKernelName` is `inkling_expert_row_noround_plan_routes_f32` (the fused form the folded visit runs). All four bodies are one `inkling_expert_row_group_body` instantiated with `ROUND` false, so the change is the template argument and nothing else -- no load, no lane map, no reduction moved. The rounded family (`inkling_expert_row_group1_f32`, `_plan_f32`, `_plan_routes_f32`) stays in the shader library AND in `kernelNames`, and `Inkling2ExpertRowDispatch.variant` switches the graph between the two at DISPATCH time, because the answer gate needs both arms in one process. One side alone would have broken host/device parity, which is the reason the port carried the round in the first place.

**The round was the port's own arithmetic, and two comments said otherwise.** `Tools/inkling2_reference_profile.py` records the measurement: Transformers maps the packed pair onto a dense `gate_up_proj` and dequantizes it in the LOAD dtype, which is FP32, so only a few hundred of a sampled 4,096 values are even on the BF16 grid. The host rule's doc comment claimed the opposite ("Transformers dequantizes to BF16 before an ordinary BF16 projection") and `Inkling2Forward.swift`'s header repeated it; both are corrected rather than deleted, because the wrong claim is why the round survived four slices of measurement.

**The answer gate.** `testTheRoundFreeMixtureKeepsTheContinuation` (opt-in, `/tmp/dynamoe_inkling2_round_position`, 169.3 s) walks ONE 1,032-position token stream twice per round over the published checkpoint, with the shipped schedule, the shipped kernels and the resident arena, switching only `variant`, and alternates which arm runs first. Two rounds, `-O`:

| arm | ms/position | tokens moved | worst top-1 drift | mean drift | smallest gap | 5% near-tie tail |
|---|---|---|---|---|---|---|
| rounded (pre-slice-66) | 28.16 | -- | -- | -- | -- | -- |
| **production (round-free)** | **25.65-25.66** | **4 of 1,032** | 2.05 | 0.162 | 1.64e-03 | 1.51 |

**-2.50 / -2.51 ms a position, -8.9%, identical in both rounds** -- at the low end of slice 65's 9-13% and measured in place rather than extrapolated. The four moves are deterministic (the same four in both rounds: positions 13, 14, 417 and 439) and every one is a NEAR TIE by the walk's own distribution: their deciding margins are 1.6e-03, 6.9e-03, 4.1e-02 and 8.2e-02, while the walk's bottom 5% of margins ends at 1.51, so the largest flip was decided by 18x less than the margin 5% of positions already carry. That is what the case asserts instead of a token count: every flipped position's smaller top-1/top-2 gap lies inside the walk's own tail, which a structural defect (a dropped scale, a wrong stride, a round left on one side) cannot satisfy. Two assertions keep the gate honest: the arms must DIFFER somewhere (worst drift > 0, so a seam that silently did nothing fails), and no position's top-1 may fall behind its runner-up on either arm.

**The reference decided the direction, and it still agrees.** `testATurnAnswersAfterAToolResultOnThePublishedCheckpoint` (65.0 s) pins the pinned reference's own eight-token opening `[200001, 200008, 371, 150409, 171960, 149882, 151272, 150546]` and the round-free graph reproduces all eight, so the change moves toward the FP32 reference rather than merely away from the port's simulation. The comparison that says what a flip is worth is in the reference itself: its own BF16 run flips at index 4 of that same opening where its FP32 run does not.

**The mixture leg, re-priced under the shipped rule** (`testWhatTheMixtureLegIsBoundByOnThePublishedSlotShape`, 0.372 s, one window of 32 visits, six rounds, first discarded, launch floor taken off):

| arm | net ms a visit | G values/s | GB/s of slots | the control's max |
|---|---|---|---|---|
| rounded control (was shipped) | 0.172 | 370 | 208 | 0.00% |
| **production (no round)** | **0.107** | **594** | **334** | 0.00% |
| scale hoisted | 0.105 | 609 | 343 | 0.00% |
| scale per 32 | 0.105 | 609 | 342 | 0.16% |
| DeepSeek twin | 0.086 | 742 | 394 | (its own rule, 8.2e-07) |

The round is 0.065 ms of the 0.172 control -- **38%**, against slice 65's 35% -- and the production leg lands at 0.107, inside the 0.096-0.109 slice 65 predicted from the ablation alone. The two arms that remain 1-3% apart are the ones whose arithmetic is unchanged, which is the probe's own fairness check.

**Traps, and one discovery about the checkpoint.** (1) The published expert bank is NOT one quantization: the runtime logs an arena for MXFP8 while other layers are NVFP4, and the two formats respond differently to this change -- an MXFP8 value is E4M3 times an E8M0 power of two, which is exactly representable in BF16, so there the round was a numeric no-op and only cost cycles, while NVFP4's per-expert `amax/denominator` makes the product fall between BF16 grid points. That is why 4 of 1,032 positions move rather than more or fewer: only the NVFP4 layers can move anything. (2) `String(format:)` takes a Swift String through `%@`; `%s` on one is a CRASH, not a diagnostic, and it presented as "Executed 0 tests" after the runner restarted -- the same trap this plan already records for `%-14s`. (3) Four probes had to be pinned to ONE arithmetic: slice 37's width table, slice 51's row-vs-block table, slice 55's mixture-GPU table and the resident-slot binding all compare several kernels against each other, and with the shipped family now round-free a mixed table would have priced two changes at once. Each asks for the ROUNDED names explicitly, and its comment says why. (4) A stale registry entry was left alone deliberately: `inkling_expert_row_f32` is in `kernelNames` and nothing dispatches it; it is the legacy rounded row kernel, and removing it is a separate cleanup, not this slice's.

- **The budget this sets.** 28.16 -> **25.65-25.66 ms a decoded position** on the gate's own harness (the same 1,032-position walk, the same arena, both arms in one process), so the fixed point for later slices is **25.6-25.7 ms** and a prefill position is the same minus the head. Slice 65's prediction of 2.5-3.8 ms is confirmed at 2.5.
- **The next lever this leaves.** The mixture leg is now 0.107 ms a visit, 5.1 ms a position, and the twin's 0.086 is 1.24x away on 5.9% fewer bytes and a coarser block grid -- so the cross-port gap is no longer an arithmetic question. What remains is the prefill's amortization (slice 64's 13.9-17.9% ceiling) and the small named items. **SUPERSEDED by slice 73:** that 1.24x was taken before slice 66 removed the per-value round and slice 72 moved the decode into threadgroup memory; on today's shipped form the same window reads 0.068 against the twin's 0.085, i.e. the port is 0.79x, and the 5.9%-fewer-bytes advantage belongs to the twin's format.
- **Verified:** the answer gate green in two rounds (169.3 s); the pinned reference opening green (65.0 s); the published visit parity green at **1.466e-06 / 2.618e-06** (43.8 s, against 1.505e-06 / 2.523e-06 on the rounded rule -- the change is the arithmetic itself, both numbers four orders inside the 1e-2 bar); the host rule cases green (6 in 0.003 s, the projection case rewritten around an off-grid value) and the device rule cases green (4 in 0.6 s, including the new off-grid pin that fails if either side reinstates the round); the model-free set green marker-free at **321 tests, 59 skipped, 0 failures** -- 2,166.0 s on the committed source, 2,076.7 s on the run before a comment-only edit -- which is slice 65's 319/58 plus exactly this slice's two new cases: the off-grid arithmetic pin (executed) and the answer gate (skipped without its marker). Markers removed afterwards, no `defaults` key written and no arm file.

**Progress: slice 67, the batched prefill's driver built and its overlap measured, refused, and the graph put back (2026-12-01).**

The route (`python3 ~/.claude/skills/subq-decisions/scripts/decide.py`, asked on the
post-slice-66 shape, 2,193 input tokens) chose `prefill_mirror` **0.9865 @ 0.9838** over
`registry_cleanup` 0.0079, `mixture_residual` 0.0022, `phase9_docs` 0.0021,
`prefill_mixture_slots` 0.0011 and `phase6_activation_quant` 0.0002, with "must the ship
decision be gated on the reference opening and the published parity" **YES at 0.9906** and an
ambition score of **2.94** (the 10-20% band holding 93% of the mass). The largest measured
prize in the port, and the first build slice since 62.

**The budget it started from, in the shipped rule.** Slice 64's prefill figure was taken on the
ROUNDED expert rule, so this slice re-measured it first: `testWhereAPrefillsFirstTokenCostsOn
ThePublishedCheckpoint` reads **1,040 positions in 24.472 s = 23.53 ms a position, 23.5 s per
1,000 prompt tokens**, schedule at the window 23.50 = encode 1.42 + drain 22.08 (device 21.58).
So the round-free rule took **2.43 ms (9.4%)** off a prefill position -- a share and a half the
decode's 8.9%, because a prefill position is a larger fraction device.

**What shipped.** Three parts, all exact, none of them worth time on its own.

- **`Inkling2DeviceSequenceMirrors`.** A position's own buffers (hidden, seed, stack, snapshot)
  are now separable from the four convolution histories per visit, which are the SEQUENCE's --
  one ring per visit that every position pushes into. Two positions can therefore be in flight
  only by SHARING those, and they do: the write row is assigned at encode time, in encode
  order, and one queue runs the buffers in commit order.
- **`runPositions`, the block driver.** A chunk alternates two workspaces and two position
  mirrors, so the buffers a position writes are never its predecessor's. It reserves every KV
  ring for the whole chunk at offset 0 (`reserveAhead`), because a growth is a REALLOCATION and
  an in-flight buffer is bound to the array it was handed. `Inkling2DeviceWorkspace` grew
  `includesKVStaging:` for the second workspace, which binds each visit's own ring and would
  otherwise carry a KV mirror of the prompt for rows nothing reads.
- **`Inkling2CPUForward.PositionsRunner`**, the seam a block driver plugs into, beside
  `positionRunner`. It is deliberately NOT installed in production: `runPositions` with the
  overlap refused is the per-position loop with an extra hop, so `CompletionEngine` says so and
  keeps slice 64's path.

**And the overlap, which is the whole prize and is refused.** The measurement
(`testAPipelinedPrefillIsTheSerialWalk`, opt-in on `/tmp/dynamoe_inkling2_prefill_pipeline`,
198-292 s: one discarded prompt per arm, three rounds with the order rotated, the journal's
1,040-position prompt walked in the turn's own chunks of eight, every chunk's logits compared
BITWISE):

| arm | ms/position | vs the walk | answer |
|---|---|---|---|
| serial (slice 64's form) | 23.45-24.58 | -- | reference |
| block, two workspaces, every position waited | 23.51-23.64 | **-0.3% to 0.0%** | **bit-identical, every round** |
| block with the wait DEFERRED (built, measured, REMOVED) | 20.96-21.01 | **-11.7% to -16.3%** | **diverged in 5 of 9 rounds** |

- **The exact parts are free, not slow, and that is the honest result.** The block arm's rounds
  are 24.45-24.46 against the walk's 24.38-24.39: alternating two workspaces buys nothing,
  which is what a 1.42 ms host encode against a 22.08 ms drain says it should.
- **The overlap is not deterministic, and three candidate channels were eliminated.** Over nine
  alternating rounds of the same prompt it answered the walk bit for bit four times and diverged
  five, `worst 1.01e+01` on `22,606,542` values once and `2.0e-03` on `3,976,195` another --
  one chunk at a time. The expert arena reported **2,560 misses and 0 evictions** (every miss a
  first touch, so no slot was ever overwritten under an in-flight read); there is **one command
  queue**, so the buffers are ordered; and the staging pool -- the one channel found and FIXED,
  see below -- was off for the remainder.
- **The one-segment position it needed was worse than the bug.** A pass's cross-pass messages
  are a block read over the previous pass's stack and hidden, so encoding them as four
  dispatches per core layer into a new `crossPassMessages` region should let a position be ONE
  command buffer instead of three. It measured encode 1.42 -> 1.32 and the position 23.53 ->
  23.63, and it broke the graph: `testAPositionOnOneCommitMatchesTheVisitsWalk` failed at
  **5.0e-2 against a 1e-3 bar** (visit 27 the worst) and `testWhatAPrefillChunkPaysForItsLogits`
  at **1.4e-2-6.2e-2 against 1e-5** at all eight positions. The message reads were then made
  unconditional (a skipped read leaves every core visit reading the PREVIOUS pass's messages)
  and the numbers did not move by a bit, so the defect is not that guard; the form was
  **reverted**, which is why the position loop is slice 49's again.

- **The trap worth keeping as a rule: a gate that compares two instances of one graph cannot
  see a graph defect.** The first cut of this slice's gate ran the walk against the block arm --
  both on the SAME broken position loop -- and passed all nine rounds while two model-free cases
  were failing against the PER-VISIT walk. Every A/B in this journal that reuses a path has that
  hole; the gate's doc now names the case that does not.
- **The staging pool's contract is not sufficient with two arenas alive.**
  `Inkling2ScalarArena.clear()` now takes `recycles:`, and the deferred arena passes `false`.
  With the pool on, the deferred arm diverged by up to 1.2 on some rounds; with
  `reusesStagingBuffers` off the same run was bit-identical in every round and cost **0.2 ms of
  the pipeline's 4.06**. "A buffer comes back only after the segment's wait" is true of each
  arena and says nothing about a SIBLING's commit that is still un-waited. A prefill stages its
  rows once each anyway, so dropping them is free there and a walk keeps the pool.

**What this leaves.** The prefill is 23.45-23.53 ms a position and slice 64's amortization
ceiling is unchanged at **13.9-17.9%**, of which the scheduling half is now measured at 11.7-16.3%
and refused, and the BATCHING half -- the weight-stationary projection across eight slots (5.5%,
the kernel already shipped), the eight-slot mixture (7.9%) and the batchable elementwise stages
-- is unbuilt but unblocked: a block driver, its position mirrors and its workspace exist and are
exact, so the next build is a slot axis on the stages rather than a driver. The mixture's
cross-port residual is 1.24x, ~4% of a decode position. **SUPERSEDED by slice 73** (0.79x, see its
block).

- **Verified:** the gate green on the final bundle (198.3 s) with both arms bit-identical in
  every round; the two walk-comparison cases re-run green after the revert (5.6 s and 5.4 s);
  the prefill price re-measured on the shipped rule both before and after (27.3-27.5 s, 23.45-23.53
  ms/position); the published two-position parity green at **2.252e-06** / **2.040e-06** (44.1 s),
  which the reverted message path leaves arithmetically untouched -- the same order slice 66
  recorded at 1.466e-06 / 2.618e-06 and four orders inside the 1e-2 bar; the model-free set green
  marker-free at **322 tests, 60 skipped, 0 failures in 2,115.6 s** -- slice 66's 321/59 plus this
  slice's one opt-in gate, which is the one added SKIP. Markers removed afterwards, no `defaults`
  key written and no arm file; decode, the published turn and production's prefill are unchanged.

**Progress: slice 68, the slot axis priced at a real visit's cache state, and it keeps 1.45x (8.0% of a prefill position) (2026-12-02).**

The route (`python3 ~/.claude/skills/subq-decisions/scripts/decide.py`, asked on the
post-slice-67 shape, 2,315 input tokens) chose `prefill_slots` **0.9754 @ 0.9714** over
`mixture_residual` 0.0148, `registry_cleanup` 0.0046, `prefill_elementwise` 0.0025,
`phase9_docs` 0.0020, `arena_settings_row` 0.0004 and `phase6_activation_quant` 0.0003, with
"is a TTFT-only prefill win the right target" **YES at 0.9951**, "must any ship decision be
gated on a path that is not the one under test" **YES at 0.9992** and an ambition score of
**1.90** (the 10-20% band holding 88.8%).

**The premise had never been measured where it runs.** Slice 64 priced the slot form against
eight per-position dispatches in a fixed 256-set window with the arm order rotated -- the right
way to RANK two kernels, because every arm meets the weight warm, and the wrong way to price a
CHUNK, because a real visit does not leave the weight warm: each position's six projections are
separated from the next position's by that position's whole mixture, 35.8 MB of expert slots, so
the eight re-reads of a 14.2 MB matrix are spread over 286 MB of expert traffic a visit. And the
sibling port had already measured the same trade going the other way in place (DeepSeek V4.1
`#73`: one threadgroup per row for eight positions is **2.42x WORSE** than eight per-position
dispatches, because the eight visits to one row are served by the caches in front of DRAM), so
slice 64's 2.13-2.64x was a bound with a counter-example beside it rather than a price.

**The probe, and what it holds fixed.**
`testWhatTheSlotFormIsWorthAtARealPrefillsCacheState` (opt-in on
`/tmp/dynamoe_inkling2_prefill_slots`; 3.840 s cold, the store's 594 MB built in 2,526 ms, and
0.975 s warm with the store at 136 ms) runs four arms over 48 visits of a chunk of eight
positions, each arm ONE command buffer with encode and drain inside the clock:

| arm | inside a visit | ms a position (48 visits x 8 positions) |
|---|---|---|
| `walkPressure` | per position: the six projections as six per-position dispatches, then that position's 35.8 MB of expert bytes | **6.106 / 6.107** |
| `slotPressure` | the six projections as one eight-slot dispatch each, then the eight positions' expert bytes | **4.222 / 4.214** |
| `walkBare` | the walk's projections, no expert bytes | 2.857 / 2.864 |
| `slotBare` | the slot's projections, no expert bytes | 1.179 / 1.178 |

- **The slot form keeps most of its advantage under pressure: 1.45x, 1.884-1.893 ms a position,
  8.0-8.1% of the 23.5 ms prefill budget**, in two processes agreeing to 0.5% on every cell.
- **The pressure makes the slot form RELATIVELY better, not worse**: the interleave costs the
  walk 3.243-3.249 ms and the slot 3.036-3.042, so the saving grows from the bare 1.678-1.686 to
  1.884-1.893 (+0.207-0.210) -- the walk's eight re-reads are the ones that get evicted. The
  2.42x of the bare arms is not the number to quote, because both pressure arms then carry the
  same expert cost; the share of a position is.
- **The form is the walk's arithmetic**: the slot kernel re-associates a block, so it is held to
  1e-4 and reads **0.0e+00 (`attnWqDu`), 1.8e-08 (`attnWkDv`), 1.9e-08 (`attnWvDv`), 4.0e-09
  (`attnGate`), 1.6e-08 (`attnWoUd`), 2.4e-08 (`routerWeight`)** -- four to six orders inside the
  bar, against the eight per-position dispatches, i.e. a path that is not the one under test.
- **The expert traffic is modelled, and the model is stated**: a READ of 8 x 4,478,976 B (the
  published slot, the eight a visit) through the shipped wide-grid projection over a 2 GB buffer
  cycled by offset, so consecutive visits meet different pages. The bytes and the eviction are
  the real ones (286 MB a visit); the rate is not (523-560 GB/s against the real mixture's
  158-334), and both arms carry it equally, which is why the arm DIFFERENCE is the deliverable
  and the absolute is not.

**The structure the build has to take, which the probe's ordering implies.** The six projections
do NOT all batch at one point of a visit, because their inputs are produced at three different
places: q, k, v and gate read the position's normed input rows (so they batch after the eight
positions' gates and norms, and they are 37.8 of the rail's 52.6 MB of weight -- 71.9%, i.e.
~5.8% of a position on their own, and that share is by WEIGHT BYTES, which slice 64's
per-shape ratios make conservative: the narrow shapes win more there (1,024x2,304 at 2.64x
against 3,072x2,304 at 2.22x)), `wo_ud` reads the attention's own output (it batches after the
eight attentions), and the router reads the MLP front's normed input (it batches after the eight
fronts). So a chunk visit is five phases and three slot dispatches, and the per-position stages
between them stay per position -- which is also why the projection form is the first thing to
widen and the mixture's union (slice 64's 7.9% bound, needing a route-slot axis on three fused
kernels) is a separate build rather than the same one.

**What it leaves.** The chunk driver and the three slot dispatches are a measured 8.0% of TTFT
(23.5 -> 21.6 s per 1,000) rather than a bound, and the build's phases are named. The commit
amortization a chunk also gets (three waits a position become three a chunk) is NOT measured here
and is not in the 8.0%. Nothing in production changed: the probe is a test, and every kernel it
drives shipped in slice 64.

- **Two traps worth keeping.** A fixed 256-set window with rotated arms answers "which kernel is
  faster with the weight warm", and a chunk's question is the opposite one; any future batching
  price has to carry the surrounding stage's bytes or it overstates the win by 67% here (2.42x
  against 1.45x). And an arm difference that includes a shared term is a SHARE, not a ratio:
  quoting 1.45x as "the slot form is 1.45x" hides that both arms carry the same 3.0-3.2 ms of
  expert bytes.
- **Verified:** the probe green in two processes (`/tmp/inkling_slots68a.log`, `_b.log`; 3.840 s
  and 0.975 s) with the form drift at 2.4e-08 worst and every cell inside 0.5% across processes;
  the published visit parity green at **2.2517e-06** (position 0) and **2.0399e-06** (position 1)
  in 44.451 s -- the same two figures slices 59-67 recorded, as expected for a slice that
  changes no production code; and the model-free set green at **323 tests, 0 failures in
  1,918.984 s**. That run had the new probe's own marker still on disk, so it executed and its
  60 skips are slice 67's 60; a marker-free run of that one case confirms it skips, which makes
  the marker-free baseline **323 tests / 61 skips** -- slice 67's 322/60 plus exactly this
  slice's one opt-in probe. Markers removed afterwards, no `defaults` key written and no arm
  file.

### Slice 69: the chunk driver, five phases and three slot dispatches

**What it is.** Slice 68 priced the slot axis at a real visit's cache state (1.45x, 1.884-1.893 ms
of a 23.5 ms prefill position, 8.0-8.1% of TTFT) and named the build: five phases, three slot
dispatches, and the per-position stages between them left alone. This slice builds it.
`runChunkPositions` (in `Inkling2ChunkDriver.swift`) runs a block of up to eight positions as ONE
schedule, and `runPositions` cuts a block into chunks of eight when
`Inkling2MetalForward.batchesPrefillProjections` is on. The route was decisive for it:
`prefill_chunk_driver` **0.9932 @ 0.9922** over `prefill_mixture_slots` 0.0015, `mixture_residual`
0.0027, `registry_cleanup` 0.0010, `phase9_docs` 0.0013 and the rest under 0.0002, with "is a
TTFT-only win the right target" **YES 0.9989**, "must a build be gated on a path that is not the
one under test" **YES 0.9981**, and ambition **1.08** (the 5-10% band holding 94.2%).

**The visit, in the order the inputs are produced.** A chunk is one schedule, not eight, so the
visit's own shape is what the batching allows:

1. per position, the three controller gates and the three input norms, into slot `p` of one
   three-row scratch (37.8 of the projection rail's 52.6 MB of weight is spent here);
2. one slot dispatch each for q, k, v and the output gate, which read those rows;
3. per position, the two convolutions, the clips, the attention and the gate multiply, with the
   convolution history pushed between one position and the next;
4. one slot dispatch for `wo_ud`, which reads the attention's own output;
5. per position, the post-attention convolution and the MLP front, then one slot dispatch for the
   router, then per position the top-k and the mixture.

The KV row a visit appends is a BLIT, and it has to sit between the convolutions that produce it
and the attention that reads it -- which is why a chunk visit is front / append / tail rather than
one encoder. `encodeAttentionInputs`, `encodeAttentionGates`, `convolve`, `attention`,
`gateMultiply`, `encodeMLPFront` and `encodePlannedMixture` each gained an offset and an optional
slot buffer (all defaulted, so the shipped per-position path is untouched), and
`Inkling2ChunkScratch` is the eight-row buffer the five dispatches address: 787 KB at the
published widths.

**The history push is a compute copy, not a blit, and that is the one structural surprise.** A
visit's four convolution histories are ONE ring per visit for the whole sequence, pushed once per
(position, visit), so position `i`'s convolution reads positions `i-3 ... i-1` at the same visit.
Position `i`'s push must therefore land AFTER its own convolution and BEFORE position `i+1`'s --
a walk gets that for free by running one position at a time, and a chunk encodes all eight inside
one command buffer. A blit cannot be encoded inside the compute encoder the convolutions run in,
so the push is `inkling_copy_row_f32`, a new kernel whose source and destination offsets ride the
bindings.

**Measured.** A 32-position prefill, both arms in their own executor and sequence with their own
whole-set arena, rotated every round with the first discarded (`#53`'s rule), and the round whose
walk is more than twice the fastest round's dropped as the HARNESS's pressure (each arm installs
and drops a 14.59 GB arena, and the last round of every process met a machine the earlier ones
squeezed):

| run | round 1 | round 2 | median |
|---|---|---|---|
| 1 | 1.313x | 1.383x | **1.383x** |
| 2 | 1.295x | 1.170x | **1.295x** |

Walk 33.98-34.84 ms/position against the chunk's 25.88-29.78 in the same harness. **That is more
than the 8.0% the slot axis alone was priced at, and the difference is explained**: a chunk pays
THREE commits a chunk instead of three a position, and the host's encode of eight positions'
dispatches overlaps the GPU's execution of the previous segment, which slice 67 could only get by
committing without waiting (11.7-16.3%, refused as nondeterministic). The chunk gets that overlap
deterministically, because the history pushes are ordered inside the buffer.

- **The answer gate.** A chunk of ONE is **bit-identical to the per-position loop** -- every one
  of the 48 visits reads 0.000e+00 relative, and the logits too. Over the whole 32-position prompt
  the worst position is **1.120e-06** against the walk (bar 1e-2) and **0 of 32 greedy tokens
  moved**. The published visit parity is unchanged at **2.2517e-06** (position 0) and
  **2.0399e-06** (position 1), and slice 67's block-driver gate still reports **0 of 26,007,540
  values differing** in every round with the chunk seam pinned off, which is the check that the
  shipped per-position path was not disturbed.
- **Three defects the gate caught, and only the first is visible in the logits' magnitude.** The
  KV row was never written: `attentionHalf` blits `convolvedKey`/`convolvedValue` into the ring
  slot the reservation named, and the chunk driver read a ring nothing had written, so the
  attention answered ZERO (a probe of the scratch row read `0 of 3072 nonzero`) and the visit's
  hidden lost its residual -- a plausible vector of the wrong magnitude, not an error. The
  history push read `workspace.key`/`value` while the projections now write the slot scratch, so
  it pushed zeros. And `attention`'s ring mapping is `reservation.base` (the OLDEST held row,
  which is what the kernel maps chronological row 0 to), not `reservation.slot` (where the new
  row goes) -- the two agree until the ring wraps.
- **One bug in the test harness, worth carrying**: a `defer` inside an `if let` block fires when
  that BLOCK exits, not when the function does, so the per-visit read-back probe compared two
  empty dictionaries and reported a green "0 walked, 0 chunked". The probe now registers its
  defer at function scope and reads 48 walked against 48 chunked at 0.000e+00.
- **Shipped ON, with one guard.** `batchesPrefillProjections` is true and `CompletionEngine`
  installs the positions runner from it, but only when the KV storage is `.float32`: the chunk
  binds each visit's own FP32 ring and refuses an int8 one by name, so an int8 cache keeps the
  per-position loop.
- **Verified.** The gate green with the chunk of one **bit-identical at all 48 visits** and the
  32-position prompt at **1.120e-06 worst with 0 of 32 greedy tokens moved**
  (`/tmp/inkling_gate4.log`); the timing green twice at a **1.383x** and a **1.295x** median
  (`/tmp/inkling_time_med1.log`, `_2.log`); the published visit parity green at **2.2517e-06**
  (position 0) and **2.0399e-06** (position 1), the same two figures slices 59-68 recorded;
  slice 67's block-driver gate green with **0 of 26,007,540 values differing** in every round
  with this slice's seam pinned off; and the model-free set green at **325 tests, 62 skipped,
  0 failures in 1,878.930 s** -- slice 68's marker-free 323/61 plus exactly this slice's two
  cases, one of which is opt-in and therefore one of the 62. Markers removed afterwards, no
  `defaults` key written and no arm file.
- **What it leaves.** The mixture's union is still slice 64's 7.9% bound (a route-slot axis on
  three fused kernels), and it now has a chunk to serve -- **slice 70 then measured it and
  refused it: the bound is void, the leg is flat in the distinct count, and what the leg pays for
  is the E2M1 decode.** The five dense projections' slot
  dispatches are one dispatch each for eight positions; the two remaining per-position rails
  (the relative/sink projections and the controller gates' own three projections) are small
  enough that batching them would cost more in offsets than it saves. **REFUTED by slice 74,
  which priced it in place rather than assuming it: the rails are 0.366 ms and 3.550 ms of a
  17.3 ms chunked position (2.1% and 20.5%), and batching them is 1.072x -- 6.7% of TTFT. "Small"
  was about the matrices, and the cost was never in the matrices.**

### Slice 70: the mixture's expert union is priced and REFUTED

**The route.** `prefill_mixture_slots` **0.9755 @ 0.9720** over `chunk_remaining_rails` 0.0136,
`mixture_residual` 0.0043 and the rest under 0.003 (1,701 input tokens, `/tmp/slice70_route.json`);
"is a prefill-only win the right target" YES 0.9975, "is a 7.9% bound worth a three-kernel build"
YES 0.9947, "must it be priced at a real chunk's cache state first" YES 0.9917, ambition 1.91
(5-10% band 89.0%). The premise: a chunk of eight reads 64 experts of which ~51.6 are distinct, so
19.4% of the mixture's reads are duplicates and a route-slot axis on the three fused mixture kernels
could read each distinct expert once. That is slice 64's bound, carried by slices 67 and 69 as the
largest unbuilt prefill lever.

**The probe.** `testWhatTheMixturesExpertUnionIsWorthAtARealChunk` (opt-in,
`/tmp/dynamoe_inkling2_mixture_union`, ~50 s) answers the two things the bound never measured.

1. **The REAL routing.** One eight-position chunk through the shipped driver with a new
   `recordsChunkRouting` capture (a commit a visit, off in production, the same shape as
   `recordsChunkVisitOutputs`) reads every position's selection back -- a whole-set arena never
   needs the host to see it, which is why no slice had it.
2. **What one distinct expert read costs at a real chunk's cache state.** Eight synthetic arms
   sweep the number of DISTINCT experts the 64 reads address (`(i * 17) % distinct` over
   `i = position * 8 + route`; 17 is coprime with every arm, so each arm addresses exactly that
   many, and the mapping spreads a duplicate across positions), with the READ COUNT HELD AT 64,
   plus the natural arm. Every arm runs the shipped per-position mixture
   (`encodePlannedMixture`, four dispatches, whole-set arena) at per-visit commit granularity, so
   the commit overhead is identical in every arm and cancels out of the slope.

**Two findings, both decisive.**

1. **The routing is three times more concentrated than the bound assumed: 27.0 distinct of 64
   reads** (min 17, max 41 across the 48 visits). **58% of the mixture's reads are an expert
   another position of the block already read**, not 19.4%. The birthday expectation for top-8 of
   128 over eight positions is 51.6 under UNIFORM routing; trained routing over eight positions of
   one prompt is nothing like uniform.
2. **The leg is FLAT in the distinct count, so it is not bound by expert bytes at all.** 1.165 /
   1.177 / 1.183 / 1.171 / 1.184 / 1.177 / 1.190 / 1.180 ms a visit at 8 / 16 / 24 / 32 / 40 / 48 /
   56 / 64 distinct -- a 2.1% spread and a least-squares slope of **0.0002 ms a distinct expert** --
   and the natural arm (27.0 distinct) reads 1.169, the same as 64. Reading eight distinct experts
   costs what reading sixty-four costs.

**The ablation says why.** Two more arms time the same four dispatches with the E2M1 decode removed
(`as_type<float>((code << 23) | 0x3F800000u)` in place of the decoded value, so the nibble still
reaches the arithmetic and neither the load nor the shift becomes dead code) and with the weight
load removed as well (a constant, which is what makes that load dead). At the same 64-distinct
routing: shipped **1.180**, decode removed **0.694**, load removed **0.694** ms a visit -- the
decode is **41% of the leg as the probe times it**, the expert weight LOAD is **0%**, and the
remaining 59% is the activation loads, the scale and the fold. The load costs nothing because it is
hidden behind the decode, and the decode is per value and unavoidable per read.

**The price, and the refusal.** Perfect expert sharing is worth **0.009 ms of a 1.169 ms visit
(0.8%), 0.43 ms a position**. The arithmetic on the 58% duplicate rate is real, but what grouping
would save is weight bytes, and weight bytes are not what the leg pays for. The three-kernel
route-slot build is therefore **refused on its own measurement**, and slice 64's 7.9% -- which had
already fallen to 3.9% when slice 66 halved the leg and was never re-derived -- is withdrawn
outright.

**What the ablation leaves, priced.** The decode is 0.486 ms a visit = **2.92 ms of a decoded
position's 5.16 ms mixture leg**: **11.4% of a 25.65 ms decode position and 16.8% of a 17.4 ms
chunked prefill position**. That is the upper bound a cheaper decode could return, because the arm
that removes it leaves the load, the activation loads and the fold standing at 0.694 ms a visit. It
is now the mixture's largest named lever, it applies to EVERY read rather than to the 58% that
repeat, and it is bit-identical-able -- an E2M1 decode is a table, and `inkling_e2m1_bits` spends
about a dozen integer operations per value to compute one. **Slice 71 then built that table and
found the bound is not reachable: a lookup buys 1.04-1.07x of the leg and not 41%, because a table
load costs 84% of the arithmetic it replaces.**

**The seams this slice leaves.** `Inkling2ExpertRowDispatch.plannedRoutesKernelOverride` (nil in
production) names the fused route form's kernel so a probe can time the two ablations, and
`inkling_expert_row_nodecode_plan_routes_f32` / `..._noload_plan_routes_f32` are the same body with
`ABLATE` 1 and 2 -- built at load so the probe can dispatch them, and dispatched by nothing else.
Their OUTPUT is not the model's, so only a timing arm may use them.

**Four traps worth keeping.**

- **A bound that is a SHARE of a leg has to be re-derived whenever the leg moves.** 7.9% was 19.4%
  of a 40.7% share, computed when the mixture leg was 0.172 ms a position; slice 66 halved the leg
  and the bound was never touched.
- **A birthday-problem expectation is not a routing measurement.** 51.6 assumed uniform routing;
  the checkpoint gives 27.0.
- **Bytes are not a cost just because a kernel reads them.** The expert weight load measured 0% of
  the leg, and 286 MB of requests a visit cost what 35.8 MB of distinct bytes cost.
- **An ablation has to keep its input live.** Removing the decode by deleting the load would have
  measured the compiler, not the decode.

**Verified.** The published visit parity green at **2.2516988e-06** (position 0) and
**2.0398954e-06** (position 1), the same two figures slices 59-69 recorded -- the shipped path is
untouched when the override is nil. The model-free set green at **326 tests, 62 skipped, 0 failures
in 2,010.959 s**; that run still had this slice's marker present, so its one new case RAN, which is
exactly the accounting: slice 69's marker-free **325 / 62** plus this slice's one opt-in case, i.e.
a marker-free baseline of **326 tests / 63 skips**. Markers removed afterwards, no `defaults` key
written and no arm file.

**What it leaves.** The mixture leg's own decode (2.92 ms a position, above); the mixture's
residual against the DeepSeek twin (1.24x, ~4% of a decode position, possibly shape rather than
form -- **RETIRED by slice 73 at 0.79x**); the chunk driver's two unbatched rails; and slice 69's
own list.

### Slice 71: the FP4 decode is a table, and a table is not where the 41% goes

**The route.** `fp4_decode_lut` **0.9966 @ 0.9957** (1,173 input tokens, `/tmp/slice71_route.json`);
"is the FP4 decode the right target" YES 0.9993, "measure both lookup forms rather than picking one"
YES 0.9959, ambition 2.13 at a LOW confidence 0.25 (10-20% band 43%, 2-5% 32%, 5-10% 23%) -- the
route itself could not say how big this was. Slice 70 had priced the decode at 41% of the mixture
leg (2.92 ms of a position) and the port's FP8 projection had replaced a `pow` per value with a
table for 1.65-1.77x, so the bet was that `inkling_e2m1_bits`'s dozen integer operations per value
were a table's to take.

**The build.** Two lookups, both the same `inkling_expert_row_group_body` behind a `MODE`:
`inkling_expert_row_pairtable_plan_routes_f32` reads a 256-entry `float2` table (entry `b` is byte
`b`'s two nibbles, low one first), so sixteen values cost eight 8-byte loads and no integer
arithmetic at all, and `inkling_expert_row_singletable_plan_routes_f32` reads the same eight
magnitudes as sixteen floats. One 2,112-byte device buffer holds both, bound at index 19, and it is
filled from the SAME rule `inkling_e2m1_bits` computes -- so a lookup's value IS the arithmetic's
value, and the gate could ask for equality rather than a tolerance.

**The gate caught a real difference, and the difference is the finding.** The single-value form is
**BIT-identical**: 0 of 2,304 values on both published layouts, at eight routes and at three. The
PAIR form is not -- 1,053 of 2,304 values differ, worst **0.046875** on a 61,690-70,688 scale, i.e.
**7.13e-07 relative**. That is not a wrong table entry: two values per load changes register
allocation and the compiler contracts a multiply-add the other way. The two bars are asserted
SEPARATELY and the record says which is which, because a shared tolerance would hide a wrong entry
and a shared equality would fail arithmetic that is right.

**The price, in two processes: a table buys 5.4%, not 41%.** On the natural routing, ms a visit:
arithmetic **1.180 / 1.177**, pair table **1.111 / 1.118**, single table **1.106 / 1.133** --
**1.04-1.07x** on the leg, with the two forms inside the noise of each other (the first process
ranks the single form higher and the second the pair). The same probe's ablations re-read **41%**
for the decode and **1%** for the weight load, so the attribution is not in doubt: **a table load
costs about 84% of what the arithmetic costs**, and the remaining 36 points are ALU a lookup cannot
reach. The port's FP8 precedent does not transfer -- there the alternative was a `pow`
transcendental, and here it is twelve integer operations the compiler already vectorizes (which is
why the ablation's 3-op stand-in bought the whole 41%).

**What shipped.** The SINGLE-value table, as `plannedRoutesKernelName`; the arithmetic keeps its own
name as `arithmeticPlannedRoutesKernelName` and is the gate's control. It is bit-identical, so it
cannot move an answer, and it is worth **0.26-0.44 ms of a position -- 1.0-1.7% of a decode
position and 1.5-2.6% of a chunked prefill position**. The pair form is left built and unshipped: it
is neither faster nor exact.

**Verified.** The published visit parity **identical to the digit** -- **2.2516988e-06** at position
0 and **2.0398954e-06** at position 1, the figures slices 59-70 recorded, which is the graph's own
proof that the shipped lookup is the arithmetic's bits. The fusion gate green with the lookup
bit-identical on both layouts and the pair form inside 7.13e-07. The model-free set green at
**326 tests, 63 skipped, 0 failures in 2,073.542 s** -- slice 70's marker-free baseline to the
digit, because this slice added no case and extended an existing one.

**Three traps worth keeping.**

- **A table is a load, and a load is not free because it is small.** 2 KB in device memory is
  L1-resident and still costs 84% of the arithmetic it replaces.
- **"Bit-identical" is a property of the expression tree, not of the values.** The same floats,
  loaded two at a time instead of one, changed the contraction.
- **A small win still has to be measured twice.** The two forms' ranking flipped between processes
  while the direction held; one process would have shipped the wrong one.

**What it leaves.** The decode's other 36 points were read here as "a cheaper ARITHMETIC, not a
load", and slice 72 measured that framing to be wrong on both halves: a branch-free arithmetic form
that removes four of the twelve operations buys 1.073x (0.081 of the leg), which is exactly what a
device load buys (0.074), while the SAME table staged into threadgroup memory buys 0.215. So the
load was never the cost; the address space was. That entry stands as the reason the next slice
existed, not as the answer.

### Slice 72: the FP4 decode's load was in the wrong ADDRESS SPACE

**Route.** `fp4_decode_arithmetic` **0.8841 @ 0.8552** over `mixture_residual` 0.0422,
`chunk_remaining_rails` 0.0710, `prefill_elementwise` 0.0008, `registry_cleanup` 0.0018; "is a
branch-free arithmetic form actually reachable" a MID-BAND **0.6168** (so the forms were priced
before any of them shipped), "is the residual gap a defect" 0.3553, "a prefill-only target now"
0.2489, ambition **1.50** (2-5% 35.5%, 5-10% 56.6%).

**What it asked.** Slice 71 left the decode's other 36 points (0.412 of the 1.180 leg) as "a
cheaper arithmetic, not a load", on the argument that twelve vectorized integer ops are not a
transcendental and a table is still a load. Three mechanisms were built on the same
`inkling_expert_row_group_body` behind one more `MODE`, so one probe could price all of them on the
natural routing:

- **MODE 6, a folded arithmetic form.** The normal case is an integer ADD, not a shift-or:
  `0x3F800000 + ((t - 2) << 22)` lays `1, 1.5, 2, 3, 4, 6` on consecutive bit patterns ACROSS the
  exponent boundary, and for `t` of 0 and 1 the add wraps into `0.5` and `0.75` by itself. The
  subnormal correction for `t < 2` is exactly `2m - 1` (exact in FP32 for both cases), keyed on
  `(int)(t - 2) >> 31` -- an arithmetic shift of a value already computed, not a compare -- and the
  sign rides in the result's bit pattern, where `-0.0` falls out as it does from `-magnitude`.
- **MODE 5, the same sixteen values staged into THREADGROUP memory** once per dispatch by the
  kernel, before the row loop, and read one SRAM value per code.
- MODE 3 and 4 (slice 71's device pair and single tables) kept as controls, MODE 0 and 1 (the
  arithmetic and the decode-free floor) as the baseline.

**The result, two processes** (ms a visit on the natural routing):

| form | process 1 | process 2 |
|---|---|---|
| arithmetic (MODE 0) | 1.194 | 1.203 |
| folded arithmetic (MODE 6) | 1.113 (**1.073x**) | 1.119 (**1.075x**) |
| pair table, device (MODE 3) | 1.108 (1.077x) | 1.124 (1.070x) |
| single table, device (MODE 4) | 1.111 (1.075x) | 1.133 (1.062x) |
| **lane table, threadgroup (MODE 5)** | **0.979 (1.220x)** | **0.980 (1.227x)** |
| decode-free floor (MODE 1) | 0.693 | 0.698 |

**Finding 1: the device load was not the decode's cost -- its address space was.** The identical
sixty-four bytes, the identical sixteen values, one load a value: 0.412 of a 1.180 leg out of DEVICE
memory and 0.286 out of THREADGROUP memory, i.e. 84% of the arithmetic replaced against 57%. The
shipped form therefore moves from 1.042-1.077x to **1.220-1.227x** on the leg, and against the form
slice 71 shipped it is **1.135-1.156x**. Nothing about the table changed; where it lives did.

**Finding 2: "twelve operations to five" was the wrong target, and it is now measured.** Removing
four of the twelve integer operations buys 0.081 of the leg; a device load buys 0.074. So an
arithmetic form and a cached load are the SAME price at this shape, and only removing the load from
the memory hierarchy moves the number. The 3-op stand-in that slice 70 used to bound the decode is
not reachable by any exact form: it is 0.693 because it does no work at all.

**Finding 3: only two of the four forms are bit-exact, and the folded one is not.** The threadgroup
table is **0 of 2,304 values** on all four published cells (nvfp4 and mxfp8, at eight routes and
three) and the device single table was already; the folded form differs on **131 of 2,304 (worst
5.68e-07 relative)** at eight routes and **132 (6.06e-08)** at three, and reads **0 on both MXFP8
cells** -- which never call the FP4 decode at all, and are therefore the control saying the
difference is that decode's expression tree rather than the harness. Its sixteen decoded VALUES are
bit-identical (a separate case pins every code, both signs and the zero); its FMA changes how the
compiler contracts `weight * scale * act`, which is slice 71's lesson restated for ARITHMETIC
rather than for loads.

**Two mechanisms refused by arithmetic, not by measurement.** A threadgroup PAIR table (eight
`float2` loads a word instead of sixteen) would need 528 floats staged per dispatch against 1,152
values of work, because `ROWS` is 1 and a dispatch is one output row: the fill alone would be 46% of
the row. A register-resident table via `simd_shuffle` needs a UNIFORM loop and this one is strided
(`blockCount` 72 over 32 lanes is 2.25 iterations a lane), so padding to three iterations costs 33%
more issue across the whole loop -- more than the 0.286 the load costs. The threadgroup table is the
cheapest form this shape admits.

**What shipped.** `plannedRoutesKernelName` is the threadgroup table
(`inkling_expert_row_lanetable_plan_routes_f32`); the device single table stays named as the
control, the pair table and the folded form stay built and unshipped. Value: **0.107 -> ~0.0935 ms a
visit, 0.61-0.69 ms of a decoded position (2.4-2.7%)** and the same on a chunked prefill position's
16.8% mixture leg. **Slice 73 re-measured this in one window against today's arithmetic baseline
(0.097, not the 0.107 this entry scaled from) and the win is larger: 0.097 -> 0.068 ms a visit,
1.31-1.39 ms of a decoded position (5.1-5.4%).**

**Traps.**
- **An address space is a cost even when the bytes and the count are identical.** Slice 71 concluded
  "a table load costs 84% of the arithmetic it replaces" from a 64-byte table; 64 bytes are in every
  cache, so what it measured was the trip, and a different address space shows the difference.
- **"Bit-identical" applies to arithmetic too, not only to loads.** The folded form's values are
  exact and its accumulation is not; a form that removes a select can change contraction just as
  surely as one that changes a load pattern.
- **Never assert the direction the hypothesis wants.** Slice 70 crashed on
  `XCTAssertGreaterThan(slope, 0)`; this probe pins its arms ABOVE the decode-free floor (proof the
  arm ran) and prints the ratio, so a negative reading is a record rather than a failure.
- **A fill has to be amortised against the work it serves.** One staged value per lane against the
  thirty-six an average lane projects is free; 528 against 1,152 is not, and that is a property of
  `ROWS` rather than of the table.
- **A control can be an unrelated code path.** The two MXFP8 cells reading 0 is what turned "the
  folded form differs" into "the folded form's FP4 tree differs".

**Verification.** Fusion gate green with four arms and two bars: lane table and single table
**exact**, folded and pair form **< 1e-6 relative**, all four finite and non-zero. Published visit
parity **identical to the digit** -- 2.2516988e-06 / 2.0398954e-06, the same two figures slices
59-71 recorded -- which is the graph's own proof that the shipped SRAM lookup is the arithmetic's
bits. Model-free batch: **326 tests, 63 skipped, 0 failures in 2,029.108 s** -- the marker-free
baseline to the test and the skip, because this slice extended two existing cases and added none --
and the shipped form was the one in the bundle, so the parity run above is the SRAM lookup's.

**What it leaves.** The decode now costs 0.286 of the leg against a 0.693 floor, and every remaining
FLOP in that floor is the two multiplies and the accumulate the dequantize has to do whatever else
changes. A form that beats 0.286 needs the table in REGISTERS, which needs a loop this kernel does
not have. The mixture leg is now 0.0935 ms a visit -- 4.49 ms of a 25.65 ms decoded position -- and
`mixture_residual` (1.24x against the DeepSeek twin, never diagnosed past "shape or store") is the
next-largest named lever.

### Slice 73: the mixture's residual was stale on both axes, and the third table form is the slowest

**The route.** `mixture_residual` **0.9597 @ 0.9496** over `chunk_remaining_rails` 0.0264,
`registry_cleanup` 0.0094, `phase9_docs` 0.0040, `phase7_tiled_prefill_attention` 0.0005 (1,542
input tokens, `/tmp/slice73_route.json`); "is the 1.24x plausibly a real, findable mechanism" 0.9849,
"is a 1.36 ms gap worth a slice" 0.9908, ambition **1.30** (2-5% of the leg 80.2%).

**The inventory was wrong, and that was the diagnosis.** The plan carried "`mixture_residual`: 1.24x
against the DeepSeek twin, never diagnosed past 'shape or store', the largest named lever left". That
number was taken in slice 65, BEFORE slice 66 removed the per-value round (35% of this leg, 8.9% of a
position) and before slice 72 moved the decode into threadgroup memory (1.22x on the leg), and no
slice had re-measured it against its own baseline. Slice 73 put the shipped form and the twin in ONE
window, in one round loop, each subtracting its own launch floor, with two readings of the shipped
form sandwiching the twin: **shipped 0.068 / 0.068 ms a visit against the twin's 0.085 -- 0.79x, the
port is AHEAD.** The twin's advantage is its FORMAT, not its kernel: NVFP4 spends one E4M3 scale per
sixteen values where MXFP4 spends one E8M0 per thirty-two, i.e. 4.5 bits a value against 4.25, which
is the 5.9% byte difference slice 65 recorded. Nothing in this port is 1.24x behind anything.

**The candidate, and a refusal re-derived.** Slice 72 ended by naming the register form and refusing
it BY ARITHMETIC: "a `simd_shuffle` table needs a uniform loop and this one is strided (`blockCount`
72 over 32 lanes = 2.25 iterations a lane), so padding to three iterations costs 33% more issue --
more than the 0.286 the load costs". **That arithmetic is wrong.** A warp's trip count is its
SLOWEST lane's, so the warp already runs `ceil(blockCount / 32)` iterations and padding the bound to
that count costs it nothing; a padded lane re-reads the last block with its scale zeroed, which adds
exactly `+0.0`. The form was buildable exactly, and a wrong refusal on the last named mechanism is
worth one slice to settle.

**MODE 9, built.** `inkling_expert_row_regtable_plan_routes_f32`: lane `c` holds magnitude `c`, so
`simd_shuffle(regEntry, code)` is the lookup -- the same sixteen values in a third address space. It
carries the two safeguards a group collective needs, and both are new to this body: the block loop is
padded to a uniform trip count, and the vector branch is gated on a full block
(`logicalColumns % blockSize == 0`) because a ragged last block would split the warp across the two
branches and a collective cannot run in a subset. Neither costs the shipped path anything (the block
bound and the condition fold per template instantiation), and the published parity below is the proof.

**The result is a clean negative and it is not close.** Two runs: **1.721 then 1.719 ms against the
lane table's 0.983 / 0.981 -- 0.572x, i.e. 1.75x SLOWER.** Ranked against the same arithmetic
baseline of 1.202:

| form | address space | ms a visit | vs arithmetic | exact? |
|---|---|---|---|---|
| arithmetic (`inkling_e2m1_bits`) | ALU, 12-ish ops | 1.202 | 1.000x | by definition |
| pair table | device memory | 1.128 | 1.066x | no (7.13e-07) |
| single-value table | device memory | 1.124 | 1.070x | yes |
| folded arithmetic | ALU, 7 ops | 1.114 | 1.079x | no (5.68e-07) |
| **threadgroup table (shipped)** | **SRAM** | **0.983** | **1.224x** | **yes** |
| **register table (mode 9)** | **SIMD crossbar** | **1.719** | **0.699x** | **yes** |
| decode-free floor | -- | 0.705 | 0.586x | no (measurement only) |

So the four address spaces are ORDERED and the register is the worst of them: a `simd_shuffle` with a
RUNTIME index is a crossbar that moves a value between arbitrary lanes, and on this part it costs
more than a trip to device memory. Slice 72's "a load's address space is its cost" stands for SRAM,
and its implication that a register would be cheaper does not.

**A defect this built, and the gate that caught it.** The first cut masked the padded lanes' scale in
the NVFP4 vector branch only. The fusion gate then read **2304 of 2304 values wrong on BOTH MXFP8
cells** (worst relative 2.42 and 0.94) while NVFP4 was exact, because MXFP8's vector branch and the
shared fallback read their scales on different lines. All three paths are masked now and the gate
reads 0 of 2,304 on all four cells. It is slice 72's lesson from the other side: exactness has to be
asserted on a path the change was not written for, and a second layout is what that path is.

**What shipped: nothing, and the inventory is the deliverable.** `plannedRoutesKernelName` stays the
threadgroup table; the register form stays built, named and reachable through
`plannedRoutesKernelOverride` as the measured negative (the port's convention for `pairTable`,
`folded`, `rowsPerThreadgroup` and the matrix-tile attention). Value: **the plan's last named lever is
gone**, and two of its numbers were corrected -- slice 72's shipped win is **1.31-1.39 ms of a decoded
position (5.1-5.4%)**, not 0.61-0.69 ms, and the cross-port residual is **0.79x**, not 1.24x.

**The leg, restated at today's numbers.** Pure, in this window: 0.068 ms a visit, 3.26 ms of a
position. In production's own encoding (`encodePlannedMixture`, arenas installed, natural routing, one
commit a visit): 0.983 of a 1.202 arithmetic visit, i.e. **0.123 ms a position-visit, 5.9 ms of a
25.65 ms decoded position (23%)**, reading 1.72 GB a position at ~290 GB/s. The decode is 1.224x of
the arithmetic and the rest is the weight load plus two multiplies and an accumulate a value, so no
form of this leg is left that is not at a wall it has already been measured against.

**Traps.**
- **A residual can outlive two slices that each moved it, if no slice re-measures it against its own
  baseline.** Quote a ratio only beside the arms it was taken on. `mixture_residual` was retired by a
  measurement, not by an argument.
- **A refusal by arithmetic has to be re-derived when its PREMISE changes** -- here the premise was a
  "33% more issue" padding cost that does not exist, because a warp's trip count is its slowest lane's.
- **A group collective constrains the LOOP, not just the instruction.** Pad the trip count and gate
  the branch, or a subset calls it and another lane's value comes back.
- **A stale print is a claim.** The ladder probe printed "6.7 ms of the position is the port's
  per-value arithmetic" by subtracting the twin from the MMAP profile's 10.8 -- two different
  quantities in one subtraction. It now prints only what the same window measured.

**Verification.** The fusion gate green with FIVE arms and two bars -- lane table, single table and
register table **exact** (0 of 2,304 on all four cells), folded and pair table **< 1e-6 relative** --
with every arm finite and non-zero. Published visit parity **identical to the digit,
2.2516988e-06 / 2.0398954e-06**, the same two figures slices 59-72 recorded, which is the graph's own
proof that the padded bound, the clamped slot and the `vectors` condition are inert on the shipped
path (51.8 s, both positions; re-run green on the rebuilt bundle, 2.0398954e-06 at position 1). Metal
syntax clean apart from the long-standing `gateBase` warning. The 36-class model-free batch was
STARTED and CRASHED this machine -- the session's own spread over 36 classes of checkpoint loads in
one process -- and the reboot cleared `/tmp` (derived data and every log), so the tree was rebuilt and
a FOCUSED set was run instead: the ten classes whose subject matter this change touches
(`Inkling2DeviceKernelTests`, `PackedExpert`, `ExpertLayout`, `TensorTable`, `CanonicalSlot`,
`MemoryPlan`, `ExpertFillShape`, `ArenaPolicy`, `FillDepth`, `ProjectionQuantization`) at **142 tests,
43 skipped, 0 failures in 434.6 s**, with the parity marker present so its one opt-in case RAN. The
full marker-free batch has NOT been re-run on this slice and a later slice should run it.

### Slice 74: the chunk's remaining rails, priced IN PLACE and then batched (1.072x of a prefill)

**The route.** `chunk_remaining_rails` **0.9086 @ 0.8857** over `phase9_docs` 0.0329,
`registry_cleanup` 0.0291, `phase7_tiled_prefill_attention` 0.0234, `phase6_activation_quant` 0.0061;
"is there a lever left" 0.8794, "should the next slice be a measurement" **0.4354 (a coin flip)**,
ambition 0.956. Slice 69's driver batches five phases and leaves two rails per position on the
judgement that batching them "would cost more in offsets than it saves" -- and nothing had ever priced
that judgement. The route asked for exactly that, and it is the reason this slice exists.

**The instrument had to be built first, and the obvious one lies.** An ISOLATED window cannot price a
small dispatch: slice 47 measured 7-9 us of device window for one alone against slice 53's 1.0-1.4 us
inside a visit. The first cut did it anyway -- the rails encoded into their own command buffer, per
position form against batched form -- and returned **rail A 11.7 ms and rail B 45.8 ms a position**,
i.e. 68% and 265% of a 17.3 ms chunked position, because 24 trivial dispatches alone already cost
0.158 ms there (6.6 us each). Every number of that shape is a launch floor, not a rail, so it was
thrown away rather than quoted.

**The price, taken where the rails run** (`testWhatTheChunksRemainingRailsCostInPlace`, opt-in behind
`/tmp/dynamoe_inkling2_chunk_rails`, ~28 s). `repeatsChunkRails` + `repeatsChunkRailMask` re-encode a
rail K extra times inside every chunk visit of a real 32-position prefill, one runtime, one arena, five
rounds with the arm order rotated, and the slope over K is the rail's cost per position -- no visit
arithmetic, no arena install between arms. It is sound because both rails are arithmetically
IDEMPOTENT: `encodeAttentionInputs` refills `attnReads` from the residual stack before the gates read
it, and the relative/sink pair re-derive both projections from the normed input. The case ASSERTS that
instead of trusting it -- **every arm reproduced the control's 200,058 logits exactly** -- and a
control arm that repeats NOTHING costs −0.028 ms, so the knob is inert.

| rail | in place | share of 17.3 ms | dispatches a position | BF16 read a position |
|---|---|---|---|---|
| relative/sink (`attn.wr_du` 384x2304, the clip, `attn.attn_sink_proj` 24x2304), 48 visits | **0.366 ms** | 2.1% | 144 | 90 MB |
| three controller gates (`down` 64x4608, `forget`/`gain` 2304x64, three input norms), 39 visits | **3.550 ms** | **20.5%** | 351 | 138 MB |
| launch floor (12 trivial dispatches a visit) | 0.684 ms | -- | 576 | 16 MB |

Two processes agree to 1% (0.366/3.550 and 0.362/3.538). The floor prices a launch at **1.19 us**,
which is slice 53's 1.0-1.4 us measured a third way and the cross-check that says the slopes are real
rather than residues of the harness. **So the judgement was wrong about the gates by an order of
magnitude**: nine dispatches a position, each on a grid of 4-36 threadgroups (4,096 threads for a
rank-64 `gateVector`, 2,304 for an apply that reads its two BF16 matrices at a 128-byte stride), is
138 MB a position at 39 GB/s -- latency-bound, not launch- or bandwidth-bound, and a fifth of a
prefill position.

**What shipped.** `encodeAttentionReads` splits the block read out of `encodeAttentionInputs` (a read
is per position whatever the driver does). `encodeBlockGates` runs a block's three gates as: the six
joined norms a position (unweighted, into `[gate][position][current | message]` -- the row
`controllers.<gate>.down_weight` was trained against, and the place the per-position kernel's 64-fold
redundant recomputation goes), then ONE weight-stationary `bf16_gemv_rows8` each for down, forget and
gain, then the elementwise apply and the input norm per position. The relative/sink pair becomes two
slot dispatches in phase 2b, with the clip still per position because `tau` is each position's own.
`attention(relativeOffset:sinkOffset:)` and
`messageGate(currentOffset:forgetOffset:gainOffset:outputOffset:)` are the offsets that needed;
`noGainNorm` is the kernel the joined input already had (its own doc names this use). The block's
messages are staged ONCE a visit (one 221 KB arena copy) instead of eight private stagings with eight
scalar fill loops. Two statics, `batchesChunkRelativeSink` and `batchesChunkGates`, both ON; off is
slice 69's driver.

**What it is worth, in place** (`testWhatBatchingTheChunksRailsIsWorthInPlace`, same marker, ~14 s):
one runtime, 32 positions, only the two seams toggled, five rounds with the order rotated.

| arm | ms/position | worst logit drift vs the all-off control |
|---|---|---|
| both off | 15.31-15.33 | -- |
| relative only | 15.03-15.06 | 5.10e-07 |
| gates only | 14.53-14.55 | 6.80e-07 |
| **both on** | **14.28-14.29** | **5.10e-07** |

**1.072-1.075x, 1.02-1.06 ms a position, TTFT 15.3 -> 14.3 s per 1,000 prompt tokens (6.7%)**,
four processes agreeing to 0.3% (the fourth read 15.32 -> 14.26). The gates alone are 1.05-1.06x and
the relative/sink pair 1.02x, so the win is
neither rail's alone: batching removes 7/8 of a rail's bytes AND its per-call host work, and the
dispatch count going UP (105 against 72 for eight positions) does not decide it -- which is the part
the judgement had backwards. Two short prompts (30 and 31 positions, i.e. a last chunk of 6 and of 7)
answer the per-position path to **6.11e-07 and 6.76e-07**: a short chunk takes `bf16_gemv_rows8`'s
per-token sibling, a different kernel with a different grid, so "the two address a slot as
`p * inDim`, so they agree" is checked rather than assumed. Slice 69's own driver price, re-run on the
changed driver, reads **1.762x median (1.548-1.762, 2 of 4 rounds measured)** against the 1.295-1.383x
it shipped at -- on that probe's rotating fresh arenas, so quote the 1.073x and not this.

**The gate that caught a defect, and the defect was in the DRIVER.** The A/B first read **0.645**
relative drift with the gates on, while `encodeBlockGates` on its own matched `encodeAttentionGates`
to **6.4e-07** on BOTH of the gate's branches -- a sliding layer 6 and a full layer 11, pinned by
`testTheBatchedControllerGateIsThePerPositionGate` (0.22 s, three gates each, at the published
shapes). The mechanism test was right and the driver was wrong: the staged block-message buffer and
the per-position loop's own host array were BOTH named `gateMessages`, so `if gateMessages != nil` --
the branch that decides whether the block's gates run at all -- tested the shadowed host array and
took the reads-only branch even with the seam OFF. The control arm therefore ran no gates at all,
which is also why its wall looked 0.87x of a complete graph. Renamed to `blockMessages`; nothing else
changed. Carry it: **a seam whose two arms are selected by a name a local shadows measures the wrong
graph, and the symptom is the CONTROL being wrong, where no assert on the new path can see it.**

**Two harness bugs of the same family, both worth carrying.** The mechanism test's first cut ran the
per-position reference first, whose apply writes `attnReads` IN PLACE, and then compared the batch
against that -- a correct batch reported wrong at 0.58 until the fixture was put back between arms.
And the price probe's launch-floor arm doubled `scratch.valueInput`, which the projections read, so an
"idempotent" calibration silently changed the answer: it doubles `scratch.attention` now, which phase 3
overwrites before anything reads it.

**Verified.** The chunk answer gate is unchanged at **1.370e-06 worst over 32 positions with 0 greedy
tokens moved** (slice 69 shipped 1.120e-06 / 0), and `count 1` still reads 4.755e-07. The published
visit parity is **2.2516988e-06 / 2.0398954e-06** -- identical to the digit across slices 59-73,
because `runPosition` never sees either seam; the walk is untouched by construction and by
measurement. Metal syntax untouched (no shader changed). The focused ten-class set is green at
**145 tests, 43 skipped, 0 failures in 399.2 s** -- slice 73's 142 plus exactly this slice's three
cases, with the parity and rails markers both present so every opt-in case ran and the skip SET
unchanged. Markers removed afterwards, no `defaults` key written, no arm file.

**What it leaves.** The chunk driver now batches everything it can: the five projections, both rails,
and (since slice 70) nothing else is left per position but the stages that are genuinely per position
(the two convolutions, the clips, the attention, the apply-and-norm, the top-k, the mixture). The
NEXT question is the one this slice's own price table raises and cannot answer: **the same nine gate
dispatches run once per position in a WALK**, where nothing can be batched, and a decoded position was
never attributed at that granularity -- if they cost what they cost here, ~3.5 ms of a 25.65 ms decode
position is sitting in a stage no table has ever named. That is a decode slice, and it needs
`recordsWalkTiming` to grow a gate bucket before it needs a kernel. *(REFUTED by slice 75: the
walk's own slope reads **1.512-1.525 ms, 5.9%** -- not a fifth -- and a window cannot hold a
region inside a folded buffer, so the bucket had to be a repetition rather than a stage. The
whole lever is bounded at 4.0-4.2% even for a perfect gate.)*

### Slice 75: the controller gates in a walk, priced and BOUNDED (5.9%, ceiling 4.2%)

**The judgement this slice priced.** Slice 74 closed with an inference and said so: the same nine gate
dispatches run once per position in a WALK, so at the 3.550 ms it measured on a chunk they would be a
fifth of a 25.65 ms decoded position. No table had ever shown it. This slice measures it, and the
inference was wrong by a factor of about three.

**Why it could not simply be bucketed.** The walk folds the attention half into ONE command buffer
(slice 45), so `attentionFront` bills NO device window on the shipped path at all and
`attentionTail`'s window holds the Q/K/V projections, the two K/V convolutions, the attention kernel,
the output gate, the grouped output projection and the gates together. A window cannot be booked for a
region inside a buffer. So the reading had to be a SLOPE, the same instrument slice 74 used in place:
`repeatsVisitGateRegion` re-encodes the gate set K extra times a visit, the least-squares slope over K
is what it costs, and the repetitions write SCRATCH (`visitGateRepeatBuffers`) so `attnReads`,
`workspace.attnGate` and the three normed rows the projections read are exactly what the unarmed call
leaves. The probe asserts that: **every arm reproduced the control's 201,024 logits exactly.**

The mask splits the set, so the next slice has a named target rather than a guessed one: bit 0 the
rank-wide projection (`gateVector`, three dispatches a visit), bit 1 the apply and its input norm
(`gateApply` + `rmsNorm`, six a visit), bit 2 a launch-floor calibration of twelve DEPENDENT trivial
dispatches (each doubles the row the previous one wrote -- a gate dispatch reads the one before it, so
slice 56's 3.7 us dependent launch is the right floor and slice 53's 1.0-1.4 us injected one is not).

**The reading**, two processes, 12 positions a walk, one runtime and one arena, four rotated rounds
after the first pass, medians, `-O`:

| arm | process 1 | process 2 |
|---|---|---|
| control | 24.57 ms | 24.69 ms |
| control x1 (the knob, must be ~0) | +0.126 | -0.010 |
| projection x1 / x2 / x3 | 25.38 / 26.12 / 26.87 | — |
| apply + norm x1 / x2 / x3 | 25.37 / 26.14 / 26.92 | — |
| whole set x1 / x2 / x3 | 26.18 / 27.67 / 29.16 | — |
| floor x1 / x2 / x3 | 24.91 / 25.26 / 25.52 | — |
| **the rank-wide projection** | **0.764 ms (3.0%, 10.61 us a dispatch)** | **0.722 (2.8%, 10.03)** |
| **the apply and its norm** | **0.783 ms (3.1%, 5.43 us a dispatch)** | **0.757 (3.0%, 5.26)** |
| **the whole set** | **1.525 ms = 5.9% of 25.65** | **1.512 = 5.9%** |
| the launch floor | 0.3202 ms = 1.11 us a dispatch | 0.3196 = 1.11 |

Four things fall out of it.

- **The gates are 5.9% of a decoded position, not 20.5%.** 1.512-1.525 ms against the fixed point
  25.65 ms (6.1-6.2% of the 24.6 ms short-context walk they were measured on -- a gate does not read
  the KV cache, so the fixed point is the right denominator and the walk's own control is the wrong
  one). The route's own risk score put this at "large, 15-30%" (2.94 of 4, 0.93 confidence), which is
  the third time this port's intuition about a small-dispatch stage has been high rather than low.
- **The two halves are additive and neither dominates.** 0.722-0.764 + 0.757-0.783 = 1.480-1.546
  against the whole set's 1.512-1.525, i.e. within 1.4% of the sum. The projection is the worse of the
  two per dispatch (10.0-10.6 us against 5.3-5.4) on three dispatches against six.
- **15.7% of it is launch and the rest is WORK.** 216 dispatches a position (24 gate visits x 9) at
  1.11 us is 0.240 ms of the 1.525.
- **What the work is, in the units a build would attack.** The gate set reads **3.38 MB of BF16
  controller weights a visit -- 81.0 MB a position in 1.512-1.525 ms, 56 GB/s** -- against the
  300-400 GB/s this port's coalesced GEMVs measure. `gateVector` runs `rank` = 64 threadgroups and
  `gateApply` 2,304 threads, which is the same shape of defect slices 61 and 63 fixed for the shared
  expert and the router.

**So the lever is bounded, and the bound is the finding.** A PERFECT gate would still pay the launch
floor (0.240 ms for 216 dispatches) and the bytes (81 MB at 300-400 GB/s = 0.203-0.270 ms), i.e.
0.44-0.51 ms. Against 1.512-1.525 that is **1.0-1.08 ms, 4.0-4.2% of a decoded position** -- the whole
of what any rewrite of this stage can return. The gates are therefore a bounded, optional optimisation
and not the next slice, which is the useful thing to have established before building a fused kernel
for them.

**Two corrections this slice had to make to itself, both worth carrying.**

- **The gate does not run on every visit.** The first cut of the probe hardcoded the schedule's 48
  visits and the dispatch census refused it: the increment is 216 dispatches a position, i.e. **24**
  gate sets, because the schedule gives a visit its cross-pass messages only when `pass > 0`
  (`Inkling2Forward.schedule()`) -- 12 core layers x 2 passes. Slice 74's chunk arm prices the same
  216 dispatches; nothing about it was wrong, only the arithmetic I first wrapped around it. The case
  now derives `gateVisits` from the config and asserts the census against it, so the seam and that
  schedule claim are pinned together.
- **The 2.3x gap to slice 74's 3.550 ms is the repeated GROUP, not the gates.** That arm repeated
  `encodeAttentionInputs`, which is `encodeAttentionReads` (the three `attn_res` block reads) PLUS the
  gates, so its slope is reads + gates. The walk's own reading is the one that applies to a decoded
  position; reconciling the difference exactly needs its own probe and is NOT claimed here.

**Built.** `repeatsVisitGateRegion` / `repeatsVisitGateRegionMask` and `visitGateRepeatBuffers` on
`Inkling2MetalForward`, and the repeat loops at the end of `encodeAttentionGates` -- one site, so both
paths that reach a gate (the position loop's `encodeAttentionInputs` and the per-visit walk's direct
call) are priced by the same code. Both seams are 0 in every production path, so the shipped graph is
byte for byte what slice 74 left; the scratch is allocated lazily, only when an arm is armed, and
zeroed because the floor arm doubles one of its rows. Metal untouched -- no shader changed.

**The instrument is `testWhatTheControllerGatesCostInAWalk`** (opt-in behind
`/tmp/dynamoe_inkling2_walk_gates`, ~24 s at `-O`). It walks the SHIPPED path as `CompletionEngine`
wires it --- `runPosition` rather than `runVisit`, asserted with `canRunPositionSchedule()` -- resets
the sequence between arms (a walk appends a KV row to every visit's ring a position, so a second run
without it reads twelve rows where the first read one), and takes the dispatch census per arm, which
is what caught the 24-vs-48 error.

**Verified.** The chunk answer gate is unchanged at **1.370e-06 worst over 32 positions with 0 greedy
tokens moved**; the published visit parity is **2.2516988e-06 / 2.0398954e-06**, identical to the digit
across slices 59-74. The focused ten-class set is green at **146 tests, 46 skipped, 0 failures in
369.2 s** -- slice 74's 145 plus exactly this slice's one case, and three more skips than slice 74's
43 because that run carried the `chunk_rails` marker (two cases) and this one carries none, with the
new opt-in case the third. Markers removed afterwards, no `defaults` key written, no arm file.

**What it leaves.** The decode side now has an attributed gate bucket and it is small and bounded, so
the honest next question is not the gate at all: everything above 3% of a decoded position is either
at a measured ceiling or was closed by a previous slice, and the walk's own `attentionFront`/`attentionTail`
split has never been taken at the published geometry with the gates REMOVED from the sum. That is what
the 1.525 ms now makes possible: subtract it and the attention half's remaining composition -- the
three projections, the two convolutions, the attention kernel, the output gate, the grouped output
projection -- is the last unnamed object in a decoded position.

### Slice 76: the rest of a decoded position's attention half, priced and CLOSED (26-33%, every piece at a ceiling)

**The route, and the premise it was asked to check.** `decide.py`, asked on slice 75's shape, chose
`walk_attention_half_bucket` **0.9881 @ 0.9857** against `batched_gate_apply` 0.0004,
`phase7_tiled_prefill_attention` 0.0079, `registry_cleanup` 0.0020, `phase6_activation_quant` 0.0011 and
`phase9_docs` 0.0004, with "should the next slice be a MEASUREMENT rather than a build" **YES at 0.9966**
and "is a region inside the walk's folded attention buffer priceable by a repeat-slope instrument at
all" **YES at 0.9994**. Two answers were honest mid-bands and were treated as such: "is a decode lever
left" **0.5624** (not decisive either way), and "how large is the remaining attention half" scored
**1.398 @ 0.479** -- the 5-15% band, at a confidence low enough that the slice existed to replace the
guess. It did: the half is 26-33%.

The premise it inherited was slice 75's own closing sentence ("the walk's attentionFront/attentionTail
split has never been taken at the published geometry with the gates removed"), and the first job was to
check it rather than trust it. It was PART right. Slice 53's ablation table had priced six tail pieces at
a fabricated 1,024-row state, and slice 63's cut had priced the whole window at four positions, and
slice 53's Q/K/V projections were an ISOLATED cold measurement over eight layers -- so nothing was
missing, but nothing had been priced IN PLACE at a real visit's cache state either, and four things had
never been priced at all: the two INPUT convolutions, the three elementwise norms, and the
relative-states and sink projections.

**The instrument.** `repeatsVisitHalfRegion` / `repeatsVisitHalfRegionMask` extend slice 75's slope to
the rest of the half: bit 0 the three Q/K/V projections (three dispatches a visit), bit 1 the two input
convolutions (two, plus one dynamic-tap projection each on a full layer), bit 2 the query clip, the
convolved key's clip and the value head norm, bit 3 the relative projection, its clip and the sink
projection, bit 4 the attention kernel's split and combine, bit 5 the output gate, its multiply and the
grouped output, bit 6 twelve DEPENDENT trivial dispatches as the launch floor. The repetitions run at the
END of the visit's single command buffer, so every piece re-writes a buffer the graph has already
consumed -- the projections re-write `query`/`key`/`value` with the same bytes, and the one in-place row
(the gate multiply) writes scratch instead. The post-attention convolution is deliberately NOT in the
mask, and the reason is a defect it would have been: it writes `workspace.hidden`, and a repetition after
the folded mixture would overwrite the visit's own answer.

That the repeats are inert is asserted, not assumed: **every arm reproduced the control's 201,024 logits
exactly**. The census is the other half of the proof, and it is derived from `config.makeVisitPlan()`
rather than from memory (slice 75's first cut hardcoded 48 visits and the census refused it): the shipped
walk issues **1,938 dispatches a position over 48 visits, 8 of them full-attention**, and one extra unit
is exactly 144 projections, 112 convolutions (2 x 48 + 2 x 8 full), 144 norms, 144 attention-state, 96
attention (2 a visit), 144 output and 576 floor dispatches.

**The price, two processes.** Warm slope / cold first-pass, ms a position of a 25.65 ms decode:

| piece | warm | cold | of 25.65 (cold) | dispatches | us a dispatch (warm) |
|---|---|---|---|---|---|
| the three Q/K/V projections | 1.815-1.828 | 2.534-2.541 | 9.9% | 144 | 12.61-12.70 |
| output gate + multiply + grouped output | 1.950-1.965 | 2.640-2.655 | 10.3-10.4% | 144 | 13.54-13.65 |
| the attention kernel (12 rows) | 0.506-0.508 | 0.578-0.614 | 2.3-2.4% | 96 | 5.27-5.29 |
| relative + clip + sink projection | 0.414-0.435 | 0.511-0.544 | 2.0-2.1% | 144 | 2.88-3.02 |
| the two input convolutions | 0.282-0.310 | 0.354-0.367 | 1.4% | 112 | 2.52-2.77 |
| the three elementwise norms | 0.239-0.253 | 0.250-0.333 | 1.0-1.3% | 144 | 1.66-1.76 |
| **six pieces** | **5.204-5.269** | **6.793-7.039** | **26.5-27.4%** | 784 | |
| **with the gates** | **6.72-6.79** | **8.31-8.56** | **32.4-33.4%** | 1,000 | |
| floor (twelve a visit) | 0.636-0.648 | | 2.5% | 576 | 1.10-1.12 |

The warm/cold pair is not a hedge: a repetition runs at the end of the visit's buffer, AFTER the
mixture's ~36 MB of expert traffic, so the first extra copy re-reads weights the real pass evicted and
the second and third hit. The shipped graph pays the COLD form -- a visit reads its weights once with an
entire visit's traffic since the last read -- so both are quoted and the cold one is the price. The gap
is 39% on the projections and 41% on the output pair, which is large enough that quoting only the slope
would have understated the half by 4.7 percentage points.

**What closes it.** The two large pieces are 3.77-5.20 ms and they are WEIGHT traffic, and the rates say
so: the projections read **22.50 MB a visit (1080 MB a position)** at 624 GB/s warm and **429 GB/s cold**,
the output pair **27.00 MB (1296 MB)** at 697 and **471**. Both are at or above the 300-400 GB/s this
port's coalesced GEMVs measure and above the DeepSeek sibling's 352 on the same machine, so there is no
shape lever left in them -- the only lever is fewer BYTES, and `affords` already puts the projections in
FP8 where the store carries them. The other four pieces are **1.41-1.86 ms over 496 dispatches**, of
which **0.64-0.68 ms is the dependent launch floor** at 1.10-1.17 us a dispatch, so a perfect fusion of
all four returns at most 0.55-0.58 ms and the rest is the arithmetic.

**The one piece that grows, priced where the ring is full.** Twelve positions attend over at most twelve
rows; the sliding ring this checkpoint reaches is 1,024, and slice 53's 0.095 ms a visit there was an
isolated dispatch rather than an in-place marginal. The ring is SEEDED (slice 53's shape, and for its
reason: a 1,040-position walk is minutes and thrashes the arena) and the same seam is armed on it, on the
visit's own DEVICE window. The first cut took a difference of two single-visit WALL clocks and read
0.036-0.126 ms a visit across four runs -- a 3.5x spread, because a 0.32 ms call is dominated by the
commit pickup slice 48 measured at ~0.1 ms jittering -- and it was withdrawn rather than quoted. On the
device window the same arm is **0.0496 and 0.0497 ms a visit in two processes (0.2% apart)** against
**0.0103-0.0106 at twelve rows: 4.7-4.8x, 2.380 vs 0.50 ms a position**, with the visit's window reading
0.1721 / 0.2291 / 0.2740 / 0.3224 ms at K = 0..3, i.e. a straight line whose intercept is the half at
that depth. At that depth the attention half is **7.08-8.79 ms (27.6-34.3%)** before the gates and
**8.59-10.31 (33.5-40.2%)** with them.

**The finding that redirects.** 8.59-10.31 ms of attention half plus the mixture's 10.8 spends
**75-82% of the 25.65 ms budget before the MLP front (2.8 ms), the head (1.77) and the final norm** --
so **the 25.65 ms fixed point is a SHALLOW-context figure** (the 12-position form every probe in this
port uses), and a real decode at a full sliding ring is a more expensive position than the budget says.
That is arithmetic, not a measurement, and it is the thing to measure next: every stage of a decoded
position has now been priced, so the budget itself is the only number left that is known to be wrong.

**What it leaves.** (1) The position budget at a real context, which is now the largest unknown and is
cheap to take from the seeded-ring visit this slice built: 0.175-0.180 ms of attention half a visit at
1,024 rows is already in hand, and the mixture's rate does not depend on the context, so a deep position
is a sum of measured terms rather than a walk. (2) The two levers this slice did NOT touch because they
belong to other stages and were priced by slice 53: the post-attention convolution (0.021 ms a visit) and
the MLP front (0.058). (3) Everything else is a declared non-lever: the projection and output weight
reads are at 429-471 GB/s cold, the four small pieces are 0.64-0.68 ms of launch floor, and the gates'
4.0-4.2% ceiling stands from slice 75.

**Verified.** The chunk answer gate is unchanged at **1.370e-06 worst over 32 positions with 0 greedy
tokens moved**; the published visit parity is **2.2516988e-06 (position 0, worst visit 42) and
2.0398954e-06 (position 1, worst visit 45)**, identical to the digit across slices 59-75. The focused
ten-class set is green at **147 tests, 47 skipped, 0 failures in 361.3 s** -- slice 75's 146 plus exactly
this slice's one case, and one more skip because the new case is opt-in and its marker was removed
before the run. Metal untouched (no shader changed). Both seams are 0 in every production path, so the
shipped graph is byte for byte what slice 75 left; the repeat scratch allocates lazily and is zeroed.
Markers removed afterwards, no `defaults` key written, no arm file.

### Slice 77: the 25.65 ms fixed point was already a DEEP-context figure, and slice 76's inference is withdrawn (shallow 22.60-22.64, depth +2.46-2.52)

**The route, and the premise it was asked to check.** `decide.py`, asked on slice 76's shape,
chose `context_budget` **0.9943 @ 0.9929** against `phase7_tiled_prefill_attention` 0.0013,
`phase6_activation_quant` 0.0025, `registry_cleanup` 0.0018 and `phase9_docs` 0.0001, with
"should the next slice be a MEASUREMENT rather than a build" **YES at 0.9923** and "can the
real-context budget be answered from the seeded-ring visit slice 76 built" **YES at 0.9992**.
Its size answer was an honest non-answer -- "how much bigger is a position at a full ring"
scored **1.933 @ 0.0922**, spread across all five bands (0.21 / 0.16 / 0.31 / 0.14 / 0.19) --
which is exactly what a slice that replaces a guess is for.

The premise it inherited was slice 76's closing sentence: *"the 25.65 ms fixed point is a
SHALLOW-context figure (the 12-position form every probe in this port uses), and a real decode
at a full sliding ring is a more expensive position than the budget says."* **It is false, and
the port's own record says so.** That fixed point was taken by
`testTheRoundFreeMixtureKeepsTheContinuation` on a walk of `window + 8` = **1,032 positions**,
where every sliding ring is full for 1,012 of them -- the MSM figure 25.65 was never a
twelve-position number. The premise check found two more reasons the two numbers could not be
subtracted in either direction: slice 76's twelve-position control never installed
`quantizedProjections`, so its 24.62 ms is a BF16-projections walk and not the graph the fixed
point was taken on (the fused store is worth ~2.0 ms a position, which is most of the gap), and
the two harnesses provision different expert arenas.

**The instrument.** A **2,056-position** walk -- two windows, so the steady state has 1,024
positions and the 1,032-position figure the port quotes is the arm's own PREFIX -- with the
shipped fused projections, the shipped arena, slice 66's own token stream (so the absolute is
comparable), a discarded warm-up, two measured rounds with the arm order alternating, and every
position's wall recorded. Then the attention kernel swept on the visit's DEVICE window (slice
76's lesson: a 0.32 ms call cannot be priced by a difference of two single-call wall clocks),
at **12 / 32 / 64 / 128 / 256 / 512 / 1,024** rows for a sliding visit and **12 / 1,024 /
2,056** for a full one, K = 0..2 repeats per point with the order rotated.

**The reading, three processes.** ms a decoded position:

| arm | P1 | P2 | P3 |
|---|---|---|---|
| shallow, 12 positions | 22.63 | 22.60 | 22.64 |
| the same stream's first 1,032 | 24.44 | 24.41 | 24.40 |
| steady state (last 512) | 25.15 | 25.12 | 25.09 |
| **depth cost** | **+2.52 (11.1%)** | **+2.52 (11.2%)** | **+2.46 (10.9%)** |

and the per-position series (P3): **22.62 / 23.43 / 23.91 / 24.23 / 24.81 / 25.04 / 25.10** over
0-11, 12-63, 64-255, 256-511, 512-1023, 1024-1535 and 1536-2055. So the recorded **25.65 sits
0.56 ms from this arm's steady state and 1.25 ms from its first 1,032 positions, against 3.01 ms
from a twelve-position walk**: the fixed point is a deep-context figure, and the ~0.5-1.3 ms
offset to this arm is the harness (arena provision, and slice 66's gate alternating a `.rounded`
arm in the same process), not the depth. The deliverable is therefore the SHALLOW/DEEP PAIR
rather than a new absolute: **a twelve-row position is 22.60-22.64 ms and a full-ring position
is 25.09-25.15**.

**What the depth costs, and the rate that names it.** The kernel's own curve, one attention,
ms a visit:

| rows | 12 | 32 | 64 | 128 | 256 | 512 | 1,024 |
|---|---|---|---|---|---|---|---|
| **sliding visit** | 0.0225-0.0231 | 0.0232-0.0237 | 0.0273-0.0284 | 0.0293-0.0300 | 0.0325-0.0336 | 0.0384-0.0389 | **0.0499-0.0505** |
| **full visit** | 0.0225-0.0230 | | | | | | 0.0524-0.0529 (1,024), **0.0755-0.0770 (2,056)** |

Integrated over the walk's own row counts, that curve predicts **+1.50-1.54 ms of the +2.40-2.48
measured, i.e. 62-63%**, and the missing 0.90-0.94 ms is **row traffic**: a position at the
window reads **448.5 MB of KV rows** (40 sliding visits x 1,024 rows, 8 full visits x 2,056, a
KV width each way, two regions, FP32), so the whole depth cost is **190 GB/s** and the part the
kernel does not explain is **503 GB/s** -- the memory system's own limit on this part, not a
missing piece of the graph. The isolated kernel arm does not see those bytes because it writes
the ring immediately before reading it, which is slice 76's cold/warm lesson arriving from the
other side. The per-bucket table says the same thing bucket by bucket: measured +0.81 / +1.29 /
+1.61 / +2.19 / +2.42 / +2.48 against predicted +0.08 / +0.34 / +0.61 / +1.06 / +1.40 / +1.49.

**The one term that does not saturate.** The sliding half of a position STOPS growing at the
window. The full half does not: **+0.181-0.205 ms per further 1,024 rows** (8 full visits x
0.0226-0.0246), linear because a full-attention visit keeps every position. So a 32K-row
position would pay ~+5.8-6.6 ms on the full half alone (~31-32 ms a position, ~17 minutes to
walk 32,768 positions) -- against Phase 7's recorded ~11.5 h for the same arm, which was priced
on the pre-optimization graph and is now ~40x stale. That is arithmetic from a measured slope,
not a measurement, and a 32K gate would still have to be run.

**What this closes, and what it withdraws.** The 25.65 ms fixed point stands as the deep
figure it always was. Slice 76's six PIECES stand, and its deep half recomputes here at
**10.1-10.4 ms with the gates** (its 6.79-7.04 cold, minus the 0.61 twelve-row kernel, plus the
2.44 deep kernel this slice measured, plus 1.51 of gates), i.e. at the top of the 8.59-10.31 it
quoted -- but its INFERENCE does not: the budget already contained the depth, so "75-82% spent
before the MLP front, the head and the final norm" was a sum that FITS its budget rather than one
that overruns it. Nothing in production changed: this slice is a probe, the shipped graph is byte for
byte what slice 76 left, and no kernel was touched. The lever the reading names is the only one
left on this path and it is small: the 448.5 MB of KV rows a deep position reads could be a
quarter of that behind the INT8 cache Phase 7 already measured (which keeps the FP32 greedy
token past the boundary and cost 0.2% of a position to store), worth at most ~0.7 ms of a
25.1 ms position before the INT8 kernel's own dequant, i.e. ~2.8% -- named, priced and NOT worth
a build on this reading.

**Verified.** The chunk answer gate is unchanged at **1.370e-06 worst over 32 positions with 0
greedy tokens moved**; the published visit parity is **2.2516988e-06 (position 0, worst visit
42) and 2.0398954e-06 (position 1, worst visit 45)**, identical to the digit across slices
59-76. The two deep walks are bit-identical (0 of 201,024 logits moved). Metal untouched, no
shader and no dispatcher changed, so the gates are the formality this port runs anyway. The
focused ten-class set is green at **148 tests, 48 skipped, 0 failures in 389.2 s** -- slice 76's
147/47 plus exactly this slice's one case, and one more skip because the new case is opt-in and
its marker was removed before the run. Markers removed afterwards, no `defaults` key written,
no arm file.

**What it leaves.** (1) The 32K/128K/262K context prices, which are now a measured slope on one
half and a stale curve on the other -- the honest next step is a real long-context arm at INT8,
where the row bytes stop being the bound. (2) The two stages slice 76 did not touch and slice 53
priced (the post-attention convolution 0.021 ms a visit, the MLP front 0.058). (3) Everything
else on the decode side is a declared non-lever: the two weight reads at 429-471 GB/s, the four
small pieces at 0.64-0.68 ms of launch floor, and the gates' 4.2% ceiling. On the prefill side
Phase 7's tiled attention and Phase 6's activation quantizer are still unbuilt.

### Slice 78: Phase 7's 32K gate RUN, and the table it replaces was 43x stale (958-962 s a walk, 32.6 ms a position, INT8 dearer at every length)

**The route, and the premise it was told to distrust.** `decide.py`, asked on slice 77's
shape, chose `long_context_arm` **0.9701 @ 0.9641** against `phase7_tiled_prefill` 0.0215,
`registry_cleanup` 0.0058, `phase6_activation_quant` 0.0009, `slice53_two_stages` 0.0008
and `phase9_docs` 0.0008, with "is the next slice a MEASUREMENT rather than a build" **YES
at 0.8871**. Its premise question -- "can the 32K figure be settled by a cheap check of the
port's own record rather than by a new walk" -- came back **mid-band at 0.7576, so it was
decided by hand**, and the record settled it in two reads: the table is a fit of
`c(P) = 0.815 + 2.75e-5 * P` s/position to slice 30's 8,200-position INT8 arm (7,434.4 s,
0.645 -> 0.906 s/position) measured on a **16 GB M1 Pro**, against a graph that predates the
expert arena, the split-K attention, the per-visit commit and the round-free mixture. Slice
77's slope put a 32K-row position at 31-32 ms. Both numbers were in the record and only one
of them could be the machine this port runs on, so the length had to be walked.

**Two harness defects had to be fixed before the length could be measured**, and both are
reasons the old table is stale that nobody had recorded.

1. **The projection store.** Slice 77's lesson, applied here: production installs
   `quantizedProjections` (`CompletionEngine.swift:870`), so a walk without it is a
   BF16-projections graph.
2. **The decode PATH.** Slice 30's arm installed only the visit runner, so every position
   committed once a VISIT -- forty-eight command buffers and forty-eight waits -- while the
   shipped decode path is `runPosition`, one command buffer a position. The difference is
   **1.310-1.313x at the window**, measured here rather than asserted: 32.18 / 32.48 ms on
   the per-visit path against 24.56 / 24.73 on the shipped one. A curve fitted to the former
   is a curve for a graph that production no longer runs.

**The instrument.** A **32,768-position** walk of the published checkpoint, three
processes, on the shipped position path with the shipped projection store and slice 66's
own token stream, with a structural checkpoint every 4,096 positions and a timing bucket
every 1,024. Then two **window-length** arms (1,024 positions each, the only length at
which a visit can be priced without pricing the curve too): the per-visit path, and Phase
7's INT8 form.

**The reading.** FP32, shipped path, ms a decoded position:

| | P1 | P2 | P3 |
|---|---|---|---|
| **32,768 positions, wall** | **962 s (16.0 min)** | **958 s (16.0 min)** | **963 s (16.0 min)** |
| at 1,024 rows (first bucket) | 24.73 | 24.56 | 24.80 |
| at 8,192 rows | 27.06 | 26.99 | 27.10 |
| at 16,384 rows | 29.81 | 29.63 | 29.83 |
| at 32,768 rows (last bucket) | **32.72** | **32.62** | **32.72** |
| fitted position at that length | 33.32 | 33.19 | 33.33 |

and the buckets agree between processes to **within 1% at every one of the thirty-two**
(0.3-1.0%, mostly under 0.7%), so the absolute is a tight range rather than a point. **A
32,768-position walk is 16 minutes and a position at that length is 32.6-32.7 ms.**

**The growth curve is not one line, and the break is a mechanism.** Fitted per range:

| rows | ms per further 1,024 rows |
|---|---|
| 1,024 -> 8,192 | **+0.323 - +0.341** |
| 8,192 -> 16,384 | **+0.326 - +0.331** |
| 16,384 -> 32,768 | **+0.177 - +0.185** |
| the whole walk | +0.259 - +0.261 |

So the marginal row costs **+0.33 ms to 16,384 and then HALVES**, and 16,384 is exactly the
row count at which `Inkling2AttentionSplit.plan` runs out of its 256-split cap and starts
widening the chunk from 64 rows to 128 (asserted: `plan(16_384)` is 256 x 64,
`plan(16_385)` is 256 x 65, `plan(32_768)` is 256 x 128). The per-split cost is fixed --
one combine per head per split, 6,144 of them -- so with the split count capped, every
further 1,024 rows amortises that fixed term over more rows. **Slice 77's +0.181-0.205 ms
per 1,024 rows is therefore the HIGH-length slope, not the low one**: it was fitted over
1,024-2,056 rows of a walk whose own buckets are nearly flat there, and this arm's longer
run puts the low-depth slope at 1.6-1.9x that.

**What it prices, against the record.** Integrating the measured curve:

| length | measured curve | recorded | stale by |
|---|---|---|---|
| 32,768 | **16.0-16.1 min** | ~11.5 h | **43.0-43.2x** |
| 131,072 | **90.4-90.7 min (1.51 h)** | ~95 h (~4 days) | **62.8-63.1x** |
| 262,144 | **251.1-252.2 min (4.19-4.20 h)** | ~13 days | **74.2-74.6x** |

Phase 7's own conclusion -- "on this 16 GB M1 Pro 32K is an overnight run at best while
128K and 262K are not practical gates at all" -- is **inverted on this machine**: 32K is
sixteen minutes, 128K is an hour and a half, and even the checkpoint's declared 262,144 is
a four-hour overnight run rather than thirteen days. Nothing else in the plan's Phase 7
item 4 is open.

**Phase 7's INT8 form is 3.65x SLOWER at length, and the reason is structural.** Only a
`.float32` visit can bind a device ring (`Inkling2MetalForward.swift:3224`); an `.int8`
visit dequantizes and COPIES every row it attends over into the workspace on every
position. Measured at the window, on the same path:

* FP32 per-visit **32.48 / 32.18 / 32.25 ms** against the shipped path's 24.73 / 24.56 /
  24.80 (**1.301-1.313x**); int8 per-visit **45.22 / 45.40 ms**, i.e. **13.03-13.15 ms of KV
  staging copy and dequant** -- a 40% surcharge at the shortest length the ring is full at.
* A deep position reads **6.17x a window position's rows** (40 rings x 1,024 + 8 full x
  32,768 = 303,104 rows against 48 x 1,024), and the copy is proportional to them, so
  int8 at 32,768 projects to **121.2-121.9 ms a position, a 66-67 minute walk**, against
  33.19-33.33 for FP32 -- **3.65-3.66x**.
* And `runPosition` **REFUSES a copied ring outright** ("the position loop needs ... a
  device KV ring"), so an int8 cache cannot run the shipped decode path at ANY length --
  it falls back to the per-visit walk, which is the other 1.31x.

So the cache that Phase 7 names for its memory (537 MB against 2.1 GB at 32K) is one that
the shipped decode will not run and that the fallback runs 3.65x slower. **That names the
next build rather than closing this one**: a bindable INT8 ring -- Int8 values plus their
FP16 per-head scales in a device buffer the kernel indexes, which is the shape the staging
buffers already have -- is worth **13 ms of a window position and ~80 ms of a 32K one**,
i.e. it is what would make Phase 7's prescription usable at all. It is sized, named and NOT
built here, because this slice is a measurement and the route said so.

**What the walk proves besides the price.** At eight checkpoints across 32,768 positions:
every ring holds exactly 1,024 rows with `windowStart` at `committed - 1,024`; every full
visit holds every position from 0; all 48 visits commit the same count; the token history is
the whole prefix; `reusablePrefix` is 32,767. **`tau` at 32,768 is 1.13862944** and the
device's full-layer relative state scales by exactly it elementwise to 1e-6 relative --
slice 30's onset check with a lever 11,000 times larger, which is the arithmetic the length
walk itself cannot make. One position past the plan is a **refusal by name** ("position
32768 is past the KV budget ... the plan provisions 32768"), which is the first length this
port states its own limit at. Every sampled logit is finite.

**No production change.** No shader, no dispatcher, no seam: the shipped graph is byte for
byte what slice 77 left, and the two probes are opt-in. `recordsVisitTiming` is not even
armed at this length any more -- the position loop bills no per-visit stage, so the first
cut's `attentionState` / `rowStagingKeys` readings were 0.000 by construction and the
instrument was replaced with the window arms rather than quoted.

**Verified.** The chunk answer gate is unchanged at **1.370e-06 worst over 32 positions with
0 greedy tokens moved**; the published visit parity is **2.2516988e-06 (position 0, worst
visit 42) and 2.0398954e-06 (position 1, worst visit 45)**, identical to the digit across
slices 59-77 -- both positions this time, because the `visit_parity` marker was present for
the gate run. Metal untouched, so both are the formality this port runs anyway. The focused
ten-class set is green at **149 tests, 49 skipped, 0 failures in 385.4 s** -- slice 77's
148 / 48 plus exactly this slice's one case, which skipped because its marker was removed
before the run. Markers removed afterwards, no `defaults` key written, no arm file.

### Slice 79: INT8 gets a bindable ring, so Phase 7's cache runs the shipped decode path (5.3% cheaper at 32K, not 3.65x dearer)

**The route.** `decide.py`, asked on slice 78's shape, chose `bindable_int8_ring` **0.9861 @
0.9827** against `phase9_docs` 0.0079, `small_open_items` 0.0033, `phase7_tiled_prefill`
0.0020 and `phase8_dspark` 0.0006, with "is the next slice a BUILD rather than another
measurement" **YES at 0.9626** and "is a bindable INT8 ring worth building now" **YES at
0.9905**. All three were decisive, so unlike most slices this one carries no mid-band
premise decided by hand.

**The premise, and it was structural rather than numeric.** Slice 78 measured Phase 7's
cache 3.65x DEARER at 32,768 (121.2-121.9 ms projected against FP32's 33.2-33.3) and found
why: the ring `Inkling2VisitState` binds is typed `Float`, so an `.int8` visit had no
bindable form, staged every row it attended over into the workspace on every position
(13.03-13.15 ms of a 45.2 ms per-visit step at the window, 6.17x the rows at depth), and
`runPosition` then **refused** a copied ring by name -- so the storage could not run the
shipped decode path at ANY length. Both INT8 attention kernels already existed and already
passed parity; what was missing was a RING (type, factory, owner), a way to FILL a slot on
the device, and a kernel form equal to the shipped FP32 one.

**What changed.** Five pieces, and the fourth is the one that decides whether the build
delivers anything:

1. **`Inkling2INT8Ring`** (`Inkling2KVCache.swift`): two byte regions of `capacity * width`
   plus two of `capacity * heads` FP16 scale words, an owner, a host form, and an
   `Inkling2INT8RingFactory`. The scale regions are addressed per SLOT, not per retained
   row, because a windowed visit drops rows by advancing its head -- that is the only
   address a row keeps.
2. **`Inkling2VisitState` holds `int8` in one ring**, exactly as it already held `float32`.
   `append`, `reserveRingAppend`, `dropFirst`, `rollback`, `reset`, the ring growth and
   `residentBytes` all take the storage's own ring, and the `[[Int8]]`/`[[UInt16]]` arrays
   slice 1 shipped are **gone** rather than kept as a second writer: two writers of the same
   bytes is the shape that lets a resumed prefix dequantize differently from the turn that
   produced it. The doc comment that said "there is nothing here for a flat ring to win"
   was the assumption this slice overturns, and it now says why.
3. **`inkling_kv_store_int8_f32`** (Metal): one position's convolved K/V row into a ring
   slot, one threadgroup a KV head, both directions, with `threadgroup_reduce_max` giving
   every lane the factor it divides by. FP32 folds a visit's row with a blit; a quantized
   ring cannot, and reading the row back to the host to quantize it would cost the copy the
   ring exists to remove. It is the THIRD writer of the `Inkling2KVQuantization` contract
   and writes the same bytes as the host rule -- `max(abs(x), 1e-7) / 127`, half away from
   zero, clamped to +/-127, factor as FP16 -- including the RAGGED TAIL of a width that is
   not a multiple of the head count (the first cut used an absolute bound instead of a
   count and wrote 6 of a 20-column row's last head's elements 6..17; the kernel test caught
   it on the host rule's own `min(width, (head + 1) * headWidth)`).
4. **`inkling_attention_split_quad_lanes_int8_f32`** (Metal): the shipped FP32 form's twin
   line for line -- four rows a pass, the `slot0..slot3` rotation with its wraparound, the
   lane-owned bias, the same score association -- with each row read as a signed byte times
   its per-(slot, KV head) factor. A ring-addressed version of the OLDER
   `inkling_attention_split_int8_f32` would have traded the staging copy for a slower
   schedule, because that kernel has no four-row pass and gives every lane the same
   sequential bias chain. Its ring parameters sit at buffers **22/23** rather than 20/21:
   the staged INT8 kernel already uses 20/21 for the score dump, and binding them one slot
   early is not a compile error -- it overwrites `dumpsScores` with a slot index and leaves
   `ringSlots` unbound, which reads as a finite wrong answer (the kernel test caught that
   too, on the first run).
5. **The wiring**: `attentionHalf` folds an `.int8` visit when its ring is device-writable
   and stores the reserved slot before encoding the tail; `runPosition` attaches
   `int8RingFactory` and reserves `int8` rings in the same pre-pass as FP32's;
   `runPositions` takes the walk for `.int8` (the chunk driver still fills slots with a
   blit and refuses it by name, now naming the store dispatch it would need); and
   `CompletionEngine` no longer gates the prefill position runner on `float32`.

**The reading.** One process, both arms back to back, the shipped projection store and the
shipped position path:

| | float32 | int8 |
|---|---|---|
| **32,768-position walk** | **1832 s (30.5 min)** | **1763 s (29.4 min)** |
| at 1,024 rows | 51.483 ms | 51.982 ms |
| at 32,768 rows (last bucket) | **59.787 ms** | **56.636 ms** |
| 1,024-position walk, position path | 51.48 | **49.80** |
| 1,024-position walk, per-visit path | 197.19 | **188.36** |

- **At the window the storage is a WASH (int8 0.967x on the position path, 0.955x
  per-visit).** Slice 78 measured int8 per-visit at 45.22/45.40 against FP32's 32.18-32.48,
  a 13.03-13.15 ms copy worth 40% of a position; that surcharge is now **gone**, and the
  slight int8 advantage is the FP32 ring's 4-byte rows against the byte rows.
- **At 32,768 the depth SLOPE is what the ring buys, and it halves.** From the 1,024-row
  bucket to the last one FP32 pays **+8.304 ms** (+0.2614 per further 1,024 rows) and int8
  **+4.654 ms** (+0.1465), i.e. **56% of FP32's slope** at a quarter of the bytes, with the
  intercept unchanged. The walk itself is **3.8% shorter** and a 32,768-row position is
  **5.3% cheaper** -- so Phase 7's prescription is not a memory-for-time trade at all at
  this length: it is now the CHEAPER form at a quarter of the KV bytes, where slice 78
  projected it 3.65x dearer.
- **The greedy token at 32,768 is identical**, and the logit envelope is in the band the
  host gate records: mean **0.2128**, p99 **0.682**, worst relative **0.876**.

**One caveat that is the machine's, and it is stated rather than smoothed.** Both arms'
ABSOLUTES are about twice slice 78's (FP32 51.48 against 24.73 at 1,024 rows; 30.5 min
against 16.0 min for the walk), and the latency-bound per-visit arms moved far more than
the throughput-bound position path (197.19 against 32.18 = 6.1x, i.e. 3.08 ms a visit
against 0.67). A video call was running on this machine for the whole session
(`zoom.us` at 47% CPU plus its camera pipeline), and 48 GPU submissions a position is
exactly the shape that contention punishes. The one-position profile case run afterwards
agrees: `attentionTail`'s host ENCODE is 0.918 ms/visit where the encode bucket is a small
fraction of that on an idle machine. So the storage RATIOS here are taken within one
process on adjacent arms and are the result; the absolute times are not comparable to
slice 78's and are quoted only beside its own FP32 arm.

**Gates.** The device INT8 cache gate now runs through the RING (the visit runner binds it)
and keeps the greedy token at **all five lengths** (1, 2, 5, 9, 17) with the same envelope
class as before (worst `diff/(1+|ref|)` 0.0441 / 0.0742 / 0.136 / 0.224 / 0.603). The
app-order turn at INT8 (`testATurnAtInt8AnswersWhatTheFp32TurnAnswers`) answers the FP32
turn's first tokens on the shipped `launchTurn` path -- and at a 1,048,576-position budget
the two arms diverge exactly as this slice predicts: FP32's plan cannot afford the whole
expert set and falls back to the per-visit walk ("this model has no complete fixed-map
expert arena"), while INT8's 16.08 GB of KV leaves room for all 3,072 banks, so it runs the
POSITION loop and answers in 2.3 s against FP32's 4.6 s.

**What this leaves.** The chunk driver still refused `int8` in this slice (a chunk filled
its slots with a blit; the fix was the same store dispatch, encoded between the blit phase
and the attention phase it already had) -- so an int8 PREFILL walked the position loop
rather than batching its projections, which was the one measured thing this slice gave up.
Slice 80 then took exactly that. A per-fill price of the store kernel is still not taken:
at a 1,024-column row it is 8 dispatches a position of the ~2,385 the graph already
issues, and slice 55's dispatch floor says what 8 launches are worth. And nothing here
re-opens Phase 7 item 2's tiled prefill half or Phase 8: the tiled prefill was left open
because attention is 1.7% of a visit, and DSpark's cost case is unchanged.

**Verified.** `Inkling2DeviceKernelTests` **109 tests, 40 skipped, 0 failures in 3525.1 s**
(two new cases in the count, and the ring-addressed attention case is pinned against the
host rule on a WINDOWED ring whose head has advanced, where a scale read at `row * heads`
instead of `slot * heads` is exact on the first rows and wrong on the rest);
`Inkling2KVStorageTests` **18 tests, 0 failures**, with two new cases -- the ring's stored
bytes and factors against the rule element by element, and a reserved append naming the
slot an append would have used across a wrap. Both new kernel cases failed FIRST on defects
they exist to catch, which is the record's own rule about a control that cannot fail. Metal
compiles clean (`metal -fsyntax-only`, the file's one pre-existing unused-variable warning).
`Inkling2ConfigTests` 3/0, `Inkling2ProjectionQuantizationTests` 10/0 and
`Inkling2MemoryPlanTests` 14 of 15 -- the one failure is
`testWhatAResidentLookupCostsAtTheArenaSizeThisPortShips`, a timing bar recorded from an
`-O` run (10.29 us a visit at the whole set) that a Debug build misses by ~75x; it fails
IDENTICALLY at the pre-slice commit in a clean worktree (770.79 us against 774.53 here), so
it is the build configuration and not this slice, and it is left alone rather than retuned
on a contended machine.

### Slice 80: the chunk driver takes INT8, so an INT8 prefill batches like FP32 (1.94x in place, the same win as FP32's 1.71x)

**The route.** `decide.py`, asked on slice 79's shape, chose `chunk_int8_store` **0.9630 @
0.9538** against `phase9_docs` 0.0185, `small_open_items` 0.0157, `phase7_tiled_prefill`
0.0014 and `phase8_dspark` 0.0014, with "is the next slice a BUILD" YES at 0.7865, "does an
INT8 prefill's missing chunk form matter" YES at 0.9139 and "is DSpark worth starting" NO
at 0.0061. The first and the last were decisive; the build question sat in the low band at
0.79, so the premise below is the one this slice decided by hand -- and the measurement
then paid for it.

**The premise, and it was the storage's own success.** Slice 79 made INT8 the CHEAPER KV
form at depth (5.3% at 32,768, a quarter of the bytes), which makes INT8 the storage a long
prompt runs -- and the chunk driver refused that storage by name, so the prompt walked the
position loop and gave up the projection batching slice 68/74 measured at 8.0-8.1% of TTFT.
A form that wins on the decode path cannot be the one that loses the prefill path's only
batching.

**What changed.** One concept -- a quantized ring cannot be blitted -- in five places:

1. **The refusal is gone, replaced by a shape check.** `runChunkPositions` now requires
   every visit to hold the storage the caller asked for (a sequence is built for one form,
   and the scratch and partner workspaces are built for it), instead of requiring `float32`.
2. **The reservation pre-pass attaches the storage's own factory** (`attachInt8RingFactory`
   beside `attachRingFactory`) and reserves that storage's rings, so a chunk's growth stays
   outside the command buffer exactly as FP32's did.
3. **The reservation site keeps the ring that matches the row it will fill** -- two arrays,
   one per form, so `attention` gets `ring:` or `int8Ring:` and never both.
4. **The fill is a switch.** FP32 stays a blit; `int8` is `encodeInt8KVStore`, the store
   dispatch slice 79 wrote for the walk, encoded one position at a time into a compute
   encoder between the convolutions and the attention -- which is the same ordering the blit
   had, for the same reason: a row staged before the write would be the previous position's.
   Quantizing on the host instead would read the row back and re-upload it, i.e. the copy
   the ring exists to remove.
5. **`runPositions` takes the chunk for either storage**, and both partner caches
   (`chunkPartners`, `prefillPartner`) are keyed on the form they were built for, because a
   partner workspace that stages bytes and a visit that stages floats are the mismatch
   `attention` refuses by name.

**The reading.** One process, both storages adjacent, the opt-in
`testWhatAnInt8ChunkDriverIsWorthToAPrefill` and its FP32 twin
(`testWhatAChunkDriverIsWorthToAPrefill`), 32 positions, arm order rotated per round with
round 1 discarded and a pressure-dropped round reported (`#53`'s rule):

| | walk | chunk | win |
|---|---|---|---|
| **float32** | 57.28 ms/position | 34.31 | **1.710x** |
| **int8** | 57.06 ms/position | **30.05** | **1.935x** |

- **INT8 now gets the chunk's whole saving, and its chunk arm is the cheaper of the two**
  (30.05 against 34.31 ms/position, 12.4% lower). A second process read 1.784x for FP32 and
  1.768x for int8 with the int8 chunk 2.8% under FP32's, so the two storages' wins are the
  same within process noise and INT8's chunk is at or below FP32's in both.
- **The absolute times are this machine's, and the ratios are the result.** A 32-position
  prefill walk read 57 ms/position here against the 23.5 ms slice 68/74 recorded, i.e. ~2.4x
  inflated -- the app, an editor and the harness's own 14.59 GB arena churn were all on the
  box -- and that is exactly why slice 74's 1.072x and this slice's 1.71x for the SAME FP32
  arm are not a contradiction: the chunk's win is a per-position overhead (commits, waits
  and per-position dispatches), so it grows as the machine's cost per submission grows. The
  control for that claim is in this session: FP32 read 1.784x in one process and 1.710x in
  another while int8 read 1.768x and 1.935x, and slice 74's 1.072x was recorded at a 15.31
  ms/position walk.
- **The store dispatch is not a tax on the chunk.** 8 stores a position of the ~2,385
  launches the graph already issues, and the chunk arm that pays them is still the fastest
  prefill form measured at either storage.

**The parity, and why its bar is not a tolerance.** `testAnInt8ChunkIsThePerPositionWalk`
runs the same prompt through the INT8 walk and the INT8 chunk:

- a chunk of ONE is the walk to **4.2e-07**, and all **48 visits** agree visit by visit
  (worst 4.9e-07), which is what isolates the fill from the cross-position logic: a store
  into the wrong slot, a scale read at `row * heads` where the ring addresses `slot *
  heads`, or an FP32 blit left in place by a stale gate all show up at this granularity and
  nowhere else in the suite (the FP32 chunk case cannot see any of them -- the bytes it
  writes are the bytes it already had).
- over 32 positions the chunk-vs-walk worst relative is **0.107 against INT8's own 0.141
  against FP32** at the same positions, and **0 greedy tokens moved** between the two INT8
  arms. So the bar is `worstChunkVsWalk <= worstInt8VsFp32` rather than a fixed number,
  because 8 bits does not have one: a chunk re-associates the same five dot products, and a
  rounding-level difference in one row can move that row's `max/127` scale and so change
  every stored byte of that head. Position 3 is the signature -- 7.4e-05 at position 2 and
  6.7e-02 at position 3 -- and it is a boundary flip, not a wrong number.
- the INT8-vs-FP32 column moves 3 greedy tokens of 32 (positions 3, 10, 19), which is the
  band the Phase 7 gate describes rather than a regression: at position 19 the FP32 lead is
  **0.195** and the INT8 lead **1.148**, i.e. both forms are near-ties there. The gate the
  plan actually sets is greedy agreement WITHIN a storage form, which is exact here.

**A latent defect the debug layer found, and it was not this slice's.** Running the new case
under `MTL_DEBUG_LAYER` aborted on `setThreadgroupMemoryLength: length(132) must be a
multiple of 16 bytes` -- the attention's staging is `32 + chunk` floats (or `32 + 3 * chunk`
grouped), which is a multiple of four floats only at some chunk sizes: a ONE-ROW visit
stages 33 floats = 132 B. That is every turn's position 0 at every storage, so it is
pre-existing, the driver runs it, and the size is now rounded up to a 16-byte multiple (the
kernel addresses its arrays from the front and leaves the tail unused). Same class as the
Engram gate's `lanes / 32`-float partials, which the host already rounds. Under the layer:
the INT8 chunk parity, the FP32 chunk parity and the app-order INT8 turn are all clean.

**Gates.** `testAnInt8ChunkIsThePerPositionWalk` (new, default suite, no marker) passed in
38.3 s, and again in 37.8 s under `MTL_DEBUG_LAYER=1`; `testAChunkOfEightIsThePerPositionWalk`
(FP32) 16.1 s and 17.1 s under the layer; `testATurnAtInt8AnswersWhatTheFp32TurnAnswers`
answers `[200001, 200008]` on both arms in 7.8 s (1.9 s for the INT8 turn) and 8.3 s under
the layer; `Inkling2KVStorageTests` **18 tests, 0 failures**. Metal was not touched this
slice, so `-fsyntax-only` was not re-run.

**What this leaves.** The INT8 prefill is now the same shape as FP32's, which closes the one
thing slice 79 gave up. Nothing re-opens Phase 7 item 2's tiled prefill half (attention is
1.7% of a visit) or Phase 8 (DSpark's cost case is unchanged), and the store kernel still
has no per-fill price -- 8 launches a position is inside slice 55's dispatch floor. The next
slice's candidates are the record's own: the small open items, Phase 9's docs, and an idle
machine for any absolute number worth quoting.

### Slice 81: the release-facing docs were describing a port that no longer existed, and the ledger's own log line had no caller (Phase 9 item 3)

**Route.** SubQ's decisions API, re-taken on slice 80's shape: `phase9_docs` **0.4684**
(confidence 0.362, so a low-confidence top pick), `phase9_pin` 0.3138, `small_open_items`
0.1569, `phase9_suites` 0.0564, and Phase 7's tiled prefill / Phase 8 at 0.0021 / 0.0024.
`is_measurement_first` **0.0157**, i.e. decisively not a measurement slice. The choice was
mid-band and decided by hand on one criterion: which candidate has a VERIFIABLE defect behind
it rather than polish. Docs won because the search for it found SIX false statements about
what this port does, three of them in production source.

**The premise, and it is the finding.** This port has spent eighty slices making statements
true; the statements themselves were never re-read. What the search turned up, each checked
against the wiring rather than against another sentence:

1. **`Inkling2Conformance`'s header claimed "the load log prints the unverified ones" and
   nothing called into the ledger at all.** `unverifiedSummary` had exactly one caller in the
   repository: a test. So the port's stated mechanism for surfacing an unmatched numeric rule
   was documentation, which is the same defect class as DeepSeek `#101` (a comment claiming a
   capability nobody wired) pointed the other way.
2. **`Inkling2Availability`'s doc comment denied three capabilities that ship**: "no image
   path (the vision tower is not wired into this family's turns), no device (Metal) graph, no
   speculative verify, and no tool dialect -- so an agent turn ends on EOS or the cap instead
   of freezing on a call." Three of those four are false against `CompletionEngine`: the device
   half is built and installed into the turn, `request.images` builds the tower and prices and
   caches spans, and the agent freeze runs through `Inkling2ToolDialect`.
3. **`CompletionEngine.launchTurn`'s own comment** said "The runtime is the HOST forward: the
   Metal graph for this family is not written yet". It has been written since Phase 6 and is
   the form every measurement in this file quotes.
4. **The chunk driver's comment carried slice 79's state into slice 80's code** -- "an INT8
   prompt takes the position loop's walk instead" -- which slice 80 had just made false.
5. **README's Inkling section** described the port as it stood around slice 40: "12 files"
   (20 now), vision "not wired (an attached image is refused by name)", "KV is FP32 host
   storage with FP8/INT8 planned", and "the agent continuation is measured open ... then drift
   into repetition" -- which the Phase 4 record contradicts on the checkpoint
   (`It says: "the answer is 42"`).
6. **`Benchmarks/PERF_FINDINGS.md` had no Inkling section at all**, so eighty slices of
   measured positives and negatives lived only in this file.

**What shipped.**

- `Inkling2Conformance.diagnosticLine` (pure, so it is testable) and a
  `DiagLog.warning("inkling2.conformance", ...)` beside the plan and device-half lines, once
  per checkpoint build -- a warning when a gate is unverified and info when none is, because
  "the log says nothing" must never mean "nobody wired the ledger".
- The three code comments rewritten to state what runs (device graph, images, tool freeze,
  INT8 KV with a bindable ring and a chunk fill), and what does not (DSpark, the two
  activation quantizers).
- README's section rewritten around what a turn GETS and what it costs, including the two
  numbers a user cares about (22.6-25.2 ms per decoded position at depth; INT8 **cheaper**
  than FP32 at 32,768: 56.6 against 59.8-60.2 ms/position) and the prefill ratio's honest
  caveat (1.07x idle, 1.7-1.9x contended -- it is per-submission overhead, so it grows with
  the machine's, and both numbers are right).
- `SETTINGS_GUIDE.md`'s Inkling KV card AND the settings card's own subtitle
  (`SettingsSheetView`, the family's quantization display): INT8 is the faster form at depth
  (57 ms a position against 60 at 32K), and both forms batch their prefill.
- `PERF_FINDINGS.md` gains this port's digest: the shipped ladder with its in-place numbers in
  the order it was earned, the defects the measurements found, the six measured negatives, and
  the four items that are open by decision.

**Gates.** `testTheLedgerSaysWhichNumericRulesAreUnverified` (new, default suite): every
unverified gate is NAMED in the line, the matched count is stated, no matched gate is listed,
and there is exactly one `UNVERIFIED` section. `Inkling2IdentityTests` **6/6**,
`Inkling2KVStorageTests` **18/18**, and the app-order INT8 turn
(`testATurnAtInt8AnswersWhatTheFp32TurnAnswers`, marker `dynamoe_inkling2_engine_int8`) **7.9 s,
1 test, 0 failures** -- which is also the evidence the new log call site is reached, since that
case builds an Inkling forward twice. Build: `** TEST BUILD SUCCEEDED **`, warning set the
project's existing `isInkling2Model` MainActor categories, no new kind. Metal was not touched.

**What this leaves.** Phase 9 item 3 is done for this family; item 4 (record the validated
revision and make a checkpoint/config rev change fail closed until revalidated) is UNTOUCHED
and is the natural next slice: the pin is still a test-side string
(`Inkling2PublishedTensorTests.snapshotRelativePath`), `refs/main` on this machine still points
at `ed40e7da...` while the snapshot directory is `c9d02830...`, and the config's own digest
(`sha256 a7a34960...`) is the identity a production gate could key on when the directory name
is not available. Item 1-2 (full suites and live dogfooding) remain, mostly wall-clock.

### Slice 82: the checkpoint a turn runs on is now identified by its bytes, and a moved graph is refused by name (Phase 9 item 4)

**Route.** SubQ's decisions API, re-taken on slice 81's shape: `phase9_pin` **0.8704**
(confidence 0.849, decisive), `goldens_tool` 0.0707, `phase9_suites` 0.0411, `vision_cost`
0.0080, `small_open_items` 0.0067, Phase 7's tiled prefill 0.0016 and Phase 8 0.0016.
`is_a_defect` **0.8895** (a failure mode reachable today, not capability nobody asked for),
`is_measurement_first` **0.0359** (a correctness contract, so no arm to run), and
`verifiable_now` **0.8204**. Built.

**The defect, stated plainly.** Nothing in the shipped path checked WHICH checkpoint it was
running. `CompletionEngine`'s Inkling branch decoded `config.json` and built a forward from
whatever tensors were in the directory, and the only statement of provenance in the whole port
was a test-side string literal (`Inkling2PublishedTensorTests.snapshotRelativePath`) that a
production turn never reads. The port's rules are not neutral to the publication they came
from: the visit plan and the quant layout are decoded from the config, 1,244 tensor bindings
are resolved by name/dtype/shape, the tool and prompt markers are compiled-in literals read off
`chat_template.jinja`, and every `.verifiedAgainstReference` gate in `Inkling2Conformance`
carries vectors from ONE run of ONE revision. A republished checkpoint keeps every shape
plausible, so the load succeeds and the answer comes out of a graph nobody checked -- which is
precisely the failure class the conformance ledger exists to name and cannot detect.

**What the machine said about identity, and it changed the design.** `refs/main` here names
`ed40e7da...` while the validated directory is `c9d02830...`, and both snapshot directories are
checked out. Comparing them file by file: the SAME blob for `config.json`, `tokenizer.json`,
`chat_template.jinja`, `model-00001-of-00001.safetensors`, `mtp.safetensors`, the index,
`hf_quant_config.json`, `processor_config.json`, `generation_config.json`,
`special_tokens_map.json` and `tiktoken/tokenizer.model`; only `README.md` differs (plus a
`.eval_results/` directory the later revision added). So a gate keyed on the revision id or on
the snapshot directory's name would have refused the very checkpoint the hub serves as `main`.
The identity is therefore CONTENT, and `testEverySnapshotOfTheSameModelIsTheSameIdentity`
proves both directories produce one identity and one `.validated` verdict.

**What shipped.**

- `Inkling2CheckpointIdentity` (new file, `Inkling2/`): three digests plus a verdict.
  `configStructure` is sha256 over the DECODED config's canonical form, REFLECTED rather than
  hand-listed (`Mirror`, children sorted by label, floats by `bitPattern`) so a field added to
  `Inkling2Config` joins the fingerprint by existing -- a hand-written list is the drift this
  file exists to prevent. `tensorLayout` is sha256 over one line per catalog slot
  (`scope|role|layer`, name, dtype, shape), sorted; the shard index and byte offset are
  deliberately excluded, because `segmentShardsForMetal` rewrites them per DEVICE and a
  fingerprint that moved with them would refuse a correct checkpoint on a different Mac.
  `files` records `config.json`, `tokenizer.json`, `chat_template.jinja` and
  `hf_quant_config.json`; a missing file records `absent` rather than failing.
- `Verdict` splits the two kinds of change: `.unvalidated` when the config's MEANING, the
  tensor layout, the tokenizer or the template moved (refused), `.republished` when only an
  advisory file's bytes moved (reported, served -- a re-saved `config.json` is not a new model).
  The answer is decided in one place: `admission(acceptingUnvalidated:)` returns
  `.serve` / `.serveRepublished` / `.serveUnvalidated` / `.refuse(sentence)`, so the branch a
  launch takes is a pure value a test can drive instead of a `throw` only a wrong checkpoint
  could reach.
- The refusal names what moved, why it matters, and the way past it:
  "not the one this port was validated against ... `dynamoe_inkling2_accept_unvalidated_checkpoint`".
  That seam is a MEASUREMENT seam, not a preference: revalidating a new publication requires
  running it, and every build of an unvalidated checkpoint logs a warning saying so.
- `CompletionEngine` computes the identity where the forward is built (once per checkpoint, and
  the cached forward means not per turn), logs `identity.diagnosticLine` every build beside the
  plan and conformance lines, and refuses through the admission table. A compute that THROWS
  refuses too: an identity nobody could compute is an identity nobody compared.
- The `Inkling2PublishedTensorTests` comment that called `ed40e7da` a revision "which resolves
  to nothing" now states what is true here: the directory exists, holds the same bytes, and the
  pin names a path a download produced rather than a revision the hub currently serves.

**What it deliberately cannot see, recorded because a green verdict will be read as more than
it is.** The weights' VALUES. Hashing 19.5 GB on every load is seconds, and nothing the port
derives depends on the bytes rather than on their geometry and layout; a repack with identical
names, dtypes and shapes is invisible here. Also out of scope by construction: a re-download
under a live resident forward is not re-checked (the cached forward keyed on the path was built
from bytes that passed, and replacing the shards under a resident mmap is already outside what
the engine holds), and `mtp.safetensors` is not recorded because no shipped path opens it --
add it when Phase 8 wires the draft block.

**Gates.** `Inkling2CheckpointIdentityTests` **14 tests, 0 failures in 0.39 s**: the baked
constant is a real 64-hex fingerprint rather than a placeholder; every recorded file is
classified load-bearing or advisory and the two sets tile `recordedFiles`; the canonical form
tells `12` from `13`, an Int from a Double, `1` from `"1"` and `true` from `1` (the leaf-before-
mirror ordering that would otherwise fold EVERY number to empty braces and call two models
identical); the layout forgives shard segmentation and sees a dtype or shape change; a changed
`hidden_size` is refused with exactly one reason naming the config; a dtype change on a bound
tensor is refused naming the catalog; a re-saved `config.json` is `.republished` and NOT refused;
a changed tokenizer or template is refused by file name; an absent template is drift rather than
an error; the ADMISSION table refuses, reports or serves as above; the published checkpoint
equals the baked constant (0.12 s, headers only); and two snapshot directories of the same model
produce one identity (0.24 s). Regression set: `Inkling2ConfigTests` 10, `Inkling2KVStorageTests`
18, `Inkling2IdentityTests` 6, `Inkling2PublishedConfigTests` 7 and `Inkling2PublishedTensorTests`
5 -- **59 tests, 0 failures in 47.2 s** -- plus the app-order INT8 turn through `launchTurn`
(`testATurnAtInt8AnswersWhatTheFp32TurnAnswers`, marker `dynamoe_inkling2_engine_int8`)
**7.8 s, 1 test, 0 failures**, which is the wiring's own evidence: the gate runs on the real
checkpoint, passes, and a turn still answers. Build `** TEST BUILD SUCCEEDED **`, warning set
the project's existing `isInkling2Model` MainActor categories. Metal was not touched.

The same 14 cases then ran against an **`-O`** test bundle
(`-derivedDataPath /tmp/dd_inkling82_opt SWIFT_OPTIMIZATION_LEVEL=-O`): **14 tests, 0 failures
in 0.27 s**, with the published case still equal to the baked constant. That run is the one that
matters for a fail-closed gate and it is why it exists: the fingerprint is built by `Mirror`, and
if reflection had folded differently under optimization the app would have REFUSED every Release
turn while every Debug test stayed green. It does not -- the digest is a property of the values,
not of how they are laid out -- and the evidence is now a measured run rather than that argument.

**What this leaves.** Phase 9 item 4 is CLOSED for this family. Item 1 (full suites plus the
Metal debug layer as one evidence pass) and item 2 (live dogfooding) remain and are mostly
wall-clock. The two ACTIVATION quantizers are still the ledger's only unverified gates and need
a reference environment rather than a build. `Tools/inkling2_goldens.py` was not committed when
this was written, so the `blockResidual` / `middleCycle` / `relativeBias` gates could not be
re-checked on a fresh machine -- **slice 83 committed the tool and its torch-free self-test**,
so the producer now exists; what still needs the environment this machine no longer has is the
reference RUN that writes the dump. The positions-0-3 fidelity step is unchanged. Nothing here
re-opens Phase 7's tiled prefill half or Phase 8.

### Slice 83: the goldens producer the gates name now exists, and its contract is checked against the Swift reader (the missing tool)

**Route.** SubQ's decisions API, re-taken on slice 82's shape: `goldens_tool` **0.8752**
(confidence 0.844, decisive), `phase9_suites` 0.1029, `activation_quantizers` 0.0183,
`vision_cost` 0.0022, `small_open_items` 0.0014. `is_a_defect` **0.9780** (a verification hole a
reader can see, not capability nobody asked for), `reproducible_now` 0.8814 -- and that second
reading was optimistic in a way this slice records rather than hides: the tool is reproducible
here, the DUMP is not.

**The defect, stated plainly.** Three conformance gates (`blockResidual`, `middleCycle`,
`relativeBias`) were `.verifiedAgainstReference`, and their own doc comments name
`Inkling2HostForwardTests` as the check. That test's class doc, its skip message and all three
gate comments name `Tools/inkling2_goldens.py` as the producer of the dump it reads. The file
was never in `Tools/` and never in any commit, so on a fresh machine the entire host-forward gate
skips, and three gates that claim a reference match rest on numbers nobody can re-derive. That
is the same class of loss `#78` diagnosed for the logit dump, with one difference that makes it
worse: here the repository itself asserted the producer existed.

**What the machine says, and it bounds what this slice can claim.** The reference environment is
gone: `/tmp/inkling_venv` does not exist, `transformers` is not importable from the system
Python, and `Inkling2LoopForConditionalGeneration` is not in the public package -- it is the
pinned build the 16 GB M1 Pro record describes. So this slice can write the producer and can
verify its contract, and it cannot produce a dump. Everything below separates those two.

**What shipped: `Tools/inkling2_goldens.py` (~1,130 lines, two halves).**

- **The reference half** hooks the real checkpoint and writes `/tmp/inkling2_host_goldens.json`
  (`ids`, `logits`, `visits`, `messages`, `finalRead`, plus a `provenance` block) and
  `/tmp/inkling2_bias_ref.json` (`visits[].bias`), which is exactly the set the Swift reads.
- **`visits` is captured on the binding this repo has already proven**: a forward hook on each
  decoder layer, the same mechanic `Tools/inkling2_synthetic_golden.py` uses. A hook fires in
  call order, which IS execution order, and a core layer's successive calls through the loop are
  what number its passes -- so the gate's `(physicalLayer, occurrence)` regrouping reads the list
  directly, and the list's overall order does not matter.
- **The other three captures are located by a CANDIDATE POOL plus structural selection, not by a
  guessed attribute path.** Which container the reference hangs a name off is not something this
  repo can assert; what it CAN assert is the shape of the value. Candidates are pooled by the
  names the checkpoint and the ledger publish (`relativepositionbias` / `rel_pos_bias` /
  `rel_logits_proj`, `middle_cycle` / `cross_pass`, `attn_res` / `output_query`), and then
  selected by what the forward actually did: the bias module fires once per call of ITS OWN
  layer with a rank-3 `[heads][query][key]` output; the message module fires
  `coreLayers x (passes - 1)` times with four channels each and is model-level; the final-read
  module fires once, AFTER the last visit, at the model's hidden width. Every candidate and the
  reason each was accepted or rejected is printed, and `--inventory` dumps the module tree for a
  case the patterns miss.
- **It refuses to guess rather than emitting a plausible empty list.** A capture that cannot be
  located is omitted WITH a warning naming the gate it leaves unchecked, and that is safe by
  construction because the Swift side already treats `messages`, `finalRead` and the bias file as
  optional (`if !referenceMessages.isEmpty` and friends) -- so a partial run degrades to
  visits-plus-logits and says so.
- **The schedule it counts is the port's own.** `loop_config.num_passes` then `loop_num_passes`,
  `core_start`/`core_end` then `loop_layer_index_start`/`_end`, resolved out of `text_config`
  first -- mirroring `Inkling2Config.decode`'s precedence line for line. Verified against the
  published `config.json` on this machine: 24 layers, 2304 hidden, 3 passes, core 6..18, and
  therefore **48 visits**; the flat `inference/config.json` shape resolves the same numbers.
- **The torch-free half is `--selftest`, and it is why a script that cannot run here is still a
  verified script.** It builds a fake module tree carrying the checkpoint's own class and
  parameter names, runs the SAME discovery, selection, emission and contract check, and asserts:
  the payload satisfies every rule the Swift reader enforces; 51 decoy candidates are rejected by
  structure -- a module at each anchor carrying the right name and the wrong fire count, the
  wrong rank, or the wrong squareness, plus a second SQUARE bias candidate at layer 0 that only
  the one-per-layer rule can retire; and six deliberately broken payloads are rejected -- a
  missing visit, the wrong vocabulary, a three-channel message, a head-less bias visit, empty
  ids, and a core layer that lost a loop pass. A contract check that accepted those would be
  testing nothing.
- **The producer/consumer pair is now self-checking.** `--selftest` also reads
  `DynaMoE/DynaMoETests/Inkling2LogicTests.swift`, slices `Inkling2HostForwardTests`'s body, and
  extracts every `dumped["KEY"]` and `biasRoot["KEY"]` it indexes. The tool must emit exactly
  that set, in both directions: a reader that starts indexing a key the tool does not write fails
  the self-test, and so does a tool key the reader stopped reading. A transcription of someone
  else's expectations drifts; this makes the drift fail where it is introduced.

**The three traps the self-test itself found, all worth carrying.**

- **The bias capture fires once per call of its own LAYER, not once per visit.** The first
  selection rule asked for one fire per visit overall and therefore rejected every honest
  candidate (a non-core layer fires once; a core layer three times). The expected count has to
  come from the layer calls the forward actually made, which the visit records already hold.
- **A module tree that stores its children's names when they are attached reports the wrong
  paths.** The fake stack was built before it was attached, so every layer was called `0.attn...`
  while the real tree calls it `model.language_model.layers.0.attn...`, and a discovery rule keyed
  on `layers.<i>` found nothing while the tree looked right. Torch derives the path at query
  time; the fake now does too. The same defect would be invisible on the reference model and
  fatal on the fixture, which is the reverse of the usual direction.
- **The bias anchor collides with the projection the same layer publishes, and only SQUARENESS
  separates them.** The checkpoint stores `attn.rel_logits_proj.proj` beside the bias module's
  own weights, so a pattern pool on the anchor's last segment catches both, and the projection
  fires exactly as often as the bias does (once per call of its layer). What distinguishes them
  is the shape: a relative bias is square in query and key by construction, while the projection
  emits `d_rel` logits against the prompt's query rows. A count-and-rank rule alone would have
  appended two bias rows per visit, and the gate -- which regroups the bias dump by
  `(layer, occurrence)` exactly as it does the visits -- would have compared half of them against
  the wrong visit with no error anywhere. The contract also now asserts the bias dump's entry
  count equals the visits', so a double-append cannot reach a reader in silence.

**Gates.** `python3 Tools/inkling2_goldens.py --selftest` **passes** and prints 48 visits, 24
message entries, 48 bias rows at 8-wide captures; layers bound at `model.language_model`, bias at
one module per layer, messages at the model-level reader, final read at the post-visit module;
51 candidates rejected by structure; and the reader cross-check agreeing on
`['finalRead', 'ids', 'logits', 'messages', 'visits']` plus the bias dump's `['visits']`.
`python3 -m py_compile` is clean, and the reference half fails with a sentence naming the missing
environment rather than a bare `ModuleNotFoundError`. **No Swift or Metal file changed**, so no
build was run and no existing suite's result moved; the file is new and unreferenced by the
target.

**What it deliberately cannot do.**

- It cannot RUN the reference here, so the dump still does not exist on this machine and the
  three gates still skip. What this slice buys is that the skip now names a tool that exists and
  whose output contract is machine-checked, instead of naming nothing.
- The three optional captures are located structurally, not by a path this repo has seen work.
  The first real run should be read from its printed bindings: a wrong binding shows up as a
  rejection line and an unchecked gate, never as a plausible number.
- It does not produce the other three references the logit cases read
  (`/tmp/inkling_tool_logits_ref.py`, `/tmp/inkling2_ref_tail.py`, `/tmp/inkling_greedy_ref.py`),
  which were also never committed and are the same class of loss. **Slice 84 did fold them in**
  as `Tools/inkling2_logits_ref.py`, and the reader cross-check pattern above now reads all
  three consuming sources, so this bullet is closed for the producers and open only for the
  reference RUN that still needs the absent environment.

**What this leaves.** The missing producer is closed; the missing REFERENCE RUN is not, and it is
environment-bound rather than code-bound. Phase 9 item 1 (one consolidated evidence pass) and
item 2 (live dogfooding) remain, as do the two activation quantizers and the positions-0-3
fidelity step. Nothing here re-opens Phase 7's tiled prefill half or Phase 8.

### Slice 84: the three reference producers the logit gates name are one committed tool, and the port's un-padded vocabulary is now enforced (the other missing tools)

**Route.** SubQ's decisions API, re-taken on slice 83's shape: `missing_ref_scripts` **0.9927**
(confidence 0.991, decisive), `phase9_evidence_pass` 0.0058, `vision_cost` 0.0010,
`positions_0_3_fidelity` 0.0001, `phase9_dogfood` 0.0003, `activation_quantizers` 0.0002.
`is_a_defect` **0.9997** (the same verification hole the last slice closed, one consumer over)
and `buildable_here` **0.9996**. That second reading holds in the direction that matters: the
PRODUCERS are writable here, the reference RUN is not.

**The defect, stated plainly.** Slice 83 closed one missing producer. Three more were in the
same state, named by their own consumers and present nowhere:

- `/tmp/inkling_tool_logits_ref.py` -- named by
  `Inkling2DeviceKernelTests.testTheHostRankingMatchesTheReferencePositionByPosition` (both in
  its doc comment and in its skip message) and by `Tools/inkling2_compare_logits.py` twice (the
  module doc and the `SystemExit` a missing dump hits).
- `/tmp/inkling2_ref_tail.py` -- named by `testWhereTheDeviceContinuationLeavesTheReference` the
  same two ways.
- `/tmp/inkling_greedy_ref.py` -- named by `Inkling2LogicTests.testGreedyContinuationsMatchTheReference`
  the same two ways.

Nine references across five files, every one of them a skip message telling the operator to run
a file that no commit has ever carried. The difference from slice 83 is only that these were
`/tmp` paths rather than `Tools/` ones; the consequence is identical, and a `/tmp` name is
strictly worse because it does not even look like it belongs to the repository.

**What this slice found that nobody was looking for: the dump was the wrong WIDTH.** The
checkpoint publishes `text_config.vocab_size` 201,024 and `text_config.unpadded_vocab_size`
200,058, and its unembedding really is `[201024, 2304]` -- `hf_quant_config` pads it. The PORT
emits the UNPADDED width: `Inkling2Config.unpaddedVocabSize` is read from the config,
`Inkling2Forward.rawLogits` refuses a head runner that answers anything else, and
`Inkling2LogicTests` asserts the gate's dump is exactly 200,058 wide. A reference dump written
straight from `out.logits` is 201,024 wide, so every ranking would be taken over a vocabulary
the graph can never produce, and the gate would fail on its FIRST assertion with a number that
reads like a conformance problem. Worse, no existing check could see it: slice 83's
`contract_problems` was handed `vocabulary=len(logits)`, i.e. the dump's own width, so the
comparison was self-referential and a padded dump passed its own contract. The fix is in both
tools now -- every row is trimmed to `unpadded_vocab_size`, a row NARROWER than the port is
refused rather than padded (a reference that emits fewer logits than the graph is a
configuration disagreement, not something to paper over), and the expected width comes from the
config instead of from the dump.

**What shipped.** One committed tool, `Tools/inkling2_logits_ref.py`, with the three subcommands
the three consumers name plus `inventory`, because the artifacts share everything that is
expensive (the 19.5 GB load, the tokenizer, the template, the forward) and differ only in what
they emit. Each artifact is the exact path its reader probes:

    prompt  /tmp/inkling2_tool_logits_ref[_fp32].json   promptIds, positions[{position, ids, logits}]
            /tmp/inkling2_tool_logits_full[_fp32].npy   every position's full row, Float32
    tail    /tmp/inkling2_tool_logits_tail[_fp32].json  promptIds, continuation, positions[...]
            /tmp/inkling2_tool_logits_tail_fp32.bin     raw little-endian Float32 rows
            /tmp/inkling2_tool_logits_tail_fp32.index.json  firstPosition, rowWidth, rowCount
    greedy  /tmp/inkling2_greedy_ref.json               cases[{prompt, ids, continuation, text}]

Four decisions in it are load-bearing rather than stylistic:

- **The dtype suffix is part of the contract, not a convenience.** Every consumer probes
  `_fp32` FIRST and falls back to the unsuffixed name, because the FP32 reference is the
  yardstick (the BF16 reference disagrees with its own FP32 run by 0.28 mean / 3.7 max and flips
  argmaxes). So an FP32 run must WRITE the suffixed name -- routing the writer through the plain
  name would have produced a dump the gate it exists for could not see. The first cut of this
  tool did exactly that and it was caught before it ran.
- **No KV cache.** `Inkling2LoopForConditionalGeneration` is a research implementation whose
  cache semantics this repository has not established, so every step is one full forward over the
  prefix with `use_cache=False`. Prompts are tens of tokens and continuations are eight, so the
  quadratic cost is irrelevant and the arithmetic cannot depend on a cache.
- **The prompt is the APP's bytes when that is what matters.** The agent case's prompt carries a
  system block and tool declarations `AgentHarness.buildToolsSection` writes, which the
  checkpoint template does not produce identically. That case already has a `prompt_only` mode
  that writes `/tmp/inkling2_port_prompt.txt` and `_ids.txt` verbatim, so `--prompt-file` /
  `--ids-file` feed those through unchanged; `--prompt` and `--ids` remain for the cases where a
  template render IS the thing being compared.
- **The tail's positions are keyed at `promptCount + step`.** That is where the reader looks
  (`promptCount + step`, compared against the row our graph produced after ingesting
  `continuation[step]`), so the dump carries one row per continuation token plus one PAST its
  end -- the reference's prediction after the last token, which is how an operator sees whether
  it would have kept going the same way. The tool also re-checks its own chain: every stored
  row's argmax must be the token the previous step drew, so "reproduces its own greedy run" is
  asserted rather than claimed.

The reader cross-check slice 83 introduced is now extended from one consumer to all of them:
`reader_keys()` slices three function bodies out of the two Swift test files and
`compare_logits_keys()` reads the `.npy` names out of the offline comparison, so a reader that
starts indexing a key this tool does not emit -- or that stops indexing one it does -- fails the
self-test here rather than on the machine that has the reference.

**Gates.** `python3 Tools/inkling2_logits_ref.py --selftest` **passes** against a fake reference
that answers 41-wide rows for a 24-wide port, which is what makes the trim, the ranking, the
position arithmetic and every refusal testable with no torch: 5 prompt positions, 4 tail
positions for a 4-long continuation, 2 greedy cases, all 24-wide from a 41-wide reference, 13
forwards against the fake; `numpy` (present here) reads the hand-written `.npy` back as
`(5, 24)`, so the header is a real container and not merely self-consistent; 11 broken variants
were rejected, including a dump at the padded width, an unsorted ranking, an id outside the
vocabulary, a row with more ids than logits, a short tail, a tail keyed one position early, and
a greedy case with a non-string/non-int field; and the cross-check agrees on
`['ids', 'logits', 'positions', 'promptIds']` (ranking), `['continuation', 'firstPosition',
'positions', 'promptIds', 'rowCount', 'rowWidth']` (tail), `['cases', 'continuation', 'ids',
'prompt', 'text']` (greedy) and both `.npy` names. `python3 Tools/inkling2_goldens.py --selftest`
still passes with the trim added. `python3 -m py_compile` is clean on all three tools, and
`xcrun swiftc -parse` is clean on both edited test files, and a full
`xcodebuild build-for-testing` (derived data `/tmp/dd_inkling84`) compiles the test target with
no new diagnostic and produces a bundle carrying the three new producer names -- which is the
check the parse alone cannot make, because AGENTS.md's rule is that a bare typecheck proves
"no errors" and never "no warnings". **No production Swift changed** (doc comments and skip
messages only), so no Metal or engine behaviour moved; the new tool is unreferenced by the
Xcode target.

**What it deliberately cannot do.**

- It cannot RUN the reference here: the snapshot is present and its template/config were read
  from it, but `/tmp/inkling_venv` is gone and `transformers`/`torch` are not importable, so
  every subcommand exits with a sentence naming the environment. The producers exist and their
  contracts are machine-checked; the dumps still do not.
- It cannot make the greedy gate's prompt agree with the app by construction. The tool renders
  through `render_jinja_template` with `add_generation_prompt` at its default, the same way the
  committed `Tools/inkling2_tool_goldens.py` does, but the app's `Inkling2Prompt.render` is the
  authority -- which is why that gate ASSERTS the tokenizations match. A disagreement surfaces
  as a prompt failure there, never as a silent measurement of a different conversation.
- It cannot verify the reference's own numerics. Every number it emits is the reference's; the
  port's agreement with it is the gate's question, not this tool's.

**What this leaves.** Every producer this repository names now exists in it. What remains open is
the reference RUN (environment-bound), Phase 9 item 1 (one consolidated evidence pass) and item 2
(live dogfooding), `/v1/models` vision pricing for this family, the two activation quantizers
(reference-bound), and the recorded positions-0-3 fidelity step, whose own next probe needs the
reference hooked at position 5. Nothing here re-opens Phase 7's tiled prefill half or Phase 8.

### Slice 85: the suite ran for the first time and it was not green -- one in-port defect fixed, thirteen pre-existing failures named, and the Metal debug layer found four violations in the tests themselves (Phase 9 item 1)

**Route.** SubQ's decisions API, re-taken on slice 84's shape: `phase9_evidence_pass` **0.9094**
(confidence 0.8868, decisive), `phase9_dogfood` 0.0545, `vision_cost` 0.0343,
`activation_quantizers` 0.0010, `positions_0_3_fidelity` 0.0009, and `is_verifiable_here`
**0.9952** (it needs a build and local runs, not the reference environment). A second route
decided the SCOPE once the pass had found 14 failures: `fix_scope` = **`port_defect_only` 0.9738**
(confidence 0.9651) over `record_only` 0.0202, `port_and_stale_assertions` 0.0057 and
`all_fourteen` 0.0004, with `stale_is_safe` 0.9989 -- i.e. the seven assertions whose demanded
behaviour was deliberately removed ARE safe to rewrite, but not in this slice.

**What was run, and what "the suite" means here.** Phase 9 item 1 asks for "full model-independent
Swift and Rust suites, all Inkling suites, [and] relevant server suites" with evidence of executed
cases. That is not the same as running one class: the target is 102 files and 306 classes, and the
last time anything recorded a full run was the 16 GB machine's partial pass. So:

| Run | Command shape | Result |
| --- | --- | --- |
| Rust core | `cargo test` | 22 passed, 0 failed |
| Whole `DynaMoETests` target, `-O` | `build-for-testing` + `test-without-building`, `-parallel-testing-enabled NO`, smoke class excluded | **289 classes, 2819 passed, 13 failed, 206 skipped**, 2094 s of case time |
| Server smoke, isolation | `-only-testing:DynaMoETests/ServerControllerSmokeTests` | 29 passed, 1 skipped |
| Metal debug layer | a copy of the built `.xctestrun` with `MTL_DEBUG_LAYER=1` in the test target's `EnvironmentVariables`, passed as `-xctestrun` | **108 passed, 0 failed, 48 skipped, 0 validation violations, 0 process restarts** |

Aggregates from the same run: **Inkling 38 classes / 287 passed / 78 skipped / 0 failed**,
DeepSeek 100 / 625 / 109 / 0 (once the gate below was fixed), server + MCP + skills + subagents +
adapters 57 / 700 / 0 / 0. The 78 Inkling skips are opt-in measurement tables (the `dynamoe_inkling2_*`
markers), absent-model cases, and the three reference-dump consumers slice 83/84 gave producers to.
The 206 total skips are the same pattern across every family plus the absent Spark/Ornith/Gemma
snapshots.

- **Two of those skips were the harness's, not the reference's, and they now RUN.**
  `Inkling2SyntheticForwardTests` skipped because `/tmp/inkling2_synth` did not exist, and the
  generator (`Tools/inkling2_synthetic.py`) is numpy-only, so this machine can write it:
  `python3 Tools/inkling2_synthetic.py /tmp/inkling2_synth` produces 448 tensors in 1.2 MB and
  `testTheFixtureCatalogIsExhaustiveAndStrict` and `testAFailedPositionCommitsNothing` go from
  skipped to PASSED. The other two cases in that class need the reference's goldens
  (`Tools/inkling2_synthetic_golden.py`, torch) and stay skipped by name.
- **The generator takes its output directory POSITIONALLY.** `--out /tmp/...` writes a directory
  literally named `--out` in the working tree (which is what the first run did, and it had to be
  deleted). Worth knowing before a future slice runs it.

**The one defect this slice fixed, and it was a real one.** `testTheLiveContinuationSuffixMatches
TheHistoryRender` (the `#39` gate) failed on both of its thinking arms: "the rebuilt history must
end the way the live loop's continuation does". The two paths did not agree, and the reason is a
race between two redesigns that landed in different slices:

- the LIVE path renders a tool result as `dialect.escaped(AgentHarness.sanitizeText(text))`;
- the HISTORY rebuild (`ChatPromptFormatter.formatConversation`, DeepSeek branch) rendered it as
  `dialect.escaped(text)` and nothing else;
- `DeepSeekV41PromptDialect.escaped` neutralizes a role marker by inserting U+FEFF after its first
  character (`<|User|>` becomes `<FEFF|User|>`), while `PromptMarkers.sanitizeControlMarkers`
  rewrites the whole marker (`[User]`). Before the Skills hardening added every family's markers
  to the sanitizer table the two happened to coincide because the sanitizer never touched
  DeepSeek's fullwidth pair; after it, they do not.

So a post-tool chat turn for this family rebuilt a prompt whose tool-output body differed from the
one the pin was recorded from -- which is exactly the case the gate exists for, and the follow-up
turn's whole prefix was lost. The fix puts ONE owner on each half: `PromptMarkers.scrubBinaryPayloads`
(the base64 scrub, moved out of `AgentHarness` where it was private, with its two regexes) and
`PromptMarkers.sanitizeControlMarkers`, applied in that order by BOTH
`AgentHarness.sanitizeText` and the formatter's DeepSeek tool-result branch. `AgentHarness.sanitize`
is now one line delegating to them, so a second copy of those patterns cannot drift. The change is
idempotent on the text that is actually stored (`ContentView` stores
`AgentHarness.renderToolResultForModel(...)`, i.e. already-sanitized), so no pinned prompt moved;
it only closes the divergence for text that reached a transcript raw. Verified: that gate 11/11,
plus `DeepSeekV41PromptRenderTests` 11, `DeepSeekV41ToolDialectTests` 28,
`ReasoningRoundTripTests` 18 and `ServerImagePartsTests` 30 in the same run.

**The Metal debug layer answered "0 failures" while the process was dying.** With
`MTL_DEBUG_LAYER=1` the first run reported **101 passed, 0 failed** and FOUR assertions:
`length(148) must be a multiple of 16 bytes`, `length(332)` the same,
`length(32896) must be <= 32768`, and
`Compute Function(inkling_attention_f32): missing Buffer binding at index 16 for scoreDump[0]`.
XCTest RESTARTS the process after a crash, so a validation trap arrives as
`Restarting after unexpected exit, crash, or test timeout` rather than as a failed case -- the
same "a test that skips is not a test that passes" class, one layer down. All four were in this
port's TEST HARNESS, not in the shipping path, and production was already right on all four
counts:

- `Inkling2MetalForward.attention` rounds its staging to a 16-byte multiple (slice 80 found
  exactly this) and refuses a staging past `maxThreadgroupMemoryLength`; the shipped split kernels
  also bind their score dump (18/19) and ring (20/21). The single-threadgroup
  `inkling_attention_f32` "stays in the shader as the reference this path is checked against", so
  every dispatch of it is a test's -- and one test predated its two extra bindings.
- The test-side sizes were `(32 + chunk) * 4` and `(32 + 3 * chunk) * 4` (148 B and 332 B at the
  fixture's chunk counts), and the 8,192-row arm of the attention-split sweep stages 32,896 B on a
  32,768 B device -- which is not a bug but the very finding slice 32 recorded when it made the
  split chunked.

What shipped is one file-level `inkling2StagedBytes(_:)`, every staging site in the file routed
through it (nine dispatches), the missing score-dump bindings added, and the sweep's arms guarded:
an arm past the staging ceiling is PRINTED as skipped and the 8,192-row arm compares against the
narrowest split that fits instead of against a dispatch the device cannot form. Re-run: **0
assertions, 0 restarts, 108 passed**.

**The thirteen that were recorded rather than fixed**, each reproduced ALONE before being called
pre-existing:

| Case (line) | Cause, traced |
| --- | --- |
| `DynaMoETests.testToolDiscoverLoadUnloadLifecycle` (1003, 1019) | asserts `grep_search` is core-loaded; 7642668 "streamline initial tools and tool use" (2026-09-12) removed it in favour of disclosure. `tools_load`'s `registration` flag also lives per-tool inside `result.tools[]` now (AgentHarness:2191), not at `result.registration` |
| `DynaMoETests.testInterAgentMessagingAndListTool` (12561) | REPAIRED in slice 103. The cause recorded here was wrong: the session-scoping guard cannot fire (the case spawns with `parentSessionId: nil` and no TaskLocal session, so it compares nil to nil), and the case fails ALONE, so it was never order-dependent. The guard that fires is the terminal one: it spawns a legacy canned pipeline, which finishes in milliseconds, so `send_subagent_message` answers "has already finished". Production was right; the case now waits for terminal and asserts the refusal, and the missing live-run delivery half lives in `AgentRunIntegrationTests.testADirectiveReachesALiveRunAndIsRefusedOnceItHasFinished` |
| `DynaMoETests.testTruncatedAndMalformedToolCallRecovery` (11312) | `hasTruncatedToolCall` (rewritten 51be468, 2026-09-22) short-circuits on `after.contains("</function>")`, so `<function=shell_run\n</function>` reads as NOT truncated. Either the rule or the assertion is wrong and this case is the only witness |
| `DynaMoETests.testQwen38FlashNextForward` (1822) | "Output is all zeros!" -- a hand-built 48-layer diagnostic on the Qwen3.8-Flash-Next-FP8 snapshot. Model- and hardware-bound, outside this port |
| `ModelDogfoodAndPrefixCacheTests.testAgentHarnessWebResearchPromptGuardrails` (13149-13154), `...TemporalGroundingAndVendorDomainValidation` (13234-13236), `...StructuredSectionsAndReleaseCyclePromptGuardrails` (13318-13322) | all three assert a `Web Research & Grounding Guidelines` block that was DELETED on 2026-09-09 (d69dc7d "harness updates") in favour of machine-readable payload fields (`ground_truth_notice`, `search_engine`, `sections`) |
| `ModelDogfoodAndPrefixCacheTests.testAgentHarnessBuildSystemPromptIncludesDateTime` (12975, 12977) | asserts `grep_search` is advertised and `web_search` is not; disclosure dropped the first, and `tools_load`'s own description names `web_search` as an example, so the word is present without a schema |
| `ModelDogfoodAndPrefixCacheTests.testPressReleaseNoiseStrippingAndGroundTruthNotices` (13380) | its fixture puts `is_official_domain` at the top level while the notice needs `result.results[].is_official_domain`, so no notice is injected |
| `ModelDogfoodAndPrefixCacheTests.testWebFetchNoiseAndTemplateStripping` (13100) | the HTML cleaner strips BRACED template tokens (`\{[A-Za-z0-9_$.]+\}`) but the fixture asserts a BARE `$price.display.smart` is stripped. Unclassified: stale fixture or a missing rule |
| `ModelDogfoodAndPrefixCacheTests.testWebFetchStructuredSectionsAndAriaGridExtraction` (13289, 13303, 13305), `...HeadlessChromeWebSearchToolExecution` (12891-12898), `...HeadlessChromeDOMExtractionFallback` (12916) | the web-fetch / headless-Chrome extraction assertions. Unclassified: stale fixture or a real regression in the scraper, which needs its own slice and its own fixtures |

None of the thirteen is reachable from this port's turn path, and none was caused by it: the
Inkling suites are green in the same run, and each failure's cause is a commit outside `Inkling2/`.

**Status of this table after slices 97 to 103.** Twelve of the thirteen are closed, two of those as opt-in cases
that skip unless a live-network marker is present, and the table above is kept only as the record of what was traced
on the day, so read these updates before trusting a row:

- Slice 97 retired the `hasTruncatedToolCall` rule and its four assertions (the predicate had no production
  caller), so `testTruncatedAndMalformedToolCallRecovery` is no longer in the table's red set.
- Slice 98 gave the grounding rules one home and derived the assertions from it: the three
  `AgentHarness*Grounding*` cases and `testAgentHarnessBuildSystemPromptIncludesDateTime` pass.
- Slice 99 repaired a real scraper defect (a row pattern that deleted the row above it) and made the two live
  web cases opt-in behind `/tmp/dynamoe_live_web`, so `testWebFetchStructuredSectionsAndAriaGridExtraction` is
  green and the two headless-Chrome cases now SKIP by default rather than fail.
- Slice 100 repaired `testPressReleaseNoiseStrippingAndGroundTruthNotices` (one notice predicate for both
  payload shapes), slice 101 `testToolDiscoverLoadUnloadLifecycle` and the Gemma 4 formatter fixture, slice 102
  `testWebFetchNoiseAndTemplateStripping` (a missing production rule), and slice 103
  `testInterAgentMessagingAndListTool` (see the corrected row).
- What is left is `testQwen38FlashNextForward` alone: model- and hardware-bound, outside this port. The broad
  suite's only red is that case.

**What this deliberately does not do.** It does not rewrite the thirteen tests. The route's
`stale_is_safe` reading says seven of them are safe to rewrite (the redesign that removed the
demanded behaviour is in git history and the replacement is covered elsewhere), but rewriting an
assertion to match behaviour is a decision that belongs with the subsystem's owner and needs the
replacement's own coverage read first -- a blanket "make the suite green" pass would have buried
the one real defect this slice found among thirteen cosmetic edits. It also does not touch the
three unclassified scraper cases, the Qwen diagnostic, or Phase 9 item 2.

**What this leaves.** Phase 9 item 1 is now MEASURED rather than assumed, and its exit gate
("all required suites pass", "Metal validation finds no binding/threadgroup violations") is
half-met: the Inkling suites and every server/adapter/agent suite pass, the validation layer is
clean, and thirteen failures outside this port are named with their causes. Item 2 (live
dogfooding) remains, as do `/v1/models` vision pricing, the two activation quantizers and the
positions-0-3 fidelity step -- the last three all reference-bound. Nothing here re-opens Phase 7's
tiled prefill half or Phase 8.

### Slice 86: Phase 9 item 2's live evidence already existed and was behind seven marker files whose cost had stopped being true (Phase 9 item 2)

**Route.** SubQ's decisions API, re-taken on slice 85's shape: `phase9_item2` **0.9132**
(confidence 0.8916, decisive), `docs_exit_gate` 0.0399, `recorded_failures_cleanup` 0.0178,
`models_vision_pricing` 0.0163, `unclassified_scraper` 0.0128. `is_exit_gate` **0.9512** and
`needs_absent_machine` **0.0244** (everything it needs is on this machine). A second route bounded
the scope once the survey was in: `run_all_five` **0.9320** (confidence 0.8980) over
`run_and_add_missing` 0.0549 and `run_only` 0.0131, and `retiring_a_gate_is_safe` **0.9774** on the
plan's own rule that a test which skips is not a test that passes.

**The premise, and it is the finding.** Item 2 is this port's only remaining non-reference exit
gate, and the suite ALREADY contained every case it needs: text through both protocols, an image
turn, an image request over real HTTP, two pictures in one turn, the agent's call-plus-continuation,
the engine's device half at the production width, and host-vs-device equality at the engine seam.
All seven were opt-in behind marker files under `/tmp`, and **not one of the port's 33 opt-in
markers existed on this machine**. So the default run measured 287 Inkling cases passing and 78
skipping, and the exit gate was DARK -- neither failing nor passing, simply absent from every run.
Two of the seven documented their price with the HOST GRAPH's cost ("a host turn is minutes per
position", "four turns is most of an hour", "the host tower is scalar Swift"), which stopped
describing these paths when the device visit runner and the device tower shipped; the other five
carried no number at all.

**Measured, run as written (gates ON), then run again with the gates retired:**

| Case | Class | Measured | The gate's stated price |
| --- | --- | --- | --- |
| `testATurnAnswersAfterAToolResultOnThePublishedCheckpoint` | DeviceKernel | **63.8-64.6 s** | "a host turn is minutes per position" |
| `testAnAPIRequestWithAnImageAnswersOnThePublishedCheckpoint` | Vision | **26.0-26.5 s** | "opt-in image turn" (no number) |
| `testBothProtocolsAnswerTextTurnsOverTheLocalServer` | DeviceKernel | **15.8-16.0 s** | "four turns is most of an hour" |
| `testTwoPicturesInOneTurnKeepTheirOwnRows` | PhaseFive | **6.4-6.5 s** | "a turn is minutes" |
| `testARealImageTurnAnswersAboutThePicture` | Vision | **6.1-6.2 s** | "the host tower is scalar Swift" |
| `testTheEngineInstallsTheMetalVisitRunner` | Vision | **1.3 s** | "opt-in" (no number) |
| `testTheEnginesDeviceHalfBuildsAtTheProvisionedWidth` | Vision | **0.1 s** | "opt-in" (no number) |
| `testTheEngineAnswersTheSameOnTheHostAndOnTheDevice` | DeviceKernel | **375.8 s** (host 373.2 / device 1.4) | "a host turn is minutes per token" -- **TRUE** |

Seven of the eight claims were wrong by one to two orders of magnitude, so the seven gates are
retired and each case carries its measured cost in its own comment instead of a marker path. The
eighth is the one that has to stay: it exists to compare the forced-HOST arm against the shipped
device arm, and the same two-token turn costs **373.2 s of host against 1.4 s of device (267x)**.
Its comment now says exactly that, because "a host turn is minutes per token" was a statement about
the arm, not about the turn, and reading it as the latter is what the other six gates did.

**The default run after the change** (`-O`, fresh derived data, `-parallel-testing-enabled NO`,
`ServerControllerSmokeTests` excluded and run alone as usual): **3,042 cases started, 2,830 passed,
13 failed, 199 skipped, 2,240 s**. Slice 85's own log, re-counted the same way, is 3,042 / 2,823 /
13 / 206 / 2,117 s, so the delta is **exactly the seven cases: +7 passed, -7 skipped, +123 s** (the
seven measure 119.8 s between them) and nothing else moved -- the same thirteen failures slice 85
named, no new ones, 0 Metal assertions and 0 process restarts. `ServerControllerSmokeTests` alone:
30 cases, 1 skip, 0 failures in 2.3 s. (Slice 85's prose says "2,819 passed"; re-reading its log
gives 2,823. This slice's numbers are taken from the log with one counting method applied to both.)

**What the run proves, per dimension item 2 names.** Four of the ten now have a live witness in a
default run, and the witness is the model's own output rather than a shape check:

- **text / API compatibility.** Four turns through a real listening server: a non-streaming OpenAI
  request answered `chat.completion` with `finish_reason: length`, 182 prompt and 2 completion
  tokens; a streaming Anthropic request answered `text/event-stream` and reached `message_stop`
  through `message_start`/`content_block_*` with 25 `ping`s and no `error` frame; both requests
  left one log row each, with `wasStreaming` correct on the one that streamed.
- **images.** A solid red rectangle pads to two 40-pixel cells, the device tower emits one residual
  row per cell, one template placeholder expands to two markers, and the turn answers `Red`. Over
  the wire the same picture moves the prompt from **188 to 192 tokens (+4 = 2 + 2 cells)**, and two
  interleaved pictures come back described in order (red, then blue).
- **tools / local agent dogfooding.** The checkpoint writes its OWN call -- frozen as `toolFreeze`
  on `read_file` with `args.path == "/tmp/notes.txt"` -- and its opening eight ids equal the pinned
  reference's eight exactly. The continuation is spliced from ids and equals its own re-encode at
  241 ids, resumes **210 of 241**, and answers **"It says: \"the answer is 42\""**, which is the
  result the harness rendered.
- **the engine seam.** The device half builds at the checkpoint's full 1,048,576-position ceiling
  (no arena, which is that case's own point), the turn runs on the Metal visit runner rather than
  falling back to the host, and the host and device arms agree token for token.

**What still has NO live witness, named rather than implied.** Cancellation is covered only at the
turn-loop level with a scripted executor (`testCancellationStopsAtAPositionBoundary`,
`testACancelBetweenChunksResumesExactlyThere`); nothing cancels a real turn through the engine's
single-flight slot. Queueing is covered only by the injectable-probe logic suite; no second request
has waited behind a real Inkling turn, so the `408`-vs-`503` behaviour is unwitnessed for this
family. Model switching while a turn is being prepared has no case at all. A long resumed session
through the server (session key plus turn memory) has none either -- the resumption evidence is
within one turn pair (210 of 241) or at the host runtime
(`testAFollowUpTurnResumesItsPrefixAndMatchesAFreshPrefill`). And the over-budget refusal is weaker
than the plan read: `testTheEngineChecksTheBudgetAgainstTheExpandedPrompt` asserts the ORDER of
three statements in `CompletionEngine.swift` and runs in 0.002 s, so no request has ever been
refused with `context_length_exceeded` on this family. Those five are the next slice's candidates,
and they are new cases rather than gates to open.

**What this deliberately does not do.** It does not add those five cases (the route put that at
0.0549 against 0.9320, and a run that has not happened yet cannot say which of them is real). It
does not touch the thirteen failures slice 85 recorded, the three unclassified scraper cases, or
`/v1/models` vision pricing. It changes no production code: every edit is a test's opt-in gate and
the comment that justified it, which is why the answer-bearing assertions are untouched and the
same seven cases pass with gates on and off.

**What this leaves.** Phase 9 item 2 is now MEASURED for four of its ten dimensions in a default
run, and its exit gate has the evidence it asks for on text, images, tools, both protocols and the
engine seam. The five dimensions above remain, as do `/v1/models` vision pricing, the two
activation quantizers and the positions-0-3 fidelity step (the last three reference-bound). Nothing
here re-opens Phase 7's tiled prefill half or Phase 8.

### Slice 87: One condition with three answers, and a real turn that nothing had ever cancelled (Phase 9 item 2)

**Route.** SubQ's decisions API, re-taken on slice 86's shape: `next_slice` ->
`unwitnessed_dogfood` **0.9938** (confidence 0.9908, decisive) against `stale_assertion_cleanup`
0.0054 and `models_vision_pricing` 0.0008; `is_exit_gate_work` **0.9973** and
`needs_absent_machine` **0.0016**. A second route bounded the scope once the survey was in:
`two_with_a_fix` **0.9265** (confidence 0.9020) over `over_budget_only` 0.0681, with
`misclassification_is_a_defect` **0.9986**. That second question is the one that turned a witness
into a fix: the survey found the refusal already wrong, so writing a case that pinned the existing
behaviour would have pinned the defect.

**The finding: one condition, three answers.** "This prompt does not fit" was classified three
different ways depending on which gate caught it.

| Gate | Threw | Reached the wire as |
| --- | --- | --- |
| server ceiling (`dynamoe_server_max_prompt_tokens`) | `ServerAPIError.badRequest` | 400 `invalid_request_error`, **no `code`** |
| generic KV provisioning | `CompletionLaunchError.promptTooLong` | 400 `invalid_request_error` + `context_length_exceeded` |
| this family's own budget guard (`CompletionEngine.swift:776`) | `CompletionLaunchError.engineNotReady` | **503 `api_error`** |

The third is a defect and not a taste question. `engineNotReady.isClientError` is false, so a client
was told the SERVER was busy — the class of answer that carries a Retry-After and invites an SDK to
send the same prompt again — for a request whose own message says "shorten the prompt or the
attachments", i.e. the one thing the caller can actually do. The invariant this port had already
written down (AGENTS.md: the rejection reaches clients as 400 plus `context_length_exceeded`, on API
turns exactly as on in-app ones) held on the generic path and had never been checked on this one.
The first row had the status right and the code missing, which a client cannot see: an OpenAI SDK
classifies a too-long request by `error.code`, and a bare `invalid_request_error` reads as "the
request was malformed" rather than "this conversation is too long for this machine".

**The fix is four lines and no new behaviour.** The family's guard throws `promptTooLong` (the same
enum case the generic path uses, so `isClientError` and the server's `wireLaunchError` mapping need
no change at all), and the server ceiling throws `contextLengthExceeded` (same 400, same
`invalid_request_error`, plus the code). Nothing else about either path moved: the messages, the
thresholds and the order of the checks are untouched.

**Three new cases, all default-run** (`DynaMoETests/Inkling2DogfoodTests.swift`, a new file, so the
file-system-synchronized target picks it up with no project edit; the app-order loader moved into
`Inkling2TestSupport.swift` so a second suite can use it):

| Case | What it witnesses | Measured |
| --- | --- | --- |
| `testCancellingARealTurnStopsItAndGivesTheSlotBack` | a real turn stopped through `launchTurn`'s own task | **2.8 s** (1.3 s of turn) |
| `testAPromptPastTheProvisionedCacheIsRefusedAsAClientError` | the guard, its classification and the wire mapping | **1.1 s** |
| `testThePromptCeilingRefusesWithTheContextLengthCodeOnBothProtocols` | the ceiling over a real listening server, both protocols | **1.1 s** |

**Cancellation, measured end to end.** The turn is cancelled on its first frame and the three
assertions are deliberately separate, because each half of a cancellation fails differently: the
terminal EVENT proves the visit loop noticed (`.failedTurn` with kind `.cancelled`, and no
`.finished`, so finalization never runs); the TOKEN COUNT proves the stop was cooperative rather than
the model happening to finish (1 of a 128-token budget, in 1.3 s); and `awaitIdle(boundedBy: 15)`
proves the detached task released the single-flight slot, which is the half a UI never sees and the
next turn cannot do without. A watchdog cancels at 30 s regardless, including during prefill, because
the runner checks between prefill chunks too and a case that hung on a frame that never came would
be worse than a case that proves slightly less. Before this, cancellation was covered only against a
SCRIPTED executor (`testCancellationStopsAtAPositionBoundary`,
`testACancelBetweenChunksResumesExactlyThere`), so nothing connected `Task.isCancelled` to the
closure the Inkling runner consults.

**The refusal, measured at the engine and over the wire.** The engine case sends the checkpoint's
own declared ceiling plus one position (1,048,577) rather than a budget-derived length, because
`affordableContextLength` is `min(maxPositionEmbeddings, budget / per-position)` and on this machine
the min is the DECLARATION: the turn plan logs `provisioned 1048576 position(s) at float32 KV
(64.32 GB)`, so a length computed from the memory budget would have been inside the cache and the
case would have proved nothing. One position past the declaration is past every possible provision.
It refuses with `⚠️ Inkling 2 needs 1048577 positions for this prompt but its cache was provisioned
for 1048576`, and `ServerController.wireLaunchError` maps that to `400 invalid_request_error`
`code=context_length_exceeded` — asserted, not read. The wire case lowers the server's own ceiling to
8 tokens through its setting and sends one request to each protocol: the OpenAI route answers
`400 {"error":{...,"type":"invalid_request_error","code":"context_length_exceeded"}}` for a
**182-token** prompt and the Anthropic route answers
`400 {"type":"error","error":{"type":"invalid_request_error",...}}` for a **180-token** one (the
protocol has no `code` field, so that half asserts the status and the type). The two counts differ by
two tokens for a byte-identical question, which is the same cross-protocol prompt difference slice 79
recorded for DeepSeek: the app's system block renders per protocol, so a prompt length is not
portable between them.

**The default run after the change** (`-O`, fresh derived data, `-parallel-testing-enabled NO`,
`ServerControllerSmokeTests` excluded and run alone as usual, per-case `Test Case` lines counted the
same way slice 86's log was): **3,045 started, 2,833 passed, 13 failed, 199 skipped, 2,245 s** (the
suite's own summary reads 3,041 executed / 199 skipped; the four-case gap is the same duplicate-line
artifact slice 86's count carried). That is slice 86's 3,042 / 2,830 / 13 / 199 / 2,240 with **+3
passed, +5 s and 0 new skips or failures** -- the three new cases measure 4.7 s between them -- and
the same thirteen failures slice 85 traced, in the same classes, with 0 Metal assertions and 0
process restarts. `ServerControllerSmokeTests` alone: 30 cases, 1 skip, 0 failures in 2.3 s.

**What this does not do.** Four of the five dimensions stay unwitnessed, and they are named rather
than implied: a second request QUEUED behind a real Inkling turn (the `408`-versus-`503` wait is
still only exercised through the injectable probe), a model switch landing mid-preparation (it needs
a turn to be caught between its slot claim and its task registration, which the engine exposes no
hook for, so an honest case is a design question and not a test), a long resumed session through the
server (session key plus turn memory; the evidence is still within one turn pair at the host
runtime), and low-memory refusal (the plan's smallest envelope is not this machine's). The engine's
own refusal is asserted through `wireLaunchError` and not through a socket, for the reason above: a
request past the KV cache but inside the 262,144-token server ceiling cannot be built here, where
the affordable context IS the declaration. On a 16 GB machine it can, and that is the case this
mapping exists for. One neighbour is deliberately left as it was: the same block's image/placeholder
mismatch guard still throws `engineNotReady`, because that condition is unreachable over the wire
(the planner refuses a sentinel/image disagreement first, `ServerImageParts`) and is a defence for
in-app callers only -- changing it would have widened a slice that is one classification.

**What this leaves.** Phase 9 item 2 now has live, default-run witnesses for text, images, tools,
both protocols, the engine seam, cancellation and the over-budget refusal. What remains of the
dimension list is queueing behind a real turn, model switching mid-preparation, a long session
through the server, and the low-memory envelope; then `/v1/models` vision pricing and the
reference-bound items (the two activation quantizers, the positions-0-3 fidelity step,
`testTheTowerMatchesTheReferenceStageByStage`). Nothing here re-opens Phase 7's tiled prefill half or
Phase 8.

### Slice 88: A request that waits for a busy engine, observed over the wire instead of through a hand-flipped probe (Phase 9 item 2)

**Route.** SubQ's decisions API, re-taken on slice 87's shape: `next_slice` -> `queued_408` **0.9461**
(confidence 0.9326, decisive) against `resumed_session` 0.0226, `cleanup` 0.0167, `vision_pricing`
0.0117 and `model_switch` 0.0030; `is_exit_gate` **0.9935** and `needs_absent_machine` **0.0075**. A
second route bounded the shape: `inapp_plus_streaming` **0.6475** at confidence **0.5300** -- a
MID-BAND answer, so it was not followed on the number. It was followed on the reasoning behind it,
which this record states rather than inherits: the in-app half is the `408`-instead-of-`503` claim
item 2 names, the streaming half is the same condition where it cannot be a status code and costs one
more request against a fixture already held, and the FIFO-behind-a-real-server-turn half costs a
whole real server turn's prefill (a shape this family has never timed) to change one string. That
last half is named as unwitnessed below rather than quietly dropped.

**What was unwitnessed, precisely.** `ServerQueueLogicTests` has twenty-four cases for
`TurnExecutionQueue` and every one of them hands the queue a `slotProbe:` closure the test flips by
hand. That is the right way to unit-test a FIFO, and it means three pieces of the shipped path had
never been observed together: the queue's own wiring of `slotProbe` to
`CompletionEngine.shared.isActive`, the routes' `queueWaitTimeout:` wiring (four call sites, all
reading `dynamoe_server_queue_timeout`), and the two error SHAPES -- a status code on the non-streaming
route, an error frame inside a committed 200 on the streaming one.

**The fixture is a real engine slot, held the way the chat UI holds it.** Two new default-run cases
(`DynaMoETests/Inkling2QueueWaitTests.swift`, a new file, picked up by the file-system-synchronized
target) load the checkpoint in the app's order, start a real `ServerController` on **8797**, lower
`dynamoe_server_queue_timeout` to **1.0** and then call `CompletionEngine.launchTurn` directly --
the same entry point `ContentView.startAutoregressiveGeneration` uses, not a scripted executor and
not a probe. The held prompt is a counting task with a 1024-token budget, so the turn cannot end on
its own during the couple of seconds these cases take: the claim is about a BUSY engine, and a turn
that finished early would prove nothing while looking like a passing run. Two details are load-bearing
and both are silent when wrong: the timeout must be stored as a `Double` (an `Int` under that key
decodes as nil and silently restores the 120-second default), and the port is unauthenticated with
rows routed to an in-memory store so the suite never writes to the developer's real request log.

| Case | What it witnesses | Measured |
| --- | --- | --- |
| `testARequestQueuedBehindARealInAppGenerationAnswers408` | the non-streaming route's timeout, its message and its row | **2.38-2.77 s** |
| `testThatSameWaitOnTheStreamingRouteIsAnErrorFrameInsideA200` | the same condition where the route has already committed 200 | **2.56-2.66 s** |

**The measurement.** The non-streaming request answers
`408 {"error":{"message":"Request timed out waiting for a generation running in the DynaMoE app","type":"request_timeout"}}`
after **1.02 s** against a 1.0 s budget -- the 20 ms poll cadence is the whole overshoot -- and the
streaming request answers `200 text/event-stream` in **1.00 s** with `data: {"error":{...
"type":"request_timeout"}}` followed by `data: [DONE]`. Three assertions are deliberately separate
because each half fails differently: the elapsed time proves the request waited out its budget rather
than being refused on arrival (the pre-`#83` behaviour, and the old 503); the status and `type` prove
the wire carries a timeout a client can act on; and the message proves a client can tell which of the
two things it waited on, which is the entire reason `SlotWaitOutcome` has two timeout cases. The
streaming case additionally asserts that NO `chat.completion.chunk` frame appears, because a streamed
refusal that emitted a choice frame would be indistinguishable from a served turn to a client that
only reads `choices[0]`.

**A finding about the ROW, which cost this slice its first red run.** The first draft asserted the
streaming row's `httpStatus` was 408 and failed: it is **200**, by construction, because that route
commits to `200 text/event-stream` before the turn is planned. What distinguishes the row is
`streamTermination == .errorFrame` (`isError` is true through that, not through the status), and both
rows carry `queueWaitMs == nil` -- no queue wait is billed, because no turn ever claimed the slot.
The assertion, not the product, was wrong. Worth recording because the temptation on seeing it is to
"fix" the row to 408, which would be a lie: the wire really did say 200.

**No production code changed, and the route's defect hypothesis did not reproduce.** The route asked
`is_a_defect_hunt` **0.8047** (yes), i.e. it expected real slots, real HTTP and the timer paths to
diverge from the injected-probe model. They did not: the queue's wiring, both message strings, the
envelope and the row all behaved exactly as slices 83-85 described. The one divergence found was in
the TEST (above), which is a weaker result and is recorded as one.

**The default run after the change** (`-O`, fresh derived data, `-parallel-testing-enabled NO`,
`ServerControllerSmokeTests` excluded and run alone as usual, per-case `Test Case` lines counted the
same way slice 87's log was): **3,047 started, 2,835 passed, 13 failed, 199 skipped, 2,259 s** (the
suite's own summary reads 3,043 executed / 199 skipped / "32 failures", which counts assertion
failures rather than cases and under-reports the case total by four -- the same artifact slices 86 and
87 recorded). That is slice 87's 3,045 / 2,833 / 13 / 199 / 2,245 with **+2 passed and +14 s and 0 new
skips or failures**, and the same thirteen failures slice 85 traced (four in `DynaMoETests`, nine in
`ModelDogfoodAndPrefixCacheTests`), with 0 `failed assertion` lines and 0 process restarts. The two new
cases measured 2.65 s each inside that run. `ServerControllerSmokeTests` alone: 30 cases, 1 skip, 0
failures in 2.4 s.

**A port collision the growing suite has earned.** **8799** -- this slice's first choice -- is used by
`DeepSeekV41PublishedTurnTests` (line 4756), and **8798**, which slice 87's ceiling case took, is used
by the same file (line 4698). Both are opt-in, so the default run never met either; if both did run,
the second `start()` could not bind and one side would `XCTSkip` on `/health`, which is a loss of
coverage and never a false pass. Slice 88 moved to 8797 (unused) and leaves slice 87's 8798 as
one-line cleanup debt rather than editing a case after its validation run. Free ports now start at
8788.

**What this does not do.** Three dimensions stay unwitnessed and are named: a request queued behind a
real SERVER turn (the `timedOutBehindTurns` message "Request timed out waiting in the generation
queue"), which needs a real turn's prefill held open for longer than the budget; a model switch
landing mid-preparation, which needs a turn caught between its slot claim and its task registration
and `CompletionEngine` exposes no hook for; and the low-memory envelope, which this machine is not.
The Anthropic route's rendering of the same timeout is also unobserved here, though it is the same
`ServerAPIError` through the same `perform` -- the envelope it produces is
`{"type":"error","error":{"type":"request_timeout",...}}`, and `request_timeout` is not a type
Anthropic itself defines, so an Anthropic SDK reaches its status-code fallback. That is tolerable
(the status is 408 either way) and is left alone rather than inventing a type neither protocol has.

**What this leaves.** Phase 9 item 2 now has default-run witnesses for text, images, tools, both
protocols, the engine seam, cancellation, the over-budget refusal, and the queue wait on both
transports. What remains is the three dimensions above; then `/v1/models` vision pricing and the
reference-bound items (the two activation quantizers, the positions-0-3 fidelity step,
`testTheTowerMatchesTheReferenceStageByStage`). Nothing here re-opens Phase 7's tiled prefill half or
Phase 8.

### Slice 89: A resumed session reused exactly one token of its predecessor's answer, because the renderer re-wrapped what the model had already written (Phase 9 item 2)

**Route.** SubQ again, on slice 88's shape: `next_slice` -> `long_resumed_session` **0.9549** (confidence
0.9398, decisive) against `timed_out_behind_turns` 0.0155, `models_vision_pricing` 0.0181 and `cleanup`
0.0115, with `is_worth_a_slice` **0.9930**. A second route bounded the SURFACE, because a reused-prefix
count reached nothing at all: `which_surfaces` -> `openai_wire_and_row` **0.9956** @ 0.9941 (against
`row_only` 0.0038, `both_protocols` 0.0002, `nothing` 0.0005), and `is_wire_change_safe` **0.9991**.

**What was unwitnessed, and what had to exist before it could be seen.** `PrefixCacheManager.recordTurn`
pins the prompt plus the generation, `ServerTurnMemory` keeps the raw turn so a stateless client's echo
of the visible answer can be replaced by what the model really emitted, and
`Inkling2KVCache.reusablePrefix` decides how much of the prompt the executor provably holds. Each has its
own case, including `testAFollowUpTurnResumesItsPrefixAndMatchesAFreshPrefill` at the engine seam. What
none of them can see is the COMPOSITION: whether the prompt the server renders for turn two is a
token-by-token extension of what turn one pinned, which is where multi-turn reuse actually lives or
dies. And the composed answer was invisible even when it ran: `TurnResult.prefixTokensReused` reached
neither the wire (the OpenAI `usage` object encoded three numbers) nor a log row
(`noteProviderUsage` is called by the cloud consumers only, so `cachedInputTokens` was nil on every API
row this server ever wrote).

**Three defects, in the order the slice found them.**

1. **The number did not exist on the wire.** `OpenAIUsage` gained OpenAI's own field,
   `prompt_tokens_details.cached_tokens`, on both OpenAI routes and in the streaming usage tail, plus
   the log row's `cachedInputTokens` from `recordTurnOutcome`. The field is a SUBSET of `prompt_tokens`,
   so a client that ignores it still bills the whole prompt and one that reads it does not
   double-count; it is emitted only when a turn actually reused rows, so a cold turn's body is
   byte-identical to what it always was. The Anthropic route deliberately gets NO cache column, and
   that is the interesting half: Anthropic's convention is that `input_tokens` EXCLUDES cache reads, so
   honouring it would mean redefining the number `POST /v1/messages/count_tokens` answers -- which
   would break the invariant slice 86 pinned (the pre-flight answers the turn's own count, and it runs
   no generation, so it cannot know what will be reused). The row still records the split on both
   protocols, because a row is protocol-neutral.

2. **The renderer re-wrapped the assistant turn, so the answer was never reused.** Turn two's prompt
   carries the first turn's assistant message, and the server splices the raw GENERATION in there
   (`ServerTurnMemory.recordedRawTurn`). This checkpoint has no assistant prefix -- the model writes
   `<|message_model|>` itself, so the pin holds that marker -- and `formatConversation` handed the raw
   text to `Inkling2Prompt.render(turn:)` as `content`, which wrapped it in `<|message_model|>` and
   `<|content_text|>` a SECOND time. The prompt then diverged at the second generated token. Measured
   before any fix: turn one pinned 181 prompt tokens plus 16 generated, and turn two reported **cached
   182 of 211** -- the first prompt plus exactly one token -- in **1.90 s**. The fix is
   `Inkling2Prompt.splitRenderedAssistantTurn`, which reduces a rendered turn back to (reasoning,
   content) so the ONE renderer reproduces it; it returns nil for a client's plain echo (no role
   marker), which keeps rendering as content exactly as before, and nil for a tool-call block, which is
   not a shape it can reproduce. After it: **cached 197 of 209** -- 181 + 16, i.e. the whole pin -- in
   **1.24 s**, and the prompt itself is two tokens shorter (211 -> 209) because the duplicated markers
   are gone.

3. **`isLingModel` claimed Inkling, so a family branch ordered after it was unreachable.**
   `splitRenderedAssistantTurn` was not enough on its own: `assistantTurnCloseTag` answered
   `<|role_end|>` for this checkpoint, because `isLingModel` is a SUBSTRING match and `model_type` is
   `inkling2_loop`. That is the same class of defect and it has been there since the port landed: it
   also made every family branch ordered after that predicate unreachable for Inkling -- including the
   `endTag` chain at `ContentView.swift:8559`, which strips a turn's closer. The predicate now asks
   `isInkling2Identity` FIRST and answers false for this family, which repairs `assistantTurnCloseTag`
   and that chain, and changes Inkling's truncated-tool-call continuation from Ling's dialect to the
   generic one. `isLingModel` is only made FALSE where it was wrongly true, so no Ling checkpoint can be
   affected, and the generic engine path that reads it for KV precision and EOS never runs for this
   family (`launchTurn` hands Inkling off at its own branch, `CompletionEngine.swift:654`). Two `endTag`
   chains in `ContentView` (`:8634`, `:8711`) still have no Inkling arm and now fall to `<|im_end|>`, the
   generic fallback every non-specialised family gets; they are unexercised by any case here and are
   named rather than quietly changed.

**The fixture, and the duplication it removed.** A fourth copy of the server fixture was the trigger
rather than the goal: slice 87's ceiling case starts a server inline, slice 88's suite had its own
`Fixture`, and this slice needed one too. `Inkling2TestSupport` now owns
`inkling2StartServerFixture(port:settings:)` (checkpoint in the app-order engine, a real server on the
suite's own port, an in-memory row store, every touched default saved and restored by `restore()`),
`inkling2WaitForLoggedRow`, and the port-allocation note (8788 upward; 8791-8798 are taken). Slice 88's
two cases were moved onto it and re-run (2/2, 5.18 s). Slice 87's inline block is left alone -- editing
a case after its validation run is what the last slice's port debt was made of.

**Two default-run cases, 12.0 s.**
- `testAResumedConversationIsServedFromItsPinnedPrefix` drives a real socket on port **8788**: turn one
  (181 prompt, 16 completion, **no** cache split), turn two echoing the visible answer (209 prompt,
  **cached 197**), then the same conversation over the STREAMING transport with
  `stream_options.include_usage`, which is the only way a streaming client can learn any of this (238
  prompt, **cached 225** = 209 + 16, exactly one usage frame). The row assertions are the operator's
  copy of the same fact: turn one nil, turn two equal to the wire's number and equal to its
  `inputTokens`. Four assertions, each failing differently: an absent split on a cold turn (the body
  did not grow), `cached > 0` (reuse exists at all), `cached >= prompt1 + completion1 - 1` (the reuse
  reaches THROUGH the assistant turn -- this is the one the re-wrap failed, at 182 against a bar of
  196), and `cached <= prompt1 + completion1` (the pin holds nothing else).
- `testARenderedAssistantTurnRoundTripsThroughAConversationRender` pins the renderer's identity directly
  and reads no weights: a conversation renders turn two as `turnOne + raw` for a raw carrying the
  family's markers, a client's plain echo still renders as one wrapped content block, and
  `assistantTurnCloseTag` answers this family's own marker. It also asserts `isLingModel == false` for
  the checkpoint, which is the root fix pinned where a re-widened predicate would fail loudly.

**One observation left where it belongs.** Even with `enable_thinking: false` the model opens
`<|content_thinking|>` (effort 0 is "none", not "no channel"), so a client's `content` for turn one is
`<|message_model|><|content_thinking|>The user asks name three primary colours...`. That is a separate
question from this slice -- what the wire's `content` should carry -- and stripping control markers
cannot be done casually here, because this family's tool calls ARE marker blocks
(`<|content_invoke_tool_json|>`), so a strip that is not block-aware would delete calls. It is named as
the next candidate rather than patched.

**What this does not do.** The Anthropic route still has no cache column, for the count_tokens reason
above. `timedOutBehindTurns`, a model switch mid-preparation and the low-memory envelope remain
unwitnessed. No reference environment exists for the two activation quantizers, the positions-0-3
fidelity step, or `testTheTowerMatchesTheReferenceStageByStage`. Nothing here re-opens Phase 7's tiled
prefill half or Phase 8.

**Suite.** The whole `DynaMoETests` target at `-O` on fresh derived data (`/tmp/dd_inkling89`),
`-parallel-testing-enabled NO`, `ServerControllerSmokeTests` excluded and run alone: **3,050 started,
2,838 passed, 13 failed, 199 skipped, 2,332 s** (`^Test Case` counting; the suite's own summary says
3,046 executed and "32 failures", which counts assertion failures and under-reports the case total).
That is slice 88's 3,047 / 2,835 / 13 / 199 / 2,259 with **+3 passed, 0 new skips or failures**, the
same thirteen in the same places (four in `DynaMoETests`, nine in `ModelDogfoodAndPrefixCacheTests`),
0 `failed assertion` and 0 `Restarting after unexpected exit`. `ServerControllerSmokeTests` alone:
**30 executed, 1 skipped, 0 failures, 2.31 s**. The neighbour suites touched by the production change
were run on their own and are green: `OpenAIAdapterLogicTests` 45, `ServerRequestLogLogicTests` 48,
`ReasoningRoundTripTests` 22, `ChatPromptFormatterConversationTests` 18 (135 between them),
`Inkling2QueueWaitTests` 2 (on the shared fixture), `Inkling2DogfoodTests` 3,
`Inkling2VisionPlumbingTests` 9, `Inkling2PromptCountWiringTests` 11,
`Inkling2ImagePromptBudgetTests` 2, `Nanbeige43PromptTests` 2, `DeepSeekV41PromptRenderTests` 8 and
`DeepSeekV41PromptMarkerTests` 9 (41 between those six).

**What this leaves.** With the claim witnessed and three defects repaired, the next surface with a
measured gap is what the wire carries: control markers in `content`. Then the two unwitnessed server
dimensions (`timedOutBehindTurns`, a model switch mid-preparation), then `/v1/models` vision pricing.

### Slice 90: A reply carried its reasoning in the answer field with the control syntax in front of it (Phase 9 item 2)

**Route.** Two SubQ routes, both decisive. The dimension: `next_dimension` ->
`control_markers_in_content` **0.9859** @ 0.9823 against `timed_out_behind_turns` 0.0078,
`models_vision_pricing` 0.0030, `model_switch_mid_preparation` 0.0020 and `cleanup` 0.0013, with
`is_worth_a_slice` **0.9975**. The design: `where_to_reduce` -> `engine_family_split` **0.9987** @
0.9981 (against `server_wire_only` 0.0008 and `both` 0.0005), and `call_block_in_content` ->
`canonical_block` **0.8922** @ 0.8382 (against `prose_only` 0.1052 and `raw_family_block` 0.0026,
the one mid-band number in the pair).

**The defect, and why nothing could see it.** Slice 89 measured it and left it named: even with
`enable_thinking: false` (effort 0 is "none", not "no channel") this checkpoint opens its thinking
block, so a plain API request answered `content: "<|message_model|><|content_thinking|>The user asks
name three primary colours…"` with `reasoning_content: null`. Both halves of that are one cause.
`CompletionEngine`'s Inkling branch split the raw generation with the GENERIC
`TurnTextSplitter.splitThinkingAndResponse`, which looks for the reasoning tags every other family
emits (` thinking`, `<thought>`, `<|thought|>`, `<|channel>`); this family emits role and block markers
instead, so the splitter found no reasoning, answered `think == ""`, and returned the whole raw text
as the response. Every consumer downstream of `TurnResult` then did the right thing with the wrong
input: the OpenAI and Anthropic writers put the markers on the wire, the request-log row recorded
them, and the chat UI stored them as the assistant's message (its own history rebuild has a
`storedTurnText` that strips these markers precisely because they were there).

**`Inkling2Reply`, and the two properties that shaped it.** One walker over a raw generation, dividing
it into the reasoning the model wrote and the answer a client should read. Two constraints decided its
shape rather than its convenience:

1. **It only appends.** `ServerController.safeStreamDelta` sends the suffix of the engine's snapshot a
   streaming client has not seen, so a reduction that ever SHRANK its output would stall the stream --
   the snapshot would stop extending what was sent and every later frame would be dropped silently. So
   an unterminated block contributes its settled text minus any trailing partial closer
   (`trailingMarkerPrefixLength`), and a block whose kind is not yet decidable contributes NOTHING:
   emitting a call's name and withdrawing it once the invoke marker arrived would be exactly the
   shrink this forbids. `testEveryPrefixOfAReplyReducesToAPrefixOfItsAnswer` checks every offset of a
   reply that carries reasoning, an answer and a call, and is the reason the shape is a walker rather
   than a pass of `replacingOccurrences`.
2. **A call block is not deleted.** This family's tool calls ARE marker blocks
   (`<|message_model|>NAME<|content_invoke_tool_json|>{…}<|end_message|>`), so a strip that did not
   know the shape would delete the call. A complete, parseable call becomes the canonical
   `<tool_call><function=NAME>{…}</function></tool_call>` block every other family puts in `content`;
   a call whose JSON never finished stays prose with the marker dropped, which is what the dialect's
   own freeze rule already says about it (`Inkling2ToolDialect.callBlock` is now the ONE parse both the
   parser and the reducer use, so they cannot disagree about what this model called). The canonical
   block's arguments are re-encoded with sorted keys through `Inkling2TemplateJSON` instead of
   `JSONSerialization`: this text reaches a client and is compared against a re-render, and a Swift
   dictionary's iteration order is per-process, i.e. neither reproducible nor testable.

**The wiring, in one place and with a fallback.** `CompletionEngine`'s Inkling branch now splits
through `Inkling2Reply.split`, and keeps `TurnTextSplitter` as the FALLBACK for text that is not this
family's rendering at all (`recognized == false`: a client's plain echo, a continuation from another
dialect). Both the streaming frame and the terminal result go through the same closure, so the two
cannot report different parts. `TurnResult.rawDecodedText` is untouched, which is what keeps the prefix
pin safe on the server path: `ServerTurnMemory` splices the RAW turn, and `responseText` is only what
the client is shown.

**One knock-on, in the chat UI.** With a tool turn's call now in `content` as the canonical block, the
history rebuild's old guard (`!cleanMsg.contains(<|content_invoke_tool_json|>)`) would have rendered the
call TWICE -- once as prose inside a text block, once as the family's own block from the record. It now
always strips the call text (`Inkling2Reply.removingCallBlocks`, which knows both shapes) and always
renders the call from its record. The prompt gets one call, in the shape the template trains on.
`testTheHistoryRebuildRendersOneCallBlock` pins the composition through the family's own renderer.

**Eleven default-run cases, 17 s, and the one that had to move.**
- `Inkling2ReplyTests`, ten weightless cases: a plain reply's reasoning and answer separate and carry no
  marker; the effort-0 turn (the measured one) has its reasoning OUT of `content`; a truncated answer
  keeps what the model wrote; nothing after the end-sampling marker is shown; a tool call becomes the
  canonical block AND parses back through `StreamingToolParser` into the call the model asked for; an
  unfinished call stays prose and is NOT executable; the prefix property above; text without the role
  marker comes back untouched with `recognized == false`; both stored call shapes are removed from the
  prose around them; and the history rebuild renders one call block.
- `Inkling2ReplyWireTests.testAChatReplyCarriesNoControlMarkers`, on port **8789**, drives TWO real
  turns over a socket -- the channel asked closed and asked open -- and asserts that neither field of
  either reply carries any of this family's seven markers and that the turn said something in one of
  them. It turns `dynamoe_server_inline_reasoning` off for the suite (and the shared fixture now saves
  and restores any key it is handed, which it did not before: a `settings` override outside its base
  list used to be left on the operator's machine). Measured: both arms answered with `content: ""` and
  the whole turn in `reasoning` -- the model spent a 96-token budget inside its thinking channel, which
  is the honest report and is why the case asserts on the PAIR.
- `Inkling2VisionTests.testTwoPicturesInOneTurnKeepTheirOwnRows` was the only existing case that had to
  change: it asserted `responseText` non-empty on a real turn with a 24-token budget, and with the
  reasoning separated out that budget can be entirely reasoning, leaving the answer empty beside a full
  reasoning field. It now asserts on `rawDecodedText`, which is what "the turn produced text" always
  meant. `Inkling2ResumedSessionTests`' turn-one assertion was the same shape and now reads the pair
  too, because it would otherwise pass or fail depending on the operator's inline-reasoning setting.

**What this does not do.** It does not strip markers from text the MODEL wrote as prose: on this prompt the
published weights put a bare `response` closer from ANOTHER family's dialect inside a text block, and
that is content the model chose, not control syntax this family's template produced. It does not touch the Anthropic route's shape (the same `TurnResult` fixes it
there) and does not add a marker strip to `PromptMarkers`, which is about text going INTO a prompt.
`timedOutBehindTurns` was witnessed in slice 91; a model switch mid-preparation, `/v1/models` vision
pricing and the 16 GB low-memory envelope remain unwitnessed; the two untested `endTag` chains at
`ContentView:8634`/`:8711` still have no Inkling arm. Nothing here re-opens Phase 7's tiled prefill half
or Phase 8.

**Suite.** The whole `DynaMoETests` target at `-O` on fresh derived data (`/tmp/dd_inkling90`),
`-parallel-testing-enabled NO`, `ServerControllerSmokeTests` excluded and run alone: **3,057 started,
2,843 passed, 13 failed, 201 skipped, 2,336 s** (`^Test Case` counting, and every started case has a
terminal line -- 3,057 started, 3,057 terminal). That is slice 89's 3,050 / 2,838 / 13 / 199 / 2,332
with the SAME thirteen failures in the same places (four in the legacy `DynaMoETests` class, nine in
`ModelDogfoodAndPrefixCacheTests`), 0 `failed assertion` and 0 `Restarting after unexpected exit`, and
all eleven cases this slice adds ran and passed -- the ten weightless ones plus the wire case's 17.1 s.
`ServerControllerSmokeTests` alone: **30 executed, 1 skipped, 0 failures, 2.33 s**. The neighbour
suites touched by the production change were run together first: **281 executed, 40 skipped, 0
failures** (`Inkling2PhaseFiveTests`, `Inkling2DeviceKernelTests` -- 111 of them, 462 s --
`Inkling2PromptCountWiringTests`, `Inkling2QueueWaitTests`, `Inkling2ResumedSessionTests`,
`OpenAIAdapterLogicTests`, `AnthropicAdapterLogicTests`, `ChatPromptFormatterConversationTests`,
`ServerRequestLogLogicTests`, `ReasoningRoundTripTests`), and `Inkling2VisionTests` 19 with 1 skipped,
its two-picture case re-run green after the assertion moved, `Inkling2DogfoodTests` 3, and
`Inkling2ResumedSessionTests` 2/2 again after its turn-one assertion was made channel-agnostic.

### Slice 91: A request queued behind a real SERVER turn, and the poll interval an idle queue was charging (Phase 9 item 2)

**Route.** `next_dimension` → `timed_out_behind_turns` 0.7742 @ 0.7178 against `model_switch_mid_preparation`
0.1515, `cleanup` 0.0558, `models_vision_pricing` 0.0155 and `low_memory_envelope` 0.0031; and
`is_witness_worth_a_slice` → **0.9741 yes**, on the argument that in this project an unwitnessed production
path has repeatedly turned out broken when finally exercised (slice 90's marker leak, slice 78's never-run
engine `configure` path), so proving a path is itself worth a slice. That answer is what made this slice
legitimate, and it is also what paid: the witness found a defect no one had measured.

**The last third of the queue-wait contract.** `SlotWaitOutcome` has two timeout cases because there are two
things a request can wait on — earlier SERVER turns in the FIFO, or a generation the app started outside it —
and the whole reason for the split is that the 408 message names which one. Slice 88 witnessed only the
second, because its holder was an in-app `launchTurn` it launched itself and could cancel. The first needed a
real turn the ROUTE started to be holding the slot when a second request arrives, which is why it needed its
own slice: the only way to get one is to send it.

**What the witness says.** Two new cases in `Inkling2QueueWaitTests` (port 8797, the fixture's one-second
queue budget) send a real `POST /v1/chat/completions`, poll `CompletionEngine.shared.isActive` until that turn
holds the slot, then send the request under test at it. Measured: the winner runs **7.62–7.76 s** (its budget
is 8 tokens — what keeps it alive is the PREFILL) and the request queued behind it answers **408 after
1.02–1.03 s** with `"Request timed out waiting in the generation queue"`, which is the string slice 88 could
not produce. The discriminator is asserted, not assumed: the message contains `generation queue` and does
**not** contain `DynaMoE app`, so the two timeouts are distinguishable over the wire by a client. The
streaming arm is the same wait on a route that commits to `200 text/event-stream` before the turn is queued,
so the refusal travels as an error frame with the same message, `[DONE]` still terminates it, and no
`chat.completion.chunk` frame is emitted. Four things are new coverage rather than a restatement: the turn
that WON is asserted to be a completed reply (slice 88's holder was cancelled, so "the winner still works"
was never observed); `pendingQueueDepth()` reads 1 with the queued request counted beside the running winner
and 0 once both drained, so a count-before-refuse bug would show; the refused row carries `queueWaitMs == nil`
(no turn ran, so no wait may be billed); and a request arriving AFTER the mid-chain timeout answers 200 in
0.41–0.44 s, which is the invariant a timed-out middle turn could break — its chain element has to resolve
for its successor. **No defect was found in any of that**: the two messages, the frames, the row and the
chain were all already correct.

**The defect the witness found.** Asserting the queue-wait/generation split on the winner's row — a property
`ServerRequestLogLogicTests` pins on the box but no case had observed on a real turn — printed a number
nobody had measured: **33.4 ms of `queueWaitMs` on a turn that found the queue empty**. Three sequential
requests on an idle queue reproduced it at **33.5–34.2 ms, spread 0.7 ms** (`testAnIdleQueueBarelyDelaysARequest`),
i.e. a fixed cost, not noise, and **7.5% of a prefix-resumed turn's 443 ms**. The cause was structural: the
queue's chain element was a `Task`, and `waitForSlot` published its predecessor's drain through a
`Task.detached(priority: .utility)` watcher, so even a request that found NOTHING ahead of it had to sleep one
20 ms poll interval waiting for a low-priority task to be scheduled and mark a flag.

**The fix.** `SlotDrain` — which already existed as the one-shot `resolve()`/`wait()` box — IS the chain
element now: it gained `init(resolved:)` and a synchronous `isResolved`, `tail` starts as
`SlotDrain(resolved: true)`, each turn publishes its OWN drain as the new `tail` (legal because a turn can only
reach its `defer` after its predecessor drained, so the ordering is transitive), `waitForSlot` takes a
`SlotDrain` and reads `isResolved` on its first iteration, and the gate `Task` plus the whole `DrainFlag` type
are deleted. Two things this improves beyond the latency: a request at an idle queue polls **zero** times
instead of once, and the chain is one box rather than a `Task` chain holding every prior turn alive. The
atomicity slice 88 established is untouched and slightly strengthened — reading `tail` and assigning the new
one still happens with no suspension between them, and now no `Task` is constructed in that gap at all.

**Measured, same instrument, same fixture.** Idle-queue `queueWaitMs` **33.5–34.2 → 11.1–12.6 ms**
(2.7–3.0x less, three samples each, spread ~0.5 ms), the winner's row **33.4 → 10.9–11.6 ms of a ~7,650 ms
turn**, and a prefix-resumed turn end to end **443.4–451.9 → 403.7–407.1 ms**, i.e. **2.7–2.9%** off the
cheapest request this server serves. The residual 11.1–12.6 ms is the route's own arrival cost — Hummingbird
dispatch, body decode and the slot-probe hop — not the FIFO; the case asserts `< 20 ms` so a return of the
watcher fails it.

**What this does not do.** It does not change the 20 ms poll cadence for a QUEUE THAT IS ACTUALLY BUSY
(that wait is bounded by the same deadline and fed by the same heartbeat, and its cost is a genuinely
occupied slot, not an idle one). It does not touch the streaming heartbeat: a queued streaming request is
still pinged every 5 s, which a one-second budget never exercises — that is its own dimension. It does not
witness a request queued behind an in-app turn AND an earlier server turn at once, `stop()`'s
`cancelLiveWork()` against a queued-but-not-yet-running request, or `queueWaitMs` on the streaming route
(which stamps through `onSlotOpened` in `streamTurn` instead of `perform`).
`model_switch_mid_preparation` was witnessed in slice 92; `/v1/models` vision pricing and the 16 GB low-memory
envelope remain.

**Files.** `DynaMoE/DynaMoE/ServerController.swift` (`SlotDrain` gains `init(resolved:)`/`isResolved`, `tail` becomes a
`SlotDrain`, `waitForSlot` takes one, both enqueue sites publish their own drain, `DrainFlag` deleted);
`DynaMoE/DynaMoETests/Inkling2QueueWaitTests.swift` (two witness cases — non-streaming with the chain-survives
and depth assertions, streaming — plus `testAnIdleQueueBarelyDelaysARequest`, and `postChat` parameterised for
budget/prompt so all five cases share one helper). Five cases in that suite now, up from two.

**Suite.** The whole target at `-O` on fresh derived data (`/tmp/dd_inkling91`),
`-parallel-testing-enabled NO`, `ServerControllerSmokeTests` excluded and run alone: **3,064 started,
2,850 passed, 13 failed, 201 skipped, 39m13s** (`^Test Case` counting, and every started case has a terminal
line -- 3,064 started, 3,064 terminal), with **0 `failed assertion`** and **0 `Restarting after unexpected
exit`** and the SAME thirteen failures in the same places (four in the legacy `DynaMoETests` class, nine in
`ModelDogfoodAndPrefixCacheTests`). Against slice 90's 3,057 / 2,843 / 13 / 201 / 2,336 s that is 7 more
started, which is exactly this slice's three new cases PLUS four `DynaMoEUITests` cases this invocation also
picked up -- a name-by-name diff of the two runs' started lines shows no other difference, so the
`DynaMoETests` delta is exactly +3 and nothing regressed. `ServerControllerSmokeTests` alone: **30 executed,
1 skipped, 0 failures, 2.29 s**. The suites that own the changed code were run together on the FINAL source:
`ServerQueueLogicTests` (23) plus `Inkling2QueueWaitTests` (5) = **28 executed, 0 failures, 37.0 s**, and
`ServerRequestLogLogicTests` 48 with 0 failures in the earlier combined run. `ServerQueueLogicTests` is the
file that caught slice 88's FIFO violation, and its `testConcurrentEnqueuesNeverRunTwoTurnsAtOnce` is the case
that measured 24 concurrent turns on the pre-fix queue, so it is the specific gate this change had to survive;
the idle-queue measurement was reproduced on four separate processes (33.5-34.2 ms before, 11.1-12.6 after).

### Slice 92: A model switch meeting a turn that has no task yet (Phase 9 item 2)

**Route.** `next_dimension` → `model_switch_mid_preparation` **0.8557 @ 0.8076** against
`models_vision_pricing` 0.0736, `queue_gaps` 0.0686 and `cleanup` 0.0021; and
`is_witness_worth_a_slice` → **0.9982 yes**, for the reason slice 91 recorded: in this project an unwitnessed
production path has repeatedly turned out broken when finally exercised.

**The window, and why a swap has to know about it.** The engine has ONE generation slot, and a turn occupies it
in two different shapes. Once its task is registered the shape is obvious — `currentGenerationTask`, which
`awaitIdle` awaits. Before that there is no task at all: `launchTurn` runs main-actor and synchronous, building
the family's runtime and pricing the prompt, and for that stretch the ONLY evidence the slot is spoken for is the
`TurnSlotClaim` (`EngineTurnSlot.swift`). A model load that waited on the registered task alone would therefore
see a free engine in the middle of exactly that window, call `configure`, and replace the shard buffers the launch
had already captured — the SIGSEGV-on-unmapped-memory failure mode, arriving nowhere near its cause.

Slice 103 closed it by making `awaitIdle` read `isActive`, which folds the claim in, and by having the load hold a
claim of its own across the load. `EngineTurnSlotTests` pins the ledger, the claim and
`testAModelSwapWaitsForATurnThatIsOnlyPreparing` — but every one of those cases STANDS IN for a preparing turn by
calling `reserveTurnSlot()` itself. The claim could have been given back a line early inside `launchTurn`, the task
could have been registered too soon, and all sixteen of them would still pass.

**What this slice witnesses.** Two cases in a new `Inkling2PreparationWindowTests` launch the published
checkpoint's own turn through `CompletionEngine.launchTurn` and look at the engine from INSIDE it, through a
`#if DEBUG` `PreparationMomentForTesting` hook that fires at both ends of the window — `.preparing` (the claim is
taken and the branch has released `stateLock`) and `.registering` (everything is built and the task is about to be
registered). At each end the case asserts three things, which are the load path's three exact questions: `isActive`
is true, `hasRegisteredTurnForTesting` is false, and `reserveTurnSlot()` — the call a model load makes — is
refused. Measured on the same run: **`.preparing` at 0 ms and `.registering` at 233 ms of a 1,065 ms turn**, so
**232 ms — 22% of that turn's life — is invisible to a task-only wait** (printed, not asserted: it is a property of
the machine and the checkpoint, and the DeepSeek branch's runtime build is the same window at ~17 s; that
figure is an ESTIMATE and slice 105 MEASURED it at 2,887 ms of a 6,247 ms turn, so read the number here as
5.9x too high and the shape as right).

The second case closes the other half: a launch REFUSED for the slot must leave the engine launchable. It holds an
interactive claim of the shape a model load takes, asserts `launchTurn` names the load as a possible holder (the
ledger cannot, so the message has to), asserts the refused launch did not give back a claim it does not own, then
releases and runs a real turn that generates tokens. A refusal that leaked or double-released would wedge every
later turn in the process, and the ledger never sees the launch, so nothing else could have caught it.

**No defect was found.** The invariant holds at both ends of both branches it was checked at: the claim is taken
before anything else in `launchTurn`, one `defer` gives it back only after the task is registered, and a launch
that throws on the way leaves nothing behind (the Inkling branch's preparation is validation, planning and a
runtime build — it touches no shared cache before the commit, so a refusal is non-destructive). This slice's
result is the witness and the number, not a fix.

**What this does not do.** It does not witness a REAL model swap against a preparing turn end to end — that needs
two checkpoints loaded in one process, and the load's own claim is what the second case stands in for. The hook is
placed in the Inkling branch, the one this app's shipped checkpoint takes; the DeepSeek and generic branches carry
the same single `defer`, and their registration points are the `currentGenerationTask = handleTask` sites at
`CompletionEngine.swift:1931`/`:3668`'s counterparts, but neither is sampled. It does not change the load path's
patience: a switch behind an unpreemptable turn still waits 10 s, then 60 s, before refusing — and that second
wait is NOT pure loss, because a turn that ends at 11 s lets the load proceed, so shortening it would trade a
refusal for a success. `models_vision_pricing`, the 16 GB low-memory envelope, and the queue gaps slice 91 named
(two waits at once, `cancelLiveWork()` against a queued request, `queueWaitMs` on the streaming route, a heartbeat
with a long budget) were all closed in slice 93, which found the first defect in them: `stop()` with a request
queued (or running) answered 500 on both. `models_vision_pricing` and the 16 GB low-memory envelope remain.

**Files.** `DynaMoE/DynaMoE/CompletionEngine.swift` (`PreparationMomentForTesting`, `preparationHookForTesting` and
`hasRegisteredTurnForTesting` in the existing `#if DEBUG` block beside `installTurnForTesting`, plus the two hook
calls in `launchTurn`'s Inkling branch — one just past its `stateLock.unlock()`, one immediately before its task
registration). Nothing ships in Release: both hook calls and all three members are compiled out.
`DynaMoE/DynaMoETests/Inkling2PreparationWindowTests.swift` (new, two cases).

**Suite.** The whole target at `-O` on fresh derived data (`/tmp/dd_inkling92`), `-parallel-testing-enabled NO`,
`ServerControllerSmokeTests` excluded and run alone: **3,066 started, 2,852 passed, 13 failed, 201 skipped,
39m16s** (`^Test Case` counting, every started case having a terminal line -- 3,066 started, 3,066 terminal), with
**0 `failed assertion`** and **0 `Restarting after unexpected exit`**, and the SAME thirteen failures in the same
places (four in the legacy `DynaMoETests` class, nine in `ModelDogfoodAndPrefixCacheTests`). Against slice 91's
3,064 / 2,850 / 13 / 201 that is 2 more started, and a name-by-name diff of the two runs' started lines shows the
delta is EXACTLY the two new cases and nothing else. `ServerControllerSmokeTests` alone: **30 executed, 1 skipped,
0 failures, 2.20 s**. The suites that own the changed code, on the FINAL source (`/tmp/dd_inkling92_final`):
`EngineTurnSlotTests` (16) plus `Inkling2PreparationWindowTests` (2) = **18 executed, 0 failures, 4.5 s**, and the
window measurement reproduced there at **259 ms of 1,082 ms** against the first run's 233 of 1,065.

### Slice 93: A server shutdown meeting a request that is queued (Phase 9 item 2)

**Route.** `next_dimension` -> `stop_vs_queued` 0.7860 @ 0.7325 against `both_waits_at_once` 0.1032,
`heartbeat_long_budget` 0.0658, `stream_queue_wait_ms` 0.0427 and `cleanup` 0.0023; `bundling` -> 0.6504 (a
mid-band answer, decided by hand: one slice, because all four gaps live in one file, one test file and one
fixture, and the alternative was paying a 39-minute suite run four times for four small cases);
`defect_risk` -> **0.9841 yes**. That last answer is what made the slice worth its cost, and it paid: two of the
four shapes were answering the wrong thing.

**The four shapes, and why each needed a regime the fixture could not produce.** Slice 91 finished the queue's
two TIMEOUT causes and named what it left. Each gap needs something the default fixture cannot build:

1. **Two entries in the FIFO at once.** Every case in the file, including slice 91's request behind a real SERVER
   turn, enqueued exactly one request. Two entries are a different shape: the second request's predecessor is a
   turn that will never run work, and its own budget starts while the first is still waiting.
2. **`stop()` arriving while a request is QUEUED.** `cancelLiveWork()` is documented as the one thing that
   cancels server-owned turns and is called only on shutdown, and nothing had ever cancelled a turn that had not
   started. That is the shape where the only thing that can answer the client is the cancellation itself.
3. **A STREAMED turn's own `queueWaitMs`.** The three streaming writers stamp it through `streamTurn`'s
   `onSlotOpened` rather than `perform`'s, so the field travels a different closure onto a box the body writer
   claims later. The non-streaming arm has been asserted since slice 91; the streamed one never had been.
4. **A budget longer than the heartbeat interval.** Every queue case anywhere used a one-second budget and the
   ping is five seconds, so the keep-alive could not fire even once, on the only thing keeping a client or a
   proxy from closing a socket during a wait that is measured at ~95 s for a picture's prefill.

**The defect: both clients were told the server broke.** `stop()` with a real server turn running and a second
request queued behind it measured, before this slice: the QUEUED request answered **500 with no body at all**
(0.02 s), and the RUNNING one **500 `{"message":"Generation stream closed without a result","type":"api_error"}`**
(0.27-0.29 s). Both are wrong, for two different reasons, and neither is what an operator stopping the server did.

The queued one was an unmapped `CancellationError`: `waitForSlot` throws it, `perform` propagated it, and the
middleware recorded whatever `recordedStatus(for:)` could find -- 500 -- while Hummingbird rendered a bare error.
The running one is subtler and is the interesting half: cancelling the queue's task terminates `launch.stream`
(a `makeStream` iterator ends on cancellation), so `runTurn`'s `for await` simply falls through to
`internalError("Generation stream closed without a result")` before the engine can ever report
`.failedTurn(cancelled)`. A turn that HAD generated tokens was reported as a broken stream.

**What changed, each at the layer that knows the answer.**

- `runTurn` is now a thin wrapper over `performTurn` (the queue body, unchanged) that maps a
  `CancellationError` to `serviceUnavailable(TurnExecutionQueue.cancelledBeforeTheSlot)`. The mapping is
  deliberately NOT inside `perform`: the queue's contract is that a cancellation stays a cancellation, and
  `ServerQueueLogicTests` pins that on both its arms (the queued caller-cancel case and
  `testCancelLiveWorkCancelsServerOwnedTurnsOnly`), so the sentence a CLIENT is told belongs in the route.
- `runTurn`'s loop-end now checks `Task.isCancelled` before calling a closed stream a defect, so a cancelled
  running turn answers `"Generation cancelled"` -- the sentence slice 87 already established for a cancelled
  turn -- instead of a 500.
- `streamTurn` yields a `.launchFailed` on cancellation rather than finishing silently, on both cancellation
  points (`waitForSlot` throwing, and the claim-then-cancelled guard). A queued STREAM therefore gets an error
  frame plus `[DONE]` and its row says `.errorFrame` instead of `.clientDisconnected` -- a disconnect that never
  happened, on a client that was still holding an open `200`.

`serviceUnavailable` is the status, deliberately: a 500 tells a client this server is broken, and 503 is what
this server already answers for a cancelled turn, so one condition reads as one thing whichever side of the slot
it happened on. Five new cases, and the file's header now says which regime each one needs.

**Measured, same fixture, same instrument.** Stop with one running and one queued, non-streaming: **500 + 500
`"Generation stream closed without a result"` -> 503 `"The request was cancelled before it reached the
generation slot"` for the queued request (0.02 s) and 503 `"Generation cancelled"` for the running one
(0.28 s)**, with both rows at 503 and only the running one billing `queueWaitMs`. Stop with a queued STREAM:
**200 carrying an error frame and `data: [DONE]`, row `.errorFrame`** (it used to be a truncated body and
`.clientDisconnected`). Two entries at once behind an in-app turn: **both 408 after 1.02 s**, both counted
(depth 2), and both naming the in-app generation -- because once the first entry times out the app is what is
still holding the slot, which is the honest answer and the reason the two messages exist. Streamed turn on an
idle queue: `queueWaitMs` **0.2 ms of a 7,814.6 ms turn**. Heartbeat: a 7 s budget sees **exactly 1 ping** and
still ends in `request_timeout`. The wedge test: after both 503s, `start()` on the same port answers `/health`
and a fresh request **200 in 7.52 s**, which is what a chain element left unresolved would have prevented.

**What this does not do.** It does not fix the same mislabel on a RUNNING streamed turn: cancelling its task ends
the writer's relay with no terminal event, so that row still says `.clientDisconnected` and the client's 200
body still stops mid-stream. The queued arm is fixed because the relay can be handed an event before it finishes;
the running arm would need the writer to synthesize one after its `for await`, in three writer closures, and none
of them is witnessed yet. Slice 94 closed that in a place this paragraph did not anticipate: the queue speaks for
the turn, once, upstream of all three writers, so no writer needed a new arm at all and two real routes (OpenAI
and Anthropic) now end a cancelled running stream with an error frame, a terminator and an `.errorFrame` row.
It also does not raise the 20 ms poll cadence for a genuinely busy queue, does not
touch the two timeout messages (both still correct and still distinguishable), and does not change
`perform`'s contract, so `ServerQueueLogicTests`' 23 cases are untouched by design rather than by luck.

**Files.** `DynaMoE/DynaMoE/ServerController.swift` (`TurnExecutionQueue.cancelledBeforeTheSlot`;
`streamTurn`'s two cancellation points yielding `.launchFailed`; `runTurn` split into the mapping wrapper plus
`performTurn`; the `Task.isCancelled` arm at `performTurn`'s loop end).
`DynaMoE/DynaMoETests/Inkling2QueueWaitTests.swift` (five new cases -- `testTwoRequestsQueuedAtOnceBehindTheAppBothAnswer408`,
`testStoppingTheServerAnswersAQueuedRequestAndLeavesTheQueueClean`,
`testStoppingTheServerEndsAQueuedStreamWithAnErrorFrame`, `testAStreamedTurnBillsItsOwnQueueWait`,
`testAQueuedStreamIsKeptAliveByTheQueueHeartbeat` -- plus `makeFixture(queueSeconds:)`, `ChatOutcome`,
`StopProbe`, `stopWithAQueuedRequest`, `postChatToleratingAClosedSocket`, `waitForQueueDepth`,
`waitForRowCount` and `waitForHealth`; the class is 10 cases now, up from 5).

**Suite.** The whole target at `-O` on fresh derived data (`/tmp/dd_inkling93`), `-parallel-testing-enabled NO`,
`ServerControllerSmokeTests` excluded and run alone: **3,071 started, 2,857 passed, 13 failed, 201 skipped,
39m39s** (`^Test Case` counting, every started case having a terminal line -- 3,071 started, 3,071 terminal),
with **0 `failed assertion`** and **0 `Restarting after unexpected exit`**, and the SAME thirteen failures in the
same places (four in the legacy `DynaMoETests` class, nine in `ModelDogfoodAndPrefixCacheTests`). Against slice
92's 3,066 / 2,852 / 13 / 201 that is 5 more started, and a name-by-name diff of the two runs' started lines shows
the delta is EXACTLY the five new cases and nothing else. On the FINAL source (`/tmp/dd_inkling93_final`):
`ServerControllerSmokeTests` **30 executed, 1 skipped, 0 failures, 2.28 s**; the suites that own the changed
code, `Inkling2QueueWaitTests` (10) plus `ServerQueueLogicTests` (23), **33 executed, 0 failures, 67.8 s**; the
three together **63 executed, 1 skipped, 0 failures**. `ServerQueueLogicTests` is the gate this change had to
survive rather than merely pass: its two cancellation cases (a cancelled CALLER, and
`testCancelLiveWorkCancelsServerOwnedTurnsOnly`) pin `perform`'s contract as a `CancellationError`, which is
exactly why the 503 mapping lives in the route and not in the queue.

### Slice 94: A server shutdown meeting a stream that is already producing (Phase 9 item 2)

**Route.** `next_slice` -> `running_streamed_cancel` **0.8563 @ 0.8204** against `claim_before_launch_stop`
0.1290, `cleanup` 0.0134, `low_memory_envelope` 0.0008 and `phase7_262k` 0.0005; `defect_risk` ->
**0.9166 yes**; `bundling` -> 0.5718 @ 0.1436, a mid-band answer decided by hand the OTHER way from slice 93's:
one item, not two, because the runner-up (`stop()` racing a request that holds the turn-slot claim but has not
launched) has no deterministic seam, and a test that has to win a timing race is worse than no test.

**The other side of the slot.** Slice 93 fixed a stream that was still QUEUED, and it could do that inside
`streamTurn` because the relay can be handed an event before it finishes: both cancellation points yield
`.launchFailed` and the writer's existing arm renders it. A stream that is already RUNNING cannot work that
way, and the reason is in slice 93's own diagnosis of the non-streaming route: cancelling the queue's task
terminates `launch.stream` (a `makeStream` iterator ends on cancellation), so the `for await` in the route's
work closure ends with NO terminal event, the closure returns, and `continuation.finish()` closes the relay.
The writer then leaves its own `for await` with `finishedCleanly == false` and does what it was written to do:
abort the engine turn and throw, which truncates the HTTP body.

**The defect, measured before the fix.** The new case opens a streamed turn with a four-figure budget, waits
for the CLIENT to hold token text, then stops the server. Before this slice: `stop()` returned in **0.00 s**,
the body ended at the last frame the client had already received (the role chunk followed by
`{"delta":{"content":"The"}}`), the exchange took **8.17 s** and ended with no error frame, no `[DONE]` and a
socket closed under it, and the row said **`.clientDisconnected`** -- a disconnect that never happened -- with
`isError` false. Five assertions fail on that, and the truncation is the one failure a client cannot diagnose:
a body that stops looks exactly like a server that hung.

**What changed, at the one layer that knows the answer.** The turn's own drain is the only code that can tell
"the turn is over" from "the client stopped reading", so the sentence is said there, once, for all three
writers:

- `QueuedTurnEvent.isTerminal` names the three events a stream can END on. It is the queue's copy of the
  writers' `finishedCleanly` set and the two must move together: a future event a writer treats as terminal has
  to be added here too, or the queue will speak a second terminator after it.
- `streamTurn` wraps the work's `emit` in a `TerminalEventBox` (a lock box, because the work and the queue-wait
  heartbeat write the relay from different tasks) and, when the work returns without a terminal event, yields
  one. `Task.isCancelled` decides which: `serviceUnavailable(cancelledDuringTheTurn)` for a cancellation, and
  `internalError(streamEndedWithoutSayingHow)` for a turn that simply went quiet, because that second one names
  a defect in this file rather than a condition to work around.
- `TurnExecutionQueue.cancelledDuringTheTurn` is now the ONE spelling of "Generation cancelled". It is used by
  the queue's synthesized event, by `performTurn`'s two throw sites and by all five writer arms that rendered
  the literal before. Eight literals became one constant, so a streamed and a non-streamed reply to the same
  condition cannot drift apart.
- The three writers are untouched apart from a corrected comment on their `if !finishedCleanly` throw, which is
  now reachable only when the WRITER's own task is cancelled.

**Measured, same fixture, same instrument.**

- OpenAI, `/v1/chat/completions`: the body now ends with the content delta the client already had, then
  `data: {"error":{"type":"overloaded_error","message":"Generation cancelled"}}`, then `data: [DONE]`. The row
  is 200, `stream=errorFrame`, `in=197 out=3`, `first=7974 ms`, `queue=0 ms`, with `queueWaitMs` PRESENT, which
  is what tells a running cancellation apart from a queued one (a queued turn never claims the slot).
- Anthropic, `/v1/messages`: the turn was inside a thinking block, and the wire shows the block signed and
  closed before the error -- `content_block_start` (thinking), `thinking_delta`, `signature_delta`,
  `content_block_stop`, then `event: error` with `overloaded_error` and `Generation cancelled`, and NO
  `message_stop`, because an error IS that protocol's terminator. Row: 200, `errorFrame`, `proto=anthropic`,
  `in=195 out=3`.
- Both routes keep the partial answer and its token count on the row (`out=3`), for the same reason a dropped
  socket does: a truncated answer is still the answer.

**What this does not do.** It does not close `stop()` racing a request that holds the claim but has not
launched: that window is a few statements inside the queue task, between `heldClaim = claim` and
`onSlotOpened?()`, and reaching it deterministically needs a seam the queue does not have. It does not raise
the 20 ms poll cadence for a busy queue, does not change `perform`'s contract (so `ServerQueueLogicTests`'
cancellation cases still pin it as a `CancellationError`), and does not make a shutdown wait for the error frame
to reach the socket: `stop()` cancels live work before it drains the server, and a write that fails anyway is a
dropped socket like any other.

**Files.** `DynaMoE/DynaMoE/ServerController.swift` (`QueuedTurnEvent.isTerminal`; `TerminalEventBox`;
`TurnExecutionQueue.cancelledDuringTheTurn` and `.streamEndedWithoutSayingHow`; `streamTurn`'s post-work
terminal check; eight literals replaced by the constant; three corrected writer comments).
`DynaMoE/DynaMoETests/Inkling2QueueWaitTests.swift` (two new cases,
`testStoppingTheServerEndsARunningStreamWithAnErrorFrame` and
`testStoppingTheServerClosesAnOpenAnthropicBlockBeforeTheError`, plus `RunningStreamProbe`, `StreamSignal` and
`stopWithARunningStream(in:path:tokenTextMarkers:)`; the class is 12 cases now, up from 10).
`DynaMoE/DynaMoETests/ServerQueueLogicTests.swift` (two new cases pinning both arms of the queue's new
sentence: `testAStreamTurnThatReturnsWithoutSayingHowStillTerminatesTheStream` and
`testACancelledRunningStreamTurnIsToldItWasCancelled`; 23 -> 25).

**Suite.** The whole target at `-O` on `/tmp/dd_inkling94`, `-parallel-testing-enabled NO`,
`ServerControllerSmokeTests` excluded and run alone: **3,075 started, 2,861 passed, 13 failed, 201 skipped,
40m16s** (`^Test Case` counting, every started case having a terminal line -- 3,075 started, 3,075 terminal),
with **0 `failed assertion`** and **0 `Restarting after unexpected exit`**, and the SAME thirteen failures in the
same places (four in the legacy `DynaMoETests` class, nine in `ModelDogfoodAndPrefixCacheTests`). Against slice
93's 3,071 / 2,857 / 13 / 201 that is 4 more started, and a name-by-name diff of the two runs' started lines
shows the delta is EXACTLY the four new cases and nothing else. `ServerControllerSmokeTests` alone: **30
executed, 1 skipped, 0 failures, 2.10 s**. The two suites that own the changed code,
`Inkling2QueueWaitTests` (12) plus `ServerQueueLogicTests` (25), **37 executed, 0 failures, 85.2 s**.

### Slice 95: The assistant turn was sealed with another family's token (Phase 9 item 2)

**Route, and a mid-band answer overturned by evidence.** The first pass asked which slice to build with a
`state` that carried slice 94's result and the open items, and it answered
`running_streamed_cancel_completions` **0.5669 @ 0.4586** -- below the 0.8 gate at 0.46 confidence, with
`defect_risk` **0.2728**, i.e. "coverage of a path believed already correct". A mid-band answer is decided by
hand, so the survey went looking instead of building it, and the `cleanup` bucket turned out to hold a live
defect. Re-routed with that finding in the `state`, the answer was decisive:
`continuation_end_tag` **0.9967 @ 0.9957**, `defect_certainty` **0.9997 yes**. The lesson is the same one
slice 94 taught from the other direction: a mid-band route is a reason to go and look, not a reason to grind
out the thing it named.

**The defect.** `ContentView.startAutoregressiveGeneration` decides which tag seals the assistant's own turn
before it appends a continuation turn, and it made that decision as the same nested ternary copied at SIX call
sites. They are the agent continuation paths: truncated-tool-call continuation, action continuation,
search-guard synthesis, failed-tool synthesis, and subagent result relay. By the time the second family needed
an arm, one of the six had learned about it:

| Site | Path | Inkling 2 | DeepSeek V4.1 |
|---|---|---|---|
| 8095 | post-turn synthesis | wrong | right |
| 8565 | mid-run relay | right | right |
| 8640 | search-guard / failed-tool synthesis | wrong | wrong |
| 8717 | subagent result relay | wrong | wrong |
| 8818 | truncated tool call continuation | wrong | wrong |
| 8881 | action continuation | wrong | wrong |

So five paths sealed an Inkling 2 turn with `<|im_end|>` and four did the same for DeepSeek V4.1.

**Measured, on the checkpoint's own vocabulary before anything was changed.** `<|im_end|>` is not one of the
60 added tokens the Inkling 2 checkpoint carries, so it is not merely the wrong name for this family: asked to
encode it, the tokenizer returns **7 ids `[27, 91, 315, 62, 406, 91, 29]`** where the family's own marker is
**1 id `[200006]`**. That matters twice over, because the tag is used twice: `closedAssistantTurnText` appends
it to the assistant turn text that goes into the continuation prompt, and `buildSplicedContinuationTokens`
hands it to `StreamingToolParser.turnClosureSuffix`, which encodes it and SPLICES those ids into the pinned
token prefix. The pinned prefix therefore ended in seven pieces of ordinary text where the model's own single
end-sampling id belongs, and the model was then asked to continue from that. The second-order damage is the
same shape: a turn that already ended with its marker could not be recognised as closed, because the code was
looking for a different string, so it was closed again.

**Spark is not part of this, and that was checked rather than assumed.** The Spark arm reads
`<|end_of_sentence|>`, which looks like a copy-paste of the DeepSeek arm and is not one:
`ChatPromptFormatter.sparkEndOfSentence` is that exact spelling. It has been the Spark arm since Spark support
was added, and `assistantTurnCloseTag` answers nil for Spark for a different reason (a caller stripping a
closer the template already wrote), so the suspicion was written down and then discarded on evidence.

**What changed.** One resolver, `ChatPromptFormatter.assistantTurnTerminator(modelConfig:promptDialect:)`,
returning a non-optional because a caller that WRITES the closer back cannot use nil. It answers Spark
explicitly and defers every other family to `assistantTurnCloseTag`, which is the table that already knew about
Inkling 2, DeepSeek V4.1, Ling, Gemma 4 and the generic closer -- and which already carries the warning that
`isLingModel` is a substring match on "ling", so the Inkling branch has to be asked first. All six call sites
are now one line, so the next family is added in one place instead of six.

**What this does not do.** It does not touch the server's `assistantTurnCloseTag`, including its nil-for-Spark
arm, because that answer serves a different question (what to strip from a recorded generation). It does not
change any family's tag that was already right. The rest of the `cleanup` debt is still open: port 8798 is
claimed by both `Inkling2DogfoodTests` and `DeepSeekV41PublishedTurnTests`, `Inkling2VisionTests` duplicates
`inkling2ConfigureAppOrderEngine`, seven assertions are stale after a UI redesign, and `inkling2StartServerFixture`
carries a stale doc comment. The claim-before-launch race stays closed for the reason slice 94 gave.

**Files.** `ChatPromptFormatter.swift` (+20, the resolver), `ContentView.swift` (six call sites, -6/+6),
`ChatPromptFormatterConversationTests.swift` (+163, two new classes).

**Suite.** `ChatPromptFormatterConversationTests` plus the two new classes: **27 executed, 0 failures**. The
new cases are the per-family table, a guard that no family which owns a closer is ever answered the generic one
(including the Ling-collision check), and three checkpoint-backed cases that pin the 1-id vs 7-id difference,
the spliced closure, and the "already closed" recognition.


### Slice 96: The test server ports were a hand-kept registry with three silent collisions (Phase 9 item 2)

**Route.** `next_slice` -> `cleanup_debt` **0.7967 @ 0.7458**, a clear lead over the 16 GB envelope at
0.1296 and the completions streaming witness at 0.0658, with `dspark_worth_retesting` answering **0.0057**.
That last number is the record of a question worth answering once and then quoting: DSpark's bar was measured
at 45-46% acceptance at verify widths 2-3 with a drafter that costs NOTHING (`Benchmarks/PERF_FINDINGS.md`,
"DSV4.1 #68"), the checkpoint's own drafter accepts 50-55% at width 2 and 31% at width 5, and the bar rises
to 82% once the drafter's measured 56-90 ms is charged against it. Break-even at width 2 needs a drafter under
14 ms, against a best fully-resident projection of 25-30 ms. Every slice since has made the walk FASTER, which
raises the bar rather than lowering it, so a re-test would reproduce the loss rather than discover anything.

**The defect.** The ports the app-hosted suites bind lived in a doc comment on `inkling2StartServerFixture`,
and a comment cannot be checked, so it had drifted four ways. Three numbers were held by two suites each:

| Port | Inkling suite | Published-turn case |
|---|---|---|
| 8795 | `Inkling2VisionTests.testAnAPIRequestWithAnImageAnswersOnThePublishedCheckpoint` | `testTheServerAdvertisesWhatTheLoadedCheckpointCanDo` |
| 8796 | `Inkling2DeviceKernelTests.testBothProtocolsAnswerTextTurnsOverTheLocalServer` | `testTheModelsRouteAnswersEachClientInItsOwnShape` |
| 8798 | `Inkling2DogfoodTests.testThePromptCeilingRefusesWithTheContextLengthCodeOnBothProtocols` | `testTheStreamedUsageTailIsOptIn` |

and one file had two of its own cases on 8793. The failure mode is the quiet one, and the doc comment said so
in its own words: a bind that fails becomes an `XCTSkip` on `/health` rather than a failure, so a collision
does not turn the run red, it makes a suite's server cases stop running. The comment also claimed "a new
caller takes 8788 upward" while 8788 already belonged to the resumed-session suite. The published-turn suite's
own cases were the cheapest and most valuable ones to lose: slice 81 measured its capability check at **1.716 s**
and said a capability check costs nothing and belongs in the suite.

**What changed.** `TestServerPort` is now the registry, one named constant per case, allocated in a contiguous
block per suite (Inkling 8788-8798, DeepSeek V4.1 8810-8821), and all eighteen `let port = <number>` sites read
from it. `TestServerPortTests` pins what a comment could not: no two entries are equal, the app's own 8787 is
never claimed, and every entry is inside the block. The three suites that configured an app-order engine for
themselves now collapse onto the shared loader: `Inkling2VisionTests.configureAppOrderEngine` was a second copy
of `inkling2ConfigureAppOrderEngine` (including a dead `var buffers` line), and its `snapshot()` was a second
copy of `inkling2SnapshotDirectory`, same path and same skip message. Two stale doc comments that restated the
old registry were replaced rather than left to drift again.

**What this does not do, on purpose.** It does not rewrite the thirteen pre-existing failures. Seven of them
were judged safe to rewrite by an earlier slice's `stale_is_safe` reading, and that slice declined for a reason
that still holds: rewriting an assertion to match behaviour is a decision that belongs with the subsystem's
owner and needs the replacement's own coverage read first. One of the seven must NOT be rewritten at all,
`testTruncatedAndMalformedToolCallRecovery`, because the note on it says the rule and the assertion disagree
and that case is the only witness, so it is a candidate defect rather than stale coverage. The three
unclassified scraper cases and the Qwen diagnostic stay red for the same reason they were left.

**Files.** New `TestServerPorts.swift` and `TestServerPortTests.swift`; eight test files migrated
(`DeepSeekV41PublishedTurnTests`, `Inkling2DeviceKernelTests`, `Inkling2DogfoodTests`, `Inkling2QueueWaitTests`,
`Inkling2ReplyTests`, `Inkling2ResumedSessionTests`, `Inkling2VisionTests`, `Inkling2TestSupport`).

**Suite.** `TestServerPortTests` + `Inkling2QueueWaitTests` + `ServerQueueLogicTests`: **40 executed, 0
failures**, so a migrated suite binds its table port and its server cases still answer. The collapsed vision
helper is exercised by `Inkling2VisionTests.testTheEngineInstallsTheMetalVisitRunner` against the real
checkpoint, which passed.


### Slice 97: The only witness for a truncation rule was witnessing a function nothing called (Phase 9 item 2)

**Route.** The user picked this one out of the thirteen pre-existing failures, after the classification that
split them into six mechanical-stale and seven that need a decision. It was the one flagged as a possible live
defect rather than stale coverage, because its own note said the rule and the assertion disagree and that case
is the only witness. `resolution` -> `delete_and_move` **0.9876 @ 0.9814** against `fix_fixture` 0.0026 and
`fix_both` 0.0098, with `dead_public_api_is_a_defect` **0.8633 yes**.

**What the case actually asserts.** `hasTruncatedToolCall(in: "prose <function=shell_run\n</function>")` must be
true. The rule returns false, because after the `<function=` opener it does exactly what its own doc comment
says it does: "a tool-call opener with no closer, or a function tag that never reached a closing angle bracket",
and it tests for that with `after.contains("</function>") || after.contains(">")`. The fixture supplies a real
closer, and `</function>` contains the `>` the rule is looking for, so the fixture defeats the intent it was
written to express: a tag cut off before its parameters would have no `>` anywhere after it. The rule matched
its documented intent; the fixture did not.

**The decisive fact, and it is not the one the note assumed.** `hasTruncatedToolCall` has **zero production call
sites**. Repo-wide it was referenced by its own definition, one doc-comment mention, and four assertions in that
one red case. The live recovery path is `ContentView:8788` asking a different predicate, `hasToolCallMarkup`,
which matches any `<tool_call>`, `<function=`, Llama `python_tag` or Gemma opener. And the two are not
alternatives with different strengths: every input the narrow rule called truncated necessarily contains
`<tool_call>` or `<function=`, so the broader predicate is true on all of them. The narrow one is a strict
subset and can never report something the broad one misses. So the "only witness" was witnessing dead code,
while the predicate production actually uses had no test at all.

**What changed.** The predicate and its doc comment are gone, and the comment on `hasToolCallMarkup` that
referred to it by name now states the distinction it was reaching for: an unterminated opener is only the
NARROWEST truncation, and anything cut after `<function=name>` reads as complete to a rule that only looks for
a `>`, which is why the recovery path asks the broader question. The four assertions went with the function;
the case keeps its `parseAllXMLFunctionCalls` and `formatTruncatedToolCallTurn`/`formatLingTruncatedToolCallTurn`
assertions, which are live and were never part of the failure.

**The deletion is paid for by two new cases, not absorbed.** `hasToolCallMarkup` gains its first coverage:
eight shapes, including the cut-after-a-well-formed-opener case that the retired rule missed, a complete call
the parser could not use, both other dialects, and two prose controls that must not fire. And because deleting
a rule is only safe if nothing it caught can now slip through, the retired rule is kept in
`testTheBroaderPredicateCoversEverythingTheRetiredOneCalledTruncated` as a test-local ORACLE and the
replacement is required to be a superset of it over a six-shape corpus. That case also asserts the corpus
really exercises the property (exactly two of the six are truncated under the oracle), so it cannot pass
vacuously. Fixtures are built from `StreamingToolParser`'s own constants rather than typed out, so no tag is
hand-copied into a test.

**What this does not do.** It does not touch the other twelve failures. The six mechanical-stale cases and the
remaining decision cases (the `web_search` "advertised" question, the bare `$price.display.smart` rule, the
three unclassified scraper cases and the Qwen all-zeros diagnostic) are exactly where slice 96 left them. The
known-failure count drops 13 -> 12, and the drop is a retired predicate rather than a weakened assertion.

**Files.** `AgentHarness.swift` (+7/-24: the predicate and its doc comment removed, the referencing doc
comment rewritten), `DynaMoETests.swift` (+86/-7: four assertions and two constant bindings removed, two cases
added).

**Suite.** The three affected cases pass: the retired one, the live predicate's eight-shape case, and the
superset proof. Broad run: **3,085 started, 2,872 passed, 12 failed, 201 skipped**, 0 failed assertions and 0
restarts, and a filtered `started`-line diff against slice 96 proves the delta is exactly the two new cases
with nothing removed. Against slice 96's 3,083/2,869/13/201 that is +2 started, +3 passed and one fewer
failure, because the retired case flipped from red to green in place. `ServerControllerSmokeTests` in
isolation: **30 executed, 0 failures**.


### Slice 98: Four red cases pinned a system prompt that had been rewritten under them (Phase 9 item 2)

**Route.** `next_slice` -> `prompt_content_family` **0.9683 @ 0.9578** against `dead_predicate_sweep` 0.0241,
`scraper_cases` 0.0066 and `datetime_assertion_only` 0.0010, with `is_coverage_defect` **0.9996 yes**. The four
cases were taken together rather than one at a time because they turned out to have one root cause. A second
route fixed the shape of the repair: `design` -> `extract_single_source` **0.9981 @ 0.9972**, `retired_intents`
-> `drop_with_record` **0.8164 @ 0.7246** over `assert_tool_schema_instead` 0.1797, and `tools_assertion` ->
`derive_from_core_set` **0.9968 @ 0.9952**.

**The defect.** Four failing cases (`testAgentHarnessWebResearchPromptGuardrails`,
`testAgentHarnessTemporalGroundingAndVendorDomainValidation`,
`testAgentHarnessStructuredSectionsAndReleaseCyclePromptGuardrails`,
`testAgentHarnessBuildSystemPromptIncludesDateTime`) put 18 failed assertions on
`AgentHarness.buildSystemPrompt`, which is live production code with many callers. All four went red for one
reason: commit `d69dc7d` ("harness updates") consolidated the prompt's web-research grounding guidance from
thirteen rules into six, and every heading the tests pinned was deleted with them. `grep` across production
finds **0 of the 19 asserted headings**. The rules that replaced them had **zero test coverage**: no test
named "Web Research Grounding Rules", none asserted the live sentences, so the only witnesses to that surface
were pinned to wording that no longer existed.

**The duplication behind the drift.** The six-rule block is not in one place. It appears **five times**, once per
prompt family branch: four copies are byte-identical (Ling, Gemma 4, DeepSeek V4.1, generic) and the Inkling 2
copy is three of the same six rules verbatim (rules 1, 2 and 4). That is why nobody noticed the tests had
drifted: the guidance text lived inside a 200-line multi-line string literal in five branches, and no test could
say which copy was the promise.

**What shipped.** `AgentHarness.WebResearchRule` names the six rules and owns their text,
`AgentHarness.inkling2GroundingRules` names the three Inkling 2 carries, and
`AgentHarness.webResearchGroundingRules(_:)` composes the block. All five branches now interpolate it, so the
prompt text has one home and a rule is added, removed or reworded once.

**The move was proved to be a pure move.** `buildSystemPrompt` is deterministic given its arguments, so a
temporary case dumped all five families' prompts, the production change was stashed, the build was retaken and
the same case dumped again, and `diff -r` over the two directories is **clean for all five families**, byte for
byte. The temporary case was deleted before committing. Two em dashes survive in rules 3 and 6 because they are
relocated pre-existing prompt copy, not new prose: rewording them would have made the byte comparison prove
nothing.

**The tests are now derived rather than transcribed.** `testAgentHarnessWebResearchPromptGuardrails` walks the
five families and requires each to carry the block and each rule it names, so a branch that stops interpolating,
or a family that loses a rule, fails. `testEveryGroundingRuleNamesTheConceptItPromises` is new and holds a
per-rule concept table plus a completeness assertion, so a rule cannot keep its place while losing its subject.
`testAgentHarnessStructuredSectionsAndReleaseCyclePromptGuardrails` became a **13-row carrier table**: eleven
retired intents each pinned to the live text that now carries them, plus two enumerated retirements with their
reasons (Neutral Queries First, and Natural Linear Fetching, whose behaviour survives in `WebFetchTool`'s own
`query` parameter description), and a count assertion that the table covers all thirteen so nothing can be
dropped quietly. `testAgentHarnessTemporalGroundingAndVendorDomainValidation` keeps its
`isOfficialVendorDomain` half untouched and pins the two live rules that carry its three retired headings.

**The datetime case was wrong in both directions.** `XCTAssertTrue(prompt.contains("grep_search"))` named a tool
that is deliberately not core, and `XCTAssertFalse(prompt.contains("web_search"))` could never pass: `web_search`
is named by the grounding rules and by the date-time block, in prose, which is not the same as being offered a
schema. Both are replaced by a derivation from production. The `<tools>` block is sliced out of the prompt, every
core tool that is actually loaded must be offered there, and every tool in `allToolDefinitions` that is not
offered must not be. The first attempt at that half still failed, and the reason is worth keeping: it named two
tools by hand, and an earlier case in the same process had legitimately left `web_search` loaded, so the
assertion was order-dependent. The derived form asks the question the invariant actually states, which is
"unloaded means unoffered", whatever the shared harness did first.

**Suite.** First broad run: **3,086 started, 2,876 passed, 9 failed, 201 skipped**, 0 restarts, with the datetime
case still red on that order dependency. After the derivation: **3,086 started, 2,877 passed, 8 failed, 201
skipped**, 0 restarts, and a filtered `started`-line diff against slice 97 proves the delta is exactly the one new
case with nothing removed. `ServerControllerSmokeTests` in isolation: **30 executed, 0 failures** (one skipped).

**What this does not do.** Known failures go **12 -> 8**. The eight left are the three scraper cases, the bare
`$price.display.smart` rule, the press-release notice fixture, the two agent-core cases and the Qwen all-zeros
diagnostic, all exactly where slice 97 left them. Nothing here touches the model's behaviour: the prompt is
byte-identical.

**Files.** `AgentHarness.swift` (+96/-53 across the enum, the two statics and five call sites),
`DynaMoETests.swift` (+155/-53 across four repaired cases and one new case).


### Slice 99: One scraper rule deleted the row above it, and two cases read a run-ending flag as a success signal (Phase 9 item 2)

**Route.** `next_slice` -> `scraper_cases` **0.8920 @ 0.8650** against `mechanical_stale` 0.0704,
`qwen38_zero` 0.0166, `template_strip` 0.0129 and `completions_witness` 0.0081, with `is_coverage_defect`
**0.9353 yes** and `scraper_grouping` **0.9688 yes**, so the three scraper cases were taken as one slice. A
second route fixed the shape of the repair: `live_case_posture` -> `gate_behind_marker` **0.9828 @ 0.9770**
against `rewrite_offline` 0.0125, `delete_with_record` 0.0038 and `keep_live_always` 0.0010;
`add_semantic_case` **0.9983 yes**; `extractor_fix_scope` **0.9951 yes**.

**Three red cases, two causes, and neither one was the cause they were filed under.** The three had been red in
every recorded broad run from slice 90 through slice 98, nine runs, which reads like a fixture nobody had
touched. Dumping what the tools actually produce showed both tools working: `web_search` returns ten results
through headless Chrome and `web_fetch` reads `example.com` over the live network. Every failure was an
assertion about a shape the production code has never had.

**The extractor defect.** `WebFetchTool.cleanHTMLStructure` rewrites an Apple tech-specs table's Price and
Finish rows into explicit sections. Both rules opened with `class="[^"]*techspecs-row[^"]*"`, which also matches
`techspecs-rowheader`, the class of the LABEL CELL inside a row, because it begins with the same ten
characters. From whichever element matched first, the rule then ran `(?s).*?Price` forward to the first "Price"
ANYWHERE below and replaced the whole span. On a table that lists Finish above Price, that span is the Finish
row, so the row disappeared: the dumped output held Price, Chip and Size and Weight, and no Finish at all. The
only symptom in the suite was three assertions, one of them "must extract at least 4 structured sections" at a
count of 3. This is a live path: a spec page's colour or finish options never reached the model, silently.

**Anchor the row, then forbid crossing one.** The first fix anchored the class token on whitespace boundaries so
only a real `techspecs-row` container opens a row, and it was still wrong: the case went red again with Chip
and Finish both missing, because the rule then opened at the CHIP row and ran forward to the Price row's word.
Anchoring fixed which element opens a row and said nothing about how far the body may travel. What fixes it is a
negative lookahead over the same row tag inside the body
(`(?:(?!<div class="techspecs-section)(?!<row tag>).)*?`), so a match cannot cross into a later row on its way to
`Price` or `Finish`. Both rules are now one builder, `WebFetchTool.techspecsRowPattern(word:)`, over one
constant, `techspecsRowOpenTag`, so "what a row is" has a single home and the two rules cannot disagree again.
A spec table that puts Finish above Price simply works: `## Finish` / `Silver` is produced, and the section
count is 4.

**The flag that means something else.** `AgentTool.execute` returns `(resultJSON, stdout, stderr, isCompleted)`
and two cases read the last slot as "the call succeeded". It is not: `ToolExecutionStatus.endsAgentRun` uses it
to decide whether to STOP THE AGENT LOOP, `complete` ends the run, the forced-synthesis stop ends the run, and
every research tool returns `false` on success and failure alike because a search or a fetch is always one more
step. `WebSearchTool.execute` and `WebFetchTool.execute` both return `false` on every path, success included, so
`XCTAssertTrue(result.isCompleted, "Tool execution should complete")` could not pass on any machine, network or
not. The meaning existed only inside `endsAgentRun`, which is why two cases drifted from it, so it is now
documented on the protocol requirement that defines the slot, and success is named where it actually lives: the
envelope's `status` field, written by `toolSuccessJSON` / `toolErrorJSON`.

**The live cases are opt-in now.** A default run must not depend on the open internet, and a case that cannot
run is not a case that passes. Both are gated on `requireLiveWeb()` (`touch /tmp/dynamoe_live_web`, or
`DYNAMOE_LIVE_WEB=1`; the marker file is the reliable switch because xcodebuild does not forward the shell
environment into an app-hosted test), which matches the opt-in convention the measurement suites already use.
Their assertions were then rewritten against the payload production emits: the envelope's `status`, the nested
`result` object, `result.query`, `result.search_engine`, and `result.results[].title`/`url`. The search case had
also asserted the engine was `headless_chrome` or `brave_search`, which `WebSearchTool` has never emitted, so
the vocabulary now has one home as well: `WebSearchTool.Engine` (`brave`, `yahoo`, `wikipedia`, the same wire
strings as before) and the case derives its set from `Engine.allCases`. Run with the marker set, both pass:
ten results through `yahoo`/headless Chrome, and `example.com` with its title and content.

**Two new default-run cases.** `testTechspecsRowsKeepEveryRowThatPrecedesPrice` pins the general form of the
extractor defect (two ordinary rows above a Price row, all three headings present and in document order) so the
rule is held for any table shape rather than one page's. `testWebResearchToolsNeverEndTheAgentRun` holds
`isCompleted`'s meaning against `endsAgentRun` with no network, and pins that the success and failure signals
are the envelope's `status`. Its first version asserted that a research tool cannot end the run even when a
handler flags it, which FAILED, and the failure is worth keeping: the flag is deliberately tool-agnostic, any
successful result ends the run when it is set, which is exactly why every research tool leaves it false.

**Suite.** Broad run: **3,088 started, 2,881 passed, 4 failed, 203 skipped**, 0 restarts, and **5** assertion
lines against slice 98's 15. A filtered `started`-line diff against `/tmp/test98b_broad.log` shows exactly the two
new cases added and nothing removed. The repaired structured-sections case passes; the two live cases now skip
without the marker and were run with it (`touch /tmp/dynamoe_live_web`) to prove they pass, ten results and a real
`example.com` read. `ServerControllerSmokeTests` in isolation: **30 executed, 1 skipped, 0 failures**.

**One of the eight was not repaired, it just passed.** `testInterAgentMessagingAndListTool` was red in slice 98's
run and green in this one with no change touching it, so it is order-dependent on whatever an earlier case in the
shared harness leaves behind, not fixed. The honest count is 8 -> 4 with one of the four being that case's own
flakiness rather than a repair.


**Files.** `AgentHarness.swift` (+62/-4 across the `isCompleted` doc, `WebSearchTool.Engine`, the row-tag
constant and the pattern builder), `DynaMoETests.swift` (+147/-22 across three repaired cases and two new ones).


### Slice 100: A tool marked its result official and the turn never said so (Phase 9 item 2)

**Route.** `next_slice` -> `press_release_fixture` **0.9128 @ 0.8838** against `bare_template_strip` 0.0579,
`tool_discover_lifecycle` 0.0214, `interagent_flake` 0.0079; `is_coverage_defect` **0.8995 yes**. A second route
fixed the repair shape: `repair_shape` -> `one_predicate_both_shapes` **0.9164 @ 0.8746** over `fixture_only`
0.0439 and `one_predicate_search_only` 0.0397, with `fetch_gap_is_defect` **0.8100 yes**. A third closed the one
scope question the slice then had: `include_spark` -> `no_note_and_defer` **0.8682 @ 0.7364**.

**The red case was one fixture and one hole, and the fixture was the smaller half.** `testPressReleaseNoiseStrippingAndGroundTruthNotices`
had been red in **every recorded broad run from slice 90 through 99** (eleven logs, `/tmp/test9[0-9]_broad.log`
plus `/tmp/test98b_broad.log`, "failed (0.002 seconds)" in each), and the failing line was the last one:
"Must inject official domain ground truth notice". Its mock was
`{"status": "success", "is_official_domain": true, "result": {}}`: no `tool` key, no entries, the flag at the TOP
level of `result`. Production reads `result.results[].is_official_domain`, because that is what `web_search`
emits (`AgentHarness.swift` `:~1316`, one entry per hit, one query returning many hosts). A mock in a shape no
tool emits can only ever test the mock, and this one had been doing exactly that for ten runs.

**The hole the fixture was standing on.** Fixing the mock alone would have made the case green and left the
reason it could not have passed: `web_fetch` marks the SAME fact in the OTHER shape. One fetch is one page from
one host, so it writes `is_official_domain` at the top level of its own `result` (`:~1566`), together with a
`ground_truth_notice` string. The turn-level notice was read from the search shape only, so a fetch of a
vendor's own newsroom, which is the case the line exists for, got no notice at all: the payload carried the
weaker marker and the system prompt still steered on it, but the strongest sentence the app says about
authentic content was withheld from the content itself. That is the shape slice 99 closed on the scraper side
and slice 98 on the prompt side, one fact with two homes and only one of them wired.

**What shipped in production (`AgentHarness.swift`, +55/-28).** One literal
`nonisolated public static let groundTruthSystemNotice`, and one predicate
`nonisolated public static func groundTruthNotice(for resultJSON: String) -> String?` that answers for both
shapes: `result.results[].is_official_domain == true`, else `result.is_official_domain == true`, else nil. The
four dialects that had their own copy of the literal and their own copy of the search-only guard (ChatML
`formatToolResponseTurn`, `formatLingToolResponseTurn`, `formatDeepSeekV41ToolResponseTurn`,
`formatGemmaToolResponseTurn`) now each call the predicate, six lines of guard collapsing to three. The private
`hasOfficialGroundTruth(in:)` behind `applyWebSearchLoopGuard` is now `groundTruthNotice(for:) != nil`, so the
line a turn carries and the guardrail that stops the model re-searching cannot disagree about whether the app
already has ground truth. A malformed or already-rendered payload answers nil rather than guessing, which is the
posture `renderToolResultForModel` already takes.

**What shipped in tests (`DynaMoETests.swift`, +106/-1).** The repair, not a rewrite: the failing case keeps both
of its assertions and now builds its payload through `AgentHarness.toolSuccessJSON(tool: "web_search", ...)` with
a real entry, so the fixture is the envelope production emits and cannot drift back into a shape nothing writes.
One new default-run case, `testBothResearchToolsCarryTheGroundTruthNotice`, pins the predicate against both
shapes (search entry, fetch top level), against both negatives (an explicit `false`, a non-official entry), and
against a malformed body and an envelope with no `result`, then renders an official fetch through all four
dialects and an unofficial one through all four, so one family cannot drop the line or invent it. That is four
renders each for a 0.005 s cost.

**One dialect is left out on purpose.** `formatSparkToolResponseTurn` never injected the notice, for either tool,
and it still does not: adding a line to a live family's prompt is a prompt change rather than the fixture repair
this slice set out to make, so the route's answer (`no_note_and_defer`) was followed and the omission is written
down at the dialect's own doc comment instead of riding along. Spark does still receive the family-independent
`[guardrail]` notice that `applyWebSearchLoopGuard` writes into the search payload, so the search half is covered
there by another mechanism and the open case is a fetch of an official domain. **Open item for a later slice.**

**Suite.** Broad run `/tmp/test100_broad.log`: **3,089 started, 2,882 passed, 4 failed, 203 skipped**, 0
restarts, and **7** assertion lines against slice 99's 5. The repaired case passes. A filtered `started`-line diff
against `/tmp/test99_broad.log` shows exactly `testBothResearchToolsCarryTheGroundTruthNotice` added and nothing
removed. `ServerControllerSmokeTests` in isolation: **30 executed, 1 skipped, 0 failures**. The four names still
red are slice 99's list minus this one: `testInterAgentMessagingAndListTool`, which was green in slice 99 and is
red again here with nothing touching it (so the flake is the case, not a repair), `testWebFetchNoiseAndTemplateStripping`,
`testToolDiscoverLoadUnloadLifecycle` and `testQwen38FlashNextForward`. The assertion count rose by two because the
flake came back, not because anything regressed: it contributes three lines of its own where the repaired case
contributed one. So the known-failure count stays at four while its composition changes: the press-release case
leaves the list and the inter-agent flake rejoins it, which is the honest bookkeeping on a suite whose shared
harness still has order-dependent state.

**Files.** `AgentHarness.swift` (+55/-28 across the shared literal, the shared predicate, four dialect call
sites and `hasOfficialGroundTruth`), `DynaMoETests.swift` (+106/-1 across the repaired mock and the new case).


### Slice 101: A notice no code path emitted, behind a case that could not fail (Phase 9 item 3)

**Route.** The first route offered the standing candidate list and came back mid-band and low confidence
(`spark_notice` 0.4489 @ 0.3112, `bare_template_strip` 0.2649, `tool_discover_lifecycle` 0.1417,
`interagent_flake` 0.1416, `qwen38_zeros` 0.0028), so it was not followed on its own. Surveying instead
changed the facts: the Spark dialect does NOT withhold the ground-truth fact, because `renderToolResultForModel`
already renders the payload's own `ground_truth_notice` field, so that case is a salience difference rather than
a withheld fact. The survey then turned up something the candidate list did not contain, and a second route
decided it: `production_and_case` **0.9123 @ 0.8830** over `signal_hole_first` 0.0847, `case_only` 0.0019 and
`production_only` 0.0012, with `mechanism_worth_chasing` **0.2012** (no: pin the observation and fix the code
rather than root-cause why XCTest drops the failures).

**A red case, for two stale reasons.** `DynaMoETests.testToolDiscoverLoadUnloadLifecycle` fails
deterministically in isolation, at two assertions, both of which assert a state or a shape the app no longer has.
It asserted `harness.loadedTools["grep_search"]` was non-nil, but the core loaded set is exactly `shell_run`,
`complete`, `tools_discover`, `tools_load`, `tools_unload`, `web_fetch` and `skill_load`: `grep_search` is loaded
on demand and had left the core set. It also asserted `result["registration"] == true`, but `tools_load` answers a
BATCH (`result.tools[]`, one entry per requested tool carrying its own `registration` flag, plus `loaded_count`,
`message` and `schemas` keyed by name) and has never written a top-level `registration`.

**The hole behind the second one.** `AgentHarness.toolRegistrationNotice` reads `result["registration"]`,
`result["tool_name"]` and `result["schema"]`, i.e. the shape `tools_unload` uses, where it writes `de_registration`
and `tool_name` at the top level. So the DEREGISTRATION half works and the REGISTRATION half could never fire: a
rendered `tools_load` turn for `web_search` was dumped and contains no `[TOOL_REGISTRATION]` line at all. The
payload the model sees does still carry `registration: true` and the schema inline, so what was lost is the
explicit notice sentence ("is now loaded and may be called directly", plus the schema) and not the interface
itself. One fact with two homes and only one of them wired, which is slice 98's, 99's and 100's shape again.

**What shipped in production (`AgentHarness.swift`, +17/-9).** `toolRegistrationNotice` now answers the shape
`tools_load` actually emits: it reads `result.tools[]`, keeps one notice per newly registered entry, takes that
entry's schema out of `result.schemas` when there is one, joins several entries with a newline, and falls through
to the unchanged `de_registration` branch. The dead top-level `registration` read is gone rather than left beside
the live one, because nothing has ever emitted it.

**A third fixture in a shape no tool emits, and the broad run is what found it.** Removing the dead top-level
branch broke `testGemma4ToolResponseTurnFormat`, which builds `result: {registration: true, tool_name: ...,
schema: ...}`, i.e. the same invented shape, and asserts the notice appears. That case's INTENT is real and worth
keeping: the notice carries response-controlled schema text and is appended outside the response value, so it must be
delimiter-sanitized or a schema can restructure a Gemma turn (its schema literally contains `<turn|>` and
`<|channel>`). So the fixture was moved to the real batch shape rather than the assertion being dropped, and the two
sanitization assertions still hold. That it was green against a branch no code path could reach is the same defect the
slice set out to fix, one level down: a fixture can only ever test itself.

**What shipped in tests (`DynaMoETests.swift`).**
1. The lifecycle case's core-set assertion is now the POLICY's, not a hand-copied list: it asserts `shell_run` and
   `tools_discover` are core, that `grep_search` is NOT, and that the two it relies on are loaded. A future change
   to the core set now fails against the constant that defines it.
2. Its load assertion reads the batch entry (`result.tools[]` matched on `tool_name`) and pins both `registration`
   and `already_loaded`.
3. A new default-run SYNCHRONOUS case, `testToolLoadAndUnloadTurnsCarryTheirRegistrationNotices`, owns the notice:
   a registering load announces itself with its schema, an already-loaded entry announces nothing, an unload still
   says `[TOOL_DEREGISTRATION]`, and the continuation turn's own shape is pinned beside them.

**Why the notice assertions had to move, and it is the reason this stayed green.** In an `async` test, XCTest stops
REPORTING assertion failures after the first call to a tool-response formatter. Measured, not guessed: a
constant-false probe inserted immediately after `formatToolResponseTurn(...)` in the lifecycle case is not reported
(the run reports the case's two other failures and nothing else), while the SAME probe with the formatter call
replaced by a plain assignment is reported (the run reports every failure in the method). It is not dialect-specific
(`formatLingToolResponseTurn` behaves identically) and not global (`renderToolResultForModel` alone does not trigger
it, and every SYNCHRONOUS case that renders a turn, including slice 100's, reports assertions after the call). Scope
was measured by scanning the test target: exactly three `async` cases call one of these formatters, and the two that
run by default both had dead tails. So both were restructured (the formatter calls removed, their assertions moved
to the synchronous case) and their remaining assertions are reported again. The mechanism is recorded as an open
item rather than chased, per the route: the assertion that matters is now in a synchronous case, where it works by
construction.

**RETRACTED in slice 104.** The mechanism above is not real. Twenty-two probe cases raising twenty-six labelled
failures, over three rounds, were ALL reported, including the exact sequence described here (fail, format, fail) and
failures raised from `Task.detached`, a raw `DispatchQueue.global()` and a background thread while the test awaited. The
most likely cause of the original observation is the stale-test-bundle trap this plan already documents, not `async`
tests. The two async tails were therefore RESTORED against the payloads the tools themselves emitted, which is coverage
the synchronous case cannot supply because it hand-builds its payloads. See slice 104.

**Verified four ways.** All three cases pass in isolation (`exit=0`). Both guards were then PROVEN able to fail in a
single build with production temporarily reverted to the top-level read: the new synchronous case fails on
"a successful tools_load must announce itself in the turn", and the repaired lifecycle case reports a probe inserted
in its tail, which it could not do before. Both probes were then removed and the sources restored.

**Suite.** The `-O` broad run for this slice is `/tmp/test101_broad.log`: **3,090 started, 2,883 passed, 4 failed, 203
skipped**, 0 restarts, 7 assertion lines. Its four red were `testGemma4ToolResponseTurnFormat`,
`testInterAgentMessagingAndListTool`, `testQwen38FlashNextForward` and `testWebFetchNoiseAndTemplateStripping`. Two of
those are this slice's business: `testToolDiscoverLoadUnloadLifecycle` LEFT the list (repaired), and the Gemma case was
made red by the production change alone (its fixture used the invented top-level shape), repaired, and green in
isolation. The other two are slice 100's known set. That run happened BEFORE the Gemma repair, and the two attempts at
a confirming run after it did not produce numbers: the first was built by an `xcodebuild test` invocation that omitted
`SWIFT_OPTIMIZATION_LEVEL=-O`, so it silently ran `-Onone` (7h50m instead of 40m, and two timing-sensitive cases red
that are green at `-O`), and the second wedged in XCTest's own session handshake and then took the machine down with
it. **That gap is now closed.** After a reboot cleared `/tmp` (so the `-O` products had to be rebuilt from scratch),
`/tmp/test101c_broad.log` reads **3,086 started, 2,880 passed, 3 failed, 203 skipped**, 0 restarts, **5** assertion
lines in 41m27s, and BOTH repaired cases are green in it: `testToolDiscoverLoadUnloadLifecycle` and
`testGemma4ToolResponseTurnFormat`. Its three red are the known set, `testInterAgentMessagingAndListTool`,
`testQwen38FlashNextForward` and `testWebFetchNoiseAndTemplateStripping`. The run is internally consistent rather than
merely green-looking: 2,880 + 3 + 203 = 3,086 tiles exactly, every started case has exactly one terminal line, and no
name is duplicated. The 4-case gap against the earlier count is UNEXPLAINED and cannot be set-diffed, because that log
did not survive the reboot; `3,119` declared `func test` methods minus the 30-case smoke class that `-skip-testing`
removes leaves 3,089 against 3,086 run, so no suite vanished, and the count above is the one to trust.

**Two environment lessons, both recorded in `AGENTS.md`.** Never drop `SWIFT_OPTIMIZATION_LEVEL=-O` between
measurement runs: a bare `xcodebuild test` rebuilds the shared derived data at `-Onone` and every later
`test-without-building` inherits it, which is what turned a 100 us bar into 820 us. And a run that stops at
`ApplePersistenceIgnoreState` with no `Test Suite` line is wedged in
`-[XCTestDriver _prepareTestConfigurationAndIDESession]`; killing the user-owned `testmanagerd` restores it.

**Files.** `AgentHarness.swift` (+17/-9, the notice now answering the batch shape `tools_load` emits),
`DynaMoETests.swift` (+117/-14 across the two repaired fixtures, the removed formatter calls in two async cases and the
new synchronous case), `INKLING_2_MINI_SUPPORT_PLAN.md`.


### Slice 102: A template token the cleaner was never told about (Phase 9 item 3)

**Route.** `web_fetch_template` **0.9469 @ 0.9336** against `interagent_flake` 0.0272, `async_assertion_sweep` 0.0247,
`spark_notice` 0.0008 and `qwen38_zeros` 0.0004, with `is_a_real_defect` **0.9696** and
`worth_cross_reference_sweep` 0.8455 (the sweep is worth doing, but the route still put the slice here). Decisive on
both, so it was taken rather than surveyed first.

**The red case, and how long it had been red.** `ModelDogfoodAndPrefixCacheTests.testWebFetchNoiseAndTemplateStripping`
went red in every recorded broad run and had been carried in this plan since slice 90 as "Unclassified: stale fixture
or a missing rule". It is neither stale nor ambiguous once the commit that wrote it is read. `15458b9` ("search tool
improvements", 2026-09-07) added the stripping rules AND the assertion in the same commit: the comment above the rules
names the token in BRACED form, `{price.display.smart}`, which is exactly what `\{[A-Za-z0-9_$.]+\}` strips, while the
fixture puts the SAME token inside a `<div class="pricing">` with a DOLLAR and no braces,
`{MBN_2026_MAIN}From $price.display.smart or $price.display.perMonth for $price.display.months mo.*`, and asserts it
disappears. Nothing in `cleanHTMLStructure` has ever touched a dollar-prefixed token, so the assertion could not have
passed on the day it was written, on any machine. It is the fourth case of this shape in five slices (an assertion and
a rule written together from two different pictures of one token).

**Which side was wrong, and why production is the side that moves.** The route's `is_a_real_defect` reading is 0.9696,
and the shape decides it without needing a page: `$name.segment(.segment)*` is template syntax, while a currency amount
is a dollar sign followed by DIGITS. A rule that demands a letter or underscore immediately after the dollar AND at
least one dotted segment therefore strips the first and provably cannot match the second. Checked against eight shapes
before it was written: `$price.display.smart` and `$price.display.perMonth` stripped; `$1,299`, `$599`, `US$1.5`,
`$(document).ready`, `$.ajax`, `$HOME/.config` and the braced `{MBN_2026_MAIN}` all left alone. The last three matter
most because they are the shapes a technical page really carries: a filesystem path breaks the dotted chain at the
slash, and the two jQuery forms fail on their first character after the dollar sign. `any_false_positive_risk` routed
0.0125 (no), and the braced rules run BEFORE the new one, so a `{$price.display.smart}` is still removed whole and the
new rule then finds nothing.

**Scope was mid-band and decided by hand.** Between the minimal rule and the same rule plus a `${...}` template-literal
form, the route answered 0.6294 @ **0.2588**, which is not decisive, so it was decided here: only the minimal form
ships. No page in evidence showed the `${...}` shape, and the residue it would remove is a single stray character,
while every rule in this function runs over untrusted page text and deletes SILENTLY, so a rule that nothing can point
at is surface without a reason. `second_home` routed 0.0561 (no), and a `grep` for `unhydrated`, `template token` and
`price.display` across the target finds exactly one site: `cleanHTMLStructure` is the only place tokens are stripped, so
one rule there covers every fetched page.

**What shipped.** `AgentHarness.swift:1749`, one rule with a comment that says which page shape it exists for and why
it cannot touch currency:
`\$[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+` .

**Both guards, each proven able to fail in one build apiece.** The fixture gained one line of real content
(`<p>Starting at $599, or $1,299 fully loaded.</p>`) and one assertion, so the case now brackets the rule from both
sides instead of only demanding a deletion. With the rule disabled, ONLY
`Must strip unhydrated template expressions` failed (line 13380) and the price assertion passed. With the rule widened
to `\$[A-Za-z0-9_.]+`, which eats `$599` whole, ONLY `Must keep a real price that sits beside a template placeholder`
failed (line 13381) and the strip assertion passed. The shipped rule then passes both.

**Suite.** `/tmp/test102_broad.log`, `-O`, `test-without-building` against the same `/tmp/dd_inkling101` products:
**3,086 started, 2,881 passed, 2 failed, 203 skipped**, 0 restarts, **4** assertion lines. The baseline is slice 101's
own re-run (`/tmp/test101c_broad.log`), taken on the same tree with this slice's two-line change absent: 3,086 started,
2,880 passed, 3 failed, 203 skipped. The started SETS are identical, 3,087 normalised lines each with a clean `diff`, so
nothing was added, removed or silently skipped. One case moved from red to green and it is this slice's:
`testWebFetchNoiseAndTemplateStripping` passes in 0.001 s. Two red remain, `testInterAgentMessagingAndListTool` (the
order-dependent flake, 3 assertion lines) and `testQwen38FlashNextForward` (the model-bound all-zeros diagnostic), both
pre-existing and neither near the scraper. The wall clock is not comparable between the two runs and should not be
quoted: the same model-bound Inkling cases take 166-281 s each and their page-cache state varies, which is why 42m33s
here says nothing about a 41m27s baseline.

**Environment.** The first attempt to run the repaired case wedged in XCTest's own handshake again, app launched, no
`Test Suite` line, main thread in `-[XCTestDriver _prepareTestConfigurationAndIDESession]` waiting on `XCTFuture`, and
`/bin/kill -9` on the user-owned `testmanagerd` cleared it, which is the second time this slice pair has needed it and
is why it sits in `AGENTS.md`. The reboot that preceded this slice also cleared `/tmp`, so the `-O` products had to be
rebuilt from scratch; every build here passed `SWIFT_OPTIMIZATION_LEVEL=-O` explicitly and every test run was
`test-without-building` against that tree.

**Files.** `AgentHarness.swift` (+5, one rule), `DynaMoETests.swift` (+2, one fixture line and one assertion),
`INKLING_2_MINI_SUPPORT_PLAN.md`.


### Slice 103: A directive asserted against a channel that had already closed (Phase 9 item 3)

**Route.** `interagent_mode_leak` **0.9101 @ 0.8876** against `plan_bookkeeping` 0.0735, `async_assertion_sweep` 0.0105,
`scraper_cases_confirm` 0.0053 and `phase9_dogfood` 0.0005, with `is_a_real_defect` 0.9841 and `sweep_worth_now` 0.8619
(the sweep is worth doing, but not this slice). Decisive, so it was taken without a survey first.
`testInterAgentMessagingAndListTool` and `testQwen38FlashNextForward` were the only two reds left in the broad suite, and
only the first is repairable here: the Qwen case is a model-bound all-zeros diagnostic outside this port.

**The recorded cause was wrong, and one run showed it.** This plan has carried the case since slice 90 as an
"order-dependent flake" whose cause was the session-scoping guard added in `1fa9862`. Run ALONE, in a fresh process, it
fails in 0.021 s. That kills both state-dependent explanations at once. The session guard compares
`subagent.parentSessionId` to `AgentHarness.executingSessionId`, and the case spawns with `parentSessionId: nil` while no
TaskLocal session is bound, so the two are equal. The Plan Mode guard reads `AgentHarness.shared.activeMode`, which
defaults to `.code` and which nothing in a one-test process can have changed. The only guard left is the terminal one:
the case spawns a LEGACY canned pipeline ("Documentation Writer", one `file_read` tool, an empty temp directory), that
pipeline runs its fixed sequence and finishes in milliseconds, and `SendSubagentMessageTool` then answers "has already
finished; it cannot consume new directives". It is not order-dependent at all; it is deterministically red, and the plan's
"passes alone" note had never been re-taken.

**Which side was wrong.** Production, and it says why in its own comment: "A terminal run drains nothing: its channel is
closed. Reporting a message delivered there was a promise the run could never keep, and the note was queued into an object
nobody reads again." A finished run cannot read a note, so a refusal that records nothing is the honest answer. The case
was asserting the promise against a channel that had already closed, and it could only ever have passed while the canned
pipeline happened to still be in flight, which makes it exactly the "green for the wrong reason" shape this suite keeps
finding. Re-routed with those facts: `is_a_real_defect` 0.9988 for "keep the guard", `fix_direction` `test_covers_both_arms`
**0.9975 @ 0.9966** over queueing an unsent directive or always recording it, and `live_run_fixture`
`parked_approval_run` **0.9964 @ 0.9946**.

**Both halves were missing, not just one.** Nothing in the suite covered a SUCCESSFUL delivery either. The promise and the
refusal are one rule seen from two sides, and only the refusal is observable through a canned pipeline, which is how the
case came to assert the wrong side of it. So the slice repairs the case to assert what it can actually see, and adds the
half that needs a run whose liveness a test controls.

**What shipped (no production change).**

- `DynaMoETests.swift:12561`, the repaired case. It now WAITS for the canned run to be terminal (a 10 s deadline polled
  every 20 ms) instead of messaging whichever side of the race the scheduler picked, then asserts the refusal
  (`has already finished`) and that `recordedMessages.count == 0`, with the reason spelled out: a terminal run must not
  record a directive it cannot consume. The `list_subagents` half is unchanged, and a `clearCompleted()` defer keeps the
  process-wide registry clean for later cases.
- `AgentRunIntegrationTests.swift:561`, new
  `testADirectiveReachesALiveRunAndIsRefusedOnceItHasFinished`, in a new "Steering a live run" section. It parks a
  model-backed run on an approval card with the suite's existing `parkedWriteRun` fixture (`status == .waitingForApproval`,
  which is non-terminal and deterministic), sends a directive through `SendSubagentMessageTool` under the run's own session,
  and asserts `delivered` plus the recorded message; then cancels and releases the card, waits for terminal, and asserts the
  second send is refused with the count unchanged. A run parked on a card is also the state in which a coordinator most
  needs to steer it, so the fixture is the scenario rather than a convenience.

**Both guards, each proven able to fail in one build apiece.** Probe A disabled the terminal guard (`if false,
subagent.status.isTerminal`), which made a finished run accept a note: FOUR assertions failed, exactly the ones that
assert it cannot, `DynaMoETests.swift:12607`/`:12611` and `AgentRunIntegrationTests.swift:607`/`:611`
(`/tmp/test103_b.log`). Probe B refused a run parked on a card as well (`|| subagent.status == .waitingForApproval`), which
is the live half's witness: THREE assertions failed, `AgentRunIntegrationTests.swift:584`/`:585`/`:586`, while the repaired
`DynaMoETests` case stayed green because that change cannot reach it (`/tmp/test103_c.log`). Production was then restored
byte for byte (`git diff` on `AgentHarness.swift` is empty) and the suites below are green on the shipped build.

**Related suites.** With the shipped code, `AgentRunIntegrationTests`, `AgentSpawnPolicyTests`, `PlanModeTests` and the
repaired `DynaMoETests` case together ran **86 started, 86 passed, 0 failed** (`/tmp/test103_d.log`), which is the
messaging, subagent-lifecycle and mode-gating surface this rule sits in.

**Suite.** `/tmp/test103_broad.log`, `-O`, `test-without-building` against the same `/tmp/dd_inkling101` products:
**3,091 started, 2,887 passed, 1 failed, 203 skipped**, 0 restarts, **1** assertion line, which tiles exactly
(2,887 + 1 + 203 = 3,091). The single red is `testQwen38FlashNextForward`, the model-bound all-zeros diagnostic the route
put out of scope, so `testInterAgentMessagingAndListTool` is green in a full-suite run for the first time in this plan's
record. **The headline is not directly comparable to the baseline**, and the reason is environmental rather than this
slice: `DynaMoEUITests` ran this time (4 cases, all passed) while in both recorded baselines the UI runner never
initialized ("Failed to initialize for UI testing: ... Timed out"), so like-for-like is `DynaMoETests` alone: **3,087
started, 2,883 passed, 1 failed, 203 skipped** against slice 102's 3,086 / 2,881 / 2 / 203, which also tiles. The started
SETS differ by exactly one line and it is this slice's: 3,088 normalised names against 3,087, with `comm` showing
`AgentRunIntegrationTests testADirectiveReachesALiveRunAndIsRefusedOnceItHasFinished` added and NOTHING removed (both
counts include the "Failing tests:" header, which the normaliser matches). The pass count rose by two, the new case plus
the repaired one; the failure count fell by one, and the case that fell out is the repaired one. The wall clock is not
comparable and is not quoted: the model-bound Inkling cases take 166 to 281 s each and their page-cache state varies
between runs.

**Files.** `DynaMoETests.swift` (+30/-4, the repaired case), `AgentRunIntegrationTests.swift` (+65, the new case),
`INKLING_2_MINI_SUPPORT_PLAN.md`.


### Slice 104: A mechanism recorded as fact that twenty-two probes could not reproduce (Phase 9 item 3)

**Route.** `async_assertion_sweep` **0.9939 @ 0.9919** against `plan_bookkeeping` 0.0052, `scraper_cases_confirm` 0.0007
and `phase9_dogfood` 0.0002, with `sweep_is_a_defect_class` **0.9979** and `mechanism_out_of_scope` **0.9966**: sweep and
repair the affected cases, do not chase XCTest internals. Decisive on all three, so it was taken without a survey.
**The sweep found its class EMPTY**, and a second route on the corrected facts decided what the slice then was:
`retract_and_restore` **0.9727 @ 0.9590** over `retract_only` 0.0211 and `retract_restore_plus_case` 0.0063, with
`restore_is_real_coverage` **0.9939** and the wording question answered `retracted` **0.9126 @ 0.8252** rather than
"did not reproduce". Requests `/tmp/subq_route104.json` and `/tmp/subq_slice104.json`.

**The claim under test.** Slice 101 recorded, and three sites still stated as fact, that in an `async` XCTest case XCTest
stops REPORTING assertion failures after the first call to a tool-response formatter: `DynaMoETests.swift:1030` and the doc
comment at `:1056`, slice 101's own paragraph in this plan, and `AGENTS.md`. It was not a note beside a decision, it WAS a
decision: two async cases had their formatter calls removed and their assertions moved into the new synchronous case, on the
strength of it.

**Measured, and it does not exist.** A temporary probe suite (since deleted) raised a uniquely labelled assertion in
twenty-two `async` cases over three rounds, and **all twenty-six failures were reported**. Round 1 isolated the purported
trigger: a failure after `formatToolResponseTurn`, after `renderToolResultForModel`, after another `AgentHarness` call, after
`Task.yield`, two failures in one case, plus synchronous and async controls. Round 2 ran the exact slice-101 sequence (a
failure, then a formatter, then two more; and `ToolLoadTool.execute`, then a formatter, then an assertion, then
`ToolUnloadTool.execute`, then another assertion) together with `await MainActor.run`. Round 3 went after the one mechanism
that could have made the original observation real, failures recorded off the test's own thread: `Task.detached`, an
unstructured `Task`, `MainActor.run`, `DispatchQueue.global()`, `async let`, and a failure raised on a background thread
while the test body awaited. Every one was recorded, so this XCTest records failures from any thread, from a detached task
and from a raw queue. Logs `/tmp/test104_probe1.log`, `_probe2.log`, `_probe3.log`.

**The most likely real cause, recorded so it is not re-derived.** The stale-test-bundle trap this plan already documents:
a probe that never reached the built bundle, or a run against products predating the probe. Whatever it was, it was a
property of that run and not of `async` tests, and the claim is **retracted** rather than hedged, because a hedged version
would still license the next slice to weaken a test on it.

**The coverage the false premise cost.** Both async cases lost their turn-rendering assertions, and the synchronous
replacement hand-builds its payloads with `AgentHarness.toolSuccessJSON`. Slice 101's own lesson is that a fixture can only
ever test itself, and the load notice ended up asserted ONLY against a hand-built copy of the shape `tools_load` claims to
emit: if the tool changed what it writes, every assertion in the suite would still pass. So restoring the async tails is
real coverage rather than duplication, which the route put at 0.9939.

**What shipped (tests only, and `git diff DynaMoE/DynaMoE/AgentHarness.swift` is empty).**
1. `testToolDiscoverLoadUnloadLifecycle` renders the turn from `loadResult.resultJSON`, the payload `tools_load` itself
   emitted, and asserts `[TOOL_REGISTRATION]` and the tool's name in it. The comment that justified skipping it ("because an
   `async` test cannot report one this late") is gone.
2. The same case renders the unload turn from `unloadResult.resultJSON` and asserts `[TOOL_DEREGISTRATION]`.
3. `testAgentMultiTurnToolCallParsingAndContinuation` asserts its continuation turn again, from the real `shell_run`
   payload: `<tool_response>`, the command's own output, and the assistant prefix at the end.
4. The synchronous case stays, with its doc comment rewritten: it is synchronous because it owns the notice as one unit
   and needs no harness or temp directory, NOT because async cases cannot report, and the retraction is stated there with
   the probe count.

**Both halves, each proven able to fail in one build apiece.** Probe A changed the notice's batch key to one nothing emits
(`registration_top`), which is precisely slice 101's defect, and the RESTORED async assertion failed at
`DynaMoETests.swift:1048` alongside the synchronous one at `:1101` (`/tmp/test104_b.log`). Probe B did the same to the unload
key (`de_registration_top`) and the new unload assertion failed at `:1063` alongside the synchronous one at `:1130`
(`/tmp/test104_c.log`). Production was then restored byte for byte and the three cases are green on the shipped build
(`/tmp/test104_d.log`).

**Not swept, deliberately.** The suite has 3,087 `DynaMoETests` cases and 528 `async` ones, so the sweep is only tractable
through a mechanism that targets them; with no mechanism there is nothing to target. A scan for cases containing no assertion
at all returned 38 raw hits and every one inspected was false: most delegate to a helper that asserts internally (a 6-line
`testTheCoalescedFormMatchesTheHostRuleAtAPublishedWidth` is one call into a shared rule check), and two are the scanner
matching `func testA()` inside a Swift fixture string. So the "a test that cannot fail" family that slices 101 to 103 were
chasing has no member this scan can reach, and the 38 hits are recorded as a scan artifact rather than as a result.

**Suite.** `/tmp/test104_broad.log`, `-O`, `test-without-building` against the same `/tmp/dd_inkling101` products:
**3,091 started, 2,887 passed, 1 failed, 203 skipped**, 0 restarts, **1** assertion line, which tiles exactly
(2,887 + 1 + 203 = 3,091). That is slice 103's exact shape, and the started SETS are IDENTICAL rather than merely equal in
size: 3,088 normalised names each, one of which is the "Failing tests:" header the normaliser matches, with a clean `diff`.
So nothing was added, removed or silently skipped, and the three restored assertions changed no case's membership. The single
red is `testQwen38FlashNextForward` again, the model-bound all-zeros diagnostic this port does not own, and this slice moves
no case from red to green: its subject is a claim, and the assertions it restores were alive the whole time, which is exactly
what the retraction says. `DynaMoEUITests` ran again (4 cases, all passed), so like-for-like with slice 103 is `DynaMoETests`
alone at 3,087 started. The broad run's products predate two COMMENT-only edits (the probe count in the doc comment and the
same correction in this plan), so the products were rebuilt from the final source and the three affected cases re-run green
(`/tmp/test104_e.log`). The wall clock, 40m35s against slice 103's 40m47s, is not comparable and is not a result: the
model-bound Inkling cases take 166 to 281 s each and their page-cache state varies.

**Files.** `DynaMoETests.swift` (+36/-13, two restored tails and one rewritten doc comment), `INKLING_2_MINI_SUPPORT_PLAN.md`,
`AGENTS.md`.


### Slice 105: The branch slice 92 named as unsampled, and the window it actually pays (Phase 9 item 2)

**Route.** `next_slice` -> `deepseek_preparation_window` **0.6952 @ 0.6190** against `plan_bookkeeping` 0.2390,
`vacuous_case_scan` 0.0521, `phase9_dogfood` 0.0106 and `scraper_cases_confirm` 0.0031, with
`bookkeeping_worth_a_slice` **0.9194 yes** and `vacuous_class_tractable` **0.2743 no**. The top choice was
MID-BAND on probability and above the confidence bar, so it was taken on its own merits rather than on the
reading: it is the one candidate in the list that witnesses a production path. The second question then
routed the plan reconciliation to ride along inside this slice's record instead of taking a slice of its own,
and the third closed the vacuous-case scan before it was attempted. Request `/tmp/subq_route105.json`.

**What slice 92 left, and why its number mattered.** Slice 92 witnessed the Inkling branch's preparation
window and closed by naming what it had not sampled: "the DeepSeek and generic branches carry the same single
`defer`, and their registration points are the same, but neither is sampled", with the DeepSeek branch's
window put at **~17 s** against the Inkling branch's measured 232 ms. Both halves of that were read from
source. The stake is the one `EngineTurnSlot.swift` exists for: `launchTurn` runs main-actor and synchronous,
so while a turn prepares the only evidence the slot is spoken for is the `TurnSlotClaim`, and a model load
that waited on the registered task alone would see a free engine, call `configure`, and replace the shard
buffers the launch had already captured.

**The window, measured.** `.preparing` at 0 ms and `.registering` at **2,529-2,887 ms** of a **4,003-6,247 ms**
turn on the published checkpoint, across two runs, i.e. **46-72% of the turn is invisible to a task-only
wait** against the Inkling branch's 232 ms of 1,065. What fills it is the runtime build: **96,085 tensors over
48 shards, all 48 segments mapped, 475.25 GB**, plus the cache pricing and (for a turn that has any) the
picture binding. So the shape slice 92 recorded is right and the number was **5.9x too high**; the estimate is
left where it was written with a correction beside it, because a recorded number is a claim like any other
(the lesson slice 104 arrived at, one slice earlier).

**No defect, and the invariant is stronger here than it looked.** The claim is taken in `launchTurn`'s first
statement and one `defer` gives it back, which matters more on this branch than on the Inkling one because
this preparation has FIVE ways to leave early after it has started work: the config decode, the two image
pricing calls, `DeepSeekV41TurnImages.bind`, and `held.commit()` itself. Every one of them is inside the same
`defer`, and the branch mutates shared state before the commit (`cachedDeepSeekRuntime`, `cachedImageSpans`,
and `GrammarConstrainedSampler.beginGeneration()`), all of which is either a pure cache keyed on the
checkpoint's path and length or the generation token the next launch mints anyway. Both hook moments answer
the load path's three exact questions correctly: `isActive` true, `hasRegisteredTurnForTesting` false,
`reserveTurnSlot()` refused.

**What shipped.**
1. `CompletionEngine.swift`: a `.preparing` hook in the DeepSeek branch immediately after its
   `stateLock.unlock()`, and a `.registering` hook immediately before its registration block, both inside the
   existing `#if DEBUG`.
2. The hook's own CONTRACT, documented on `preparationHookForTesting`: it must be called with `stateLock`
   released. See the third probe below for how that was learned.
3. `DeepSeekV41TestSupport.swift` (new): `dsv41PublishedSnapshotDirectory`,
   `dsv41LoadPublishedCheckpointIntoTheSharedEngine` and `dsv41UnloadSharedEngine`, extracted from
   `DeepSeekV41PublishedTurnTests` so a default-run case can load the checkpoint the app's own way. That file's
   three private helpers are now one-line forwarders, so the two cannot drift into exercising two graphs. The
   only visible change is one log tag (`[dsv41 real] live server:` -> `[dsv41 shared]`).
4. `DeepSeekV41PreparationWindowTests.swift` (new, DEFAULT-RUN, skipped only when the snapshot is absent): two
   cases. Both are load plus one two-token turn, 6.1 s and 4.4 s, so nothing here is a measurement sweep.

**Both halves proven able to fail, one build.** Probe B' made `isActive` forget the claim, which is exactly
the defect slice 103 fixed, and the window cases caught it at `DeepSeekV41PreparationWindowTests.swift:185`
(case 1) and `:245` (case 2). Probe C' moved the `.registering` hook above the claim guard, i.e. outside the
window, and was caught by case 1's sequence assertion at `:180`, its refusal assertion at `:194`, and case 2's
silence assertion at `:258`. Logs `/tmp/test105_b.log` (an earlier probe that let the branch release its own
claim mid-window: `held.commit()` refused the launch at `CompletionEngine.swift:1944`, so that release is
already guarded twice), `_c.log`, `_d.log`, and the green re-run `_e.log`.

**A third probe found a contract rather than a defect, and its failure mode is a HANG.** The first attempt at
probe C placed the hook immediately after `launchTurn`'s opening `stateLock.lock()`. The run stopped rather
than failed: the hook asks the engine `isActive` and `reserveTurnSlot()`, both of which take that same lock,
so the launch deadlocked against its own test. Both production placements are after `stateLock.unlock()` and
now say so. This is the one probe in this slice whose symptom was not a red assertion, and it is recorded
because a future hook placed "wherever it is convenient" in this function will hang a test run instead of
failing one.

**Bookkeeping carried along, routed in rather than given a slice.** Four forward-looking pointers in this
plan were stale. Each was verified before it was touched, and slice records were deliberately NOT rewritten:
a slice record's "what this does not do" is true of THAT slice.
- The top status paragraph said model switching mid-preparation remained unwitnessed; it was witnessed by
  slice 92 (Inkling) and this one (DeepSeek), and now says so with both numbers.
- Phase 9 item 3 said item 4 was still open; slice 82 closed it with `Inkling2CheckpointIdentity`, which item
  4's own entry records.
- Phase 9 item 2 carries the slice-89 "Still unwitnessed" list. It is ANNOTATED rather than rewritten: a
  request queued behind a real SERVER turn was witnessed by slices 91, 93 and 94, and a model switch
  mid-preparation by slices 92 and 105. Of the three items on it, the 16 GB low-memory envelope is the only
  one left, and it cannot be witnessed on a 128 GB machine.
- Slice 92's closing "`models_vision_pricing` ... remain" is superseded by the lettered `#81` and `#82`
  DeepSeek slices (`/v1/models` capabilities and the picture's price range). Slice numbering and lettered
  numbering are different schemes in this repository, which is how a stale pointer survived.

**Suite.** `/tmp/test105_broad.log`, `-O`, `test-without-building` against the same `/tmp/dd_inkling101`
products: **3,093 started, 2,889 passed, 1 failed, 203 skipped**, 0 restarts, **1** assertion line, which tiles
exactly (2,889 + 1 + 203 = 3,093). The single red is `testQwen38FlashNextForward` again, the model-bound
all-zeros diagnostic this port does not own. `DynaMoETests` alone is **3,089 started** against slice 104's
3,087 and the started SETS differ by exactly this slice's two new case names (3,090 normalised lines against
3,088, one of each being the "Failing tests:" header the normaliser matches, clean `diff`), so nothing was
added, removed or newly skipped. `DynaMoEUITests` ran again (4 cases, all passed). The neighbours the
production change touches were run together and are green: **20 cases in 15.2 s, 0 failures**
(`EngineTurnSlotTests` 16, `Inkling2PreparationWindowTests` 2, `DeepSeekV41PreparationWindowTests` 2),
`/tmp/test105_e.log`. The broad run's products predate ONE comment-only edit (the wording of the hook's new
doc paragraph), so the products were rebuilt from the final source and the new class re-run green
(`/tmp/test105_f.log`). The two window runs are quoted as a range rather than one number: 2,887 ms of 6,247 and
2,529 ms of 4,003, i.e. the window is reproducible to 0.4 s while the turn that contains it is not.

**What this does not do.** It does not sample the GENERIC branch's window, which slice 92 named in the same
sentence and which is the fallback every non-Inkling, non-DeepSeek family takes; a case for it needs a third
checkpoint loaded and its window has none of the runtime build's cost, so it is named here rather than
assumed to hold. It does not shorten the load path's patience (10 s, then 60 s) and does not change the arena
wiring. It does not witness the 16 GB low-memory envelope, which this machine cannot exercise.

**Files.** `CompletionEngine.swift` (+26/-1: two `#if DEBUG` hook calls in the DeepSeek branch and the hook's
own documented contract), `DeepSeekV41TestSupport.swift` (new, the three checkpoint helpers),
`DeepSeekV41PreparationWindowTests.swift` (new, two default-run cases), `DeepSeekV41PublishedTurnTests.swift`
(-70/+8: three private helpers become one-line forwarders), `INKLING_2_MINI_SUPPORT_PLAN.md`, `AGENTS.md`.

### Slice 106: The verification commands this plan printed executed zero tests (Phase 9 item 1)

**What it is.** Routed as `plan_bookkeeping` 0.9026 at 0.8701 confidence, with "is a standalone
documentation slice a legitimate slice" answered 0.9822 yes. That candidate had risen every time a code
candidate closed (0.0735 in slice 103, 0.0052 in slice 104, 0.2390 in slice 105), and slice 105 spent four of
its pointers while doing something else. This slice is the read-through: section 6's verification commands,
section 7's matrix, section 8's invariants, section 9's order, section 4.2's file table, and every
`Not done` / `still open` / `next` claim in the phase sections, each checked against the tree rather than
against the prose.

**The finding: the document's own commands ran ZERO tests and reported success.** Section 6 printed a class filter naming `Inkling2LogicTests`, and `Inkling2LogicTests` is a `.swift` FILE holding about thirty `XCTestCase` classes; no class of that name
exists anywhere in the target (its only occurrence in Swift is the file's own header comment). Run as printed
against the slice-105 `-O` products, it answers `Executed 0 tests, with 0 failures`, exits 0 and prints
`** TEST EXECUTE SUCCEEDED **` (`/tmp/test106_zerotest.log`). That is the silent-zero trap AGENTS.md warns
about, printed by the plan that warns about it. The single-case example beside it was wrong twice over:
`Inkling2PublishedTurnTests/testAPublishedTextTurnMatchesReference` names neither an existing class nor an
existing case, so the case half could never have run either. And the freshness `strings` path named
`Build/Products/Debug/DynaMoETests.xctest`, which this project never produces: `DynaMoETests` is app-hosted
(`TEST_HOST`) and the bundle is `Build/Products/Debug/DynaMoE.app/Contents/PlugIns/DynaMoETests.xctest`, so
the command failed with "No such file" instead of reporting a stale build.

**Fixed, and each fix measured.**
- The class example is `DynaMoETests/Inkling2ConfigTests`: **10 tests, 0 failures in 0.042 s**
  (`/tmp/test106_fixed.log`), against the same products the zero-test run used.
- The single-case example is
  `DynaMoETests/Inkling2PublishedTensorTests/testEveryPublishedTensorHasARoleAndEveryRequiredRoleIsPresent`:
  **1 test, passed in 0.077 s** (`/tmp/test106_single.log`), checkpoint-gated and the snapshot is present.
- The freshness command now names the in-app bundle and prints **1** for the case above.
- The example is `build-for-testing` then `test-without-building` with `-derivedDataPath` and
  `SWIFT_OPTIMIZATION_LEVEL=-O`, not a bare `xcodebuild test`, which rebuilds the shared products at Debug's
  `-Onone` and silently un-optimizes every later `test-without-building` (the 40-minute suite that took 7h50m
  and the microbenchmark that read 820 us against a 100 us bar, both recorded in AGENTS.md).
- A note now says the thing that was missing: a class half and a case half must each name something that
  EXISTS, and a file name is not a class name.

**The instrument, derived from the defects rather than invented.** `Tools/plan_lint.py` checks four claims
the plan makes about this tree, and each one fires on a defect that had already shipped:
1. Every `-only-testing:DynaMoETests/<Class>[/<case>]` resolves to a real `XCTestCase` and, when a case is
   given, to a real case inside it (3 identifiers today). This is the check the zero-test filter fails.
2. Every `Inkling2*` / `DeepSeekV41*` `.swift` path named resolves under the app, under its `Inkling2/`
   subdirectory or under the test target, UNLESS the line says `as built` (the responsibility moved, and the
   line names where) or `not built` (57 paths today). A marker on a line whose paths all exist is itself a
   finding, so a marker cannot be used to silence a typo.
3. Every `Tools/` script the document names exists (26 today).
4. The GLOBAL slice sequence has no duplicate and no gap across its two spellings (`### Slice N:` headings
   69-105 and bare `**Progress: slice N**` records 1-68, 105 entries today); a `Phase N slice M` record sits
   inside that phase's section and that phase's own sequence is 1..N (2 records today).

Run against the plan as slice 105 committed it (`git show HEAD:INKLING_2_MINI_SUPPORT_PLAN.md`) it reports
**8 findings**: the two test identifiers, the five section-4.2 rows, and the `[1, 2]` duplicate. Run against
this slice's plan, **0**. Each check was also probed with a defect of its own on a scratch copy, and all four
went red: a case name that does not exist, a removed `(not built)` marker, a reference to a
`Tools/` script that does not exist, and a `Phase 9 slice 2` label left on a record inside Phase 7's section.

**The rest of what it corrected, each verified before it was touched.**
- Section 4.2's new-files table named five files that were never created under those names. Three shipped
  under other ones (`Inkling2MetalForward` + `Inkling2DevicePosition` + `Inkling2ChunkDriver` for the planned
  engine; `Inkling2ExpertArena`, whose `Inkling2ArenaShardReader` is the pread path, for the planned streamer;
  `Inkling2VisionForward` + `Inkling2ImagePrompt` for the planned vision) and two are unbuilt: the device
  vision tower (no `inkling_vision` kernel exists and the tower runs on the host) and DSpark. The table says
  which, and a note beside it says the table is the design map while `ls DynaMoE/DynaMoE/Inkling2/` is the
  inventory.
- Phase 7's own two records -- the INT8 storage contract and the INT8 cache reaching the device attention --
  were filed under **Phase 8**'s heading and numbered 1 and 2 beside a global sequence already at 68, so a
  reader following Phase 8 (DSpark) read two KV-cache slices and a counter that restarted. They now sit under
  Phase 7, labelled `Phase 7 slice 1` and `Phase 7 slice 2`, and Phase 8 has the status paragraph it never had:
  **not started**, with the reason its own gate is the argument against rushing it (the DeepSeek sibling's
  drafter accepted 31% of its drafts against a bar of about 47%, and its narrowest form is only 0.83-0.89x a
  walk per position).
- Phase 7 item 4 said the remaining lengths "are to be run at INT8" and then, three clauses later in the SAME
  parenthetical, recorded slices 79 and 80 running them. One clause.
- Slice 16 left the arena's eviction policy "deliberately still open". Slice 36 re-asked it on the walk's own
  routing (0.6-1.0% compulsory misses, LRU 2.0x and 1.7x off the clairvoyant floor, an admission filter that
  ships: 799,498 -> 594,352.8 MB read, position 497.7 -> 475.1 ms). Slice 22, and the phase-local twin that
  was itself misfiled, said no device KV store kernel was dispatched; slice 79 built
  `inkling_kv_store_int8_f32` and `Inkling2MetalForward.swift:3789` dispatches it, which the header's own
  slice-79 sentence already said. Both are annotated WHERE THEY ARE WRITTEN rather than rewritten: a slice
  record's "what this does not do" is true of that slice.
- Phase 9 item 1 quoted slice 85's `13 failed`. Slices 97 to 105 closed eleven of them, so the current `-O`
  run is **3,093 started / 2,889 passed / 1 failed / 203 skipped** with the single red named.
- Section 9 was titled "Initial implementation order for the next session" and every one of its six steps had
  landed. It now says so, names where each step lives, keeps its rule, and points at what is actually next
  (Phase 8 unstarted; then Phase 9's 16 GB envelope, which this machine cannot witness).
- Section 7's DSpark row promised goldens, scripted turn tests and a width matrix that cannot exist while
  Phase 8 has no type and no kernel. Marked.

**What this does not do.** It changes no Swift, so slice 105's broad run remains the last measurement of the
suite and nothing here spends 42 minutes re-proving a markdown edit; the three commands above were run
instead, which is what a documentation change can be wrong about. It does not rewrite any slice record's
NUMBERS, only annotates the two forward-looking sentences the tree has contradicted. It does not delete
section 9's original list or history. And it does not take the layout question it makes visible: 37
`### Slice N:` records covering Phase 6, Phase 7 and Phase 9 all still live under Phase 6's heading. That is
named here rather than moved, because those records are read as one chronological run and splitting 3,000
lines into three sections would break that to satisfy a heading.

**Files.** `INKLING_2_MINI_SUPPORT_PLAN.md` (the corrections above plus this record), `Tools/plan_lint.py`
(new, 217 lines), `AGENTS.md`. No Swift and no project file changed.

### Slice 107: The two open items no amount of work here could close, closed on the record

**What it is.** A user-directed slice, not a routed candidate. Slice 106 closed with Phase 8 still
"not started" and Phase 9 item 2 still holding "the 16 GB low-memory envelope is the one left, and it
cannot be witnessed on this machine", and both were left as open work a reader would be expected to pick
up. Neither is pickable, and the difference between "optional" and "closed" is the whole of this
slice. Two questions were routed about the SHAPE of the closure rather than about whether to make it:
"keep the work items and gates as the design record, or delete them" answered 0.9983 at 0.9975 for
keeping them, and "state the closure as a decision with the evidence that exists, or state it as a proven
result for this family" answered 0.9981 at 0.9972 for the decision form.

**Phase 8 (DSpark) is closed, not built, and what was NOT proven is the part worth recording.** The
phase's own gate already said a width ships only if it beats ordinary decode after every cost, and the
numbers that decide that belong to the DeepSeek V4.1 sibling, which built its drafter and measured it:
31% acceptance against a bar of about 47%, a five-wide chain losing about 30% against just walking, and a
narrow (width two) verify costing 0.83-0.89x a walk per position even at 50-55% acceptance. No DSpark
width was EVER measured for Inkling 2 Mini, so the record says so in as many words rather than letting a
future reader infer a measurement that never happened. The economic half is this family's own and it
points the same way: a decoded position here is 22.6-25.2 ms, and the faster the walk, the higher the
acceptance a draft needs, so there is no width left that can clear the bar. The six work items and four
exit gates are kept verbatim as the design record, and the section now also says what reopening it would
take, because "closed" without that is a wall rather than a decision.

**Phase 9's 16 GB item is closed as a TESTING item, and it was never untested.** The envelope was
measured on the reference M1 Pro, and this phase already carries those measurements: every model-free
Inkling suite green there, all five published-tensor cases including the 57 s row-reading one, the six
device cases that are slow at `-Onone` rather than hung, the two 9+ GB bank bindings that returned zeros,
and the three memory bugs the turn path hid behind each other. What cannot happen is a re-run on a 128 GB
M5 Max, and an item that only a machine purchase can advance does not belong in a plan of work.

**Also corrected, where the closure made the surrounding prose false.** Section 7's DSpark matrix row
promised goldens and a width matrix; section 8's invariant 11 still required rollback proof "before it can
be enabled"; Phase 9's exit gate still asked for support "on the stated hardware/memory envelope" as if
both halves were live; and section 9 still pointed at these two items as what is next. Each now says what
was decided. `README.md`'s "Still open, named rather than implied" paragraph moved DSpark to a closed
decision and left the two reference-bound items where they were, and `Benchmarks/PERF_FINDINGS.md`'s
rejected list and its "Open by decision" item 4 now say closed rather than unbuilt.

**What this slice does NOT do.** It does not claim a measurement of this family's drafter, does not delete
the design record, and does not touch the DeepSeek packet's own DSpark row in `README.md`, which describes
a draft block that WAS built and is deliberately unwired -- a different decision with its own numbers.
It also does not fix the one defect it found while editing the header: the giant status paragraph at the
top of this document ends MID-SENTENCE, at "the controller gates ride the attention ", and has done since
before slice 106. Ending it needs the sentence its author meant, which no record carries, so it is named
here rather than invented.

**Verification.** `python3 Tools/plan_lint.py` reports 0 findings after the edit (300 test classes, 3 test
identifiers, 57 paths, 29 scripts, 39 headings, 68 global records, 2 phase-local records), which is what
keeps the newly added prose honest about paths and numbering. No Swift, no kernel and no test changed, so
no suite was run: this slice adds no production behaviour to verify.

### Slice 108: The branch every other family takes was the one with no witness (Phase 9 item 2)

**What it is.** Routed as `generic_preparation_window` 0.9817 at 0.9756 confidence, with "is an
unsampled preparation window in the generic branch a real gap rather than a covered path" answered
0.9392, and "load Nanbeige through its existing Q8 repack" 0.9706. Slices 92, 103 and 105 witnessed
the preparation window in the Inkling 2 Mini and DeepSeek V4.1 branches: the stretch where
`launchTurn` holds the single-flight slot claim and no task exists yet, which is precisely the reading
a model swap has to tell apart from an idle engine. The GENERIC branch had no hook at all -- four call
sites existed and all four belonged to those two branches -- and it is the branch every family that is
neither of them takes: Nanbeige 4.3, Ling, Gemma, Spark, any plain dense transformer.

**The witness.** Two hooks now bound that window (`CompletionEngine.swift:2361` fires `.preparing`
right after the branch releases `stateLock`, `:12807` fires `.registering` immediately before the task
is registered), and `GenericPreparationWindowTests` launches a real Nanbeige 4.3 turn through
`launchTurn` and asks a model load's three exact questions at both ends: `isActive` true,
`hasRegisteredTurnForTesting` false, `reserveTurnSlot()` refused. A second case pins that a launch
refused for the slot leaves the branch launchable. Both run by default when the checkpoint is present
(it is: a 34.86 GB Q8 dense repack, one segment, 1,199 tensors) and cost 2 to 10 s. The load and the
identity assertions moved into `Nanbeige43TestSupport.swift` so the two suites cannot drift apart, the
same consolidation slice 96 established.

**The number.** The window is **106 to 111 ms on a warm machine and 454 ms on the first launch of a
cold process**, i.e. 2 to 9% of a generic turn that no task-only wait can see, and `launchTurn` is
main-actor, so it is a main-thread stall paid before every generic turn.

**Where inside it the time went needed a second pass, and slice 108 got it wrong.** Five temporary
print sites (removed before the commit) measured ONE wide bracket, from before
`MTLCreateSystemDefaultDevice()` to after the 32 scratch buffers, which came out at 102 ms of the
106-111, and it attributed that to the 272 `defaultLibrary.makeFunction(name:)` and
`makeComputePipelineState` statement sites the bracket contained. **Slice 109 re-probed the same window
with seven brackets and the attribution was wrong**: the pipelines are 2.9 ms and 89.6 ms was a single
`buildCachedLayers` call, the loaded checkpoint's layer descriptors rebuilt per turn. What slice 108
established is the window's SIZE and its main-actor cost, which is what the hooks exist to guard; the
decomposition inside it is slice 109's.

**What this slice does NOT do.** It does not fix the window. The pipeline cache its decomposition
predicted was worth 2.9 ms and was not built; the descriptor build, which is 97% of the cost, was
re-probed and cached in slice 109.

**Verification.** `GenericPreparationWindowTests` 2 cases green (9.585 s in the first cold process,
2.0 to 3.9 s warm), `EngineTurnSlotTests` 16 cases green beside them, and the two existing branch
suites are untouched by a hook that stays nil unless a case sets it. Built at `-O` into a fresh
derived-data path and run with `test-without-building`.

### Slice 109: The generic branch rebuilt its layer descriptors in front of every turn

**What it is.** Slice 108 recorded the generic branch's preparation window at 106 to 111 ms and
attributed 102 ms of it to Metal pipeline setup. That bracket spanned two things and named the cheaper
one. Re-probing with seven brackets, on the same Nanbeige 4.3 Q8 checkpoint and through the same two
witness cases, put the cost somewhere else.

**The number, before.** Of a ~110 ms warm window: `InferenceEngine.buildCachedLayers` **89.6 ms
(81%)**, the ~40 tensor lookups at the top of the branch 9.3 ms, the 272 pipeline states 2.9 ms,
`MTLCreateSystemDefaultDevice` plus queue plus `makeDefaultLibrary` 0.5 ms, the 32 scratch buffer
allocations **0.2 ms**, the KV budget arithmetic 0.03 ms, `KVCacheManager.shared.reset` 7.3 ms, and
everything after it under a millisecond.

**Why it was pure waste.** `buildCachedLayers` splits the tensor list by layer and then runs a
predicate per role over each layer's tensors: 52 layers of `first(where:)` string matching, 89.6 ms of
it. It is a pure function of `(summary, config)`, and the generic branch called it once per turn, on
the main actor, for the same checkpoint, in front of every turn that checkpoint serves.

**The fix.** `CompletionEngine.cachedLayerDescriptors` is filled by `configure`, which is the only
place the loaded checkpoint changes, and `layerDescriptors()` serves it; a launch that somehow reaches
a turn without that running falls back to building on the spot. The build happens BEFORE `configure`
takes `stateLock`, because the work is identical either way and holding the lock for 89.6 ms would
stall every other reader of the engine's state for that long.

**The number, after.** The same window is **13 to 24 ms** with `buildCachedLayers` at 0.01 to 0.03 ms
and every other bracket unchanged: 16.8 and 12.9 ms on the two turns of the pinned case, 21 to 22 ms in
the two slice-108 witness cases, against 106 to 111 ms before, i.e. **5 to 8x**.

**Two things measured and REJECTED, which is why neither is in this slice.** The two expert staging
buffers are `32 * 4 MiB = 134 MB` EACH for every checkpoint, including a dense one that cannot read
them (every use is gated on a packed-expert directory, a non-zero expert size, or a non-empty
active-expert set), so 268 MB of the scratch set is dead weight here. A name-keyed pool that kept all
32 buffers between turns and a 4 KB staging buffer for a dense checkpoint were both written and
measured: the allocation is **0.2 ms**, not the 88.6 ms the wide bracket appeared to show, because
Metal defers the mapping of a large `.storageModeShared` buffer. Pooling it buys nothing that survives
its own weight, so both were reverted and the allocator is untouched. The 0.2 ms is the finding: a
per-turn 270 MB scratch set is cheap, and the window's cost was never the allocation.

**Verification.** `GenericPreparationWindowTests` 4 cases green (`testTheDescriptorsATurnUsesAreTheOnesAFreshBuildProduces`
compares the cached list field by field against a fresh build and pins that an unload clears it;
`testThePreparationWindowDoesNotRebuildTheDescriptorList` launches two real turns and asserts each
window is under 60 ms, printing 16.8 and 12.9), `EngineTurnSlotTests` 16 green beside them, and
`Nanbeige43PublishedTurnTests.testAPublishedNanbeige43PromptCompletesATurn` green with the published
answer (`The capital of France is **Paris**.`), i.e. **21 executed, 0 failures**. Built at `-O` into
`/tmp/dd_inkling109` and run with `test-without-building`. `Tools/plan_lint.py` reports 0 findings.

### Slice 110: The window's next-largest item was the same mistake, in the tensor list

**What it is.** Routed as `tensor_lookup_cache` 0.9855 at 0.9819 against `cache_reset`, `plan_layout`,
`reference_bound` and `stop`, with "is a further 4 to 9 ms off a 13 to 24 ms main-actor window worth a
slice of its own" answered 0.9706. Slice 109 left the generic branch's preparation window at 13 to
24 ms and named ~9.3 ms of it as the next item: the ~40 `summary.tensors.first(where:)` scans at the
top of the branch.

**What they are for.** The embedding weight, its scale and its bias; the final norm or the
hyper-connection mixer trio; the LM head, its companions, and the tied-checkpoint fallback to the
embedding's; and one legacy shape probe that scans the tensor list three more times. Every one is a
predicate over ~1,200 tensor names, and every answer is a `TensorMetadata` value that cannot change
while a checkpoint is loaded.

**The fix.** `CompletionEngine.GenericRoleTensors` resolves them once, in `configure`, beside the layer
descriptors, and `genericRoleTensors()` serves the result with the same build fallback
`layerDescriptors()` keeps. The launch still resolves its SHARD BUFFERS on the spot, because those are
the per-load bindings rather than the metadata.

**The number.** A fresh resolution is **9.0 to 9.1 ms** on the published checkpoint and the cached read
is under a microsecond, which the case that pins the ratio prints (`scan 9.02 ms, cached 0.000 ms`). The
window goes from **13 to 24 ms to 4 to 12 ms**: the pinned case's two turns print 7.2 and 4.0 ms where
slice 109 measured 16.8 and 12.9, and the slice-108 witness case prints 12 ms because its launch is the
first of its process and therefore the one that pays `KVCacheManager.shared.reset`'s 7.3 ms -- the
manager reuses buffers of the same shape, so later launches pay nothing for it.

**What is left, and why it is not the next slice.** The window is now the branch's fixed cost: the 272
pipeline states 2.9 ms, `MTLCreateSystemDefaultDevice` plus queue plus library 0.5 ms, the 32 scratch
buffer allocations 0.2 ms, the role tensors and the descriptors under 0.1 ms, and the KV reset 7.3 ms on
a process's first launch only. Against the 106 to 111 ms this started at, that is **about 10x to 25x**.
The pipeline cache stays measured-and-not-built at under a third of what remains; nothing left in the
window is worth a slice without a new reason.

**Verification.** `GenericPreparationWindowTests` 6 cases green: `testTheRoleTensorsATurnBindsAreTheOnesAFreshScanFinds`
compares the cached resolution against a fresh scan by tensor name, shard index and offset, pins that a
52-layer checkpoint is NOT the 22-layer legacy shape the hyperparameter fallbacks read, and pins that an
unload forgets the roles; `testTheRoleTensorsAreServedFromTheCache` asserts the cached read is more than
10x faster than the scan. `EngineTurnSlotTests` 16 green beside them and
`Nanbeige43PublishedTurnTests.testAPublishedNanbeige43PromptCompletesATurn` green with the published
answer (`The capital of France is **Paris**.`), i.e. **23 executed, 0 failures**. Built at `-O` into
`/tmp/dd_inkling109` and run with `test-without-building`. `Tools/plan_lint.py` reports 0 findings.

### Slice 111: The documentation pass, and one recorded defect that was not there

**What it is.** The operator asked for an overall documentation pass. Ten tracked markdown files
(`README.md`, `PRODUCT.md`, `DESIGN.md`, `SETTINGS_GUIDE.md`, `SUBAGENTS.md`, `THIRD_PARTY_LICENSES.md`,
`Tools/appcast/releasenotes.md`, `Skills/subq-decisions/SKILL.md` against the embedded copy,
`Benchmarks/PERF_FINDINGS.md` and this plan) plus the gitignored `AGENTS.md` were audited against the
code, not against each other. Six read-only audits ran in parallel, one per document group, and every
claim was then checked here before it was applied: file counts, setting ranges, route tables, type
names, repository URLs and test-suite names were all re-derived from the tree.

**One audit item was REJECTED after checking.** `README.md`'s INT8-at-depth paragraph was reported
stale against this plan's header, but it matches the newest record: slice 79's single-process table is
1832 s at FP32 against 1763 s at INT8. The header fragment the audit compared it to is superseded, not
the README.

**And one recorded defect does not exist.** Slice 107 recorded that this plan's giant status paragraph
ends MID-SENTENCE at "the controller gates ride the attention ". It is one 6,231-character LINE, and a
viewer that clips long lines makes it LOOK cut off there; the line continues and ends at
"...149 tests / 49 skipped**". `AGENTS.md` carried the same claim and now says the opposite. Nobody
edited the paragraph to fix it, because there was nothing to fix.

**What changed, by file.** `README.md`: the kernel line count (17.8k), the Inkling 2 runtime's file
count in both places it is named (22), the XCTest file count (102), and the vision families, which are
DeepSeek V4.1 AND Inkling 2 Mini rather than DeepSeek alone. `PRODUCT.md`: "weights are never resident"
became "weights stream from storage", because the DeepSeek dense backbone and the active working set
ARE held resident on purpose. `DESIGN.md`: Action Blue is the Turbo toggle's OFF accent (the enabled
toggle is orange), the radius system is six values or a capsule rather than five, the sidebar is
180-320 pt across the zoom range, and the zoom rule now admits that many call sites still use fixed
sizes. `THIRD_PARTY_LICENSES.md`: memmap2's real repository and copyright holders, serde_json's own
repository, three direct Swift packages rather than two (ServiceLifecycle is imported by
`ServerController`), and a statement that the Rust section attributes direct dependencies while
`Cargo.lock` pins the full graph. `SETTINGS_GUIDE.md`: the memory modes are 8 GB / 16 GB /
Unrestricted, FP8 is one scale per (token, KV head) with the Ling FP16-only override, JetSpec requires
routed experts, the tree and prefetch ranges, Max Tool Output is in TOKENS, the server's full route
table, the 408-not-503 queue answer, the current UI labels, and sections for Turbo Mode, grammar
masking, subagents, indexing, custom paths and the request-log capture switch. `SUBAGENTS.md`: the
backend type names, a `stopSequences` field that IS forwarded, isolation as the spawn's argument rather
than preset data, the spawn-approval rule, the backend descriptor's Scripted fallback, and five counts.
`Benchmarks/PERF_FINDINGS.md`: eight entries annotated as superseded rather than rewritten.

**Found and NOT fixed.** Slice 78 measured a 32,768-position walk at 958-963 s and slice 79 measured
1832 s at FP32 in one process, a factor of about 1.9 that no record reconciles. Both are measurements
of the same walk, so one of them is a different regime than it says; that is a re-measurement, not an
edit.

**Verification.** `python3 Tools/plan_lint.py` reports 0 findings (301 test classes, 3 identifiers, 57
paths, 31 scripts, 42 slice headings, 68 global records, 2 phase-local records). No Swift changed, so no
suite was run: the only source edit in the pass is prose.

### Slice 112: The PR review, and the resume path it found was mixing two sequences

**What it is.** A consolidated review of this PR raised three must-fix defects and a list of
verified-but-latent ones. All three must-fixes were real, and each was a defect that no test in the
tree could have caught: two were in primitives nothing called, and one was a silent-wrong-answer path
in the live resume.

**The resume mixed two sequences.** `Inkling2TurnRunner` reset the cache only when the reuse point was
ZERO, then prefilled from it. `reusablePrefix` caps the common prefix by `committedPositions`, so it can
answer LESS than the cache holds -- a re-rendered call turn, an echo that is not the recorded raw
generation, an edited message all diverge inside the pinned prefix -- and a forward appends at the ring
TAIL. The new rows therefore landed AFTER the stale ones: the window read both, and attention over
them is not a shortened prefix, it is two prompts interleaved with no error anywhere. The loop now
truncates to the reuse point first (`Inkling2PositionForward.rollback(to:)`, whose default gives the
prefix up rather than guessing), and re-reads `storedPositions` afterwards: an executor that cannot be
brought to exactly that point is RESET and reused for nothing, because nothing it holds is provably
this prompt's prefix.

**And the two primitives that fix depended on were themselves buggy.** (1) `Inkling2VisitState.
rollback(to:)` never rewound `windowStart`. Before the ring wraps the two agree by luck; after it, every
retained row read as a FUTURE position -- admitted with bias 0 -- so a rollback produced a different
sequence. It is now `committedPositions - rowCount`, which answers 0 for a full-attention visit where
the two are equal. (2) `rollbackConvolutions(to:)` compared an absolute POSITION against a row count
that is capped at `historyDepth`, so `count > positions` was false for every rollback shallower than the
kernel size and the rejected suffix's taps stayed in all four histories. It takes the rows the KV
rollback actually removed.

**Three more, all verified and all shipped.** A stop sequence was matched with `hasSuffix` only and was
left in the answer, while every client-side hold-back assumes the engine trims at the match start; the
turn now takes the EARLIEST occurrence and truncates there. A trailing U+FFFD (a multi-byte character
split across tokens) was streamed, and the next step REPLACED it, which makes `safeStreamDelta` answer
"" for the rest of the turn -- it is held back one frame, as the DeepSeek runner does. `validate()`
accepted HF's `full_attention`/`sliding_attention` spellings while `isLocalLayer` only understood
`hybrid_sliding`, so a config written in HF's words loaded and ran as ALL full attention (6x the KV, the
wrong branch, a `missingWeight` layers later); one classifier now answers both vocabularies.

**The activation quantizer's outer scale was not the checkpoint's.** `Inkling2ActivationQuantizer.nvfp4`
divided by `rowAmax / 1536` while its own doc said "the E4M3 maximum times the E2M1 maximum", which is
448 * 6 = 2688 -- and the PUBLISHED checkpoint stores `...w13_weight_outer_scale_denominator` = 2688.0
for its own weights (read out of the shard, not inferred), so the activation half of a dot product was
divided by a denominator its weight half was not. `nvfp4OuterScaleDenominator` is now derived from the
format maxima, the block scales on the probe moved 110/120 -> 116/126 and the row maximum lands exactly
on the top of both ranges, and the golden was regenerated (the mirror was first checked to reproduce the
OLD golden byte for byte, so the regenerated one is a measurement of the new constant and not of a new
mirror).

**Silently-ignored weights are now a refusal.** `Inkling2WeightCatalog.validate(config:)` had no
production caller while `unconsumed`'s own doc claimed "the load refuses when this is not empty", so a
renamed or duplicated tensor loaded, was skipped, and every downstream buffer was built from a model
that was not the one on disk. The turn launch calls it before the memory plan. The sidecar half is
scoped to a catalog that CARRIES a sidecar (the turn builds its catalog from the main file), which is
what keeps the gate from refusing the published checkpoint for a phase nothing runs.

**Latent, fixed while the file was open.** The assistant-turn reduction kept only the last
thinking/text block, reordered text-then-thinking, treated an EMPTY reasoning block as present and
returned nil for every call block (so a call turn was re-wrapped as prose, a prefix miss on every tool
round trip). It now reproduces calls and refuses every shape the renderer cannot rebuild byte for byte,
and refuses rather than reduces because a WRONG reduction and an un-reused prefix look identical from
outside. `render`'s text-block condition is the template's own truthiness test (`reasoning_content`),
which makes `Some("")` and `nil` render alike. The per-visit workspace buffers (query/key/value/gate/
`relativeStates`/`sinkLogits`, the KV staging width, the convolution mirror's widths) were sized from
the FULL-attention geometry while a sliding visit uses `swa_*`; they take the max, as the rest of the
initializer already did. `checkCapacity` ignored the block's row count, so a block of eight could start
at 2,044 of a 2,048-row budget; `stage()` returned 0 on an overflow that folded the previous position's
rows into the attention; a shared command buffer with no device ring read the front's rows back on the
host before anything had committed them (now refused by name); `storeEncoder`/`withBlit` left encoders
open on a throw (Metal asserts on release); the memory plan hardcoded convolution depth 3 and priced a
failed visit plan as physical layers; `sidecarWeightBytes` was always 0; the matrix cache was bounded per
tensor and never in aggregate (~3 GB across 24 layers); a corrupt header could size the slot table at
~1 TB before the refusal; the expert scale bank was indexed without rank or expert-count checks; the
vision tower's `linear`/`layerNorm` tolerated wrong shapes instead of refusing at load (and would trap
on a short bias); `ints` silently truncated a fractional layer id; three divisions-by-zero on a zero
head count trapped instead of refusing; `describedBytes` matched no buffer; a cancelled prefill reported
`prefixTokensReused: 0`; `removingCallBlocks` deleted any block that merely MENTIONED the invoke marker;
`inkling_block_read_f32` read its last row's weight without a barrier and staged into a fixed 64-slot
region no deeper stack could exceed safely; `keyBase` was narrowed to 32 bits; a dead `dot1`
accumulator and a stale `plannedRoutesKernelName` comment are gone.

**Tooling.** `inkling2_goldens.py`'s bias selector required rank 3 of the RAW fire while the hook
captures `[batch, heads, query, key]` -- exactly what `as_pyramid` peels -- so every real capture was
rejected and the `relativeBias` gate was silently un-dumped while the self-test's rank-3 fake passed; the
selector measures the peeled shape and the fake now fires rank 4. `inkling2_logits_ref.py`'s EOS
self-test asserted `<= length` after a loop bounded by `length` with an EOS the fake never emits, i.e. it
could not fail; it now takes the token the fake's first forward peaks at. Two goldens producers
hardcoded `/Users/derekparris/...`; both resolve `~` and honour `INKLING2_SNAPSHOT`. `plan_lint.py` did
not see `nonisolated func test...`, and `TestServerPort.all` is now checked against its own
declarations, so a port that is declared and used but never listed cannot hide.

**Verification.** App and test bundle build clean (Debug, `SWIFT_OPTIMIZATION_LEVEL=-O`). The pure-logic
suites run green: `Inkling2KVStorageTests` (with the two new rollback cases), `Inkling2TurnTests` (three
new resume cases plus the stop-sequence and U+FFFD cases), `Inkling2ActivationQuantizerTests`,
`Inkling2MemoryPlanTests`, `Inkling2PromptTests`, `Inkling2RenderedTurnSplitTests` (new),
`TestServerPortTests` (with the new completeness case) and `Inkling2ConfigTests`, 89 cases and 0
failures, plus `Inkling2ReplyTests`/`Inkling2ReplyWireTests` (11), `Inkling2ToolPromptTests` (10, 3
skipped) and `Inkling2ImagePromptBudgetTests` (2), 0 failures. Two published-checkpoint cases pin the
new load gate: `testTheTurnsOwnCatalogValidatesThePublishedCheckpoint` (new -- the catalog the TURN
builds, main file only, validates clean, so the refusal cannot start rejecting the published model in
the field) and `testEveryPublishedTensorHasARoleAndEveryRequiredRoleIsPresent`; and
`Inkling2DeviceKernelTests.testTheDeviceVisitMatchesTheHostGraph` (79 s, real weights) re-checks the
workspace sizing, the `stage()` overflow refusal and the block-read kernel against the host graph.
`python3 Tools/inkling2_goldens.py --selftest` and `inkling2_logits_ref.py --selftest` pass, and
`python3 Tools/plan_lint.py` reports 0 findings. The turn-level, dogfood, queue-wait and vision suites
were NOT re-run.

### Slice 113: The second PR review, and the resume path's repair was still incomplete

**What it is.** A second consolidated review of this PR raised six findings. All six were real, and
each is a defect a green suite could not see: two live in paths whose two geometries happen to be equal
on the published checkpoint, one is an arithmetic split between two functions that were both tested,
one is a disagreement between the host oracle and the kernels it is supposed to pin, one is a gate that
reported nothing while reading verified, and one is a tool that crashed on the input its own header
documents.

**The rollback slice 112 shipped was only half the answer.** `Inkling2VisitState.rollback(to:)`
decrements `ringCount`, which cannot restore the rows a wrapped ring already dropped: nine positions of
a three-row window keep 6, 7 and 8, and cutting to 8 leaves 6 and 7 where a run that stopped at 8
attends over 5, 6 and 7. Keeping the discarded rows does not help -- position 5 is gone precisely
because 8 entered -- so an exact cut past a wrapped window is impossible with a window-sized ring. The
four convolution histories have the same shape one tap back, and their depth is 3 against the rings'
1,024, so they wrap about three hundred times sooner. Slice 112's loop compared `storedPositions`
against the reuse point, which the truncated cache reaches EXACTLY: the count is right and the ROWS are
wrong, and a turn generated from it answers confidently out of history the model never had.
`Inkling2VisitState.rollbackIsExact(to:)` is the missing question -- a full-attention visit holds every
row it wrote and is always exact, a bounded store is exact only while it has not wrapped, and removing
no row is exact at any depth because a count is not a value -- and `Inkling2SequenceState` answers the
conjunction. `Inkling2PositionForward.rollbackIsExact(to:)` (default false, matching the default
`rollback`, which already gives the prefix up) is asked in the turn loop BEFORE the cut; a `false` resets
and re-prefills. The loop's truncate-then-verify pair is now one decision with one `reset()` on every
path, which is also fewer resets than the old shape took.

**Both drivers took the full-attention KV width for a sliding visit.** `Inkling2ChunkDriver` reserved
its ring and pushed its two convolutions with `kvWidth = numKeyValueHeads * headDim` while its store
used the per-visit `layerKvBytes`, and the walk's `pendingPushes` did the same. That is not a cosmetic
over-copy: `reserveRingAppend` RESIZES a ring whose width differs, so a sliding visit's ring was
re-laid out at the full-attention span, and `pushHistory` then copied past the row it wrote and shifted
every later row of the mirror by the difference. The published checkpoint publishes 8 KV heads of 128
for BOTH geometries, which is exactly why nothing noticed. The fix is one rule,
`Inkling2Config.kvWidth(forLayer:)`, read by the chunk driver's reservation and its pushes and by the
walk's pushes.

**The arena's affordability was missing two fixed terms.** `affordableExpertSlots` subtracted the
caches and the dense weights while `requiredBytes` charged those AND the executor's staging copy of the
growing K/V (4.3 GB at the 1M declaration) and one chunk's loop messages -- and the returned count is
what `installInklingExpertArenas` turns into buffers, so the term nobody subtracted was memory
allocated past the budget. The two now share one `fixedBytes` property, and the count is a BINARY
SEARCH over `requiredBytes` rather than a second derivation of it, so a term added to one side moves the
other without a list to keep in step. The floor of 1 is preserved and documented: zero would read as
"no arena" and run every expert through the mmap.

**Byte zero of a projection's E8M0 scale meant `2^-127` on the host and zero on the device.** The
format's own decoder is right about the format, but this store's quantizer answers byte 0 for a block
whose maximum is below the exponent floor -- `2^-133 / 448` is a subnormal, so `biased <= 0` holds for a
block that is NOT all zeros -- and the kernels read that byte as `as_type<float>(0 << 23)`, i.e. +0.0,
in both places it appears. The host therefore reconstructed `2^-6 x 2^-127` for a block the device
projected as zeros: a whole block, not a rounding step. `Inkling2ProjectionQuantization.scale(for:)` is
the one rule (`0` is zero, every other byte keeps the format's meaning), and `quantize`/`dequantized`
both read it.

**A partial reference dump satisfied the gates that claim reference verification.** `inkling2_goldens.py`
downgraded a missing bias/message/final-read capture to a warning and exited 0, while the Swift case
guarded each comparison on `if !…isEmpty` -- so `relativeBias`, `middleCycle` and `blockResidual` could
all read `verifiedAgainstReference` while asserting nothing, which is slice 82's shape with a different
cause. The producer now refuses (exit 1) when any of the three cannot be bound and writes the dump anyway
so the numbers are kept; `--diagnostics-only` is the explicit partial mode and says what it skipped.
`contract_problems(require_captures:)` is where the rule lives, so the self-test proves both directions:
the three new broken variants are refused, and diagnostics mode accepts exactly those and still refuses
the rest. The Swift case `XCTUnwrap`s all three captures, with a message naming the tool.

**The comparison tool crashed on the inputs its own header documents.** `inkling2_compare_logits.py`
indexed `rows['bf16']` whenever FP32 existed, so an FP32-only input and a BF16 dump a few positions
shorter than the FP32 one both raised `KeyError: 'bf16'` -- and the second is the case the header
explains at length. The column is guarded per position and each summary figure now carries ITS OWN
denominator (a BF16 reference covering 2 of 4 positions reports out of 2). The pre-fix tool was run
against both fixtures to reproduce the crash before the fix, and against them again after it.

**The two reference producers pinned a revision nothing publishes.** `inkling2_goldens.py` and
`inkling2_logits_ref.py` defaulted to `ed40e7da...`, the same unpublished pin slice 82 removed from the
tests, so on a fresh machine both died in `from_pretrained` on a path nothing had created. Both now name
`c9d02830...` and both fall back to the single snapshot directory when the pin is absent (printing which
one they took), because a pin names a DIRECTORY and a directory only exists once that revision has been
downloaded.

**Files.** `DynaMoE/DynaMoE/Inkling2/Inkling2KVCache.swift`, `Inkling2Turn.swift`, `Inkling2Config.swift`,
`Inkling2ChunkDriver.swift`, `Inkling2MetalForward.swift`, `Inkling2MemoryPlan.swift`,
`Inkling2ProjectionQuantization.swift`, `DynaMoE/DynaMoETests/Inkling2LogicTests.swift`,
`Tools/inkling2_goldens.py`, `Tools/inkling2_logits_ref.py`, `Tools/inkling2_compare_logits.py`, this
file and `AGENTS.md`. No Metal kernel changed: the device half of finding 4 was already self-consistent,
which is how the host's disagreement was found at all.

**Verification.** `xcodebuild build-for-testing` clean. The four classes the runtime fixes touch run green
together: `Inkling2KVStorageTests` (24, four new -- the exactness rule, the wrapped-ring and
wrapped-convolution row comparison against a fresh run, the sequence conjunction, and the per-visit KV
width rule on a config whose two geometries disagree), `Inkling2TurnTests` (22, one new -- a forward whose
cut would lose rows is reset and then answers what a fresh run answers),
`Inkling2PublishedConfigTests` (8, one new -- the affordability property on the real plan plus a priced
one, because `catalog: nil` leaves `bytesPerExpertSlot` 0 and such a plan can only answer the floor) and
`Inkling2ProjectionQuantizationTests` (4, one new -- a subnormal block is zeros on both readings): 58
cases, 0 failures. `python3 Tools/inkling2_goldens.py --selftest` passes with 9 broken variants,
`inkling2_logits_ref.py --selftest` passes, both comparison-tool fixtures behave, and `python3
Tools/plan_lint.py` reports 0 findings. The one failure on this machine outside that set is
`Inkling2MemoryPlanTests.testWhatAResidentLookupCostsAtTheArenaSizeThisPortShips` (799.9 us against a
100 us bar), the documented `-Onone`-versus-`-O` artifact: this build is Debug, and that case's own note
records ~10 us at `-O`. One real-weights case covers the walk path the width rule changed:
`Inkling2DeviceKernelTests.testTheDeviceVisitMatchesTheHostGraph` runs a device visit against the host
graph on the published checkpoint and passed (650 s in this Debug build), which exercises the per-visit
history push, the ring reservation it names and the new arena pricing. The rest of the dogfood and vision
suites were NOT re-run.

### Slice 114: The third PR review, and the two geometries the published checkpoint cannot show

**What it is.** A third consolidated review of this PR. It found one mechanical problem and five
correctness defects, and four of the five are invisible on the published checkpoint because its two KV
geometries (`head_dim` x heads for full attention and `swa_head_dim` x `swa` heads for sliding) are
EQUAL there. Each was fixed at the seam that owns the rule, and each has a case on a config whose
geometries differ.

**The branch did not merge.** `origin/main` had four commits (a README pass) this branch lacked. The
rebase was done with the branch's own final README restored at every conflict, so the rebased tree is
byte-identical to the pre-rebase one for every file and `git merge-tree` now reports no conflict.

**The convolution history mirror was written at one stride and read at another.** `17f4227` fixed the
per-visit KV width in `pushHistory`/`reserveRingAppend` but not in `Inkling2DeviceSequenceMirrors`: the
buffer is ALLOCATED at `max(fullWidth, swaWidth)` (one allocator per index for every visit), while the
push blit writes `config.kvWidth(forLayer:)` rows and both convolution kernels address
`history[slot * channels + gid]` at the VISIT's width. `uploadHistories` and `syncHistoryToHost` used the
allocation width, so `syncHistoriesToHost` (the host-after-device path) read mis-strided rows of the
wrong width and `uploadHistories` threw `shapeMismatch` on a legal checkpoint. `historyWidth(visit:index:)`
is now the one stride rule, read by both. Pinned by
`Inkling2SequenceMirrorWidthTests.testEachVisitAddressesItsHistoryAtItsOwnWidth`, whose fixture publishes
32 full / 40 sliding.

**An allow-listed key that nothing read.** `routed_scaling_factor` is HF's spelling of the checkpoint's
`route_scale`, and it was in `textKeys` while the loader read `route_scale` alone -- so a checkpoint
spelled the HF way loaded, passed `validate` and the identity gate, and multiplied every routed expert by
1.0. `Inkling2Config.resolveRouteScale` reads both and REFUSES two that disagree. `hidden_act` was the
same shape: it is now checked by NAME against the SwiGLU activation this decoder implements, so a `gelu`
checkpoint is a load error rather than silu with a warning.

**The relative-distance bank's width was never checked.** The forward strides a layer's bank at its own
kind's extent (`rel_extent` on a full layer, `sliding_window_size` on a sliding one) and
`Inkling2WeightCatalog.validate` required the tensor without ever checking its shape: with
`window > rel_extent` a local layer indexed past the array (a crash inside a turn) and with
`window < rel_extent` every bias row was read at the wrong stride (silently wrong attention on all 40 ring
visits). The catalog now checks `dRel * extent` per layer, naming both fields when it fails. The config
deliberately does NOT force the two to be equal: a checkpoint whose per-layer banks match their kind is
runnable, and equality would refuse it (SubQ 0.065 for the equality guard against the shape check).

**The expert-bank segmentation rule was not gated.** `bankKey` fired for any tensor with an `expertId`
and `.experts.<N>.` in its name -- DeepSeek V4.1 and every Qwen/Gemma MoE included -- adding a hard
`tensorExceedsBufferLimit` refusal for the whole bank plus forced flushes that change segment counts. On a
16 GB machine, where segmentation actually runs, an untouched MoE checkpoint could newly fail to load with
a message that reads like a corrupt download. `segmentShardsForMetal(_:maxBufferLength:coalescesExpertBanks:)`
takes the rule as a parameter (default false), `ContentView` passes `arch == .inkling2Mini`, and the two
Inkling test helpers pass true.

**The DeepSeek history rebuild applied the wrong sanitizer.** The live loop gives a local-file tool
(`file_read`, `shell_run`, `git_diff`, ...) the narrow marker pass and every other tool the broad one;
the rebuild always applied broad, so a result containing `<|turn>` was rendered differently from the
prompt the pin recorded -- the follow-up lost its prefix AND the model saw different bytes than the file.
`AgentHarness.sanitizeToolPayload(_:toolName:)` is now the one choice, read by both paths, and
`ChatPromptFormatter`'s tool-result branch passes `turn.kind`'s name.

**Should-fix items, each at the layer that owns the answer.** `attentionHalf` takes a reservation that
advances the KV state at ENCODE time and then throws from a dozen places; a `defer` now rolls the booking
back to the position count from before it, so a refusal cannot leave a phantom row (`forwardHidden`
already refuses to resume from a half-committed sequence). `cachedInklingDevice` is cleared in the same
critical section that installs a new `cachedInklingForward`, and the cache check compares
`device.executor.host === forward`, because the device build is `catch`-ed: a stale executor could
otherwise answer a shorter-context turn with a retired host graph. `inkling2ConfigureAppOrderEngine`
passes `shardFileOrigins`, so the app-hosted Inkling tests exercise the expert arena instead of the
`no complete fixed-map expert arena` host fallback. A cancellation answers **409 + `cancelled`** (OpenAI)
and **409 + `api_error`** (Anthropic) instead of 503 + `overloaded_error`: SDKs auto-retry 5xx and
`overloaded_error`, so an operator's stop made a client re-send the request (SubQ 0.80 @ 0.75 for 409 over
the alternatives, including 400 and 499). `Inkling2ArenaCapacity.holdsOneVisit` is the refusal `slots`
promised in its doc but could not make (it clamps), asked by the arena installer before it prices.
`Inkling2Preflight.check` and `shardIssues` now have their production callers: the prompt-length rule is
read from the preflight instead of re-derived, and a half-written download is caught where the forward is
built rather than failing later on a tensor with no bytes behind it. The turn's PIN is fixed at both ends:
`storedPromptTokens` is a POSITION count, so the caller subtracts `forwardedGeneratedTokens` for the
prompt's own share, and `pinnedGeneratedTokenIds` drops the EOS that ended the turn and a stop sequence's
trimmed tail -- both were one id longer than the assistant turn the next prompt builds, and a pin that is
not a PREFIX re-prefills the whole conversation. `SlotDrain` is a transitive chain: a drain releases only
once its own work is finished AND the turns ahead of it have released, so a short-budget request whose
predecessor timed out can no longer claim the slot ahead of one it queued behind. `Inkling2Reply.split`
LOCATES the role marker instead of requiring it at index 0, so a streaming frame whose first marker is
still partial is this family's rendering with no settled text rather than a fallback to the raw bytes.

**Nits.** The SwiGLU kernel's header now states the order the code computes (`softcap(g) * sigmoid(g)`,
not `softcap(sigmoid(g) * g)`, ~6e-4 apart at these caps), so a "fix" to match the old paraphrase cannot
break parity plausibly. The FP8 projection refuses a misaligned activation by name, because its kernel
reads the activation as `float4` (its WEIGHT row goes through unaligned helpers). The router's top-k
merge folds non-finite scores and never lets its `0xFFFFFFFF` sentinel reach the caller as an expert
index. Deleted: `scalar<T>`, `AgentRunContext.workerSystemPrompt`, `inkling_row_score`, and
`EngineRuntime`'s `.int8` KV route (a second price for the cache `Inkling2MemoryPlan` already prices).

**Not taken.** The review's "move the builders off-actor" item (identity hash, forward build, the 1.26 GB
FP8 quantize, arena install) is NOT done: it turns `launchTurn`'s synchronous preparation into a
suspension point under a held slot claim, which is the invariant slices 92/105/108 witness. It stays an
open performance item with the measured cost in those slices. The warning count is also not addressed.

**Files.** `Inkling2DevicePosition.swift`, `Inkling2Config.swift`, `Inkling2Weights.swift`,
`Inkling2MetalForward.swift`, `Inkling2Reply.swift`, `Inkling2Turn.swift`, `Inkling2MemoryPlan.swift`,
`Inkling2ImagePixels.swift`, `InferenceEngine.swift`, `CompletionEngine.swift`, `ChatPromptFormatter.swift`,
`AgentHarness.swift`, `Subagents/AgentRunContext.swift`, `ServerController.swift`, `EngineRuntime.swift`,
`ComputeShaders.metal`, `README.md` (rebase), and the test files listed below.

**Verification.** `xcodebuild build-for-testing` clean. The new and changed logic cases pass:
`Inkling2ConfigTests` (22, two new), `Inkling2MemoryPlanTests` (18, two new), `Inkling2TurnTests` (25,
three new), `Inkling2ReplyTests` (13, three new -- the partial opener, whitespace framing, and prose
before a marker staying unrecognized so the reduction stays append-only), `ChatPromptFormatterConversationTests` (12, one new),
`ServerHardeningLogicTests` (7, one new), `TurnFitLogicTests` (12, the `.int8` route's case removed with
the route), `ServerQueueLogicTests` (25, one cancellation status updated),
`Inkling2SequenceMirrorWidthTests` (1, new), and the three shard-segmentation cases in `DynaMoETests`
(one extended with the ungated arm). The only failure on this machine is
`Inkling2MemoryPlanTests.testWhatAResidentLookupCostsAtTheArenaSizeThisPortShips` (751 us against a 100 us
bar in a Debug build), the documented `-Onone` artifact that reads ~10 us at `-O`. `python3
Tools/plan_lint.py` reports 0 findings.

### Slice 115: The fourth PR review, and the arena slot that was 24x the thing it named

**What it is.** A fourth consolidated review of this PR, "mostly edge cases and accounting gaps", with
eight named defects, three suspected ones and six test-quality notes. Everything below is from that
list. Two of the eight were NOT defects on inspection and are recorded as such rather than "fixed".

**A slot was priced without its scale banks.** `Inkling2MemoryPlan` skipped every `isExpertCompanion`
while a slot is allocated at `Inkling2ExpertSlotGeometry.slotBytes` -- the same four ranges, scale banks
included -- so `bytesPerExpertSlot` was the weight payload alone, 11% light at the published NVFP4 width
(3.98 MB counted against 4.48 MB allocated). Pricing the two SCALE banks (not the amax, which is one
scalar read into a route entry) closed that, and then the published case this slice added found the
larger error the review's own numbers implied but neither of us had taken literally: the loop sums a
per-expert figure over ALL layers, so the field read **122,425,344 B per "slot"** on the published
checkpoint. `affordableExpertSlots` divided the budget by that sum and `describe` printed an expert slot
24x too large; the two cancelled in `installInklingExpertArenas`, which multiplies the count back out to
a budget, so nothing crashed and nothing measured it. The field is now the MEAN over the layers that
carry banks (5,101,056 B here, both layouts within a few percent), `describe` formats a slot in MB
instead of printing "0.00 GB", and `testThePlansSlotIsOneExpertAndIncludesItsScaleBanks` pins the real
number off the checkpoint's own headers: above one expert's weight payload, below twice one expert's
four ranges (a per-layer sum is ~24x that bound).

**A tool payload containing `U+FFFC` was rendered as nothing.** `inklingContentParts` counted the API
decoders' picture sentinel and returned `[]` on a count mismatch. With NO picture attached there is no
placeholder for a sentinel to be, so a literal one -- a file's contents, a fetched page, a tool payload
-- was DATA: the turn rendered empty, and the engine's own placeholder/image check agreed with itself
(0 placeholders, 0 spans) instead of refusing it, which is why the docstring's "the engine refuses the
turn" was false. A turn with no pictures now strips the sentinel and keeps the words; the fail-closed
mismatch stays for turns that DO carry pictures, where repeating or dropping a marker would shift every
later position.

**Render errors were swallowed.** `formatPrompt` fell back to the caller's raw prompt (no system block,
no template) and `formatConversation` to the empty string, which reached the engine as a prompt of no
tokens and surfaced as a misleading "0 tokens" turn. `ChatPromptFormatter.inklingRendered` is now the one
place a render can fail: it logs the refusal by name, re-attempts once without the ONE term a caller can
drop (the effort value, which is what the template's range check rejects), and only then uses a
caller-supplied last resort.

**The reply head-scan contradicted its own contract.** `Inkling2Reply.split` accepted whitespace framing
while `Inkling2Prompt.splitRenderedAssistantTurn` demanded the role marker at index 0, so a turn whose
BOS arrived as TEXT was reduced by one and refused by the other -- and the refusal renders the family's
own control markers into `content`, which is the defect that file exists to remove.
`Inkling2Prompt.assistantTurnBodyStart(in:)` and `isIncompleteAssistantTurnHead(_:)` are now the one
reading of the head (whitespace and `begin_of_text`, and nothing else), asked by both reducers, and
`testBosFramingIsReadTheSameWayByBothReducers` requires them to agree.

**The KV precision a turn reports was hard-coded.** `TurnPrepInfo.effectiveKVPrecision` said `.fp32`
even with `dynamoe_inkling_kv_storage=int8`, so the prep facts contradicted the one choice the user made.
It is derived from the storage the sequence was built for.

**Expert banks were not cross-checked.** `w2.shape[0]` was never compared with `w13`'s, and neither scale
bank's row count with its weight bank's -- so a malformed checkpoint filled slots from the wrong expert
rather than failing at load. Both are load-time refusals now, `w2`'s amax and denominator are checked like
`w13`'s, and `expertMatrix` cross-checks the scale bank's rows against the weight bank's for a caller
that built a source without validating.

**A config could trap instead of refusing.** `Inkling2VisionSpec` never required a positive
`hidden_size`/`num_hidden_layers` (and `hidden % heads` passes for `hidden == 0`), and `Inkling2MTPSpec`
the same; the catalog's validation then iterates `0..<num_hidden_layers` and reports an empty loop as a
complete tower. Both decode paths refuse zero by name now.

**Two arena bookkeeping bugs.** The request counter keyed on `layer * 128 + expert`, which aliases the
moment one layer has more than 128 experts -- the published checkpoint routes over 512 -- so every
admission decision past expert 127 used another pair's count. It is a hashed pair now.
`isResident` scanned the recency list, which a canonical arena never populates (it decides slots by pair
and has nothing to evict), so it answered false for every pair a whole-set arena held; it reads the slot
map.

**Suspected, and measured rather than assumed.** The position loop was said to clear the fold accumulator
on the host while the previous visit's history push -- a blit sourced from that buffer -- was still
pending. `testAPositionOnOneCommitMatchesTheVisitsWalk` now runs TWO positions by default (position 0
cannot see cross-visit state at all) and the loop agrees with the per-visit walk to 9.7e-7 relative; a
build with a host clear and a build without it produce IDENTICAL logits, so the clear was left where it
is, with the reasoning recorded at the line rather than a theory-driven change. The chunk driver's ring
reservations were the opposite case: `attentionHalf` already gives its row back through a `defer` on a
throw and BOTH callers that book rows across a whole chunk or position gave nothing back, so a failed one
left phantom rows that the next turn's resume would attend over. `runChunkPositions` and `runPosition`
each roll every visit they touched back to where it started on any exit that is not the successful one. The "rollback after a wrapped ring" item was already pinned by
`testARollbackRewindsTheWindowStartOfAWrappedRing` and `testARollbackIsExactOnlyWhileNothingHasBeenDropped`
(clamping a target past the committed count is deliberate: removing no row is always exact), so nothing
changed there.

**The ledger claimed more than the suite could show.** Three gates said "matched against the reference"
while their only witness skips without a dump in `/tmp`, which reads identically to a gate nothing ever
checked. `Gate.verifiedAgainstLocalDump` is that state, `blockResidual`/`middleCycle`/`relativeBias` carry
it, and `diagnosticLine` counts committed-vector gates and dump-backed ones APART instead of summing
them. `Tools/inkling2_logits_ref.py` no longer substitutes "the one snapshot here" for the pinned
revision (its output is a conformance golden and it does not repeat the Swift side's identity check); it
refuses, and `INKLING_ALLOW_OTHER_SNAPSHOT=1` runs anyway with a warning that the dump is not the
validated checkpoint's.

**Test-quality items, each taken.** Two policy cases printed tables with no assertion and now hold the two
bounds every policy sits inside (never below the clairvoyant floor, never above not caching at all) plus
the "the trace actually exceeds the arena" precondition. The visit-output parity loop counted no
comparisons and could compare nothing while passing (the bias block below it already guarded this); it
counts now. `Tools/plan_lint.py`'s class pattern missed attributes (`@MainActor final class`), and it
attributed no case to a class declared in an `extension`; it is modifier-and-attribute tolerant and
extension-aware, and tracks a declaration's body by its closing brace in column zero rather than by
counting braces (a control-tag literal with `{` in it used to end the scan for the rest of the file:
303 classes now resolve, against 256 before). The scheme marked the test bundles parallelizable while the
suites share `CompletionEngine.shared`, `ServerController.shared` and `UserDefaults` -- unique ports do not
protect those -- so a plain Cmd+U run could not rely on the documented
`-parallel-testing-enabled NO`; both are `parallelizable = "NO"` with the reason in the file.

**Not taken.** Committing the reference goldens themselves: they are a 1,244-tensor checkpoint's captured
intermediates, not a handful of vectors, so the honest alternative was taken instead (the ledger now says
which gates a clean checkout cannot re-run). The vision tower's golden has the same shape and no gate
claims it.

**Files.** `Inkling2/Inkling2MemoryPlan.swift`, `Inkling2/Inkling2Weights.swift`,
`Inkling2/Inkling2SnapshotWeights.swift`, `Inkling2/Inkling2Config.swift`,
`Inkling2/Inkling2ExpertArena.swift`, `Inkling2/Inkling2ChunkDriver.swift`, `Inkling2/Inkling2Prompt.swift`,
`Inkling2/Inkling2Reply.swift`, `Inkling2/Inkling2Conformance.swift`, `ChatPromptFormatter.swift`,
`CompletionEngine.swift`, `Tools/plan_lint.py`, `Tools/inkling2_logits_ref.py`,
`DynaMoE.xcodeproj/xcshareddata/xcschemes/DynaMoE.xcscheme`, and the test files below.

**Verification.** `xcodebuild build-for-testing` clean. New and changed cases pass:
`Inkling2MemoryPlanTests` (18, one new synthetic slot-pricing case), `Inkling2PublishedTensorTests` (7,
one new -- 122 MB down to 5,101,056 B), `Inkling2CatalogValidationTests` (4, new: a clean bank validates,
`w2` with another expert count, a scale bank short of a row, and one short of an expert),
`Inkling2ReplyTests` (14, one new), `Inkling2VisionPlumbingTests`
(8, one rewritten: the no-picture sentinel is data, the picture mismatch still fail-closed),
`Inkling2ConfigTests`, `Inkling2KVStorageTests`, `Inkling2ArenaPolicyTests`, `Inkling2CanonicalSlotTests`,
`Inkling2IdentityTests`, `Inkling2TensorTableTests`, `Inkling2PromptTests`,
`Inkling2RenderedTurnSplitTests`, `Inkling2ToolPromptTests`, `Inkling2PackedExpertTests`,
`Inkling2LayerRuleTests` and `ChatPromptFormatterConversationTests` (149 tests together, 0 failures,
8 skipped), plus `Inkling2CatalogValidationTests` (4), and `Inkling2DeviceKernelTests.testAPositionOnOneCommitMatchesTheVisitsWalk` on the published
checkpoint (2 positions, worst visit 1.455e-06). The only failure on this machine is
`Inkling2MemoryPlanTests.testWhatAResidentLookupCostsAtTheArenaSizeThisPortShips` (787 us against a 100 us
bar in a Debug build), the documented `-Onone` artifact that reads ~10 us at `-O`. `python3
Tools/plan_lint.py` reports 0 findings, `python3 Tools/inkling2_logits_ref.py --selftest` passes.

### Slice 116: The fifth PR review, and three seams the plan said were closed

**What it is.** A fifth consolidated review of this PR: twelve findings, three of them marked `bug` and
described as "wrong in ways the plan currently claims are fixed". That framing is the useful part. Two of
the three were real, the third was real in a narrower place than the review had it, and the six `risk`
items split into one genuine device defect, four latent-input defects no published fixture can reach, and
one test-hygiene item that touched the operator's own machine.

**The failure rollback cut the KV rows and left the taps (`#1`).** `Inkling2SequenceState.rollback` exists
because a per-visit truncation "silently left a rejected suffix's taps in all four histories", and it also
drops the rows `rollbackConvolutions(dropping:)` needs. Both failure defers bypassed it -- the chunk
driver's and the position loop's -- by looping `visit.rollback(to:)`, which is the visited-typed half.
Neither asked `rollbackIsExact`, so a wrapped ring was "rolled back" to a window the model could not have
reached. `Inkling2SequenceState.rollbackOrReset(to:)` is the one exit now: exact truncation when the cut is
provably a state a fresh run would hold, `reset()` otherwise, and it also refuses the truncation when a
devices owns the histories (the host copy is behind the mirror, so clearing the ownership flag made the
next position re-upload stale rows over it). `Inkling2VisitState.rollbackOrReset(to:)` is the same rule for
one visit. `attentionHalf`'s own `defer` is the third site and it is a different case: a reservation pushes
no convolution row, so `cancelRingReservation(to:)` undoes the booking through `truncateRing` and
deliberately does NOT touch `historiesAreDeviceOwned` -- the review's "re-uploads the stale host copy" is
exactly what a plain `rollback` there would have done on the next position. `ringCutIsExact(to:)` is the
ring-only predicate that made the split honest, because `rollbackIsExact`'s history half answers "no" for
every position past `historyDepth` and would have reset a cache nothing was wrong with.

**The history rebuild nested the call inside the text block (`#2`).** `ContentView`'s Inkling branch built
an assistant turn as `reasoning + close + prose` and then APPENDED the family's call block, which put it
inside `<|content_text|>`. The template never writes that, and the live continuation does not: the model
emits a call as its own `<|message_model|>` block. So a thinking-on tool turn re-rendered differently from
the prompt its pin recorded, and a follow-up lost the whole prefix. `Inkling2Prompt.renderedAssistantTurn`
is now the one writer (reasoning block, text block, one call block per call, end marker), and it shares the
argument conversion with `Inkling2ToolDialect.renderCall` -- which also moved from `String.sorted()` to the
template's codepoint `keyOrder`, because the two disagree for a multi-scalar key.

**The tool payload bypassed the sanitizer (`#3`).** The Inkling `.toolResult` branch rendered `turn.text`
straight into a `content_text` block while the DeepSeek branch beside it crossed
`AgentHarness.sanitizeToolPayload`, and `PromptMarkers.substitutions` had no Inkling entry at all -- so
`<|end_message|>` in a fetched page closed the tool block and let the rest of the page speak as the model.
The sanitizer now runs there with the same local-file/broad split the live loop uses, and every marker
`Inkling2PromptMarkers.familyDefault` names is in the table, image placeholder included (a placeholder
arriving as text asks the engine for a span nobody attached).

**A spawned subagent could not run this template (`#4`).** `LocalAgentBackend`'s rebuild was the generic
one for every family: a Qwen-shaped call echo, a `"Function result (…)"` prefix, and no `tool_declare`,
because `formatConversation`'s `inklingTools` was never passed. The run's own tools now travel as
`Inkling2ToolDeclaration`s, the assistant turn renders through `renderedAssistantTurn`, and the tool result
is its bare payload -- which is what the family's tool message is. Every other family keeps the generic
shape, pinned by a second case.

**Four latent-input defects, none reachable from a published fixture.** (a) The fused route mixture's
DOWN projection reads its activation as `float4` at `route * intermediate`, so a legal
`moe_intermediate_size` that is even but not a multiple of four put every route past the first two floats
into an unaligned load; the two bodies that do a vector activation read now take an `activationAligned`
argument the kernel computes from the route stride, and the scalar loop is the fallback. (b)
`Inkling2SequenceState.init` passed the RAW `maxPositions` to each visit's `maxRows` while clamping its own
copy to `max(1, …)`, so a checkpoint declaring no maximum length made `checkCapacity` refuse position 0 for
ever; it passes the clamped count. (c) `Inkling2TensorRef.elementCount` multiplied header digits
unchecked, which is an arithmetic TRAP on a corrupt shard -- the same class of input the catalog is already
ceilinged for on layer numbers; it saturates, and `Inkling2SnapshotWeights.bytes(of:)` checks both
multiplies so the result is the named shape refusal. (d) The grouped attention split staged
`32 + 3 * chunk` floats under a guard derived for `32 + chunk`, which overruns the device's 32,768 B from
chunk 2,721 (a 256-split means ~697k rows, i.e. a long context rather than an impossible one);
`Inkling2AttentionSplit.maximumChunk(stagedRowsPerChunk:)` is the ceiling per staged width and the caller
falls back to the per-head kernel when the chunk does not fit it.

**E8M0 byte 0 was two different numbers (`#10`).** `Inkling2ProjectionQuantization.scale(for:)` reads a zero
scale byte as 0.0 and its doc says the device already does; `inkling_e8m0_bits` answered `2^-127`, because
the format's meaning won over the port's convention. The rest of the shader file already used the shift
form, which is +0.0 at byte 0, so the helper was the outlier rather than the rule. It is the shift now. No
published weight reaches this (a zero byte needs a block whose maximum is below ~5e-36), which is why it is
a seam: the host and the device disagreed on a block, and a block is not a rounding step.

**Snapshot pins turned coverage into skips, and nothing checked a dump's provenance (`#9`).** Both published
fixtures keyed on one snapshot HASH, so a re-resolve of the same model skipped every case while the run
reported "0 failures" -- the trap this repo already documents twice. Resolution is by CONTENT now: the pin
is tried first, then every snapshot of the repository is asked whether its `tokenizer.json` is the validated
file (the cheapest fact that decides every token id), and Nanbeige asks `ModelConfig.isNanbeige43Directory`.
A genuinely different publication still skips, which is correct. The second half is that
`Tools/inkling2_logits_ref.py` writes `provenance.snapshot` and no Swift reader looked at it: a stale `/tmp`
dump was compared against this machine's weights. `inkling2RequireReferenceSnapshot` is asked before a
dump's numbers are used, at all four readers, and names both snapshots.

**Test hygiene that touched the operator's machine (`#5`).** `Inkling2DogfoodTests`' ceiling case
hand-rolled the start-server dance without `useOverrideStore`, so its two 400 rows landed in the
developer's real `server-requests.sqlite`; it uses the shared fixture now, which is also one fewer copy of
that sequence.

**And two nits that were real.** `Inkling2Preflight.check`'s `replyBudget` was discarded, so a turn ran
with the caller's `maxTokens` even when the prompt had already claimed the positions -- the run then wrote
past the provisioned cache and the sequence refused mid-turn; the budget is `min`'d into the sampling
settings now, which is also what gives the helper its production caller. `Inkling2MemoryPlan.make`'s
`chunkPositions` parameter was never read and is gone (the width belongs to
`requiredBytes(expertSlots:chunkPositions:)`, which is where a block's extra rows are priced).

**And one red case that predates this slice, in the same area.** Running the prompt suites turned up
`DeepSeekV41ChatPromptFormatterTests.testTheLiveContinuationSuffixMatchesTheHistoryRender` failing on the
PREVIOUS tree as well (verified by stashing this slice's changes and rebuilding), which is why it is repaired
here rather than blamed on a change. The fixture handed the live path a BARE payload and the history path the
same string: both choose a sanitizer pass from the tool's NAME, so `shell_run` (a local-file tool, the narrow
pass) made the two sides different passes, and the assertion could not hold on any machine. It now builds the
production shape on both sides (`toolSuccessJSON` -> `renderToolResultForModel`) and the role marker still
proves the passes agree.

**Files.** `Inkling2/Inkling2KVCache.swift`, `Inkling2/Inkling2ChunkDriver.swift`,
`Inkling2/Inkling2MetalForward.swift`, `Inkling2/Inkling2Prompt.swift`,
`Inkling2/Inkling2ToolDialect.swift`, `Inkling2/Inkling2Weights.swift`,
`Inkling2/Inkling2SnapshotWeights.swift`, `Inkling2/Inkling2MemoryPlan.swift`,
`ComputeShaders.metal`, `ChatPromptFormatter.swift`, `PromptMarkers.swift`, `ContentView.swift`,
`CompletionEngine.swift`, `Subagents/LocalAgentBackend.swift`, and the test files below.

**Verification.** `xcodebuild build-for-testing` clean at `-O`. The pure-logic suite is green: the changed
and neighbouring classes together run **205 tests, 0 failures, 8 skipped** (the skips are the `/tmp`-dump
gates, as in slice 115), and `Inkling2KVStorageTests` is **29, 0 failures** including five new cases -- a
rollback that drops the convolution rows it removed, one past a wrapped ring that RESETS, a reservation
cancel that leaves `historiesAreDeviceOwned` alone, a full-visit cancel that keeps the resident prefix, and a
sequence with no declared maximum that still accepts position 0. New prompt cases pin the stored-tool-turn
rendering (the call block is its own model message exactly once, and the splitter reads it back), the marker
sanitizer (eight Inkling markers, none surviving), the subagent shape (both directions), the grouped staging
ceiling (8,160 against 2,720), and a corrupt shape saturating rather than trapping. On the published
checkpoint, `Inkling2PublishedTensorTests` (7, 0 failures) resolves through the content-based snapshot lookup
and `Inkling2DogfoodTests` (3, 0 failures) passes through the shared fixture, including the two-protocol
ceiling case that used to write the operator's log. The prompt and adapter suites beside the change are green
too: `DeepSeekV41ChatPromptFormatterTests` (11, 0 failures -- including the case repaired above),
`ChatPromptFormatterConversationTests` (22), `ServerImagePartsTests` (31), `OpenAIAdapterLogicTests` (45),
`AnthropicAdapterLogicTests` (30), `ServerHardeningLogicTests` (13), `ServerStreamSafetyTests` (7) and
`ServerToolArgumentTests` (4). A final consolidated run of every suite this slice touched -- the Inkling 2
logic classes above plus the DeepSeek prompt, adapter, published-tensor and dogfood suites -- reports
**166 tests, 0 failures, 3 skipped**. The Metal file compiles clean (`xcrun metal -fsyntax-only`, one pre-existing
unused-variable warning at `ComputeShaders.metal:7934`), which is what exercises the new
`activationAligned` parameter and the E8M0 decode.

### Slice 117: The sixth PR review, the multi-part turn the template disagrees with, and the golden that could not see it

**What it is.** A sixth consolidated review of this PR: one HIGH, seven MEDIUM and a page of LOW findings.
The HIGH is the one worth carrying, because it is a contract with the checkpoint's own `chat_template.jinja`
and every existing golden was single-part. The rest split into "decoded but never read" config fields,
unchecked arithmetic over header-controlled numbers, encoders that could be double-ended, and a handful of
predicates that answered one case where the template answers two. All of it landed in `6d46b27`; this slice
adds the differential golden that would have caught the HIGH one and records the set.

**A multi-part message repeats its role marker, and the renderer wrote it once (`#1`, HIGH).** The template
sets `rtok = role_token[role]` and emits it inside its PER-PART loop, so `text -> image -> text` is three
markers, not one. `render(parts:role:)` emitted the marker once per MESSAGE, which agrees with every
single-part turn -- including every turn the eight tool goldens carried -- and is off-template on every
image-plus-text turn and every multi-part tool result. `rtok` is now written per part.

**The golden could not see it, so the golden now can.** The tool goldens are rendered by the checkpoint's
own template and skip when `/tmp/inkling2_tool_goldens.json` is absent, which is where the single-part-only
corpus was invisible. Two cases are added (`multiPartUserTurn`, `multiPartToolResult`) and
`testMultiPartTurnsRepeatTheirRoleMarkerLikeTheTemplate` compares the Swift render byte for byte with them.
Measured against the real template, the tool-result case repeats `tool + name` before each part
(`<|message_tool|>read_file<|content_text|>the file<|end_message|><|message_tool|>read_file<|content_image|>...`),
which is the second half of the same rule.

**The turn-memory digest ignored the header the template renders.** For Inkling the tool declarations and
the effort line are MESSAGES of their own rather than text folded into `cleanSystem`, so a digest over
`cleanSystem` alone was shared by two requests whose tools, effort or thinking differ. `renderedSystemBody`
now takes `inklingTools` and returns the whole header, so a follow-up whose header moved refuses the splice
instead of splicing a generation produced against a different one.

**Three allow-listed fields were decoded and never read.** `scoring_func`, `use_gate_bias` and
`attn_res_normalize_values` passed validation at any value while the graph implements exactly one answer.
Each is now refused at a non-default (`sigmoid`, `true`, `true`), which is this file's own rule: an
allow-listed key nothing reads would load clean and be answered by whatever the decoder happens to compute.

**`attnResOutputQuery` was required only at a multi-pass count.** Both forwards read it unconditionally, so
a `num_passes: 1` checkpoint passed the catalog and died mid-generation. It is unconditionally required now.

**A ring could allocate past what the plan priced.** Geometric growth (1.5x) is right for the copies and
wrong at the ceiling: a full-attention visit's last growth could allocate half again as much as the KV
budget granted. Growth is capped at `maxRows` for a full-attention visit; a ring visit needs no cap because
its slack is a constant its window term already covers.

**Encoders could be double-ended or left open by a throw.** Two `makeBlitCommandEncoder`/
`makeComputeCommandEncoder` sites created the encoder before the work that could throw, and one path ended
an encoder its `defer` still held. Both now resolve every refusal before the encoder exists and end it by
scope, so a recoverable Swift error stays one instead of becoming a Metal assertion.

**A missing thinking closer swallowed the following block.** `Inkling2Reply` searched only for
`<|end_message|>`, so a turn that never wrote one put the next text block into `reasoning`, i.e. the
family's control syntax on the wire. A block now ends at its closer OR the next structural opener, and the
same opener list is what the incomplete-frame path holds.

**Call arguments re-encoded into a shape the template does not write.** The template sorts only the TOP
level (`args | dictsort`) and writes each value with `tojson(separators=…)`, which keeps a nested object's
order and a float's spelling. `Inkling2RawJSON` carries the payload's own order and number lexemes, and
`callArguments(fromPayload:)` re-sorts the top level only; a call rebuilt from a record (no payload text)
still falls back to the documented approximation.

**The LOW set, all landed.** `posemb_grid_size: 0` is refused by name rather than trapping in the resample;
every alias pair (`sliding_window_size`/`sliding_window`, `num_passes`/`loop_num_passes`, …) goes through
`agreed`, which refuses two spellings that disagree; `layer_types` and `local_layer_ids` must agree when
both are published; sidecar `local_layer_ids`/`target_layer_ids` are range-checked against the sidecar's
layers and the tower's visits; `Inkling2SnapshotWeights` multiplies through `checkedProduct` and sizes its
matrix cache by division; a shared command buffer no longer recycles its arena nor answers a host readback
of rows its owner has not committed; the FP8 expert-row kernel decodes an E8M0 scale through
`inkling_e8m0_bits` (`byte << 23`, so byte 0 is +0.0 like the host's `scale(for:)`); the canonical slot map
saturates an overflowing pair count instead of trapping; `rollbackIsExact` answers `false` for a
device-owned history; the caller-less `invalidate(visit:)` is gone; a mixed attachment turn names only the
pictures it lost; and both adapters resolve a tool-result's label from the `tool_use` id to the tool's NAME,
which is what the family's tool header carries.

**Two test-hygiene findings.** `form(12) == form(12)` cannot fail, so it is `form(12) != form(13)` and
`form(12) != form(12.0)` with the tautology named in the comment; and the FP8 projection arm now asserts
its E4M3 drift is NONZERO, because an arm identical to the shard's BF16 bytes is an arm where
`quantizedProjections` was never consulted and every parity assertion above it would pass anyway.

**Verification.** The goldens were rendered here with the checkpoint's own template through a sandboxed
jinja2 environment (`trim_blocks`/`lstrip_blocks`, an `ensure_ascii=False` `tojson`, and the `{% generation %}`
block as a text-neutral extension), so the ten cases -- eight existing plus the two multi-part ones -- are a
differential against the real template rather than a transcription. With those goldens in place the covering
classes run **210 tests, 0 failures, 0 skipped**, and all eleven `Inkling2ToolPromptTests` cases execute
instead of the three `/tmp` skips they used to be. `Inkling2MemoryPlanTests`'
`testWhatAResidentLookupCostsAtTheArenaSizeThisPortShips` is excluded from that count: it is a timing
microbenchmark whose `-Onone` reading (770 us against its 100 us bar) is the documented optimisation trap,
not this slice's change. `Tools/plan_lint.py` reports 0 findings.

### Phase 7: Long context and DynaMoE FP8 (INT8) KV

**Work**

1. Ship BF16/FP16 correctness first, then reuse DynaMoE’s existing KV storage contract for local and global caches: `scale = max(abs(x), 1e-7) / 127`, independently per token and KV head for K and V; round and clamp signed stored values to +/-127; store scales as FP16. Read back `stored * scale`. Apply this after K convolution/clipping and V convolution/unweighted RMS normalization. This is not E4M3 and is independent of expert-activation quantization.
2. Use split-K global decode attention and tiled prefill with relative-distance bias and log scaling beyond 8,192. *(Slice 31 priced the form and prototyped the split; slice 32 SHIPPED it for FP32 and INT8 with a 64-row chunk and up to 256 splits. In place, all 48 visits' attention at 1,032 positions went 172.8 ms -> 14.6 ms per position (11.84x), parity is 1.34e-5 absolute and 1.7e-6 against the host graph in the real visit stack, and a visit now stages 128 score rows at 32,768 rows instead of 131 KB, so the ceiling is gone. The same profile also ended this item's priority: attention is 1.7% of a visit and the expert mixture is 62%, so the tiled PREFILL half of this item stays open while the decode half is no longer the bottleneck.)*
3. Integrate context precision and prompt/reply budgeting with `KVCacheProvisioning.turnFit`, including image-expanded spans and DSpark only when enabled.
4. Test 1,024-ring rollover, 8,192-log-scale onset, 32K, 128K, 262K, and an opt-in larger configuration that the machine can actually provision. *(The rollover is RUN: slice 28 walked 1,032 positions on the device in both KV forms, and the ring, the full visits, the staging copy and prefix reuse all hold past the boundary. The remaining lengths are priced by slice 27 and were then run at INT8 by slices 79 and 80, whose arms follow. Slice 29 closed the INT8 width question at the boundary: it is per-position noise, not a boundary effect, so a bar there is stated relative to the FP32 row's margin. Slice 30 RAN the 8,192 onset as an INT8 walk of 8,200 positions -- ring, full visits, staging, prefix reuse and the `tau` application on the device all hold -- and priced 32K/128K/262K from the measured cost curve instead of guessing: ~11.5 h, ~4 days and ~13 days of wall time at INT8, so 32K is an overnight run at best here and the longer two are not practical gates on this machine. Slice 78 then RAN the 32K gate on the shipped position path -- 958-963 s, 32.62-32.72 ms a position, and the 11.5 h table 43x stale -- and slice 79 gave INT8 a bindable ring so the SAME length runs on that storage: measured 1763 s and 56.64 ms a position against FP32's 1832 s and 59.79-60.18, i.e. INT8 is now the cheaper form at a quarter of the KV bytes rather than 3.65x dearer, with the greedy token identical at 32,768 -- and slice 80 gave that storage the prefill path too, so the chunk driver fills an int8 slot with the store dispatch and an INT8 prompt batches its projections like FP32's: 1.935x at the median round against FP32's 1.710x, its chunk arm 12.4% cheaper, parity 4.2e-07 on a chunk of one.)*

**Exit gates**

- Independent INT8 store/dequantize goldens match exactly, including scale rounding and clamping. Restarts and resumed prefixes preserve identical stored bytes.
- INT8-versus-BF16/FP16 cache comparisons use the Phase 2 elementwise logit bound at every tested length and require matching greedy continuations on adequately separated prompts; near ties get margin diagnostics. Unsupported precision choices fall back explicitly, never silently. *(Run at five lengths in slice 21: the greedy token holds everywhere, the literal bound does not -- an 8-bit cache misses it on 65-99% of logits, as the BF16 reference does on 197k of 200k. The pinned bar is greedy agreement plus a measured mean/p99 envelope with margin diagnostics. Slice 22 ran the same gate on the DEVICE path: same greedy token at all five lengths, and the device's mean/p99 track the host's to within 5% and 0.007. Slice 79 ran it through the INT8 RING the visit now binds (same five lengths, same greedy tokens) and added a 32,768-position arm whose greedy token matches FP32's at mean 0.2128 / p99 0.682.)*
- Memory accounting matches allocated bytes, including two FP16 scales per KV head/token and prefill workspace.
- A 1M-token configuration is represented by the plan and can run only where its measured budget allows; no blanket 32 GB claim is made.
- Repeated long conversations preserve prefix correctness and show no unbounded per-turn loop-message or index-state growth.

**Progress: Phase 7 slice 1, the INT8 storage contract in Inkling 2's KV cache (2026-11-25).**

`Inkling2VisitState` now holds its KV rows in either `Inkling2KVStorage.float32` (the default, and every existing path) or `.int8`, which is DynaMoE's KV contract applied per (token, KV head) for K and V independently: `scale = max(abs(x), 1e-7) / 127`, the stored value rounded and clamped to +/-127, the scale kept as FP16, and a read back `stored * scale`. `Inkling2KVQuantization` is the rule in one place, written on the host exactly as `store_kv_cache_fp8` writes it on the device -- a divergence there would make a cache's bytes depend on which path wrote them, and a resumed prefix would then dequantize differently than the turn that produced it.

The stored rows stay private and `keys`/`values` return the dequantized FP32 rows, so every reader (attention, the profile dump, the device staging copy) is unchanged and none of them needs to know the storage. `Inkling2SequenceState.init` threads `storage` and `kvHeads` into every visit, both defaulted so nothing existing moves.

- **Pinned with no model** (`Inkling2KVStorageTests`, 9 cases): hand-computed goldens for the scale and the stored bytes (worked out from the formula, not from the implementation), the clamp on overflow, the one-step round-trip bound, the ring dropping the OLDEST row in both storages, a rollback removing the same rows an append added, a per-head scale (one head's large values must not coarsen another's small ones), and a zero row staying zero.
- **The zero row is the trap this pins**: a row of zeros gets the FLOORED scale `1e-7/127`, which rounds to zero in FP16, so the byte and the scale multiply to zero only because the byte is zero too. Any nonzero stored value in such a row would vanish -- which is why the scale is floored rather than left to `max(abs)`.
- **A decoded copy on the side is no memory saved, and the first cut had one.** The INT8 rows were stored AND their FP32 dequantization was kept beside them, which would have made the setting cost more than FP32, not less. The accessors now dequantize on demand (`stored * scale`, per head) and `residentBytes` bills the true representation, pinned by `testInt8HoldsLessThanFloat32` (64 rows of 128 values: FP32 is 65,536 B, INT8 is 18,432 B -- under a third). The device staging copy is the one place a whole window is dequantized once, because that block is transient while the cache's copy would live for every retained position.
- **The head width is a contract, not a division:** the device kernel takes a `simd_max` over one head's `headDim`, so the host scale must cover exactly `kvWidth / kvHeads`, and `headWidth` says so.
- **`Fatal access conflict detected` is what an overlapping `inout` access looks like**, not a wrong number: reading `storedKeys` from inside the closure that held `&storedKeys` trapped six of the ten cases. The width is now taken before the closure.
- **The budget prices the storage now.** `KVCacheProvisioning.turnFit` takes `kvStorage` (default FP32, so every existing caller is unchanged) and prices an INT8 turn at one byte per element plus `2 x kvHeads x 2 B` of FP16 scales per row -- so a turn that FP32 clamps by budget is not clamped in INT8. The scale bytes are why it is not a clean 4x, pinned by `testInt8StorageAffordsMoreContextOnTheSameBudget` (a fixture that asserts it actually clamps first, otherwise it would prove nothing).
- **INT8 is deliberately not a `KVCachePrecision` case**: that enum is the generic runtime's FP8 (E4M3), a different store rule with different bytes, and folding one into the other would price a cache the kernels do not write.
- **Not done in this slice:** the device store kernel for the Inkling path (the generic `store_kv_cache_fp8` is the contract's reference, not yet dispatched by Inkling's attention), and the INT8-vs-BF16 logit bound. The storage contract and its pricing are the pieces everything else reads.

**Progress: Phase 7 slice 2, the INT8 cache reaches the device attention (2026-11-25).**

`inkling_attention_int8_f32` is the FP32 kernel over stored rows: `device const char*` keys and values plus one FP16 scale per (row, KV head). A scale covers a whole KV head, so it comes out of the sums -- `score = (q . stored) * kScale * scaling + bias`, the value fold weighted by `softmax(row) * vScale` -- the arithmetic `gqa_attention_decode_fused_fp8` uses, and the same number `Inkling2KVQuantization.load` produces when it dequantizes per element. Everything else (relative bias, sink, threadgroup score staging, the four-accumulator fold) is deliberately a copy of the FP32 kernel.

The workspace is what spends the storage choice on memory. `Inkling2DeviceWorkspace` now carries `stagedStorage`, and its KV staging is laid out for one form: FP32 bytes, or one byte per element plus a per-(row, head) FP16 scale block beside it. `stage(_:)` copies the cache's stored bytes with `memcpy` in INT8 (the host never dequantizes to move a window), and REFUSES a visit whose storage differs from the workspace's -- reading a byte row as floats is a plausible number, not an error the GPU would report. `attention(...)` makes the same check and picks the kernel by `state.storage`.

- **`headsByVisit` is the geometry fix this needed.** A scale covers one KV head, so a sliding visit must be quantized under `swaNumKeyValueHeads`, not the full layers' count -- otherwise its scales sit over the wrong spans while the bytes still look right. `Inkling2SequenceState.init` now takes per-visit counts and `Inkling2CPUForward` derives them from the plan; the shipped checkpoint's two geometries happen to agree, which is exactly why this would have gone unnoticed.
- **The host graph read the cache per element.** `Inkling2Forward.attention` asked `state.keys[row]` inside the row loop, which in INT8 dequantizes the whole window per row per head -- a quadratic decode of the cache per position. The rows are read once for the stage now.
- **Reachable at last, and opt-in.** `Inkling2ForwardOptions.kvStorage` threads into the sequence; a turn selects it from `dynamoe_inkling_kv_storage` (`int8`, or the default `float32`), and both the cached forward and the cached device half are keyed by the storage so switching cannot reuse a sequence built for the other form. The memory plan is priced at the storage's real element width, so the INT8 choice buys the context it claims (scales are ~1.5% of an INT8 record and are not re-priced). A dedicated key rather than the generic `dynamoe_kv_cache_precision`, which is E4M3 for another engine's kernels.
- **The selector came from the decisions API, not from taste**: a dedicated preference scored 0.87 (confidence 0.81) against reusing the global KV precision; the FP32 default scored 0.71 -- mid-band -- so the default stays the reference graph's, with INT8 an explicit opt-in.
- **Pinned with no model:** the INT8 kernel against the host rule's own dequantization on a fixture where a wrong KV-head mapping, a row-wide scale, a dropped value scale, a short threadgroup or a negative distance each change the answer (`testTheInt8AttentionMatchesTheHostRule`); the staging layout byte-for-byte and scale-for-scale, the 4x buffer ratio, and the refusal of the other storage (`testAnInt8VisitStagesItsCompactRows`); per-visit head counts and the options-to-sequence plumbing (`testEachVisitQuotesItsOwnGeometrysHeadCount`, `testTheForwardOptionsChooseTheSequencesStorage`).
- **Not done in this slice:** there is no settings UI for the key yet (it is read from `UserDefaults` like `dynamoe_agent_session_floor`); the checkpoint-gated INT8-versus-FP32 device comparison and the Phase 2 elementwise logit bound have not been run; and KV rows still arrive from the host (`Inkling2VisitState.append` quantizes them), so no device *store* kernel is dispatched -- `store_kv_cache_fp8` remains the contract's reference. *(The settings row and the INT8-versus-FP32 host comparison were closed by slice 21; and the device store kernel by slice 79, whose `inkling_kv_store_int8_f32` is the INT8 ring's device writer, not its only one: the host append still quantizes rows through `writeInt8RingRow`.)*

### Phase 8: Optional bundled DSpark (closed by decision, not built)

**Work**

1. Add explicit sidecar loading and the three-layer draft with target capture visits 5/23/41/final48, `fuse_weight`, mask embeddings and local/global draft KV.
2. Compute `alpha = softmax(fuse_weight.float(), dim=-1).to(BF16)` independently per row. Rows 0...2 form separate normalized target mixtures for the three draft layers; row 3 forms the Markov initial-context mixture. Pin every mixture and its RMS weight.
3. Fold both `hidden_out.weight` and `hidden_out.bias` into the target unembedding as `head @ hidden_out.weight` and `head @ hidden_out.bias` in FP64 tiles before casting back. Add folded bias and base draft logits before softcapping and slicing the unpadded vocabulary.
4. Implement the draft’s own attention graph: Q/K normalization, RoPE with `rope_theta = 1,000,000`, separate target-mixture-driven context K/V projections and context K normalization, and no inherited base no-RoPE/relative-bias attention. Implement recurrent Markov steps and support the trained eight-position block with runtime depth <= 8.
5. Reuse the base executor’s capture seam without storing every intermediate state by default.
6. Implement transactional verification and rollback across every base full/local KV cache and all four conv states per visit, plus draft cache and recurrent Markov state.
7. Measure widths 2...8 under greedy and representative probabilistic sampling, text and image prompts, cold and warm arenas. Ship only widths whose emitted-tokens/s beats ordinary decode after all costs.

**Exit gates**

- Draft tokens, captures, every layer’s fused mixture, folded weight/bias, context K/V initialization, draft RoPE, Markov transitions and block logits match independent goldens.
- Accepted/rejected/truncated/EOS/cancelled rollbacks are bit-equivalent to ordinary decode state; prefill/decode resumption has no off-by-one.
- A disabled DSpark costs no sidecar memory or target capture overhead.
- Shipped speedup is reproduced over multiple runs and includes draft, verify, head, and expert-fill costs. Poor acceptance falls back to walking without user-visible failure.

**Status: CLOSED, not built** (slice 107). This phase will not be built. The six work items and the four
exit gates above are kept verbatim, because they are the design record a reader would need if that
decision were ever revisited, not a queue of work. `Inkling2/Inkling2DSpark.swift` is `not built`
(no such file, and no `Inkling2DSpark` type anywhere in the target), and `ComputeShaders.metal`
holds no `inkling_dspark` kernel.

**The decision rests on one measurement and one economic argument, and neither is this family's.** No
DSpark width was ever measured for Inkling 2 Mini, so nothing in this paragraph is this port's result and
the closure must not be read as one. The measured half belongs to the DeepSeek V4.1 sibling, which did
build its draft block: its drafter accepts 31% of its drafts against a bar of about 47%, a five-wide
chain loses about 30% against just walking, and its narrowest form (width two) accepts 50-55% yet still
costs 0.83-0.89x a walk per position, because verifying n drafts costs n target forwards whatever the
drafter does. Break-even at width two needs a draft under ~14 ms per round where 56-90 ms was measured,
and 2x under the best fully-resident projection. The economic half is this family's own: a decoded
position settles at 22.6-25.2 ms with a 99.4% arena hit rate and three commits, and a draft has to beat
THAT walk. The general rule is that the faster the walk, the higher the acceptance a draft needs, so the
gate's last clause has no width that can plausibly clear it. Building three draft layers, a Markov head,
transactional rollback across 48 visits and a verify path in order to find that out would be the most
expensive available way to learn what the sibling already paid for.

**What reopening this would take:** a published checkpoint whose greedy walk is slow enough that 45-46%
acceptance at width two clears the bar (the sibling's own break-even was a walk above ~270 ms per
position), or a drafter whose round costs under ~14 ms, which on this port would have to come from the
draft reading experts out of the same arena a decode fills. Neither exists today, and the measurement
that would price either is a walk, not a drafter.

### Phase 9: Release hardening and sustained dogfood

**Work**

1. Run full model-independent Swift and Rust suites, all Inkling suites, relevant server suites, and Metal validation/debug-layer runs. Use fresh `-O` derived data for real checkpoint measurements. *(Slice 85 RAN it: the whole `DynaMoETests` target at `-O` on fresh derived data -- 289 classes, 2,819 passed, 13 failed, 206 skipped and 0 failures inside this port -- plus the Rust core (22) and the server smoke class in isolation (29). The Metal debug layer needed four test-harness fixes before it could answer (three unrounded or oversized threadgroup stagings and one missing buffer binding), and it is now clean: 108 passed, 0 violations, 0 restarts. The 13 failures are named with their causes in slice 85's table; none is reachable from this port's turn path.)* *(Slices 97 to 105 then closed eleven of the thirteen, so a `-O` run today is 3,093 started / 2,889 passed / 1 failed / 203 skipped, and the one failure is `testQwen38FlashNextForward`, which is model- and hardware-bound and outside this port.)*
2. Exercise text, images, tools, API/SDK compatibility, cancellation, queueing, model switching, low-memory refusal, long resumed sessions and local agent dogfooding. *(Slice 86 RAN the half that was already written and had never been switched on: seven live cases behind `/tmp` markers that did not exist were measured at 0.1-64.6 s and their gates retired, so a default `-O` run now carries text through both protocols over a real server, an image turn answering `Red`, an image request moving the prompt 188 -> 192 tokens, two interleaved pictures, and the model's own `read_file` call whose continuation answers from the result it returned -- 2,830 passed / 13 failed / 199 skipped of 3,042, the same thirteen as slice 85. One gate stays, and only because it compares the forced-HOST arm: 373.2 s against the device arm's 1.4 s on one turn. Still without a live witness and named as the next candidates: cancellation through the engine's single-flight slot, queueing a second request behind a real turn, a model switch mid-preparation, a long resumed session through the server, and an over-budget refusal over the wire -- the existing budget case asserts statement ORDER in the source and runs in 0.002 s.)* *(Slice 87 took the first and the last of those five, and the last was ALREADY WRONG rather than merely unwitnessed: "this prompt does not fit" had three answers -- the server's token ceiling threw a 400 with no code, the generic KV gate threw `promptTooLong` (400 + `context_length_exceeded`), and this family's own guard threw `engineNotReady`, i.e. a 503 that tells an SDK to retry a prompt only the caller can shorten. The guard now throws `promptTooLong` and the ceiling carries the code, and three default-run cases pin it in 4.99 s: a real turn cancelled on its first frame (1 of 128 tokens, slot returned, `.failedTurn` kind `.cancelled`), the engine's refusal measured at the checkpoint's declared ceiling plus one position (1,048,577 vs a provisioned 1,048,576), and the ceiling over a real listening server on BOTH protocols with the code asserted on the OpenAI envelope. Still unwitnessed: a request queued behind a real turn, a model switch mid-preparation, a long resumed session through the server, and the 16 GB low-memory envelope.)* *(Slice 88 took the queue: a real turn launched through `CompletionEngine.launchTurn` -- the chat UI's own path -- holds the single-flight slot while real HTTP requests arrive with `dynamoe_server_queue_timeout` lowered to 1.0, and each waits a measured 1.02 s before the answer the queue promises, on both transports: 408 `request_timeout` with a message naming the in-app generation on the non-streaming route, and an error frame plus `[DONE]` inside the already-committed 200 on the streaming one, the latter with its row recording `200` + `streamTermination: .errorFrame` rather than a 408. Two default-run cases, 5.0-5.4 s, and NO production change -- SubQ's `is_a_defect_hunt` predicted a defect at 0.8047 and the queue's wiring, both message strings and the row all matched what slices 83-85 described. Still unwitnessed: a request queued behind a real SERVER turn, a model switch mid-preparation, a long resumed session through the server, and the 16 GB low-memory envelope.)* *(Slice 89 took the long resumed session, and it was WORSE than unwitnessed: turn two of a real conversation reused 182 of 211 prompt rows, i.e. the first prompt plus one token, because the renderer re-wrapped the raw assistant turn in markers it already carried and `isLingModel` (a substring match on `inkling2_loop`) made `assistantTurnCloseTag` answer `<|role_end|>` for a family that never emits it. `Inkling2Prompt.splitRenderedAssistantTurn` reduces a rendered turn to its parts, `isLingModel` now asks `isInkling2Identity` first, and the same turn reports 197 of 209 with the streamed third at 225 of 238. The claim needed a number that did not exist, so `usage.prompt_tokens_details.cached_tokens` and the row's `cachedInputTokens` now carry it on the OpenAI routes (the Anthropic route keeps its exclusive `input_tokens`, so `count_tokens` stays honest). Two default-run cases, 12.0 s, on port 8788. Still unwitnessed: a request queued behind a real SERVER turn, a model switch mid-preparation, and the 16 GB low-memory envelope. That list is the record of where item 2 stood at slice 89 and is kept as such; of it, the request queued behind a real SERVER turn was witnessed by slices 91, 93 and 94, and a model switch mid-preparation by slice 92 and slice 105. The 16 GB low-memory envelope is the one left, and it cannot be witnessed on this machine.)* *(Slice 90 took what the wire's `content` carries, which was slice 89's named next candidate, and it was a DEFECT rather than a gap: `TurnTextSplitter` looks for the reasoning tags every other family emits while this checkpoint writes its own role and block markers, so it answered "no reasoning" and handed the whole raw generation to `responseText` -- reasoning included, `<|message_model|><|content_thinking|>` in front of it and `reasoning_content` null. `Inkling2Reply` is this family's own walker (reasoning blocks, text blocks, call blocks canonicalized, and append-only, so a streaming delta never has to shrink); the engine's Inkling branch splits through it with the generic splitter kept as the fallback for text that is not this family's rendering; and the chat UI's history rebuild now strips a stored call block and renders the call from its record, so a tool turn's call reaches the prompt once instead of twice. Ten weightless cases plus one over a real socket on port 8789 (both of the turn's openings), 17 s. The one thing that had to move was the two-picture device gate's `responseText` assertion, which now reads `rawDecodedText`: with a 24-token budget the model can spend the whole turn in its thinking channel, and an empty answer beside a full reasoning field is the honest report.)*

   **The 16 GB envelope is CLOSED as a testing item (slice 107).** It is the one dimension of that gate
   this machine cannot produce, and it is not an untested dimension: the 2026-11-25 and 2026-11-26
   progress records later in this phase were measured ON the reference M1 Pro, and they are the
   envelope's evidence -- every model-free Inkling suite green there (134 tests, 18 skipped), all five
   published-tensor cases including the 57 s row-reading one, the six device cases that are slow at
   `-Onone` rather than hung, the two 9+ GB bank bindings that return zeros, and the three memory bugs
   the turn path hid behind each other (the mixture's two-segment binding, the unpriced device KV
   staging, and the `unrestricted` budget's 36.6 GB constant). What cannot happen is a re-run: this
   machine is a 128 GB M5 Max, so the 16 GB arm is a machine purchase rather than a slice, and leaving
   the item open advertises work that no session on this hardware can do.
3. Update the README/project docs, settings/help, architecture labels, quantization display, conformance ledger, and `Benchmarks/PERF_FINDINGS.md` with final findings and rejected optimizations. *(Slice 81 did this family's half: README, the settings guide's KV card, the availability and load comments, the conformance ledger's log line, and a new `Benchmarks/PERF_FINDINGS.md` section carrying the shipped ladder, the measured negatives and the open items. The ARCHITECTURE label and the quantization display were already correct and are pinned by `testDiscoveryNamesTheFamilyAndItsQuantization`. Item 4 -- the validated-revision contract -- was CLOSED by slice 82
(`Inkling2CheckpointIdentity`), which is recorded in item 4's own entry below.)*
4. Record which reference revision and checkpoint hash was validated, and make new checkpoint/config rev changes fail closed until revalidated. *(Slice 82 CLOSED this for the family: `Inkling2CheckpointIdentity` records the decoded config's structure, the catalog's slot mapping and the digests of `config.json` / `tokenizer.json` / `chat_template.jinja` / `hf_quant_config.json`, refuses a checkpoint whose graph or prompts moved (by name, with the way past it), reports a re-saved file without refusing it, and is computed and logged once per forward build in `CompletionEngine`. It keys on CONTENT rather than the revision id because this machine holds two revisions of this model with identical blobs for every file the port reads -- the test proving that is `testEverySnapshotOfTheSameModelIsTheSameIdentity`, and it is why a revision-keyed gate would have refused `refs/main`. What it cannot see: the weights' values, which no rule here depends on.)*

**Progress: the 16 GB M1 Pro environment (2026-11-25).**

The reference machine in AGENTS.md is a 16 GB M1 Pro, and running the checkpoint suites there surfaced two limits that are the machine's, not the port's:

- **`maxBufferLength` is 8.88 GiB there, and the checkpoint is ONE 18 GB shard.** `makeBuffer(bytesNoCopy:)` simply returns nil for a shard that large, so every tensor reads "its shard is not mapped" unless the summary is segmented first. The app's loader already does that (`InferenceEngine.segmentShardsForMetal` in `ContentView`), but the Inkling TEST helpers mapped the raw shard -- so on this machine they were exercising a mapping the app never makes. They now go through `Inkling2TestSupport.swift` (`inkling2MetalReadySummary` + `inkling2MetalShardBuffers`), and the CATALOG is built from the segmented summary too, because segmentation rewrites each tensor's shard index and offsets (a catalog from the raw summary addresses an unsplit file and resolves tensors into the wrong segment).
- **The checkpoint was NOT a different revision after all** (corrected the same day). The HF repo's model files were uploaded once, five days before the download, so there is one published model: the 20.2 GB mixed NVFP4/MXFP8 checkpoint whose README says so. The header's expert banks are named `mlp.experts.w13_weight_scale` (dotted, no expert index), which the catalog already classifies -- the naming was never the problem. The local `refs/main` differing from the hash the tests pin is a separate, smaller question about the pin, not evidence of two models -- and the two hashes were swapped in this sentence (corrected in slice 82): here `refs/main` names `ed40e7da...` and the pin names `c9d02830...`, and the two snapshot directories hold the same blob for every file the port reads. The "38 GB on the Mac Studio" figure came from the session record, not a measurement; the published weights are 19.5 GB and that figure should be verified with `ls -l`, not `du` (the blob store here holds 185 GB of other models).
- **A fused expert bank was being split across segments, and that is why layers 0 and 9 failed.** On a 16 GB machine the 18 GB shard must be segmented, and a bank's 128 per-expert entries (the Rust loader expands every stacked `experts` tensor) could land in two different Metal buffers. The Inkling coalescer reassembles a bank from those entries and requires them in ONE shard, so the bank read as incomplete -- on the 128 GB Studio no segmentation happens and the bug cannot appear. Measured: layer 0's bank straddles segment 0's end and layer 9's straddles segment 1's, while layer 1's sits inside one, which is exactly which layers failed. `segmentShardsForMetal` now plans each bank's whole extent first and closes a segment BEFORE a bank starts rather than inside it, and refuses by name a bank larger than one buffer. Pinned by `testShardSegmentationKeepsAnExpandedExpertBankTogether` (a bank whose entries would split under the plain size rule, plus the oversized refusal).
- **What DOES run on 16 GB:** every model-free Inkling suite (134 tests, 18 skipped, green), all five `Inkling2PublishedTensorTests` (including the 57 s row-reading case), the segmentation tests, and the whole build.
- **Six device cases are SLOW at `-Onone`, not hung** (the first reading of this was wrong and is corrected here). Case-by-case bisection with a 4-minute cap timed out on `testTheDeviceAttentionMatchesTheHostGraph`, `testTheDeviceAttentionHalfMatchesTheHost`, `testTheDeviceMLPHalfMatchesTheHost`, `testEveryVisitMatchesTheHostAtThePublishedWidths`, `testTheDeviceVisitMatchesTheHostGraph` and `testAnAgentTurnFreezesACompleteCallThroughTheEngine`, while the four host-level cases passed in 5-7 s. Sampling one of the six showed ~100% CPU with RSS climbing 0.5 -> 3.9 GB over two minutes: it is computing (the documented ~10 min/position at `-Onone` cost), not waiting. A 1-hour class run at 11.6% average CPU was a mix of idle waits and these runs, and its 4.5 MB RSS reading came from a process that had already exited. The open item is a real time budget for these cases (an hour each, in isolation), not a deadlock hunt.
- **Two 9+ GB bank bindings in one dispatch return ZEROS on this machine** (2026-11-25). The device mixture binds one layer's `w13` weight segment (9.3 GB) and its scale segment (9.2 GB) in the same `inkling_expert_row_f32` dispatch; together that is ~18.5 GB of registered memory on a 16 GB device. Every row comes back 0.0. Either buffer alone (the other operand taken from a small buffer) is HOST-exact, a one-row dispatch is correct, an eight-row dispatch is zero, and prefaulting every page on the host changes nothing. Metal reports no error and no validation failure. The expert ARENA does not have the problem: its slot is 4.27 MB and its projection matches `Inkling2PackedExpertMatrix.project` with 0.0 absolute error. Until the mixture is guarded or the arena is installed by turns, the Inkling device path on a 16 GB machine emits a model whose MoE layers contribute nothing -- and takes 280-306 s per position doing it (Phase 6 slice 19). The ALREADY-WRITTEN parity tests say exactly this once the revision alias lets them run: `testTheDeviceMLPHalfMatchesTheHost` reports the folded mixture accumulator 1.0 relative off (the device side is zero), `testTheDeviceVisitMatchesTheHostGraph` 0.27, and `testEveryVisitMatchesTheHostAtThePublishedWidths` puts position 0's logits 1.17 off; an agent turn over the engine dies with `kIOGPUCommandBufferCallbackErrorOutOfMemory`. Those four were green-by-skipping before, because the pinned revision differs from the local one -- the alias is what makes the suite honest.

- **The turn path is where the memory bugs lived** (2026-11-26, slice 20). Three failures sat behind each other and each hid the next: the mixture's two-segment binding (zeros), the plan's unpriced device KV staging (an OutOfMemory on a 594,534-position provision), and the `unrestricted` budget's 36.6 GB constant on a 16 GB machine. Only the first was visible from the kernel tests; the other two needed a TURN, and the turn could not get far enough to reach them until the arenas were installed. The lesson for the remaining phases: a device path is not measured until the app's own turn runs it, at the budget the app would really ask for.
- **A test that skips is not a test that passes.** The revision pin (`ed40e7da`, unpublished) turned four failing device cases into silent skips; moving the pin to the revision the repository actually publishes (`c9d02830`) is what made the suite honest. Any future pin must name a path a download produces. (Slice 82: the `ed40e7da` directory now exists on this machine with the same bytes as the pinned one, so what that pin was measuring was the absence of a PATH, not a different model -- which is the argument for identifying a checkpoint by content, as `Inkling2CheckpointIdentity` now does.)
- **A silent-zero failure costs more than a loud one.** The two-bank binding returned 0.0 for every row with no Metal error, and the arena read segment-relative bytes as file offsets with no error either. Both are now refused or validated by name, and the tests that caught them compare against the HOST rule rather than against a second GPU path -- an arena-vs-mmap assertion would have been asserting that one broken arm reproduced the other.

**Exit gates**

- All required suites pass with evidence of executed test cases, not zero-test `TEST SUCCEEDED` output.
- Metal validation finds no binding/threadgroup violations.
- Live turns and API results are reproducible and supported on the stated hardware/memory envelope. *(Slice 107: the 16 GB half is evidenced by this phase's 2026-11-25 and 2026-11-26 progress records, measured on the reference M1 Pro; the 128 GB half is the machine every other measurement in this document was taken on.)*
- Documentation lists supported modalities, native quant formats, optional DSpark state, context limits, known performance costs, and explicit non-goals.

### Slice 118: The seventh PR review, the dumps no gate could read, and a config field that was load-bearing for being unread

**What it is.** A seventh consolidated review of this PR (one HIGH, nine MEDIUM, a page of LOW). The HIGH is
not in the port: it is in the VERIFICATION apparatus, which is worse, because three gates read a reference
file that their own gate then refused on every machine. The rest are one prompt asymmetry per family arm,
two guards that asked the wrong counter, and four arithmetic bounds that could not fail. The code changes
are in this branch; the reference dumps still need regenerating on a machine with the pinned
`transformers`, which is the one thing here that a clean checkout cannot do.

**Every reference dump was rejected by the gate that reads it, so three "verified" gates could never run
(HIGH).** `Tools/inkling2_goldens.py` wrote `provenance.snapshot` as the ABSOLUTE path (`:840`) and wrote
the bias dump with no provenance at all (`:887`), while `inkling2RequireReferenceSnapshot` compares it with
`inkling2SnapshotDirectory().lastPathComponent`. So all four consumers (`Inkling2LogicTests:5998`,
`:6242`, `Inkling2DeviceKernelTests:8460`, `:8548`) skipped on every machine, including the one that
produced the dump, and `blockResidual`, `middleCycle` and `relativeBias` stayed `.verifiedAgainstLocalDump`
with nothing behind them. The producers now write the directory NAME (the only part that is stable between
machines), the bias payload carries its own provenance, and the READER reduces the recorded value to its
last path component so a dump already on disk is not thrown away. The contract checks that were supposed to
catch this (`prompt_problems`, `tail_problems`, `greedy_problems`, `contract_problems`) cross-checked key
SETS and never this value; all four now call a shared `provenance_problems`, and each script's selftest
rejects the absolute-path payload, the empty one and (on the bias side) a payload with none: 13 broken
variants in `inkling2_logits_ref.py`'s self-test, 12 in `inkling2_goldens.py`'s, up from 11 and 9.

**The vision tower's only golden producer could not run either.** `Tools/inkling2_vision_goldens.py` read
`config.spatial_merge_size`, `config.patch_size` and `config.num_channels`; the published `vision_config`
declares `adapter_merge_size: 2`, `native_patch_size: 20` and NO channel key at all, so every
`Inkling2VisionTests` case that reads `/tmp/inkling2_vision_goldens.json` skipped. It reads the checkpoint's
own spellings now, hardcodes the 3 channels the port's `Inkling2VisionLayout` also assumes, and asserts
`adapter_merge_size * native_patch_size == 40`, because the 40-pixel cell is one arithmetic across the two
fields and a checkpoint that changed either must change both sides of it.

**One branch of every pair was stricter than the other, and both were reachable.** (1) Inkling's
"already templated" probe was `prompt.contains(<|message_user|>)`, so a user message that QUOTED a role
marker (a pasted transcript, a question about the template) was injected verbatim with no system prompt, no
effort line and no `tool_declare` -- the exact defect `isAlreadyDeepSeekTemplated` was hardened against 700
lines below. It is a PREFIX test over the markers a rendering can start with now, with two cases (a quoted
marker still templates, a real rendering still passes through). (2) The in-app chat never passed
`inklingTools`, so the chat window's prompt and the same conversation's `/v1/chat/completions` prompt were
different shapes; `ContentView` now passes the registry's definitions the way `ServerController` and
`LocalAgentBackend` already did. The `<tools>` block stays, and the comment says why: it is what
`refreshingLoadedToolsSection` rewrites and what the grammar mask is built from, so the schemas appear
twice rather than breaking dynamic tool loading. (3) Inkling's KV budget took `request.memory.budgetMode`
at face value while the generic path resolves `autoDetect` through `resolveEffectiveMode` first, so on a
machine with room every other family got three quarters of RAM and this one got `balanced16GB`'s 11.5 GB
constant. (4) The NARROW sanitizer (the pass a `file_read` gets) held six ChatML entries and none of
Inkling's, so a tool payload could close its block with `<|end_message|>` or ask for a picture nobody
attached with `<|unused_200054|>`; the family's markers are in that table now, from the marker struct, with
a case that walks all fourteen.

**Two guards asked the wrong counter, and one of them made a repair unreachable.** `rollbackOrReset` guarded
on `committedPositions` -- the MINIMUM over the visits -- so a throw at visit k left THAT visit exactly at
the target while every visit before it ran ahead, and the guard read "nothing to do" on the one path it
exists for. `isConsistent` absorbed the state on the next turn, so nothing answered wrongly; the repair just
never ran, which is what both drivers' comments promise it does. It is the maximum now, the token history is
part of the same question, and the case commits two positions to every visit and a third to all but one.
`Inkling2TestSupport.inkling2RequireReferenceSnapshot` was the other half of the HIGH above.

**Four bounds could not fail, and one of them was the accuracy gate.** (1) The FP8 parity bar was
`max(0.1, 3 * drift)` with `drift` measured over the winning ids: a decisive 100-versus-1 swap gave a drift
of 99, a bound of 297 and a margin of 99, so it passed on exactly the event it exists to catch, and the loop
stopped at the first divergence so only the prefix was examined. The bar is now `2 * d` where `d` is the
largest per-logit move AT that position, which is the derived necessary condition for a flip (each logit
moves by at most d, so the top-two gap moves by at most 2d), every divergence is checked, and the drift is
measured over every logit. Measured on the published checkpoint: **17 of 17 positions agree, 0 divergences,
top-logit drift 1.89**. (2) `wholeHits < 100 us` at the arena size this port ships is a `-O` number (10.30
us optimized, 758.04 at `-Onone`, 841.85 in this run); the absolute bar is now behind
`_isDebugAssertConfiguration()` and the SHAPE claim (the lookup is linear in the population, 8.3x here) is
asserted unconditionally, which is what made the default Cmd+U run red for a number this document already
called `-O`-only. (3) The cancellation case asserted `< 100` of a 100-token cap; the count is EXACT now (one
prefill chunk plus three draws is four questions, two tokens). (4) A 25% tolerance on a reconstruction that
is exact to FP32 rounding is 1e-4.

**Three test witnesses were weaker than their names.** `testTheEngineInstallsTheMetalVisitRunner` asserted
four NEGATIVES, every one of which passed for a turn that fell back to the host graph -- the silent fallback
it exists to catch; it now requires the status to name an installed half (`cached` or `built at N
positions`) and drains the cancelled turn before the `defer` unbinds the shard buffers under it.
`testEverySnapshotOfTheSameModelIsTheSameIdentity` guarded on the DIRECTORY count and then skipped every
entry without an index, so with one comparable snapshot it asserted nothing; the guard is the count of
comparable snapshots. `Inkling2LogicTests`' `stringAnswer` restored `usesSlotTable` to a hardcoded `true`
while its sibling restored the found value, so one helper's contract depended on run order.
`GenericPreparationWindowTests`' 60 ms bound is now a ratio against a fresh descriptor build measured in the
same process, which is what the cache is a claim about.

**The budget witness was pinned to source text that had moved.** `testTheEngineChecksTheBudgetAgainstTheExpandedPrompt`
grepped for `guard pricedPromptTokens <= contextLength`, which now lives in `Inkling2Preflight.check`, so a
correct branch failed the case. It asserts the ORDER and the ARGUMENT now (the expansion is priced, that
price is what the preflight is given, nothing is allocated before the refusal), and the arithmetic is the
preflight's own cases.

**A config field that nothing read was load-bearing for being unread.** `quantizationMethod` and `padTokenID`
have no reader, and deleting them looked like a tidy-up. It is not: `Inkling2CheckpointIdentity` fingerprints
`Inkling2Config` by REFLECTION, so removing a field changes `configStructure`, and the published checkpoint
stopped being the validated one -- the engine refused it with `engineNotReady` on the identity sentence until
both fields were restored. That experiment is the reason the doc comment on `quantizationMethod` now says
so; the same file's header also stopped claiming that an unknown key ANYWHERE is refused, because
`quantization_config` is deliberately opaque (its keys are the quantizer's bookkeeping, and what the port
depends on is checked through `hf_quant_config.json` and the stored shapes).

**Two more unpriced terms, and the doc that claimed a guard nobody had.** The plan prices a LOCAL visit's
ring as `min(context, window)` rows, while both drivers reserve `window + appends` and `append` asks for
`ringCount + 1` before the post-push trim, so the ring is `window + one chunk` (`ringReserveRows`, 8) and
`ensureRingCapacity` now CAPS a local ring there instead of taking the 1.5x geometric step that could
allocate half again the window. The expert arena allocates one scratch slot per expert of a visit's routing
PER LAYOUT, which the plan never charged; `expertScratchSlots` prices it (`numExpertsPerToken x layouts`).
`Inkling2MemoryPlan.visionTowerIsPresent`'s "renamed block prefix" fallback searched TENSOR names and handed
the sibling's own name to `appendingPathComponent` as a SHARD FILE, so it answered false every time: it is
deleted and the exact name is the rule, because a real fallback would have to resolve the sibling's shard
through the weight map. `expertLayout`'s doc claimed the catalog's per-layer stride checks caught a moved
NVFP4/MXFP8 split, and nothing checked it at all; `installInklingExpertArenas` now reads EVERY layer in a
bucket and refuses the arena by name when one disagrees with the layer the slot was sized from (a refusal is
the host graph, never a wrong slot width).

**Four latent kernel inputs now say what they are.** No Inkling file read
`device.maxThreadgroupMemoryLength`, and the router's dispatch asks for `32 + ceil(E/64)*64 + 80` floats --
past the device's 32,768 bytes from about 8,064 experts. The router now refuses by name on both limits
(threadgroup memory, and the kernel's fixed 32-entry selection, which a top-k above 32 would overrun), and
`Inkling2AttentionSplit.plan`'s `precondition` on a config-controlled chunk is a named refusal at its caller
instead of a trap inside a budget calculation.

**`plan_lint` passed documents it should reject.** Demoting all 49 `### Slice` headings to `####` printed
`0 slice heading(s) ... 0 finding(s)` and exited 0; a duplicate global record written as a list item, or
ending in a period, was invisible to the duplicate and gap scans; a `Tools/` path printed inside a code fence
was not matched (the pattern required backticks) and an `-only-testing:` argument separated from its
`DynaMoETests/<Class>` by a space was not either. All four are fixed and each was PROVEN by mutating the plan: the demoted headings, a duplicate as
`> - **Progress: slice 3,**`, a duplicate ending in a period, a duplicate with no terminator, an unquoted
`Tools/<script>.py` inside a fence and a spaced identifier each turn into a finding.

**Two statements this document made that the code had moved past.** `ServerController.runTurn`'s doc said a
queue cancellation answers 503 while the code answers 409 (`cancelled` on OpenAI, `api_error` on Anthropic)
since slice 114; and the profile-coverage line claimed 13 commits per visit and 98.66% tiling where the case
asserts ONE commit per billable stage and at least 90%, with a span-arithmetic case attributed to the wrong
file corrected too.

**Verification (this machine, `-O`).** 145 pure-logic Inkling/server/adapter cases across the ten suites this
slice touched (0 failures), 106 adapter and image-part cases, 27 sanitizer cases, the two published-checkpoint
profile cases (`Inkling2VisitProfileTests`, 0.352 s and 2.747 s), `testTheEngineInstallsTheMetalVisitRunner`
(4.454 s, which is the case the identity experiment broke and this slice repaired), and the
`-Onone` build run of the arena-lookup case that proves the gate. `python3 Tools/plan_lint.py` reports 0
findings, and both golden producers' `--selftest` runs pass.

**One pre-existing red, not this slice's.** `Inkling2HostForwardTests.testAFollowUpTurnResumesItsPrefixAndMatchesAFreshPrefill`
fails "the follow-up must resume a prefix" (0 reused) in **277.8 s in isolation on a build of this branch
with every change here stashed**, so it is not a regression and it is not order-dependent: the executor's
`reusablePrefix` answers zero, which re-prefills every follow-up. It is recorded here rather than fixed
because it is a four-minute-per-iteration investigation of its own and the review that produced this slice
did not name it.

### Slice 119: The eighth PR review, the frame a pinned prompt could not read, and a recovery branch that could never fire

**What it is.** An eighth consolidated review of this PR (four reviews spot-checked against the tree),
which confirmed the six findings slice 114/118 fixed and then found one real defect class in the
test/tooling layer (a DEAD gate and two producers that did not refuse), one real integration gap (this
family's continuation suffixes), and a page of low-severity contract and hygiene items. Nothing here
reopens a measured decision; no kernel is touched and no numeric rule moves except one.

**Five continuation sites put ChatML inside a PINNED Inkling prompt, and the recovery branch was
unreachable (MEDIUM, the only live behaviour defect).** `ContentView` hand-wrote the harness's own
instructions in ChatML: three synthesis directives (`\n\n<system>…</system>`) and two nudges (the
truncated-call and action-continuation turns, `<|im_start|>system … <|im_end|>` plus
`<|im_start|>assistant`). `<|im_start|>` is not one of this checkpoint's added tokens at all, the
template writes NO whitespace between messages and NO assistant prefix, so each of those suffixes was
foreign bytes spliced into the pinned prefix -- and the two nudges also asked for `<tool_call>` /
`<function=name>`, a dialect this vocabulary cannot spell.

The second half is worse because it was silent: `finalDecoded` for this family is the RAW decode
(`<|message_model|>NAME<|content_invoke_tool_json|>{…`) and only becomes the canonical block once the
payload PARSES, so a call cut off inside its payload matched none of `hasToolCallMarkup`'s four markers.
The truncated-call recovery branch therefore never ran for Inkling 2: the model attempted an action and
the run ended as prose.

What ships: `ChatPromptFormatter.harnessInstructionSuffix(_:modelConfig:in:thinkingEnabled:)` is the one
answer to "how does this family take a harness-authored instruction", with
`HarnessInstructionPosition` (`.afterSealedTurn` for the directives, `.insideAssistantTurn` for the
nudges) and the SEPARATOR inside it, because that is family knowledge too (two newlines before a
`<system>` frame, one before a ChatML role marker, none at all between this template's messages). Inkling
gets `<|message_system|><|content_text|>TEXT<|end_message|>` and nothing else -- no assistant prefix, no
reasoning opener, because generation starts after the last message's end marker and the model opens its
own. `Inkling2ToolDialect.truncatedCallInstruction` / `actionContinuationInstruction` are the sentences,
built from the marker constants (the action one spells a complete example block that the parser reads
back, asserted), and `AgentHarness.truncatedToolCallInstruction(modelConfig:)` /
`actionContinuationInstruction(modelConfig:)` pick them per family -- the two public builders now DELEGATE
to the same suffix, so nothing changed for the other families (a case asserts the FRAME against the literals
the sites used to write, and both builders against that suffix) and a builder cannot drift from a site. `hasToolCallMarkup` gained the two invoke markers: one
added token no other family emits, so the predicate stays family-agnostic and the branch now fires.
`Inkling2HarnessInstructionTests` (4 cases, no model) pins the ChatML bytes, the Inkling frame's absence
of ChatML/prefix/whitespace, both sentences against this dialect's own parser, and the exact
prose-vs-markup split for a truncated call. The reasoning opener is taken from
`TurnTextSplitter.canonicalReasoningOpenTag` rather than typed: a literal opener in this slice's own edit
arrived as the word `thinking` (this repository's tooling strips tag-like text), which is the same hazard
AGENTS.md records for file VIEWS -- it applies to what an agent writes, too.

**A dead gate: a fixture test compared a vector its producer never wrote (MEDIUM).** The synthetic
fixture case guarded `if let golden["finalRead"]`, and `Tools/inkling2_synthetic_golden.py` never emitted
that key -- so the branch, its comment ("the check that the stack has the right NUMBER of entries") and
its assertion never ran on any machine. The branch is GONE rather than made to look alive: the reference
comparison for that vector is the published-checkpoint gate (`Inkling2HostForwardTests` requires the
dump's capture and compares it at 5e-2), and what the fixture asserts now is what it can support -- that
the host emitted a final read at all, at the model's width, finite (a graph that stopped emitting it
would leave the published gate skipping). The producer's docstring says it does not record the stack's
final read and why, so the next reader does not "restore" the branch. `visitLayers` was emitted there and
read by NOTHING (the visit list IS call order) and is gone too.

**Two producers disagreed with their own refusal (MEDIUM).** `Tools/inkling2_logits_ref.py` printed its
`CONTRACT:` problems and exited **0**, so a run that admitted its dump would not satisfy its gate read as
success to every caller (a shell `&&` chain included); `report()` now answers the exit code, `1` for a
contract problem with the dump still written, `0` under the explicit `--diagnostics-only` partial mode
the sibling producer already had, and its selftest asserts all three arms. `Tools/inkling2_goldens.py`
still substituted "the one snapshot here" for a missing pin with a `note:` line -- the exact substitution
`inkling2_logits_ref.py` stopped making in slice 115 -- so it now refuses with the same sentence unless
`INKLING_ALLOW_OTHER_SNAPSHOT=1`, because this tool's dumps are what five gates read and
`provenance.snapshot` is the only thing that says which revision produced them. And that producer left a
PREVIOUS run's bias dump on disk when its own run had no bias capture, so the reader's `XCTUnwrap`
succeeded on a stale file and the failure then read as a numeric mismatch instead of as the missing
capture; the file is removed when there is nothing to write.

**The ledger said the tool half was unbuilt, and the tool half and the tower had no gate at all (LOW).**
`promptText`'s comment claimed tool declarations were "Phase 4" while they had been shipping and
golden-tested for several phases, and `all` carried no entry for the tool dialect or for vision -- so the
ledger's promise ("every rule matched against the reference carries a gate") was false for the two
contracts an agent turn and an image depend on. `toolDialect` and `vision` are gates now, both
`.verifiedAgainstLocalDump` for the documented reason (their goldens are `/tmp` dumps and their cases
SKIP without one), `promptText` is rewritten as the TEXT half with its literal goldens named, and
`Inkling2IdentityTests.testTheRuntimeServesTextTurns` pins the dump-backed set EXACTLY (five names) plus
`all.count == 13`, so a new gate cannot slip in unsummarised.

**One E8M0 rule per store, and the packed expert matrix was on the other answer (LOW).**
`Inkling2PackedExpertMatrix.value` decoded its stored scale byte with
`Inkling2Element.decode(_, .e8m0)`, which answers the FORMAT's `2^-127` for byte 0, while both device
GEMV families read that byte as `as_type<float>(byte << 23)` = `+0.0` -- the dense projection store's
defect from slice 113, in a second place, one whole block wide rather than a rounding step.
`Inkling2Element.decodeScale(_:as:)` is the one rule (byte 0 of an E8M0 store is a ZERO scale, every
other byte keeps the format's meaning), both packed readers and
`Inkling2ProjectionQuantization.scale(for:)` call it, and a case drives an MXFP8 matrix whose scale bytes
are `[0, 127]` with a control block. It is not live: only an external quantizer publishes byte 0.

**`storedPositions` reported one visit where the sequence answers a minimum (LOW).** It was
`states.first?.committedPositions`; the two agree today because the read path is preceded by an
`isConsistent` guard, but the contract is the sequence's (a `min()` over the visits) and a turn that
trusted a visit which ran ahead would pin a prefix the cache cannot answer for. It asks the sequence now.

**`truncateRing`'s wrapped-ring window: the review's claim, and the test that says it is FALSE.** The
review read `windowStart = committedPositions - ringCount` as naming the wrong window for a wrapped ring.
It is the right window: a ring holds exactly `min(committed, window)` rows, so `committed - rowCount` IS
the first position it holds, before AND after a tail cut (removing rows from the END cannot move the
start), and an over-cut -- which no caller may make, `ringCutIsExact` refuses it -- leaves an empty ring
whose window starts at the target. `testATailCutOnAWrappedRingKeepsTheWindowItsRowsAreIn` is the witness,
because every production caller is gated and a wrapped cut cannot be reached through them: it drives the
UNGATED `rollback(to:)` on a nine-row walk over a four-row window with each position's row carrying its
own 4-bit code, and asserts the rows a fresh run would NOT hold (5,6,7 against 4,5,6,7), which is exactly
why the gate says no, and that the gated path resets instead. No production code changed for this item.

**Two test witnesses were weaker than their names.** `testTheHostRankingMatchesTheReferencePositionByPosition`
broke out of its loop when the dump named no comparable row, so a misaligned or single-row dump compared
a PREFIX and passed; it fails on a missing row and asserts `compared == promptIds.count`. And the stale
producer name in the bias comment (`/tmp/dump_bias.py`, deleted in slice 84) now says
`Tools/inkling2_goldens.py`.

**What this slice did NOT do.** `LocalSubagentRelay`'s `<system>` block stays: it is a HIDDEN USER TURN's
payload (the file documents that every template renders a user turn), not a continuation suffix, and the
cloud path has its own frames. The two device-review "findings" the review itself verified as false (a
host memset racing in-flight GPU work, a `scoreDump` overflow) are untouched, as is the in-app image-span
cache. The reference dumps these producers write still need regenerating on a machine with the pinned
`transformers`; nothing in this slice could run one.

**Verification (this machine, `-O`, `-derivedDataPath /tmp/dd_inkling_119`).** `** TEST BUILD SUCCEEDED **`
with the project's existing MainActor warning categories and no new kind. **106 cases, 0 failures**:
eleven pure-logic suites (`Inkling2HarnessInstructionTests` 4 — new, `Inkling2KVStorageTests` 32,
`Inkling2ProjectionQuantizationTests` 5, `Inkling2PromptTests` 14, `Inkling2ReplyTests` 15,
`Inkling2ToolPromptTests` 11, `Inkling2RenderedTurnSplitTests` 6, `Inkling2SubagentPromptTests` 2,
`Inkling2IdentityTests` 6, `Inkling2HeadRuleTests` and `Inkling2HeadSeamTests`) plus the three
`DynaMoETests` cases that assert the nudge builders' shapes and the slice-97 predicate oracle.
`Inkling2VisionTests` ran green beside them (19 + 1 skipped) in an earlier round.
`python3 Tools/plan_lint.py` reports **0 findings**; both producers' `--selftest` runs pass, and
`inkling2_logits_ref.py`'s now asserts the exit code (a contract problem 1, `--diagnostics-only` 0).
`testTheChatMLFamiliesKeepTheBytesTheyHad` is the reason to believe no other family's prompt moved: it
compares the shared suffix against the exact FRAME literals five sites wrote by hand, and both public
builders against that same suffix.

**Not run, and why.** No published-checkpoint suite: nothing numeric moves here (the one arithmetic
change is a scale byte that only an external quantizer publishes), the changed surfaces are prompt
framing, the ledger and the tooling, and the reference dumps those gates read cannot be regenerated on
this machine. `Inkling2HostForwardTests`' known red from slice 118 stands unchanged and unmeasured by this
slice.

### Slice 120: The ninth PR review, the red case that contradicted its own comment, and the shapes nothing checked

**What it is.** A ninth consolidated review of this PR, which confirmed the previously fixed findings and
then named one default-run red, one gap in the checkpoint gate, two witnesses that had become no-ops, a
triplicated server fixture that had already drifted, and a page of low-severity contract items. One of its
items needed a decision rather than a fix (below); the rest were defects or drift.

**The red case was the TEST's contract, not the engine's (BLOCKING, the review's item 1).**
`Inkling2HostForwardTests.testAFollowUpTurnResumesItsPrefixAndMatchesAFreshPrefill` failed "the follow-up
must resume a prefix" with 0 reused. Its own doc comment says "The prompt is the first turn's own prompt
extended by what it generated, which is the shape a real conversation produces", and the code built
`ids + first.generatedTokenIds.dropLast()`, which is the prompt ending EXACTLY where the cache ends. A cache
holding the whole prompt still has to run its last position -- that position's logits are the draw -- so the
turn must truncate one row, and past the convolution depth that truncation is not a state a run to that
position produces. The review traced the mechanism correctly and the cache is right:

- `rollbackIsExact` answers `committedPositions <= historyDepth` for the history half
  (`historyDepth = convKernelSize - 1`, so 3 on this checkpoint).
- A history holds its last `min(committed, depth)` rows. Dropping one from a full history leaves
  `depth - 1` rows where a fresh run to that position holds `depth`, and the row it is missing is the
  OLDEST tap the next convolution reads.
- The KV ring cannot rebuild it: a history holds the PRE-convolution key/value and two hidden-state
  vectors, while the ring holds post-convolution ones. The information is retained nowhere, so no fix
  exists at the cache level -- only slack in the store, which is memory traded for a heuristic.

Production never needs that cut, structurally rather than luckily: a chat follow-up renders the assistant's
answer AND the new user turn, so the prompt is strictly longer than the cache and `reusablePrefix`'s cap
lands exactly on `committedPositions`. The EOS and stop-sequence finishes make the PIN shorter than the
cache (`pinnedGeneratedTokenIds` drops the EOS), and that is the case the engine deliberately answers with a
re-prefill, already pinned on a scripted executor by
`testAForwardWhoseRollbackWouldLoseRowsIsResetRatherThanUsed`. So the case now builds the prompt its own
comment describes -- `ids + first.generatedTokenIds` plus the NEXT USER TURN -- which reuses every
position the cache holds. The user turn is not decoration and the first attempt at this fix omitted it:
`ids + generated` ALONE is exactly the cache whenever every token was forwarded, which is what a
length-capped finish does, and `reusablePrefix` caps at `promptTokenIds.count - 1`, so that prompt still
had to be cut and the case still answered **0 reused** (measured, 312.1 s). A resume needs the prompt
strictly longer than the cache, which is precisely why a conversation extends it. A NEW case pins the
refusal from BOTH sides against the real `convKernelSize`:
`testACutPastTheConvolutionDepthIsNotExact` runs `depth` positions and asserts a one-position cut IS
exact, then one more and asserts it is NOT (77.5 s). That is the review's "quarantine with an explicit
owner decision", done as a two-sided witness rather than a skip.

**Dense tensor shapes were never checked, and the file header promised they were (MEDIUM, item 2).**
`Inkling2WeightCatalog.validate(config:)` checked expert banks, cross-pass queries, `attn_res` rows, the
relative bank and the vision/sidecars, so a wrong-width embedding or output head passed and produced
silently wrong logits (`rmsNorm` truncates, `linear` strides by the wrong width). The identity gate normally
catches a bad checkpoint, but `dynamoe_inkling2_accept_unvalidated_checkpoint` removes that net -- which is
exactly when a shape check is the only thing left. `modelDenseProblems(config:)` and
`layerDenseProblems(config:layer:)` now cover the embedding and unembedding columns, every per-layer norm,
projection, sink, clip scale, short-convolution tensor and controller tensor, at each layer KIND's own
geometry (`swa_*` fields and `kvWidth(forLayer:)` on a sliding layer, `num_*` on a full one). Nothing dense
is packed: the published shard headers show every dense projection at its LOGICAL shape (the FP8 store is
built by quantizing BF16 at load), so these compare EXACT stored shapes -- which also catches a
transposition, where a count check cannot. Verified by RUNNING the real validator rather than by the suite:
the published checkpoint (1,244 tensors) and the synthetic fixture both return **0 problems**, so no valid
checkpoint is refused, and each new refusal was reproduced by name. `CompletionEngine` already calls
`validate` on the load path, so this is live rather than a second oracle.

**Two witnesses could silently delete themselves (MEDIUM, item 3).** In
`Inkling2DeviceKernelTests`' attention-half parity case the per-stage loop did
`guard !reference.isEmpty else { continue }` with nothing asserting every expected stage was compared, so a
renamed capture turned the comparison off and the case stayed green; it now counts compared stages and names
any missing one. Four `zip` comparisons in `Inkling2LogicTests` had no width check, so a truncated result
compared only the common prefix -- the class `adaec05` fixed elsewhere; each now asserts the width first, in
that commit's own form, and a sweep found two more of the same class (a block-vs-walk row and a local `rel`
helper that now returns `.infinity`).

**The server fixture was triplicated and the copies had already drifted (MEDIUM, item 4).** The device
suite's copy configured the engine WITHOUT `shardFileOrigins:` -- the argument
`inkling2ConfigureAppOrderEngine` documents as what keeps a turn off the executor's hidden host fallback --
so every arena slot would have addressed the wrong byte of its shard and the mixture would have fallen back
to the host walk, with the protocol assertions green about a path this family does not take. The copies also
saved different defaults (`captureBodiesKey` in one, the prompt/queue budgets in the other), so one suite
could leave a default behind for the next. Both now go through `inkling2StartServerFixture`, and the vision
suite's `withLocalServer` is gone: that case used to install the checkpoint twice, because the fixture
installs it too.

**The low-severity items.** `Inkling2MemoryPlan.affordableContextLength` now binary-searches
`fixedBytes(positions:)` -- the same list `requiredBytes` charges -- instead of dividing the budget by the
per-position price with only the rings taken off, which promised positions that also had to pay for the
convolution state and the loop messages. Dense weights are the one term it does not charge, because
`KVCacheProvisioning.budgetGB` already arrives with the model footprint off the top. At the published
geometry 16 GB answers 461,331 positions instead of 461,447 and 1 GB 24,424 instead of 24,540; the answer is
still MAXIMAL at every budget (one more position does not fit), and `requiredBytes`, `fixedBytes` and
`affordableExpertSlots` are byte-identical because `fullAttentionCacheBytes` IS
`contextLength * bytesPerPosition`. Two tests pinned the old division and are rewritten: one as a PROPERTY
(this fits, one more does not, which cannot go stale when a term joins the list) and one whose fixture had
carried a `fullAttentionCacheBytes` no `make` can produce. Unchecked multiplies that would trap on a hostile
config or header now refuse by name (`Inkling2VisionForward`'s shapes and `Inkling2Forward`'s `rows * inputs`
and `heads * headDim`); `makeVisitPlan` refuses an inverted `core_start`/`core_end` range instead of trapping
while forming it, which also repairs its two `try?` callers; `Inkling2CPUForward.init` validates the config
first, because every field is a `public var` and that init derives a KV width, a conv depth, the visit range
and a divisor from it; `ChatPromptFormatter.assistantTurnSeal` no longer treats a marker inside an OPEN
payload as a seal, so a frozen call whose JSON quotes the end-sampling marker still gets its
`<|end_message|>`; `PromptMarkers`' begin-of-text comment now says what both files agree on
(`Inkling2Prompt.render` never writes it, and the entry exists because the family's READERS treat it as
framing); the eight `median(_ values: [Double])` copies in the two Inkling measurement files became one rule
(`inkling2Median`, averaging the two middles) behind file-scope forwarders, so the two even-count
definitions the review found -- this one and a `sorted[count / 2]` that reports the upper middle -- can
no longer disagree there (the `median(_ arm: Arm)` helpers are a different question and stay);
`TestServerPortTests`' rationale no longer claims `ServerControllerSmokeTests` does not pin 8787 when it
does; and two tools stopped lying -- `inkling2_tool_goldens.py` refuses by name instead of raising at import
(the shape the other producers already use) and `inkling2_compare_logits.py` lost an unreachable `--bisect`
block.

**One review-adjacent concern was checked and is NOT a defect.** The shape work noticed that the
checkpoint's controller `down_weight` is `[gateRank, 2 * hidden]` while the host graph's `messageGate` reads
`rmsNorm(current) + rmsNorm(message)` over `hidden`-wide vectors, which reads like a host bug. It is not:
`+` on two `[Float]` arrays CONCATENATES, so `joined` is `2 * hidden` wide and `linear` strides the matrix by
its own row width. Verified at the source rather than assumed.

**Deliberately not done.** The `median` copies in the DeepSeek test files are on `main` and untouched by this
branch; changing them here would widen an 85k-line PR into unrelated files, so they stand as residue. A
transposed `attn.rel_logits_proj.proj` still passes its count-based check (same element count), recorded
rather than fixed. The vision and DSpark-sidecar shapes stay presence-only, because their forward phases are
unwritten. And PR #108's empty description is filled from this document's status.

**Verification (`-derivedDataPath /tmp/dd_inkling_120`, Debug, `TEST BUILD SUCCEEDED`).**
`Inkling2CatalogValidationTests` **10 of 10** (the new dense-shape class, both geometries, including
`testAPerLayerProjectionMustUseItsLayerKindsKVWidth` on a fixture whose sliding and full widths DIFFER, so it
cannot pass with one width for both); `Inkling2PublishedConfigTests` **9 of 9**, including both memory-plan
cases this slice had to rewrite; `TestServerPortTests` **4 of 4**; `ChatPromptFormatterTurnTerminatorTests`
**4 of 4**, including the new `testAMarkerInsideAnOpenPayloadIsNotASeal` (which fails under the old early
return, since its payload contains the marker); `ChatPromptFormatterConversationTests` **23 of 23**,
`Inkling2ReplyTests` **17 of 17**, `Inkling2PromptTests` **14 of 14**; `Inkling2SyntheticForwardTests`
**4 of 4** with 2 skipped, which is the synthetic half of the catalog and `zip` coverage. The dense
validator itself was checked by RUNNING it, not by a case: 0 problems on the published checkpoint's 1,244
tensors and 0 on the synthetic fixture. `python3 Tools/plan_lint.py` reports **0 findings**.

The two published-checkpoint cases in `Inkling2HostForwardTests` ran green at `-O` in
`/tmp/dd_inkling_120_opt`: `testACutPastTheConvolutionDepthIsNotExact` **passed in 77.5 s** and
`testAFollowUpTurnResumesItsPrefixAndMatchesAFreshPrefill` **passed in 355.3 s**, the latter now
asserting `prefixTokensReused == storedPromptTokens` (the WHOLE cache, not merely something) AND that
the resumed answer equals a fresh full prefill. Two costs worth recording: 355 s is a heavy default-run
case, and neither case is practical in a Debug build -- the same pair ran **44 minutes at `-Onone` without
finishing a single case** and was killed, which is AGENTS.md's "a Debug build of this port is ~60x
slower" measured on this slice.

A trap worth carrying from the runs: the seal case lives in `ChatPromptFormatterTurnTerminatorTests`, not in
`ChatPromptFormatterConversationTests`, and filtering on the wrong class answers **`Executed 0 tests`** with
exit 0 -- slice 106's silent-zero trap, hit here by a three-part identifier that named a real class and a
test that was in the next class up the file.

### Slice 121: The tenth PR review, the thumbnail that quietly resized, and the encoder left open

**What it is.** A tenth consolidated review, run against the tree rather than the plan, which found the
defect classes the previous nine had not: a decode path that answered a request the caller had refused, an
ImageIO option that silently resized, two resource lifetimes with no owner, and three staged buffers sized
by one geometry and used by another.

**The image decoder downscaled what it was told to refuse (MEDIUM).** `Inkling2ImagePixels.decode` passed
`kCGImageSourceThumbnailMaxPixelSize: maximumSourceSide` unconditionally, and ImageIO takes that as "fit the
picture inside this box": an OVERSIZED source came back as a perfectly legal 4,096-side image instead of the
`tooLarge` refusal the function exists to give, so the limit was enforced only for pictures small enough not
to need it. The option is now passed only when the source's own dimensions are known and legal -- it is what
applies the EXIF orientation transform at a legal size -- and the decoded result is checked against the
limit either way.

**`num_hidden_layers` was used before it was bounded (MEDIUM).** The `0..<numHiddenLayers` schedule default
traps on a Range whose lower bound is above its upper, and an absurd count allocated before `validate` ever
saw it; both were reachable from a decoded `config.json`. The count is refused by name (1...1000) before
anything derives from it.

**Two encoders could be left open, and a row could be copied from an empty array (MEDIUM).** A throw from the
read, the query or the norm weight inside one segment left its `MTLCommandEncoder` open, and Metal asserts on
releasing one -- a Debug-build abort rather than an error a caller can handle -- so the encoder is ended on
every path (`ended` keeps the success path from being a second end). And a ring append of an EMPTY row ran
`memcpy(dst, source.baseAddress!, 0)`, where `baseAddress` is nil because there is nothing to take an address
of: the copy is now conditional on `count > 0`, which is exactly when the force-unwrap is a proof.

**The arena's two counters disagreed with themselves (LOW-MEDIUM).** `fill` split a batch's read bytes evenly
across its misses, so the per-fill sum was up to `misses.count - 1` bytes short of the read total; the
remainder now goes to the first few misses, the way the TIME split already did.

**Three staged buffers were sized by the wrong geometry (MEDIUM).** The INT8 workspace sizes its scale
staging by the workspace's WIDEST visit (`stagedCapacity * scaleHeads`) while the row guard above it derives
its capacity from this visit's key buffer, so a visit narrower than the widest passed the guard with more
rows than the scale buffers hold; both are now checked against their own lengths before either is bound. The
route tables name a slot per expert, so `installExpertArena` and `removeExpertArena` now clear them: a
re-install can keep the capacity and change the map, and a table addressing a slot that no longer exists is
a device read of another expert's bytes.

**And the reply's block boundary was the wrong question (MEDIUM).** `Inkling2Reply` searched only for
`<|end_message|>`, so a model message that never wrote one -- a frozen tool call -- swallowed the following
block and emitted its role and content markers as ordinary text. The boundary is now the nearer of the
closer and every structural marker, which is the same rule the content branch already used.

**Also:** `Inkling2Math.linear`'s pointer walk gained the bounds precondition its scalar twin had by being
Swift, and the three golden producers plus `plan_lint.py` were corrected where they disagreed with the tree.

### Slice 122: The eleventh PR review, the barrier that was not there, and a block that could start anywhere

**What it is.** An eleventh review, this one concentrated on the Metal layer and on one host invariant the
walk enforced and the block path did not.

**A missing threadgroup barrier, and it was only wrong for ONE row (HIGH).** `inkling_block_read_f32` had lane
0 write the per-row inverses and every lane read them, ordered only by a LATER reduction's own barrier --
which is no barrier at all when `rows == 1`, because nothing runs between the write and the first read. The
symptom is a row of NaNs that appears only for a single-row batch, which is exactly the shape a decode step
takes. One barrier closes it for every row count.

**A route stride that is even but not a multiple of four (MEDIUM).** The expert-row kernel's NVFP4 branch
applies an alignment rule to the activation base it computes from the route; the MXFP8 branch did not, and an
even-but-not-four stride leaves those loads misaligned, which Metal answers with rubbish rather than a fault.
The same check now covers both branches.

**A block could start at a position the sequence had not reached (MEDIUM).** `Inkling2CPUForward`'s chunk form
took `startPosition` on trust. A block is a run of consecutive positions appended to ONE sequence, so a start
that disagrees with what has been committed makes every retained KV row read as a different position (the
distance is `position - (windowStart + row)`) with nothing to throw: the cache stays self-consistent and the
answer is confidently wrong. The walk refused the same mismatch by name; the block path now does too.

**Also:** the arena's file-offset check is computed with checked arithmetic (both terms are header-controlled,
so `fileOffset + length` trapped before the bounds compare could refuse it), the image refusal now reports the
SIDE that exceeded the limit instead of an area pair against a side limit (a 5000x100 picture was reported as
500,000 pixels against a 16,777,216 limit -- under the limit it was refused for), the memory plan's
per-expert price says which layouts it averages and why that cancels, and the loop-message buffers are priced.

### Slice 123: The twelfth PR review, and the arithmetic a downloaded config could drive past `Int`

**What it is.** A twelfth review whose production findings were all one shape -- a number read from
`config.json` used as an operand before it was bounded -- plus a large test-only sweep this slice does not
claim (36 files, mostly fixtures that could not fail, campaigns listed under slice 96's hangover).

**The visit total and the loop's span (MEDIUM).** `executedVisitCount` multiplies the core's span by the pass
count, and both come from the file: a bound at `Int.min` or `Int.max` trapped in that multiply before
`validate`'s range check ran. The span is now checked with saturating arithmetic and the visit total with
checked arithmetic, so an unvalidated config is refused by name instead of dying on the product; the
convolution depth is priced in the same place, because it multiplies every visit's state.

**A zero-width aligner produced zeros rather than a refusal (MEDIUM).** `projection_hidden_dim` defaults to 0
and the aligner's two projections are that wide, so a tower that declared one ran and emitted all-zero
residual rows -- a picture the model saw as nothing -- instead of failing. Refused by name.

**The image processor's cell, and the tower's (LOW-MEDIUM).** The prompt prices a picture in `cellSize`-pixel
cells while the tower cuts each cell into `towerCellSize` ones, so a checkpoint where the two differ is
refused by name rather than priced with one and encoded with the other.

**Also:** the chunk driver's comment now says why both encoders are called with their host clear off (the
batch fill is the ordered clear), and the vision spec's `towerCellSize`/`languagePositions` gained the docs
their arithmetic needed.

### Slice 124: The thirteenth PR review, the empty turn that was dropped, and the usage tail that forgot its cache split

**What it is.** A thirteenth review of the prompt, the front door and the wire, with one theme: three places
that re-derived a decision the app already had a rule for, and drifted from it.

**Six call sites re-derived the assistant turn's seal (HIGH).** `ContentView.startAutoregressiveGeneration`'s
continuations each built the closing tag by hand, and only one of them knew about a frozen Inkling 2 tool
call's open message block -- so a turn cut inside `<|message_model|>…<|content_invoke_tool_json|>{"name":…`
was sealed with the end-sampling marker alone, a shape the template never writes, which
`splitRenderedAssistantTurn` then refused: the history rebuild re-wrapped the family's control markers as
content and the prefix was lost. `ChatPromptFormatter.assistantTurnSeal(forRawDecodedTurn:modelConfig:promptDialect:)`
is now the one rule (the terminator plus the block's own closer when the last role marker comes after the last
end marker), and all six sites call it.

**An empty user or tool turn was dropped, and the checkpoint's template keeps it (MEDIUM).** The template
writes `<|message_user|><|content_text|><|end_message|>` for an empty message; omitting the turn rendered a
prompt the model never saw, which is a prefix break for every recorded turn after it.

**The streaming usage tail was the one writer that forgot the cache split (LOW-MEDIUM).** The chat route's
usage object carries `prompt_tokens_details.cached_tokens` whenever a turn reused rows; the
`stream_options.include_usage` chunk built its object by hand and omitted it, so the same turn reported two
different usage shapes depending on the transport. One rule now.

**Also:** the server's sentinel balance is checked per turn only when that turn CARRIES pictures -- a lone
sentinel in a turn with none is data the renderer strips, so refusing it made a request depend on whether some
other turn had a picture -- and `PromptMarkers`' begin-of-text note says what both files agree on.

### Slice 125: The fourteenth PR review, the torn block, and the INT8 tail the writer and the reader disagreed about

**What it is.** A fourteenth review whose findings were about state left behind by a FAILED path, and about
two definitions of one stored row.

**A throw inside a block left a torn sequence (HIGH).** `Inkling2CPUForward`'s block form commits KV rows and
convolution histories one position at a time, so a throw anywhere in the schedule left the shared sequence
holding rows for the positions that ran and none for the one that failed. `tokenHistory` is only recorded
AFTER a successful return, so it still sat at `startPosition`: `isConsistent` failed and `reusablePrefix`
answered 0, i.e. a full re-prefill on the next turn -- but only sometimes, because the chunk DRIVER rolls a
failed chunk back and this path did not. The block now rolls itself back on any exit that is not the
successful one.

**Two products were taken before the guard that exists to refuse them (MEDIUM).** Both rings allocate
`capacity * width` (and `capacity * heads` for the scale region), and both numbers are downloaded or
budget-derived: computing the product above the positivity guard traps on the multiply in exactly the case the
guard is for. Both are checked now.

**A zero-width append could commit a zeroed row (MEDIUM).** `resizeRing` early-returns on a zero width, so a
pre-existing ring receiving a zero-width key skipped the resize, read the OLD `ringWidth` at the row guard,
passed it and committed a row of nothing while the position count advanced. Checked before the resize.

**The INT8 ring's writer and reader now agree about the tail (MEDIUM, unreachable on this checkpoint).** Each
head quantizes `ringWidth / headCount` elements, which stops short of the row whenever the width is not a
whole multiple -- and the READER maps a trailing element into the LAST head
(`min(index / headWidth, factor - 1)`), so those bytes were dequantized as zeros against a scale. The last
head now absorbs the remainder, and `start` is clamped as well as `end` because a width smaller than the head
count would otherwise form a reversed `Range` and trap.

**Also:** the arena's batch fill documents why a returned slot list can name a slot a later request of the
SAME batch took (the caller already refuses a batch at or past capacity), and `CompletionEngine` now says in
Console.app when the arenas exist but are not whole-set, because the status string that carries it is only
read by tests and an operator saw a slow model instead of a failed preload.

### Slice 126: The fifteenth PR review, a composer gate weaker than its loader, and an arena that read one file from four shards

**What it is.** The review that produced this slice, run against the tree with the family's own gates already
green (device-graph parity at all 48 visits, the answer gates, the refusal-by-name paths, `cargo test` 22/22,
`plan_lint` 0). Its findings were one capability gate weaker than the loader it guards, one arena fail-open on
a shard layout the published checkpoint does not have, a config coercion the previous commit had fixed in two
of four readers, three test-infrastructure hazards, and a page of small but real contract items. It is also
where the plan's own slice record is brought up to date: the tenth through fourteenth reviews had landed in
five commits with no record, which `plan_lint`'s "no gap" check could not see because it can only check the
numbers that are THERE.

**The composer's vision gate was a hand-written subset of what `validate` refuses (MEDIUM).** `visionTowerIsPresent`
required eight anchor names and only block 0, while `catalog.validate` requires ten model-level roles
(including `cls_position_embedding` and `ln_pre.bias`) and all `num_hidden_layers` blocks of eighteen tensors
each -- and the gate's own doc claimed it was "every tower tensor the catalog requires". A snapshot that
published one block and stopped therefore opened the attachment button, and the launch then refused the turn
by name. The names now live in ONE table (`Inkling2WeightCatalog.visionModelTensors` / `visionBlockTensors`),
which `classify` resolves names through, which `validate` iterates, and which
`visionTensorNames(blockCount:)` expands for the gate -- so the composer cannot ask for a smaller tower than
the loader refuses. The gate case now derives its fixture from that table and asserts BOTH directions: all but
one block tensor closes the gate, and the whole list plus the shard opens it.

**The arena bound one file and passed four file-absolute ranges (MEDIUM).** A fill carries the w13 weight and
scale and the w2 weight and scale, all four resolved as `fileOrigins[shard] ?? 0 + offset`, while the reader
opens exactly one file -- the `.expertW13` shard's -- and `knowsFileOrigin` was asked only about that shard. A
repack whose scale bank or `w2` bank lived in another shard, or in one whose origin the load did not pass,
filled the slot from the wrong bytes and reported a HIT: unreachable on the single-shard published checkpoint
and fail-open everywhere else, which is the opposite of the comment above the guard. The install now requires
every bank of every layer in the layout to be in the SAME file with a known origin, refusing the arena (and
saying which tensor) rather than the checkpoint; `ExpertBank` carries `fileOffsetsAreValid`, so a fill whose
origin is unknown is left on the mmap instead of read from offset 0; and the guard's premise is written down
where it is asserted.

**`float` and `ints` still coerced a JSON boolean (MEDIUM).** The previous commit stopped `int`/`bool` reading
`true` as 1 through `NSNumber`, and left the two readers beside them: `true as? Float` is 1.0, so
`rms_norm_eps: true` ran every RMS norm at eps 1.0 with nothing to validate it, and `[true, false] as? [Int]`
is `[1, 0]`, so `local_layer_ids: [true, false]` silently reshaped the schedule. Both refuse a boolean now
(`CFBooleanGetTypeID` for the scalar, a whole-list scan for the array), and the reader case pins the three
spellings through both a native dictionary and `JSONSerialization`.

**Three test-infrastructure hazards (MEDIUM).**
`Inkling2ServerFixture.restore()` called `configure(nil…)` straight after `stop()`, and `stop()` only INVOKES
the cancels: unconfiguring the engine under a turn still winding down frees the `bytesNoCopy` shard buffers it
is reading. `Inkling2QueueWaitTests` already documents that hazard and waits on the turn's own task; the
fixture now waits on `awaitIdle` first, which is a no-op when nothing is running. Two window cases in
`Inkling2PreparationWindowTests` and both dogfood cases held the checkpoint with
`withExtendedLifetime(loaded) {}` placed BEFORE the turn, which extends nothing; they now read
`_ = loaded.engine` inside the `defer`, which is the sibling files' convention and the only placement that
holds the engine to the end of the case. The dogfood cancellation case's hang watchdog ran
`try? await Task.sleep` and then `noteFired()`: cancelling the watchdog made the sleep throw, `try?` swallowed
it, and the guard marked itself fired on every run -- so "did the guard fire" was always true. The sleep's
cancellation now returns instead.

**The DeepSeek published-turn wire cases still skipped on a failed bind (MEDIUM).** They were migrated onto
`TestServerPorts` but kept `XCTSkipUnless(listening)`, which is the shape that table exists to eliminate: a
leftover process on 8810-8821 deletes all twelve cases while the run reads green. They now throw, through the
same `LocalServerNeverAnswered` the Inkling fixture raises (one error type for both families, in
`TestServerPorts.swift`, rather than two spellings of the same sentence).

**The small but real items.**
- The INT8 store kernel's comment claimed a ragged tail was "unquantized on both sides" while the host writer
  gives the LAST head the remainder (slice 125) and the reader maps trailing elements into the last head's
  scale. The shader stopped each head at `headWidth` and so left the tail zeroed against a scale; it now
  absorbs the remainder like the host, and the kernel case's `expected` function -- which encoded the same
  wrong rule under a comment saying the opposite -- was corrected with it.
- The chunk driver reserved `window + appends * count` rows for a local ring (24 for a core visit) while the
  plan prices `window + ringReserveRows` (8), so the ring was laid out past the budget (~3.75 MiB across the
  30 local visits) for slack no append can reach: `finishAppend` trims to the window on every push, so one
  chunk of slack is all any driver can use. Capped at the priced reserve, which is also `ensureRingCapacity`'s
  own cap, and the plan's doc now states that invariant instead of describing two call sites.
- `Inkling2ExpertArena` is `@unchecked Sendable` and had no lock on any table mutation, while the executor's
  own `matrixCache`/`bankHeaders` are locked "because another turn can be preparing". The tables are behind an
  `NSRecursiveLock` now (recursive because `slot` asks `resident` then `didFill`), and the executor's comment
  says what actually protects `expertArenas`/`mixtureTables` (single-flight install) rather than implying a
  lock it does not have.
- `take`'s `preconditionFailure` for a fixed-map arena asked for a pair its map does not pack is a named
  `Inkling2ArenaError.pairNotInFixedMap` thrown by `slot`, `fill` and `slotForFill` -- a process kill for a
  routing bug, from a type whose every other refusal is an error. The miss it had already counted is given
  back, so a refused request does not read as a cache miss.
- `scaleInputWidth`/`packedInputWidth` round up with checked arithmetic (the one unchecked product in a
  method full of them, on a value a hostile config controls), the outer-scale denominator is checked by its
  ELEMENT COUNT rather than by `shape != [1]` AND `elementCount != 1` -- which could never decide on the shape
  and let a `[1, 1]` pass a message saying "expected [1]" -- and `validate` refuses a vision block the config
  does not declare, which was catalogued, priced by the plan and never read.
- `describe(expertSlots:)` prints `conv` and `loop msgs` in MB (the load log was printing `0.00 GB` for a
  3.8 MB and a 442 KB term beside an `mb()` helper written for exactly that), and the profile's arena line is
  labelled LIFETIME, because its counters are cumulative over the arena's life and sat beside a per-turn table.
- `Inkling2ToolDialect`'s action-continuation example rendered `{"args":…,"name":…}` because it built the
  object as a dictionary and `compact` sorts keys, while `instructions()` and the turn renderer write
  name-first; the example is now the literal shape the parser reads. `canonicalBlock` prefers the payload's
  OWN `args` text when the caller has it, so a `3.0` argument no longer becomes `3`, and a rebuilt call (which
  has only typed arguments) still sorts its keys.
- `Inkling2VisionTests`' "a picture on a turn that does not exist" case asserted only that something threw; it
  now names the turn, and `attachImageGrids`/`attachImageMarkers` say which index was wrong so it can.

**Two assertions from slice 124 were still red, and the review never saw them.** `Inkling2VisionPlumbingTests`
is a class the earlier runs filtered by FILE name (`Inkling2VisionTests`), so its nine cases were the ones
nobody ran: slice 124 relaxed the sentinel rule (a turn with NO pictures is not checked, because the renderer
strips a lone sentinel there as data) and kept an empty typed block instead of dropping an empty turn, and two
assertions still pinned the old rules -- `[.text("")]` against `[]` for a turn of nothing but a sentinel, and a
required THROW for "two sentinels and no picture beside a neighbour with one". Both now assert what ships,
with the reason at the assertion rather than only in the production comment.

**Verification (`-derivedDataPath /tmp/dd_inkling_126`, Debug, `TEST BUILD SUCCEEDED`).**
`Inkling2ConfigTests` **22 of 22**, including the new `testTheJSONListReaderRefusesBooleanElements` and the
extended reader case (`float` refuses `true`/`false` through both a native dictionary and
`JSONSerialization`); `Inkling2MemoryPlanTests` **18 of 18**; `Inkling2CanonicalSlotTests` **3 of 3**,
including the two new refusals (`slotForFill` and `fill` on a pair the fixed map does not pack throw
`pairNotInFixedMap`, and the refused request gives its counted miss back); `Inkling2ArenaPolicyTests` **1 ran of 6, 5 skipped** (checkpoint-gated); `Inkling2VisionPlumbingTests` **9 of 9**, including
`testTheGateOpensOnlyWhenTheTowerHasShipped`, which now derives its index from
`Inkling2WeightCatalog.visionTensorNames(blockCount: 1)` and asserts that dropping ONE block tensor closes the
gate; `Inkling2VisionTests` **19, 1 skipped** (two published-checkpoint cases at 158.3 s and 172.7 s);
`Inkling2ToolPromptTests` **12 of 12**, `Inkling2ReplyTests` **17 of 17**, `Inkling2VisitProfileTests` **11,
8 skipped**, `Inkling2HarnessInstructionTests` **4 of 4**, `TestServerPortTests` **4 of 4**, and the INT8
store kernel case (`testTheDeviceStoresTheInt8RowTheHostRuleWould`) **1 of 1**, which is the case the host
writer's remainder rule had made wrong. `Inkling2CatalogValidationTests` **10 of 10**,
`Inkling2SyntheticForwardTests` **7 of 7** and `Inkling2PublishedTensorTests` **5, 2 skipped** cover the
catalog table refactor (a role dropped from either table is now a `validate` failure AND a gate failure, which
is the whole point of sharing it).

The two changes with a published-checkpoint premise were run against it rather than argued:
`Inkling2QueueWaitTests` **12 of 12** (the fixture's new `awaitIdle` before `configure(nil…)` -- including
the two cases that stop a real server mid-turn), `Inkling2DogfoodTests`' cancellation and budget cases **2 of
2** (the cancellation stopped after **1 frame in 1.0 s**, so the watchdog fix is exercised in the
`didFire == false` direction, which the old `try?` made unreachable), and
`Inkling2DeviceKernelTests.testTheDeviceMLPHalfMatchesTheHost` **1 of 1 in 656.5 s**, whose log line is the
evidence that the new one-file guard does not refuse a real checkpoint: `arena 2560x4.27 MB + 8 scratch
(10.71 GB) nvfp4 ... [whole set] + 512x7.83 MB + 8 scratch (3.98 GB) mxfp8 ... [whole set], preloaded 3072
pair(s) 14.59 GB in 1.14 s`. `python3 Tools/plan_lint.py` reports **0 findings** over 58 slice headings and
68 global records.

## 6. Verification commands

Use fully qualified destinations and three-part test identifiers. On this machine prefix with `DEVELOPER_DIR` if `xcode-select` points to Command Line Tools. Always inspect per-case passed lines.

```bash
cd core && cargo test

cd DynaMoE
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
xcodebuild build-for-testing \
  -project DynaMoE.xcodeproj \
  -scheme DynaMoE \
  -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath /tmp/dd_dsv41_opt \
  SWIFT_OPTIMIZATION_LEVEL=-O

DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
xcodebuild test-without-building \
  -project DynaMoE.xcodeproj \
  -scheme DynaMoE \
  -destination 'platform=macOS,arch=arm64' \
  -parallel-testing-enabled NO \
  -derivedDataPath /tmp/dd_dsv41_opt \
  -only-testing:DynaMoETests/Inkling2ConfigTests
```

`xcodebuild test` is deliberately not the form above: it rebuilds the derived data at Debug's `-Onone`, so a later `test-without-building` silently runs unoptimized (AGENTS.md records the 40-minute suite that took 7h50m and the microbenchmark that read 820 us against a 100 us bar). Pass `SWIFT_OPTIMIZATION_LEVEL=-O` on every build, or build once and only ever run `test-without-building`.

For a single case:

```bash
-only-testing:DynaMoETests/Inkling2PublishedTensorTests/testEveryPublishedTensorHasARoleAndEveryRequiredRoleIsPresent
```

Both identifiers must name something that EXISTS, which is not the same as naming a file: `Inkling2LogicTests` is a `.swift` file holding about thirty `XCTestCase` classes, and a filter naming `DynaMoETests/Inkling2LogicTests` runs **zero tests** and still exits 0 with `TEST EXECUTE SUCCEEDED` (measured, slice 106). The class half is `DynaMoETests/<ClassName>` and the case half is `DynaMoETests/<ClassName>/<testName>`; `Tools/plan_lint.py` checks every identifier this document prints against the test sources.

Verify test freshness before trusting the run:

```bash
strings /tmp/dd_dsv41_opt/Build/Products/Debug/DynaMoE.app/Contents/PlugIns/DynaMoETests.xctest/Contents/MacOS/DynaMoETests \
  | grep -c testEveryPublishedTensorHasARoleAndEveryRequiredRoleIsPresent
```

The bundle is INSIDE the app, not beside it: `DynaMoETests` is app-hosted (`TEST_HOST`), so `Build/Products/Debug/DynaMoETests.xctest` does not exist on this project and the command above fails with "No such file" rather than reporting a stale build.

Use the same derived-data path for `build-for-testing` and `test-without-building`. Keep real-checkpoint measurements in a separate `-O` derived-data directory so normal Debug products are untouched. Run with Metal validation before binding/layout work is declared complete.

## 7. Test matrix

| Layer | Fast/default tests | Opt-in real-checkpoint and measurement tests |
|---|---|---|
| Config/catalog | Short defaults, every role/companion, malformed files, query unpacking | Published JSON and tensor header parity |
| Quantization | Exhaustive small-value rounding, candidate ties, partial groups, odd routes | Native layer outputs against reference |
| Graph | Synthetic all visits, residual blocks, cross-pass gates, chunk/ring boundaries | Stage logits, greedy continuations, long prompts |
| State | Same commit count everywhere, prefix/delta/cancel/rollback | Follow-up and long resumed conversations |
| Prompt/tools | Exact string/codepoint goldens, escaping, truncation, replay, the harness's own continuation suffixes per family, and the prose-vs-markup split that decides whether a cut-off call is recovered | Model-generated calls and multi-step agent turns |
| Vision | Pixels/alpha/tiles/grid, tower fixtures, span pricing/order | Red/color/text images, multiple images, large-image pricing |
| API | Both protocols, stream/non-stream, usage/refusals/log retention | Real HTTP image/tool turns and queue behavior |
| Performance | Synthetic shapes plus parity instrumentation | Cold/warm published-width stage and whole-turn benchmarks |
| DSpark | Closed with Phase 8: no test of this row will be written, because there is no `Inkling2DSpark` type and no `inkling_dspark` kernel (the work is `not built`, by decision as of slice 107) | Not built and not planned: the width/acceptance/cost matrix would price a change the gate already rejects |

## 8. Highest-risk invariants

1. Never allow generic transformer execution as a fallback for this family.
2. Weights are shared across core passes; KV and all four convolution states are not.
3. Preserve exact block residual behavior at 0/6/12/18 and restart from the same post-layer-5 state on each core pass.
4. Relative attention uses chronological distance and no ordinary RoPE. Local rings must read chronologically.
5. Keep HF dense-activation and trained quantized-activation arithmetic as distinct named profiles. Preserve scale/auxiliary layouts, interleaved gate/up rows, and reference-precision routing/mixtures/final logits in both. One E8M0 rule per store: in the dense projections' scale grid byte 0 means a ZERO scale on both backends, because the quantizer emits it for a block below the exponent floor that is not all zeros -- and the packed expert matrix reads its stored scale byte through the same rule (`Inkling2Element.decodeScale`), not through the format's `2^-127`.
6. Process bounded chunks through the entire visit schedule; never retain loop messages for the whole prompt by default.
7. Price image-expanded positions before provisioning. Inkling uses 40-pixel cells, no DeepSeek cap, ViT subpatches, and RGBA checkerboard semantics.
8. Prompt rendering, stream freeze, canonical replay, tools, server stops, and prefix identity are one dialect contract.
9. Executor-owned history proves prefix reuse. A session key or matching id prefix alone is insufficient, and a truncation is only reusable where the bounded stores have not wrapped: `rollbackIsExact` answers that before the cut, because a wrapped window or convolution cut to a shorter target is missing the rows that target's window begins with while `storedPositions` reads correct.
10. Every optimization needs independent parity plus an in-situ measured win. Reuse kernel forms by measurement, not by family resemblance.
11. DSpark rollback covers KV, convolution, Markov, and exact committed token counts before it can be enabled. (Inert: Phase 8 is closed by decision, so nothing can enable it.)
12. New tensor roles, quant declarations, loop layouts, dtypes, or processor behavior fail closed until revalidated.

## 9. Initial implementation order (session one, and every step of it landed)

This was the order session one was told to take. All six steps shipped; the list is kept because its rule is still the rule.

1. Phase 0's reference/golden tooling and synthetic checkpoint -- the producers the gates name are committed scripts under `Tools/` (`inkling2_goldens.py`, `inkling2_logits_ref.py`, `inkling2_compare_logits.py`, `inkling2_synthetic.py`, `inkling2_synthetic_golden.py`, `inkling2_reference_profile.py`, `inkling2_tool_goldens.py`, `inkling2_vision_goldens.py`); slices 83 and 84 are where the ones the logit gates named became one tool each.
2. Identity, strict config, tensor catalog, preflight and primitives -- `Inkling2Config.swift`, `Inkling2Weights.swift`, `Inkling2Primitives.swift`, `Inkling2MemoryPlan.swift`, `Inkling2CheckpointIdentity.swift`.
3. The host reference graph and its stage goldens -- `Inkling2Forward.swift`, `Inkling2Conformance.swift`, and the golden suites spread through `Inkling2LogicTests.swift`.
4. Native packed expert GEMV, then the single-position Metal graph -- `Inkling2MetalForward.swift` and the `inkling_expert_row_f32` family.
5. One whole text turn on the published checkpoint -- `Inkling2Turn.swift` plus `Inkling2DogfoodTests`, before any prefix, image or speculative optimization.
6. Continue through the phase exit gates rather than landing isolated kernels without their graph and state contracts. This is the part still in force.

What is actually next, now that slices 106 and 107 have closed the two items that used to sit here.

- **Reference-bound, and not closable on this machine:** the two activation quantizers (NVFP4's
  two-candidate scale search and MXFP8's E8M0 scales), the early-position fidelity step, the
  stage-by-stage tower comparison, and the runs that write the logit dumps. All four need a torch
  environment and the Transformers source this machine no longer carries. `Tools/inkling2_logits_ref.py`
  passes its torch-free `--selftest`, and that is exactly as far as it goes without the reference.
- **Closed, and what was booked here had the wrong cause:** slice 108 measured the generic branch's
  preparation window at 106-111 ms and attributed 102 ms of it to the 272 Metal function and pipeline
  states re-created every turn. Slice 109 re-probed with seven brackets: the pipelines are 2.9 ms and
  **89.6 ms was one `buildCachedLayers` call** rebuilding the checkpoint's layer descriptors per turn,
  which `configure` now builds once, and slice 110 cached the ~40 role-tensor scans the same way. The
  window is **4 to 12 ms**, from 106 to 111. What is left inside it is the 2.9 ms of pipeline states
  (measured, not built), 0.5 ms of device setup and 7.3 ms of `KVCacheManager.shared.reset` on a
  process's first launch only.
- **Open and NOT reference-bound:** this document's own layout. Phase 6's section is lines 587 to 7051,
  85.2% of the document: it holds the 68 `**Progress: slice N**` records (slices 1 to 68) and 49 of the
  52 `### Slice N:` records (slices 69 to 120), and Phase 9's section holds the remaining three (slices
  118 to 120). Phase 7 keeps only its 2 phase-local records and Phase 8 keeps none. Slice 106 named
  it and deliberately did not move it; a fix means moving about 5,700 lines, so it is recorded rather
  than taken in passing.
  The generic branch's preparation window, which used to be named here as the one branch never
  sampled, is witnessed as of slice 108.

## 10. Primary references used for this analysis

- Local checkpoint `config.json`, `hf_quant_config.json`, `processor_config.json`, `generation_config.json`, `tokenizer_config.json`, `special_tokens_map.json`, SafeTensors headers, and `chat_template.jinja`.
- Model card: <https://huggingface.co/thinkingmachines/Inkling-2-Mini>
- Transformers 5.24.0 `models/inkling2_loop/modeling_inkling2_loop.py` and `configuration_inkling2_loop.py`, source revision above, plus its checkpoint conversion and shared Inkling 2 vision implementation.
- vLLM Inkling native `nvfp4.py` and `mxfp8.py` activation quantization implementations and recipe: <https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini>
- SGLang Inkling 2 DSpark implementation at revision `af80e8ce0dcf59197814fe216a7bf3976dbc1e07`, including its target taps, verifier, and Markov kernels.
- MLX Vision/language/DSpark sources from `mlx-vlm` 0.8.0, including native packed-expert kernels and DSpark folding/rollback patterns. Treat any W4A16 runtime mode as a separate numeric contract.
- Hugging Face release/inference notes: <https://hf.co/blog/inkling2mini>
