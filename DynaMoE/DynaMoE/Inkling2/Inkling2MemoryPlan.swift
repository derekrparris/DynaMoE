//
//  Inkling2MemoryPlan.swift
//  DynaMoE
//
//  Where an Inkling 2 turn's bytes go.
//
//  Unlike DeepSeek-V4.1, whose latent cache is nearly free and whose Engram
//  tables dominate, this model's KV is a real constraint and its weights are
//  small enough to be mostly resident. The three unusual terms:
//
//    * Executor state is per VISIT, not per physical layer. Eight visits own a
//      growing full-attention cache; the other forty are bounded rings. The
//      naive "48 full caches" figure at 1M context is 206 GB, which is why the
//      plan refuses to price it that way.
//    * Four convolution states per visit, FP32, fixed per sequence:
//      48 visits * (2304 + 1024 + 1024 + 2304) channels * 3 history values * 4
//      bytes = 3,833,856 bytes.
//    * Loop messages are same-position, so a bounded chunk carries them and
//      they are released when the chunk commits: nothing here grows with the
//      prompt.
//
//  Getting this arithmetic wrong is how a 19.5 GB checkpoint appears to "fit"
//  and then pages itself to death, so it is computed once from the config and
//  the tensor catalog before anything is allocated.
//

import Foundation

nonisolated public struct Inkling2MemoryPlan: Sendable, Equatable {
    public let contextLength: Int
    /// Bytes per stored KV element: 2 for FP16/BF16, 1 for DynaMoE's FP8
    /// (INT8) storage, 4 for FP32. The precision enum lives outside this type
    /// because it is internal to the app module.
    public let kvElementBytes: Int
    /// Bytes of FP16 scale one (token, KV head) carries on each of K and V in
    /// the INT8 store, and ZERO for the stores that have no scales.
    ///
    /// This is a real term, not a rounding: the INT8 record is
    /// `2 * heads * headDim` bytes of elements PLUS `2 * heads * 2` bytes of
    /// scale, and the plan priced only the first. The omission was admitted at
    /// the call site at ~1.5%, which is 1.5% of the context
    /// `affordableContextLength` promised and the executor then had to allocate.
    public let kvScaleBytesPerHead: Int
    /// K+V bytes one token costs across every full-attention visit: the
    /// growing part of the cache, which is what a context budget is spent on.
    public let bytesPerPosition: Int
    /// The DEVICE's copy of one sequence's K and V, per position: the
    /// executor stages the rows an attention dispatch reads into two buffers of
    /// its own, so the staging is a second copy of the growing cache at the same
    /// element width. It is not per visit -- one buffer holds the sequence --
    /// and a plan that ignored it priced a context the workspace could not
    /// allocate: at the checkpoint's 1M declaration the two buffers are 8 GiB
    /// on their own at FP32 (2 x 1,024 values x 4 B x 1,048,576 positions),
    /// which is what an app turn tried to allocate on 16 GB.
    public let kvStagingBytesPerPosition: Int
    /// Growing full-attention caches: eight visits x K+V x head_dim x kv heads.
    /// The published figure the plan's KV table quotes, which is the same
    /// product as `contextLength * bytesPerPosition` -- `cacheBytes(positions:)`
    /// derives it from that price rather than multiplying this field out again.
    public let fullAttentionCacheBytes: Int
    /// Bounded rings: forty visits x K+V x head_dim x kv heads x (window + one
    /// chunk of reserve, see `ringReserveRows`).
    public let localRingBytes: Int
    /// Four FP32 convolution states per visit.
    public let convolutionStateBytes: Int
    /// One chunk's cross-pass messages: 4 per core layer per position.
    public let loopMessageBytes: Int
    /// Dense (non-expert) weights, from the catalog.
    public let denseWeightBytes: Int
    /// Routed experts' packed bytes for ONE resident slot: the weights AND both
    /// block-scale banks, because a slot is a byte copy of all four ranges, and
    /// the MEAN over the layers that carry banks. The two published layouts are
    /// not close -- an MXFP8 slot is about 1.8x an NVFP4 one -- and the mean is
    /// safe only because `installInklingExpertArenas` divides each layout's
    /// share of the budget by that layout's OWN slot size, so it cancels. Do
    /// not use this number to reason about one layout's resident set. The
    /// per-expert amax is not
    /// here -- it is one scalar read into a route entry, never stored in a slot.
    public let bytesPerExpertSlot: Int
    /// Bytes of expert scratch the streamer allocates BESIDE the residents: one
    /// slot PER LAYOUT per expert of a visit's routing, read through on an
    /// admission bypass. They are real buffers, and `installInklingExpertArenas`
    /// allocates them on top of the residents, so a plan that priced only the
    /// residents left the arenas' scratch outside the budget it was sized
    /// against. Bytes rather than a slot count because each layout's scratch is
    /// its OWN slot size: the mean slot this plan carries for the residents
    /// would under-price the wider layout's share (about 19 MB at the published
    /// checkpoint).
    public let expertScratchBytes: Int
    /// Vision tower bytes, counted separately from the text budget.
    public let visionWeightBytes: Int
    /// DSpark sidecar bytes, counted separately again.
    public let sidecarWeightBytes: Int
    /// Why this plan cannot be used, or nil. `make` cannot throw (its callers
    /// take a plan), so a term that a downloaded config or shard header made
    /// unrepresentable is named here: the affordability answers return their
    /// floor and the turn's preflight refuses the prompt by name.
    public var refusal: String? = nil

    /// A product of factors, or nil when it does not fit an `Int`. Config
    /// values and shard-header dimensions are downloaded numbers, so no plan
    /// arithmetic may trap on them.
    static func product(_ factors: [Int]) -> Int? {
        var result = 1
        for factor in factors {
            let (next, overflow) = result.multipliedReportingOverflow(by: factor)
            guard !overflow else { return nil }
            result = next
        }
        return result
    }

    static func sum(_ terms: [Int]) -> Int? {
        var total = 0
        for term in terms {
            let (next, overflow) = total.addingReportingOverflow(term)
            guard !overflow else { return nil }
            total = next
        }
        return total
    }

    /// Bytes of executor state at a context of `positions`: the growing
    /// full-attention rows, the bounded rings and the convolution states.
    ///
    /// The rows are `positions * bytesPerPosition`, whose value at the plan's own
    /// `contextLength` is what `make` stores as `fullAttentionCacheBytes`.
    public func cacheBytes(positions: Int) -> Int {
        let rows = Self.product([max(0, positions), bytesPerPosition]) ?? Int.max
        return Self.sum([rows, localRingBytes, convolutionStateBytes]) ?? Int.max
    }

    /// Bytes of executor state at this context length.
    public var cacheBytes: Int { cacheBytes(positions: contextLength) }

    /// Everything an expert arena is priced ON TOP OF at a context of
    /// `positions`: the host caches, the executor's staging copy of the growing
    /// K/V, one chunk's loop messages and the dense weights.
    ///
    /// `requiredBytes`, `affordableExpertSlots` and `affordableContextLength` all
    /// read this one function, and that is the point rather than tidiness: they
    /// used to keep separate lists, so a term only one of them knew about was
    /// memory nothing had reserved. The staging copy is the term that made it
    /// visible -- it grows with the context exactly as the cache does -- and the
    /// position count is what the KV cache is provisioned from, so an unpriced
    /// term is a budget exceeded at allocation rather than a number that reads
    /// wrong. `affordableContextLength` was the last holdout: it took only the
    /// rings off the budget, so it promised positions that also had to pay for
    /// the convolution state and the loop messages.
    public func fixedBytes(positions: Int) -> Int {
        let staging = Self.product([max(0, positions), kvStagingBytesPerPosition]) ?? Int.max
        return Self.sum([
            cacheBytes(positions: positions), staging, loopMessageBytes, denseWeightBytes
        ]) ?? Int.max
    }

    /// `fixedBytes(positions:)` at the context this plan was built for.
    public var fixedBytes: Int { fixedBytes(positions: contextLength) }

    /// Bytes needed with `expertSlots` resident (layer, expert) pairs, on a
    /// DEVICE turn: the host caches, the executor's staging copy of the growing
    /// K/V, the loop messages, the dense weights and the arena.
    ///
    /// A chunk longer than one position carries its own messages, and they are
    /// released when it commits. `fixedBytes` already carries ONE position's
    /// messages, so what this adds is the EXTRA positions' share
    /// (`loopMessageBytesPerPosition * (chunkPositions - 1)`) -- not the whole
    /// chunk's, which a reader would double-count.
    public func requiredBytes(expertSlots: Int, chunkPositions: Int = 1) -> Int {
        let slots = max(1, expertSlots)
        let extraMessages = Self.product([
            loopMessageBytesPerPosition, max(1, chunkPositions) - 1
        ]) ?? Int.max
        let arena = Self.sum([
            Self.product([slots, bytesPerExpertSlot]) ?? Int.max,
            max(0, expertScratchBytes)
        ]) ?? Int.max
        return Self.sum([fixedBytes, extraMessages, arena]) ?? Int.max
    }

    /// One position's cross-pass message storage: four messages per core
    /// layer, each `hidden` FP32 values.
    public var loopMessageBytesPerPosition: Int { loopMessageBytes }

    /// Rows of slack a LOCAL visit's ring is allocated and priced with, on top of
    /// its window: one chunk of positions.
    ///
    /// Both device drivers reserve their rings before a chunk encodes
    /// (`Inkling2ChunkDriver`, `Inkling2MetalForward`), and `append` asks for
    /// `ringCount + 1` rows before the post-push trim, so a ring that held exactly
    /// `window` rows would be a row short on every push. Because a local ring
    /// never holds more than its window, ONE chunk of slack is enough for any
    /// driver, and both reserve at most `window + this`. 8 is the turn runner's
    /// default `prefillChunk`.
    public static let ringReserveRows = 8

    /// The smallest ring `Inkling2VisitState.resizeRing` allocates, and therefore
    /// the floor the per-window estimate has to reach.
    ///
    /// `window + ringReserveRows` is under 16 rows when the window is under eight,
    /// so pricing only the slack under-counted a tiny window's ring by 4-8 rows
    /// per local visit. One constant serves both sites so a change to either
    /// cannot drift the price away from what is allocated.
    public static let ringAllocationFloorRows = 16

    /// Expert slots this machine can hold resident, with the plan's own fixed
    /// terms taken out of `fraction` of RAM. Routed experts are streamed, so
    /// the arena is a cache: the number decides how often a token re-reads an
    /// expert it already had.
    ///
    /// The answer is a binary search over `requiredBytes`, not a second
    /// derivation of it. That is the point: the two used to be separate lists of
    /// fixed terms, so `requiredBytes` charged the executor's staging copy of
    /// the growing K/V (and one chunk's loop messages) while this divided only
    /// the caches and the dense weights out of the budget -- and the returned
    /// count is what `installInklingExpertArenas` turns into buffers, so the
    /// term nobody subtracted was memory allocated past the budget. A term added
    /// to `requiredBytes` now moves this without a list to keep in step.
    ///
    /// One slot always answers one even when the fixed terms do not fit: zero
    /// would read as "no arena" and send every expert through the mmap, and an
    /// install that cannot fit even one slot is the allocator's refusal to make.
    public func affordableExpertSlots(physicalGB: Double, fraction: Double = 0.6) -> Int {
        guard refusal == nil else { return 1 }
        guard bytesPerExpertSlot > 0, physicalGB > 0, fraction > 0 else { return 1 }
        let budget = physicalGB * fraction * 1_073_741_824
        guard budget.isFinite, Double(requiredBytes(expertSlots: 1)) <= budget else { return 1 }
        var low = 1
        var high = 65_536
        while low < high {
            let middle = (low + high + 1) / 2
            if Double(requiredBytes(expertSlots: middle)) <= budget {
                low = middle
            } else {
                high = middle - 1
            }
        }
        return low
    }

    /// Positions the KV cache may hold under `budgetGB`, i.e. the cap the
    /// forward is built with so a long conversation refuses by name instead of
    /// growing until the process is killed.
    ///
    /// The answer is a binary search over `fixedBytes(positions:)`, the list of
    /// terms `requiredBytes` charges, rather than a division by the growing rows
    /// alone. The division is what promised positions the budget could not pay
    /// for: the rings came out of it, but the convolution state and the loop
    /// messages did not -- megabytes the last few thousand positions had already
    /// spent. A term added to `fixedBytes` now moves this without a list to keep
    /// in step.
    ///
    /// The dense weights are the one term it does not charge. A KV budget arrives
    /// from `KVCacheProvisioning.budgetGB(physicalGB:modelFootprintGB:)` with the
    /// model's footprint already off the top -- this family hands it exactly
    /// `denseWeightBytes` -- so taking them off again would refuse a context the
    /// machine holds.
    ///
    /// One position always answers one even when the fixed terms do not fit: a
    /// cache of nothing cannot run a turn at all, so the refusal is the prompt
    /// preflight's to make and it names the prompt.
    public func affordableContextLength(budgetGB: Double) -> Int {
        // A plan that recorded a refusal has no trustworthy price to search,
        // so it answers the floor and the prompt is refused by name.
        guard refusal == nil else { return 1 }
        // Past the ceiling the declaration wins, because the plan has no geometry
        // beyond it. NaN is not "past the ceiling": it is a budget nobody
        // computed, and treating it like +infinity provisioned the full
        // declaration (1,048,576 positions here, i.e. the whole KV staging) on a
        // machine whose real budget may be a gigabyte. The floor is the safe
        // answer, and the prompt preflight is what refuses by name.
        guard budgetGB.isFinite else { return budgetGB.isNaN ? 1 : contextLength }
        let budget = max(0.0, budgetGB * 1_073_741_824)
        func fits(_ positions: Int) -> Bool {
            Double(fixedBytes(positions: positions)) - Double(denseWeightBytes) <= budget
        }
        // The guard is on the BUDGET, not on the growing KV: a checkpoint whose
        // layers are all sliding rings has no growing rows, but its rings, its
        // convolution state, its loop messages and its staging copy are still
        // bytes, and a budget under them buys no position at any context.
        guard fits(1) else { return 1 }
        var low = 1
        var high = max(1, contextLength)
        while low < high {
            // `low + (high - low + 1) / 2`, not `(low + high + 1) / 2`: a
            // declared context is a downloaded number and the sum can overflow.
            let middle = low + (high - low + 1) / 2
            if fits(middle) {
                low = middle
            } else {
                high = middle - 1
            }
        }
        return low
    }

    /// One-line load-log summary.
    public func describe(expertSlots: Int) -> String {
        func gb(_ bytes: Int) -> String {
            String(format: "%.2f GB", Double(bytes) / 1_073_741_824.0)
        }
        // A slot is MEGABYTES, so the GB formatter printed "0.00 GB" for it --
        // which is how a per-slot price gets read as "the arena is free".
        func mb(_ bytes: Int) -> String {
            String(format: "%.2f MB", Double(bytes) / 1_048_576.0)
        }
        var parts = [
            "dense \(gb(denseWeightBytes))",
            "experts \(expertSlots)×\(mb(bytesPerExpertSlot))",
            "kv \(gb(cacheBytes)) @\(contextLength) tok (\(kvElementBytes)-byte"
                + (kvScaleBytesPerHead > 0 ? "+scales)" : ")"),
            "conv \(mb(convolutionStateBytes))",
            "loop msgs \(mb(loopMessageBytes))/position",
            "total \(gb(requiredBytes(expertSlots: expertSlots)))"
        ]
        // A tower is not part of a text turn's budget and the sidecar is its own,
        // which is why neither is in `total` -- but a field that is computed and
        // never printed is a residency decision nobody can make. Printed with the
        // word OUTSIDE so a reader cannot add it up and wonder why the numbers do
        // not meet.
        if visionWeightBytes > 0 { parts.append("outside: vision \(gb(visionWeightBytes))") }
        if sidecarWeightBytes > 0 { parts.append("outside: sidecar \(gb(sidecarWeightBytes))") }
        if let refusal { parts.append("REFUSED: \(refusal)") }
        return parts.joined(separator: ", ")
    }

    // MARK: Building

    /// How many arenas `installInklingExpertArenas` will build for this config:
    /// one per distinct layout its positional rule assigns.
    public static func layoutCount(config: Inkling2Config) -> Int {
        guard config.numHiddenLayers > 0 else { return 0 }
        return Set((0..<config.numHiddenLayers).map {
            expertLayout(forLayer: $0, config: config)
        }).count
    }

    /// The published checkpoint's layout, as a testable constant rather than a
    /// number quoted in prose: 20 layers of NVFP4 experts and 4 of MXFP8.
    public static func expertLayout(forLayer layer: Int, config: Inkling2Config) -> Inkling2ExpertQuantLayout {
        // The checkpoint's own split (layers 0...19 NVFP4, 20...23 MXFP8) is
        // what `hf_quant_config.json` declares and what every stored shape
        // agrees with. This is a BUCKET assignment and nothing more: it decides
        // which layout a layer's experts are charged to, and each bucket's slot
        // is sized from that bucket's FIRST layer.
        //
        // So a moved split is NOT caught here, and the sentence that used to say
        // the catalog's per-layer stride checks caught it was wrong. What catches
        // it is `installInklingExpertArenas`, which now reads every layer in a
        // bucket and refuses the arena by name when one disagrees with the first
        // (a refusal is a host fallback, never a wrong slot).
        layer < max(0, config.numHiddenLayers - 4) ? .nvfp4 : .mxfp8
    }

    /// There is deliberately no `chunkPositions` here. The plan prices ONE
    /// position's loop messages, and `requiredBytes(expertSlots:chunkPositions:)`
    /// adds the extra rows a caller's BLOCK needs; taking the width here as well
    /// would have meant two places deciding it, and the parameter was never read
    /// -- a knob that only looks like a knob is worse than none.
    public static func make(
        config: Inkling2Config,
        catalog: Inkling2WeightCatalog?,
        contextLength: Int,
        kvElementBytes: Int = 2,
        kvScaleBytesPerHead: Int = 0
    ) -> Inkling2MemoryPlan {
        let context = max(0, contextLength)
        // Every term below is a product of config values or of a shard header's
        // own byte count, and this builder cannot throw. An unrepresentable term
        // is recorded here, saturated, and refused by the affordability answers
        // (`affordableContextLength`/`affordableExpertSlots` return their floor)
        // so a bad header cannot trap.
        var refusal: String?
        func priced(_ label: String, _ factors: Int...) -> Int {
            // A byte term is never NEGATIVE. `multipliedReportingOverflow` only
            // catches an OVERFLOW, so a downloaded config or shard header with a
            // negative dimension (a KV head count, a head width) produced a
            // negative product -- and a negative term SUBTRACTS from the budget,
            // so `affordableContextLength` promised MORE positions than the
            // machine can pay for. Negative is refused the same way an
            // unrepresentable product already is: the plan records why and every
            // affordability answer returns its floor.
            guard let value = Self.product(factors), value >= 0 else {
                refusal = refusal ?? "\(label) does not fit a number (or is negative)"
                return Int.max
            }
            return value
        }
        func accrued(_ label: String, _ total: Int, _ bytes: Int) -> Int {
            guard let value = Self.sum([total, bytes]) else {
                refusal = refusal ?? "\(label) does not fit a number"
                return Int.max
            }
            return value
        }
        // One attention visit's K+V per token: two tensors of `kvHeads * headDim`
        // ELEMENTS plus the FP16 scale each (token, KV head) carries in the
        // INT8 store. The scale is `scaleBytesPerHead` per head per tensor, so
        // the record is the sum of the two terms rather than the elements
        // alone -- pricing only the elements under-priced INT8 by the ~1.5% the
        // call site used to admit, i.e. the cache was provisioned past the
        // budget by that much.
        func recordForToken(heads: Int, headDim: Int) -> Int {
            let elements = priced("the KV record", 2, heads, headDim, max(1, kvElementBytes))
            let scales = priced("the KV scales", 2, heads, max(0, kvScaleBytesPerHead))
            return accrued("the KV record", elements, scales)
        }
        // A LOCAL visit stores its rows in the sliding geometry, which need not
        // be the same width as the full-attention one (`swa_num_key_value_heads`
        // x `swa_head_dim`). Pricing both halves with one record makes the ring
        // estimate wrong on any checkpoint where the two disagree.
        let recordPerToken = recordForToken(
            heads: config.numKeyValueHeads, headDim: config.headDim
        )
        let localRecordPerToken = recordForToken(
            heads: config.swaNumKeyValueHeads, headDim: config.swaHeadDim
        )
        // Full-attention visits: a FULL physical layer appears once per pass it
        // participates in, so the count comes from the schedule, not from
        // `fullAttentionLayers.count`. The published schedule has one full layer
        // per six and the core's three passes repeat layers 6...17: eight visits.
        // A plan that cannot be built is a config error, and `validate` does not
        // catch every one of them (it never checks that core_start/core_end are
        // block multiples, which `makeVisitPlan` refuses). Swallowing the error
        // priced such a checkpoint optimistically -- zero rings, every visit
        // full attention -- and the forward then refused it, so the budget
        // answers and the load disagreed about the same model. Recording the
        // refusal makes every affordability answer return its floor instead.
        let plan: [Inkling2VisitPlan]
        do {
            plan = try config.makeVisitPlan()
        } catch {
            refusal = refusal ?? "the visit schedule cannot be built: \(error)"
            plan = []
        }
        // An empty plan (the refusal above, or a caller that skipped validation)
        // prices EVERY executed visit as full attention: the conservative
        // direction, where the physical layer count under-prices a looped core.
        let fullVisitCount = plan.isEmpty
            ? config.executedVisitCount
            : plan.filter(\.isFullAttention).count
        let full = priced("the full-attention cache", fullVisitCount, context, recordPerToken)
        // Rings belong to the LOCAL visits: a full-attention visit's cache is
        // unbounded, so its window ring would be dead storage (the reference's
        // window cache on every layer is an implementation detail, not a byte
        // this plan needs to reserve). At 32,768 tokens this is what makes the
        // hybrid total 1.242 GB rather than 1.275.
        let localVisitCount = plan.isEmpty
            ? 0
            : plan.filter { !$0.isFullAttention }.count
        // A LOCAL visit's ring is allocated with slack, and pricing only the
        // window under-counted it TWO ways. `append` asks for `ringCount + 1`
        // rows before the post-push trim, and a chunked prefill books a whole
        // chunk ahead (`reserveRing(width:rows:)` takes `window + appends`), so
        // the ring has to hold the window plus one chunk; before that reservation
        // existed the capacity came from a 1.5x geometric step, which allocated
        // up to half again the window for nothing. `Self.ringReserveRows` is that
        // chunk, and `Inkling2VisitState.ensureRingCapacity` caps a local ring
        // there rather than taking the geometric step.
        // `Inkling2VisitState.resizeRing`'s allocation floor is
        // `ringAllocationFloorRows`, so a window under eight (where
        // `window + ringReserveRows` is under 16) would otherwise be priced below
        // what the ring allocates.
        //
        // And it is the WINDOW, not `min(context, window)`: `ensureRingCapacity`
        // grows a local ring towards `window + ringReserveRows` regardless of how
        // few positions the provisioned context can hold, so on exactly the small
        // machines where the two differ the plan charged less than the ring
        // allocates. The published checkpoint provisions far more than its
        // window, where the two forms are identical.
        let ringRows = max(
            accrued("the ring cache", config.slidingWindowSize, Self.ringReserveRows),
            Self.ringAllocationFloorRows
        )
        let rings = priced("the ring cache", localVisitCount, ringRows, localRecordPerToken)
        // Four states per visit, one value per convolution TAP, FP32:
        //   K and V are `kvHeads * headDim` wide, the post-attention and post-MLP
        //   convolutions are `hidden` wide. The depth is the kernel's own
        //   (`convKernelSize - 1` rows, what `Inkling2DeviceSequenceMirrors` and
        //   `Inkling2VisitState.pushConvolution` both keep), not the literal 3
        //   the published checkpoint happens to imply -- a checkpoint with a
        //   wider kernel holds more, and this line is what makes the budget
        //   account for it.
        // `> 1` rather than `max(1, convKernelSize - 1)`: an unvalidated config can
        // still carry Int.min, and the subtraction is what traps there.
        let convolutionDepth = config.convKernelSize > 1 ? config.convKernelSize - 1 : 1
        let fullChannels = accrued(
            "the convolution state",
            priced("the convolution state", 2, config.numKeyValueHeads, config.headDim),
            priced("the convolution state", 2, config.hiddenSize)
        )
        let localChannels = accrued(
            "the convolution state",
            priced("the convolution state", 2, config.swaNumKeyValueHeads, config.swaHeadDim),
            priced("the convolution state", 2, config.hiddenSize)
        )
        let convolutionChannels = accrued(
            "the convolution state",
            priced("the convolution state", fullVisitCount, fullChannels),
            priced("the convolution state", localVisitCount, localChannels)
        )
        let convolution = priced(
            "the convolution state", convolutionChannels, convolutionDepth,
            MemoryLayout<Float>.stride
        )
        let messages = priced(
            "the loop messages", config.coreLayerCount, 4, config.hiddenSize,
            MemoryLayout<Float>.stride
        )

        var dense = 0
        var expertSlot = 0
        var expertSlotByLayer: [Int: Int] = [:]
        var expertLayers: Set<Int> = []
        var vision = 0
        var sidecar = 0
        if let catalog {
            for slot in catalog.slots {
                let bytes = Inkling2WeightCatalog.byteCount(slot.ref)
                if slot.scope == .vision {
                    vision = accrued("the vision weights", vision, bytes)
                } else if slot.scope == .sidecar {
                    // The sidecar is its own budget; it is not part of a text turn.
                    // Counted anyway: a field that always reads 0 is a field a
                    // residency decision cannot use, and its doc says it is
                    // "counted separately again".
                    sidecar = accrued("the sidecar weights", sidecar, bytes)
                    continue
                } else if slot.role.isExpertBank || slot.role.isExpertScaleBank {
                    // BOTH banks a slot holds are priced per expert. The scale
                    // bank is a real range inside the slot
                    // (`Inkling2ExpertSlotGeometry.slotBytes` is the sum of four
                    // of them), so pricing only the weight bank under-priced a
                    // slot by the scale payload -- about 11% at the published
                    // shape.
                    let perExpert = bytes / max(1, slot.ref.shape.first ?? 1)
                    expertSlot = accrued("an expert slot", expertSlot, perExpert)
                    let layer = slot.layer ?? 0
                    expertSlotByLayer[layer] = accrued(
                        "an expert slot", expertSlotByLayer[layer] ?? 0, perExpert
                    )
                    // `?? -1` rather than a bare `if let`: a bank with no layer
                    // would otherwise leave the divisor at zero and price a slot
                    // at nothing, which reads as "the arena is free".
                    expertLayers.insert(slot.layer ?? -1)
                } else if slot.role.isExpertCompanion {
                    // amax / outer-scale denominator: one scalar per expert,
                    // read into a route entry, never copied into a slot.
                    continue
                } else {
                    dense = accrued("the dense weights", dense, bytes)
                }
            }
        }

        // The scratch slots are one per LAYOUT per routed expert, and each
        // layout's arena is sized from ONE of its layers (the installer refuses
        // the bucket when the layers disagree), so a layout costs the LARGEST
        // per-layer slot sum -- not the sum over its layers, and not the plan's
        // mean slot, which is a unit of account that under-prices the wider
        // layout.
        var expertScratchBytes = 0
        if config.numRoutedExperts > 0 {
            var slotByLayout: [Inkling2ExpertQuantLayout: Int] = [:]
            for (layer, bytes) in expertSlotByLayer {
                let layout = Inkling2MemoryPlan.expertLayout(forLayer: layer, config: config)
                slotByLayout[layout] = max(slotByLayout[layout] ?? 0, bytes)
            }
            expertScratchBytes = Self.product([
                max(1, config.numExpertsPerToken),
                Self.sum(Array(slotByLayout.values)) ?? Int.max
            ]) ?? Int.max
        }

        return Inkling2MemoryPlan(
            contextLength: context,
            kvElementBytes: max(1, kvElementBytes),
            kvScaleBytesPerHead: max(0, kvScaleBytesPerHead),
            bytesPerPosition: priced("the KV per position", fullVisitCount, recordPerToken),
            // The staging copy is K and V at the element width PLUS their two
            // scale blocks, at the WIDER geometry (the workspace sizes one
            // buffer for both attention kinds): `Inkling2MetalForward`'s
            // `stagedBytes`/`scaleBytes` are the same two products.
            kvStagingBytesPerPosition: accrued(
                "the KV staging",
                priced(
                    "the KV staging", 2,
                    max(
                        priced("the KV staging", config.numKeyValueHeads, config.headDim),
                        priced("the KV staging", config.swaNumKeyValueHeads, config.swaHeadDim)
                    ),
                    max(1, kvElementBytes)
                ),
                priced(
                    "the KV staging scales", 2,
                    max(config.numKeyValueHeads, config.swaNumKeyValueHeads),
                    max(0, kvScaleBytesPerHead)
                )
            ),
            fullAttentionCacheBytes: full,
            localRingBytes: rings,
            convolutionStateBytes: convolution,
            loopMessageBytes: messages,
            denseWeightBytes: dense,
            // ONE slot, not the layer-count multiple of one. The loop above
            // accumulates a per-expert figure for every layer, and returning that
            // SUM made the field mean nothing an arena allocates: at the published
            // checkpoint it read 122 MB per "slot" while a resident expert is
            // ~4.5-5.1 MB. `affordableExpertSlots` then divided the budget by the
            // sum and `describe` printed an expert slot 24x too large; the two
            // cancelled in `installInklingExpertArenas` (which multiplies the
            // count back out to a budget) so nothing crashed, which is exactly why
            // it lasted. The mean over the layers that contributed is what a slot
            // costs, and it cancels in `installInklingExpertArenas` because each
            // layout divides its share by its own slot size -- the two published
            // layouts are ~1.8x apart, so the mean is a unit of account and not
            // a description of either.
            bytesPerExpertSlot: expertLayers.isEmpty ? 0 : expertSlot / expertLayers.count,
            // Per LAYOUT, because `installInklingExpertArenas` builds one arena
            // per quantized layout and gives each its own scratch slots. Pricing
            // one visit's routing in total left the second layout's allocation
            // outside the budget.
            expertScratchBytes: expertScratchBytes,
            visionWeightBytes: vision,
            sidecarWeightBytes: sidecar,
            refusal: refusal
        )
    }
}

// MARK: - Arena capacity

/// How many expert slots one packed layout's arena gets.
///
/// Two answers, and which one applies is a property of the machine:
///
/// - **Whole-set residency** when the plan can afford every bank of this
///   layout AND one more working set on top (`planned >= distinct +
///   workingSet`) inside the device ceiling. Every routed expert a position
///   can ask for is then already resident, so the fill stops being a
///   per-position read at all. On a 128 GB M5 Max the whole set is 2,560 NVFP4 banks plus
///   512 MXFP8 ones, 14.7 GB of arena, which took a 1,032-position walk from
///   122.0 to 109.2 ms/position (-10.5%): the fill fell from 594.3 GB read in
///   9,137.9 ms to 11.3 GB in 555.3 ms at a 99.4% hit rate with zero
///   evictions, and every attention stage was unchanged to 0.01 ms.
/// - **One POSITION's working set** otherwise -- the experts a position's
///   schedule revisits. That was the shipped answer, measured on a 16 GB
///   machine: an arena sized to the plan's fraction of RAM (6.53 GB across
///   both layouts) ran a position in 102-118 s with the mixture at 672-857
///   ms/visit, against 0.43-1.35 s and 5.8-22.9 ms/visit at 1.71 GB.
///   Resident arena memory displaces the mmap's own pages, so over-sizing
///   was slower there, not merely wasteful. That trade needs the model to be
///   a large fraction of RAM; a machine that can hold the whole set twice
///   over is not trading its dense pages for the cache, and the fill is a
///   read rather than a kernel, so the bytes are the only lever left on it.
///
/// `distinct` is the number of `(layer, expert)` banks the layout serves. Zero
/// means the caller does not know it, and the working-set answer applies.
///
/// `override` is the measurement seam (`dynamoe_inkling2_arena_slots`): a
/// positive slot count replaces both caps without a rebuild, and is still held
/// under the device ceiling, because an arena past it cannot be allocated at
/// all. Zero means "no override", which is what ships.
///
/// `minimum` is the floor a working arena cannot go under: one visit routes
/// `topK` experts and fills their slots BEFORE it encodes, so an arena with
/// fewer slots than that hands two routed experts the SAME slot index, and the
/// dispatch then reads the later fill's bytes for both. That is a wrong number
/// with no error -- measured on the shipping path, a 1-slot MXFP8 arena left
/// layers 20-23 reading one expert's bytes eight ways, which is why the turn
/// answered a template token block instead of `Paris`'s continuation. The floor
/// is `numExpertsPerToken`; a budget that cannot afford it is a refusal, not a
/// smaller arena. `holdsOneVisit` is that refusal's question, and the arena
/// installer asks it BEFORE `slots`: `slots` clamps its floor to the ceiling so
/// every answer it gives is allocatable, which is exactly why it cannot refuse
/// on the caller's behalf.
nonisolated public enum Inkling2ArenaCapacity {
    /// `UserDefaults` key for the override, read on the turn's own task.
    public static let overrideDefaultsKey = "dynamoe_inkling2_arena_slots"

    /// Whether an arena this big can host one routed visit's experts at all.
    ///
    /// Below `minimum` the arena can only alias two routed experts onto one
    /// slot, and the mixture dispatch then reads the later fill's bytes for
    /// both -- a wrong number with no error, which is why the caller refuses
    /// rather than installing it.
    public static func holdsOneVisit(ceilingSlots: Int, minimum: Int) -> Bool {
        max(1, ceilingSlots) >= max(1, minimum)
    }

    public static func slots(
        workingSet: Int, planned: Int, ceilingSlots: Int,
        distinct: Int = 0, override: Int = 0, minimum: Int = 1
    ) -> Int {
        let ceiling = max(1, ceilingSlots)
        let floor = max(1, min(minimum, ceiling))
        if override > 0 { return max(floor, min(override, ceiling)) }
        let resident = max(floor, min(workingSet, planned, ceiling))
        // Whole-set residency needs the full set inside the ceiling, the plan
        // to afford it, and one more working set left over: the reserve is what
        // keeps the dense backbone's pages from being paid for by the cache.
        guard distinct > 0, ceiling >= distinct, planned >= distinct + workingSet else {
            return resident
        }
        return max(floor, distinct)
    }
}

// MARK: - Preflight

/// A prompt this runtime cannot provision, refused BEFORE anything is
/// allocated. The KV budget is the authority; the checkpoint's 1M declaration
/// is only an architectural ceiling.
nonisolated public enum Inkling2PreflightError: Error, Equatable, CustomStringConvertible {
    case promptTooLong(promptTokens: Int, availableTokens: Int)
    case checkpointIncomplete(String)
    case unsupportedVariant(String)

    public var description: String {
        switch self {
        case .promptTooLong(let prompt, let available):
            return "Inkling 2 cannot provision a \(prompt)-token prompt: only \(available) positions fit the memory budget"
        case .checkpointIncomplete(let detail):
            return "Inkling 2 checkpoint is incomplete: \(detail)"
        case .unsupportedVariant(let detail):
            return "Inkling 2 checkpoint is a variant this runtime does not implement: \(detail)"
        }
    }
}

nonisolated public struct Inkling2Preflight: Sendable, Equatable {
    /// Positions the plan can address at the current context length.
    public let availablePromptTokens: Int
    /// Positions left for the reply once the prompt is placed.
    public let replyBudget: Int

    /// Checks a prompt against the plan, leaving room for a reply. `contextLength`
    /// is what the cache was provisioned for; a prompt that does not fit it plus
    /// at least one reply position is refused by name rather than truncated.
    public static func check(
        promptTokens: Int,
        contextLength: Int,
        requestedReplyTokens: Int
    ) throws -> Inkling2Preflight {
        let available = max(0, contextLength)
        // Validated BEFORE the arithmetic below: this is the function that
        // refuses bad counts by name, and `available - promptTokens` traps on
        // Int.min while `promptTokens + 1` traps on Int.max -- a crash in the
        // one place whose whole job is a named refusal.
        guard promptTokens >= 0 else {
            throw Inkling2PreflightError.promptTooLong(
                promptTokens: promptTokens,
                availableTokens: available
            )
        }
        let reply = min(max(0, requestedReplyTokens), max(0, available - promptTokens))
        // `promptTokens < available` is `promptTokens + 1 <= available` without
        // the addition, so a huge count is refused rather than overflowed.
        guard promptTokens < available else {
            throw Inkling2PreflightError.promptTooLong(
                promptTokens: promptTokens,
                availableTokens: available
            )
        }
        return Inkling2Preflight(availablePromptTokens: available, replyBudget: reply)
    }

    /// Shard completeness for a snapshot, read from each shard's own header
    /// rather than the index: a truncated shard is present and has a plausible
    /// size, so only the offsets it declares can tell a finished file from a
    /// half-written one.
    ///
    /// Returns nil when there is no index to check (a packed repack, say) --
    /// but an index that EXISTS and cannot be read or parsed is an ISSUE, not
    /// an absence: it is the file this check takes its shard list from, so a
    /// truncated one used to skip the whole check and let a half-downloaded
    /// shard it no longer names reach the graph.
    public static func shardIssues(snapshotDir: URL) -> [String]? {
        let indexURL = snapshotDir.appendingPathComponent("model.safetensors.index.json")
        guard FileManager.default.fileExists(atPath: indexURL.path) else { return nil }
        guard let data = try? Data(contentsOf: indexURL) else {
            return ["model.safetensors.index.json: unreadable"]
        }
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let weightMap = object["weight_map"] as? [String: String] else {
            return ["model.safetensors.index.json: not a safetensors index (no weight_map)"]
        }
        var issues: [String] = []
        for name in Set(weightMap.values).sorted() {
            let url = snapshotDir.appendingPathComponent(name)
            guard let actual = Self.fileSizeFollowingSymlinks(at: url) else {
                issues.append("\(name): missing")
                continue
            }
            guard let expected = Self.expectedShardBytes(at: url) else {
                issues.append("\(name): header unreadable, \(actual) bytes")
                continue
            }
            if Int64(expected) != actual {
                issues.append("\(name): \(actual) of \(expected) bytes")
            }
        }
        return issues
    }

    /// Whether the snapshot really ships the vision tower, decided by FILE
    /// presence rather than the config's promise: the composer's attachment
    /// button must stay closed for a half-finished download.
    ///
    /// `blockCount` is `vision_config.num_hidden_layers`, and the required names
    /// are `Inkling2WeightCatalog.visionTensorNames(blockCount:)` -- the catalog's
    /// OWN table, so the gate cannot ask for less than `catalog.validate` refuses.
    /// It used to be a hand-written list of eight anchors that covered block 0
    /// only; a snapshot that published the first block and stopped was offered as
    /// vision and then refused by name at launch.
    public static func visionTowerIsPresent(snapshotDir: URL, blockCount: Int) -> Bool {
        let indexURL = snapshotDir.appendingPathComponent("model.safetensors.index.json")
        guard let data = try? Data(contentsOf: indexURL),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let weightMap = object["weight_map"] as? [String: String] else {
            return false
        }
        // The names are EXACT, so a checkpoint that renamed a block keeps the
        // composer closed. There used to be a "renamed block prefix" fallback here
        // and it could not work: it searched the TENSOR names for a sibling and
        // then handed the sibling's own name to `appendingPathComponent` as a
        // SHARD FILE, which no snapshot has. It answered false every time, so the
        // outcome (fail closed) was right and the reason was a name that could
        // never be a file. A real fallback would have to resolve the sibling's
        // shard through `weightMap`, and a checkpoint nobody has published is not
        // worth guessing at from the one that is.
        for name in Inkling2WeightCatalog.visionTensorNames(blockCount: blockCount) {
            guard let shard = weightMap[name] else { return false }
            let shardURL = snapshotDir.appendingPathComponent(shard)
            guard FileManager.default.fileExists(atPath: shardURL.path) else { return false }
        }
        return true
    }

    /// Bytes of the file a shard path resolves to, following symlinks: a
    /// Hugging Face snapshot is a directory of links into `blobs/`, so an
    /// attribute read that does not resolve reports a link's length instead.
    public static func fileSizeFollowingSymlinks(at url: URL) -> Int64? {
        #if canImport(Darwin)
        var info = stat()
        guard stat(url.path, &info) == 0 else { return nil }
        return Int64(info.st_size)
        #else
        guard let attributes = try? FileManager.default.attributesOfItem(atPath: url.path),
              let size = attributes[.size] as? NSNumber else { return nil }
        return size.int64Value
        #endif
    }

    /// Bytes a shard must have according to the safetensors header it starts
    /// with: the 8-byte little-endian header length, the JSON header, then the
    /// largest `data_offsets` end any tensor declares. Nil when the header
    /// cannot be read, which is reported separately and must not veto a shard.
    public static func expectedShardBytes(at url: URL) -> Int? {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }
        guard let prefix = try? handle.read(upToCount: 8), prefix.count == 8 else { return nil }
        let headerLength = prefix.withUnsafeBytes { raw -> UInt64 in
            UInt64(littleEndian: raw.loadUnaligned(as: UInt64.self))
        }
        // A header is a few MB at most; anything past this is not safetensors
        // and must not become an allocation.
        guard headerLength > 0, headerLength <= 64 * 1_024 * 1_024 else { return nil }
        guard let headerData = try? handle.read(upToCount: Int(headerLength)),
              headerData.count == Int(headerLength),
              let header = try? JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
            return nil
        }
        var dataEnd: Int64 = 0
        for (key, value) in header where key != "__metadata__" {
            guard let tensor = value as? [String: Any],
                  let offsets = tensor["data_offsets"] as? [NSNumber],
                  offsets.count == 2 else { continue }
            dataEnd = max(dataEnd, offsets[1].int64Value)
        }
        guard dataEnd > 0 else { return nil }
        // Every addend is attacker-shaped (the header is the file's own), so
        // the sum is checked before it is clamped: `8 + headerLength + dataEnd`
        // traps in Int64 when a header declares a huge data section, and this
        // is the reader `shardIssues` runs at launch to REPORT a corrupt shard.
        let (afterHeader, headerOverflow) = Int64(headerLength).addingReportingOverflow(8)
        let (total, totalOverflow) = afterHeader.addingReportingOverflow(dataEnd)
        guard !headerOverflow, !totalOverflow else { return nil }
        return Int(clamping: total)
    }
}
