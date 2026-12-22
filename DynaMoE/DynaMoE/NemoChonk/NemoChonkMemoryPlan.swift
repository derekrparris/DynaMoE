//
//  NemoChonkMemoryPlan.swift
//  DynaMoE
//
//  Where a Mistral 5 Nano turn's bytes go.
//
//  This model is unusual in that the KV cache is NOT the constraint: the host
//  forward holds 20,480 bytes per position (8 sparse blocks x K and V as Float
//  plus the indexer's own K row), so a 32,768-position context is 671 MB. What
//  costs memory is everything else:
//
//    * the dense trunk (attention, GDP mixers, shared experts, norms, the
//      unembedding), 10.15 GB stored, read every position,
//    * 512 routed experts per MoE block, of which 10 are used per position:
//      47.92 GB in total, 0.936 GB touched per position,
//    * the fixed recurrent state: 32 GDP blocks x (recurrent + convolution
//      history) = 31,653,888 bytes, whatever the context,
//    * the vision tower (3.339 GB) and the MTP head (1.878 GB), sidecars the
//      text turn never reads.
//
//  Getting this arithmetic wrong is how a 63 GB checkpoint appears to "fit" in
//  16 GB and then pages itself to death, so it is computed once, from the
//  config and the tensor catalog, before anything is allocated.
//
//  The host forward is the only executor this family has (Phase 3), so the
//  plan prices the HOST form: `NemoChonkContextBudget.hostBytesPerPosition`
//  (20,480), not the BF16 `kvBytesPerPosition` (8,192) a device cache would
//  use. Pricing the BF16 number would provision twice the rows the host
//  actually allocates.
//

import Foundation

nonisolated public struct NemoChonkMemoryPlan: Sendable, Equatable {

    /// Positions the cache is provisioned for.
    public let contextLength: Int
    /// Bytes the host forward holds per position: K and V as Float across
    /// every sparse block, plus the indexer's own K row.
    public let bytesPerPosition: Int
    /// The fixed recurrent state: the GDP recurrent state and the convolution
    /// history, per GDP block. Does not grow with the context.
    public let fixedStateBytes: Int
    /// The dense trunk's stored bytes: every required tensor that is not a
    /// routed expert. This is the footprint the memory budget charges, because
    /// the routed experts are read per position rather than held.
    public let denseWeightBytes: Int
    /// Every routed expert's packed bytes: the weights AND both block-scale
    /// banks. 47.92 GB on the published checkpoint.
    public let routedExpertBytes: Int
    /// One routed expert's packed bytes: `w1` + `w2` + both scale banks.
    /// 3,342,336 on the published checkpoint (3.19 MB).
    public let bytesPerExpertSlot: Int
    /// The vision tower's stored bytes (3.339 GB), counted separately from the
    /// text budget: a text turn never reads it.
    public let visionWeightBytes: Int
    /// The MTP head's stored bytes (1.878 GB), counted separately again.
    public let mtpWeightBytes: Int
    /// The unembedding's stored bytes: 262,144 x 3,072 BF16 = 1.61 GB, read
    /// once per generated token.
    public let headWeightBytes: Int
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

    // MARK: - Derived terms

    /// Bytes of growing cache at `positions`: the per-position rows only. The
    /// fixed state is `fixedStateBytes` and does not move with the context.
    public func cacheBytes(positions: Int) -> Int {
        Self.product([max(0, positions), bytesPerPosition]) ?? Int.max
    }

    /// Bytes of growing cache at this context length.
    public var cacheBytes: Int { cacheBytes(positions: contextLength) }

    /// Everything a turn holds at a context of `positions`: the growing cache,
    /// the fixed recurrent state and the dense weights.
    ///
    /// `requiredBytes`, `affordableContextLength` and the engine's budget all
    /// read this one function, so a term added here moves every answer without
    /// a list to keep in step.
    public func fixedBytes(positions: Int) -> Int {
        Self.sum([cacheBytes(positions: positions), fixedStateBytes, denseWeightBytes]) ?? Int.max
    }

    /// `fixedBytes(positions:)` at the context this plan was built for.
    public var fixedBytes: Int { fixedBytes(positions: contextLength) }

    /// Bytes needed with `expertSlots` resident routed experts: the fixed
    /// terms plus the arena.
    ///
    /// The routed experts are streamed, so the arena is a cache: the number
    /// decides how often a position re-reads an expert it already had. The
    /// host forward does not hold an arena today (it dequantizes per expert
    /// per position), so this is the policy the device half will size against.
    public func requiredBytes(expertSlots: Int) -> Int {
        let slots = max(1, expertSlots)
        let arena = Self.product([slots, bytesPerExpertSlot]) ?? Int.max
        return Self.sum([fixedBytes, arena]) ?? Int.max
    }

    /// Routed expert slots this machine can hold resident, with the plan's own
    /// fixed terms taken out of `fraction` of RAM.
    ///
    /// The answer is a binary search over `requiredBytes`, not a second
    /// derivation of it: a term added to `requiredBytes` moves this without a
    /// list to keep in step.
    ///
    /// One slot always answers one even when the fixed terms do not fit: zero
    /// would read as "no arena" and send every expert through the mmap.
    public func affordableExpertSlots(physicalGB: Double, fraction: Double = 0.6) -> Int {
        guard refusal == nil else { return 1 }
        guard bytesPerExpertSlot > 0, physicalGB > 0, fraction > 0 else { return 1 }
        let budget = physicalGB * fraction * 1_073_741_824
        guard budget.isFinite, Double(requiredBytes(expertSlots: 1)) <= budget else { return 1 }
        var low = 1
        var high = 65_536
        while low < high {
            let middle = low + (high - low + 1) / 2
            if Double(requiredBytes(expertSlots: middle)) <= budget {
                low = middle
            } else {
                high = middle - 1
            }
        }
        return low
    }

    /// Positions the cache may hold under `budgetGB`.
    ///
    /// The answer is a binary search over `fixedBytes(positions:)`, the same
    /// list `requiredBytes` charges, rather than a division by the growing rows
    /// alone: a term added to `fixedBytes` now moves this without a list to
    /// keep in step.
    ///
    /// The dense weights are the one term it does not charge. A KV budget
    /// arrives from `KVCacheProvisioning.budgetGB` with the model's footprint
    /// already off the top -- this family hands it exactly `denseWeightBytes`
    /// -- so taking them off again would refuse a context the machine holds.
    ///
    /// One position always answers one even when the fixed terms do not fit: a
    /// cache of nothing cannot run a turn at all, so the refusal is the prompt
    /// preflight's to make and it names the prompt.
    public func affordableContextLength(budgetGB: Double) -> Int {
        guard refusal == nil else { return 1 }
        guard budgetGB.isFinite else { return budgetGB.isNaN ? 1 : contextLength }
        let budget = max(0.0, budgetGB * 1_073_741_824)
        func fits(_ positions: Int) -> Bool {
            Double(fixedBytes(positions: positions)) - Double(denseWeightBytes) <= budget
        }
        guard fits(1) else { return 1 }
        var low = 1
        var high = max(1, contextLength)
        while low < high {
            let middle = low + (high - low + 1) / 2
            if fits(middle) {
                low = middle
            } else {
                high = middle - 1
            }
        }
        return low
    }

    // MARK: - Making

    /// Builds the plan from the config and the tensor catalog.
    ///
    /// `catalog` may be nil (a caller that only knows the config): the dense
    /// and routed byte totals are then derived from the required-tensor list's
    /// SHAPES and the element widths the checkpoint stores, which is what the
    /// catalog would have summed anyway.
    public static func make(
        config: NemoChonkConfig,
        catalog: NemoChonkWeightCatalog?,
        contextLength: Int
    ) -> NemoChonkMemoryPlan {
        let context = max(1, contextLength)
        let perPosition = NemoChonkContextBudget.hostBytesPerPosition(config)
        let fixed = NemoChonkContextBudget.fixedStateBytes(config)

        // The dense and routed totals: from the catalog when it is there (the
        // stored bytes, exactly), otherwise from the required shapes and the
        // element widths the checkpoint stores.
        var dense = 0
        var routed = 0
        var perExpert = 0
        var head = 0
        var vision = 0
        var mtp = 0
        if let catalog {
            for (name, _) in NemoChonkWeightCatalog.requiredTensors(config: config) {
                guard let ref = catalog.tensor(name) else { continue }
                let bytes = Int(clamping: ref.byteLength)
                if NemoChonkContextBudget.isRoutedExpert(name) {
                    routed += bytes
                } else {
                    dense += bytes
                    if name == "output.weight" { head = bytes }
                }
            }
            // One expert's slot: its two packed matrices and both scale banks.
            // Summed from the first expert's own tensors, which is the same
            // number as the routed total divided by the expert count.
            let expertCount = config.moe.numExperts * config.moeBlockIndices.count
            if expertCount > 0 { perExpert = routed / expertCount }
            for (name, ref) in catalog.tensors {
                let bytes = Int(clamping: ref.byteLength)
                if name.hasPrefix("vision_encoder.") || name.hasPrefix("vision_language_adapter.")
                    || name.hasPrefix("patch_merger.") || name.hasPrefix("pre_mm_projector_norm.") {
                    vision += bytes
                } else if name.hasPrefix("mtp_") {
                    mtp += bytes
                }
            }
        } else {
            for (name, shape) in NemoChonkWeightCatalog.requiredTensors(config: config) {
                let elements = shape.reduce(1) { $0 * max(1, $1) }
                // The stored widths: BF16 dense (2 bytes), packed MXFP4 routed
                // experts (0.5 bytes per logical value) plus one e8m0 scale per
                // 32, and the MXFP8 scale banks (1 byte per 32 columns).
                let bytes: Int
                if name.hasSuffix(".qscale_weight") || name.hasSuffix("_scale") {
                    bytes = elements
                } else if NemoChonkContextBudget.isRoutedExpert(name) {
                    bytes = (elements + 1) / 2
                } else {
                    bytes = elements * 2
                }
                if NemoChonkContextBudget.isRoutedExpert(name) {
                    routed += bytes
                } else {
                    dense += bytes
                    if name == "output.weight" { head = bytes }
                }
            }
            // One expert's slot: its two packed matrices and both scale banks.
            let expertCount = config.moe.numExperts * config.moeBlockIndices.count
            if expertCount > 0 { perExpert = routed / expertCount }
        }

        var plan = NemoChonkMemoryPlan(
            contextLength: context,
            bytesPerPosition: perPosition,
            fixedStateBytes: fixed,
            denseWeightBytes: dense,
            routedExpertBytes: routed,
            bytesPerExpertSlot: perExpert,
            visionWeightBytes: vision,
            mtpWeightBytes: mtp,
            headWeightBytes: head
        )
        // A term that does not fit an Int is a refusal by name, not a trap.
        if perPosition <= 0 || fixed < 0 || dense < 0 || routed < 0 {
            plan.refusal = "the checkpoint's geometry does not price into a memory plan"
        }
        return plan
    }

    /// One-line load-log summary.
    public func describe(expertSlots: Int) -> String {
        func gb(_ bytes: Int) -> String {
            String(format: "%.2f GB", Double(bytes) / 1_073_741_824.0)
        }
        return "NemoChonk plan: \(contextLength) position(s), "
            + "KV \(bytesPerPosition) B/position (\(gb(cacheBytes))), "
            + "fixed state \(gb(fixedStateBytes)), "
            + "dense \(gb(denseWeightBytes)), "
            + "routed experts \(gb(routedExpertBytes)) "
            + "(\(expertSlots) slot(s) resident, \(gb(bytesPerExpertSlot)) each), "
            + "head \(gb(headWeightBytes)), "
            + "vision \(gb(visionWeightBytes)), mtp \(gb(mtpWeightBytes))"
    }
}
