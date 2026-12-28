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
//  The plan prices the HOST form: `NemoChonkContextBudget.hostBytesPerPosition`
//  (20,480), not the BF16 `kvBytesPerPosition` (8,192) a device cache would
//  use. Pricing the BF16 number would provision twice the rows the host
//  actually allocates. The device graph (`NemoChonkMetalForward`) is the
//  executor a normal turn runs on and it holds the same host-form rows, so the
//  number is the right one for both.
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
    /// The BF16 buffers the DEVICE graph allocates for the checkpoint's MXFP8
    /// weights (every required tensor with a `qscale_weight` partner):
    /// 2,466,250,752 B = 2.30 GiB on the published checkpoint. They are
    /// converted once at first use and held for the session, so they are a
    /// fixed term -- the stored shards are mmap'd and cost page cache, these
    /// are real allocations. Charged here because leaving them out is how a
    /// plan that says "fits" pages itself to death on a smaller machine.
    ///
    /// The published snapshot has 112 `qscale_weight` tensors, of which 104 are
    /// under `layers.*` (2,466,250,752 B converted) and 8 under `mtp*`
    /// (144,703,488 B converted, `mtp_linear` alone 37,748,736 B). The plan
    /// walks `requiredTensors`, which enumerates no `mtp_*` tensor at all, so
    /// this number is the 104 `layers.*` ones -- the MTP head is excluded
    /// because it is never enumerated, not because of `mtp_linear` in
    /// particular. The MTP head is a sidecar the text turn never reads, and it
    /// is not converted.
    public let convertedWeightBytes: Int
    /// Bytes the HOST forward's decoded-matrix cache may hold on a
    /// host-fallback turn: `NemoChonkSnapshotWeights.matrixCacheByteLimit`
    /// bounds one matrix and `matrixCacheTotalByteLimit(physicalBytes:)` the
    /// whole cache (up to 24 GiB, `physical / 4`). Zero when the turn runs the
    /// device graph, which does not allocate the cache, and on any plan made
    /// without the flag. Charged because it is real host memory the turn may
    /// reach, not page cache.
    public let hostMatrixCacheBytes: Int
    /// Bytes the vision tower's decoded FP32 floats may hold on an image turn:
    /// every vision tensor's elements at four bytes each (~6.7 GB on the
    /// published checkpoint, twice its 3.339 GB BF16 stored weights, because
    /// `NemoChonkSnapshotWeights` widens BF16 to Float). Zero when the turn
    /// carries no picture or the caller did not ask for the charge.
    public let visionDecodedBytes: Int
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
        Self.sum([
            cacheBytes(positions: positions), fixedStateBytes, denseWeightBytes,
            convertedWeightBytes, hostMatrixCacheBytes, visionDecodedBytes,
        ]) ?? Int.max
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
        if budgetGB.isNaN || budgetGB == -Double.infinity { return 1 }
        if budgetGB == Double.infinity { return contextLength }
        guard budgetGB.isFinite else { return 1 }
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
        contextLength: Int,
        hostMatrixCacheBytes: Int = 0,
        includesVisionDecodedWeights: Bool = false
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
        var visionDecoded = 0
        var mtp = 0
        var converted = 0
        var unrepresentable = false
        var missingTensor: String?
        if let catalog {
            for (name, _) in NemoChonkWeightCatalog.requiredTensors(config: config) {
                guard let ref = catalog.tensor(name) else {
                    // A required tensor the catalog does not hold is a REFUSAL,
                    // not a zero-byte term: skipping it under-priced the dense and
                    // routed totals and the per-expert slot.
                    missingTensor = name
                    break
                }
                let bytes = Int(clamping: ref.byteLength)
                if NemoChonkContextBudget.isRoutedExpert(name) {
                    guard let next = Self.sum([routed, bytes]) else {
                        unrepresentable = true
                        break
                    }
                    routed = next
                } else {
                    guard let next = Self.sum([dense, bytes]) else {
                        unrepresentable = true
                        break
                    }
                    dense = next
                    if name == "output.weight" { head = bytes }
                }
                // An MXFP8 weight (one with a `qscale_weight` partner) is
                // converted once at first use into a BF16 buffer the device
                // graph holds for the session: the same element count as the
                // stored weight, 2 bytes each.
                if name.hasSuffix(".weight"),
                   catalog.tensor(name.replacingOccurrences(
                       of: ".weight", with: ".qscale_weight")) != nil {
                    let elements = Self.product(ref.shape.map { max(1, Int($0)) })
                    guard let elements, let buffer = Self.product([elements, 2]),
                          let next = Self.sum([converted, buffer]) else {
                        unrepresentable = true
                        break
                    }
                    converted = next
                }
            }
            // One expert's slot: its two packed matrices and both scale banks.
            // Summed from the first expert's own tensors, which is the same
            // number as the routed total divided by the expert count.
            let expertCount = Self.product([config.moe.numExperts, config.moeBlockIndices.count]) ?? 0
            if expertCount > 0, !unrepresentable { perExpert = routed / expertCount }
            for (name, ref) in catalog.tensors {
                let bytes = Int(clamping: ref.byteLength)
                if name.hasPrefix("vision_encoder.") || name.hasPrefix("vision_language_adapter.")
                    || name.hasPrefix("patch_merger.") || name.hasPrefix("pre_mm_projector_norm.") {
                    guard let next = Self.sum([vision, bytes]) else {
                        unrepresentable = true
                        break
                    }
                    vision = next
                    // The tower reads its weights through the host weight
                    // source, which widens them to Float: one four-byte value
                    // per element is the decoded footprint.
                    let elements = Self.product(ref.shape.map { max(1, Int($0)) })
                    guard let elements, let decoded = Self.product([elements, 4]),
                          let nextDecoded = Self.sum([visionDecoded, decoded]) else {
                        unrepresentable = true
                        break
                    }
                    visionDecoded = nextDecoded
                } else if name.hasPrefix("mtp_") {
                    guard let next = Self.sum([mtp, bytes]) else {
                        unrepresentable = true
                        break
                    }
                    mtp = next
                }
            }
        } else {
            let required = NemoChonkWeightCatalog.requiredTensors(config: config)
            let names = Set(required.map(\.0))
            for (name, shape) in required {
                // The required shapes are the STORED ones: a routed expert's
                // `w1.weight` is already `[hidden, latent / 2]` (packed MXFP4
                // bytes) and its `weight_scale` is `[hidden, latent / 32]`
                // (one e8m0 byte per block). The fallback used to halve the
                // routed weight a second time and charge the F32 `qscale_weight`
                // banks one byte per element.
                let elements = Self.product(shape.map { max(1, $0) })
                guard let elements else {
                    unrepresentable = true
                    break
                }
                let bytes: Int?
                if name.hasSuffix(".qscale_weight") {
                    // MXFP8 scale banks are stored F32 (4 bytes).
                    bytes = Self.product([elements, 4])
                } else if name.hasSuffix("router_biases") {
                    // The router bias vector is F32 in the checkpoint, not
                    // BF16 like the dense weights around it (28 KB).
                    bytes = Self.product([elements, 4])
                } else if name.hasSuffix("_scale") {
                    // Routed experts' e8m0 weight_scale is one byte per block.
                    bytes = elements
                } else if NemoChonkContextBudget.isRoutedExpert(name) {
                    // Already packed: two nibbles per byte.
                    bytes = elements
                } else {
                    // Dense weights are BF16.
                    bytes = Self.product([elements, 2])
                }
                guard let bytes else {
                    unrepresentable = true
                    break
                }
                if NemoChonkContextBudget.isRoutedExpert(name) {
                    guard let next = Self.sum([routed, bytes]) else {
                        unrepresentable = true
                        break
                    }
                    routed = next
                } else {
                    guard let next = Self.sum([dense, bytes]) else {
                        unrepresentable = true
                        break
                    }
                    dense = next
                    if name == "output.weight" { head = bytes }
                }
                // The MXFP8 weights' converted BF16 buffers, priced from the
                // required shapes: a weight with a `qscale_weight` partner.
                if name.hasSuffix(".weight"),
                   names.contains(name.replacingOccurrences(
                       of: ".weight", with: ".qscale_weight")) {
                    guard let buffer = Self.product([elements, 2]),
                          let next = Self.sum([converted, buffer]) else {
                        unrepresentable = true
                        break
                    }
                    converted = next
                }
            }
            // One expert's slot: its two packed matrices and both scale banks.
            let expertCount = Self.product([config.moe.numExperts, config.moeBlockIndices.count]) ?? 0
            if expertCount > 0, !unrepresentable { perExpert = routed / expertCount }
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
            headWeightBytes: head,
            convertedWeightBytes: converted,
            hostMatrixCacheBytes: max(0, hostMatrixCacheBytes),
            visionDecodedBytes: includesVisionDecodedWeights ? visionDecoded : 0
        )
        // A term that does not fit an Int is a refusal by name, not a trap.
        if let missingTensor {
            plan.refusal = "required tensor \(missingTensor) is missing from the catalog"
        } else if unrepresentable || perPosition <= 0 || fixed < 0 || dense < 0 || routed < 0 {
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
            + "converted MXFP8 \(gb(convertedWeightBytes)), "
            + "host decoded matrix cache \(gb(hostMatrixCacheBytes)), "
            + "vision \(gb(visionWeightBytes)) (\(gb(visionDecodedBytes)) decoded), "
            + "mtp \(gb(mtpWeightBytes))"
            + (refusal.map { ", REFUSED: \($0)" } ?? "")
    }
}

// MARK: - Arena capacity

/// How many routed-expert slots the DEVICE arena may hold.
///
/// `affordableExpertSlots` answers what the plan's fixed terms leave of
/// `fraction` of RAM, and it does NOT charge the checkpoint's shard mappings:
/// those are mmap'd, so they cost page cache rather than an allocation, and the
/// plan's budget arrives with the dense trunk already off the top. On a 128 GB
/// machine that answer is 21,425 slots = 71.6 GB, which alongside the 63 GB of
/// mapped shards is more than the machine has: the first turn through the
/// engine failed with `kIOGPUCommandBufferCallbackErrorOutOfMemory`.
///
/// So the arena is capped by the device's own working set, the way Inkling's
/// is (`Inkling2ArenaCapacity`), and the floor is one prefill BLOCK's routing
/// (`minimumBlockSlots`): below that the block's own encode evicts slots whose
/// offsets are already captured in its `banks`, and the GPU reads another
/// expert's weights as a plausible number with no error.
nonisolated public enum NemoChonkArenaCapacity {
    /// `UserDefaults` key for the measurement override, read on the turn's own
    /// task.
    public static let overrideDefaultsKey = "dynamoe_nemochonk_arena_slots"

    /// The smallest arena the batched prefill path can run on.
    ///
    /// A prefill block runs up to `NemoChonkTurnRunner.prefillBlockWidth`
    /// positions and each routes to `numExpertsPerTok` experts, so one block
    /// can touch `prefillBlockWidth * numExpertsPerTok` DISTINCT (layer,
    /// expert) pairs (80 on the published checkpoint: 8 positions x 10).
    /// An arena below that evicts slots whose offsets are already captured in
    /// the block's `banks` array, and the GPU reads another expert's weights as
    /// a plausible number with no error anywhere.
    public static func minimumBlockSlots(
        numExpertsPerTok: Int,
        blockWidth: Int? = nil
    ) -> Int {
        let width = blockWidth ?? NemoChonkTurnRunner.prefillBlockWidth
        let experts = max(1, numExpertsPerTok)
        let (product, overflow) = experts.multipliedReportingOverflow(by: max(1, width))
        return overflow ? Int.max : product
    }

    /// Whether an arena this big can host one routed block's experts at all.
    public static func holdsOneVisit(ceilingSlots: Int, minimum: Int) -> Bool {
        max(1, ceilingSlots) >= max(1, minimum)
    }

    /// Where the hit rate saturates, measured on the published checkpoint.
    ///
    /// The 16-token reference prompt touches 2,071 distinct (block, expert)
    /// pairs. A sweep over the arena's capacity, same prompt, same machine:
    ///
    ///     capacity   16 tokens   hit rate   bytes read
    ///     0 (mmap)      1.66 s         -            -
    ///     280           1.55 s     18.7%      11.34 GB
    ///     512           1.50 s     36.7%       8.82 GB
    ///     2,048         1.63 s     53.7%       6.46 GB
    ///     4,096         1.76 s     53.7%       6.46 GB
    ///     8,192         5.73 s     53.7%       6.46 GB
    ///     16,384       thrash
    ///
    /// Past 2,048 slots the arena reads the SAME bytes and costs more: the
    /// allocation is 3.34 MB a slot, and at 16,384 (54.8 GB) the machine
    /// thrashes. So the shipped capacity is the saturation point, not the
    /// plan's 21,425 (71.6 GB), which alongside the 63 GB of mapped shards
    /// failed the first engine turn with
    /// `kIOGPUCommandBufferCallbackErrorOutOfMemory`.
    public static let measuredSaturationSlots = 2048

    /// The slot count to install.
    ///
    /// - Parameters:
    ///   - planned: what `affordableExpertSlots` answers.
    ///   - ceilingSlots: `min(maxBufferLength, recommendedMaxWorkingSetSize)`
    ///     divided by the slot size.
    ///   - override: a positive `overrideDefaultsKey` value, still held under
    ///     the ceiling.
    ///   - minimum: the caller's floor. The engine passes
    ///     `minimumBlockSlots(numExpertsPerTok:)` -- one prefill BLOCK's
    ///     distinct routing (80 on the published checkpoint), because a block
    ///     below that evicts slots its own encode still holds.
    public static func slots(
        planned: Int, ceilingSlots: Int,
        override: Int = 0, minimum: Int = 1
    ) -> Int {
        let ceiling = max(1, ceilingSlots)
        let floor = max(1, min(minimum, ceiling))
        if override > 0 { return max(floor, min(override, ceiling)) }
        return max(floor, min(planned, ceiling, measuredSaturationSlots))
    }
}
