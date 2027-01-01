//
//  NemoChonkEngine.swift
//  DynaMoE
//
//  What the engine needs to price a Mistral 5 Nano turn before it builds one:
//  the bytes a position holds, the fixed recurrent state, and the context a
//  memory budget affords.
//
//  Both executors -- the device graph (`NemoChonkMetalForward`) and the host
//  graph that stays as the reference and fallback (`NemoChonkCPUForward`) --
//  hold their sparse K/V rows and indexer rows as Float, so the budget prices
//  THAT form rather than `NemoChonkConfig.kvBytesPerPosition` (the BF16 figure
//  a device cache would use). Pricing the BF16 number would provision twice
//  the rows actually allocated, and the sequence would be refused by the
//  allocator instead of by the budget.
//

import Foundation

nonisolated public enum NemoChonkContextBudget {

    /// The floor of this family's provisioned ceiling.
    ///
    /// The published checkpoint declares `max_position_embeddings` 1,048,576,
    /// and `KVCacheProvisioning.policyMaxRows` clamps that to its own 262,144
    /// absolute maximum. The ceiling is no longer a flat constant: what a turn
    /// PROVISIONS is the checkpoint's declared window (through the policy's
    /// 262,144 absolute maximum) clamped by what the machine's KV budget can
    /// afford (`NemoChonkMemoryPlan.affordableContextLength`), and this number
    /// is the floor it never drops below.
    ///
    /// It used to be a hard CAP, which is how a 43,933-position prompt was
    /// refused on a 128 GB machine whose budget afforded a million: 8 sparse
    /// blocks x (2 x 256 + 128) x 32,768 x 4 B is only 671 MB, and the plan
    /// prices exactly those rows. The constant now only guarantees the
    /// 32,768-position cache every earlier turn was provisioned at.
    ///
    /// The checkpoint's own declaration is still what `NemoChonkConfig` carries
    /// and validates; this is the PROVISIONING floor, not the model's window.
    public static let minimumProvisionedRows = 32_768

    /// Deprecated alias for `minimumProvisionedRows` (32,768 is the FLOOR, not
    /// a ceiling). Kept only for source compatibility with older tests.
    @available(*, deprecated, renamed: "minimumProvisionedRows")
    public static let provisionedCeilingRows = minimumProvisionedRows

    /// The ceiling the launch path provisions against: the policy's row ceiling
    /// (the checkpoint's declared window, through `KVCacheProvisioning`'s
    /// 262,144 absolute maximum), never below `minimumProvisionedRows`.
    ///
    /// This is a CEILING, not a provision: the plan's `affordableContextLength`
    /// still answers what this machine's budget affords inside it, so a small
    /// machine provisions what it can and a large one can reach the whole
    /// window. The clamp lives here once so the launch path, the memory plan
    /// and the gate all read the same number.
    public static func policyCeilingRows(for config: ModelConfig?) -> Int {
        max(
            KVCacheProvisioning.policyMaxRows(config: config),
            minimumProvisionedRows
        )
    }

    /// The same ceiling from a checkpoint's DECLARED window alone: what the
    /// bridge publishes before a `ModelConfig` exists. Never below
    /// `minimumProvisionedRows`, never above the policy's 262,144 maximum.
    public static func policyCeilingRows(forDeclaredMaxPositionEmbeddings declared: Int?) -> Int {
        max(
            KVCacheProvisioning.policyMaxRows(declaredMaxPositionEmbeddings: declared),
            minimumProvisionedRows
        )
    }

    /// The positions a turn PROVISIONS for a prompt, given what the machine's
    /// KV budget affords and what a cached graph already holds.
    ///
    /// The affordable length is the ceiling (the policy ceiling clamped by the
    /// budget); this is the length inside it that the turn actually allocates.
    /// Three terms:
    ///
    ///   * the FLOOR is `minimumProvisionedRows` (32,768), capped by what the
    ///     machine affords: a short prompt keeps the 32,768-position cache every
    ///     earlier turn was provisioned at, so the 262,144-position policy
    ///     ceiling costs nothing until it is used. 32,768 rows is 671 MB;
    ///     provisioning the whole ceiling for a 10-token prompt is 5.37 GB.
    ///   * the NEED is the prompt, the reply the turn asked for, and the one
    ///     position the first sampled token's logits are drawn at. A prompt
    ///     past the floor grows the cache to hold it instead of being refused.
    ///   * the GROWTH is geometric from what a cached graph already holds
    ///     (doubling), so a growing agent loop pays a handful of re-prefills
    ///     rather than one per step — the same rule DeepSeek V4.1's
    ///     `DeepSeekV41ContextProvisioning.contextLength` uses. A cached graph
    ///     larger than the need is kept as-is ONLY while it still fits inside
    ///     `affordable`; a budget drop (or a new vision charge) rebuilds at
    ///     `required` (never at `affordable` or the old cached length) so the
    ///     turn never allocates past its memory budget and does not eagerly size
    ///     a tiny prompt to the whole budget.
    ///
    /// Never above `max(1, affordable)` (a non-positive `affordable` is treated
    /// as 1, matching the memory plans, which always return at least 1), and
    /// never below 1.
    public static func provisionedRows(
        promptTokens: Int,
        requestedReplyTokens: Int,
        affordable: Int,
        cached: Int?
    ) -> Int {
        let ceiling = max(1, affordable)
        let floor = min(ceiling, minimumProvisionedRows)
        let (withReply, overflow1) = max(0, promptTokens).addingReportingOverflow(
            max(0, requestedReplyTokens)
        )
        let (needed, overflow2) = withReply.addingReportingOverflow(1)
        let need = (overflow1 || overflow2) ? Int.max : needed
        let required = min(ceiling, max(floor, need))
        guard let cached, cached > 0 else { return required }
        // A cached graph's length is only kept while it still fits THIS
        // turn's budget: `affordable` moves at runtime (an image turn charges
        // the decoded tower, or the operator lowers the budget mode), and
        // keeping a 160,000-row cache when the budget now affords 60,000 would
        // allocate past the plan's own budget. When it no longer fits, rebuild
        // at `required` (the floor or the prompt-plus-reply need), never at
        // `affordable`: a 10-token prompt must not pay for a 60,000-row cache
        // just because the old one was oversized.
        guard cached < required else {
            return cached <= ceiling ? cached : required
        }
        let doubled = cached > Int.max / 2 ? Int.max : cached * 2
        return min(ceiling, max(required, doubled))
    }

    /// Bytes the HOST forward holds per position: K and V as Float (4 bytes)
    /// across every sparse block, plus the indexer's own K row.
    ///
    /// `validate()` refuses a geometry whose products do not fit an `Int`; the
    /// saturating helpers keep a directly constructed config from trapping
    /// here anyway.
    public static func hostBytesPerPosition(_ config: NemoChonkConfig) -> Int {
        let sparse = config.sparseBlockIndices.count
        let kv = NemoChonkConfig.saturatingProduct(
            [sparse, 2, config.nKVHeads, config.headDim, 4]
        )
        let indexer = NemoChonkConfig.saturatingProduct(
            [sparse, config.dsa.headDim, 4]
        )
        return NemoChonkConfig.saturatingSum([kv, indexer])
    }

    /// The fixed state every sequence carries whatever its length: the GDP
    /// recurrent state and the convolution history, per GDP block.
    public static func fixedStateBytes(_ config: NemoChonkConfig) -> Int {
        let gdpBlocks = config.gdpBlockIndices.count
        let perBlock = NemoChonkConfig.saturatingSum([
            config.gdpStateBytesPerBlock, config.gdpConvStateBytesPerBlock,
        ])
        return NemoChonkConfig.saturatingProduct([gdpBlocks, perBlock])
    }

    /// The dense trunk's stored bytes: every required tensor that is not a
    /// routed expert. This is the footprint the memory budget charges, because
    /// the routed experts are read per position rather than held.
    public static func denseWeightBytes(
        catalog: NemoChonkWeightCatalog, config: NemoChonkConfig
    ) -> Int {
        var total = 0
        for (name, _) in NemoChonkWeightCatalog.requiredTensors(config: config) {
            guard let ref = catalog.tensor(name), !isRoutedExpert(name) else { continue }
            total += Int(clamping: ref.byteLength)
        }
        return total
    }

    /// Whether a tensor name is one of the packed routed-expert banks (as
    /// opposed to the shared expert, which is dense and read every position).
    public static func isRoutedExpert(_ name: String) -> Bool {
        name.contains(".experts.") && !name.contains(".shared_experts.")
    }

    /// Positions a budget affords, clamped to `[1, ceiling]`.
    ///
    /// The arithmetic lives in `NemoChonkMemoryPlan.affordableContextLength`,
    /// which is a binary search over the same `fixedBytes` that
    /// `requiredBytes` sums -- so a term added there moves this answer without
    /// a list to keep in step. This is the one-shot convenience form: it
    /// builds the plan at the ceiling and asks it.
    ///
    /// The ENGINE does not call this: it builds the ceiling plan itself and
    /// keeps it (it needs the same plan to size the arena, and reuses it when
    /// the affordable context equals the ceiling). This wrapper exists for
    /// callers that only have a budget, and for the gates that pin the two
    /// answers together.
    ///
    /// There used to be a SECOND implementation here that divided the budget
    /// by `hostBytesPerPosition` after subtracting only `fixedStateBytes`. It
    /// ignored `convertedWeightBytes` (2.30 GiB on the published checkpoint),
    /// so on a tight budget it over-provisioned by ~120k positions, and it was
    /// the one the engine actually called. One implementation, one answer.
    public static func affordableContextLength(
        config: NemoChonkConfig, catalog: NemoChonkWeightCatalog?, budgetGB: Double, ceiling: Int
    ) -> Int {
        let capped = max(1, min(ceiling, config.maxPositionEmbeddings))
        let plan = NemoChonkMemoryPlan.make(
            config: config, catalog: catalog, contextLength: capped
        )
        return plan.affordableContextLength(budgetGB: budgetGB)
    }
}
