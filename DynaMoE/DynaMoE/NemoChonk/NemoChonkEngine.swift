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

    /// The positions this family will PROVISION, whatever its `params.json`
    /// declares.
    ///
    /// The published checkpoint declares `max_position_embeddings` 1,048,576,
    /// and `KVCacheProvisioning.policyMaxRows` clamps that to its own 262,144
    /// absolute maximum -- which is still 5.37 GB of sparse K/V rows (8 sparse
    /// blocks x (2 x 256 + 128) x 262,144 x 4 B) allocated EAGERLY in both the
    /// host `NemoChonkSparseState` and the device buffers, for a 10-token
    /// prompt. The family's own budget story is the 32,768-position cache
    /// (671 MB): `ModelConfig.nemoChonkBridge` publishes THIS number as the
    /// bridged config's `max_position_embeddings`, so the policy ceiling, the
    /// Settings slider and the prompt-fit refusal all agree on it.
    ///
    /// The checkpoint's own declaration is still what `NemoChonkConfig` carries
    /// and validates; this is the PROVISIONED ceiling, not the model's window.
    public static let provisionedCeilingRows = 32_768

    /// The ceiling the launch path provisions against: the policy's row ceiling
    /// clamped to `provisionedCeilingRows`.
    ///
    /// `KVCacheProvisioning.policyMaxRows` clamps a config's declared window to
    /// its own 262,144 absolute maximum, so a config that did not come through
    /// `ModelConfig.nemoChonkBridge` (a hand-built one in a test, or a future
    /// change) could still ask for far more rows than this family's cache
    /// story. The clamp lives here once so the launch path, the memory plan
    /// and the gate all read the same number.
    public static func policyCeilingRows(for config: ModelConfig?) -> Int {
        min(
            KVCacheProvisioning.policyMaxRows(config: config),
            provisionedCeilingRows
        )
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
