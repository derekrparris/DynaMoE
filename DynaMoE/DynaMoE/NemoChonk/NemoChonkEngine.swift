//
//  NemoChonkEngine.swift
//  DynaMoE
//
//  What the engine needs to price a Mistral 5 Nano turn before it builds one:
//  the bytes the host forward holds per position, the fixed recurrent state,
//  and the context a memory budget affords.
//
//  The host forward is the only executor this family has (Phase 3). It stores
//  its sparse K/V rows and its indexer rows as Float, so the budget has to be
//  priced from THAT form rather than from `NemoChonkConfig.kvBytesPerPosition`
//  (the BF16 figure a device cache would use). Pricing the BF16 number would
//  provision twice the rows the host actually allocates, and the sequence would
//  be refused by the allocator instead of by the budget.
//

import Foundation

nonisolated public enum NemoChonkContextBudget {

    /// Bytes the HOST forward holds per position: K and V as Float (4 bytes)
    /// across every sparse block, plus the indexer's own K row.
    public static func hostBytesPerPosition(_ config: NemoChonkConfig) -> Int {
        let sparse = config.sparseBlockIndices.count
        let kv = sparse * 2 * config.nKVHeads * config.headDim * 4
        let indexer = sparse * config.dsa.headDim * 4
        return kv + indexer
    }

    /// The fixed state every sequence carries whatever its length: the GDP
    /// recurrent state and the convolution history, per GDP block.
    public static func fixedStateBytes(_ config: NemoChonkConfig) -> Int {
        let gdpBlocks = config.gdpBlockIndices.count
        return gdpBlocks * (config.gdpStateBytesPerBlock + config.gdpConvStateBytesPerBlock)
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
    /// a list to keep in step. This is the thin wrapper the engine calls: it
    /// builds the plan at the policy ceiling and asks it.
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
