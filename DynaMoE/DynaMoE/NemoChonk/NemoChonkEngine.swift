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
    /// `ceiling` is the policy ceiling (`KVCacheProvisioning.policyMaxRows`),
    /// never the checkpoint's 1,048,576 declaration: at the host's 20,480 bytes
    /// per position that declaration is 21.5 GB of rows, which no budget here
    /// should provision eagerly.
    public static func affordableContextLength(
        config: NemoChonkConfig, budgetGB: Double, ceiling: Int
    ) -> Int {
        let ceiling = max(1, min(ceiling, config.maxPositionEmbeddings))
        // Only +infinity means "past the ceiling". NaN is a budget nobody
        // computed and -infinity is no budget at all; both answer the floor.
        // Huge finite budgets are clamped to the ceiling BEFORE the Int
        // conversion, which would otherwise trap.
        if budgetGB.isNaN || budgetGB == -Double.infinity { return 1 }
        if budgetGB == Double.infinity { return ceiling }
        guard budgetGB.isFinite else { return 1 }
        let budget = max(0.0, budgetGB * 1_073_741_824)
        let fixed = Double(fixedStateBytes(config))
        let perPosition = Double(hostBytesPerPosition(config))
        guard perPosition > 0 else { return ceiling }
        let affordable = (budget - fixed) / perPosition
        guard affordable >= 1 else { return 1 }
        guard affordable < Double(ceiling) else { return ceiling }
        return max(1, min(ceiling, Int(affordable)))
    }
}
