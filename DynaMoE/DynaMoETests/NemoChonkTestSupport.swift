//
//  NemoChonkTestSupport.swift
//  DynaMoE
//
//  Small helpers shared by the NemoChonk test suites.
//

import Foundation

/// The larger of `current` and `candidate`, keeping a NaN visible.
///
/// Swift's `max(0, Float.nan)` is 0, so the common `worst = max(worst,
/// abs(actual - expected))` pattern treated a NaN in either arm as a zero
/// difference and let every `worst == 0` / `<= bar` assertion pass. Returning
/// NaN once any candidate is NaN makes the following comparison fail.
func nemoWorstMagnitude(_ current: Float, _ candidate: Float) -> Float {
    if current.isNaN || candidate.isNaN { return .nan }
    return max(current, candidate)
}
