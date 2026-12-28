//
//  NemoChonkTestSupport.swift
//  DynaMoE
//
//  Small helpers shared by the NemoChonk test suites.
//

import Foundation
@testable import DynaMoE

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

/// Whether a NemoChonk snapshot has everything a load needs: `params.json`,
/// `tekken.json`, a safetensors index and every shard file that index names.
///
/// The suites' skip predicates used to check `params.json` alone, so a
/// half-finished download (params present, `tekken.json` or shards missing)
/// FAILED instead of skipping.
func nemoChonkSnapshotIsComplete(_ snapshot: URL) -> Bool {
    let fm = FileManager.default
    guard fm.fileExists(atPath: snapshot.appendingPathComponent("params.json").path),
          fm.fileExists(atPath: snapshot.appendingPathComponent("tekken.json").path) else {
        return false
    }
    let indexCandidates = [
        "model.safetensors.index.json", "consolidated.safetensors.index.json",
    ]
    guard let index = indexCandidates
        .map({ snapshot.appendingPathComponent($0) })
        .first(where: { fm.fileExists(atPath: $0.path) }),
        let data = try? Data(contentsOf: index),
        let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
        let weightMap = json["weight_map"] as? [String: Any],
        !weightMap.isEmpty else { return false }
    var shards: Set<String> = []
    for value in weightMap.values {
        guard let name = value as? String, !name.isEmpty else { return false }
        shards.insert(name)
    }
    return shards.allSatisfy {
        fm.fileExists(atPath: snapshot.appendingPathComponent($0).path)
    }
}

/// The operator settings NemoChonk's code reads from `UserDefaults`.
///
/// The app-hosted test host shares `UserDefaults.standard` with the
/// operator's installed app, so a machine with one of these set can change a
/// prompt (effort), force the host graph (device off) or change the arena size.
/// Tests that run the real engine neutralize them and restore what they found.
enum NemoChonkOperatorDefaults {
    static let keys = [
        NemoChonkEffort.overrideDefaultsKey,
        CompletionEngine.nemoChonkDeviceOffKey,
        NemoChonkArenaCapacity.overrideDefaultsKey,
    ]

    /// Saves the current values, removes them so the code under test runs on its
    /// published defaults, and returns a closure that puts them back.
    static func neutralize(_ defaults: UserDefaults = .standard) -> () -> Void {
        let saved = keys.map { (key: $0, value: defaults.object(forKey: $0)) }
        for key in keys { defaults.removeObject(forKey: key) }
        return {
            for entry in saved {
                if let value = entry.value {
                    defaults.set(value, forKey: entry.key)
                } else {
                    defaults.removeObject(forKey: entry.key)
                }
            }
        }
    }
}
