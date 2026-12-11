//  SubagentFeatureSettings.swift
//  DynaMoE
//
//  The master switch for background subagents (SUBAGENTS.md §11).
//
//  The subagent tools are REGISTERED unconditionally, because registration is
//  what keeps `tools_discover`, `ToolLoadError.unavailable` and
//  `runScopedToolNames()` coherent. This switch governs the four delegation
//  tools (`AgentHarness.delegationToolNames`): whether they may be discovered,
//  loaded or executed, not whether they exist — the same shape `subq_decide`
//  uses for its key. `apply_subagent_changes` is exempt on purpose: it never
//  spawns, and a run that finishes after the switch goes off still needs its
//  isolated work landed.
//
//  Read at use time (discover / load / call / prompt build), so a change takes
//  effect on the next turn with no relaunch and no re-registration.
//
//  Absent means off, which is the right default for a fresh install and the
//  wrong answer for one that delegated before this key existed. Nothing else
//  records that decision, so `migrateIfNeeded` seeds it once at launch from
//  proof of prior use; an explicitly stored value is never touched.
//

import Foundation

/// The operator's standing decision about delegation.
///
/// `nonisolated` for the same reason `SubagentBackendSettings` is: the gate is
/// consulted from prompt building and from non-turn callers that are not
/// main-actor bound.
nonisolated enum SubagentFeatureSettings {
    static let enabledKey = "dynamoe_subagents_enabled"

    /// Absent means OFF. Delegation is opt-in: an install with no evidence of
    /// prior use is answered as if background subagents were turned off, which
    /// is what makes the coordinator prompt, the Plan-mode directive and
    /// `tools_discover` agree with the switch's rendered state on first launch.
    /// An install that DID use the feature gets the key written once by
    /// `migrateIfNeeded`, so absence here never has to mean two things.
    static func isEnabled(defaults: UserDefaults = .standard) -> Bool {
        if let override = enabledOverrideForTesting { return override }
        return (defaults.object(forKey: enabledKey) as? Bool) ?? false
    }

    /// Stores the switch. `@AppStorage` writes this key directly from Settings;
    /// this setter exists for tests and for any programmatic writer, so a
    /// value has one spelling regardless of who writes it.
    static func setEnabled(_ enabled: Bool, defaults: UserDefaults = .standard) {
        defaults.set(enabled, forKey: enabledKey)
    }

    /// The prefix every subagent knob shares. Presence of one is proof the
    /// operator configured delegation before the switch existed, which is what
    /// `migrateIfNeeded` reads. The master switch is spelled
    /// `dynamoe_subagents_enabled` and is excluded anyway, because an explicit
    /// value is the caller's answer and a migration must not overrule it.
    static let evidenceKeyPrefix = "dynamoe_subagent_"

    /// Whether this defaults domain shows any sign of subagent use.
    ///
    /// Only keys the operator changes are written (`@AppStorage` seeds no
    /// value by itself), so a backend, a cloud model, a cap, a retention
    /// choice or a notification preference all mean the feature was in use.
    ///
    /// The retention, notification and AFM capacity keys are not delegation
    /// configuration, and counting them is deliberate rather than an oversight:
    /// a stored preference proves the operator touched a subagent surface, and
    /// seeding ON is the conservative direction. A wrong "on" costs one switch
    /// in Settings; a wrong "off" silently removes a capability that install
    /// has stored data for. Narrowing this probe is an upgrade decision, not a
    /// tidy-up, which is why the breadth has a test of its own.
    static func hasPriorUse(defaults: UserDefaults = .standard) -> Bool {
        defaults.dictionaryRepresentation().keys.contains {
            $0.hasPrefix(evidenceKeyPrefix) && $0 != enabledKey
        }
    }

    /// Carries an install that delegated before this switch existed onto the
    /// new default, and answers whether it wrote anything.
    ///
    /// The feature was always on until now, so upgrading an install that used
    /// it with "absent means off" would silently remove a capability the
    /// operator configured. Two independent signals count as proof: a subagent
    /// setting left in this domain, or a stored run record (a run's transcript
    /// and report cannot be regenerated, so its presence is unambiguous).
    /// Neither is enough to overrule an explicit value, which is why the guard
    /// is the STORED key and not `isEnabled()`: this is a migration, not a
    /// second default.
    ///
    /// Called from the app's launch path only. It must not run from the gate
    /// itself, which is consulted on every agent step.
    @discardableResult
    static func migrateIfNeeded(
        defaults: UserDefaults = .standard,
        hasStoredRuns: () -> Bool = { AgentRunStore.shared.hasStoredRuns() }
    ) -> Bool {
        guard defaults.object(forKey: enabledKey) == nil else { return false }
        guard hasPriorUse(defaults: defaults) || hasStoredRuns() else { return false }
        setEnabled(true, defaults: defaults)
        return true
    }

    /// Pins the answer for a test without touching the app's defaults domain.
    /// The harness gate and every prompt reads the override first, which is
    /// what makes the disabled state assertable from a suite that shares the
    /// app-hosted `UserDefaults.standard`. Mirrors
    /// `SubQDecisionKeySource.hasAnyKeyOverrideForTesting`.
    nonisolated(unsafe) static var enabledOverrideForTesting: Bool?
}
