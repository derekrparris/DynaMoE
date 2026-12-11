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

import Foundation

/// The operator's standing decision about delegation.
///
/// `nonisolated` for the same reason `SubagentBackendSettings` is: the gate is
/// consulted from prompt building and from non-turn callers that are not
/// main-actor bound.
nonisolated enum SubagentFeatureSettings {
    static let enabledKey = "dynamoe_subagents_enabled"

    /// Absent means OFF. Delegation is opt-in: an install that has never
    /// touched the switch is answered as if background subagents were turned
    /// off, which is what makes the coordinator prompt, the Plan-mode
    /// directive and `tools_discover` agree with the switch's rendered state
    /// on first launch.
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

    /// Pins the answer for a test without touching the app's defaults domain.
    /// The harness gate and every prompt reads the override first, which is
    /// what makes the disabled state assertable from a suite that shares the
    /// app-hosted `UserDefaults.standard`. Mirrors
    /// `SubQDecisionKeySource.hasAnyKeyOverrideForTesting`.
    nonisolated(unsafe) static var enabledOverrideForTesting: Bool?
}
