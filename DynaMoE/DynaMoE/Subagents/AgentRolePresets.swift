//
//  AgentRolePresets.swift
//  DynaMoE
//
//  Roles as data: what a preset may touch, how it is isolated, and how much it
//  may spend. See SUBAGENTS.md §9.
//

import Foundation

/// The tools a run can be given, grouped so a preset reads as a capability.
nonisolated enum AgentToolSurface {
    static let read: [String] = [
        "file_read", "find_files", "grep_search", "codebase_search",
        "find_symbol_definition", "find_references"
    ]
    static let web: [String] = ["web_search", "web_fetch"]
    static let skills: [String] = ["skill_load"]
    static let write: [String] = ["file_write", "file_edit"]
    static let shell: [String] = ["shell_run"]
    static let gitRead: [String] = ["git_status", "git_diff"]
    static let gitWrite: [String] = ["git_commit"]
    static let lint: [String] = ["lint_diagnostics"]

    static let writeCapable: Set<String> = Set(write + shell + gitWrite)
}

nonisolated struct AgentPresetDefinition: Equatable, Sendable {
    var preset: AgentRolePreset
    var toolNames: [String]
    var maxSteps: Int
    var maxCompletionTokens: Int
    var maxWallClockSeconds: Int

    /// True when this preset can change the tree, the repository or the system.
    var canMutate: Bool {
        !Set(toolNames).isDisjoint(with: AgentToolSurface.writeCapable)
    }
}

nonisolated enum AgentRolePresetCatalog {
    /// The doc's table, as data. A preset never carries a pipeline: the loop and
    /// the tools are the same for every role; the role changes what it may use
    /// and how long it may work.
    static func definition(for preset: AgentRolePreset) -> AgentPresetDefinition {
        switch preset {
        case .explore:
            return defaultDefinition(
                preset: .explore,
                toolNames: AgentToolSurface.read + AgentToolSurface.web + AgentToolSurface.skills
            )
        case .implementer:
            return defaultDefinition(
                preset: .implementer,
                toolNames: AgentToolSurface.read + AgentToolSurface.write + AgentToolSurface.shell
                    + AgentToolSurface.gitRead + AgentToolSurface.gitWrite + AgentToolSurface.lint
            )
        case .verifier:
            return defaultDefinition(
                preset: .verifier,
                toolNames: AgentToolSurface.read + AgentToolSurface.shell + AgentToolSurface.lint
            )
        case .reviewer:
            return defaultDefinition(
                preset: .reviewer,
                toolNames: AgentToolSurface.read + AgentToolSurface.gitRead
            )
        case .general, .custom:
            return defaultDefinition(
                preset: preset,
                toolNames: AgentToolSurface.read
            )
        }
    }

    /// Every preset defaults to `AgentBudget`'s own clamps (1,000 steps,
    /// 10,000,000 completion tokens, 86,400 s). The operator is not concerned
    /// with hard caps on subagents and wants results: a run should end on
    /// `complete`, a loop guard, its context limit or Stop, not on a preset's
    /// arbitrary number. The clamps still bound a model-supplied override.
    ///
    /// The three budget fields on `AgentPresetDefinition` are kept so a
    /// preset can still be given its own numbers later; today they are the
    /// clamps for every preset.
    private static func defaultDefinition(
        preset: AgentRolePreset,
        toolNames: [String]
    ) -> AgentPresetDefinition {
        AgentPresetDefinition(
            preset: preset,
            toolNames: toolNames,
            maxSteps: AgentBudget.maximumSteps,
            maxCompletionTokens: AgentBudget.maximumCompletionTokens,
            maxWallClockSeconds: AgentBudget.maximumWallClockSeconds
        )
    }

    /// A role title from the model, mapped onto a preset.
    ///
    /// Matches the old archetype vocabulary so a prompt that asks for a
    /// "Codebase Researcher" or a "Test Runner" keeps meaning what it meant,
    /// but the run behind it is a real agent loop rather than a canned pipeline.
    static func match(role: String) -> AgentRolePreset {
        let lowered = role.lowercased()
        // Whole words where the stem is short enough to hide inside another one:
        // a plain `contains("test")` also matches "latest" and "contest", so a
        // role titled "Contest judge" resolved to a verifier. The longer stems
        // ("verif", "investigat") are prefixes by intent and stay substring tests.
        func has(_ word: String) -> Bool {
            let pattern = "(^|[^a-z0-9_])" + word + "([^a-z0-9_]|$)"
            guard let regex = try? NSRegularExpression(pattern: pattern) else { return false }
            let range = NSRange(location: 0, length: (lowered as NSString).length)
            return regex.firstMatch(in: lowered, options: [], range: range) != nil
        }
        if has("test") || has("runner") || lowered.contains("verif") || has("qa") {
            return .verifier
        }
        if lowered.contains("review") || lowered.contains("audit") {
            return .reviewer
        }
        if lowered.contains("implement") || lowered.contains("shader") || lowered.contains("optimi")
            || lowered.contains("refactor") || lowered.contains("document") {
            return .implementer
        }
        if lowered.contains("research") || lowered.contains("search") || lowered.contains("explore")
            || lowered.contains("investigat") {
            return .explore
        }
        return .general
    }

    static func preset(named raw: String?, role: String) -> AgentRolePreset {
        guard let raw, !raw.isEmpty else { return match(role: role) }
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "explore": return .explore
        case "implementer": return .implementer
        case "verifier": return .verifier
        case "reviewer": return .reviewer
        case "general": return .general
        case "custom": return .custom
        default: return match(role: role)
        }
    }

    /// The run's budget: the preset's defaults, with the caller's explicit
    /// numbers winning. A budget is enforcement, not a suggestion, so a value
    /// the caller gave is never silently clamped to the preset — but the
    /// values arrive from a MODEL's spawn arguments, so each is clamped to
    /// `AgentBudget`'s own bounds: an inflated `max_wall_clock_seconds` would
    /// trap the loop's nanosecond arithmetic and take the app down, and a
    /// runaway `max_steps` would keep a run alive for days.
    ///
    /// For a spawn this clamp is the FALLBACK, not the rule the model meets:
    /// every preset already defaults to the clamp, so `AgentSpawnResolver.resolve`
    /// refuses an override ABOVE one by name (`AgentSpawnError.budgetAboveClamp`)
    /// before this is called. The clamp stays for other callers and for the
    /// floor (`min(max(1, value), ...)`), which turns a zero or negative
    /// override into 1 rather than a run that cannot take a step.
    static func budget(for definition: AgentPresetDefinition, overrides: AgentBudgetOverrides?) -> AgentBudget {
        var budget = AgentBudget(
            maxSteps: definition.maxSteps,
            maxCompletionTokens: definition.maxCompletionTokens,
            maxWallClockSeconds: definition.maxWallClockSeconds,
            maxCostUSD: nil
        )
        guard let overrides else { return budget }
        if let value = overrides.maxSteps {
            budget.maxSteps = min(max(1, value), AgentBudget.maximumSteps)
        }
        if let value = overrides.maxCompletionTokens {
            budget.maxCompletionTokens = min(max(1, value), AgentBudget.maximumCompletionTokens)
        }
        if let value = overrides.maxWallClockSeconds {
            budget.maxWallClockSeconds = min(max(1, value), AgentBudget.maximumWallClockSeconds)
        }
        if let value = overrides.maxCostUSD {
            // A non-finite or non-positive override is refused by the spawn
            // resolver before it reaches here; folded anyway so no OTHER
            // caller can turn `.nan` into a "$0 ceiling" (Swift's
            // `max(0, .nan)` returns 0) or let an infinite ceiling silently
            // disable the guard. A $0 ceiling fails the loop at step 0 with
            // "exhausted its cost budget", which is not a ceiling anyone meant.
            budget.maxCostUSD = value.isFinite && value > 0 ? value : nil
            if budget.maxCostUSD == nil {
                // Dropped, but not silently: "no ceiling" is not what was
                // asked for, and the operator is the only one who can fix the
                // number.
                DiagLog.warning(
                    "subagent.budget",
                    "ignoring a cost ceiling of \(value): a ceiling must be finite and positive, so this run has none"
                )
            }
        }
        return budget
    }

    /// Read-only runs may be automatic; a run that can write on the main tree
    /// asks before every change, one that writes inside its own worktree asks
    /// once at spawn, and plan mode denies writes outright.
    ///
    /// `definition`'s own tool names are only a DEFAULT: a spawn may replace
    /// them with `allowed_tools`, so the decision reads the tools the run was
    /// actually given. Deriving it from the preset meant `preset:"explore"` +
    /// `allowed_tools:["file_write"]` was classified read-only, approved with
    /// no card, and then denied every write by its own run scope — with a
    /// worktree, an empty one after the operator had approved a writer.
    static func approvalPolicy(
        toolNames: [String],
        mode: AgentMode,
        isolated: Bool = false
    ) -> AgentApprovalPolicy {
        if mode == .plan { return .deny }
        let canMutate = !Set(toolNames).isDisjoint(with: AgentToolSurface.writeCapable)
        guard canMutate else { return .auto }
        return isolated ? .spawnOnly : .everyStateChange
    }

    /// The preset-only form, for callers that have no resolved tool list.
    static func approvalPolicy(
        preset definition: AgentPresetDefinition,
        mode: AgentMode,
        isolated: Bool = false
    ) -> AgentApprovalPolicy {
        approvalPolicy(toolNames: definition.toolNames, mode: mode, isolated: isolated)
    }
}

/// The budget fields a spawn may override, all optional.
nonisolated struct AgentBudgetOverrides: Equatable, Sendable {
    var maxSteps: Int?
    var maxCompletionTokens: Int?
    var maxWallClockSeconds: Int?
    var maxCostUSD: Double?

    init(
        maxSteps: Int? = nil,
        maxCompletionTokens: Int? = nil,
        maxWallClockSeconds: Int? = nil,
        maxCostUSD: Double? = nil
    ) {
        self.maxSteps = maxSteps
        self.maxCompletionTokens = maxCompletionTokens
        self.maxWallClockSeconds = maxWallClockSeconds
        self.maxCostUSD = maxCostUSD
    }
}
