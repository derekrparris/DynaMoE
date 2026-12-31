//
//  AgentRunModels.swift
//  DynaMoE
//
//  Value model for the model-backed subagent runtime. See SUBAGENTS.md.
//

import Foundation

nonisolated enum AgentBackendKind: String, Codable, Equatable, Sendable {
    case cloud
    case local
    case appleFoundationModel
    case scripted

    var displayName: String {
        switch self {
        case .cloud: return "Cloud"
        case .local: return "Local"
        case .appleFoundationModel: return "Apple Foundation Model"
        case .scripted: return "Scripted"
        }
    }
}

nonisolated struct AgentBackendDescriptor: Codable, Equatable, Sendable {
    var kind: AgentBackendKind
    var providerId: String?
    var modelId: String?
    var displayName: String

    var isRemote: Bool { kind == .cloud }

    static let scripted = AgentBackendDescriptor(
        kind: .scripted,
        providerId: nil,
        modelId: nil,
        displayName: "Scripted"
    )

    /// The cloud context window for this descriptor, or nil when the descriptor
    /// does not name both a provider and a model.
    ///
    /// A missing id used to be turned into `""` at the call site, which made
    /// `CloudContextPolicy` fall through to the single global fallback window:
    /// an unknown descriptor acquired whatever window the operator set for a
    /// different model instead of having no window. Nil is the honest answer —
    /// no clamping, no compaction guessed from another model.
    nonisolated func cloudContextWindow(defaults: UserDefaults = .standard) -> Int? {
        guard let providerId, !providerId.isEmpty,
              let modelId, !modelId.isEmpty else { return nil }
        return CloudContextPolicy.window(
            forModelId: modelId, providerId: providerId, defaults: defaults
        )
    }

    /// The output limit this descriptor's model published in its catalog (or
    /// learned from a refusal), or nil when the descriptor or catalog has none.
    nonisolated func cloudObservedOutputLimit(defaults: UserDefaults = .standard) -> Int? {
        guard let providerId, !providerId.isEmpty,
              let modelId, !modelId.isEmpty else { return nil }
        return CloudContextPolicy.observedLimit(
            forModelId: modelId, providerId: providerId, defaults: defaults
        )?.maxOutput
    }
}

nonisolated enum AgentRunStatus: String, Codable, Equatable, Sendable, CaseIterable {
    case pending
    case preparing
    case running
    case waitingForApproval
    case completed
    case failed
    case cancelled
    case blocked

    var isTerminal: Bool {
        switch self {
        case .completed, .failed, .cancelled, .blocked: return true
        case .pending, .preparing, .running, .waitingForApproval: return false
        }
    }

    var displayName: String {
        switch self {
        case .pending: return "Pending"
        case .preparing: return "Preparing"
        case .running: return "Running"
        case .waitingForApproval: return "Awaiting Approval"
        case .completed: return "Completed"
        case .failed: return "Failed"
        case .cancelled: return "Cancelled"
        case .blocked: return "Blocked"
        }
    }
}

nonisolated enum AgentRolePreset: String, Codable, Equatable, Sendable, CaseIterable {
    case explore
    case implementer
    case verifier
    case reviewer
    case general
    case custom

    var displayName: String {
        switch self {
        case .explore: return "Explore"
        case .implementer: return "Implementer"
        case .verifier: return "Verifier"
        case .reviewer: return "Reviewer"
        case .general: return "General"
        case .custom: return "Custom"
        }
    }
}

/// Public because `AgentHarness.buildWorkerSystemPrompt` and
/// `buildCloudWorkerSystemPrompt` are public and take one: a worker prompt
/// names the run's real ceiling (`workerBudgetLine`), so the type has to cross
/// that signature. `AgentApprovalPolicy` is public for the same reason.
nonisolated public struct AgentBudget: Codable, Equatable, Sendable {
    var maxSteps: Int
    var maxCompletionTokens: Int
    var maxWallClockSeconds: Int
    var maxCostUSD: Double?

    /// The default budget, set to the clamps themselves: the operator is not
    /// concerned with hard caps on subagents and wants results, so a run is
    /// bounded by `complete`, the loop guards, the model's context limit or
    /// Stop rather than by an arbitrary number. Every preset defaults to the
    /// same values (`AgentRolePresetCatalog.definition(for:)`).
    static let standard = AgentBudget(
        maxSteps: maximumSteps,
        maxCompletionTokens: maximumCompletionTokens,
        maxWallClockSeconds: maximumWallClockSeconds,
        maxCostUSD: nil
    )

    /// Model-supplied overrides are bounded by these clamps. A huge
    /// `max_wall_clock_seconds` traps the loop's nanosecond conversion and
    /// takes the app down; a runaway `max_steps` or token budget outlives
    /// every real task. `AgentSpawnResolver.resolve` refuses an override ABOVE
    /// one of them by name (`AgentSpawnError.budgetAboveClamp`) rather than
    /// clamping it, because every preset already defaults to the clamp;
    /// `AgentRolePresetCatalog.budget` still folds any other caller's number
    /// into these bounds.
    static let maximumSteps = 1_000
    static let maximumCompletionTokens = 10_000_000
    static let maximumWallClockSeconds = 86_400

    /// Whether a budget still promises anything after clamping: a spawn whose
    /// overrides clamp to a zero step, token or time budget would start and
    /// stop immediately, so it is refused rather than run.
    var isValid: Bool {
        maxSteps > 0 && maxCompletionTokens > 0 && maxWallClockSeconds > 0
    }
}

nonisolated enum AgentIsolation: Codable, Equatable, Sendable {
    case none
    case worktree(path: String, branch: String)

    var isIsolated: Bool {
        if case .worktree = self { return true }
        return false
    }

    var worktreePath: String? {
        if case .worktree(let path, _) = self { return path }
        return nil
    }

    var worktreeBranch: String? {
        if case .worktree(_, let branch) = self { return branch }
        return nil
    }
}

nonisolated public enum AgentApprovalPolicy: String, Codable, Equatable, Sendable {
    case auto
    case spawnOnly
    case everyStateChange
    case deny

    var displayName: String {
        switch self {
        case .auto: return "Automatic"
        case .spawnOnly: return "Approve at spawn only"
        case .everyStateChange: return "Approve every change"
        case .deny: return "Denied"
        }
    }
}

nonisolated enum AgentUnpricedReason: String, Codable, Equatable, Sendable {
    /// The model has no recorded price, so a token count can be named but not
    /// converted to dollars.
    case noPriceRecorded
    /// The provider billed a request but reported no usage block (or an
    /// incomplete one), so neither the tokens nor the dollars can be named.
    /// This is NOT a missing price: sending the operator to record one would
    /// fix nothing.
    case providerOmittedUsage
}

nonisolated struct AgentUsage: Codable, Equatable, Sendable {
    var steps: Int = 0
    var promptTokens: Int = 0
    var completionTokens: Int = 0
    var cachedTokens: Int = 0
    var costUSD: Double = 0
    /// True when a backend reported token usage for a model with no recorded
    /// price, so `costUSD` is a FLOOR rather than the bill. A cost ceiling that
    /// compares against an unpriced run is inert — the tokens cost something
    /// the app cannot name — so the loop refuses to run with a ceiling it
    /// cannot enforce instead of reading this as "$0 spent".
    var costIsUnpriced: Bool = false
    /// WHY the cost could not be priced, so the refusal names something the
    /// operator can act on. See `AgentUnpricedReason`.
    var costUnpricedReason: AgentUnpricedReason? = nil
    /// The completion count of the LAST request, beside `latestPromptTokens`.
    /// The context footprint is the last prompt (which already contains every
    /// earlier completion) plus only this step's generation, not the sum of
    /// every step's completions.
    var latestCompletionTokens: Int = 0
    var wallClockSeconds: Double = 0
    var toolCalls: Int = 0
    var backendRequests: Int = 0
    /// The prompt size of the LAST request this usage folded in. Every backend
    /// reports the FULL prompt each step was sent (correct for billing, and the
    /// spend column prices it), so `promptTokens` summed over steps grows with
    /// the square of the step count while the run's context only grows with the
    /// conversation. This field is what the UI's "tokens" number is made of
    /// (see `contextTokens`); it is never summed by `merge`.
    var latestPromptTokens: Int = 0

    /// Present because `init(from:)` below displaces the memberwise init, and
    /// every call site builds a usage as `AgentUsage()` then sets fields.
    init() {}

    private static func saturatingAdd(_ a: Int, _ b: Int) -> Int {
        let (sum, overflow) = a.addingReportingOverflow(b)
        if overflow {
            return b >= 0 ? Int.max : Int.min
        }
        return sum
    }

    mutating func merge(_ other: AgentUsage) {
        steps = Self.saturatingAdd(steps, other.steps)
        promptTokens = Self.saturatingAdd(promptTokens, other.promptTokens)
        completionTokens = Self.saturatingAdd(completionTokens, other.completionTokens)
        cachedTokens = Self.saturatingAdd(cachedTokens, other.cachedTokens)
        costUSD += other.costUSD
        costIsUnpriced = costIsUnpriced || other.costIsUnpriced
        // `noPriceRecorded` is the ACTIONABLE cause (recording a price fixes
        // it) and a provider that omitted usage is a different fact, so it
        // wins over `providerOmittedUsage` regardless of which step reported
        // first. Previously the first cause won for the life of the run.
        if costUnpricedReason == nil
            || costUnpricedReason == .providerOmittedUsage && other.costUnpricedReason == .noPriceRecorded {
            costUnpricedReason = other.costUnpricedReason
        }
        wallClockSeconds += other.wallClockSeconds
        toolCalls = Self.saturatingAdd(toolCalls, other.toolCalls)
        backendRequests = Self.saturatingAdd(backendRequests, other.backendRequests)
        // "Latest" means the NEWEST step's value, not the largest: the loop can
        // compact a run's context, so a later prompt may be smaller than an
        // earlier one. Zero is ABSENCE (a usage-less turn, or a backend that
        // reports only the billed sums), so it leaves what the last step that
        // did report said.
        if other.latestPromptTokens > 0 {
            latestPromptTokens = other.latestPromptTokens
        }
        if other.latestCompletionTokens > 0 {
            latestCompletionTokens = other.latestCompletionTokens
        }
    }

    /// The billed token total: every step's full prompt plus everything
    /// generated. This is what the requests cost, not what the conversation
    /// carries.
    var totalTokens: Int { Self.saturatingAdd(promptTokens, completionTokens) }

    /// The context footprint the UI shows — the same doctrine as the chat
    /// header's token chip: "the prompt the model last ingested plus the tokens
    /// it generated", not a running total of what each step billed. A record
    /// that predates `latestPromptTokens` falls back to its recorded sum, the
    /// only number it holds.
    var contextTokens: Int {
        guard latestPromptTokens > 0 else {
            // A record that predates both fields holds only the sums.
            return Self.saturatingAdd(promptTokens, completionTokens)
        }
        // The last prompt already CONTAINS every earlier step's generation,
        // so adding the summed `completionTokens` counted them twice. Only
        // this step's output is still part of the live context.
        return Self.saturatingAdd(latestPromptTokens, latestCompletionTokens)
    }

    /// Defaults-tolerant on purpose: the store's decode-failure path is "the
    /// record is lost", so a stored usage that predates a field must still
    /// decode with that field's default rather than failing the whole record.
    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        steps = try container.decodeIfPresent(Int.self, forKey: .steps) ?? 0
        promptTokens = try container.decodeIfPresent(Int.self, forKey: .promptTokens) ?? 0
        completionTokens = try container.decodeIfPresent(Int.self, forKey: .completionTokens) ?? 0
        cachedTokens = try container.decodeIfPresent(Int.self, forKey: .cachedTokens) ?? 0
        costUSD = try container.decodeIfPresent(Double.self, forKey: .costUSD) ?? 0
        costIsUnpriced = try container.decodeIfPresent(Bool.self, forKey: .costIsUnpriced) ?? false
        costUnpricedReason = try container.decodeIfPresent(AgentUnpricedReason.self, forKey: .costUnpricedReason)
        wallClockSeconds = try container.decodeIfPresent(Double.self, forKey: .wallClockSeconds) ?? 0
        toolCalls = try container.decodeIfPresent(Int.self, forKey: .toolCalls) ?? 0
        backendRequests = try container.decodeIfPresent(Int.self, forKey: .backendRequests) ?? 0
        latestPromptTokens = try container.decodeIfPresent(Int.self, forKey: .latestPromptTokens) ?? 0
        latestCompletionTokens = try container.decodeIfPresent(Int.self, forKey: .latestCompletionTokens) ?? 0
    }
}

nonisolated struct AgentFinding: Codable, Equatable, Sendable {
    var claim: String
    var evidence: String
    var confidence: Double
}

nonisolated struct AgentTestOutcome: Codable, Equatable, Sendable {
    var command: String
    var exitCode: Int32
    var passed: Int?
    var failed: Int?
    var summary: String

    var succeeded: Bool { exitCode == 0 && (failed ?? 0) == 0 }
}

nonisolated struct AgentReport: Codable, Equatable, Sendable {
    var status: AgentRunStatus
    var summary: String
    var findings: [AgentFinding]
    var changedFiles: [String]
    var diff: String?
    var tests: [AgentTestOutcome]
    var risks: [String]
    var openQuestions: [String]
    var usage: AgentUsage
    var backend: AgentBackendDescriptor

}

nonisolated extension AgentReport {
    /// Defaults-tolerant like `AgentUsage`: a report is persisted inside a run
    /// record, so one field it predates must not make the whole run unreadable.
    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        status = try container.decodeIfPresent(AgentRunStatus.self, forKey: .status) ?? .completed
        summary = try container.decodeIfPresent(String.self, forKey: .summary) ?? ""
        findings = try container.decodeIfPresent([AgentFinding].self, forKey: .findings) ?? []
        changedFiles = try container.decodeIfPresent([String].self, forKey: .changedFiles) ?? []
        diff = try container.decodeIfPresent(String.self, forKey: .diff)
        tests = try container.decodeIfPresent([AgentTestOutcome].self, forKey: .tests) ?? []
        risks = try container.decodeIfPresent([String].self, forKey: .risks) ?? []
        openQuestions = try container.decodeIfPresent([String].self, forKey: .openQuestions) ?? []
        usage = try container.decodeIfPresent(AgentUsage.self, forKey: .usage) ?? AgentUsage()
        backend = try container.decodeIfPresent(AgentBackendDescriptor.self, forKey: .backend)
            ?? AgentBackendDescriptor(kind: .scripted, providerId: nil, modelId: nil, displayName: "Scripted")
    }
}

nonisolated enum AgentTranscriptEntryKind: String, Codable, Equatable, Sendable {
    case task
    case assistantText
    case assistantThinking
    case toolCall
    case toolResult
    case status
    case usage
}

nonisolated struct AgentTranscriptEntry: Identifiable, Codable, Equatable, Sendable {
    var id: UUID
    var index: Int
    var stepIndex: Int
    var timestamp: Date
    var kind: AgentTranscriptEntryKind
    var text: String?
    var toolRecord: ToolCallRecord?

    init(
        id: UUID = UUID(),
        index: Int,
        stepIndex: Int,
        timestamp: Date = Date(),
        kind: AgentTranscriptEntryKind,
        text: String? = nil,
        toolRecord: ToolCallRecord? = nil
    ) {
        self.id = id
        self.index = index
        self.stepIndex = stepIndex
        self.timestamp = timestamp
        self.kind = kind
        self.text = text
        self.toolRecord = toolRecord
    }

}

nonisolated extension AgentTranscriptEntry {
    /// Defaults-tolerant like `AgentUsage`: a transcript entry is persisted
    /// inside a run record, and one entry that predates a field must not make
    /// the whole run unreadable. In an EXTENSION so the memberwise init the
    /// loop and the tests use survives: a custom `init(from:)` in the body
    /// would displace it.
    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decodeIfPresent(UUID.self, forKey: .id) ?? UUID()
        index = try container.decodeIfPresent(Int.self, forKey: .index) ?? 0
        stepIndex = try container.decodeIfPresent(Int.self, forKey: .stepIndex) ?? 0
        timestamp = try container.decodeIfPresent(Date.self, forKey: .timestamp) ?? Date()
        kind = try container.decodeIfPresent(AgentTranscriptEntryKind.self, forKey: .kind) ?? .status
        text = try container.decodeIfPresent(String.self, forKey: .text)
        toolRecord = try container.decodeIfPresent(ToolCallRecord.self, forKey: .toolRecord)
    }
}

nonisolated struct AgentMessageRecord: Identifiable, Codable, Equatable, Sendable {
    var id: UUID
    var sender: String
    var content: String
    var timestamp: Date

    init(id: UUID = UUID(), sender: String, content: String, timestamp: Date = Date()) {
        self.id = id
        self.sender = sender
        self.content = content
        self.timestamp = timestamp
    }
}

nonisolated struct AgentRunRecord: Identifiable, Codable, Equatable, Sendable {
    var id: UUID
    var parentSessionId: UUID?
    var parentTurnId: UUID?
    var role: String
    var preset: AgentRolePreset
    var task: String
    var contextSummary: String?
    var backend: AgentBackendDescriptor
    var workingDirectory: String
    var isolation: AgentIsolation
    var allowedTools: [String]
    var budget: AgentBudget
    var status: AgentRunStatus
    var createdAt: Date
    var startedAt: Date?
    var completedAt: Date?
    var transcript: [AgentTranscriptEntry]
    var report: AgentReport?
    var usage: AgentUsage
    var messages: [AgentMessageRecord]
    var error: String?
    var depth: Int
    var summaryRelayed: Bool
    /// When an isolated run's changes were applied to the main tree, if they
    /// were. Optional and additive: records written before Phase 4 decode with
    /// no value, and a newer build's field is never rewritten by an older one.
    var appliedAt: Date?
    /// The branch the main tree had CHECKED OUT when this run's work landed.
    /// An apply lands on whatever is checked out, so the record is the only
    /// place that answers "where did it go" after the fact.
    var appliedToBranch: String?
    /// Files a patch could not carry that are still in the run's worktree, so
    /// an APPLIED run can still keep its tree. Optional and additive: a record
    /// written before this field decodes with nil, which means no kept tree.
    /// The launch sweep protects a worktree while this is non-empty, because
    /// deleting it would destroy the only copy of those files.
    var keptIgnoredFiles: [String]?
    /// The main repository an isolated worktree was cut from. Optional and
    /// additive: a record written before this field falls back to deriving the
    /// root from git, which cannot name the main worktree of a submodule or a
    /// `--separate-git-dir` repository from a linked worktree alone.
    var repositoryRoot: String?
    /// The commit the worktree was cut from. Optional and additive. Snapshots
    /// are taken against it, so a reset or rebase on the main branch cannot
    /// change what a restored run appears to have changed.
    var baseCommit: String?
    var schemaVersion: Int

    static let currentSchemaVersion = 1


    init(
        id: UUID = UUID(),
        parentSessionId: UUID? = nil,
        parentTurnId: UUID? = nil,
        role: String,
        preset: AgentRolePreset = .general,
        task: String,
        contextSummary: String? = nil,
        backend: AgentBackendDescriptor,
        workingDirectory: String,
        isolation: AgentIsolation = .none,
        allowedTools: [String],
        budget: AgentBudget = .standard,
        status: AgentRunStatus = .pending,
        createdAt: Date = Date(),
        startedAt: Date? = nil,
        completedAt: Date? = nil,
        transcript: [AgentTranscriptEntry] = [],
        report: AgentReport? = nil,
        usage: AgentUsage = AgentUsage(),
        messages: [AgentMessageRecord] = [],
        error: String? = nil,
        depth: Int = 0,
        summaryRelayed: Bool = false,
        appliedAt: Date? = nil,
        appliedToBranch: String? = nil,
        keptIgnoredFiles: [String]? = nil,
        repositoryRoot: String? = nil,
        baseCommit: String? = nil,
        schemaVersion: Int = AgentRunRecord.currentSchemaVersion
    ) {
        self.id = id
        self.parentSessionId = parentSessionId
        self.parentTurnId = parentTurnId
        self.role = role
        self.preset = preset
        self.task = task
        self.contextSummary = contextSummary
        self.backend = backend
        self.workingDirectory = workingDirectory
        self.isolation = isolation
        self.allowedTools = allowedTools
        self.budget = budget
        self.status = status
        self.createdAt = createdAt
        self.startedAt = startedAt
        self.completedAt = completedAt
        self.transcript = transcript
        self.report = report
        self.usage = usage
        self.messages = messages
        self.error = error
        self.depth = depth
        self.summaryRelayed = summaryRelayed
        self.appliedAt = appliedAt
        self.appliedToBranch = appliedToBranch
        self.keptIgnoredFiles = keptIgnoredFiles
        self.repositoryRoot = repositoryRoot
        self.baseCommit = baseCommit
        self.schemaVersion = schemaVersion
    }

    /// Whether deleting this record would leave a worktree nothing protects.
    ///
    /// An unapplied isolated run's tree is the only full copy of its work; so
    /// is an APPLIED run's tree kept because a patch could not carry its
    /// git-ignored files. Both are the operator's to clear, never the clock's.
    nonisolated var holdsWorktreeWork: Bool {
        isolation.isIsolated
            && (appliedAt == nil || !(keptIgnoredFiles?.isEmpty ?? true))
    }

    /// The text the relay still owes the coordinator, or nil when there is
    /// nothing to deliver.
    ///
    /// This is the ONE definition of "owed": the store's relay index, the send
    /// path and the inspector's unread badge all ask it, so they cannot
    /// disagree about which reports are still waiting to be shown.
    ///
    /// A cancelled run is the case with a rule of its own. Its `error` is the
    /// stop reason, and injecting "the run was cancelled" into the next turn
    /// spends a request to say what the operator just did. The partial report
    /// the loop manages to write as it unwinds is the part worth relaying,
    /// which is why the run stays unread until that lands. Once it is terminal
    /// with no partial (a Stop during preparation, a loop that produced
    /// nothing), there is nothing left to wait for and the record settles
    /// rather than being owed on every later send.
    nonisolated var relaySummaryText: String? {
        guard status.isTerminal, !summaryRelayed else { return nil }
        let trimmedError = error?.trimmingCharacters(in: .whitespacesAndNewlines)
        if status == .cancelled {
            let partial = report?.summary
                .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            guard !partial.isEmpty, partial != trimmedError else { return nil }
            return partial
        }
        let recorded = report?.summary
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        // An EMPTY summary is not an answer. `report?.summary ?? error` kept the
        // empty string and never reached the error, so a failed or blocked run
        // whose loop wrote no prose was treated as having nothing to relay: the
        // store omitted it and the report was dropped once its instance was
        // evicted.
        let summary = recorded.isEmpty ? (trimmedError ?? "") : recorded
        return summary.isEmpty ? nil : summary
    }

    /// The relay line's payload, or nil when nothing is owed — the same
    /// decision as `relaySummaryText`, with the fields the send path would
    /// otherwise have to re-decode the whole record for.
    ///
    /// The store's index keeps these, so a synchronous send never reads disk:
    /// it has the summary, the role, the status and the timestamp already.
    nonisolated var relayOwed: RelayOwed? {
        guard let summary = relaySummaryText else { return nil }
        return RelayOwed(
            runId: id,
            role: role,
            status: status,
            summary: summary,
            timestamp: completedAt ?? startedAt ?? createdAt
        )
    }
}

/// One report the relay still owes a conversation, as the store's index keeps
/// it: everything a `[SUBAGENT_RESULT]` line needs, decoded once.
nonisolated struct RelayOwed: Sendable, Equatable {
    let runId: UUID
    let role: String
    let status: AgentRunStatus
    let summary: String
    let timestamp: Date
}

nonisolated extension AgentRunRecord {
    private enum CodingKeys: String, CodingKey {
        case id, parentSessionId, parentTurnId, role, preset, task, contextSummary
        case backend, workingDirectory, isolation, allowedTools, budget, status
        case createdAt, startedAt, completedAt, transcript, report, usage
        case messages, error, depth, summaryRelayed, appliedAt, appliedToBranch
        case keptIgnoredFiles, repositoryRoot, baseCommit, schemaVersion
    }

    /// Every field is `decodeIfPresent` with the value its initializer
    /// defaults to, for the same reason `AgentUsage` is: the store's
    /// decode-failure path is "the record is lost", so a record written
    /// before a field existed must still decode. Adding a field here is
    /// therefore safe for old records; removing or renaming one is not
    /// (`.custom` preset is the enum case a rename would orphan).
    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decode(UUID.self, forKey: .id)
        parentSessionId = try container.decodeIfPresent(UUID.self, forKey: .parentSessionId)
        parentTurnId = try container.decodeIfPresent(UUID.self, forKey: .parentTurnId)
        role = try container.decodeIfPresent(String.self, forKey: .role) ?? ""
        preset = try container.decodeIfPresent(AgentRolePreset.self, forKey: .preset) ?? .general
        task = try container.decodeIfPresent(String.self, forKey: .task) ?? ""
        contextSummary = try container.decodeIfPresent(String.self, forKey: .contextSummary)
        backend = try container.decodeIfPresent(AgentBackendDescriptor.self, forKey: .backend)
            ?? AgentBackendDescriptor(kind: .scripted, providerId: nil, modelId: nil, displayName: "Scripted")
        workingDirectory = try container.decodeIfPresent(String.self, forKey: .workingDirectory) ?? ""
        isolation = try container.decodeIfPresent(AgentIsolation.self, forKey: .isolation) ?? .none
        allowedTools = try container.decodeIfPresent([String].self, forKey: .allowedTools) ?? []
        budget = try container.decodeIfPresent(AgentBudget.self, forKey: .budget) ?? .standard
        status = try container.decodeIfPresent(AgentRunStatus.self, forKey: .status) ?? .pending
        createdAt = try container.decodeIfPresent(Date.self, forKey: .createdAt) ?? Date()
        startedAt = try container.decodeIfPresent(Date.self, forKey: .startedAt)
        completedAt = try container.decodeIfPresent(Date.self, forKey: .completedAt)
        transcript = try container.decodeIfPresent([AgentTranscriptEntry].self, forKey: .transcript) ?? []
        report = try container.decodeIfPresent(AgentReport.self, forKey: .report)
        usage = try container.decodeIfPresent(AgentUsage.self, forKey: .usage) ?? AgentUsage()
        messages = try container.decodeIfPresent([AgentMessageRecord].self, forKey: .messages) ?? []
        error = try container.decodeIfPresent(String.self, forKey: .error)
        depth = try container.decodeIfPresent(Int.self, forKey: .depth) ?? 0
        summaryRelayed = try container.decodeIfPresent(Bool.self, forKey: .summaryRelayed) ?? false
        appliedAt = try container.decodeIfPresent(Date.self, forKey: .appliedAt)
        appliedToBranch = try container.decodeIfPresent(String.self, forKey: .appliedToBranch)
        keptIgnoredFiles = try container.decodeIfPresent([String].self, forKey: .keptIgnoredFiles)
        repositoryRoot = try container.decodeIfPresent(String.self, forKey: .repositoryRoot)
        baseCommit = try container.decodeIfPresent(String.self, forKey: .baseCommit)
        schemaVersion = try container.decodeIfPresent(Int.self, forKey: .schemaVersion) ?? 0
    }
}

nonisolated enum AgentRunEvent: Sendable {
    case status(AgentRunStatus, detail: String)
    case assistantDelta(entryId: UUID, text: String, isThinking: Bool)
    case toolStarted(ToolCallRecord)
    case toolFinished(ToolCallRecord)
    case usage(AgentUsage)
    case completed(AgentReport)
}

nonisolated struct AgentToolCall: @unchecked Sendable {
    let id: String
    let name: String
    let arguments: [String: Any]
    let rawArguments: String
    let rawText: String
    /// True when the wire arguments JSON could not be decoded into a JSON
    /// object (e.g. truncated or malformed JSON). Callers must refuse to
    /// execute such a call rather than running it with empty arguments.
    let argumentsMalformed: Bool

    init(
        id: String = UUID().uuidString,
        name: String,
        arguments: [String: Any],
        rawArguments: String = "",
        rawText: String = "",
        argumentsMalformed: Bool = false
    ) {
        self.id = id
        self.name = name
        self.arguments = arguments
        self.rawArguments = rawArguments
        self.rawText = rawText
        self.argumentsMalformed = argumentsMalformed
    }

    var parsedCall: ParsedToolCall {
        ParsedToolCall(
            name: name,
            arguments: arguments,
            rawArguments: rawArguments,
            rawText: rawText.isEmpty ? name : rawText
        )
    }

    var fingerprint: String {
        let encoded: String
        if JSONSerialization.isValidJSONObject(arguments),
           let data = try? JSONSerialization.data(withJSONObject: arguments, options: [.sortedKeys]),
           let text = String(data: data, encoding: .utf8) {
            encoded = text
        } else {
            encoded = arguments.keys.sorted().map { "\($0)=\(arguments[$0] ?? "")" }.joined(separator: "&")
        }
        return "\(name)|\(encoded)"
    }
}

nonisolated struct AgentSampling: Codable, Equatable, Sendable {
    var temperature: Double
    var topP: Double
    var maxTokens: Int

    /// The per-turn reply cap every subagent run uses (the operator's choice:
    /// a larger default than the chat path's, so one step can write a whole
    /// file or a full review section without being cut off). The cloud backend
    /// still clamps it to the model's published output limit and 20% of its
    /// context window (`CloudContextPolicy.replyBudgetResolution`), and the
    /// local engine clamps it to what the KV budget affords (`turnFit`), so
    /// this is the number a model with room actually receives.
    static let defaultMaxTokens = 32_768
    static let `default` = AgentSampling(temperature: 0.2, topP: 0.95, maxTokens: defaultMaxTokens)
}

nonisolated enum AgentBackendMessage: Sendable {
    case user(String)
    /// `rawText` is the model's raw generation for an assistant turn (EOS
    /// excluded) when the backend knows it. Families whose replay is
    /// byte-sensitive (Mistral 5 Nano) rebuild the turn from this instead of
    /// from the trimmed `text`/`thinking` display parts; nil when the content
    /// was folded/rewritten or the backend has no separate raw form.
    case assistant(text: String, thinking: String, calls: [AgentToolCall], rawText: String?)
    case toolResult(callId: String, name: String, content: String, isError: Bool)
}

nonisolated public struct AgentApprovalRequest: Sendable {
    var runId: UUID
    var toolName: String
    var arguments: [String: String]
    var workingDirectory: String?
    var reason: String
    /// True when this card exists because the call could NOT be proved confined
    /// to the run's isolated workspace (or it targets the sandbox's own git
    /// metadata, which can redirect the run's commits into the operator's
    /// repository). Turbo Mode is a switch over ROUTINE writes; an escape from
    /// the configuration presented as safe is not routine, and the approval
    /// center never bypasses a card marked here.
    var containmentEscape: Bool = false
    /// The call's wire arguments, kept beside the display copy above.
    ///
    /// `arguments` is `[String: String]` because that is what the card renders,
    /// and that stringification destroys types: an `images` array becomes a
    /// described array, so a decision made from the display copy cannot see
    /// that `subq_decide` is about to upload bytes. The Turbo verdict reads
    /// this instead.
    var rawArguments: String? = nil
}

nonisolated public enum AgentRunScopeError: LocalizedError {
    case notRunScoped
    case unknownTool(String)
    case forbiddenTool(String)

    public var errorDescription: String? {
        switch self {
        case .notRunScoped:
            return "This harness was not created for a subagent run."
        case .unknownTool(let name):
            return "Tool '\(name)' is not installed."
        case .forbiddenTool(let name):
            return "Tool '\(name)' may never be given to a subagent run."
        }
    }
}
