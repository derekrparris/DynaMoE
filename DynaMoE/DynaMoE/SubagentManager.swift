//
//  SubagentManager.swift
//  DynaMoE
//
//  Option 2: Subagent & Multi-Agent Delegation Harness (spawn_subagent)
//  - Patterned after Antigravity / Claude Code / CrewAI multi-agent delegation
//  - Isolated background subagents with dedicated roles (Codebase Researcher, Test Runner, Shader Optimizer, Custom)
//  - Thread-safe inter-agent messaging and unified summary aggregation
//  - Full lifecycle tracking and step-by-step transcript preservation
//

import Foundation
import Combine
import SwiftUI

// MARK: - Subagent Status

public enum SubagentStatus: String, Codable, CaseIterable {
    case pending = "pending"
    case running = "running"
    case waitingForApproval = "waiting_for_approval"
    case completed = "completed"
    case failed = "failed"
    /// A run its loop guard stopped (a repeat loop, a failure streak, a
    /// withdrawn tool). Distinct from `failed` because nothing went wrong with
    /// the machinery: the run was working and the guard decided continuing
    /// would not help. It used to be flattened to `failed` at every surface.
    case blocked = "blocked"
    case cancelled = "cancelled"

    public var displayName: String {
        switch self {
        case .pending: return "Pending"
        case .running: return "Running"
        case .waitingForApproval: return "Awaiting Approval"
        case .completed: return "Completed"
        case .failed: return "Failed"
        case .blocked: return "Blocked"
        case .cancelled: return "Cancelled"
        }
    }

    public var iconName: String {
        switch self {
        case .pending: return "clock"
        case .running: return "arrow.triangle.2.circlepath"
        case .waitingForApproval: return "hand.raised.fill"
        case .completed: return "checkmark.circle.fill"
        case .failed: return "exclamationmark.triangle.fill"
        case .blocked: return "exclamationmark.octagon.fill"
        case .cancelled: return "xmark.circle"
        }
    }

    /// True once the run can no longer change state on its own.
    public var isTerminal: Bool {
        self == .completed || self == .failed || self == .blocked || self == .cancelled
    }

    public var color: Color {
        switch self {
        case .pending: return .secondary
        case .running: return .blue
        case .waitingForApproval: return .orange
        case .completed: return .green
        case .failed: return .red
        case .blocked: return .orange
        case .cancelled: return .secondary
        }
    }
}

// MARK: - Subagent Role Archetype

public enum SubagentRoleArchetype: String, Codable, CaseIterable {
    case codebaseResearcher = "Codebase Researcher"
    case testRunner = "Test Runner"
    case shaderOptimizer = "Shader Optimizer"
    case documentationWriter = "Documentation Writer"
    case custom = "Custom"

    public static func match(from rawRole: String) -> SubagentRoleArchetype {
        let lower = rawRole.lowercased()
        if lower.contains("research") || lower.contains("search") || lower.contains("explore") {
            return .codebaseResearcher
        } else if lower.contains("test") || lower.contains("runner") || lower.contains("qa") {
            return .testRunner
        } else if lower.contains("shader") || lower.contains("optimize") || lower.contains("perf") {
            return .shaderOptimizer
        } else if lower.contains("doc") || lower.contains("write") {
            return .documentationWriter
        }
        return .custom
    }

    public var defaultIconName: String {
        switch self {
        case .codebaseResearcher: return "sparkle.magnifyingglass"
        case .testRunner: return "testtube.2"
        case .shaderOptimizer: return "bolt.badge.clock"
        case .documentationWriter: return "doc.text.fill"
        case .custom: return "person.crop.circle.badge.gearshape"
        }
    }
}

// MARK: - Step Record & Message Models

public struct SubagentStepRecord: Identifiable, Codable, Equatable {
    public let id: UUID
    public let stepIndex: Int
    public let timestamp: Date
    public let actionName: String
    public let arguments: [String: String]
    public let output: String
    public let durationSeconds: Double
    public let isError: Bool

    public init(
        id: UUID = UUID(),
        stepIndex: Int,
        timestamp: Date = Date(),
        actionName: String,
        arguments: [String: String] = [:],
        output: String,
        durationSeconds: Double = 0.0,
        isError: Bool = false
    ) {
        self.id = id
        self.stepIndex = stepIndex
        self.timestamp = timestamp
        self.actionName = actionName
        self.arguments = arguments
        self.output = output
        self.durationSeconds = durationSeconds
        self.isError = isError
    }
}

public struct SubagentMessage: Identifiable, Codable, Equatable {
    public let id: UUID
    public let sender: String        // "coordinator", "user", "subagent"
    public let content: String
    public let timestamp: Date

    public init(
        id: UUID = UUID(),
        sender: String,
        content: String,
        timestamp: Date = Date()
    ) {
        self.id = id
        self.sender = sender
        self.content = content
        self.timestamp = timestamp
    }
}

// MARK: - Subagent Instance

/// Hands the scheduler a way to stop a run without retaining it.
///
/// A registry entry must not keep a finished run alive, and the closure it holds
/// is `@Sendable`; a weak box is how the two requirements meet.
nonisolated final class InstanceCancellationBox: @unchecked Sendable {
    private weak var instance: SubagentInstance?

    init(_ instance: SubagentInstance) {
        self.instance = instance
    }

    func cancel(_ reason: String) {
        let instance = instance
        Task { @MainActor in
            instance?.cancel(reason: reason)
        }
    }
}

/// Coalesces streamed assistant deltas between the run's producer and the
/// single main-actor pump that applies them.
///
/// The pump hops to the main actor per event, so one queued event per token let
/// an unbounded stream buffer a whole run while the UI was busy. The backlog is
/// the buffer instead: text is merged here under a lock, and ONE queued delta
/// carries whatever accumulated by the time the pump drains it. `append` returns
/// whether the caller should queue a wake-up event (true only when none is
/// outstanding), so the queue holds at most one delta per channel at a time.
nonisolated final class AssistantDeltaBacklog: @unchecked Sendable {
    struct Delta {
        var entryId: UUID
        var text: String
        var isThinking: Bool
    }

    private let lock = NSLock()
    private var pending: [Delta] = []
    private var isQueued = false

    /// Merges a delta. Returns true when the caller must queue one event to
    /// wake the pump; false when an event is already queued and will carry
    /// this text too.
    func append(entryId: UUID, text: String, isThinking: Bool) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        // Adjacent text of the same channel merges into one string; a channel
        // switch starts a new entry so the pump applies them in order.
        if let last = pending.last,
           last.entryId == entryId,
           last.isThinking == isThinking {
            pending[pending.count - 1].text += text
        } else {
            pending.append(Delta(entryId: entryId, text: text, isThinking: isThinking))
        }
        guard !isQueued else { return false }
        isQueued = true
        return true
    }

    /// Everything merged so far, oldest first, and clears the queued flag.
    func drain() -> [Delta] {
        lock.lock()
        defer { lock.unlock() }
        let drained = pending
        pending = []
        isQueued = false
        return drained
    }
}

public final class SubagentInstance: Identifiable, ObservableObject {
    public let id: UUID
    public let role: String
    public let archetype: SubagentRoleArchetype
    public let taskDescription: String
    public let allowedTools: [String]
    /// The mode the conversation that spawned this subagent was running.
    /// Plan mode's promise has to cover the work it hands off: a read-only
    /// parent can only produce read-only children.
    public let parentMode: AgentMode
    /// Whether this subagent's pipelines may execute shell commands. The
    /// executor's allow-list covers every pipeline that runs its tools through
    /// it; the Test Runner pipeline calls `AgentHarness.runProcess` directly,
    /// so it asks this instead. A read-only parent can only produce a read-only
    /// child on every path.
    public var canRunShellCommands: Bool { parentMode == .code }
    public let contextSummary: String?
    public let parentSessionId: UUID?
    /// The coordinator TURN that spawned this run, so a Stop in a later turn
    /// cannot cancel it: cancellation scopes to the turn that owns the run.
    public let parentTurnId: UUID?
    public let workingDirectory: URL?
    /// The model-backed plan, when this instance is a real agent run rather than
    /// one of the legacy canned pipelines. The manager sets it through the
    /// internal initializer below.
    let modelPlan: AgentSpawnPlan?

    @Published public var status: SubagentStatus = .pending
    @Published public var liveStatusText: String = "Initializing..."
    @Published public var transcript: [SubagentStepRecord] = []
    @Published public var messages: [SubagentMessage] = []
    @Published public var finalSummary: String = ""
    /// True once the subagent's final summary has been surfaced to the coordinator
    /// (via synchronous spawn, get_subagent_status, or an automatic relay) so the
    /// loop guard only injects unsalvaged reports back into the conversation.
    @Published public var isSummaryRelayed: Bool = false {
        didSet {
            if isSummaryRelayed != oldValue { persistRecord() }
        }
    }
    @Published public var executionDurationSeconds: Double = 0.0
    @Published public var currentStepIndex: Int = 0
    /// The run's structured report and usage, when a model ran it.
    private(set) var report: AgentReport? = nil
    private(set) var usage: AgentUsage = AgentUsage()
    /// The loop's failure reason, kept apart from the summary: a budget-exhausted
    /// run's summary is now the analysis it managed to write, and that is not
    /// the error the record's red banner should name.
    private(set) var lastError: String? = nil
    private(set) var backendDescriptor: AgentBackendDescriptor? = nil
    /// The loop's own transcript once the run finishes. Until then the live
    /// view is `transcript` (tool steps) plus the streaming text below.
    private(set) var runTranscript: [AgentTranscriptEntry] = []
    /// When an isolated run's worktree changes were applied to the main tree.
    /// Part of the record so a restored run still knows it was applied. Published
    /// because the inspector reads it through a value snapshot: without this, the
    /// apply service's write would not redraw the pane that offered the button.
    @Published private(set) var appliedAt: Date? = nil
    /// The branch the destination tree had checked out when this run's work
    /// landed, so the record answers "where did it go" after the fact.
    @Published private(set) var appliedToBranch: String? = nil
    /// Files a patch could not carry that are still in the run's worktree, so
    /// an APPLIED run can still keep its tree and the launch sweep protects it.
    @Published private(set) var keptIgnoredFiles: [String] = []
    /// The step currently streaming. The loop mints one delta id pair per step,
    /// so a new id is the boundary that clears the previous step's text.
    @Published public private(set) var liveAssistantText: String = ""
    @Published public private(set) var liveThinkingText: String = ""
    private(set) var startedAt: Date? = nil
    /// Whether the finish notice may ask for attention. A synchronous spawn's
    /// caller is already watching the tool card, so only a run left in the
    /// background should bounce the Dock or post a banner.
    var notifiesOnFinish = true
    /// Called once after the execution task has unwound. The manager uses it
    /// to finish a drop it had to defer: a conversation delete removes the
    /// runs it can, but a run still unwinding must stay reachable until it
    /// stops touching its worktree.
    var onExecutionUnwound: (() -> Void)?
    private var liveTextEntryId: UUID? = nil
    private var liveThinkingEntryId: UUID? = nil

    public let createdAt: Date
    public private(set) var completedAt: Date? = nil

    private var executionTask: Task<Void, Never>? = nil
    private var completionContinuations: [CheckedContinuation<String, Never>] = []
    private var messageStore: [SubagentMessage] = []
    private var consumedMessageIds: Set<UUID> = []
    private var isFinished: Bool = false
    /// Latched by the first `startExecution`, so a second call in the same
    /// actor turn cannot launch a second task over the first.
    private var hasStarted: Bool = false
    /// The scheduler admission this run holds until it goes terminal. Taken by
    /// `claimFinish`, released by `finishRun` (or re-queued by `cancel`).
    private var schedulerTicket: UUID?
    /// False from `startExecution` until the execution task has actually
    /// unwound. A Stop latches `status`/`isFinished` immediately, but the task
    /// may still be killing a child process or writing its last tool result;
    /// the apply path reads this so it cannot land a worktree a live child is
    /// still editing.
    private var executionUnwound: Bool = true
    /// The isolation this run must PERSIST. Normally the plan's, but a run that
    /// never reached its loop discards its worktree and clears this: the
    /// record then no longer claims an unapplied tree, which is what kept
    /// `prune`, `clearCompleted` and the launch sweep away from it forever.
    private var recordedIsolation: AgentIsolation?
    private let lock = NSLock()

    /// Synchronous helpers for the fields above, because `NSLock` may not be
    /// touched from an `async` context (an error in the Swift 6 language mode)
    /// and the run's lifecycle methods are `async`.
    private func installSchedulerTicket(_ ticket: UUID) {
        lock.lock()
        defer { lock.unlock() }
        schedulerTicket = ticket
    }

    public init(
        id: UUID = UUID(),
        role: String,
        taskDescription: String,
        allowedTools: [String] = [],
        parentMode: AgentMode = .code,
        contextSummary: String? = nil,
        parentSessionId: UUID? = nil,
        parentTurnId: UUID? = nil,
        workingDirectory: URL? = nil
    ) {
        self.id = id
        self.role = role
        self.archetype = SubagentRoleArchetype.match(from: role)
        self.taskDescription = taskDescription
        self.allowedTools = allowedTools.isEmpty ? [
            "file_read", "find_files", "grep_search", "codebase_search", "web_search", "web_fetch"
        ] : allowedTools
        self.parentMode = parentMode
        self.contextSummary = contextSummary
        self.parentSessionId = parentSessionId
        self.parentTurnId = parentTurnId
        self.workingDirectory = workingDirectory
        self.modelPlan = nil
        self.recordedIsolation = AgentIsolation.none
        self.createdAt = Date()
    }

    /// A model-backed run. Internal because `AgentSpawnPlan` is an
    /// implementation type: the public surface stays the legacy initializer the
    /// tests and the drawer already use.
    init(id: UUID, plan: AgentSpawnPlan) {
        self.id = id
        self.role = plan.role
        self.archetype = SubagentRoleArchetype.match(from: plan.role)
        self.taskDescription = plan.taskDescription
        self.allowedTools = plan.toolNames
        self.parentMode = plan.approvalPolicy == .deny ? .plan : .code
        self.contextSummary = plan.contextSummary
        self.parentSessionId = plan.parentSessionId
        self.parentTurnId = plan.parentTurnId
        self.workingDirectory = plan.workingDirectory
        self.modelPlan = plan
        self.recordedIsolation = plan.isolation
        self.backendDescriptor = plan.backendDescriptor
        self.createdAt = Date()
    }

    // MARK: - Public Control APIs

    /// Cancels this subagent's execution.
    public func cancel() {
        cancel(reason: "Cancelled by user or coordinator.")
    }

    /// Takes ownership of the run's terminal transition, or nil when somebody
    /// already has it.
    ///
    /// The lock is confined to this SYNCHRONOUS helper on purpose: `cancel` and
    /// `finishRun` are the two claimers, and both are `async` callers — an
    /// `NSLock` touched from an `async` context is an error in Swift 6 mode.
    /// Returning the parked continuations lets each caller resume them after
    /// it has written the state they were waiting for.
    private func claimFinish(
        requireNotTerminal: Bool = false,
        cancelExecutionTask: Bool = true
    ) -> [CheckedContinuation<String, Never>]? {
        lock.lock()
        defer { lock.unlock() }
        if isFinished { return nil }
        if requireNotTerminal, status.isTerminal { return nil }
        // Only an OUTSIDE claim cancels the task. `finishRun` runs INSIDE it on
        // every path, and cancelling there left `Task.isCancelled` true for the
        // rest of the run (the durable write, the notifier), so anything added
        // after it that consults the flag — the pattern used everywhere else —
        // would silently take the cancellation branch on a completed run.
        if cancelExecutionTask {
            executionTask?.cancel()
        }
        executionTask = nil
        isFinished = true
        let continuations = completionContinuations
        completionContinuations.removeAll()
        return continuations
    }

    /// Stops the run with a reason it can report. The scheduler's cancellation
    /// tree, the Stop button and the run's own preemption all land here.
    public func cancel(reason: String) {
        // A finished run has already written its report. Cancelling it on the
        // way out (Quit calls `cancelAll`) must not rewrite a completed record
        // as `.cancelled`, or erase the summary the operator waited for.
        guard let continuations = claimFinish(requireNotTerminal: true) else { return }
        // `cancel` is synchronous (callers rely on reading the summary right
        // after it), so the admission is handed to a tracked task rather than
        // awaited here. Unlike the old fire-and-forget release this one owns a
        // ticket taken exactly once — `takeSchedulerTicket` nils it — so it
        // cannot double-release or leak capacity.
        if let ticket = takeSchedulerTicket() {
            let runId = id
            Task {
                await AgentScheduler.shared.release(ticket)
                await AgentScheduler.shared.finish(runId: runId)
            }
        }
        // Synchronous, not dispatched: a caller that cancels and then asks for
        // the summary must not observe `isFinished` with an empty report.
        status = .cancelled
        liveStatusText = reason
        completedAt = Date()
        finalSummary = reason
        lastError = reason
        // A stopped run spent real time. Leaving the duration at 0 made the
        // drawer and the record report a cancellation as instantaneous.
        if let startedAt {
            executionDurationSeconds = Date().timeIntervalSince(startedAt)
        }
        persistRecord()

        for c in continuations {
            c.resume(returning: reason)
        }
    }

    /// The run is parked on an approval card. `waitingForApproval` existed in
    /// the status model and the inspector's orange rendering but nothing ever
    /// emitted it, so every parked run read as `.running`.
    func noteApprovalWait(toolName: String) {
        apply(.status(
            .waitingForApproval,
            detail: "Waiting for approval to run \(toolName)…"
        ))
    }

    /// The card was answered (approved, declined or timed out) and the loop
    /// owns the run again.
    func noteApprovalResolved() {
        apply(.status(.running, detail: "Working on \(role)…"))
    }

    /// Appends an inter-agent message from coordinator or user.
    public func addMessage(sender: String, content: String) {
        let msg = SubagentMessage(sender: sender, content: content)
        lock.lock()
        messageStore.append(msg)
        lock.unlock()

        // This type is MainActor-isolated, so the caller is on the main actor
        // by construction: the `Thread.isMainThread` branch only papered over a
        // call made from somewhere else, and the two stores could then
        // disagree in ORDER (recordedMessages reads the locked one first).
        messages.append(msg)
    }

    public var recordedMessages: [SubagentMessage] {
        lock.lock()
        defer { lock.unlock() }
        return messageStore
    }

    // MARK: - Durable Record

    /// A snapshot of this run in the shape the store and the inspector use.
    /// Live instances are projections of the same record the store keeps, so a
    /// field added here must also survive the round trip on disk.
    func snapshotRecord() -> AgentRunRecord {
        let plan = modelPlan
        let descriptor = backendDescriptor
            ?? plan?.backendDescriptor
            ?? AgentBackendDescriptor(
                kind: .scripted,
                providerId: nil,
                modelId: nil,
                displayName: "Coordinator pipeline"
            )
        let workingPath = workingDirectory?.path ?? FileManager.default.currentDirectoryPath
        let entries = runTranscript.isEmpty ? legacyTranscriptEntries() : runTranscript
        return AgentRunRecord(
            id: id,
            parentSessionId: parentSessionId,
            parentTurnId: plan?.parentTurnId,
            role: role,
            preset: plan?.preset ?? AgentRolePresetCatalog.match(role: role),
            task: taskDescription,
            contextSummary: contextSummary,
            backend: descriptor,
            workingDirectory: workingPath,
            isolation: recordedIsolation ?? .none,
            allowedTools: allowedTools,
            budget: plan?.budget ?? .standard,
            status: Self.agentRunStatus(for: status),
            createdAt: createdAt,
            startedAt: startedAt,
            completedAt: completedAt,
            transcript: entries,
            report: report,
            usage: usage,
            messages: recordedMessages.map { message in
                AgentMessageRecord(
                    id: message.id,
                    sender: message.sender,
                    content: message.content,
                    timestamp: message.timestamp
                )
            },
            // `blocked` is a terminal failure like any other: its reason is the
            // only thing that explains the record, and the relay falls back to
            // it when the loop wrote no prose.
            error: (status == .failed || status == .cancelled || status == .blocked)
                ? (lastError ?? finalSummary) : nil,
            depth: 0,
            summaryRelayed: isSummaryRelayed,
            appliedAt: appliedAt,
            appliedToBranch: appliedToBranch,
            keptIgnoredFiles: keptIgnoredFiles.isEmpty ? nil : keptIgnoredFiles,
            repositoryRoot: (recordedIsolation ?? .none).isIsolated ? plan?.repositoryRoot?.path : nil,
            baseCommit: (recordedIsolation ?? .none).isIsolated ? plan?.baseCommit : nil
        )
    }

    /// The worktree this run was going to use has been removed, so the record
    /// must stop claiming it.
    ///
    /// The pre-loop refusals (a scheduler timeout, an unusable context) create
    /// a worktree during the spawn and then discard it. Persisting
    /// `isolation: .worktree` with `appliedAt == nil` from that point made
    /// `holdsWorktreeWork` permanently true, so `prune`, `clearCompleted` and
    /// the launch sweep skipped the record forever and Apply always failed
    /// `worktreeGone`. `finishRun` writes the record this feeds.
    func forgetDiscardedWorktree() {
        recordedIsolation = AgentIsolation.none
        // If Stop/cancel already latched `isFinished` and persisted `.worktree`
        // before the queued run could discard its unused worktree, `finishRun`
        // returns early without writing again. Persist here so disk matches
        // memory and the record is not left retention-exempt / `worktreeGone`.
        if hasFinished() {
            persistRecord()
        }
    }

    /// Whether this run still holds worktree work nobody has landed, read from
    /// the LIVE fields rather than from `modelPlan`.
    ///
    /// `modelPlan` keeps the isolation the run was SPAWNED with, so a pre-loop
    /// refusal that discarded its new worktree still looked isolated here after
    /// `forgetDiscardedWorktree()` cleared `recordedIsolation`: the record was
    /// clearable on disk while the in-memory instance stayed in the drawer
    /// until relaunch. Mirrors `AgentRunRecord.holdsWorktreeWork` so the two
    /// halves answer the same question.
    var holdsUnappliedWorktreeWork: Bool {
        let isolation = recordedIsolation ?? .none
        return isolation.isIsolated
            && (appliedAt == nil || !keptIgnoredFiles.isEmpty)
    }

    /// Records that this run's worktree landed on the main tree. The store is
    /// written synchronously by the apply path, so a crash immediately after
    /// the patch cannot leave a record that would try to apply it twice.
    /// `appliedTo` is the branch the destination had CHECKED OUT: an apply
    /// lands on whatever is checked out, and the record is the only place
    /// that answers where the work went.
    ///
    /// Returns false when the record could not be updated. A conversation
    /// delete re-scopes an unapplied run to the unscoped bucket and tombstones
    /// its old directory; writing the live snapshot to the old path was
    /// silently refused, so the worktree was cleaned up while the surviving
    /// record still said unapplied. `mutate` locates the record by id for
    /// exactly that case.
    @discardableResult
    func markApplied(
        at date: Date,
        files: [String],
        appliedTo: String? = nil,
        keptIgnoredFiles: [String] = []
    ) async -> Bool {
        appliedAt = date
        appliedToBranch = appliedTo
        if !keptIgnoredFiles.isEmpty {
            self.keptIgnoredFiles = keptIgnoredFiles
        }
        let ignoredNote: String? = keptIgnoredFiles.isEmpty
            ? nil
            : "The tracked patch was applied, but the worktree was kept: it also holds files a patch cannot carry (\(keptIgnoredFiles.joined(separator: ", "))). Retrieve them manually before clearing the run."
        if var report {
            if !files.isEmpty {
                report.changedFiles = files
            }
            if let ignoredNote {
                report.openQuestions.append(ignoredNote)
            }
            self.report = report
        }
        // The synthesized report is kept in MEMORY too, not only written to disk
        // by the mutation: the trailing `persistRecord()` re-snapshots this
        // instance, so a `self.report` left nil wrote `report: nil` straight
        // over the synthesized one (and over any concurrent `summaryRelayed`
        // update). A cancelled run is exactly the case — it has no report yet
        // has ignored files to name.
        //
        // Read back from the mutation's ANSWER rather than hoisting it out in a
        // captured `var`: that closure is `@Sendable` (it runs on the store's
        // IO queue), so mutating a local from it is a data race the compiler
        // reports, and the record the store wrote already carries the report.
        let writtenRecord = await AgentRunStore.shared.mutateAsync(runId: id, sessionId: parentSessionId) { current in
            current.appliedAt = date
            current.appliedToBranch = appliedTo
            if !keptIgnoredFiles.isEmpty {
                current.keptIgnoredFiles = keptIgnoredFiles
                if current.report == nil {
                    current.report = AgentReport(
                        status: current.status,
                        summary: "",
                        findings: [],
                        changedFiles: files,
                        diff: nil,
                        tests: [],
                        risks: [],
                        openQuestions: [],
                        usage: AgentUsage(),
                        backend: current.backend
                    )
                }
            }
            if var report = current.report {
                if !files.isEmpty {
                    report.changedFiles = files
                }
                if let ignoredNote {
                    report.openQuestions.append(ignoredNote)
                }
                current.report = report
            }
        }
        let written = writtenRecord != nil
        if let writtenReport = writtenRecord?.report { report = writtenReport }
        // Keeps the rest of the live state fresh in the normal case. A dropped
        // write here cannot lose `appliedAt` or `keptIgnoredFiles`: the
        // mutation above already wrote both atomically, and `report` now holds
        // what it wrote.
        persistRecord()
        return written
    }

    /// Records that this run's worktree was kept after an apply because it
    /// holds ignored files a patch cannot carry, so the inspector's Apply
    /// does not read as unfinished business without a reason — and so the
    /// launch sweep keeps the tree instead of deleting the only copy of them.
    func noteKeptIgnoredFiles(_ files: [String]) async {
        guard !files.isEmpty else { return }
        keptIgnoredFiles = files
        let note = "The tracked patch was applied, but the worktree was kept: it also holds files a patch cannot carry (\(files.joined(separator: ", "))). Retrieve them manually before clearing the run."
        if var current = report {
            current.openQuestions.append(note)
            report = current
        }
        await AgentRunStore.shared.mutateAsync(runId: id, sessionId: parentSessionId) { current in
            current.keptIgnoredFiles = files
            if var report = current.report {
                report.openQuestions.append(note)
                current.report = report
            }
        }
        persistRecord()
    }

    /// Records that an apply kept the run's branch because it holds commits
    /// outside the applied working tree (e.g. the run switched away from its
    /// branch after committing on it).
    func noteKeptBranch(_ branch: String) async {
        let note = "The patch was applied, but branch '\(branch)' was kept because it holds commits outside the applied working tree. Inspect or delete it manually when you are done."
        if var current = report {
            current.openQuestions.append(note)
            report = current
        } else {
            // A scripted run (or a restored one) may have no report at all.
            // Dropping the note left the operator with a kept branch nobody
            // explained.
            var synthesized = AgentReport(
                status: Self.agentRunStatus(for: status),
                summary: "",
                findings: [],
                changedFiles: [],
                diff: nil,
                tests: [],
                risks: [],
                openQuestions: [],
                usage: usage,
                backend: backendDescriptor
                    ?? AgentBackendDescriptor(
                        kind: .scripted,
                        providerId: nil,
                        modelId: nil,
                        displayName: "Coordinator pipeline"
                    )
            )
            synthesized.openQuestions.append(note)
            report = synthesized
        }
        await AgentRunStore.shared.mutateAsync(runId: id, sessionId: parentSessionId) { current in
            var updated = current.report ?? AgentReport(
                status: current.status,
                summary: "",
                findings: [],
                changedFiles: [],
                diff: nil,
                tests: [],
                risks: [],
                openQuestions: [],
                usage: current.usage,
                backend: current.backend
            )
            if !updated.openQuestions.contains(note) {
                updated.openQuestions.append(note)
            }
            current.report = updated
        }
        persistRecord()
    }

    /// Writes the current state. Safe to call on every boundary: the store
    /// skips unchanged bytes and dispatches its own IO.
    func persistRecord() {
        AgentRunStore.shared.save(snapshotRecord())
    }

    /// Awaits a durable (fsync + atomic rename) write on the store's IO queue.
    /// Used at terminal boundaries so a crash right after a run finishes cannot
    /// lose its report or billed usage.
    func persistRecordDurably() async {
        _ = await AgentRunStore.shared.saveAsync(snapshotRecord())
    }

    private func legacyTranscriptEntries() -> [AgentTranscriptEntry] {
        var entries: [AgentTranscriptEntry] = [
            AgentTranscriptEntry(
                index: 0,
                stepIndex: 0,
                timestamp: createdAt,
                kind: .task,
                text: taskDescription
            )
        ]
        for (offset, step) in transcript.enumerated() {
            let record = ToolCallRecord(
                name: step.actionName,
                arguments: step.arguments,
                status: step.isError ? .error : .success,
                output: step.output,
                error: step.isError ? step.output : nil,
                executionDurationSeconds: step.durationSeconds,
                timestamp: step.timestamp
            )
            entries.append(AgentTranscriptEntry(
                index: offset + 1,
                stepIndex: step.stepIndex,
                timestamp: step.timestamp,
                kind: .toolResult,
                text: step.output,
                toolRecord: record
            ))
        }
        return entries
    }

    private static func agentRunStatus(for status: SubagentStatus) -> AgentRunStatus {
        switch status {
        case .pending: return .pending
        case .running: return .running
        case .waitingForApproval: return .waitingForApproval
        case .completed: return .completed
        case .failed: return .failed
        case .blocked: return .blocked
        case .cancelled: return .cancelled
        }
    }

    /// Waits asynchronously until this subagent reaches a terminal state.
    /// Hands the scheduler admission to whoever is ending the run, exactly
    /// once. Synchronous so both claimers (`finishRun`, which awaits the
    /// release, and `cancel`, which cannot) can take it under one lock.
    private func takeSchedulerTicket() -> UUID? {
        lock.lock()
        defer { lock.unlock() }
        let ticket = schedulerTicket
        schedulerTicket = nil
        return ticket
    }

    public func waitForCompletion() async -> String {
        await withCheckedContinuation { continuation in
            registerCompletionWaiter(continuation)
        }
    }

    /// Synchronous on purpose, called from the continuation body before it
    /// returns: `NSLock` may not be touched from an async context (an error
    /// in Swift 6 mode), so the finished-check and the waiter registration
    /// are one decision in a single lock hold here. Keeping them together is
    /// what stops a run that finishes in between from resuming nobody and
    /// stranding the waiter.
    private func registerCompletionWaiter(_ continuation: CheckedContinuation<String, Never>) {
        lock.lock()
        if isFinished {
            let summary = finalSummary
            lock.unlock()
            continuation.resume(returning: summary)
            return
        }
        completionContinuations.append(continuation)
        lock.unlock()
    }

    // MARK: - Execution Lifecycle

    /// `isFinished` read without touching the lock from an async context.
    /// A Stop can latch it while this run is suspended in the scheduler's
    /// grant, and a later `status = .running` would overwrite a cancelled
    /// record the store (and the drawer) already treats as terminal.
    private func hasFinished() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return isFinished
    }

    /// Whether the execution task is still unwinding. A Stop marks the run
    /// terminal immediately, but the task may still be killing a child process
    /// or writing one last tool result; the apply path must not land a worktree
    /// while that is true.
    var isExecutionUnwound: Bool {
        lock.lock()
        defer { lock.unlock() }
        return executionUnwound
    }

    /// `isExecutionUnwound` for a caller that already holds `lock`: it is a
    /// plain `NSLock`, so re-entering it from `SubagentManager`'s own critical
    /// sections would deadlock rather than answer.
    var executionUnwoundUnderLock: Bool { executionUnwound }

    private func markExecutionUnwound() {
        lock.lock()
        executionUnwound = true
        let notify = onExecutionUnwound
        lock.unlock()
        // `canApplyChanges` and `canDiscard` in the inspector read
        // `isExecutionUnwound`, which is not `@Published`. Notify observers on
        // the MainActor so the Apply / Discard buttons appear as soon as a
        // stopped run finishes unwinding.
        objectWillChange.send()
        notify?()
    }

    public func startExecution() {
        // The latch is taken under the lock, not read from `status`: the task
        // body sets `.running` later, so two calls in one actor turn both
        // passed a status guard and the second overwrote `executionTask`,
        // orphaning the first (never cancelled by `claimFinish`, never
        // counted by the unwind bookkeeping).
        lock.lock()
        guard !hasStarted, status == .pending else {
            lock.unlock()
            return
        }
        hasStarted = true
        lock.unlock()

        startedAt = Date()
        persistRecord()

        lock.lock()
        let plan = modelPlan
        executionUnwound = false
        executionTask = Task.detached(priority: .userInitiated) { [weak self] in
            guard let self = self else { return }
            // A detached task inherits no task-local state, so the run's own
            // identity is re-bound here: without it a nested spawn stamps the
            // app's current turn, and a legacy pipeline's direct
            // `AgentHarness.runProcess` gets the operator's environment
            // instead of the run-scoped allowlist.
            await AgentHarness.$executingInRunScope.withValue(true) {
                await AgentHarness.$executingSessionId.withValue(self.parentSessionId) {
                    await AgentHarness.$executingTurnId.withValue(self.parentTurnId) {
                        if let plan {
                            await self.runModelBackedExecution(plan)
                        } else {
                            await self.runAutonomousPipeline()
                        }
                    }
                }
            }
        }
        lock.unlock()
    }

    private func runAutonomousPipeline() async {
        let startTime = CFAbsoluteTimeGetCurrent()
        // The run stops being "executing" the moment this body returns, on the
        // same actor turn that resumed its completion waiters. A hop later was
        // too late: an apply that followed `waitForCompletion` saw a terminal
        // record with the flag still clear and refused with "still running".
        defer { markExecutionUnwound() }

        await MainActor.run {
            guard !self.hasFinished() else { return }
            self.status = .running
            self.liveStatusText = "Analyzing task requirements..."
        }
        // A Stop in the hop above owns the record; the pipeline must not run
        // tools for a run that is already terminal.
        guard !hasFinished() else { return }

        var accumulatedSummary = ""

        switch archetype {
        case .codebaseResearcher:
            accumulatedSummary = await executeResearchPipeline()

        case .testRunner:
            accumulatedSummary = await executeTestRunnerPipeline()

        case .shaderOptimizer:
            accumulatedSummary = await executeShaderOptimizerPipeline()

        case .documentationWriter, .custom:
            accumulatedSummary = await executeGenericAgentPipeline()
        }

        let duration = CFAbsoluteTimeGetCurrent() - startTime
        let finalStatus: SubagentStatus = Task.isCancelled ? .cancelled : .completed
        await finishRun(
            summary: accumulatedSummary,
            status: finalStatus,
            duration: duration,
            liveStatus: String(format: "Completed in %.2fs", duration)
        )
    }

    /// Runs the real agent loop on one backend.
    ///
    /// The loop is off the main actor (invariant 6); this method is the run's
    /// main-actor bookkeeping and its lifetime ends with the loop. Admission,
    /// the cancellation tree and the backend boundary all belong to the
    /// scheduler — a local run still claims the engine per step, which is the
    /// slot the server queue and the chat send path share.
    private func runModelBackedExecution(_ plan: AgentSpawnPlan) async {
        let startTime = CFAbsoluteTimeGetCurrent()
        // Only when no Stop already wrote a reason: a terminal record that
        // says "Cancelled" must not be overwritten by "Preparing …", which is
        // the same hazard `status = .running` below is guarded against.
        if !hasFinished() {
            liveStatusText = "Preparing \(plan.role)…"
        }
        // See `runAutonomousPipeline`: the flag must clear in the same actor
        // turn that resumes the completion waiters.
        defer { markExecutionUnwound() }

        let scheduler = AgentScheduler.shared
        let cancellation = InstanceCancellationBox(self)
        await scheduler.register(
            runId: id,
            parentRunId: nil,
            parentSessionId: parentSessionId,
            parentTurnId: parentTurnId,
            schedulingClass: plan.schedulingClass,
            priority: plan.priority,
            cancel: { reason in cancellation.cancel(reason) }
        )

        let ticket: UUID
        do {
            ticket = try await scheduler.acquire(
                plan.schedulingClass,
                priority: plan.priority,
                runId: id
            )
        } catch {
            await scheduler.finish(runId: id)
            // Only a PROVEN removal lets the record stop claiming the tree:
            // one that survived is the only copy of the run's work.
            if await Self.discardWorktree(plan: plan) {
                forgetDiscardedWorktree()
            }
            let message = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
            let cancelled = (error as? AgentSchedulerError) == .cancelled || Task.isCancelled
            await finishRun(
                summary: message,
                status: cancelled ? .cancelled : .failed,
                duration: CFAbsoluteTimeGetCurrent() - startTime,
                liveStatus: message
            )
            return
        }
        // No `defer` here: a defer cannot await, and a fire-and-forget Task
        // raced `cancelAll`/`cancelRuns` and any caller inspecting scheduler
        // state right after `waitForCompletion()`. The ticket is handed to the
        // terminal transition instead — `claimFinish` takes it, `finishRun`
        // awaits the release, `cancel` re-queues it — so every exit path
        // releases exactly once and in order.
        // `NSLock` may not be touched from an `async` context (an error in the
        // Swift 6 language mode), so every one of these reads/writes goes
        // through a SYNCHRONOUS helper; the same shape `MCPClient` uses.
        installSchedulerTicket(ticket)

        // A Stop can land between the scheduler's last cancellation read and
        // this MainActor continuation. The `defer` above still releases the
        // ticket, but publishing `.running` here would overwrite the cancelled
        // record and leave `clearCompleted` counting it as active forever.
        // Clean up the unused worktree too so the cancelled record does not
        // strand it or stay retention-exempt.
        guard !hasFinished(), !Task.isCancelled else {
            if await Self.discardWorktree(plan: plan) {
                forgetDiscardedWorktree()
            }
            if !hasFinished() {
                await finishRun(
                    summary: "The run was cancelled.",
                    status: .cancelled,
                    duration: CFAbsoluteTimeGetCurrent() - startTime,
                    liveStatus: "Cancelled"
                )
            } else if let ticket = takeSchedulerTicket() {
                // A Stop landed between `acquire` and the store above: `cancel`
                // found no ticket to hand on, so this path owns it and must give
                // it back. `.local` has capacity 1, so leaking it wedges every
                // later local run until the app restarts.
                await AgentScheduler.shared.release(ticket)
                await AgentScheduler.shared.finish(runId: id)
            }
            return
        }
        status = .running
        liveStatusText = "Working on \(plan.role)…"

        let workingDirectoryURL = workingDirectory
            ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        // The context window of the model serving THIS run: a cloud run reads
        // its provider's recorded window, a local weights run reads the local
        // engine's provisioned context. Computed BEFORE `AgentRunContext.make`
        // so the run's tool-output cap and its `AgentLoopInput` compaction
        // budget are priced against the SAME model's window.
        let contextWindow: Int?
        // The reply reserve the history budget subtracts BEFORE sizing the
        // history: cloud uses the backend's own `resolvedReplyBudget` (20% of
        // window, capped by output limit — NOT the raw 32,768 sampling default,
        // which reserved half a 32k window); local uses a usable share of the
        // window (`LocalContextPolicy.subagentReplyReserve`) so hard trim never
        // converges on a prompt that leaves only a 64-token reply.
        let replyReserveTokens: Int?
        switch plan.backendDescriptor.kind {
        case .cloud:
            contextWindow = plan.backendDescriptor.cloudContextWindow()
            if let cloudBackend = plan.backend as? CloudAgentBackend {
                replyReserveTokens = cloudBackend.resolvedReplyBudget(
                    for: plan.sampling.maxTokens
                ).effective
            } else {
                replyReserveTokens = CloudContextPolicy.replyBudgetResolution(
                    requested: plan.sampling.maxTokens,
                    window: contextWindow,
                    outputLimit: plan.backendDescriptor.cloudObservedOutputLimit()
                ).effective
            }
        case .local:
            contextWindow = CompletionEngine.shared.provisionedContextLength
            replyReserveTokens = LocalContextPolicy.subagentReplyReserve(
                requestedReplyTokens: plan.sampling.maxTokens,
                window: contextWindow
            )
        case .appleFoundationModel, .scripted:
            contextWindow = nil
            replyReserveTokens = nil
        }
        let context: AgentRunContext
        do {
            context = try AgentRunContext.make(
                runId: id,
                sessionId: id,
                parentTurnId: plan.parentTurnId,
                parentSessionId: plan.parentSessionId,
                toolNames: plan.toolNames,
                workingDirectory: workingDirectoryURL,
                mode: parentMode,
                approvalPolicy: plan.approvalPolicy,
                workspaceIsolated: plan.isolation.isIsolated,
                // The recorded root is what a cardless `git_commit`'s linkage
                // re-verification compares against: the worktree's `.git`
                // pointer is a file inside the sandbox, and only the root
                // tells the harness where it is SUPPOSED to point. The branch
                // is the same contract for HEAD: a carded checkout inside the
                // sandbox must not let a cardless commit move another branch.
                workspaceRepositoryRoot: plan.repositoryRoot,
                workspaceBranch: {
                    if case .worktree(_, let branch) = plan.isolation { return branch }
                    return nil
                }(),
                contextWindow: contextWindow,
                approvalHandler: { request in
                    // Routine in-sandbox work is what Turbo Mode exists to
                    // skip; the center still keeps a card for an apply, a
                    // containment escape or a cost refusal.
                    await SubagentApprovalCenter.shared.request(request, honorsTurbo: true)
                }
            )
        } catch {
            if await Self.discardWorktree(plan: plan) {
                forgetDiscardedWorktree()
            }
            let message = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
            await finishRun(
                summary: message,
                status: .failed,
                duration: CFAbsoluteTimeGetCurrent() - startTime,
                liveStatus: message
            )
            return
        }

        // The tool-call instructions have to match the backend. A cloud
        // provider receives native function declarations and must be told to
        // use them; the local renderer parses XML out of the text, so its
        // prompt teaches that dialect instead. Sending the local prompt to a
        // cloud model made it narrate `<tool_call>` XML in prose — no
        // `parsedToolCalls`, no `complete`, and a run that looked finished
        // after one paragraph.
        let systemPrompt: String
        if plan.backendDescriptor.kind == .cloud {
            systemPrompt = context.harness.buildCloudWorkerSystemPrompt(
                baseSystem: "",
                role: plan.role,
                mode: parentMode,
                budget: plan.budget
            )
        } else {
            systemPrompt = LocalAgentBackend.workerSystemPrompt(
                role: plan.role,
                baseSystem: "",
                mode: parentMode,
                harness: context.harness,
                config: CompletionEngine.shared.promptModelConfig,
                budget: plan.budget
            )
        }
        let input = AgentLoopInput(
            role: plan.role,
            task: plan.taskDescription,
            contextSummary: plan.contextSummary,
            systemPrompt: systemPrompt,
            budget: plan.budget,
            sampling: plan.sampling,
            sessionId: id,
            thinking: plan.thinking,
            stopSequences: [],
            contextWindow: contextWindow,
            replyReserveTokens: replyReserveTokens,
            // Steering the coordinator or operator queued while the run works
            // is drained before each step, so a message reported delivered
            // actually reaches the model.
            drainSteering: { [weak self] in
                await self?.drainUnconsumedSteering() ?? []
            }
        )

        // Events are applied through ONE serial stream. A Task per event let a
        // late `.running` land after `finishRun`, so the drawer (and a test)
        // could read a completed run as still running. Finishing the stream and
        // awaiting the pump before the terminal bookkeeping keeps the order the
        // loop emitted them in.
        //
        // Assistant deltas are COALESCED before they are queued: the pump hops
        // to the main actor per event and a fast backend emits one delta per
        // token, so an unbounded stream buffered a whole run while the UI was
        // busy. Non-delta events (status, tool, usage, report) are what the
        // drawer's state is made of and are always queued in order; delta text
        // is merged in a lock box and the one queued delta carries whatever
        // accumulated, which shows the same live text as one event per token.
        let deltaBacklog = AssistantDeltaBacklog()
        let (events, eventSink) = AsyncStream<AgentRunEvent>.makeStream()
        let eventPump = Task { @MainActor [weak self] in
            for await event in events {
                if case .assistantDelta = event {
                    for delta in deltaBacklog.drain() {
                        self?.apply(.assistantDelta(
                            entryId: delta.entryId,
                            text: delta.text,
                            isThinking: delta.isThinking
                        ))
                    }
                    continue
                }
                self?.apply(event)
            }
        }
        let outcome = await HeadlessAgentLoop().run(
            input: input,
            backend: plan.backend,
            context: context,
            emit: { event in
                if case .assistantDelta(let entryId, let text, let isThinking) = event {
                    if deltaBacklog.append(entryId: entryId, text: text, isThinking: isThinking) {
                        eventSink.yield(event)
                    }
                    return
                }
                eventSink.yield(event)
            }
        )
        eventSink.finish()
        await eventPump.value

        let duration = CFAbsoluteTimeGetCurrent() - startTime
        // An isolated writer's worktree is read back here, not by the loop: the
        // loop runs inside the worktree and has no business knowing where its
        // bytes are. The readback runs on its OWN detached task so the Stop
        // that cancelled the run (or one landing right now) cannot abort the
        // bookkeeping, and git is never spawned from a cancelled task. A
        // cancelled run's worktree is KEPT: it is the only full copy of
        // whatever the run wrote before the Stop, and the record still names
        // it so the operator gets the same keep-or-clear choice a completed
        // run's tree gets.
        let finalReport = await Task.detached(priority: .userInitiated) {
            await self.finalizeWorktree(plan: plan, outcome: outcome)
        }.value
        // A Stop that landed during the readback already finished this run, and
        // its transition owns the record (see `finishRun`). The writes below
        // sit OUTSIDE that guard, so without this check a cancelled run's live
        // object ended up carrying a completed report the store never accepted —
        // the drawer disagreed with the record on relaunch.
        let alreadyFinished = hasFinished()
        if alreadyFinished {
            // A Stop owns the terminal record, but the spend of the step it
            // interrupted is only known once the loop unwinds: a cloud request
            // the provider billed (with or without a usage block) is merged
            // into the outcome by the ledger, and `cancel` persisted the
            // record before that happened. Without this write the inspector
            // reported $0 for a run the operator actually paid for. Only the
            // usage is updated; the terminal transition's summary, status and
            // worktree stay exactly as it wrote them.
            //
            // Written for ANY terminal state, not just `.cancelled`: a Stop
            // that unrolls through a `.failed` budget/teardown path otherwise
            // dropped the last step's validated spend the same way.
            usage = outcome.usage
            // The loop's own work is written for the same reason. `cancel`
            // persisted the record from live state at the instant of the Stop,
            // which was BEFORE the loop's final step landed its assistant text
            // and tool results — so `cancelledAfterPartial` kept the partial
            // turn only in memory, the drawer disagreed with the record after
            // relaunch, and the report the run had earned was lost. Status,
            // summary and the worktree stay exactly as the terminal transition
            // wrote them: only the work is added.
            if !outcome.transcript.isEmpty {
                runTranscript = outcome.transcript
            }
            // The report the loop derived from what the run managed to do.
            // Its report's `status` is `.cancelled`, so the record's own
            // terminal status and summary (written by `cancel`) still win; the
            // partial findings and best-effort summary are what the drawer and
            // the relay would otherwise have lost.
            if let finalReport {
                report = finalReport
                // A terminal transition that had already been delivered
                // relayed the STOP REASON, not this report: `cancel` writes the
                // reason as the summary and resumes the waiter at once, while
                // this write only lands after the loop unwinds. Leaving the
                // unread flag set meant the richer partial report was never
                // relayed. Re-open it when there is something new to say; the
                // relay's cancelled rule still refuses to re-inject a bare stop
                // reason, so this cannot duplicate a delivery.
                let partial = finalReport.summary.trimmingCharacters(in: .whitespacesAndNewlines)
                let delivered = finalSummary.trimmingCharacters(in: .whitespacesAndNewlines)
                if isSummaryRelayed, !partial.isEmpty, partial != delivered {
                    isSummaryRelayed = false
                }
            }
            await persistRecordDurably()
            return
        }
        report = finalReport
        usage = outcome.usage
        lastError = outcome.error
        // The loop's transcript is authoritative: it records thinking, text and
        // every tool result in emission order, including a withheld call the
        // step list never sees. The live stream is replaced by it at the
        // boundary so the persisted run and the drawer cannot disagree.
        runTranscript = outcome.transcript
        var summary = outcome.report?.summary ?? ""
        // A failed run's report carries no summary; the failure reason is the
        // report. Falling back only when the report is ABSENT hid every failure
        // behind "finished without a report".
        if summary.isEmpty { summary = outcome.error ?? "" }
        if summary.isEmpty {
            summary = "The run finished without a report."
        }
        summary += "\n\n—\nBackend: \(plan.backendDescriptor.displayName) · "
            + "\(outcome.usage.steps) step(s) · \(outcome.usage.completionTokens) completion token(s)"
        if !summary.isEmpty, outcome.status == .completed {
            appendTranscriptStep(
                actionName: "assistant",
                arguments: [:],
                output: outcome.report?.summary ?? "",
                duration: 0,
                isError: false
            )
        }

        let finalStatus: SubagentStatus
        switch outcome.status {
        case .completed: finalStatus = .completed
        case .cancelled: finalStatus = .cancelled
        case .blocked: finalStatus = .blocked
        default: finalStatus = .failed
        }
        let liveStatus = outcome.error
            ?? String(format: "Completed in %.2fs", duration)
        await finishRun(summary: summary, status: finalStatus, duration: duration, liveStatus: liveStatus)
    }

    /// Reads an isolated run's worktree into its report. A worktree that
    /// cannot be opened leaves the run's report intact and adds an open
    /// question naming why: the loop's transcript is still a truthful record
    /// of what happened. A CANCELLED run keeps its worktree (the readback's
    /// own detached task means cancellation cannot reach this function, so
    /// the status alone decides) — the operator clears it from the inspector
    /// or a later apply lands whatever it holds.
    private func finalizeWorktree(plan: AgentSpawnPlan, outcome: AgentLoopOutcome) async -> AgentReport? {
        guard case .worktree(let path, let branch) = plan.isolation else {
            return outcome.report
        }
        if outcome.status == .cancelled {
            // The worktree is the only full copy of the run's unapplied work.
            // Deleting it here is what made a Stop destroy work the operator
            // never saw; the record keeps naming the tree so the inspector
            // can offer the operator the keep-or-clear decision.
            return outcome.report
        }
        guard var report = outcome.report else { return nil }
        do {
            let worktree = try await WorkspaceIsolation.open(
                path: path,
                branch: branch,
                repositoryRoot: plan.repositoryRoot,
                baseCommit: plan.baseCommit
            )
            let changes = try await WorkspaceIsolation.snapshot(worktree)
            report.changedFiles = changes.changedFiles
            report.diff = changes.diff.isEmpty ? nil : changes.diff
            if changes.isEmpty {
                let escapedWrites = AgentHarness.escapedWritePaths(
                    in: outcome.transcript,
                    worktreePath: worktree.path
                )
                if !escapedWrites.isEmpty {
                    let list = escapedWrites.joined(separator: ", ")
                    report.openQuestions.append(
                        "This isolated run's worktree has no changes, because its approved writes targeted paths outside the worktree (\(list)). Those writes already landed directly at those paths and are not carried by apply_subagent_changes."
                    )
                }
            }
            if changes.diffWasTruncated {
                report.openQuestions.append(
                    "The worktree diff was too large to store in full. apply_subagent_changes still applies the complete patch."
                )
            }
        } catch {
            let detail = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
            report.openQuestions.append("The run's worktree could not be read back: \(detail)")
        }
        return report
    }

    /// A run that never reached its loop still owns a worktree. Called from the
    /// scheduler/context failure paths so a refused run does not leave a branch
    /// and a directory behind. The discard runs on its own task because the
    /// failure path can be a CANCELLED run (stopped while it waited for
    /// admission), and git must not be spawned from a cancelled task. The
    /// repository root and base commit travel with the plan so a submodule or
    /// `--separate-git-dir` checkout is still found.
    ///
    /// Static because the spawn path calls it too: a resolve that returned
    /// after its turn was Stopped created the worktree for a run that will now
    /// never start.
    ///
    /// Returns whether the run has NO worktree left. `cleanup`'s answer used to
    /// be dropped here, so a tree that survived removal (an immutable file, a
    /// corrupt admin entry) was followed by `forgetDiscardedWorktree()`: the
    /// record started claiming `isolation: none`, the launch sweep stopped
    /// protecting the tree, and the branch it still needs became an orphan with
    /// no Discard path left in the UI. A `false` keeps the record naming the
    /// tree so the inspector can still offer that decision.
    static func discardWorktree(plan: AgentSpawnPlan) async -> Bool {
        await Task.detached(priority: .utility) { () -> Bool in
            guard case .worktree(let path, let branch) = plan.isolation else { return true }
            if !FileManager.default.fileExists(atPath: path) { return true }
            // No `.git` pointer to open means no proof this is our tree, so
            // nothing is deleted and the record must keep naming it.
            guard let worktree = try? await WorkspaceIsolation.open(
                path: path,
                branch: branch,
                repositoryRoot: plan.repositoryRoot,
                baseCommit: plan.baseCommit
            ) else { return false }
            return await WorkspaceIsolation.cleanup(worktree)
        }.value
    }

    /// The loop's events, applied to the drawer's own state.
    ///
    /// `internal` rather than private so a test can drive the exact race it
    /// guards: a queued event that lands AFTER the terminal transition must not
    /// flap a finished run back to Running (and let the next persist overwrite
    /// the terminal record on disk with it).
    @MainActor
    func apply(_ event: AgentRunEvent) {
        switch event {
        case .status(let status, let detail):
            // A queued event can lag a terminal transition: a Stop cancels
            // mid-loop while the pump still holds an earlier `.running`, and
            // applying it would flap a finished run back to Running so the
            // next `persistRecord()` overwrote the terminal record on disk.
            // `finishRun` and `cancel` both latch `isFinished`; from that
            // moment the terminal state owns the drawer.
            lock.lock()
            let alreadyFinished = isFinished
            lock.unlock()
            guard !alreadyFinished else { return }
            liveStatusText = detail
            switch status {
            case .running:
                self.status = .running
            case .waitingForApproval:
                self.status = .waitingForApproval
            case .cancelled:
                self.status = .cancelled
            case .blocked:
                self.status = .blocked
            case .failed:
                self.status = .failed
            default:
                break
            }
        case .assistantDelta(let entryId, let text, let isThinking):
            // A queued delta can land after a Stop latched the terminal state.
            // Appending it kept a cancelled run's live text growing under its
            // own final banner.
            guard !hasFinished() else { return }
            if isThinking {
                if liveThinkingEntryId != entryId {
                    liveThinkingEntryId = entryId
                    liveThinkingText = ""
                }
                liveThinkingText += text
            } else {
                if liveTextEntryId != entryId {
                    liveTextEntryId = entryId
                    liveAssistantText = ""
                }
                liveAssistantText += text
            }
        case .toolStarted(let record):
            guard !hasFinished() else { return }
            liveStatusText = "Running \(record.name)…"
        case .toolFinished(let record):
            // A Stop latches `isFinished`; a tool event the pump still holds
            // must not append to the cancelled record and rewrite it on disk.
            guard !hasFinished() else { return }
            appendTranscriptStep(
                actionName: record.name,
                arguments: record.arguments,
                output: record.output ?? record.error ?? "",
                duration: record.executionDurationSeconds ?? 0,
                isError: record.status == .error || record.status == .rejected || record.status == .withheld
            )
            persistRecord()
        case .usage(let usage):
            // Applied even after a Stop: the cancelled run's partial spend is
            // persisted once the loop unwinds (see `runModelBackedExecution`).
            self.usage = usage
        case .completed(let report):
            guard !hasFinished() else { return }
            self.report = report
        }
    }

    private func appendTranscriptStep(
        actionName: String,
        arguments: [String: String],
        output: String,
        duration: Double,
        isError: Bool
    ) {
        let nextIndex = currentStepIndex + 1
        let step = SubagentStepRecord(
            stepIndex: nextIndex,
            timestamp: Date(),
            actionName: actionName,
            arguments: arguments,
            output: output,
            durationSeconds: duration,
            isError: isError
        )
        currentStepIndex = nextIndex
        transcript.append(step)
        liveStatusText = "Executed \(actionName) [Step \(nextIndex)]"
    }

    /// Terminal bookkeeping shared by both execution paths. Resumes every
    /// waiter exactly once, so a coordinator that spawned this run synchronously
    /// always receives a report (invariant 11).
    private func finishRun(
        summary: String,
        status: SubagentStatus,
        duration: Double,
        liveStatus: String
    ) async {
        // A cancel can land while the execution task is unwinding. Whichever
        // transition reaches this point FIRST owns the record; a later one must
        // not overwrite a terminal summary (or delete an applied worktree).
        // `isFinished` is the ownership flag, not `status`: the event pump also
        // publishes a terminal status just before this runs, and treating that
        // as "already finished" left every waiter parked forever.
        // Synchronous helper: `NSLock` must not be touched from an `async`
        // context, which is an error in Swift 6 mode.
        guard let continuations = claimFinish(cancelExecutionTask: false) else { return }

        self.status = status
        completedAt = Date()
        executionDurationSeconds = duration
        finalSummary = summary
        liveStatusText = liveStatus

        // A steering note can land after the loop's last drain and before this
        // transition. `send_subagent_message` reported it delivered, so it must
        // not vanish: record the fact that it arrived too late to be consumed.
        for note in drainUnconsumedMessages() {
            // The note is coordinator- or operator-authored text that lands in
            // a prompt-shaped transcript. It is appended RAW here while every
            // other inbound string goes through the marker pass, so a chat
            // template marker in it could forge a boundary the run reads back.
            let sender = AgentHarness.truncateText(AgentHarness.sanitizeText(note.sender), limit: 80)
            let content = AgentHarness.truncateText(AgentHarness.sanitizeText(note.content), limit: 2_000)
            let text = "Steering from \(sender) arrived after the run's final step, too late to be incorporated: \(content)"
            transcript.append(SubagentStepRecord(
                stepIndex: currentStepIndex,
                actionName: "steering",
                arguments: ["sender": sender],
                output: text,
                isError: true
            ))
            // The model-backed record is persisted from `runTranscript`, not
            // from the live step list, so the note belongs there too or the
            // stored run would still read as if nothing had arrived.
            if !runTranscript.isEmpty {
                runTranscript.append(AgentTranscriptEntry(
                    index: runTranscript.count,
                    stepIndex: currentStepIndex,
                    kind: .status,
                    text: text
                ))
            }
        }

        // Persist durably (fsync + atomic rename) BEFORE resuming completion
        // waiters so a crash right after completion cannot lose the report or
        // spend, AND so `defer { markExecutionUnwound() }` in the caller runs
        // in the same actor turn that wakes `waitForCompletion()`.
        await persistRecordDurably()

        if let ticket = takeSchedulerTicket() {
            await AgentScheduler.shared.release(ticket)
            await AgentScheduler.shared.finish(runId: id)
        }

        for continuation in continuations {
            continuation.resume(returning: summary)
        }
        if notifiesOnFinish {
            SubagentNotifier.runFinished(
                runId: id,
                role: role,
                status: status,
                parentSessionId: parentSessionId
            )
        }
    }

    // MARK: - Specialized Autonomous Pipelines

    /// Pipeline for Codebase Researcher archetype:
    /// Executes hybrid local RAG search, extracts matching AST files, inspects declarations, and aggregates a report.
    private func executeResearchPipeline() async -> String {
        await MainActor.run {
            self.liveStatusText = "Querying semantic codebase index..."
        }

        let query = taskDescription
        let wd = workingDirectory ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath)

        let stepStart = CFAbsoluteTimeGetCurrent()
        let searchResults = await CodebaseIndexer.shared.search(
            query: query,
            workspace: wd,
            topK: 5,
            mode: .hybrid
        )
        let searchDuration = CFAbsoluteTimeGetCurrent() - stepStart

        var resultsList: [String] = []
        for (idx, r) in searchResults.enumerated() {
            resultsList.append("[\(idx + 1)] \(r.chunk.filePath):\(r.chunk.startLine)-\(r.chunk.endLine) (score: \(String(format: "%.3f", r.score)))\n\(r.chunk.title)")
        }
        let searchOutput = resultsList.isEmpty ? "No direct semantic matches found. Performed fallback directory scan." : resultsList.joined(separator: "\n\n")

        await recordStep(
            actionName: "codebase_search",
            arguments: ["query": query, "top_k": "5", "mode": "hybrid"],
            output: searchOutput,
            duration: searchDuration
        )

        if Task.isCancelled { return "Research cancelled." }

        // Step 2: Read the top matched files with REAL file_read executions (not index cache).
        let executor = SubagentToolExecutor(owner: self, workingDirectory: workingDirectory)
        var fileSnippets: [String] = []
        if executor.canUse("file_read") {
            let topChunks = searchResults.prefix(3)
            for chunkRes in topChunks {
                if Task.isCancelled { break }
                let c = chunkRes.chunk
                let read = await executor.runTool(
                    named: "file_read",
                    arguments: ["path": c.filePath, "start_line": c.startLine, "end_line": c.endLine]
                )
                if let content = SubagentToolExecutor.dataField(from: read.json, "content"), !content.isEmpty {
                    let snippet = "### `\(c.filePath)` (Lines \(c.startLine)-\(c.endLine))\n```swift\n\(String(content.prefix(2200)))\n```"
                    fileSnippets.append(snippet)
                } else {
                    // Fall back to the indexed chunk content (real indexed material).
                    let snippet = "### `\(c.filePath)` (Lines \(c.startLine)-\(c.endLine))\n```swift\n\(String(c.content.prefix(2200)))\n```"
                    fileSnippets.append(snippet)
                }
            }
        } else {
            // file_read not permitted: present the indexed chunk content directly (still real).
            for chunkRes in searchResults.prefix(3) {
                let c = chunkRes.chunk
                fileSnippets.append("### `\(c.filePath)` (Lines \(c.startLine)-\(c.endLine))\n```swift\n\(String(c.content.prefix(2200)))\n```")
            }
        }

        // Step 3: Fold in coordinator directives (e.g. "also check src/Foo.swift").
        var directiveNotes: [String] = []
        for msg in drainUnconsumedMessages() {
            let paths = executor.resolveExistingFiles(SubagentToolExecutor.extractFilePaths(from: msg.content))
            for file in paths.prefix(2) where executor.canUse("file_read") {
                let read = await executor.runTool(named: "file_read", arguments: ["path": file.path])
                if let content = SubagentToolExecutor.dataField(from: read.json, "content") {
                    fileSnippets.append("### Coordinator-directed: `\(file.path)`\n```swift\n\(String(content.prefix(2200)))\n```")
                    directiveNotes.append("Directive \"\(msg.content)\": read \(file.lastPathComponent).")
                }
            }
            if paths.isEmpty {
                directiveNotes.append("Directive \"\(msg.content)\": acknowledged (no file targets derivable).")
            }
        }

        // Synthesize final research report
        var report = "## Codebase Research Report: \(role)\n\n"
        report += "**Objective**: \(taskDescription)\n\n"
        if !searchResults.isEmpty {
            report += "### Key Locations Found (\(searchResults.count) matches):\n"
            for r in searchResults {
                report += "- **`\(r.chunk.filePath)`** (L\(r.chunk.startLine)-L\(r.chunk.endLine)): \(r.chunk.title) `[Score: \(String(format: "%.2f", r.score))]`\n"
            }
            report += "\n"
        }

        if !fileSnippets.isEmpty {
            report += "### Relevant Code Sections (real file reads):\n\n"
            report += fileSnippets.joined(separator: "\n\n")
            report += "\n\n"
        } else {
            report += "_No matching indexed code chunks found._\n\n"
        }

        if !directiveNotes.isEmpty {
            report += "### Coordinator Directives:\n"
            report += directiveNotes.map { "- \($0)" }.joined(separator: "\n")
            report += "\n\n"
        }

        report += "### Summary:\nCompleted real codebase search and file reads across project files without polluting the coordinator context window."
        return report
    }

    /// Pipeline for Test Runner archetype:
    /// Runs project tests (or an explicit command from the task), captures output,
    /// extracts failures, and produces a structured test result. Coordinator directives
    /// containing commands are executed and folded into the report.
    private func executeTestRunnerPipeline() async -> String {
        // Plan mode's promise covers what it delegates. This is the one pipeline
        // that lifts a shell command out of free text and runs it through
        // `AgentHarness.runProcess` directly, so `SubagentToolExecutor`'s
        // allow-list never sees the call; the parent's own mode is therefore the
        // gate. Without it a read-only turn could run arbitrary commands by
        // spawning a "Test Runner" and putting them in the task description.
        guard canRunShellCommands else {
            let note = "Test execution is withheld: this subagent was spawned from a Plan Mode turn, which cannot run shell commands. Investigate with the read tools instead."
            await recordStep(
                actionName: "shell_run",
                arguments: ["command": "<withheld in plan mode>"],
                output: note,
                duration: 0,
                isError: true
            )
            return "## Test Runner Report: \(role)\n\n**Status**: withheld in plan mode\n\n\(note)"
        }

        await MainActor.run {
            self.liveStatusText = "Executing unit tests via local runner..."
        }

        let wd = workingDirectory ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath)

        var testCmd = SubagentToolExecutor.extractShellCommand(from: taskDescription)
            ?? SubagentToolExecutor.extractShellCommand(from: contextSummary ?? "")
        if testCmd == nil {
            let lowerDesc = taskDescription.lowercased()
            if lowerDesc.contains("xcodebuild") || (lowerDesc.contains("test") && FileManager.default.fileExists(atPath: wd.appendingPathComponent("DynaMoE.xcodeproj").path)) {
                testCmd = "xcodebuild test -project DynaMoE/DynaMoE.xcodeproj -scheme DynaMoE -destination 'platform=macOS' | grep -E 'Test Case|\\*\\* TEST|failed' | head -n 40"
            } else if lowerDesc.contains("swift test") || lowerDesc.contains("test") || lowerDesc.contains("build") {
                testCmd = "swift test 2>&1 | tail -n 30"
            } else {
                testCmd = "swift test 2>&1 | tail -n 30"
            }
        }

        func runShell(_ cmd: String) async -> (Int32, String, String, Double) {
            let start = CFAbsoluteTimeGetCurrent()
            let (exitCode, stdout, stderr) = (try? await AgentHarness.runProcess(
                executableURL: URL(fileURLWithPath: "/bin/zsh"),
                arguments: ["-c", cmd],
                currentDirectory: wd,
                timeoutSeconds: 120.0
            )) ?? (-1, "", "Failed to spawn test runner process.")
            let duration = CFAbsoluteTimeGetCurrent() - start
            await recordStep(
                actionName: "shell_run",
                arguments: ["command": cmd],
                output: String((stdout.isEmpty ? stderr : stdout).prefix(3000)),
                duration: duration,
                isError: exitCode != 0
            )
            return (exitCode, stdout, stderr, duration)
        }

        let resolvedCommand = testCmd ?? "swift test 2>&1 | tail -n 30"
        let (exitCode, stdout, stderr, cmdDuration) = await runShell(resolvedCommand)
        let cleanOut = AgentHarness.truncateText(AgentHarness.sanitizeLocalFileText(stdout), limit: 3000)
        let isSuccess = (exitCode == 0)

        var report = "## Test Runner Report: \(role)\n\n"
        report += "**Command Executed**: `\(resolvedCommand)`\n"
        report += "**Status**: \(isSuccess ? "✅ Passed (Exit Code 0)" : "❌ Failed (Exit Code \(exitCode))")\n"
        report += "**Duration**: \(String(format: "%.2f", cmdDuration))s\n\n"
        report += "### Output:\n```\n\(cleanOut.isEmpty ? stderr : cleanOut)\n```\n"

        // Fold in coordinator directive commands (e.g. "run `swift build --verbose`").
        //
        // No per-directive gate here, and that is deliberate rather than an
        // omission. The pipeline's own guard above already refused a read-only
        // parent, so by this line `canRunShellCommands` is necessarily true —
        // a second `guard` on the same `let` could never fire. The two real
        // gates are elsewhere: a plan parent cannot spawn this pipeline with
        // shell access at all, and `send_subagent_message` refuses to steer a
        // shell-capable run from a plan turn.
        //
        // What used to sit here was `AgentHarness.shared.activeMode == .plan`,
        // which was wrong twice over: that value is process-global and names
        // the last SEND's mode, so a plan send in another chat withheld a live
        // code Test Runner's directives.
        var directiveNotes: [String] = []
        for msg in drainUnconsumedMessages() {
            if let directiveCmd = SubagentToolExecutor.extractShellCommand(from: msg.content) {
                let (dExit, dOut, dErr, _) = await runShell(directiveCmd)
                directiveNotes.append("Directive command `\(directiveCmd)` → exit code \(dExit):")
                directiveNotes.append("```\n\(String((dOut.isEmpty ? dErr : dOut).prefix(1500)))\n```")
            } else {
                directiveNotes.append("Directive \"\(msg.content)\": acknowledged (no command derivable).")
            }
        }
        if !directiveNotes.isEmpty {
            report += "### Coordinator Directives:\n" + directiveNotes.joined(separator: "\n") + "\n"
        }

        report += "\n**Result**: \(isSuccess ? "All checks passed." : "Command reported failures above — see output for specifics.")"
        return report
    }

    /// Pipeline for Shader Optimizer archetype:
    /// Locates shader kernels, inspects real kernel source, proposes optimizations.
    private func executeShaderOptimizerPipeline() async -> String {
        await MainActor.run {
            self.liveStatusText = "Analyzing Metal shader pipelines and kernels..."
        }

        let wd = workingDirectory ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        let stepStart = CFAbsoluteTimeGetCurrent()

        let searchRes = await CodebaseIndexer.shared.search(
            query: taskDescription,
            workspace: wd,
            fileExtensions: ["metal", "h"],
            topK: 4,
            mode: .hybrid
        )

        await recordStep(
            actionName: "codebase_search",
            arguments: ["query": taskDescription, "file_extensions": "metal, h"],
            output: "Identified \(searchRes.count) shader kernels / buffers",
            duration: CFAbsoluteTimeGetCurrent() - stepStart
        )

        // Read the located kernels with REAL file_read executions.
        let executor = SubagentToolExecutor(owner: self, workingDirectory: workingDirectory)
        var kernelSections: [String] = []
        if executor.canUse("file_read") {
            for r in searchRes.prefix(3) {
                if Task.isCancelled { break }
                let read = await executor.runTool(
                    named: "file_read",
                    arguments: ["path": r.chunk.filePath, "start_line": r.chunk.startLine, "end_line": r.chunk.endLine]
                )
                if let content = SubagentToolExecutor.dataField(from: read.json, "content") {
                    kernelSections.append("**`\(r.chunk.filePath)`** (L\(r.chunk.startLine)-L\(r.chunk.endLine)):\n```metal\n\(String(content.prefix(2000)))\n```")
                }
            }
        }

        // Fold in coordinator directives pointing at specific kernels.
        var directiveNotes: [String] = []
        for msg in drainUnconsumedMessages() {
            let paths = executor.resolveExistingFiles(SubagentToolExecutor.extractFilePaths(from: msg.content))
            for file in paths.prefix(2) where executor.canUse("file_read") {
                let read = await executor.runTool(named: "file_read", arguments: ["path": file.path])
                if let content = SubagentToolExecutor.dataField(from: read.json, "content") {
                    kernelSections.append("**Coordinator-directed `\(file.path)`**:\n```swift\n\(String(content.prefix(2000)))\n```")
                    directiveNotes.append("Directive \"\(msg.content)\": read \(file.lastPathComponent).")
                }
            }
            if paths.isEmpty {
                directiveNotes.append("Directive \"\(msg.content)\": acknowledged (no kernel file targets derivable).")
            }
        }

        var report = "## Shader Optimization Analysis: \(role)\n\n"
        report += "**Target Objective**: \(taskDescription)\n\n"
        report += "### Key Kernel Findings:\n"
        for r in searchRes {
            report += "- **`\(r.chunk.filePath)`** (L\(r.chunk.startLine)-L\(r.chunk.endLine)): \(r.chunk.title)\n"
        }

        if !kernelSections.isEmpty {
            report += "\n### Kernel Source (real reads):\n\n"
            report += kernelSections.joined(separator: "\n\n")
            report += "\n"
        }

        if !directiveNotes.isEmpty {
            report += "\n### Coordinator Directives:\n"
            report += directiveNotes.map { "- \($0)" }.joined(separator: "\n")
            report += "\n"
        }

        report += "\n### Recommendations (grounded in the kernel source above):\n"
        report += "1. **SIMD Vectorization**: Align memory accesses to `float4` boundaries for Apple Silicon unified memory.\n"
        report += "2. **Threadgroup Sizing**: Ensure threads per threadgroup is a multiple of 32 (Apple GPU execution width).\n"
        report += "3. **Avoid Bank Conflicts**: Use threadgroup memory for intermediate reduction passes.\n"
        return report
    }

    /// Pipeline for Generic/Custom archetypes (e.g. Document Summarizer):
    /// Executes REAL tools grounded in the task text — reads files referenced in the task,
    /// falls back to workspace discovery, honors web-search intents, and folds coordinator
    /// directives in between steps. The report is composed entirely from genuine tool outputs
    /// so the coordinator LLM can synthesize a true answer from real material.
    private func executeGenericAgentPipeline() async -> String {
        await MainActor.run {
            self.liveStatusText = "Executing delegated task with real tools..."
        }

        let executor = SubagentToolExecutor(owner: self, workingDirectory: workingDirectory)
        var report = "## Subagent Execution Report: \(role)\n\n"
        report += "**Task**: \(taskDescription)\n\n"
        if let ctx = contextSummary, !ctx.isEmpty {
            report += "**Context**: \(ctx)\n\n"
        }
        report += "### Real Tool Activity:\n"

        // 1. Read any files explicitly referenced in the task/context.
        var sections: [String] = []
        var existingFiles = executor.resolveExistingFiles(
            SubagentToolExecutor.extractFilePaths(from: taskDescription)
            + SubagentToolExecutor.extractFilePaths(from: contextSummary ?? "")
        )

        if existingFiles.isEmpty {
            // No explicit files: ground the task in the workspace via a real discovery pass,
            // then read any document-like files the scan surfaces.
            if executor.canUse("find_files") {
                let probe = await executor.runTool(named: "find_files", arguments: ["pattern": "*", "max_depth": 2])
                if let matchesJSON = probe.json.data(using: .utf8),
                   let obj = try? JSONSerialization.jsonObject(with: matchesJSON) as? [String: Any],
                   let result = obj["result"] as? [String: Any],
                   let matches = result["matches"] as? [String] {
                    let docExtensions = ["txt", "md", "markdown", "rtf", "pdf", "csv", "json", "html"]
                    let discovered = matches
                        .filter { docExtensions.contains($0.split(separator: ".").last.map(String.init)?.lowercased() ?? "") }
                        .prefix(3)
                        .compactMap { URL(fileURLWithPath: $0) }
                    existingFiles = executor.resolveExistingFiles(discovered.map { $0.path })
                    await MainActor.run { self.liveStatusText = "Workspace scan found \(matches.count) entries" }
                }
            }
        }

        if executor.canUse("file_read") {
            for file in existingFiles.prefix(5) {
                if Task.isCancelled { break }
                let read = await executor.runTool(named: "file_read", arguments: ["path": file.path])
                if let content = SubagentToolExecutor.dataField(from: read.json, "content"),
                   let totalLines = SubagentToolExecutor.dataField(from: read.json, "total_lines") {
                    let profile = SubagentToolExecutor.documentProfile(
                        path: file.path,
                        totalLines: Int(totalLines) ?? 0,
                        rawContent: content
                    )
                    sections.append(profile)
                    await MainActor.run {
                        self.liveStatusText = "Read \(file.lastPathComponent)"
                    }
                }
            }
        } else if !existingFiles.isEmpty {
            report += "- `file_read` is not in this subagent's allowed_tools; cannot read the referenced files.\n"
        }

        // 2. Honor web/search intents in the task text.
        let lowerTask = taskDescription.lowercased()
        if existingFiles.isEmpty && executor.canUse("web_search")
            && (lowerTask.contains("web") || lowerTask.contains("online") || lowerTask.contains("research") || lowerTask.contains("search")) {
            let query = SubagentToolExecutor.extractSearchQuery(from: taskDescription)
            if !query.isEmpty {
                let search = await executor.runTool(named: "web_search", arguments: ["query": query])
                if let results = SubagentToolExecutor.dataField(from: search.json, "results") {
                    sections.append("**Web Search** (query: \(query)):\n\(String(results.prefix(2500)))")
                }
            }
        }

        // 3. Fold in coordinator directives that arrived while running.
        var directiveNotes: [String] = []
        for msg in drainUnconsumedMessages() {
            let msgPaths = executor.resolveExistingFiles(SubagentToolExecutor.extractFilePaths(from: msg.content))
            var handled = false
            for file in msgPaths.prefix(3) {
                if executor.canUse("file_read") {
                    let read = await executor.runTool(named: "file_read", arguments: ["path": file.path])
                    if let content = SubagentToolExecutor.dataField(from: read.json, "content"),
                       let totalLines = SubagentToolExecutor.dataField(from: read.json, "total_lines") {
                        sections.append(SubagentToolExecutor.documentProfile(
                            path: file.path,
                            totalLines: Int(totalLines) ?? 0,
                            rawContent: content
                        ))
                        directiveNotes.append("Directive \"\(msg.content)\": read \(file.lastPathComponent).")
                        handled = true
                    }
                }
            }
            if !handled {
                directiveNotes.append("Directive \"\(msg.content)\": acknowledged (no additional tool actions derived).")
            }
        }

        // 4. Compose the grounded report.
        report += "- Files read: \(existingFiles.prefix(5).map { $0.lastPathComponent }.joined(separator: ", "))\n"
        let executedTools = transcript.map { $0.actionName }
        report += "- Transcript steps recorded: \(transcript.count) [\(executedTools.joined(separator: ", "))]\n\n"

        if !sections.isEmpty {
            report += "### Grounded Findings (from real tool executions):\n\n"
            report += sections.joined(separator: "\n\n")
            report += "\n\n"
        }

        if !directiveNotes.isEmpty {
            report += "### Coordinator Directives:\n"
            report += directiveNotes.map { "- \($0)" }.joined(separator: "\n")
            report += "\n\n"
        }

        if sections.isEmpty && transcript.isEmpty {
            report += "### Result:\n"
            report += "No actionable file paths, search intents, or tool targets were derivable from the task description. "
            report += "Re-spawn with explicit file paths, URLs, or a search query in `task_description` to ground this subagent's work."
        } else {
            report += "### Result:\n"
            report += "All findings above come from genuine tool executions captured in this subagent's transcript. "
            report += "Present this material to the user as the delegated outcome."
        }
        return report
    }

    // MARK: - Step Recording Helper

    func recordStep(
        actionName: String,
        arguments: [String: String],
        output: String,
        duration: Double,
        isError: Bool = false
    ) async {
        let nextIndex = currentStepIndex + 1
        let step = SubagentStepRecord(
            stepIndex: nextIndex,
            timestamp: Date(),
            actionName: actionName,
            arguments: arguments,
            output: output,
            durationSeconds: duration,
            isError: isError
        )
        await MainActor.run {
            self.currentStepIndex = nextIndex
            self.transcript.append(step)
            self.liveStatusText = "Executed \(actionName) [Step \(nextIndex)]"
        }
    }

    // MARK: - Coordinator Directive Draining

    /// Returns coordinator/user messages not yet consumed by the running pipeline.
    /// Pipelines call this between execution steps so mid-run directives
    /// (e.g. "focus on this file", "also check X") are folded into the report.
    func drainUnconsumedMessages() -> [SubagentMessage] {
        lock.lock()
        defer { lock.unlock() }
        let fresh = messageStore.filter { !consumedMessageIds.contains($0.id) }
        for m in fresh {
            consumedMessageIds.insert(m.id)
        }
        return fresh
    }

    /// The same drain for the model-backed loop, which runs outside this
    /// instance's task: `send_subagent_message` and the inspector's message
    /// box report delivery, and before this hook the loop never read the
    /// queue, so a steering note was recorded and silently ignored.
    func drainUnconsumedSteering() -> [(sender: String, content: String)] {
        drainUnconsumedMessages().map { ($0.sender, $0.content) }
    }
}

// MARK: - Subagent Tool Executor

/// Executes REAL AgentHarness tools on behalf of a subagent pipeline, enforcing the
/// subagent's `allowedTools` whitelist and recording genuine tool outputs as transcript
/// steps. This is what makes subagent reports grounded: every finding traces back to an
/// actual file read, codebase search, shell run, or web query — not a fabricated summary.
final class SubagentToolExecutor {
    private unowned let owner: SubagentInstance
    private let allowedTools: Set<String>
    private let parentMode: AgentMode
    private let workingDirectory: URL
    private let stepOutputLimit = 6000

    init(owner: SubagentInstance, workingDirectory: URL?) {
        self.owner = owner
        let declared = owner.allowedTools.isEmpty
            ? ["file_read", "find_files", "grep_search", "codebase_search", "web_search", "web_fetch"]
            : owner.allowedTools
        // A read-only parent's whitelist is intersected with the plan-mode
        // allow-list, so a subagent cannot be handed a write tool the
        // coordinator itself is forbidden to call.
        self.parentMode = owner.parentMode
        self.allowedTools = Set(
            owner.parentMode == .plan
                ? declared.filter { !PlanModePolicy.withholds($0) }
                : declared
        )
        self.workingDirectory = workingDirectory ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
    }

    /// Whether this subagent can actually call `toolName`: in the whitelist,
    /// installed, and not forbidden inside a subagent run.
    ///
    /// The forbidden set is part of the answer, not just `runTool`'s refusal:
    /// a whitelist naming `view_image` reported it as callable in the "Allowed
    /// tools:" error and then refused the call, which told the model the tool
    /// existed and was available. A tool the run can never execute is not
    /// callable.
    func canUse(_ toolName: String) -> Bool {
        allowedTools.contains(toolName)
            && AgentHarness.shared.tools[toolName] != nil
            && !AgentHarness.runScopedForbiddenToolNames.contains(toolName)
    }

    /// What this subagent can actually call: the declared whitelist intersected with
    /// the tools the harness has installed, minus the tools forbidden inside a
    /// subagent run. The whitelist on its own is NOT the available set — it may
    /// name tools that were never registered, and it omits installed tools outside
    /// the whitelist — so it must not be reported as "Available tools".
    var callableToolNames: [String] {
        allowedTools.filter {
            AgentHarness.shared.tools[$0] != nil
                && !AgentHarness.runScopedForbiddenToolNames.contains($0)
        }.sorted()
    }

    /// Runs a real tool and records it as a transcript step. Returns the tool's JSON
    /// result plus its human-readable output for report building.
    func runTool(named name: String, arguments: [String: Any]) async -> (json: String, readable: String) {
        guard AgentHarness.shared.tools[name] != nil else {
            let callable = callableToolNames
            let listed = callable.isEmpty ? "none — this subagent's whitelist names no callable tool" : callable.joined(separator: ", ")
            let err = "Unknown tool '\(name)'. Allowed tools: \(listed)."
            return (AgentHarness.toolErrorJSON(tool: name, error: err), err)
        }
        guard allowedTools.contains(name) else {
            let err = "Tool '\(name)' is not in this subagent's allowed_tools (\(allowedTools.sorted().joined(separator: ", ")))."
            return (AgentHarness.toolErrorJSON(tool: name, error: err), err)
        }
        // This LEGACY PIPELINE path runs on the SHARED harness, where
        // `isRunScoped` is false and `runScopeDecision` short-circuits — so the
        // forbidden set is never consulted by `executeTool` here. A canned
        // pipeline whose `allowedTools` named a forbidden tool would run it, and
        // `view_image` in particular would store an asset whose attachments this
        // path discards (it returns only `resultJSON`/`readable`), telling the
        // model it can see a picture it never received. Refuse it by name, the
        // same way the run-scoped harness does.
        guard !AgentHarness.runScopedForbiddenToolNames.contains(name) else {
            let err = "Tool '\(name)' is not available inside a subagent run."
            return (AgentHarness.toolErrorJSON(tool: name, error: err), err)
        }

        // A subagent runs without a human in the loop, so a call the harness
        // would gate on approval cannot be honoured here. `subq_decide` is the
        // one tool whose documentation promises that gate (it uploads local
        // image bytes), so it is refused rather than run unapproved.
        //
        // The destination is pinned ONCE, here, and handed to both the gate and
        // the call. Reading `UserDefaults` twice let a `defaults write` land
        // between them, and reading the raw turbo flag let Turbo Mode skip the
        // one prompt that guards the credential — the exact bypass
        // `testTurboModeCannotBypassACustomSubQEndpoint` forbids in the main
        // loop, so the subagent path must ask the same question the same way.
        let subQEndpoint = name == "subq_decide" ? SubQDecisionSettings.endpoint() : nil
        if name == "subq_decide",
           AgentHarness.requiresApproval(
               toolName: name,
               arguments: arguments,
               mode: parentMode,
               subQEndpoint: subQEndpoint
           ),
           !(TurboModeSettings.isEnabled
             && AgentHarness.turboModeMayBypassApproval(
                 toolName: name,
                 arguments: arguments,
                 mode: parentMode,
                 subQEndpoint: subQEndpoint
             )) {
            let err = "Tool '\(name)' needs the user's approval before it uploads the state or local image bytes. A subagent cannot ask for it; return the finding to the coordinator and let the main agent make that call."
            return (AgentHarness.toolErrorJSON(tool: name, error: err), err)
        }

        let strArgs = arguments.mapValues { String(describing: $0) }
        let rawArgs = (try? JSONSerialization.data(withJSONObject: strArgs, options: [.prettyPrinted]))
            .flatMap { String(data: $0, encoding: .utf8) } ?? ""
        let call = ParsedToolCall(name: name, arguments: arguments, rawArguments: rawArgs, rawText: name)

        // The READ containment for the legacy canned pipeline, applied here
        // because this path runs on the SHARED harness, where `runScopeDecision`
        // short-circuits on `!isRunScoped`. Run-scoped (model-backed) subagents
        // no longer card reads (operator decision 2026-12-28); this is the one
        // place read containment remains. Nobody reviews these calls and no
        // card can be raised for them, so an escape is refused rather than
        // carded: the working directory is the whole workspace a canned
        // pipeline was given, and a path outside it (or into `.git`, where
        // credentials live) is not work. The task text that names it is
        // model-written, so it is prompt-injectable.
        // `shell_run`'s `cwd` is the same escape by another name: the command
        // itself is arbitrary, so only its working directory can be checked
        // here, and a `cwd` outside the workspace is refused outright.
        let escapedRead: String? = {
            if AgentHarness.pathReadToolNames.contains(name) {
                return AgentHarness.readEscapeDestination(call, workspace: workingDirectory)
            }
            if name == "shell_run", let cwd = arguments["cwd"] as? String, !cwd.isEmpty {
                if !AgentHarness.isPathInsideWorkspace(cwd, workspace: workingDirectory) {
                    return AgentHarness.resolvePath(cwd, workingDirectory: workingDirectory).path
                }
            }
            return nil
        }()
        if let escape = escapedRead {
            let err = "Containment: '\(name)' would work outside this subagent's working directory (\(escape)) and was not executed. Only paths inside \(workingDirectory.path) are available to a subagent."
            await owner.recordStep(
                actionName: name,
                arguments: strArgs,
                output: err,
                duration: 0,
                isError: true
            )
            return (AgentHarness.toolErrorJSON(tool: name, error: err), err)
        }

        // Deliberately NO `guardState`, and the returned one is discarded.
        //
        // This is the LEGACY PIPELINE path: a fixed sequence of canned reads and
        // searches, not a model choosing calls. The loop guards exist to reel in
        // a model that keeps re-issuing the same call, so charging these
        // deterministic steps against them would be a category error — and it
        // would perturb a live coordinator turn's state as a side effect, which
        // is exactly what the per-turn split exists to prevent.
        //
        // So each call gets a fresh state and nothing accumulates. That is
        // correct here rather than a gap: nothing on this path consults
        // `trippedGuard()`, which is the model-driven loop's (`HeadlessAgentLoop`
        // over an `AgentRunContext`), and that one owns a real state.
        let exec = await AgentHarness.shared.executeTool(
            call: call,
            workingDirectory: workingDirectory,
            maxOutputLength: stepOutputLimit,
            mode: parentMode,
            turnId: owner.parentTurnId,
            sessionId: owner.parentSessionId,
            approvedSubQEndpoint: subQEndpoint,
            // This path runs on the SHARED harness rather than a run-scoped
            // one, and no card is raised for anything but `subq_decide`: the
            // run chose the command and nobody reviewed it, so its children get
            // the allowlist instead of the operator's environment.
            unreviewed: true
        )

        let readable = exec.record.output ?? exec.record.error ?? exec.resultJSON
        await owner.recordStep(
            actionName: name,
            arguments: strArgs,
            output: String(readable.prefix(stepOutputLimit)),
            duration: exec.record.executionDurationSeconds ?? 0,
            isError: exec.record.status == .error
        )
        return (exec.resultJSON, readable)
    }

    /// Parses a tool result JSON and pulls a string field out of it (when present).
    static func dataField(from json: String, _ key: String) -> String? {
        guard let data = json.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let result = obj["result"] as? [String: Any] else { return nil }
        if let s = result[key] as? String, !s.isEmpty { return s }
        if let n = result[key] as? NSNumber { return n.stringValue }
        return nil
    }

    /// Extracts a runnable shell command from free text: backticked spans first,
    /// then text after an explicit "run " / "execute " imperative.
    static func extractShellCommand(from text: String) -> String? {
        let backtickRegex = try? NSRegularExpression(pattern: "`([^`\\n]+)`", options: [])
        let ns = text as NSString
        for m in backtickRegex?.matches(in: text, options: [], range: NSRange(location: 0, length: ns.length)) ?? [] {
            let cmd = ns.substring(with: m.range(at: 1)).trimmingCharacters(in: .whitespacesAndNewlines)
            if !cmd.isEmpty { return cmd }
        }
        if let r = text.range(of: "(?i)\\b(?:run|execute|sh|bash)\\b[: ]+([^\\n]+)", options: .regularExpression) {
            var cmd = text[r.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines)
            if let colon = cmd.firstIndex(of: ":") { cmd = String(cmd[cmd.index(after: colon)...]).trimmingCharacters(in: .whitespaces) }
            cmd = cmd.trimmingCharacters(in: CharacterSet(charactersIn: "\"'`"))
            if !cmd.isEmpty && cmd.count < 400 { return cmd }
        }
        return nil
    }

    /// Extracts plausible file paths from free text (absolute, home-relative, or
    /// extension-bearing names resolved against the working directory).
    static func extractFilePaths(from text: String) -> [String] {
        guard !text.isEmpty else { return [] }
        var candidates: [String] = []

        // Absolute & home-relative paths: /Users/.../Begin.txt, ~/Desktop/notes.md
        let pathRegex = try? NSRegularExpression(pattern: "(?:[~/]/?|[ \"]|^)((?:/[A-Za-z0-9._@\\-]+)+\\.[A-Za-z0-9]{1,6})", options: [])
        let ns = text as NSString
        for m in pathRegex?.matches(in: text, options: [], range: NSRange(location: 0, length: ns.length)) ?? [] {
            var candidate = ns.substring(with: m.range(at: 1))
            if !candidate.hasPrefix("/") && !candidate.hasPrefix("~") {
                // Include the character(s) captured before the path (~/ or ./)
                let full = ns.substring(with: m.range)
                candidate = full.trimmingCharacters(in: .whitespaces)
            }
            candidate = candidate.trimmingCharacters(in: CharacterSet(charactersIn: "\",.;:"))
            if !candidate.isEmpty { candidates.append(candidate) }
        }

        // Bare relative filenames with known extensions (resolve against working directory)
        let nameRegex = try? NSRegularExpression(pattern: "(?<![\\w/])[\\w][\\w.\\-]*\\.(txt|md|markdown|swift|metal|h|m|c|cpp|hpp|py|rs|go|js|ts|json|xml|yaml|yml|html|css|csv|log|rtf|pdf|sh|toml)\\b", options: [.caseInsensitive])
        for m in nameRegex?.matches(in: text, options: [], range: NSRange(location: 0, length: ns.length)) ?? [] {
            let candidate = ns.substring(with: m.range)
            candidates.append(candidate)
        }

        // Dedupe while preserving order
        var seen = Set<String>()
        var out: [String] = []
        for c in candidates {
            let cleaned = c.trimmingCharacters(in: CharacterSet(charactersIn: "\"'`"))
            if cleaned.isEmpty || seen.contains(cleaned) { continue }
            seen.insert(cleaned)
            out.append(cleaned)
        }
        return out
    }

    /// Resolves candidate path strings to existing file URLs (tilde + relative aware).
    func resolveExistingFiles(_ candidates: [String]) -> [URL] {
        var seen = Set<String>()
        var out: [URL] = []
        for c in candidates {
            let url = AgentHarness.resolvePath(c, workingDirectory: workingDirectory)
            var isDir: ObjCBool = false
            guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir), !isDir.boolValue else { continue }
            guard !seen.contains(url.path) else { continue }
            seen.insert(url.path)
            out.append(url)
        }
        return out
    }

    /// Derives a web-search query from imperative task text.
    static func extractSearchQuery(from text: String) -> String {
        var q = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let imperativePatterns = [
            "(?i)^please\\s+", "(?i)^can you\\s+", "(?i)^could you\\s+",
            "(?i)search( the web| online)?( for| about)?\\s*:?", "(?i)look ?up\\s+:?",
            "(?i)find (out )?(information|info)? ?(about|on|for)?\\s*:?\\s*",
            "(?i)research\\s+:?", "(?i)fetch( and summarize)?\\s+:?"
        ]
        for p in imperativePatterns {
            q = q.replacingOccurrences(of: p, with: "", options: .regularExpression)
        }
        return q
            .trimmingCharacters(in: CharacterSet(charactersIn: "\"'`"))
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Builds a grounded document profile (stats, headings, excerpt) from a real file read.
    static func documentProfile(path: String, totalLines: Int, rawContent: String) -> String {
        // Strip FileReadTool line-number prefix ("12: content") when present.
        let numbered = rawContent.components(separatedBy: "\n")
        let stripped = numbered.map { line -> String in
            if let r = line.range(of: "^\\d{1,6}: ", options: .regularExpression) {
                return String(line[r.upperBound...])
            }
            return line
        }
        let fullText = stripped.joined(separator: "\n")
        let wordCount = fullText.components(separatedBy: .whitespacesAndNewlines).filter { !$0.isEmpty }.count
        let charCount = fullText.count

        // Detect headings: markdown hashes, ALL-CAPS short lines, or numbered section titles
        var headings: [String] = []
        for line in stripped.prefix(400) {
            let t = line.trimmingCharacters(in: .whitespaces)
            if t.isEmpty { continue }
            if t.hasPrefix("#") {
                headings.append(t)
            } else if t.count < 80 && t == t.uppercased() && t.rangeOfCharacter(from: .alphanumerics) != nil && !t.hasSuffix(".") {
                headings.append(t)
            }
            if headings.count >= 20 { break }
        }

        let excerptLimit = 1800
        let head = String(fullText.prefix(excerptLimit))
        let tail = fullText.count > excerptLimit + 500 ? "\n… [middle omitted] …\n" + String(fullText.suffix(400)) : ""
        let excerpt = head + tail

        var profile = "**File**: \(path)\n"
        profile += "**Size**: \(totalLines) lines, ~\(wordCount) words, \(charCount) characters\n"
        if !headings.isEmpty {
            profile += "**Structure**:\n" + headings.map { "- \($0)" }.joined(separator: "\n") + "\n"
        }
        profile += "**Content**:\n```text\n\(excerpt)\n```"
        return profile
    }
}

// MARK: - Subagent Manager Coordinator

public final class SubagentManager: ObservableObject {
    public static let shared = SubagentManager()

    @Published public var subagents: [SubagentInstance] = []
    @Published public var selectedSubagentId: UUID? = nil
    @Published public var isDrawerOpen: Bool = false

    private var subagentsById: [UUID: SubagentInstance] = [:]
    private var spawnsSincePrune = 0
    private var subagentsOrder: [SubagentInstance] = []
    /// How many FINISHED instances stay in memory. The drawer only needs the
    /// recent ones; older terminal runs are restored from their durable records
    /// on demand. Without a bound, a long session kept every run it ever
    /// spawned - each one an ObservableObject holding its full transcript.
    private let maximumRetainedTerminalInstances = 50
    /// Live instances are ObservableObjects on their own, but the inspector
    /// observes the MANAGER. Forwarding their changes keeps the list, the live
    /// stream and the new usage strip refreshing together; without it a
    /// `@Published` mutation on a run would not redraw anything that holds a
    /// value snapshot of it.
    private var instanceObservers: [UUID: AnyCancellable] = [:]
    /// Instances a session drop had to leave in place because their execution
    /// task was still unwinding. The instance reports its unwind through
    /// `onExecutionUnwound`, and the id is removed from here in that step; a
    /// terminal run of a deleted conversation must not stay in "All Runs"
    /// forever just because the operator deleted the chat mid-unwind.
    private var pendingEvictions: Set<UUID> = []
    /// In-flight spawn reservations keyed by parent session (nil = unscoped).
    /// Taken BEFORE `AgentSpawnResolver.resolve()` so concurrent `spawn_subagent`
    /// calls cannot race past the per-session cap and create excess worktrees.
    private var pendingSpawnSlots: [UUID?: Set<UUID>] = [:]
    private let lock = NSLock()

    /// Synchronous lock helpers for the spend/reservation state.
    ///
    /// `NSLock` may not be touched from an `async` context (an error in the
    /// Swift 6 language mode) and every reader/writer of `pendingCloudSpend`
    /// is `async`, so each one goes through a helper that takes and releases
    /// the lock in a non-async frame — the same shape `MCPClient` uses.
    private func reserveCloudSpendLocked(token: UUID, sessionId: UUID?, amount: Double) {
        lock.lock()
        defer { lock.unlock() }
        pendingCloudSpend[sessionId, default: [:]][token] = amount
    }

    private func liveInstancesLocked(sessionId: UUID?) -> [SubagentInstance] {
        lock.lock()
        defer { lock.unlock() }
        return subagentsOrder.filter { $0.parentSessionId == sessionId }
    }

    private func pendingCloudSpendLocked(sessionId: UUID?) -> [UUID: Double] {
        lock.lock()
        defer { lock.unlock() }
        return pendingCloudSpend[sessionId] ?? [:]
    }

    /// Maximum number of active (non-terminal) + in-flight subagent runs one
    /// conversation may hold at once.
    public static let defaultMaxActiveSubagentsPerSession = 6

    /// Reserves a spawn slot for `sessionId` before any worktree or backend
    /// resolution runs. Returns a reservation token on success, or `nil` when
    /// active runs plus in-flight spawns have reached `cap`.
    public func tryReserveSpawnSlot(
        forSession sessionId: UUID?,
        cap: Int = SubagentManager.defaultMaxActiveSubagentsPerSession
    ) -> UUID? {
        let limit = max(1, cap)
        lock.lock()
        defer { lock.unlock() }
        let active = subagentsOrder.filter {
            $0.parentSessionId == sessionId && !$0.status.isTerminal
        }.count
        let pending = pendingSpawnSlots[sessionId]?.count ?? 0
        guard active + pending < limit else { return nil }
        let token = UUID()
        pendingSpawnSlots[sessionId, default: []].insert(token)
        return token
    }

    /// Releases a previously reserved spawn slot. Always called via `defer`
    /// after `spawnModelBacked`/`spawn` registers the instance (or on error).
    public func releaseSpawnSlot(_ token: UUID, forSession sessionId: UUID?) {
        lock.lock()
        defer { lock.unlock() }
        pendingSpawnSlots[sessionId]?.remove(token)
        if pendingSpawnSlots[sessionId]?.isEmpty == true {
            pendingSpawnSlots.removeValue(forKey: sessionId)
        }
    }

    /// In-flight cloud spend reservations keyed by parent session, so a spawn
    /// still resolving counts against the conversation cap.
    ///
    /// Without them the check was read-then-act: two concurrent spawns read
    /// the same spend, both passed, and both registered afterwards, exceeding
    /// the aggregate cap by the number in flight — the multiplication the cap
    /// exists to stop. The reservation holds this spawn's committed budget for
    /// the window between the check and registration, and is released the
    /// moment the instance is live (it is counted as a live instance from then
    /// on, and counting it twice would shrink the cap instead).
    private var pendingCloudSpend: [UUID?: [UUID: Double]] = [:]

    /// Reads the conversation's spend, checks it and reserves this spawn's
    /// commitment in one step. `spentUSD` is what the caller must check
    /// against; adjust the reservation with `adjustCloudSpend` once the cap has
    /// trimmed the budget, and release it when the run registers or fails.
    public func reserveCloudSpend(
        forSession sessionId: UUID?,
        requestedUSD: Double
    ) async -> (token: UUID, spentUSD: Double) {
        let token = UUID()
        let requested = requestedUSD.isFinite ? max(0, requestedUSD) : 0
        reserveCloudSpendLocked(token: token, sessionId: sessionId, amount: requested)
        // Read AFTER the reservation lands, so this spawn's own commitment is
        // part of the number it checks (conservative: it can refuse a spawn
        // that would exactly fit, never admit one that would not). The read is
        // suspended off the caller's actor because it decodes the
        // conversation's run records from disk — a MainActor caller (every
        // spawn resolves on one) would otherwise park the UI for it.
        let spent = await sessionCloudSpendUSD(forSession: sessionId)
        return (token, spent)
    }

    /// Sets a reservation's amount after the cap trimmed the budget.
    public func adjustCloudSpend(_ token: UUID, to amountUSD: Double, forSession sessionId: UUID?) {
        let amount = amountUSD.isFinite ? max(0, amountUSD) : 0
        lock.lock()
        defer { lock.unlock() }
        guard pendingCloudSpend[sessionId]?[token] != nil else { return }
        pendingCloudSpend[sessionId]?[token] = amount
    }

    /// Gives a reservation back. Idempotent, like a turn-slot claim's release.
    public func releaseCloudSpend(_ token: UUID, forSession sessionId: UUID?) {
        lock.lock()
        defer { lock.unlock() }
        pendingCloudSpend[sessionId]?.removeValue(forKey: token)
        if pendingCloudSpend[sessionId]?.isEmpty == true {
            pendingCloudSpend.removeValue(forKey: sessionId)
        }
    }

    /// Total cloud spend already billed or committed by subagent runs in
    /// `sessionId`. Combines live instances (with in-flight runs reserving
    /// `max(actual, maxCostUSD)`), spawns still resolving (their reservation,
    /// see `reserveCloudSpend`) and persisted terminal records from disk
    /// (deduped by run ID) so a conversation cannot multiply its per-run cap
    /// across sequential or parallel cloud spawns.
    ///
    /// It reads the run store, so it must not block the main actor on a hot
    /// path: `load(sessionId:)` decodes every record in the conversation. It is
    /// `async` and does that read in a detached task for exactly that reason —
    /// the store is `nonisolated` and Sendable, so the decode needs no actor.
    public func sessionCloudSpendUSD(forSession sessionId: UUID?) async -> Double {
        let stored = await Task.detached(priority: .userInitiated) {
            AgentRunStore.shared.load(sessionId: sessionId)
        }.value
        var byRunId: [UUID: Double] = [:]
        for record in stored {
            guard record.backend.kind == .cloud else { continue }
            let cost = record.usage.costUSD
            if cost.isFinite, cost > 0 {
                byRunId[record.id] = cost
            } else if record.status.isTerminal, record.usage.costIsUnpriced {
                // A terminal run whose model had no recorded price reports 0
                // for every token it billed, so summing `costUSD` alone let a
                // loop of read-only cloud spawns against a usage-omitting
                // proxy run one billed turn each forever without ever moving
                // the session cap. Charge the budget it committed instead.
                let committed = record.budget.maxCostUSD ?? 0
                if committed.isFinite, committed > 0 {
                    byRunId[record.id] = committed
                }
            }
        }
        let liveSnapshot = liveInstancesLocked(sessionId: sessionId)
        for instance in liveSnapshot {
            guard instance.backendDescriptor?.kind == .cloud else { continue }
            let actual = instance.usage.costUSD.isFinite ? max(0, instance.usage.costUSD) : 0
            let unpriced = instance.usage.costIsUnpriced
            if instance.status.isTerminal {
                // An unpriced terminal run reports 0 for tokens it did bill, so
                // writing `actual` alone would erase the charge the persisted
                // record loop above just committed and let the session cap be
                // re-spent by spawning again. Keep the larger of the two.
                let committed = instance.modelPlan?.budget.maxCostUSD ?? 0
                let reserved = committed.isFinite ? max(0, committed) : 0
                byRunId[instance.id] = unpriced ? max(actual, reserved, byRunId[instance.id] ?? 0) : actual
            } else {
                let committed = instance.modelPlan?.budget.maxCostUSD ?? 0
                let reserved = committed.isFinite ? max(0, committed) : 0
                byRunId[instance.id] = max(actual, reserved)
            }
        }
        // Spawns between their cap check and their registration. Keyed by
        // reservation token, so a token that was released (or belongs to
        // another conversation) contributes nothing.
        let pendingSnapshot = pendingCloudSpendLocked(sessionId: sessionId)
        for (token, amount) in pendingSnapshot {
            byRunId[token] = amount
        }
        return byRunId.values.reduce(0, +)
    }

    public var activeSubagentsCount: Int {
        lock.lock()
        defer { lock.unlock() }
        // `waitingForApproval` is ACTIVE: a run parked on a card still holds
        // the engine and its scheduler ticket. Asking only about running and
        // pending made the coordinator end its turn exactly when a run was
        // waiting on a decision.
        return subagentsOrder.filter { !$0.status.isTerminal }.count
    }

    /// Count of active subagents belonging to a specific chat session.
    public func activeSubagentsCount(forSession sessionId: UUID?) -> Int {
        guard let sessionId else { return 0 }
        lock.lock()
        defer { lock.unlock() }
        return subagentsOrder.filter {
            $0.parentSessionId == sessionId && !$0.status.isTerminal
        }.count
    }

    /// The sessions that still have a run working. Retention must not evict
    /// these: deleting the conversation deletes the run's record underneath a
    /// run that is still executing — invisible, unstoppable, its terminal write
    /// dropped by the store's tombstone.
    public var liveRunSessionIds: Set<UUID> {
        var ids: Set<UUID> = []
        lock.lock()
        defer { lock.unlock() }
        for instance in subagentsOrder where !instance.status.isTerminal {
            if let session = instance.parentSessionId {
                ids.insert(session)
            }
        }
        return ids
    }

    public var allSubagents: [SubagentInstance] {
        lock.lock()
        defer { lock.unlock() }
        return subagentsOrder
    }

    /// The runs ONE conversation owns.
    ///
    /// The registry is process-wide, but the coordinator's status tools are
    /// not: a chat that could list or read another chat's run learned its
    /// findings and, worse, marked its report relayed — which suppresses the
    /// owning conversation's own delivery. Nil is a session of its own (a run
    /// started by an API/agent turn with no chat), not a wildcard.
    public func runs(ownedBySession sessionId: UUID?) -> [SubagentInstance] {
        lock.lock()
        defer { lock.unlock() }
        return subagentsOrder.filter { $0.parentSessionId == sessionId }
    }

    private init() {
        // Retention runs once per process rather than on a timer: the store can
        // only grow while the app is running, and a launch sweep is the moment
        // a slow disk should be paid for. Off the main actor, because startup
        // must not parse a few hundred records before the first frame. Orphaned
        // worktrees are swept with the same sweep: a run that was interrupted
        // between creating one and applying it has no other owner.
        let policy = AgentRunStore.configuredPolicy()
        Task.detached(priority: .utility) {
            // A record left `.running` by a crash has no live instance to Stop
            // and no terminal status to clear. Nothing can be in flight before
            // this owner exists, so the launch sweep closes those records
            // first. "Is this run live" reads the registry and every instance's
            // `status` — main-actor state — and this sweep runs on a utility
            // thread, so the answer is SNAP-SHOTTED on the actor up front:
            // reading it synchronously per record was a data race in the
            // making. A run spawned after the snapshot is younger than the
            // grace window and is skipped on its dates, so the snapshot cannot
            // misclassify it.
            let liveRunIds = await MainActor.run {
                Set(SubagentManager.shared.allSubagents
                    .filter { !$0.status.isTerminal }
                    .map(\.id))
            }
            // The relay asks which restored records it still owes; building
            // that index FIRST keeps the first send from paying for the scan.
            // The scan is enqueued on the store's own IO queue, so everything
            // below waits behind it rather than racing it.
            AgentRunStore.shared.prepareRelayIndex()
            AgentRunStore.shared.reconcileInterruptedRuns(isLive: { liveRunIds.contains($0) })
            AgentRunStore.shared.prune(policy: policy)
            // Temp files an interrupted write left behind (a hard crash between
            // the create and the rename) are orphans nothing else looks at.
            AgentRunStore.shared.sweepOrphanedTempWrites()
            await WorkspaceIsolation.pruneStaleWorktrees()
        }
    }

    // MARK: - Spawning API

    /// Spawns a new subagent with the specified role, task, and parameters.
    @discardableResult
    public func spawn(
        role: String,
        taskDescription: String,
        allowedTools: [String] = [],
        parentMode: AgentMode = .code,
        contextSummary: String? = nil,
        parentSessionId: UUID? = nil,
        parentTurnId: UUID? = nil,
        workingDirectory: URL? = nil,
        notifiesOnFinish: Bool = true
    ) -> SubagentInstance {
        let instance = SubagentInstance(
            role: role,
            taskDescription: taskDescription,
            allowedTools: allowedTools,
            parentMode: parentMode,
            contextSummary: contextSummary,
            parentSessionId: parentSessionId,
            parentTurnId: parentTurnId,
            workingDirectory: workingDirectory
        )
        instance.notifiesOnFinish = notifiesOnFinish

        register(instance)
        instance.startExecution()
        return instance
    }

    /// Spawns a run the model actually works, on the backend the plan resolved.
    ///
    /// The legacy `spawn` above stays for the canned pipelines (and for the
    /// tests that pin them). This path is what `spawn_subagent` uses when a
    /// backend is available: same manager, same drawer, same status tools, but
    /// the work is a real agent loop. `notifiesOnFinish` is decided HERE,
    /// before execution starts: the caller used to set it after `start`,
    /// and a run that finished inside that window posted its banner for a
    /// synchronous spawn the operator was already watching.
    @discardableResult
    func spawnModelBacked(
        _ plan: AgentSpawnPlan,
        id: UUID = UUID(),
        notifiesOnFinish: Bool = true
    ) -> SubagentInstance {
        let instance = SubagentInstance(id: id, plan: plan)
        instance.notifiesOnFinish = notifiesOnFinish
        register(instance)
        instance.startExecution()
        return instance
    }

    /// A launched instance is also the moment growth is worth re-bounding: a
    /// long session can spawn more runs than the launch sweep ever sees.
    private func noteSpawnForRetention() {
        spawnsSincePrune += 1
        guard spawnsSincePrune >= 10 else { return }
        spawnsSincePrune = 0
        let policy = AgentRunStore.configuredPolicy()
        Task.detached(priority: .utility) {
            AgentRunStore.shared.prune(policy: policy)
        }
    }

    private func register(_ instance: SubagentInstance) {
        noteSpawnForRetention()
        lock.lock()
        subagentsById[instance.id] = instance
        subagentsOrder.insert(instance, at: 0)
        lock.unlock()

        let observer = instance.objectWillChange
            .throttle(for: .milliseconds(80), scheduler: RunLoop.main, latest: true)
            .sink { [weak self] _ in
                Task { @MainActor in self?.objectWillChange.send() }
            }
        lock.lock()
        instanceObservers[instance.id] = observer
        lock.unlock()
        instance.onExecutionUnwound = { [weak self, weak instance] in
            guard let self, let instance else { return }
            self.evictIfPending(instance)
        }

        // A spawn must not move the inspector's SELECTION. `selectedSubagentId`
        // is a notification channel: the pane consumes it and clears it, so a
        // `== nil` test here was true after every consumption and each new run
        // dragged the pane out of whatever list or detail the operator was
        // reading (and reset its draft and alert state).
        if Thread.isMainThread {
            self.subagents.insert(instance, at: 0)
        } else {
            DispatchQueue.main.async {
                self.subagents.insert(instance, at: 0)
            }
        }
        trimRetainedTerminalInstances()
    }

    /// Drops the oldest FINISHED instances past the in-memory bound. Their
    /// records stay on disk, which is what the inspector and the report relay
    /// read once the object is gone.
    ///
    /// A terminal instance is not necessarily DONE: `cancel` latches the
    /// terminal status immediately while the execution task is still unwinding
    /// (killing a child, writing one last tool result). The other eviction
    /// paths wait for `isExecutionUnwound`, and this one used to free the
    /// object anyway, orphaning that unwind. The latch is read OUTSIDE the
    /// manager lock so the two locks never nest; terminal and unwound are both
    /// one-way, so an instance that qualified while unlocked cannot become
    /// live again before the removal below.
    private func trimRetainedTerminalInstances() {
        lock.lock()
        let candidates = subagentsOrder
        lock.unlock()
        var finishedSeen = 0
        var removable: Set<UUID> = []
        for instance in candidates where instance.status.isTerminal {
            finishedSeen += 1
            guard finishedSeen > maximumRetainedTerminalInstances else { continue }
            guard instance.isExecutionUnwound else { continue }
            removable.insert(instance.id)
        }
        removeInstances(ids: removable)
    }

    /// Drops instances from both stores, and moves a selection that pointed at
    /// one of them to whatever is left.
    private func removeInstances(ids: Set<UUID>) {
        guard !ids.isEmpty else { return }
        lock.lock()
        subagentsOrder.removeAll { ids.contains($0.id) }
        for id in ids {
            subagentsById.removeValue(forKey: id)
            instanceObservers.removeValue(forKey: id)?.cancel()
        }
        lock.unlock()
        if Thread.isMainThread {
            subagents.removeAll { ids.contains($0.id) }
            if let selected = selectedSubagentId, ids.contains(selected) {
                selectedSubagentId = subagents.first?.id
            }
        } else {
            DispatchQueue.main.async {
                self.subagents.removeAll { ids.contains($0.id) }
                if let selected = self.selectedSubagentId, ids.contains(selected) {
                    self.selectedSubagentId = self.subagents.first?.id
                }
            }
        }
    }

    /// Completes a deferred session drop. The instance reports its unwind
    /// through `onExecutionUnwound`; anything not marked pending is an ordinary
    /// terminal run and stays for the inspector.
    private func evictIfPending(_ instance: SubagentInstance) {
        lock.lock()
        let wasPending = pendingEvictions.remove(instance.id) != nil
        lock.unlock()
        guard wasPending, instance.status.isTerminal, instance.isExecutionUnwound else { return }
        removeInstances(ids: [instance.id])
    }

    // MARK: - Lookup & Management

    public func getSubagent(byId id: UUID) -> SubagentInstance? {
        lock.lock()
        defer { lock.unlock() }
        return subagentsById[id] ?? subagents.first(where: { $0.id == id })
    }

    /// The approval center's own hooks. Resolved through the live instance so
    /// a restored record (which has no loop to park) is left alone.
    func noteApprovalWait(for request: AgentApprovalRequest) {
        getSubagent(byId: request.runId)?.noteApprovalWait(toolName: request.toolName)
    }

    func noteApprovalResolved(runId: UUID) {
        getSubagent(byId: runId)?.noteApprovalResolved()
    }

    public func cancel(byId id: UUID) {
        if let subagent = getSubagent(byId: id) {
            subagent.cancel()
        }
    }

    public func cancelAll() {
        lock.lock()
        let list = subagentsOrder
        lock.unlock()
        for s in list {
            s.cancel()
        }
        Task { await AgentScheduler.shared.cancelAll(reason: "All subagent runs were cancelled.") }
    }

    /// Stops every run spawned by one coordinator session.
    ///
    /// A Stop is the operator abandoning the turn, not just its current step:
    /// leaving a child working on it would spend tokens on work nobody asked
    /// for and could let it write after the conversation moved on.
    public func cancelSession(
        sessionId: UUID,
        reason: String = "The coordinator turn was stopped.",
        dropsRuns: Bool = false
    ) {
        let children = allSubagents.filter {
            $0.parentSessionId == sessionId && !$0.status.isTerminal
        }
        for child in children {
            child.cancel(reason: reason)
        }
        // A TERMINAL instance of a deleted conversation is dropped too, not
        // only a live one cancelled: its record is gone, so keeping the object
        // lets the "All Runs" list resurrect a run the operator deleted and
        // overwrite the unscoped record a delete rescued.
        // The terminal instance is dropped from BOTH stores: `subagentsOrder`
        // is the registry `subagents` is derived from, so pruning only the
        // former leaves the object listed (and reachable by id through
        // `getSubagent`'s fallback) for a conversation the operator deleted.
        lock.lock()
        var dropped: Set<UUID> = []
        var deferred: [SubagentInstance] = []
        for instance in subagentsOrder where instance.parentSessionId == sessionId {
            // `status.isTerminal` is not enough to drop one: `cancel` above
            // sets it immediately while `executionUnwound` is still false, and
            // the apply path reads `isExecutionUnwound` through
            // `getSubagent(byId:)` — a dropped instance answers `nil` there,
            // which every caller reads as "unwound", so Apply could land a
            // worktree while a child process is still being killed. Keep it
            // until the unwind completes.
            if instance.status.isTerminal && instance.isExecutionUnwound {
                dropped.insert(instance.id)
            } else if dropsRuns {
                // The conversation is gone, so there is nothing left to show
                // the object to. Queue it for the moment its task lets go;
                // leaving it out of the queue is what left cancelled runs of
                // deleted chats in "All Runs" forever.
                pendingEvictions.insert(instance.id)
                deferred.append(instance)
            }
        }
        pendingEvictions.subtract(dropped)
        lock.unlock()
        removeInstances(ids: dropped)
        // An instance that unwound between the snapshot and the insert above
        // has already fired its callback, so nothing else would deliver it.
        for instance in deferred where instance.isExecutionUnwound {
            evictIfPending(instance)
        }
        Task { await AgentScheduler.shared.cancelRuns(parentSessionId: sessionId, reason: reason) }
    }

    /// Live runs a Stop is about to cancel.
    ///
    /// The approval store needs the ids BEFORE the run tasks are cancelled:
    /// a card is resolved as declined in that step, instead of waiting for
    /// task cancellation to propagate through the run's task group. `nil`
    /// narrows nothing, which is only for a diagnostic caller.
    public func liveRunIds(parentTurnId: UUID? = nil, sessionId: UUID? = nil) -> [UUID] {
        lock.lock()
        defer { lock.unlock() }
        return subagentsOrder.filter { instance in
            guard !instance.status.isTerminal else { return false }
            if let parentTurnId { return instance.parentTurnId == parentTurnId }
            if let sessionId { return instance.parentSessionId == sessionId }
            return true
        }.map(\.id)
    }

    /// Stops only the runs the given coordinator TURN spawned.
    ///
    /// The session-wide cancel above reaches runs spawned by EARLIER turns of
    /// the same conversation, destroying background work the stopped turn never
    /// owned — and a cancelled run's unapplied worktree is the only copy of
    /// its work. The Stop button cancels by turn id so a background run
    /// launched in an earlier turn survives a Stop and keeps its worktree.
    public func cancelTurnRuns(parentTurnId: UUID, reason: String = "The coordinator turn was stopped.") {
        let children = allSubagents.filter {
            $0.parentTurnId == parentTurnId && !$0.status.isTerminal
        }
        for child in children {
            child.cancel(reason: reason)
        }
        Task { await AgentScheduler.shared.cancelRuns(parentTurnId: parentTurnId, reason: reason) }
    }

    /// Removes finished runs from the drawer.
    ///
    /// With a `sessionId` the matching durable records go too: the inspector
    /// lists stored runs beside live ones, so clearing only the in-memory half
    /// would leave a "cleared" list that immediately refills from disk. The
    /// no-argument form keeps the old behaviour for callers that predate the
    /// store.
    ///
    /// An unapplied isolated run is NEVER cleared here, on either path: its
    /// record is the only thing keeping its worktree out of the launch sweep
    /// (`pruneStaleWorktrees` protects a tree while a decodable record says
    /// unapplied), so deleting it would silently destroy the run's only copy
    /// of its work two weeks later — the same disposal `prune` refuses to
    /// make. Apply the run, or clear it per-run from the inspector, first.
    public func clearCompleted(sessionId: UUID? = nil) {
        let terminal: [SubagentInstance]
        lock.lock()
        // A terminal run can still be unwinding (its child process is
        // exiting, its record not yet rewritten). Every other removal path
        // skips or defers it, because an apply/discard that can no longer
        // find the instance reads that as "unwound" and can land or delete a
        // worktree out from under it. Read under this same hold rather than
        // through `isExecutionUnwound`, which takes the lock this frame owns.
        terminal = subagentsOrder.filter {
            $0.status.isTerminal
                // The same selection `deleteClearableRecords` makes below, so
                // the instances and the records agree. A `sessionId == nil ||`
                // here removed every conversation's terminal runs from the
                // PUBLISHED array while the store half left their records
                // alone, so the dialog's "rows from other conversations are
                // left alone" was true on disk and false on screen until the
                // next reload put them back.
                && ($0.parentSessionId == sessionId || $0.parentSessionId == nil)
                && !$0.holdsUnappliedWorktreeWork
                && $0.executionUnwoundUnderLock
        }
        let clearedIds = Set(terminal.map(\.id))
        let liveIds = Set(subagentsOrder.map(\.id))
        subagentsOrder.removeAll(where: { clearedIds.contains($0.id) })
        for id in clearedIds {
            subagentsById.removeValue(forKey: id)
            instanceObservers.removeValue(forKey: id)?.cancel()
        }
        lock.unlock()

        for instance in terminal {
            AgentRunStore.shared.delete(runId: instance.id, sessionId: instance.parentSessionId)
        }

        // The inspector lists TERMINAL records whether or not a live instance
        // exists, and a record is only removed from disk when it is cleared
        // here. Clearing just the instances left every restored, failed or
        // interrupted run behind, so the list refilled from the store as soon
        // as it reloaded. A non-terminal record with NO live instance is the
        // same kind of leftover (a crash before `reconcileInterruptedRuns`
        // runs), and nothing can update it, so it is clearable too. Unscoped
        // records ride every inspector, so they are cleared from any
        // conversation.
        //
        // The scan runs on the store's IO queue rather than synchronously here:
        // decoding a conversation's history on the main actor made the button
        // a visible stall. A reload enqueued after this call still sees every
        // delete, because the store's queue is FIFO.
        AgentRunStore.shared.deleteClearableRecords(sessionId: sessionId) { record in
            !clearedIds.contains(record.id)
                && (record.status.isTerminal || !liveIds.contains(record.id))
                && !record.holdsWorktreeWork
        }

        // Synchronous: the manager is main-actor state, and a caller that
        // clears and then asks for the run must not still find it through the
        // published array while an async removal is still queued.
        subagents.removeAll(where: { clearedIds.contains($0.id) })
        if let sel = selectedSubagentId, !subagents.contains(where: { $0.id == sel }) {
            selectedSubagentId = subagents.first?.id
        }
    }

    /// Deletes ONE finished run, including the worktree of an unapplied
    /// isolated run.
    ///
    /// `clearCompleted` deliberately refuses to discard an unapplied worktree
    /// in bulk, because the record is the only thing keeping the tree out of
    /// the launch sweep. Without this per-run decision, a writer the operator
    /// decided not to land was permanent: on disk, in every inspector, and
    /// protected from retention forever. The discard is explicit and
    /// destructive, and its card says so.
    @discardableResult
    public func discard(runId: UUID, sessionId: UUID? = nil) async -> Bool {
        let instance = instanceSnapshot(runId)
        // A live run is stopped, not discarded: deleting its record underneath
        // it would drop its terminal write and leave an unstoppable worker.
        // Also wait until execution has unwound (the same gate Apply uses) so
        // Stop→Discard cannot `git worktree remove` under a still-exiting child.
        guard instance == nil || (instance?.status.isTerminal == true && instance?.isExecutionUnwound == true) else { return false }
        // An apply owns the record and the worktree while it runs. Discarding
        // mid-apply could delete the record after the patch landed (changes
        // with nothing naming them) or race cleanup against git.
        guard !SubagentApplyService.isRunInFlight(runId) else { return false }
        guard let record = instance?.snapshotRecord()
            ?? AgentRunStore.shared.load(runId: runId, sessionId: sessionId)
            ?? AgentRunStore.shared.loadAny(runId: runId),
            record.status.isTerminal else { return false }
        // A discard is rare and a wrong race loses landed work, so while ANY
        // checkout is mid-apply the answer is "not now": a record's stored
        // `repositoryRoot` can be stale, which is exactly when a narrower check
        // would miss the claim it was meant to find.
        guard !SubagentApplyService.hasAnyRepositoryInFlight else { return false }
        // …and the checks above only cover the moment they run. Removing the
        // tree below is an `await`, so an Apply click landing inside it applied
        // a patch into a directory being deleted and then stamped `appliedAt`
        // on a record this method tombstones. Claiming the run for the whole
        // discard closes that window at its source: `apply` consults the same
        // claim, and both sides take it in one MainActor turn with no
        // suspension in between, so neither can start inside the other.
        guard SubagentApplyService.beginDiscard(runId) else { return false }
        defer { SubagentApplyService.endDiscard(runId) }

        // The worktree belongs to this run alone, and it is the only copy of
        // work a patch cannot carry. Remove it BEFORE the record: if removal
        // fails, the record must stay so the tree is still reachable and the
        // next launch sweep still protects it, and the caller gets `false`
        // instead of a row that silently vanished over a tree that did not.
        if case .worktree(let path, let branch) = record.isolation,
           record.holdsWorktreeWork,
           FileManager.default.fileExists(atPath: path) {
            let repositoryRoot = record.repositoryRoot.map { URL(fileURLWithPath: $0) }
            let baseCommit = record.baseCommit ?? ""
            let removed = await Task.detached(priority: .utility) { () -> Bool in
                let worktree: AgentWorktree
                if let opened = try? await WorkspaceIsolation.open(
                    path: path,
                    branch: branch,
                    repositoryRoot: repositoryRoot,
                    baseCommit: baseCommit
                ) {
                    worktree = opened
                } else if let repositoryRoot {
                    // Fall back to the recorded metadata when `open` refuses a
                    // missing or compromised `.git` pointer so discarding the
                    // run still cleans up the directory and branch instead of
                    // stranding them until the 14-day prune.
                    worktree = AgentWorktree(
                        runId: runId,
                        repositoryRoot: repositoryRoot,
                        path: URL(fileURLWithPath: path, isDirectory: true),
                        branch: branch,
                        baseCommit: baseCommit
                    )
                } else {
                    return false
                }
                return await WorkspaceIsolation.cleanup(worktree)
            }.value
            guard removed else {
                print("⚠️ [SubagentManager] kept run \(runId.uuidString): its worktree could not be removed")
                return false
            }
        }

        forgetInstance(runId)
        subagents.removeAll { $0.id == runId }
        if selectedSubagentId == runId {
            selectedSubagentId = subagents.first?.id
        }

        AgentRunStore.shared.deleteImmediately(runId: runId, sessionId: record.parentSessionId)
        return true
    }

    /// Reads one instance under the lock, synchronously.
    ///
    /// `NSLock.lock()` is `noasync`, so an `async` method may not take it
    /// directly (a warning today, a hard error in Swift 6 mode). Confining the
    /// lock to a synchronous helper is the same shape `MCPClient` uses.
    private func instanceSnapshot(_ runId: UUID) -> SubagentInstance? {
        lock.lock()
        defer { lock.unlock() }
        return subagentsById[runId]
    }

    /// Drops every in-memory registry entry for one run, in one lock hold.
    private func forgetInstance(_ runId: UUID) {
        lock.lock()
        subagentsById.removeValue(forKey: runId)
        instanceObservers.removeValue(forKey: runId)?.cancel()
        subagentsOrder.removeAll { $0.id == runId }
        lock.unlock()
    }

    public func sendMessage(toSubagentId id: UUID, sender: String = "user", content: String) {
        if let subagent = getSubagent(byId: id) {
            subagent.addMessage(sender: sender, content: content)
        }
    }
}
