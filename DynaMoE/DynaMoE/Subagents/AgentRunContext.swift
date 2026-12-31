//
//  AgentRunContext.swift
//  DynaMoE
//
//  Per-run tool scope, mode, workspace and approval policy. See SUBAGENTS.md §7.
//

import Foundation

final class AgentRunContext {
    nonisolated let runId: UUID
    /// The run's own id, used as its backend session. Not the conversation.
    nonisolated let sessionId: UUID
    /// The coordinator turn/session that spawned this run, kept for the record
    /// and for a delegation record that has to name its parent. Deliberately
    /// NOT what tools execute under: a run is its own session, and handing a
    /// tool the coordinator's identity would let it read and write the
    /// coordinator's session-scoped state (todos, notes, the session log)
    /// through a run that is supposed to be isolated from it.
    nonisolated let parentTurnId: UUID?
    nonisolated let parentSessionId: UUID?
    nonisolated let allowedTools: Set<String>
    nonisolated let mode: AgentMode
    nonisolated let workingDirectory: URL
    nonisolated let approvalPolicy: AgentApprovalPolicy
    let harness: AgentHarness
    /// This RUN's loop-guard counters.
    ///
    /// Guarded by `guardLock` because a run's tool calls can be issued from more
    /// than one place and the class is not actor-isolated: the same reason the
    /// harness's own counters needed a lock before they were per-turn. A run is
    /// its own turn in every other respect (`sessionId` is the run id, and it
    /// spawns no children), so it owns one state and no coordinator turn can
    /// touch it.
    private var guardState = AgentRunGuardState()
    private let guardLock = NSLock()

    init(
        runId: UUID,
        sessionId: UUID,
        parentTurnId: UUID? = nil,
        parentSessionId: UUID? = nil,
        allowedTools: Set<String>,
        mode: AgentMode,
        workingDirectory: URL,
        approvalPolicy: AgentApprovalPolicy,
        harness: AgentHarness
    ) {
        self.runId = runId
        self.sessionId = sessionId
        self.parentTurnId = parentTurnId
        self.parentSessionId = parentSessionId
        self.allowedTools = allowedTools
        self.mode = mode
        self.workingDirectory = workingDirectory
        self.approvalPolicy = approvalPolicy
        self.harness = harness
    }

    static func make(
        runId: UUID,
        sessionId: UUID,
        parentTurnId: UUID? = nil,
        parentSessionId: UUID? = nil,
        toolNames: [String],
        workingDirectory: URL,
        mode: AgentMode,
        approvalPolicy: AgentApprovalPolicy,
        workspaceIsolated: Bool,
        workspaceRepositoryRoot: URL? = nil,
        workspaceBranch: String? = nil,
        contextWindow: Int? = nil,
        approvalHandler: (@Sendable (AgentApprovalRequest) async -> Bool)?
    ) throws -> AgentRunContext {
        let harness = AgentHarness.makeRunScoped()
        // The operator's Max Tool Output setting, clamped to a share of the
        // window of the model serving THIS run (the caller passes the cloud
        // provider's recorded window for a cloud run, or the local engine's
        // provisioned context for a local weights run). Nil leaves the setting
        // untouched -- a cloud run must never be clamped to whatever local
        // checkpoint happens to sit in `CompletionEngine.shared`.
        let configuredOutputTokens = UserDefaults.standard.object(
            forKey: "dynamoe_max_tool_output_length"
        ) as? Int ?? harness.maxToolOutputLength
        harness.maxToolOutputLength = AgentHarness.effectiveToolOutputTokenBudget(
            configured: configuredOutputTokens,
            contextWindow: contextWindow
        )
        try harness.configureRunScope(
            runId: runId,
            toolNames: toolNames,
            workingDirectory: workingDirectory,
            mode: mode,
            approvalPolicy: approvalPolicy,
            workspaceIsolated: workspaceIsolated,
            workspaceRepositoryRoot: workspaceRepositoryRoot,
            workspaceBranch: workspaceBranch,
            approvalHandler: approvalHandler
        )
        return AgentRunContext(
            runId: runId,
            sessionId: sessionId,
            parentTurnId: parentTurnId,
            parentSessionId: parentSessionId,
            allowedTools: Set(toolNames),
            mode: mode,
            workingDirectory: workingDirectory,
            approvalPolicy: approvalPolicy,
            harness: harness
        )
    }

    func toolDefinitions() -> [ToolDefinition] {
        harness.availableToolDefinitions(mode: mode)
    }

    func execute(_ call: AgentToolCall) async -> (resultJSON: String, record: ToolCallRecord, isCompleted: Bool) {
        // A run stopped between the model's call and this execution must not
        // perform it. The cancellation lands here as a cancelled task, and the
        // honest answer is a refused call the transcript records — not work
        // done for a run the operator has already abandoned.
        //
        // Returned before the guard state is read: a call that never ran
        // observed nothing, and `noteToolOutcome` charges the refusal itself.
        if Task.isCancelled {
            let error = "This run was stopped before '\(call.name)' could run."
            let json = AgentHarness.toolErrorJSON(tool: call.name, error: error)
            let record = ToolCallRecord(
                name: call.name,
                arguments: call.arguments.mapValues { String(describing: $0) },
                rawArguments: call.rawArguments,
                // WITHHELD, not `.rejected`: nothing ran and the user declined
                // nothing. `.rejected` counts as a failure and charges the
                // same-tool failure streak, so a Stop landing here would be
                // blamed on the model.
                status: .withheld,
                output: AgentHarness.renderToolResultForModel(json),
                error: error
            )
            return (json, record, false)
        }
        // The run's OWN counters travel with the call and come back with it: a
        // `web_search` or `web_fetch` moves them, and dropping the answer would
        // lose the streak that exists to stop this run looping.
        let outcome = await harness.executeTool(
            // The run's OWN identity, not the coordinator's: `sessionId` is the
            // run id (see the property above), and no turn id is passed because
            // the run has no coordinator turn of its own to stamp. Nested spawn
            // is forbidden, so nothing here needs the parent's identity.
            call: call.parsedCall,
            workingDirectory: workingDirectory,
            maxOutputLength: nil,
            mode: mode,
            sessionId: sessionId,
            guardState: currentGuardState()
        )
        // Straight assignment, not a read-modify-write: the state came back from
        // the call and REPLACES what is stored, so there is nothing to lose.
        //
        // An earlier version claimed the two were one atomic operation. They are
        // not, and could not be — the lock cannot be held across the `await`
        // above. What the lock actually buys is that the store and the load are
        // each atomic, so a concurrent reader never sees a torn value; the
        // surviving interleaving is last-writer-wins between two calls that were
        // already in flight. That is benign here in a way it was not for the
        // counters: the guards only ever tighten a loop, and a run's own tool
        // calls are issued from its single step loop, so two in flight is not a
        // shape this class produces.
        //
        // VERIFIED, because "not a shape this class produces" is a claim about
        // two other files and a review asked for it to be checked rather than
        // asserted. `HeadlessAgentLoop` is this class's only caller, and it
        // dispatches a step's calls from a plain `for (offset, call) in
        // turn.calls.enumerated()` loop that awaits `runTool` before the next
        // iteration — there is no task group around it. The cloud loop in
        // `ContentView` is serial for the same reason, and its `responseSlots`
        // array is index-keyed to preserve the model's call ORDER, not to
        // collect parallel results. So at most one `execute` is ever in flight
        // for a run, and the interleaving above needs two runs sharing a
        // context — which cannot happen, since a context is built per run.
        storeGuardState(outcome.guardState)
        return (outcome.resultJSON, outcome.record, outcome.isCompleted)
    }

    /// This run's guard counters, for a caller that has to read them.
    ///
    /// The run is its own turn in every respect that matters here — `sessionId`
    /// is the run id and it spawns no children — so these are the only counters
    /// that describe it. See `AgentRunGuardState`.
    ///
    /// Synchronous on purpose: `NSLock` may not be locked from an asynchronous
    /// context, so every lock/unlock pair lives in a helper like this one and the
    /// `await`s stay outside it.
    private func currentGuardState() -> AgentRunGuardState {
        guardLock.withLock { guardState }
    }

    private func storeGuardState(_ updated: AgentRunGuardState) {
        guardLock.withLock { guardState = updated }
    }

    private func mutateGuardState(_ body: (inout AgentRunGuardState) -> Void) {
        guardLock.withLock { body(&guardState) }
    }

    func noteToolOutcome(_ record: ToolCallRecord, call: AgentToolCall) {
        mutateGuardState { state in
            // A malformed or empty-argument call is a degenerate scaffold, not a
            // failed task. Counted here so the shared loop-guard verdict can
            // stop a run that keeps emitting them, the same way the in-app
            // loops do.
            let hadUsableArguments = !call.argumentsMalformed
                && !AgentHarness.hasEmptyRequiredArguments(
                    toolName: call.name,
                    arguments: call.arguments,
                    harness: harness
                )
            state.recordToolCallValidity(hadUsableArguments)
            // The same per-status rule the in-app loops apply: a call that
            // never ran counts as a refused repeat without clearing anything
            // (`ToolExecutionStatus.didNotRun`), and one that ran charges its
            // own outcome and fingerprint.
            state.recordFinishedToolCall(
                toolName: record.name,
                arguments: call.arguments,
                status: record.status
            )
        }
    }

    /// Why the loop guards should end this run, or nil while it may continue.
    ///
    /// The LIMITS are the harness's settings and the COUNTS are this run's own;
    /// the shared `ToolLoopGuardPolicy` rule is applied here so this loop and
    /// the two in-app loops cannot disagree.
    func trippedGuard() -> String? {
        currentGuardState().tripReason(limits: harness.loopGuardLimits)
    }
}
