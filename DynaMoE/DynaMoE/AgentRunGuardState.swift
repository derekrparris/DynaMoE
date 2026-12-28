//
//  AgentRunGuardState.swift
//  DynaMoE
//
//  ONE agent turn's loop-guard counters, as a value the turn carries.
//
//  Every guard below exists to stop a model that has stopped making progress:
//  the same failing call re-issued, the same query searched again, a failure
//  storm with no state change, a fetch of a host that does not exist. They
//  were twelve stored properties on `AgentHarness.shared` — one set for the
//  whole process — which was correct while `TurnStore.hasAgentTurn` admitted
//  exactly one agent turn at a time. Slice 4b lifts that limit, and the moment
//  two turns run at once a single set is not merely imprecise, it is
//  destructive: turn B's reset zeroes the streaks turn A is still accumulating,
//  so a loop these guards exist to break runs to the step cap instead.
//
//  So the state is a VALUE. A turn owns one, mutates it between steps, and
//  carries it forward; nothing is shared, so nothing can be reset out from
//  under a live turn.
//
//  Three consequences are deliberate:
//
//  1. **It is a plain value, not an observable object.** The loops mutate it
//     several times per step and read it once at the end, so publishing
//     changes from it would put the window on the hot path of every tool call
//     for no benefit.
//  2. **Mutators return the count they measure, never a verdict.** A guard
//     that decided its own verdict would have to own the LIMIT, and the limits
//     are harness settings (`failedToolCallLimit` and friends) read at the
//     moment of the decision. Keeping the numbers here and the thresholds
//     there is what lets a test drive a two-step streak against a real limit
//     without owning any settings.
//  3. **The web-search unload is reported, not performed.**
//     `webSearchDisabled` is a guard fact; removing `web_search` from the
//     loaded set is a registry mutation owned by `AgentHarness`. The state
//     records the decision and the caller applies it, so this file never
//     reaches into the tool registry.
//

import Foundation

/// The loop-guard counters belonging to ONE agent turn.
///
/// A turn starts from a fresh value (`TurnStore.begin` mints one), mutates its
/// own copy as its tools run, and hands it back. Nothing here is keyed by
/// session: the type IS the key, because the caller holds exactly one per live
/// turn and there is no second writer to key it against.
nonisolated public struct AgentRunGuardState: Equatable, Sendable {
    // MARK: - Web search loop guard

    /// Normalized query → number of times it has been issued in this turn.
    public var webSearchQueryCount: [String: Int] = [:]
    /// Total `web_search` calls in this turn.
    public var totalSearchesInRun: Int = 0
    /// Once true, `web_search` is unloaded from the prompt/grammar and every
    /// further call is a hard stop that forces a final synthesis turn.
    public var webSearchDisabled: Bool = false
    /// Action decided for the most recently executed tool call.
    ///
    /// Read by BOTH loops at the end of a step to decide whether to force a
    /// synthesis turn, so it is the one field with a consumer outside the
    /// guard's own arithmetic.
    public var lastSearchGuardAction: AgentHarness.WebSearchGuardAction = .none
    /// URLs `web_search` actually returned in this turn, newest last. Used to
    /// hand the model real sources when it starts inventing hosts.
    ///
    /// Capped here rather than at the call site: an unbounded log on a long
    /// research turn is a leak, and the guardrail only ever shows the last few.
    public var recentSearchResultURLs: [String] = []

    public static let recentSearchURLsCap = 24

    // MARK: - Degenerate tool call guard

    /// Consecutive tool calls (across steps) with empty required arguments.
    /// Counted as a failure it would end a legitimate plan turn for asking once
    /// too often, so it is its own streak.
    public var consecutiveEmptyToolCalls: Int = 0

    // MARK: - Tool failure streaks

    /// Consecutive tool calls that all FAILED and all targeted the same tool.
    /// Reset by any successful call.
    public var consecutiveFailedToolCalls: Int = 0
    /// The tool that streak is about. Optional rather than an empty string so a
    /// tool genuinely named "" cannot match the initial state.
    public var lastFailedToolName: String? = nil
    /// Failed or refused calls since the last PROGRESS: a successful call to a
    /// state-changing tool (`file_write`, `file_edit`, `git_commit`,
    /// `apply_subagent_changes`, or the first success of a `shell_run` / MCP
    /// command). A successful read or a repeated status poll is not progress,
    /// so a model that alternates failing builds with status checks still
    /// trips, while an edit → build → test cycle never does.
    public var failedToolCallsSinceProgress: Int = 0

    // MARK: - Redundant tool call guard

    /// Calls that did NOT succeed, re-issued within the turn, keyed by
    /// fingerprint. A call that succeeded is never counted: repeating a status
    /// command while a build runs is how an agent waits, not a loop.
    public var repeatedToolCallCounts: [String: Int] = [:]
    /// The highest still-valid repeat count (cleared when progress resets it).
    public var maxRepeatedToolCallCount: Int = 0
    /// Fingerprints of state-changing calls that have already succeeded in this
    /// run: `shell_run`, `mcp__*` and `apply_subagent_changes`, i.e. everything
    /// `AgentHarness.isStateChanging` covers that is not a file mutation.
    ///
    /// A state-changing call that succeeds for the FIRST time is progress (a
    /// model editing through `shell_run` must clear the counts the way a
    /// `file_edit` does), while repeating the same successful status command
    /// is not. File mutations are in `AgentHarness.mutatingToolNames` and
    /// always count as progress, so they are not stored here.
    private var successfulStateChangingFingerprints: Set<String> = []

    // MARK: - view_image budget

    /// `view_image` calls that produced a picture in this turn.
    ///
    /// Scoped to the turn for the same reason the search budget is: an image
    /// that is in the prompt stays there for every later step of THIS turn, and
    /// an image turn re-prefills from position 0, so each new picture is paid
    /// for again on every step after it. A new user message starts from zero,
    /// and the pictures an earlier turn viewed are already in its history.
    public var viewImageCount: Int = 0
    /// Source digests of the pictures `view_image` already attached in this
    /// turn (or in an earlier turn of this conversation, seeded from the
    /// persisted records), so a second `view_image` of the same file is
    /// answered with a note instead of a second copy of the same span.
    ///
    /// `view_image` attachments only: a USER attachment carries no
    /// `sourceDigest`, so a `view_image` of a file the user already attached
    /// is not recognised here and adds its own span.
    public var viewedImageDigests: [String] = []

    // MARK: - Web fetch failure guard

    /// Consecutive web-fetch attempts that failed: a `web_fetch` error, or a
    /// `shell_run` running curl/wget that exited non-zero. Models that cannot
    /// fetch an invented host invent another one ("wttr.org" → "wttr.info" →
    /// "wttri.info"), so consecutive failures are the signal to intervene.
    public var consecutiveWebFetchFailures: Int = 0

    public init() {}
}

// MARK: - Mutators

nonisolated extension AgentRunGuardState {
    /// Notes the URLs a search returned, so a later guardrail can hand the
    /// model real sources instead of letting it invent hosts.
    public mutating func noteSearchResultURLs(_ urls: [String]) {
        for url in urls where !recentSearchResultURLs.contains(url) {
            recentSearchResultURLs.append(url)
        }
        let overflow = recentSearchResultURLs.count - Self.recentSearchURLsCap
        if overflow > 0 {
            recentSearchResultURLs.removeFirst(overflow)
        }
    }

    /// Whether this turn may add another picture to its prompt.
    ///
    /// A repeat of a digest `view_image` already attached is NOT charged: the
    /// encode is cached, and the answer is a note rather than a new span. (A
    /// user attachment has no source digest, so it is not part of this check.)
    public func viewImageVerdict(
        digest: String,
        budget: Int
    ) -> ViewImageVerdict {
        if !digest.isEmpty, viewedImageDigests.contains(digest) {
            return .alreadyVisible
        }
        if viewImageCount >= budget {
            return .budgetExhausted(limit: budget)
        }
        return .allowed
    }

    /// Charges one picture to the turn's budget.
    public mutating func recordViewedImage(digest: String) {
        viewImageCount += 1
        if !digest.isEmpty { viewedImageDigests.append(digest) }
    }

    /// Feeds the consecutive-failure counter behind the fetch guardrail.
    public mutating func recordWebFetchOutcome(succeeded: Bool) {
        consecutiveWebFetchFailures = succeeded ? 0 : consecutiveWebFetchFailures + 1
    }

    /// Records whether a call carried usable arguments.
    public mutating func recordToolCallValidity(_ hadUsableArgs: Bool) {
        if hadUsableArgs {
            consecutiveEmptyToolCalls = 0
        } else {
            consecutiveEmptyToolCalls += 1
        }
    }

    /// Charges one finished call against the failure streaks.
    ///
    /// `.rejected` is the operator declining a confirmation, which the call
    /// sites have always charged as a failure: a model that keeps proposing the
    /// same rejected action should be reeled in like one whose calls error.
    /// `.withheld` is the MODE refusing before execution — it charges the
    /// no-progress failure window (a turn cannot spend its whole step allowance
    /// on calls the mode will never allow) and leaves the same-tool streak alone,
    /// because the tool did not fail, the mode declined.
    public mutating func recordToolCallOutcome(toolName: String, outcome: ToolCallOutcome) {
        switch outcome {
        case .succeeded:
            consecutiveFailedToolCalls = 0
            lastFailedToolName = nil
        case .failed:
            failedToolCallsSinceProgress += 1
            if lastFailedToolName == toolName {
                consecutiveFailedToolCalls += 1
            } else {
                consecutiveFailedToolCalls = 1
                lastFailedToolName = toolName
            }
        case .withheld:
            failedToolCallsSinceProgress += 1
        }
    }

    /// Charges one finished call against every loop counter, from its own
    /// execution status.
    ///
    /// The ONE entry point the three agent loops (both in-app ones and the
    /// subagent `HeadlessAgentLoop`) use for a call that reached the execution
    /// layer, so they cannot disagree about what a status counts as:
    ///
    ///   * `.success` is not a repeat, and a state-changing success is
    ///     progress (`recordToolCallFingerprint`).
    ///   * `.error` charges the failure streaks and bumps the call's failed
    ///     fingerprint (`recordToolCallFingerprint`).
    ///   * `.withheld` / `.rejected` never ran, so they charge the no-progress
    ///     window (the latter as a failure) and bump the fingerprint without
    ///     clearing anything (`recordWithheldToolCall`).
    public mutating func recordFinishedToolCall(
        toolName: String,
        arguments: [String: Any],
        status: ToolExecutionStatus
    ) {
        recordToolCallOutcome(toolName: toolName, outcome: status.toolCallOutcome)
        if status.didNotRun {
            recordWithheldToolCall(toolName: toolName, arguments: arguments)
        } else {
            recordToolCallFingerprint(
                toolName: toolName,
                arguments: arguments,
                outcome: status.toolCallOutcome
            )
        }
    }

    /// Charges a call rejected before execution because its required arguments
    /// were empty or its argument JSON could not be parsed.
    ///
    /// One shape in every loop: the empty-argument streak is charged, the call
    /// counts as a failure, and its fingerprint is bumped as a failed call
    /// without clearing anything (it never ran, so it changed nothing).
    public mutating func recordMalformedToolCall(toolName: String, arguments: [String: Any]) {
        recordToolCallValidity(false)
        recordFinishedToolCall(toolName: toolName, arguments: arguments, status: .error)
    }

    /// Records an executed call for the repeated-call and no-progress guards.
    ///
    /// A call that SUCCEEDED is never charged as a repeat: polling a build with
    /// the same command, or waiting on the same subagent, is how an agent waits
    /// rather than a loop. Only a call that did not succeed is counted, and a
    /// refusal routed through `recordWithheldToolCall` counts the same way.
    ///
    /// A successful state-changing call is PROGRESS and clears every count,
    /// including the no-progress failure window:
    ///
    ///   * `file_write`, `file_edit` and `git_commit` always are progress.
    ///   * `shell_run`, an `mcp__*` tool and `apply_subagent_changes` are
    ///     progress the first time that exact call succeeds in this run,
    ///     because a shell command is the one state-changing tool with no
    ///     separate file-write verb: an edit through `shell_run` must clear the
    ///     counts like a `file_edit`, while a REPEATED status poll must not.
    ///   * A read, a search or a repeated status command is not progress: it
    ///     leaves the failure window alone.
    ///
    /// - Parameter outcome: What the call did; pass the same
    ///   `ToolExecutionStatus.toolCallOutcome` the call site gave
    ///   `recordToolCallOutcome`.
    /// - Returns: how many times this exact call has failed since the last
    ///   progress (0 for a call that succeeded).
    @discardableResult
    public mutating func recordToolCallFingerprint(
        toolName: String,
        arguments: [String: Any],
        outcome: ToolCallOutcome
    ) -> Int {
        let fingerprint = AgentHarness.toolCallFingerprint(toolName: toolName, arguments: arguments)
        if outcome == .succeeded {
            let isFileMutation = AgentHarness.mutatingToolNames.contains(toolName)
            let isNewStateChange = !isFileMutation
                && AgentHarness.isStateChanging(toolName: toolName)
                && successfulStateChangingFingerprints.insert(fingerprint).inserted
            if isFileMutation || isNewStateChange {
                repeatedToolCallCounts.removeAll()
                maxRepeatedToolCallCount = 0
                failedToolCallsSinceProgress = 0
                return 0
            }
            // A shell command may have rewritten anything the model read, so a
            // re-issued read afterwards is legitimate. Drop the READ fingerprints
            // so that case cannot force synthesis. Shell fingerprints are kept:
            // an identical (or alternating) failing shell loop is the pattern
            // this guard most needs to catch, and clearing them here would reset
            // the count on every new command and never fire.
            if toolName == "shell_run" {
                dropReadFingerprints()
            }
            return 0
        }
        if toolName == "shell_run" {
            dropReadFingerprints()
        }
        return bumpFingerprint(fingerprint: fingerprint)
    }

    /// Counts an identical call that DID NOT RUN (`.withheld` or `.rejected`),
    /// without clearing any fingerprints.
    ///
    /// `recordToolCallFingerprint` clears counts when a state-changing call makes
    /// progress, because a real write can invalidate an earlier read. A withheld
    /// or rejected call changed nothing, so routing it through that method reset
    /// the repeat guard on every refusal (or dropped read fingerprints for a
    /// refused `shell_run`). Counting directly for all tool names lets the
    /// repeat limit trip on refusal loops.
    @discardableResult
    public mutating func recordWithheldToolCall(toolName: String, arguments: [String: Any]) -> Int {
        let fingerprint = AgentHarness.toolCallFingerprint(toolName: toolName, arguments: arguments)
        return bumpFingerprint(fingerprint: fingerprint)
    }

    /// Drops every fingerprint that is not the shell's own.
    ///
    /// A shell command may have rewritten anything the model read, so a
    /// re-issued read afterwards is legitimate. Shell fingerprints are kept so
    /// an identical shell command that keeps failing still accumulates.
    private mutating func dropReadFingerprints() {
        repeatedToolCallCounts = repeatedToolCallCounts.filter { $0.key.hasPrefix("shell_run|") }
        maxRepeatedToolCallCount = repeatedToolCallCounts.values.max() ?? 0
    }

    private mutating func bumpFingerprint(fingerprint: String) -> Int {
        let count = (repeatedToolCallCounts[fingerprint] ?? 0) + 1
        repeatedToolCallCounts[fingerprint] = count
        maxRepeatedToolCallCount = max(maxRepeatedToolCallCount, count)
        return count
    }
}

// MARK: - Web search loop guard logic

/// What one `view_image` call means for the turn's budget.
nonisolated public enum ViewImageVerdict: Equatable, Sendable {
    /// The picture may be added to the prompt.
    case allowed
    /// The same picture is already attached in this turn: answer with a note,
    /// add no span.
    case alreadyVisible
    /// The turn has spent its picture budget.
    case budgetExhausted(limit: Int)
}

/// What one `web_search` result means for the turn's guard state.
nonisolated public struct AgentSearchGuardVerdict: Equatable, Sendable {
    /// What the caller should tell the model, or nil when no guard fired.
    public var notice: String?
    /// True when the model kept searching past a disable and the run must end
    /// rather than continue.
    public var endsRun = false
    /// True when the guard disabled search during this call, so the caller
    /// unloads `web_search` from the loaded set. Reported, not performed: the
    /// registry belongs to `AgentHarness`.
    public var shouldUnloadSearchTool = false
    /// The action in the vocabulary the two turn loops escalate on.
    public var action: AgentHarness.WebSearchGuardAction = .none
}

nonisolated extension AgentRunGuardState {
    /// Runs after the raw `web_search` tool result is produced. Detects repeated
    /// identical queries and runaway search budgets, and decides how the turn
    /// should be escalated.
    ///
    /// - Parameter hasGroundTruth: whether the result carries verified official
    ///   vendor / `.gov` / `.edu` sources. Passed in rather than parsed here so
    ///   this file never knows what a tool payload looks like.
    public mutating func noteWebSearch(
        query: String,
        hasGroundTruth: Bool,
        searchBudgetPerRun: Int,
        searchRepeatLimit: Int
    ) -> AgentSearchGuardVerdict {
        let clean = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else {
            // An empty query never reached a search, so it must not consume the
            // budget, and the action of the PREVIOUS call must not be read as
            // this one's.
            lastSearchGuardAction = .none
            return AgentSearchGuardVerdict()
        }
        let normalized = clean.lowercased()
            .replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let issuedNow = (webSearchQueryCount[normalized] ?? 0) + 1
        webSearchQueryCount[normalized] = issuedNow
        totalSearchesInRun += 1

        var verdict = AgentSearchGuardVerdict()
        if webSearchDisabled {
            // The model kept searching after being told to stop — end the run
            // decisively.
            verdict.action = .forceSynthesis
            verdict.endsRun = true
            verdict.notice = "[guardrail] Web search is DISABLED for this task. You already have the complete set of search results in the conversation above. Do NOT issue any further tool calls. Compose your full final answer now, using only the results already gathered."
        } else if issuedNow >= searchRepeatLimit {
            webSearchDisabled = true
            verdict.shouldUnloadSearchTool = true
            verdict.action = .answerNowDirective
            verdict.notice = "[guardrail] You have already searched this exact query \(issuedNow) times in this task; re-searching cannot produce new information. Web search is now DISABLED. Produce your final answer immediately from the results already in the conversation."
        } else if totalSearchesInRun >= searchBudgetPerRun {
            webSearchDisabled = true
            verdict.shouldUnloadSearchTool = true
            verdict.action = .answerNowDirective
            verdict.notice = "[guardrail] Search budget exhausted (limit \(searchBudgetPerRun) per task). Web search is now DISABLED. Produce your final answer immediately from the results already in the conversation."
        } else if hasGroundTruth {
            verdict.action = .answerNowDirective
            verdict.notice = "[guardrail] These results include verified official vendor ground truth and are authentic and authoritative. Do not search again — compose your final answer now from them."
        }

        lastSearchGuardAction = verdict.action
        return verdict
    }
}
