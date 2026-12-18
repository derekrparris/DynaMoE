//
//  AgentRunGuardState.swift
//  DynaMoE
//
//  ONE agent turn's loop-guard counters, as a value the turn carries.
//
//  Every guard below exists to stop a model that has stopped making progress:
//  the same failing call re-issued, the same query searched again, the same
//  read repeated, a fetch of a host that does not exist. They were twelve
//  stored properties on `AgentHarness.shared` — one set for the whole process —
//  which was correct while `TurnStore.hasAgentTurn` admitted exactly one agent
//  turn at a time. Slice 4b lifts that limit, and the moment two turns run at
//  once a single set is not merely imprecise, it is destructive: turn B's
//  reset zeroes the streaks turn A is still accumulating, so a loop these
//  guards exist to break runs to the step cap instead.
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
//     there is what lets a test drive a two-step streak against a limit of
//     four without owning any settings.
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
    public var consecutiveFailedToolCalls: Int = 0
    /// The tool that streak is about. Optional rather than an empty string so a
    /// tool genuinely named "" cannot match the initial state.
    public var lastFailedToolName: String? = nil
    /// ALL failed calls in the turn, regardless of interspersed successes: a
    /// model can thrash with a success every few steps, so the consecutive
    /// streak alone never trips.
    public var totalFailedToolCalls: Int = 0

    // MARK: - Redundant tool call guard

    /// Identical calls re-issued within the turn, keyed by fingerprint.
    public var repeatedToolCallCounts: [String: Int] = [:]
    /// The highest still-valid repeat count (cleared when a mutation resets it).
    public var maxRepeatedToolCallCount: Int = 0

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
    /// `.withheld` is the MODE refusing before execution — it charges the total
    /// budget (a turn cannot spend its whole step allowance on calls the mode
    /// will never allow) and leaves the same-tool streak alone, because the
    /// tool did not fail, the mode declined.
    public mutating func recordToolCallOutcome(toolName: String, outcome: ToolCallOutcome) {
        switch outcome {
        case .succeeded:
            consecutiveFailedToolCalls = 0
            lastFailedToolName = nil
        case .failed:
            totalFailedToolCalls += 1
            if lastFailedToolName == toolName {
                consecutiveFailedToolCalls += 1
            } else {
                consecutiveFailedToolCalls = 1
                lastFailedToolName = toolName
            }
        case .withheld:
            totalFailedToolCalls += 1
        }
    }

    /// Records an executed call and returns how many times this exact call has
    /// now run since the last state-mutating tool. Callers escalate when the
    /// returned count (or `maxRepeatedToolCallCount`) reaches
    /// `AgentHarness.repeatedToolCallLimit`.
    @discardableResult
    public mutating func recordToolCallFingerprint(toolName: String, arguments: [String: Any]) -> Int {
        if AgentHarness.mutatingToolNames.contains(toolName) {
            repeatedToolCallCounts.removeAll()
            maxRepeatedToolCallCount = 0
            return 0
        }
        // A shell command may have rewritten anything the model read, so a
        // re-issued read afterwards is legitimate. Drop the READ fingerprints so
        // that case cannot force synthesis. Shell fingerprints are kept: an
        // identical (or alternating) shell loop is the pattern this guard most
        // needs to catch, and clearing them here would reset the count on every
        // new command and never fire.
        if toolName == "shell_run" {
            repeatedToolCallCounts = repeatedToolCallCounts.filter { $0.key.hasPrefix("shell_run|") }
            maxRepeatedToolCallCount = repeatedToolCallCounts.values.max() ?? 0
        }
        return bumpFingerprint(toolName: toolName, arguments: arguments)
    }

    /// Counts an identical call that DID NOT RUN (`.withheld` or `.rejected`),
    /// without clearing any fingerprints.
    ///
    /// `recordToolCallFingerprint` clears counts when a mutating tool or
    /// `shell_run` executes, because a real write can invalidate an earlier
    /// read. A withheld or rejected call changed nothing, so routing it through
    /// that method reset the repeat guard on every refusal (or dropped read
    /// fingerprints for a refused `shell_run`). Counting directly for all tool
    /// names lets the repeat limit trip on refusal loops.
    @discardableResult
    public mutating func recordWithheldToolCall(toolName: String, arguments: [String: Any]) -> Int {
        bumpFingerprint(toolName: toolName, arguments: arguments)
    }

    private mutating func bumpFingerprint(toolName: String, arguments: [String: Any]) -> Int {
        let fingerprint = AgentHarness.toolCallFingerprint(toolName: toolName, arguments: arguments)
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
