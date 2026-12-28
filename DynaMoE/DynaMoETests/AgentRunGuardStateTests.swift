//
//  AgentRunGuardStateTests.swift
//  DynaMoETests
//
//  Pure-logic coverage for slice 4b of the session-concurrency plan: per-turn
//  agent guard state, which is what lets several cloud AGENT turns run at once.
//
//  Slice 4 admitted several cloud turns but held agent turns to one, because the
//  loop guards lived on `AgentHarness.shared` — twelve mutable counters describing
//  the whole process. `beginAgentSearchGuard()` zeroed them, so a second agent
//  turn's start wiped the first one's streaks and a loop the guard exists to
//  break ran to the step cap instead.
//
//  The invariants, one test each:
//
//   * two turns' states are independent — a reset of one moves nothing on the
//     other (this is the whole slice);
//   * a continuation keeps its run's streaks, because a turn's steps are ONE run;
//   * every streak counts what it says it counts (the arithmetic, moved wholesale
//     out of the harness, still agrees with the behaviour the old tests pinned);
//   * the web-search guard disables search and reports the unload rather than
//     performing it, so the registry stays the harness's to own.
//

import XCTest
@testable import DynaMoE

final class AgentRunGuardStateTests: XCTestCase {

    // MARK: - Two turns cannot move each other
    //
    // "Starting a turn does not reset another turn's streaks" is proved by the
    // STORE, in `TurnStoreGuardStateTests.testTwoLiveAgentTurnsHoldIndependentGuardState`
    // — two `begin`s on one store, then independent writes and reads. It cannot be
    // proved here: two `AgentRunGuardState` values cannot share storage, so a
    // pure-value version of that test asserts only what the type system already
    // guarantees and could never fail. What is worth pinning at this level is the
    // other half of the old bug: that a fresh state is genuinely fresh.

    /// The counter case for the search budget: two turns searching at once each
    /// get the whole per-task budget, rather than sharing one.
    func testTwoTurnsEachGetTheWholeSearchBudget() {
        var turnA = AgentRunGuardState()
        var turnB = AgentRunGuardState()
        let budget = 3, repeatLimit = 99

        for i in 0..<2 {
            _ = turnA.noteWebSearch(query: "q\(i)", hasGroundTruth: false,
                                    searchBudgetPerRun: budget, searchRepeatLimit: repeatLimit)
            _ = turnB.noteWebSearch(query: "r\(i)", hasGroundTruth: false,
                                    searchBudgetPerRun: budget, searchRepeatLimit: repeatLimit)
        }

        XCTAssertEqual(turnA.totalSearchesInRun, 2)
        XCTAssertEqual(turnB.totalSearchesInRun, 2)
        XCTAssertFalse(turnA.webSearchDisabled, "two searches is under A's own budget")
        XCTAssertFalse(turnB.webSearchDisabled, "and under B's")

        // A's third exhausts A alone (budget 3).
        let verdict = turnA.noteWebSearch(query: "q2", hasGroundTruth: false,
                                          searchBudgetPerRun: budget, searchRepeatLimit: repeatLimit)
        XCTAssertTrue(turnA.webSearchDisabled, "A exhausted its own budget")
        XCTAssertTrue(verdict.shouldUnloadSearchTool)
        XCTAssertFalse(turnB.webSearchDisabled, "B still has its whole budget")
    }

    /// Repeated-call fingerprints are per turn too: the same failing call issued
    /// once by each of two turns is one repeat each, not two against one guard.
    func testRepeatedCallCountsDoNotLeakBetweenTurns() {
        var turnA = AgentRunGuardState()
        let turnB = AgentRunGuardState()
        let command = ["command": "ls"]

        XCTAssertEqual(
            turnA.recordToolCallFingerprint(toolName: "shell_run", arguments: command, outcome: .failed),
            1
        )
        XCTAssertEqual(
            turnA.recordToolCallFingerprint(toolName: "shell_run", arguments: command, outcome: .failed),
            2
        )
        XCTAssertEqual(turnA.maxRepeatedToolCallCount, 2)

        XCTAssertEqual(turnB.maxRepeatedToolCallCount, 0, "B never saw those calls")
        XCTAssertTrue(turnB.repeatedToolCallCounts.isEmpty)
    }

    // MARK: - The streak arithmetic (moved wholesale from the harness)

    /// The same-tool failure streak that lets a turn end a run the model is
    /// burning on guaranteed errors (observed: the same unreadable `wc` path or
    /// a malformed command re-issued every step).
    func testConsecutiveFailedToolCallStreak() {
        var state = AgentRunGuardState()

        state.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        state.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        XCTAssertEqual(state.consecutiveFailedToolCalls, 2, "same-tool failures accumulate")
        XCTAssertEqual(state.failedToolCallsSinceProgress, 2, "the no-progress window counts failures too")

        state.recordToolCallOutcome(toolName: "shell_run", outcome: .succeeded)
        XCTAssertEqual(state.consecutiveFailedToolCalls, 0, "a success resets the streak")
        XCTAssertEqual(
            state.failedToolCallsSinceProgress, 2,
            "but a successful shell command is not progress and leaves the no-progress window alone"
        )

        state.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        state.recordToolCallOutcome(toolName: "web_fetch", outcome: .failed)
        XCTAssertEqual(state.consecutiveFailedToolCalls, 1, "switching tools restarts the streak")
        XCTAssertEqual(state.failedToolCallsSinceProgress, 4)
    }

    /// A withheld call charges the no-progress window and leaves the same-tool
    /// streak alone: the tool did not fail, the mode declined to run it.
    func testAWithheldCallChargesTheNoProgressWindowButNotTheStreak() {
        var state = AgentRunGuardState()
        state.recordToolCallOutcome(toolName: "file_write", outcome: .failed)
        state.recordToolCallOutcome(toolName: "file_write", outcome: .failed)
        XCTAssertEqual(state.consecutiveFailedToolCalls, 2)

        state.recordToolCallOutcome(toolName: "file_write", outcome: .withheld)
        XCTAssertEqual(state.consecutiveFailedToolCalls, 2, "the mode declining is not the tool failing")
        XCTAssertEqual(
            state.failedToolCallsSinceProgress, 3,
            "but it still spends the no-progress failure window"
        )
    }

    /// Only a call that did NOT succeed is counted as a repeat: polling a build
    /// with the same status command, or waiting on the same subagent, is how an
    /// agent waits. Identical FAILING calls are counted and cleared when a
    /// state-mutating call makes progress.
    func testRepeatedIdenticalToolCallGuard() {
        var state = AgentRunGuardState()
        let command = "wc -l /Users/me/Downloads/survey.csv"

        // A successful call is never a repeat, however often it is issued.
        for _ in 0..<10 {
            XCTAssertEqual(
                state.recordToolCallFingerprint(
                    toolName: "shell_run",
                    arguments: ["command": "tail -n 20 build.log"],
                    outcome: .succeeded
                ),
                0
            )
        }
        XCTAssertEqual(state.maxRepeatedToolCallCount, 0, "successful status polls are not repeats")

        XCTAssertEqual(
            state.recordToolCallFingerprint(toolName: "shell_run", arguments: ["command": command], outcome: .failed),
            1
        )
        XCTAssertEqual(
            state.recordToolCallFingerprint(toolName: "shell_run", arguments: ["command": command], outcome: .failed),
            2
        )
        // A case/whitespace variant is a DIFFERENT command in a shell, so it must
        // not count as the same call.
        XCTAssertEqual(
            state.recordToolCallFingerprint(
                toolName: "shell_run",
                arguments: ["command": "wc  -l   /users/me/downloads/survey.csv"],
                outcome: .failed
            ),
            1
        )
        XCTAssertEqual(
            state.recordToolCallFingerprint(toolName: "shell_run", arguments: ["command": command], outcome: .failed),
            3
        )
        XCTAssertEqual(state.maxRepeatedToolCallCount, 3)

        // A different call does not inflate the identical-call count.
        _ = state.recordToolCallFingerprint(
            toolName: "shell_run",
            arguments: ["command": "ls"],
            outcome: .failed
        )
        XCTAssertEqual(state.maxRepeatedToolCallCount, 3)

        // A successful state-mutating call is progress: a re-read after an edit is legit.
        _ = state.recordToolCallFingerprint(
            toolName: "file_edit",
            arguments: ["path": "survey.csv"],
            outcome: .succeeded
        )
        XCTAssertEqual(state.maxRepeatedToolCallCount, 0)
        XCTAssertEqual(
            state.recordToolCallFingerprint(toolName: "shell_run", arguments: ["command": command], outcome: .failed),
            1
        )
    }

    /// A shell command can rewrite what the model read, so a failed read repeated
    /// after one must not be treated as the same observation; but an identical (or
    /// alternating) failing SHELL loop must still accumulate.
    func testRepeatedToolCallGuardInvalidatesReadsAfterShellButNotShellLoops() {
        var state = AgentRunGuardState()
        let read = ["path": "survey.csv"]
        XCTAssertEqual(
            state.recordToolCallFingerprint(toolName: "file_read", arguments: read, outcome: .failed),
            1
        )
        XCTAssertEqual(
            state.recordToolCallFingerprint(toolName: "file_read", arguments: read, outcome: .failed),
            2
        )
        _ = state.recordToolCallFingerprint(
            toolName: "shell_run",
            arguments: ["command": "python3 gen.py"],
            outcome: .failed
        )
        XCTAssertEqual(
            state.recordToolCallFingerprint(toolName: "file_read", arguments: read, outcome: .failed),
            1
        )

        state = AgentRunGuardState()
        XCTAssertEqual(
            state.recordToolCallFingerprint(toolName: "shell_run", arguments: ["command": "ls"], outcome: .failed),
            1
        )
        XCTAssertEqual(
            state.recordToolCallFingerprint(toolName: "shell_run", arguments: ["command": "cat a.txt"], outcome: .failed),
            1
        )
        XCTAssertEqual(
            state.recordToolCallFingerprint(toolName: "shell_run", arguments: ["command": "ls"], outcome: .failed),
            2
        )
        XCTAssertEqual(
            state.recordToolCallFingerprint(toolName: "shell_run", arguments: ["command": "cat a.txt"], outcome: .failed),
            2
        )
        XCTAssertEqual(
            state.recordToolCallFingerprint(toolName: "shell_run", arguments: ["command": "ls"], outcome: .failed),
            3
        )
        XCTAssertEqual(
            state.recordToolCallFingerprint(toolName: "shell_run", arguments: ["command": "cat a.txt"], outcome: .failed),
            3
        )
        XCTAssertEqual(state.maxRepeatedToolCallCount, 3)
    }

    /// A withheld call is counted as a repeat WITHOUT clearing fingerprints, so a
    /// refusal loop trips the limit instead of resetting it.
    func testAWithheldCallCountsAsARepeatWithoutClearingFingerprints() {
        var state = AgentRunGuardState()
        let args = ["path": "a.swift"]
        _ = state.recordToolCallFingerprint(toolName: "file_read", arguments: args, outcome: .failed)
        _ = state.recordToolCallFingerprint(toolName: "file_read", arguments: args, outcome: .failed)
        XCTAssertEqual(state.maxRepeatedToolCallCount, 2)

        XCTAssertEqual(state.recordWithheldToolCall(toolName: "shell_run", arguments: ["command": "ls"]), 1)
        XCTAssertEqual(
            state.recordToolCallFingerprint(toolName: "file_read", arguments: args, outcome: .failed), 3,
            "a refused shell_run must not drop the read fingerprints"
        )
    }

    // MARK: - Empty-argument streak

    func testDuplicateEmptyArgumentCallsAccumulate() {
        var state = AgentRunGuardState()
        state.recordToolCallValidity(false)
        XCTAssertEqual(state.consecutiveEmptyToolCalls, 1)
        state.recordToolCallValidity(false)
        XCTAssertEqual(state.consecutiveEmptyToolCalls, 2, "two empty calls is what forces synthesis")
        state.recordToolCallValidity(true)
        XCTAssertEqual(state.consecutiveEmptyToolCalls, 0, "a usable call clears the streak")
    }

    // MARK: - Web search guard

    /// The budget disables search and REPORTS the unload; it does not reach into
    /// the registry, which belongs to the harness.
    func testTheSearchBudgetDisablesSearchAndReportsTheUnload() {
        var state = AgentRunGuardState()
        var verdict = AgentSearchGuardVerdict()
        for i in 0..<3 {
            verdict = state.noteWebSearch(
                query: "distinct query \(i)",
                hasGroundTruth: false,
                searchBudgetPerRun: 3,
                searchRepeatLimit: 99
            )
            if i < 2 {
                XCTAssertFalse(verdict.shouldUnloadSearchTool, "under budget")
                XCTAssertNil(verdict.notice)
            }
        }
        XCTAssertTrue(state.webSearchDisabled)
        XCTAssertTrue(verdict.shouldUnloadSearchTool, "the caller is told to unload, not made to")
        XCTAssertEqual(verdict.action, .answerNowDirective)
        XCTAssertNotNil(verdict.notice)
        XCTAssertFalse(verdict.endsRun, "an answer-now directive does not end the run")
    }

    /// Searching again after the disable is a hard stop.
    func testSearchingPastTheDisableEndsTheRun() {
        var state = AgentRunGuardState()
        _ = state.noteWebSearch(query: "a", hasGroundTruth: false, searchBudgetPerRun: 1, searchRepeatLimit: 99)
        XCTAssertTrue(state.webSearchDisabled)

        let verdict = state.noteWebSearch(query: "b", hasGroundTruth: false, searchBudgetPerRun: 1, searchRepeatLimit: 99)
        XCTAssertTrue(verdict.endsRun, "the model ignored the directive")
        XCTAssertEqual(verdict.action, .forceSynthesis)
        XCTAssertEqual(state.lastSearchGuardAction, .forceSynthesis)
    }

    /// An identical query trips the repeat guard before the budget does, and an
    /// empty query consumes neither.
    func testTheRepeatGuardTripsOnAnIdenticalQueryAndAnEmptyOneIsFree() {
        var state = AgentRunGuardState()
        let empty = state.noteWebSearch(query: "  ", hasGroundTruth: false, searchBudgetPerRun: 6, searchRepeatLimit: 2)
        XCTAssertNil(empty.notice)
        XCTAssertEqual(state.totalSearchesInRun, 0, "an empty query never reached a search")

        _ = state.noteWebSearch(query: "same", hasGroundTruth: false, searchBudgetPerRun: 6, searchRepeatLimit: 2)
        let second = state.noteWebSearch(query: "  SAME  ", hasGroundTruth: false, searchBudgetPerRun: 6, searchRepeatLimit: 2)
        XCTAssertEqual(second.action, .answerNowDirective, "normalized case and whitespace are the same query")
        XCTAssertTrue(state.webSearchDisabled)
    }

    /// The search-result URL log is capped, newest kept.
    func testTheSearchResultURLsAreCapped() {
        var state = AgentRunGuardState()
        state.noteSearchResultURLs((0..<40).map { "https://example.com/\($0)" })
        XCTAssertEqual(state.recentSearchResultURLs.count, AgentRunGuardState.recentSearchURLsCap)
        XCTAssertEqual(state.recentSearchResultURLs.last, "https://example.com/39", "the newest are kept")
        XCTAssertEqual(state.recentSearchResultURLs.first, "https://example.com/16")
    }
}

// MARK: - The store's side

/// What `TurnStore` has to promise now that several agent turns may be live.
@MainActor
final class TurnStoreGuardStateTests: XCTestCase {

    private let chatA = UUID()
    private let chatB = UUID()
    private let openAI = SessionActivity.Kind.cloud(providerId: "openai")
    private let anthropic = SessionActivity.Kind.cloud(providerId: "anthropic")

    /// A continuation is the NEXT STEP of one run, so the streaks it built must
    /// survive the boundary. Otherwise a model could loop one step under every
    /// limit forever.
    func testAContinuationKeepsItsRunsGuardState() {
        var store = TurnStore()
        let gen0 = store.begin(sessionId: chatA, isContinuation: false, kind: openAI, runsAgentLoop: true, agentMode: .code)

        var built = AgentRunGuardState()
        built.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        built.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        store.setGuardState(built, for: chatA, generationId: gen0)

        let gen1 = store.begin(sessionId: chatA, isContinuation: true, kind: openAI, runsAgentLoop: true, agentMode: .code)
        XCTAssertEqual(store.guardState(for: chatA, generationId: gen1).consecutiveFailedToolCalls, 2,
                       "step 1 inherits step 0's streak")
    }

    /// A continuation that WAITS for the engine keeps its streaks.
    ///
    /// The slot wait parks a record and then relaunches, and it is reachable by a
    /// CONTINUATION as well as by a fresh send. `park` used to write a default
    /// guard state, so a run that had built a streak and then queued behind
    /// another turn relaunched at zero — the "loop one step under the limit
    /// forever" hole the counters exist to close.
    func testAContinuationThatParksKeepsItsStreak() {
        var store = TurnStore()
        let gen0 = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)

        var built = AgentRunGuardState()
        built.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        built.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        built.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        store.setGuardState(built, for: chatA, generationId: gen0)

        // The turn queues behind another conversation's engine turn...
        _ = store.park(sessionId: chatA, kind: .localWeights, runsAgentLoop: true)
        // Read at the RECORD, not through `guardState(for:generationId:)`: a park
        // deliberately vouches for no generation (see
        // `testAParkCarriesTheKindOfTheTurnItStandsFor`), and the generation-keyed
        // read answers a fresh state for a record it cannot attribute. What the
        // park must not do is DROP the counters, which is what stranded them.
        XCTAssertEqual(store.record(chatA)?.guardState.consecutiveFailedToolCalls, 3,
                       "a park is never a new run, so the streaks survive the wait")
        XCTAssertNil(store.record(chatA)?.generationId, "still: a park vouches for no generation")

        // ...and relaunches as the next step of the same run.
        let gen1 = store.begin(sessionId: chatA, isContinuation: true, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        XCTAssertEqual(store.guardState(for: chatA, generationId: gen1).consecutiveFailedToolCalls, 3,
                       "the relaunched continuation still carries them")
    }

    /// A park for a conversation with no record starts from nothing rather than
    /// failing, because the fresh send that follows mints its own state anyway.
    func testAParkWithNoExistingRecordStartsClean() {
        var store = TurnStore()
        _ = store.park(sessionId: chatA, kind: .localWeights, runsAgentLoop: true)
        XCTAssertEqual(store.record(chatA)?.guardState, AgentRunGuardState())
    }

    /// A FRESH turn starts from nothing: inheriting a finished turn's streaks
    /// would charge it for calls it never made, and could end it on step 0.
    func testAFreshTurnStartsFromNothing() {
        var store = TurnStore()
        let gen0 = store.begin(sessionId: chatA, isContinuation: false, kind: openAI, runsAgentLoop: true, agentMode: .code)
        var built = AgentRunGuardState()
        built.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        built.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        store.setGuardState(built, for: chatA, generationId: gen0)
        store.end(chatA)

        let gen1 = store.begin(sessionId: chatA, isContinuation: false, kind: openAI, runsAgentLoop: true, agentMode: .code)
        XCTAssertEqual(store.guardState(for: chatA, generationId: gen1).consecutiveFailedToolCalls, 0)
    }

    /// Two live agent turns hold their own counters, which is the slice.
    func testTwoLiveAgentTurnsHoldIndependentGuardState() {
        var store = TurnStore()
        let genA = store.begin(sessionId: chatA, isContinuation: false, kind: openAI, runsAgentLoop: true, agentMode: .code)
        let genB = store.begin(sessionId: chatB, isContinuation: false, kind: anthropic, runsAgentLoop: true, agentMode: .code)
        XCTAssertTrue(store.hasAgentTurn, "both are agent turns")

        var a = AgentRunGuardState()
        a.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        a.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        a.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        store.setGuardState(a, for: chatA, generationId: genA)

        var b = AgentRunGuardState()
        b.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        store.setGuardState(b, for: chatB, generationId: genB)

        XCTAssertEqual(store.guardState(for: chatA, generationId: genA).consecutiveFailedToolCalls, 3)
        XCTAssertEqual(store.guardState(for: chatB, generationId: genB).consecutiveFailedToolCalls, 1)
        XCTAssertEqual(
            Set(store.records.filter { $0.value.runsAgentLoop }.keys),
            [chatA, chatB],
            "both conversations are driving the shared surface"
        )
    }

    /// Writing counters after the record is gone is refused, like `setTelemetry`:
    /// a step finishing after a Stop must not resurrect a turn that ended.
    func testGuardStateIsNotWrittenForAnEndedTurn() {
        var store = TurnStore()
        let gen0 = store.begin(sessionId: chatA, isContinuation: false, kind: openAI, runsAgentLoop: true, agentMode: .code)
        store.end(chatA)

        var late = AgentRunGuardState()
        late.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        store.setGuardState(late, for: chatA, generationId: gen0)

        XCTAssertEqual(store.guardState(for: chatA, generationId: gen0).consecutiveFailedToolCalls, 0)
        XCTAssertNil(store.record(chatA))
    }

    /// A SUPERSEDED turn must not write its counters into the turn that replaced
    /// it, and must not read the replacement's either.
    ///
    /// This is the case `end` does not cover. `interruptAndSendMessage` mints a
    /// replacement record for the SAME conversation before the cancelled turn's
    /// tool phase unwinds, so `records[sessionId] != nil` is still true and a
    /// presence check alone passes. The write then lands on a turn that had just
    /// been minted a fresh state and needed to keep it: it would inherit failures
    /// and repeat fingerprints it never made and could be escalated, or ended, at
    /// its first step. Reading is the same hazard mirrored — the cancelled step
    /// would accumulate the REPLACEMENT's streaks into its own and report a
    /// loop-guard escalation for a turn the operator had already abandoned.
    func testASupersededTurnCannotWriteOrReadItsReplacementsGuardState() {
        var store = TurnStore()
        let cancelled = store.begin(sessionId: chatA, isContinuation: false, kind: openAI, runsAgentLoop: true, agentMode: .code)

        var built = AgentRunGuardState()
        built.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        built.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        built.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        store.setGuardState(built, for: chatA, generationId: cancelled)

        // The operator stops that turn and sends again: a REPLACEMENT record for
        // the same conversation, minted fresh.
        let replacement = store.begin(sessionId: chatA, isContinuation: false, kind: openAI, runsAgentLoop: true, agentMode: .code)
        XCTAssertEqual(store.guardState(for: chatA, generationId: replacement), AgentRunGuardState(),
                       "a fresh send starts from nothing")

        // The cancelled step now unwinds and hands its counters back.
        store.setGuardState(built, for: chatA, generationId: cancelled)
        XCTAssertEqual(store.guardState(for: chatA, generationId: replacement), AgentRunGuardState(),
                       "the dead turn's write was refused, leaving the replacement clean")

        // And the cancelled step reading "its" counters must not see the
        // replacement's, whatever they have become.
        var replacementProgress = AgentRunGuardState()
        replacementProgress.recordToolCallOutcome(toolName: "web_fetch", outcome: .failed)
        store.setGuardState(replacementProgress, for: chatA, generationId: replacement)

        XCTAssertEqual(store.guardState(for: chatA, generationId: cancelled), AgentRunGuardState(),
                       "the dead turn reads a fresh state, not the live turn's")
        XCTAssertEqual(store.guardState(for: chatA, generationId: replacement).consecutiveFailedToolCalls, 1,
                       "the live replacement kept its own")
    }

    /// Reading a conversation the store does not name answers with a fresh state
    /// rather than creating one.
    func testReadingGuardStateForAnUnknownConversationIsInert() {
        let store = TurnStore()
        XCTAssertEqual(store.guardState(for: chatA, generationId: 1), AgentRunGuardState())
        XCTAssertNil(store.record(chatA), "the read created nothing")
    }

    // MARK: - A differing mode no longer conflicts

    /// Two agent turns in the same mode are admitted beside each other.
    func testTwoAgentTurnsInTheSameModeAreAdmitted() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: openAI,
                        runsAgentLoop: true, agentMode: .plan)
        XCTAssertEqual(
            store.sendGateVerdict(
                for: TurnAdmission(kind: .cloud(providerId: "anthropic"), runsAgentLoop: true),
                sessionId: chatB
            ),
            .allowed
        )
    }

    /// A DIFFERENT mode is admitted too. The exclusion existed because
    /// `activeMode`, plan mode's armed tools and the grammar registry were one
    /// process-global surface; slice 5b made the loaded set per turn and made
    /// the registry rebuild defer under a live neighbour, so the gate has no
    /// mode term any more.
    func testAnAgentTurnInAnotherModeIsAdmitted() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: openAI,
                        runsAgentLoop: true, agentMode: .plan)
        XCTAssertEqual(
            store.sendGateVerdict(
                for: TurnAdmission(kind: .cloud(providerId: "anthropic"), runsAgentLoop: true),
                sessionId: chatB
            ),
            .allowed
        )
    }

    /// A plain-chat turn beside an agent turn is admitted, as it always was.
    func testAPlainChatTurnBesideAnAgentTurnIsAdmitted() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: openAI,
                        runsAgentLoop: true, agentMode: .plan)
        _ = store.begin(sessionId: chatB, isContinuation: false, kind: anthropic,
                        runsAgentLoop: false, agentMode: .code)
        XCTAssertEqual(
            store.sendGateVerdict(
                for: TurnAdmission(kind: .cloud(providerId: "anthropic"), runsAgentLoop: false),
                sessionId: UUID()
            ),
            .allowed
        )
    }

    /// A parked agent send still locks its OWN conversation's mode for the
    /// whole wait, even though it no longer blocks a neighbour's send.
    func testAParkedAgentSendLocksItsOwnConversationsMode() {
        var store = TurnStore()
        _ = store.park(sessionId: chatA, kind: .localWeights, runsAgentLoop: true)
        XCTAssertTrue(store.modeChangeLocked(for: chatA))
        XCTAssertFalse(store.modeChangeLocked(for: chatB))
    }
}
