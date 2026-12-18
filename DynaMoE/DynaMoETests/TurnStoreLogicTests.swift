//
//  TurnStoreLogicTests.swift
//  DynaMoETests
//
//  Pure-logic coverage for the per-conversation turn store.
//
//  The store exists so the window's turn facts stop being single-slot globals.
//  Its invariants are exactly the ones that make the refactor a refactor, so
//  they are worth pinning without a window, an engine or a model: every case
//  here is a state machine over `TurnStore` and costs nothing to run.
//

import XCTest
@testable import DynaMoE

@MainActor
final class TurnStoreLogicTests: XCTestCase {

    private let chatA = UUID()
    private let chatB = UUID()

    // MARK: - Ownership

    /// The predicate a superseded task relies on: once the record is gone the
    /// old generation owns nothing, and it says so for the SESSION it named
    /// rather than for the window.
    func testATurnStopsOwningItsSessionOnceItEnds() {
        var store = TurnStore()
        let id = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        XCTAssertTrue(store.ownsTurn(sessionId: chatA, generationId: id))

        store.end(chatA)
        XCTAssertFalse(store.ownsTurn(sessionId: chatA, generationId: id))
        XCTAssertFalse(store.isGenerating)
    }

    /// An id that has moved to another conversation's record is not the other
    /// turn's to touch. Keying by id alone was exact only while the window could
    /// hold one generation.
    func testAnIdDoesNotCarryAcrossSessions() {
        var store = TurnStore()
        let idA = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        _ = store.begin(sessionId: chatB, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)

        XCTAssertTrue(store.ownsTurn(sessionId: chatA, generationId: idA))
        XCTAssertFalse(store.ownsTurn(sessionId: chatB, generationId: idA))
    }

    func testANilSessionOwnsNothing() {
        var store = TurnStore()
        let id = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        XCTAssertFalse(store.ownsTurn(sessionId: nil, generationId: id))
    }

    /// Ids never repeat, whoever asks: that is the one fact the counter keeps
    /// global on purpose.
    func testEveryBeginMintsAFreshId() {
        var store = TurnStore()
        var seen: Set<UInt64> = []
        for _ in 0..<8 {
            seen.insert(store.begin(sessionId: UUID(), isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code))
        }
        XCTAssertEqual(seen.count, 8)
    }

    // MARK: - Continuations

    /// A continuation re-asserts the record its own step already has, and keeps
    /// the task handle so a Stop BETWEEN two steps still reaches the turn.
    func testAContinuationKeepsTheTaskHandleForAStopBetweenSteps() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        let handle = Task<Void, Never> {}
        store.setTask(handle, for: chatA)
        store.setEngineTurnId(42, for: chatA)

        _ = store.begin(sessionId: chatA, isContinuation: true, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        XCTAssertNotNil(store.record(chatA)?.task)
        XCTAssertEqual(store.record(chatA)?.engineTurnId, 42)
    }

    /// A FRESH turn must not inherit anything. A record stranded by an abandoned
    /// relaunch would otherwise hand its finished handle to the next send, which
    /// is the shape that made the old flag unreleasable.
    func testAFreshTurnInheritsNothing() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        store.setTask(Task<Void, Never> {}, for: chatA)
        store.setEngineTurnId(7, for: chatA)

        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        XCTAssertNil(store.record(chatA)?.task)
        XCTAssertNil(store.record(chatA)?.engineTurnId)
    }

    // MARK: - Parking

    /// The park is what keeps the send gate shut and the Stop control drawn for
    /// a send that is only WAITING. It must carry no generation id, or a step
    /// still unwinding from the turn that deferred would read the wait as
    /// ownership of its own state.
    func testAParkVouchesForNoGeneration() {
        var store = TurnStore()
        let previous = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        _ = store.park(sessionId: chatA, kind: .localWeights, runsAgentLoop: true, agentMode: .code)

        XCTAssertTrue(store.isGenerating)
        XCTAssertNil(store.record(chatA)?.generationId)
        XCTAssertNil(store.record(chatA)?.task)
        XCTAssertEqual(store.record(chatA)?.isQueued, true)
        XCTAssertFalse(store.ownsTurn(sessionId: chatA, generationId: previous))
    }

    /// A park replaces the deferring step's own record, task handle included.
    /// Guarding on `task == nil` made the park a no-op for exactly the case that
    /// needed it: the record kept the old generation id and `isQueued == false`,
    /// so an abandoned relaunch could never end it and every composer refused
    /// sends over a finished task.
    func testAParkReplacesTheDeferringStepsOwnRecord() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: true, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        store.setTask(Task<Void, Never> {}, for: chatA)

        _ = store.park(sessionId: chatA, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        XCTAssertNil(store.record(chatA)?.task)
        XCTAssertEqual(store.record(chatA)?.isQueued, true)
    }

    /// The regression this token exists for. A preemption retry that loses its
    /// claim re-enters the slot wait from INSIDE the outer task, which parks
    /// again and registers its own wait; the outer task then unwinds. Clearing
    /// by state alone let the outer exit blank the inner wait's record, which
    /// reopened the send gate and dropped the Stop control for the rest of that
    /// wait — and the second send it accepted raced the queued one.
    func testAnOuterParkCannotEndTheInnerWaitItPreceded() {
        var store = TurnStore()
        let outerToken = store.park(sessionId: chatA, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        let innerToken = store.park(sessionId: chatA, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        XCTAssertNotEqual(outerToken, innerToken)

        XCTAssertFalse(store.endPark(sessionId: chatA, token: outerToken))
        XCTAssertEqual(store.record(chatA)?.parkToken, innerToken, "the inner wait is still queued")
        XCTAssertTrue(store.isGenerating, "so the send gate is still shut")

        XCTAssertTrue(store.endPark(sessionId: chatA, token: innerToken))
        XCTAssertNil(store.record(chatA))
        XCTAssertFalse(store.isGenerating)
    }

    /// Ending a park must not blank a record that has since LAUNCHED: the
    /// retry republished the session and installed a real turn.
    func testAParkCannotEndALaunchedTurn() {
        var store = TurnStore()
        let token = store.park(sessionId: chatA, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        let launched = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)

        XCTAssertFalse(store.endPark(sessionId: chatA, token: token))
        XCTAssertEqual(store.record(chatA)?.generationId, launched)
    }

    /// A park that never launched is ended by its own token, and takes its
    /// sidebar row with it (the row's owner is `ContentView.endTurn`; here the
    /// store's half is that nothing is left claiming the session).
    func testASingleParkEndsOnItsOwnToken() {
        var store = TurnStore()
        let token = store.park(sessionId: chatA, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        XCTAssertTrue(store.endPark(sessionId: chatA, token: token))
        XCTAssertNil(store.record(chatA))
        XCTAssertFalse(store.isGenerating)
    }

    // MARK: - Identity lifetime

    /// The identity OUTLIVES the turn it was minted for: a continuation arriving
    /// after the record is gone still carries its turn id, which is what scopes a
    /// Stop to the runs THIS turn spawned instead of an earlier turn's.
    func testAnIdentitySurvivesTheTurnThatMintedIt() {
        var store = TurnStore()
        let turnId = UUID()
        store.beginIdentity(sessionId: chatA, agentTurnId: turnId)
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)

        store.end(chatA)
        XCTAssertEqual(store.identity(chatA)?.agentTurnId, turnId)
    }

    /// ...but its MODE does not. The turn is over, so a continuation that somehow
    /// arrives afterwards must not inherit a mode from it; the next send resolves
    /// a fresh one at step 0.
    func testEndingATurnDropsItsModeAndKeepsItsIdentity() {
        var store = TurnStore()
        let turnId = UUID()
        store.beginIdentity(sessionId: chatA, agentTurnId: turnId)
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        store.setMode(.plan, for: chatA)

        store.end(chatA)
        XCTAssertNil(store.mode(chatA))
        XCTAssertEqual(store.identity(chatA)?.agentTurnId, turnId)
    }

    /// A DELETED conversation has no continuations left to serve, so nothing of
    /// it survives. An identity per conversation ever generated in is a leak the
    /// single-slot version could not have had.
    func testForgetPurgesEverythingHeldForADeletedConversation() {
        var store = TurnStore()
        store.beginIdentity(sessionId: chatA, agentTurnId: UUID())
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        store.setMode(.plan, for: chatA)

        store.forget(chatA)
        XCTAssertNil(store.identity(chatA))
        XCTAssertNil(store.record(chatA))
        XCTAssertFalse(store.knownSessionIds.contains(chatA))
    }

    /// Deleting chat A must not disturb chat B's turn.
    func testForgettingOneConversationLeavesTheOthersTurn() {
        var store = TurnStore()
        let b = store.begin(sessionId: chatB, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)

        store.forget(chatA)
        XCTAssertTrue(store.ownsTurn(sessionId: chatB, generationId: b))
        XCTAssertEqual(store.liveSessionIds, [chatB])
    }

    /// A continuation carries the identity it was minted with; a fresh send
    /// replaces it.
    func testContinuationsCarryTheIdentityAndFreshSendsReplaceIt() {
        var store = TurnStore()
        let first = store.continueIdentity(sessionId: chatA, isContinuation: false)
        XCTAssertEqual(store.continueIdentity(sessionId: chatA, isContinuation: true), first)

        let fresh = store.continueIdentity(sessionId: chatA, isContinuation: false)
        XCTAssertNotEqual(fresh, first)
        XCTAssertEqual(store.identity(chatA)?.agentTurnId, fresh)
    }

    // MARK: - Questions the window asks

    func testIsGeneratingTracksRecordsNotAssignments() {
        var store = TurnStore()
        XCTAssertFalse(store.isGenerating)
        XCTAssertTrue(store.liveSessionIds.isEmpty)

        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        XCTAssertTrue(store.isGenerating)
        XCTAssertEqual(store.liveSessionIds, [chatA])

        store.end(chatA)
        XCTAssertFalse(store.isGenerating)
        XCTAssertTrue(store.liveSessionIds.isEmpty)
    }

    /// The single-valued `liveSessionId` this file used to pin is gone on
    /// purpose: with several turns live, "the live one" is not a question with
    /// an answer, and the paths that need a specific turn ask for it. The
    /// engine's holder is the one such question, and it must name the engine's
    /// turn even when a later record exists — map order would otherwise decide.
    func testTheEngineHolderIsNamedByTheEngineNotByInsertionOrder() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        _ = store.begin(sessionId: chatB, isContinuation: false, kind: .cloud(providerId: "openai"), runsAgentLoop: false, agentMode: .code)

        XCTAssertEqual(store.engineSessionId, chatA)
        XCTAssertEqual(store.engineSessionIds, [chatA])

        store.end(chatA)
        XCTAssertNil(store.engineSessionId, "a cloud turn is not a fallback for it")
        XCTAssertTrue(store.isGenerating)
    }

    /// Retention and the sidebar reconcile ask which conversations a turn names.
    /// A park names one, so its conversation cannot be evicted out from under the
    /// wait.
    func testLiveSessionIdsIncludesParkedWaits() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        _ = store.park(sessionId: chatB, kind: .localWeights, runsAgentLoop: true, agentMode: .code)

        XCTAssertEqual(store.liveSessionIds, [chatA, chatB])
        XCTAssertEqual(Set(store.parkedSessionIds), [chatB])
    }

    /// `hasLiveTask` answers "does a turn have a task driving it", and a park
    /// must not pretend to. That is not what holds the mode lock — a park keeps
    /// `isGenerating` true, and that is the term the lock leans on — so this
    /// case pins the field's own meaning rather than a gate's behaviour.
    func testHasLiveTaskIgnoresParksAndFinishedSteps() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        XCTAssertFalse(store.hasLiveTask)

        store.setTask(Task<Void, Never> {}, for: chatA)
        XCTAssertTrue(store.hasLiveTask)

        _ = store.park(sessionId: chatB, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        XCTAssertTrue(store.hasLiveTask, "chat A's task still counts")

        store.end(chatA)
        XCTAssertFalse(store.hasLiveTask)
    }

    // MARK: - A differing mode is admitted beside a live agent turn

    /// The send gate has NO mode term any more. A differing agent mode used to
    /// be refused because `activeMode`, plan mode's armed tools and the grammar
    /// registry were one process-global surface; slice 5b made the loaded set
    /// per turn and made the registry rebuild defer under a live neighbour, so
    /// a plan send beside a code turn is admitted.
    func testADifferingAgentModeIsAdmittedBesideALiveAgentTurn() {
        var store = TurnStore()
        let planTurn = UUID()
        _ = store.begin(sessionId: planTurn, isContinuation: false, kind: .localWeights,
                        runsAgentLoop: true, agentMode: .plan)
        let cloud = TurnAdmission(kind: .cloud(providerId: "synthetic"), runsAgentLoop: true)

        XCTAssertEqual(
            store.sendGateVerdict(for: cloud, sessionId: UUID()),
            .allowed,
            "a code send is admitted beside a live plan agent turn"
        )
        // And the mirror: a plan send beside a code turn is admitted too.
        store.end(planTurn)
        let codeTurn = UUID()
        _ = store.begin(sessionId: codeTurn, isContinuation: false, kind: .localWeights,
                        runsAgentLoop: true, agentMode: .code)
        XCTAssertEqual(
            store.sendGateVerdict(for: cloud, sessionId: UUID()),
            .allowed
        )
    }

    // MARK: - The mode-change lock is per conversation

    /// The mode belongs to the CONVERSATION: a live turn in chat A locks A's
    /// mode and nothing else. This is the defect the Plan pill's window-wide
    /// predicate caused — an idle chat could not enter Plan Mode while any
    /// other chat generated.
    func testALiveTurnLocksOnlyItsOwnConversationsMode() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights,
                        runsAgentLoop: true, agentMode: .code)

        XCTAssertTrue(store.modeChangeLocked(for: chatA), "its own turn locks it")
        XCTAssertFalse(store.modeChangeLocked(for: chatB), "a neighbour's turn does not")
        XCTAssertFalse(store.modeChangeLocked(for: nil), "no conversation, no lock")

        store.end(chatA)
        XCTAssertFalse(store.modeChangeLocked(for: chatA), "ending the turn releases it")
    }

    /// A parked send has already recorded its mode and will assert it the
    /// moment it launches, so it locks its own conversation for the whole wait.
    func testAParkedSendLocksItsOwnConversationsMode() {
        var store = TurnStore()
        _ = store.park(sessionId: chatA, kind: .localWeights, runsAgentLoop: true, agentMode: .plan)

        XCTAssertTrue(store.modeChangeLocked(for: chatA))
        XCTAssertFalse(store.modeChangeLocked(for: chatB))
    }

    // MARK: - The sampling snapshot

    /// The defect this field exists to close: a turn's settings must survive a
    /// profile written to the window BETWEEN two of its steps.
    ///
    /// `applyProfile` writes the composer's `@State` on SELECTION, so selecting a
    /// cloud chat while a local agent turn streams overwrote the temperature,
    /// penalties and system prompt its next step re-encoded with. The window's
    /// values are shared; the record's are the turn's.
    func testAContinuationKeepsTheSettingsItsRunStartedWith() {
        var store = TurnStore()
        let first = TurnSamplingSnapshot(
            temperature: 0.2, topP: 0.8, minP: 0.05, topK: 40,
            repetitionPenalty: 1.1, presencePenalty: 0.0,
            maxNewTokens: 4096, systemPrompt: "chat A's persona"
        )
        _ = store.begin(
            sessionId: chatA, isContinuation: false, kind: .localWeights,
            runsAgentLoop: true, agentMode: .code, sampling: first
        )
        XCTAssertEqual(store.sampling(for: chatA), first)

        // A cloud chat is selected and its profile lands on the window. Nothing
        // in the store sees that write — which is the point: the store is not
        // where the leak was, the read was.
        let cloudProfile = TurnSamplingSnapshot(
            temperature: 0.9, topP: 0.95, minP: 0.1, topK: 80,
            repetitionPenalty: 1.0, presencePenalty: 0.5,
            maxNewTokens: 8192, systemPrompt: "chat B's persona"
        )

        // Step 1 of chat A's run. It passes no sampling, so it must INHERIT.
        _ = store.begin(
            sessionId: chatA, isContinuation: true, kind: .localWeights,
            runsAgentLoop: true, agentMode: .code
        )
        XCTAssertEqual(
            store.sampling(for: chatA), first,
            "a continuation must not pick up the profile a selection wrote"
        )
        XCTAssertNotEqual(store.sampling(for: chatA), cloudProfile)
    }

    /// A FRESH turn replaces the snapshot rather than inheriting it: the next
    /// send in that conversation is a new run, and its own profile is the one
    /// that applies.
    func testAFreshTurnReplacesTheSnapshot() {
        var store = TurnStore()
        let first = TurnSamplingSnapshot(
            temperature: 0.2, topP: 0.8, minP: 0.05, topK: 40,
            repetitionPenalty: 1.1, presencePenalty: 0.0,
            maxNewTokens: 4096, systemPrompt: "first"
        )
        let second = TurnSamplingSnapshot(
            temperature: 1.0, topP: 1.0, minP: 0.0, topK: 0,
            repetitionPenalty: 1.0, presencePenalty: 0.0,
            maxNewTokens: 512, systemPrompt: "second"
        )
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights,
                        runsAgentLoop: true, agentMode: .code, sampling: first)
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights,
                        runsAgentLoop: true, agentMode: .code, sampling: second)
        XCTAssertEqual(store.sampling(for: chatA), second)
    }

    /// A PARK carries the snapshot, because a send that waits for the engine is
    /// not a new run: re-resolving at the relaunch would read the window again,
    /// after a selection may have moved it.
    func testAParkCarriesTheSnapshotThroughTheWait() {
        var store = TurnStore()
        let resolved = TurnSamplingSnapshot(
            temperature: 0.3, topP: 0.7, minP: 0.02, topK: 20,
            repetitionPenalty: 1.2, presencePenalty: 0.1,
            maxNewTokens: 2048, systemPrompt: "waited-for persona"
        )
        _ = store.park(
            sessionId: chatA, kind: .localWeights, runsAgentLoop: true,
            agentMode: .code, sampling: resolved
        )
        XCTAssertEqual(store.sampling(for: chatA), resolved, "the wait must not lose it")

        // The relaunch is a CONTINUATION of the same send, and passes nothing.
        _ = store.begin(
            sessionId: chatA, isContinuation: true, kind: .localWeights,
            runsAgentLoop: true, agentMode: .code
        )
        XCTAssertEqual(store.sampling(for: chatA), resolved)
    }

    /// A park that resolved nothing says so, rather than inventing a profile:
    /// nil is what tells the caller to fall back to the window, and that
    /// fallback is correct for a fresh send and only for one.
    func testAParkWithNoResolvedProfileReportsNone() {
        var store = TurnStore()
        _ = store.park(sessionId: chatA, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        XCTAssertNil(store.sampling(for: chatA))
        XCTAssertNil(store.sampling(for: chatB), "and an unknown conversation reports none")
        XCTAssertNil(store.sampling(for: nil))
    }

    /// The snapshot is part of the record's identity, so two records that differ
    /// only in what they sample with are not the same record.
    func testTheSnapshotParticipatesInRecordEquality() {
        var store = TurnStore()
        let a = TurnSamplingSnapshot(
            temperature: 0.1, topP: 0.9, minP: 0.05, topK: 50,
            repetitionPenalty: 1.1, presencePenalty: 0.0,
            maxNewTokens: 1024, systemPrompt: "a"
        )
        let b = TurnSamplingSnapshot(
            temperature: 0.7, topP: 0.9, minP: 0.05, topK: 50,
            repetitionPenalty: 1.1, presencePenalty: 0.0,
            maxNewTokens: 1024, systemPrompt: "a"
        )
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights,
                        runsAgentLoop: true, agentMode: .code, sampling: a)
        let withA = store.record(chatA)
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights,
                        runsAgentLoop: true, agentMode: .code, sampling: b)
        let withB = store.record(chatA)
        XCTAssertNotEqual(withA, withB)
    }

    /// Every terminator is safe to call twice, and on a conversation that never
    /// had a turn: the exit paths do not coordinate with each other.
    func testEndingIsIdempotentAndInertWhenNothingIsLive() {
        var store = TurnStore()
        store.end(chatA)
        store.end(nil)
        store.forget(nil)
        XCTAssertFalse(store.isGenerating)

        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        store.end(chatA)
        store.end(chatA)
        XCTAssertFalse(store.isGenerating)
    }
}
