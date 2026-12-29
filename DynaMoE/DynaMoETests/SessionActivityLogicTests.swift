//
//  SessionActivityLogicTests.swift
//  DynaMoETests
//
//  Pure-logic coverage for the sidebar's per-session activity read model.
//  No model, no Metal, no window: the registry and the value it holds are
//  plain main-actor state, so these run anywhere.
//

import XCTest
import Combine
@testable import DynaMoE

@MainActor
final class SessionActivityLogicTests: XCTestCase {

    private func activity(
        _ sessionId: UUID = UUID(),
        kind: SessionActivity.Kind = .localWeights,
        phase: SessionActivity.Phase = .preparing,
        providerName: String? = nil
    ) -> SessionActivity {
        SessionActivity(
            sessionId: sessionId,
            kind: kind,
            phase: phase,
            providerDisplayName: providerName
        )
    }

    // MARK: - Reads

    func testBeginPublishesTheTurnForItsOwnSession() {
        let registry = SessionActivityRegistry()
        let a = UUID()
        let b = UUID()
        registry.begin(activity(a))
        XCTAssertNotNil(registry.activity(for: a))
        XCTAssertNil(registry.activity(for: b), "one session's turn must not mark another")
        XCTAssertEqual(registry.runningSessionIds, [a])
        XCTAssertTrue(registry.hasLiveTurn)
    }

    func testHasLocalTurnIsTrueOnlyForTheWeightsEngine() {
        let registry = SessionActivityRegistry()
        registry.begin(activity(kind: .cloud(providerId: "synthetic")))
        XCTAssertFalse(
            registry.hasLocalTurn,
            "a cloud turn must not green the engine's status dot"
        )
        registry.begin(activity(kind: .appleFoundationModel))
        XCTAssertFalse(registry.hasLocalTurn)
        registry.begin(activity(kind: .localWeights))
        XCTAssertTrue(registry.hasLocalTurn)
    }

    /// A PARKED send has not claimed the engine, so it must not green the pill
    /// that says the engine is busy. The row draws the waiting clock; the pill
    /// follows it.
    func testHasLocalTurnExcludesAQueuedSend() {
        let registry = SessionActivityRegistry()
        let session = UUID()
        registry.begin(activity(session, kind: .localWeights, phase: .queued))
        XCTAssertFalse(
            registry.hasLocalTurn,
            "a send waiting for the slot is not holding the engine"
        )
        registry.setPhase(.preparing, for: session)
        XCTAssertTrue(registry.hasLocalTurn, "the claim is the answer, and preparing holds it")
    }

    /// A turn parked on approval still holds its engine turn, so it keeps the
    /// pill green — but it is not WORKING, which is what the row cares about.
    func testAnAwaitingApprovalTurnHoldsTheSlotButIsNotWorking() {
        let registry = SessionActivityRegistry()
        let session = UUID()
        registry.begin(activity(session, kind: .localWeights, phase: .awaitingApproval))
        XCTAssertTrue(registry.hasLocalTurn)
        XCTAssertFalse(SessionActivity.Phase.awaitingApproval.isWorking)
        XCTAssertTrue(
            SessionActivity.Phase.awaitingApproval.holdsEngineSlot,
            "an approval parks a LIVE turn, which still owns its engine turn"
        )
    }

    // MARK: - Write discipline (the per-frame redraw guard)

    /// A caller that re-asserts its state on every streamed frame must not
    /// churn the sidebar's list.
    ///
    /// Measured at `objectWillChange` rather than by comparing the dictionary:
    /// the registry sets the dictionary when it publishes, so a before/after
    /// comparison passes whether or not the write published — it asserts
    /// nothing. The publication count IS the property the whole sidebar design
    /// rests on, so it is what the test pins.
    func testRebeginWithTheSameValueDoesNotPublishAgain() {
        let registry = SessionActivityRegistry()
        let session = UUID()
        let first = activity(session)
        registry.begin(first)

        let counting = PublicationCounter(registry)
        registry.begin(first)
        registry.begin(first)
        XCTAssertEqual(counting.count, 0, "an identical write must not publish")

        // Control: the counter can see a real transition, so the zero above is
        // "nothing published" and not "nothing was ever counted".
        registry.begin(activity(session, phase: .streaming))
        XCTAssertEqual(counting.count, 1)
        XCTAssertEqual(registry.activities.count, 1)
    }

    /// A retry that resolves a different backend DOES replace the entry: the row
    /// must stop naming the provider the conversation is no longer talking to.
    func testRebeginWithANewKindReplacesTheEntry() {
        let registry = SessionActivityRegistry()
        let session = UUID()
        registry.begin(activity(session, kind: .cloud(providerId: "a"), phase: .preparing, providerName: "A"))

        // Registry semantics only: a new kind REPLACES the entry. Note that
        // this is not `publishSessionActivity`'s behaviour — that wrapper
        // coalesces `providerDisplayName` across a re-begin so a queued send
        // keeps the name it captured — and a local re-begin through it can
        // therefore carry a stale cloud name that the local tooltip never reads.
        registry.begin(activity(session, kind: .localWeights, phase: .streaming))

        let after = registry.activity(for: session)!
        XCTAssertEqual(after.kind, .localWeights)
        XCTAssertEqual(after.phase, .streaming)
        XCTAssertNil(after.providerDisplayName, "a local turn must not keep the cloud provider's name")
    }

    func testSetPhaseMovesOnlyThePhaseAndIsIdempotent() {
        let registry = SessionActivityRegistry()
        let session = UUID()
        registry.begin(activity(session, kind: .cloud(providerId: "p"), phase: .preparing, providerName: "P"))
        let before = registry.activity(for: session)!

        registry.setPhase(.streaming, for: session)
        let after = registry.activity(for: session)!
        XCTAssertEqual(after.phase, .streaming)
        XCTAssertEqual(after.kind, before.kind, "a phase move must not rewrite the backend")
        XCTAssertEqual(after.providerDisplayName, "P")

        // Repeat writes are what a per-frame caller does; they must be inert.
        let counting = PublicationCounter(registry)
        registry.setPhase(.streaming, for: session)
        registry.setPhase(.streaming, for: session)
        XCTAssertEqual(counting.count, 0, "a phase write that changes nothing must not publish")
        XCTAssertEqual(registry.activity(for: session), after)
    }

    func testSetPhaseForAnUnknownSessionDoesNothing() {
        let registry = SessionActivityRegistry()
        let stranger = UUID()
        registry.setPhase(.streaming, for: stranger)
        XCTAssertNil(
            registry.activity(for: stranger),
            "a phase move must never create an entry for a session that never began"
        )
    }

    // MARK: - End / reconcile

    func testEndIsIdempotentAndScopedToOneSession() {
        let registry = SessionActivityRegistry()
        let a = UUID()
        let b = UUID()
        registry.begin(activity(a))
        registry.begin(activity(b, kind: .cloud(providerId: "p")))
        registry.end(sessionId: a)
        registry.end(sessionId: a)
        XCTAssertNil(registry.activity(for: a))
        XCTAssertNotNil(registry.activity(for: b))
    }

    /// Ending a session that never began must not publish.
    ///
    /// Every pre-launch failure in `startAutoregressiveGeneration` calls
    /// `endSessionActivity` for a turn whose `.preparing` write never happened
    /// — a refused model, a lost slot claim, a deleted conversation — so an
    /// unguarded removal rebuilt the whole sidebar, closures and all, to draw a
    /// list identical to the one already on screen. Note the shape: `guard
    /// activities.removeValue(forKey:) != nil` does NOT fix this, because the
    /// `@Published` dictionary's mutating accessor fires `objectWillChange`
    /// before the removal's result is seen. The read has to come first.
    func testEndOfAnUnknownSessionDoesNotPublish() {
        let registry = SessionActivityRegistry()
        let live = UUID()
        registry.begin(activity(live))

        let counting = PublicationCounter(registry)
        registry.end(sessionId: UUID())
        registry.end(sessionId: UUID())

        XCTAssertEqual(counting.count, 0, "ending a session that never began must not publish")
        XCTAssertNotNil(registry.activity(for: live), "an end for a stranger must not clear a live turn")

        registry.end(sessionId: live)
        XCTAssertEqual(counting.count, 1, "control: ending a real turn does publish")
    }

    /// The reconcile rule `ContentView.reconcileSessionActivity` applies: end
    /// exactly the rows the turn store no longer names, and leave the rest.
    ///
    /// This replaces the old `endAll` contract. Clearing wholesale was correct
    /// only while one turn could be live; deriving the difference at read time
    /// is what keeps the rule exact once several rows can stand at once, and
    /// an empty difference must publish nothing at all.
    func testReconcileEndsOnlyTheRowsTheStoreNoLongerNames() {
        let registry = SessionActivityRegistry()
        let stillLive = UUID()
        let finished = UUID()
        registry.begin(activity(stillLive))
        registry.begin(activity(finished, kind: .cloud(providerId: "p")))

        // The store names one conversation; the other row is stale.
        let owed = registry.runningSessionIds.subtracting([stillLive])
        XCTAssertEqual(owed, [finished])
        for sessionId in owed {
            registry.end(sessionId: sessionId)
        }
        XCTAssertNotNil(registry.activity(for: stillLive), "a row the store still names must survive")
        XCTAssertNil(registry.activity(for: finished), "a row no record names must not")

        // Reconciling when the two already agree must not publish.
        let counting = PublicationCounter(registry)
        for sessionId in registry.runningSessionIds.subtracting([stillLive]) {
            registry.end(sessionId: sessionId)
        }
        XCTAssertEqual(counting.count, 0, "an empty difference must not publish")
    }

    // MARK: - Restoring a parked phase

    /// A Stop during an approval wait must leave NO row behind.
    ///
    /// The sequence this pins: the tool loop parks the row on
    /// `.awaitingApproval`, the operator presses Stop, `endTurn` drops the record
    /// and the row, and the resumed waiter then restores the phase it found on
    /// the way in. Restoring through `begin` — which is what the two tool loops
    /// did — re-created the entry, so the sidebar drew a hand over a conversation
    /// with no turn. Nothing cleared it: the loop's ownership check returns
    /// without a second `endTurn`, and `reconcileSessionActivity` only runs on an
    /// `isGeneratingText` flip or a nil-session Stop, neither of which a Stop in
    /// a chat with a second live turn produces.
    func testRestoringAParkedPhaseDoesNotResurrectAStoppedTurnsRow() {
        let registry = SessionActivityRegistry()
        let stopped = UUID()
        registry.begin(activity(stopped, phase: .streaming))
        registry.setPhase(.awaitingApproval, for: stopped)

        // Stop: `endTurn` ends the record and the row together.
        registry.end(sessionId: stopped)

        let restored = registry.restoreParkedPhase(
            .streaming,
            for: stopped,
            parkedAt: .awaitingApproval
        )

        XCTAssertFalse(restored, "a row that is gone is not this wait's to restore")
        XCTAssertNil(
            registry.activity(for: stopped),
            "the sidebar must not name activity for a conversation with no turn"
        )
        XCTAssertTrue(registry.runningSessionIds.isEmpty)
    }

    /// The ordinary case still restores: the wait ends, the turn lives on, and
    /// the row goes back to the phase it was parked from.
    func testRestoringAParkedPhasePutsTheRowBack() {
        let registry = SessionActivityRegistry()
        let session = UUID()
        registry.begin(activity(session, kind: .cloud(providerId: "p"), phase: .streaming))
        registry.setPhase(.awaitingApproval, for: session)

        XCTAssertTrue(
            registry.restoreParkedPhase(.streaming, for: session, parkedAt: .awaitingApproval)
        )
        XCTAssertEqual(registry.activity(for: session)?.phase, .streaming)
        XCTAssertEqual(
            registry.activity(for: session)?.kind,
            .cloud(providerId: "p"),
            "restoring a phase must not touch the kind the row wears"
        )
    }

    /// A row a NEW turn has already published over is not the old wait's to
    /// move. The guard is the phase, so a `.preparing` row means a fresh turn
    /// owns it and the stale restore is inert.
    func testRestoringAParkedPhaseLeavesANewerTurnsRowAlone() {
        let registry = SessionActivityRegistry()
        let session = UUID()
        registry.begin(activity(session, phase: .streaming))
        registry.setPhase(.awaitingApproval, for: session)
        // The parked turn ended and the next send published over the same id.
        registry.begin(activity(session, phase: .preparing))

        XCTAssertFalse(
            registry.restoreParkedPhase(.streaming, for: session, parkedAt: .awaitingApproval)
        )
        XCTAssertEqual(
            registry.activity(for: session)?.phase,
            .preparing,
            "the new turn's phase must survive the old wait's restore"
        )
    }

    /// An inert restore publishes nothing, for the same reason `setPhase` and
    /// `end` do: the sidebar must not rebuild to draw a list it already has.
    func testAnInertRestorePublishesNothing() {
        let registry = SessionActivityRegistry()
        let session = UUID()
        registry.begin(activity(session, phase: .streaming))
        let counting = PublicationCounter(registry)

        XCTAssertFalse(
            registry.restoreParkedPhase(.streaming, for: session, parkedAt: .awaitingApproval),
            "the row is not parked, so there is nothing to put back"
        )
        XCTAssertEqual(counting.count, 0)
    }

    // MARK: - Phases

    func testOnlyAWorkingPhasePulses() {
        XCTAssertFalse(SessionActivity.Phase.queued.isWorking, "waiting is not progress")
        XCTAssertFalse(
            SessionActivity.Phase.awaitingApproval.isWorking,
            "waiting on a human is not progress either"
        )
        XCTAssertFalse(
            SessionActivity.Phase.awaitingInput.isWorking,
            "waiting for an answer is not progress either"
        )
        XCTAssertTrue(SessionActivity.Phase.preparing.isWorking)
        XCTAssertTrue(SessionActivity.Phase.streaming.isWorking)
        XCTAssertTrue(SessionActivity.Phase.runningTool.isWorking)
    }

    func testOnlyAQueuedPhaseIsOffTheEngine() {
        XCTAssertFalse(SessionActivity.Phase.queued.holdsEngineSlot)
        XCTAssertTrue(SessionActivity.Phase.preparing.holdsEngineSlot)
        XCTAssertTrue(SessionActivity.Phase.streaming.holdsEngineSlot)
        XCTAssertTrue(SessionActivity.Phase.runningTool.holdsEngineSlot)
        XCTAssertTrue(SessionActivity.Phase.awaitingApproval.holdsEngineSlot)
        XCTAssertTrue(SessionActivity.Phase.awaitingInput.holdsEngineSlot)
    }

    func testTooltipNamesTheBackendAndTheActivity() {
        let cloud = activity(kind: .cloud(providerId: "synthetic"), phase: .streaming, providerName: "Synthetic")
        XCTAssertTrue(cloud.tooltip.contains("Synthetic"))
        XCTAssertTrue(cloud.tooltip.contains("generating"))

        let unnamed = activity(kind: .cloud(providerId: "synthetic"), phase: .streaming)
        XCTAssertTrue(unnamed.tooltip.contains("Cloud"), "a missing provider name falls back rather than reading blank")

        let local = activity(kind: .localWeights, phase: .runningTool)
        XCTAssertTrue(local.tooltip.contains("tool"))

        // The runningTool case names the backend like every other phase: it
        // used to fall through to "Cloud" for an on-device turn.
        let afmTool = activity(kind: .appleFoundationModel, phase: .runningTool)
        XCTAssertTrue(afmTool.tooltip.contains("Apple Foundation Model"))
        XCTAssertFalse(afmTool.tooltip.contains("Cloud"))
        let cloudTool = activity(kind: .cloud(providerId: "p"), phase: .runningTool, providerName: "P")
        XCTAssertTrue(cloudTool.tooltip.contains("P"))

        let queued = activity(kind: .localWeights, phase: .queued)
        XCTAssertTrue(queued.tooltip.lowercased().contains("waiting"))

        let waitingOnHuman = activity(kind: .localWeights, phase: .awaitingApproval)
        XCTAssertTrue(waitingOnHuman.tooltip.contains("approval"))
        let cloudApproval = activity(kind: .cloud(providerId: "p"), phase: .awaitingApproval, providerName: "P")
        XCTAssertTrue(cloudApproval.tooltip.contains("P"))
        XCTAssertTrue(cloudApproval.tooltip.contains("approval"))

        let waitingForAnswer = activity(kind: .localWeights, phase: .awaitingInput)
        XCTAssertTrue(waitingForAnswer.tooltip.contains("answer"))
        let cloudQuestion = activity(kind: .cloud(providerId: "p"), phase: .awaitingInput, providerName: "P")
        XCTAssertTrue(cloudQuestion.tooltip.contains("P"))
        XCTAssertTrue(cloudQuestion.tooltip.contains("answer"))
    }

    // MARK: - Backend precedence

    /// The live turn's own backend wins over every conversation field, because
    /// it is the admission's answer rather than a re-reading of the chat. A
    /// conversation carrying both an on-device model id and a cloud address
    /// runs on the on-device model (the dispatch's order), so its row must wear
    /// that mark even though the fallback order below would pick cloud.
    func testResolvePrefersTheLiveTurnsRecordedKind() {
        XCTAssertEqual(
            SessionActivity.Kind.resolve(
                recordKind: .appleFoundationModel,
                explicitProviderId: "cloud",
                cloudProviderId: "conversation",
                usesAppleFoundationModel: true
            ),
            .appleFoundationModel
        )
        XCTAssertEqual(
            SessionActivity.Kind.resolve(recordKind: .localWeights, cloudProviderId: "conversation"),
            .localWeights,
            "a turn admitted on the engine stays local even if its chat is repointed mid-turn"
        )
    }

    /// The fallback precedence, for a row with no record: an explicitly
    /// resolved provider wins over the conversation's own address, which wins
    /// over the on-device model, which wins over the weights engine.
    func testResolvePrefersTheExplicitProvider() {
        XCTAssertEqual(
            SessionActivity.Kind.resolve(
                explicitProviderId: "send",
                cloudProviderId: "conversation",
                usesAppleFoundationModel: true
            ),
            .cloud(providerId: "send"),
            "the provider the send resolved is the one about to answer"
        )
    }

    /// A queued send re-asserts its row before it has resolved a provider: the
    /// standing entry's kind must survive that write.
    func testResolveKeepsTheStandingKindWhenNothingNewerIsKnown() {
        XCTAssertEqual(
            SessionActivity.Kind.resolve(
                standingKind: .cloud(providerId: "standing"),
                cloudProviderId: "conversation",
                usesAppleFoundationModel: true
            ),
            .cloud(providerId: "standing")
        )
    }

    func testResolveFallsBackThroughTheConversation() {
        XCTAssertEqual(
            SessionActivity.Kind.resolve(cloudProviderId: "conversation", usesAppleFoundationModel: true),
            .cloud(providerId: "conversation"),
            "a conversation pinned to a cloud model must not wear the on-device mark"
        )
        XCTAssertEqual(
            SessionActivity.Kind.resolve(usesAppleFoundationModel: true),
            .appleFoundationModel
        )
        XCTAssertEqual(SessionActivity.Kind.resolve(), .localWeights)
    }

    /// A conversation pinned to local weights keeps the local mark even while a
    /// cloud model is installed: the caller passes no cloud id for it, and the
    /// installed backend is not consulted here.
    func testResolveKeepsLocalWhenTheConversationPinsLocalWeights() {
        XCTAssertEqual(SessionActivity.Kind.resolve(usesAppleFoundationModel: false), .localWeights)
    }

    func testKindPredicates() {
        XCTAssertTrue(SessionActivity.Kind.localWeights.isLocalWeights)
        XCTAssertFalse(SessionActivity.Kind.localWeights.isCloud)
        XCTAssertTrue(SessionActivity.Kind.cloud(providerId: "p").isCloud)
        XCTAssertFalse(SessionActivity.Kind.cloud(providerId: "p").isLocalWeights)
        XCTAssertFalse(SessionActivity.Kind.appleFoundationModel.isLocalWeights)
        XCTAssertFalse(SessionActivity.Kind.appleFoundationModel.isCloud)
    }

    // MARK: - Several turns at once

    /// The registry is a read model, not the gate: it draws whatever the send
    /// path tells it, so several conversations can be live at once and each one
    /// answers only for itself. Single-flight for the local engine is enforced
    /// by the send path (`isGeneratingText`, `ownsTurn`), not here — and
    /// the one thing the pane relies on is that a phase move for one session
    /// cannot disturb another's entry.
    func testSeveralTurnsCoexistAndDoNotTouchEachOther() {
        let registry = SessionActivityRegistry()
        let local = UUID()
        let first = UUID()
        let second = UUID()
        registry.begin(activity(local, kind: .localWeights, phase: .streaming))
        registry.begin(activity(first, kind: .cloud(providerId: "a"), phase: .preparing, providerName: "A"))
        registry.begin(activity(second, kind: .cloud(providerId: "b"), phase: .preparing, providerName: "B"))

        registry.setPhase(.runningTool, for: first)
        registry.end(sessionId: second)

        XCTAssertEqual(registry.runningSessionIds, [local, first])
        XCTAssertEqual(registry.activity(for: local)?.phase, .streaming)
        XCTAssertEqual(registry.activity(for: first)?.phase, .runningTool)
        XCTAssertNil(registry.activity(for: second))
        XCTAssertTrue(registry.hasLocalTurn)
    }

    func testAppleFoundationModelTurnIsNotTheEngineAndNotCloud() {
        let registry = SessionActivityRegistry()
        let session = UUID()
        registry.begin(activity(session, kind: .appleFoundationModel, phase: .streaming))

        // On-device, but not the weights engine: the bottom pill names the
        // engine's model, so an AFM turn must not green it.
        XCTAssertFalse(registry.hasLocalTurn)
        XCTAssertFalse(registry.activity(for: session)!.kind.isCloud)
        XCTAssertTrue(registry.hasLiveTurn)
    }
}

// MARK: - Publication counting

/// Counts `objectWillChange` emissions from a registry.
///
/// The registry's write discipline is a performance contract, not a behavioural
/// one — the dictionary ends up identical either way — so the only way to test
/// it is to watch the publisher the sidebar actually subscribes to.
@MainActor
private final class PublicationCounter {
    private(set) var count = 0
    private var token: AnyCancellable?

    init(_ registry: SessionActivityRegistry) {
        token = registry.objectWillChange.sink { [weak self] _ in
            self?.count += 1
        }
    }
}
