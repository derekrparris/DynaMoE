//
//  SessionActivityLogicTests.swift
//  DynaMoETests
//
//  Pure-logic coverage for the sidebar's per-session activity read model.
//  No model, no Metal, no window: the registry and the value it holds are
//  plain main-actor state, so these run anywhere.
//

import XCTest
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

    // MARK: - Write discipline (the per-frame redraw guard)

    func testRebeginWithTheSameValueDoesNotPublishAgain() {
        let registry = SessionActivityRegistry()
        let session = UUID()
        let first = activity(session)
        registry.begin(first)
        let published = registry.activities
        // A caller that re-asserts its state on every streamed frame must not
        // churn the sidebar's dictionary: an identical write is a no-op, which
        // is what keeps a row from re-rendering per token.
        registry.begin(first)
        XCTAssertEqual(registry.activities[session], published[session])
        XCTAssertEqual(registry.activities.count, 1)
    }

    /// A retry that resolves a different backend DOES replace the entry: the row
    /// must stop naming the provider the conversation is no longer talking to.
    func testRebeginWithANewKindReplacesTheEntry() {
        let registry = SessionActivityRegistry()
        let session = UUID()
        registry.begin(activity(session, kind: .cloud(providerId: "a"), phase: .preparing, providerName: "A"))

        // What `publishSessionActivity` does when the send path resolves a
        // different backend mid-turn.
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
        registry.setPhase(.streaming, for: session)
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

    func testEndAllClearsEveryTurn() {
        let registry = SessionActivityRegistry()
        registry.begin(activity())
        registry.begin(activity(kind: .cloud(providerId: "p")))
        registry.endAll()
        XCTAssertTrue(registry.runningSessionIds.isEmpty)
        XCTAssertFalse(registry.hasLiveTurn)
    }

    // MARK: - Phases

    func testOnlyAWorkingPhasePulses() {
        XCTAssertFalse(SessionActivity.Phase.queued.isWorking, "waiting is not progress")
        XCTAssertTrue(SessionActivity.Phase.preparing.isWorking)
        XCTAssertTrue(SessionActivity.Phase.streaming.isWorking)
        XCTAssertTrue(SessionActivity.Phase.runningTool.isWorking)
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
    }

    // MARK: - Backend precedence

    /// The precedence the send path applies, tested directly now that it is
    /// pure: an explicitly resolved provider wins over the conversation's own
    /// address, which wins over the on-device model, which wins over the
    /// weights engine.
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
    /// by the send path (`isGeneratingText`, `ownsGeneration`), not here — and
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
