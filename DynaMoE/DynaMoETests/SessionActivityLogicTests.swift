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
        XCTAssertEqual(registry.liveSessionIds, [a])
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

    /// A turn that moves between backends keeps ONE clock: the elapsed time a
    /// row reports is the age of the turn, not of its latest phase.
    func testRebeginWithANewKindKeepsTheStartClock() {
        let registry = SessionActivityRegistry()
        let session = UUID()
        registry.begin(activity(session, kind: .cloud(providerId: "a"), phase: .preparing))
        let started = registry.activity(for: session)!.startedAt

        // What `publishSessionActivity` does on a phase move: it re-begins with
        // the existing clock and the resolved kind.
        registry.begin(
            SessionActivity(
                sessionId: session,
                kind: .localWeights,
                phase: .streaming,
                startedAt: started
            )
        )
        let after = registry.activity(for: session)!
        XCTAssertEqual(after.kind, .localWeights)
        XCTAssertEqual(after.startedAt, started)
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
        XCTAssertEqual(after.startedAt, before.startedAt)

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
        XCTAssertTrue(registry.liveSessionIds.isEmpty)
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

        let queued = activity(kind: .localWeights, phase: .queued)
        XCTAssertTrue(queued.tooltip.lowercased().contains("waiting"))
    }

    func testKindPredicates() {
        XCTAssertTrue(SessionActivity.Kind.localWeights.isLocalWeights)
        XCTAssertFalse(SessionActivity.Kind.localWeights.isCloud)
        XCTAssertTrue(SessionActivity.Kind.cloud(providerId: "p").isCloud)
        XCTAssertFalse(SessionActivity.Kind.cloud(providerId: "p").isLocalWeights)
        XCTAssertFalse(SessionActivity.Kind.appleFoundationModel.isLocalWeights)
        XCTAssertFalse(SessionActivity.Kind.appleFoundationModel.isCloud)
    }

    // MARK: - The single-flight promise the pane draws

    func testOnlyOneLocalMarkIsRepresentable() {
        // Not a registry rule but a product one: the engine is single-flight,
        // so the window never asks the registry for two local turns. If it ever
        // did, `hasLocalTurn` would still answer "yes" and the pane would light
        // two identical identity marks — the failure this asserts is at the
        // CALL SITE, and the honest answer here documents the contract.
        let registry = SessionActivityRegistry()
        registry.begin(activity())
        XCTAssertEqual(registry.activities.values.filter { $0.kind.isLocalWeights }.count, 1)
    }
}
