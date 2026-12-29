//
//  SessionActivity.swift
//  DynaMoE
//
//  Which conversations are working right now, and on what.
//
//  The window knows this as `TurnStore` (`TurnStore.swift`): the live turns,
//  keyed by the conversation each writes into. Several of them can be in flight
//  at once — the engine and the on-device model are each held at capacity one,
//  and a plain-chat cloud turn contends for none of them (the agent surface's
//  mode is per conversation now, so it is not a contended resource) — so the
//  store answers "may this send start", and
//  each conversation's composer draws its own Stop from its own record. It is
//  not enough to answer "which rows in the left pane are live, and are they
//  local or remote", which is the question the sidebar asks once per row, per
//  frame.
//
//  This is the read model for that question. It is deliberately a SEPARATE
//  registry rather than a computed property over the window's state:
//
//  - The sidebar is a sibling of the transcript, not a child of it, and it
//    reads this registry directly. Be honest about what that buys: the pane
//    observes the whole dictionary, and its rows carry non-`Equatable`
//    closures, so ANY publish re-evaluates the whole list. What actually keeps
//    a streaming frame from churning it is the compare-before-publish guard in
//    `begin`/`setPhase`: a per-token write that changes nothing never
//    publishes.
//  - The values are `Equatable` and carry their own display strings, so
//    rendering never reads `UserDefaults` or the provider registry, and a
//    reader can compare two entries without touching either.
//
//  Nothing here decides anything. The turn machinery still owns the truth
//  (`TurnStore.sendGateVerdict` gates a send, `TurnStore.ownsTurn` guards
//  state); this mirrors it so the pane can draw it. `ContentView.endTurn` — the terminator every exit path calls —
//  ends that session's entry synchronously, so no exit path can forget it, and
//  `reconcileSessionActivity` clears any row `turns.liveSessionIds` does not
//  name. A stuck indicator has no path to survive: it is impossible rather than
//  merely unlikely.
//

import Foundation
import Combine

/// One conversation's live turn, as the sidebar needs it.
///
/// `nonisolated` and `Sendable` for the same reason `SessionRequestLog` is: this
/// is a plain value crossed from the turn machinery to the view layer, not
/// main-actor state of its own.
nonisolated struct SessionActivity: Equatable, Sendable, Identifiable {
    /// Which backend the turn is running on.
    ///
    /// The distinction the sidebar exists to draw: the LOCAL weights engine is
    /// the only turn that holds the process's single generation slot, so at
    /// most one row can ever show it, and it is the app's own identity mark.
    /// A cloud turn is the remote half of the same conversation surface.
    enum Kind: Equatable, Sendable {
        case localWeights
        case appleFoundationModel
        case cloud(providerId: String)

        /// True only for the weights engine, i.e. the one backend that is
        /// single-flight and that a `switchModel` can tear down.
        var isLocalWeights: Bool {
            if case .localWeights = self { return true }
            return false
        }

        var isCloud: Bool {
            if case .cloud = self { return true }
            return false
        }

        /// True for the on-device system model, the one backend currently held
        /// at capacity one by the send gate.
        var isAppleFoundationModel: Bool {
            if case .appleFoundationModel = self { return true }
            return false
        }

        /// The backend a turn is on, from facts the caller has already resolved.
        ///
        /// `recordKind` is the live turn's own backend, as its `TurnRecord`
        /// carries it from admission, and it wins over everything: the record is
        /// the answer the gate and the dispatch both used, so a row derived from
        /// the conversation's current fields could disagree with the turn that
        /// is actually running (a `switchModel` mid-turn moves those fields and
        /// cannot move the record). It is what keeps this read model from
        /// putting a cloud mark on a conversation answering on the on-device
        /// model, which its own cloud-first order below would do.
        ///
        /// With no record standing, the order is the one a row with nothing
        /// live needs: an explicitly resolved provider (the cloud send is about
        /// to talk to it), then the kind a standing entry already recorded (a
        /// queued send has not resolved anything yet), then the conversation's
        /// own cloud address, then the on-device model, then the weights
        /// engine. The caller supplies the facts; this decides nothing about
        /// where they come from.
        static func resolve(
            recordKind: SessionActivity.Kind? = nil,
            explicitProviderId: String? = nil,
            standingKind: SessionActivity.Kind? = nil,
            cloudProviderId: String? = nil,
            usesAppleFoundationModel: Bool = false
        ) -> SessionActivity.Kind {
            if let recordKind { return recordKind }
            if let explicitProviderId { return .cloud(providerId: explicitProviderId) }
            if let standingKind { return standingKind }
            if let cloudProviderId { return .cloud(providerId: cloudProviderId) }
            if usesAppleFoundationModel { return .appleFoundationModel }
            return .localWeights
        }
    }

    /// What the turn is doing right now.
    ///
    /// Coarse on purpose: the pane wants to say "working" and, at the edges,
    /// "waiting". A per-token phase would write this dictionary on every
    /// streamed frame and rebuild the list.
    enum Phase: Equatable, Sendable {
        /// Accepted, but not running yet: waiting for the engine slot, or for
        /// the turn ahead of it to drain. Nothing is being generated.
        case queued
        /// Holds the engine/slot and is rendering, tokenizing or loading.
        case preparing
        /// Tokens are flowing.
        case streaming
        /// Spending time in a tool call rather than in the model.
        case runningTool
        /// PARKED on a human: a tool call is waiting for the operator to approve
        /// or reject it.
        ///
        /// Distinct from `runningTool` because the time is a person's, not the
        /// model's — and distinct from `queued` because the turn DOES hold its
        /// slot. Without this a background agent waiting on a card in another
        /// chat wore the same working pulse as one producing tokens, so an
        /// agent could sit still indefinitely with no cue anywhere on screen.
        case awaitingApproval
        /// PARKED on a human for an answer: the turn's `ask_user` call is waiting for
        /// the operator to answer the question card in its transcript.
        ///
        /// Same reasoning as `awaitingApproval`: the time is a person's, not the
        /// model's, and the turn still holds its slot.
        case awaitingInput

        /// Whether the row should carry the working pulse.
        ///
        /// A queued turn is NOT working: it is waiting, and a pulse would claim
        /// progress that is not happening. That is what `clock` is for. An
        /// awaiting-approval or awaiting-input turn is waiting on a human for the
        /// same reason.
        var isWorking: Bool {
            switch self {
            case .queued, .awaitingApproval, .awaitingInput: return false
            case .preparing, .streaming, .runningTool: return true
            }
        }

        /// Whether a turn in this phase holds the single generation slot.
        ///
        /// A queued send has not claimed it yet; everything else has, including
        /// a turn parked on approval (the engine turn stays live across its
        /// steps). The bottom model pill reads this, so a parked SEND cannot
        /// make it say the engine is busy.
        var holdsEngineSlot: Bool { self != .queued }
    }

    var id: UUID { sessionId }

    let sessionId: UUID
    var kind: Kind
    var phase: Phase
    /// The provider's human name for a cloud turn, captured at `begin` so the
    /// row can put it in a tooltip without reading the provider registry from
    /// inside a body evaluation.
    var providerDisplayName: String?
    init(
        sessionId: UUID,
        kind: Kind,
        phase: Phase,
        providerDisplayName: String? = nil
    ) {
        self.sessionId = sessionId
        self.kind = kind
        self.phase = phase
        self.providerDisplayName = providerDisplayName
    }
}

/// The live turns, keyed by conversation.
///
/// Main-actor state because every writer (the send paths, the stop paths, the
/// tool boundaries) already runs there, and every reader is a SwiftUI body.
@MainActor
final class SessionActivityRegistry: ObservableObject {
    static let shared = SessionActivityRegistry()

    /// The one dictionary the sidebar observes.
    @Published private(set) var activities: [UUID: SessionActivity] = [:]

    /// Visible for tests; the app goes through `shared`.
    init() {}

    // MARK: - Reads

    /// The conversations with a turn in flight. Named for the turns, not for the
    /// sessions: `ImageAttachmentStore.prune(liveSessionIds:)` means "every
    /// conversation that still exists", and the two must not read alike.
    ///
    /// Read by `ContentView.reconcileSessionActivity` as the set of rows that
    /// must be accounted for, and by retention alongside
    /// `SubagentManager.liveRunSessionIds`.
    var runningSessionIds: Set<UUID> { Set(activities.keys) }

    /// True while any conversation is actually holding the weights engine. At
    /// most one row may ever show the local mark — the engine is single-flight —
    /// and this is what the bottom status pill reads so it cannot disagree.
    ///
    /// A QUEUED send is excluded: it has not claimed the slot, so its row draws
    /// the waiting clock, and greening the pill for it claimed the engine was
    /// busy with work it had not begun.
    var hasLocalTurn: Bool {
        activities.values.contains { $0.kind.isLocalWeights && $0.phase.holdsEngineSlot }
    }

    /// True while any conversation is working, local or remote.
    ///
    /// No app caller yet (tests only): the controls that must stay enabled
    /// while SOME turn runs ask the store instead, and the `switchModel`
    /// teardown guard reads the LOCAL half via `hasLocalTurn` and
    /// `turns.hasEngineTurn`. Kept because it is the honest question a
    /// multi-turn UI eventually asks, and because the tests pin it.
    var hasLiveTurn: Bool { !activities.isEmpty }

    func activity(for sessionId: UUID) -> SessionActivity? {
        activities[sessionId]
    }

    // MARK: - Writes

    /// Records (or replaces) a conversation's turn.
    ///
    /// Begin is idempotent in the only way that matters: re-beginning the same
    /// session with the same kind, phase and provider writes nothing, so a
    /// caller that re-asserts state on every frame cannot churn the list. A
    /// genuinely new kind or phase DOES replace the entry — which is what a
    /// retry should do. An activity carries no clock, because nothing reads one
    /// yet; the elapsed "waiting 0:42" wording is slice 3's and it brings its
    /// own start time.
    func begin(_ activity: SessionActivity) {
        if let existing = activities[activity.sessionId],
           existing.kind == activity.kind,
           existing.phase == activity.phase,
           existing.providerDisplayName == activity.providerDisplayName {
            return
        }
        activities[activity.sessionId] = activity
    }

    /// Moves one conversation's phase without touching its kind or clock.
    ///
    /// No-ops when the phase is already the requested one, which is what makes
    /// it safe to call from a per-frame streaming path: the comparison is a
    /// dictionary read, and only a real transition publishes.
    func setPhase(_ phase: SessionActivity.Phase, for sessionId: UUID) {
        guard var entry = activities[sessionId], entry.phase != phase else { return }
        entry.phase = phase
        activities[sessionId] = entry
    }

    /// Puts a row back to the phase a wait found it in, and only while that row
    /// is still the one the wait parked.
    ///
    /// The `begin`-based restore this replaces RE-CREATED a row for a
    /// conversation whose turn had already ended. A Stop during an approval wait
    /// calls `endTurn` — record and row both gone — and then resumes the waiter
    /// with `false`, so the restore ran against nothing and `begin` minted a
    /// fresh entry: a sidebar row wearing a hand for an idle chat. Nothing
    /// cleaned it up, because the tool loop's ownership check then returns
    /// without a second `endTurn`, and `reconcileSessionActivity` only runs on an
    /// `isGeneratingText` flip or a nil-session Stop — neither of which a Stop in
    /// a chat with a second live turn produces.
    ///
    /// The guard is the PHASE, and it is the whole guard: a row that is gone
    /// reads nil, and a row a NEW turn has published over no longer shows the
    /// parked phase. Both are "this wait no longer owns the row", which is the
    /// only question worth asking — and asking it here rather than at each call
    /// site is what makes the two approval paths (weights and cloud) share one
    /// answer instead of each re-deriving it.
    ///
    /// Returns whether it restored, so a caller can tell a real transition from
    /// an inert one.
    @discardableResult
    func restoreParkedPhase(
        _ phase: SessionActivity.Phase,
        for sessionId: UUID,
        parkedAt parked: SessionActivity.Phase
    ) -> Bool {
        guard var entry = activities[sessionId], entry.phase == parked else { return false }
        // Restoring the phase it is already parked at is not a transition, and
        // writing it would rebuild the sidebar to draw an identical row.
        guard entry.phase != phase else { return true }
        entry.phase = phase
        activities[sessionId] = entry
        return true
    }

    /// Forgets one conversation's turn. Idempotent, and inert when there is
    /// nothing to forget.
    ///
    /// The read-then-remove is deliberate rather than a redundant lookup:
    /// `removeValue` on a `@Published` dictionary goes through the property's
    /// mutating accessor, which fires `objectWillChange` BEFORE the removal is
    /// observed — so `guard activities.removeValue(forKey:) != nil` still
    /// publishes on an absent key. That matters because every pre-launch
    /// failure in `startAutoregressiveGeneration` ends a session that never
    /// began, and each of those would otherwise rebuild the whole sidebar to
    /// draw a list identical to the one already on screen.
    func end(sessionId: UUID) {
        guard activities[sessionId] != nil else { return }
        activities.removeValue(forKey: sessionId)
    }
}

// MARK: - Wording

extension SessionActivity {
    /// The row's tooltip: what is running, and where.
    var tooltip: String {
        switch phase {
        case .queued:
            return kind.isLocalWeights
                ? "Waiting for the local model to become free"
                : "Waiting for capacity"
        case .preparing:
            switch kind {
            case .localWeights: return "Loading the local model and preparing this turn"
            case .appleFoundationModel: return "Apple Foundation Model — preparing this turn"
            case .cloud: return "\(cloudName) — preparing this turn"
            }
        case .streaming:
            switch kind {
            case .localWeights: return "Local model — generating"
            case .appleFoundationModel: return "Apple Foundation Model — generating"
            case .cloud: return "\(cloudName) — generating"
            }
        case .runningTool:
            switch kind {
            case .localWeights: return "Local model — running a tool"
            case .appleFoundationModel: return "Apple Foundation Model — running a tool"
            case .cloud: return "\(cloudName) — running a tool"
            }
        case .awaitingApproval:
            switch kind {
            case .localWeights: return "Local model — waiting for your approval to run a tool"
            case .appleFoundationModel: return "Apple Foundation Model — waiting for your approval to run a tool"
            case .cloud: return "\(cloudName) — waiting for your approval to run a tool"
            }
        case .awaitingInput:
            switch kind {
            case .localWeights: return "Local model — waiting for your answer to a question"
            case .appleFoundationModel: return "Apple Foundation Model — waiting for your answer to a question"
            case .cloud: return "\(cloudName) — waiting for your answer to a question"
            }
        }
    }

    private var cloudName: String {
        providerDisplayName ?? "Cloud"
    }
}
