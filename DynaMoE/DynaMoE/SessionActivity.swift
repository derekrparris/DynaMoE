//
//  SessionActivity.swift
//  DynaMoE
//
//  Which conversations are working right now, and on what.
//
//  The window knows this as `TurnStore` (`TurnStore.swift`): the live turns,
//  keyed by the conversation each writes into. Exactly one turn can be in flight
//  today — the weights engine is single-flight and every send path refuses while
//  any record stands — so the store is enough to gate a send and to draw one
//  Stop button. It is not enough to answer "which rows in the left pane are
//  live, and are they local or remote", which is the question the sidebar asks
//  once per row, per frame.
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
//  (`TurnStore.isGenerating` gates sends, `TurnStore.ownsTurn` guards state);
//  this mirrors it so the pane can draw it. `ContentView.endTurn` — the one
//  terminator of a turn — ends that session's entry synchronously, so no exit
//  path can forget it, and the falling generating flag reconciles any row no
//  record names. A stuck indicator has no path to survive: it is impossible
//  rather than merely unlikely.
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

        /// The backend a turn is on, from facts the caller has already resolved.
        ///
        /// This is the precedence `publishSessionActivity` applies, isolated as
        /// pure logic so it can be tested without a window: an explicitly
        /// resolved provider wins (the cloud send is about to talk to it), then
        /// the kind a standing entry already recorded (a queued send has not
        /// resolved anything yet), then the conversation's own cloud address,
        /// then the on-device model, then the weights engine. The caller
        /// supplies the facts; this decides nothing about where they come from.
        static func resolve(
            explicitProviderId: String? = nil,
            standingKind: SessionActivity.Kind? = nil,
            cloudProviderId: String? = nil,
            usesAppleFoundationModel: Bool = false
        ) -> SessionActivity.Kind {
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

        /// Whether the row should carry the working pulse.
        ///
        /// A queued turn is NOT working: it is waiting, and a pulse would claim
        /// progress that is not happening. That is what `clock` is for.
        var isWorking: Bool {
            switch self {
            case .queued: return false
            case .preparing, .streaming, .runningTool: return true
            }
        }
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
    /// No app caller yet (tests only). Slice 4 uses it where retention and
    /// model switching currently assume one turn: protect
    /// `runningSessionIds ∪ SubagentManager.liveRunSessionIds` instead of the
    /// single generating session.
    var runningSessionIds: Set<UUID> { Set(activities.keys) }

    /// True while any conversation is on the weights engine. Exactly one row
    /// may ever show the local mark, and this is what the bottom status pill
    /// reads so it cannot disagree with them.
    var hasLocalTurn: Bool {
        activities.values.contains { $0.kind.isLocalWeights }
    }

    /// True while any conversation is working, local or remote.
    ///
    /// No app caller yet (tests only): today's single-turn UI has nothing to
    /// ask it. Slice 4 is what needs it, for the controls that must stay
    /// enabled while SOME turn runs (the `switchModel` teardown guard reads
    /// the local half via `hasLocalTurn`).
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

    /// Forgets every turn.
    ///
    /// The reconciliation `ContentView` runs when the window's generating flag
    /// falls: with one turn in flight, "the flag is down" means nothing is
    /// running, so any entry still standing is stale and clearing it is what
    /// keeps an indicator from outliving its turn.
    ///
    /// This is the one line slice 4 must DELETE rather than add beside: once
    /// several turns can be live at once, "the flag fell" no longer means
    /// "nothing is running", and clearing every row here would blank the clocks
    /// of turns still queued behind the one that ended. Slice 4 replaces it with
    /// an `end(sessionId:)` for the session whose turn actually finished.
    func endAll() {
        guard !activities.isEmpty else { return }
        activities.removeAll()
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
        }
    }

    private var cloudName: String {
        providerDisplayName ?? "Cloud"
    }
}
