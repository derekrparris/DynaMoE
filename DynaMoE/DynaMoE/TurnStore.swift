//
//  TurnStore.swift
//  DynaMoE
//
//  Which conversations have a live turn, and what each turn's facts are.
//
//  The window used to hold those facts singly: one `isGeneratingText`, one
//  `generatingSessionId`, one `generationTask`, one `activeEngineTurnId`, one
//  `activeAgentTurnId`/`activeAgentTurnSessionId`, one `activeTurnMode`. None of
//  them was ever about the WINDOW — each is about a CONVERSATION — and holding
//  them singly is what made the app structurally single-turn.
//
//  This is that state, keyed by the conversation each fact belongs to, as a
//  plain value type so the invariants can be tested without a window, an
//  engine, or a model. `ContentView` owns one and every read goes through it;
//  nothing else may keep a second copy of any of these facts.
//
//  Three rules carry the whole design:
//
//  1. **Ownership is (session, id), not id.** `ownsGeneration(id)` was a
//     monotonic counter, so a superseded task's check stayed true until the
//     NEXT launch moved the counter. `ownsTurn(sessionId:generationId:)` asks
//     the record itself, so a turn that has ended owns nothing — which is what
//     makes the ordering in `end` load-bearing.
//
//  2. **Ending is one operation.** `end` removes the record and the
//     conversation's mode together, so no exit path can clear half a turn and
//     leave the other half refusing sends or drawing a Stop.
//
//  3. **A park is identified by its token, never by "is anything queued".**
//     Queued sends have their own lifetime, and two of them can stand for the
//     same conversation in sequence (a preemption retry that loses its claim
//     re-enters the slot wait inside the outer task). A park therefore mints a
//     token and only that token may end it; clearing by state alone let an
//     outer task's exit blank the record of the inner wait it had just created,
//     which reopened the send gate and dropped the Stop control for the rest of
//     that wait.
//

import Foundation

/// One conversation's live turn.
nonisolated struct TurnRecord: Equatable, Sendable {
    /// The id this turn minted from the window's `generationId` counter.
    /// Nil while the send is only QUEUED: nothing has launched, so nothing has
    /// minted for it, and a finished step that is still unwinding must not read
    /// the wait as ownership of its own state.
    var generationId: UInt64?
    /// The task driving the turn, so Stop and the teardown paths can reach it.
    ///
    /// Nil while queued. That is deliberate and not an omission: a park stands
    /// for a send that has not launched, and the handle a deferring step would
    /// leave behind is the FINISHED one (a continuation inherits it from
    /// `begin`), so keeping it would make the record vouch for work that is
    /// over. Nothing is lost by dropping it — the wait's own task is reachable
    /// through `deferredRelaunchTasks`, which Stop cancels through
    /// `cancelDeferredRelaunches`, and the send gate does not consult this
    /// field (it reads `isGenerating`, which a park keeps true).
    var task: Task<Void, Never>?
    /// The ENGINE turn, as the id `launchTurn` minted. Stop cancels by this id
    /// rather than by `cancelActiveTurn()`, which names no owner and therefore
    /// aborted whatever turn was current — a background subagent step or a
    /// server request — when the chat generation had no engine turn at all (a
    /// cloud turn, or a local turn still being prepared). A stale id is inert:
    /// the engine only cancels when it still matches its current turn.
    var engineTurnId: UInt64?
    /// True while this record is a send WAITING for the engine rather than a
    /// turn that launched. See `TurnStore.park`.
    var isQueued: Bool
    /// Names THIS park, so only the task that created it can end it.
    /// Nil for a record that launched. See `TurnStore.endPark`.
    var parkToken: UUID?

    init(
        generationId: UInt64? = nil,
        task: Task<Void, Never>? = nil,
        engineTurnId: UInt64? = nil,
        isQueued: Bool = false,
        parkToken: UUID? = nil
    ) {
        self.generationId = generationId
        self.task = task
        self.engineTurnId = engineTurnId
        self.isQueued = isQueued
        self.parkToken = parkToken
    }
}

/// The operator TURN whose generation is (or was last) active in a
/// conversation: minted on a fresh send, carried by every continuation of that
/// send.
///
/// Deliberately a SEPARATE lifetime from `TurnRecord`, because it OUTLIVES the
/// turn it was minted for: a continuation arriving after the turn's record is
/// gone still carries it. That is why the old code kept `activeAgentTurnId`
/// beside `isGeneratingText` instead of deriving it, and keying it by
/// conversation is what stops two turns overwriting one slot — a
/// `spawn_subagent` issued by the second turn would otherwise be parented to the
/// first's chat.
nonisolated struct TurnIdentity: Equatable, Sendable {
    let agentTurnId: UUID
    /// The agent mode this TURN started in. A continuation re-enters
    /// `startAutoregressiveGeneration` after the conversation may have been
    /// deleted (retention, a manual delete), and re-deriving the mode from a
    /// missing session silently resumed the coder in the middle of a plan turn.
    /// Resolved once at step 0 and carried by value for every later step; nil
    /// again once the turn is stopped.
    var mode: AgentMode?
}

/// Every live turn, keyed by the conversation each writes into.
///
/// `@MainActor` because that is where the window drives it, and because the
/// whole point is that it is read and written in the same turn of the run loop
/// as the state it guards.
@MainActor
struct TurnStore {
    private(set) var records: [UUID: TurnRecord] = [:]
    private(set) var identities: [UUID: TurnIdentity] = [:]
    /// Monotonic id for a live generation, minted once per launch. A cancelled
    /// task that has already been superseded (interrupt + replacement, or a
    /// scheduled continuation) must not clear this generation's task handle/UI
    /// flags, record a prefix, or schedule another turn — see `ownsTurn`. The
    /// counter stays global on purpose: it is the only fact that must never
    /// repeat, whoever asks.
    private var lastGenerationId: UInt64 = 0

    // MARK: - Questions

    /// True while any conversation is generating. Derived, never assigned:
    /// nothing can be running that the store does not name.
    var isGenerating: Bool { !records.isEmpty }

    /// True while any conversation's turn has a task driving it.
    var hasLiveTask: Bool { records.values.contains { $0.task != nil } }

    /// The conversations with a live turn, for retention and reconciliation.
    var liveSessionIds: Set<UUID> { Set(records.keys) }

    /// Every conversation a turn fact is held for. An identity survives its
    /// turn on purpose, so deletion has to purge it through `forget`; nothing
    /// in the window asks this question yet, and the only caller today is the
    /// test that pins `forget`'s completeness. Kept rather than derived away
    /// because it is the honest name for "did an identity leak", which slice
    /// 4's concurrent turns will want to assert.
    var knownSessionIds: Set<UUID> { Set(identities.keys) }

    /// The conversation whose turn a composer should draw as live.
    ///
    /// Today the store holds at most one record, so this is simply its key.
    /// Slice 4 makes it a question ("which of several") rather than an answer.
    var liveSessionId: UUID? { records.keys.first }

    func record(_ sessionId: UUID?) -> TurnRecord? {
        guard let sessionId else { return nil }
        return records[sessionId]
    }

    /// The live task for a conversation, if its turn has one.
    func liveTask(_ sessionId: UUID?) -> Task<Void, Never>? {
        guard let sessionId else { return nil }
        return records[sessionId]?.task
    }

    func identity(_ sessionId: UUID?) -> TurnIdentity? {
        guard let sessionId else { return nil }
        return identities[sessionId]
    }

    func mode(_ sessionId: UUID?) -> AgentMode? {
        identity(sessionId)?.mode
    }

    /// True when the given generation still owns its conversation's turn.
    /// Cancellation alone is not enough to mutate that state:
    /// `interruptAndSendMessage` starts a replacement shortly after cancelling,
    /// so a cancelled task that cleared the replacement's record would silently
    /// disarm it (Stop would no longer cancel it).
    ///
    /// Keyed by SESSION as well as id. The id alone was exact while the window
    /// could hold one generation; the store can hold several, and an id that has
    /// moved to another conversation's record is not this turn's to touch.
    func ownsTurn(sessionId: UUID?, generationId: UInt64) -> Bool {
        guard let sessionId else { return false }
        return records[sessionId]?.generationId == generationId
    }

    // MARK: - Writes

    /// Records a turn for a conversation and returns the id it minted.
    ///
    /// The single writer of a live record. A FRESH turn replaces whatever was
    /// there (a send may only start when the gate is open, and the one record it
    /// can then be replacing is its own parked wait); a CONTINUATION re-asserts
    /// the record its own step already has, keeping the task handle so a Stop
    /// between two steps still reaches the turn.
    ///
    /// A continuation with no standing record is a step arriving after its
    /// conversation was deleted: it still gets a record, because the launch
    /// paths re-read it to decide whether they still own the turn, and their own
    /// exits remove it.
    @discardableResult
    mutating func begin(sessionId: UUID, isContinuation: Bool) -> UInt64 {
        lastGenerationId &+= 1
        let id = lastGenerationId
        let existing = records[sessionId]
        records[sessionId] = TurnRecord(
            generationId: id,
            // Only a CONTINUATION inherits the previous step's handle, so a Stop
            // between two steps still reaches the turn. A fresh turn must not
            // inherit anything: a record stranded by an abandoned relaunch would
            // otherwise hand its finished handle to the next send, which is the
            // shape that made the old flag unreleasable.
            task: isContinuation ? existing?.task : nil,
            engineTurnId: isContinuation ? existing?.engineTurnId : nil,
            isQueued: false
        )
        return id
    }

    /// Parks a send that was ACCEPTED but is waiting for the engine, as a record
    /// with no task and no generation id, and returns the token naming this
    /// park. Only that token may end it (see `endPark`).
    ///
    /// The composer draws Stop from the store, so without this record the
    /// operator has no control at all for the whole wait — seconds to tens of
    /// seconds on a large prefill — and the preemption the wait eventually fires
    /// looks like an unexplained model stop. `isQueued` is what keeps the record
    /// from vouching for a generation that has not happened: a step still
    /// unwinding from the turn that deferred will not find itself owning
    /// anything.
    ///
    /// Replaces whatever stands, INCLUDING this turn's own previous step. A
    /// continuation arrives here with the finished step's handle still on the
    /// record (`begin` preserves it, so a Stop between two steps reaches the
    /// turn), so guarding on `task == nil` would make the park a no-op for
    /// exactly the case that needs it: the record would keep the old generation
    /// id, the old engine turn and `isQueued == false`, and when the relaunch was
    /// abandoned the end would refuse it too. `isGenerating` would stay true over
    /// a finished task and every composer would refuse sends until the operator
    /// pressed Stop. Dropping the handle is what the old code did explicitly, and
    /// it is what lets the record say the one thing a park means: nothing is
    /// running, something is waiting.
    @discardableResult
    mutating func park(sessionId: UUID) -> UUID {
        let token = UUID()
        records[sessionId] = TurnRecord(isQueued: true, parkToken: token)
        return token
    }

    /// Drops a parked record, but only the park its own task created.
    ///
    /// The token is the guard, and it has to be: two parks can stand for the same
    /// conversation in sequence. A preemption retry that loses its claim
    /// re-enters the slot wait from INSIDE the outer task, which parks again and
    /// registers its own wait; the outer task then unwinds and would clear the
    /// inner wait's record if it cleared by state alone. That record is the only
    /// thing holding the send gate shut and the Stop control drawn for as long as
    /// the inner wait lasts, so blanking it accepted a second send for the same
    /// prompt, which the inner wait then launched as a duplicate turn.
    @discardableResult
    mutating func endPark(sessionId: UUID?, token: UUID) -> Bool {
        guard let sessionId,
              let record = records[sessionId],
              record.isQueued,
              record.parkToken == token else { return false }
        records.removeValue(forKey: sessionId)
        return true
    }

    /// Forgets a conversation's turn and the mode it started in. Idempotent.
    ///
    /// The single terminator every exit path calls, so no path has to know the
    /// other fields: a record that is gone cannot refuse a send, draw a Stop, or
    /// keep a conversation pinned against retention. The IDENTITY itself stays,
    /// because it outlives the turn it was minted for on purpose — a
    /// continuation may legitimately arrive afterwards and carry it. Only
    /// `forget` removes that.
    mutating func end(_ sessionId: UUID?) {
        guard let sessionId, records[sessionId] != nil else { return }
        records.removeValue(forKey: sessionId)
        // A continuation that somehow arrives after the turn is over must not
        // inherit its mode; the next send resolves a fresh one at step 0.
        identities[sessionId]?.mode = nil
    }

    /// Forgets everything held for a conversation, including its identity.
    ///
    /// For conversations that no longer exist. The identity survives an ordinary
    /// end so a continuation can still carry it, but a DELETED conversation has
    /// no continuations left to serve, and holding an entry per conversation ever
    /// generated in is a leak the single-slot version could not have had.
    mutating func forget(_ sessionId: UUID?) {
        guard let sessionId else { return }
        records.removeValue(forKey: sessionId)
        identities.removeValue(forKey: sessionId)
    }

    mutating func setTask(_ task: Task<Void, Never>?, for sessionId: UUID) {
        records[sessionId]?.task = task
    }

    mutating func setEngineTurnId(_ engineTurnId: UInt64?, for sessionId: UUID) {
        records[sessionId]?.engineTurnId = engineTurnId
    }

    /// Records the operator turn whose generation is now active, replacing any
    /// the conversation carried before.
    mutating func beginIdentity(sessionId: UUID, agentTurnId: UUID) {
        identities[sessionId] = TurnIdentity(agentTurnId: agentTurnId, mode: nil)
    }

    /// Carries the identity forward for a continuation, or mints a fresh one.
    /// Returns the turn id the step must use.
    @discardableResult
    mutating func continueIdentity(sessionId: UUID, isContinuation: Bool) -> UUID {
        if isContinuation, let existing = identities[sessionId] {
            return existing.agentTurnId
        }
        let agentTurnId = UUID()
        identities[sessionId] = TurnIdentity(agentTurnId: agentTurnId, mode: nil)
        return agentTurnId
    }

    mutating func setMode(_ mode: AgentMode, for sessionId: UUID) {
        identities[sessionId]?.mode = mode
    }

    /// Parks still waiting, for the whole-window cancellation paths.
    ///
    /// A snapshot rather than a live view: the caller ends them while iterating,
    /// and mutating a dictionary during its own iteration is the kind of thing
    /// that works until it does not.
    var parkedSessionIds: [UUID] {
        records.compactMap { $0.value.isQueued ? $0.key : nil }
    }
}
