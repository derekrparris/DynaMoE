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

/// The sampling settings a turn resolved when it was admitted.
///
/// On the RECORD for the same reason `guardState` and `toolSet` are: it
/// describes a TURN, and the window's copy of it is shared.
///
/// The window holds these as `@State` (the composer's sliders and system
/// prompt), and `applyProfile` writes them on SELECTION as well as on send —
/// `prepareCloudTurnWithoutEngine` and `applyLocalConversationProfile` both
/// call it, and both fire from the selection observer. So selecting a cloud
/// chat while a local agent turn streams overwrote the temperature, penalties
/// and system prompt that turn's NEXT step would re-encode with. Slice 5a fixed
/// the ENGINE half of that (a cloud selection no longer stops a local turn);
/// this is the settings half, which was left global.
///
/// A LOCAL turn is the one that needs it, and the reason is structural rather
/// than incidental: its loop is not one call. Every step re-enters
/// `startAutoregressiveGeneration`, which rebuilds `cleanSystem` from the
/// system prompt and a fresh `TurnSampling` from the sliders — so a value
/// written to `@State` between two steps lands on the turn. A CLOUD turn's
/// whole loop is one call, and it reads these once at entry, so it has no
/// per-step re-read to protect; it still records them, because a record that
/// does not say what its turn samples with is a record the next reader has to
/// re-derive.
///
/// Deliberately NOT included: the JetSpec knobs. `applyProfile` writes those to
/// `@AppStorage`, which is `UserDefaults`, and `CompletionEngine.launchTurn`
/// reads them from there itself — so they are process-wide by construction and
/// cannot be scoped to a turn without threading them through
/// `CompletionTurnRequest`. That gap is real and is not closed here.
nonisolated struct TurnSamplingSnapshot: Equatable, Sendable {
    var temperature: Float
    var topP: Float
    var minP: Float
    var topK: Int
    var repetitionPenalty: Float
    var presencePenalty: Float
    var maxNewTokens: Int
    /// The system prompt this turn's prompt is built FROM.
    ///
    /// The two backends mean slightly different things by it, and the
    /// difference is real rather than sloppy:
    ///
    ///  * LOCAL — the RAW user prompt, before `buildEffectiveSystemPrompt`
    ///    folds in the model config, the summary and the temporal block. The
    ///    folded result is derived per step from this, so a mid-turn model swap
    ///    still re-renders against the live config rather than a frozen one.
    ///  * CLOUD — the already-built persona, because that path sends it
    ///    verbatim as a leading system message and folds nothing per step.
    ///
    /// What the field promises either way is the one thing both need: the value
    /// this turn started with, rather than whatever the window holds now.
    var systemPrompt: String
}

/// One conversation's live turn.
nonisolated struct TurnRecord: Equatable, Sendable {
    /// Equality is FIELD by field except `toolSet`, which is a reference: two
    /// records holding the same set are the same record, and two holding
    /// different sets are not — so identity is the correct comparison and a deep
    /// one would both duplicate the lock and compare a mutable surface whose
    /// contents change as the turn runs.
    ///
    /// Stated explicitly rather than left to synthesis, because synthesis stopped
    /// and said so the moment a reference field arrived, which is the compiler
    /// asking the right question.
    static func == (lhs: TurnRecord, rhs: TurnRecord) -> Bool {
        lhs.generationId == rhs.generationId
            && lhs.task == rhs.task
            && lhs.engineTurnId == rhs.engineTurnId
            && lhs.isQueued == rhs.isQueued
            && lhs.parkToken == rhs.parkToken
            && lhs.preflightToken == rhs.preflightToken
            && lhs.kind == rhs.kind
            && lhs.runsAgentLoop == rhs.runsAgentLoop
            && lhs.guardState == rhs.guardState
            && lhs.toolSet === rhs.toolSet
            && lhs.sampling == rhs.sampling
    }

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
    /// field: it asks the resource questions (`hasEngineTurn`, `hasAgentTurn`,
    /// `hasAppleFoundationModelTurn`), and a park answers the one it is waiting
    /// for through `kind`/`runsAgentLoop`, which `park` also requires.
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
    /// Names THIS local context pre-flight pass while it is compacting, so only
    /// the task that started it can end its park, and Stop / model swap / session
    /// deletion can find and cancel it. Nil for a launched turn or an ordinary
    /// slot-wait park.
    var preflightToken: UUID?
    /// The backend answering this turn, resolved by the send path at admission.
    ///
    /// Carried on the RECORD rather than re-derived, because slice 4 asks two
    /// questions the window used to answer with one flag, and both are about a
    /// SPECIFIC turn: "is the single-flight engine taken" (`hasEngineTurn`) and
    /// "is the process-global agent surface taken" (`hasAgentTurn`). Re-deriving
    /// either from the conversation's live model fields would answer with what
    /// the chat is pointed at NOW, which a `switchModel` mid-turn can change —
    /// and a turn whose backend moved under it would stop holding the resource
    /// it is actually using.
    var kind: SessionActivity.Kind
    /// Whether this turn runs the agent loop.
    ///
    /// No longer a mutual-exclusion claim: as of slice 4b each agent turn owns
    /// its own `guardState`, so several may run at once. It still says which
    /// backends carry a tool surface, which the send gate, the mode-change lock
    /// and the grammar-sync rules all need to know.
    var runsAgentLoop: Bool
    /// This turn's loop-guard counters — the failure streaks, the repeat
    /// fingerprints, the search budget.
    ///
    /// On the RECORD rather than on the harness because they describe a TURN:
    /// shared, a second agent turn's start zeroed the streaks the first was
    /// still accumulating, which is the whole reason `hasAgentTurn` used to
    /// admit only one. Carried like `task` and `engineTurnId` and preserved
    /// across a continuation the same way — a turn's steps are one run, so the
    /// streak a turn has built up must survive the boundary between two of
    /// them, or a model could loop one step under the limit forever.
    ///
    /// Defaulted rather than required: a record that claims no agent loop never
    /// reads it. `begin` is what mints a live one — fresh for a new turn, carried
    /// forward for a continuation — so the state's lifetime is the turn's.
    var guardState = AgentRunGuardState()
    /// This turn's own loaded tool set, for an agent turn.
    ///
    /// On the RECORD for the same reason `guardState` is: it describes a TURN.
    /// Shared, one turn's `tools_load` or search-guard unload moved the surface
    /// under a neighbour — the neighbour kept sending `tools` that no longer
    /// included a tool while its own `webSearchDisabled` still said false, so the
    /// two disagreed about the surface and the guard believed it had escalated
    /// only one of them.
    ///
    /// Nil for a turn that runs no agent loop (a cloud plain-chat turn, the
    /// on-device model), which is exactly when nothing reads it, and nil for a
    /// turn that has not yet built one. `begin` mints a fresh set for a new turn
    /// and CARRIES the existing one across a continuation, because a run's steps
    /// are one run: a `tools_load` in step 0 must still be loaded in step 1.
    ///
    /// A reference on an otherwise-value record, deliberately: the loops hand it
    /// to `executeTool` so the tool mutates the SAME set the next step reads,
    /// without the set being rebuilt (and losing a mid-run load) at every step
    /// boundary.
    var toolSet: AgentTurnToolSet?

    // There is deliberately NO `agentMode` field here. It used to be one: the
    // send gate read it to refuse a second agent turn in a different mode,
    // because `activeMode`, plan mode's armed tools and the grammar registry
    // were one process-global surface. Slice 5b made the loaded set per turn
    // and made the registry rebuild defer under a live neighbour, so the gate
    // has no mode term (see `sendGateVerdict`) and the field had no reader left
    // but synthesized `Equatable`. Removed rather than kept as unused API, the
    // same ruling that took `agentSessionIds` out of slice 4b.
    //
    // The turn's mode is still recorded, in the one place that reads it: the
    // IDENTITY (`TurnIdentity.mode`, written by `setMode` and read by `mode(_:)`
    // so a continuation reuses the mode its run started with after the
    // conversation may have been deleted). `begin` still takes the mode as an
    // argument because it is what arms a plan turn's read core into the turn's
    // own set — see `makeToolSet`.

    /// What this turn samples with, resolved at admission.
    ///
    /// On the RECORD because the window's copy is shared: `applyProfile` writes
    /// the sliders and the system prompt on SELECTION, so a cloud chat selected
    /// mid-turn overwrote the values a local turn's next step re-encoded with.
    /// See `TurnSamplingSnapshot`.
    ///
    /// Optional only because a PARK has not resolved one yet — nothing is
    /// sampling while a send waits for the engine. `begin` requires it for a
    /// fresh turn and carries it across a continuation, so a live turn always
    /// has one; a reader that finds nil is reading a park, which runs no step.
    var sampling: TurnSamplingSnapshot?

    init(
        generationId: UInt64? = nil,
        task: Task<Void, Never>? = nil,
        engineTurnId: UInt64? = nil,
        isQueued: Bool = false,
        parkToken: UUID? = nil,
        preflightToken: UUID? = nil,
        // No defaults, deliberately. A record that does not say which backend
        // it is on is a record the engine guard cannot reason about, and
        // defaulting to the local value would silently claim the single-flight
        // engine for a cloud turn — the one mistake this slice exists to make
        // impossible. `TurnStore.begin` and `park` are the only constructors
        // outside this file, and both also require the two facts.
        kind: SessionActivity.Kind,
        runsAgentLoop: Bool,
        guardState: AgentRunGuardState = AgentRunGuardState(),
        toolSet: AgentTurnToolSet? = nil,
        // Defaulted, unlike the three above, and the difference is honest
        // rather than convenient: a PARK has resolved no sampling settings
        // because nothing is sampling yet, and `begin` is the only site that
        // has a live turn to describe.
        sampling: TurnSamplingSnapshot? = nil
    ) {
        self.generationId = generationId
        self.task = task
        self.engineTurnId = engineTurnId
        self.isQueued = isQueued
        self.parkToken = parkToken
        self.preflightToken = preflightToken
        self.kind = kind
        self.runsAgentLoop = runsAgentLoop
        self.guardState = guardState
        self.toolSet = toolSet
        self.sampling = sampling
    }
}

/// What a send owes the process-wide engine before it may run.
///
/// Two answers, and the distinction that matters is whether the send is allowed
/// to unmap mappings and reset buffers — which is what settling the engine does.
nonisolated enum EngineInstallRequirement: Equatable, Sendable {
    /// The engine must hold this conversation's model before the turn starts.
    /// Settling it may stop a background turn and reset the shared buffers,
    /// which is exactly what the single-flight rules are there to make safe.
    ///
    /// The default for every backend, including the on-device model: its
    /// activation releases the resident weights too. A new backend has to opt
    /// OUT of touching the engine, so forgetting this cannot silently leave a
    /// turn running on a model nobody installed.
    case mustSettleEngine
    /// This send reads none of the engine's buffers, so it must not install,
    /// unload, or await the engine. Doing so is what killed a local turn
    /// streaming in another chat.
    ///
    /// A CLOUD send, and only a cloud send: it is the one backend whose turn
    /// takes no engine slot, reads no mapping and samples nothing locally, so
    /// there is nothing for it to settle.
    case mustNotTouchEngine
}

/// Which backend a send is about to run on, and what that means for admission.
///
/// A send and the turn it becomes have to agree about the backend, because the
/// answer decides two things the window cannot check afterwards: which gate the
/// send must pass (`TurnStore`'s resource claims) and which dispatch branch will
/// actually run it. Before this type existed, `handleSendMessage` derived the
/// kind from `SessionActivity.Kind.resolve` — whose precedence puts cloud ahead
/// of the on-device model — and then dispatched by testing the on-device model
/// FIRST. A conversation carrying both facts (an on-device model id on a chat
/// that also resolves a cloud address) was therefore gated as a cloud send and
/// launched as an on-device turn: the gate skipped both the engine guard and
/// the on-device capacity check, and a second on-device turn was admitted
/// against a backend held at capacity one.
///
/// So the precedence lives HERE, once, and both the gate and the dispatch read
/// it. The order is the DISPATCH's, not the sidebar's: the on-device model runs
/// exactly the chats `sessionUsesAppleFoundationModel` claims, so it is decided
/// first, and a conversation that resolves a cloud provider after that is a
/// cloud send. The read model draws the same answer: `SessionActivity.Kind
/// .resolve` takes the live record's kind first (that record was written from
/// this type's answer at admission), and keeps its own cloud-first order only
/// as the fallback for a row with no record, where the explicit provider of a
/// send that has already resolved wins. The two do not disagree about any
/// conversation that reaches a dispatch, because this type is what the
/// dispatch consults.
///
/// Pure, and that is the point: the send gate, the three dispatch branches and
/// the store's record all take their answer from one value, so they cannot
/// drift apart without a test noticing.
nonisolated struct TurnAdmission: Equatable, Sendable {
    /// Which backend's resources this send claims.
    let kind: SessionActivity.Kind
    /// Whether this send runs the agent loop, i.e. roots a tool surface and owns
    /// an `AgentRunGuardState` of its own.
    ///
    /// No longer a mutual-exclusion claim (slice 4b), and no longer a mode
    /// claim either: the loaded set is per turn (`AgentTurnToolSet`), the
    /// grammar registry's rebuild defers under a live neighbour, and the send
    /// gate has no mode term. What it still decides is which dispatch branch
    /// runs a tool loop and whether the turn carries a tool set at all.
    let runsAgentLoop: Bool

    /// Whether this send renders the start-of-turn subagent relay ITSELF, as a
    /// hidden `isPromptOnly` row in the conversation.
    ///
    /// Exactly the non-cloud backends: the weights engine and the on-device
    /// model both build their prompt from the stored transcript, so a hidden
    /// row is how a completed report reaches them. A CLOUD turn does not — its
    /// reports ride a trailing directive composed inside `startCloudGeneration`
    /// and re-read per step, and `CloudMessageAssembler` skips `isPromptOnly`
    /// rows by design, so a row inserted for a cloud send is one the provider
    /// never sees and the next send has to strip.
    ///
    /// Pure and on the admission, next to the kind it is derived from, because
    /// this is a rule about the backend and not a fact about the window: the
    /// gate, the record and the dispatch all already read this value, and the
    /// relay is one more answer that must not be re-derived beside them.
    var carriesLocalSubagentRelay: Bool { !kind.isCloud }

    /// Whether this send must TOUCH the installed engine before it can run.
    ///
    /// The engine is one process-wide resource: `installedModelPath`,
    /// `activeLoadedModelPath`, the KV cache, the shard mappings and the
    /// working-set budget all describe the model the whole app is running.
    /// `ensureModelLoaded` used to make EVERY send install its own model there,
    /// which is why a cloud send in one chat tore down the local weights a turn
    /// in another chat was still streaming from — `completeModelSwitch` calls
    /// `coordinateCloudModelActivation`, and that releases the engine.
    ///
    /// So the rule is: only a send that will SAMPLE on the engine may settle it.
    /// A cloud turn sends bytes to a provider and reads none of that state; the
    /// conversation's model fields ADDRESS it, and nothing else.
    ///
    /// Returned as a value rather than tested inline at the call site because
    /// `ensureModelLoaded` has three callers (a fresh send, an interrupt
    /// replacement and the dequeued-prompt path) plus the selection observer,
    /// and a rule that lives in four `if`s is one that will drift. Pure, so it
    /// is pinned by a test that needs no window and no engine.
    ///
    /// Deliberately NOT `.mustNotTouchEngine` for the on-device model. Its
    /// activation also releases the resident weights, which is the same hazard
    /// for a background local turn — but the on-device model is held at
    /// capacity one behind a gate that already refuses a second AFM turn, and
    /// narrowing its activation is a separate change from the one this slice
    /// makes. The weights engine's buffer lifetime is what a concurrent cloud
    /// turn actually threatened, and that is what this answers.
    var engineInstallRequirement: EngineInstallRequirement {
        kind.isCloud ? .mustNotTouchEngine : .mustSettleEngine
    }

    /// The admission decision for one conversation.
    ///
    /// - Parameters:
    ///   - requestedAgentTools: the conversation's own agent-tools choice,
    ///     already defaulted by the caller (`isAgentToolsEnabled ?? default`).
    ///     Passed as a plain `Bool` rather than a `ChatSession` so this file
    ///     keeps knowing nothing about chat sessions.
    ///   - cloudProviderId: the provider the conversation resolves to, if any.
    ///     Resolved by the caller because only it can reach the registry.
    ///   - usesAppleFoundationModel: whether the conversation runs on the
    ///     on-device model. Tested FIRST, matching the dispatch.
    ///   - cloudModelSupportsTools: whether the resolved cloud model is
    ///     registered as able to call tools. `nil` when no provider resolved.
    static func resolve(
        requestedAgentTools: Bool,
        cloudProviderId: String?,
        usesAppleFoundationModel: Bool,
        cloudModelSupportsTools: Bool? = nil
    ) -> TurnAdmission {
        // Dispatch order: on-device first, then cloud, then the weights engine.
        if usesAppleFoundationModel {
            // Plain chat only. The system model has no tool loop, so it neither
            // needs nor claims the shared agent surface — which is exactly why
            // its record claims neither resource and a cloud turn can stream
            // beside it.
            return TurnAdmission(kind: .appleFoundationModel, runsAgentLoop: false)
        }
        if let cloudProviderId {
            // The agent half of a cloud send is the conversation's request AND
            // the model's capability: a model registered under the provider's
            // no-tools key is sent as plain chat, and the send path says so in
            // the transcript. An unregistered spec defaults to supporting tools,
            // matching every other reader of the registry.
            let requested = requestedAgentTools
            let capable = cloudModelSupportsTools ?? true
            return TurnAdmission(
                kind: .cloud(providerId: cloudProviderId),
                runsAgentLoop: requested && capable
            )
        }
        return TurnAdmission(kind: .localWeights, runsAgentLoop: requestedAgentTools)
    }
}

/// What the store says about one send's chance of starting.
///
/// The gate's resource half as a value, so `handleSendMessage`'s conditions have
/// a witness that does not go through the window. See
/// `TurnStore.sendGateVerdict(for:sessionId:)`.
nonisolated enum SendGateVerdict: Equatable, Sendable {
    case allowed
    /// This conversation already has a turn, on any backend.
    case refusedConversationBusy
    /// The single-flight engine is held by another conversation.
    case refusedEngineBusy(holder: UUID?)
    /// The on-device model is answering in another conversation.
    case refusedAppleFoundationModelBusy(holder: UUID?)
}

/// The live counters the header pill draws for ONE conversation.
///
/// Keyed per conversation for the same reason every other fact in this file is:
/// two turns can stream at once, and a single pair of counters meant the header
/// of whichever chat was on screen reported the other chat's speed. Removed
/// with the record, so a finished turn leaves no figure behind.
nonisolated struct TurnTelemetry: Equatable, Sendable {
    var tokensPerSecond: Double = 0
    var totalTokens: Int = 0
    /// JetSpec's mean accepted-draft length, and how many drafts it accepted,
    /// for the turn. Keyed here for the same reason the rates are: the badge
    /// sits in the same header pill, belongs to ONE conversation, and used to
    /// be window-flat state a previous local turn left behind for whichever
    /// chat was visible. The default is the value the pill reads as "nothing
    /// measured" (`> 1.0` is what draws the badge).
    var jetSpecMeanTau: Double = 1
    var jetSpecDraftAccepted: Int = 0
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
    /// The live counters of each turn, keyed with it and removed with it. Every
    /// entry has a record; see `TurnTelemetry` and `setTelemetry`.
    private(set) var telemetry: [UUID: TurnTelemetry] = [:]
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

    /// Every conversation currently asking for the single-flight engine.
    ///
    /// What a `switchModel`, a load and `reconcileEngineWithSelection` must ask
    /// instead of `isGenerating`: a live CLOUD turn neither holds the engine nor
    /// reads its buffers, so tearing one down for a local model swap destroyed
    /// work that a swap does not have to touch. Parked sends are included — a
    /// send waiting for the slot is one whose relaunch a swap must still cancel
    /// (it would otherwise launch against the outgoing engine), which is the
    /// behaviour the old whole-window flag gave it.
    var engineSessionIds: Set<UUID> {
        Set(records.filter { $0.value.kind.isLocalWeights }.keys)
    }

    /// True while any conversation holds or waits for the engine.
    var hasEngineTurn: Bool { records.values.contains { $0.kind.isLocalWeights } }

    /// True while any live turn is an AGENT turn.
    ///
    /// As of slice 4b this is no longer a mutual-exclusion claim. Each agent
    /// turn owns its own `AgentRunGuardState` (see `TurnRecord.guardState`), so
    /// the loop guards that used to force one-at-a-time are per turn and two
    /// runs can no longer zero each other's streaks. The loaded SET is per turn
    /// too (`AgentTurnToolSet`), and the grammar registry's rebuild defers while
    /// a neighbour generates (`AgentHarness.anotherTurnIsGenerating`), so an
    /// agent turn no longer excludes another by mode either — see
    /// `sendGateVerdict`.
    ///
    /// What it still answers is "is a tool surface live anywhere": its one
    /// production reader is `retirePlanModeUnsupportedByActiveBackend`
    /// (`ContentView`), which consults it before touching the harness's
    /// process-global mode. The sidebar's read model does NOT use it — that
    /// reads `liveSessionIds` / `activityRegistry` — and the send gate has no
    /// term for it any more (see `sendGateVerdict`).
    ///
    /// A plain-chat turn binds none of it (it sends `tools: []` and executes
    /// nothing), so it does not count here.
    var hasAgentTurn: Bool { records.values.contains { $0.runsAgentLoop } }

    /// True while THIS conversation's own turn is live — the only thing that
    /// locks its agent mode.
    ///
    /// The mode belongs to the CONVERSATION (`ChatSession.agentMode`), and the
    /// harness's `activeMode` is a claim a SEND asserts, not a window lock: an
    /// idle chat's mode is its own business even while a neighbour generates.
    /// Before concurrent turns the two questions had one answer, which is why
    /// the mode-change lock used to be `hasAgentTurn || hasEngineTurn` and
    /// disabled the Plan pill in every chat whenever anything ran anywhere.
    ///
    /// A parked send counts: it has already claimed its mode and will assert it
    /// the moment it launches.
    ///
    /// A PLAIN-CHAT turn counts too, and that is a deliberate tightening rather
    /// than an oversight. The predicate this replaced
    /// (`hasAgentTurn || hasEngineTurn || teardown != nil`) was false for a
    /// plain cloud turn, so the pill stayed enabled mid-turn. A plain turn has
    /// no tool surface and no directive, so flipping under it was harmless —
    /// but "this conversation has a turn" is one rule with no per-backend
    /// exception to reason about, and the pill is only disabled for the length
    /// of that turn.
    ///
    /// `generationTeardownTask` is deliberately NOT a term, and the old
    /// predicate's comment said it had to be ("a stopped turn still unwinding
    /// holds the surface with no record left"). What a teardown holds is the
    /// ENGINE, not this conversation's mode, and the two things a mode change
    /// writes are safe under it: the conversation's own mode field is what the
    /// unwinding turn never re-reads (its mode is the identity's, fixed at step
    /// 0), and the prefix invalidation can only be undone by that turn's late
    /// `recordTurn`, whose pin is reused only for a token-identical prefix
    /// (`PrefixCacheManager.findCommonPrefix` compares ids), so a re-pinned
    /// prefix can never be spliced into a differently-rendered prompt. The
    /// teardown also still gates the actions that would run a turn under it:
    /// `handleSendMessage` refuses while it is non-nil, and `/compact` refuses
    /// for the reason it always did (an unwinding turn can still append
    /// messages). What it no longer does is disable a mode pill in an idle
    /// chat, which was the window-wide reading this method exists to drop.
    func modeChangeLocked(for sessionId: UUID?) -> Bool {
        record(sessionId) != nil
    }

    /// Whether a send may start, answered from what the store already holds.
    ///
    /// The send gate in `handleSendMessage` used to be a run of inline `if`s
    /// over these same queries, so the only way to witness it was to ask the
    /// store the same questions — which meant a condition could be deleted from
    /// the gate and every test stayed green. This is that decision as one pure
    /// function: the window keeps only the conditions that read WINDOW state
    /// (a teardown in flight, a model loading, attachments the model cannot
    /// see) and maps this verdict to its notices.
    ///
    /// There is deliberately NO mode term here. A differing agent mode used to
    /// be refused because `activeMode`, plan mode's armed tools and the grammar
    /// registry were all process-global; slice 5b made the loaded set per turn
    /// and made the registry rebuild defer under a live neighbour, and
    /// `setActiveMode` already refuses the rebuild while the engine is active.
    /// A cloud turn never reads the registry at all, and a local turn
    /// re-asserts its own mode at the start of every step. So two agent turns
    /// in different modes are admitted beside each other.
    func sendGateVerdict(
        for turn: TurnAdmission,
        sessionId: UUID
    ) -> SendGateVerdict {
        // One live turn per CONVERSATION, whatever the backend: two turns
        // writing one transcript would interleave their streamed frames.
        if records[sessionId] != nil { return .refusedConversationBusy }
        // The engine is single-flight. The asking conversation has no record
        // (checked above), so a holder here is always somebody else.
        if turn.kind.isLocalWeights, hasEngineTurn {
            return .refusedEngineBusy(holder: engineSessionId)
        }
        // The on-device model is held at capacity one.
        if turn.kind.isAppleFoundationModel, hasAppleFoundationModelTurn {
            return .refusedAppleFoundationModelBusy(holder: afmSessionIds.first)
        }
        return .allowed
    }

    /// True while any conversation is answering on the on-device model.
    ///
    /// Held at capacity one by the send gate until `AppleFoundationModelService`
    /// is proven re-entrant: the framework hands out one `LanguageModelSession`
    /// per turn, but the on-device model underneath it is a single system
    /// resource and nothing in this app has measured two turns against it at
    /// once. A second AFM send is refused with a status that names the
    /// conversation already using it, and the composer's own queue is the place
    /// to wait — the send gate does not grow a second kind of park for a
    /// backend that has never run two turns.
    var hasAppleFoundationModelTurn: Bool {
        records.values.contains { $0.kind.isAppleFoundationModel }
    }

    /// The conversations answering on the on-device model, for a refusal that
    /// names the one already holding it.
    var afmSessionIds: Set<UUID> {
        Set(records.filter { $0.value.kind.isAppleFoundationModel }.keys)
    }

    /// The conversation whose turn holds the ENGINE, for the paths that must
    /// tear down the engine and not somebody else's turn.
    ///
    /// `liveSessionId` used to be this — it was simply the one record's key. With
    /// several records "the live one" is not a question with an answer, so the
    /// paths that need a specific turn ask for it: Stop names the VISIBLE
    /// conversation, a model swap names the engine's holder, and neither may
    /// guess.
    ///
    /// A LAUNCHED turn wins over a park, and a park is only named when nothing
    /// launched. "Which of these holds the engine" is a question with an answer
    /// only while at most one engine record carries a task — the send gate plus
    /// the slot claim enforce it today, and no path can produce two — but
    /// `records` is a dictionary, so the fallback order has to be the MEANINGFUL
    /// one rather than map order. It matters: `stopEngineTurn` is what decides
    /// whether a model swap may proceed, and it publishes a teardown only for a
    /// turn that has a task. Naming a park while a running turn also held the
    /// engine would stop the park and let the swap unmap the running turn's
    /// mappings.
    var engineSessionId: UUID? {
        let engine = records.filter { $0.value.kind.isLocalWeights }
        return engine.first { $0.value.task != nil }?.key ?? engine.first?.key
    }

    /// One conversation's live counters, for the header pill it belongs to.
    /// A turn with no figure yet reports zeroes rather than nil so the caller
    /// does not branch on "has this turn measured anything".
    func telemetry(for sessionId: UUID?) -> TurnTelemetry {
        guard let sessionId else { return TurnTelemetry() }
        return telemetry[sessionId] ?? TurnTelemetry()
    }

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
    ///
    /// `kind` and `runsAgentLoop` describe the TURN and are REQUIRED — no
    /// defaults — for the reason the whole slice turns on: they are the send
    /// path's answer about which resources this turn claims, and a default would
    /// let a new call site record a turn that claims nothing, which reads as
    /// "this turn needs no engine" to a model swap. A continuation must pass
    /// them again rather than inherit them, because it is the send path that
    /// knows what the next step talks to.
    @discardableResult
    mutating func begin(
        sessionId: UUID,
        isContinuation: Bool,
        kind: SessionActivity.Kind,
        runsAgentLoop: Bool,
        // The turn's mode, used for ONE thing: a plan turn's set is armed with
        // its read core here (`makeToolSet`). It is not stored on the record —
        // see the note beside `toolSet` — and the mode a continuation reuses is
        // the identity's (`TurnIdentity.mode`), written by `setMode`.
        agentMode: AgentMode,
        // Every APP call site passes one, and that is the rule this field
        // exists to enforce: a record that does not say what its turn samples
        // with forces its loop to fall back to the window's shared `@State`,
        // which is the defect the field removes. A CONTINUATION may pass nil
        // and inherit, because its steps are one run and the settings were
        // fixed at step 0.
        //
        // The default is for callers with no window to read — the tests, which
        // drive the store as a state machine and have no profile to resolve.
        // It is NOT a licence for an app call site to omit the argument: nil
        // there is indistinguishable from a park, and the loop then samples
        // with whatever a chat selected in between left on `@State`.
        sampling: TurnSamplingSnapshot? = nil
    ) -> UInt64 {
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
            isQueued: false,
            kind: kind,
            runsAgentLoop: runsAgentLoop,
            // A CONTINUATION keeps the run's counters: its steps are one run, so
            // a streak built over step 0 must still bound step 1. A FRESH turn
            // starts from nothing — inheriting a finished turn's streaks would
            // charge the new turn for calls it never made, and could end it on
            // its first step.
            guardState: isContinuation ? (existing?.guardState ?? AgentRunGuardState()) : AgentRunGuardState(),
            // A CONTINUATION keeps the set: a run's steps are one run, so a
            // `tools_load` in step 0 must still be loaded in step 1 — rebuilding
            // here would silently drop a mid-run load and re-advertise a tool the
            // turn had deliberately unloaded. A FRESH turn starts from the process
            // default, which is what makes the set's lifetime the turn's rather
            // than the process's (the plan's third invariant).
            toolSet: isContinuation
                ? (existing?.toolSet
                    ?? Self.makeToolSet(runsAgentLoop: runsAgentLoop, agentMode: agentMode))
                : Self.makeToolSet(runsAgentLoop: runsAgentLoop, agentMode: agentMode),
            // Carried across a continuation for the same reason the counters
            // are, and it is the whole point of the field: a continuation that
            // re-read the window's `@State` would pick up whatever profile a
            // chat selected in between had written there. A caller that passes
            // one explicitly wins, so a step that deliberately re-resolves (a
            // model swap mid-run) can still say so.
            sampling: sampling ?? (isContinuation ? existing?.sampling : nil)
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
    /// `kind` and `runsAgentLoop` are required here for the same reason
    /// `begin`'s are: a park stands for a send that will claim resources the
    /// moment it launches, and a park that claimed nothing would let a swap walk
    /// over the wait it is supposed to cancel.
    ///
    /// The GUARD STATE is carried across, and that is not a nicety: a park is
    /// never a new run. The slot wait in `startAutoregressiveGeneration` is
    /// reachable by a CONTINUATION as well as by a fresh send, so a run that had
    /// built a failure or repeat streak and then queued behind another turn
    /// would relaunch at zero — the "loop one step under the limit forever" hole
    /// the counters exist to close. Preserving it is right for a fresh send too:
    /// a fresh send's record holds a fresh state already, so carrying it forward
    /// is the same as starting over.
    @discardableResult
    mutating func park(
        sessionId: UUID,
        kind: SessionActivity.Kind,
        runsAgentLoop: Bool,
        // The profile the send resolved BEFORE it waited. A fresh send can park
        // behind a preemption or the engine slot, and re-resolving at the
        // relaunch would read the window's `@State` again — after a selection
        // may have moved it. Nil inherits whatever stands, which is what a
        // continuation's park wants: its settings were fixed at step 0.
        sampling: TurnSamplingSnapshot? = nil
    ) -> UUID {
        let token = UUID()
        let existing = records[sessionId]
        records[sessionId] = TurnRecord(
            isQueued: true,
            parkToken: token,
            kind: kind,
            runsAgentLoop: runsAgentLoop,
            // A park that dropped this was the continuation hole: `begin` reads
            // the record it is replacing, so whatever stands here is what the
            // relaunch resumes from.
            guardState: existing?.guardState ?? AgentRunGuardState(),
            // Carried for the same reason the counters are: a park is never a new
            // run, so a wait must not lose the surface the run had built up.
            toolSet: existing?.toolSet,
            // The caller's when it has one, else whatever stands: a FRESH send
            // passes the profile it resolved before the wait, a continuation
            // inherits the one its run started with.
            sampling: sampling ?? existing?.sampling
        )
        return token
    }

    /// Parks a turn whose step is running a LOCAL context pre-flight compaction
    /// before its next launch.
    ///
    /// Unlike an ordinary `park` (which drops `task` and `engineTurnId` because
    /// nothing is running yet), a pre-flight park keeps the turn's `task` handle
    /// and `generationId` (so `ownsTurn` still recognizes the turn that entered
    /// pre-flight and `stopGeneration` cancels it), and records a
    /// `preflightToken` so the compaction's own exit can only drop ITS park.
    /// `isQueued` is true (no engine turn is running during the pass), and
    /// `kind` is `.localWeights` so `stopEngineTurn` / `engineSessionIds` also
    /// see it as holding the engine's turn state across a model swap or load.
    @discardableResult
    mutating func parkForPreflight(
        sessionId: UUID,
        kind: SessionActivity.Kind = .localWeights,
        runsAgentLoop: Bool,
        sampling: TurnSamplingSnapshot? = nil
    ) -> UUID {
        let token = UUID()
        let existing = records[sessionId]
        let mode = identities[sessionId]?.mode ?? .code
        records[sessionId] = TurnRecord(
            generationId: existing?.generationId,
            task: existing?.task,
            engineTurnId: existing?.engineTurnId,
            isQueued: true,
            parkToken: token,
            preflightToken: token,
            kind: kind,
            runsAgentLoop: runsAgentLoop,
            guardState: existing?.guardState ?? AgentRunGuardState(),
            // Carry the run's loaded set (or build one for a step-0 pre-flight
            // where `turns.begin` had not run yet) so `renderLocalWeightsPrompt`
            // and `sendToolSet` advertise the turn's own surface during the
            // compaction and on the relaunched step.
            toolSet: existing?.toolSet
                ?? Self.makeToolSet(runsAgentLoop: runsAgentLoop, agentMode: mode),
            sampling: sampling ?? existing?.sampling
        )
        return token
    }

    /// Attaches the pre-flight task to its standing park (or replaces `task` on
    /// the record for `sessionId` when `token` still names that park).
    mutating func setPreflightTask(
        _ task: Task<Void, Never>?,
        for sessionId: UUID,
        token: UUID
    ) {
        guard records[sessionId]?.preflightToken == token else { return }
        records[sessionId]?.task = task
    }

    /// Sessions currently running a local context pre-flight compaction.
    var preflightSessionIds: [UUID] {
        records.compactMap { $0.value.preflightToken != nil ? $0.key : nil }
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
        // The same rule `end` follows: the counters describe the turn whose
        // record just left, and `setTelemetry` refuses to create an entry with
        // no record beside it. Leaving them here stranded a conversation's
        // figures after an abandoned relaunch (Stop, a lost claim) with no
        // writer able to clean them up until its next turn or its deletion.
        telemetry.removeValue(forKey: sessionId)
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
        // The counters describe the turn that just ended, so they leave with it:
        // an entry with no record beside it is a figure for a conversation the
        // store does not name, and `setTelemetry` refuses to create one. Both
        // finalizers in `ContentView` therefore write the turn's last figure
        // BEFORE calling this.
        telemetry.removeValue(forKey: sessionId)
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
        telemetry.removeValue(forKey: sessionId)
    }

    /// Records a conversation's live counters. Called from the throttle that
    /// already gates the per-frame streaming writes, so this writes no more
    /// often than the view already redrew.
    ///
    /// Refuses when the conversation has no record, which is what makes
    /// `telemetry` live and die with the turns it describes: a stream that
    /// outlives its turn (a Stop, a superseded generation) cannot resurrect an
    /// entry `end` already removed, and no writer can leave a figure behind for
    /// a conversation the store does not name. The finalizers write their last
    /// figure BEFORE ending the turn for that reason.
    mutating func setTelemetry(_ counters: TurnTelemetry, for sessionId: UUID) {
        guard records[sessionId] != nil else { return }
        guard telemetry[sessionId] != counters else { return }
        telemetry[sessionId] = counters
    }

    /// The loaded set a NEW agent turn starts from: a copy of the process
    /// default, so the turn can mutate it without touching a neighbour.
    ///
    /// Nil for a turn that runs no agent loop, and that is not an optimization:
    /// a plain-chat cloud turn sends `tools: []` and executes nothing, so giving
    /// it a set would be a copy per turn that nothing reads.
    ///
    /// A PLAN turn's set is made self-contained here: the read core
    /// (`PlanModePolicy.coreToolNames`) is armed into the turn's own set from
    /// the catalog, rather than relying on the process default having been
    /// armed by a prior `setActiveMode(.plan)`. That reliance was the fragile
    /// part: `applyPlanMode` is a pure conversation write now (it does not call
    /// `setActiveMode`), so the only thing arming the default is the send's own
    /// assertion — and a re-assertion (`activeMode` already `.plan`) skips the
    /// arming block entirely, so a plan turn could start from a default that
    /// lacked the core whenever a neighbour had disarmed it in between.
    ///
    /// The set carries no conversation id: its identity is the REFERENCE, not a
    /// key, and every decision about which turn owns a surface is made against
    /// the store's record. A stamped id would be a second answer to the same
    /// question, and the one nothing reads.
    /// Internal rather than private because the send path's mode assertion
    /// binds this same set (`ContentView.handleSendMessage`): the flip's arming
    /// has to land in the set the turn will advertise, not in the process
    /// default, and the registry the assertion rebuilds has to describe that
    /// surface.
    static func makeToolSet(runsAgentLoop: Bool, agentMode: AgentMode) -> AgentTurnToolSet? {
        guard runsAgentLoop else { return nil }
        let set = AgentTurnToolSet(tools: AgentHarness.shared.loadedTools)
        if agentMode == .plan {
            let catalog = AgentHarness.shared.tools
            for name in PlanModePolicy.coreToolNames.sorted() {
                guard let tool = catalog[name], !set.isLoaded(name) else { continue }
                set.armForPlanMode(tool, named: name)
            }
        }
        return set
    }

    /// This turn's set, for the loop that is about to execute a tool with it.
    func toolSet(for sessionId: UUID?) -> AgentTurnToolSet? {
        guard let sessionId else { return nil }
        return records[sessionId]?.toolSet
    }

    /// What this turn samples with, for the loop that is about to encode a
    /// prompt and launch an engine turn.
    ///
    /// The window's `@State` values are SHARED and `applyProfile` rewrites them
    /// on selection, so a local turn's step 1 must not read them: selecting a
    /// cloud chat between two steps left its temperature, penalties and system
    /// prompt on the values the continuation re-encoded with. See
    /// `TurnSamplingSnapshot`.
    ///
    /// Nil when the conversation has no record or the record is a park, which
    /// is exactly when no step is running. The caller falls back to the window's
    /// values there, because a fresh send is the one case that legitimately
    /// reads them — it is what resolved them.
    func sampling(for sessionId: UUID?) -> TurnSamplingSnapshot? {
        guard let sessionId else { return nil }
        return records[sessionId]?.sampling
    }

    mutating func setTask(_ task: Task<Void, Never>?, for sessionId: UUID) {
        records[sessionId]?.task = task
    }

    mutating func setEngineTurnId(_ engineTurnId: UInt64?, for sessionId: UUID) {
        records[sessionId]?.engineTurnId = engineTurnId
    }

    /// This turn's loop-guard counters, as they stand.
    ///
    /// Returns a fresh state when the conversation has no record, which is what
    /// a read from a step that has already ended wants: the guards below it have
    /// nothing left to bound. Never creates a record.
    ///
    /// Keyed by GENERATION as well as session, like `ownsTurn`: a Stop followed
    /// by a re-send mints a new record for the same conversation, so a step of
    /// the cancelled turn that resumes afterwards would otherwise read the
    /// REPLACEMENT's streaks into its own accumulator — and could then show the
    /// operator a loop-guard escalation earned by a turn they had not started.
    func guardState(for sessionId: UUID, generationId: UInt64) -> AgentRunGuardState {
        guard records[sessionId]?.generationId == generationId else { return AgentRunGuardState() }
        return records[sessionId]?.guardState ?? AgentRunGuardState()
    }

    /// Replaces this turn's guard counters with the ones its last step produced.
    ///
    /// `AgentRunGuardState` is a value and the loops mutate their own copy, so
    /// the answer has to be handed back after each step or the next one starts
    /// from nothing and the streaks never accumulate past a single step.
    ///
    /// Refuses when the record is gone, like `setTelemetry`, and when it belongs
    /// to another GENERATION. The second term is not theoretical: an interrupted
    /// send is replaced immediately, so the record this would write into still
    /// exists and now stands for a DIFFERENT turn — one that needed to start from
    /// nothing. Writing here charged the replacement for failures and repeated
    /// calls it never made, which could end it at its first step. `ownsTurn` is
    /// the same rule every other per-turn write follows.
    mutating func setGuardState(_ guardState: AgentRunGuardState, for sessionId: UUID, generationId: UInt64) {
        guard records[sessionId]?.generationId == generationId else { return }
        records[sessionId]?.guardState = guardState
    }

    /// Seeds a fresh turn's guard state with pictures that are already in the
    /// conversation's history. They are not charged to this turn's budget; the
    /// entries only let `view_image` answer "already visible" when the same
    /// file is requested again in a later turn.
    mutating func seedViewedImageDigests(
        _ digests: [String],
        for sessionId: UUID,
        generationId: UInt64
    ) {
        guard records[sessionId]?.generationId == generationId else { return }
        var state = records[sessionId]?.guardState ?? AgentRunGuardState()
        for digest in digests where !digest.isEmpty && !state.viewedImageDigests.contains(digest) {
            state.viewedImageDigests.append(digest)
        }
        records[sessionId]?.guardState = state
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
