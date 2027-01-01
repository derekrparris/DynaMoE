import SwiftUI
import UniformTypeIdentifiers
import Metal
import Foundation
import AppKit
import Accelerate

/// Central gate for chat-tab diagnostic logging. Off by default; enable individual flags from
/// the Debug pane (or `defaults write`) to re-enable the corresponding console output.
enum DebugFlags {
    /// Per-token `[Autoregressive] Step N: nextToken=...` console lines during generation.
    static var tokenStepLogging: Bool {
        UserDefaults.standard.object(forKey: "dynamoe_debug_token_logging") != nil
            ? UserDefaults.standard.bool(forKey: "dynamoe_debug_token_logging")
            : false
    }
    static var tokenLogging: Bool { tokenStepLogging }
}

struct ExpertRoutingBadgeView: View {
    let rank: Int
    let expertId: Int
    let weight: Float

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("#\(rank + 1)")
                    .font(.caption2)
                    .foregroundColor(.secondary)
                Text("Expert #\(expertId)")
                    .font(.system(.caption, design: .monospaced))
                    .fontWeight(.bold)
                    .foregroundColor(.purple)
                Spacer()
                Text(String(format: "%.1f%%", weight * 100.0))
                    .font(.system(.caption, design: .monospaced))
                    .fontWeight(.semibold)
            }
            
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(Color.purple.opacity(0.15))
                        .frame(height: 6)
                    Capsule()
                        .fill(LinearGradient(colors: [.purple, .blue], startPoint: .leading, endPoint: .trailing))
                        .frame(width: max(4, geo.size.width * CGFloat(weight)), height: 6)
                }
            }
            .frame(height: 6)
        }
        .padding(8)
        .background(Color(NSColor.controlBackgroundColor))
        .cornerRadius(8)
    }
}
#if canImport(Darwin)
import Darwin

func getProcessResidentMemoryGB() -> Double {
    var info = mach_task_basic_info()
    var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size / 4)
    let kerr: kern_return_t = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: 1) {
            task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
        }
    }
    if kerr == KERN_SUCCESS {
        return Double(info.resident_size) / (1024.0 * 1024.0 * 1024.0)
    }
    return 0.0
}

// phys_footprint: dirty + compressed + IOKit pages, EXCLUDING clean file-backed
// pages such as the zero-copy mmap'd weight shards. This is the number Activity
// Monitor's "Memory" column and Xcode's memory gauge actually display — it is
// NOT the resident size above, which counts every resident page the task maps.
func getActivityMonitorFootprintGB() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / 4)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: 1) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    if kr == KERN_SUCCESS {
        return Double(info.phys_footprint) / (1024.0 * 1024.0 * 1024.0)
    }
    return 0.0
}
#else
func getProcessResidentMemoryGB() -> Double {
    return 0.0
}

func getActivityMonitorFootprintGB() -> Double {
    return 0.0
}
#endif

/// Counts FlashMoE backbone pins so a *stacking* pin is attributable from the
/// console alone. Each FlashMoE load preads `model_weights.bin` into a
/// ~5.5 GB anonymous GPU buffer; a field report showed ~20 GB resident on a
/// 16 GB machine, i.e. several pins' worth, and the pin has no release log of
/// its own. Three things are logged per pin: its ordinal, how many *previous*
/// pins are still alive (a weak reference proves whether our code still holds
/// them or Metal kept the allocation after we dropped it), and the process
/// footprint before/after the pread.
enum BackbonePinTelemetry {
    final class WeakPin {
        weak var buffer: AnyObject?

        init(buffer: AnyObject) {
            self.buffer = buffer
        }

        var isAlive: Bool { buffer != nil }
    }

    private static let lock = NSLock()
    private static var pins: [WeakPin] = []

    /// Records a pin and reports its ordinal plus the *distinct* live pin
    /// buffers. Distinct matters because the pool reuses one buffer across
    /// loads, so a per-pin sum would count the same allocation once per model
    /// (it read `2 = 9.72 GB` for a single 5.53 GB buffer).
    static func record(buffer: AnyObject) -> (ordinal: Int, liveDistinct: Int, liveDistinctGB: Double) {
        lock.lock()
        defer { lock.unlock() }
        var seen = Set<ObjectIdentifier>()
        var liveDistinct = 0
        var liveDistinctGB = 0.0
        for pin in pins {
            guard let live = pin.buffer else { continue }
            let id = ObjectIdentifier(live)
            guard seen.insert(id).inserted else { continue }
            liveDistinct += 1
            liveDistinctGB += Double((live as? MTLBuffer)?.length ?? 0) / 1_073_741_824
        }
        pins.append(WeakPin(buffer: buffer))
        return (pins.count, liveDistinct, liveDistinctGB)
    }
}

/// Holds the single FlashMoE backbone pin buffer.
///
/// The pin is a multi-GB anonymous allocation pread once per load so per-token
/// backbone reads never re-fault the file-backed mmap. Allocating a fresh one
/// per load stacked several resident at once (measured live: 3 pins = 15.25 GB
/// on a 16 GB machine, one of them from an earlier model's different backbone
/// size — the ~20 GB footprint). The pool keeps one buffer, grows only when a
/// model's backbone needs more room, and is released when the model is torn
/// down, so pin memory is bounded by the largest backbone loaded in the session
/// rather than by the number of loads.
final class BackbonePinPool: @unchecked Sendable {
    static let shared = BackbonePinPool()

    private let lock = NSLock()
    private var buffer: MTLBuffer?

    /// A buffer of at least `length` bytes to pread the backbone into, reusing
    /// the retained one when it is already large enough.
    func acquire(device: MTLDevice, length: Int) -> (buffer: MTLBuffer, reused: Bool)? {
        lock.lock()
        defer { lock.unlock() }
        if let existing = buffer, existing.length >= length {
            return (existing, true)
        }
        guard let fresh = device.makeBuffer(length: length, options: .storageModeShared) else { return nil }
        buffer = fresh
        return (fresh, false)
    }

    func release() {
        lock.lock()
        buffer = nil
        lock.unlock()
    }
}


extension TensorMetadata: Identifiable {
    public var id: String { name }
}

struct ContentView: View {
    @Environment(\.scenePhase) private var scenePhase
    @State private var engine: DynaMoeEngine? = nil
    @State private var tokenizer: DynaMoeTokenizer? = nil
    @State private var summary: ModelSummary? = nil
    @State private var metalStatus: String = "GPU Status: Waiting for weights..."
    
    // Multi-Shard Metal Buffers
    @State private var shardBuffers: [UInt32: MTLBuffer] = [:]
    
    // File Importers
    @State private var isWeightImporterPresented: Bool = false
    @State private var isTokenizerImporterPresented: Bool = false
    
    // Tokenizer Playground State
    @State private var promptInput: String = "Hello DynaMoE, routing tokens to experts..."
    @State private var tokenIDsOutput: String = "Load a tokenizer.json file to tokenize text"
    
    // Autoregressive Text Generation State
    @State private var temperature: Float = 0.0
    @State private var topP: Float = 0.9
    @State private var minP: Float = 0.05
    @State private var topK: Int = 50
    @State private var repetitionPenalty: Float = 1.1
    @State private var presencePenalty: Float = 0.0
    @AppStorage("dynamoe_max_tokens") private var maxNewTokens: Int = 8192
    @State private var activeProfile: ModelProfileType = .coder
    /// Every live turn, keyed by the conversation each writes into. See
    /// `TurnStore` for the invariants; this is the window's only copy of them.
    ///
    /// Several records can stand at once: the engine and the on-device model
    /// are each held at capacity one, the shared agent surface admits one AGENT
    /// turn, and a plain-chat cloud turn contends for none of them. Every fact
    /// the old single-turn code kept flat (the generating flag, the generation
    /// and engine task handles, the turn identity, the mode, the counters) is
    /// keyed here instead, so a turn's Stop, retention pin, deferred-relaunch
    /// cancellation and telemetry all name the conversation they belong to
    /// rather than the window.
    @State private var turns = TurnStore()
    /// One in-flight manual `/compact`, keyed by the conversation it rewrites.
    ///
    /// A pass replaces its session's whole message array, so a send or a second
    /// pass in THAT conversation is refused until it settles — whatever
    /// interleaved would be dropped. Keying the state by conversation is what
    /// makes the refusal trustworthy: a single optional let a pass in chat B
    /// clear the state a pass in chat A still needed, after which a send could
    /// land in A's rewrite and A's Stop control cancelled nothing. `id`
    /// identifies the run, so only the pass that owns the entry clears it.
    private struct ManualCompaction {
        let id: UUID
        /// The bubble this pass streams its summary into. Only this message
        /// renders with the spinner/typewriter treatment; passing a bare
        /// "compacting" flag to the list would mark every historical bubble as
        /// live-streaming for the duration of the pass.
        let progressMessageId: UUID
        /// Held so Stop can interrupt a pass. Without a handle a multi-minute
        /// cloud compaction had no way out but waiting (or quitting).
        var task: Task<Void, Never>?
    }
    @State private var manualCompactions: [UUID: ManualCompaction] = [:]
    /// How many local context pre-flights each conversation's current run has
    /// already spent, bounded by `LocalContextPolicy.maximumPreflightsPerRun`.
    /// Keyed by `TurnIdentity.agentTurnId` (the operator turn's identity, which
    /// every step of one run shares and every fresh send replaces), NOT by
    /// session UUID: a failed or stopped run's count can never leak into a later
    /// send, and `pruneLocalTurnState` drops entries no live turn record or
    /// park references (`TurnStore.liveSessionIds`).
    @State private var localPreflightCounts: [UUID: Int] = [:]
    /// The assistant placeholder each in-flight local pre-flight owns, so
    /// cancelling a pre-flight never clears a newer turn's bubble.
    @State private var localPreflightPlaceholderIds: [UUID: UUID] = [:]
    /// Relay reports a local agent run has already delivered to the model,
    /// keyed by `TurnIdentity.agentTurnId`. Mid-run and end-of-run reports only
    /// ever lived in spliced continuation prompts, never in
    /// `ChatSession.messages`, so a pre-flight rebuild must re-attach them or
    /// they are lost. Start-of-turn reports ALSO live in a hidden
    /// `isPromptOnly` user row that `renderLocalWeightsPrompt` renders; the
    /// rebuild checks both the rendered prompt and the step's suffix before
    /// re-attaching, so no report is duplicated. Pruned with
    /// `localPreflightCounts` to live turns.
    @State private var localTurnRelayReports: [UUID: [String]] = [:]
    /// Sessions pinned against retention while a generation unwinds or a
    /// replacement is being sent. `stopAutoregressiveGeneration` flips
    /// `isGeneratingText` false immediately, but the cancelled task can still
    /// append to its session for up to one layer, so retention must keep guarding
    /// it until the task exits. Counted rather than a plain set because the
    /// cancellation cleanup and an interrupt-and-send can both hold the same
    /// session at once, and either releasing first must not drop the guard the
    /// other still needs.
    @State private var retentionProtectionCounts: [UUID: Int] = [:]
    /// The task waiting for a cancelled generation to actually exit before its
    /// replacement may start. Held so a second interrupt can await the same
    /// teardown instead of launching a replacement while the old task still uses
    /// the shared KV buffers.
    @State private var generationTeardownTask: Task<Void, Never>? = nil
    /// Names the teardown currently in `generationTeardownTask`, so an earlier
    /// stop's task cannot clear a later one's handle. See `stopGeneration`.
    @State private var generationTeardownToken: UUID? = nil
    /// The in-flight interrupt-and-send operation, chained so concurrent
    /// immediate sends run one after another rather than racing on cancellation.
    @State private var interruptSendTask: Task<Bool, Never>? = nil
    @State private var interruptSendToken: UUID? = nil
    /// The live counters a turn publishes, keyed by conversation.
    ///
    /// These used to be five flat `@State` properties written by every streaming
    /// path. With one turn that was exact; with several it is a data race the
    /// compiler cannot see — two detached loops writing one property from the
    /// main actor in interleaved hops, each overwriting the other's figure, and
    /// the header pill reporting whichever turn wrote last to whichever chat was
    /// on screen. They live on the turn store now, keyed like every other fact
    /// about a turn, and the view reads the visible conversation's.
    ///
    /// The four TRANSCRIPT-mirroring properties that stood beside them
    /// (`generatedStreamText`, `responseText`, `thinkingText`, `isThinking`) and
    /// `isThinkingExpanded` are gone: every one was write-only in the app (each
    /// had exactly its own assignments and no reader) while the per-message
    /// fields carried the real state, so with two streams they were pure hazard
    /// and no information. `TurnTelemetry` replaced the two that were read.
    /// One transient status line for the whole window: refusals, failures and
    /// turn outcomes. It is drawn as an overlay like the zoom HUD, never as a
    /// row, so a message can never resize the layout it is reporting on.
    @State private var statusNotice: StatusNotice? = nil
    /// The conversation a window notice is about, or nil when it is about the app
    /// itself. Compaction and on-device generation describe work inside one chat,
    /// so their pills are withheld while another chat is on screen.
    @State private var statusNoticeSessionId: UUID? = nil
    /// Mints notice identities, so a repeat of the same text still restarts the
    /// dismissal timer.
    @State private var statusSerial: UInt64 = 0
    @State private var statusDismissTask: Task<Void, Never>? = nil
    /// The identity of the "Engine load failed" pill, so a later successful load
    /// retracts THAT notice and not whichever one is on screen by then. A
    /// bare `clearStatus()` used to wipe another chat's pill when a load it did
    /// not raise finished afterwards.
    @State private var loadFailureNoticeId: StatusNotice.Identity? = nil
    /// Deferred relaunches: a send that preempts a background turn, or waits
    /// out a busy slot, queues itself on a `Task` that re-calls the send once
    /// the engine is free. Nothing else cancelled those tasks, so a Stop left
    /// them armed — a stopped turn could resurrect itself up to 120 s later.
    /// Tracked here so `stopAutoregressiveGeneration` can reach them; a task
    /// removes its own entry when it exits.
    @State private var deferredRelaunchTasks: [UUID: Task<Void, Never>] = [:]
    /// The conversation each queued relaunch would run in. Deleting a
    /// conversation must cancel its own relaunches; cancelling every session's
    /// would abort an unrelated send the operator is waiting on.
    @State private var deferredRelaunchSessions: [UUID: UUID] = [:]
    /// Conversations whose queued prompt was put back because the single-flight
    /// ENGINE was busy elsewhere.
    ///
    /// A queued prompt is drained when its own conversation's turn ends. With
    /// several turns live that drain can find the engine held by a DIFFERENT
    /// conversation and requeue the prompt (`dequeueAndRunNextPromptIfNeeded`),
    /// and nothing would try it again until the next send in that chat. This set
    /// is what the engine-free moments retry, and only these: a prompt put back
    /// for any other reason is not waiting on the engine, and draining the whole
    /// queue on every engine-free event would also start queued work right after
    /// an operator's Stop.
    @State private var queuedPromptsAwaitingEngine: Set<UUID> = []
    /// How long a queued send waits for the engine slot before it gives up: a
    /// continuation ends its step, a fresh send falls back to preemption.
    private static let queuedSlotWaitSeconds: TimeInterval = 120

    /// Retires the placeholder a queued send appended, when that send never
    /// became a turn.
    ///
    /// `handleSendMessage` appends the operator's message and an assistant
    /// bubble marked `isThinking` BEFORE it knows whether the send will run
    /// immediately, wait for the slot, or give up. Only a launched turn clears
    /// that flag, so every abandoned relaunch used to leave an empty bubble
    /// spinning for good. A bubble the launched turn owns is left alone: it is
    /// identified by id, and a turn that started is still streaming into it.
    private func clearThinkingPlaceholder(sessionId: UUID?, messageId: UUID?) {
        guard let sessionId, let messageId,
              let sIdx = sessions.firstIndex(where: { $0.id == sessionId }),
              let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == messageId }),
              sessions[sIdx].messages[mIdx].isThinking,
              sessions[sIdx].messages[mIdx].content.isEmpty else { return }
        sessions[sIdx].messages[mIdx].isThinking = false
    }

    /// Cancels every queued relaunch. Called from Stop and from the paths that
    /// tear a generation down before replacing it, so a superseded send cannot
    /// come back after its caller has moved on.
    private func cancelDeferredRelaunches() {
        cancelLocalContextPreflights()
        for relaunch in deferredRelaunchTasks.values {
            relaunch.cancel()
        }
        deferredRelaunchTasks.removeAll()
        deferredRelaunchSessions.removeAll()
        // The parked records exist only for those tasks: leaving them behind
        // would keep every composer drawing a Stop over an abandoned wait.
        // Through `endTurn`, so the sidebar row that wait published leaves with
        // it. Snapshot first — `endTurn` mutates the store this list came from.
        for sessionId in turns.parkedSessionIds {
            endTurn(sessionId)
        }
    }

    /// Cancels only the relaunches belonging to one conversation. A deleted
    /// conversation's queued send used to relaunch into a session that no
    /// longer existed, running an invisible turn nothing could stop.
    private func cancelDeferredRelaunches(sessionId: UUID) {
        cancelLocalContextPreflights(sessionId: sessionId)
        for (key, queuedSession) in deferredRelaunchSessions where queuedSession == sessionId {
            deferredRelaunchTasks[key]?.cancel()
            deferredRelaunchTasks[key] = nil
            deferredRelaunchSessions[key] = nil
        }
        // A cancellation only reaches the task at its next suspension, so a
        // send that never launches would otherwise leave its record — and the
        // Stop control every composer draws from it — standing over nothing.
        // A deleted conversation cannot still be generating, so the key alone
        // is the honest guard here.
        endTurn(sessionId)
    }

    // MARK: - The turn store

    /// The window's view of the store. Every fact about a live turn is read
    /// through `turns`; these exist for the same reason the store's own
    /// accessors do — so no call site re-derives a question the store can answer
    /// exactly.
    private var isGeneratingText: Bool { turns.isGenerating }

    /// True while the single-flight ENGINE is held or awaited.
    ///
    /// The flag that guards the engine is not "is anything generating" any
    /// more: a cloud turn sends bytes to a provider and reads none of the
    /// engine's buffers, so a model swap, a load, or a reconciliation against
    /// the selection must not wait for it, and — the reason this exists — must
    /// not STOP it. Before slice 4 the two questions had one answer because
    /// there was only ever one turn; now the answer has to be asked of the
    /// specific resource.
    private var hasLiveEngineTurn: Bool { turns.hasEngineTurn }

    /// Ends a conversation's turn, and with it that conversation's row in the
    /// sidebar's read model.
    ///
    /// The read model follows the record out HERE, in the one terminator, rather
    /// than in an observer that only sees that the FLAG changed. The flag is a
    /// yes/no answer: it cannot name which row ended, and the old
    /// `lastKnownRunningSessionIds` diff could never answer either, because every
    /// mutator refreshed it AFTER mutating. Ending per session is exact,
    /// synchronous, and reaches the exit paths that produce no later state change
    /// of their own; `reconcileSessionActivity` remains the net for rows no
    /// record names.
    private func endTurn(_ sessionId: UUID?) {
        // Clear pre-flight allowance hygiene even when no `turns.record` stands
        // (a launch refusal before `turns.begin`, a pre-launch early return, or
        // a pre-flight Stop). Keyed by turn identity, so a new send's identity
        // never inherits a failed run's count.
        pruneLocalTurnState()
        guard let sessionId, let ended = turns.record(sessionId) else { return }
        turns.end(sessionId)
        pruneLocalTurnState()
        activityRegistry.end(sessionId: sessionId)
        // A turn can move the checkout (a branch switch, a commit, a PR the
        // agent opened): re-derive the toolbar's git context and force the PR
        // probe so a PR opened this turn shows at once. Only for the
        // conversation on screen; a background turn ending says nothing
        // about the visible checkout, and forcing there would spawn `gh` for
        // no reason.
        // Resolved through `activeSessionBinding`, the same way the toolbar
        // and the composer resolve it: `selectedSessionId` can name a
        // conversation that is no longer in `sessions`, and the binding falls
        // back to the first one while a bare `selectedSessionId ?? first`
        // would compare against the stale id and never match.
        if sessionId == activeSessionBinding.wrappedValue?.id {
            refreshVisibleGit(forcePullRequest: true)
        }
        // The engine may now be idle while a CLOUD turn is still running in
        // another conversation, and the `.onChange(of: isGeneratingText)`
        // observer only fires when the LAST turn anywhere ends — so a stopped
        // local turn followed by a long provider request would leave the engine
        // on the stopped conversation's model until that request finished, and
        // the next ordinary send would run on the wrong weights.
        //
        // Asked HERE because `endTurn` is the one terminator and it knows which
        // turn this was: reconciling on every end would fight a live local turn
        // by swapping the engine out from under it, which is why the check is
        // gated on this record having been the engine's and on the engine now
        // being free. Both teardown terms matter: a cancelled engine turn that
        // has not exited still owns its mappings, and a swap would unmap them.
        if ended.kind.isLocalWeights,
           !turns.hasEngineTurn,
           generationTeardownTask == nil,
           interruptSendTask == nil {
            reconcileEngineWithSelection()
            // The engine is free: a queued prompt in another conversation that
            // was put back for exactly that reason can run now. After the
            // reconcile, because the switch may move the installed model and a
            // send awaits the load it needs anyway.
            retryQueuedPromptsAwaitingEngine()
        }
    }

    /// Ends a conversation's turn because the conversation itself is gone.
    ///
    /// Unlike `endTurn` this drops the whole entry, identity included. An
    /// identity survives an ordinary end on purpose, so a continuation still
    /// arriving can carry its mode and turn id; a deleted conversation has no
    /// continuations left to serve, and one retained entry per conversation ever
    /// generated in is a leak the single-slot version could not have had.
    private func forgetTurn(_ sessionId: UUID?) {
        guard let sessionId else { return }
        turns.forget(sessionId)
        pruneLocalTurnState()
        activityRegistry.end(sessionId: sessionId)
        // A deleted conversation has no queue left to retry, and a set entry
        // would otherwise retain its id for the life of the window.
        queuedPromptsAwaitingEngine.remove(sessionId)
    }

    /// Drops pre-flight counts and delivered-relay entries for turn identities
    /// that have no live record or park in `TurnStore` (`liveSessionIds`, NOT
    /// `identities` — `TurnStore.end` deliberately keeps `identities` for late
    /// continuations, so pruning against `identities` kept ended runs' entries
    /// alive indefinitely). Bounded by the number of live turns, so a failed
    /// or stopped pre-flight can never permanently reduce a later send's
    /// allowance and memory cannot grow without bound.
    private func pruneLocalTurnState() {
        let liveTurnIds = Self.liveAgentTurnIds(in: turns)
        if !localPreflightCounts.isEmpty {
            localPreflightCounts = localPreflightCounts.filter { liveTurnIds.contains($0.key) }
        }
        if !localTurnRelayReports.isEmpty {
            localTurnRelayReports = localTurnRelayReports.filter { liveTurnIds.contains($0.key) }
        }
    }

    /// The `agentTurnId`s of turns that currently hold a record or park in
    /// `store`. Pure over `TurnStore` so the pruning rule is directly testable.
    static func liveAgentTurnIds(in store: TurnStore) -> Set<UUID> {
        Set(store.liveSessionIds.compactMap { store.identity($0)?.agentTurnId })
    }

    /// Remembers relay reports this local run has delivered so a later
    /// pre-flight rebuild can put back any that are not already in the
    /// rendered history or suffix (mid-run reports are never written to
    /// `ChatSession.messages`; start-of-turn reports also sit in an
    /// `isPromptOnly` row and are filtered out at rebuild time).
    /// Deduplicated by run id.
    private func recordLocalTurnRelayReports(_ reports: [String], for agentTurnId: UUID) {
        guard !reports.isEmpty else { return }
        var stored = localTurnRelayReports[agentTurnId] ?? []
        let known = Set(stored.compactMap { Self.relayedRunId(inOutput: $0) })
        for report in reports {
            guard let id = Self.relayedRunId(inOutput: report) else { continue }
            guard !known.contains(id),
                  !stored.contains(where: { Self.relayedRunId(inOutput: $0) == id }) else { continue }
            stored.append(report)
        }
        localTurnRelayReports[agentTurnId] = stored
    }

    /// Cancels running local context pre-flight passes (all of them, or only
    /// `sessionId`'s) and synchronously clears their turn records, compaction
    /// entries and empty assistant placeholders so a new send is never gated
    /// behind a cancelled pass. Called from Stop, model switches/loads, and
    /// teardown paths that must not leave an untracked relaunch behind.
    private func cancelLocalContextPreflights(sessionId: UUID? = nil) {
        let targets = sessionId.map { [$0] } ?? turns.preflightSessionIds
        for sid in targets {
            guard let record = turns.record(sid), record.preflightToken != nil else { continue }
            record.task?.cancel()
            if let run = manualCompactions[sid] {
                run.task?.cancel()
                manualCompactions.removeValue(forKey: sid)
            }
            if let task = record.task {
                for (key, queued) in deferredRelaunchTasks where queued == task {
                    deferredRelaunchTasks.removeValue(forKey: key)
                    deferredRelaunchSessions.removeValue(forKey: key)
                }
            }
            let placeholderId = localPreflightPlaceholderIds[sid]
            localPreflightPlaceholderIds.removeValue(forKey: sid)
            endTurn(sid)
            activityRegistry.end(sessionId: sid)
            if let placeholderId {
                clearThinkingPlaceholder(sessionId: sid, messageId: placeholderId)
            } else if let idx = sessions.firstIndex(where: { $0.id == sid }),
               let mIdx = sessions[idx].messages.lastIndex(where: {
                   $0.role == .assistant && $0.isThinking && $0.content.isEmpty
                       && ($0.thinkingContent ?? "").isEmpty && $0.rawGeneration == nil
                       && ($0.toolCalls ?? []).isEmpty
               }) {
                // Fallback for a pre-flight park without a recorded placeholder
                // id: only clear a completely untouched bubble.
                sessions[idx].messages[mIdx].isThinking = false
                sessions[idx].messages[mIdx].prefillStatus = nil
            }
        }
        pruneLocalTurnState()
    }

    /// True when the given generation still owns its conversation's turn.
    /// See `TurnStore.ownsTurn`.
    private func ownsTurn(sessionId: UUID?, generationId id: UInt64) -> Bool {
        turns.ownsTurn(sessionId: sessionId, generationId: id)
    }

    /// A send's admission decision, plus the cloud resolution it was made from.
    ///
    /// Both halves travel together because the gate and the dispatch must not
    /// consult two different answers: the kind decides which resource the send
    /// competes for, and the same kind decides which branch launches it. Handing
    /// the cloud resolution along means the dispatch cannot re-resolve to a
    /// different provider than the one the admission was judged against (which
    /// is why the dispatch reads the kind and this resolution together, never a
    /// fresh call).
    private struct SendAdmission {
        let turn: TurnAdmission
        let cloud: (provider: CloudProvider, providerModelId: String)?
    }

    /// The admission decision for a conversation, from the window's facts.
    ///
    /// Resolved at ADMISSION and carried by value on the record, so a model
    /// switch that lands mid-turn cannot move a running turn onto a different
    /// backend's row — or, worse, out of the set that holds the engine.
    ///
    /// The DECISION itself is `TurnAdmission.resolve`, pure and tested; this is
    /// only the window's half — reading the conversation, the registry and the
    /// installed backend. Everything downstream (the gate, the record, the three
    /// dispatch branches) reads this one value.
    private func sendAdmission(for sessionId: UUID?) -> SendAdmission {
        let session = sessionId.flatMap { id in sessions.first(where: { $0.id == id }) }
        let cloud = session.flatMap { cloudModelResolution(for: $0) }
        // Only a conversation that resolved a provider can have a tool-capable
        // cloud model, and only a conversation that asked for tools cares. Read
        // it behind both so an ordinary send does not walk the registry's model
        // list — which grows with the catalog — to answer a question it did not
        // ask.
        let requestedTools = session.map { $0.isAgentToolsEnabled ?? defaultAgentToolsEnabled } ?? false
        let cloudSupportsTools: Bool? = {
            guard requestedTools, let cloud else { return nil }
            let spec = CloudModelRegistry.registeredSpecs(for: cloud.provider)
                .first { $0.providerModelId == cloud.providerModelId }
            return spec?.supportsTools ?? true
        }()
        return SendAdmission(
            turn: TurnAdmission.resolve(
                requestedAgentTools: requestedTools,
                cloudProviderId: cloud?.provider.id,
                usesAppleFoundationModel: session.map(sessionUsesAppleFoundationModel) ?? false,
                cloudModelSupportsTools: cloudSupportsTools
            ),
            cloud: cloud
        )
    }

    /// The tool set a send's turn will advertise: the record's own when one
    /// stands (a continuation, or a relaunch out of this send's own park), else
    /// the set `turns.begin` is about to mint.
    ///
    /// The fallback is what makes a FRESH send's prompt right. `turns.begin`
    /// runs at the launch, after the prompt is assembled, so
    /// `turns.toolSet(for:)` is nil here — and an unbound read fell back to the
    /// process-default `loadedTools`, which no longer carries plan mode's read
    /// core (the send's mode assertion arms the turn's own set, not the
    /// default). A plan turn's first prompt would then advertise no read tools
    /// and its first move would be a wasted `tools_load`.
    ///
    /// `makeToolSet` is deterministic from the default and the catalog, so this
    /// scratch set has the same contents as the one `begin` mints a moment
    /// later; it is only ever read here.
    private func sendToolSet(
        for sessionId: UUID,
        mode: AgentMode,
        runsAgentLoop: Bool
    ) -> AgentTurnToolSet? {
        turns.toolSet(for: sessionId)
            ?? TurnStore.makeToolSet(runsAgentLoop: runsAgentLoop, agentMode: mode)
    }

    /// Whether a send in this conversation must settle the process-wide engine
    /// before it can run, i.e. whether it samples on the weights engine.
    ///
    /// One named question rather than the same admission test spelled out at
    /// each of the four sites that must agree about it (`ensureModelLoaded`, the
    /// selection observer, `reconcileEngineWithSelection`, and any future
    /// caller), so the answer cannot drift between them. It resolves through
    /// `sendAdmission`, which is the same value the send gate and the dispatch
    /// read, so a conversation cannot be gated as a cloud send and installed as
    /// a weights one.
    private func sessionSettlesEngine(_ sessionId: UUID?) -> Bool {
        sendAdmission(for: sessionId).turn.engineInstallRequirement == .mustSettleEngine
    }

    /// The live counters of the conversation on screen, for the header pill.
    ///
    /// Read through the store rather than from the flat `@State` pair the
    /// streaming paths used to write, because two turns can stream at once and
    /// the pill belongs to ONE conversation: the old single pair made a
    /// background turn's speed appear in whichever chat happened to be visible.
    private var visibleTurnTelemetry: TurnTelemetry {
        turns.telemetry(for: selectedSessionId ?? sessions.first?.id)
    }

    // Working Set & Dynamic SSD Expert Paging State. Memory settings persist via
    // @AppStorage so the local server reads the same policy the UI configured.
    @AppStorage("dynamoe_memory_execution_mode") private var memoryExecutionModeRaw: String = MemoryExecutionMode.autoDetect.rawValue
    @AppStorage("dynamoe_memory_budget_mode") private var memoryBudgetModeRaw: String = MemoryBudgetMode.balanced16GB.rawValue
    @AppStorage("dynamoe_kv_cache_precision") private var kvCachePrecisionRaw: String = KVCachePrecision.fp16.rawValue
    /// Inkling 2's KV storage form, which the turn reads at its own boundary:
    /// both the sequence and the device staging buffers are built for one form.
    @AppStorage("dynamoe_inkling_kv_storage") private var inklingKVStorageRaw: String = Inkling2KVStorage.float32.rawValue
    @AppStorage("dynamoe_speculative_prefetch_enabled") private var speculativePrefetchEnabled: Bool = true
    @AppStorage("dynamoe_prefetch_lookahead_depth") private var prefetchLookaheadDepth: Int = 1
    @AppStorage("dynamoe_pin_backbone_weights") private var pinBackboneWeights: Bool = true
    @AppStorage("dynamoe_jetspec_enabled") private var jetSpecEnabled: Bool = false
    @AppStorage("dynamoe_jetspec_depth") private var jetSpecMaxDepth: Int = 3
    @AppStorage("dynamoe_jetspec_branching") private var jetSpecBranchingFactor: Int = 2
    @AppStorage("dynamoe_jetspec_expert_cap") private var jetSpecMaxExpertCap: Int = 8

    var kvCachePrecisionBinding: Binding<KVCachePrecision> {
        Binding(
            get: { KVCachePrecision(rawValue: kvCachePrecisionRaw) ?? .fp16 },
            set: { kvCachePrecisionRaw = $0.rawValue }
        )
    }
    var inklingKVStorageBinding: Binding<Inkling2KVStorage> {
        Binding(
            get: { Inkling2KVStorage(rawValue: inklingKVStorageRaw) ?? .float32 },
            set: { inklingKVStorageRaw = $0.rawValue }
        )
    }
    var memoryExecutionMode: MemoryExecutionMode {
        MemoryExecutionMode(rawValue: memoryExecutionModeRaw) ?? .autoDetect
    }
    var memoryExecutionModeBinding: Binding<MemoryExecutionMode> {
        Binding(
            get: { memoryExecutionMode },
            set: { memoryExecutionModeRaw = $0.rawValue }
        )
    }
    var memoryBudgetMode: MemoryBudgetMode {
        MemoryBudgetMode(rawValue: memoryBudgetModeRaw) ?? .balanced16GB
    }
    var memoryBudgetModeBinding: Binding<MemoryBudgetMode> {
        Binding(
            get: { memoryBudgetMode },
            set: { memoryBudgetModeRaw = $0.rawValue }
        )
    }
    var kvCachePrecision: KVCachePrecision {
        KVCachePrecision(rawValue: kvCachePrecisionRaw) ?? .fp16
    }

    @State private var modelConfig: ModelConfig? = nil
    @State private var detectedArchitecture: ModelArchitectureType = .hybridSsmMoe
    @State private var currentRssGB: Double = 0.0
    @State private var residentExpertCount: Int = 0
    @State private var totalExpertCount: Int = 0
    @State private var cacheHitRate: Double = 100.0
    @State private var prefetchEfficiency: Double = 100.0
    @State private var lastPagingLatencyMs: Double = 0.0
    @State private var pagingStatusMessage: String? = nil

    // Multi-Session Chat UI State (Antigravity Style)
    @ObservedObject private var zoomManager = AppZoomManager.shared
    @ObservedObject private var sessionStore = ChatSessionStore.shared
    /// The toolbar's git context (branch + open PR), keyed by the resolved
    /// working directory of the conversation on screen. A plain reference, not
    /// `@ObservedObject`: `ContentView` is the WRITER only (refresh, prune) and
    /// never reads the store from `body` — the chips are drawn by
    /// `WorkspaceGitToolbarItem`, which observes it. Same discipline as
    /// `activityRegistry`: observing here would invalidate this 10,000-line
    /// body on every branch change, and `body` already re-evaluates per
    /// streaming token.
    private let gitStatusStore = WorkspaceGitStatusStore.shared
    @ObservedObject var localModelManager: LocalModelManager = LocalModelManager.shared
    @State private var activeLoadedModelPath: String? = nil
    /// The path whose engine, summary, and tokenizer are actually installed.
    /// `activeLoadedModelPath` is set optimistically before a load finishes (for
    /// UI) and survives failures, so it cannot prove the engine is usable; this is
    /// set only on a successful install and cleared on failure, which is what
    /// `ensureModelLoaded` requires before an async send runs.
    @State private var installedModelPath: String? = nil
    @State private var isLoadingModel: Bool = false
    /// The in-flight engine load, so an async send can wait for the specific
    /// model it needs instead of racing the detached load.
    @State private var modelLoadTask: Task<Void, Never>? = nil
    /// Monotonic id of the most recent engine load. A stale load consults it and
    /// refuses to install its engine or clear `isLoadingModel` once a newer
    /// request has superseded it.
    @State private var modelLoadToken: UInt64 = 0
    /// Monotonic id of the most recent `switchModel` request. Requests that wait
    /// out a generation teardown resume in an order Swift does not guarantee, so
    /// only the latest request is allowed to install its engine, keeping an older
    /// selection from superseding the user's newer one.
    @State private var modelSwitchRequestId: UInt64 = 0
    @State private var columnVisibility: NavigationSplitViewVisibility = .all
    /// Reference box holding the `sessions` array. SwiftUI's `@State` exposes only
    /// get/set for its value, so a computed proxy that yields `&storedSessions`
    /// during a nested write (for example `sessions[i].messages[j].content = ...`,
    /// which streaming runs every token) would copy-on-write the whole array on
    /// each statement. Keeping the array in a class and yielding into the class's
    /// stored property mutates it in place.
    private final class SessionStorage {
        var sessions: [ChatSession]
        init(_ sessions: [ChatSession]) { self.sessions = sessions }
    }
    /// Backing storage for `sessions`.
    @State private var sessionStorage = SessionStorage([
        // The launch placeholder is replaced by the history load on a normal
        // start; when history is unavailable it stays, so it snapshots the
        // system default exactly as `onNewChat` does. `""` when no default is
        // set: a chat created now records "no directory" and does not start
        // following a default the operator sets later.
        ChatSession(
            title: "New Chat",
            workingDirectory: UserDefaults.standard.string(forKey: MCPManager.workspaceKey) ?? ""
        )
    ])
    /// Bumped on every `sessions` mutation, whole-value or in place. Watching this
    /// O(1) counter replaces observing the full `[ChatSession]` array (or a
    /// length-based fingerprint): the array's synthesized `Equatable` compared
    /// every message's text on each streaming token, and a fingerprint of string
    /// lengths still scanned the growing response, both of which scale with total
    /// history per token.
    @State private var sessionPersistRevision: UInt64 = 0
    /// Bumped when a reasoning store changes -- a background discovery pass, a
    /// Settings override, or a refusal recorded by the send path -- so the
    /// composer re-resolves the ladder without a model scan. Shared with
    /// Settings because that pane writes the same stores, and read through the
    /// ladder cache's key so a streaming frame does not re-decode them.
    @ObservedObject private var reasoningSignal = CloudReasoningSignal.shared
    /// Live turns, mirrored for the sidebar. `ContentView` is the WRITER only:
    /// it never reads the registry from `body`, so this is a plain reference
    /// rather than an `@ObservedObject`. Observing it would invalidate this
    /// 10,000-line body on every phase transition — and `withToolActivity` adds
    /// two per tool call — to redraw a transcript that does not show the mark.
    /// The rows observe the registry themselves.
    private let activityRegistry = SessionActivityRegistry.shared
    /// Models this process has already probed, so selecting one repeatedly
    /// does not re-ask the provider.
    @State private var reasoningProbedModelKeys: Set<String> = []
    private var sessions: [ChatSession] {
        get { sessionStorage.sessions }
        nonmutating set {
            sessionStorage.sessions = newValue
            sessionPersistRevision &+= 1
        }
        nonmutating _modify {
            yield &sessionStorage.sessions
            sessionPersistRevision &+= 1
        }
    }
    @State private var selectedSessionId: UUID? = nil
    /// A notification tap that names a conversation the history load has not
    /// finished restoring. Dropping it left the drawer showing whichever
    /// conversation happened to be selected; it is applied after the load.
    @State private var pendingRevealSessionId: UUID? = nil
    /// Identity of the single empty conversation the view starts with, so a
    /// successful history load drops only that placeholder and not a user-created
    /// empty chat, which may already carry a chosen model or settings.
    @State private var launchPlaceholderId: UUID? = nil
    @State private var isSettingsPresented: Bool = false
    /// Unsent composer input, one draft per conversation. The composer used to
    /// share ONE string across every chat, so selecting another conversation
    /// carried the text (and the staged images) into the newly selected one.
    @StateObject private var composerDrafts = ComposerDrafts()
    /// The window's keyboard surface: the local key monitor, transcript focus and
    /// the composer reference. Shared with `ChatDetailView`, which owns the
    /// transcript keys; owned here because the New Chat command and the sidebar
    /// selection are this view's.
    @State private var keyboard = ChatKeyboardController()
    @State private var systemPrompt: String = ModelConfig.getUserDefaultSystemPrompt()
    @AppStorage("dynamoe_thinking_enabled") private var defaultThinkingEnabled: Bool = true
    @AppStorage("dynamoe_thinking_effort") private var defaultThinkingEffort: String = ThinkingEffort.high.rawValue
    @AppStorage("dynamoe_agent_tools_enabled") private var defaultAgentToolsEnabled: Bool = false
    @AppStorage(MCPManager.workspaceKey) private var agentWorkingDirectory: String = ""
    @AppStorage("dynamoe_max_tool_output_length") private var maxToolOutputLength: Int = 4000
    /// Observed only so a Turbo flip is announced and logged wherever it came
    /// from: the composer pill, Settings, the approval card, or the plan
    /// handoff. Read as an app-wide fact, not as this view's own setting.
    @AppStorage("dynamoe_agent_turbo_mode") private var turboModeForNotice: Bool = false
    /// Whether a cloud turn re-sends every picture in the conversation on every
    /// request. On by default, because a model that forgets the picture mid-run
    /// answers about nothing; off sends only the newest user turn's pictures
    /// and replaces older ones with a one-line notice, so a twenty-step agent
    /// run stops paying for the same image twenty times.
    @AppStorage("dynamoe_cloud_resend_images") private var cloudResendImages: Bool = true
    /// The agent step budget lives in UserDefaults rather than an `@AppStorage`
    /// mirror here: the generation loops read it from inside `Task.detached`,
    /// and `@AppStorage`'s wrapper is main-actor isolated. Settings owns the
    /// controls; `agentStepCap` is how this view reads what they wrote.
    @AppStorage("dynamoe_chat_auto_delete_enabled") private var chatAutoDeleteEnabled: Bool = true
    @AppStorage("dynamoe_chat_retention_limit") private var chatRetentionLimit: Int = 10
    @State private var hasLoadedPersistedSessions: Bool = false
    /// True once the first history-load attempt has finished, whether it
    /// succeeded or failed. Gates in-memory chat readiness so a persistence
    /// outage does not leave the chat UI unable to send, while
    /// `hasLoadedPersistedSessions` still guards the merge and orphan cleanup.
    @State private var hasAttemptedInitialLoad: Bool = false
    @State private var isLoadingPersistedSessions: Bool = false
    @State private var sessionPersistTask: Task<Void, Never>? = nil
    @State private var hasPendingSessionPersist: Bool = false

    /// The step cap every agent loop in this view enforces. `nil` is "no
    /// limit". Resolved per call, so a change made in Settings applies to the
    /// next comparison of a run already in flight.
    nonisolated var agentStepCap: Int? {
        AgentStepBudget.resolvedFromDefaults()
    }

    var isAgentToolsEnabledForActiveSession: Bool {
        if let active = activeSessionBinding.wrappedValue, let enabled = active.isAgentToolsEnabled {
            return enabled
        }
        return defaultAgentToolsEnabled
    }

    /// The directory a conversation's tools run in.
    ///
    /// Three states on the session, matching the system setting's own
    /// representation (`agentWorkingDirectory`, where "" means unset):
    ///   * `nil`  — a conversation written before per-session directories
    ///              existed, or never set: inherit the SYSTEM default, resolved
    ///              live so a Settings change reaches it.
    ///   * `""`   — explicitly cleared: no directory (tools fall back to the
    ///              process cwd, exactly as an empty setting does today).
    ///   * a path — that directory.
    ///
    /// A NEW conversation snapshots the system default at creation, so it never
    /// reads `nil` and a later Settings change does not move it.
    ///
    /// Takes the SESSION rather than reading the selection: both tool loops
    /// resolve this for the conversation the TURN belongs to, which is not
    /// necessarily the one on screen when two sessions run at once.
    private func resolvedWorkingDirectory(for session: ChatSession?) -> String {
        session?.workingDirectory ?? agentWorkingDirectory
    }

    /// The directory the toolbar's git context describes: the same resolution
    /// the chat's tools use, for the conversation currently on screen.
    private var visibleGitDirectory: String {
        resolvedWorkingDirectory(for: activeSessionBinding.wrappedValue)
    }

    /// Every directory the app can still show git context for: each
    /// conversation's resolved folder plus the default workspace. Handed to the
    /// store so entries for folders no conversation points at any more are
    /// dropped — the store is keyed by folder and lives for the whole process.
    ///
    /// Computed only inside the refresh closures, never as an `onChange` key:
    /// `body` re-evaluates on every streaming token (`sessionPersistRevision`
    /// bumps per token), and rebuilding this set there is O(sessions) work for
    /// a value that only moves when a conversation is added, removed or
    /// re-foldered. The 15 s tick prunes instead, so a deleted off-screen
    /// conversation's entry lingers at most one tick — it is not drawn
    /// anywhere in the meantime.
    private func knownGitDirectories() -> Set<String> {
        var directories = Set<String>()
        for session in sessions {
            let directory = resolvedWorkingDirectory(for: session)
            if !directory.isEmpty { directories.insert(directory) }
        }
        if !agentWorkingDirectory.isEmpty { directories.insert(agentWorkingDirectory) }
        return directories
    }

    /// The identity of the git refresh task: the conversation and its folder.
    /// A computed property rather than an inline interpolation in `.task(id:)`
    /// so the view builder does not have to type-check the expression.
    private var gitRefreshTaskId: String {
        "\(selectedSessionId?.uuidString ?? "-")|\(visibleGitDirectory)"
    }

    /// Re-derives the toolbar's git context for the conversation on screen.
    ///
    /// The branch probe runs every time (one `git symbolic-ref`); the `gh` PR
    /// probe is throttled to once a minute unless `forcePullRequest` is set.
    /// Activation does NOT force it — the throttle already covers a minute-old
    /// answer, and forcing on every activation would spawn `gh` (a network call
    /// with the operator's stored credentials) each time the app comes forward.
    /// Turn end does force it: that is when the agent may have opened a PR.
    private func refreshVisibleGit(forcePullRequest: Bool = false) {
        let directory = visibleGitDirectory
        guard !directory.isEmpty else { return }
        Task { await gitStatusStore.refresh(directory: directory, forcePullRequest: forcePullRequest) }
    }

    /// The toolbar's git tick: an initial probe, then a slow re-probe while the
    /// app is active. Kept out of the `.task` closure so the view builder does
    /// not have to type-check the loop.
    ///
    /// The initial probe is not forced: the store asks `gh` the first time a
    /// directory is seen (no cached answer) or when its branch changed, and
    /// throttles the rest, so switching between conversations that share a
    /// repository does not spawn `gh` on every switch.
    private func runGitRefreshLoop(directory: String) async {
        guard !directory.isEmpty else { return }
        await gitStatusStore.refresh(directory: directory)
        while !Task.isCancelled {
            try? await Task.sleep(for: .seconds(15))
            guard !Task.isCancelled, NSApplication.shared.isActive else { continue }
            // Prune here rather than from an `onChange` key in `body`: the
            // directory set is O(sessions) to build and `body` re-evaluates on
            // every streaming token. Once a tick is enough — a deleted
            // off-screen conversation's entry is not drawn anywhere.
            gitStatusStore.prune(keeping: knownGitDirectories())
            await gitStatusStore.refresh(directory: directory)
        }
    }

    /// The same resolution as a URL, nil when there is no directory. The one
    /// conversion both tool loops use, so they cannot disagree about what an
    /// empty string means.
    private func resolvedWorkingDirectoryURL(for sessionId: UUID) -> URL? {
        let session = sessions.first(where: { $0.id == sessionId })
        let path = resolvedWorkingDirectory(for: session)
        return path.isEmpty ? nil : URL(fileURLWithPath: path)
    }

    var isStreamingOffDisk: Bool {
        guard let summary = summary else { return false }
        let isMoE = (modelConfig?.isMoE ?? (totalExpertCount > 0))
        if !isMoE {
            // Dense models always run purely in unified RAM -> Fast Bunny
            return false
        }
        let eff = memoryExecutionMode.resolveEffectiveMode(modelFootprintGB: summary.sizeGb)
        if eff == .residentRAM {
            return false
        }
        // In SSD streaming mode, if speed is actively fast (> 15 tok/s), show bunny; otherwise tortoise.
        //
        // The rate is the visible conversation's, read through the store: the
        // flat figure this used to read was whichever turn wrote last, so a
        // fast background turn could make a slow visible one render the hare.
        // A visible chat with no live turn reports zero, which draws the
        // tortoise — the honest answer, since nothing is streaming.
        if visibleTurnTelemetry.tokensPerSecond >= 15.0 {
            return false
        }
        return true
    }

    var activeModelDisplayName: String? {
        if let session = activeSessionBinding.wrappedValue,
           let name = session.selectedModelName, !name.isEmpty {
            return name
        }
        if let activePath = activeLoadedModelPath {
            if let dm = localModelManager.discoveredModels.first(where: { $0.snapshotPath == activePath }) {
                return dm.displayName
            }
            if activePath.lowercased().contains("ornith") {
                return "Ornith 1.5 9B OptiQ-4bit"
            }
        }
        if let summary = summary {
            if let type = modelConfig?.modelType, !type.isEmpty {
                if type.lowercased().contains("ornith") {
                    return "Ornith 1.5 35B A3B FP8"
                }
                let isOrnithGDN = summary.tensors.contains(where: { $0.name.contains("linear_attn") }) &&
                                 !summary.tensors.contains(where: { $0.name.contains("hc_norm") || $0.name.contains("hyper_connection") })
                if isOrnithGDN {
                    return "Ornith 1.5 9B OptiQ-4bit"
                }
                return type
            }
            return detectedArchitecture.shortName
        }
        return nil
    }

    var activeModelSupportsThinking: Bool {
        // A cloud CONVERSATION's reasoning is the provider's own effort ladder,
        // not a local on/off template, so the local name heuristics answer
        // nothing for it. Asked of the conversation rather than of the
        // installed backend: with a cloud model installed and this chat pinned
        // to local weights, the installed backend's kind says nothing about
        // what this turn will run, and answering "no thinking" for it hid the
        // local Thinking menu while the cloud Reasoning menu offered a ladder
        // that the turn was never going to send. Streamed `reasoning_content`
        // still renders when it arrives.
        let activeSession = activeSessionBinding.wrappedValue
        if CloudModelAddress.conversationUsesCloudBackend(
            modelId: activeSession?.selectedModelId,
            modelPath: activeSession?.selectedModelPath,
            installedIsCloud: isCloudModelActive
        ) {
            return false
        }
        // 1. Check loaded model config / summary / detected architecture
        if ModelConfig.supportsThinking(
            config: modelConfig,
            summary: summary,
            modelName: activeModelDisplayName,
            modelPath: activeLoadedModelPath
        ) {
            return true
        }
        // 2. Check active session selected model
        if let session = activeSessionBinding.wrappedValue {
            if let model = localModelManager.discoveredModels.first(where: { $0.id == (session.selectedModelId ?? "") || $0.snapshotPath == (session.selectedModelPath ?? "") }) {
                if model.supportsThinking { return true }
            }
            if ModelConfig.supportsThinking(
                modelName: session.selectedModelName,
                modelPath: session.selectedModelPath
            ) {
                return true
            }
        }
        return false
    }

    var isThinkingEnabledForActiveSession: Bool {
        if let session = activeSessionBinding.wrappedValue, let enabled = session.isThinkingEnabled {
            return enabled
        }
        return defaultThinkingEnabled
    }

    /// The effort words the active conversation's model publishes, when its
    /// family names its own ladder (NemoChonk's `tekken.json` publishes
    /// `low`/`high`/`max`). Empty for every other family, which keeps the
    /// engine's High/Low menu.
    var activeModelEffortLadder: [String] {
        let session = activeSessionBinding.wrappedValue
        let path = session?.selectedModelPath ?? activeLoadedModelPath
        return ModelConfig.nemoChonkEffortLadder(modelPath: path) ?? []
    }

    /// Whether the active model's chat template exposes graded thinking levels
    /// (Spark X2.6's `reasoning_effort`), for rendering the level menu.
    var activeModelSupportsThinkingLevels: Bool {
        if let loadedPath = activeLoadedModelPath,
           supportsThinkingLevels(modelPath: loadedPath, modelId: nil) {
            return true
        }
        let session = activeSessionBinding.wrappedValue
        return supportsThinkingLevels(modelPath: session?.selectedModelPath, modelId: session?.selectedModelId)
    }

    /// What the active conversation's CLOUD model knows about reasoning, or
    /// `.unknown` when nothing is known (the composer then keeps today's
    /// behaviour).
    ///
    /// Resolved from the conversation's model, not the global selection: an
    /// async send may resume after the user switched chats, the same hazard
    /// `supportsVision(for:)` documents.
    var activeCloudReasoningChoices: CloudReasoningChoices {
        let key = cloudReasoningCacheKey
        if let cache = cloudReasoningCache, cache.key == key {
            return cache.choices
        }
        // A miss is the frame a selection or a store changed. Answer it from the
        // store, because this is the value the composer must draw NOW, and let
        // `refreshCloudReasoningCache` store it from the change handler below:
        // writing `@State` during a render is not allowed. Every frame after it
        // is then a dictionary-free lookup.
        guard let session = activeSessionBinding.wrappedValue else { return .unknown }
        return cloudReasoningResolution(for: session)
    }

    /// One resolved answer, kept beside the key it was resolved for.
    private struct CloudReasoningCache {
        var key: String
        var choices: CloudReasoningChoices
    }
    /// The answer `activeCloudReasoningChoices` is served from.
    ///
    /// It exists because `body` re-evaluates on every streamed frame: the
    /// composer's speed, token count and off-disk indicators all move per
    /// token. Resolving reads three per-provider JSON stores whose cost grows
    /// with the catalog -- a gateway can carry hundreds of models -- and this
    /// view asks for the answer once per frame. The key carries everything that
    /// can change it, so a stale entry is impossible rather than unlikely.
    @State private var cloudReasoningCache: CloudReasoningCache?

    /// Everything that can change the resolved ladder, as one comparable
    /// string: which conversation and cloud model resolve, that model's
    /// endpoint (a re-pointed provider answers differently, and the fallback
    /// table is keyed by host), the installed backend a session with no explicit
    /// model inherits, the reasoning store's revision, and the model list's own
    /// stamp -- the registry's removal paths drop a model's ladder and signal
    /// through a rescan rather than the reasoning signal.
    private var cloudReasoningCacheKey: String {
        let session = activeSessionBinding.wrappedValue
        let cloud = session.flatMap { cloudModelResolution(for: $0) }
        return Self.reasoningCacheKey(
            sessionId: session?.id,
            providerId: cloud?.provider.id,
            providerEndpoint: cloud?.provider.openAIBaseURL.absoluteString,
            providerModelId: cloud?.providerModelId,
            installedModelPath: installedModelPath,
            reasoningRevision: reasoningSignal.revision,
            modelListStamp: localModelManager.lastScanDate
        )
    }

    /// The composer's cache key as a pure function of everything that can
    /// change the resolved ladder.
    ///
    /// Pure so the invalidation is testable: extracting this is what lets a
    /// case prove that bumping `CloudReasoningSignal.revision` (the write path
    /// every store mutation is paired with) changes the key, which deleting the
    /// revision term would otherwise silently stop doing.
    nonisolated static func reasoningCacheKey(
        sessionId: UUID?,
        providerId: String?,
        providerEndpoint: String?,
        providerModelId: String?,
        installedModelPath: String?,
        reasoningRevision: UInt64,
        modelListStamp: Date?
    ) -> String {
        [
            sessionId?.uuidString ?? "",
            providerId ?? "",
            providerEndpoint ?? "",
            providerModelId ?? "",
            installedModelPath ?? "",
            String(reasoningRevision),
            modelListStamp.map { String($0.timeIntervalSince1970) } ?? ""
        ].joined(separator: "|")
    }

    private func cloudReasoningResolution(for session: ChatSession) -> CloudReasoningChoices {
        guard let cloud = cloudModelResolution(for: session) else { return .unknown }
        return CloudReasoningPolicy.resolveChoices(modelId: cloud.providerModelId, provider: cloud.provider)
    }

    /// Stores the ladder for the current key. Called from change handlers and
    /// `onAppear` only, never from `body`: writing `@State` during a render is a
    /// SwiftUI error, and this value is exactly what the render needs.
    private func refreshCloudReasoningCache() {
        let key = cloudReasoningCacheKey
        guard cloudReasoningCache?.key != key else { return }
        guard let session = activeSessionBinding.wrappedValue else {
            cloudReasoningCache = nil
            return
        }
        cloudReasoningCache = CloudReasoningCache(
            key: key,
            choices: cloudReasoningResolution(for: session)
        )
    }

    /// Whether the active model can be sent images. Cloud providers opt in per
    /// model in Settings; local weights always report false today because the
    /// engine has no vision tower, and a false value makes the composer refuse
    /// an attachment instead of sending pixels that would be silently dropped.
    var activeModelSupportsVision: Bool {
        supportsVision(for: activeSessionBinding.wrappedValue)
    }

    /// Vision capability for one conversation's model, resolved from that
    /// conversation: an async send may resume after the user switched chats.
    private func supportsVision(for session: ChatSession?) -> Bool {
        guard let session else { return false }
        let selectedId = session.selectedModelId ?? ""
        let selectedPath = session.selectedModelPath ?? ""
        if let model = localModelManager.discoveredModels.first(where: {
            $0.id == selectedId || $0.snapshotPath == selectedPath
        }) {
            return model.supportsVision
        }
        // A restored cloud selection whose registry entry is absent still needs a
        // verdict; resolve it from the persisted list so a re-registered model
        // stays usable.
        if let resolved = cloudModelResolution(for: session) {
            return CloudModelRegistry.modelIdsWithVisionSupport(for: resolved.provider)
                .contains(resolved.providerModelId)
        }
        return false
    }

    /// Mirrors a provider's own image rejection into the in-memory model list so
    /// the composer's attachment gate flips immediately, without waiting for the
    /// next scan.
    private func applyVisionCapabilityChange(
        provider: CloudProvider,
        providerModelId: String,
        supported: Bool
    ) {
        let id = CloudModelAddress.modelId(providerId: provider.id, providerModelId: providerModelId)
        guard let idx = localModelManager.discoveredModels.firstIndex(where: { $0.id == id }) else { return }
        localModelManager.discoveredModels[idx].supportsVision = supported
    }

    /// Whether a cloud model accepts images. The discovered entry mirrors the
    /// registry, but a restored conversation can outlive a rescan, so the
    /// persisted list is the fallback.
    private func visionSupport(forProvider provider: CloudProvider, providerModelId: String) -> Bool {
        let id = CloudModelAddress.modelId(providerId: provider.id, providerModelId: providerModelId)
        if let model = localModelManager.discoveredModels.first(where: { $0.id == id }) {
            return model.supportsVision
        }
        return CloudModelRegistry.modelIdsWithVisionSupport(for: provider).contains(providerModelId)
    }

    /// Local weights and the Apple Foundation Model have no vision tower, so a
    /// historical user turn that carried images renders a metadata-only notice
    /// instead of losing the picture silently. Mirrors the cloud assembler's
    /// omission policy so switching a conversation to local weights is honest.
    private static func localAttachmentNotice(for message: ChatMessage) -> String {
        guard let count = message.attachments?.count, count > 0 else { return "" }
        return "\n\n" + CloudMessageAssembler.omittedImagesNotice(
            count: count,
            reason: "model has no vision support"
        )
    }

    /// The model-facing text of a stored tool result, matching what the live
    /// continuation's `framedToolResponses` puts inside the family's result
    /// frame for a tool whose output is already rendered on `ToolCallRecord`.
    ///
    /// `ToolCallRecord.output` is already `renderToolResultForModel(json)` (or
    /// already-rendered text for relay reports). Appends the omitted-image
    /// notice when a tool result carried pictures that could not be rendered
    /// as pixels (unreadable ref, or a model without a vision tower), so a
    /// rebuild never silently drops a picture the live turn showed.
    nonisolated static func rebuiltToolResultText(
        for call: ToolCallRecord,
        renderedImageCount: Int
    ) -> String {
        let base = call.output ?? call.error ?? ""
        let attachmentCount = call.attachments?.count ?? 0
        let omitted = attachmentCount - renderedImageCount
        guard omitted > 0 else { return base }
        let notice = CloudMessageAssembler.omittedImagesNotice(
            count: omitted, reason: "could not be read"
        )
        return base.isEmpty ? notice : base + "\n\n" + notice
    }

    /// Reads each attached image once and encodes it as an `image_url` data URL.
    /// Runs off the main actor: a 4 MB PNG becomes ~5.3 MB of base64, and the
    /// cloud loop re-assembles its message history on every agent step.
    private nonisolated static func buildImageDataURLs(for messages: [ChatMessage]) -> [UUID: [String]] {
        var payload: [UUID: [String]] = [:]
        let store = ImageAttachmentStore.shared
        for message in messages {
            guard let refs = message.attachments, !refs.isEmpty else { continue }
            let urls = refs.compactMap { ref -> String? in
                guard let data = store.data(for: ref) else { return nil }
                return PreparedImage.dataURL(mimeType: ref.mimeType, data: data)
            }
            if !urls.isEmpty {
                payload[message.id] = urls
            }
        }
        return payload
    }

    /// Source digests of the pictures `view_image` already placed in this
    /// conversation. Seeded into a fresh turn's guard state so a later turn
    /// that views the same file answers "already visible" instead of writing a
    /// second asset and a second image span.
    nonisolated static func previouslyViewedImageDigests(in messages: [ChatMessage]) -> [String] {
        var seen = Set<String>()
        var out: [String] = []
        for message in messages {
            for call in message.toolCalls ?? [] {
                for ref in call.attachments ?? [] {
                    guard let digest = ref.sourceDigest, !digest.isEmpty else { continue }
                    if seen.insert(digest).inserted { out.append(digest) }
                }
            }
        }
        return out
    }

    /// One assistant turn of a NemoChonk history rebuild, as the v15 template
    /// writes it: `[THINK]...[/THINK]` for the reasoning, the stored prose, then
    /// the record's own `[TOOL_CALLS]` blocks.
    ///
    /// The canonical call block the reply reducer leaves in `content` is
    /// REMOVED first: the record's own block is what the template receives, and
    /// leaving the canonical one in place put the call in the prompt twice --
    /// once as prose, once as the family's block -- so the rebuilt turn no
    /// longer matched the generation the pin recorded. Extracted so the
    /// composition is testable without a live session.
    nonisolated static func nemoChonkRebuiltAssistantBody(
        thinking: String?,
        content: String,
        calls: [ToolCallRecord],
        markers: NemoChonkPromptMarkers = .familyDefault
    ) -> String {
        let think = (thinking ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        var body = ""
        if !think.isEmpty {
            body += markers.beginThink + think + markers.endThink
        }
        let prose = calls.isEmpty
            ? content
            : NemoChonkReply.removingCanonicalBlocks(content)
                .trimmingCharacters(in: .whitespacesAndNewlines)
        if !prose.isEmpty { body += prose }
        for call in calls {
            if !call.rawArguments.isEmpty {
                body += markers.toolCalls + call.name + markers.args + call.rawArguments
            } else {
                body += NemoChonkToolDialect.renderCall(
                    name: call.name,
                    arguments: call.arguments.mapValues { "\($0)" }
                )
            }
        }
        return body
    }

    /// One assistant turn of a NemoChonk history rebuild: the RAW generation
    /// when the message stored one, else the best reconstruction from its
    /// trimmed display parts.
    ///
    /// The raw bytes are the only exact answer. `content` and
    /// `thinkingContent` have been split, trimmed and stripped of an empty
    /// `[THINK][/THINK]` for the UI, so a turn rebuilt from them can never be
    /// byte-identical to the generation the pin recorded: `[THINK]plan[/THINK]`
    /// followed by `\nAnswer` rebuilt without its newline, `[THINK][/THINK]`
    /// disappeared, and the prefix pin stopped at that turn, re-prefilling the
    /// whole conversation from the next one onward. The verbatim replay lets
    /// `NemoChonkPrompt` write the generation as-is and add only the turn
    /// closer.
    nonisolated static func nemoChonkRebuiltAssistantTurn(
        rawGeneration: String?,
        thinking: String?,
        content: String,
        calls: [ToolCallRecord],
        markers: NemoChonkPromptMarkers = .familyDefault
    ) -> ChatPromptFormatter.ConversationTurn {
        if let raw = rawGeneration, !raw.isEmpty {
            return ChatPromptFormatter.ConversationTurn(
                role: .assistant, text: raw, verbatimAssistantRendering: true
            )
        }
        return ChatPromptFormatter.ConversationTurn(
            role: .assistant,
            text: nemoChonkRebuiltAssistantBody(
                thinking: thinking, content: content, calls: calls, markers: markers
            )
        )
    }

    /// Reads each TOOL RESULT's pictures once and encodes them as `image_url`
    /// data URLs, keyed by the `ToolCallRecord.id` that produced them.
    ///
    /// The same encoder and the same cost bound as `buildImageDataURLs`, and
    /// off the main actor for the same reason: a 4 MB PNG becomes ~5.3 MB of
    /// base64 and the cloud loop re-assembles its history on every step.
    private nonisolated static func buildToolImageDataURLs(for messages: [ChatMessage]) -> [UUID: [String]] {
        buildToolImageDataURLs(for: messages.flatMap { $0.toolCalls ?? [] })
    }

    /// The same encoder over a bare record list, so the cloud loop can encode
    /// the records a step just produced without re-walking the whole history.
    private nonisolated static func buildToolImageDataURLs(for records: [ToolCallRecord]) -> [UUID: [String]] {
        var payload: [UUID: [String]] = [:]
        let store = ImageAttachmentStore.shared
        for call in records {
            guard let refs = call.attachments, !refs.isEmpty else { continue }
            let urls = refs.compactMap { ref -> String? in
                guard let data = store.data(for: ref) else { return nil }
                return PreparedImage.dataURL(mimeType: ref.mimeType, data: data)
            }
            if !urls.isEmpty {
                payload[call.id] = urls
            }
        }
        return payload
    }

    /// The records a step produced whose pictures are not yet encoded into the
    /// turn's `toolImageDataURLs` map. The map is seeded from the pre-turn
    /// history, so a `view_image` executed mid-turn is exactly a record with
    /// attachments and no entry — the cloud loop encodes these and merges.
    nonisolated static func toolRecordsNeedingImageEncoding(
        _ records: [ToolCallRecord],
        encoded: [UUID: [String]]
    ) -> [ToolCallRecord] {
        records.filter { $0.attachments?.isEmpty == false && encoded[$0.id] == nil }
    }

    /// Copies a finished call's outcome onto the record the transcript persists.
    ///
    /// ONE owner for this copy, because the two turn loops had drifted: the
    /// cloud loop copied `attachments` and the local loop did not, so a local
    /// `view_image` worked for the live continuation (which reads the result
    /// directly) and then vanished from the persisted record — the history
    /// rebuild emitted no placeholder, and the asset store's orphan pass
    /// deleted the file.
    nonisolated static func applyExecutionOutcome(
        _ record: inout ToolCallRecord,
        from result: ToolCallRecord
    ) {
        record.status = result.status
        record.output = result.output
        record.error = result.error
        record.executionDurationSeconds = result.executionDurationSeconds
        record.attachments = result.attachments
        record.userQuestion = result.userQuestion
    }

    /// Graded thinking level shown selected in the chat menu: the conversation's
    /// choice or the clamped app default. Only meaningful for level-capable models.
    var thinkingEffortForActiveSession: ThinkingEffort {
        activeSessionBinding.wrappedValue?.thinkingEffort ?? defaultThinkingEffortLevel
    }

    /// The app-wide default level, clamped so a stale `dynamoe_thinking_effort`
    /// value can never reach the prompt or render an unchecked menu item.
    private var defaultThinkingEffortLevel: ThinkingEffort {
        ThinkingEffort.clamped(defaultThinkingEffort)
    }

    /// Display name for a specific conversation's model. An async send that
    /// resumed after the user switched chats must format with the model it is
    /// actually running on, not whatever is selected now.
    private func modelDisplayName(for session: ChatSession?) -> String? {
        if let name = session?.selectedModelName, !name.isEmpty { return name }
        return activeModelDisplayName
    }

    /// Whether a specific conversation's model supports thinking, derived from
    /// that conversation rather than the current selection.
    private func supportsThinking(for session: ChatSession?) -> Bool {
        // Cloud reasoning is provider-controlled; the local name heuristics below
        // would light the thinking spinner for names like "deepseek" even
        // though the cloud path has no on/off switch to honor.
        if let session, cloudModelResolution(for: session) != nil { return false }
        if ModelConfig.supportsThinking(
            config: modelConfig,
            summary: summary,
            modelName: modelDisplayName(for: session),
            modelPath: session?.selectedModelPath ?? activeLoadedModelPath
        ) {
            return true
        }
        if let session,
           let model = localModelManager.discoveredModels.first(where: {
               $0.id == (session.selectedModelId ?? "") || $0.snapshotPath == (session.selectedModelPath ?? "")
           }),
           model.supportsThinking {
            return true
        }
        return ModelConfig.supportsThinking(
            modelName: session?.selectedModelName,
            modelPath: session?.selectedModelPath
        )
    }

    /// Thinking toggle for a specific conversation, defaulting to the app default.
    private func isThinkingEnabled(for session: ChatSession?) -> Bool {
        session?.isThinkingEnabled ?? defaultThinkingEnabled
    }

    /// Whether a specific conversation's model exposes graded thinking levels,
    /// derived from that conversation rather than the current selection. The
    /// scan's result is checked first; the file probe is memoized by path.
    private func supportsThinkingLevels(for session: ChatSession?) -> Bool {
        supportsThinkingLevels(
            modelPath: session?.selectedModelPath ?? activeLoadedModelPath,
            modelId: session?.selectedModelId
        )
    }

    private func supportsThinkingLevels(modelPath: String?, modelId: String?) -> Bool {
        if let model = discoveredModel(modelPath: modelPath, modelId: modelId) {
            return model.supportsThinkingLevels
        }
        return ModelConfig.supportsThinkingLevels(modelPath: modelPath)
    }

    private func discoveredModel(modelPath: String?, modelId: String?) -> DiscoveredModel? {
        if let modelId, !modelId.isEmpty,
           let model = localModelManager.discoveredModels.first(where: { $0.id == modelId }) {
            return model
        }
        guard let modelPath, !modelPath.isEmpty else { return nil }
        return localModelManager.discoveredModels.first(where: { $0.snapshotPath == modelPath })
    }

    /// Graded thinking level for a specific conversation, defaulting to the app
    /// default. Only consumed when the model is level-capable and thinking is on.
    private func thinkingEffort(for session: ChatSession?) -> ThinkingEffort {
        session?.thinkingEffort ?? defaultThinkingEffortLevel
    }

    /// The family's own effort word for a conversation, when its model names a
    /// ladder: the conversation's menu choice (only while the checkpoint's own
    /// ladder still offers it), else the operator's `dynamoe_nemochonk_effort`
    /// override. nil for every other family, and nil when nothing was chosen.
    private func nemoChonkEffortLevel(for session: ChatSession?) -> NemoChonkEffort? {
        let path = session?.selectedModelPath ?? activeLoadedModelPath
        let ladder = ModelConfig.nemoChonkEffortLadder(modelPath: path) ?? []
        let selection = NemoChonkEffort.offered(session?.nemoChonkEffort, ladder: ladder)
        return NemoChonkEffort.chosen(selection: selection, ladder: ladder)
    }

    var activeSessionBinding: Binding<ChatSession?> {
        Binding<ChatSession?>(
            get: {
                if let id = selectedSessionId {
                    return sessions.first(where: { $0.id == id }) ?? sessions.first
                }
                return sessions.first
            },
            set: { updated in
                guard let updated = updated else { return }
                if let idx = sessions.firstIndex(where: { $0.id == updated.id }) {
                    sessions[idx] = updated
                }
            }
        )
    }

    /// The conversation the window is actually showing, resolved the same way
    /// `activeSessionBinding` resolves it: `selectedSessionId` can name a
    /// conversation that is no longer in `sessions`, and a bare
    /// `selectedSessionId ?? first` would then disagree with the chat rendered
    /// beside it. Per-conversation composer state is keyed by THIS id.
    private var visibleSessionId: UUID? {
        activeSessionBinding.wrappedValue?.id
    }

    /// The context length the loaded checkpoint's next local turn will be
    /// provisioned for, for the visible conversation's header.
    ///
    /// Nil for a cloud or on-device conversation (their windows are not the
    /// local KV plan's) and when nothing is loaded. The value is cached inside
    /// the engine, so this is a dictionary-like read per body pass.
    private var visibleLocalContextWindow: Int? {
        guard let session = activeSessionBinding.wrappedValue else { return nil }
        if CloudModelAddress.selectionIsUnresolved(
            modelId: session.selectedModelId, modelPath: session.selectedModelPath
        ) { return nil }
        if CloudModelAddress.conversationUsesCloudBackend(
            modelId: session.selectedModelId,
            modelPath: session.selectedModelPath,
            installedIsCloud: isCloudModelActive
        ) { return nil }
        if sessionUsesAppleFoundationModel(session) { return nil }
        // A chat pinned to a DIFFERENT local checkpoint than the one loaded in
        // the engine would swap models on send (`ensureModelLoaded`), so the
        // loaded engine's window is not this chat's window.
        if let pinnedPath = session.selectedModelPath, !pinnedPath.isEmpty,
           !CloudModelAddress.isCloudPath(pinnedPath),
           !Self.modelPathsMatch(pinnedPath, AppleFoundationModelService.modelPath),
           let enginePath = CompletionEngine.shared.loadedModelPath,
           !Self.modelPathsMatch(pinnedPath, enginePath) {
            return nil
        }
        // Tool-result images (`view_image` attachments on `call.attachments`)
        // also charge the vision tower's decoded weights on the next turn.
        let hasImages = Self.sessionHasImages(session)
        return CompletionEngine.shared.provisionedContextLength(includesVision: hasImages)
    }

    /// Whether any message or tool result in `session` carries an image
    /// attachment (both charge NemoChonk's vision-decoded weights in the plan).
    nonisolated static func sessionHasImages(_ session: ChatSession) -> Bool {
        session.messages.contains { msg in
            !(msg.attachments ?? []).isEmpty
                || (msg.toolCalls ?? []).contains { !($0.attachments ?? []).isEmpty }
        }
    }

    /// The token budget one tool result actually gets, clamped to a share of
    /// the context window of the model actually serving the turn/run (nil
    /// leaves the operator's setting untouched).
    private func effectiveToolOutputTokenBudget(
        contextWindow: Int?,
        configured: Int? = nil
    ) -> Int {
        AgentHarness.effectiveToolOutputTokenBudget(
            configured: configured ?? maxToolOutputLength,
            contextWindow: contextWindow
        )
    }

    /// The local window for the turn running in `sessionId`: the loaded
    /// engine's provisioned context when that engine is the model this turn
    /// runs on, else nil (never another checkpoint's window, and never a
    /// local window for a cloud or Apple Foundation Model turn).
    private func localToolOutputContextWindow(for sessionId: UUID?) -> Int? {
        let session = sessionId.flatMap { id in sessions.first(where: { $0.id == id }) }
        return Self.localToolOutputContextWindow(
            for: session,
            installedModelPath: installedModelPath,
            installedIsCloud: isCloudModelActive,
            loadedEngineModelPath: CompletionEngine.shared.loadedModelPath,
            provisionedWindow: { includesVision in
                CompletionEngine.shared.provisionedContextLength(includesVision: includesVision)
            }
        )
    }

    /// Pure rule behind `localToolOutputContextWindow(for:)`, using the same
    /// backend guards as `visibleLocalContextWindow`: nil for an unresolved
    /// cloud selection, a cloud conversation (pinned or defaulted to an
    /// installed cloud backend), an Apple Foundation Model conversation
    /// (pinned, or unpinned while AFM is installed), or a chat pinned to a
    /// different local checkpoint than the loaded engine.
    nonisolated static func localToolOutputContextWindow(
        for session: ChatSession?,
        installedModelPath: String?,
        installedIsCloud: Bool,
        loadedEngineModelPath: String?,
        provisionedWindow: (Bool) -> Int?
    ) -> Int? {
        if let session {
            if CloudModelAddress.selectionIsUnresolved(
                modelId: session.selectedModelId, modelPath: session.selectedModelPath
            ) { return nil }
            if CloudModelAddress.conversationUsesCloudBackend(
                modelId: session.selectedModelId,
                modelPath: session.selectedModelPath,
                installedIsCloud: installedIsCloud
            ) { return nil }
            if sessionUsesAppleFoundationModel(
                session, installedModelPath: installedModelPath
            ) { return nil }
            if let pinnedPath = session.selectedModelPath, !pinnedPath.isEmpty,
               !CloudModelAddress.isCloudPath(pinnedPath),
               !Self.modelPathsMatch(pinnedPath, AppleFoundationModelService.modelPath),
               let enginePath = loadedEngineModelPath,
               !Self.modelPathsMatch(pinnedPath, enginePath) {
                return nil
            }
        } else if installedIsCloud
                    || installedModelPath == AppleFoundationModelService.modelPath {
            return nil
        }
        let hasImages = session.map(Self.sessionHasImages) ?? false
        return provisionedWindow(hasImages)
    }

    /// Whether two model paths name the same checkpoint directory/file after
    /// resolving symlinks and `/var` vs `/private/var` spellings.
    nonisolated static func modelPathsMatch(_ lhs: String?, _ rhs: String?) -> Bool {
        guard let lhs, !lhs.isEmpty, let rhs, !rhs.isEmpty else { return false }
        if lhs == rhs { return true }
        let a = URL(fileURLWithPath: lhs).resolvingSymlinksInPath().standardizedFileURL.path
        let b = URL(fileURLWithPath: rhs).resolvingSymlinksInPath().standardizedFileURL.path
        return a == b
    }

    private func applyProfile(_ profile: ModelProfileType, for modelIdentifier: String? = nil) {
        let modelKey = modelIdentifier ?? activeModelDisplayName ?? localModelManager.defaultModelId
        let settings = ModelProfileManager.shared.getProfile(for: modelKey, type: profile)
        self.activeProfile = profile
        ModelProfileManager.shared.setActiveProfile(for: modelKey, type: profile)

        self.temperature = settings.temperature
        self.topP = settings.topP
        self.minP = settings.minP
        self.topK = settings.topK
        self.repetitionPenalty = settings.repetitionPenalty
        self.presencePenalty = settings.presencePenalty
        self.maxNewTokens = settings.maxNewTokens
        // The profile's prompt is the shipped default unless the user customized
        // it in Models ▸ Configure Profiles. When it is still the shipped text,
        // the saved User Default System Prompt (Settings ▸ Generation) wins —
        // otherwise "Save as Default" was written to UserDefaults and then
        // overwritten here on every model switch, profile switch, session
        // selection and launch.
        //
        // The customization flag is STORED on the profile, so this reads no
        // shipped text and stats no snapshot: the resolve path is pure.
        self.systemPrompt = ModelConfig.resolvedSystemPrompt(
            profilePrompt: settings.systemPrompt,
            isCustomized: settings.promptIsCustomized(type: profile, modelName: modelKey)
        )
        self.jetSpecEnabled = settings.jetSpecEnabled
        self.jetSpecMaxDepth = settings.jetSpecMaxDepth
        self.jetSpecBranchingFactor = settings.jetSpecBranchingFactor
        self.jetSpecMaxExpertCap = settings.jetSpecMaxExpertCap
    }

    /// Starts a model switch. Returns the task that finishes once the requested
    /// model's engine and buffers are installed (or the load fails), so callers
    /// that must run against the new model can await it; UI callers ignore it.
    @discardableResult
    private func switchModel(to model: DiscoveredModel, sessionId: UUID? = nil) -> Task<Void, Never>? {
        // Capture the conversation this switch is for before any suspension, so
        // a deferred switch still records the model on the intended session even
        // if the user selects another conversation while it waits.
        let targetSessionId = sessionId ?? selectedSessionId ?? sessions.first?.id
        // Mint a request id before any suspension. Requests that wait out a
        // teardown resume in an order Swift does not guarantee, so without this an
        // older selection could resume last and install its engine over a newer
        // one; only the latest request is allowed to complete.
        modelSwitchRequestId &+= 1
        let requestId = modelSwitchRequestId
        // Never swap the engine/buffers out from under a turn that is USING
        // them: its mmaps are unmapped when the old engine releases, which would
        // fault any GPU work still in progress.
        //
        // Narrowed to the ENGINE in slice 4, and the narrowing is load-bearing
        // rather than cosmetic: a live CLOUD turn owns no mapping and no
        // buffer, so stopping it here would kill a provider request — billing
        // the operator for it and dropping the answer — for a swap it does not
        // care about. A send still QUEUED for the engine is included via
        // `engineSessionIds`: the switch must cancel that relaunch, which would
        // otherwise launch against the outgoing engine or be refused mid-load.
        //
        // A CLOUD switch must not stop an engine turn at all, and that is the
        // bug slice 5a left behind: the guard above was narrowed to the ENGINE,
        // but it still fires for every switch, including one that will install a
        // `cloud://` sentinel and never sample on the engine.
        //
        // Observed live: a local prefill streaming in chat A, the operator opens
        // chat B, picks a cloud model, and the prefill dies with "Generation
        // stopped by user." because this line found the engine held by chat A.
        // The operator asked to point chat B at a provider, not to abandon chat
        // A's turn — and the swap that follows releases nothing chat A uses.
        //
        // A `cloud://` switch also SKIPS the teardown wait below, for the same
        // reason: `coordinateCloudModelActivation` is the only caller that
        // awaits `awaitGenerationTeardown`, and that helper stops the engine turn
        // as its first act. Leaving the wait in place would reintroduce the same
        // stop one `await` later.
        //
        // `stopEngineTurn()` rather than `stopAutoregressiveGeneration()` for the
        // switches that DO need it (a weights load, the on-device model): the
        // latter stops the VISIBLE conversation's turn, and after a model-picker
        // click the visible chat can be a cloud one while the engine is held by
        // a background chat.
        // A pre-flight compaction is an in-flight turn step even though it
        // released the engine slot to run the on-device summarizer. Cancel
        // pre-flights for the target session (and for every session when a
        // weights/AFM switch will unload the shared engine) so none of them
        // relaunch into a different model mid-load.
        cancelLocalContextPreflights(sessionId: targetSessionId)
        if !model.isCloudModel {
            cancelLocalContextPreflights()
            stopEngineTurn()
        }
        // `stopEngineTurn` can end a PARKED send, and ending a record reconciles
        // the engine to the selection (`endTurn`), which is a switch of its own.
        // That nested request is NEWER than this one, so this one must not
        // install over it: the same rule the waiting path below applies after
        // every suspension, asked here because the stop can complete one.
        guard requestId == modelSwitchRequestId else { return nil }
        // A cloud activation installs a sentinel and releases nothing, so it has
        // no reason to wait for a cancelled engine turn to unwind — and waiting
        // would be actively wrong here, because the release it performs
        // (`configure(... activeLoadedModelPath: nil)`) is harmless to a turn
        // that keeps running while a LOAD would not be. Going straight to
        // `completeModelSwitch` is also what lets `coordinateCloudModelActivation`
        // avoid `awaitGenerationTeardown`, the helper that would otherwise stop
        // the very turn this change exists to protect.
        if model.isCloudModel {
            return completeModelSwitch(to: model, sessionId: targetSessionId)
        }
        guard let teardown = generationTeardownTask else {
            return completeModelSwitch(to: model, sessionId: targetSessionId)
        }
        // A cancelled generation is still unwinding and may still be inside a
        // kernel dispatch. Loading a new engine now would unmap its mmaps and
        // reset the shared buffers out from under it, so wait for the teardown.
        return Task { @MainActor in
            await teardown.value
            // A newer switch owns the outcome now; dropping this stale request
            // keeps it from superseding the user's newer selection.
            guard requestId == self.modelSwitchRequestId else { return }
            // A generation may have started during the wait: stop it and wait for
            // that teardown too, since swapping resets the shared buffers it uses.
            self.stopEngineTurn()
            if let next = self.generationTeardownTask {
                await next.value
                guard requestId == self.modelSwitchRequestId else { return }
            }
            // The stop above can supersede this request the same way the one
            // before the wait did, and no teardown may be left to await.
            guard requestId == self.modelSwitchRequestId else { return }
            await self.completeModelSwitch(to: model, sessionId: targetSessionId).value
        }
    }

    /// Records the model a conversation is about to run on.
    ///
    /// A DIFFERENT model drops the conversation's cloud effort. A provider
    /// word is a choice against ONE model's ladder, so a word the new ladder
    /// happens to contain (both offer `high`) was still not chosen for it;
    /// `offeredEffort` only drops words the new ladder does NOT offer, which
    /// is the other half of the same rule. The composer menu and the send path
    /// both read the field, so clearing it here is what keeps "stored per
    /// conversation" from meaning "stored per conversation, whatever model it
    /// is now pointed at".
    private func assignSelectedModel(_ model: DiscoveredModel, toSession sessionId: UUID?) {
        guard let sessionId,
              let idx = sessions.firstIndex(where: { $0.id == sessionId }) else { return }
        sessions[idx].cloudReasoningEffort = Self.effortWordAfterModelChange(
            sessions[idx].cloudReasoningEffort,
            from: sessions[idx].selectedModelId,
            to: model.id
        )
        // The family's own word is a choice against THIS family's ladder, so a
        // model change drops it for the same reason the cloud word is dropped:
        // a word the next model happens to offer was still chosen for the
        // previous one.
        sessions[idx].nemoChonkEffort = Self.effortWordAfterModelChange(
            sessions[idx].nemoChonkEffort,
            from: sessions[idx].selectedModelId,
            to: model.id
        )
        sessions[idx].selectedModelId = model.id
        sessions[idx].selectedModelName = model.displayName
        sessions[idx].selectedModelPath = model.snapshotPath
    }

    /// A stored effort WORD after the conversation's model changes: kept only
    /// when the model did not, and nil otherwise. Serves both the cloud
    /// provider's word and NemoChonk's own ladder word -- each is a choice
    /// against ONE model's ladder, and a word the next model happens to offer
    /// was still chosen for the previous one. Pure so the rule is pinned
    /// without a view or a load.
    nonisolated static func effortWordAfterModelChange(
        _ current: String?,
        from previousModelId: String?,
        to newModelId: String
    ) -> String? {
        previousModelId == newModelId ? current : nil
    }

    /// The notice for a send refused because another conversation holds the
    /// single-flight engine.
    ///
    /// Named, not silent. The composer draws Send in this chat (it has no turn
    /// of its own), so a click that does nothing reads as a dead button. The
    /// verdict carries the holder, so the sentence can say WHICH chat has the
    /// engine — the same shape the on-device branch's refusal uses.
    ///
    /// Pure so the wording is pinned without a window: the glyph is not one of
    /// `StatusNoticePolicy.severityByGlyph`'s fault glyphs, so the notice reads
    /// as information and clears itself, and it must not be swallowed as turn
    /// narration — it is a refusal, which is the one thing the pill exists to
    /// say.
    nonisolated static func engineBusyNotice(holderTitle: String?) -> String {
        let trimmed = holderTitle?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let busyIn = trimmed.isEmpty ? "another conversation" : trimmed
        return "⏳ The local model is busy in \(busyIn). Send again when that turn finishes."
    }

    /// The non-suspending half of a model switch. Runs only once no cancelled
    /// generation is still using the shared engine and buffers, and returns the
    /// load task so a caller can wait for that specific model to be ready.
    ///
    /// The state below is published OPTIMISTICALLY, before the load has an
    /// engine to install. A load can still be refused after that (the swap
    /// claim, or a newer request superseding this one), and leaving the state
    /// pointed at the model that was refused made the conversation render B and
    /// sample with B's profile while the engine kept serving A. The refusal path
    /// is handed the state this switch replaced so it can put it back.
    @discardableResult
    private func completeModelSwitch(to model: DiscoveredModel, sessionId targetSessionId: UUID?) -> Task<Void, Never> {
        if model.isCloudModel {
            return coordinateCloudModelActivation(of: model, sessionId: targetSessionId)
        }
        if model.isAppleFoundationModel {
            return coordinateAppleFoundationModelActivation(of: model, sessionId: targetSessionId)
        }
        // Captured before anything below changes it.
        let previousPath = activeLoadedModelPath
        let previousLastUsedId = localModelManager.lastUsedModelId
        let previousProfile = activeProfile
        let previousProfileKey = previousPath.flatMap {
            localModelManager.getModel(byId: $0)?.id ?? $0
        }
        let previousSessionModel: (id: String?, name: String?, path: String?, cloudReasoningEffort: String?, nemoChonkEffort: String?)? = {
            guard let sid = targetSessionId,
                  let idx = sessions.firstIndex(where: { $0.id == sid }) else { return nil }
            let session = sessions[idx]
            return (
                session.selectedModelId,
                session.selectedModelName,
                session.selectedModelPath,
                session.cloudReasoningEffort,
                session.nemoChonkEffort
            )
        }()

        PrefixCacheManager.shared.invalidate()
        activeLoadedModelPath = model.snapshotPath
        localModelManager.setLastUsedModel(id: model.id)
        assignSelectedModel(model, toSession: targetSessionId)
        let preferredProfile = ModelProfileManager.shared.getActiveProfile(for: model.id)
        applyProfile(preferredProfile, for: model.id)
        let loadTask = loadAndBridgeToMetal(filePath: model.snapshotPath) { [previousPath, previousLastUsedId, previousProfile, previousProfileKey, previousSessionModel, targetSessionId] in
            // A newer switch (or an explicit selection) owns the state now.
            guard self.activeLoadedModelPath == model.snapshotPath else { return }
            self.activeLoadedModelPath = previousPath
            self.localModelManager.lastUsedModelId = previousLastUsedId
            if let key = previousProfileKey {
                self.applyProfile(previousProfile, for: key)
            } else {
                self.applyProfile(previousProfile)
            }
            if let sid = targetSessionId,
               let idx = self.sessions.firstIndex(where: { $0.id == sid }),
               let previousSessionModel {
                self.sessions[idx].selectedModelId = previousSessionModel.id
                self.sessions[idx].selectedModelName = previousSessionModel.name
                self.sessions[idx].selectedModelPath = previousSessionModel.path
                self.sessions[idx].cloudReasoningEffort = previousSessionModel.cloudReasoningEffort
                self.sessions[idx].nemoChonkEffort = previousSessionModel.nemoChonkEffort
            }
        }
        return loadTask
    }

    /// Makes the model a conversation expects the active one, and waits for it to
    /// finish installing, before an async send. A send that waited out a teardown
    /// can resume after the user selected another chat and ran `switchModel`,
    /// which would otherwise leave the replacement turn running against the newly
    /// loaded model while targeting the old conversation. The await matters
    /// because `loadAndBridgeToMetal` returns while the previous engine and
    /// buffers are still installed.
    ///
    /// Returns whether the requested path is the one whose engine/summary/tokenizer
    /// are actually installed. A switch can drop this request when a newer one
    /// supersedes it (see `modelSwitchRequestId`), and a load can fail, so the
    /// awaited work may complete without this model usable; callers must then
    /// refuse to send rather than run on the old engine.
    @discardableResult
    private func ensureModelLoaded(forSession sessionId: UUID?) async -> Bool {
        guard let sessionId,
              let session = sessions.first(where: { $0.id == sessionId }),
              let targetPath = session.selectedModelPath,
              !targetPath.isEmpty else { return true }
        // Never hand an unresolved cloud sentinel to the weights loader: it has
        // no safetensors to mmap, and the send path refuses this selection too.
        if CloudModelAddress.selectionIsUnresolved(
            modelId: session.selectedModelId,
            modelPath: targetPath
        ) {
            showStatus("⚠️ This conversation's cloud model could not be resolved. Reselect the model in the model picker.")
            return false
        }
        // A send that will not sample on the engine must not settle it. This is
        // the line that lets a cloud turn answer while a local turn streams in
        // another chat: without it, this method reaches `switchModel` ->
        // `completeModelSwitch` -> `coordinateCloudModelActivation`, which
        // releases the engine (`configure(... activeLoadedModelPath: nil)`,
        // `releaseShardMappings`, `BackbonePinPool.release`) and unmaps the
        // mappings the live local turn is computing on.
        //
        // The admission is re-resolved HERE rather than taken from the caller,
        // because this method is reached from three of them (a fresh send, an
        // interrupt replacement, and the dequeued-prompt path) and a backend
        // answer that has to be threaded through three call sites is one that
        // will eventually disagree with the send gate's. The gate and this read
        // the same pure resolver.
        if !sessionSettlesEngine(sessionId) {
            // This send does not sample on the engine, so the engine is not its
            // to settle. The unresolved-selection refusal above still applies,
            // so a cloud conversation whose provider vanished is refused rather
            // than launched.
            //
            // What is still owed is the ENGINE-FREE half of activation, which
            // `activateCloudModel` performs as a side effect of the swap it is
            // no longer allowed to do:
            //
            //  * the model's sampling profile, because the request carries these
            //    @State values (temperature, topP, presencePenalty) and a
            //    conversation restored on a cloud model has never had its
            //    profile applied in this process;
            //  * reasoning discovery, which is an unbilled GET plus a memoized
            //    probe and decides whether the composer's Reasoning menu has a
            //    ladder to offer.
            //
            // Neither touches the engine: no `configure`, no `releaseShardMappings`,
            // no sentinel install. `installedModelPath` keeps describing what the
            // ENGINE holds, so a local turn streaming in another chat is
            // untouched and the next local send still finds its weights in place.
            prepareCloudTurnWithoutEngine(for: session)
            return true
        }
        if installedModelPath == targetPath {
            // The engine for this path may still be installing; wait for that
            // specific load rather than sending against the previous model.
            if isLoadingModel { await modelLoadTask?.value }
            // The turn samples from the window's @State profile, and the engine
            // already holding this model is exactly the case that used to skip
            // applying it — a cloud chat selected in between left ITS profile on
            // those values, and the local turn ran with it. The send path is the
            // last chance to restore, so it does so here as well as on selection.
            //
            // ACCEPTED COST, stated because it is a real one: this restores
            // UNCONDITIONALLY, so an operator who dragged a slider in Settings
            // without pressing Save has that edit replaced by the stored profile
            // on the next send that reaches this branch. The alternative is to
            // track which model's profile the `@State` values currently belong to
            // and skip the restore when it is already this one — but that state
            // has to be reverted alongside `applyProfile`'s own optimistic
            // apply-then-undo in `switchModel`, and getting that wrong suppresses
            // the restore in exactly the case it exists for. The edit is not
            // LOST (the sliders still show it until the send), and the stored
            // profile is the thing the operator asked for by saving one, so the
            // trade is the restore being occasionally too eager rather than the
            // clobbered-profile bug coming back.
            applyLocalConversationProfile(for: session)
            return isEngineUsable(forPath: targetPath)
        }
        if let model = resolvedDiscoveredModel(forPath: targetPath, session: session) {
            await switchModel(to: model, sessionId: sessionId)?.value
        } else {
            PrefixCacheManager.shared.invalidate()
            let loadTask = loadAndBridgeToMetal(filePath: targetPath)
            activeLoadedModelPath = targetPath
            if let idx = sessions.firstIndex(where: { $0.id == sessionId }) {
                sessions[idx].selectedModelPath = targetPath
            }
            let preferredProfile = ModelProfileManager.shared.getActiveProfile(for: targetPath)
            applyProfile(preferredProfile, for: targetPath)
            await loadTask.value
        }
        return isEngineUsable(forPath: targetPath)
    }

    /// The engine-free half of putting a conversation on its cloud model.
    ///
    /// Split out of `activateCloudModel` for the one caller that must NOT
    /// activate: a cloud send admitted while a local turn streams in another
    /// chat (see `TurnAdmission.engineInstallRequirement`). Everything here is
    /// conversation- or settings-scoped — a profile applied to `@State`, a
    /// memoized discovery request — and nothing is engine-scoped, which is the
    /// property that makes it safe to run beside a live local turn.
    ///
    /// Deliberately NOT included, each for the same reason:
    ///
    ///  * `installedModelPath` / `activeLoadedModelPath` — they describe the
    ///    ENGINE. Writing a cloud sentinel there while the engine still holds
    ///    mapped weights is what would make the next local send reload a model
    ///    it never let go of.
    ///  * `localModelManager.setLastUsedModel` — a new conversation inherits the
    ///    backend the ENGINE is on (see `newConversationModel`), and this turn
    ///    is not changing that.
    ///  * `retirePlanModeUnsupportedByActiveBackend` — it repairs conversations
    ///    against the backend that was just installed, and nothing was.
    private func prepareCloudTurnWithoutEngine(for session: ChatSession) {
        guard let cloud = cloudModelResolution(for: session) else { return }
        // The same key `activateCloudModel` applies the profile for: a profile
        // belongs to the MODEL, not to the conversation, so a second chat on the
        // same provider model must not get a different one. `resolvedDiscoveredModel`
        // is the resolver that also rebuilds a virtual cloud entry for a sentinel
        // the registry no longer holds, so this cannot silently fall back to a
        // local id for a cloud conversation.
        let modelKey = resolvedDiscoveredModel(forPath: session.selectedModelPath ?? "", session: session)?.id
            ?? cloud.providerModelId
        applyProfile(ModelProfileManager.shared.getActiveProfile(for: modelKey), for: modelKey)
        startReasoningDiscovery(
            provider: cloud.provider,
            providerModelId: cloud.providerModelId
        )
    }

    /// Applies the sampling profile of a LOCAL conversation to the window's
    /// `@State` values.
    ///
    /// The counterpart to `prepareCloudTurnWithoutEngine`. A cloud conversation
    /// applies its profile when it becomes current; selecting back to a local
    /// chat whose engine is already installed takes no branch that restores,
    /// so without this the local turn kept the cloud model's temperature,
    /// penalties, system prompt and JetSpec settings. Called from selection and
    /// from the send path, because either can be the first to see the return.
    private func applyLocalConversationProfile(for session: ChatSession) {
        // The conversation's own model, else the model the engine already
        // holds, else the app default. Never a cloud model's key: this is the
        // LOCAL half of the profile decision.
        let modelKey = session.selectedModelPath
            ?? activeLoadedModelPath
            ?? localModelManager.getDefaultOrFirstModel()?.id
        guard let modelKey, !CloudModelAddress.isCloudPath(modelKey) else { return }
        applyProfile(ModelProfileManager.shared.getActiveProfile(for: modelKey), for: modelKey)
    }

    /// Whether the engine, summary, and tokenizer for `path` are installed and
    /// settled. `activeLoadedModelPath` is not used here because it is set before
    /// a load finishes and left in place on failure, so it cannot prove usability.
    private func isEngineUsable(forPath path: String) -> Bool {
        // The system on-device model has no engine/tokenizer/summary triple: it
        // is installed as soon as the sentinel path is the active backend.
        if path == AppleFoundationModelService.modelPath {
            return installedModelPath == path && !isLoadingModel
        }
        // A cloud provider entry has no local weights at all; like the system
        // model it is usable the moment its sentinel path is installed.
        if CloudModelAddress.isCloudPath(path) {
            return installedModelPath == path && !isLoadingModel
        }
        return installedModelPath == path
            && engine != nil
            && summary != nil
            && tokenizer != nil
            && !isLoadingModel
    }

    /// Resolves a conversation's model entry, rebuilding a virtual cloud entry
    /// ad hoc when the session is pinned to a provider model that is no longer
    /// in the registry (Clear, or a retired model). Without this the fallback
    /// would hand a `cloud://` sentinel to the weights loader, which has no
    /// safetensors to mmap.
    private func resolvedDiscoveredModel(forPath path: String, session: ChatSession?) -> DiscoveredModel? {
        if let model = localModelManager.getModel(byId: path) { return model }
        if let id = session?.selectedModelId, let model = localModelManager.getModel(byId: id) { return model }
        if let resolved = CloudModelAddress.parsePath(path) {
            return CloudModelRegistry.adHocDiscoveredModel(
                provider: resolved.provider,
                providerModelId: resolved.providerModelId
            )
        }
        return nil
    }

    /// Brings the process-wide engine back to the selected conversation's model
    /// after a turn ends. A queued or interrupted send can switch the engine to a
    /// background conversation's model (see `ensureModelLoaded`), and nothing
    /// restores the visible one because `selectedSessionId` never changed, so the
    /// next ordinary send would otherwise run on the wrong model. A no-op when
    /// the engine already matches the selection.
    private func reconcileEngineWithSelection() {
        guard let selectionId = selectedSessionId ?? sessions.first?.id,
              let session = sessions.first(where: { $0.id == selectionId }),
              let targetPath = session.selectedModelPath, !targetPath.isEmpty,
              activeLoadedModelPath != targetPath else { return }
        // The same net the selection observer carries, for the same reason: the
        // engine is holding this chat's model BECAUSE this chat's turn is running
        // on it, and reconciling would reach `switchModel`, whose first act is to
        // stop that turn. Reachable from `endTurn` and the generating-flag
        // observer, so a turn ending anywhere could otherwise stop a live one.
        guard !turns.engineSessionIds.contains(selectionId) else { return }
        // A cloud selection has no model of its own for the engine to hold, so
        // there is nothing to reconcile: the engine belongs to whichever LOCAL
        // conversation last used it. Reconciling anyway called `switchModel`,
        // which for a cloud entry means releasing the resident weights — so a
        // background local turn ending while the operator was reading a cloud
        // chat dropped the weights and made the next local send reload them, for
        // a model no visible turn was going to use.
        //
        // The on-device model is not the case this guard is for: `activateCloudModel`
        // and the cloud sentinels are what it keeps away from, and an on-device
        // selection does not reach `switchModel` from here anyway. It reads the
        // same `.mustSettleEngine` answer only because the rule has two cases,
        // not three — so do not read this line as a claim that the on-device
        // model is excluded from reconciliation.
        guard sessionSettlesEngine(selectionId) else { return }
        if CloudModelAddress.selectionIsUnresolved(
            modelId: session.selectedModelId,
            modelPath: targetPath
        ) { return }
        if let model = resolvedDiscoveredModel(forPath: targetPath, session: session) {
            switchModel(to: model, sessionId: selectionId)
        } else {
            loadAndBridgeToMetal(filePath: targetPath)
            activeLoadedModelPath = targetPath
            let preferredProfile = ModelProfileManager.shared.getActiveProfile(for: targetPath)
            applyProfile(preferredProfile, for: targetPath)
        }
    }

    // MARK: - Apple Foundation Model (System On-Device) Backend

    /// True when the active chat backend is Apple's system on-device Foundation
    /// Model rather than a locally loaded weights engine. `installedModelPath`
    /// carries the sentinel path while it is active; no Rust engine, tokenizer,
    /// Metal buffers, or KV cache exist in that state.
    var isAppleFoundationModelActive: Bool {
        installedModelPath == AppleFoundationModelService.modelPath
    }

    /// Whether a conversation is (or would default to) the Apple Foundation
    /// Model. Like the weights path, a session without explicit model fields
    /// runs against whatever backend is currently active.
    private func sessionUsesAppleFoundationModel(_ session: ChatSession) -> Bool {
        Self.sessionUsesAppleFoundationModel(
            session, installedModelPath: installedModelPath
        )
    }

    nonisolated static func sessionUsesAppleFoundationModel(
        _ session: ChatSession,
        installedModelPath: String?
    ) -> Bool {
        if session.selectedModelId == AppleFoundationModelService.modelId { return true }
        if let path = session.selectedModelPath, !path.isEmpty {
            return path == AppleFoundationModelService.modelPath
        }
        return installedModelPath == AppleFoundationModelService.modelPath
    }

    /// Installs the system on-device model as the active backend. Nothing loads
    /// from disk: any resident weights engine is released so the working-set
    /// budget is not held by a backend that no longer needs it. Callers must go
    /// through `coordinateAppleFoundationModelActivation` so an in-flight
    /// weights load cannot install over this activation afterward, and its
    /// unguarded side effects cannot repopulate what this releases.
    private func activateAppleFoundationModel(_ model: DiscoveredModel, sessionId targetSessionId: UUID?) {
        // HOLD the generation slot for the swap, exactly as the weights load
        // path does. `awaitGenerationTeardown()` covers the turn that WAS
        // running; the release below still replaces the shard buffers and
        // retires the DeepSeek runtime, and a turn that starts in the hop
        // between that wait and this call — a background run's 100 ms poller is
        // enough — would compute on mappings that no longer exist. Refusing on
        // a nil claim is the same answer the load gives: the operator can
        // retry once the run finishes.
        guard let swapClaim = CompletionEngine.shared.reserveTurnSlot() else {
            let message = "⚠️ Engine busy: a turn or subagent run is using it. Select \(model.displayName) again once it finishes."
            metalStatus = message
            showStatus(message, kind: .warning)
            return
        }
        defer { swapClaim.release() }
        cancelLocalContextPreflights()
        PrefixCacheManager.shared.invalidate()
        ExpertIOThreadPool.shared.closeAllLayerFDs()
        WorkingSetManager.shared.releaseShardMappings()
        CompletionEngine.shared.configure(summary: nil, modelConfig: nil, tokenizer: nil, shardBuffers: [:], activeLoadedModelPath: nil)
        AgentHarness.shared.syncViewImageAvailability()
        BackbonePinPool.shared.release()
        engine = nil
        tokenizer = nil
        summary = nil
        modelConfig = nil
        shardBuffers = [:]
        isLoadingModel = false
        installedModelPath = AppleFoundationModelService.modelPath
        activeLoadedModelPath = AppleFoundationModelService.modelPath
        localModelManager.setLastUsedModel(id: model.id)
        assignSelectedModel(model, toSession: targetSessionId)
        let preferredProfile = ModelProfileManager.shared.getActiveProfile(for: model.id)
        applyProfile(preferredProfile, for: model.id)
        let availability = AppleFoundationModelService.checkAvailability()
        if availability.isReady {
            metalStatus = "✅ Apple Foundation Model ready (on-device)."
            showStatus("🍎 Apple Foundation Model active.")
        } else {
            metalStatus = "⚠️ Apple Foundation Model: \(availability.statusText)"
            showStatus(metalStatus)
        }
        // Warm the on-device model so the first turn does not pay spin-up latency.
        AppleFoundationModelService.prewarm()
        // The sentinel is installed by now, so this resolves every conversation
        // that will actually run on the system model.
        retirePlanModeUnsupportedByActiveBackend()
    }

    /// Serializes AFM activation against any in-flight weights load, mirroring
    /// the `modelLoadToken` protocol two weights loads follow. Bumping the token
    /// makes a stale load skip its guarded installs instead of installing its
    /// engine/path over the sentinel afterwards, and draining that load task
    /// fully before mutating keeps its unguarded side effects (ExpertIO pool
    /// setup, working-set initialization and pre-faulting) from repopulating
    /// resources after this activation released them. Generation teardown is
    /// awaited for the same reason the weights load awaits it: direct callers
    /// reach here without `switchModel`'s stop-and-wait, and releasing the shared
    /// engine, FDs, and shard mappings would fault a generation still running.
    /// The token is also rechecked after each suspension: a newer request made
    /// while this one waits has already recorded its own session, profile, and
    /// last-used choices at request time, so a superseded activation must stand
    /// down rather than flip them back to the system model. The returned task
    /// tracks readiness, just like `loadAndBridgeToMetal`'s.
    @discardableResult
    private func coordinateAppleFoundationModelActivation(of model: DiscoveredModel, sessionId targetSessionId: UUID?) -> Task<Void, Never> {
        modelLoadToken &+= 1
        let token = modelLoadToken
        let previousLoad = modelLoadTask
        let activationTask = Task { @MainActor in
            await previousLoad?.value
            guard self.modelLoadToken == token else { return }
            await self.awaitGenerationTeardown()
            guard self.modelLoadToken == token else { return }
            self.activateAppleFoundationModel(model, sessionId: targetSessionId)
        }
        modelLoadTask = activationTask
        return activationTask
    }

    // MARK: - Connected Cloud Provider Backend

    /// True when the active chat backend is a remote cloud provider rather
    /// than local weights or the system on-device model. `installedModelPath`
    /// carries the provider's `cloud://` sentinel while it is active; no Rust
    /// engine, tokenizer, Metal buffers, or KV cache exist in that state.
    var isCloudModelActive: Bool {
        CloudModelAddress.isCloudPath(installedModelPath)
    }

    /// Resolves a conversation's backend to a cloud provider when it runs on
    /// one. Like the weights and system-model paths, a session without
    /// explicit model fields runs against whatever backend is active.
    private func cloudModelResolution(for session: ChatSession) -> (provider: CloudProvider, providerModelId: String)? {
        // A persisted cloud sentinel that no longer resolves (unknown provider,
        // corrupted defaults) must NOT fall through to the installed backend:
        // that would silently run the turn on a different model than the
        // conversation names. `unresolvedCloudSelection` turns this into a
        // refusal on the send path.
        //
        // An explicit cloud path wins first: sessions persist both fields, and
        // path is the field the engine keyed on when the entry was installed.
        if let path = session.selectedModelPath, CloudModelAddress.isCloudPath(path) {
            return CloudModelAddress.parsePath(path)
        }
        if let id = session.selectedModelId, !id.isEmpty {
            if let resolved = CloudModelAddress.parseModelId(id) { return resolved }
            if CloudModelAddress.isCloudModelId(id) { return nil }
            // A local registry id pins this conversation to local weights even
            // when another backend is installed globally.
            return nil
        }
        if let path = session.selectedModelPath, !path.isEmpty {
            // Any remaining explicit path is a local snapshot.
            return nil
        }
        guard let installedModelPath else { return nil }
        return CloudModelAddress.parsePath(installedModelPath)
    }

    /// True when a conversation's persisted model fields claim a cloud provider
    /// but can no longer be resolved. The send path refuses this instead of
    /// running the turn on whatever weights happen to be installed.
    private func unresolvedCloudSelection(for session: ChatSession) -> Bool {
        CloudModelAddress.selectionIsUnresolved(
            modelId: session.selectedModelId,
            modelPath: session.selectedModelPath
        )
    }

    /// The backend a NEW conversation starts on: the one the app is actually
    /// using, whichever kind it is.
    ///
    /// A new chat is a fresh conversation on the SAME backend, never a request
    /// to change models. It used to be seeded from `getDefaultOrFirstModel()`
    /// -- the operator's configured default model, which OUTRANKS the
    /// last-used one -- and then switched to whatever that returned, so opening
    /// a conversation while a cloud model was installed silently moved the app
    /// back to the default LOCAL checkpoint: the new chat ran on local weights,
    /// its composer had no cloud model and no Reasoning menu, and the local
    /// Thinking menu answered for a backend the operator had not chosen. That is
    /// the "reasoning control disappeared after opening a new conversation"
    /// report, and the answer is that a preference about a FRESH launch must not
    /// interrupt a running session.
    ///
    /// Pure and taking its inputs as arguments, so the rule is pinned without a
    /// window: `installedPath` is the backend actually installed (the `cloud://`
    /// sentinel included), and `fallback` is what a launch with nothing
    /// installed would load.
    static func newConversationModel(
        installedPath: String?,
        activeName: String?,
        discoveredModels: [DiscoveredModel],
        fallback: DiscoveredModel?
    ) -> (id: String?, name: String?, path: String?) {
        if let path = installedPath, !path.isEmpty {
            if let model = discoveredModels.first(where: { $0.snapshotPath == path }) {
                return (model.id, model.displayName, model.snapshotPath)
            }
            // An installed backend with no registry row (a cloud sentinel whose
            // registration was removed, a hand-edited path): keep its ADDRESS so
            // the conversation still names the backend it runs on, and the name
            // the window is already showing for it.
            return (nil, activeName, path)
        }
        return (fallback?.id, fallback?.displayName, fallback?.snapshotPath)
    }

    /// Runs when the visible conversation changes, from the sidebar, a keyboard
    /// shortcut, or a notification tap. Kept out of `body` so the window's view
    /// expression stays small enough for the type checker.
    private func sessionSelectionChanged(to newId: UUID?) {
        // The session that was protected from pruning may have just changed,
        // so re-run retention before switching models. It also refreshes the
        // draft store's idea of which conversation is visible.
        applyChatRetention()
        guard let newId = newId, let session = sessions.first(where: { $0.id == newId }) else { return }
        // Selecting a conversation whose turns go to a provider must not
        // move the engine, for the same reason and with the same
        // consequence as the send path: `switchModel` -> `completeModelSwitch`
        // -> `coordinateCloudModelActivation` releases the resident weights
        // and unmaps their mappings, which would kill a LOCAL turn still
        // streaming in the chat the operator just clicked away from.
        //
        // This is the pre-existing behaviour slice 4 left open (see the plan's
        // "Still open, knowingly"), and it is the one that made "run a local
        // model and a cloud model at once" unreachable: the operator selects
        // the cloud chat to start its turn, and that selection alone stops the
        // local one.
        //
        // What it still costs, stated where the feature's scope is decided:
        // TWO LOCAL conversations cannot stream at once. Selecting the second
        // one runs the comparison below, and a different `selectedModelPath`
        // reaches `switchModel` -> `stopEngineTurn`, which stops the first
        // chat's turn. So the concurrency this branch ships is local + cloud
        // (and cloud + cloud), not local + local. Lifting it means the engine
        // holding two models' mappings at once, which is a memory question
        // rather than a bookkeeping one — the store already keys turns per
        // conversation and would allow it.
        //
        // Leaving the engine alone is also the honest answer for what the
        // engine should be holding: a cloud conversation's model fields
        // ADDRESS the provider, so there is no local model of its own to
        // install, and the engine keeps serving whichever local conversation
        // last used it until that conversation's own send says otherwise.
        //
        // What selection still owes is the engine-free half, the same one
        // the send path settles: this chat's saved sampling profile and its
        // reasoning ladder. Dropping them here would leave the composer's
        // sliders and Reasoning menu showing the PREVIOUS model's values
        // until the first send corrected them.
        guard sessionSettlesEngine(newId) else {
            prepareCloudTurnWithoutEngine(for: session)
            return
        }
        // Selecting BACK into the conversation that is currently streaming
        // must not switch a model it is already using. `switchModel`'s first
        // act is `stopEngineTurn()`, so "make sure the engine holds this
        // chat's model" is the wrong request when the engine holds it
        // PRECISELY BECAUSE this chat's turn is running on it.
        //
        // The paths normally agree here, and after the activation fix above
        // they agree in the case that exposed this. This guard is the
        // independent safety net for the rest: a chat whose stored path
        // differs in any way the comparison below can see — a persisted path
        // that was normalized differently, a registry re-scan that re-created
        // the entry, a hand-edited snapshot path — would otherwise take the
        // reload path and kill a turn that is streaming perfectly well.
        let engineIsRunningThisChat = turns.engineSessionIds.contains(newId)
        if let targetPath = session.selectedModelPath,
           !targetPath.isEmpty,
           activeLoadedModelPath != targetPath,
           !engineIsRunningThisChat {
            let byPath = localModelManager.getModel(byId: targetPath)
            let byId = byPath ?? localModelManager.getModel(byId: session.selectedModelId ?? "")
            if let model = byId {
                switchModel(to: model)
            } else {
                loadAndBridgeToMetal(filePath: targetPath)
                activeLoadedModelPath = targetPath
                let preferredProfile = ModelProfileManager.shared.getActiveProfile(for: targetPath)
                applyProfile(preferredProfile, for: targetPath)
            }
        } else {
            // The engine already holds this chat's model (or the chat has
            // no stored path yet), so nothing is switched and NOTHING
            // restored the window's sampling profile. A cloud chat selected
            // in between applied ITS profile to these @State values, and
            // because slice 5a stopped the engine moving on a cloud
            // selection, the comparison above no longer sees a difference on
            // the way back — so the local turn sampled with the cloud
            // model's temperature, penalties and system prompt until a real
            // switch. Applying the conversation's own profile here is the
            // return half of the cloud activation's.
            applyLocalConversationProfile(for: session)
        }
    }

    /// Creates a new conversation at the top of the sidebar and selects it.
    ///
    /// The backend this window is on is inherited rather than re-chosen: see
    /// `newConversationModel`. Nothing is switched here, so opening a
    /// conversation cannot move the app off the model it was already using.
    ///
    /// `focusingComposer` is for the ⌘N command, which puts the operator in the
    /// new chat's input box. The sidebar's New Chat button leaves focus alone.
    private func createNewChat(focusingComposer: Bool = false) {
        let selection = Self.newConversationModel(
            installedPath: installedModelPath,
            activeName: activeModelDisplayName,
            discoveredModels: localModelManager.discoveredModels,
            fallback: localModelManager.getDefaultOrFirstModel()
        )
        let newSession = ChatSession(
            title: "New Chat",
            selectedModelId: selection.id,
            selectedModelName: selection.name,
            selectedModelPath: selection.path,
            // Snapshot the system default: a new chat inherits
            // it, and a later Settings change must not move a
            // chat the operator is already working in.
            workingDirectory: agentWorkingDirectory
        )
        sessions.insert(newSession, at: 0)
        selectedSessionId = newSession.id
        applyChatRetention()
        if focusingComposer {
            // The composer's text view is the same instance across conversations
            // (only its draft changes), so focus can move right away.
            keyboard.focusComposer()
        }
    }

    /// Moves the sidebar selection `delta` rows in sidebar order (index 0 is the
    /// top row), wrapping at the ends. The chat-above / chat-below shortcut.
    private func selectSession(offsetBy delta: Int) {
        guard let index = ChatKeyboardPolicy.neighborIndex(
            current: sessions.firstIndex(where: { $0.id == visibleSessionId }),
            delta: delta,
            count: sessions.count
        ) else { return }
        selectedSessionId = sessions[index].id
    }

    /// Installs a cloud provider model as the active backend. Nothing loads
    /// from disk, so any resident weights engine is released exactly like the
    /// system-model activation releases it: the working-set budget must not
    /// stay held by a backend that will never touch it.
    private func activateCloudModel(_ model: DiscoveredModel, sessionId targetSessionId: UUID?) {
        guard let resolved = model.cloudResolution else {
            // Never leave the previous backend installed behind a selection
            // that claims a cloud model: say why nothing happened.
            let message = "⚠️ Could not resolve \(model.displayName) to a cloud provider — reselect the model in the model picker."
            metalStatus = message
            showStatus(message, kind: .warning)
            return
        }
        // Releasing the resident engine is a swap of shared state, and "the slot
        // is free" read a moment earlier is not the same as holding it — so the
        // claim is still required. But it is now OPTIONAL in effect: a live turn
        // holding the slot must not make a cloud selection impossible, because
        // pointing a conversation at a provider is not a request to abandon
        // another chat's turn.
        //
        // So the release below runs only when the claim succeeds. When it does
        // not, the resident weights are left alone — which costs nothing this
        // activation needs: a cloud turn sends bytes to a provider and reads no
        // mapping, no KV buffer and no shard. The weights stay resident until the
        // turn that owns them finishes, at which point whichever conversation
        // asks for them next finds them already there.
        //
        // Before this, the claim's failure was reported as "Engine busy: a turn
        // or subagent run is using it" and the selection silently did not take —
        // the operator was told to try again after a prefill they could see no
        // reason to wait for.
        let swapClaim = CompletionEngine.shared.reserveTurnSlot()
        defer { swapClaim?.release() }
        // One answer, read twice below: whether this activation owns the engine
        // right now. `isHeld` and not "the claim is non-nil", because a claim can
        // be handed back between reserving and reading, and the two callers must
        // not disagree about whether the release happened.
        let claimedEngine = swapClaim?.isHeld == true
        if claimedEngine {
            cancelLocalContextPreflights()
            PrefixCacheManager.shared.invalidate()
            ExpertIOThreadPool.shared.closeAllLayerFDs()
            WorkingSetManager.shared.releaseShardMappings()
            CompletionEngine.shared.configure(summary: nil, modelConfig: nil, tokenizer: nil, shardBuffers: [:], activeLoadedModelPath: nil)
            AgentHarness.shared.syncViewImageAvailability()
            BackbonePinPool.shared.release()
            engine = nil
            tokenizer = nil
            summary = nil
            modelConfig = nil
            shardBuffers = [:]
        }
        isLoadingModel = false
        // `installedModelPath` is a claim about what the ENGINE holds, and this
        // activation installs a sentinel rather than an engine — so it may only
        // make that claim when it actually released the resident engine.
        //
        // Writing it unconditionally was the second half of the switch bug. A
        // cloud model selected while a local turn streams cannot claim the slot
        // (the turn holds it), so the engine keeps serving those weights — but
        // the path said `cloud://…` anyway. The app was then lying about its own
        // state, and the lie surfaced on the NEXT selection: going back to the
        // local chat compared its path against the sentinel, saw a mismatch, and
        // took the weights-reload path — which stops the very turn that was
        // still streaming perfectly well.
        //
        // With the claim, the engine really is empty and the sentinel is the
        // truth. Without it, the weights are still installed and stay named.
        if claimedEngine {
            installedModelPath = model.snapshotPath
            activeLoadedModelPath = model.snapshotPath
        }
        localModelManager.setLastUsedModel(id: model.id)
        assignSelectedModel(model, toSession: targetSessionId)
        let preferredProfile = ModelProfileManager.shared.getActiveProfile(for: model.id)
        applyProfile(preferredProfile, for: model.id)
        if CloudSecretStore.shared.hasCurrentCredential(providerId: resolved.provider.id) {
            metalStatus = "☁️ \(resolved.provider.displayName) ready — \(model.displayName)."
            showStatus("☁️ \(resolved.provider.displayName) active.")
        } else if CloudSecretStore.shared.exists(providerId: resolved.provider.id) {
            let message = "⚠️ \(resolved.provider.displayName): the API key is still in the older keychain. Import it in Settings ▸ Cloud Providers."
            metalStatus = message
            showStatus(message, kind: .warning)
        } else {
            let message = "⚠️ \(resolved.provider.displayName): no API key stored — add one in Settings ▸ Cloud Providers."
            metalStatus = message
            showStatus(message, kind: .warning)
        }
        // A plan conversation needs a tool-calling model, and this backend may
        // not have one. The cloud sentinel is installed by now, so conversations
        // without an explicit model resolve to it.
        retirePlanModeUnsupportedByActiveBackend()
        startReasoningDiscovery(
            provider: resolved.provider,
            providerModelId: resolved.providerModelId
        )
    }

    /// Asks the provider, once per model per process, which reasoning levels it
    /// accepts, so the composer's menu can appear without a Settings trip.
    ///
    /// Two sources, cheapest and most authoritative first. The provider's own
    /// `/models` catalog is a GET -- unbilled -- and it answers for every model
    /// at once, which is the only way a gateway that PUBLISHES its ladder
    /// (Synthetic, OpenCode Zen) can be read: a probe learns solely from a
    /// refusal, so a provider that accepts the sentinel value teaches it
    /// nothing. The probe is the fallback for a catalog that is silent about
    /// this model. A failure of either just leaves the menu on Default. It runs
    /// detached from the activation because a send awaits that task and must
    /// not wait for discovery.
    ///
    /// The FALLBACK TABLE does not short-circuit either: a shipped assumption is
    /// not a discovery, so a table row is refreshed from the catalog and
    /// confirmed by the probe exactly like an unknown model. A CATALOG ladder is
    /// re-read for the same reason the table is: it is the provider's claim
    /// about today, not a fact about this build, and a provider that renames or
    /// widens its levels must show up without a Settings trip. A recorded
    /// refusal and an operator override are answers and are left alone.
    ///
    /// "Once per process" applies to a pass that got an ANSWER. One that was
    /// turned away (no credential yet, credentials, quota, transport) learns
    /// nothing and gives its claim back, so adding the missing key and
    /// re-selecting the model asks again instead of serving Default until
    /// relaunch.
    private func startReasoningDiscovery(provider: CloudProvider, providerModelId: String) {
        guard Self.reasoningDiscoveryMayRefresh(
            CloudReasoningPolicy.resolveChoices(modelId: providerModelId, provider: provider)
        ) else { return }
        // Attributes-only, so it cannot prompt; reading the key itself is left
        // to the send path unless one is already accessible.
        //
        // Checked BEFORE the dedup key below, because that key is what stops
        // this process asking again: latching it for a model that was never
        // asked (no key stored yet, or a key still in the older keychain) kept
        // the menu on Default for the rest of the session, even after the key
        // was added in Settings -- `saveKey` does not start discovery, and
        // re-selecting the model is the only other path here.
        guard CloudSecretStore.shared.hasCurrentCredential(providerId: provider.id),
              let client = CloudChatClient.makeStored(provider: provider) else { return }
        // Keyed by ENDPOINT as well as provider and model: re-pointing a
        // provider clears its durable stores (and the window can clear them by
        // hand), so a key that survived that change would suppress the
        // rediscovery the cleared store was asking for.
        let key = "\(provider.chatCompletionsURL.absoluteString)|\(provider.id)|\(providerModelId)"
        guard reasoningProbedModelKeys.insert(key).inserted else { return }
        Task { @MainActor in
            // Merged into the existing store rather than replacing it: this
            // pass knows what the catalog published, not what a probe or an
            // earlier sync already learned about other models. The merge itself
            // reads the store under the policy's lock, so a refusal the send
            // path records while this task awaits cannot be dropped by the
            // write.
            if case .success(let catalog) = await client.fetchModelCatalog() {
                let published = CloudReasoningCatalog.ladders(from: catalog)
                // A model the provider STILL LISTS but no longer publishes a
                // ladder for has had its published answer withdrawn: a refresh
                // that could only add or overwrite served that stale menu
                // forever. Only a CATALOG-sourced entry is withdrawn; a probe's
                // answer and the operator's override are not the catalog's to
                // retract.
                let listed = Set(catalog.map(\.id))
                let silent = listed.subtracting(published.keys)
                if CloudReasoningPolicy.mergeCatalogObservations(
                    published,
                    withdrawingFor: silent,
                    forProviderId: provider.id
                ) {
                    reasoningSignal.bump()
                }
            }
            // Re-resolved, not read from the loop above: a refusal for this
            // model outranks a catalog ladder, and only a ladder the endpoint
            // itself named should clear that refusal. The rule is the PROBE's,
            // not the catalog read's: a model the catalog just answered for has
            // nothing left to learn from a refusal, and probing it anyway cost
            // one deliberately-refused request per model per process and then
            // REPLACED the provider's published ladder (or a working menu, when
            // the probe was refused) with a poorer answer.
            guard Self.reasoningDiscoveryMayProbe(
                CloudReasoningPolicy.resolveChoices(modelId: providerModelId, provider: provider)
            ) else { return }
            let outcome = await client.probeReasoningLadder(model: providerModelId)
            switch outcome {
            case .ladder, .refused, .accepted:
                // One shared application of the outcome: Test & Sync runs the
                // same code, so the two paths cannot disagree about what an
                // answer means (a ladder is merged and clears a refusal, a
                // refusal is recorded, an acceptance clears one).
                if CloudReasoningPolicy.applyProbeOutcome(
                    outcome,
                    model: providerModelId,
                    providerId: provider.id,
                    endpoint: provider.chatCompletionsURL.absoluteString
                ) {
                    reasoningSignal.bump()
                }
            case .noLadder:
                // Asked and answered, with nothing to learn: re-asking on
                // every activation would spend the same request again.
                break
            case .stopProbing:
                // Credentials, quota or transport: the pass learned nothing, so
                // releasing the latch lets a later activation try instead of
                // serving Default for the rest of the session.
                reasoningProbedModelKeys.remove(key)
            }
        }
    }

    /// Whether the discovery pass's catalog GET has anything left to re-read.
    ///
    /// Only the GET: `reasoningDiscoveryMayProbe` below decides the probe, and
    /// it is narrower, because the GET is unbilled and the probe is not.
    ///
    /// `.unknown` does, and so does a ladder the provider's catalog supplied or
    /// a FALLBACK-TABLE one: the table is an assumption this build ships and the
    /// catalog is the provider's claim about TODAY, while `/models` is an
    /// unbilled GET that answers both, so gating on "resolve is nil" meant a
    /// gateway that publishes its ladder was never re-read for those models --
    /// the assumption was only ever confirmed by a manual Test & Sync, and a
    /// catalog ladder recorded by an older build (or before the provider widened
    /// its levels) was served for as long as the store lived. An operator
    /// override is a model fact, a PROBE ladder is the endpoint's own answer,
    /// and a refusal is an answer too, so those are final.
    nonisolated static func reasoningDiscoveryMayRefresh(_ choices: CloudReasoningChoices) -> Bool {
        switch choices {
        case .unknown: return true
        case .ladder(let ladder): return ladder.source == .table || ladder.source == .catalog
        case .noControl: return false
        }
    }

    /// Whether a PROBE is worth spending once the catalog has answered.
    ///
    /// Deliberately narrower than `reasoningDiscoveryMayRefresh`: that one
    /// decides whether the unbilled `/models` GET is worth re-running, and a
    /// catalog ladder is exactly what it must re-read. The probe is a different
    /// question and a paid-for answer in the wrong hands, so it is spent only
    /// while nothing but an ASSUMPTION is known -- `.unknown`, or a ladder this
    /// build ships in its fallback table. A catalog or probed ladder is the
    /// provider's own answer, and a recorded refusal is one too; overwriting
    /// either with a refusal learned from one sentinel request both discarded
    /// the provider's published levels and, in the refusal case, hid a menu
    /// that worked.
    ///
    /// `CloudReasoningPolicy.probeCandidates` is the same rule for Test & Sync,
    /// which has never re-probed a model an earlier pass answered for.
    nonisolated static func reasoningDiscoveryMayProbe(_ choices: CloudReasoningChoices) -> Bool {
        switch choices {
        case .unknown: return true
        case .ladder(let ladder): return ladder.source == .table
        case .noControl: return false
        }
    }

    /// Serializes cloud activation against in-flight weights loads and
    /// generations, mirroring `coordinateAppleFoundationModelActivation`: the
    /// token makes a stale load skip its guarded installs, and draining the
    /// previous load plus the generation teardown before releasing the engine
    /// keeps unguarded side effects (expert pool setup, shard mappings) from
    /// repopulating resources after this activation released them.
    @discardableResult
    private func coordinateCloudModelActivation(of model: DiscoveredModel, sessionId targetSessionId: UUID?) -> Task<Void, Never> {
        modelLoadToken &+= 1
        let token = modelLoadToken
        let previousLoad = modelLoadTask
        let activationTask = Task { @MainActor in
            await previousLoad?.value
            guard self.modelLoadToken == token else { return }
            // NO `awaitGenerationTeardown()` here, deliberately.
            //
            // That helper's first act is `stopEngineTurn()`, and a cloud
            // activation has no business stopping an engine turn: it installs a
            // sentinel and samples remotely. Awaiting it was the second half of
            // the bug where picking a cloud model in one chat killed a local
            // prefill in another (the first half was `switchModel`'s own stop).
            //
            // What the teardown was FOR — not unmapping buffers a live task is
            // computing on — is handled inside `activateCloudModel` now: it
            // releases the resident engine only when it can claim the slot, and
            // a live turn holds the slot precisely so nothing can.
            guard self.modelLoadToken == token else { return }
            self.activateCloudModel(model, sessionId: targetSessionId)
        }
        modelLoadTask = activationTask
        return activationTask
    }

    // MARK: - Chat Session Persistence & Retention

    /// `nil` means "never auto-delete".
    private var chatRetentionLimitOrNil: Int? {
        chatAutoDeleteEnabled ? max(1, chatRetentionLimit) : nil
    }

    private func loadPersistedSessionsIfNeeded() async {
        guard !hasLoadedPersistedSessions, !isLoadingPersistedSessions else { return }
        isLoadingPersistedSessions = true
        // Identify the launch placeholder before merging even if `onAppear` has not
        // run yet, so a user-created empty chat is not mistaken for it.
        if launchPlaceholderId == nil, sessions.count == 1, sessions[0].messages.isEmpty {
            launchPlaceholderId = sessions[0].id
        }

        guard let loaded = await ChatSessionStore.shared.loadSessionsAsync() else {
            // The store could not read its history, so an empty result here
            // cannot be told apart from a failed read. Leave the persistence load
            // incomplete (and thus retryable) instead of replacing the visible
            // conversations with nothing, but mark the initial attempt as done so
            // the user can still chat; the store's own availability banner tells
            // them persistence is down.
            hasAttemptedInitialLoad = true
            isLoadingPersistedSessions = false
            return
        }

        if loaded.isEmpty {
            // Nothing on disk yet: the in-memory session becomes the starting
            // point rather than being discarded.
            hasAttemptedInitialLoad = true
            hasLoadedPersistedSessions = true
            isLoadingPersistedSessions = false
            ChatSessionStore.shared.saveAll(sessions)
            applyChatRetention()
            return
        }

        // Preserve every in-memory conversation the user actually used while the
        // load was pending or after a failed attempt, so a retry that finally
        // succeeds does not discard their work. A conversation already in memory
        // is at least as fresh as the disk copy: if the user kept chatting while
        // this load decoded, a debounced save may have written an older snapshot
        // to disk. So keep the live value on overlap and append only history that
        // memory does not already have. The untouched launch placeholder is
        // dropped by identity rather than by being empty, so a New Chat created
        // before the load finished survives even with no messages. A rename marks
        // the placeholder as used, so its new title is kept too.
        let memoryIds = Set(sessions.map(\.id))
        let diskOnly = loaded.filter { !memoryIds.contains($0.id) }
        let keptFromMemory = sessions.filter { session in
            // An untouched placeholder is dropped in favour of the loaded
            // history, but one carrying unsent composer input is kept: the
            // draft belongs to that conversation, and dropping the row would
            // silently throw the text away.
            if session.id == launchPlaceholderId,
               session.isUnusedPlaceholder,
               composerDrafts.draft(for: session.id).isEmpty { return false }
            return true
        }

        sessions = keptFromMemory + diskOnly
        composerDrafts.reconcile(liveSessionIds: Set(sessions.map(\.id)))
        // Preserve the user's current selection across a retry: they may have
        // used and selected an in-memory chat while the first load failed or was
        // pending, and jumping to `sessions.first` would yank them out of it.
        // Only fall back when their selection is no longer present.
        let selectionSurvived = selectedSessionId.map { selected in
            sessions.contains { $0.id == selected }
        } ?? false
        if !selectionSurvived {
            selectedSessionId = sessions.first?.id
        }

        hasAttemptedInitialLoad = true
        hasLoadedPersistedSessions = true
        isLoadingPersistedSessions = false

        // Conversations kept from memory were never written; persist now.
        if !keptFromMemory.isEmpty {
            ChatSessionStore.shared.saveAll(sessions)
        }
        applyChatRetention()
    }

    /// Drops conversations beyond the retention window and deletes their files.
    /// The active conversation and any session with a generation in flight are
    /// always preserved.
    private func applyChatRetention() {
        let plan = ChatSessionStore.retentionPlan(
            sessions: sessions,
            limit: chatRetentionLimitOrNil,
            protectedIds: chatRetentionProtectedIds
        )
        if !plan.removed.isEmpty {
            let removedIds = plan.removed.map(\.id)
            sessions = plan.kept
            if let selected = selectedSessionId, removedIds.contains(selected) {
                selectedSessionId = sessions.first?.id
            }
            ChatSessionStore.shared.delete(sessionIds: removedIds)
            ImageAttachmentStore.shared.delete(sessionIds: removedIds)
            // The conversation is gone, so its unsent draft goes with it (and
            // its staged image bytes are freed with it).
            composerDrafts.discard(removedIds)
            // A deleted conversation's subagent runs are its work; §10 keeps
            // them only as long as the conversation that spawned them exists.
            // They are stopped BEFORE the records go — the protected set
            // above should mean no run is still live here, but a run that
            // turned live between the plan and this loop must not become
            // invisible, unstoppable work whose terminal write the store's
            // tombstone then drops.
            for id in removedIds {
                // A live turn for this conversation would keep generating into
                // a session that no longer exists, holding the engine and its
                // subagents with no surface to stop it. The plan protects a
                // generating session, so this is the backstop for a turn that
                // went live between the plan and this loop.
                stopGenerationIfOwned(byDeletedSession: id)
                // A queued send for an evicted conversation must not relaunch
                // into it later; the retention sweep removed the session the
                // task would have run in.
                cancelDeferredRelaunches(sessionId: id)
                SubagentManager.shared.cancelSession(
                    sessionId: id,
                    reason: "The conversation was removed by chat retention.",
                    dropsRuns: true
                )
                AgentRunStore.shared.deleteSession(id)
            }
        }
        // Run the orphan pass on every retention sweep, not only when a
        // conversation was evicted: deleting a message or a queued prompt by hand
        // also orphans assets, and gating this on `plan.removed` let those bytes
        // survive indefinitely. The pass reads only the live refs, so an empty
        // plan still removes exactly what nothing references.
        ImageAttachmentStore.shared.prune(
            liveSessionIds: Set(sessions.map(\.id)),
            liveRelativePaths: Self.attachmentRelativePaths(in: sessions)
        )
        // The list this sweep just changed is what the composer resolves
        // through, so the draft store's idea of "visible" is refreshed here
        // rather than at each caller.
        composerDrafts.noteVisible(visibleSessionId)
    }

    /// Every asset path a live conversation still references, for the attachment
    /// store's orphan pass. Queued prompts count: their images are already on
    /// disk waiting for the turn that will send them.
    static func attachmentRelativePaths(in sessions: [ChatSession]) -> Set<String> {
        var paths: Set<String> = []
        for session in sessions {
            for message in session.messages {
                for ref in message.attachments ?? [] {
                    paths.insert(ref.relativePath)
                }
                // A picture a `view_image` call produced lives in the asset store
                // too, referenced from the tool record rather than the message.
                // Leaving it out of the live set made the orphan pass delete it,
                // and the next history rebuild then had a placeholder with no
                // image behind it.
                for call in message.toolCalls ?? [] {
                    for ref in call.attachments ?? [] {
                        paths.insert(ref.relativePath)
                    }
                }
            }
            for prompt in session.queuedPrompts {
                for ref in prompt.attachments ?? [] {
                    paths.insert(ref.relativePath)
                }
            }
        }
        return paths
    }

    /// Sessions retention must never evict: the one the user is viewing, the
    /// one actively generating (which may differ after switching chats mid-turn,
    /// since the generation loop still appends to its own session), and every
    /// session with a subagent run still working — evicting one of those deletes
    /// the run's record underneath a run that is still executing.
    private var chatRetentionProtectedIds: Set<UUID> {
        var ids: Set<UUID> = []
        // The resolver the composer uses too: a stale `selectedSessionId`
        // would protect a conversation that no longer exists while leaving the
        // actually visible one unprotected.
        if let visible = visibleSessionId {
            ids.insert(visible)
        }
        // Every conversation with a live turn, not just one: the store is the
        // authority on what is running, so a turn cannot be evicted out from
        // under itself. Several keys can exist — that is the point of slice 4 —
        // and a retention pass that protected only the visible or only one live
        // turn would delete a background conversation mid-stream.
        ids.formUnion(turns.liveSessionIds)
        ids.formUnion(retentionProtectionCounts.keys)
        ids.formUnion(SubagentManager.shared.liveRunSessionIds)
        // A conversation carrying unsent composer input is protected for the
        // same reason a launch placeholder with a draft is kept: retention is
        // disk hygiene, and pruning it would silently throw away text the user
        // typed but never sent. The protection is BOUNDED by the retention
        // window itself: pinning every key in `bySession` would mean a user who
        // typed one character in 30 chats never has a conversation auto-deleted
        // again for the life of the process, which is a bigger change to
        // retention than keeping a draft is worth. Drafts live only in memory,
        // so this protection ends with the process and retention resumes at the
        // next launch.
        if let limit = chatRetentionLimitOrNil {
            ids.formUnion(composerDrafts.retentionProtectedSessionIds(limit: limit))
        }
        return ids
    }

    /// Pins a session against retention until a matching `release` runs.
    private func retainRetentionProtection(_ id: UUID) {
        retentionProtectionCounts[id, default: 0] += 1
    }

    /// Drops one retention pin; the session becomes prunable again once its last
    /// holder releases.
    private func releaseRetentionProtection(_ id: UUID) {
        guard let count = retentionProtectionCounts[id] else { return }
        retentionProtectionCounts[id] = count > 1 ? count - 1 : nil
    }

    /// Coalesces the rapid session mutations that happen during streaming into a
    /// single disk write once the conversation settles.
    private func scheduleSessionPersist() {
        // Wait for the first load attempt so a save never races the load, but do
        // not require it to have succeeded: with persistence down the user can
        // still chat, and those conversations must still reach disk when it
        // recovers.
        guard hasAttemptedInitialLoad else { return }
        hasPendingSessionPersist = true
        // A burst of mutations shares ONE debounce rather than restarting it.
        // Streaming-mutated state arrives several times a second, so cancelling
        // and re-creating the task on every call both churned an allocation per
        // chunk and kept pushing the deadline out: a turn that mutated faster
        // than the interval never persisted at all until it settled.
        guard sessionPersistTask == nil else { return }
        sessionPersistTask = Task { @MainActor in
            try? await Task.sleep(nanoseconds: 800_000_000)
            // A cancelled task was replaced by `flushSessionPersist`, which
            // clears the field itself; it must not clear a newer task here.
            guard !Task.isCancelled else { return }
            self.hasPendingSessionPersist = false
            // Orphan cleanup is only safe once the load has populated
            // `managedIds`; before that it would delete not-yet-loaded files.
            ChatSessionStore.shared.saveAll(self.sessions, cleanOrphans: self.hasLoadedPersistedSessions)
            self.sessionPersistTask = nil
        }
    }

    /// Writes immediately, used when the app leaves the foreground or quits so
    /// an in-flight conversation is not lost. Always enqueues the current
    /// snapshot: the debounced save clears `hasPendingSessionPersist` before its
    /// I/O result is known, so gating on that flag here would skip the final save
    /// after a *failed* write and lose the latest turn. `saveAll` skips
    /// conversations whose bytes are already durable, so re-enqueuing is cheap.
    private func flushSessionPersist() {
        sessionPersistTask?.cancel()
        sessionPersistTask = nil
        hasPendingSessionPersist = false
        // Before the load has populated `managedIds`, skip orphan cleanup: it
        // would treat the not-yet-merged files on disk as deleted conversations
        // and remove them. Writing without cleanup is safe and is what preserves
        // conversations created while the load was still running (or failed).
        ChatSessionStore.shared.saveAll(sessions, cleanOrphans: hasLoadedPersistedSessions)
    }

    // MARK: - Transient Status

    /// Says something without moving anything. Refusals (a queued prompt that
    /// cannot be sent, a model that cannot see a staged image), failures, and
    /// turn outcomes all arrive here; before this they were written to state that
    /// nothing rendered, so a refused send looked like a dead button.
    ///
    /// Severity comes from the message's own leading glyph, so a writer cannot
    /// disagree with the tint, and every notice clears itself unless it describes
    /// unfinished work: a status line that outlives its event is worse than none.
    ///
    /// Returns the identity the notice was given, so work that reports progress
    /// in place can take down exactly its own pill when it finishes. A notice
    /// that replaced it keeps its own identity and is left alone.
    @discardableResult
    private func showStatus(
        _ text: String,
        kind: StatusNotice.Kind? = nil,
        sessionId: UUID? = nil,
        narration: Bool = false
    ) -> StatusNotice.Identity {
        let resolved = kind ?? StatusNoticePolicy.kind(for: text)
        assert(
            !StatusNoticePolicy.statesContradictorySeverity(text: text, kind: resolved),
            "\(text) leads with a glyph of another severity: drop the explicit kind, or the glyph"
        )
        // Progress narration is the conversation's business, and the conversation
        // says it on the row it belongs to. See
        // `StatusNoticePolicy.isTurnNarration`: the floating pill is ONE window-
        // scoped slot, so with two turns live it narrated one chat's work over
        // whichever chat the reader was in — and the row it was duplicating was
        // not even on screen at the time.
        //
        // `narration` is the explicit half of that rule. A phrase table has to
        // be taught every new line, and two producers (a cloud turn's end
        // figures and the agent run-end lines) had already drifted past it; a
        // writer that KNOWS its line is the turn's own footer says so here.
        // The identity decision itself lives in the policy so its rule is
        // testable without a window — see `StatusNoticePolicy.outcome`.
        statusSerial &+= 1
        let outcome = StatusNoticePolicy.outcome(
            text: text,
            kind: resolved,
            narration: narration,
            source: .window,
            current: statusNotice,
            nextSerial: statusSerial
        )
        guard case .rendered(let identity, let isRepeat) = outcome else {
            return outcome.identity
        }
        statusDismissTask?.cancel()
        statusDismissTask = nil
        statusNotice = StatusNotice(id: identity, kind: resolved, text: text)
        // Every notice states its scope: a work pill belongs to one conversation
        // and must not float over another, while the rest are about the app.
        statusNoticeSessionId = sessionId
        // An overlay is not reachable by tabbing, so announce it instead — once
        // per identity, because a repeat is the same sentence continued.
        if !isRepeat {
            AccessibilityNotification.Announcement(text).post()
        }
        guard resolved.autoDismisses else { return identity }
        statusDismissTask = Task {
            try? await Task.sleep(nanoseconds: StatusNoticePolicy.autoDismissNanoseconds)
            guard !Task.isCancelled, statusNotice?.id == identity else { return }
            withAnimation(.easeOut(duration: 0.15)) {
                statusNotice = nil
            }
            statusDismissTask = nil
        }
        return identity
    }

    private func clearStatus() {
        statusDismissTask?.cancel()
        statusDismissTask = nil
        statusNotice = nil
        statusNoticeSessionId = nil
    }

    /// Clears the notice only if it is still the one `id` names. Progress work can
    /// finish after another message has taken the pill — a late finisher must not
    /// retract somebody else's notice.
    private func clearStatus(ifIdentity id: StatusNotice.Identity) {
        guard statusNotice?.id == id else { return }
        clearStatus()
    }

    /// The window notice the visible chat column may draw. A pill about one
    /// conversation is withheld while another is on screen — the transcript's own
    /// progress row is keyed to the session for the same reason — while a notice
    /// about the app stays visible everywhere.
    /// Whether the composer may send. One named property instead of a
    /// three-way disjunction inline: the expression inside a large view
    /// builder is what pushed the type checker over its budget.
    private var isModelLoadedForComposer: Bool {
        // Asked of the CONVERSATION first, and slice 5 is what makes that
        // necessary rather than merely nicer. `installedModelPath` describes what
        // the ENGINE holds; it used to double as "which backend is selected",
        // because every send installed its own model. A cloud send no longer
        // does (see `engineInstallRequirement`), so the installed backend and the
        // selected conversation's backend now diverge by design — a cloud chat
        // stays sendable while the engine holds local weights for a turn
        // streaming in another chat, and a local chat stays sendable while the
        // engine holds a sentinel. Reading the installed backend first disabled
        // the send button for a chat whose provider was right there.
        let conversation = sessions.first(where: { $0.id == (selectedSessionId ?? sessions.first?.id) })
        if let conversation {
            if cloudModelResolution(for: conversation) != nil
                || sessionUsesAppleFoundationModel(conversation) {
                // Its own address is the whole requirement: nothing is loaded
                // for a remote turn, and an unresolved sentinel is refused by
                // `handleSendMessage` with a notice naming the repair.
                return true
            }
        }
        let weightsLoaded = tokenizer != nil && summary != nil
        return weightsLoaded || isAppleFoundationModelActive || isCloudModelActive
    }

    private var visibleStatusNotice: StatusNotice? {
        guard let statusNotice else { return nil }
        guard let statusNoticeSessionId else { return statusNotice }
        return statusNoticeSessionId == (selectedSessionId ?? sessions.first?.id) ? statusNotice : nil
    }

    /// A load failure is the one status line whose cause is long and whose effect
    /// outlives the six seconds the notice lives: "missing shard" or an allocation
    /// refusal is several lines in a three-line pill, and a chat that cannot send
    /// is a permanent state. The transcript row is the durable copy, the same way
    /// a provider's image downgrade is recorded there, so the reason stays
    /// readable after the pill has gone.
    private func recordLoadFailureInTranscript(_ reason: String) {
        let text = "❌ Engine load failed: \(reason)"
        guard let sid = selectedSessionId ?? sessions.first?.id,
              let idx = sessions.firstIndex(where: { $0.id == sid }) else { return }
        // Retrying the same load fails the same way; the row is a record, not a log.
        guard sessions[idx].messages.last?.content != text else { return }
        sessions[idx].messages.append(ChatMessage(role: .system, content: text))
    }

    /// Applies the composer's Working Directory choice to ONE conversation.
    ///
    /// `nil` restores inheritance of the system default, `""` clears it (no
    /// directory), and a path pins it. The system setting is NOT touched: it is
    /// the default new chats inherit, and a per-chat choice must not rewrite it.
    ///
    /// The directory is part of the agent system prompt (`# Workspace`), so a
    /// change invalidates this conversation's prefix pin — the same reason
    /// `setThinking` does. Without it the next turn would splice onto a prefix
    /// whose system block named the previous directory.
    ///
    /// Refused while a turn is live in this conversation: the prompt was built
    /// once for that turn and the tools would start resolving somewhere else
    /// mid-run. The composer pill is disabled for the same reason; this is the
    /// backstop for a `/` command or a programmatic caller.
    private func setWorkingDirectory(_ value: String?, sessionId: UUID) {
        guard let idx = sessions.firstIndex(where: { $0.id == sessionId }) else { return }
        guard turns.record(sessionId) == nil else {
            showStatus(
                "⏳ The working directory cannot change while a turn is running in this chat.",
                kind: .warning,
                sessionId: sessionId
            )
            return
        }
        let normalized: String? = value.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
        guard sessions[idx].workingDirectory != normalized else { return }
        sessions[idx].workingDirectory = normalized
        PrefixCacheManager.shared.invalidate(sessionId: sessionId)
    }

    /// Applies a family-named effort word (NemoChonk's `low`/`high`/`max`) to
    /// the conversation.
    ///
    /// Choosing a level is a thinking-ON action: the menu's level buttons sit
    /// beside "Thinking Off", and a level picked while thinking was off would
    /// otherwise render the floor (`low`) and look like it did nothing. The
    /// effort is part of the prompt, so a change drops the pin for this
    /// conversation the way `setThinking` does.
    private func setNemoChonkEffort(_ effort: String?) {
        let targetSessionId: UUID? = selectedSessionId ?? sessions.first?.id
        guard let targetSessionId,
              let idx = sessions.firstIndex(where: { $0.id == targetSessionId }) else { return }
        let changed = sessions[idx].nemoChonkEffort != effort
            || (effort != nil && sessions[idx].isThinkingEnabled != true)
        sessions[idx].nemoChonkEffort = effort
        if effort != nil { sessions[idx].isThinkingEnabled = true }
        if changed { PrefixCacheManager.shared.invalidate(sessionId: targetSessionId) }
    }

    /// Applies the composer's Thinking choice to the conversation and to the
    /// app-wide defaults.
    private func setThinking(enabled: Bool, effort: ThinkingEffort?) {
        let resolvedEffort: ThinkingEffort? = enabled ? effort : nil
        defaultThinkingEnabled = enabled
        if let effort {
            defaultThinkingEffort = effort.rawValue
        }
        let targetSessionId: UUID? = selectedSessionId ?? sessions.first?.id
        let targetIndex: Int? = targetSessionId.flatMap { id -> Int? in
            sessions.firstIndex(where: { $0.id == id })
        }
        if let sid = targetSessionId, let idx = targetIndex {
            let changed = sessions[idx].isThinkingEnabled != enabled
                || sessions[idx].thinkingEffort != resolvedEffort
            sessions[idx].isThinkingEnabled = enabled
            sessions[idx].thinkingEffort = resolvedEffort
            if changed {
                // The system line and the assistant prefix both change from
                // the next turn; drop the pin so the engine never splices into
                // a stale prefix.
                PrefixCacheManager.shared.invalidate(sessionId: sid)
            }
        }
    }

    /// Applies the composer's Agent Tools choice, resolving Plan Mode first.
    ///
    /// Plan mode is an agent mode, not a prompt preference: with tools off it
    /// has no directive, no read tools and no handoff, so the pill would claim
    /// a mode the turn never runs. Turning the tools off therefore leaves the
    /// mode with them, and a live turn refuses the change for the same reason
    /// it refuses a mode flip.
    private func setAgentTools(_ enabled: Bool) {
        let targetSessionId: UUID? = selectedSessionId ?? sessions.first?.id
        var isPlanMode = false
        if let targetSessionId {
            let targetIndex: Int? = sessions.firstIndex { $0.id == targetSessionId }
            if let targetIndex {
                let mode: AgentMode = sessions[targetIndex].agentMode ?? .code
                isPlanMode = mode == .plan
            }
        }
        if !enabled, let sid = targetSessionId, isPlanMode {
            guard !isModeChangeLocked(for: sid), applyPlanMode(false, sessionId: sid) else {
                showStatus("⏳ This chat's turn is still running — finish it before turning agent tools off.", kind: .warning)
                return
            }
            showStatus("⌨️ Tools off — Plan Mode needs the agent's tools, so this conversation is back in Code Mode.", kind: .warning)
        }
        defaultAgentToolsEnabled = enabled
        if let sid = selectedSessionId ?? sessions.first?.id,
           let idx = sessions.firstIndex(where: { $0.id == sid }) {
            sessions[idx].isAgentToolsEnabled = enabled
        }
    }

    var body: some View {
        let levelCapable = activeModelSupportsThinkingLevels
        let content = ZStack {
            NavigationSplitView(columnVisibility: $columnVisibility) {
                SidebarView(
                    // Route the binding through the computed `sessions` so sidebar
                    // edits also bump the persistence revision.
                    sessions: Binding(
                        get: { sessions },
                        set: { sessions = $0 }
                    ),
                    selectedSessionId: $selectedSessionId,
                    isSettingsPresented: $isSettingsPresented,
                    modelName: activeModelDisplayName,
                    metalStatus: metalStatus,
                    currentRssGB: currentRssGB,
                    onNewChat: {
                        createNewChat()
                    },
                    onDeleteSession: { id in
                        PrefixCacheManager.shared.invalidate(sessionId: id)
                        // A turn still running in this conversation generates
                        // into a session that is about to stop existing: it
                        // wrote nothing anywhere an operator could see, held
                        // the engine, and kept its subagents billing. The
                        // weights loop had no vanished-session exit (only the
                        // cloud loop did), so the delete has to stop it.
                        stopGenerationIfOwned(byDeletedSession: id)
                        // A send queued behind a preemption or a busy slot
                        // belongs to this conversation. Left armed, it would
                        // relaunch into a session that no longer exists and
                        // run a turn nothing can see or stop.
                        cancelDeferredRelaunches(sessionId: id)
                        // A manual compaction is a task, not a per-session view
                        // flag: deleting the conversation removed the session
                        // but left the task summarizing (and billing) it. The
                        // liveness guard in `compactCloudHistory` stops the
                        // next pass; cancelling here stops the one in flight.
                        if let run = manualCompactions[id] {
                            run.task?.cancel()
                            manualCompactions.removeValue(forKey: id)
                        }
                        // The conversation's runs are its work (§10): stop them
                        // BEFORE the records go, or a run keeps executing tools
                        // and billing while its record orphans on disk — and a
                        // run whose record is deleted underneath it is
                        // invisible, unstoppable, and its terminal write is
                        // dropped by the store's tombstone. Unapplied isolated
                        // survivors are re-scoped by the store rather than
                        // destroyed, so their worktrees stay out of the 14-day
                        // sweep's reach.
                        SubagentManager.shared.cancelSession(
                            sessionId: id,
                            reason: "The conversation was deleted.",
                            dropsRuns: true
                        )
                        AgentRunStore.shared.deleteSession(id)
                        sessions.removeAll(where: { $0.id == id })
                        composerDrafts.discard([id])
                        // The conversation JSON is cleaned by the next save pass's
                        // orphan sweep, but its asset directory is a separate tree.
                        // Delete it here so a manual delete removes the image bytes
                        // too, as the README promises.
                        ImageAttachmentStore.shared.delete(sessionIds: [id])
                        if sessions.isEmpty {
                            // Same rule as New Chat: replace the conversation on
                            // the backend the window is already using.
                            let selection = Self.newConversationModel(
                                installedPath: installedModelPath,
                                activeName: activeModelDisplayName,
                                discoveredModels: localModelManager.discoveredModels,
                                fallback: localModelManager.getDefaultOrFirstModel()
                            )
                            let newSession = ChatSession(
                                title: "New Chat",
                                selectedModelId: selection.id,
                                selectedModelName: selection.name,
                                selectedModelPath: selection.path,
                                workingDirectory: agentWorkingDirectory
                            )
                            sessions.append(newSession)
                            selectedSessionId = newSession.id
                        } else if selectedSessionId == id {
                            selectedSessionId = sessions.first?.id
                        }
                    }
                )
                .navigationSplitViewColumnWidth(min: max(180, 220 * zoomManager.zoomScale), ideal: max(210, 260 * zoomManager.zoomScale), max: max(260, 320 * zoomManager.zoomScale))
            } detail: {
                // The conversation the composer is showing. Resolved once so
                // every per-session fact below names the SAME session.
                let visibleSessionId = self.visibleSessionId
                let chatDetail: ChatDetailView = ChatDetailView(
                    session: activeSessionBinding,
                    drafts: composerDrafts,
                    keyboard: keyboard,
                    isGenerating: turns.record(visibleSessionId) != nil,
                    // Per CONVERSATION, like the working directory below: the
                    // mode is the chat's, and only its own live turn locks it.
                    // A neighbour generating does not disable this chat's pill.
                    isModeChangeLocked: turns.modeChangeLocked(for: visibleSessionId),
                    // Per SESSION, not per process: the working directory is
                    // resolved per turn from the conversation, so an idle chat
                    // can still pick its folder while another one runs.
                    isWorkingDirectoryLocked: turns.record(visibleSessionId) != nil,
                    compactionProgressMessageId: visibleSessionId
                        .flatMap { manualCompactions[$0]?.progressMessageId },
                    isStreamingOffDisk: isStreamingOffDisk,
                    generationSpeed: visibleTurnTelemetry.tokensPerSecond,
                    generationTokens: visibleTurnTelemetry.totalTokens,
                    jetSpecEnabled: jetSpecEnabled,
                    jetSpecMeanTau: visibleTurnTelemetry.jetSpecMeanTau,
                    jetSpecDraftAccepted: visibleTurnTelemetry.jetSpecDraftAccepted,
                    modelName: activeModelDisplayName,
                    isGemmaDialect: modelConfig?.isGemma4Model == true,
                    tokenizer: tokenizer,
                    activeProfile: activeProfile,
                    onSelectProfile: { profile in
                        applyProfile(profile, for: activeLoadedModelPath ?? localModelManager.defaultModelId)
                    },
                    supportsThinking: activeModelSupportsThinking,
                    isThinkingEnabled: isThinkingEnabledForActiveSession,
                    thinkingEffort: levelCapable ? thinkingEffortForActiveSession : nil,
                    supportsThinkingLevels: levelCapable,
                    modelEffortLadder: activeModelEffortLadder,
                    cloudReasoningChoices: activeCloudReasoningChoices,
                    supportsVision: activeModelSupportsVision,
                    windowNotice: visibleStatusNotice,
                    isHistoryUnavailable: !sessionStore.isPersistenceAvailable,
                    visionCostLabel: { image in
                        guard let estimate = ModelConfig.visionCostEstimate(
                            modelPath: activeLoadedModelPath,
                            width: image.pixelWidth,
                            height: image.pixelHeight
                        ) else { return nil }
                        // An estimate, not a promise: the model behind it was
                        // measured on this machine class, and the chip says so.
                        let seconds = estimate.seconds
                        if seconds < 10 {
                            return String(format: "about %.1f s", seconds)
                        }
                        let rounded = Int(seconds.rounded())
                        return "about " + String(rounded) + " s"
                    },
                    isAgentToolsEnabled: isAgentToolsEnabledForActiveSession,
                    isModelLoaded: isModelLoadedForComposer,
                    isAppleFoundationModelActive: isAppleFoundationModelActive,
                    isCloudModelActive: isCloudModelActive,
                    // The context a local weights turn will be provisioned for:
                    // the header draws `tokens · N% of window` against it, the
                    // same number the launch path refuses against. Nil while no
                    // checkpoint is loaded (or for a cloud conversation, whose
                    // window is the provider's).
                    localContextWindow: visibleLocalContextWindow,
                    onSendMessage: { sessionId, prompt, images in
                        handleSendMessage(prompt, preparedImages: images, sessionId: sessionId)
                    },
                    onStopGeneration: {
                        stopVisibleWork()
                    },
                    onQueuePrompt: { sessionId, text, images in
                        handleQueuePrompt(text, preparedImages: images, sessionId: sessionId)
                    },
                    onSendImmediate: { sessionId, text, images in
                        await interruptAndSendMessage(text, preparedImages: images, sessionId: sessionId)
                    },
                    onRemoveQueuedPrompt: { id in
                        handleRemoveQueuedPrompt(id: id)
                    },
                    onSelectDiscoveredModel: { dm in
                        switchModel(to: dm)
                    },
                    onOpenSettings: {
                        openSettingsWindow()
                    },
                    onSetThinking: setThinking,
                    onSetModelEffort: setNemoChonkEffort,
                    onToggleAgentTools: setAgentTools,
                    onSetWorkingDirectory: { value, sid in
                        setWorkingDirectory(value, sessionId: sid)
                    },
                    resolvedWorkingDirectory: resolvedWorkingDirectory(for: activeSessionBinding.wrappedValue),
                    systemWorkingDirectory: agentWorkingDirectory,
                    onSetPlanMode: { enabled in
                        if let sid = selectedSessionId ?? sessions.first?.id {
                            _ = setPlanMode(enabled, sessionId: sid)
                        }
                    },
                    onApprovePlan: { withTurbo in
                        if let sid = selectedSessionId ?? sessions.first?.id {
                            approvePlanAndImplement(sessionId: sid, withTurbo: withTurbo)
                        }
                    },
                    onRenameSession: { newTitle in
                        let trimmed = newTitle.trimmingCharacters(in: .whitespacesAndNewlines)
                        guard !trimmed.isEmpty,
                              let sid = selectedSessionId ?? sessions.first?.id,
                              let idx = sessions.firstIndex(where: { $0.id == sid }) else { return }
                        sessions[idx].title = trimmed
                        sessions[idx].titleOrigin = .user
                    },
                    onSelectPreviousSession: { selectSession(offsetBy: -1) },
                    onSelectNextSession: { selectSession(offsetBy: 1) }
                )
                chatDetail
                    // The composer reads this ladder for every streamed frame,
                    // so it is resolved once per CHANGE instead: a discovery
                    // pass, a Settings edit, a recorded refusal, or a model
                    // switch all move the key.
                    .onChange(of: cloudReasoningCacheKey) { _, _ in
                        refreshCloudReasoningCache()
                    }
            }
            // The window title is hidden (the chat header names the session)
            // and the toolbar carries only the session's git context in its
            // leading `.navigation` slot: the checked-out branch (up to 80
            // characters, middle-truncated beyond that) with the open pull
            // request to its right, left-justified. There is deliberately NO
            // `.principal` item — the centered logo + "DynaMoE" wordmark was
            // removed on purpose; the top of the window is traffic lights +
            // sidebar toggle, then the chat header.
            //
            // The pill is drawn inside `WorkspaceGitChips` so its 6 pt inset is
            // ours and equal on every side; hiding the system shared background
            // stops a second capsule from hugging the chips horizontally.
            // Nothing renders for a session whose working directory is not a
            // repository.
            .toolbar(removing: .title)
            .toolbar {
                ToolbarItem(placement: .navigation) {
                    WorkspaceGitToolbarItem(
                        directory: visibleGitDirectory,
                        zoomScale: zoomManager.zoomScale
                    )
                }
                .sharedBackgroundVisibility(.hidden)
            }

            if let hud = zoomManager.hudText {
                VStack {
                    Spacer()
                    HStack {
                        Spacer()
                        Text("Zoom: \(hud)")
                            .font(.system(size: 13, weight: .semibold, design: .rounded))
                            .foregroundColor(.white)
                            .padding(.horizontal, 14)
                            .padding(.vertical, 7)
                            .background(Color.black.opacity(0.8))
                            .clipShape(Capsule())
                            .shadow(color: Color.black.opacity(0.2), radius: 6, x: 0, y: 3)
                            .padding(20)
                            .transition(.opacity.combined(with: .scale(scale: 0.9)))
                    }
                }
                .allowsHitTesting(false)
                .animation(.easeInOut(duration: 0.2), value: zoomManager.hudText)
            }

            // The window's status notice is not drawn here: it is handed to the
            // chat column, which owns the composer it belongs above. Anchored to
            // the window it landed on the composer's own controls, and the
            // composer already reports refusals — two surfaces for one fact.
        }
        return windowLifecycleTasks(windowStateObservers(content))
    }

    /// The window-level observers that keep shared app state in step with the
    /// chat on screen. Split into two helpers so no single SwiftUI expression
    /// grows past what the Swift type checker will solve in reasonable time.
    private func windowStateObservers<V: View>(_ content: V) -> some View {
        content
            .onChange(of: isSettingsPresented) { isPresented in
                if isPresented {
                    openSettingsWindow()
                    isSettingsPresented = false
                }
            }
            .onReceive(NotificationCenter.default.publisher(for: .openDynaMoESettings)) { _ in
                openSettingsWindow()
            }
            .onReceive(NotificationCenter.default.publisher(for: .newChatRequested)) { _ in
                // ⌘N focuses the new chat's input box; the sidebar's New Chat button
                // keeps its existing behavior and leaves focus where it is.
                createNewChat(focusingComposer: true)
            }
            .onChange(of: currentRssGB) { _ in
                syncSettingsWindowIfNeeded()
            }
            .onChange(of: residentExpertCount) { _ in
                syncSettingsWindowIfNeeded()
            }
            .onChange(of: cacheHitRate) { _ in
                syncSettingsWindowIfNeeded()
            }
            .onChange(of: activeLoadedModelPath) { _ in
                syncSettingsWindowIfNeeded()
            }
            .onChange(of: memoryExecutionMode) { newMode in
                applyMemoryExecutionMode(newMode)
                syncSettingsWindowIfNeeded()
            }
            .onChange(of: memoryBudgetMode) { newBudget in
                applyMemoryBudgetMode(newBudget)
                syncSettingsWindowIfNeeded()
            }
            .onAppear {
                keyboard.installMonitor()
                composerDrafts.noteVisible(visibleSessionId)
                refreshCloudReasoningCache()
                if launchPlaceholderId == nil, sessions.count == 1, sessions[0].messages.isEmpty {
                    launchPlaceholderId = sessions[0].id
                }
                if selectedSessionId == nil {
                    selectedSessionId = sessions.first?.id
                }
                if summary == nil {
                    let isTesting = ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] != nil || NSClassFromString("XCTestCase") != nil
                    if !isTesting, let initialModel = localModelManager.getDefaultOrFirstModel() {
                        switchModel(to: initialModel)
                    }
                } else {
                    let initialProfile = ModelProfileManager.shared.getActiveProfile(for: activeLoadedModelPath ?? localModelManager.defaultModelId)
                    applyProfile(initialProfile, for: activeLoadedModelPath ?? localModelManager.defaultModelId)
                }
                updatePagingStats()

                // AppKit hands the window's automatic key-view focus to the first
                // control as the window appears, lighting up a focus ring the
                // moment the app opens. Clearing the first responder rests focus on
                // the window instead, so no control is highlighted until the user
                // navigates with the keyboard, where the standard ring returns.
                DispatchQueue.main.async {
                    NSApp.keyWindow?.makeFirstResponder(nil)
                }
            }
            .onDisappear {
                keyboard.removeMonitor()
            }
            .onChange(of: selectedSessionId) { (newId: UUID?) in
                sessionSelectionChanged(to: newId)
            }
    }

    /// Timers and tasks that outlive a single render: persistence scheduling,
    /// lifecycle notifications and the git refresh loop.
    private func windowLifecycleTasks<V: View>(_ content: V) -> some View {
        content
            .onChange(of: sessionPersistRevision) { _ in
                // A revision counter rather than the whole `sessions` array: streaming
                // mutates the array every token, and deep-comparing all message text
                // on the main actor each time scales with total history.
                scheduleSessionPersist()
            }
            .onChange(of: chatRetentionLimit) { _ in
                applyChatRetention()
            }
            .onChange(of: chatAutoDeleteEnabled) { _ in
                applyChatRetention()
            }
            .onChange(of: isGeneratingText) { generating in
                // A session kept alive only because it was generating becomes
                // prunable the moment generation stops, so recheck retention then.
                if !generating {
                    // The net, not the mechanism: `endTurn` already ends each row
                    // as its record leaves. This catches the paths that produced
                    // no terminal call of their own, and it stays exact by asking
                    // the store which rows are still owed a mark rather than
                    // clearing the registry wholesale — a row published for a
                    // record that exists must survive, whichever pass looks at it.
                    //
                    // The diff this replaces could never fire: every mutator
                    // refreshed its "previously running" set AFTER mutating, so by
                    // the time this observer ran the set already agreed with the
                    // store. The safety net had silently gone. Deriving the
                    // difference here, at read time, cannot go stale.
                    reconcileSessionActivity()
                    applyChatRetention()
                    // A background/interrupted send may have switched the engine to
                    // another conversation's model; restore the selected one so the
                    // next ordinary send does not run on the wrong model. Skip while an
                    // interrupt replacement or teardown is still mid-flight: those
                    // paths intentionally target another conversation's model, and
                    // restoring the selection now would undo that switch. The
                    // replacement's own end-of-turn change re-runs this later.
                    if interruptSendTask == nil && generationTeardownTask == nil {
                        reconcileEngineWithSelection()
                    }
                }
            }
            .onChange(of: turboModeForNotice) { previous, current in
                // The UI's `@AppStorage` bindings write straight to defaults, so a
                // human-made flip never passes through `TurboModeSettings.set`;
                // this observer is what puts it in the unified log and announces it.
                TurboModeSettings.logObservedChange(from: previous, to: current)
                showTurboModeNotice(current)
            }
            .onChange(of: scenePhase) { phase in
                if phase == .active {
                    // Retry a history load that failed or never ran, so a transient
                    // read failure does not hide every conversation for the whole run.
                    Task { await loadPersistedSessionsIfNeeded() }
                    // The operator is about to look at the toolbar: re-ask git,
                    // and `gh` when its minute is up (the store's throttle).
                    refreshVisibleGit()
                } else {
                    flushSessionPersist()
                }
            }
            .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
                flushSessionPersist()
                // flushSessionPersist only enqueues the write; block until the
                // utility queue drains so the process cannot exit first.
                ChatSessionStore.shared.flushPendingIO()
                // No subagent outlives the app: a child's cloud stream, local step or
                // pending approval card would otherwise be cut off without a report.
                // `cancelAll` skips runs that already finished. Approvals are
                // cancelled BEFORE the store flush (not after): a stopped run's
                // approval resolves rejected immediately, and the record write that
                // follows is what the flush is for. Cancelling them after the flush
                // left the last state change unwritten on the way out.
                SubagentManager.shared.cancelAll()
                ActionApprovalManager.shared.cancelAll()
                UserQuestionCenter.shared.cancelAll()
                AgentRunStore.shared.flush()
            }
            // A notification tap names the conversation its run belongs to: the
            // inspector is session-scoped, so the tap has to select that chat
            // before the drawer opens, or it lands on a list the run is not in.
            .onReceive(NotificationCenter.default.publisher(for: SubagentNotifier.revealRunNotification)) { note in
                revealConversationForSubagentRun(note)
            }
            .task {
                await loadPersistedSessionsIfNeeded()
                applyPendingReveal()
            }
            .task {
                while !Task.isCancelled {
                    try? await Task.sleep(nanoseconds: 1_000_000_000)
                    updatePagingStats()
                }
            }
            // Git context refresh: on appear / session switch / folder change (the
            // task id carries all three), then a slow tick while the app is active.
            // A turn ending in the visible conversation forces the PR probe (see
            // `endTurn`); activation only re-asks git, and the store's 60 s
            // throttle covers `gh`. The store's compare-before-publish keeps the
            // tick from churning the window.
            .task(id: gitRefreshTaskId) {
                gitStatusStore.prune(keeping: knownGitDirectories())
                await runGitRefreshLoop(directory: visibleGitDirectory)
            }
    }

    // MARK: - Independent Settings Window Management
    @ViewBuilder
    private func buildSettingsSheetView() -> some View {
        SettingsSheetView(
            summary: summary,
            modelConfig: modelConfig,
            tokenizer: tokenizer,
            activeModelPath: activeLoadedModelPath,
            metalStatus: metalStatus,
            detectedArchitecture: detectedArchitecture,
            onSelectModel: {
                #if os(macOS)
                selectModelWithOpenPanel()
                #else
                isWeightImporterPresented = true
                #endif
            },
            onSelectTokenizer: {
                #if os(macOS)
                selectTokenizerWithOpenPanel()
                #else
                isTokenizerImporterPresented = true
                #endif
            },
            onLoadDiscoveredModel: { dm in
                switchModel(to: dm)
            },
            temperature: $temperature,
            topP: $topP,
            minP: $minP,
            topK: $topK,
            repetitionPenalty: $repetitionPenalty,
            presencePenalty: $presencePenalty,
            maxNewTokens: $maxNewTokens,
            systemPrompt: $systemPrompt,
            activeProfile: $activeProfile,
            memoryExecutionMode: memoryExecutionModeBinding,
            memoryBudgetMode: memoryBudgetModeBinding,
            kvCachePrecision: kvCachePrecisionBinding,
            inklingKVStorage: inklingKVStorageBinding,
            speculativePrefetchEnabled: $speculativePrefetchEnabled,
            prefetchLookaheadDepth: $prefetchLookaheadDepth,
            currentRssGB: currentRssGB,
            residentExpertCount: residentExpertCount,
            totalExpertCount: totalExpertCount,
            cacheHitRate: cacheHitRate,
            prefetchEfficiency: prefetchEfficiency,
            lastPagingLatencyMs: lastPagingLatencyMs,
            pagingStatusMessage: pagingStatusMessage,
            onFlushCache: { flushExpertCache() },
            onPreFaultAll: { preFaultAllWeights() },
        )
    }

    private func openSettingsWindow() {
        SettingsWindowManager.shared.show(title: "Settings") {
            buildSettingsSheetView()
        }
    }

    private func syncSettingsWindowIfNeeded() {
        if SettingsWindowManager.shared.isWindowOpen {
            SettingsWindowManager.shared.update {
                buildSettingsSheetView()
            }
        }
    }

    private func handleQueuePrompt(
        _ text: String,
        preparedImages: [PreparedImage] = [],
        sessionId explicitSessionId: UUID? = nil
    ) -> Bool {
        guard hasAttemptedInitialLoad else { return false }
        // The composer names the conversation it is showing; only a caller that
        // does not know it falls back to the selection. The two used to be
        // resolved separately, so a stale `selectedSessionId` could make the
        // composer show chat X, key the draft to X, and queue into nothing.
        guard let currentSessionId = explicitSessionId ?? selectedSessionId ?? sessions.first?.id else { return false }
        guard let sessionIdx = sessions.firstIndex(where: { $0.id == currentSessionId }) else { return false }
        // Images are persisted with the queue entry so it stays self-contained
        // across a model switch, and are refused when the current model cannot
        // see them rather than silently queued as text only.
        guard preparedImages.count <= ImageAttachmentPreparer.maxImagesPerMessage else {
            let err = ImageAttachmentError.tooManyImages(limit: ImageAttachmentPreparer.maxImagesPerMessage)
                .errorDescription ?? "Too many images."
            showStatus(err, kind: .warning)
            return false
        }
        if !preparedImages.isEmpty, !supportsVision(for: sessions[sessionIdx]) {
            let err = "⚠️ " + ImageAttachmentMessages.cannotSeeImagesSend(
                modelName: modelDisplayName(for: sessions[sessionIdx])
            )
            showStatus(err, kind: .warning)
            return false
        }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        // An image-only prompt is a real prompt: a queued screenshot must not be
        // rejected for having no caption.
        guard !trimmed.isEmpty || !preparedImages.isEmpty else { return false }
        if !preparedImages.isEmpty, ChatCommand.parse(trimmed) != nil {
            // A slash command is an app action with no message of its own, so its
            // images would be persisted and then silently dropped when the command
            // returns. Refuse before writing and leave the draft intact.
            let err = Self.slashCommandWithImagesMessage
            showStatus(err, kind: .warning)
            return false
        }
        let refs = preparedImages.compactMap { ImageAttachmentStore.shared.write($0, sessionId: currentSessionId) }
        guard refs.count == preparedImages.count else {
            ImageAttachmentStore.shared.remove(refs)
            let err = "⚠️ Could not save the attached image(s) — the prompt was kept in the composer."
            showStatus(err, kind: .warning)
            return false
        }
        sessions[sessionIdx].queuedPrompts.append(QueuedPrompt(
            text: trimmed,
            attachments: refs.isEmpty ? nil : refs
        ))
        return true
    }

    private func handleRemoveQueuedPrompt(id: UUID) {
        // Resolve by identity across every conversation, not by the current
        // selection: an async "Send Now" removes the item after an await, during
        // which the user may have switched chats.
        for idx in sessions.indices {
            guard let prompt = sessions[idx].queuedPrompts.first(where: { $0.id == id }) else { continue }
            sessions[idx].queuedPrompts.removeAll(where: { $0.id == id })
            // The queue entry owned the only reference to these bytes. A "Send
            // Now"/Edit flow has already re-persisted its copy, so dropping the
            // originals cannot break the message that was just sent.
            if let attachments = prompt.attachments, !attachments.isEmpty {
                ImageAttachmentStore.shared.remove(attachments)
            }
        }
    }

    /// Returns whether the prompt was accepted. When a turn is already running
    /// this waits for the cancelled generation to stop and reports the result of
    /// the replacement send, so a caller only clears/removes the prompt once the
    /// new turn has actually started.
    ///
    /// Interrupts are serialized: a second immediate send that arrives while the
    /// first is still waiting for its cancelled task chains onto the in-flight
    /// operation instead of starting its own replacement, which would reset the
    /// shared KV buffers the cancelled task may still be using.
    private func interruptAndSendMessage(
        _ text: String,
        preparedImages: [PreparedImage] = [],
        sessionId: UUID? = nil
    ) async -> Bool {
        guard hasAttemptedInitialLoad else { return false }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty || !preparedImages.isEmpty else { return false }
        // The conversation is named by the caller when it knows it (the
        // composer captured it before its own await), and resolved before any
        // suspension otherwise: a send that waits behind an earlier interrupt
        // still lands in the chat that was active when the user pressed send,
        // not whatever is selected once it runs.
        let targetSessionId = sessionId ?? selectedSessionId ?? sessions.first?.id
        // Refuse a command that was staged with images *before* dispatching it:
        // the command action has no message to carry them, so running it first
        // would start the action and then leave the images behind.
        if !preparedImages.isEmpty, ChatCommand.parse(trimmed) != nil {
            showStatus(Self.slashCommandWithImagesMessage)
            return false
        }
        // Slash commands are app actions with their own backend, so they dispatch
        // before the interrupt/model-load lifecycle: Cmd-Return and a queued
        // item's "Send Now" reach /compact without loading weights or being
        // refused when an unrelated load fails.
        if let handled = dispatchChatCommand(trimmed, sessionId: targetSessionId) {
            return handled
        }

        let prior = interruptSendTask
        let token = UUID()
        // Pin the target for the whole operation: it can suspend behind an earlier
        // interrupt or a model load, and a selection change during either can
        // trigger retention that prunes this now-unselected session, after which
        // the send fails and its draft or queued prompt is lost. `performInterruptSend`
        // pins again for the generation branch; the count keeps the session guarded
        // past that inner release until this operation finishes.
        if let targetSessionId {
            retainRetentionProtection(targetSessionId)
        }
        let operation = Task { @MainActor in
            defer {
                if let targetSessionId {
                    self.releaseRetentionProtection(targetSessionId)
                    self.applyChatRetention()
                }
            }
            _ = await prior?.value
            let result = await self.performInterruptSend(trimmed, preparedImages: preparedImages, sessionId: targetSessionId)
            if self.interruptSendToken == token {
                self.interruptSendTask = nil
                self.interruptSendToken = nil
            }
            return result
        }
        interruptSendTask = operation
        interruptSendToken = token
        return await operation.value
    }

    /// The body of an interrupt send, run only after any earlier one completes.
    private func performInterruptSend(
        _ trimmed: String,
        preparedImages: [PreparedImage] = [],
        sessionId targetSessionId: UUID?
    ) async -> Bool {
        // The turn this send interrupts is the TARGET conversation's, not the
        // window's. "Interrupt" means "replace what is running here"; before
        // slice 4 that could only be one turn, so the two readings agreed. They
        // no longer do: an operator can be looking at chat B, press ⌘↵ there,
        // and mean B's turn even while chat A streams.
        let interruptible = turns.record(targetSessionId) != nil
        guard interruptible || generationTeardownTask != nil else {
            // Nothing to interrupt, but the target's model must still be the
            // loaded one (the user may have switched chats since the send was
            // requested), and that load must finish before the turn starts. Refuse
            // the send if the switch was superseded, so it does not run on the old
            // engine.
            guard await ensureModelLoaded(forSession: targetSessionId) else { return false }
            return await handleSendMessage(trimmed, preparedImages: preparedImages, sessionId: targetSessionId)
        }
        print("⏹ [INT] interrupt requested — cancelling current generation and sending a fresh turn")
        // The task the interrupt is about to cancel, read BEFORE the stop clears
        // the record.
        let previous = turns.liveTask(targetSessionId)
        if interruptible, let targetSessionId {
            stopGeneration(
                sessionId: targetSessionId,
                // Only the interrupted conversation's own queued sends: another
                // chat's send is not what this interrupt asked to cancel.
                cancellingQueuedRelaunches: { self.cancelDeferredRelaunches(sessionId: targetSessionId) },
                statusText: nil
            )
        }
        // Nothing else is stopped HERE. An interrupt replaces what is running
        // in THIS conversation, and with several live turns "the engine's turn"
        // can be a background chat's: pressing ⌘↵ in an idle cloud chat used to
        // kill it. The engine's own gates still decide whether the replacement
        // may start (a local send waits for the slot or is refused with the
        // draft kept), and the teardown below is waited out because it is the
        // engine's buffers either way.
        //
        // "Here" is doing work in that sentence: `ensureModelLoaded` below is
        // not a no-op when the target's model is not the installed one, and its
        // `switchModel` path calls `stopEngineTurn()` — a LOAD has to have the
        // engine to itself, whichever conversation holds it. So ⌘↵ in a cloud
        // chat whose backend differs from the installed model still ends a
        // background LOCAL turn, because the load would otherwise unmap its
        // mappings. That is the load's requirement, not this send's scope, and
        // the alternative is refusing the send.
        let teardown = generationTeardownTask
        // Hold our own pin on the target across the wait: `stopGeneration`
        // schedules a cleanup that releases its pin once the cancelled task exits,
        // which can run before this replacement send and leave the target prunable.
        // The count keeps the session guarded until the replacement has started.
        if let targetSessionId { retainRetentionProtection(targetSessionId) }
        // Wait for the cancelled generation to actually stop instead of guessing
        // with a fixed delay. Its replacement resets the shared KV cache here in
        // startAutoregressiveGeneration, and with no prefix to preserve that reset
        // drops the buffers and allocates fresh ones, so starting the replacement
        // while the old task is still inside a kernel dispatch would let that task
        // write into the replacement's buffers. Both the decode and prefill layer
        // loops check cancellation at every layer boundary, so this bounds the
        // wait to one layer (one token during decode).
        await previous?.value
        await teardown?.value
        let accepted: Bool
        if turns.record(targetSessionId) != nil {
            // A different turn started in the TARGET while we were waiting (the
            // user sent another prompt into this same chat), so starting ours
            // too would interleave two streams into one transcript. Report
            // rejection so the caller keeps the draft or queued item.
            //
            // Another CONVERSATION's turn is not this check's business: its
            // stream writes into its own messages, which is the whole point of
            // the slice.
            accepted = false
        } else {
            // The user may have switched conversations (and models) during the
            // wait; make the target's model active and loaded so the replacement
            // turn runs against the one the conversation expects.
            let modelReady = await ensureModelLoaded(forSession: targetSessionId)
            // The load suspends, so another turn may have started in the target;
            // starting ours too would interleave two streams. If the switch was
            // superseded the model is not the target's, so also refuse.
            if turns.record(targetSessionId) != nil || !modelReady {
                accepted = false
            } else {
                accepted = await handleSendMessage(trimmed, preparedImages: preparedImages, sessionId: targetSessionId)
            }
        }
        if let targetSessionId {
            releaseRetentionProtection(targetSessionId)
            applyChatRetention()
        }
        return accepted
    }

    private func dequeueAndRunNextPromptIfNeeded(sessionId: UUID?) {
        guard let currentSessionId = sessionId ?? selectedSessionId ?? sessions.first?.id else { return }
        guard let sessionIdx = sessions.firstIndex(where: { $0.id == currentSessionId }) else { return }
        guard !sessions[sessionIdx].queuedPrompts.isEmpty else { return }
        let next = sessions[sessionIdx].queuedPrompts.removeFirst()
        // Pin the conversation across the delay: once generation has ended the
        // retention observer can prune a background conversation during the
        // sleep, which would make the send fail and drop the dequeued prompt.
        retainRetentionProtection(currentSessionId)
        Task { @MainActor in
            // Smooth transition to next turn. The conversation is pinned and the
            // id captured, so a selection change cannot misroute the send.
            try? await Task.sleep(nanoseconds: 80_000_000)
            // A stopped generation may still be winding down; wait for it so the
            // send is not rejected and the already-dequeued prompt is not lost.
            await self.generationTeardownTask?.value
            // A user send can slip in during that wait and start a generation,
            // and the send can still be refused (no model loaded). Neither may
            // start a second generation against the shared KV buffers, and the
            // already-dequeued prompt must not be lost, so put it back at the
            // front of the queue instead.
            // The queue is per conversation, so the only turn that can be
            // ahead of this prompt is one in THIS chat — that is what the
            // dequeue below has always meant. Another chat's turn is not in the
            // way, and `handleSendMessage` decides on the resources anyway.
            if self.turns.record(currentSessionId) != nil {
                self.requeuePromptFront(next, sessionId: currentSessionId)
            } else {
                let modelReady = await self.ensureModelLoaded(forSession: currentSessionId)
                // The load suspends, so a turn may have started; requeue instead
                // of running two generations against the shared KV buffers. A
                // superseded switch means the model is not the target's, so requeue
                // rather than run on the wrong engine.
                let queuedAttachments = next.attachments ?? []
                let targetSession = self.sessions.first(where: { $0.id == currentSessionId })
                let attachmentsStillVisible = queuedAttachments.isEmpty || self.supportsVision(for: targetSession)
                if !attachmentsStillVisible {
                    // The queued prompt's pictures cannot ride this send, and the
                    // queue entry is about to disappear; drop the bytes with it so
                    // they are not orphaned on disk.
                    ImageAttachmentStore.shared.remove(queuedAttachments)
                }
                // A prompt queued with images can outlive a model switch. Sending
                // its text with a metadata-only notice is honest and terminates;
                // requeueing would retry the same impossible send forever.
                let text = attachmentsStillVisible
                    ? next.text
                    : ([next.text, CloudMessageAssembler.omittedImagesNotice(
                        count: queuedAttachments.count,
                        reason: "model has no vision support"
                    )].filter { !$0.isEmpty }.joined(separator: "\n\n"))
                var accepted = false
                if self.turns.record(currentSessionId) == nil, modelReady {
                    // Whether the ENGINE was the blocker, read just before the
                    // send so a refusal can be retried when it frees. Both
                    // forms count: a turn holding it, and a teardown still
                    // unwinding (whose completion retries this set). Every
                    // other refusal has its own later event (this chat's next
                    // turn end, a model load the user sees), while an engine
                    // held by ANOTHER conversation has none that would ever
                    // come back to this queue.
                    let engineBlocked = self.sendAdmission(for: currentSessionId).turn.kind.isLocalWeights
                        && (self.hasLiveEngineTurn || self.generationTeardownTask != nil)
                    accepted = await self.handleSendMessage(
                        text,
                        attachmentRefs: attachmentsStillVisible ? queuedAttachments : [],
                        sessionId: currentSessionId,
                        // This path retries on its own when the engine frees
                        // (`queuedPromptsAwaitingEngine`), so a notice would be
                        // noise about a wait the operator did not start.
                        announcesEngineBusy: false
                    )
                    if !accepted, engineBlocked {
                        self.queuedPromptsAwaitingEngine.insert(currentSessionId)
                    }
                }
                if !accepted {
                    self.requeuePromptFront(next, sessionId: currentSessionId)
                }
            }
            self.releaseRetentionProtection(currentSessionId)
            self.applyChatRetention()
        }
    }

    /// Returns a dequeued prompt to the front of its conversation's queue when
    /// it could not be sent, so an interrupted turn never drops it. Guarded by
    /// identity so a queue edit during the wait cannot duplicate it.
    private func requeuePromptFront(_ prompt: QueuedPrompt, sessionId: UUID) {
        guard let idx = sessions.firstIndex(where: { $0.id == sessionId }) else { return }
        guard !sessions[idx].queuedPrompts.contains(where: { $0.id == prompt.id }) else { return }
        sessions[idx].queuedPrompts.insert(prompt, at: 0)
    }

    /// Retries the queued prompts that were waiting for the single-flight
    /// engine, now that it is free.
    ///
    /// Each session is retried once per engine-free moment and re-arms itself
    /// if it is refused again, so this cannot spin: `dequeueAndRunNextPromptIfNeeded`
    /// puts the prompt back and marks the session again only when the engine is
    /// what refused it.
    private func retryQueuedPromptsAwaitingEngine() {
        guard !queuedPromptsAwaitingEngine.isEmpty else { return }
        let waiting = queuedPromptsAwaitingEngine
        queuedPromptsAwaitingEngine.removeAll()
        for sessionId in waiting {
            dequeueAndRunNextPromptIfNeeded(sessionId: sessionId)
        }
    }

    // MARK: - Subagent Result Auto-Relay

    /// Writes this turn's unread subagent reports into the conversation as a
    /// prompt-only directive, immediately before the user's message.
    ///
    /// This is the local-backend half of §11's "injected at the start of the
    /// next coordinator turn". The cloud path rides its own trailing directive
    /// because a leading turn would change the provider's cached prefix; a
    /// locally rendered prompt has no such cost, and every family renders a
    /// `.user` turn, so one hidden message reaches them all without touching a
    /// template.
    /// Appends the relay message and returns the reports it carries. The
    /// caller marks them delivered only once the turn actually launches: a
    /// launch refused here (or a quit before it starts) would otherwise drop
    /// the hidden message on the next send while its reports were already
    /// flagged as seen.
    @discardableResult
    private func insertStartOfTurnSubagentRelay(
        sessionIdx: Int,
        sessionId: UUID,
        pending: [String]
    ) -> (reports: [String], messageId: UUID?) {
        // A directive belongs to exactly one turn; a later send must not find
        // the previous one still in history and re-read reports it already saw.
        sessions[sessionIdx].messages.removeAll { $0.isPromptOnly == true }
        guard !pending.isEmpty else { return ([], nil) }
        let message = ChatMessage(
            role: .user,
            content: LocalSubagentRelay.directive(reports: pending),
            isPromptOnly: true
        )
        sessions[sessionIdx].messages.append(message)
        // Only the reports that FIT are delivered. The directive names the
        // elided ones and points at `get_subagent_status`, and returning the
        // whole list here marked them relayed and dropped them permanently
        // whenever tools were off or the model never polled.
        let delivered = LocalSubagentRelay.carriedReports(
            pending.map { PromptMarkers.sanitizeControlMarkers($0) }
        )
        return (delivered, message.id)
    }

    /// Collects final reports from this session's completed subagents that have not yet been
    /// surfaced into the conversation. The harness injects these as `[SUBAGENT_RESULT]` blocks
    /// after tool turns so the coordinator model can present them to the user — subagents run
    /// in isolation and the user has no other way to receive their results.
    ///
    /// A run can finish after the app quits, or after its live instance is gone,
    /// so the durable record is read too: a terminal record whose
    /// `summaryRelayed` is still false is exactly the report this relay exists
    /// to deliver. Live instances come first and their ids suppress the stored
    /// copy, so one run is never injected twice.
    /// The send path's form: `handleSendMessage` is synchronous by contract,
    /// so this cannot await — but it does not block either. Both sources it
    /// reads are in memory (live instances, and the store's relay index, which
    /// keeps each owed report's text beside its id), so no disk read and no
    /// JSON decode happens on the main actor. Every other caller uses the
    /// async twin below.
    ///
    /// Deliberately NOT gated by the subagent master switch
    /// (`SubagentFeatureSettings`). A run already in flight when the switch
    /// went off still finishes, and its report is the only thing the operator
    /// gets for that work: withholding it here would leave `summaryRelayed`
    /// false forever and drop the result on the floor. The switch stops NEW
    /// delegation; delivering work already paid for is not delegation.
    private func gatherCompletedSubagentRelayResponsesSynchronously(
        forSession sessionId: UUID?,
        contextWindow: Int? = nil
    ) -> [String] {
        guard let sessionId else { return [] }
        var seen = Set<UUID>()
        var entries: [(timestamp: Date, text: String)] = []
        let budget = AgentHarness.charBudget(
            forTokenBudget: self.effectiveToolOutputTokenBudget(contextWindow: contextWindow)
        )

        func line(role: String, id: UUID, status: String, summary: String) -> String? {
            let clean = AgentHarness.truncateText(
                AgentHarness.sanitizeText(summary),
                limit: budget
            )
            guard !clean.isEmpty else { return nil }
            return "[SUBAGENT_RESULT] id=\(id.uuidString) status=\(status) role=\(Self.relayRole(role))\n\(clean)"
        }

        for instance in SubagentManager.shared.allSubagents
        where instance.parentSessionId == sessionId
            && instance.status.isTerminal
            && !instance.isSummaryRelayed
            && !instance.finalSummary.isEmpty {
            seen.insert(instance.id)
            let summary: String
            if instance.status == .cancelled {
                let partial = instance.report?.summary
                    .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                guard !partial.isEmpty, partial != instance.finalSummary else { continue }
                summary = partial
            } else {
                summary = instance.finalSummary
            }
            if let text = line(
                role: instance.role,
                id: instance.id,
                status: instance.status.rawValue,
                summary: summary
            ) {
                let timestamp = instance.completedAt ?? instance.startedAt ?? instance.createdAt
                entries.append((timestamp: timestamp, text: text))
            }
        }

        // The store's relay index already holds what each owed report will
        // inject (its summary, role, status and timestamp), so this reads no
        // disk and decodes nothing: it used to `ioQueue.sync` per owed record
        // on the main actor, which delayed the first frame of the turn.
        for owed in AgentRunStore.shared.owedRelays(sessionId: sessionId)
        where !seen.contains(owed.runId) {
            if let text = line(
                role: owed.role,
                id: owed.runId,
                status: owed.status.rawValue,
                summary: owed.summary
            ) {
                entries.append((timestamp: owed.timestamp, text: text))
            }
        }
        return entries
            .sorted { $0.timestamp < $1.timestamp }
            .map(\.text)
    }

    private func gatherCompletedSubagentRelayResponses(
        forSession sessionId: UUID?,
        contextWindow: Int? = nil
    ) async -> [String] {
        guard let sessionId else { return [] }
        var seen = Set<UUID>()
        var entries: [(timestamp: Date, text: String)] = []
        let budget = AgentHarness.charBudget(
            forTokenBudget: self.effectiveToolOutputTokenBudget(contextWindow: contextWindow)
        )

        func line(role: String, id: UUID, status: String, summary: String) -> String? {
            let clean = AgentHarness.truncateText(
                AgentHarness.sanitizeText(summary),
                limit: budget
            )
            guard !clean.isEmpty else { return nil }
            // The role is model-supplied: a newline could forge a second
            // [SUBAGENT_RESULT] block, and an `id=` inside it would make the
            // mark-delivered pass parse the wrong identity and re-inject this
            // report on every later send. One line, brackets neutralized, and
            // the identity first so the trailer is ours.
            return "[SUBAGENT_RESULT] id=\(id.uuidString) status=\(status) role=\(Self.relayRole(role))\n\(clean)"
        }

        for instance in SubagentManager.shared.allSubagents
        where instance.parentSessionId == sessionId
            && instance.status.isTerminal
            && !instance.isSummaryRelayed
            && !instance.finalSummary.isEmpty {
            seen.insert(instance.id)
            // A cancelled run's summary IS the stop reason, and injecting
            // "the run was cancelled" into the next turn spends a request to
            // say what the operator just did. Its partial report is the part
            // worth relaying, and only when the loop managed to write one.
            let summary: String
            if instance.status == .cancelled {
                let partial = instance.report?.summary
                    .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                guard !partial.isEmpty, partial != instance.finalSummary else { continue }
                summary = partial
            } else {
                summary = instance.finalSummary
            }
            if let text = line(
                role: instance.role,
                id: instance.id,
                status: instance.status.rawValue,
                summary: summary
            ) {
                let timestamp = instance.completedAt ?? instance.startedAt ?? instance.createdAt
                entries.append((timestamp: timestamp, text: text))
            }
        }

        // Only the records the store's relay index still owes this
        // conversation are decoded. Reading every record on each send would
        // parse a session's whole run history to find, usually, nothing.
        let owed = Set(AgentRunStore.shared.unrelayedRunIds(sessionId: sessionId)).subtracting(seen)
        // Off the main actor: each id is an `ioQueue.sync` plus a JSON decode,
        // and the owed set is bounded only by retention. The store is
        // nonisolated and Sendable, so the reads need no actor.
        let restored: [(UUID, AgentRunRecord)] = await Task.detached(priority: .userInitiated) {
            owed.sorted { $0.uuidString < $1.uuidString }.compactMap { id in
                AgentRunStore.shared.load(runId: id, sessionId: sessionId).map { (id, $0) }
            }
        }.value
        for (_, record) in restored {
            // The record's own definition, so the send path, the store's
            // index and the inspector cannot disagree about what is owed.
            guard let summary = record.relaySummaryText else { continue }
            if let text = line(
                role: record.role,
                id: record.id,
                status: record.status.rawValue,
                summary: summary
            ) {
                let timestamp = record.completedAt ?? record.startedAt ?? record.createdAt
                entries.append((timestamp: timestamp, text: text))
            }
        }
        // Sort live and restored reports together, oldest first, so one
        // directive never mixes newest-first live runs with oldest-first
        // restored records.
        return entries
            .sorted { $0.timestamp < $1.timestamp }
            .map(\.text)
    }

    /// Marks the given subagent summaries as delivered so the auto-relay does not inject
    /// them into the conversation twice.
    ///
    /// Delivered means a turn actually STARTED with them: every caller marks
    /// only after its launch returned true. A restored run has no live instance
    /// to carry the flag, so its record is rewritten as well; otherwise the
    /// next turn would inject the same report again.
    private func markSubagentSummariesRelayed(_ responses: [String], sessionId: UUID?) {
        guard !responses.isEmpty else { return }
        let ids = Set(responses.compactMap(Self.relayedRunId(inOutput:)))
        guard !ids.isEmpty else { return }
        for instance in SubagentManager.shared.allSubagents where ids.contains(instance.id) {
            instance.isSummaryRelayed = true
        }
        for id in ids {
            // Mutated against the CURRENT record on the store's IO queue, not
            // a copy loaded here: an Apply completing mid-relay rewrites
            // `appliedAt`/`appliedToBranch`/`changedFiles`, and a stale
            // load-then-save would revert those fields and re-offer apply on
            // work that already landed. This is the exact defect `mutate`'s own
            // doc names.
            //
            // Queued rather than waited on: this runs on the main actor right
            // after a send is accepted, and nobody reads the flag back
            // synchronously. The blocking form paid an `ioQueue.sync` and a
            // durable `fsync` per record before the next frame could draw.
            AgentRunStore.shared.markRelayed(runId: id, sessionId: sessionId)
        }
    }

    /// A role is model-supplied and must not be able to reshape the relay line:
    /// no newlines (a second forged block), no brackets, bounded length.
    nonisolated static func relayRole(_ role: String) -> String {
        let singleLine = role
            .replacingOccurrences(of: "\r", with: " ")
            .replacingOccurrences(of: "\n", with: " ")
        let cleaned = AgentHarness.sanitizeText(singleLine)
            .replacingOccurrences(of: "[", with: "(")
            .replacingOccurrences(of: "]", with: ")")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return cleaned.isEmpty ? "subagent" : String(cleaned.prefix(80))
    }

    /// The run id a relay line carries (`id=<uuid>` is written by the gather
    /// above). Parsing it is what lets a restored record be marked delivered
    /// without a second lookup by role and task.
    nonisolated static func relayedRunId(inOutput response: String) -> UUID? {
        // The builder writes `id=` FIRST, so this finds our identity rather
        // than anything the (now single-line, bracket-free) role contains. A
        // value that is not a UUID is refused instead of being truncated into
        // one, which is what made marking fail and the report repeat forever.
        guard let key = response.range(of: "[SUBAGENT_RESULT] id=") else { return nil }
        let tail = response[key.upperBound...].prefix(36)
        guard tail.count == 36 else { return nil }
        return UUID(uuidString: String(tail))
    }

    /// Waits until every active subagent for the session reaches a terminal state
    /// or the timeout elapses. Awaited at agent-run teardown so the coordinator's run can
    /// pick up results it would otherwise drop.
    ///
    /// `waitingForApproval` counts as active: a run parked on a card has not
    /// reported yet and still holds the engine, so ending the turn there would
    /// drop the result it is about to produce.
    ///
    /// Suspends between polls instead of sleeping: the harness state it reads is main-actor
    /// state, and the weights and cloud teardowns both reach this from a background turn.
    private func awaitSessionSubagents(sessionId: UUID?, timeout: TimeInterval) async {
        guard let sessionId else { return }
        await SubagentRelayWait.wait(sessionId: sessionId, timeout: timeout) { id in
            SubagentManager.shared.allSubagents.contains {
                $0.parentSessionId == id && !$0.status.isTerminal
            }
        }
    }

    // MARK: - Slash Commands (manual "/compact")

    /// Dispatches a parsed slash command. Commands are app actions rather than
    /// chat turns: nothing is appended as a user message, and true consumes the
    /// composer's text the moment the command is accepted for processing;
    /// outcomes land in the conversation as system notices and the status line.
    private func handleChatCommand(_ command: ChatCommand, sessionIndex sessionIdx: Int, sessionId: UUID) -> Bool {
        switch command {
        case .compact(let focus):
            return runManualCompact(sessionIndex: sessionIdx, sessionId: sessionId, focus: focus)
        case .plan(let enabled):
            // A bare /plan enters plan mode; it does not toggle, so a user who
            // types it twice is still in plan mode rather than silently back in
            // the coder.
            let entering = enabled ?? true
            return setPlanMode(entering, sessionId: sessionId)
        }
    }

    /// True while THIS conversation's own turn is live — the only thing that
    /// locks its agent mode.
    ///
    /// The mode belongs to the CONVERSATION (`ChatSession.agentMode`); the
    /// harness's `activeMode` is a claim a SEND asserts, not a window lock. So
    /// an idle chat's mode is its own business even while a neighbour generates
    /// — the same rule `isWorkingDirectoryLocked` follows, and the reason the
    /// Plan pill is reachable in a new chat while another chat streams.
    ///
    /// This used to be `turns.hasAgentTurn || turns.hasEngineTurn ||
    /// generationTeardownTask != nil` plus `CompletionEngine.shared.isActive`:
    /// a window-wide "is anything running" predicate, which was the same fact
    /// as "this chat's turn is running" only while at most one turn could be
    /// live. The engine term is gone too, because `setActiveMode` already
    /// defers its grammar rebuild while the engine is active — the action no
    /// longer needs to refuse a change the app can safely defer.
    private func isModeChangeLocked(for sessionId: UUID?) -> Bool {
        turns.modeChangeLocked(for: sessionId)
    }

    /// Applies the conversation's agent surface. Shared by the composer's mode
    /// pill, `/plan` and the plan handoff, because all three must do the same
    /// three things: record the mode, arm the tools plan mode needs, and drop
    /// the KV pin — the system block's plan section and tool list change with
    /// the mode, so a prefix recorded in the other mode is stale.
    ///
    /// Refused only while THIS conversation's turn is running: that turn's
    /// prompt, grammar mask and tool executions were built against the mode it
    /// was admitted with, so a flip mid-turn would be a change to a promise
    /// already made. A neighbour's turn does not lock this conversation's mode
    /// — see `isModeChangeLocked(for:)`.
    @discardableResult
    private func setPlanMode(_ enabled: Bool, sessionId: UUID) -> Bool {
        guard !isModeChangeLocked(for: sessionId) else {
            showStatus("⏳ This chat's turn is still running — the mode cannot change until it finishes.", kind: .warning)
            return false
        }
        // The UI hides the pill on a plain-chat backend, but `/plan` is typed
        // text and would otherwise flip a mode that turn cannot run: the Apple
        // Foundation Model has no tool loop, so the directive, the read tools and
        // the handoff all belong to a surface it is not on.
        if enabled,
           let idx = sessions.firstIndex(where: { $0.id == sessionId }),
           sessionUsesAppleFoundationModel(sessions[idx]) {
            showStatus("🧭 Plan Mode needs a model with tool calling — Apple Foundation Model runs plain chat, so there is nothing to plan with.", kind: .warning)
            return false
        }
        // The same rule for a cloud provider registered without tool support:
        // plan mode's deliverable is a tool-driven investigation ending in a
        // marker-framed plan, and a turn sent as plain chat produces neither. The
        // gate mirrors the send path's `supportsTools ?? true` resolution, so a
        // model this refuses is exactly a model whose plan turn would have no
        // card and no approval bar.
        if enabled,
           let idx = sessions.firstIndex(where: { $0.id == sessionId }),
           cloudModelLacksToolSupport(sessions[idx]) {
            let name = modelDisplayName(for: sessions[idx]) ?? "This cloud model"
            showStatus("🧭 Plan Mode needs a model that can call tools — \(name) is registered without them, so there is nothing to plan with.", kind: .warning)
            return false
        }
        return applyPlanMode(enabled, sessionId: sessionId)
    }

    /// True when the conversation's cloud model is registered without tool
    /// support, i.e. its turns are sent as plain chat.
    private func cloudModelLacksToolSupport(_ session: ChatSession) -> Bool {
        guard let cloud = cloudModelResolution(for: session) else { return false }
        let spec = CloudModelRegistry.registeredSpecs(for: cloud.provider)
            .first { $0.providerModelId == cloud.providerModelId }
        return spec?.supportsTools == false
    }

    /// Ends Plan Mode on every conversation the backend that was just activated
    /// cannot run it for.
    ///
    /// Plan mode is a promise about a TOOL surface, and a switch to the
    /// on-device model (plain chat) or to a cloud model registered without tool
    /// support leaves a conversation in a mode whose pill is hidden, whose turn
    /// runs as plain chat, and whose ready-plan bar would send plain chat when
    /// the user clicked "Start coding". Clearing the mode is the honest repair;
    /// keeping it would be a promise the next turn cannot keep.
    private func retirePlanModeUnsupportedByActiveBackend() {
        var retiredCount = 0
        for idx in sessions.indices where (sessions[idx].agentMode ?? .code) == .plan {
            let unsupported = sessionUsesAppleFoundationModel(sessions[idx])
                || (cloudModelResolution(for: sessions[idx]) != nil
                    && cloudModelLacksToolSupport(sessions[idx]))
            guard unsupported else { continue }
            sessions[idx].agentMode = .code
            PrefixCacheManager.shared.invalidate(sessionId: sessions[idx].id)
            retiredCount += 1
        }
        guard retiredCount > 0 else { return }
        // The harness's surface is process-global and the conversation that
        // asserted it may be one of the ones just retired below the pill, so a
        // mode left at `.plan` would keep the shared grammar on the read-only
        // surface (and its armed read tools loaded) until the next send healed
        // it. Every AGENT send re-asserts its own mode, so clearing here costs
        // the turn that follows nothing.
        //
        // NEVER while an agent turn is live, though: this runs from the
        // activation paths (`activateCloudModel`, `activateAppleFoundationModel`),
        // which slice 4 deliberately stops from tearing a cloud turn down. So
        // this is reachable DURING a live cloud agent turn — the one backend
        // that never makes `CompletionEngine.isActive` true, which is the only
        // thing `setActiveMode`'s own refusal checks. Clearing here would drop
        // plan mode's read tools out of `loadedTools` and rebuild the grammar
        // registry under that turn, mid-generation. Leaving it costs nothing in
        // the meantime: the surface is not read by a plain turn, and the next
        // agent turn's own `setActiveMode(turnMode)` asserts the mode it
        // resolved (`.code`, since the conversation was just retired), which is
        // what heals it — the same deferral contract `grammarSyncDeferred`
        // already follows.
        if AgentHarness.shared.activeMode == .plan, !turns.hasAgentTurn {
            AgentHarness.shared.setActiveMode(.code)
        }
        showStatus(
            "🧭 Plan Mode ended — the selected model cannot call tools, so \(retiredCount == 1 ? "this conversation is" : "those conversations are") back in Code Mode.",
            kind: .warning
        )
    }

    /// The write half of `setPlanMode`, without the lock: a caller that has
    /// already established the change is allowed (or is undoing a change of its
    /// own) uses this so a freshly started turn cannot wedge the undo.
    ///
    /// A pure CONVERSATION write. It deliberately does NOT call
    /// `AgentHarness.shared.setActiveMode`: the harness's `activeMode`, plan
    /// mode's armed read core and the grammar registry are one process-global
    /// surface, and moving them from a pill click in an idle chat would arm
    /// another conversation's tool set, rebuild the registry under a live
    /// neighbour, and flip the mode a Test Runner in a different chat reads.
    /// The harness assertion belongs to the SEND: `handleSendMessage` asserts
    /// the mode for a fresh agent send and `startAutoregressiveGeneration`
    /// re-asserts it at the start of every step, both before any prompt is
    /// built or any token is sampled.
    @discardableResult
    private func applyPlanMode(_ enabled: Bool, sessionId: UUID) -> Bool {
        guard let idx = sessions.firstIndex(where: { $0.id == sessionId }) else { return false }
        let target: AgentMode = enabled ? .plan : .code
        if (sessions[idx].agentMode ?? .code) == target { return true }
        sessions[idx].agentMode = target
        if enabled {
            // Plan mode is an AGENT mode: with tools off there is nothing to
            // plan WITH, and the turn would run as plain chat against a prompt
            // that claims a tool surface it was never given.
            sessions[idx].isAgentToolsEnabled = true
        }
        PrefixCacheManager.shared.invalidate(sessionId: sessionId)
        showStatus(enabled
            ? "🧭 Plan Mode: reads and searches only — approve the plan to start coding."
            : "⌨️ Code Mode: the agent can write and run commands again.")
        return true
    }

    /// The plan handoff's confirm action: switch the conversation back to the
    /// coder, optionally arm Turbo, then send the continuation that starts the
    /// implementation. The continuation is an ordinary user turn rather than a
    /// hidden one, so nothing happens in the conversation that the transcript
    /// does not show.
    ///
    /// A refused send UNDOES the mode change. The bar's whole promise is that
    /// approving starts the implementation turn; leaving the conversation in
    /// code mode with nothing sent would break it silently. It also unwinds the
    /// messages the refused send had already appended, because "Try again"
    /// re-sends the continuation: leaving the first copy in the transcript
    /// would duplicate the user turn on the retry.
    ///
    /// Turbo is deliberately NOT unwound. It is a preference the operator just
    /// expressed, not turn state; reverting it to the value from before the
    /// click is how "Code with Turbo" turned Turbo back off whenever its send
    /// was refused, which reads as the app demoting itself to Safe Mode.
    private func approvePlanAndImplement(sessionId: UUID, withTurbo: Bool) {
        guard !isModeChangeLocked(for: sessionId) else {
            showStatus("⏳ This chat's turn is still running — approve the plan once it finishes.", kind: .warning)
            return
        }
        guard let idx = sessions.firstIndex(where: { $0.id == sessionId }) else { return }
        let previousMode = sessions[idx].agentMode ?? .code
        // The send appends its user turn and assistant placeholder BEFORE the
        // launch can be refused, so remember where the transcript ended. A
        // refusal that happened earlier (another turn running, a model load in
        // flight) appended nothing and must not cost the conversation two real
        // messages when the unwind below runs.
        let messageCountBeforeSend = sessions[idx].messages.count
        guard applyPlanMode(false, sessionId: sessionId) else { return }
        if withTurbo {
            TurboModeSettings.set(true, from: "approvePlanAndImplement")
        }
        // `announcesEngineBusy: false`: this path has its own refusal notice
        // below (and undoes the mode change), so a second pill would only
        // replace it with a less useful sentence.
        guard handleSendMessage("Implement the plan.", sessionId: sessionId, announcesEngineBusy: false) else {
            if sessions[idx].messages.count > messageCountBeforeSend {
                sessions[idx].messages.removeLast(sessions[idx].messages.count - messageCountBeforeSend)
            }
            _ = applyPlanMode(previousMode == .plan, sessionId: sessionId)
            showStatus("⚠️ Could not start the implementation turn — the conversation is still in Plan Mode. Retry when the running turn or model load finishes.", kind: .warning)
            return
        }
    }

    /// Announces a Turbo flip, whatever its writer.
    ///
    /// Called by the `turboModeForNotice` observer below: the UI's `@AppStorage`
    /// bindings write straight to defaults, so the composer pill, Settings and
    /// the approval card all land there rather than in this view. Kept out of
    /// the view expression because a ternary that builds two messages inside it
    /// is enough to push the type-checker past its time budget.
    private func showTurboModeNotice(_ enabled: Bool) {
        showStatus(enabled
            ? "⚡ Turbo Mode on — file writes and commands run without a per-call approval."
            : "🛡️ Safe Mode — actions require confirmation before they run.")
    }

    /// Manual compaction via /compact. The Apple Foundation Model folds the
    /// entire conversation into two digests stored on the session: a rolling
    /// general summary that merges forward across compactions, and a detailed
    /// recap of the most recently evicted work, replaced wholesale each pass.
    /// The committed history becomes the visible digest card followed by the
    /// compaction marker: the card keeps the summary readable at the top of the
    /// chat, while both digests are injected into every later prompt on either
    /// backend, so the conversation keeps moving with the essential detail
    /// intact. Because the pass deletes what it summarizes,
    /// the transcript accounts for every evicted turn including tool calls:
    /// a history longer than one summarizer request is split into chunks,
    /// each older chunk folded into the rolling summary by its own pass, and
    /// the newest chunk additionally producing the recap. The general summary
    /// streams live into a progress bubble so the command is visibly working
    /// from the first moment, and the session is rewritten only after all
    /// passes succeed — an unavailable or failed summarizer leaves the
    /// history untouched. The conversation is pinned against chat retention
    /// for the pass's whole lifetime, so a retention sweep cannot delete it
    /// while the summarizer is suspended and the commit silently no-ops
    /// afterwards.
    private func runManualCompact(sessionIndex sessionIdx: Int, sessionId: UUID, focus: String?) -> Bool {
        // Compaction rewrites the message array mid-history: a turn still
        // generating into it, or one still unwinding from a stop, would write
        // into entries the pass is about to drop. Both states are refused
        // loudly — commands report themselves, unlike normal sends, which
        // silently keep the draft. A weights model being loaded does not
        // block: the summarizer is the system model, and a load touches
        // engine state, not the conversation.
        // Keyed by conversation, because a compaction rewrites THIS history: a
        // turn running in another chat is not rewriting the entries this pass is
        // about to drop. Deliberately NARROWER than the global flag it replaces,
        // which refused compaction in every conversation while any turn ran.
        // Only `/compact` reaches here, and it names its own conversation.
        if turns.record(sessionId) != nil {
            let note = "⚠️ Stop the running turn before compacting — /compact rewrites the conversation while it works."
            sessions[sessionIdx].messages.append(ChatMessage(role: .system, content: note))
            return true
        }
        if generationTeardownTask != nil {
            let note = "⚠️ The previous turn is still winding down — run /compact again in a moment."
            sessions[sessionIdx].messages.append(ChatMessage(role: .system, content: note))
            return true
        }
        // The composer refuses a second `/compact` for the same conversation
        // before dispatching it; this is the same rule one layer down, so no
        // caller can start a pass over a history another pass is rewriting.
        if manualCompactions[sessionId] != nil {
            let note = "⚠️ A compaction is already running — try /compact again once it finishes."
            sessions[sessionIdx].messages.append(ChatMessage(role: .system, content: note))
            return true
        }
        // The whole array is taken, notices and an earlier compaction's card
        // plus marker included, so the transcript builder's own role filter is
        // the single place that decides what is summarizable: system rows
        // contribute nothing. If nothing has been said, the transcript comes
        // back empty and that is what "nothing to compact" keys on.
        let evicted = sessions[sessionIdx].messages
        guard !evicted.isEmpty else {
            let note = "ℹ️ Nothing to compact — this conversation is still empty."
            sessions[sessionIdx].messages.append(ChatMessage(role: .system, content: note))
            return true
        }
        // A cloud conversation compacts with the model that is already
        // answering it. Requiring the on-device system model here made
        // /compact unavailable on every Mac without Apple Intelligence, even
        // when the conversation's own provider could summarize it perfectly.
        if let cloud = cloudModelResolution(for: sessions[sessionIdx]) {
            return runManualCloudCompact(
                sessionId: sessionId,
                provider: cloud.provider,
                providerModelId: cloud.providerModelId,
                focus: focus
            )
        }
        let availability = AppleFoundationModelService.checkAvailability()
        guard case .ready = availability else {
            let note = "⚠️ Cannot compact — Apple Foundation Model unavailable (\(availability.statusText))."
            sessions[sessionIdx].messages.append(ChatMessage(role: .system, content: note))
            return true
        }
        // Read before any async work: both digests describe pre-pass state,
        // and the live session is re-resolved by identity at commit.
        let previousSummary = sessions[sessionIdx].rollingSummary
        let previousRecap = sessions[sessionIdx].recentWorkDigest
        let summaryInstructions = AppleFoundationModelService.compactionSummaryInstructions(focus: focus)
        let recapInstructions = AppleFoundationModelService.compactionRecapInstructions(focus: focus)
        // Compaction deletes what it summarizes, so the transcript must
        // account for every evicted turn: the chunker includes tool calls
        // with their results and splits long histories into budget-sized
        // pieces instead of silently dropping the oldest past a flat cap.
        // The chunk budget is derived per request — prior digests, pass
        // instructions, and the response reservation are counted first — so
        // a repeat compaction cannot overflow the system model's window the
        // way a fixed chunk size could. Each chunk gets its own summarizer
        // pass below; the newest chunk additionally feeds the detailed
        // recap.
        let chunkBudget = AppleFoundationModelService.compactionChunkCharBudget(
            previousSummary: previousSummary,
            previousRecap: previousRecap,
            instructions: summaryInstructions,
            // Reserve for the larger of the two passes: the recap's response is
            // bigger than the summary's, and the same chunk feeds both.
            maximumResponseTokens: max(
                AppleFoundationModelService.compactionSummaryResponseTokens,
                AppleFoundationModelService.compactionRecapResponseTokens
            )
        )
        // A non-positive budget means the prior digests and the pass
        // instructions already fill the summarizer's window; no chunk can fit,
        // and adding one would only push every pass further past the limit.
        // Refuse with a clear message instead of letting each pass overflow.
        guard chunkBudget > 0 else {
            let note = "⚠️ Cannot compact — the existing summary plus your /compact focus already fill the on-device model's window. Shorten the focus and try again."
            sessions[sessionIdx].messages.append(ChatMessage(role: .system, content: note))
            return true
        }
        let transcriptChunks = AppleFoundationModelService.buildCompactionTranscriptChunks(
            from: evicted,
            excludingMessageIds: [],
            charBudget: chunkBudget
        )
        guard !transcriptChunks.isEmpty else {
            let note = "ℹ️ Nothing to compact — no user or assistant content to summarize yet."
            sessions[sessionIdx].messages.append(ChatMessage(role: .system, content: note))
            return true
        }
        // Only conversation rows count toward the figure the marker and the
        // progress pill show: prior notices, and the card plus marker a previous
        // compaction left behind, are UI state rather than turns.
        let evictedCount = ChatSession.compactableMessageCount(in: evicted)
        // The progress bubble makes the command visible from the instant it is
        // accepted: before any summary text flows it carries the same spinning
        // composing pill a chat turn shows during prefill, then the general
        // summary streams into it at the AFM chat cadence. The commit rewrite
        // below drops it; on failure it becomes the error notice.
        let progressId = UUID()
        sessions[sessionIdx].messages.append(ChatMessage(
            id: progressId,
            role: .system,
            content: "",
            prefillStatus: "🍎 Apple Foundation Model — summarizing \(evictedCount) messages…",
            isTransient: true
        ))
        let compactionRunId = beginManualCompaction(
            sessionId: sessionId,
            progressMessageId: progressId
        )
        // The summarizer suspends for seconds at a time while the user stays
        // free to create or switch chats; an unpinned conversation sitting at
        // the retention limit could be deleted mid-pass, and the commit guard
        // would return silently after the store destroyed the original. Same
        // pin the other long-running session operations hold.
        retainRetentionProtection(sessionId)
        // Progress, not an outcome: a multi-pass compaction runs for minutes and
        // a pill that cleared itself after six seconds would leave the window
        // silent for the rest of it. The task's own defer retracts it.
        let compactionStatusId = showStatus(
            StatusNoticePolicy.compactionText(messageCount: evictedCount),
            kind: .progress,
            sessionId: sessionId
        )
        let compactionTask = Task { @MainActor in
            defer {
                self.finishManualCompaction(sessionId: sessionId, runId: compactionRunId)
                self.releaseRetentionProtection(sessionId)
                self.clearStatus(ifIdentity: compactionStatusId)
            }
            let didCompact = await self.summarizeAndRewriteLocalHistory(
                sessionId: sessionId,
                progressId: progressId,
                snapshot: evicted,
                evictedCount: evictedCount,
                previousSummary: previousSummary,
                previousRecap: previousRecap,
                summaryInstructions: summaryInstructions,
                recapInstructions: recapInstructions,
                transcriptChunks: transcriptChunks
            )
            if didCompact {
                self.showStatus(
                    "🗂 Compacted \(evictedCount) messages. The summary stays at the top of this chat.",
                    sessionId: sessionId
                )
            }
        }

        attachManualCompaction(compactionTask, sessionId: sessionId, runId: compactionRunId)
        return true
    }

    /// Folds the conversation into its rolling summary + recap with the
    /// on-device Apple Foundation Model and rewrites the session in place.
    ///
    /// This is the body `/compact` runs, extracted so the local context
    /// pre-flight can run the SAME pass before a step that would not fit the
    /// provisioned context. `progressId` is the transient bubble the summary
    /// streams into (nil for a pass with no visible progress row); the rewrite
    /// replaces it with the digest card. Returns whether the history was
    /// rewritten.
    ///
    /// The pass is transactional: every await checks cancellation and the
    /// session is only rewritten once both summaries exist, so a failed or
    /// cancelled pass leaves the conversation exactly as it was.
    @discardableResult
    private func summarizeAndRewriteLocalHistory(
        sessionId: UUID,
        progressId: UUID?,
        snapshot: [ChatMessage],
        kept: [ChatMessage] = [],
        evictedCount: Int,
        previousSummary: String?,
        previousRecap: String?,
        summaryInstructions: String,
        recapInstructions: String,
        transcriptChunks: [String],
        isStillOwner: () -> Bool = { true }
    ) async -> Bool {
        do {
            // Older chunks merge into the rolling summary one pass each.
            // The previous recap rides along on the first pass only: it
            // describes work older than this transcript, after the first
            // pass it is already folded in, and the recap written at the
            // end replaces it wholesale.
            var mergedSummary = previousSummary
            var mergedRecap = previousRecap
            let olderChunks = transcriptChunks.dropLast()
            for (offset, chunk) in olderChunks.enumerated() {
                self.updateLocalCompactionProgress(
                    sessionId: sessionId, progressId: progressId,
                    status: "🍎 Apple Foundation Model — folding older history into the summary (part \(offset + 1) of \(olderChunks.count))…"
                )
                let merged = try await AppleFoundationModelService.respondOnce(
                    prompt: AppleFoundationModelService.compactionPrompt(
                        previousSummary: mergedSummary,
                        previousRecap: mergedRecap,
                        evictedTranscript: chunk
                    ),
                    instructions: summaryInstructions,
                    temperature: 0.0,
                    maximumResponseTokens: AppleFoundationModelService.compactionSummaryResponseTokens
                )
                // A Stop during the pass must not be read as a finished
                // digest: the summarizer can return the text it had
                // produced before the cancellation, and folding that
                // fragment in would commit a summary whose omissions are
                // permanent once the rewrite below deletes the messages.
                try Task.checkCancellation()
                let mergedText = merged.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !mergedText.isEmpty else {
                    throw AppleFoundationModelUnavailableError(reason: "An older-history digest came back empty.")
                }
                mergedSummary = mergedText
                mergedRecap = nil
            }
            let recentTranscript = transcriptChunks.last!
            let summaryPrompt = AppleFoundationModelService.compactionPrompt(
                previousSummary: mergedSummary,
                previousRecap: mergedRecap,
                evictedTranscript: recentTranscript
            )
            let recapPrompt = "Conversation excerpt, oldest messages first — the most recent work last:\n\n\(recentTranscript)"
            var lastUIWrite = 0.0
            let newSummary = try await AppleFoundationModelService.streamChatTurn(
                prompt: summaryPrompt,
                instructions: summaryInstructions,
                temperature: 0.0,
                maximumResponseTokens: AppleFoundationModelService.compactionSummaryResponseTokens
            ) { partial in
                let now = CFAbsoluteTimeGetCurrent()
                guard now - lastUIWrite >= 0.016 else { return }
                lastUIWrite = now
                self.updateLocalCompactionProgress(
                    sessionId: sessionId, progressId: progressId,
                    content: "🗂 Compacting \(evictedCount) messages — general summary so far:\n\n\(partial)"
                )
            }
            // `streamChatTurn` RETURNS the partial text when the task is
            // cancelled (it breaks out of the reveal loop rather than
            // throwing), so without this check a Stop after the first
            // token committed a truncated summary and deleted every
            // message it failed to cover. Checked before the emptiness
            // guard below, because a Stop before the first token would
            // otherwise be reported as "the summary came back empty".
            try Task.checkCancellation()
            let newSummaryText = newSummary.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !newSummaryText.isEmpty else {
                throw AppleFoundationModelUnavailableError(reason: "The summary came back empty.")
            }
            // Append rather than overwrite: the streamed summary stays
            // visible while the recap pass runs.
            self.updateLocalCompactionProgress(
                    sessionId: sessionId, progressId: progressId,
                    content: "\n\n🗂 Summary written — capturing the detailed recap of the recent work…",
                    appending: true
                )
            let newRecap = try await AppleFoundationModelService.respondOnce(
                prompt: recapPrompt,
                instructions: recapInstructions,
                temperature: 0.0,
                maximumResponseTokens: AppleFoundationModelService.compactionRecapResponseTokens
            )
            // Same rule as the pass above: a cancelled one-shot can still
            // return what it had produced.
            try Task.checkCancellation()
            let newRecapText = newRecap.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !newRecapText.isEmpty else {
                throw AppleFoundationModelUnavailableError(reason: "The recap came back empty.")
            }
            // Cancellation is checked LAST as well, immediately before the
            // rewrite: every await above suspended long enough for Stop to
            // arrive, and the array below is the destructive step.
            try Task.checkCancellation()
            // Re-resolve by identity: the user may have switched chats while
            // the on-device model worked, and a pruning retention pass may
            // have removed this conversation in the meantime.
            guard let liveIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) else { return false }
            // Rows appended while the summarizer ran (a `/plan` notice, a
            // command report) are newer than anything the pass summarized
            // and are not in the snapshot it rewrites from; carry them
            // forward rather than deleting them. The progress bubble is
            // excluded: the rewrite replaces it with the digest card.
            let carried = ChatSession.messagesAdded(
                to: self.sessions[liveIdx].messages,
                since: snapshot,
                excluding: progressId.map { [$0] } ?? []
            )
            // The kept tail is a snapshot too, and a row deleted while the
            // passes ran must stay deleted (the cloud path's `stillPresent`
            // rule): writing it back unconditionally resurrects it.
            let survivingKept = ChatSession.stillPresent(kept, in: self.sessions[liveIdx].messages)
            self.sessions[liveIdx].rollingSummary = newSummaryText
            self.sessions[liveIdx].recentWorkDigest = newRecapText
            // The summarized history (and the progress bubble) is replaced in
            // one write by the digest card and the outcome marker, followed by
            // the kept tail and any row appended since. The card keeps the
            // summary readable at the top of the chat; both rows are
            // system-role, so neither reaches a later prompt and the digests
            // carry the context instead.
            self.sessions[liveIdx].messages = ChatSession.compactedHistory(
                summary: newSummaryText,
                recap: newRecapText,
                evictedMessageCount: evictedCount
            ) + survivingKept + carried
            // The context the odometer was counting is gone: reset it to
            // unmetered so the next send seeds a fresh total from the
            // compacted prompt (the digest block in the system prompt plus
            // the new message), which is the conversation's new context
            // size. The card and marker on screen are system rows and are
            // never part of that prompt.
            self.sessions[liveIdx].cumulativeTokenCount = nil
            // The token prefix changed: any pinned KV state for this
            // conversation no longer matches, and reusing it would splice
            // summaries into stale slots. One full re-prefill is the cost
            // of compaction; it is paid here, deliberately.
            PrefixCacheManager.shared.invalidate(sessionId: sessionId)
            return true
        } catch is CancellationError {
            // Stop is an outcome the user asked for, not a fault: nothing
            // was rewritten, so say the conversation is untouched instead
            // of reporting a compaction failure. Recorded as a real row
            // because the progress bubble is transient and the status pill
            // is gone after relaunch; a compaction that visibly stopped
            // then left no trace at all.
            //
            // Only while this pass still owns the conversation: a Stop can
            // hand the session to a newer turn and this task can unwind
            // afterwards, and appending a notice then would land after the
            // new turn's rows and overwrite its status.
            if let progressId,
               let liveIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) {
                self.sessions[liveIdx].messages.removeAll { $0.id == progressId }
            }
            guard isStillOwner() else { return false }
            let notice = "⏹ Compaction stopped — the conversation was left unchanged."
            self.showStatus(notice, sessionId: sessionId)
            if let liveIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) {
                self.sessions[liveIdx].messages.append(ChatMessage(role: .system, content: notice))
            }
            return false
        } catch {
            // Scoped to the conversation it happened in: the pill says
            // "the conversation", and an unscoped notice drew it over
            // whichever chat was on screen.
            if let progressId,
               let liveIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) {
                self.sessions[liveIdx].messages.removeAll { $0.id == progressId }
            }
            guard isStillOwner() else { return false }
            let notice = "⚠️ Compaction failed: \(error.localizedDescription) — the conversation was left unchanged."
            self.showStatus(
                "⚠️ Compaction failed: \(error.localizedDescription)",
                sessionId: sessionId
            )
            // The progress bubble is transient and `normalizedForRestore`
            // drops it, so a failure recorded only there disappeared the
            // next time the chat opened — leaving a conversation that was
            // never compacted with no trace of the attempt. The cloud path
            // parks a persistent `.system` row and takes its bubble down;
            // this one does the same, so the failure is stated once.
            if let liveIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) {
                self.sessions[liveIdx].messages.append(
                    ChatMessage(role: .system, content: notice)
                )
            }
            return false
        }
    }

    /// Writes the compaction progress bubble: status line, content, or an
    /// append. A nil `progressId` (an automatic pass with no bubble) is a
    /// no-op, so the same summarizer core serves both callers.
    private func updateLocalCompactionProgress(
        sessionId: UUID,
        progressId: UUID?,
        status: String? = nil,
        content: String? = nil,
        appending: Bool = false
    ) {
        guard let progressId,
              let liveIdx = self.sessions.firstIndex(where: { $0.id == sessionId }),
              let msgIdx = self.sessions[liveIdx].messages.firstIndex(where: { $0.id == progressId })
        else { return }
        if let status { self.sessions[liveIdx].messages[msgIdx].prefillStatus = status }
        if let content {
            if appending {
                self.sessions[liveIdx].messages[msgIdx].content += content
            } else {
                self.sessions[liveIdx].messages[msgIdx].prefillStatus = nil
                self.sessions[liveIdx].messages[msgIdx].content = content
            }
        }
    }

    /// The message snapshot a local pre-flight summarizes and cuts: excludes
    /// transient UI rows, the step's own assistant placeholder, and hidden
    /// `isPromptOnly` relay rows (which `summarizeAndRewriteLocalHistory`
    /// carries forward verbatim via `messagesAdded`).
    nonisolated static func localPreflightSnapshot(
        messages: [ChatMessage],
        excludingMessageId: UUID?
    ) -> [ChatMessage] {
        messages.filter {
            $0.isTransient != true && $0.isPromptOnly != true && $0.id != excludingMessageId
        }
    }

    /// Composes the relaunched prompt after a local pre-flight compaction and
    /// decides which of this step's `relayedReports` it actually delivers.
    ///
    /// Pure and shared with `handleLocalContextPreflight` so the exact rebuild
    /// rule is executable in tests: reports recorded for the run are
    /// re-attached ONLY when their `[SUBAGENT_RESULT] id=` marker is in neither
    /// the rendered base prompt (which already carries start-of-turn
    /// `isPromptOnly` relay rows) nor this step's continuation suffix, and
    /// `deliverableReports` keeps only this step's reports whose marker
    /// survived into the final prompt.
    nonisolated static func rebuiltLocalPreflightPrompt(
        renderedPrompt: String,
        recordedReports: [String],
        relayedReports: [String],
        continuationSuffix: LocalContinuationSuffix?,
        modelConfig: ModelConfig?,
        modelSupportsThinking: Bool,
        thinkingEnabled: Bool,
        promptDialect: DeepSeekV41PromptDialect
    ) -> (prompt: String, deliverableReports: [String]) {
        let earlierReports = LocalPromptContinuation.reportsNotAlreadyPresent(
            recordedReports,
            inPrompt: renderedPrompt,
            suffixText: continuationSuffix?.text ?? ""
        )
        let prompt = LocalPromptContinuation.appendingContinuation(
            to: renderedPrompt,
            earlierReports: earlierReports,
            continuationSuffix: continuationSuffix,
            modelConfig: modelConfig,
            modelSupportsThinking: modelSupportsThinking,
            thinkingEnabled: thinkingEnabled,
            promptDialect: promptDialect
        )
        // Only reports whose marker actually survived into the relaunched
        // prompt may be marked delivered; anything else stays pending.
        let deliverable = LocalPromptContinuation.deliveredReports(relayedReports, in: prompt)
        return (prompt, deliverable)
    }

    /// Applies a terminal runner failure to its assistant placeholder row.
    ///
    /// A `.promptTooLong` refusal writes `failure.message` (which carries the
    /// actionable remedy text) into the message content so it persists in the
    /// transcript after the 6-second status pill dismisses — matching a
    /// launch-side refusal, and covering DeepSeek V4.1 whose prompt-length
    /// refusal happens in its runner rather than `launchTurn`. Other failure
    /// kinds keep their existing pill-only reporting. Always clears
    /// `prefillStatus` and `isThinking` on the target row. Returns true when
    /// the placeholder row was found and updated.
    @discardableResult
    nonisolated static func applyRunnerFailureToPlaceholder(
        _ failure: TurnFailure,
        messageId: UUID?,
        in messages: inout [ChatMessage]
    ) -> Bool {
        guard let messageId,
              let mIdx = messages.firstIndex(where: { $0.id == messageId }) else {
            return false
        }
        if failure.kind == .promptTooLong {
            messages[mIdx].content = failure.message
        }
        messages[mIdx].prefillStatus = nil
        messages[mIdx].isThinking = false
        return true
    }

    /// Runs the local context pre-flight as a FIRST-CLASS turn state.
    ///
    /// The pass parks the turn in `TurnStore` (`parkForPreflight`) with a
    /// `preflightToken`, keeps the turn's task handle on the record so
    /// `stopGeneration` cancels it, and registers the task in
    /// `deferredRelaunchTasks` so `cancelDeferredRelaunches` (model load, swap,
    /// ⌘↵ interrupt, session deletion, retention eviction) cancels it too.
    ///
    /// On Stop/cancellation (or when ownership/model identity is lost before
    /// relaunch), the standing park is ended and the step's assistant
    /// placeholder is cleared so `isGenerating` is false and the send gate
    /// allows a new send without a second Stop.
    ///
    /// Returns false when the pre-flight could not even start (summarizer
    /// unavailable, nothing evictable) so the caller falls through to the
    /// ordinary launch and its own refusal.
    @discardableResult
    private func handleLocalContextPreflight(
        sessionId: UUID,
        agentTurnId: UUID,
        promptTokens: Int,
        window: Int,
        messageId: UUID?,
        agentStep: Int,
        isInThinkingContinuation: Bool,
        forceSynthesis: Bool,
        relayedReports: [String],
        continuationSuffix: LocalContinuationSuffix?,
        slotCarry: TurnSlotClaim?,
        turnMode: AgentMode,
        runAgentTools: Bool,
        turnSampling: TurnSamplingSnapshot,
        sessionModelName: String?,
        modelSupportsThinking: Bool,
        thinkingEnabled: Bool,
        thinkingEffortLevel: ThinkingEffort?
    ) -> Bool {
        guard let sessionIdx = sessions.firstIndex(where: { $0.id == sessionId }) else { return false }
        let availability = AppleFoundationModelService.checkAvailability()
        guard case .ready = availability else {
            DiagLog.info(
                "local.preflight",
                "prompt \(promptTokens) of \(window) positions: cannot auto-compact — Apple Foundation Model unavailable (\(availability.statusText))"
            )
            return false
        }
        // Transient rows are UI progress, never conversation. Exclude the
        // step's own placeholder from the snapshot too: it is empty and has
        // nothing to summarize, and `kept` below carries the other rows.
        // Prompt-only relay rows are excluded from the compaction cut as well
        // (they are machinery for THIS turn, not user turns to summarize or
        // count against `keepRecentMessages`); `messagesAdded` carries them
        // forward verbatim so `renderLocalWeightsPrompt` still renders them.
        let all = Self.localPreflightSnapshot(
            messages: sessions[sessionIdx].messages,
            excludingMessageId: messageId
        )
        guard let plan = CloudCompactionBoundary.plan(
            messages: all,
            keepRecentMessages: 8
        ) else { return false }
        let evicted = plan.evicted
        let kept = plan.kept
        let evictedCount = ChatSession.compactableMessageCount(in: evicted)
        guard evictedCount >= 2 else { return false }
        let previousSummary = sessions[sessionIdx].rollingSummary
        let previousRecap = sessions[sessionIdx].recentWorkDigest
        let summaryInstructions = AppleFoundationModelService.compactionSummaryInstructions(focus: nil)
        let recapInstructions = AppleFoundationModelService.compactionRecapInstructions(focus: nil)
        let chunkBudget = AppleFoundationModelService.compactionChunkCharBudget(
            previousSummary: previousSummary,
            previousRecap: previousRecap,
            instructions: summaryInstructions,
            maximumResponseTokens: max(
                AppleFoundationModelService.compactionSummaryResponseTokens,
                AppleFoundationModelService.compactionRecapResponseTokens
            )
        )
        guard chunkBudget > 0 else { return false }
        let transcriptChunks = AppleFoundationModelService.buildCompactionTranscriptChunks(
            from: evicted,
            excludingMessageIds: [],
            charBudget: chunkBudget
        )
        guard !transcriptChunks.isEmpty else { return false }

        // The checkpoint this turn started on. Before relaunching we verify
        // the engine still holds THIS checkpoint (and this session still
        // expects it): a model switch, load, or cloud/AFM activation during
        // the summarizer pass must never receive a zombie relaunch.
        let expectedCheckpointPath = CompletionEngine.shared.loadedModelPath
        let expectedSessionModelPath = sessions[sessionIdx].selectedModelPath

        let progressId = UUID()
        sessions[sessionIdx].messages.append(ChatMessage(
            id: progressId,
            role: .system,
            content: "",
            prefillStatus: "🍎 Apple Foundation Model — summarizing \(evictedCount) messages…",
            isTransient: true
        ))
        let compactionRunId = beginManualCompaction(
            sessionId: sessionId,
            progressMessageId: progressId
        )
        retainRetentionProtection(sessionId)
        let compactionStatusId = showStatus(
            "🗂 Context is near this model's \(window.formatted())-position limit — compacting \(evictedCount) messages before continuing…",
            kind: .progress,
            sessionId: sessionId
        )
        let parkToken = turns.parkForPreflight(
            sessionId: sessionId,
            kind: .localWeights,
            runsAgentLoop: runAgentTools,
            sampling: turnSampling
        )
        if let messageId {
            localPreflightPlaceholderIds[sessionId] = messageId
        }
        publishSessionActivity(.preparing, sessionId: sessionId)
        slotCarry?.release()

        let relaunchKey = UUID()
        deferredRelaunchSessions[relaunchKey] = sessionId

        let compactionTask = Task { @MainActor in
            var handedOff = false
            defer {
                self.deferredRelaunchTasks[relaunchKey] = nil
                self.deferredRelaunchSessions[relaunchKey] = nil
                // Clear only OUR placeholder tracking: a cancelled pass can
                // unwind after the next send has already parked a new pre-flight
                // under the same session id.
                if self.localPreflightPlaceholderIds[sessionId] == messageId {
                    self.localPreflightPlaceholderIds[sessionId] = nil
                }
                self.finishManualCompaction(sessionId: sessionId, runId: compactionRunId)
                self.releaseRetentionProtection(sessionId)
                self.clearStatus(ifIdentity: compactionStatusId)
                if !handedOff {
                    // Abandoned pre-flight (Stop, cancellation, model switch,
                    // deleted session, failed compaction): end the standing
                    // park/record and clear the empty assistant placeholder so
                    // the chat is not stuck spinning with a shut send gate.
                    //
                    // Only when this park is still the session's: Stop hands
                    // the session to the next send immediately, while this task
                    // may still be suspended in the Apple Foundation Model call.
                    // Touching the session then would wipe the NEW turn's
                    // tracked placeholder id and remove its sidebar activity row
                    // (later `setPhase` calls no-op on a missing entry).
                    let stillOwnsPark = self.turns.record(sessionId)?.preflightToken == parkToken
                    self.endPark(sessionId: sessionId, token: parkToken)
                    // Clearing OUR OWN captured placeholder id is always safe
                    // (ids are unique); the session-wide activity end is not,
                    // and belongs only to the turn that still owns the session.
                    self.clearThinkingPlaceholder(sessionId: sessionId, messageId: messageId)
                    if stillOwnsPark {
                        self.endTurn(sessionId)
                        self.activityRegistry.end(sessionId: sessionId)
                    }
                    self.pruneLocalTurnState()
                }
            }

            let didCompact = await self.summarizeAndRewriteLocalHistory(
                sessionId: sessionId,
                progressId: progressId,
                snapshot: all,
                kept: kept,
                evictedCount: evictedCount,
                previousSummary: previousSummary,
                previousRecap: previousRecap,
                summaryInstructions: summaryInstructions,
                recapInstructions: recapInstructions,
                transcriptChunks: transcriptChunks,
                isStillOwner: {
                    // Ours while no NEWER turn has taken the session: Stop
                    // ends this park (record nil) before the task unwinds, so
                    // a nil record with no successor's placeholder tracked is
                    // still our stop to report; a successor's record or its
                    // own tracked placeholder means the notice must stay off.
                    if let record = self.turns.record(sessionId) {
                        return record.preflightToken == parkToken
                    }
                    if let tracked = self.localPreflightPlaceholderIds[sessionId],
                       tracked != messageId {
                        return false
                    }
                    return true
                }
            )
            // Cancellation / ownership / model-identity gates before ANY
            // relaunch. A failed compaction also stops here (one clear outcome,
            // already reported by `summarizeAndRewriteLocalHistory`) rather
            // than relaunching into a guaranteed refusal and overwriting it.
            guard didCompact, !Task.isCancelled else { return }
            guard self.sessions.contains(where: { $0.id == sessionId }) else { return }
            guard self.turns.record(sessionId)?.preflightToken == parkToken else { return }
            let currentEnginePath = CompletionEngine.shared.loadedModelPath
            guard Self.modelPathsMatch(currentEnginePath, expectedCheckpointPath),
                  Self.modelPathsMatch(self.activeLoadedModelPath, expectedCheckpointPath),
                  !self.isLoadingModel else {
                self.showStatus(
                    "⏹ Model changed during context compaction — the turn was not relaunched. Send again to run on the new model.",
                    sessionId: sessionId
                )
                return
            }
            if let expectedSessionModelPath,
               let liveSession = self.sessions.first(where: { $0.id == sessionId }),
               let livePath = liveSession.selectedModelPath,
               !Self.modelPathsMatch(livePath, expectedSessionModelPath),
               !Self.modelPathsMatch(livePath, currentEnginePath) {
                self.showStatus(
                    "⏹ Model selection changed during context compaction — the turn was not relaunched.",
                    sessionId: sessionId
                )
                return
            }

            guard let liveIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) else { return }
            let rendered = self.renderLocalWeightsPrompt(
                sessionIndex: liveIdx,
                sessionMode: turnMode,
                sendRunsAgentLoop: runAgentTools,
                sessionModelName: sessionModelName,
                modelSupportsThinking: modelSupportsThinking,
                thinkingEnabled: thinkingEnabled,
                thinkingEffortLevel: thinkingEffortLevel,
                excludingMessageId: messageId,
                userSystemPrompt: turnSampling.systemPrompt
            )
            let rebuildConfig = self.modelConfig
            let rebuildDialect = CompletionEngine.shared.promptDialect
            // Mid-run / end-of-run relay reports delivered on earlier steps
            // never live in `ChatSession.messages` (they were spliced into the
            // live prompt as continuation-only text), so a rebuild would drop
            // them without ever summarizing them. Start-of-turn reports DO live
            // in a hidden `isPromptOnly` row that `renderLocalWeightsPrompt`
            // already renders into `rendered.prompt`. Re-attach only reports
            // present in NEITHER the rendered base prompt NOR this step's own
            // suffix, then apply this step's continuation suffix on top.
            let rebuild = Self.rebuiltLocalPreflightPrompt(
                renderedPrompt: rendered.prompt,
                recordedReports: self.localTurnRelayReports[agentTurnId] ?? [],
                relayedReports: relayedReports,
                continuationSuffix: continuationSuffix,
                modelConfig: rebuildConfig,
                modelSupportsThinking: modelSupportsThinking,
                thinkingEnabled: thinkingEnabled,
                promptDialect: rebuildDialect
            )
            let rebuiltPrompt = rebuild.prompt
            let deliverableReports = rebuild.deliverableReports

            self.showStatus(
                "🗂 Compacted \(evictedCount) messages to fit this model's \(window.formatted())-position context — continuing.",
                sessionId: sessionId
            )

            // Leave the pre-flight park STANDING for the relaunch (the same
            // hand-off the slot-wait park uses): `startAutoregressiveGeneration`
            // reads `turns.sampling(for:)` and `turns.toolSet(for:)` off the
            // standing record so the relaunched step keeps the turn's original
            // sampling profile and loaded tool set, and `turns.begin` replaces
            // the park atomically at launch. There is no `await` between this
            // ownership check and the call, so a Stop cannot interleave.
            guard !Task.isCancelled,
                  self.turns.record(sessionId)?.preflightToken == parkToken else { return }
            let launched = self.startAutoregressiveGeneration(
                customPrompt: rebuiltPrompt,
                promptTokens: nil,
                images: rendered.images,
                sessionId: sessionId,
                messageId: messageId,
                agentStep: agentStep,
                isInThinkingContinuation: isInThinkingContinuation,
                forceSynthesis: forceSynthesis,
                relayedReports: deliverableReports,
                // Never pre-flight twice on the same rebuilt prompt: if it
                // still does not fit, the engine's own actionable refusal is
                // reported once.
                skipContextPreflight: true,
                preflightContinuationSuffix: continuationSuffix,
                preservingTurnIdentity: true
            )
            if launched {
                // `startAutoregressiveGeneration` either launched a real turn
                // (`turns.begin` replaced the park) or parked it in a slot
                // wait (`turns.park` replaced it with a new parkToken): either
                // way the new owner manages the placeholder. Only when the
                // pre-flight park STILL stands (an early return before
                // `turns.begin`/`park` that did not call `endTurn`) do we end
                // it and clear the placeholder here.
                if self.turns.record(sessionId)?.preflightToken == parkToken {
                    self.endPark(sessionId: sessionId, token: parkToken)
                    self.clearThinkingPlaceholder(sessionId: sessionId, messageId: messageId)
                    self.activityRegistry.end(sessionId: sessionId)
                }
            } else {
                // Refused before `turns.begin`: `endTurn` inside
                // `startAutoregressiveGeneration` already removed the record,
                // or the record is still our park — clear it either way.
                self.endPark(sessionId: sessionId, token: parkToken)
                self.clearThinkingPlaceholder(sessionId: sessionId, messageId: messageId)
            }
            handedOff = true
        }
        turns.setPreflightTask(compactionTask, for: sessionId, token: parkToken)
        deferredRelaunchTasks[relaunchKey] = compactionTask
        attachManualCompaction(compactionTask, sessionId: sessionId, runId: compactionRunId)
        return true
    }

    // MARK: - Cloud compaction

    /// What one cloud compaction did: whether the history was rewritten, what
    /// the summarizer requests cost, the tokens they billed, and why nothing
    /// happened when nothing did. Spend and tokens are reported even when the
    /// pass fails, because the provider billed every request that did run; the
    /// run's summary line adds them so its cost and its token totals describe
    /// the same set of requests.
    private struct CloudCompactionOutcome {
        let didCompact: Bool
        let cost: Double
        let promptTokens: Int
        let cachedTokens: Int
        let completionTokens: Int
        let wasEstimated: Bool
        let failure: CloudCompactionFailure?

        static func failed(_ reason: CloudCompactionFailure) -> CloudCompactionOutcome {
            CloudCompactionOutcome(
                didCompact: false,
                cost: 0,
                promptTokens: 0,
                cachedTokens: 0,
                completionTokens: 0,
                wasEstimated: false,
                failure: reason
            )
        }
    }

    /// Summarizes a cloud conversation's older half with the ACTIVE provider
    /// model and rewrites the session in place.
    ///
    /// This is the cloud counterpart of `runManualCompact`, and it exists for
    /// two reasons the on-device summarizer cannot serve: a cloud-only Mac has
    /// no Apple Intelligence to summarize with, and a long agent turn needs a
    /// compaction it can run BETWEEN steps without destroying the assistant
    /// placeholder the turn is streaming into.
    ///
    /// `keepRecentMessages` is where those two callers differ. Auto-compaction
    /// keeps a tail (moved back to a user turn, so a tool exchange is never
    /// split across the boundary); `/compact` keeps nothing, matching the
    /// on-device command's "fold the whole conversation" contract. `focus` is
    /// the `/compact <focus>` steer and applies only to the manual command.
    /// `excludingMessageIds` names the caller's transient progress bubble,
    /// which is UI rather than conversation and must not be carried into the
    /// rewritten history.
    ///
    /// Returns a failed outcome and leaves the conversation untouched on any
    /// failure: a half-rewritten history is worse than no compaction.
    @discardableResult
    private func compactCloudHistory(
        sessionId: UUID,
        provider: CloudProvider,
        providerModelId: String,
        window: Int?,
        keepRecentMessages: Int,
        focus: String? = nil,
        excludingMessageIds: Set<UUID> = [],
        onProgress: ((String) -> Void)? = nil
    ) async -> CloudCompactionOutcome {
        guard let startIdx = sessions.firstIndex(where: { $0.id == sessionId }) else {
            return .failed(.conversationUnavailable)
        }
        // Transient rows are UI progress (the bubble this pass draws into),
        // never conversation. Counting them would shift the
        // `keepRecentMessages` cut by one and offer a row the user never saw
        // for summarising.
        let all = sessions[startIdx].messages.filter { $0.isTransient != true }
        guard all.count > 2 else { return .failed(.conversationTooShort) }

        // A message boundary is a safe cut: a tool exchange is emitted from one
        // assistant message, so a call can never be separated from its result.
        // The tail starts at a user turn when that cut evicts conversation, at
        // the requested cut when the conversation is a single agent run, and
        // keeps that run's question when the cut would otherwise leave the
        // request opening with an assistant turn.
        guard let plan = CloudCompactionBoundary.plan(
            messages: all,
            keepRecentMessages: keepRecentMessages
        ) else { return .failed(.nothingToEvict) }
        let evicted = plan.evicted
        let kept = plan.kept
        let evictedCount = ChatSession.compactableMessageCount(in: evicted)
        guard evictedCount >= 2 else { return .failed(.nothingToEvict) }

        let client: CloudChatClient
        switch CloudChatClient.makeStoredResult(provider: provider) {
        case .success(let ready):
            client = ready
        case .failure(let missing):
            return .failed(.noCredential(missing.localizedDescription))
        }

        let summaryInstructions = AppleFoundationModelService.compactionSummaryInstructions(focus: focus)
        let recapInstructions = AppleFoundationModelService.compactionRecapInstructions(focus: focus)
        let sessionKey = CloudSessionKey.hashed(sessionId)
        // Scales with the chunk: a fixed cap is too small for a third-of-window
        // chunk, and a summary cut off at the limit is billed and then refused.
        // Built through the budget type so the cap can only come from the same
        // window this pass was priced against.
        //
        // The window and the reply cap are in PROVIDER tokens; the chunk budget
        // is in characters. The learned `promptScale` is the factor between
        // them, so the pass is sized with the same calibration the header and
        // the pre-flight use — without it a third of the window was 34.5% of it
        // at a scale of 1.047, and the reply reserve was under-counted by the
        // same factor.
        let calibration = CloudContextCalibrationStore.calibration(
            providerId: provider.id,
            modelId: providerModelId
        )
        // A published `maxOutput` cap bounds `max_tokens` up front; without it
        // a reasoning-sized budget can exceed a gateway's output ceiling and
        // draw a 400 before the summary starts.
        let outputLimit = CloudContextPolicy.observedLimit(
            forModelId: providerModelId,
            providerId: provider.id
        )?.maxOutput
        var knownOutputLimit = outputLimit
        let summarizerBudget = CloudSummarizerBudget(
            window: window,
            calibration: calibration,
            outputLimit: outputLimit
        )
        var mergedSummary = sessions[startIdx].rollingSummary
        var mergedRecap = sessions[startIdx].recentWorkDigest
        let reservingInstructions = summaryInstructions.count >= recapInstructions.count
            ? summaryInstructions
            : recapInstructions
        let chunkBudget = CloudContextPolicy.chunkCharacterBudget(
            window: window,
            previousSummary: mergedSummary,
            previousRecap: mergedRecap,
            instructions: reservingInstructions,
            responseTokens: summarizerBudget.maxTokens,
            calibration: calibration
        )
        guard chunkBudget > 0 else {
            return .failed(.digestExceedsWindow)
        }

        let chunks = AppleFoundationModelService.buildCompactionTranscriptChunks(
            from: evicted,
            excludingMessageIds: [],
            charBudget: chunkBudget
        )
        guard let recentChunk = chunks.last else { return .failed(.noTranscript) }
        let pricing = CloudPricingStore.pricing(
            forModel: providerModelId,
            providerId: provider.id
        )
        // The summarizer requests this pass spent, accumulated by the same
        // rules the run's own totals use. Every exit settles them against the
        // live session, which is why the cost is charged here and the token
        // columns travel in the outcome.
        var summarizerTotals = CloudRunTotals()
        func finish(_ failure: CloudCompactionFailure?) -> CloudCompactionOutcome {
            if let cost = summarizerTotals.cost, cost > 0,
               let liveIdx = sessions.firstIndex(where: { $0.id == sessionId }) {
                sessions[liveIdx].cumulativeCost = (sessions[liveIdx].cumulativeCost ?? 0) + cost
            }
            return CloudCompactionOutcome(
                didCompact: failure == nil,
                cost: summarizerTotals.cost ?? 0,
                promptTokens: summarizerTotals.promptTokens,
                cachedTokens: summarizerTotals.cachedTokens,
                completionTokens: summarizerTotals.outputTokens,
                wasEstimated: summarizerTotals.wasEstimated,
                failure: failure
            )
        }
        func charge(_ completion: CloudTextCompletion, estimatedPromptTokens: Int) {
            // A pass that reported no usage still ran and still billed: the
            // app's own estimate keeps the pass's token figures covering the
            // same requests as its cost, and `(est.)` says so.
            summarizerTotals.add(
                usage: completion.usage,
                estimatedPromptTokens: estimatedPromptTokens,
                estimatedOutputTokens: AppleFoundationModelService.recordedOutputTokenCount(
                    for: completion.text
                ),
                cost: completion.usage.flatMap { pricing?.cost(for: $0) }
            )
        }
        // A summarizer request that was sent and did not return a clean
        // completion — cancelled mid-stream, cut off, or failed on the wire —
        // was still billed for its prompt. Measured columns from a usage block
        // that arrived before the interruption are kept; missing columns fall
        // back to the app's own estimate and mark the run `(est.)`.
        func chargeInterruptedRequest(
            estimatedPromptTokens: Int,
            reportedUsage: CloudUsage?,
            generatedText: String = ""
        ) {
            let estimatedOutputTokens = AppleFoundationModelService.recordedOutputTokenCount(
                for: generatedText
            )
            let one = CloudTurnReport(
                usage: reportedUsage,
                estimatedPromptTokens: estimatedPromptTokens,
                outputTokens: estimatedOutputTokens,
                cost: nil
            )
            let prompt = one.promptTokens ?? 0
            let cost = pricing?.cost(for: CloudUsage(
                promptTokens: prompt,
                completionTokens: one.outputTokens,
                cachedTokens: one.cachedTokens,
                cacheWriteTokens: reportedUsage?.cacheWriteTokens
            ))
            summarizerTotals.add(
                promptTokens: prompt,
                cachedTokens: one.cachedTokens,
                outputTokens: one.outputTokens,
                cost: cost,
                estimated: one.wasEstimated
            )
        }
        // A compaction pass runs for minutes, and deleting the conversation
        // while one is in flight is not a Stop: nothing cancels the task. Left
        // unchecked, the remaining passes ran, were billed, and could not be
        // recorded because `finish` has no live session to charge. Checked
        // beside every cancellation point, because each one precedes a request.
        func requireLiveConversation() throws {
            guard sessions.contains(where: { $0.id == sessionId }) else {
                throw CloudCompactionFailure.conversationUnavailable
            }
        }
        // Runs one summarizer pass and settles its billing from each attempt's
        // receipt so a cancelled or interrupted pass neither charges an
        // unsent/4xx refusal nor drops usage that raced cancellation. A 400/422
        // refusing `max_tokens` earns ONE lower-budget retry on a fresh receipt.
        func runSummarizerPass(system: String, prompt: String) async throws -> CloudTextCompletion {
            // Checked BEFORE the request: a Stop that arrived while the history
            // was being chunked must not spend one more billed summarizer pass.
            // Nothing has been sent at this point, so throwing here is also the
            // reason nothing is charged for it.
            try Task.checkCancellation()
            // A cancelled task is a Stop; a DELETED conversation is not, and
            // without this check its remaining passes kept running and being
            // billed against a session that no longer exists to record them.
            try requireLiveConversation()
            let estimatedPromptTokens = CloudMessageAssembler.approximatePromptTokens(
                system: system,
                messages: [CloudChatMessage(role: "user", content: prompt)]
            )
            // Rebuilt from `knownOutputLimit` so a cap learned during an earlier
            // pass in this same compaction bounds later passes up front.
            var currentBudget = CloudSummarizerBudget(
                window: window,
                calibration: calibration,
                outputLimit: knownOutputLimit
            )
            for attempt in 0..<2 {
                // A fresh receipt per attempt: attempt 1's `spent: false` must
                // never mask attempt 2's billing (or vice versa).
                let passReceipt = CloudTurnReceipt()
                do {
                    let completion = try await client.completeText(
                        model: providerModelId,
                        systemPrompt: system,
                        userPrompt: prompt,
                        budget: currentBudget,
                        sessionKey: sessionKey,
                        reasoningEffort: "high",
                        receipt: passReceipt
                    )
                    charge(completion, estimatedPromptTokens: estimatedPromptTokens)
                    return completion
                } catch {
                    var recovery: (maxTokens: Int, publishedLimit: Int?)?
                    if attempt == 0,
                       let failure = error as? CloudTurnFailure,
                       case .httpStatus(let code, let summary) = failure,
                       code == 400 || code == 422 {
                        recovery = CloudContextPolicy.summaryBudgetRecovery(
                            afterRejectionOf: currentBudget.maxTokens,
                            window: window,
                            outputLimit: knownOutputLimit,
                            body: summary
                        )
                    }
                    if let recovery {
                        // A 400/422 sets `spent: false` on the receipt, so the
                        // refused attempt is unbilled and is not charged. Guard
                        // on that anyway: an unexpected billed classification
                        // is settled through the interrupted-request path
                        // before retrying so the retry cannot hide its spend.
                        if passReceipt.spentRequest == true || passReceipt.result != nil {
                            if let recorded = passReceipt.result {
                                chargeInterruptedRequest(
                                    estimatedPromptTokens: estimatedPromptTokens,
                                    reportedUsage: recorded.usage,
                                    generatedText: recorded.text
                                )
                            } else {
                                chargeInterruptedRequest(
                                    estimatedPromptTokens: estimatedPromptTokens,
                                    reportedUsage: nil
                                )
                            }
                        }
                        if let published = recovery.publishedLimit {
                            CloudContextPolicy.recordObservedOutputLimit(
                                published,
                                forModelId: providerModelId,
                                providerId: provider.id
                            )
                            knownOutputLimit = min(knownOutputLimit ?? published, published)
                        }
                        currentBudget = currentBudget.withMaxTokens(recovery.maxTokens)
                        // The refused round trip suspended; Stop or deletion
                        // may have arrived while it was in flight.
                        try Task.checkCancellation()
                        try requireLiveConversation()
                        continue
                    }
                    if let recorded = passReceipt.result {
                        chargeInterruptedRequest(
                            estimatedPromptTokens: estimatedPromptTokens,
                            reportedUsage: recorded.usage,
                            generatedText: recorded.text
                        )
                    } else {
                        // The receipt preserves pre-send/4xx classifications even
                        // when `CancellationError` swallowed the failure event.
                        let spent = passReceipt.failure?.spentRequest
                            ?? passReceipt.spentRequest
                            ?? CloudTurnFailure.spentRequest(for: error)
                        if spent {
                            chargeInterruptedRequest(
                                estimatedPromptTokens: estimatedPromptTokens,
                                reportedUsage: nil
                            )
                        }
                    }
                    throw error
                }
            }
            throw CloudTurnFailure.invalidResponse(
                "The summarizer pass ended without producing a completion."
            )
        }
        // One summarizer pass that may replace messages. A summary cut off at
        // the output limit is refused rather than committed: the messages it
        // was going to replace are deleted permanently, and the text that
        // would take their place never covered the end of the chunk.
        func summarize(system: String, prompt: String) async throws -> String {
            let completion = try await runSummarizerPass(system: system, prompt: prompt)
            // The destructive decision lives in `CloudCompactionGate` so it is
            // testable: a summary that is empty or did not finish cleanly must
            // not replace the messages it was written from.
            if let refusal = CloudCompactionGate.refusal(for: completion) {
                throw refusal
            }
            return completion.text
        }

        do {
            let olderChunkCount = max(0, chunks.count - 1)
            for (offset, chunk) in chunks.dropLast().enumerated() {
                onProgress?("🗂 \(provider.displayName) — folding older history into the summary (part \(offset + 1) of \(olderChunkCount))…")
                mergedSummary = try await summarize(
                    system: summaryInstructions,
                    prompt: AppleFoundationModelService.compactionPrompt(
                        previousSummary: mergedSummary,
                        previousRecap: mergedRecap,
                        evictedTranscript: chunk
                    )
                )
                // The recap describes work older than the newest chunk, and it
                // has just been folded into the summary; the pass at the end
                // writes a fresh one.
                mergedRecap = nil
            }

            onProgress?("🗂 \(provider.displayName) — writing the summary…")
            let summaryText = try await summarize(
                system: summaryInstructions,
                prompt: AppleFoundationModelService.compactionPrompt(
                    previousSummary: mergedSummary,
                    previousRecap: mergedRecap,
                    evictedTranscript: recentChunk
                )
            )

            let recapPrompt = "Conversation excerpt, oldest messages first — the most recent work last:\n\n\(recentChunk)"
            onProgress?("🗂 \(provider.displayName) — capturing the detailed recap…")
            let recap = try await runSummarizerPass(system: recapInstructions, prompt: recapPrompt)
            // The recap supplements a complete summary rather than replacing
            // anything, so a truncated one costs detail and nothing else; the
            // next compaction asks for a fresh one.

            // Cancellation is checked LAST, immediately before the rewrite: a
            // Stop during any pass must leave the history it was about to
            // replace exactly as it was.
            try Task.checkCancellation()
            // Re-resolve by identity: the user may have switched chats, and a
            // retention sweep may have removed this conversation, while the
            // provider was summarizing.
            guard let liveIdx = sessions.firstIndex(where: { $0.id == sessionId }) else {
                return finish(.conversationUnavailable)
            }
            // A multi-pass compaction runs for minutes, and the transcript is
            // rewritten from the snapshot taken before the first pass. Rows
            // appended since then (a `/plan` notice, a command's report) are
            // newer than everything summarized, so they follow the kept tail
            // rather than being deleted by the rewrite; the caller's progress
            // bubble is the one row that must NOT follow it, because the
            // rewrite replaces it with the digest card.
            let carried = ChatSession.messagesAdded(
                to: sessions[liveIdx].messages,
                since: all,
                excluding: excludingMessageIds
            )
            // The tail is a snapshot too, and a row deleted while the passes
            // ran must stay deleted: writing `kept` back unconditionally
            // resurrected a message the user had removed from the transcript.
            let survivingKept = ChatSession.stillPresent(kept, in: sessions[liveIdx].messages)
            sessions[liveIdx].rollingSummary = summaryText
            sessions[liveIdx].recentWorkDigest = recap.text.isEmpty ? nil : recap.text
            sessions[liveIdx].messages = ChatSession.compactedHistory(
                summary: summaryText,
                recap: recap.text.isEmpty ? nil : recap.text,
                evictedMessageCount: evictedCount,
                modelLabel: provider.displayName
            ) + survivingKept + carried
            // The context the odometer counted is gone; the next send seeds a
            // fresh total from the compacted prompt.
            sessions[liveIdx].cumulativeTokenCount = nil
            // The token prefix changed: a pinned KV state for this conversation
            // no longer matches. One full re-prefill is the cost of compaction.
            PrefixCacheManager.shared.invalidate(sessionId: sessionId)
            return finish(nil)
        } catch let reason as CloudCompactionFailure {
            return finish(reason)
        } catch is CancellationError {
            return finish(.cancelled)
        } catch {
            print("☁️ [COMPACT] cloud compaction failed: \(error.localizedDescription)")
            // Whether this pass was billed travels with the outcome: the chat
            // surface says "the pass was billed" only when a request the
            // provider processed failed, not when it refused one.
            return finish(CloudCompactionFailure.fromProviderError(error))
        }
    }

    /// An automatic compaction with the same visible progress a `/compact` pass
    /// shows. Both in-run call sites suspend for minutes inside the summarizer
    /// while the turn stays active; a status line alone left the conversation
    /// looking frozen, so a transient bubble marks where the rewritten history
    /// will land and is retitled as each pass starts. It is removed before the
    /// caller assembles its next request.
    private func compactCloudHistoryWithProgress(
        sessionId: UUID,
        provider: CloudProvider,
        providerModelId: String,
        window: Int?,
        keepRecentMessages: Int
    ) async -> CloudCompactionOutcome {
        let progressId = UUID()
        if let idx = sessions.firstIndex(where: { $0.id == sessionId }) {
            sessions[idx].messages.append(ChatMessage(
                id: progressId,
                role: .system,
                content: "",
                prefillStatus: "🗂 \(provider.displayName): compacting older history…",
                isTransient: true
            ))
        }
        let outcome = await compactCloudHistory(
            sessionId: sessionId,
            provider: provider,
            providerModelId: providerModelId,
            window: window,
            keepRecentMessages: keepRecentMessages,
            excludingMessageIds: [progressId],
            onProgress: { text in
                guard let liveIdx = self.sessions.firstIndex(where: { $0.id == sessionId }),
                      let msgIdx = self.sessions[liveIdx].messages.firstIndex(where: { $0.id == progressId })
                else { return }
                self.sessions[liveIdx].messages[msgIdx].prefillStatus = text
            }
        )
        if let liveIdx = sessions.firstIndex(where: { $0.id == sessionId }) {
            sessions[liveIdx].messages.removeAll { $0.id == progressId }
        }
        return outcome
    }

    /// `/compact` for a cloud conversation. The provider model that is already
    /// answering the chat does the summarizing, so the command works with no
    /// on-device system model present.
    private func runManualCloudCompact(
        sessionId: UUID,
        provider: CloudProvider,
        providerModelId: String,
        focus: String?
    ) -> Bool {
        // A multi-pass compaction runs for minutes, and a status pill alone
        // leaves the conversation looking frozen. Mirror the on-device path:
        // a transient bubble where the rewrite will land, retitled as each
        // pass starts, and taken down by the defer when the pass ends.
        let progressId = UUID()
        if let idx = sessions.firstIndex(where: { $0.id == sessionId }) {
            sessions[idx].messages.append(ChatMessage(
                id: progressId,
                role: .system,
                content: "",
                prefillStatus: "🗂 \(provider.displayName) — summarizing the conversation…",
                isTransient: true
            ))
        }
        let compactionRunId = beginManualCompaction(
            sessionId: sessionId,
            progressMessageId: progressId
        )
        retainRetentionProtection(sessionId)
        let compactionStatusId = showStatus(
            "🗂 \(provider.displayName) — compacting this conversation…",
            kind: .progress,
            sessionId: sessionId
        )
        let compactionTask = Task { @MainActor in
            defer {
                self.finishManualCompaction(sessionId: sessionId, runId: compactionRunId)
                // The history rewrite drops the bubble on success; every other
                // outcome leaves it behind, so take it down before the next
                // body evaluation can paint an empty progress row.
                if let liveIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) {
                    self.sessions[liveIdx].messages.removeAll { $0.id == progressId }
                }
                self.releaseRetentionProtection(sessionId)
                self.clearStatus(ifIdentity: compactionStatusId)
            }
            @MainActor func updateProgressStatus(_ text: String) {
                guard let liveIdx = self.sessions.firstIndex(where: { $0.id == sessionId }),
                      let msgIdx = self.sessions[liveIdx].messages.firstIndex(where: { $0.id == progressId })
                else { return }
                self.sessions[liveIdx].messages[msgIdx].prefillStatus = text
            }
            // The same id-based lookup the chat header uses: resolving through
            // `registeredSpecs` falls back to the global window when the
            // conversation's model was never registered, which made /compact
            // size its chunks for a different ceiling than the header showed.
            let window = CloudContextPolicy.window(
                forModelId: providerModelId,
                providerId: provider.id
            )
            let outcome = await self.compactCloudHistory(
                sessionId: sessionId,
                provider: provider,
                providerModelId: providerModelId,
                window: window,
                keepRecentMessages: 0,
                focus: focus,
                excludingMessageIds: [progressId],
                onProgress: updateProgressStatus
            )
            if outcome.didCompact {
                let spend = outcome.cost > 0
                    ? " Summarizing cost \(CloudPricingStore.formatted(outcome.cost))."
                    : ""
                self.showStatus(
                    "🗂 Compacted this conversation with \(provider.displayName). The summary stays at the top of the chat.\(spend)",
                    sessionId: sessionId
                )
            } else if outcome.failure == .cancelled {
                // Stop is an outcome the user asked for, not a fault, and the
                // history it interrupted was never touched. Any pass that did
                // run was still billed, so its cost is printed here rather
                // than disappearing with the cancelled outcome.
                let spend = outcome.cost > 0
                    ? " Summarizing cost \(CloudPricingStore.formatted(outcome.cost))."
                    : ""
                let notice = "⏹ Compaction stopped — the conversation was left unchanged." + spend
                self.showStatus(notice, sessionId: sessionId)
                if let liveIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) {
                    self.sessions[liveIdx].messages.append(ChatMessage(role: .system, content: notice))
                }
            } else {
                // Every refusal names its own cause: a missing key, a chat with
                // nothing evictable and an empty summary are not the provider
                // failing to summarize, and each has a different next step.
                var notice = outcome.failure?.notice(providerName: provider.displayName)
                    ?? "⚠️ Cloud compaction failed — the conversation was left unchanged."
                // The automatic path says when a failed pass was billed; the
                // manual one said nothing, so a paid summary that left the
                // history alone looked identical to a refusal that never sent
                // a request. The cost is only known when a price is recorded,
                // but the FACT is known either way.
                if outcome.failure?.spentRequest == true {
                    notice += outcome.cost > 0
                        ? " The pass was billed \(CloudPricingStore.formatted(outcome.cost))."
                        : " The pass was billed."
                }
                if let liveIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) {
                    self.sessions[liveIdx].messages.append(ChatMessage(
                        role: .system,
                        content: notice
                    ))
                }
                self.showStatus(notice, sessionId: sessionId)
            }
        }
        attachManualCompaction(compactionTask, sessionId: sessionId, runId: compactionRunId)
        return true
    }

    // MARK: - Manual compaction state

    /// Registers a pass before its first await, so the composer's per-session
    /// gate and Stop control can see it from the runloop turn that accepted the
    /// command. Returns the run identity the pass uses to clear it.
    private func beginManualCompaction(sessionId: UUID, progressMessageId: UUID) -> UUID {
        let runId = UUID()
        manualCompactions[sessionId] = ManualCompaction(
            id: runId,
            progressMessageId: progressMessageId
        )
        return runId
    }

    private func attachManualCompaction(_ task: Task<Void, Never>, sessionId: UUID, runId: UUID) {
        guard var run = manualCompactions[sessionId], run.id == runId else { return }
        run.task = task
        manualCompactions[sessionId] = run
    }

    /// Clears the entry only when it still belongs to this run: a superseded
    /// pass must not reopen a gate a newer pass holds.
    private func finishManualCompaction(sessionId: UUID, runId: UUID) {
        guard manualCompactions[sessionId]?.id == runId else { return }
        manualCompactions.removeValue(forKey: sessionId)
    }

    /// Dispatches a composer slash command as an app action, independent of any
    /// model-load or generation gate. Returns nil when `text` is not a
    /// recognized command, so the caller falls through to an ordinary chat
    /// turn. Shared by the plain send path and the immediate-send path so
    /// Cmd-Return and queued "Send Now" reach `/compact` without loading weights
    /// or being refused by an unrelated load.
    private func dispatchChatCommand(_ text: String, sessionId explicitSessionId: UUID?) -> Bool? {
        guard let command = ChatCommand.parse(text) else { return nil }
        guard let cmdSessionId = explicitSessionId ?? selectedSessionId ?? sessions.first?.id,
              let cmdSessionIdx = sessions.firstIndex(where: { $0.id == cmdSessionId }) else { return false }
        // Only `/compact` collides with a running compaction. A mode change is
        // local conversation state — no turn is running — so `/plan` was being
        // refused with a message about a different command.
        if manualCompactions[cmdSessionId] != nil, case .compact = command {
            let note = "⚠️ A compaction is already running — try /compact again once it finishes."
            sessions[cmdSessionIdx].messages.append(ChatMessage(role: .system, content: note))
            return true
        }
        return handleChatCommand(command, sessionIndex: cmdSessionIdx, sessionId: cmdSessionId)
    }

    /// Shared refusal for a slash command that was staged with images.
    private static let slashCommandWithImagesMessage = "⚠️ Slash commands cannot carry images. Remove the attachment, or send the image as a normal message."

    /// Composer entry point for image input: persists the prepared images and
    /// hands the send its refs. Kept separate from the core send so a failed
    /// store write keeps the draft instead of sending text whose picture the
    /// user believes travelled with it.
    private func handleSendMessage(
        _ text: String,
        preparedImages: [PreparedImage],
        sessionId explicitSessionId: UUID? = nil,
        announcesEngineBusy: Bool = true
    ) -> Bool {
        guard !preparedImages.isEmpty else {
            return handleSendMessage(text, sessionId: explicitSessionId, announcesEngineBusy: announcesEngineBusy)
        }
        guard preparedImages.count <= ImageAttachmentPreparer.maxImagesPerMessage else {
            let err = ImageAttachmentError.tooManyImages(limit: ImageAttachmentPreparer.maxImagesPerMessage)
                .errorDescription ?? "Too many images."
            showStatus(err, kind: .warning)
            return false
        }
        guard let targetId = explicitSessionId ?? selectedSessionId ?? sessions.first?.id,
              let targetIdx = sessions.firstIndex(where: { $0.id == targetId }) else { return false }
        // Checked here as well as in the interrupt/queue entry points because this
        // wrapper is what actually writes bytes: a command must be refused before
        // anything lands on disk, or the composer clears its chips on `accepted`
        // and the picture disappears without a message.
        if ChatCommand.parse(text) != nil {
            let err = Self.slashCommandWithImagesMessage
            showStatus(err, kind: .warning)
            return false
        }
        guard supportsVision(for: sessions[targetIdx]) else {
            let err = "⚠️ " + ImageAttachmentMessages.cannotSeeImagesSend(
                modelName: modelDisplayName(for: sessions[targetIdx])
            )
            showStatus(err, kind: .warning)
            return false
        }
        let refs = preparedImages.compactMap { ImageAttachmentStore.shared.write($0, sessionId: targetId) }
        guard refs.count == preparedImages.count else {
            ImageAttachmentStore.shared.remove(refs)
            let err = "⚠️ Could not save the attached image(s) — the draft was kept so nothing is lost."
            showStatus(err, kind: .warning)
            return false
        }
        let accepted = handleSendMessage(
            text,
            attachmentRefs: refs,
            sessionId: explicitSessionId,
            announcesEngineBusy: announcesEngineBusy
        )
        if !accepted {
            // A refused send (another turn running, model load in flight) wrote
            // bytes that no message references; drop them rather than leave them
            // for the next prune pass.
            ImageAttachmentStore.shared.remove(refs)
        }
        return accepted
    }

    /// Returns whether the prompt was accepted. A `false` result means nothing
    /// was sent, so the composer must keep the text instead of clearing it.
    ///
    /// `sessionId` lets an async caller pin the conversation it resolved before
    /// suspending, so a send started in chat A cannot land in chat B if the user
    /// switches selection while the caller is awaiting.
    ///
    /// `attachmentRefs` are images already persisted to the asset store
    /// (`ImageAttachmentStore`). The dequeued-prompt path uses this directly so a
    /// queued prompt keeps its pictures across the queue round-trip.
    private func handleSendMessage(
        _ text: String,
        attachmentRefs: [ImageAttachmentRef] = [],
        sessionId explicitSessionId: UUID? = nil,
        announcesEngineBusy: Bool = true
    ) -> Bool {
        // Wait for the first load attempt before touching chat state, or the turn
        // could land in the launch placeholder the merge then replaces. The load
        // need not have succeeded: with persistence down the user can still chat,
        // and the merge preserves any in-memory conversation with real messages.
        guard hasAttemptedInitialLoad else { return false }
        // Slash commands are app actions, not chat turns, so they dispatch
        // before every send lifecycle gate: /compact needs no loaded weights
        // model — the system on-device model doing the summarizing is its own
        // backend — and states that would reject it tell the user why instead
        // of silently keeping the draft.
        if let handled = dispatchChatCommand(text, sessionId: explicitSessionId) { return handled }
        // A stopped GENERATION may still be unwinding. Starting one now would
        // reset the shared KV buffers the cancelled task can still be using, so
        // reject the send (leaving the draft intact) until its teardown
        // finishes. Async callers that need to send anyway await
        // `generationTeardownTask` first.
        //
        // Consulted only for a send that will use the engine: a cloud or
        // on-device turn shares none of those buffers, and refusing it for a
        // local teardown would be the same over-broad gate this slice removes
        // one line below. The teardown is cleared in one place and read here,
        // so the exemption is safe: it is a local turn's buffers, never the
        // provider's.
        guard let currentSessionId = explicitSessionId ?? selectedSessionId ?? sessions.first?.id else { return false }
        guard let sessionIdx = sessions.firstIndex(where: { $0.id == currentSessionId }) else { return false }
        // What this send will actually be, resolved BEFORE the gates: every
        // gate below is about one backend's resources, and answering them all
        // with the same flag is what serialised the whole app.
        //
        // One value, read by every gate here and by the dispatch below. The
        // backend and the agent answer are decided together, by a pure function,
        // because the two hand-mirrored resolvers this replaces had already
        // drifted: `resolvedTurnKind` preferred cloud over the on-device model
        // while the dispatch tested the on-device model first, so a conversation
        // carrying both facts was gated as a cloud send and launched as an
        // on-device turn — skipping the engine guard AND the on-device capacity
        // check.
        let admission = sendAdmission(for: currentSessionId)
        let sendKind = admission.turn.kind
        let sendRunsAgentLoop = admission.turn.runsAgentLoop
        let sendUsesEngine = sendKind.isLocalWeights
        if sendUsesEngine {
            guard generationTeardownTask == nil else { return false }
        }
        // One live turn per CONVERSATION, whatever the backend. Two turns
        // writing into one transcript would interleave their streamed frames
        // into the same bubble, so this half of the old gate stays global per
        // session rather than per resource.
        //
        // The other half — "no turn anywhere" — is what this slice replaces.
        // A send now competes for a RESOURCE, not for the window:
        //
        //  * the engine is single-flight, so a second LOCAL turn is refused
        //    (the composer of the chat already holding it shows Stop, and an
        //    immediate send that intends to preempt goes through
        //    `interruptAndSendMessage`, which stops the holder first);
        //  * the on-device model is held at capacity one until it is proven
        //    re-entrant, so a second AFM turn is refused with a named notice;
        //  * a PLAIN-CHAT CLOUD turn conflicts with nothing but its own
        //    conversation, which is the concurrency this slice adds.
        //
        // There is deliberately NO mode term: a differing agent mode used to be
        // refused because `activeMode`, plan mode's armed tools and the grammar
        // registry were one process-global surface. Slice 5b made the loaded set
        // per turn and made the registry rebuild defer under a live neighbour,
        // and `setActiveMode` already refuses the rebuild while the engine is
        // active — so a plan turn and a code turn can run beside each other.
        //
        // The whole resource half is one pure verdict now — see
        // `TurnStore.sendGateVerdict` — so the conditions live where a test can
        // witness them rather than inline in this method.
        switch turns.sendGateVerdict(
            for: admission.turn,
            sessionId: currentSessionId
        ) {
        case .allowed:
            break
        case .refusedConversationBusy:
            return false
        case .refusedEngineBusy(let holder):
            // A NAMED refusal, not silence. The composer draws Send in this chat
            // (it has no turn of its own), so a click that did nothing read as a
            // dead button. The verdict names the holder, so the sentence can say
            // which chat has the engine.
            //
            // The dequeued-prompt path passes `announcesEngineBusy: false`: it
            // retries on its own when the engine frees, so a notice there would
            // be noise about a wait the operator did not start.
            if announcesEngineBusy {
                let holderTitle = holder.flatMap { id in
                    sessions.first(where: { $0.id == id })?.title
                }
                showStatus(
                    Self.engineBusyNotice(holderTitle: holderTitle),
                    sessionId: currentSessionId
                )
            }
            return false
        case .refusedAppleFoundationModelBusy(let holder):
            let busyIn = holder
                .flatMap { id in sessions.first(where: { $0.id == id }) }?
                .title ?? "another conversation"
            showStatus(
                "🍎 The on-device model is answering in \(busyIn). Send again when that turn finishes.",
                sessionId: currentSessionId
            )
            return false
        }
        // Agent turns now run CONCURRENTLY (slice 4b): each one owns its own
        // loop-guard counters, so a second send no longer zeroes the streaks the
        // first is accumulating. The loaded SET is per turn (`AgentTurnToolSet`)
        // and the grammar registry's rebuild defers while a neighbour generates
        // (`anotherTurnIsGenerating`), so a differing mode is admitted too — the
        // mode is the conversation's, and the send asserts it for its own turn.
        //
        // No continuation can reach this line: a continuation re-enters
        // `startAutoregressiveGeneration` directly with its own record standing,
        // never through this gate.
        //
        // During a model load the outgoing tokenizer/summary are still non-nil,
        // so a local send could run on the old engine; async callers await the
        // specific load before calling here. A cloud or on-device send never
        // touches them.
        if sendUsesEngine {
            guard !isLoadingModel else { return false }
        }
        // Attachments are refused, never dropped. A model without vision that
        // silently receives a turn whose picture vanished answers about nothing;
        // returning false keeps the composer's draft and chips intact.
        if !attachmentRefs.isEmpty, !supportsVision(for: sessions[sessionIdx]) {
            let err = "⚠️ " + ImageAttachmentMessages.cannotSeeImagesSend(
                modelName: modelDisplayName(for: sessions[sessionIdx])
            )
            showStatus(err, kind: .warning, sessionId: currentSessionId)
            return false
        }
        // A cloud selection that no longer resolves must refuse here, exactly
        // like `activateCloudModel` does: falling through would run the turn on
        // the installed weights while the conversation still claims a remote
        // model, which is both surprising and a privacy problem.
        if unresolvedCloudSelection(for: sessions[sessionIdx]) {
            let err = "⚠️ This conversation's cloud model could not be resolved. Reselect the model in the model picker."
            showStatus(err, kind: .warning, sessionId: currentSessionId)
            return false
        }
        // A running compaction rewrites its own session's messages when its
        // summaries land; an interleaved send would be part of the rewrite.
        // Other conversations are unaffected and must stay sendable.
        if manualCompactions[currentSessionId] != nil {
            showStatus(
                "⚠️ Conversation is being compacted — try again in a moment.",
                sessionId: currentSessionId
            )
            return false
        }
        // Backstop for the send button's isModelLoaded gate: sending before the
        // engine is ready must not touch chat or harness state — a pre-load
        // prompt was observed to poison later sessions (garbled output even in
        // fresh chats) until the app relaunched. The Apple Foundation Model
        // backend has no tokenizer/summary at all, so its sessions must pass
        // this gate on the system-model exemption alone.
        let weightsEngineReady = tokenizer != nil && summary != nil
        // Every non-weights backend passes the same gate exemption: the on-device
        // model and a connected cloud provider, which is the split the admission
        // above already made. Reading it rather than re-resolving is what keeps
        // this gate describing the turn the dispatch will take.
        guard AppleFoundationModelService.sendGateAllowsSend(hasEngine: weightsEngineReady, sessionUsesSystemModel: !sendUsesEngine) else {
            let err = "⚠️ No model loaded — select a model in Settings (bottom left) before sending."
            showStatus(err, kind: .warning)
            return false
        }
        
        // A background report that landed after the coordinator finished has no
        // tool turn to ride. It becomes a prompt-only directive at the head of
        // this turn so the report reaches the model the next time the user
        // speaks, instead of staying unread forever. Cloud turns carry their
        // reports as a trailing directive (`startCloudGeneration`), which keeps
        // the provider's cached prefix intact; every other backend renders the
        // transcript locally, so an extra hidden turn costs nothing.
        //
        // This path is synchronous by contract (`onSendMessage` is
        // `(String, [PreparedImage]) -> Bool`), so it cannot await the
        // off-actor read the async twin does. What it CAN avoid is paying a
        // queue round trip per owed id: the store read below is one hop for
        // the whole set, and every other caller is async and takes the read
        // off the main actor entirely.
        //
        // Gathered for exactly the backends that RENDER the directive, which is
        // the admission's answer rather than a second reading of the
        // conversation: a cloud send carries its reports as a trailing
        // directive inside `startCloudGeneration`, and a hidden prompt-only row
        // inserted for it would be skipped by `CloudMessageAssembler` on the
        // wire and stripped by the next send. The weights engine and the
        // on-device model both rebuild their prompt from the transcript, so the
        // hidden row is the delivery.
        let relayCandidates: [String]
        if admission.turn.carriesLocalSubagentRelay {
            relayCandidates = gatherCompletedSubagentRelayResponsesSynchronously(
                forSession: currentSessionId,
                contextWindow: localToolOutputContextWindow(for: currentSessionId)
            )
        } else {
            relayCandidates = []
        }
        let relay = insertStartOfTurnSubagentRelay(
            sessionIdx: sessionIdx,
            sessionId: currentSessionId,
            pending: relayCandidates
        )
        let pendingSubagentRelay = relay.reports
        // The directive is part of the turn's prompt, so it has to go in
        // before the launch -- but a REFUSED send must not leave it behind:
        // the request log and the prompt builder would see a hidden user
        // message for a turn that never ran. Every return below that can
        // refuse goes through this.
        func unwindRelayIfRefused(_ accepted: Bool) -> Bool {
            if !accepted, let messageId = relay.messageId {
                sessions[sessionIdx].messages.removeAll { $0.id == messageId }
            }
            return accepted
        }

        let userMsg = ChatMessage(
            role: .user,
            content: text,
            attachments: attachmentRefs.isEmpty ? nil : attachmentRefs
        )
        sessions[sessionIdx].messages.append(userMsg)
        
        // Auto-title session if it's the first user message, unless the user
        // already named this conversation before sending (the rename controls
        // are available on an empty chat), in which case their name wins. An
        // image-only turn has no text to title from, so it seeds "Image".
        if sessions[sessionIdx].messages.filter({ $0.role == .user && $0.isPromptOnly != true }).count == 1 {
            if sessions[sessionIdx].titleOrigin != .user {
                let titleSeed = text.isEmpty && !attachmentRefs.isEmpty ? "Image" : text
                sessions[sessionIdx].title = ChatSession.autoTitle(forFirstMessage: titleSeed)
                sessions[sessionIdx].titleOrigin = ChatSession.autoTitleOrigin(forFirstMessage: titleSeed)
            }
            sessions[sessionIdx].createdAt = Date()
        }
        
        // Derive thinking/model from this conversation, not the current
        // selection: an async send may have resumed after the user switched chats.
        let sendSession = sessions[sessionIdx]
        // The conversation's agent surface, resolved once for the whole send.
        // The prompt's tool block, the grammar mask, the cloud `tools` array
        // and every executeTool call read this, so it is set after the send is
        // accepted and before any prompt is assembled.
        let sessionMode = sendSession.agentMode ?? .code
        // Only the turn that claims the process-global agent surface may move
        // it. `setActiveMode` can add or remove plan mode's tools from the
        // shared registry and re-syncs the grammar when the engine is idle.
        //
        // A plain-chat send is admitted beside an agent turn and binds no tool
        // surface, so asserting this one's mode would arm or disarm tools under
        // the turn that owns them -- its prompt takes `sessionMode` directly at
        // the call sites and needs nothing from this call.
        //
        // An agent send asserting the mode is safe even with another agent turn
        // live in a DIFFERENT mode: the loaded set is per turn
        // (`AgentTurnToolSet`), every tool execution is passed `mode:
        // turnMode` and binds `executingTurnMode`, and a cloud turn never reads
        // the grammar registry. What the assertion can still do is rebuild the
        // shared registry, and `anotherTurnIsGenerating` makes a re-assertion
        // defer while a neighbour generates; a FLIP proceeds because the
        // asserting turn needs its own grammar before its first token, and
        // `setActiveMode` refuses the rebuild outright while the engine is
        // active (a local turn's sampler is the one reader that matters).
        //
        // Bound to the set this turn WILL get, and that is the point rather
        // than a detail. A fresh send has no record yet — `turns.begin` mints
        // the set, from this same `makeToolSet` — so an UNBOUND assertion took
        // `setActiveMode`'s `else` branch and wrote plan mode's read core into
        // the process-default `loadedTools` (and `armedByPlanMode`). That is
        // prompt-token pollution: every later fresh turn in ANY chat seeded
        // from a default carrying `file_read`, `grep_search`, `find_files` and
        // `codebase_search` until a `.code` flip disarmed it.
        //
        // Binding the set the turn will actually advertise also makes the
        // registry this assertion rebuilds the one that turn's prompt implies,
        // on a flip AND on a re-assertion — `makeToolSet` arms the read core
        // either way, so a re-assertion no longer depends on the default having
        // been armed by an earlier flip.
        if sendRunsAgentLoop {
            AgentHarness.$activeTurnToolSet.withValue(
                TurnStore.makeToolSet(runsAgentLoop: true, agentMode: sessionMode)
            ) {
                AgentHarness.$anotherTurnIsGenerating.withValue(
                    !turns.liveSessionIds.isEmpty
                ) {
                    AgentHarness.shared.setActiveMode(sessionMode)
                }
            }
        }
        let sessionModelName = modelDisplayName(for: sendSession)
        let modelSupportsThinking = supportsThinking(for: sendSession)
        let thinkingEnabled = isThinkingEnabled(for: sendSession) && modelSupportsThinking
        // Graded thinking level (Spark X2.6's `reasoning_effort`): only when the
        // conversation's model is level-capable and thinking is actually on.
        let thinkingEffortLevel = (thinkingEnabled && supportsThinkingLevels(for: sendSession)) ? thinkingEffort(for: sendSession) : nil

        let assistantMsgId = UUID()
        let assistantMsg = ChatMessage(id: assistantMsgId, role: .assistant, content: "", thinkingContent: nil, isThinking: thinkingEnabled)
        sessions[sessionIdx].messages.append(assistantMsg)

        // === Apple Foundation Model backend branch ===
        // The system on-device model is a complete second backend: no Rust engine,
        // tokenizer, Metal buffers, KV/prefix cache, or tool harness. Route the
        // turn to its own generation path before any chat-template formatting,
        // grammar, or agent machinery engages. Plain chat only in this phase.
        //
        // Tested by the ADMISSION's kind rather than by re-resolving the
        // conversation, because the gate above admitted this send as that kind:
        // a conversation whose fields could be read two ways must be launched as
        // the backend it was judged against, or it claims one backend's
        // resources and uses another's.
        if sendKind.isAppleFoundationModel {
            let conversationDate = sessions[sessionIdx].createdAt
            let afmSystemPrompt = ModelConfig.buildEffectiveSystemPrompt(
                userPrompt: systemPrompt,
                config: nil,
                summary: nil,
                modelName: AppleFoundationModelService.displayName,
                modelPath: nil,
                currentDate: conversationDate
            ).trimmingCharacters(in: .whitespacesAndNewlines)
            // The persona and newest prompt are not summarizable, so when even
            // they plus the framework's minimum response cannot fit the window
            // the turn is refused with a clear size error instead of being
            // allowed to overflow. Roll back the user/assistant pair appended
            // above so the composer keeps the text and the chat is unchanged.
            guard AppleFoundationModelService.chatTurnFitsWindow(
                systemPrompt: afmSystemPrompt,
                prompt: text
            ) else {
                sessions[sessionIdx].messages.removeLast(2)
                let err = "⚠️ This message is too long for the on-device model's context window. Shorten it and try again."
                showStatus(err, kind: .warning)
                // The relay directive was appended before this launch, and a
                // refused send must not leave it in the transcript: the pair
                // above is rolled back, so is it.
                return unwindRelayIfRefused(false)
            }
            // History travels in the session instructions as context; only the
            // newest user message is the prompt. Feeding the speaker-labeled
            // transcript as the prompt made the model continue it like a
            // document — emitting "Assistant:" labels and inventing its own
            // "User:" turns in a loop. The slice is whatever the session's
            // context window can spare after the persona, rules, this prompt,
            // and the response ceiling; the transcript builder counts every
            // turn against that budget — including the newest — so history
            // can never be what pushes the turn past the window.
            // The digest is trimmed to whatever the window can spare once the
            // persona, this prompt, and the framework's minimum response are
            // reserved, so the assembled turn can never overflow through the
            // compacted context. The same trimmed value feeds the response
            // ceiling and the instruction builder below.
            let afmCompactionContext = AppleFoundationModelService.chatTurnCompactionContext(
                sessions[sessionIdx].compactionContextBlock,
                systemPrompt: afmSystemPrompt,
                prompt: text
            )
            // The response ceiling is derived from the same window accounting
            // as the history budget: with a large persona, prompt, or compacted
            // digest context riding along, the requested cap could overflow
            // the system model's window with history already floored at zero,
            // so the turn generates a little shorter instead of failing
            // mid-generation.
            let afmResponseTokens = AppleFoundationModelService.chatTurnResponseTokenCeiling(
                requested: maxNewTokens,
                systemPrompt: afmSystemPrompt,
                prompt: text,
                compactionContext: afmCompactionContext
            )
            let afmHistoryBudget = AppleFoundationModelService.historyCharBudget(
                systemPrompt: afmSystemPrompt,
                prompt: text,
                maximumResponseTokens: afmResponseTokens,
                compactionContext: afmCompactionContext
            )
            let historyTranscript = AppleFoundationModelService.buildConversationTranscript(
                from: sessions[sessionIdx].messages,
                excludingMessageIds: [assistantMsgId, userMsg.id],
                charBudget: afmHistoryBudget
            )
            let afmInstructions = AppleFoundationModelService.buildChatTurnInstructions(
                systemPrompt: afmSystemPrompt,
                historyTranscript: historyTranscript,
                compactionContext: afmCompactionContext
            )
            let afmStarted = startAppleFoundationModelGeneration(
                sessionId: currentSessionId,
                messageId: assistantMsgId,
                userPrompt: text,
                instructionsText: afmInstructions,
                responseTokenCeiling: afmResponseTokens
            )
            // Delivered means a turn actually STARTED with the reports, and an
            // unavailable on-device model starts none: its failure is written
            // into the placeholder instead (`startAppleFoundationModelGeneration`
            // returns false there). A started turn is not enough either — the
            // transcript drops the oldest turn whole when it does not fit, so
            // the relay has to have survived the budget before its reports are
            // consumed. Same gate the local path applies after `launchTurn`.
            if afmStarted,
               AppleFoundationModelService.transcriptDeliversRelay(
                   historyTranscript,
                   reports: pendingSubagentRelay
               ) {
                markSubagentSummariesRelayed(pendingSubagentRelay, sessionId: currentSessionId)
            } else if !afmStarted {
                // No turn started (the failure went into the placeholder), so
                // the directive was never delivered: drop it rather than leave
                // a hidden user message in the session. The send still reports
                // true — the placeholder carries the error — so this cannot go
                // through `unwindRelayIfRefused`.
                unwindRelayIfRefused(false)
            } else {
                // The turn started, but the history budget dropped the directive
                // whole. Nothing was delivered, so the hidden message must not
                // stay in a transcript that never carried it; the reports stay
                // unread and relay on the next send.
                unwindRelayIfRefused(false)
            }
            return true
        }

        // === Connected cloud provider backend branch ===
        // A remote provider is a complete third backend: no Rust engine,
        // tokenizer, Metal buffers, or KV/prefix cache. The provider owns chat
        // templating, so the turn is assembled as a messages array. Agent mode
        // rides the provider's NATIVE function calling: schemas travel in the
        // request's `tools`, so the local XML tool dialect prompt must not be
        // injected — only the procedural guidance is.
        //
        // The provider and the agent answer come from the ADMISSION rather than
        // from a second resolution: the gate above admitted this send as a
        // cloud turn (so the cloud half is non-nil — an unresolved selection was
        // refused there), and the agent answer it judged is the one the record
        // claims, so re-deriving either here is how the two drift.
        if sendKind.isCloud, let cloud = admission.cloud {
            // The compaction digest is deliberately NOT folded in here. An
            // auto-compaction can run between this turn's steps, and a digest
            // captured at send time would be the pre-compaction one for every
            // step after it; `startCloudGeneration` appends the session's live
            // digest to each step's system message instead.
            var cloudSystemPrompt = ModelConfig.buildEffectiveSystemPrompt(
                userPrompt: systemPrompt,
                config: nil,
                summary: nil,
                modelName: sessionModelName,
                modelPath: nil,
                currentDate: sessions[sessionIdx].createdAt
            ).trimmingCharacters(in: .whitespacesAndNewlines)
            let agentToolsRequested = sessions[sessionIdx].isAgentToolsEnabled ?? defaultAgentToolsEnabled
            let cloudAgentMode = sendRunsAgentLoop
            if agentToolsRequested && !cloudAgentMode {
                // Park the notice in the transcript rather than the status
                // line: "this model cannot call tools" is a property of the
                // model that applies to every turn, so it belongs in the
                // conversation where it can be read back, not in a pill that
                // fades after six seconds.
                let notice = "⚠️ \(sessionModelName ?? cloud.providerModelId) is registered without tool support. Sending this turn as plain chat."
                let alreadyNoted = sessions[sessionIdx].messages.contains {
                    $0.role == .system && $0.content == notice
                }
                if !alreadyNoted,
                   let assistantIndex = sessions[sessionIdx].messages.firstIndex(where: { $0.id == assistantMsgId }) {
                    sessions[sessionIdx].messages.insert(
                        ChatMessage(role: .system, content: notice),
                        at: assistantIndex
                    )
                }
            } else if cloudAgentMode {
                // `web_search` comes back if a previous turn unloaded it, before
                // the prompt is built, because `buildCloudToolGuidance` reads the
                // live registry.
                //
                // The turn's COUNTERS need no seeding here: `turns.begin` mints a
                // fresh `AgentRunGuardState` for a non-continuation, which is
                // every send that reaches this branch. Do not seed it here: an
                // earlier version wrote a freshly minted state into the record at
                // this point, before the record existed, so the store refused it
                // and the line read as load-bearing while doing nothing.
                AgentHarness.shared.reloadWebSearchIfNeeded()
                // The guidance counts installed-but-unloaded tools through the
                // same gate the `tools` array reads, so it is bound to THIS
                // cloud turn: without it a text-only cloud model was told
                // `view_image` was installed and loadable whenever a local
                // vision tower happened to be loaded.
                let cloudVisionCapable = visionSupport(
                    forProvider: cloud.provider, providerModelId: cloud.providerModelId
                )
                cloudSystemPrompt += "\n\n" + AgentHarness.$activeTurnToolSet.withValue(
                    sendToolSet(
                        for: currentSessionId,
                        mode: sessionMode,
                        runsAgentLoop: cloudAgentMode
                    )
                ) {
                    AgentHarness.$executingCloudTurn.withValue(true) {
                        AgentHarness.$executingCloudVisionCapable.withValue(cloudVisionCapable) {
                            AgentHarness.shared.buildCloudToolGuidance(
                                mode: sessionMode,
                                // THIS conversation's directory, the same one
                                // `executeCloudToolCalls` hands the tools: the cloud
                                // prompt names it so a relative path cannot resolve
                                // against a directory the model cannot see.
                                workingDirectory: resolvedWorkingDirectoryURL(for: currentSessionId)
                            )
                        }
                    }
                }
            }
            return unwindRelayIfRefused(startCloudGeneration(
                sessionId: currentSessionId,
                messageId: assistantMsgId,
                provider: cloud.provider,
                providerModelId: cloud.providerModelId,
                modelDisplayName: sessionModelName
                    ?? CloudModelRegistry.defaultDisplayName(provider: cloud.provider, providerModelId: cloud.providerModelId),
                systemPrompt: cloudSystemPrompt,
                mode: sessionMode,
                isAgentTurn: cloudAgentMode
            ))
        }

        // Runs BEFORE the system prompt is built.
        //
        // Two jobs, and slice 4b is what separates them cleanly.
        //
        // The first is needed by every weights turn: re-expose `web_search` in
        // the registry, because `buildSystemPrompt` renders `<tools>` from the
        // live registry. Building the prompt first left a fresh process
        // advertising only the fundamental tools while the grammar accepted
        // `web_search`, so the model could call a tool the prompt denied having.
        //
        // The second belonged to the AGENT turn only and is now not here at all:
        // it was a reset of the process-global guard counters, which is why it
        // had to be gated on `runsAgentLoop` — a plain local send admitted beside
        // a cloud agent turn would have wiped that turn's streaks mid-run. The
        // counters are per turn now and `turns.begin` mints them, so this line
        // has nothing left to do.
        AgentHarness.shared.reloadWebSearchIfNeeded()

        // The prompt (and the pictures it references) is rendered by the ONE
        // local prompt renderer, which the local context pre-flight also calls
        // after a compaction so the two can never disagree about a template.
        let renderedLocalPrompt = renderLocalWeightsPrompt(
            sessionIndex: sessionIdx,
            sessionMode: sessionMode,
            sendRunsAgentLoop: sendRunsAgentLoop,
            sessionModelName: sessionModelName,
            modelSupportsThinking: modelSupportsThinking,
            thinkingEnabled: thinkingEnabled,
            thinkingEffortLevel: thinkingEffortLevel,
            excludingMessageId: assistantMsgId
        )
        let promptString = renderedLocalPrompt.prompt
        let turnImages = renderedLocalPrompt.images
        // Propagated, not swallowed: a launch refused here has already appended
        // the turn's messages, so a caller that treats the send as accepted
        // would be left in the new mode with nothing running. The plan handoff
        // unwinds those messages and rolls its mode change back on `false`.
        let launched = startAutoregressiveGeneration(
            customPrompt: promptString,
            images: turnImages,
            sessionId: currentSessionId,
            messageId: assistantMsgId,
            relayedReports: pendingSubagentRelay
        )
        return unwindRelayIfRefused(launched)
    }

    /// Renders the local weights prompt for one conversation, exactly as a fresh
    /// send does.
    ///
    /// ONE renderer for two callers: `handleSendMessage` builds the prompt it
    /// launches with, and the local context pre-flight re-renders the SAME
    /// prompt after a compaction to measure what the next step will cost. A
    /// second renderer would be a second template, and the two would drift.
    ///
    /// Returns the prompt text and the pictures it references, in prompt order.
    private func renderLocalWeightsPrompt(
        sessionIndex: Int,
        sessionMode: AgentMode,
        sendRunsAgentLoop: Bool,
        sessionModelName: String?,
        modelSupportsThinking: Bool,
        thinkingEnabled: Bool,
        thinkingEffortLevel: ThinkingEffort?,
        excludingMessageId: UUID?,
        userSystemPrompt: String? = nil
    ) -> (prompt: String, images: [TurnImage]) {
        let session = sessions[sessionIndex]
        let sessionId = session.id
        return Self.renderLocalWeightsPrompt(
            session: session,
            historyMessages: session.messages.filter { $0.id != excludingMessageId },
            sessionMode: sessionMode,
            sendRunsAgentLoop: sendRunsAgentLoop,
            sessionModelName: sessionModelName,
            modelSupportsThinking: modelSupportsThinking,
            thinkingEnabled: thinkingEnabled,
            thinkingEffortLevel: thinkingEffortLevel,
            userSystemPrompt: userSystemPrompt ?? systemPrompt,
            modelConfig: modelConfig,
            summary: summary,
            activeLoadedModelPath: activeLoadedModelPath,
            defaultAgentToolsEnabled: defaultAgentToolsEnabled,
            workingDirectory: resolvedWorkingDirectoryURL(for: sessionId),
            toolSet: sendToolSet(
                for: sessionId, mode: sessionMode, runsAgentLoop: sendRunsAgentLoop
            ),
            nemoChonkEffortLevel: nemoChonkEffortLevel(for: session),
            promptDialect: CompletionEngine.shared.promptDialect
        )
    }

    /// Pure body of `renderLocalWeightsPrompt`: renders `historyMessages` for
    /// `session` with the caller's resolved turn settings. Static and
    /// `@MainActor` (inheriting `ContentView`'s isolation, like the formatters
    /// and `CompletionEngine.shared` it reads) so tests can drive the REAL
    /// renderer (including hidden `isPromptOnly` relay rows) without a window
    /// or a loaded model and without MainActor-isolation warnings.
    static func renderLocalWeightsPrompt(
        session: ChatSession,
        historyMessages: [ChatMessage],
        sessionMode: AgentMode,
        sendRunsAgentLoop: Bool,
        sessionModelName: String?,
        modelSupportsThinking: Bool,
        thinkingEnabled: Bool,
        thinkingEffortLevel: ThinkingEffort?,
        userSystemPrompt: String,
        modelConfig: ModelConfig?,
        summary: ModelSummary?,
        activeLoadedModelPath: String?,
        defaultAgentToolsEnabled: Bool,
        workingDirectory: URL?,
        toolSet: AgentTurnToolSet?,
        nemoChonkEffortLevel: NemoChonkEffort?,
        promptDialect: DeepSeekV41PromptDialect
    ) -> (prompt: String, images: [TurnImage]) {
        // The system prompt the turn was admitted with. A fresh send passes
        // the window's own value; a continuation re-rendered after a
        // compaction passes the turn's snapshot, so a profile change in
        // another chat cannot rewrite the system block mid-run.
        let resolvedSystemPrompt = userSystemPrompt
        // Build prompt formatted with chat template
        var promptString = ""
        let conversationDate = session.createdAt
        var effectiveSystem = ModelConfig.buildEffectiveSystemPrompt(
            userPrompt: resolvedSystemPrompt,
            config: modelConfig,
            summary: summary,
            modelName: sessionModelName,
            modelPath: activeLoadedModelPath,
            currentDate: conversationDate
        ).trimmingCharacters(in: .whitespacesAndNewlines)
        // The post-compaction digest travels inside the system block for every
        // chat-template dialect at once: the templates below each wrap
        // `effectiveSystem` verbatim, so appending here is the single injection
        // point for weights sessions.
        if let compactedContext = session.compactionContextBlock {
            // The compaction digest is derived from conversation content; for
            // Mistral 5 Nano it crosses the same marker neutralization as any
            // other untrusted system text.
            let safeCompacted = modelConfig?.isNemoChonkModel == true
                ? NemoChonkPrompt().escaped(compactedContext, includingImagePlaceholder: true)
                : compactedContext
            effectiveSystem += "\n\n" + safeCompacted
        }

        let agentToolsEnabled = (session.isAgentToolsEnabled ?? defaultAgentToolsEnabled)
        if agentToolsEnabled {
            // Build the prompt against THIS turn's surface. On a continuation
            // the record already carries the set step 0 built, so a `tools_load`
            // issued earlier in the run is advertised here — without this the
            // model was told its freshly loaded tool did not exist on every step
            // after the one that loaded it. On step 0 there is no record yet, so
            // `sendToolSet` hands back the set `turns.begin` is about to mint —
            // which is what carries plan mode's read core.
            AgentHarness.$activeTurnToolSet.withValue(
toolSet
            ) {
                effectiveSystem = AgentHarness.shared.buildSystemPrompt(
                    baseSystem: effectiveSystem,
                    modelName: sessionModelName,
                    currentDate: conversationDate,
                    isLingModel: modelConfig?.isLingModel == true,
                    isGemma4Model: modelConfig?.isGemma4Model == true,
                    isDeepSeekV41Model: modelConfig?.isDeepSeekV41Model == true,
                    isInkling2Model: modelConfig?.isInkling2Model == true,
                    isNemoChonkModel: modelConfig?.isNemoChonkModel == true,
                    mode: sessionMode,
                    // THIS conversation's directory: the prompt names it, so the
                    // model can resolve relative paths without guessing.
                    workingDirectory: workingDirectory
                )
            }
        }

        let isSpark = (modelConfig?.isSparkModel == true)
        let isLing = (modelConfig?.isLingModel == true)
        let isGemma4 = (modelConfig?.isGemma4Model == true)
        let isDeepSeekV41 = (modelConfig?.isDeepSeekV41Model == true)

        // Pictures in the prompt. Only the family with a vision tower can read
        // pixels this turn; every other local family keeps the metadata notice,
        // because a marker there would expand to rows the model never receives.
        // `turnImages` is what the engine encodes, in prompt order, so it must be
        // filled by the same walk that writes the markers.
        // Pictures in the prompt. Only a family with a vision tower can read
        // pixels this turn; every other local family keeps the metadata notice,
        // because a marker there would expand to rows the model never receives.
        // `turnImages` is what the engine encodes, in prompt order, so it must be
        // filled by the same walk that writes the markers (DeepSeek V4.1) or the
        // typed content blocks (Inkling 2).
        let visionMarkers: DeepSeekV41VisionMarkers? = {
            guard modelConfig?.isDeepSeekV41Model == true,
                  ModelConfig.supportsVision(modelPath: activeLoadedModelPath) else { return nil }
            return DeepSeekV41VisionMarkers.familyDefault
        }()
        // Mistral 5 Nano's own marker: one `[IMG]` per picture, which the engine
        // expands to the picture's whole span. The pixels decode through the
        // same ImageIO path DeepSeek V4.1 uses; the tower resizes them itself.
        let nemoChonkVision = (modelConfig?.isNemoChonkModel == true
            && ModelConfig.supportsVision(modelPath: activeLoadedModelPath))
        let inklingVision = (modelConfig?.isInkling2Model == true
            && ModelConfig.supportsVision(modelPath: activeLoadedModelPath))
        var turnImages: [TurnImage] = []
        func attachmentFragment(for message: ChatMessage) -> String {
            guard let refs = message.attachments, !refs.isEmpty else { return "" }
            if nemoChonkVision {
                var fragment = ""
                var unreadable = 0
                for ref in refs {
                    guard let data = ImageAttachmentStore.shared.data(for: ref),
                          let pixels = try? DeepSeekV41ImagePixels.decode(data) else {
                        unreadable += 1
                        continue
                    }
                    // No newline after the span: the reference's worked
                    // example runs the text straight on from `[IMG_END]`.
                    fragment += NemoChonkVisionMarkers.familyDefault.imagePlaceholder
                    turnImages.append(
                        TurnImage(
                            rgb: pixels.rgb,
                            width: pixels.width,
                            height: pixels.height,
                            sha256: ref.sha256
                        )
                    )
                }
                if fragment.isEmpty { return Self.localAttachmentNotice(for: message) }
                if unreadable > 0 {
                    return fragment + "\n" + CloudMessageAssembler.omittedImagesNotice(
                        count: unreadable, reason: "could not be read"
                    )
                }
                return fragment
            }
            guard let visionMarkers else {
                return Self.localAttachmentNotice(for: message)
            }
            var fragment = ""
            var unreadable = 0
            for ref in refs {
                guard let data = ImageAttachmentStore.shared.data(for: ref),
                      let pixels = try? DeepSeekV41ImagePixels.decode(data) else {
                    unreadable += 1
                    continue
                }
                // The picture goes FIRST inside the turn, the way the reference's
                // prompts place an image before the question about it.
                fragment += visionMarkers.imagePlaceholder + "\n"
                turnImages.append(
                    TurnImage(
                        rgb: pixels.rgb,
                        width: pixels.width,
                        height: pixels.height,
                        sha256: ref.sha256
                    )
                )
            }
            // A decode failure leaves the notice rather than an empty turn: the
            // turn still answers about something, and the user's picture is not
            // silently claimed to have been seen. A MIXED turn -- one picture
            // read, one not -- keeps its read markers and still says what was
            // lost, because dropping the notice because something succeeded is
            // the silent case again.
            if fragment.isEmpty { return Self.localAttachmentNotice(for: message) }
            if unreadable > 0 {
                return fragment + "\n" + CloudMessageAssembler.omittedImagesNotice(
                    count: unreadable, reason: "could not be read"
                )
            }
            return fragment
        }
        // Inkling 2 gives a picture its own typed content block, so a picture is
        // attached to the turn rather than spliced into its text, and this is the
        // walk that fills `turnImages` for that family. The grid is the one the
        // pixels produce, which is what the renderer writes and what the engine's
        // placeholder expansion prices, so the three cannot disagree about how
        // many cells the picture became.
        func inklingImageGrids(for message: ChatMessage) -> (grids: [Inkling2ImageGrid], unreadable: Int) {
            guard inklingVision, let refs = message.attachments, !refs.isEmpty else {
                return ([], 0)
            }
            var grids: [Inkling2ImageGrid] = []
            var unreadable = 0
            for ref in refs {
                guard let data = ImageAttachmentStore.shared.data(for: ref),
                      let pixels = try? Inkling2ImagePixels.decode(data),
                      let cells = try? Inkling2ImagePixels.cells(pixels) else {
                    unreadable += 1
                    continue
                }
                grids.append(cells.grid)
                turnImages.append(
                    TurnImage(
                        rgb: pixels.rgb,
                        width: pixels.width,
                        height: pixels.height,
                        sha256: ref.sha256
                    )
                )
            }
            return (grids, unreadable)
        }
        if isDeepSeekV41 {
            // The checkpoint's own turn structure, rendered by the same function
            // the API server uses. Building a chatml transcript here and letting
            // `formatPrompt` wrap it (what the default branch does) hands the
            // model ONE user turn holding its whole history as prose: it reads
            // role markers that are not its own, and a tool result arrives as
            // text instead of the output pair it was trained on.
            let dialect = promptDialect
            let markers = dialect.markers
            // Markers a stored turn may still carry from an older render. The
            // dialect's own role and sentence markers are stripped for the same
            // reason every other branch strips its own: the renderer re-emits
            // them, and a stored copy would put a turn boundary inside a turn.
            func storedTurnText(_ raw: String, isAssistant: Bool) -> String {
                var text = raw
                    .replacingOccurrences(of: "<|im_start|>", with: "")
                    .replacingOccurrences(of: "<|im_end|>", with: "")
                    .replacingOccurrences(of: "<|endoftext|>", with: "")
                    .replacingOccurrences(of: markers.endOfSentence, with: "")
                if isAssistant {
                    text = text.replacingOccurrences(of: markers.assistant, with: "")
                }
                return text.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            var turns: [ChatPromptFormatter.ConversationTurn] = []
            for msg in historyMessages {
                let cleanMsg = storedTurnText(msg.content, isAssistant: msg.role == .assistant)
                let hasTools = (msg.toolCalls != nil && !msg.toolCalls!.isEmpty)
                let hasReasoning = !(msg.thinkingContent ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                let attachmentNotice = Self.localAttachmentNotice(for: msg)
                guard !cleanMsg.isEmpty || hasReasoning || hasTools || !attachmentNotice.isEmpty else { continue }

                if msg.role == .user {
                    turns.append(.init(role: .user, text: attachmentFragment(for: msg) + cleanMsg))
                } else if msg.role == .assistant {
                    // The stored turn keeps its answer and its reasoning apart; the
                    // renderer splits them back out of the flattened canonical form
                    // the API path records, so a turn that carried reasoning keeps
                    // the channel it was generated in.
                    var body = cleanMsg
                    if hasReasoning {
                        let think = msg.thinkingContent!.trimmingCharacters(in: .whitespacesAndNewlines)
                        body = think + TurnTextSplitter.canonicalReasoningCloseTag + body
                    }
                    // A call the stored content no longer carries is rebuilt from
                    // its record, in the dialect the model actually emits. The raw
                    // call survives in `content` for every turn this app produced,
                    // so this only fires for a turn that came from somewhere else.
                    // Only the V4.1 dialect reaches this branch (`if isDeepSeekV41`
                    // above), so the call is always DSML: a Nanbeige test here
                    // could never be true, and the Nanbeige history rebuild lives
                    // in the ChatML branch with the other ChatML families.
                    if let calls = msg.toolCalls, !calls.isEmpty,
                       !cleanMsg.contains(DeepSeekV41ToolDialect.dsmlTag),
                       !cleanMsg.contains("<tool_call") {
                        for call in calls {
                            body += "\n" + DeepSeekV41ToolDialect.callBlock(name: call.name, arguments: call.arguments)
                        }
                    }
                    turns.append(.init(role: .assistant, text: body))
                    // One output pair per executed call, in transcript order. A
                    // recorded output is already model-facing text, so it is used
                    // as-is; the live loop applies the same rendering once.
                    for call in msg.toolCalls ?? [] {
                        // A tool result that carries pictures (`view_image`) puts
                        // them back in the prompt exactly where the live
                        // continuation put them: one placeholder per image, before
                        // the payload, and the RGB buffers in the same order. A
                        // rebuild that dropped them would lose the prefix AND
                        // leave the model a result it cannot see.
                        let refs = call.attachments ?? []
                        let decoded = ToolResultImages.turnImages(
                            for: refs,
                            family: ToolResultImageFamily.resolve(
                                isDeepSeekV41: true,
                                isInkling2: false,
                                supportsVision: ModelConfig.supportsVision(modelPath: activeLoadedModelPath)
                            )
                        )
                        let output = Self.rebuiltToolResultText(
                            for: call, renderedImageCount: decoded.count
                        )
                        guard !output.isEmpty || !decoded.isEmpty else { continue }
                        turnImages.append(contentsOf: decoded)
                        turns.append(.init(
                            role: .user,
                            text: output,
                            kind: .toolResult(name: call.name),
                            imageCount: decoded.count
                        ))
                    }
                }
            }
            promptString = ChatPromptFormatter.formatConversation(
                turns: turns,
                cleanSystem: effectiveSystem,
                thinkingEnabled: thinkingEnabled,
                modelSupportsThinking: modelSupportsThinking,
                modelConfig: modelConfig,
                thinkingEffort: thinkingEffortLevel,
                promptDialect: dialect
            )
        } else if isSpark {
            // Spark 2.5 DeepSeek-style dialect:
            // <｜start▁of▁sentence｜><|System|>\n...<｜end▁of▁sentence｜>
            // <｜start▁of▁sentence｜><|User|>...<｜end▁of▁sentence｜>
            // <｜start▁of▁sentence｜><|Bot|></think> / <think>
            // Spark X2.6 graded thinking: the effort instruction line rides the
            // System block (never when thinking is off, per the chat template).
            let sparkSystem = ChatPromptFormatter.sparkSystemBody(
                cleanSystem: effectiveSystem,
                thinkingEnabled: thinkingEnabled,
                thinkingEffort: thinkingEffortLevel
            )
            promptString += "<｜start▁of▁sentence｜><|System|>\n" + sparkSystem + "<｜end▁of▁sentence｜>"
            for msg in historyMessages {
                let cleanMsg = msg.content
                    .replacingOccurrences(of: "<｜end▁of▁sentence｜>", with: "")
                    .replacingOccurrences(of: "<｜start▁of▁sentence｜>", with: "")
                    .replacingOccurrences(of: "<|im_end|>", with: "")
                    .replacingOccurrences(of: "<|im_start|>", with: "")
                    .replacingOccurrences(of: "<think>", with: "")
                    .replacingOccurrences(of: "</think>", with: "")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                let hasTools = (msg.toolCalls != nil && !msg.toolCalls!.isEmpty)
                let attachmentNotice = Self.localAttachmentNotice(for: msg)
                guard !cleanMsg.isEmpty || (msg.thinkingContent != nil && !msg.thinkingContent!.isEmpty) || hasTools || !attachmentNotice.isEmpty else { continue }

                if msg.role == .user {
                    promptString += "<｜start▁of▁sentence｜><|User|>\(cleanMsg)\(attachmentNotice)<｜end▁of▁sentence｜>"
                } else if msg.role == .assistant {
                    var assistantBody = ""
                    if let think = msg.thinkingContent, !think.isEmpty {
                        let cleanThink = think
                            .replacingOccurrences(of: "<think>", with: "")
                            .replacingOccurrences(of: "</think>", with: "")
                            .trimmingCharacters(in: .whitespacesAndNewlines)
                        assistantBody += "<think>\(cleanThink)</think>"
                    } else {
                        assistantBody += "</think>"
                    }
                    if !cleanMsg.isEmpty {
                        assistantBody += cleanMsg
                    }
                    // History reconstruction in Spark's native function-call dialect
                    if let calls = msg.toolCalls, !calls.isEmpty, !cleanMsg.contains("tool_call>") {
                        for call in calls {
                            assistantBody += "\n<tool_call>\(call.name)"
                            for (k, v) in call.arguments {
                                assistantBody += "<arg_key>\(k)</arg_key><arg_value>\(v)</arg_value>"
                                }
                            assistantBody += "\n</tool_call>"
                        }
                    }
                    promptString += "<｜start▁of▁sentence｜><|Bot|>\(assistantBody)<｜end▁of▁sentence｜>"

                    if let calls = msg.toolCalls, !calls.isEmpty {
                        var outputs: [String] = []
                        for call in calls {
                            if let out = call.output ?? call.error {
                                outputs.append(out)
                            }
                        }
                        if !outputs.isEmpty {
                            promptString += AgentHarness.shared.formatSparkToolResponseTurn(
                                responses: outputs,
                                includeAssistantPrefix: false,
                                thinkingEnabled: thinkingEnabled
                            )
                        }
                    }
                }
            }
            if thinkingEnabled {
                promptString += "<｜start▁of▁sentence｜><|Bot|><think>"
            } else {
                promptString += "<｜start▁of▁sentence｜><|Bot|></think>"
            }
        } else if isGemma4 {
            // Gemma 4 canonical chat template:
            //   <bos><|turn>system\n[<|think|>\n]SYSTEM<turn|>\n
            //   <|turn>user\nUSER<turn|>\n
            //   <|turn>model\n[<|channel>thought\n<channel|>]
            promptString += "<bos>"
            if thinkingEnabled {
                promptString += "<|turn>system\n<|think|>\n\(effectiveSystem)<turn|>\n"
            } else if !effectiveSystem.isEmpty {
                promptString += "<|turn>system\n\(effectiveSystem)<turn|>\n"
            }
            for msg in historyMessages {
                let cleanMsg = msg.content
                    .replacingOccurrences(of: "<bos>", with: "")
                    .replacingOccurrences(of: "<turn|>", with: "")
                    .replacingOccurrences(of: "<|turn>", with: "")
                    .replacingOccurrences(of: "<|channel>", with: "")
                    .replacingOccurrences(of: "<channel|>", with: "")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                let hasTools = (msg.toolCalls != nil && !msg.toolCalls!.isEmpty)
                let attachmentNotice = Self.localAttachmentNotice(for: msg)
                guard !cleanMsg.isEmpty || (msg.thinkingContent != nil && !msg.thinkingContent!.isEmpty) || hasTools || !attachmentNotice.isEmpty else { continue }

                if msg.role == .user {
                    promptString += "<|turn>user\n\(cleanMsg)\(attachmentNotice)<turn|>\n"
                } else if msg.role == .assistant {
                    var assistantBody = ""
                    if let think = msg.thinkingContent, !think.isEmpty {
                        let cleanThink = think
                            .replacingOccurrences(of: "<|channel>", with: "")
                            .replacingOccurrences(of: "<channel|>", with: "")
                            .trimmingCharacters(in: .whitespacesAndNewlines)
                        assistantBody += "<|channel>thought\n\(cleanThink)\n<channel|>"
                    }
                    if !cleanMsg.isEmpty {
                        assistantBody += cleanMsg
                    }
                    // History reconstruction: rebuild the native call when the stored
                    // content no longer carries the raw text, and always replay the tool
                    // results, since Gemma keeps the call and its response in one model
                    // turn (no <turn|> between them).
                    if let calls = msg.toolCalls, !calls.isEmpty {
                        if !cleanMsg.contains("<|tool_call>") {
                            for call in calls {
                                assistantBody += AgentHarness.formatGemmaToolCall(name: call.name, arguments: call.arguments, rawArguments: call.rawArguments)
                            }
                        }
                        // The stored outputs are already-rendered text, not the original JSON,
                        // so the formatter cannot recover the tool name from them; pass the
                        // recorded names alongside so call/response pairs stay valid after a reload.
                        let pairs = calls.compactMap { call -> (name: String, response: String)? in
                            guard let response = call.output ?? call.error else { return nil }
                            return (call.name, response)
                        }
                        if !pairs.isEmpty {
                            assistantBody += AgentHarness.shared.formatGemmaToolResponseTurn(
                                responses: pairs.map { $0.response },
                                toolNames: pairs.map { $0.name },
                                thinkingEnabled: false
                            )
                        }
                    }
                    promptString += "<|turn>model\n\(assistantBody)<turn|>\n"
                }
            }
            if thinkingEnabled {
                promptString += "<|turn>model\n"
            } else {
                promptString += "<|turn>model\n<|channel>thought\n<channel|>"
            }
        } else if modelConfig?.isInkling2Model == true {
            // The checkpoint's own turn structure, rebuilt from the stored
            // session the same way the live continuation renders it: one
            // `formatConversation` call, so a history replay and a live suffix
            // cannot drift into two shapes (a tool result rendered differently
            // from the one the model was trained on loses the prefix pin).
            let markers = Inkling2PromptMarkers.familyDefault
            func storedTurnText(_ raw: String, isAssistant: Bool) -> String {
                var text = raw
                    .replacingOccurrences(of: "<|im_start|>", with: "")
                    .replacingOccurrences(of: "<|im_end|>", with: "")
                    .replacingOccurrences(of: "<|endoftext|>", with: "")
                    .replacingOccurrences(of: markers.endMessage, with: "")
                    .replacingOccurrences(of: markers.contentModelEndSampling, with: "")
                if isAssistant {
                    text = text
                        .replacingOccurrences(of: markers.model, with: "")
                        .replacingOccurrences(of: markers.contentText, with: "")
                        .replacingOccurrences(of: markers.contentThinking, with: "")
                }
                return text.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            var turns: [ChatPromptFormatter.ConversationTurn] = []
            for msg in historyMessages {
                let cleanMsg = storedTurnText(msg.content, isAssistant: msg.role == .assistant)
                let hasTools = (msg.toolCalls != nil && !msg.toolCalls!.isEmpty)
                let hasReasoning = !(msg.thinkingContent ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                let (grids, unreadablePictures) = msg.role == .user
                    ? inklingImageGrids(for: msg) : ([], 0)
                // A picture that did not become a grid -- a decode failure, or a
                // snapshot whose tower is not installed -- must not vanish from
                // the turn: the model would then be asked about a picture it was
                // never sent, and nothing in the prompt would say so. Every
                // other family appends the notice; this branch has to as well,
                // because its grids are built before the render rather than by
                // `attachmentFragment`. A MIXED turn names only the pictures it
                // lost: "no vision support" would be false when one was read.
                let attachmentNotice: String
                if unreadablePictures > 0 {
                    attachmentNotice = "\n\n" + CloudMessageAssembler.omittedImagesNotice(
                        count: unreadablePictures, reason: "could not be read"
                    )
                } else {
                    attachmentNotice = grids.isEmpty
                        ? Self.localAttachmentNotice(for: msg) : ""
                }
                guard !cleanMsg.isEmpty || hasReasoning || hasTools
                        || !grids.isEmpty || !attachmentNotice.isEmpty else { continue }
                if msg.role == .user {
                    turns.append(.init(
                        role: .user, text: cleanMsg + attachmentNotice, imageGrids: grids
                    ))
                } else if msg.role == .assistant {
                    let think = (msg.thinkingContent ?? "")
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    let reasoning: String? = think.isEmpty ? nil : think
                    // A tool turn's call is rendered from its own record, always:
                    // the reply's `content` carries it in the canonical block
                    // (what `Inkling2Reply` produces and what every other family
                    // emits), which is not a shape this template can reproduce,
                    // so leaving it in place would render the call twice -- once
                    // as prose inside a text block and once as the family's own
                    // call block.
                    //
                    // And the turn is rendered in the family's OWN SHAPE rather
                    // than by appending the call block to the text. Appending put
                    // the call INSIDE `<|content_text|>`, which is a sequence this
                    // template never writes, while the live continuation writes it
                    // as its own `<|message_model|>` block -- so a thinking-on tool
                    // turn re-rendered differently from the prompt its pin
                    // recorded, and the follow-up lost the whole prefix.
                    if let calls = msg.toolCalls, !calls.isEmpty {
                        let prose = Inkling2Reply.removingCallBlocks(cleanMsg, markers: markers)
                            .trimmingCharacters(in: .whitespacesAndNewlines)
                        // The call is rebuilt with its payload TEXT when the record
                        // still has it: the renderer prefers it because the parsed
                        // form has already lost a nested object's order and a
                        // float's spelling, and a rebuilt turn that differs from
                        // the recorded generation loses the pinned prefix.
                        let rendered = (try? Inkling2Prompt().render(turn: .assistant(
                            reasoning: reasoning,
                            content: prose,
                            calls: calls.map {
                                Inkling2ToolCall(
                                    name: $0.name,
                                    arguments: Inkling2ToolDialect.jsonArguments($0.arguments),
                                    rawArguments: $0.rawArguments.isEmpty ? nil : $0.rawArguments
                                )
                            }
                        ))) ?? prose
                        turns.append(.init(role: .assistant, text: rendered))
                    } else {
                        var body = cleanMsg
                        if let reasoning {
                            body = reasoning + TurnTextSplitter.canonicalReasoningCloseTag + body
                        }
                        turns.append(.init(role: .assistant, text: body))
                    }
                    for call in msg.toolCalls ?? [] {
                        // A tool result that carries pictures (`view_image`): the
                        // template gives a picture its own typed content block, so
                        // the grid is a PART of the turn. The RGB buffers go into
                        // `turnImages` in the same order the grids are rendered.
                        let refs = call.attachments ?? []
                        let decoded = ToolResultImages.turnImages(
                            for: refs,
                            family: ToolResultImageFamily.resolve(
                                isDeepSeekV41: false,
                                isInkling2: true,
                                supportsVision: ModelConfig.supportsVision(modelPath: activeLoadedModelPath)
                            )
                        )
                        let output = Self.rebuiltToolResultText(
                            for: call, renderedImageCount: decoded.count
                        )
                        guard !output.isEmpty || !decoded.isEmpty else { continue }
                        turnImages.append(contentsOf: decoded)
                        turns.append(.init(
                            role: .user,
                            text: output,
                            kind: .toolResult(name: call.name),
                            imageGrids: decoded.map { ToolResultImages.inklingGrid(for: $0) }
                        ))
                    }
                }
            }
            // The checkpoint's tools ride the template, as `tool_declare`
            // messages, and the API routes (`ServerController`) and the subagent
            // backend (`LocalAgentBackend`) both pass this set. The in-app chat
            // did not, so the SAME conversation had two prompt shapes: the chat
            // window advertised its tools only through the `<tools>` block in the
            // system prompt, while a request over `/v1/chat/completions` also
            // declared them the way this template was trained to read.
            //
            // Both are deliberately present here. `<tools>` is the harness's own
            // contract (`refreshingLoadedToolsSection` rewrites it when
            // `tools_load`/`tools_unload` changes the registry, and the grammar
            // mask is built from the same list), so removing it would break
            // dynamic tool loading in the chat UI; `tool_declare` is the
            // checkpoint's. Duplicating the schemas costs prefill tokens, and the
            // alternative was a conversation whose prompt depends on which door
            // it came through.
            // Read against the TURN's set, like the `<tools>` block above. The
            // unbound form rendered `tool_declare` from the process default, so a
            // continuation that had loaded a tool advertised it in `<tools>` and
            // not in the template's own declaration — two surfaces disagreeing
            // about one prompt.
            let inklingTools: [Inkling2ToolDeclaration] = agentToolsEnabled
                ? AgentHarness.shared.availableToolDefinitions(
                    // `turns` here is the local CONVERSATION array, so the store
                    // is reached through `self`.
                    mode: sessionMode,
                    // The send's set, not the record's: on step 0 there is no
                    // record yet, and the default no longer carries plan mode's
                    // read core.
toolSet: toolSet
                ).map { Inkling2ToolDeclaration($0) }
                : []
            promptString = ChatPromptFormatter.formatConversation(
                turns: turns,
                cleanSystem: effectiveSystem,
                thinkingEnabled: thinkingEnabled,
                modelSupportsThinking: modelSupportsThinking,
                modelConfig: modelConfig,
                thinkingEffort: thinkingEffortLevel,
                inklingTools: inklingTools
            )
        } else if modelConfig?.isNemoChonkModel == true {
            // Mistral 5 Nano: the v15 template, rebuilt from the stored session
            // the same way the live continuation renders it -- one
            // `formatConversation` call, so a history replay and a live suffix
            // cannot drift into two shapes.
            let markers = NemoChonkPromptMarkers.familyDefault
            var turns: [ChatPromptFormatter.ConversationTurn] = []
            for msg in historyMessages {
                let cleanMsg = msg.content
                    .replacingOccurrences(of: "<|im_start|>", with: "")
                    .replacingOccurrences(of: "<|im_end|>", with: "")
                    .replacingOccurrences(of: "<|endoftext|>", with: "")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                let hasTools = (msg.toolCalls != nil && !msg.toolCalls!.isEmpty)
                let hasReasoning = !(msg.thinkingContent ?? "")
                    .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                // A user turn's pictures: the `[IMG]` marker (and the RGB
                // buffers in prompt order) when this family can read pixels,
                // the metadata notice otherwise. The engine expands the marker
                // to the picture's whole span.
                let attachmentNotice = msg.role == .user
                    ? (nemoChonkVision ? attachmentFragment(for: msg)
                        : Self.localAttachmentNotice(for: msg))
                    : ""
                let hasRawGeneration = msg.role == .assistant
                    && !(msg.rawGeneration ?? "").isEmpty
                guard !cleanMsg.isEmpty || hasReasoning || hasTools || hasRawGeneration
                    || !attachmentNotice.isEmpty
                else { continue }
                if msg.role == .user {
                    // A picture's marker goes FIRST inside the turn (the
                    // reference's own order); a metadata notice goes after the
                    // text, where it has always been.
                    let body = nemoChonkVision
                        ? attachmentNotice + cleanMsg
                        : cleanMsg + attachmentNotice
                    turns.append(.init(role: .user, text: body))
                } else if msg.role == .assistant {
                    turns.append(Self.nemoChonkRebuiltAssistantTurn(
                        rawGeneration: msg.rawGeneration,
                        thinking: msg.thinkingContent,
                        content: cleanMsg,
                        calls: msg.toolCalls ?? [],
                        markers: markers
                    ))
                    for call in msg.toolCalls ?? [] {
                        // A tool result that carries pictures (`view_image`):
                        // decode its attachments back into `turnImages` and
                        // write one `[IMG]` placeholder per image first, the
                        // same order the live continuation uses.
                        let refs = call.attachments ?? []
                        let decoded = nemoChonkVision
                            ? ToolResultImages.turnImages(for: refs, family: .nemoChonk)
                            : []
                        let output = Self.rebuiltToolResultText(
                            for: call, renderedImageCount: decoded.count
                        )
                        guard !output.isEmpty || !decoded.isEmpty else { continue }
                        turnImages.append(contentsOf: decoded)
                        turns.append(.init(
                            role: .user, text: output, kind: .toolResult(name: call.name),
                            imageCount: decoded.count
                        ))
                    }
                }
            }
            let nemoChonkTools: [NemoChonkToolDeclaration] = agentToolsEnabled
                ? AgentHarness.shared.availableToolDefinitions(
                    mode: sessionMode,
toolSet: toolSet
                ).map { NemoChonkToolDeclaration($0) }
                : []
            promptString = ChatPromptFormatter.formatConversation(
                turns: turns,
                cleanSystem: effectiveSystem,
                thinkingEnabled: thinkingEnabled,
                modelSupportsThinking: modelSupportsThinking,
                modelConfig: modelConfig,
                thinkingEffort: thinkingEffortLevel,
                nemoChonkTools: nemoChonkTools,
                nemoChonkEffortLevel: nemoChonkEffortLevel
            )
        } else if isLing {
            let thinkingOption = thinkingEnabled ? "on" : "off"
            if !effectiveSystem.isEmpty {
                promptString += "<role>SYSTEM</role>\(effectiveSystem)\ndetailed thinking \(thinkingOption)<|role_end|>"
            } else {
                promptString += "<role>SYSTEM</role>detailed thinking \(thinkingOption)<|role_end|>"
            }
            for msg in historyMessages {
                let cleanMsg = msg.content
                    .replacingOccurrences(of: "<|role_end|>", with: "")
                    .replacingOccurrences(of: "<role>", with: "")
                    .replacingOccurrences(of: "</role>", with: "")
                    .replacingOccurrences(of: "<|im_end|>", with: "")
                    .replacingOccurrences(of: "<|im_start|>", with: "")
                    .replacingOccurrences(of: "<|endoftext|>", with: "")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                let hasTools = (msg.toolCalls != nil && !msg.toolCalls!.isEmpty)
                let attachmentNotice = Self.localAttachmentNotice(for: msg)
                guard !cleanMsg.isEmpty || (msg.thinkingContent != nil && !msg.thinkingContent!.isEmpty) || hasTools || !attachmentNotice.isEmpty else { continue }

                if msg.role == .user {
                    promptString += "<role>HUMAN</role>\(cleanMsg)\(attachmentNotice)<|role_end|>"
                } else if msg.role == .assistant {
                    var assistantBody = ""
                    if let think = msg.thinkingContent, !think.isEmpty {
                        let cleanThink = think
                            .replacingOccurrences(of: "<think>", with: "")
                            .replacingOccurrences(of: "</think>", with: "")
                            .trimmingCharacters(in: .whitespacesAndNewlines)
                        assistantBody += "\n<think>\(cleanThink)</think>"
                    } else {
                        assistantBody += "\n<think></think>"
                    }
                    if !cleanMsg.isEmpty {
                        assistantBody += cleanMsg
                    }
                    // History reconstruction: if the stored content no longer carries the raw
                    // Ling-native call text, rebuild it from the structured ToolCallRecords.
                    if let calls = msg.toolCalls, !calls.isEmpty, !cleanMsg.contains("<tool_call>") {
                        for call in calls {
                            assistantBody += "\n<tool_call>\(call.name)"
                            for (k, v) in call.arguments {
                                assistantBody += "\n<arg_key>\(k)</arg_key>\n<arg_value>\(v)</arg_value>"
                            }
                            assistantBody += "\n</tool_call>"
                        }
                    }
                    promptString += "<role>ASSISTANT</role>\(assistantBody)<|role_end|>"

                    if let calls = msg.toolCalls, !calls.isEmpty {
                        var outputs: [String] = []
                        for call in calls {
                            if let out = call.output ?? call.error {
                                outputs.append(out)
                            }
                        }
                        if !outputs.isEmpty {
                            promptString += AgentHarness.shared.formatLingToolResponseTurn(
                                responses: outputs,
                                thinkingEnabled: thinkingEnabled,
                                includeAssistantPrefix: false
                            )
                        }
                    }
                }
            }
            if thinkingEnabled {
                promptString += "<role>ASSISTANT</role>\n<think>"
            } else {
                promptString += "<role>ASSISTANT</role>\n<think></think>"
            }
        } else {
            if !effectiveSystem.isEmpty {
                promptString += "<|im_start|>system\n\(effectiveSystem)<|im_end|>\n"
            }
            for msg in historyMessages {
                let cleanMsg = msg.content
                    .replacingOccurrences(of: "<|im_end|>", with: "")
                    .replacingOccurrences(of: "<|im_start|>", with: "")
                    .replacingOccurrences(of: "<|endoftext|>", with: "")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                let hasTools = (msg.toolCalls != nil && !msg.toolCalls!.isEmpty)
                let attachmentNotice = Self.localAttachmentNotice(for: msg)
                guard !cleanMsg.isEmpty || (msg.thinkingContent != nil && !msg.thinkingContent!.isEmpty) || hasTools || !attachmentNotice.isEmpty else { continue }

                if msg.role == .user {
                    promptString += "<|im_start|>user\n\(attachmentFragment(for: msg))\(cleanMsg)<|im_end|>\n"
                } else if msg.role == .assistant {
                    var assistantBody = ""
                    if modelSupportsThinking {
                        if let think = msg.thinkingContent, !think.isEmpty {
                            let cleanThink = think
                                .replacingOccurrences(of: "<think>", with: "")
                                .replacingOccurrences(of: "</think>", with: "")
                                .trimmingCharacters(in: .whitespacesAndNewlines)
                            assistantBody += "<think>\n\(cleanThink)\n</think>\n\n"
                        } else {
                            assistantBody += "<think>\n\n</think>\n\n"
                        }
                    }
                    if !cleanMsg.isEmpty {
                        assistantBody += cleanMsg + "\n"
                    }
                    // Rebuild the call only when the stored content no longer carries
                    // it (mirrors the Spark/Ling branches); otherwise the raw call is
                    // already in `cleanMsg` and rebuilding would print it twice.
                    if let calls = msg.toolCalls, !calls.isEmpty, !cleanMsg.contains("tool_call>") {
                        let isNanbeige = (modelConfig?.isNanbeige43Model == true)
                        for call in calls {
                            if isNanbeige {
                                // The family's own formatter owns the tag literals
                                // (AGENTS.md: never retype tag-bearing strings).
                                assistantBody += "\n" + ChatPromptFormatter.nanbeigeToolCallBlock(
                                    name: call.name,
                                    arguments: call.arguments
                                ) + "\n"
                                continue
                            }
                            assistantBody += "<tool_call>\n<function=\(call.name)>\n"
                            for (k, v) in call.arguments {
                                assistantBody += "<parameter=\(k)>\n\(v)\n</parameter>\n"
                            }
                            assistantBody += "</function>\n</tool_call>\n"
                        }
                    }
                    promptString += "<|im_start|>assistant\n\(assistantBody.trimmingCharacters(in: .whitespacesAndNewlines))<|im_end|>\n"

                    if let calls = msg.toolCalls, !calls.isEmpty {
                        var outputs: [String] = []
                        for call in calls {
                            if let out = call.output ?? call.error {
                                outputs.append(out)
                            }
                        }
                        if !outputs.isEmpty {
                            // No assistant prefix from this turn: the loop opens
                            // one per assistant message above, and asking for a
                            // second here put `<|im_start|>assistant\n` in the
                            // rebuilt prompt twice, so a post-tool turn could
                            // never extend the prefix the live continuation had
                            // pinned.
                            promptString += AgentHarness.shared.formatToolResponseTurn(
                                responses: outputs,
                                includeThinkSuffix: false,
                                includeAssistantPrefix: false
                            )
                        }
                    }
                }
            }
            if thinkingEnabled {
                promptString += "<|im_start|>assistant\n<think>\n"
            } else if modelSupportsThinking {
                // Prefill an empty closed <think>\n\n</think>\n\n block to guarantee reasoning models
                // (Nanbeige, DeepSeek-R1, QwQ) bypass reasoning entirely and output the direct answer!
                promptString += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            } else {
                promptString += "<|im_start|>assistant\n"
            }
        }
        return (promptString, turnImages)
    }

    // MARK: - Tokenizer Execution
    private func loadTokenizer(filePath: String) {
        do {
            let tok = try DynaMoeTokenizer(tokenizerPath: filePath)
            self.tokenizer = tok
            // New tokenizer: drop the grammar sampler's vocab-size-keyed token caches.
            GrammarConstrainedSampler.shared.invalidateTokenizerCaches()
            runTokenization(text: promptInput)
        } catch {
            tokenIDsOutput = "❌ Failed to load tokenizer.json: \(error.localizedDescription)"
        }
    }
    
    private func runTokenization(text: String) {
        guard let tokenizer = tokenizer else {
            tokenIDsOutput = "Load a tokenizer.json file to tokenize text"
            return
        }
        do {
            let ids = try tokenizer.encode(text: text)
            let decoded = try tokenizer.decode(ids: ids)
            tokenIDsOutput = "Tokens (\(ids.count)): \(ids) ➔ Decoded: \"\(decoded)\""
        } catch {
            tokenIDsOutput = "❌ Encoding Error: \(error.localizedDescription)"
        }
    }

    // MARK: - Autoregressive Generation & Sampling Engine

    private func buildCachedLayers(summary: ModelSummary) -> [CachedLayer] {
        return InferenceEngine.shared.buildCachedLayers(summary: summary, config: modelConfig)
    }

    private func sampleNextToken(
        logits: UnsafeMutablePointer<Float>,
        vocabSize: Int,
        contextTokens: [UInt32],
        temperature: Float,
        topP: Float,
        minP: Float,
        topK: Int,
        repetitionPenalty: Float,
        presencePenalty: Float = 0.0,
        eosTokenIds: [UInt32] = [],
        grammarMask: ((UnsafeMutablePointer<Float>, Int) -> Void)? = nil
    ) -> UInt32 {
        return InferenceEngine.sampleNextToken(
            logits: logits,
            vocabSize: vocabSize,
            contextTokens: contextTokens,
            temperature: temperature,
            topP: topP,
            minP: minP,
            topK: topK,
            repetitionPenalty: repetitionPenalty,
            presencePenalty: presencePenalty,
            eosTokenIds: eosTokenIds,
            grammarMask: grammarMask
        )
    }

    /// The Stop control's entry point. A manual `/compact` has no generation
    /// attached, so the button is the only way to interrupt it, and it acts on
    /// the conversation the user is looking at: when chat B is compacting while
    /// chat A generates, Stop belongs to B, and cancelling A's background turn
    /// from B's window is not what was asked for. Generation stops only when the
    /// visible conversation has no compaction to interrupt.
    private func stopVisibleWork() {
        if stopVisibleCompaction() { return }
        stopAutoregressiveGeneration()
    }

    /// Cancels the visible conversation's manual compaction, if one is running,
    /// and reports whether it handled the stop. Deliberately separate from
    /// `stopAutoregressiveGeneration`: callers that must tear a generation down
    /// (model switches, interrupt-and-send, teardown before a load) cannot be
    /// diverted by a compaction in whichever chat happens to be selected.
    @discardableResult
    private func stopVisibleCompaction() -> Bool {
        guard let visibleSessionId = selectedSessionId ?? sessions.first?.id,
              let run = manualCompactions[visibleSessionId] else { return false }
        // A local context pre-flight IS a turn (parked in `TurnStore` with its
        // assistant placeholder standing): let `stopAutoregressiveGeneration`
        // stop it through `stopGeneration` so the turn record, engine slot and
        // placeholder are all torn down together, not just the task handle.
        if turns.record(visibleSessionId)?.preflightToken != nil { return false }
        // `/compact` refuses to start while a turn runs, so this conversation
        // is not the one generating. The pass reports its own `.cancelled`
        // outcome when the summarizer request settles.
        run.task?.cancel()
        showStatus(
            "⏹ Stopping the compaction — the conversation is left unchanged.",
            sessionId: visibleSessionId
        )
        return true
    }

    /// Stops the VISIBLE conversation's turn, whichever backend it is on.
    ///
    /// Scoped to the conversation on screen rather than to "the" generation,
    /// because with several turns live there is no single one to mean. The old
    /// `liveTurnSessionId` was the store's only key, so "the live turn" and
    /// "the visible one" were the same fact by accident; here it is the rule.
    ///
    /// A Stop with nothing to name in this chat stops nothing: before slice 4
    /// every other conversation's turn was impossible, so "no record" could
    /// only mean a retry that had lost its own, and the old code cancelled
    /// deferred relaunches anyway. Now another chat's turn may be exactly what
    /// is not named, and cancelling it would be a Stop the operator aimed at a
    /// different conversation.
    ///
    /// `generationTeardownTask` and the queued relaunches stay whole-window,
    /// because a model swap and the interrupt path genuinely have to know when
    /// the ENGINE is free. They are not a user-facing scope: nothing here
    /// renames them, and `cancelDeferredRelaunches()` remains the whole-window
    /// form the local teardown needs.
    private func stopAutoregressiveGeneration() {
        guard let visibleSessionId = selectedSessionId ?? sessions.first?.id,
              turns.record(visibleSessionId) != nil else { return }
        stopGeneration(
            sessionId: visibleSessionId,
            cancellingQueuedRelaunches: { self.cancelDeferredRelaunches(sessionId: visibleSessionId) },
            statusText: "⏹ Generation stopped by user."
        )
    }

    /// Stops the turn holding the engine, named by the engine rather than by the
    /// selection. For the paths that must free the engine and have no opinion
    /// about which chat the operator is looking at — a load, a swap, a teardown.
    ///
    /// Returns false when the engine is idle, which is the honest answer to
    /// "stop the generation" when the only live turns are cloud ones.
    @discardableResult
    private func stopEngineTurn() -> Bool {
        guard let engineSessionId = turns.engineSessionId else { return false }
        stopGeneration(
            sessionId: engineSessionId,
            cancellingQueuedRelaunches: { self.cancelDeferredRelaunches() },
            statusText: "⏹ Generation stopped by user."
        )
        return true
    }

    /// Stops the turn only when it belongs to the conversation being deleted.
    ///
    /// Deleting the conversation that is generating used to leave its turn
    /// running with nowhere to write: the weights loop kept generating into a
    /// session it could no longer find (only the cloud loop had a vanished-
    /// session exit), kept the engine slot, and kept its subagents alive — work
    /// nothing on screen could see or stop. The queued sends are cancelled for
    /// that conversation only; another conversation's send is untouched.
    private func stopGenerationIfOwned(byDeletedSession sessionId: UUID) {
        if turns.record(sessionId) != nil {
            stopGeneration(
                sessionId: sessionId,
                cancellingQueuedRelaunches: { self.cancelDeferredRelaunches(sessionId: sessionId) },
                statusText: nil
            )
        }
        // The conversation is gone, so nothing of it survives — its identity
        // included. An identity outlives an ordinary end on purpose (a
        // continuation still arriving carries it), but there are no
        // continuations left to serve here, and keeping one entry per deleted
        // conversation is a leak the single-slot version could not have had.
        forgetTurn(sessionId)
    }

    /// What a Stop must tear down for one conversation, derived from the
    /// record and identity read BEFORE `cancelLocalContextPreflights` clears
    /// them. Pure so the pre-flight Stop contract is unit-testable without a
    /// live `ContentView`.
    nonisolated struct StopTeardownPlan: Equatable {
        var usedEngine: Bool
        var stoppedLiveTurn: Bool
        var engineTurnId: UInt64?
        var agentTurnId: UUID?
        var isPreflightPark: Bool
    }

    /// Whether `startAutoregressiveGeneration` treats a call as continuing an
    /// existing turn (carrying `agentTurnId`, `mode`, `guardState`, `toolSet`
    /// and `sampling`) rather than minting a fresh operator turn. A pre-flight
    /// relaunch passes `preservingTurnIdentity: true` so a step-0 compaction
    /// does not mint a new `agentTurnId` with `mode: nil`.
    nonisolated static func isTurnContinuation(
        agentStep: Int,
        isInThinkingContinuation: Bool,
        preservingTurnIdentity: Bool
    ) -> Bool {
        agentStep > 0 || isInThinkingContinuation || preservingTurnIdentity
    }

    nonisolated static func stopTeardownPlan(
        record: TurnRecord?,
        identity: TurnIdentity?
    ) -> StopTeardownPlan {
        let isPreflightPark = record?.preflightToken != nil
        let engineTurnId = record?.engineTurnId
        // A pre-flight park released its engine slot and runs only the AFM
        // summarizer: it must NOT publish an engine teardown that blocks the
        // next local send, even though its `kind` is `.localWeights` (so model
        // swaps still cancel it).
        let usedEngine = !isPreflightPark
            && (engineTurnId != nil || record?.kind.isLocalWeights == true)
        // A live turn (including one in pre-flight on step 1+ that already
        // spawned subagents and approvals) has a record and a turn identity;
        // Stop must cancel its approvals, questions and background subagents.
        let stoppedLiveTurn = record?.task != nil || (record != nil && identity != nil)
        return StopTeardownPlan(
            usedEngine: usedEngine,
            stoppedLiveTurn: stoppedLiveTurn,
            engineTurnId: engineTurnId,
            agentTurnId: identity?.agentTurnId,
            isPreflightPark: isPreflightPark
        )
    }

    private func stopGeneration(
        sessionId stoppedSessionId: UUID?,
        cancellingQueuedRelaunches: () -> Void,
        statusText: String?
    ) {
        // Read the record BEFORE cancelling pre-flights: `cancelLocalContextPreflights`
        // ends the turn record, and reading afterwards lost `identity` / `task`
        // and skipped cancelling the turn's background subagents and approvals
        // (`stoppedLiveTurn` came out false). Reading first also keeps the
        // turn's `agentTurnId` available for `SubagentManager.cancelTurnRuns`.
        let record = turns.record(stoppedSessionId)
        let stoppedTurnIdentity = turns.identity(stoppedSessionId)
        let plan = Self.stopTeardownPlan(record: record, identity: stoppedTurnIdentity)
        let cancelledTask = record?.task
        let engineTurnId = plan.engineTurnId
        // Cancel any local context pre-flight for this session: its compaction
        // task is not a launched engine turn, and leaving it (or its
        // `manualCompactions` entry) standing blocks the next send and lets a
        // stopped turn relaunch itself.
        cancelLocalContextPreflights(sessionId: stoppedSessionId)
        let hadActiveGenerationTask = cancelledTask != nil
        let usedEngine = plan.usedEngine
        // Shield the generating session from retention *before* clearing its
        // record, since that flip can trigger a retention pass while the
        // cancelled task is still unwinding and appending to it. The session
        // stays protected until the task actually exits, then retention runs
        // again to prune it if it truly fell out of the window.
        if let cancelled = cancelledTask, let sessionId = stoppedSessionId {
            retainRetentionProtection(sessionId)
            // The teardown slot is identified by a token: two stops can overlap
            // once several turns are live, and the earlier task exiting must not
            // nil the later one's handle — that would reopen the engine gate
            // while the second cancelled task was still inside a kernel.
            let teardownToken = UUID()
            let teardown = Task { @MainActor in
                await cancelled.value
                self.releaseRetentionProtection(sessionId)
                self.applyChatRetention()
                guard self.generationTeardownToken == teardownToken else { return }
                self.generationTeardownTask = nil
                self.generationTeardownToken = nil
                // The isGeneratingText observer deliberately skips reconciliation
                // while a teardown is pending, and this clearing produces no later
                // state change, so restore the selected conversation's model here
                // unless an interrupt replacement is already taking over. Otherwise
                // a stopped background turn would leave the engine on its model and
                // the next ordinary send would run on it.
                if self.interruptSendTask == nil {
                    self.reconcileEngineWithSelection()
                }
                // The engine is free here too, and this is the path a LAUNCHED
                // turn takes (its end leaves a teardown rather than reaching
                // `endTurn`'s engine-free branch), so a queued prompt that was
                // waiting on it is retried from here as well.
                self.retryQueuedPromptsAwaitingEngine()
            }
            if usedEngine {
                generationTeardownTask = teardown
                generationTeardownToken = teardownToken
            }
        }
        // A send waiting for the engine slot has published a QUEUED record
        // with no task (`park` drops the finished step's handle) while the
        // turn identity stays set. Gating delegated work on the task alone
        // therefore let Stop skip the subagents step 0 had already spawned —
        // including a local run holding the slot this continuation was waiting
        // for. The TURN is the scope, and a fresh queued send mints a new turn
        // id with no children, so it stays skipped.
        let stoppedLiveTurn = plan.stoppedLiveTurn
        // One write instead of the old `isGeneratingText = false` plus the two
        // separate identities: nothing in it can survive the turn it names.
        // It also ends the visible row's mark synchronously — the flag's
        // observer clears the rest a SwiftUI update pass later, and a row that
        // kept breathing through a Stop the operator just pressed would read
        // as a control that did not work.
        endTurn(stoppedSessionId)
        if stoppedSessionId == nil {
            // Stop with no record to name: the rolling retry that stopped a
            // turn it could not identify. Reconcile rather than clear, so a row
            // the store still names is left alone.
            reconcileSessionActivity()
        }
        // Cancel the ENGINE turn this window launched, by the id the launch
        // returned. The old priority-blind `cancelActiveTurn()` stopped
        // whatever the engine was running: a cloud chat turn has a
        // `generationTask` but no engine turn, so a Stop there aborted an
        // unrelated background subagent step or server request. An id the
        // engine no longer recognises is a no-op, so a stale handle is inert.
        if hadActiveGenerationTask {
            if let engineTurnId {
                _ = CompletionEngine.shared.cancelTurn(id: engineTurnId)
            }
        }
        cancelledTask?.cancel()
        // A send queued behind a cancellation or a busy slot is still THIS
        // operator's intent to run, so Stop must reach it too: the preemption
        // retry and the slot-wait tasks re-call the send when the engine comes
        // free, and without this they resurrected a stopped turn.
        cancellingQueuedRelaunches()
        // Approvals are cancelled by SCOPE, never process-wide. The old
        // `cancelAll()` declined every parked card in every conversation,
        // including a background run this Stop is written to spare. The
        // coordinator's own cards belong to this session; a child run's card
        // belongs to the run, and is declined just before its task is stopped.
        if stoppedLiveTurn, let stoppedSessionId {
            ActionApprovalManager.shared.cancel(scope: .session(stoppedSessionId))
            UserQuestionCenter.shared.cancel(scope: .session(stoppedSessionId))
        }
        // Delegation is part of the turn: a Stop must not leave a child working
        // on work the operator has abandoned. Skip when no live turn was
        // running (e.g. a queued fresh send aborted before launching), so Stop
        // does not cancel an earlier turn's subagents or fall back to
        // session-wide cancellation.
        if stoppedLiveTurn, let stoppedSessionId {
            // Cancellation is scoped to the TURN. The session-wide form reaches
            // runs spawned by EARLIER turns of the same conversation, and a
            // cancelled run's worktree is the only full copy of its work — a
            // Stop must not destroy either. The minted turn id covers exactly
            // what this send spawned (its continuations carry the same id); the
            // session-wide cancel stays as the fallback for paths that never
            // minted one.
            if let turnId = stoppedTurnIdentity?.agentTurnId {
                let runIds = SubagentManager.shared.liveRunIds(parentTurnId: turnId)
                for runId in runIds {
                    ActionApprovalManager.shared.cancel(scope: .subagentRun(runId))
                }
                SubagentManager.shared.cancelTurnRuns(parentTurnId: turnId)
            } else {
                let runIds = SubagentManager.shared.liveRunIds(sessionId: stoppedSessionId)
                for runId in runIds {
                    ActionApprovalManager.shared.cancel(scope: .subagentRun(runId))
                }
                SubagentManager.shared.cancelSession(sessionId: stoppedSessionId)
            }
        }
        if let statusText {
            // Scoped to the conversation this Stop named: the line describes
            // that chat's turn and must not float over another.
            showStatus(statusText, sessionId: stoppedSessionId)
        }
    }

    // MARK: - Session activity (sidebar read model)

    /// Publishes a conversation's live turn, or moves its phase.
    ///
    /// Every write goes through here rather than through the registry
    /// directly, for one reason: this is the single place that knows the
    /// KIND of the turn, and re-deriving it at five call sites is how a row
    /// ends up wearing the local mark for a cloud turn. The kind comes from the
    /// live `TurnRecord` when one stands (`SessionActivity.Kind.resolve` takes
    /// it first) because that is the admission's own answer, the one the gate
    /// and the dispatch used; the conversation's model fields are only the
    /// fallback for a row with no record, and they can move under a turn in a
    /// way the record cannot. So the icon and the wire cannot disagree about
    /// which backend a chat is on.
    ///
    /// A nil `sessionId` writes nothing: a turn with no conversation has no
    /// row to draw.
    private func publishSessionActivity(
        _ phase: SessionActivity.Phase,
        sessionId: UUID?,
        provider: CloudProvider? = nil
    ) {
        guard let sessionId else { return }
        let existing = activityRegistry.activity(for: sessionId)
        // The precedence lives in `SessionActivity.Kind.resolve`, which is pure
        // and tested; this supplies the window's facts. The send path's own
        // provider is the truth, and a standing entry is only consulted when
        // nothing more specific is known, which is the queued case (the send
        // has not resolved a provider yet). `providerDisplayName` is the one
        // field that deliberately survives a re-begin: a queued send re-asserts
        // its row without having resolved a provider, and dropping the name
        // captured by the earlier begin would blank the tooltip of a turn that
        // is still the same turn.
        let session = sessions.first(where: { $0.id == sessionId })
        let kind = SessionActivity.Kind.resolve(
            // The turn's own backend, recorded at admission: the same answer
            // the gate and the dispatch took, so the row cannot wear a mark
            // for a backend the turn is not on.
            recordKind: turns.record(sessionId)?.kind,
            explicitProviderId: provider?.id,
            standingKind: existing?.kind,
            cloudProviderId: session.flatMap { cloudModelResolution(for: $0)?.provider.id },
            usesAppleFoundationModel: session.map(sessionUsesAppleFoundationModel) ?? false
        )
        activityRegistry.begin(
            SessionActivity(
                sessionId: sessionId,
                kind: kind,
                phase: phase,
                providerDisplayName: provider?.displayName
                    ?? existing?.providerDisplayName
            )
        )
    }

    /// Ends every row that no live record accounts for.
    ///
    /// The sidebar's read model is a mirror of `turns`, so the honest question
    /// is never "is anything generating" but "which rows does the store still
    /// name". Asking it here — against the registry's own keys at the moment
    /// of the call — is what makes the reconciliation total AND exact: a row
    /// whose record exists is never cleared, and a row whose record is gone
    /// never survives. Idempotent, and publishing nothing when the two already
    /// agree.
    private func reconcileSessionActivity() {
        for sessionId in activityRegistry.runningSessionIds.subtracting(turns.liveSessionIds) {
            activityRegistry.end(sessionId: sessionId)
        }
    }

    /// Drops a parked record, but only the park its own task created. See
    /// `TurnStore.endPark` for why the token and not `isQueued` is the guard.
    ///
    /// Returns whether this token owned the standing park. The callers use that
    /// to decide whether the queued activity mark is theirs to clear: a
    /// preemption retry re-parks under a NEW token while the abandoned outer
    /// task is still unwinding, and the outer task must not clear the inner
    /// wait's clock.
    @discardableResult
    private func endPark(sessionId: UUID?, token: UUID) -> Bool {
        guard let sessionId, turns.endPark(sessionId: sessionId, token: token) else { return false }
        activityRegistry.end(sessionId: sessionId)
        return true
    }

    /// True when some conversation OTHER than `sessionId` is still generating.
    ///
    /// The question `AgentHarness.anotherTurnIsGenerating` needs answered, and
    /// only the window can answer it: the turn store is the sole authority on
    /// which turns are live, and the harness deliberately knows nothing about
    /// it (see the task-local's own comment). Excludes the asking turn because a
    /// turn's own tool call must never defer its own upkeep: a `tools_load` that
    /// refused to install itself would leave the model calling a tool its
    /// grammar does not describe — the exact failure `syncGrammar`'s deferral
    /// exists to avoid, one turn over.
    private func anotherTurnIsGenerating(besides sessionId: UUID?) -> Bool {
        turns.liveSessionIds.contains { $0 != sessionId }
    }

    /// Runs a tool call with the grammar registry's one-writer rule in force.
    ///
    /// A tool call is the moment a registry rebuild is allowed to land (the
    /// engine is idle between steps), so it is also the moment the rule has to be
    /// published: the harness may rebuild only when no NEIGHBOUR is generating.
    /// Wrapping it here rather than at each of the four dispatch sites keeps the
    /// answer and the harness's rule in one place.
    ///
    /// `sessionId` is the turn's, so the asking turn does not count itself.
    private func withTurnGrammarGuard<T>(
        sessionId: UUID?,
        _ body: () async -> T
    ) async -> T {
        await AgentHarness.$anotherTurnIsGenerating.withValue(
            anotherTurnIsGenerating(besides: sessionId)
        ) {
            await body()
        }
    }

    /// Rewrites the prompt's tools block for the turn that owns `sessionId`.
    ///
    /// Every refresh in the agent loop goes through here so the block is
    /// rendered from THAT turn's set. Called unbound (the historical form) it
    /// read the process default, so a `tools_load` the turn had just made was
    /// missing from the refreshed block and the continuation did not re-encode
    /// for it — the model then acted on a surface its grammar allowed and its
    /// prompt did not describe.
    private func refreshingLoadedToolsSection(
        inPrompt prompt: String,
        mode: AgentMode,
        sessionId: UUID?
    ) -> String {
        AgentHarness.$activeTurnToolSet.withValue(turns.toolSet(for: sessionId)) {
            AgentHarness.shared.refreshingLoadedToolsSection(
                inPrompt: prompt, mode: mode,
                isNemoChonkModel: modelConfig?.isNemoChonkModel == true
            )
        }
    }

    /// Marks a live turn as spending time in a tool rather than in the model.
    ///
    /// Called immediately around each tool dispatch — and deliberately NOT
    /// around the HITL approval that precedes it, which is time a human is
    /// deciding, not time a tool is running (that gets `.awaitingApproval`
    /// instead). The wrap is `defer`-based so a throwing or cancelled call still
    /// puts the row back.
    ///
    /// The phase restored is the one found on the way in, not a hardcoded
    /// `.streaming`: a turn whose first agent step is a tool call has not
    /// produced a token yet, and marking it "generating" on the way out would
    /// claim a first token that never arrived.
    private func withToolActivity<T>(
        sessionId: UUID?,
        _ body: () async -> T
    ) async -> T {
        guard let sessionId,
              let priorPhase = activityRegistry.activity(for: sessionId)?.phase else {
            return await body()
        }
        activityRegistry.setPhase(.runningTool, for: sessionId)
        defer { activityRegistry.setPhase(priorPhase, for: sessionId) }
        return await body()
    }

    /// Runs a wait on a human with the row parked on `phase` (`.awaitingApproval`
    /// or `.awaitingInput`).
    ///
    /// The wait is a human's, not the model's: the row stops pulsing and shows a
    /// hand (or a question mark), so a background agent parked on a card in
    /// another chat is visible instead of looking productive. The phase found on
    /// the way in is restored on the way out, and the restore is `defer`-based for
    /// the reason `withToolActivity`'s is: the guarantee has to belong to the
    /// callee, not to `waitForApproval`'s current habit of answering `false`
    /// instead of throwing.
    ///
    /// One wrapper for BOTH tool loops. The weights loop restored with a plain
    /// statement after its `await` while the cloud loop used a `defer`, and the
    /// asymmetry was not a difference in the hazard — a `defer` cannot span an
    /// `await`, so the fix that reached one call site could not be written the
    /// same way at the other. Wrapping it here is what lets both have it.
    ///
    /// The restore goes through `restoreParkedPhase`, not `publishSessionActivity`:
    /// a Stop during the wait ends the turn AND its row, and re-publishing would
    /// mint a fresh row for a conversation that no longer has a turn. See that
    /// method for the sequence.
    private func withParkedPhase<T>(
        sessionId: UUID?,
        phase: SessionActivity.Phase,
        _ body: () async -> T
    ) async -> T {
        guard let sessionId,
              let priorPhase = activityRegistry.activity(for: sessionId)?.phase else {
            return await body()
        }
        publishSessionActivity(phase, sessionId: sessionId)
        defer {
            activityRegistry.restoreParkedPhase(
                priorPhase,
                for: sessionId,
                parkedAt: phase
            )
        }
        return await body()
    }

    // MARK: - ask_user (Plan Mode's refining questions)

    /// Mutates one tool record in a conversation's transcript.
    ///
    /// One lookup for every `ask_user` write (awaiting, answered, cancelled),
    /// so the three cannot disagree about which record they address. Runs on the
    /// main actor because `sessions` is main-actor state; the weights loop calls
    /// it from its detached task through an `await` hop. Returns false when the
    /// conversation, message or record is gone, which `AskUserInteraction` turns
    /// into a tool error instead of parking an invisible question.
    @MainActor
    @discardableResult
    private func updateToolRecord(
        sessionId: UUID,
        messageId: UUID?,
        recordId: UUID,
        _ mutate: (inout ToolCallRecord) -> Void
    ) -> Bool {
        guard let messageId,
              let sIdx = sessions.firstIndex(where: { $0.id == sessionId }),
              let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == messageId }),
              var calls = sessions[sIdx].messages[mIdx].toolCalls,
              let cIdx = calls.firstIndex(where: { $0.id == recordId }) else { return false }
        mutate(&calls[cIdx])
        sessions[sIdx].messages[mIdx].toolCalls = calls
        return true
    }

    /// Binds `ask_user`'s shared in-turn flow to this view: the session record
    /// lookup, the status line and the parked sidebar phase.
    ///
    /// ONE path for both tool loops (`executeCloudToolCalls` and the weights loop
    /// in `startAutoregressiveGeneration`). The flow itself — parse, park, wait,
    /// finish the record, result JSON — lives in `AskUserInteraction.run`, which
    /// tests drive directly. A malformed call is answered with an error and never
    /// draws a card; a cancelled wait (Stop, interrupt, quit) resolves as an error
    /// so the record never stays parked with no continuation behind it.
    @MainActor
    private func runAskUserCall(
        call: ParsedToolCall,
        recordId: UUID,
        sessionId: UUID,
        messageId: UUID?
    ) async -> (resultJSON: String, status: ToolExecutionStatus) {
        let outcome = await AskUserInteraction.run(
            arguments: call.arguments,
            recordId: recordId,
            sessionId: sessionId,
            updateRecord: { mutate in
                self.updateToolRecord(
                    sessionId: sessionId,
                    messageId: messageId,
                    recordId: recordId,
                    mutate
                )
            },
            announce: { message in
                self.showStatus(message, sessionId: sessionId)
            },
            park: { body in
                await self.withParkedPhase(sessionId: sessionId, phase: .awaitingInput, body)
            }
        )
        return (outcome.resultJSON, outcome.status)
    }

        /// Selects the conversation a subagent notification tap names, so the
    /// session-scoped inspector the tap is about to open lists that run.
    /// A tap with no session, or one whose conversation is gone, only opens
    /// the drawer (the delegate has already done that).
    private func revealConversationForSubagentRun(_ note: Notification) {
        guard let info = note.userInfo as? [String: Any],
              let raw = info["sessionId"] as? String,
              let sessionId = UUID(uuidString: raw) else { return }
        if sessions.contains(where: { $0.id == sessionId }) {
            selectedSessionId = sessionId
            pendingRevealSessionId = nil
        } else if !hasAttemptedInitialLoad {
            // The tap can arrive while the history load is still decoding. Hold
            // it rather than discarding it; `applyPendingReveal` runs after the
            // load and selects it when the conversation exists.
            pendingRevealSessionId = sessionId
        }
    }

    private func applyPendingReveal() {
        guard let pending = pendingRevealSessionId else { return }
        if sessions.contains(where: { $0.id == pending }) {
            selectedSessionId = pending
            pendingRevealSessionId = nil
        } else if hasAttemptedInitialLoad {
            // Loaded and still absent: the conversation really is gone.
            pendingRevealSessionId = nil
        }
    }

    // MARK: - Apple Foundation Model (System On-Device) Generation

    /// One chat turn on Apple's system on-device Foundation Model (macOS 26+,
    /// Apple Intelligence enabled). Mirrors the UI contract of
    /// `startAutoregressiveGeneration` — generation identity
    /// (`ownsTurn`), streaming message updates, stop-button cancellation,
    /// and queued-prompt draining — without any of the weights/Metal/KV-cache
    /// machinery. Plain chat only: no tool parsing, grammar masking, JetSpec, or
    /// prefix caching. Token counts are character-based approximations because
    /// the macOS 26 streaming API does not report per-chunk token usage.
    /// Returns true once the turn is started, false when no turn ran (the
    /// on-device model is unavailable and the reason was recorded into the
    /// placeholder message instead). This is NOT `handleSendMessage`'s "was the
    /// send accepted" answer: the caller keeps returning true for a recorded
    /// failure, because the user/assistant pair is already in the conversation,
    /// but it must not treat a started-less turn as delivery of a subagent
    /// report.
    @discardableResult
    private func startAppleFoundationModelGeneration(
        sessionId: UUID,
        messageId: UUID,
        userPrompt: String,
        instructionsText: String,
        responseTokenCeiling: Int? = nil
    ) -> Bool {
        let availability = AppleFoundationModelService.checkAvailability()
        guard case .ready = availability else {
            let err = "⚠️ Apple Foundation Model unavailable — \(availability.statusText)"
            if let sIdx = sessions.firstIndex(where: { $0.id == sessionId }),
               let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == messageId }) {
                sessions[sIdx].messages[mIdx].content = err
                sessions[sIdx].messages[mIdx].isThinking = false
            }
            showStatus(err, kind: .warning)
            return false
        }

        // The on-device model neither takes the engine nor runs the tool loop,
        // so its record claims neither resource: that is what lets a cloud turn
        // keep streaming while this one answers.
        let myGenerationId = turns.begin(
            sessionId: sessionId,
            isContinuation: false,
            kind: .appleFoundationModel,
            runsAgentLoop: false,
            // The on-device model runs no tool loop, so it gets no tool set and
            // the mode is inert. Passed as `.code` rather than resolved from the
            // conversation, which is not in scope this early in the send -- and
            // the parameter has no default precisely so that this is a stated
            // choice.
            agentMode: .code,
            // The on-device model takes its instructions as a parameter and
            // samples with the framework's own defaults, so it reads none of
            // these. Recorded anyway, for the same reason the cloud path does:
            // a record that leaves the field nil is indistinguishable from a
            // PARK, and "this turn has no settings" is a claim only a park may
            // make.
            sampling: TurnSamplingSnapshot(
                temperature: temperature,
                topP: topP,
                minP: minP,
                topK: topK,
                repetitionPenalty: repetitionPenalty,
                presencePenalty: presencePenalty,
                maxNewTokens: maxNewTokens,
                systemPrompt: systemPrompt
            )
        )
        publishSessionActivity(.preparing, sessionId: sessionId)
        // The same turn identity the weights and cloud paths mint. The
        // on-device model has no tool loop, but `Stop` scopes delegated work by
        // this id: leaving the PREVIOUS turn's identity in place let a Stop on
        // an AFM turn cancel subagents an earlier turn had spawned.
        let afmTurnId = UUID()
        turns.beginIdentity(sessionId: sessionId, agentTurnId: afmTurnId)
        // Deliberately no `AgentHarness.currentSessionId`/`currentTurnId`
        // stamp here: those are the tool dispatcher's last-resort fallback, and
        // this turn binds no tool surface at all. The on-device model runs no
        // tools, and it is admitted BESIDE a live agent turn, so a stamp could
        // only overwrite that turn's identity.
        // A turn's counters start at zero for THIS conversation. The finalizer
        // writes the last figure before `endTurn` removes the record, so
        // nothing outlives the turn: this write exists to clear whatever the
        // conversation's previous turn left for its header, not to keep it.
        turns.setTelemetry(TurnTelemetry(), for: sessionId)
        // Progress, not an outcome: the on-device model spools up its session and
        // ingests the prompt before any content flows, which is longer than the
        // six seconds an informational pill lives, so the window would go silent
        // while the work it named was still running.
        let afmStatusId = showStatus(
            StatusNoticePolicy.appleFoundationModelGeneratingText,
            kind: .progress,
            sessionId: sessionId
        )
        if let sIdx = sessions.firstIndex(where: { $0.id == sessionId }),
           let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == messageId }) {
            // Same plumbing the weights path uses during prefill: keeps the
            // header pill and the in-bubble spinner lit through the on-device
            // model's session spin-up and prompt ingestion before content flows.
            sessions[sIdx].messages[mIdx].prefillStatus = "🍎 Apple Foundation Model — composing…"
        }

        // The active profile drives temperature (clamped to the model's 0…1
        // range) and the response ceiling (clamped to its small context);
        // penalties, Min-P, and Top-P have no on-device equivalent and are ignored.
        // A caller that derived a window-fitting ceiling passes it; nil keeps
        // the user's setting.
        let profileTemperature = Double(temperature)
        let responseCeiling = responseTokenCeiling ?? maxNewTokens
        let generationStartTime = CFAbsoluteTimeGetCurrent()

        // This Task is deliberately non-detached: it inherits the enclosing
        // @MainActor (this target defaults actor isolation to MainActor), so
        // every state write below — including inside the onPartial callback,
        // which runs synchronously on this same task — is statically
        // main-actor-isolated and needs no MainActor.run hops. The weights
        // loop uses Task.detached because its per-token Metal work must not
        // occupy the main actor; this path only suspends on the on-device
        // model's snapshots between paced reveals, so nothing blocks here.
        // The framework re-sends the whole context (persona + history
        // transcript) every turn and reports no token accounting, so the
        // session odometer's input side uses the same character-based
        // approximation. The stored figure is the CONTEXT SIZE, like every
        // other backend (see `ChatSession.contextTokenBase`): this turn's
        // assembled input, not the previous total plus it, which counted the
        // same history again on every turn and jumped by a whole conversation
        // when a chat moved here from a cloud model. Streaming and
        // finalization add the generated tokens on top of this base.
        let afmTurnInputTokens = AppleFoundationModelService.approximateTokenCount(for: instructionsText)
            + AppleFoundationModelService.approximateTokenCount(for: userPrompt)
        let afmCumulativeBase = ChatSession.contextTokenBase(promptTokenCount: afmTurnInputTokens)
        if let sIdx = sessions.firstIndex(where: { $0.id == sessionId }) {
            sessions[sIdx].seedContextTotal(promptTokenCount: afmTurnInputTokens)
        }

        // In-app turn log for the on-device path — the same row contract as
        // a weights turn (see `startAutoregressiveGeneration`): success,
        // failure, and stop each record exactly one row, bodies follow the
        // Store Request Content toggle, and the streamed partials reach the
        // row on a stop or failure. The availability pre-flight above stays
        // unlogged like an engine launch failure: the chat surface owns that
        // error display. The request-side analog of the weights path's
        // rendered prompt is what the framework actually sees this turn:
        // the assembled instructions plus the user message.
        let turnLog = ServerRequestLog.chatTurnLog(
            model: AppleFoundationModelService.displayName,
            inputTokens: afmTurnInputTokens,
            isAgentTurn: false,
            prompt: instructionsText.isEmpty ? userPrompt : instructionsText + "\n\n" + userPrompt
        )

        let afmTask = Task(priority: .userInitiated) {
            // The progress pill lives exactly as long as this task. The success
            // path replaces it with the outcome status, which has its own
            // identity, so retracting here cannot take that down — it only stops
            // a stopped or failed turn leaving a spinner behind.
            defer { self.clearStatus(ifIdentity: afmStatusId) }
            var latestPartial = ""
            var sawFirstPartial = false
            var firstPartialAt = 0.0
            var lastUIUpdateTime = 0.0

            // Cancellation and error exits below bypass the success finalizer,
            // so the odometer would otherwise be left at the last throttled
            // streaming write and drop the tail of the final snapshot.
            // Committing here — only while this task still owns the generation,
            // which holds because a replacement cannot start until this task
            // returns — keeps stopped and failed turns fully counted.
            func commitOdometerTail() {
                guard !latestPartial.isEmpty, self.ownsTurn(sessionId: sessionId, generationId: myGenerationId),
                      let sIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) else { return }
                self.sessions[sIdx].cumulativeTokenCount = afmCumulativeBase
                    + AppleFoundationModelService.approximateTokenCount(for: latestPartial)
            }

            do {
                latestPartial = try await AppleFoundationModelService.streamChatTurn(
                    prompt: userPrompt,
                    instructions: instructionsText.isEmpty ? nil : instructionsText,
                    temperature: profileTemperature,
                    maximumResponseTokens: responseCeiling
                ) { partialText in
                    latestPartial = partialText
                    // The row's first-token stamp, mirroring the weights loop's
                    // first frame (first caller wins; an empty snapshot still
                    // proves the model began answering).
                    turnLog.noteFirstToken()
                    // 60fps-throttled streaming UI updates, mirroring the weights path.
                    let now = CFAbsoluteTimeGetCurrent()
                    if now - lastUIUpdateTime < 0.016 { return }
                    lastUIUpdateTime = now
                    if !sawFirstPartial {
                        sawFirstPartial = true
                        firstPartialAt = now
                    }
                    guard self.ownsTurn(sessionId: sessionId, generationId: myGenerationId) else { return }
                    let elapsed = max(now - generationStartTime, 0.001)
                    let approxTokens = AppleFoundationModelService.approximateTokenCount(for: partialText)
                    let tokPerSec = Double(approxTokens) / elapsed
                    self.activityRegistry.setPhase(.streaming, for: sessionId)
                    self.turns.setTelemetry(
                        TurnTelemetry(tokensPerSecond: tokPerSec, totalTokens: approxTokens),
                        for: sessionId
                    )
                    if let sIdx = self.sessions.firstIndex(where: { $0.id == sessionId }),
                       let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == messageId }) {
                        if self.sessions[sIdx].messages[mIdx].prefillStatus != nil {
                            // First visible characters: retire the composing pill.
                            self.sessions[sIdx].messages[mIdx].prefillStatus = nil
                        }
                        self.sessions[sIdx].messages[mIdx].content = partialText
                        // Keep activity fresh so retention sees the streaming turn.
                        self.sessions[sIdx].messages[mIdx].timestamp = Date()
                        self.sessions[sIdx].messages[mIdx].tokenCount = approxTokens
                        self.sessions[sIdx].messages[mIdx].tokensPerSec = tokPerSec
                        self.sessions[sIdx].messages[mIdx].timeToFirstTokenSeconds = max(firstPartialAt - generationStartTime, 0.0)
                        // Keep the odometer ticking with the streamed tokens so
                        // the header counter grows live like the weights path.
                        // Empty snapshots (the speaker-label retraction reset)
                        // carry the UI-stat floor of one token, so they must
                        // contribute zero here.
                        self.sessions[sIdx].cumulativeTokenCount = afmCumulativeBase + (partialText.isEmpty ? 0 : approxTokens)
                    }
                }
            } catch {
                // The turn ends here instead of in the success finalizer below —
                // stopped, superseded, or errored — so the odometer needs the
                // tail of the final snapshot either way.
                commitOdometerTail()
                // Stop-button cancellation throws out of the stream iteration;
                // whatever partial text already streamed stays in the message.
                if Task.isCancelled || !self.ownsTurn(sessionId: sessionId, generationId: myGenerationId) {
                    // Same cancelled-turn contract as the weights path: a user
                    // stop is informational (200 with the stop message), never
                    // an error; a stream closing some other way before a result
                    // is exceptional, and still owes the row its partial text.
                    turnLog.recordChatTurn(
                        status: Task.isCancelled ? 200 : 500,
                        errorMessage: Task.isCancelled ? "⏹ Generation stopped by user." : "Generation stream closed without a result",
                        outputTokens: AppleFoundationModelService.recordedOutputTokenCount(for: latestPartial),
                        finishReason: nil,
                        thinking: "",
                        response: latestPartial,
                        toolCalls: []
                    )
                    return
                }
                let errText = "⚠️ Apple Foundation Model error: \(error.localizedDescription)"
                self.endTurn(sessionId)
                self.showStatus(errText, kind: .warning, sessionId: sessionId)
                if let sIdx = self.sessions.firstIndex(where: { $0.id == sessionId }),
                   let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == messageId }) {
                    let partialPrefix = latestPartial.isEmpty ? "" : latestPartial + "\n\n"
                    self.sessions[sIdx].messages[mIdx].prefillStatus = nil
                    self.sessions[sIdx].messages[mIdx].content = partialPrefix + errText
                    self.sessions[sIdx].messages[mIdx].isThinking = false
                }
                // The row keeps the failure shape the weights path uses: the
                // error text the chat surface displays, plus the partial text
                // generated before the failure (its approximate token count
                // stands in for the engine's exact count — the macOS 26
                // streaming API reports no token usage).
                turnLog.recordChatTurn(
                    status: 500,
                    errorMessage: errText,
                    outputTokens: AppleFoundationModelService.recordedOutputTokenCount(for: latestPartial),
                    finishReason: nil,
                    thinking: "",
                    response: latestPartial,
                    toolCalls: []
                )
                // The turn failed, but queued prompts must not wait on a
                // generation that will never complete: drain exactly like the
                // success path does.
                self.dequeueAndRunNextPromptIfNeeded(sessionId: sessionId)
                return
            }

            // A cancelled or superseded task must not finalize: the replacement
            // generation owns the UI flags and task handle now (see
            // `ownsTurn`). The streamed partial text already landed in the
            // message and is intentionally preserved.
            if Task.isCancelled || !self.ownsTurn(sessionId: sessionId, generationId: myGenerationId) {
                commitOdometerTail()
                turnLog.recordChatTurn(
                    status: Task.isCancelled ? 200 : 500,
                    errorMessage: Task.isCancelled ? "⏹ Generation stopped by user." : "Generation stream closed without a result",
                    outputTokens: AppleFoundationModelService.recordedOutputTokenCount(for: latestPartial),
                    finishReason: nil,
                    thinking: "",
                    response: latestPartial,
                    toolCalls: []
                )
                return
            }

            let finalElapsed = max(CFAbsoluteTimeGetCurrent() - generationStartTime, 0.001)
            let finalText = latestPartial
            let approxTokens = AppleFoundationModelService.approximateTokenCount(for: finalText)
            let finalTokPerSec = Double(approxTokens) / finalElapsed

            // BEFORE `endTurn`, not after: the counters describe the turn that
            // is ending, and a write that lands afterwards would report a figure
            // for a conversation the store no longer names. The row is drawn
            // from the message's own stats by then, so this is the last write
            // that store entry ever gets.
            self.turns.setTelemetry(
                TurnTelemetry(tokensPerSecond: finalTokPerSec, totalTokens: approxTokens),
                for: sessionId
            )
            self.endTurn(sessionId)
            self.showStatus("🍎 Generated ~\(approxTokens) tokens in \(String(format: "%.2f", finalElapsed * 1000.0)) ms (\(String(format: "%.1f", finalTokPerSec)) tok/s)")

            if let sIdx = self.sessions.firstIndex(where: { $0.id == sessionId }),
               let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == messageId }) {
                self.sessions[sIdx].messages[mIdx].prefillStatus = nil
                self.sessions[sIdx].messages[mIdx].content = finalText
                self.sessions[sIdx].messages[mIdx].timestamp = Date()
                self.sessions[sIdx].messages[mIdx].isThinking = false
                self.sessions[sIdx].messages[mIdx].tokenCount = approxTokens
                self.sessions[sIdx].messages[mIdx].tokensPerSec = finalTokPerSec
                // An empty response floors at one token for the UI stats, but
                // the odometer must not count a token that was never generated.
                self.sessions[sIdx].cumulativeTokenCount = afmCumulativeBase + (finalText.isEmpty ? 0 : approxTokens)
                if sawFirstPartial {
                    self.sessions[sIdx].messages[mIdx].timeToFirstTokenSeconds = max(firstPartialAt - generationStartTime, 0.0)
                }
            }
            // Success: one 200 row with the turn's final text and its
            // approximate token count. No finish reason and no thinking —
            // plain chat is the only on-device mode, and the framework
            // reports neither a stop reason nor token usage.
            turnLog.recordChatTurn(
                status: 200,
                errorMessage: nil,
                outputTokens: AppleFoundationModelService.recordedOutputTokenCount(for: finalText),
                finishReason: nil,
                thinking: "",
                response: finalText,
                toolCalls: []
            )
            self.dequeueAndRunNextPromptIfNeeded(sessionId: sessionId)
        }
        turns.setTask(afmTask, for: sessionId)
        return true
    }

    // MARK: - Connected Cloud Provider Generation

    /// One chat turn on a connected cloud provider.
    ///
    /// Mirrors the UI contract of `startAppleFoundationModelGeneration` —
    /// generation identity (`ownsTurn`), streaming message updates,
    /// stop-button cancellation, and queued-prompt draining — without any
    /// weights, Metal, or KV-cache machinery. The provider owns templating, so
    /// history travels as a messages array and is re-assembled from the session
    /// on every step, which is also what replays the tool exchange.
    ///
    /// With `isAgentTurn`, the turn runs the agent loop through the provider's
    /// NATIVE function calling instead of a parsed XML dialect: loaded tool
    /// schemas ride the request, streamed `tool_calls` are committed to the
    /// assistant message, each call gates on the same HITL approval and
    /// executes through `AgentHarness`, and the next step continues until the
    /// model answers, calls `complete`, a loop guard trips, or it exhausts the
    /// step budget (`agentStepCap`; no cap at all when "no limit" is on). The whole
    /// loop lives in ONE task, so Stop aborts streaming, approvals, and tool
    /// execution together.
    @discardableResult
    private func startCloudGeneration(
        sessionId: UUID,
        messageId: UUID,
        provider: CloudProvider,
        providerModelId: String,
        modelDisplayName: String,
        systemPrompt: String,
        mode: AgentMode,
        // No default, deliberately — the same rule `TurnRecord.init` follows.
        // This flag is copied straight onto the turn's record as
        // `runsAgentLoop`, which decides whether the turn owns an
        // `AgentRunGuardState` (minted by `turns.begin`) and whether it carries
        // a tool set at all. A call site that forgot it would record a
        // PLAIN-CHAT cloud turn and then run the agent loop with no guard state
        // of its own — the mismatch that flag exists to make impossible.
        isAgentTurn: Bool
    ) -> Bool {
        let displayName = modelDisplayName.isEmpty ? providerModelId : modelDisplayName
        let client: CloudChatClient
        switch CloudChatClient.makeStoredResult(provider: provider) {
        case .success(let ready):
            client = ready
        case .failure(let failure):
            let err = "⚠️ \(failure.localizedDescription)"
            if let sIdx = sessions.firstIndex(where: { $0.id == sessionId }),
               let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == messageId }) {
                sessions[sIdx].messages[mIdx].content = err
                sessions[sIdx].messages[mIdx].isThinking = false
            }
            showStatus(err, kind: .warning)
            // A provider with no usable client is a send that never happened,
            // so the caller must be able to undo what it changed (the plan
            // handoff's mode switch) rather than read it as accepted work.
            return false
        }

        // A cloud turn takes no engine slot and reads none of its buffers; a
        // PLAIN-CHAT one additionally runs no tool loop, so two of them in two
        // conversations contend for nothing. That is the concurrency slice 4
        // exists for, and the record says so rather than making the gate infer
        // it from the transcript later.
        //
        // The agent half of the answer is resolved HERE, from the same
        // conversation fields `handleSendMessage` gated on, so admission and the
        // record cannot disagree about whether the shared surface is claimed.
        let myGenerationId = turns.begin(
            sessionId: sessionId,
            isContinuation: false,
            kind: .cloud(providerId: provider.id),
            runsAgentLoop: isAgentTurn,
            // The turn's mode, for `makeToolSet`: a plan turn's set is armed
            // with its read core there. Not stored on the record — see the note
            // beside `TurnRecord.toolSet`.
            agentMode: mode,
            // Recorded even though this loop reads these once at entry and
            // never re-reads them: a record that does not say what its turn
            // samples with forces the next reader to re-derive it from the
            // window, which is the shared state this field exists to get out
            // of. `systemPrompt` here is the BUILT persona, which is what this
            // path sends verbatim — see `TurnSamplingSnapshot.systemPrompt`.
            sampling: TurnSamplingSnapshot(
                temperature: temperature,
                topP: topP,
                minP: minP,
                topK: topK,
                repetitionPenalty: repetitionPenalty,
                presencePenalty: presencePenalty,
                maxNewTokens: maxNewTokens,
                systemPrompt: systemPrompt
            )
        )
        // The provider is passed explicitly: this turn is about to send to it,
        // whatever the conversation's stored fields say, and the row must name
        // the backend that is actually answering.
        publishSessionActivity(.preparing, sessionId: sessionId, provider: provider)
        // Pictures earlier turns viewed are already in the history, so this
        // turn's `view_image` dedupe starts knowing them: re-viewing the same
        // file answers "already visible" rather than duplicating its asset and
        // span.
        if let sIdx = sessions.firstIndex(where: { $0.id == sessionId }) {
            let prior = Self.previouslyViewedImageDigests(in: sessions[sIdx].messages)
            if !prior.isEmpty {
                turns.seedViewedImageDigests(prior, for: sessionId, generationId: myGenerationId)
            }
        }
        // A cloud turn mints the same turn identity a local send does: Stop
        // scopes delegated work by it, and the identity outlives the record.
        let cloudTurnId = UUID()
        turns.beginIdentity(sessionId: sessionId, agentTurnId: cloudTurnId)
        // NO `AgentHarness.currentSessionId`/`currentTurnId` stamp, deliberately.
        //
        // Those two are the tool dispatcher's LAST-RESORT fallback, for a caller
        // that names no turn. Every in-app dispatch site names one — both turn
        // loops in this file pass `turnId:`/`sessionId:` to `executeTool`, and so
        // do `SubagentManager` and `AgentRunContext` — so this turn never reads
        // the fallback and gains nothing from writing it.
        //
        // What it LOSES by writing it is correctness under slice 4b's
        // concurrency. Two cloud agent turns can run at once, and the stamp is a
        // single stored value: the second turn to start would overwrite it, so a
        // `spawn_subagent` issued by the first would be parented to the second
        // turn's conversation and its report relayed into the wrong transcript.
        // The turn identity already travels correctly through `executeTool`'s
        // `@TaskLocal` bindings, which are per task and cannot collide.
        //
        // The weights path still stamps `currentTurnId` because the engine is
        // single-flight: at most one local turn is ever live, so it remains the
        // one writer and its stamp cannot be overwritten by another turn.
        // Cloud reasoning is the provider's own default; the turn starts
        // without a thinking spinner and only lights one when real
        // `reasoning_content` deltas arrive. The spinner is the MESSAGE's
        // `isThinking`, which the first delta sets; no per-window copy exists.
        turns.setTelemetry(TurnTelemetry(), for: sessionId)
        showStatus("☁️ \(provider.displayName) — generating…")
        if let sIdx = sessions.firstIndex(where: { $0.id == sessionId }),
           let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == messageId }) {
            sessions[sIdx].messages[mIdx].prefillStatus = "☁️ \(provider.displayName) — contacting the model…"
        }

        // The persona rides as a leading system message; the provider's own
        // templating consumes it verbatim. The compaction digest is composed
        // per request rather than captured here: an auto-compaction can run
        // between this turn's steps, and a digest frozen at send time would
        // leave every step after it describing a history that is already gone.
        let personaBase = systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        func currentPersona() -> String {
            guard let digest = sessions.first(where: { $0.id == sessionId })?.compactionContextBlock,
                  !digest.isEmpty else { return personaBase }
            return personaBase.isEmpty ? digest : personaBase + "\n\n" + digest
        }
        // Loaded tools only, read fresh on each step so a `tools_load` issued
        // inside the loop is visible to the next request. The full catalog stays
        // discoverable through `tools_discover`; every schema sent costs prompt
        // tokens on every request of the loop.
        let toolsEnabled = isAgentTurn

        let sessionMessagesForImages = sessions.first(where: { $0.id == sessionId })?.messages ?? []
        let visionCapable = visionSupport(forProvider: provider, providerModelId: providerModelId)
        // A cloud model marked vision-capable can take a picture from a tool
        // result, so `view_image` is armed into THIS turn's set. The process
        // default only carries it while a LOCAL vision tower is loaded, which a
        // cloud-only user never has — and the set is seeded from that default
        // at `turns.begin`, before this answer exists.
        if visionCapable, let tool = AgentHarness.shared.tools["view_image"] {
            turns.toolSet(for: sessionId)?.mutate { set in
                if set["view_image"] == nil { set["view_image"] = tool }
            }
        }
        // Resolved on the main actor before the task: an AppStorage read from
        // inside the loop would be a main-actor hop per step.
        let imageDeliveryPolicy: CloudImageDelivery = cloudResendImages ? .all : .newestUserTurnOnly
        // The odometer measures the context in flight, not the invoice: a cloud
        // request re-sends the whole conversation, so the figure is the last
        // request's prompt plus the tokens generated after it. The provider's
        // tokenizer is content-dependent (prose and code differ by >2x), so a
        // full-context `characters / 4` estimate cannot be swapped for the
        // provider's measured prompt without moving the header by thousands.
        // Keep the last measured context as the anchor and estimate only what
        // was appended since then; `CloudContextCalibration` learns the
        // provider's scale per model. With no anchor (first turn, or after a
        // compaction reset) the header stays unmetered until the provider
        // reports, unless an earlier session learned a prompt scale that can
        // seed the first turn from a calibrated estimate.
        func trailingUserRawEstimate() -> Int {
            let prior = sessionMessagesForImages.filter { $0.id != messageId }
            guard let lastAssistant = prior.lastIndex(where: { $0.role == .assistant }) else {
                return 0
            }
            var characters = 0
            var imageCount = 0
            for message in prior[(lastAssistant + 1)...] {
                guard message.role == .user, message.isPromptOnly != true else { continue }
                let content = AppleFoundationModelService.stripLeadingSpeakerLabel(message.content)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                characters += content.count
                if visionCapable { imageCount += message.attachments?.count ?? 0 }
            }
            guard characters > 0 || imageCount > 0 else { return 0 }
            return max(1, characters / 4) + imageCount * ImageAttachmentPreparer.estimatedTokensPerImage
        }
        let persistedAnchor = sessions.first(where: { $0.id == sessionId })?.cumulativeTokenCount
        let initialTrailingRaw = (persistedAnchor ?? 0) > 0 ? trailingUserRawEstimate() : 0
        var contextTracker = CloudContextTracker(
            persistedTotal: persistedAnchor,
            trailingUserRawEstimate: initialTrailingRaw,
            calibration: CloudContextCalibrationStore.calibration(
                providerId: provider.id,
                modelId: providerModelId
            )
        )
        if let sIdx = sessions.firstIndex(where: { $0.id == sessionId }),
           let live = contextTracker.liveBase {
            sessions[sIdx].cumulativeTokenCount = live
        }

        // nil when nobody recorded a window for this model: an unknown window
        // never triggers a compaction, because guessing one would spend money
        // to lose context. Resolved by model id — the same lookup the chat
        // header uses — so the ceiling the send compacts against and the
        // ceiling the header reports are one answer even for a model that was
        // never added to the provider's registered list.
        let contextWindow = CloudContextPolicy.window(
            forModelId: providerModelId,
            providerId: provider.id
        )
        // The reply budget the request actually carries. Left at the app's
        // setting it can be larger than a small model's whole window, which
        // makes the request impossible no matter how short the prompt is and,
        // before the pre-flight knew better, paid for a summarizer pass on every
        // send without ever clearing the wall. Clamped to the default 20% room
        // (so the default reserve puts the compaction threshold at 80%; a
        // lowered Max Output Tokens setting lets the conversation run longer
        // before compacting), and to the model's own published output limit
        // when its catalog declares one. The resolution also carries WHY the
        // number is what it is, so a truncated turn's notice can name the control
        // that can actually raise it.
        let observedLimits = CloudContextPolicy.observedLimit(
            forModelId: providerModelId,
            providerId: provider.id
        )
        let budgetResolution = CloudContextPolicy.replyBudgetResolution(
            requested: maxNewTokens,
            window: contextWindow,
            outputLimit: observedLimits?.maxOutput
        )
        let replyBudget = budgetResolution.effective
        // Resolve the ladder for THIS turn's model and drop a stored value the
        // ladder no longer offers: a session written before a provider changed
        // its vocabulary must send nothing rather than a rejected word.
        let reasoningLadder = CloudReasoningPolicy.resolve(
            modelId: providerModelId,
            provider: provider
        )
        let selectedReasoning = CloudReasoningPolicy.offeredEffort(
            sessions.first(where: { $0.id == sessionId })?.cloudReasoningEffort,
            ladder: reasoningLadder
        )
        // An operator override is a claim about the MODEL, so the send path
        // must actually test it instead of letting a latch learned from one
        // earlier refusal drop it while the menu still shows it.
        let reasoningComesFromOverride = reasoningLadder?.source == .override
        let params = CloudChatGenerationParams(
            temperature: Double(temperature),
            topP: Double(topP),
            presencePenalty: Double(presencePenalty),
            maxTokens: replyBudget > 0 ? replyBudget : nil,
            // The affinity/cache-key value is a hash, never the UUID: a
            // provider only needs a stable opaque token, and an app identifier
            // in a third party's logs buys nothing.
            sessionKey: CloudSessionKey.hashed(sessionId),
            reasoningEffort: selectedReasoning,
            reasoningEffortFromOverride: reasoningComesFromOverride
        )
        let cloudTask = Task(priority: .userInitiated) {
            var currentMessageId = messageId
            var step = 0
            // Run-level totals for the final status line. Every agent step is
            // its own billed request, so the summary must report the sum of
            // the steps: reporting the last iteration alone named a fraction
            // of a long run while the header pill and `cumulativeCost`
            // already accumulated the whole thing.
            var runTotals = CloudRunTotals()
            // The summarizer is billed like any other request, so its spend AND
            // its tokens join the run totals: a cost that covers requests its
            // token counts omit cannot be reconciled with the figures beside it.
            func absorbCompaction(_ outcome: CloudCompactionOutcome) {
                runTotals.add(
                    promptTokens: outcome.promptTokens,
                    cachedTokens: outcome.cachedTokens,
                    outputTokens: outcome.completionTokens,
                    cost: outcome.cost,
                    estimated: outcome.wasEstimated
                )
            }
            /// Reconciles the header odometer with one step's provider usage
            /// and returns the final total for this step.
            ///
            /// The prompt is the provider's measured prompt (full prompt,
            /// cache reads included). The completion part is only what the next
            /// request will actually carry back: reported reasoning is removed,
            /// and if the provider omitted a reasoning token count while the
            /// step streamed thinking, a scaled estimate of that thinking is
            /// removed instead, since the cloud assembler never replays it.
            /// When the provider omitted a column the calibrated estimate fills
            /// it. The learned scales are persisted per provider/model so the
            /// next session starts close to this provider's tokenizer.
            @MainActor func reconcileContextAfterStep(
                usage: CloudUsage?,
                stepEstimatedPrompt: Int,
                visibleRawEstimate: Int,
                hiddenReasoningRawEstimate: Int,
                toolCallCount: Int
            ) -> Int {
                let before = contextTracker.calibration
                let final = contextTracker.reconcile(
                    usage: usage,
                    stepEstimatedPrompt: stepEstimatedPrompt,
                    visibleRawEstimate: visibleRawEstimate,
                    hiddenReasoningRawEstimate: hiddenReasoningRawEstimate,
                    toolCallCount: toolCallCount
                )
                if contextTracker.calibration != before {
                    CloudContextCalibrationStore.setCalibration(
                        contextTracker.calibration,
                        providerId: provider.id,
                        modelId: providerModelId
                    )
                }
                return final
            }
            // A long await can outlive the conversation: deleting a chat does
            // not stop a turn, so the next lookup finds nothing. Returning is
            // only half the fix — leaving `isGeneratingText` set would refuse
            // every later send until relaunch — and the flags belong to the
            // replacement if one has already been minted.
            @MainActor func endTurnBecauseSessionVanished(_ generation: UInt64) {
                guard self.ownsTurn(sessionId: sessionId, generationId: generation) else { return }
                self.endTurn(sessionId)
                self.showStatus(
                    "⚠️ This conversation was closed — the turn ended.",
                    kind: .warning,
                    sessionId: sessionId
                )
            }
            // One pre-flight pass and one overflow-recovery pass per run.
            // The pre-flight flag is set when the pass STARTS, not when it
            // succeeds: a failed pass has already spent its request, and
            // leaving the gate open retried it at the top of every remaining
            // step — re-resolving the keychain, re-chunking the history and
            // re-billing the summarizer with no new chance of success.
            var compactionAttempts = CloudCompactionAttempts()
            // Why the last attempt left the history alone, so the error at the
            // context wall names what happened rather than blaming the provider
            // for a pass that summarised nothing.
            var contextCompactionFailure: CloudCompactionFailure?
            // Image parts are built once per turn, off the main actor. History is
            // re-assembled on every step, but the turn's pictures never change.
            // Skipped entirely for a text-only model: encoding megabytes of base64
            // only for the assembler to replace it with a notice is pure waste.
            let imageDataURLs: [UUID: [String]]
            // The same for a tool result's pictures (`view_image`), keyed by the
            // `ToolCallRecord.id` that produced them. Seeded from the pre-turn
            // history and APPENDED after each step: a `view_image` executed
            // mid-turn writes a record with a fresh id, and a dictionary frozen
            // at send time would answer nil for it on the very next step.
            var toolImageDataURLs: [UUID: [String]]
            // Which shape this model's tool pictures ride: the parts array on
            // the tool message (the default), or a trailing user message for a
            // model registered as refusing the former.
            var toolImageDelivery = CloudModelRegistry.toolImageDelivery(
                forModel: providerModelId, provider: provider
            )
            if visionCapable {
                let built = await Task.detached(priority: .userInitiated) {
                    (
                        Self.buildImageDataURLs(for: sessionMessagesForImages),
                        Self.buildToolImageDataURLs(for: sessionMessagesForImages)
                    )
                }.value
                imageDataURLs = built.0
                toolImageDataURLs = built.1
            } else {
                imageDataURLs = [:]
                toolImageDataURLs = [:]
            }
            // Cleared for the rest of the run if the provider rejects an image:
            // every later step then carries the metadata-only notice instead.
            var imagesAllowed = visionCapable
            var didRetryWithoutImages = false
            // Set once the provider has refused a tool-message parts array and
            // the step has been retried with the follow-up shape. One retry per
            // run: a second refusal means this model cannot take tool pictures
            // at all, and the `imagesAllowed` path below handles that.
            var didRetryToolImageShape = false
            // Set when the follow-up retry is ISSUED, and persisted to the
            // registry only once a step actually SUCCEEDS with that shape. A
            // single 400 whose summary happened to match `indicatesImageRejection`
            // would otherwise mis-register the model forever.
            var pendingToolImageFollowUpRegistration = false
            // The reply budget the request carries can move DURING the run. A
            // provider may refuse a number derived from the model's window
            // without publishing its own output cap; the retry below lowers it
            // for the rest of the turn. The saved profile and the app's setting
            // stay untouched: this is this turn's ceiling, not a new preference.
            var activeBudget = budgetResolution
            var requestParams = params
            var didRetryWithSmallerOutputBudget = false
            // The tool schemas a step would carry, resolved by ONE rule that
            // both the pre-flight projection and the post-compaction estimate
            // consult: a relay or synthesis turn is a final-answer pass and
            // offers none. Leaving them in the rewrite estimate made the
            // header's context figure jump UP right after the compaction that
            // shrank it.
            @MainActor func offeredToolDefinitions(isSynthesisTurn: Bool) -> [ToolDefinition] {
                guard CloudAgentStepPlan.offersTools(
                    agentTurn: toolsEnabled,
                    isSynthesisTurn: isSynthesisTurn
                ) else { return [] }
                // The same per-step read the request itself makes, so the
                // estimate describes the surface the step will send.
                return AgentHarness.$activeTurnToolSet.withValue(turns.toolSet(for: sessionId)) {
                    // The gate `availableToolDefinitions` consults is a static
                    // function with no conversation context, so the cloud
                    // answer is bound here too: without it `view_image` is
                    // filtered out of the `tools` array on a cloud turn even
                    // though the set carries it. `executingCloudTurn` is bound
                    // as well, so the LOCAL tower's capability cannot open the
                    // gate for a text-only cloud model.
                    //
                    // `imagesAllowed`, not `visionCapable`: a mid-run image
                    // rejection clears it, and the `tools` array must then stop
                    // advertising a tool `executeTool` refuses. The array is
                    // already rebuilt per step from the turn's set (a
                    // `tools_load` changes it mid-run), so keeping `view_image`
                    // in it for prefix stability would only make the offered
                    // surface disagree with the accepted one.
                    AgentHarness.$executingCloudTurn.withValue(true) {
                        AgentHarness.$executingCloudVisionCapable.withValue(imagesAllowed) {
                            AgentHarness.shared.availableToolDefinitions(mode: mode)
                        }
                    }
                }
            }
            // What the rewritten history costs as a prompt. Used only right
            // after a compaction, which is the one moment the pre-turn estimate
            // stops describing what is being sent.
            //
            // `@MainActor` because it reads the session array and the persona:
            // a local function does not inherit the enclosing task's isolation
            // under the project's approachable-concurrency mode, and without it
            // both reads are concurrency warnings.
            @MainActor func rewrittenPromptEstimate(isSynthesisTurn: Bool) -> Int {
                guard let live = self.sessions.first(where: { $0.id == sessionId }) else { return 0 }
                return CloudMessageAssembler.approximatePromptTokens(
                    system: currentPersona(),
                    messages: CloudMessageAssembler.assemble(
                        from: live.messages,
                        excludingMessageIds: [currentMessageId],
                        imageDataURLs: imagesAllowed ? imageDataURLs : [:],
                        imagesSupported: imagesAllowed,
                        imageDelivery: imageDeliveryPolicy,
                        toolImageDataURLs: imagesAllowed ? toolImageDataURLs : [:],
                        toolImageDelivery: toolImageDelivery
                    ),
                    tools: offeredToolDefinitions(isSynthesisTurn: isSynthesisTurn)
                )
            }
            // A compaction rewrites the conversation the odometer was counting,
            // so its figure describes a prompt that no longer exists. Reseed
            // from the rewritten prompt (which now includes the digest the
            // compaction just installed): the next step's reported prompt
            // replaces this exactly, and a provider that reports none still
            // leaves a number describing what was sent.
            //
            // Returns the RAW rewritten estimate, not the calibrated anchor the
            // odometer was reseeded with. The caller records it as the floor a
            // later pre-flight has to grow past, and the pre-flight compares
            // raw projections: `promptScale` is re-learned on every reconciled
            // step, so a floor stored in provider units and a projection
            // measured a step later would be in different scales whenever the
            // content mix moved. Raw-to-raw is scale-invariant — the scale is
            // monotonic, so the order of two raw sizes does not depend on it.
            @MainActor func rewriteFloorAfterCompaction(isSynthesisTurn: Bool) -> Int {
                let rewritten = rewrittenPromptEstimate(isSynthesisTurn: isSynthesisTurn)
                let anchored = contextTracker.reanchorAfterCompaction(
                    rewrittenPromptEstimate: rewritten
                )
                if let sIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) {
                    self.sessions[sIdx].cumulativeTokenCount = anchored
                }
                return rewritten
            }
            // Prompt-only coordinator directive carrying subagent reports that
            // landed mid-run. Cloud history is re-assembled from the session on
            // every step, so the reports ride a TRAILING user turn
            // (`CloudStepPrompt.assemble`) instead of a stored message (which
            // would render in the transcript as if the user sent them). The
            // trailing position is what keeps the leading system message — the
            // cached prefix — byte-identical between steps.
            var relayDirective = ""
            /// The reports the pending directive carries. They stay unmarked
            /// until a request that carried them actually reached the provider
            /// (`stepReceipt.spentRequest == true`): marking at gather time
            /// lost the report whenever the request was refused or failed
            /// before submission.
            var relayDirectiveReports: [String] = []
            // A directive belongs to the step that carries it, and both retries
            // below (an image rejection and a context overflow) re-enter this
            // loop through `continue`. Holds the directive and its reports only
            // BETWEEN a failed attempt and that attempt's retry.
            var carriedStepDirective: String?
            var carriedStepReports: [String] = []
            // At most one tools-disabled synthesis turn per run, mirroring the
            // weights path's forced-synthesis pass. It also bounds the subagent
            // result-delivery relay below.
            var ranSynthesisTurn = false

            @MainActor func takeSubagentRelayDirective(allowsToolCalls: Bool = false) async -> Bool {
                let pending = await self.gatherCompletedSubagentRelayResponses(
                    forSession: sessionId, contextWindow: contextWindow
                )
                guard !pending.isEmpty else { return false }
                relayDirective = CloudSubagentRelay.directive(
                    reports: pending,
                    allowsToolCalls: allowsToolCalls
                )
                relayDirectiveReports = pending
                return true
            }

            // §11's start-of-turn injection. A report that landed after the
            // previous run ended has no step to ride, so the FIRST step of this
            // turn carries it. The directive is appended to the request, never
            // merged into the cached system message. A fresh operator turn may
            // still need tools — the request offers them — so this directive
            // continues the user's request rather than forbidding a call.
            _ = await takeSubagentRelayDirective(allowsToolCalls: true)

            while true {
                // A superseded or stopped turn must not spend one more provider
                // request: the loop issues a fresh call every iteration. Stop
                // cancels the task without minting a new generation id, so both
                // checks matter.
                guard !Task.isCancelled, self.ownsTurn(sessionId: sessionId, generationId: myGenerationId) else { return }
                guard var sIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) else {
                    endTurnBecauseSessionVanished(myGenerationId)
                    return
                }
                // Auto-compaction is priced before the request is sent, so the
                // turn never meets a context wall it could have avoided. It
                // runs between steps, never mid-request, and the in-flight
                // placeholder survives it because the rewrite keeps the newest
                // messages.
                //
                // The tools the request will carry, resolved before the
                // pre-flight because they are part of the prompt: a loaded
                // agent toolset is one to three thousand tokens of schema on
                // EVERY request, and leaving it out of the projection meant a
                // tool-heavy run crossed the real ceiling having "measured"
                // 80% of it. A relay or synthesis turn is a final-answer pass
                // and offers none, which the projection has to know too.
                let stepTools = offeredToolDefinitions(isSynthesisTurn: ranSynthesisTurn)
                if compactionAttempts.allowsPreflightCheck, let window = contextWindow {
                    let projected = CloudMessageAssembler.approximatePromptTokens(
                        system: currentPersona(),
                        messages: CloudMessageAssembler.assemble(
                            from: self.sessions[sIdx].messages,
                            excludingMessageIds: [currentMessageId],
                            imageDataURLs: imagesAllowed ? imageDataURLs : [:],
                            imagesSupported: imagesAllowed,
                            imageDelivery: imageDeliveryPolicy,
                            toolImageDataURLs: imagesAllowed ? toolImageDataURLs : [:],
                            toolImageDelivery: toolImageDelivery
                        ),
                        tools: stepTools
                    )
                    // The header reports this prompt in the provider's own
                    // units, through the learned `promptScale`; the pre-flight
                    // decides on the same figure, so the header's percentage
                    // and the compaction threshold are measured in the same
                    // units. A raw `characters / 4`
                    // estimate is 50% high on prose and 40% low on code for the
                    // same provider, so comparing it to the window made the
                    // trigger depend on the content mix rather than the window.
                    //
                    // The THRESHOLD is the calibrated comparison. The rewrite
                    // FLOOR below is not: `promptScale` is re-learned on every
                    // reconciled step, so a floor in provider units drifts
                    // against a projection measured a step later. Both sides of
                    // the floor comparison stay raw — `projected` against the
                    // raw rewritten estimate `rewriteFloorAfterCompaction` returns.
                    let calibration = contextTracker.calibration
                    // The reply budget is reserved too: this step sends the
                    // same clamped budget `params` carries, and the reserve is
                    // what triggers compaction (the default 20% reserve puts
                    // the threshold at 80% of the window; a lowered budget
                    // moves it later). The clamped figure is the one on the
                    // wire: reserving the raw setting here made an oversized
                    // reply look like a reason to compact that no compaction
                    // could answer.
                    if CloudContextPolicy.shouldCompact(
                        projectedPromptTokens: projected,
                        calibration: calibration,
                        window: window,
                        // The budget a retry already lowered is the one this
                        // step will send; reserving the original would compact
                        // for room no reply needs.
                        reservedTokens: activeBudget.effective
                    ),
                       compactionAttempts.shouldAttemptPreflight(projectedTokens: projected) {
                        compactionAttempts.beginPreflight()
                        let outcome = await self.compactCloudHistoryWithProgress(
                            sessionId: sessionId,
                            provider: provider,
                            providerModelId: providerModelId,
                            window: window,
                            keepRecentMessages: 8
                        )
                        absorbCompaction(outcome)
                        if outcome.didCompact {
                            // The floor a later pre-flight has to grow past is
                            // the size the rewrite LEFT, not the size it was
                            // deciding about. `projected` describes a prompt
                            // that no longer exists: the rewritten one is
                            // smaller by construction, so recording the old
                            // figure closed the gate until the history refilled
                            // past a prompt the pass had already removed — a
                            // window that a small model's reply budget can
                            // never reopen.
                            //
                            // RAW, like `projected` above: the threshold is
                            // calibrated, the floor comparison is not, because
                            // `promptScale` is re-learned between the rewrite
                            // and the next pre-flight.
                            let floor = rewriteFloorAfterCompaction(
                                isSynthesisTurn: ranSynthesisTurn
                            )
                            compactionAttempts.recordRewrite(promptTokens: floor)
                            contextCompactionFailure = nil
                            self.showStatus(
                                "🗂 Context was near this model's limit — compacted older history before continuing.",
                                sessionId: sessionId
                            )
                            continue
                        }
                        contextCompactionFailure = outcome.failure
                        if outcome.failure?.isRetryableOnNextStep == true {
                            // Refused before any request was sent: nothing was
                            // billed, and the reason depends on the history's
                            // shape, which the next step changes.
                            compactionAttempts.abandonPreflight()
                        }
                        // A Stop during the summary cancelled this task; the
                        // loop must not spend a request on a turn that is over.
                        guard !Task.isCancelled, self.ownsTurn(sessionId: sessionId, generationId: myGenerationId) else { return }
                        // The pass awaited for minutes. New Chat inserts at
                        // index 0 and deleting a chat removes one, so `sIdx`
                        // may now address a different conversation, or nothing
                        // at all. Re-resolve by identity before anything reads
                        // the messages again — a stale index either traps or
                        // sends another conversation's history to the provider.
                        guard let liveIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) else {
                            endTurnBecauseSessionVanished(myGenerationId)
                            return
                        }
                        sIdx = liveIdx
                        if outcome.failure?.spentRequest == true,
                           let notice = outcome.failure?.notice(providerName: provider.displayName) {
                            // The pass was billed and left the history alone.
                            // Say so: without a row, the paid summary is
                            // invisible and the next step looks identical to
                            // one that never needed compacting.
                            self.sessions[sIdx].messages.append(ChatMessage(
                                role: .system,
                                content: "Auto-compaction. \(notice)"
                            ))
                        }
                    }
                }
                // The digest is read here, per step, so a compaction that ran
                // above is already in this request's system message.
                let persona = currentPersona()
                // A directive applies to exactly one step. Keeping it set while
                // tool rounds continue told every later step to "write the final
                // answer now" even though that answer was not due yet.
                let stepDirective: String
                let stepRelayReports: [String]
                if let carried = carriedStepDirective {
                    // This iteration is a RETRY of the step that carried the
                    // directive; send the same request shape again.
                    stepDirective = carried
                    stepRelayReports = carriedStepReports
                    carriedStepDirective = nil
                    carriedStepReports = []
                } else {
                    stepDirective = relayDirective
                    stepRelayReports = relayDirectiveReports
                    relayDirective = ""
                    relayDirectiveReports = []
                }
                // A coordinator directive is APPENDED, never merged into the
                // system message: that is the prefix the provider cached.
                let outbound = CloudStepPrompt.assemble(
                    persona: persona,
                    history: CloudMessageAssembler.assemble(
                        from: self.sessions[sIdx].messages,
                        excludingMessageIds: [currentMessageId],
                        imageDataURLs: imagesAllowed ? imageDataURLs : [:],
                        imagesSupported: imagesAllowed,
                        imageDelivery: imageDeliveryPolicy,
                        toolImageDataURLs: imagesAllowed ? toolImageDataURLs : [:],
                        toolImageDelivery: toolImageDelivery
                    ),
                    directive: stepDirective
                )
                let stepCarriesImages = outbound.contains { ($0.imageParts?.count ?? 0) > 0 }
                // What this step's request carries. The odometer reports this
                // prompt (not a sum of billable input): it already contains
                // every earlier step's output, so adding steps together would
                // count the same history once per step.
                let stepEstimatedPrompt = CloudMessageAssembler.approximatePromptTokens(
                    system: nil,
                    messages: outbound,
                    tools: stepTools
                )
                // Estimate only what was appended since the last measured
                // context. E_cur includes the previous assistant message (which
                // the anchored total already counts through its provider
                // completion), so the tracker subtracts that estimate from the
                // delta. The first step of a fresh turn has no previous step
                // estimate in this run: its delta is the trailing user message
                // only.
                if let live = contextTracker.beginStep(
                    estimatedPromptTokens: stepEstimatedPrompt
                ), let sIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) {
                    self.sessions[sIdx].cumulativeTokenCount = live
                }
                // The relay/synthesis turn is a final-answer pass: the model must
                // present the reports, not start another tool round. Resolved
                // above so the pre-flight prices the same request this sends.
                let tools = stepTools
                let stepMessageId = currentMessageId
                let generationStartTime = CFAbsoluteTimeGetCurrent()

                // One row per agent step: each step is its own request and its own
                // assistant message, and the box is one-shot.
                let turnLog = ServerRequestLog.chatTurnLog(
                    model: displayName,
                    inputTokens: stepEstimatedPrompt,
                    isAgentTurn: isAgentTurn,
                    prompt: CloudMessageAssembler.renderedPromptForLog(system: nil, messages: outbound)
                )

                var latestText = ""
                var latestThinking = ""
                var sawFirstDelta = false
                var firstDeltaAt = 0.0
                var lastUIUpdateTime = 0.0
                var thinkingStartedAt: Double? = nil
                var thinkingDuration: Double? = nil
                var reportedUsage: CloudUsage? = nil
                var finishReason: String? = nil
                // Set when the provider closed the stream without `[DONE]` or a
                // `finish_reason`: the text above is a prefix, not an answer.
                var endedWithoutTerminal = false
                var serviceFailure: CloudTurnFailure? = nil
                var stepToolCalls: [CloudToolCall] = []

                func generatedTokenCount() -> Int {
                    AppleFoundationModelService.generatedTokenCount(
                        thinkingCharacters: latestThinking.count,
                        contentCharacters: latestText.count,
                        reportedCompletionTokens: reportedUsage?.completionTokens
                    )
                }

                /// Raw character estimate of the tokens that will actually be
                /// replayed as this assistant turn's message. Thinking is
                /// excluded: the cloud message assembler never sends prior
                /// `thinkingContent` back, so it is not part of the context
                /// the next request carries.
                func visibleOutputRawEstimate(includeToolCalls: Bool) -> Int {
                    var characters = latestText.count
                    if includeToolCalls {
                        for call in stepToolCalls {
                            characters += call.name.count + call.argumentsJSON.count
                        }
                    }
                    return CloudContextTracker.rawEstimate(characters: characters)
                }

                /// Raw estimate of hidden reasoning streamed by this step. Used
                /// only when a provider omits a reasoning token column, so its
                /// hidden thinking is still excluded from carried context.
                func hiddenReasoningRawEstimate() -> Int {
                    CloudContextTracker.rawEstimate(characters: latestThinking.count)
                }

                @MainActor func commitOdometerTail() {
                    guard self.ownsTurn(sessionId: sessionId, generationId: myGenerationId),
                          let sIdx = self.sessions.firstIndex(where: { $0.id == sessionId }),
                          let total = contextTracker.liveTotal(
                              reportedUsage: reportedUsage,
                              visibleRawEstimate: visibleOutputRawEstimate(includeToolCalls: true),
                              hiddenReasoningRawEstimate: hiddenReasoningRawEstimate()
                          ) else { return }
                    self.sessions[sIdx].cumulativeTokenCount = total
                }

                /// Prices a request that was sent and never came back.
                ///
                /// Every provider bills the prompt of a request it processed,
                /// and a stopped or failed turn has no terminal usage block to
                /// price, so the app's own estimate stands in and `(est.)`
                /// marks the run. Charging nothing here is what made
                /// `cumulativeCost` (and the spend pill) under-report by a
                /// whole prompt on every Stop, while the summarizer path
                /// charged the same situation correctly.
                ///
                /// Measured columns are kept INDIVIDUALLY: a usage block that
                /// arrived before the stop carries the provider's prompt count
                /// (and its cache split) even when the answer never finished, so
                /// only the missing completion count falls back to the app's
                /// estimate. Rejecting the whole block because one column was
                /// absent replaced a measured prompt with a guess. The column
                /// rule is `CloudTurnReport`'s, so this charge cannot disagree
                /// with the report the same usage block produces on a turn that
                /// finishes.
                @MainActor func chargeUnreturnedStep() {
                    // The provider's usage block can arrive before a stop or a
                    // failure. The row's measured columns must reflect it: a
                    // stopped step that reported a cache split used to be
                    // recorded as all-estimate because only the success path
                    // called `noteProviderUsage`.
                    if let usage = reportedUsage {
                        turnLog.noteProviderUsage(
                            promptTokens: usage.promptTokens,
                            cachedTokens: usage.cachedTokens,
                            cacheWriteTokens: usage.cacheWriteTokens
                        )
                    }
                    let one = CloudTurnReport(
                        usage: reportedUsage,
                        estimatedPromptTokens: stepEstimatedPrompt,
                        outputTokens: generatedTokenCount(),
                        cost: nil
                    )
                    let prompt = one.promptTokens ?? 0
                    let cost = CloudPricingStore.pricing(
                        forModel: providerModelId,
                        providerId: provider.id
                    )?.cost(for: CloudUsage(
                        promptTokens: prompt,
                        completionTokens: one.outputTokens,
                        cachedTokens: one.cachedTokens,
                        cacheWriteTokens: reportedUsage?.cacheWriteTokens
                    ))
                    runTotals.add(
                        promptTokens: prompt,
                        cachedTokens: one.cachedTokens,
                        outputTokens: one.outputTokens,
                        cost: cost,
                        estimated: one.wasEstimated
                    )
                    guard let cost else { return }
                    if let sIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) {
                        self.sessions[sIdx].cumulativeCost
                            = (self.sessions[sIdx].cumulativeCost ?? 0) + cost
                    }
                }

                // 60fps-throttled streaming UI updates, mirroring the weights and
                // on-device paths.
                @MainActor func pushPartial() {
                    let now = CFAbsoluteTimeGetCurrent()
                    if now - lastUIUpdateTime < 0.016 { return }
                    lastUIUpdateTime = now
                    if !sawFirstDelta {
                        sawFirstDelta = true
                        firstDeltaAt = now
                    }
                    guard self.ownsTurn(sessionId: sessionId, generationId: myGenerationId) else { return }
                    // First tokens are flowing, so the row stops saying
                    // "preparing". Mirrors the weights and on-device paths; the
                    // registry no-ops after the first move, so this is a
                    // dictionary read per throttled frame, not a publish.
                    self.activityRegistry.setPhase(.streaming, for: sessionId)
                    let elapsed = max(now - generationStartTime, 0.001)
                    // Count reasoning + content, matching the finalizer, so the
                    // header speed converges to the footer's final number and
                    // reads real tok/s during a thinking block instead of 0.
                    let generatedSoFar = generatedTokenCount()
                    let tokPerSec = Double(generatedSoFar) / elapsed
                    let activelyThinking = !latestThinking.isEmpty && latestText.isEmpty
                    self.turns.setTelemetry(
                        TurnTelemetry(tokensPerSecond: tokPerSec, totalTokens: generatedSoFar),
                        for: sessionId
                    )
                    if let sIdx = self.sessions.firstIndex(where: { $0.id == sessionId }),
                       let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == stepMessageId }) {
                        self.sessions[sIdx].messages[mIdx].prefillStatus = nil
                        self.sessions[sIdx].messages[mIdx].thinkingContent = latestThinking.isEmpty ? nil : latestThinking
                        self.sessions[sIdx].messages[mIdx].content = latestText
                        self.sessions[sIdx].messages[mIdx].timestamp = Date()
                        self.sessions[sIdx].messages[mIdx].isThinking = activelyThinking
                        self.sessions[sIdx].messages[mIdx].tokenCount = generatedSoFar
                        self.sessions[sIdx].messages[mIdx].tokensPerSec = tokPerSec
                        self.sessions[sIdx].messages[mIdx].timeToFirstTokenSeconds = max(firstDeltaAt - generationStartTime, 0.0)
                        if let live = contextTracker.liveTotal(
                            reportedUsage: reportedUsage,
                            visibleRawEstimate: visibleOutputRawEstimate(includeToolCalls: false),
                            hiddenReasoningRawEstimate: hiddenReasoningRawEstimate()
                        ) {
                            self.sessions[sIdx].cumulativeTokenCount = live
                        }
                    }
                }

                // What the transport concluded about this request. Stop
                // cancels this task, and a cancelled `for await` over an
                // `AsyncStream` ends with no terminal event at all, so the
                // failure that proves a request was never billed is
                // undeliverable exactly when Stop needs it. Read after the
                // loop instead of waiting for an event; the receipt also
                // keeps a finished result that raced Stop, whose usage is the
                // provider's own measurement.
                let stepReceipt = CloudTurnReceipt()
                for await event in client.streamTurn(
                    model: providerModelId,
                    messages: outbound,
                    params: requestParams,
                    tools: tools,
                    receipt: stepReceipt
                ) {
                    // Stop ends the turn, but a TERMINAL event is still read: a
                    // failure is the only evidence that the request never
                    // reached the provider, and a result carries the measured
                    // usage and cache split. Text arriving after Stop belongs
                    // to a turn nobody is waiting for, so deltas break.
                    if Task.isCancelled, !event.isTerminal { break }
                    switch event {
                    case .started:
                        break
                    case .thinkingDelta(let delta):
                        if thinkingStartedAt == nil { thinkingStartedAt = CFAbsoluteTimeGetCurrent() }
                        latestThinking += delta
                        turnLog.noteFirstToken()
                        pushPartial()
                    case .contentDelta(let delta):
                        if let started = thinkingStartedAt, thinkingDuration == nil {
                            thinkingDuration = max(CFAbsoluteTimeGetCurrent() - started, 0.0)
                        }
                        latestText += delta
                        turnLog.noteFirstToken()
                        pushPartial()
                    case .finished(let result):
                        // A result that races Stop is still the provider's
                        // measurement of this request. Keep its usage, but do
                        // not replace the partial text the user watched with
                        // an answer they stopped.
                        reportedUsage = result.usage
                        finishReason = result.finishReason
                        if !Task.isCancelled {
                            latestText = result.text
                            latestThinking = result.thinking
                            stepToolCalls = result.toolCalls
                            endedWithoutTerminal = !result.terminated
                        }
                    case .failed(let failure):
                        serviceFailure = failure
                    }
                }
                // Events are not the only evidence: a cancelled stream delivers
                // none. The receipt is the transport's last word, so a failure
                // or usage block it recorded still reaches the paths below.
                if serviceFailure == nil, let recorded = stepReceipt.failure {
                    serviceFailure = recorded
                }
                if let recorded = stepReceipt.result {
                    if reportedUsage == nil { reportedUsage = recorded.usage }
                    if finishReason == nil { finishReason = recorded.finishReason }
                }

                // The reports the request carried are delivered only now, after
                // the transport has said the provider processed the request AND
                // an answer came back. A refusal or a failure before submission
                // leaves them unmarked, so the next turn offers them again
                // instead of losing them — and so does a request that was
                // billed but produced nothing the operator can read (a 5xx, a
                // dropped stream): the report was never relayed, so marking it
                // here dropped unread findings on the retry.
                if !stepRelayReports.isEmpty,
                   stepReceipt.spentRequest == true,
                   stepReceipt.failure == nil,
                   !Task.isCancelled {
                    markSubagentSummariesRelayed(stepRelayReports, sessionId: sessionId)
                }

                // Stop-button cancellation and superseded turns bypass the
                // success finalizer: the replacement generation owns the UI
                // flags. Partials already streamed stay in the message, and the
                // row keeps the stopped/aborted contract the weights path uses.
                // The request itself may have been sent, so it is priced here
                // rather than left out of the conversation's spend.
                if Task.isCancelled || !self.ownsTurn(sessionId: sessionId, generationId: myGenerationId) {
                    // A request that never reached the provider was not billed,
                    // so it is not priced from the estimate a sent request
                    // uses. The event and the receipt carry the same
                    // classification; the receipt is what survives a cancel
                    // that swallowed the event. `nil` keeps the conservative
                    // default (price it), because a timeout or a connection
                    // lost after submission can still have been processed.
                    let spent = serviceFailure?.spentRequest
                        ?? stepReceipt.spentRequest
                        ?? true
                    if spent {
                        chargeUnreturnedStep()
                    }
                    commitOdometerTail()
                    turnLog.recordChatTurn(
                        status: Task.isCancelled ? 200 : 500,
                        errorMessage: Task.isCancelled ? "⏹ Generation stopped by user." : "Generation stream closed without a result",
                        outputTokens: AppleFoundationModelService.recordedOutputTokenCount(for: latestText),
                        finishReason: finishReason,
                        thinking: latestThinking,
                        response: latestText,
                        toolCalls: []
                    )
                    return
                }

                // A provider can refuse an image part on a `role: "tool"`
                // message while still accepting one on a user turn — several
                // accept a parts array on `user` messages only. That is a
                // SHAPE problem, not a vision problem: retry the same step with
                // the follow-up shape and record it for this model, so a later
                // turn does not fail the same way. Deliberately before the
                // `imagesAllowed` block below, which would un-mark the model
                // vision-capable for a refusal that says nothing about vision.
                if imagesAllowed,
                   toolImageDelivery == .toolMessageParts,
                   !didRetryToolImageShape,
                   CloudMessageAssembler.carriesToolImages(outbound),
                   let failure = serviceFailure,
                   case .httpStatus(let code, let summary) = failure,
                   code == 400 || code == 422,
                   CloudTurnFailure.indicatesImageRejection(summary) {
                    didRetryToolImageShape = true
                    toolImageDelivery = .followUpUserMessage
                    // Persisted only after the retry SUCCEEDS (see the success
                    // path below): one 400 with a matching summary is evidence
                    // the shape was refused, not proof the follow-up shape works.
                    pendingToolImageFollowUpRegistration = true
                    self.showStatus("⚠️ \(provider.displayName) refused an image on a tool result — retrying with it as a follow-up message.")
                    turnLog.recordChatTurn(
                        status: 400,
                        errorMessage: "Tool-result image part rejected by the provider; retrying with the follow-up shape.",
                        outputTokens: 0,
                        finishReason: nil,
                        thinking: latestThinking,
                        response: latestText,
                        toolCalls: []
                    )
                    carriedStepDirective = stepDirective
                    carriedStepReports = stepRelayReports
                    continue
                }

                // A model registered as vision-capable can still refuse an image
                // part: no provider catalog publishes modalities, so that
                // registration is an editorial guess. Un-mark it, say so once, and
                // spend this same step again without pixels instead of failing a
                // conversation that was working until the screenshot.
                if imagesAllowed,
                   stepCarriesImages,
                   !didRetryWithoutImages,
                   let failure = serviceFailure,
                   case .httpStatus(let code, let summary) = failure,
                   code == 400 || code == 422,
                   CloudTurnFailure.indicatesImageRejection(summary) {
                    didRetryWithoutImages = true
                    imagesAllowed = false
                    // The follow-up shape is no longer being tested: this retry
                    // drops images entirely, so a success here must not record a
                    // shape that was never proven.
                    pendingToolImageFollowUpRegistration = false
                    CloudModelRegistry.setVisionSupport(false, forModel: providerModelId, provider: provider)
                    self.applyVisionCapabilityChange(
                        provider: provider,
                        providerModelId: providerModelId,
                        supported: false
                    )
                    self.showStatus("⚠️ \(provider.displayName) rejected the image for this model — marked it text-only and retrying without it.")
                    // The status line is overwritten by the next streamed partial,
                    // so record the downgrade in the transcript too. Otherwise the
                    // model silently stops accepting images with no later clue why.
                    // Re-resolved by identity: the stream above suspended for the
                    // whole answer, and a chat inserted or deleted meanwhile
                    // leaves `sIdx` addressing a different conversation.
                    if let liveIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) {
                        self.sessions[liveIdx].messages.append(ChatMessage(
                            role: .system,
                            content: "⚠️ \(provider.displayName) rejected an image for \(CloudModelRegistry.defaultDisplayName(provider: provider, providerModelId: providerModelId)). The model is now marked text-only; re-enable it under Settings → Cloud Providers if that was wrong. Retrying this turn without the image."
                        ))
                    }
                    turnLog.recordChatTurn(
                        status: 400,
                        errorMessage: "Image content rejected by the provider; retrying without images.",
                        outputTokens: 0,
                        finishReason: nil,
                        thinking: latestThinking,
                        response: latestText,
                        toolCalls: []
                    )
                    // The retry is the SAME step: its directive (a subagent
                    // relay or the synthesis instruction) and the reports it
                    // carries have to ride it again.
                    carriedStepDirective = stepDirective
                    carriedStepReports = stepRelayReports
                    continue
                }

                // An over-large `max_tokens` is recoverable too, and it is NOT
                // an overflow: a catalog can publish a window without an output
                // cap, so 20% of that window can be a number the model refuses
                // while the prompt itself is short. Compacting would pay for a
                // summary and change nothing. Lower the reply budget once, keep
                // the new number for the rest of the run, and record the cap
                // when the provider names it — that is capacity evidence about
                // this model, so the next turn does not ask again.
                if !didRetryWithSmallerOutputBudget,
                   let failure = serviceFailure,
                   case .httpStatus(let code, let summary) = failure,
                   code == 400 || code == 422,
                   let recovery = CloudContextPolicy.replyBudgetRecovery(
                       afterRejectionOf: activeBudget,
                       body: summary
                   ) {
                    didRetryWithSmallerOutputBudget = true
                    let previousBudget = activeBudget.effective
                    activeBudget = recovery.budget
                    requestParams.maxTokens = activeBudget.effective > 0
                        ? activeBudget.effective
                        : nil
                    if let published = recovery.publishedLimit {
                        CloudContextPolicy.recordObservedOutputLimit(
                            published,
                            forModelId: providerModelId,
                            providerId: provider.id
                        )
                    }
                    let reason = recovery.publishedLimit == nil
                        ? "refused the requested reply budget"
                        : "caps this model's reply"
                    self.showStatus(
                        "⚠️ \(provider.displayName) \(reason) — retrying this step with \(activeBudget.effective.formatted()) tokens."
                    )
                    if let liveIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) {
                        self.sessions[liveIdx].messages.append(ChatMessage(
                            role: .system,
                            content: "⚠️ \(provider.displayName) \(reason) at \(previousBudget.formatted()) tokens for \(CloudModelRegistry.defaultDisplayName(provider: provider, providerModelId: providerModelId)). Retrying this step with \(activeBudget.effective.formatted())."
                        ))
                    }
                    turnLog.recordChatTurn(
                        status: 400,
                        errorMessage: "Reply budget rejected by the provider; retrying with \(activeBudget.effective) tokens.",
                        outputTokens: 0,
                        finishReason: nil,
                        thinking: latestThinking,
                        response: latestText,
                        toolCalls: []
                    )
                    // Same step, same directive, for the same reason the image
                    // retry keeps it: the report or instruction this attempt
                    // carried is still undelivered until a request is spent.
                    carriedStepDirective = stepDirective
                    carriedStepReports = stepRelayReports
                    continue
                }

                // A context-length rejection is recoverable: compact what is
                // behind this step and spend the SAME request again, once. The
                // alternative — what the app did before — was to end the turn
                // and tell the user to run a command that needs a different
                // model to be available on their Mac.
                if compactionAttempts.shouldAttemptOverflowRecovery,
                   let failure = serviceFailure,
                   case .httpStatus(let code, let summary) = failure,
                   code == 400 || code == 422,
                   CloudTurnFailure.indicatesContextOverflow(summary) {
                    compactionAttempts.beginOverflowRecovery()
                    let outcome = await self.compactCloudHistoryWithProgress(
                        sessionId: sessionId,
                        provider: provider,
                        providerModelId: providerModelId,
                        window: contextWindow,
                        keepRecentMessages: 4
                    )
                    absorbCompaction(outcome)
                    if outcome.didCompact {
                        // Same baseline rule as the pre-flight pass: the
                        // rejected request's size is evidence the provider
                        // refused it, not a floor for the next pass. The
                        // rewritten prompt is what the following steps
                        // actually send, and it is measured the same way the
                        // pre-flight measures its own — raw, so the floor and
                        // the projection it is compared against share a scale
                        // even when `promptScale` is re-learned in between.
                        let floor = rewriteFloorAfterCompaction(
                            isSynthesisTurn: ranSynthesisTurn
                        )
                        compactionAttempts.recordRewrite(promptTokens: floor)
                        contextCompactionFailure = nil
                        turnLog.recordChatTurn(
                            status: 400,
                            errorMessage: "Context overflow; compacted older history and retrying this step.",
                            outputTokens: AppleFoundationModelService.recordedOutputTokenCount(for: latestText),
                            finishReason: nil,
                            thinking: latestThinking,
                            response: latestText,
                            toolCalls: []
                        )
                        self.showStatus(
                            "🗂 The conversation exceeded this model's context window — compacted older history and retrying the step.",
                            sessionId: sessionId
                        )
                        // Same step, same directive: a compaction must not eat
                        // the report or the instruction this attempt carried.
                        carriedStepDirective = stepDirective
                        carriedStepReports = stepRelayReports
                        continue
                    }
                    contextCompactionFailure = outcome.failure
                    guard !Task.isCancelled, self.ownsTurn(sessionId: sessionId, generationId: myGenerationId) else { return }
                    // Same reason as the pre-flight: the pass suspended long
                    // enough for the sessions array to be reordered or pruned,
                    // and every later read below must use a fresh index.
                    guard let liveIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) else {
                        endTurnBecauseSessionVanished(myGenerationId)
                        return
                    }
                    sIdx = liveIdx
                }

                if let failure = serviceFailure {
                    // A request that reached the provider and failed was still
                    // billed for its prompt, and this step has no usage block to
                    // price: charge the estimate so the run total and the
                    // session's spend describe every request the provider saw.
                    // A credential refusal the client reports before it connects
                    // is the exception (`spentRequest`).
                    if failure.spentRequest {
                        chargeUnreturnedStep()
                    }
                    var errText = "⚠️ \(provider.displayName) error: \(failure.localizedDescription)"
                    if isAgentTurn, case .httpStatus(let code, let summary) = failure, code == 400 || code == 422 {
                        if CloudTurnFailure.indicatesContextOverflow(summary) {
                            // A long agent run overflows the provider's context
                            // window too; blaming tool schemas there sends the
                            // user after the wrong setting. The advice names
                            // which history this is: one that already compacted,
                            // one whose compaction failed, or one with no
                            // attempt at all.
                            errText += CloudOverflowAdvice.text(
                                alreadyCompacted: compactionAttempts.historyWasRewritten,
                                failure: contextCompactionFailure,
                                providerName: provider.displayName
                            )
                        } else {
                            errText += " Tool schemas may be unsupported for this model — turn Agent Tools off, or register the model under the provider's no-tools key (`dynamoe_cloud_\(provider.id)_no_tools`)."
                        }
                    }
                    self.endTurn(sessionId)
                    // Earlier steps (and any summarizer pass) were billed even
                    // though this one failed. The status line is the only place
                    // that total is reported on this path; the transcript row
                    // keeps the error itself.
                    var statusText = errText
                    if !runTotals.isEmpty {
                        statusText += " · ☁️ run total so far: \(runTotals.report.statusSuffix)"
                    }
                    self.showStatus(statusText, kind: .warning, sessionId: sessionId)
                    if let sIdx = self.sessions.firstIndex(where: { $0.id == sessionId }),
                       let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == stepMessageId }) {
                        let partialPrefix = latestText.isEmpty ? "" : latestText + "\n\n"
                        self.sessions[sIdx].messages[mIdx].prefillStatus = nil
                        self.sessions[sIdx].messages[mIdx].content = partialPrefix + errText
                        self.sessions[sIdx].messages[mIdx].isThinking = false
                    }
                    turnLog.recordChatTurn(
                        status: 500,
                        errorMessage: errText,
                        outputTokens: AppleFoundationModelService.recordedOutputTokenCount(for: latestText),
                        finishReason: nil,
                        thinking: latestThinking,
                        response: latestText,
                        toolCalls: []
                    )
                    self.dequeueAndRunNextPromptIfNeeded(sessionId: sessionId)
                    return
                }

                // The step came back without a failure: if it was the follow-up
                // retry, the shape is now PROVEN for this model, so record it
                // for later turns. A retry that failed again never reaches here.
                if pendingToolImageFollowUpRegistration {
                    pendingToolImageFollowUpRegistration = false
                    CloudModelRegistry.setToolImageFollowUp(
                        true, forModel: providerModelId, provider: provider
                    )
                }

                let finalElapsed = max(CFAbsoluteTimeGetCurrent() - generationStartTime, 0.001)
                let generatedTokens = generatedTokenCount()
                // A stream cut mid-reply after sending chunks was still
                // processed by the provider (the same physical event as a
                // mid-stream failure), so when no complete usage arrived,
                // charge the prompt and generated prefix from the estimate
                // rather than leaving `cumulativeCost` unchanged.
                if endedWithoutTerminal, reportedUsage?.completionTokens == nil {
                    chargeUnreturnedStep()
                } else {
                    // The provider's own prompt count replaces the step's estimate.
                    // It is the FULL prompt (cache reads included), because the
                    // header reports the context the model was given, not the part
                    // of it that was billed at the fresh rate.
                    var stepCost: Double?
                    if let usage = reportedUsage {
                        turnLog.noteProviderUsage(
                            promptTokens: usage.promptTokens,
                            cachedTokens: usage.cachedTokens,
                            cacheWriteTokens: usage.cacheWriteTokens
                        )
                        // Spend accumulates per step: every step is its own billed
                        // request, and a run that never reaches its final status
                        // line still cost what it cost. The same number feeds the
                        // summary line below.
                        if let cost = CloudPricingStore.pricing(
                            forModel: providerModelId,
                            providerId: provider.id
                        )?.cost(for: usage) {
                            stepCost = cost
                            if let sIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) {
                                self.sessions[sIdx].cumulativeCost = (self.sessions[sIdx].cumulativeCost ?? 0) + cost
                            }
                        }
                    }

                    // One request's contribution, with the app's estimate standing
                    // in for each column the provider omitted (and marking the run
                    // `(est.)` when it had to).
                    runTotals.add(
                        usage: reportedUsage,
                        estimatedPromptTokens: stepEstimatedPrompt,
                        estimatedOutputTokens: generatedTokens,
                        cost: stepCost
                    )
                }
                // A cut-off stream's tool calls are not executed and never
                // enter the stored message, so they must not be counted as the
                // assistant estimate that the next step's delta subtracts.
                let willExecuteToolCalls = CloudAgentStepPlan.shouldExecuteToolCalls(
                    offeredToolCount: tools.count,
                    callCount: stepToolCalls.count,
                    streamTerminated: !endedWithoutTerminal
                )
                let contextFinalTotal = reconcileContextAfterStep(
                    usage: reportedUsage,
                    stepEstimatedPrompt: stepEstimatedPrompt,
                    visibleRawEstimate: visibleOutputRawEstimate(includeToolCalls: willExecuteToolCalls),
                    hiddenReasoningRawEstimate: hiddenReasoningRawEstimate(),
                    toolCallCount: stepToolCalls.count
                )
                let finalTokPerSec = Double(generatedTokens) / finalElapsed

                if let sIdx = self.sessions.firstIndex(where: { $0.id == sessionId }),
                   let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == stepMessageId }) {
                    self.sessions[sIdx].messages[mIdx].prefillStatus = nil
                    self.sessions[sIdx].messages[mIdx].content = latestText
                    self.sessions[sIdx].messages[mIdx].thinkingContent = latestThinking.isEmpty ? nil : latestThinking
                    self.sessions[sIdx].messages[mIdx].isThinking = false
                    self.sessions[sIdx].messages[mIdx].timestamp = Date()
                    self.sessions[sIdx].messages[mIdx].tokenCount = generatedTokens
                    self.sessions[sIdx].messages[mIdx].tokensPerSec = finalTokPerSec
                    self.sessions[sIdx].messages[mIdx].thinkingTimeSeconds = thinkingDuration
                    if sawFirstDelta {
                        self.sessions[sIdx].messages[mIdx].timeToFirstTokenSeconds = max(firstDeltaAt - generationStartTime, 0.0)
                    }
                    self.sessions[sIdx].cumulativeTokenCount = contextFinalTotal
                }
                turnLog.recordChatTurn(
                    status: 200,
                    errorMessage: nil,
                    outputTokens: generatedTokens,
                    finishReason: finishReason,
                    thinking: latestThinking,
                    response: latestText,
                    toolCalls: stepToolCalls.map { call in
                        ParsedToolCall(
                            name: call.name,
                            arguments: call.decodedArguments ?? [:],
                            rawArguments: call.argumentsJSON,
                            rawText: call.argumentsJSON
                        )
                    }
                )

                // === Native function-calling agent step ===
                var ranComplete = false
                var failureLoop = false
                // A step whose stream closed without `[DONE]` or a finish
                // reason asked for calls the provider never proved it finished
                // writing. The parser hands back whole call objects either way,
                // so a cut-off call and a complete one cannot be told apart, and
                // these calls include irreversible writes: they do not run. The
                // truncation notice below says the step was cut off, which is
                // the warning the user would otherwise read only after the file
                // had already changed.
                let unprovenCallCount = endedWithoutTerminal ? stepToolCalls.count : 0
                if willExecuteToolCalls {
                    self.showStatus("⚙️ Executing \(stepToolCalls.count) tool call(s)...")
                    let outcome = await self.executeCloudToolCalls(
                        calls: stepToolCalls,
                        mode: mode,
                        sessionId: sessionId,
                        messageId: stepMessageId,
                        myGenerationId: myGenerationId,
                        turnId: cloudTurnId,
                        guardState: self.turns.guardState(for: sessionId, generationId: myGenerationId),
                        contextWindow: contextWindow,
                        cloudVisionCapable: imagesAllowed
                    )
                    // The step's counters go straight back to the record, so the
                    // next step starts where this one stopped instead of from
                    // nothing. Keyed by GENERATION: an interrupted send is
                    // replaced before its cancelled step unwinds, and charging
                    // the replacement for this turn's failures is exactly what
                    // the store's ownership check refuses.
                    self.turns.setGuardState(outcome.guardState, for: sessionId, generationId: myGenerationId)
                    if outcome.cancelled {
                        if let sIdx = self.sessions.firstIndex(where: { $0.id == sessionId }),
                           let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == stepMessageId }),
                           var current = self.sessions[sIdx].messages[mIdx].toolCalls {
                            for i in current.indices
                                where current[i].status == .running || current[i].status == .awaitingApproval || current[i].status == .awaitingInput {
                                current[i].status = .error
                                current[i].error = "Cancelled by user."
                            }
                            self.sessions[sIdx].messages[mIdx].toolCalls = current
                        }
                        if self.ownsTurn(sessionId: sessionId, generationId: myGenerationId) {
                            self.endTurn(sessionId)
                            self.showStatus("⏹ Tool execution stopped by user.")
                        }
                        return
                    }
                    ranComplete = outcome.ranComplete
                    failureLoop = outcome.failureLoop

                    // A `view_image` executed in THIS step wrote a fresh record
                    // with a fresh id into the live session. The dictionary was
                    // built from the pre-turn snapshot, so the next step's
                    // `assemble` would look up `toolImageDataURLs[record.id]`,
                    // find nil, and send a text-only tool message — telling the
                    // model the image is attached while never sending it, which
                    // also made `carriesToolImages(outbound)` false and left the
                    // two-stage refusal path dead for same-turn images. Encode
                    // the step's new records now, off the main actor, and merge.
                    if imagesAllowed,
                       let sIdx = self.sessions.firstIndex(where: { $0.id == sessionId }),
                       let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == stepMessageId }),
                       let stepRecords = self.sessions[sIdx].messages[mIdx].toolCalls {
                        let missing = Self.toolRecordsNeedingImageEncoding(
                            stepRecords, encoded: toolImageDataURLs
                        )
                        if !missing.isEmpty {
                            let encoded = await Task.detached(priority: .userInitiated) {
                                Self.buildToolImageDataURLs(for: missing)
                            }.value
                            toolImageDataURLs.merge(encoded) { _, new in new }
                        }
                    }

                    if CloudAgentLoopPolicy.shouldContinue(
                        stepCallCount: stepToolCalls.count,
                        step: step,
                        maxSteps: AgentStepBudget.compareCap(self.agentStepCap),
                        ranComplete: outcome.ranComplete,
                        failureLoop: outcome.failureLoop,
                        cancelled: outcome.cancelled
                    ) {
                        // Auto-relay: completed background subagents whose final
                        // reports have not reached the conversation ride the next
                        // step's system message so the coordinator can present
                        // them instead of the run ending with the report dropped.
                        _ = await takeSubagentRelayDirective()
                        let nextMessageId = UUID()
                        if let sIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) {
                            self.sessions[sIdx].messages.append(ChatMessage(
                                id: nextMessageId,
                                role: .assistant,
                                content: "",
                                thinkingContent: nil,
                                isThinking: false
                            ))
                        }
                        currentMessageId = nextMessageId
                        step += 1
                        continue
                    }
                    if failureLoop {
                        self.showStatus("🛡️ Tool loop guard hit — ending the agent run.")
                    } else if ranComplete {
                        self.showStatus("✅ Task complete — \(provider.displayName).")
                    }
                }

                // Forced-synthesis escalation: a guard-tripped or
                // budget-exhausted run otherwise ends on an assistant turn whose
                // content is empty beside its tool records, so the user gets no
                // answer. Spend ONE tools-disabled turn, mirroring the weights
                // path, and let the model present what it already learned.
                let wantedAnotherToolRound = stepToolCalls.count > 0 && !ranComplete && !failureLoop
                let budgetExhausted = wantedAnotherToolRound
                    && AgentStepBudget.isExhausted(step: step, cap: self.agentStepCap)
                if toolsEnabled,
                   CloudAgentLoopPolicy.shouldForceSynthesis(
                       failureLoop: failureLoop,
                       budgetExhausted: budgetExhausted,
                       ranComplete: ranComplete,
                       alreadyForced: ranSynthesisTurn
                   ) {
                    ranSynthesisTurn = true
                    relayDirective = CloudAgentSynthesis.directive
                    let nextMessageId = UUID()
                    if let sIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) {
                        self.sessions[sIdx].messages.append(ChatMessage(
                            id: nextMessageId,
                            role: .assistant,
                            content: "",
                            thinkingContent: nil,
                            isThinking: false
                        ))
                    }
                    currentMessageId = nextMessageId
                    step += 1
                    self.showStatus(
                        failureLoop
                            ? "🛡️ Tool loop guard hit — forcing final answer..."
                            : "🛡️ Step budget exhausted — forcing final answer...",
                        kind: .warning,
                        sessionId: sessionId
                    )
                    continue
                }

                // Result-delivery relay: the run is ending, but this session
                // still has completed subagents whose reports never reached the
                // conversation (the model spawned one and stopped without
                // polling). Spend ONE tools-disabled turn so the coordinator
                // presents them instead of dropping them.
                //
                // In-flight subagents land their reports later, so wait for them
                // first — the weights path waits at the same point, and skipping
                // it here would end the run while a report is still being
                // written.
                if toolsEnabled, !ranComplete, !ranSynthesisTurn,
                   AgentStepBudget.allowsAnotherStep(step: step, cap: self.agentStepCap) {
                    await self.awaitSessionSubagents(sessionId: sessionId, timeout: 120)
                    // The wait can last two minutes; a Stop or a replacement
                    // send during it owns the turn now. The loop-top check
                    // already ran, so without this the relay relabelled a
                    // stopped generation as running again.
                    guard !Task.isCancelled, self.ownsTurn(sessionId: sessionId, generationId: myGenerationId) else { return }
                }
                if toolsEnabled, !ranComplete, !ranSynthesisTurn,
                   AgentStepBudget.allowsAnotherStep(step: step, cap: self.agentStepCap),
                   await takeSubagentRelayDirective() {
                    ranSynthesisTurn = true
                    let nextMessageId = UUID()
                    if let sIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) {
                        self.sessions[sIdx].messages.append(ChatMessage(
                            id: nextMessageId,
                            role: .assistant,
                            content: "",
                            thinkingContent: nil,
                            isThinking: false
                        ))
                    }
                    currentMessageId = nextMessageId
                    step += 1
                    self.showStatus("📨 Subagent report ready — relaying results to user...")
                    continue
                }

                // A max-token cut ends the turn looking complete: the provider
                // reports `finish_reason: "length"` (or `"max_tokens"`) and just
                // stops. The same is true of a stream closed without any
                // terminal marker — the provider reports nothing at all, so the
                // app says it. Park the notice in the transcript either way,
                // because the status line is transient and `.system` rows are
                // never replayed into the provider's history.
                // Classified rather than compared: the wire spelling is the
                // provider's, so an endpoint that says `MAX_TOKENS` hit the
                // same limit this notice exists for.
                let truncatedAtLimit = CloudFinishDisposition(finishReason: finishReason) == .outputLimit
                let truncationNotice: String?
                if truncatedAtLimit {
                    truncationNotice = CloudContextPolicy.outputLimitNotice(activeBudget)
                } else if endedWithoutTerminal {
                    // Naming the refused calls matters: the assistant message
                    // shows none of them (a call record is only written when it
                    // runs), so without this line the request simply vanished.
                    if unprovenCallCount > 0 {
                        let noun = unprovenCallCount == 1 ? "tool call it had started was" : "\(unprovenCallCount) tool calls it had started were"
                        truncationNotice = "⚠️ \(provider.displayName) closed the connection before the reply finished, so this step was cut off. The \(noun) not run."
                    } else {
                        truncationNotice = "⚠️ \(provider.displayName) closed the connection before the reply finished, so the answer above may be incomplete."
                    }
                } else {
                    truncationNotice = nil
                }
                if let truncationNotice, let sIdx = self.sessions.firstIndex(where: { $0.id == sessionId }) {
                    let insertAt = self.sessions[sIdx].messages.firstIndex(where: { $0.id == stepMessageId })
                        .map { $0 + 1 } ?? self.sessions[sIdx].messages.count
                    self.sessions[sIdx].messages.insert(
                        ChatMessage(role: .system, content: truncationNotice),
                        at: insertAt
                    )
                }

                // The step's tool execution is the last suspension before this
                // point, and a send admitted during it mints a replacement
                // record that `endTurn` would then delete — Stop would no longer
                // reach the live turn and the send gate would open under it.
                // Nothing between the loop-top check and here replaces the
                // record today, so the window is closed by gate luck rather than
                // by a guard; the weights path's finalizer states the same rule.
                guard self.ownsTurn(sessionId: sessionId, generationId: myGenerationId) else { return }
                // Before `endTurn`, like the on-device finalizer: a figure
                // written for a conversation the store no longer names is a
                // report about nothing.
                self.turns.setTelemetry(
                    TurnTelemetry(tokensPerSecond: finalTokPerSec, totalTokens: generatedTokens),
                    for: sessionId
                )
                self.endTurn(sessionId)
                let turnCost = runTotals.report
                // `4.20 s` rather than "in 4200.00 ms": the old phrasing put the
                // duration straight after the token counts, so "… in 4200.00 ms"
                // read as another input figure.
                let durationText = finalElapsed >= 1
                    ? String(format: "%.2f s", finalElapsed)
                    : String(format: "%.0f ms", finalElapsed * 1000.0)
                self.showStatus(
                    "☁️ \(provider.displayName) — \(turnCost.statusSuffix) · \(durationText) · \(String(format: "%.1f", finalTokPerSec)) tok/s"
                        + (truncatedAtLimit ? " · truncated at \(activeBudget.effective.formatted()) tokens." : "")
                        + (truncationNotice != nil && !truncatedAtLimit ? " — stream ended early." : ""),
                    sessionId: sessionId,
                    // The plain end line restates the row's own footer, so it
                    // must not float over another chat. A TRUNCATED end is a
                    // fault the row does not state, so it keeps its pill.
                    narration: !truncatedAtLimit && truncationNotice == nil
                )
                self.dequeueAndRunNextPromptIfNeeded(sessionId: sessionId)
                return
            }
        }
        // Registered synchronously, one line after creation: a `Task` body is
        // not entered until it runs, so the handle is in the record before the
        // loop can observe its own turn.
        turns.setTask(cloudTask, for: sessionId)
        return true
    }

    /// Executes one step's provider-issued calls through the shared harness.
    ///
    /// A record per call is committed to the assistant message BEFORE any
    /// execution, so the tool timeline and the reconstructed request agree even
    /// when the run is interrupted. Each call then passes the same guards the
    /// weights path applies: malformed or empty arguments are rejected without
    /// spending an approval, state-changing tools gate on HITL unless Turbo
    /// Mode is on, and outcomes feed the shared failure/repeat counters that
    /// decide whether the loop must stop.
    ///
    /// `mode` is the TURN's mode, carried by value from the step that started
    /// it. `executeTool` defaults it to `AgentHarness.shared.activeMode`, which
    /// is process-global and therefore mutable mid-turn; a plan turn that read
    /// the global could execute a write if the user flipped the pill while it
    /// ran.
    private func executeCloudToolCalls(
        calls: [CloudToolCall],
        mode: AgentMode,
        sessionId: UUID,
        messageId: UUID,
        myGenerationId: UInt64,
        turnId: UUID,
        guardState: AgentRunGuardState,
        // The cloud model's own context window (resolved by `startCloudGeneration`
        // from `CloudContextPolicy.window`), so tool outputs are clamped to the
        // model actually serving this turn — never to a local checkpoint that
        // happens to be loaded in `CompletionEngine.shared`.
        contextWindow: Int?,
        // Whether THIS conversation's cloud model is marked vision-capable.
        // `view_image` is available on a cloud turn only when it is, and the
        // gate is a static function with no conversation context, so the answer
        // travels in and is bound as a task-local around the call.
        cloudVisionCapable: Bool
    ) async -> (cancelled: Bool, ranComplete: Bool, failureLoop: Bool, guardState: AgentRunGuardState) {
        let agent = AgentHarness.shared
        // This turn's OWN counters, carried by value for the whole step. Every
        // write below goes to this copy, and the copy goes back to the record
        // when the step ends — the harness has no per-process counters left to
        // race another live agent turn against.
        var guardState = guardState
        var parsed: [ParsedToolCall?] = []
        var records: [ToolCallRecord] = []

        for call in calls {
            if let arguments = call.decodedArguments {
                parsed.append(ParsedToolCall(
                    name: call.name,
                    arguments: arguments,
                    rawArguments: call.argumentsJSON,
                    rawText: call.argumentsJSON
                ))
                records.append(ToolCallRecord(
                    name: call.name,
                    arguments: arguments.mapValues { "\($0)" },
                    rawArguments: call.argumentsJSON,
                    status: .running
                ))
            } else {
                let error = "Malformed arguments JSON — this call was not executed."
                parsed.append(nil)
                records.append(ToolCallRecord(
                    name: call.name,
                    arguments: [:],
                    rawArguments: call.argumentsJSON,
                    status: .error,
                    output: AgentHarness.renderToolResultForModel(
                        AgentHarness.toolErrorJSON(tool: call.name, error: error)
                    ),
                    error: error
                ))
                guardState.recordMalformedToolCall(toolName: call.name, arguments: [:])
            }
        }

        if let sIdx = sessions.firstIndex(where: { $0.id == sessionId }),
           let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == messageId }) {
            var current = sessions[sIdx].messages[mIdx].toolCalls ?? []
            current.append(contentsOf: records)
            sessions[sIdx].messages[mIdx].toolCalls = current
        }

        func updateRecord(_ id: UUID, _ mutate: (inout ToolCallRecord) -> Void) {
            guard let sIdx = sessions.firstIndex(where: { $0.id == sessionId }),
                  let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == messageId }),
                  var current = sessions[sIdx].messages[mIdx].toolCalls,
                  let idx = current.firstIndex(where: { $0.id == id }) else { return }
            mutate(&current[idx])
            sessions[sIdx].messages[mIdx].toolCalls = current
        }

        // Resolved from THIS turn's conversation, not the window's selection:
        // two sessions can be live at once and each runs in its own directory.
        let baseWorkingDirectory = resolvedWorkingDirectoryURL(for: sessionId)
        var ranComplete = false

        for (index, call) in calls.enumerated() {
            AgentActivity.shared.begin(.toolCall)
            defer { AgentActivity.shared.end(.toolCall) }

            if Task.isCancelled || !ownsTurn(sessionId: sessionId, generationId: myGenerationId) {
                return (true, ranComplete, false, guardState)
            }
            let record = records[index]
            guard let parsedCall = parsed[index] else { continue }

            showStatus("⚙️ Executing [\(index + 1)/\(calls.count)]: \(call.name)...")

            // A call whose required arguments are all empty is a broken
            // scaffold: reject it without executing and without a HITL prompt.
            if AgentHarness.hasEmptyRequiredArguments(toolName: call.name, arguments: parsedCall.arguments) {
                guardState.recordMalformedToolCall(toolName: call.name, arguments: parsedCall.arguments)
                let emptyArgJSON = AgentHarness.toolErrorJSON(
                    tool: call.name,
                    error: "Empty arguments — this call carried no usable parameters and was not executed. Either provide real arguments, or stop calling tools and answer the user directly from what you already know."
                )
                updateRecord(record.id) { rec in
                    rec.status = .error
                    rec.error = "Rejected: required arguments were empty."
                    rec.output = AgentHarness.renderToolResultForModel(emptyArgJSON)
                }
                continue
            }
            guardState.recordToolCallValidity(true)

            // The agent's questions: the turn parks on the operator until they
            // answer in the card. Shared with the weights loop below so both
            // ask and record identically.
            if call.name == AskUserTool.toolName {
                let ask = await runAskUserCall(
                    call: parsedCall,
                    recordId: record.id,
                    sessionId: sessionId,
                    messageId: messageId
                )
                guardState.recordFinishedToolCall(
                    toolName: call.name,
                    arguments: parsedCall.arguments,
                    status: ask.status
                )
                if Task.isCancelled {
                    return (true, ranComplete, false, guardState)
                }
                continue
            }

            let isTurbo = TurboModeSettings.isEnabled
            // The destination the approval card displays is pinned here and
            // handed to the call below, so a `defaults write` between approval
            // and execution cannot send the key somewhere else.
            let subQEndpoint = call.name == "subq_decide" ? SubQDecisionSettings.endpoint() : nil
            // The destination branch the apply card names is pinned the same
            // way, so a `git checkout` while the card sits open is refused
            // rather than landing the patch on a branch the operator never saw.
            // Resolved before the card can be clicked; `nil` for any other tool
            // and for a run whose record cannot be read, where the tool answers
            // for itself.
            // A tool switched off in Settings (Skills, an unarmed decisions key,
            // background subagents) is refused by `executeTool` without running,
            // so it must not raise a card for an action that cannot happen —
            // nor pay for the apply destination read below.
            // Bound to THIS cloud turn: the gate is a static function with no
            // conversation context, and a cloud turn has no local ground. Read
            // unbound, a cloud vision model with no local tower answered
            // "unavailable" here while `executeTool` (bound below) allowed the
            // call — harmless today because `view_image` is not approval-gated,
            // but a card would be silently skipped if it ever became one.
            let isUnavailable = AgentHarness.$executingCloudTurn.withValue(true) {
                AgentHarness.$executingCloudVisionCapable.withValue(cloudVisionCapable) {
                    AgentHarness.toolUnavailableReason(call.name) != nil
                }
            }
            let applyDestination = call.name == "apply_subagent_changes" && !isUnavailable
                ? await ApplySubagentChangesTool.approvalExpectation(arguments: parsedCall.arguments)
                : nil
            // A tool plan mode withholds is refused by `executeTool` without
            // running, so asking the user first offered them a write the mode had
            // already denied.
            // Turbo Mode may skip a routine write, never the prompt that
            // guards the SubQ key: a `defaults write` earlier in the same
            // assistant message could otherwise aim `subq_decide` off-host
            // with no card shown at all.
            let turboBypasses = isTurbo && AgentHarness.turboModeMayBypassApproval(
                toolName: call.name,
                arguments: parsedCall.arguments,
                mode: mode,
                subQEndpoint: subQEndpoint
            )
            if !isUnavailable, AgentHarness.requiresApproval(
                toolName: call.name,
                arguments: parsedCall.arguments,
                mode: mode,
                subQEndpoint: subQEndpoint
            ), !turboBypasses {
                updateRecord(record.id) { rec in
                    rec.status = .awaitingApproval
                    if let subQEndpoint { rec.pinnedEndpoint = subQEndpoint.absoluteString }
                }
                // Scoped to this conversation: an approval card lives in ITS
                // transcript, so the pill must not float over a chat that cannot
                // answer it. The sidebar row carries the durable cue — see the
                // `.awaitingApproval` phase below.
                showStatus(
                    "🛡️ Action requires confirmation: \(call.name)",
                    sessionId: sessionId
                )
                // Registered before the card can be clicked, so a Stop in this
                // conversation declines it and a Stop in another one does not.
                ActionApprovalManager.shared.register(id: record.id, scope: .session(sessionId))
                // The wait is a human's, not the model's: the row stops pulsing
                // and shows a hand, so a background agent parked on a card in
                // another chat is visible instead of looking productive. The
                // phase found on the way in is restored on the way out — a
                // first-step approval has not produced a token, and "generating"
                // would claim one — and the restore is `defer`-based inside the
                // wrapper, so a throw or a cancellation between the two cannot
                // leave the conversation stuck on `.awaitingApproval` for the
                // rest of the window's life.
                let approved = await withParkedPhase(sessionId: sessionId, phase: .awaitingApproval) {
                    await ActionApprovalManager.shared.waitForApproval(
                        id: record.id,
                        scope: .session(sessionId)
                    )
                }
                if !approved {
                    let rejectJSON = AgentHarness.toolErrorJSON(tool: call.name, error: "Action rejected by user.")
                    // It never ran, so it counts as a rejected call: a failure,
                    // and a refused repeat that clears nothing (see
                    // `AgentRunGuardState.recordFinishedToolCall`).
                    guardState.recordFinishedToolCall(
                        toolName: call.name,
                        arguments: parsedCall.arguments,
                        status: .rejected
                    )
                    updateRecord(record.id) { rec in
                        rec.status = .rejected
                        rec.error = "Action rejected by user."
                        rec.output = AgentHarness.renderToolResultForModel(rejectJSON)
                    }
                    continue
                }
            }

            if Task.isCancelled || !ownsTurn(sessionId: sessionId, generationId: myGenerationId) {
                // The approval above has been consumed but this call will never
                // run. Leaving the record at `.awaitingApproval` keeps an
                // interactive card on screen with no continuation behind it,
                // so a later click would resolve nothing.
                updateRecord(record.id) { rec in
                    rec.status = .error
                    rec.error = "Cancelled by user."
                }
                return (true, ranComplete, false, guardState)
            }

            let execResult = await self.withTurnGrammarGuard(sessionId: sessionId) {
                await self.withToolActivity(sessionId: sessionId) {
                    await AgentHarness.$executingCloudTurn.withValue(true) {
                        await AgentHarness.$executingCloudVisionCapable.withValue(cloudVisionCapable) {
                            await agent.executeTool(
                                call: parsedCall,
                                workingDirectory: baseWorkingDirectory,
                                maxOutputLength: self.effectiveToolOutputTokenBudget(
                                    contextWindow: contextWindow
                                ),
                                mode: mode,
                                turnId: turnId,
                                sessionId: sessionId,
                                approvedSubQEndpoint: subQEndpoint,
                                approvedApplyDestination: applyDestination,
                                // A bypassed card is not a reviewed command: this call's
                                // children get the allowlist, not the operator's credentials.
                                unreviewed: turboBypasses,
                                // The turn's counters go in and come back: the tool itself
                                // moves them for a repeated search or a failed fetch.
                                guardState: guardState,
                                // The TURN's own surface: a `tools_load` here must not
                                // move a neighbour's advertised tools, and the search
                                // guard's unload must remove it for this turn only.
                                toolSet: turns.toolSet(for: sessionId)
                            )
                        }
                    }
                }
            }
            guardState = execResult.guardState
            // Outcome, failure streaks and the repeated-call fingerprint in one
            // place. A call that never ran is counted WITHOUT clearing: see
            // `ToolExecutionStatus.didNotRun` and
            // `AgentRunGuardState.recordFinishedToolCall`. `recordToolCallFingerprint`
            // CLEARS every count for the mutating tools, so fingerprinting a
            // refused `file_write` would reset the repeat guard on each attempt
            // and leave only the step budget bounding the loop.
            guardState.recordFinishedToolCall(
                toolName: call.name,
                arguments: parsedCall.arguments,
                status: execResult.record.status
            )
            // `isCompleted` covers every tool that ends the run (the harness's
            // loop guards set it too), matching the weights path. The rule lives
            // on the status so both turn loops read it the same way — a withheld
            // `complete` must not end the run, because plan mode took it away so
            // the turn could finish with a plan.
            if execResult.record.status.endsAgentRun(
                toolName: call.name,
                isCompleted: execResult.isCompleted
            ) {
                ranComplete = true
            }

            updateRecord(record.id) { rec in
                Self.applyExecutionOutcome(&rec, from: execResult.record)
            }
        }

        // The COUNTS are this turn's; the LIMITS are the harness's settings.
        // One rule for every loop: see `ToolLoopGuardPolicy`.
        let failureLoop = guardState.tripReason(limits: agent.loopGuardLimits) != nil

        return (
            Task.isCancelled || !ownsTurn(sessionId: sessionId, generationId: myGenerationId),
            ranComplete,
            failureLoop,
            guardState
        )
    }

    /// Builds the raw-token prompt for an agent continuation turn: the previous
    /// turn's actual prompt+generated token ids plus the freshly tokenized turn
    /// suffix (end tag + tool-response/continuation text). Re-tokenizing the
    /// accumulated text can diverge by one token when generation was cut
    /// mid-tag, which breaks exact prefix reuse on hybrid models and forces a
    /// full re-prefill; splicing the real ids makes the pin match byte-exact.
    /// Returns nil when the suffix cannot be tokenized (caller falls back to
    /// the string path).
    private func buildSplicedContinuationTokens(
        basePromptTokens: [UInt32],
        generatedTokenIds: [UInt32],
        turnText: String,
        endTag: String,
        suffix: String,
        encode: (String) throws -> [UInt32]
    ) -> [UInt32]? {
        var tokens = basePromptTokens
        // A turn whose CONTENT had to be rewritten — a parameter closer split across
        // lines (`</parameter=\n>`), or a heredoc the model over-ran — cannot be
        // spliced from the raw ids without teaching the model its own broken shape.
        // Re-encode the prepared turn instead. That costs one full re-prefill for the
        // turn (the pin no longer matches byte-for-byte), which is cheaper than the
        // loop. Closers/end-tag appended only for structure do NOT count as a content
        // change, so the common freeze case keeps the cheap exact splice.
        let prepared = prepareAssistantTurnText(turnText, endTag: endTag)
        if prepared.contentChanged {
            guard let preparedIds = try? encode(prepared.text), !preparedIds.isEmpty else { return nil }
            tokens.append(contentsOf: preparedIds)
        } else {
            tokens.append(contentsOf: generatedTokenIds)
            // `turnText` MUST be the raw decoded turn, never a normalized copy: the
            // closure decision has to be made against what the model actually emitted.
            guard let closure = StreamingToolParser.turnClosureSuffix(
                forRawDecodedTurn: turnText,
                endTag: endTag,
                encode: encode
            ) else { return nil }
            tokens.append(contentsOf: closure)
        }
        guard let suffixIds = try? encode(suffix), !suffixIds.isEmpty else { return nil }
        tokens.append(contentsOf: suffixIds)
        return tokens
    }

    /// The assistant turn text as it should be committed, plus whether the CONTENT
    /// (not just appended closers/end tag) changed. Repairs a split parameter closer,
    /// restores structural closers the freeze or token cap cut, and trims a heredoc
    /// the model over-ran. `contentChanged == false` means the raw generated ids plus
    /// the closure tokens reproduce it, so the caller can splice cheaply.
    private func prepareAssistantTurnText(_ decoded: String, endTag: String) -> (text: String, contentChanged: Bool) {
        var text = StreamingToolParser.repairSplitParameterClosers(decoded)
        var contentChanged = text != decoded
        for tag in StreamingToolParser.structuralClosureTags(forRawDecodedTurn: text) {
            text += tag
        }
        // Truncation needs the value closed to find it, so it runs after the closers.
        let beforeTruncate = text
        text = StreamingToolParser.truncateHeredocOverruns(inTurnText: text)
        if text != beforeTruncate { contentChanged = true }
        // A collapsed command argument (a repetition degeneration) must not be pinned
        // into history: the model would keep attending to — and imitating — tens of
        // thousands of repeated characters. Replace it with a short placeholder.
        let beforeCompress = text
        text = StreamingToolParser.compressDegenerateCommandArguments(inTurnText: text)
        if text != beforeCompress { contentChanged = true }
        if !text.contains(endTag) {
            text += endTag
        }
        return (text, contentChanged)
    }

    /// The pre-execution freeze fires the moment `</function>` closes, so a frozen
    /// tool call is routinely committed to context WITHOUT its `</tool_call>`
    /// closer. Spliced into the next prompt verbatim, the model's own history
    /// becomes a stack of structurally invalid call examples and it starts
    /// inventing shapes (observed: `<parameter=url>` re-opened inside a
    /// `<parameter=url>` value, then repeating a malformed call verbatim). Close
    /// the block and terminate the turn so the model always reads back valid
    /// examples of its own format. Paired with `buildSplicedContinuationTokens`,
    /// which performs the same normalization on the token stream.
    private func closedAssistantTurnText(_ decoded: String, endTag: String) -> String {
        prepareAssistantTurnText(decoded, endTag: endTag).text
    }

    // MARK: - Autoregressive Generation (CompletionEngine orchestrator)

    /// Thin orchestrator: builds and tokenizes the prompt, launches the
    /// headless CompletionEngine turn, consumes its event stream to drive the
    /// historical UI writes, then runs the agent-orchestration phase (tool
    /// execution, HITL approvals, multi-step recursion) verbatim.
    /// `images` are the turn's attachments, already decoded, in prompt order and
    /// matching the image placeholders the caller wrote into `customPrompt`. Only a
    /// family with a vision tower consumes them; the engine refuses a turn whose
    /// placeholder count disagrees with this list rather than dropping pixels.
    /// Returns whether this step actually launched. Most callers are continuations
    /// inside the turn loop and can ignore it; the composer's send path propagates
    /// it, because a launch refused AFTER the messages were appended (lost slot,
    /// engine not ready) is otherwise reported to the caller as accepted work.
    @discardableResult
    private func startAutoregressiveGeneration(customPrompt: String? = nil, promptTokens: [UInt32]? = nil, images: [TurnImage] = [], carriedImageSpans: [TurnImageSpan] = [], sessionId: UUID? = nil, messageId: UUID? = nil, agentStep: Int = 0, isInThinkingContinuation: Bool = false, forceSynthesis: Bool = false, preemptionRetry: Bool = false, slotCarry: TurnSlotClaim? = nil, relayedReports: [String] = [], skipContextPreflight: Bool = false, preflightContinuationSuffix: LocalContinuationSuffix? = nil, preservingTurnIdentity: Bool = false) -> Bool {
        // The conversation this turn IS, resolved ONCE, before anything can
        // terminate it or write a record for it.
        //
        // Every record write, ownership check and terminator below is keyed by
        // THIS value. The optional parameter is not the same thing, and mixing
        // the two was a latent trap: a caller that omitted `sessionId` while
        // the window had a selection launched the turn under the resolved key
        // but asked `ownsTurn(sessionId: nil, …)` — false forever — so the turn
        // could never end itself and its record stranded with the send gate
        // closed over it. A parameter whose absence means "whatever is
        // selected" cannot be the identity of a turn, so it never names one
        // after this point.
        //
        // Refusing a turn with NO resolvable conversation is the store's doing
        // rather than a new rule: every fact about a turn (Stop, retention, the
        // sidebar row, the retry a Stop cancels) is keyed by the conversation
        // it writes into, so such a turn could neither be recorded, stopped,
        // nor protected from eviction. The old single flag did launch it — with
        // no owner — which is the one shape that could only end as an
        // unstoppable turn holding the engine. Every caller resolves a session
        // first (`handleSendMessage` refuses without one), so no reachable path
        // loses a turn here.
        //
        // The `?? UUID()` fallback this replaces was worse than a missing key:
        // the launch and the task registration each minted their OWN random id,
        // so a turn with no conversation got two unreachable records and locked
        // the send gate for good.
        guard let turnSessionId = sessionId ?? selectedSessionId ?? sessions.first?.id else {
            slotCarry?.release()
            return false
        }

        guard let summary = summary,
              let tokenizer = tokenizer else {
            let err = "❌ Metal or Tokenizer not ready for text generation. Please load model and tokenizer in Settings."
            endTurn(turnSessionId)
            if let mId = messageId,
               let sIdx = sessions.firstIndex(where: { $0.id == turnSessionId }),
               let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == mId }) {
                sessions[sIdx].messages[mIdx].content = err
                sessions[sIdx].messages[mIdx].isThinking = false
            }
            showStatus(err, kind: .warning)
            // A retry that brought a claim for the engine slot returns here
            // before the `defer` that owns it exists; the slot would stay
            // claimed with no turn to release it.
            slotCarry?.release()
            return false
        }

        let prompt: String
        if let custom = customPrompt {
            prompt = custom
        } else {
            prompt = promptInput.trimmingCharacters(in: CharacterSet.whitespacesAndNewlines)
        }
        guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            let err = "⚠️ Please enter a prompt to generate text."
            endTurn(turnSessionId)
            showStatus(err, kind: .warning)
            // See the model-not-ready branch: a carried claim has no owner
            // beyond this call.
            slotCarry?.release()
            return false
        }

        // A step can arrive after its conversation was deleted: the turn loop
        // is asynchronous, and the delete path stops the turn it can see, but a
        // continuation already committed to the main actor gets here first. A
        // turn for a session that no longer exists has nowhere to write, holds
        // the engine and cannot be stopped from any composer. Tested against the
        // RESOLVED key, because that is the one the record would be filed under.
        guard sessions.contains(where: { $0.id == turnSessionId }) else {
            endTurn(turnSessionId)
            slotCarry?.release()
            return false
        }

        // An operator's send outranks a subagent's step. The engine is
        // single-flight, so the background turn is stopped rather than raced:
        // cancel it at its next boundary, wait for it to drain, then run this
        // send once. `preemptionRetry` bounds the retry to one attempt, and the
        // "accepted" answer is honest — the work is queued behind a cancellation
        // measured in milliseconds, not refused.
        //
        // FRESH SENDS ONLY: every continuation of the agent loop arrives here
        // too, and preempting from a continuation killed the background run the
        // coordinator's OWN turn had spawned, at the coordinator's next step.
        // A continuation waits for the slot at the claim below instead.
        //
        // "Stopping" is the honest word: the preemption CANCELS the run (its
        // report and, for an isolated writer, its unapplied worktree are kept),
        // it does not pause it.
        // A step-0 pre-flight relaunch (`preservingTurnIdentity`) is still the
        // operator's fresh send: it must keep the fresh-send preemption rights
        // and viewed-image seeding while `isContinuation` below stays true so
        // it keeps the run's turn identity and pinned mode.
        let isFreshOperatorSend = agentStep == 0 && !isInThinkingContinuation
        // Computed here rather than beside `turnMode` below because the turn
        // identity just below needs it, and the two MUST agree: this is the
        // same predicate the mint block used when it sat with `turnMode`.
        // A pre-flight relaunch (`preservingTurnIdentity`) IS the same run even
        // on step 0: it keeps `agentTurnId` (so `localPreflightCounts` is not
        // orphaned into a fresh budget) and `TurnIdentity.mode` (so step 1
        // keeps the turn's pinned mode rather than live `session.agentMode`).
        let isContinuation = Self.isTurnContinuation(
            agentStep: agentStep,
            isInThinkingContinuation: isInThinkingContinuation,
            preservingTurnIdentity: preservingTurnIdentity
        )
        // The TURN identity subagent-run cancellation is scoped to: minted on a
        // fresh send, carried by every continuation of that send. A Stop then
        // reaches only the runs THIS operator turn spawned — a background run
        // an earlier turn left working survives it, with its unapplied
        // worktree (the only full copy of its work) intact.
        //
        // Minted HERE, above BOTH queued-send branches, because each of them
        // publishes the generating state that makes Stop read this identity.
        // Minted at the launch instead, a Stop on a queued FRESH send read the
        // identity the PREVIOUS turn left behind (`activeAgentTurnId` outlives
        // a finished turn on purpose, so that turn's continuations can carry
        // it) and cancelled that turn's background runs, destroying background
        // work for a send that never launched. A fresh send therefore replaces
        // the stale identity before anything can read it, and the identity it
        // mints has spawned nothing, so a Stop during the wait reaches no run.
        //
        // Keyed by conversation, so this replaces only THIS chat's identity: an
        // earlier turn in another chat keeps its own, which is what keeps a
        // concurrent `spawn_subagent` parented to the right transcript once
        // slice 4 lets two turns run.
        // One flag drives both the engine's mid-stream tool-freeze/parse ranges
        // and the UI's agent-orchestration phase (historical semantics: the
        // session's toggle, defaulting to the global setting).
        //
        // Resolved HERE rather than beside the prompt, because the queued-send
        // branches below record a turn and the record has to say whether that
        // turn claims the process-global agent surface: a parked send that
        // claimed nothing would let a second agent turn start during the wait,
        // and the first step of this one would then reset that turn's guard
        // counters. A forced-synthesis step is NOT an agent turn — it is the
        // final-answer pass with tools withheld — so it claims nothing either.
        let agentToolsEnabled = sessions.first(where: { $0.id == turnSessionId })?.isAgentToolsEnabled ?? defaultAgentToolsEnabled
        let runAgentTools = agentToolsEnabled && !forceSynthesis
        // The turn's agent surface, resolved ONCE here and carried by value for
        // the rest of the turn.
        //
        // Declared this early because the QUEUED-SEND branches below need it:
        // a park records the mode from the moment it waits, so the mode has to
        // be known before the wait rather than only at the launch.
        //
        // Step 0 resolves it from the conversation; a continuation reuses the
        // value the turn started with, because the conversation can be deleted
        // (retention, a manual delete) while the turn is still running, and
        // re-deriving from a missing session would silently resume the coder.
        let turnMode: AgentMode = isContinuation
            ? (turns.mode(turnSessionId) ?? (sessions.first(where: { $0.id == turnSessionId })?.agentMode ?? .code))
            : (sessions.first(where: { $0.id == turnSessionId })?.agentMode ?? .code)
        let agentTurnId = turns.continueIdentity(
            sessionId: turnSessionId,
            isContinuation: isContinuation
        )
        // What this turn samples with, resolved ONCE and carried by value for
        // the rest of the run.
        //
        // Declared here, beside `turnMode` and for the same reason: the QUEUED
        // branches below park the send, and the profile it resolved before the
        // wait is the one it must run with afterwards. Resolving at the launch
        // instead would read the window's `@State` a second time, after a
        // selection may have moved it.
        //
        // The RECORD wins whenever one stands, and that covers three cases with
        // one rule rather than three:
        //
        //  * a CONTINUATION — every step re-enters this function, so reading
        //    `temperature`/`systemPrompt` here meant step 1 re-encoded with
        //    whatever profile a chat selected between the two steps had
        //    written. This is the defect;
        //  * a send RELAUNCHING after its own park (a preemption retry or the
        //    engine slot) — it is not a continuation (`agentStep` is still 0),
        //    so gating on `isContinuation` would re-read the window after the
        //    wait, which is the same defect one step earlier;
        //  * a FRESH send, which has no record — the send gate refuses a send
        //    whose conversation already holds one, so a record standing here is
        //    always this send's own. The window's values are the right answer
        //    for it, because resolving them is what a fresh send does.
        let turnSampling = turns.sampling(for: turnSessionId)
            ?? TurnSamplingSnapshot(
                temperature: temperature,
                topP: topP,
                minP: minP,
                topK: topK,
                repetitionPenalty: repetitionPenalty,
                presencePenalty: presencePenalty,
                maxNewTokens: maxNewTokens,
                systemPrompt: systemPrompt
            )
        if !preemptionRetry, isFreshOperatorSend, CompletionEngine.shared.hasActiveBackgroundTurn {
            showStatus("⏸ Stopping a background subagent so this turn can run…")
            // The send is ACCEPTED (this branch returns true) but nothing is
            // generating yet, so without publishing the generating state the
            // composer draws a plain Send button for the whole drain — seconds
            // to tens of seconds on a large prefill — and the only control that
            // can cancel the relaunch below is not drawn. This is the same
            // parked record the slot wait further down makes; Stop then cancels
            // exactly this task (`cancelDeferredRelaunches`), and a relaunch
            // that is refused drops the record itself.
            let parkToken = turns.park(
                sessionId: turnSessionId,
                kind: .localWeights,
                runsAgentLoop: runAgentTools,
                // The profile resolved above, so the relaunch does not read the
                // window's `@State` again after a selection may have moved it.
                sampling: turnSampling
            )
            // Tracked so Stop can cancel it: the operator pressed Stop while
            // the send sat queued behind the preemption, and without this the
            // task relaunched the stopped turn as soon as the engine drained.
            let relaunchKey = UUID()
            deferredRelaunchSessions[relaunchKey] = turnSessionId
            // A send waiting for the engine is visible in the pane as
            // WAITING, not as working: `defer` clears it either way when this
            // task exits, and the launch itself republishes `.preparing` the
            // moment it really starts.
            publishSessionActivity(.queued, sessionId: turnSessionId)
            let relaunchTask = Task { @MainActor in
                // The queued record carries this task so Stop can reach the
                // wait itself: a `Task` body is not entered until it runs, so
                // registering below (synchronously, one line after creation)
                // still beats the first suspension inside.
                //
                // Whether the launch below actually started. Only an abandoned
                // relaunch has a stranded placeholder to clear: a launch that
                // succeeded set `isThinking` itself and its turn owns the
                // bubble, so clearing it here (content is still empty at this
                // point) killed the spinner of a turn that IS running, which
                // is exactly what the sibling slot-wait branch guards with its
                // own `launched`. A retry routed into that wait transfers
                // ownership to the inner task, which clears on its own early
                // exits.
                var launched = false
                defer {
                    self.deferredRelaunchTasks[relaunchKey] = nil
                    self.deferredRelaunchSessions[relaunchKey] = nil
                    // Drops the parked record, unless this send was relaunched
                    // out of it and a real turn now stands there. WHEN it owns
                    // the park it also clears the queued activity mark, and that
                    // ownership is the guard the mark needs: a preemption retry
                    // re-parks under a NEW token while this abandoned outer task
                    // is still unwinding, and a phase test alone would find the
                    // INNER wait's `.queued` and blank its clock. So the mark is
                    // cleared only through `endPark`, never beside it.
                    self.endPark(sessionId: turnSessionId, token: parkToken)
                    // Every early exit below (a Stop, a lost claim, a deleted
                    // conversation) leaves the placeholder this send appended
                    // exactly as it was: an empty bubble spinning forever,
                    // because the turn that would have cleared `isThinking`
                    // never ran. A launch that DID start owns the message.
                    if !launched {
                        self.clearThinkingPlaceholder(sessionId: turnSessionId, messageId: messageId)
                    }
                }
                // A Stop can land between the task being created and this
                // line. Cancellation does not abort a `Task` body on its own,
                // so without this check the preemption below would still
                // cancel runs — and discard their worktrees — for a send the
                // operator had already abandoned.
                guard !Task.isCancelled else { return }
                // Preemption is only honest while a BACKGROUND turn is what
                // holds the slot, and the check in the branch above is a
                // moment that this task hop can invalidate. Cancelling local
                // runs to make room for a holder that cannot be cancelled —
                // the API server's turn, a model load — destroys work and
                // still does not free the engine, so the send gives up with a
                // message instead.
                guard let backgroundTurn = CompletionEngine.shared.activeBackgroundTurnToken else {
                    self.showStatus(
                        "⏳ The engine is still busy with a turn this send cannot stop, so it was not sent. Try again once it finishes.",
                        sessionId: turnSessionId
                    )
                    return
                }
                await AgentScheduler.shared.preemptLocalRuns()
                // By TOKEN, not by priority: `preemptLocalRuns` above is an
                // `await`, and the run it just stopped can unwind into a slot
                // that a DIFFERENT background turn has already claimed. A
                // priority-scoped cancel at that point would stop the
                // successor instead of the turn this branch looked at.
                if !CompletionEngine.shared.cancelBackgroundTurn(token: backgroundTurn),
                   let current = CompletionEngine.shared.activeBackgroundTurnToken {
                    // The holder changed under the await. That new holder is
                    // still a background turn, which is the class a fresh send
                    // may preempt, so stop exactly IT and nothing else.
                    _ = CompletionEngine.shared.cancelBackgroundTurn(token: current)
                }
                // Bounded: cancellation is cooperative and a run's preparation
                // (the DeepSeek runtime, an image span) can take seconds, but a
                // wait that never returns leaves every composer locked behind a
                // notice about a subagent that is already gone.
                guard await CompletionEngine.shared.awaitIdle(boundedBy: 60) else {
                    self.showStatus(
                        "⏳ The engine did not come free in time, so this message was not sent. Try again once the current turn finishes.",
                        sessionId: turnSessionId
                    )
                    return
                }
                guard !Task.isCancelled else { return }
                if !self.sessions.contains(where: { $0.id == turnSessionId }) {
                    return
                }
                // The runs just cancelled release their claims as they unwind;
                // taking the claim HERE means the retry cannot lose to another
                // claimant the slot it paid for with their cancellation.
                let reclaimed = CompletionEngine.shared.reserveTurnSlot()
                // Losing the claim AFTER paying for it with a cancellation must
                // not lose the operator's send too. Passing `preemptionRetry:
                // false` when the claim is nil routes the retry into the normal
                // wait branch instead of letting it launch with no authority.
                launched = self.startAutoregressiveGeneration(
                    customPrompt: customPrompt,
                    promptTokens: promptTokens,
                    images: images,
                    carriedImageSpans: carriedImageSpans,
                    sessionId: turnSessionId,
                    messageId: messageId,
                    agentStep: agentStep,
                    isInThinkingContinuation: isInThinkingContinuation,
                    forceSynthesis: forceSynthesis,
                    preemptionRetry: reclaimed != nil,
                    slotCarry: reclaimed,
                    // The reports this send carries are marked delivered only
                    // when the retry actually launches. Returning `true` here
                    // used to let the caller mark them even if the retry was
                    // refused, dropping them permanently.
                    relayedReports: relayedReports,
                    skipContextPreflight: skipContextPreflight,
                    preflightContinuationSuffix: preflightContinuationSuffix,
                    preservingTurnIdentity: preservingTurnIdentity
                )
            }
            deferredRelaunchTasks[relaunchKey] = relaunchTask
            return true
        }

        // Derive model/thinking from the session this generation belongs to, not
        // the current selection, so an async send that resumed after a selection
        // change still formats with the conversation's own model.
        let generationSession = sessions.first(where: { $0.id == turnSessionId })
        // The turn's agent surface, resolved ONCE and carried by value for the
        // rest of the turn. `AgentHarness.activeMode` is process-global, so
        // reading it at each tool call meant a mode flip while the turn ran
        // could hand a plan turn a write tool. Every tool execution and every
        // tool-block refresh below takes `turnMode` instead.
        //
        // Step 0 resolves it from the conversation; a continuation reuses the
        // value the turn started with, because the conversation can be deleted
        // (retention, a manual delete) while the turn is still running, and
        // re-deriving from a missing session would silently resume the coder.
        turns.setMode(turnMode, for: turnSessionId)
        // The identity minted above (before the queued-send branches, so that a
        // Stop on a queued send cannot read the previous turn's) becomes the
        // harness's current turn now that this send has actually reached the
        // launch path -- but only for the turn that owns the shared surface.
        // `currentTurnId` is the tool dispatcher's last-resort fallback, and a
        // plain local send can be admitted beside a CLOUD agent turn: writing it
        // here would parent that turn's `spawn_subagent` to this conversation.
        //
        // This path also no longer writes `currentSessionId` at all (it used to,
        // beside this line): the two are one fallback with one writer now, and
        // every in-app `executeTool` call passes `sessionId`/`turnId`
        // explicitly, so a plain turn loses nothing by not stamping.
        if runAgentTools {
            AgentHarness.shared.currentTurnId = agentTurnId
            // Asserted BEFORE the slot claim below, deliberately. `setActiveMode`
            // skips its grammar re-sync while `CompletionEngine.isActive`, and the
            // claim is exactly that flag, so re-asserting after the claim meant the
            // heal this call exists for never ran. With the slot free it now does;
            // with a server turn holding it, the sync is still refused (that turn's
            // own mask is live) and the claim below fails, so nothing runs on the
            // stale registry.
            //
            // Guarded with the stamp because it is the same shared surface: a
            // plain turn moving the mode would arm or disarm plan mode's tools
            // under the agent turn that owns them.
            //
            // Published with the neighbour signal for the same reason as the
            // send gate's assertion: a continuation re-asserts the mode on every
            // step, and a cloud turn running in another chat never makes the
            // engine active, so without this the re-assertion rebuilt the
            // registry under it once per step.
            // Bound to this turn's set too: `setActiveMode` arms plan mode's
            // read core into the surface it sees AND rebuilds the registry from
            // it, so unbound a continuation's plan arming landed on the process
            // default while the turn advertised its own copy.
            //
            // A FRESH turn has no record yet — `turns.begin` mints the set at
            // the launch below — so `turns.toolSet(for:)` is nil there and the
            // binding fell back to the process default, which is the hazard the
            // send path's assertion had: the flip's arming landed on the
            // default instead of on the set the turn will advertise.
            // `sendToolSet` falls back to the set `begin` is about to mint.
            //
            // Keyed by `turnSessionId`, not the optional parameter: the two
            // differ whenever a caller omitted `sessionId:` and let the
            // selection name the turn, and reading the parameter there bound
            // nil — so the arming landed on the process default and the
            // neighbour question counted this turn as its own neighbour. The
            // header above is the rule; this is the one place it was not
            // followed.
            AgentHarness.$activeTurnToolSet.withValue(
                sendToolSet(for: turnSessionId, mode: turnMode, runsAgentLoop: runAgentTools)
            ) {
                AgentHarness.$anotherTurnIsGenerating.withValue(
                    anotherTurnIsGenerating(besides: turnSessionId)
                ) {
                    AgentHarness.shared.setActiveMode(turnMode)
                }
            }
        }

        // The single-flight slot is taken HERE, before the preparation below, not
        // left to the launch at the end. A server turn can claim the slot while
        // this turn is still rendering and tokenizing the prompt, and the launch
        // would then lose that race and report it as a refusal — the same turn
        // lost, one step earlier. Holding the claim makes the server's own claim
        // fail instead, which its queue already handles by going back to waiting.
        // Nil means somebody already holds the slot; the launch below then reports
        // it exactly the way it always has. See `EngineTurnSlot.swift` and
        // `Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #85".
        let turnSlotClaim: TurnSlotClaim?
        if let slotCarry {
            // A retry delivering a claim its wait already won. Re-reserving
            // would race whoever else wants the slot between the grant and the
            // re-entry.
            turnSlotClaim = slotCarry
        } else {
            turnSlotClaim = CompletionEngine.shared.reserveTurnSlot()
        }
        defer { turnSlotClaim?.release() }
        // A `tools_load` the engine could not apply while a previous turn was
        // live stays deferred. Only rebuild while the claim is actually OURS:
        // with no claim another generation (or a server turn's scoped mask) is
        // live, and replacing the shared registry mid-generation is exactly
        // what `syncGrammar`'s refusal exists to prevent. And only for the
        // turn that owns the shared surface, like every other write to it: a
        // plain local send can run beside a cloud agent turn, and its deferred
        // rebuild is the AGENT turn's to apply, not this one's.
        if runAgentTools, turnSlotClaim?.isHeld == true {
            // Bound to THIS turn's set: a continuation's `tools_load` lives in
            // the run's set, and the registry has to be derived from the surface
            // the prompt below will advertise. Unbound, this rebuilt from the
            // process default, so the tool the previous step loaded was in the
            // prompt and absent from the grammar mask.
            //
            // `turnSessionId` for the same reason as the mode assertion above:
            // the optional parameter is not the turn's identity.
            //
            // `mode: turnMode` for the same reason the set is passed: the
            // registry has to be derived from the surface THIS turn's prompt
            // will advertise, and `activeMode` is process-global — a plan send
            // in another chat can flip it while this turn waits for the slot.
            //
            // The set is `sendToolSet`'s for the same reason as the assertion
            // above: a fresh turn has no record yet, and the fallback is the
            // set `turns.begin` is about to mint.
            let turnSet = sendToolSet(
                for: turnSessionId,
                mode: turnMode,
                runsAgentLoop: runAgentTools
            )
            AgentHarness.$activeTurnToolSet.withValue(turnSet) {
                AgentHarness.shared.flushDeferredGrammarSyncForTurn(
                    toolSet: turnSet,
                    mode: turnMode
                )
            }
        }

        // A send that lost the claim must not fail the way a launch error does.
        // The holder is usually a run between two of its steps — the window
        // where the ledger is claimed but no background turn task exists, so
        // the preemption guard above cannot see it — but it can also be a
        // server turn or a model load. Waiting is the honest answer for BOTH a
        // continuation and a FRESH send: writing the refusal into the message
        // dropped the step silently, and a fresh send that got "engine not
        // ready" a moment after the operator pressed send was refused for
        // engine state nobody had described to them. Wait for the slot,
        // bounded; past the patience the operator's conversation outranks a
        // background run, so it is cancelled and the send retries.
        if turnSlotClaim == nil, slotCarry == nil, !preemptionRetry {
            showStatus(
                "⏳ Waiting for the engine so this turn can \(isFreshOperatorSend ? "run" : "continue")…",
                sessionId: turnSessionId
            )
            // The send was ACCEPTED (this branch returns true), but nothing is
            // generating yet, so the Stop button stayed invisible for the whole
            // wait: the operator could not abort their own queued send for up
            // to 120 s, and the preemption it eventually fires looked like an
            // unexplained model stop. Parking the send makes Stop visible — it
            // cancels exactly the deferred relaunch below
            // (`cancelDeferredRelaunches`), and the fresh turn identity minted
            // above scopes its subagent cancellation to a turn that has spawned
            // nothing yet. A refused relaunch below drops the parked record
            // itself, and Stop clears it on the way in.
            // Both queued branches park a send that will use the ENGINE: they
            // wait for the single-flight slot, so the record must claim it or a
            // model swap would not cancel the wait (which is the behaviour the
            // old whole-window flag gave every queued send).
            let parkToken = turns.park(
                sessionId: turnSessionId,
                kind: .localWeights,
                runsAgentLoop: runAgentTools,
                // The profile resolved above, so the relaunch does not read the
                // window's `@State` again after a selection may have moved it.
                sampling: turnSampling
            )
            // Tracked so Stop can cancel it — see the preemption branch above.
            let relaunchKey = UUID()
            deferredRelaunchSessions[relaunchKey] = turnSessionId
            // A send waiting for the engine is visible in the pane as
            // WAITING, not as working: `defer` clears it either way when this
            // task exits, and the launch itself republishes `.preparing` the
            // moment it really starts.
            publishSessionActivity(.queued, sessionId: turnSessionId)
            let relaunchTask = Task { @MainActor in
                // Whether the launch below actually started. Only an abandoned
                // relaunch has a stranded placeholder to clear: a launch that
                // succeeded set `isThinking` itself and its turn owns the
                // bubble, so clearing it here (content is still empty at this
                // point) would kill the spinner of a turn that is running.
                var launched = false
                defer {
                    self.deferredRelaunchTasks[relaunchKey] = nil
                    self.deferredRelaunchSessions[relaunchKey] = nil
                    // Drops the parked record, unless this send was relaunched
                    // out of it and a real turn now stands there. WHEN it owns
                    // the park it also clears the queued activity mark, and that
                    // ownership is the guard the mark needs: a preemption retry
                    // re-parks under a NEW token while this abandoned outer task
                    // is still unwinding, and a phase test alone would find the
                    // INNER wait's `.queued` and blank its clock. So the mark is
                    // cleared only through `endPark`, never beside it.
                    self.endPark(sessionId: turnSessionId, token: parkToken)
                    // See the preemption branch: an early exit here strands an
                    // empty spinning bubble, because no turn ever runs to clear
                    // its `isThinking`.
                    if !launched {
                        self.clearThinkingPlaceholder(sessionId: turnSessionId, messageId: messageId)
                    }
                }
                var held: TurnSlotClaim?
                let deadline = Date().addingTimeInterval(Self.queuedSlotWaitSeconds)
                while held == nil, Date() < deadline {
                    // A Stop cancels exactly this task, and a cancelled
                    // `Task.sleep` throws immediately. `try?` then swallowed
                    // it, so the loop ran at full speed on the main actor,
                    // taking the slot ledger's lock, until the holder drained
                    // or the deadline expired. Bail before sleeping again.
                    if Task.isCancelled {
                        held?.release()
                        return
                    }
                    held = CompletionEngine.shared.reserveTurnSlot()
                    if held == nil {
                        try? await Task.sleep(nanoseconds: 100_000_000)
                    }
                }
                guard !Task.isCancelled else {
                    // A claim won in a task the operator has stopped must go
                    // back, or it wedges the engine for everyone.
                    held?.release()
                    return
                }
                if !self.sessions.contains(where: { $0.id == turnSessionId }) {
                    held?.release()
                    return
                }
                if let held {
                    launched = self.startAutoregressiveGeneration(
                        customPrompt: customPrompt,
                        promptTokens: promptTokens,
                        images: images,
                        carriedImageSpans: carriedImageSpans,
                        sessionId: turnSessionId,
                        messageId: messageId,
                        agentStep: agentStep,
                        isInThinkingContinuation: isInThinkingContinuation,
                        forceSynthesis: forceSynthesis,
                        slotCarry: held,
                        relayedReports: relayedReports,
                        skipContextPreflight: skipContextPreflight,
                        preflightContinuationSuffix: preflightContinuationSuffix,
                        preservingTurnIdentity: preservingTurnIdentity
                    )
                } else {
                    // A CONTINUATION never preempts. The run holding the slot
                    // is usually the child this very turn spawned and is
                    // waiting on, so "stop the background subagent" here kills
                    // the work the step exists to collect — the same reason the
                    // immediate preemption above is fresh-sends-only. The step
                    // ends with the reason instead, and the reports it was
                    // carrying stay undelivered so a later send relays them.
                    guard isFreshOperatorSend else {
                        self.showStatus(
                            "⏳ This agent step waited \(Int(Self.queuedSlotWaitSeconds))s for the engine and gave up. The run's work so far is kept; send a message to continue.",
                            sessionId: turnSessionId
                        )
                        return
                    }
                    // Same notice the immediate preemption shows: the runs about
                    // to be stopped belong to a background agent, and a kill
                    // with no explanation reads as a crash.
                    // As in the branch above: a task cancelled before it began
                    // executing must not destroy another conversation's work.
                    guard !Task.isCancelled else { return }
                    // The predicate is re-read here for the reason the
                    // immediate branch documents: the holder can change while
                    // this task waits, and only a background turn may be
                    // cancelled from here. The TOKEN is captured now and spent
                    // after the await, so a successor cannot be stopped in the
                    // place of the turn this branch looked at.
                    guard let backgroundTurn = CompletionEngine.shared.activeBackgroundTurnToken else {
                        self.showStatus(
                            "⏳ The engine is still busy with a turn this send cannot stop, so it was not sent. Try again once it finishes.",
                            sessionId: turnSessionId
                        )
                        return
                    }
                    self.showStatus("⏸ Stopping a background subagent so this turn can run…")
                    await AgentScheduler.shared.preemptLocalRuns()
                    if !CompletionEngine.shared.cancelBackgroundTurn(token: backgroundTurn),
                       let current = CompletionEngine.shared.activeBackgroundTurnToken {
                        _ = CompletionEngine.shared.cancelBackgroundTurn(token: current)
                    }
                    guard await CompletionEngine.shared.awaitIdle(boundedBy: 60) else {
                        self.showStatus(
                            "⏳ The engine did not come free in time, so this message was not sent. Try again once the current turn finishes.",
                            sessionId: turnSessionId
                        )
                        return
                    }
                    guard !Task.isCancelled else { return }
                    if !self.sessions.contains(where: { $0.id == turnSessionId }) {
                        return
                    }
                    // Reclaimed here, not inside the retry, so the retry
                    // cannot lose the slot the preemption paid for — the run
                    // just cancelled is permanently gone; its slot must not
                    // be lost to a race on top of that.
                    let reclaimed = CompletionEngine.shared.reserveTurnSlot()
                    // Same rule as the immediate preemption above: a nil
                    // claim re-enters the wait instead of launching unauthorised.
                    launched = self.startAutoregressiveGeneration(
                        customPrompt: customPrompt,
                        promptTokens: promptTokens,
                        images: images,
                        carriedImageSpans: carriedImageSpans,
                        sessionId: turnSessionId,
                        messageId: messageId,
                        agentStep: agentStep,
                        isInThinkingContinuation: isInThinkingContinuation,
                        forceSynthesis: forceSynthesis,
                        preemptionRetry: reclaimed != nil,
                        slotCarry: reclaimed,
                        relayedReports: relayedReports,
                        skipContextPreflight: skipContextPreflight,
                        preflightContinuationSuffix: preflightContinuationSuffix,
                        preservingTurnIdentity: preservingTurnIdentity
                    )
                }
            }
            deferredRelaunchTasks[relaunchKey] = relaunchTask
            return true
        }

        let generationDate: Date
        if let sess = sessions.first(where: { $0.id == turnSessionId }) {
            generationDate = sess.createdAt
        } else {
            generationDate = Date()
        }

        let generationModelName = modelDisplayName(for: generationSession)
        let cleanSystem = ModelConfig.buildEffectiveSystemPrompt(
            // The TURN's prompt, not the window's: a cloud chat selected between
            // two steps used to rewrite this and re-encode the continuation
            // against a system block the run never started with.
            userPrompt: turnSampling.systemPrompt,
            config: modelConfig,
            summary: summary,
            modelName: generationModelName,
            modelPath: activeLoadedModelPath,
            currentDate: generationDate
        ).trimmingCharacters(in: .whitespacesAndNewlines)

        let modelSupportsThinking = supportsThinking(for: generationSession)
        let thinkingEnabled = isThinkingEnabled(for: generationSession) && modelSupportsThinking
        // Agent follow-up turns rebuild the system block here; they must carry
        // the same effort line as the first turn, or X2.6 renders two prompts.
        let thinkingEffortLevel = (thinkingEnabled && supportsThinkingLevels(for: generationSession))
            ? thinkingEffort(for: generationSession)
            : nil

        let formattedPrompt = ChatPromptFormatter.formatPrompt(
            prompt: prompt,
            cleanSystem: cleanSystem,
            thinkingEnabled: thinkingEnabled,
            modelSupportsThinking: modelSupportsThinking,
            modelConfig: modelConfig,
            thinkingEffort: thinkingEffortLevel,
            promptDialect: CompletionEngine.shared.promptDialect,
            nemoChonkEffortLevel: nemoChonkEffortLevel(for: generationSession)
        )

        // Expose the exact prompt text to the harness: the path-repair hint uses it
        // to echo back the absolute path the user named when a tool call used a bare
        // relative filename that does not exist under the working directory.
        AgentHarness.shared.lastPromptText = formattedPrompt

        let promptTokenIds: [UInt32]
        do {
            if let spliced = promptTokens, !spliced.isEmpty {
                // Agent continuations arrive as raw tokens spliced from the
                // previous turn's actual prompt+generated ids, so the pinned
                // prefix matches exactly even when generation was cut mid-tag.
                promptTokenIds = spliced
                print("🧩 [SPLICE] prompt assembled from \(spliced.count) raw tokens — skipping re-encode")
            } else {
                promptTokenIds = try tokenizer.encode(text: formattedPrompt)
            }
        } catch {
            let err = "❌ Tokenizer failed to encode prompt: \(error.localizedDescription)"
            endTurn(turnSessionId)
            showStatus(err, kind: .warning)
            return false
        }

        guard !promptTokenIds.isEmpty else {
            let err = "⚠️ Prompt tokenization produced 0 tokens."
            endTurn(turnSessionId)
            showStatus(err, kind: .warning)
            return false
        }

        // The LOCAL pre-flight: compacts BEFORE launch only when the prompt
        // itself leaves fewer positions than this family's minimum prompt
        // slack (`ServerController.minimumPromptSlack`: 64 on generic, 1 on
        // NemoChonk / Inkling 2, 2 on DeepSeek V4.1) in the context the
        // engine will provision/refuse against. Local engines clamp
        // `max_tokens` rather than refusing on `prompt + max_tokens`, so the
        // reply budget is clamped below (`effectiveReplyTokens`) and never
        // used as a compaction trigger or a reason to skip pre-flight.
        //
        // The allowance is keyed by `agentTurnId` (the operator turn's identity
        // from `turns.continueIdentity`, shared by every step of one run and
        // replaced on every fresh send), never by session UUID alone: a failed
        // or stopped run's count cannot disable pre-flight for later sends.
        // A prompt that was RE-ENCODED (`promptTokens == nil`) holds one bare
        // placeholder per image again, so `request.imageSpans` below is empty
        // and `launchTurn` expands every image; a spliced prompt keeps its
        // carried spans. Price the prompt with the EXACT helper `launchTurn`
        // prices with (`LocalPromptImagePricing`), so `shouldCompact` and
        // `effectiveReplyTokens` see the expanded position count rather than
        // `promptTokenIds.count` before expansion.
        let effectiveCarriedSpans = (promptTokens?.isEmpty == false) ? carriedImageSpans : []
        let hasTurnImages = !images.isEmpty || !effectiveCarriedSpans.isEmpty
        let pricedPromptTokenCount: Int
        if let engineConfig = CompletionEngine.shared.promptModelConfig {
            let nemoImageTokenID = engineConfig.isNemoChonkModel
                ? CompletionEngine.nemoImageMarker(
                    modelPath: CompletionEngine.shared.loadedModelPath,
                    tokenizer: tokenizer
                ) : nil
            if let priced = try? LocalPromptImagePricing.pricedPromptTokens(
                modelConfig: engineConfig,
                modelPath: CompletionEngine.shared.loadedModelPath,
                promptTokenIds: promptTokenIds,
                images: images,
                carriedImageSpans: effectiveCarriedSpans,
                nemoImageTokenID: nemoImageTokenID
            ) {
                pricedPromptTokenCount = priced
            } else {
                // Pricing failed (e.g. placeholder/image mismatch `launchTurn`
                // will refuse by name, or no images on a non-vision family).
                pricedPromptTokenCount = promptTokenIds.count
            }
        } else {
            pricedPromptTokenCount = promptTokenIds.count
        }
        // Uncached read (`useCache: false`): pre-flight runs once per send and
        // must compare against the exact window `launchTurn` will provision
        // with live `residentExpertBytesTotal`, not a 256 MiB-bucketed cache.
        let localWindow = LocalContextPolicy.effectiveWindow(
            provisioned: CompletionEngine.shared.provisionedContextLength(
                includesVision: hasTurnImages, useCache: false
            )
        )
        let localSlack = ServerController.minimumPromptSlack(
            config: CompletionEngine.shared.promptModelConfig
        )
        let localReservesLast = ServerController.reservesLastCachePosition(
            config: CompletionEngine.shared.promptModelConfig
        )
        if !skipContextPreflight,
           let window = localWindow,
           LocalContextPolicy.shouldCompact(
               promptTokens: pricedPromptTokenCount,
               window: window,
               reservedTokens: turnSampling.maxNewTokens,
               minimumPromptSlack: localSlack
           ),
           (localPreflightCounts[agentTurnId] ?? 0) < LocalContextPolicy.maximumPreflightsPerRun {
            if handleLocalContextPreflight(
                sessionId: turnSessionId,
                agentTurnId: agentTurnId,
                promptTokens: pricedPromptTokenCount,
                window: window,
                messageId: messageId,
                agentStep: agentStep,
                isInThinkingContinuation: isInThinkingContinuation,
                forceSynthesis: forceSynthesis,
                relayedReports: relayedReports,
                continuationSuffix: preflightContinuationSuffix,
                slotCarry: turnSlotClaim,
                turnMode: turnMode,
                runAgentTools: runAgentTools,
                turnSampling: turnSampling,
                sessionModelName: generationModelName,
                modelSupportsThinking: modelSupportsThinking,
                thinkingEnabled: thinkingEnabled,
                thinkingEffortLevel: thinkingEffortLevel
            ) {
                localPreflightCounts[agentTurnId, default: 0] += 1
                return true
            }
        }

        // Clamp the reply budget to what fits beside this prompt, matching
        // what every local engine's own preflight does (`NemoChonkPreflight`,
        // `Inkling2Preflight`, `turnFit`). An oversized `max_tokens` setting
        // therefore never disables pre-flight and never rides into the request
        // unclamped.
        let effectiveMaxNewTokens = LocalContextPolicy.effectiveReplyTokens(
            requested: turnSampling.maxNewTokens,
            promptTokens: pricedPromptTokenCount,
            window: localWindow,
            minimumPromptSlack: localSlack,
            reservesLastPosition: localReservesLast
        )

        let request = CompletionTurnRequest(
            promptTokenIds: promptTokenIds,
            formattedPrompt: formattedPrompt,
            sessionId: turnSessionId,
            // The TURN's settings, for the same reason as the prompt above:
            // these are the values the run was admitted with, and the window's
            // are shared with every other conversation's profile.
            sampling: TurnSampling(
                temperature: turnSampling.temperature,
                topP: turnSampling.topP,
                minP: turnSampling.minP,
                topK: turnSampling.topK,
                repetitionPenalty: turnSampling.repetitionPenalty,
                presencePenalty: turnSampling.presencePenalty,
                maxTokens: effectiveMaxNewTokens
            ),
            memory: TurnMemorySettings(
                executionMode: memoryExecutionMode,
                budgetMode: memoryBudgetMode,
                kvPrecision: kvCachePrecision
            ),
            agentToolsEnabled: agentToolsEnabled,
            thinkingEnabled: thinkingEnabled,
            agentStep: agentStep,
            forceSynthesis: forceSynthesis,
            isSplicedContinuation: (promptTokens?.isEmpty == false),
            asOfDate: generationDate,
            images: images,
            // Only a spliced continuation reuses ids that already carry an expanded
            // span. A prompt that had to be RE-ENCODED (the tool section changed, a
            // synthesis directive was appended) starts from one marker per image
            // again, so a span carried from the old layout would describe positions
            // the new prompt does not have.
            imageSpans: effectiveCarriedSpans
        )

        let launch: CompletionLaunch
        do {
            launch = try CompletionEngine.shared.launchTurn(request, claim: turnSlotClaim)
        } catch {
            let err = (error as? CompletionLaunchError)?.errorDescription ?? "❌ Failed to launch generation: \(error.localizedDescription)"
            endTurn(turnSessionId)
            if let mId = messageId,
               let sIdx = sessions.firstIndex(where: { $0.id == turnSessionId }),
               let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == mId }) {
                sessions[sIdx].messages[mIdx].content = err
                sessions[sIdx].messages[mIdx].isThinking = false
            }
            showStatus(err, kind: .warning)
            return false
        }

        // The turn that carries a relayed subagent report has actually started.
        // Marking earlier (before the launch, or before a deferred retry that
        // could still be refused) is what used to lose reports permanently.
        // Only mark reports the prompt that ACTUALLY launched provably carries
        // (a pre-flight rebuild or a budget trim may have left some out).
        let deliveredReports = LocalPromptContinuation.deliveredReports(
            relayedReports, in: formattedPrompt
        )
        recordLocalTurnRelayReports(deliveredReports, for: agentTurnId)
        markSubagentSummariesRelayed(deliveredReports, sessionId: turnSessionId)

        // In-app turn log: one request-log row per chat/agent turn (source
        // chatUI; bodies follow the Store Request Content toggle, the rendered
        // prompt included). Begun after a successful launch so launch failures
        // stay unlogged (the chat surface owns those errors).
        let turnLog = ServerRequestLog.chatTurnLog(
            model: generationModelName,
            inputTokens: promptTokenIds.count,
            isAgentTurn: runAgentTools || agentStep > 0 || forceSynthesis,
            prompt: formattedPrompt
        )

        // Session token odometer seeding: resolved from turn-start state (it is
        // deterministic — the seeded base is this turn's prompt, the
        // conversation's context size) so a failed or cancelled prefill never
        // writes a phantom base.
        var cumulativeStepBase: Int = 0
        var cumulativeStepTracked = false
        if sessions.firstIndex(where: { $0.id == turnSessionId }) != nil {
            cumulativeStepBase = ChatSession.contextTokenBase(
                promptTokenCount: promptTokenIds.count
            )
            cumulativeStepTracked = true
        }

        // The turn is live from here, and this is the write that says so.
        //
        // Ordered deliberately: the record first, then the engine turn id into
        // it, then the pane. `launchTurn` has already started the turn, so the
        // operator can press Stop the moment the row appears — and Stop reads
        // the id from this record. Publishing the row before the id was in
        // place left a window in which Stop cancelled nothing while the engine
        // ran on. `cancelTurn(id:)` refuses an id that no longer matches the
        // engine's current turn, so a stale handle stays inert.
        //
        // A continuation re-asserts the record its own step already has; a
        // fresh launch replaces whatever was standing, which can only be this
        // send's own parked record. Keyed by the `sessionId` resolved at the
        // top of this call — the same value every ownership check below uses.
        // The engine's turn: `.localWeights`, and the agent answer is the one
        // this launch resolved for `runAgentTools` — a forced-synthesis step is
        // not an agent turn even when the conversation asked for tools, because
        // it is the final-answer pass with them withheld.
        let myGenerationId = turns.begin(
            sessionId: turnSessionId,
            isContinuation: isContinuation,
            kind: .localWeights,
            runsAgentLoop: runAgentTools,
            // The turn's mode, for `makeToolSet`: a plan turn's set is armed
            // with its read core there. A forced-synthesis step runs no agent
            // loop and so gets no set, which is what `runAgentTools` decides.
            agentMode: turnMode,
            // Recorded so this turn's NEXT step re-encodes with the settings it
            // started with rather than whatever the window holds by then.
            sampling: turnSampling
        )
        turns.setEngineTurnId(launch.handle.generationId, for: turnSessionId)
        if isFreshOperatorSend, let sIdx = sessions.firstIndex(where: { $0.id == turnSessionId }) {
            let prior = Self.previouslyViewedImageDigests(in: sessions[sIdx].messages)
            if !prior.isEmpty {
                turns.seedViewedImageDigests(prior, for: turnSessionId, generationId: myGenerationId)
            }
        }
        // The row goes live here, not at the first token: rendering and
        // tokenizing a long history is seconds a user waits through, and a
        // pane that stayed dark for it would read as a send that did not
        // register.
        publishSessionActivity(.preparing, sessionId: turnSessionId)
        turns.setTelemetry(TurnTelemetry(), for: turnSessionId)
        showStatus(thinkingEnabled ? "🧠 Reasoning..." : "⚡ Initializing Autoregressive Generation...")

        var priorThinking: String? = nil
        var priorContent: String? = nil
        if let mId = messageId {
            if let sIdx = sessions.firstIndex(where: { $0.id == turnSessionId }),
               let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == mId }) {
                priorThinking = sessions[sIdx].messages[mIdx].thinkingContent
                priorContent = sessions[sIdx].messages[mIdx].content
                sessions[sIdx].messages[mIdx].isThinking = thinkingEnabled
            }
        }

        // Resolved HERE, on the main actor, and captured by value: the tool
        // loop below runs inside the detached task, where reading the window's
        // `sessions` is a main-actor violation. Resolving once also means a
        // mid-turn edit cannot move the directory under a running step — the
        // composer pill is disabled for the same reason.
        let turnWorkingDirectory = resolvedWorkingDirectoryURL(for: turnSessionId)
        let turnModelConfig = modelConfig
        let turnLoadedModelPath = activeLoadedModelPath
        let isNemoChonkTurn = turnModelConfig?.isNemoChonkModel == true
        // Resolved on the main actor and captured by value, like the model
        // config: `localToolOutputContextWindow` reads `sessions` (@State) and
        // the tool loop below runs inside the detached task.
        let turnLocalContextWindow = localToolOutputContextWindow(for: turnSessionId)
        let turnToolOutputTokenBudget = effectiveToolOutputTokenBudget(
            contextWindow: turnLocalContextWindow
        )

        let generationTask = Task.detached(priority: .userInitiated) {
            var finishedResult: TurnResult? = nil
            // Last streamed frame's facts: what a failed or cancelled turn
            // still owes its log row. Frames are consumed in this detached
            // loop, so the accumulators stay local rather than hopping to the
            // MainActor.
            var streamedThinking = ""
            var streamedResponse = ""
            var streamedTokens = 0
            for await event in launch.stream {
                switch event {
                case .started:
                    break
                case .priming:
                    await MainActor.run {
                        self.showStatus("⚡ Priming resident weights into RAM...")
                    }
                case let .prefillProgress(status, speed, rssGB):
                    await MainActor.run {
                        if let speedValue = speed {
                            // A prefill reports a rate before any token exists:
                            // publish the speed, leave the count where the turn
                            // left it rather than claiming zero tokens streamed.
                            var counters = self.turns.telemetry(for: turnSessionId)
                            counters.tokensPerSecond = speedValue
                            self.turns.setTelemetry(counters, for: turnSessionId)
                        }
                        // Ingesting a prompt reports at ~10 Hz, and the status it
                        // carries is already on the transcript row and in the
                        // header pill. Repeating it here re-minted the notice's
                        // identity every tick, so the pill re-faded and VoiceOver
                        // read the same sentence out ten times a second.
                        if let rssValue = rssGB { self.currentRssGB = rssValue }
                        if let mId = messageId,
                           let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }),
                           let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == mId }) {
                            self.sessions[sIdx].messages[mIdx].prefillStatus = status
                        }
                    }
                case let .frame(frame):
                    turnLog.noteFirstToken()
                    streamedThinking = frame.thinkingText
                    streamedResponse = frame.responseText
                    streamedTokens = frame.tokensGenerated
                    await MainActor.run {
                        // A no-op after the first frame (the registry compares
                        // before publishing), so this does not write the
                        // sidebar's dictionary per token. The conversation is
                        // this turn's own — a step re-entered after the chat
                        // itself was deleted into a RE-CREATED conversation
                        // still marks the one it resolved at step 0, never
                        // whatever is selected while it streams.
                        self.activityRegistry.setPhase(.streaming, for: turnSessionId)
                        // Per-frame, already inside the 60 fps throttle above,
                        // and `setTelemetry` compares before publishing: a frame
                        // that moves no figure writes nothing. The JetSpec
                        // figures ride the same value because they feed the same
                        // header pill and belong to the same conversation.
                        self.turns.setTelemetry(
                            TurnTelemetry(
                                tokensPerSecond: frame.tokensPerSecond,
                                totalTokens: frame.tokensGenerated,
                                jetSpecMeanTau: frame.jetSpecMeanTau,
                                jetSpecDraftAccepted: frame.jetSpecDraftAccepted
                            ),
                            for: turnSessionId
                        )
                        let jetSpecBadge = frame.jetSpecActive ? " | 🚀 JetSpec τ=\(String(format: "%.1f", frame.jetSpecMeanTau))" : ""
                        self.currentRssGB = frame.residentMemoryGB
                        self.residentExpertCount = frame.residentExpertCount
                        self.totalExpertCount = frame.totalExpertCount
                        self.cacheHitRate = frame.cacheHitRatePercent
                        self.prefetchEfficiency = frame.prefetchEfficiencyPercent
                        self.lastPagingLatencyMs = frame.pagingLatencyMs

                        if let mId = messageId {
                            if let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }),
                               let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == mId }) {
                                let combinedThinking: String?
                                if let prior = priorThinking, !prior.isEmpty {
                                    if !frame.thinkingText.isEmpty {
                                        combinedThinking = prior + "\n\n---\n\n" + frame.thinkingText
                                    } else {
                                        combinedThinking = prior
                                    }
                                } else {
                                    combinedThinking = frame.thinkingText.isEmpty ? nil : frame.thinkingText
                                }

                                let combinedContent: String
                                if let prior = priorContent, !prior.isEmpty {
                                    if !frame.responseText.isEmpty {
                                        combinedContent = prior + "\n\n" + frame.responseText
                                    } else {
                                        combinedContent = prior
                                    }
                                } else {
                                    combinedContent = frame.responseText
                                }

                                self.sessions[sIdx].messages[mIdx].thinkingContent = combinedThinking
                                self.sessions[sIdx].messages[mIdx].content = combinedContent
                                if isNemoChonkTurn, !frame.rawText.isEmpty {
                                    self.sessions[sIdx].messages[mIdx].rawGeneration = frame.rawText
                                }
                                // Keep activity fresh while a turn streams: the
                                // message timestamp is otherwise frozen at
                                // placeholder creation, so a long response would
                                // look stale to retention as soon as it finishes.
                                self.sessions[sIdx].messages[mIdx].timestamp = Date()
                                // No frame can exist before prefill produced a token,
                                // so the pill retires here even if the backend's own
                                // clear never arrived — the same belt the Apple
                                // Foundation path wears on its first visible text.
                                self.sessions[sIdx].messages[mIdx].prefillStatus = nil
                                self.sessions[sIdx].messages[mIdx].isThinking = frame.isActivelyThinking
                                self.sessions[sIdx].messages[mIdx].tokenCount = frame.tokensGenerated
                                self.sessions[sIdx].messages[mIdx].tokensPerSec = frame.tokensPerSecond
                                self.sessions[sIdx].messages[mIdx].timeToFirstTokenSeconds = frame.timeToFirstTokenSeconds
                                self.sessions[sIdx].messages[mIdx].thinkingTimeSeconds = frame.thinkingDurationSeconds
                                self.sessions[sIdx].messages[mIdx].jetSpecTau = (frame.jetSpecActive && frame.jetSpecDraftProposed > 0) ? frame.jetSpecMeanTau : nil
                                self.sessions[sIdx].messages[mIdx].jetSpecDraftAccepted = (frame.jetSpecActive && frame.jetSpecDraftAccepted > 0) ? frame.jetSpecDraftAccepted : nil
                                if cumulativeStepTracked {
                                    self.sessions[sIdx].cumulativeTokenCount = cumulativeStepBase + frame.tokensGenerated
                                }
                            }
                        }
                    }
                case let .failedTurn(failure):
                    turnLog.recordChatTurn(
                        status: failure.cancelled ? 200 : (failure.kind == .promptTooLong ? 400 : 500),
                        errorMessage: failure.message,
                        outputTokens: failure.tokensGenerated,
                        finishReason: nil,
                        thinking: streamedThinking,
                        response: streamedResponse,
                        toolCalls: []
                    )
                    if failure.cancelled {
                        // Cancellation: exact odometer tail only — the Stop /
                        // interrupt path already owns the flags and status line,
                        // and a replacement generation may be starting.
                        if cumulativeStepTracked {
                            await MainActor.run {
                                if let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }) {
                                    self.sessions[sIdx].cumulativeTokenCount = cumulativeStepBase + failure.tokensGenerated
                                }
                            }
                        }
                        return
                    }
                    switch failure.kind {
                    case .cancelled:
                        return
                    case .promptTooLong, .prefillFailed:
                        await MainActor.run {
                            guard self.ownsTurn(sessionId: turnSessionId, generationId: myGenerationId) else { return }
                            self.endTurn(turnSessionId)
                            self.showStatus(failure.message, sessionId: turnSessionId)
                            if let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }) {
                                Self.applyRunnerFailureToPlaceholder(
                                    failure,
                                    messageId: messageId,
                                    in: &self.sessions[sIdx].messages
                                )
                            }
                        }
                    case .forwardPassFailed:
                        await MainActor.run {
                            // Guarded like its siblings: `endTurn` removes the
                            // record, so an unguarded end from a superseded task
                            // would blank the successor's record and reopen the
                            // send gate under a live turn.
                            guard self.ownsTurn(sessionId: turnSessionId, generationId: myGenerationId) else { return }
                            self.endTurn(turnSessionId)
                            self.showStatus(failure.message, sessionId: turnSessionId)
                            if let mId = messageId,
                               let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }),
                               let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == mId }) {
                                self.sessions[sIdx].messages[mIdx].isThinking = false
                            }
                            if cumulativeStepTracked,
                               let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }) {
                                self.sessions[sIdx].cumulativeTokenCount = cumulativeStepBase + failure.tokensGenerated
                            }
                        }
                    case .backfillFailed:
                        await MainActor.run {
                            guard self.ownsTurn(sessionId: turnSessionId, generationId: myGenerationId) else { return }
                            self.endTurn(turnSessionId)
                            self.showStatus(failure.message, sessionId: turnSessionId)
                            if let mId = messageId,
                               let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }),
                               let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == mId }) {
                                self.sessions[sIdx].messages[mIdx].prefillStatus = nil
                                self.sessions[sIdx].messages[mIdx].isThinking = false
                            }
                            if cumulativeStepTracked,
                               let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }) {
                                self.sessions[sIdx].cumulativeTokenCount = cumulativeStepBase + failure.tokensGenerated
                            }
                        }
                    }
                    return
                case let .finished(result):
                    finishedResult = result
                }
                if finishedResult != nil { break }
            }
            guard let result = finishedResult else {
                // The engine delivers failedTurn for cancellations, but Stop
                // cancels this consumer task too, so the stream can close
                // before that event arrives. A cancelled close is the user's
                // own stop: record it as informational (200, engine stop
                // message), not as a server error. Only an unclosed stream
                // with no result is exceptional — still owed its row.
                let cancelled = Task.isCancelled
                turnLog.recordChatTurn(
                    status: cancelled ? 200 : 500,
                    errorMessage: cancelled ? "⏹ Generation stopped by user." : "Generation stream closed without a result",
                    outputTokens: streamedTokens,
                    finishReason: nil,
                    thinking: streamedThinking,
                    response: streamedResponse,
                    toolCalls: []
                )
                return
            }

            // Engine turn complete: backfill + prefix pin already done. Re-bind
            // the historical local names so the agent-orchestration phase below
            // runs verbatim from the old implementation.
            let finalDecoded = result.rawDecodedText
            let finalThink = result.thinkingText
            let finalResp = result.responseText
            let formattedPrompt = result.formattedPrompt
            let promptTokenIds = result.promptTokenIds
            // `promptTokenIds` is the EXPANDED prompt: a picture is a run of image
            // tokens, not one marker. Every continuation below splices those ids
            // forward, so this layout has to travel with them — re-deriving it from
            // a marker count reads one picture as hundreds of placeholders and
            // refuses the turn.
            let promptImageSpans = result.imageSpans
            let generatedTokenIds = result.generatedTokenIds
            let finalElapsedMs = result.elapsedMs
            let finalTokPerSec = result.tokensPerSecond
            let finalTtft = result.timeToFirstTokenSeconds
            let finalThinkDuration = result.thinkingDurationSeconds
            let effectiveJetSpec = result.jetSpecActive
            let parsedResult = (calls: result.parsedToolCalls, brokenFragments: result.brokenFragments)
            let tokensGenerated = result.tokensGenerated
            let finalRss = result.residentMemoryGB
            let finalResCount = result.residentExpertCount
            let finalHitRate = result.cacheHitRatePercent
            let finalPrefetchEff = result.prefetchEfficiencyPercent
            let finalPageLat = result.pagingLatencyMs

            turnLog.recordChatTurn(
                status: 200,
                errorMessage: nil,
                outputTokens: tokensGenerated,
                finishReason: result.finishReason.rawValue,
                thinking: finalThink,
                response: finalResp,
                toolCalls: parsedResult.calls
            )

            // No-op "gesture" calls (shell_run echo/true/:) are the model's way of
            // signalling it is finished. Executing them restarts the loop and
            // produces a duplicate answer bubble, so treat them as turn end.
            // Gesture calls are skipped but still occupy their slot in the
            // transcript, so every call the assistant emitted gets exactly one
            // result (see `splitGestureCalls`).
            let gestureSplit = AgentHarness.splitGestureCalls(parsedResult.calls)
            let actionableCallIndices = gestureSplit.actionableIndices
            let actionableCalls = actionableCallIndices.map { parsedResult.calls[$0] }
            var responseSlots = [String?](repeating: nil, count: parsedResult.calls.count)
            // Pictures a call produced (`view_image`), keyed by the call's index
            // in `parsedResult.calls`. A parallel map rather than a richer slot
            // type because every other writer of `responseSlots` writes a plain
            // string and has no images to give.
            var responseImages: [Int: [ImageAttachmentRef]] = [:]
            for (idx, notice) in gestureSplit.skipNotices { responseSlots[idx] = notice }
            if !gestureSplit.skipNotices.isEmpty {
                print("🧹 [AGENT] dropped \(gestureSplit.skipNotices.count) no-op gesture call(s) — treating turn as finished")
            }
            let hasUncalledIntent = runAgentTools && actionableCalls.isEmpty && agentStep == 0
                && AgentStepBudget.allowsAnotherStep(step: agentStep, cap: self.agentStepCap)
                && AgentHarness.shared.detectUncalledActionIntent(content: finalResp, thinking: finalThink)
            let willContinueAgent = (!actionableCalls.isEmpty || hasUncalledIntent)
            let emptyReplyAfterThinking = !finalThink.isEmpty && finalResp.isEmpty
            let fullyEmptyTurn = finalThink.isEmpty && finalResp.isEmpty && tokensGenerated <= 24
            // Collapse guard: the agent run ended with no tool calls and no usable answer,
            // but this run saw repeated degenerate (empty-argument) tool calls — force one
            // final synthesis turn (tools disabled) so the model answers instead of ending
            // in tag noise.
            //
            // Gesture guard: a no-op gesture call (bare `echo`/`true`/`:`) is the model's
            // "task finished" signal, so it ends the turn (QA #31). But when the model
            // gestures WITHOUT having written any answer — e.g. mid-task, right after a
            // confusing tool result — ending the run leaves the user with nothing. Force
            // the same synthesis turn in that case. If the model already wrote an answer
            // this turn (or earlier), the gesture stands as a normal end.
            let gestureOnlyTurn = runAgentTools && actionableCalls.isEmpty && !gestureSplit.skipNotices.isEmpty
            let responseHasAnswer = !AgentHarness.shared.responseTextWithoutToolCalls(finalResp)
                .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            // The empty-argument streak is the step's, read from the turn's own
            // counters rather than from a shared set that another live agent
            // turn could have moved. The post-turn decision below re-reads the
            // record instead of reusing this value, because the tool phase
            // between the two writes its own counters back.
            let (stepGuardState, emptyToolCallLimit) = await MainActor.run {
                (
                    self.turns.guardState(for: turnSessionId, generationId: myGenerationId),
                    AgentHarness.shared.loopGuardLimits.emptyToolCallLimit
                )
            }
            let shouldForceSynthesis = runAgentTools && !willContinueAgent && !Task.isCancelled
                && (
                    (gestureOnlyTurn && !responseHasAnswer)
                    || (stepGuardState.consecutiveEmptyToolCalls >= emptyToolCallLimit
                        && finalResp.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                )
                && (priorContent ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty

            // Recovery: the model emitted only its reasoning block and stopped
            // (empty reply), or produced nothing at all (empty think block +
            // immediate turn end). One more turn regenerates the whole thing so
            // it can answer cleanly — grafting onto a reconstructed " response"
            // prefix produced duplicate reply text. Never applies when there are
            // parsed tool calls (or uncalled action intent): those turns must run
            // the agent harness, otherwise an identical deterministic replay is
            // triggered.
            //
            // Resolved HERE, beside the other end-of-turn decisions and NOT down
            // by its own launch, because a turn that is about to relaunch must not
            // be ended first: ownership asks whether the record still carries this
            // generation, so a finalizer that ended the turn and a recovery that
            // re-read ownership immediately afterwards made the recovery
            // unreachable — every empty reply ended silently instead of
            // regenerating. Its own guard was `!willContinueAgent`, which is
            // exactly the condition under which the finalizer ends the turn.
            let willRecoverEmptyReply = !isInThinkingContinuation && !willContinueAgent
                && !shouldForceSynthesis
                && (emptyReplyAfterThinking || fullyEmptyTurn)
                && !Task.isCancelled

            await MainActor.run {
                // Superseded by a newer generation: it owns the UI flags, the task
                // handle and the prefix cache now, so this task must not touch any
                // of them (nor schedule another turn).
                guard self.ownsTurn(sessionId: turnSessionId, generationId: myGenerationId) else { return }
                // The final counters go in BEFORE the record leaves, so every
                // writer in this file reaches a live record. A turn that is
                // CONTINUING keeps its record — the next step re-asserts it and
                // hands its own task handle forward — so its counters are just
                // the step's last frame.
                self.turns.setTelemetry(
                    TurnTelemetry(tokensPerSecond: finalTokPerSec, totalTokens: tokensGenerated),
                    for: turnSessionId
                )
                // A turn that is CONTINUING keeps its record: the next step
                // re-asserts it and hands its own task handle forward. Endings
                // are for turns that are over.
                if !willContinueAgent, !willRecoverEmptyReply {
                    self.endTurn(turnSessionId)
                }
                let finalJetSpecBadge = effectiveJetSpec && result.jetSpecDraftProposed > 0 ? " (JetSpec τ=\(String(format: "%.1f", result.jetSpecMeanTau)), \(result.jetSpecDraftAccepted) draft tokens accepted)" : ""
                if !willContinueAgent {
                    self.showStatus("✨ Generated \(tokensGenerated) tokens in \(String(format: "%.2f", finalElapsedMs)) ms (\(String(format: "%.1f", finalTokPerSec)) tok/s)\(finalJetSpecBadge)")
                } else if !actionableCalls.isEmpty {
                    self.showStatus("⚙️ Executing \(actionableCalls.count) tool call(s)...")
                } else {
                    self.showStatus("🔄 Continuing agent multi-turn action...")
                }
                self.currentRssGB = finalRss
                self.residentExpertCount = finalResCount
                self.cacheHitRate = finalHitRate
                self.prefetchEfficiency = finalPrefetchEff
                self.lastPagingLatencyMs = finalPageLat

                if let mId = messageId {
                    if let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }),
                       let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == mId }) {
                        let combinedFinalThinking: String?
                        if let prior = priorThinking, !prior.isEmpty {
                            if !finalThink.isEmpty {
                                combinedFinalThinking = prior + "\n\n---\n\n" + finalThink
                            } else {
                                combinedFinalThinking = prior
                            }
                        } else {
                            combinedFinalThinking = finalThink.isEmpty ? nil : finalThink
                        }

                        let combinedFinalContent: String
                        if let prior = priorContent, !prior.isEmpty {
                            if !finalResp.isEmpty {
                                combinedFinalContent = prior + "\n\n" + finalResp
                            } else {
                                combinedFinalContent = prior
                            }
                        } else {
                            combinedFinalContent = finalResp
                        }

                        self.sessions[sIdx].messages[mIdx].thinkingContent = combinedFinalThinking
                        self.sessions[sIdx].messages[mIdx].content = combinedFinalContent
                        if isNemoChonkTurn {
                            self.sessions[sIdx].messages[mIdx].rawGeneration =
                                finalDecoded.isEmpty ? nil : finalDecoded
                        }
                        self.sessions[sIdx].messages[mIdx].timestamp = Date()
                        self.sessions[sIdx].messages[mIdx].isThinking = false
                        self.sessions[sIdx].messages[mIdx].tokenCount = tokensGenerated
                        self.sessions[sIdx].messages[mIdx].tokensPerSec = finalTokPerSec
                        self.sessions[sIdx].messages[mIdx].timeToFirstTokenSeconds = finalTtft
                        self.sessions[sIdx].messages[mIdx].thinkingTimeSeconds = finalThinkDuration
                        self.sessions[sIdx].messages[mIdx].jetSpecTau = (effectiveJetSpec && result.jetSpecDraftProposed > 0) ? result.jetSpecMeanTau : nil
                        self.sessions[sIdx].messages[mIdx].jetSpecDraftAccepted = (effectiveJetSpec && result.jetSpecDraftAccepted > 0) ? result.jetSpecDraftAccepted : nil
                        if cumulativeStepTracked {
                            self.sessions[sIdx].cumulativeTokenCount = cumulativeStepBase + tokensGenerated
                        }
                    }
                }
                if shouldForceSynthesis {
                    let endTag = ChatPromptFormatter.assistantTurnSeal(forRawDecodedTurn: finalDecoded, modelConfig: turnModelConfig, promptDialect: CompletionEngine.shared.promptDialect)
                    let assistantTurnText = self.closedAssistantTurnText(finalDecoded, endTag: endTag)
                    let synthesisDirective = ChatPromptFormatter.harnessInstructionSuffix(
                        """
                        IMPORTANT: All tool use is now DISABLED for this task. Your turn ended without a usable tool call — your recent calls carried empty arguments and could not be executed, or you emitted a no-op call that cannot advance the task — so the run was ended to protect the conversation from looping.
                        Using ONLY the tool outputs already shown above in this conversation — plus your own knowledge — now write your complete, self-contained final answer to the user's original question.
                        Do not emit any tool calls. Do not search again. Just answer.
                        """,
                        modelConfig: turnModelConfig,
                        in: .afterSealedTurn
                    )
                    let staleSynthesisPrompt = formattedPrompt + assistantTurnText + synthesisDirective
                    let synthesisPrompt = self.refreshingLoadedToolsSection(
                        inPrompt: staleSynthesisPrompt,
                        mode: turnMode,
                        sessionId: turnSessionId
                    )
                    let synthesisToolsChanged = (synthesisPrompt != staleSynthesisPrompt)
                    let splicedTokens = self.buildSplicedContinuationTokens(
                        basePromptTokens: promptTokenIds,
                        generatedTokenIds: generatedTokenIds,
                        turnText: finalDecoded,
                        endTag: endTag,
                        suffix: synthesisDirective,
                        encode: { try tokenizer.encode(text: $0) }
                    )
                    let synthesisMsgId = UUID()
                    if let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }) {
                        if let mId = messageId, let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == mId }) {
                            self.sessions[sIdx].messages[mIdx].isThinking = false
                            self.sessions[sIdx].messages[mIdx].prefillStatus = nil
                        }
                        let synthMsg = ChatMessage(
                            id: synthesisMsgId,
                            role: .assistant,
                            content: "",
                            thinkingContent: nil,
                            isThinking: thinkingEnabled
                        )
                        self.sessions[sIdx].messages.append(synthMsg)
                    }
                    self.showStatus("🛡️ Tool loop guard hit — forcing final answer...", sessionId: turnSessionId)
                    let synthesisSuffix = LocalContinuationSuffix.directive(
                        synthesisDirective
                    )
                    self.startAutoregressiveGeneration(
                        customPrompt: synthesisPrompt,
                        promptTokens: synthesisToolsChanged ? nil : splicedTokens,
                        images: images,
                        carriedImageSpans: promptImageSpans,
                        sessionId: turnSessionId,
                        messageId: synthesisMsgId,
                        agentStep: agentStep + 1,
                        forceSynthesis: true,
                        preflightContinuationSuffix: synthesisSuffix
                    )
                } else if !willContinueAgent {
                    self.dequeueAndRunNextPromptIfNeeded(sessionId: turnSessionId)
                }
            }

            // `willRecoverEmptyReply` (resolved above, beside the other
            // end-of-turn decisions) says whether this turn regenerates. The turn's
            // record is still standing, because the finalizer above skips its end
            // for exactly this case.
            if willRecoverEmptyReply {
                await MainActor.run {
                    // The emptiness checks above are another suspension away
                    // from this launch: a Stop landing in between would
                    // otherwise regenerate a stopped turn.
                    guard !Task.isCancelled, self.ownsTurn(sessionId: turnSessionId, generationId: myGenerationId) else { return }
                    if let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }),
                       let mId = messageId,
                       let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == mId }) {
                        self.sessions[sIdx].messages[mIdx].thinkingContent = nil
                        self.sessions[sIdx].messages[mIdx].content = ""
                        self.sessions[sIdx].messages[mIdx].rawGeneration = nil
                        self.sessions[sIdx].messages[mIdx].tokenCount = 0
                        self.sessions[sIdx].messages[mIdx].isThinking = thinkingEnabled
                    }
                    self.startAutoregressiveGeneration(
                        customPrompt: formattedPrompt,
                        promptTokens: promptTokenIds,
                        images: images,
                        carriedImageSpans: promptImageSpans,
                        sessionId: turnSessionId,
                        messageId: messageId,
                        agentStep: agentStep,
                        isInThinkingContinuation: true,
                        preflightContinuationSuffix: preflightContinuationSuffix
                    )
                }
                return
            }

            // Agent Harness Multi-Step Tool Execution
            if runAgentTools {
                // One record per emitted call, in transcript order. Gesture calls are
                // skipped (not executed) but still get a record whose output is the
                // skip notice, marked `isGesture` and hidden from the UI: the raw
                // gesture call stays in `msg.content`, and reconstructed for a later
                // user turn it would otherwise read as a call with no result and
                // invite a repeat. Built before the execute loop so it can address
                // records by id.
                var recordsByCallIndex: [ToolCallRecord?] = Array(repeating: nil, count: parsedResult.calls.count)
                for idx in actionableCallIndices {
                    let call = parsedResult.calls[idx]
                    var stringArgs: [String: String] = [:]
                    for (k, v) in call.arguments {
                        // Show the command that actually ran, not a heredoc over-run
                        // the tool trimmed before executing.
                        if call.name == "shell_run", k == "command", let s = v as? String {
                            stringArgs[k] = StreamingToolParser.truncateHeredocOverrun(s)
                        } else {
                            stringArgs[k] = "\(v)"
                        }
                    }
                    recordsByCallIndex[idx] = ToolCallRecord(
                        name: call.name,
                        arguments: stringArgs,
                        rawArguments: call.rawArguments,
                        status: .running
                    )
                }
                for (idx, _) in gestureSplit.skipNotices {
                    recordsByCallIndex[idx] = AgentHarness.gestureSkipRecord(for: parsedResult.calls[idx])
                }
                let orderedRecords = recordsByCallIndex.compactMap { $0 }
                if !orderedRecords.isEmpty {
                    await MainActor.run {
                        if let mId = messageId,
                           let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }),
                           let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == mId }) {
                            var currentCalls = self.sessions[sIdx].messages[mIdx].toolCalls ?? []
                            currentCalls.append(contentsOf: orderedRecords)
                            self.sessions[sIdx].messages[mIdx].toolCalls = currentCalls
                            if !actionableCalls.isEmpty {
                                self.showStatus("⚙️ Executing \(actionableCalls.count) tool call(s)...")
                            }
                        }
                    }
                }
                let initialRecords = actionableCallIndices.map { recordsByCallIndex[$0]! }

                if !actionableCalls.isEmpty {
                    // Resolved before the detached task, from THIS turn's
                    // conversation rather than the window's selection.
                    let baseWdURL = turnWorkingDirectory
                    var anyCompleted = false
                    var ranCompleteTool = false
                    // This TURN's loop-guard counters, read once for the step and
                    // written back before the step returns. The loops used to
                    // mutate `AgentHarness.shared` directly, which meant two live
                    // agent turns counted each other's failures and resets — see
                    // `AgentRunGuardState`.
                    //
                    // A detached task, so the store is reached through the main
                    // actor; a missing record yields a fresh state, which is the
                    // right answer for a step whose turn has already ended.
                    var guardState = await MainActor.run {
                        self.turns.guardState(for: turnSessionId, generationId: myGenerationId)
                    }

                    // A Stop can land before a call starts, or while its
                    // approval is being consumed. Both end the turn the same
                    // way, and neither may leave a card whose continuation has
                    // already resolved.
                    func markCallsCancelled(from index: Int) async {
                        await MainActor.run {
                            guard self.ownsTurn(sessionId: turnSessionId, generationId: myGenerationId) else { return }
                            self.endTurn(turnSessionId)
                            self.showStatus("⏹ Tool execution stopped by user.")
                            if let mId = messageId,
                               let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }),
                               let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == mId }),
                               var currentCalls = self.sessions[sIdx].messages[mIdx].toolCalls {
                                for i in index..<currentCalls.count {
                                    if currentCalls[i].status == .running
                                        || currentCalls[i].status == .awaitingApproval
                                        || currentCalls[i].status == .awaitingInput {
                                        currentCalls[i].status = .error
                                        currentCalls[i].error = "Cancelled by user."
                                    }
                                }
                                self.sessions[sIdx].messages[mIdx].toolCalls = currentCalls
                            }
                        }
                    }

                    // A call and the approval that authorizes it are one
                    // operation. `executeTool` raises the same counter, but the
                    // approval wait ends before it starts, and a deferred MCP
                    // config reload landing in that gap would close the
                    // transport the approved call is about to use.
                    for (idx, call) in actionableCalls.enumerated() {
                        AgentActivity.shared.begin(.toolCall)
                        defer { AgentActivity.shared.end(.toolCall) }

                        if Task.isCancelled {
                            await markCallsCancelled(from: idx)
                            return
                        }

                        let recordId = initialRecords[idx].id
                        await MainActor.run {
                            self.showStatus("⚙️ Executing [\(idx + 1)/\(actionableCalls.count)]: \(call.name)...")
                        }

                        // Degenerate-call guard: reject tool calls whose required arguments
                        // are all empty WITHOUT executing (and without a HITL prompt), so a
                        // broken scaffold never burns an execution step or an approval.
                        if AgentHarness.hasEmptyRequiredArguments(toolName: call.name, arguments: call.arguments) {
                            guardState.recordMalformedToolCall(toolName: call.name, arguments: call.arguments)
                            await MainActor.run {
                                if let mId = messageId,
                                   let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }),
                                   let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == mId }),
                                   var currentCalls = self.sessions[sIdx].messages[mIdx].toolCalls,
                                   let callIdx = currentCalls.firstIndex(where: { $0.id == recordId }) {
                                    currentCalls[callIdx].status = .error
                                    currentCalls[callIdx].error = "Rejected: required arguments were empty."
                                    self.sessions[sIdx].messages[mIdx].toolCalls = currentCalls
                                }
                            }
                            let emptyArgJSON = AgentHarness.toolErrorJSON(
                                tool: call.name,
                                error: "Empty arguments — this call carried no usable parameters and was not executed. Either provide real arguments, or stop calling tools and answer the user directly from what you already know."
                            )
                            responseSlots[actionableCallIndices[idx]] = emptyArgJSON
                            if !emptyArgJSON.isEmpty {
                                // Keep record output identical to what the model sees in the
                                // live observation turn so history reconstruction agrees.
                                if let mId = messageId,
                                   let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }),
                                   let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == mId }),
                                   var currentCalls = self.sessions[sIdx].messages[mIdx].toolCalls,
                                   let callIdx = currentCalls.firstIndex(where: { $0.id == recordId }) {
                                    currentCalls[callIdx].output = AgentHarness.renderToolResultForModel(emptyArgJSON)
                                    self.sessions[sIdx].messages[mIdx].toolCalls = currentCalls
                                }
                            }
                            continue
                        }
                        guardState.recordToolCallValidity(true)

                        // The agent's questions: the turn parks on the operator
                        // until they answer in the card. Same shared gate as
                        // the cloud loop.
                        if call.name == AskUserTool.toolName {
                            let ask = await self.runAskUserCall(
                                call: call,
                                recordId: recordId,
                                sessionId: turnSessionId,
                                messageId: messageId
                            )
                            responseSlots[actionableCallIndices[idx]] = ask.resultJSON
                            guardState.recordFinishedToolCall(
                                toolName: call.name,
                                arguments: call.arguments,
                                status: ask.status
                            )
                            if Task.isCancelled {
                                await markCallsCancelled(from: idx)
                                return
                            }
                            continue
                        }

                        // Human-In-The-Loop (HITL) Safety & Turbo Mode
                        let isTurbo = TurboModeSettings.isEnabled
                        // See the local path: the destination the card shows is
                        // pinned here and used by the call, not re-read later.
                        let subQEndpoint = call.name == "subq_decide" ? SubQDecisionSettings.endpoint() : nil
                        // See the local path: the apply card's destination is
                        // pinned before the operator can approve it, so a
                        // `git checkout` while the card sits open is refused.
                        // A tool switched off in Settings is refused by
                        // `executeTool` without running, so it must not raise a
                        // card either — this also skips the destination read.
                        let isUnavailable = AgentHarness.toolUnavailableReason(call.name) != nil
                        let applyDestination = call.name == "apply_subagent_changes" && !isUnavailable
                            ? await ApplySubagentChangesTool.approvalExpectation(arguments: call.arguments)
                            : nil
                        // A call plan mode withholds is refused by `executeTool`
                        // without running, so it must not raise an approval
                        // prompt first.
                        let isDestructive = !isUnavailable && AgentHarness.requiresApproval(
                            toolName: call.name,
                            arguments: call.arguments,
                            mode: turnMode,
                            subQEndpoint: subQEndpoint
                        )

                        // Same rule as the local path: Turbo Mode never
                        // bypasses the approval that guards the SubQ key.
                        let turboBypasses = isTurbo && AgentHarness.turboModeMayBypassApproval(
                            toolName: call.name,
                            arguments: call.arguments,
                            mode: turnMode,
                            subQEndpoint: subQEndpoint
                        )
                        if isDestructive && !turboBypasses {
                            await MainActor.run {
                                if let mId = messageId,
                                   let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }),
                                   let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == mId }),
                                   var currentCalls = self.sessions[sIdx].messages[mIdx].toolCalls,
                                   let callIdx = currentCalls.firstIndex(where: { $0.id == recordId }) {
                                    currentCalls[callIdx].status = .awaitingApproval
                                    if let subQEndpoint { currentCalls[callIdx].pinnedEndpoint = subQEndpoint.absoluteString }
                                    self.sessions[sIdx].messages[mIdx].toolCalls = currentCalls
                                    self.showStatus(
                                        "🛡️ Action requires confirmation: \(call.name)",
                                        sessionId: turnSessionId
                                    )
                                }
                            }

                            // Same scope the card was rendered under: the Stop
                            // that owns this turn declines it, and no other.
                            let approvalScope = ActionApprovalScope.session(turnSessionId)
                            ActionApprovalManager.shared.register(id: recordId, scope: approvalScope)
                            // Parked on a human: the row stops pulsing and shows
                            // a hand, so a cloud agent waiting on a card in
                            // another chat is visible in the pane. The wrapper
                            // restores the phase found on the way in — a
                            // first-step approval has not produced a token, and
                            // "generating" would claim one — and it does so with
                            // a `defer`, which a plain statement after this
                            // `await` could not promise. Both tool loops go
                            // through it; the asymmetry the earlier fix left
                            // (cloud wrapped, weights not) was an artefact of
                            // `defer` not spanning an `await`, not a difference
                            // in the hazard.
                            let approved = await self.withParkedPhase(sessionId: turnSessionId, phase: .awaitingApproval) {
                                await ActionApprovalManager.shared.waitForApproval(
                                    id: recordId,
                                    scope: approvalScope
                                )
                            }
                            if !approved {
                                await MainActor.run {
                                    if let mId = messageId,
                                       let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }),
                                       let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == mId }),
                                       var currentCalls = self.sessions[sIdx].messages[mIdx].toolCalls,
                                       let callIdx = currentCalls.firstIndex(where: { $0.id == recordId }) {
                                        currentCalls[callIdx].status = .rejected
                                        currentCalls[callIdx].error = "Action rejected by user."
                                        self.sessions[sIdx].messages[mIdx].toolCalls = currentCalls
                                    }
                                }
                                let rejectJSON = AgentHarness.toolErrorJSON(tool: call.name, error: "Action rejected by user.")
                                responseSlots[actionableCallIndices[idx]] = rejectJSON
                                // It never ran, so it counts as a rejected call:
                                // a failure, and a refused repeat that clears
                                // nothing (see
                                // `AgentRunGuardState.recordFinishedToolCall`).
                                guardState.recordFinishedToolCall(
                                    toolName: call.name,
                                    arguments: call.arguments,
                                    status: .rejected
                                )
                                if let mId = messageId,
                                   let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }),
                                   let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == mId }),
                                   var currentCalls = self.sessions[sIdx].messages[mIdx].toolCalls,
                                   let callIdx = currentCalls.firstIndex(where: { $0.id == recordId }) {
                                    currentCalls[callIdx].output = AgentHarness.renderToolResultForModel(rejectJSON)
                                    self.sessions[sIdx].messages[mIdx].toolCalls = currentCalls
                                }
                                continue
                            }
                        }

                        // The approval above has been consumed. A Stop that
                        // landed while it was pending must not let the call it
                        // authorized run, and must not leave the card behind.
                        if Task.isCancelled {
                            await markCallsCancelled(from: idx)
                            return
                        }

                        let execResult = await self.withTurnGrammarGuard(sessionId: turnSessionId) {
                            await self.withToolActivity(sessionId: turnSessionId) {
                                await AgentHarness.shared.executeTool(
                                    call: call,
                                    workingDirectory: baseWdURL,
                                    maxOutputLength: turnToolOutputTokenBudget,
                                    mode: turnMode,
                                    turnId: agentTurnId,
                                    sessionId: turnSessionId,
                                    approvedSubQEndpoint: subQEndpoint,
                                    approvedApplyDestination: applyDestination,
                                    // See the local path: a Turbo bypass is not a review.
                                    unreviewed: turboBypasses,
                                    // The turn's counters go in and come back: the
                                    // tool itself moves them for a repeated search or
                                    // a failed fetch.
                                    guardState: guardState,
                                    // The turn's own surface, for the same reason as
                                    // the local path: two cloud agent turns are live
                                    // at once, and one's load must not move the
                                    // other's advertised tools.
                                    toolSet: self.turns.toolSet(for: turnSessionId)
                                )
                            }
                        }
                        guardState = execResult.guardState
                        responseSlots[actionableCallIndices[idx]] = execResult.resultJSON
                        if let refs = execResult.record.attachments, !refs.isEmpty {
                            responseImages[actionableCallIndices[idx]] = refs
                        }
                        // Outcome, failure streaks and the repeated-call
                        // fingerprint in one place. A call that never ran is
                        // counted WITHOUT clearing the repeat guard on the
                        // mutating tools (`ToolExecutionStatus.didNotRun`).
                        guardState.recordFinishedToolCall(
                            toolName: call.name,
                            arguments: call.arguments,
                            status: execResult.record.status
                        )
                        // A call that never ran ends nothing either — plan mode
                        // withholds `complete` so the turn can finish with a
                        // plan, and reading the refusal as completion would end
                        // the run with no plan and no handoff.
                        if !execResult.record.status.didNotRun, execResult.isCompleted {
                            anyCompleted = true
                        }
                        if execResult.record.status.endsAgentRun(
                            toolName: call.name,
                            isCompleted: execResult.isCompleted
                        ) {
                            ranCompleteTool = true
                        }

                        // Update ToolCallRecord in ChatMessage
                        await MainActor.run {
                            if let mId = messageId,
                               let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }),
                               let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == mId }),
                               var currentCalls = self.sessions[sIdx].messages[mIdx].toolCalls,
                               let callIdx = currentCalls.firstIndex(where: { $0.id == recordId }) {
                                Self.applyExecutionOutcome(&currentCalls[callIdx], from: execResult.record)
                                self.sessions[sIdx].messages[mIdx].toolCalls = currentCalls
                            }
                        }
                    }

                    if Task.isCancelled {
                        await MainActor.run {
                            guard self.ownsTurn(sessionId: turnSessionId, generationId: myGenerationId) else { return }
                            self.endTurn(turnSessionId)
                            self.showStatus("⏹ Generation stopped by user.", sessionId: turnSessionId)
                        }
                        return
                    }

                    // Transcript order: one result per call the assistant emitted,
                    // gestures included.
                    let toolResponses = responseSlots.compactMap { $0 }
                    // The pictures those results carry, in the SAME transcript
                    // order: one entry per response, empty for a text-only one.
                    // Derived from the same `responseSlots` walk so the two lists
                    // cannot disagree about which result an image belongs to.
                    let toolResponseImages: [[ImageAttachmentRef]] = responseSlots.enumerated().compactMap { index, slot in
                        guard slot != nil else { return nil }
                        return responseImages[index] ?? []
                    }

                    // A failure streak, failures piling up with no progress, or an
                    // identical failing call re-issued past its limit means the model
                    // is stuck; stop spending steps and force a synthesis turn
                    // instead.
                    //
                    // The COUNTS come from the step's own guardState, which is
                    // local to this task. Only the LIMITS need the harness, and
                    // they are settings read at the moment of the decision.
                    //
                    // Snapshotted into a `let` first: `guardState` is the loop's
                    // mutable accumulator, and a concurrently-executing closure
                    // may not read a captured `var`. The value is `Sendable` and
                    // about to be handed back anyway, so the copy is exact.
                    let stepEndState = guardState
                    let toolFailureLoop = await MainActor.run {
                        stepEndState.tripReason(limits: AgentHarness.shared.loopGuardLimits) != nil
                    }

                    // The step is over: hand its counters back to the record so
                    // the next step resumes from them. Written BEFORE any of the
                    // relaunch paths below, all of which re-enter the loop and
                    // would otherwise start the next step from zero.
                    await MainActor.run {
                        self.turns.setGuardState(
                            stepEndState,
                            for: turnSessionId,
                            generationId: myGenerationId
                        )
                    }

                    // Resolve the cap once for this post-turn decision, so the
                    // status below names the budget that actually applied even
                    // if Settings changed while the turn was generating.
                    let stepCap = self.agentStepCap

                    // How this family frames tool results, and what it puts between
                    // a sealed assistant turn and them. ONE definition for the two
                    // places that append results to a prompt: the tool continuation
                    // below, and the loop-guard synthesis turn, which used to append
                    // them BARE -- raw result text after a single newline, outside
                    // any message block on Inkling 2 and outside the `tool▁output`
                    // pair on DeepSeek V4.1 -- because it had its own (absent) copy
                    // of this decision.
                    // Which family's image channel a tool result can use, resolved
                    // from the same two facts the composer's attachment path uses.
                    let toolImageFamily = ToolResultImageFamily.resolve(
                        isDeepSeekV41: turnModelConfig?.isDeepSeekV41Model == true,
                        isInkling2: turnModelConfig?.isInkling2Model == true,
                        supportsVision: ModelConfig.supportsVision(modelPath: turnLoadedModelPath),
                        isNemoChonk: turnModelConfig?.isNemoChonkModel == true
                    )
                    // The RGB buffers for the images a step's results carry, in
                    // transcript order. A ref that cannot be decoded is dropped,
                    // and the placeholder count is taken from what came back — a
                    // placeholder with no image behind it is the one mismatch both
                    // families refuse by name.
                    func decodedToolImages(
                        _ images: [[ImageAttachmentRef]]
                    ) -> [[TurnImage]] {
                        images.map { ToolResultImages.turnImages(for: $0, family: toolImageFamily) }
                    }
                    // Takes the ALREADY-DECODED pictures: the same buffers the
                    // continuation appends to `turnImages`, so a step decodes
                    // each picture once and the placeholder count is the length
                    // of the array the engine will bind.
                    func framedToolResponses(
                        _ responses: [String],
                        decodedImages: [[TurnImage]] = []
                    ) throws -> (turn: String, separator: String) {
                        let decoded = decodedImages
                        let counts = decoded.map(\.count)
                        if turnModelConfig?.isGemma4Model == true {
                            return (AgentHarness.shared.formatGemmaToolResponseTurn(
                                responses: responses, thinkingEnabled: thinkingEnabled
                            ), "")
                        } else if turnModelConfig?.isLingModel == true {
                            return (AgentHarness.shared.formatLingToolResponseTurn(
                                responses: responses, thinkingEnabled: thinkingEnabled
                            ), "\n")
                        } else if turnModelConfig?.isSparkModel == true {
                            return (AgentHarness.shared.formatSparkToolResponseTurn(
                                responses: responses, includeAssistantPrefix: true,
                                thinkingEnabled: thinkingEnabled
                            ), "\n")
                        } else if turnModelConfig?.isDeepSeekV41Model == true {
                            // The payload inside the checkpoint's own `tool▁output`
                            // pair. The model answered the same from every container
                            // measured in `#27`, so the family's own spelling is
                            // used. The turn it returns ends by opening the next
                            // assistant turn: `formatPrompt` passes an
                            // already-templated prompt through verbatim, so nothing
                            // downstream would add that marker.
                            return (AgentHarness.shared.formatDeepSeekV41ToolResponseTurn(
                                responses: responses,
                                imageCounts: counts,
                                thinkingEnabled: thinkingEnabled,
                                promptDialect: CompletionEngine.shared.promptDialect
                            ), "")
                        } else if turnModelConfig?.isNemoChonkModel == true {
                            // The v15 template's own result block, with no role
                            // marker and no assistant prefix: a result follows
                            // the call turn's `</s>` directly and generation
                            // begins right after the last `[/TOOL_RESULTS]`.
                            // The ChatML fallback this family used to fall into
                            // injected `[im_start]assistant\n<think>`, which made
                            // the model write its reasoning with no `[THINK]`
                            // opener -- and `NemoChonkReply.split` then read the
                            // whole reasoning block as answer text.
                            return (AgentHarness.shared.formatNemoChonkToolResponseTurn(
                                responses: responses, imageCounts: counts
                            ), "")
                        } else if turnModelConfig?.isInkling2Model == true {
                            // The checkpoint's own tool message: the tool's name
                            // after the role marker, then the payload as a text
                            // block. No assistant prefix -- the template ends a
                            // prompt after the last message, so generation begins
                            // right after the result's end marker.
                            let turn = try responses.enumerated().map { index, response in
                                // The result JSON names its tool; the name is also
                                // what the model saw in the call block, so a
                                // result that lost it is named "tool" rather
                                // than attributed to some other tool.
                                let name = (try? JSONSerialization.jsonObject(
                                    with: Data(response.utf8)
                                ) as? [String: Any])?["tool"] as? String ?? "tool"
                                // A result that carries pictures is built from
                                // parts: the template gives a picture its own
                                // typed content block, so the grid is a PART of
                                // the turn rather than a marker spliced into the
                                // text.
                                let grids = (index < decoded.count ? decoded[index] : [])
                                    .map { ToolResultImages.inklingGrid(for: $0) }
                                // THROWS on a grid the renderer refuses: the
                                // picture is in `decoded` and would stay in
                                // `turnImages`, so a silent text-only fallback
                                // would fail later as a placeholder-count
                                // mismatch that names nothing about the cause.
                                return try Inkling2ToolDialect.resultTurn(
                                    name: name,
                                    payload: AgentHarness.renderToolResultForModel(response),
                                    grids: grids
                                )
                            }.joined()
                            return (turn, "")
                        } else {
                            return (AgentHarness.shared.formatToolResponseTurn(
                                responses: responses, includeThinkSuffix: thinkingEnabled
                            ), "\n")
                        }
                    }

                    // If not finished and steps remaining, invoke next step
                    if !anyCompleted && !toolFailureLoop,
                       AgentStepBudget.allowsAnotherStep(step: agentStep, cap: stepCap) {
                        // Auto-relay: completed background subagents whose final reports have
                        // not yet reached the conversation get injected as SUBAGENT_RESULT
                        // blocks here, so the coordinator can present them to the user.
                        // Marked only when the continuation this response turn
                        // feeds actually launches; a launch refused between
                        // here and there must leave them pending.
                        let relayResponses = await self.gatherCompletedSubagentRelayResponses(
                            forSession: turnSessionId,
                            contextWindow: turnLocalContextWindow
                        )
                        // The continuation-only text for the NEXT step that is
                        // NOT in `messages`: the relay reports, framed in the
                        // family's own tool-result frame. (`preflightContinuationSuffix`
                        // belonged to THIS step's prompt and was just answered
                        // by `finalDecoded`, which IS stored on `messageId`, so
                        // it is never carried past this step.)
                        let nextSuffix = LocalPromptContinuation.relayToolResponseSuffix(
                            reports: relayResponses
                        ) { reports in
                            (try? framedToolResponses(
                                reports,
                                decodedImages: Array(repeating: [], count: reports.count)
                            ))?.turn ?? ""
                        }
                        let allResponses = toolResponses + relayResponses

                        let isGemma4Continuation = (turnModelConfig?.isGemma4Model == true)
                        // The relay responses are text-only, so the image list is
                        // padded to match: one entry per response, in the same
                        // order `framedToolResponses` walks them.
                        let allResponseImages = toolResponseImages
                            + Array(repeating: [ImageAttachmentRef](), count: relayResponses.count)
                        // Decoded ONCE: the same buffers feed the placeholder
                        // count and the engine's image list.
                        let allDecodedImages = decodedToolImages(allResponseImages)
                        let framed: (turn: String, separator: String)
                        do {
                            framed = try framedToolResponses(
                                allResponses, decodedImages: allDecodedImages
                            )
                        } catch {
                            // A tool result the family's renderer refused (an
                            // invalid image grid). The picture is already in
                            // `allDecodedImages`, so continuing would hand the
                            // engine a prompt whose placeholder count disagrees
                            // with its image list — fail closed here and name
                            // the real cause.
                            await MainActor.run {
                                guard self.ownsTurn(sessionId: turnSessionId, generationId: myGenerationId) else { return }
                                self.endTurn(turnSessionId)
                                self.showStatus(
                                    "⚠️ Could not build the tool result turn: \(error)",
                                    sessionId: turnSessionId
                                )
                            }
                            return
                        }
                        let (toolResponseTurn, continuationSeparator) = framed
                        // The pictures this step's results carry, in prompt order,
                        // appended AFTER the images the prompt already had. The
                        // engine expands the placeholders they left in the suffix
                        // and binds their rows there.
                        let nextTurnImages = images + allDecodedImages.flatMap { $0 }
                        let endTag = ChatPromptFormatter.assistantTurnSeal(forRawDecodedTurn: finalDecoded, modelConfig: turnModelConfig, promptDialect: CompletionEngine.shared.promptDialect)
                        // Gemma keeps the tool call and its response in one model turn (no
                        // <turn|> between them), so the assistant text is not closed here and
                        // the response turn is appended with no separator. DeepSeek V4.1
                        // closes the call turn with its end-of-sentence marker and the result
                        // follows it directly, which is the shape the published probe used.
                        let assistantEndTag = isGemma4Continuation ? "" : endTag
                        let assistantTurnText = self.closedAssistantTurnText(finalDecoded, endTag: assistantEndTag)
                        let staleNextPrompt = formattedPrompt + assistantTurnText + continuationSeparator + toolResponseTurn
                        // tools_load/tools_unload may have changed the registry THIS step;
                        // the spliced ids carry the prompt's OLD tools block, so when the
                        // section changes the continuation must re-encode (full re-prefill)
                        // rather than splice from the stale tokens.
                        let nextPrompt = self.refreshingLoadedToolsSection(
                            inPrompt: staleNextPrompt,
                            mode: turnMode,
                            sessionId: turnSessionId
                        )
                        let toolsSectionChanged = (nextPrompt != staleNextPrompt)
                        let splicedTokens = self.buildSplicedContinuationTokens(
                            basePromptTokens: promptTokenIds,
                            generatedTokenIds: generatedTokenIds,
                            turnText: finalDecoded,
                            endTag: assistantEndTag,
                            suffix: continuationSeparator + toolResponseTurn,
                            encode: { try tokenizer.encode(text: $0) }
                        )
                        await MainActor.run {
                            guard !Task.isCancelled, self.ownsTurn(sessionId: turnSessionId, generationId: myGenerationId) else { return }
                            let nextAssistantMsgId = UUID()
                            if let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }) {
                                if let mId = messageId, let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == mId }) {
                                    self.sessions[sIdx].messages[mIdx].isThinking = false
                                    self.sessions[sIdx].messages[mIdx].prefillStatus = nil
                                }
                                let nextMsg = ChatMessage(
                                    id: nextAssistantMsgId,
                                    role: .assistant,
                                    content: "",
                                    thinkingContent: nil,
                                    isThinking: thinkingEnabled
                                )
                                self.sessions[sIdx].messages.append(nextMsg)
                            }
                            self.startAutoregressiveGeneration(
                                customPrompt: nextPrompt,
                                promptTokens: toolsSectionChanged ? nil : splicedTokens,
                                images: nextTurnImages,
                                carriedImageSpans: promptImageSpans,
                                sessionId: turnSessionId,
                                messageId: nextAssistantMsgId,
                                agentStep: agentStep + 1,
                                relayedReports: relayResponses,
                                preflightContinuationSuffix: nextSuffix
                            )
                        }
                        return
                    } else {
                        // All steps finished or complete tool called. If the search loop guard
                        // hard-stopped the run — or any loop guard tripped (the shared
                        // `tripReason` rule: failures without progress, a repeated failing
                        // call, empty arguments) — give the model one final synthesis turn
                        // with tool calling disabled so it actually answers instead of
                        // spinning.
                        //
                        // The COUNTS and the guard action are this turn's own; only
                        // the LIMITS are harness settings, which is why the read is
                        // still on the main actor.
                        let (shouldForceSynthesis, escalateToSynthesis) = await MainActor.run {
                            let harness = AgentHarness.shared
                            let state = self.turns.guardState(
                                for: turnSessionId,
                                generationId: myGenerationId
                            )
                            return (
                                state.lastSearchGuardAction == .forceSynthesis,
                                state.tripReason(limits: harness.loopGuardLimits) != nil
                            )
                        }
                        if (shouldForceSynthesis || escalateToSynthesis) && !ranCompleteTool {
                            let endTag = ChatPromptFormatter.assistantTurnSeal(forRawDecodedTurn: finalDecoded, modelConfig: turnModelConfig, promptDialect: CompletionEngine.shared.promptDialect)
                            let assistantTurnText = self.closedAssistantTurnText(finalDecoded, endTag: endTag)
                            // The results are framed exactly as the continuation above
                            // frames them. Appending them bare put raw result text
                            // outside any message block on Inkling 2 and outside the
                            // `tool▁output` pair on DeepSeek V4.1, and the directive
                            // that follows would then be read as part of the tool's
                            // own payload rather than as a new message.
                            let synthesisToolSuffix: String
                            // The pictures those results carry travel with them
                            // here too: the suffix is appended to the SAME prompt
                            // the continuation above would have extended, so a
                            // placeholder count that disagreed with the image list
                            // would refuse the synthesis turn.
                            let synthesisDecodedImages = decodedToolImages(toolResponseImages)
                            let synthesisImages = images + synthesisDecodedImages.flatMap { $0 }
                            if toolResponses.isEmpty {
                                synthesisToolSuffix = "\n"
                            } else {
                                do {
                                    let (toolTurn, toolSeparator) = try framedToolResponses(
                                        toolResponses, decodedImages: synthesisDecodedImages
                                    )
                                    synthesisToolSuffix = toolSeparator + toolTurn
                                } catch {
                                    await MainActor.run {
                                        guard self.ownsTurn(sessionId: turnSessionId, generationId: myGenerationId) else { return }
                                        self.endTurn(turnSessionId)
                                        self.showStatus(
                                            "⚠️ Could not build the tool result turn: \(error)",
                                            sessionId: turnSessionId
                                        )
                                    }
                                    return
                                }
                            }
                            let synthesisDirective = await MainActor.run {
                                ChatPromptFormatter.harnessInstructionSuffix(
                                    """
                                    IMPORTANT: All tool use is now DISABLED for this task. You consumed your search budget by repeatedly searching, or your recent tool calls carried empty arguments or failed outright (a bad path, a missing binary) and could not advance the task. The run was forcibly ended to protect the conversation from looping.
                                    Using ONLY the search results and tool outputs already shown above in this conversation — plus your own knowledge — now write your complete, self-contained final answer to the user's original question.
                                    Do not emit any tool calls. Do not search again. Just answer.
                                    """,
                                    modelConfig: turnModelConfig,
                                    in: .afterSealedTurn
                                )
                            }
                            let staleSynthesisPrompt = formattedPrompt + assistantTurnText + synthesisToolSuffix + synthesisDirective
                            let synthesisPrompt = self.refreshingLoadedToolsSection(
                                inPrompt: staleSynthesisPrompt,
                                mode: turnMode,
                                sessionId: turnSessionId
                            )
                            let synthesisToolsChanged = (synthesisPrompt != staleSynthesisPrompt)
                            let splicedTokens = self.buildSplicedContinuationTokens(
                                basePromptTokens: promptTokenIds,
                                generatedTokenIds: generatedTokenIds,
                                turnText: finalDecoded,
                                endTag: endTag,
                                suffix: synthesisToolSuffix + synthesisDirective,
                                encode: { try tokenizer.encode(text: $0) }
                            )
                            await MainActor.run {
                                guard !Task.isCancelled, self.ownsTurn(sessionId: turnSessionId, generationId: myGenerationId) else { return }
                                let synthesisMsgId = UUID()
                                if let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }) {
                                    if let mId = messageId, let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == mId }) {
                                        self.sessions[sIdx].messages[mIdx].isThinking = false
                                        self.sessions[sIdx].messages[mIdx].prefillStatus = nil
                                    }
                                    let synthMsg = ChatMessage(
                                        id: synthesisMsgId,
                                        role: .assistant,
                                        content: "",
                                        thinkingContent: nil,
                                        isThinking: thinkingEnabled
                                    )
                                    self.sessions[sIdx].messages.append(synthMsg)
                                }
                                self.showStatus("🛡️ Tool loop guard hit — forcing final answer...", sessionId: turnSessionId)
                                self.startAutoregressiveGeneration(
                                    customPrompt: synthesisPrompt,
                                    promptTokens: synthesisToolsChanged ? nil : splicedTokens,
                                    images: synthesisImages,
                                    carriedImageSpans: promptImageSpans,
                                    sessionId: turnSessionId,
                                    messageId: synthesisMsgId,
                                    agentStep: agentStep + 1,
                                    forceSynthesis: true,
                                    // Pass ONLY `synthesisDirective`: the step's
                                    // tool outputs are already stored on
                                    // `msg.toolCalls[i].output` and re-rendered
                                    // into `renderLocalWeightsPrompt`'s base
                                    // prompt. Passing `synthesisToolSuffix` too
                                    // duplicated every tool result AND embedded
                                    // an assistant opener inside a directive.
                                    preflightContinuationSuffix: LocalContinuationSuffix.directive(
                                        synthesisDirective
                                    )
                                )
                            }
                            return
                        }

                        // Result-delivery relay: the run is ending, but this session still has
                        // completed subagents whose final reports never reached the conversation
                        // (e.g. the model spawned a background subagent and then stopped without
                        // polling). Wait briefly for in-flight subagents, then inject their
                        // reports and run ONE tools-disabled turn so the coordinator presents
                        // them to the user instead of dropping them.
                        if !ranCompleteTool {
                            await self.awaitSessionSubagents(sessionId: turnSessionId, timeout: 120)
                            // The wait above can last two minutes. A Stop (or a
                            // replacement send that took the generation) during
                            // it must win: relaunching here generated into a
                            // conversation the operator had stopped.
                            guard !Task.isCancelled else { return }
                            let stillOwnsGeneration = await MainActor.run {
                                self.ownsTurn(sessionId: turnSessionId, generationId: myGenerationId)
                            }
                            guard stillOwnsGeneration else { return }
                            // Same rule as the mid-run relay: delivered only
                            // once the relay turn launches.
                            let pendingRelay = await self.gatherCompletedSubagentRelayResponses(
                                forSession: turnSessionId,
                                contextWindow: turnLocalContextWindow
                            )
                            if !pendingRelay.isEmpty {
                                let endTag = ChatPromptFormatter.assistantTurnSeal(forRawDecodedTurn: finalDecoded, modelConfig: turnModelConfig, promptDialect: CompletionEngine.shared.promptDialect)
                                let assistantTurnText = self.closedAssistantTurnText(finalDecoded, endTag: endTag)
                                let relayContext = pendingRelay.joined(separator: "\n\n")
                                let relayDirective = await MainActor.run {
                                    ChatPromptFormatter.harnessInstructionSuffix(
                                        """
                                        A delegated subagent has finished its work. Its final report is below. You are the coordinator: the user only talks to you, and you are responsible for presenting subagent results.
                                        Using the report below, write your complete final answer to the user's original question NOW. Do not emit any tool calls.

                                        \(relayContext)
                                        """,
                                        modelConfig: turnModelConfig,
                                        in: .afterSealedTurn
                                    )
                                }
                                let relayPrompt = formattedPrompt + assistantTurnText + relayDirective
                                let splicedTokens = self.buildSplicedContinuationTokens(
                                    basePromptTokens: promptTokenIds,
                                    generatedTokenIds: generatedTokenIds,
                                    turnText: finalDecoded,
                                    endTag: endTag,
                                    suffix: relayDirective,
                                    encode: { try tokenizer.encode(text: $0) }
                                )
                                await MainActor.run {
                                    // The splice above is another suspension.
                                    // Re-check at the launch itself, so a Stop
                                    // that lands during it cannot append an
                                    // empty relay turn to a stopped generation.
                                    guard !Task.isCancelled,
                                          self.ownsTurn(sessionId: turnSessionId, generationId: myGenerationId) else { return }
                                    let relayMsgId = UUID()
                                    if let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }) {
                                        let relayMsg = ChatMessage(
                                            id: relayMsgId,
                                            role: .assistant,
                                            content: "",
                                            thinkingContent: nil,
                                            isThinking: thinkingEnabled
                                        )
                                        self.sessions[sIdx].messages.append(relayMsg)
                                    }
                                    self.showStatus("📨 Subagent report ready — relaying results to user...")
                                    self.startAutoregressiveGeneration(
                                        customPrompt: relayPrompt,
                                        promptTokens: splicedTokens,
                                        images: images,
                                        carriedImageSpans: promptImageSpans,
                                        sessionId: turnSessionId,
                                        messageId: relayMsgId,
                                        agentStep: agentStep + 1,
                                        forceSynthesis: true,
                                        relayedReports: pendingRelay,
                                        preflightContinuationSuffix: LocalContinuationSuffix.directive(
                                            relayDirective
                                        )
                                    )
                                }
                                return
                            }
                        }

                        await MainActor.run {
                            // The last step's tool execution is the final place
                            // this task can lose its turn: a send admitted while
                            // it ran minted a REPLACEMENT record, and `endTurn`
                            // removes whatever record stands. Ending it here
                            // deleted the live turn's record — Stop no longer
                            // reached it and the send gate opened under it.
                            //
                            // Every sibling terminator in this file guards this;
                            // this one did not, because a `ranCompleteTool` run
                            // skips the subagent wait whose own `stillOwnsGeneration`
                            // re-check would otherwise have caught it. The
                            // forward-pass terminator states the same rule.
                            guard self.ownsTurn(sessionId: turnSessionId, generationId: myGenerationId) else { return }
                            self.endTurn(turnSessionId)
                            if let notice = AgentStepBudget.runEndNotice(
                                anyCompleted: anyCompleted,
                                loopGuardTripped: toolFailureLoop,
                                cap: stepCap
                            ) {
                                self.showStatus(
                                    notice,
                                    sessionId: turnSessionId,
                                    // The two ✨ completion lines restate the
                                    // row's footer; the guard line names a fault
                                    // and keeps its pill. See
                                    // `AgentStepBudget.runEndNoticeNarratesTurnProgress`.
                                    narration: AgentStepBudget.runEndNoticeNarratesTurnProgress(
                                        anyCompleted: anyCompleted,
                                        loopGuardTripped: toolFailureLoop
                                    )
                                )
                            }
                            self.dequeueAndRunNextPromptIfNeeded(sessionId: turnSessionId)
                        }
                        return
                    }
                } else if AgentStepBudget.allowsAnotherStep(step: agentStep, cap: self.agentStepCap)
                    && gestureSplit.skipNotices.isEmpty
                    && AgentHarness.shared.hasToolCallMarkup(
                        in: finalDecoded,
                        isNemoChonkModel: turnModelConfig?.isNemoChonkModel == true
                    ) {
                    // The model attempted a tool call that the parser could not turn into
                    // a usable call: a call abandoned mid-stream (opener without a closer),
                    // a wrong dialect, or a body with no usable parameter. The parser drops
                    // such fragments silently, so without this branch the turn simply ends
                    // and the intended action never runs. This must apply at EVERY agent
                    // step, not just the first: observed a run that stopped dead at step 3
                    // after the model emitted another malformed call, because the recovery
                    // was gated to `agentStep == 0`. Gesture calls (intentional end signals)
                    // are parsed, so they never reach this branch.
                    if Task.isCancelled {
                        await MainActor.run {
                            guard self.ownsTurn(sessionId: turnSessionId, generationId: myGenerationId) else { return }
                            self.endTurn(turnSessionId)
                            self.showStatus("⏹ Generation stopped by user.", sessionId: turnSessionId)
                        }
                        return
                    }

                    let continuationTurn: String
                    if turnModelConfig?.isLingModel == true {
                        // Ling keeps its own frame, so its separator stays here.
                        continuationTurn = "\n" + AgentHarness.shared.formatLingTruncatedToolCallTurn(
                            thinkingEnabled: thinkingEnabled
                        )
                    } else {
                        continuationTurn = ChatPromptFormatter.harnessInstructionSuffix(
                            AgentHarness.truncatedToolCallInstruction(modelConfig: turnModelConfig),
                            modelConfig: turnModelConfig,
                            in: .insideAssistantTurn,
                            thinkingEnabled: thinkingEnabled
                        )
                    }
                    let endTag = ChatPromptFormatter.assistantTurnSeal(forRawDecodedTurn: finalDecoded, modelConfig: turnModelConfig, promptDialect: CompletionEngine.shared.promptDialect)
                    let assistantTurnText = self.closedAssistantTurnText(finalDecoded, endTag: endTag)
                    // The suffix carries its own separator: this family's template
                    // writes no whitespace between messages, ChatML wants one newline.
                    let nextPrompt = formattedPrompt + assistantTurnText + continuationTurn
                    let splicedTokens = self.buildSplicedContinuationTokens(
                        basePromptTokens: promptTokenIds,
                        generatedTokenIds: generatedTokenIds,
                        turnText: finalDecoded,
                        endTag: endTag,
                        suffix: continuationTurn,
                        encode: { try tokenizer.encode(text: $0) }
                    )
                    await MainActor.run {
                        guard !Task.isCancelled, self.ownsTurn(sessionId: turnSessionId, generationId: myGenerationId) else { return }
                        let nextAssistantMsgId = UUID()
                        if let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }) {
                            if let mId = messageId, let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == mId }) {
                                self.sessions[sIdx].messages[mIdx].isThinking = false
                                self.sessions[sIdx].messages[mIdx].prefillStatus = nil
                            }
                            let nextMsg = ChatMessage(
                                id: nextAssistantMsgId,
                                role: .assistant,
                                content: "",
                                thinkingContent: nil,
                                isThinking: thinkingEnabled
                            )
                            self.sessions[sIdx].messages.append(nextMsg)
                        }
                        self.showStatus("⚠️ Tool call was cut off — asking the model to re-emit it...", sessionId: turnSessionId)
                        self.startAutoregressiveGeneration(
                            customPrompt: nextPrompt,
                            promptTokens: splicedTokens,
                            images: images,
                            carriedImageSpans: promptImageSpans,
                            sessionId: turnSessionId,
                            messageId: nextAssistantMsgId,
                            agentStep: agentStep + 1,
                            preflightContinuationSuffix: LocalContinuationSuffix.directive(
                                continuationTurn
                            )
                        )
                    }
                    return
                } else if agentStep == 0
                    && AgentStepBudget.allowsAnotherStep(step: agentStep, cap: self.agentStepCap)
                    && AgentHarness.shared.detectUncalledActionIntent(content: finalResp, thinking: finalThink) {
                    if Task.isCancelled {
                        await MainActor.run {
                            guard self.ownsTurn(sessionId: turnSessionId, generationId: myGenerationId) else { return }
                            self.endTurn(turnSessionId)
                            self.showStatus("⏹ Generation stopped by user.", sessionId: turnSessionId)
                        }
                        return
                    }

                    let continuationTurn: String
                    if turnModelConfig?.isLingModel == true {
                        // Ling keeps its own frame, so its separator stays here.
                        continuationTurn = "\n" + AgentHarness.shared.formatLingActionContinuationTurn(
                            thinkingEnabled: thinkingEnabled
                        )
                    } else {
                        continuationTurn = ChatPromptFormatter.harnessInstructionSuffix(
                            AgentHarness.actionContinuationInstruction(modelConfig: turnModelConfig),
                            modelConfig: turnModelConfig,
                            in: .insideAssistantTurn,
                            thinkingEnabled: thinkingEnabled
                        )
                    }
                    let endTag = ChatPromptFormatter.assistantTurnSeal(forRawDecodedTurn: finalDecoded, modelConfig: turnModelConfig, promptDialect: CompletionEngine.shared.promptDialect)
                    let assistantTurnText = self.closedAssistantTurnText(finalDecoded, endTag: endTag)
                    // The suffix carries its own separator: this family's template
                    // writes no whitespace between messages, ChatML wants one newline.
                    let nextPrompt = formattedPrompt + assistantTurnText + continuationTurn
                    let splicedTokens = self.buildSplicedContinuationTokens(
                        basePromptTokens: promptTokenIds,
                        generatedTokenIds: generatedTokenIds,
                        turnText: finalDecoded,
                        endTag: endTag,
                        suffix: continuationTurn,
                        encode: { try tokenizer.encode(text: $0) }
                    )
                    await MainActor.run {
                        guard !Task.isCancelled, self.ownsTurn(sessionId: turnSessionId, generationId: myGenerationId) else { return }
                        let nextAssistantMsgId = UUID()
                        if let sIdx = self.sessions.firstIndex(where: { $0.id == turnSessionId }) {
                            if let mId = messageId, let mIdx = self.sessions[sIdx].messages.firstIndex(where: { $0.id == mId }) {
                                self.sessions[sIdx].messages[mIdx].isThinking = false
                                self.sessions[sIdx].messages[mIdx].prefillStatus = nil
                            }
                            let nextMsg = ChatMessage(
                                id: nextAssistantMsgId,
                                role: .assistant,
                                content: "",
                                thinkingContent: nil,
                                isThinking: thinkingEnabled
                            )
                            self.sessions[sIdx].messages.append(nextMsg)
                        }
                        self.startAutoregressiveGeneration(
                            customPrompt: nextPrompt,
                            promptTokens: splicedTokens,
                            images: images,
                            carriedImageSpans: promptImageSpans,
                            sessionId: turnSessionId,
                            messageId: nextAssistantMsgId,
                            agentStep: agentStep + 1,
                            preflightContinuationSuffix: LocalContinuationSuffix.directive(
                                continuationTurn
                            )
                        )
                    }
                    return
                }
            }

        }
        // Registered synchronously, right after creation: a `Task` body is not
        // entered until it runs, so the handle is on the record before the loop's
        // first MainActor hop can read it. Without it the turn would be
        // unownable for one hop — long enough for a Stop to miss it, and for the
        // teardown paths to await nothing.
        turns.setTask(generationTask, for: turnSessionId)
        return true
    }

    private func updatePagingStats() {
        self.currentRssGB = WorkingSetManager.shared.effectiveResidentMemoryGB
        self.residentExpertCount = WorkingSetManager.shared.residentExpertsCount
        self.totalExpertCount = WorkingSetManager.shared.totalExpertKeysCount
        self.cacheHitRate = WorkingSetManager.shared.cacheHitRatePercent
        self.lastPagingLatencyMs = WorkingSetManager.shared.currentPagingLatencyMs
    }

    private func applyMemoryBudget(_ mode: MemoryBudgetMode) {
        guard let summary = summary else { return }
        WorkingSetManager.shared.setBudgetMode(mode: mode, shardBuffers: shardBuffers, summary: summary)
        updatePagingStats()
        pagingStatusMessage = "⚡ Budget updated: \(mode.rawValue)"
    }

    private func flushExpertCache() {
        WorkingSetManager.shared.flushAllExperts(shardBuffers: shardBuffers)
        updatePagingStats()
        pagingStatusMessage = "🧹 Expert cache flushed (MADV_DONTNEED)"
    }

    private func preFaultAllWeights() {
        guard let summary = summary else { return }
        WorkingSetManager.shared.preFaultAll(shardBuffers: shardBuffers, summary: summary)
        updatePagingStats()
        pagingStatusMessage = "🚀 All weights pre-faulted into RAM"
    }

    private func applyMemoryExecutionMode(_ mode: MemoryExecutionMode) {
        guard let summary = summary else { return }
        let mappedGB = summary.sizeGb
        let eff = mode.resolveEffectiveMode(modelFootprintGB: mappedGB)
        if eff == .residentRAM {
            pagingStatusMessage = "⚡ Priming resident weights into RAM..."
            DispatchQueue.global(qos: .userInitiated).async {
                WorkingSetManager.shared.preFaultAll(shardBuffers: self.shardBuffers, summary: summary)
                Task { @MainActor in
                    self.pagingStatusMessage = "⚡ Operating in Full RAM Resident Mode (Zero Disk Paging)"
                    self.updatePagingStats()
                    self.syncSettingsWindowIfNeeded()
                }
            }
        } else {
            let dirUrl: URL? = activeLoadedModelPath != nil ? {
                let p = activeLoadedModelPath!
                var isD: ObjCBool = false
                FileManager.default.fileExists(atPath: p, isDirectory: &isD)
                return isD.boolValue ? URL(fileURLWithPath: p) : URL(fileURLWithPath: p).deletingLastPathComponent()
            }() : nil
            WorkingSetManager.shared.initialize(summary: summary, shardBuffers: shardBuffers, mode: memoryBudgetMode)
            pagingStatusMessage = "🌊 Operating in Dynamic SSD Streaming Mode"
            updatePagingStats()
            syncSettingsWindowIfNeeded()
        }
    }

    private func applyMemoryBudgetMode(_ budget: MemoryBudgetMode) {
        applyMemoryBudget(budget)
        syncSettingsWindowIfNeeded()
    }

    /// Stops any running generation and waits for its teardown before shared model
    /// state is touched. A cancelled generation may still be inside a kernel
    /// dispatch whose mmaps are unmapped when the old engine releases, and a load
    /// closes the shared expert file descriptors and re-initializes the working
    /// set. `switchModel` performs this dance for its callers, but direct loads
    /// (the selected-session fallback, the open-panel loader) reach the load task
    /// without it, so the coordination lives here too. A no-op when idle.
    private func awaitGenerationTeardown() async {
        // The ENGINE's turn, not "whatever is generating": a load resets this
        // engine's buffers and mappings, and a cloud turn shares none of them.
        stopEngineTurn()
        // The engine's compute task can outlive the consumer relay task while
        // it unwinds cooperatively at a layer boundary; loads must wait it out.
        //
        // Bounded, and with a background holder stopped rather than waited on:
        // a subagent run may hold the engine for its whole wall-clock budget
        // (the 86,400 s clamp), so an operator who switched models could sit
        // behind a spinner for a day with nothing to click. A load is an
        // operator action and a background turn is the one class it may
        // preempt, so: a short wait for a turn that will finish on its own
        // (a chat step, a server request), then a BY-TOKEN stop of a background
        // one, then a bounded drain. If something unpreemptable still holds the
        // slot, `reserveTurnSlot` below answers "engine busy" and the load
        // refuses with a message instead of hanging.
        if !(await CompletionEngine.shared.awaitIdle(boundedBy: 10)) {
            if let backgroundTurn = CompletionEngine.shared.activeBackgroundTurnToken {
                metalStatus = "⏸ Stopping a background subagent so the model can load…"
                await AgentScheduler.shared.preemptLocalRuns()
                _ = CompletionEngine.shared.cancelBackgroundTurn(token: backgroundTurn)
            }
            _ = await CompletionEngine.shared.awaitIdle(boundedBy: 60)
        }
        if let teardown = generationTeardownTask {
            await teardown.value
            // A generation may have started while we waited: stop it and wait for
            // that teardown too, since the load resets the buffers it uses.
            stopEngineTurn()
            if let next = generationTeardownTask {
                await next.value
            }
        }
    }

    /// Starts loading a model's engine, summary, and Metal buffers. Returns the
    /// load task so callers that must run against the new model can await the
    /// specific load instead of racing it; UI callers ignore the result.
    @discardableResult
    private func loadAndBridgeToMetal(
        filePath: String,
        onRefusal: (@MainActor () -> Void)? = nil
    ) -> Task<Void, Never> {
        // A load replaces the engine's weights: no pre-flight compaction
        // started on the outgoing checkpoint may relaunch into the new one.
        cancelLocalContextPreflights()
        // A load request for the system-model sentinel (a session restore racing
        // the registry scan, or a raw path hand-off) must not attempt to mmap a
        // fake path: activate the on-device backend directly instead.
        if filePath == AppleFoundationModelService.modelPath {
            return coordinateAppleFoundationModelActivation(of: AppleFoundationModelService.makeDiscoveredModel(), sessionId: nil)
        }
        // Same rule for a cloud sentinel: a session restore racing the
        // registry scan must activate the provider backend, never mmap a fake
        // path. The entry is rebuilt ad hoc from the path when the registered
        // list no longer holds it.
        if let resolved = CloudModelAddress.parsePath(filePath) {
            let entry = CloudModelRegistry.adHocDiscoveredModel(
                provider: resolved.provider,
                providerModelId: resolved.providerModelId
            )
            return coordinateCloudModelActivation(of: entry, sessionId: nil)
        }
        self.isLoadingModel = true
        self.metalStatus = "⏳ Loading model engine & zero-copy weights..."

        // Tag this request and chain it onto the previous load: a stale load must
        // never install its engine over a newer one, and two loads must never
        // mutate the shared engine/buffer state concurrently.
        modelLoadToken &+= 1
        let token = modelLoadToken
        let previousLoad = modelLoadTask

        let memoryExecutionMode = self.memoryExecutionMode
        let memoryBudgetMode = self.memoryBudgetMode
        let shouldPinBackbone = pinBackboneWeights

        let loadTask = Task.detached(priority: .userInitiated) {
            await previousLoad?.value
            // If a newer load was requested while we waited, skip this stale
            // request entirely instead of mutating shared state under it.
            let isStale = await MainActor.run { self.modelLoadToken != token }
            if isStale { return }
            // A generation may still be using the shared engine, buffers, and
            // expert descriptors that this load is about to replace. SwitchModel
            // waits the generation out before loading; direct callers reach this
            // task without it, so stop and await any generation here too.
            await self.awaitGenerationTeardown()
            // ...and then HOLD the generation slot for the rest of the load. Waiting
            // a turn out only covers the turn that was running: `configure` below
            // replaces the shard buffers and retires the DeepSeek runtime, so a turn
            // that started in between would be computing on mappings that no longer
            // exist. The slot is the one thing both callers check, so the load takes
            // it and gives it back once the new engine is installed.
            let swapClaim = CompletionEngine.shared.reserveTurnSlot()
            // A load that lost the claim race must NOT proceed on a nil claim.
            // The other claimant is most often a live subagent step (the PR's
            // scheduler claims per step, so the awaitIdle→reserve gap above
            // can lose to one), and proceeding anyway is what swaps the shard
            // buffers under a turn that is computing on them. Refuse the load:
            // the operator can retry once the run finishes, and a superseded
            // token makes chained loads heal past the refusal.
            guard let swapClaim else {
                await MainActor.run {
                    guard self.modelLoadToken == token else { return }
                    self.metalStatus = "⚠️ Engine busy: a turn or subagent run is using it. Load the model again once it finishes."
                    self.isLoadingModel = false
                    // The switch published this model's identity before the
                    // load had an engine. A refusal must not leave the
                    // conversation rendering (and sampling with) a model the
                    // engine is not serving.
                    onRefusal?()
                }
                return
            }
            defer { swapClaim.release() }
            // The wait can be long: a newer load may have superseded this one, in
            // which case it must not touch the shared state the newer one owns.
            let superseded = await MainActor.run { self.modelLoadToken != token }
            if superseded { return }
            // Drop file descriptors cached from a previously loaded model; they are
            // keyed by layerIndex only, so a new model with the same layer numbering
            // would otherwise pread the old model's packed expert files.
            ExpertIOThreadPool.shared.closeAllLayerFDs()
            do {
                guard let device = MTLCreateSystemDefaultDevice() else {
                    await MainActor.run {
                        guard self.modelLoadToken == token else { return }
                        self.metalStatus = "❌ Failed to initialize Metal GPU."
                        self.isLoadingModel = false
                    }
                    return
                }

                // Attempt to load and parse HuggingFace config.json if present
                let fileUrl = URL(fileURLWithPath: filePath)
                var isDir: ObjCBool = false
                FileManager.default.fileExists(atPath: filePath, isDirectory: &isDir)
                let dirUrl = isDir.boolValue ? fileUrl : fileUrl.deletingLastPathComponent()

                // A dense repack is one contiguous blob, and its weights are only
                // reachable if they can be mapped as MTLBuffers on THIS GPU. The
                // device has to be known before the engine is built for that check
                // to mean anything: the engine prefers the repack, and discovering
                // the limit afterwards leaves a model that "loads" and then throws
                // "weight tensor not found" the first time a packed projection runs.
                if DenseRepacker.setAsideRepackIfUnusable(dir: dirUrl, maxBufferLength: UInt64(device.maxBufferLength)) {
                    print("⚠️ [Dense] the quantized blob cannot be mapped on this GPU. Falling back to the checkpoint's safetensors shards.")
                }

                let loadedEngine = try DynaMoeEngine(filePath: filePath)
                var loadedSummary = try loadedEngine.getSummary()

                let cfg = ModelConfig.load(from: dirUrl)
                let arch = cfg?.resolveArchitectureType(summary: loadedSummary) ?? (loadedSummary.maxExpertId > 0 ? .hybridSsmMoe : .denseTransformer)

                // Auto-load the model directory's tokenizer. Hugging Face
                // checkpoints ship `tokenizer.json`; Mistral's consolidated
                // snapshots ship `tekken.json` instead, which is a different
                // format with its own id space and needs the tekken
                // constructor rather than the Hugging Face one.
                let tokUrl = dirUrl.appendingPathComponent("tokenizer.json")
                let tekkenUrl = dirUrl.appendingPathComponent("tekken.json")
                let tok: DynaMoeTokenizer?
                if FileManager.default.fileExists(atPath: tokUrl.path) {
                    tok = try? DynaMoeTokenizer(tokenizerPath: tokUrl.path)
                } else if FileManager.default.fileExists(atPath: tekkenUrl.path) {
                    tok = try? DynaMoeTokenizer.newTekken(tekkenPath: tekkenUrl.path)
                } else {
                    tok = nil
                }
                
                // Map every shard into Metal zero-copy space
                // Large models (e.g. Gemma 4's 46 GB shard) can exceed the device's
                // maxBufferLength, which is far below the shard size. Split any such
                // shard into per-buffer segments, remapping tensor offsets so the
                // rest of the engine keeps addressing tensors by (shardIndex, offset).
                let unsegmentedSummary = loadedSummary
                loadedSummary = try InferenceEngine.segmentShardsForMetal(
                    loadedSummary,
                    maxBufferLength: UInt64(device.maxBufferLength),
                    coalescesExpertBanks: arch == .inkling2Mini
                )
                // Where each segment starts inside its file. A reader that opens
                // the file itself (the expert arena) addresses it with these;
                // without them a segmented model reads the wrong bytes silently.
                let shardFileOrigins = InferenceEngine.shardFileOrigins(
                    original: unsegmentedSummary, segmented: loadedSummary
                )
                var buffers: [UInt32: MTLBuffer] = [:]
                var mappedGB: Double = 0.0
                
                for shard in loadedSummary.shards {
                    let address = UInt(shard.baseAddress)
                    guard let pointer = UnsafeMutableRawPointer(bitPattern: address) else { continue }
                    let length = Int(shard.length)
                    guard length > 0 else {
                        print("ℹ️ [Metal] Skipping zero-length shard #\(shard.index) (\(shard.filename)).")
                        continue
                    }
                    guard length <= Int(device.maxBufferLength) else {
                        print("⚠️ [Metal Warning] Shard #\(shard.index) (\(shard.filename)) size \(Double(length) / (1024*1024*1024)) GB exceeds device maxBufferLength (\(Double(device.maxBufferLength) / (1024*1024*1024)) GB). Skipping single-buffer mapping.")
                        continue
                    }
                    
                    if let buffer = device.makeBuffer(bytesNoCopy: pointer, length: length, options: .storageModeShared, deallocator: nil) {
                        buffers[shard.index] = buffer
                        mappedGB += Double(length) / (1024.0 * 1024.0 * 1024.0)
                    } else {
                        print("⚠️ [Metal Warning] Failed to map shard #\(shard.index) (\(shard.filename), \(String(format: "%.2f", Double(length) / 1073741824.0)) GB) as a zero-copy buffer. Tensors in this segment will be unavailable.")
                    }
                }

                // A segment with no buffer leaves its tensors unreadable, and that
                // only surfaces later as "weight tensor not found" inside whatever
                // dispatch touches one first, with no mention of the segment. Say
                // so here, where the shard is still known. Shards with no address
                // are not attempted (the loop skips them the same way) so they are
                // not counted.
                let mappable = loadedSummary.shards.filter { $0.length > 0 && $0.baseAddress != 0 }
                if buffers.count < mappable.count {
                    let missing = mappable.filter { buffers[$0.index] == nil }.map { $0.filename }
                    throw NSError(
                        domain: "DynaMoE.ModelLoad",
                        code: 2,
                        userInfo: [NSLocalizedDescriptionKey:
                            "\(missing.count) weight segment(s) could not be mapped on this GPU (\(missing.prefix(3).joined(separator: ", "))). "
                                + "A zero-copy buffer is limited to \(String(format: "%.1f", Double(device.maxBufferLength) / 1073741824.0)) GB per segment."]
                    )
                }

                // Hoisted so the guarded install below can exclude the pinned backbone
                // when it adopts the shard registry.
                var pinnedShardIndex: UInt32? = nil
                let isFlashMoE = ExpertRepacker.isPackedFormat(dir: dirUrl)
                if isFlashMoE {
                    ExpertIOThreadPool.shared.initialize(numThreads: 8)

                    // FlashMoE backbone pinning: the invariant weights (model_weights.bin —
                    // every layer's q/k/v/o/GDN projections, norms, lm_head, embeddings) are
                    // read by the GPU on EVERY token. Serving them from the file-backed mmap
                    // re-faults them at ~0.065-2.5 GB/s whenever GPU work on other buffers
                    // unwires the mappings (measured collapse to ~0.3 tok/s on 16 GB). Pread
                    // the file once into an anonymous .storageModeShared buffer so all
                    // backbone reads become resident DRAM traffic (~68 GB/s).
                    if shouldPinBackbone,
                       let shard0 = loadedSummary.shards.first(where: { $0.filename == "model_weights.bin" }) {
                        let length = Int(shard0.length)
                        if length > 0, length <= Int(device.maxBufferLength),
                           let (pinned, reusedPin) = BackbonePinPool.shared.acquire(device: device, length: length) {
                            let pinPath = dirUrl.appendingPathComponent("model_weights.bin")
                            let fd = open(pinPath.path, O_RDONLY | O_CLOEXEC)
                            if fd >= 0 {
                                await MainActor.run {
                                    guard self.modelLoadToken == token else { return }
                                    self.metalStatus = "⚡ Pinning backbone weights (\(String(format: "%.1f", Double(length) / 1073741824.0)) GB) into RAM..."
                                }
                                let footprintBefore = getActivityMonitorFootprintGB()
                                if let elapsed = ExpertIOThreadPool.preadFileIntoBuffer(fd: fd, dst: pinned.contents(), length: length, threads: 8) {
                                    buffers[shard0.index] = pinned
                                    pinnedShardIndex = shard0.index
                                    let pinGB = Double(length) / 1073741824.0
                                    let telemetry = BackbonePinTelemetry.record(buffer: pinned)
                                    let footprintAfter = getActivityMonitorFootprintGB()
                                    print("⚡ [FlashMoE] Pinned backbone (\(String(format: "%.2f", pinGB)) GB) into anonymous GPU memory in \(String(format: "%.2f", elapsed))s\(reusedPin ? " (reused retained pin)" : " (new allocation)") — per-token mmap re-faults eliminated (pin #\(telemetry.ordinal); live pin buffers: \(telemetry.liveDistinct) = \(String(format: "%.2f", telemetry.liveDistinctGB)) GB; footprint \(String(format: "%.2f", footprintBefore)) -> \(String(format: "%.2f", footprintAfter)) GB, delta +\(String(format: "%.2f", footprintAfter - footprintBefore)))")
                                } else {
                                    print("⚠️ [FlashMoE] Backbone pinning pread incomplete — falling back to mmap path")
                                }
                                close(fd)
                            } else {
                                print("⚠️ [FlashMoE] Cannot open \(pinPath.path) for pinning (errno=\(errno)) — falling back to mmap path")
                            }
                        } else {
                            print("⚠️ [FlashMoE] Backbone pinning skipped: length \(length) invalid or exceeds maxBufferLength (\(Double(device.maxBufferLength) / 1073741824.0) GB)")
                        }
                    }
                } else {
                    WorkingSetManager.shared.initialize(summary: loadedSummary, shardBuffers: buffers, mode: memoryBudgetMode)
                    let effMode = memoryExecutionMode.resolveEffectiveMode(modelFootprintGB: mappedGB)
                    if effMode == .residentRAM {
                        WorkingSetManager.shared.preFaultAll(shardBuffers: buffers, summary: loadedSummary)
                    }
                }
                
                // Preflight opens shards and walks the tensor catalog, so run it
                // here, off the main actor: doing it inside `MainActor.run` stalls
                // the UI for every load of a multi-thousand-tensor checkpoint.
                var deepSeekReport: [String]?
                if arch == .deepSeekV41Flash,
                   let dsConfig = try? DeepSeekV41Config.decode(
                       contentsOf: dirUrl.appendingPathComponent("config.json")
                   ) {
                    deepSeekReport = DeepSeekV41LoadDiagnostics.report(
                        snapshotDir: dirUrl,
                        config: dsConfig,
                        summary: loadedSummary,
                        contextLength: min(
                            dsConfig.maxPositionEmbeddings,
                            UserDefaults.standard.object(forKey: "dynamoe_max_tokens") as? Int ?? 8_192
                        )
                    )
                }

                await MainActor.run {
                    // A newer load superseded this one; drop the result rather than
                    // replacing the requested engine with this stale one.
                    guard self.modelLoadToken == token else { return }
                    self.engine = loadedEngine
                    self.summary = loadedSummary
                    self.shardBuffers = buffers
                    // Adopt the shard registry only now that this load is the accepted
                    // one: a superseded task is dropped at the guard above and its
                    // engine's mmaps can go away behind it, so registering any earlier
                    // would leave the residency loop walking a rejected model's pointers.
                    // A pinned backbone (FlashMoE) is excluded — its anonymous pages are
                    // dirty heap that the footprint line already counts, not clean
                    // unified-cache pages.
                    var registryBuffers = buffers
                    if let pinnedIdx = pinnedShardIndex {
                        registryBuffers.removeValue(forKey: pinnedIdx)
                    }
                    WorkingSetManager.shared.registerShardMappings(registryBuffers)
                    self.modelConfig = cfg
                    self.detectedArchitecture = arch
                    // DeepSeek V4.1 is served by its own engine and cannot run on the
                    // generic decode loop, so report what the checkpoint actually looks
                    // like at load time: download completeness, tensor coverage, and
                    // where the memory goes. A half-finished download is the normal
                    // state for hours, and this is the only place a user sees it. The
                    // report itself was computed off the main actor above.
                    for line in deepSeekReport ?? [] {
                        print("🔎 [DeepSeekV41] \(line)")
                    }
                    // Do NOT restore a system prompt captured before the load here.
                    // This completion runs asynchronously AFTER switchModel has already
                    // called applyProfile, so writing back the pre-load value clobbered
                    // the active profile's prompt (UI showed Assistant while the run used
                    // the stale coder prompt). Only fill the user default if empty.
                    if self.systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        self.systemPrompt = ModelConfig.getUserDefaultSystemPrompt()
                    }
                    // Assign even when nil: a model with no tokenizer.json must
                    // clear any previous model's tokenizer rather than tokenize new
                    // prompts with the wrong vocabulary. Sends are gated on
                    // `tokenizer != nil`, so this also disables chat for such a
                    // model instead of silently mis-tokenizing.
                    self.tokenizer = tok
                    if tok != nil {
                        // New model's tokenizer: drop the grammar sampler's
                        // vocab-size-keyed token caches, which do not encode identity.
                        GrammarConstrainedSampler.shared.invalidateTokenizerCaches()
                    }
                    // A previous load's failure notice is no longer true. Retract
                    // THE ONE this path raised, not whichever notice happens to
                    // be up: a load can finish long after another chat raised an
                    // unrelated pill, and a bare `clearStatus()` wiped it.
                    if let failedId = self.loadFailureNoticeId {
                        self.clearStatus(ifIdentity: failedId)
                    }
                    self.loadFailureNoticeId = nil
                    self.activeLoadedModelPath = filePath
                    // Publish the installed model to the headless engine (chat UI
                    // and API server share this one runtime snapshot).
                    CompletionEngine.shared.configure(summary: loadedSummary, modelConfig: cfg, tokenizer: tok, shardBuffers: buffers, activeLoadedModelPath: filePath, shardFileOrigins: shardFileOrigins)
                    // `view_image` is only meaningful while a vision-capable
                    // checkpoint is loaded, and its schema is paid on every turn,
                    // so the loaded set follows the model.
                    AgentHarness.shared.syncViewImageAvailability()
                    // The engine is actually installed now; this is what
                    // `ensureModelLoaded` verifies before an async send.
                    self.installedModelPath = filePath
                    self.isLoadingModel = false

                    if isFlashMoE {
                        self.pagingStatusMessage = "⚡ Ultra-Fast Parallel POSIX Pread Streaming Active (12+ tok/s)"
                    } else {
                        let effMode = memoryExecutionMode.resolveEffectiveMode(modelFootprintGB: mappedGB)
                        if effMode == .residentRAM {
                            self.pagingStatusMessage = "⚡ Operating in Full RAM Resident Mode (Zero Disk Paging)"
                        } else {
                            self.pagingStatusMessage = "🌊 Operating in Dynamic SSD Streaming Mode"
                        }
                    }
                    self.updatePagingStats()
                    self.metalStatus = "✅ Zero-Copy Active! \(loadedSummary.shards.count) Shards Mapped (\(String(format: "%.2f", mappedGB)) GB)"
                }
            } catch {
                await MainActor.run {
                    // Only the current load may report its failure; a stale one
                    // must not clobber the engine a newer load installed.
                    guard self.modelLoadToken == token else { return }
                    // The reason belongs where the user can read it: the
                    // sidebar keeps only "Engine Load Error", which is a
                    // symptom without a cause.
                    let reason = error.localizedDescription
                    self.loadFailureNoticeId = self.showStatus("❌ Engine load failed: \(reason)")
                    self.recordLoadFailureInTranscript(reason)
                    self.summary = nil
                    self.engine = nil
                    self.shardBuffers.removeAll()
                    // Give the backbone pin back too: no model is installed, so a
                    // retained multi-GB pin would be pure waste until the next load.
                    BackbonePinPool.shared.release()
                    CompletionEngine.shared.configure(summary: nil, modelConfig: nil, tokenizer: nil, shardBuffers: [:], activeLoadedModelPath: nil)
                    AgentHarness.shared.syncViewImageAvailability()
                    // The installed model is being torn down, so drop its shard registry
                    // as well: the residency cadence would otherwise keep probing these
                    // addresses every 2 s after their mmaps are gone — and if the next
                    // load reuses the virtual addresses, mincore would report unrelated
                    // memory as shard residency.
                    WorkingSetManager.shared.releaseShardMappings()
                    // No usable engine is installed; clear the identity so an async
                    // send cannot treat a stale `activeLoadedModelPath` as ready.
                    self.installedModelPath = nil
                    self.isLoadingModel = false
                    self.metalStatus = "❌ Engine Load Error"
                }
            }
        }
        modelLoadTask = loadTask
        return loadTask
    }

    #if os(macOS)
    private func selectTokenizerWithOpenPanel() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.json, .data]
        panel.message = "Select tokenizer.json"
        panel.prompt = "Load Tokenizer"
        
        if panel.runModal() == .OK, let url = panel.url {
            loadTokenizer(filePath: url.path)
        }
    }

    private func selectModelWithOpenPanel() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.json, .data, .folder]
        panel.message = "Select Model Snapshot Folder, model_weights.bin, or model.safetensors.index.json"
        panel.prompt = "Load Model"
        
        if panel.runModal() == .OK, let url = panel.url {
            var targetPath = url.path
            if url.hasDirectoryPath {
                let indexPath = url.appendingPathComponent("model.safetensors.index.json").path
                let flashMoeJson = url.appendingPathComponent("model_weights.json").path
                let flashMoeBin = url.appendingPathComponent("model_weights.bin").path
                
                if FileManager.default.fileExists(atPath: indexPath) {
                    targetPath = indexPath
                } else if FileManager.default.fileExists(atPath: flashMoeJson) {
                    targetPath = flashMoeJson
                } else if FileManager.default.fileExists(atPath: flashMoeBin) {
                    targetPath = flashMoeBin
                }
            }
            loadAndBridgeToMetal(filePath: targetPath)
        }
    }
    #endif
}
