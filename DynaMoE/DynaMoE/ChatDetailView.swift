//
//  ChatDetailView.swift
//  DynaMoE
//

import SwiftUI
import AppKit
import ImageIO
import UniformTypeIdentifiers

// Memoization note: several views below keep parse, cleanup, or highlight
// results in a `@State`-held reference type and refresh it in place from
// `body`. That is deliberate: mutating a class property does not write
// `@State`, so it cannot trigger "modifying state during view update", while a
// struct would force a copy or an update per refresh. Do not "simplify" these
// memo types into value types.

struct ChatDetailView: View {
    @ObservedObject private var zoomManager = AppZoomManager.shared
    @Binding var session: ChatSession?
    /// Unsent input for every conversation. Reads and writes are always made
    /// for an EXPLICIT conversation id (see `ownerId`), never for "whatever is
    /// visible now": a deferred send or an image prepared off the main actor
    /// can resume after the reader has selected another chat.
    @ObservedObject var drafts: ComposerDrafts
    /// The window's keyboard surface. It carries the local key monitor, the
    /// transcript's focus anchor and the composer's text view reference; the
    /// controller is shared with `ContentView`, which owns the conversation list
    /// the chat-switching shortcut moves.
    let keyboard: ChatKeyboardController
    @ObservedObject var localModelManager: LocalModelManager = LocalModelManager.shared
    
    var isGenerating: Bool
    /// True while THIS conversation's own turn is live. The mode is the
    /// conversation's, so a neighbour's turn does not lock it — an idle chat can
    /// enter Plan Mode while another chat generates.
    var isModeChangeLocked: Bool = false
    /// True while a turn is live in THIS conversation. The working directory is
    /// resolved per turn from the session, so its lock is per session — the
    /// same rule `isModeChangeLocked` follows, for the same reason: the mode is
    /// the conversation's too, and a neighbour's turn locks neither. Two
    /// sessions can run at once, and the idle one must still be able to pick
    /// its folder and its mode.
    var isWorkingDirectoryLocked: Bool = false
    /// The progress bubble /compact is streaming its summary into, or nil.
    /// Rendering flags are scoped to this message id, never a bare
    /// "compacting" boolean, so historical bubbles keep their settled
    /// Markdown treatment while the pass runs.
    var compactionProgressMessageId: UUID? = nil
    var isStreamingOffDisk: Bool = false
    var generationSpeed: Double
    var generationTokens: Int
    var jetSpecEnabled: Bool = false
    var jetSpecMeanTau: Double = 1.0
    var jetSpecDraftAccepted: Int = 0
    var modelName: String?
    /// True when the active model emits the native Gemma tool-call dialect. Gates the
    /// Gemma-specific display cleanup so a non-Gemma answer that merely documents the
    /// `<|tool_call>` token is not truncated.
    var isGemmaDialect: Bool = false
    var tokenizer: DynaMoeTokenizer? = nil
    var activeProfile: ModelProfileType = .coder
    var onSelectProfile: ((ModelProfileType) -> Void)? = nil
    var supportsThinking: Bool = false
    var isThinkingEnabled: Bool = true
    /// Resolved graded thinking level shown as selected when
    /// `supportsThinkingLevels`; nil renders the model default (High).
    var thinkingEffort: ThinkingEffort? = nil
    /// Whether the model's chat template exposes graded thinking levels
    /// (Spark X2.6's `reasoning_effort`). When false, the plain On/Off menu shows.
    var supportsThinkingLevels: Bool = false
    /// The effort words THIS model publishes, when its family names its own
    /// ladder rather than the engine's two-level one. NemoChonk's `tekken.json`
    /// publishes `["low", "high", "max"]`, so the menu offers those words --
    /// `max` included -- instead of the engine's High/Low pair. Empty for every
    /// other family, which keeps the High/Low/Off menu.
    var modelEffortLadder: [String] = []
    /// What this CLOUD model knows about reasoning: an accepted ladder, a
    /// definite "no control", or nothing discovered yet. Never hides the
    /// control -- a cloud conversation always gets the Reasoning menu, and the
    /// three states say different things inside it.
    var cloudReasoningChoices: CloudReasoningChoices = .unknown
    /// The values this model accepts, empty when it has none.
    private var cloudReasoningOptions: [String] { cloudReasoningChoices.options }

    /// The conversation's chosen effort, in the provider's own spelling. nil
    /// renders "Default" and the request omits the field. Read through the
    /// session binding this view already owns, so the composer needs no extra
    /// callback just to store one field.
    private var cloudReasoningEffort: String? {
        session?.cloudReasoningEffort
    }

    /// The stored effort only when the current ladder still offers it. A stale
    /// value (the model's ladder changed under an old conversation) renders as
    /// Default here, and the SEND path applies the same rule through the same
    /// `CloudReasoningPolicy.offeredEffort` helper, so the two cannot disagree
    /// about which word reaches the wire.
    private var selectedCloudReasoningEffort: String? {
        CloudReasoningPolicy.offeredEffort(cloudReasoningEffort, ladder: cloudReasoningChoices.ladder)
    }

    private func setCloudReasoningEffort(_ effort: String?) {
        $session.wrappedValue?.cloudReasoningEffort = effort
    }

    /// The conversation's own word for a family that names its ladder, when the
    /// ladder still offers it. nil renders the operator's default (or the
    /// template's), and the SEND path applies the same rule through the same
    /// `NemoChonkEffort.offered` helper, so the two cannot disagree about which
    /// word reaches the prompt.
    private var selectedModelEffort: String? {
        NemoChonkEffort.offered(session?.nemoChonkEffort, ladder: modelEffortLadder)?.rawValue
    }

    private func setModelEffort(_ effort: String?) {
        onSetModelEffort?(effort)
    }

    /// The operator's machine-wide override, held to the ladder the same way a
    /// stored choice is: a word this checkpoint does not publish is not shown
    /// and does not reach the prompt.
    private var modelEffortOverride: String? {
        NemoChonkEffort.offered(
            NemoChonkEffort.overrideFromDefaults()?.rawValue, ladder: modelEffortLadder
        )?.rawValue
    }

    /// The word the menu shows as selected: the conversation's choice, else the
    /// operator's `dynamoe_nemochonk_effort` override, else the template's own
    /// default. The send path resolves the same three in the same order.
    private var effectiveModelEffort: String {
        selectedModelEffort
            ?? modelEffortOverride
            ?? NemoChonkEffort.defaultValue.rawValue
    }

    /// Whether the "Default" row is the one in force: no choice on this
    /// conversation AND no override, so the template's own default applies.
    /// Without this the override's row and Default would both check.
    private var isModelEffortDefault: Bool {
        selectedModelEffort == nil && modelEffortOverride == nil
    }

    /// The Default row's tooltip: with an override set, "Default" means the
    /// override's word rather than the template's, and the row must say so.
    private var modelEffortDefaultHelp: String {
        if let override = modelEffortOverride {
            return "No choice for this conversation: the dynamoe_nemochonk_effort override (\(override)) applies"
        }
        return "The template's own default (\(NemoChonkEffort.defaultValue.rawValue))"
    }

    /// Opens Settings on the pane that owns the control, because the selected
    /// tab is persisted app-wide now: without pinning it, "Manage Models…"
    /// could land on whatever tab was last open, possibly from a previous
    /// launch.
    private func openSettings(_ tab: SettingsTab) {
        UserDefaults.standard.set(tab.rawValue, forKey: SettingsTab.selectedDefaultsKey)
        onOpenSettings?()
    }

    /// The menu's tooltip, per state: an undiscovered ladder and a model with
    /// no control at all must not read the same, and a ladder names where it
    /// came from. That last part is what makes an option the operator did not
    /// expect explicable: a value the PROVIDER publishes, a value this build
    /// ASSUMES, and a value the operator typed are three different claims, and
    /// only the override can narrow or widen what the provider said.
    private var cloudReasoningHelp: String {
        switch cloudReasoningChoices {
        case .noControl:
            return "This provider offers no reasoning-effort control for this model, so no effort is sent; you can still type one for the model in Cloud Providers settings, and an override outranks this answer"
        case .unknown:
            return "No reasoning levels discovered yet for this model; Default omits the field so the provider decides"
        case .ladder(let ladder):
            let suffix = "; Default omits the field so the provider decides"
            switch ladder.source {
            case .override:
                return "Reasoning effort you set for this model in Settings\(suffix)"
            case .catalog:
                return "Reasoning effort the provider publishes for this model\(suffix)"
            case .probe:
                return "Reasoning effort this endpoint named when it refused one it does not accept\(suffix)"
            case .table:
                return "Reasoning effort this build ASSUMES for this model — Test & Sync confirms it\(suffix)"
            case .unknown:
                return "Reasoning effort recorded for this model\(suffix)"
            }
        }
    }

    /// Whether this CONVERSATION's backend is a cloud provider, independent of
    /// whether a ladder is known: the menu is shown for every cloud model so
    /// the control lives where the local Thinking menu does.
    ///
    /// Asked of the conversation, not of the installed backend: with local
    /// weights installed and a cloud model pinned to this chat (or the other way
    /// round) the installed backend answers for a turn this chat will never run.
    /// `CloudModelAddress.conversationUsesCloudBackend` is the same precedence
    /// the send path resolves the provider with, so the control and the wire
    /// cannot disagree about which backend this conversation is.
    private var isCloudConversation: Bool {
        CloudModelAddress.conversationUsesCloudBackend(
            modelId: session?.selectedModelId,
            modelPath: session?.selectedModelPath,
            installedIsCloud: isCloudModelActive
        )
    }
    /// Whether the active model can be sent images. Cloud models opt in per model
    /// in Settings; local weights report true only for a checkpoint that ships a
    /// vision tower, and the composer refuses an attachment for every other
    /// family rather than sending pixels that would be silently dropped.
    var supportsVision: Bool = false
    /// What the chat window is momentarily saying: a refused send, a turn
    /// outcome, a model that failed to load. The window hands it down so it is
    /// drawn in the same layer as the composer's notices, above the composer
    /// rather than on top of it.
    var windowNotice: StatusNotice? = nil
    /// The chat store cannot read or save. That is a standing condition rather
    /// than an event, so it is not a notice: it stays until the store recovers,
    /// and it is drawn at the top of the transcript rather than over the whole
    /// column, whose header controls must stay reachable for the whole session.
    var isHistoryUnavailable: Bool = false
    /// What the active model's vision tower will cost for a staged image, phrased
    /// for the chip ("about 5 s"). `nil` when the backend prices nothing, which
    /// keeps every non-local and non-vision model's chip exactly as it was.
    var visionCostLabel: ((PreparedImage) -> String?)? = nil
    var isAgentToolsEnabled: Bool = true
    var isModelLoaded: Bool = true
    var isAppleFoundationModelActive: Bool = false
    /// True when the active backend is a connected cloud provider. Cloud turns
    /// support tools through the provider's native function calling, so the
    /// tool controls stay enabled.
    var isCloudModelActive: Bool = false
    /// The context length a LOCAL weights turn will be provisioned for, or nil
    /// when the loaded checkpoint is unknown.
    ///
    /// Resolved by the window from the same plan the launch path runs
    /// (`CompletionEngine.provisionedContextLength`), so the header's percentage
    /// is the percentage of the number a prompt is actually refused against.
    /// Nil for a cloud conversation (whose window is the provider's, read by
    /// `cloudContextWindow`) and for a weights model with no loaded checkpoint.
    var localContextWindow: Int? = nil
    /// The system on-device model is the only backend still restricted to
    /// plain chat; cloud providers call tools through the API's function
    /// interface and share the local agent controls.
    private var isPlainChatOnlyBackend: Bool {
        isAppleFoundationModelActive
    }

    /// The conversation's agent surface. `nil` (every conversation that predates
    /// plan mode) is the coder.
    private var isPlanMode: Bool {
        session?.agentMode == .plan
    }

    /// The mode pill's tooltip. When a turn is live it says WHY the control is
    /// unavailable: a disabled pill still explaining what plan mode is reads as
    /// a broken toggle rather than a promise being kept.
    private var planPillHelp: String {
        if isModeChangeLocked {
            return "This chat's turn is still running — the mode can change once it finishes (⇧⌘P)."
        }
        return isPlanMode
            ? "Plan Mode is ON: DynaMoE reads and searches only, then writes an implementation plan for your approval. No file writes, shell commands, git commits or MCP tools (⇧⌘P)."
            : "Click to plan before implementing: DynaMoE reads and searches only, then proposes a plan you approve (⇧⌘P)."
    }

    /// The assistant message carrying a finished plan, when the conversation is
    /// in plan mode, the plan ended, and the user has not dismissed that plan's
    /// handoff. Derived rather than recorded so it cannot desync from whichever
    /// asynchronous path ended the turn.
    ///
    /// Gated on `!isGenerating`: the marker streams in as the LAST line of the
    /// answer, so for the rest of that same turn the bar would be on screen
    /// offering a send the app would refuse. Approving then flipped the mode and
    /// sent nothing.
    ///
    /// Searches for the last READY message rather than taking the last assistant
    /// message: the harness appends a forced-synthesis or subagent-relay reply
    /// after a plan, and keying the bar to the final message hid it while the
    /// plan card still said the plan was ready.
    ///
    /// A plan is only current until the next user turn. Once a follow-up has
    /// been sent, the older plan's handoff must not come back when that
    /// follow-up is answered without markers — "Implement the plan." would then
    /// point at a plan the conversation has already moved past. A follow-up that
    /// itself produces a plan is a NEWER ready message, so this search finds it.
    private var readyPlanMessage: ChatMessage? {
        // Short-circuit before any history scan: outside plan mode the answer is
        // always nil, and this property is read by the body on every streamed
        // chunk of every turn.
        guard isPlanMode, !isGenerating, let session else { return nil }
        return readyPlanMemo.value(
            messages: session.messages,
            dismissedPlanMessageId: dismissedPlanMessageId
        )
    }

    /// Memoizes the ready-plan search.
    ///
    /// The search runs `lastIndex(where:)` over every message and executes
    /// `PlanMarkers.anyMarkerMentioned` + `readyPresent` on each assistant
    /// message's FULL content. At 50–60k tokens that is tens of kilobytes of
    /// marker scanning per assistant message. A streaming turn does not pay it:
    /// `readyPlanMessage` is gated on `!isGenerating`, so the search never runs
    /// mid-stream. What re-runs it is every other body pass of an idle plan
    /// conversation (typing in the composer, a resize, a status notice), and
    /// the memo answers each of those without the scan. The key is the tuple
    /// that can change the answer: message count, the last message's identity
    /// and length (the only message that can grow), and the dismissed plan.
    final class ReadyPlanMemo {
        private var key: Key?
        private var cached: ChatMessage?

        struct Key: Equatable {
            var messageCount: Int
            var lastMessageId: UUID?
            var lastMessageLength: Int
            var lastMessageRole: MessageRole?
            var dismissedPlanMessageId: UUID?
        }

        func value(messages: [ChatMessage], dismissedPlanMessageId: UUID?) -> ChatMessage? {
            let last = messages.last
            let newKey = Key(
                messageCount: messages.count,
                lastMessageId: last?.id,
                lastMessageLength: (last?.content.count ?? 0) + (last?.thinkingContent?.count ?? 0),
                lastMessageRole: last?.role,
                dismissedPlanMessageId: dismissedPlanMessageId
            )
            if key == newKey { return cached }

            let found = Self.search(
                messages: messages,
                dismissedPlanMessageId: dismissedPlanMessageId
            )
            key = newKey
            cached = found
            return found
        }

        /// The search itself, split out so it can be tested without a view.
        ///
        /// A plan is only current until the next user turn: once a follow-up has
        /// been sent, an older plan's handoff must not come back when the reply
        /// carries no markers. A follow-up that produces a plan of its own is a
        /// newer ready message, so this search finds it.
        static func search(
            messages: [ChatMessage],
            dismissedPlanMessageId: UUID?
        ) -> ChatMessage? {
            guard let planIndex = messages.lastIndex(where: {
                $0.role == .assistant
                    && PlanMarkers.anyMarkerMentioned(in: $0.content)
                    && PlanMarkers.readyPresent(in: $0.content)
            }) else { return nil }
            let lastUserIndex = messages.lastIndex(where: { $0.role == .user })
            if let lastUserIndex, lastUserIndex > planIndex { return nil }
            let message = messages[planIndex]
            return dismissedPlanMessageId == message.id ? nil : message
        }
    }
    /// Send and queue both carry the conversation the composer is showing, for
    /// the same reason `onSendImmediate` does: the composer keys its draft by
    /// `ownerId`, and a send that resolved `selectedSessionId` on its own could
    /// name a different conversation than the one the draft belongs to.
    var onSendMessage: (UUID, String, [PreparedImage]) -> Bool
    var onStopGeneration: () -> Void
    var onQueuePrompt: ((UUID, String, [PreparedImage]) -> Bool)? = nil
    /// Immediate send for ONE conversation: the id travels with the text so a
    /// send that outlives the selection still runs where it was pressed.
    var onSendImmediate: ((UUID, String, [PreparedImage]) async -> Bool)? = nil
    var onRemoveQueuedPrompt: ((UUID) -> Void)? = nil
    var onSelectDiscoveredModel: ((DiscoveredModel) -> Void)? = nil
    var onOpenSettings: (() -> Void)? = nil
    /// Sets the conversation's thinking mode: enabled flag plus the graded
    /// effort (nil for plain on/off models or when disabling).
    var onSetThinking: ((Bool, ThinkingEffort?) -> Void)? = nil
    /// Sets THIS conversation's family-named effort word (NemoChonk's
    /// `low`/`high`/`max`), or nil to fall back to the operator's default.
    /// Separate from `onSetThinking` because the word is not a `ThinkingEffort`:
    /// the engine's enum has two levels and this family names three.
    var onSetModelEffort: ((String?) -> Void)? = nil
    var onToggleAgentTools: ((Bool) -> Void)? = nil
    /// Sets THIS conversation's working directory. `nil` restores inheritance
    /// of the system default, `""` clears it (no directory), a path pins it.
    /// The system setting is not touched: it is the default new chats inherit.
    ///
    /// The session id travels WITH the value rather than being re-read from the
    /// selection at the call site: the folder panel is modal today, but a
    /// non-modal panel would let the selection move under it and apply the
    /// choice to the wrong conversation.
    var onSetWorkingDirectory: ((String?, UUID) -> Void)? = nil
    /// The directory this conversation's tools run in, already resolved
    /// (session value, else the system default). Empty = none.
    var resolvedWorkingDirectory: String = ""
    /// The system default from Settings, shown in the menu as what "Use System
    /// Default" means. Empty when none is configured.
    var systemWorkingDirectory: String = ""
    /// Enters or leaves plan mode for this conversation. The composer's mode
    /// pill and `/plan` both land here.
    var onSetPlanMode: ((Bool) -> Void)? = nil
    /// Confirms a ready plan. The Bool asks for Turbo Mode on the implement
    /// turn — the analogue of Crush's "Code with YOLO".
    var onApprovePlan: ((Bool) -> Void)? = nil
    var onRenameSession: ((String) -> Void)? = nil
    /// Selects the conversation one row above / below the current one in the
    /// sidebar. The keyboard shortcut lives here (the transcript owns the keys)
    /// while the conversation list lives in `ContentView`.
    var onSelectPreviousSession: (() -> Void)? = nil
    var onSelectNextSession: (() -> Void)? = nil

    @FocusState private var isInputFocused: Bool
    @FocusState private var isSessionTitleFocused: Bool
    @State private var isRenamingSession = false
    @State private var sessionTitleDraft = ""
    /// The conversation the rename field was opened on. The field is view
    /// state shared by every conversation, so without this a rename begun in
    /// one chat could be applied to whichever chat is selected when Return is
    /// pressed.
    @State private var renamingSessionId: UUID? = nil
    @AppStorage("dynamoe_reasoning_expanded_by_default") private var reasoningExpandedByDefault: Bool = false
    @State private var isReasoningExpanded: [UUID: Bool] = [:]
    /// Expansion state of a `/compact` digest card, keyed by message id. The
    /// card defaults to expanded: keeping the summary readable is the point of
    /// the card, and collapsing is the opt-out for reclaiming the space.
    @State private var isCompactionSummaryExpanded: [UUID: Bool] = [:]
    /// The plan whose handoff bar the user dismissed. The plan itself is derived
    /// from message content, so this is the only piece of handoff state that has
    /// to be remembered; being view state, it resets on relaunch and a dismissed
    /// plan comes back rather than disappearing for good.
    @State private var dismissedPlanMessageId: UUID? = nil
    /// Memoizes the ready-plan search, which otherwise scans every message's
    /// full content on every streamed frame.
    @State private var readyPlanMemo = ReadyPlanMemo()
    @State private var promptTokenCount: Int = 0
    @State private var tokenCountTask: Task<Void, Never>? = nil
    @State private var isPinnedToBottom: Bool = true
    /// Set while a `scrollTo` this view issued is still settling. Content growth
    /// must never unpin the follow, and an animated programmatic scroll
    /// transiently reads as "scrolled away from the bottom", which is what made
    /// the pin state flip mid-stream and the follow stop. Only a user drag may
    /// unpin.
    @State private var isProgrammaticScrollInFlight: Bool = false
    /// The suppression window above, held as a cancellable work item rather than
    /// a bare `asyncAfter`: a drag revokes it the moment it happens (otherwise a
    /// reader who grabbed the transcript during the 200 ms follow animation could
    /// not scroll away at all), and a disappearing view cancels it instead of
    /// running it against a released one.
    @State private var scrollSuppressionWork: DispatchWorkItem? = nil
    /// The per-message parse and segmentation, shared by every row of a
    /// message so segmentation does not multiply parse cost.
    @State private var presentationCache = TranscriptPresentationCache()
    /// Geometry and row-height instrumentation for the whiteout threshold.
    @State private var transcriptDiagnostics = TranscriptDiagnostics()
    /// Memoizes the cloud context-window lookup the header pill uses. The body
    /// runs on every streamed frame and the policy re-parses the provider's
    /// `model=window` string on each call; the key includes the raw recorded
    /// values, so a Settings edit still lands on the next evaluation instead of
    /// serving a stale ceiling.
    @State private var cloudWindowMemo = CloudWindowMemo()
    /// Identity of the invisible marker at the end of the transcript. It must
    /// stay constant: bumping it per streamed chunk re-lays out the whole
    /// transcript several times a frame, which SwiftUI flags as an invalid
    /// configuration and which can leave a long conversation blank until a
    /// manual scroll realizes its rows again.
    private static let scrollBottomAnchorID = "chat-scroll-bottom-anchor"

    /// In-flight immediate sends, keyed by the conversation they were
    /// submitted for. One per conversation: switching chats must neither block
    /// a send in the newly selected chat nor let the old send clear the new
    /// draft when it finishes.
    @State private var pendingImmediateSends: [UUID: String] = [:]
    /// Queued prompts with an in-flight "Send Now", so re-activating the same
    /// row cannot launch two tasks for it.
    @State private var sendingQueuedIds: Set<UUID> = []
    /// What the composer is momentarily saying — a refused attachment, a decode
    /// in flight. It is drawn above the composer rather than added to its rows,
    /// because the composer's height is what sizes the transcript above it.
    @State private var composerNotice: StatusNotice? = nil
    /// Mints notice identities, so a repeat of the same text still restarts the
    /// dismissal timer.
    @State private var noticeSerial: UInt64 = 0
    /// The in-flight auto-dismissal, cancelled whenever the notice changes.
    @State private var noticeDismissTask: Task<Void, Never>? = nil
    @State private var isAttachmentDropTargeted = false
    /// How much of the transcript the floating layer is covering. The layer is an
    /// overlay so it cannot resize anything, which also means the last message
    /// could sit under it forever; the scroll content reserves this much instead.
    @State private var floatingLayerHeight: CGFloat = 0
    /// The same reservation at the top, for the standing history warning.
    @State private var historyWarningHeight: CGFloat = 0
    /// Height the composer's text view reports for its content, measured by the
    /// AppKit editor and clamped to the composer's floor and cap. Zero until the
    /// editor's first measurement, when the floor stands in.
    @State private var composerEditorHeight: CGFloat = 0

    /// True while the scroll view reports that the reader is driving it, i.e. a
    /// trackpad or wheel gesture. The pin may only be dropped by the reader; a
    /// follow, a lazy row re-estimate and a clamp after a shrink all move the
    /// offset without anyone touching it.
    @State private var isReaderScrolling: Bool = false
    @AppStorage("dynamoe_agent_turbo_mode") private var isTurboModeEnabled: Bool = false
    @ObservedObject private var subagentManager = SubagentManager.shared

    /// Characters of streamed output that make up one follow bucket, roughly one
    /// line. The follow keys off this rather than the exact length so a turn
    /// scrolls a few times a second instead of once per streamed chunk.
    private static let streamFollowBucketCharacters = 120

    /// Coarse progress marker for the newest message, so the transcript follows
    /// a streamed answer without a `scrollTo` per chunk.
    private var streamFollowBucket: Int {
        guard let last = session?.messages.last else { return 0 }
        return (last.content.count + (last.thinkingContent?.count ?? 0))
            / Self.streamFollowBucketCharacters
    }

    // MARK: - Transcript rows

    /// The flattened rows the transcript draws: one per message in the common
    /// case, several for a message too tall to paint as one lazy child.
    ///
    /// Parsing is the expensive half of this and happens only where the rows
    /// need it. This loop runs over EVERY message on the first body pass, so
    /// parsing each one here made opening a long conversation a main-actor stall
    /// — 0.43 s for 30 turns of 57 KB, 1.42 s for 100 — on exactly the case the
    /// diagnostic below was added to instrument. A message that cannot exceed a
    /// row's budget is therefore emitted as one row with no parse, and the row
    /// parses itself when the lazy stack realizes it.
    private func transcriptRows(for session: ChatSession) -> [TranscriptEntry] {
        var rows: [TranscriptEntry] = []
        rows.reserveCapacity(session.messages.count)

        for message in session.messages {
            if message.isPromptOnly == true {
                // A directive written for one model step, not a turn the user
                // sent. It still reaches the prompt builder; the transcript is
                // not the place to show it.
                continue
            }
            if message.isCompactionSummary == true {
                // A digest card is chrome, not a turn: it is never split, and
                // its own card already bounds the summary's height.
                rows.append(TranscriptEntry(
                    row: TranscriptRow(
                        messageId: message.id,
                        kind: .compactionSummary,
                        segmentIndex: 0,
                        segmentCount: 1,
                        segment: TranscriptSegment()
                    ),
                    message: message,
                    displayContent: nil
                ))
                continue
            }
            if message.role == .user {
                // Chunked through the cache too: the chunker is O(characters),
                // and this runs on every body pass, i.e. on every streamed
                // chunk, for every pasted turn in the conversation.
                rows.append(contentsOf: TranscriptSegmenter.rows(
                    for: message.id,
                    kind: .message,
                    segments: presentationCache.plainTextSegments(for: message)
                ).map { TranscriptEntry(row: $0, message: message, displayContent: nil) })
                continue
            }
            // The plan-marker classification rides the cache: the probe reads
            // every character of the answer, and this loop runs on every body
            // pass, i.e. on every streamed chunk.
            if presentationCache.isPlanCard(for: message) {
                rows.append(TranscriptEntry(
                    row: TranscriptRow(
                        messageId: message.id,
                        kind: .planCard,
                        segmentIndex: 0,
                        segmentCount: 1,
                        segment: TranscriptSegment()
                    ),
                    message: message,
                    displayContent: nil
                ))
                continue
            }
            if TranscriptSegmenter.isCertainlyOneRow(message.content) {
                // One row, and that row does the parsing when it is built.
                rows.append(TranscriptEntry(
                    row: TranscriptRow(
                        messageId: message.id,
                        kind: .message,
                        segmentIndex: 0,
                        segmentCount: 1,
                        segment: TranscriptSegment(isWholeMessage: true)
                    ),
                    message: message,
                    displayContent: nil
                ))
                continue
            }
            let presentation = presentationCache.presentation(
                for: message,
                isGemmaDialect: isGemmaDialect,
                isStreaming: isStreamingMessage(message, in: session)
            )
            rows.append(contentsOf: TranscriptSegmenter.rows(
                for: message.id,
                kind: .message,
                segments: presentation.segments
            ).map {
                TranscriptEntry(
                    row: $0,
                    message: message,
                    displayContent: presentation.displayContent
                )
            })
        }
        return rows
    }

    /// True for the one message whose text is still arriving: the transcript's
    /// last message during a turn, or the `/compact` pass's progress bubble.
    ///
    /// The parse the presentation cache holds differs by this flag, so every
    /// caller has to ask the same question. Two answers for one message would
    /// make the cache re-parse it with the repair passes and then without on
    /// every body pass, which is the cost the cache exists to avoid, on the main
    /// actor, while the text grows.
    private func isStreamingMessage(_ message: ChatMessage, in session: ChatSession) -> Bool {
        if isGenerating, message.id == session.messages.last?.id { return true }
        // A compaction pass streams into its progress bubble without ever
        // setting `isGenerating`, so keying on the turn alone left that bubble
        // re-parsing with repairs enabled on every chunk.
        return isCompactingConversation && message.id == compactionProgressMessageId
    }

    /// One transcript row. Split out of the `ForEach` so the body stays
    /// readable and so the compaction/plan/message choice lives in one place.
    @ViewBuilder
    private func transcriptRowView(_ entry: TranscriptEntry, in session: ChatSession) -> some View {
        let row = entry.row
        let message = entry.message
        switch row.kind {
            case .compactionSummary:
                CompactionSummaryCard(
                    message: message,
                    isExpanded: Binding(
                        get: { isCompactionSummaryExpanded[message.id] ?? true },
                        set: { isCompactionSummaryExpanded[message.id] = $0 }
                    )
                )
            case .planCard:
                PlanCard(
                    content: PlanMarkers.strip(message.content),
                    thinkingContent: message.thinkingContent,
                    isReady: PlanMarkers.readyPresent(in: message.content),
                    isStreaming: isGenerating && message.id == session.messages.last?.id,
                    isReasoningExpanded: Binding(
                        get: { isReasoningExpanded[message.id] ?? reasoningExpandedByDefault },
                        set: { isReasoningExpanded[message.id] = $0 }
                    )
                )
            case .message:
                ChatMessageView(
                    message: message,
                    row: row,
                    displayContent: entry.displayContent,
                    zoomScale: zoomManager.zoomScale,
                    isGenerating: isGenerating && message.id == session.messages.last?.id,
                    isStreamingOffDisk: isStreamingOffDisk,
                    isCompactingConversation: message.id == compactionProgressMessageId,
                    isGemmaDialect: isGemmaDialect,
                    isExpanded: Binding(
                        get: { isReasoningExpanded[message.id] ?? reasoningExpandedByDefault },
                        set: { isReasoningExpanded[message.id] = $0 }
                    )
                )
                // Every realized row is re-evaluated when the transcript's body
                // runs, which happens on each streamed chunk. `ChatMessageView`
                // compares its render fingerprint, so an unchanged row is
                // skipped here instead of re-running its body over the whole
                // message.
                .equatable()
        }
    }

    /// What kind of row this is, for the geometry diagnostic. A bare height
    /// cannot be acted on: whether the row that crosses the ceiling is an
    /// answer, a plan card or a compaction digest decides where the fix goes.
    private static func diagnosticLabel(for row: TranscriptRow) -> String {
        let kind: String
        switch row.kind {
        case .compactionSummary: kind = "compaction"
        case .planCard: kind = "plan"
        case .message: kind = "message"
        }
        return "\(kind)#\(row.segmentIndex)/\(row.segmentCount)"
    }

    /// Emits the transcript's geometry once for `session`, tagged with `suffix`
    /// so the settle report and the restored-conversation report are separate
    /// lines rather than one suppressing the other.
    ///
    /// The segments come from the same cheap rule the rows use, rather than from
    /// a fresh eager parse of every message. The restored-conversation report
    /// fires 1.5 s after a long history is opened — precisely the moment the
    /// eager parse was making the transcript blank — so re-parsing the whole
    /// conversation for a diagnostic would put the defect back.
    private func reportTranscriptGeometry(for session: ChatSession, suffix: String) {
        var segmentsByMessage: [UUID: [TranscriptSegment]] = [:]
        for message in session.messages {
            segmentsByMessage[message.id] = segmentsForDiagnostic(for: message)
        }
        transcriptDiagnostics.reportIfNeeded(
            turnKey: "\(session.id.uuidString.prefix(8))-\(suffix)",
            messages: session.messages,
            segmentsByMessage: segmentsByMessage
        )
    }

    /// What the transcript draws for `message`, at the granularity that is
    /// actually realized: one lazy row for a message that cannot split, the
    /// cached segmentation for one that can.
    ///
    /// Nothing here may PARSE. The report fires once at settle, when the turn's
    /// own messages have already been parsed, and once 1.5 s after a restored
    /// conversation opens, when nothing has — and that second case is the one
    /// where parsing the whole history would put the blank-transcript stall
    /// back. A message with no cached shape reports as one row until its row
    /// list parses it.
    private func segmentsForDiagnostic(for message: ChatMessage) -> [TranscriptSegment] {
        if message.isCompactionSummary == true {
            return []
        }
        if message.role == .user {
            return presentationCache.plainTextSegments(for: message)
        }
        if presentationCache.isPlanCard(for: message)
            || TranscriptSegmenter.isCertainlyOneRow(message.content) {
            return [TranscriptSegment(isWholeMessage: true)]
        }
        return presentationCache.cachedPresentation(
            for: message,
            isGemmaDialect: isGemmaDialect
        )?.segments ?? [TranscriptSegment(isWholeMessage: true)]
    }

    /// Opens the window in which a programmatic scroll's own offsets are not read
    /// as a drag, and closes it after the longest animation this view runs.
    private func beginScrollSuppression() {
        isProgrammaticScrollInFlight = true
        scrollSuppressionWork?.cancel()
        let work = DispatchWorkItem { isProgrammaticScrollInFlight = false }
        scrollSuppressionWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25, execute: work)
    }

    /// Ends the window early: the reader is driving the scroll now.
    private func endScrollSuppression() {
        scrollSuppressionWork?.cancel()
        scrollSuppressionWork = nil
        isProgrammaticScrollInFlight = false
    }

    /// Scrolls the transcript to its newest line. Callers are throttled by
    /// buckets, message counts, and turn boundaries, never by per-token
    /// updates, and the jump is deferred so the frame carrying the growth is
    /// laid out before the scroll target is resolved.
    ///
    /// Streaming follows jump, because an animation per bucket would queue
    /// faster than it completes. Discrete transitions (a message landing, a
    /// turn starting or ending) animate, as they did before the throttle.
    private func followBottom(_ proxy: ScrollViewProxy, animated: Bool = false) {
        // Only an ANIMATED follow needs the suppression window: it reports
        // intermediate offsets for its whole duration. An instantaneous jump
        // lands on the bottom within the same frame, so it cannot be misread as
        // a drag. Claiming the window for it (a streaming turn follows
        // several times a second) left the pin permanently immune to the user
        // scrolling away.
        if animated { beginScrollSuppression() }
        DispatchQueue.main.async {
            if animated {
                withAnimation(.easeOut(duration: 0.2)) {
                    proxy.scrollTo(Self.scrollBottomAnchorID, anchor: .bottom)
                }
            } else {
                proxy.scrollTo(Self.scrollBottomAnchorID, anchor: .bottom)
            }
        }
    }

    /// Lands the transcript on its newest line when the view first appears, which
    /// is what the removed `defaultScrollAnchor(.bottom)` used to provide.
    ///
    /// The jump is attempted twice: the first normally resolves the tail row
    /// directly, but a long conversation restored from disk may not have realized
    /// it on the first pass, and the second attempt is a no-op when the first one
    /// landed.
    private func followBottomOnFirstAppearance(_ proxy: ScrollViewProxy) {
        guard isPinnedToBottom else { return }
        followBottom(proxy)
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.12) {
            guard isPinnedToBottom else { return }
            proxy.scrollTo(Self.scrollBottomAnchorID, anchor: .bottom)
        }
    }

    /// Follows a transcript that grew without streaming any text: a tool-call
    /// card landing under a capped reasoning trace, a status line, a row
    /// re-segmenting.
    ///
    /// The bottom anchor's position is the lazy stack's own layout, so a jump
    /// issued while rows are still being realized can land short of the tail.
    /// One re-check a moment later covers that, and only one: the second jump is
    /// a no-op when the first landed, so this cannot chase the anchor.
    private func followGrowth(_ proxy: ScrollViewProxy) {
        followBottom(proxy)
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.1) {
            guard isPinnedToBottom, !isReaderScrolling else { return }
            followBottom(proxy)
        }
    }

    /// Lands a freshly compacted transcript on its digest card. That state is
    /// exactly two rows, the card followed by its marker, and the card is what
    /// compaction just produced: following the bottom instead can leave it far
    /// above the viewport when the summary is long. Returns true when it
    /// handled the scroll, so callers fall through to their normal follow.
    ///
    /// The pin is left to the geometry handler on purpose. Landing at the top of
    /// a long card scrolls away from the bottom, and that offset change is what
    /// unpins. Clearing it here instead would strand a summary that fits the
    /// viewport as unpinned: the scroll is a no-op there, so no geometry change
    /// arrives to correct it, and only the next turn would re-pin.
    @discardableResult
    private func landOnCompactedSummary(_ proxy: ScrollViewProxy) -> Bool {
        guard let first = session?.messages.first,
              first.isCompactionSummary == true,
              session?.messages.count == 2 else { return false }
        beginScrollSuppression()
        DispatchQueue.main.async {
            withAnimation(.easeOut(duration: 0.2)) {
                // The card is a message, and a message's own id no longer names
                // a row: every message is drawn as at least one segment, so the
                // scroll target is the first segment's id.
                proxy.scrollTo(TranscriptRow.firstSegmentId(for: first.id), anchor: .top)
            }
        }
        return true
    }

    /// True while a /compact pass is streaming into its progress bubble.
    /// The scroll handlers and the Stop control need the conversation-level
    /// bit; everything rendered is keyed to `compactionProgressMessageId`.
    private var isCompactingConversation: Bool {
        compactionProgressMessageId != nil
    }

    /// The composer editor's font, kept as one definition so the editor, the
    /// one-line floor, and the growth cap can never disagree about the zoom.
    private var composerFont: NSFont {
        NSFont.systemFont(ofSize: max(10, 13.5 * zoomManager.zoomScale))
    }

    /// Height of one line of composer text, from the real font metrics.
    private var composerLineHeight: CGFloat {
        ceil(composerFont.ascender - composerFont.descender + composerFont.leading)
    }

    /// Minimum height of the composer's text view that still fits exactly one
    /// line: the editor font's line height plus its top and bottom insets.
    /// Deriving this from the real font metrics keeps the first line and the
    /// placeholder from being clipped when the composer is collapsed, while the
    /// surrounding spacing is trimmed instead to keep the box compact.
    private var composerMinHeight: CGFloat {
        composerLineHeight + MacTextEditor.textContainerInsetHeight * 2
    }

    /// How tall the composer text view may grow before it scrolls internally.
    /// Twelve lines of the live font, absolutely capped so a large zoom cannot
    /// hand the composer most of the window. Past this the editor keeps its
    /// height and its own scroll view takes over, which is what makes a pasted
    /// prompt reachable without the transcript shrinking to nothing.
    private var composerMaxHeight: CGFloat {
        min(max(composerMinHeight, composerLineHeight * 12), 320)
    }

    /// Visible height of the composer text view: what the editor measured, held
    /// between the one-line floor and the growth cap. The floor stands in until
    /// the editor's first measurement arrives.
    private var composerTextEditorHeight: CGFloat {
        let measured = composerEditorHeight > 0 ? composerEditorHeight : composerMinHeight
        return min(max(measured, composerMinHeight), composerMaxHeight)
    }

    /// Cache for `cloudContextWindow`. Reference type because the body
    /// refreshes it in place without writing `@State` (see the memoization note
    /// at the top of this file).
    private final class CloudWindowMemo {
        var modelId: String?
        var providerId: String?
        var rawOverrides: String?
        /// The provider's catalog-learned capacity facts, exactly as stored.
        /// Compared as DATA rather than decoded: the resolution depends on this
        /// blob, and `#95`'s sync writes it while a conversation can already be
        /// on screen.
        var observedLimits: Data?
        var globalWindow = 0
        var window: Int?
    }

    /// The context window this conversation's header draws its percentage
    /// against, or nil.
    ///
    /// A cloud model's is the window recorded for it (or published by its
    /// catalog); a LOCAL weights model's is the context its next turn will be
    /// provisioned for (`localContextWindow`, resolved by the window from the
    /// engine's own plan for the checkpoint this session will run on), so the
    /// header shows `tokens · N% of window` against the same number a prompt
    /// is refused at. Nil for the on-device system model, for an unresolved
    /// cloud selection, and for any cloud model nobody recorded a window for
    /// — in which case the header shows the plain token total instead of
    /// inventing a ceiling.
    ///
    /// Resolved from the recorded window facts directly rather than through
    /// `CloudModelRegistry.registeredSpecs`: this runs on every body
    /// evaluation, and that call rebuilds every spec on the provider (its model
    /// list, its no-tools list, its vision marks) to answer one lookup. The
    /// memo also keeps the provider's `model=window` string from being re-parsed
    /// per streaming frame; it is keyed on the raw values, so a Settings edit
    /// still lands on the next evaluation.
    ///
    /// "Every raw value" includes the catalog-learned limits, not only the
    /// hand-typed ones. The resolution reads both, and a sync that records a
    /// window while this conversation is open must move the header with it; a
    /// memo keyed on the hand-typed facts alone would keep reporting the window
    /// the turn is no longer priced against (`#95` review).
    private func cloudContextWindow(for session: ChatSession?) -> Int? {
        guard let session else { return nil }
        // Cloud backend by the conversation's OWN fields first (path, then id,
        // then installed), never by `parseModelId` alone: an unresolved cloud
        // selection (`cloud-model-unknown-...`) fails `parseModelId` and must
        // NOT fall through to the local weights window.
        let usesCloud = CloudModelAddress.conversationUsesCloudBackend(
            modelId: session.selectedModelId,
            modelPath: session.selectedModelPath,
            installedIsCloud: isCloudModelActive
        )
        if CloudModelAddress.selectionIsUnresolved(
            modelId: session.selectedModelId,
            modelPath: session.selectedModelPath
        ) {
            return nil
        }
        if usesCloud {
            // A cloud conversation's window is its provider's recorded window
            // (or nil when nobody recorded one) — never the local engine's.
            guard let parsed = session.selectedModelId.flatMap({
                CloudModelAddress.parseModelId($0)
            }) ?? session.selectedModelPath.flatMap({
                CloudModelAddress.parsePath($0)
            }) else { return nil }
            return recordedCloudWindow(for: parsed)
        }
        // Local weights conversation: check the SESSION's own AFM fields first
        // (never window-global `isAppleFoundationModelActive`, which would
        // suppress the window for a local-pinned chat while AFM is installed
        // for another chat), then fall back to the installed backend only when
        // the session names no model of its own.
        if sessionUsesAppleFoundationModel(session) { return nil }
        let namesOwnModel = (session.selectedModelId?.isEmpty == false)
            || (session.selectedModelPath?.isEmpty == false)
        if !namesOwnModel, isAppleFoundationModelActive { return nil }
        return localContextWindow
    }

    private func recordedCloudWindow(
        for parsed: (provider: CloudProvider, providerModelId: String)
    ) -> Int? {
        let defaults = UserDefaults.standard
        let rawOverrides = defaults.string(forKey: CloudContextPolicy.defaultsKey(for: parsed.provider.id))
        let observedLimits = defaults.data(
            forKey: CloudContextPolicy.observedLimitsKey(for: parsed.provider.id)
        )
        let globalWindow = defaults.integer(forKey: CloudContextPolicy.globalWindowKey)
        let memo = cloudWindowMemo
        if memo.modelId == parsed.providerModelId,
           memo.providerId == parsed.provider.id,
           memo.rawOverrides == rawOverrides,
           memo.observedLimits == observedLimits,
           memo.globalWindow == globalWindow {
            return memo.window
        }
        let window = CloudContextPolicy.window(
            forModelId: parsed.providerModelId,
            providerId: parsed.provider.id,
            defaults: defaults
        )
        memo.modelId = parsed.providerModelId
        memo.providerId = parsed.provider.id
        memo.rawOverrides = rawOverrides
        memo.observedLimits = observedLimits
        memo.globalWindow = globalWindow
        memo.window = window
        return window
    }

    /// Whether a conversation's persisted selection is the on-device system
    /// model. Same rule `ContentView.sessionUsesAppleFoundationModel` applies,
    /// repeated here because the header only has the session.
    private func sessionUsesAppleFoundationModel(_ session: ChatSession) -> Bool {
        if session.selectedModelId == AppleFoundationModelService.modelId { return true }
        if let path = session.selectedModelPath, !path.isEmpty {
            return path == AppleFoundationModelService.modelPath
        }
        return false
    }

    private func modelIconName(for name: String?, isCloud: Bool = false) -> String {
        if isCloud {
            return "cloud.fill"
        }
        let lower = (name ?? "").lowercased()
        if lower.contains("apple foundation") {
            return "apple.logo"
        } else if lower.contains("ornith") || lower.contains("bird") {
            return "bird.fill"
        } else if lower.contains("nanbeige") {
            return "building.columns.fill"
        } else if lower.contains("deepseek") {
            return "sparkles"
        } else if lower.contains("qwen") {
            return "cpu.fill"
        } else if lower.contains("llama") {
            return "flame.fill"
        }
        return "cube.fill"
    }

    private func beginSessionRename() {
        sessionTitleDraft = session?.title ?? ""
        renamingSessionId = session?.id
        isRenamingSession = true
    }

    private func cancelSessionRename() {
        isRenamingSession = false
        sessionTitleDraft = ""
        renamingSessionId = nil
    }

    private func commitSessionRename() {
        // The field belongs to the conversation it was opened on. The switch
        // handler already cancels it, and this is the same rule at the write:
        // a title typed for one chat is never applied to another.
        guard renamingSessionId == session?.id else {
            cancelSessionRename()
            return
        }
        let trimmed = sessionTitleDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            onRenameSession?(trimmed)
        }
        cancelSessionRename()
    }

    /// One row of the model selector menu. Shared by the system-models and
    /// Hugging Face sections so the AFM entry renders identically to a real
    /// snapshot model (checkmark, size, capability badges).
    private func discoveredModelMenuButton(_ dm: DiscoveredModel) -> some View {
        let isCurrent = (session?.selectedModelId == dm.id) ||
                        (session?.selectedModelPath == dm.snapshotPath) ||
                        (modelName == dm.displayName) ||
                        (session?.selectedModelName == dm.displayName)
        return Button(action: {
            onSelectDiscoveredModel?(dm)
        }) {
            HStack {
                if isCurrent {
                    Image(systemName: "checkmark")
                }
                Text(dm.displayName)
                Text("(\(dm.formattedSize))")
                if dm.isMoE {
                    Text("• MoE")
                }
                if dm.supportsThinking {
                    Text("• 🧠 Thinking")
                }
                if dm.isAppleFoundationModel {
                    // Decorative branding glyph; the row title already says
                    // Apple, so keep it out of the VoiceOver reading.
                    Text("• 🍎").accessibilityHidden(true)
                }
                if dm.isCloudModel {
                    // The display name already carries the provider in
                    // parentheses; this is a decorative marker only.
                    Text("• ☁️").accessibilityHidden(true)
                }
            }
        }
    }

    /// Shared chrome for the Thinking menu label, so the graded-level and
    /// plain on/off menus cannot drift apart.
    @ViewBuilder
    private func thinkingMenuLabel(_ title: String, isOn: Bool) -> some View {
        HStack(spacing: 5) {
            Image(systemName: isOn ? "brain.head.profile" : "bolt.slash")
                .font(.system(size: max(8.5, 10 * zoomManager.zoomScale)))
                .foregroundColor(isOn ? .purple : .secondary)
            Text(title)
                .font(.system(size: max(9.5, 11.5 * zoomManager.zoomScale), weight: .medium))
                .foregroundColor(isOn ? .primary : .secondary)
            Image(systemName: "chevron.up.chevron.down")
                .font(.system(size: max(6.5, 7.5 * zoomManager.zoomScale), weight: .semibold))
                .foregroundColor(.secondary.opacity(0.7))
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 4.5)
        .background(isOn ? Color.purple.opacity(0.12) : Color.secondary.opacity(0.08))
        .cornerRadius(10)
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .stroke(isOn ? Color.purple.opacity(0.3) : Color.clear, lineWidth: 1)
        )
    }

    // MARK: - Working directory pill

    /// The session's own value: nil = inherit the system default, "" = none.
    private var sessionWorkingDirectory: String? {
        session?.workingDirectory
    }

    /// True when a directory is pinned but no longer exists on disk (deleted or
    /// moved). The tools would fail at spawn on every `shell_run`, so the pill
    /// says so before a turn burns steps on it.
    private var workingDirectoryIsMissing: Bool {
        let path = resolvedWorkingDirectory
        guard !path.isEmpty else { return false }
        var isDirectory: ObjCBool = false
        return !FileManager.default.fileExists(atPath: path, isDirectory: &isDirectory)
            || !isDirectory.boolValue
    }

    /// What the pill shows: the directory's name, or "Workspace" when there is
    /// none. The full path lives in the tooltip — the pill is a glance.
    private var workingDirectoryLabel: String {
        let path = resolvedWorkingDirectory
        if path.isEmpty { return "Workspace" }
        let name = (path as NSString).lastPathComponent
        return name.isEmpty ? path : name
    }

    /// The leading pill of the composer's control row.
    ///
    /// Three states, matching `ChatSession.workingDirectory`:
    ///   * nil — inheriting the system default (a new chat snapshots it, so
    ///     this is mostly legacy conversations);
    ///   * "" — explicitly cleared: no directory;
    ///   * a path — pinned to this conversation.
    ///
    /// Disabled while a turn is live in this conversation: the agent prompt
    /// names the directory and was built once for that turn, so moving it
    /// mid-run would leave the prompt and the tools disagreeing.
    private var workingDirectoryMenu: some View {
        Menu {
            Button(action: { setWorkingDirectory(nil) }) {
                HStack {
                    if sessionWorkingDirectory == nil {
                        Image(systemName: "checkmark")
                    }
                    Label(
                        systemWorkingDirectory.isEmpty
                            ? "Use System Default (none set)"
                            : "Use System Default (\((systemWorkingDirectory as NSString).lastPathComponent))",
                        systemImage: "gearshape"
                    )
                }
            }
            .disabled(systemWorkingDirectory.isEmpty && sessionWorkingDirectory == nil)

            Button(action: chooseWorkingDirectory) {
                Label("Choose Folder…", systemImage: "folder.badge.plus")
            }

            Button(action: { setWorkingDirectory("") }) {
                HStack {
                    if sessionWorkingDirectory == "" {
                        Image(systemName: "checkmark")
                    }
                    Label("Clear (No Directory)", systemImage: "folder.badge.minus")
                }
            }

            if !resolvedWorkingDirectory.isEmpty {
                Divider()
                Button(resolvedWorkingDirectory) {}
                    .disabled(true)
            }
        } label: {
            HStack(spacing: 5) {
                Image(systemName: workingDirectoryIsMissing
                      ? "folder.badge.questionmark"
                      : (resolvedWorkingDirectory.isEmpty ? "folder" : "folder.fill"))
                    .font(.system(size: max(8.5, 10 * zoomManager.zoomScale)))
                    .foregroundColor(workingDirectoryIsMissing
                                     ? .orange
                                     : (resolvedWorkingDirectory.isEmpty ? .secondary : .teal))
                Text(workingDirectoryLabel)
                    .font(.system(size: max(9.5, 11.5 * zoomManager.zoomScale), weight: .medium))
                    .foregroundColor(resolvedWorkingDirectory.isEmpty ? .secondary : .primary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .frame(maxWidth: max(70, 130 * zoomManager.zoomScale), alignment: .leading)
                Image(systemName: "chevron.up.chevron.down")
                    .font(.system(size: max(6.5, 7.5 * zoomManager.zoomScale), weight: .semibold))
                    .foregroundColor(.secondary.opacity(0.7))
            }
            .padding(.horizontal, 9)
            .padding(.vertical, 4.5)
            .background(workingDirectoryIsMissing
                        ? Color.orange.opacity(0.12)
                        : (resolvedWorkingDirectory.isEmpty ? Color.secondary.opacity(0.08) : Color.teal.opacity(0.12)))
            .cornerRadius(10)
            .overlay(
                RoundedRectangle(cornerRadius: 10)
                    .stroke(workingDirectoryIsMissing
                            ? Color.orange.opacity(0.4)
                            : (resolvedWorkingDirectory.isEmpty ? Color.clear : Color.teal.opacity(0.3)),
                            lineWidth: 1)
            )
        }
        .menuStyle(.borderlessButton)
        .fixedSize()
        .disabled(isWorkingDirectoryLocked)
        .opacity(isWorkingDirectoryLocked ? 0.45 : 1)
        .help(workingDirectoryHelp)
        .accessibilityLabel("Working directory: \(workingDirectoryLabel)")
        .transition(.opacity.combined(with: .scale))
    }

    private var workingDirectoryHelp: String {
        if isWorkingDirectoryLocked {
            return "The working directory cannot change while a turn is running in this chat."
        }
        if resolvedWorkingDirectory.isEmpty {
            return "No working directory: tools run in the app's own directory. Choose a folder to give this chat a project."
        }
        if workingDirectoryIsMissing {
            return "This folder no longer exists on disk: \(resolvedWorkingDirectory)\nChoose another folder or clear it — tools would fail at spawn."
        }
        // Reaching here means the directory is non-empty, so the session value
        // is either a path (set for this chat) or nil (inherited).
        let origin = sessionWorkingDirectory == nil
            ? "Inherited from the system default"
            : "Set for this chat"
        return "\(origin): \(resolvedWorkingDirectory)\nCommands like zsh, find, and ripgrep run relative to this directory."
    }

    private func chooseWorkingDirectory() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.canCreateDirectories = true
        panel.prompt = "Use This Folder"
        panel.message = "Select the working directory for this chat"
        if !resolvedWorkingDirectory.isEmpty {
            panel.directoryURL = URL(fileURLWithPath: resolvedWorkingDirectory)
        }
        if panel.runModal() == .OK, let url = panel.url {
            setWorkingDirectory(url.path)
        }
    }

    /// Applies a choice to the conversation this view is showing, naming it
    /// explicitly so the callback cannot land on a different selection.
    private func setWorkingDirectory(_ value: String?) {
        guard let sid = session?.id else { return }
        onSetWorkingDirectory?(value, sid)
    }

    // MARK: - Composer Draft Ownership

    /// The conversation the composer belongs to. `session` is resolved through
    /// `ContentView.activeSessionBinding`, so this is the id the rendered chat
    /// actually has.
    private var ownerId: UUID? { session?.id }

    private var promptText: String { drafts.draft(for: ownerId).text }

    private var promptTextBinding: Binding<String> {
        Binding(
            get: { drafts.draft(for: ownerId).text },
            set: { newValue in drafts.mutate(ownerId) { $0.text = newValue } }
        )
    }

    private var pendingImages: [PreparedImage] { drafts.draft(for: ownerId).images }

    private var isImmediateSendPending: Bool {
        guard let ownerId else { return false }
        return pendingImmediateSends[ownerId] != nil
    }

    /// Said once when the image budget has reclaimed a hidden draft's staged
    /// bytes: the text survived, so the draft is not lost, but the attachments
    /// are.
    private static let releasedImagesMessage =
        "Attachments from this draft were released to save memory; its text is unchanged."

    var body: some View {
        HStack(spacing: 0) {
            VStack(spacing: 0) {
                // Header Bar (Antigravity breadcrumb style)
                HStack(spacing: 8) {
                    if isRenamingSession {
                        TextField("Session name", text: $sessionTitleDraft)
                            .textFieldStyle(.plain)
                            .font(.system(size: max(10, 13 * zoomManager.zoomScale), weight: .semibold))
                            .foregroundColor(.primary)
                            .frame(minWidth: max(120, 180 * zoomManager.zoomScale), maxWidth: max(200, 360 * zoomManager.zoomScale))
                            .focused($isSessionTitleFocused)
                            .onSubmit { commitSessionRename() }
                            .onExitCommand { cancelSessionRename() }
                            .onAppear { isSessionTitleFocused = true }
                    } else {
                        Text(session?.displayTitle ?? "App")
                            .font(.system(size: max(10, 13 * zoomManager.zoomScale), weight: .semibold))
                            .foregroundColor(.primary)
                            .lineLimit(1)
                            .truncationMode(.tail)
                            .onTapGesture(count: 2) { beginSessionRename() }
                            .help("Double-click to rename")

                        Button(action: beginSessionRename) {
                            Image(systemName: "pencil")
                                .font(.system(size: max(9, 11 * zoomManager.zoomScale), weight: .medium))
                                .foregroundColor(.secondary)
                        }
                        .buttonStyle(.plain)
                        .help("Rename Conversation")
                    }
                    
                    Spacer()
                    
                    if let model = modelName {
                        HStack(spacing: 6) {
                            Image(systemName: modelIconName(for: model, isCloud: isCloudConversation))
                                .font(.system(size: max(8, 10 * zoomManager.zoomScale), weight: .semibold))
                                .foregroundColor(isGenerating ? (isStreamingOffDisk ? Color.orange : Color.green) : Color.purple)
                            Text(model)
                                .font(.system(size: max(9, 11 * zoomManager.zoomScale)))
                                .foregroundColor(.secondary)
                            if isGenerating {
                                Text("•")
                                    .foregroundColor(.secondary)
                                if let activePrefill = session?.messages.last?.prefillStatus {
                                    HStack(spacing: 4) {
                                        Image(systemName: "arrow.down.circle.fill")
                                            .font(.system(size: max(8, 10 * zoomManager.zoomScale), weight: .bold))
                                            .foregroundColor(.purple)
                                        Text(activePrefill)
                                            .font(.system(size: max(9, 11 * zoomManager.zoomScale), weight: .semibold, design: .monospaced))
                                            .foregroundColor(.purple)
                                    }
                                } else {
                                    HStack(spacing: 3) {
                                        Image(systemName: isStreamingOffDisk ? "tortoise.fill" : "hare.fill")
                                            .font(.system(size: max(8, 10 * zoomManager.zoomScale), weight: .bold))
                                            .foregroundColor(isStreamingOffDisk ? .orange : .purple)
                                        Text(String(format: "%.1f tok/s", generationSpeed))
                                            .font(.system(size: max(9, 11 * zoomManager.zoomScale)))
                                            .fontWeight(.bold)
                                            .foregroundColor(isStreamingOffDisk ? .orange : .purple)
                                    }
                                    if jetSpecEnabled && (jetSpecMeanTau > 1.0 || jetSpecDraftAccepted > 0) {
                                        Text("•")
                                            .foregroundColor(.secondary.opacity(0.6))
                                        HStack(spacing: 3) {
                                            Image(systemName: "bolt.badge.sparkle")
                                                .font(.system(size: max(8, 10 * zoomManager.zoomScale), weight: .bold))
                                            .foregroundColor(.cyan)
                                            Text(String(format: "🚀 JetSpec τ=%.1f", jetSpecMeanTau))
                                                .font(.system(size: max(9, 11 * zoomManager.zoomScale), weight: .bold, design: .monospaced))
                                                .foregroundColor(.cyan)
                                        }
                                    }
                                }
                            }
                            if let cumulativeTokens = session?.cumulativeTokenCount, cumulativeTokens > 0 {
                                let contextWindow = cloudContextWindow(for: session)
                                Text("•")
                                    .foregroundColor(.secondary)
                                HStack(spacing: 3) {
                                    Image(systemName: "number.circle")
                                        .font(.system(size: max(8, 10 * zoomManager.zoomScale), weight: .semibold))
                                        .foregroundColor(.secondary)
                                    if let window = contextWindow,
                                       let percent = CloudContextPolicy.usagePercent(
                                           promptTokens: cumulativeTokens,
                                           window: window
                                       ) {
                                        // A cloud conversation can see its own
                                        // ceiling: the window is a recorded
                                        // registration fact, and the percentage
                                        // is what turns "12,345 tokens" into
                                        // "how much room is left".
                                        Text("\(cumulativeTokens.formatted()) · \(percent)% of \(window.formatted())")
                                            .font(.system(size: max(9, 11 * zoomManager.zoomScale), design: .monospaced))
                                            .foregroundColor(percent >= 80 ? .orange : .secondary)
                                    } else {
                                        Text(cumulativeTokens.formatted())
                                            .font(.system(size: max(9, 11 * zoomManager.zoomScale), design: .monospaced))
                                            .foregroundColor(.secondary)
                                    }
                                }
                                .help("Context this conversation is carrying: the prompt the model last ingested plus the response tokens the next request will carry (reasoning a cloud provider does not resend is excluded, or estimated from the streamed thinking when the provider omits a reasoning token count). Every backend counts the full prompt the request carried (a cached or pinned prefix is still context the model was given), and cloud turns stay anchored to the provider's last measured count, so this is the latest request's size, not a running total of what each step billed.")
                            }
                            if let spend = session?.cumulativeCost, spend > 0 {
                                Text("•")
                                    .foregroundColor(.secondary)
                                HStack(spacing: 3) {
                                    Image(systemName: "dollarsign.circle")
                                        .font(.system(size: max(8, 10 * zoomManager.zoomScale), weight: .semibold))
                                        .foregroundColor(.secondary)
                                    Text(CloudPricingStore.formatted(spend))
                                        .font(.system(size: max(9, 11 * zoomManager.zoomScale), design: .monospaced))
                                        .foregroundColor(.secondary)
                                }
                                .help("Reported spend for this conversation: the provider's own usage blocks priced against the per-model list under Settings → Cloud Providers → Request Behaviour ▸ Prices (recorded with defaults write), plus the app's estimate for a stopped or failed step that was sent and never reported usage (the run line marks those `(est.)`). A model with no recorded price reports no cost.")
                            }
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .background(Color.secondary.opacity(0.06))
                        .cornerRadius(8)
                    }
                    
                    if isGenerating || isCompactingConversation {
                        Button(action: onStopGeneration) {
                            HStack(spacing: 4) {
                                Image(systemName: "stop.fill")
                                    .font(.system(size: max(8, 10 * zoomManager.zoomScale)))
                                Text("Stop")
                                    .font(.system(size: max(9, 11 * zoomManager.zoomScale)))
                                    .fontWeight(.semibold)
                            }
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(Color.red.opacity(0.12))
                            .foregroundColor(.red)
                            .cornerRadius(6)
                        }
                        .buttonStyle(.plain)
                    }

                    // Background Subagents & Inspector Toggle Button
                    Button(action: {
                        withAnimation(.easeInOut(duration: 0.2)) {
                            subagentManager.isDrawerOpen.toggle()
                        }
                    }) {
                        HStack(spacing: 4) {
                            Image(systemName: "square.2.layers.3d")
                                .font(.system(size: max(8, 10 * zoomManager.zoomScale), weight: .medium))
                            Text("Tasks")
                                .font(.system(size: max(9, 11 * zoomManager.zoomScale), weight: .medium))
                            if subagentManager.activeSubagentsCount(forSession: session?.id) > 0 {
                                Text("\(subagentManager.activeSubagentsCount(forSession: session?.id))")
                                    .font(.system(size: max(8, 9 * zoomManager.zoomScale), weight: .bold))
                                    .padding(.horizontal, 5)
                                    .padding(.vertical, 1)
                                    .background(Color.blue)
                                    .foregroundColor(.white)
                                    .clipShape(Capsule())
                            }
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 5)
                        .background(subagentManager.isDrawerOpen ? Color.purple.opacity(0.15) : Color.secondary.opacity(0.08))
                        .foregroundColor(subagentManager.isDrawerOpen ? .purple : .secondary)
                        .cornerRadius(6)
                    }
                    .buttonStyle(.plain)
                    .help("Toggle the Subagent Inspector (⌘D)")
                }
                .padding(.horizontal, 24)
                .padding(.vertical, 12)
                .background(Color(NSColor.windowBackgroundColor))
                .onChange(of: session?.id) { _ in
                    isRenamingSession = false
                }
                
                Divider()

            // Main Message Content or Empty State (Centered & Constrained to Max Width for Readability)
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(spacing: 0) {
                        if let session = session, !session.messages.isEmpty {
                            // One lazy child per SEGMENT, not per message: a
                            // single assistant turn of 50–60k tokens laid out to
                            // 15,000–20,000 pt in one row, which crosses the
                            // compositor's maximum layer and paints blank. A
                            // message that fits the budget still yields exactly
                            // one row, so nothing about a normal conversation
                            // changes.
                            LazyVStack(spacing: 0) {
                                ForEach(transcriptRows(for: session)) { entry in
                                    transcriptRowView(entry, in: session)
                                        .id(entry.row.id)
                                        // The row's own height is the number the
                                        // whiteout hypothesis is about: a lazy
                                        // child taller than the compositor's
                                        // ceiling is realized but never painted.
                                        .onGeometryChange(for: CGFloat.self) { proxy in
                                            proxy.size.height
                                        } action: { height in
                                            transcriptDiagnostics.record(
                                                rowId: entry.row.id,
                                                label: Self.diagnosticLabel(for: entry.row),
                                                height: height
                                            )
                                        }
                                        // The gap belongs between MESSAGES, not
                                        // between rows: rows of one message sit
                                        // flush so a paragraph or a code block
                                        // that was split to fit the budget reads
                                        // continuously instead of breaking at
                                        // every row boundary. For a message that
                                        // was not split this is the same 24 pt
                                        // gap the stack used to apply. The
                                        // padding sits OUTSIDE the measurement,
                                        // so the recorded height is the row's.
                                        .padding(.top, entry.row.isFirst ? 24 : 0)
                                }
                            }
                            // No top padding here: the first row carries the
                            // 24 pt gap itself, and applying it in both places
                            // gave the opening message 48.
                            .padding(.bottom, 24)
                        } else {
                            EmptyWelcomeView(
                                modelName: modelName,
                                isStreamingOffDisk: isStreamingOffDisk
                            )
                            .padding(.top, 48)
                            .padding(.bottom, 32)
                        }
                        Color.clear
                            .frame(height: 1)
                            .id(Self.scrollBottomAnchorID)
                    }
                    .frame(maxWidth: max(600, 800 * zoomManager.zoomScale))
                    .padding(.horizontal, 24)
                    .frame(maxWidth: .infinity)
                    // The floating layer covers the bottom of this view, so the
                    // content reserves its height: an opaque queue card must never
                    // hold the newest message's last lines out of reach.
                    .padding(.bottom, floatingLayerHeight)
                    // The standing history warning covers the top the same way,
                    // and a conversation scrolled back to its first message must
                    // still be reachable under it.
                    .padding(.top, historyWarningHeight)
                    // A first-responder anchor inside the scroll content: the
                    // transcript's keyboard focus lives on this empty NSView, so
                    // `window.firstResponder` can tell the chat body from the
                    // composer, and `enclosingScrollView` is the transcript's
                    // own NSScrollView.
                    .background(
                        TranscriptKeyCatcher(
                            controller: keyboard,
                            onAction: { performKeyboardAction($0) }
                        )
                    )
                }
                // Clicking into the body of the chat moves keyboard focus there
                // (the caret leaves the input box). `simultaneousGesture` rather
                // than `onTapGesture` so buttons, disclosure toggles and text
                // selection inside the transcript keep working; a drag for
                // selecting text does not recognise a tap.
                .simultaneousGesture(
                    TapGesture().onEnded { keyboard.focusTranscript() }
                )
                // One scroll view per CONVERSATION, not one reused across them.
                //
                // A scroll view keeps its content offset when its content is
                // replaced, and it CLAMPS that offset to the new content's height.
                // That clamp is the whiteout: a long conversation scrolled to its
                // tail holds a large offset, the reader switches to a short chat,
                // and the offset is clamped down to the short chat's maximum. The
                // clamp is a geometry change nobody asked for, so the follow
                // policy reads it as the reader moving, unpins, and the next
                // conversation then opens at whatever offset the clamp left —
                // which for a short chat is a position past its own content, so
                // nothing is drawn at all. The transcript is not blank; the
                // viewport is parked outside it.
                //
                // Identified by session so a switch builds a fresh scroll view at
                // offset zero, which is the state every conversation is meant to
                // open in. `followBottomOnFirstAppearance` then lands it on the
                // tail, exactly as it does for a conversation opened at launch.
                .id(session?.id)
                // The follow has ONE owner: the explicit `followBottom` below.
                // `defaultScrollAnchor(.bottom)` used to sit here as well and the
                // two disagreed. It also re-applies whenever the scroll view is
                // created or resized, so switching sessions with the reader
                // scrolled back snapped them to the bottom. Placement on first
                // appearance is handled by the `onAppear` follow instead.
                .onAppear {
                    followBottomOnFirstAppearance(proxy)
                }
                .onDisappear {
                    scrollSuppressionWork?.cancel()
                }
                // A user gesture always wins: it ends any suppression window a
                // follow opened, so a drag during the 200 ms animated follow can
                // still scroll the reader away. A programmatic follow reports
                // `.animating`, never `.interacting`.
                .onScrollPhaseChange { _, newPhase in
                    // The scroll view is the only authority on who is driving.
                    isReaderScrolling = TranscriptFollowPolicy.isReaderDriven(newPhase)
                    if isReaderScrolling {
                        // A gesture, or the momentum of one, always wins over
                        // the suppression window a follow opened.
                        endScrollSuppression()
                    }
                }
                .onChange(of: session?.id) { _ in
                    isPinnedToBottom = true
                    isReaderScrolling = false
                    // Replacing the transcript moves the offset with nobody
                    // touching it: the lazy stack tears one conversation's rows
                    // down and builds another's, and every intermediate geometry
                    // is a large offset change. The policy reads a large offset
                    // change as a drag unless the window says otherwise, and a
                    // switch misread as a drag unpins the conversation the reader
                    // just asked for. Same window an animated follow opens, for
                    // the same reason.
                    beginScrollSuppression()
                    // Switching conversations is the one moment the cache is
                    // certain to hold a previous conversation's parses: nothing
                    // settles, so the turn hook below never fires, and reading
                    // five chats without generating retained five conversations'
                    // worth of parses until one did.
                    if let session {
                        presentationCache.prune(keeping: Set(session.messages.map(\.id)))
                    }
                    guard !landOnCompactedSummary(proxy) else { return }
                    // A switch is the one follow that cannot be a single jump.
                    //
                    // `followBottom` defers by one turn of the run loop, which is
                    // enough for a transcript that grew under a reader who was
                    // already there. It is NOT enough for a transcript that was
                    // just REPLACED: the lazy stack has to lay out a different
                    // conversation, and `scrollTo` resolves its target against
                    // whatever layout exists at that instant. Landing short is
                    // invisible while the reader is pinned — the pin re-follows on
                    // the next geometry change — but a switch that lands short and
                    // then reports a geometry change the policy reads as "the
                    // reader moved" unpins, and the conversation stays parked
                    // wherever the short jump left it. That is the reported blank
                    // chat: the content is all there, above or below the viewport.
                    //
                    // So the switch follows on the same schedule the first
                    // appearance uses, and re-asserts the pin with it: the reader
                    // asked for this conversation, not for a position inside it.
                    followBottomOnFirstAppearance(proxy)
                }
                .onChange(of: session?.messages.count) { _ in
                    guard !landOnCompactedSummary(proxy) else { return }
                    guard isPinnedToBottom else { return }
                    followBottom(proxy, animated: true)
                }
                .onChange(of: isGenerating) { generating in
                    if generating {
                        // A new turn is starting (user sent or a queued prompt fired):
                        // re-pin and jump to the newest message.
                        isPinnedToBottom = true
                        transcriptDiagnostics.beginTurn()
                        followBottom(proxy, animated: true)
                    } else {
                        // The turn settled: emit its numbers once. This is what
                        // makes the whiteout threshold falsifiable. If no row and
                        // no content height crosses the compositor ceiling, the
                        // hypothesis is wrong and segmentation is not the fix.
                        if isPinnedToBottom { followBottom(proxy, animated: true) }
                        if let session {
                            reportTranscriptGeometry(
                                for: session,
                                suffix: "\(session.messages.count)"
                            )
                            presentationCache.prune(keeping: Set(session.messages.map(\.id)))
                        }
                    }
                }
                // A conversation restored from disk is the OTHER reproduction of
                // the whiteout: nothing is generating, so the turn-settle report
                // above never fires, and yet this is the case that was reported
                // (a long agent conversation opens blank until something changes
                // the content height). Report once per session, after the lazy
                // rows have had time to realize and publish their heights.
                .onChange(of: session?.id) {
                    // One diagnostics object serves every conversation this view
                    // shows, so rows built for the previous one must not ride
                    // into this conversation's report.
                    transcriptDiagnostics.beginSession()
                }
                .task(id: session?.id) {
                    guard let session, !session.messages.isEmpty else { return }
                    try? await Task.sleep(nanoseconds: 1_500_000_000)
                    guard !Task.isCancelled, !isGenerating else { return }
                    // Reported on EVERY visit, not once per conversation. The
                    // blank transcript is a SWITCH defect — the conversation drew
                    // correctly, the reader went elsewhere, and coming back drew
                    // nothing — so a report that fires only the first time a
                    // conversation is opened describes the visit that worked.
                    // `beginSession()` clears the repeat latch for this reason.
                    reportTranscriptGeometry(for: session, suffix: "restored")
                }
                // The follow is explicit, off a coarse bucket (about a line) so a
                // turn jumps a few times a second instead of once per chunk:
                // rows are re-segmented as an answer grows, heights change, and
                // nothing else holds the tail. A compaction pass streams into its
                // progress bubble without ever setting `isGenerating`, so it
                // counts as a running turn here too, or it scrolls the first
                // bucket and then stops following.
                .onChange(of: streamFollowBucket) { _ in
                    guard isGenerating || isCompactingConversation, isPinnedToBottom else {
                        return
                    }
                    followBottom(proxy)
                }
                .onScrollGeometryChange(for: TranscriptFollowPolicy.Snapshot.self) { geometry in
                    TranscriptFollowPolicy.Snapshot(
                        offset: geometry.contentOffset.y,
                        contentHeight: geometry.contentSize.height,
                        containerHeight: geometry.containerSize.height
                    )
                } action: { old, new in
                    // Report the geometry the diagnostic needs to prove (or
                    // disprove) the compositor-ceiling hypothesis.
                    transcriptDiagnostics.record(
                        contentHeight: new.contentHeight,
                        viewportHeight: new.containerHeight
                    )
                    // Recorded beside the heights because a blank transcript is
                    // indistinguishable from a scrolled-away one without it: an
                    // offset outside [0, contentHeight - viewportHeight] is
                    // content painted off the viewport, not content that never
                    // laid out.
                    transcriptDiagnostics.record(contentOffset: new.offset)

                    let outcome = TranscriptFollowPolicy.decide(
                        from: old,
                        to: new,
                        isPinned: isPinnedToBottom,
                        isReaderScrolling: isReaderScrolling,
                        isFollowInFlight: isProgrammaticScrollInFlight
                    )
                    if let pin = outcome.pin, pin != isPinnedToBottom {
                        isPinnedToBottom = pin
                    }
                    // Growth the streamed-text bucket cannot see has to be
                    // followed too: a tool-call card landing under a capped
                    // reasoning trace grows the transcript with no new output,
                    // and the trace has stopped growing, so nothing else would
                    // ever bring the card into view. Only a live turn follows
                    // this way: an idle transcript grows because the reader
                    // opened something, and yanking them to the tail for that
                    // would scroll away what they just asked to see.
                    if outcome.follow, isPinnedToBottom,
                       isGenerating || isCompactingConversation {
                        followGrowth(proxy)
                    }
                }
                // Everything the chat column says without moving anything: the
                // queued-prompt card and the composer's notices. Overlay content
                // cannot change this view's size, and sitting inside the
                // transcript's own bounds means nothing overflows or is clipped.
                .overlay(alignment: .bottom) {
                    chatFloatingLayer
                }
                // The standing history warning sits under the header rather than
                // over it: it lasts as long as the store is broken, so covering
                // Stop, the token counts or Tasks would hide them all session.
                .overlay(alignment: .top) {
                    if isHistoryUnavailable {
                        historyWarning
                            .transition(.opacity)
                    }
                }
                .animation(.easeInOut(duration: 0.2), value: isHistoryUnavailable)
            }

            // Floating Bottom Composer (Antigravity Centered Constrained Width)
            VStack(spacing: 0) {
                VStack(alignment: .leading, spacing: 6) {
                    if !pendingImages.isEmpty {
                        attachmentChipsRow()
                    }
                    // Multi-line Expanding Input
                    MacTextEditor(
                        text: promptTextBinding,
                        ownerId: ownerId,
                        placeholder: isGenerating
                            ? "Ask a follow-up to queue (↵) or send now (⌘↵)..."
                            : (isPlanMode
                               ? "Describe what you want built — DynaMoE will plan it first..."
                               : "Ask DynaMoE anything... (Enter to send, Shift+Enter for newline)"),
                        zoomScale: zoomManager.zoomScale,
                        minHeight: composerMinHeight,
                        maxHeight: composerMaxHeight,
                        onContentHeightChange: { composerEditorHeight = $0 },
                        onCommit: {
                            let trimmed = promptText.trimmingCharacters(in: .whitespacesAndNewlines)
                            guard !trimmed.isEmpty || !pendingImages.isEmpty else {
                                // Return in an empty composer brings a dismissed
                                // plan handoff back, the way Crush reopens it.
                                dismissedPlanMessageId = nil
                                return
                            }
                            guard let owner = ownerId else { return }
                            let accepted: Bool
                            if isGenerating {
                                accepted = onQueuePrompt?(owner, trimmed, pendingImages)
                                    ?? onSendMessage(owner, trimmed, pendingImages)
                            } else {
                                accepted = onSendMessage(owner, trimmed, pendingImages)
                            }
                            if accepted {
                                drafts.clear(owner)
                                clearNotice()
                            }
                        },
                        onCommitImmediate: {
                            submitImmediateDraft()
                        },
                        onUserEdit: { text in
                            detectTypedImagePaths(in: text)
                        },
                        onPasteImage: { handlePasteboardImage() },
                        onTextViewReady: { keyboard.composerTextView = $0 }
                    )
                    .frame(height: composerTextEditorHeight)
                    .padding(.horizontal, 4)
                    .padding(.top, 1)
                    
                    // Bottom Controls Bar inside the floating card, in two rows.
                    // The row above says which model is answering and how much it
                    // may reason; the row below carries the switches that change
                    // what a turn is allowed to DO, plus the send controls. One
                    // row carried all of it, and once profile, reasoning, tools,
                    // Turbo and Plan Mode were all present the trailing controls
                    // were squeezed below the width they need to stay usable.
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 8) {
                            // Attachment menu
                            Menu {
                                // Disabled for a model without a tower: the refusal
                                // is the fallback for a drop, not something to walk
                                // the user into from a menu. A disabled row cannot be
                                // activated, so the reason rides on it as a tooltip.
                                Button(action: presentAttachmentPicker) {
                                    Label("Attach Image…", systemImage: "photo.badge.plus")
                                }
                                .disabled(!supportsVision)
                                .help(attachImageHelp)
                                Button(action: { _ = handlePasteboardImage() }) {
                                    Label("Attach from Clipboard", systemImage: "doc.on.clipboard")
                                }
                                .disabled(!supportsVision)
                                .help(attachImageHelp)
                                if !pendingImages.isEmpty {
                                    Divider()
                                    Button(role: .destructive, action: clearAttachments) {
                                        Label("Remove All Attachments", systemImage: "trash")
                                    }
                                }
                            } label: {
                                Image(systemName: pendingImages.isEmpty ? "plus" : "plus.circle.fill")
                                    .font(.system(size: max(10, 12 * zoomManager.zoomScale), weight: .medium))
                                    .foregroundColor(supportsVision ? .secondary : .secondary.opacity(0.5))
                                    .frame(width: max(20, 24 * zoomManager.zoomScale), height: max(20, 24 * zoomManager.zoomScale))
                                    .background(Color.secondary.opacity(0.08))
                                    .clipShape(Circle())
                            }
                            .menuStyle(.borderlessButton)
                            .menuIndicator(.hidden)
                            .fixedSize()
                            .help(attachImageHelp)

                            // Antigravity-Style Model Selector Menu
                            Menu {
                                let systemModels = localModelManager.discoveredModels.filter { $0.isAppleFoundationModel }
                                let cloudModels = localModelManager.discoveredModels.filter { $0.isCloudModel }
                                let weightsModels = localModelManager.discoveredModels.filter {
                                    !$0.isAppleFoundationModel && !$0.isCloudModel
                                }
                                if !systemModels.isEmpty {
                                    Section("System Models") {
                                        ForEach(systemModels) { dm in
                                            discoveredModelMenuButton(dm)
                                        }
                                    }
                                }
                                if !cloudModels.isEmpty {
                                    Section("Cloud Models") {
                                        ForEach(cloudModels) { dm in
                                            discoveredModelMenuButton(dm)
                                        }
                                    }
                                }
                                if weightsModels.isEmpty && systemModels.isEmpty && cloudModels.isEmpty {
                                    Text("No models found in ~/.cache/huggingface/hub")
                                }
                                if !weightsModels.isEmpty {
                                    Section("Discovered Hugging Face Models") {
                                        ForEach(weightsModels) { dm in
                                            discoveredModelMenuButton(dm)
                                        }
                                    }
                                }

                                Divider()

                                if let onOpenSettings = onOpenSettings {
                                    Button(action: { openSettings(.models) }) {
                                        Label("Manage Models in Settings...", systemImage: "gearshape")
                                    }
                                }
                            } label: {
                                HStack(spacing: 5) {
                                    Image(systemName: modelIconName(for: session?.selectedModelName ?? modelName, isCloud: isCloudConversation))
                                        .font(.system(size: max(8.5, 10 * zoomManager.zoomScale)))
                                        .foregroundColor(.purple)
                                    Text(session?.selectedModelName ?? modelName ?? "Select Model")
                                        .font(.system(size: max(9.5, 11.5 * zoomManager.zoomScale), weight: .medium))
                                        .foregroundColor(.primary)
                                        .lineLimit(1)
                                    Image(systemName: "chevron.up.chevron.down")
                                        .font(.system(size: max(6.5, 7.5 * zoomManager.zoomScale), weight: .semibold))
                                        .foregroundColor(.secondary.opacity(0.7))
                                }
                                .padding(.horizontal, 9)
                                .padding(.vertical, 4.5)
                                .background(Color.secondary.opacity(0.08))
                                .cornerRadius(10)
                            }
                            .menuStyle(.borderlessButton)
                            .fixedSize()

                            // Asked of the CONVERSATION, through the same
                            // helper the Reasoning menu uses, so the two
                            // controls cannot disagree about which backend this
                            // chat will run on. The installed-backend OR test
                            // this replaced answered for the composer's model
                            // menu, not this one: with a cloud model installed
                            // and a chat pinned to local weights, the profile
                            // names fell back to the generic local ones for a
                            // model `profileDisplayName` could have named.
                            let sessionIsCloud = isCloudConversation
                            let currentProfileModel = sessionIsCloud
                                ? nil
                                : (session?.selectedModelName ?? modelName)
                            // Profile Selector Menu (Coder / Assistant)
                            Menu {
                                Section("Generation Profile") {
                                    ForEach(ModelProfileType.allCases) { profile in
                                        Button(action: {
                                            onSelectProfile?(profile)
                                        }) {
                                            HStack {
                                                if activeProfile == profile {
                                                    Image(systemName: "checkmark")
                                                }
                                                Label("\(profile.rawValue) (\(profile.profileDisplayName(for: currentProfileModel)))", systemImage: profile.icon)
                                            }
                                        }
                                    }
                                }

                                Divider()

                                if let onOpenSettings = onOpenSettings {
                                    Button(action: { openSettings(.models) }) {
                                        Label("Configure Profiles in Settings...", systemImage: "slider.horizontal.3")
                                    }
                                }
                            } label: {
                                HStack(spacing: 5) {
                                    Image(systemName: activeProfile.icon)
                                        .font(.system(size: max(8.5, 10 * zoomManager.zoomScale)))
                                        .foregroundColor(.purple)
                                    Text(activeProfile.rawValue)
                                        .font(.system(size: max(9.5, 11.5 * zoomManager.zoomScale), weight: .medium))
                                        .foregroundColor(.primary)
                                    Image(systemName: "chevron.up.chevron.down")
                                        .font(.system(size: max(6.5, 7.5 * zoomManager.zoomScale), weight: .semibold))
                                        .foregroundColor(.secondary.opacity(0.7))
                                }
                                .padding(.horizontal, 9)
                                .padding(.vertical, 4.5)
                                .background(Color.purple.opacity(0.12))
                                .cornerRadius(10)
                                .overlay(
                                    RoundedRectangle(cornerRadius: 10)
                                        .stroke(Color.purple.opacity(0.25), lineWidth: 1)
                                )
                            }
                            .menuStyle(.borderlessButton)
                            .fixedSize()
                            .help("Active generation profile: \(activeProfile.profileDisplayName(for: currentProfileModel)) (\(activeProfile.description(for: currentProfileModel)))")

                            // Thinking dropdown beside Model Selector (shown only if the loaded
                            // model supports thinking). Level-capable models (Spark X2.6's
                            // `reasoning_effort`) get High/Low/Off instead of plain on/off.
                            // A CLOUD model has no portable thinking switch, but a
                            // provider that publishes -- or names in a refusal -- an
                            // effort ladder gets its own menu. The values are the
                            // provider's own words (`max`, `none`), which the
                            // engine's two-level ThinkingEffort cannot represent,
                            // so this branch is deliberately separate.
                            if isCloudConversation {
                                Menu {
                                    Button(action: {
                                        setCloudReasoningEffort(nil)
                                    }) {
                                        HStack {
                                            if selectedCloudReasoningEffort == nil {
                                                Image(systemName: "checkmark")
                                            }
                                            Label("Default (Provider Decides)", systemImage: "cloud")
                                        }
                                    }
                                    if cloudReasoningOptions.isEmpty {
                                        Divider()
                                        // "Undiscovered" and "definitely none" are
                                        // different ANSWERS, so the disabled line
                                        // says which one this is. Both keep the
                                        // Settings shortcut: a refusal is recorded
                                        // from one endpoint answer and an override
                                        // typed there outranks it, so hiding the
                                        // route left a wrong "no" with no way out
                                        // short of Test & Sync.
                                        if case .noControl = cloudReasoningChoices {
                                            Button("This model has no reasoning control") {}
                                                .disabled(true)
                                        } else {
                                            Button("No effort levels discovered") {}
                                                .disabled(true)
                                        }
                                        if let onOpenSettings {
                                            Button(action: {
                                                // The reasoning controls live on the
                                                // Cloud Providers pane; land there
                                                // rather than on the default tab.
                                                openSettings(.cloud)
                                            }) {
                                                Label("Configure in Settings…", systemImage: "slider.horizontal.3")
                                            }
                                        }
                                    }
                                    ForEach(cloudReasoningOptions, id: \.self) { option in
                                        Button(action: {
                                            setCloudReasoningEffort(option)
                                        }) {
                                            HStack {
                                                if selectedCloudReasoningEffort == option {
                                                    Image(systemName: "checkmark")
                                                }
                                                Label(
                                                    CloudReasoningVocabulary.displayName(for: option),
                                                    systemImage: "brain"
                                                )
                                            }
                                        }
                                    }
                                } label: {
                                    thinkingMenuLabel(
                                        selectedCloudReasoningEffort.map {
                                            "Reasoning \(CloudReasoningVocabulary.displayName(for: $0))"
                                        } ?? (cloudReasoningOptions.isEmpty ? "Reasoning" : "Reasoning Default"),
                                        // An explicit off is a selection, but
                                        // the pill's lit state means "reasoning
                                        // is on": a provider's `none` (or its
                                        // `off`/`disabled` spelling) must not
                                        // read as an enabled control with the
                                        // word Off in it.
                                        isOn: selectedCloudReasoningEffort.map {
                                            !CloudReasoningVocabulary.meansOff($0)
                                        } ?? false
                                    )
                                }
                                .menuStyle(.borderlessButton)
                                .fixedSize()
                                .help(cloudReasoningHelp)
                                .transition(.opacity.combined(with: .scale))
                            } else if supportsThinking && !isCloudConversation && !modelEffortLadder.isEmpty {
                                // A family that names its own ladder (NemoChonk's
                                // `low`/`high`/`max`) gets THAT ladder, not the
                                // engine's two-level pair: `max` is a level the
                                // checkpoint was trained to read, and a menu that
                                // could not name it hid it.
                                Menu {
                                    ForEach(modelEffortLadder, id: \.self) { option in
                                        Button(action: {
                                            setModelEffort(option)
                                        }) {
                                            HStack {
                                                if isThinkingEnabled && effectiveModelEffort == option {
                                                    Image(systemName: "checkmark")
                                                }
                                                Label(
                                                    CloudReasoningVocabulary.displayName(for: option),
                                                    systemImage: "brain"
                                                )
                                            }
                                        }
                                    }

                                    Divider()

                                    Button(action: {
                                        setModelEffort(nil)
                                    }) {
                                        HStack {
                                            if isThinkingEnabled && isModelEffortDefault {
                                                Image(systemName: "checkmark")
                                            }
                                            Label("Default", systemImage: "gearshape")
                                        }
                                    }
                                    .help(modelEffortDefaultHelp)

                                    Button(action: {
                                        onSetThinking?(false, nil)
                                    }) {
                                        HStack {
                                            if !isThinkingEnabled {
                                                Image(systemName: "checkmark")
                                            }
                                            Label("Thinking Off (Direct Response)", systemImage: "bolt.slash")
                                        }
                                    }
                                } label: {
                                    thinkingMenuLabel(
                                        isThinkingEnabled
                                            ? "Thinking \(CloudReasoningVocabulary.displayName(for: effectiveModelEffort))"
                                            : "Thinking Off",
                                        isOn: isThinkingEnabled
                                    )
                                }
                                .menuStyle(.borderlessButton)
                                .fixedSize()
                                .help(isThinkingEnabled
                                    ? "Graded thinking level: \(effectiveModelEffort)"
                                    : "Direct response without thinking is enabled")
                                .transition(.opacity.combined(with: .scale))
                            } else if supportsThinking && !isCloudConversation && supportsThinkingLevels {
                                let activeEffort: ThinkingEffort? = isThinkingEnabled ? (thinkingEffort ?? .high) : nil
                                Menu {
                                    Button(action: {
                                        onSetThinking?(true, .high)
                                    }) {
                                        HStack {
                                            if activeEffort == .high {
                                                Image(systemName: "checkmark")
                                            }
                                            Label("Thinking High (Full Reasoning)", systemImage: "brain.head.profile")
                                        }
                                    }

                                    Button(action: {
                                        onSetThinking?(true, .low)
                                    }) {
                                        HStack {
                                            if activeEffort == .low {
                                                Image(systemName: "checkmark")
                                            }
                                            Label("Thinking Low (Brief Reasoning)", systemImage: "brain")
                                        }
                                    }

                                    Button(action: {
                                        onSetThinking?(false, nil)
                                    }) {
                                        HStack {
                                            if activeEffort == nil {
                                                Image(systemName: "checkmark")
                                            }
                                            Label("Thinking Off (Direct Response)", systemImage: "bolt.slash")
                                        }
                                    }
                                } label: {
                                    thinkingMenuLabel(
                                        isThinkingEnabled
                                            ? "Thinking \(activeEffort?.rawValue.capitalized ?? "High")"
                                            : "Thinking Off",
                                        isOn: isThinkingEnabled
                                    )
                                }
                                .menuStyle(.borderlessButton)
                                .fixedSize()
                                .help(isThinkingEnabled ? "Graded thinking level: \(activeEffort?.rawValue ?? "high")" : "Direct response without thinking is enabled")
                                .transition(.opacity.combined(with: .scale))
                            } else if supportsThinking && !isCloudConversation {
                                Menu {
                                    Button(action: {
                                        onSetThinking?(true, nil)
                                    }) {
                                        HStack {
                                            if isThinkingEnabled {
                                                Image(systemName: "checkmark")
                                            }
                                            Label("Thinking On (Reasoning Process)", systemImage: "brain.head.profile")
                                        }
                                    }

                                    Button(action: {
                                        onSetThinking?(false, nil)
                                    }) {
                                        HStack {
                                            if !isThinkingEnabled {
                                                Image(systemName: "checkmark")
                                            }
                                            Label("Thinking Off (Direct Response)", systemImage: "bolt.slash")
                                        }
                                    }
                                } label: {
                                    thinkingMenuLabel(
                                        isThinkingEnabled ? "Thinking On" : "Thinking Off",
                                        isOn: isThinkingEnabled
                                    )
                                }
                                .menuStyle(.borderlessButton)
                                .fixedSize()
                                .help(isThinkingEnabled ? "Thinking / Reasoning is enabled for this model" : "Direct response without thinking is enabled")
                                .transition(.opacity.combined(with: .scale))
                            }

                            Spacer(minLength: 8)

                            // Real-time Prompt Token Counter, right-aligned on the
                            // row that says who is answering: it prices the prompt
                            // against the model and reasoning choices beside it.
                            if promptTokenCount > 0 {
                                HStack(spacing: 3.5) {
                                    Image(systemName: "number.circle.fill")
                                        .font(.system(size: max(8, 9.5 * zoomManager.zoomScale), weight: .semibold))
                                        .foregroundColor(.secondary)
                                    Text("\(promptTokenCount.formatted()) \(promptTokenCount == 1 ? "token" : "tokens")")
                                        .font(.system(size: max(9, 11 * zoomManager.zoomScale), weight: .medium, design: .monospaced))
                                        .foregroundColor(.secondary)
                                }
                                .padding(.horizontal, 7)
                                .padding(.vertical, 4.5)
                                .background(Color.secondary.opacity(0.06))
                                .cornerRadius(8)
                                .help("Real-time token count of current prompt input")
                                .transition(.opacity.combined(with: .scale(scale: 0.95)))
                            }
                        }
                        .fixedSize(horizontal: false, vertical: true)

                        HStack(spacing: 8) {
                            // Working Directory pill — the row's LEADING control,
                            // so Tools / Turbo / Plan shift right and the mic and
                            // send stay pinned right by the Spacer below.
                            //
                            // Per conversation, like Tools and Plan: two sessions
                            // can run at once and each works in its own project.
                            // The system default lives in Settings and is what a
                            // NEW chat inherits; this menu is the per-chat answer.
                            workingDirectoryMenu

                            // Agent Tools On/Off Dropdown
                            Menu {
                                Button(action: {
                                    onToggleAgentTools?(true)
                                }) {
                                    HStack {
                                        if isAgentToolsEnabled {
                                            Image(systemName: "checkmark")
                                        }
                                        Label("Agent Tools On (Shell & File Execution)", systemImage: "wrench.and.screwdriver.fill")
                                    }
                                }

                                Button(action: {
                                    onToggleAgentTools?(false)
                                }) {
                                    HStack {
                                        if !isAgentToolsEnabled {
                                            Image(systemName: "checkmark")
                                        }
                                        Label("Agent Tools Off", systemImage: "wrench.and.screwdriver")
                                    }
                                }
                            } label: {
                                HStack(spacing: 5) {
                                    Image(systemName: isAgentToolsEnabled ? "wrench.and.screwdriver.fill" : "wrench.and.screwdriver")
                                        .font(.system(size: max(8.5, 10 * zoomManager.zoomScale)))
                                        .foregroundColor(isAgentToolsEnabled ? .indigo : .secondary)
                                    Text(isAgentToolsEnabled ? "Tools On" : "Tools Off")
                                        .font(.system(size: max(9.5, 11.5 * zoomManager.zoomScale), weight: .medium))
                                        .foregroundColor(isAgentToolsEnabled ? .primary : .secondary)
                                    Image(systemName: "chevron.up.chevron.down")
                                        .font(.system(size: max(6.5, 7.5 * zoomManager.zoomScale), weight: .semibold))
                                        .foregroundColor(.secondary.opacity(0.7))
                                }
                                .padding(.horizontal, 9)
                                .padding(.vertical, 4.5)
                                .background(isAgentToolsEnabled ? Color.indigo.opacity(0.12) : Color.secondary.opacity(0.08))
                                .cornerRadius(10)
                                .overlay(
                                    RoundedRectangle(cornerRadius: 10)
                                        .stroke(isAgentToolsEnabled ? Color.indigo.opacity(0.3) : Color.clear, lineWidth: 1)
                                )
                            }
                            .menuStyle(.borderlessButton)
                            .fixedSize()
                            .disabled(isPlainChatOnlyBackend)
                            .help(isAppleFoundationModelActive
                                  ? "Agent tools require a model with function calling — Apple Foundation Model runs in plain chat mode"
                                  : (isCloudConversation
                                     ? (isAgentToolsEnabled
                                        ? "Agent mode is enabled: the provider's native function calling runs shell, file, and search tools"
                                        : "Agent mode is disabled")
                                     : (isAgentToolsEnabled ? "Agent mode is enabled: Model can run shell commands, inspect, and edit files" : "Agent mode is disabled")))
                            .transition(.opacity.combined(with: .scale))

                            // Turbo Mode (Auto-Approve) Toggle when tools are active
                            if isAgentToolsEnabled && !isPlainChatOnlyBackend {
                                Button(action: {
                                    isTurboModeEnabled.toggle()
                                }) {
                                    HStack(spacing: 4) {
                                        Image(systemName: isTurboModeEnabled ? "bolt.fill" : "shield.lefthalf.filled")
                                            .font(.system(size: max(8.5, 10 * zoomManager.zoomScale)))
                                            .foregroundColor(isTurboModeEnabled ? .orange : .blue)
                                        Text(isTurboModeEnabled ? "Turbo On" : "Safe Mode")
                                            .font(.system(size: max(9.5, 11.5 * zoomManager.zoomScale), weight: .medium))
                                            .foregroundColor(isTurboModeEnabled ? .orange : .primary)
                                    }
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 4.5)
                                    .background(isTurboModeEnabled ? Color.orange.opacity(0.12) : Color.blue.opacity(0.08))
                                    .cornerRadius(10)
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 10)
                                            .stroke(isTurboModeEnabled ? Color.orange.opacity(0.35) : Color.blue.opacity(0.25), lineWidth: 1)
                                    )
                                }
                                .buttonStyle(.plain)
                                .fixedSize()
                                .help(isTurboModeEnabled ? "Turbo Mode is ON: Model executes file writes and shell commands automatically without individual approval." : "Safe Mode: Requires confirmation before executing state-changing actions.")
                                .transition(.opacity.combined(with: .scale))
                            }

                            // Plan Mode pill. Next to Turbo because both change what a
                            // turn is allowed to DO, but unlike Turbo (app-wide) this is
                            // per conversation, like the Tools toggle beside it. Shown
                            // even while tools are OFF: entering plan mode arms them,
                            // and hiding the only way in would hide that.
                            //
                            // Labelled by what a click DOES when plan mode is off and
                            // by what is ACTIVE when it is on, because "Code Mode" on a
                            // button read as an offer to switch back to a mode the
                            // conversation was already in.
                            if !isPlainChatOnlyBackend {
                                Button(action: {
                                    onSetPlanMode?(!isPlanMode)
                                }) {
                                    HStack(spacing: 4) {
                                        Image(systemName: isPlanMode ? "checklist" : "chevron.left.forwardslash.chevron.right")
                                            .font(.system(size: max(8.5, 10 * zoomManager.zoomScale)))
                                            .foregroundColor(isPlanMode ? .purple : .secondary)
                                        Text(isPlanMode ? "Plan Mode" : "Plan")
                                            .font(.system(size: max(9.5, 11.5 * zoomManager.zoomScale), weight: .medium))
                                            .foregroundColor(isPlanMode ? .purple : .secondary)
                                    }
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 4.5)
                                    .background(isPlanMode ? Color.purple.opacity(0.12) : Color.secondary.opacity(0.08))
                                    .cornerRadius(10)
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 10)
                                            .stroke(isPlanMode ? Color.purple.opacity(0.4) : Color.clear, lineWidth: 1)
                                    )
                                }
                                .buttonStyle(.plain)
                                .fixedSize()
                                .keyboardShortcut("p", modifiers: [.command, .shift])
                                .disabled(isModeChangeLocked)
                                .opacity(isModeChangeLocked ? 0.45 : 1)
                                .accessibilityLabel(isPlanMode ? "Plan Mode is on" : "Enter Plan Mode")
                                .help(planPillHelp)
                                .transition(.opacity.combined(with: .scale))
                            }

                            Spacer(minLength: 8)

                            // Mic Button
                            Button(action: {}) {
                                Image(systemName: "mic")
                                    .font(.system(size: max(10, 13 * zoomManager.zoomScale)))
                                    .foregroundColor(.secondary)
                                    .frame(width: max(20, 24 * zoomManager.zoomScale), height: max(20, 24 * zoomManager.zoomScale))
                            }
                            .buttonStyle(.plain)

                            // Send / Stop / Queue Buttons
                            // A manual /compact also gets the Stop control: it runs
                            // for minutes and has no generation attached, so this is
                            // the only way to interrupt it.
                            if isGenerating || isCompactingConversation {
                                HStack(spacing: 8) {
                                    if isGenerating,
                                       !promptText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !pendingImages.isEmpty {
                                        Button(action: {
                                            guard let owner = ownerId else { return }
                                            let trimmed = promptText.trimmingCharacters(in: .whitespacesAndNewlines)
                                            guard !trimmed.isEmpty || !pendingImages.isEmpty else { return }
                                            let accepted: Bool
                                            if let queueAction = onQueuePrompt {
                                                accepted = queueAction(owner, trimmed, pendingImages)
                                            } else {
                                                accepted = onSendMessage(owner, trimmed, pendingImages)
                                            }
                                            if accepted {
                                                drafts.clear(owner)
                                                clearNotice()
                                            }
                                        }) {
                                            Image(systemName: "tray.and.arrow.down.fill")
                                                .font(.system(size: max(11, 14 * zoomManager.zoomScale), weight: .semibold))
                                                .foregroundColor(.purple)
                                                .frame(width: max(20, 26 * zoomManager.zoomScale), height: max(20, 26 * zoomManager.zoomScale))
                                                .background(Color.purple.opacity(0.12))
                                                .clipShape(Circle())
                                        }
                                        .buttonStyle(.plain)
                                        .help("Queue message for next turn (↵)")

                                        Button(action: {
                                            submitImmediateDraft()
                                        }) {
                                            Image(systemName: "bolt.circle.fill")
                                                .font(.system(size: max(20, 26 * zoomManager.zoomScale)))
                                                .foregroundColor(.orange)
                                        }
                                        .buttonStyle(.plain)
                                        .disabled(isImmediateSendPending)
                                        .help("Interrupt and send immediately (⌘↵)")
                                    }

                                    Button(action: onStopGeneration) {
                                        Image(systemName: "stop.circle.fill")
                                            .font(.system(size: max(20, 26 * zoomManager.zoomScale)))
                                            .foregroundColor(.red)
                                    }
                                    .buttonStyle(.plain)
                                    .help(isCompactingConversation ? "Stop compacting" : "Stop generating")
                                }
                            } else {
                                // Slash commands are backend-independent app actions
                                // (/compact runs on the system model), so the button
                                // must dispatch them even with no weights model
                                // loaded instead of dying silently like a chat send.
                                let draftIsCommand = ChatCommand.parse(promptText) != nil
                                Button(action: {
                                    guard let owner = ownerId else { return }
                                    let trimmed = promptText.trimmingCharacters(in: .whitespacesAndNewlines)
                                    if (!trimmed.isEmpty || !pendingImages.isEmpty) && (isModelLoaded || ChatCommand.parse(trimmed) != nil) {
                                        if onSendMessage(owner, trimmed, pendingImages) {
                                            drafts.clear(owner)
                                            clearNotice()
                                        }
                                    }
                                }) {
                                    Image(systemName: "arrow.right.circle.fill")
                                        .font(.system(size: max(20, 26 * zoomManager.zoomScale)))
                                        .foregroundColor(promptText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || (!isModelLoaded && !draftIsCommand) ? .secondary.opacity(0.3) : .purple)
                                }
                                .buttonStyle(.plain)
                                .disabled((promptText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && pendingImages.isEmpty) || (!isModelLoaded && !draftIsCommand))
                                .help(isModelLoaded || draftIsCommand ? "Send Message" : "Load a model first")
                            }
                        }
                        // The working directory pill is the row's leading control,
                        // so the row starts where the model selector above does: one
                        // attach button plus the row's own spacing in from the
                        // card's leading edge.
                        .padding(.leading, max(20, 24 * zoomManager.zoomScale) + 8)
                        .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .padding(12)
                .background(Color(NSColor.controlBackgroundColor))
                .cornerRadius(18)
                .overlay(
                    RoundedRectangle(cornerRadius: 18)
                        .stroke(
                            isAttachmentDropTargeted && supportsVision
                                ? Color.purple.opacity(0.65)
                                : Color.primary.opacity(0.09),
                            lineWidth: isAttachmentDropTargeted && supportsVision ? 2 : 1
                        )
                )
                .onDrop(
                    of: [UTType.fileURL, UTType.image],
                    isTargeted: $isAttachmentDropTargeted,
                    perform: handleAttachmentDrop
                )
                .shadow(color: Color.black.opacity(0.06), radius: 10, x: 0, y: 4)
                .frame(maxWidth: max(600, 800 * zoomManager.zoomScale))
                .padding(.horizontal, 24)
                .padding(.vertical, 14)
                .frame(maxWidth: .infinity)
            }
            .background(Color(NSColor.windowBackgroundColor))
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            if subagentManager.isDrawerOpen {
                Divider()
                SubagentInspectorView(sessionId: session?.id, onClose: {
                    withAnimation(.easeInOut(duration: 0.2)) {
                        subagentManager.isDrawerOpen = false
                    }
                })
                .transition(.move(edge: .trailing))
            }
        }
        .onAppear {
            updateTokenCount(for: promptText)
        }
        // A conversation switch swaps the whole composer's contents. Everything
        // view-local that described the previous chat is dropped here; the text
        // and the staged images are not view-local any more (they live in the
        // draft store, keyed by conversation), and the edit revision is the
        // draft's own, so a switch is not an edit.
        .onChange(of: session?.id) { newId in
            composerNotice = nil
            noticeDismissTask?.cancel()
            noticeDismissTask = nil
            composerEditorHeight = 0
            isAttachmentDropTargeted = false
            cancelSessionRename()
            updateTokenCount(for: drafts.text(for: newId))
            if drafts.draft(for: newId).imagesReleased {
                showNotice(Self.releasedImagesMessage, kind: .warning)
                drafts.acknowledgeReleasedImages(newId)
            } else if let queued = drafts.takePendingNotice(newId) {
                // One notice slot: a queued notice is left for the next switch
                // rather than dropped when the release warning takes this one.
                showNotice(queued.text, kind: queued.kind)
            }
        }
        .onChange(of: promptText) { newText in
            updateTokenCount(for: newText)
        }
        .onChange(of: tokenizer != nil) { _ in
            updateTokenCount(for: promptText)
        }
        // A refusal is about the model that was selected when it was raised, so a
        // switch has to retract it. Staging survives a switch, so a model that
        // cannot see what is already staged has to say so.
        .onChange(of: supportsVision) { canSeeImages in
            if canSeeImages {
                // The refusal is retracted; a decode that is still running is not
                // a refusal, and clearing it would drop "Preparing image…" while
                // the image it names is still being prepared.
                if composerNotice?.kind != .progress { clearNotice() }
            } else if !pendingImages.isEmpty {
                showNotice(
                    ImageAttachmentMessages.cannotSeeImagesSend(modelName: modelName),
                    kind: .warning
                )
            }
        }
        .onPreferenceChange(FloatingLayerHeight.self) { height in
            floatingLayerHeight = height
        }
        .onPreferenceChange(HistoryWarningHeight.self) { height in
            historyWarningHeight = height
        }
    }

    /// Runs one classified keyboard shortcut against this view's live state.
    /// Called by `ChatKeyboardController`'s local key monitor through the
    /// `TranscriptKeyCatcher` anchor.
    private func performKeyboardAction(_ action: ChatKeyboardAction) {
        switch action {
        case .selectPreviousChat:
            onSelectPreviousSession?()
        case .selectNextChat:
            onSelectNextSession?()
        case .focusTranscript:
            keyboard.focusTranscript()
        case .focusComposer:
            keyboard.focusComposer()
        case .scroll(let step):
            // Keyboard scrolling is reader-driven, but it reports no gesture
            // phase, so `TranscriptFollowPolicy` cannot unpin for it: say so
            // explicitly, or a streaming turn would keep following and undo the
            // scroll.
            switch step {
            case .lineUp, .pageUp, .toTop:
                isPinnedToBottom = false
            case .toBottom:
                // Jumping to the tail re-pins, so streaming follows again.
                isPinnedToBottom = true
            case .lineDown, .pageDown:
                // Stay as we are: the geometry change re-pins within 48 pt of
                // the tail through `TranscriptFollowPolicy.reattachDistance`.
                break
            }
            keyboard.scrollTranscript(by: step)
        }
    }

    /// Submits the current draft through the async immediate-send path
    /// (Cmd-Return / bolt button). Rejects a second submission for the SAME
    /// conversation while one is in flight: the send suspends until any
    /// generation teardown finishes, so without this guard the same draft
    /// would be queued twice. Another conversation is not blocked, because the
    /// send belongs to the one it was submitted from.
    private func submitImmediateDraft() {
        guard let owner = ownerId else { return }
        let draft = drafts.draft(for: owner)
        let trimmed = draft.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard (!trimmed.isEmpty || !draft.images.isEmpty), pendingImmediateSends[owner] == nil else { return }
        let imagesToSend = draft.images
        guard let immediate = onSendImmediate else {
            if onSendMessage(owner, trimmed, imagesToSend) {
                drafts.clear(owner)
                if owner == ownerId { clearNotice() }
            }
            return
        }
        // Capture the submitted draft so a newer edit made while the send is
        // in flight survives. Compare the revision, not just the text: the user
        // could edit away and back to the same string, and a text match would
        // then clear a draft they intentionally re-typed. The revision belongs
        // to the conversation, so switching chats cannot move it.
        let submitted = draft.text
        let submittedRevision = draft.revision
        pendingImmediateSends[owner] = submitted
        Task {
            if await immediate(owner, trimmed, imagesToSend),
               drafts.clear(owner, ifRevisionMatches: submittedRevision),
               owner == ownerId {
                clearNotice()
            }
            if pendingImmediateSends[owner] == submitted {
                pendingImmediateSends[owner] = nil
            }
        }
    }

    // MARK: - Floating Chat Layer

    /// Height the floating layer covers at the bottom of the transcript, reported
    /// up so the scroll content can reserve exactly that much.
    private struct FloatingLayerHeight: PreferenceKey {
        static let defaultValue: CGFloat = 0
        static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
            value = max(value, nextValue())
        }
    }

    /// Everything the chat column says without moving anything. The queued-prompt
    /// card and the notices are drawn over the bottom of the transcript instead of
    /// inset into the composer's rows: the composer's height is what sizes the
    /// transcript above it, so a queue entry or a refused drop must never reach it.
    /// Overlay content cannot change its host's size, and because this sits inside
    /// the transcript's own bounds nothing overflows or is clipped.
    @ViewBuilder
    private var chatFloatingLayer: some View {
        VStack(spacing: 6) {
            if let plan = readyPlanMessage {
                planHandoffBar(plan)
                    .transition(.opacity)
            }
            if let queued = session?.queuedPrompts, !queued.isEmpty {
                queuedPromptsCard(queued)
                    .transition(.opacity)
            }
            ForEach(layerNotices) { notice in
                // Closest to the composer is what the notice is about. None of
                // them takes a click: the transcript under it is live.
                StatusNoticeBubble(notice: notice, zoomScale: zoomManager.zoomScale)
                    .allowsHitTesting(false)
                    .transition(.opacity)
            }
        }
        .frame(maxWidth: max(600, 800 * zoomManager.zoomScale))
        .padding(.horizontal, 24)
        .padding(.bottom, 10)
        .background(
            GeometryReader { proxy in
                Color.clear.preference(key: FloatingLayerHeight.self, value: proxy.size.height)
            }
        )
        .animation(.easeInOut(duration: 0.15), value: session?.queuedPrompts.count ?? 0)
        .animation(.easeInOut(duration: 0.15), value: readyPlanMessage?.id)
        .animation(.easeInOut(duration: 0.15), value: layerNotices)
    }

    /// The plan handoff: Crush's "ready to start coding?" prompt, placed where the
    /// user is already looking when a turn ends. It asks the one question plan
    /// mode exists to ask — approve (optionally with Turbo) or revise — and it
    /// deliberately offers no way to start coding without leaving plan mode, so
    /// approving is what re-arms the write tools.
    @ViewBuilder
    private func planHandoffBar(_ plan: ChatMessage) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Image(systemName: "checklist")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundColor(.purple)
                Text("Plan ready")
                    .font(.system(size: max(10, 12 * zoomManager.zoomScale), weight: .bold))
                Spacer(minLength: 0)
                Button(action: {
                    dismissedPlanMessageId = plan.id
                }) {
                    Image(systemName: "xmark")
                        .font(.system(size: 9, weight: .bold))
                        .foregroundColor(.secondary)
                        .padding(4)
                        .background(Color.secondary.opacity(0.1))
                        .clipShape(Circle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Dismiss the plan prompt")
                .help("Dismiss this prompt. Press Return in an empty composer to bring it back.")
            }

            Text("Approve to switch this conversation to Code Mode and start implementing.")
                .font(.system(size: max(9.5, 11 * zoomManager.zoomScale)))
                .foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            HStack(spacing: 8) {
                Button(action: { onApprovePlan?(false) }) {
                    HStack(spacing: 5) {
                        Image(systemName: "play.fill")
                            .font(.system(size: 9))
                        Text("Start coding")
                            .font(.system(size: max(9.5, 11 * zoomManager.zoomScale), weight: .semibold))
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(Color.purple.opacity(0.9))
                    .foregroundColor(.white)
                    .cornerRadius(6)
                }
                .buttonStyle(.plain)
                .disabled(isModeChangeLocked)
                .opacity(isModeChangeLocked ? 0.45 : 1)
                .help(isModeChangeLocked
                    ? "Wait for this chat's turn to finish before starting the implementation"
                    : "Switch to Code Mode and start implementing the plan")

                Button(action: { onApprovePlan?(true) }) {
                    HStack(spacing: 5) {
                        Image(systemName: "bolt.fill")
                            .font(.system(size: 9))
                        Text("Code with Turbo")
                            .font(.system(size: max(9.5, 11 * zoomManager.zoomScale), weight: .medium))
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(Color.orange.opacity(0.14))
                    .foregroundColor(.orange)
                    .cornerRadius(6)
                }
                .buttonStyle(.plain)
                .disabled(isModeChangeLocked)
                .opacity(isModeChangeLocked ? 0.45 : 1)
                .help(isModeChangeLocked
                    ? "Wait for this chat's turn to finish before starting the implementation"
                    : "Enable Turbo Mode, switch to Code Mode, and start implementing without per-action approval")

                Button(action: {
                    dismissedPlanMessageId = plan.id
                    drafts.mutate(ownerId) {
                        if !$0.text.isEmpty { $0.text += "\n" }
                        $0.text += "Revise the plan: "
                    }
                    isInputFocused = true
                }) {
                    Text("Revise plan")
                        .font(.system(size: max(9.5, 11 * zoomManager.zoomScale), weight: .medium))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(Color.secondary.opacity(0.09))
                        .foregroundColor(.primary)
                        .cornerRadius(6)
                }
                .buttonStyle(.plain)
                .help("Stay in plan mode and send feedback in the composer")

                Spacer(minLength: 0)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(NSColor.controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
        .overlay(
            RoundedRectangle(cornerRadius: 12)
                .stroke(Color.purple.opacity(0.35), lineWidth: 1)
        )
        .shadow(color: Color.black.opacity(0.14), radius: 10, x: 0, y: 4)
    }

    /// The notices this layer shows, in the order they stack. The window and the
    /// composer can hold the same sentence at once, and a fact repeated on two
    /// pills reads as two problems, so `stacked` keeps one copy.
    private var layerNotices: [StatusNotice] {
        StatusNoticePolicy.stacked(window: windowNotice, composer: composerNotice)
    }

    /// Height the standing history warning covers at the top of the transcript,
    /// reported up so the scroll content can reserve exactly that much.
    private struct HistoryWarningHeight: PreferenceKey {
        static let defaultValue: CGFloat = 0
        static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
            value = max(value, nextValue())
        }
    }

    /// Shown when the store reports persistence as unavailable. The specific
    /// cause varies (unopenable folder, a failed read or write, encoding failure,
    /// failed cleanup), and a listing failure means existing conversations may not
    /// have loaded, so the wording covers both reading and saving rather than
    /// blaming the folder or promising the failure only affects future saves.
    ///
    /// It floats over the transcript rather than insetting it: a banner that
    /// pushes the conversation down moves the very thing it is warning about. The
    /// solid background is what keeps it readable over the messages beneath it.
    @ViewBuilder
    private var historyWarning: some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundColor(.orange)
                .font(.system(size: 13))
            VStack(alignment: .leading, spacing: 1) {
                Text("Chat history is unavailable")
                    .font(.system(size: 12, weight: .semibold))
                Text("DynaMoE couldn't read or save chat history. Existing conversations may not appear, and recent ones may not persist between launches.")
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(NSColor.controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 10))
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .stroke(Color.orange.opacity(0.45), lineWidth: 1)
        )
        .shadow(color: Color.black.opacity(0.14), radius: 10, x: 0, y: 4)
        .padding(.horizontal, 12)
        .padding(.top, 6)
        .allowsHitTesting(false)
        .background(
            GeometryReader { proxy in
                Color.clear.preference(key: HistoryWarningHeight.self, value: proxy.size.height)
            }
        )
    }

    /// The queued-prompt rows. Capped and internally scrollable because the card
    /// floats: a long queue must not swallow the conversation it queues into.
    private func queuedPromptsCard(_ queued: [QueuedPrompt]) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "tray.full.fill")
                    .font(.system(size: max(9, 11 * zoomManager.zoomScale), weight: .semibold))
                    .foregroundColor(.purple)
                Text("QUEUED")
                    .font(.system(size: max(9, 10.5 * zoomManager.zoomScale), weight: .bold))
                    .foregroundColor(.purple)
                Text("(\(queued.count))")
                    .font(.system(size: max(9, 10.5 * zoomManager.zoomScale), weight: .semibold, design: .monospaced))
                    .foregroundColor(.secondary)

                Spacer()

                Text(isGenerating ? "Will run automatically next turn" : "Waiting to send")
                    .font(.system(size: max(8.5, 10 * zoomManager.zoomScale), weight: .medium))
                    .foregroundColor(.secondary)
            }
            .padding(.horizontal, 4)

            ScrollView(.vertical, showsIndicators: true) {
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(queued) { item in
                        HStack(spacing: 8) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(item.text)
                                    .font(.system(size: max(10, 12 * zoomManager.zoomScale)))
                                    .foregroundColor(.primary)
                                    .lineLimit(2)
                                    .truncationMode(.tail)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                if let count = item.attachments?.count, count > 0 {
                                    Label(
                                        "\(count) image\(count == 1 ? "" : "s")",
                                        systemImage: "photo"
                                    )
                                    .font(.system(size: max(8.5, 9.5 * zoomManager.zoomScale), weight: .medium))
                                    .foregroundColor(.secondary)
                                }
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)

                            HStack(spacing: 6) {
                                Button(action: {
                                    sendQueuedPromptNow(item)
                                }) {
                                    HStack(spacing: 3) {
                                        Image(systemName: "bolt.fill")
                                            .font(.system(size: max(8.5, 9.5 * zoomManager.zoomScale)))
                                        Text("Send Now")
                                            .font(.system(size: max(9, 11 * zoomManager.zoomScale), weight: .medium))
                                    }
                                    .padding(.horizontal, 7)
                                    .padding(.vertical, 3.5)
                                    .background(Color.orange.opacity(0.15))
                                    .foregroundColor(.orange)
                                    .cornerRadius(6)
                                }
                                .buttonStyle(.plain)
                                .disabled(sendingQueuedIds.contains(item.id))
                                .help("Send this message now (interrupts current turn)")

                                Button(action: {
                                    let owner = ownerId
                                    drafts.mutate(owner) { $0.text = item.text }
                                    clearNotice()
                                    // Read the bytes before dropping the queue
                                    // entry: removal now deletes the assets, so
                                    // pulling the prompt back must copy first.
                                    let queuedRefs = item.attachments ?? []
                                    Task {
                                        let images = await Task.detached(priority: .userInitiated) {
                                            ImageAttachmentStore.shared.preparedImages(for: queuedRefs)
                                        }.value
                                        drafts.mutate(owner) { $0.images = images }
                                        onRemoveQueuedPrompt?(item.id)
                                    }
                                }) {
                                    Image(systemName: "pencil")
                                        .font(.system(size: max(9, 11 * zoomManager.zoomScale)))
                                        .foregroundColor(.secondary)
                                        .frame(width: max(18, 22 * zoomManager.zoomScale), height: max(18, 22 * zoomManager.zoomScale))
                                        .background(Color.secondary.opacity(0.08))
                                        .clipShape(Circle())
                                }
                                .buttonStyle(.plain)
                                .disabled(sendingQueuedIds.contains(item.id))
                                .help("Edit prompt in composer")

                                Button(action: {
                                    onRemoveQueuedPrompt?(item.id)
                                }) {
                                    Image(systemName: "xmark")
                                        .font(.system(size: max(8, 10 * zoomManager.zoomScale), weight: .bold))
                                        .foregroundColor(.secondary)
                                        .frame(width: max(18, 22 * zoomManager.zoomScale), height: max(18, 22 * zoomManager.zoomScale))
                                        .background(Color.secondary.opacity(0.08))
                                        .clipShape(Circle())
                                }
                                .buttonStyle(.plain)
                                .disabled(sendingQueuedIds.contains(item.id))
                                .help("Remove from queue")
                            }
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 7)
                        .background(Color.primary.opacity(0.04))
                        .cornerRadius(10)
                        .overlay(
                            RoundedRectangle(cornerRadius: 10)
                                .stroke(Color.primary.opacity(0.06), lineWidth: 1)
                        )
                    }
                }
            }
            .frame(maxHeight: max(120, 200 * zoomManager.zoomScale))
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .background(Color(NSColor.controlBackgroundColor))
        .cornerRadius(14)
        .overlay(
            RoundedRectangle(cornerRadius: 14)
                .stroke(Color.purple.opacity(0.2), lineWidth: 1)
        )
        .shadow(color: Color.black.opacity(0.08), radius: 12, x: 0, y: 4)
    }

    // MARK: - Image Attachments

    /// Stages an image in the draft it was requested for. Only a send persists
    /// it, so an abandoned draft leaves nothing on disk.
    ///
    /// `owner` is captured BEFORE the preparation suspension: an image can
    /// finish preparing after the reader has selected another conversation, and
    /// it belongs to the draft it was dropped on, never to the visible one.
    private func stageAttachment(
        _ image: PreparedImage,
        owner: UUID?,
        canSeeImages: Bool
    ) {
        guard let owner else { return }
        guard canSeeImages else {
            showNoticeIfVisible(
                ImageAttachmentMessages.cannotSeeImagesAttach(modelName: modelName),
                kind: .warning,
                owner: owner
            )
            return
        }
        let current = drafts.draft(for: owner)
        guard current.images.count < ImageAttachmentPreparer.maxImagesPerMessage else {
            showNoticeIfVisible(
                ImageAttachmentError.tooManyImages(
                    limit: ImageAttachmentPreparer.maxImagesPerMessage
                ).errorDescription ?? "Too many images.",
                kind: .warning,
                owner: owner
            )
            return
        }
        // The same picture dropped twice is one attachment, not two billed ones.
        guard !current.images.contains(where: { $0.sha256 == image.sha256 }) else { return }
        drafts.mutate(owner) { $0.images.append(image) }
        if owner == ownerId { clearNotice() }
    }

    private func attachFile(at url: URL, owner: UUID?, canSeeImages: Bool) async {
        guard let owner else { return }
        guard canSeeImages else {
            showNoticeIfVisible(
                ImageAttachmentMessages.cannotSeeImagesAttach(modelName: modelName),
                kind: .warning,
                owner: owner
            )
            return
        }
        if owner == ownerId { showNotice(StatusNoticePolicy.preparingText, kind: .progress) }
        defer { if owner == ownerId { clearProgressNotice() } }
        do {
            let prepared = try await Task.detached(priority: .userInitiated) {
                try ImageAttachmentPreparer.prepare(fileURL: url)
            }.value
            stageAttachment(prepared, owner: owner, canSeeImages: canSeeImages)
        } catch {
            showNoticeIfVisible(error.localizedDescription, kind: .warning, owner: owner)
        }
    }

    private func attachImageData(_ data: Data, fileName: String, owner: UUID?, canSeeImages: Bool) async {
        guard let owner else { return }
        guard canSeeImages else {
            showNoticeIfVisible(
                ImageAttachmentMessages.cannotSeeImagesAttach(modelName: modelName),
                kind: .warning,
                owner: owner
            )
            return
        }
        if owner == ownerId { showNotice(StatusNoticePolicy.preparingText, kind: .progress) }
        defer { if owner == ownerId { clearProgressNotice() } }
        do {
            let prepared = try await Task.detached(priority: .userInitiated) {
                try ImageAttachmentPreparer.prepare(data: data, fileName: fileName)
            }.value
            stageAttachment(prepared, owner: owner, canSeeImages: canSeeImages)
        } catch {
            showNoticeIfVisible(error.localizedDescription, kind: .warning, owner: owner)
        }
    }

    /// View-local notices belong to the conversation on screen; work that
    /// finishes for another draft must not paint over it. The message is kept
    /// with its draft instead of dropped, so the reader is told when they come
    /// back to it -- and the KIND is kept with it, so the replay raises the
    /// severity the caller asked for rather than a hardcoded one.
    private func showNoticeIfVisible(_ text: String, kind: StatusNotice.Kind, owner: UUID?) {
        guard owner == ownerId else {
            drafts.setPendingNotice(PendingNotice(text: text, kind: kind), for: owner)
            return
        }
        showNotice(text, kind: kind)
    }

    /// Intercepts an image paste so raw TIFF/PNG bytes never land in the text
    /// view. Returns true when the pasteboard held an image and was consumed.
    private func handlePasteboardImage() -> Bool {
        let owner = ownerId
        let canSeeImages = supportsVision
        let pasteboard = NSPasteboard.general
        if let data = pasteboard.data(forType: .png) ?? pasteboard.data(forType: .tiff) {
            Task { await attachImageData(data, fileName: "Pasted image", owner: owner, canSeeImages: canSeeImages) }
            return true
        }
        let urls = pasteboard.readObjects(forClasses: [NSURL.self], options: nil) as? [URL] ?? []
        if let url = urls.first(where: { ImageAttachmentPreparer.isAttachableImageFile(atPath: $0.path) }) {
            Task { await attachFile(at: url, owner: owner, canSeeImages: canSeeImages) }
            return true
        }
        return false
    }

    private func handleAttachmentDrop(_ providers: [NSItemProvider]) -> Bool {
        let canSeeImages = supportsVision
        guard canSeeImages else {
            showNotice(ImageAttachmentMessages.cannotSeeImagesAttach(modelName: modelName), kind: .warning)
            return true
        }
        // A drop is delivered through provider callbacks that can run after the
        // reader has moved on; the draft it lands in is the one on screen now.
        let owner = ownerId
        var claimed = false
        for provider in providers {
            if provider.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
                claimed = true
                provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                    var url: URL?
                    if let data = item as? Data {
                        url = URL(dataRepresentation: data, relativeTo: nil)
                    } else if let itemURL = item as? URL {
                        url = itemURL
                    }
                    guard let url else { return }
                    Task { @MainActor in
                        await attachFile(at: url, owner: owner, canSeeImages: canSeeImages)
                    }
                }
            } else if provider.hasItemConformingToTypeIdentifier(UTType.image.identifier) {
                claimed = true
                provider.loadDataRepresentation(forTypeIdentifier: UTType.image.identifier) { data, _ in
                    guard let data else { return }
                    Task { @MainActor in
                        await attachImageData(data, fileName: "Dropped image", owner: owner, canSeeImages: canSeeImages)
                    }
                }
            }
        }
        return claimed
    }

    private func presentAttachmentPicker() {
        let panel = NSOpenPanel()
        panel.title = "Attach Images"
        panel.message = "Choose one or more images to send with this message."
        panel.allowedContentTypes = [.png, .jpeg, .heic, .tiff, .gif, .webP, .bmp]
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        let owner = ownerId
        let canSeeImages = supportsVision
        guard panel.runModal() == .OK else { return }
        for url in panel.urls {
            Task { await attachFile(at: url, owner: owner, canSeeImages: canSeeImages) }
        }
    }

    /// Converts a typed absolute path into an attachment. Typing the path is the
    /// "provide a filepath" affordance: the app reads the file itself because the
    /// model can never open one (the agent's file tool refuses binary).
    ///
    /// Called from the editor's USER-edit callback, never from
    /// `onChange(of: promptText)`: a conversation switch also changes that value,
    /// and it is not an edit.
    private func detectTypedImagePaths(in text: String) {
        guard supportsVision, let owner = ownerId else { return }
        let candidates = ImageAttachmentPreparer.imageFilePathCandidates(in: text)
        guard let path = candidates.first(where: { ImageAttachmentPreparer.isAttachableImageFile(atPath: $0) }) else {
            return
        }
        if let range = text.range(of: path) {
            drafts.mutate(owner) {
                $0.text = text.replacingCharacters(in: range, with: "")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }
        Task { await attachFile(at: URL(fileURLWithPath: path), owner: owner, canSeeImages: true) }
    }

    private func clearAttachments() {
        drafts.mutate(ownerId) { $0.images.removeAll() }
        clearNotice()
    }

    /// Sends one queued prompt immediately. Extracted from the row's button so
    /// the view builder stays one short expression: inlined, the surrounding
    /// `Button` exceeded the compiler's type-check budget.
    private func sendQueuedPromptNow(_ item: QueuedPrompt) {
        // The row stays visible while the send waits out a generation teardown,
        // so a second activation must be ignored until this one finishes or the
        // prompt would be sent twice.
        guard !sendingQueuedIds.contains(item.id) else { return }
        // The row belongs to the conversation on screen when it was pressed; the
        // send can outlive the selection, so name that conversation now. Resolved
        // before the in-flight marker is set, so an early return cannot leave the
        // row disabled for good.
        guard let owner = ownerId else { return }
        sendingQueuedIds.insert(item.id)
        let queuedRefs = item.attachments ?? []
        if let immediate = onSendImmediate {
            // Only drop the queued prompt once the send actually lands, so a
            // rejected send (no model, still loading) does not lose it.
            Task {
                let queuedImages = await Task.detached(priority: .userInitiated) {
                    ImageAttachmentStore.shared.preparedImages(for: queuedRefs)
                }.value
                if await immediate(owner, item.text, queuedImages) {
                    onRemoveQueuedPrompt?(item.id)
                }
                sendingQueuedIds.remove(item.id)
            }
        } else {
            // The fallback names the same conversation the immediate path does:
            // resolving the selection again after the image decode would send
            // into whichever chat is selected THEN, which is the class of bug
            // this whole change exists to kill.
            Task {
                let queuedImages = await Task.detached(priority: .userInitiated) {
                    ImageAttachmentStore.shared.preparedImages(for: queuedRefs)
                }.value
                if onSendMessage(owner, item.text, queuedImages) {
                    onRemoveQueuedPrompt?(item.id)
                }
                sendingQueuedIds.remove(item.id)
            }
        }
    }

    // MARK: - Composer Notices

    /// Shows a transient composer message. It is drawn above the composer, never
    /// added to its rows, so it cannot resize the transcript. A warning clears
    /// itself; progress stays until the work it describes finishes.
    private func showNotice(_ text: String, kind: StatusNotice.Kind) {
        assert(
            !StatusNoticePolicy.statesContradictorySeverity(text: text, kind: kind),
            "\(text) leads with a glyph of another severity: drop the explicit kind, or the glyph"
        )
        noticeDismissTask?.cancel()
        noticeDismissTask = nil
        // A repeat of what is already on screen keeps its identity, so it does
        // not re-run the fade, but it does restart the dismissal timer.
        let isRepeat = StatusNoticePolicy.isRepeat(
            text: text, kind: kind, source: .composer, current: composerNotice
        )
        let identity: StatusNotice.Identity
        if isRepeat, let current = composerNotice {
            identity = current.id
        } else {
            noticeSerial &+= 1
            identity = StatusNotice.Identity(source: .composer, serial: noticeSerial)
        }
        composerNotice = StatusNotice(id: identity, kind: kind, text: text)
        // The old row was reachable by tabbing; an overlay is not, so announce it
        // — once per identity, because a repeat is the same sentence continued.
        if !isRepeat {
            AccessibilityNotification.Announcement(text).post()
        }
        guard kind.autoDismisses else { return }
        noticeDismissTask = Task {
            try? await Task.sleep(nanoseconds: StatusNoticePolicy.autoDismissNanoseconds)
            guard !Task.isCancelled, composerNotice?.id == identity else { return }
            withAnimation(.easeOut(duration: 0.15)) {
                composerNotice = nil
            }
            noticeDismissTask = nil
        }
    }

    private func clearNotice() {
        noticeDismissTask?.cancel()
        noticeDismissTask = nil
        composerNotice = nil
    }

    /// Clears the notice only if it is the in-flight "preparing" one, so finishing
    /// an attachment cannot wipe a refusal that landed while it decoded.
    private func clearProgressNotice() {
        guard composerNotice?.kind == .progress else { return }
        clearNotice()
    }

    /// The attach menu's tooltip. A disabled row cannot be activated, so this is
    /// the only place the reason is discoverable before a drop or a paste fails.
    private var attachImageHelp: String {
        supportsVision
            ? "Attach an image (or paste / drop one)"
            : ImageAttachmentMessages.cannotSeeImagesAttach(modelName: modelName)
    }

    private func attachmentDetailLine(_ image: PreparedImage) -> String {
        let size = "\(image.pixelWidth)×\(image.pixelHeight) · "
            + ByteCountFormatter.string(fromByteCount: Int64(image.byteCount), countStyle: .file)
        // Only a backend that can price an encode adds anything here, and the cost
        // is measured per machine rather than fixed, so it reads as an estimate.
        guard let cost = visionCostLabel?(image), !cost.isEmpty else { return size }
        return size + " · " + cost
    }

    private func attachmentChipsRow() -> some View {
        VStack(alignment: .leading, spacing: 4) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(pendingImages.indices, id: \.self) { index in
                        let image = pendingImages[index]
                        HStack(spacing: 6) {
                            AttachmentChipThumbnail(image: image)
                                // A staged image the current model cannot see is
                                // marked on the chip itself: durable state at a
                                // constant size, where an extra row would resize
                                // the composer and jump the transcript.
                                .overlay(alignment: .topTrailing) {
                                    if !supportsVision {
                                        Image(systemName: "exclamationmark.triangle.fill")
                                            .font(.system(size: max(8, 9.5 * zoomManager.zoomScale)))
                                            .foregroundColor(.orange)
                                            .padding(1)
                                            .background(Color(NSColor.controlBackgroundColor))
                                            .clipShape(Circle())
                                            .offset(x: 4, y: -4)
                                            // The refusal copy has one owner: a
                                            // second hand-written sentence here
                                            // could explain the same model
                                            // differently from the notice a drop
                                            // or a send raises.
                                            .help(ImageAttachmentMessages.cannotSeeImagesSend(modelName: modelName))
                                    }
                                }
                            VStack(alignment: .leading, spacing: 1) {
                                Text(image.fileName)
                                    .font(.system(size: max(9, 10.5 * zoomManager.zoomScale), weight: .semibold))
                                    .lineLimit(1)
                                Text(attachmentDetailLine(image))
                                    .font(.system(size: max(8, 9.5 * zoomManager.zoomScale), design: .monospaced))
                                    .foregroundColor(.secondary)
                                    .lineLimit(1)
                            }
                            Button {
                                drafts.mutate(ownerId) {
                                    guard $0.images.indices.contains(index) else { return }
                                    $0.images.remove(at: index)
                                }
                            } label: {
                                Image(systemName: "xmark.circle.fill")
                                    .font(.system(size: max(9, 11 * zoomManager.zoomScale)))
                                    .foregroundColor(.secondary)
                            }
                            .buttonStyle(.plain)
                            .help("Remove attachment")
                        }
                        .padding(.horizontal, 7)
                        .padding(.vertical, 5)
                        .background(Color.secondary.opacity(0.08))
                        .cornerRadius(8)
                        .overlay(
                            RoundedRectangle(cornerRadius: 8)
                                .stroke(supportsVision ? Color.purple.opacity(0.25) : Color.orange.opacity(0.5), lineWidth: 1)
                        )
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func updateTokenCount(for text: String) {
        tokenCountTask?.cancel()
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            withAnimation(.easeInOut(duration: 0.15)) {
                self.promptTokenCount = 0
            }
            return
        }

        let currentTokenizer = self.tokenizer
        tokenCountTask = Task { @MainActor in
            // 40ms debounce for 120Hz smooth typing
            try? await Task.sleep(nanoseconds: 40_000_000)
            if Task.isCancelled { return }

            let count: Int
            if let tok = currentTokenizer {
                // ORDINARY encoding: this is the operator's raw draft, not a
                // rendered prompt. `encode` would special-tokenize a literal
                // `[INST]` or `[TOOL_CALLS]` the operator typed (or pasted),
                // counting one token where the prompt will spend many.
                //
                // Off the main actor: a pasted numeric or CJK document is one
                // long piece and encoding it on the main actor froze the UI.
                // The tokenizer bridge and the generated bindings are
                // `nonisolated`, so the encode runs on a detached task and only
                // the state write hops back.
                count = await Task.detached(priority: .utility) {
                    (try? tok.encodeOrdinary(text: trimmed).count)
                        ?? max(1, trimmed.count / 4)
                }.value
            } else {
                count = max(1, trimmed.count / 4)
            }

            if Task.isCancelled { return }
            withAnimation(.easeInOut(duration: 0.15)) {
                self.promptTokenCount = count
            }
        }
    }
}

// MARK: - Composer Layout Policy
/// Pure geometry for the composer editor: how tall its text view should be for
/// a given amount of laid-out content.
///
/// Kept apart from the AppKit plumbing so the clamp rules can be tested without
/// a window, and so the one-line floor, the growth cap, and the measurement
/// short-circuit cannot disagree about which bound wins.
nonisolated enum ComposerLayoutPolicy {
    /// UTF-8 bytes past which the editor is pinned at the cap without laying
    /// the whole paste out.
    ///
    /// The true bound is not a byte count: it depends on the composer's width,
    /// and a wide enough window can fit 2,000 four-byte scalars in twelve
    /// lines. This is a deliberate approximation rather than a proof — a paste
    /// this large is treated as oversized so the keystroke that pasted it does
    /// not wait for a full TextKit layout. Pinning slightly early only means
    /// the editor scrolls at a size it might just have fitted; measuring a
    /// megabyte-long paste on every update pass is the cost it avoids. Bytes
    /// are used because that count is O(1); a grapheme count would walk the
    /// whole paste.
    static let measurementByteLimit = 8_000

    /// True when the text is far enough past `measurementByteLimit` that the
    /// editor is pinned at its cap without measuring. The name says what the
    /// caller does, not a proof about the text: see the limit's note.
    static func isBeyondMeasurementLimit(_ text: String) -> Bool {
        text.utf8.count > measurementByteLimit
    }

    /// The inputs that decide how tall the editor has to be.
    ///
    /// The text is represented by its LENGTH, not its contents: a character
    /// count is O(1) on the text storage, while comparing two strings walks the
    /// whole paste once per update pass. An edit that changes the text without
    /// changing its length still arrives through `textDidChange`, which asks for
    /// the measurement unconditionally.
    nonisolated struct Measurement: Equatable {
        var width: CGFloat
        var fontPointSize: CGFloat
        var minHeight: CGFloat
        var maxHeight: CGFloat
        var textLength: Int
    }

    /// Whether a layout pass has to measure at all.
    ///
    /// `updateNSView` runs on every SwiftUI update, including each frame of a
    /// streaming answer, and measuring there lays text out for something nobody
    /// typed. A pass that changes none of these inputs cannot move the height,
    /// so it reuses the last answer; an EDIT always measures, even when the
    /// length is unchanged, because that is the case the length cannot see.
    static func needsMeasurement(
        previous: Measurement?,
        current: Measurement,
        textChanged: Bool
    ) -> Bool {
        if textChanged || previous == nil { return true }
        return previous != current
    }

    /// The editor height for `contentHeight` points of laid-out text, clamped to
    /// the one-line floor and the growth cap. A cap at or below the floor means
    /// there is no room to grow, so the floor wins.
    static func editorHeight(
        contentHeight: CGFloat,
        minHeight: CGFloat,
        maxHeight: CGFloat
    ) -> CGFloat {
        guard maxHeight > minHeight else { return minHeight }
        return min(max(contentHeight.rounded(.up), minHeight), maxHeight)
    }
}

/// What the composer editor must do when the draft it shows changes
/// conversation.
///
/// A switch is not an ordinary text update: what is on screen no longer belongs
/// to the conversation being typed into, so the editor has to forget what it
/// was carrying. The undo stack matters most -- Cmd-Z would otherwise restore
/// text that was typed in another chat -- and an in-progress IME composition
/// must be discarded rather than committed into the incoming draft. Kept as a
/// pure decision so the rules are testable without AppKit.
nonisolated enum ComposerHandoffPolicy {
    struct Actions: Equatable {
        /// Discard an in-progress IME composition instead of committing it.
        var discardMarkedText: Bool
        /// Replace the text view's contents with the incoming draft's.
        var assignText: Bool
        /// Forget the previous conversation's undoable edits.
        var clearUndo: Bool
        /// Put the insertion point at the end of the incoming draft.
        var moveCaretToEnd: Bool
        /// Force one measurement: the contents, the undo stack and the
        /// measurement memo all reset, even when the two drafts hold the same
        /// string.
        var remeasure: Bool
    }

    /// nil when the owner did not change: an ordinary text update is handled by
    /// the editor's normal assignment path.
    static func actions(
        previousOwner: UUID?,
        newOwner: UUID?,
        currentText: String,
        newText: String,
        hasMarkedText: Bool
    ) -> Actions? {
        guard previousOwner != newOwner else { return nil }
        return Actions(
            discardMarkedText: hasMarkedText,
            assignText: hasMarkedText || currentText != newText,
            clearUndo: true,
            moveCaretToEnd: true,
            remeasure: true
        )
    }
}

// MARK: - Custom Mac NSTextView Subclass
final class ComposerTextView: NSTextView {
    var onCommit: (() -> Void)?
    var onCommitImmediate: (() -> Void)?
    /// Consumes an image paste before the text view inserts anything. Returning
    /// true means the pasteboard held an image and was handled.
    var onPasteImage: (() -> Bool)?
    /// Fires when the view's WIDTH changes, which is what re-wraps the text and
    /// therefore changes how tall the composer has to be. Height changes are the
    /// text system's own growth and are deliberately not reported: publishing a
    /// height because the height changed is a feedback loop.
    var onLayoutWidthChange: ((CGFloat) -> Void)?

    /// The composer's own undo stack.
    ///
    /// NSTextView registers its edits on the window's undo manager by default,
    /// and a conversation switch must forget the edits of the chat that was
    /// left. Clearing the window's manager would also throw away unrelated
    /// actions (say, a session rename being edited beside it), so the composer
    /// keeps its own and clears only that.
    private let composerUndoManager = UndoManager()

    override var undoManager: UndoManager? { composerUndoManager }

    override func paste(_ sender: Any?) {
        if let onPasteImage, onPasteImage() { return }
        super.paste(sender)
    }

    override func setFrameSize(_ newSize: NSSize) {
        let previousWidth = frame.width
        super.setFrameSize(newSize)
        guard abs(previousWidth - newSize.width) > 0.5 else { return }
        onLayoutWidthChange?(newSize.width)
    }

    override func keyDown(with event: NSEvent) {
        if event.keyCode == 36 && !hasMarkedText() { // Return key
            if event.modifierFlags.contains(.shift) {
                super.keyDown(with: event)
                return
            } else if event.modifierFlags.contains(.command) {
                if let immediate = onCommitImmediate {
                    immediate()
                } else {
                    onCommit?()
                }
                return
            } else {
                onCommit?()
                return
            }
        }
        super.keyDown(with: event)
    }
}

/// A scroll view that reports every layout pass, so the composer's right-hand
/// gutter can be re-applied during a live window resize.
///
/// SwiftUI's update pass is not the only thing that changes the document width:
/// the text view's autoresizing mask restores the full content width first, so
/// waiting for the next `updateNSView` leaves the last glyphs under the overlay
/// scroller for that frame.
final class ComposerScrollView: NSScrollView {
    var onLayout: (() -> Void)?

    override func layout() {
        super.layout()
        onLayout?()
    }
}

// MARK: - Custom Mac NSTextView Wrapper
struct MacTextEditor: NSViewRepresentable {
    /// Vertical padding above and below the text inside the editor. Shared with
    /// the composer's minimum-height math so a single line of text plus these
    /// insets always fits without vertical clipping.
    static let textContainerInsetHeight: CGFloat = 2

    /// Right-hand strip kept clear of text once the composer is scrolling, so
    /// the overlay scroller cannot paint over the last glyphs of a wrapped line.
    /// Wide enough for a regular-size overlay scroller plus its own inset.
    static let scrollerGutter: CGFloat = 12

    @Binding var text: String
    /// The draft this editor is showing. When it changes, the text view is
    /// handed over to the new conversation: marked text is discarded (never
    /// committed into the new draft), the undo stack is cleared and the height
    /// is remeasured.
    var ownerId: UUID? = nil
    var placeholder: String
    var zoomScale: CGFloat = 1.0
    /// One-line floor and growth cap for the editor's height. Past the cap the
    /// editor keeps this height and scrolls its own content.
    var minHeight: CGFloat = 0
    var maxHeight: CGFloat = .greatestFiniteMagnitude
    /// Reports the height the content needs, already clamped to the bounds
    /// above. Called from text and layout events, never during SwiftUI's own
    /// update pass.
    var onContentHeightChange: (CGFloat) -> Void = { _ in }
    var onCommit: () -> Void
    var onCommitImmediate: (() -> Void)? = nil
    /// Fires only for a USER edit (the text view's delegate), never for a
    /// programmatic assignment: a conversation switch also changes the text, and
    /// it is not an edit.
    var onUserEdit: ((String) -> Void)? = nil
    var onPasteImage: (() -> Bool)? = nil
    /// Hands the composer's text view to the window's keyboard controller so
    /// Shift+Tab and ⌘N can move focus into the input box. Called from both
    /// `makeNSView` and `updateNSView`; the controller holds it weakly.
    var onTextViewReady: ((NSTextView) -> Void)? = nil

    func makeCoordinator() -> Coordinator {
        Coordinator(self)
    }

    func makeNSView(context: Context) -> NSScrollView {
        let scrollView = ComposerScrollView()
        scrollView.drawsBackground = false
        scrollView.borderType = .noBorder
        // The composer caps its height, so anything past the cap has to scroll.
        // An overlay scroller is what makes that discoverable without the
        // scroller's width re-wrapping the text every time it appears.
        scrollView.hasVerticalScroller = true
        scrollView.hasHorizontalScroller = false
        scrollView.autohidesScrollers = true
        scrollView.scrollerStyle = .overlay
        scrollView.horizontalScrollElasticity = .none

        let textStorage = NSTextStorage()
        let layoutManager = NSLayoutManager()
        // Long pastes only ever need the laid-out lines that fit the cap, so
        // let the text system lay out lazily instead of in one pass.
        layoutManager.allowsNonContiguousLayout = true
        textStorage.addLayoutManager(layoutManager)
        let textContainer = NSTextContainer(
            size: NSSize(width: 0, height: CGFloat.greatestFiniteMagnitude)
        )
        textContainer.widthTracksTextView = true
        textContainer.heightTracksTextView = false
        layoutManager.addTextContainer(textContainer)

        let textView = ComposerTextView(
            frame: NSRect(x: 0, y: 0, width: 0, height: max(minHeight, 0)),
            textContainer: textContainer
        )
        // Without an explicit unbounded maxSize the text view's self-sizing path
        // is clamped to the frame it was created with, which is why a tall paste
        // used to be clipped and unreachable instead of scrollable.
        textView.minSize = NSSize(width: 0, height: 0)
        textView.maxSize = NSSize(
            width: CGFloat.greatestFiniteMagnitude,
            height: CGFloat.greatestFiniteMagnitude
        )
        textView.delegate = context.coordinator
        context.coordinator.lastOwnerId = ownerId
        textView.onCommit = onCommit
        textView.onCommitImmediate = onCommitImmediate
        textView.onPasteImage = onPasteImage
        onTextViewReady?(textView)
        textView.onLayoutWidthChange = { [weak textView] _ in
            guard let textView, let scrollView = textView.enclosingScrollView else { return }
            DispatchQueue.main.async {
                context.coordinator.measureAndPublishHeight(
                    for: textView,
                    in: scrollView
                )
            }
        }
        textView.font = .systemFont(ofSize: max(10, 13.5 * zoomScale))
        textView.isRichText = false
        textView.drawsBackground = false
        textView.allowsUndo = true
        textView.isEditable = true
        textView.isSelectable = true
        textView.isVerticallyResizable = true
        textView.isHorizontallyResizable = false
        textView.autoresizingMask = [.width]
        textView.textContainerInset = NSSize(width: 0, height: Self.textContainerInsetHeight)
        textView.isAutomaticQuoteSubstitutionEnabled = false
        textView.isAutomaticDashSubstitutionEnabled = false

        scrollView.documentView = textView
        // Re-apply the gutter on the scroll view's own layout pass as well as
        // SwiftUI's. A live window resize moves the document back to the full
        // content width through the autoresizing mask, and waiting for the next
        // `updateNSView` leaves that frame's text under the overlay scroller.
        scrollView.onLayout = { [weak textView, weak scrollView, weak coordinator = context.coordinator] in
            guard let textView, let scrollView, let coordinator else { return }
            coordinator.applyGutter(to: textView, in: scrollView)
        }

        // The scroll view has no width until SwiftUI lays it out, so the first
        // measurement has to wait for that pass.
        DispatchQueue.main.async { [weak textView, weak scrollView] in
            guard let textView, let scrollView else { return }
            context.coordinator.measureAndPublishHeight(for: textView, in: scrollView)
        }
        return scrollView
    }

    func updateNSView(_ nsView: NSScrollView, context: Context) {
        guard let textView = nsView.documentView as? ComposerTextView else { return }
        let previousOwnerId = context.coordinator.lastOwnerId
        context.coordinator.parent = self
        context.coordinator.lastOwnerId = ownerId
        textView.onCommit = onCommit
        textView.onCommitImmediate = onCommitImmediate
        textView.onPasteImage = onPasteImage
        onTextViewReady?(textView)

        let targetFont = NSFont.systemFont(ofSize: max(10, 13.5 * zoomScale))
        let fontChanged = abs((textView.font?.pointSize ?? 13.5) - targetFont.pointSize) > 0.1
        if fontChanged {
            textView.font = targetFont
        }

        // Keep the document at the scroll view's width. The autoresizing mask
        // covers a live window resize, but SwiftUI sizes the scroll view without
        // resizing a document view it did not create.
        //
        // A composer that is already taller than its visible area also keeps a
        // gutter on the right, so the overlay scroller cannot paint over the
        // last glyphs of a wrapped line. The gutter follows the OVERFLOW state
        // rather than the scroller's visibility: an overlay scroller that fades
        // in while the user scrolls must not re-wrap the text under them.
        context.coordinator.applyGutter(to: textView, in: nsView)

        var textWasAssigned = false
        if let actions = ComposerHandoffPolicy.actions(
            previousOwner: previousOwnerId,
            newOwner: ownerId,
            currentText: textView.string,
            newText: text,
            hasMarkedText: textView.hasMarkedText()
        ) {
            context.coordinator.handOff(to: textView, text: text, actions: actions)
            // A handoff always remeasures: the contents, the undo stack and the
            // measurement memo all reset, even when both drafts hold the same
            // string.
            textWasAssigned = true
        } else if textView.string != text {
            // Assigning `.string` does not fire `textDidChange`, and it drops
            // the insertion point. Keep the caret where it was (clamped to the
            // new length) and remeasure once the update pass has finished.
            let previousSelection = textView.selectedRange()
            textView.string = text
            let length = (text as NSString).length
            textView.setSelectedRange(
                NSRange(location: min(previousSelection.location, length), length: 0)
            )
            textWasAssigned = true
        }

        // Remeasure after an update pass that could have changed the height:
        // the first pass is when the scroll view receives the width the text
        // wraps at, a zoom change alters both the font and the bounds, and an
        // assigned string is an edit. A pass that changes none of those (every
        // frame of a streaming answer) skips the measurement, and the
        // coordinator publishes only real changes, so this cannot loop.
        scheduleRemeasure(
            textView: textView,
            scrollView: nsView,
            context: context,
            textChanged: textWasAssigned
        )
    }

    /// Breaks the retain cycle the composer's own undo stack creates: the
    /// manager retains the text view through its registered actions, and the
    /// text view retains the manager. Removing the editor from the hierarchy is
    /// the last moment both are still reachable to break it.
    static func dismantleNSView(_ nsView: NSScrollView, coordinator: Coordinator) {
        (nsView.documentView as? ComposerTextView)?.undoManager?.removeAllActions()
    }

    /// Measures after the current update pass, because publishing a height is a
    /// SwiftUI state write and must not happen during `updateNSView`.
    private func scheduleRemeasure(
        textView: ComposerTextView,
        scrollView: NSScrollView,
        context: Context,
        textChanged: Bool
    ) {
        DispatchQueue.main.async { [weak textView, weak scrollView] in
            guard let textView, let scrollView else { return }
            context.coordinator.measureAndPublishHeight(
                for: textView,
                in: scrollView,
                textChanged: textChanged
            )
        }
    }

    class Coordinator: NSObject, NSTextViewDelegate {
        var parent: MacTextEditor
        /// The conversation this editor last showed, so a switch is told apart
        /// from an ordinary text update.
        var lastOwnerId: UUID?
        /// True while the editor is being handed to another conversation: the
        /// text view's callbacks must not write the outgoing chat's contents
        /// into the incoming binding.
        private var isHandingOff = false
        /// Last height handed to SwiftUI, so the layout pass cannot publish the
        /// same value twice and bounce the composer's frame.
        private var publishedHeight: CGFloat?
        /// The inputs the last measurement was taken for, so a layout pass that
        /// cannot move the height skips the TextKit query entirely.
        private var lastMeasurement: ComposerLayoutPolicy.Measurement?

        init(_ parent: MacTextEditor) {
            self.parent = parent
        }

        /// Keeps the document at the scroll view's width, less the scroller
        /// gutter when the editor is scrolling.
        ///
        /// Called from SwiftUI's update pass and from the scroll view's own
        /// `layout()`. The second caller is what keeps a live window resize
        /// from leaving text under the overlay scroller: the autoresizing mask
        /// restores the full content width before SwiftUI updates again.
        func applyGutter(
            to textView: NSTextView,
            in scrollView: NSScrollView
        ) {
            let contentWidth = scrollView.contentSize.width
            guard contentWidth > 0 else { return }
            let contentHeight = scrollView.contentSize.height
            let overflowing = contentHeight > 0 && textView.frame.height > contentHeight + 0.5
            let targetWidth = overflowing
                ? max(1, contentWidth - MacTextEditor.scrollerGutter)
                : contentWidth
            guard abs(textView.frame.width - targetWidth) > 0.5 else { return }
            textView.setFrameSize(
                NSSize(width: targetWidth, height: max(textView.frame.height, parent.minHeight))
            )
        }

        /// Moves the text view from one conversation's draft to another's,
        /// following `ComposerHandoffPolicy`.
        ///
        /// The delegate is muted for the duration: discarding marked text can
        /// notify, and a notification handled now would write the outgoing
        /// chat's contents into the incoming binding.
        func handOff(
            to textView: ComposerTextView,
            text: String,
            actions: ComposerHandoffPolicy.Actions
        ) {
            handOff(to: textView, text: text, actions: actions, duringHandOff: nil)
        }

        /// `duringHandOff` runs while the delegate is muted, so a test can
        /// deliver a change at the one moment the mute exists for.
        func handOff(
            to textView: ComposerTextView,
            text: String,
            actions: ComposerHandoffPolicy.Actions,
            duringHandOff: (() -> Void)?
        ) {
            isHandingOff = true
            defer { isHandingOff = false }
            if actions.discardMarkedText {
                textView.inputContext?.discardMarkedText()
            }
            if actions.assignText {
                textView.string = text
            }
            if actions.clearUndo {
                textView.undoManager?.removeAllActions()
            }
            if actions.moveCaretToEnd {
                textView.setSelectedRange(NSRange(location: (text as NSString).length, length: 0))
            }
            if actions.remeasure {
                publishedHeight = nil
                lastMeasurement = nil
            }
            duringHandOff?()
        }

        /// The height the text needs at the editor's current width, clamped to
        /// the composer's floor and cap.
        func measureAndPublishHeight(
            for textView: NSTextView,
            in scrollView: NSScrollView,
            textChanged: Bool = false
        ) {
            // A zero-width text view wraps every word onto its own line and
            // would report a height no width needs; wait for real layout.
            guard textView.frame.width > 0, scrollView.contentSize.width > 0 else { return }
            let measurement = ComposerLayoutPolicy.Measurement(
                width: textView.frame.width,
                fontPointSize: textView.font?.pointSize ?? 0,
                minHeight: parent.minHeight,
                maxHeight: parent.maxHeight,
                // O(1) on the storage, unlike any String count.
                textLength: textView.textStorage?.length ?? 0
            )
            guard ComposerLayoutPolicy.needsMeasurement(
                previous: lastMeasurement,
                current: measurement,
                textChanged: textChanged
            ) else { return }
            lastMeasurement = measurement
            let height = Self.desiredHeight(
                for: textView,
                minHeight: parent.minHeight,
                maxHeight: parent.maxHeight
            )
            guard publishedHeight.map({ abs($0 - height) > 0.5 }) ?? true else { return }
            publishedHeight = height
            parent.onContentHeightChange(height)
            // Growing or shrinking the visible area moves the fold under a caret
            // that was already in view; reveal it once the new frame is laid out.
            DispatchQueue.main.async { [weak textView] in
                guard let textView, !textView.hasMarkedText() else { return }
                textView.scrollRangeToVisible(textView.selectedRange())
            }
        }

        /// Measures laid-out content without touching the view hierarchy.
        static func desiredHeight(
            for textView: NSTextView,
            minHeight: CGFloat,
            maxHeight: CGFloat
        ) -> CGFloat {
            // A paste past the measurement budget is treated as taller than the
            // cap; laying it all out to find out would stall the keystroke that
            // pasted it.
            if ComposerLayoutPolicy.isBeyondMeasurementLimit(textView.string) {
                return ComposerLayoutPolicy.editorHeight(
                    contentHeight: maxHeight,
                    minHeight: minHeight,
                    maxHeight: maxHeight
                )
            }
            guard let layoutManager = textView.layoutManager,
                  let textContainer = textView.textContainer else {
                return max(minHeight, 0)
            }
            layoutManager.ensureLayout(for: textContainer)
            let contentHeight = layoutManager.usedRect(for: textContainer).height
                + textView.textContainerInset.height * 2
            return ComposerLayoutPolicy.editorHeight(
                contentHeight: contentHeight,
                minHeight: minHeight,
                maxHeight: maxHeight
            )
        }

        func textDidChange(_ notification: Notification) {
            guard let textView = notification.object as? NSTextView else { return }
            handleTextDidChange(from: textView)
        }

        /// The body of `textDidChange`, split out so the mute can be tested
        /// without an AppKit notification: a change delivered while the editor
        /// is being handed to another conversation must write nothing, or the
        /// outgoing chat's contents land in the incoming binding.
        func handleTextDidChange(from textView: NSTextView) {
            guard !isHandingOff else { return }
            self.parent.text = textView.string
            parent.onUserEdit?(textView.string)
            if let scrollView = textView.enclosingScrollView {
                // An edit is the one change the measurement inputs can miss (a
                // replacement of the same length), so it always measures.
                measureAndPublishHeight(for: textView, in: scrollView, textChanged: true)
            }
        }

        /// Reveals the insertion point whenever the selection moves. AppKit does
        /// this itself for a stock text view, but this one is sized by SwiftUI
        /// and its scroll view is ours, so arrow-key movement after a long paste
        /// would otherwise walk the caret onto lines that are not visible.
        func textViewDidChangeSelection(_ notification: Notification) {
            guard let textView = notification.object as? NSTextView,
                  !textView.hasMarkedText(),
                  textView.window?.firstResponder === textView,
                  textView.enclosingScrollView != nil else { return }
            textView.scrollRangeToVisible(textView.selectedRange())
        }
    }
}

// MARK: - Bounded-Height Text
/// Splits long text into pieces small enough to draw.
///
/// An expanded reasoning block of ~13k tokens left the transcript blank until a
/// manual scroll forced a repaint (the "whiteout"), and output can now run to
/// tens of thousands of tokens. Long text is therefore drawn as a stack of
/// bounded pieces, so no single text view is taller than a couple of thousand
/// points and the transcript never depends on one oversized view painting
/// correctly.
enum LongTextChunker {
    /// Groups lines so no chunk exceeds `maxLines` or `maxCharacters`. A single
    /// line longer than `maxCharacters` (minified JSON, one long diff line) is
    /// split on its own so it cannot produce an enormous text view either.
    nonisolated static func chunks(
        of text: String,
        maxLines: Int = 120,
        maxCharacters: Int = 8000
    ) -> [String] {
        guard !text.isEmpty else { return [] }
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
        guard lines.count > maxLines || text.count > maxCharacters else { return [text] }

        var chunks: [String] = []
        var current: [Substring] = []
        var currentCharacters = 0

        func flush() {
            guard !current.isEmpty else { return }
            chunks.append(current.joined(separator: "\n"))
            current.removeAll(keepingCapacity: true)
            currentCharacters = 0
        }

        for line in lines {
            if line.count > maxCharacters {
                flush()
                chunks.append(contentsOf: hardSplit(String(line), maxCharacters: maxCharacters))
                continue
            }
            if current.count >= maxLines || currentCharacters + line.count > maxCharacters {
                flush()
            }
            current.append(line)
            currentCharacters += line.count + 1
        }
        flush()
        return chunks.isEmpty ? [text] : chunks
    }

    /// True when `text` is too tall to draw as one piece, i.e. when it has to be
    /// split by `chunks(of:)` or drawn inside a capped scroll area.
    ///
    /// The character budget is applied to UTF-8 bytes, an upper bound on the
    /// character count rather than an estimate: non-ASCII text is reported
    /// oversized a little earlier than its grapheme count would, which is the
    /// safe direction for a compositor ceiling.
    nonisolated static func isOversized(
        _ text: String,
        maxLines: Int = 120,
        maxCharacters: Int = 8000
    ) -> Bool {
        // UTF-8 bytes rather than graphemes: renderers ask this on every body
        // pass, and `String.count` walks the whole string. The line walk below
        // already reads the string's bytes.
        if text.utf8.count > maxCharacters { return true }
        var newlines = 0
        for byte in text.utf8 where byte == 0x0A {
            newlines += 1
            if newlines >= maxLines { return true }
        }
        return false
    }

    private nonisolated static func hardSplit(_ text: String, maxCharacters: Int) -> [String] {
        var pieces: [String] = []
        var start = text.startIndex
        while start < text.endIndex {
            let end = text.index(start, offsetBy: maxCharacters, limitedBy: text.endIndex) ?? text.endIndex
            pieces.append(String(text[start..<end]))
            start = end
        }
        return pieces.isEmpty ? [text] : pieces
    }
}

/// A long string drawn as several `Text` views of bounded height. Inherits
/// font, color, and selection from its parent like a single `Text` would.
struct ChunkedText: View {
    let text: String
    /// Extra leading applied inside each chunk and between chunks, so a chunk
    /// boundary is indistinguishable from an ordinary line break.
    var lineSpacing: CGFloat = 0

    /// Parse each chunk as inline markdown, matching the `Text(LocalizedStringKey:)`
    /// the unbounded path uses. Only markdown blocks set this: a plain user
    /// message or reasoning block must stay verbatim.
    var parsesMarkdown = false

    private final class ChunksMemo {
        var text: String?
        var chunks: [String] = []
    }

    @State private var memo = ChunksMemo()

    private var chunks: [String] {
        if memo.text == text { return memo.chunks }
        let split = LongTextChunker.chunks(of: text)
        memo.text = text
        memo.chunks = split
        return split
    }

    /// One chunk's text. Without markdown parsing an oversized paragraph would
    /// show literal `**bold**`, backticks, and raw link targets — exactly the
    /// case this view exists for. A split inside an inline span can still leave
    /// a marker unbalanced, but that beats dropping the styling entirely.
    @ViewBuilder
    private func chunkText(_ chunk: String) -> some View {
        if parsesMarkdown {
            Text(LocalizedStringKey(chunk))
        } else {
            Text(chunk)
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: lineSpacing) {
            if chunks.isEmpty {
                // An empty string still drew one line box as a plain `Text`;
                // a `VStack` with no children would collapse instead.
                chunkText(text)
                    .lineSpacing(lineSpacing)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                ForEach(Array(chunks.enumerated()), id: \.offset) { _, chunk in
                    chunkText(chunk)
                        .lineSpacing(lineSpacing)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }
}

// MARK: - Single Message Bubble View
// MARK: - Attachment Thumbnails

/// A composer chip's preview, decoded once per image rather than on every frame:
/// the composer re-renders on every streamed chunk of the transcript.
struct AttachmentChipThumbnail: View {
    let image: PreparedImage
    @State private var thumbnail: NSImage?

    var body: some View {
        Group {
            if let thumbnail {
                Image(nsImage: thumbnail)
                    .resizable()
                    .scaledToFill()
            } else {
                RoundedRectangle(cornerRadius: 5)
                    .fill(Color.secondary.opacity(0.15))
                    .overlay(
                        Image(systemName: "photo")
                            .font(.system(size: 9))
                            .foregroundColor(.secondary)
                    )
            }
        }
        .frame(width: 30, height: 30)
        .clipShape(RoundedRectangle(cornerRadius: 5))
        .task(id: image.sha256) {
            if thumbnail == nil {
                thumbnail = NSImage(data: image.data)
            }
        }
    }
}

/// Thumbnails for a sent message's attachments. Bytes are read from the asset
/// store once per message and downscaled for display; a ref whose file was
/// pruned (retention, a removed asset folder) shows a photo placeholder instead
/// of a broken view.
struct TranscriptAttachmentStrip: View {
    let attachments: [ImageAttachmentRef]
    @State private var thumbnails: [UUID: NSImage] = [:]

    private static func displayImage(from data: Data, maxPixelSize: CGFloat) -> NSImage? {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixelSize
        ]
        guard let cgImage = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else {
            return nil
        }
        return NSImage(cgImage: cgImage, size: NSSize(width: cgImage.width, height: cgImage.height))
    }

    var body: some View {
        HStack(alignment: .top, spacing: 6) {
            ForEach(attachments) { ref in
                Button {
                    if let url = ImageAttachmentStore.shared.absoluteURL(for: ref) {
                        NSWorkspace.shared.open(url)
                    }
                } label: {
                    Group {
                        if let image = thumbnails[ref.id] {
                            Image(nsImage: image)
                                .resizable()
                                .scaledToFill()
                        } else {
                            RoundedRectangle(cornerRadius: 8)
                                .fill(Color.secondary.opacity(0.12))
                                .overlay(
                                    Image(systemName: "photo")
                                        .font(.system(size: 12))
                                        .foregroundColor(.secondary)
                                )
                        }
                    }
                    .frame(width: 104, height: 78)
                    .clipShape(RoundedRectangle(cornerRadius: 8))
                    .overlay(
                        RoundedRectangle(cornerRadius: 8)
                            .stroke(Color.primary.opacity(0.08), lineWidth: 1)
                    )
                }
                .buttonStyle(.plain)
                .help("\(ref.fileName) — \(ref.pixelWidth)×\(ref.pixelHeight), click to open")
            }
        }
        .task(id: attachments.map(\.sha256).joined(separator: "|")) {
            var loaded: [UUID: NSImage] = [:]
            for ref in attachments {
                let data = await Task.detached(priority: .utility) {
                    ImageAttachmentStore.shared.data(for: ref)
                }.value
                if let data, let image = Self.displayImage(from: data, maxPixelSize: 208) {
                    loaded[ref.id] = image
                }
            }
            thumbnails = loaded
        }
    }
}

/// The digest card `/compact` leaves at the head of a compacted conversation.
///
/// Deliberately not a `ChatMessageView`: the card is UI state rather than a
/// turn, and rendering it as chrome (bordered, titled, collapsible) is what
/// keeps a summary of several thousand characters from reading as something the
/// assistant just said. The message is system-role, so no prompt builder ever
/// replays it; `ChatSession.compactionContextBlock` is what the model receives.
struct CompactionSummaryCard: View {
    @EnvironmentObject private var zoomManager: AppZoomManager
    let message: ChatMessage
    @Binding var isExpanded: Bool
    @State private var isCopied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Button(action: {
                    withAnimation(.easeInOut(duration: 0.2)) {
                        isExpanded.toggle()
                    }
                }) {
                    HStack(spacing: 8) {
                        Image(systemName: "archivebox.fill")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(
                                LinearGradient(
                                    colors: [.purple, .indigo],
                                    startPoint: .topLeading,
                                    endPoint: .bottomTrailing
                                )
                            )

                        Text("Compacted conversation summary")
                            .font(.system(size: max(10, 12 * zoomManager.zoomScale), weight: .semibold))
                            .foregroundColor(.primary)

                        Spacer(minLength: 0)

                        Image(systemName: isExpanded ? "chevron.down" : "chevron.right")
                            .font(.system(size: 10, weight: .bold))
                            .foregroundColor(.secondary.opacity(0.8))
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(isExpanded ? "Hide the compacted summary" : "Show the compacted summary")
                .accessibilityLabel("Compacted conversation summary")
                .accessibilityHint(isExpanded ? "Collapse the summary" : "Expand the summary")

                // The summary is the only copy of the digests on screen, so it
                // is offered as one run instead of requiring a selection across
                // rendered markdown blocks.
                Button(action: {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(message.content, forType: .string)
                    isCopied = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 2) {
                        isCopied = false
                    }
                }) {
                    Image(systemName: isCopied ? "checkmark" : "doc.on.doc")
                        .font(.system(size: max(9, 11 * zoomManager.zoomScale)))
                        .foregroundColor(isCopied ? .green : .secondary)
                        .padding(6)
                        .background(Color.secondary.opacity(0.06))
                        .cornerRadius(6)
                }
                .buttonStyle(.plain)
                .help("Copy the compacted summary")
                // Icon-only, so VoiceOver would otherwise read the SF Symbol's
                // own name. The label carries the copied state, which is how the
                // confirmation that used to be a bare checkmark reaches someone
                // who cannot see it.
                .accessibilityLabel(isCopied ? "Compacted summary copied" : "Copy the compacted summary")
            }

            if isExpanded {
                // A digest of a 60k-token conversation is long enough to be its
                // own row's ceiling problem, and this card is a single row.
                BoundedInspection(isTall: TranscriptSegmenter.exceedsInspectionHeight(message.content)) {
                    MarkdownMessageView(content: message.content)
                }
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(NSColor.controlBackgroundColor).opacity(0.7))
        .clipShape(RoundedRectangle(cornerRadius: 10))
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .stroke(Color.purple.opacity(0.16), lineWidth: 1)
        )
    }
}

/// The plan-mode deliverable: an assistant turn whose content opens with
/// `PlanMarkers.start`. Rendered as chrome rather than as an ordinary reply so a
/// several-hundred-line plan reads as a document to approve, not as chat.
///
/// The border is dashed while the plan streams and solid once
/// `PlanMarkers.ready` arrives — the visual counterpart of Crush's open and
/// closed plan card. The markers themselves are stripped by the caller.
struct PlanCard: View {
    @EnvironmentObject private var zoomManager: AppZoomManager
    let content: String
    /// The plan turn's chain of thought. The card replaces `ChatMessageView`
    /// entirely, so without this the one message a user reads most carefully
    /// would be the only one whose reasoning could not be inspected.
    let thinkingContent: String?
    let isReady: Bool
    let isStreaming: Bool
    @Binding var isReasoningExpanded: Bool
    @State private var isCopied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Image(systemName: "checklist")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(
                        LinearGradient(
                            colors: [.purple, .indigo],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )

                Text("Implementation Plan")
                    .font(.system(size: max(10, 12 * zoomManager.zoomScale), weight: .semibold))
                    .foregroundColor(.primary)

                Text(isReady ? "Plan ready" : (isStreaming ? "Planning…" : "Plan"))
                    .font(.system(size: max(8.5, 10 * zoomManager.zoomScale), weight: .bold))
                    .foregroundColor(isReady ? .purple : .secondary)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background((isReady ? Color.purple : Color.secondary).opacity(0.12))
                    .cornerRadius(5)

                Spacer(minLength: 0)

                Button(action: {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(content, forType: .string)
                    isCopied = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 2) {
                        isCopied = false
                    }
                }) {
                    Image(systemName: isCopied ? "checkmark" : "doc.on.doc")
                        .font(.system(size: max(9, 11 * zoomManager.zoomScale)))
                        .foregroundColor(isCopied ? .green : .secondary)
                        .padding(6)
                        .background(Color.secondary.opacity(0.06))
                        .cornerRadius(6)
                }
                .buttonStyle(.plain)
                .help("Copy the plan")
                .accessibilityLabel(isCopied ? "Plan copied" : "Copy the plan")
            }

            if let thinking = thinkingContent, !thinking.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    Button(action: {
                        withAnimation(.easeInOut(duration: 0.18)) {
                            isReasoningExpanded.toggle()
                        }
                    }) {
                        HStack(spacing: 5) {
                            Image(systemName: "brain.head.profile")
                                .font(.system(size: max(8.5, 10 * zoomManager.zoomScale)))
                                .foregroundColor(.secondary)
                            Text("Reasoning")
                                .font(.system(size: max(9, 11 * zoomManager.zoomScale), weight: .medium))
                                .foregroundColor(.secondary)
                            Image(systemName: isReasoningExpanded ? "chevron.down" : "chevron.right")
                                .font(.system(size: 8, weight: .bold))
                                .foregroundColor(.secondary.opacity(0.8))
                        }
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .help(isReasoningExpanded ? "Hide the plan's reasoning" : "Show the plan's reasoning")

                    if isReasoningExpanded {
                        // A plan turn's reasoning runs to tens of thousands of
                        // tokens. Chunking bounds any ONE text view but not the
                        // stack of them, so the trace is capped as well: a plan
                        // card is one row, and a row taller than the
                        // compositor's ceiling is never painted.
                        BoundedInspection(
                            isTall: TranscriptSegmenter.exceedsInspectionHeight(thinking),
                            followsTail: isStreaming,
                            tailKey: thinking.utf8.count
                        ) {
                            ChunkedText(text: thinking, lineSpacing: 3)
                                .font(.system(size: max(9.5, 11.5 * zoomManager.zoomScale)))
                                .foregroundColor(.secondary)
                                .textSelection(.enabled)
                                .fixedSize(horizontal: false, vertical: true)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .padding(8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.secondary.opacity(0.05))
                        .cornerRadius(6)
                    }
                }
            }

            // The plan itself is a document of arbitrary length, and this card is
            // a single transcript row: it is bounded here for the same reason the
            // message rows are split. A plan short enough to read inline is
            // unchanged.
            BoundedInspection(
                isTall: TranscriptSegmenter.exceedsInspectionHeight(content),
                followsTail: isStreaming,
                tailKey: content.utf8.count
            ) {
                MarkdownMessageView(content: content, isStreaming: isStreaming && !isReady)
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(NSColor.controlBackgroundColor).opacity(0.7))
        .clipShape(RoundedRectangle(cornerRadius: 10))
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .strokeBorder(
                    Color.purple.opacity(isReady ? 0.45 : 0.22),
                    style: StrokeStyle(lineWidth: 1, dash: isReady ? [] : [4, 3])
                )
        )
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Implementation plan")
        .accessibilityValue(isReady ? "Ready to implement" : "In progress")
    }
}

struct ChatMessageView: View, Equatable {
    @EnvironmentObject private var zoomManager: AppZoomManager
    let message: ChatMessage
    /// The slice of `message` this row draws. A message that fits the
    /// transcript's row budget has exactly one row, so this is the whole
    /// message and its rendering is unchanged; only a message that would lay
    /// out taller than the compositor's ceiling is split across several rows.
    let row: TranscriptRow
    /// The message's display text (tool-call markup stripped), when the
    /// transcript already derived it to segment this message. Nil means this row
    /// derives it below, once per content change.
    ///
    /// The transcript supplies it only where it had to parse the message anyway.
    /// Deriving it for every message up front was a markdown strip over the
    /// whole conversation on the first body pass, over the messages the lazy
    /// stack may never build.
    let displayContent: String?
    /// Mirrors `zoomManager.zoomScale` into the render fingerprint.
    ///
    /// This view is compared with `.equatable()`, and an equal view is not
    /// re-rendered even when the environment changed. Every font size here is
    /// scaled by the app-wide zoom, so it has to be part of the compared value
    /// or a zoom change would leave the transcript at the old type scale.
    var zoomScale: CGFloat = 1
    var isGenerating: Bool = false
    var isStreamingOffDisk: Bool = false
    var isCompactingConversation: Bool = false
    /// True when the active model emits the native Gemma dialect; gates the Gemma
    /// display cleanup so other models' answers are never truncated at the token.
    var isGemmaDialect: Bool = false
    @Binding var isExpanded: Bool
    @State private var isCopied = false
    @State private var isThinkingCopied = false
    @State private var displayMemo = DisplayMemo()

    /// Memoizes the display derivation for a row the transcript did not parse.
    /// A reference type so the body can refresh it in place without scheduling
    /// an update, the same shape `MarkdownMessageView.BlockMemo` uses.
    private final class DisplayMemo {
        var content: String?
        var isGemmaDialect = false
        var display = ""
    }

    /// What this row draws as text.
    ///
    /// Either the value the transcript already derived to segment the message,
    /// or — for a message that fits one row — derived here, which is what keeps
    /// an unrealized row free. Memoized on the content, because a streaming turn
    /// re-runs this body on every chunk.
    private var resolvedDisplayContent: String {
        if let displayContent { return displayContent }
        if displayMemo.content == message.content,
           displayMemo.isGemmaDialect == isGemmaDialect {
            return displayMemo.display
        }
        let derived = Self.responseDisplayContent(message.content, isGemmaDialect: isGemmaDialect)
        displayMemo.content = message.content
        displayMemo.isGemmaDialect = isGemmaDialect
        displayMemo.display = derived
        return derived
    }

    /// True when the footer has any telemetry to show. Kept separate from the
    /// display-content check so tool-only assistant turns (which clean down to
    /// empty text) still surface TTFT, throughput, and token counts while the
    /// agent runs their calls.
    private var hasTelemetry: Bool {
        message.timeToFirstTokenSeconds != nil
            || message.tokensPerSec > 0
            || message.tokenCount > 0
            || (message.jetSpecTau ?? 0) > 1.0
    }

    /// True when the raw content holds a tool-call opener that has not yet parsed
    /// into a concrete call, i.e. the model is mid-stream on the call's arguments.
    private var isStreamingToolCall: Bool {
        if let calls = message.toolCalls, !calls.isEmpty { return false }
        return Self.isToolOnlyStreamingContent(message.content, isGemmaDialect: isGemmaDialect)
    }

    /// One marker a model opens a tool call with.
    struct ToolCallMarker {
        let text: String
        /// Gemma permits no suffix after a call, and its marker is a documented
        /// vocabulary token an answer may quote, so only its own dialect may read it
        /// as an opener. Every other marker is call machinery under any dialect.
        let onlyInGemmaDialect: Bool
    }

    /// Every shape a call can open with, in ONE place. Two consumers read it — the
    /// display truncation (`cleanedMarkdown`) and the streaming-pill predicate
    /// (`firstToolCallOpenerRange`) — and both ask the same question, "from here on the
    /// text is call machinery rather than answer". Keeping two lists let a new dialect
    /// be recognised by one and not the other, which is exactly what the DeepSeek-V4.1
    /// DSML spelling did: its call streamed as an empty bubble (markup stripped) with
    /// no working pill, because nothing said the turn was mid-call. Adding a marker
    /// here is all a new dialect needs.
    static let toolCallMarkers: [ToolCallMarker] = [
        ToolCallMarker(text: StreamingToolParser.qwenToolCallOpen, onlyInGemmaDialect: false),
        ToolCallMarker(text: StreamingToolParser.qwenFunctionOpen, onlyInGemmaDialect: false),
        ToolCallMarker(text: StreamingToolParser.llamaTagOpen, onlyInGemmaDialect: false),
        // DeepSeek-V4.1 writes neither of those shapes: its agent prompt teaches the
        // DSML container (`#27`), one vocabulary tag token wrapping `invoke` elements,
        // so the tag itself is the opener. `callNameOpen` is that family's other
        // spelling, a bare `<tool_call_name>` tag around a JSON argument object.
        ToolCallMarker(
            text: "<" + DeepSeekV41ToolDialect.dsmlTag,
            onlyInGemmaDialect: false
        ),
        ToolCallMarker(text: DeepSeekV41ToolDialect.callNameOpen, onlyInGemmaDialect: false),
        ToolCallMarker(text: StreamingToolParser.gemmaToolCallOpen, onlyInGemmaDialect: true),
    ]

    /// The markers that count as openers under the active dialect.
    private static func activeToolCallMarkers(isGemmaDialect: Bool) -> [String] {
        toolCallMarkers
            .filter { isGemmaDialect || !$0.onlyInGemmaDialect }
            .map(\.text)
    }

    /// The earliest of `markers` in `raw`, or nil when `raw` carries none.
    private static func earliestMarker(
        of markers: [String],
        in raw: String
    ) -> Range<String.Index>? {
        var earliest: Range<String.Index>?
        for marker in markers {
            guard let found = raw.range(of: marker) else { continue }
            if earliest == nil || found.lowerBound < earliest!.lowerBound {
                earliest = found
            }
        }
        return earliest
    }

    /// The range of the earliest tool-call opener of the active dialect, or nil when
    /// the text carries none. The Gemma marker is only an opener under the Gemma
    /// dialect, so a non-Gemma answer that documents `<|tool_call>` keeps its text.
    static func firstToolCallOpenerRange(
        in raw: String,
        isGemmaDialect: Bool
    ) -> Range<String.Index>? {
        earliestMarker(of: activeToolCallMarkers(isGemmaDialect: isGemmaDialect), in: raw)
    }

    /// True when `raw` holds a tool-call opener with no visible text before it, i.e.
    /// the model is mid-stream on a call and has produced nothing readable yet. This
    /// is what suppresses raw call markup (bare `<function=...>` / `<|python_tag|>`)
    /// from rendering and drives the inline "Working..." pill. Documented markers in
    /// prose keep their preceding text, so they never qualify.
    static func isToolOnlyStreamingContent(_ raw: String, isGemmaDialect: Bool) -> Bool {
        guard let range = firstToolCallOpenerRange(in: raw, isGemmaDialect: isGemmaDialect) else {
            return false
        }
        let prefix = String(raw[..<range.lowerBound])
        return cleanedMarkdown(prefix, isGemmaDialect: isGemmaDialect).isEmpty
    }

    /// The response text to render for a turn. Empty when the raw text is only
    /// tool-call markup, so bare `<function=...>` / `<|python_tag|>` calls never
    /// reappear as raw response text (nor expose the copy/speaker actions) once a
    /// `ToolCallRecord` has parsed — the parsed-state check lives only in the
    /// working-indicator predicate, not here.
    static func responseDisplayContent(_ raw: String, isGemmaDialect: Bool) -> String {
        if isToolOnlyStreamingContent(raw, isGemmaDialect: isGemmaDialect) { return "" }
        return cleanedMarkdown(raw, isGemmaDialect: isGemmaDialect)
    }

    /// True while the agent is actively working on a tool call, either streaming
    /// the call's tokens or executing it. Drives the inline "Working..." indicator.
    private var isAgentWorkingOnToolCall: Bool {
        guard message.role == .assistant, isGenerating else { return false }
        if let calls = message.toolCalls, calls.contains(where: { $0.status == .running }) {
            return true
        }
        return isStreamingToolCall
    }

    /// Everything this row draws, reduced to comparable values.
    ///
    /// `ChatMessageView` is not `Equatable` by default because `message` is a
    /// large value and the transcript re-renders on every streamed chunk: every
    /// realized row re-ran its body per chunk, which is O(history) work per
    /// frame. This fingerprint is what `==` compares. It includes every field
    /// the body READS, not the whole message: a field omitted here freezes that
    /// part of the row mid-stream, which is a far worse failure than the cost it
    /// saves, while a field the body never reads only makes the comparison
    /// cheaper to leave out.
    ///
    /// Every value here is cheap to compare: a scalar, or a string that shares
    /// its buffer with the message's own, so `==` is a pointer check in the
    /// common case. That matters because this runs twice per realized row per
    /// frame (once per operand of `==`).
    struct RenderFingerprint: Equatable {
        var messageId: UUID
        var role: MessageRole
        /// The raw content, not the display text: the row that draws an unparsed
        /// message reads the raw text (it derives the display form itself), and a
        /// same-length edit still has to repaint.
        var content: String
        /// The reasoning trace, reduced to its byte length.
        ///
        /// That is only enough because the trace is APPEND-ONLY while a turn
        /// streams; a future in-place rewrite would keep this number and freeze
        /// the accordion, so it would have to fingerprint the text itself. Bytes
        /// rather than `count` because this runs per realized row per frame and
        /// counting graphemes is O(n).
        var thinkingLength: Int
        var isThinking: Bool
        var prefillStatus: String?
        var tokenCount: Int
        var tokensPerSec: Double
        var timeToFirstTokenSeconds: Double?
        var thinkingTimeSeconds: Double?
        var jetSpecTau: Double?
        var toolCallFingerprint: [ToolCallRecord]
        /// The records, not a count: the strip reads each attachment's own file
        /// name, size and hash to load its thumbnail, so a replacement with the
        /// same count still has to repaint.
        var attachments: [ImageAttachmentRef]
        var isCompactionSummary: Bool

        var rowId: String
        var segmentIndex: Int
        var segmentCount: Int
        var segmentBlocks: [MarkdownBlock]
        var segmentPlainText: String?

        var zoomScale: CGFloat
        var isGenerating: Bool
        var isStreamingOffDisk: Bool
        var isCompactingConversation: Bool
        var isGemmaDialect: Bool
        var isExpanded: Bool
    }

    private var renderFingerprint: RenderFingerprint {
        RenderFingerprint(
            messageId: message.id,
            role: message.role,
            content: message.content,
            thinkingLength: message.thinkingContent?.utf8.count ?? 0,
            isThinking: message.isThinking,
            prefillStatus: message.prefillStatus,
            tokenCount: message.tokenCount,
            tokensPerSec: message.tokensPerSec,
            timeToFirstTokenSeconds: message.timeToFirstTokenSeconds,
            thinkingTimeSeconds: message.thinkingTimeSeconds,
            jetSpecTau: message.jetSpecTau,
            // The records themselves: a call's status, output, and error all
            // change visibly while the turn runs, so comparing only the count
            // would freeze a card mid-execution.
            toolCallFingerprint: message.toolCalls ?? [],
            attachments: message.attachments ?? [],
            isCompactionSummary: message.isCompactionSummary ?? false,
            rowId: row.id,
            segmentIndex: row.segmentIndex,
            segmentCount: row.segmentCount,
            segmentBlocks: row.segment.blocks,
            segmentPlainText: row.segment.plainText,
            zoomScale: zoomScale,
            isGenerating: isGenerating,
            isStreamingOffDisk: isStreamingOffDisk,
            isCompactingConversation: isCompactingConversation,
            isGemmaDialect: isGemmaDialect,
            isExpanded: isExpanded
        )
    }

    /// Strips tool-call markup from assistant text for display, truncating at the
    /// earliest marker that survived the block strip. The marker table is shared with
    /// the working-pill predicate, so a dialect cannot be readable in one and invisible
    /// in the other; only the Gemma marker is dialect-gated, because Gemma permits no
    /// suffix after a call while a non-Gemma answer that merely documents
    /// `<|tool_call>` must keep the rest of its text.
    static func cleanedMarkdown(_ content: String, isGemmaDialect: Bool) -> String {
        // Code is not call machinery. An answer that DOCUMENTS a marker -- a
        // backtick span or a fenced block spelling `<tool_call>` -- was being
        // truncated at the marker, so everything from the backtick on was lost:
        // the bubble showed `... contained \`` and nothing else. Mask the code
        // regions first, so neither the block strips below nor the opener
        // truncation can see a marker that is inside one, then restore them.
        let (masked, restore) = maskingCodeRegions(content)
        var clean = masked
        // Complete blocks go first, so a closed call is removed without discarding an
        // answer that resumes after it. What is left of a block the regexes cannot
        // match (a dialect's own spelling, or a call still streaming) is caught by the
        // truncation below, which is also why a payload carrying a quoted terminator
        // can never be shown as an answer.
        clean = clean
            .replacingOccurrences(of: "<tool_call>[\\s\\S]*?</tool_call>", with: "", options: .regularExpression)
            .replacingOccurrences(of: "<tool_response>[\\s\\S]*?</tool_response>", with: "", options: .regularExpression)
            // DeepSeek-V4.1's own call tags (`#27`): the call is executed from the raw
            // text, so the bubble must not show it as prose.
            .replacingOccurrences(of: "<tool_call_name>[\\s\\S]*?</tool_call_arguments>", with: "", options: .regularExpression)
        if let opener = firstToolCallOpenerRange(in: clean, isGemmaDialect: isGemmaDialect) {
            clean = String(clean[..<opener.lowerBound])
        }
        return restore(clean).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Masks the answer's code regions with a UNIQUE sentinel each, and returns
    /// the restore closure that puts them back BY IDENTITY.
    ///
    /// `MarkdownCodeMask.restoring` is positional -- the nth placeholder takes
    /// the nth region -- which is right for the normalizer's passes, because
    /// they preserve placeholders one-for-one. It is NOT right here: the block
    /// strips above DELETE a whole call block, and a call block can hold a code
    /// span (a `write` call whose argument is a fenced block). The placeholder
    /// inside it goes with the block, and a positional restore then hands every
    /// later region to the wrong span -- `Use P then P` restored `x` and `y`
    /// where the answer had `x` and `z`.
    private static func maskingCodeRegions(
        _ text: String
    ) -> (masked: String, restore: (String) -> String) {
        let mask = MarkdownCodeMask.masking(text)
        guard !mask.regions.isEmpty else { return (text, { $0 }) }
        // Two private-use characters the text does not contain, so a sentinel
        // cannot collide with the answer's own bytes.
        var value: UInt32 = 0xE000
        func scalar(_ v: UInt32) -> Character { Character(UnicodeScalar(v)!) }
        while text.contains(scalar(value)) || text.contains(scalar(value + 1)) {
            value += 2
        }
        let open = scalar(value)
        let close = scalar(value + 1)
        var masked = ""
        masked.reserveCapacity(mask.masked.count)
        var index = 0
        for character in mask.masked {
            if character == mask.placeholder, index < mask.regions.count {
                masked.append(open)
                masked.append(contentsOf: String(index))
                masked.append(close)
                index += 1
            } else {
                masked.append(character)
            }
        }
        let regions = mask.regions
        return (masked, { text in
            var out = ""
            out.reserveCapacity(text.count)
            var cursor = text.startIndex
            while cursor < text.endIndex {
                guard text[cursor] == open else {
                    out.append(text[cursor])
                    cursor = text.index(after: cursor)
                    continue
                }
                let afterOpen = text.index(after: cursor)
                guard let closeIndex = text[afterOpen...].firstIndex(of: close),
                      let number = Int(text[afterOpen..<closeIndex]),
                      number < regions.count else {
                    // A sentinel the truncation cut in half: keep the character
                    // and move on rather than dropping the rest of the answer.
                    out.append(text[cursor])
                    cursor = afterOpen
                    continue
                }
                out.append(regions[number])
                cursor = text.index(after: closeIndex)
            }
            return out
        })
    }

    var body: some View {
        HStack(alignment: .top, spacing: 14) {
            if message.role == .assistant, row.isFirst {
                // Assistant Avatar
                Image(systemName: "circle.hexagongrid.fill")
                    .font(.system(size: 15))
                    .foregroundStyle(
                        LinearGradient(
                            colors: [.purple, .indigo],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    .frame(width: 28, height: 28)
                    .background(Color.purple.opacity(0.12))
                    .clipShape(Circle())
                    .padding(.top, 2)
            } else if message.role == .assistant {
                // A continuation row draws no avatar, but reserves its width so
                // the text column is unbroken across the split. The avatar is
                // 28 pt wide and the stack spaces children by 14.
                Color.clear
                    .frame(width: 28, height: 0)
            }

            VStack(alignment: message.role == .user ? .trailing : .leading, spacing: 8) {
                // User Message Bubble (Constrained max width, elegant purple card)
                if message.role == .user {
                    HStack {
                        Spacer(minLength: 40)
                        VStack(alignment: .trailing, spacing: 6) {
                            if row.isFirst, let attachments = message.attachments, !attachments.isEmpty {
                                TranscriptAttachmentStrip(attachments: attachments)
                            }
                            // An image-only turn has no text bubble at all; an
                            // empty padded bubble under the pictures reads as a
                            // rendering bug. A long user turn is split across
                            // rows like any other message, so the bubble draws
                            // this row's slice of the text.
                            if let slice = row.segment.plainText, !slice.isEmpty {
                                ChunkedText(text: slice, lineSpacing: 3)
                                    .font(.system(size: max(9, 14 * zoomManager.zoomScale)))
                                    .padding(.horizontal, 16)
                                    .padding(.vertical, 10)
                                    .background(Color.purple.opacity(0.18))
                                    .foregroundColor(.primary)
                                    .cornerRadius(14)
                                    .textSelection(.enabled)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                    }
                } else {
                    // Derived once for the whole branch: the markdown body, the
                    // footer's visibility and the speak action all read it.
                    let display = resolvedDisplayContent
                    // Assistant Thinking / Reasoning Accordion (Osaurus Style).
                    // It belongs to the message, not to a slice of it, so only
                    // the first row draws it.
                    let hasThinkingContent = message.thinkingContent != nil && !message.thinkingContent!.isEmpty
                    if row.isFirst, (message.isThinking && isGenerating) || hasThinkingContent {
                        let thinking = message.thinkingContent ?? ""
                        VStack(alignment: .leading, spacing: 8) {
                            HStack(spacing: 6) {
                                Button(action: {
                                    withAnimation(.easeInOut(duration: 0.2)) {
                                        isExpanded.toggle()
                                    }
                                }) {
                                    HStack(spacing: 8) {
                                        Image(systemName: "brain.head.profile")
                                            .font(.system(size: 12, weight: .semibold))
                                            .foregroundStyle(
                                                LinearGradient(
                                                    colors: [.purple, .indigo],
                                                    startPoint: .topLeading,
                                                    endPoint: .bottomTrailing
                                                )
                                            )

                                        if message.isThinking && isGenerating {
                                            if message.prefillStatus != nil {
                                                Text("Ingesting Prompt...")
                                                    .font(.system(size: 12, weight: .medium))
                                                    .foregroundColor(.primary)
                                            } else {
                                                Text("Thinking...")
                                                    .font(.system(size: 12, weight: .medium))
                                                    .foregroundColor(.primary)
                                            }
                                            StreamingPaceIndicatorView(isOffDisk: isStreamingOffDisk)
                                        } else if let tTime = message.thinkingTimeSeconds {
                                            Text(String(format: "Thought for %.1fs", tTime))
                                                .font(.system(size: 12, weight: .medium))
                                                .foregroundColor(.secondary)
                                        } else {
                                            Text("Thought Process")
                                                .font(.system(size: 12, weight: .medium))
                                                .foregroundColor(.secondary)
                                        }

                                        Spacer()

                                        let charCount = thinking.count
                                        let charCountStr = charCount >= 1000 ? String(format: "%.1fk chars", Double(charCount) / 1000.0) : "\(charCount) chars"
                                        Text(charCountStr)
                                            .font(.system(size: 11, design: .monospaced))
                                            .foregroundColor(.secondary.opacity(0.7))

                                        Image(systemName: isExpanded ? "chevron.down" : "chevron.right")
                                            .font(.system(size: 10, weight: .bold))
                                            .foregroundColor(.secondary.opacity(0.8))
                                    }
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .padding(.horizontal, 12)
                                    .padding(.vertical, 7)
                                    .background(Color(NSColor.controlBackgroundColor).opacity(0.7))
                                    .cornerRadius(8)
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 8)
                                            .stroke(Color.primary.opacity(0.06), lineWidth: 1)
                                    )
                                }
                                .buttonStyle(.plain)

                                // Chunked reasoning cannot be selected as one run
                                // across sibling Text views, so the whole thought
                                // process is offered in one gesture here instead.
                                if !thinking.isEmpty {
                                    Button(action: {
                                        NSPasteboard.general.clearContents()
                                        NSPasteboard.general.setString(thinking, forType: .string)
                                        isThinkingCopied = true
                                        DispatchQueue.main.asyncAfter(deadline: .now() + 2) {
                                            isThinkingCopied = false
                                        }
                                    }) {
                                        Image(systemName: isThinkingCopied ? "checkmark" : "doc.on.doc")
                                            .font(.system(size: max(9, 11 * zoomManager.zoomScale)))
                                            .foregroundColor(isThinkingCopied ? .green : .secondary)
                                            .padding(.horizontal, 8)
                                            .padding(.vertical, 8)
                                            .background(Color(NSColor.controlBackgroundColor).opacity(0.7))
                                            .cornerRadius(8)
                                            .overlay(
                                                RoundedRectangle(cornerRadius: 8)
                                                    .stroke(Color.primary.opacity(0.06), lineWidth: 1)
                                            )
                                    }
                                    .buttonStyle(.plain)
                                    .help("Copy thought process")
                                }
                            }

                            if isExpanded {
                                VStack(alignment: .leading, spacing: 6) {
                                    if let prefill = message.prefillStatus, isGenerating {
                                        HStack(spacing: 8) {
                                            ProgressView()
                                                .controlSize(.small)
                                            Text(prefill)
                                                .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                                                .foregroundColor(.purple)
                                        }
                                        .padding(.horizontal, 12)
                                        .padding(.vertical, 7)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                        .background(Color.purple.opacity(0.08))
                                        .cornerRadius(6)
                                    }

                                    if !thinking.isEmpty {
                                        // Reasoning can run to tens of thousands of
                                        // tokens. `ChunkedText` bounds any ONE text
                                        // view, but the chunks stack, so a whole
                                        // trace of 60k characters is still ~16,000
                                        // pt of views in this single row, which is
                                        // the whiteout. It is capped, not chunked
                                        // alone: chunks inside a scroll area.
                                        BoundedInspection(
                                            isTall: TranscriptSegmenter.exceedsInspectionHeight(thinking),
                                            followsTail: isGenerating || isCompactingConversation,
                                            tailKey: thinking.utf8.count
                                        ) {
                                            ChunkedText(text: thinking, lineSpacing: 3)
                                                .font(.system(size: max(8, 12 * zoomManager.zoomScale), design: .monospaced))
                                                .foregroundColor(.secondary)
                                                .frame(maxWidth: .infinity, alignment: .leading)
                                                .fixedSize(horizontal: false, vertical: true)
                                                .textSelection(.enabled)
                                        }
                                        .padding(.horizontal, 14)
                                        .padding(.vertical, 10)
                                        .background(Color.secondary.opacity(0.035))
                                        .cornerRadius(8)
                                        .overlay(
                                            RoundedRectangle(cornerRadius: 8)
                                                .stroke(Color.primary.opacity(0.05), lineWidth: 1)
                                        )
                                    } else if message.isThinking && isGenerating && message.prefillStatus == nil {
                                        HStack(spacing: 8) {
                                            StreamingPaceIndicatorView(isOffDisk: isStreamingOffDisk)
                                            Text(isStreamingOffDisk ? "Streaming MoE experts off SSD disk..." : "Generating thought process...")
                                                .font(.system(size: 12, design: .monospaced))
                                                .foregroundColor(.secondary.opacity(0.8))
                                        }
                                        .padding(.horizontal, 14)
                                        .padding(.vertical, 10)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                        .background(Color.secondary.opacity(0.035))
                                        .cornerRadius(8)
                                        .overlay(
                                            RoundedRectangle(cornerRadius: 8)
                                                .stroke(Color.primary.opacity(0.05), lineWidth: 1)
                                        )
                                    }
                                }
                            }
                        }
                    }

                    // Tool Calls Execution Cards & Sequential Timeline (if any tool calls were issued)
                    // Gesture calls keep a record for history reconstruction but are hidden here.
                    // The timeline summarises the whole turn, so it rides the
                    // first row rather than being repeated per slice.
                    if row.isFirst, let toolCalls = message.toolCalls {
                        let visibleToolCalls = toolCalls.filter { !$0.isGesture }
                        if !visibleToolCalls.isEmpty {
                            ToolExecutionTimelineView(toolCalls: visibleToolCalls)
                        }
                    }

                    // Inline agent-work indicator: shown while the model streams a
                    // tool call's arguments or the harness executes a running call,
                    // so slow calls (e.g. writing a script) still read as active work.
                    if row.isLast, isAgentWorkingOnToolCall {
                        AgentWorkingIndicatorView()
                            .padding(.top, 2)
                    }

                    // Main Response Text rendered via Rich Markdown Engine.
                    // Raw call markup is suppressed for tool-only turns, both while
                    // streaming and after the call has parsed. Only this row's
                    // slice of the parse is drawn; the parse itself is shared.
                    //
                    // A whole-message row passes NO blocks on purpose: its parse
                    // is the one `MarkdownMessageView` runs, on realization.
                    if !display.isEmpty, !row.segment.isEmpty {
                        MarkdownMessageView(
                            content: display,
                            // Only the row this message ENDS on may draw the
                            // streaming cursor: `isStreaming` marks that row's
                            // last block, so passing it for every slice drew a
                            // hare (and, for an oversized block, a pace
                            // indicator) once per segment of a split answer.
                            isStreaming: (isGenerating || isCompactingConversation)
                                && message.isThinking == false
                                && row.isLast,
                            isStreamingOffDisk: isStreamingOffDisk,
                            preparsedBlocks: row.segment.isWholeMessage ? nil : row.segment.blocks
                        )
                    } else if row.isLast, (isGenerating || isCompactingConversation) && !message.isThinking && !hasThinkingContent && (message.toolCalls == nil || message.toolCalls!.isEmpty) && !isStreamingToolCall {
                        // Only for non-thinking models during initial prefill / generation,
                        // or the /compact progress bubble before its first summary text
                        if let prefill = message.prefillStatus {
                            HStack(spacing: 8) {
                                ProgressView()
                                    .controlSize(.small)
                                Text(prefill)
                                    .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                                    .foregroundColor(.purple)
                            }
                            .padding(.horizontal, 12)
                            .padding(.vertical, 7)
                            .background(Color.purple.opacity(0.08))
                            .cornerRadius(8)
                        } else {
                            HStack(spacing: 8) {
                                StreamingPaceIndicatorView(isOffDisk: isStreamingOffDisk)
                                Text(isCompactingConversation ? "Summarizing the conversation..." : (isStreamingOffDisk ? "Streaming MoE experts off SSD disk..." : "Generating response..."))
                                    .font(.system(size: 13))
                                    .foregroundColor(.secondary)
                            }
                            .padding(.vertical, 4)
                        }
                    }

                    // Action & Metrics Footer (Osaurus Style Telemetry & Actions).
                    // Telemetry describes the whole turn, so it closes the last
                    // row rather than repeating under every slice.
                    if row.isLast, (!message.isThinking || !isGenerating) && (hasTelemetry || !display.isEmpty) {
                        HStack(spacing: 12) {
                            // Telemetry
                            HStack(spacing: 6) {
                                if let ttft = message.timeToFirstTokenSeconds {
                                    Text(String(format: "TTFT %.2fs", ttft))
                                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                                        .foregroundColor(.secondary.opacity(0.8))

                                    Text("•")
                                        .font(.system(size: 10))
                                        .foregroundColor(.secondary.opacity(0.4))
                                }

                                if message.tokensPerSec > 0 {
                                    HStack(spacing: 3) {
                                        Image(systemName: isStreamingOffDisk ? "tortoise.fill" : "hare.fill")
                                            .font(.system(size: 9, weight: .bold))
                                            .foregroundColor(isStreamingOffDisk ? .orange : .purple)
                                        Text(String(format: "%.1f tok/s", message.tokensPerSec))
                                            .font(.system(size: 11, weight: .medium, design: .monospaced))
                                            .foregroundColor(isStreamingOffDisk ? .orange : .purple)
                                    }

                                    Text("•")
                                        .font(.system(size: 10))
                                        .foregroundColor(.secondary.opacity(0.4))
                                }

                                if message.tokenCount > 0 {
                                    Text("\(message.tokenCount.formatted()) tokens")
                                        .font(.system(size: max(8.5, 11 * zoomManager.zoomScale), design: .monospaced))
                                        .foregroundColor(.secondary.opacity(0.8))
                                }

                                if let tau = message.jetSpecTau, tau > 1.0 {
                                    Text("•")
                                        .font(.system(size: 10))
                                        .foregroundColor(.secondary.opacity(0.4))
                                    HStack(spacing: 3) {
                                        Image(systemName: "bolt.badge.sparkle")
                                            .font(.system(size: max(7.5, 9.5 * zoomManager.zoomScale), weight: .bold))
                                            .foregroundColor(.cyan)
                                        Text(String(format: "JetSpec τ=%.1fx", tau))
                                            .font(.system(size: max(8.5, 11 * zoomManager.zoomScale), weight: .semibold, design: .monospaced))
                                            .foregroundColor(.cyan)
                                    }
                                }
                            }

                            Spacer()

                            // Action Buttons (only when there is visible text to act on)
                            if !display.isEmpty {
                                HStack(spacing: 8) {
                                    // Copy button
                                    Button(action: {
                                        NSPasteboard.general.clearContents()
                                        NSPasteboard.general.setString(message.content, forType: .string)
                                        isCopied = true
                                        DispatchQueue.main.asyncAfter(deadline: .now() + 2) {
                                            isCopied = false
                                        }
                                    }) {
                                        HStack(spacing: 4) {
                                            Image(systemName: isCopied ? "checkmark" : "doc.on.doc")
                                                .font(.system(size: max(8.5, 11 * zoomManager.zoomScale)))
                                            if isCopied {
                                                Text("Copied")
                                                    .font(.system(size: max(8.5, 11 * zoomManager.zoomScale)))
                                            }
                                        }
                                        .foregroundColor(isCopied ? .green : .secondary)
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 3)
                                        .background(Color.secondary.opacity(0.06))
                                        .cornerRadius(4)
                                    }
                                    .buttonStyle(.plain)
                                    .help("Copy full response")

                                    // Audio speak (model replies only)
                                    if message.role == .assistant {
                                        Button(action: {
                                            NSSpeechSynthesizer().startSpeaking(display)
                                        }) {
                                            Image(systemName: "speaker.wave.2")
                                                .font(.system(size: max(8.5, 11 * zoomManager.zoomScale)))
                                                .foregroundColor(.secondary)
                                                .padding(4)
                                                .background(Color.secondary.opacity(0.06))
                                                .cornerRadius(4)
                                        }
                                        .buttonStyle(.plain)
                                        .help("Read response aloud")
                                    }
                                }
                            }
                        }
                        .padding(.top, 4)
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: message.role == .user ? .trailing : .leading)
        }
    }

    /// Equality is the render fingerprint, not the message: only the row whose
    /// visible content changed re-renders when a turn streams.
    static func == (lhs: ChatMessageView, rhs: ChatMessageView) -> Bool {
        lhs.renderFingerprint == rhs.renderFingerprint
    }
}

/// Identity of the invisible marker at the end of an inspection region. Constant
/// per scroll area rather than per update: an id that changed with the content
/// would re-lay out the region on every chunk.
private let boundedInspectionTailAnchorID = "bounded-inspection-tail-anchor"

/// Characters of new content that make up one follow bucket for an inspection
/// region, about one line. The transcript throttles its own follow the same way.
private let boundedInspectionFollowBucketCharacters = 120

/// Draws long content inside a capped scroll area so it cannot grow its row past
/// the compositor's maximum layer height. Short content is drawn inline, exactly
/// as before, so the common case looks unchanged and allocates nothing extra.
///
/// This is the counterpart to row segmentation: a transcript row's markdown
/// blocks are split across rows, but reasoning traces, plan documents, compaction
/// summaries and tool-call lists ride a single row and cannot be split, so they
/// are bounded instead.
///
/// A LIVE region follows its own newest line. Once a trace is taller than the cap
/// the row stops growing, so the transcript's own bottom pin lands on the box and
/// shows its TOP while the newest reasoning is appended below the visible area.
/// Following the tail inside the box is what makes a long reasoning trace read as
/// progress rather than as a frozen block.
struct BoundedInspection<Content: View>: View {
    /// Whether the content would lay out taller than `maxHeight`. Passed in
    /// rather than measured so the caller decides with the same rule the
    /// segmenter uses, and so a short trace never pays for a scroll view.
    let isTall: Bool
    var maxHeight: CGFloat = TranscriptSegmenter.inspectionHeightCeiling
    /// True while this region's content is still arriving. A settled region opens
    /// at its start on purpose: reading a finished trace in order is the point of
    /// a trace, and following the tail of one the reader has not scrolled yet
    /// would hide how it began.
    var followsTail: Bool = false
    /// A coarse length of `content`, in characters, for the follow. Bucketed
    /// rather than exact because a chunk arrives several times a second and each
    /// jump costs a layout pass.
    var tailKey: Int = 0
    @ViewBuilder var content: Content

    @State private var isPinnedToTail = true
    /// Whether the READER is driving this scroll area. The region's pin rule is
    /// the transcript's (`TranscriptFollowPolicy`): only a reader's scroll may
    /// unpin it.
    @State private var isReaderScrolling = false

    var body: some View {
        if isTall {
            ScrollViewReader { proxy in
                ScrollView(.vertical, showsIndicators: true) {
                    VStack(alignment: .leading, spacing: 0) {
                        content
                        // The scroll target, inside the content rather than on
                        // `content` itself so the id cannot change what the
                        // content is.
                        Color.clear
                            .frame(height: 1)
                            .id(boundedInspectionTailAnchorID)
                    }
                }
                .frame(maxHeight: maxHeight)
                .onAppear {
                    // The region became tall mid-stream: land on the newest line
                    // rather than opening at its beginning.
                    guard followsTail, isPinnedToTail else { return }
                    followTail(proxy)
                }
                .onChange(of: tailFollowBucket) {
                    guard followsTail, isPinnedToTail else { return }
                    followTail(proxy)
                }
                .onScrollPhaseChange { _, newPhase in
                    isReaderScrolling = TranscriptFollowPolicy.isReaderDriven(newPhase)
                }
                .onScrollGeometryChange(for: TranscriptFollowPolicy.Snapshot.self) { geometry in
                    TranscriptFollowPolicy.Snapshot(
                        offset: geometry.contentOffset.y,
                        contentHeight: geometry.contentSize.height,
                        containerHeight: geometry.containerSize.height
                    )
                } action: { old, new in
                    // The transcript's own rule, shared rather than restated. A
                    // bare "any upward move unpins" read the clamp that follows
                    // a content shrink, and a re-measure while the box is laid
                    // out, as the reader leaving the tail, which is the defect
                    // `TranscriptFollowPolicy` was split out to stop repeating.
                    // This region's follow is bucket-driven, so only the pin half
                    // of the decision applies.
                    let outcome = TranscriptFollowPolicy.decide(
                        from: old,
                        to: new,
                        isPinned: isPinnedToTail,
                        isReaderScrolling: isReaderScrolling,
                        isFollowInFlight: false
                    )
                    if let pin = outcome.pin, pin != isPinnedToTail {
                        isPinnedToTail = pin
                    }
                }
            }
        } else {
            content
        }
    }

    /// The follow's throttle: the region jumps once per ~line of new content.
    private var tailFollowBucket: Int {
        tailKey / boundedInspectionFollowBucketCharacters
    }

    private func followTail(_ proxy: ScrollViewProxy) {
        // Deferred, so the frame carrying the growth is laid out before the
        // target is resolved; an immediate jump lands a chunk short.
        DispatchQueue.main.async {
            proxy.scrollTo(boundedInspectionTailAnchorID, anchor: .bottom)
        }
    }
}

// MARK: - Welcome / Empty State View
struct EmptyWelcomeView: View {
    @ObservedObject private var zoomManager = AppZoomManager.shared
    var modelName: String?
    var isStreamingOffDisk: Bool = false

    var body: some View {
        VStack(spacing: max(20, 28 * zoomManager.zoomScale)) {
            VStack(spacing: max(8, 12 * zoomManager.zoomScale)) {
                Image(systemName: "circle.hexagongrid.circle.fill")
                    .font(.system(size: max(36, 52 * zoomManager.zoomScale)))
                    .foregroundStyle(
                        LinearGradient(
                            colors: [.purple, .indigo, .blue],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )

                Text("How can I help you today?")
                    .font(.system(size: max(16, 22 * zoomManager.zoomScale), weight: .bold))

                if let model = modelName {
                    HStack(spacing: 6) {
                        Image(systemName: isStreamingOffDisk ? "tortoise.fill" : "hare.fill")
                            .font(.system(size: max(9, 12 * zoomManager.zoomScale)))
                            .foregroundColor(isStreamingOffDisk ? .orange : .purple)
                        Text("Powered by \(model) • \(isStreamingOffDisk ? "Dynamic SSD Streaming" : "Fast Unified RAM Engine")")
                            .font(.system(size: max(10, 13 * zoomManager.zoomScale)))
                            .foregroundColor(.secondary)
                    }
                } else {
                    Text("Load model weights in Settings (bottom left) to start generating.")
                        .font(.system(size: max(10, 13 * zoomManager.zoomScale)))
                        .foregroundColor(.secondary)
                }
            }

        }
        .frame(maxWidth: .infinity)
    }
}

// MARK: - Markdown Table & Typography Models

nonisolated public enum TextAlignmentType {
    case leading
    case center
    case trailing

    public var alignment: Alignment {
        switch self {
        case .leading: return .leading
        case .center: return .center
        case .trailing: return .trailing
        }
    }

    public var textAlignment: TextAlignment {
        switch self {
        case .leading: return .leading
        case .center: return .center
        case .trailing: return .trailing
        }
    }
}

nonisolated public struct MarkdownTableData: Identifiable, Equatable {
    public let id: String
    public let headers: [String]
    public let alignments: [TextAlignmentType]
    public let rows: [[String]]

    public init(headers: [String], alignments: [TextAlignmentType], rows: [[String]], id: String? = nil) {
        self.headers = headers
        self.alignments = alignments
        self.rows = rows
        self.id = id ?? "tbl-\(headers.joined(separator: "_"))-\(rows.count)"
    }
}

// MARK: - Markdown Block AST

public enum MarkdownBlock: Equatable {
    case heading(level: Int, text: String)
    case paragraph(text: String)
    case table(MarkdownTableData)
    case codeBlock(language: String, code: String)
    case blockquote(text: String)
    case listItem(number: Int?, text: String)
    case horizontalRule
}

public struct IdentifiableMarkdownBlock: Identifiable, Equatable {
    public let id: String
    public let block: MarkdownBlock
    public let isLast: Bool
}

// MARK: - Markdown Message View

struct MarkdownMessageView: View {
    @EnvironmentObject private var zoomManager: AppZoomManager
    let content: String
    var isStreaming: Bool = false
    var isStreamingOffDisk: Bool = false
    /// A slice of an already-parsed message, when the transcript is rendering
    /// one segment of a message it has split. Supplying blocks here is what
    /// keeps segmentation from multiplying parse cost: the full text is parsed
    /// once by `TranscriptPresentationCache` and each row renders its own slice,
    /// instead of every row re-parsing the whole message on realization.
    var preparsedBlocks: [MarkdownBlock]? = nil

    /// Memoizes this message's block parse. Parsing runs ~20 regex passes over
    /// the whole text (measured at ~30 ms per 40 KB and ~85 ms per 120 KB), and
    /// a streaming turn re-renders the transcript on every chunk; re-parsing
    /// every message each frame saturates the main thread once a conversation
    /// gets long, which leaves the transcript unpainted until a manual scroll.
    /// Only the message whose text actually changed re-parses. A reference type
    /// lets the body refresh the memo in place without scheduling an update.
    private final class BlockMemo {
        var content: String?
        var repairs = true
        var blocks: [MarkdownBlock] = []
        /// The derived `IdentifiableMarkdownBlock` array, kept beside the parse
        /// it came from. Rebuilding it re-derived every block id on every body
        /// pass, which is O(blocks) work per frame on a message that had not
        /// changed at all. Invalidated with `blocks`, so the two cannot drift.
        var identifiable: [IdentifiableMarkdownBlock] = []
    }

    @State private var memo = BlockMemo()

    private var parsedBlocks: [MarkdownBlock] {
        if let preparsedBlocks { return preparsedBlocks }
        // While the answer streams, skip the malformed-markdown repair passes:
        // they cost more than the rest of the parse together and the growing
        // text is re-parsed on every UI update. The settled message re-parses
        // once with them enabled, so its rendering is unaffected.
        let wantsRepairs = !isStreaming
        if memo.content == content, memo.repairs == wantsRepairs { return memo.blocks }
        let parsed = parseMarkdownBlocks(content, repairs: wantsRepairs)
        memo.content = content
        memo.repairs = wantsRepairs
        memo.blocks = parsed
        memo.identifiable = []
        return parsed
    }

    private var identifiableBlocks: [IdentifiableMarkdownBlock] {
        let rawBlocks = parsedBlocks
        if preparsedBlocks == nil, !memo.identifiable.isEmpty,
           memo.identifiable.count == rawBlocks.count {
            return memo.identifiable
        }
        let derived = Self.identifiableBlocks(from: rawBlocks, isStreaming: isStreaming)
        if preparsedBlocks == nil { memo.identifiable = derived }
        return derived
    }

    /// Derives the render list for a block array. Split out so the memoized
    /// path and the segment path build ids with the same rules.
    static func identifiableBlocks(
        from rawBlocks: [MarkdownBlock],
        isStreaming: Bool
    ) -> [IdentifiableMarkdownBlock] {
        rawBlocks.enumerated().map { index, block in
            let isLast = isStreaming && (index == rawBlocks.count - 1)
            let blockId: String
            switch block {
            case .heading(let lvl, _): blockId = "h-\(index)-\(lvl)"
            case .paragraph: blockId = "p-\(index)"
            case .table(let tbl): blockId = "tbl-\(index)-\(tbl.headers.count)"
            case .codeBlock(let lang, _): blockId = "code-\(index)-\(lang)"
            case .blockquote: blockId = "q-\(index)"
            case .listItem(let num, _): blockId = "li-\(index)-\(num ?? 0)"
            case .horizontalRule: blockId = "hr-\(index)"
            }
            return IdentifiableMarkdownBlock(id: blockId, block: block, isLast: isLast)
        }
    }

    var body: some View {
        // Spacing is applied as per-child top padding rather than as the stack's
        // `spacing`, so the first block of a row sits flush against the row
        // above it: a message split to fit the budget draws continuously rather
        // than gaining a paragraph break at every row boundary. For a message
        // that fits one row this is pixel-identical to `VStack(spacing: 10)`.
        VStack(alignment: .leading, spacing: 0) {
            ForEach(Array(identifiableBlocks.enumerated()), id: \.element.id) { index, item in
                Group {
                    switch item.block {
                    case .heading(let level, let text):
                        renderHeading(level: level, text: text, isLast: item.isLast)
                    case .paragraph(let text):
                        renderParagraph(text: text, isLast: item.isLast)
                    case .table(let table):
                        MarkdownTableView(table: table, isLast: item.isLast, isStreamingOffDisk: isStreamingOffDisk)
                    case .codeBlock(let language, let code):
                        CodeBlockCard(
                            language: language,
                            code: code,
                            isStreaming: item.isLast,
                            isStreamingOffDisk: isStreamingOffDisk
                        )
                    case .blockquote(let text):
                        renderBlockquote(text: text, isLast: item.isLast)
                    case .listItem(let number, let text):
                        renderListItem(number: number, text: text, isLast: item.isLast)
                    case .horizontalRule:
                        Divider()
                            .padding(.vertical, 6)
                    }
                }
                .padding(.top, index == 0 ? 0 : 10)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    // MARK: - Block Renderers

    @ViewBuilder
    private func renderHeading(level: Int, text: String, isLast: Bool) -> some View {
        let baseSize: CGFloat = (level == 1 ? 19 : (level == 2 ? 16.5 : (level == 3 ? 15 : 14)))
        let size: CGFloat = baseSize * zoomManager.zoomScale
        let weight: Font.Weight = level <= 2 ? .bold : .semibold
        let topPad: CGFloat = level == 1 ? 12 : (level == 2 ? 10 : 6)
        let botPad: CGFloat = level == 1 ? 4 : 2

        if isLast {
            (Text(LocalizedStringKey(text)) + Text(" ") + Text(Image(systemName: isStreamingOffDisk ? "tortoise.fill" : "hare.fill")).foregroundColor(isStreamingOffDisk ? .orange : .purple).font(.system(size: max(8, 11 * zoomManager.zoomScale), weight: .bold)))
                .font(.system(size: max(9, size), weight: weight))
                .foregroundColor(.primary)
                .padding(.top, topPad)
                .padding(.bottom, botPad)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
        } else {
            Text(LocalizedStringKey(text))
                .font(.system(size: max(9, size), weight: weight))
                .foregroundColor(.primary)
                .padding(.top, topPad)
                .padding(.bottom, botPad)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    /// Paragraph text, drawn as bounded chunks only once a single text view
    /// would be too tall to paint. The split happens inside the block rather
    /// than by emitting sibling blocks, so a paragraph keeps its own spacing
    /// and does not gain an inter-block gap at each boundary.
    @ViewBuilder
    private func paragraphText(_ text: String) -> some View {
        if LongTextChunker.isOversized(text) {
            ChunkedText(text: text, lineSpacing: 4, parsesMarkdown: true)
        } else {
            Text(LocalizedStringKey(text))
        }
    }

    @ViewBuilder
    private func renderParagraph(text: String, isLast: Bool) -> some View {
        let fontSize = max(9, 14 * zoomManager.zoomScale)
        let oversized = LongTextChunker.isOversized(text)
        if isLast && !oversized {
            (Text(LocalizedStringKey(text)) + Text(" ") + Text(Image(systemName: isStreamingOffDisk ? "tortoise.fill" : "hare.fill")).foregroundColor(isStreamingOffDisk ? .orange : .purple).font(.system(size: max(8, 11 * zoomManager.zoomScale), weight: .bold)))
                .font(.system(size: fontSize))
                .lineSpacing(4)
                .foregroundColor(.primary)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
        } else {
            VStack(alignment: .leading, spacing: 2) {
                paragraphText(text)
                if isLast {
                    StreamingPaceIndicatorView(isOffDisk: isStreamingOffDisk)
                }
            }
            .font(.system(size: fontSize))
            .lineSpacing(4)
            .foregroundColor(.primary)
            .textSelection(.enabled)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    /// Blockquote text, bounded the same way as a paragraph: splitting inside
    /// the block keeps one bar and one background instead of a stack of quote
    /// boxes.
    @ViewBuilder
    private func blockquoteText(_ text: String) -> some View {
        if LongTextChunker.isOversized(text) {
            ChunkedText(text: text, lineSpacing: 3.5, parsesMarkdown: true)
        } else {
            Text(LocalizedStringKey(text))
        }
    }

    @ViewBuilder
    private func renderBlockquote(text: String, isLast: Bool) -> some View {
        let fontSize = max(8.5, 13.5 * zoomManager.zoomScale)
        let oversized = LongTextChunker.isOversized(text)
        HStack(alignment: .top, spacing: 10) {
            RoundedRectangle(cornerRadius: 1.5)
                .fill(
                    LinearGradient(
                        colors: [.purple, .indigo],
                        startPoint: .top,
                        endPoint: .bottom
                    )
                )
                .frame(width: 3.5)

            if isLast && !oversized {
                (Text(LocalizedStringKey(text)) + Text(" ") + Text(Image(systemName: isStreamingOffDisk ? "tortoise.fill" : "hare.fill")).foregroundColor(isStreamingOffDisk ? .orange : .purple).font(.system(size: max(8, 11 * zoomManager.zoomScale), weight: .bold)))
                    .font(.system(size: fontSize))
                    .italic()
                    .foregroundColor(.secondary)
                    .lineSpacing(3.5)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                VStack(alignment: .leading, spacing: 2) {
                    blockquoteText(text)
                    if isLast {
                        StreamingPaceIndicatorView(isOffDisk: isStreamingOffDisk)
                    }
                }
                .font(.system(size: fontSize))
                .italic()
                .foregroundColor(.secondary)
                .lineSpacing(3.5)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.vertical, 6)
        .padding(.horizontal, 10)
        .background(Color.purple.opacity(0.04))
        .cornerRadius(6)
    }

    @ViewBuilder
    private func listItemText(_ text: String) -> some View {
        if LongTextChunker.isOversized(text) {
            ChunkedText(text: text, lineSpacing: 3, parsesMarkdown: true)
        } else {
            Text(LocalizedStringKey(text))
        }
    }

    @ViewBuilder
    private func renderListItem(number: Int?, text: String, isLast: Bool) -> some View {
        let fontSize = max(9, 14 * zoomManager.zoomScale)
        let oversized = LongTextChunker.isOversized(text)
        HStack(alignment: .top, spacing: 8) {
            if let num = number {
                Text("\(num).")
                    .font(.system(size: max(8.5, 13 * zoomManager.zoomScale), weight: .semibold, design: .monospaced))
                    .foregroundColor(.secondary)
                    .frame(minWidth: 20, alignment: .trailing)
            } else {
                Text("•")
                    .font(.system(size: max(10, 15 * zoomManager.zoomScale), weight: .bold))
                    .foregroundColor(.purple)
                    .frame(width: 14, alignment: .center)
            }

            if isLast && !oversized {
                (Text(LocalizedStringKey(text)) + Text(" ") + Text(Image(systemName: isStreamingOffDisk ? "tortoise.fill" : "hare.fill")).foregroundColor(isStreamingOffDisk ? .orange : .purple).font(.system(size: max(8, 11 * zoomManager.zoomScale), weight: .bold)))
                    .font(.system(size: fontSize))
                    .lineSpacing(3)
                    .foregroundColor(.primary)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                VStack(alignment: .leading, spacing: 2) {
                    listItemText(text)
                    if isLast {
                        StreamingPaceIndicatorView(isOffDisk: isStreamingOffDisk)
                    }
                }
                .font(.system(size: fontSize))
                .lineSpacing(3)
                .foregroundColor(.primary)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.vertical, 1.5)
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

// MARK: - Native Markdown Table Card View (SwiftUI Grid)

/// One table cell's text, drawn inside a capped region when it is too large to
/// draw inline.
///
/// `TranscriptSegmenter.splitTable` splits a table by ROW, and a cell is
/// atomic, so a tool result pasted into one cell produced a row that no split
/// could bound: a 33,000-character cell in a three-column table measured as a
/// single 51,000 pt segment. The cell is therefore bounded where it is DRAWN,
/// and `drawnTableRowLineCount` prices the same cap so the estimate the
/// segmenter reports matches the height the reader gets.
private struct MarkdownTableCellText: View {
    let text: String
    let fontSize: CGFloat
    var weight: Font.Weight = .regular
    let alignment: TextAlignmentType

    /// Height cap for one capped cell. The same ceiling the tool-call card puts
    /// on its own output, because this is the same content in a different
    /// container: a tool result, kept reachable but not given the row.
    static let cappedHeight: CGFloat = 240

    var body: some View {
        if TranscriptSegmenter.tableCellNeedsCapping(text) {
            ScrollView(.vertical, showsIndicators: true) {
                ChunkedText(text: text, parsesMarkdown: true)
                    .font(.system(size: fontSize, weight: weight))
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
            }
            // An exact height rather than a maximum: a scroll view reports no
            // intrinsic height, so inside a `Grid` row the cell would otherwise
            // be sized by the row it is itself sizing.
            .frame(height: Self.cappedHeight)
        } else {
            Text(LocalizedStringKey(text))
                .font(.system(size: fontSize, weight: weight))
                .multilineTextAlignment(alignment.textAlignment)
                .fixedSize(horizontal: false, vertical: true)
                .textSelection(.enabled)
        }
    }
}

struct MarkdownTableView: View {
    @EnvironmentObject private var zoomManager: AppZoomManager
    let table: MarkdownTableData
    var isLast: Bool = false
    var isStreamingOffDisk: Bool = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            // A cell keeps a `minWidth` so a table reads as columns rather than
            // as ragged text, which means ~10 columns have an intrinsic minimum
            // wider than a narrow transcript column. Cells wrap, so the table
            // shrinks horizontally only until that minimum, and the transcript's
            // own vertical scroll view cannot pan: without a horizontal scroll
            // view the right-hand columns are simply unreachable. This is the
            // one nested scroll area that earns its own layer, because the
            // alternative is losing content.
            Group {
                ScrollView(.horizontal, showsIndicators: true) {
                    Grid(alignment: .leading, horizontalSpacing: 0, verticalSpacing: 0) {
                        // Header Row
                        GridRow {
                            ForEach(0..<table.headers.count, id: \.self) { colIdx in
                                let header = table.headers[colIdx]
                                let align = table.alignments.indices.contains(colIdx) ? table.alignments[colIdx] : .leading
                                HStack(spacing: 0) {
                                    MarkdownTableCellText(
                                        text: header,
                                        fontSize: max(8.5, 13 * zoomManager.zoomScale),
                                        weight: .bold,
                                        alignment: align
                                    )
                                    .foregroundColor(.secondary)
                                    .padding(.horizontal, 14)
                                    .padding(.vertical, 9)
                                    .frame(minWidth: 90, alignment: align.alignment)

                                    if colIdx < table.headers.count - 1 {
                                        Divider()
                                            .opacity(0.35)
                                    }
                                }
                            }
                        }
                        .background(Color.secondary.opacity(0.08))

                        // Header Divider
                        GridRow {
                            Divider()
                                .gridCellColumns(max(1, table.headers.count))
                        }

                        // Data Rows
                        ForEach(0..<table.rows.count, id: \.self) { rowIdx in
                            let row = table.rows[rowIdx]
                            GridRow {
                                ForEach(0..<table.headers.count, id: \.self) { colIdx in
                                    let cell = colIdx < row.count ? row[colIdx] : ""
                                    let align = table.alignments.indices.contains(colIdx) ? table.alignments[colIdx] : .leading
                                    HStack(spacing: 0) {
                                        MarkdownTableCellText(
                                            text: cell,
                                            fontSize: max(8.5, 13 * zoomManager.zoomScale),
                                            alignment: align
                                        )
                                        .foregroundColor(.primary)
                                        .padding(.horizontal, 14)
                                        .padding(.vertical, 8)
                                        .frame(minWidth: 90, alignment: align.alignment)

                                        if colIdx < table.headers.count - 1 {
                                            Divider()
                                                .opacity(0.25)
                                        }
                                    }
                                }
                            }
                            .background(rowIdx % 2 == 1 ? Color.secondary.opacity(0.03) : Color.clear)

                            if rowIdx < table.rows.count - 1 {
                                GridRow {
                                    Divider()
                                        .opacity(0.25)
                                        .gridCellColumns(max(1, table.headers.count))
                                }
                            }
                        }
                    }
                }
                .background(Color(NSColor.controlBackgroundColor).opacity(0.5))
                .cornerRadius(10)
                .overlay(
                    RoundedRectangle(cornerRadius: 10)
                        .stroke(Color.primary.opacity(0.08), lineWidth: 1)
                )
            }

            if isLast {
                HStack(spacing: 6) {
                    StreamingPaceIndicatorView(isOffDisk: isStreamingOffDisk)
                    if isStreamingOffDisk {
                        Text("Streaming MoE experts off NVMe disk...")
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundColor(.orange)
                    }
                }
                .padding(.top, 2)
            }
        }
        .padding(.vertical, 6)
    }
}

// MARK: - Native Multi-Language Syntax Highlighter (Pure Swift AST / Token Engine)

public struct NativeSyntaxHighlighter {
    public static func highlight(code: String, language: String) -> AttributedString {
        let lang = language.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        
        let kwList: Set<String>
        let isPythonLike = (lang == "python" || lang == "py" || lang == "sh" || lang == "bash" || lang == "yaml" || lang == "yml")
        
        switch lang {
        case "swift":
            kwList = ["func", "var", "let", "struct", "class", "enum", "protocol", "extension", "guard", "if", "else", "for", "in", "while", "return", "import", "public", "private", "fileprivate", "internal", "open", "static", "final", "override", "mutating", "async", "await", "throws", "try", "catch", "throw", "switch", "case", "default", "break", "continue", "where", "init", "deinit", "some", "any", "typealias", "nil", "true", "false", "self", "Self"]
        case "python", "py":
            kwList = ["def", "class", "import", "from", "as", "return", "if", "elif", "else", "for", "while", "in", "try", "except", "finally", "with", "raise", "pass", "break", "continue", "lambda", "yield", "async", "await", "assert", "global", "nonlocal", "True", "False", "None", "self"]
        case "rust", "rs":
            kwList = ["fn", "let", "mut", "struct", "enum", "impl", "trait", "pub", "use", "mod", "crate", "return", "if", "else", "match", "for", "in", "while", "loop", "break", "continue", "async", "await", "move", "ref", "type", "const", "static", "where", "true", "false", "unsafe"]
        case "javascript", "js", "typescript", "ts":
            kwList = ["function", "const", "let", "var", "class", "interface", "type", "import", "export", "from", "return", "if", "else", "for", "while", "switch", "case", "default", "break", "continue", "async", "await", "try", "catch", "throw", "new", "this", "typeof", "instanceof", "true", "false", "null", "undefined"]
        case "c", "cpp", "c++", "metal":
            kwList = ["kernel", "device", "constant", "threadgroup", "thread", "void", "int", "float", "double", "char", "bool", "struct", "class", "return", "if", "else", "for", "while", "switch", "case", "break", "continue", "template", "typename", "namespace", "include", "typedef"]
        default:
            kwList = ["func", "def", "fn", "function", "var", "let", "const", "struct", "class", "return", "import", "if", "else", "for", "while", "true", "false", "null", "nil", "None"]
        }
        
        let typeList: Set<String> = ["Int", "String", "Bool", "Float", "Double", "UInt32", "UInt64", "Int32", "Int64", "Data", "URL", "View", "Text", "Color", "Array", "Dictionary", "Set", "Optional", "Result", "Task", "MainActor", "MTLDevice", "MTLBuffer", "MTLCommandQueue"]
        
        var result = AttributedString()
        let lines = code.components(separatedBy: "\n")
        
        for (lineIdx, line) in lines.enumerated() {
            var lineAttr = AttributedString()
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            let isCommentLine = isPythonLike ? trimmed.hasPrefix("#") : (trimmed.hasPrefix("//") || trimmed.hasPrefix("/*") || trimmed.hasPrefix("*"))
            
            if isCommentLine {
                var commentAttr = AttributedString(line)
                commentAttr.foregroundColor = Color.secondary.opacity(0.8)
                lineAttr.append(commentAttr)
            } else {
                var idx = line.startIndex
                while idx < line.endIndex {
                    let remaining = String(line[idx...])
                    
                    // 1. Comment till end of line
                    if (!isPythonLike && remaining.hasPrefix("//")) || (isPythonLike && remaining.hasPrefix("#")) {
                        var cAttr = AttributedString(remaining)
                        cAttr.foregroundColor = Color.secondary.opacity(0.8)
                        lineAttr.append(cAttr)
                        break
                    }
                    
                    // 2. String literal ("..." or '...' or `...`)
                    if remaining.hasPrefix("\"") || remaining.hasPrefix("'") || remaining.hasPrefix("`") {
                        let quote = remaining.first!
                        var endIdx = line.index(after: idx)
                        var escaped = false
                        while endIdx < line.endIndex {
                            let ch = line[endIdx]
                            if escaped {
                                escaped = false
                            } else if ch == "\\" {
                                escaped = true
                            } else if ch == quote {
                                endIdx = line.index(after: endIdx)
                                break
                            }
                            endIdx = line.index(after: endIdx)
                        }
                        let strContent = String(line[idx..<endIdx])
                        var strAttr = AttributedString(strContent)
                        strAttr.foregroundColor = Color.green
                        lineAttr.append(strAttr)
                        idx = endIdx
                        continue
                    }
                    
                    // 3. Word / Identifier
                    if let wordMatch = remaining.range(of: #"^[a-zA-Z_][a-zA-Z0-9_]*"#, options: .regularExpression) {
                        let word = String(remaining[wordMatch])
                        var wAttr = AttributedString(word)
                        if kwList.contains(word) {
                            wAttr.foregroundColor = Color.purple
                            wAttr.font = .system(size: 12.5, weight: .bold, design: .monospaced)
                        } else if typeList.contains(word) {
                            wAttr.foregroundColor = Color.teal
                            wAttr.font = .system(size: 12.5, weight: .semibold, design: .monospaced)
                        }
                        lineAttr.append(wAttr)
                        idx = line.index(idx, offsetBy: word.count)
                        continue
                    }
                    
                    // 4. Number
                    if let numMatch = remaining.range(of: #"^(0x[0-9a-fA-F]+|\d+(\.\d+)?)"#, options: .regularExpression) {
                        let num = String(remaining[numMatch])
                        var nAttr = AttributedString(num)
                        nAttr.foregroundColor = Color.orange
                        lineAttr.append(nAttr)
                        idx = line.index(idx, offsetBy: num.count)
                        continue
                    }
                    
                    // 5. Plain character
                    let char = remaining.first!
                    let charAttr = AttributedString(String(char))
                    lineAttr.append(charAttr)
                    idx = line.index(after: idx)
                }
            }
            
            result.append(lineAttr)
            if lineIdx < lines.count - 1 {
                result.append(AttributedString("\n"))
            }
        }
        
        return result
    }
}

// MARK: - Dedicated Code Block Card with Header, Syntax Highlighting & Copy Button

struct CodeBlockCard: View {
    @EnvironmentObject private var zoomManager: AppZoomManager
    let language: String
    let code: String
    var isStreaming: Bool = false
    var isStreamingOffDisk: Bool = false
    @State private var isCopied: Bool = false

    /// Highlights at most this many characters. The highlighter walks the code
    /// line by line (measured ~23 ms per 11 KB), so a 90k-character block would
    /// cost most of a second on the main thread; past this size plain
    /// monospaced text is the better trade.
    private static let highlightCharacterLimit = 40_000

    /// Memoizes the chunk split and each chunk's highlighted form. Highlighting
    /// ~11 KB costs ~23 ms, and the old cache was filled in `onAppear` after the
    /// first body pass had already highlighted synchronously, so a block paid
    /// that cost twice the first time it was realized. Reference type so the
    /// body can refresh it in place without scheduling an update.
    private final class HighlightMemo {
        var language: String?
        var code: String?
        var chunks: [String] = []
        var highlighted: [AttributedString?] = []
    }

    @State private var highlightMemo = HighlightMemo()

    /// The block is drawn as bounded chunks: one giant text view is never
    /// painted on macOS once it outgrows the compositor's maximum layer.
    private var chunks: [String] {
        if highlightMemo.language == language, highlightMemo.code == code {
            return highlightMemo.chunks
        }
        let split = LongTextChunker.chunks(of: code)
        highlightMemo.language = language
        highlightMemo.code = code
        highlightMemo.chunks = split
        highlightMemo.highlighted = Array(repeating: nil, count: split.count)
        return split
    }

    private func text(forChunk index: Int) -> AttributedString {
        let split = chunks
        // A stale index can only mean the split shrank under this body pass.
        // Render nothing rather than the whole block, which would put an
        // unbounded text view back in the slot this chunking exists to avoid.
        guard split.indices.contains(index) else { return AttributedString() }
        if isStreaming || code.count > Self.highlightCharacterLimit {
            return AttributedString(split[index])
        }
        if let cached = highlightMemo.highlighted[index] { return cached }
        let value = NativeSyntaxHighlighter.highlight(code: split[index], language: language)
        highlightMemo.highlighted[index] = value
        return value
    }

    private var displayLanguage: String {
        let clean = language.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if clean.isEmpty { return "CODE" }
        return clean.uppercased()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Header Bar
            HStack {
                HStack(spacing: 6) {
                    Image(systemName: "chevron.left.forwardslash.chevron.right")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundColor(.purple)

                    Text(displayLanguage)
                        .font(.system(size: max(8.5, 11 * zoomManager.zoomScale), weight: .bold, design: .monospaced))
                        .foregroundColor(.secondary)

                    if isStreaming {
                        StreamingPaceIndicatorView(isOffDisk: isStreamingOffDisk)
                    }
                }

                Spacer()

                Button(action: copyCode) {
                    HStack(spacing: 4) {
                        Image(systemName: isCopied ? "checkmark" : "doc.on.doc")
                            .font(.system(size: 10))
                        Text(isCopied ? "Copied!" : "Copy")
                            .font(.system(size: 10, weight: .medium))
                    }
                    .foregroundColor(isCopied ? .green : .secondary)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(Color.secondary.opacity(0.08))
                    .cornerRadius(4)
                }
                .buttonStyle(.plain)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 7)
            .background(Color(NSColor.controlBackgroundColor))

            Divider()

            // Code Text Canvas with Native Syntax Highlighting (Cached)
            // A block that is still growing renders as plain monospaced text:
            // highlighting ~11 KB costs ~23 ms and used to rerun on every
            // streamed chunk, which is most of a frame budget spent on a block
            // whose tail is still changing. It highlights once it settles.
            // No horizontal `ScrollView` here. Every code block used to wrap
            // itself in one, so a long agent turn accumulated 30–100 nested
            // scroll views inside a single lazy row, each allocating a layer —
            // and the row that could not paint was the one carrying them. Long
            // lines wrap instead, so a block contributes one layer.
            VStack(alignment: .leading, spacing: 3) {
                ForEach(chunks.indices, id: \.self) { index in
                    Text(text(forChunk: index))
                        .lineSpacing(3)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            .font(.system(size: max(8.5, 12.5 * zoomManager.zoomScale), design: .monospaced))
            .textSelection(.enabled)
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(NSColor.textBackgroundColor))
        }
        .cornerRadius(8)
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(Color.primary.opacity(0.08), lineWidth: 1)
        )
        .padding(.vertical, 4)
    }

    private func copyCode() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(code, forType: .string)
        isCopied = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) {
            isCopied = false
        }
    }
}

// MARK: - Streaming Pace Indicator (Bunny vs. Tortoise)

struct StreamingPaceIndicatorView: View {
    let isOffDisk: Bool
    @State private var isFading: Bool = false

    var body: some View {
        HStack(spacing: 3) {
            Image(systemName: isOffDisk ? "tortoise.fill" : "hare.fill")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(
                    isOffDisk
                        ? LinearGradient(colors: [.orange, .yellow], startPoint: .topLeading, endPoint: .bottomTrailing)
                        : LinearGradient(colors: [.purple, .indigo, .cyan], startPoint: .topLeading, endPoint: .bottomTrailing)
                )
                .opacity(isFading ? 1.0 : 0.25)
                .scaleEffect(isFading ? 1.08 : 0.92)
        }
        .padding(.horizontal, 4)
        .padding(.vertical, 1)
        .background(
            (isOffDisk ? Color.orange : Color.purple)
                .opacity(isFading ? 0.12 : 0.03)
        )
        .cornerRadius(6)
        .onAppear {
            withAnimation(
                Animation.easeInOut(duration: 0.85)
                    .repeatForever(autoreverses: true)
            ) {
                isFading = true
            }
        }
        .help(isOffDisk ? "Streaming MoE experts off NVMe SSD (Paging)" : "Fast Streaming in Unified RAM (Dense / Resident)")
    }
}

// MARK: - Agent Working Indicator (Inline Tool-Call Activity)

/// A pulsing "Working..." pill shown inline in the chat while the agent streams
/// or executes a tool call, so long-running calls read as active work rather than
/// a stalled conversation.
struct AgentWorkingIndicatorView: View {
    var label: String = "Working..."
    @ObservedObject private var zoomManager = AppZoomManager.shared
    @State private var isFading: Bool = false

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: "gearshape.2.fill")
                .font(.system(size: max(9, 11 * zoomManager.zoomScale), weight: .semibold))
                .foregroundStyle(
                    LinearGradient(colors: [.purple, .indigo, .cyan], startPoint: .topLeading, endPoint: .bottomTrailing)
                )
                .opacity(isFading ? 1.0 : 0.3)
                .scaleEffect(isFading ? 1.08 : 0.92)

            Text(label)
                .font(.system(size: max(9.5, 12 * zoomManager.zoomScale), weight: .medium))
                .foregroundColor(.secondary)
                .opacity(isFading ? 1.0 : 0.5)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .background(Color.purple.opacity(isFading ? 0.12 : 0.03))
        .cornerRadius(6)
        .onAppear {
            withAnimation(
                Animation.easeInOut(duration: 0.85)
                    .repeatForever(autoreverses: true)
            ) {
                isFading = true
            }
        }
        .help("The agent is working on a tool call")
    }
}

// MARK: - Markdown Pre-processing Normalizer (Pre-compiled Regex Cache)

private enum MarkdownRegexCache {
    // The HTML tag patterns exclude the private-use range `MarkdownCodeMask`
    // uses for its placeholder. A tag class like `[^>]*` would otherwise match
    // a placeholder — `a<b and `x` > c` reads as one tag from `<b` to `>`,
    // swallowing the placeholder and shifting every later region in
    // `restoring`. The range is written `\x{E000}` because ICU rejects the
    // Swift-style `\u{E000}` and the pattern would compile to nil.
    static let br = try? NSRegularExpression(pattern: #"<br\s*/?>"# , options: [.caseInsensitive])
    static let p = try? NSRegularExpression(pattern: #"</?p\b[^>\x{E000}-\x{F8FF}]*>"#, options: [.caseInsensitive])
    static let div = try? NSRegularExpression(pattern: #"</?div\b[^>\x{E000}-\x{F8FF}]*>"#, options: [.caseInsensitive])
    static let b = try? NSRegularExpression(pattern: #"<(?:b|strong)\b[^>\x{E000}-\x{F8FF}]*>(.*?)</(?:b|strong)>"#, options: [.caseInsensitive, .dotMatchesLineSeparators])
    static let i = try? NSRegularExpression(pattern: #"<(?:i|em)\b[^>\x{E000}-\x{F8FF}]*>(.*?)</(?:i|em)>"#, options: [.caseInsensitive, .dotMatchesLineSeparators])
    static let code = try? NSRegularExpression(pattern: #"<code\b[^>\x{E000}-\x{F8FF}]*>(.*?)</code>"#, options: [.caseInsensitive, .dotMatchesLineSeparators])
    static let li = try? NSRegularExpression(pattern: #"<li\b[^>\x{E000}-\x{F8FF}]*>(.*?)(?:</li>|$)"#, options: [.caseInsensitive, .dotMatchesLineSeparators])
    static let ul = try? NSRegularExpression(pattern: #"</?(?:ul|ol)\b[^>\x{E000}-\x{F8FF}]*>"#, options: [.caseInsensitive])
    static let span = try? NSRegularExpression(pattern: #"<span\b[^>\x{E000}-\x{F8FF}]*>(.*?)</span>"#, options: [.caseInsensitive, .dotMatchesLineSeparators])
    static let sup = try? NSRegularExpression(pattern: #"<sup>(.*?)</sup>"#, options: [.caseInsensitive, .dotMatchesLineSeparators])
    static let sub = try? NSRegularExpression(pattern: #"<sub>(.*?)</sub>"#, options: [.caseInsensitive, .dotMatchesLineSeparators])
    static let strayHtml = try? NSRegularExpression(pattern: #"</?[a-zA-Z][^>\x{E000}-\x{F8FF}]*>"#, options: [])
    // A heading glued to prose is repaired when whitespace or closing
    // punctuation precedes it, or when a run of two or more hashes follows a
    // non-space character directly (`text#### Heading`). A single hash glued to
    // a word is left alone: `C# code` and `F# is fun` are not headings, and no
    // pattern can tell them from `text# H`.
    static let stuckHeading = try? NSRegularExpression(pattern: #"([^\n#])(?:[ \t]+|(?<=[.!?:;)"'])|(?<![ \t])(?=#{2,6}[ \t]))(#{1,6}[ \t]+)"#, options: [])
    static let headingGlue = try? NSRegularExpression(pattern: #"(#{1,6}[ \t]+[^\n]+?)([a-z])([A-Z]{2,}|\b(?:BF16|FP8|FP16|FP32|INT8|GPU|CPU|NPU|TPU)\b)"#, options: [])
    static let inlineList = try? NSRegularExpression(pattern: #"([^\n])[ \t]*(?:-[ \t]+|•[ \t]+|\*[ \t]+)([A-Z0-9])"#, options: [])
    static let inlineNumList = try? NSRegularExpression(pattern: #"([.:;?!])[ \t]*(\d{1,2}\.[ \t]+[A-Z])"#, options: [])
    static let sentenceGlue = try? NSRegularExpression(pattern: #"([a-z0-9])\.([A-Z])"#, options: [])
    static let titleTable = try? NSRegularExpression(pattern: #"(?:^|\n)([^|\n#]+?)[ \t]*\|[ \t]*([A-Za-z0-9][^\n]*\|[^\n]*)"#, options: [])
    static let fixSepPipes = try? NSRegularExpression(pattern: #"(?:^|\n)(\|[|:\- ]+[-:])(?=\n|$)"#, options: [])
    static let multiSep = try? NSRegularExpression(pattern: #"(\|[|:\- ]+\|)\s*\n\s*(\|[|:\- ]+\|)"#, options: [])
    static let sectionHeader = try? NSRegularExpression(pattern: #"(?:^|\n)\s*--\s*([^-\n]+?)\s*--\s*\|?"#, options: [.anchorsMatchLines])
    static let hrHeader = try? NSRegularExpression(pattern: #"---+[\t ]*(#{1,6}\s*)"#, options: [])
    static let stuckBullet = try? NSRegularExpression(pattern: #"([^\n])(•[ \t]+[A-Za-z0-9])"#, options: [])
    static let multiNl = try? NSRegularExpression(pattern: #"\n{3,}"#, options: [])
}

/// The code regions of an answer, masked so the normalization passes cannot
/// rewrite them.
///
/// The passes in `normalizeMarkdownText` are regex rewrites of model-emitted
/// markdown — headings, lists, table pipes, HTML tags — and each matches
/// characters that are ordinary code syntax. A backticked `` `# Tools` `` is a
/// heading reference, not a heading; `a || b` in a code span is an operator,
/// not a doubled table pipe; `Array<String>` is a type, not an HTML tag. The
/// regions are swapped for a placeholder character before the passes and put
/// back afterwards, so code reaches the block parser verbatim.
///
/// "Verbatim" has one exception: `normalizeMarkdownText` folds `\r\n` and
/// bare `\r` to `\n` before the mask is taken, so a carriage return inside a
/// code span or fence is normalized too. That is deliberate — the block
/// parser splits on `\n` and would otherwise carry a stray `\r` into the
/// code — but it means the mask preserves the region as it was *after* line
/// ending normalization, not as it arrived.
struct MarkdownCodeMask {
    /// The text with every code region replaced by `placeholder`.
    let masked: String
    /// The original code regions, in the order their placeholders appear.
    let regions: [String]
    let placeholder: Character

    /// Masks fenced code blocks (a line whose first non-space run is three
    /// backticks, through its closing fence or the end of the text) and inline
    /// code spans (a backtick run closed by a run of the same length, on the
    /// same line or a later one, but never across a blank line).
    static func masking(_ text: String) -> MarkdownCodeMask {
        // No backtick means no code region: the common case pays one scan
        // and no allocation.
        guard text.contains("`") else {
            return MarkdownCodeMask(masked: text, regions: [], placeholder: "\u{E000}")
        }
        let placeholder = unusedPlaceholder(in: text)
        var regions: [String] = []
        var masked = ""
        masked.reserveCapacity(text.count)

        var index = text.startIndex
        var fenceStart: String.Index?
        var fenceLength = 0
        // Start of the run of non-fence text not yet handed to the inline
        // scanner. A span may cross a line break, so the scanner runs over a
        // whole plain region rather than one line at a time.
        var plainStart = text.startIndex

        while index < text.endIndex {
            let lineEnd = text[index...].firstIndex(of: "\n") ?? text.endIndex
            let line = text[index..<lineEnd]
            let trimmed = line.drop(while: { $0 == " " || $0 == "\t" })
            let hasNewline = lineEnd < text.endIndex
            let nextLine = hasNewline ? text.index(after: lineEnd) : lineEnd

            if let start = fenceStart {
                // A closing fence is a run of at least as many backticks as
                // opened the block, with nothing but whitespace after it.
                if let close = closingFenceLength(trimmed), close >= fenceLength {
                    regions.append(String(text[start..<lineEnd]))
                    masked.append(placeholder)
                    fenceStart = nil
                    fenceLength = 0
                    if hasNewline { masked.append("\n") }
                    plainStart = nextLine
                }
                // Inside a fence: the line and its newline belong to the region.
            } else if let open = openingFenceLength(trimmed) {
                // Opening fence: the region starts here and runs through its
                // closing fence, or the end of the text.
                maskInlineSpans(in: text[plainStart..<index], into: &masked, regions: &regions, placeholder: placeholder)
                fenceStart = index
                fenceLength = open
                // The plain run is consumed. Leaving `plainStart` behind made
                // the unclosed-fence tail below emit everything before the
                // fence a second time, so a streaming answer that ends inside
                // a fence duplicated its whole prefix on every UI update.
                plainStart = index
            }

            index = nextLine
        }

        if let start = fenceStart {
            // An unclosed fence runs to the end of the text. `plainStart` is
            // already at `start` — the opening fence masked the plain run
            // before it — so there is no prose left to emit here.
            regions.append(String(text[start..<text.endIndex]))
            masked.append(placeholder)
        } else {
            maskInlineSpans(in: text[plainStart..<text.endIndex], into: &masked, regions: &regions, placeholder: placeholder)
        }

        return MarkdownCodeMask(masked: masked, regions: regions, placeholder: placeholder)
    }

    /// The length of the backtick run that opens a fence on this line, or nil
    /// when the line is not a fence opener.
    ///
    /// An info string may follow the run, but it may not contain a backtick —
    /// so a line like ```` ```foo``` ```` is a paragraph, not a fence that
    /// never closes.
    private static func openingFenceLength(_ trimmed: Substring) -> Int? {
        fenceRun(trimmed, closing: false, minimum: 0)
    }

    /// The length of the backtick run that closes a fence on this line, or nil
    /// when the line is not a fence closer.
    private static func closingFenceLength(_ trimmed: Substring) -> Int? {
        fenceRun(trimmed, closing: true, minimum: 3)
    }

    /// The length of the backtick run on a fence line, or nil when the line is
    /// not a fence.
    ///
    /// A closing fence is a run of at least `minimum` backticks with nothing
    /// but whitespace after it. An opening fence is a run of at least three
    /// backticks whose info string contains no backtick. Shared with
    /// `parseMarkdownBlocks` so the mask and the block parser agree on where a
    /// fence starts and ends.
    static func fenceRun(_ trimmed: Substring, closing: Bool, minimum: Int) -> Int? {
        // The hasPrefix is the common-case test: most lines are not fences,
        // and it costs three characters rather than a scan of the line.
        guard trimmed.hasPrefix("```") else { return nil }
        let run = trimmed.prefix(while: { $0 == "`" })
        let rest = trimmed.dropFirst(run.count)
        if closing {
            guard run.count >= minimum else { return nil }
            guard rest.allSatisfy({ $0 == " " || $0 == "\t" }) else { return nil }
        } else {
            guard !rest.contains("`") else { return nil }
        }
        return run.count
    }

    /// Replaces the inline code spans in a plain (non-fence) region with
    /// placeholders.
    ///
    /// A backtick run is closed by a run of the same length; the closer may
    /// sit on a later line, but not past a blank line. A run with no such
    /// closer is literal text, not code.
    private static func maskInlineSpans(
        in text: Substring,
        into masked: inout String,
        regions: inout [String],
        placeholder: Character
    ) {
        guard text.contains("`") else {
            masked.append(contentsOf: text)
            return
        }
        // Every backtick run in the region, indexed by length, so a closer
        // lookup is a binary search rather than a rescan. Rescanning the rest
        // of the region for each unclosed run made a long table of runs
        // quadratic.
        var runsByLength: [Int: [String.Index]] = [:]
        var scan = text.startIndex
        while scan < text.endIndex {
            guard text[scan] == "`" else {
                scan = text.index(after: scan)
                continue
            }
            var end = scan
            while end < text.endIndex, text[end] == "`" { end = text.index(after: end) }
            runsByLength[text.distance(from: scan, to: end), default: []].append(scan)
            scan = end
        }

        var cursor = text.startIndex
        // The end of the line `cursor` sits on, found once and reused until
        // the cursor moves past it: a line with several spans must not rescan
        // to its newline for each one.
        var lineEnd = text.firstIndex(of: "\n") ?? text.endIndex
        // The end of the region a span opened on the current line may reach:
        // the start of the first blank line after it. The limit only moves
        // forward as the cursor advances, so it is reused until the cursor
        // passes it. `nil` means "not computed yet".
        var spanLimitCache: String.Index?
        while cursor < text.endIndex {
            while cursor >= lineEnd, lineEnd < text.endIndex {
                lineEnd = text[lineEnd...].dropFirst().firstIndex(of: "\n") ?? text.endIndex
            }
            guard text[cursor] == "`" else {
                // Copy the run of ordinary text in one append.
                let next = text[cursor...].firstIndex(of: "`") ?? text.endIndex
                masked.append(contentsOf: text[cursor..<next])
                cursor = next
                continue
            }
            var runEnd = cursor
            while runEnd < text.endIndex, text[runEnd] == "`" {
                runEnd = text.index(after: runEnd)
            }
            let runLength = text.distance(from: cursor, to: runEnd)
            // Look for the closer on this line first: a span that closes where
            // it opens is the common case and must not pay for the wider scan.
            var closeEnd = closingBacktickRun(
                in: text, from: runEnd, length: runLength, limit: lineEnd, runsByLength: runsByLength
            )
            if closeEnd == nil, lineEnd < text.endIndex {
                // The closer may sit on a later line, but not past a blank
                // line. The lookup starts at `runEnd`, not at the line end: a
                // multi-line span leaves the cursor past `lineEnd`, and
                // starting there would find the opening run again.
                let limit: String.Index
                if let cached = spanLimitCache, cached > lineEnd {
                    limit = cached
                } else {
                    limit = spanLimit(in: text, from: lineEnd)
                    spanLimitCache = limit
                }
                closeEnd = closingBacktickRun(
                    in: text, from: runEnd, length: runLength, limit: limit, runsByLength: runsByLength
                )
            }
            if let closeEnd {
                regions.append(String(text[cursor..<closeEnd]))
                masked.append(placeholder)
                cursor = closeEnd
            } else {
                masked.append(contentsOf: text[cursor..<runEnd])
                cursor = runEnd
            }
        }
    }

    /// The end of the region a code span opened before `lineEnd` may reach:
    /// the end of the text, or the start of the first blank line after it.
    private static func spanLimit(in text: Substring, from lineEnd: String.Index) -> String.Index {
        var index = text.index(after: lineEnd)
        while index < text.endIndex {
            let end = text[index...].firstIndex(of: "\n") ?? text.endIndex
            if text[index..<end].allSatisfy({ $0 == " " || $0 == "\t" }) { return index }
            guard end < text.endIndex else { return text.endIndex }
            index = text.index(after: end)
        }
        return text.endIndex
    }

    /// The end of the backtick run that closes a span opened by a run of
    /// `length` backticks, or nil when no such run occurs before `limit`.
    ///
    /// `runsByLength` holds the start of every backtick run in the region,
    /// keyed by run length and in order, so the lookup is a binary search
    /// rather than a rescan of the region.
    private static func closingBacktickRun(
        in text: Substring,
        from start: String.Index,
        length: Int,
        limit: String.Index,
        runsByLength: [Int: [String.Index]]
    ) -> String.Index? {
        guard let starts = runsByLength[length] else { return nil }
        // First run of this length that starts at or after `start`.
        var low = 0
        var high = starts.count
        while low < high {
            let mid = low + (high - low) / 2
            if starts[mid] < start { low = mid + 1 } else { high = mid }
        }
        guard low < starts.count else { return nil }
        var runEnd = starts[low]
        while runEnd < text.endIndex, text[runEnd] == "`" { runEnd = text.index(after: runEnd) }
        return runEnd <= limit ? runEnd : nil
    }

    /// A private-use character the text does not already contain, so a
    /// placeholder cannot be confused with content.
    private static func unusedPlaceholder(in text: String) -> Character {
        for value in 0xE000...0xF8FF {
            guard let scalar = UnicodeScalar(UInt32(value)) else { continue }
            let candidate = Character(scalar)
            if !text.contains(candidate) { return candidate }
        }
        return "\u{E000}"
    }

    /// Puts the code regions back, in the order their placeholders appear.
    ///
    /// The substitution is positional: the nth placeholder takes the nth
    /// region. That holds only because every pass either leaves a placeholder
    /// in a capture group or does not touch it — a pass that dropped or
    /// duplicated one would shift the rest, and the leftover placeholders
    /// would surface as literal U+E000. A pass added to the normalizer has to
    /// preserve placeholders one-for-one.
    func restoring(_ text: String) -> String {
        guard !regions.isEmpty else { return text }
        var result = ""
        result.reserveCapacity(text.count)
        var next = 0
        for character in text {
            if character == placeholder, next < regions.count {
                result.append(regions[next])
                next += 1
            } else {
                result.append(character)
            }
        }
        return result
    }
}

/// Normalizes model-emitted markdown for block parsing.
///
/// `repairs` controls the "repair" passes that fix malformed formatting
/// (a heading glued to a sentence, a bullet stuck to preceding text, and so
/// on). They are six more whole-text regex scans, and while a turn streams the
/// growing answer is re-normalized on every UI update: at 40 KB one parse
/// measured ~25 ms, of which the repairs are the bulk. A streaming render
/// passes `false` and still honours headings, lists, code fences, and tables
/// that are already well formed; the settled message is parsed once with
/// `true`, so the final rendering is identical.
public func normalizeMarkdownText(_ raw: String, repairs: Bool = true) -> String {
    normalizeMarkdownText(raw, repairs: repairs, triggerGuards: true)
}

/// `triggerGuards` exists for the guard-equivalence tests: `false` runs every
/// regex pass unconditionally, so a test can assert that skipping a pass on a
/// missing trigger character cannot change the output. Production only ever
/// takes the guarded path.
func normalizeMarkdownText(_ raw: String, repairs: Bool, triggerGuards: Bool) -> String {
    let runAll = !triggerGuards
    var text = raw
    // Line endings are folded before the mask, so a `\r` inside a code span or
    // fence is rewritten along with the rest of the text. Deliberate: the
    // block parser splits on `\n` and would otherwise keep a stray `\r` in the
    // code. It is the one place code is not byte-for-byte verbatim.
    text = text.replacingOccurrences(of: "\r\n", with: "\n")
    text = text.replacingOccurrences(of: "\r", with: "\n")
    // Code is not markdown. Mask fenced blocks and inline spans before any
    // pass runs and restore them at the end, so a `#` inside a code span is
    // never read as a heading and `||` inside code is never collapsed as a
    // doubled table pipe.
    //
    // The mask goes on before the literal `\n` unescape below: a code span
    // that quotes an escape sequence (`` `**bold**\n\n6. **...**` ``) must
    // keep the two characters, not gain a line break that splits the span.
    let codeMask = MarkdownCodeMask.masking(text)
    text = codeMask.masked
    text = text.replacingOccurrences(of: "\\n", with: "\n")

    // Every repair below is a whole-text regex pass, and a streaming turn
    // re-normalizes the growing answer on every UI update, so a long answer
    // used to pay for ~24 full scans per frame (measured ~29 ms per 40 KB).
    // Each pass is skipped when its trigger character cannot occur, which is
    // behavior-preserving — the pattern cannot match without it — and drops
    // typical model output to a handful of scans.
    let mightContainHTML = runAll || text.contains("<")
    if mightContainHTML {
        // 1. Convert HTML Line breaks & Paragraphs to newlines
        if let regexBr = MarkdownRegexCache.br {
            text = regexBr.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "\n")
        }
        if let regexP = MarkdownRegexCache.p {
            text = regexP.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "\n\n")
        }
        if let regexDiv = MarkdownRegexCache.div {
            text = regexDiv.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "\n\n")
        }

        // 2. Convert HTML formatting tags to Markdown
        if let regexB = MarkdownRegexCache.b {
            text = regexB.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "**$1**")
        }
        if let regexI = MarkdownRegexCache.i {
            text = regexI.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "*$1*")
        }
        if let regexCode = MarkdownRegexCache.code {
            text = regexCode.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "`$1`")
        }

        // 3. Convert HTML Lists
        if let regexLi = MarkdownRegexCache.li {
            text = regexLi.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "\n- $1\n")
        }
        if let regexUl = MarkdownRegexCache.ul {
            text = regexUl.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "\n")
        }

        // 4. Strip span and convert sup/sub tags
        if let regexSpan = MarkdownRegexCache.span {
            text = regexSpan.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "$1")
        }
        if let regexSup = MarkdownRegexCache.sup {
            text = regexSup.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "^($1)")
        }
        if let regexSub = MarkdownRegexCache.sub {
            text = regexSub.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "_($1)")
        }
        if let regexStrayHtml = MarkdownRegexCache.strayHtml {
            text = regexStrayHtml.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "")
        }
    }

    // 5. Clean double pipes || -> |
    while text.contains("||") {
        text = text.replacingOccurrences(of: "||", with: "|")
    }

    if repairs {
        // 6. Fix heading embedded in paragraph or missing space: "text. #### 1. Heading" -> "text.\n\n#### 1. Heading"
        if (runAll || text.contains("#")), let regexStuckHeading = MarkdownRegexCache.stuckHeading {
            text = regexStuckHeading.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "$1\n\n$2")
        }

        // 7. Fix heading title glued to paragraph text
        if (runAll || text.contains("#")), let regexHeadingGlue = MarkdownRegexCache.headingGlue {
            text = regexHeadingGlue.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "$1$2\n\n$3")
        }

        // 8. Fix inline list glued inside paragraph: "formats: - Total 16 bits" -> "formats:\n\n- Total 16 bits"
        if runAll || text.contains("-") || text.contains("•") || text.contains("*"),
           let regexInlineList = MarkdownRegexCache.inlineList {
            text = regexInlineList.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "$1\n\n- $2")
        }

        // 9. Fix inline numbered list glued inside paragraph: "computing. 1. Technical" -> "computing.\n\n1. Technical"
        if (runAll || text.contains(".")), let regexInlineNumList = MarkdownRegexCache.inlineNumList {
            text = regexInlineNumList.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "$1\n\n$2")
        }

        // 10. Fix sentence glued to next sentence without space: "quantization.This" -> "quantization. This"
        if (runAll || text.contains(".")), let regexSentenceGlue = MarkdownRegexCache.sentenceGlue {
            text = regexSentenceGlue.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "$1. $2")
        }

        // 11. Fix title stuck before table header on same line
        if (runAll || text.contains("|")), let regexTitleTable = MarkdownRegexCache.titleTable {
            text = regexTitleTable.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "\n\n### $1\n| $2")
        }

        // 12. Fix unclosed table separator line (missing trailing pipe)
        if (runAll || text.contains("|")), let regexFixSepPipes = MarkdownRegexCache.fixSepPipes {
            text = regexFixSepPipes.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "\n$1|")
        }

        // 13. Fix multiple table separator lines
        if (runAll || text.contains("|")), let regexMultiSep = MarkdownRegexCache.multiSep {
            text = regexMultiSep.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "$1")
        }

        // 14. Fix table section headers like "-- Section Name -- |"
        if runAll || text.contains("|") || text.contains("--"), let regexSectionHeader = MarkdownRegexCache.sectionHeader {
            text = regexSectionHeader.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "\n\n#### $1\n")
        }

        // 15. Fix concatenated horizontal rules + headers: "---##" -> "\n\n---\n\n## "
        if (runAll || text.contains("---")), let regexHrHeader = MarkdownRegexCache.hrHeader {
            text = regexHrHeader.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "\n\n---\n\n$1")
        }

        // 16. Fix bullet points stuck to preceding text: "text• Bullet" -> "text\n• Bullet"
        if (runAll || text.contains("•")), let regexStuckBullet = MarkdownRegexCache.stuckBullet {
            text = regexStuckBullet.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "$1\n$2")
        }
    }

    // 17. Collapse 3+ newlines to 2
    if (runAll || text.contains("\n\n\n")), let regexMultiNl = MarkdownRegexCache.multiNl {
        text = regexMultiNl.stringByReplacingMatches(in: text, options: [], range: NSRange(location: 0, length: text.utf16.count), withTemplate: "\n\n")
    }

    return codeMask.restoring(text)
}

// MARK: - Table Line Parser

private func parseMarkdownTable(lines: [String], startIndex: Int) -> (table: MarkdownTableData, nextIndex: Int)? {
    guard startIndex + 1 < lines.count else { return nil }
    let headerLine = lines[startIndex].trimmingCharacters(in: .whitespaces)
    let separatorLine = lines[startIndex + 1].trimmingCharacters(in: .whitespaces)

    guard headerLine.contains("|") else { return nil }

    let separatorChars = CharacterSet(charactersIn: "|- :—–â")
    guard separatorLine.contains("|") && separatorLine.contains("-") && separatorLine.unicodeScalars.allSatisfy({ separatorChars.contains($0) }) else {
        return nil
    }

    func splitCells(_ line: String) -> [String] {
        var trimmed = line.trimmingCharacters(in: .whitespaces)
        if trimmed.hasPrefix("|") { trimmed.removeFirst() }
        if trimmed.hasSuffix("|") { trimmed.removeLast() }
        return trimmed.components(separatedBy: "|").map { $0.trimmingCharacters(in: .whitespaces) }
    }

    let headers = splitCells(headerLine)
    guard headers.count >= 2 else { return nil }
    let separatorCells = splitCells(separatorLine)

    var alignments: [TextAlignmentType] = []
    for colIdx in 0..<headers.count {
        if colIdx < separatorCells.count {
            let cell = separatorCells[colIdx]
            let hasLeadingColon = cell.hasPrefix(":")
            let hasTrailingColon = cell.hasSuffix(":")
            if hasLeadingColon && hasTrailingColon {
                alignments.append(.center)
            } else if hasTrailingColon {
                alignments.append(.trailing)
            } else {
                alignments.append(.leading)
            }
        } else {
            alignments.append(.leading)
        }
    }

    var rows: [[String]] = []
    var curIdx = startIndex + 2
    while curIdx < lines.count {
        let line = lines[curIdx].trimmingCharacters(in: .whitespaces)
        if line.isEmpty || !line.contains("|") {
            break
        }
        var cells = splitCells(line)
        if cells.count < headers.count {
            cells.append(contentsOf: Array(repeating: "", count: headers.count - cells.count))
        } else if cells.count > headers.count {
            cells = Array(cells.prefix(headers.count))
        }
        rows.append(cells)
        curIdx += 1
    }

    return (MarkdownTableData(
        headers: headers.map { EmojiShortcodeResolver.resolve($0) },
        alignments: alignments,
        rows: rows.map { $0.map { EmojiShortcodeResolver.resolve($0) } }
    ), curIdx)
}

// MARK: - Full Markdown Block Parsing Engine

// MARK: - Emoji Shortcode Resolution

/// Resolves GitHub-style emoji shortcodes (`:tada:`) to native Unicode emoji (🎉).
/// Native emoji in message text already render via Text; this covers the shortcode
/// form that models frequently emit. Never applied inside code blocks.
public enum EmojiShortcodeResolver {
    /// Precomputed regex matching `:x:` / `:word:` / `:word_word2:` / `:+1:` style tokens.
    private static let shortcodeRegex = try? NSRegularExpression(
        pattern: ":[a-zA-Z0-9_+\\-]{1,40}:",
        options: []
    )

    /// Common shortcodes models actually emit. Kept deliberately focused; unknown
    /// shortcodes are left as literal text rather than guessed.
    private static let map: [String: String] = [
        ":+1:": "👍", ":-1:": "👎", ":100:": "💯", ":tada:": "🎉",
        ":rocket:": "🚀", ":fire:": "🔥", ":sparkles:": "✨", ":star:": "⭐",
        ":star2:": "🌟", ":warning:": "⚠️", ":bulb:": "💡", ":zap:": "⚡",
        ":bug:": "🐛", ":wrench:": "🔧", ":hammer:": "🔨", ":gear:": "⚙️",
        ":mag:": "🔍", ":mag_right:": "🔎", ":eyes:": "👀", ":lock:": "🔒",
        ":unlock:": "🔓", ":key:": "🔑", ":shield:": "🛡️", ":link:": "🔗",
        ":package:": "📦", ":books:": "📚", ":book:": "📖", ":memo:": "📝",
        ":pencil:": "✏️", ":pencil2:": "✏️", ":page_facing_up:": "📄",
        ":clipboard:": "📋", ":pushpin:": "📌", ":paperclip:": "📎",
        ":calendar:": "📅", ":clock:": "🕐", ":hourglass:": "⏳",
        ":dart:": "🎯", ":goal_net:": "🥅", ":trophy:": "🏆", ":medal:": "🏅",
        ":checkered_flag:": "🏁", ":white_check_mark:": "✅", ":check:": "☑️",
        ":x:": "❌", ":no_entry:": "⛔", ":prohibited:": "🚫", ":stop_sign:": "🛑",
        ":heavy_plus_sign:": "➕", ":heavy_minus_sign:": "➖",
        ":heavy_division_sign:": "➗", ":heavy_multiplication_x:": "✖️",
        ":question:": "❓", ":exclamation:": "❗", ":grey_question:": "❔",
        ":information_source:": "ℹ️", ":soon:": "🔜", ":ok:": "🆗",
        ":new:": "🆕", ":up:": "🆙", ":top:": "🔝", ":cool:": "🆒",
        ":arrow_up:": "⬆️", ":arrow_down:": "⬇️", ":arrow_left:": "⬅️",
        ":arrow_right:": "➡️", ":arrows_counterclockwise:": "🔄",
        ":repeat:": "🔁", ":recycle:": "♻️", ":fast_forward:": "⏩",
        ":rewind:": "⏪", ":play_or_pause_button:": "⏯️",
        ":phone:": "📱", ":computer:": "💻", ":desktop_computer:": "🖥️",
        ":keyboard:": "⌨️", ":floppy_disk:": "💾", ":cd:": "💿",
        ":envelope:": "✉️", ":inbox_tray:": "📥", ":outbox_tray:": "📤",
        ":thought_balloon:": "💭", ":speech_balloon:": "💬", ":smile:": "😄",
        ":grin:": "😁", ":joy:": "😂", ":wink:": "😉", ":thinking:": "🤔",
        ":sunglasses:": "😎", ":slightly_smiling_face:": "🙂",
        ":neutral_face:": "😐", ":confused:": "😕", ":cry:": "😢",
        ":scream:": "😱", ":heart:": "❤️", ":blue_heart:": "💙",
        ":green_heart:": "💚", ":purple_heart:": "💜", ":yellow_heart:": "💛",
        ":broken_heart:": "💔", ":seedling:": "🌱", ":herb:": "🌿",
        ":tree:": "🌳", ":cactus:": "🌵", ":sun:": "☀️", ":moon:": "🌙",
        ":rainbow:": "🌈", ":snowflake:": "❄️", ":umbrella:": "☔",
        ":coffee:": "☕", ":tea:": "🍵", ":pizza:": "🍕", ":cake:": "🍰",
        ":beer:": "🍺", ":beers:": "🍻", ":clap:": "👏", ":wave:": "👋",
        ":pray:": "🙏", ":muscle:": "💪", ":point_up:": "☝️",
        ":point_right:": "👉", ":point_left:": "👈", ":point_down:": "👇",
        ":raised_hands:": "🙌", ":handshake:": "🤝", ":ok_hand:": "👌",
        ":v:": "✌️", ":crossed_fingers:": "🤞", ":brain:": "🧠",
        ":robot:": "🤖", ":ghost:": "👻", ":skull:": "💀", ":alien:": "👽",
        ":crown:": "👑", ":gem:": "💎", ":moneybag:": "💰", ":chart_with_upwards_trend:": "📈",
        ":chart_with_downwards_trend:": "📉", ":bar_chart:": "📊",
        ":clipboard_copy:": "📋", ":test_tube:": "🧪", ":microscope:": "🔬",
        ":telescope:": "🔭", ":satellite:": "📡", ":battery:": "🔋",
        ":plug:": "🔌", ":bell:": "🔔", ":mega:": "📣", ":loudspeaker:": "📢",
        ":mute:": "🔇", ":speaker:": "🔊", ":musical_note:": "🎵",
        ":art:": "🎨", ":clapper:": "🎬", ":camera:": "📷", ":video_camera:": "📹",
        ":film_strip:": "🎞️", ":balloon:": "🎈", ":gift:": "🎁",
        ":cupid:": "💘", ":sparkling_heart:": "💖", ":snowman:": "⛄",
        ":zap_face:": "⚡", ":dizzy:": "💫", ":boom:": "💥", ":collision:": "💥",
        ":anger:": "💢", ":bomb:": "💣", ":poop:": "💩", ":hankey:": "💩",
        ":sunny:": "☀️", ":tornado:": "🌪️", ":fog:": "🌫️",
        ":airplane:": "✈️", ":car:": "🚗", ":ship:": "🚢", ":house:": "🏠",
        ":office:": "🏢", ":hospital:": "🏥", ":school:": "🏫",
        ":world_map:": "🗺️", ":globe_with_meridians:": "🌐", ":earth_americas:": "🌎",
        ":earth_asia:": "🌏", ":earth_africa:": "🌍", ":compass:": "🧭",
        ":apple:": "🍎", ":green_apple:": "🍏", ":lemon:": "🍋", ":banana:": "🍌",
        ":watermelon:": "🍉", ":grapes:": "🍇", ":strawberry:": "🍓",
        ":peach:": "🍑", ":cherry_blossom:": "🌸", ":rose:": "🌹",
        ":hibiscus:": "🌺", ":sunflower:": "🌻", ":tulip:": "🌷",
        ":four_leaf_clover:": "🍀", ":maple_leaf:": "🍁", ":leaves:": "🍃"
    ]

    /// Replaces `:shortcode:` tokens with their emoji equivalents. Text inside
    /// backticks is left untouched so inline code is never mangled.
    public static func resolve(_ text: String) -> String {
        guard text.contains(":") else { return text }

        // Split on inline code spans so shortcodes inside `...` are preserved.
        let segments = splitPreservingInlineCode(text)
        guard segments.count > 1 || !segments[0].isCode else {
            return replaceOutside(text)
        }
        var result = ""
        for segment in segments {
            result += segment.isCode ? segment.text : replaceOutside(segment.text)
        }
        return result
    }

    private static func replaceOutside(_ text: String) -> String {
        guard let regex = shortcodeRegex else { return text }
        let ns = text as NSString
        let matches = regex.matches(in: text, options: [], range: NSRange(location: 0, length: ns.length))
        guard !matches.isEmpty else { return text }
        var rebuilt = ""
        var lastEnd = 0
        for match in matches {
            if match.range.location > lastEnd {
                rebuilt += ns.substring(with: NSRange(location: lastEnd, length: match.range.location - lastEnd))
            }
            let raw = ns.substring(with: match.range).lowercased()
            rebuilt += map[raw] ?? ns.substring(with: match.range)
            lastEnd = match.range.location + match.range.length
        }
        if lastEnd < ns.length {
            rebuilt += ns.substring(from: lastEnd)
        }
        return rebuilt
    }

    private struct CodeSegment {
        let text: String
        let isCode: Bool
    }

    private static func splitPreservingInlineCode(_ text: String) -> [CodeSegment] {
        var segments: [CodeSegment] = []
        var current = ""
        var inCode = false
        var i = text.startIndex
        while i < text.endIndex {
            let ch = text[i]
            if ch == "`" {
                if !current.isEmpty { segments.append(CodeSegment(text: current, isCode: inCode)); current = "" }
                inCode.toggle()
                current.append(ch)
            } else {
                current.append(ch)
            }
            i = text.index(after: i)
        }
        if !current.isEmpty { segments.append(CodeSegment(text: current, isCode: inCode)) }
        return segments
    }
}

/// Parses an `N. text` numbered-list line. Equivalent to the
/// `^\d+\.\s+` regular expression it replaced, without compiling a
/// pattern for every line of the message.
private func numberedListItem(_ line: String) -> (number: Int?, text: String)? {
    var index = line.startIndex
    while index < line.endIndex, line[index].isASCII, line[index].isNumber {
        index = line.index(after: index)
    }
    guard index > line.startIndex, index < line.endIndex, line[index] == "." else { return nil }
    var rest = line.index(after: index)
    guard rest < line.endIndex, line[rest].isWhitespace else { return nil }
    while rest < line.endIndex, line[rest].isWhitespace {
        rest = line.index(after: rest)
    }
    return (
        number: Int(line[line.startIndex..<index]),
        text: String(line[rest...]).trimmingCharacters(in: .whitespaces)
    )
}

public func parseMarkdownBlocks(_ raw: String, repairs: Bool = true) -> [MarkdownBlock] {
    let normalized = normalizeMarkdownText(raw, repairs: repairs)
    var blocks: [MarkdownBlock] = []
    let lines = normalized.components(separatedBy: "\n")

    var inCodeBlock = false
    var codeLang = ""
    var codeLines: [String] = []
    // The backtick run length that opened the current fence. A closer is a
    // run of at least this many backticks, so a three-backtick line inside a
    // four-backtick fence is content, not the end of the block.
    var codeFenceLength = 0

    var paragraphLines: [String] = []

    func flushParagraph() {
        if !paragraphLines.isEmpty {
            let combined = EmojiShortcodeResolver.resolve(paragraphLines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines))
            if !combined.isEmpty {
                blocks.append(.paragraph(text: combined))
            }
            paragraphLines.removeAll()
        }
    }

    var i = 0
    while i < lines.count {
        let line = lines[i]
        let trimmed = line.trimmingCharacters(in: .whitespaces)

        // 1. Code Block Fence
        if let fence = MarkdownCodeMask.fenceRun(trimmed[...], closing: inCodeBlock, minimum: codeFenceLength) {
            if inCodeBlock {
                blocks.append(.codeBlock(language: codeLang, code: codeLines.joined(separator: "\n")))
                inCodeBlock = false
                codeLang = ""
                codeLines.removeAll()
                codeFenceLength = 0
            } else {
                flushParagraph()
                inCodeBlock = true
                codeFenceLength = fence
                codeLang = String(trimmed.dropFirst(fence)).trimmingCharacters(in: .whitespacesAndNewlines)
                codeLines.removeAll()
            }
            i += 1
            continue
        }

        if inCodeBlock {
            codeLines.append(line)
            i += 1
            continue
        }

        // 2. Table detection
        if !inCodeBlock && trimmed.contains("|") {
            if let tableResult = parseMarkdownTable(lines: lines, startIndex: i) {
                flushParagraph()
                blocks.append(.table(tableResult.table))
                i = tableResult.nextIndex
                continue
            }
        }

        // 3. Headings (#, ##, ###, etc.)
        if trimmed.hasPrefix("#") {
            flushParagraph()
            let hashCount = trimmed.prefix(while: { $0 == "#" }).count
            let headerText = EmojiShortcodeResolver.resolve(String(trimmed.dropFirst(hashCount)).trimmingCharacters(in: .whitespaces))
            blocks.append(.heading(level: hashCount, text: headerText))
            i += 1
            continue
        }

        // 4. Blockquotes
        if trimmed.hasPrefix("> ") || trimmed == ">" {
            flushParagraph()
            var quoteLines: [String] = []
            while i < lines.count {
                let qLine = lines[i].trimmingCharacters(in: .whitespaces)
                if qLine.hasPrefix("> ") {
                    quoteLines.append(String(qLine.dropFirst(2)))
                    i += 1
                } else if qLine == ">" {
                    quoteLines.append("")
                    i += 1
                } else {
                    break
                }
            }
            blocks.append(.blockquote(text: EmojiShortcodeResolver.resolve(quoteLines.joined(separator: "\n"))))
            continue
        }

        // 5. Horizontal Rule
        if trimmed == "---" || trimmed == "***" || trimmed == "___" {
            flushParagraph()
            blocks.append(.horizontalRule)
            i += 1
            continue
        }

        // 6. Bullet list item
        if trimmed.hasPrefix("- ") || trimmed.hasPrefix("* ") || trimmed.hasPrefix("+ ") || trimmed.hasPrefix("• ") {
            flushParagraph()
            let itemText: String
            if trimmed.hasPrefix("• ") {
                itemText = EmojiShortcodeResolver.resolve(String(trimmed.dropFirst(2)).trimmingCharacters(in: .whitespaces))
            } else {
                itemText = EmojiShortcodeResolver.resolve(String(trimmed.dropFirst(2)).trimmingCharacters(in: .whitespaces))
            }
            blocks.append(.listItem(number: nil, text: itemText))
            i += 1
            continue
        }

        // 7. Numbered list item. Parsed by hand: a regular expression compiled
        // per line dominated this parser's cost on long messages, which mattered
        // once a streamed answer could run to tens of thousands of tokens.
        if let numbered = numberedListItem(trimmed) {
            flushParagraph()
            blocks.append(.listItem(
                number: numbered.number,
                text: EmojiShortcodeResolver.resolve(numbered.text)
            ))
            i += 1
            continue
        }

        // 8. Empty line
        if trimmed.isEmpty {
            flushParagraph()
            i += 1
            continue
        }

        paragraphLines.append(line)
        i += 1
    }

    if inCodeBlock {
        blocks.append(.codeBlock(language: codeLang, code: codeLines.joined(separator: "\n")))
    } else {
        flushParagraph()
    }

    return blocks
}

// MARK: - Tool Calls Visual Cards (Agent Mode)
struct ToolCallListView: View {
    let toolCalls: [ToolCallRecord]

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(toolCalls) { call in
                ToolCallCardView(call: call)
            }
        }
        .padding(.vertical, 2)
    }
}

struct ToolCallCardView: View {
    let call: ToolCallRecord
    @State private var isExpanded: Bool = false
    @State private var isCopied: Bool = false

    private var iconName: String {
        switch call.name {
        case "shell_run": return "terminal.fill"
        case "file_read": return "doc.text.fill"
        case "file_write": return "doc.badge.plus"
        case "file_edit": return "square.and.pencil"
        case "find_files": return "folder.badge.gearshape"
        case "grep_search": return "magnifyingglass"
        case "web_search": return "globe"
        case "web_fetch": return "arrow.down.doc.fill"
        case "codebase_search": return "sparkle.magnifyingglass"
        case "spawn_subagent": return "person.2.badge.gearshape"
        case "get_subagent_status": return "clock.arrow.2.circlepath"
        case "send_subagent_message": return "bubble.left.and.bubble.right.fill"
        case "list_subagents": return "list.bullet.rectangle"
        case "git_status": return "point.topleft.down.curvedto.point.bottomright.up"
        case "git_diff": return "plus.forwardslash.minus"
        case "git_commit": return "arrow.triangle.branch"
        case "find_symbol_definition": return "character.textbox"
        case "find_references": return "arrow.triangle.swap"
        case "lint_diagnostics": return "stethoscope"
        case "skill_load": return "book.closed.fill"
        case "subq_decide": return "arrow.triangle.branch"
        case "view_image": return "photo"
        case "ask_user": return "questionmark.bubble.fill"
        case "complete": return "checkmark.seal.fill"
        default: return "wrench.and.screwdriver.fill"
        }
    }

    private var primarySummary: String {
        switch call.name {
        case "shell_run":
            return call.arguments["command"] ?? call.rawArguments
        case "file_read", "file_write", "file_edit", "lint_diagnostics", "view_image":
            if let path = call.arguments["path"] {
                return (path as NSString).lastPathComponent
            }
            return call.rawArguments
        case "find_files":
            return call.arguments["pattern"] ?? call.rawArguments
        case "grep_search":
            return "\"\(call.arguments["query"] ?? "")\""
        case "web_search":
            return "\"\(call.arguments["query"] ?? "")\""
        case "web_fetch":
            if let url = call.arguments["url"] {
                return (URL(string: url)?.host ?? url)
            }
            return call.rawArguments
        case "codebase_search":
            return "\"\(call.arguments["query"] ?? "")\""
        case "skill_load":
            if let name = call.arguments["name"] {
                let file = call.arguments["file"].map { " · \($0)" } ?? ""
                return name + file
            }
            return "Installed skills"
        case "subq_decide":
            let names = SubQDecideTool.questionNames(from: call.arguments["questions"])
            guard let first = names.first else { return "Decision" }
            return names.count == 1 ? first : "\(first) +\(names.count - 1)"
        case "ask_user":
            return AskUserTool.cardSummary(for: call) ?? call.rawArguments
        case "spawn_subagent":
            let role = call.arguments["role"] ?? "Subagent"
            let task = call.arguments["task_description"] ?? ""
            return "\(role): \(task.prefix(35))\(task.count > 35 ? "..." : "")"
        case "get_subagent_status", "send_subagent_message":
            return call.arguments["subagent_id"]?.prefix(8).description ?? call.rawArguments
        case "list_subagents":
            return "Filter: \(call.arguments["status_filter"] ?? "all")"
        case "git_status":
            return call.arguments["path"] ?? "working tree"
        case "git_diff":
            if let path = call.arguments["path"] {
                return (path as NSString).lastPathComponent
            }
            return (call.arguments["staged"] == "true") ? "staged changes" : "working tree"
        case "git_commit":
            let msg = call.arguments["message"] ?? "Commit"
            return "\"\(msg.prefix(30))\(msg.count > 30 ? "..." : "")\""
        case "find_symbol_definition", "find_references":
            return "\"\(call.arguments["symbol_name"] ?? call.rawArguments)\""
        case "complete":
            return call.arguments["summary"] ?? "Completed"
        default:
            return call.rawArguments
        }
    }

    private var hasSyntaxDiagnostics: Bool {
        guard let out = call.output else { return false }
        return out.contains("syntax_errors_detected") || out.contains("written_with_syntax_errors") || (call.name == "lint_diagnostics" && out.contains("\"has_errors\": true"))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Button(action: {
                withAnimation(.easeInOut(duration: 0.15)) {
                    isExpanded.toggle()
                }
            }) {
                HStack(spacing: 8) {
                    // Tool Icon
                    Image(systemName: iconName)
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundColor(statusColor)

                    // Tool Name Badge
                    Text(call.name)
                        .font(.system(size: 11.5, weight: .bold, design: .monospaced))
                        .foregroundColor(.primary)

                    // Primary Argument / Target
                    Text(primarySummary)
                        .font(.system(size: 11.5, weight: .regular, design: .monospaced))
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)

                    Spacer()

                    // Status Indicator
                    switch call.status {
                    case .running:
                        HStack(spacing: 4) {
                            ProgressView()
                                .controlSize(.mini)
                            Text("Running")
                                .font(.system(size: 10.5, weight: .medium))
                                .foregroundColor(.indigo)
                        }
                    case .success:
                        if hasSyntaxDiagnostics {
                            HStack(spacing: 4) {
                                Image(systemName: "exclamationmark.triangle.fill")
                                    .font(.system(size: 11))
                                    .foregroundColor(.yellow)
                                Text("Needs Healing")
                                    .font(.system(size: 10, weight: .bold))
                                    .foregroundColor(.yellow)
                            }
                        } else {
                            HStack(spacing: 4) {
                                Image(systemName: "checkmark.circle.fill")
                                    .font(.system(size: 11))
                                    .foregroundColor(.green)
                                if let dur = call.executionDurationSeconds {
                                    Text(String(format: "%.2fs", dur))
                                        .font(.system(size: 10, design: .monospaced))
                                        .foregroundColor(.secondary)
                                }
                            }
                        }
                    case .error:
                        HStack(spacing: 4) {
                            Image(systemName: "exclamationmark.triangle.fill")
                                .font(.system(size: 11))
                                .foregroundColor(.red)
                            Text("Failed")
                                .font(.system(size: 10.5, weight: .medium))
                                .foregroundColor(.red)
                        }
                    case .awaitingApproval:
                        HStack(spacing: 4) {
                            Image(systemName: "shield.lefthalf.filled")
                                .font(.system(size: 11))
                                .foregroundColor(.orange)
                            Text("Requires Approval")
                                .font(.system(size: 10.5, weight: .bold))
                                .foregroundColor(.orange)
                        }
                    case .awaitingInput:
                        HStack(spacing: 4) {
                            Image(systemName: "questionmark.bubble.fill")
                                .font(.system(size: 11))
                                .foregroundColor(.orange)
                            Text("Waiting for your answer")
                                .font(.system(size: 10.5, weight: .bold))
                                .foregroundColor(.orange)
                        }
                    case .withheld:
                        HStack(spacing: 4) {
                            Image(systemName: "shield.lefthalf.filled")
                                .font(.system(size: 11))
                                .foregroundColor(.purple)
                            Text("Withheld in Plan Mode")
                                .font(.system(size: 10.5, weight: .medium))
                                .foregroundColor(.purple)
                        }
                    case .rejected:
                        HStack(spacing: 4) {
                            Image(systemName: "xmark.circle")
                                .font(.system(size: 11))
                                .foregroundColor(.secondary)
                            Text("Rejected")
                                .font(.system(size: 10.5, weight: .medium))
                                .foregroundColor(.secondary)
                        }
                    }

                    Image(systemName: isExpanded ? "chevron.down" : "chevron.right")
                        .font(.system(size: 9.5, weight: .semibold))
                        .foregroundColor(.secondary.opacity(0.7))
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(Color(NSColor.controlBackgroundColor).opacity(0.85))
                .cornerRadius(7)
                .overlay(
                    RoundedRectangle(cornerRadius: 7)
                        .stroke(
                            call.status == .running
                                ? Color.indigo.opacity(0.3)
                                : ((call.status == .awaitingApproval || call.status == .awaitingInput)
                                    ? Color.orange.opacity(0.4)
                                    : Color.primary.opacity(0.06)),
                            lineWidth: 1
                        )
                )
            }
            .buttonStyle(.plain)

            // The operator sees what the model saw: a tool that carries a
            // picture (view_image) shows its thumbnails in the transcript,
            // clickable to open the asset, rather than only the file name.
            if let attachments = call.attachments, !attachments.isEmpty {
                TranscriptAttachmentStrip(attachments: attachments)
            }

            // The agent's questions, asked mid-turn: the interactive form while
            // the turn is parked, the recorded answers once sent. The timeline
            // card is the live path; this keeps both card surfaces identical.
            if call.name == AskUserTool.toolName, let exchange = call.userQuestion {
                UserQuestionCardView(call: call, exchange: exchange)
                    .padding(.top, 2)
            }

            if isExpanded {
                VStack(alignment: .leading, spacing: 6) {
                    // Full Arguments
                    if !call.arguments.isEmpty {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Arguments:")
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundColor(.secondary)
                            ForEach(call.arguments.sorted(by: { $0.key < $1.key }), id: \.key) { k, v in
                                HStack(alignment: .top, spacing: 4) {
                                    Text("\(k):")
                                        .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                                        .foregroundColor(.secondary)
                                    Text(v)
                                        .font(.system(size: 10.5, design: .monospaced))
                                        .foregroundColor(.primary)
                                        .textSelection(.enabled)
                                }
                            }
                        }
                        .padding(8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.secondary.opacity(0.04))
                        .cornerRadius(6)
                    }

                    if call.name == "spawn_subagent" {
                        if let runId = SubagentRunLink.runId(from: call) {
                            SubagentInlineRunCard(runId: runId, onOpenInspector: {
                                SubagentManager.shared.selectedSubagentId = runId
                                withAnimation(.easeInOut(duration: 0.2)) {
                                    SubagentManager.shared.isDrawerOpen = true
                                }
                            })
                        } else {
                            Button(action: {
                                withAnimation(.easeInOut(duration: 0.2)) {
                                    SubagentManager.shared.isDrawerOpen = true
                                }
                            }) {
                                HStack(spacing: 5) {
                                    Image(systemName: "square.2.layers.3d")
                                        .font(.system(size: 10, weight: .semibold))
                                    Text("Open the Subagent Inspector")
                                        .font(.system(size: 10.5, weight: .medium))
                                }
                                .padding(.horizontal, 9)
                                .padding(.vertical, 4)
                                .background(Color.purple.opacity(0.12))
                                .foregroundColor(.purple)
                                .cornerRadius(6)
                            }
                            .buttonStyle(.plain)
                        }
                    }

                    // Stdout / Output
                    if let out = call.output, !out.isEmpty {
                        VStack(alignment: .leading, spacing: 3) {
                            HStack {
                                Text("Output:")
                                    .font(.system(size: 10, weight: .semibold))
                                    .foregroundColor(.secondary)
                                Spacer()
                                Button(action: {
                                    NSPasteboard.general.clearContents()
                                    NSPasteboard.general.setString(out, forType: .string)
                                    isCopied = true
                                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
                                        isCopied = false
                                    }
                                }) {
                                    HStack(spacing: 3) {
                                        Image(systemName: isCopied ? "checkmark" : "doc.on.doc")
                                            .font(.system(size: 9))
                                        Text(isCopied ? "Copied" : "Copy")
                                            .font(.system(size: 9))
                                    }
                                    .foregroundColor(.secondary)
                                }
                                .buttonStyle(.plain)
                            }

                            ScrollView(.horizontal, showsIndicators: false) {
                                Text(out)
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundColor(.primary.opacity(0.9))
                                    .lineSpacing(2)
                                    .textSelection(.enabled)
                            }
                            .frame(maxHeight: 200)
                            .padding(8)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(Color.black.opacity(0.2))
                            .cornerRadius(6)
                        }
                    }

                    // Stderr / Error
                    if let err = call.error, !err.isEmpty {
                        VStack(alignment: .leading, spacing: 3) {
                            Text("Error Details:")
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundColor(.red)
                            Text(err)
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundColor(.red.opacity(0.9))
                                .padding(8)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(Color.red.opacity(0.08))
                                .cornerRadius(6)
                                .textSelection(.enabled)
                        }
                    }
                }
                .padding(.leading, 8)
            }
        }
    }

    private var statusColor: Color {
        switch call.status {
        case .running: return .indigo
        case .success: return .green
        case .error: return .red
        case .awaitingApproval: return .orange
        case .awaitingInput: return .orange
        case .rejected: return .secondary
        case .withheld: return .purple
        }
    }
}

