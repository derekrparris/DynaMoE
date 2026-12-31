//
//  SettingsSheetView.swift
//  DynaMoE
//

import SwiftUI
import Combine
import Metal

/// The lowest Max Output Tokens the slider can express.
///
/// It is a UI floor, not a backend one: no local or cloud turn refuses a smaller
/// reply, but a slider whose lower bound is 0 invites a value no turn can use.
/// The on-device backend does have a floor of its own — `AppleFoundationModel`
/// raises a smaller request to 64 (`clampMaximumResponseTokens`) — so a value
/// entered between this floor and 64 is lifted before the framework sees it.
let maxTokenSliderFloor = 32

/// Quick-pick values for Max Output Tokens, bounded by the ceiling of whichever
/// backend the selected model runs on.
///
/// Deduplicated and sorted: the buttons are keyed by value (`ForEach(_:id:
/// \.self)`), so a duplicate — which an appended ceiling equal to a rung would
/// silently introduce — is a SwiftUI runtime crash rather than a cosmetic
/// glitch. The ceiling is appended rather than assumed to be a rung, because a
/// cloud model's ceiling is a fraction of its window (40,000 for a 200k model)
/// and would otherwise snap the control to a neighbour.
///
/// Nothing below the slider's own floor is offered, and a ceiling under that
/// floor is offered as itself. Every backend today clears it (a 1,024-token
/// cloud window allows 205, Apple's on-device model 2,048, local checkpoints
/// 32,768), so this is the guard a backend added later needs rather than a case
/// that happens to be reachable now: a preset under the floor would be a button
/// that sets a value the control immediately clamps back up.
///
/// Values above 16,000 are all powers of two on purpose: the range now reaches
/// 262,144, and step-32 dragging over that span is ~8,000 steps, so these
/// buttons and the text field are where precision actually lives.
func maxTokenPresets(upTo ceiling: Int) -> [Int] {
    let rungs = [1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144]
    var values = rungs.filter { $0 > maxTokenSliderFloor && $0 < ceiling }
    values.append(max(ceiling, maxTokenSliderFloor))
    return Array(Set(values)).sorted()
}

/// The slider range a ceiling describes.
///
/// `ClosedRange(lowerBound...upperBound)` traps when the lower bound exceeds the
/// upper one, and the ceiling comes from a model's own recorded facts: a
/// provider window is hand-typed, and a sub-floor one would crash the pane
/// rather than show a small number. The upper bound is therefore lifted to the
/// floor, which is the smallest range the control can express anyway.
func maxTokenSliderRange(upTo ceiling: Int) -> ClosedRange<Double> {
    Double(maxTokenSliderFloor)...Double(max(ceiling, maxTokenSliderFloor))
}

/// Identity of the backend the Max Output Tokens ceiling must be recomputed for.
///
/// `task(id:)` re-runs whenever this changes, so it carries exactly the inputs
/// that can move the ceiling: the loaded weights, the default pick (a cloud
/// registry entry when no weights are active), and the config's model type.
///
/// `cloudWindowFacts` covers the one input that is not a model choice: a cloud
/// model's ceiling moves when its recorded window is edited, and that edit
/// happens in a different pane of this same window. Without it the slider kept
/// the range it resolved when the tab appeared.
struct ActiveCeilingKey: Equatable {
    var modelPath: String?
    var defaultModelId: String?
    var modelType: String?
    /// The declared position limit, not just the model type. Two checkpoints can
    /// share a `model_type` and still have different ceilings (an 8k Llama next
    /// to Nanbeige 4.3, which is also `"llama"`), so keying on the type alone
    /// left the slider on the outgoing model's range after a switch.
    var declaredMaxPositionEmbeddings: Int?
    /// The raw window facts for the active model's provider, so an edit landed
    /// in the Cloud pane re-resolves the ceiling here.
    var cloudWindowFacts: String?
}

/// Identity of the inputs the Models tab's profile editor re-prices against.
///
/// The editor's ceiling is resolved in an action (`loadProfileDraft`), but the
/// inputs can move while it is open: a model switch assigns `activeModelPath`
/// before the new `modelConfig` lands, and a cloud window saved on the Cloud tab
/// invalidates a cloud row's provider facts. `task(id:)` re-resolves on any of
/// them rather than leaving the slider on the value it was opened with.
struct EditingModelCeilingKey: Equatable {
    var modelId: String
    var activeModelPath: String?
    var declaredMaxPositionEmbeddings: Int?
    var cloudWindowFacts: String?
}

enum SettingsTab: String, CaseIterable, Identifiable {
    case general = "General"
    case models = "Models"
    case generation = "Generation"
    case memory = "Memory & SSD"
    case agent = "Agent & Tools"
    case cloud = "Cloud Providers"
    case server = "Server"

    var id: String { rawValue }

    /// Where the selected tab is remembered. A control that opens Settings for
    /// one specific fact writes this before opening, so the window lands on
    /// the pane holding it instead of the default tab.
    static let selectedDefaultsKey = "dynamoe_settings_selected_tab"

    var icon: String {
        switch self {
        case .general: return "gearshape"
        case .models: return "square.stack.3d.up.fill"
        case .generation: return "slider.horizontal.3"
        case .memory: return "memorychip"
        case .agent: return "wrench.and.screwdriver.fill"
        case .cloud: return "cloud.fill"
        case .server: return "server.rack"
        }
    }

    /// Short description shown in the detail pane header banner.
    var bannerSubtitle: String {
        switch self {
        case .general:
            return "Manage your overall DynaMoE setup, including updates, chat history, and reasoning display preferences."
        case .models:
            return "Browse installed local models, set defaults, repack for FlashMoE, and configure per-model generation profiles."
        case .generation:
            return "Tune sampling hyperparameters, system prompts, and JetSpec speculative tree acceleration."
        case .memory:
            return "Control memory execution, RAM budgets, KV-cache precision, SSD expert paging, and live diagnostics."
        case .agent:
            return "Configure agent tools, workspace, safety limits, web search, codebase indexing, subagents, MCP tool servers, and developer tooling."
        case .cloud:
            return "Connect remote inference providers such as Synthetic, or add any OpenAI-compatible endpoint: store API keys in the Keychain, verify the connection, and register cloud chat models."
        case .server:
            return "Serve the loaded model over a local OpenAI- and Anthropic-compatible API for clients like Crush; configure access and watch live activity."
        }
    }

    /// Accent color for the detail pane header banner icon tile.
    var bannerTint: Color {
        switch self {
        case .general: return .gray
        case .models: return .indigo
        case .generation: return .purple
        case .memory: return .teal
        case .agent: return .orange
        case .cloud: return .cyan
        case .server: return .blue
        }
    }

    /// Extra search terms matched by the sidebar search field.
    var keywords: [String] {
        switch self {
        case .general:
            return ["updates", "version", "thinking", "reasoning", "chat", "history", "retention", "auto-delete", "conversations to keep", "expand thinking"]
        case .models:
            return ["model", "weights", "safetensors", "flashmoe", "repack", "default", "tokenizer", "metal", "profile", "cache"]
        case .generation:
            return ["temperature", "top-p", "top-k", "min-p", "sampling", "penalty", "tokens", "jetspec", "speculative", "system prompt", "preset", "max output tokens", "repetition penalty", "presence penalty", "tree depth", "branching factor", "expert cap"]
        case .memory:
            return ["memory", "ram", "budget", "kv cache", "precision", "fp8", "fp16", "prefetch", "ssd", "paging", "diagnostics", "cache", "lookahead depth", "execution mode", "working set budget"]
        case .agent:
            return ["agent", "tools", "turbo", "grammar", "workspace", "directory", "search", "brave", "chrome", "index", "rag", "subagent", "background subagents", "delegation", "delegate", "enable subagents", "disable subagents", "subagents off", "git", "lint", "dogfood", "benchmark", "max multi-step agent iterations", "no limit", "unlimited", "max tool output", "working directory", "mcp", "model context protocol", "keychain", "mcp.json", "stdio", "streamable http", "external tools", "import", "stored credentials", "authorize", "login keychain", "skills", "skill", "skill.md", "skill_load", "subq", "subquadratic", "snap", "decisions", "subq_decide", "skills.json", "procedures", "playbook"]
        case .cloud:
            return ["cloud", "provider", "synthetic", "synthetic.new", "remote", "api key", "connected provider", "deepseek", "cloud models", "keychain", "import", "stored credentials", "authorize", "login keychain", "add provider", "base url", "openai-compatible", "opencode", "opencode zen", "zen", "endpoint"]
        case .server:
            return ["server", "api", "openai", "endpoint", "port", "api key", "completions", "local server", "crush", "http", "chat completions", "inference", "v1"]
        }
    }
}

struct SettingsSheetView: View {
    @Environment(\.dismiss) private var dismiss
    @Environment(\.openWindow) private var openWindow
    /// Persisted rather than `@State`: a deep link from the chat window sets
    /// the key before opening Settings, and an already-open window must follow
    /// it too. Remembering the last tab is the side effect, and a welcome one.
    @AppStorage(SettingsTab.selectedDefaultsKey) private var selectedTabRaw: String = SettingsTab.models.rawValue
    private var selectedTab: SettingsTab {
        get { SettingsTab(rawValue: selectedTabRaw) ?? .models }
        nonmutating set { selectedTabRaw = newValue.rawValue }
    }
    @State private var sidebarSearchText: String = ""
    @State private var isPromptSavedFeedback: Bool = false
    @State private var repackingModelId: String? = nil
    @State private var repackProgress: Double = 0.0
    @State private var repackStatus: String = ""
    @State private var repackError: String? = nil
    @ObservedObject var localModelManager: LocalModelManager = LocalModelManager.shared
    @AppStorage("dynamoe_agent_tools_enabled") private var isAgentToolsGloballyEnabled: Bool = true
    @AppStorage("dynamoe_reasoning_expanded_by_default") private var reasoningExpandedByDefault: Bool = false
    @AppStorage("dynamoe_chat_auto_delete_enabled") private var chatAutoDeleteEnabled: Bool = true
    @AppStorage("dynamoe_chat_retention_limit") private var chatRetentionLimit: Int = 10
    @AppStorage("dynamoe_agent_turbo_mode") private var isTurboModeEnabled: Bool = false
    @AppStorage("dynamoe_agent_grammar_masking") private var isGrammarMaskingEnabled: Bool = true
    @AppStorage(MCPManager.workspaceKey) private var agentWorkingDirectory: String = ""
    /// Opt-out for the toolbar's `gh pr list` lookup. Absent (the default) is
    /// on; the store reads the same key on every refresh, so a flip takes
    /// effect on the next probe without a restart.
    @AppStorage(WorkspaceGitSettings.pullRequestLookupKey) private var gitPullRequestLookup: Bool = true
    // Delegated runs (SUBAGENTS.md §11). The master switch is read by
    // `AgentHarness.toolUnavailableReason` at discover/load/call time, so it
    // takes effect on the next turn; `onChange` only withdraws a tool that was
    // already loaded. The backend key is the same one `spawn_subagent` reads
    // when its argument says "auto"; an empty value keeps the legacy role
    // pipelines, which is the only choice that sends no work to a model the
    // operator did not pick.
    @AppStorage(SubagentFeatureSettings.enabledKey) private var subagentsEnabled: Bool = false
    @AppStorage(SubagentBackendSettings.backendKey) private var subagentBackend: String = ""
    @AppStorage(SubagentBackendSettings.cloudModelKey) private var subagentCloudModel: String = ""
    @AppStorage(SubagentBackendSettings.cloudCostCeilingKey) private var subagentCloudCostCeiling: Double = SubagentBackendSettings.defaultCloudCostUSD
    /// The per-conversation aggregate cap. Stored as 0 when it has never been
    /// set, which is what `sessionCloudCostCeiling` reads as "derive it from
    /// the per-run cap" — the field therefore shows the derived number rather
    /// than an empty box.
    @AppStorage(SubagentBackendSettings.sessionCloudCostCeilingKey) private var subagentCloudSessionCostCeiling: Double = 0
    @AppStorage(LocalSubagentCostEstimate.limitDefaultsKey) private var subagentLocalCostLimit: Double = LocalSubagentCostEstimate.defaultLimitSeconds
    @AppStorage("dynamoe_subagent_notifications") private var subagentNotifications: Bool = false
    @AppStorage("dynamoe_subagent_cloud_per_provider") private var subagentCloudPerProvider: Int = 3
    @AppStorage("dynamoe_subagent_cloud_global") private var subagentCloudGlobal: Int = 6
    @AppStorage("dynamoe_subagent_retention_runs") private var subagentRetentionRuns: Int = 200
    @AppStorage("dynamoe_subagent_retention_days") private var subagentRetentionDays: Int = 30
    @AppStorage("dynamoe_max_tool_output_length") private var maxToolOutputLength: Int = 4000
    @AppStorage(AgentStepBudget.finiteStepsDefaultsKey) private var maxAgentSteps: Int = AgentStepBudget.defaultFiniteSteps
    @AppStorage(AgentStepBudget.unlimitedDefaultsKey) private var isMaxAgentStepsUnlimited: Bool = false
    @AppStorage("dynamoe_brave_search_api_key") private var braveApiKey: String = ""
    @AppStorage("dynamoe_chrome_binary_path") private var customChromeBinaryPath: String = ""
    @AppStorage("dynamoe_jetspec_enabled") private var jetSpecEnabled: Bool = false
    @AppStorage("dynamoe_jetspec_depth") private var jetSpecMaxDepth: Int = 3
    @AppStorage("dynamoe_jetspec_branching") private var jetSpecBranchingFactor: Int = 2
    @AppStorage("dynamoe_jetspec_expert_cap") private var jetSpecMaxExpertCap: Int = 8
    @ObservedObject private var indexer = CodebaseIndexer.shared
    @ObservedObject private var dogfoodRunner = ModelDogfoodBenchmarkRunner.shared
    // Observed: this card's counts and Open/Close label read the manager, and
    // an unobserved singleton never redrew when a run started or finished.
    @ObservedObject private var subagentManager = SubagentManager.shared
    @ObservedObject private var updaterViewModel = UpdaterViewModel.shared
    @State private var showDogfoodReportModal: Bool = false
    /// A refused benchmark run has a reason the operator can act on (a live
    /// turn or a pending approval), so discarding it would make the only
    /// control that starts the run look broken.
    @State private var dogfoodErrorMessage: String? = nil

    /// The step cap as the agent loops resolve it, so this tab's value label
    /// reads the same number the run enforces.
    private var agentStepCap: Int? {
        AgentStepBudget.resolvedCap(unlimited: isMaxAgentStepsUnlimited, configured: maxAgentSteps)
    }

    /// Parse-level validation for the free-text Cloud model field. A stored
    /// value that names no configured cloud model is refused at spawn time
    /// (never silently replaced with the default), so it is surfaced here,
    /// where it is typed, instead of being discovered from a failed run.
    private var subagentCloudModelWarning: String? {
        let trimmed = subagentCloudModel.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              CloudModelAddress.parseModelId(trimmed) == nil,
              CloudModelAddress.parsePath(trimmed) == nil else { return nil }
        return "'\(trimmed)' is not a configured cloud model. Subagent runs that need the cloud will refuse until it is fixed or cleared."
    }

    // MARK: - Delegated run controls

    /// Every control here is read at use time (resolver, scheduler, store), so a
    /// change applies to the next spawn rather than needing a relaunch.
    private var subagentDelegationSettings: some View {
        VStack(alignment: .leading, spacing: 9) {
            subagentSettingRow("Run backend") {
                Picker("", selection: $subagentBackend) {
                    Text("Role pipelines (no model)").tag("")
                    Text("Local model").tag("local")
                    Text("Cloud model").tag("cloud")
                }
                .labelsHidden()
                .pickerStyle(.menu)
                .font(.system(size: 11))
            }

            subagentSettingRow("Cloud model") {
                TextField("cloud-model-<provider>-<model>", text: $subagentCloudModel)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 11))
                    .frame(maxWidth: 260)
                Text("A configured cloud model, spelled 'cloud-model-<provider>-<upstream id>' or 'cloud://<provider>/<upstream id>'. There is no automatic fallback: empty means a cloud spawn refuses by name.")
                    .font(.system(size: 10))
                    .foregroundColor(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            if let cloudModelWarning = subagentCloudModelWarning {
                Text(cloudModelWarning)
                    .font(.system(size: 10))
                    .foregroundColor(.orange)
                    .fixedSize(horizontal: false, vertical: true)
            }

            subagentSettingRow("Cloud spend cap") {
                TextField("none", value: $subagentCloudCostCeiling, format: .number.precision(.fractionLength(0...2)))
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 11, design: .monospaced))
                    .frame(maxWidth: 90)
                    // The Stepper is what documents the bound; this is what
                    // ENFORCES it, so a typed or pasted value cannot outlive
                    // the range the field shows.
                    .onChange(of: subagentCloudCostCeiling) { _, value in
                        let clamped = SubagentBackendSettings.clampedCloudCostCeiling(value)
                        if clamped != value { subagentCloudCostCeiling = clamped }
                    }
                Text("USD per cloud run, applied whenever a spawn does not set max_cost_usd. 0 means no cap. While a cap is set, a cloud run on a model with no recorded price is refused rather than run unbounded.")
                    .font(.system(size: 10))
                    .foregroundColor(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            subagentSettingRow("Session spend cap") {
                TextField("auto", value: $subagentCloudSessionCostCeiling, format: .number.precision(.fractionLength(0...2)))
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 11, design: .monospaced))
                    .frame(maxWidth: 90)
                    .onChange(of: subagentCloudSessionCostCeiling) { _, value in
                        let capped = min(max(0, value), SubagentBackendSettings.maximumSessionCloudCostUSD)
                        if capped != value { subagentCloudSessionCostCeiling = capped }
                    }
                Text("USD across every cloud run in one conversation, so a coordinator cannot multiply the per-run cap by spawning many. 0 derives it from the per-run cap (4x); it is capped at \(Int(SubagentBackendSettings.maximumSessionCloudCostUSD)).")
                    .font(.system(size: 10))
                    .foregroundColor(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            subagentSettingRow("Local cost limit") {
                Stepper(value: $subagentLocalCostLimit, in: 10...1800, step: 10) {
                    Text(String(format: "%.0f s", subagentLocalCostLimit))
                        .font(.system(size: 11, design: .monospaced))
                }
                .frame(maxWidth: 150)
            }

            subagentSettingRow("Concurrency") {
                // The engine is single-flight, so a local permit above one only
                // queues runs at the engine until their admission wait expires
                // (the 87,000 s floor, or dynamoe_subagent_queue_timeout when
                // that is higher).
                Text("Local 1 (one engine turn at a time)")
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
                Stepper("Cloud/provider \(subagentCloudPerProvider)", value: $subagentCloudPerProvider, in: 1...8)
                    .font(.system(size: 11))
                    .onChange(of: subagentCloudPerProvider) { _, _ in reloadSubagentSchedulerLimits() }
                Stepper("Cloud total \(subagentCloudGlobal)", value: $subagentCloudGlobal, in: 1...16)
                    .font(.system(size: 11))
                    .onChange(of: subagentCloudGlobal) { _, _ in reloadSubagentSchedulerLimits() }
            }

            Text("A local run holds the engine one step at a time, so the coordinator re-prefills after it. The cost limit is how long that wait may be before the spawn card asks first. The cloud spend cap is the one ceiling every cloud run gets even when the spawn names none. Runs are listed in the Subagent Inspector and survive relaunch; a concurrency change applies to the next spawn.")
                .font(.system(size: 10))
                .foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    /// Retention and notifications, which are NOT delegation knobs. A run live
    /// when the master switch goes off still finishes and still reports, and
    /// its stored record stays readable, so these stay live while the settings
    /// above are grayed out.
    private var subagentHistorySettings: some View {
        VStack(alignment: .leading, spacing: 9) {
            Toggle("Notify when a run finishes while DynaMoE isn't frontmost", isOn: $subagentNotifications)
                .font(.system(size: 11))
                .toggleStyle(.switch)
                .controlSize(.mini)
                .help("Off by default. The Dock bounce still happens whenever the app is in the background.")

            subagentSettingRow("Keep runs") {
                Stepper("\(subagentRetentionRuns) runs", value: $subagentRetentionRuns, in: 20...2000, step: 20)
                    .font(.system(size: 11))
                Stepper("\(subagentRetentionDays) days", value: $subagentRetentionDays, in: 1...365)
                    .font(.system(size: 11))
            }

            Text("Retention and notifications apply to stored runs whether delegation is on or off.")
                .font(.system(size: 10))
                .foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func reloadSubagentSchedulerLimits() {
        Task { await AgentScheduler.shared.reloadLimits() }
    }

    private func subagentSettingRow<Content: View>(
        _ label: String,
        @ViewBuilder content: () -> Content
    ) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text(label)
                .font(.system(size: 11, weight: .medium))
                .foregroundColor(.primary)
                .frame(width: 120, alignment: .leading)
            content()
            Spacer(minLength: 0)
        }
    }

    // Local Inference Server bindings & live dashboard state
    @ObservedObject private var serverController = ServerController.shared
    @AppStorage("dynamoe_server_enabled") private var isServerEnabled: Bool = false
    @AppStorage("dynamoe_server_inline_reasoning") private var serverInlineReasoning: Bool = false
    @AppStorage("dynamoe_server_port") private var serverPort: Int = ServerController.defaultPort
    @AppStorage("dynamoe_server_api_key") private var serverAPIKey: String = ""
    @State private var serverPortText: String = ""
    @State private var serverDashboardModelName: String? = nil
    @State private var serverDashboardEngineActive: Bool = false
    @State private var serverDashboardQueueDepth: Int = 0
    @State private var serverDashboardActiveRequests: Int = 0
    @State private var serverDashboardTotalRequests: Int = 0
    @State private var serverModelNameCopied: Bool = false
    @State private var serverEndpointCopied: Bool = false
    @AppStorage(ServerRequestLogRecorder.captureBodiesKey) private var serverLogCaptureBodies: Bool = false
    @State private var serverLogRows: [ServerRequestLog] = []
    @State private var serverLogErrorsOnly: Bool = false
    @State private var serverLogSearchText: String = ""
    @State private var serverLogSelected: ServerRequestLog? = nil
    @State private var serverLogTotalCount: Int = 0
    @State private var serverLogShowClearConfirm: Bool = false
    @State private var serverLogExportSummary: String? = nil
    @State private var serverLogSearchDebounce: Task<Void, Never>? = nil
    @State private var serverLogRefreshTask: Task<Void, Never>? = nil
    @State private var serverLogRefreshQueued: Bool = false

    // Model Profile Management State
    @ObservedObject private var profileManager = ModelProfileManager.shared
    @State private var selectedModelForProfiles: String? = nil
    @State private var inspectingProfileType: ModelProfileType = .coder
    @State private var editingDraft: GenerationProfileSettings = GenerationProfileSettings.defaultFor(type: .coder)
    @State private var profileFeedbackText: String? = nil
    /// Max Output Tokens ceiling for the model whose profile is being edited, or
    /// nil when its backend cannot be identified (the registry row a scan
    /// dropped). Resolved in `loadProfileDraft` (an action) because the inspected
    /// model is not necessarily the active one, so its ceiling cannot come from
    /// the already-loaded `modelConfig`.
    ///
    /// Nil is a real state and not a number: answering it with
    /// `maxProvisionedRows` advertised the local policy floor for a backend that
    /// may answer differently, which is the exact defect this ceiling exists to
    /// remove.
    @State private var editingModelCeilingRows: Int? = nil
    /// Max Output Tokens ceiling for the ACTIVE model, for the Sampling card,
    /// carried TOGETHER with the key it was resolved for. Keeping them apart let
    /// a cancelled or superseded task leave one model's ceiling on screen under
    /// another model's name; an unresolved key now reads as unknown.
    @State private var activeCeiling: ResolvedCeiling? = nil

    /// A ceiling and the backend it describes.
    private struct ResolvedCeiling: Equatable {
        var key: ActiveCeilingKey
        var rows: Int
        /// The declared position limit the rows were priced against, when the
        /// backend is a local checkpoint. Carried rather than re-read from
        /// `modelConfig` when the explanation renders: the local ceiling is
        /// `max(32_768, min(declared, 262_144))`, so the sentence has to name
        /// whichever of the three binds, and the fact has to come from the same
        /// read as the number or the two can describe different checkpoints.
        var declaredMaxPositionEmbeddings: Int?
    }

    /// One ceiling together with what it was resolved from.
    private struct ResolvedCeilingRows {
        var rows: Int
        var declaredMaxPositionEmbeddings: Int?
    }

    // Model & Tokenizer bindings
    var summary: ModelSummary?
    var modelConfig: ModelConfig? = nil
    var tokenizer: DynaMoeTokenizer?
    var activeModelPath: String? = nil
    var metalStatus: String
    var detectedArchitecture: ModelArchitectureType
    var onSelectModel: () -> Void
    var onSelectTokenizer: () -> Void
    var onLoadDiscoveredModel: (DiscoveredModel) -> Void

    // Generation Parameters bindings
    @Binding var temperature: Float
    @Binding var topP: Float
    @Binding var minP: Float
    @Binding var topK: Int
    @Binding var repetitionPenalty: Float
    @Binding var presencePenalty: Float
    @Binding var maxNewTokens: Int
    @Binding var systemPrompt: String
    @Binding var activeProfile: ModelProfileType

    // Memory & Working Set bindings
    @Binding var memoryExecutionMode: MemoryExecutionMode
    @Binding var memoryBudgetMode: MemoryBudgetMode
    @Binding var kvCachePrecision: KVCachePrecision
    /// Inkling 2's own KV storage form. It is not the generic precision above:
    /// the sequence and the device staging buffers are built for one form per
    /// turn, and the value is read back by the engine at that boundary.
    @Binding var inklingKVStorage: Inkling2KVStorage
    @Binding var speculativePrefetchEnabled: Bool
    @Binding var prefetchLookaheadDepth: Int
    var currentRssGB: Double
    var residentExpertCount: Int
    var totalExpertCount: Int
    var cacheHitRate: Double
    var prefetchEfficiency: Double
    var lastPagingLatencyMs: Double
    var pagingStatusMessage: String?
    var onFlushCache: () -> Void
    var onPreFaultAll: () -> Void

    var body: some View {
        NavigationSplitView(columnVisibility: .constant(.all)) {
            settingsSidebar
                .navigationSplitViewColumnWidth(min: 200, ideal: 224, max: 260)
        } detail: {
            settingsDetail
        }
        .navigationSplitViewStyle(.balanced)
        .toolbar(removing: .sidebarToggle)
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                Button(action: {
                    openWindow(id: "dynamoe-help")
                }) {
                    Label("Help & Guide", systemImage: "questionmark.circle")
                }
                .help("Open DynaMoE Help & Settings Guide (⌘?)")

                Button("Done") {
                    SettingsWindowManager.shared.close()
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
            }
        }
        .frame(minWidth: 780, minHeight: 560)
        .background(Color.settingsPaneBackground)
    }

    // MARK: - Sidebar & Detail Shell
    private var settingsSidebar: some View {
        List(selection: Binding(
            get: { selectedTab },
            set: { selectedTab = $0 }
        )) {
            ForEach(filteredSettingsTabs) { tab in
                Label {
                    Text(tab.rawValue)
                } icon: {
                    Image(systemName: tab.icon)
                        .foregroundColor(tab.bannerTint)
                }
                .font(.system(size: 13))
                .padding(.vertical, 2)
                .tag(tab)
            }
        }
        .listStyle(.sidebar)
        .searchable(text: $sidebarSearchText, placement: .sidebar, prompt: "Search Settings…")
    }

    private var filteredSettingsTabs: [SettingsTab] {
        let query = sidebarSearchText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return SettingsTab.allCases }
        return SettingsTab.allCases.filter { tab in
            tab.rawValue.localizedCaseInsensitiveContains(query)
                || tab.keywords.contains { $0.localizedCaseInsensitiveContains(query) }
        }
    }

    private var settingsDetail: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                SettingsSectionBanner(
                    icon: selectedTab.icon,
                    title: selectedTab.rawValue,
                    subtitle: selectedTab.bannerSubtitle,
                    tint: selectedTab.bannerTint
                )

                switch selectedTab {
                case .general:
                    generalSettingsSection
                case .models:
                    modelsSettingsSection
                case .generation:
                    generationSettingsSection
                        // Resolve the Max Output Tokens ceiling when the tab is
                        // shown, and again whenever the active model or its
                        // backend changes. Both are actions, not `body` work: a
                        // cloud ceiling rebuilds the provider registry and a
                        // local one may read `config.json`. (`.task` inherits
                        // `MainActor`, so the read is off `body` rather than off
                        // the main thread — the files are small and it is once
                        // per key change, which is why that is enough.)
                        //
                        // The resolved key is stored WITH the number, so the
                        // panel can tell "this ceiling is the one for the model
                        // on screen" from "a previous task's answer is still
                        // installed". Nothing is written until the first resolve
                        // finishes, which is why the unknown state is explicit
                        // rather than a placeholder number.
                        .task(id: activeCeilingKey) {
                            let key = activeCeilingKey
                            let resolved = resolveActiveModelCeiling()
                            activeCeiling = ResolvedCeiling(
                                key: key,
                                rows: resolved.rows,
                                declaredMaxPositionEmbeddings: resolved.declaredMaxPositionEmbeddings
                            )
                        }
                case .memory:
                    memorySettingsSection
                case .agent:
                    agentSettingsSection
                case .cloud:
                    cloudSettingsSection
                case .server:
                    serverSettingsSection
                }
            }
            .padding(.horizontal, 28)
            .padding(.vertical, 16)
            .frame(maxWidth: 820, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
        .background(Color.settingsPaneBackground)
    }

    // MARK: - Tab: Cloud Providers

    /// Connected cloud providers. The section is self-contained (its own
    /// Keychain reads and connection-test state) so this tab stays a one-line
    /// embedding, mirroring how the MCP settings section is hosted.
    private var cloudSettingsSection: some View {
        VStack(alignment: .leading, spacing: 22) {
            CloudProvidersSettingsView()
            KeychainMigrationSettingsSection()
        }
    }

    // MARK: - Tab 0: General
    private var generalSettingsSection: some View {
        VStack(alignment: .leading, spacing: 22) {
            SettingsCard(header: "Updates") {
                SettingsRow(
                    title: "Enable Auto-Updates",
                    subtitle: "Automatically check for new DynaMoE releases in the background. Updates are verified and installed safely; you can always check manually with ⌘U."
                ) {
                    Toggle("Enable Auto-Updates", isOn: Binding(
                        get: { UpdaterViewModel.shared.automaticallyChecksForUpdates },
                        set: { UpdaterViewModel.shared.automaticallyChecksForUpdates = $0 }
                    ))
                    .toggleStyle(.switch)
                    .labelsHidden()
                }

                SettingsRowDivider()

                SettingsRow(
                    title: "Check for Updates Now",
                    subtitle: "Manually query the update feed regardless of the automatic setting."
                ) {
                    Button(action: {
                        UpdaterViewModel.shared.checkForUpdates()
                    }) {
                        Label("Check Now", systemImage: "arrow.down.circle")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(!updaterViewModel.canCheckForUpdates)
                    .help("Check for updates now (⌘U)")
                }

                SettingsRowDivider()

                SettingsRow(
                    title: "Current Version",
                    subtitle: "The DynaMoE release currently installed."
                ) {
                    Text(versionDisplayString)
                        .font(.system(size: 13))
                        .foregroundStyle(.secondary)
                }
            }

            SettingsCard(header: "Chat & Reasoning") {
                SettingsRow(
                    title: "Expand Thinking by Default",
                    subtitle: "Show the thinking/reasoning accordion expanded when a message first appears. When off, reasoning starts collapsed and can be opened manually."
                ) {
                    Toggle("Expand Thinking by Default", isOn: $reasoningExpandedByDefault)
                        .toggleStyle(.switch)
                        .labelsHidden()
                }

                SettingsRowDivider()

                SettingsRow(
                    title: "Auto-Delete Old Conversations",
                    subtitle: "Keep conversations saved between launches, removing the oldest automatically once the limit below is reached. Turn off to keep every conversation forever."
                ) {
                    Toggle("Auto-Delete Old Conversations", isOn: $chatAutoDeleteEnabled)
                        .toggleStyle(.switch)
                        .labelsHidden()
                }

                if chatAutoDeleteEnabled {
                    SettingsRowDivider()

                    SettingsRow(
                        title: "Conversations to Keep",
                        subtitle: "The most-recently-updated conversations retained before older ones are deleted. The conversation you have open is always kept."
                    ) {
                        HStack(spacing: 6) {
                            Text("\(chatRetentionLimit)")
                                .font(.system(size: 13, design: .monospaced))
                                .frame(minWidth: 24, alignment: .trailing)
                            Stepper("Conversations to keep", value: $chatRetentionLimit, in: 1...100)
                                .labelsHidden()
                        }
                    }
                }
            }
        }
    }

    private var versionDisplayString: String {
        let shortVersion = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "0.0.0"
        let buildVersion = Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "1"
        return "v\(shortVersion) (\(buildVersion))"
    }

    /// Single-line summary of a model's author, architecture, quantization, and size.
    private func modelMetadataLine(_ model: DiscoveredModel) -> String {
        // Cloud entries have no weights, quant, or real architecture on disk:
        // "synthetic • CloudRemoteModel • Cloud" reads like a broken local row.
        if let cloud = model.cloudResolution {
            return "\(cloud.provider.displayName)  •  Cloud model"
        }
        var parts: [String] = [model.author, model.architectureName]
        if let quant = model.quantization, !quant.isEmpty {
            parts.append(quant)
        }
        parts.append(model.formattedSize)
        return parts.joined(separator: "  •  ")
    }

    /// Bridges an `Int` binding into the `Double` numeric control.
    private func doubleBinding(_ source: Binding<Int>) -> Binding<Double> {
        Binding(
            get: { Double(source.wrappedValue) },
            set: { source.wrappedValue = Int($0.rounded()) }
        )
    }

    /// Bridges a `Float` binding into the `Double` numeric control.
    private func doubleBinding(_ source: Binding<Float>) -> Binding<Double> {
        Binding(
            get: { Double(source.wrappedValue) },
            set: { source.wrappedValue = Float($0) }
        )
    }

    // MARK: - Max Output Tokens ceilings

    /// The address of the active backend when no `DiscoveredModel` row exists
    /// (ad-hoc/unregistered cloud models or before a scan completes).
    private var activeGenerationAddress: String? {
        if let path = activeModelPath, !path.isEmpty {
            return path
        }
        return localModelManager.defaultModelId
    }

    /// The model the Generation tab's Sampling card is currently authoring for:
    /// the loaded weights when a path is known, else the default pick (which may
    /// be a cloud registry entry, whose "path" is a `cloud://` sentinel).
    private func activeGenerationModel() -> DiscoveredModel? {
        if let path = activeModelPath, !path.isEmpty {
            return localModelManager.discoveredModels.first(where: {
                $0.snapshotPath == path || $0.weightsEntryPath == path
            })
        }
        guard let id = localModelManager.defaultModelId else { return nil }
        return localModelManager.discoveredModels.first(where: { $0.id == id })
    }

    /// Whether `model` is the one the engine has installed, so a write meant for
    /// the live session targets the right entry.
    ///
    /// Identity is the installed path (or the row's id) and nothing else. Four
    /// copies of this predicate used to append
    /// `modelConfig.modelType.localizedCaseInsensitiveContains(displayName)`,
    /// which is true for an UNRELATED checkpoint whose folder name happens to be
    /// a substring of the loaded family — a directory called `llama` matched any
    /// Llama checkpoint — so "Reset to Defaults" could write into the live
    /// session for a model that was not active, and this branch now has real
    /// effect. The clause bought nothing: every activation path (local weights,
    /// cloud, on-device) assigns `activeModelPath` from the row's own
    /// `snapshotPath`, and a custom entry's `weightsEntryPath` covers a
    /// selection pinned to a file inside the snapshot.
    private func isActiveGenerationModel(_ model: DiscoveredModel) -> Bool {
        guard let path = activeModelPath, !path.isEmpty else { return false }
        return path == model.snapshotPath
            || path == model.weightsEntryPath
            || path == model.id
    }

    /// The raw window facts for the active model's provider, so `task(id:)` can
    /// re-resolve the ceiling when a window is recorded or cleared in the Cloud
    /// pane of this same window. Nil for a non-cloud backend, which has no such
    /// facts. Two reads of a defaults key, cheap enough for a body pass, and one
    /// string that already exists in the domain rather than a copy of its parse.
    ///
    /// There is no publisher behind this: the invalidation is that switching
    /// tabs re-evaluates this view's `body`, which recomputes the key. A window
    /// edited in the Cloud pane therefore re-resolves the ceiling on the way
    /// back, not the instant it is saved.
    private var activeCloudWindowFacts: String? {
        cloudWindowFacts(for: activeGenerationAddress)
    }

    /// The recorded-window inputs for one cloud address, or nil when it is not
    /// a cloud address at all.
    ///
    /// The parsing lives on `CloudContextPolicy` so it takes an injectable
    /// `defaults:` like `setOverride` and `globalWindow` do: this is the one
    /// input to the ceiling that a `task(id:)` watches, and reading the process
    /// domain from a view left that invalidation path untestable.
    private func cloudWindowFacts(for address: String?) -> String? {
        CloudContextPolicy.windowFacts(forAddress: address)
    }

    private var activeCeilingKey: ActiveCeilingKey {
        ActiveCeilingKey(
            modelPath: activeModelPath,
            defaultModelId: localModelManager.defaultModelId,
            modelType: modelConfig?.modelType,
            declaredMaxPositionEmbeddings: modelConfig?.checkpointDeclaredMaxPositionEmbeddings,
            cloudWindowFacts: activeCloudWindowFacts
        )
    }

    /// The Max Output Tokens ceiling for the ACTIVE model, or nil while the key
    /// it was resolved for no longer matches the backend on screen.
    ///
    /// Nil is the honest answer to "not resolved yet": substituting the local
    /// policy floor made a cloud model's slider briefly offer 32,768 with a
    /// ceiling that was about to change under it.
    private var activeModelCeilingRows: Int? {
        guard let activeCeiling, activeCeiling.key == activeCeilingKey else { return nil }
        return activeCeiling.rows
    }

    /// The declared position limit `activeModelCeilingRows` was resolved from,
    /// for the sentence beneath it.
    ///
    /// Nil when there is no ceiling for the model on screen yet, which is a real
    /// state and not "the checkpoint declared nothing": the explanation then
    /// says the config is not loaded rather than asserting a position limit from
    /// the model this pane was previously showing.
    private var activeDeclaredMaxPositionEmbeddings: Int? {
        guard let activeCeiling, activeCeiling.key == activeCeilingKey else { return nil }
        return activeCeiling.declaredMaxPositionEmbeddings
    }

    /// The Max Output Tokens ceiling for the ACTIVE model.
    ///
    /// Two backends answer to different limits, and a single flat number was
    /// wrong for both: a local checkpoint's ceiling is its KV policy, while a
    /// cloud model's is a fraction of the context window its provider records.
    /// The slider has to show whichever one binds, or it either advertises a
    /// budget the launch path lowers or invites one no provider will accept.
    ///
    /// Called from `.task(id:)` rather than `body`: the fallback path (no
    /// discovered row) reads the checkpoint `config.json`.
    private func resolveActiveModelCeiling() -> ResolvedCeilingRows {
        guard let model = activeGenerationModel() else {
            if let nonLocal = resolveNonLocalMaxOutputCeiling(
                model: nil,
                fallbackAddress: activeGenerationAddress
            ) {
                return ResolvedCeilingRows(rows: nonLocal, declaredMaxPositionEmbeddings: nil)
            }
            // `modelConfig` is nil while a local load is in flight, and
            // `activeModelPath` is assigned BEFORE the detached load begins, so
            // a checkpoint that is still loading would otherwise advertise the
            // policy floor rather than its own position limit.
            let config = localConfig(atPath: activeModelPath) ?? modelConfig
            return ResolvedCeilingRows(
                rows: KVCacheProvisioning.localMaxOutputTokens(config: config),
                declaredMaxPositionEmbeddings: config?.checkpointDeclaredMaxPositionEmbeddings
            )
        }
        if let nonLocal = resolveNonLocalMaxOutputCeiling(model: model, fallbackAddress: nil) {
            return ResolvedCeilingRows(rows: nonLocal, declaredMaxPositionEmbeddings: nil)
        }
        let config = localConfig(for: model)
        return ResolvedCeilingRows(
            rows: KVCacheProvisioning.localMaxOutputTokens(config: config),
            declaredMaxPositionEmbeddings: config?.checkpointDeclaredMaxPositionEmbeddings
        )
    }

    /// The inputs the profile editor's ceiling depends on, as a value the
    /// `task(id:)` in `modelProfileEditorSection` can compare. Recomputed only
    /// from what can actually move the answer, so a keystroke elsewhere in
    /// Settings does not re-read the checkpoint.
    private func editingCeilingKey(for model: DiscoveredModel) -> EditingModelCeilingKey {
        EditingModelCeilingKey(
            modelId: model.id,
            activeModelPath: activeModelPath,
            declaredMaxPositionEmbeddings: modelConfig?.checkpointDeclaredMaxPositionEmbeddings,
            cloudWindowFacts: cloudWindowFacts(for: model.id)
                ?? cloudWindowFacts(for: model.snapshotPath)
        )
    }

    /// The Max Output Tokens ceiling for the model whose PROFILE is being edited.
    ///
    /// The checkpoint's `config.json` is read from disk for a LOCAL entry, even
    /// when it is the active model. `modelConfig` belongs to whatever the
    /// engine has loaded, while `activeModelPath` is assigned before the
    /// detached load begins (and stays stale if the load fails); reusing it
    /// because the paths matched priced the incoming checkpoint with the
    /// outgoing one's position limit. Never called from `body`: a cloud lookup
    /// rebuilds the provider registry and a local one reads a file.
    private func ceilingRows(for model: DiscoveredModel) -> Int {
        if let nonLocal = resolveNonLocalMaxOutputCeiling(model: model, fallbackAddress: nil) {
            return nonLocal
        }
        return KVCacheProvisioning.localMaxOutputTokens(config: localConfig(for: model))
    }

    /// The checkpoint `config.json` a LOCAL registry row prices its ceiling
    /// against: the one on disk, falling back to the engine's own config only
    /// when the row IS the loaded model.
    private func localConfig(for model: DiscoveredModel) -> ModelConfig? {
        let isActive = activeModelPath != nil
            && (activeModelPath == model.snapshotPath || activeModelPath == model.weightsEntryPath)
        return localConfig(atPath: model.snapshotPath)
            ?? (isActive ? modelConfig : nil)
    }

    /// The `config.json` for a LOCAL address, read from disk.
    ///
    /// `ModelConfig.load(from:)` expects a DIRECTORY, while a custom entry's
    /// address can be the `.safetensors` or index file inside its snapshot, so
    /// one failed read falls back to the containing directory. Nil for a cloud
    /// or on-device address: neither has a checkpoint file.
    private func localConfig(atPath path: String?) -> ModelConfig? {
        guard let path, !path.isEmpty,
              !CloudModelAddress.isCloudPath(path),
              path != AppleFoundationModelService.modelPath,
              path != AppleFoundationModelService.modelId else { return nil }
        let url = URL(fileURLWithPath: path)
        if let config = ModelConfig.load(from: url) { return config }
        return ModelConfig.load(from: url.deletingLastPathComponent())
    }

    /// What the ceiling is bound by, for the row that shows the number. A
    /// ceiling with no stated reason reads as an arbitrary app limit.
    ///
    /// A cloud model with no window of its own is told which of the two numbers
    /// binds: `unknownWindowReplyCeiling` when nothing is recorded anywhere, the
    /// global fallback's 20% when only that is set. Saying "20% of this model's
    /// recorded window" for a model that has none would name a fact that does
    /// not exist.
    private func ceilingExplanation(for model: DiscoveredModel?) -> String {
        maxOutputCeilingExplanation(
            for: model,
            fallbackAddress: activeGenerationAddress,
            declaredMaxPositionEmbeddings: activeDeclaredMaxPositionEmbeddings
        )
    }

    /// Label-left settings row carrying a slider-plus-field numeric control,
    /// used across the Sampling and JetSpec parameter sets.
    private func samplingSliderRow(
        _ title: String,
        subtitle: String,
        value: Binding<Double>,
        range: ClosedRange<Double>,
        step: Double,
        digits: Int = 2
    ) -> some View {
        SettingsRow(title: title, subtitle: subtitle) {
            SettingsValueSlider(label: title, value: value, range: range, step: step, fractionDigits: digits)
        }
    }

    // MARK: - Tab 1: Models & Weights Management
    private var modelsSettingsSection: some View {
        VStack(alignment: .leading, spacing: 18) {
            // Section Header with Refresh Button
            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Installed Local Models")
                        .font(.system(size: 12.5, weight: .semibold))
                    Text("Auto-discovered from Hugging Face cache (~/.cache/huggingface/hub)")
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                }

                Spacer()

                Button(action: {
                    localModelManager.scanLocalModels()
                }) {
                    HStack(spacing: 5) {
                        if localModelManager.isScanning {
                            ProgressView()
                                .controlSize(.small)
                        } else {
                            Image(systemName: "arrow.clockwise")
                        }
                        Text(localModelManager.isScanning ? "Scanning..." : "Refresh Cache")
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(localModelManager.isScanning)
            }
            .padding(.horizontal, 8)

            // Discovered Models List
            if localModelManager.discoveredModels.isEmpty {
                VStack(spacing: 10) {
                    Image(systemName: "shippingbox.and.arrow.backward")
                        .font(.system(size: 32))
                        .foregroundColor(.secondary.opacity(0.5))
                    Text("No Hugging Face models found in cache")
                        .font(.subheadline)
                        .fontWeight(.semibold)
                    Text("Download a safetensors model into ~/.cache/huggingface/hub or select a local folder below.")
                        .font(.caption)
                        .foregroundColor(.secondary)
                        .multilineTextAlignment(.center)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 32)
                .background(Color.secondary.opacity(0.04))
                .cornerRadius(12)
            } else {
                VStack(spacing: 10) {
                    ForEach(localModelManager.discoveredModels) { model in
                        let isDefault = localModelManager.defaultModelId == model.id || localModelManager.defaultModelId == model.repoId
                        let isCurrentActive = isActiveGenerationModel(model)
                        // Virtual (cloud / on-device) entries have no snapshot on
                        // disk, so probing their sentinel path for packed experts
                        // is meaningless and hits the filesystem every render.
                        let isVirtualModel = model.isCloudModel || model.isAppleFoundationModel
                        let isFlashMoEPacked = !isVirtualModel
                            && ExpertRepacker.isPackedFormat(dir: URL(fileURLWithPath: model.snapshotPath))

                        VStack(alignment: .leading, spacing: 8) {
                            HStack(alignment: .center, spacing: 14) {
                            // Leading Model Icon
                            ZStack {
                                RoundedRectangle(cornerRadius: 10)
                                    .fill(isCurrentActive ? Color.purple.opacity(0.15) : Color.secondary.opacity(0.08))
                                    .frame(width: 44, height: 44)
                                Image(systemName: model.isMoE ? "circle.hexagongrid.circle.fill" : "cube.fill")
                                    .font(.system(size: 20))
                                    .foregroundColor(isCurrentActive ? .purple : .secondary)
                            }

                            // Model Info
                            VStack(alignment: .leading, spacing: 3) {
                                Text(model.displayName)
                                    .font(.system(size: 13.5, weight: .semibold))
                                    .foregroundColor(.primary)
                                    .lineLimit(1)
                                    .truncationMode(.tail)

                                if isDefault || isCurrentActive || (model.isMoE && isFlashMoEPacked) || model.isCloudModel {
                                    HStack(spacing: 6) {
                                        if isDefault {
                                            SettingsStatusBadge(text: "Default", tint: .purple)
                                        }
                                        if isCurrentActive {
                                            SettingsStatusBadge(text: "Active", tint: .green)
                                        }
                                        if model.isCloudModel {
                                            SettingsStatusBadge(text: "Cloud", systemImage: "cloud.fill", tint: .cyan)
                                        }
                                        if model.isMoE && isFlashMoEPacked {
                                            SettingsStatusBadge(text: "FlashMoE", systemImage: "bolt.fill", tint: .orange)
                                        }
                                    }
                                }

                                Text(modelMetadataLine(model))
                                    .font(.caption)
                                    .foregroundColor(.secondary)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                            }

                            Spacer()

                            // Actions: secondary actions live in an overflow menu so the
                            // row stays uncluttered and text never competes with controls.
                            HStack(spacing: 8) {
                                if repackingModelId == model.id {
                                    VStack(alignment: .trailing, spacing: 2) {
                                        ProgressView(value: repackProgress)
                                            .progressViewStyle(.linear)
                                            .frame(width: 80)
                                        Text(repackStatus)
                                            .font(.system(size: 9))
                                            .foregroundColor(.secondary)
                                            .lineLimit(1)
                                    }
                                } else {
                                    Menu {
                                        // A cloud model cannot be the launch
                                        // default: the next start would boot
                                        // with no local weights loaded.
                                        if !model.isCloudModel {
                                            Button {
                                                if isDefault {
                                                    localModelManager.setDefaultModel(id: nil)
                                                } else {
                                                    localModelManager.setDefaultModel(id: model.id)
                                                }
                                            } label: {
                                                Label(isDefault ? "Clear Default" : "Set as Default",
                                                      systemImage: isDefault ? "star.slash" : "star")
                                            }
                                        }

                                        // Model profiles bundle local engine
                                        // settings (JetSpec, expert caps) that
                                        // a cloud turn ignores; cloud sampling
                                        // stays editable in Generation.
                                        if !model.isCloudModel {
                                            Button {
                                                withAnimation(.easeInOut(duration: 0.2)) {
                                                    if selectedModelForProfiles == model.id {
                                                        selectedModelForProfiles = nil
                                                    } else {
                                                        selectedModelForProfiles = model.id
                                                        loadProfileDraft(modelId: model.id, type: inspectingProfileType)
                                                    }
                                                }
                                            } label: {
                                                Label(selectedModelForProfiles == model.id ? "Hide Profiles" : "Configure Profiles…",
                                                      systemImage: "slider.horizontal.3")
                                            }
                                        }

                                        if model.isMoE && !isFlashMoEPacked {
                                            Divider()
                                            Button {
                                                repackModel(model)
                                            } label: {
                                                Label("FlashMoE Repack", systemImage: "bolt.badge.automatic.fill")
                                            }
                                        }

                                        // A dense checkpoint has no routed experts
                                        // to repack around, and its per-token cost
                                        // is the whole weight set, so quantizing is
                                        // the only lever. Gated on the model row's
                                        // own label, which `LocalModelManager`
                                        // derives from the repack manifest.
                                        //
                                        // A directory that is ALREADY dense-repacked
                                        // still offers the OTHER format: Q8 -> Q4 is a
                                        // re-quantize from the checkpoint's own shards
                                        // (`repackDenseModel` parks the outgoing blob
                                        // first). Hiding both items, as this did, was
                                        // also what kept a stale manifest's label from
                                        // ever being repaired.
                                        if !model.isMoE, !isFlashMoEPacked {
                                            let denseLabel = model.quantization ?? ""
                                            let isDenseQ8 = denseLabel == DenseRepacker.Quantization.q8.displayName
                                            let isDenseQ4 = denseLabel == DenseRepacker.Quantization.q4.displayName
                                            if !isDenseQ8 || !isDenseQ4 {
                                                Divider()
                                                if !isDenseQ8 {
                                                    Button {
                                                        repackDenseModel(model, quantization: .q8)
                                                    } label: {
                                                        Label("Quantize to Q8", systemImage: "arrow.down.circle")
                                                    }
                                                }
                                                if !isDenseQ4 {
                                                    Button {
                                                        repackDenseModel(model, quantization: .q4)
                                                    } label: {
                                                        Label("Quantize to Q4", systemImage: "arrow.down.circle.fill")
                                                    }
                                                }
                                            }
                                        }
                                    } label: {
                                        Image(systemName: "ellipsis.circle")
                                            .font(.system(size: 15))
                                    }
                                    .menuStyle(.borderlessButton)
                                    .menuIndicator(.hidden)
                                    .fixedSize()
                                    .help("Model actions")
                                    .accessibilityLabel("Actions for \(model.displayName)")
                                }

                                if isCurrentActive {
                                    Label("Loaded", systemImage: "checkmark.circle.fill")
                                        .font(.system(size: 11, weight: .semibold))
                                        .foregroundColor(.green)
                                        .padding(.horizontal, 10)
                                        .padding(.vertical, 5)
                                        .background(Color.green.opacity(0.12))
                                        .clipShape(Capsule())
                                } else {
                                    Button {
                                        onLoadDiscoveredModel(model)
                                    } label: {
                                        Text("Load")
                                            .font(.system(size: 12, weight: .semibold))
                                    }
                                    .buttonStyle(.borderedProminent)
                                    .controlSize(.small)
                                }
                            }
                        }
                        if selectedModelForProfiles == model.id {
                            modelProfileEditorSection(for: model)
                                .transition(.opacity.combined(with: .move(edge: .top)))
                        }
                    }
                    .padding(12)
                    .background(Color.settingsCardFill)
                    .cornerRadius(10)
                    .overlay(
                        RoundedRectangle(cornerRadius: 10)
                            .stroke(Color.purple.opacity(selectedModelForProfiles == model.id ? 0.45 : (isCurrentActive ? 0.3 : 0.0)), lineWidth: selectedModelForProfiles == model.id ? 1.5 : 1)
                    )
                }
                }
            }

            SettingsCard(header: "Custom Paths & Fallbacks") {
                SettingsRow(
                    title: "Custom Folder or Safetensors File",
                    subtitle: "Load a model outside of Hugging Face cache (e.g. external SSD)"
                ) {
                    Button("Browse Folder / Index...", action: onSelectModel)
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                }

                SettingsRowDivider()

                SettingsRow(
                    title: "Custom Tokenizer (tokenizer.json)",
                    subtitle: tokenizer != nil ? "Tokenizer loaded and ready" : "No tokenizer loaded."
                ) {
                    Button(tokenizer == nil ? "Load tokenizer.json" : "Replace Tokenizer", action: onSelectTokenizer)
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                }

                SettingsRowDivider()

                SettingsRow(
                    title: "Metal GPU Acceleration",
                    subtitle: metalStatus
                ) {
                    if let device = MTLCreateSystemDefaultDevice() {
                        Text(device.name)
                            .font(.system(size: 13))
                            .foregroundStyle(.secondary)
                    }
                }
            }
        }
    }

    // MARK: - Tab 2: Generation & Sampler
    private var generationSettingsSection: some View {
        VStack(alignment: .leading, spacing: 18) {
            // Active Profile Banner
            let currentModelIdentifier = activeModelPath ?? modelConfig?.modelType ?? localModelManager.defaultModelId
            let modelDisplayText: String = {
                if let path = activeModelPath,
                   let model = localModelManager.discoveredModels.first(where: { $0.snapshotPath == path || $0.weightsEntryPath == path }) {
                    return model.displayName
                } else if let modelType = modelConfig?.modelType {
                    return modelType
                } else {
                    return detectedArchitecture.rawValue
                }
            }()

            SettingsCard {
                SettingsRow(
                    title: "Active Profile: \(activeProfile.profileDisplayName(for: currentModelIdentifier))",
                    subtitle: "\(modelDisplayText), \(activeProfile.description(for: currentModelIdentifier))",
                    icon: activeProfile.icon,
                    iconTint: .purple
                ) {
                    HStack(spacing: 8) {
                        Picker("Profile", selection: $activeProfile) {
                            ForEach(ModelProfileType.allCases) { profile in
                                Text(profile.rawValue).tag(profile)
                            }
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .frame(width: 190)
                        .onChange(of: activeProfile) { newProfile in
                            let modelKey = activeModelPath ?? localModelManager.defaultModelId
                            let settings = profileManager.getProfile(for: modelKey, type: newProfile)
                            temperature = settings.temperature
                            topP = settings.topP
                            minP = settings.minP
                            topK = settings.topK
                            repetitionPenalty = settings.repetitionPenalty
                            presencePenalty = settings.presencePenalty
                            maxNewTokens = settings.maxNewTokens
                            systemPrompt = ModelConfig.resolvedSystemPrompt(
                                profilePrompt: settings.systemPrompt,
                                isCustomized: settings.promptIsCustomized(type: newProfile, modelName: modelKey)
                            )
                            jetSpecEnabled = settings.jetSpecEnabled
                            jetSpecMaxDepth = settings.jetSpecMaxDepth
                            jetSpecBranchingFactor = settings.jetSpecBranchingFactor
                            jetSpecMaxExpertCap = settings.jetSpecMaxExpertCap
                            profileManager.setActiveProfile(for: modelKey, type: newProfile)
                        }

                        Button(action: {
                            // The active model's OWN id/path pair, not the raw
                            // window path passed as a name: `defaultFor`'s
                            // family gate reads the name, and a snapshot path
                            // only matches by accident of its directory name.
                            // Same pair the System Prompt card's "Reset to
                            // Default" uses.
                            let activeModel = activeGenerationModel()
                            saveCurrentGenerationToProfile(
                                modelId: activeModel?.id ?? activeModelPath ?? localModelManager.defaultModelId,
                                modelPath: activeModel?.snapshotPath ?? activeModelPath
                            )
                        }) {
                            Label("Save", systemImage: "square.and.arrow.down")
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .help("Save the current generation settings to the \(activeProfile.rawValue) profile")
                    }
                }
            }

            SettingsCard(header: "Sampling") {
                samplingSliderRow(
                    "Temperature",
                    subtitle: "Controls randomness. Lower values are more focused and deterministic.",
                    value: doubleBinding($temperature), range: 0.0...2.0, step: 0.05
                )

                SettingsRowDivider()

                samplingSliderRow(
                    "Top-P (Nucleus)",
                    subtitle: "Samples from the smallest set of tokens whose probabilities add up to P.",
                    value: doubleBinding($topP), range: 0.0...1.0, step: 0.05
                )

                SettingsRowDivider()

                samplingSliderRow(
                    "Min-P (Confidence)",
                    subtitle: "Ignores tokens below this fraction of the most likely token's probability.",
                    value: doubleBinding($minP), range: 0.0...0.5, step: 0.01
                )

                SettingsRowDivider()

                samplingSliderRow(
                    "Top-K",
                    subtitle: "Restricts sampling to the K most likely tokens.",
                    value: doubleBinding($topK), range: 1...100, step: 1, digits: 0
                )

                SettingsRowDivider()

                samplingSliderRow(
                    "Repetition Penalty",
                    subtitle: "Downweights tokens that have already appeared. 1.00 disables the penalty.",
                    value: doubleBinding($repetitionPenalty), range: 1.0...2.0, step: 0.05
                )

                SettingsRowDivider()

                samplingSliderRow(
                    "Presence Penalty",
                    subtitle: "Penalizes any token already present to steer toward new topics.",
                    value: doubleBinding($presencePenalty), range: 0.0...2.0, step: 0.05
                )

                SettingsRowDivider()

                // Max Output Tokens: slider, editable field, and quick presets.
                //
                // The ceiling is OPTIONAL, and the unresolved state draws a
                // disabled control rather than a range with a guessed bound: a
                // cloud model's ceiling is a fraction of a hand-typed window, so
                // a placeholder number would either forbid a value the backend
                // accepts or invite one it refuses. `SettingsValueSlider` clamps
                // whatever it is handed on the first edit, so a range invented
                // here is a range the user cannot leave.
                let ceiling = activeModelCeilingRows
                SettingsRow(
                    title: "Max Output Tokens",
                    subtitle: "Hard cap on tokens generated per response. \(ceilingExplanation(for: activeGenerationModel()))"
                ) {
                    if let ceiling {
                        // Step 32 is a dragging convenience, not the resolution
                        // of the setting: a cloud ceiling can be any fraction of
                        // a window (a 1,024-token window allows 205) and a
                        // profile can hold a value this model's slider cannot
                        // reach. Those are entered in the field or taken from the
                        // presets below, both of which are exact.
                        SettingsValueSlider(
                            label: "Max Output Tokens",
                            value: doubleBinding($maxNewTokens),
                            range: maxTokenSliderRange(upTo: ceiling),
                            step: 32,
                            fractionDigits: 0,
                            fieldWidth: 72
                        )
                    } else {
                        HStack(spacing: 8) {
                            ProgressView()
                                .controlSize(.small)
                            Text("Resolving this model's ceiling…")
                                .font(.system(size: 11))
                                .foregroundStyle(.secondary)
                        }
                    }
                }

                if let ceiling {
                    // The stored value can legitimately exceed the ceiling being
                    // shown: a profile is per-model and a cloud window can be
                    // lowered after a value was saved against it. No backend
                    // SENDS the stored number once it is above the ceiling — a
                    // cloud turn's budget goes through `replyBudget` and a local
                    // turn's allocation is lowered by `turnFit` — so the note
                    // explains which of the two happens rather than promising
                    // the value is honoured, which is the same treatment the
                    // profile editor gives the same case.
                    if maxNewTokens > ceiling {
                        HStack(alignment: .top, spacing: 6) {
                            Image(systemName: "exclamationmark.triangle.fill")
                                .font(.system(size: 9))
                                .foregroundColor(.orange)
                            Text("\(maxOutputOverCeilingExplanation(savedTokens: maxNewTokens, ceiling: ceiling, for: activeGenerationModel(), fallbackAddress: activeGenerationAddress)) Editing this control rewrites the saved value.")
                                .font(.system(size: 9))
                                .foregroundColor(.orange)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        .padding(.leading, 2)
                        .padding(.bottom, 2)
                    }

                    HStack(spacing: 6) {
                        Text("Presets")
                            .font(.system(size: 11))
                            .foregroundStyle(.secondary)

                        ForEach(maxTokenPresets(upTo: ceiling), id: \.self) { preset in
                            Button("\(preset)") {
                                maxNewTokens = preset
                            }
                            .buttonStyle(.plain)
                            .font(.system(size: 10.5, weight: maxNewTokens == preset ? .bold : .regular, design: .monospaced))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2.5)
                            .background(maxNewTokens == preset ? Color.purple.opacity(0.18) : Color.secondary.opacity(0.08))
                            .foregroundColor(maxNewTokens == preset ? .purple : .primary)
                            .cornerRadius(4)
                        }
                    }
                    .padding(.vertical, 4)
                }
            }

            // JetSpec Causal Speculative Tree Acceleration
            SettingsCard(header: "JetSpec Speculative Tree Acceleration") {
                    SettingsRow(
                        title: "Enable JetSpec",
                        subtitle: "Parallel tree drafting with dynamic MoE budget pruning for standard attention models. Gated DeltaNet recurrent models (like Ornith 1.5) and disk-streamed models use optimized direct execution automatically.",
                        icon: "arrow.triangle.branch",
                        iconTint: .purple
                    ) {
                        Toggle("Enable JetSpec", isOn: $jetSpecEnabled)
                            .toggleStyle(.switch)
                            .labelsHidden()
                    }

                    if jetSpecEnabled {
                        SettingsRowDivider()

                        samplingSliderRow(
                            "Max Tree Depth",
                            subtitle: "How far ahead the tree drafts tokens before verification.",
                            value: doubleBinding($jetSpecMaxDepth), range: 1...5, step: 1, digits: 0
                        )

                        SettingsRowDivider()

                        samplingSliderRow(
                            "Branching Factor",
                            subtitle: "Candidate continuations explored per tree node.",
                            value: doubleBinding($jetSpecBranchingFactor), range: 1...4, step: 1, digits: 0
                        )

                        SettingsRowDivider()

                        samplingSliderRow(
                            "Max Expert Cap",
                            subtitle: "Upper bound on MoE experts evaluated per drafted token.",
                            value: doubleBinding($jetSpecMaxExpertCap), range: 2...16, step: 1, digits: 0
                        )
                    }
            }

            // System Prompt Editor & Conjunction Combination
            SettingsCard(header: "System Prompt", spacing: 8) {
                    HStack {
                        Text("User Default System Prompt")
                            .font(.subheadline)
                            .fontWeight(.semibold)

                        Spacer()

                        if isPromptSavedFeedback {
                            HStack(spacing: 4) {
                                Image(systemName: "checkmark.circle.fill")
                                    .foregroundColor(.green)
                                Text("Saved as Default!")
                                    .foregroundColor(.green)
                            }
                            .font(.caption2)
                            .transition(.opacity)
                        }

                        Button("Reset to Default") {
                            // The prompt the app applies when the profile is on
                            // its shipped prompt: the saved user default when
                            // one exists, the shipped prompt otherwise. It used
                            // to fall back to the generic "You are a helpful AI
                            // assistant." even with nothing saved — not a
                            // shipped prompt — so pressing the banner's Save
                            // afterwards stored that fallback into the profile
                            // as a "customization".
                            // The active model's OWN id/path pair, not the raw
                            // window path passed as a name: `defaultFor`'s
                            // family gate reads the name, and a snapshot path
                            // only matches by accident of its directory name.
                            let activeModel = activeGenerationModel()
                            let shipped = ModelConfig.shippedProfilePrompt(
                                type: activeProfile,
                                modelName: activeModel?.id ?? activeModelPath ?? localModelManager.defaultModelId,
                                modelPath: activeModel?.snapshotPath ?? activeModelPath
                            )
                            systemPrompt = ModelConfig.resolvedSystemPrompt(
                                profilePrompt: shipped,
                                isCustomized: false
                            )
                        }
                        .buttonStyle(.plain)
                        .font(.caption2)
                        .foregroundColor(.secondary)

                        Button("Save as Default") {
                            ModelConfig.setUserDefaultSystemPrompt(systemPrompt)
                            withAnimation {
                                isPromptSavedFeedback = true
                            }
                            DispatchQueue.main.asyncAfter(deadline: .now() + 2.0) {
                                withAnimation {
                                    isPromptSavedFeedback = false
                                }
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                    }

                    TextEditor(text: $systemPrompt)
                        .font(.system(.caption, design: .monospaced))
                        .frame(height: 75)
                        .padding(6)
                        .background(Color.settingsPaneBackground)
                        .cornerRadius(8)
                        .overlay(
                            RoundedRectangle(cornerRadius: 8)
                                .stroke(Color.primary.opacity(0.1), lineWidth: 1)
                        )

                    // Active Model Required Instruct Prompt Callout
                    let requiredPrompt = ModelConfig.resolveRequiredSystemPrompt(
                        config: modelConfig,
                        summary: summary,
                        modelName: summary != nil ? (modelConfig?.modelType ?? detectedArchitecture.shortName) : nil,
                        modelPath: activeModelPath
                    )
                    if !requiredPrompt.isEmpty {
                        VStack(alignment: .leading, spacing: 5) {
                            HStack(spacing: 5) {
                                Image(systemName: "shield.lefthalf.filled")
                                    .font(.system(size: 11))
                                    .foregroundColor(.indigo)
                                Text("Active Model Required Instruct Prompt:")
                                    .font(.caption)
                                    .fontWeight(.bold)
                                    .foregroundColor(.indigo)
                            }

                            Text(requiredPrompt)
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundColor(.primary.opacity(0.85))
                                .padding(8)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(Color.indigo.opacity(0.08))
                                .cornerRadius(6)

                            Text("ℹ️ DynaMoE automatically sends this required prompt in conjunction (combined) with your user prompt above.")
                                .font(.caption2)
                                .foregroundColor(.secondary)
                        }
                        .padding(.top, 2)
                    } else {
                        Text("This prompt is used as the default personality and instructions for all conversations.")
                            .font(.caption2)
                            .foregroundColor(.secondary)
                    }
            }
        }
    }

    // MARK: - Tab 3: Memory & Working Set
    private var memorySettingsSection: some View {
        VStack(alignment: .leading, spacing: 18) {
            SettingsCard(
                header: "Execution",
                footer: "FP16 (Half) cuts KV-cache memory by 50% with ~2x memory bandwidth during autoregressive GQA decoding. FP8 cuts memory footprint by 75% for ultra-long context windows."
            ) {
                SettingsRow(
                    title: "Memory Execution Mode",
                    subtitle: "How model weights are loaded: fully resident in RAM, or streamed from SSD on demand."
                ) {
                    Picker("Mode", selection: $memoryExecutionMode) {
                        ForEach(MemoryExecutionMode.allCases) { mode in
                            Text(mode.rawValue).tag(mode)
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .fixedSize()
                }

                SettingsRowDivider()

                SettingsRow(
                    title: "RAM Working Set Budget",
                    subtitle: "Maximum resident working set before expert weights are evicted."
                ) {
                    Picker("Budget", selection: $memoryBudgetMode) {
                        ForEach(MemoryBudgetMode.allCases) { mode in
                            Text(mode.rawValue).tag(mode)
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .fixedSize()
                }

                SettingsRowDivider()

                SettingsRow(
                    title: "KV-Cache Precision",
                    subtitle: "Numeric precision used for the attention key/value history."
                ) {
                    HStack(spacing: 8) {
                        SettingsStatusBadge(
                            text: kvCachePrecision == .fp8 ? "75% VRAM Reduction" : (kvCachePrecision == .fp16 ? "50% VRAM Reduction" : "Full Precision"),
                            tint: .indigo
                        )
                        Picker("KV Precision", selection: $kvCachePrecision) {
                            ForEach(KVCachePrecision.allCases) { prec in
                                Text(prec.rawValue).tag(prec)
                            }
                        }
                        .pickerStyle(.menu)
                        .labelsHidden()
                    }
                }
                // Also gated on a loaded model: `detectedArchitecture` is set on
                // a successful load and never reset, so after an unload this
                // row used to stay on screen (and during a load it named the
                // previous model).
                if summary != nil, detectedArchitecture == .inkling2Mini {
                    SettingsRowDivider()

                    SettingsRow(
                        title: "Inkling 2 KV Format",
                        subtitle: "How Inkling 2 holds its attention key/value history. INT8 stores one byte per element plus a per-head scale: what makes a long conversation fit on this machine, and the faster form once the context is long (57 ms a position against 60 at 32K). Both forms batch their prefill."
                    ) {
                        HStack(spacing: 8) {
                            SettingsStatusBadge(
                                text: inklingKVStorage == .int8 ? "75% KV Reduction" : "Full Precision",
                                tint: .indigo
                            )
                            Picker("Inkling KV Format", selection: $inklingKVStorage) {
                                Text("FP32").tag(Inkling2KVStorage.float32)
                                Text("INT8").tag(Inkling2KVStorage.int8)
                            }
                            .pickerStyle(.menu)
                            .labelsHidden()
                        }
                    }
                }
            }

            // Speculative Prefetching & Layer Lookahead
            SettingsCard(header: "Speculative Prefetching") {
                SettingsRow(
                    title: "MoE Expert & Layer Prefetching",
                    subtitle: "Asynchronously warms next-layer backbone weights and predicted expert slices in the background before GPU execution."
                ) {
                    Toggle("MoE Expert & Layer Prefetching", isOn: $speculativePrefetchEnabled)
                        .toggleStyle(.switch)
                        .labelsHidden()
                }

                if speculativePrefetchEnabled {
                    SettingsRowDivider()

                    SettingsRow(
                        title: "Lookahead Depth",
                        subtitle: "How many layers ahead the prefetcher should warm."
                    ) {
                        Picker("Lookahead", selection: $prefetchLookaheadDepth) {
                            Text("1 Layer").tag(1)
                            Text("2 Layers").tag(2)
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .fixedSize()
                    }
                }
            }

            // Telemetry Metrics Grid
            SettingsCard(header: "Live Diagnostics") {
                HStack(alignment: .top, spacing: 24) {
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 3) {
                            Text("DYNAMOE MEMORY")
                                .font(.system(size: 9, weight: .semibold))
                                .foregroundStyle(.secondary)
                            Image(systemName: "info.circle")
                                .font(.system(size: 8))
                                .foregroundStyle(.secondary)
                        }
                        Text(String(format: "%.2f GB", WorkingSetManager.shared.attributedMemoryGB))
                            .font(.system(size: 14, weight: .semibold, design: .monospaced))
                            .foregroundStyle(.indigo)
                        Text(String(format: "Footprint: %.2f GB · Cache: %.2f GB", getActivityMonitorFootprintGB(), WorkingSetManager.shared.residentShardBytesGB))
                            .font(.system(size: 9, design: .monospaced))
                            .foregroundStyle(.tertiary)
                    }
                    .help(String(format: "DynaMoE memory: %.2f GB total\nProcess footprint (Activity Monitor): %.2f GB\nWeight pages in the Unified Memory Cache: %.2f GB (reclaimable)\nResident pages (RSIZE): %.2f GB\n\nTotal = the Darwin footprint (dirty heap, compressed memory, IOKit/GPU — including the FlashMoE pinned backbone) plus the clean file-backed model weights Darwin's Unified Memory Buffer Cache holds for the process. Activity Monitor's 'Memory' column excludes those clean pages. The cache share is reclaimable under memory pressure; the footprint is not.", WorkingSetManager.shared.attributedMemoryGB, getActivityMonitorFootprintGB(), WorkingSetManager.shared.residentShardBytesGB, currentRssGB))

                    VStack(alignment: .leading, spacing: 3) {
                        Text("RESIDENT EXPERTS")
                            .font(.system(size: 9, weight: .semibold))
                            .foregroundStyle(.secondary)
                        Text("\(residentExpertCount) / \(totalExpertCount)")
                            .font(.system(size: 14, weight: .semibold, design: .monospaced))
                    }

                    VStack(alignment: .leading, spacing: 3) {
                        Text("CACHE HIT RATE")
                            .font(.system(size: 9, weight: .semibold))
                            .foregroundStyle(.secondary)
                        Text(String(format: "%.1f%%", cacheHitRate))
                            .font(.system(size: 14, weight: .semibold, design: .monospaced))
                            .foregroundStyle(.green)
                    }

                    VStack(alignment: .leading, spacing: 3) {
                        Text("PREFETCH EFFICIENCY")
                            .font(.system(size: 9, weight: .semibold))
                            .foregroundStyle(.secondary)
                        Text(String(format: "%.1f%%", prefetchEfficiency))
                            .font(.system(size: 14, weight: .semibold, design: .monospaced))
                            .foregroundStyle(.purple)
                    }

                    Spacer()
                }
                .padding(.vertical, 10)

                SettingsRowDivider()

                // Cache Actions
                HStack(spacing: 10) {
                    Button(action: onFlushCache) {
                        Label("Flush Expert Cache", systemImage: "trash")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Button(action: onPreFaultAll) {
                        Label("Pre-Fault All Weights into RAM", systemImage: "bolt.fill")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
                .padding(.vertical, 8)
            }
        }
    }

    // MARK: - Tab 4: Agent & Tool Execution Suite
    private var agentSettingsSection: some View {
        VStack(alignment: .leading, spacing: 18) {
            SettingsCard(header: "Agent Tools") {
                SettingsRow(
                    title: "Enable Agent Tools by Default",
                    subtitle: "Equips models with shell execution, file reading/writing, and semantic search via ChatML <tool_call> tags.",
                    icon: "terminal.fill"
                ) {
                    Toggle("Enable Agent Tools by Default", isOn: $isAgentToolsGloballyEnabled)
                        .toggleStyle(.switch)
                        .labelsHidden()
                        .onChange(of: isAgentToolsGloballyEnabled) { _, _ in
                            // MCP tools are pointless without the agent, so the
                            // servers are reconciled against this switch too.
                            Task { await MCPManager.shared.apply() }
                        }
                }

                SettingsRowDivider()

                SettingsRow(
                    title: "Agent Turbo Mode (Auto-Approve)",
                    subtitle: "When enabled, file writes, edits, and shell commands execute automatically without individual authorization prompts (similar to Antigravity). When disabled, actions require explicit approval.",
                    icon: "bolt.fill",
                    iconTint: .orange
                ) {
                    Toggle("Agent Turbo Mode (Auto-Approve)", isOn: $isTurboModeEnabled)
                        .toggleStyle(.switch)
                        .labelsHidden()
                }

                SettingsRowDivider()

                SettingsRow(
                    title: "Grammar-Constrained Tool Sampling",
                    subtitle: "Dynamically sets disallowed token logits to -Float.infinity during tool calls, mathematically preventing syntax and schema errors.",
                    icon: "checkmark.shield.fill",
                    iconTint: .green
                ) {
                    Toggle("Grammar-Constrained Tool Sampling", isOn: $isGrammarMaskingEnabled)
                        .toggleStyle(.switch)
                        .labelsHidden()
                }
            }

            // Working Directory Picker
            SettingsCard(header: "Workspace") {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Default Agent Working Directory (CWD)")
                        .font(.system(size: 13, weight: .medium))
                    Text("Commands like zsh, find, and ripgrep run relative to this base directory. New chats start here and each chat can pick its own folder from the composer's workspace pill.")
                        .font(.caption)
                        .foregroundColor(.secondary)

                    HStack(spacing: 8) {
                        Image(systemName: "folder.fill")
                            .foregroundColor(agentWorkingDirectory.isEmpty ? .secondary : .accentColor)
                        if agentWorkingDirectory.isEmpty {
                            Text("No workspace selected (click Browse to choose your project folder)")
                                .font(.system(size: 12))
                                .foregroundColor(.secondary)
                                .italic()
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 6)
                                .background(Color.secondary.opacity(0.06))
                                .cornerRadius(6)
                        } else {
                            Text(agentWorkingDirectory)
                                .font(.system(size: 12, design: .monospaced))
                                .foregroundColor(.primary)
                                .lineLimit(1)
                                .truncationMode(.middle)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 6)
                                .background(Color.secondary.opacity(0.06))
                                .cornerRadius(6)
                        }

                        Button("Browse...") {
                            let panel = NSOpenPanel()
                            panel.canChooseFiles = false
                            panel.canChooseDirectories = true
                            panel.allowsMultipleSelection = false
                            panel.canCreateDirectories = true
                            panel.prompt = "Select Workspace"
                            if panel.runModal() == .OK, let url = panel.url {
                                agentWorkingDirectory = url.path
                            }
                        }
                        .buttonStyle(.bordered)

                        if !agentWorkingDirectory.isEmpty {
                            Button("Reset") {
                                agentWorkingDirectory = ""
                            }
                            .buttonStyle(.borderless)
                            .foregroundColor(.secondary)
                        }
                    }
                }

                SettingsRowDivider()

                SettingsRow(
                    title: "Show the Open Pull Request in the Toolbar",
                    subtitle: "Runs gh pr list for the checked-out branch, using the GitHub credentials gh stores in ~/.config/gh. Turn off to keep the branch chip only and never spawn gh.",
                    icon: "arrow.triangle.pull",
                    iconTint: .purple
                ) {
                    Toggle("Show the Open Pull Request in the Toolbar", isOn: $gitPullRequestLookup)
                        .toggleStyle(.switch)
                        .labelsHidden()
                }
            }

            // Output Length Slider
            SettingsCard(header: "Limits") {
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Max Tool Output (tokens)")
                                .font(.system(size: 13))
                            Text("Token budget per tool result. Observations are rendered as plain text and truncated head/tail at line boundaries.")
                                .font(.system(size: 11))
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        Text("\(maxToolOutputLength) tokens")
                            .font(.system(size: 12, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    Slider(value: Binding(
                        get: { Double(maxToolOutputLength) },
                        set: { maxToolOutputLength = Int($0) }
                    ), in: 1000...16000, step: 500)
                    .accessibilityLabel("Max Tool Output (tokens)")
                }
                .padding(.vertical, 8)

                SettingsRowDivider()

                // Max Agent Iteration Steps
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Max Multi-Step Agent Iterations")
                                .font(.system(size: 13))
                            Text("Maximum number of reasoning and tool execution turns per user prompt.")
                                .font(.system(size: 11))
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        if let cap = agentStepCap {
                            Text(AgentStepBudget.statusLabel(cap: cap))
                                .font(.system(size: 12, design: .monospaced))
                                .foregroundStyle(.secondary)
                        }
                        Toggle("No limit", isOn: $isMaxAgentStepsUnlimited)
                            .toggleStyle(.switch)
                            .controlSize(.small)
                            .accessibilityLabel("No Limit for Max Multi-Step Agent Iterations")
                    }
                    Slider(value: Binding(
                        get: { Double(max(1, maxAgentSteps)) },
                        set: { maxAgentSteps = Int($0) }
                    ), in: 1...100, step: 1)
                    .disabled(isMaxAgentStepsUnlimited)
                    .opacity(isMaxAgentStepsUnlimited ? 0.4 : 1.0)
                    .accessibilityLabel("Max Multi-Step Agent Iterations")

                    if isMaxAgentStepsUnlimited {
                        Text("The run is bounded only by the model calling complete, a tool loop guard (a failed-call streak, a repeated failing call, or the search budget), the model's context limit (the KV budget for local weights, the context window for a cloud provider), or Stop. Each extra step adds an assistant message to the transcript and grows the prompt.")
                            .font(.system(size: 11))
                            .foregroundStyle(.orange)
                            .fixedSize(horizontal: false, vertical: true)
                    } else if maxAgentSteps > 40 {
                        Text("Past about 40 steps a local model usually runs out of KV budget first, so the run stops with a capacity error rather than the step limit.")
                            .font(.system(size: 11))
                            .foregroundStyle(.orange)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .padding(.vertical, 8)
            }

            // Web Search Engine Configuration
            SettingsCard(header: "Web Search", spacing: 10) {
                HStack {
                    Image(systemName: "globe")
                        .foregroundColor(.blue)
                    Text("Web Search Engine")
                        .font(.subheadline)
                        .fontWeight(.semibold)
                    Spacer()
                    let isChromeAvailable = HeadlessChromeSearchEngine.shared.resolveBinaryPath() != nil
                    let activeEngineName: String = {
                        if !braveApiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                            return "Brave Search API"
                        } else if isChromeAvailable {
                            return "Headless Chrome (Active Local Engine)"
                        } else {
                            return "Chrome Not Detected"
                        }
                    }()
                    Text(activeEngineName)
                        .font(.caption)
                        .fontWeight(.medium)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(!braveApiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? Color.orange.opacity(0.12) : (isChromeAvailable ? Color.green.opacity(0.12) : Color.red.opacity(0.12)))
                        .foregroundColor(!braveApiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? .orange : (isChromeAvailable ? .green : .red))
                        .cornerRadius(6)
                }

                if let detectedPath = HeadlessChromeSearchEngine.shared.resolveBinaryPath() {
                    HStack(spacing: 6) {
                        Image(systemName: "checkmark.circle.fill")
                            .foregroundColor(.green)
                            .font(.system(size: 11))
                        Text("Detected browser: \(detectedPath)")
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundColor(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                } else {
                    HStack(spacing: 6) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .foregroundColor(.orange)
                            .font(.system(size: 11))
                        Text("Chrome, Chromium, Brave, or Edge not found in standard paths. Specify custom binary below.")
                            .font(.system(size: 10.5))
                            .foregroundColor(.orange)
                    }
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text("Custom Chrome / Chromium Binary Path (Optional)")
                        .font(.system(size: 12, weight: .medium))
                    TextField("Default: /Applications/Google Chrome.app/Contents/MacOS/Google Chrome", text: $customChromeBinaryPath)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 11, design: .monospaced))
                    Text("Local Headless Chrome executes with modern sandboxing (--headless=new --dump-dom) for live web search and JavaScript Single-Page App rendering with zero API keys.")
                        .font(.system(size: 10.5))
                        .foregroundColor(.secondary)
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text("Brave Search API Key (Optional Override)")
                        .font(.system(size: 12, weight: .medium))
                    SecureField("Paste Brave Search API token (e.g. BSA...)", text: $braveApiKey)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 11, design: .monospaced))

                    Text("Optionally provide a Brave Search API key if you prefer remote JSON queries over local headless browser execution.")
                        .font(.system(size: 10.5))
                        .foregroundColor(.secondary)
                }
            }

            // Semantic Codebase Indexing & Local RAG Configuration
            SettingsCard(header: "Codebase Indexing", spacing: 10) {
                HStack {
                    Image(systemName: "sparkle.magnifyingglass")
                        .foregroundColor(.purple)
                    Text("Semantic Codebase Indexing (Metal RAG)")
                        .font(.subheadline)
                        .fontWeight(.semibold)
                    Spacer()
                    if indexer.isIndexing {
                        HStack(spacing: 6) {
                            ProgressView()
                                .controlSize(.small)
                            Text("Indexing...")
                                .font(.caption)
                                .foregroundColor(.purple)
                        }
                    } else {
                        Text(indexer.indexedChunkCount > 0 ? "\(indexer.indexedChunkCount) Chunks" : "Not Indexed")
                            .font(.caption)
                            .fontWeight(.medium)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(indexer.indexedChunkCount > 0 ? Color.purple.opacity(0.12) : Color.secondary.opacity(0.12))
                            .foregroundColor(indexer.indexedChunkCount > 0 ? .purple : .secondary)
                            .cornerRadius(6)
                    }
                }

                VStack(alignment: .leading, spacing: 8) {
                    Text(indexer.statusMessage)
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundColor(.secondary)

                    if indexer.isIndexing {
                        ProgressView(value: indexer.indexingProgress, total: 1.0)
                            .progressViewStyle(.linear)
                            .tint(.purple)
                    }

                    HStack(spacing: 10) {
                        Button(action: {
                            if agentWorkingDirectory.isEmpty {
                                let panel = NSOpenPanel()
                                panel.canChooseFiles = false
                                panel.canChooseDirectories = true
                                panel.allowsMultipleSelection = false
                                panel.canCreateDirectories = true
                                panel.prompt = "Choose Project"
                                panel.message = "Select your project root folder to index for Local RAG"
                                if panel.runModal() == .OK, let url = panel.url {
                                    agentWorkingDirectory = url.path
                                    indexer.indexWorkspace(url: url, forceRebuild: true)
                                }
                            } else {
                                let targetUrl = URL(fileURLWithPath: agentWorkingDirectory)
                                indexer.indexWorkspace(url: targetUrl, forceRebuild: true)
                            }
                        }) {
                            Label(
                                agentWorkingDirectory.isEmpty ? "Choose & Index Project..." : (indexer.indexedChunkCount > 0 ? "Re-index Workspace" : "Index Workspace Now"),
                                systemImage: agentWorkingDirectory.isEmpty ? "folder.badge.plus" : "arrow.clockwise"
                            )
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.purple)
                        .disabled(indexer.isIndexing)

                        if indexer.isIndexing {
                            Button("Cancel", role: .cancel) {
                                indexer.cancelIndexing()
                            }
                            .buttonStyle(.bordered)
                        }

                        Text("Apple Silicon GPU Cosine Similarity + BM25 Hybrid Rank")
                            .font(.system(size: 10.5))
                            .foregroundColor(.secondary)
                    }
                }
            }

            // Subagent & Multi-Agent Delegation Card
            SettingsCard(header: "Subagents", spacing: 10) {
                HStack(spacing: 8) {
                    Image(systemName: "square.2.layers.3d")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundColor(.purple)
                    Text("Multi-Agent Task Orchestration (spawn_subagent)")
                        .font(.subheadline)
                        .fontWeight(.semibold)
                    Spacer()

                    Button(action: {
                        subagentManager.isDrawerOpen.toggle()
                    }) {
                        HStack(spacing: 4) {
                            Image(systemName: "sidebar.trailing")
                            Text(subagentManager.isDrawerOpen ? "Close Inspector" : "Open Inspector")
                        }
                        .font(.system(size: 11, weight: .medium))
                    }
                    .buttonStyle(.bordered)
                }

                // The master switch. Enforced in
                // `AgentHarness.toolUnavailableReason`, which every consumer
                // (prompt, cloud tools array, grammar mask, discovery, load
                // and execution) already reads, so this only has to reconcile
                // the loaded set for the flip.
                Toggle("Enable background subagents", isOn: $subagentsEnabled)
                    .toggleStyle(.switch)
                    .controlSize(.small)
                    .font(.system(size: 12, weight: .medium))
                    .onChange(of: subagentsEnabled) { _, enabled in
                        AgentHarness.shared.applySubagentsAvailability(enabled: enabled)
                    }

                Text(subagentsEnabled
                     ? "Delegation is on. The coordinator can discover and load the four delegation tools; runs are listed in the Inspector and survive relaunch."
                     : "Delegation is off. The four delegation tools are withheld from discovery, loading and calls, and the coordinator prompt carries no delegation duties. The apply tool stays available to land a run that finished after the switch went off; reports and history stay in the Inspector.")
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
                    .fixedSize(horizontal: false, vertical: true)

                HStack(spacing: 12) {
                    HStack(spacing: 4) {
                        Circle()
                            .fill(subagentManager.activeSubagentsCount > 0 ? Color.blue : Color.secondary.opacity(0.4))
                            .frame(width: 8, height: 8)
                        Text("\(subagentManager.activeSubagentsCount) Active Subagents")
                            .font(.system(size: 11, weight: .medium))
                            .foregroundColor(.primary)
                    }

                    Text("•")
                        .foregroundColor(.secondary.opacity(0.5))

                    Text("Total Spawned: \(subagentManager.subagents.count)")
                        .font(.system(size: 11))
                        .foregroundColor(.secondary)
                }

                Divider()

                // These only describe how a delegated run would work, so they
                // are inert while the feature is off. Values are preserved
                // rather than reset: flipping the switch back on restores the
                // operator's configuration.
                subagentDelegationSettings
                    .disabled(!subagentsEnabled)
                    .opacity(subagentsEnabled ? 1.0 : 0.55)

                // Retention and notifications are not delegation knobs: a run
                // live when the switch goes off still finishes, still reports,
                // and its record stays readable. Keep them live while the
                // controls above are inert.
                subagentHistorySettings
            }

            // Skills: user-authored procedure documents (SKILL.md) advertised
            // by name and loaded on demand.
            SkillsSettingsSection()

            // Model Context Protocol servers (external tool integrations)
            MCPSettingsSection()

            // Credentials an earlier version left in the login keychain
            KeychainMigrationSettingsSection()

            // Deep Developer Tooling (Native Git & SourceKit-LSP) Card
            SettingsCard(header: "Developer Tooling", spacing: 10) {
                HStack(spacing: 8) {
                    Image(systemName: "point.topleft.down.curvedto.point.bottomright.up")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundColor(.teal)
                    Text("Deep Developer Tooling (Git & Code Intelligence)")
                        .font(.subheadline)
                        .fontWeight(.semibold)
                    Spacer()

                    Text("IDE Grade")
                        .font(.system(size: 10, weight: .bold))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.teal.opacity(0.15))
                        .foregroundColor(.teal)
                        .cornerRadius(4)
                }

                Text("Direct git version control (status, diff, commit with safety rails), AST & SourceKit code intelligence (find_symbol_definition, find_references), and automatic self-healing compiler feedback on file edits.")
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)

                HStack(spacing: 12) {
                    Label("Git Safety Rails Active", systemImage: "shield.lefthalf.filled")
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundColor(.teal)
                    Text("•")
                        .foregroundColor(.secondary.opacity(0.5))
                    Label("Compiler Self-Healing Loop", systemImage: "stethoscope")
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundColor(.indigo)
                }
            }

            // Live Model Dogfooding & Benchmarking Card
            SettingsCard(header: "Dogfooding & Benchmarking", spacing: 10) {
                HStack(spacing: 8) {
                    Image(systemName: "gauge.with.dots.needle.bottom.50percent")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundColor(.purple)
                    Text("Live Model Dogfooding & Multi-Turn Benchmark")
                        .font(.subheadline)
                        .fontWeight(.semibold)
                    Spacer()
                }

                Text("Validates real-world speedups from KV-cache prefix pinning, measures exact tokens/sec across multi-step developer tool turns, and exercises Turbo Mode compiler self-healing.")
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)

                HStack(spacing: 12) {
                    Button(action: {
                        Task {
                            let modelName = localModelManager.discoveredModels.first(where: { $0.snapshotPath == activeModelPath })?.displayName ?? "Ornith-1.5-35B-A3B-FP8"
                            dogfoodErrorMessage = nil
                            do {
                                _ = try await dogfoodRunner.runBenchmark(modelName: modelName)
                            } catch {
                                dogfoodErrorMessage = error.localizedDescription
                            }
                        }
                    }) {
                        HStack(spacing: 6) {
                            if dogfoodRunner.isRunning {
                                ProgressView()
                                    .controlSize(.small)
                                Text("Running Turn \(dogfoodRunner.currentTurn)/3...")
                            } else {
                                Image(systemName: "play.circle.fill")
                                Text("Run Dogfood Benchmark")
                            }
                        }
                        .font(.system(size: 11, weight: .medium))
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.purple)
                    .disabled(dogfoodRunner.isRunning)

                    if let report = dogfoodRunner.latestReport {
                        Button(action: {
                            showDogfoodReportModal = true
                        }) {
                            HStack(spacing: 4) {
                                Image(systemName: "doc.text.magnifyingglass")
                                Text("View Report")
                            }
                            .font(.system(size: 11))
                        }
                        .buttonStyle(.bordered)
                    }
                }

                if let dogfoodErrorMessage {
                    Text(dogfoodErrorMessage)
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundColor(.orange)
                        .fixedSize(horizontal: false, vertical: true)
                }

                if let report = dogfoodRunner.latestReport {
                    HStack(spacing: 8) {
                        Text(String(format: "⚡ Prefill Speedup: %.2fx", report.prefixPinningSpeedup))
                            .font(.system(size: 10, weight: .semibold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.green.opacity(0.15))
                            .foregroundColor(.green)
                            .cornerRadius(4)

                        Text(String(format: "🚀 Avg Decode: %.1f tok/s", report.averageDecodeTokensPerSec))
                            .font(.system(size: 10, weight: .semibold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.blue.opacity(0.15))
                            .foregroundColor(.blue)
                            .cornerRadius(4)

                        Text(report.turboModeVerified ? "⚡ Turbo: PASS" : "⚡ Turbo: FAIL")
                            .font(.system(size: 10, weight: .semibold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(report.turboModeVerified ? Color.orange.opacity(0.15) : Color.red.opacity(0.15))
                            .foregroundColor(report.turboModeVerified ? .orange : .red)
                            .cornerRadius(4)

                        Text(report.selfHealingVerified ? "🩺 Self-Heal: PASS" : "🩺 Self-Heal: FAIL")
                            .font(.system(size: 10, weight: .semibold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(report.selfHealingVerified ? Color.indigo.opacity(0.15) : Color.red.opacity(0.15))
                            .foregroundColor(report.selfHealingVerified ? .indigo : .red)
                            .cornerRadius(4)
                    }
                }
            }
            .sheet(isPresented: $showDogfoodReportModal) {
                if let report = dogfoodRunner.latestReport {
                    VStack(alignment: .leading, spacing: 14) {
                        HStack {
                            Text("Dogfood Benchmark Report")
                                .font(.headline)
                            Spacer()
                            Button("Done") {
                                showDogfoodReportModal = false
                            }
                        }

                        ScrollView {
                            Text(report.summaryMarkdown)
                                .font(.system(size: 11, design: .monospaced))
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }
                    .padding(20)
                    .frame(width: 650, height: 480)
                }
            }

            // Available Built-in Tools List
            SettingsCard(spacing: 10) {
                Text("Installed Tool Suite (\(AgentHarness.shared.loadedTools.count) Loaded / \(AgentHarness.shared.tools.count) Installed)")
                    .font(.system(size: 12.5, weight: .semibold))

                LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 10) {
                    toolSummaryCard(name: "shell_run", icon: "terminal.fill", desc: "Runs native /bin/zsh shell commands with timeout, stdout/stderr capture, and exit codes.")
                    toolSummaryCard(name: "file_read", icon: "doc.text.fill", desc: "Reads text files with optional 1-indexed line ranges (start_line, end_line).")
                    toolSummaryCard(name: "file_write", icon: "doc.badge.plus", desc: "Creates or overwrites files with automatic parent directory creation and compiler feedback.")
                    toolSummaryCard(name: "file_edit", icon: "square.and.pencil", desc: "Performs precise anchor string search-and-replace edits with self-healing compiler diagnostics.")
                    toolSummaryCard(name: "find_files", icon: "folder.badge.gearshape", desc: "Discovers files and directories using glob matching and max depth.")
                    toolSummaryCard(name: "grep_search", icon: "magnifyingglass", desc: "Fast regex search across files using ripgrep or grep. Git-ignored files are searched; hidden and binary entries are skipped.")
                    toolSummaryCard(name: "codebase_search", icon: "sparkle.magnifyingglass", desc: "Metal GPU vector search & BM25 hybrid retrieval across indexed codebase AST chunks.")
                    toolSummaryCard(name: "spawn_subagent", icon: "person.2.badge.gearshape", desc: "Spawns isolated background subagents with dedicated roles (Codebase Researcher, Test Runner, Shader Optimizer).")
                    toolSummaryCard(name: "get_subagent_status", icon: "clock.arrow.2.circlepath", desc: "Queries live execution status, transcript steps, and completed summary of a subagent.")
                    toolSummaryCard(name: "send_subagent_message", icon: "bubble.left.and.bubble.right.fill", desc: "Sends instructions or updated directives to a running or completed child subagent.")
                    toolSummaryCard(name: "list_subagents", icon: "list.bullet.rectangle", desc: "Lists all child subagents, their execution durations, and statuses.")
                    toolSummaryCard(name: "git_status", icon: "point.topleft.down.curvedto.point.bottomright.up", desc: "Inspects working tree status, branch tracking, staged files, and unstaged modifications.")
                    toolSummaryCard(name: "git_diff", icon: "plus.forwardslash.minus", desc: "Inspects differences for working tree, staged changes, or across commit targets.")
                    toolSummaryCard(name: "git_commit", icon: "arrow.triangle.branch", desc: "Stages files and commits changes with message validation and safety rails.")
                    toolSummaryCard(name: "find_symbol_definition", icon: "character.textbox", desc: "Locates symbol definitions (class, struct, func, kernel) with exact file coordinates.")
                    toolSummaryCard(name: "find_references", icon: "arrow.triangle.swap", desc: "Locates all call sites, references, and usages of a symbol across project files.")
                    toolSummaryCard(name: "lint_diagnostics", icon: "stethoscope", desc: "Runs native swiftc/metal/clang compiler checks for instant self-healing error reporting.")
                    toolSummaryCard(name: "skill_load", icon: "book.closed.fill", desc: "Reads an installed skill's SKILL.md and support files by name; no arguments lists every installed skill.")
                    toolSummaryCard(name: "subq_decide", icon: "arrow.triangle.branch", desc: "Asks SubQ's decisions-only model for probabilities and confidence on yes/no, choice and score questions.")
                    toolSummaryCard(name: "view_image", icon: "photo", desc: "Opens an image file and shows it to the model. Available while a vision-capable local model is loaded or the cloud model is marked vision-capable.")
                    toolSummaryCard(name: "ask_user", icon: "questionmark.bubble.fill", desc: "Asks you one to five structured questions mid-turn (yes/no, single choice, multiple choice, free text) and waits for your answer in a card in the transcript.")
                    toolSummaryCard(name: "web_search", icon: "globe", desc: "Live web search via Headless Chrome / Brave. Returns titles, URLs, and real-time snippets.")
                    toolSummaryCard(name: "web_fetch", icon: "arrow.down.doc.fill", desc: "Fetches and reads web pages with automatic HTML stripping and markdown extraction.")
                    toolSummaryCard(name: "complete", icon: "checkmark.seal.fill", desc: "Signals task completion with final structured summary.")
                }
            }
        }
    }

    private func toolSummaryCard(name: String, icon: String, desc: String) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: icon)
                .font(.system(size: 14, weight: .semibold))
                .foregroundColor(.indigo)
                .frame(width: 24, height: 24)
                .background(Color.indigo.opacity(0.1))
                .clipShape(RoundedRectangle(cornerRadius: 6))

            VStack(alignment: .leading, spacing: 3) {
                Text(name)
                    .font(.system(size: 12, weight: .bold, design: .monospaced))
                    .foregroundColor(.primary)
                Text(desc)
                    .font(.system(size: 10.5))
                    .foregroundColor(.secondary)
                    .lineLimit(3)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.settingsCardFill)
        .cornerRadius(8)
    }

    // MARK: - Tab 5: Local Inference Server
    private var serverSettingsSection: some View {
        VStack(alignment: .leading, spacing: 22) {
            serverStatusCard
            serverControlCard
            serverClientCard
            serverRequestLogCard
        }
        .onAppear {
            serverPortText = "\(effectiveServerPort)"
            refreshServerDashboard()
        }
        .onReceive(Timer.publish(every: 1.0, on: .main, in: .common).autoconnect()) { _ in
            guard selectedTab == .server else { return }
            refreshServerDashboard()
        }
    }

    private var serverStatusCard: some View {
        SettingsCard(
            header: "Live Status",
            footer: serverController.lastError ?? "The server listens only on 127.0.0.1, so no other machine can reach it."
        ) {
            SettingsRow(
                title: "Server State",
                subtitle: serverController.lastError
            ) {
                SettingsStatusBadge(
                    text: serverController.isRunning ? "Running" : "Stopped",
                    systemImage: serverController.isRunning ? "checkmark.circle.fill" : "stop.circle",
                    tint: serverController.isRunning ? .green : .secondary
                )
            }

            SettingsRowDivider()

            SettingsRow(
                title: "Endpoint",
                subtitle: "The base URL API clients should connect to. Port changes take effect after a restart."
            ) {
                HStack(spacing: 6) {
                    Text("http://\(ServerController.bindHost):\(serverController.isRunning ? serverController.boundPort : effectiveServerPort)/v1")
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(serverController.isRunning ? .primary : .secondary)
                    Button(action: {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString("http://\(ServerController.bindHost):\(serverController.isRunning ? serverController.boundPort : effectiveServerPort)/v1", forType: .string)
                        serverEndpointCopied = true
                        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { serverEndpointCopied = false }
                    }) {
                        Image(systemName: serverEndpointCopied ? "checkmark" : "doc.on.doc")
                            .font(.system(size: 11))
                    }
                    .buttonStyle(.borderless)
                    .help("Copy the base URL for API harness configuration")
                }
            }

            SettingsRowDivider()

            SettingsRow(
                title: "Serving Model",
                subtitle: "The exact name API clients must reference for the loaded model (GET /v1/models returns the same id). Copy it into your harness config (crush, opencode, etc.); requests are rejected with 503 until a model is loaded."
            ) {
                HStack(spacing: 6) {
                    Text(serverDashboardModelName ?? "No model loaded")
                        .font(.system(size: 13, design: .monospaced))
                        .foregroundStyle(serverDashboardModelName == nil ? .secondary : .primary)
                    if serverDashboardModelName != nil {
                        Button(action: copyServingModelName) {
                            Image(systemName: serverModelNameCopied ? "checkmark" : "doc.on.doc")
                                .font(.system(size: 11))
                        }
                        .buttonStyle(.borderless)
                        .help("Copy the served model name for API harness configuration")
                    }
                }
            }

            SettingsRowDivider()

            SettingsRow(
                title: "Engine Activity",
                subtitle: "Whether a completion turn is currently generating on the GPU."
            ) {
                SettingsStatusBadge(
                    text: serverDashboardEngineActive ? "Generating" : "Idle",
                    systemImage: serverDashboardEngineActive ? "waveform" : "zzz",
                    tint: serverDashboardEngineActive ? .orange : .secondary
                )
            }

            SettingsRowDivider()

            SettingsRow(
                title: "Queued Turns",
                subtitle: "Requests waiting for the single-flight generation slot, including the one currently running."
            ) {
                Text("\(serverDashboardQueueDepth)")
                    .font(.system(size: 13, design: .monospaced))
                    .foregroundStyle(.secondary)
            }

            SettingsRowDivider()

            SettingsRow(
                title: "Requests In Flight",
                subtitle: "Completion requests being handled right now."
            ) {
                Text("\(serverDashboardActiveRequests)")
                    .font(.system(size: 13, design: .monospaced))
                    .foregroundStyle(.secondary)
            }

            SettingsRowDivider()

            SettingsRow(
                title: "Total Requests",
                subtitle: "Completion requests accepted since the app launched (including rejected ones)."
            ) {
                Text("\(serverDashboardTotalRequests)")
                    .font(.system(size: 13, design: .monospaced))
                    .foregroundStyle(.secondary)
            }

            SettingsRowDivider()

            SettingsRow(
                title: "Authentication",
                subtitle: "When set, clients must send it as a Bearer token. Changes apply immediately."
            ) {
                SettingsStatusBadge(
                    text: trimmedServerAPIKey.isEmpty ? "Open Access" : "API Key",
                    systemImage: trimmedServerAPIKey.isEmpty ? "lock.open" : "lock",
                    tint: trimmedServerAPIKey.isEmpty ? .secondary : .green
                )
            }
        }
    }

    private var serverControlCard: some View {
        SettingsCard(
            header: "Control",
            footer: "Toggling off stops the server immediately and drops any in-flight SSE streams. Port changes require a restart."
        ) {
            SettingsRow(
                title: "Enable Local Server",
                subtitle: "Starts the API server now and automatically each time you launch DynaMoE."
            ) {
                Toggle("Enable Local Server", isOn: $isServerEnabled)
                    .toggleStyle(.switch)
                    .labelsHidden()
            }
            .onChange(of: isServerEnabled) { _, _ in
                // The controller reconciles to the persisted setting rather than
                // to this callback's value, so a toggle that raced a shutdown
                // still ends in the state the user last asked for.
                Task { await serverController.applyRequestedState() }
            }

            SettingsRowDivider()

            SettingsRow(
                title: "Port",
                subtitle: "TCP port for the local API (default \(ServerController.defaultPort))."
            ) {
                HStack(spacing: 8) {
                    TextField("8787", text: $serverPortText)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 12, design: .monospaced))
                        .frame(width: 70)
                        .multilineTextAlignment(.trailing)
                        .onSubmit(applyServerPort)

                    if serverController.isRunning {
                        Button(action: restartServer) {
                            Label("Restart", systemImage: "arrow.triangle.2.circlepath")
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .help("Restart the server to apply the new port")
                    }
                }
            }

            SettingsRowDivider()

            SettingsRow(
                title: "API Key",
                subtitle: "Optional shared secret. Leave empty to accept any local client."
            ) {
                SecureField("No authentication", text: $serverAPIKey)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 220)
            }

            SettingsRowDivider()

            SettingsRow(
                title: "Reasoning in Content",
                subtitle: "Off: reasoning is reported out-of-band as reasoning_content (DeepSeek-style); clients that ignore that extension show no thinking. On: it is emitted as content ahead of the answer, closed with the canonical reasoning tag, so every OpenAI-compatible client displays it — and echoes it back, which lets the next turn reuse the pinned KV prefix. Applies to the OpenAI endpoint; Anthropic clients get native thinking blocks."
            ) {
                Toggle("Reasoning in Content", isOn: $serverInlineReasoning)
                    .toggleStyle(.switch)
                    .labelsHidden()
            }

            SettingsRowDivider()

            SettingsRow(
                title: "Store Request Content",
                subtitle: "When on, both API requests and in-app chat/agent turns record their prompt and the model's response (clipped to 32 KB per field); in-app rows store the rendered prompt the model actually saw, template included. When off, rows keep metadata only: model, token counts, durations, tool names, errors. Existing rows are not retroactively scrubbed when turned off."
            ) {
                Toggle("Store Request Content", isOn: $serverLogCaptureBodies)
                    .toggleStyle(.switch)
                    .labelsHidden()
            }
        }
    }

    private var serverClientCard: some View {
        SettingsCard(
            header: "Connecting Clients",
            footer: "Reasoning-capable models separate their thinking into reasoning_content (OpenAI) or thinking blocks (Anthropic); pass \"enable_thinking\": false on the OpenAI endpoint, or leave \"thinking\" unset on the Anthropic endpoint, to disable it."
        ) {
            SettingsRow(
                title: "Available Endpoints",
                subtitle: "POST /v1/chat/completions (OpenAI) and POST /v1/messages (Anthropic), streaming + non-streaming. GET /v1/models, GET /health."
            ) {
                Text("OpenAI + Anthropic")
                    .font(.system(size: 12))
                    .foregroundStyle(.secondary)
            }

            SettingsRowDivider()

            SettingsRow(
                title: "Model Name",
                subtitle: "The loaded model answers every request: GET /v1/models lists the name below as the id, and any \"model\" string in the request body is accepted (streaming responses echo the caller's value)."
            ) {
                HStack(spacing: 6) {
                    Text(serverDashboardModelName ?? "No model loaded")
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(serverDashboardModelName == nil ? .secondary : .primary)
                    if serverDashboardModelName != nil {
                        Button(action: copyServingModelName) {
                            Image(systemName: serverModelNameCopied ? "checkmark" : "doc.on.doc")
                                .font(.system(size: 11))
                        }
                        .buttonStyle(.borderless)
                        .help("Copy the model name")
                    }
                }
            }

            SettingsRowDivider()

            SettingsRow(
                title: "Max Tokens Default",
                subtitle: "Requests without max_tokens fall back to this app-wide default from the Generation tab."
            ) {
                Text("\(maxNewTokens)")
                    .font(.system(size: 13, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
        }
    }

    // MARK: - Tab 5: Request log

    private var serverRequestLogCard: some View {
        SettingsCard(
            header: "Request Log",
            footer: "Every API request and in-app chat/agent turn since the last clear: metadata always (path, status, model, tokens, duration, tool names, errors). Bodies appear only when Store Request Content is on, for API and in-app rows alike, and nothing here is ever sent off this Mac. Rows also land in Console.app under the DRP.DynaMoE subsystem (category server.request). The log keeps the most recent \(ServerRequestLogStore.maxRows) rows."

        ) {
            HStack(spacing: 8) {
                TextField("Search model, path, error…", text: $serverLogSearchText)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 12))
                    .onChange(of: serverLogSearchText) { _, _ in
                        serverLogExportSummary = nil
                        debounceServerRequestLogRefresh()
                    }

                Toggle("Errors Only", isOn: $serverLogErrorsOnly)
                    .toggleStyle(.checkbox)
                    .onChange(of: serverLogErrorsOnly) { _, _ in
                        serverLogExportSummary = nil
                        refreshServerRequestLog()
                    }

                Text(serverLogTotalCount == 1 ? "1 row" : "\(serverLogTotalCount) rows")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)

                if let summary = serverLogExportSummary {
                    Text(summary)
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                        .help("Filtered export honors the current search and Errors Only switch")
                }

                Spacer()

                Button {
                    exportServerRequestLog()
                } label: {
                    Label("Export", systemImage: "square.and.arrow.down")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(serverLogTotalCount == 0)
                .help("Export the rows matching the current filter as JSON Lines")

                Button(role: .destructive) {
                    serverLogShowClearConfirm = true
                } label: {
                    Label("Clear", systemImage: "trash")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(serverLogTotalCount == 0)
                .confirmationDialog(
                    "Clear every stored request log row?",
                    isPresented: $serverLogShowClearConfirm,
                    titleVisibility: .visible
                ) {
                    Button("Clear Request Log", role: .destructive) {
                        Task {
                            await ServerRequestLogStore.shared.clear()
                            refreshServerRequestLog()
                        }
                    }
                }
            }

            Divider()

            if serverLogRows.isEmpty {
                Text(serverLogSearchText.isEmpty && !serverLogErrorsOnly
                     ? "No API requests recorded yet. Fire a client at the endpoint above and rows appear here within a second."
                     : "No rows match the current filter.")
                    .font(.system(size: 12))
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, minHeight: 80)
            } else {
                ScrollView {
                    LazyVStack(spacing: 4) {
                        ForEach(serverLogRows) { log in
                            Button {
                                serverLogSelected = log
                            } label: {
                                serverRequestLogRow(log)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
                .frame(height: 240)
            }
        }
        .sheet(item: $serverLogSelected) { log in
            serverRequestLogDetail(log, onClose: { serverLogSelected = nil })
        }
        .task {
            refreshServerRequestLog()
            // Live without the poll: the store signals only when rows
            // actually changed (append, clear, prune), so the viewer never
            // refetches on an idle timer tick.
            for await _ in ServerRequestLogStore.shared.changes() {
                refreshServerRequestLog()
            }
        }
    }

    private func serverRequestLogRow(_ log: ServerRequestLog) -> some View {
        let statusTint: Color = log.isError ? .red : (log.httpStatus < 300 ? .green : .orange)
        return HStack(spacing: 8) {
            Text(log.timestamp, style: .time)
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(.secondary)
                .frame(width: 80, alignment: .leading)

            Text("\(String(log.httpStatus))")
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(statusTint)
                .frame(width: 34, alignment: .trailing)

            Text(log.method)
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .frame(width: 34, alignment: .leading)

            Text(displayPath(log))
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(serverLogSelected?.id == log.id ? Color.primary : Color.secondary)
                .lineLimit(1)

            Text(log.proto.rawValue)
                .font(.system(size: 10))
                .padding(.horizontal, 5)
                .padding(.vertical, 1)
                .background(Color.secondary.opacity(0.12))
                .cornerRadius(4)

            if log.source == .chatUI {
                Text("in-app")
                    .font(.system(size: 10))
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1)
                    .background(Color.purple.opacity(0.12))
                    .cornerRadius(4)
                    .help("In-app chat or agent turn (rows without this badge came through the API server)")
            }

            if log.wasStreaming {
                Text("stream")
                    .font(.system(size: 10))
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1)
                    .background(Color.blue.opacity(0.12))
                    .cornerRadius(4)
            }

            if log.hasCapturedContent {
                Image(systemName: "doc.text")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .help("Row holds captured request/response content (bodies follow the Store Request Content toggle)")
            }

            Spacer()

            if let model = log.model {
                Text(model)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }

            if let wait = log.queueWaitMs, wait >= 1_000 {
                Text("\(Int(wait))ms queued")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.orange)
            }

            Text("\(Int(log.durationMs))ms")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)

            if let input = log.inputTokens, let output = log.outputTokens {
                Text(
                    (log.cachedInputTokens ?? 0) > 0
                        ? "\(input)→\(output) tok · \(log.cachedInputTokens ?? 0) cached"
                        : "\(input)→\(output) tok"
                )
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(serverLogSelected?.id == log.id ? Color.accentColor.opacity(0.10) : Color.clear)
        .cornerRadius(6)
    }

    private func displayPath(_ log: ServerRequestLog) -> String {
        var label = log.path
        if let message = log.errorMessage, !message.isEmpty {
            label += " — \(message)"
        } else if let finish = log.finishReason {
            label += " — \(finish)"
        }
        return label
    }

    /// One row's request/response detail. Closes via the header button, whose
    /// `esc` chip advertises the shortcut the sheet also answers to, so the
    /// modal never reads as a dead end. The close action is passed in rather
    /// than read from this view's `dismiss`: that value is the settings
    /// window's, so binding the sheet to it risks closing the whole window
    /// instead of the sheet.
    private func serverRequestLogDetail(_ log: ServerRequestLog, onClose: @escaping () -> Void) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                HStack(spacing: 10) {
                    Text("\(log.method) \(log.path)")
                        .font(.system(size: 15, weight: .semibold, design: .monospaced))
                    Text(String(log.httpStatus))
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(log.isError ? Color.red : Color.green)
                    Spacer()
                    serverRequestLogCloseControl(onClose)
                }

                VStack(alignment: .leading, spacing: 6) {
                    serverRequestLogDetailLine("Time", log.timestamp.formatted(date: .abbreviated, time: .standard))
                    serverRequestLogDetailLine("Request ID", log.id.uuidString)
                    serverRequestLogDetailLine("Protocol", log.proto.rawValue)
                    serverRequestLogDetailLine("Source", log.source?.rawValue ?? "httpAPI (legacy)")
                    if log.wasStreaming {
                        serverRequestLogDetailLine("Streaming", log.streamTermination?.rawValue ?? "open")
                    }
                    // First-token timing is not an HTTP-streaming fact: in-app
                    // turn rows stamp it too while leaving `wasStreaming` false,
                    // so display it whenever it was recorded.
                    if let ttft = log.firstTokenMs {
                        serverRequestLogDetailLine("First Token", String(format: "%.0f ms", ttft))
                    }
                    serverRequestLogDetailLine("Duration", String(format: "%.0f ms", log.durationMs))
                    if let wait = log.queueWaitMs {
                        serverRequestLogDetailLine("Queue Wait", String(format: "%.0f ms", wait))
                        serverRequestLogDetailLine("Generation", String(format: "%.0f ms", max(0, log.durationMs - wait)))
                    }
                    serverRequestLogDetailLine("Model", log.model ?? "—")
                    serverRequestLogDetailLine("Tokens", log.inputTokens.map { input in
                        var text = "\(input) in / \(log.outputTokens.map(String.init) ?? "—") out"
                        // Both columns are provider-reported and were stored
                        // unclamped until the box learned to clamp them; a row
                        // already on disk can still hold a figure larger than
                        // the prompt, and `input - cached` traps on overflow.
                        // Clamped here as well so an old row opens instead of
                        // crashing the log on every launch.
                        let prompt = max(0, input)
                        let cached = min(max(0, log.cachedInputTokens ?? 0), prompt)
                        let cacheWrite = min(
                            max(0, log.cacheWriteInputTokens ?? 0),
                            max(0, prompt - cached)
                        )
                        if cached > 0 || cacheWrite > 0 {
                            var split: [String] = []
                            if cached > 0 { split.append("\(cached) cached") }
                            if cacheWrite > 0 { split.append("\(cacheWrite) cache write") }
                            // A cache write is its own line on the bill, exactly
                            // like a cache read: subtracting only the read
                            // charges the write twice and overstates the fresh
                            // share the row exists to show.
                            split.append("\(max(0, prompt - cached - cacheWrite)) billable")
                            text += " (\(split.joined(separator: ", ")))"
                        }
                        return text
                    } ?? "—")
                    serverRequestLogDetailLine("Finish", log.finishReason ?? "—")
                    serverRequestLogDetailLine("Request Size", log.requestBytes.map { "\(ByteCountFormatter.string(fromByteCount: Int64($0), countStyle: .file)) (\($0) bytes)" } ?? "—")
                    if let temperature = log.temperature {
                        serverRequestLogDetailLine("Temperature", String(temperature))
                    }
                    if let maxTokens = log.maxTokens {
                        serverRequestLogDetailLine("Max Tokens", String(maxTokens))
                    }
                    if let error = log.errorMessage {
                        serverRequestLogDetailLine("Error", error)
                    }
                    if let tools = log.toolCalls, !tools.isEmpty {
                        serverRequestLogDetailLine("Tool Calls", tools.map(\.name).joined(separator: ", "))
                    }
                    // Says WHY a row has no bodies when the Store Request Content
                    // switch was on: the client asked for that (`store: false`), so a
                    // reader never files it as the switch having failed.
                    if log.retentionWithheldByClient == true {
                        serverRequestLogDetailLine("Content", "withheld at the client's request (store: false)")
                    }
                    // The client's labels survive the switch, so they are shown even
                    // when both bodies read "withheld": this is the one line that still
                    // says which request the caller was asking about.
                    if let labels = log.clientMetadata, !labels.isEmpty {
                        serverRequestLogDetailLine(
                            "Client Labels",
                            labels.keys.sorted().map { "\($0)=\(labels[$0] ?? "")" }.joined(separator: ", ")
                        )
                    }
                }

                serverRequestLogBodySection("Request", log.requestBody)
                serverRequestLogBodySection("Response", log.responseBody)
            }
            .padding(20)
            .frame(maxWidth: 640, alignment: .leading)
        }
        .frame(minWidth: 520, minHeight: 360)
    }

    /// The detail sheet's visible exit: a Close button whose `esc` chip names
    /// the key that also dismisses the sheet, with the same binding attached so
    /// the label and the behavior cannot disagree.
    private func serverRequestLogCloseControl(_ onClose: @escaping () -> Void) -> some View {
        Button(action: onClose) {
            HStack(spacing: 6) {
                Text("Close")
                Text("esc")
                    .font(.system(size: 10, weight: .medium, design: .monospaced))
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1)
                    .background(Color.secondary.opacity(0.15))
                    .cornerRadius(4)
            }
        }
        .buttonStyle(.bordered)
        .controlSize(.small)
        .keyboardShortcut(.cancelAction)
        .help("Close this request (Esc)")
    }

    private func serverRequestLogDetailLine(_ label: String, _ value: String) -> some View {
        HStack(alignment: .top) {
            Text(label)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(.secondary)
                .frame(width: 100, alignment: .leading)
            Text(value)
                .font(.system(size: 12, design: .monospaced))
                .textSelection(.enabled)
            Spacer()
        }
    }

    @ViewBuilder
    private func serverRequestLogBodySection(_ label: String, _ body: String?) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(label)
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(.secondary)
            switch body {
            case nil:
                Text("Not captured for this request.")
                    .font(.system(size: 11))
                    .foregroundStyle(.tertiary)
            case ServerRequestLog.contentWithheldMarker:
                Text("Content withheld — metadata only. Enable \"Store Request Content\" in Control above to record \(label.lowercased()) bodies.")
                    .font(.system(size: 11))
                    .foregroundStyle(.tertiary)
            default:
                if let body {
                    Text(body)
                        .font(.system(size: 11, design: .monospaced))
                        .textSelection(.enabled)
                        .padding(8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.secondary.opacity(0.08))
                        .cornerRadius(6)
                }
            }
        }
    }

    /// Coalescing entry point for every refresh trigger — the changes
    /// stream, the Errors Only toggle, the search debounce, Clear, and the
    /// initial `.task` load: at most one fetch/count pair runs at a time.
    /// Calls arriving while a refresh is still decoding rows queue exactly
    /// one trailing re-run (which reads the newest filter state), so a
    /// burst of appends cannot enqueue a 200-row fetch per change signal.
    private func refreshServerRequestLog() {
        if serverLogRefreshTask != nil {
            serverLogRefreshQueued = true
            return
        }
        serverLogRefreshTask = Task {
            repeat {
                serverLogRefreshQueued = false
                await runServerRequestLogRefresh()
            } while serverLogRefreshQueued && !Task.isCancelled
            serverLogRefreshTask = nil
        }
    }

    private func runServerRequestLogRefresh() async {
        var filter = ServerRequestLogStore.Filter()
        filter.errorsOnly = serverLogErrorsOnly
        filter.text = serverLogSearchText
        serverLogRows = await ServerRequestLogStore.shared.fetch(filter: filter, limit: 200)
        serverLogTotalCount = await ServerRequestLogStore.shared.count()
    }

    /// Trailing debounce for the search field: one SQLite query per pause in
    /// typing (0.25 s), not one per keystroke. Superseded keystrokes collapse
    /// into the next wait; the Errors Only toggle stays immediate.
    private func debounceServerRequestLogRefresh() {
        serverLogSearchDebounce?.cancel()
        serverLogSearchDebounce = Task {
            try? await Task.sleep(nanoseconds: 250_000_000)
            guard !Task.isCancelled else { return }
            refreshServerRequestLog()
        }
    }

    /// Saves the filtered request log as JSON Lines via a save panel. The
    /// one click a client-format bug report needs: filtered rows, one JSON
    /// object per line, bodies included only per the capture toggle.
    private func exportServerRequestLog() {
        var filter = ServerRequestLogStore.Filter()
        filter.errorsOnly = serverLogErrorsOnly
        filter.text = serverLogSearchText

        let panel = NSSavePanel()
        panel.title = "Export Request Log"
        panel.message = "Writes the rows matching the current filter, one JSON object per line."
        panel.nameFieldStringValue = "dynamoe-requests-\(Self.serverLogExportDateStamp).jsonl"
        panel.canCreateDirectories = true
        guard panel.runModal() == .OK, let url = panel.url else { return }

        Task {
            do {
                let exported = try await ServerRequestLogStore.shared.exportJSONL(filter: filter, to: url)
                serverLogExportSummary = "Exported \(exported) \(exported == 1 ? "row" : "rows") → \(url.lastPathComponent)"
            } catch {
                serverLogExportSummary = "Export failed: \(error.localizedDescription)"
            }
        }
    }

    private static var serverLogExportDateStamp: String {
        ISO8601DateFormatter.string(from: Date(), timeZone: .current, formatOptions: [.withFullDate])
    }

    private var trimmedServerAPIKey: String {
        serverAPIKey.trimmingCharacters(in: .whitespaces)
    }

    private var effectiveServerPort: Int {
        (1...65535).contains(serverPort) ? serverPort : ServerController.defaultPort
    }

    private func applyServerPort() {
        let trimmed = serverPortText.trimmingCharacters(in: .whitespaces)
        guard let parsed = Int(trimmed), (1...65535).contains(parsed) else {
            serverPortText = "\(effectiveServerPort)"
            return
        }
        serverPort = parsed
        serverPortText = "\(parsed)"
    }

    private func restartServer() {
        // The text field's edited value is only committed by its Return
        // handler; apply it here too so Restart picks up a freshly typed
        // port without requiring an explicit submit first.
        applyServerPort()
        Task {
            // Reconcile instead of starting unconditionally: the enable setting
            // is the user's intent, and turning it off while this restart drains
            // must leave the server stopped rather than undoing the change.
            await serverController.stop()
            await serverController.applyRequestedState()
        }
    }

    private func copyServingModelName() {
        guard let name = serverDashboardModelName else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(name, forType: .string)
        serverModelNameCopied = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { serverModelNameCopied = false }
    }

    private func refreshServerDashboard() {
        let engine = CompletionEngine.shared
        serverDashboardEngineActive = engine.isActive
        serverDashboardModelName = engine.loadedModelInfo?.servedID
        let stats = ServerController.stats.snapshot()
        serverDashboardActiveRequests = stats.activeRequests
        serverDashboardTotalRequests = stats.totalRequests
        let controller = serverController
        Task { serverDashboardQueueDepth = await controller.pendingQueueDepth() }
        // The request-log rows refresh through the store's change signal
        // (see serverRequestLogCard), not this timer-driven stats pass.
    }

    // MARK: - Model Profile Management Helpers & Views
    private func loadProfileDraft(modelId: String, type: ModelProfileType) {
        inspectingProfileType = type
        editingDraft = profileManager.getProfile(for: modelId, type: type)
        // Resolve the ceiling here, with the draft, so the slider and the stored
        // value are opened against the same limit. The stored value is NOT
        // clamped: a profile saved under a wider ceiling is honoured by the
        // engine, and rewriting it on open would silently discard the setting
        // this screen exists to edit. The control clamps on edit, which is the
        // only moment the user has asked for a new number.
        //
        // No registry row means no known ceiling, and nil says so. Answering
        // `maxProvisionedRows` here advertised the LOCAL policy floor for
        // whatever backend the dropped row ran on — the very "a limit nothing
        // enforces" defect this ceiling exists to remove, and the flat constant
        // the rest of this change stops treating as a ceiling.
        editingModelCeilingRows = localModelManager.discoveredModels
            .first { $0.id == modelId || $0.snapshotPath == modelId }
            .map { ceilingRows(for: $0) }
    }

    private func saveProfileDraft(model: DiscoveredModel, type: ModelProfileType) {
        // The editor loads the STORED profile, so an untouched draft prompt is
        // the stored text — which, for a profile saved before a shipped prompt
        // was edited in a later release, is the OLD shipped text. Re-deriving
        // the flag from that text would flip the profile to "customized" on an
        // unrelated save (tweak temperature, hit Save) and shadow the saved
        // user default — the release-edit hazard the stored flag exists to
        // prevent. So the stored flag is preserved while the draft prompt is
        // unchanged from the stored prompt; the text comparison is asked only
        // when the user actually edited the prompt.
        //
        // The user-default rule does NOT apply here — the profile editor is the
        // per-profile surface, not the global default one.
        var draft = editingDraft
        let stored = profileManager.getProfile(for: model.id, type: type)
        let promptEdited = !ModelConfig.promptsMatch(draft.systemPrompt, stored.systemPrompt)
        let isCustomized = ModelConfig.profilePromptCustomization(
            draftPrompt: draft.systemPrompt,
            storedPrompt: stored.systemPrompt,
            storedIsCustomized: stored.isSystemPromptCustomized,
            type: type,
            modelName: model.id,
            modelPath: model.snapshotPath
        )
        // Only an EDITED prompt is normalized to the shipped text: a prompt
        // equal to the shipped text is not a customization (store the shipped
        // text, so the profile keeps deferring to the saved user default).
        // An untouched prompt is stored verbatim — normalizing it would
        // silently rewrite the stored text (e.g. a renamed Nanbeige copy's
        // name-resolved prompt) on a save that never touched the prompt.
        if promptEdited && !isCustomized {
            draft.systemPrompt = ModelConfig.shippedProfilePrompt(
                type: type,
                modelName: model.id,
                modelPath: model.snapshotPath
            )
        }
        draft.isSystemPromptCustomized = isCustomized
        profileManager.saveProfile(
            for: model.id,
            type: type,
            settings: draft,
            modelPath: model.snapshotPath
        )
        // Show what was actually stored, so the editor and the profile agree.
        editingDraft = draft
        profileFeedbackText = "Saved \(type.rawValue) Profile!"
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.0) {
            profileFeedbackText = nil
        }
        let isCurrentActive = isActiveGenerationModel(model)
        if isCurrentActive && type == activeProfile {
            applyDraftToActiveSession(model: model, type: type)
        }
    }

    private func resetProfileDraft(model: DiscoveredModel, type: ModelProfileType) {
        // Route through the manager rather than saving a locally computed copy.
        // The manager owns the two rules the button has to obey: a cloud entry is
        // REMOVED (so a later default change is visible instead of frozen under
        // a cloud key), and a seeded family's official profile is stored under
        // the checkpoint's own key. Writing `saveProfile` from here bypassed both
        // and left the active session on its old budget while the button said
        // "Reset to Defaults".
        profileManager.resetProfile(
            for: model.id,
            type: type,
            modelPath: model.snapshotPath
        )
        // Read back what the reset RESOLVED to: for a removed cloud entry that
        // is the generic profile (not the family default this view could have
        // guessed), and for a seeded family it is the stored official profile.
        editingDraft = profileManager.getProfile(for: model.id, type: type)
        profileFeedbackText = "Reset to Defaults!"
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.0) {
            profileFeedbackText = nil
        }
        let isCurrentActive = isActiveGenerationModel(model)
        if isCurrentActive && type == activeProfile {
            // Every field EXCEPT the system prompt. Reset's job is to put the
            // session back on the profile it just restored — leaving the old
            // budget live while the button said "Reset to Defaults" was the bug
            // this write fixes. The prompt is a different surface: the composer
            // has its own Reset/Save as Default controls and its own persisted
            // default (`ModelConfig.getUserDefaultSystemPrompt`), so a user who
            // had just edited it there would have it replaced by a button that
            // says nothing about prompts. "Apply to Session" still writes all of
            // it, because that is what it is for.
            applyDraftToActiveSession(model: model, type: type, includingSystemPrompt: false)
        }
    }

    /// Writes the draft into the live session's generation settings.
    ///
    /// `includingSystemPrompt` exists because two callers mean two different
    /// things: Apply to Session copies the profile wholesale, while Reset to
    /// Defaults must not silently replace a prompt the user typed in the
    /// composer.
    private func applyDraftToActiveSession(
        model: DiscoveredModel,
        type: ModelProfileType,
        includingSystemPrompt: Bool = true
    ) {
        temperature = editingDraft.temperature
        topP = editingDraft.topP
        minP = editingDraft.minP
        topK = editingDraft.topK
        repetitionPenalty = editingDraft.repetitionPenalty
        presencePenalty = editingDraft.presencePenalty
        maxNewTokens = editingDraft.maxNewTokens
        if includingSystemPrompt {
            // The flag is derived the same way `saveProfileDraft` derives it:
            // the stored flag is preserved while the draft prompt is unchanged
            // from the stored prompt (a profile holding a pre-edit shipped text
            // must still defer to the saved user default), and the text
            // comparison is asked only when the user edited the prompt.
            // The name/path pair is the EDITED model's own, never the window's
            // active path: `defaultFor`'s cloud gate reads the path, and a
            // mismatched pair would answer for the wrong family.
            //
            // `type` is the caller's, not the `@State` `inspectingProfileType`:
            // the two are equal on every current path (`loadProfileDraft` sets
            // it), but a parameterised caller must not silently read a
            // different profile's flag.
            let stored = profileManager.getProfile(for: model.id, type: type)
            let isCustomized = ModelConfig.profilePromptCustomization(
                draftPrompt: editingDraft.systemPrompt,
                storedPrompt: stored.systemPrompt,
                storedIsCustomized: stored.isSystemPromptCustomized,
                type: type,
                modelName: model.id,
                modelPath: model.snapshotPath
            )
            systemPrompt = ModelConfig.resolvedSystemPrompt(
                profilePrompt: editingDraft.systemPrompt,
                isCustomized: isCustomized
            )
        }
        jetSpecEnabled = editingDraft.jetSpecEnabled
        jetSpecMaxDepth = editingDraft.jetSpecMaxDepth
        jetSpecBranchingFactor = editingDraft.jetSpecBranchingFactor
        jetSpecMaxExpertCap = editingDraft.jetSpecMaxExpertCap
    }

    /// `modelId` / `modelPath` are the active model's OWN pair (see
    /// `activeGenerationModel()`), never the window path passed as a name —
    /// `defaultFor`'s family gate reads the name, and `saveProfile` writes
    /// under `normalizeKey(modelId)`.
    private func saveCurrentGenerationToProfile(modelId: String?, modelPath: String?) {
        // Store the SHIPPED prompt when the live prompt is just the saved user
        // default: freezing the global default into the profile would make the
        // next "Save as Default" look like it did not persist. The flag rides
        // with the prompt so the resolve path never re-derives it from text.
        //
        // The stored profile is passed in so a customized profile whose live
        // prompt happens to equal the saved default keeps its customization:
        // the stored flag is authoritative when the live prompt is unchanged
        // from the stored prompt.
        let storedProfile = profileManager.getProfile(for: modelId, type: activeProfile)
        let storedPrompt = ModelConfig.profilePromptToStore(
            livePrompt: systemPrompt,
            type: activeProfile,
            modelName: modelId,
            modelPath: modelPath,
            storedProfile: storedProfile
        )
        let settings = GenerationProfileSettings(
            temperature: temperature,
            topP: topP,
            minP: minP,
            topK: topK,
            repetitionPenalty: repetitionPenalty,
            presencePenalty: presencePenalty,
            maxNewTokens: maxNewTokens,
            systemPrompt: storedPrompt.prompt,
            isSystemPromptCustomized: storedPrompt.isCustomized,
            jetSpecEnabled: jetSpecEnabled,
            jetSpecMaxDepth: jetSpecMaxDepth,
            jetSpecBranchingFactor: jetSpecBranchingFactor,
            jetSpecMaxExpertCap: jetSpecMaxExpertCap
        )
        profileManager.saveProfile(
            for: modelId,
            type: activeProfile,
            settings: settings,
            modelPath: modelPath
        )
        profileFeedbackText = "Saved to \(activeProfile.rawValue) Profile!"
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.0) {
            profileFeedbackText = nil
        }
    }

    @ViewBuilder
    private func modelProfileEditorSection(for model: DiscoveredModel) -> some View {
        let isCurrentActive = isActiveGenerationModel(model)

        VStack(alignment: .leading, spacing: 14) {
            Divider()

            // Header: Model Profile Switcher
            HStack(alignment: .center) {
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 6) {
                        Image(systemName: inspectingProfileType.icon)
                            .foregroundColor(.purple)
                        Text("\(inspectingProfileType.profileDisplayName(for: model.id)) Settings")
                            .font(.system(size: 13, weight: .bold))
                        Text("•")
                            .foregroundColor(.secondary)
                        Text(model.displayName)
                            .font(.caption)
                            .foregroundColor(.secondary)
                    }
                    Text(inspectingProfileType.description(for: model.id))
                        .font(.caption2)
                        .foregroundColor(.secondary)
                }

                Spacer()

                Picker("Profile", selection: $inspectingProfileType) {
                    ForEach(ModelProfileType.allCases) { profile in
                        Label(profile.rawValue, systemImage: profile.icon).tag(profile)
                    }
                }
                .pickerStyle(.segmented)
                .frame(width: 220)
                .onChange(of: inspectingProfileType) { newType in
                    loadProfileDraft(modelId: model.id, type: newType)
                }
            }
            .padding(.bottom, 4)

            // Sliders Grid
            VStack(spacing: 12) {
                // Temperature
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Temperature")
                            .font(.caption)
                            .fontWeight(.medium)
                        Spacer()
                        Text(String(format: "%.2f", editingDraft.temperature))
                            .font(.system(.caption, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    Slider(value: $editingDraft.temperature, in: 0.0...2.0, step: 0.05)
                        .accessibilityLabel("Temperature")
                }

                // Top-P (Nucleus)
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Top-P (Nucleus)")
                            .font(.caption)
                            .fontWeight(.medium)
                        Spacer()
                        Text(String(format: "%.2f", editingDraft.topP))
                            .font(.system(.caption, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    Slider(value: $editingDraft.topP, in: 0.0...1.0, step: 0.05)
                        .accessibilityLabel("Top-P (Nucleus)")
                }

                // Min-P
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Min-P (Dynamic Truncation)")
                            .font(.caption)
                            .fontWeight(.medium)
                        Spacer()
                        Text(String(format: "%.2f", editingDraft.minP))
                            .font(.system(.caption, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    Slider(value: $editingDraft.minP, in: 0.0...0.5, step: 0.01)
                        .accessibilityLabel("Min-P (Dynamic Truncation)")
                }

                // Top-K
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Top-K")
                            .font(.caption)
                            .fontWeight(.medium)
                        Spacer()
                        Text("\(editingDraft.topK)")
                            .font(.system(.caption, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    Slider(value: Binding(
                        get: { Float(editingDraft.topK) },
                        set: { editingDraft.topK = Int($0) }
                    ), in: 1...100, step: 1)
                    .accessibilityLabel("Top-K")
                }

                // Repetition Penalty
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Repetition Penalty")
                            .font(.caption)
                            .fontWeight(.medium)
                        Spacer()
                        Text(String(format: "%.2f", editingDraft.repetitionPenalty))
                            .font(.system(.caption, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    Slider(value: $editingDraft.repetitionPenalty, in: 1.0...2.0, step: 0.05)
                        .accessibilityLabel("Repetition Penalty")
                }

                // Presence Penalty
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Presence Penalty")
                            .font(.caption)
                            .fontWeight(.medium)
                        Spacer()
                        Text(String(format: "%.2f", editingDraft.presencePenalty))
                            .font(.system(.caption, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    Slider(value: $editingDraft.presencePenalty, in: 0.0...2.0, step: 0.05)
                        .accessibilityLabel("Presence Penalty")
                }

                // Max Output Tokens
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Max Output Tokens")
                            .font(.caption)
                            .fontWeight(.medium)
                        Spacer()
                        Text("\(editingDraft.maxNewTokens) tokens")
                            .font(.system(.caption, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    // No known ceiling for this model: the value is still shown
                    // and still saved, but the control that would clamp it is
                    // withheld. A slider with a guessed upper bound silently
                    // rewrites the number the moment it is touched.
                    if let ceiling = editingModelCeilingRows {
                        // Double, through the shared range helper: a cloud
                        // ceiling can be an arbitrary fraction of a hand-typed
                        // window, and Float cannot represent every Int in the
                        // 262,144 range, so the clamp must not be recomputed
                        // here in a narrower type.
                        Slider(value: Binding(
                            get: { Double(editingDraft.maxNewTokens) },
                            set: { editingDraft.maxNewTokens = Int($0) }
                        ), in: maxTokenSliderRange(upTo: ceiling), step: 32)
                        .accessibilityLabel("Max Output Tokens")

                        // Shown only when the draft sits above this model's
                        // ceiling: a profile is per-model, so a value saved
                        // against a wider model (or a cloud window since
                        // lowered) can legitimately exceed the slider. No
                        // backend sends it anyway — the launch path lowers the
                        // turn — so this explains the number instead of
                        // silently rewriting it.
                        if editingDraft.maxNewTokens > ceiling {
                            Text("\(maxOutputOverCeilingExplanation(savedTokens: editingDraft.maxNewTokens, ceiling: ceiling, for: model, fallbackAddress: nil)) Editing the slider lowers the draft; Save stores it.")
                                .font(.system(size: 9))
                                .foregroundColor(.orange)
                                .fixedSize(horizontal: false, vertical: true)
                        }

                        HStack(spacing: 5) {
                            Text("Presets:")
                                .font(.system(size: 9))
                                .foregroundColor(.secondary)
                            ForEach(maxTokenPresets(upTo: ceiling), id: \.self) { preset in
                                Button("\(preset)") {
                                    editingDraft.maxNewTokens = preset
                                }
                                .buttonStyle(.plain)
                                .font(.system(size: 9.5, weight: editingDraft.maxNewTokens == preset ? .bold : .regular, design: .monospaced))
                                .padding(.horizontal, 5)
                                .padding(.vertical, 2)
                                .background(editingDraft.maxNewTokens == preset ? Color.purple.opacity(0.18) : Color.secondary.opacity(0.08))
                                .foregroundColor(editingDraft.maxNewTokens == preset ? .purple : .primary)
                                .cornerRadius(3)
                            }
                        }
                    } else {
                        // No known ceiling, so no slider: a range would have to
                        // be guessed, and a guessed upper bound silently
                        // rewrites the number the moment it is touched. A FIELD
                        // stays, because withholding the control as well left
                        // the setting uneditable with only "rescan" as advice —
                        // the old flat slider always offered a way to type a
                        // number, and losing that is a worse failure than
                        // offering an unbounded one.
                        HStack(spacing: 6) {
                            TextField(
                                "tokens",
                                value: Binding(
                                    get: { editingDraft.maxNewTokens },
                                    set: { editingDraft.maxNewTokens = max(maxTokenSliderFloor, $0) }
                                ),
                                format: .number
                            )
                            .textFieldStyle(.roundedBorder)
                            .font(.system(size: 11, design: .monospaced))
                            .multilineTextAlignment(.trailing)
                            .frame(width: 90)
                            .accessibilityLabel("Max Output Tokens")

                            Text("tokens")
                                .font(.system(size: 9))
                                .foregroundStyle(.secondary)
                        }

                        Text("This model's Max Output Tokens ceiling is unknown — rescan to identify it. The saved value is used as-is; the backend lowers an allocation it cannot hold.")
                            .font(.system(size: 9))
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }

                // JetSpec Toggle
                Toggle(isOn: $editingDraft.jetSpecEnabled) {
                    HStack(spacing: 5) {
                        Image(systemName: "arrow.triangle.branch")
                            .foregroundColor(.purple)
                        Text("JetSpec Speculative Tree Acceleration")
                            .font(.caption)
                            .fontWeight(.medium)
                    }
                }
                .toggleStyle(.switch)

                // System Prompt
                VStack(alignment: .leading, spacing: 4) {
                    Text("Profile System Prompt")
                        .font(.caption)
                        .fontWeight(.medium)
                    TextEditor(text: $editingDraft.systemPrompt)
                        .font(.system(.caption, design: .monospaced))
                        .frame(minHeight: 55, maxHeight: 90)
                        .padding(4)
                        .background(Color.settingsPaneBackground)
                        .cornerRadius(6)
                        .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.secondary.opacity(0.2), lineWidth: 1))
                }
            }
            .padding(12)
            .background(Color.secondary.opacity(0.04))
            .cornerRadius(8)

            // Action Buttons
            HStack(spacing: 10) {
                Button(action: {
                    resetProfileDraft(model: model, type: inspectingProfileType)
                }) {
                    Text("Reset to Defaults")
                        .font(.caption)
                }
                .buttonStyle(.bordered)

                Spacer()

                if let feedback = profileFeedbackText {
                    HStack(spacing: 4) {
                        Image(systemName: "checkmark.circle.fill")
                            .foregroundColor(.green)
                        Text(feedback)
                            .font(.caption)
                            .fontWeight(.medium)
                            .foregroundColor(.green)
                    }
                }

                if isCurrentActive {
                    Button(action: {
                        activeProfile = inspectingProfileType
                        applyDraftToActiveSession(model: model, type: inspectingProfileType)
                        profileFeedbackText = "Applied to Session!"
                        DispatchQueue.main.asyncAfter(deadline: .now() + 2.0) {
                            profileFeedbackText = nil
                        }
                    }) {
                        Label("Apply to Session", systemImage: "bolt.fill")
                            .font(.caption)
                    }
                    .buttonStyle(.bordered)
                }

                Button(action: {
                    saveProfileDraft(model: model, type: inspectingProfileType)
                }) {
                    Label("Save \(inspectingProfileType.rawValue) Profile", systemImage: "square.and.arrow.down")
                        .font(.caption)
                        .fontWeight(.semibold)
                }
                .buttonStyle(.borderedProminent)
            }
        }
        .padding(12)
        .background(Color.purple.opacity(0.05))
        .cornerRadius(10)
        // The ceiling is resolved with the draft on open, but the inputs can
        // move while the editor is visible. Re-resolve from the same action so
        // the slider never keeps a range the backend has already left.
        .task(id: editingCeilingKey(for: model)) {
            editingModelCeilingRows = ceilingRows(for: model)
        }
    }

    /// Dense counterpart of `repackModel`: no expert axis, so the whole weight set
    /// becomes one contiguous quantized blob (`dense_weights.bin` + `.json`) next
    /// to the snapshot, and the engine prefers it on the next load.
    private func repackDenseModel(_ model: DiscoveredModel, quantization: DenseRepacker.Quantization) {
        repackingModelId = model.id
        repackProgress = 0.0
        repackStatus = "Preparing the dense repack…"
        repackError = nil

        Task.detached(priority: .userInitiated) {
            do {
                let dir = URL(fileURLWithPath: model.snapshotPath)
                // An MoE checkpoint has no dense weight set to quantize (its
                // per-token cost is the routed experts, which is FlashMoE's job),
                // and a checkpoint without a vocabulary cannot be served at all.
                // Re-repacking an ALREADY quantized directory is allowed: that is
                // how Q8 becomes Q4, and the write is atomic now.
                guard DenseRepacker.canRepack(dir: dir) || DenseRepacker.isRepacked(dir: dir) else {
                    throw DenseRepackerError.notARepackableCheckpoint
                }
                // A re-quantize has to read the checkpoint's OWN shards, but the
                // engine prefers a dense repack, so the outgoing blob is parked
                // first (kept as `.unusable`, not deleted). Without this the
                // repack below would be handed the packed rows it is replacing.
                DenseRepacker.setAsideRepackForRequantize(dir: dir)
                try DenseRepacker.shared.repackSafetensors(
                    sourceDir: dir,
                    outputDir: dir,
                    quantization: quantization
                ) { prog, msg in
                    Task { @MainActor in
                        self.repackProgress = prog
                        self.repackStatus = msg
                    }
                }
                Task { @MainActor in
                    self.repackingModelId = nil
                    self.localModelManager.scanLocalModels()
                }
            } catch {
                Task { @MainActor in
                    self.repackingModelId = nil
                    self.repackError = error.localizedDescription
                }
            }
        }
    }

    private func repackModel(_ model: DiscoveredModel) {
        repackingModelId = model.id
        repackProgress = 0.0
        repackStatus = "Starting repacking..."
        repackError = nil

        Task.detached(priority: .userInitiated) {
            do {
                let dir = URL(fileURLWithPath: model.snapshotPath)
                try ExpertRepacker.shared.repackSafetensors(sourceDir: dir, outputDir: dir) { prog, msg in
                    Task { @MainActor in
                        self.repackProgress = prog
                        self.repackStatus = msg
                    }
                }
                Task { @MainActor in
                    self.repackingModelId = nil
                    self.localModelManager.scanLocalModels()
                }
            } catch {
                Task { @MainActor in
                    self.repackingModelId = nil
                    self.repackError = error.localizedDescription
                }
            }
        }
    }
}
