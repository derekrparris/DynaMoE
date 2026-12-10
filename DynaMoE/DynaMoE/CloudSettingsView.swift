//
//  CloudSettingsView.swift
//  DynaMoE
//
//  Settings ▸ Cloud Providers: one card per configured provider with a
//  Keychain-backed API key, a connection test, and a one-click model sync
//  that registers the provider's chat models (non-chat catalog entries such as
//  embeddings and image generators are filtered out). Providers are data:
//  "Add Provider…" registers any OpenAI-compatible endpoint at runtime.
//
//  Secrets are never pre-filled into the field: an existing key shows as a
//  "stored" placeholder and typing replaces it. "Test & Sync" is the only
//  network call made here: GET /models, which both validates the key and
//  returns the live catalog, written back through the app process so the
//  chat picker updates immediately.
//

import Combine
import SwiftUI

/// In-progress edits and per-row confirmations for the Cloud Providers pane.
///
/// Kept OUTSIDE the view because a tab switch tears the pane down and `@State`
/// goes with it: text typed into a model row but not yet saved was lost by
/// leaving the tab. Process lifetime only, so an unsaved edit never outlives
/// the app.
@MainActor
private final class CloudSettingsDraftState: ObservableObject {
    static let shared = CloudSettingsDraftState()
    @Published var windowDrafts: [String: [String: String]] = [:]
    @Published var reasoningDrafts: [String: [String: String]] = [:]
    @Published var windowFeedback: [String: String] = [:]
    @Published var reasoningFeedback: [String: String] = [:]
}

struct CloudProvidersSettingsView: View {
    private enum TestState: Equatable {
        case untested
        case testing
        case success(modelCount: Int, registeredCount: Int, sample: [String])
        case failure(String)
    }

    /// One sheet serves both flows: `.add` creates a provider, `.edit` changes
    /// the display name, base URL, or docs link of an existing one.
    private enum ProviderEditorTarget: Identifiable {
        case add
        case edit(CloudProvider)

        /// `.add` uses a separator no identifier can contain: identifiers are
        /// lowercase letters, digits, and dashes, so a suffix of `.add` would
        /// collide with a provider whose id is literally `add`, while a colon
        /// cannot appear in one.
        var id: String {
            switch self {
            case .add: return "provider-editor:add"
            case .edit(let provider): return "provider-editor.\(provider.id)"
            }
        }

        var provider: CloudProvider? {
            if case .edit(let provider) = self { return provider }
            return nil
        }
    }

    /// One alert covers both destructive actions: SwiftUI only reliably hosts
    /// one alert on a view, so provider removal and key removal share state
    /// rather than racing two modifiers.
    private enum RemovalConfirmation: Identifiable {
        case provider(CloudProvider)
        case apiKey(CloudProvider)

        var id: String {
            switch self {
            case .provider(let provider): return "remove-provider.\(provider.id)"
            case .apiKey(let provider): return "remove-key.\(provider.id)"
            }
        }

        var provider: CloudProvider {
            switch self {
            case .provider(let provider), .apiKey(let provider):
                return provider
            }
        }

        var title: String {
            switch self {
            case .provider: return "Remove provider?"
            case .apiKey: return "Remove API key?"
            }
        }

        var message: String {
            switch self {
            case .provider(let provider):
                // Names every registration fact the removal deletes: prices and
                // context windows are lost with it, and they are typed by hand
                // from the provider's own price sheet with no other control to
                // retype them.
                return "\(provider.displayName) is removed together with its Keychain API key, its registered model list, its no-tools list, its vision marks, its reasoning ladders and refusals, and every model price and context window recorded or detected for it. Conversations pinned to its models will ask you to reselect a model."
            case .apiKey(let provider):
                return "The API key for \(provider.displayName) is deleted from the login Keychain. Its registered models stay in the picker but cannot answer until a new key is saved."
            }
        }
    }

    @ObservedObject private var localModelManager = LocalModelManager.shared
    @ObservedObject private var providerStore = CloudProviderStore.shared
    /// Observed so a reasoning write done in THIS pane (an override, a cleared
    /// refusal, a sync) redraws its own rows: the stores themselves are plain
    /// UserDefaults, and the signal is the one thing that reports them changing.
    @ObservedObject private var reasoningSignal = CloudReasoningSignal.shared
    /// Outlives this pane, so an unsaved edit survives a tab switch.
    @ObservedObject private var draftState = CloudSettingsDraftState.shared
    @State private var keyDrafts: [String: String] = [:]
    @State private var storedProviders: Set<String> = []
    @State private var testStates: [String: TestState] = [:]
    @State private var providerEditor: ProviderEditorTarget? = nil
    @State private var pendingConfirmation: RemovalConfirmation? = nil
    @AppStorage("dynamoe_cloud_resend_images") private var resendImages: Bool = true

    /// Per-provider in-progress context-window edits, keyed by provider id then
    /// by upstream model id. An entry is populated only while the user is
    /// editing a row and cleared per-model on Save; when absent, the field and
    /// Save both fall back to `CloudContextPolicy`'s stored value so a row
    /// never shows or overwrites a stale number.
    ///
    /// Shared rather than `@State` so a tab switch does not discard an edit the
    /// operator has typed but not saved (see `CloudSettingsDraftState`).
    private var windowDrafts: [String: [String: String]] {
        get { draftState.windowDrafts }
        nonmutating set { draftState.windowDrafts = newValue }
    }

    /// Confirmation line per MODEL (`provider/model`), so a Save that stored
    /// nothing (an unparseable value) says so on the row it belongs to instead
    /// of appearing to work — and without repeating on every row of a provider.
    private var windowFeedback: [String: String] {
        get { draftState.windowFeedback }
        nonmutating set { draftState.windowFeedback = newValue }
    }

    /// Per-provider in-progress reasoning-effort edits, keyed like
    /// `windowDrafts`; absent means the field reads storage.
    private var reasoningDrafts: [String: [String: String]] {
        get { draftState.reasoningDrafts }
        nonmutating set { draftState.reasoningDrafts = newValue }
    }

    /// Confirmation line per MODEL for the reasoning field, so a token the
    /// store dropped cannot look saved.
    private var reasoningFeedback: [String: String] {
        get { draftState.reasoningFeedback }
        nonmutating set { draftState.reasoningFeedback = newValue }
    }

    var body: some View {
        // Every model fact this pane draws is resolved ONCE per body pass, in
        // these two values, and handed to the cards that used to read the stores
        // themselves. The fields below are `@State`-bound, so a keystroke in one
        // of them re-evaluates the WHOLE pane: a per-row store read re-decoded
        // the provider's observed-ladder blob once per model per keystroke.
        let modelEntries = registeredModelEntries()
        let modelFacts = providerModelFacts(from: modelEntries)
        VStack(alignment: .leading, spacing: 22) {
            ForEach(providerStore.providers) { provider in
                providerCard(provider, facts: modelFacts[provider.id] ?? ProviderModelFacts())
            }

            requestBehaviourCard(entries: modelEntries)
            addProviderCard
            registeredModelsCard(facts: modelFacts)
        }
        .onAppear(perform: refreshState)
        .sheet(item: $providerEditor) { target in
            CloudAddProviderSheet(store: providerStore, provider: target.provider) { saved in
                // The URL may have changed, so a "Connected ✓" line from the
                // previous endpoint would be a claim about a server this
                // provider no longer points at.
                testStates[saved.id] = .untested
                refreshState()
            }
        }
        .alert(
            pendingConfirmation?.title ?? "",
            isPresented: Binding(
                get: { pendingConfirmation != nil },
                set: { if !$0 { pendingConfirmation = nil } }
            ),
            presenting: pendingConfirmation
        ) { confirmation in
            Button("Remove", role: .destructive) { confirmRemoval(confirmation) }
            Button("Cancel", role: .cancel) { pendingConfirmation = nil }
        } message: { confirmation in
            Text(confirmation.message)
        }
    }

    // MARK: - Cards

    /// Provider-independent request behaviour: what every cloud turn asks for,
    /// and where its cost and context ceiling come from.
    private func requestBehaviourCard(entries: [RegisteredModelEntry]) -> some View {
        SettingsCard(header: "Request Behaviour") {
            SettingsRow(
                title: "Re-send Images",
                subtitle: "A stateless provider has to be re-told about a picture on every request that should still see it, and those tokens are billed every time. Off sends only the newest user turn's pictures and replaces pictures from earlier turns with a one-line notice, so a text follow-up does not keep paying for a picture from an earlier question.",
                icon: "photo.on.rectangle.angled",
                iconTint: .cyan
            ) {
                Toggle("", isOn: $resendImages)
                    .labelsHidden()
                    .toggleStyle(.switch)
                    .accessibilityLabel("Re-send images on every request")
            }

            SettingsRowDivider()

            SettingsRow(
                title: "Context Window",
                subtitle: "A model's window sets both when the turn compacts and how large a reply it may ask for (20% of the window). Test & Sync Models records the window and output limit when the provider publishes them; type a value below to override one. A model with no recorded or published window is held to a \(CloudContextPolicy.unknownWindowReplyCeiling.formatted())-token reply budget and compacts only after the provider refuses a request. Each row also carries the model's reasoning-effort override: comma-separated values the provider accepts, empty to clear it and fall back to what was discovered.",
                icon: "ruler.fill",
                iconTint: .cyan
            ) { EmptyView() }

            // A card header followed by "record it per model below" and nothing
            // below it is a dead end: with no provider registered, say so and
            // point at the action that produces rows.
            if entries.isEmpty {
                SettingsRow(
                    title: "No registered models",
                    subtitle: "Register a provider's models with \u{201C}Test & Sync Models\u{201D} on a provider above; each one then gets its own window field here.",
                    icon: "square.stack.3d.up.slash",
                    iconTint: .gray
                ) { EmptyView() }
            } else {
                ForEach(Array(entries.enumerated()), id: \.element.id) { index, entry in
                    if index > 0 { SettingsRowDivider() }
                    registeredModelRow(entry)
                }
            }

            SettingsRowDivider()

            SettingsRow(
                title: "Prices",
                subtitle: "Cost reporting needs per-model prices in USD per million tokens: defaults write DRP.DynaMoE dynamoe_cloud_<provider>_pricing -string '{\"<model>\":{\"input\":0.27,\"cached_input\":0.07,\"output\":1.1}}'. A model with no price simply reports no cost.",
                icon: "dollarsign.circle.fill",
                iconTint: .cyan
            ) { EmptyView() }
        }
    }

    private func providerCard(_ provider: CloudProvider, facts: ProviderModelFacts) -> some View {
        SettingsCard(header: provider.displayName) {
            SettingsRow(
                title: "API Key",
                subtitle: "Created in the \(provider.displayName) dashboard; stored in the login Keychain and never written to disk. DynaMoE uses the OpenAI-compatible endpoint at \(provider.openAIBaseURL.absoluteString).",
                icon: "key.fill",
                iconTint: .cyan
            ) {
                HStack(spacing: 8) {
                    SecureField(
                        storedProviders.contains(provider.id) ? "Stored — enter to replace" : "sk-…",
                        text: draftBinding(for: provider.id)
                    )
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 200)
                    .accessibilityLabel("\(provider.displayName) API key")

                    Button("Save") { saveKey(for: provider) }
                        .disabled(draft(for: provider.id).isEmpty)

                    if storedProviders.contains(provider.id) {
                        Button("Remove") { pendingConfirmation = .apiKey(provider) }
                    }
                }
            }

            SettingsRowDivider()

            SettingsRow(
                title: "Connection",
                subtitle: connectionStatusText(for: provider),
                icon: "bolt.horizontal.circle.fill",
                iconTint: .cyan
            ) {
                HStack(spacing: 8) {
                    if testStates[provider.id] == .testing {
                        ProgressView()
                            .controlSize(.small)
                    }
                    Button("Test & Sync Models") { testAndSync(provider) }
                        .disabled(!storedProviders.contains(provider.id) || testStates[provider.id] == .testing)
                }
            }

            SettingsRowDivider()

            SettingsRow(
                title: "Models",
                subtitle: modelsSubtitle(for: facts),
                icon: "square.stack.3d.up.fill",
                iconTint: .cyan
            ) {
                HStack(spacing: 8) {
                    Button("Sync Models") { testAndSync(provider) }
                        .disabled(!storedProviders.contains(provider.id) || testStates[provider.id] == .testing)
                    if !facts.specs.isEmpty {
                        Button("Clear") { clearModels(for: provider) }
                            // Disabled mid-sync because the pass still writes
                            // this provider's observed ladders and model list
                            // when it finishes: a Clear pressed while it runs
                            // is partially undone a few seconds later.
                            .disabled(isTesting(provider))
                            // Clear is not "remove the provider": it forgets the
                            // catalog, while the facts that describe the MODELS
                            // (hand-typed prices, context windows, typed
                            // reasoning overrides) survive, so a re-sync does
                            // not lose them.
                            .help("Forgets the registered model list and any reasoning levels or refusals discovered for this endpoint. Recorded model prices, context windows and typed reasoning overrides are kept.")
                    }
                    if facts.reasoningRefused > 0 {
                        Button("Forget Reasoning Refusals") {
                            CloudReasoningPolicy.clearRefusals(forProviderId: provider.id)
                            CloudReasoningMemory.shared.allowReasoningEffort(
                                endpoint: provider.chatCompletionsURL.absoluteString
                            )
                            reasoningSignal.bump()
                        }
                        .disabled(isTesting(provider))
                        .help("Forgets models this endpoint refused reasoning_effort for. Test & Sync re-probes them too. Disabled mid-sync: probes still to run can record a refusal again, so the clear would look undone.")
                    }
                }
            }

            SettingsRowDivider()

            SettingsRow(
                title: "Prompt Caching",
                subtitle: "Requests carry a stable session-affinity header (unless this provider's setting is Off) so a router can keep this conversation on one replica. The setting beside this row can add OpenAI's prompt_cache_key where the endpoint accepts it; a provider that rejects the field is retried once without it and remembered for the rest of the process only when its refusal NAMES the field (a vague or transient 400 never latches it off). Cache reads are reported in the Request Log beside the input total.",
                icon: "internaldrive.fill",
                iconTint: .cyan
            ) {
                if providerStore.isBuiltIn(provider) {
                    HStack(spacing: 8) {
                        Text(provider.resolvedCacheHints.displayName)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(.secondary)
                        // A built-in's hint is fixed, so the picker that would
                        // forget a latch is unreachable. The latch is still a
                        // process-lifetime fact learned from a 400, and the
                        // operator may know it was wrong (the gateway had a bad
                        // minute); give them the one control the record needs.
                        Button("Forget Refusals") {
                            CloudCacheHintMemory.shared.allowCacheHints(
                                endpoint: provider.chatCompletionsURL.absoluteString
                            )
                        }
                        .controlSize(.small)
                        .disabled(isTesting(provider))
                        .help("Forgets this endpoint's remembered refusals of the prompt-cache key and session-affinity headers.")
                    }
                } else {
                    Picker("", selection: Binding(
                        get: { provider.resolvedCacheHints },
                        set: { try? providerStore.setCacheHints($0, for: provider) }
                    )) {
                        ForEach(CloudCacheHints.allCases, id: \.self) { hint in
                            Text(hint.displayName).tag(hint)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 230)
                    .accessibilityLabel("Prompt caching support for \(provider.displayName)")
                    // A mid-sync change is now tolerated by the post-fetch
                    // guard, but the catalog still describes the server this
                    // request asked, so keep the record stable while it runs.
                    .disabled(isTesting(provider))
                }
            }

            SettingsRowDivider()

            SettingsRow(
                title: "Workspace Data",
                subtitle: "With Agent Tools on, this provider receives the conversation plus verbatim tool output (file contents, search results, command output). Only enable it for a provider you trust with the workspace you open.",
                icon: "exclamationmark.shield.fill",
                iconTint: .orange
            ) {
                EmptyView()
            }

            SettingsRowDivider()

            if let docsURL = provider.docsURL {
                SettingsRow(
                    title: "Documentation",
                    subtitle: "API reference, model catalog, and dashboard access.",
                    icon: "book.fill",
                    iconTint: .cyan
                ) {
                    Link("Open API Docs", destination: docsURL)
                }

                SettingsRowDivider()
            }

            SettingsRow(
                title: "Provider",
                subtitle: "Identifier \(provider.id) · OpenAI-compatible base \(provider.openAIBaseURL.absoluteString). Built-in providers stay available and cannot be edited.",
                icon: "gearshape.2.fill",
                iconTint: .cyan
            ) {
                HStack(spacing: 8) {
                    Button("Edit") { providerEditor = .edit(provider) }
                        .disabled(providerStore.isBuiltIn(provider) || isTesting(provider))
                    Button("Remove") { pendingConfirmation = .provider(provider) }
                        .disabled(providerStore.isBuiltIn(provider) || isTesting(provider))
                }
            }
        }
    }

    /// The generic seam: any endpoint that speaks OpenAI Chat Completions and
    /// lists models over GET /models can be added without a code change.
    private var addProviderCard: some View {
        SettingsCard(header: "Add a Provider") {
            SettingsRow(
                title: "OpenAI-Compatible Endpoint",
                subtitle: "DynaMoE drives an added provider through POST chat/completions with an Authorization: Bearer key and reads its catalog from GET models. Paste the API base including its version segment; OpenCode Zen, for example, is https://opencode.ai/zen/v1.",
                icon: "plus.circle.fill",
                iconTint: .cyan
            ) {
                Button("Add Provider…") { providerEditor = .add }
            }
        }
    }

    private func registeredModelsCard(facts: [String: ProviderModelFacts]) -> some View {
        SettingsCard(header: "Registered Cloud Models") {
            ForEach(Array(providerStore.providers.enumerated()), id: \.element.id) { index, provider in
                let specs = facts[provider.id]?.specs ?? []
                SettingsRow(
                    title: provider.displayName,
                    subtitle: specs.isEmpty
                        ? "Nothing registered yet. Press \"Test & Sync Models\" to register the provider's chat models (embedding, speech, rerank, and image models are skipped)."
                        : "Mark which models accept image input. No provider catalog publishes modalities, so this is opt-in; a model that rejects an image is un-marked automatically and the turn retries without it. Use the minus button to drop a model the provider does not serve on this wire; its recorded context window and price are removed with it, so re-adding the same id starts clean.",
                    icon: "cloud.fill",
                    iconTint: .cyan
                ) {
                    VStack(alignment: .trailing, spacing: 6) {
                        Text(specs.isEmpty ? "None" : "\(specs.count) registered")
                            .font(.system(size: 11))
                            .foregroundStyle(specs.isEmpty ? .secondary : .primary)
                        // A provider can register dozens of models; without a bound
                        // the settings row grows past the window and the toggles at
                        // the bottom become unreachable.
                        ScrollView {
                            VStack(alignment: .trailing, spacing: 6) {
                                ForEach(specs, id: \.providerModelId) { spec in
                                    HStack(spacing: 6) {
                                        Toggle(isOn: visionBinding(for: spec, provider: provider)) {
                                            Text(spec.displayName)
                                                .font(.system(size: 10.5))
                                                .lineLimit(1)
                                                .truncationMode(.middle)
                                        }
                                        .toggleStyle(.switch)
                                        .controlSize(.mini)
                                        .help("Let this model receive images")

                                        Button {
                                            CloudModelRegistry.removeRegisteredModel(
                                                spec.providerModelId,
                                                for: provider
                                            )
                                            clearModelDrafts(
                                                forProviderId: provider.id,
                                                modelId: spec.providerModelId
                                            )
                                            LocalModelManager.shared.scanLocalModels()
                                        } label: {
                                            Image(systemName: "minus.circle")
                                                .font(.system(size: 10.5))
                                        }
                                        .buttonStyle(.borderless)
                                        .help("Remove this model from the picker")
                                    }
                                }
                            }
                        }
                        .frame(maxHeight: 180)
                    }
                }
                if index < providerStore.providers.count - 1 {
                    SettingsRowDivider()
                }
            }
        }
    }

    /// Vision is a per-model registration fact: persistence and immediate
    /// composer refresh go through the same rescan the key actions use.
    private func visionBinding(for spec: CloudModelSpec, provider: CloudProvider) -> Binding<Bool> {
        Binding(
            get: {
                CloudModelRegistry.modelIdsWithVisionSupport(for: provider)
                    .contains(spec.providerModelId)
            },
            set: { supported in
                CloudModelRegistry.setVisionSupport(
                    supported,
                    forModel: spec.providerModelId,
                    provider: provider
                )
                LocalModelManager.shared.scanLocalModels()
            }
        )
    }

    // MARK: - Bindings & State

    private func draftBinding(for providerId: String) -> Binding<String> {
        Binding(
            get: { keyDrafts[providerId] ?? "" },
            set: { keyDrafts[providerId] = $0 }
        )
    }

    private func draft(for providerId: String) -> String {
        (keyDrafts[providerId] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func registeredSpecs(for provider: CloudProvider) -> [CloudModelSpec] {
        CloudModelRegistry.registeredSpecs(for: provider)
    }

    /// One registered model's window facts, resolved ONCE per body pass so the
    /// row does not re-parse the provider's `model=window` string on every
    /// keystroke in any of the fields beside it.
    ///
    /// Identity is provider + upstream id, which is unique because a model id
    /// belongs to exactly one provider.
    private struct RegisteredModelEntry: Identifiable {
        var provider: CloudProvider
        var spec: CloudModelSpec
        /// The entry as it is STORED, unparsed — `"128000"` or `"12k"` or nil.
        ///
        /// Kept beside `windowSource` because the two answer different questions
        /// and the row needs both. `windowSource` is what the send path will use;
        /// `rawRecorded` is what the operator typed. A row that showed only the
        /// parse view rendered a stored `zen-model=12k` as an EMPTY field, so the
        /// typo was invisible and the next Save — reading "no stored value" from
        /// that empty field — took the clear branch and deleted it. The invariant
        /// that a typo is the operator's to fix, not this button's to erase, has
        /// to hold for this row too, not just its neighbours.
        var rawRecorded: String?
        /// What the provider's `/models` catalog last said about this model,
        /// when a sync recorded an answer. A hand-recorded window outranks it;
        /// this is what makes the row and the ceiling work without the operator
        /// having to find and type a number the provider already publishes.
        var observed: CloudContextPolicy.ModelLimits?
        /// The window the send path resolves, together with WHERE it came from.
        ///
        /// Resolved through `CloudContextPolicy.windowSource(recorded:observed:fallback:)`
        /// — the same rule `windowSource(forModelId:providerId:)` applies on the
        /// send path — so this row cannot report a different number than the turn
        /// is priced against. The source is carried, not only the number, because
        /// "no window of its own" and "no window at all" are two different
        /// budgets and one must not be printed as the other.
        var windowSource: CloudContextPolicy.WindowSource
        /// The reasoning state the send path resolves: a ladder, a definite
        /// "no control", or nothing discovered. Kept as the enum rather than
        /// the ladder alone because `.noControl` is an ANSWER: a row that only
        /// knew "no ladder" called a catalog-declared `reasoning: false`
        /// undiscovered and promised a probe the sync will never run for it.
        var reasoningChoices: CloudReasoningChoices
        /// The operator's override as the SEND path reads it.
        var rawReasoningOverride: [String]?
        /// The operator's override as the FIELD shows it, unparsed: an entry a
        /// newer build wrote is visible and re-submittable instead of absent.
        var rawReasoningText: String?
        /// The stored override is a shape this build cannot decode. Save
        /// refuses to read the untouched field as "clear it".
        var hasUnreadableReasoningOverride: Bool
        /// The endpoint refused `reasoning_effort` for this model by name.
        var reasoningRefused: Bool

        /// The ladder the send path resolves, when one is known.
        var reasoning: CloudReasoningLadder? { reasoningChoices.ladder }

        var id: String { "\(provider.id)/\(spec.providerModelId)" }
        /// What the field shows when the user has not typed into it: the stored
        /// TEXT, so a window recorded out of band (or by a Sync that arrived
        /// after this pane opened) can never sit beside an empty field — and so a
        /// value this build cannot parse is visible and correctable instead of
        /// silently absent.
        var recordedText: String { rawRecorded ?? "" }
        /// Whether the text the FIELD shows is a value this build cannot read.
        ///
        /// Asked of the raw text alone, not of `windowSource`. A duplicated
        /// model id whose later entry is junk (`a=200000; a=12k`) stores a field
        /// reading `12k` while the parse view — which takes the last READABLE
        /// entry — reports 200,000; deriving this from the parse view said the
        /// row was healthy and printed "200,000 tokens" beside a field holding
        /// `12k`. Both facts are true and the subtitle now states both: the
        /// field's text is unusable, and the budget comes from the entry that is:
        /// the subtitle names the rejected text first, then that budget.
        var hasUnreadableRecord: Bool {
            rawRecorded != nil && !CloudContextPolicy.isUsableWindow(rawRecorded)
        }
        var budget: Int {
            CloudContextPolicy.maximumOutputTokens(
                window: windowSource.window,
                outputLimit: observed?.maxOutput
            )
        }
        /// What the empty field says. Only a window the provider actually
        /// published earns "detected": an output-limit-only entry is capacity
        /// evidence, but it is not a window, and saying "detected" beside an
        /// empty field implied one had been.
        var placeholder: String {
            guard let observedWindow = observed?.contextWindow,
                  observedWindow >= CloudContextPolicy.minimumPlausibleWindow else {
                return "none"
            }
            return "detected"
        }
        /// What the row says about the window and the budget it yields.
        ///
        /// Exhaustive over `WindowSource`: a window the model recorded, one the
        /// provider published and one the global fallback supplied are different
        /// facts and get different sentences, and "nothing recorded" is a
        /// fourth budget.
        var subtitle: String {
            if hasUnreadableRecord {
                return "Stored value “\(recordedText)” is not a usable window — fix it or clear the field. Reply budget \(budget.formatted())."
            }
            switch windowSource {
            case .model(let window):
                if let maxOutput = observed?.maxOutput, budget == maxOutput {
                    return "\(window.formatted()) tokens, but the provider publishes a \(maxOutput.formatted())-token output limit; reply budget \(budget.formatted())."
                }
                return "\(window.formatted()) tokens — reply budget \(budget.formatted())."
            case .observed(let window):
                if let maxOutput = observed?.maxOutput, budget == maxOutput {
                    return "\(window.formatted()) tokens detected from the provider, whose \(maxOutput.formatted())-token output limit caps the reply budget at \(budget.formatted()). Enter a value to override."
                }
                return "\(window.formatted()) tokens detected from the provider's catalog, reply budget \(budget.formatted()). Enter a value to override."
            case .global(let window):
                if let maxOutput = observed?.maxOutput, budget == maxOutput {
                    return "No window of its own — the global \(window.formatted()) applies, but the provider publishes a \(maxOutput.formatted())-token output limit; reply budget \(budget.formatted())."
                }
                return "No window of its own — the global \(window.formatted()) applies, reply budget \(budget.formatted())."
            case .none:
                if let maxOutput = observed?.maxOutput, budget == maxOutput {
                    return "No window recorded, but the provider publishes a \(maxOutput.formatted())-token output limit; reply budget \(budget.formatted())."
                }
                return "No window recorded — reply budget \(budget.formatted())."
            }
        }

        /// The override field's text.
        var reasoningText: String { rawReasoningText ?? "" }

        /// Whether anything has been DISCOVERED about this model's ladder, as
        /// opposed to the assumption this build ships in its fallback table.
        ///
        /// The provider's subtitle counts these, so the two sources have to be
        /// told apart here: a `table` row is a pattern match on the model id,
        /// not an answer from the endpoint.
        var hasDiscoveredReasoning: Bool {
            if rawReasoningOverride != nil { return true }
            switch reasoning?.source {
            case .catalog, .probe, .override: return true
            default: return false
            }
        }

        /// What the empty reasoning field says: the discovered ladder, the
        /// refusal, or nothing known.
        var reasoningPlaceholder: String {
            if let reasoning, !reasoning.options.isEmpty {
                return reasoning.options.joined(separator: ", ")
            }
            return reasoningRefused ? "refused" : "none"
        }

        /// One line naming where the ladder came from, so a discovered value
        /// is never mistaken for an assumed one.
        var reasoningStatus: String {
            if hasUnreadableReasoningOverride {
                return "Stored override “\(reasoningText)” cannot be read by this build, so it is shown but not sent — type the list again to replace it."
            }
            if let reasoning {
                let list = reasoning.options.isEmpty ? "none" : reasoning.options.joined(separator: ", ")
                // An override outranks a refusal -- the operator's claim is what
                // the send path puts on the wire -- so the row has to say the
                // refusal happened, or the two facts are silently merged.
                if reasoning.source == .override, reasoningRefused {
                    return "Effort override: \(list). This endpoint has refused reasoning_effort for this model; the override is still sent, so the next turn tests it."
                }
                switch reasoning.source {
                case .override: return "Effort override: \(list)."
                case .catalog: return "Effort published by the provider: \(list)."
                case .probe: return "Effort learned from the provider's refusal: \(list)."
                case .table: return "Effort assumed: \(list) — run Test & Sync to confirm."
                case .unknown: return "Effort recorded: \(list)."
                }
            }
            if reasoningRefused {
                return "The provider refused reasoning_effort for this model; Test & Sync re-probes it, and Forget Reasoning Refusals clears it."
            }
            if case .noControl = reasoningChoices {
                return "No reasoning control: the provider publishes none for this model, so nothing is sent and Test & Sync will not probe it. Type a list to override it."
            }
            return "Effort unknown; Test & Sync probes for it."
        }

        /// A definite "no control" that came from the catalog rather than a
        /// refusal, for the provider subtitle's counts.
        var hasPublishedNoReasoningControl: Bool {
            guard !reasoningRefused, !hasUnreadableReasoningOverride else { return false }
            if case .noControl = reasoningChoices { return true }
            return false
        }
    }

    /// Every registered model across every provider, flattened so the window
    /// rows can be one `ForEach` (a nested `for` is control flow inside a
    /// `ViewBuilder` and does not compile).
    ///
    /// Each provider's `model=window` string is parsed ONCE here and the result
    /// is carried on the entry. Reading it per row meant N full splits and
    /// parses for N models on every evaluation, and a text field re-evaluates
    /// its row on every keystroke.
    private func registeredModelEntries() -> [RegisteredModelEntry] {
        let globalWindow = CloudContextPolicy.globalWindow(defaults: .standard)
        return providerStore.providers.flatMap { provider -> [RegisteredModelEntry] in
            // Both views of the same key, read once: the parse view decides the
            // budget, the raw view decides what the field shows and whether a
            // Save may clear it.
            let recordedWindows = CloudContextPolicy.overrides(for: provider.id)
            let rawWindows = CloudContextPolicy.rawOverrides(for: provider.id)
            let observedLimits = CloudContextPolicy.observedLimits(forProviderId: provider.id)
            // The reasoning stores are read ONCE per provider, then resolved per
            // model through the same pure precedence chain the send path uses.
            let observedReasoning = CloudReasoningPolicy.observedLadders(forProviderId: provider.id)
            let reasoningOverrides = CloudReasoningPolicy.overrides(forProviderId: provider.id)
            // The editor's view of the same store, read once for the whole
            // provider: an entry a newer build wrote is visible in the field
            // instead of looking absent, and Save can refuse to erase it.
            let reasoningEditor = CloudReasoningPolicy.overrideEditor(forProviderId: provider.id)
            let refusedReasoning = CloudReasoningPolicy.refusedModels(forProviderId: provider.id)
            return registeredSpecs(for: provider).map { spec in
                // `overrides(for:)` already drops anything below
                // `minimumPlausibleWindow`, so a value it returned is capacity
                // and the fallback only applies when the model has none.
                let recorded = recordedWindows[spec.providerModelId]
                let observed = observedLimits[spec.providerModelId]
                return RegisteredModelEntry(
                    provider: provider,
                    spec: spec,
                    rawRecorded: rawWindows[spec.providerModelId],
                    observed: observed,
                    windowSource: CloudContextPolicy.windowSource(
                        recorded: recorded,
                        observed: observed?.contextWindow,
                        fallback: globalWindow
                    ),
                    reasoningChoices: CloudReasoningPolicy.resolveChoices(
                        modelId: spec.providerModelId,
                        override: reasoningOverrides[spec.providerModelId],
                        refused: refusedReasoning.contains(spec.providerModelId),
                        observed: observedReasoning[spec.providerModelId],
                        fallback: CloudReasoningFallback.ladder(
                            provider: provider,
                            modelId: spec.providerModelId
                        )
                    ),
                    rawReasoningOverride: reasoningOverrides[spec.providerModelId],
                    rawReasoningText: reasoningEditor.texts[spec.providerModelId],
                    hasUnreadableReasoningOverride: reasoningEditor.unreadable.contains(spec.providerModelId),
                    reasoningRefused: refusedReasoning.contains(spec.providerModelId)
                )
            }
        }
    }

    /// What one provider's registered models say about reasoning, counted ONCE
    /// per body pass.
    ///
    /// `registeredModelEntries()` is that pass: it reads the three reasoning
    /// stores (one of them a JSON blob) and the window stores once per provider
    /// and resolves every row through the same pure precedence chain the send
    /// path uses. These counts are DERIVED from it rather than read again:
    /// every field in this pane is `@State`-bound, so a keystroke in any of them
    /// re-evaluates the whole pane, and a subtitle that read the stores per
    /// provider card re-decoded the observed-ladder blob on every keystroke.
    private struct ProviderModelFacts {
        var specs: [CloudModelSpec] = []
        /// Models with a DISCOVERED ladder: one the provider published, one a
        /// probe learned, or one the operator typed. A fallback-table row is an
        /// assumption this build ships, so it is not counted as discovered.
        var reasoningKnown = 0
        /// Models a provider PUBLISHED as having no reasoning control. An
        /// answer, so the subtitle must not promise a probe for them.
        var reasoningNoControl = 0
        /// Models this endpoint refused `reasoning_effort` for. Read from the
        /// refusal store rather than counted from `specs`, because a refusal
        /// outlives a registration and the Forget button is the only control
        /// that clears a model's.
        var reasoningRefused = 0
    }

    private func providerModelFacts(from entries: [RegisteredModelEntry]) -> [String: ProviderModelFacts] {
        var rowsByProvider: [String: [RegisteredModelEntry]] = [:]
        for entry in entries {
            rowsByProvider[entry.provider.id, default: []].append(entry)
        }
        var facts: [String: ProviderModelFacts] = [:]
        for provider in providerStore.providers {
            let rows = rowsByProvider[provider.id] ?? []
            facts[provider.id] = ProviderModelFacts(
                specs: rows.map(\.spec),
                reasoningKnown: rows.filter(\.hasDiscoveredReasoning).count,
                reasoningNoControl: rows.filter(\.hasPublishedNoReasoningControl).count,
                reasoningRefused: CloudReasoningPolicy.refusedModels(forProviderId: provider.id).count
            )
        }
        return facts
    }

    /// One model's context window, editable. This used to be a subtitle telling
    /// the user to run `defaults write`; that was acceptable while the window
    /// only drove compaction, but it now also sets the Max Output Tokens ceiling,
    /// so a knob nobody can find would leave every cloud model on the
    /// no-window budget.
    @ViewBuilder
    private func registeredModelRow(_ entry: RegisteredModelEntry) -> some View {
        let provider = entry.provider
        let spec = entry.spec
        // The window the TURN uses (the model's own, else the global fallback),
        // not the value this save would store: the row reports what will actually
        // be sent with, and names the fallback rather than implying it, because
        // "no window of its own" and "no window at all" are two different
        // budgets.
        SettingsRow(
            title: spec.displayName,
            // The unreadable case comes FIRST and names the budget the turn
            // will really use, because the two can differ: the field may hold a
            // typo while a valid entry for the same model is what prices the
            // send. Saying "no window recorded" beside a field holding `12k` is
            // the contradiction that made the typo look like an empty row.
            subtitle: entry.subtitle
        ) {
            VStack(alignment: .trailing, spacing: 3) {
                HStack(spacing: 6) {
                    TextField(
                        entry.placeholder,
                        text: Binding(
                            get: {
                                // A draft is an EDIT. With none, the field reads
                                // the same storage the subtitle and the ceiling
                                // read, so the two cannot disagree after a Sync
                                // or a `defaults write` lands mid-session.
                                windowDrafts[provider.id]?[spec.providerModelId] ?? entry.recordedText
                            },
                            set: { newValue in
                                windowDrafts[provider.id, default: [:]][spec.providerModelId] = newValue
                            }
                        )
                    )
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 12, design: .monospaced))
                    .multilineTextAlignment(.trailing)
                    .frame(width: 96)
                    .accessibilityLabel("Context window for \(spec.displayName)")

                    Button("Save") { saveWindow(for: provider, modelId: spec.providerModelId) }
                        .controlSize(.small)
                        .accessibilityLabel("Save context window for \(spec.displayName)")
                        .help("Saves the context window for \(spec.displayName)")
                }

                if let feedback = windowFeedback[entry.id] {
                    Text(feedback)
                        .font(.system(size: 9))
                        .foregroundColor(.secondary)
                        .lineLimit(2)
                        .frame(maxWidth: 240, alignment: .trailing)
                        .fixedSize(horizontal: false, vertical: true)
                }

                HStack(spacing: 6) {
                    TextField(
                        entry.reasoningPlaceholder,
                        text: Binding(
                            get: {
                                reasoningDrafts[provider.id]?[spec.providerModelId]
                                    ?? entry.reasoningText
                            },
                            set: { newValue in
                                reasoningDrafts[provider.id, default: [:]][spec.providerModelId] = newValue
                            }
                        )
                    )
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 12, design: .monospaced))
                    .multilineTextAlignment(.trailing)
                    .frame(width: 140)
                    .accessibilityLabel("Reasoning effort for \(spec.displayName)")

                    Button("Save") { saveReasoning(for: provider, modelId: spec.providerModelId) }
                        .controlSize(.small)
                        .accessibilityLabel("Save reasoning effort for \(spec.displayName)")
                        .help("Saves the reasoning effort list for \(spec.displayName)")
                }

                Text(entry.reasoningStatus)
                    .font(.system(size: 9))
                    .foregroundColor(.secondary)
                    // No line cap: the longest status names the source, the
                    // values AND why a refusal does not win an override, which
                    // is ~170 characters and was silently clipped at two lines.
                    .frame(maxWidth: 240, alignment: .trailing)
                    .fixedSize(horizontal: false, vertical: true)

                if let feedback = reasoningFeedback[entry.id] {
                    Text(feedback)
                        .font(.system(size: 9))
                        .foregroundColor(.secondary)
                        .lineLimit(2)
                        .frame(maxWidth: 240, alignment: .trailing)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }

    private func refreshState() {
        // Re-read the persisted list so a `defaults write` made outside the
        // app is visible the next time this pane appears.
        providerStore.reloadFromStorage()
        storedProviders = Set(providerStore.providers.filter {
            CloudSecretStore.shared.exists(providerId: $0.id)
        }.map(\.id))
        // In-progress edits are deliberately NOT dropped. They live in
        // `CloudSettingsDraftState` precisely so a tab switch, which tears this
        // view down and takes `@State` with it, does not discard text the
        // operator has typed but not saved. A field with no draft still reads
        // through to storage, and a successful Save or a model removal clears
        // the draft it belongs to (`clearWindowDraft`/`clearReasoningDraft`),
        // so nothing here can go stale against the row beside it.
    }

    /// Resolves the string a Save click should persist: an explicit edit draft
    /// wins (including an empty draft that intentionally clears the stored
    /// value), whereas `nil` means the field was never edited and keeps the
    /// stored window it is displaying.
    ///
    /// `stored` is the RAW stored text, not the parsed window. Handing this the
    /// parse view meant a stored `12k` arrived as `nil`, the field having shown
    /// nothing for it, so an unedited Save resolved to `""` and cleared the typo
    /// the operator was supposed to fix. With the raw text, an unedited Save
    /// re-submits `12k` and the validation below refuses it — which is the
    /// behaviour the neighbouring-row invariant already promised.
    static func effectiveWindowInput(draft: String?, stored: String?) -> String {
        draft ?? stored ?? ""
    }

    /// Stores one model's context window, or removes it when the field is empty
    /// (empty means "no recorded window", which is a real state: the reply
    /// budget and the compaction pre-flight both treat it differently).
    ///
    /// Writes through `setOverride`, never through `overrides(for:)` +
    /// `setOverrides`: that pair drops every entry the reader cannot parse, so
    /// saving one row silently deleted a neighbour's hand-typed window (and an
    /// operator's typo, which is theirs to fix, not this button's to erase).
    ///
    /// Only the saved model's draft is replaced. Refreshing the whole provider's
    /// drafts would discard an in-progress edit on a sibling row.
    private func saveWindow(for provider: CloudProvider, modelId: String) {
        let rawInput = Self.effectiveWindowInput(
            draft: windowDrafts[provider.id]?[modelId],
            stored: CloudContextPolicy.rawOverrides(for: provider.id)[modelId]
        )
        let typed = rawInput.trimmingCharacters(in: .whitespacesAndNewlines)
        let feedbackKey = "\(provider.id)/\(modelId)"

        var stored: Int?
        if typed.isEmpty {
            CloudContextPolicy.setOverride(
                model: modelId,
                window: nil,
                providerId: provider.id
            )
        } else if CloudContextPolicy.isUsableWindow(typed),
            let window = CloudContextPolicy.parseWindowValue(typed) {
            guard CloudContextPolicy.setOverride(
                model: modelId,
                window: window,
                providerId: provider.id
            ) else {
                // The parser would drop it, so storing it would look saved and
                // read back as absent.
                windowFeedback[feedbackKey] = "Not saved: enter a whole number of at least \(CloudContextPolicy.minimumPlausibleWindow.formatted()) tokens."
                return
            }
            stored = window
        } else {
            windowFeedback[feedbackKey] = "Not saved: enter a whole number of at least \(CloudContextPolicy.minimumPlausibleWindow.formatted()) tokens."
            return
        }

        // The budget this row reports must be the one the send path will use,
        // which resolves the per-model window AND the global fallback. Asking
        // the override alone advertised 16,384 for a model the turn would send
        // 40,000 to, and disagreed with the same model's row in Settings.
        // `windowSource` carries WHERE the value came from as well, so the
        // cleared-with-a-fallback line below names the fallback from the source
        // itself rather than re-deriving it and force-unwrapping a non-nil one.
        let windowSource = CloudContextPolicy.windowSource(
            forModelId: modelId,
            providerId: provider.id
        )
        let observed = CloudContextPolicy.observedLimit(
            forModelId: modelId,
            providerId: provider.id
        )
        let budget = CloudContextPolicy.maximumOutputTokens(
            window: windowSource.window,
            outputLimit: observed?.maxOutput
        )

        // Only this model's draft, and it is REMOVED rather than written back:
        // the field reads storage when it has no draft, so the row now shows
        // exactly what was stored and there is nothing left to drift. Assigning
        // the whole provider's map would also discard an in-progress edit on a
        // sibling row that shares the provider.
        clearWindowDraft(forProviderId: provider.id, modelId: modelId)

        // A save with no window of its own lands on the global fallback, and a
        // budget line that did not say so would read as if this row's clearing
        // chose the number.
        if typed.isEmpty {
            if case .observed(let window) = windowSource, stored == nil {
                windowFeedback[feedbackKey] = "Cleared; the provider's \(window.formatted())-token window applies, reply budget \(budget.formatted())."
            } else if case .global(let global) = windowSource, stored == nil {
                windowFeedback[feedbackKey] = "Cleared — the global \(global.formatted()) applies, reply budget \(budget.formatted())."
            } else {
                windowFeedback[feedbackKey] = "Cleared — reply budget now \(budget.formatted())."
            }
        } else {
            windowFeedback[feedbackKey] = "Saved — reply budget up to \(budget.formatted())."
        }
    }

    /// Stores one model's reasoning-effort override (empty clears it).
    ///
    /// A successful save also forgets a refusal: the operator is stating what
    /// the model accepts, which outranks a 400 the endpoint once sent. The
    /// store's single-key write preserves neighbour entries this build cannot
    /// decode, the same invariant `saveWindow` relies on.
    private func saveReasoning(for provider: CloudProvider, modelId: String) {
        let feedbackKey = "\(provider.id)/\(modelId)"
        let editor = CloudReasoningPolicy.overrideEditor(forProviderId: provider.id)
        let draft = reasoningDrafts[provider.id]?[modelId]
        // An entry a newer build wrote is shown in the field but this build
        // cannot rewrite it. Treating the untouched field as empty used to
        // DELETE it; the operator has to type the replacement instead.
        if draft == nil, editor.unreadable.contains(modelId) {
            reasoningFeedback[feedbackKey] = "Not saved: the stored override was written by a newer version and cannot be read here. Type the list to replace it."
            return
        }
        let raw = draft ?? editor.texts[modelId] ?? ""
        let words = raw
            .split(whereSeparator: { $0 == "," || $0 == ";" || $0 == "|" })
            .map(String.init)
        guard CloudReasoningPolicy.setOverride(
            model: modelId,
            options: words,
            providerId: provider.id
        ) else {
            reasoningFeedback[feedbackKey] = "Not saved: the override could not be stored."
            return
        }
        if !words.isEmpty {
            CloudReasoningPolicy.clearRefusal(model: modelId, providerId: provider.id)
            // The operator is stating what THIS model accepts; the process
            // latch learned from one earlier 400 must not outvote them. Scoped
            // to the model, because a neighbour's latch is still backed by its
            // own durable refusal and re-arming the field for it would spend
            // another failed request to learn the same fact.
            CloudReasoningMemory.shared.allowReasoningEffort(
                endpoint: provider.chatCompletionsURL.absoluteString,
                model: modelId
            )
        }
        // Only this model's draft, and it is REMOVED rather than written back,
        // for the reason `saveWindow` gives: the field reads storage when it has
        // no draft, so there is nothing left to drift.
        clearReasoningDraft(forProviderId: provider.id, modelId: modelId)
        switch CloudReasoningPolicy.resolveChoices(modelId: modelId, provider: provider) {
        case .ladder(let ladder):
            reasoningFeedback[feedbackKey] = "Saved; the menu offers \(ladder.options.joined(separator: ", "))."
        case .noControl:
            // Reached by CLEARING the override, and by an endpoint that refused
            // the field. Either way there is no menu to describe, so the
            // feedback must not claim one was saved.
            reasoningFeedback[feedbackKey] = "Cleared; this model has no reasoning control to offer."
        case .unknown:
            reasoningFeedback[feedbackKey] = "Cleared; no reasoning ladder is known for this model."
        }
        // The composer caches the ladder it resolved; this is the signal that
        // makes it re-resolve. A model rescan would do it too, but that walks
        // the whole Hugging Face cache and probes the Keychain for every
        // provider to answer one UserDefaults read.
        reasoningSignal.bump()
    }

    private func saveKey(for provider: CloudProvider) {
        let key = draft(for: provider.id)
        guard !key.isEmpty else { return }
        do {
            try CloudSecretStore.shared.set(key, providerId: provider.id)
            keyDrafts[provider.id] = ""
            storedProviders.insert(provider.id)
            testStates[provider.id] = .untested
            // Models only surface once a credential exists; re-scan so a key
            // saved after a sync makes the composer's list appear immediately.
            LocalModelManager.shared.scanLocalModels()
            // A key for api.subq.ai also unlocks subq_decide; arm it now rather
            // than requiring a relaunch.
            AgentHarness.shared.syncSubQDecideAvailability()
        } catch {
            testStates[provider.id] = .failure(error.localizedDescription)
        }
    }

    private func removeKey(for provider: CloudProvider) {
        CloudSecretStore.shared.delete(providerId: provider.id)
        storedProviders.remove(provider.id)
        keyDrafts[provider.id] = ""
        testStates[provider.id] = .untested
        // Drop this provider's entries from the composer immediately.
        LocalModelManager.shared.scanLocalModels()
        AgentHarness.shared.syncSubQDecideAvailability()
    }

    /// Whether a provider record still describes the endpoint a sync started
    /// against: identity and endpoints, not the whole record, because the
    /// Prompt Caching picker is a fact about the same server.
    private func providerIsStillCurrent(_ provider: CloudProvider) -> Bool {
        providerStore.providers.contains {
            $0.id == provider.id
                && $0.openAIBaseURL == provider.openAIBaseURL
                && $0.anthropicBaseURL == provider.anthropicBaseURL
        }
    }

    /// Validates the key and registers the provider's live model catalog in
    /// one pass: GET /models both proves the credential and returns every
    /// model the provider serves, so there is nothing for the user to type.
    private func testAndSync(_ provider: CloudProvider) {
        let client: CloudChatClient
        switch CloudChatClient.makeStoredResult(provider: provider) {
        case .success(let ready):
            client = ready
        case .failure(let failure):
            testStates[provider.id] = .failure(failure.localizedDescription)
            return
        }
        testStates[provider.id] = .testing
        Task {
            let result = await client.fetchModelCatalog()
            // The request can outlive the provider: the card is only disabled
            // while testing, but Settings can be closed, storage reloaded, or
            // the record replaced. Writing the catalog for a record that is
            // gone (or now points somewhere else) would stamp one server's
            // models onto another and leave a stale "Connected" row for a
            // future provider that reuses the identifier.
            //
            // Compared by identity and endpoints, not by the whole record: the
            // Prompt Caching picker is a fact about the same server, and
            // flipping it mid-sync used to discard the catalog this request
            // had just fetched.
            guard providerIsStillCurrent(provider) else {
                testStates[provider.id] = .untested
                return
            }
            switch result {
            case .success(let catalog):
                guard !catalog.isEmpty else {
                    testStates[provider.id] = .failure("The provider returned an empty model list.")
                    return
                }
                // The catalog also lists embeddings, rerankers, speech, and
                // image generators; registering those makes them pickable chat
                // models that fail on the first send.
                let ids = catalog.map(\.id)
                let chatIds = CloudModelRegistry.chatModelIds(from: ids)
                let chatIdSet = Set(chatIds)

                // Reasoning discovery runs BEFORE any write, because a probe
                // pass can outlive the provider record; the guard above is
                // re-checked after it. What the catalog published is taken
                // first, then one probe per registered model still lacking an
                // answer. The probe is a deliberately-refused request: a 4xx
                // never reaches inference, so it normally costs nothing. The
                // budget, the deadline and the stop rule bound a provider
                // having a bad day.
                //
                // What the store held when this pass started. Two uses, and
                // NEITHER is the write: the pre-probe snapshot seeds "which
                // models already have an answer" (so the budget is spent on the
                // unknowns), and its retired models plus the catalog entries the
                // provider stopped publishing are the only things this pass may
                // withdraw.
                let storedBefore = CloudReasoningPolicy.observedLadders(forProviderId: provider.id)
                var known: [String: CloudReasoningLadder] = storedBefore
                    .filter { chatIdSet.contains($0.key) }
                let published = CloudReasoningCatalog.ladders(from: catalog)
                for (modelId, ladder) in published where chatIdSet.contains(modelId) {
                    known[modelId] = ladder
                }
                // A ladder the provider has STOPPED publishing is withdrawn for
                // the models this pass re-registered. Only a CATALOG-sourced
                // entry: a probe's answer and the operator's override are not
                // the catalog's to retract. Removing it from `known` is what
                // lets the probe ask again; the store needs it NAMED as a
                // withdrawal, because the final write merges and a local
                // removal alone never reached disk.
                for modelId in chatIdSet where published[modelId] == nil {
                    if known[modelId]?.source == .catalog {
                        known.removeValue(forKey: modelId)
                    }
                }
                // The operator pressed Test & Sync: that is the request to ask
                // the provider again, so the in-process latch from an earlier
                // refusal is dropped before the probes.
                CloudReasoningMemory.shared.allowReasoningEffort(
                    endpoint: provider.chatCompletionsURL.absoluteString
                )
                let overrides = CloudReasoningPolicy.overrides(forProviderId: provider.id)
                // Models whose probe returned a ladder. The refusal they answer
                // is cleared BELOW, not inside `applyProbeOutcome`: a ladder is
                // batched into the whole-map write after the loop, so the shared
                // application never sees one here, and this set is the only
                // record of the refusals that write makes stale.
                var learned: Set<String> = []
                var probeBudget = 40
                // A count is not a time bound: forty probes at the request
                // timeout is minutes of a card reading "testing". The deadline
                // keeps a slow provider from making Test & Sync look hung.
                let probeDeadline = Date().addingTimeInterval(30)
                var stopProbing = false
                // A model whose endpoint REFUSED the field is re-asked even
                // when the catalog published a ladder for it: `resolve` puts
                // the refusal first, so leaving it out of this pass meant it
                // was never probed, never learned, and never cleared -- while
                // the row promised that Test & Sync clears it.
                let candidates = CloudReasoningPolicy.probeCandidates(
                    registered: chatIds,
                    observed: known,
                    overrides: overrides,
                    refused: CloudReasoningPolicy.refusedModels(forProviderId: provider.id)
                )
                // Ladders are written ONCE, after the loop, while a refusal or
                // an acceptance is durable the moment its probe answers. Both
                // rhythms are deliberate: this map is a pre-probe SNAPSHOT held
                // across up to forty awaits, so its write must be a MERGE that
                // names its withdrawals rather than a replace, and the store's
                // one JSON object is rewritten once instead of once per model.
                // It holds every model this pass answered for, so a ladder the
                // composer's own discovery stored meanwhile survives, and a
                // ladder from a probe overrides the catalog entry this map was
                // seeded with -- the probe was asked because the two disagreed.
                var observedThisPass: [String: CloudReasoningLadder] = published
                    .filter { chatIdSet.contains($0.key) }
                for modelId in candidates where !stopProbing {
                    guard probeBudget > 0, Date() < probeDeadline else { break }
                    probeBudget -= 1
                    let outcome = await client.probeReasoningLadder(model: modelId)
                    switch outcome {
                    case .ladder(let options):
                        observedThisPass[modelId] = CloudReasoningLadder(options: options, source: .probe)
                        learned.insert(modelId)
                    case .refused, .accepted:
                        // The SAME application the composer's own discovery
                        // uses: a refusal is recorded, an acceptance clears a
                        // stale one, and the process latch follows either way.
                        CloudReasoningPolicy.applyProbeOutcome(
                            outcome,
                            model: modelId,
                            providerId: provider.id,
                            endpoint: provider.chatCompletionsURL.absoluteString
                        )
                    case .noLadder:
                        continue
                    case .stopProbing:
                        stopProbing = true
                    }
                }

                guard providerIsStillCurrent(provider) else {
                    testStates[provider.id] = .untested
                    return
                }

                // Record what the catalog publishes about the models that are
                // being registered BEFORE the model list lands, so the composer's
                // scan and the ceiling resolve against the same facts. A hand
                // recorded window is a separate store and wins over these.
                var observed: [String: CloudContextPolicy.ModelLimits] = [:]
                for entry in catalog where chatIdSet.contains(entry.id) {
                    let limits = CloudContextPolicy.ModelLimits(
                        contextWindow: entry.contextWindowTokens,
                        maxOutput: entry.maxOutputTokens
                    )
                    if !limits.isEmpty { observed[entry.id] = limits }
                }
                CloudContextPolicy.setObservedLimits(observed, forProviderId: provider.id)
                // A model the probe just answered is no longer refused; a
                // refusal kept because probing stopped early is still the last
                // thing the endpoint said. This is the ladder branch's half of
                // `applyProbeOutcome`, and it is not a duplicate: only the
                // refusal and acceptance branches call the helper, because a
                // ladder is written by the batch below.
                for modelId in learned {
                    CloudReasoningPolicy.clearRefusal(model: modelId, providerId: provider.id)
                }
                CloudReasoningPolicy.replaceObserved(
                    observedThisPass,
                    withdrawing: CloudReasoningPolicy.syncWithdrawals(
                        previous: storedBefore,
                        published: published,
                        registered: chatIdSet
                    ),
                    forProviderId: provider.id
                )
                // The composer caches the ladder it resolved; this pass just
                // rewrote every ladder the provider answered for.
                reasoningSignal.bump()
                CloudModelRegistry.setRegisteredModelIds(chatIds, for: provider)
                // Re-scan so the composer's "Cloud Models" section reflects
                // the new list without a relaunch.
                LocalModelManager.shared.scanLocalModels()
                testStates[provider.id] = .success(
                    modelCount: ids.count,
                    registeredCount: chatIds.count,
                    sample: Array(chatIds.prefix(5))
                )
            case .failure(let failure):
                testStates[provider.id] = .failure(failure.localizedDescription)
            }
        }
    }

    private func isTesting(_ provider: CloudProvider) -> Bool {
        testStates[provider.id] == .testing
    }

    private func confirmRemoval(_ confirmation: RemovalConfirmation) {
        let provider = confirmation.provider
        switch confirmation {
        case .provider:
            do {
                try providerStore.remove(provider)
                keyDrafts[provider.id] = ""
                storedProviders.remove(provider.id)
                testStates[provider.id] = .untested
                clearModelDrafts(forProviderId: provider.id)
            } catch {
                testStates[provider.id] = .failure(error.localizedDescription)
            }
        case .apiKey:
            removeKey(for: provider)
        }
        pendingConfirmation = nil
    }

    private func clearWindowDraft(forProviderId providerId: String, modelId: String) {
        windowDrafts[providerId]?[modelId] = nil
        if windowDrafts[providerId]?.isEmpty == true {
            windowDrafts[providerId] = nil
        }
    }

    private func clearReasoningDraft(forProviderId providerId: String, modelId: String) {
        reasoningDrafts[providerId]?[modelId] = nil
        if reasoningDrafts[providerId]?.isEmpty == true {
            reasoningDrafts[providerId] = nil
        }
    }

    /// Drops every in-progress edit and confirmation this pane holds for one
    /// model, or for a whole provider when `modelId` is nil.
    ///
    /// BOTH fields, because a draft is an EDIT that outranks storage: the remove
    /// paths delete the stored window and override the row was editing, so a
    /// draft left behind for a model id that comes back (re-adding it, or
    /// re-syncing a provider that serves it) pre-fills the field with text
    /// nothing stored -- and the row's own contract is that an absent draft
    /// reads storage. The reasoning field was the one that survived, since only
    /// the window half was cleared here.
    private func clearModelDrafts(forProviderId providerId: String, modelId: String? = nil) {
        if let modelId {
            clearWindowDraft(forProviderId: providerId, modelId: modelId)
            clearReasoningDraft(forProviderId: providerId, modelId: modelId)
            windowFeedback["\(providerId)/\(modelId)"] = nil
            reasoningFeedback["\(providerId)/\(modelId)"] = nil
        } else {
            windowDrafts[providerId] = nil
            reasoningDrafts[providerId] = nil
            let prefix = "\(providerId)/"
            windowFeedback = windowFeedback.filter { !$0.key.hasPrefix(prefix) }
            reasoningFeedback = reasoningFeedback.filter { !$0.key.hasPrefix(prefix) }
        }
    }

    /// Forgets the registered catalog only.
    ///
    /// Deliberately NOT `CloudModelRegistry.clearProviderState`: that is the
    /// provider-removal path, and it also drops every recorded price and
    /// context window. Clear answers "the endpoint's catalog is stale", which
    /// says nothing about what its models cost or how much context they hold;
    /// those are hand-typed registration facts with no other control to retype
    /// one, so a re-sync must not delete them.
    private func clearModels(for provider: CloudProvider) {
        CloudModelRegistry.setRegisteredModelIds([], for: provider)
        // Observed reasoning ladders and refusals are endpoint facts, like
        // observed windows; an operator override is a model fact and stays.
        CloudReasoningPolicy.clearEndpointState(forProviderId: provider.id)
        // The durable refusal is gone, so the process latch learned from it must
        // go too: leaving it made the field stay suppressed until relaunch or a
        // sync, which is exactly the state Clear exists to leave behind.
        CloudReasoningMemory.shared.allowReasoningEffort(
            endpoint: provider.chatCompletionsURL.absoluteString
        )
        testStates[provider.id] = .untested
        clearModelDrafts(forProviderId: provider.id)
        // The rescan is for the registered list; the bump is for the ladders it
        // just dropped, which the composer reads from its own cache.
        reasoningSignal.bump()
        LocalModelManager.shared.scanLocalModels()
    }

    private func modelsSubtitle(for facts: ProviderModelFacts) -> String {
        let specs = facts.specs
        if specs.isEmpty {
            return "Cloud models appear in the chat picker under \"Cloud Models\" once registered."
        }
        // Counted from the SAME pass that resolved every row's ladder, so the
        // subtitle costs no store read of its own -- it is drawn in the
        // provider card, which is re-evaluated by every keystroke in the
        // per-model fields below.
        let known = facts.reasoningKnown
        let noControl = facts.reasoningNoControl
        let refused = facts.reasoningRefused
        var text = "\(specs.count) model(s) registered and shown under \"Cloud Models\" in the composer."
        if known > 0 { text += " Reasoning levels known for \(known)." }
        if noControl > 0 { text += " \(noControl) with no reasoning control." }
        if refused > 0 { text += " \(refused) refused reasoning_effort." }
        if known == 0 && noControl == 0 && refused == 0 {
            text += " Press \"Test & Sync Models\" to probe for reasoning levels."
        }
        return text
    }

    private func connectionStatusText(for provider: CloudProvider) -> String {
        switch testStates[provider.id] ?? .untested {
        case .untested:
            return storedProviders.contains(provider.id)
                ? "API key stored. Press \"Test & Sync Models\" to validate it and register the live model catalog."
                : "No API key stored yet. Save a key to enable cloud models from this provider."
        case .testing:
            return "Checking \(provider.displayName)…"
        case .success(let modelCount, let registeredCount, let sample):
            let sampleText = sample.isEmpty ? "" : " — e.g. \(sample.joined(separator: ", "))"
            return "Connected ✓ \(modelCount) model(s) available, \(registeredCount) registered\(sampleText)"
        case .failure(let message):
            return "Connection failed: \(message)"
        }
    }
}
