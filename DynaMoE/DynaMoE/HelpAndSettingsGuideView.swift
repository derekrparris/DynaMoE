//
//  HelpAndSettingsGuideView.swift
//  DynaMoE
//
//  Created by Derek Parris on 9/3/26.
//

import SwiftUI
import AppKit

enum HelpTopic: String, CaseIterable, Identifiable {
    case quickStart = "Quick Start & Overview"
    case models = "Models & Repackaging"
    case profiles = "Model Profiles (Coder vs. Assistant)"
    case generation = "Generation & Sampling"
    case memory = "Memory & SSD Streaming"
    case kvCache = "KV Cache Precision"
    case jetSpec = "JetSpec Acceleration"
    case agent = "Agent & Tool Execution"
    case server = "Local Inference Server"
    case hardware = "Hardware Profiles (16GB - 128GB)"
    case faq = "Troubleshooting & FAQs"

    var id: String { rawValue }

    var icon: String {
        switch self {
        case .quickStart: return "sparkles"
        case .models: return "square.stack.3d.up.fill"
        case .profiles: return "person.crop.circle.badge.checkmark"
        case .generation: return "slider.horizontal.3"
        case .memory: return "memorychip"
        case .kvCache: return "externaldrive.badge.icloud"
        case .jetSpec: return "bolt.fill"
        case .agent: return "wrench.and.screwdriver.fill"
        case .server: return "server.rack"
        case .hardware: return "laptopcomputer"
        case .faq: return "questionmark.circle.fill"
        }
    }
}

struct HelpAndSettingsGuideView: View {
    @Environment(\.dismiss) private var dismiss
    @State private var selectedTopic: HelpTopic = .quickStart
    @State private var searchText: String = ""
    @State private var copiedNotice: String? = nil

    var body: some View {
        NavigationSplitView {
            // Sidebar Topics
            List(selection: $selectedTopic) {
                Section("Help Topics") {
                    ForEach(filteredTopics) { topic in
                        NavigationLink(value: topic) {
                            Label(topic.rawValue, systemImage: topic.icon)
                                .font(.system(size: 13, weight: .medium))
                                .padding(.vertical, 2)
                        }
                    }
                }
            }
            .listStyle(.sidebar)
            .navigationSplitViewColumnWidth(min: 240, ideal: 270, max: 320)
            .searchable(text: $searchText, placement: .sidebar, prompt: "Search Help...")
        } detail: {
            VStack(spacing: 0) {
                // Detail Header
                HStack(spacing: 12) {
                    Label(selectedTopic.rawValue, systemImage: selectedTopic.icon)
                        .font(.system(size: 17, weight: .bold))
                        .foregroundColor(.primary)

                    Spacer()

                    // Quick Action: Open Settings
                    Button(action: {
                        NotificationCenter.default.post(name: .openDynaMoESettings, object: nil)
                    }) {
                        Label("Open Settings…", systemImage: "gearshape")
                            .font(.system(size: 11, weight: .medium))
                    }
                    .buttonStyle(.bordered)
                    .help("Open DynaMoE Settings (⌘,)")

                    // Quick Preset Copy Button
                    Menu {
                        Button("Copy Coder Preset JSON") {
                            copyPreset(type: .coder)
                        }
                        Button("Copy Assistant Preset JSON") {
                            copyPreset(type: .assistant)
                        }
                    } label: {
                        Label(copiedNotice ?? "Copy Preset", systemImage: copiedNotice != nil ? "checkmark" : "doc.on.doc")
                            .font(.system(size: 11, weight: .medium))
                    }
                    .buttonStyle(.bordered)
                }
                .padding(.horizontal, 24)
                .padding(.vertical, 14)
                .background(Color(NSColor.controlBackgroundColor).opacity(0.6))

                Divider()

                // Topic Content Area
                ScrollView {
                    VStack(alignment: .leading, spacing: 20) {
                        topicView(for: selectedTopic)
                    }
                    .padding(28)
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            .background(Color(NSColor.windowBackgroundColor))
        }
        .frame(minWidth: 800, idealWidth: 920, minHeight: 580, idealHeight: 700)
    }

    private var filteredTopics: [HelpTopic] {
        if searchText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return HelpTopic.allCases
        }
        return HelpTopic.allCases.filter {
            $0.rawValue.localizedCaseInsensitiveContains(searchText)
        }
    }

    private func copyPreset(type: ModelProfileType) {
        let preset = GenerationProfileSettings.defaultFor(type: type)
        let jsonStr = """
        {
          "profile": "\(type.rawValue)",
          "temperature": \(preset.temperature),
          "topP": \(preset.topP),
          "minP": \(preset.minP),
          "topK": \(preset.topK),
          "repetitionPenalty": \(preset.repetitionPenalty),
          "presencePenalty": \(preset.presencePenalty),
          "maxTokens": \(preset.maxNewTokens),
          "jetSpecEnabled": \(preset.jetSpecEnabled)
        }
        """
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(jsonStr, forType: .string)
        withAnimation {
            copiedNotice = "Copied \(type.rawValue.capitalized)!"
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.0) {
            withAnimation {
                copiedNotice = nil
            }
        }
    }

    // MARK: - Topic Views
    @ViewBuilder
    private func topicView(for topic: HelpTopic) -> some View {
        switch topic {
        case .quickStart:
            quickStartSection
        case .models:
            modelsSection
        case .profiles:
            profilesSection
        case .generation:
            generationSection
        case .memory:
            memorySection
        case .kvCache:
            kvCacheSection
        case .jetSpec:
            jetSpecSection
        case .agent:
            agentSection
        case .server:
            serverSection
        case .hardware:
            hardwareSection
        case .faq:
            faqSection
        }
    }

    // MARK: - 1. Quick Start & Overview
    private var quickStartSection: some View {
        VStack(alignment: .leading, spacing: 16) {
            headerBadge("Getting Started", color: .blue)

            Text("Welcome to DynaMoE")
                .font(.title2).bold()

            Text("DynaMoE is a native macOS application, local inference engine, autonomous developer assistant, and local inference server engineered specifically for Apple Silicon's Unified Memory Architecture (UMA). It enables you to run models that exceed physical system RAM by dynamically memory-mapping and streaming weights directly from high-speed NVMe storage to the GPU, and to serve the loaded model to other tools on your Mac over OpenAI- and Anthropic-compatible APIs.")
                .font(.body)
                .lineSpacing(4)

            infoBox(title: "Keyboard Shortcuts", icon: "command") {
                VStack(alignment: .leading, spacing: 6) {
                    shortcutRow("⌘N", "New Chat")
                    shortcutRow("Fn+↑ / Fn+↓", "Select the chat above / below (scrolls one page while the chat window is focused)")
                    shortcutRow("⇧Tab", "Toggle focus between the input box and the chat window")
                    shortcutRow("↑ / ↓", "Scroll the chat window when it is focused")
                    shortcutRow("⌘↑ / ⌘↓", "Jump to the beginning / end of the chat window when it is focused")
                    shortcutRow("⌘,", "Open Settings")
                    shortcutRow("⌘?", "Open this Help & Settings Guide")
                    shortcutRow("⌘0", "Actual Size (Reset Zoom)")
                    shortcutRow("⌘=", "Zoom In")
                    shortcutRow("⌘-", "Zoom Out")
                }
            }

            Text("Standard Workflow")
                .font(.headline).bold()

            VStack(alignment: .leading, spacing: 10) {
                stepRow(1, "Select your Model", "Open Settings (⌘,) and select a model from your Hugging Face cache (~/.cache/huggingface/hub) or pick one from the chat dropdown.")
                stepRow(2, "Choose your Profile", "Select either the 'Coder' or 'Assistant' profile from the toolbar menu to apply tuned sampling parameters for your task.")
                stepRow(3, "Choose Thinking", "Next to the profile selector, the Thinking dropdown controls reasoning per conversation. Level-capable models (Spark X2.6) offer High, Low, and Off; other models offer plain On/Off. Defaults to High. Changing it mid-conversation makes the next turn re-read the conversation before generating.")
                stepRow(4, "Generate & Converse", "Enter your prompt. DynaMoE renders real-time collapsible thinking chains (<think>), formatted Markdown, and syntax-highlighted code.")
            }
        }
    }

    // MARK: - 2. Models & Repackaging
    private var modelsSection: some View {
        VStack(alignment: .leading, spacing: 16) {
            headerBadge("Models Section", color: .purple)

            Text("Local Model Registry & Fast Repackaging")
                .font(.title2).bold()

            Text("DynaMoE automatically scans `~/.cache/huggingface/hub` on startup to detect downloaded models, snapshots, weight formats, and quantizations.")
                .font(.body)

            infoBox(title: "Contiguous Binary Repackaging (FlashMoE)", icon: "shippingbox.fill") {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Sparse MoE models (such as Qwen 3.8 Flash Next with 512 experts) distribute weights across dozens of multi-gigabyte SafeTensors shards. During SSD streaming, loading non-contiguous expert slices causes random file seeks, severely limiting NVMe throughput.")
                        .font(.system(size: 12))
                        .lineSpacing(2)

                    Text("Choosing 'FlashMoE Repack' from a discovered MoE model's ellipsis menu losslessly restructures expert weights into contiguous per-layer binaries (`layer_XX.bin` + `layout.json`). An 8-thread POSIX `pread` pool can then stream active expert slices in a single contiguous I/O read (>3.5 GB/s on Apple internal SSDs), delivering ~100x faster generation.")
                        .font(.system(size: 12))
                        .lineSpacing(2)

                    Text("Note: Dense models (like Ornith 1.5 9B) fit into memory and do not require binary repackaging.")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundColor(.secondary)
                }
            }

            infoBox(title: "Apple Foundation Model (On-Device)", icon: "apple.logo") {
                VStack(alignment: .leading, spacing: 8) {
                    Text("On macOS 26 or later with Apple Intelligence enabled, Apple's built-in on-device system model appears under System Models in the chat model picker and in the Models settings list. Selecting it is instant: nothing loads from disk, and any resident weights engine is released, freeing the working-set memory budget.")
                        .font(.system(size: 12))
                        .lineSpacing(2)

                    Text("The active profile's system prompt and temperature drive the turn (temperature clamped to the model's 0-1 range). Agent tools, reasoning blocks, JetSpec, and KV-cache acceleration are local-weights features; the system model runs as a plain conversationalist.")
                        .font(.system(size: 12))
                        .lineSpacing(2)

                    Text("The system model also powers /compact, a manual command usable on any backend: it summarizes the whole conversation into a rolling general summary plus a detailed recap of the latest work, then keeps both on screen in an expandable summary card at the top of the chat, followed by a marker naming how many messages were compacted. Both digests ride along in every later prompt on either backend, and the card is display-only, so it never counts against the context window. When the on-device model is unavailable, history stays untouched rather than being cut down.")
                        .font(.system(size: 12))
                        .lineSpacing(2)
                }
            }

            Text("Model Management Features")
                .font(.headline).bold()

            VStack(alignment: .leading, spacing: 8) {
                bulletPoint("Auto-Discovery", "Automatically parses config.json and SafeTensors headers to detect architecture, hidden dimensions, heads, and quantization.")
                bulletPoint("Default Model", "Choose 'Set as Default' from any discovered model's ellipsis menu to load it automatically on future launches.")
                bulletPoint("Last Used Retention", "DynaMoE remembers the last used model and automatically restores it across sessions.")
            }
        }
    }

    // MARK: - 3. Model Profiles (Coder vs. Assistant)
    private var profilesSection: some View {
        VStack(alignment: .leading, spacing: 16) {
            headerBadge("Model Profiles", color: .green)

            Text("Official Architecture Profiles: Ornith & Qwen")
                .font(.title2).bold()

            Text("Different tasks and model architectures require fundamentally different sampling dynamics. DynaMoE automatically defaults to and persists the official publisher-recommended generation profiles per model family:")
                .font(.body)

            // Ornith Profiles
            Text("Ornith-1.5-9B Recommended Profiles")
                .font(.headline)
                .padding(.top, 4)

            HStack(alignment: .top, spacing: 16) {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Image(systemName: "curlybraces")
                            .foregroundColor(.blue)
                        Text("Precise Coding & Tool Calling")
                            .font(.headline).bold()
                    }
                    Text("• Temperature: 0.60 (low entropy)\n• Top-P: 0.95 | Top-K: 20\n• Min-P: 0.00\n• Repetition Penalty: 1.00\n• Presence Penalty: 0.00 (strict syntax)\n• Max Tokens: 8,192\n• JetSpec: Disabled (linear recurrence)")
                        .font(.system(size: 12, design: .monospaced))
                        .lineSpacing(4)
                }
                .padding(14)
                .background(Color(NSColor.controlBackgroundColor).opacity(0.4))
                .cornerRadius(10)
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.blue.opacity(0.3), lineWidth: 1))

                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Image(systemName: "bubble.left.and.bubble.right.fill")
                            .foregroundColor(.orange)
                        Text("General Chat / Agent Loops")
                            .font(.headline).bold()
                    }
                    Text("• Temperature: 1.00 (creative pacing)\n• Top-P: 0.95 | Top-K: 20\n• Min-P: 0.00\n• Repetition Penalty: 1.00\n• Presence Penalty: 1.50 (fresh vocabulary)\n• Max Tokens: 4,096\n• JetSpec: Disabled (linear recurrence)")
                        .font(.system(size: 12, design: .monospaced))
                        .lineSpacing(4)
                }
                .padding(14)
                .background(Color(NSColor.controlBackgroundColor).opacity(0.4))
                .cornerRadius(10)
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.orange.opacity(0.3), lineWidth: 1))
            }

            // Qwen Profiles
            Text("Qwen 3.8 Flash Next Recommended Profiles")
                .font(.headline)
                .padding(.top, 4)

            HStack(alignment: .top, spacing: 16) {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Image(systemName: "brain.head.profile")
                            .foregroundColor(.purple)
                        Text("Coding & Agentic (Thinking Mode)")
                            .font(.headline).bold()
                    }
                    Text("• Temperature: 1.00 (high entropy)\n• Top-P: 0.95 | Top-K: 20\n• Min-P: 0.00\n• Repetition Penalty: 1.00\n• Presence Penalty: 0.00 (code consistency)\n• Max Tokens: 8,192\n• JetSpec: Enabled (Speculative Draft)")
                        .font(.system(size: 12, design: .monospaced))
                        .lineSpacing(4)
                }
                .padding(14)
                .background(Color(NSColor.controlBackgroundColor).opacity(0.4))
                .cornerRadius(10)
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.purple.opacity(0.3), lineWidth: 1))

                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Image(systemName: "bolt.fill")
                            .foregroundColor(.green)
                        Text("General Assistant (Instruct Mode)")
                            .font(.headline).bold()
                    }
                    Text("• Temperature: 0.70 (balanced focus)\n• Top-P: 0.80 | Top-K: 20\n• Min-P: 0.00\n• Repetition Penalty: 1.00\n• Presence Penalty: 1.50 (fresh vocabulary)\n• Max Tokens: 4,096\n• JetSpec: Enabled (Speculative Draft)")
                        .font(.system(size: 12, design: .monospaced))
                        .lineSpacing(4)
                }
                .padding(14)
                .background(Color(NSColor.controlBackgroundColor).opacity(0.4))
                .cornerRadius(10)
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.green.opacity(0.3), lineWidth: 1))
            }

            // Generic / cloud profiles
            Text("Generic Profile (Every Cloud Model)")
                .font(.headline)
                .padding(.top, 4)

            HStack(alignment: .top, spacing: 16) {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Image(systemName: "cloud.fill")
                            .foregroundColor(.cyan)
                        Text("Coder")
                            .font(.headline).bold()
                    }
                    // The budget is READ from the profile it describes, not
                    // typed again. It used to be a literal directly under the
                    // comment in `ModelProfileManager` arguing that a literal
                    // there would be "a second copy of a number whose whole job
                    // is to be the budget an unrecorded-window turn is clamped
                    // to" — and this pane is code, not a doc file, so nothing
                    // would have caught the two drifting apart.
                    Text("• Temperature: 0.60\n• Top-P: 0.95 | Top-K: 20\n• Min-P: 0.00\n• Repetition Penalty: 1.00\n• Presence Penalty: 0.00\n• Max Tokens: \(genericCloudCoderBudget.formatted())\n• JetSpec: Enabled")
                        .font(.system(size: 12, design: .monospaced))
                        .lineSpacing(4)
                }
                .padding(14)
                .background(Color(NSColor.controlBackgroundColor).opacity(0.4))
                .cornerRadius(10)
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.cyan.opacity(0.3), lineWidth: 1))

                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Image(systemName: "cloud.fill")
                            .foregroundColor(.teal)
                        Text("Assistant")
                            .font(.headline).bold()
                    }
                    Text("• Temperature: 0.70\n• Top-P: 0.90 | Top-K: 50\n• Min-P: 0.05\n• Repetition Penalty: 1.10\n• Presence Penalty: 0.00\n• Max Tokens: \(genericCloudAssistantBudget.formatted())\n• JetSpec: Enabled")
                        .font(.system(size: 12, design: .monospaced))
                        .lineSpacing(4)
                }
                .padding(14)
                .background(Color(NSColor.controlBackgroundColor).opacity(0.4))
                .cornerRadius(10)
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.teal.opacity(0.3), lineWidth: 1))
            }

            Text("Every cloud model uses this profile, even when the provider's model id names a local family (`qwen3-coder` on Zen, `hf:Qwen/...` on Synthetic): a remote id describes someone else's checkpoint, so it gets neither a local family's token budget nor its sampling tuning. An ungated local checkpoint (Llama, Gemma, Spark, DeepSeek) uses these budgets too.")
                .font(.system(size: 12))
                .foregroundStyle(.secondary)

            infoBox(title: "Why Repetition Penalty is 1.00 for Coding", icon: "exclamationmark.triangle.fill") {
                Text("Programming languages require repetitive keywords, variable names, indentation, and structural syntax (e.g. braces). Setting repetition penalty > 1.0 causes the model to invent erroneous synonyms for identifiers and omit closing brackets. For code, keep repetition penalty at 1.00.")
                    .font(.system(size: 12))
            }
        }
    }

    // MARK: - 4. Generation & Sampling Hyperparameters
    private var generationSection: some View {
        VStack(alignment: .leading, spacing: 16) {
            headerBadge("Generation Section", color: .orange)

            Text("Sampling Mathematics & Parameters")
                .font(.title2).bold()

            Text("DynaMoE uses vectorized Apple Accelerate routines (vDSP_maxvi, vvexpf) to sample tokens with zero CPU-bound overhead.")
                .font(.body)

            VStack(alignment: .leading, spacing: 12) {
                paramCard("Temperature (T)", "Controls distribution sharpness over the vocabulary. Lower values (0.0-0.4) produce deterministic, highly focused outputs. Higher values (0.7-1.0) promote diversity.")
                paramCard("Top-P (Nucleus)", "Restricts candidate tokens to the smallest subset whose cumulative probability exceeds P (typically 0.90-0.95). Discards unlikely hallucinations.")
                paramCard("Min-P (Dynamic Truncation)", "Filters tokens whose probability is less than Min-P * P_max. Unlike Top-P, Min-P automatically prunes aggressively when confident, and widens the pool when uncertain.")
                paramCard("Top-K", "Caps the maximum number of candidates evaluated during sampling (e.g. 20 for code, 50 for prose).")
                paramCard("Repetition Penalty (Multiplicative)", "Divides positive logits and multiplies negative logits of previously generated tokens by factor r (1.0 = disabled, 1.1 = moderate penalty).")
                paramCard("Presence Penalty (Additive)", "Subtracts a flat penalty from the logit of any unique token appearing in recent context (last 256 tokens). Encourages topic transitions without syntax distortion.")
            }

            infoBox(title: "System Prompt Conjunction Merging", icon: "link") {
                Text("DynaMoE automatically merges your custom system prompt in Settings with the instruct persona a family requires (e.g. Ornith, DeepSeek-R1) into a single cohesive instruction block during inference. Families that need none, such as Nanbeige 4.3, get your prompt unchanged.")
                    .font(.system(size: 12))
            }

            infoBox(title: "Which System Prompt Is Used", icon: "text.quote") {
                Text("The Generation tab's **User Default System Prompt** is the persona for every conversation. A profile (Models ▸ Configure Profiles) also carries a **Profile System Prompt**: if you customized that prompt, the profile's prompt wins; if the profile is still on its shipped prompt, the saved User Default System Prompt is used instead. With no saved default, the shipped Coder/Assistant prompts apply unchanged. Pressing **Save** in the Generation tab's Active Profile banner stores the shipped prompt (not the live default) when the profile was still on its shipped prompt, so the profile keeps deferring to the User Default System Prompt.")
                    .font(.system(size: 12))
            }
        }
    }

    // MARK: - 5. Memory & SSD Management
    private var memorySection: some View {
        VStack(alignment: .leading, spacing: 16) {
            headerBadge("Memory & SSD Section", color: .cyan)

            Text("Unified Memory Architecture (UMA) & SSD Paging")
                .font(.title2).bold()

            Text("DynaMoE is designed to run models larger than physical RAM by pairing Apple Silicon's high-bandwidth unified memory with NVMe SSD streaming.")
                .font(.body)

            VStack(alignment: .leading, spacing: 10) {
                bulletPoint("Auto (Smart) Mode", "Evaluates model footprint against total unified RAM. If >=25% headroom exists, it pins the model in memory. Otherwise, it automatically engages SSD streaming.")
                bulletPoint("Full RAM Mode", "Pre-faults and locks all weights into physical memory via posix_madvise(POSIX_MADV_WILLNEED) for maximum tokens/second without disk reads.")
                bulletPoint("SSD Streaming Mode", "Keeps embeddings, attention, and routing in RAM while streaming active MoE experts on demand from SSD storage using LRU page eviction.")
                bulletPoint("Speculative Lookahead Prefetching", "Asynchronously predicts upcoming layer expert activations and warms pages from disk before GPU execution begins.")
            }

            infoBox(title: "Cache Maintenance", icon: "arrow.triangle.2.circlepath") {
                VStack(alignment: .leading, spacing: 6) {
                    Text("• Flush Expert Cache: Evicts unpinned SSD pages from system RAM via posix_madvise(POSIX_MADV_DONTNEED) to immediately reduce memory pressure.")
                    Text("• Pre-Fault All: Sequentially reads all weights into system memory cache ahead of time for benchmark preparation.")
                }
                .font(.system(size: 12))
            }
        }
    }

    // MARK: - 6. KV Cache Precision
    private var kvCacheSection: some View {
        VStack(alignment: .leading, spacing: 16) {
            headerBadge("KV Cache", color: .indigo)

            Text("Quantized KV Cache: FP32, FP16, and FP8")
                .font(.title2).bold()

            Text("During long-context autoregressive generation (e.g. 16k to 32k tokens), the Key-Value (KV) cache memory footprint can rival or exceed the model weights.")
                .font(.body)

            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 12) {
                    precisionBadge("FP32", "Full Precision", "Highest fidelity, largest memory footprint (~4x of FP8).")
                    precisionBadge("FP16", "Half Precision", "Default standard. 50% memory reduction with zero noticeable quality loss.")
                    precisionBadge("FP8 (E4M3)", "8-Bit Quantized", "75% memory reduction with per-head dynamic scaling. Enables 32k+ contexts on 16GB Macs.")
                }
            }

            infoBox(title: "Hardware Recommendation", icon: "info.circle") {
                Text("For 16 GB Apple Silicon Macs running contexts longer than 4,000 tokens, selecting FP8 KV Cache prevents macOS memory compression and swap thrashing.")
                    .font(.system(size: 12))
            }
        }
    }

    // MARK: - 7. JetSpec Acceleration
    private var jetSpecSection: some View {
        VStack(alignment: .leading, spacing: 16) {
            headerBadge("JetSpec Tree Engine", color: .yellow)

            Text("Speculative Tree Drafting & Tree-Causal Verification")
                .font(.title2).bold()

            Text("JetSpec accelerates token generation by drafting structured candidate trees in parallel and scoring all nodes simultaneously using custom Metal tree-causal attention shaders.")
                .font(.body)

            VStack(alignment: .leading, spacing: 8) {
                bulletPoint("Max Tree Depth (D)", "How many speculative sequential steps ahead to project (1-5, default 3).")
                bulletPoint("Branching Factor (B)", "How many alternative candidate paths to expand per node (1-4, default 2).")
                bulletPoint("Max Expert Cap per Step", "For MoE models, prunes branches that would require streaming more than this many unique experts in a single step, protecting NVMe read bandwidth (2-16, default 8).")
            }

            infoBox(title: "When to Enable JetSpec", icon: "bolt.fill") {
                Text("JetSpec provides substantial speedups on resident standard-attention models — both dense autoregressive and sparse MoE models. Gated DeltaNet recurrent models (like Ornith 1.5) and disk-streamed models automatically use optimized direct execution for maximum speed and state accuracy, bypassing tree drafting.")
                    .font(.system(size: 12))
            }
        }
    }

    // MARK: - 8. Agent & Tool Execution
    private var agentSection: some View {
        VStack(alignment: .leading, spacing: 16) {
            headerBadge("Agent & Tools Section", color: .teal)

            Text("Autonomous Agent Engine & Function Calling")
                .font(.title2).bold()

            Text("DynaMoE includes an autonomous tool-calling engine that detects JSON function calls and executes local operations within a secure sandbox directory.")
                .font(.body)

            VStack(alignment: .leading, spacing: 8) {
                bulletPoint("Working Directory Sandbox", "All file read/write and shell execution operations are constrained to your designated working directory to protect system security.")
                bulletPoint("Safety Limits", "Configure 'Max Tool Output Length' (to avoid blowing context limits) and 'Max Agent Steps' (to prevent runaway execution loops). Turn on 'No Limit' beside the step slider for a long autonomous task: the run is then bounded only by the model calling complete, a tool loop guard (a failed-call streak, a repeated failing call, or the web-search budget), the model's context limit (the KV budget for local weights, the context window for a cloud provider), or Stop — and every extra step lengthens the transcript, so a local model will usually hit its KV ceiling first. The loop guard is progress-aware: a successful call, including the same status command polled while a build runs, is never counted as a repeat, and a successful edit clears the failure counters.")
                bulletPoint("Headless Browser Web Search", "Zero-config, real-time web search powered by a local headless browser (Chrome, Chromium, Brave, or Edge) executing on your Mac with DOM extraction and JavaScript SPA rendering.")
                bulletPoint("Brave Search API", "Optional remote search integration for structured JSON queries over local headless browser execution.")
                bulletPoint("MCP Servers", "Connect Model Context Protocol servers declared in ~/Library/Application Support/DynaMoE/mcp.json, over stdio (local child processes) or Streamable HTTP. Their tools reach the model as mcp__<server>__<tool>. The file is authoritative: edit it here with the form or the raw JSON view, or by hand, and changes reload automatically.")
                bulletPoint("MCP Safety & Loading", "Every MCP tool call asks for confirmation unless Turbo Mode is on, because a server can do anything and its read-only annotations are only claims. Secret env values and headers live in the Keychain, so mcp.json holds only a ${keychain:...} reference. Discovered tools stay out of the prompt until the model loads them with tools_discover / tools_load.")
                bulletPoint("Skills", "A skill is a folder containing SKILL.md: a name, a one-line description, and a procedure. Only the name and description reach the prompt; the model reads the procedure with skill_load when the description matches. Folders are scanned in ~/.agents/skills, ~/.claude/skills and ~/Library/Application Support/DynaMoE/skills, plus any extraRoots in skills.json; a later folder wins a name collision, so the app-managed copy installed by the Starter button overrides an older shared copy.")
                bulletPoint("Always-On Skills & SubQ", "always: true renders a rule into every prompt — the file-based way to say 'route decisions through this skill' without editing each model profile. The subq-decisions starter uses it with subq_decide, which asks SubQ's decisions-only model (subq-snap-preview) for probabilities and confidence on yes/no, routing, triage and scoring questions. Its key lives in the Keychain or is reused from a SubQ Cloud Provider; no secret is written to skills.json or a prompt.")
                bulletPoint("Keychain Access", "Credentials live in the data protection keychain, which grants access by the app's code-signing identity instead of asking per item, so an update never prompts again. Nothing reads a secret at launch: whether one is stored is answered from item attributes, which needs no permission. If a credential is still in the keychain an earlier version wrote, Settings shows a Stored Credentials card on the Cloud Providers and Agent & Tools tabs, whose Import button copies it across with one prompt per credential and then removes the older copy.")
            }

            infoBox(title: "Supported Local Tools", icon: "wrench.fill") {
                Text("• shell_run: Runs terminal commands in the sandbox\n• file_read: Reads files with optional line ranges\n• file_write: Creates or modifies code files\n• file_edit: Precise anchor-based search-and-replace\n• find_files / grep_search: File discovery & regex pattern matching\n• codebase_search: GPU vector & BM25 hybrid semantic search\n• spawn_subagent / get_subagent_status / send_subagent_message / list_subagents: Background multi-agent swarm orchestration (available only while Enable background subagents is on)\n• git_status / git_diff / git_commit: Full Git version control workflow\n• find_symbol_definition / find_references: Symbol definition & usage navigation\n• lint_diagnostics: Native compiler self-healing checks\n• web_search: Live web search via Headless Chrome / Brave\n• web_fetch: Fetches and cleans web pages with HTML stripping & markdown extraction\n• skill_load: Reads an installed skill's SKILL.md and support files; no arguments lists every enabled skill\n• subq_decide: SubQ decisions model — probabilities and confidence for gates, routing, triage and scoring\n• view_image: Opens an image file and shows it to the model (vision-capable local models, or cloud models marked vision-capable)\n• ask_user: Asks the user one to five structured questions (yes/no, single choice, multiple choice, free text) mid-turn and waits for the answer; used by Plan Mode to refine a plan before writing it\n• complete: Signals task completion with a structured summary")
                    .font(.system(size: 12, design: .monospaced))
                    .lineSpacing(3)
            }
        }
    }

    // MARK: - 9. Local Inference Server
    private var serverSection: some View {
        VStack(alignment: .leading, spacing: 16) {
            headerBadge("Server Section", color: .blue)

            Text("Local OpenAI-Compatible API Server")
                .font(.title2).bold()

            Text("DynaMoE can expose the currently loaded model as a local inference server on 127.0.0.1. Any client that speaks the OpenAI Chat Completions or Anthropic Messages API — including coding agents like Crush — can connect to it with no external service involved.")
                .font(.body)

            VStack(alignment: .leading, spacing: 8) {
                bulletPoint("Enable It", "Open Settings (⌘,) → Server and turn on 'Enable Local Server'. The server starts immediately and automatically each launch, listening on the configured port (default 8787).")
                bulletPoint("Endpoints", "POST /v1/chat/completions (OpenAI) and POST /v1/messages (Anthropic) are the main APIs, each supporting both streaming (SSE) and non-streaming responses. POST /v1/completions is the OpenAI legacy text endpoint (a prompt in, a completion out). POST /v1/messages/count_tokens answers an Anthropic client's pre-flight with the same token count its turn will report. GET /v1/models and GET /v1/models/{id} list and retrieve the loaded model in the shape the caller's protocol expects (its headers decide: an OpenAI client gets object/created, an Anthropic client gets type/display_name/created_at; the id both routes advertise is the checkpoint's repository name, e.g. DeepSeek-V4.1-Flash-1017, which is stable across a re-resolve, and the snapshot directory's own name is still accepted as an alias), and GET /health reports readiness.")
                bulletPoint("Refused Requests", "Requests this server cannot answer honestly are refused by name rather than answered approximately: OpenAI response_format (JSON output), n above 1, logprobs/top_logprobs, a batch or token-id prompt on /v1/completions, a forced tool_choice, a frequency_penalty or logit_bias outside OpenAI's own ranges (-2.0 to 2.0, and -100 to 100 per token), and max_tokens sent together with a different max_completion_tokens. stream_options.include_usage is honoured, so the trailing usage chunk arrives only when a client asks for it.")
                bulletPoint("Authentication", "Set an optional API key in the Server tab. When set, clients must present it as an Authorization: Bearer header (or the x-api-key header for Anthropic clients); when empty, any local process may call the API. The server binds only to 127.0.0.1, so nothing outside your Mac can connect.")
                bulletPoint("Queuing", "The engine generates one turn at a time. Concurrent requests are queued in arrival order; queued streaming clients receive SSE heartbeat pings so they never time out while waiting.")
                bulletPoint("Guardrails", "Requests waiting in the queue longer than 120 seconds (dynamoe_server_queue_timeout) are rejected, and prompts longer than 262,144 tokens (dynamoe_server_max_prompt_tokens) are refused before prefill. Both keys are set via the defaults command; setting either to 0 disables it.")
                bulletPoint("Request Options", "Per-request samplers (temperature, top_p, top_k, min_p, repetition_penalty, penalties, max_tokens, stop) map onto the engine. The reply budget has two OpenAI spellings, max_tokens and max_completion_tokens; either is honoured as the turn's token cap, and a request carrying both with different values is refused rather than resolved by preference. frequency_penalty is charged per occurrence of a recent token (presence_penalty once per distinct one), and logit_bias adds its per-token bias to every draw — a -100 entry bans that token; ids outside the model's vocabulary are ignored. seed, user, parallel_tool_calls, prediction and service_tier are accepted and ignored, and the Anthropic service_tier field with them, while a client's own labels are recorded on the request log's row rather than dropped: OpenAI's metadata (on both OpenAI routes) and Anthropic's metadata.user_id are the caller's own correlation data, so knowing which request they meant is the one thing that should survive when the bodies do not. thinking.budget_tokens picks reasoning effort (low below 4096, high at or above it) rather than cutting the thought at a token count, since the reasoning channel closes on the model's own tag and the turn is bounded by max_tokens either way. Pass \"enable_thinking\": false to disable reasoning on the OpenAI endpoint (or \"thinking\": {\"type\": \"enabled\"} to opt in on the Anthropic endpoint); when enabled, thinking arrives separated in reasoning_content deltas or thinking blocks. reasoning_effort accepts the four values OpenAI documents (minimal, low, medium, high) and maps them onto the two levels a graded checkpoint exposes: minimal and low select the short budget, medium and high the full one, which is the same choice the Thinking menu makes for a stored medium, so a client and the app cannot read one word two ways. Anything outside that vocabulary is still refused with a 400 that names the accepted values, and the models route advertises the list as reasoning_effort_values beside thinking_levels so a client can read it before it sends. OpenAI's audio output fields are refused by name rather than ignored: a request carrying \"audio\" or a non-text \"modalities\" value gets a 400 that says this server runs a text model with no text-to-speech, because the spoken reply it would wait for is never produced, while \"modalities\": [\"text\"] is the protocol's default and is served. Tool schemas passed via \"tools\" are supported and parsed tool calls return as tool_calls or tool_use blocks. The deprecated \"functions\" and \"function_call\" fields are refused by name with a 400 that names tools and tool_choice, because only the request half could be mapped: the reply always carries tool_calls, and a client on that surface parses function_call. A request that sends both spellings is served, since the modern one is what this server answers. On the Anthropic endpoint, output_config (schema-constrained decoding) and mcp_servers (a per-turn set of remote tool servers) are refused by name with a 400 that names them and points at the prompt and the app's MCP settings, while context_management and tool_choice.disable_parallel_tool_use are accepted and ignored: the first is housekeeping whose absence only lengthens the prompt, and the second is a sampling constraint this engine cannot express, exactly like OpenAI's parallel_tool_calls. A redacted_thinking block echoed back in a conversation is accepted and renders as nothing, since its payload is opaque bytes with no text this engine could read and the protocol requires a client to pass it back, while any other block type the server cannot read (a document, audio) is still refused by name rather than dropped. web_search_options is refused by name too: it asks the backend to search the web and ground the answer, which this server does not do for a chat turn, so an ignored field would have returned ungrounded prose where the client expected citations.")
                bulletPoint("Client Setup", "Point an OpenAI-compatible client at base URL http://127.0.0.1:8787/v1, or an Anthropic client at http://127.0.0.1:8787, with any model name (it is ignored) and your API key if one is configured. Max tokens defaults to the app's Generation setting when the OpenAI request omits it (Anthropic requests must send max_tokens).")
                bulletPoint("Reasoning in Content", "The Server tab's \"Reasoning in Content\" switch (dynamoe_server_inline_reasoning, off by default) affects the OpenAI endpoint only: when on, reasoning is folded into content inside the model's own reasoning tags instead of being reported as reasoning_content deltas, so clients that ignore that extension still display it, and they echo it back on the next turn.")
                bulletPoint("Prefix Reuse", "Clients resend the whole conversation every turn. The server records the last completed turn (reasoning included) and replays it whenever the echoed history matches, so follow-ups extend the pinned prompt instead of re-prefilling it; reuse is refused when the history, system prompt or echoed answer no longer match.")
                bulletPoint("Request Log", "The Server tab's Request Log card records every API request and in-app chat/agent turn side by side (in-app rows carry an \"in-app\" badge): path, protocol, status, model, token counts, duration, queue wait, first-token latency, tool names, and errors. The list live-updates as rows land, offers a substring search plus an Errors Only toggle, and each row opens a detail sheet that splits queue wait from generation time. Export writes the rows matching the current filter as a JSON Lines file; Clear wipes the log after a confirmation.")
                bulletPoint("Privacy & Body Capture", "Nothing is ever sent off this Mac. Body capture is opt-in via the Server tab's \"Store Request Content\" switch (dynamoe_server_log_store_bodies, off by default): when off, rows carry \"[content withheld — metadata only]\" in place of bodies so withheld never reads as silence; when on, API rows store the normalized client request and response while in-app rows store the rendered prompt the model actually saw plus its reasoning and answer (each field clipped to 32 KB, tool arguments to 4 KB). A client that sends store: false wins over the switch for its own request: that row keeps the withheld marker (and says so in its detail sheet) even when the switch is on, because the client asked for it. store: true cannot force capture, since retention here is your decision, not the client's. A client's own labels (OpenAI's metadata, Anthropic's metadata.user_id) are the exception to the switch: they are metadata rather than content, so they are recorded on the row either way, which is what lets a fully withheld row still say which request the caller meant. Turning the switch off never scrubs existing rows, and Authorization headers and the configured API key are never recorded at all.")
                bulletPoint("Storage & Retention", "Rows persist in a local SQLite database at ~/Library/Application Support/DynaMoE/logs/server-requests.sqlite, pruned automatically to the most recent 30 days and 20,000 rows. Every request also writes a metadata-only line to Console.app under the DRP.DynaMoE subsystem (category server.request) tagged with id= plus the row's 8-hex-digit short id, which the dashboard's search matches, so Console.app lines and dashboard rows cross-reference. GET /health is never logged, so polling never floods the log.")
            }

            infoBox(title: "Crush Example", icon: "terminal") {
                Text("Set the provider's base URL to http://127.0.0.1:8787/v1, the model to the name shown in the Server tab (or any string), and the API key if configured. Streaming, stop sequences, and usage accounting work out of the box.")
                    .font(.system(size: 12))
                    .lineSpacing(3)
            }
        }
    }


    // MARK: - 10. Hardware Profiles
    private var hardwareSection: some View {
        VStack(alignment: .leading, spacing: 16) {
            headerBadge("Hardware Recommendations", color: .mint)

            Text("Optimizing for Your Apple Silicon Mac")
                .font(.title2).bold()

            VStack(alignment: .leading, spacing: 14) {
                hardwareCard("16 GB Unified RAM (M1/M2/M3/M4)", "Recommended Model: Ornith 1.5 9B OptiQ-4bit (Dense Hybrid)\n• Mode: Auto or Full RAM (~5.4 GB resident)\n• KV Cache: FP16 (or FP8 for >4k context)\n• JetSpec: Disabled\n• Coder Profile: T=0.60, TopP=0.95, TopK=20, RepPen=1.00, PresPen=0.00")
                hardwareCard("24 GB - 36 GB Unified RAM", "Recommended Models: Ornith 1.5 9B (Full RAM) or Ornith 1.5 35B / Qwen 3.8 Flash Next (SSD Streaming)\n• Mode: Auto (Smart)\n• Budget: 16 GB or Unrestricted\n• KV Cache: FP16\n• Lookahead Prefetching: Enabled (Depth: 2)")
                hardwareCard("64 GB - 128 GB+ Unified RAM (M-Max / M-Ultra)", "Recommended Models: Full MoE models in RAM without disk reads\n• Mode: Full RAM\n• KV Cache: FP16\n• JetSpec: Enabled (Depth: 3, Branching: 2, Expert Cap: 8)")
            }
        }
    }

    // MARK: - 11. Troubleshooting & FAQs
    private var faqSection: some View {
        VStack(alignment: .leading, spacing: 16) {
            headerBadge("FAQs & Troubleshooting", color: .pink)

            Text("Frequently Asked Questions")
                .font(.title2).bold()

            faqCard(
                "Why does token speed decrease over long thinking chains?",
                "This occurs primarily because of the model's hybrid architecture. For example, Ornith 1.5 9B has 24 Gated DeltaNet layers (which run in constant O(1) time) and 8 full Grouped-Query Attention (GQA) layers (which scan all previous tokens in the KV cache on every step, scaling O(T)). Additionally, the displayed speed is a cumulative running average from token 1, meaning as instantaneous speed naturally drops at 4,000+ tokens, the displayed average will gradually slide toward 1.5-2.0 tok/s."
            )

            faqCard(
                "Why is repetition penalty 1.00 for Coder?",
                "Programming languages require repeating variable names, structural brackets, and keywords. Setting repetition penalty > 1.0 forces the model to invent erroneous synonyms and omit closing brackets. Use Presence Penalty instead (e.g. 1.50 as in the Assistant profile) if you want vocabulary variety without distorting code syntax."
            )

            faqCard(
                "How do I reset my settings to default?",
                "Open Settings (⌘,) -> Models, choose 'Configure Profiles…' from your active model's ellipsis menu, and click 'Reset to Defaults'. This restores factory-tuned parameters for the profile you are currently editing (Coder or Assistant), not both at once; repeat for the other profile if needed. If that model is the one currently loaded, the running session's sampling settings and Max Output Tokens follow immediately (the system prompt does not — it has its own Reset in the composer). For any other model the session is unchanged until you click 'Apply to Session'."
            )
        }
    }

    // MARK: - Budgets quoted from the profiles themselves

    /// The generic (cloud) profile's two budgets, as the Help pane quotes them.
    ///
    /// Read through `GenerationProfileSettings.defaultFor(type:)` rather than
    /// restated: that is the profile every cloud model — and every ungated local
    /// checkpoint — actually runs on, and its coder budget IS
    /// `CloudContextPolicy.unknownWindowReplyCeiling`. A hand-typed copy here was
    /// the same second-copy-of-a-load-bearing-number problem the profile default
    /// was written to avoid, and nothing checked it: the Help coverage test
    /// counts topic names, not figures.
    private var genericCloudCoderBudget: Int {
        GenerationProfileSettings.defaultFor(type: .coder).maxNewTokens
    }

    private var genericCloudAssistantBudget: Int {
        GenerationProfileSettings.defaultFor(type: .assistant).maxNewTokens
    }

    // MARK: - Helper Views & Components

    private func headerBadge(_ text: String, color: Color) -> some View {
        Text(text)
            .font(.system(size: 11, weight: .bold))
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(color.opacity(0.15))
            .foregroundColor(color)
            .cornerRadius(6)
    }

    private func infoBox<Content: View>(title: String, icon: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Image(systemName: icon)
                    .font(.system(size: 12, weight: .bold))
                    .foregroundColor(.accentColor)
                Text(title)
                    .font(.system(size: 13, weight: .bold))
            }
            content()
        }
        .padding(14)
        .background(Color(NSColor.controlBackgroundColor).opacity(0.5))
        .cornerRadius(10)
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.primary.opacity(0.08), lineWidth: 1))
    }

    private func shortcutRow(_ keys: String, _ description: String) -> some View {
        HStack {
            Text(keys)
                .font(.system(size: 11, weight: .bold, design: .monospaced))
                .padding(.horizontal, 6)
                .padding(.vertical, 2)
                .background(Color(NSColor.controlBackgroundColor))
                .cornerRadius(4)
                .overlay(RoundedRectangle(cornerRadius: 4).stroke(Color.primary.opacity(0.12), lineWidth: 1))
            Text(description)
                .font(.system(size: 12))
                .foregroundColor(.secondary)
        }
    }

    private func stepRow(_ number: Int, _ title: String, _ description: String) -> some View {
        HStack(alignment: .top, spacing: 12) {
            ZStack {
                Circle()
                    .fill(Color.accentColor.opacity(0.15))
                    .frame(width: 24, height: 24)
                Text("\(number)")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundColor(.accentColor)
            }
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.system(size: 13, weight: .semibold))
                Text(description)
                    .font(.system(size: 12))
                    .foregroundColor(.secondary)
            }
        }
    }

    private func bulletPoint(_ title: String, _ text: String) -> some View {
        HStack(alignment: .top, spacing: 8) {
            Text("•")
                .font(.system(size: 13, weight: .bold))
                .foregroundColor(.accentColor)
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.system(size: 12, weight: .semibold))
                Text(text)
                    .font(.system(size: 12))
                    .foregroundColor(.secondary)
            }
        }
    }

    private func paramCard(_ name: String, _ description: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(name)
                .font(.system(size: 12, weight: .bold))
                .foregroundColor(.primary)
            Text(description)
                .font(.system(size: 12))
                .foregroundColor(.secondary)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(NSColor.controlBackgroundColor).opacity(0.35))
        .cornerRadius(8)
    }

    private func precisionBadge(_ title: String, _ subtitle: String, _ description: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.system(size: 13, weight: .bold, design: .monospaced))
                .foregroundColor(.accentColor)
            Text(subtitle)
                .font(.system(size: 11, weight: .semibold))
            Text(description)
                .font(.system(size: 11))
                .foregroundColor(.secondary)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(NSColor.controlBackgroundColor).opacity(0.4))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.primary.opacity(0.08), lineWidth: 1))
    }

    private func hardwareCard(_ title: String, _ content: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .font(.system(size: 13, weight: .bold))
                .foregroundColor(.primary)
            Text(content)
                .font(.system(size: 11, design: .monospaced))
                .foregroundColor(.secondary)
                .lineSpacing(3)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(NSColor.controlBackgroundColor).opacity(0.4))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.primary.opacity(0.08), lineWidth: 1))
    }

    private func faqCard(_ question: String, _ answer: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "questionmark.circle.fill")
                    .foregroundColor(.accentColor)
                    .font(.system(size: 12))
                Text(question)
                    .font(.system(size: 13, weight: .bold))
            }
            Text(answer)
                .font(.system(size: 12))
                .foregroundColor(.secondary)
                .lineSpacing(2)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(NSColor.controlBackgroundColor).opacity(0.4))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.primary.opacity(0.08), lineWidth: 1))
    }
}
