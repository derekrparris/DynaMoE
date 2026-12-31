//
//  LocalPromptContinuation.swift
//  DynaMoE
//
//  Rebuilds a local weights agent step's prompt after a context pre-flight
//  compaction, preserving the continuation-only suffix/directive and relay
//  reports that never lived in `ChatSession.messages`.
//

import Foundation

/// The continuation-only text that followed the previous assistant turn in a
/// step's spliced prompt and is NOT already represented in `ChatSession.messages`.
///
/// Tool outputs ARE stored on `ToolCallRecord.output` (and re-rendered by
/// `renderLocalWeightsPrompt`), and the assistant's own text is stored on the
/// message row. What is NOT stored is:
///   * mid-run / end-of-run subagent relay reports (`relayResponses` / `pendingRelay`);
///   * forced-synthesis directives;
///   * truncated-tool-call and uncalled-action-intent instructions.
///
/// Carrying exactly that remainder across a pre-flight lets the rebuilt prompt
/// re-attach it after the compacted history without duplicating tool outputs.
nonisolated struct LocalContinuationSuffix: Sendable, Equatable {
    enum Kind: Sendable, Equatable {
        /// A framed tool-response turn (`framedToolResponses`) carrying relay
        /// reports. For Gemma it is placed inside a `<|turn>model` block; for
        /// families whose tool turn ends with an assistant opener it replaces
        /// the base prompt's trailing assistant prefix.
        case toolResponse
        /// A harness directive (`harnessInstructionSuffix` or Ling's native
        /// continuation turn). `opensAssistantTurn` records whether `text`
        /// already ends with an assistant generation opener.
        case directive(opensAssistantTurn: Bool)
    }

    var text: String
    var kind: Kind

    static let empty = LocalContinuationSuffix(text: "", kind: .directive(opensAssistantTurn: false))
}

nonisolated enum LocalPromptContinuation {
    /// Builds the suffix for a harness directive, computing whether `text`
    /// already ends with an assistant opener for this family.
    static func directiveSuffix(
        _ text: String,
        modelConfig: ModelConfig?,
        thinkingEnabled: Bool,
        promptDialect: DeepSeekV41PromptDialect
    ) -> LocalContinuationSuffix {
        guard !text.isEmpty else { return .empty }
        let opens = endsWithAssistantPrefix(
            text, modelConfig: modelConfig,
            thinkingEnabled: thinkingEnabled, promptDialect: promptDialect
        )
        return LocalContinuationSuffix(text: text, kind: .directive(opensAssistantTurn: opens))
    }

    /// Appends `suffix` to a freshly rendered compacted `basePrompt` (which
    /// ends with the template's assistant generation prefix) and returns the
    /// combined prompt.
    ///
    /// The caller RE-ENCODES the returned string (never splices stale token
    /// ids), because compaction changed the prefix tokens.
    static func appendingSuffix(
        to basePrompt: String,
        suffix: LocalContinuationSuffix,
        modelConfig: ModelConfig?,
        modelSupportsThinking: Bool,
        thinkingEnabled: Bool,
        promptDialect: DeepSeekV41PromptDialect
    ) -> String {
        guard !suffix.text.isEmpty else { return basePrompt }
        switch suffix.kind {
        case .toolResponse:
            if isGemma(modelConfig) {
                // Gemma keeps tool responses inside a `<|turn>model` block.
                // Open a fresh model turn after the last sealed history turn
                // rather than assuming the last kept row was an assistant.
                let stripped = strippingTrailingAssistantPrefix(
                    from: basePrompt, modelConfig: modelConfig,
                    modelSupportsThinking: modelSupportsThinking,
                    thinkingEnabled: thinkingEnabled, promptDialect: promptDialect
                )
                return stripped + "<|turn>model\n" + suffix.text
            }
            if endsWithAssistantPrefix(
                suffix.text, modelConfig: modelConfig,
                thinkingEnabled: thinkingEnabled, promptDialect: promptDialect
            ) {
                return strippingTrailingAssistantPrefix(
                    from: basePrompt, modelConfig: modelConfig,
                    modelSupportsThinking: modelSupportsThinking,
                    thinkingEnabled: thinkingEnabled, promptDialect: promptDialect
                ) + suffix.text
            }
            // NemoChonk and Inkling 2 write no assistant prefix: generation
            // begins right after the last message's end marker.
            return basePrompt + suffix.text

        case .directive(let opensAssistantTurn):
            if isInkling(modelConfig) || isNemo(modelConfig) {
                // No assistant prefix in these templates: the directive is a
                // complete message of its own and generation follows it.
                return basePrompt + suffix.text
            }
            let stripped = strippingTrailingAssistantPrefix(
                from: basePrompt, modelConfig: modelConfig,
                modelSupportsThinking: modelSupportsThinking,
                thinkingEnabled: thinkingEnabled, promptDialect: promptDialect
            )
            if opensAssistantTurn {
                return stripped + suffix.text
            }
            // `afterSealedTurn` directive: `stripped` already ends with the
            // previous turn's closer (`<|im_end|>`, `</s>`, `<turn|>`, ...), so
            // append the directive and re-open the assistant turn. Keep the
            // family's separator before `<system>` (`harnessInstructionSuffix`
            // writes `\n\n<system>` for ChatML) so the frame matches the
            // live continuation byte-for-byte.
            // `suffix.text` from `harnessInstructionSuffix` already carries its
            // own leading separator (`\n\n<system>` or `\n<|im_start|>system`),
            // so append it verbatim after `stripped` (which ends with the
            // previous turn's closer) and re-open the assistant turn.
            return stripped + suffix.text + assistantGenerationPrefix(
                modelConfig: modelConfig,
                modelSupportsThinking: modelSupportsThinking,
                thinkingEnabled: thinkingEnabled,
                promptDialect: promptDialect
            )
        }
    }

    /// Whether `prompt` actually delivers every report in `reports` to the
    /// model. Checked before `markSubagentSummariesRelayed` so a report that
    /// was dropped or elided stays pending instead of being marked read.
    static func promptDeliversReports(_ prompt: String, reports: [String]) -> Bool {
        guard !reports.isEmpty else { return true }
        for report in reports {
            guard let id = ContentView.relayedRunId(inOutput: report) else { return false }
            let marker = "[SUBAGENT_RESULT] id=\(id.uuidString)"
            guard prompt.contains(marker) else { return false }
        }
        return true
    }

    // MARK: - Family framing helpers

    // Nonisolated family predicates over `ModelConfig`'s STORED fields (the
    // computed `isXModel` properties are MainActor-isolated and would emit
    // concurrency warnings from this `nonisolated` type).
    private static func isInkling(_ c: ModelConfig?) -> Bool {
        guard let c else { return false }
        return ModelConfig.isInkling2Identity(
            modelType: c.modelType, textModelType: c.textConfig?.modelType,
            architectures: c.architectures
        )
    }

    private static func isNemo(_ c: ModelConfig?) -> Bool {
        guard let c else { return false }
        return ModelConfig.isNemoChonkIdentity(
            modelType: c.modelType, architectures: c.architectures
        )
    }

    private static func isDeepSeek(_ c: ModelConfig?) -> Bool {
        guard let c else { return false }
        let raw = (c.modelType ?? "").lowercased()
        let text = (c.textConfig?.modelType ?? "").lowercased()
        let archs = (c.architectures ?? []).map { $0.lowercased() }
        return raw.contains("deepseek_v41") || raw.contains("deepseek_v4.1")
            || text.contains("deepseek_v41")
            || archs.contains(where: { $0.contains("deepseekv41") })
    }

    private static func isLing(_ c: ModelConfig?) -> Bool {
        guard let c, !isInkling(c) else { return false }
        let raw = (c.modelType ?? "").lowercased()
        let archs = (c.architectures ?? []).map { $0.lowercased() }
        return raw.contains("bailing") || raw.contains("ling")
            || archs.contains(where: { $0.contains("bailing") || $0.contains("ling") })
    }

    private static func isSpark(_ c: ModelConfig?) -> Bool {
        guard let c else { return false }
        return ModelConfig.isSparkModel(modelType: c.modelType, architectures: c.architectures)
    }

    private static func isGemma(_ c: ModelConfig?) -> Bool {
        guard let c else { return false }
        let raw = (c.modelType ?? "").lowercased()
        let text = (c.textConfig?.modelType ?? "").lowercased()
        let archs = (c.architectures ?? []).map { $0.lowercased() }
        return raw.contains("gemma4") || text.contains("gemma4")
            || archs.contains(where: { $0.contains("gemma4") })
    }


    static func assistantGenerationPrefix(
        modelConfig: ModelConfig?,
        modelSupportsThinking: Bool,
        thinkingEnabled: Bool,
        promptDialect: DeepSeekV41PromptDialect
    ) -> String {
        if isInkling(modelConfig) || isNemo(modelConfig) {
            return ""
        }
        if isDeepSeek(modelConfig) {
            return promptDialect.assistantPrefix(thinkingEnabled: thinkingEnabled)
        }
        if isLing(modelConfig) {
            return ChatPromptFormatter.lingRoleOpen + "ASSISTANT" + ChatPromptFormatter.lingRoleClose
                + (thinkingEnabled ? "\n<think>" : "\n<think></think>")
        }
        if isSpark(modelConfig) {
            return ChatPromptFormatter.sparkStartOfSentence + ChatPromptFormatter.sparkBotMarker
                + (thinkingEnabled ? "<think>" : "<think></think>")
        }
        if isGemma(modelConfig) {
            return "<|turn>model\n" + (thinkingEnabled
                ? ""
                : ChatPromptFormatter.gemmaReasoningOpen + ChatPromptFormatter.gemmaReasoningClose)
        }
        let think: String
        if thinkingEnabled {
            think = TurnTextSplitter.canonicalReasoningOpenTag + "\n"
        } else if modelSupportsThinking {
            think = TurnTextSplitter.canonicalReasoningOpenTag + "\n\n" + TurnTextSplitter.canonicalReasoningCloseTag + "\n\n"
        } else {
            think = ""
        }
        return "<|im_start|>assistant\n" + think
    }

    static func strippingTrailingAssistantPrefix(
        from prompt: String,
        modelConfig: ModelConfig?,
        modelSupportsThinking: Bool,
        thinkingEnabled: Bool,
        promptDialect: DeepSeekV41PromptDialect
    ) -> String {
        let candidates = [
            assistantGenerationPrefix(
                modelConfig: modelConfig, modelSupportsThinking: modelSupportsThinking,
                thinkingEnabled: thinkingEnabled, promptDialect: promptDialect
            ),
            assistantGenerationPrefix(
                modelConfig: modelConfig, modelSupportsThinking: modelSupportsThinking,
                thinkingEnabled: !thinkingEnabled, promptDialect: promptDialect
            ),
            "<|im_start|>assistant\n",
            "<|im_start|>assistant",
        ].filter { !$0.isEmpty }.sorted { $0.count > $1.count }
        for candidate in candidates where prompt.hasSuffix(candidate) {
            return String(prompt.dropLast(candidate.count))
        }
        return prompt
    }

    static func endsWithAssistantPrefix(
        _ text: String,
        modelConfig: ModelConfig?,
        thinkingEnabled: Bool,
        promptDialect: DeepSeekV41PromptDialect
    ) -> Bool {
        if isInkling(modelConfig) || isNemo(modelConfig) {
            return false
        }
        // Match against the exact suffix WITHOUT trimming interior newlines:
        // trimming `text` while comparing against a prefix that ends in
        // `<think>\n` (or `<think>`) is fine only if BOTH are trimmed the same
        // way, so trim trailing newlines on both sides consistently and also
        // check the raw suffix.
        let rawSuffixes = [
            assistantGenerationPrefix(
                modelConfig: modelConfig, modelSupportsThinking: true,
                thinkingEnabled: thinkingEnabled, promptDialect: promptDialect
            ),
            assistantGenerationPrefix(
                modelConfig: modelConfig, modelSupportsThinking: true,
                thinkingEnabled: !thinkingEnabled, promptDialect: promptDialect
            ),
            "<|im_start|>assistant\n" + TurnTextSplitter.canonicalReasoningOpenTag,
            "<|im_start|>assistant\n",
            "<|im_start|>assistant",
            "<role>ASSISTANT</role>\n<think>",
            "<role>ASSISTANT</role>\n<think></think>",
            "<role>ASSISTANT</role>",
            ChatPromptFormatter.sparkStartOfSentence + ChatPromptFormatter.sparkBotMarker + "<think>",
            ChatPromptFormatter.sparkStartOfSentence + ChatPromptFormatter.sparkBotMarker,
            "<|turn>model\n",
            promptDialect.assistantPrefix(thinkingEnabled: true),
            promptDialect.assistantPrefix(thinkingEnabled: false),
        ].filter { !$0.isEmpty }
        for suffix in rawSuffixes where text.hasSuffix(suffix) {
            return true
        }
        // Also tolerate trailing whitespace after an opener.
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        for suffix in rawSuffixes {
            let st = suffix.trimmingCharacters(in: .whitespacesAndNewlines)
            if !st.isEmpty, trimmed.hasSuffix(st) { return true }
        }
        return false
    }
}
