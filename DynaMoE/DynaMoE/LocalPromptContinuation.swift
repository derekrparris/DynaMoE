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
        /// reports. On Gemma it is placed inside the still-open `<|turn>model`
        /// block (never a fresh model turn holding bare `<|tool_response>`
        /// blocks); on families whose tool turn ends with an assistant opener
        /// it replaces the base prompt's trailing assistant prefix.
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
    /// combined prompt, framed the way the live continuation framed it on
    /// `formattedPrompt + assistantTurnText`.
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
                // Gemma's template keeps tool responses inside the SAME
                // `<|turn>model` block as the call that produced them (no
                // `<turn|>` between them, and no fresh `<|turn>model` around
                // bare `<|tool_response>` blocks). `renderLocalWeightsPrompt`
                // sealed the last assistant turn with `<turn|>\n`; drop that
                // seal (and the trailing assistant prefix) to re-open the
                // model turn, then append the framed responses.
                var openTurn = strippingTrailingAssistantPrefix(
                    from: basePrompt, modelConfig: modelConfig,
                    modelSupportsThinking: modelSupportsThinking,
                    thinkingEnabled: thinkingEnabled, promptDialect: promptDialect
                )
                if openTurn.hasSuffix("<turn|>\n") {
                    openTurn = String(openTurn.dropLast("<turn|>\n".count))
                } else if openTurn.hasSuffix("<turn|>") {
                    openTurn = String(openTurn.dropLast("<turn|>".count))
                }
                let lastTurnOpen = openTurn.range(of: "<|turn>", options: .backwards)
                let endsInModelTurn = lastTurnOpen.map {
                    openTurn[$0.lowerBound...].hasPrefix("<|turn>model\n")
                } ?? false
                // If the last turn was a model turn we just unsealed, append
                // inside it; otherwise re-seal whatever turn stood last and
                // open a fresh `<|turn>model` block.
                var out = endsInModelTurn ? openTurn : openTurn + "<turn|>\n<|turn>model\n"
                // `formatGemmaToolResponseTurn` already ends with
                // `<|channel>thought\n` when thinking is on (and nothing when
                // off) — append it verbatim so the suffix is neither doubled
                // nor missing its channel opener.
                out += suffix.text
                return out
            }
            if isInkling(modelConfig) || isNemo(modelConfig) {
                // NemoChonk and Inkling 2 write no assistant prefix: generation
                // begins right after the last result block.
                return basePrompt + suffix.text
            }
            let stripped = strippingTrailingAssistantPrefix(
                from: basePrompt, modelConfig: modelConfig,
                modelSupportsThinking: modelSupportsThinking,
                thinkingEnabled: thinkingEnabled, promptDialect: promptDialect
            )
            // Live writes `continuationSeparator` between the sealed call turn
            // and the tool turn: `"\n"` on ChatML, Ling and Spark, `""` on
            // DeepSeek (`framedToolResponses` in ContentView).
            let separator = isDeepSeek(modelConfig) ? "" : "\n"
            var out = stripped + separator + suffix.text
            if !endsWithAssistantPrefix(
                out, modelConfig: modelConfig,
                thinkingEnabled: thinkingEnabled, promptDialect: promptDialect
            ) {
                out += assistantGenerationPrefix(
                    modelConfig: modelConfig,
                    modelSupportsThinking: modelSupportsThinking,
                    thinkingEnabled: thinkingEnabled,
                    promptDialect: promptDialect
                )
            }
            return out

        case .directive(let opensAssistantTurn):
            if isInkling(modelConfig) || isNemo(modelConfig) {
                // No assistant prefix in these templates: the directive is a
                // complete message of its own and generation follows it.
                return basePrompt + suffix.text
            }
            if isGemma(modelConfig), !opensAssistantTurn {
                // `afterSealedTurn` on Gemma: `harnessInstructionSuffix` writes
                // `\n\n<system>...\n</system>` (ChatML-ish text, no `<|turn>`).
                // Live appends it right after `<turn|>` with no `<|turn>model`
                // opener (`opensAssistantTurn == false`), so match live.
                let stripped = strippingTrailingAssistantPrefix(
                    from: basePrompt, modelConfig: modelConfig,
                    modelSupportsThinking: modelSupportsThinking,
                    thinkingEnabled: thinkingEnabled, promptDialect: promptDialect
                )
                return stripped + suffix.text
            }
            let stripped = strippingTrailingAssistantPrefix(
                from: basePrompt, modelConfig: modelConfig,
                modelSupportsThinking: modelSupportsThinking,
                thinkingEnabled: thinkingEnabled, promptDialect: promptDialect
            )
            // Both `opensAssistantTurn == true` (`insideAssistantTurn` or Ling's
            // native `<role>SYSTEM</role>...<role>ASSISTANT</role>` turn, which
            // already carries its own assistant opener) and
            // `opensAssistantTurn == false` (`afterSealedTurn`, which asks for
            // prose after a SEALED turn with NO assistant prefix) are appended
            // verbatim to the sealed history, exactly as the live continuation
            // appends them to `formattedPrompt + assistantTurnText`.
            _ = opensAssistantTurn
            return stripped + suffix.text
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
            // `renderLocalWeightsPrompt` and `formatSparkToolResponseTurn` both
            // write `<|Bot|></think>` when thinking is off (NOT `<think></think>`).
            return ChatPromptFormatter.sparkStartOfSentence + ChatPromptFormatter.sparkBotMarker
                + (thinkingEnabled ? "<think>" : "</think>")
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
        let sparkBase = ChatPromptFormatter.sparkStartOfSentence + ChatPromptFormatter.sparkBotMarker
        let lingBase = ChatPromptFormatter.lingRoleOpen + "ASSISTANT" + ChatPromptFormatter.lingRoleClose
        // Family-SCOPED candidates: never offer ChatML `<|im_start|>assistant`
        // stripping to a Ling/Spark/DeepSeek/Gemma prompt (and vice versa), and
        // always put the longest reasoning suffixes ahead of bare openers.
        var candidates: [String] = []
        if isLing(modelConfig) {
            candidates = [
                lingBase + "\n<think></think>",
                lingBase + "\n<think>",
                lingBase,
            ]
        } else if isSpark(modelConfig) {
            candidates = [
                sparkBase + "<think></think>",
                sparkBase + "<think>",
                sparkBase + "</think>",
                sparkBase,
            ]
        } else if isGemma(modelConfig) {
            candidates = [
                "<|turn>model\n" + ChatPromptFormatter.gemmaReasoningOpen + ChatPromptFormatter.gemmaReasoningClose,
                "<|turn>model\n",
            ]
        } else if isDeepSeek(modelConfig) {
            candidates = [
                promptDialect.assistantPrefix(thinkingEnabled: true),
                promptDialect.assistantPrefix(thinkingEnabled: false),
                promptDialect.markers.assistant,
            ]
        } else {
            candidates = [
                assistantGenerationPrefix(
                    modelConfig: modelConfig, modelSupportsThinking: modelSupportsThinking,
                    thinkingEnabled: thinkingEnabled, promptDialect: promptDialect
                ),
                assistantGenerationPrefix(
                    modelConfig: modelConfig, modelSupportsThinking: modelSupportsThinking,
                    thinkingEnabled: !thinkingEnabled, promptDialect: promptDialect
                ),
                "<|im_start|>assistant\n" + TurnTextSplitter.canonicalReasoningOpenTag + "\n\n"
                    + TurnTextSplitter.canonicalReasoningCloseTag + "\n\n",
                "<|im_start|>assistant\n" + TurnTextSplitter.canonicalReasoningOpenTag + "\n",
                "<|im_start|>assistant\n",
                "<|im_start|>assistant",
            ]
        }
        candidates = candidates.filter { !$0.isEmpty }.sorted { $0.count > $1.count }
        // Match the LONGEST candidate FIRST, and never strip a bare
        // `<|im_start|>assistant\n` when the prompt actually ends with a longer
        // reasoning suffix (`<think>\n` or `<think>\n\n</think>\n\n`): sorting
        // by `count` already orders longest-first, so the loop below must not
        // fall through to a shorter candidate after a longer one matched.
        for candidate in candidates where prompt.hasSuffix(candidate) {
            var stripped = String(prompt.dropLast(candidate.count))
            // `renderLocalWeightsPrompt` writes a newline after `<|im_end|>` and
            // `<turn|>` that `closedAssistantTurnText` (live's `assistantTurnText`)
            // does not write. Drop that ONE separator newline so appending the
            // suffix reproduces live's bytes (`<|im_end|>\n<|im_start|>system`, not
            // `<|im_end|>\n\n<|im_start|>system`).
            if stripped.hasSuffix("\n") {
                let withoutNewline = String(stripped.dropLast())
                if withoutNewline.hasSuffix("<|im_end|>") || withoutNewline.hasSuffix("<turn|>") {
                    stripped = withoutNewline
                }
            }
            return stripped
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
        let sparkBase = ChatPromptFormatter.sparkStartOfSentence + ChatPromptFormatter.sparkBotMarker
        let lingBase = ChatPromptFormatter.lingRoleOpen + "ASSISTANT" + ChatPromptFormatter.lingRoleClose
        let rawSuffixes: [String]
        if isLing(modelConfig) {
            rawSuffixes = [
                lingBase + "\n<think>", lingBase + "\n<think></think>", lingBase
            ]
        } else if isSpark(modelConfig) {
            rawSuffixes = [
                sparkBase + "<think>", sparkBase + "</think>",
                sparkBase + "<think></think>", sparkBase
            ]
        } else if isGemma(modelConfig) {
            rawSuffixes = [
                "<|turn>model\n" + ChatPromptFormatter.gemmaReasoningOpen,
                "<|turn>model\n"
            ]
        } else if isDeepSeek(modelConfig) {
            rawSuffixes = [
                promptDialect.assistantPrefix(thinkingEnabled: true),
                promptDialect.assistantPrefix(thinkingEnabled: false),
                promptDialect.markers.assistant,
            ]
        } else {
            rawSuffixes = [
                "<|im_start|>assistant\n" + TurnTextSplitter.canonicalReasoningOpenTag,
                "<|im_start|>assistant\n",
                "<|im_start|>assistant",
            ]
        }
        let filtered = rawSuffixes.filter { !$0.isEmpty }
        for suffix in filtered where text.hasSuffix(suffix) {
            return true
        }
        // Also tolerate trailing whitespace after an opener.
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        for suffix in filtered {
            let st = suffix.trimmingCharacters(in: .whitespacesAndNewlines)
            if !st.isEmpty, trimmed.hasSuffix(st) { return true }
        }
        return false
    }
}
