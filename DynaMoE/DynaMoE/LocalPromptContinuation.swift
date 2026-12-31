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

        case .directive:
            if isInkling(modelConfig) || isNemo(modelConfig) {
                // No assistant prefix in these templates: the directive is a
                // complete message of its own and generation follows it.
                return basePrompt + suffix.text
            }
            // `strippingTrailingAssistantPrefix` leaves the history ending on
            // its own turn closer (`<|im_end|>`, `<turn|>`, `<|role_end|>`,
            // `<｜end▁of▁sentence｜>`) — the exact point live's
            // `formattedPrompt + assistantTurnText` ended on before appending
            // the suffix. Both `opensAssistantTurn == true` (Ling's native
            // `<role>SYSTEM</role>...<role>ASSISTANT</role>` turn, which carries
            // its own assistant opener, or an explicit assistant opener) and
            // `opensAssistantTurn == false` (`afterSealedTurn`, which asks for
            // prose after a sealed turn with NO assistant prefix, and
            // `insideAssistantTurn`, which writes its own
            // `\n<|im_start|>system...\n<|im_end|>\n<|im_start|>assistant\n` frame)
            // are appended verbatim — matching live byte-for-byte on every
            // family, with no extra separator and no extra assistant prefix.
            let stripped = strippingTrailingAssistantPrefix(
                from: basePrompt, modelConfig: modelConfig,
                modelSupportsThinking: modelSupportsThinking,
                thinkingEnabled: thinkingEnabled, promptDialect: promptDialect
            )
            return stripped + suffix.text
        }
    }

    /// Re-attaches earlier steps' relay reports and this step's own
    /// continuation suffix to a freshly rendered compacted prompt.
    ///
    /// One composition for the production pre-flight rebuild and its parity
    /// tests: the earlier reports land in the family's own sealed-turn frame
    /// FIRST, then the step's own suffix is applied on top, so Gemma's
    /// `.toolResponse` branch sees a real `<|turn>system ... <turn|>` turn
    /// instead of a raw `<system>` block inside what it believed was still the
    /// model's open turn.
    static func appendingContinuation(
        to basePrompt: String,
        earlierReports: [String],
        continuationSuffix: LocalContinuationSuffix?,
        modelConfig: ModelConfig?,
        modelSupportsThinking: Bool,
        thinkingEnabled: Bool,
        promptDialect: DeepSeekV41PromptDialect
    ) -> String {
        var prompt = basePrompt
        if !earlierReports.isEmpty {
            let earlierDirective = ChatPromptFormatter.harnessInstructionSuffix(
                "Earlier delegated-subagent report(s) delivered in this run:\n\n"
                    + LocalSubagentRelay.boundedContext(earlierReports),
                modelConfig: modelConfig,
                in: .afterSealedTurn
            )
            prompt = appendingSuffix(
                to: prompt,
                suffix: .init(text: earlierDirective, kind: .directive(opensAssistantTurn: false)),
                modelConfig: modelConfig,
                modelSupportsThinking: modelSupportsThinking,
                thinkingEnabled: thinkingEnabled,
                promptDialect: promptDialect
            )
        }
        if let continuationSuffix {
            prompt = appendingSuffix(
                to: prompt,
                suffix: continuationSuffix,
                modelConfig: modelConfig,
                modelSupportsThinking: modelSupportsThinking,
                thinkingEnabled: thinkingEnabled,
                promptDialect: promptDialect
            )
        }
        return prompt
    }

    /// Builds a pre-flight `.toolResponse` suffix for the relay reports
    /// gathered for the next step, or nil when there are none.
    ///
    /// The guard is on `reports.isEmpty`, NOT on the framed string being
    /// empty: the ChatML, Ling and Spark tool-response formatters always write
    /// a role frame (and an assistant prefix) even for zero responses, so
    /// testing their output for emptiness turned every tool continuation with
    /// no completed subagents into an empty tool/user turn injected into the
    /// rebuilt prompt.
    static func relayToolResponseSuffix(
        reports: [String],
        framing: ([String]) -> String
    ) -> LocalContinuationSuffix? {
        guard !reports.isEmpty else { return nil }
        let turn = framing(reports)
        guard !turn.isEmpty else { return nil }
        return LocalContinuationSuffix(text: turn, kind: .toolResponse)
    }

    /// The reports in `reports` whose `[SUBAGENT_RESULT] id=<uuid>` marker is
    /// actually present in `prompt`.
    ///
    /// `markSubagentSummariesRelayed` must only be handed these: a report a
    /// rebuild dropped or elided stays pending and is re-gathered later rather
    /// than being marked read.
    static func deliveredReports(_ reports: [String], in prompt: String) -> [String] {
        reports.filter { report in
            guard let id = ContentView.relayedRunId(inOutput: report) else { return false }
            return prompt.contains("[SUBAGENT_RESULT] id=\(id.uuidString)")
        }
    }

    /// The reports in `reports` whose marker is NOT already present in
    /// `suffixText`. Used by a pre-flight rebuild to re-attach earlier steps'
    /// relay reports without duplicating the ones this step's own suffix
    /// already carries.
    static func reportsNotInSuffix(_ reports: [String], suffixText: String) -> [String] {
        reports.filter { report in
            guard let id = ContentView.relayedRunId(inOutput: report) else { return true }
            return !suffixText.contains("[SUBAGENT_RESULT] id=\(id.uuidString)")
        }
    }

    /// Whether `prompt` actually delivers every report in `reports` to the
    /// model. Checked before `markSubagentSummariesRelayed` so a report that
    /// was dropped or elided stays pending instead of being marked read.
    static func promptDeliversReports(_ prompt: String, reports: [String]) -> Bool {
        guard !reports.isEmpty else { return true }
        return deliveredReports(reports, in: prompt).count == reports.count
    }

    // MARK: - Family framing helpers

    // Nonisolated family predicates over `ModelConfig`'s nonisolated identity.
    private static func isInkling(_ c: ModelConfig?) -> Bool {
        c?.isInkling2Model == true
    }

    private static func isNemo(_ c: ModelConfig?) -> Bool {
        c?.isNemoChonkModel == true
    }

    private static func isDeepSeek(_ c: ModelConfig?) -> Bool {
        c?.isDeepSeekV41Model == true
    }

    private static func isLing(_ c: ModelConfig?) -> Bool {
        c?.isLingModel == true
    }

    private static func isSpark(_ c: ModelConfig?) -> Bool {
        c?.isSparkModel == true
    }

    private static func isGemma(_ c: ModelConfig?) -> Bool {
        c?.isGemma4Model == true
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
