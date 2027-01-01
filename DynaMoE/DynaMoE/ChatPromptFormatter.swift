//
//  ChatPromptFormatter.swift
//  DynaMoE
//
//  Per-family chat prompt templating, extracted verbatim from the former
//  inline implementation in `ContentView.startAutoregressiveGeneration` so it
//  can be exercised by both the chat UI and the OpenAI/Anthropic-compatible
//  server adapters. Pure string assembly: no Metal, no sessions, no SwiftUI.
//
//  CAUTION: the literals below embed model-family control tags (some with
//  multibyte lookalikes). Never retype them by hand; verify codepoints if a
//  render ever shows a stripped tag (see AGENTS.md "Reading files safely").
//

import Foundation

public enum ChatPromptFormatter {

    /// Builds the fully templated prompt string for one generation turn.
    /// `prompt` is either the plain user text or an already-formatted
    /// continuation (agent tool responses, synthesis directives) — the
    /// "already templated" probes match those custom prompts verbatim.
    public static func formatPrompt(
        prompt: String,
        cleanSystem: String,
        thinkingEnabled: Bool,
        modelSupportsThinking: Bool,
        modelConfig: ModelConfig?,
        thinkingEffort: ThinkingEffort? = nil,
        promptDialect: DeepSeekV41PromptDialect = DeepSeekV41PromptDialect(),
        inklingTools: [Inkling2ToolDeclaration] = [],
        nemoChonkTools: [NemoChonkToolDeclaration] = [],
        nemoChonkEffortLevel: NemoChonkEffort? = nil
    ) -> String {
        let thinkSuffix: String
        if thinkingEnabled {
            thinkSuffix = Self.openReasoningSuffix
        } else if modelSupportsThinking {
            thinkSuffix = Self.emptyReasoningSuffix
        } else {
            thinkSuffix = ""
        }

        let isLing = (modelConfig?.isLingModel == true)
        let formattedPrompt: String
        if modelConfig?.isNemoChonkModel == true {
            // Mistral 5 Nano: the v15 template. The prompt opens with BOS and
            // always carries the [MODEL_SETTINGS] block; there is no assistant
            // prefix, so generation begins after the last [/INST].
            if isAlreadyNemoChonkTemplated(prompt) {
                formattedPrompt = prompt
            } else {
                let turns: [NemoChonkTurn] = [
                    cleanSystem.isEmpty ? nil : .system(cleanSystem),
                    .user(prompt),
                ].compactMap { $0 }
                formattedPrompt = Self.nemoChonkRendered(
                    turns: turns,
                    effort: NemoChonkEffort.from(
                        thinkingEnabled: thinkingEnabled, effort: thinkingEffort,
                        level: nemoChonkEffortLevel
                    ),
                    tools: nemoChonkTools,
                    lastResort: [cleanSystem, prompt].filter { !$0.isEmpty }.joined(separator: "\n\n")
                )
            }
        } else if modelConfig?.isInkling2Model == true {
            // Inkling 2: role markers plus typed content blocks, and an effort
            // line as its own system message. The template has no assistant
            // prefix -- generation begins after the last message's end marker --
            // so `thinkingEnabled` moves the EFFORT value, not a suffix.
            if isAlreadyInklingTemplated(prompt) {
                formattedPrompt = prompt
            } else {
                var turns: [Inkling2Turn] = []
                if !cleanSystem.isEmpty { turns.append(.system(cleanSystem)) }
                turns.append(.user([.text(prompt)]))
                formattedPrompt = Self.inklingRendered(
                    turns: turns,
                    effort: Self.inkling2Effort(
                        thinkingEnabled: thinkingEnabled, thinkingEffort: thinkingEffort
                    ),
                    tools: inklingTools,
                    // Same rule as the conversation fallback: keep the system
                    // prompt as well as the user's own text.
                    lastResort: [cleanSystem, prompt]
                        .filter { !$0.isEmpty }
                        .joined(separator: "\n\n")
                )
            }
        } else if modelConfig?.isDeepSeekV41Model == true {
            // DeepSeek V4.1: fullwidth-bar role markers, and an effort budget
            // rendered inside the system turn rather than a named thinking level.
            if isAlreadyDeepSeekTemplated(prompt, markers: promptDialect.markers) {
                formattedPrompt = prompt
            } else {
                formattedPrompt = promptDialect.render(
                    turns: [.init(isUser: true, text: prompt)],
                    cleanSystem: cleanSystem,
                    thinkingEnabled: thinkingEnabled,
                    effort: thinkingEffort
                )
            }
        } else if isLing {
            if prompt.contains(Self.lingRoleOpen) {
                formattedPrompt = prompt
            } else {
                let lingThinking = thinkingEnabled ? "detailed thinking on" : "detailed thinking off"
                let sysPart = cleanSystem.isEmpty ? lingThinking : "\(cleanSystem)\n\(lingThinking)"
                let thinkTag = thinkingEnabled ? "\n<think>" : "\n<think></think>"
                formattedPrompt = Self.lingRoleOpen + "SYSTEM" + Self.lingRoleClose + sysPart
                    + Self.lingRoleEnd + Self.lingRoleOpen + "HUMAN" + Self.lingRoleClose + prompt
                    + Self.lingRoleEnd + Self.lingRoleOpen + "ASSISTANT" + Self.lingRoleClose + thinkTag
            }
        } else if modelConfig?.isSparkModel == true {
            // Spark 2.5 DeepSeek-style dialect; X2.6 adds the effort line to the
            // System block (never when thinking is off, per the template).
            if prompt.contains(Self.sparkBotMarker) || prompt.contains(Self.sparkUserMarker)
                || prompt.contains(Self.sparkSystemMarker) {
                formattedPrompt = prompt
            } else {
                let systemBody = Self.sparkSystemBody(
                    cleanSystem: cleanSystem,
                    thinkingEnabled: thinkingEnabled,
                    thinkingEffort: thinkingEffort
                )
                var p = Self.sparkStartOfSentence + Self.sparkSystemMarker + "\n" + systemBody + Self.sparkEndOfSentence
                p += Self.sparkStartOfSentence + Self.sparkUserMarker + prompt + Self.sparkEndOfSentence
                let sparkThink = thinkingEnabled ? "<think>" : "<think></think>"
                p += Self.sparkStartOfSentence + Self.sparkBotMarker + sparkThink
                formattedPrompt = p
            }
        } else if modelConfig?.isGemma4Model == true {
            // Gemma 4 canonical chat template
            if prompt.contains("<|turn>") {
                formattedPrompt = prompt
            } else {
                var p = "<bos>"
                if thinkingEnabled {
                    p += "<|turn>system\n<|think|>\n\(cleanSystem)<turn|>\n"
                } else if !cleanSystem.isEmpty {
                    p += "<|turn>system\n\(cleanSystem)<turn|>\n"
                }
                p += "<|turn>user\n\(prompt)<turn|>\n"
                if thinkingEnabled {
                    p += "<|turn>model\n"
                } else {
                    p += "<|turn>model\n" + Self.gemmaReasoningOpen + Self.gemmaReasoningClose
                }
                formattedPrompt = p
            }
        } else if prompt.contains("<|im_start|>") {
            var p = prompt
            if !cleanSystem.isEmpty && !prompt.contains("<|im_start|>system") {
                p = "<|im_start|>system\n\(cleanSystem)<|im_end|>\n" + p
            }
            let trimmed = p.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.hasSuffix("<|im_start|>assistant") {
                if thinkingEnabled {
                    p = trimmed + "\n<think>\n"
                } else if modelSupportsThinking {
                    p = trimmed + "\n<think>\n\n</think>\n\n"
                }
            }
            formattedPrompt = p
        } else if !cleanSystem.isEmpty {
            formattedPrompt = "<|im_start|>system\n\(cleanSystem)<|im_end|>\n<|im_start|>user\n\(prompt)<|im_end|>\n<|im_start|>assistant\n\(thinkSuffix)"
        } else {
            formattedPrompt = "<|im_start|>user\n\(prompt)<|im_end|>\n<|im_start|>assistant\n\(thinkSuffix)"
        }
        return formattedPrompt
    }

    /// Spark 2.5 (DeepSeek-style) end-of-sentence marker. Built from unicode
    /// escapes so a renderer can never mangle the fullwidth bars / block
    /// underscores (AGENTS.md: "Reading files safely"). `nonisolated` for the
    /// same reason as the framing below: `PromptMarkers` reads it from a
    /// nonisolated context, and default main-actor isolation would make that a
    /// concurrency diagnostic.
    public nonisolated static let sparkEndOfSentence = "<\u{FF5C}end\u{2581}of\u{2581}sentence\u{FF5C}>"

    /// Spark 2.5's remaining turn framing. `nonisolated` because
    /// `PromptMarkers` sanitizes them from a nonisolated context, and named
    /// here so the sanitizer and the renderer cannot disagree byte for byte.
    public nonisolated static let sparkStartOfSentence = "<\u{FF5C}start\u{2581}of\u{2581}sentence\u{FF5C}>"
    public nonisolated static let sparkSystemMarker = "<|System|>"
    public nonisolated static let sparkUserMarker = "<|User|>"
    public nonisolated static let sparkBotMarker = "<|Bot|>"
    public nonisolated static let sparkToolMarker = "<|Tool|>"

    /// Ling/Bailing 3.0's role spans. The assistant turn boundary is
    /// `<role>ASSISTANT</role>`, so both halves of the span are control syntax.
    public nonisolated static let lingRoleOpen = "<role>"
    public nonisolated static let lingRoleClose = "</role>"
    public nonisolated static let lingRoleEnd = "<|role_end|>"

    /// Spark X2.6's thinking-level instruction, appended to the System block
    /// when the model's chat template exposes `reasoning_effort` (levels:
    /// low/high; thinking off emits nothing, matching the template). Verbatim
    /// from Spark-X2.6-4B's `chat_template.jinja` `reasoning_instructions`;
    /// the leading newline separates it from the system base line.
    public static func sparkThinkingEffortInstructions(level: ThinkingEffort) -> String {
        "\n`thinking_effort` guides on how much to think in your thinking channel (not including the response channel), supported values include `low` and `high`.\nNow the system is invoked with `thinking_effort=\(level.rawValue)`."
    }

    /// Renders Spark's System block body the way the model's own template
    /// does: the default assistant sentence (with the effort instruction when
    /// thinking is on), then any tools block, then the caller's system text.
    /// Recognizes both the in-app `# Tools` section and the server's appended
    /// tool declaration so the instruction never lands after the tools.
    public static func sparkSystemBody(
        cleanSystem: String,
        thinkingEnabled: Bool,
        thinkingEffort: ThinkingEffort?
    ) -> String {
        let defaultSentence = "you are a helpful assistant."
        let effortLine = (thinkingEnabled ? thinkingEffort : nil)
            .map { sparkThinkingEffortInstructions(level: $0) } ?? ""
        let base = defaultSentence + effortLine
        guard !cleanSystem.isEmpty else { return base }
        // In-app agent prompt: [date/prefix]\n\n# Tools ... [client system].
        if let range = cleanSystem.range(of: "\n\n# Tools") {
            let prefix = String(cleanSystem[..<range.lowerBound])
            let rest = String(cleanSystem[range.lowerBound...])
            return base + (prefix.isEmpty ? "" : "\n\n" + prefix) + rest
        }
        // Server tool declaration: [client system]\n\nYou have access ...
        if let range = cleanSystem.range(of: "\n\nYou have access to the following functions.") {
            let client = String(cleanSystem[..<range.lowerBound])
            let tools = String(cleanSystem[range.lowerBound...])
            return base + tools + (client.isEmpty ? "" : "\n\n" + client)
        }
        return base + "\n\n" + cleanSystem
    }

    /// Nanbeige 4.3's tool-result block. The checkpoint's template has no tool
    /// role: a result rides a USER turn as `<tool_response>…</tool_response>`,
    /// one block per executed call, the turn closed once. The trailing newline
    /// matches what `AgentHarness.formatToolResponseTurn` emits live, so a
    /// rebuilt history and the live continuation stay byte-compatible (which is
    /// what lets a post-tool turn extend the previous turn's pinned prefix).
    public static func nanbeigeToolResponse(text: String) -> String {
        "<tool_response>\n" + text + "\n</tool_response>\n"
    }

    /// Nanbeige 4.3's own tool-call markup, used only to REBUILD a call whose
    /// raw text is no longer in the stored turn (the raw call survives in every
    /// turn this app produced). The family documents the `qwen3_coder` parser,
    /// which is this XML form: the arguments are `<parameter=name>` children of
    /// one `<function=name>` inside a `<tool_call>` container, each value on its
    /// own lines.
    public static func nanbeigeToolCallBlock(name: String, arguments: [String: String]) -> String {
        var block = "<tool_call>\n<function=" + name + ">\n"
        for key in arguments.keys.sorted() {
            block += "<parameter=" + key + ">\n" + (arguments[key] ?? "") + "\n</parameter>\n"
        }
        block += "</function>\n</tool_call>"
        return block
    }

    /// The System block a family renders, i.e. what a digest over "the system
    /// prompt the model saw" has to cover. Both dialects with a graded effort
    /// level put it inside that block (Spark appends `thinking_effort`, DeepSeek
    /// V4.1 prefixes its `Reasoning Effort:` line), so a level change has to
    /// change this string; otherwise a recorded raw turn stays trusted under a
    /// system prompt it was never generated with. A family with no graded level
    /// contributes the caller's text unchanged.
    ///
    /// Inkling 2 is the exception that makes the rule visible: its template
    /// renders the tool declarations and the effort line as messages of their
    /// own ahead of the conversation rather than folding them into the system
    /// text, so this returns that whole header. A digest over `cleanSystem`
    /// alone would be shared by two requests whose tools, effort or thinking
    /// differ, and a follow-up would splice a generation produced against a
    /// different header into its prompt.
    public static func renderedSystemBody(
        cleanSystem: String,
        thinkingEnabled: Bool,
        thinkingEffort: ThinkingEffort?,
        modelConfig: ModelConfig?,
        promptDialect: DeepSeekV41PromptDialect = DeepSeekV41PromptDialect(),
        inklingTools: [Inkling2ToolDeclaration] = [],
        nemoChonkTools: [NemoChonkToolDeclaration] = [],
        nemoChonkEffortLevel: NemoChonkEffort? = nil
    ) throws -> String {
        if modelConfig?.isSparkModel == true {
            return sparkSystemBody(
                cleanSystem: cleanSystem,
                thinkingEnabled: thinkingEnabled,
                thinkingEffort: thinkingEffort
            )
        }
        if modelConfig?.isDeepSeekV41Model == true {
            return promptDialect.systemBody(
                cleanSystem: cleanSystem,
                thinkingEnabled: thinkingEnabled,
                effort: thinkingEffort
            )
        }
        if modelConfig?.isInkling2Model == true {
            let prompt = Inkling2Prompt()
            var header = cleanSystem
            if !inklingTools.isEmpty {
                header += try prompt.toolDeclarationLine(inklingTools)
            }
            header += try prompt.effortLine(
                inkling2Effort(thinkingEnabled: thinkingEnabled, thinkingEffort: thinkingEffort)
            )
            return header
        }
        if modelConfig?.isNemoChonkModel == true {
            // The v15 template renders the tool declarations and the effort
            // line as their own blocks (before the settings block), so the
            // digest that decides whether a recorded turn is still valid has to
            // cover them: changing the tools or the effort changes the prompt.
            var header = cleanSystem
            if !nemoChonkTools.isEmpty {
                header += try NemoChonkPrompt().toolDeclarationBlock(nemoChonkTools)
            }
            header += NemoChonkPrompt().settingsBlock(
                NemoChonkEffort.from(
                    thinkingEnabled: thinkingEnabled, effort: thinkingEffort,
                    level: nemoChonkEffortLevel
                )
            )
            return header
        }
        return cleanSystem
    }

    /// Gemma 4's native reasoning channel markers. The model opens the channel
    /// itself after `<|turn>model` when thinking is on, so a completed turn's
    /// echoed reasoning must be re-wrapped in them: the canonical
    /// ` thinking`/`</think>` markers the adapters fold in are the *other*
    /// families' tags and would not reproduce the pinned generation.
    nonisolated static let gemmaChannelOpen = "<|channel>"
    nonisolated static let gemmaChannelClose = "<channel|>"
    nonisolated static let gemmaThinkMarker = "<|think|>"
    nonisolated static let gemmaReasoningOpen = gemmaChannelOpen + "thought\n"
    nonisolated static let gemmaReasoningClose = gemmaChannelClose

    /// Prefixes the protocol adapters use to re-render an assistant tool-call
    /// turn out of a client's echoed `tool_calls` / `tool_use` structure. A
    /// faithful echo of a tool-call turn only ever arrives in this form (never
    /// as the raw tagged markup the model emitted), so the server's turn memory
    /// has to recognize it to reproduce the pinned generation.
    /// The tool calls an adapter's echoed assistant turn describes, together
    /// with the reasoning/content that precedes the echo, or nil when the turn
    /// is not that echo.
    ///
    /// Both adapters render a client's `tool_calls` as
    /// `<prefix>\n<one JSON object per line>` where the prefix is
    /// `openAIToolCallEchoPrefix` or `anthropicToolCallEchoPrefix` and each line
    /// is `{"arguments": "...", "id": "...", "name": "..."}`. The family's own
    /// rendering is `[TOOL_CALLS]name[ARGS]{json}`, so the echo is reduced back
    /// to the calls it names.
    ///
    /// The echo is the TRAILING block of the adapter's rendered assistant turn:
    /// a turn that also carried reasoning or content is joined as
    /// `reasoning + close tag`, `content`, then the prefix -- separated by
    /// `\n\n` -- so the prefix is found at the start of a line, not only at
    /// index 0. `leading` is everything before it, for the formatter to split
    /// back into reasoning and content. (Requiring index 0 lost the calls for
    /// every echoed turn that had reasoning or text, which is the normal
    /// API-client flow.)
    ///
    /// A line that is not a JSON object with a `name` is skipped rather than
    /// failing the whole turn: an echo is a client's own text, and a malformed
    /// line must not turn a replayable conversation into a refusal.
    nonisolated static func nemoChonkEchoedToolCalls(
        _ text: String
    ) -> (calls: [NemoChonkToolCall], leading: String)? {
        let prefixes = [openAIToolCallEchoPrefix, anthropicToolCallEchoPrefix]
        var found: (prefix: String, range: Range<String.Index>)?
        for prefix in prefixes {
            var search = text.startIndex
            while let range = text.range(of: prefix, range: search..<text.endIndex) {
                // The prefix must start its own line (possibly indented): the
                // echo is a trailing block, and a mention inside a sentence is
                // not the envelope.
                let lineStart = text[text.startIndex..<range.lowerBound].lastIndex(of: "\n")
                    .map { text.index(after: $0) } ?? text.startIndex
                let indentation = text[lineStart..<range.lowerBound]
                let atLineStart = indentation.allSatisfy { $0.isWhitespace }
                if atLineStart { found = (prefix, range) }
                search = range.upperBound
            }
        }
        guard let found else { return nil }
        let leading = String(text[text.startIndex..<found.range.lowerBound])
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let body = text[found.range.upperBound...]
        var calls: [NemoChonkToolCall] = []
        for line in body.split(separator: "\n") {
            let candidate = line.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !candidate.isEmpty,
                  let data = candidate.data(using: .utf8),
                  let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let name = object["name"] as? String, !name.isEmpty else { continue }
            let arguments: String
            if let raw = object["arguments"] as? String {
                arguments = raw.isEmpty ? "{}" : raw
            } else if let value = object["arguments"],
                      value is [String: Any] || value is [Any] {
                // The template's own spelling (`", "` / `": "`, sorted keys),
                // not `JSONSerialization`'s compact one: an object echo has to
                // rebuild byte-identical to the `[TOOL_CALLS]...` the model
                // wrote, or the pinned prefix is lost at this turn.
                arguments = NemoChonkPrompt.pythonJSON(MCPJSONValue(any: value))
            } else {
                arguments = "{}"
            }
            calls.append(NemoChonkToolCall(name: name, argumentsJSON: arguments))
        }
        return calls.isEmpty ? nil : (calls, leading)
    }

    nonisolated public static let openAIToolCallEchoPrefix = "Function calls made:"
    nonisolated public static let anthropicToolCallEchoPrefix = "Tool calls made:"

    /// The reasoning suffix a family's assistant prefix carries when its
    /// reasoning block is open, and when it is empty (opened and immediately
    /// closed). Assembled from the canonical tags so the literals are never
    /// retyped (AGENTS.md).
    static let openReasoningSuffix = TurnTextSplitter.canonicalReasoningOpenTag + "\n"
    static let emptyReasoningSuffix =
        TurnTextSplitter.canonicalReasoningOpenTag + "\n\n" + TurnTextSplitter.canonicalReasoningCloseTag + "\n\n"

    /// The Inkling 2 effort line's value. Thinking OFF renders 0.0 (`none`)
    /// rather than the template's 0.9 default: a turn that asked for no
    /// reasoning must not be handed the checkpoint's default effort, which is
    /// the template's fallback only when the caller passes nothing at all.
    static func inkling2Effort(thinkingEnabled: Bool, thinkingEffort: ThinkingEffort?) -> Float {
        guard thinkingEnabled else { return 0 }
        switch thinkingEffort ?? .high {
        case .low: return Inkling2Effort.value(for: "low") ?? 0.2
        case .high: return Inkling2Effort.value(for: "high") ?? 0.9
        }
    }

    /// Renders a NemoChonk turn sequence, and says so when it cannot.
    ///
    /// `NemoChonkPrompt.render` refuses rather than papering over: an empty
    /// tool name is the one refusal. The prompt still has to exist for the turn
    /// to report anything, so a refusal is logged BY NAME and the caller's own
    /// text is used as the last resort.
    nonisolated static func nemoChonkRendered(
        turns: [NemoChonkTurn],
        effort: NemoChonkEffort,
        tools: [NemoChonkToolDeclaration],
        lastResort: String
    ) -> String {
        do {
            return try NemoChonkPrompt().render(turns: turns, effort: effort, tools: tools)
        } catch {
            DiagLog.error("prompt", "NemoChonk prompt render failed: \(String(describing: error))")
        }
        if let retried = try? NemoChonkPrompt().render(turns: turns, effort: effort, tools: []) {
            return retried
        }
        DiagLog.error(
            "prompt",
            "NemoChonk prompt render failed again without tools; using the caller's text"
        )
        return lastResort
    }

    /// Renders an Inkling 2 turn sequence, and says so when it cannot.
    ///
    /// `Inkling2Prompt.render` refuses rather than papering over: an effort
    /// value outside the template's range, a role it does not know, a picture
    /// on a turn that cannot carry one, a tool result naming no tool. The
    /// prompt still has to exist for the turn to report anything, so a refusal
    /// is logged BY NAME and re-attempted with the ONE term a caller can drop
    /// (the effort value, which is what the range check can reject). Only a
    /// failure that survives that reaches `lastResort`, which is the caller's
    /// own text.
    ///
    /// The two fallbacks this replaced were silent: `formatPrompt` returned the
    /// caller's raw text (no system message, no template) and
    /// `formatConversation` returned the empty string, which reached the engine
    /// as a prompt of no tokens and surfaced as a misleading "0 tokens" turn
    /// with nothing naming the render.
    nonisolated static func inklingRendered(
        turns: [Inkling2Turn],
        effort: Float,
        tools: [Inkling2ToolDeclaration],
        lastResort: String
    ) -> String {
        do {
            return try Inkling2Prompt().render(turns: turns, effort: effort, tools: tools)
        } catch {
            DiagLog.error("prompt", "Inkling 2 prompt render failed: \(String(describing: error))")
        }
        if let retried = try? Inkling2Prompt().render(turns: turns, effort: 0, tools: tools) {
            return retried
        }
        DiagLog.error(
            "prompt",
            "Inkling 2 prompt render failed again with effort 0; using the caller's text"
        )
        return lastResort
    }

    /// One user or tool turn's text as Inkling 2's typed content parts, with each
    /// picture placed where the caller marked it.
    ///
    /// The checkpoint gives a picture its own content block, so an image is a
    /// PART and never a marker spliced into the text. The API server's decoders
    /// keep a message's content order as a `U+FFFC` sentinel per picture, which
    /// is what decides where the block goes and is never itself emitted; a turn
    /// with pictures but no sentinel has them move in front, which is the order
    /// the in-app composer writes and the checkpoint's own prompts use.
    ///
    /// A count mismatch on a turn that HAS pictures renders NOTHING, which is
    /// fail-closed rather than reconciled: an empty turn leaves the prompt
    /// without the placeholders the attached pictures need, so the engine's own
    /// picture/placeholder check refuses the turn by name. Both entry points
    /// check this first; this is the backstop for a caller that assembled turns
    /// itself.
    ///
    /// A turn with NO pictures cannot have a sentinel to reconcile, so a
    /// literal `U+FFFC` in its text is DATA -- a file's contents, a page, a tool
    /// payload -- and is stripped rather than counted. Counting it read as a
    /// mismatch and rendered the turn empty, which is how a tool result
    /// containing the character silently disappeared; with no picture attached
    /// there is no placeholder for `expand` to disagree with, so nothing
    /// downstream refused the turn.
    nonisolated static func inklingContentParts(
        text: String,
        grids: [Inkling2ImageGrid]
    ) -> [Inkling2ContentPart] {
        guard !grids.isEmpty else {
            let plain = text.replacingOccurrences(
                of: ServerImageParts.imagePlaceholder, with: ""
            )
            // Kept even when empty: the checkpoint's template writes an empty
            // typed block for an empty user or tool message
            // (`<|message_user|><|content_text|><|end_message|>`), and dropping
            // the turn instead renders a prompt the model never saw -- a prefix
            // break for every recorded turn after it.
            return [.text(plain)]
        }
        let chunks = text.components(separatedBy: ServerImageParts.imagePlaceholder)
        let sentinels = chunks.count - 1
        guard sentinels == 0 || sentinels == grids.count else { return [] }
        guard sentinels > 0 else {
            // No sentinel: the pictures go in front, the order the in-app composer
            // writes and the order the checkpoint's own prompts use.
            var parts = grids.map { Inkling2ContentPart.image($0) }
            if !text.isEmpty { parts.append(.text(text)) }
            return parts
        }
        var parts: [Inkling2ContentPart] = []
        for (offset, chunk) in chunks.enumerated() {
            if offset > 0 { parts.append(.image(grids[offset - 1])) }
            if !chunk.isEmpty { parts.append(.text(chunk)) }
        }
        return parts
    }

    /// Whether a *historical* assistant turn is rendered with its reasoning block
    /// open.
    ///
    /// A turn whose own text carries reasoning was generated inside an open
    /// block, so it is re-opened here even when thinking has since been turned
    /// off: rendering it after an already-closed empty block would put its
    /// reasoning outside the block it belongs to and re-render the turn
    /// differently from the prompt the pin recorded. Every other turn follows
    /// this turn's setting, which is the only signal available for a turn that
    /// was generated without reasoning at all.
    private static func opensReasoningForHistory(
        thinkingEnabled: Bool,
        modelSupportsThinking: Bool,
        text: String
    ) -> Bool {
        guard modelSupportsThinking else { return false }
        return thinkingEnabled || TurnTextSplitter.containsReasoningClose(text)
    }

    /// Renders a *completed* historical assistant turn's body. When the family's
    /// assistant prefix opened a reasoning block (thinking enabled) a client's
    /// echo (the visible answer, not the reasoning) must not be presented as
    /// an unfinished thought, so the reasoning close marker is inserted ahead of
    /// it. A recorded raw generation (server-spliced, reasoning included)
    /// already carries the marker and is left untouched, keeping the pinned
    /// prompt+generation prefix intact.
    private static func completedAssistantBody(prefixOpensReasoning: Bool, text: String) -> String {
        guard prefixOpensReasoning else { return text }
        let close = TurnTextSplitter.canonicalReasoningCloseTag
        guard !text.contains(close) else { return text }
        return close + text
    }

    /// The Gemma counterpart of `completedAssistantBody`. Gemma's assistant
    /// prefix leaves the reasoning channel open (`<|turn>model\n`) and the model
    /// opens the channel itself, so the channel is the body's business: reasoning
    /// a client echoed back arrives in the flattened canonical form (`reasoning`
    /// + canonical close + answer) and is converted to the native markers here,
    /// whether or not this turn still has thinking enabled — the turn's own text
    /// is what says it was generated with reasoning. A turn without reasoning
    /// gets an explicitly closed, empty channel, and a body already carrying the
    /// native markers (a server-spliced raw generation) is left untouched.
    private static func completedGemmaBody(text: String) -> String {
        guard !text.contains(gemmaReasoningClose) else { return text }
        if let close = text.range(of: TurnTextSplitter.canonicalReasoningCloseTag) {
            return gemmaReasoningOpen
                + text[text.startIndex..<close.lowerBound]
                + gemmaReasoningClose
                + text[close.upperBound...]
        }
        return gemmaReasoningOpen + gemmaReasoningClose + text
    }

    /// One role-tagged turn of a conversation, before family templating.
    nonisolated public struct ConversationTurn: Sendable, Equatable {
        public enum Role: Sendable, Equatable {
            case user
            case assistant
        }

        /// What a turn is, beyond the role it is tagged with. DeepSeek V4.1 and
        /// Inkling 2 distinguish: neither checkpoint has a tool role, so a result
        /// is a bare `tool▁output` pair (DeepSeek) or a `<|message_tool|>NAME`
        /// block (Inkling) after the call turn rather than a turn of its own.
        /// Every other family keeps rendering `role` + `text` exactly as before,
        /// which is why a tool result still carries `role == .user`.
        public enum Kind: Sendable, Equatable {
            case text
            /// A tool result, named by the tool that produced it. `text` is the
            /// payload the model reads.
            case toolResult(name: String)
        }

        public var role: Role
        public var text: String
        public var kind: Kind
        /// The pictures this turn carries, in content order.
        ///
        /// Only Inkling 2 renders these: its template gives a picture its own
        /// typed content block, so the grid is a PART of the turn rather than a
        /// marker spliced into `text` (which is how DeepSeek V4.1, the only
        /// other family with a tower, carries one). A family that does not read
        /// pictures ignores this and keeps rendering `text` alone.
        public var imageGrids: [Inkling2ImageGrid]
        /// Pictures a TOOL RESULT carries, in content order, for the family that
        /// carries them as a placeholder token in the text (DeepSeek V4.1). The
        /// renderer writes one placeholder per image before the payload.
        ///
        /// Inkling 2 does not read this: its pictures are `imageGrids`, which
        /// the template renders as typed content blocks.
        public var imageCount: Int
        /// True when `text` is an assistant turn's RAW generation, to be
        /// replayed byte-for-byte (the family's renderer appends its own turn
        /// closer) instead of being re-split and re-rendered from display
        /// parts. Mistral 5 Nano uses this so a rebuilt history reproduces
        /// the recorded prompt+generation and the prefix pin extends.
        public var verbatimAssistantRendering: Bool

        public init(
            role: Role,
            text: String,
            kind: Kind = .text,
            imageGrids: [Inkling2ImageGrid] = [],
            imageCount: Int = 0,
            verbatimAssistantRendering: Bool = false
        ) {
            self.role = role
            self.text = text
            self.kind = kind
            self.imageGrids = imageGrids
            self.imageCount = imageCount
            self.verbatimAssistantRendering = verbatimAssistantRendering
        }
    }

    /// Renders a multi-turn conversation with the model family's native
    /// role boundaries, mirroring `formatPrompt`'s per-family templates.
    /// Each assistant turn opens with the same assistant prefix the
    /// single-turn template emits (role marker plus the family's thinking
    /// markers): those tokens belong to the *prompt*, so the next turn must
    /// reproduce them to stay prefix-compatible with the previous turn's
    /// pinned prompt+generation.
    ///
    /// History used to be flattened into a single user block carrying
    /// synthetic "User:"/"Assistant:" labels, which re-tokenized the whole
    /// conversation every turn: turn N+1's prompt could no longer extend
    /// turn N's pin, so multi-turn requests fully re-prefilled — and hybrid
    /// (GDN) models, whose recurrent state only matches at the exact pinned
    /// token boundary, could not reuse it at all.
    public static func formatConversation(
        turns: [ConversationTurn],
        cleanSystem: String,
        thinkingEnabled: Bool,
        modelSupportsThinking: Bool,
        modelConfig: ModelConfig?,
        thinkingEffort: ThinkingEffort? = nil,
        promptDialect: DeepSeekV41PromptDialect = DeepSeekV41PromptDialect(),
        inklingTools: [Inkling2ToolDeclaration] = [],
        nemoChonkTools: [NemoChonkToolDeclaration] = [],
        nemoChonkEffortLevel: NemoChonkEffort? = nil
    ) -> String {
        guard !turns.isEmpty else { return "" }

        if modelConfig?.isNemoChonkModel == true {
            // Mistral 5 Nano: the v15 template. A completed assistant turn is
            // rendered from its own content: `[THINK]...[/THINK]` for its
            // reasoning, then its text, then any `[TOOL_CALLS]` blocks, then
            // `</s>`. A tool result is `[TOOL_RESULTS]...[/TOOL_RESULTS]`.
            var rendered: [NemoChonkTurn] = []
            if !cleanSystem.isEmpty { rendered.append(.system(cleanSystem)) }
            for turn in turns {
                if case .toolResult(let name) = turn.kind {
                    // The payload crosses the same sanitizer the live loop
                    // applies, so a rebuild is byte-identical to the prompt the
                    // pin recorded. A result that carries pictures passes the
                    // COUNT rather than pre-rendered placeholders: the renderer
                    // writes them after escaping the payload, so the live
                    // continuation's structural `[IMG]` markers survive.
                    rendered.append(.toolResult(
                        AgentHarness.sanitizeToolPayload(turn.text, toolName: name),
                        imageCount: turn.imageCount
                    ))
                    continue
                }
                guard turn.role == .assistant else {
                    rendered.append(.user(turn.text))
                    continue
                }
                if turn.verbatimAssistantRendering {
                    // The exact bytes the model generated, replayed as-is: the
                    // renderer adds the turn closer. Splitting and re-rendering
                    // from display parts would trim a leading newline and drop
                    // an empty `[THINK][/THINK]`, breaking the pin.
                    rendered.append(.assistantRaw(turn.text))
                    continue
                }
                let text = turn.text
                if let echoed = Self.nemoChonkEchoedToolCalls(text) {
                    // A client's ECHO of an earlier tool-call turn: both
                    // adapters fold a client's `tool_calls` back in as
                    // `Function calls made:\n{...}` / `Tool calls made:\n{...}`
                    // (one JSON object per line, `name` + `arguments`). This
                    // family's own rendering is
                    // `[TOOL_CALLS]name[ARGS]{json}`; without this branch the
                    // echo rendered as literal text, so from the third tool
                    // step onward (or any turn after a tool round) the prompt
                    // diverged at that turn, the pin was lost from there, and
                    // non-v15 syntax was fed to the model. `substitutingRecordedTurn`
                    // only replaces the LAST assistant turn, so the earlier
                    // ones have to be recognised here.
                    //
                    // Checked BEFORE `NemoChonkReply.split`: an echoed
                    // `arguments` JSON can spell `[TOOL_CALLS]` inside a
                    // string, and the splitter would recognize the text and
                    // turn that nested marker into a live call. Reasoning and
                    // content the adapter folded ahead of the echo are split
                    // the same way the non-echo branches below split them.
                    var reasoning: String?
                    var content: String?
                    if !echoed.leading.isEmpty {
                        if TurnTextSplitter.containsReasoningClose(echoed.leading) {
                            let split = TurnTextSplitter.splitThinkingAndResponse(
                                raw: echoed.leading, promptRequestsThinking: true
                            )
                            reasoning = split.think.isEmpty ? nil : split.think
                            content = split.resp.isEmpty ? nil : split.resp
                        } else {
                            content = echoed.leading
                        }
                    }
                    rendered.append(.assistant(
                        reasoning: reasoning, content: content, calls: echoed.calls
                    ))
                } else {
                    let parts = NemoChonkReply.split(text)
                    if parts.recognized {
                        // Already a rendering of this family's assistant turn.
                        var calls: [NemoChonkToolCall] = []
                        for block in NemoChonkReply.canonicalCalls(in: parts.content) {
                            calls.append(block)
                        }
                        let content = NemoChonkReply.removingCanonicalBlocks(parts.content)
                        rendered.append(.assistant(
                            reasoning: parts.reasoning.isEmpty ? nil : parts.reasoning,
                            content: content.isEmpty ? nil : content,
                            calls: calls
                        ))
                    } else if TurnTextSplitter.containsReasoningClose(text) {
                        // A client's ECHO of the turn: both adapters fold echoed
                        // reasoning back in as `reasoning + close tag + "\n\n" +
                        // answer` (and the inline-reasoning mode emits the same
                        // shape). This family writes `[THINK]...[/THINK]`, so
                        // without this branch the echo renders as plain content:
                        // the prompt diverges at the FIRST assistant turn, and
                        // because `ServerTurnMemory` keeps only the LATEST record,
                        // a three-turn conversation loses its prefix there and
                        // `cached_tokens` is nil on turn three. Splitting the echo
                        // back into its parts makes the renderer reproduce the
                        // pinned bytes.
                        let split = TurnTextSplitter.splitThinkingAndResponse(
                            raw: text, promptRequestsThinking: true
                        )
                        rendered.append(.assistant(
                            reasoning: split.think.isEmpty ? nil : split.think,
                            content: split.resp.isEmpty ? nil : split.resp
                        ))
                    } else {
                        rendered.append(.assistant(reasoning: nil, content: text))
                    }
                }
            }
            return Self.nemoChonkRendered(
                turns: rendered,
                effort: NemoChonkEffort.from(
                    thinkingEnabled: thinkingEnabled, effort: thinkingEffort,
                    level: nemoChonkEffortLevel
                ),
                tools: nemoChonkTools,
                lastResort: ([cleanSystem] + turns.map(\.text))
                    .filter { !$0.isEmpty }
                    .joined(separator: "\n\n")
            )
        }

        if modelConfig?.isInkling2Model == true {
            // The checkpoint's template renders roles and typed blocks and has
            // no assistant prefix, so the last turn is whatever the caller put
            // there -- a completed assistant turn replays with its
            // end-sampling marker, and generation starts right after it.
            let splitter = TurnTextSplitter.self
            var rendered: [Inkling2Turn] = []
            if !cleanSystem.isEmpty { rendered.append(.system(cleanSystem)) }
            for turn in turns {
                switch turn.kind {
                case .toolResult(let name):
                    // The payload crosses the same sanitizer the live loop's
                    // `renderToolResultForModel` applies, in the same order and
                    // for the same reason the DeepSeek branch below does: this
                    // family's control syntax is LIVE syntax, and a payload
                    // carrying `<|end_message|>` would close the tool block it
                    // landed in and let the rest of a web page speak as the
                    // model. It also keeps a rebuild byte-identical to the
                    // prompt the pin recorded, which is what a follow-up needs
                    // to extend the prefix instead of re-prefilling.
                    //
                    // PASS: the local-file narrow pass or the broad one,
                    // decided by the tool's own name, exactly as the live path
                    // decides it.
                    rendered.append(.tool(
                        name: name,
                        content: inklingContentParts(
                            text: AgentHarness.sanitizeToolPayload(turn.text, toolName: name),
                            grids: turn.imageGrids
                        )
                    ))
                case .text:
                    guard turn.role == .assistant else {
                        rendered.append(.user(
                            inklingContentParts(text: turn.text, grids: turn.imageGrids)
                        ))
                        continue
                    }
                    let text = turn.text
                    let reasoning: String?
                    // Optional because a turn that wrote NO text block (the
                    // model ended without saying anything) renders as the
                    // end-sampling marker alone, and re-rendering it with `""`
                    // would put an empty `content_text` block in the prompt that
                    // the pinned sequence does not hold.
                    let content: String?
                    var calls: [Inkling2ToolCall] = []
                    if let parts = Inkling2Prompt().splitRenderedAssistantTurn(text) {
                        // Already a rendering of this family's assistant turn: the
                        // server spliced in the raw generation, markers and all.
                        // Reducing it to its parts is what makes the renderer
                        // reproduce the pinned sequence instead of wrapping it a
                        // second time, which is the difference between reusing a
                        // follow-up's answer and re-prefilling it. A call turn
                        // comes back as calls for the same reason: re-wrapping it
                        // as text would lose the prefix on every tool round trip.
                        reasoning = parts.reasoning
                        content = parts.content
                        calls = parts.calls
                    } else if splitter.containsReasoningClose(text) {
                        let split = splitter.splitThinkingAndResponse(raw: text, promptRequestsThinking: true)
                        reasoning = split.think.isEmpty ? nil : split.think
                        content = split.resp
                    } else {
                        reasoning = nil
                        content = text
                    }
                    rendered.append(.assistant(reasoning: reasoning, content: content, calls: calls))
                }
            }
            // The fallback keeps the WHOLE conversation, not just its last
            // turn: `render` refusing is an error path, and answering it with
            // one message would silently drop the system prompt, the tool
            // declarations and every earlier turn, so the model would reply to
            // a conversation that never happened. A plain concatenation is not
            // the template's shape, but it is the request's content.
            return inklingRendered(
                turns: rendered,
                effort: inkling2Effort(
                    thinkingEnabled: thinkingEnabled, thinkingEffort: thinkingEffort
                ),
                tools: inklingTools,
                lastResort: ([cleanSystem] + turns.map(\.text))
                    .filter { !$0.isEmpty }
                    .joined(separator: "\n\n")
            )
        }

        if modelConfig?.isDeepSeekV41Model == true {
            // A completed assistant turn is rendered from its own content: the
            // reasoning splitter already marks where its channel closed, so the
            // dialect re-opens the channel only for a turn that carried
            // reasoning, and always for the turn being generated now.
            let rendered = turns.map { turn -> DeepSeekV41PromptDialect.Turn in
                if case .toolResult(let toolName) = turn.kind {
                    // The result's payload, in the family's output pair, after the
                    // call turn's closer. No role marker: the checkpoint has no
                    // tool role, and the pair is what the loop appends live.
                    //
                    // The payload crosses the same sanitizer the live loop's
                    // `AgentHarness.renderToolResultForModel` applies, in the
                    // same order, and that is a load-bearing contract rather
                    // than tidiness: the live continuation is what the pinned
                    // prompt was recorded from, so a rebuild that neutralizes a
                    // marker differently (the dialect escapes it with a BOM,
                    // the sanitizer rewrites it to `[User]`) ends in a
                    // different byte string and the follow-up turn loses the
                    // whole prefix. `testTheLiveContinuationSuffixMatchesTheHistoryRender`
                    // is the gate.
                    //
                    // WHICH pass is part of that contract, not a detail: the
                    // live loop gives a local-file tool the narrow pass and
                    // every other tool the broad one, so a rebuild that always
                    // chose broad rewrote a `file_read` payload the prompt had
                    // recorded verbatim -- the same lost prefix, plus a file
                    // the model saw with different bytes than the one on disk.
                    return .init(
                        isUser: false,
                        text: AgentHarness.sanitizeToolPayload(
                            turn.text, toolName: toolName
                        ),
                        isToolOutput: true,
                        imageCount: turn.imageCount
                    )
                }
                guard turn.role == .assistant else {
                    return .init(isUser: true, text: turn.text)
                }
                let split = promptDialect.splitReasoning(turn.text)
                return .init(isUser: false, text: split.resp, reasoning: split.think)
            }
            return promptDialect.render(
                turns: rendered,
                cleanSystem: cleanSystem,
                thinkingEnabled: thinkingEnabled,
                effort: thinkingEffort
            )
        }

        if modelConfig?.isLingModel == true {
            let lingThinking = thinkingEnabled ? "detailed thinking on" : "detailed thinking off"
            let sysPart = cleanSystem.isEmpty ? lingThinking : "\(cleanSystem)\n\(lingThinking)"
            // The Ling assistant prefix with its reasoning block open, and with
            // it empty (a completed turn that carried no reasoning).
            let openPrefix = Self.lingRoleOpen + "ASSISTANT" + Self.lingRoleClose + "\n" + TurnTextSplitter.canonicalReasoningOpenTag
            let emptyPrefix = openPrefix + TurnTextSplitter.canonicalReasoningCloseTag
            var p = Self.lingRoleOpen + "SYSTEM" + Self.lingRoleClose + sysPart + Self.lingRoleEnd
            for turn in turns {
                if turn.role == .user {
                    p += Self.lingRoleOpen + "HUMAN" + Self.lingRoleClose + turn.text + Self.lingRoleEnd
                } else {
                    let opens = thinkingEnabled || TurnTextSplitter.containsReasoningClose(turn.text)
                    p += (opens ? openPrefix : emptyPrefix)
                        + Self.completedAssistantBody(prefixOpensReasoning: opens, text: turn.text)
                        + Self.lingRoleEnd
                }
            }
            p += (thinkingEnabled ? openPrefix : emptyPrefix)
            return p
        }

        if modelConfig?.isSparkModel == true {
            let sysLine = Self.sparkSystemBody(
                cleanSystem: cleanSystem,
                thinkingEnabled: thinkingEnabled,
                thinkingEffort: thinkingEffort
            )
            let openPrefix = Self.sparkStartOfSentence + Self.sparkBotMarker + TurnTextSplitter.canonicalReasoningOpenTag
            let emptyPrefix = openPrefix + TurnTextSplitter.canonicalReasoningCloseTag
            var p = Self.sparkStartOfSentence + Self.sparkSystemMarker + "\n" + sysLine + Self.sparkEndOfSentence
            for turn in turns {
                if turn.role == .user {
                    p += Self.sparkStartOfSentence + Self.sparkUserMarker + turn.text + Self.sparkEndOfSentence
                } else {
                    let opens = thinkingEnabled || TurnTextSplitter.containsReasoningClose(turn.text)
                    p += (opens ? openPrefix : emptyPrefix)
                        + Self.completedAssistantBody(prefixOpensReasoning: opens, text: turn.text)
                        + Self.sparkEndOfSentence
                }
            }
            p += (thinkingEnabled ? openPrefix : emptyPrefix)
            return p
        }

        if modelConfig?.isGemma4Model == true {
            let trailingPrefix = "<|turn>model\n" + (thinkingEnabled ? "" : Self.gemmaReasoningOpen + Self.gemmaReasoningClose)
            var p = "<bos>"
            if thinkingEnabled {
                p += "<|turn>system\n<|think|>\n" + cleanSystem + "<turn|>\n"
            } else if !cleanSystem.isEmpty {
                p += "<|turn>system\n" + cleanSystem + "<turn|>\n"
            }
            for turn in turns {
                if turn.role == .user {
                    p += "<|turn>user\n" + turn.text + "<turn|>\n"
                } else {
                    // The model opens its own reasoning channel, so the body owns
                    // it: an echoed reasoning is converted to the native markers
                    // even when thinking has since been turned off, and a turn
                    // without reasoning gets an explicitly empty channel.
                    p += "<|turn>model\n" + Self.completedGemmaBody(text: turn.text) + "<turn|>\n"
                }
            }
            p += trailingPrefix
            return p
        }

        // The default dialect. A completed turn is rendered from its own text
        // whenever that text carries reasoning, because the turn's content is
        // what says its block was open: thinking that has since been disabled
        // must not push earlier reasoning out of the block it belongs to, which
        // would also re-render that turn differently from the prompt the pin
        // recorded.
        let emptySuffix = modelSupportsThinking ? Self.emptyReasoningSuffix : ""
        let emptyPrefix = "<|im_start|>assistant\n" + emptySuffix
        let openPrefix = "<|im_start|>assistant\n" + Self.openReasoningSuffix
        let assistantPrefix = thinkingEnabled ? openPrefix : emptyPrefix
        // Nanbeige 4.3 keeps a tool result in a USER turn wrapped in
        // `<tool_response>` (its template has no tool role at all); every other
        // ChatML family renders the payload as the turn's own text.
        //
        // The rest of this family's template needs no branch: its `<|im_start|>`
        // framing, its `Thinking` channel and its already-closed empty block are
        // byte-identical to the defaults above, and `preserve_thinking` is
        // deliberately left ON (always replay) so a recorded turn re-renders the
        // way it was generated.
        let wrapsToolResults = modelConfig?.isNanbeige43Model == true
        var p = ""
        if !cleanSystem.isEmpty {
            p += "<|im_start|>system\n" + cleanSystem + "<|im_end|>\n"
        }
        for turn in turns {
            if turn.role == .user {
                if wrapsToolResults, case .toolResult = turn.kind {
                    p += "<|im_start|>user\n" + Self.nanbeigeToolResponse(text: turn.text) + "<|im_end|>\n"
                } else {
                    p += "<|im_start|>user\n" + turn.text + "<|im_end|>\n"
                }
            } else {
                let opens = Self.opensReasoningForHistory(
                    thinkingEnabled: thinkingEnabled,
                    modelSupportsThinking: modelSupportsThinking,
                    text: turn.text
                )
                p += (opens ? openPrefix : emptyPrefix)
                    + Self.completedAssistantBody(prefixOpensReasoning: opens, text: turn.text)
                    + "<|im_end|>\n"
            }
        }
        p += assistantPrefix
        return p
    }

    /// A prompt that already carries the dialect's own role marker only arrives
    /// from the agent harness (which renders tool continuations itself), so it is
    /// passed through verbatim. Mirrors the `<role>` / `<|Bot|>` / `<|turn>`
    /// passthrough probes the other families use.
    ///
    /// The markers are the RESOLVED dialect's, not the family default: a checkpoint
    /// whose template renames them would otherwise be probed for one spelling and
    /// rendered in another, and every harness prompt would be wrapped twice.
    ///
    /// The probe requires the prompt to *begin* with a role/sentence marker. It
    /// used to pass any prompt that merely contained one, so a user message
    /// quoting `<|User|>` was treated as harness-authored and injected verbatim
    /// as a turn boundary.
    static func isAlreadyDeepSeekTemplated(
        _ prompt: String,
        markers: DeepSeekV41PromptMarkers = .familyDefault
    ) -> Bool {
        let m = markers
        let trimmed = prompt.drop { $0.isWhitespace }
        return [m.beginOfSentence, m.system, m.user, m.assistant]
            .filter { !$0.isEmpty }
            .contains { trimmed.hasPrefix($0) }
    }

    /// Whether a prompt is already a rendering of Mistral 5 Nano's v15
    /// template.
    ///
    /// Every `NemoChonkPrompt.render` begins with `<s>` (`beginOfText`), so this
    /// is a PREFIX test on that marker -- the same shape
    /// `isAlreadyInklingTemplated` and `isAlreadyDeepSeekTemplated` were
    /// hardened to. It used to be `prompt.contains("[INST]")`, which made any
    /// user text that QUOTES a turn marker (a pasted transcript, a question
    /// about the template, or the marker-injection case `PromptMarkers` exists
    /// for) look like a rendered prompt and get injected verbatim -- dropping
    /// `<s>`, `[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]` and `[MODEL_SETTINGS]`.
    ///
    /// `<s>` alone is not evidence either: it is also the HTML strikethrough
    /// tag, so a plain user prompt that starts with `<s>` used to bypass
    /// `NemoChonkPrompt.render` the same way. Every rendering writes one of
    /// three blocks immediately after the BOS -- `[SYSTEM_PROMPT]` when there
    /// is a system turn, else `[AVAILABLE_TOOLS]` when there are tools, else
    /// `[MODEL_SETTINGS]` -- so the probe requires one of those as a PREFIX of
    /// the remainder, and the block must be COMPLETE (its closing marker
    /// present). A `contains` here is not enough: a user prompt that starts
    /// with `<s>` and later QUOTES `[INST]` (a pasted transcript) would still
    /// be taken for a rendered prompt, and a message that merely starts with
    /// the opening marker text (`<s>[MODEL_SETTINGS]`) must still be escaped
    /// and framed rather than pass through verbatim.
    static func isAlreadyNemoChonkTemplated(
        _ prompt: String,
        markers: NemoChonkPromptMarkers = .familyDefault
    ) -> Bool {
        let trimmed = prompt.drop { $0.isWhitespace }
        guard trimmed.hasPrefix(markers.beginOfText) else { return false }
        let rest = trimmed.dropFirst(markers.beginOfText.count)
        for (open, close) in [
            (markers.beginSystem, markers.endSystem),
            (markers.beginTools, markers.endTools),
            (markers.beginModelSettings, markers.endModelSettings),
        ] where !open.isEmpty && !close.isEmpty {
            guard rest.hasPrefix(open) else { continue }
            let body = rest.dropFirst(open.count)
            return body.range(of: close) != nil
        }
        return false
    }

    /// Whether a prompt is already a rendering of this family's template.
    ///
    /// Every rendering begins with a ROLE marker: the tool declarations and the
    /// effort line are their own system messages, so a prompt with no system turn
    /// still opens `<|message_system|>`, and one carrying nothing but a user turn
    /// opens `<|message_user|>`. So this is a PREFIX test over those markers, the
    /// same shape `isAlreadyDeepSeekTemplated` above was hardened to.
    ///
    /// It used to be `contains(user marker)`, which made any user text that
    /// QUOTES a role marker (a pasted transcript, a question about the template)
    /// look like a rendered prompt and get injected verbatim, dropping the system
    /// prompt, the effort line and every `tool_declare` message. Reachable from
    /// `/v1/chat/completions` and from the in-app send path, because both route a
    /// plain turn through `formatPrompt`.
    static func isAlreadyInklingTemplated(
        _ prompt: String,
        markers: Inkling2PromptMarkers = .familyDefault
    ) -> Bool {
        let m = markers
        let trimmed = prompt.drop { $0.isWhitespace }
        // No begin-of-text here: this renderer never writes one (the checkpoint's
        // post-processor adds no BOS either), so a probe for it would pass a
        // plain user prompt that merely STARTS with the marker through verbatim
        // -- dropping the system prompt, the effort line and every declaration.
        // The role markers are what every rendering opens with.
        return [m.system, m.user]
            .filter { !$0.isEmpty }
            .contains { trimmed.hasPrefix($0) }
    }

    /// The tag that closes an assistant turn for this family, or nil when the
    /// family's assistant turns carry no explicit closer. The server drops a
    /// trailing closer from a recorded raw generation before splicing it into
    /// history, so the renderer does not close the turn twice.
    public static func assistantTurnCloseTag(
        modelConfig: ModelConfig?,
        promptDialect: DeepSeekV41PromptDialect = DeepSeekV41PromptDialect()
    ) -> String? {
        // Inkling 2 closes a generated turn with its own end-sampling marker, not
        // `<|im_end|>`. It is asked BEFORE the Ling branch even though
        // `isLingModel` now answers false for this family: that predicate is a
        // substring match on "ling", so the two names collide by construction and
        // a branch ordered after it is only reachable while the exclusion holds.
        // The splice drops the closer so the renderer can put it back, and a
        // family whose closer is misspelled leaves the marker in the text.
        if modelConfig?.isInkling2Model == true {
            return Inkling2PromptMarkers.familyDefault.contentModelEndSampling
        }
        // Mistral 5 Nano's v15 template closes a completed assistant turn with
        // `</s>` (EOS id 2), with no space before it. `[im_end]` is not one of
        // this checkpoint's added tokens at all.
        if modelConfig?.isNemoChonkModel == true {
            return NemoChonkPromptMarkers.familyDefault.endOfText
        }
        if modelConfig?.isDeepSeekV41Model == true { return promptDialect.markers.endOfSentence }
        if modelConfig?.isLingModel == true { return lingRoleEnd }
        if modelConfig?.isSparkModel == true { return nil }
        if modelConfig?.isGemma4Model == true { return "<turn|>" }
        return "<|im_end|>"
    }

    /// The terminator a continuation turn must APPEND to seal the assistant's own
    /// turn with. `assistantTurnCloseTag` answers nil for Spark because its caller
    /// is deciding what to STRIP from a recorded generation that the template
    /// already closed; a caller that has to write the closer back needs a value, so
    /// this spelling fills that one hole and defers every other family to that
    /// table. Keeping both here is the point: the chat UI hand-rolled this chain at
    /// six call sites, and by the time the second family needed an arm only one of
    /// the six had learned about it, so five continuation paths sealed an Inkling 2
    /// turn with `<|im_end|>`, an id the checkpoint does not carry at all, and
    /// spliced its pieces into the pinned token prefix.
    public static func assistantTurnTerminator(
        modelConfig: ModelConfig?,
        promptDialect: DeepSeekV41PromptDialect = DeepSeekV41PromptDialect()
    ) -> String {
        // Spark's end-of-sentence marker is the same spelling DeepSeek V4.1 uses,
        // which is why the arm that used to sit inline looked like a copy-paste
        // error and is not one.
        if modelConfig?.isSparkModel == true { return sparkEndOfSentence }
        return assistantTurnCloseTag(modelConfig: modelConfig, promptDialect: promptDialect) ?? ""
    }

    /// The terminator a continuation turn writes back, plus the message block's
    /// own closer when the cut left one open.
    ///
    /// A frozen Inkling 2 tool call ends INSIDE its message block: the
    /// generation is `<|message_model|>name<|content_invoke_tool_json|>{"name":…`
    /// with no `<|end_message|>` written yet. Sealing that with the end-sampling
    /// marker alone produces a shape the template never writes, and
    /// `splitRenderedAssistantTurn` refuses it -- so the history rebuild
    /// re-wraps the family's control markers as content and the prefix is lost.
    /// The closer is added only when the block is really open (the last role
    /// marker comes after the last end marker), so a completed turn is sealed
    /// exactly as before.
    public static func assistantTurnSeal(
        forRawDecodedTurn decoded: String,
        modelConfig: ModelConfig?,
        promptDialect: DeepSeekV41PromptDialect = DeepSeekV41PromptDialect()
    ) -> String {
        let terminator = assistantTurnTerminator(
            modelConfig: modelConfig, promptDialect: promptDialect
        )
        guard modelConfig?.isInkling2Model == true else {
            return terminator
        }
        let markers = Inkling2PromptMarkers.familyDefault
        guard let lastOpen = decoded.range(of: markers.model, options: .backwards)?.upperBound
        else { return terminator }
        // Where the last block ends is `Inkling2MarkerScan`'s question, and this
        // was the FIFTH copy of the closer scan -- a backwards search for the
        // last one. That search reads a marker inside a FROZEN CALL's argument as
        // the block's end: a `file_write` whose content quotes
        // `<|end_message|>` has its quoted marker after the block's own opener, so
        // the open block read as sealed, the turn was closed with the end-sampling
        // marker alone, and `splitRenderedAssistantTurn` refuses that shape -- the
        // pinned prefix is lost, silently. A payload ends where its JSON object
        // ends, which is the one rule every other reader here already uses.
        switch Inkling2MarkerScan.blockEnd(
            in: decoded, from: lastOpen, payload: true, markers: markers
        ) {
        case .closer:
            // A turn whose closer really does come last keeps its own bytes.
            return terminator
        case .payloadOpen, .payloadAbandoned, .unwritten:
            // The frozen tool call's shape: the JSON may have closed without its
            // closer, or still be arriving. Either way the block is OPEN, and the
            // end-sampling marker alone writes a turn with an open message block
            // -- the shape the template never produces.
            return markers.endMessage + terminator
        }
    }

    /// Where a harness-authored instruction lands relative to the turn before it.
    public enum HarnessInstructionPosition: Sendable {
        /// After a SEALED assistant turn, with no assistant prefix: the family's
        /// next message is the model's own to open. A synthesis directive is this
        /// one -- it asks for prose, not for a resumed turn.
        case afterSealedTurn
        /// Also after a sealed turn, but the instruction asks the model to
        /// CONTINUE the turn that just ended (re-emit a cut-off call, or take an
        /// action), so the ChatML families get `<|im_start|>assistant` written
        /// for them.
        case insideAssistantTurn
    }

    /// A harness-authored instruction appended to a sealed turn, in the family's
    /// OWN frame: the three synthesis directives, the truncated-call nudge and
    /// the action-continuation nudge all append this.
    ///
    /// It exists because those five sites hand-wrote ChatML. For every family
    /// that is not Inkling 2, ChatML is what its template speaks, so this is the
    /// same bytes under one name. For Inkling 2 it is neither: its markers are
    /// `<|message_system|>` and `<|content_text|>`, and `<|im_start|>` is not one
    /// of the checkpoint's added tokens at all -- so a family-agnostic frame was
    /// splicing foreign text into a PINNED prompt prefix, and the `\n\n` the
    /// other families want is whitespace this template never writes.
    ///
    /// The suffix carries its own SEPARATOR, because "how a family glues a
    /// message onto the previous one" is exactly the family knowledge this
    /// function owns: two newlines before a `<system>` frame, one before a
    /// ChatML role marker, and NONE at all between this template's messages.
    public nonisolated static func harnessInstructionSuffix(
        _ text: String,
        modelConfig: ModelConfig?,
        in position: HarnessInstructionPosition,
        thinkingEnabled: Bool = false
    ) -> String {
        if modelConfig?.isInkling2Model == true {
            // The checkpoint's template gives every message its own role marker
            // and closes it with `<|end_message|>`, writes no whitespace between
            // messages, and has NO assistant prefix: generation starts after the
            // last message's end marker, so this system turn IS the whole suffix.
            let markers = Inkling2PromptMarkers.familyDefault
            return markers.system + markers.contentText + text + markers.endMessage
        }
        if modelConfig?.isNemoChonkModel == true {
            // The v15 template has one turn frame -- `[INST]...[/INST]` -- and
            // NO assistant prefix: generation starts after the last `[/INST]`.
            // Both positions therefore write the same user turn, with no
            // separator: the template writes no whitespace between messages.
            let markers = NemoChonkPromptMarkers.familyDefault
            return markers.beginInst + text + markers.endInst
        }
        if modelConfig?.isGemma4Model == true {
            // Gemma 4's template has no `<system>` tag: every message is its
            // own `<|turn>ROLE\n...<turn|>\n` block. Writing ChatML's
            // `\n\n<system>...</system>` left a raw pseudo-tag between Gemma
            // turns, and a following `.toolResponse` suffix then read the old
            // model turn as still open and put the tool response inside it.
            let systemTurn = "\n<|turn>system\n" + text + "<turn|>\n"
            switch position {
            case .afterSealedTurn:
                return systemTurn
            case .insideAssistantTurn:
                return systemTurn + "<|turn>model\n"
                    + (thinkingEnabled ? "" : gemmaReasoningOpen + gemmaReasoningClose)
            }
        }
        switch position {
        case .afterSealedTurn:
            return "\n\n<system>\n" + text + "\n</system>"
        case .insideAssistantTurn:
            return "\n<|im_start|>system\n" + text + "\n<|im_end|>\n<|im_start|>assistant\n"
                // Built, never typed: this repository's own tooling strips tag-like
                // text, and a reasoning opener typed literally has already arrived as
                // the word "thinking". This is the same constant the send path uses for
                // the turn's reasoning suffix, so the two cannot differ.
                + (thinkingEnabled ? TurnTextSplitter.canonicalReasoningOpenTag + "\n" : "")
        }
    }
}
