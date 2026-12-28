//
//  PromptMarkers.swift
//  DynaMoE
//
//  Phase 8 — Skills.
//
//  Chat-template control markers are LIVE syntax once text is pasted into a
//  prompt: a skill `description:` or a tool result that contains `<|im_end|>`
//  closes the turn it landed in and opens a forged one. Before this file,
//  `AgentHarness.sanitizeText` replaced the ChatML pair and the tool tags and
//  nothing else, so Gemma's `<|turn>`, Llama 3's headers and DeepSeek's
//  fullwidth role markers passed straight through.
//
//  One pass, every family this app renders. A marker that survives is a
//  boundary, so the substitution is deliberately eager: over-replacing only
//  changes what the model reads, never who is speaking.
//

import Foundation

public nonisolated enum PromptMarkers {
    /// Ordered so a longer marker is replaced before any shorter marker that is
    /// a prefix of it (none today, but the tool tags make that easy to break).
    private static let substitutions: [(String, String)] = [
        // ChatML (Qwen and most in-app agent templates).
        ("<|im_start|>", "[im_start]"),
        ("<|im_end|>", "[im_end]"),
        // The in-app tool dialect and relay system framing.
        ("<tool_call>", "[tool_call]"),
        ("</tool_call>", "[/tool_call]"),
        ("<tool_response>", "[tool_response]"),
        ("</tool_response>", "[/tool_response]"),
        ("<system>", "[system]"),
        ("</system>", "[/system]"),
        // Gemma turn boundaries and reasoning channel.
        ("<|turn>", "[turn]"),
        ("<turn|>", "[end_turn]"),
        (ChatPromptFormatter.gemmaChannelOpen, "[channel]"),
        (ChatPromptFormatter.gemmaReasoningClose, "[end_channel]"),
        (ChatPromptFormatter.gemmaThinkMarker, "[think]"),
        ("<bos>", "[bos]"),
        ("<|\"|>", "[quote]"),
        // Ling/Bailing 3.0 role spans. Both halves are control syntax: the
        // assistant turn boundary is `<role>ASSISTANT</role>`.
        (ChatPromptFormatter.lingRoleOpen, "[role]"),
        (ChatPromptFormatter.lingRoleClose, "[/role]"),
        (ChatPromptFormatter.lingRoleEnd, "[role_end]"),
        // Spark 2.5's framing (ASCII role markers plus fullwidth sentence
        // markers). Taken from the formatter's constants for the same reason
        // as DeepSeek's below.
        (ChatPromptFormatter.sparkStartOfSentence, "[start_of_sentence]"),
        (ChatPromptFormatter.sparkEndOfSentence, "[end_of_sentence]"),
        (ChatPromptFormatter.sparkSystemMarker, "[System]"),
        (ChatPromptFormatter.sparkUserMarker, "[User]"),
        (ChatPromptFormatter.sparkBotMarker, "[Bot]"),
        (ChatPromptFormatter.sparkToolMarker, "[Tool]"),
        // Llama 3 headers and text boundaries.
        ("<|start_header_id|>", "[start_header_id]"),
        ("<|end_header_id|>", "[end_header_id]"),
        ("<|begin_of_text|>", "[begin_of_text]"),
        ("<|endoftext|>", "[endoftext]"),
        ("<|eot_id|>", "[eot_id]"),
        // The canonical reasoning pair. These are the tags the adapters fold
        // into a rendered assistant turn, so text carrying them can close the
        // reasoning block it landed in and go on speaking outside it. Taken
        // from `TurnTextSplitter` so the sanitizer never retypes a tag literal
        // (AGENTS.md: "Reading files safely").
        (TurnTextSplitter.canonicalReasoningOpenTag, "[think]"),
        (TurnTextSplitter.canonicalReasoningCloseTag, "[/think]"),
        // Ornith's reasoning span, which `TurnTextSplitter` already treats as a
        // boundary when it splits a turn.
        ("<thought>", "[think]"),
        ("</thought>", "[/think]"),
        ("<|thought|>", "[think]"),
        ("</|thought|>", "[/think]"),
        // Hermes / Qwen function-calling framing: some templates emit these
        // instead of the in-app tool tags, and they are control syntax either
        // way.
        ("<tool_call>", "[tool_call]"),
        ("</tool_call>", "[/tool_call]"),
        ("<tool_response>", "[tool_response]"),
        ("</tool_response>", "[/tool_response]"),
        // DeepSeek V4.1 spells its special tokens with FULLWIDTH vertical bars
        // (U+FF5C) and BLOCK LOW LINE (U+2581). Taken from the dialect's own
        // constants so a source edit cannot silently ASCII-ize them.
        (DeepSeekV41PromptMarkers.familyDefault.beginOfSentence, "[begin_of_sentence]"),
        (DeepSeekV41PromptMarkers.familyDefault.endOfSentence, "[end_of_sentence]"),
        (DeepSeekV41PromptMarkers.familyDefault.system, "[System]"),
        (DeepSeekV41PromptMarkers.familyDefault.user, "[User]"),
        (DeepSeekV41PromptMarkers.familyDefault.assistant, "[Assistant]"),
        (DeepSeekV41PromptMarkers.familyDefault.toolCallsBegin, "[tool_calls]"),
        (DeepSeekV41PromptMarkers.familyDefault.toolCallsEnd, "[/tool_calls]"),
        (DeepSeekV41PromptMarkers.familyDefault.toolCallBegin, "[tool_call_begin]"),
        (DeepSeekV41PromptMarkers.familyDefault.toolCallEnd, "[tool_call_end]"),
        (DeepSeekV41PromptMarkers.familyDefault.toolOutputBegin, "[tool_output]"),
        (DeepSeekV41PromptMarkers.familyDefault.toolOutputEnd, "[/tool_output]"),
        // Inkling 2's role and content blocks. Its template writes
        // `<|message_model|>NAME<|content_invoke_tool_json|>{…}<|end_message|>`,
        // so an `end_message` inside a tool payload closes the block it landed
        // in and everything after it is read as another message of the same
        // turn. The image placeholder is here too: it is the token the engine
        // EXPANDS into a span, so one arriving as text would ask for a picture
        // nobody attached. Taken from the marker struct rather than retyped.
        (Inkling2PromptMarkers.familyDefault.system, "[message_system]"),
        (Inkling2PromptMarkers.familyDefault.user, "[message_user]"),
        (Inkling2PromptMarkers.familyDefault.model, "[message_model]"),
        (Inkling2PromptMarkers.familyDefault.tool, "[message_tool]"),
        (Inkling2PromptMarkers.familyDefault.contentText, "[content_text]"),
        (Inkling2PromptMarkers.familyDefault.contentImage, "[content_image]"),
        (Inkling2PromptMarkers.familyDefault.contentThinking, "[content_thinking]"),
        (Inkling2PromptMarkers.familyDefault.contentModelEndSampling, "[content_model_end_sampling]"),
        (Inkling2PromptMarkers.familyDefault.endMessage, "[end_message]"),
        (Inkling2PromptMarkers.familyDefault.imagePlaceholder, "[image_placeholder]"),
        // DeepSeek V4.1's image placeholder is an added token the engine EXPANDS
        // into a span, exactly like Inkling's. A literal one inside a file the
        // model reads would ask for a picture nobody attached and break the
        // placeholder count both families refuse by name. Taken from the marker
        // struct rather than retyped.
        (DeepSeekV41VisionMarkers.familyDefault.imagePlaceholder, "[image_placeholder]"),
        // Mistral 5 Nano (NemoChonk): its v15 template's control markers are
        // LIVE syntax to the tekken tokenizer, which special-tokenizes them
        // anywhere in the prompt. A user message, a web page or a file that
        // spells `[INST]` or `[TOOL_CALLS]` can therefore forge a turn
        // boundary or a tool call. Taken from the marker structs rather than
        // retyped (AGENTS.md: "Reading files safely").
        (NemoChonkPromptMarkers.familyDefault.beginOfText, "[bos]"),
        (NemoChonkPromptMarkers.familyDefault.endOfText, "[eos]"),
        (NemoChonkPromptMarkers.familyDefault.beginInst, "[inst]"),
        (NemoChonkPromptMarkers.familyDefault.endInst, "[/inst]"),
        (NemoChonkPromptMarkers.familyDefault.beginSystem, "[system_prompt]"),
        (NemoChonkPromptMarkers.familyDefault.endSystem, "[/system_prompt]"),
        (NemoChonkPromptMarkers.familyDefault.beginTools, "[available_tools]"),
        (NemoChonkPromptMarkers.familyDefault.endTools, "[/available_tools]"),
        (NemoChonkPromptMarkers.familyDefault.beginToolResults, "[tool_results]"),
        (NemoChonkPromptMarkers.familyDefault.endToolResults, "[/tool_results]"),
        (NemoChonkPromptMarkers.familyDefault.toolCalls, "[tool_calls]"),
        (NemoChonkPromptMarkers.familyDefault.args, "[args]"),
        (NemoChonkPromptMarkers.familyDefault.beginThink, "[think]"),
        (NemoChonkPromptMarkers.familyDefault.endThink, "[/think]"),
        (NemoChonkPromptMarkers.familyDefault.beginModelSettings, "[model_settings]"),
        (NemoChonkPromptMarkers.familyDefault.endModelSettings, "[/model_settings]"),
        // The image markers are added tokens the engine expands into a span;
        // a literal one arriving as text would ask for a picture nobody
        // attached.
        (NemoChonkVisionMarkers.familyDefault.imageBreakToken, "[image_break]"),
        (NemoChonkVisionMarkers.familyDefault.imageEndToken, "[image_end]"),
        (NemoChonkVisionMarkers.familyDefault.imageToken, "[image]"),
        (Inkling2PromptMarkers.familyDefault.contentInvokeToolJSON, "[content_invoke_tool_json]"),
        (Inkling2PromptMarkers.familyDefault.contentInvokeToolText, "[content_invoke_tool_text]"),
        (Inkling2PromptMarkers.familyDefault.contentXML, "[content_xml]"),
        (Inkling2PromptMarkers.familyDefault.contentToolError, "[content_tool_error]"),
    ] + NemoChonkPromptMarkers.additionalSpecialTokens.map { ($0.token, $0.neutral) }

    /// The subset that is control syntax for THIS app's own templates: the
    /// ChatML pair and the in-app tool tags. Everything else in `substitutions`
    /// belongs to a model family whose markers are inert unless that family is
    /// the one rendering.
    ///
    /// Local file content gets this pass and not the broad one. A file the
    /// model is asked to edit must come back byte-faithful: `ChatPromptFormatter`
    /// is full of role-span and system-marker literals, and rewriting them
    /// meant a `file_read` of this repository returned different text than the
    /// file holds, so a `file_edit` anchor copied from that view could never
    /// match. The broad pass stays on text whose author is not the operator.
    ///
    /// A family's own SCORE markers (DeepSeek's, Spark's, Inkling's) are NOT
    /// here, only in `substitutions`, and that asymmetry is deliberate. Adding
    /// them here reintroduced the very failure this pass exists to prevent: this
    /// repository has sixteen tracked files containing Inkling's markers,
    /// including five `Inkling2/*.swift` sources an agent is expected to edit,
    /// and rewriting them in a `file_read` meant the anchor the model copied
    /// could not match the real file. The residual risk that a marker inside a
    /// tool payload could close a block is the SAME one every other family
    /// already accepts, and it is the right trade: a coding agent that cannot
    /// edit its own source is worse than one that might read a boundary in a
    /// file the operator owns.
    ///
    /// **The alternative was considered and rejected, so this is a decision and
    /// not a default.** "Sanitize only the copy that goes into the prompt, keep a
    /// byte-faithful copy for edit anchors" cannot work: the model COPY-EDITS,
    /// so the text it anchors an edit on is the text it was shown, and any
    /// difference between that view and the real bytes makes the anchor
    /// unmatchable unless the edit tool remaps every occurrence back -- which is
    /// the same problem one level deeper, now invisible to the caller. What the
    /// trade costs is also narrower than it looks: a marker inside a tool CALL's
    /// JSON argument is data and cannot end the block (`Inkling2MarkerScan`
    /// parses the object's end), so the exposure is a marker inside free-text
    /// tool output, which is one more framing risk of the kind every family in
    /// this app already carries.
    private static let localFileSubstitutions: [(String, String)] = [
        ("<|im_start|>", "[im_start]"),
        ("<|im_end|>", "[im_end]"),
        ("<tool_call>", "[tool_call]"),
        ("</tool_call>", "[/tool_call]"),
        ("<tool_response>", "[tool_response]"),
        ("</tool_response>", "[/tool_response]"),
        // DeepSeek V4.1's image placeholder is an ADDED TOKEN the engine EXPANDS
        // into a span, so a literal one inside a file the model reads would ask
        // for a picture nobody attached — and break the placeholder count both
        // families refuse by name. It is safe in this narrow pass: the literal
        // appears in no tracked file in this repository, so neutralizing it
        // cannot break a `file_edit` anchor the way a family's role markers
        // would. Inkling's is already in the broad table for the same reason.
        (DeepSeekV41VisionMarkers.familyDefault.imagePlaceholder, "[image_placeholder]"),
        // Mistral 5 Nano's `[IMG]` placeholder is NOT here. A NemoChonk turn's
        // prompt is a string the renderer built (the `[IMG]` marker is text in
        // it) and `NemoChonkPrompt.escaped` neutralizes a literal one in the
        // user-facing bodies it renders -- every assistant text/thinking block,
        // a user turn's payload (the turn's own trailing markers are written
        // after it), tool-result payloads (with `includingImagePlaceholder:
        // true`, so a literal `[IMG]` in a file the model reads cannot forge a
        // placeholder) and tool metadata. System turns are written verbatim
        // (the harness's worked example spells the template's own markers) and
        // anything system-shaped from a client goes through this broad table.
        // The narrow pass would also rewrite `[IMG]` inside this repository's
        // own NemoChonk sources and tests, and a coding agent editing them
        // needs the bytes on disk.
    ]

    /// Replaces any chat-template control marker so interpolated text cannot
    /// open, close or forge a turn.
    ///
    /// For text written by somebody other than the operator: a web page, an
    /// MCP server's result, a skill body, a subagent's report, an error body.
    public static func sanitizeControlMarkers(_ text: String) -> String {
        var sanitized = applying(substitutions, to: text)
        // tekken's `<SPECIAL_n>` placeholders are special tokens too (the
        // tokenizer scans them so `encode(decode([20])) == [20]`), and the
        // table cannot list the checkpoint's 972 literal spellings.
        if sanitized.contains("<SPECIAL_") {
            sanitized = sanitized.replacingOccurrences(
                of: "<SPECIAL_", with: "<\u{FEFF}SPECIAL_"
            )
        }
        return sanitized
    }

    /// The narrow pass for content the operator owns and may be editing.
    /// See `localFileSubstitutions`.
    public static func sanitizeLocalFileMarkers(_ text: String) -> String {
        applying(localFileSubstitutions, to: text)
    }

    private static func applying(_ table: [(String, String)], to text: String) -> String {
        var sanitized = text
        for (marker, replacement) in table {
            sanitized = sanitized.replacingOccurrences(of: marker, with: replacement)
        }
        return sanitized
    }

    // MARK: - Binary payloads

    /// Matches inline `data:...;base64,...` payloads of 256+ base64 characters.
    private static let inlineBase64Regex: NSRegularExpression? = {
        try? NSRegularExpression(pattern: "data:[a-zA-Z0-9.+/-]{1,64};base64,([A-Za-z0-9+/=]{256,})", options: [])
    }()

    /// Matches standalone base64 runs of 768+ characters (embedded binary blobs that
    /// no model can read and that otherwise flood the truncation tail with gibberish).
    private static let longBase64Regex: NSRegularExpression? = {
        try? NSRegularExpression(pattern: "[A-Za-z0-9+/=]{768,}", options: [])
    }()

    /// Replaces inline and standalone base64 runs with compact placeholders.
    ///
    /// The second half of what a tool result has to survive before it is pasted
    /// into a prompt. It lives beside the marker table because every caller that
    /// renders untrusted text applies the two together: the live tool loop
    /// (`AgentHarness.sanitizeText`) and, since the history rebuild has to
    /// reproduce that loop byte for byte, `ChatPromptFormatter` as well. A
    /// second copy of these patterns is exactly how the two paths would drift.
    public static func scrubBinaryPayloads(_ text: String) -> String {
        var s = text
        if let re = inlineBase64Regex {
            let ns = NSMutableString(string: s)
            for m in re.matches(in: s as String, options: [], range: NSRange(location: 0, length: ns.length)).reversed() {
                let b64Len = m.range(at: 1).length
                ns.replaceCharacters(in: m.range, with: "[inline base64 data omitted (\(b64Len) chars)]")
            }
            s = ns as String
        }
        if let re2 = longBase64Regex {
            let ns2 = NSMutableString(string: s)
            for m2 in re2.matches(in: s as String, options: [], range: NSRange(location: 0, length: ns2.length)).reversed() {
                ns2.replaceCharacters(in: m2.range, with: "[long base64 run omitted (\(m2.range.length) chars)]")
            }
            s = ns2 as String
        }
        return s
    }
}
