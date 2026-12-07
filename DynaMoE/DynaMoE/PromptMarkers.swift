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
        (Inkling2PromptMarkers.familyDefault.contentInvokeToolJSON, "[content_invoke_tool_json]"),
        (Inkling2PromptMarkers.familyDefault.contentInvokeToolText, "[content_invoke_tool_text]"),
        (Inkling2PromptMarkers.familyDefault.contentXML, "[content_xml]"),
        (Inkling2PromptMarkers.familyDefault.contentToolError, "[content_tool_error]"),
    ]

    /// The subset that is control syntax for THIS app's own templates: the
    /// ChatML pair, the in-app tool tags and every marker of a family the app
    /// renders a tool result INTO. Everything else in `substitutions` belongs to
    /// a family whose markers are inert unless that family is the one rendering.
    ///
    /// Local file content gets this pass and not the broad one. A file the
    /// model is asked to edit must come back byte-faithful: `ChatPromptFormatter`
    /// is full of role-span and system-marker literals, and rewriting them
    /// meant a `file_read` of this repository returned different text than the
    /// file holds, so a `file_edit` anchor copied from that view could never
    /// match. The broad pass stays on text whose author is not the operator.
    ///
    /// Inkling 2 is the family that made "the app's own templates" more than one
    /// template, and leaving it out of this table was a hole rather than
    /// fidelity: its tool result is rendered INTO `<|message_tool|>...`, so a
    /// `file_read` of a file containing `<|end_message|>` closed the block it
    /// landed in and let the rest of the file speak as the model, and one
    /// containing `<|unused_200054|>` asked the engine for a picture nobody
    /// attached. The cost is confined to a file that literally contains one of
    /// these markers (this table and the marker struct are the only such files
    /// in the repository, which is the same trade the ChatML pair already made),
    /// and it is a rewrite the model can see rather than a boundary it can cross.
    /// The pass is family-agnostic on purpose: under another family these
    /// markers are inert and the rewrite is pure fidelity loss, but a table
    /// gated on the loaded family would fail OPEN whenever the gate was wrong,
    /// which is the failure this table exists to prevent.
    private static let localFileSubstitutions: [(String, String)] = [
        ("<|im_start|>", "[im_start]"),
        ("<|im_end|>", "[im_end]"),
        ("<tool_call>", "[tool_call]"),
        ("</tool_call>", "[/tool_call]"),
        ("<tool_response>", "[tool_response]"),
        ("</tool_response>", "[/tool_response]"),
        // Inkling 2's message and content blocks, from the marker struct so no
        // literal is retyped here. The begin-of-text marker is in this set for a
        // DIFFERENT reason from the rest, and NOT because anything writes it:
        // this family's renderer never emits one (which is why
        // `ChatPromptFormatter.isAlreadyInklingTemplated` does not probe for it).
        // It is here because the family's own readers treat one as FRAMING --
        // `Inkling2Prompt.skippingFraming` steps past it and `Inkling2Reply`
        // lists it among the markers that end a block -- so text carrying it is
        // control syntax a reducer would silently skip or read as a boundary.
        // Sanitizing it is what stops a payload from smuggling a control token
        // the template never writes.
        (Inkling2PromptMarkers.familyDefault.beginOfText, "[begin_of_text]"),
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
        (Inkling2PromptMarkers.familyDefault.contentInvokeToolJSON, "[content_invoke_tool_json]"),
        (Inkling2PromptMarkers.familyDefault.contentInvokeToolText, "[content_invoke_tool_text]"),
        (Inkling2PromptMarkers.familyDefault.contentXML, "[content_xml]"),
        (Inkling2PromptMarkers.familyDefault.contentToolError, "[content_tool_error]"),
    ]

    /// Replaces any chat-template control marker so interpolated text cannot
    /// open, close or forge a turn.
    ///
    /// For text written by somebody other than the operator: a web page, an
    /// MCP server's result, a skill body, a subagent's report, an error body.
    public static func sanitizeControlMarkers(_ text: String) -> String {
        applying(substitutions, to: text)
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
