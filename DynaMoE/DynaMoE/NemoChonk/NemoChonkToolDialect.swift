//
//  NemoChonkToolDialect.swift
//  DynaMoE
//
//  How Mistral 5 Nano calls a tool, and how its results come back.
//
//  The v15 template defines both halves, and both are pinned by the prompt
//  goldens in `NemoChonkPromptTests`:
//
//      [TOOL_CALLS]NAME[ARGS]{"arg": "value"}
//      [TOOL_RESULTS]RESULT[/TOOL_RESULTS]
//
//  What the template does NOT define is the model's behavior around a call:
//  whether it writes prose before one, and whether a half-written call can be
//  executed. The answers here are the conservative ones every other family's
//  dialect follows -- freeze once a call is complete, never execute an
//  incomplete one -- and the parsing itself lives in `NemoChonkReply`, which
//  already turns a complete call into the canonical block the shared parser
//  reads.
//
//  Pure logic: no weights, no state. The agent loop, HITL gating, timeline and
//  history rendering all stay on their one shared path.
//

import Foundation

nonisolated public enum NemoChonkToolDialect {

    // MARK: - Instructions

    /// The tool-format block appended to the system prompt for this family.
    ///
    /// The v15 template declares the tools in `[AVAILABLE_TOOLS]` and the model
    /// was post-trained on that block, so this teaches the CALL shape in words
    /// plus one worked example. The example is ordinary text: the markers are
    /// written as the model will write them, because the system prompt is a
    /// `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]` block and the template's own
    /// markers inside it are what the checkpoint was trained to read.
    public static func instructions(
        markers: NemoChonkPromptMarkers = .familyDefault
    ) -> String {
        """
        # Tool Call Format

        You can call tools. When you do, write the call as one block: the
        \(markers.toolCalls) marker, the tool's exact name, the \(markers.args) marker, then a
        JSON object holding the tool's arguments.

        For example, to call `example_function_name` with one argument:

        \(markers.toolCalls)example_function_name\(markers.args){"example_parameter_1": "value_1"}

        Reminder:
        - The name MUST be an exact match to one of the available tools
        - Every argument goes in the JSON object, keyed by its JSON name
        - Required parameters MUST be specified
        - You may reason in natural language BEFORE the call block, but NOT after it
        - If no tool fits, answer the question like normal with your current knowledge and do not mention tool calls
        """
    }

    /// The sentence a truncated-call recovery turn carries for this family.
    public static func truncatedCallInstruction(
        markers: NemoChonkPromptMarkers = .familyDefault
    ) -> String {
        "Your previous tool call was cut off before it could be parsed. Re-emit the "
            + "ENTIRE call now, complete and correctly formatted: the \(markers.toolCalls) "
            + "marker, the tool's exact name, the \(markers.args) marker, then the complete "
            + "JSON object of arguments. Do not echo the schema template itself."
    }

    /// The sentence the recovered-action nudge carries for this family.
    public static func actionContinuationInstruction(
        markers: NemoChonkPromptMarkers = .familyDefault
    ) -> String {
        "If you intended to take an action, execute it now by emitting a complete tool "
            + "call like \(markers.toolCalls)file_read\(markers.args){\"path\": \"/Users/example.txt\"}. "
            + "Do not echo the schema template itself. Otherwise, just reply to the user "
            + "and end your turn."
    }

    // MARK: - Freezing and canonicalization

    /// True once a call block is complete: a `[TOOL_CALLS]` block whose payload
    /// is a parseable JSON object with a non-empty name.
    ///
    /// The rule is `NemoChonkReply.shouldFreeze`'s, so the freeze and the
    /// canonicalization can never disagree about what this model called.
    public static func shouldFreeze(
        _ text: String, markers: NemoChonkPromptMarkers = .familyDefault
    ) -> Bool {
        NemoChonkReply.shouldFreeze(text, markers: markers)
    }

    /// Rewrites the model's `[TOOL_CALLS]name[ARGS]{json}` blocks into the
    /// canonical block the shared parser reads, leaving everything else
    /// untouched.
    ///
    /// `NemoChonkReply.split` already does this reduction (it is what the
    /// streaming path shows a client), so this is the same walk with the
    /// reasoning block dropped: the executor reads `content`, and the prose
    /// around a call is what the user sees.
    public static func canonicalized(
        _ text: String, markers: NemoChonkPromptMarkers = .familyDefault
    ) -> String {
        NemoChonkReply.split(text, markers: markers, isFinal: true).content
    }

    // MARK: - Results

    /// A tool result as the next turn sees it: `[TOOL_RESULTS]payload[/TOOL_RESULTS]`.
    ///
    /// v15 carries no tool name and no call id in the result block, so the
    /// payload is the whole turn. The payload crosses the same sanitizer the
    /// live loop applies, so a rebuild is byte-identical to the prompt the pin
    /// recorded.
    ///
    /// `imageCount` is the number of pictures the result carries (a
    /// `view_image` call): each gets one `[IMG]` placeholder FIRST inside the
    /// block, in the order the engine expands them -- the same order the
    /// composer's attachment path writes and the order `NemoChonkVisionPrompt`
    /// consumes them in.
    ///
    /// The payload is escaped HERE, not by the caller, so the live
    /// continuation and the history rebuild cannot disagree: the rebuild goes
    /// through `NemoChonkPrompt.render(turn:)` which escapes too (idempotent),
    /// and a local-file tool's payload takes the NARROW `PromptMarkers` pass
    /// which leaves this family's markers alone -- so without this the live
    /// prompt would carry a raw `[INST]` the rebuilt one had neutralized, and
    /// the pin would break at the first result block.
    public static func resultTurn(
        payload: String,
        imageCount: Int = 0,
        markers: NemoChonkPromptMarkers = .familyDefault
    ) -> String {
        let placeholders = imageCount > 0
            ? String(repeating: NemoChonkVisionMarkers.familyDefault.imagePlaceholder,
                     count: imageCount)
            : ""
        let escaped = NemoChonkPrompt(markers: markers)
            .escaped(payload, includingImagePlaceholder: true)
        return markers.beginToolResults + placeholders + escaped + markers.endToolResults
    }

    /// One call in the family's own block, for a stored turn whose raw call
    /// text was lost (an edited turn, a reloaded session, a message carried
    /// over from another dialect).
    ///
    /// The stored record's arguments are TEXT, so each value is parsed as JSON
    /// when it parses and kept as a string otherwise -- the same rule the
    /// template's own `args` apply. `jsonArguments` is the one copy of that
    /// rule, shared with `ChatPromptFormatter`'s v15 replay so a replayed call
    /// and a rebuilt turn cannot re-render one record two ways.
    public static func renderCall(
        name: String, arguments: [String: String],
        markers: NemoChonkPromptMarkers = .familyDefault
    ) -> String {
        let fields = jsonArguments(arguments)
        let keys = fields.keys.sorted { left, right in
            left.unicodeScalars.lexicographicallyPrecedes(right.unicodeScalars) { a, b in
                a.value < b.value
            }
        }
        let encoded = keys.map { key in
            NemoChonkPrompt.pythonQuoted(key) + ": "
                + NemoChonkPrompt.pythonJSON(fields[key] ?? .null)
        }
        return markers.toolCalls + name + markers.args
            + "{" + encoded.joined(separator: ", ") + "}"
    }

    /// A stored call's argument TEXT as JSON values: each value is parsed as
    /// JSON when it parses and kept as a string otherwise.
    public static func jsonArguments(_ arguments: [String: String]) -> [String: MCPJSONValue] {
        var fields: [String: MCPJSONValue] = [:]
        for (key, raw) in arguments {
            if let data = raw.data(using: .utf8), let parsed = MCPJSONValue(data: data) {
                fields[key] = parsed
            } else {
                fields[key] = .string(raw)
            }
        }
        return fields
    }
}
