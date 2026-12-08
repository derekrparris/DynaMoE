//
//  Inkling2ToolDialect.swift
//  DynaMoE
//
//  How Inkling 2 Mini calls a tool, and how its results come back.
//
//  Unlike DeepSeek's, this is not measured from the weights: the checkpoint
//  SHIPS its template, and the template defines both halves of the protocol --
//
//      <|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,"args":{...}}<|end_message|>
//      <|message_tool|>NAME<|content_text|>RESULT<|end_message|>
//
//  so every literal here is read off `chat_template.jinja` and every shape is
//  pinned by a golden the template itself rendered (`Tools/inkling2_tool_goldens.py`).
//  What the template does NOT define is the model's behavior around the call:
//  whether it writes prose before or after one, and whether a half-written call
//  can be executed. The answers here are the conservative ones -- freeze once a
//  call is complete, never execute an incomplete one -- and they are the same
//  rules every other family's dialect follows.
//
//  Pure logic: no weights, no state. The agent loop, HITL gating, timeline and
//  history rendering all stay on their one shared path.
//

import Foundation

nonisolated public enum Inkling2ToolDialect {

    // MARK: - The checkpoint's own spellings

    /// The canonical block the shared parser consumes.
    static let canonicalOpen = "<tool_call>"
    static let canonicalClose = "</tool_call>"
    static let canonicalFunctionOpen = "<function="
    static let canonicalFunctionClose = "</function>"

    /// The JSON payload's keys, as the template writes them.
    static let nameKey = "name"
    static let argumentsKey = "args"

    // MARK: - Instructions

    /// The tool-format block appended to the system prompt for this family.
    ///
    /// The template's own spelling is taught, built from the marker constants
    /// rather than typed: a rendered view strips tag-like text, so a literal
    /// copied from one is how a dialect ends up teaching a tag the tokenizer
    /// does not have.
    public static func instructions(markers: Inkling2PromptMarkers = .familyDefault) -> String {
        let model = markers.model
        let invoke = markers.contentInvokeToolJSON
        let end = markers.endMessage
        return """
        # Tool Call Format

        You can call tools. When you do, write ONLY the call block: one model message per call,
        whose text is the tool's name, then the invoke marker and a JSON object holding the
        tool's name and its arguments.

        \(model)example_function_name\(invoke){"name":"example_function_name","args":{"example_parameter_1":"value_1"}}\(end)

        Reminder:
        - The name MUST be an exact match to one of the available tools
        - Every argument goes in `args`, keyed by its JSON name
        - Required parameters MUST be specified
        - You may reason in natural language BEFORE the call block, but NOT after it
        - If no tool fits, answer the question like normal with your current knowledge and do not mention tool calls
        """
    }

    // MARK: - What the harness says when a turn owes the model a call

    /// The sentence a truncated-call recovery turn carries for this family.
    ///
    /// Every other family's version names ChatML's own tags (`<tool_call>`,
    /// `<function=name>`, `<parameter=…>`). Those are not this vocabulary's
    /// tokens, so that nudge was teaching a dialect the model cannot emit --
    /// while the same turn also framed itself in `<|im_start|>`. Both spellings
    /// come from the markers here.
    public static func truncatedCallInstruction(
        markers: Inkling2PromptMarkers = .familyDefault
    ) -> String {
        let model = markers.model
        let invoke = markers.contentInvokeToolJSON
        let end = markers.endMessage
        return "Your previous tool call was cut off before it could be parsed. Re-emit the "
            + "ENTIRE call now, complete and correctly formatted: one model message carrying "
            + "the tool's exact name, then \(invoke) and a JSON object holding `name` and "
            + "`args`, then \(end). Do not echo the schema template itself."
    }

    /// The sentence the recovered-action nudge carries for this family: one
    /// complete call block in its own shape, spelled with the markers so the
    /// example is a call the tokenizer can actually produce.
    public static func actionContinuationInstruction(
        markers: Inkling2PromptMarkers = .familyDefault
    ) -> String {
        // Written NAME-FIRST by hand, not re-encoded: `compact` sorts an
        // object's keys, so building `["name":…, "args":…]` as a dictionary
        // rendered `{"args":…,"name":…}` while `instructions()` and the turn
        // renderer write `{"name":…,"args":…}`. An example the model copies is
        // worth nothing if it is not the shape the parser is reading.
        let example = markers.model + "file_read" + markers.contentInvokeToolJSON
            + "{\"name\":\"file_read\",\"args\":{\"path\":\"/Users/example.txt\"}}"
            + markers.endMessage
        return "If you intended to take an action, execute it now by emitting one complete "
            + "call block like \(example). Do not echo the schema template itself. Otherwise, "
            + "just reply to the user and end your turn."
    }

    // MARK: - Parsing what the model writes

    /// One call block: `<|message_model|>NAME<|content_invoke_tool_json|>JSON<|end_message|>`.
    ///
    /// The block is only a call when the JSON is complete and parses, when it
    /// names a tool, and when its `args` is an object. Anything else -- a
    /// truncated payload, a `name` with no arguments yet, a JSON string instead
    /// of an object -- is left in the text as prose: executing a call the model
    /// never finished asking for is worse than showing the fragment.
    static func callBlocks(
        in text: String, markers: Inkling2PromptMarkers
    ) -> [(name: String, arguments: [String: Any], raw: String, argumentsJSON: String?)] {
        var calls: [(name: String, arguments: [String: Any], raw: String, argumentsJSON: String?)] = []
        var cursor = text.startIndex
        while let open = text.range(of: markers.model, range: cursor..<text.endIndex) {
            // ONE message block at a time: `<|message_model|> ... <|end_message|>`.
            // Searching for the invoke marker ACROSS blocks read a reasoning
            // turn's opener as the call's, so "reason, then call" -- the shape
            // this model actually emits -- produced a name of the whole
            // reasoning turn, no call, and therefore no freeze.
            guard let close = text.range(
                of: markers.endMessage, range: open.upperBound..<text.endIndex
            ) else {
                // Still being written: the next delta re-parses it.
                return calls
            }
            let body = text[open.upperBound..<close.lowerBound]
            if let call = callBlock(in: body, markers: markers) {
                calls.append((
                    name: call.name, arguments: call.arguments,
                    raw: String(text[open.lowerBound..<close.upperBound]),
                    argumentsJSON: call.argumentsJSON
                ))
            }
            // Not a call block: keep scanning after it, and leave the bytes.
            cursor = close.upperBound
        }
        return calls
    }

    /// Rewrites the model's call blocks into the canonical block the shared
    /// parser understands, leaving everything else untouched.
    public static func canonicalized(
        _ text: String, markers: Inkling2PromptMarkers = .familyDefault
    ) -> String {
        let calls = callBlocks(in: text, markers: markers)
        guard !calls.isEmpty else { return text }
        // The prose is kept in order around the calls: the calls are what the
        // executor needs, and the text between them is what the user reads.
        var output = ""
        var remaining = text[text.startIndex...]
        for call in calls {
            guard let range = remaining.range(of: call.raw) else { continue }
            output += remaining[..<range.lowerBound]
            output += canonicalBlock(
                name: call.name, arguments: call.arguments, argumentsJSON: call.argumentsJSON
            )
            remaining = remaining[range.upperBound...]
        }
        output += remaining
        return output
    }

    /// One message block's body as a call, or nil when it is not one.
    ///
    /// Shared by the parser (which needs the call) and by `Inkling2Reply` (which
    /// needs to know whether the block is a call at all), so the two can never
    /// disagree about what this model called.
    static func callBlock(
        in body: Substring, markers: Inkling2PromptMarkers
    ) -> (name: String, arguments: [String: Any], argumentsJSON: String?)? {
        guard let invoke = body.range(of: markers.contentInvokeToolJSON) else { return nil }
        let name = body[body.startIndex..<invoke.lowerBound]
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let payload = String(body[invoke.upperBound...])
        guard !name.isEmpty,
              let data = payload.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let declared = object[nameKey] as? String,
              declared == name,
              let arguments = object[argumentsKey] as? [String: Any] else { return nil }
        // The arguments' own TEXT, when the payload keeps it, so the canonical
        // block does not narrow `3.0` to `3` or reorder a nested object: the
        // shared parser reads the canonical block, and a bridged dictionary has
        // already lost both.
        return (name, arguments, Inkling2TemplateJSON.callArguments(fromPayload: payload))
    }

    /// The call in the canonical block the shared parser reads.
    ///
    /// `argumentsJSON`, when the caller has it, is the payload's own `args` text
    /// (order and number lexemes kept), which is what stops `3.0` becoming `3`.
    /// Re-encoding the parsed dictionary is the fallback -- a rebuilt call has
    /// only typed arguments -- and that path sorts the keys rather than handing
    /// them to `JSONSerialization`: this text reaches a client and is compared
    /// against a re-render of the same turn, and a Swift dictionary's iteration
    /// order is per-process, so the unsorted form is neither reproducible nor
    /// testable.
    static func canonicalBlock(
        name: String, arguments: [String: Any], argumentsJSON: String? = nil
    ) -> String {
        let fields = arguments.mapValues { MCPJSONValue(any: $0) }
        // A canonical delimiter inside a STRING value would end the block early
        // for every reader that scans for it: the shared parser's non-greedy
        // `<function=...>([\s\S]*?)</function>` then takes a truncated body, and
        // a body that is not JSON falls through to the `<parameter=...>`
        // harvester, which executes text the model only quoted. `<\/` is JSON's
        // escape for `/`, so the parsed value is unchanged while the delimiter
        // is no longer literal text. Only this re-encode is escaped -- the
        // template renderer's quoting stays byte-identical to `json.dumps`.
        let json = (argumentsJSON ?? Inkling2TemplateJSON.compact(.object(fields)))
            .replacingOccurrences(of: "</", with: "<\\/")
        return canonicalOpen + canonicalFunctionOpen + name + ">" + json + canonicalFunctionClose
            + canonicalClose
    }

    /// One call in the family's own block, for a stored turn whose raw call
    /// text was lost (an edited turn, a reloaded session, a message carried over
    /// from another dialect).
    ///
    /// The stored record's arguments are TEXT, so each value is parsed as JSON
    /// when it parses and kept as a string otherwise -- the same rule the
    /// template's `args` apply, since it refuses a string where it expects an
    /// object but takes any JSON value inside one. `jsonArguments` is the one copy
    /// of that rule, and `Inkling2Prompt.renderedAssistantTurn` -- what the
    /// history rebuild and a subagent run both call -- uses it too, so a replay
    /// of a stored call and a rebuilt turn cannot re-render one record two ways.
    ///
    /// The one thing this cannot recover is the TYPE of a value that was a
    /// string looking like JSON: a stored `"123"` re-renders as the number 123,
    /// and a stored `"true"` as the boolean. `ParsedToolCall` keeps argument
    /// text and not its type, so the information is gone before this runs; the
    /// rule is applied uniformly so the same record always re-renders the same
    /// way.
    public static func renderCall(
        name: String, arguments: [String: String], markers: Inkling2PromptMarkers = .familyDefault
    ) -> String {
        let fields = jsonArguments(arguments)
        var encoded: [String] = []
        for key in fields.keys.sorted(by: Inkling2TemplateJSON.keyOrder) {
            encoded.append(
                Inkling2TemplateJSON.quoted(key) + ":"
                    + Inkling2TemplateJSON.compact(fields[key] ?? .null)
            )
        }
        return markers.model + name + markers.contentInvokeToolJSON
            + "{\"name\":" + Inkling2TemplateJSON.quoted(name) + ",\"args\":{"
            + encoded.joined(separator: ",") + "}}"
            + markers.endMessage
    }

    /// A stored call's argument TEXT as JSON values: each value is parsed as JSON
    /// when it parses and kept as a string otherwise -- the rule the template's
    /// `args` apply, since it refuses a string where it expects an object but
    /// takes any JSON value inside one.
    ///
    /// Shared by `renderCall` and `Inkling2Prompt.renderedAssistantTurn` so a
    /// replayed call and a rebuilt history cannot re-render one record two ways.
    /// The sorting is the CALLER's: both paths sort by
    /// `Inkling2TemplateJSON.keyOrder`, the codepoint order the template's
    /// `dictsort` uses, because `String.sorted()` compares Characters and the two
    /// disagree for a multi-scalar key.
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

    /// The same conversion for a WIRE call: its `rawArguments` is the JSON text
    /// the model wrote, so it is parsed whole and a number stays a number rather
    /// than going through a per-value string. `decoded` is the fallback for a
    /// call whose wire text was truncated or never recorded.
    public static func jsonArguments(
        raw: String, decoded: [String: Any] = [:]
    ) -> [String: MCPJSONValue] {
        if !raw.isEmpty, let data = raw.data(using: .utf8),
           let parsed = MCPJSONValue(data: data), case .object(let fields) = parsed {
            return fields
        }
        return decoded.mapValues { MCPJSONValue(any: $0) }
    }

    // MARK: - Freezing

    /// True once a call block has closed, so generation stops before the model
    /// narrates its own tool call.
    ///
    /// The marker to key on is the one the template puts at the END of a call
    /// block, and only when a block is actually complete: an `end_message`
    /// alone also closes ordinary text, so the test is a parsed call, not the
    /// marker.
    public static func shouldFreeze(
        _ text: String, markers: Inkling2PromptMarkers = .familyDefault
    ) -> Bool {
        guard text.contains(markers.contentInvokeToolJSON) else { return false }
        return !callBlocks(in: text, markers: markers).isEmpty
    }

    // MARK: - Results

    /// A tool result as the next turn sees it: the family's own tool message,
    /// the tool's name after the role marker, and the payload as a text block.
    public static func resultTurn(
        name: String, payload: String, markers: Inkling2PromptMarkers = .familyDefault
    ) -> String {
        markers.tool + name + markers.contentText + payload + markers.endMessage
    }
}
