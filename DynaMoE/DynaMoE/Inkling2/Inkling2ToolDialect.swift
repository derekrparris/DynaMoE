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
    /// NOTHING here is a control marker. This block lands inside the system
    /// message's content block (`<|message_system|><|content_text|>…<|end_message|>`),
    /// and this vocabulary's markers are ADDED TOKENS: one written inside a
    /// content block CLOSES it. A worked example in the family's own markers
    /// therefore ended the system content at its first token, turned the example
    /// into a real assistant call to `example_function_name`, and left the rules
    /// that followed as loose text with a stray closer -- a prompt shape the
    /// checkpoint's own `chat_template.jinja` never produces. The model is
    /// fine-tuned on that template and already writes the model-role marker, the
    /// tool's name, the invoke marker, the JSON and the end-message marker when
    /// it decides to call, so this teaches the SHAPE in words plus the JSON
    /// payload (ordinary text) instead of a block the tokenizer would misread.
    ///
    /// `markers` is kept in the signature so a future plain-text spelling has a
    /// seam and every call site reads the same; nothing is printed from it.
    public static func instructions(markers: Inkling2PromptMarkers = .familyDefault) -> String {
        _ = markers
        return """
        # Tool Call Format

        You can call tools. A call is ONE model message: begin it with this model's
        model-role marker, then write the tool's exact name, then the invoke-tool-JSON
        content marker, then a JSON object holding the tool's name and its arguments,
        then the end-message marker. The JSON object has exactly two keys:

          "name" - the tool's name, an exact match to one of the available tools
          "args" - an object holding the tool's arguments, keyed by their JSON names

        For example, to call `example_function_name` with one argument, the JSON is:

          {"name":"example_function_name","args":{"example_parameter_1":"value_1"}}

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
    /// tokens, so that nudge was teaching a dialect the model cannot emit. Like
    /// `instructions()`, this sentence lands inside a content block (the harness
    /// frames it as a system message), so the framing is named in WORDS rather
    /// than printed as live markers, which would close the frame.
    public static func truncatedCallInstruction(
        markers: Inkling2PromptMarkers = .familyDefault
    ) -> String {
        _ = markers
        return "Your previous tool call was cut off before it could be parsed. Re-emit the "
            + "ENTIRE call now, complete and correctly formatted: one model message carrying "
            + "the tool's exact name, then the invoke-tool-JSON content marker and a JSON "
            + "object holding `name` and `args`, then the end-message marker. Do not echo "
            + "the schema template itself."
    }

    /// The sentence the recovered-action nudge carries for this family.
    ///
    /// Same rule as `instructions()` and `truncatedCallInstruction`: this lands
    /// inside a system content block, so it names the call's framing in words
    /// and shows only the JSON payload. A worked example carrying the live
    /// `model` / `end_message` markers would close the frame and forge the very
    /// call it is asking for. The JSON is written NAME-FIRST by hand, because
    /// `compact` sorts an object's keys and the example must match the shape the
    /// parser reads.
    public static func actionContinuationInstruction(
        markers: Inkling2PromptMarkers = .familyDefault
    ) -> String {
        _ = markers
        return "If you intended to take an action, execute it now: emit one complete call "
            + "block -- the tool's exact name, then the invoke-tool-JSON content marker, "
            + "then a JSON object like {\"name\":\"file_read\",\"args\":{\"path\":\"/Users/example.txt\"}}, "
            + "then the end-message marker. Do not echo the schema template itself. Otherwise, "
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
            // Where this block ends is ONE question, answered for every reader
            // by `Inkling2MarkerScan`: a call's payload ends where its JSON
            // OBJECT ends, because a `{"path":"<|end_message|>"}` argument
            // carries the marker as data and the first-close scan cut the call
            // in half -- a complete call then parsed as nothing, so the turn
            // never froze and never ran.
            switch Inkling2MarkerScan.blockEnd(
                in: text, from: open.upperBound, payload: true, markers: markers
            ) {
            case .closer(let close):
                let body = text[open.upperBound..<close.lowerBound]
                if let call = callBlock(in: body, markers: markers) {
                    calls.append((
                        name: call.name, arguments: call.arguments,
                        raw: String(text[open.lowerBound..<close.upperBound]),
                        argumentsJSON: call.argumentsJSON
                    ))
                    cursor = close.upperBound
                } else if let nested = Inkling2MarkerScan.nestedRoleMarker(
                    in: text, bodyStart: open.upperBound, closer: close.lowerBound,
                    markers: markers
                ) {
                    // The closer belonged to a block NESTED inside this one -- the
                    // model opened a message and never closed it -- so the nested
                    // block is read on its own rather than skipped with it.
                    cursor = nested
                } else {
                    // Not a call block: keep scanning after it, and leave the bytes.
                    cursor = close.upperBound
                }
            case .payloadOpen:
                // Still being written: the next delta re-parses it.
                return calls
            case .payloadAbandoned(let resume):
                // The payload closed and no closer followed it, so this was
                // never a framed call; the next role marker is framing again.
                cursor = resume
            case .unwritten:
                return calls
            }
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
        return (name, arguments, Inkling2TemplateJSON.callArguments(fromPayload: payload, wrapped: true))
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
        // The name sits between `<function=` and `>`, where the shared parser's
        // `[^>]*` stops at the first `>`. A `>` or `<` in a tool name would close
        // the tag early (or open one where a name belongs), so both are
        // neutralized -- the same concern the payload's `</` escape answers. A
        // real tool name never carries either character, so this cannot rename a
        // call the executor could have run; it only stops a name from rewriting
        // the block's framing.
        let safeName = name
            .replacingOccurrences(of: ">", with: "&gt;")
            .replacingOccurrences(of: "<", with: "&lt;")
        return canonicalOpen + canonicalFunctionOpen + safeName + ">" + json
            + canonicalFunctionClose + canonicalClose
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
    ///
    /// The LIVE continuation's builder, and it builds through
    /// `Inkling2Prompt.textBlock` -- the same function the history rebuild's
    /// `render(parts:role:)` uses. That is the point rather than convenience:
    /// the live continuation is what the pinned prompt was recorded from, so a
    /// payload escaped here and not there is a different byte string and the
    /// follow-up re-prefills the whole conversation. It is also what makes the
    /// payload safe: the block neutralizes this family's marker literals, and a
    /// tool payload is exactly the text whose author is somebody else.
    public static func resultTurn(
        name: String, payload: String, markers: Inkling2PromptMarkers = .familyDefault
    ) -> String {
        Inkling2Prompt(markers: markers)
            .textBlock(payload, roleMarker: markers.tool + name)
    }

    /// A tool result that carries pictures (`view_image`).
    ///
    /// The family's template gives a picture its own typed content block, so the
    /// result is built from PARTS rather than by splicing a marker into the
    /// payload: the pictures go first, then the text block. It goes through the
    /// same `render(parts:role:toolName:)` the history rebuild uses, which is
    /// what keeps a live continuation and a rebuilt history byte-identical.
    ///
    /// THROWS rather than falling back to a text-only result. A grid the
    /// renderer refuses (zero cells) is a prompt that cannot be built: dropping
    /// the picture here would leave the caller's `turnImages` still carrying it,
    /// and the engine would then fail with a placeholder-count mismatch that
    /// names nothing about the real cause. The caller fails closed on the error
    /// instead.
    public static func resultTurn(
        name: String,
        payload: String,
        grids: [Inkling2ImageGrid],
        markers: Inkling2PromptMarkers = .familyDefault
    ) throws -> String {
        guard !grids.isEmpty else {
            return resultTurn(name: name, payload: payload, markers: markers)
        }
        var parts: [Inkling2ContentPart] = grids.map { .image($0) }
        if !payload.isEmpty { parts.append(.text(payload)) }
        let prompt = Inkling2Prompt(markers: markers)
        return try prompt.render(parts: parts, role: "tool", toolName: name)
    }
}
