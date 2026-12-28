//
//  NemoChonkPrompt.swift
//  DynaMoE
//
//  The prompt dialect for Mistral 5 Nano (NemoChonk): the v15 template.
//
//  Every rendering below is what `mistral-common` 1.13.1 produced from the
//  checkpoint's own `tekken.json` (`MistralTokenizer.encode_chat_completion`),
//  pinned verbatim in `NemoChonkPromptTests`. The shape:
//
//      <s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
//         [AVAILABLE_TOOLS][{...}][/AVAILABLE_TOOLS]
//         [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]
//         [INST]...[/INST]
//         [THINK]...[/THINK]ANSWER</s>
//         [TOOL_CALLS]name[ARGS]{...}</s>
//         [TOOL_RESULTS]...[/TOOL_RESULTS]
//
//  The rules that are easy to miss and are pinned by goldens:
//
//    * The prompt opens with `<s>` (BOS id 1) and the model settings block is
//      ALWAYS present, default `{"reasoning_effort": "high"}`; the effort is
//      one of low/high/max.
//    * A completed assistant turn ends with `</s>` (EOS id 2) right after its
//      content or its last tool call, with NO space.
//    * A tool call is `[TOOL_CALLS]name[ARGS]{json}` with no call id (v15
//      dropped it); several calls in one turn are concatenated, then one
//      `</s>`.
//    * A tool result is `[TOOL_RESULTS]content[/TOOL_RESULTS]`, one block per
//      result, with no name and no id.
//    * The tools JSON is Python's `json.dumps` spelling: `", "` and `": "`
//      separators (NOT compact), keys in the order the declaration carries.
//    * A system prompt is `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`, before the
//      tools block.
//
//  Tool declarations, call parsing and canonical replay are Phase 4. This file
//  renders the text path (system / user / assistant / tool result) plus the
//  tool declarations, which is what a plain chat turn and a history replay need.
//

import Foundation

// MARK: - Markers

nonisolated public struct NemoChonkPromptMarkers: Sendable, Equatable {
    public let beginOfText: String
    public let endOfText: String
    public let beginInst: String
    public let endInst: String
    public let beginSystem: String
    public let endSystem: String
    public let beginTools: String
    public let endTools: String
    public let beginToolResults: String
    public let endToolResults: String
    public let toolCalls: String
    public let args: String
    public let beginThink: String
    public let endThink: String
    public let beginModelSettings: String
    public let endModelSettings: String

    /// The checkpoint's own special-token spellings (tekken ids 1, 2, 3, 4,
    /// 17, 18, 5, 6, 7, 8, 9, 32, 34, 35, 36, 37).
    public static let familyDefault = NemoChonkPromptMarkers(
        beginOfText: "<s>",
        endOfText: "</s>",
        beginInst: "[INST]",
        endInst: "[/INST]",
        beginSystem: "[SYSTEM_PROMPT]",
        endSystem: "[/SYSTEM_PROMPT]",
        beginTools: "[AVAILABLE_TOOLS]",
        endTools: "[/AVAILABLE_TOOLS]",
        beginToolResults: "[TOOL_RESULTS]",
        endToolResults: "[/TOOL_RESULTS]",
        toolCalls: "[TOOL_CALLS]",
        args: "[ARGS]",
        beginThink: "[THINK]",
        endThink: "[/THINK]",
        beginModelSettings: "[MODEL_SETTINGS]",
        endModelSettings: "[/MODEL_SETTINGS]"
    )

    /// The rest of the checkpoint's special-token block that is structural but
    /// not part of the v15 dialogue template (tekken ranks 11, 14-16, 19,
    /// 24-25), with the neutral spelling the broad sanitizer uses.
    ///
    /// ONE list read by both `NemoChonkPrompt.escaped` (which neutralizes them
    /// in a rendered turn) and `PromptMarkers.substitutions` (which neutralizes
    /// them in system-prompt segments that never go through `escaped`), so the
    /// two vocabularies cannot drift.
    public static let additionalSpecialTokens: [(token: String, neutral: String)] = [
        ("<unk>", "[unk]"), ("<pad>", "[pad]"),
        ("[PREFIX]", "[prefix]"), ("[MIDDLE]", "[middle]"), ("[SUFFIX]", "[suffix]"),
        ("[TOOL_CONTENT]", "[tool_content]"), ("[CALL_ID]", "[call_id]"),
        ("[AUDIO]", "[audio]"), ("[BEGIN_AUDIO]", "[begin_audio]"),
    ]
}

// MARK: - Effort

/// The v15 `reasoning_effort` values: low, high (the default), max.
nonisolated public enum NemoChonkEffort: String, Sendable, Equatable, CaseIterable {
    case low
    case high
    case max

    public static let defaultValue: NemoChonkEffort = .high

    /// `UserDefaults` key for the operator's effort override: one of the
    /// family's own words (`low`, `high`, `max`). Read per turn, the way the
    /// arena capacity and the device switch are, because the effort is part of
    /// the prompt and therefore of the pinned prefix: changing it between
    /// turns re-prefills, and the digest that decides whether a recorded turn
    /// is still valid has to see the same value the render did.
    public static let overrideDefaultsKey = "dynamoe_nemochonk_effort"

    /// One of the family's own words, or nil when the text is absent or not
    /// one of them. Case and surrounding whitespace are ignored, because a
    /// stored value or a `defaults write` is not required to be canonical; an
    /// unknown word is ignored rather than refused, so a typo cannot make the
    /// prompt unrenderable.
    public static func parse(_ raw: String?) -> NemoChonkEffort? {
        guard let raw else { return nil }
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return NemoChonkEffort(rawValue: normalized)
    }

    /// The operator's override as stored, or nil when it is unset or unusable.
    public static func overrideFromDefaults(
        _ defaults: UserDefaults = .standard
    ) -> NemoChonkEffort? {
        parse(defaults.string(forKey: overrideDefaultsKey))
    }

    /// The stored word only when the checkpoint's own ladder still offers it.
    ///
    /// A stale value (the model's ladder changed under an old conversation, or
    /// a hand-edited file) is dropped rather than mapped to a level the
    /// operator did not choose -- the same rule `CloudReasoningPolicy` applies
    /// to a provider word.
    public static func offered(_ stored: String?, ladder: [String]) -> NemoChonkEffort? {
        guard let parsed = parse(stored), ladder.contains(parsed.rawValue) else { return nil }
        return parsed
    }

    /// The family's own level for one conversation: the conversation's menu
    /// choice, else the operator's `overrideDefaultsKey` value, else nil (the
    /// template's own default).
    ///
    /// The menu choice wins: it is a direct action on this conversation, while
    /// the defaults key is a machine-wide fallback for a conversation that has
    /// not chosen. Both are held to the checkpoint's published ladder when one
    /// is known, so a word the model was never trained to read cannot reach
    /// the prompt; an empty ladder (a snapshot whose `tekken.json` is not
    /// there yet) holds nothing back.
    public static func chosen(
        selection: NemoChonkEffort?,
        ladder: [String] = [],
        defaults: UserDefaults = .standard
    ) -> NemoChonkEffort? {
        if let selection, ladder.isEmpty || ladder.contains(selection.rawValue) {
            return selection
        }
        if let override = overrideFromDefaults(defaults),
           ladder.isEmpty || ladder.contains(override.rawValue) {
            return override
        }
        return nil
    }

    /// Maps the app's `ThinkingEffort` onto the family's three levels.
    ///
    /// `level` is the family's own word when one was chosen for this turn
    /// (`chosen(selection:)`): the conversation's menu selection, or the
    /// operator's override. The app's own ladder is two-level, so `max` can
    /// only arrive this way.
    ///
    /// Thinking OFF is the floor (`low`) whatever `level` says: the template
    /// has no "off" value, and a turn that asked for no reasoning must not be
    /// handed the checkpoint's top effort.
    public static func from(
        thinkingEnabled: Bool,
        effort: ThinkingEffort?,
        level: NemoChonkEffort? = nil
    ) -> NemoChonkEffort {
        guard thinkingEnabled else { return .low }
        if let level { return level }
        switch effort ?? .high {
        case .low: return .low
        case .high: return .high
        }
    }
}

// MARK: - Turns

/// One conversation turn, in the shape the v15 template consumes.
nonisolated public enum NemoChonkTurn: Sendable, Equatable {
    case system(String)
    case user(String)
    /// An assistant turn: optional reasoning (`[THINK]...[/THINK]`), optional
    /// content, and zero or more tool calls (`[TOOL_CALLS]name[ARGS]{json}`).
    case assistant(reasoning: String?, content: String?, calls: [NemoChonkToolCall] = [])
    /// An assistant turn whose body is already the model's own generation, to
    /// be replayed byte-for-byte with only the turn closer appended. Used by
    /// the history rebuild when the raw generation was stored beside the
    /// trimmed display fields, so splitting/re-rendering cannot move the pin.
    case assistantRaw(String)
    /// A tool RESULT: `[TOOL_RESULTS]content[/TOOL_RESULTS]`.
    ///
    /// `imageCount` is the number of pictures the result carries (a
    /// `view_image` call). The renderer writes one `[IMG]` placeholder per
    /// image FIRST inside the block, AFTER escaping the payload: the
    /// placeholders are structural, so escaping them would leave the engine
    /// with 0 placeholders for N images and the live continuation (which
    /// writes them unescaped) would no longer match the rebuilt prompt.
    case toolResult(String, imageCount: Int = 0)

    public var role: String {
        switch self {
        case .system: return "system"
        case .user: return "user"
        case .assistant, .assistantRaw: return "assistant"
        case .toolResult: return "tool"
        }
    }
}

/// One tool call in an assistant turn: the name and its argument JSON text.
///
/// v15 carries no call id, so the arguments are the whole payload. The text is
/// kept VERBATIM (the model's own spelling) rather than re-encoded from a
/// parsed dictionary: a re-encode would sort keys and re-spell floats, and the
/// pinned prompt would stop matching the generation it came from.
nonisolated public struct NemoChonkToolCall: Sendable, Equatable {
    public let name: String
    public let argumentsJSON: String

    public init(name: String, argumentsJSON: String) {
        self.name = name
        self.argumentsJSON = argumentsJSON
    }
}

/// A tool declaration, as the `[AVAILABLE_TOOLS]` JSON carries it.
nonisolated public struct NemoChonkToolDeclaration: Sendable, Equatable {
    public let name: String
    public let description: String
    /// The JSON Schema object, as JSON text (kept verbatim so the declaration
    /// renders the way the caller wrote it).
    public let parametersJSON: String

    public init(name: String, description: String, parametersJSON: String) {
        self.name = name
        self.description = description
        self.parametersJSON = parametersJSON
    }

    /// Builds a declaration from the app's `ToolDefinition`, encoding the
    /// parameters with Python's `json.dumps` spelling.
    public init(_ definition: ToolDefinition) {
        self.name = definition.function.name
        self.description = definition.function.description
        // `parameters` is `[String: AnyCodable]`: the values have to be unwrapped
        // before `MCPJSONValue` sees them, or every one of them falls through
        // to `.string(String(describing:))` and the schema reads
        // `"AnyCodable(value: ...)"` (the same rule Inkling 2's declaration
        // applies).
        let parameters = definition.function.parameters.mapValues {
            MCPJSONValue(any: $0.value)
        }
        self.parametersJSON = NemoChonkPrompt.pythonJSON(.object(parameters))
    }

    /// From an OpenAI-route tool: the schema arrives as raw JSON text, which is
    /// re-parsed here so the template's `json.dumps` sees the client's own
    /// object rather than a string containing it.
    init(_ tool: OpenAIChatRequest.Tool) {
        let parameters: MCPJSONValue
        if let data = tool.function.parametersData,
           let parsed = MCPJSONValue(data: data) {
            parameters = parsed
        } else {
            parameters = .object([:])
        }
        self.init(
            name: tool.function.name,
            description: tool.function.description ?? "",
            parametersJSON: NemoChonkPrompt.pythonJSON(parameters)
        )
    }

    /// From an Anthropic-route tool, whose input schema is the same raw JSON.
    init(_ tool: AnthropicMessagesRequest.Tool) {
        let parameters: MCPJSONValue
        if let data = tool.inputSchemaData,
           let parsed = MCPJSONValue(data: data) {
            parameters = parsed
        } else {
            parameters = .object([:])
        }
        self.init(
            name: tool.name,
            description: tool.description ?? "",
            parametersJSON: NemoChonkPrompt.pythonJSON(parameters)
        )
    }
}

// MARK: - Errors

nonisolated public enum NemoChonkPromptError: Error, Equatable, CustomStringConvertible {
    case emptyToolName
    case invalidArgumentsJSON(String)
    /// A tool NAME that spells one of this family's marker literals. A name is
    /// matched against the executor's registry exactly, so it cannot be
    /// neutralized the way a description is: it is refused by name instead.
    case markerInToolName(String)

    public var description: String {
        switch self {
        case .emptyToolName:
            return "a NemoChonk tool call must name a tool"
        case .invalidArgumentsJSON(let text):
            return "NemoChonk tool arguments are not valid JSON: \(text)"
        case .markerInToolName(let name):
            return "a NemoChonk tool name may not spell a prompt marker: \(name)"
        }
    }
}

// MARK: - Renderer

nonisolated public struct NemoChonkPrompt: Sendable {

    public let markers: NemoChonkPromptMarkers

    public init(markers: NemoChonkPromptMarkers = .familyDefault) {
        self.markers = markers
    }

    /// Renders a conversation exactly as the v15 template does.
    ///
    /// `effort` is one of low/high/max (nil means the template's default,
    /// high). `tools` are declarations, rendered as the `[AVAILABLE_TOOLS]`
    /// block after the system prompt and before the model settings.
    public func render(
        turns: [NemoChonkTurn], effort: NemoChonkEffort? = nil,
        tools: [NemoChonkToolDeclaration] = []
    ) throws -> String {
        let resolved = effort ?? NemoChonkEffort.defaultValue
        var output = markers.beginOfText
        var systemEmitted = false
        var toolsEmitted = false
        var settingsEmitted = false
        for turn in turns {
            switch turn {
            case .system(let text):
                // The system prompt is a header block, before the tools and the
                // settings; a second system turn is appended to the first,
                // inside the same block, so the model sees one system prompt.
                //
                // NOT escaped, for the same reason DeepSeek V4.1's renderer
                // leaves its system body alone: the harness's own tool
                // instructions (`NemoChonkToolDialect.instructions()`) spell a
                // worked `[TOOL_CALLS]name[ARGS]{...}` example that the model
                // is meant to read as the markers themselves.
                if !systemEmitted && !toolsEmitted && !settingsEmitted {
                    output += markers.beginSystem + text + markers.endSystem
                    systemEmitted = true
                } else if systemEmitted, output.hasSuffix(markers.endSystem) {
                    // Still the header block: append to the first system turn
                    // inside the same block, so the model sees one system prompt.
                    let end = markers.endSystem
                    output.removeLast(end.count)
                    output += text + end
                } else {
                    // A system turn arriving after the conversation has begun
                    // (or after the tools/settings blocks): it is a system
                    // message of its own, so frame it and neutralize its markers
                    // -- appending it raw let a marker in it forge a turn and
                    // dropped the `[SYSTEM_PROMPT]` frame.
                    output += markers.beginSystem
                        + escaped(text, includingImagePlaceholder: true)
                        + markers.endSystem
                }
            case .user, .assistant, .assistantRaw, .toolResult:
                if !toolsEmitted {
                    if !tools.isEmpty { output += try toolDeclarationBlock(tools) }
                    toolsEmitted = true
                }
                if !settingsEmitted {
                    output += settingsBlock(resolved)
                    settingsEmitted = true
                }
                output += try render(turn: turn)
            }
        }
        if !toolsEmitted && !tools.isEmpty { output += try toolDeclarationBlock(tools) }
        if !settingsEmitted { output += settingsBlock(resolved) }
        return output
    }

    /// `[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]` — Python's
    /// `json.dumps` spelling, with a space after the colon.
    public func settingsBlock(_ effort: NemoChonkEffort) -> String {
        markers.beginModelSettings
            + "{\"reasoning_effort\": \"\(effort.rawValue)\"}"
            + markers.endModelSettings
    }

    /// `[AVAILABLE_TOOLS][{...}][/AVAILABLE_TOOLS]` — a JSON array of
    /// `{"type": "function", "function": {"name": ..., "description": ...,
    /// "parameters": ...}}`, Python `json.dumps` spelling.
    ///
    /// The declaration's strings are somebody else's bytes too: a tool
    /// description or a schema string can come from an MCP server or an API
    /// client, and the tekken tokenizer special-tokenizes `[INST]`,
    /// `[TOOL_CALLS]name[ARGS]{...}` or `</s>` ANYWHERE in the prompt. A
    /// marker inside the declaration would forge a turn boundary or a call
    /// inside the `[AVAILABLE_TOOLS]` block. Every string the declaration
    /// carries -- the description, every schema string VALUE and every schema
    /// object KEY -- is therefore neutralized the same way `escaped(_:)`
    /// neutralizes a user turn's: a zero-width no-break space after the first
    /// character breaks the exact special-token spelling while the visible
    /// text is unchanged. The JSON stays valid JSON -- the BOM is a legal JSON
    /// string character -- and the parsed value is the tool's own description.
    ///
    /// `[IMG]` is neutralized too: a literal placeholder in client or MCP tool
    /// metadata would tokenize to the image id (10) and the engine's
    /// placeholder-count check would then refuse EVERY turn (or, if the counts
    /// happened to match, treat it as a placeholder).
    public func toolDeclarationBlock(_ tools: [NemoChonkToolDeclaration]) throws -> String {
        var entries: [String] = []
        for tool in tools {
            guard !tool.name.isEmpty else { throw NemoChonkPromptError.emptyToolName }
            // A NAME is matched against the executor's registry exactly, so it
            // cannot be neutralized: a name that spells a marker is refused.
            // `includingImagePlaceholder` is true here too: `[IMG]` in a name
            // is a literal that would tokenize to the image id and make the
            // engine's placeholder-count check refuse every turn.
            let safeName = escaped(tool.name, includingImagePlaceholder: true)
            guard safeName == tool.name else {
                throw NemoChonkPromptError.markerInToolName(tool.name)
            }
            let name = NemoChonkPrompt.pythonQuoted(tool.name)
            let description = NemoChonkPrompt.pythonQuoted(
                escaped(tool.description, includingImagePlaceholder: true)
            )
            // `parametersJSON` is emitted as the caller wrote it, so its
            // STRING VALUES are neutralized in place: parse, walk the value,
            // re-encode with the same Python spelling. A schema that does not
            // parse is refused by name rather than emitted verbatim.
            let parameters = try neutralizedSchemaJSON(tool.parametersJSON)
            entries.append(
                "{\"type\": \"function\", \"function\": {\"name\": \(name), "
                    + "\"description\": \(description), \"parameters\": \(parameters)}}"
            )
        }
        return markers.beginTools + "[" + entries.joined(separator: ", ") + "]" + markers.endTools
    }

    /// Rewrites the v15 `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]` block of an
    /// already-rendered prompt against the current tool list.
    ///
    /// A live `tools_load`/`tools_unload` changes the registry mid-run: the
    /// harness rewrites its own `<tools>` section, and this is the family's
    /// own declaration block so the two surfaces cannot disagree for the rest
    /// of the run. The block is searched only in the header (before the first
    /// `[MODEL_SETTINGS]` or `[INST]`), so a conversation that quotes the
    /// marker cannot be rewritten. Returns nil when the declarations are
    /// refused or when there is no place to put the block.
    public func refreshingToolDeclarationBlock(
        in prompt: String, tools: [NemoChonkToolDeclaration]
    ) -> String? {
        let block: String
        do {
            block = tools.isEmpty ? "" : try toolDeclarationBlock(tools)
        } catch {
            return nil
        }
        let settings = prompt.range(of: markers.beginModelSettings)
        let inst = prompt.range(of: markers.beginInst)
        let headerEnd = settings?.lowerBound ?? inst?.lowerBound ?? prompt.endIndex
        if let begin = prompt.range(of: markers.beginTools),
           let end = prompt.range(of: markers.endTools, range: begin.upperBound..<prompt.endIndex),
           end.upperBound <= headerEnd {
            var output = prompt
            output.replaceSubrange(begin.lowerBound..<end.upperBound, with: block)
            return output
        }
        guard !block.isEmpty else { return prompt }
        guard let settings else { return nil }
        var output = prompt
        output.insert(contentsOf: block, at: settings.lowerBound)
        return output
    }

    /// `parametersJSON` with every string value's marker literals neutralized.
    ///
    /// Emitted VERBATIM when it carries no marker literal, so a caller's own
    /// spelling (key order, number lexemes) is byte-identical to what it wrote
    /// -- the goldens and the prompt digest do not move. Only a schema that
    /// actually spells a marker is re-encoded, in the Python `json.dumps`
    /// spelling the template uses.
    ///
    /// A schema that is not a JSON object is refused rather than passed
    /// through: the declaration is a JSON array, and a malformed schema would
    /// break the block for every tool after it.
    func neutralizedSchemaJSON(_ text: String) throws -> String {
        guard let data = text.data(using: .utf8),
              let parsed = MCPJSONValue(data: data),
              case .object = parsed else {
            throw NemoChonkPromptError.invalidArgumentsJSON(text)
        }
        let neutralizedValue = neutralized(parsed)
        let reencoded = NemoChonkPrompt.pythonJSON(neutralizedValue)
        return reencoded == NemoChonkPrompt.pythonJSON(parsed) ? text : reencoded
    }

    /// A `MCPJSONValue` with every string's marker literals neutralized --
    /// VALUES and object KEYS alike.
    ///
    /// `pythonJSON` writes an object's keys verbatim, so a schema property
    /// named `[/INST]` or `[TOOL_CALLS]` used to survive into
    /// `[AVAILABLE_TOOLS]` and be special-tokenized: a property name is
    /// somebody else's bytes just as a description is. A key that spells a
    /// marker is neutralized the same way (the BOM after the first character),
    /// so the JSON stays valid and the visible name is unchanged.
    private func neutralized(_ value: MCPJSONValue) -> MCPJSONValue {
        switch value {
        case .string(let text): return .string(escaped(text, includingImagePlaceholder: true))
        case .array(let items): return .array(items.map(neutralized))
        case .object(let fields):
            return .object(Dictionary(
                fields.map { (escaped($0.key, includingImagePlaceholder: true), neutralized($0.value)) },
                uniquingKeysWith: { first, _ in first }
            ))
        case .null, .bool, .int, .double:
            return value
        }
    }

    /// One turn.
    ///
    /// The text of a user or tool-result turn is somebody else's bytes, so its
    /// marker literals are neutralized by `escaped(_:)`: the tekken tokenizer
    /// special-tokenizes `[INST]`, `[TOOL_CALLS]`, `</s>` and the rest ANYWHERE
    /// in the prompt, so a user message or a file that spells one would
    /// otherwise forge a turn boundary or a tool call.
    ///
    /// An assistant turn keeps its own STRUCTURAL markers (`[THINK]`,
    /// `[/THINK]`, `[TOOL_CALLS]`, `[ARGS]`, a trailing `</s>`) while literal
    /// marker spellings inside its text and reasoning are neutralized too:
    /// history replay re-tokenizes the rendered string, so a literal `[IMG]` in
    /// an earlier answer otherwise becomes token id 10 and the engine's
    /// placeholder-count check refuses every later turn. A call's argument JSON
    /// is the model's own bytes and keeps its markers (only the image markers
    /// are neutralized there). A generation with no literal marker is
    /// byte-for-byte unchanged.
    ///
    /// The system turn is the harness's own prompt, whose worked tool example
    /// spells the markers on purpose, so it is written verbatim; untrusted
    /// segments that enter it (client system text, tool metadata, skills,
    /// compaction, a workspace path) are neutralized by their own producers
    /// with `escaped(_:includingImagePlaceholder:)` before they are joined.
    public func render(turn: NemoChonkTurn) throws -> String {
        switch turn {
        case .system(let text):
            return markers.beginSystem + text + markers.endSystem
        case .user(let text):
            return markers.beginInst + escaped(text) + markers.endInst
        case .assistant(let reasoning, let content, let calls):
            var output = ""
            if let reasoning, !reasoning.isEmpty {
                output += markers.beginThink
                    + escaped(reasoning, includingImagePlaceholder: true) + markers.endThink
            }
            if let content, !content.isEmpty {
                output += escaped(content, includingImagePlaceholder: true)
            }
            for call in calls {
                guard !call.name.isEmpty else { throw NemoChonkPromptError.emptyToolName }
                output += markers.toolCalls
                    + escaped(call.name, includingImagePlaceholder: true)
                    + markers.args
                    // The argument JSON is the model's own bytes (the history
                    // replay contract): only the image markers are neutralized,
                    // because those can never be structural in an assistant's
                    // arguments and a literal one would trip the engine's
                    // placeholder-count check on every later turn.
                    + escapedImageMarkers(call.argumentsJSON)
            }
            // A completed assistant turn ends with EOS, with no space.
            return output + markers.endOfText
        case .assistantRaw(let raw):
            // The model's own bytes with its structural markers kept and any
            // literal marker inside them neutralized, closed exactly once: the
            // runner strips the EOS from the raw generation it returns, so the
            // closer is added here; a caller that kept one already must not get
            // a second.
            let neutralized = NemoChonkReply.neutralizingLiteralMarkers(
                in: raw, markers: markers
            )
            // Trailing whitespace after the closer is allowed (the same rule
            // the walker's own trailing check uses), so a raw generation
            // ending "</s>   " does not get a second closer.
            return NemoChonkReply.endsWithEndOfText(
                neutralized[...], markers: markers
            )
                ? neutralized
                : neutralized + markers.endOfText
        case .toolResult(let content, let imageCount):
            // The payload is somebody else's bytes, so every image marker in
            // it is neutralized: a `file_read` of a file that spells `[IMG]`
            // must not become the image token id. The turn's OWN placeholders
            // are written after the escaping, from the count, so they stay
            // structural -- the same order the live continuation
            // (`NemoChonkToolDialect.resultTurn`) writes them in.
            let placeholders = imageCount > 0
                ? String(
                    repeating: NemoChonkVisionMarkers.familyDefault.imagePlaceholder,
                    count: imageCount
                )
                : ""
            return markers.beginToolResults
                + placeholders
                + escaped(content, includingImagePlaceholder: true)
                + markers.endToolResults
        }
    }

    /// Neutralizes this family's marker literals in text whose author is not
    /// the model, so a marker cannot forge a turn boundary, a tool call or a
    /// reasoning block.
    ///
    /// The same rule DeepSeek V4.1's and Inkling 2's renderers apply: a
    /// zero-width no-break space after the first character keeps the visible
    /// text intact while breaking the exact special-token spelling the
    /// tokenizer matches.
    ///
    /// Every marker in `NemoChonkPromptMarkers`, plus the image break/end
    /// markers, longest first, so a marker that is a prefix of another cannot
    /// shorten the match. The `[IMG]` placeholder itself is left alone unless
    /// `includingImagePlaceholder` is true, because a user turn carries its
    /// attachments as literal `[IMG]` markers that the engine expands -- the
    /// same exception DeepSeek V4.1's `escaped` documents for its own
    /// placeholder. A literal `[IMG]` in a user message therefore still counts
    /// as a placeholder, and the engine's count check refuses it in BOTH
    /// branches: a prompt with images must carry exactly one placeholder per
    /// image, and a prompt with none must carry zero (a zero-image prompt with
    /// a literal `[IMG]` used to run as an image token with no tower rows).
    public func escaped(
        _ text: String, includingImagePlaceholder: Bool = false
    ) -> String {
        guard !text.isEmpty else { return text }
        var literals = [
            markers.beginOfText, markers.endOfText,
            markers.beginInst, markers.endInst,
            markers.beginSystem, markers.endSystem,
            markers.beginTools, markers.endTools,
            markers.beginToolResults, markers.endToolResults,
            markers.toolCalls, markers.args,
            markers.beginThink, markers.endThink,
            markers.beginModelSettings, markers.endModelSettings,
            NemoChonkVisionMarkers.familyDefault.imageBreakToken,
            NemoChonkVisionMarkers.familyDefault.imageEndToken,
        ] + NemoChonkPromptMarkers.additionalSpecialTokens.map(\.token)
        if includingImagePlaceholder {
            literals.append(NemoChonkVisionMarkers.familyDefault.imagePlaceholder)
        }
        literals = literals.filter { !$0.isEmpty }.sorted { $0.count > $1.count }
        var out = text
        for literal in literals {
            guard let first = literal.first else { continue }
            out = out.replacingOccurrences(
                of: literal,
                with: String(first) + "\u{FEFF}" + String(literal.dropFirst())
            )
        }
        // The checkpoint's 972 `<SPECIAL_n>` placeholder tokens are specials
        // too (tekken scans them so `encode(decode([20])) == [20]`), and the
        // literal list cannot enumerate them: break the prefix instead.
        if out.contains("<SPECIAL_") {
            out = out.replacingOccurrences(
                of: "<SPECIAL_", with: "<\u{FEFF}SPECIAL_"
            )
        }
        return out
    }

    /// Neutralizes only this family's image markers (`[IMG]`, `[IMG_BREAK]`,
    /// `[IMG_END]`).
    ///
    /// Used for tool-call argument JSON, where the other markers are the
    /// model's own bytes and must round-trip: a `[THINK]` inside a JSON
    /// argument is data, while a literal `[IMG]` anywhere in the prompt is
    /// counted by the engine's placeholder check and would make every later
    /// turn refuse.
    public func escapedImageMarkers(_ text: String) -> String {
        guard !text.isEmpty else { return text }
        let literals = [
            NemoChonkVisionMarkers.familyDefault.imagePlaceholder,
            NemoChonkVisionMarkers.familyDefault.imageBreakToken,
            NemoChonkVisionMarkers.familyDefault.imageEndToken,
        ].filter { !$0.isEmpty }.sorted { $0.count > $1.count }
        var out = text
        for literal in literals {
            guard let first = literal.first else { continue }
            out = out.replacingOccurrences(
                of: literal,
                with: String(first) + "\u{FEFF}" + String(literal.dropFirst())
            )
        }
        return out
    }
}

// MARK: - Python JSON spelling

nonisolated extension NemoChonkPrompt {

    /// Python's `json.dumps` default separators: `", "` and `": "`, keys sorted
    /// by codepoint (which is what `json.dumps(sort_keys=True)` does; the
    /// template's `tojson` sorts).
    public static func pythonJSON(_ value: MCPJSONValue) -> String {
        switch value {
        case .null: return "null"
        case .bool(let flag): return flag ? "true" : "false"
        case .int(let number): return String(number)
        case .double(let number): return pythonFloat(number)
        case .string(let text): return pythonQuoted(text)
        case .array(let items):
            return "[" + items.map(pythonJSON).joined(separator: ", ") + "]"
        case .object(let fields):
            let keys = fields.keys.sorted { left, right in
                left.unicodeScalars.lexicographicallyPrecedes(right.unicodeScalars) { a, b in
                    a.value < b.value
                }
            }
            return "{" + keys.map { pythonQuoted($0) + ": " + pythonJSON(fields[$0] ?? .null) }
                .joined(separator: ", ") + "}"
        }
    }

    /// Python's `repr` of a float: `3.0` not `3`, and `1e+15` spelled out.
    public static func pythonFloat(_ value: Double) -> String {
        if value.isNaN { return "NaN" }
        if value.isInfinite { return value > 0 ? "Infinity" : "-Infinity" }
        if value == value.rounded() && abs(value) < 1e16 {
            return String(format: "%.1f", value)
        }
        return String(value)
    }

    /// Python's string escaping with `ensure_ascii=False`.
    public static func pythonQuoted(_ text: String) -> String {
        var output = "\""
        for scalar in text.unicodeScalars {
            switch scalar {
            case "\"": output += "\\\""
            case "\\": output += "\\\\"
            case "\n": output += "\\n"
            case "\r": output += "\\r"
            case "\t": output += "\\t"
            case "\u{08}": output += "\\b"
            case "\u{0C}": output += "\\f"
            default:
                if scalar.value < 0x20 {
                    output += String(format: "\\u%04x", scalar.value)
                } else {
                    output.unicodeScalars.append(scalar)
                }
            }
        }
        return output + "\""
    }
}
