//
//  Inkling2Prompt.swift
//  DynaMoE
//
//  The prompt dialect: how a conversation is serialized for Inkling 2 Mini.
//
//  This is not ChatML and not any other family's template. The checkpoint's
//  `chat_template.jinja` is a sequence of ROLE markers followed by TYPED CONTENT
//  blocks:
//
//      <|message_system|><|content_text|>...<|end_message|>
//      <|message_user|><|content_text|>...<|end_message|>
//      <|message_model|><|content_thinking|>...<|end_message|>
//      <|message_model|><|content_text|>...<|end_message|><|content_model_end_sampling|>
//
//  with two rules that are easy to miss and are pinned by goldens:
//
//    * A reasoning-effort line is emitted as its own SYSTEM message right
//      before the first non-system message -- not at the head of the prompt,
//      and not appended at the end. Its text is `Thinking effort level: X`
//      where X is `0` for 0.0 and the decimal otherwise (Python's `str` of the
//      float, which is what the template interpolates).
//    * A completed assistant turn ends with `<|content_model_end_sampling|>`
//      AFTER its content blocks, and that same token is the EOS. The template's
//      `{% generation %}` span covers exactly the assistant's own blocks, so a
//      training mask and a live turn agree about where the model's text is.
//
//  There is no assistant prefix: the template ends after the last non-assistant
//  message, so generation begins immediately after that message's
//  `<|end_message|>`.
//
//  Every marker literal is spelled from the tokenizer's own added-token names
//  (`<|message_user|>` and friends) rather than retyped from a rendered view:
//  AGENTS.md's "reading files safely" rule exists because a renderer can strip
//  a tag and silently yield ASCII that looks right and tokenizes wrong.
//
//  Tool declarations, call parsing and canonical replay are Phase 4. This file
//  renders the text path (system / user / assistant / named tool result), which
//  is what a plain chat turn and a history replay need.
//

import Foundation

// MARK: - Markers

nonisolated public struct Inkling2PromptMarkers: Sendable, Equatable {
    public let system: String
    public let user: String
    public let model: String
    public let tool: String
    public let contentText: String
    public let contentImage: String
    public let contentThinking: String
    public let contentModelEndSampling: String
    public let endMessage: String
    public let beginOfText: String
    /// The image placeholder token, `<|unused_200054|>`.
    public let imagePlaceholder: String
    /// Tool-call content types (rendered by the Phase 4 dialect).
    public let contentInvokeToolJSON: String
    public let contentInvokeToolText: String
    public let contentXML: String
    public let contentToolError: String

    /// The checkpoint's own added-token spellings, in its own order.
    public static let familyDefault = Inkling2PromptMarkers(
        system: "<|message_system|>",
        user: "<|message_user|>",
        model: "<|message_model|>",
        tool: "<|message_tool|>",
        contentText: "<|content_text|>",
        contentImage: "<|content_image|>",
        contentThinking: "<|content_thinking|>",
        contentModelEndSampling: "<|content_model_end_sampling|>",
        endMessage: "<|end_message|>",
        beginOfText: "<|begin_of_text|>",
        imagePlaceholder: "<|unused_200054|>",
        contentInvokeToolJSON: "<|content_invoke_tool_json|>",
        contentInvokeToolText: "<|content_invoke_tool_text|>",
        contentXML: "<|content_xml|>",
        contentToolError: "<|content_tool_error|>"
    )
}

// MARK: - Effort

/// The reasoning-effort vocabulary the checkpoint's template understands.
///
/// `none` is 0.0, `minimal` 0.1, `low` 0.2, `medium` 0.7, `high` 0.9, `xhigh`
/// and `max` 0.99; the default is 0.9. A numeric effort is accepted in
/// [0.0, 0.99]. This is not DeepSeek's 1...100 graded budget and must not be
/// forced into it.
nonisolated public enum Inkling2Effort: Sendable, Equatable {
    public static let defaultValue: Float = 0.9
    public static let range: ClosedRange<Float> = 0.0...0.99

    /// The template's own map, in its own order.
    public static let named: [(name: String, value: Float)] = [
        ("none", 0.0), ("minimal", 0.1), ("low", 0.2), ("medium", 0.7),
        ("high", 0.9), ("xhigh", 0.99), ("max", 0.99)
    ]

    public static func value(for name: String) -> Float? {
        let key = name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return named.first { $0.name == key }?.value
    }

    /// Clamps nothing: a value outside the range is refused, the way the
    /// template raises.
    public static func validate(_ value: Float) throws -> Float {
        guard value.isFinite, range.contains(value) else {
            throw Inkling2PromptError.effortOutOfRange(value)
        }
        return value
    }

    /// How the template interpolates the number: `0` for exactly zero, the
    /// shortest decimal otherwise, as Python's `str` of the float prints it.
    ///
    /// The template's value is a Python float (a DOUBLE), so its text is
    /// `repr` of a double, not Swift's description of a Float. Widening this
    /// Float first is NOT that double: `Double(0.9 as Float)` is
    /// 0.8999999761581421, and formatting it would print that where the
    /// template prints "0.9". What the Float can name is the shortest decimal
    /// it round-trips to, so that decimal is parsed back as a double and
    /// handed to `pythonFloat`, this file's one Python-repr implementation.
    public static func rendered(_ value: Float) -> String {
        if value == 0 { return "0" }
        let shortest = String(describing: value)
        return Inkling2RawJSON.pythonFloat(Double(shortest) ?? Double(value))
    }
}

// MARK: - Tool declarations

/// One tool the model may call, as the template's `tool_declare` message
/// carries it.
///
/// The template accepts either a bare function or an OpenAI-style wrapper and
/// normalizes both to the same four keys, so this is the normalized form: what
/// a caller has is a name, a description and a JSON-schema parameter object.
nonisolated public struct Inkling2ToolDeclaration: Sendable, Equatable {
    public let name: String
    public let description: String
    /// The parameters as a JSON schema object, already in JSON-value form.
    public let parameters: [String: MCPJSONValue]
    /// `function` unless the caller says otherwise; the template defaults it.
    public let type: String

    public init(
        name: String,
        description: String = "",
        parameters: [String: MCPJSONValue] = [:],
        type: String = "function"
    ) {
        self.name = name
        self.description = description
        self.parameters = parameters
        self.type = type
    }

    /// From the app's own tool definition, whose parameters are `AnyCodable`.
    public init(_ definition: ToolDefinition) {
        self.name = definition.function.name
        self.description = definition.function.description
        self.parameters = definition.function.parameters.mapValues {
            MCPJSONValue(any: $0.value)
        }
        self.type = definition.type
    }

    /// From an OpenAI-route tool: the schema arrives as raw JSON text, which is
    /// re-parsed here so the template's `tojson` sees the client's own object
    /// rather than a string containing it.
    init(_ tool: OpenAIChatRequest.Tool) {
        let parameters: [String: MCPJSONValue]
        if let data = tool.function.parametersData,
           let parsed = MCPJSONValue(data: data),
           case .object(let fields) = parsed {
            parameters = fields
        } else {
            parameters = [:]
        }
        self.init(
            name: tool.function.name,
            description: tool.function.description ?? "",
            parameters: parameters,
            type: tool.type ?? "function"
        )
    }

    /// From an Anthropic-route tool, whose input schema is the same raw JSON.
    init(_ tool: AnthropicMessagesRequest.Tool) {
        let parameters: [String: MCPJSONValue]
        if let data = tool.inputSchemaData,
           let parsed = MCPJSONValue(data: data),
           case .object(let fields) = parsed {
            parameters = fields
        } else {
            parameters = [:]
        }
        self.init(name: tool.name, description: tool.description ?? "", parameters: parameters)
    }
}

// MARK: - JSON as the template writes it

/// The subset of JSON the template's `tojson` produces, byte for byte.
///
/// `tojson` in jinja2 is `json.dumps` with `sort_keys=True` and the caller's
/// separators, and markupsafe's wrapper does NOT escape non-ASCII -- so an
/// accented character stays literal while a newline becomes `\n`. Keys sort by
/// codepoint (Python's string comparison), which for valid UTF-8 is byte order.
nonisolated enum Inkling2TemplateJSON {
    /// Codepoint order, which is what Python's `sorted` on `str` does.
    static func keyOrder(_ left: String, _ right: String) -> Bool {
        left.unicodeScalars.lexicographicallyPrecedes(right.unicodeScalars) { a, b in
            a.value < b.value
        }
    }

    /// Compact JSON: `(",", ":")` separators, object keys sorted.
    static func compact(_ value: MCPJSONValue) -> String {
        switch value {
        case .null: return "null"
        case .bool(let flag): return flag ? "true" : "false"
        case .int(let number): return String(number)
        // Python prints a float with `repr`, and Swift's own description is NOT
        // it above 1e15: `String(describing: 1e15)` is "1e+15" where Python's
        // repr is "1000000000000000.0", so a large integral argument re-encoded
        // here spelled a different number than the template writes and a
        // re-rendered turn could not round-trip. `pythonFloat` is this file's one
        // implementation of those rules, and `pythonJSON` uses it too.
        case .double(let number): return Inkling2RawJSON.pythonFloat(number)
        case .string(let text): return quoted(text)
        case .array(let items): return "[" + items.map(compact).joined(separator: ",") + "]"
        case .object(let fields):
            let keys = fields.keys.sorted(by: keyOrder)
            return "{" + keys.map { quoted($0) + ":" + compact(fields[$0] ?? .null) }
                .joined(separator: ",") + "}"
        }
    }

    /// Python's string escaping with `ensure_ascii=False`: quote, backslash, the
    /// five short control escapes, `\u00XX` for the rest below 0x20, and every
    /// other scalar literal.
    static func quoted(_ text: String) -> String {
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

    /// The template's `args` object for a call payload whose text is known.
    ///
    /// Two shapes reach here, and both are the model's own text. `wrapped` says
    /// WHICH one the caller holds, because the payload cannot say it:
    ///
    /// * `true` -- the template's wrapper `{"name":…,"args":{…}}`, which is what
    ///   the dialect's parser reads after the invoke marker, and
    /// * `false` -- the BARE args object `{…}`, which is what a caller holding a
    ///   parsed call's `rawArguments` has (the subagent backend's wire call, the
    ///   renderer replaying a stored turn).
    ///
    /// Inferring it from the keys (`args` and `name` both present) is not a
    /// harmless heuristic: a tool whose own parameters include `name` and `args`
    /// rendered THAT value as the whole call and dropped every sibling argument.
    ///
    /// The template sorts only the TOP level (`args | dictsort`) and writes
    /// each value with `tojson(separators=(",", ":"))`, whose default is
    /// `sort_keys=false`: a nested object keeps the order the model wrote and a
    /// float keeps its spelling (`3.0` is not `3`). Re-encoding the parsed
    /// arguments cannot reproduce either -- a Swift dictionary has no order and
    /// an integral double decodes as an Int -- so the payload is re-read with
    /// its own order and number lexemes kept, and only the top level is
    /// re-sorted.
    static func callArguments(fromPayload payload: String, wrapped: Bool) -> String? {
        guard case .object(let members)? = Inkling2RawJSON.parse(payload[...]) else { return nil }
        let fields: [Inkling2RawJSON.Member]
        if wrapped {
            guard case .object(let inner)? = members.first(where: { $0.key == "args" })?.value
            else { return nil }
            fields = inner
        } else {
            fields = members
        }
        let sorted = fields.sorted { keyOrder($0.key, $1.key) }
        return "{" + sorted.map { quoted($0.key) + ":" + Inkling2RawJSON.pythonJSON($0.value) }
            .joined(separator: ",") + "}"
    }
}

// MARK: - Raw JSON

/// A JSON value that remembers the text it was parsed from: object members in
/// their written order and every number's own lexeme.
///
/// `MCPJSONValue` is what the rest of the app wants -- a Swift dictionary and a
/// collapsed number -- and it is exactly what a template re-render cannot use,
/// because Python's `json.dumps` keeps a dict's insertion order and prints a
/// float as a float. This type exists only to carry a tool-call payload back
/// out the way the checkpoint's template would have written it.
nonisolated indirect enum Inkling2RawJSON {
    case null
    case bool(Bool)
    case number(String)
    case string(String)
    case array([Inkling2RawJSON])
    case object([Member])

    struct Member {
        let key: String
        let value: Inkling2RawJSON
    }

    /// One JSON value, or nil when the text is not exactly one.
    ///
    /// Whitespace between tokens is skipped and everything else is strict:
    /// this reads text the model wrote, and a lenient parse of a truncated
    /// payload would carry a half-written object into a prompt.
    static func parse(_ text: Substring) -> Inkling2RawJSON? {
        var cursor = text.startIndex
        func skipSpace() {
            while cursor < text.endIndex, " \t\n\r".contains(text[cursor]) {
                cursor = text.index(after: cursor)
            }
        }
        func parseString() -> String? {
            guard cursor < text.endIndex, text[cursor] == "\"" else { return nil }
            cursor = text.index(after: cursor)
            var output = ""
            while cursor < text.endIndex {
                let character = text[cursor]
                cursor = text.index(after: cursor)
                if character == "\"" { return output }
                guard character == "\\" else {
                    output.append(character)
                    continue
                }
                guard cursor < text.endIndex else { return nil }
                let escape = text[cursor]
                cursor = text.index(after: cursor)
                switch escape {
                case "\"": output.append("\"")
                case "\\": output.append("\\")
                case "/": output.append("/")
                case "b": output.append("\u{08}")
                case "f": output.append("\u{0C}")
                case "n": output.append("\n")
                case "r": output.append("\r")
                case "t": output.append("\t")
                case "u":
                    func hex4() -> UInt32? {
                        let hexEnd = text.index(cursor, offsetBy: 4, limitedBy: text.endIndex)
                        guard let hexEnd, let code = UInt32(text[cursor..<hexEnd], radix: 16)
                        else { return nil }
                        cursor = hexEnd
                        return code
                    }
                    guard let code = hex4() else { return nil }
                    if code >= 0xD800, code <= 0xDBFF {
                        // An astral scalar is written as a surrogate PAIR;
                        // a lone surrogate is not a Swift scalar, so the
                        // caller falls back to its own re-encode.
                        guard cursor < text.endIndex, text[cursor] == "\\" else { return nil }
                        cursor = text.index(after: cursor)
                        guard cursor < text.endIndex, text[cursor] == "u" else { return nil }
                        cursor = text.index(after: cursor)
                        guard let low = hex4(), low >= 0xDC00, low <= 0xDFFF else { return nil }
                        let combined = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                        guard let scalar = Unicode.Scalar(combined) else { return nil }
                        output.unicodeScalars.append(scalar)
                    } else {
                        guard let scalar = Unicode.Scalar(code) else { return nil }
                        output.unicodeScalars.append(scalar)
                    }
                default: return nil
                }
            }
            return nil
        }
        func parseValue(depth: Int = 0) -> Inkling2RawJSON? {
            // A payload a client controls nests, and this walk is recursive:
            // past this depth the caller falls back to its own re-encode
            // rather than the process running out of stack.
            guard depth < 256 else { return nil }
            skipSpace()
            guard cursor < text.endIndex else { return nil }
            switch text[cursor] {
            case "\"": return parseString().map { .string($0) }
            case "{":
                cursor = text.index(after: cursor)
                var members: [Member] = []
                skipSpace()
                if cursor < text.endIndex, text[cursor] == "}" {
                    cursor = text.index(after: cursor)
                    return .object(members)
                }
                while true {
                    skipSpace()
                    guard let key = parseString() else { return nil }
                    skipSpace()
                    guard cursor < text.endIndex, text[cursor] == ":" else { return nil }
                    cursor = text.index(after: cursor)
                    guard let value = parseValue(depth: depth + 1) else { return nil }
                    members.append(Member(key: key, value: value))
                    skipSpace()
                    guard cursor < text.endIndex else { return nil }
                    let separator = text[cursor]
                    cursor = text.index(after: cursor)
                    if separator == "}" { return .object(members) }
                    guard separator == "," else { return nil }
                }
            case "[":
                cursor = text.index(after: cursor)
                var items: [Inkling2RawJSON] = []
                skipSpace()
                if cursor < text.endIndex, text[cursor] == "]" {
                    cursor = text.index(after: cursor)
                    return .array(items)
                }
                while true {
                    guard let value = parseValue(depth: depth + 1) else { return nil }
                    items.append(value)
                    skipSpace()
                    guard cursor < text.endIndex else { return nil }
                    let separator = text[cursor]
                    cursor = text.index(after: cursor)
                    if separator == "]" { return .array(items) }
                    guard separator == "," else { return nil }
                }
            default:
                for literal in ["true", "false", "null"] {
                    if text[cursor...].hasPrefix(literal) {
                        cursor = text.index(cursor, offsetBy: literal.count)
                        switch literal {
                        case "true": return .bool(true)
                        case "false": return .bool(false)
                        default: return .null
                        }
                    }
                }
                // A number: the lexeme is kept as written, because which of
                // `3` and `3.0` it was decides how Python prints it back.
                let start = cursor
                while cursor < text.endIndex,
                      text[cursor].isNumber || "+-.eE".contains(text[cursor]) {
                    cursor = text.index(after: cursor)
                }
                let lexeme = String(text[start..<cursor])
                guard Double(lexeme) != nil else { return nil }
                return .number(lexeme)
            }
        }
        guard let value = parseValue() else { return nil }
        skipSpace()
        return cursor == text.endIndex ? value : nil
    }

    /// Python's `json.dumps` of this value with compact separators: object
    /// order as written, numbers as Python prints them.
    static func pythonJSON(_ value: Inkling2RawJSON) -> String {
        switch value {
        case .null: return "null"
        case .bool(let flag): return flag ? "true" : "false"
        case .number(let lexeme): return pythonNumber(lexeme)
        case .string(let text): return Inkling2TemplateJSON.quoted(text)
        case .array(let items):
            return "[" + items.map(pythonJSON).joined(separator: ",") + "]"
        case .object(let members):
            return "{" + members.map {
                Inkling2TemplateJSON.quoted($0.key) + ":" + pythonJSON($0.value)
            }.joined(separator: ",") + "}"
        }
    }

    /// One JSON number as Python prints the value it parsed to: an integer
    /// literal is an `int` (printed exactly), anything with a fraction or an
    /// exponent is a `float` (printed by `repr`).
    static func pythonNumber(_ lexeme: String) -> String {
        let isFloat = lexeme.contains { $0 == "." || $0 == "e" || $0 == "E" }
        guard isFloat, let value = Double(lexeme) else {
            // `-0` is the integer zero in Python, and JSON has no other
            // spelling an int would normalize.
            return lexeme == "-0" ? "0" : lexeme
        }
        return pythonFloat(value)
    }

    /// Python's `repr` of a float, which is what `json.dumps` writes.
    ///
    /// Rules that differ from Swift's own description: a fixed form until the
    /// decimal exponent reaches 16 (so `1e10` prints `10000000000.0`), an
    /// always-signed two-digit exponent past that, and an integral value in
    /// fixed form keeps its `.0`.
    static func pythonFloat(_ value: Double) -> String {
        if value.isNaN { return "NaN" }
        if value.isInfinite { return value < 0 ? "-Infinity" : "Infinity" }
        // The shortest `%g` that round-trips, which is the same digit string
        // Python's repr uses (both are shortest-round-trip).
        var shortest = ""
        for precision in 1...17 {
            // POSIX locale: a decimal comma would make the round-trip parse
            // read a different number.
            let candidate = String(
                format: "%.\(precision)g", locale: Locale(identifier: "en_US_POSIX"), value
            )
            if Double(candidate) == value {
                shortest = candidate
                break
            }
        }
        if shortest.isEmpty {
            shortest = String(format: "%.17g", locale: Locale(identifier: "en_US_POSIX"), value)
        }
        var sign = ""
        var body = shortest
        if body.hasPrefix("-") {
            sign = "-"
            body.removeFirst()
        }
        // Split into digits and a decimal exponent.
        var digits = ""
        var exponent = 0
        if let e = body.firstIndex(where: { $0 == "e" || $0 == "E" }) {
            digits = String(body[body.startIndex..<e]).replacingOccurrences(of: ".", with: "")
            // `%g`'s exponent is already the leading digit's.
            exponent = Int(body[body.index(after: e)...]) ?? 0
        } else if let dot = body.firstIndex(of: ".") {
            let whole = body[body.startIndex..<dot]
            let fraction = body[body.index(after: dot)...]
            digits = String(whole) + fraction
            exponent = whole.count - 1
        } else {
            digits = body
            exponent = body.count - 1
        }
        while digits.count > 1, digits.hasPrefix("0") {
            digits.removeFirst()
            exponent -= 1
        }
        while digits.count > 1, digits.hasSuffix("0") {
            digits.removeLast()
        }
        if digits == "0" {
            return sign + "0.0"
        }
        if exponent >= -4, exponent < 16 {
            if exponent >= 0 {
                if digits.count <= exponent + 1 {
                    return sign + digits + String(repeating: "0", count: exponent + 1 - digits.count) + ".0"
                }
                let split = digits.index(digits.startIndex, offsetBy: exponent + 1)
                return sign + digits[..<split] + "." + digits[split...]
            }
            return sign + "0." + String(repeating: "0", count: -exponent - 1) + digits
        }
        let head = digits.first.map(String.init) ?? "0"
        let tail = String(digits.dropFirst())
        let magnitude = abs(exponent)
        let exponentText = (magnitude < 10 ? "0" : "") + String(magnitude)
        return sign + head + (tail.isEmpty ? "" : "." + tail) + "e" + (exponent < 0 ? "-" : "+")
            + exponentText
    }
}

// MARK: - Errors

nonisolated public enum Inkling2PromptError: Error, Equatable, CustomStringConvertible {
    case effortOutOfRange(Float)
    case unknownRole(String)
    case imageNotSupportedHere(String)
    case invalidImageGrid(rows: Int, columns: Int)
    case emptyToolName

    public var description: String {
        switch self {
        case .effortOutOfRange(let value):
            return "reasoning_effort \(value) must be in 0.0...0.99"
        case .unknownRole(let role):
            return "unknown message role: \(role)"
        case .imageNotSupportedHere(let role):
            return "image content is only supported for user and tool messages, not \(role)"
        case .invalidImageGrid(let rows, let columns):
            return "an image grid of \(rows)x\(columns) cells has no language positions"
        case .emptyToolName:
            return "a tool message must name the tool whose result it carries"
        }
    }
}

// MARK: - Turns

/// One block of a message: the template's typed content.
nonisolated public enum Inkling2ContentPart: Sendable, Equatable {
    case text(String)
    /// An attachment, which the template renders as
    /// `<|content_image|><|unused_200054|>`. The grid is what the marker
    /// expands to after tokenization -- one marker per cell -- so it belongs to
    /// the part rather than to a caller's side array; the tower's rows travel
    /// in the turn plan (`Inkling2ImagePrompt`).
    case image(Inkling2ImageGrid)

    public static func parts(from content: String) -> [Inkling2ContentPart] { [.text(content)] }
}

/// One tool call in a conversation turn: the name and its already-parsed
/// arguments.
///
/// The template refuses a JSON STRING of arguments ("canonicalize upstream"),
/// so the arguments here are a mapping by construction -- a caller holding the
/// model's raw JSON parses it first, and an unparseable call never becomes one
/// of these (which is what keeps a truncated call from being executed).
nonisolated public struct Inkling2ToolCall: Sendable, Equatable {
    public let name: String
    /// The template iterates this with `dictsort`, so insertion order is not
    /// meaningful; `sortedKeys` at encode time is what the golden compares.
    public let arguments: [String: MCPJSONValue]
    /// The payload text this call was parsed from, when it still exists.
    ///
    /// The template re-serializes the arguments with Python's `json`, which
    /// keeps a NESTED object's written order and a float's spelling; neither
    /// survives the parsed form above. A replay that has the original text
    /// therefore renders from it, and a call rebuilt from a record (which has
    /// only typed arguments) falls back to the sorted re-encode.
    public let rawArguments: String?

    /// The WHOLE call block as the model wrote it -- the tool's name, the invoke
    /// marker and the payload, without the surrounding role marker or closer.
    ///
    /// `rawArguments` cannot reproduce a recorded turn: `render` always writes
    /// the wrapper itself (`{"name":…,"args":…}`) and sorts the top level of
    /// `args`, which is the TEMPLATE's rule, while a pin holds the model's RAW
    /// generation. A payload the model wrote as `{"args":{…},"name":…}` or with
    /// an unsorted `args` therefore re-rendered into a different byte string,
    /// and the follow-up's prompt stopped matching its pin at the first
    /// differing argument -- a silent re-prefill of everything after it.
    /// Keeping the block verbatim makes the replay an echo: the turn the model
    /// actually saw is the turn written back.
    public let rawBlock: String?

    public init(
        name: String, arguments: [String: MCPJSONValue], rawArguments: String? = nil,
        rawBlock: String? = nil
    ) {
        self.name = name
        self.arguments = arguments
        self.rawArguments = rawArguments
        self.rawBlock = rawBlock
    }
}

/// One conversation turn, in the shape the template consumes.
nonisolated public enum Inkling2Turn: Sendable, Equatable {
    case system(String)
    case user([Inkling2ContentPart])
    /// An assistant turn. `calls` are rendered after the content blocks, one
    /// `message_model` block each, and the turn's end-of-sampling marker comes
    /// after all of them -- so a call-only turn is one or more call blocks and
    /// then the marker, exactly as the template writes it.
    case assistant(reasoning: String?, content: String?, calls: [Inkling2ToolCall] = [])
    /// A tool RESULT. The template writes the tool's name straight after the
    /// role marker, so the name is part of the turn.
    case tool(name: String, content: [Inkling2ContentPart])

    /// The template's role key, for the error messages that name one.
    public var role: String {
        switch self {
        case .system: return "system"
        case .user: return "user"
        case .assistant: return "assistant"
        case .tool: return "tool"
        }
    }
}

// MARK: - Renderer

nonisolated public struct Inkling2Prompt: Sendable {

    public let markers: Inkling2PromptMarkers

    public init(markers: Inkling2PromptMarkers = .familyDefault) {
        self.markers = markers
    }

    /// Renders a conversation exactly as the checkpoint's template does.
    /// `effort` is the numeric reasoning effort; nil means the template's
    /// default (0.9). `tools` are declarations, rendered as the template's
    /// `tool_declare` system message at the HEAD of the prompt.
    public func render(
        turns: [Inkling2Turn], effort: Float? = nil, tools: [Inkling2ToolDeclaration] = []
    ) throws -> String {
        let resolvedEffort = try Inkling2Effort.validate(effort ?? Inkling2Effort.defaultValue)
        var output = ""
        if !tools.isEmpty { output += try toolDeclarationLine(tools) }
        var effortEmitted = false
        for turn in turns {
            if !effortEmitted && turn.role != "system" {
                output += try effortLine(resolvedEffort)
                effortEmitted = true
            }
            output += try render(turn: turn)
        }
        if !effortEmitted {
            // The template emits the line after the loop when every message was a
            // system message, so a system-only prompt still carries it.
            output += try effortLine(resolvedEffort)
        }
        return output
    }

    /// The tool declarations as the template writes them: one system message
    /// whose text begins `tool_declare`, then the specs as compact JSON with
    /// sorted keys.
    ///
    /// Each spec is `{description, name, parameters, type}` with the template's
    /// defaults -- an absent description is `""` and absent parameters are `{}`
    /// -- and `type` falls back to `function` only when the declaration has no
    /// type. The ordering is `sort_keys=true`, i.e. byte order of the keys, at
    /// every level.
    public func toolDeclarationLine(_ tools: [Inkling2ToolDeclaration]) throws -> String {
        let specs: [MCPJSONValue] = tools.map { tool in
            let parameters = tool.parameters.isEmpty
                ? MCPJSONValue.object([:])
                : MCPJSONValue.object(tool.parameters)
            return .object([
                "description": .string(tool.description),
                "name": .string(tool.name),
                "parameters": parameters,
                "type": .string(tool.type.isEmpty ? "function" : tool.type)
            ])
        }
        let json = escaped(Inkling2TemplateJSON.compact(.array(specs)))
        return markers.system + "tool_declare" + markers.contentXML + json + markers.endMessage
    }

    /// The effort line as its own system message.
    public func effortLine(_ effort: Float) throws -> String {
        let value = try Inkling2Effort.validate(effort)
        return markers.system + markers.contentText
            + "Thinking effort level: " + Inkling2Effort.rendered(value)
            + markers.endMessage
    }

    /// One turn, without the effort line.
    ///
    /// The template writes the role marker before EVERY content block and
    /// `<|end_message|>` after it, so a turn's text ends with its last block's
    /// marker and there is nothing else to close.
    public func render(turn: Inkling2Turn) throws -> String {
        switch turn {
        case .system(let content):
            return try render(parts: [.text(content)], role: "system")

        case .user(let parts):
            return try render(parts: parts, role: "user")

        case .assistant(let reasoning, let content, let calls):
            var output = ""
            if let reasoning, !reasoning.isEmpty {
                output += markers.model + markers.contentThinking + reasoning + markers.endMessage
            }
            // An assistant turn with only reasoning or tool calls has no text
            // block. The template's test is `message.content or not
            // (tool_calls or reasoning_content)` -- a TRUTHINESS test on the
            // reasoning -- so an empty reasoning string counts as absent here
            // too, which is what makes `Some("")` and `nil` render alike.
            if let content,
               !content.isEmpty || ((reasoning?.isEmpty ?? true) && calls.isEmpty) {
                output += markers.model + markers.contentText + content + markers.endMessage
            }
            // One call block per call, each opening its own model message with
            // the tool's name. The template renders `{"name": <json>,
            // "args": {<sorted key>: <json>}}`, where only the TOP level is
            // sorted: a value is Python's `tojson`, which keeps a nested
            // object's order and a float's spelling. A call that still carries
            // its payload text is rendered from it; one rebuilt from a record
            // has only typed arguments, so it is re-encoded (the documented
            // approximation).
            for call in calls {
                // A block that still has its own text is written back as it
                // was: the pin holds the raw generation, and any re-encoding --
                // even the template's own sort -- is a different byte string.
                if let raw = call.rawBlock {
                    output += markers.model + raw + markers.endMessage
                    continue
                }
                let name = Inkling2TemplateJSON.compact(.string(call.name))
                let arguments: String
                if let raw = call.rawArguments,
                   let faithful = Inkling2TemplateJSON.callArguments(fromPayload: raw, wrapped: false) {
                    arguments = faithful
                } else {
                    var fields: [String] = []
                    for key in call.arguments.keys.sorted(by: Inkling2TemplateJSON.keyOrder) {
                        fields.append(
                            Inkling2TemplateJSON.compact(.string(key)) + ":"
                                + Inkling2TemplateJSON.compact(call.arguments[key] ?? .null)
                        )
                    }
                    arguments = "{" + fields.joined(separator: ",") + "}"
                }
                output += markers.model + call.name + markers.contentInvokeToolJSON
                    + "{\"name\":" + name + ",\"args\":" + arguments + "}"
                    + markers.endMessage
            }
            output += markers.contentModelEndSampling
            return output

        case .tool(let name, let parts):
            guard !name.isEmpty else { throw Inkling2PromptError.emptyToolName }
            return try render(parts: parts, role: "tool", toolName: name)
        }
    }

    /// A stored assistant turn rendered back into this family's own shape: a
    /// reasoning block, a text block (when there is text), one model message per
    /// call, and the end-of-sampling marker.
    ///
    /// This exists because a caller's record keeps the CALLS beside the text
    /// rather than inside it (a session's tool-call rows, a subagent backend's
    /// messages). Hand-assembling the turn is what went wrong before: the call
    /// block was appended to the turn's TEXT, which put it inside
    /// `<|content_text|>` -- a sequence this template never writes, and one the
    /// live continuation does not produce (the model emits a call as its own
    /// `<|message_model|>` block). A history rebuild that renders a turn
    /// differently from the prompt the pin recorded loses the whole prefix, and
    /// the loss is silent.
    ///
    /// The arguments go through the same rule the live replay uses
    /// (`Inkling2ToolDialect.jsonArguments`), so a stored call re-renders byte for
    /// byte the way `Inkling2ToolDialect.renderCall` writes it.
    public func renderedAssistantTurn(
        reasoning: String?,
        content: String?,
        calls: [(name: String, arguments: [String: String])]
    ) throws -> String {
        try render(turn: .assistant(
            reasoning: reasoning,
            content: content,
            calls: calls.map { call in
                Inkling2ToolCall(
                    name: call.name,
                    arguments: Inkling2ToolDialect.jsonArguments(call.arguments)
                )
            }
        ))
    }

    /// The same turn, for a caller that already holds TYPED arguments (a
    /// subagent's wire call, whose `rawArguments` is still the JSON text the
    /// model wrote). One renderer, so the two shapes cannot drift.
    public func renderedAssistantTurn(
        reasoning: String?,
        content: String?,
        typedCalls: [(name: String, arguments: [String: MCPJSONValue])]
    ) throws -> String {
        try render(turn: .assistant(
            reasoning: reasoning,
            content: content,
            calls: typedCalls.map { Inkling2ToolCall(name: $0.name, arguments: $0.arguments) }
        ))
    }

    /// The index just past this family's model role marker, when `text` is an
    /// assistant turn.
    ///
    /// What precedes the marker may only be FRAMING: whitespace, and the
    /// begin-of-text token, which a tokenizer emits ahead of the first
    /// generated token and which a raw generation then carries as TEXT. Prose
    /// before a marker is not framing.
    ///
    /// Both reducers in this port locate the head HERE -- this one and
    /// `Inkling2Reply.split` -- because they used to disagree: `split`
    /// accepted whitespace-only framing while this required the marker at
    /// index 0, so a turn whose BOS arrived as text was reduced by one and
    /// refused by the other. The refusal is not harmless: it renders the
    /// family's own control markers into `content`.
    public func assistantTurnBodyStart(in text: String) -> String.Index? {
        let cursor = skippingFraming(in: text)
        guard text[cursor...].hasPrefix(markers.model) else { return nil }
        return text.index(cursor, offsetBy: markers.model.count)
    }

    /// Whether `text` is framing and nothing else, or framing plus a PREFIX of
    /// something framing: the role marker, the begin-of-text token as text, or
    /// the end-sampling marker that closes a turn. Nothing in it is settled
    /// text yet, so a reducer emits nothing and keeps the marker off the wire.
    ///
    /// The BOS half is not decoration. A frame ending in a partial BOS was
    /// returned as ordinary content, the next frame then carried the completed
    /// BOS and `skippingFraming` dropped it, and the reduced snapshot no longer
    /// extended what had already gone out -- which `safeStreamDelta` answers by
    /// withholding every later delta for the rest of the turn.
    public func isIncompleteAssistantTurnHead(_ text: String) -> Bool {
        let rest = text[skippingFraming(in: text)...]
        return markers.model.hasPrefix(String(rest))
            || markers.beginOfText.hasPrefix(String(rest))
            || markers.contentModelEndSampling.hasPrefix(String(rest))
    }

    /// The first index past whitespace and begin-of-text tokens.
    func skippingFraming(in text: String) -> String.Index {
        var cursor = text.startIndex
        while cursor < text.endIndex {
            if text[cursor].isWhitespace {
                cursor = text.index(after: cursor)
                continue
            }
            if text[cursor...].hasPrefix(markers.beginOfText) {
                cursor = text.index(cursor, offsetBy: markers.beginOfText.count)
                continue
            }
            break
        }
        return cursor
    }

    /// The semantic parts of an assistant turn the model has already RENDERED.
    ///
    /// A resumed turn hands this renderer the raw generation the server recorded,
    /// and that text carries the family's own markers: this checkpoint has no
    /// assistant prefix, so the model emits `<|message_model|>` itself and the
    /// cache holds it. Passing that text to `render(turn:)` as `content` wraps it
    /// a SECOND time, and the prompt then diverges from the pinned sequence at
    /// the first generated token past the role marker -- so every follow-up
    /// re-prefills its predecessor's answer, which is the whole per-turn saving
    /// multi-turn reuse exists for. Measured on the published checkpoint before
    /// this reduction existed: turn two of a two-turn API conversation reused
    /// 182 of its 211 prompt rows, i.e. the first prompt plus exactly one
    /// generated token, instead of the 196 the pin actually held.
    ///
    /// Returns nil when the text is not a shape this family's assistant turn
    /// could have had -- which is what a client's plain echo looks like, and
    /// also what a shape this reduction cannot reproduce looks like (a block
    /// with no closer, a second thinking or text block, a call before the text,
    /// an empty thinking block). The caller then renders it as content, exactly
    /// as it did before.
    ///
    /// It CANONICALIZES the reasoning and text blocks -- they are what the
    /// template renders -- but ECHOES a call block: the pin holds the model's
    /// RAW generation, so re-encoding a payload (even with the template's own
    /// top-level sort) produces a byte string the pin does not contain, and the
    /// follow-up then re-prefills from the first differing argument. A turn
    /// missing its end-sampling marker is given one. Refusing is
    /// still deliberate for the shapes above: a reduction of a shape the
    /// template never writes would put a WRONG turn in the prompt instead of
    /// an un-reused one, and the two failures look identical from the outside
    /// -- a prefix that quietly stops matching.
    public func splitRenderedAssistantTurn(
        _ text: String
    ) -> (reasoning: String?, content: String?, calls: [Inkling2ToolCall])? {
        // An assistant turn with no blocks at all renders as the end-sampling
        // marker alone (no model message is opened: `render` writes a text block
        // only for a NON-nil content), so it has no body start to find -- and
        // refusing a shape this renderer writes is what makes a caller's own
        // rendering fail to round-trip into an un-reused prefix.
        //
        // The content is NIL here, not `""`: the two are different renderings --
        // nil is the marker alone, `""` is an empty `content_text` block -- and
        // returning `""` for the bare marker re-rendered it as a block the model
        // never wrote, so a turn that ended without saying anything lost its
        // pinned prefix on the following turn. The tuple's content is optional
        // for that one distinction, and every caller already hands it straight
        // to `.assistant(content:)`, which takes `String?`.
        // Framing first, the way `Inkling2Reply.split` does: a recorded
        // generation may carry BOS or whitespace before the marker, and an
        // exact comparison of the raw text then refuses a turn the reply
        // reducer accepts -- which loses the pinned prefix on the rebuild.
        if String(text[skippingFraming(in: text)...]) == markers.contentModelEndSampling {
            return (nil, nil, [])
        }
        guard let bodyStart = assistantTurnBodyStart(in: text) else { return nil }
        var rest = text[bodyStart...]
        var reasoning: String?
        var content: String?
        var calls: [Inkling2ToolCall] = []
        while true {
            if rest.isEmpty { break }
            if rest.hasPrefix(markers.contentThinking) {
                // The template writes the reasoning block FIRST and never twice,
                // and skips it entirely when it is empty (`if reasoning_content`
                // is a truthiness test), so an empty one here is a turn this
                // renderer could not have produced.
                guard reasoning == nil, content == nil, calls.isEmpty else { return nil }
                rest = rest.dropFirst(markers.contentThinking.count)
                guard let (body, after) = blockBody(rest, payload: false) else { return nil }
                guard !body.isEmpty else { return nil }
                reasoning = body
                rest = after
            } else if rest.hasPrefix(markers.contentText) {
                // One text block, after the reasoning and before any call
                // (`calls` are rendered last, one block each).
                guard content == nil, calls.isEmpty else { return nil }
                rest = rest.dropFirst(markers.contentText.count)
                guard let (body, after) = blockBody(rest, payload: false) else { return nil }
                content = body
                rest = after
            } else {
                // The family's call block: the tool's name, the invoke marker,
                // then `{"name":…,"args":{…}}`. Anything that does not parse is
                // a shape the template did not write.
                guard let (body, after) = blockBody(rest, payload: true),
                      let call = Inkling2ToolDialect.callBlock(in: body[...], markers: markers)
                else { return nil }
                // The payload text travels beside the parsed arguments: the
                // template's own re-render keeps a nested object's order and a
                // float's spelling, which the parsed form has already lost.
                let payload = body.range(of: markers.contentInvokeToolJSON).map {
                    String(body[$0.upperBound...])
                }
                calls.append(
                    Inkling2ToolCall(
                        name: call.name,
                        arguments: call.arguments.mapValues { MCPJSONValue(any: $0) },
                        rawArguments: payload,
                        // The block itself, so the replay is an echo of the
                        // generation the pin holds rather than a re-encoding of
                        // it. See `Inkling2ToolCall.rawBlock`.
                        rawBlock: body
                    )
                )
                rest = after
            }
            guard rest.hasPrefix(markers.model) else { break }
            rest = rest.dropFirst(markers.model.count)
        }
        // Only the end-sampling marker may follow the last block.
        guard rest.isEmpty || rest == markers.contentModelEndSampling else { return nil }
        // An EMPTY text block is only a rendering when nothing else in the turn
        // suppresses it: `render` skips it beside calls or reasoning (its test
        // is `content or not (tool_calls or reasoning_content)`), so a turn
        // carrying one could not be rebuilt byte for byte -- which is exactly
        // the prefix-mismatch this round trip exists to refuse.
        if content == "", reasoning != nil || !calls.isEmpty { return nil }
        return (reasoning, content, calls)
    }

    /// One block's body and everything after its closer.
    ///
    /// Nil when the block has no closer: `render` always writes one, so a turn
    /// whose budget ran out inside a block is not a rendering this round trip
    /// can rebuild.
    ///
    /// WHERE the closer is belongs to `Inkling2MarkerScan`, and it is not the
    /// first one in the block: `render` writes a body verbatim, so a text or
    /// reasoning block that quotes this family's own marker -- or a call whose
    /// JSON argument carries one -- puts a closer-shaped string inside the body.
    /// Cutting there made `splitRenderedAssistantTurn` refuse text `render`
    /// itself produced, and the refusal is not harmless: the follow-up re-renders
    /// the turn instead of reusing the pinned prefix, which is the whole saving
    /// multi-turn reuse exists for. `payload` says whether this block is expected
    /// to be a call, so the JSON rule applies only where a payload is expected.
    private func blockBody(_ rest: Substring, payload: Bool) -> (String, Substring)? {
        switch Inkling2MarkerScan.blockEnd(
            in: rest.base, from: rest.startIndex, payload: payload,
            limit: rest.endIndex, markers: markers
        ) {
        case .closer(let end):
            return (String(rest[rest.startIndex..<end.lowerBound]), rest[end.upperBound...])
        case .payloadOpen, .payloadAbandoned, .unwritten:
            return nil
        }
    }

    /// The role marker the template writes before every block of a message.
    ///
    /// A tool message's marker carries the tool's name; every other role is one
    /// token. The template emits this inside its per-part loop, so a multi-part
    /// turn is several role markers rather than one.
    func roleMarker(_ role: String, toolName: String = "") -> String {
        switch role {
        case "system": return markers.system
        case "user": return markers.user
        case "assistant", "model": return markers.model
        case "tool": return markers.tool + toolName
        default: return ""
        }
    }

    /// The typed content blocks of one message, each preceded by its role
    /// marker. Internal rather than private so the image-placement refusal can
    /// be exercised on a role the turn enum cannot express (an assistant turn
    /// carrying a picture).
    func render(parts: [Inkling2ContentPart], role: String, toolName: String = "") throws -> String {
        let rtok = roleMarker(role, toolName: toolName)
        // An unknown role renders with NO role marker -- content that belongs to
        // nobody, a prompt shape the template never writes. Refuse it by name
        // (`unknownRole` existed but was never thrown, so this was silent).
        guard !rtok.isEmpty else { throw Inkling2PromptError.unknownRole(role) }
        var output = ""
        for part in parts {
            switch part {
            case .text(let text):
                // The body is somebody else's text -- a user prompt, a tool
                // payload, a system block -- so its marker literals are DATA and
                // are neutralized by `textBlock`. See `escaped`.
                output += textBlock(text, roleMarker: rtok)
            case .image(let grid):
                guard role == "user" || role == "tool" else {
                    throw Inkling2PromptError.imageNotSupportedHere(role)
                }
                // The template writes one placeholder per image; the cell count
                // is what it expands to after tokenization. A grid with no cells
                // would expand to nothing, so it is refused by name here rather
                // than shrinking the span the caller priced.
                guard grid.isValid else {
                    throw Inkling2PromptError.invalidImageGrid(
                        rows: grid.cellRows, columns: grid.cellColumns
                    )
                }
                output += rtok + markers.contentImage + markers.imagePlaceholder
                    + markers.endMessage
            }
        }
        return output
    }

    /// One TEXT block: the role marker, `<|content_text|>`, the body, and
    /// `<|end_message|>`.
    ///
    /// The one place that shape is built. A tool message is the same shape with
    /// the tool's name inside the role marker, so `Inkling2ToolDialect.resultTurn`
    /// -- what the LIVE agent loop appends -- calls this rather than assembling
    /// the markers itself. The live continuation is what the pinned prompt was
    /// recorded from, so a rebuilt history that rendered a result differently
    /// from this is a lost prefix, and a body escaped in one path but not the
    /// other is a lost prefix too.
    func textBlock(_ text: String, roleMarker: String) -> String {
        roleMarker + markers.contentText + escaped(text) + markers.endMessage
    }

    /// Neutralizes this family's marker literals in text whose author is not the
    /// model, so a marker cannot forge a block boundary.
    ///
    /// The same rule DeepSeek V4.1's renderer applies, for the same reason: a
    /// zero-width no-break space after the leading `<` keeps the visible text
    /// intact (a reader sees `<|end_message|>`, the tokenizer no longer sees the
    /// added token) and breaks the exact spelling. Every marker in
    /// `Inkling2PromptMarkers` is an ADDED TOKEN, so a literal one inside a
    /// content block CLOSES it: a `shell_run` of a page, or a `file_read` of a
    /// source file, carrying `<|end_message|>` used to end the tool block it
    /// landed in and let the rest of somebody else's bytes speak as the model.
    ///
    /// It lives HERE rather than only in the sanitizer because the sanitizer's
    /// pass is chosen by TOOL NAME: a local-file tool takes the narrow pass on
    /// purpose (so an edit anchor still matches the file on disk), which by
    /// design leaves family markers live, and a tool payload can also arrive
    /// from an API client whose own path never sanitized it. This is the layer
    /// that knows which text is untrusted, so it is the layer that closes the
    /// hole -- `PromptMarkers`'s note names the trade the narrow pass makes, and
    /// this is the other half of it.
    ///
    /// Applied to user, system and tool bodies and NOT to the model's own
    /// assistant turns: those are the turn's generation and what the pinned
    /// prefix was recorded from, and rendering them differently would lose the
    /// prefix (the same asymmetry `DeepSeekV41PromptDialect` uses).
    public func escaped(_ text: String) -> String {
        guard !text.isEmpty else { return text }
        let literals = [
            markers.system, markers.user, markers.model, markers.tool,
            markers.contentText, markers.contentImage, markers.contentThinking,
            markers.contentModelEndSampling, markers.endMessage, markers.beginOfText,
            markers.imagePlaceholder, markers.contentInvokeToolJSON,
            markers.contentInvokeToolText, markers.contentXML, markers.contentToolError
        ]
        .filter { !$0.isEmpty }
        // Longest first, so a literal that is a prefix of another cannot shorten
        // the one that should have matched.
        .sorted { $0.count > $1.count }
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

    /// Every attachment's grid in RENDER ORDER, which is the order the marker
    /// tokens appear in after tokenization.
    ///
    /// A caller holding encoded spans builds them in this order, so a picture
    /// cannot land on another picture's markers: `Inkling2ImagePrompt.expand`
    /// consumes placeholders and spans left to right and refuses a count
    /// mismatch, and this is what makes "left to right" the conversation's own
    /// order rather than a caller's guess.
    public static func imageGrids(in turns: [Inkling2Turn]) -> [Inkling2ImageGrid] {
        func grids(in parts: [Inkling2ContentPart]) -> [Inkling2ImageGrid] {
            parts.compactMap {
                if case .image(let grid) = $0 { return grid }
                return nil
            }
        }
        return turns.flatMap { turn -> [Inkling2ImageGrid] in
            switch turn {
            case .system, .assistant: return []
            case .user(let parts): return grids(in: parts)
            case .tool(_, let parts): return grids(in: parts)
            }
        }
    }

    /// What a live turn appends after the prompt before the model writes: the
    /// template has no assistant prefix, so nothing.
    public var assistantPrefix: String { "" }
}
