//
//  Inkling2Reply.swift
//  DynaMoE
//
//  What a client is shown of a turn this family generated.
//
//  The checkpoint has no assistant prefix: it writes its OWN role and block
//  markers, so a raw generation looks like
//
//      <|message_model|><|content_thinking|>REASONING<|end_message|>\
//      <|message_model|><|content_text|>ANSWER<|end_message|><|content_model_end_sampling|>
//
//  and a call turn replaces the text block with
//
//      <|message_model|>NAME<|content_invoke_tool_json|>{"name":…,"args":{…}}<|end_message|>
//
//  `TurnTextSplitter` cannot split that: it looks for the reasoning tags every
//  other family emits, so on this checkpoint it answered "no reasoning" and
//  handed the WHOLE raw text -- markers included -- to `content`. Measured in
//  slice 89 on the published weights: a client's `content` was
//  `<|message_model|><|content_thinking|>The user asks name three primary
//  colours…` and `reasoning_content` was null. The reasoning was in the answer
//  field and the control syntax was on the wire.
//
//  Two properties this reduction has to hold, and they are the reason it is a
//  walker rather than a pass of `replacingOccurrences`:
//
//  1. **It appends only.** `ServerController.safeStreamDelta` delivers the
//     suffix of the engine's snapshot a streaming client has not seen yet, so a
//     reduction that ever SHRANK its output would stall the stream: the
//     snapshot would stop extending what was sent. Every step here therefore
//     either appends or holds a suffix back until it is settled -- an
//     unterminated block's text is emitted minus any trailing partial closer,
//     and a block whose opener is still ambiguous emits nothing.
//  2. **A call block is not deleted.** This family's call blocks ARE marker
//     blocks, so a strip that did not know the shape would delete the call.
//     A complete, parseable call becomes the canonical
//     `<tool_call><function=NAME>{…}</function></tool_call>` block every other
//     family puts in `content`; anything else is left as the text the model
//     wrote.
//
//  Pure logic: no weights, no state. The raw turn is untouched -- the prefix
//  pin splices `TurnResult.rawDecodedText`, so reducing the visible answer
//  cannot move a pinned sequence.
//

import Foundation

/// A turn's visible parts, as the family's own markers divide them.
nonisolated public struct Inkling2ReplyParts: Sendable, Equatable {
    /// The reasoning blocks' text, joined in the order they were written.
    public let reasoning: String
    /// The answer: text blocks verbatim, call blocks in the canonical form.
    public let content: String
    /// Whether the text is this family's rendering at all. False means the
    /// caller got its text back unchanged and must split it its own way.
    public let recognized: Bool
    /// Whether the turn is still reasoning, i.e. it has said something it calls
    /// reasoning and has not yet written an answer. What the chat UI's
    /// "thinking" state reads.
    public let isThinking: Bool

    public init(reasoning: String, content: String, recognized: Bool, isThinking: Bool) {
        self.reasoning = reasoning
        self.content = content
        self.recognized = recognized
        self.isThinking = isThinking
    }
}

nonisolated public enum Inkling2Reply {

    /// Splits a raw generation into the reasoning it wrote and the answer a
    /// client should read.
    ///
    /// Tolerates a half-written turn, which is what every streaming frame is:
    /// an unterminated block contributes its settled text, a trailing partial
    /// closer is withheld, and a trailing block whose kind is not yet decidable
    /// (a call's name without its invoke marker) contributes nothing yet.
    public static func split(
        _ text: String, markers: Inkling2PromptMarkers = .familyDefault
    ) -> Inkling2ReplyParts {
        // The family writes its own role marker, so a COMPLETE turn opens with
        // `<|message_model|>`. Requiring it as the very first character made two
        // legal prefixes unrecognizable, and the fallback then showed the raw
        // text -- control syntax in `content`, which is the exact defect this
        // file exists to remove:
        //
        //   * a STREAMING frame whose first marker is still partial
        //     ("<|message_"), which is what a first decoded frame often is;
        //   * a turn that begins with BOS, whitespace, or a token the tokenizer
        //     emitted ahead of the role marker.
        //
        // So the first role marker is LOCATED rather than required at index 0,
        // and what precedes it may only be FRAMING (whitespace, a newline, a BOS
        // the tokenizer emitted as text). Prose before a marker is deliberately
        // NOT treated as framing: this reduction is append-only, and dropping
        // text that an earlier frame already sent would leave `safeStreamDelta`
        // with a snapshot that no longer extends what went out -- which stalls
        // the stream for good. A frame that is still nothing but the beginning of
        // the marker is recognized with no settled text at all, so the snapshot
        // stays empty and no half marker reaches the wire.
        // Where the turn's head is belongs to ONE question, asked by one
        // function: `Inkling2Prompt.assistantTurnBodyStart` reads framing the
        // same way `splitRenderedAssistantTurn` does. Asking it in both places
        // is what stops a turn being reduced here and refused there -- the
        // refusal puts the family's own control markers into `content`.
        let prompt = Inkling2Prompt(markers: markers)
        let head: String.Index
        if let bodyStart = prompt.assistantTurnBodyStart(in: text) {
            head = bodyStart
        } else if prompt.isIncompleteAssistantTurnHead(text) {
            return Inkling2ReplyParts(
                reasoning: "", content: "", recognized: true, isThinking: false
            )
        } else if text[prompt.skippingFraming(in: text)...]
            .hasPrefix(markers.contentModelEndSampling) {
            // A turn that ended before it wrote anything: the sampler's end
            // marker is the first token. It is not an unrecognized frame --
            // the marker CLOSES the turn, and passing it through as content
            // puts the family's own control syntax on the wire (the loop
            // below would have stopped at it had a role marker preceded it).
            return Inkling2ReplyParts(
                reasoning: "", content: "", recognized: true, isThinking: false
            )
        } else {
            return Inkling2ReplyParts(
                reasoning: "", content: text, recognized: false, isThinking: false
            )
        }
        var reasoning = ""
        var content = ""
        var cursor = head
        while cursor < text.endIndex {
            let rest = text[cursor...]
            // Every block opens with the role marker -- the template has no
            // assistant prefix, so the model writes one per block and the
            // first is consumed above.
            if rest.hasPrefix(markers.model) {
                cursor = text.index(cursor, offsetBy: markers.model.count)
                continue
            }
            // The end-sampling marker closes the turn: nothing after it is this
            // turn's text, so a client is shown nothing more.
            if rest.hasPrefix(markers.contentModelEndSampling) { break }
            if rest.hasPrefix(markers.beginOfText) {
                cursor = text.index(cursor, offsetBy: markers.beginOfText.count)
                continue
            }
            let isThinking = rest.hasPrefix(markers.contentThinking)
            let isText = rest.hasPrefix(markers.contentText)
            if isThinking || isText {
                let marker = isThinking ? markers.contentThinking : markers.contentText
                let bodyStart = text.index(cursor, offsetBy: marker.count)
                // Where this block really ends: its own closer, or -- when the
                // model never wrote one -- the next structural marker, which
                // opens another block. Searching only for the closer let a
                // missing thinking `<|end_message|>` swallow the following text
                // block into `reasoning`, i.e. put the family's control syntax
                // on the wire.
                let openers = [
                    markers.endMessage, markers.model, markers.contentText,
                    markers.contentThinking, markers.contentModelEndSampling,
                    markers.beginOfText
                ]
                var boundary: Range<String.Index>?
                var boundaryIsCloser = false
                for opener in openers {
                    guard let found = text.range(of: opener, range: bodyStart..<text.endIndex)
                    else { continue }
                    if boundary == nil || found.lowerBound < boundary!.lowerBound {
                        boundary = found
                        boundaryIsCloser = opener == markers.endMessage
                    }
                }
                if let boundary {
                    let body = String(text[bodyStart..<boundary.lowerBound])
                    if isThinking { reasoning += body } else { content += body }
                    // A closer is consumed; another opener is left for the loop
                    // top, which knows what it means.
                    cursor = boundaryIsCloser ? boundary.upperBound : boundary.lowerBound
                } else {
                    // Still being written. Everything except a suffix that could
                    // still become one of those markers is settled text.
                    let body = String(text[bodyStart...])
                    let held = openers.map {
                        trailingMarkerPrefixLength(body, marker: $0)
                    }.max() ?? 0
                    let settled = String(body.dropLast(held))
                    if isThinking { reasoning += settled } else { content += settled }
                    break
                }
                continue
            }
            // Not a content block: this family's call block (role marker, the
            // tool's name, the invoke marker, JSON) or text the model wrote
            // without a content marker. Which one it is cannot be known until
            // the block closes, so an unterminated one contributes nothing --
            // emitting the name and withdrawing it once the invoke marker
            // arrived would be a reduction that shrinks.
            //
            // Where the block really ends is the same question the content
            // branch answers: its own closer, or the next structural marker,
            // which opens another block. Searching only for the closer let a
            // call that never wrote one swallow the following block and emit
            // its role and content markers as ordinary text.
            let openers = [
                markers.endMessage, markers.model, markers.contentText,
                markers.contentThinking, markers.contentModelEndSampling,
                markers.beginOfText
            ]
            var boundary: Range<String.Index>?
            // When the block carries the invoke marker, its body is a JSON
            // payload and the block ends where that OBJECT ends -- not at the
            // first structural marker after it. A marker inside a JSON string
            // value (`{"path":"<|end_message|>"}`) is DATA, and a scan that
            // treated it as framing cut the call in half and showed the rest of
            // the payload as prose. Parsing the object's end keeps an interior
            // marker where it belongs; the object must then close with only
            // whitespace before the closer, so a payload still arriving (or one
            // that is not this block's) falls through to the marker scan.
            if let invoke = text.range(of: markers.contentInvokeToolJSON, range: cursor..<text.endIndex),
               let objectEnd = jsonObjectEnd(in: text, from: invoke.upperBound),
               let closer = text.range(of: markers.endMessage, range: objectEnd..<text.endIndex),
               text[objectEnd..<closer.lowerBound].allSatisfy({ $0.isWhitespace }) {
                boundary = closer
            }
            if boundary == nil {
                for opener in openers {
                    guard let found = text.range(of: opener, range: cursor..<text.endIndex)
                    else { continue }
                    if boundary == nil || found.lowerBound < boundary!.lowerBound {
                        boundary = found
                    }
                }
            }
            guard let boundary else { break }
            // Another block opened first: this one can never be completed (a
            // later frame cannot take the marker back), so it stays dropped and
            // the loop top reads the marker that ended it.
            guard text[boundary.lowerBound...].hasPrefix(markers.endMessage) else {
                cursor = boundary.lowerBound
                continue
            }
            let body = text[cursor..<boundary.lowerBound]
            if let call = Inkling2ToolDialect.callBlock(in: body, markers: markers) {
                content += Inkling2ToolDialect.canonicalBlock(
                    name: call.name, arguments: call.arguments
                )
            } else if body.contains(markers.contentInvokeToolJSON) {
                // A call that never finished parsing. The dialect leaves it as
                // prose rather than executing it, and so does this: the bytes
                // are kept, only the marker between the name and its payload is
                // dropped.
                content += body.replacingOccurrences(of: markers.contentInvokeToolJSON, with: " ")
            } else {
                content += body
            }
            cursor = text.index(boundary.lowerBound, offsetBy: markers.endMessage.count)
        }
        return Inkling2ReplyParts(
            reasoning: reasoning,
            content: content,
            recognized: true,
            isThinking: !reasoning.isEmpty && content.isEmpty
        )
    }

    /// The index just past the JSON object that starts at `start`, or nil while
    /// it is still arriving (or if `start` does not lead to an object).
    ///
    /// String literals and escapes are tracked, so a `}` or a control marker
    /// inside a quoted value cannot end the object early. This is what lets a
    /// call block's end be located by PARSING its payload rather than by scanning
    /// for the next marker: a marker inside a JSON string is data, not framing.
    private static func jsonObjectEnd(in text: String, from start: String.Index) -> String.Index? {
        var index = start
        while index < text.endIndex, text[index].isWhitespace {
            index = text.index(after: index)
        }
        guard index < text.endIndex, text[index] == "{" else { return nil }
        var depth = 0
        var inString = false
        var escaped = false
        while index < text.endIndex {
            let character = text[index]
            if inString {
                if escaped { escaped = false }
                else if character == "\\" { escaped = true }
                else if character == "\"" { inString = false }
            } else if character == "\"" {
                inString = true
            } else if character == "{" {
                depth += 1
            } else if character == "}" {
                depth -= 1
                if depth == 0 { return text.index(after: index) }
            }
            index = text.index(after: index)
        }
        return nil
    }

    /// The text with every tool-call block removed, in both the canonical form
    /// this reduction emits and the family's own raw form.
    ///
    /// The chat UI's history rebuild uses it: a stored turn's call is rendered
    /// from its own record, so leaving the call text in place would put the
    /// call into the prompt twice -- once as prose and once as a call.
    public static func removingCallBlocks(
        _ text: String, markers: Inkling2PromptMarkers = .familyDefault
    ) -> String {
        var kept = ""
        var cursor = text.startIndex
        while cursor < text.endIndex {
            guard let open = text.range(of: markers.model, range: cursor..<text.endIndex) else {
                kept += text[cursor...]
                break
            }
            kept += text[cursor..<open.lowerBound]
            guard let close = text.range(
                of: markers.endMessage, range: open.upperBound..<text.endIndex
            ) else {
                // Unterminated, so its kind is undecidable: keep it rather than
                // delete a call the model was still writing.
                kept += text[open.lowerBound...]
                break
            }
            if text[open.upperBound..<close.lowerBound].contains(markers.contentInvokeToolJSON) {
                // Delete it only if it really IS a call. "Mentions the marker"
                // is not the same claim: a block explaining the dialect, or a
                // call whose JSON did not parse, is the model's own prose and
                // deleting it would remove text from the history.
                if Inkling2ToolDialect.callBlock(
                    in: text[open.upperBound..<close.lowerBound], markers: markers
                ) != nil {
                    kept += " "
                } else {
                    kept += text[open.lowerBound..<close.upperBound]
                }
            } else {
                kept += text[open.lowerBound..<close.upperBound]
            }
            cursor = close.upperBound
        }
        return removingCanonicalBlocks(kept)
    }

    private static let canonicalBlockRegex: NSRegularExpression? = {
        try? NSRegularExpression(
            pattern: "<tool_call>[\\s\\S]*?</tool_call>", options: []
        )
    }()

    private static func removingCanonicalBlocks(_ text: String) -> String {
        guard let regex = canonicalBlockRegex else { return text }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        return regex.stringByReplacingMatches(in: text, options: [], range: range, withTemplate: " ")
    }

    /// How many trailing characters of `text` could still become `marker`.
    ///
    /// The hold-back that keeps the reduction append-only: `"Hello<|end_mes"`
    /// has already settled `"Hello"`, and the partial marker is released (or
    /// consumed) once the next characters say which it was.
    static func trailingMarkerPrefixLength(_ text: String, marker: String) -> Int {
        var length = min(text.count, marker.count - 1)
        while length > 0 {
            if text.hasSuffix(String(marker.prefix(length))) { return length }
            length -= 1
        }
        return 0
    }
}
