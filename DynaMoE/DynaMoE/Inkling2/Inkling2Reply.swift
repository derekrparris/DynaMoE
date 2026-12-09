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
    ///
    /// `isFinal` says whether `text` is everything the turn will ever say. It
    /// changes ONE answer, and it exists because the two callers need opposite
    /// things from a call whose payload is still arriving. A STREAMING frame
    /// (`isFinal: false`) settles nothing inside that block: the marker that
    /// looks like its end may be inside a JSON string, and a frame that emitted
    /// the fragment would have to replace it with the canonical call on a later
    /// frame -- a snapshot that shrinks, which `ServerController.safeStreamDelta`
    /// answers with "" for every remaining delta of the turn. The FINAL render
    /// (`isFinal: true`, the default) shows the fragment as prose, which is what
    /// an unfinished call is: the payload is kept, the marker between the name
    /// and it is not.
    public static func split(
        _ text: String, markers: Inkling2PromptMarkers = .familyDefault, isFinal: Bool = true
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
        walk: while cursor < text.endIndex {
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
            // The vocabulary's OTHER content markers. They are blocks like any
            // other, so their bodies are the model's own content; consuming the
            // marker is what keeps this family's control syntax off the wire,
            // which is this reduction's whole contract. The four used to fall
            // through to the call branch, which rendered them as prose WITH
            // their marker in front.
            let otherContent = Inkling2MarkerScan.contentOpeners(markers)
                .first { $0 != markers.contentThinking && $0 != markers.contentText
                    && rest.hasPrefix($0) }
            if isThinking || isText || otherContent != nil {
                let marker = isThinking ? markers.contentThinking
                    : (isText ? markers.contentText : (otherContent ?? ""))
                let bodyStart = text.index(cursor, offsetBy: marker.count)
                // Where this block really ends: its own closer, or -- when the
                // model never wrote one -- the next structural marker, which
                // opens another block. Searching only for the closer let a
                // missing thinking `<|end_message|>` swallow the following text
                // block into `reasoning`, i.e. put the family's control syntax
                // on the wire.
                let openers = Inkling2MarkerScan.structuralOpeners(markers)
                if let boundary = Inkling2MarkerScan.boundary(
                    in: text, from: bodyStart, markers: markers, isFinal: isFinal
                ) {
                    let body = String(text[bodyStart..<boundary.range.lowerBound])
                    // An image block's body is the image PLACEHOLDER token, not
                    // text: it is the id the engine expands into a span, so
                    // showing it would put a token on the wire that asks for a
                    // picture nobody attached, and a later image turn then
                    // refuses a content that already carries one.
                    if isThinking { reasoning += body }
                    else if marker != markers.contentImage { content += body }
                    // A closer that could still turn out to be interior ends the
                    // FRAME, not the block: nothing after it is settled, because
                    // the next character decides whether it ended the block or
                    // sat inside it. Settling past it made the snapshot jump
                    // forwards and back -- `before <|end_message|> after` read one
                    // byte at a time -- and `safeStreamDelta` answers "" for a
                    // turn whose snapshot stopped extending.
                    guard boundary.isCloser else {
                        cursor = boundary.range.lowerBound
                        continue
                    }
                    guard boundary.decided else { break walk }
                    cursor = boundary.range.upperBound
                } else {
                    // Still being written. Everything except a suffix that could
                    // still become one of those markers is settled text.
                    let body = String(text[bodyStart...])
                    let held = openers.map {
                        trailingMarkerPrefixLength(body, marker: $0)
                    }.max() ?? 0
                    let settled = String(body.dropLast(held))
                    if isThinking { reasoning += settled }
                    else if marker != markers.contentImage { content += settled }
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
            // Where the block really ends is ONE question, asked by
            // `Inkling2MarkerScan` for all four readers of these markers: a
            // call's payload ends where its JSON OBJECT ends (a marker inside a
            // quoted value is data), and anything else ends at its own closer,
            // or -- when it never wrote one -- at the next structural marker,
            // which opens another block.
            var boundary: Range<String.Index>?
            // Where an unfinished call's bytes become prose at the FINAL
            // render: the next structural marker, or the end of the turn. Nil
            // while streaming, where the fragment is withheld because a later
            // frame could still replace it with the canonical call.
            var proseEnd: String.Index?
            switch Inkling2MarkerScan.blockEnd(
                in: text, from: cursor, payload: true, markers: markers, isFinal: isFinal,
                // This is the one caller whose answer is a SNAPSHOT a client has
                // already seen a prefix of, so an end that arrives later must not
                // re-read text an earlier frame settled.
                settlesInOrder: true
            ) {
            case .closer(let end):
                boundary = end
            case .payloadAbandoned(let resume):
                // The object closed and no closer followed it, so this was never
                // a framed call and every marker inside it was data. Framing
                // resumes past the object, and whatever opens next ends the
                // attempt. Those bytes are prose -- the same bytes
                // `removingCallBlocks` keeps -- so they are appended below
                // instead of being dropped with the unframed call.
                boundary = Inkling2MarkerScan.boundary(
                    in: text, from: resume, markers: markers, isFinal: isFinal
                )?.range
                // Once another block's OPENER ends the attempt, no later frame
                // can turn these bytes into a call, so the prose is DECIDED and
                // is emitted in order by the boundary branch below rather than
                // at the final render. Holding it to `isFinal` put it BEFORE
                // text an earlier frame had already streamed (the next block's
                // own), so the final snapshot stopped extending what was sent
                // and `safeStreamDelta` answered "" for the rest of the turn.
                // While the attempt is still followed by a closer -- or by
                // nothing -- it can still become a call, so it stays withheld
                // until the render is final.
                if isFinal { proseEnd = boundary?.lowerBound ?? text.endIndex }
            case .payloadOpen:
                // The payload is still arriving, so NOTHING of this block is
                // settled: the marker that looks like its end may be inside a
                // JSON string. A streaming frame stops here, because emitting
                // the fragment and replacing it with the canonical call on a
                // later frame is a snapshot that SHRINKS -- and
                // `safeStreamDelta` answers "" for every delta after that, so a
                // single argument carrying a marker stalled the rest of the
                // turn. The final render shows the fragment as prose, which is
                // what an unfinished call is.
                guard isFinal else { break walk }
                boundary = Inkling2MarkerScan.boundary(
                    in: text, from: cursor, markers: markers, isFinal: isFinal
                )?.range
                proseEnd = boundary?.lowerBound ?? text.endIndex
            case .unwritten:
                // No closer yet: another block's own opener may have ended this
                // one, and the marker scan below finds it.
                boundary = Inkling2MarkerScan.boundary(
                    in: text, from: cursor, markers: markers, isFinal: isFinal
                )?.range
            }
            guard let boundary else {
                if let proseEnd {
                    // The tail may be a PARTIAL marker (`<|message_mo`), which
                    // the next frame completes into framing. Settling it now
                    // would put it on the wire as text and the next frame would
                    // take it back, so it is held exactly as the
                    // unterminated-block branch above holds it.
                    let prose = text[cursor..<proseEnd].replacingOccurrences(
                        of: markers.contentInvokeToolJSON, with: " "
                    )
                    let held = Inkling2MarkerScan.structuralOpeners(markers).map {
                        trailingMarkerPrefixLength(prose, marker: $0)
                    }.max() ?? 0
                    content += String(prose.dropLast(held))
                }
                break walk
            }
            // Another block opened first: this one can never be completed (a
            // later frame cannot take the marker back), so the bytes up to it
            // are DECIDED prose and are emitted in order here -- not only at the
            // final render. Holding them back put them BEFORE text an earlier
            // frame had already streamed (the next block's own), and the final
            // snapshot then stopped extending what was sent, which stalls the
            // turn for every later delta.
            guard text[boundary.lowerBound...].hasPrefix(markers.endMessage) else {
                content += text[cursor..<boundary.lowerBound].replacingOccurrences(
                    of: markers.contentInvokeToolJSON, with: " "
                )
                cursor = boundary.lowerBound
                continue
            }
            let body = text[cursor..<boundary.lowerBound]
            if let call = Inkling2ToolDialect.callBlock(in: body, markers: markers) {
                // The payload's own TEXT travels with the call, so a client sees
                // what the model wrote: re-encoding the parsed dictionary sorts
                // the keys and narrows `3.0` to `3`, which is a different call
                // to read even though it executes the same.
                content += Inkling2ToolDialect.canonicalBlock(
                    name: call.name, arguments: call.arguments,
                    argumentsJSON: call.argumentsJSON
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
            // A closer that could still turn out to be interior ends the FRAME,
            // not the block (see the content-block branch): everything after it
            // is undecided, so the loop stops with what precedes it settled.
            guard Inkling2MarkerScan.closerEndsBlock(
                boundary, in: text, isFinal: isFinal, markers: markers
            ) else { break walk }
            cursor = text.index(boundary.lowerBound, offsetBy: markers.endMessage.count)
        }
        return Inkling2ReplyParts(
            reasoning: reasoning,
            content: content,
            recognized: true,
            isThinking: !reasoning.isEmpty && content.isEmpty
        )
    }

    /// The text with every tool-call block removed, in both the canonical form
    /// this reduction emits and the family's own raw form.
    ///
    /// The chat UI's history rebuild uses it: a stored turn's call is rendered
    /// from its own record, so leaving the call text in place would put the
    /// call into the prompt twice -- once as prose and once as a call.
    ///
    /// Where one block ends is `Inkling2MarkerScan`'s answer, and it is not the
    /// first closer: a call whose JSON argument carries this family's own
    /// marker used to be cut inside the argument, so the half that stayed was
    /// kept as prose AND the call was rendered again from its record -- the same
    /// call twice in the prompt, which is the thing this function exists to
    /// prevent.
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
            switch Inkling2MarkerScan.blockEnd(
                in: text, from: open.upperBound, payload: true, markers: markers
            ) {
            case .closer(let close):
                let body = text[open.upperBound..<close.lowerBound]
                if body.contains(markers.contentInvokeToolJSON),
                   Inkling2ToolDialect.callBlock(in: body, markers: markers) != nil {
                    // Delete it only if it really IS a call. "Mentions the marker"
                    // is not the same claim: a block explaining the dialect, or a
                    // call whose JSON did not parse, is the model's own prose and
                    // deleting it would remove text from the history.
                    kept += " "
                    cursor = close.upperBound
                } else if let nested = Inkling2MarkerScan.nestedRoleMarker(
                    in: text, bodyStart: open.upperBound, closer: close.lowerBound,
                    markers: markers
                ) {
                    // This closer belongs to a block nested inside the one being
                    // read, so the nested block is kept and read on its own: it
                    // may be the call this span swallowed, and keeping the span
                    // whole would leave that call in the history as prose while
                    // the reply renders it again from its record.
                    kept += text[open.lowerBound..<nested]
                    cursor = nested
                } else {
                    kept += text[open.lowerBound..<close.upperBound]
                    cursor = close.upperBound
                }
            case .payloadAbandoned(let resume):
                // The payload closed and no closer followed it, so the call is
                // one the model never finished: its bytes are the model's own
                // prose and are kept. Resuming past the OBJECT keeps a marker
                // inside a quoted value from being read as framing.
                kept += text[open.lowerBound..<resume]
                cursor = resume
            case .payloadOpen, .unwritten:
                // Unterminated, so its kind is undecidable: keep it rather than
                // delete a call the model was still writing.
                kept += text[open.lowerBound...]
                cursor = text.endIndex
            }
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
