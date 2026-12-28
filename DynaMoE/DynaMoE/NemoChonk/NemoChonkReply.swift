//
//  NemoChonkReply.swift
//  DynaMoE
//
//  What a client is shown of a turn Mistral 5 Nano generated.
//
//  The v15 template has NO assistant prefix: after the last `[/INST]` the model
//  writes its own blocks, so a raw generation looks like
//
//      [THINK]REASONING[/THINK]ANSWER</s>
//
//  or, for a tool turn,
//
//      [THINK]REASONING[/THINK][TOOL_CALLS]name[ARGS]{"city": "Paris"}</s>
//
//  and a tool result is the next turn's `[TOOL_RESULTS]...[/TOOL_RESULTS]`.
//
//  `TurnTextSplitter` cannot split that: it looks for `<think>`/`<|channel>`
//  and the other families' tags, so on this checkpoint it would answer "no
//  reasoning" and hand the whole raw text -- `[THINK]` included -- to
//  `content`. So the visible answer is divided here, the way `Inkling2Reply`
//  divides Inkling 2's marker blocks.
//
//  Two properties this reduction has to hold, and they are the reason it is a
//  walker rather than a pass of `replacingOccurrences`:
//
//  1. **It appends only.** `ServerController.safeStreamDelta` delivers the
//     suffix of the engine's snapshot a streaming client has not seen yet, so a
//     reduction that ever SHRANK its output would stall the stream. Every step
//     here therefore either appends or holds a suffix back until it is settled
//     -- an unterminated block's text is emitted minus any trailing partial
//     closer, and a block whose opener is still ambiguous emits nothing.
//  2. **A call block is not deleted.** A complete, parseable call becomes the
//     canonical `<tool_call><function=NAME>{...}</function></tool_call>` block
//     every other family puts in `content`; anything else is left as the text
//     the model wrote.
//
//  Pure logic: no weights, no state. The raw turn is untouched -- the prefix
//  pin splices `TurnResult.rawDecodedText`, so reducing the visible answer
//  cannot move a pinned sequence.
//

import Foundation

/// A turn's visible parts, as the family's own markers divide them.
nonisolated public struct NemoChonkReplyParts: Sendable, Equatable {
    /// The reasoning blocks' text, joined in the order they were written.
    public let reasoning: String
    /// The answer: text blocks verbatim, call blocks in the canonical form.
    public let content: String
    /// Whether the text is this family's rendering at all. False means the
    /// caller got its text back unchanged and must split it its own way.
    public let recognized: Bool
    /// Whether the turn is still reasoning, i.e. it has said something it calls
    /// reasoning and has not yet written an answer.
    public let isThinking: Bool

    public init(reasoning: String, content: String, recognized: Bool, isThinking: Bool) {
        self.reasoning = reasoning
        self.content = content
        self.recognized = recognized
        self.isThinking = isThinking
    }
}

nonisolated public enum NemoChonkReply {

    /// Splits a raw generation into the reasoning it wrote and the answer a
    /// client should read.
    ///
    /// Tolerates a half-written turn, which is what every streaming frame is:
    /// an unterminated block contributes its settled text, a trailing partial
    /// closer is withheld, and a trailing block whose kind is not yet decidable
    /// (a call's name without its `[ARGS]` marker) contributes nothing yet.
    ///
    /// `isFinal` says whether `text` is everything the turn will ever say. A
    /// STREAMING frame (`isFinal: false`) settles nothing inside a call whose
    /// payload is still arriving: the marker that looks like its end may be
    /// inside a JSON string. The FINAL render (`isFinal: true`, the default)
    /// shows the fragment as prose.
    public static func split(
        _ text: String, markers: NemoChonkPromptMarkers = .familyDefault, isFinal: Bool = true
    ) -> NemoChonkReplyParts {
        // The family writes its own markers, so a COMPLETE turn opens with
        // `[THINK]` or with the answer directly. A streaming frame whose first
        // marker is still partial ("[THI") is recognized with no settled text
        // at all, so no half marker reaches the wire.
        let framing = framingLength(text, markers: markers)
        let head = text.index(text.startIndex, offsetBy: framing)
        let rest = text[head...]
        if rest.isEmpty {
            return NemoChonkReplyParts(
                reasoning: "", content: "", recognized: true, isThinking: false
            )
        }
        // A turn that ended before it wrote anything: the EOS is the first
        // token and the last thing in the text. It is not an unrecognized frame
        // -- the marker CLOSES the turn. A `</s>` followed by more answer text
        // is prose (the model writing about the token), so it falls through to
        // the walker instead of emptying the turn.
        if rest.hasPrefix(markers.endOfText),
           isTrailingEndOfText(in: text, from: head, markers: markers) {
            return NemoChonkReplyParts(
                reasoning: "", content: "", recognized: true, isThinking: false
            )
        }
        // A partial opener at the very start ("[THI", "[TOOL_") is this family's
        // rendering still arriving, not prose.
        if isPartialOpener(rest, markers: markers) {
            return NemoChonkReplyParts(
                reasoning: "", content: "", recognized: true, isThinking: false
            )
        }
        // Recognized when the text carries one of the family's own markers, or
        // is plain prose with no other family's reasoning tag (a bare answer
        // after `[/INST]` is legal: the model may skip `[THINK]`).
        // A trailing PARTIAL marker counts as a marker too -- of ANY of the four
        // structural markers, not just `[/THINK]`. The walker is what holds a
        // half marker back until it settles; a frame that skipped the walker
        // would put the half marker on the wire as text and then take it back
        // when the marker completed -- a snapshot that shrinks, which stalls
        // `ServerController.safeStreamDelta` for the rest of the turn.
        let hasMarker = rest.hasPrefix(markers.beginThink) || rest.hasPrefix(markers.toolCalls)
            || rest.contains(markers.beginThink) || rest.contains(markers.toolCalls)
            || rest.contains(markers.endThink)
            // A TRAILING end-of-text marker closes the turn: `Hello</s>` is
            // this family's rendering with its closer, so the walker must drop
            // the closer rather than hand the whole string back as unrecognized
            // text that a renderer would then close a SECOND time. A `</s>`
            // followed by more answer text is data -- the model writing about
            // the token -- so it must not make the rest look like this family's
            // framing (`split("The EOS token is </s> and then it stops")`
            // used to truncate at the marker).
            || endsWithEndOfText(rest, markers: markers)
            // A canonical `[tool_call]` block is this family's own rendering
            // too (the splitter writes it, and the history rebuild replays it):
            // a block with no other marker in it is recognized so its calls are
            // extracted, not passed through as prose.
            || rest.contains(canonicalOpen)
            || trailingMarkerPrefixLength(
                String(rest),
                markers: [markers.beginThink, markers.endThink, markers.toolCalls, markers.endOfText]
            ) > 0
        if !hasMarker {
            // Strip the leading framing here too, not only in the walker: an
            // unrecognized frame returned the full text (leading whitespace or
            // a BOS included), and the frame where the first marker arrived
            // then dropped it -- a snapshot that SHRANK, which stalls
            // `ServerController.safeStreamDelta`. Both paths now emit `rest`.
            return NemoChonkReplyParts(
                reasoning: "", content: String(rest), recognized: false, isThinking: false
            )
        }

        var reasoning = ""
        var content = ""
        var cursor = head
        /// Whether a `[THINK]` was emitted as literal text after the answer
        /// began, so its matching `[/THINK]` is prose too rather than the
        /// stray closer of a reasoning channel that was opened outside the turn.
        var literalThinkOpened = false
        walk: while cursor < text.endIndex {
            let rest = text[cursor...]
            // A TRAILING end-of-text marker closes the turn: nothing after it
            // is this turn's text. A `</s>` in the middle of an answer is
            // data (the model writing about the token), so it is carried
            // through as text instead of truncating the answer -- and
            // carrying it keeps the reduction append-only, because every
            // frame before it emitted the prefix ahead of the marker.
            if rest.hasPrefix(markers.endOfText) {
                if isTrailingEndOfText(in: text, from: cursor, markers: markers) { break }
                content += markers.endOfText
                cursor = text.index(cursor, offsetBy: markers.endOfText.count)
                continue
            }
            // A canonical `[tool_call]...[/tool_call]` block is OPAQUE: its
            // argument JSON is data, so a `[THINK]` or `[TOOL_CALLS]` spelled
            // inside a string argument is not structure. Without this the
            // walker shredded the block -- `split` of a canonical `write` call
            // whose content was `[THINK]x[/THINK]` answered reasoning "x" and
            // an empty `"content": ""`, so a replayed call lost its argument.
            if let blockEnd = canonicalBlockEnd(in: text, from: cursor) {
                content += text[cursor..<blockEnd]
                cursor = blockEnd
                continue
            }
            // A `[/THINK]` with no `[THINK]` open: the model closing a reasoning
            // channel it never opened. That is not this family's rendering -- the
            // v15 template has no assistant prefix, so the model writes its own
            // `[THINK]` -- but it is what a prompt that left a channel open
            // produces, and the ChatML tool-result continuation this family used
            // to fall into injected exactly that (`[im_start]assistant\n<think>`).
            //
            // The marker is DROPPED rather than rendered, and the text before it
            // stays where the walker already put it. Reclassifying it as reasoning
            // would be the better reading, but it is not reachable here: the text
            // is on the wire as `content` by the time the closer arrives, and
            // moving it would SHRINK the snapshot -- which stalls
            // `ServerController.safeStreamDelta` for the rest of the turn. The
            // shape itself is fixed at the source, in the continuation prompt.
            if rest.hasPrefix(markers.endThink) {
                if literalThinkOpened {
                    // The opener was literal prose emitted above, so this
                    // closer is its pair and stays text too.
                    content += markers.endThink
                    literalThinkOpened = false
                }
                cursor = text.index(cursor, offsetBy: markers.endThink.count)
                continue
            }
            // A thinking block. It can only OPEN while nothing visible has been
            // written: the v15 format puts the reasoning block first, so a
            // `[THINK]` after the answer has begun is the model writing about
            // the token, not reopening its reasoning -- treating it as an
            // opener hid the rest of the answer as reasoning.
            if rest.hasPrefix(markers.beginThink), content.isEmpty {
                let bodyStart = text.index(cursor, offsetBy: markers.beginThink.count)
                if let close = text.range(of: markers.endThink, range: bodyStart..<text.endIndex) {
                    reasoning += text[bodyStart..<close.lowerBound]
                    cursor = close.upperBound
                    continue
                }
                // Unterminated: everything except a suffix that could still
                // become the closer is settled text. At the final render
                // nothing can become the closer any more, so nothing is held.
                let body = String(text[bodyStart...])
                let held = isFinal ? 0 : trailingMarkerPrefixLength(body, marker: markers.endThink)
                reasoning += String(body.dropLast(held))
                break walk
            }
            // A tool call: `[TOOL_CALLS]name[ARGS]{json}`.
            if rest.hasPrefix(markers.toolCalls) {
                let bodyStart = text.index(cursor, offsetBy: markers.toolCalls.count)
                // Where the call ends: the end of its JSON object (a marker
                // inside a quoted value is data), or the next `[TOOL_CALLS]`,
                // `[THINK]`, or `</s>`.
                let callEnd = callBoundary(in: text, from: bodyStart, markers: markers)
                let body = text[bodyStart..<callEnd]
                if let call = parseCall(body, markers: markers) {
                    content += NemoChonkReply.canonicalBlock(
                        name: call.name, argumentsJSON: call.argumentsJSON
                    )
                    cursor = callEnd
                    continue
                }
                // Not a parseable call yet: while streaming, hold it; at the
                // final render, keep the bytes verbatim -- the marker included.
                // This used to drop `[TOOL_CALLS]` and replace EVERY `[ARGS]`
                // with a space, including one inside a JSON string, which
                // contradicted the contract that unparseable text is left as
                // the model wrote it.
                guard isFinal else { break walk }
                content += text[cursor..<callEnd]
                cursor = callEnd
                continue
            }
            // Plain text: up to the next marker, or the end. A trailing PARTIAL
            // marker ("[TOOL_", "</s") is held back: settling it now would put
            // it on the wire as text and the next frame would take it back,
            // which is a snapshot that shrinks.
            //
            // A `[THINK]` after the answer began is plain text (see above), so
            // it is consumed here rather than leaving `nextMarker` stuck on it.
            if rest.hasPrefix(markers.beginThink) {
                content += markers.beginThink
                literalThinkOpened = true
                cursor = text.index(cursor, offsetBy: markers.beginThink.count)
                continue
            }
            let next = nextMarker(in: text, from: cursor, markers: markers)
            var chunk = String(text[cursor..<next])
            if next == text.endIndex, !isFinal {
                // `[/THINK]` is in the list because the walker DROPS a stray
                // closer: a frame that emitted a half one as text would take it
                // back when the closer completed, and a snapshot that shrinks
                // stalls `ServerController.safeStreamDelta`.
                let held = trailingMarkerPrefixLength(
                    chunk,
                    markers: [markers.beginThink, markers.endThink, markers.toolCalls, markers.endOfText]
                )
                chunk = String(chunk.dropLast(held))
            }
            content += chunk
            cursor = next
        }
        return NemoChonkReplyParts(
            reasoning: reasoning,
            content: content,
            recognized: true,
            isThinking: !reasoning.isEmpty && content.isEmpty
        )
    }

    // MARK: - Marker scanning

    /// How many leading characters are framing (leading whitespace).
    ///
    /// A leading `<s>` used to be stripped too, on the theory that the
    /// tokenizer might emit a BOS as text. It is not framing: a generation
    /// begins after `[/INST]`, and a turn that starts with an HTML `<s>` tag
    /// (or the literal marker) lost it. Worse, while `<s` was still arriving,
    /// stripping on completion made the streaming snapshot shrink
    /// (`"<s"` -> `"<s>"` -> `"Hello"`), which stalls
    /// `ServerController.safeStreamDelta` for the rest of the turn. With only
    /// whitespace treated as framing, a leading `<s>` is ordinary content and
    /// every prefix of it extends the previous frame.
    static func framingLength(_ text: String, markers: NemoChonkPromptMarkers) -> Int {
        var count = 0
        var index = text.startIndex
        while index < text.endIndex {
            let ch = text[index]
            if ch.isWhitespace {
                index = text.index(after: index)
                count += 1
                continue
            }
            break
        }
        return count
    }

    /// Whether `text` is a prefix of one of the family's openers (a streaming
    /// frame whose first marker is still arriving).
    static func isPartialOpener(_ text: Substring, markers: NemoChonkPromptMarkers) -> Bool {
        let openers = [
            markers.beginThink, markers.endThink, markers.toolCalls, markers.endOfText,
        ]
        for opener in openers where text.count < opener.count {
            if opener.hasPrefix(text) { return true }
        }
        return false
    }

    /// Whether `text` ends with `markers.endOfText`, ignoring trailing
    /// whitespace. A turn's closer is the LAST thing it wrote; a `</s>` inside
    /// an answer is the model writing about the token, not a turn boundary.
    static func endsWithEndOfText(
        _ text: Substring, markers: NemoChonkPromptMarkers
    ) -> Bool {
        var end = text.endIndex
        while end > text.startIndex, text[text.index(before: end)].isWhitespace {
            end = text.index(before: end)
        }
        return text[..<end].hasSuffix(markers.endOfText)
    }

    /// Whether the end-of-text marker at `start` is this turn's closer: nothing
    /// but whitespace follows it.
    static func isTrailingEndOfText(
        in text: String, from start: String.Index, markers: NemoChonkPromptMarkers
    ) -> Bool {
        guard text[start...].hasPrefix(markers.endOfText) else { return false }
        let after = text.index(start, offsetBy: markers.endOfText.count)
        return text[after...].allSatisfy { $0.isWhitespace }
    }

    /// The index of the next structural marker at or after `start`, or the end.
    ///
    /// `[/THINK]` is a candidate too: the walker drops a stray closer, and a
    /// call body cut short by one ends there rather than swallowing the rest of
    /// the turn. `</s>` is a candidate as well, and the walker decides whether
    /// it is the turn's closer or text the model wrote about the token (only a
    /// TRAILING one closes the turn).
    static func nextMarker(
        in text: String, from start: String.Index, markers: NemoChonkPromptMarkers
    ) -> String.Index {
        let candidates = [
            markers.beginThink, markers.endThink, markers.toolCalls, markers.endOfText,
        ]
        var searchFrom = start
        while searchFrom < text.endIndex {
            var best = text.endIndex
            for marker in candidates {
                if let range = text.range(of: marker, range: searchFrom..<text.endIndex),
                   range.lowerBound < best {
                    best = range.lowerBound
                }
            }
            // A canonical block is opaque: a marker inside its argument JSON is
            // data, so the scan resumes after the block's closer.
            if let open = text.range(of: canonicalOpen, range: searchFrom..<text.endIndex),
               open.lowerBound < best {
                if let close = text.range(
                    of: canonicalClose, range: open.upperBound..<text.endIndex
                ) {
                    searchFrom = close.upperBound
                    continue
                }
                // An unterminated `<tool_call>` is malformed, not an infinite
                // opaque region. When its argument JSON has an end, keep THAT
                // payload opaque and resume after it; when it never opened a
                // JSON object, skip only the opener so a following real
                // `[TOOL_CALLS]b[ARGS]` is still seen. An open, unterminated
                // JSON object still holds to the end of the text, because a
                // marker inside an open string is data.
                if let argumentEnd = canonicalArgumentEnd(in: text, from: open.upperBound) {
                    searchFrom = argumentEnd
                    continue
                }
                searchFrom = open.upperBound
                continue
            }
            return best
        }
        return text.endIndex
    }

    /// The end of an unterminated canonical block's JSON argument, if it has
    /// one: find `<function=NAME>`, skip to its `>`, and scan the JSON object.
    ///
    /// `.ended` answers the index past the object, `.unterminated` answers
    /// `text.endIndex` (an open payload is opaque to the end), and a body with
    /// no JSON object answers nil so the caller can skip just the opener.
    static func canonicalArgumentEnd(
        in text: String, from start: String.Index
    ) -> String.Index? {
        guard let fn = text.range(of: "<function=", range: start..<text.endIndex),
              let gt = text[fn.upperBound...].firstIndex(of: ">") else {
            return nil
        }
        let scanStart = text.index(after: gt)
        switch jsonObjectScan(in: text, from: scanStart) {
        case .ended(let end):
            return end
        case .unterminated:
            return text.endIndex
        case .notStarted:
            return nil
        }
    }

    /// Neutralizes literal marker spellings inside a model-written assistant
    /// generation while keeping the turn's own STRUCTURAL markers intact.
    ///
    /// A generation can contain a marker as ordinary text -- an answer about
    /// this family's syntax, an HTML `<s>` tag, or a tool argument that writes
    /// a file containing `[IMG]`. Replaying that text verbatim into the next
    /// turn's prompt lets tekken special-tokenize it: a literal `[IMG]` becomes
    /// token id 10 and the engine's placeholder-count check then refuses every
    /// later turn; `[TOOL_CALLS]`/`[THINK]` become live structure. This walk
    /// keeps the turn's own `[THINK]...[/THINK]`, `[TOOL_CALLS]name[ARGS]json`
    /// and trailing `</s>` markers and neutralizes every marker inside the text
    /// they frame (including a stray `[/THINK]` or a mid-text `</s>`). Inside a
    /// call's argument JSON only the IMAGE markers are neutralized: the model's
    /// own marker bytes there are data (the same rule `NemoChonkPrompt.render`
    /// applies), and the call's whitespace is kept exactly as written.
    ///
    /// A generation with no literal marker is returned byte-for-byte unchanged,
    /// so a pinned prefix is untouched unless it really carries a marker.
    static func neutralizingLiteralMarkers(
        in raw: String, markers: NemoChonkPromptMarkers = .familyDefault
    ) -> String {
        let escaper = NemoChonkPrompt(markers: markers)
        var out = ""
        var cursor = raw.startIndex
        while cursor < raw.endIndex {
            if let blockEnd = canonicalBlockEnd(in: raw, from: cursor) {
                out += escaper.escapedImageMarkers(String(raw[cursor..<blockEnd]))
                cursor = blockEnd
                continue
            }
            let rest = raw[cursor...]
            if rest.hasPrefix(markers.beginThink) {
                // Only the turn's OPENING `[THINK]` is structure. One after
                // visible output is the model writing about the marker, so
                // escape the whole marker rather than leave a live special.
                if out.contains(where: { !$0.isWhitespace }) {
                    out += escaper.escaped(markers.beginThink, includingImagePlaceholder: true)
                    cursor = raw.index(cursor, offsetBy: markers.beginThink.count)
                    continue
                }
                out += markers.beginThink
                let bodyStart = raw.index(cursor, offsetBy: markers.beginThink.count)
                if let close = raw.range(of: markers.endThink, range: bodyStart..<raw.endIndex) {
                    out += escaper.escaped(
                        String(raw[bodyStart..<close.lowerBound]),
                        includingImagePlaceholder: true
                    )
                    out += markers.endThink
                    cursor = close.upperBound
                } else {
                    out += escaper.escaped(
                        String(raw[bodyStart...]), includingImagePlaceholder: true
                    )
                    cursor = raw.endIndex
                }
                continue
            }
            if rest.hasPrefix(markers.toolCalls) {
                let bodyStart = raw.index(cursor, offsetBy: markers.toolCalls.count)
                let callEnd = callBoundary(in: raw, from: bodyStart, markers: markers)
                let body = raw[bodyStart..<callEnd]
                if parseCall(body, markers: markers) != nil,
                   let argsRange = body.range(of: markers.args) {
                    // Keep the model's own spacing around the name and its
                    // argument JSON; neutralize markers in the name (matched
                    // against the registry exactly) and image markers in the
                    // JSON.
                    let nameRegion = raw[bodyStart..<argsRange.lowerBound]
                    out += markers.toolCalls
                    out += escaper.escaped(
                        String(nameRegion), includingImagePlaceholder: true
                    )
                    out += markers.args
                    out += escaper.escapedImageMarkers(String(body[argsRange.upperBound...]))
                } else {
                    // An unparseable call is prose, not structure: escape the
                    // marker too so it cannot become a live special token.
                    out += escaper.escaped(
                        String(raw[cursor..<callEnd]), includingImagePlaceholder: true
                    )
                }
                cursor = callEnd
                continue
            }
            if rest.hasPrefix(markers.endThink) {
                // A stray closer with no opener is text. Escape the WHOLE
                // marker: escaping only its first character leaves the tail
                // as a separate chunk that no longer matches the marker, so
                // the literal survives.
                out += escaper.escaped(markers.endThink, includingImagePlaceholder: true)
                cursor = raw.index(cursor, offsetBy: markers.endThink.count)
                continue
            }
            if rest.hasPrefix(markers.endOfText) {
                let after = raw.index(cursor, offsetBy: markers.endOfText.count)
                if raw[after...].allSatisfy({ $0.isWhitespace }) {
                    out += markers.endOfText
                } else {
                    // A mid-text closer is the model writing about the token;
                    // escape the whole marker so it stays text.
                    out += escaper.escaped(markers.endOfText, includingImagePlaceholder: true)
                }
                cursor = after
                continue
            }
            let next = nextMarker(in: raw, from: cursor, markers: markers)
            // A canonical block is opaque: its argument JSON is data and only
            // the image markers inside it are neutralized (the branch at the
            // top of the loop). `nextMarker` deliberately skips a canonical
            // block, so clamp the text chunk at its opener and let the next
            // iteration handle it -- otherwise the same block was treated
            // differently depending on whether anything preceded it.
            let canonicalStart = raw.range(of: Self.canonicalOpen, range: cursor..<next)?
                .lowerBound
            let chunkEnd = canonicalStart ?? next
            if chunkEnd > cursor {
                out += escaper.escaped(
                    String(raw[cursor..<chunkEnd]), includingImagePlaceholder: true
                )
                cursor = chunkEnd
            } else {
                let nextChar = raw.index(after: cursor)
                out += escaper.escaped(
                    String(raw[cursor..<nextChar]), includingImagePlaceholder: true
                )
                cursor = nextChar
            }
        }
        return out
    }

    /// The index just past a canonical `<tool_call>...</tool_call>` block that
    /// starts at `start`, or nil when no block starts there.
    ///
    /// `canonicalClose` is `</tool_call>` (angle brackets), and it begins with
    /// `</`: `canonicalBlock` writes every `</` in the argument JSON as
    /// `<\/`, so a string argument containing `</tool_call>` or `</function>`
    /// is escaped and cannot end the block early. The first literal
    /// `</tool_call>` after the opener is therefore the real closer. The
    /// square-bracket spelling `[/tool_call]` is ordinary text (it is what
    /// `PromptMarkers` substitutes for untrusted text) and never terminates a
    /// block.
    static func canonicalBlockEnd(in text: String, from start: String.Index) -> String.Index? {
        guard text[start...].hasPrefix(canonicalOpen) else { return nil }
        let bodyStart = text.index(start, offsetBy: canonicalOpen.count)
        guard let close = text.range(of: canonicalClose, range: bodyStart..<text.endIndex) else {
            return nil
        }
        return close.upperBound
    }

    /// Where a call's body ends: the end of its JSON object when the payload
    /// parses, otherwise the next structural marker.
    ///
    /// A payload whose `{` has OPENED and is not closed yet is the one case
    /// that must not fall back to the marker scan. While a tool call's argument
    /// is still streaming, a literal `[TOOL_CALLS]name[ARGS]{}` inside the open
    /// string is DATA -- the model is writing a file that contains this
    /// family's markers, which is ordinary agent work -- and a marker-blind
    /// scan would end the outer call there: `shouldFreeze` would freeze
    /// mid-payload, and at the final render the outer call would be left as
    /// text while the NESTED one became the canonical block that gets executed
    /// (`[TOOL_CALLS]write[ARGS]{"content": "[TOOL_CALLS]foo[ARGS]{}` froze and
    /// ran `foo {}`). The same fallback leaked `[THINK]`/`[/THINK]`/`</s>`
    /// inside an open string into reasoning, content or truncation.
    ///
    /// So: a started-but-unterminated object holds to the END of the text (the
    /// whole rest is this call's payload until it closes), and the marker
    /// fallback is kept only for the no-`[ARGS]` name case and for a payload
    /// that has not started at all.
    static func callBoundary(
        in text: String, from start: String.Index, markers: NemoChonkPromptMarkers
    ) -> String.Index {
        // The next structural marker ends this call's region: a `[TOOL_CALLS]`
        // or `[THINK]` before any `[ARGS]` is the NEXT block, not this call's
        // name. Searching past it swallowed the next call into the first one's
        // name (`[TOOL_CALLS]a [TOOL_CALLS]b[ARGS]{...}` parsed as tool
        // `a [TOOL_CALLS]b`).
        let limit = nextMarker(in: text, from: start, markers: markers)
        // Find the `[ARGS]` marker, then the JSON object that follows it.
        guard let args = text.range(of: markers.args, range: start..<limit) else {
            return limit
        }
        switch jsonObjectScan(in: text, from: args.upperBound) {
        case .ended(let end):
            // The call ends after the object; a following marker is the next
            // block's.
            return end
        case .unterminated:
            // The payload opened and has not closed: everything to the end of
            // the text is its body. A marker inside it is a string's data.
            return text.endIndex
        case .notStarted:
            return limit
        }
    }

    /// What a JSON object at `start` turned out to be.
    enum JSONObjectScan: Equatable {
        /// No `{` after the whitespace: the payload has not begun.
        case notStarted
        /// A `{` opened and the object never closed.
        case unterminated
        /// The index just past the balanced object.
        case ended(String.Index)
    }

    /// Scans a JSON object starting at `start` (after whitespace), string-aware.
    ///
    /// `notStarted` and `unterminated` are different answers: a payload that
    /// has not begun may still be followed by the next block's marker, while an
    /// OPEN object's markers are data.
    static func jsonObjectScan(in text: String, from start: String.Index) -> JSONObjectScan {
        let utf8 = text.utf8
        var index = start
        while index < text.endIndex, text[index].isWhitespace {
            index = text.index(after: index)
        }
        guard index < text.endIndex, text[index] == "{" else { return .notStarted }
        var depth = 0
        var inString = false
        var escaped = false
        var cursor = index
        // Scanned as UTF-8 bytes rather than Characters: a Character is a
        // grapheme cluster, so a string value that begins with a combining
        // mark (`{"a": "\u{0301}x"}`) merges its opening quote with the mark
        // and the quote test never fires. ASCII bytes cannot appear inside a
        // multi-byte sequence, so byte-wise is exact.
        while cursor < text.endIndex {
            let byte = utf8[cursor]
            if inString {
                if escaped { escaped = false }
                else if byte == 0x5C { escaped = true }
                else if byte == 0x22 { inString = false }
            } else {
                if byte == 0x22 { inString = true }
                else if byte == 0x7B { depth += 1 }
                else if byte == 0x7D {
                    depth -= 1
                    if depth == 0 { return .ended(utf8.index(after: cursor)) }
                }
            }
            cursor = utf8.index(after: cursor)
        }
        return .unterminated
    }

    /// The index just past a balanced JSON object starting at `start` (after
    /// whitespace), or nil when the object is unterminated or malformed.
    static func jsonObjectEnd(in text: String, from start: String.Index) -> String.Index? {
        guard case .ended(let end) = jsonObjectScan(in: text, from: start) else { return nil }
        return end
    }

    /// One call's body (`name[ARGS]{json}`) as a name and its argument JSON.
    static func parseCall(
        _ body: Substring, markers: NemoChonkPromptMarkers
    ) -> (name: String, argumentsJSON: String)? {
        guard let args = body.range(of: markers.args) else { return nil }
        let name = body[body.startIndex..<args.lowerBound]
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else { return nil }
        let json = body[args.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines)
        guard let data = json.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        _ = object
        return (name, json)
    }

    /// The canonical block every other family puts in `content`:
    /// `<tool_call><function=NAME>{...}</function></tool_call>`.
    ///
    /// The argument JSON's `</` is written as `<\/` -- JSON's own escape for
    /// `/`, so the parsed value is unchanged. The consumers of this block are
    /// NOT JSON-aware: `StreamingToolParser.parseStreamingToolCalls` matches
    /// `<function=([^>]+)>([\s\S]*?)</function>` and `AgentHarness.parseToolCalls`
    /// matches `<tool_call>([\s\S]*?)</tool_call>`, both non-greedy, so a string
    /// argument containing `</function>` or `</tool_call>` ended the block
    /// inside the JSON: the body was not valid JSON (the call was dropped or
    /// misparsed by the `<parameter=...>` harvester), and the recorded call was
    /// truncated with the remainder left as prose in the history rebuild,
    /// losing the pinned prefix.
    ///
    /// `canonicalCalls` undoes the one spelling on extraction, so the model's
    /// own bytes are what history replay renders back into the prompt -- the
    /// escape must not leak into `rawArguments` (it did once, and the model
    /// then saw `{"content": "<\/div>"}` instead of what it wrote).
    static func canonicalBlock(name: String, argumentsJSON: String) -> String {
        let escapedJSON = Self.applyingCanonicalEscape(argumentsJSON)
        return "<tool_call><function=" + escapedCallName(name) + ">" + escapedJSON
            + "</function></tool_call>"
    }

    /// The name half of `canonicalBlock`'s escape: `&` first so the entity
    /// spelling is reversible, then the two angle brackets the block's
    /// `<function=…>` framing is parsed with.
    static func escapedCallName(_ name: String) -> String {
        name.replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
    }

    /// The inverse of `escapedCallName`. `&lt;`/`&gt;` are undone before
    /// `&amp;` so an original literal `&lt;` (escaped as `&amp;lt;`) comes
    /// back as `&lt;` rather than as `<`.
    static func unescapedCallName(_ name: String) -> String {
        name.replacingOccurrences(of: "&lt;", with: "<")
            .replacingOccurrences(of: "&gt;", with: ">")
            .replacingOccurrences(of: "&amp;", with: "&")
    }

    /// `</` -> `<\/` and a pre-existing `\/` -> `\\/`, in one left-to-right
    /// pass.
    ///
    /// The second half is what makes the escape REVERSIBLE: without it a model
    /// that wrote JSON's own `\/` spelling of `/` could not be told from one
    /// whose `</` was escaped, and the undo rewrote the model's bytes.
    static func applyingCanonicalEscape(_ text: String) -> String {
        var out = ""
        out.reserveCapacity(text.count)
        var index = text.startIndex
        while index < text.endIndex {
            let rest = text[index...]
            if rest.hasPrefix("</") {
                out += "<\\/"
                index = text.index(index, offsetBy: 2)
                continue
            }
            if rest.hasPrefix("\\/") {
                out += "\\\\/"
                index = text.index(index, offsetBy: 2)
                continue
            }
            out.append(text[index])
            index = text.index(after: index)
        }
        return out
    }

    /// Whether `text` completes a tool call, i.e. whether an agent turn should
    /// freeze on it.
    ///
    /// The rule is the same one `parseCall` uses: a `[TOOL_CALLS]` block whose
    /// payload is a COMPLETE, parseable JSON object with a non-empty name. A
    /// truncated payload freezes nothing and stays as prose -- the freeze is
    /// what stops the turn, so a half-written call must not stop it.
    public static func shouldFreeze(
        _ text: String, markers: NemoChonkPromptMarkers = .familyDefault
    ) -> Bool {
        guard text.contains(markers.toolCalls) else { return false }
        // A call spelled inside a reasoning block is not a call: the splitter
        // puts that block in `reasoning` and its `content` has no call, so a
        // freeze derived from the raw text would stop the turn with nothing to
        // parse. The system prompt's own worked example is a `[TOOL_CALLS]`
        // block a thinking model can echo. Scan only outside
        // `[THINK]...[/THINK]` -- and only a LEADING `[THINK]` block counts:
        // `split` treats a `[THINK]` after visible output as literal prose (the
        // model writing about the marker), so a call after one is live text
        // that `split` will canonicalize and the engine will execute. Hiding it
        // here made the freeze and the canonicalization disagree.
        //
        // The walk is the splitter's own: a canonical `[tool_call]` block is
        // opaque (its argument JSON is data), a leading think block hides what
        // it encloses, and a call's region is `callBoundary`'s -- which holds an
        // OPEN payload to the end of the text, so a `[TOOL_CALLS]` spelled
        // inside a still-streaming argument string cannot freeze the turn on
        // the nested call.
        var cursor = text.index(
            text.startIndex, offsetBy: framingLength(text, markers: markers)
        )
        var hasContent = false
        while cursor < text.endIndex {
            if let blockEnd = canonicalBlockEnd(in: text, from: cursor) {
                hasContent = true
                cursor = blockEnd
                continue
            }
            if text[cursor...].hasPrefix(markers.beginThink) {
                if hasContent {
                    // Literal prose after visible output: `split` keeps it in
                    // `content`, so the scan continues past the whole marker.
                    cursor = text.index(cursor, offsetBy: markers.beginThink.count)
                    continue
                }
                let bodyStart = text.index(cursor, offsetBy: markers.beginThink.count)
                guard let close = text.range(
                    of: markers.endThink, range: bodyStart..<text.endIndex
                ) else { return false }
                cursor = close.upperBound
                continue
            }
            if text[cursor...].hasPrefix(markers.toolCalls) {
                let bodyStart = text.index(cursor, offsetBy: markers.toolCalls.count)
                let callEnd = callBoundary(in: text, from: bodyStart, markers: markers)
                if parseCall(text[bodyStart..<callEnd], markers: markers) != nil { return true }
                hasContent = true
                cursor = max(callEnd, bodyStart)
                continue
            }
            let next = nextMarker(in: text, from: cursor, markers: markers)
            if next > cursor {
                // Any text before the next marker is visible output, so a later
                // `[THINK]` is prose.
                hasContent = true
            }
            cursor = next > cursor ? next : text.index(after: cursor)
        }
        return false
    }

    /// The canonical block's opener and closer, as the shared parser reads
    /// them: angle brackets, the form every other family emits and the one
    /// `ChatDetailView.cleanedMarkdown` and
    /// `AgentHarness.responseTextWithoutToolCalls` strip.
    static let canonicalOpen = "<tool_call>"
    static let canonicalClose = "</tool_call>"

    /// Undoes `canonicalBlock`'s `</` -> `<\/` escape.
    ///
    /// The escape exists so a non-JSON-aware consumer's non-greedy closer
    /// cannot end the block inside a string argument. EVERY decoder of the
    /// block has to undo it, or the model's own bytes are lost: `canonicalCalls`
    /// does, and so does the engine's `StreamingToolParser` path, which takes
    /// the `<function=...>` body VERBATIM as `rawArguments` -- and
    /// `rawArguments` is what the history rebuild writes back into the prompt.
    /// Without this the rebuilt prompt carried `<\/div>` where the model wrote
    /// `</div>`, so the prefix pin was lost on any call whose argument held a
    /// closing tag (HTML, XML, a regex, a path).
    static func unescapedArgumentJSON(_ json: String) -> String {
        guard json.contains("<\\/") || json.contains("\\\\/") else { return json }
        return Self.undoingCanonicalEscape(json)
    }

    /// The inverse of `canonicalBlock`'s escape, as a single left-to-right pass.
    ///
    /// `canonicalBlock` writes `</` as `<\/` AND a pre-existing `\/` as
    /// `\\/`, so the two are distinguishable: a blind replace pair is NOT
    /// reversible, because a model that legitimately wrote `{"p": "a<\/b"}`
    /// (JSON's own `\/` is a legal spelling of `/`) had its own bytes
    /// rewritten to `a</b` by a blind undo. The model's bytes are what the
    /// history rebuild replays into the prompt, so the round trip has to be
    /// exact.
    static func undoingCanonicalEscape(_ text: String) -> String {
        var out = ""
        out.reserveCapacity(text.count)
        var index = text.startIndex
        while index < text.endIndex {
            let rest = text[index...]
            if rest.hasPrefix("<\\/") {
                out += "</"
                index = text.index(index, offsetBy: 3)
                continue
            }
            if rest.hasPrefix("\\\\/") {
                out += "\\/"
                index = text.index(index, offsetBy: 3)
                continue
            }
            out.append(text[index])
            index = text.index(after: index)
        }
        return out
    }

    /// The same undo for the calls the shared parser read out of the canonical
    /// block.
    ///
    /// `StreamingToolParser.parseStreamingToolCalls` takes the `<function=...>`
    /// body VERBATIM as `rawArguments` (it is JSON-aware only enough to decode
    /// `arguments`), so the block's `</` -> `<\/` escape rides into the
    /// recorded call. `rawArguments` is what the history rebuild writes back
    /// into the prompt, so without this the rebuilt prompt carried `<\/div>`
    /// where the model wrote `</div>` and the prefix pin was lost on any call
    /// whose argument held a closing tag.
    ///
    /// The undo is HERE rather than in the shared parser because the escape is
    /// this family's: another family's model can write `<\/` itself (JSON's
    /// own `\/` is a legal spelling of `/`), and rewriting that would change
    /// bytes the model really emitted.
    static func unescapedCalls(_ calls: [ParsedToolCall]) -> [ParsedToolCall] {
        calls.map { call in
            let unescaped = unescapedArgumentJSON(call.rawArguments)
            let name = unescapedCallName(call.name)
            // `arguments` has to be re-decoded from the UNESCAPED JSON, not
            // carried over: `StreamingToolParser` decoded the escaped body, so
            // a model-written JSON `\/` (which `canonicalBlock` escapes to
            // `\\/` so the undo is reversible) came out with literal
            // backslashes (`https:\/\/example.com`). `rawArguments` is fixed
            // above; the tool executes `arguments`, so both have to be.
            let arguments: [String: Any]
            if let data = unescaped.data(using: .utf8),
               let decoded = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                arguments = decoded
            } else {
                arguments = call.arguments
            }
            return ParsedToolCall(
                name: name, arguments: arguments,
                rawArguments: unescaped, rawText: call.rawText
            )
        }
    }

    /// The calls the engine's NemoChonk branch records for a finished turn.
    ///
    /// ONE function, so the gate that pins the escape undo exercises the
    /// wiring the engine actually runs rather than a copy of it: the shared
    /// parser reads the canonical block out of the reply's `content`, and the
    /// block's `</` -> `<\/` escape is undone before the calls are handed on.
    /// `rawArguments` is what the history rebuild writes back into the prompt,
    /// so a call whose argument holds a closing tag must carry the model's own
    /// bytes or the prefix pin is lost.
    ///
    /// Not `@MainActor`: neither `StreamingToolParser` nor `ParsedToolCall` has
    /// any isolated state, and this is called from the engine's detached turn
    /// task. Marking it MainActor-isolated only produced a warning the Swift 6
    /// language mode would turn into an error.
    static func parsedCalls(
        from content: String
    ) -> (calls: [ParsedToolCall], brokenFragments: [String]) {
        let parsed = StreamingToolParser.shared.parseStreamingToolCalls(
            from: content, format: .qwenXML
        )
        return (calls: unescapedCalls(parsed.calls), brokenFragments: parsed.brokenFragments)
    }

    /// `text` with every LEADING `[THINK]...[/THINK]` block removed.
    ///
    /// A thinking model reasons about the syntax it was shown -- the system
    /// prompt's own worked example is a `[TOOL_CALLS]` block -- so a recovery
    /// check that scans the raw text for call markers would turn an ordinary
    /// answer that quoted the example into a "truncated call" turn. An
    /// unterminated `[THINK]` hides everything after it: that part is still
    /// reasoning.
    ///
    /// Only the leading blocks are reasoning: `split` treats a `[THINK]` after
    /// visible output as literal prose, so a call marker after one is live text
    /// and must stay visible to the recovery check.
    static func textOutsideThinking(
        in text: String, markers: NemoChonkPromptMarkers = .familyDefault
    ) -> String {
        var cursor = text.index(
            text.startIndex, offsetBy: framingLength(text, markers: markers)
        )
        while cursor < text.endIndex, text[cursor...].hasPrefix(markers.beginThink) {
            let bodyStart = text.index(cursor, offsetBy: markers.beginThink.count)
            guard let close = text.range(of: markers.endThink, range: bodyStart..<text.endIndex) else {
                return ""
            }
            cursor = close.upperBound
        }
        return String(text[cursor...])
    }

    /// The canonical call blocks in `content`, as tool calls with their
    /// argument JSON verbatim.
    static func canonicalCalls(in content: String) -> [NemoChonkToolCall] {
        var calls: [NemoChonkToolCall] = []
        var cursor = content.startIndex
        while let open = content.range(of: canonicalOpen, range: cursor..<content.endIndex) {
            guard let close = content.range(
                of: canonicalClose, range: open.upperBound..<content.endIndex
            ) else { break }
            let body = content[open.upperBound..<close.lowerBound]
            if let fn = body.range(of: "<function="),
               let gt = body[fn.upperBound...].firstIndex(of: ">") {
                let name = unescapedCallName(String(body[fn.upperBound..<gt]))
                var json = String(body[body.index(after: gt)..<body.endIndex])
                if json.hasSuffix("</function>") {
                    json = String(json.dropLast("</function>".count))
                }
                // `canonicalBlock` writes `</` as `<\/` so that a
                // non-JSON-aware consumer's non-greedy closer cannot end the
                // block inside a string argument. Undo that one spelling here
                // so the model's own bytes are what `rawArguments` carries and
                // what history replay renders back into the prompt.
                calls.append(NemoChonkToolCall(
                    name: name, argumentsJSON: unescapedArgumentJSON(json)
                ))
            }
            cursor = close.upperBound
        }
        return calls
    }

    /// `content` with every COMPLETE canonical call block removed.
    ///
    /// An unterminated `<tool_call>` opener is not a block: `split` keeps the
    /// text from that opener onward as content, so this keeps it too rather
    /// than dropping the trailing prose the model wrote.
    static func removingCanonicalBlocks(_ content: String) -> String {
        var kept = ""
        var cursor = content.startIndex
        while let open = content.range(of: canonicalOpen, range: cursor..<content.endIndex) {
            kept += content[cursor..<open.lowerBound]
            guard let close = content.range(
                of: canonicalClose, range: open.upperBound..<content.endIndex
            ) else {
                kept += content[open.lowerBound...]
                cursor = content.endIndex
                break
            }
            cursor = close.upperBound
        }
        kept += content[cursor...]
        return kept
    }

    /// How many trailing characters of `text` could still become `marker`.
    static func trailingMarkerPrefixLength(_ text: String, marker: String) -> Int {
        var length = min(text.count, marker.count - 1)
        while length > 0 {
            if text.hasSuffix(String(marker.prefix(length))) { return length }
            length -= 1
        }
        return 0
    }

    /// The longest trailing partial match over several markers: the number of
    /// characters a streaming frame has to hold back so a marker arriving one
    /// character at a time never appears as text first.
    static func trailingMarkerPrefixLength(_ text: String, markers: [String]) -> Int {
        markers.map { trailingMarkerPrefixLength(text, marker: $0) }.max() ?? 0
    }
}
