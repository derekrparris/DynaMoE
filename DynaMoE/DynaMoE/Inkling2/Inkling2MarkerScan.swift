//
//  Inkling2MarkerScan.swift
//  DynaMoE
//
//  Where one of this family's message blocks ends.
//
//  Every marker this checkpoint writes is an ADDED TOKEN, so a marker can also
//  appear inside a value the model wrote: a tool call's JSON argument that
//  carries a marker, a text block quoting the dialect, a tool result the model
//  is reading back. Scanning for the next `<|end_message|>` and calling that the
//  block's end therefore reads DATA as FRAMING, and four readers used to do
//  exactly that, each with its own copy of the scan and its own symptom:
//
//    * `Inkling2ToolDialect.callBlocks` ended the block inside the argument, so
//      a complete call whose JSON quoted the marker parsed as nothing: no
//      freeze, no execution, and the text left as prose.
//    * `Inkling2Reply.split` emitted a still-arriving payload's text up to the
//      interior marker, and the next frame -- the one where the object closed
//      and the payload parsed -- replaced that text with the canonical call
//      block. The snapshot SHRANK, and `ServerController.safeStreamDelta`
//      answers "" for every later delta of a turn whose snapshot stopped
//      extending what was sent, so one argument carrying a marker stalled the
//      rest of the turn's stream.
//    * `Inkling2Reply.removingCallBlocks` cut the call at the interior marker,
//      kept the half as the model's prose, and the turn's call was then
//      rendered AGAIN from its own record: twice into the prompt.
//    * `Inkling2Prompt.blockBody` truncated the same way, so a rendered turn
//      carrying a marker in its text did not round-trip through
//      `splitRenderedAssistantTurn` and the follow-up lost the pinned prefix.
//
//  One rule answers all four, and it is the payload's own shape rather than a
//  wider marker set: a block that carries the invoke marker ends where its JSON
//  OBJECT ends (a `}` inside a quoted value is data, so the scanner tracks
//  strings and escapes), and a block that does not ends at the first closer that
//  could actually END it -- one followed by another block, by the sampler's end
//  marker, or by nothing, because an interior marker in a text body is followed
//  by more text and no block can follow that.
//
//  Two bounds keep that rule from swallowing a turn, and both came from review:
//
//    * A block that OPENS with a content marker is content by construction, so
//      the JSON rule never runs over its body. A reasoning block that mentioned
//      the invoke marker and left a `{` open used to mask every call after it.
//    * The payload scan is bounded by the BLOCK. It gives up at the first
//      structural marker met outside a JSON string, because a payload's brace
//      always closes before its block does. Scanning to the end of the text made
//      one unbalanced brace hide the rest of the turn for ever.
//
//  Pure logic: no weights, no state. Nothing here decides whether a block IS a
//  call -- `Inkling2ToolDialect.callBlock` still owns that -- only where the
//  bytes of one block stop.
//

import Foundation

nonisolated public enum Inkling2MarkerScan {

    /// Every content marker this family can put after a role marker, in one
    /// place: the blocks whose BODY is content rather than a call payload.
    ///
    /// A block that opens with one of these is never a call, whatever its body
    /// goes on to quote -- `split`, `blockEnd` and the prompt's own reducer all
    /// ask this one question, which is what stops a reasoning block that
    /// mentions the invoke marker from being read as a payload.
    static func contentOpeners(_ markers: Inkling2PromptMarkers) -> [String] {
        [
            markers.contentText, markers.contentThinking, markers.contentImage,
            markers.contentInvokeToolText, markers.contentXML, markers.contentToolError
        ]
    }

    /// How one message block ends, as far as the text so far says.
    public enum BlockEnd: Equatable {
        /// The block's own `<|end_message|>`, as the range of the marker.
        case closer(Range<String.Index>)
        /// The block carries a call payload whose JSON object has not closed.
        /// Its kind is not decidable until it does, so nothing from this block
        /// is settled text yet.
        case payloadOpen
        /// The block carries a call payload that will never be framed: the JSON
        /// object closed and no closer followed it (`resume` is just past the
        /// object), so markers from `resume` on are framing again.
        case payloadAbandoned(resume: String.Index)
        /// No closer and no payload: the block is still being written.
        case unwritten
    }

    /// Where the message block whose body starts at `bodyStart` ends.
    ///
    /// `payload` says whether this block is EXPECTED to be a tool call. A caller
    /// that already knows (the renderer's call branch, the dialect's parser)
    /// passes true so the JSON rule applies; a caller reading a text or
    /// reasoning block passes false, because a text body that quotes the invoke
    /// marker is prose and must not be held back as an unfinished payload.
    ///
    /// `limit` bounds the scan to a slice of `text` (the caller may hand a
    /// substring's own end); the continuation lookahead reads past it, which is
    /// what lets the last block of a turn be its own closer.
    public static func blockEnd(
        in text: String,
        from bodyStart: String.Index,
        payload: Bool,
        limit: String.Index? = nil,
        markers: Inkling2PromptMarkers = .familyDefault,
        isFinal: Bool = true,
        settlesInOrder: Bool = false
    ) -> BlockEnd {
        let end = min(limit ?? text.endIndex, text.endIndex)
        guard bodyStart < end else { return .unwritten }
        let firstCloser = text.range(of: markers.endMessage, range: bodyStart..<end)
        // The first thing that opens ANOTHER block bounds every scan that looks
        // inside this one: a marker from the block after this one is not this
        // block's business. Without the bound the payload search below reached
        // into a later block and re-read an already-settled prose block as an
        // unfinished call the moment that block's invoke marker completed --
        // its content went from "lead " back to "", and `safeStreamDelta`
        // answers "" for every delta after a snapshot shrinks.
        let nextOpener = firstStructuralOpener(
            in: text, from: bodyStart, limit: end, markers: markers
        )
        // A block that OPENS with a content marker is content by construction,
        // whatever its body goes on to quote. This is the structural half of the
        // prose rule below: every block in this family begins with a role
        // marker, so the marker right after it is what says which kind it is --
        // and a reasoning block that mentions the invoke marker (a model
        // explaining the dialect, a file it read) is not a call, so the JSON
        // rule must not run over its text at all.
        let opensContent = contentOpeners(markers).contains {
            text[bodyStart...].hasPrefix($0)
        }
        if payload, !opensContent {
            // The payload's own region: the invoke marker has to precede a
            // closer for this block to be a call at all. A payload's first
            // closer is usually INSIDE one of its strings, which is the defect
            // this whole file exists to answer, so the bound is the marker.
            let payloadLimit = min(firstCloser?.lowerBound ?? end, nextOpener?.lowerBound ?? end)
            if let invoke = text.range(
                of: markers.contentInvokeToolJSON, range: bodyStart..<payloadLimit
            ) {
                // An invoke marker followed by something that is not a `{` is
                // PROSE -- the model quoting the dialect, a file explaining it --
                // and not a payload at all, so the block ends at its closer like
                // any other body. Without this, one turn that mentioned the
                // marker in text and then made a real call read as an unfinished
                // payload to every frame and the call never froze.
                var payloadStart = invoke.upperBound
                while payloadStart < end, text[payloadStart].isWhitespace {
                    payloadStart = text.index(after: payloadStart)
                }
                if payloadStart == end || text[payloadStart] == "{" {
                    // Bounded by the BLOCK, not by the end of the turn: the
                    // scan gives up at the first structural marker it meets
                    // outside a JSON string, because that marker arrived before
                    // the brace closed and a payload's brace always closes
                    // before its block does. Scanning to the end of the text
                    // instead left one unbalanced `{` after a prose mention of
                    // the marker with depth 1 for ever, so every later frame of
                    // that turn read `.payloadOpen`, `callBlocks` returned
                    // nothing, no call froze and the reduction withheld the rest
                    // of the stream.
                    switch jsonObjectEnd(
                        in: text, from: invoke.upperBound, limit: end,
                        boundaries: structuralOpeners(markers)
                    ) {
                    case .closed(let objectEnd):
                        if let closer = text.range(of: markers.endMessage, range: objectEnd..<end),
                           text[objectEnd..<closer.lowerBound].allSatisfy({ $0.isWhitespace }) {
                            return .closer(closer)
                        }
                        return .payloadAbandoned(resume: objectEnd)
                    case .open:
                        return .payloadOpen
                    case .interrupted(let at):
                        // The object never closed before framing resumed, so the
                        // invoke marker was prose. The block ends the way any
                        // other body does: at its own closer, or at the opener
                        // that ended it.
                        if text[at...].hasPrefix(markers.endMessage) {
                            let close = text.index(at, offsetBy: markers.endMessage.count)
                            return .closer(at..<close)
                        }
                        return .payloadAbandoned(resume: at)
                    }
                }
            }
        }
        guard let firstCloser else { return .unwritten }
        // The streaming reducer asks for a cut that settles in ORDER, because a
        // snapshot may not take text back: the frames before this closer had no
        // closer to read, so they split at the next block's opener and already
        // sent that prose. Returning the closer now would re-read the span
        // between the opener and the closer as one opaque body -- a snapshot
        // that is longer but no longer extends what was sent, which stalls the
        // rest of the stream. Cutting at the opener reproduces the earlier
        // reading exactly.
        //
        // It is OFF by default because the other readers want the opposite: a
        // rendered turn may QUOTE any marker, and `splitRenderedAssistantTurn`
        // has to rebuild the body the renderer wrote.
        if settlesInOrder, let nextOpener, nextOpener.lowerBound < firstCloser.lowerBound {
            return .payloadAbandoned(resume: nextOpener.lowerBound)
        }
        // The fallback is reported as a closer either way; a caller that settles
        // text asks `closerEndsBlock` before advancing past it.
        //
        // A structural opener before the closer is deliberately NOT treated as
        // abandoning the block here. A body may QUOTE any marker -- the
        // renderer writes its body verbatim, and `splitRenderedAssistantTurn`
        // has to rebuild a turn whose answer contains one -- so an opener
        // inside a body is indistinguishable from the next block's, and cutting
        // at it refused text this family's own renderer produced. The cost is
        // the other reading (two blocks where the first was never closed); the
        // reply reducer bounds that by settling decided prose in order.
        return .closer(
            framedCloser(
                in: text, first: firstCloser, limit: end, markers: markers, isFinal: isFinal
            ).range
        )
    }

    /// Every marker that opens or ends a block, in one place.
    ///
    /// A block ends at its own closer or at the marker that opens the next thing
    /// -- another role marker, a content marker, or the sampler's end marker --
    /// and which comes first says whether the block was closed or abandoned.
    /// The list is shared so the readers cannot drift apart on what counts.
    ///
    /// EVERY content marker is here, not only text and thinking: the vocabulary
    /// also has `content_image`, `content_invoke_tool_text`, `content_xml` and
    /// `content_tool_error`, and a block that opens with one of those ends where
    /// the next one begins exactly the same way. Leaving them out meant such a
    /// block's marker was read as part of the previous block's body and reached
    /// the client as control syntax.
    static func structuralOpeners(_ markers: Inkling2PromptMarkers) -> [String] {
        [markers.endMessage, markers.model, markers.contentModelEndSampling, markers.beginOfText]
            + contentOpeners(markers)
    }

    /// The first structural opener at or after `start`, bounded by `limit`.
    ///
    /// The same set `boundary` scans, without its closer refinement: a caller
    /// that only needs "where does the NEXT block begin" must not be told that a
    /// quoted closer ends this one.
    static func firstStructuralOpener(
        in text: String, from start: String.Index, limit: String.Index,
        markers: Inkling2PromptMarkers
    ) -> Range<String.Index>? {
        var first: Range<String.Index>?
        for opener in structuralOpeners(markers) {
            guard let found = text.range(of: opener, range: start..<limit) else { continue }
            if first == nil || found.lowerBound < first!.lowerBound { first = found }
        }
        return first
    }

    /// The role marker a `.closer` answer really belongs to, when the block it
    /// spans was never framed.
    ///
    /// A body can contain another MESSAGE BLOCK: the model wrote a role marker,
    /// never closed it, and went on writing. The closer the scan found is then
    /// the NESTED block's own, and a reader that walks blocks to execute or
    /// delete calls skips a complete call by advancing past it -- the call's
    /// name parses as the whole nested span, so it is not a call, the turn never
    /// freezes, the tool never runs, and the history keeps the call as prose
    /// while the reply renders it again from its record.
    ///
    /// A block that opens with a CONTENT marker is left alone: it is content by
    /// construction, and a call example quoted inside it is a different
    /// question (the reply reducer settles it one way, the executor reads it the
    /// other) than an unframed block that swallowed the next one.
    ///
    /// An invoke marker BEFORE the nested role marker means that marker sits
    /// inside a call's name or payload, so the closer is that call's own.
    static func nestedRoleMarker(
        in text: String, bodyStart: String.Index, closer: String.Index,
        markers: Inkling2PromptMarkers
    ) -> String.Index? {
        guard !contentOpeners(markers).contains(where: { text[bodyStart...].hasPrefix($0) }),
              let nested = text.range(of: markers.model, range: bodyStart..<closer)
        else { return nil }
        if let invoke = text.range(of: markers.contentInvokeToolJSON, range: bodyStart..<closer),
           invoke.lowerBound < nested.lowerBound {
            return nil
        }
        return nested.lowerBound
    }

    /// The boundary a block that is NOT a payload ends at: the first structural
    /// marker at or after `start`, with one refinement.
    ///
    /// A body that QUOTES this family's closer puts one inside the block, and
    /// cutting there truncated the model's own text -- `before <|end_message|>
    /// after` lost everything from the quoted marker on, both on the wire and in
    /// the final answer. So when the first structural marker is a closer, the one
    /// that counts is the first closer whose SUCCESSOR could follow a block
    /// (another role marker, the sampler's end marker, or nothing), because an
    /// interior marker is followed by more text and no block can follow that. A
    /// non-closer opener still wins when it comes first: that is another block
    /// starting, and this one can never be completed.
    ///
    /// `isCloser` says which kind the answer is, so a caller can consume a closer
    /// and leave another opener for its own loop, and `decided` says whether that
    /// closer really ends the block or is only where the text stops today
    /// (`closerEndsBlock`). A caller that settles text must not settle PAST an
    /// undecided one: the next character can make it interior, and a snapshot may
    /// not take text back.
    static func boundary(
        in text: String, from start: String.Index, markers: Inkling2PromptMarkers,
        isFinal: Bool = true
    ) -> (range: Range<String.Index>, isCloser: Bool, decided: Bool)? {
        var first: Range<String.Index>?
        for opener in structuralOpeners(markers) {
            guard let found = text.range(of: opener, range: start..<text.endIndex) else { continue }
            if first == nil || found.lowerBound < first!.lowerBound {
                first = found
            }
        }
        guard let first else { return nil }
        guard text[first.lowerBound...].hasPrefix(markers.endMessage) else {
            // A quoted end-sampling marker inside a body is data, exactly like a
            // quoted closer: a block that goes on to close was never ended by
            // it, so the closer decides where the body stops.
            if text[first.lowerBound...].hasPrefix(markers.contentModelEndSampling),
               let closer = text.range(
                   of: markers.endMessage, range: first.upperBound..<text.endIndex
               ) {
                let framed = framedCloser(
                    in: text, first: closer, limit: text.endIndex,
                    markers: markers, isFinal: isFinal
                )
                return (framed.range, true, framed.decided)
            }
            return (first, false, true)
        }
        let framed = framedCloser(
            in: text, first: first, limit: text.endIndex, markers: markers, isFinal: isFinal
        )
        return (framed.range, true, framed.decided)
    }

    /// The first closer that could END a block rather than sit inside it, and
    /// whether it really does.
    ///
    /// A closer followed by more text is that text's data -- the model wrote the
    /// marker, then kept writing -- because no block can follow a body except
    /// another marker that opens one. When NO closer is followed by one of those,
    /// the first closer is answered as a FALLBACK with `decided == false`: the
    /// turn is not (yet) a shape this family's framing describes, and the caller
    /// decides what to do with an end it cannot commit to.
    ///
    /// `decided` is what keeps a STREAM honest, and it is why `rest.isEmpty` is
    /// not enough. A frame that ends exactly ON a closer used to count as decided
    /// -- the closer was the block's end because nothing followed it yet -- and
    /// the NEXT character could make that same closer interior (`before
    /// <|end_message|> after`, one byte at a time). The snapshot then jumped
    /// forwards to the marker-inclusive answer and back, and
    /// `ServerController.safeStreamDelta` answers "" for every delta of a turn
    /// whose snapshot stopped extending: the reviewer's `before  after` stall.
    /// Nothing after an undecided closer is settled, and a frame that ends on one
    /// settles only what precedes it.
    ///
    /// The successor set is every opener EXCEPT another closer: two closers in a
    /// row is not a shape this template writes, so the second is data rather
    /// than the first's successor. Every content marker counts, because any of
    /// them may open the block that follows -- a text block quoting the closer
    /// before a `content_tool_error` block used to be cut at the wrong marker.
    private static func framedCloser(
        in text: String,
        first: Range<String.Index>,
        limit: String.Index,
        markers: Inkling2PromptMarkers,
        isFinal: Bool
    ) -> (range: Range<String.Index>, decided: Bool) {
        let successors = structuralOpeners(markers).filter { $0 != markers.endMessage }
        var cursor = first.lowerBound
        while let candidate = text.range(of: markers.endMessage, range: cursor..<limit) {
            // `rest.isEmpty` is a decision only once the turn is over: while it
            // is streaming, the next character decides whether this closer ended
            // the block or sits inside it.
            if closerEndsBlock(candidate, in: text, isFinal: isFinal, markers: markers) {
                return (candidate, true)
            }
            cursor = candidate.upperBound
        }
        return (first, false)
    }

    /// True when `closer` can be the END of its block: the marker that opens the
    /// next one comes right after it -- with framing whitespace allowed between
    /// them, which the template's own head logic also treats as framing -- or,
    /// once the turn is over, nothing does. One rule, asked by `framedCloser`
    /// and by the reduction, so an undecided end cannot mean two things.
    static func closerEndsBlock(
        _ closer: Range<String.Index>, in text: String, isFinal: Bool,
        markers: Inkling2PromptMarkers = .familyDefault
    ) -> Bool {
        let rest = text[closer.upperBound...].drop(while: { $0.isWhitespace })
        if rest.isEmpty { return isFinal }
        let successors = structuralOpeners(markers).filter { $0 != markers.endMessage }
        return successors.contains { rest.hasPrefix($0) }
    }

    /// How the search for a payload's closing brace ended.
    public enum JSONObjectEnd: Equatable {
        /// The object closed: the index just past its `}`.
        case closed(String.Index)
        /// The text ran out while the object was still arriving.
        case open
        /// A structural marker arrived, outside a JSON string, before the brace
        /// closed. A payload's brace always closes before its block does, so the
        /// marker that got here first means this block was never a payload: the
        /// invoke marker that started it was prose.
        case interrupted(String.Index)
    }

    /// The end of the JSON object that starts at `start`, or why it has none.
    ///
    /// String literals and escapes are tracked, so a `}` or a control marker
    /// inside a quoted value cannot end the object early. This is what lets a
    /// call block's end be located by PARSING its payload rather than by
    /// scanning for the next marker: a marker inside a JSON string is data, not
    /// framing.
    ///
    /// `boundaries` is what bounds the scan to the BLOCK rather than to the rest
    /// of the turn. A marker only counts when the scan is not inside a string,
    /// so a quoted marker is still data; outside a string it can only be
    /// framing (a JSON object holds no unquoted marker-shaped token), and it
    /// means the object is never going to close as far as this block is
    /// concerned.
    public static func jsonObjectEnd(
        in text: String, from start: String.Index, limit: String.Index? = nil,
        boundaries: [String] = []
    ) -> JSONObjectEnd {
        let end = min(limit ?? text.endIndex, text.endIndex)
        var index = start
        while index < end, text[index].isWhitespace {
            index = text.index(after: index)
        }
        guard index < end, text[index] == "{" else { return .open }
        var depth = 0
        var inString = false
        var escaped = false
        while index < end {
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
                if depth == 0 { return .closed(text.index(after: index)) }
            } else if character == "<",
                      boundaries.contains(where: { text[index...].hasPrefix($0) }) {
                // Every marker in this vocabulary opens with `<`, so the ten-way
                // comparison runs on that character and not on every byte of a
                // payload -- this scan is repeated per streaming frame, and a
                // tool argument can be kilobytes.
                return .interrupted(index)
            }
            index = text.index(after: index)
        }
        return .open
    }
}
