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
//  Pure logic: no weights, no state. Nothing here decides whether a block IS a
//  call -- `Inkling2ToolDialect.callBlock` still owns that -- only where the
//  bytes of one block stop.
//

import Foundation

nonisolated public enum Inkling2MarkerScan {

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
        markers: Inkling2PromptMarkers = .familyDefault
    ) -> BlockEnd {
        let end = min(limit ?? text.endIndex, text.endIndex)
        guard bodyStart < end else { return .unwritten }
        let firstCloser = text.range(of: markers.endMessage, range: bodyStart..<end)
        if payload {
            // The payload's own region: the invoke marker has to precede a
            // closer for this block to be a call at all. A payload's first
            // closer is usually INSIDE one of its strings, which is the defect
            // this whole file exists to answer, so the bound is the marker.
            let payloadLimit = firstCloser?.lowerBound ?? end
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
                    guard let objectEnd = jsonObjectEnd(
                        in: text, from: invoke.upperBound, limit: end
                    ) else { return .payloadOpen }
                    if let closer = text.range(of: markers.endMessage, range: objectEnd..<end),
                       text[objectEnd..<closer.lowerBound].allSatisfy({ $0.isWhitespace }) {
                        return .closer(closer)
                    }
                    return .payloadAbandoned(resume: objectEnd)
                }
            }
        }
        guard let firstCloser else { return .unwritten }
        return .closer(
            framedCloser(in: text, first: firstCloser, limit: end, markers: markers)
        )
    }

    /// Every marker that opens or ends a block, in one place.
    ///
    /// A block ends at its own closer or at the marker that opens the next thing
    /// -- another role marker, a content marker, or the sampler's end marker --
    /// and which comes first says whether the block was closed or abandoned.
    /// The list is shared so the readers cannot drift apart on what counts.
    static func structuralOpeners(_ markers: Inkling2PromptMarkers) -> [String] {
        [
            markers.endMessage, markers.model, markers.contentText,
            markers.contentThinking, markers.contentModelEndSampling,
            markers.beginOfText
        ]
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
    /// and leave another opener for its own loop.
    static func boundary(
        in text: String, from start: String.Index, markers: Inkling2PromptMarkers
    ) -> (range: Range<String.Index>, isCloser: Bool)? {
        var first: Range<String.Index>?
        for opener in structuralOpeners(markers) {
            guard let found = text.range(of: opener, range: start..<text.endIndex) else { continue }
            if first == nil || found.lowerBound < first!.lowerBound {
                first = found
            }
        }
        guard let first else { return nil }
        guard text[first.lowerBound...].hasPrefix(markers.endMessage) else {
            return (first, false)
        }
        return (framedCloser(in: text, first: first, limit: text.endIndex, markers: markers), true)
    }

    /// The first closer that could END a block rather than sit inside it.
    ///
    /// A closer followed by more text is that text's data -- the model wrote the
    /// marker, then kept writing -- because no block can follow a body except
    /// another role marker or the sampler's own end marker. When no closer is
    /// followed by one of those, the first closer is answered: the turn is not a
    /// shape this family's framing describes, and the caller's own guards (a
    /// block that does not parse, a residue that is not a marker) refuse it.
    private static func framedCloser(
        in text: String,
        first: Range<String.Index>,
        limit: String.Index,
        markers: Inkling2PromptMarkers
    ) -> Range<String.Index> {
        var cursor = first.lowerBound
        while let candidate = text.range(of: markers.endMessage, range: cursor..<limit) {
            let rest = text[candidate.upperBound...]
            if rest.isEmpty || rest.hasPrefix(markers.model)
                || rest.hasPrefix(markers.contentModelEndSampling) {
                return candidate
            }
            cursor = candidate.upperBound
        }
        return first
    }

    /// The index just past the JSON object that starts at `start`, or nil while
    /// it is still arriving (or if `start` does not lead to an object).
    ///
    /// String literals and escapes are tracked, so a `}` or a control marker
    /// inside a quoted value cannot end the object early. This is what lets a
    /// call block's end be located by PARSING its payload rather than by
    /// scanning for the next marker: a marker inside a JSON string is data, not
    /// framing.
    public static func jsonObjectEnd(
        in text: String, from start: String.Index, limit: String.Index? = nil
    ) -> String.Index? {
        let end = min(limit ?? text.endIndex, text.endIndex)
        var index = start
        while index < end, text[index].isWhitespace {
            index = text.index(after: index)
        }
        guard index < end, text[index] == "{" else { return nil }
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
                if depth == 0 { return text.index(after: index) }
            }
            index = text.index(after: index)
        }
        return nil
    }
}
