//
//  Inkling2MarkerScanTests.swift
//  DynaMoE
//
//  Where one of this family's message blocks ends.
//
//  Every marker this checkpoint writes is an ADDED TOKEN, so a marker can also
//  appear inside a value the model wrote: a tool call's JSON argument, a text
//  block quoting the dialect. Four readers used to answer "where does this block
//  end?" with "the first `<|end_message|>`", which reads that DATA as framing,
//  and each had its own symptom:
//
//    * `Inkling2ToolDialect.callBlocks` parsed nothing, so a complete call whose
//      argument carried the marker never froze and never executed.
//    * `Inkling2Reply.split` emitted a still-arriving payload's text and then
//      replaced it with the canonical call, so the snapshot SHRANK and
//      `ServerController.safeStreamDelta` withheld every later delta.
//    * `Inkling2Reply.removingCallBlocks` kept half the call as prose and the
//      turn's call was rendered again from its record: the call twice.
//    * `Inkling2Prompt.blockBody` truncated, so `splitRenderedAssistantTurn`
//      refused text `render` itself produced and the pin was lost.
//
//  These cases pin the one rule that closes all four (`Inkling2MarkerScan`), and
//  each one fails on the pre-fix behaviour rather than merely passing on it.
//
//  Every literal is built from `Inkling2PromptMarkers.familyDefault` rather than
//  typed: a rendered view strips tag-like text (AGENTS.md, "Reading files
//  safely"), so a copied marker is how a case ends up asserting a spelling the
//  tokenizer does not have.
//

import XCTest
@testable import DynaMoE

final class Inkling2MarkerScanTests: XCTestCase {

    private let markers = Inkling2PromptMarkers.familyDefault

    /// A value that carries the closer, which is what makes the first-close scan
    /// cut the block in half.
    private var note: String { "before \(markers.endMessage) after" }

    /// The template's own call payload, with `note` as one argument.
    private func payload(name: String, note: String) -> String {
        "{\"name\":\(Inkling2TemplateJSON.quoted(name)),\"args\":{"
            + "\"path\":\"a.txt\",\"content\":\(Inkling2TemplateJSON.quoted(note))}}"
    }

    private func rawCall(name: String, json: String) -> String {
        markers.model + name + markers.contentInvokeToolJSON + json + markers.endMessage
    }

    // MARK: - The dialect: a complete call is still a call

    /// A complete call whose ARGUMENT carries the closer parses, names its tool
    /// and freezes the turn.
    ///
    /// The freeze is the part that matters at the call site: it is what stops
    /// generation before the model narrates its own call, so a call that parses
    /// to nothing is a tool the turn silently never ran.
    func testACallWhoseArgumentCarriesTheCloserStillParsesAndFreezes() {
        let text = rawCall(name: "file_write", json: payload(name: "file_write", note: note))
        let calls = Inkling2ToolDialect.callBlocks(in: text, markers: markers)
        XCTAssertEqual(calls.count, 1, "the call was cut at the marker inside its argument")
        XCTAssertEqual(calls.first?.name, "file_write")
        XCTAssertEqual(calls.first?.arguments["path"] as? String, "a.txt")
        XCTAssertEqual(calls.first?.arguments["content"] as? String, note)
        XCTAssertTrue(
            Inkling2ToolDialect.shouldFreeze(text, markers: markers),
            "the turn never froze, so the call would not have run"
        )
        // And the canonical rewrite carries the argument intact: this is what the
        // shared parser and the executor read.
        let canonical = Inkling2ToolDialect.canonicalized(text, markers: markers)
        let parsed = StreamingToolParser.shared.parseStreamingToolCalls(
            from: canonical, format: .qwenXML
        )
        XCTAssertEqual(parsed.calls.count, 1, "canonical: \(canonical)")
        XCTAssertEqual(parsed.calls.first?.arguments["content"] as? String, note)
    }

    /// A call that never wrote its closer is NOT a call, and the block after it
    /// still parses: the abandoned-payload arm resumes framing past the JSON
    /// OBJECT rather than past the marker inside it.
    func testAnAbandonedPayloadDoesNotHideTheBlockAfterIt() {
        let text = markers.model + "file_write" + markers.contentInvokeToolJSON
            + payload(name: "file_write", note: note)
            + markers.model + markers.contentText + "the answer" + markers.endMessage
        let calls = Inkling2ToolDialect.callBlocks(in: text, markers: markers)
        XCTAssertTrue(calls.isEmpty, "a payload with no closer is not a call")
        XCTAssertFalse(
            Inkling2ToolDialect.shouldFreeze(text, markers: markers),
            "an unframed payload must not freeze the turn"
        )
    }

    /// A TEXT block that quotes the closer keeps the text after it.
    ///
    /// The visible answer used to be cut at the quoted marker -- everything from
    /// there on was dropped from the wire and from the final `responseText` --
    /// because the closer scan took the first one it found. The block's real end
    /// is the closer whose successor could follow a block.
    func testATextBlockThatQuotesTheCloserKeepsItsText() {
        let answer = "before \(markers.endMessage) after"
        let text = markers.model + markers.contentText + answer
            + markers.endMessage + markers.contentModelEndSampling
        let parts = Inkling2Reply.split(text, markers: markers)
        XCTAssertTrue(parts.recognized)
        XCTAssertEqual(parts.content, answer)
        XCTAssertFalse(parts.isThinking)
    }

    /// A body whose closer has no successor YET settles nothing past that
    /// closer, and every streaming prefix still only grows.
    ///
    /// A review reported this shape as a stall: prose, a quoted closer, more
    /// prose, and no later closer to say which one ended the block, with
    /// `framedCloser`'s first-closer fallback blamed for freezing the snapshot.
    /// It does not freeze, and this case is the witness. The text before the
    /// marker is settled ONCE and stays, and when a later closer does arrive the
    /// answer GROWS: it keeps the quoted marker and the prose after it, both of
    /// which extend the settled prefix. What the reported fix (answer "not
    /// decided" while streaming) really did was make the corpus case below LOSE
    /// prose it had already sent, so the fallback stays.
    func testACloserWithNoSuccessorYetOnlyGrowsWhileTheTurnStreams() {
        func assertOnlyGrows(_ text: String, _ label: String) -> String {
            var sent = ""
            for offset in 0...text.count {
                let frame = Inkling2Reply.split(
                    String(text.prefix(offset)), markers: markers, isFinal: false
                )
                XCTAssertTrue(
                    frame.content.hasPrefix(sent),
                    "\(label) at offset \(offset): \(frame.content.debugDescription) does not "
                        + "extend \(sent.debugDescription)"
                )
                sent = frame.content
            }
            return sent
        }
        // The shape that has a deciding closer after it: the stream withholds the
        // undecided tail and then releases it, and the final render keeps the text.
        let decided = markers.model + markers.contentText + note
            + markers.endMessage + markers.contentModelEndSampling
        _ = assertOnlyGrows(decided, "a later closer")
        let final = Inkling2Reply.split(decided, markers: markers, isFinal: true)
        XCTAssertEqual(final.content, note)

        // And the shape that never decides: the stream settles the text before
        // the marker and stops there rather than freezing on it.
        let undecided = markers.model + markers.contentText + note
        let streamed = assertOnlyGrows(undecided, "no deciding closer")
        XCTAssertEqual(
            streamed, String(note.prefix(while: { $0 != "<" })),
            "an undecided block settled past its marker: \(streamed.debugDescription)"
        )
        let cut = Inkling2Reply.split(undecided, markers: markers, isFinal: true)
        XCTAssertEqual(
            cut.content, streamed,
            "a turn that ended mid-body is cut at its first closer, which is what the "
                + "stream already settled: \(cut.content.debugDescription)"
        )
        // And the same body once a closer decides it: the answer EXTENDS what the
        // stream already sent, quoted marker and prose included. That is why the
        // fallback is monotone rather than a fixed point.
        XCTAssertTrue(
            Inkling2Reply.split(decided, markers: markers, isFinal: true).content
                .hasPrefix(streamed),
            "the decided answer does not extend the undecided stream"
        )
    }

    /// A turn that MENTIONS the invoke marker in its text and then makes a real
    /// call still freezes: the mention is prose, not an unfinished payload.
    ///
    /// The refinement matters because the first cut of the shared scan treated
    /// "an invoke marker before a closer" as a payload and held the block back
    /// until its JSON closed -- which a mention never does, so one turn that
    /// named the marker in text would mask every call after it.
    func testAProseMentionOfTheInvokeMarkerDoesNotHideALaterCall() {
        let text = markers.model + markers.contentText
            + "a payload follows its \(markers.contentInvokeToolJSON) marker"
            + markers.endMessage
            + rawCall(
                name: "shell_run",
                json: #"{"name":"shell_run","args":{"command":"ls"}}"#
            )
        let calls = Inkling2ToolDialect.callBlocks(in: text, markers: markers)
        XCTAssertEqual(calls.count, 1, "the prose mention hid the real call")
        XCTAssertEqual(calls.first?.name, "shell_run")
        XCTAssertTrue(Inkling2ToolDialect.shouldFreeze(text, markers: markers))
    }

    /// A prose mention of the invoke marker that leaves a `{` OPEN, followed by a
    /// real call: the call still parses, freezes and runs.
    ///
    /// This is the review's trace. The mention is inside a REASONING block, so
    /// the structural rule answers it -- a block that opens with a content
    /// marker is content, whatever its body quotes -- and the malformed mention
    /// cannot mask anything.
    func testAReasoningMentionOfTheInvokeMarkerWithAnOpenBraceDoesNotHideALaterCall() {
        let text = markers.model + markers.contentThinking
            + "the dialect writes \(markers.contentInvokeToolJSON){ and then its payload"
            + markers.endMessage
            + rawCall(
                name: "shell_run",
                json: #"{"name":"shell_run","args":{"command":"ls"}}"#
            )
        let calls = Inkling2ToolDialect.callBlocks(in: text, markers: markers)
        XCTAssertEqual(calls.count, 1, "an unbalanced brace in reasoning hid the real call")
        XCTAssertEqual(calls.first?.name, "shell_run")
        XCTAssertTrue(Inkling2ToolDialect.shouldFreeze(text, markers: markers))
        // And the reduction settles the call rather than withholding the rest of
        // the turn, which is what a persisted `.payloadOpen` did.
        let parts = Inkling2Reply.split(text, markers: markers, isFinal: false)
        XCTAssertTrue(
            parts.content.hasPrefix(Inkling2ToolDialect.canonicalOpen),
            "content: \(parts.content)"
        )
    }

    /// The same trace in PLAIN prose, where no content marker says the block is
    /// text: the payload scan has to give up at the block's own closer, because
    /// a payload's brace always closes before its block does.
    ///
    /// This is the other half of the rule, and it is what the scan bound is for:
    /// bounded by the end of the TEXT instead, the depth stayed at 1 for every
    /// later frame, `callBlocks` returned nothing and no call froze.
    func testAnUnbalancedBraceInPlainProseDoesNotMaskTheRestOfTheTurn() {
        let text = markers.model
            + "an example payload starts \(markers.contentInvokeToolJSON){ and never closes"
            + markers.endMessage
            + rawCall(
                name: "shell_run",
                json: #"{"name":"shell_run","args":{"command":"ls"}}"#
            )
        let calls = Inkling2ToolDialect.callBlocks(in: text, markers: markers)
        XCTAssertEqual(calls.count, 1, "an unbalanced brace in prose masked the real call")
        XCTAssertTrue(Inkling2ToolDialect.shouldFreeze(text, markers: markers))
    }

    /// A quoted closer INSIDE a JSON string is still data, so the scan's new
    /// bound must not cut a call at the first marker it meets: the marker only
    /// counts when it is outside a string.
    func testAQuotedCloserDoesNotInterruptAPayload() {
        let json = "{\"name\":\"file_write\",\"args\":{"
            + "\"path\":\"a.txt\",\"content\":\"x \(markers.endMessage) y\"}}"
        let text = rawCall(name: "file_write", json: json)
        let calls = Inkling2ToolDialect.callBlocks(in: text, markers: markers)
        XCTAssertEqual(calls.count, 1, "the quoted closer cut the payload")
        XCTAssertEqual(calls.first?.arguments["content"] as? String, "x \(markers.endMessage) y")
        XCTAssertTrue(Inkling2ToolDialect.shouldFreeze(text, markers: markers))
    }

    // MARK: - The reduction: the snapshot only ever grows

    /// Every streaming prefix of a call whose argument carries the marker
    /// reduces to a prefix of the next one -- and of the final answer.
    ///
    /// This is the property a streaming client depends on: `safeStreamDelta`
    /// sends the suffix of the engine's snapshot a client has not seen, and it
    /// answers "" once the snapshot stops extending what went out. The failure it
    /// guards is specific: the frame before the JSON closes used to emit the
    /// fragment, and the frame after it emitted the canonical call instead.
    func testEveryStreamingPrefixOfAMarkerBearingCallOnlyGrows() {
        let text = rawCall(name: "file_write", json: payload(name: "file_write", note: note))
        let full = Inkling2Reply.split(text, markers: markers, isFinal: true)
        XCTAssertTrue(full.recognized)
        XCTAssertTrue(full.content.hasPrefix(Inkling2ToolDialect.canonicalOpen), "content: \(full.content)")

        var sent = ""
        for offset in markers.model.count...text.count {
            let parts = Inkling2Reply.split(
                String(text.prefix(offset)), markers: markers, isFinal: false
            )
            XCTAssertTrue(
                parts.content.hasPrefix(sent),
                "offset \(offset): \(parts.content.debugDescription) does not extend "
                    + "\(sent.debugDescription)"
            )
            sent = parts.content
        }
        XCTAssertTrue(
            full.content.hasPrefix(sent),
            "the final answer does not extend the last streamed snapshot: "
                + "\(full.content.debugDescription) after \(sent.debugDescription)"
        )
    }

    /// The same property over a corpus of the shapes that have bitten: a call
    /// whose argument carries the closer, a call followed by prose and another
    /// closer, a text block that quotes the marker before a real call, a
    /// reasoning block that mentions the invoke marker with an open brace, two
    /// calls in a row, and a payload that never closes before a real call.
    ///
    /// A review claimed a streaming frame could still SHRINK -- a frame emitting
    /// the canonical call and the next re-rendering the same bytes as prose --
    /// and could not produce an input for it. Every prefix of every shape is
    /// enumerated here, for BOTH channels, so a shrink anywhere in this corpus
    /// fails with the offset that caused it. The property is the contract
    /// `safeStreamDelta` needs: a snapshot may hold a suffix back, never take
    /// one back.
    func testEveryStreamingPrefixOfATurnOnlyGrowsAcrossTheShapesThatHaveBitten() {
        let call = rawCall(name: "file_write", json: payload(name: "file_write", note: note))
        let plainCall = rawCall(
            name: "shell_run", json: #"{"name":"shell_run","args":{"command":"ls"}}"#
        )
        let shapes: [(name: String, text: String)] = [
            ("marker in the argument", call),
            ("call then prose then a closer", call + "trailing prose" + markers.endMessage),
            (
                "text quoting the marker, then a call",
                markers.model + markers.contentText + "see \(markers.contentInvokeToolJSON){"
                    + markers.endMessage + plainCall
            ),
            (
                "reasoning mentioning the marker with an open brace",
                markers.model + markers.contentThinking
                    + "example \(markers.contentInvokeToolJSON){"
                    + markers.endMessage + plainCall
            ),
            ("two calls", plainCall + plainCall),
            (
                "an unclosed payload before a call",
                markers.model + "file_write" + markers.contentInvokeToolJSON
                    + "{\"name\":\"file_write\",\"args\":{"
                    + markers.endMessage + plainCall
            ),
            (
                "a call whose payload closes then text",
                markers.model + "file_write" + markers.contentInvokeToolJSON
                    + "{\"name\":\"file_write\",\"args\":{}} and more"
                    + markers.endMessage + plainCall
            ),
            ("a text block after the call", plainCall + markers.model + markers.contentText
                + "the answer" + markers.endMessage)
        ]
        for shape in shapes {
            let full = Inkling2Reply.split(shape.text, markers: markers, isFinal: true)
            var sentReasoning = ""
            var sentContent = ""
            for offset in 0...shape.text.count {
                let prefix = String(shape.text.prefix(offset))
                let parts = Inkling2Reply.split(prefix, markers: markers, isFinal: false)
                XCTAssertTrue(
                    parts.content.hasPrefix(sentContent),
                    "\(shape.name) at offset \(offset): content "
                        + "\(parts.content.debugDescription) does not extend "
                        + "\(sentContent.debugDescription)"
                )
                XCTAssertTrue(
                    parts.reasoning.hasPrefix(sentReasoning),
                    "\(shape.name) at offset \(offset): reasoning "
                        + "\(parts.reasoning.debugDescription) does not extend "
                        + "\(sentReasoning.debugDescription)"
                )
                sentContent = parts.content
                sentReasoning = parts.reasoning
            }
            XCTAssertTrue(
                full.content.hasPrefix(sentContent),
                "\(shape.name): the final answer does not extend the last streamed snapshot: "
                    + "\(full.content.debugDescription) after \(sentContent.debugDescription)"
            )
            XCTAssertTrue(
                full.reasoning.hasPrefix(sentReasoning),
                "\(shape.name): the final reasoning does not extend the last streamed one"
            )
        }
    }

    /// The final render of a call that never closed its payload keeps what the
    /// model wrote, as prose -- that is what makes withholding during the stream
    /// safe rather than lossy.
    func testAnUnfinishedPayloadIsShownOnceTheTurnIsFinal() {
        let json = String(payload(name: "file_write", note: note).dropLast(2))
        let text = markers.model + "file_write" + markers.contentInvokeToolJSON + json
        let streamed = Inkling2Reply.split(text, markers: markers, isFinal: false)
        XCTAssertEqual(streamed.content, "", "a still-arriving payload settles nothing")
        let final = Inkling2Reply.split(text, markers: markers, isFinal: true)
        XCTAssertTrue(final.content.contains("file_write"), "content: \(final.content)")
        XCTAssertTrue(final.content.contains("\"a.txt\""), "content: \(final.content)")
        XCTAssertFalse(final.content.contains(markers.contentInvokeToolJSON))
    }

    /// A call with the marker in its argument is removed WHOLE from a stored
    /// turn, so the history rebuild cannot render it once as prose and once from
    /// its own record.
    func testRemovingAMarkerBearingCallLeavesNoHalfInTheHistory() {
        let text = "prose " + rawCall(name: "file_write", json: payload(name: "file_write", note: note))
            + " tail"
        let kept = Inkling2Reply.removingCallBlocks(text, markers: markers)
        XCTAssertTrue(kept.contains("prose"), "kept: \(kept)")
        XCTAssertTrue(kept.contains("tail"), "kept: \(kept)")
        XCTAssertFalse(kept.contains("file_write"), "half the call stayed as prose: \(kept)")
        XCTAssertFalse(kept.contains("a.txt"), "half the payload stayed as prose: \(kept)")
        XCTAssertFalse(kept.contains(markers.endMessage), "kept: \(kept)")
    }

    /// A TEXT block that quotes the closer is the model's prose, not a call:
    /// nothing is removed from the history.
    func testRemovingLeavesATextBlockThatQuotesTheCloser() {
        let text = "opening " + markers.model + markers.contentText + "quoted: \(note)"
            + markers.endMessage + markers.contentModelEndSampling
        let kept = Inkling2Reply.removingCallBlocks(text, markers: markers)
        XCTAssertTrue(kept.contains(note), "the model's own text was removed: \(kept)")
    }

    // MARK: - The renderer: what `render` wrote comes back

    /// A TOOL PAYLOAD cannot end the block it lands in, whatever pass the
    /// sanitizer chose for it.
    ///
    /// The pass is chosen by TOOL NAME: a local-file tool takes the narrow one on
    /// purpose (so an edit anchor still matches the file on disk), which by
    /// design leaves family markers live -- so `shell_run` of a page, or
    /// `file_read` of a source file, carrying this vocabulary's closer closed the
    /// tool block and let the rest of somebody else's bytes speak as the model.
    /// DeepSeek V4.1 answers this in its renderer, and this family now does too:
    /// the escaping is the renderer's job because the renderer is what knows the
    /// text is not the model's own.
    func testAToolPayloadsMarkersCannotEndTheBlockTheyLandIn() throws {
        let prompt = Inkling2Prompt()
        let payload = "a line \(markers.endMessage) another \(markers.contentText) line"
        // The narrow pass, which is what a `shell_run` result really gets.
        let narrow = PromptMarkers.sanitizeLocalFileMarkers(payload)
        XCTAssertEqual(narrow, payload, "the narrow pass rewrote a family marker")
        let turn = Inkling2ToolDialect.resultTurn(name: "shell_run", payload: narrow)
        XCTAssertTrue(turn.hasPrefix(markers.tool + "shell_run" + markers.contentText), turn)
        // Exactly one closer, which is the block's own.
        XCTAssertEqual(
            turn.components(separatedBy: markers.endMessage).count - 1, 1,
            "the payload's markers are live framing: \(turn.debugDescription)"
        )
        // And the escaped text is what a reader sees: the marker with an
        // invisible separator, which is no longer the added token.
        XCTAssertTrue(turn.contains("a line "), turn)
        XCTAssertTrue(turn.contains("another "), turn)
        XCTAssertTrue(turn.contains("\u{FEFF}"), "nothing was neutralized: \(turn.debugDescription)")

        // The two paths that build a result -- the live loop's `resultTurn` and
        // the history rebuild's `render` -- are one function, so they cannot
        // disagree about the escaping (a disagreement is a lost pinned prefix).
        let rebuilt = try prompt.render(
            parts: [.text(narrow)], role: "tool", toolName: "shell_run"
        )
        XCTAssertEqual(rebuilt, turn)
        // A user turn is the same class of text, and a system block too.
        let user = try prompt.render(parts: [.text(payload)], role: "user")
        XCTAssertEqual(user.components(separatedBy: markers.endMessage).count - 1, 1, user)
        // The model's own turn is NOT escaped: it is the generation the pin was
        // recorded from.
        let assistant = try prompt.renderedAssistantTurn(
            reasoning: nil, content: payload, typedCalls: []
        )
        XCTAssertEqual(
            assistant.components(separatedBy: markers.endMessage).count - 1, 2,
            "an assistant turn's own text was rewritten: \(assistant.debugDescription)"
        )
    }

    /// Text `render` produced round-trips through `splitRenderedAssistantTurn`,
    /// even when the text quotes the scene's own closer.
    ///
    /// The refusal this guards is not cosmetic: a turn the reducer cannot
    /// rebuild is re-rendered on the next turn instead of extending the pinned
    /// prefix, so every follow-up re-prefills its predecessor's answer.
    func testARenderedTurnWhoseTextQuotesTheCloserRoundTrips() throws {
        let prompt = Inkling2Prompt()
        let content = "the marker is \(markers.endMessage) in this line"
        let rendered = try prompt.renderedAssistantTurn(
            reasoning: "thinking", content: content, typedCalls: []
        )
        let parts = try XCTUnwrap(
            prompt.splitRenderedAssistantTurn(rendered),
            "a rendering `render` produced was refused"
        )
        XCTAssertEqual(parts.reasoning, "thinking")
        XCTAssertEqual(parts.content, content)
        XCTAssertTrue(parts.calls.isEmpty)
        XCTAssertEqual(
            try prompt.renderedAssistantTurn(
                reasoning: parts.reasoning, content: parts.content, typedCalls: []
            ),
            rendered,
            "the parts re-render to bytes that differ from the pin"
        )
    }

    /// The same, for a call whose JSON argument carries the closer: the block
    /// ends at the OBJECT's end, so the payload's own text survives the round
    /// trip.
    func testARenderedCallWithAMarkerInItsArgumentRoundTrips() throws {
        let prompt = Inkling2Prompt()
        let rendered = try prompt.renderedAssistantTurn(
            reasoning: nil,
            content: "",
            calls: [(name: "file_write", arguments: ["path": "a.txt", "content": note])]
        )
        let parts = try XCTUnwrap(
            prompt.splitRenderedAssistantTurn(rendered),
            "a rendering `render` produced was refused"
        )
        XCTAssertEqual(parts.calls.count, 1)
        XCTAssertEqual(parts.calls.first?.name, "file_write")
        XCTAssertEqual(
            try prompt.renderedAssistantTurn(
                reasoning: parts.reasoning, content: parts.content,
                typedCalls: parts.calls.map { (name: $0.name, arguments: $0.arguments) }
            ),
            rendered,
            "the call re-renders to bytes that differ from the pin"
        )
    }

    /// A complete call after an UNCLOSED message block still parses and freezes.
    ///
    /// The model can write a role marker, never close it, and go on writing.
    /// Where that block ends is the closer of the block NESTED inside it, so a
    /// reader that advanced past that closer skipped the call: its name parsed
    /// as the whole nested span, it was not a call, the turn never froze and the
    /// tool never ran.
    func testACallAfterAnUnclosedBlockStillParsesAndFreezes() {
        let text = markers.model + "prose with no closer "
            + rawCall(
                name: "shell_run", json: #"{"name":"shell_run","args":{"command":"ls"}}"#
            )
        let calls = Inkling2ToolDialect.callBlocks(in: text, markers: markers)
        XCTAssertEqual(calls.count, 1, "the unclosed block swallowed the call after it")
        XCTAssertEqual(calls.first?.name, "shell_run")
        XCTAssertTrue(Inkling2ToolDialect.shouldFreeze(text, markers: markers))
    }

    /// And the history rebuild REMOVES that call instead of keeping it as prose.
    ///
    /// Keeping it would put the call into the next prompt twice -- once as the
    /// text it stayed as, once rendered from the turn's own record -- which is
    /// the thing this function exists to prevent.
    func testRemovingCallBlocksRemovesACallAfterAnUnclosedBlock() {
        let text = "lead " + markers.model + "prose with no closer "
            + rawCall(
                name: "shell_run", json: #"{"name":"shell_run","args":{"command":"ls"}}"#
            )
            + " tail"
        let kept = Inkling2Reply.removingCallBlocks(text, markers: markers)
        XCTAssertTrue(kept.contains("lead"), "kept: \(kept)")
        XCTAssertTrue(kept.contains("prose with no closer"), "kept: \(kept)")
        XCTAssertTrue(kept.contains("tail"), "kept: \(kept)")
        XCTAssertFalse(kept.contains("shell_run"), "the call stayed in the history: \(kept)")
        XCTAssertFalse(kept.contains("command"), "the call's arguments stayed: \(kept)")
    }

    // MARK: - A schedule's size is bounded before it is built

    /// A pass count whose visit total is merely enormous is refused BY NAME.
    ///
    /// `num_hidden_layers` is held to 1...1000 and `num_passes` was held only to
    /// ">= 1 and representable", so a config with a legal floor for everything
    /// else executed billions of visits and the memory plan allocated the
    /// schedule for it before the checkpoint-identity gate ever ran.
    func testAnAbsurdPassCountIsRefusedByName() {
        let huge = Self.smallJSON.replacingOccurrences(
            of: "\"num_passes\": 3", with: "\"num_passes\": 1000000"
        )
        XCTAssertNotEqual(huge, Self.smallJSON, "the fixture no longer carries num_passes")
        XCTAssertThrowsError(try Inkling2Config.decode(jsonData: Data(huge.utf8))) { error in
            let text = String(describing: error)
            XCTAssertTrue(
                text.contains("loop_config.num_passes"),
                "the refusal must name the field that is out of range: \(text)"
            )
            XCTAssertTrue(
                text.contains("\(Inkling2Config.maximumExecutedVisits)"),
                "the refusal must name the bound: \(text)"
            )
        }
    }

    /// The same bound holds for a caller that MUTATED a validated config: the
    /// schedule builder refuses before it appends anything.
    func testTheScheduleBuilderRefusesAnUnvalidatedPassCount() throws {
        var config = try Inkling2Config.decode(jsonData: Data(Self.smallJSON.utf8))
        XCTAssertNoThrow(try config.makeVisitPlan())
        config.numPasses = 640_000
        XCTAssertThrowsError(try config.makeVisitPlan()) { error in
            XCTAssertTrue(
                String(describing: error).contains("loop_config.num_passes"),
                "\(error)"
            )
        }
    }

    /// A config at the bound still builds its schedule, so the refusal is a cap
    /// and not an off-by-one that rejects the published shape.
    func testTheBoundItselfIsStillAValidSchedule() throws {
        var config = try Inkling2Config.decode(jsonData: Data(Self.smallJSON.utf8))
        // 12 physical layers + 6 core layers per extra pass: 12 + 6 * 164 = 996.
        config.numPasses = 165
        XCTAssertEqual(config.executedVisitCount, 12 + 6 * 164)
        XCTAssertLessThanOrEqual(config.executedVisitCount, Inkling2Config.maximumExecutedVisits)
        XCTAssertEqual(try config.makeVisitPlan().count, config.executedVisitCount)
        config.numPasses = 166
        XCTAssertGreaterThan(config.executedVisitCount, Inkling2Config.maximumExecutedVisits)
        XCTAssertThrowsError(try config.makeVisitPlan())
    }

    /// The minimal legal config these cases mutate: the same shape
    /// `Inkling2LogicTests` decodes, kept here so the bound can be exercised
    /// without that file's fixtures.
    static let smallJSON = """
    {
      "architectures": ["Inkling2LoopForConditionalGeneration"],
      "model_type": "inkling2_loop",
      "dtype": "bfloat16",
      "eos_token_id": 17,
      "image_token_id": 15,
      "quantization_config": {"quant_method": "modelopt"},
      "text_config": {
        "model_type": "inkling2_loop_text",
        "model_max_length": 4096,
        "hidden_size": 64,
        "num_hidden_layers": 12,
        "vocab_size": 32,
        "unpadded_vocab_size": 30,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "swa_head_dim": 16,
        "swa_num_attention_heads": 4,
        "swa_num_key_value_heads": 2,
        "sliding_window_size": 8,
        "d_rel": 4,
        "rel_extent": 8,
        "log_scaling_n_floor": 8192,
        "log_scaling_alpha": 0.1,
        "rms_norm_eps": 1e-06,
        "qk_l2_clip_threshold": 22.627416997969522,
        "rel_l2_clip_threshold": 8.0,
        "sconv_kernel_size": 4,
        "final_logit_softcapping": 30.0,
        "n_layers_per_attn_res_block": 6,
        "n_routed_experts": 2,
        "num_experts_per_tok": 1,
        "n_shared_experts": 0,
        "intermediate_size": 16,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 8.0,
        "use_gate_bias": true,
        "loop_config": {
          "core_start": 6,
          "core_end": 12,
          "num_passes": 3,
          "gate_rank": 8,
          "is_varloop": false
        }
      }
    }
    """
}
