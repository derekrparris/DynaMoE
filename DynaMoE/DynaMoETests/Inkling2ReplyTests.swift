//
//  Inkling2ReplyTests.swift
//  DynaMoE
//
//  Phase 9: what a client is shown of a turn this family generated.
//
//  Slice 89 measured the defect on the published weights and left it named:
//  with `enable_thinking: false` (effort 0, which this checkpoint treats as
//  "none" rather than "no channel") the model still opens its thinking block,
//  so a plain API request answered
//
//      content: "<|message_model|><|content_thinking|>The user asks name three
//                primary colours…"
//      reasoning_content: null
//
//  -- the reasoning in the answer field and the control syntax on the wire.
//  `TurnTextSplitter` could not see it: it looks for the reasoning tags every
//  other family emits and this one emits markers instead. The fix is
//  `Inkling2Reply`, and these cases pin the three properties it has to hold:
//  the parts come out separated, a call block survives as a call, and the
//  reduction only ever APPENDS (which is what a streaming client needs).
//
//  Every literal here is built from `Inkling2PromptMarkers.familyDefault` rather
//  than typed: a rendered view strips tag-like text, so a copied marker is how a
//  case ends up asserting a spelling the tokenizer does not have.
//

import XCTest
@testable import DynaMoE

final class Inkling2ReplyTests: XCTestCase {

    private let markers = Inkling2PromptMarkers.familyDefault

    /// The shape the checkpoint actually emits: it has no assistant prefix, so it
    /// writes the role marker itself, a thinking block, a text block, then the
    /// end-sampling marker.
    private func reply(reasoning: String, answer: String) -> String {
        markers.model + markers.contentThinking + reasoning + markers.endMessage
            + markers.model + markers.contentText + answer + markers.endMessage
            + markers.contentModelEndSampling
    }

    private func callReply(name: String, json: String) -> String {
        markers.model + name + markers.contentInvokeToolJSON + json + markers.endMessage
    }

    // MARK: - The reasoning leaves the answer

    /// The measured case: a turn's reasoning and its answer are two fields, and
    /// neither carries control syntax.
    func testAPlainReplyIsSplitIntoItsReasoningAndItsAnswer() {
        let text = reply(
            reasoning: "The user asks for three primary colours.",
            answer: "Red, blue and yellow."
        )
        let parts = Inkling2Reply.split(text, markers: markers)
        XCTAssertTrue(parts.recognized)
        XCTAssertEqual(parts.reasoning, "The user asks for three primary colours.")
        XCTAssertEqual(parts.content, "Red, blue and yellow.")
        XCTAssertFalse(parts.isThinking)
        for marker in [
            markers.model, markers.contentThinking, markers.contentText,
            markers.endMessage, markers.contentModelEndSampling
        ] {
            XCTAssertFalse(parts.content.contains(marker), "content carries \(marker)")
            XCTAssertFalse(parts.reasoning.contains(marker), "reasoning carries \(marker)")
        }
    }

    /// Effort 0 is "none", not "no channel": the checkpoint still opens the
    /// thinking block, and that is exactly the turn slice 89 caught. The
    /// reasoning belongs in `reasoning`, never in the answer.
    func testAThinkingChannelTheClientDidNotAskForStillSplits() {
        let parts = Inkling2Reply.split(
            reply(reasoning: "The user asks name three primary colours.",
                  answer: "Red, green and blue."),
            markers: markers
        )
        XCTAssertEqual(parts.content, "Red, green and blue.")
        XCTAssertFalse(parts.content.contains("primary colours"), "the reasoning leaked into content")
        XCTAssertTrue(parts.reasoning.contains("primary colours"))
    }

    /// A turn ended by its budget inside the answer: the text block has no
    /// closer, and its text is still the answer rather than nothing.
    func testATruncatedAnswerKeepsWhatTheModelWrote() {
        let text = markers.model + markers.contentThinking + "thinking" + markers.endMessage
            + markers.model + markers.contentText + "Red, blue and"
        let parts = Inkling2Reply.split(text, markers: markers)
        XCTAssertEqual(parts.reasoning, "thinking")
        XCTAssertEqual(parts.content, "Red, blue and")
    }

    /// A thinking block the model never closed must not swallow the answer
    /// after it. The body ends at the next block's opener, which is what keeps
    /// `reasoning` free of control syntax -- and this has to hold at every
    /// prefix, because the streaming consumer only sends what extends what it
    /// already sent.
    func testAnUnclosedThinkingBlockDoesNotSwallowTheAnswer() {
        let text = markers.model + markers.contentThinking + "thinking about it"
            + markers.model + markers.contentText + "Red, blue and yellow."
            + markers.endMessage
        let full = Inkling2Reply.split(text, markers: markers)
        XCTAssertEqual(full.reasoning, "thinking about it")
        XCTAssertEqual(full.content, "Red, blue and yellow.")
        for offset in markers.model.count...text.count {
            let parts = Inkling2Reply.split(String(text.prefix(offset)), markers: markers)
            XCTAssertTrue(
                full.reasoning.hasPrefix(parts.reasoning),
                "offset \(offset): reasoning \(parts.reasoning.debugDescription)"
            )
            XCTAssertTrue(
                full.content.hasPrefix(parts.content),
                "offset \(offset): content \(parts.content.debugDescription)"
            )
        }
    }

    /// Nothing after the end-sampling marker is this turn's text.
    func testNothingAfterTheEndSamplingMarkerIsShown() {
        let text = reply(reasoning: "r", answer: "a") + "A second turn the model started."
        XCTAssertEqual(Inkling2Reply.split(text, markers: markers).content, "a")
    }

    /// The same rule as the unclosed thinking block, for a CALL: one the model
    /// never closed must not swallow the block after it and put that block's
    /// role and content markers into `content`.
    func testAnUnclosedCallBlockDoesNotSwallowTheNextBlock() {
        let text = markers.model + "shell_run" + markers.contentInvokeToolJSON
            + #"{"command": "ls"}"#
            + markers.model + markers.contentText + "the answer" + markers.endMessage
        let full = Inkling2Reply.split(text, markers: markers)
        // The abandoned attempt is kept as PROSE -- the same bytes
        // `removingCallBlocks` keeps -- with the invoke marker dropped, and the
        // next block's text follows it. That is the documented rule for a call
        // the model never framed, and this assertion used to demand the bytes be
        // dropped, which no frame could satisfy without shrinking the stream.
        // What must never happen is the next block's role/content markers
        // landing in `content` (below), or a later frame taking any of this back
        // (the prefix loop).
        XCTAssertEqual(full.content, #"shell_run {"command": "ls"}the answer"#)
        for marker in [markers.model, markers.contentText, markers.contentInvokeToolJSON] {
            XCTAssertFalse(full.content.contains(marker), "content carries \(marker)")
        }
        // The streaming consumer only sends what extends what it already sent.
        for offset in 0...text.count {
            let parts = Inkling2Reply.split(String(text.prefix(offset)), markers: markers)
            XCTAssertTrue(
                full.content.hasPrefix(parts.content),
                "offset \(offset): content \(parts.content.debugDescription)"
            )
        }
    }

    // MARK: - A call is still a call

    /// A call block is not deleted and its markers are not shown: it becomes the
    /// canonical block every other family puts in `content`, and it parses back
    /// into the call the model asked for.
    func testAToolCallBecomesTheCanonicalBlock() {
        let text = callReply(
            name: "shell_run", json: #"{"name":"shell_run","args":{"command":"ls"}}"#
        )
        let parts = Inkling2Reply.split(text, markers: markers)
        XCTAssertFalse(parts.content.contains(markers.contentInvokeToolJSON))
        XCTAssertFalse(parts.content.contains(markers.model))
        let parsed = StreamingToolParser.shared.parseStreamingToolCalls(
            from: parts.content, format: .qwenXML
        )
        XCTAssertEqual(parsed.calls.count, 1, "reduced content: \(parts.content)")
        XCTAssertEqual(parsed.calls.first?.name, "shell_run")
        XCTAssertEqual(parsed.calls.first?.arguments["command"] as? String, "ls")
    }

    /// A control marker inside a JSON STRING argument is data, not framing.
    ///
    /// The block's end used to be found by scanning for the next structural
    /// marker, so an argument whose text carried `<|end_message|>` cut the call
    /// in half and showed the rest of the payload as prose. The end is now
    /// located by parsing the payload OBJECT, so the marker stays in the value
    /// where the model put it.
    func testAControlMarkerInsideAnArgumentDoesNotEndTheCall() {
        let note = "before \(markers.endMessage) after"
        let json = "{\"name\":\"file_write\",\"args\":{\"path\":\"a.txt\",\"content\":"
            + Inkling2TemplateJSON.quoted(note) + "}}"
        let text = callReply(name: "file_write", json: json)
        let parts = Inkling2Reply.split(text, markers: markers)
        let parsed = StreamingToolParser.shared.parseStreamingToolCalls(
            from: parts.content, format: .qwenXML
        )
        XCTAssertEqual(parsed.calls.count, 1, "reduced content: \(parts.content)")
        XCTAssertEqual(parsed.calls.first?.name, "file_write")
        XCTAssertEqual(parsed.calls.first?.arguments["content"] as? String, note)
        XCTAssertEqual(parsed.calls.first?.arguments["path"] as? String, "a.txt")
    }

    /// A call whose JSON never finished is prose, exactly as the dialect's own
    /// freeze rule treats it -- the payload is kept, the marker between the name
    /// and it is not.
    func testAnUnfinishedCallStaysProse() {
        let text = callReply(name: "shell_run", json: #"{"name":"shell_run","args":{"comm"#)
        let parts = Inkling2Reply.split(text, markers: markers)
        XCTAssertFalse(parts.content.contains(markers.contentInvokeToolJSON))
        XCTAssertTrue(parts.content.contains("shell_run"))
        XCTAssertTrue(parts.content.contains("\"comm"))
        XCTAssertTrue(
            StreamingToolParser.shared
                .parseStreamingToolCalls(from: parts.content, format: .qwenXML)
                .calls.isEmpty,
            "an incomplete call must not become executable"
        )
    }

    // MARK: - The property a streaming client depends on

    /// Every prefix of a reply reduces to a prefix of the reply's answer, and of
    /// its reasoning.
    ///
    /// This is the whole reason the reduction is a walker: `safeStreamDelta`
    /// only ever sends the suffix of the engine's snapshot a client has not seen,
    /// so a snapshot that stopped extending what was sent would stall the stream.
    /// A strip that could shrink -- or a hold-back that released late without
    /// holding -- fails here, on every offset, with no model.
    func testEveryPrefixOfAReplyReducesToAPrefixOfItsAnswer() {
        let text = reply(
            reasoning: "The user asks name three primary colours.",
            answer: "Red, blue and yellow."
        ) + callReply(name: "shell_run", json: #"{"name":"shell_run","args":{"command":"ls"}}"#)
        let full = Inkling2Reply.split(text, markers: markers)
        XCTAssertTrue(full.content.contains("Red, blue and yellow."))
        // The first prefix that carries the whole role marker: shorter ones are
        // not this family's rendering at all, and say so.
        for offset in markers.model.count...text.count {
            let prefix = String(text.prefix(offset))
            let parts = Inkling2Reply.split(prefix, markers: markers)
            XCTAssertTrue(parts.recognized, "offset \(offset): \(prefix.debugDescription)")
            XCTAssertTrue(
                full.content.hasPrefix(parts.content),
                "offset \(offset): content \(parts.content.debugDescription) "
                    + "does not prefix \(full.content.debugDescription)"
            )
            XCTAssertTrue(
                full.reasoning.hasPrefix(parts.reasoning),
                "offset \(offset): reasoning \(parts.reasoning.debugDescription) "
                    + "does not prefix \(full.reasoning.debugDescription)"
            )
        }
    }

    /// The two shapes a review found in the walker above, kept as its own corpus
    /// so a regression fails on the exact frame: both made the snapshot longer
    /// without EXTENDING what had been sent, which `safeStreamDelta` answers
    /// with "" for the rest of the turn.
    ///
    /// The pair is checked frame against frame, not only final against prefix:
    /// the defect is a step backwards between two adjacent frames, and an
    /// end-to-end comparison can pass while one intermediate frame shrinks.
    func testAMultiBlockTurnStaysAppendOnlyWhenItsCloserArrives() {
        let shapes = [
            // A prose block the model never closed, followed by a content block
            // whose closer is what makes the first block's fallback end arrive.
            markers.model + "Sure, let me check."
                + markers.model + markers.contentText + "Hi" + markers.endMessage,
            // The same shape one frame earlier: the second block's invoke marker
            // completes while the first block is still unsettled, which used to
            // read the first block as an unfinished payload and take its prose
            // back.
            markers.model + "lead " + markers.model + "f"
                + markers.contentInvokeToolJSON + "{",
            // ... and with a thinking block in front instead of a role marker.
            markers.model + "lead " + markers.model + markers.contentThinking + "hmm",
        ]
        for text in shapes {
            var lastContent = ""
            var lastReasoning = ""
            for offset in markers.model.count...text.count {
                let prefix = String(text.prefix(offset))
                let parts = Inkling2Reply.split(prefix, markers: markers)
                XCTAssertTrue(parts.recognized, "offset \(offset): \(prefix.debugDescription)")
                XCTAssertTrue(
                    parts.content.hasPrefix(lastContent),
                    "offset \(offset): content \(parts.content.debugDescription) "
                        + "does not extend \(lastContent.debugDescription)"
                )
                XCTAssertTrue(
                    parts.reasoning.hasPrefix(lastReasoning),
                    "offset \(offset): reasoning \(parts.reasoning.debugDescription) "
                        + "does not extend \(lastReasoning.debugDescription)"
                )
                lastContent = parts.content
                lastReasoning = parts.reasoning
            }
        }
    }

    // MARK: - Everything else is left alone

    /// Text that is not this family's rendering -- a client's plain echo, a
    /// continuation from another dialect -- comes back untouched and says so, so
    /// the caller keeps its own splitter.
    /// The vocabulary's OTHER content markers are blocks, not prose with a tag
    /// in front: their bodies are shown, their markers are not.
    ///
    /// They used to fall through to the CALL branch, which rendered the marker
    /// and the body as the model's text -- this family's control syntax on the
    /// wire, which is the one thing this reduction exists to prevent.
    func testTheOtherContentMarkersAreConsumedRatherThanShownRaw() {
        let text = markers.model
            + markers.contentToolError + "permission denied" + markers.endMessage
            + markers.model + markers.contentInvokeToolText + "a call in text form"
            + markers.endMessage
            + markers.model + markers.contentXML + "<x/>" + markers.endMessage
            + markers.model + markers.contentImage + markers.imagePlaceholder + markers.endMessage
            + markers.model + markers.contentText + "the answer" + markers.endMessage
            + markers.contentModelEndSampling
        let parts = Inkling2Reply.split(text, markers: markers)
        XCTAssertTrue(parts.recognized)
        XCTAssertTrue(parts.content.contains("permission denied"), "content: \(parts.content)")
        XCTAssertTrue(parts.content.contains("a call in text form"), "content: \(parts.content)")
        XCTAssertTrue(parts.content.hasSuffix("the answer"), "content: \(parts.content)")
        for marker in [
            markers.contentToolError, markers.contentInvokeToolText, markers.contentXML
        ] {
            XCTAssertFalse(parts.content.contains(marker), "content carries \(marker)")
        }
        // An image block's body is the PLACEHOLDER token, not text: showing it
        // would put an id on the wire that asks for a picture nobody attached,
        // and a later image turn refuses a content that already carries one.
        XCTAssertFalse(
            parts.content.contains(markers.imagePlaceholder),
            "content: \(parts.content)"
        )
        XCTAssertFalse(parts.content.contains(markers.contentImage))
    }

    /// A content marker opens a block, so it also ENDS the one before it: a text
    /// block that never wrote its closer must not swallow the `content_tool_error`
    /// block (and its marker) into the answer.
    func testAContentMarkerEndsAnUnclosedBlockBeforeIt() {
        let text = markers.model + markers.contentText + "the answer"
            + markers.model + markers.contentToolError + "denied" + markers.endMessage
        let parts = Inkling2Reply.split(text, markers: markers)
        XCTAssertTrue(parts.recognized)
        XCTAssertFalse(parts.content.contains(markers.contentToolError), "content: \(parts.content)")
        XCTAssertTrue(parts.content.contains("the answer"))
        XCTAssertTrue(parts.content.contains("denied"), "content: \(parts.content)")
    }

    func testTextWithoutTheRoleMarkerIsLeftAlone() {
        let text = "Red, blue and yellow."
        let parts = Inkling2Reply.split(text, markers: markers)
        XCTAssertFalse(parts.recognized)
        XCTAssertEqual(parts.content, text)
        XCTAssertEqual(parts.reasoning, "")
        XCTAssertFalse(parts.isThinking)
    }

    /// A STREAMING frame whose first role marker is still partial is this
    /// family's rendering too. Calling it unrecognized made the caller fall back
    /// to the raw text, which put "<|message_" on the wire one frame before the
    /// marker completed.
    func testAPartialOpeningMarkerHasNoSettledText() {
        let full = markers.model
        for cut in 1..<full.count {
            let partial = String(full.prefix(cut))
            let parts = Inkling2Reply.split(partial, markers: markers)
            XCTAssertTrue(parts.recognized, "a prefix of the role marker: \(partial.debugDescription)")
            XCTAssertEqual(parts.content, "", "nothing has been written yet")
            XCTAssertEqual(parts.reasoning, "")
        }
        // And a frame that carries the marker plus a block still splits.
        let text = markers.model + markers.contentText + "Red" + markers.endMessage
        let parts = Inkling2Reply.split(text, markers: markers)
        XCTAssertTrue(parts.recognized)
        XCTAssertEqual(parts.content, "Red")
    }

    /// Framing that precedes the marker (BOS, whitespace) is not part of the
    /// turn's text, and it does not stop the turn being recognized.
    func testFramingBeforeTheMarkerIsNotShown() {
        let text = "\n " + reply(reasoning: "r", answer: "Red.")
        let parts = Inkling2Reply.split(text, markers: markers)
        XCTAssertTrue(parts.recognized, "the marker is present, just not first")
        XCTAssertEqual(parts.content, "Red.")
        XCTAssertEqual(parts.reasoning, "r")
        XCTAssertFalse(parts.content.contains(markers.model))
    }

    /// The BOS token arrives as TEXT ahead of the role marker, and BOTH reducers
    /// have to read it the same way.
    ///
    /// They did not: `Inkling2Reply.split` accepted whitespace framing while
    /// `Inkling2Prompt.splitRenderedAssistantTurn` demanded the marker at index
    /// 0, so the same turn was reduced by one and REFUSED by the other. The
    /// refusal is not harmless -- the history rebuild then renders the family's
    /// own control markers into `content` and the prompt stops matching the pin.
    func testBosFramingIsReadTheSameWayByBothReducers() throws {
        let body = markers.model + markers.contentText + "Red" + markers.endMessage
            + markers.contentModelEndSampling
        for framing in [
            markers.beginOfText,
            markers.beginOfText + "\n",
            "\n " + markers.beginOfText + " "
        ] {
            let text = framing + body
            let parts = Inkling2Reply.split(text, markers: markers)
            XCTAssertTrue(parts.recognized, framing.debugDescription)
            XCTAssertEqual(parts.content, "Red", framing.debugDescription)
            XCTAssertFalse(parts.content.contains(markers.model))
            let reduced = try XCTUnwrap(
                Inkling2Prompt(markers: markers).splitRenderedAssistantTurn(text),
                "the history rebuild refuses a turn the reply reducer accepts: "
                    + framing.debugDescription
            )
            XCTAssertEqual(reduced.content, "Red", framing.debugDescription)
        }
    }

    /// The degenerate assistant turn -- no reasoning, no text, no calls --
    /// renders as the end-sampling marker alone, with no model message opened.
    /// The history rebuild must reduce it back: refusing a shape this renderer
    /// writes is a prefix that quietly stops matching.
    func testAnEmptyAssistantTurnRoundTripsThroughBothReducers() throws {
        let prompt = Inkling2Prompt(markers: markers)
        let rendered = try prompt.render(turn: .assistant(reasoning: nil, content: nil))
        XCTAssertEqual(rendered, markers.contentModelEndSampling)
        let parts = Inkling2Reply.split(rendered, markers: markers)
        XCTAssertTrue(parts.recognized)
        XCTAssertEqual(parts.content, "")
        let reduced = try XCTUnwrap(prompt.splitRenderedAssistantTurn(rendered))
        XCTAssertNil(reduced.reasoning)
        // NIL, not `""`: the marker alone is a turn that opened no text block,
        // and `""` re-rendered as an empty `content_text` block the model never
        // wrote -- which moved the prompt off its pinned prefix.
        XCTAssertNil(reduced.content)
        XCTAssertTrue(reduced.calls.isEmpty)
        XCTAssertEqual(
            try prompt.render(turn: .assistant(
                reasoning: reduced.reasoning, content: reduced.content, calls: reduced.calls
            )),
            rendered
        )
    }

    /// Prose BEFORE a role marker stays unrecognized on purpose: the reduction
    /// is append-only, so dropping text an earlier frame already sent would make
    /// `safeStreamDelta` see a snapshot that no longer extends what went out and
    /// stall the rest of the stream. Only framing (whitespace) is skipped.
    func testProseBeforeTheMarkerIsNotTreatedAsFraming() {
        let text = "Sure, here it is: " + markers.model + markers.contentText + "Red" + markers.endMessage
        let parts = Inkling2Reply.split(text, markers: markers)
        XCTAssertFalse(parts.recognized, "a marker later in the text does not make it this family's shape")
        XCTAssertEqual(parts.content, text, "the caller's own splitter gets the raw text it saw before")
    }

    // MARK: - The history rebuild's half

    /// Both shapes of a stored call are removed, and the prose around them is
    /// kept: the chat UI renders a turn's call from its own record, so leaving
    /// the call text in place would put the call into the prompt twice.
    func testRemovingCallBlocksKeepsTheProseAndDropsBothShapes() {
        let canonical = Inkling2ToolDialect.canonicalBlock(
            name: "shell_run", arguments: ["command": "ls"]
        )
        let familyRaw = callReply(
            name: "shell_run", json: #"{"name":"shell_run","args":{"command":"ls"}}"#
        )
        for stored in [canonical, familyRaw] {
            let kept = Inkling2Reply.removingCallBlocks(
                "Before " + stored + " after", markers: markers
            )
            XCTAssertFalse(kept.contains("shell_run"), "kept: \(kept.debugDescription)")
            XCTAssertFalse(kept.contains(markers.contentInvokeToolJSON))
            XCTAssertTrue(kept.contains("Before"))
            XCTAssertTrue(kept.contains("after"))
        }
    }

    /// The composition the history rebuild performs renders the call exactly
    /// once: the stored content carries it in the canonical block, which is
    /// removed, and the record's own block is what the template receives.
    func testTheHistoryRebuildRendersOneCallBlock() throws {
        let stored = Inkling2Reply.split(
            callReply(name: "shell_run", json: #"{"name":"shell_run","args":{"command":"ls"}}"#),
            markers: markers
        ).content
        var body = Inkling2Reply.removingCallBlocks(stored, markers: markers)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        body += (body.isEmpty ? "" : "\n") + Inkling2ToolDialect.renderCall(
            name: "shell_run", arguments: ["command": "ls"], markers: markers
        )
        let prompt = try Inkling2Prompt().render(
            turns: [.assistant(reasoning: nil, content: body, calls: [])], effort: 0
        )
        XCTAssertEqual(
            prompt.components(separatedBy: markers.contentInvokeToolJSON).count - 1, 1,
            "the call is in the prompt more than once: \(prompt.debugDescription)"
        )
        XCTAssertFalse(prompt.contains("<tool_call>"), "a canonical block survived into the prompt")
    }

    /// Framing whitespace between two blocks is still framing: a newline the
    /// model wrote after a closer must not leave that closer "undecided", which
    /// held the following answer back for every frame and then folded it --
    /// markers included -- into the reasoning at the final render.
    func testWhitespaceBetweenBlocksDoesNotSwallowTheNextBlock() {
        let text = markers.model + markers.contentThinking + "r" + markers.endMessage
            + "\n" + markers.model + markers.contentText + "a" + markers.endMessage
            + markers.contentModelEndSampling
        let full = Inkling2Reply.split(text, markers: markers)
        XCTAssertTrue(full.recognized)
        XCTAssertEqual(full.reasoning, "r")
        XCTAssertEqual(full.content, "\na")
        XCTAssertFalse(full.reasoning.contains(markers.endMessage), "the closer leaked into reasoning")
        XCTAssertFalse(full.reasoning.contains(markers.model), "the role marker leaked into reasoning")
        // And it has to hold at every prefix: the streaming consumer only sends
        // what extends what it already sent.
        for offset in markers.model.count...text.count {
            let parts = Inkling2Reply.split(String(text.prefix(offset)), markers: markers)
            guard parts.recognized else { continue }
            XCTAssertTrue(
                full.reasoning.hasPrefix(parts.reasoning),
                "offset \(offset): reasoning \(parts.reasoning.debugDescription)"
            )
            XCTAssertTrue(
                full.content.hasPrefix(parts.content),
                "offset \(offset): content \(parts.content.debugDescription)"
            )
        }
    }

    /// A quoted end-sampling marker inside a body is data: the block goes on to
    /// close, so the text after the quote belongs to the answer rather than
    /// being cut. The quoted closer keeps its marker the same way, and the
    /// prompt-side reader of these bytes agrees.
    func testAQuotedEndSamplingMarkerDoesNotCutTheAnswer() {
        let text = markers.model + markers.contentText + "before "
            + markers.contentModelEndSampling + " after" + markers.endMessage
            + markers.contentModelEndSampling
        let parts = Inkling2Reply.split(text, markers: markers)
        XCTAssertEqual(parts.content, "before " + markers.contentModelEndSampling + " after")
        XCTAssertTrue(parts.reasoning.isEmpty)
        // The real end marker still ends the turn: nothing after it is shown.
        let extended = text + "A second turn the model started."
        XCTAssertEqual(Inkling2Reply.split(extended, markers: markers).content, parts.content)
    }
}

// MARK: - The wire

/// The same reduction, seen by a client: one real request over a real socket on
/// the published checkpoint.
///
/// The engine-level cases above prove the splitter; this proves the wiring,
/// which is where the defect was -- `TurnTextSplitter` sat between the raw
/// generation and `TurnResult.responseText`, so no splitter case could have seen
/// the markers reach a reply.
@MainActor
final class Inkling2ReplyWireTests: XCTestCase {

    /// A port of its own, taken from `TestServerPort` so it cannot be the one a
    /// case running beside it binds.
    private static let port = TestServerPort.inkling2Reply

    private struct Reply {
        let status: Int
        let content: String
        let reasoning: String
    }

    private func postChat(thinking: Bool, budget: Int) async throws -> Reply {
        let messages: [[String: Any]] = [
            ["role": "user", "content": "Name three primary colours."]
        ]
        let body: [String: Any] = [
            "model": "any",
            "max_tokens": budget,
            // Both shapes are worth a turn. With the channel asked CLOSED the
            // checkpoint may still open it -- effort 0 is "none", not "no
            // channel", which is the turn slice 89 measured -- and with it asked
            // OPEN the reasoning is written for certain, so the two turn
            // together cover both of this family's openings.
            "enable_thinking": thinking,
            "messages": messages
        ]
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(Self.port)/v1/chat/completions")!
        )
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        request.timeoutInterval = 240

        let (data, response) = try await URLSession.shared.data(for: request)
        let http = try XCTUnwrap(response as? HTTPURLResponse)
        let json = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any],
            "the chat route answered something other than a JSON object: \(String(decoding: data, as: UTF8.self))"
        )
        let choices = try XCTUnwrap(json["choices"] as? [[String: Any]])
        let message = try XCTUnwrap(choices.first?["message"] as? [String: Any])
        return Reply(
            status: http.statusCode,
            content: message["content"] as? String ?? "",
            reasoning: message["reasoning_content"] as? String ?? ""
        )
    }

    /// A reply carries text, not control syntax: no role marker and no block
    /// marker survives into either field, whichever way the turn opened.
    ///
    /// This is the case `TurnTextSplitter` could never have caught: the defect
    /// was in the wiring between the raw generation and `TurnResult`, so only a
    /// reply read back off the socket shows it.
    func testAChatReplyCarriesNoControlMarkers() async throws {
        // Inline reasoning is a server setting whose whole job is to fold the
        // reasoning into `content`, so it is turned OFF here: the case is about
        // which field the reasoning lands in, and that setting would answer for
        // it. (Its own form is pinned by the adapter's cases.)
        let fixture = try await inkling2StartServerFixture(
            port: Self.port,
            settings: [ServerController.inlineReasoningKey: false]
        )
        var replies: [(thinking: Bool, reply: Reply)] = []
        do {
            replies.append((false, try await postChat(thinking: false, budget: 96)))
            replies.append((true, try await postChat(thinking: true, budget: 96)))
        } catch {
            await fixture.restore()
            throw error
        }
        await fixture.restore()

        let markers = Inkling2PromptMarkers.familyDefault
        for (thinking, reply) in replies {
            let label = thinking ? "thinking on" : "thinking off"
            XCTAssertEqual(reply.status, 200, label)
            for marker in [
                markers.model, markers.contentThinking, markers.contentText,
                markers.contentImage, markers.contentInvokeToolJSON,
                markers.endMessage, markers.contentModelEndSampling
            ] {
                XCTAssertFalse(reply.content.contains(marker), "\(label): content carries \(marker)")
                XCTAssertFalse(reply.reasoning.contains(marker), "\(label): reasoning carries \(marker)")
            }
            // The turn said something, and it said it in one of the two fields.
            let spoken = reply.content + reply.reasoning
            XCTAssertFalse(
                spoken.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, label
            )
            XCTAssertTrue(
                spoken.contains(where: { $0.isLetter }),
                "\(label): neither field carries text: content=\(reply.content.debugDescription) "
                    + "reasoning=\(reply.reasoning.debugDescription)"
            )
            print("🔎 [inkling2 reply] \(label) content=\(reply.content.debugDescription)")
            print("🔎 [inkling2 reply] \(label) reasoning=\(reply.reasoning.debugDescription)")
        }
        // With the channel asked open the model reasons for certain, and the
        // bytes go to the field the protocol has for them rather than into the
        // answer.
        let openTurn = try XCTUnwrap(replies.first(where: { $0.thinking })?.reply)
        XCTAssertFalse(
            openTurn.reasoning.isEmpty,
            "a thinking-on reply reported no reasoning: content=\(openTurn.content.debugDescription)"
        )
    }
}
