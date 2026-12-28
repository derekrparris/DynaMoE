//
//  NemoChonkReplyTests.swift
//  DynaMoE
//
//  The v15 reply splitter: `[THINK]...[/THINK]` is reasoning, the rest is the
//  answer, and a `[TOOL_CALLS]name[ARGS]{json}` block becomes the canonical
//  `<tool_call><function=...>` block every other family emits.
//
//  The streaming cases matter most: the reduction must APPEND only, because
//  `ServerController.safeStreamDelta` delivers the suffix of the snapshot a
//  client has not seen yet -- a snapshot that ever shrank would stall the
//  stream for the rest of the turn.
//

import XCTest
@testable import DynaMoE

final class NemoChonkReplyTests: XCTestCase {

    private let markers = NemoChonkPromptMarkers.familyDefault

    private func split(_ text: String, isFinal: Bool = true) -> NemoChonkReplyParts {
        NemoChonkReply.split(text, markers: markers, isFinal: isFinal)
    }

    func testThinkingThenAnswer() {
        let parts = split("[THINK]2+2=4[/THINK]4")
        XCTAssertEqual(parts.reasoning, "2+2=4")
        XCTAssertEqual(parts.content, "4")
        XCTAssertTrue(parts.recognized)
        XCTAssertFalse(parts.isThinking)
    }

    func testBareAnswerIsNotRecognizedAsThisFamilysRendering() {
        let parts = split("Hello there")
        XCTAssertEqual(parts.reasoning, "")
        XCTAssertEqual(parts.content, "Hello there")
        XCTAssertFalse(parts.recognized)
    }

    func testAnUnterminatedThinkingBlockIsStillThinking() {
        let parts = split("[THINK]still thinking", isFinal: false)
        XCTAssertEqual(parts.reasoning, "still thinking")
        XCTAssertEqual(parts.content, "")
        XCTAssertTrue(parts.recognized)
        XCTAssertTrue(parts.isThinking)
    }

    func testEosOnlyIsAnEmptyRecognizedTurn() {
        let parts = split("</s>")
        XCTAssertEqual(parts, NemoChonkReplyParts(
            reasoning: "", content: "", recognized: true, isThinking: false
        ))
    }

    /// An answer that already ends with the closer is this family's rendering:
    /// returning it unrecognized made the renderer append a SECOND `</s>`
    /// (`Hello</s></s>`).
    func testAnAnswerThatEndsWithTheCloserShedsItOnce() {
        let parts = split("Hello</s>")
        XCTAssertTrue(parts.recognized)
        XCTAssertEqual(parts.content, "Hello")
        let rendered = try? NemoChonkPrompt().render(turn: .assistant(
            reasoning: nil, content: parts.content, calls: []
        ))
        XCTAssertEqual(rendered, "Hello</s>")
    }

    /// The gesture guard's stripper builds its NemoChonk arm from the marker
    /// constant rather than a typed copy, so a family call still reads as "no
    /// answer written".
    @MainActor
    func testTheGestureGuardStripsAFamilyCallBuiltFromTheMarker() {
        let call = markers.toolCalls + "get_weather" + markers.args + "{}"
        XCTAssertTrue(
            AgentHarness.shared.responseTextWithoutToolCalls(call)
                .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        )
        let answer = "Here you go." + call
        XCTAssertEqual(
            AgentHarness.shared.responseTextWithoutToolCalls(answer)
                .trimmingCharacters(in: .whitespacesAndNewlines),
            "Here you go."
        )
    }

    func testAPartialOpenerSettlesNothing() {
        let parts = split("[THI", isFinal: false)
        XCTAssertEqual(parts, NemoChonkReplyParts(
            reasoning: "", content: "", recognized: true, isThinking: false
        ))
    }

    func testAToolCallBecomesTheCanonicalBlock() {
        let parts = split("[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>")
        XCTAssertEqual(parts.reasoning, "")
        XCTAssertEqual(
            parts.content,
            "<tool_call><function=get_weather>{\"city\": \"Paris\"}</function></tool_call>"
        )
        XCTAssertTrue(parts.recognized)
    }

    func testThinkingThenToolCall() {
        let parts = split("[THINK]hmm[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>")
        XCTAssertEqual(parts.reasoning, "hmm")
        XCTAssertEqual(
            parts.content,
            "<tool_call><function=get_weather>{\"city\": \"Paris\"}</function></tool_call>"
        )
    }

    func testAnswerThenToolCall() {
        let parts = split("Let me check.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>")
        XCTAssertEqual(parts.reasoning, "")
        XCTAssertEqual(
            parts.content,
            "Let me check.<tool_call><function=get_weather>{\"city\": \"Paris\"}</function></tool_call>"
        )
    }

    func testAStreamingCallIsHeldUntilItsPayloadCloses() {
        let parts = split("[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Par", isFinal: false)
        XCTAssertEqual(parts.reasoning, "")
        XCTAssertEqual(parts.content, "")
        XCTAssertTrue(parts.recognized)
    }

    func testAPartialCloserIsWithheld() {
        let parts = split("[THINK]abc[/THI", isFinal: false)
        XCTAssertEqual(parts.reasoning, "abc")
        XCTAssertEqual(parts.content, "")
        XCTAssertTrue(parts.isThinking)
    }

    /// The append-only contract: every streaming prefix's reduction is a prefix
    /// of the next frame's reduction.
    func testTheReductionIsAppendOnlyAcrossStreamingFrames() {
        let full = "[THINK]plan[/THINK]Let me check.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>"
        var previous = NemoChonkReplyParts(reasoning: "", content: "", recognized: true, isThinking: false)
        var index = full.startIndex
        while index < full.endIndex {
            index = full.index(after: index)
            let frame = split(String(full[..<index]), isFinal: false)
            XCTAssertTrue(
                frame.reasoning.hasPrefix(previous.reasoning),
                "reasoning shrank at \(full[..<index])"
            )
            XCTAssertTrue(
                frame.content.hasPrefix(previous.content),
                "content shrank at \(full[..<index])"
            )
            previous = frame
        }
        let final = split(full, isFinal: true)
        XCTAssertTrue(final.reasoning.hasPrefix(previous.reasoning))
        XCTAssertTrue(final.content.hasPrefix(previous.content))
        XCTAssertEqual(final.reasoning, "plan")
        XCTAssertEqual(
            final.content,
            "Let me check.<tool_call><function=get_weather>{\"city\": \"Paris\"}</function></tool_call>"
        )
    }

    /// The effective split the engine shows a streaming frame: `NemoChonkReply.split`
    /// when it recognizes the text, `TurnTextSplitter` otherwise -- the same fallback
    /// `CompletionEngine.splitNemoText` applies. It is what `safeStreamDelta` sees.
    private func effective(_ text: String, isFinal: Bool) -> (thinking: String, resp: String) {
        let parts = split(text, isFinal: isFinal)
        guard parts.recognized else {
            // The v15 prompt ends with `[/INST]`, so `promptRequestsThinking`
            // answers false -- the same fallback the engine applies.
            let prompt = "<s>[INST]Hello[/INST]"
            let split = TurnTextSplitter.splitThinkingAndResponse(
                raw: text,
                promptRequestsThinking: TurnTextSplitter.promptRequestsThinking(prompt)
            )
            return (
                split.thinkClose || split.thinkOpen ? split.think : "",
                split.resp
            )
        }
        return (parts.reasoning, parts.content)
    }

    /// The append-only contract over the EFFECTIVE output, not just
    /// `NemoChonkReplyParts`: a streaming prefix that ends in a PARTIAL marker of
    /// any of the four structural markers must not leak the partial marker as text
    /// and then take it back when it completes -- a snapshot that shrinks stalls
    /// `ServerController.safeStreamDelta` for the rest of the turn.
    func testTheEffectiveOutputIsAppendOnlyForEveryMarker() {
        let texts = [
            "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>",
            "Here you go [THINK]plan[/THINK]answer",
            "Done</s>",
            "[THINK]still thinking",
            // Leading framing before the first marker: the unrecognized frames
            // used to emit it and the recognized frame then dropped it, a
            // snapshot that shrank when the marker arrived.
            "  Hello [THINK]plan[/THINK]answer",
            // A mid-text closer is data, and the frames around it still only
            // append.
            "The EOS token is </s> and then it stops",
            "[THINK]plan[/THINK]The EOS token is </s> and then it stops",
        ]
        for full in texts {
            let startsWithThink = full.drop(while: { $0.isWhitespace }).hasPrefix("[THINK]")
            var previousThinking = ""
            var previousContent = ""
            var index = full.startIndex
            while index < full.endIndex {
                index = full.index(after: index)
                let frame = effective(String(full[..<index]), isFinal: false)
                XCTAssertTrue(
                    frame.thinking.hasPrefix(previousThinking),
                    "thinking shrank at \(String(full[..<index]).debugDescription)"
                )
                XCTAssertTrue(
                    frame.resp.hasPrefix(previousContent),
                    "content shrank at \(String(full[..<index]).debugDescription)"
                )
                XCTAssertFalse(
                    frame.resp.contains("[TOOL_CALLS"),
                    String(full[..<index]).debugDescription
                )
                // A `[THINK]` that OPENS the turn is reasoning and never
                // reaches content. One after the answer has begun is prose by
                // design (see `testAMidTextThinkMarkerStaysInTheAnswer`), so it
                // is not forbidden here.
                if startsWithThink {
                    XCTAssertFalse(
                        frame.resp.contains("[THINK"),
                        String(full[..<index]).debugDescription
                    )
                }
                previousThinking = frame.thinking
                previousContent = frame.resp
            }
        }
    }

    /// A `[THINK]` written after the answer has begun is prose, not a
    /// reopened reasoning block: the rest of the answer must stay visible, and
    /// the matching `[/THINK]` is prose too. The review at `357b00d` found the
    /// live splitter hiding everything after a mid-text opener.
    func testAMidTextThinkMarkerStaysInTheAnswer() {
        let prose = "The token [THINK] opens reasoning."
        let parts = split(prose)
        XCTAssertEqual(parts.content, prose)
        XCTAssertEqual(parts.reasoning, "")
        // A quoted complete block keeps both markers as text.
        let quoted = "Write [THINK]plan[/THINK] to start reasoning."
        let quotedParts = split(quoted)
        XCTAssertEqual(quotedParts.content, quoted)
        XCTAssertEqual(quotedParts.reasoning, "")
        // A real reasoning block that opens the turn still works.
        let real = "[THINK]plan[/THINK]answer"
        let realParts = split(real)
        XCTAssertEqual(realParts.reasoning, "plan")
        XCTAssertEqual(realParts.content, "answer")
        // A stray closer with no opener is still dropped (the ChatML
        // tool-result continuation shape).
        XCTAssertEqual(split("reasoning text[/THINK]").content, "reasoning text")
    }

    /// A call inside a reasoning block does not freeze the turn: the splitter
    /// puts it in `reasoning`, so `content` has no call to parse.
    func testACallInsideAThinkingBlockDoesNotFreeze() {
        let inside = "[THINK]I should call [TOOL_CALLS]file_read[ARGS]{\"path\": \"/tmp/a\"} then answer[/THINK]Done"
        XCTAssertFalse(NemoChonkReply.shouldFreeze(inside))
        XCTAssertEqual(NemoChonkReply.split(inside).content, "Done")
        let after = "[THINK]plan[/THINK][TOOL_CALLS]file_read[ARGS]{\"path\": \"/tmp/a\"}"
        XCTAssertTrue(NemoChonkReply.shouldFreeze(after))
    }

    /// A `[THINK]` after visible output is prose for `split`, and the freeze
    /// and truncated-call recovery checks apply the SAME rule: a complete call
    /// after one freezes and stays visible to `textOutsideThinking` instead of
    /// being hidden while `parsedCalls` still executes it.
    func testAMidTextThinkMarkerDoesNotHideACallFromTheFreeze() {
        let text = "Answer " + markers.beginThink + " "
            + markers.toolCalls + "foo" + markers.args + "{\"x\": 1} "
            + markers.endThink
        let parts = split(text)
        XCTAssertEqual(parts.reasoning, "")
        XCTAssertTrue(parts.content.contains("<function=foo>"), parts.content)
        XCTAssertTrue(NemoChonkReply.shouldFreeze(text))
        XCTAssertTrue(
            NemoChonkReply.textOutsideThinking(in: text).contains(markers.toolCalls)
        )
        // A call inside the turn's OPENING reasoning block still does not
        // freeze and is still hidden from the recovery check.
        let inside = markers.beginThink + "I should call " + markers.toolCalls + "foo"
            + markers.args + "{} then answer" + markers.endThink + "Done"
        XCTAssertFalse(NemoChonkReply.shouldFreeze(inside))
        XCTAssertFalse(
            NemoChonkReply.textOutsideThinking(in: inside).contains(markers.toolCalls)
        )
    }

    /// A second `[TOOL_CALLS]` with no `[ARGS]` between them ends the first
    /// call's region: the first call has no arguments, the second parses.
    func testASecondCallMarkerEndsTheFirstCallsRegion() {
        let parts = split("[TOOL_CALLS]a [TOOL_CALLS]b[ARGS]{\"x\": 1}")
        XCTAssertTrue(parts.content.contains("function=b"), parts.content.debugDescription)
        XCTAssertFalse(
            parts.content.contains("function=a [TOOL_CALLS]b"), parts.content.debugDescription
        )
    }

    /// The argument JSON round-trips through the canonical block unchanged: a
    /// `</` inside a string is escaped to `<\/` in the BLOCK (so a non-JSON-aware
    /// consumer's non-greedy closer cannot end the block inside the JSON) and
    /// undone on extraction, so `canonicalCalls` hands the model back its own
    /// bytes.
    func testTheArgumentJSONRoundTripsThroughTheCanonicalBlock() {
        let json = "{\"content\": \"</div>\"}"
        let parts = split("[TOOL_CALLS]write[ARGS]" + json + "</s>")
        let calls = NemoChonkReply.canonicalCalls(in: parts.content)
        XCTAssertEqual(calls.count, 1)
        XCTAssertEqual(calls[0].name, "write")
        XCTAssertEqual(calls[0].argumentsJSON, json)
        XCTAssertFalse(
            parts.content.contains(json),
            "the block must not carry a literal `</`: \(parts.content.debugDescription)"
        )
        XCTAssertTrue(parts.content.contains("<\\/div>"), parts.content.debugDescription)
    }

    /// A string argument containing a CANONICAL CLOSER must not end the block
    /// for the consumers that scan for it: `StreamingToolParser`'s non-greedy
    /// `<function=...>([\s\S]*?)</function>` and `AgentHarness.parseToolCalls`'
    /// `<tool_call>([\s\S]*?)</tool_call>`. Before the escape was restored the
    /// body was truncated inside the JSON, the call was dropped or misparsed by
    /// the `<parameter=...>` harvester, and the history rebuild left the
    /// remainder as prose (losing the pinned prefix).
    func testAClosingTagArgumentDoesNotEndTheCanonicalBlock() {
        for closer in ["</function>", "</tool_call>"] {
            let json = "{\"content\": \"a \(closer) b\"}"
            let parts = split("[TOOL_CALLS]write[ARGS]" + json + "</s>")
            XCTAssertTrue(parts.recognized)
            // The block is one whole block: exactly one opener and one closer.
            XCTAssertEqual(
                parts.content.components(separatedBy: NemoChonkReply.canonicalOpen).count - 1, 1,
                "\(closer): \(parts.content.debugDescription)"
            )
            XCTAssertEqual(
                parts.content.components(separatedBy: NemoChonkReply.canonicalClose).count - 1, 1,
                "\(closer): \(parts.content.debugDescription)"
            )
            XCTAssertEqual(
                parts.content.components(separatedBy: "</function>").count - 1, 1,
                "\(closer): \(parts.content.debugDescription)"
            )
            // The shared streaming parser reads the whole JSON body.
            let parsed = StreamingToolParser.shared.parseStreamingToolCalls(
                from: parts.content, format: .qwenXML
            )
            XCTAssertEqual(parsed.calls.count, 1, "\(closer): \(parsed.brokenFragments)")
            XCTAssertEqual(parsed.calls.first?.name, "write")
            XCTAssertEqual(
                parsed.calls.first?.arguments["content"] as? String, "a \(closer) b",
                "\(closer): the argument value must be the model's own bytes"
            )
            // And the extraction hands back the model's own JSON.
            let calls = NemoChonkReply.canonicalCalls(in: parts.content)
            XCTAssertEqual(calls.count, 1, closer)
            XCTAssertEqual(calls[0].argumentsJSON, json, closer)
        }
    }

    /// The history rebuild renders the extracted call back into the prompt: the
    /// escape must not leak into `rawArguments`, so the model sees its own
    /// bytes and the pinned prefix survives.
    func testAClosingTagArgumentReplaysTheModelsOwnBytes() {
        let json = "{\"content\": \"</function> and </tool_call>\"}"
        let parts = split("[TOOL_CALLS]write[ARGS]" + json + "</s>")
        let calls = NemoChonkReply.canonicalCalls(in: parts.content)
        XCTAssertEqual(calls.count, 1)
        XCTAssertEqual(calls[0].argumentsJSON, json)
        let prompt = try? NemoChonkPrompt().render(turn: .assistant(
            reasoning: nil, content: nil, calls: calls
        ))
        XCTAssertEqual(
            prompt, "[TOOL_CALLS]write[ARGS]" + json + "</s>",
            "history replay must carry the model's own bytes, not the block's escape"
        )
    }

    /// An unparseable call is left as the model wrote it at the final render,
    /// with the marker and the payload intact.
    func testAnUnparseableCallIsLeftVerbatimAtTheFinalRender() {
        let raw = "Before [TOOL_CALLS]write[ARGS]{\"text\": \"unterminated} after"
        let final = split(raw, isFinal: true)
        XCTAssertEqual(final.content, raw)
        let streaming = split(raw, isFinal: false)
        XCTAssertTrue(streaming.content.hasPrefix("Before "))
        XCTAssertTrue(streaming.content.hasSuffix(" "))
    }

    // MARK: - The review at 8ff13f7

    /// A `</s>` in the middle of an answer is text, not the turn boundary: the
    /// end-of-text marker only closes the turn when it is trailing (ignoring
    /// whitespace). Before this, `contains(markers.endOfText)` in `hasMarker`
    /// made a bare answer that quoted the token recognized, and the walker cut
    /// it at the first `</s>`.
    func testAnAnswerThatQuotesTheCloserMidTextIsWhole() {
        let bare = "The EOS token is " + markers.endOfText + " and then it stops"
        let parts = split(bare)
        XCTAssertEqual(parts.content, bare)
        XCTAssertEqual(parts.reasoning, "")
        XCTAssertFalse(parts.recognized)

        // With a thinking block in front the text is recognized, and the
        // mid-text closer still stays in the answer instead of truncating it
        // or moving the rest of it into reasoning.
        let withThinking = markers.beginThink + "plan" + markers.endThink + bare
        let thought = split(withThinking)
        XCTAssertEqual(thought.reasoning, "plan")
        XCTAssertEqual(thought.content, bare)

        // A closer at the very start followed by an answer is text too; only
        // the bare closer is the empty turn.
        let leading = markers.endOfText + " means end of sequence"
        XCTAssertEqual(split(leading).content, leading)
        XCTAssertEqual(split(markers.endOfText).content, "")
    }

    /// The canonical block's closer is `</tool_call>` (angle brackets), and
    /// `canonicalBlock` escapes every `</` in the JSON argument as `<\/`. A
    /// string argument that spells the closer -- in either bracket spelling --
    /// must not end the block for any reader.
    func testACanonicalCloserInsideAStringDoesNotEndTheBlock() {
        for closer in [NemoChonkReply.canonicalClose, "[/tool_call]"] {
            let json = "{\"content\": \"\(closer)\(markers.beginThink)x\(markers.endThink)\"}"
            let raw = markers.toolCalls + "write" + markers.args + json + markers.endOfText
            let parts = split(raw)
            XCTAssertEqual(parts.reasoning, "", closer)
            XCTAssertEqual(
                parts.content.components(separatedBy: NemoChonkReply.canonicalOpen).count - 1, 1,
                "\(closer): \(parts.content.debugDescription)"
            )
            XCTAssertEqual(
                parts.content.components(separatedBy: NemoChonkReply.canonicalClose).count - 1, 1,
                "\(closer): \(parts.content.debugDescription)"
            )
            let calls = NemoChonkReply.canonicalCalls(in: parts.content)
            XCTAssertEqual(calls.count, 1, closer)
            XCTAssertEqual(calls[0].name, "write", closer)
            XCTAssertEqual(calls[0].argumentsJSON, json, closer)
            XCTAssertEqual(NemoChonkReply.removingCanonicalBlocks(parts.content), "", closer)
            // And the canonical block itself stays opaque to split.
            let replayed = split(parts.content)
            XCTAssertEqual(replayed.reasoning, "", closer)
            XCTAssertEqual(replayed.content, parts.content, closer)
        }
    }

    /// The P1 from the review at 351ef53, pinned: an OPEN JSON argument that
    /// contains a nested call or thinking marker is data. It must not freeze
    /// the turn, must not execute the nested call, and at the final render the
    /// whole raw text stays in content with nothing moved into reasoning.
    func testAnOpenPayloadWithANestedMarkerDoesNotFreezeOrExecute() {
        let inputs = [
            markers.toolCalls + "write" + markers.args
                + "{\"content\": \"" + markers.toolCalls + "foo" + markers.args + "{}",
            markers.toolCalls + "write" + markers.args
                + "{\"content\": \"" + markers.beginThink + "x" + markers.endThink,
            markers.toolCalls + "write" + markers.args
                + "{\"content\": \"" + markers.endOfText + " and more",
        ]
        for raw in inputs {
            XCTAssertFalse(
                NemoChonkReply.shouldFreeze(raw),
                "a half-written payload must not freeze: \(raw.debugDescription)"
            )
            let final = split(raw, isFinal: true)
            XCTAssertTrue(final.recognized, raw.debugDescription)
            XCTAssertEqual(final.reasoning, "", raw.debugDescription)
            XCTAssertEqual(final.content, raw, raw.debugDescription)
            XCTAssertTrue(
                NemoChonkReply.canonicalCalls(in: final.content).isEmpty,
                raw.debugDescription
            )
            XCTAssertFalse(
                final.content.contains(NemoChonkReply.canonicalOpen),
                raw.debugDescription
            )
            // Streaming holds the unfinished call back.
            let streaming = split(raw, isFinal: false)
            XCTAssertEqual(streaming.reasoning, "", raw.debugDescription)
            XCTAssertEqual(streaming.content, "", raw.debugDescription)
        }
    }

    /// A COMPLETE payload that merely CONTAINS a nested call marker still
    /// freezes and yields exactly one call -- the outer one.
    func testACompletePayloadWithANestedMarkerFreezesOnTheOuterCall() {
        let json = "{\"content\": \"" + markers.toolCalls + "foo" + markers.args + "{}\"}"
        let raw = markers.toolCalls + "write" + markers.args + json
        XCTAssertTrue(NemoChonkReply.shouldFreeze(raw))
        let parts = split(raw)
        XCTAssertEqual(parts.reasoning, "")
        let calls = NemoChonkReply.canonicalCalls(in: parts.content)
        XCTAssertEqual(calls.count, 1)
        XCTAssertEqual(calls[0].name, "write")
        XCTAssertEqual(calls[0].argumentsJSON, json)
    }

    // MARK: - The review at 569ba23

    /// A generation that starts with the literal characters `<s` streams
    /// append-only and keeps its tag: `<s>` is not framing to strip, it is
    /// content (an HTML `<s>` tag, or the model writing about BOS).
    func testALeadingLiteralBOSIsContentAndStreamsAppendOnly() {
        XCTAssertEqual(split("<s", isFinal: false).content, "<s")
        XCTAssertEqual(split("<s>", isFinal: false).content, "<s>")
        XCTAssertEqual(split("<s>Hello", isFinal: false).content, "<s>Hello")
        XCTAssertEqual(split("<s>Hello", isFinal: true).content, "<s>Hello")

        let full = "<s>Hello [THINK]plan[/THINK]!"
        var previous = ""
        var index = full.startIndex
        while index < full.endIndex {
            index = full.index(after: index)
            let frame = split(String(full[..<index]), isFinal: false)
            XCTAssertTrue(
                frame.content.hasPrefix(previous),
                "content shrank at \(full[..<index]): \(previous.debugDescription) -> \(frame.content.debugDescription)"
            )
            previous = frame.content
        }
    }

    /// A `\/` the model wrote inside a JSON argument must decode to `/` in
    /// `arguments`, not to literal backslashes. `canonicalBlock` escapes `\/`
    /// to `\\/` so the escape is reversible, and the shared parser decoded that
    /// escaped body; `unescapedCalls` now re-decodes from the unescaped JSON.
    func testBackslashSlashArgumentsAreDecodedThroughParsedCalls() {
        let json = #"{"url": "https:\/\/example.com"}"#
        let raw = markers.toolCalls + "write" + markers.args + json + markers.endOfText
        let parts = split(raw)
        let parsed = NemoChonkReply.parsedCalls(from: parts.content)
        XCTAssertEqual(parsed.calls.count, 1)
        XCTAssertEqual(parsed.calls[0].arguments["url"] as? String, "https://example.com")
        XCTAssertEqual(parsed.calls[0].rawArguments, json)
    }

    /// An unterminated `<tool_call>` opener (no JSON body) must not swallow a
    /// following real `[TOOL_CALLS]b[ARGS]` call.
    func testAnUnterminatedCanonicalOpenerDoesNotSwallowTheNextCall() {
        let raw = NemoChonkReply.canonicalOpen + " "
            + markers.toolCalls + "b" + markers.args + "{\"x\": 1}"
        let parts = split(raw, isFinal: true)
        let calls = NemoChonkReply.canonicalCalls(in: parts.content)
        XCTAssertEqual(calls.map(\.name), ["b"], parts.content.debugDescription)
    }

    /// `removingCanonicalBlocks` keeps an unterminated canonical opener and the
    /// prose after it, matching `split` (which keeps the whole text as content
    /// rather than treating it as a block).
    func testRemovingCanonicalBlocksKeepsAnUnterminatedOpenerAndTrailingProse() {
        let text = "Use " + NemoChonkReply.canonicalOpen + " to open a call."
        let parts = split(text)
        XCTAssertEqual(parts.content, text)
        XCTAssertEqual(NemoChonkReply.removingCanonicalBlocks(parts.content), text)
    }

    /// A tool name carrying `<`/`>` is escaped in the canonical block and
    /// unescaped on both extraction paths, so the name the executor matches is
    /// the model's own.
    func testAToolNameWithAngleBracketsRoundTripsThroughTheCanonicalBlock() {
        let name = "write<file>"
        let json = "{\"path\": \"/tmp/x\"}"
        let block = NemoChonkReply.canonicalBlock(name: name, argumentsJSON: json)
        XCTAssertTrue(block.contains("write&lt;file&gt;"), block)
        let calls = NemoChonkReply.canonicalCalls(in: block)
        XCTAssertEqual(calls.count, 1)
        XCTAssertEqual(calls[0].name, name)
        let parsed = StreamingToolParser.shared.parseStreamingToolCalls(
            from: block, format: .qwenXML
        )
        XCTAssertEqual(parsed.calls.count, 1)
        XCTAssertEqual(NemoChonkReply.unescapedCalls(parsed.calls).first?.name, name)
        // A literal `&lt;` in a name is distinct from an escaped `<`.
        let literal = "write&lt;file"
        XCTAssertEqual(
            NemoChonkReply.unescapedCallName(NemoChonkReply.escapedCallName(literal)),
            literal
        )
    }

    /// The shared parameter-repair normalization runs over the canonical block
    /// before its JSON body is parsed; it must not rewrite JSON string contents
    /// that happen to spell parameter markup.
    func testParameterNormalizationDoesNotRewriteJSONArgumentStrings() {
        let json = #"{"content": "<parameter|command=\"x\">"}"#
        let raw = markers.toolCalls + "write" + markers.args + json + markers.endOfText
        let parts = split(raw)
        let parsed = NemoChonkReply.parsedCalls(from: parts.content)
        XCTAssertEqual(parsed.calls.count, 1)
        XCTAssertEqual(
            parsed.calls[0].arguments["content"] as? String,
            "<parameter|command=\"x\">"
        )
        XCTAssertEqual(parsed.calls[0].rawArguments, json)
    }

    // MARK: - The review at 357b00d

    /// The NemoChonk parse path runs in a detached turn task: it must not touch the
    /// MainActor-isolated `AgentHarness`, and its raw-JSON fallback resolves known
    /// tool names through the registry's lock-protected mirror.
    func testTheNemoChonkParsePathRunsOffTheMainActor() async {
        _ = AgentHarness.shared
        let raw = "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}"
        let content = NemoChonkReply.split(raw).content
        let parsed = await Task.detached { () -> (names: [String], city: String?) in
            let result = NemoChonkReply.parsedCalls(from: content)
            return (result.calls.map(\.name), result.calls.first?.arguments["city"] as? String)
        }.value
        XCTAssertEqual(parsed.names, ["get_weather"])
        XCTAssertEqual(parsed.city, "Paris")

        let rawJSON = "{\"name\": \"shell_run\", \"arguments\": {\"command\": \"echo hi\"}}"
        let fallback = await Task.detached { () -> (names: [String], command: String?) in
            let result = NemoChonkReply.parsedCalls(from: rawJSON)
            return (result.calls.map(\.name), result.calls.first?.arguments["command"] as? String)
        }.value
        XCTAssertEqual(fallback.names, ["shell_run"])
        XCTAssertEqual(fallback.command, "echo hi")
    }

    /// The JSON-masking sentinel cannot collide with model text, and both JSON
    /// scanners are scalar-exact: a combining mark after an opening quote does not
    /// hide the quote.
    func testJsonMaskingSentinelCannotCollideAndCombiningMarksParse() {
        let colliding = "\u{E000}NEMO_JSON_0\u{E001} [ARGS]{\"a\": 1}"
        let masked = StreamingToolParser.protectingJSONPayloads(colliding) { text in
            text.replacingOccurrences(of: "[ARGS]", with: "[ARGS]x")
        }
        XCTAssertEqual(
            masked,
            colliding.replacingOccurrences(of: "[ARGS]", with: "[ARGS]x"),
            "a sentinel already present in the text must not be rewritten"
        )
        let combining = "{\"a\": \"\u{0301}x\"}"
        XCTAssertNotNil(
            StreamingToolParser.jsonValueEnd(in: combining, from: combining.startIndex),
            "the opening quote of the value must not merge with the combining mark"
        )
        XCTAssertEqual(
            NemoChonkReply.jsonObjectScan(in: combining, from: combining.startIndex),
            .ended(combining.endIndex)
        )
        let preceded = "[ARGS]{\"a\": \"\u{0301}x\"} after"
        let ranges = StreamingToolParser.jsonPayloadRanges(in: preceded)
        XCTAssertEqual(ranges.count, 1)
        XCTAssertEqual(String(preceded[ranges[0]]), "{\"a\": \"\u{0301}x\"}")
    }
}
