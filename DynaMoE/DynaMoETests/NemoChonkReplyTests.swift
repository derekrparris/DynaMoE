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
        ]
        for full in texts {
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
                XCTAssertFalse(
                    frame.resp.contains("[THINK"),
                    String(full[..<index]).debugDescription
                )
                previousThinking = frame.thinking
                previousContent = frame.resp
            }
        }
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

    /// A second `[TOOL_CALLS]` with no `[ARGS]` between them ends the first
    /// call's region: the first call has no arguments, the second parses.
    func testASecondCallMarkerEndsTheFirstCallsRegion() {
        let parts = split("[TOOL_CALLS]a [TOOL_CALLS]b[ARGS]{\"x\": 1}")
        XCTAssertTrue(parts.content.contains("function=b"), parts.content.debugDescription)
        XCTAssertFalse(
            parts.content.contains("function=a [TOOL_CALLS]b"), parts.content.debugDescription
        )
    }

    /// The argument JSON is kept verbatim: a `</` inside a string is not
    /// rewritten to `<\/`, so `canonicalCalls` hands the model back its own
    /// bytes.
    func testTheArgumentJSONIsNotRewritten() {
        let json = "{\"content\": \"</div>\"}"
        let parts = split("[TOOL_CALLS]write[ARGS]" + json + "</s>")
        let calls = NemoChonkReply.canonicalCalls(in: parts.content)
        XCTAssertEqual(calls.count, 1)
        XCTAssertEqual(calls[0].name, "write")
        XCTAssertEqual(calls[0].argumentsJSON, json)
        XCTAssertTrue(parts.content.contains(json), parts.content.debugDescription)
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
}
