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
}
