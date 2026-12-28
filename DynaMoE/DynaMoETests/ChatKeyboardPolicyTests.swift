//
//  ChatKeyboardPolicyTests.swift
//  DynaMoE
//
//  The keyboard rules of the chat window, pinned without a window: which key
//  means what in each focus state, how the sidebar selection moves, and where a
//  scroll step lands.
//

import XCTest
import AppKit
@testable import DynaMoE

final class ChatKeyboardPolicyTests: XCTestCase {

    private let allScrollSteps: [TranscriptScrollStep] = [
        .lineUp, .lineDown, .pageUp, .pageDown, .toTop, .toBottom
    ]

    private func action(
        _ keyCode: UInt16,
        _ modifiers: NSEvent.ModifierFlags = [],
        focus: ChatKeyboardFocus
    ) -> ChatKeyboardAction? {
        ChatKeyboardPolicy.action(keyCode: keyCode, modifiers: modifiers, focus: focus)
    }

    // MARK: - Arrow keys

    func testPlainArrowsNeverStealTextEditing() {
        XCTAssertNil(action(ChatKeyboardPolicy.upArrowKeyCode, [.numericPad], focus: .composer))
        XCTAssertNil(action(ChatKeyboardPolicy.downArrowKeyCode, [.numericPad], focus: .composer))
        XCTAssertNil(action(ChatKeyboardPolicy.upArrowKeyCode, focus: .elsewhere))
        XCTAssertNil(action(ChatKeyboardPolicy.downArrowKeyCode, focus: .elsewhere))
    }

    func testPlainArrowsScrollOnlyTheFocusedTranscript() {
        XCTAssertEqual(action(ChatKeyboardPolicy.upArrowKeyCode, focus: .transcript), .scroll(.lineUp))
        XCTAssertEqual(action(ChatKeyboardPolicy.downArrowKeyCode, focus: .transcript), .scroll(.lineDown))
        // The numeric-pad flag rides on every arrow key and must not matter.
        XCTAssertEqual(action(ChatKeyboardPolicy.upArrowKeyCode, [.numericPad], focus: .transcript), .scroll(.lineUp))
        XCTAssertEqual(action(ChatKeyboardPolicy.downArrowKeyCode, [.numericPad], focus: .transcript), .scroll(.lineDown))
    }

    func testCommandArrowsJumpOnlyTheFocusedTranscript() {
        XCTAssertEqual(action(ChatKeyboardPolicy.upArrowKeyCode, [.command], focus: .transcript), .scroll(.toTop))
        XCTAssertEqual(action(ChatKeyboardPolicy.downArrowKeyCode, [.command], focus: .transcript), .scroll(.toBottom))
        XCTAssertNil(action(ChatKeyboardPolicy.upArrowKeyCode, [.command], focus: .composer))
        XCTAssertNil(action(ChatKeyboardPolicy.downArrowKeyCode, [.command], focus: .composer))
        XCTAssertNil(action(ChatKeyboardPolicy.upArrowKeyCode, [.command], focus: .elsewhere))
    }

    // MARK: - Fn + arrows

    func testFunctionArrowsSwitchChatsOutsideTheTranscript() {
        XCTAssertEqual(action(ChatKeyboardPolicy.upArrowKeyCode, [.function], focus: .composer), .selectPreviousChat)
        XCTAssertEqual(action(ChatKeyboardPolicy.downArrowKeyCode, [.function], focus: .composer), .selectNextChat)
        XCTAssertNil(action(ChatKeyboardPolicy.upArrowKeyCode, [.function], focus: .elsewhere))
        XCTAssertNil(action(ChatKeyboardPolicy.downArrowKeyCode, [.function], focus: .elsewhere))
    }

    func testFunctionArrowsPageTheFocusedTranscript() {
        XCTAssertEqual(action(ChatKeyboardPolicy.upArrowKeyCode, [.function], focus: .transcript), .scroll(.pageUp))
        XCTAssertEqual(action(ChatKeyboardPolicy.downArrowKeyCode, [.function], focus: .transcript), .scroll(.pageDown))
        // `.numericPad` also rides on the arrow keys here.
        XCTAssertEqual(action(ChatKeyboardPolicy.upArrowKeyCode, [.function, .numericPad], focus: .transcript), .scroll(.pageUp))
    }

    func testPageKeysBehaveAsFunctionArrowsWithOrWithoutTheFunctionFlag() {
        // Apple keyboards translate Fn + ↑/↓ into Page Up / Page Down, and the
        // translated event does not keep `.function` on every keyboard.
        let modifiers: [NSEvent.ModifierFlags] = [
            [], [.function], [.function, .numericPad], [.numericPad]
        ]
        for flags in modifiers {
            XCTAssertEqual(action(ChatKeyboardPolicy.pageUpKeyCode, flags, focus: .composer), .selectPreviousChat)
            XCTAssertEqual(action(ChatKeyboardPolicy.pageDownKeyCode, flags, focus: .composer), .selectNextChat)
            XCTAssertEqual(action(ChatKeyboardPolicy.pageUpKeyCode, flags, focus: .transcript), .scroll(.pageUp))
            XCTAssertEqual(action(ChatKeyboardPolicy.pageDownKeyCode, flags, focus: .transcript), .scroll(.pageDown))
            XCTAssertNil(action(ChatKeyboardPolicy.pageUpKeyCode, flags, focus: .elsewhere))
            XCTAssertNil(action(ChatKeyboardPolicy.pageDownKeyCode, flags, focus: .elsewhere))
        }
    }

    // MARK: - Shift+Tab

    func testShiftTabTogglesBetweenComposerAndTranscript() {
        XCTAssertEqual(action(ChatKeyboardPolicy.tabKeyCode, [.shift], focus: .composer), .focusTranscript)
        XCTAssertEqual(action(ChatKeyboardPolicy.tabKeyCode, [.shift], focus: .transcript), .focusComposer)
        XCTAssertNil(action(ChatKeyboardPolicy.tabKeyCode, [.shift], focus: .elsewhere))
    }

    func testPlainTabIsLeftToTheEditor() {
        XCTAssertNil(action(ChatKeyboardPolicy.tabKeyCode, focus: .composer))
        XCTAssertNil(action(ChatKeyboardPolicy.tabKeyCode, focus: .transcript))
        XCTAssertNil(action(ChatKeyboardPolicy.tabKeyCode, [.shift, .command], focus: .composer))
    }

    // MARK: - Everything else

    func testUnrelatedKeysAreLeftAlone() {
        let returnKey: UInt16 = 36
        let spaceKey: UInt16 = 49
        let homeKey: UInt16 = 115
        let endKey: UInt16 = 119
        let aKey: UInt16 = 0
        for focus in [ChatKeyboardFocus.transcript, .composer, .elsewhere] {
            XCTAssertNil(action(returnKey, focus: focus))
            XCTAssertNil(action(spaceKey, focus: focus))
            XCTAssertNil(action(homeKey, focus: focus))
            XCTAssertNil(action(endKey, focus: focus))
            XCTAssertNil(action(aKey, focus: focus))
            XCTAssertNil(action(ChatKeyboardPolicy.upArrowKeyCode, [.shift], focus: focus))
            XCTAssertNil(action(ChatKeyboardPolicy.upArrowKeyCode, [.control], focus: focus))
            XCTAssertNil(action(ChatKeyboardPolicy.upArrowKeyCode, [.command, .shift], focus: focus))
            XCTAssertNil(action(ChatKeyboardPolicy.upArrowKeyCode, [.command, .function], focus: focus))
            XCTAssertNil(action(ChatKeyboardPolicy.pageUpKeyCode, [.command], focus: focus))
        }
    }

    // MARK: - Sidebar neighbor

    func testNeighborIndexWrapsAtBothEnds() {
        XCTAssertEqual(ChatKeyboardPolicy.neighborIndex(current: 0, delta: -1, count: 3), 2)
        XCTAssertEqual(ChatKeyboardPolicy.neighborIndex(current: 2, delta: 1, count: 3), 0)
        XCTAssertEqual(ChatKeyboardPolicy.neighborIndex(current: 1, delta: -1, count: 3), 0)
        XCTAssertEqual(ChatKeyboardPolicy.neighborIndex(current: 1, delta: 1, count: 3), 2)
        XCTAssertEqual(ChatKeyboardPolicy.neighborIndex(current: 0, delta: -1, count: 1), 0)
    }

    func testNeighborIndexDefaultsToTheFirstRowAndRefusesEmptyLists() {
        XCTAssertEqual(ChatKeyboardPolicy.neighborIndex(current: nil, delta: 1, count: 3), 1)
        XCTAssertEqual(ChatKeyboardPolicy.neighborIndex(current: nil, delta: -1, count: 3), 2)
        XCTAssertNil(ChatKeyboardPolicy.neighborIndex(current: 0, delta: 1, count: 0))
        XCTAssertNil(ChatKeyboardPolicy.neighborIndex(current: 0, delta: 0, count: 3))
        // An out-of-range current index is clamped into the list first.
        XCTAssertEqual(ChatKeyboardPolicy.neighborIndex(current: 99, delta: 1, count: 3), 0)
    }

    // MARK: - Scroll arithmetic

    func testLineStepsClampToTheDocument() {
        XCTAssertEqual(TranscriptScrollPolicy.targetDistance(from: 100, step: .lineUp, maxDistance: 1000, viewportHeight: 500), 52)
        XCTAssertEqual(TranscriptScrollPolicy.targetDistance(from: 100, step: .lineDown, maxDistance: 1000, viewportHeight: 500), 148)
        XCTAssertEqual(TranscriptScrollPolicy.targetDistance(from: 0, step: .lineUp, maxDistance: 1000, viewportHeight: 500), 0)
        XCTAssertEqual(TranscriptScrollPolicy.targetDistance(from: 1000, step: .lineDown, maxDistance: 1000, viewportHeight: 500), 1000)
        XCTAssertEqual(
            TranscriptScrollPolicy.targetDistance(from: 10, step: .lineDown, maxDistance: 1000, viewportHeight: 500) - 10,
            TranscriptScrollPolicy.lineStep
        )
    }

    func testPageStepsMoveOneViewportAndClamp() {
        XCTAssertEqual(TranscriptScrollPolicy.targetDistance(from: 600, step: .pageUp, maxDistance: 1000, viewportHeight: 500), 100)
        XCTAssertEqual(TranscriptScrollPolicy.targetDistance(from: 100, step: .pageUp, maxDistance: 1000, viewportHeight: 500), 0)
        XCTAssertEqual(TranscriptScrollPolicy.targetDistance(from: 0, step: .pageDown, maxDistance: 1000, viewportHeight: 500), 500)
        XCTAssertEqual(TranscriptScrollPolicy.targetDistance(from: 800, step: .pageDown, maxDistance: 1000, viewportHeight: 500), 1000)
    }

    func testTopAndBottomJumpToTheEdges() {
        XCTAssertEqual(TranscriptScrollPolicy.targetDistance(from: 300, step: .toTop, maxDistance: 1000, viewportHeight: 500), 0)
        XCTAssertEqual(TranscriptScrollPolicy.targetDistance(from: 800, step: .toTop, maxDistance: 1000, viewportHeight: 500), 0)
        XCTAssertEqual(TranscriptScrollPolicy.targetDistance(from: 300, step: .toBottom, maxDistance: 1000, viewportHeight: 500), 1000)
        XCTAssertEqual(TranscriptScrollPolicy.targetDistance(from: 0, step: .toBottom, maxDistance: 1000, viewportHeight: 500), 1000)
    }

    func testShortTranscriptsAndOutOfRangeInputsStayInsideTheDocument() {
        for step in allScrollSteps {
            XCTAssertEqual(TranscriptScrollPolicy.targetDistance(from: 0, step: step, maxDistance: 0, viewportHeight: 500), 0)
            XCTAssertEqual(TranscriptScrollPolicy.targetDistance(from: 300, step: step, maxDistance: 0, viewportHeight: 500), 0)
        }
        // Current offset beyond the document is clamped before stepping.
        XCTAssertEqual(TranscriptScrollPolicy.targetDistance(from: 5000, step: .lineUp, maxDistance: 1000, viewportHeight: 500), 952)
        XCTAssertEqual(TranscriptScrollPolicy.targetDistance(from: -50, step: .lineDown, maxDistance: 1000, viewportHeight: 500), 48)
        // Non-finite geometry is treated as zero rather than propagating NaN.
        XCTAssertEqual(TranscriptScrollPolicy.targetDistance(from: 100, step: .pageUp, maxDistance: .infinity, viewportHeight: .nan), 0)
        XCTAssertEqual(TranscriptScrollPolicy.targetDistance(from: .nan, step: .lineDown, maxDistance: 1000, viewportHeight: 500), 48)
    }
}
