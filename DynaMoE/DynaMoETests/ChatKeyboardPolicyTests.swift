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
        // What AppKit really sends for an arrow key carries `.numericPad` and
        // `.function`; neither means a modifier was held.
        let plainArrowFlags: [NSEvent.ModifierFlags] = [[], [.numericPad], [.function, .numericPad]]
        for flags in plainArrowFlags {
            XCTAssertNil(action(ChatKeyboardPolicy.upArrowKeyCode, flags, focus: .composer))
            XCTAssertNil(action(ChatKeyboardPolicy.downArrowKeyCode, flags, focus: .composer))
            XCTAssertNil(action(ChatKeyboardPolicy.upArrowKeyCode, flags, focus: .elsewhere))
            XCTAssertNil(action(ChatKeyboardPolicy.downArrowKeyCode, flags, focus: .elsewhere))
        }
    }

    func testPlainArrowsScrollOnlyTheFocusedTranscript() {
        // The real arrow-key event carries `.function` too -- it marks function
        // keys in general, not the Fn key -- and must still be a line scroll.
        let plainArrowFlags: [NSEvent.ModifierFlags] = [[], [.numericPad], [.function, .numericPad]]
        for flags in plainArrowFlags {
            XCTAssertEqual(action(ChatKeyboardPolicy.upArrowKeyCode, flags, focus: .transcript), .scroll(.lineUp))
            XCTAssertEqual(action(ChatKeyboardPolicy.downArrowKeyCode, flags, focus: .transcript), .scroll(.lineDown))
        }
    }

    func testCommandArrowsJumpOnlyTheFocusedTranscript() {
        // Same flags AppKit adds to a real Cmd+arrow event.
        let commandArrow: NSEvent.ModifierFlags = [.command, .function, .numericPad]
        XCTAssertEqual(action(ChatKeyboardPolicy.upArrowKeyCode, commandArrow, focus: .transcript), .scroll(.toTop))
        XCTAssertEqual(action(ChatKeyboardPolicy.downArrowKeyCode, commandArrow, focus: .transcript), .scroll(.toBottom))
        XCTAssertNil(action(ChatKeyboardPolicy.upArrowKeyCode, commandArrow, focus: .composer))
        XCTAssertNil(action(ChatKeyboardPolicy.downArrowKeyCode, commandArrow, focus: .composer))
        XCTAssertNil(action(ChatKeyboardPolicy.upArrowKeyCode, commandArrow, focus: .elsewhere))
        XCTAssertNil(action(ChatKeyboardPolicy.downArrowKeyCode, commandArrow, focus: .elsewhere))
    }

    // MARK: - Fn + arrows (delivered as Page Up / Page Down)

    func testPageKeysSwitchChatsOutsideTheTranscript() {
        XCTAssertEqual(action(ChatKeyboardPolicy.pageUpKeyCode, focus: .composer), .selectPreviousChat)
        XCTAssertEqual(action(ChatKeyboardPolicy.pageDownKeyCode, focus: .composer), .selectNextChat)
        XCTAssertNil(action(ChatKeyboardPolicy.pageUpKeyCode, focus: .elsewhere))
        XCTAssertNil(action(ChatKeyboardPolicy.pageDownKeyCode, focus: .elsewhere))
    }

    func testPageKeysPageTheFocusedTranscript() {
        XCTAssertEqual(action(ChatKeyboardPolicy.pageUpKeyCode, focus: .transcript), .scroll(.pageUp))
        XCTAssertEqual(action(ChatKeyboardPolicy.pageDownKeyCode, focus: .transcript), .scroll(.pageDown))
    }

    func testPageKeysBehaveTheSameWithOrWithoutTheFlagsAppKitAdds() {
        // Page Up / Page Down may arrive with `.function` and/or `.numericPad`
        // set; neither changes what the key means.
        let pageFlags: [NSEvent.ModifierFlags] = [
            [], [.numericPad], [.function], [.function, .numericPad]
        ]
        for flags in pageFlags {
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
