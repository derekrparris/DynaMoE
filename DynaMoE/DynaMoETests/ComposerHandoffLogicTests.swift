//
//  ComposerHandoffLogicTests.swift
//  DynaMoE
//
//  Pure-logic coverage for what the composer editor does when the draft it
//  shows changes conversation: an ordinary text update is not a handoff, but a
//  switch always forgets the previous chat's undo stack and marked text, even
//  when both drafts happen to hold the same string.
//

import AppKit
import SwiftUI
import XCTest
@testable import DynaMoE

final class ComposerHandoffLogicTests: XCTestCase {

    func testAnOrdinaryTextUpdateIsNotAHandoff() {
        let owner = UUID()
        XCTAssertNil(
            ComposerHandoffPolicy.actions(
                previousOwner: owner,
                newOwner: owner,
                currentText: "a",
                newText: "ab",
                hasMarkedText: false
            ),
            "typing in one conversation keeps the editor's undo stack and composition"
        )
    }

    func testAHandoffAlwaysForgetsUndoAndRemeasures() {
        let a = UUID()
        let b = UUID()
        let actions = ComposerHandoffPolicy.actions(
            previousOwner: a,
            newOwner: b,
            currentText: "same",
            newText: "same",
            hasMarkedText: false
        )
        XCTAssertEqual(actions?.clearUndo, true, "Cmd-Z must not restore the other chat's text")
        XCTAssertEqual(actions?.remeasure, true)
        XCTAssertEqual(actions?.moveCaretToEnd, true)
        XCTAssertEqual(actions?.assignText, false, "identical drafts are not reassigned")
        XCTAssertEqual(actions?.discardMarkedText, false)
    }

    func testDifferentTextIsAssigned() {
        let actions = ComposerHandoffPolicy.actions(
            previousOwner: UUID(),
            newOwner: UUID(),
            currentText: "alpha",
            newText: "beta",
            hasMarkedText: false
        )
        XCTAssertEqual(actions?.assignText, true)
    }

    func testAMarkedCompositionIsDiscardedNotCommitted() {
        let actions = ComposerHandoffPolicy.actions(
            previousOwner: UUID(),
            newOwner: UUID(),
            currentText: "half a composition",
            newText: "",
            hasMarkedText: true
        )
        XCTAssertEqual(actions?.discardMarkedText, true)
        XCTAssertEqual(actions?.assignText, true)
    }

    /// Discarding a composition can change the text view's string even when it
    /// happened to equal the incoming draft, so matching text must still be
    /// reassigned after the discard.
    func testAMarkedCompositionWithMatchingTextStillAssigns() {
        let actions = ComposerHandoffPolicy.actions(
            previousOwner: UUID(),
            newOwner: UUID(),
            currentText: "same",
            newText: "same",
            hasMarkedText: true
        )
        XCTAssertEqual(actions?.discardMarkedText, true)
        XCTAssertEqual(actions?.assignText, true)
    }

    func testTheFirstOwnerIsAHandoffFromNothing() {
        // Uniform rule: the editor is created with its owner already recorded,
        // so this transition does not occur in practice, but the policy should
        // not special-case nil into something half-applied.
        let actions = ComposerHandoffPolicy.actions(
            previousOwner: nil,
            newOwner: UUID(),
            currentText: "",
            newText: "draft",
            hasMarkedText: false
        )
        XCTAssertEqual(actions?.assignText, true)
        XCTAssertEqual(actions?.clearUndo, true)
        XCTAssertEqual(actions?.remeasure, true)
    }
}

/// The one part of the handoff that is AppKit rather than policy: the composer
/// must register its edits on its OWN undo manager. If it registered on the
/// window's, clearing it on a switch would either do nothing (letting Cmd-Z
/// restore another chat's text) or throw away unrelated undo history.
@MainActor
final class ComposerTextViewUndoTests: XCTestCase {

    private func makeTextView() -> ComposerTextView {
        let storage = NSTextStorage()
        let layoutManager = NSLayoutManager()
        storage.addLayoutManager(layoutManager)
        let container = NSTextContainer(size: NSSize(width: 240, height: 1_000))
        layoutManager.addTextContainer(container)
        let textView = ComposerTextView(
            frame: NSRect(x: 0, y: 0, width: 240, height: 120),
            textContainer: container
        )
        textView.allowsUndo = true
        return textView
    }

    func testTheComposerRegistersItsEditsOnItsOwnUndoManager() {
        let textView = makeTextView()
        textView.insertText("hello", replacementRange: NSRange(location: 0, length: 0))
        XCTAssertEqual(textView.string, "hello")
        XCTAssertTrue(
            textView.undoManager?.canUndo ?? false,
            "an edit must land on the manager a conversation switch clears"
        )
        textView.undoManager?.removeAllActions()
        XCTAssertFalse(textView.undoManager?.canUndo ?? false)
    }

    private func makeCoordinator() -> MacTextEditor.Coordinator {
        MacTextEditor.Coordinator(
            MacTextEditor(text: .constant(""), placeholder: "", onCommit: {})
        )
    }

    func testAHandoffReplacesTheTextAndForgetsTheUndoStack() {
        let textView = makeTextView()
        textView.insertText("typed in the other chat", replacementRange: NSRange(location: 0, length: 0))
        XCTAssertTrue(textView.undoManager?.canUndo ?? false)

        let incoming = "the incoming draft"
        let actions = ComposerHandoffPolicy.actions(
            previousOwner: UUID(),
            newOwner: UUID(),
            currentText: textView.string,
            newText: incoming,
            hasMarkedText: false
        )
        XCTAssertNotNil(actions)
        guard let actions else { return }
        makeCoordinator().handOff(to: textView, text: incoming, actions: actions)

        XCTAssertEqual(textView.string, incoming)
        XCTAssertFalse(
            textView.undoManager?.canUndo ?? false,
            "Cmd-Z in the new conversation must not restore the old one's text"
        )
        XCTAssertEqual(
            textView.selectedRange(),
            NSRange(location: (incoming as NSString).length, length: 0),
            "the caret starts at the end of the incoming draft"
        )
    }

    func testAHandoffOfIdenticalTextStillClearsUndo() {
        let textView = makeTextView()
        textView.insertText("same", replacementRange: NSRange(location: 0, length: 0))
        let actions = ComposerHandoffPolicy.actions(
            previousOwner: UUID(),
            newOwner: UUID(),
            currentText: "same",
            newText: "same",
            hasMarkedText: false
        )
        XCTAssertEqual(actions?.assignText, false)
        guard let actions else { return }
        makeCoordinator().handOff(to: textView, text: "same", actions: actions)

        XCTAssertEqual(textView.string, "same")
        XCTAssertFalse(textView.undoManager?.canUndo ?? false)
    }

    /// The mute is the one thing the handoff's `isHandingOff` flag exists for:
    /// a text change delivered while the editor is being handed to another
    /// conversation must not write the outgoing chat's contents into the
    /// incoming binding.
    func testATextChangeDuringAHandoffWritesNothing() {
        let textView = makeTextView()
        textView.insertText("typed in the other chat", replacementRange: NSRange(location: 0, length: 0))

        var written: [String] = []
        var edits: [String] = []
        let editor = MacTextEditor(
            text: Binding(get: { "" }, set: { written.append($0) }),
            placeholder: "",
            onCommit: {},
            onUserEdit: { edits.append($0) }
        )
        let coordinator = MacTextEditor.Coordinator(editor)
        let actions = ComposerHandoffPolicy.actions(
            previousOwner: UUID(),
            newOwner: UUID(),
            currentText: textView.string,
            newText: "the incoming draft",
            hasMarkedText: false
        )
        guard let actions else { return XCTFail("a switch is a handoff") }

        coordinator.handOff(to: textView, text: "the incoming draft", actions: actions) {
            // A notification arriving mid-handoff: the delegate must ignore it.
            coordinator.handleTextDidChange(from: textView)
        }

        XCTAssertEqual(textView.string, "the incoming draft")
        XCTAssertTrue(written.isEmpty, "the outgoing chat's text must not reach the incoming binding")
        XCTAssertTrue(edits.isEmpty, "and it is not a user edit either")

        // Outside the handoff the same call writes, so the test is not passing
        // because the path is dead.
        coordinator.handleTextDidChange(from: textView)
        XCTAssertEqual(written, ["the incoming draft"])
        XCTAssertEqual(edits, ["the incoming draft"])
    }

    func testDismantlingTheEditorBreaksTheUndoRetainCycle() {
        let textView = makeTextView()
        textView.insertText("hello", replacementRange: NSRange(location: 0, length: 0))
        let scrollView = NSScrollView()
        scrollView.documentView = textView
        XCTAssertTrue(textView.undoManager?.canUndo ?? false)

        MacTextEditor.dismantleNSView(scrollView, coordinator: makeCoordinator())

        XCTAssertFalse(
            textView.undoManager?.canUndo ?? false,
            "the undo manager retains the text view, so teardown must empty it"
        )
    }
}
