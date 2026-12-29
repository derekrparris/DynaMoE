//
//  ChatKeyboardShortcuts.swift
//  DynaMoE
//
//  The keyboard layer for the chat window: switching conversations, New Chat,
//  toggling focus between the input box and the chat body, and scrolling the
//  transcript from the keyboard.
//
//  The classification and the scroll arithmetic are pure (`ChatKeyboardPolicy`,
//  `TranscriptScrollPolicy`) so the rules can be tested without a window. The
//  AppKit half is `ChatKeyboardController`: it owns the local key monitor, knows
//  which view holds focus, and moves the transcript's own NSScrollView.
//

import AppKit
import SwiftUI

extension Notification.Name {
    /// Posted by File ▸ New Chat; `ContentView` owns the conversation list.
    static let newChatRequested = Notification.Name("newChatRequested")
}

/// Where keyboard focus sits, as far as the shortcuts are concerned.
nonisolated enum ChatKeyboardFocus: Equatable {
    /// The chat body is first responder: navigation keys scroll it.
    case transcript
    /// The input box (or the window itself) is first responder: the editor's
    /// own keys belong to it.
    case composer
    /// Some other control (a sidebar row, the rename field, a toolbar button):
    /// shortcuts that would move focus stay out of its way.
    case elsewhere
}

/// One scrolling move, shared by the policy and the AppKit scroller.
nonisolated enum TranscriptScrollStep: Equatable {
    case lineUp
    case lineDown
    case pageUp
    case pageDown
    case toTop
    case toBottom
}

/// What one key press means in the chat window.
nonisolated enum ChatKeyboardAction: Equatable {
    case selectPreviousChat
    case selectNextChat
    case focusTranscript
    case focusComposer
    case scroll(TranscriptScrollStep)
}

/// Pure key classification: which press means which action, given where focus is.
nonisolated enum ChatKeyboardPolicy {
    // macOS virtual key codes (Carbon's kVK_*), named so the table below reads
    // as the keyboard.
    static let tabKeyCode: UInt16 = 48
    static let pageUpKeyCode: UInt16 = 116
    static let pageDownKeyCode: UInt16 = 121
    static let downArrowKeyCode: UInt16 = 125
    static let upArrowKeyCode: UInt16 = 126

    /// The modifiers that change what a key means. Three flags macOS sets for
    /// reasons unrelated to what was pressed are masked away:
    /// - `.numericPad` rides on every arrow and page key;
    /// - `.capsLock` can be on independently of navigation;
    /// - `.function` is set on EVERY function key, arrow keys included (they
    ///   produce `NSUpArrowFunctionKey` and friends), so it cannot be read as
    ///   "the Fn key is held". Fn + arrow reaches the app as Page Up / Page
    ///   Down -- macOS translates it before delivery -- which the table below
    ///   handles by key code.
    private static let meaningfulModifiers: NSEvent.ModifierFlags = [
        .shift, .control, .option, .command
    ]

    /// The action a key press means, or nil when the press belongs to whoever
    /// has focus (text editing, the key-view loop, the menu bar).
    static func action(
        keyCode: UInt16,
        modifiers: NSEvent.ModifierFlags,
        focus: ChatKeyboardFocus
    ) -> ChatKeyboardAction? {
        let flags = modifiers.intersection(meaningfulModifiers)

        switch keyCode {
        case tabKeyCode:
            // Only Shift+Tab is a shortcut, and only between the two surfaces it
            // toggles: from any other control the key-view loop keeps it.
            guard flags == [.shift] else { return nil }
            switch focus {
            case .transcript: return .focusComposer
            case .composer: return .focusTranscript
            case .elsewhere: return nil
            }

        case upArrowKeyCode, downArrowKeyCode:
            let isUp = keyCode == upArrowKeyCode
            if flags == [.command] {
                guard focus == .transcript else { return nil }
                return .scroll(isUp ? .toTop : .toBottom)
            }
            if flags.isEmpty {
                guard focus == .transcript else { return nil }
                return .scroll(isUp ? .lineUp : .lineDown)
            }
            return nil

        case pageUpKeyCode, pageDownKeyCode:
            // Fn + arrow as macOS delivers it (Page Up / Page Down). The
            // `.function` flag may or may not tag the event and is masked out
            // above, so only real modifiers can keep it out of this branch.
            guard flags.isEmpty else { return nil }
            return pageKeyAction(isUp: keyCode == pageUpKeyCode, focus: focus)

        default:
            return nil
        }
    }

    /// Fn + ↑/↓ (delivered as Page Up / Page Down): pages the transcript while
    /// it holds focus, and moves the sidebar selection everywhere else.
    private static func pageKeyAction(
        isUp: Bool,
        focus: ChatKeyboardFocus
    ) -> ChatKeyboardAction? {
        switch focus {
        case .transcript:
            return .scroll(isUp ? .pageUp : .pageDown)
        case .composer:
            return isUp ? .selectPreviousChat : .selectNextChat
        case .elsewhere:
            return nil
        }
    }

    /// The row `delta` away from `current` in sidebar order, wrapping at both
    /// ends so holding the shortcut cycles through the list. nil when there is
    /// nothing to move to (an empty list, or no movement requested).
    static func neighborIndex(current: Int?, delta: Int, count: Int) -> Int? {
        guard count > 0, delta != 0 else { return nil }
        let from = min(max(current ?? 0, 0), count - 1)
        return ((from + delta) % count + count) % count
    }
}

/// How far each scrolling key moves the transcript, measured as a distance from
/// the top of the document so the flipped/not-flipped question is answered in
/// exactly one place.
nonisolated enum TranscriptScrollPolicy {
    /// Points one arrow-key press moves the transcript: three lines of 13 pt body
    /// text at the default zoom.
    static let lineStep: CGFloat = 48

    static func targetDistance(
        from current: CGFloat,
        step: TranscriptScrollStep,
        maxDistance: CGFloat,
        viewportHeight: CGFloat
    ) -> CGFloat {
        let limit = max(0, finite(maxDistance))
        let clampedCurrent = min(max(0, finite(current)), limit)
        let page = max(0, finite(viewportHeight))

        let proposed: CGFloat
        switch step {
        case .lineUp: proposed = clampedCurrent - lineStep
        case .lineDown: proposed = clampedCurrent + lineStep
        case .pageUp: proposed = clampedCurrent - page
        case .pageDown: proposed = clampedCurrent + page
        case .toTop: proposed = 0
        case .toBottom: proposed = limit
        }
        return min(max(0, proposed), limit)
    }

    /// Measured geometry can be NaN or `.infinity` before layout; neither is a
    /// distance.
    private static func finite(_ value: CGFloat) -> CGFloat {
        value.isFinite ? value : 0
    }
}

/// The AppKit half of scrolling: moves the transcript's own NSScrollView by a
/// step, whichever way its document view is flipped.
@MainActor
enum TranscriptScrolling {
    static func scroll(_ scrollView: NSScrollView, by step: TranscriptScrollStep) {
        let clipView = scrollView.contentView
        let viewportHeight = clipView.bounds.height
        let documentHeight = scrollView.documentView?.frame.height ?? viewportHeight
        let maxDistance = max(0, documentHeight - viewportHeight)
        let isFlipped = clipView.isFlipped
        let currentDistance = isFlipped
            ? clipView.bounds.origin.y
            : maxDistance - clipView.bounds.origin.y
        let targetDistance = TranscriptScrollPolicy.targetDistance(
            from: currentDistance,
            step: step,
            maxDistance: maxDistance,
            viewportHeight: viewportHeight
        )
        let targetOriginY = isFlipped ? targetDistance : maxDistance - targetDistance
        clipView.scroll(to: NSPoint(x: clipView.bounds.origin.x, y: targetOriginY))
        scrollView.reflectScrolledClipView(clipView)
    }
}

/// The window's keyboard surface.
///
/// Owned by `ContentView` so the New Chat command and the conversation list can
/// share it, and handed to `ChatDetailView` for the transcript's focus and
/// scrolling. Deliberately not an `ObservableObject`: nothing renders from it, so
/// publishing would only re-evaluate the view tree.
@MainActor
final class ChatKeyboardController {
    /// The view that holds transcript focus. Weak because the transcript's scroll
    /// view is rebuilt whenever the conversation changes.
    weak var transcriptView: NSView?
    /// The composer's text view, for moving focus back into the input box.
    weak var composerTextView: NSTextView?
    /// Runs one classified shortcut against the live view state. Refreshed by
    /// `TranscriptKeyCatcher` on every SwiftUI update so it never calls into a
    /// stale view value.
    var onAction: ((ChatKeyboardAction) -> Void)?

    private var monitor: Any?

    /// The window the chat lives in: whichever of the two tracked views is
    /// attached. Events from any other window (Settings, About, Help, sheets) are
    /// left alone.
    var activeWindow: NSWindow? {
        transcriptView?.window ?? composerTextView?.window
    }

    var focus: ChatKeyboardFocus {
        guard let window = activeWindow else { return .elsewhere }
        if window.firstResponder === transcriptView { return .transcript }
        if window.firstResponder === composerTextView { return .composer }
        // Nothing focused (the window itself is first responder at launch):
        // treated like the composer, so Shift+Tab can still enter the transcript.
        if window.firstResponder === window || window.firstResponder == nil { return .composer }
        return .elsewhere
    }

    var isTranscriptFocused: Bool {
        guard let window = activeWindow, let transcriptView else { return false }
        return window.firstResponder === transcriptView
    }

    func installMonitor() {
        guard monitor == nil else { return }
        monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            // The monitor runs on the main thread, so the main-actor call is safe.
            // Only the Bool crosses out of `assumeIsolated`: returning NSEvent
            // from it would require NSEvent to be Sendable to the compiler.
            let handled = MainActor.assumeIsolated {
                self?.handleKeyDown(event) ?? false
            }
            return handled ? nil : event
        }
    }

    func removeMonitor() {
        if let monitor {
            NSEvent.removeMonitor(monitor)
        }
        monitor = nil
    }

    /// Returns true when the event was a chat shortcut and is consumed.
    private func handleKeyDown(_ event: NSEvent) -> Bool {
        guard let window = activeWindow, event.window === window else { return false }
        let currentFocus = focus
        // Never interrupt an in-progress IME composition in the composer.
        if currentFocus == .composer, composerTextView?.hasMarkedText() == true {
            return false
        }
        guard let action = ChatKeyboardPolicy.action(
            keyCode: event.keyCode,
            modifiers: event.modifierFlags,
            focus: currentFocus
        ) else { return false }
        onAction?(action)
        return true
    }

    func focusTranscript() {
        guard let transcriptView else { return }
        transcriptView.window?.makeFirstResponder(transcriptView)
    }

    func focusComposer() {
        guard let composerTextView else { return }
        composerTextView.window?.makeFirstResponder(composerTextView)
    }

    func scrollTranscript(by step: TranscriptScrollStep) {
        guard let scrollView = transcriptView?.enclosingScrollView else { return }
        TranscriptScrolling.scroll(scrollView, by: step)
    }
}

/// A zero-content NSView that can take keyboard focus for the transcript.
///
/// It exists to have an identity: the controller asks
/// `window.firstResponder === transcriptView` to know the chat body is focused,
/// and finds the transcript's scroll view from it with `enclosingScrollView`.
final class TranscriptKeyView: NSView {
    override var acceptsFirstResponder: Bool { true }

    override func keyDown(with event: NSEvent) {
        // Every scrolling key is claimed by ChatKeyboardController's monitor
        // before dispatch. Anything that reaches here is a stray keystroke while
        // the transcript holds focus (a letter, Escape): swallow it rather than
        // letting AppKit beep on each one.
    }
}

/// Plants a `TranscriptKeyView` in the transcript content and keeps the
/// controller pointed at it and at the latest action handler.
struct TranscriptKeyCatcher: NSViewRepresentable {
    let controller: ChatKeyboardController
    let onAction: (ChatKeyboardAction) -> Void

    func makeNSView(context: Context) -> TranscriptKeyView {
        let view = TranscriptKeyView()
        controller.transcriptView = view
        return view
    }

    func updateNSView(_ nsView: TranscriptKeyView, context: Context) {
        controller.transcriptView = nsView
        controller.onAction = onAction
    }
}
