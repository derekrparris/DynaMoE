//
//  StatusNotice.swift
//  DynaMoE
//
//  One transient message surface for the app: the composer's attachment
//  feedback and the chat window's refusals, failures and turn outcomes.
//
//  A notice is deliberately not a layout child of anything. The composer's
//  height is what sizes the transcript above it and the chat column's height is
//  the window, so a message that could resize either would move the very thing
//  it is reporting on. Both call sites therefore draw these as overlays, and the
//  rules that a layout cannot express live here: which kinds clear themselves and
//  when a repeated message is allowed to re-run its fade.
//

import SwiftUI

/// What a surface is momentarily saying, and whether it clears itself.
nonisolated struct StatusNotice: Identifiable, Equatable {
    /// Which surface raised the notice. Both surfaces mint their serials from
    /// zero and the floating layer renders them in ONE `ForEach`, so without
    /// this the first notice from each is identity 1: SwiftUI would drop one
    /// pill or animate it onto the other's slot.
    enum Source: Hashable {
        case window
        case composer
    }

    /// A serial plus the surface that minted it. `stacked` keeps both sides when
    /// their texts differ, so uniqueness has to hold across the pair.
    struct Identity: Hashable {
        let source: Source
        let serial: UInt64
    }

    enum Kind: Equatable {
        case info
        case success
        case warning
        /// Work that is still running: a timer would clear the message while the
        /// thing it describes is still happening.
        case progress

        var autoDismisses: Bool { self != .progress }
    }

    let id: Identity
    let kind: Kind
    let text: String
}

nonisolated enum StatusNoticePolicy {
    /// Six seconds: long enough to read a two-line refusal while the pointer is
    /// still where the action landed, short enough not to linger over the chat.
    static let autoDismissNanoseconds: UInt64 = 6_000_000_000
    /// The composer's copy while an attachment decodes.
    static let preparingText = "Preparing image…"

    /// The two writers that describe work still running rather than an event that
    /// happened: compaction folds a long history in several passes and the
    /// on-device model spools up before its first token. Their copy lives here so
    /// it can be pinned beside the rule it obeys — `.progress` is the tint and the
    /// pill draws its own wait indicator, so neither may lead with a severity
    /// glyph that would announce an event while the work is still going.
    static func compactionText(messageCount: Int) -> String {
        "🗂 Compacting \(messageCount) messages via Apple Foundation Model…"
    }

    static let appleFoundationModelGeneratingText = "🍎 Apple Foundation Model — generating…"

    /// True when `text` is already on screen on `source`, so a repeated message
    /// restarts its dismissal timer without re-running the fade. The surface is
    /// part of the comparison: the same sentence on the other surface is a
    /// different pill with its own identity, and the layer may show both.
    static func isRepeat(
        text: String,
        kind: StatusNotice.Kind,
        source: StatusNotice.Source,
        current: StatusNotice?
    ) -> Bool {
        guard let current else { return false }
        return current.id.source == source && current.text == text && current.kind == kind
    }

    /// The severity each leading glyph states. The call sites and this table are
    /// two owners of the same decision, so the mapping lives in one array: a
    /// message's tint and the glyph in front of it cannot come from different
    /// places, and `statesContradictorySeverity` catches a call site that passes a
    /// kind beside a glyph that says otherwise.
    private static let severityByGlyph: [(glyph: String, kind: StatusNotice.Kind)] = [
        ("✅", .success),
        ("✨", .success),
        // A stop the user asked for is an outcome, not a fault: it is neutral,
        // while a guard or a failure is the thing worth an orange pill.
        ("⏹", .info),
        ("⚠️", .warning),
        ("❌", .warning),
        ("🛡️", .warning)
    ]

    /// Classifies a message authored with a leading glyph. The writers of these
    /// messages already marked severity in the first character, so the tint is
    /// derived from it rather than from a second table that could disagree.
    ///
    /// Nothing here maps to `.progress`: a glyph announces an event, and an event
    /// has happened, so it clears itself like any other outcome. `.progress` is
    /// for a call site that knows it is waiting on unfinished work.
    static func kind(for text: String) -> StatusNotice.Kind {
        for entry in severityByGlyph where text.hasPrefix(entry.glyph) {
            return entry.kind
        }
        return .info
    }

    /// True when the message leads with a glyph that states one severity while the
    /// call site passed another. Unglyphed messages are not a disagreement: a
    /// writer that names no severity in the text is free to pass one, and that is
    /// the only way to tint copy that has no glyph to read.
    static func statesContradictorySeverity(text: String, kind: StatusNotice.Kind) -> Bool {
        guard severityByGlyph.contains(where: { text.hasPrefix($0.glyph) }) else { return false }
        return self.kind(for: text) != kind
    }

    /// Text that narrates a turn's own progress and nothing else, so it is the
    /// turn's own transcript row that says it and no window-level pill is raised
    /// for it.
    ///
    /// These notices were written when a turn's progress had nowhere to live: a
    /// tool call wrote nothing visible until it finished, so the floating pill was
    /// the only evidence the agent was working. That is no longer true. A step's
    /// row carries the composing pill, the streaming reasoning trace, the working
    /// indicator while a call streams or executes, the tool-call timeline, and the
    /// live pace footer; the turn's end is the row's own final figures. Meanwhile
    /// the pill is a SINGLE window-scoped surface, so with two turns live it said
    /// one chat's business over whichever chat was on screen — the pill was
    /// showing what the conversation in front of the reader was not doing.
    ///
    /// Kept: everything that states a fact the row cannot. Refusals, failures and
    /// guards name a decision or a fault and often land where no row exists; the
    /// waiting, load, compaction, approval and subagent-notice lines describe work
    /// in a DIFFERENT surface from the one the reader is watching. The test for
    /// this table is "would the conversation on screen already show it?" — if yes,
    /// the pill is a duplicate at best and a lie at worst.
    ///
    /// Matched by a phrase that is stable across the counts interpolated into
    /// these messages, because the numbers change in every sentence.
    ///
    /// A phrase is matched at the START of the line (after the leading severity
    /// glyph), not anywhere inside it. Substring matching was the looser rule and
    /// it fails silently in the direction that matters: `"Executing "` suppressed
    /// any sentence that merely mentioned executing, so a future
    /// `"⚠️ Shell command failed while Executing 2 tool call(s)"` — a FAULT, the
    /// one class this table exists to keep — would have vanished with no test
    /// failing. A turn's own progress line always leads with its phase; a line
    /// that names the phase mid-sentence is talking about something else.
    private static let leadingNarrationPhrases: [String] = [
        // Launch and stream start. `🧠 Reasoning...` and the cloud/AFM opens all
        // name a phase the row is already showing, and the long-lived AFM and
        // cloud opens are explicitly RETRACTED by their turn when the first
        // content lands (`clearStatus(ifIdentity:)`).
        "Initializing Autoregressive Generation",
        "Reasoning...",
        // Prefill and priming: the row's own `prefillStatus` is the copy the
        // reader is looking at, and it is the one that ends when the text does.
        "Priming resident weights into RAM",
        // Tool execution. Every one of these describes a call whose card is in
        // the transcript already.
        "Executing ",
        "Continuing agent multi-turn action",
        "Tool execution stopped by user",
        "Stopping a background subagent so this turn can run",
        "Subagent report ready",
        "Tool loop guard hit — ending the agent run",
        "Task complete — ",
        // Turn outcome: the row's footer is the durable, measured copy, and it
        // belongs to the conversation rather than to the window.
        "Generated ",
    ]

    /// The two cloud phase lines, which name the PROVIDER before the phase
    /// (`"☁️ Synthetic — generating…"`), so the phrase is not at the start. They
    /// are the only entries that may match mid-sentence, and they are kept apart
    /// from the leading table so that exception stays visible rather than being
    /// a reason to loosen every other entry.
    private static let embeddedNarrationPhrases: [String] = [
        "— generating…",
        "— contacting the model…",
    ]

    /// The line's body — everything after a leading severity glyph and its space
    /// — or nil when the line leads with a word instead of a glyph.
    ///
    /// `"⚙️ Executing 2 tool call(s)..."` becomes `"Executing 2 …"`, so a phrase
    /// can be anchored to the first WORD of the line rather than to the first
    /// byte. Every producer in `leadingNarrationPhrases` leads with a glyph, and
    /// requiring one is the point: a line that does not is not a turn's progress
    /// line, and returning nil keeps it VISIBLE.
    private static func narrationBody(_ text: String) -> String? {
        guard let first = text.unicodeScalars.first,
              !CharacterSet.alphanumerics.contains(first),
              let space = text.firstIndex(of: " ") else { return nil }
        return String(text[text.index(after: space)...])
    }

    /// The fault glyphs. A line that leads with one of these is a FAULT, and a
    /// fault keeps its pill whatever words follow — see `isTurnNarration`.
    private static let faultGlyphs = ["⚠️", "❌", "🛡️"]

    /// The one fault-glyph line that IS narration: the run-end guard notice,
    /// which restates the row's own footer rather than reporting a new fault.
    /// Listed whole, because it is an exception to a rule about glyphs and an
    /// exception is only safe when it names exactly what it covers.
    private static let faultGlyphNarration = "🛡️ Tool loop guard hit — ending the agent run."

    /// True when `text` only narrates a turn's progress, which its own transcript
    /// row already shows. See `leadingNarrationPhrases`.
    ///
    /// Two rules, and the glyph one is the load-bearing half:
    ///
    /// 1. **A line leading with a fault glyph is never narration**, whatever it
    ///    says. Anchoring the phrases was not enough on its own: `"Generated "`
    ///    and `"Executing "` are ordinary verbs, so `"❌ Generated no tokens"`
    ///    still matched the footer's phrase and would have been swallowed — a
    ///    fault disappearing silently, which is the one failure this table must
    ///    not have. Severity is already stated in the first character, so it is
    ///    what decides.
    /// 2. **Otherwise the phrase must lead the line** (after the glyph), not sit
    ///    anywhere inside it. `"Executing "` mid-sentence is a sentence ABOUT
    ///    executing, not a progress line.
    ///
    /// A phrase table alone is fragile: every new producer has to be taught to
    /// it, and one that is missed floats over an unrelated chat. Callers that
    /// already KNOW a line is the turn's own footer should say so explicitly
    /// with `showStatus(..., narration: true)` rather than relying on the
    /// matching here — see `outcome(...)`.
    static func isTurnNarration(_ text: String) -> Bool {
        guard let body = narrationBody(text) else { return false }
        if faultGlyphs.contains(where: { text.hasPrefix($0) }) {
            return text == faultGlyphNarration
        }
        if leadingNarrationPhrases.contains(where: { body.hasPrefix($0) }) { return true }
        return embeddedNarrationPhrases.contains { body.contains($0) }
    }

    /// What a window notice becomes when a writer raises it.
    ///
    /// The identity decision lives here rather than inside `ContentView` for one
    /// reason: it is the part with a rule in it, and a rule buried in a private
    /// SwiftUI method can only be tested by reading it. `showStatus` mints the
    /// serial and applies the result.
    ///
    /// A suppressed notice still reports an identity, and it must be one NO
    /// rendered notice can hold: the callers that hold an identity so they can
    /// retract their own pill (`clearStatus(ifIdentity:)`) are handed this one
    /// and their retraction is correctly a no-op. The caller advances the serial
    /// for that case, which is why `isSuppressed` hands back the SAME serial it
    /// was given rather than inventing another.
    enum Outcome: Equatable {
        /// No pill is drawn. The identity is fresh and matches nothing on
        /// screen, so retracting it cannot clear somebody else's notice.
        case suppressed(StatusNotice.Identity)
        /// A pill is drawn. `isRepeat` says the same sentence is already up, in
        /// which case it keeps the standing identity so the fade does not re-run.
        case rendered(StatusNotice.Identity, isRepeat: Bool)

        var identity: StatusNotice.Identity {
            switch self {
            case .suppressed(let id): return id
            case .rendered(let id, _): return id
            }
        }

        var isSuppressed: Bool {
            if case .suppressed = self { return true }
            return false
        }
    }

    /// Decides what one `showStatus` call does. `nextSerial` is the serial the
    /// caller would mint for a new notice; for a suppressed one it is consumed
    /// so no two suppressed notices share an identity either.
    static func outcome(
        text: String,
        kind: StatusNotice.Kind,
        narration: Bool,
        source: StatusNotice.Source,
        current: StatusNotice?,
        nextSerial: UInt64
    ) -> Outcome {
        if narration || isTurnNarration(text) {
            return .suppressed(StatusNotice.Identity(source: source, serial: nextSerial))
        }
        if isRepeat(text: text, kind: kind, source: source, current: current),
           let current {
            return .rendered(current.id, isRepeat: true)
        }
        return .rendered(StatusNotice.Identity(source: source, serial: nextSerial), isRepeat: false)
    }

    /// The notices one floating layer shows, furthest from the composer first.
    /// The window and the composer can hold the same sentence at once (a model
    /// switch retracts a refusal and then reports the staged images it stranded),
    /// and a fact repeated on two pills reads as two problems, so the composer's
    /// copy is the one kept.
    static func stacked(window: StatusNotice?, composer: StatusNotice?) -> [StatusNotice] {
        var notices: [StatusNotice] = []
        if let window, window.text != composer?.text { notices.append(window) }
        if let composer { notices.append(composer) }
        return notices
    }
}

/// A notice as a floating pill. Nothing in the layout reads its height, and it
/// never takes a click: whatever is under it stays live.
struct StatusNoticeBubble: View {
    let notice: StatusNotice
    let zoomScale: CGFloat

    private var tint: Color {
        switch notice.kind {
        case .warning: return .orange
        case .success: return .green
        case .info: return .secondary
        case .progress: return .purple
        }
    }

    private var glyph: String {
        switch notice.kind {
        case .warning: return "exclamationmark.triangle.fill"
        case .success: return "checkmark.circle.fill"
        case .info, .progress: return "info.circle.fill"
        }
    }

    /// The pill's body size: 11 pt, the size macOS reads body copy at, with a
    /// floor so a 0.6x zoom does not shrink feedback below what is legible. The
    /// zoom still governs it up to 2.5x.
    private static func typeSize(_ zoomScale: CGFloat) -> CGFloat {
        max(10, 11 * zoomScale)
    }

    var body: some View {
        HStack(spacing: 6) {
            if notice.kind == .progress {
                ProgressView()
                    .controlSize(.small)
                    // Sized to the text beside it rather than to a fixed scale, so
                    // the wait indicator tracks the pill through a zoom change.
                    .scaleEffect(max(0.6, 0.7 * zoomScale))
            } else {
                Image(systemName: glyph)
                    .font(.system(size: Self.typeSize(zoomScale), weight: .semibold))
                    .foregroundColor(tint)
            }
            Text(notice.text)
                .font(.system(size: Self.typeSize(zoomScale), weight: .medium))
                .foregroundColor(notice.kind == .warning || notice.kind == .success ? tint : .primary)
                .lineLimit(3)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(Color(NSColor.controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 9))
        .overlay(
            RoundedRectangle(cornerRadius: 9)
                .stroke(tint.opacity(0.45), lineWidth: 1)
        )
        .shadow(color: Color.black.opacity(0.12), radius: 8, x: 0, y: 3)
        .accessibilityElement(children: .combine)
        .accessibilityLabel(notice.text)
    }
}
