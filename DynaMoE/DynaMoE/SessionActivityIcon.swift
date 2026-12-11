//
//  SessionActivityIcon.swift
//  DynaMoE
//
//  The glyph that sits at the head of a sidebar row.
//
//  A row historically drew one static `bubble.left` tinted by selection. This
//  draws the same bubble when nothing is happening, and a LIVE mark when the
//  conversation is working — which backend it is on, and whether it is working
//  or waiting. The vocabulary is the app's existing one, not a new one:
//
//  - Signal violet and the violet -> indigo gradient are the product's identity
//    and live-activity marks (DESIGN.md, "The Signal-Not-Decoration Rule"), so
//    the LOCAL weights turn — the one that owns the single generation slot and
//    is genuinely the app itself working — wears them, plus a hairline ring.
//  - Indigo is the status vocabulary's "running" (DESIGN.md, "The Status
//    Vocabulary Rule"), so a cloud turn wears it flat. It is deliberately the
//    quieter mark: several cloud turns can run at once, while only one local
//    turn can, and the pane must not read as a stampede.
//  - Orange is "attention", so a turn that is only QUEUED wears it — and it
//    does NOT pulse, because a pulse would claim progress that is not
//    happening.
//
//  Motion is the transcript's existing 0.85 s pace pulse (`DESIGN.md` reserves
//  0.85 s for exactly this), reused rather than reinvented, and shared as one
//  constant so rows breathe in phase instead of shimmering against each other.
//  Reduce Motion turns every repeating animation into a static glyph; colour
//  still carries the state.
//

import SwiftUI

enum SessionActivityIconMetrics {
    /// The working pulse's cadence. Matches `StreamingPaceIndicatorView` and
    /// `AgentWorkingIndicatorView`, which is the only repeating animation the
    /// design system sanctions.
    static let pulseDuration: Double = 0.85
}

/// The leading glyph of one sidebar row.
///
/// `activity` is nil for a conversation with nothing running, in which case
/// this is the historical `bubble.left` and nothing animates.
struct SessionActivityIcon: View {
    let activity: SessionActivity?
    let isSelected: Bool
    var zoomScale: CGFloat = 1.0

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var isPulsing: Bool = false

    /// The glyph's point size, floored so the app's 60 % zoom never clips it —
    /// the same `max(floor, base * zoomScale)` rule the row's own type uses.
    private var glyphSize: CGFloat {
        max(9.5, 12 * zoomScale)
    }

    /// The ring around the local mark, drawn just outside the glyph.
    private var ringSize: CGFloat {
        max(13, 17 * zoomScale)
    }

    /// What the row says on hover. `nil` for an idle row, which keeps the
    /// bubble's own (absent) tooltip exactly as it was.
    private var helpText: String? {
        activity?.tooltip
    }

    var body: some View {
        Group {
            if let activity {
                liveMark(activity)
            } else {
                idleMark
            }
        }
        .frame(width: glyphSize, height: glyphSize)
        .onAppear { updatePulse(hasActivity: activity != nil) }
        .onDisappear { isPulsing = false }
        .onChange(of: activity) { _, newValue in
            updatePulse(hasActivity: newValue != nil)
        }
        .onChange(of: reduceMotion) { _, _ in
            updatePulse(hasActivity: activity != nil)
        }
        .help(helpText ?? "")
        .accessibilityLabel(accessibilityText)
    }

    // MARK: - States

    private var idleMark: some View {
        Image(systemName: "bubble.left")
            .font(.system(size: glyphSize))
            .foregroundColor(isSelected ? .purple : .secondary)
    }

    @ViewBuilder
    private func liveMark(_ activity: SessionActivity) -> some View {
        // One scale and one opacity drive every working state, so a row that
        // moves from `preparing` to `streaming` keeps breathing on the same
        // beat instead of restarting its animation.
        let working = activity.phase.isWorking
        let amplitude = pulseAmplitude(for: activity)
        let scale = working ? (isPulsing ? 1.0 + amplitude * 0.5 : 1.0 - amplitude * 0.5) : 1.0
        let opacity = working ? (isPulsing ? 1.0 : 1.0 - amplitude) : 1.0

        ZStack {
            // The local turn's ring. A hairline at the design system's 18 %
            // violet tier, sized outside the glyph so it reads as a badge
            // rather than as part of the symbol.
            if activity.kind.isLocalWeights {
                Circle()
                    .stroke(Color.purple.opacity(0.18), lineWidth: 1)
                    .frame(width: ringSize, height: ringSize)
                    .scaleEffect(scale)
                    .opacity(working ? (isPulsing ? 1.0 : 0.55) : 0.75)
            }

            glyph(for: activity)
                .font(.system(size: glyphSize, weight: .semibold))
                .scaleEffect(scale)
                .opacity(opacity)

            // A tool call is time the model is not spending on the answer, and
            // the transcript already distinguishes it; a corner dot carries the
            // same fact to the pane at 5 pt.
            if activity.kind.isCloud, activity.phase == .runningTool {
                Circle()
                    .fill(Color.indigo)
                    .frame(width: max(3.5, 4.5 * zoomScale), height: max(3.5, 4.5 * zoomScale))
                    .offset(x: glyphSize * 0.52, y: glyphSize * 0.52)
            }
        }
    }

    @ViewBuilder
    private func glyph(for activity: SessionActivity) -> some View {
        switch activity.kind {
        case .localWeights:
            // The app's identity mark at row scale (DESIGN.md, "Assistant
            // avatar"), which is also what makes the local turn legible as
            // "this is the engine" rather than "this is a chat".
            Image(systemName: "circle.hexagongrid.fill")
                .foregroundStyle(
                    LinearGradient(
                        colors: [.purple, .indigo],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                )
        case .appleFoundationModel:
            Image(systemName: "apple.logo")
                .foregroundColor(.secondary)
        case .cloud:
            Image(systemName: activity.phase == .queued ? "clock" : "cloud.fill")
                .foregroundColor(activity.phase == .queued ? .orange.opacity(0.7) : .indigo)
        }
    }

    /// How far a live mark breathes. The local mark moves most (it is the one
    /// turn that is unique in the window); a cloud mark breathes in opacity
    /// only, so a pane with three remote turns running does not look like a
    /// light show.
    private func pulseAmplitude(for activity: SessionActivity) -> Double {
        guard activity.phase.isWorking else { return 0 }
        switch activity.kind {
        case .localWeights: return 0.18
        case .appleFoundationModel: return 0.12
        case .cloud: return 0.12
        }
    }

    /// Starts or stops the repeating animation to match the current state.
    ///
    /// Idempotent, because SwiftUI re-runs `onAppear`/`onChange` in orders that
    /// are not worth reasoning about: re-starting an already-running
    /// `repeatForever` would restart its phase and make a row visibly stutter
    /// whenever an unrelated frame landed.
    private func updatePulse(hasActivity: Bool) {
        let shouldPulse = hasActivity && !reduceMotion
        guard shouldPulse != isPulsing else { return }
        if shouldPulse {
            withAnimation(
                .easeInOut(duration: SessionActivityIconMetrics.pulseDuration)
                    .repeatForever(autoreverses: true)
            ) {
                isPulsing = true
            }
        } else {
            withAnimation(.easeInOut(duration: 0.15)) {
                isPulsing = false
            }
        }
    }

    private var accessibilityText: String {
        guard let activity else { return "Conversation" }
        return activity.tooltip
    }
}
