//
//  WorkspaceGitChips.swift
//  DynaMoE
//
//  The window toolbar's git context: the checked-out branch, and the open pull
//  request on it when there is one. Drawn only when the session's working
//  directory is inside a git repository; `ContentView` passes nothing
//  otherwise, so a non-repo session's toolbar is unchanged.
//

import SwiftUI
import AppKit

/// The toolbar's git context as a view: observes the store itself so
/// `ContentView` does not have to. `ContentView` is a 10,000-line body that
/// re-evaluates on every streaming token; observing the store there would
/// invalidate all of it on every branch change. The observation lives here,
/// where the only thing that redraws is the chip row.
struct WorkspaceGitToolbarItem: View {
    let directory: String
    let zoomScale: CGFloat
    @ObservedObject private var store = WorkspaceGitStatusStore.shared

    var body: some View {
        if let status = store.status(forDirectory: directory) {
            WorkspaceGitChips(status: status, zoomScale: zoomScale)
        }
    }
}

/// Branch chip + optional PR chip, sized for the toolbar's leading
/// (`.navigation`) slot. Same 8 pt corner and 6% secondary fill as the
/// ghost-button idiom, not the 12% status tint of a status chip: this is
/// context, not state.
///
/// The two chips sit inside a glass capsule with an equal 6 pt inset on every
/// side. `ContentView` hides the system toolbar capsule
/// (`.sharedBackgroundVisibility(.hidden)`) because it hugs the content
/// horizontally while padding it vertically, leaving the chips nearly
/// touching the pill's left and right edges. Drawing the capsule here keeps
/// all four insets equal regardless of OS or zoom.
///
/// The branch name shows in full up to the zoom-adjusted character budget
/// (`WorkspaceBranchLabel.characterBudget`) and is middle-truncated beyond
/// that, so the chip's rendered width stays bounded at every zoom level; the
/// tooltip carries the full name. The PR chip stays to its right.
struct WorkspaceGitChips: View {
    let status: WorkspaceGitStatus
    let zoomScale: CGFloat

    var body: some View {
        HStack(spacing: 6) {
            branchChip
            if let pr = status.pullRequest {
                PullRequestChip(pullRequest: pr, zoomScale: zoomScale)
            }
        }
        .fixedSize(horizontal: true, vertical: false)
        .padding(6)
        .glassEffect(.regular, in: Capsule())
    }

    private var branchChip: some View {
        HStack(spacing: 4) {
            Image(systemName: "arrow.triangle.branch")
                .font(.system(size: max(8, 10 * zoomScale), weight: .semibold))
                .foregroundColor(.secondary)
            Text(WorkspaceBranchLabel.display(
                status.branch,
                maxCharacters: WorkspaceBranchLabel.characterBudget(zoomScale: zoomScale)
            ))
                .font(.system(size: max(9, 11 * zoomScale), weight: .medium, design: .monospaced))
                .foregroundColor(.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .background(Color.secondary.opacity(0.06))
        .cornerRadius(8)
        .help(branchHelp)
        .accessibilityElement(children: .combine)
        .accessibilityLabel(status.isDetached
                            ? "Detached HEAD at \(status.branch)"
                            : "Branch \(status.branch)")
    }

    private var branchHelp: String {
        if status.isDetached {
            return "Detached HEAD at \(status.branch) — no branch checked out"
        }
        return "Checked out branch: \(status.branch)"
    }
}

/// The open pull request on the branch. A link when `gh` reported a URL;
/// otherwise a plain chip (the number is still worth showing).
private struct PullRequestChip: View {
    let pullRequest: WorkspacePullRequest
    let zoomScale: CGFloat
    @State private var isHovered = false

    var body: some View {
        Button(action: open) {
            HStack(spacing: 4) {
                Image(systemName: "arrow.triangle.pull")
                    .font(.system(size: max(8, 10 * zoomScale), weight: .semibold))
                    .foregroundColor(.secondary)
                Text("#\(pullRequest.number)")
                    .font(.system(size: max(9, 11 * zoomScale), weight: .semibold, design: .monospaced))
                    .foregroundColor(.primary)
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background(isHovered && pullRequest.url != nil
                        ? Color.primary.opacity(0.06)
                        : Color.secondary.opacity(0.06))
            .cornerRadius(8)
        }
        .buttonStyle(.plain)
        .disabled(pullRequest.url == nil)
        .onHover { hovering in
            isHovered = hovering
        }
        .help(pullRequest.url == nil
              ? "Open pull request #\(pullRequest.number)"
              : "Open pull request #\(pullRequest.number) on GitHub")
        .accessibilityLabel("Open pull request #\(pullRequest.number)")
    }

    private func open() {
        guard let url = pullRequest.url else { return }
        NSWorkspace.shared.open(url)
    }
}
