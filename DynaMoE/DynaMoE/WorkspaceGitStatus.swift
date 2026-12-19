//
//  WorkspaceGitStatus.swift
//  DynaMoE
//
//  The checked-out branch (and the open pull request on it, when there is one)
//  for a conversation's working directory. The window toolbar's principal slot
//  draws it (where the DynaMoE logo used to sit) so the operator can see which
//  checkout the agent's tools will touch before a turn runs.
//
//  Nothing here is persisted: the value is a property of the directory on disk,
//  not of the conversation, and it is re-derived whenever the directory could
//  have moved under us (session switch, folder change, app activation, turn
//  end, and a slow tick while the view is on screen).
//

import Foundation
import Combine

// MARK: - Values

/// An open pull request on the checked-out branch.
nonisolated struct WorkspacePullRequest: Equatable, Sendable {
    var number: Int
    /// The PR's page, when `gh` reported a usable URL. The chip is a link only
    /// when this is present.
    var url: URL?
}

/// What the toolbar needs to know about a repository checkout.
nonisolated struct WorkspaceGitStatus: Equatable, Sendable {
    /// The branch name, or the short commit SHA when HEAD is detached.
    var branch: String
    var isDetached: Bool
    var pullRequest: WorkspacePullRequest?
}

/// The probe's answer for one directory. `.notARepository` is a real answer
/// (the directory is not inside a git work tree, or no longer exists), not a
/// failure: the toolbar draws nothing for it.
nonisolated enum WorkspaceGitState: Equatable, Sendable {
    case notARepository
    case repository(WorkspaceGitStatus)
}

/// What asking `gh` about the branch produced.
nonisolated enum PullRequestProbeResult: Equatable, Sendable {
    case found(WorkspacePullRequest)
    case none
    /// `gh` is missing, unauthenticated, the remote is not GitHub, or the call
    /// failed. The store keeps the last known value rather than flickering the
    /// chip off on a transient error.
    case failed
}

// MARK: - Pure parsing

/// The branch text the toolbar shows: the full name up to 80 characters.
/// Longer names are middle-truncated, matching the chip's `.middle` mode, so
/// the head (the ticket number) and the tail (the slug) both survive.
nonisolated enum WorkspaceBranchLabel {
    static let maxCharacters = 80

    static func display(_ branch: String, maxCharacters: Int = maxCharacters) -> String {
        guard branch.count > maxCharacters, maxCharacters > 1 else { return branch }
        let keep = maxCharacters - 1          // one character goes to the ellipsis
        let head = keep / 2
        let tail = keep - head
        return String(branch.prefix(head)) + "…" + String(branch.suffix(tail))
    }
}

nonisolated enum SymbolicRefOutcome: Equatable, Sendable {
    case branch(String)
    case detached
    case notARepository
}

/// The parsing half of the probe, split out so it can be tested without
/// spawning a process.
nonisolated enum WorkspaceGitProbe {
    /// `git symbolic-ref --quiet --short HEAD` answers three things with its
    /// exit code: 0 with the branch name on stdout, 1 when HEAD is detached
    /// (`--quiet` turns the "not a symbolic ref" complaint into a silent
    /// failure), and 128 when the directory is not in a work tree at all.
    /// Anything else (124 timeout, 130 cancelled) is treated as "no repository"
    /// — the toolbar shows nothing rather than guessing.
    static func interpretSymbolicRef(exitCode: Int32, stdout: String) -> SymbolicRefOutcome {
        let trimmed = stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        switch exitCode {
        case 0:
            return trimmed.isEmpty ? .notARepository : .branch(trimmed)
        case 1:
            return .detached
        default:
            return .notARepository
        }
    }

    /// `gh pr list --json number,url --limit 1` prints a JSON array. The first
    /// row is the open PR; an empty array (or anything unparseable) is "no PR".
    static func parsePullRequestList(_ json: String) -> WorkspacePullRequest? {
        guard let data = json.data(using: .utf8),
              let rows = try? JSONDecoder().decode([PullRequestListRow].self, from: data),
              let first = rows.first else { return nil }
        return WorkspacePullRequest(
            number: first.number,
            url: first.url.flatMap { URL(string: $0) }
        )
    }
}

/// One row of `gh pr list --json number,url`.
nonisolated private struct PullRequestListRow: Decodable {
    let number: Int
    let url: String?
}

// MARK: - Process probe

/// Runs the two child processes the toolbar needs. `@MainActor` because
/// `AgentHarness.runProcess` is (the harness class takes the default actor);
/// the child itself runs on a background queue inside `runProcess`, so the main
/// actor is only parked across the `await`.
@MainActor
enum WorkspaceGitProbeRunner {
    private static let gitURL = URL(fileURLWithPath: "/usr/bin/git")
    private static let envURL = URL(fileURLWithPath: "/usr/bin/env")

    /// `git symbolic-ref --quiet --short HEAD`, plus `rev-parse --short HEAD`
    /// when HEAD is detached. One call answers branch / detached / not-a-repo.
    static func probe(directory: String) async -> WorkspaceGitState {
        let url = URL(fileURLWithPath: directory, isDirectory: true)
        guard let ref = try? await AgentHarness.runProcess(
            executableURL: gitURL,
            arguments: ["symbolic-ref", "--quiet", "--short", "HEAD"],
            currentDirectory: url,
            timeoutSeconds: 5,
            environment: GitController.gitEnvironment()
        ) else {
            // A missing directory throws at launch; a timeout comes back as
            // exit 124. Both read as "no repository".
            return .notARepository
        }
        switch WorkspaceGitProbe.interpretSymbolicRef(exitCode: ref.exitCode, stdout: ref.stdout) {
        case .branch(let name):
            return .repository(WorkspaceGitStatus(branch: name, isDetached: false, pullRequest: nil))
        case .detached:
            guard let shaResult = try? await AgentHarness.runProcess(
                executableURL: gitURL,
                arguments: ["rev-parse", "--short", "HEAD"],
                currentDirectory: url,
                timeoutSeconds: 5,
                environment: GitController.gitEnvironment()
            ), shaResult.exitCode == 0 else {
                return .notARepository
            }
            let sha = shaResult.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !sha.isEmpty else { return .notARepository }
            return .repository(WorkspaceGitStatus(branch: sha, isDetached: true, pullRequest: nil))
        case .notARepository:
            return .notARepository
        }
    }

    /// `gh pr list --head=<branch> --state open --json number,url --limit 1`.
    ///
    /// `gh` is optional: a machine without it, without an authenticated
    /// session, or on a non-GitHub remote gets `.failed`, which the store
    /// treats as "keep what you had". Credentials stay stripped by
    /// `toolEnvironment()`; `gh` reads its own stored auth from
    /// `~/.config/gh/hosts.yml` via HOME, which is preserved.
    static func probePullRequest(directory: String, branch: String) async -> PullRequestProbeResult {
        let url = URL(fileURLWithPath: directory, isDirectory: true)
        var environment = ControlledProcessRunner.toolEnvironment()
        environment["GH_PROMPT_DISABLED"] = "1"
        environment["GH_NO_UPDATE_NOTIFIER"] = "1"
        environment["NO_COLOR"] = "1"
        guard let result = try? await AgentHarness.runProcess(
            executableURL: envURL,
            arguments: [
                "gh", "pr", "list",
                "--head=\(branch)",
                "--state", "open",
                "--json", "number,url",
                "--limit", "1"
            ],
            currentDirectory: url,
            timeoutSeconds: 10,
            environment: environment
        ), result.exitCode == 0 else {
            return .failed
        }
        if let pr = WorkspaceGitProbe.parsePullRequestList(result.stdout) {
            return .found(pr)
        }
        return .none
    }
}

// MARK: - Store

/// The toolbar's read model for git context, keyed by the resolved working
/// directory (a property of the directory, not the conversation: two sessions
/// in one repo share an entry).
///
/// Mirrors `SessionActivityRegistry`'s write discipline: every publish is
/// compare-before-write, so the 15 s tick and repeated `refresh` calls never
/// churn the toolbar when nothing moved.
@MainActor
final class WorkspaceGitStatusStore: ObservableObject {
    static let shared = WorkspaceGitStatusStore()

    typealias Probe = @MainActor (String) async -> WorkspaceGitState
    typealias PullRequestProbe = @MainActor (String, String) async -> PullRequestProbeResult

    /// How long a PR probe is trusted before the next tick re-asks `gh`.
    /// Branch probes are a single `git symbolic-ref` and run on every tick;
    /// `gh` is slower and talks to the network, so it is asked at most once a
    /// minute unless something forces it (activation, turn end, branch change).
    static let pullRequestRefreshInterval: TimeInterval = 60

    @Published private(set) var states: [String: WorkspaceGitState] = [:]

    private let probe: Probe
    private let pullRequestProbe: PullRequestProbe
    private let now: () -> Date
    private var inFlight: Set<String> = []
    private var lastProbedBranch: [String: String] = [:]
    private var lastPullRequestProbe: [String: Date] = [:]
    private var pullRequestCache: [String: WorkspacePullRequest] = [:]

    init(
        probe: @escaping Probe = { await WorkspaceGitProbeRunner.probe(directory: $0) },
        pullRequestProbe: @escaping PullRequestProbe = { await WorkspaceGitProbeRunner.probePullRequest(directory: $0, branch: $1) },
        now: @escaping () -> Date = { Date() }
    ) {
        self.probe = probe
        self.pullRequestProbe = pullRequestProbe
        self.now = now
    }

    /// What the toolbar draws: nil for an unknown directory and for one that is
    /// not a repository (both mean "no git information").
    func status(forDirectory path: String) -> WorkspaceGitStatus? {
        guard case .repository(let status)? = states[path] else { return nil }
        return status
    }

    /// Re-derives the branch (and, when due, the open PR) for one directory.
    ///
    /// `forcePullRequest` skips the PR throttle — used on activation, turn end
    /// and a branch change, where the operator is about to look at the toolbar
    /// and a minute-old answer is not good enough.
    func refresh(directory path: String, forcePullRequest: Bool = false) async {
        guard !path.isEmpty, !inFlight.contains(path) else { return }
        inFlight.insert(path)
        defer { inFlight.remove(path) }

        switch await probe(path) {
        case .notARepository:
            lastProbedBranch.removeValue(forKey: path)
            lastPullRequestProbe.removeValue(forKey: path)
            pullRequestCache.removeValue(forKey: path)
            publish(.notARepository, for: path)

        case .repository(var git):
            let branchChanged = lastProbedBranch[path] != git.branch
            if branchChanged {
                // Never show the previous branch's PR number against the new
                // branch: clear it and publish before the PR probe runs.
                pullRequestCache.removeValue(forKey: path)
                lastPullRequestProbe.removeValue(forKey: path)
            }
            git.pullRequest = pullRequestCache[path]
            lastProbedBranch[path] = git.branch
            publish(.repository(git), for: path)

            // A detached HEAD has no branch for `gh pr list --head` to match.
            guard !git.isDetached else { return }

            let isDue: Bool
            if forcePullRequest || branchChanged {
                isDue = true
            } else if let lastProbe = lastPullRequestProbe[path] {
                isDue = now().timeIntervalSince(lastProbe) >= Self.pullRequestRefreshInterval
            } else {
                isDue = true
            }
            guard isDue else { return }

            let result = await pullRequestProbe(path, git.branch)
            // The branch can move while `gh` runs; a result for the old branch
            // must not land on the new one.
            guard lastProbedBranch[path] == git.branch else { return }
            lastPullRequestProbe[path] = now()
            switch result {
            case .found(let pr):
                pullRequestCache[path] = pr
                git.pullRequest = pr
                publish(.repository(git), for: path)
            case .none:
                pullRequestCache.removeValue(forKey: path)
                git.pullRequest = nil
                publish(.repository(git), for: path)
            case .failed:
                // Keep the last known value; a transient `gh` failure must not
                // flicker the chip off.
                break
            }
        }
    }

    private func publish(_ state: WorkspaceGitState, for path: String) {
        guard states[path] != state else { return }
        states[path] = state
    }
}
