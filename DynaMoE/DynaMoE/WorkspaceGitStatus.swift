//
//  WorkspaceGitStatus.swift
//  DynaMoE
//
//  The checked-out branch (and the open pull request on it, when there is one)
//  for a conversation's working directory. The window toolbar's leading
//  (`.navigation`) slot draws it so the operator can see which checkout the
//  agent's tools will touch before a turn runs. `.principal` was rejected: it
//  centers its item, and the chips are wanted left-justified.
//
//  Nothing here is persisted: the value is a property of the directory on disk,
//  not of the conversation, and it is re-derived whenever the directory could
//  have moved under us (session switch, folder change, app activation, turn
//  end, and a slow tick while the view is on screen).
//

import Foundation
import Combine

// MARK: - Settings

/// UserDefaults keys the toolbar's git context reads.
nonisolated enum WorkspaceGitSettings {
    /// `@AppStorage` key for the `gh` pull-request lookup opt-out. Absent means
    /// on: the PR chip is the point of the feature, and the toggle exists so an
    /// operator who does not want `gh` talking to GitHub with its stored
    /// credentials can turn it off.
    static let pullRequestLookupKey = "dynamoe_git_pull_request_lookup"
}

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
    /// `gh` timed out (124): the network may be hanging, so the answer is not
    /// evidence about the remote. The store keeps the cache and does not stamp
    /// the throttle on the first timeout. After
    /// `WorkspaceGitStatusStore.noAnswerBackoffThreshold` consecutive timeouts
    /// it backs off, because a hanging network times out every attempt and
    /// would otherwise spawn a doomed `gh` on every 15 s tick.
    case noAnswer
    /// The child was cancelled (130) or the task was cancelled before it
    /// spawned. A session switch cancels the probe mid-flight, so this is not
    /// evidence of a hanging network: the store keeps the cache, does not
    /// stamp the throttle, and leaves the consecutive-timeout streak alone.
    case cancelled
}

// MARK: - Pure parsing

/// The branch text the toolbar shows: the full name up to 80 characters.
/// Longer names are middle-truncated, matching the chip's `.middle` mode, so
/// the head (the ticket number) and the tail (the slug) both survive.
nonisolated enum WorkspaceBranchLabel {
    /// The most characters the chip shows at 100% zoom.
    static let maxCharacters = 80

    /// The character budget at a given zoom. The chip's font is monospaced and
    /// scales with zoom, so the same 80 characters draw ~544 pt at 1.0 and
    /// ~1360 pt at 2.5 — wide enough to push the toolbar into overflow. The
    /// budget shrinks in inverse proportion to the font size, which holds the
    /// chip's rendered width at the 80-character width at every zoom; the
    /// tooltip still carries the full name.
    static func characterBudget(zoomScale: CGFloat) -> Int {
        let fontSize = max(9, 11 * zoomScale)
        let scaled = (Double(maxCharacters) * 11.0 / Double(fontSize)).rounded(.down)
        return max(8, min(maxCharacters, Int(scaled)))
    }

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
    /// The probe never got an answer about the directory: the child timed out
    /// (124) or the task was cancelled (130). That is not evidence about the
    /// checkout — the session-switch path cancels a probe mid-flight, and two
    /// sessions can share a directory — so the store keeps what it had rather
    /// than publishing "not a repository".
    case noAnswer
}

/// The parsing half of the probe, split out so it can be tested without
/// spawning a process.
nonisolated enum WorkspaceGitProbe {
    /// `git symbolic-ref --quiet --short HEAD` answers three things with its
    /// exit code: 0 with the branch name on stdout, 1 when HEAD is detached
    /// (`--quiet` turns the "not a symbolic ref" complaint into a silent
    /// failure), and 128 when the directory is not in a work tree at all,
    /// including a `safe.directory` dubious-ownership refusal, which also
    /// returns 128 and therefore degrades to "not a repository" (nothing
    /// rendered rather than branch-only). 124 (timeout) and 130 (cancelled)
    /// are "no answer": the probe learned nothing about the directory, so the
    /// caller must not overwrite what it already knew.
    static func interpretSymbolicRef(exitCode: Int32, stdout: String) -> SymbolicRefOutcome {
        let trimmed = stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        switch exitCode {
        case 0:
            return trimmed.isEmpty ? .notARepository : .branch(trimmed)
        case 1:
            return .detached
        case 124, 130:
            return .noAnswer
        default:
            return .notARepository
        }
    }

    /// `gh pr list --json number,url,updatedAt --limit 10` prints a JSON
    /// array. Several open PRs can share a head branch (stacked or reopened
    /// ones), and `gh`'s ordering is not part of its contract, so the most
    /// recently updated row wins rather than the first. An empty array (or
    /// anything unparseable) is "no PR".
    static func parsePullRequestList(_ json: String) -> WorkspacePullRequest? {
        guard let data = json.data(using: .utf8),
              let rows = try? JSONDecoder().decode([PullRequestListRow].self, from: data),
              !rows.isEmpty else { return nil }
        // `max(by:)` keeps the first row on a tie, so rows without a timestamp
        // fall back to `gh`'s order.
        let row = rows.max { updatedAt($0.updatedAt) < updatedAt($1.updatedAt) } ?? rows[0]
        return WorkspacePullRequest(
            number: row.number,
            url: row.url.flatMap(httpsURL)
        )
    }

    /// A row's `updatedAt` as a date for ordering. A row without one (or with
    /// an unparseable one) sorts as oldest rather than failing the whole list.
    private static func updatedAt(_ raw: String?) -> Date {
        guard let raw else { return .distantPast }
        return (try? Date(raw, strategy: .iso8601)) ?? .distantPast
    }

    /// Only an `https` URL is worth handing to `NSWorkspace.shared.open`: the
    /// chip is a link, and `URL(string:)` accepts scheme-less and non-http
    /// strings ("github.com/o/r/pull/1", "javascript:…") that would enable the
    /// button and then fail silently when clicked.
    static func httpsURL(_ raw: String) -> URL? {
        guard let url = URL(string: raw), url.scheme?.lowercased() == "https" else { return nil }
        return url
    }
}

/// One row of `gh pr list --json number,url,updatedAt`.
nonisolated private struct PullRequestListRow: Decodable {
    let number: Int
    let url: String?
    /// ISO 8601, e.g. "2026-12-19T16:44:51Z". Optional so a row that omits it
    /// still decodes.
    let updatedAt: String?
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
    ///
    /// `nil` means "no answer": the probe was cancelled or timed out before it
    /// could look at the directory. The caller must keep what it already knew
    /// rather than publish `.notARepository` — cancellation is the session
    /// switch path, and two sessions can share a directory.
    static func probe(directory: String) async -> WorkspaceGitState? {
        let url = URL(fileURLWithPath: directory, isDirectory: true)
        let ref: (exitCode: Int32, stdout: String, stderr: String)
        do {
            ref = try await AgentHarness.runProcess(
                executableURL: gitURL,
                arguments: ["symbolic-ref", "--quiet", "--short", "HEAD"],
                currentDirectory: url,
                timeoutSeconds: 5,
                environment: GitController.gitEnvironment()
            )
        } catch is CancellationError {
            // `runProcess` throws this before spawning when the task is
            // already cancelled, and a cancelled child comes back as 130.
            return nil
        } catch {
            // A launch failure is an answer about the directory only when the
            // directory is gone: a missing folder has no repository in it. A
            // `git` refusal (exit 128, including a `safe.directory`
            // dubious-ownership check) is mapped to `.notARepository` below
            // and hides the chip. Any other failure to launch `git` (the
            // binary missing, a sandbox refusal) says nothing about the
            // checkout, so it is "no answer" and the store keeps its cache.
            return launchFailure(for: url)
        }
        switch WorkspaceGitProbe.interpretSymbolicRef(exitCode: ref.exitCode, stdout: ref.stdout) {
        case .branch(let name):
            return .repository(WorkspaceGitStatus(branch: name, isDetached: false, pullRequest: nil))
        case .detached:
            let shaResult: (exitCode: Int32, stdout: String, stderr: String)
            do {
                shaResult = try await AgentHarness.runProcess(
                    executableURL: gitURL,
                    arguments: ["rev-parse", "--short", "HEAD"],
                    currentDirectory: url,
                    timeoutSeconds: 5,
                    environment: GitController.gitEnvironment()
                )
            } catch is CancellationError {
                return nil
            } catch {
                return launchFailure(for: url)
            }
            if shaResult.exitCode == 124 || shaResult.exitCode == 130 { return nil }
            guard shaResult.exitCode == 0 else { return .notARepository }
            let sha = shaResult.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !sha.isEmpty else { return .notARepository }
            return .repository(WorkspaceGitStatus(branch: sha, isDetached: true, pullRequest: nil))
        case .notARepository:
            return .notARepository
        case .noAnswer:
            return nil
        }
    }

    /// What a failed launch says about the directory: `.notARepository` when
    /// the folder is gone (there is no repository there), `nil` ("no answer")
    /// otherwise. A missing `git` binary or a sandbox refusal is not evidence
    /// about the checkout, and treating it as one would clear the store's
    /// cached branch and PR.
    static func launchFailure(for url: URL) -> WorkspaceGitState? {
        FileManager.default.fileExists(atPath: url.path) ? nil : .notARepository
    }

    /// `gh pr list --head=<branch> --state open --json number,url,updatedAt
    /// --limit 10` (the parser keeps the most recently updated row).
    ///
    /// `gh` is optional: a machine without it, without an authenticated
    /// session, or on a non-GitHub remote gets `.failed`, which the store
    /// treats as "keep what you had". A timed-out child is `.noAnswer` and a
    /// cancelled one is `.cancelled` (see `PullRequestProbeResult`). Credentials
    /// stay stripped by `toolEnvironment()`; `gh` reads its own stored auth
    /// from `~/.config/gh/hosts.yml` via HOME, which is preserved.
    static func probePullRequest(directory: String, branch: String) async -> PullRequestProbeResult {
        let url = URL(fileURLWithPath: directory, isDirectory: true)
        var environment = ControlledProcessRunner.toolEnvironment()
        environment["GH_PROMPT_DISABLED"] = "1"
        environment["GH_NO_UPDATE_NOTIFIER"] = "1"
        environment["NO_COLOR"] = "1"
        let result: (exitCode: Int32, stdout: String, stderr: String)
        do {
            result = try await AgentHarness.runProcess(
                executableURL: envURL,
                arguments: [
                    "gh", "pr", "list",
                    "--head=\(branch)",
                    "--state", "open",
                    "--json", "number,url,updatedAt",
                    "--limit", "10"
                ],
                currentDirectory: url,
                timeoutSeconds: 10,
                environment: environment
            )
        } catch is CancellationError {
            return .cancelled
        } catch {
            return .failed
        }
        if result.exitCode == 124 { return .noAnswer }
        if result.exitCode == 130 { return .cancelled }
        guard result.exitCode == 0 else { return .failed }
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

    /// `nil` is "no answer" (cancelled or timed out): the store keeps what it
    /// had rather than publishing `.notARepository`.
    typealias Probe = @MainActor (String) async -> WorkspaceGitState?
    typealias PullRequestProbe = @MainActor (String, String) async -> PullRequestProbeResult

    /// How long a PR probe is trusted before the next tick re-asks `gh`.
    /// Branch probes are a single `git symbolic-ref` and run on every tick;
    /// `gh` is slower and talks to the network, so it is asked at most once a
    /// minute unless something forces it (turn end, branch change).
    static let pullRequestRefreshInterval: TimeInterval = 60

    /// How many consecutive `.noAnswer` (timed out) PR probes start a throttle
    /// window. One is not enough (a single transient timeout is not a hang),
    /// two is. Cancellations do not count: they are the session-switch path,
    /// not evidence about the remote.
    static let noAnswerBackoffThreshold = 2

    @Published private(set) var states: [String: WorkspaceGitState] = [:]

    private let probe: Probe
    private let pullRequestProbe: PullRequestProbe
    private let now: () -> Date
    /// Whether `gh` may be asked about the branch. Read on every refresh so the
    /// Settings toggle takes effect on the next probe without a restart.
    private let pullRequestLookupEnabled: () -> Bool
    private var inFlight: Set<String> = []
    /// The directories the last `prune(keeping:)` retained. A refresh already
    /// in flight when its directory was pruned checks this when the probe
    /// returns and stays silent instead of re-inserting the entry.
    private var retainedDirectories: Set<String>?
    /// Directories that asked for a forced PR probe while one was already
    /// running. The in-flight call re-runs once when it finishes: dropping the
    /// request would leave a PR the agent just opened invisible until the
    /// throttle expires (up to a minute), which is exactly the case the
    /// turn-end observer exists for.
    private var pendingForced: Set<String> = []
    /// Callers that asked for an ordinary refresh while a probe for the same
    /// directory was already running. They wait for the in-flight pass to
    /// finish and then run their own, so a session switch that cancels the
    /// previous `.task` mid-probe cannot leave a shared directory stale.
    private var refreshWaiters: [String: [RefreshWaiter]] = [:]
    private var lastProbedBranch: [String: String] = [:]
    private var lastPullRequestProbe: [String: Date] = [:]
    /// Consecutive `.noAnswer` (timed out) results per directory, so a network
    /// hang backs off instead of spawning a doomed `gh` every 15 s. Any real
    /// answer (found, none, failed) resets it; a cancelled probe leaves it
    /// alone.
    private var consecutiveNoAnswers: [String: Int] = [:]
    private var pullRequestCache: [String: WorkspacePullRequest] = [:]

    init(
        probe: @escaping Probe = { await WorkspaceGitProbeRunner.probe(directory: $0) },
        pullRequestProbe: @escaping PullRequestProbe = { await WorkspaceGitProbeRunner.probePullRequest(directory: $0, branch: $1) },
        now: @escaping () -> Date = { Date() },
        pullRequestLookupEnabled: @escaping () -> Bool = {
            UserDefaults.standard.object(forKey: WorkspaceGitSettings.pullRequestLookupKey) as? Bool ?? true
        }
    ) {
        self.probe = probe
        self.pullRequestProbe = pullRequestProbe
        self.now = now
        self.pullRequestLookupEnabled = pullRequestLookupEnabled
    }

    /// What the toolbar draws: nil for an unknown directory and for one that is
    /// not a repository (both mean "no git information").
    func status(forDirectory path: String) -> WorkspaceGitStatus? {
        guard case .repository(let status)? = states[path] else { return nil }
        return status
    }

    /// Drops every entry for a directory not in `directories`. The store is
    /// keyed by folder and lives for the whole process, so without this a long
    /// session that visits many folders would keep one entry per folder
    /// forever. Called when the visible conversation changes, with the folders
    /// the app still knows about.
    func prune(keeping directories: Set<String>) {
        retainedDirectories = directories
        // Assign only when something is actually dropped: `states` is
        // `@Published`, and a no-op reassignment would re-render the window on
        // every session switch.
        let keptStates = states.filter { directories.contains($0.key) }
        if keptStates.count != states.count { states = keptStates }
        lastProbedBranch = lastProbedBranch.filter { directories.contains($0.key) }
        lastPullRequestProbe = lastPullRequestProbe.filter { directories.contains($0.key) }
        consecutiveNoAnswers = consecutiveNoAnswers.filter { directories.contains($0.key) }
        pullRequestCache = pullRequestCache.filter { directories.contains($0.key) }
        pendingForced = pendingForced.filter { directories.contains($0) }
    }

    /// Re-derives the branch (and, when due, the open PR) for one directory.
    ///
    /// `forcePullRequest` skips the PR throttle — used on turn end and a branch
    /// change, where the operator is about to look at the toolbar and a
    /// minute-old answer is not good enough.
    func refresh(directory path: String, forcePullRequest: Bool = false) async {
        guard !path.isEmpty, !Task.isCancelled, isRetained(path) else { return }
        guard !inFlight.contains(path) else {
            // A forced request that lands while a probe is running is queued,
            // not dropped: the running probe may have started before the
            // branch moved, and its completion stamps the throttle.
            if forcePullRequest {
                pendingForced.insert(path)
            } else {
                // An ordinary refresh must not be dropped either: a session
                // switch cancels the previous `.task` while its probe for a
                // shared directory is still unwinding, and the new task's
                // initial refresh would otherwise be lost until the 15 s tick.
                await waitForInFlight(path)
                await refresh(directory: path, forcePullRequest: false)
            }
            return
        }
        inFlight.insert(path)
        defer { finishInFlight(path) }

        // A queued forced request re-runs in THIS task rather than in a
        // detached `Task`, so it is cancelled with the caller (the toolbar's
        // `.task(id:)` on a session switch) instead of outliving the view. A
        // forced request left behind by a cancelled holder is picked up by
        // the next caller, including a waiting ordinary refresh.
        var force = forcePullRequest || pendingForced.remove(path) != nil
        while true {
            await refreshOnce(directory: path, forcePullRequest: force)
            guard !Task.isCancelled else { return }
            guard pendingForced.remove(path) != nil else { return }
            force = true
        }
    }

    /// Parks until the in-flight pass for `path` finishes, or until this task
    /// is cancelled. Cancellation-aware on purpose: a session switch cancels
    /// the toolbar's `.task` while it is parked here, and a non-cancellation-
    /// aware continuation would keep it parked until the holder's probe
    /// finished (bounded by the probe timeouts, but needless).
    private func waitForInFlight(_ path: String) async {
        let waiter = RefreshWaiter()
        await withTaskCancellationHandler {
            await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                waiter.park(continuation)
                if !waiter.isFinished {
                    refreshWaiters[path, default: []].append(waiter)
                }
            }
        } onCancel: {
            // `onCancel` is nonisolated and may run on any thread, so it
            // resumes the waiter directly rather than touching the main-actor
            // list. `resume` is idempotent, so a `finishInFlight` that got
            // there first is harmless; the stale array entry is dropped by
            // the next `finishInFlight` for this path.
            waiter.resume()
        }
    }

    private func finishInFlight(_ path: String) {
        inFlight.remove(path)
        let waiters = refreshWaiters.removeValue(forKey: path) ?? []
        for waiter in waiters { waiter.resume() }
    }

    /// One probe pass: the branch always, the PR when due. Split out of
    /// `refresh` so the queued forced re-run can loop inside the same task.
    private func refreshOnce(directory path: String, forcePullRequest: Bool) async {
        guard let probed = await probe(path) else {
            // No answer (cancelled or timed out): not evidence about the
            // directory, so leave every cached value and the published state
            // exactly as they were.
            return
        }
        // A session deleted while the probe ran pruned this path; do not
        // resurrect it when the probe returns.
        guard isRetained(path) else { return }

        switch probed {
        case .notARepository:
            lastProbedBranch.removeValue(forKey: path)
            lastPullRequestProbe.removeValue(forKey: path)
            consecutiveNoAnswers.removeValue(forKey: path)
            pullRequestCache.removeValue(forKey: path)
            publish(.notARepository, for: path)

        case .repository(var git):
            let lookupEnabled = pullRequestLookupEnabled()
            if !lookupEnabled {
                // The operator turned the `gh` lookup off: drop what it
                // produced so the chip goes away on the next probe.
                pullRequestCache.removeValue(forKey: path)
                lastPullRequestProbe.removeValue(forKey: path)
                consecutiveNoAnswers.removeValue(forKey: path)
            }
            let branchChanged = lastProbedBranch[path] != git.branch
            if branchChanged {
                // Never show the previous branch's PR number against the new
                // branch: clear it and publish before the PR probe runs.
                pullRequestCache.removeValue(forKey: path)
                lastPullRequestProbe.removeValue(forKey: path)
                consecutiveNoAnswers.removeValue(forKey: path)
            }
            git.pullRequest = lookupEnabled ? pullRequestCache[path] : nil
            lastProbedBranch[path] = git.branch
            publish(.repository(git), for: path)

            // A detached HEAD has no branch for `gh pr list --head` to match,
            // and with the lookup off `gh` is never spawned at all.
            guard lookupEnabled, !git.isDetached else { return }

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
            // must not land on the new one. A path pruned while `gh` ran must
            // not be resurrected either.
            // Defense in depth: the in-flight guard keeps a second refresh from
            // probing this path while `gh` runs, so the branch cannot move
            // underneath this call today. The check stays for a caller that
            // ever splits the branch and PR probes.
            guard isRetained(path), lastProbedBranch[path] == git.branch else { return }
            if result == .cancelled {
                // A session switch cancels the child mid-flight; that is not
                // evidence of a hanging network. Keep the cache, and leave
                // the throttle and the timeout streak alone.
                return
            }
            if result == .noAnswer {
                // Back off after a streak of timeouts: a network hang times
                // out every attempt, and the tick would otherwise spawn `gh`
                // every 15 s.
                let count = (consecutiveNoAnswers[path] ?? 0) + 1
                consecutiveNoAnswers[path] = count
                if count >= Self.noAnswerBackoffThreshold {
                    lastPullRequestProbe[path] = now()
                }
                return
            }
            consecutiveNoAnswers.removeValue(forKey: path)
            // Stamped on `.failed` too, on purpose: a missing `gh`, a logged-out
            // session or a non-GitHub remote fails every time, and retrying on
            // each tick would spawn a doomed child every 15 s. A transient
            // failure costs at most one throttle window.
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
            case .cancelled:
                // Returned above without stamping the throttle or touching the streak.
                break
            case .noAnswer:
                // Returned above without stamping the throttle.
                break
            }
        }
    }

    private func isRetained(_ path: String) -> Bool {
        retainedDirectories?.contains(path) ?? true
    }

    private func publish(_ state: WorkspaceGitState, for path: String) {
        guard states[path] != state else { return }
        states[path] = state
    }
}

/// One parked ordinary refresh. A lock-guarded box rather than a main-actor
/// type: the cancellation handler runs on whatever thread cancelled the task
/// and resumes it directly. `resume` is idempotent, so the cancellation
/// handler and `finishInFlight` can race and the continuation is still resumed
/// exactly once.
private nonisolated final class RefreshWaiter: @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: CheckedContinuation<Void, Never>?
    private var finished = false

    var isFinished: Bool {
        lock.lock()
        defer { lock.unlock() }
        return finished
    }

    /// Stores the continuation, or resumes it at once when the waiter was
    /// already finished (cancelled before it could park).
    func park(_ continuation: CheckedContinuation<Void, Never>) {
        lock.lock()
        if finished {
            lock.unlock()
            continuation.resume()
            return
        }
        self.continuation = continuation
        lock.unlock()
    }

    func resume() {
        lock.lock()
        guard !finished else {
            lock.unlock()
            return
        }
        finished = true
        let pending = continuation
        continuation = nil
        lock.unlock()
        pending?.resume()
    }
}
