//
//  WorkspaceGitStatusTests.swift
//  DynaMoETests
//
//  Pure-logic coverage for the toolbar's git context: the probe's parsing, the
//  branch label's 80-character cap, the store's publish discipline and PR
//  bookkeeping, and an integration pass against a throwaway repository. No
//  model, no Metal, no window.
//

import XCTest
import Combine
@testable import DynaMoE

@MainActor
final class WorkspaceGitStatusTests: XCTestCase {
    private var repository: URL!

    override func setUp() async throws {
        repository = FileManager.default.temporaryDirectory
            .appendingPathComponent("dynamoe-gitstatus-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: repository, withIntermediateDirectories: true)
        try await git(["init", "-b", "main"], in: repository)
        try "hello\n".write(
            to: repository.appendingPathComponent("README.md"),
            atomically: true,
            encoding: .utf8
        )
        try await git(["add", "-A"], in: repository)
        try await git(["commit", "-m", "init"], in: repository)
    }

    override func tearDown() async throws {
        if let repository {
            try? FileManager.default.removeItem(at: repository)
        }
    }

    // MARK: - Parsing: symbolic-ref

    func testExitZeroWithANameIsABranch() {
        XCTAssertEqual(
            WorkspaceGitProbe.interpretSymbolicRef(exitCode: 0, stdout: "feature/x\n"),
            .branch("feature/x")
        )
    }

    func testExitOneIsDetached() {
        XCTAssertEqual(WorkspaceGitProbe.interpretSymbolicRef(exitCode: 1, stdout: ""), .detached)
    }

    func testNotARepositoryExitCodes() {
        XCTAssertEqual(WorkspaceGitProbe.interpretSymbolicRef(exitCode: 128, stdout: ""), .notARepository)
        XCTAssertEqual(WorkspaceGitProbe.interpretSymbolicRef(exitCode: 2, stdout: ""), .notARepository)
    }

    /// 124 (timeout) and 130 (cancelled) are "no answer", not evidence about
    /// the directory: the store must keep what it had rather than publish
    /// "not a repository".
    func testTimeoutAndCancellationAreNoAnswer() {
        XCTAssertEqual(WorkspaceGitProbe.interpretSymbolicRef(exitCode: 124, stdout: ""), .noAnswer)
        XCTAssertEqual(WorkspaceGitProbe.interpretSymbolicRef(exitCode: 130, stdout: ""), .noAnswer)
    }

    func testExitZeroWithBlankOutputIsNotARepository() {
        XCTAssertEqual(WorkspaceGitProbe.interpretSymbolicRef(exitCode: 0, stdout: "  \n"), .notARepository)
    }

    // MARK: - Branch label

    func testBranchUpTo80CharactersIsShownInFull() {
        let eighty = String(repeating: "a", count: 80)
        XCTAssertEqual(WorkspaceBranchLabel.display("main"), "main")
        XCTAssertEqual(WorkspaceBranchLabel.display(eighty), eighty)
    }

    func testBranchLongerThan80IsMiddleTruncated() {
        let branch = String(repeating: "a", count: 50) + String(repeating: "b", count: 50)
        let shown = WorkspaceBranchLabel.display(branch)
        XCTAssertEqual(shown.count, 80)
        XCTAssertTrue(shown.contains("…"))
        XCTAssertTrue(shown.hasPrefix("aaaa"))
        XCTAssertTrue(shown.hasSuffix("bbbb"))
    }

    /// The chip's font is monospaced and scales with zoom, so the character
    /// budget has to shrink in inverse proportion: 80 characters at 1.0 is
    /// ~544 pt, and the same 80 at 2.5 would be ~1360 pt and push the toolbar
    /// into overflow.
    func testBranchCharacterBudgetShrinksWithZoom() {
        XCTAssertEqual(WorkspaceBranchLabel.characterBudget(zoomScale: 1.0), 80)
        XCTAssertEqual(WorkspaceBranchLabel.characterBudget(zoomScale: 2.0), 40)
        XCTAssertEqual(WorkspaceBranchLabel.characterBudget(zoomScale: 2.5), 32)
        // The 0.6 zoom floor clamps the font at 9 pt, so the budget stays at
        // the 80-character cap rather than growing past it.
        XCTAssertEqual(WorkspaceBranchLabel.characterBudget(zoomScale: 0.6), 80)
        XCTAssertGreaterThanOrEqual(WorkspaceBranchLabel.characterBudget(zoomScale: 3.0), 8)
    }

    func testBranchLabelKeepsBothEndsOfALongName() {
        let branch = "129-display-git-status-in-sessions-" + String(repeating: "x", count: 60) + "-tail"
        let shown = WorkspaceBranchLabel.display(branch)
        XCTAssertEqual(shown.count, 80)
        XCTAssertTrue(shown.hasPrefix("129-display-git"))
        XCTAssertTrue(shown.hasSuffix("-tail"))
    }

    // MARK: - Parsing: gh pr list

    func testPullRequestListRow() {
        let pr = WorkspaceGitProbe.parsePullRequestList(
            #"[{"number":123,"url":"https://github.com/o/r/pull/123"}]"#
        )
        XCTAssertEqual(pr?.number, 123)
        XCTAssertEqual(pr?.url?.absoluteString, "https://github.com/o/r/pull/123")
    }

    /// Several open PRs can share a head branch, and `gh`'s order is not a
    /// contract: the most recently updated row must win, not the first.
    func testPullRequestListKeepsTheMostRecentlyUpdatedRow() {
        let json = #"""
        [
          {"number":1,"url":"https://example.com/pull/1","updatedAt":"2026-12-01T00:00:00Z"},
          {"number":3,"url":"https://example.com/pull/3","updatedAt":"2026-12-19T00:00:00Z"},
          {"number":2,"url":"https://example.com/pull/2","updatedAt":"2026-12-10T00:00:00Z"}
        ]
        """#
        XCTAssertEqual(WorkspaceGitProbe.parsePullRequestList(json)?.number, 3)
    }

    /// A row without a timestamp sorts as oldest rather than failing the list.
    func testPullRequestListMissingTimestampSortsLast() {
        let json = #"""
        [
          {"number":1,"url":"https://example.com/pull/1"},
          {"number":2,"url":"https://example.com/pull/2","updatedAt":"2026-12-19T00:00:00Z"}
        ]
        """#
        XCTAssertEqual(WorkspaceGitProbe.parsePullRequestList(json)?.number, 2)
        XCTAssertEqual(WorkspaceGitProbe.parsePullRequestList(
            #"[{"number":7,"url":"https://example.com/pull/7"}]"#
        )?.number, 7)
    }

    func testPullRequestListEmptyIsNil() {
        XCTAssertNil(WorkspaceGitProbe.parsePullRequestList("[]"))
    }

    func testPullRequestListMalformedIsNil() {
        XCTAssertNil(WorkspaceGitProbe.parsePullRequestList("not json"))
        XCTAssertNil(WorkspaceGitProbe.parsePullRequestList(#"[{"url":"https://example.com"}]"#))
    }

    func testPullRequestListWithoutURLKeepsTheNumber() {
        let pr = WorkspaceGitProbe.parsePullRequestList(#"[{"number":7}]"#)
        XCTAssertEqual(pr?.number, 7)
        XCTAssertNil(pr?.url)
    }

    /// `URL(string:)` accepts scheme-less and non-http strings; the chip would
    /// enable and `NSWorkspace.shared.open` would fail silently. Only https is
    /// a usable link.
    func testPullRequestListRejectsNonHTTPSURLs() {
        XCTAssertNil(WorkspaceGitProbe.parsePullRequestList(
            #"[{"number":1,"url":"github.com/o/r/pull/1"}]"#
        )?.url)
        XCTAssertNil(WorkspaceGitProbe.parsePullRequestList(
            #"[{"number":1,"url":"javascript:alert(1)"}]"#
        )?.url)
        XCTAssertNil(WorkspaceGitProbe.parsePullRequestList(
            #"[{"number":1,"url":"http://github.com/o/r/pull/1"}]"#
        )?.url)
        XCTAssertEqual(WorkspaceGitProbe.parsePullRequestList(
            #"[{"number":1,"url":"HTTPS://github.com/o/r/pull/1"}]"#
        )?.url?.scheme?.lowercased(), "https")
    }

    // MARK: - Store

    private func makeStore(
        probe: @escaping WorkspaceGitStatusStore.Probe,
        pullRequestProbe: @escaping WorkspaceGitStatusStore.PullRequestProbe,
        now: @escaping () -> Date = { Date() }
    ) -> WorkspaceGitStatusStore {
        // Pin the lookup on: the store's production default reads
        // `UserDefaults.standard`, which in this app-hosted test bundle is the
        // operator's real domain. Without this the suite flips behaviour (and
        // can hang on a probe that is never entered) if the toggle is off.
        WorkspaceGitStatusStore(
            probe: probe,
            pullRequestProbe: pullRequestProbe,
            now: now,
            pullRequestLookupEnabled: { true }
        )
    }

    func testStatusIsNilForUnknownAndNonRepositoryDirectories() async {
        let store = makeStore(
            probe: { _ in .notARepository },
            pullRequestProbe: { _, _ in .none }
        )
        XCTAssertNil(store.status(forDirectory: "/tmp/never-probed"))
        await store.refresh(directory: "/tmp/not-a-repo")
        XCTAssertNil(store.status(forDirectory: "/tmp/not-a-repo"))
    }

    func testRefreshPublishesBranchAndPullRequest() async {
        let store = makeStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil)) },
            pullRequestProbe: { _, _ in .found(WorkspacePullRequest(number: 42, url: URL(string: "https://example.com/pr/42"))) }
        )
        await store.refresh(directory: "/tmp/repo")
        let status = store.status(forDirectory: "/tmp/repo")
        XCTAssertEqual(status?.branch, "main")
        XCTAssertEqual(status?.pullRequest?.number, 42)
    }

    func testIdenticalRefreshesDoNotPublishAgain() async {
        let store = makeStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil)) },
            pullRequestProbe: { _, _ in .none }
        )
        await store.refresh(directory: "/tmp/repo")
        let counter = PublicationCounter(store)
        await store.refresh(directory: "/tmp/repo")
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(counter.count, 0, "an identical refresh must not publish")
    }

    func testBranchChangeClearsTheOldPullRequestBeforeReprobing() async {
        // A reference box rather than a captured `var`: the probe closure is
        // sendable, and mutating a captured var after capture is a warning.
        let branch = ValueBox("feature/a")
        let store = makeStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: branch.value, isDetached: false, pullRequest: nil)) },
            pullRequestProbe: { _, b in
                b == "feature/a"
                    ? .found(WorkspacePullRequest(number: 1, url: nil))
                    : .none
            }
        )
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(store.status(forDirectory: "/tmp/repo")?.pullRequest?.number, 1)

        branch.value = "feature/b"
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(store.status(forDirectory: "/tmp/repo")?.branch, "feature/b")
        XCTAssertNil(store.status(forDirectory: "/tmp/repo")?.pullRequest)
    }

    func testFailedPullRequestProbeKeepsTheLastKnownValue() async {
        let result = ValueBox<PullRequestProbeResult>(.found(WorkspacePullRequest(number: 9, url: nil)))
        let store = makeStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil)) },
            pullRequestProbe: { _, _ in result.value }
        )
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(store.status(forDirectory: "/tmp/repo")?.pullRequest?.number, 9)

        result.value = .failed
        await store.refresh(directory: "/tmp/repo", forcePullRequest: true)
        XCTAssertEqual(store.status(forDirectory: "/tmp/repo")?.pullRequest?.number, 9,
                       "a transient gh failure must not flicker the chip off")
    }

    /// `.failed` stamps the throttle on purpose: a missing `gh`, a logged-out
    /// session or a non-GitHub remote fails every time, and retrying on each
    /// 15 s tick would spawn a doomed child every time.
    func testFailedPullRequestProbeStampsTheThrottle() async {
        let clock = ValueBox(Date(timeIntervalSince1970: 1_000))
        let prCalls = ValueBox(0)
        let store = makeStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil)) },
            pullRequestProbe: { _, _ in
                prCalls.value += 1
                return .failed
            },
            now: { clock.value }
        )
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 1)

        clock.value = clock.value.addingTimeInterval(10)
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 1, "a failure must start a throttle window")

        clock.value = clock.value.addingTimeInterval(WorkspaceGitStatusStore.pullRequestRefreshInterval)
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 2, "past the interval the probe is retried")
    }

    /// A network hang times out every attempt. After a streak of no-answers the
    /// store backs off for one throttle window instead of spawning `gh` on
    /// every tick; the first no-answer still does not stamp.
    func testConsecutiveNoAnswersBackOff() async {
        let clock = ValueBox(Date(timeIntervalSince1970: 1_000))
        let prCalls = ValueBox(0)
        let store = makeStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil)) },
            pullRequestProbe: { _, _ in
                prCalls.value += 1
                return .noAnswer
            },
            now: { clock.value }
        )
        // First no-answer: no stamp, the next tick asks again.
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 1)
        clock.value = clock.value.addingTimeInterval(15)
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 2, "one no-answer must not start a throttle window")

        // Second in a row: the streak threshold stamps, so the tick backs off.
        clock.value = clock.value.addingTimeInterval(15)
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 2, "a no-answer streak must back off")

        // Past the window it tries again.
        clock.value = clock.value.addingTimeInterval(WorkspaceGitStatusStore.pullRequestRefreshInterval)
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 3)

        // A forced refresh still bypasses the backoff.
        await store.refresh(directory: "/tmp/repo", forcePullRequest: true)
        XCTAssertEqual(prCalls.value, 4)
    }

    /// A real answer resets the streak, so an intermittent hang never accumulates
    /// its way to a backoff.
    func testARealAnswerResetsTheNoAnswerStreak() async {
        let clock = ValueBox(Date(timeIntervalSince1970: 1_000))
        let prCalls = ValueBox(0)
        let result = ValueBox<PullRequestProbeResult>(.noAnswer)
        let store = makeStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil)) },
            pullRequestProbe: { _, _ in
                prCalls.value += 1
                return result.value
            },
            now: { clock.value }
        )
        // First no-answer: streak one, no stamp.
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 1)
        // Second in a row: it runs, then stamps the throttle.
        clock.value = clock.value.addingTimeInterval(15)
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 2)

        // A real answer past the window resets the streak (and stamps).
        result.value = .none
        clock.value = clock.value.addingTimeInterval(WorkspaceGitStatusStore.pullRequestRefreshInterval)
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 3)

        // The next no-answer is streak one again: no stamp, so 15 s later the
        // probe runs a fifth time instead of being throttled by the old streak.
        result.value = .noAnswer
        clock.value = clock.value.addingTimeInterval(WorkspaceGitStatusStore.pullRequestRefreshInterval)
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 4)
        clock.value = clock.value.addingTimeInterval(15)
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 5, "the streak restarted at one after the real answer")
    }

    /// A cancelled PR probe (a session switch) is not a timeout: it must not
    /// advance the no-answer streak or start the throttle window.
    func testCancelledPullRequestProbesDoNotCountTowardBackoff() async {
        let clock = ValueBox(Date(timeIntervalSince1970: 1_000))
        let prCalls = ValueBox(0)
        let result = ValueBox<PullRequestProbeResult>(.cancelled)
        let store = makeStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil)) },
            pullRequestProbe: { _, _ in
                prCalls.value += 1
                return result.value
            },
            now: { clock.value }
        )
        // Three cancellations in a row must not trip the two-timeout backoff.
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 1)
        clock.value = clock.value.addingTimeInterval(15)
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 2)
        clock.value = clock.value.addingTimeInterval(15)
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 3, "cancellations must not start a throttle window")

        // A timeout after cancellations is still streak one, not a backoff.
        result.value = .noAnswer
        clock.value = clock.value.addingTimeInterval(15)
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 4)
        clock.value = clock.value.addingTimeInterval(15)
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 5)

        // Two consecutive timeouts stamp the throttle.
        clock.value = clock.value.addingTimeInterval(15)
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 5, "two consecutive timeouts must back off")
    }

    func testPullRequestProbeIsThrottledWithinTheInterval() async {
        let clock = ValueBox(Date(timeIntervalSince1970: 1_000))
        let prCalls = ValueBox(0)
        let store = makeStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil)) },
            pullRequestProbe: { _, _ in
                prCalls.value += 1
                return .none
            },
            now: { clock.value }
        )
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 1)

        clock.value = clock.value.addingTimeInterval(10)
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 1, "within the interval the PR probe is not re-asked")

        clock.value = clock.value.addingTimeInterval(WorkspaceGitStatusStore.pullRequestRefreshInterval)
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 2, "past the interval the PR probe runs again")

        await store.refresh(directory: "/tmp/repo", forcePullRequest: true)
        XCTAssertEqual(prCalls.value, 3, "force skips the throttle")
    }

    func testDetachedHeadSkipsThePullRequestProbe() async {
        let prCalls = ValueBox(0)
        let store = makeStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: "abc1234", isDetached: true, pullRequest: nil)) },
            pullRequestProbe: { _, _ in
                prCalls.value += 1
                return .none
            }
        )
        await store.refresh(directory: "/tmp/repo", forcePullRequest: true)
        XCTAssertEqual(prCalls.value, 0)
        XCTAssertEqual(store.status(forDirectory: "/tmp/repo")?.isDetached, true)
    }

    // MARK: - Store: no answer, queued force, opt-out, pruning

    /// A cancelled or timed-out probe must not wipe the published state: the
    /// session-switch path cancels a probe mid-flight, and two sessions can
    /// share a directory.
    func testNoAnswerKeepsTheLastPublishedState() async {
        let probeResult = ValueBox<WorkspaceGitState?>(
            .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil))
        )
        let store = makeStore(
            probe: { _ in probeResult.value },
            pullRequestProbe: { _, _ in .none }
        )
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(store.status(forDirectory: "/tmp/repo")?.branch, "main")

        probeResult.value = nil
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(store.status(forDirectory: "/tmp/repo")?.branch, "main",
                       "a cancelled probe is not evidence that the directory stopped being a repository")

        // The branch is still known, so a later probe that returns the same
        // branch is not treated as a branch change.
        probeResult.value = .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil))
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(store.status(forDirectory: "/tmp/repo")?.branch, "main")
    }

    /// A forced refresh that lands while a probe is in flight is queued, not
    /// dropped: the running probe may have started before the branch moved and
    /// its completion stamps the 60 s throttle.
    func testForcedRefreshDuringAnInFlightProbeIsQueued() async {
        let gate = AsyncGate()
        let prCalls = ValueBox(0)
        let store = makeStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil)) },
            pullRequestProbe: { _, _ in
                prCalls.value += 1
                await gate.wait()
                return .none
            }
        )
        let first = Task { await store.refresh(directory: "/tmp/repo") }
        let entered = await gate.waitUntilEntered()
        XCTAssertTrue(entered, "the PR probe must be entered before the forced refresh queues")
        // The in-flight probe holds the path; this forced call must queue.
        await store.refresh(directory: "/tmp/repo", forcePullRequest: true)
        gate.open()
        await first.value
        // Let the queued re-run finish: it runs in the first refresh's loop,
        // so yield until it has run (bounded, never a hang).
        var spins = 0
        while prCalls.value < 2 && spins < 200 {
            await Task.yield()
            spins += 1
        }
        XCTAssertEqual(prCalls.value, 2, "the forced request must re-run after the in-flight probe finishes")
    }

    /// An ordinary refresh that lands while a probe for the same directory is
    /// in flight must run after it, not be dropped.
    func testOrdinaryRefreshDuringAnInFlightProbeIsQueued() async {
        let gate = AsyncGate()
        let probeCalls = ValueBox(0)
        let store = makeStore(
            probe: { _ in
                probeCalls.value += 1
                return .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil))
            },
            pullRequestProbe: { _, _ in
                await gate.wait()
                return .none
            }
        )
        let first = Task { await store.refresh(directory: "/tmp/repo") }
        let entered = await gate.waitUntilEntered()
        XCTAssertTrue(entered, "the PR probe must be entered before the second refresh arrives")
        let second = Task { await store.refresh(directory: "/tmp/repo") }
        // Let the second refresh register as a waiter on the in-flight pass.
        for _ in 0..<20 { await Task.yield() }
        gate.open()
        await first.value
        await second.value
        XCTAssertEqual(probeCalls.value, 2,
                       "an ordinary refresh arriving during an in-flight probe must run after it")
    }

    /// The shared-directory session-switch path: the previous `.task` is
    /// cancelled mid-probe, and the new task's initial refresh must still run
    /// and publish after the cancelled holder exits.
    func testOrdinaryRefreshDuringACancelledInFlightProbeStillRuns() async {
        let gate = AsyncGate()
        let store = makeStore(
            probe: { _ in
                await gate.wait()
                if Task.isCancelled { return nil }
                return .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil))
            },
            pullRequestProbe: { _, _ in .none }
        )
        let first = Task { await store.refresh(directory: "/tmp/repo") }
        let entered = await gate.waitUntilEntered()
        XCTAssertTrue(entered, "the probe must be entered before the second refresh arrives")
        let second = Task { await store.refresh(directory: "/tmp/repo") }
        // Let the second refresh register as a waiter on the in-flight pass.
        for _ in 0..<20 { await Task.yield() }
        first.cancel()
        gate.open()
        await first.value
        await second.value
        XCTAssertEqual(store.status(forDirectory: "/tmp/repo")?.branch, "main",
                       "the waiting refresh must publish after the cancelled holder exits")
    }

    /// A cancelled waiter must not stay parked until the holder's probe
    /// finishes: the session switch cancels the toolbar's `.task` while it is
    /// parked on the in-flight pass, and a non-cancellation-aware continuation
    /// would hold it for the holder's full timeout.
    func testACancelledWaiterIsReleasedWithoutWaitingForTheHolder() async {
        let gate = AsyncGate()
        let store = makeStore(
            probe: { _ in
                await gate.wait()
                return .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil))
            },
            pullRequestProbe: { _, _ in .none }
        )
        let holder = Task { await store.refresh(directory: "/tmp/repo") }
        let entered = await gate.waitUntilEntered()
        XCTAssertTrue(entered, "the probe must be entered before the waiter arrives")

        let waiter = Task { await store.refresh(directory: "/tmp/repo") }
        // Let the waiter park on the in-flight pass.
        for _ in 0..<20 { await Task.yield() }
        waiter.cancel()
        // The holder is still held on the gate: if the waiter only woke when
        // the holder finished, this would never return.
        await waiter.value
        XCTAssertEqual(store.status(forDirectory: "/tmp/repo")?.branch, nil,
                       "the cancelled waiter must not have published")

        gate.open()
        await holder.value
        XCTAssertEqual(store.status(forDirectory: "/tmp/repo")?.branch, "main")
    }

    /// A launch failure is an answer about the directory only when the folder
    /// is gone. A missing `git` binary or a sandbox refusal says nothing about
    /// the checkout, and treating it as `.notARepository` would clear the
    /// store's cached branch and PR.
    func testALaunchFailureIsNotARepositoryOnlyWhenTheFolderIsGone() async throws {
        let missing = URL(fileURLWithPath: "/tmp/dynamoe-gitstatus-gone-\(UUID().uuidString)")
        XCTAssertEqual(WorkspaceGitProbeRunner.launchFailure(for: missing), .notARepository)

        let present = FileManager.default.temporaryDirectory
            .appendingPathComponent("dynamoe-gitstatus-present-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: present, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: present) }
        XCTAssertNil(WorkspaceGitProbeRunner.launchFailure(for: present),
                     "a launch failure in an existing folder is no answer, not 'not a repository'")
    }

    /// With the `gh` lookup off, the PR probe is never spawned and a cached PR
    /// is dropped from the published state.
    func testPullRequestLookupDisabledSkipsGhAndClearsTheChip() async {
        let enabled = ValueBox(true)
        let prCalls = ValueBox(0)
        let store = WorkspaceGitStatusStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil)) },
            pullRequestProbe: { _, _ in
                prCalls.value += 1
                return .found(WorkspacePullRequest(number: 5, url: nil))
            },
            pullRequestLookupEnabled: { enabled.value }
        )
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(store.status(forDirectory: "/tmp/repo")?.pullRequest?.number, 5)

        enabled.value = false
        await store.refresh(directory: "/tmp/repo", forcePullRequest: true)
        XCTAssertEqual(prCalls.value, 1, "gh must not be spawned with the lookup off")
        XCTAssertNil(store.status(forDirectory: "/tmp/repo")?.pullRequest)
        XCTAssertEqual(store.status(forDirectory: "/tmp/repo")?.branch, "main",
                       "the branch chip stays")
    }

    func testPruneDropsEntriesForUnknownDirectories() async {
        let store = makeStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil)) },
            pullRequestProbe: { _, _ in .none }
        )
        await store.refresh(directory: "/tmp/a")
        await store.refresh(directory: "/tmp/b")
        XCTAssertNotNil(store.status(forDirectory: "/tmp/a"))

        store.prune(keeping: ["/tmp/b"])
        XCTAssertNil(store.status(forDirectory: "/tmp/a"))
        XCTAssertNotNil(store.status(forDirectory: "/tmp/b"))
    }

    /// `prune` drops the bookkeeping for a directory too, not just the
    /// published state: a stale queued force would otherwise re-run a probe for
    /// a folder nothing points at.
    func testPruneDropsAQueuedForcedRefresh() async {
        let gate = AsyncGate()
        let prCalls = ValueBox(0)
        let store = makeStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil)) },
            pullRequestProbe: { _, _ in
                prCalls.value += 1
                await gate.wait()
                return .none
            }
        )
        let first = Task { await store.refresh(directory: "/tmp/repo") }
        let entered = await gate.waitUntilEntered()
        XCTAssertTrue(entered)
        // Queue a forced re-run, then prune the directory away.
        await store.refresh(directory: "/tmp/repo", forcePullRequest: true)
        store.prune(keeping: ["/tmp/other"])
        gate.open()
        await first.value

        var spins = 0
        while spins < 100 {
            await Task.yield()
            spins += 1
        }
        XCTAssertEqual(prCalls.value, 1, "a pruned directory's queued force must not re-run")
        XCTAssertNil(store.status(forDirectory: "/tmp/repo"))
    }

    /// A stale no-answer streak must not survive `prune`: a folder that is
    /// re-added later would otherwise back off on its first timeout as if the
    /// old streak still counted.
    func testPruneDropsTheNoAnswerStreak() async {
        let clock = ValueBox(Date(timeIntervalSince1970: 1_000))
        let prCalls = ValueBox(0)
        let store = makeStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil)) },
            pullRequestProbe: { _, _ in
                prCalls.value += 1
                return .noAnswer
            },
            now: { clock.value }
        )
        // Two no-answers reach the streak threshold: the second runs and then
        // stamps the throttle.
        await store.refresh(directory: "/tmp/repo")
        clock.value = clock.value.addingTimeInterval(15)
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 2)
        clock.value = clock.value.addingTimeInterval(WorkspaceGitStatusStore.pullRequestRefreshInterval)

        store.prune(keeping: ["/tmp/other"])
        store.prune(keeping: ["/tmp/repo"])
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 3, "a pruned streak starts over, so the probe runs")
        clock.value = clock.value.addingTimeInterval(15)
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 4,
                       "the streak is back at one, not three, so the next probe is not throttled")
    }

    /// A session deleted while its branch probe is running must not have its
    /// entry resurrected when the probe returns.
    func testPruneDuringAnInFlightProbeDoesNotResurrectTheEntry() async {
        let gate = AsyncGate()
        let store = makeStore(
            probe: { _ in
                await gate.wait()
                return .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil))
            },
            pullRequestProbe: { _, _ in .none }
        )
        let task = Task { await store.refresh(directory: "/tmp/repo") }
        let entered = await gate.waitUntilEntered()
        XCTAssertTrue(entered, "the probe must be entered before pruning")

        store.prune(keeping: ["/tmp/other"])
        gate.open()
        await task.value

        XCTAssertNil(store.status(forDirectory: "/tmp/repo"))
    }

    /// The same race during the `gh` probe: the branch was already published
    /// before `gh` ran, so the PR result must not re-insert the pruned entry.
    func testPruneDuringAnInFlightPullRequestProbeDoesNotResurrectTheEntry() async {
        let gate = AsyncGate()
        let store = makeStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil)) },
            pullRequestProbe: { _, _ in
                await gate.wait()
                return .found(WorkspacePullRequest(number: 1, url: nil))
            }
        )
        let task = Task { await store.refresh(directory: "/tmp/repo") }
        let entered = await gate.waitUntilEntered()
        XCTAssertTrue(entered, "the PR probe must be entered before pruning")

        store.prune(keeping: ["/tmp/other"])
        gate.open()
        await task.value

        XCTAssertNil(store.status(forDirectory: "/tmp/repo"))
    }

    /// A cancelled or timed-out `gh` probe is not evidence about the remote:
    /// the cached PR stays and the throttle is not stamped, so the next
    /// refresh asks again instead of suppressing the chip for a minute.
    func testPullRequestNoAnswerKeepsTheCacheAndDoesNotStampTheThrottle() async {
        let clock = ValueBox(Date(timeIntervalSince1970: 1_000))
        let prCalls = ValueBox(0)
        let result = ValueBox<PullRequestProbeResult>(
            .found(WorkspacePullRequest(number: 9, url: nil))
        )
        let store = makeStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil)) },
            pullRequestProbe: { _, _ in
                prCalls.value += 1
                return result.value
            },
            now: { clock.value }
        )
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 1)
        XCTAssertEqual(store.status(forDirectory: "/tmp/repo")?.pullRequest?.number, 9)

        clock.value = clock.value.addingTimeInterval(WorkspaceGitStatusStore.pullRequestRefreshInterval + 1)
        result.value = .noAnswer
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 2)
        XCTAssertEqual(store.status(forDirectory: "/tmp/repo")?.pullRequest?.number, 9,
                       "a cancelled gh probe must not drop the cached PR")

        // No stamp from the no-answer probe: the throttle still measures from
        // the first probe, so the same clock asks again.
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls.value, 3, "a no-answer probe must not start a throttle window")
    }

    // MARK: - Integration against a throwaway repository

    func testProbeReportsTheCheckedOutBranch() async {
        let state = await WorkspaceGitProbeRunner.probe(directory: repository.path)
        guard case .repository(let status) = state else {
            return XCTFail("expected a repository, got \(String(describing: state))")
        }
        XCTAssertEqual(status.branch, "main")
        XCTAssertFalse(status.isDetached)
    }

    func testProbeFollowsABranchSwitch() async throws {
        try await git(["checkout", "-b", "feature/x"], in: repository)
        let state = await WorkspaceGitProbeRunner.probe(directory: repository.path)
        guard case .repository(let status) = state else {
            return XCTFail("expected a repository, got \(String(describing: state))")
        }
        XCTAssertEqual(status.branch, "feature/x")
    }

    func testProbeReportsDetachedHeadAsAShortSHA() async throws {
        try await git(["checkout", "--detach"], in: repository)
        let state = await WorkspaceGitProbeRunner.probe(directory: repository.path)
        guard case .repository(let status) = state else {
            return XCTFail("expected a repository, got \(String(describing: state))")
        }
        XCTAssertTrue(status.isDetached)
        // `rev-parse --short` honours `core.abbrev` and auto-extends in large
        // repositories, so the length is a floor, not a constant.
        XCTAssertGreaterThanOrEqual(status.branch.count, 7)
        XCTAssertTrue(status.branch.allSatisfy { $0.isHexDigit })
    }

    func testProbeOnAPlainDirectoryIsNotARepository() async throws {
        let plain = FileManager.default.temporaryDirectory
            .appendingPathComponent("dynamoe-gitstatus-plain-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: plain, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: plain) }
        let state = await WorkspaceGitProbeRunner.probe(directory: plain.path)
        XCTAssertEqual(state, .notARepository)
    }

    func testProbeOnAMissingDirectoryIsNotARepository() async {
        let missing = "/tmp/dynamoe-gitstatus-missing-\(UUID().uuidString)"
        let state = await WorkspaceGitProbeRunner.probe(directory: missing)
        XCTAssertEqual(state, .notARepository)
    }

    // MARK: - Helpers

    @discardableResult
    private func git(_ arguments: [String], in directory: URL) async throws -> (Int32, String, String) {
        var args = arguments
        if args.first == "commit" {
            args = [
                "-c", "user.name=DynaMoE Tests",
                "-c", "user.email=tests@dynamoe.invalid",
                // A developer with global commit signing would otherwise fail
                // the fixture on a missing key or a pinentry prompt.
                "-c", "commit.gpgsign=false"
            ] + args
        }
        return try await AgentHarness.runProcess(
            executableURL: URL(fileURLWithPath: "/usr/bin/git"),
            arguments: args,
            currentDirectory: directory,
            timeoutSeconds: 60
        )
    }
}

/// A reference box for state the test mutates between calls and the store's
/// sendable closures read. A captured `var` would warn ("mutated after capture
/// by sendable closure") and is not a legal way to share state.
@MainActor
private final class ValueBox<Value> {
    var value: Value

    init(_ value: Value) {
        self.value = value
    }
}

/// A one-shot gate for holding a probe in flight while the test issues a
/// second refresh against the same directory.
@MainActor
private final class AsyncGate {
    private var isOpen = false
    private var entered = false
    private var waiters: [CheckedContinuation<Void, Never>] = []
    private var entryWaiters: [EntryWaiter] = []

    func wait() async {
        entered = true
        let pending = entryWaiters
        entryWaiters.removeAll()
        for waiter in pending { waiter.resume(true) }
        if isOpen { return }
        await withCheckedContinuation { continuation in
            waiters.append(continuation)
        }
    }

    /// Waits until `wait()` has been entered, bounded by `timeout`. Returns
    /// false on timeout so a regression fails the test instead of parking on a
    /// continuation nothing will resume.
    func waitUntilEntered(timeout: Duration = .seconds(5)) async -> Bool {
        if entered { return true }
        return await withCheckedContinuation { continuation in
            let waiter = EntryWaiter(continuation: continuation)
            entryWaiters.append(waiter)
            waiter.timeout = Task { [weak self, weak waiter] in
                try? await Task.sleep(for: timeout)
                guard !Task.isCancelled, let self, let waiter else { return }
                self.timeout(waiter)
            }
        }
    }

    private func timeout(_ waiter: EntryWaiter) {
        entryWaiters.removeAll { $0 === waiter }
        waiter.resume(false)
    }

    func open() {
        isOpen = true
        for waiter in waiters { waiter.resume() }
        waiters.removeAll()
    }
}

@MainActor
private final class EntryWaiter {
    private let continuation: CheckedContinuation<Bool, Never>
    private var finished = false
    var timeout: Task<Void, Never>?

    init(continuation: CheckedContinuation<Bool, Never>) {
        self.continuation = continuation
    }

    func resume(_ value: Bool) {
        guard !finished else { return }
        finished = true
        timeout?.cancel()
        continuation.resume(returning: value)
    }
}

/// Counts `objectWillChange` emissions from the store, mirroring
/// `SessionActivityLogicTests`'s publication counter.
@MainActor
private final class PublicationCounter {
    private(set) var count = 0
    private var token: AnyCancellable?

    init(_ store: WorkspaceGitStatusStore) {
        token = store.objectWillChange.sink { [weak self] _ in
            self?.count += 1
        }
    }
}
