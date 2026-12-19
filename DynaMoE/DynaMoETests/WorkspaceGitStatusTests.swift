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
        XCTAssertEqual(WorkspaceGitProbe.interpretSymbolicRef(exitCode: 124, stdout: ""), .notARepository)
        XCTAssertEqual(WorkspaceGitProbe.interpretSymbolicRef(exitCode: 130, stdout: ""), .notARepository)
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

    // MARK: - Store

    private func makeStore(
        probe: @escaping WorkspaceGitStatusStore.Probe,
        pullRequestProbe: @escaping WorkspaceGitStatusStore.PullRequestProbe,
        now: @escaping () -> Date = { Date() }
    ) -> WorkspaceGitStatusStore {
        WorkspaceGitStatusStore(probe: probe, pullRequestProbe: pullRequestProbe, now: now)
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
        var branch = "feature/a"
        let store = makeStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: branch, isDetached: false, pullRequest: nil)) },
            pullRequestProbe: { _, b in
                b == "feature/a"
                    ? .found(WorkspacePullRequest(number: 1, url: nil))
                    : .none
            }
        )
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(store.status(forDirectory: "/tmp/repo")?.pullRequest?.number, 1)

        branch = "feature/b"
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(store.status(forDirectory: "/tmp/repo")?.branch, "feature/b")
        XCTAssertNil(store.status(forDirectory: "/tmp/repo")?.pullRequest)
    }

    func testFailedPullRequestProbeKeepsTheLastKnownValue() async {
        var result: PullRequestProbeResult = .found(WorkspacePullRequest(number: 9, url: nil))
        let store = makeStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil)) },
            pullRequestProbe: { _, _ in result }
        )
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(store.status(forDirectory: "/tmp/repo")?.pullRequest?.number, 9)

        result = .failed
        await store.refresh(directory: "/tmp/repo", forcePullRequest: true)
        XCTAssertEqual(store.status(forDirectory: "/tmp/repo")?.pullRequest?.number, 9,
                       "a transient gh failure must not flicker the chip off")
    }

    func testPullRequestProbeIsThrottledWithinTheInterval() async {
        var clock = Date(timeIntervalSince1970: 1_000)
        var prCalls = 0
        let store = makeStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: "main", isDetached: false, pullRequest: nil)) },
            pullRequestProbe: { _, _ in
                prCalls += 1
                return .none
            },
            now: { clock }
        )
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls, 1)

        clock = clock.addingTimeInterval(10)
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls, 1, "within the interval the PR probe is not re-asked")

        clock = clock.addingTimeInterval(WorkspaceGitStatusStore.pullRequestRefreshInterval)
        await store.refresh(directory: "/tmp/repo")
        XCTAssertEqual(prCalls, 2, "past the interval the PR probe runs again")

        await store.refresh(directory: "/tmp/repo", forcePullRequest: true)
        XCTAssertEqual(prCalls, 3, "force skips the throttle")
    }

    func testDetachedHeadSkipsThePullRequestProbe() async {
        var prCalls = 0
        let store = makeStore(
            probe: { _ in .repository(WorkspaceGitStatus(branch: "abc1234", isDetached: true, pullRequest: nil)) },
            pullRequestProbe: { _, _ in
                prCalls += 1
                return .none
            }
        )
        await store.refresh(directory: "/tmp/repo", forcePullRequest: true)
        XCTAssertEqual(prCalls, 0)
        XCTAssertEqual(store.status(forDirectory: "/tmp/repo")?.isDetached, true)
    }

    // MARK: - Integration against a throwaway repository

    func testProbeReportsTheCheckedOutBranch() async {
        let state = await WorkspaceGitProbeRunner.probe(directory: repository.path)
        guard case .repository(let status) = state else {
            return XCTFail("expected a repository, got \(state)")
        }
        XCTAssertEqual(status.branch, "main")
        XCTAssertFalse(status.isDetached)
    }

    func testProbeFollowsABranchSwitch() async throws {
        try await git(["checkout", "-b", "feature/x"], in: repository)
        let state = await WorkspaceGitProbeRunner.probe(directory: repository.path)
        guard case .repository(let status) = state else {
            return XCTFail("expected a repository, got \(state)")
        }
        XCTAssertEqual(status.branch, "feature/x")
    }

    func testProbeReportsDetachedHeadAsAShortSHA() async throws {
        try await git(["checkout", "--detach"], in: repository)
        let state = await WorkspaceGitProbeRunner.probe(directory: repository.path)
        guard case .repository(let status) = state else {
            return XCTFail("expected a repository, got \(state)")
        }
        XCTAssertTrue(status.isDetached)
        XCTAssertEqual(status.branch.count, 7, "rev-parse --short gives a 7-char SHA here")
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
            args = ["-c", "user.name=DynaMoE Tests", "-c", "user.email=tests@dynamoe.invalid"] + args
        }
        return try await AgentHarness.runProcess(
            executableURL: URL(fileURLWithPath: "/usr/bin/git"),
            arguments: args,
            currentDirectory: directory,
            timeoutSeconds: 60
        )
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
