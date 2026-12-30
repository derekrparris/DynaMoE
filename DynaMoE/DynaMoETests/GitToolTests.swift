//
//  GitToolTests.swift
//  DynaMoE
//
//  The git tool contract, pinned without a model. Every process case runs the
//  real tools against a throwaway repository under the temporary directory.
//
//  The first group is the defect this file exists for: `GitController.commit`
//  refused any message CONTAINING `-f` (and the other forbidden flags) because
//  the rail was a plain `String.contains` check, so ordinary English such as
//  `build-for-testing`, `0-failures`, `non-finite` and `trap-free` was
//  rejected. The message is passed to git as ONE `-m` argv element and can
//  never be an option, so the rail now matches whole tokens only.
//

import XCTest
@testable import DynaMoE

@MainActor
final class GitToolTests: XCTestCase {

    private var root: URL!

    override func setUpWithError() throws {
        try super.setUpWithError()
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("GitToolTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let root {
            try? FileManager.default.removeItem(at: root)
        }
        root = nil
        try super.tearDownWithError()
    }

    // MARK: - Fixtures

    @discardableResult
    private func git(_ arguments: [String], in directory: URL) async throws -> (exitCode: Int32, stdout: String, stderr: String) {
        try await AgentHarness.runProcess(
            executableURL: URL(fileURLWithPath: "/usr/bin/git"),
            arguments: arguments,
            currentDirectory: directory,
            timeoutSeconds: 60
        )
    }

    /// A fresh repository with no commits, on branch `main`, with an identity
    /// configured so commits do not depend on a machine-wide git config.
    /// Signing is turned off for the same reason: a developer with global
    /// `commit.gpgsign = true` would otherwise fail every commit here on a
    /// missing key or a pinentry prompt (`WorkspaceGitStatusTests` does the
    /// same).
    private func makeRepo() async throws -> URL {
        let repo = root.appendingPathComponent("repo-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: repo, withIntermediateDirectories: true)
        let initResult = try await git(["init", "-b", "main"], in: repo)
        XCTAssertEqual(initResult.exitCode, 0, initResult.stderr)
        let email = try await git(["config", "user.email", "tests@dynamoe.invalid"], in: repo)
        XCTAssertEqual(email.exitCode, 0, email.stderr)
        let name = try await git(["config", "user.name", "DynaMoE Tests"], in: repo)
        XCTAssertEqual(name.exitCode, 0, name.stderr)
        let signing = try await git(["config", "commit.gpgsign", "false"], in: repo)
        XCTAssertEqual(signing.exitCode, 0, signing.stderr)
        return repo
    }

    private func write(_ text: String, to name: String, in repo: URL) throws {
        try text.write(to: repo.appendingPathComponent(name), atomically: true, encoding: .utf8)
    }

    private func object(in json: String) throws -> [String: Any] {
        let data = try XCTUnwrap(json.data(using: .utf8))
        return try XCTUnwrap(try JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    private func resultObject(in json: String) throws -> [String: Any] {
        let obj = try object(in: json)
        XCTAssertEqual(obj["status"] as? String, "success", "expected a success payload, got: \(json)")
        return try XCTUnwrap(obj["result"] as? [String: Any])
    }

    // MARK: - The commit message rail matches whole tokens only

    /// The exact defect: words that merely CONTAIN `-f` are ordinary prose and
    /// must commit. Each case commits for real and reads the message back.
    func testFlagLikeWordsInACommitMessageAreAccepted() async throws {
        let messages = [
            "build-for-testing: keep the fast path",
            "0-failures: tighten the parser",
            "non-finite and trap-free guards",
            "docs: mention --force-with-lease",
            "no-verify hooks documented"
        ]
        for (index, message) in messages.enumerated() {
            let repo = try await makeRepo()
            try write("let value = \(index)\n", to: "App.swift", in: repo)
            let res = try await GitCommitTool().execute(
                arguments: ["message": message, "stage_all": true],
                workingDirectory: repo,
                maxOutputLength: 4_000
            )
            XCTAssertNil(res.stderr, "\(message) must be accepted, got: \(res.stderr ?? "")")
            XCTAssertTrue(res.resultJSON.contains("committed"), "\(message): \(res.resultJSON)")
            let log = try await git(["log", "-1", "--format=%B"], in: repo)
            XCTAssertEqual(
                log.stdout.trimmingCharacters(in: .whitespacesAndNewlines),
                message,
                "the message must reach the commit verbatim"
            )
        }
    }

    /// Real flags written as standalone tokens are still refused, and nothing
    /// is committed.
    func testStandaloneForbiddenFlagInACommitMessageIsRefused() async throws {
        let cases: [(String, String)] = [
            ("fix: bypass checks --no-verify", "--no-verify"),
            ("use -f to force it", "-f"),
            ("run --amend next", "--amend"),
            ("(--force)", "--force"),
            ("--reset-author", "--reset-author"),
            ("reset --hard", "--hard"),
            ("line one\n--no-verify\nline three", "--no-verify")
        ]
        for (message, flag) in cases {
            let repo = try await makeRepo()
            try write("let value = 1\n", to: "App.swift", in: repo)
            let res = try await GitCommitTool().execute(
                arguments: ["message": message, "stage_all": true],
                workingDirectory: repo,
                maxOutputLength: 4_000
            )
            XCTAssertNotNil(res.stderr, "\(message) must be refused")
            XCTAssertTrue(
                res.stderr?.contains("forbidden flag '\(flag)'") == true,
                "expected refusal naming \(flag), got: \(res.stderr ?? "")"
            )
            let count = try await git(["rev-list", "--count", "HEAD"], in: repo)
            XCTAssertNotEqual(count.exitCode, 0, "nothing may be committed when the rail refuses")
        }
    }

    /// Pure matcher: substring occurrences are prose, whole tokens are flags.
    func testTheForbiddenFlagMatcherMatchesWholeTokensOnly() {
        let allowed = [
            "build-for-testing",
            "0-failures",
            "non-finite",
            "trap-free",
            "0 failures",
            "docs: mention --force-with-lease",
            "prefix--force suffix",
            "no-verify hooks documented",
            "fix the -fx option"
        ]
        for message in allowed {
            XCTAssertNil(
                GitController.forbiddenCommitMessageFlag(in: message),
                "'\(message)' must not be refused"
            )
        }
        let refused: [(String, String)] = [
            ("fix: bypass checks --no-verify", "--no-verify"),
            ("use -f now", "-f"),
            ("(--force)", "--force"),
            ("--force=true", "--force"),
            ("line one\n--amend\nline two", "--amend"),
            ("trailing -f.", "-f"),
            ("--hard", "--hard"),
            ("--reset-author", "--reset-author")
        ]
        for (message, flag) in refused {
            XCTAssertEqual(
                GitController.forbiddenCommitMessageFlag(in: message),
                flag,
                "'\(message)' must be refused for \(flag)"
            )
        }
    }

    /// The message is one argv element after `-m`, so a message that starts
    /// with a dash is committed verbatim rather than read as an option.
    func testACommitMessageStartingWithADashIsPassedVerbatim() async throws {
        let repo = try await makeRepo()
        try write("let value = 2\n", to: "App.swift", in: repo)
        let res = try await GitCommitTool().execute(
            arguments: ["message": "- fix typo", "stage_all": true],
            workingDirectory: repo,
            maxOutputLength: 4_000
        )
        XCTAssertNil(res.stderr, res.stderr ?? "")
        let log = try await git(["log", "-1", "--format=%B"], in: repo)
        XCTAssertEqual(log.stdout.trimmingCharacters(in: .whitespacesAndNewlines), "- fix typo")
    }

    func testCommitArgumentsKeepTheMessageInOneArgvElement() {
        XCTAssertEqual(
            GitController.commitArguments(message: "--amend", runScoped: false),
            ["commit", "-m", "--amend"]
        )
        XCTAssertEqual(
            GitController.commitArguments(message: "hello", runScoped: true),
            ["-c", "core.hooksPath=/dev/null", "commit", "-m", "hello"]
        )
    }

    // MARK: - Commit hash parsing

    /// The regex used to require the hash to be the second token, so a root
    /// commit (`[main (root-commit) abc1234]`) and a detached HEAD
    /// (`[detached HEAD abc1234]`) reported "HEAD".
    func testCommitHashParsingHandlesEverySummaryShape() {
        XCTAssertEqual(
            GitController.commitHash(fromCommitOutput: "[main 7a2b9c1] feat: x\n 1 file changed, 1 insertion(+)"),
            "7a2b9c1"
        )
        XCTAssertEqual(
            GitController.commitHash(fromCommitOutput: "[main (root-commit) 7a2b9c1] root"),
            "7a2b9c1"
        )
        XCTAssertEqual(
            GitController.commitHash(fromCommitOutput: "[detached HEAD 7a2b9c1] detached"),
            "7a2b9c1"
        )
        XCTAssertNil(GitController.commitHash(fromCommitOutput: "nothing to commit"))
        XCTAssertNil(GitController.commitHash(fromCommitOutput: "[main not-a-hash] message"))
    }

    /// `]` is legal in a branch name, so git prints `[dead]beef 98e1db8] msg`.
    /// Taking the first `]` after `[` returned the branch fragment (`dead`) or
    /// nothing; the hash is the token before the closing bracket.
    func testCommitHashParsingHandlesABracketInsideTheBranchName() {
        XCTAssertEqual(
            GitController.commitHash(fromCommitOutput: "[dead]beef 98e1db8] msg"),
            "98e1db8"
        )
        XCTAssertEqual(
            GitController.commitHash(fromCommitOutput: "[fix]x dcb8bf9] msg"),
            "dcb8bf9"
        )
        XCTAssertEqual(
            GitController.commitHash(fromCommitOutput: "[feature]123 7a2b9c1] msg"),
            "7a2b9c1"
        )
        XCTAssertEqual(
            GitController.commitHash(fromCommitOutput: "[dead]beef (root-commit) 98e1db8] msg"),
            "98e1db8"
        )
        XCTAssertNil(GitController.commitHash(fromCommitOutput: "[dead]beef not-a-hash] msg"))
    }

    func testCommitHashIsReportedOnABranchWithABracketInItsName() async throws {
        let repo = try await makeRepo()
        try write("let value = 5\n", to: "App.swift", in: repo)
        let add = try await git(["add", "-A"], in: repo)
        XCTAssertEqual(add.exitCode, 0, add.stderr)
        let first = try await git(["commit", "-m", "init"], in: repo)
        XCTAssertEqual(first.exitCode, 0, first.stderr)
        let checkout = try await git(["checkout", "-b", "dead]beef"], in: repo)
        XCTAssertEqual(checkout.exitCode, 0, checkout.stderr)
        try write("let value = 6\n", to: "App.swift", in: repo)
        let res = try await GitCommitTool().execute(
            arguments: ["message": "commit on a bracketed branch", "stage_all": true],
            workingDirectory: repo,
            maxOutputLength: 4_000
        )
        XCTAssertNil(res.stderr, res.stderr ?? "")
        let head = try await git(["rev-parse", "--short", "HEAD"], in: repo)
        let hash = head.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        XCTAssertEqual(try resultObject(in: res.resultJSON)["commit_hash"] as? String, hash)
        XCTAssertNotEqual(try resultObject(in: res.resultJSON)["commit_hash"] as? String, "HEAD")
    }

    func testCommitHashIsReportedForARootCommitAndOnDetachedHead() async throws {
        let repo = try await makeRepo()
        try write("let value = 3\n", to: "App.swift", in: repo)
        let rootCommit = try await GitCommitTool().execute(
            arguments: ["message": "root commit", "stage_all": true],
            workingDirectory: repo,
            maxOutputLength: 4_000
        )
        XCTAssertNil(rootCommit.stderr, rootCommit.stderr ?? "")
        let rootHead = try await git(["rev-parse", "--short", "HEAD"], in: repo)
        let rootHash = rootHead.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        XCTAssertEqual(try resultObject(in: rootCommit.resultJSON)["commit_hash"] as? String, rootHash)
        XCTAssertNotEqual(try resultObject(in: rootCommit.resultJSON)["commit_hash"] as? String, "HEAD")

        let detach = try await git(["checkout", "--detach"], in: repo)
        XCTAssertEqual(detach.exitCode, 0, detach.stderr)
        try write("let value = 4\n", to: "App.swift", in: repo)
        let detachedCommit = try await GitCommitTool().execute(
            arguments: ["message": "detached commit", "stage_all": true],
            workingDirectory: repo,
            maxOutputLength: 4_000
        )
        XCTAssertNil(detachedCommit.stderr, detachedCommit.stderr ?? "")
        let detachedHead = try await git(["rev-parse", "--short", "HEAD"], in: repo)
        let detachedHash = detachedHead.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        XCTAssertEqual(try resultObject(in: detachedCommit.resultJSON)["commit_hash"] as? String, detachedHash)
        XCTAssertNotEqual(try resultObject(in: detachedCommit.resultJSON)["commit_hash"] as? String, "HEAD")
    }

    // MARK: - git_diff

    /// The model-facing output is the result JSON (the record stores
    /// `renderToolResultForModel(json)`), so the diff text must be in the
    /// payload, not only on the discarded `stdout` channel.
    func testGitDiffPayloadCarriesTheDiffText() async throws {
        let repo = try await makeRepo()
        try write("struct App { let name = \"DynaMoE\" }\n", to: "App.swift", in: repo)
        let add = try await git(["add", "App.swift"], in: repo)
        XCTAssertEqual(add.exitCode, 0, add.stderr)

        let res = try await GitDiffTool().execute(
            arguments: ["staged": true],
            workingDirectory: repo,
            maxOutputLength: 4_000
        )
        XCTAssertNil(res.stderr, res.stderr ?? "")
        XCTAssertTrue(res.resultJSON.contains("+struct App"), res.resultJSON)
        XCTAssertTrue(
            AgentHarness.renderToolResultForModel(res.resultJSON).contains("+struct App"),
            "the rendered tool result the model sees must carry the diff"
        )
        let payload = try resultObject(in: res.resultJSON)
        XCTAssertNil(payload["target_path"] as? String)
        XCTAssertTrue(payload["target_path"] is NSNull, "an absent target_path must be JSON null")
    }

    func testGitDiffRejectsAnOptionAsTarget() async throws {
        let repo = try await makeRepo()
        try write("let value = 1\n", to: "App.swift", in: repo)
        let target = repo.appendingPathComponent("pwn.txt").path
        let res = try await GitDiffTool().execute(
            arguments: ["target": "--output=\(target)"],
            workingDirectory: repo,
            maxOutputLength: 4_000
        )
        XCTAssertTrue(res.stderr?.contains("not an option") == true, res.stderr ?? "")
        XCTAssertFalse(FileManager.default.fileExists(atPath: target))
    }

    // MARK: - git_status

    func testGitStatusOnARepositoryWithNoCommitsNamesTheBranch() async throws {
        let repo = try await makeRepo()
        try write("let value = 1\n", to: "App.swift", in: repo)

        let res = try await GitStatusTool().execute(
            arguments: [:],
            workingDirectory: repo,
            maxOutputLength: 4_000
        )
        XCTAssertNil(res.stderr, res.stderr ?? "")
        let payload = try resultObject(in: res.resultJSON)
        XCTAssertEqual(payload["branch"] as? String, "main", "got: \(res.resultJSON)")
        XCTAssertEqual(payload["has_commits"] as? Bool, false)
        XCTAssertEqual(payload["is_detached"] as? Bool, false)
        XCTAssertTrue(payload["upstream"] is NSNull, "an absent upstream must be JSON null")
        XCTAssertEqual(payload["untracked_count"] as? Int, 1)
    }

    func testGitStatusReportsUpstreamAheadCountAndDetachedHead() async throws {
        let repo = try await makeRepo()
        let remote = root.appendingPathComponent("remote-\(UUID().uuidString).git", isDirectory: true)
        let bare = try await git(["init", "--bare", remote.path], in: root)
        XCTAssertEqual(bare.exitCode, 0, bare.stderr)
        try write("let value = 1\n", to: "App.swift", in: repo)
        let add = try await git(["add", "-A"], in: repo)
        XCTAssertEqual(add.exitCode, 0, add.stderr)
        let commit = try await git(["commit", "-m", "init"], in: repo)
        XCTAssertEqual(commit.exitCode, 0, commit.stderr)
        let remoteAdd = try await git(["remote", "add", "origin", remote.path], in: repo)
        XCTAssertEqual(remoteAdd.exitCode, 0, remoteAdd.stderr)
        let push = try await git(["push", "-u", "origin", "main"], in: repo)
        XCTAssertEqual(push.exitCode, 0, push.stderr)

        try write("let value = 2\n", to: "App.swift", in: repo)
        let secondAdd = try await git(["add", "-A"], in: repo)
        XCTAssertEqual(secondAdd.exitCode, 0, secondAdd.stderr)
        let secondCommit = try await git(["commit", "-m", "second"], in: repo)
        XCTAssertEqual(secondCommit.exitCode, 0, secondCommit.stderr)

        let tracked = try await GitStatusTool().execute(
            arguments: [:],
            workingDirectory: repo,
            maxOutputLength: 4_000
        )
        XCTAssertNil(tracked.stderr, tracked.stderr ?? "")
        let trackedPayload = try resultObject(in: tracked.resultJSON)
        XCTAssertEqual(trackedPayload["branch"] as? String, "main")
        XCTAssertEqual(trackedPayload["upstream"] as? String, "origin/main")
        XCTAssertEqual(trackedPayload["ahead"] as? Int, 1)
        XCTAssertEqual(trackedPayload["behind"] as? Int, 0)
        XCTAssertEqual(trackedPayload["is_detached"] as? Bool, false)
        XCTAssertEqual(trackedPayload["has_commits"] as? Bool, true)

        let detach = try await git(["checkout", "--detach"], in: repo)
        XCTAssertEqual(detach.exitCode, 0, detach.stderr)
        let detached = try await GitStatusTool().execute(
            arguments: [:],
            workingDirectory: repo,
            maxOutputLength: 4_000
        )
        XCTAssertNil(detached.stderr, detached.stderr ?? "")
        let detachedPayload = try resultObject(in: detached.resultJSON)
        XCTAssertEqual(detachedPayload["branch"] as? String, "HEAD")
        XCTAssertEqual(detachedPayload["is_detached"] as? Bool, true)
        XCTAssertEqual(detachedPayload["has_commits"] as? Bool, true)
    }
}
