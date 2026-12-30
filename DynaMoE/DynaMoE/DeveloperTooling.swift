//
//  DeveloperTooling.swift
//  DynaMoE
//
//  Option 3: Deep Developer Tooling (Native Git & SourceKit-LSP)
//  Direct, syntax-aware code intelligence, version control, and self-healing compiler feedback.
//

import Foundation

// MARK: - Git Controller & Models

public struct GitStatusFile: Codable, Sendable {
    public let path: String
    public let statusCode: String
    public let isStaged: Bool
    public let isUntracked: Bool
    public let description: String
}

public struct GitStatusResult: Codable, Sendable {
    public let branch: String
    public let upstream: String?
    public let aheadCount: Int
    public let behindCount: Int
    public let stagedFiles: [GitStatusFile]
    public let unstagedFiles: [GitStatusFile]
    public let untrackedFiles: [GitStatusFile]
    public let hasChanges: Bool
    /// True when HEAD is detached (`## HEAD (no branch)`), so `branch` is "HEAD".
    public let isDetached: Bool
    /// False in a repository with no commits yet (`## No commits yet on main`).
    public let hasCommits: Bool
    public let rawOutput: String
    public let summary: String
}

public struct GitDiffResult: Codable, Sendable {
    public let diff: String
    public let targetPath: String?
    public let isStaged: Bool
    public let lineCount: Int
    public let isTruncated: Bool
    public let summary: String
}

public struct GitCommitResult: Codable, Sendable {
    public let commitHash: String
    public let branch: String
    public let message: String
    public let summary: String
}

public final class GitController {
    public static let shared = GitController()

    private let gitURL = URL(fileURLWithPath: "/usr/bin/git")

    private init() {}

    /// The curated tool environment with every `GIT_*` variable removed.
    ///
    /// An inherited `GIT_DIR` / `GIT_WORK_TREE` redirects a "git in this
    /// directory" call into another repository entirely. The worktree apply
    /// path already strips them; the commit tool did not, so a cardless
    /// `git_commit` inside a run's sandbox could stage and commit into the
    /// operator's checkout. Every git child this controller spawns gets this.
    /// `GIT_AUTHOR_*` / `GIT_COMMITTER_*` are not a redirection and are
    /// deliberately supplied by the run-scoped environment, so a run's commit
    /// carries the operator's identity instead of failing with none. Stripping
    /// them here undid that on every call.
    static func gitEnvironment() -> [String: String] {
        let identityKeys: Set<String> = [
            "GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL",
            "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL"
        ]
        var environment = ControlledProcessRunner.toolEnvironment(
            scoped: AgentHarness.executingInRunScope,
            unreviewed: AgentHarness.executingUnreviewedToolCall
        )
        for key in environment.keys where key.hasPrefix("GIT_") && !identityKeys.contains(key) {
            environment.removeValue(forKey: key)
        }
        // A cardless `git_status` / `git_diff` must not take the index lock to
        // refresh stat data. Optional locks exist to speed up the NEXT git
        // command, and a read tool in a background run has no business making
        // the operator's own git invocations wait on that rewrite.
        environment["GIT_OPTIONAL_LOCKS"] = "0"
        return environment
    }

    // MARK: - Commit Message Safety Rail

    /// Flags that must never appear as a standalone token in a commit message.
    ///
    /// The message reaches git as ONE `-m` argv element (`["commit", "-m",
    /// cleanMessage]`, spawned with `Process`, never a shell), so git can never
    /// read it as an option. This list is defense in depth for a future change
    /// that interpolates the message into a command line, and it must match
    /// whole tokens: a plain substring check refused ordinary English such as
    /// `build-for-testing`, `0-failures`, `non-finite` and `trap-free` because
    /// every one of them contains `-f`.
    static let forbiddenCommitMessageFlags: [String] = [
        "--no-verify", "--amend", "--force", "--reset-author", "--hard", "-f"
    ]

    /// The first forbidden flag that appears as a WHOLE token in `message`, or nil.
    ///
    /// The boundaries are one character on each side that is neither a word
    /// character nor `-`, so `-f` inside `build-for-testing` / `0-failures` /
    /// `non-finite` / `trap-free` does not match and `--force` inside
    /// `--force-with-lease` does not either, while `fix: -f`, `(--force)`,
    /// `--force=true`, `trailing -f.` and a line that starts with `--no-verify` do.
    static func forbiddenCommitMessageFlag(in message: String) -> String? {
        for flag in forbiddenCommitMessageFlags {
            let escaped = NSRegularExpression.escapedPattern(for: flag)
            let pattern = "(?<![\\w-])\(escaped)(?![\\w-])"
            if message.range(of: pattern, options: .regularExpression) != nil {
                return flag
            }
        }
        return nil
    }

    /// The argv for the commit itself. The message is ONE argv element after
    /// `-m`, so git can never read it as an option; the run-scoped hook
    /// suppression is a config override placed before the subcommand.
    static func commitArguments(message: String, runScoped: Bool) -> [String] {
        var args: [String] = []
        if runScoped {
            args.append(contentsOf: ["-c", "core.hooksPath=/dev/null"])
        }
        args.append(contentsOf: ["commit", "-m", message])
        return args
    }

    /// The short hash git prints inside the brackets of its commit summary.
    ///
    /// Every form ends with the hash as the last whitespace-separated token:
    /// `[main 7a2b9c1] message`, `[main (root-commit) 7a2b9c1] message` (the
    /// first commit of a repository) and `[detached HEAD 7a2b9c1] message`. The
    /// old regex required the hash to be the second token, so the root-commit
    /// and detached-HEAD forms matched nothing and the result reported "HEAD".
    ///
    /// The closing bracket is the first `]` AFTER the branch token, not the
    /// first `]` on the line: `]` is legal in a branch name (`dead]beef` prints
    /// `[dead]beef 98e1db8] message`), while a space is not, so the first
    /// whitespace after `[` always ends the branch token. A detached HEAD
    /// (`[detached HEAD 7a2b9c1]`) is the one multi-word form, and the first
    /// `]` after its first space is still the closing bracket.
    static func commitHash(fromCommitOutput output: String) -> String? {
        guard let firstLine = output.components(separatedBy: "\n").first,
              let open = firstLine.firstIndex(of: "[") else { return nil }
        let afterOpen = firstLine.index(after: open)
        guard let branchEnd = firstLine[afterOpen...].firstIndex(where: { $0 == " " || $0 == "\t" }),
              branchEnd > afterOpen,
              let close = firstLine[branchEnd...].firstIndex(of: "]") else { return nil }
        let inner = firstLine[firstLine.index(after: branchEnd)..<close]
        guard let last = inner.split(whereSeparator: { $0 == " " || $0 == "\t" }).last else { return nil }
        let candidate = String(last)
        // ASCII hex only: Character.isHexDigit also accepts fullwidth digits
        // (`１２３`, `Ａ`), which no git hash contains.
        guard !candidate.isEmpty,
              candidate.count <= 64,
              candidate.allSatisfy({ $0.isASCII && $0.isHexDigit }) else { return nil }
        return candidate
    }

    // MARK: - Git Status

    public func status(workingDirectory: URL) async throws -> GitStatusResult {
        let (exitCode, stdout, stderr) = try await AgentHarness.runProcess(
            executableURL: gitURL,
            arguments: ["status", "--porcelain=v1", "-b"],
            currentDirectory: workingDirectory,
            timeoutSeconds: 30,
            environment: Self.gitEnvironment()
        )

        guard exitCode == 0 else {
            throw NSError(
                domain: "GitController",
                code: Int(exitCode),
                userInfo: [NSLocalizedDescriptionKey: "Git status failed: \(stderr.trimmingCharacters(in: .whitespacesAndNewlines))"]
            )
        }

        var branchName = "HEAD"
        var upstreamName: String? = nil
        var ahead = 0
        var behind = 0
        var isDetached = false
        var hasCommits = true
        var staged: [GitStatusFile] = []
        var unstaged: [GitStatusFile] = []
        var untracked: [GitStatusFile] = []

        let lines = stdout.components(separatedBy: "\n").filter { !$0.isEmpty }

        for line in lines {
            if line.hasPrefix("## ") {
                // Parse branch line, e.g. "## main...origin/main [ahead 1, behind 2]"
                // or "## No commits yet on main" (older git: "## Initial commit on main")
                // or "## HEAD (no branch)" when detached.
                var branchSpec = String(line.dropFirst(3)).trimmingCharacters(in: .whitespacesAndNewlines)
                // Before the first commit git prints the whole sentence, and
                // reporting it as the branch name made git_status say
                // "On branch No commits yet on main". The branch is the tail.
                for prefix in ["No commits yet on ", "Initial commit on "] where branchSpec.hasPrefix(prefix) {
                    branchSpec = String(branchSpec.dropFirst(prefix.count))
                    hasCommits = false
                    break
                }
                if branchSpec == "HEAD (no branch)" {
                    branchName = "HEAD"
                    isDetached = true
                    continue
                }
                if branchSpec.contains("...") {
                    let parts = branchSpec.components(separatedBy: "...")
                    branchName = parts[0]
                    let remainder = parts.count > 1 ? parts[1] : ""
                    if remainder.contains(" ") {
                        let upParts = remainder.components(separatedBy: " ")
                        upstreamName = upParts[0]
                        if remainder.contains("ahead") {
                            let match = remainder.range(of: #"ahead (\d+)"#, options: .regularExpression)
                            if let match = match {
                                let sub = String(remainder[match])
                                ahead = Int(sub.components(separatedBy: " ").last ?? "0") ?? 0
                            }
                        }
                        if remainder.contains("behind") {
                            let match = remainder.range(of: #"behind (\d+)"#, options: .regularExpression)
                            if let match = match {
                                let sub = String(remainder[match])
                                behind = Int(sub.components(separatedBy: " ").last ?? "0") ?? 0
                            }
                        }
                    } else {
                        upstreamName = remainder
                    }
                } else {
                    branchName = branchSpec
                }
                continue
            }

            guard line.count >= 3 else { continue }
            let indexCode = line.prefix(1)
            let workTreeCode = line.dropFirst(1).prefix(1)
            let filePath = String(line.dropFirst(3)).trimmingCharacters(in: .whitespaces)

            if indexCode == "?" && workTreeCode == "?" {
                let file = GitStatusFile(path: filePath, statusCode: "??", isStaged: false, isUntracked: true, description: "Untracked")
                untracked.append(file)
            } else {
                if indexCode != " " && indexCode != "?" {
                    let desc = describeStatusCode(String(indexCode))
                    staged.append(GitStatusFile(path: filePath, statusCode: String(indexCode), isStaged: true, isUntracked: false, description: "Staged \(desc)"))
                }
                if workTreeCode != " " && workTreeCode != "?" {
                    let desc = describeStatusCode(String(workTreeCode))
                    unstaged.append(GitStatusFile(path: filePath, statusCode: String(workTreeCode), isStaged: false, isUntracked: false, description: "Unstaged \(desc)"))
                }
            }
        }

        let hasChanges = !staged.isEmpty || !unstaged.isEmpty || !untracked.isEmpty
        var summaryLines = [
            "On branch \(branchName)" + (upstreamName != nil ? " (tracking \(upstreamName!))" : ""),
            "Ahead: \(ahead), Behind: \(behind)"
        ]
        if staged.isEmpty && unstaged.isEmpty && untracked.isEmpty {
            summaryLines.append("Working tree clean (no staged or unstaged changes).")
        } else {
            summaryLines.append("Changes: \(staged.count) staged, \(unstaged.count) unstaged, \(untracked.count) untracked.")
        }

        return GitStatusResult(
            branch: branchName,
            upstream: upstreamName,
            aheadCount: ahead,
            behindCount: behind,
            stagedFiles: staged,
            unstagedFiles: unstaged,
            untrackedFiles: untracked,
            hasChanges: hasChanges,
            isDetached: isDetached,
            hasCommits: hasCommits,
            rawOutput: stdout,
            summary: summaryLines.joined(separator: "\n")
        )
    }

    private func describeStatusCode(_ code: String) -> String {
        switch code {
        case "M": return "modified"
        case "A": return "added"
        case "D": return "deleted"
        case "R": return "renamed"
        case "C": return "copied"
        case "U": return "updated but unmerged"
        default: return code
        }
    }

    // MARK: - Git Diff

    public func diff(
        workingDirectory: URL,
        path: String? = nil,
        staged: Bool = false,
        target: String? = nil,
        maxLines: Int = 500
    ) async throws -> GitDiffResult {
        // `--no-ext-diff --no-textconv`: a repository's own `.git/config` can
        // name a `diff.external` command (or a textconv driver), and this tool
        // is cardless in auto mode and in Plan Mode — running an arbitrary
        // configured program from it would be a cardless execution.
        var args = ["diff", "--no-ext-diff", "--no-textconv", "--no-color"]
        if staged {
            args.append("--staged")
        }
        if let rawTarget = target?.trimmingCharacters(in: .whitespacesAndNewlines), !rawTarget.isEmpty {
            // A target is a commit or branch, never an option. `--output=<path>`
            // here would write any user-writable file on the Mac, cardless.
            guard !rawTarget.hasPrefix("-") else {
                throw NSError(
                    domain: "GitController",
                    code: 400,
                    userInfo: [NSLocalizedDescriptionKey: "Safety Rail: 'target' must be a commit or branch name, not an option ('\(rawTarget)')."]
                )
            }
            args.append(rawTarget)
        }
        if let path = path, !path.isEmpty {
            args.append("--")
            args.append(path)
        }

        let (exitCode, stdout, stderr) = try await AgentHarness.runProcess(
            executableURL: gitURL,
            arguments: args,
            currentDirectory: workingDirectory,
            timeoutSeconds: 30,
            environment: Self.gitEnvironment()
        )

        guard exitCode == 0 else {
            throw NSError(
                domain: "GitController",
                code: Int(exitCode),
                userInfo: [NSLocalizedDescriptionKey: "Git diff failed: \(stderr.trimmingCharacters(in: .whitespacesAndNewlines))"]
            )
        }

        let lines = stdout.components(separatedBy: "\n")
        let isTruncated = lines.count > maxLines
        let diffSnippet = isTruncated ? lines.prefix(maxLines).joined(separator: "\n") + "\n\n... [Diff truncated at \(maxLines) lines]" : stdout

        let targetLabel = path ?? (staged ? "staged changes" : "working tree")
        let summary = lines.isEmpty || stdout.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? "No diff detected for \(targetLabel)."
            : "Diff for \(targetLabel): \(lines.count) lines."

        return GitDiffResult(
            diff: diffSnippet,
            targetPath: path,
            isStaged: staged,
            lineCount: lines.count,
            isTruncated: isTruncated,
            summary: summary
        )
    }

    // MARK: - Git Commit

    public func commit(
        workingDirectory: URL,
        message: String,
        stageAll: Bool = false,
        paths: [String]? = nil
    ) async throws -> GitCommitResult {
        let cleanMessage = message.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanMessage.isEmpty else {
            throw NSError(
                domain: "GitController",
                code: 400,
                userInfo: [NSLocalizedDescriptionKey: "Safety Rail: Commit message cannot be empty."]
            )
        }

        // Safety Rail: Reject dangerous flags that appear as standalone tokens in
        // the commit message. The message is passed to git as a single `-m` argv
        // element and is never read as an option, so this rail must not refuse
        // words that merely contain a flag (`build-for-testing`, `0-failures`).
        if let flag = Self.forbiddenCommitMessageFlag(in: cleanMessage) {
            throw NSError(
                domain: "GitController",
                code: 403,
                userInfo: [NSLocalizedDescriptionKey: "Safety Rail: Commit message contains forbidden flag '\(flag)' as a standalone token. The message is passed to git with -m and is never interpreted as an option; reword so '\(flag)' is not a standalone word."]
            )
        }

        // 1. Stage requested files if specified
        if let paths = paths, !paths.isEmpty {
            var addArgs = ["add", "--"]
            addArgs.append(contentsOf: paths)
            let (addCode, _, addErr) = try await AgentHarness.runProcess(
                executableURL: gitURL,
                arguments: addArgs,
                currentDirectory: workingDirectory,
                timeoutSeconds: 30,
                environment: Self.gitEnvironment()
            )
            guard addCode == 0 else {
                throw NSError(
                    domain: "GitController",
                    code: Int(addCode),
                    userInfo: [NSLocalizedDescriptionKey: "Git add failed: \(addErr.trimmingCharacters(in: .whitespacesAndNewlines))"]
                )
            }
        } else if stageAll {
            let (addCode, _, addErr) = try await AgentHarness.runProcess(
                executableURL: gitURL,
                arguments: ["add", "-A"],
                currentDirectory: workingDirectory,
                timeoutSeconds: 30,
                environment: Self.gitEnvironment()
            )
            guard addCode == 0 else {
                throw NSError(
                    domain: "GitController",
                    code: Int(addCode),
                    userInfo: [NSLocalizedDescriptionKey: "Git add -A failed: \(addErr.trimmingCharacters(in: .whitespacesAndNewlines))"]
                )
            }
        }

        // 2. Verify that staged changes exist
        let statusRes = try await status(workingDirectory: workingDirectory)
        guard !statusRes.stagedFiles.isEmpty else {
            throw NSError(
                domain: "GitController",
                code: 400,
                userInfo: [NSLocalizedDescriptionKey: "Safety Rail: No changes are staged to commit. Set 'stage_all: true' or specify 'paths' to stage files before committing."]
            )
        }

        // 3. Create the commit
        //
        // No hooks inside a subagent run: a repository's `pre-commit` (or a
        // `core.hooksPath` pointing into the tree, `.husky` and `.githooks` do)
        // is arbitrary shell, and in an isolated writer both `file_write` in
        // the worktree and this commit are cardless — so a hook would be a
        // cardless execution channel around `shell_run`'s per-call card. The
        // operator's own commits keep their hooks.
        let commitArgs = Self.commitArguments(
            message: cleanMessage,
            runScoped: AgentHarness.executingInRunScope
        )
        let (commitCode, commitOut, commitErr) = try await AgentHarness.runProcess(
            executableURL: gitURL,
            arguments: commitArgs,
            currentDirectory: workingDirectory,
            timeoutSeconds: 30,
            environment: Self.gitEnvironment()
        )

        guard commitCode == 0 else {
            throw NSError(
                domain: "GitController",
                code: Int(commitCode),
                userInfo: [NSLocalizedDescriptionKey: "Git commit failed: \(commitErr.trimmingCharacters(in: .whitespacesAndNewlines))"]
            )
        }

        // Parse the short commit hash from git's summary line; every shape ends
        // with the hash as the last token inside the brackets (see
        // commitHash(fromCommitOutput:)). The old regex required it to be the
        // second token, so a root commit or a detached HEAD reported "HEAD".
        let hash = Self.commitHash(fromCommitOutput: commitOut) ?? "HEAD"

        let summary = "Committed [\(hash)] on \(statusRes.branch): \(cleanMessage)"
        return GitCommitResult(
            commitHash: hash,
            branch: statusRes.branch,
            message: cleanMessage,
            summary: summary
        )
    }
}

// MARK: - Symbol Intelligence Engine & Models

public struct SymbolDefinition: Codable, Sendable {
    public let name: String
    public let kind: String
    public let filePath: String
    public let line: Int
    public let column: Int
    public let signature: String
    public let snippet: String
}

public struct SymbolReference: Codable, Sendable {
    public let name: String
    public let filePath: String
    public let line: Int
    public let column: Int
    public let lineContent: String
    public let isCallSite: Bool
}

public final class SymbolIntelligenceEngine {
    public static let shared = SymbolIntelligenceEngine()

    private init() {}

    private let supportedExtensions = ["swift", "metal", "h", "hpp", "c", "cpp", "m", "mm", "rs", "py"]

    // MARK: - Find Symbol Definition

    public func findDefinition(
        symbolName: String,
        inDirectory directory: URL,
        filterPath: String? = nil,
        maxResults: Int = 10
    ) async -> [SymbolDefinition] {
        let cleanSymbol = symbolName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanSymbol.isEmpty else { return [] }

        var results: [SymbolDefinition] = []

        // Compile regex pattern for definitions
        // Matches: class, struct, enum, protocol, actor, typealias, func, let, var, kernel, vertex, fragment, typedef
        let escaped = NSRegularExpression.escapedPattern(for: cleanSymbol)
        let pattern = #"(?m)^[\t ]*(?:(?:public|private|fileprivate|internal|open|final|static|class|mutating|override|lazy|weak|async|kernel|vertex|fragment|typedef)\s+)*(class|struct|enum|protocol|actor|typealias|func|var|let|kernel|vertex|fragment)\s+\b\#(escaped)\b"#

        guard let regex = try? NSRegularExpression(pattern: pattern, options: []) else {
            return []
        }

        let fileManager = FileManager.default
        let baseDir = filterPath != nil ? URL(fileURLWithPath: filterPath!, relativeTo: directory) : directory

        var isDir: ObjCBool = false
        if !fileManager.fileExists(atPath: baseDir.path, isDirectory: &isDir) {
            return []
        }

        let filesToScan: [URL]
        if !isDir.boolValue {
            filesToScan = [baseDir]
        } else {
            filesToScan = enumerateSourceFiles(in: baseDir)
        }

        for fileURL in filesToScan {
            guard let content = try? String(contentsOf: fileURL, encoding: .utf8) else { continue }
            let nsContent = content as NSString
            let fullRange = NSRange(location: 0, length: nsContent.length)

            let matches = regex.matches(in: content, options: [], range: fullRange)
            for m in matches {
                guard m.range.location != NSNotFound else { continue }

                // Determine line and column
                let prefix = nsContent.substring(to: m.range.location)
                let linesBefore = prefix.components(separatedBy: "\n")
                let lineNum = linesBefore.count
                let colNum = (linesBefore.last?.count ?? 0) + 1

                var kind = "symbol"
                if m.numberOfRanges > 1 && m.range(at: 1).location != NSNotFound {
                    kind = nsContent.substring(with: m.range(at: 1))
                }

                let lineRange = nsContent.lineRange(for: m.range)
                let lineContent = nsContent.substring(with: lineRange).trimmingCharacters(in: .newlines)

                // Build context snippet (up to 3 surrounding lines)
                let allLines = content.components(separatedBy: "\n")
                let startIdx = max(0, lineNum - 1)
                let endIdx = min(allLines.count - 1, lineNum + 2)
                let snippet = allLines[startIdx...endIdx].joined(separator: "\n")

                results.append(SymbolDefinition(
                    name: cleanSymbol,
                    kind: kind,
                    filePath: fileURL.path,
                    line: lineNum,
                    column: colNum,
                    signature: lineContent,
                    snippet: snippet
                ))

                if results.count >= maxResults { return results }
            }
        }

        return results
    }

    // MARK: - Find Symbol References

    public func findReferences(
        symbolName: String,
        inDirectory directory: URL,
        filterPath: String? = nil,
        maxResults: Int = 30
    ) async -> [SymbolReference] {
        let cleanSymbol = symbolName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanSymbol.isEmpty else { return [] }

        var results: [SymbolReference] = []

        let escaped = NSRegularExpression.escapedPattern(for: cleanSymbol)
        let pattern = #"\b\#(escaped)\b"#

        guard let regex = try? NSRegularExpression(pattern: pattern, options: []) else {
            return []
        }

        let fileManager = FileManager.default
        let baseDir = filterPath != nil ? URL(fileURLWithPath: filterPath!, relativeTo: directory) : directory

        var isDir: ObjCBool = false
        if !fileManager.fileExists(atPath: baseDir.path, isDirectory: &isDir) {
            return []
        }

        let filesToScan: [URL]
        if !isDir.boolValue {
            filesToScan = [baseDir]
        } else {
            filesToScan = enumerateSourceFiles(in: baseDir)
        }

        for fileURL in filesToScan {
            guard let content = try? String(contentsOf: fileURL, encoding: .utf8) else { continue }
            let lines = content.components(separatedBy: "\n")

            for (idx, line) in lines.enumerated() {
                let nsLine = line as NSString
                let matches = regex.matches(in: line, options: [], range: NSRange(location: 0, length: nsLine.length))

                for m in matches {
                    let col = m.range.location + 1
                    let trimmed = line.trimmingCharacters(in: .whitespaces)

                    // Skip import statements
                    if trimmed.hasPrefix("import ") { continue }

                    let isCallSite = line.contains("\(cleanSymbol)(") || line.contains("\(cleanSymbol).")

                    results.append(SymbolReference(
                        name: cleanSymbol,
                        filePath: fileURL.path,
                        line: idx + 1,
                        column: col,
                        lineContent: trimmed,
                        isCallSite: isCallSite
                    ))

                    if results.count >= maxResults { return results }
                }
            }
        }

        return results
    }

    private func enumerateSourceFiles(in directory: URL) -> [URL] {
        var result: [URL] = []
        guard let enumerator = FileManager.default.enumerator(
            at: directory,
            includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey],
            options: [.skipsHiddenFiles, .skipsPackageDescendants]
        ) else { return [] }

        let forbiddenSubstrings = [".build", "DerivedData", ".git", "Pods", "Carthage", ".xcodeproj", ".xcworkspace"]

        for case let url as URL in enumerator {
            let path = url.path
            if forbiddenSubstrings.contains(where: { path.contains($0) }) {
                continue
            }
            // A symlink INSIDE the workspace can point anywhere. Reading one
            // here leaked a file outside it through find_references and
            // find_symbol_definition without ever passing the containment gate
            // the read tools use, so links are skipped: their targets are not
            // the workspace's source.
            let values = try? url.resourceValues(forKeys: [.isSymbolicLinkKey])
            if values?.isSymbolicLink == true { continue }
            if supportedExtensions.contains(url.pathExtension.lowercased()) {
                result.append(url)
            }
        }
        return result
    }
}

// MARK: - Lint & Diagnostics Engine (Self-Healing Loop)

public struct LintDiagnosticItem: Codable, Sendable {
    public let filePath: String
    public let line: Int
    public let column: Int
    public let severity: String // "error", "warning", "note"
    public let message: String
}

public struct LintDiagnosticReport: Codable, Sendable {
    public let filePath: String
    public let hasErrors: Bool
    public let hasWarnings: Bool
    public let diagnostics: [LintDiagnosticItem]
    public let readableSummary: String
    public let selfHealingPrompt: String?
}

public final class LintDiagnosticsEngine {
    public static let shared = LintDiagnosticsEngine()

    private init() {}

    /// Checks the given source file using fast native syntax/type verification.
    public static func checkFile(at fileURL: URL, workingDirectory: URL? = nil) async -> LintDiagnosticReport {
        let ext = fileURL.pathExtension.lowercased()
        let dir = workingDirectory ?? fileURL.deletingLastPathComponent()

        switch ext {
        case "swift":
            return await checkSwiftFile(fileURL: fileURL, workingDirectory: dir)

        case "metal":
            return await checkMetalFile(fileURL: fileURL, workingDirectory: dir)

        case "c", "cpp", "m", "mm", "h", "hpp":
            return await checkClangFile(fileURL: fileURL, workingDirectory: dir)

        default:
            return LintDiagnosticReport(
                filePath: fileURL.path,
                hasErrors: false,
                hasWarnings: false,
                diagnostics: [],
                readableSummary: "Diagnostics not supported for file extension '.\(ext)'.",
                selfHealingPrompt: nil
            )
        }
    }

    // MARK: - Swift Syntax Check (`swiftc -parse`)

    private static func checkSwiftFile(fileURL: URL, workingDirectory: URL) async -> LintDiagnosticReport {
        let xcrunURL = URL(fileURLWithPath: "/usr/bin/xcrun")
        let (exitCode, _, stderr) = (try? await AgentHarness.runProcess(
            executableURL: xcrunURL,
            arguments: ["swiftc", "-parse", fileURL.path],
            currentDirectory: workingDirectory,
            timeoutSeconds: 15
        )) ?? (-1, "", "Failed to execute swiftc")

        let items = parseCompilerStderr(stderr, fallbackPath: fileURL.path)
        let errors = items.filter { $0.severity == "error" }
        let warnings = items.filter { $0.severity == "warning" }

        let hasErrors = exitCode != 0 || !errors.isEmpty
        let hasWarnings = !warnings.isEmpty

        let summary: String
        let selfHealing: String?

        if hasErrors {
            var lines = ["⚠️ Compiler diagnostics detected \(errors.count) error(s) in \(fileURL.lastPathComponent):"]
            for err in errors {
                lines.append("  • Line \(err.line):\(err.column) [error] \(err.message)")
            }
            summary = lines.joined(separator: "\n")
            selfHealing = """
            ⚠️ SELF-HEALING ACTION REQUIRED:
            The file '\(fileURL.lastPathComponent)' failed compilation after your edit:
            \(errors.map { "Line \($0.line):\($0.column) - \($0.message)" }.joined(separator: "\n"))
            Please inspect the error above and invoke file_edit to fix the syntax error immediately.
            """
        } else if hasWarnings {
            summary = "Compiled with \(warnings.count) warning(s) in \(fileURL.lastPathComponent)."
            selfHealing = nil
        } else {
            summary = "Syntax check passed cleanly (0 errors, 0 warnings)."
            selfHealing = nil
        }

        return LintDiagnosticReport(
            filePath: fileURL.path,
            hasErrors: hasErrors,
            hasWarnings: hasWarnings,
            diagnostics: items,
            readableSummary: summary,
            selfHealingPrompt: selfHealing
        )
    }

    // MARK: - Metal Syntax Check (`metal -fsyntax-only`)

    private static func checkMetalFile(fileURL: URL, workingDirectory: URL) async -> LintDiagnosticReport {
        let xcrunURL = URL(fileURLWithPath: "/usr/bin/xcrun")
        let (exitCode, _, stderr) = (try? await AgentHarness.runProcess(
            executableURL: xcrunURL,
            arguments: ["metal", "-fsyntax-only", fileURL.path],
            currentDirectory: workingDirectory,
            timeoutSeconds: 15
        )) ?? (-1, "", "Failed to execute metal")

        let items = parseCompilerStderr(stderr, fallbackPath: fileURL.path)
        let errors = items.filter { $0.severity == "error" }
        let warnings = items.filter { $0.severity == "warning" }

        let hasErrors = exitCode != 0 || !errors.isEmpty
        let hasWarnings = !warnings.isEmpty

        let summary: String
        let selfHealing: String?

        if hasErrors {
            var lines = ["⚠️ Metal compiler diagnostics detected \(errors.count) error(s) in \(fileURL.lastPathComponent):"]
            for err in errors {
                lines.append("  • Line \(err.line):\(err.column) [error] \(err.message)")
            }
            summary = lines.joined(separator: "\n")
            selfHealing = """
            ⚠️ SELF-HEALING ACTION REQUIRED:
            Metal kernel compilation failed with error(s):
            \(errors.map { "Line \($0.line):\($0.column) - \($0.message)" }.joined(separator: "\n"))
            Please use file_edit to correct the Metal shader syntax.
            """
        } else {
            summary = "Metal shader syntax check passed cleanly."
            selfHealing = nil
        }

        return LintDiagnosticReport(
            filePath: fileURL.path,
            hasErrors: hasErrors,
            hasWarnings: hasWarnings,
            diagnostics: items,
            readableSummary: summary,
            selfHealingPrompt: selfHealing
        )
    }

    // MARK: - Clang Syntax Check (`clang -fsyntax-only`)

    private static func checkClangFile(fileURL: URL, workingDirectory: URL) async -> LintDiagnosticReport {
        let xcrunURL = URL(fileURLWithPath: "/usr/bin/xcrun")
        let (exitCode, _, stderr) = (try? await AgentHarness.runProcess(
            executableURL: xcrunURL,
            arguments: ["clang", "-fsyntax-only", fileURL.path],
            currentDirectory: workingDirectory,
            timeoutSeconds: 15
        )) ?? (-1, "", "Failed to execute clang")

        let items = parseCompilerStderr(stderr, fallbackPath: fileURL.path)
        let errors = items.filter { $0.severity == "error" }
        let hasErrors = exitCode != 0 || !errors.isEmpty

        let summary = hasErrors ? "Clang diagnostics: \(errors.count) error(s)." : "Clang check passed cleanly."
        let selfHealing = hasErrors ? "Please invoke file_edit to fix Clang errors: \(errors.map { $0.message }.joined(separator: "; "))" : nil

        return LintDiagnosticReport(
            filePath: fileURL.path,
            hasErrors: hasErrors,
            hasWarnings: false,
            diagnostics: items,
            readableSummary: summary,
            selfHealingPrompt: selfHealing
        )
    }

    // MARK: - Error Output Parser

    private static func parseCompilerStderr(_ stderr: String, fallbackPath: String) -> [LintDiagnosticItem] {
        var items: [LintDiagnosticItem] = []
        let lines = stderr.components(separatedBy: "\n")

        // Matches: /path/to/file.swift:14:22: error: message
        let regex = try? NSRegularExpression(pattern: #"^(.*?):(\d+):(\d+):\s+(error|warning|note):\s+(.*)$"#, options: [])

        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard !trimmed.isEmpty else { continue }

            let nsLine = trimmed as NSString
            if let match = regex?.firstMatch(in: trimmed, options: [], range: NSRange(location: 0, length: nsLine.length)) {
                let filePath = nsLine.substring(with: match.range(at: 1))
                let lineNum = Int(nsLine.substring(with: match.range(at: 2))) ?? 1
                let colNum = Int(nsLine.substring(with: match.range(at: 3))) ?? 1
                let severity = nsLine.substring(with: match.range(at: 4))
                let message = nsLine.substring(with: match.range(at: 5))

                items.append(LintDiagnosticItem(
                    filePath: filePath.isEmpty ? fallbackPath : filePath,
                    line: lineNum,
                    column: colNum,
                    severity: severity,
                    message: message
                ))
            }
        }
        return items
    }
}
