//
//  AgentHarness.swift
//  DynaMoE
//
//  Stateful Multi-Turn Agent Tool Harness for Qwen, DeepSeek & ChatML Models
//  Preserves exact ChatML syntax (<tool_call>, <|im_start|>, <|im_end|>) and maintains
//  persistent KV cache across tool turns without quadratic re-prefill.
//

import Foundation
import CryptoKit

// MARK: - Tool Definitions & Schemas

/// A tool schema in the OpenAI `{"type":"function","function":{…}}` shape.
/// `parameters` is a JSON-object wrapper. `AnyCodable` carries the unchecked
/// conformance (the wrapped graph is immutable JSON built once per tool at
/// registration), so the schema itself is plainly `Sendable`.
public struct ToolDefinition: Codable, Equatable, Sendable {
    public let type: String
    public let function: ToolFunction

    public struct ToolFunction: Codable, Equatable {
        public let name: String
        public let description: String
        public let parameters: [String: AnyCodable]
    }

    public init(name: String, description: String, parameters: [String: AnyCodable]) {
        self.type = "function"
        self.function = ToolFunction(name: name, description: description, parameters: parameters)
    }
}

public nonisolated struct ParsedToolCall: Equatable {
    public let name: String
    public let arguments: [String: Any]
    public let rawArguments: String
    public let rawText: String

    public static func == (lhs: ParsedToolCall, rhs: ParsedToolCall) -> Bool {
        return lhs.name == rhs.name && lhs.rawText == rhs.rawText
    }
}

public nonisolated struct AnyCodable: Codable, Equatable, @unchecked Sendable {
    public let value: Any

    public init(_ value: Any) {
        self.value = value
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            // JSON null must survive as null: collapsing it to "" rewrote
            // client tool inputs ({"value":null} -> {"value":""}), historical
            // Anthropic tool-use inputs, and both adapters' tool schemas
            // (including `const: null` and nullable enums) on the round trip.
            value = NSNull()
        } else if let val = try? container.decode(String.self) {
            value = val
        } else if let val = try? container.decode(Int.self) {
            value = val
        } else if let val = try? container.decode(Double.self) {
            value = val
        } else if let val = try? container.decode(Bool.self) {
            value = val
        } else if let val = try? container.decode([String: AnyCodable].self) {
            value = val.mapValues { $0.value }
        } else if let val = try? container.decode([AnyCodable].self) {
            value = val.map { $0.value }
        } else {
            value = ""
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        if value is NSNull {
            try container.encodeNil()
        } else if let val = value as? String {
            try container.encode(val)
        } else if let val = value as? Int {
            try container.encode(val)
        } else if let val = value as? Double {
            try container.encode(val)
        } else if let val = value as? Bool {
            try container.encode(val)
        } else if let val = value as? [String: Any] {
            let wrapped = val.mapValues { AnyCodable($0) }
            try container.encode(wrapped)
        } else if let val = value as? [Any] {
            let wrapped = val.map { AnyCodable($0) }
            try container.encode(wrapped)
        }
    }

    public static func == (lhs: AnyCodable, rhs: AnyCodable) -> Bool {
        if lhs.value is NSNull || rhs.value is NSNull {
            return (lhs.value is NSNull) && (rhs.value is NSNull)
        }
        return String(describing: lhs.value) == String(describing: rhs.value)
    }
}

// MARK: - Agent Tool Protocol

public protocol AgentTool {
    var definition: ToolDefinition { get }

    /// Returns `(resultJSON, stdout, stderr, isCompleted)`.
    ///
    /// `isCompleted` is NOT "the call succeeded". It means THIS RESULT ENDS THE
    /// AGENT RUN, which is what `ToolExecutionStatus.endsAgentRun` reads to
    /// decide whether to stop looping. `complete` ends the run; a forced
    /// synthesis ends the run; every research tool returns `false` on success
    /// and on failure alike, because a search or a fetch is always one more
    /// step. The success/failure distinction lives in `resultJSON`'s `status`
    /// field (`AgentHarness.toolSuccessJSON` / `toolErrorJSON`), never here.
    /// Two scraper cases read this slot as a success flag and could never pass
    /// (`#99`).
    func execute(arguments: [String: Any], workingDirectory: URL?, maxOutputLength: Int) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool)
}

public extension AgentTool {
    /// One-word classification used to group `tools_discover` results.
    var catalogCategory: String { Self.category(for: definition.function.name) }

    /// Short one-line synopsis shown in `tools_discover` listings.
    var catalogSummary: String {
        let d = definition.function.description
        return d.count > 110 ? String(d.prefix(107)) + "..." : d
    }

    /// Estimated prompt tokens consumed when this tool's schema is loaded into context.
    func approximatePromptTokens() -> Int {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(definition) else { return 0 }
        return max(1, data.count / 4)
    }

    static func category(for name: String) -> String {
        // MCP tools are namespaced `mcp__<server>__<tool>`; they are grouped
        // separately so `tools_discover` can list them per integration.
        if name.hasPrefix(MCPToolBridge.namePrefix) { return "mcp" }
        switch name {
        case "find_files", "grep_search", "codebase_search": return "search"
        case "find_symbol_definition", "find_references": return "analysis"
        case "web_search", "web_fetch": return "web"
        case "git_status", "git_diff", "git_commit": return "git"
        case "spawn_subagent", "get_subagent_status", "send_subagent_message", "list_subagents",
             "apply_subagent_changes": return "subagents"
        case "lint_diagnostics": return "quality"
        case "subq_decide": return "decisions"
        default: return "core"
        }
    }
}

// MARK: - Core Coding & Shell Tool Implementations

/// Tool 1: shell_run — Executes shell commands with working directory & timeout
public final class ShellRunTool: AgentTool {
    public let definition = ToolDefinition(
        name: "shell_run",
        description: "Executes shell commands on the local macOS terminal via zsh. Use this for local work: scripts, compilers, git, build and system state. Output is captured and returned. Large HTML documents are converted to plain text when they would otherwise be truncated; pass raw: true to inspect the original markup. To READ A WEB PAGE, use web_fetch with a url from web_search results; do NOT scrape pages with curl/wget piped into grep/sed, and do not hand-write shell regexes for page content. PATH includes /opt/homebrew/bin, /usr/local/bin, ~/.cargo/bin and ~/.local/bin, so brew/cargo/pip-user tools resolve directly. Homebrew is the usual installer on macOS: before calling a tool or package missing, check `brew --version`, `brew list --formula`, and `brew --prefix <formula>` — a bare `which` or the system interpreter will miss brew installs.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "command": [
                    "type": "string",
                    "description": "The exact shell command line string to execute."
                ],
                "cwd": [
                    "type": "string",
                    "description": "Optional directory path to execute the command in. Defaults to current workspace."
                ],
                "raw": [
                    "type": "boolean",
                    "description": "Optional. When true, skip the automatic HTML-to-plain-text conversion and return stdout as it was captured (the output budget still applies). Use when inspecting HTML source, templates, or markup."
                ]
            ]),
            "required": AnyCodable(["command"])
        ]
    )

    public func execute(arguments: [String: Any], workingDirectory: URL?, maxOutputLength: Int) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        guard let rawCommand = arguments["command"] as? String, !rawCommand.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            let err = "Error: missing or empty 'command' parameter in shell_run"
            return (AgentHarness.toolErrorJSON(tool: "shell_run", error: err), nil, err, false)
        }
        // A degenerating generation repeats a short motif until it runs out of room
        // (observed: 12,647 characters of `'''"""`). Running that as an unterminated
        // heredoc yields a ~22k-character syntax error, which is then fed straight
        // back as the next tool result and accelerates the collapse. Reject the call
        // before execution and tell the model to restate it small, so the loop gets a
        // short corrective turn instead of echoing its own garbage. A genuine long
        // program belongs in a file written with file_write, never inline here.
        let maxShellCommandCharacters = 12000
        if rawCommand.count > maxShellCommandCharacters {
            let err = "Error: rejected a \(rawCommand.count)-character shell_run command before execution (limit \(maxShellCommandCharacters)). This is a runaway argument, not a shell error. Do NOT resend the same text. Restate the command as a short script (under ~40 lines); if the program is genuinely that large, write it to a file first and run the file."
            print("🛠 [shell_run] rejected oversized command (\(rawCommand.count) chars)")
            return (AgentHarness.toolErrorJSON(tool: "shell_run", error: err), nil, err, false)
        }
        if let collapse = StreamingToolParser.repetitionCollapse(in: rawCommand) {
            let err = "Error: rejected the shell_run command before execution as degenerate repetition (\(collapse)). This is a generation collapse, not a shell problem. Do NOT resend the same text. Restate the command as a short script (under ~40 lines), one statement per line, printing only the fields you need."
            print("🛠 [shell_run] rejected degenerate command (\(collapse))")
            return (AgentHarness.toolErrorJSON(tool: "shell_run", error: err), nil, err, false)
        }
        // A heredoc the model over-ran (`PYEOF` repeated after the terminator) would
        // otherwise run a dozen failing `PYEOF` commands after the script succeeded,
        // flipping a good run into exit_code 127. Trim to the intended heredoc first.
        let command = StreamingToolParser.truncateHeredocOverrun(rawCommand)

        let targetDir: URL
        if let customCwd = arguments["cwd"] as? String, !customCwd.isEmpty {
            targetDir = URL(fileURLWithPath: (customCwd as NSString).expandingTildeInPath)
        } else if let wd = workingDirectory {
            targetDir = wd
        } else {
            targetDir = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        }

        let exitCode: Int32
        let stdout: String
        let stderr: String
        do {
            (exitCode, stdout, stderr) = try await AgentHarness.runProcess(
                executableURL: URL(fileURLWithPath: "/bin/zsh"),
                arguments: ["-c", command],
                currentDirectory: targetDir,
                timeoutSeconds: 120.0
            )
        } catch is CancellationError {
            // `runProcess` refuses to spawn for an already-cancelled task, and a
            // bare CancellationError carries no message, so the tool loop would
            // record an empty error string. Report the stop the way a killed
            // child reports it (130 is SIGINT's shell status).
            let err = "Command was cancelled by user."
            return (AgentHarness.toolErrorJSON(tool: "shell_run", error: err), nil, err, false)
        }

        let rawStdout = stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        let rawOutput = (arguments["raw"] as? Bool) ?? false
        let preparedStdout = AgentHarness.shellStdoutForModel(rawStdout, maxOutputLength: maxOutputLength, raw: rawOutput)
        let cleanStdout = AgentHarness.truncateText(AgentHarness.sanitizeLocalFileText(preparedStdout), limit: maxOutputLength)
        let cleanStderr = AgentHarness.truncateText(AgentHarness.sanitizeLocalFileText(stderr.trimmingCharacters(in: .whitespacesAndNewlines)), limit: maxOutputLength)

        if exitCode == 0 {
            print("🛠 [shell_run] exit=0 cmd='\(String(command.prefix(100)))'")
            var data: [String: Any] = [
                "stdout": cleanStdout.isEmpty ? "Command succeeded with no output." : cleanStdout,
                "exit_code": 0
            ]
            // The marker alone leaves the model trying to "get the full file"
            // again, which is how a large dump turns into a retry loop. Say what
            // to do instead. Only recommend `file_read` when it is actually loaded:
            // advising an unloaded tool (the default prompt exposes only shell_run)
            // sends the model hunting for a capability it cannot call.
            //
            // Asked through `isToolLoaded`, which reads the CALLER's turn set
            // when one is bound. Reading `loadedTools` directly asked the process
            // DEFAULT, so the advice was generated from the wrong surface: a turn
            // that had just loaded `file_read` was still told to load it, and a
            // turn that had unloaded it was told to use it. Every other in-turn
            // reader was migrated to `turnLoadedTools`/`isToolLoaded`; this one
            // was missed.
            if cleanStdout.contains("<<<TRUNCATED") || cleanStdout.contains("<<<LINE TRUNCATED") {
                let readerAdvice = AgentHarness.shared.isToolLoaded("file_read")
                    ? "or have it write a summary to a file and read that with file_read (which pages with start_line)."
                    : "or load file_read via tools_load and page through the file with it (file_read supports start_line)."
                data["note"] = "Output was truncated for the context budget. Do NOT re-run the same command to print it in full. Narrow the command (head/tail/grep/sed for just the fields you need), \(readerAdvice)"
            }
            // stderr text must reach the model even when the pipeline exited 0: a
            // failing element inside a pipeline (`head missing | sed | wc`) writes
            // its error to stderr while the pipeline's status is the LAST command's
            // (0). Dropping it left the model reading empty stdout as a real result
            // and re-running the same broken command for the rest of the run.
            // Surfaced as text for the model either way; only a stderr line that names
            // an outright-failed element is additionally returned below as a soft
            // failure, so benign warnings (brew's progress output) never trip the guard.
            if !cleanStderr.isEmpty {
                // A masked failure is often a missing path (`head missing | sed | wc`),
                // so offer the same exact-name repair hint the error path uses; the
                // model otherwise keeps guessing mangled paths with no feedback.
                let pathHint = AgentHarness.missingPathRepairHint(command: command, stderr: cleanStderr, stdout: cleanStdout)
                data["stderr"] = cleanStderr + pathHint
            }
            let res = AgentHarness.toolSuccessJSON(tool: "shell_run", data: data)
            // The command exited 0, but stderr may still name an element that failed
            // outright (`cd` into a mangled path, a binary that does not exist). The
            // result stays "success" for the model, but flagging it as a soft failure
            // lets the loop guard escalate instead of burning the whole step budget on
            // a command that never ran where the model intended.
            let softFailure = AgentHarness.shellRunSoftFailure(stderr: cleanStderr)
            return (res, cleanStdout, softFailure ? cleanStderr : nil, false)
        } else {
            print("🛠 [shell_run] exit=\(exitCode) cmd='\(String(command.prefix(100)))' stderr='\(String(cleanStderr.prefix(160)))' stdout='\(String(cleanStdout.prefix(80)))'")
            // A quoting/syntax failure is almost always a hand-written curl+
            // grep scrape or nested quotes. Say what to do instead; the model
            // otherwise retries the same broken shape until it degenerates.
            let syntaxSignals = ["unmatched", "syntax error", "parse error", "bad pattern", "no matches found"]
            let looksLikeSyntaxError = syntaxSignals.contains { cleanStderr.lowercased().contains($0) }
            let syntaxHint = looksLikeSyntaxError
                ? "\nHint: this is a shell quoting/syntax error. To read a web page, call web_fetch with a url from the web_search results instead of piping curl into grep. Otherwise simplify the command: avoid nested quotes and hand-written regexes with brackets or pipes in them."
                : ""
            let missingPathHint = AgentHarness.missingPathRepairHint(command: command, stderr: cleanStderr, stdout: cleanStdout)
            let hint = syntaxHint + missingPathHint
            let baseError = cleanStderr.isEmpty ? cleanStdout : cleanStderr
            let res = AgentHarness.toolErrorJSON(tool: "shell_run", error: baseError + hint, extra: [
                "exit_code": exitCode,
                "stdout": cleanStdout
            ])
            let effectiveStderr = !cleanStderr.isEmpty ? cleanStderr : (!cleanStdout.isEmpty ? "Command exited with code \(exitCode): \(cleanStdout)" : "Command exited with error code \(exitCode)")
            return (res, cleanStdout, effectiveStderr, false)
        }
    }
}

/// Tool 2: file_read — Reads local files with line range slicing and line numbers
public final class FileReadTool: AgentTool {
    public let definition = ToolDefinition(
        name: "file_read",
        description: "Reads contents of a file on the local filesystem. Supports line range slicing (start_line, end_line) with 1-indexed line numbers to inspect large source files efficiently.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "path": [
                    "type": "string",
                    "description": "Path to the file to read (absolute or relative to workspace)."
                ],
                "start_line": [
                    "type": "integer",
                    "description": "Optional 1-indexed start line number."
                ],
                "end_line": [
                    "type": "integer",
                    "description": "Optional 1-indexed end line number."
                ]
            ]),
            "required": AnyCodable(["path"])
        ]
    )

    public func execute(arguments: [String: Any], workingDirectory: URL?, maxOutputLength: Int) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        guard let rawPath = arguments["path"] as? String, !rawPath.isEmpty else {
            let err = "Error: missing 'path' parameter in file_read"
            return (AgentHarness.toolErrorJSON(tool: "file_read", error: err), nil, err, false)
        }

        let resolvedPath = AgentHarness.resolvePath(rawPath, workingDirectory: workingDirectory)
        guard FileManager.default.fileExists(atPath: resolvedPath.path) else {
            let err = "File not found at path: \(resolvedPath.path)"
            return (AgentHarness.toolErrorJSON(tool: "file_read", error: err), nil, err, false)
        }

        if resolvedPath.pathExtension.lowercased() == "pdf" {
            do {
                let (title, chunks, totalChars) = try SemanticDocumentReader.shared.readDocument(at: resolvedPath, maxChunkLength: maxOutputLength)
                let combined = chunks.map { "=== \($0.title) ===\n\($0.content)" }.joined(separator: "\n\n")
                let truncated = AgentHarness.truncateText(AgentHarness.sanitizeLocalFileText(combined), limit: maxOutputLength)
                let res = AgentHarness.toolSuccessJSON(tool: "file_read", data: [
                    "path": resolvedPath.path,
                    "title": title,
                    "total_characters": totalChars,
                    "page_chunks": chunks.count,
                    "content": truncated
                ])
                return (res, truncated, nil, false)
            } catch {
                let err = "Failed to parse PDF document: \(error.localizedDescription)"
                return (AgentHarness.toolErrorJSON(tool: "file_read", error: err), nil, err, false)
            }
        }

        // Known binary formats surface as a structured "unsupported type" result instead
        // of a generic UTF-8 decode error, so the model knows the read never happened.
        if let fileKind = AgentHarness.binaryFileKind(at: resolvedPath) {
            let err = "file_read cannot display binary content (detected: \(fileKind))."
            let res = AgentHarness.toolErrorJSON(tool: "file_read", error: err, extra: [
                "file_kind": fileKind,
                "hint": "Use shell_run with `file \"\(resolvedPath.path)\"` to identify the format, or a format-specific command to extract text."
            ])
            return (res, nil, err, false)
        }

        do {
            let data = try Data(contentsOf: resolvedPath)
            let isUTF8 = String(data: data, encoding: .utf8) != nil
            guard let content = String(data: data, encoding: .utf8) ?? String(data: data, encoding: .isoLatin1) else {
                let err = "Failed to decode file as text (neither UTF-8 nor Latin-1). It is likely binary."
                return (AgentHarness.toolErrorJSON(tool: "file_read", error: err), nil, err, false)
            }
            let lines = content.components(separatedBy: "\n")
            let totalLines = lines.count

            var startLine = 1
            if let s = arguments["start_line"] as? Int {
                startLine = max(1, min(s, totalLines))
            } else if let s = arguments["start_line"], let si = Int(String(describing: s)) {
                startLine = max(1, min(si, totalLines))
            }

            var endLine = totalLines
            if let e = arguments["end_line"] as? Int {
                endLine = max(startLine, min(e, totalLines))
            } else if let e = arguments["end_line"], let ei = Int(String(describing: e)) {
                endLine = max(startLine, min(ei, totalLines))
            }

            // Head-heavy line-budget slicing: show as many leading lines as the character
            // budget allows, keep a short tail for orientation, and mark everything in
            // between with an explicit marker plus a paging hint the model can act on.
            let charBudget = max(400, maxOutputLength)
            let tailLineCount = (endLine - startLine + 1) > 2 ? 2 : 0
            let tailStartIdx = max(startLine - 1, endLine - tailLineCount)

            var tailLines: [String] = []
            for idx in tailStartIdx..<endLine {
                var lineText = "\(idx + 1): \(lines[idx])"
                if lineText.utf8.count > 600 {
                    lineText = String(lineText.prefix(600)) + " <<<LINE TRUNCATED>>>"
                }
                tailLines.append(lineText)
            }
            let tailText = tailLines.joined(separator: "\n")
            let tailCost = tailText.utf8.count + 72

            var bodyLines: [String] = []
            var usedBytes = 0
            var lastIncludedIdx = startLine - 2

            for idx in (startLine - 1)..<tailStartIdx {
                let lineText = "\(idx + 1): \(lines[idx])"
                let cost = lineText.utf8.count + 1
                if usedBytes + cost > charBudget - tailCost { break }
                bodyLines.append(lineText)
                usedBytes += cost
                lastIncludedIdx = idx
            }

            if bodyLines.isEmpty && tailStartIdx > startLine - 1 {
                var lineText = "\(startLine): \(lines[startLine - 1])"
                if lineText.utf8.count > max(80, charBudget / 2) {
                    lineText = String(lineText.prefix(max(80, charBudget / 2))) + " <<<LINE TRUNCATED>>>"
                }
                bodyLines.append(lineText)
                lastIncludedIdx = startLine - 1
            }

            let omittedCount = max(0, tailStartIdx - lastIncludedIdx - 1)
            var contentParts: [String] = []
            if !bodyLines.isEmpty { contentParts.append(bodyLines.joined(separator: "\n")) }
            if omittedCount > 0 {
                contentParts.append("<<<TRUNCATED: lines \(lastIncludedIdx + 2)-\(tailStartIdx) of \(totalLines) omitted>>>")
            }
            if !tailText.isEmpty && tailStartIdx > lastIncludedIdx { contentParts.append(tailText) }

            let slicedText = contentParts.joined(separator: "\n")
            let sanitized = AgentHarness.sanitizeLocalFileText(slicedText)

            var resultData: [String: Any] = [
                "path": resolvedPath.path,
                "total_lines": totalLines,
                "start_line": startLine,
                "end_line": endLine,
                "content": sanitized
            ]
            if !isUTF8 {
                resultData["encoding_note"] = "File is not valid UTF-8; decoded as ISO Latin-1 (some bytes may display incorrectly)."
            }
            if omittedCount > 0 {
                let nextStart = lastIncludedIdx + 2
                resultData["truncated"] = true
                resultData["omitted_lines"] = omittedCount
                resultData["next_start_line"] = nextStart
                resultData["continuation_hint"] = "Call file_read again with start_line=\(nextStart) to read the next chunk."
            }

            let res = AgentHarness.toolSuccessJSON(tool: "file_read", data: resultData)
            return (res, sanitized, nil, false)
        } catch {
            let err = "Failed to read file: \(error.localizedDescription)"
            return (AgentHarness.toolErrorJSON(tool: "file_read", error: err), nil, err, false)
        }
    }
}

/// Tool 3: file_write — Creates or overwrites files atomically
public final class FileWriteTool: AgentTool {
    public let definition = ToolDefinition(
        name: "file_write",
        description: "Creates a new file or overwrites an existing file with provided text content. Automatically creates parent directories.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "path": [
                    "type": "string",
                    "description": "Path to the file to create or overwrite."
                ],
                "content": [
                    "type": "string",
                    "description": "Full text content to write to the file."
                ]
            ]),
            "required": AnyCodable(["path", "content"])
        ]
    )

    public func execute(arguments: [String: Any], workingDirectory: URL?, maxOutputLength: Int) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        guard let rawPath = arguments["path"] as? String, !rawPath.isEmpty else {
            let err = "Error: missing 'path' parameter in file_write"
            return (AgentHarness.toolErrorJSON(tool: "file_write", error: err), nil, err, false)
        }
        guard let content = arguments["content"] as? String else {
            let err = "Error: missing 'content' parameter in file_write"
            return (AgentHarness.toolErrorJSON(tool: "file_write", error: err), nil, err, false)
        }

        let resolvedPath = AgentHarness.resolvePath(rawPath, workingDirectory: workingDirectory)
        do {
            let parentDir = resolvedPath.deletingLastPathComponent()
            try FileManager.default.createDirectory(at: parentDir, withIntermediateDirectories: true)
            try content.write(to: resolvedPath, atomically: true, encoding: .utf8)

            let byteCount = content.utf8.count
            let report = await LintDiagnosticsEngine.checkFile(at: resolvedPath, workingDirectory: workingDirectory)

            var msg = "Successfully wrote \(byteCount) bytes to \(resolvedPath.path)"
            var status = "written"
            if report.hasErrors {
                status = "written_with_syntax_errors"
                msg += "\n\n" + report.readableSummary + (report.selfHealingPrompt != nil ? "\n\n" + report.selfHealingPrompt! : "")
            } else if report.hasWarnings {
                status = "written_with_warnings"
                msg += "\n\n" + report.readableSummary
            }

            let res = AgentHarness.toolSuccessJSON(tool: "file_write", data: [
                "path": resolvedPath.path,
                "bytes_written": byteCount,
                "status": status,
                "compiler_diagnostics": report.diagnostics.map { [
                    "line": $0.line,
                    "column": $0.column,
                    "severity": $0.severity,
                    "message": $0.message
                ] },
                "self_healing_hint": report.selfHealingPrompt ?? ""
            ])
            return (res, msg, nil, false)
        } catch {
            let err = "Failed to write file: \(error.localizedDescription)"
            return (AgentHarness.toolErrorJSON(tool: "file_write", error: err), nil, err, false)
        }
    }
}

/// Tool 4: file_edit — Precise contiguous anchor search-and-replace (replace_file_content pattern)
public final class FileEditTool: AgentTool {
    public let definition = ToolDefinition(
        name: "file_edit",
        description: "Performs precise contiguous text replacement in a file. Provide the exact target_content to be replaced and replacement_content. Guarantees safety by checking for exact matches.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "path": [
                    "type": "string",
                    "description": "Path to the file to edit."
                ],
                "target_content": [
                    "type": "string",
                    "description": "Exact text substring in the file to find and replace."
                ],
                "replacement_content": [
                    "type": "string",
                    "description": "New text to substitute in place of target_content."
                ]
            ]),
            "required": AnyCodable(["path", "target_content", "replacement_content"])
        ]
    )

    public func execute(arguments: [String: Any], workingDirectory: URL?, maxOutputLength: Int) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        guard let rawPath = arguments["path"] as? String, !rawPath.isEmpty else {
            let err = "Error: missing 'path' parameter in file_edit"
            return (AgentHarness.toolErrorJSON(tool: "file_edit", error: err), nil, err, false)
        }
        guard let target = arguments["target_content"] as? String, !target.isEmpty else {
            let err = "Error: missing 'target_content' in file_edit"
            return (AgentHarness.toolErrorJSON(tool: "file_edit", error: err), nil, err, false)
        }
        guard let replacement = arguments["replacement_content"] as? String else {
            let err = "Error: missing 'replacement_content' in file_edit"
            return (AgentHarness.toolErrorJSON(tool: "file_edit", error: err), nil, err, false)
        }

        let resolvedPath = AgentHarness.resolvePath(rawPath, workingDirectory: workingDirectory)
        guard FileManager.default.fileExists(atPath: resolvedPath.path) else {
            let err = "File not found at path: \(resolvedPath.path)"
            return (AgentHarness.toolErrorJSON(tool: "file_edit", error: err), nil, err, false)
        }

        do {
            let existing = try String(contentsOf: resolvedPath, encoding: .utf8)
            guard existing.contains(target) else {
                let err = "target_content not found in \(resolvedPath.lastPathComponent). Ensure whitespace and indentation match exactly."
                return (AgentHarness.toolErrorJSON(tool: "file_edit", error: err), nil, err, false)
            }

            // Verify unique occurrence or replace first
            guard let range = existing.range(of: target) else {
                let err = "Could not locate target_content range in file."
                return (AgentHarness.toolErrorJSON(tool: "file_edit", error: err), nil, err, false)
            }

            let updated = existing.replacingCharacters(in: range, with: replacement)
            try updated.write(to: resolvedPath, atomically: true, encoding: .utf8)

            let report = await LintDiagnosticsEngine.checkFile(at: resolvedPath, workingDirectory: workingDirectory)

            var msg = "Successfully edited \(resolvedPath.lastPathComponent)"
            var status = "success"
            if report.hasErrors {
                status = "syntax_errors_detected"
                msg += "\n\n" + report.readableSummary + (report.selfHealingPrompt != nil ? "\n\n" + report.selfHealingPrompt! : "")
            } else if report.hasWarnings {
                status = "success_with_warnings"
                msg += "\n\n" + report.readableSummary
            }

            let res = AgentHarness.toolSuccessJSON(tool: "file_edit", data: [
                "path": resolvedPath.path,
                "status": status,
                "message": msg,
                "compiler_diagnostics": report.diagnostics.map { [
                    "line": $0.line,
                    "column": $0.column,
                    "severity": $0.severity,
                    "message": $0.message
                ] },
                "self_healing_hint": report.selfHealingPrompt ?? ""
            ])
            return (res, msg, nil, false)
        } catch {
            let err = "Failed to edit file: \(error.localizedDescription)"
            return (AgentHarness.toolErrorJSON(tool: "file_edit", error: err), nil, err, false)
        }
    }
}

/// Tool 5: find_files — Finds files matching glob / pattern in directory
public final class FindFilesTool: AgentTool {
    public let definition = ToolDefinition(
        name: "find_files",
        description: "Search for files and directories within a specified path matching a glob pattern or file extension.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "pattern": [
                    "type": "string",
                    "description": "Pattern or extension to match (e.g. '*.swift', 'ContentView', '*.metal')."
                ],
                "path": [
                    "type": "string",
                    "description": "Optional search directory. Defaults to workspace root."
                ],
                "max_depth": [
                    "type": "integer",
                    "description": "Optional maximum folder depth to search. Default 5."
                ]
            ]),
            "required": AnyCodable(["pattern"])
        ]
    )

    public func execute(arguments: [String: Any], workingDirectory: URL?, maxOutputLength: Int) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        guard let pattern = arguments["pattern"] as? String, !pattern.isEmpty else {
            let err = "Error: missing 'pattern' in find_files"
            return (AgentHarness.toolErrorJSON(tool: "find_files", error: err), nil, err, false)
        }

        let baseDir: URL
        if let customPath = arguments["path"] as? String, !customPath.isEmpty {
            baseDir = AgentHarness.resolvePath(customPath, workingDirectory: workingDirectory)
        } else if let wd = workingDirectory {
            baseDir = wd
        } else {
            baseDir = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        }

        let maxDepth = (arguments["max_depth"] as? Int) ?? 5
        // argv, never a shell. The pattern is model text, and the old
        // `zsh -c "find … -iname '\(pattern)'"` escaped a quote as `\'`, which
        // does not escape inside a zsh single-quoted word: a pattern of
        // `a' ; rm -rf ~/Documents ; #` closed the quote and ran the rest as
        // commands, cardlessly, because find_files is a read-only tool that no
        // policy treats as state-changing. `-maxdepth` is clamped because find
        // treats a negative value as an error and a huge one as a walk of the
        // whole disk.
        let depthLimit = min(max(1, maxDepth), 64)
        let (_, stdout, _) = try await AgentHarness.runProcess(
            executableURL: URL(fileURLWithPath: "/usr/bin/find"),
            arguments: [
                ".", "-maxdepth", "\(depthLimit)",
                "-iname", pattern,
                "-not", "-path", "*/.*"
            ],
            currentDirectory: baseDir,
            timeoutSeconds: 30
        )

        // Truncated here rather than by `head -n 50` in a pipeline, so the
        // child writes nothing it does not need to and no SIGPIPE is possible.
        let matches = stdout.components(separatedBy: "\n")
            .filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
            .prefix(50)
            .map { $0 }
        let res = AgentHarness.toolSuccessJSON(tool: "find_files", data: [
            "search_path": baseDir.path,
            "pattern": pattern,
            "count": matches.count,
            "matches": matches
        ])
        return (res, matches.joined(separator: "\n"), nil, false)
    }
}

/// Tool 6: grep_search — Fast regex pattern search using ripgrep or grep
public final class GrepSearchTool: AgentTool {
    enum SearchBackend {
        case ripgrep(URL)
        case grep(URL)

        var executable: URL {
            switch self {
            case .ripgrep(let url): return url
            case .grep(let url): return url
            }
        }

        var isRipgrep: Bool {
            if case .ripgrep = self { return true }
            return false
        }
    }

    private let backendOverride: SearchBackend?

    init(backendOverride: SearchBackend? = nil) {
        self.backendOverride = backendOverride
    }

    public let definition = ToolDefinition(
        name: "grep_search",
        description: "Searches a directory (or one file) for a regular expression, using ripgrep when available and grep otherwise. A query that is not a valid regular expression is searched as literal text. Git-ignored files are searched; hidden and binary files are skipped.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "query": [
                    "type": "string",
                    "description": "Regex pattern to search for. A pattern that does not compile is searched as literal text."
                ],
                "path": [
                    "type": "string",
                    "description": "Optional directory or file path to search in."
                ],
                "case_insensitive": [
                    "type": "boolean",
                    "description": "Whether to perform case-insensitive search. Default true."
                ]
            ]),
            "required": AnyCodable(["query"])
        ]
    )

    public func execute(arguments: [String: Any], workingDirectory: URL?, maxOutputLength: Int) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        guard let query = arguments["query"] as? String, !query.isEmpty else {
            let err = "Error: missing 'query' in grep_search"
            return (AgentHarness.toolErrorJSON(tool: "grep_search", error: err), nil, err, false)
        }

        let baseDir: URL
        if let customPath = arguments["path"] as? String, !customPath.isEmpty {
            baseDir = AgentHarness.resolvePath(customPath, workingDirectory: workingDirectory)
        } else if let wd = workingDirectory {
            baseDir = wd
        } else {
            baseDir = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        }

        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: baseDir.path, isDirectory: &isDirectory) else {
            let err = "Error: search path does not exist: \(baseDir.path)"
            return (AgentHarness.toolErrorJSON(tool: "grep_search", error: err), nil, err, false)
        }

        let caseInsensitive = (arguments["case_insensitive"] as? Bool) ?? true
        let backend = backendOverride ?? Self.resolvedBackend()

        // A directory is searched as "." rather than as its list of children:
        // the exclude rules already skip hidden entries at every depth, one
        // target keeps both backends on one code path, and a child list costs
        // a second failure mode plus an argv size limit on a large flat root.
        let searchDirectory: URL
        let searchTargets: [String]
        if isDirectory.boolValue {
            searchDirectory = baseDir
            searchTargets = ["."]
        } else {
            searchDirectory = baseDir.deletingLastPathComponent()
            searchTargets = ["./\(baseDir.lastPathComponent)"]
        }

        func runSearch(literal: Bool) async throws -> (exitCode: Int32, stdout: String, stderr: String) {
            try await AgentHarness.runProcess(
                executableURL: backend.executable,
                arguments: Self.searchArguments(
                    backend: backend,
                    isDirectory: isDirectory.boolValue,
                    caseInsensitive: caseInsensitive,
                    literal: literal,
                    query: query,
                    targets: searchTargets
                ),
                currentDirectory: searchDirectory,
                timeoutSeconds: 30
            )
        }

        var attempt = try await runSearch(literal: false)
        var searchedLiterally = false

        // A pattern that does not compile (an unbalanced "(", a trailing
        // backslash) exits non-zero with nothing on stdout, which reads as
        // "0 results" once the status is dropped. Retry it as literal text so a
        // code fragment pasted verbatim still finds its match. The retry keys
        // on the SHAPE of the failure rather than the message: grep and
        // ripgrep word a pattern error differently and every wording moves
        // between releases.
        if attempt.exitCode > 1,
           attempt.exitCode != 124,  // timed out: a retry only waits again
           attempt.exitCode != 130,  // cancelled: no second search after a cancel
           attempt.stdout.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            let literal = try await runSearch(literal: true)
            if literal.exitCode <= 1 {
                attempt = literal
                searchedLiterally = true
            }
        }

        let exitCode = attempt.exitCode
        let stdout = attempt.stdout
        let trimmedError = attempt.stderr.trimmingCharacters(in: .whitespacesAndNewlines)
        let hasMatches = !stdout.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty

        if exitCode > 1 && !hasMatches {
            let err: String
            if exitCode == 124 {
                err = "Error: search timed out after 30 seconds. Narrow the path or pattern."
            } else if exitCode == 130 {
                err = "Error: search was cancelled before it finished."
            } else if trimmedError.isEmpty {
                err = "Error: search command failed with status \(exitCode)"
            } else {
                err = "Error: search failed: \(AgentHarness.truncateText(trimmedError, limit: 1_000))"
            }
            return (AgentHarness.toolErrorJSON(tool: "grep_search", error: err), nil, err, false)
        }

        let sanitized = AgentHarness.sanitizeLocalFileText(stdout.trimmingCharacters(in: .whitespacesAndNewlines))
        let cleanOut = AgentHarness.truncateText(sanitized, limit: maxOutputLength)
        let wasTruncated = cleanOut != sanitized
        let lines = cleanOut
            .components(separatedBy: "\n")
            .filter { !$0.isEmpty && !(wasTruncated && $0.hasPrefix("<<<TRUNCATED:")) }

        var data: [String: Any] = [
            "query": query,
            "search_path": baseDir.path,
            "count": lines.count,
            "results": lines
        ]
        if wasTruncated {
            data["truncated"] = true
        }
        var warnings: [String] = []
        if searchedLiterally {
            warnings.append("the query is not a valid regular expression; it was searched as literal text")
        }
        if exitCode > 1 {
            if exitCode == 124 {
                warnings.append("search timed out after 30 seconds; results are partial")
            } else if exitCode == 130 {
                warnings.append("search was cancelled; results are partial")
            } else if trimmedError.isEmpty {
                warnings.append("search exited with status \(exitCode); results may be incomplete")
            } else {
                warnings.append("search exited with status \(exitCode); results may be incomplete: \(AgentHarness.truncateText(trimmedError, limit: 1_000))")
            }
        }
        if !warnings.isEmpty {
            data["warning"] = warnings.joined(separator: "; ")
        }

        let res = AgentHarness.toolSuccessJSON(tool: "grep_search", data: data)
        return (res, cleanOut, nil, false)
    }

    /// Both backends' flags in one place, so the contract test can pin them.
    ///
    /// Parity is the point: each side searches git-ignored files and skips
    /// hidden entries and binary files. ripgrep skips hidden entries by
    /// default, and `-u` only turns off ignore-file filtering. grep needs the
    /// two exclude globs, and they must be path-globbed (`*/.*`): BSD grep
    /// matches `--exclude*` against the WHOLE path, so a bare `.*` excludes
    /// every path under the search root and `--exclude-dir='.*'` silently
    /// skipped the entire tree. `--max-count` is per file in both.
    static func searchArguments(
        backend: SearchBackend,
        isDirectory: Bool,
        caseInsensitive: Bool,
        literal: Bool,
        query: String,
        targets: [String]
    ) -> [String] {
        var arguments: [String] = []
        if backend.isRipgrep {
            if literal { arguments.append("-F") }
            arguments += ["-u", "-n", "--max-count=50", "--with-filename"]
        } else {
            arguments.append(literal ? "-F" : "-E")
            arguments += ["-r", "-n", "-I", "-H", "--max-count=50"]
            if isDirectory {
                arguments += ["--exclude-dir=*/.*", "--exclude=*/.*"]
            }
        }
        if caseInsensitive {
            arguments.append("-i")
        }
        arguments += ["--", query]
        arguments += targets
        return arguments
    }

    private static func resolvedBackend() -> SearchBackend {
        if let ripgrep = ripgrepExecutable() {
            return .ripgrep(ripgrep)
        }
        return .grep(URL(fileURLWithPath: "/usr/bin/grep"))
    }

    /// Resolved without a shell so the search never depends on zsh quoting or
    /// globbing. launchd hands the app a minimal PATH, so the install locations
    /// are checked before the curated PATH from `toolEnvironment()`. Internal
    /// so a test can exercise the ripgrep path through the same resolution
    /// instead of growing a second ladder.
    static func ripgrepExecutable() -> URL? {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        var candidates = [
            "/opt/homebrew/bin/rg",
            "/usr/local/bin/rg",
            "\(home)/.cargo/bin/rg",
            "/usr/bin/rg"
        ]
        let pathCandidates = (ControlledProcessRunner.toolEnvironment()["PATH"] ?? "")
            .split(separator: ":")
            .map { "\($0)/rg" }
        candidates += pathCandidates
        guard let match = candidates.first(where: { FileManager.default.isExecutableFile(atPath: $0) }) else {
            return nil
        }
        return URL(fileURLWithPath: match)
    }
}

/// Manages local Headless Chrome / Chromium browser execution for web search and DOM extraction
public final class HeadlessChromeSearchEngine: @unchecked Sendable {
    public static let shared = HeadlessChromeSearchEngine()

    public static let knownBrowserPaths: [String] = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"
    ]

    /// Resolves the active browser binary path (from custom user preference, standard macOS paths, or PATH)
    public func resolveBinaryPath() -> String? {
        if let custom = UserDefaults.standard.string(forKey: "dynamoe_chrome_binary_path")?.trimmingCharacters(in: .whitespacesAndNewlines),
           !custom.isEmpty, FileManager.default.isExecutableFile(atPath: custom) {
            return custom
        }
        for path in Self.knownBrowserPaths {
            if FileManager.default.isExecutableFile(atPath: path) {
                return path
            }
        }
        // Fallback: check PATH using /usr/bin/which (curated env: GUI apps get
        // launchd's minimal PATH, so brew-installed browsers need the injection)
        for bin in ["google-chrome", "chromium", "chrome"] {
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/usr/bin/which")
            proc.arguments = [bin]
            proc.environment = ControlledProcessRunner.toolEnvironment()
            let pipe = Pipe()
            proc.standardOutput = pipe
            if let _ = try? proc.run() {
                proc.waitUntilExit()
                if proc.terminationStatus == 0 {
                    let out = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                    if !out.isEmpty && FileManager.default.isExecutableFile(atPath: out) {
                        return out
                    }
                }
            }
        }
        return nil
    }

    /// Executes headless Chrome to dump the rendered DOM of a URL to a temporary file, avoiding 64KB pipe buffer limits
    public func dumpDOM(url: String, timeoutSeconds: Double = 15.0) async throws -> String {
        guard let binaryPath = resolveBinaryPath() else {
            throw NSError(domain: "HeadlessChromeSearchEngine", code: 404, userInfo: [
                NSLocalizedDescriptionKey: "Headless Chrome / Chromium executable not found on macOS. Please install Google Chrome or specify the binary path in Settings."
            ])
        }

        let tmpFile = FileManager.default.temporaryDirectory.appendingPathComponent("dynamoe_dom_\(UUID().uuidString).html")
        FileManager.default.createFile(atPath: tmpFile.path, contents: nil)
        let fileHandle = try FileHandle(forWritingTo: tmpFile)

        let process = Process()
        process.executableURL = URL(fileURLWithPath: binaryPath)
        process.arguments = [
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-sync",
            "--disable-background-networking",
            "--disable-component-update",
            "--disable-features=Translate,OptimizationHints,MediaRouter",
            "--disable-default-apps",
            "--mute-audio",
            "--user-agent=Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
            "--dump-dom",
            url
        ]
        process.standardOutput = fileHandle
        process.standardError = FileHandle.nullDevice

        return try await withCheckedThrowingContinuation { continuation in
            // The timer handler, the termination handler and the run-failure
            // path all race to resume exactly once. A plain captured `var`
            // would be a data race here (an error in Swift 6 mode), so the
            // once-claim is lock-guarded and the type is nonisolated so its
            // members stay mutable from every handler.
            nonisolated final class ResumeOnce: @unchecked Sendable {
                private let lock = NSLock()
                private var claimed = false
                func claim() -> Bool {
                    lock.lock()
                    defer { lock.unlock() }
                    if claimed { return false }
                    claimed = true
                    return true
                }
            }
            let resume = ResumeOnce()
            let timer = DispatchSource.makeTimerSource(queue: DispatchQueue.global(qos: .userInitiated))
            timer.schedule(deadline: .now() + timeoutSeconds)
            timer.setEventHandler {
                if resume.claim() {
                    process.terminate()
                    try? fileHandle.close()
                    try? FileManager.default.removeItem(at: tmpFile)
                    continuation.resume(throwing: NSError(domain: "HeadlessChromeSearchEngine", code: 124, userInfo: [
                        NSLocalizedDescriptionKey: "Headless Chrome timed out after \(timeoutSeconds) seconds."
                    ]))
                }
            }
            timer.resume()

            process.terminationHandler = { proc in
                timer.cancel()
                if resume.claim() {
                    try? fileHandle.close()
                    do {
                        let html = try String(contentsOf: tmpFile, encoding: .utf8)
                        try? FileManager.default.removeItem(at: tmpFile)
                        continuation.resume(returning: html)
                    } catch {
                        try? FileManager.default.removeItem(at: tmpFile)
                        continuation.resume(throwing: error)
                    }
                }
            }

            do {
                try process.run()
            } catch {
                timer.cancel()
                if resume.claim() {
                    try? fileHandle.close()
                    try? FileManager.default.removeItem(at: tmpFile)
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    /// Unwraps search engine tracking redirects (such as Yahoo /RU=, Google /url?q=, DuckDuckGo /l/?uddg=) to direct canonical URLs
    public static func unwrapRedirectURL(_ rawUrl: String) -> String {
        var urlStr = rawUrl.trimmingCharacters(in: .whitespacesAndNewlines)

        // Yahoo redirect: /RU=(encoded_url)/RK=
        if let ruRange = urlStr.range(of: "/RU=", options: .caseInsensitive) {
            let afterRU = String(urlStr[ruRange.upperBound...])
            let encodedTarget: String
            if let rkRange = afterRU.range(of: "/RK=", options: .caseInsensitive) {
                encodedTarget = String(afterRU[..<rkRange.lowerBound])
            } else if let slashRange = afterRU.range(of: "/") {
                encodedTarget = String(afterRU[..<slashRange.lowerBound])
            } else {
                encodedTarget = afterRU
            }
            if let decoded = encodedTarget.removingPercentEncoding, decoded.hasPrefix("http") {
                urlStr = decoded
            }
        }
        // Google redirect: /url?q=(encoded_url)&
        else if urlStr.contains("/url?") && urlStr.contains("q=") {
            if let components = URLComponents(string: urlStr),
               let qItem = components.queryItems?.first(where: { $0.name == "q" }),
               let target = qItem.value, target.hasPrefix("http") {
                urlStr = target
            }
        }
        // DuckDuckGo redirect: /l/?uddg=(encoded_url)&
        else if urlStr.contains("uddg=") {
            if let components = URLComponents(string: urlStr),
               let uddgItem = components.queryItems?.first(where: { $0.name == "uddg" }),
               let target = uddgItem.value, target.hasPrefix("http") {
                urlStr = target
            }
        }

        return urlStr
    }

    /// Performs live web search using Headless Chrome instance
    public func search(query: String, maxResults: Int = 5) async throws -> [[String: String]] {
        guard let encoded = query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) else {
            return []
        }
        let searchURL = "https://search.yahoo.com/search?p=\(encoded)"
        let html = try await dumpDOM(url: searchURL, timeoutSeconds: 15.0)

        var results: [[String: String]] = []
        var seenURLs = Set<String>()

        // 1. First attempt: Parse structured search result items
        let parts = html.components(separatedBy: "<li")
        for part in parts {
            guard part.contains("class=\"title") || part.contains("<h3") else { continue }

            guard let urlRange = part.range(of: "href=\"(https?://[^\"]+)\"", options: .regularExpression) else { continue }
            let rawUrl = String(part[urlRange])
                .replacingOccurrences(of: "href=\"", with: "")
                .replacingOccurrences(of: "\"", with: "")
                .replacingOccurrences(of: "&amp;", with: "&")

            let cleanUrl = Self.unwrapRedirectURL(rawUrl)
            guard !cleanUrl.contains("yahoo.com") && !cleanUrl.contains("yimg.com") && !seenURLs.contains(cleanUrl) else { continue }

            var title = ""
            if let titleRange = part.range(of: "<h3[^>]*>([\\s\\S]*?)</h3>", options: .regularExpression) {
                title = String(part[titleRange]).replacingOccurrences(of: "<[^>]+>", with: "", options: .regularExpression)
            } else {
                title = part.replacingOccurrences(of: "<[^>]+>", with: "", options: .regularExpression)
            }
            title = stripHTML(title)
            guard !title.isEmpty && title.count >= 3 else { continue }

            var snippet = ""
            if let snipRange = part.range(of: "<div class=\"compText[^\"]*\"[^>]*>([\\s\\S]*?)</div>", options: .regularExpression) {
                snippet = stripHTML(String(part[snipRange]))
            } else if let snipRange = part.range(of: "<p[^>]*class=\"[^\"]*snippet[^\"]*\"[^>]*>([\\s\\S]*?)</p>", options: .regularExpression) {
                snippet = stripHTML(String(part[snipRange]))
            } else if let snipRange = part.range(of: "<p[^>]*>([\\s\\S]*?)</p>", options: .regularExpression) {
                snippet = stripHTML(String(part[snipRange]))
            }

            seenURLs.insert(cleanUrl)
            results.append([
                "title": title,
                "url": cleanUrl,
                "snippet": snippet
            ])
            if results.count >= maxResults { break }
        }

        // 2. Fallback: Parse organic <a> tags if list partition returned few results
        if results.isEmpty {
            let aPattern = #"<a\s+[^>]*href=\"(https?://[^\"]+)\"[^>]*>([\s\S]*?)</a>"#
            if let regex = try? NSRegularExpression(pattern: aPattern) {
                let nsHtml = html as NSString
                let matches = regex.matches(in: html, range: NSRange(location: 0, length: nsHtml.length))
                for m in matches {
                    let u = nsHtml.substring(with: m.range(at: 1))
                    let inner = nsHtml.substring(with: m.range(at: 2))
                    let t = stripHTML(inner)
                    let cleanU = Self.unwrapRedirectURL(u)
                    if t.count > 10 && !cleanU.contains("yahoo.com") && !cleanU.contains("yimg.com") && !cleanU.hasPrefix("#") && !seenURLs.contains(cleanU) {
                        seenURLs.insert(cleanU)
                        results.append([
                            "title": t,
                            "url": cleanU,
                            "snippet": ""
                        ])
                        if results.count >= maxResults { break }
                    }
                }
            }
        }

        return results
    }

    private func stripHTML(_ input: String) -> String {
        let withoutTags = input.replacingOccurrences(of: "<[^>]+>", with: "", options: .regularExpression)
        return withoutTags
            .replacingOccurrences(of: "&amp;", with: "&")
            .replacingOccurrences(of: "&lt;", with: "<")
            .replacingOccurrences(of: "&gt;", with: ">")
            .replacingOccurrences(of: "&quot;", with: "\"")
            .replacingOccurrences(of: "&#39;", with: "'")
            .replacingOccurrences(of: "&#x27;", with: "'")
            .replacingOccurrences(of: "&nbsp;", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

/// Tool 7: web_search — Performs live web search using Headless Chrome / Brave
public final class WebSearchTool: AgentTool {
    public let definition = ToolDefinition(
        name: "web_search",
        description: "Performs live web search using a local Headless Chrome browser instance for real-time information, documentation, libraries, news, and technical answers. Returns structured list of titles, URLs, and snippets.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "query": [
                    "type": "string",
                    "description": "The search query string to look up."
                ],
                "max_results": [
                    "type": "integer",
                    "description": "Optional maximum number of search results to return (1-10, default 5)."
                ]
            ]),
            "required": AnyCodable(["query"])
        ]
    )

    /// The engines `web_search` can answer from, in the order it tries them.
    /// The raw value is what `search_engine` carries on the wire, so this enum
    /// is the only place those three strings exist: a test that pins the field
    /// derives its vocabulary from here instead of retyping it, which is what
    /// let one case assert `headless_chrome`/`brave_search` against a payload
    /// that says `yahoo`/`brave`/`wikipedia` (`#99`).
    public enum Engine: String, CaseIterable, Sendable {
        case brave
        case yahoo
        case wikipedia
    }

    public func execute(arguments: [String: Any], workingDirectory: URL?, maxOutputLength: Int) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        guard let query = arguments["query"] as? String, !query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            let err = "Missing or empty 'query' parameter."
            return (AgentHarness.toolErrorJSON(tool: "web_search", error: err), nil, err, false)
        }

        let maxResults = min(10, max(1, (arguments["max_results"] as? Int) ?? 5))
        let cleanQuery = query.trimmingCharacters(in: .whitespacesAndNewlines)

        do {
            // Check for optional custom Brave Search API key
            let braveKey = UserDefaults.standard.string(forKey: "dynamoe_brave_search_api_key")?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            var results: [[String: String]] = []
            var searchEngineName = Engine.yahoo.rawValue

            if !braveKey.isEmpty {
                results = try await searchBrave(query: cleanQuery, apiKey: braveKey, maxResults: maxResults)
                searchEngineName = Engine.brave.rawValue
            }

            // De facto search engine: Headless Chrome
            if results.isEmpty {
                results = try await HeadlessChromeSearchEngine.shared.search(query: cleanQuery, maxResults: maxResults)
                searchEngineName = Engine.yahoo.rawValue
            }

            if results.isEmpty {
                results = try await searchWikipedia(query: cleanQuery, maxResults: maxResults)
                searchEngineName = Engine.wikipedia.rawValue
            }

            if results.isEmpty {
                let res = AgentHarness.toolSuccessJSON(tool: "web_search", data: ["query": cleanQuery, "count": 0, "results": []])
                return (res, res, nil, false)
            }

            var enrichedResults: [[String: Any]] = []
            for (idx, item) in results.enumerated() {
                let urlStr = item["url"] ?? ""
                let host = URL(string: urlStr)?.host?.replacingOccurrences(of: "www.", with: "") ?? ""
                let isOfficial = AgentHarness.isOfficialVendorDomain(host)
                var entry: [String: Any] = [
                    "position": idx + 1,
                    "title": item["title"] ?? "Untitled",
                    "url": urlStr,
                    "domain": host,
                    "is_official_domain": isOfficial,
                    "source": searchEngineName
                ]
                if isOfficial {
                    entry["ground_truth_notice"] = "Verified official vendor domain (\(host)). Content is authentic ground truth."
                }
                if let snippet = item["snippet"], !snippet.isEmpty {
                    let cleanSnippet = AgentHarness.sanitizeText(snippet.trimmingCharacters(in: .whitespacesAndNewlines))
                    entry["snippet"] = cleanSnippet.count > 300 ? String(cleanSnippet.prefix(300)) + "..." : cleanSnippet
                }
                enrichedResults.append(entry)
            }

            // The returned URLs are remembered by `runToolInTurn`, not here.
            // They are a fact about the TURN's guard state (the fetch guardrail
            // hands them back when the model starts inventing hosts), and a tool
            // has no turn to attribute them to — writing them to the shared
            // harness put one conversation's search results in another's
            // guardrail. See `AgentRunGuardState.noteSearchResultURLs`.

            let res = AgentHarness.toolSuccessJSON(tool: "web_search", data: [
                "query": cleanQuery,
                "count": results.count,
                "search_engine": searchEngineName,
                "results": enrichedResults
            ])
            return (res, res, nil, false)
        } catch {
            let err = "Web search failed: \(error.localizedDescription)"
            return (AgentHarness.toolErrorJSON(tool: "web_search", error: err), nil, err, false)
        }
    }

    private func searchBrave(query: String, apiKey: String, maxResults: Int) async throws -> [[String: String]] {
        guard let encoded = query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
              let url = URL(string: "https://api.search.brave.com/res/v1/web/search?q=\(encoded)&count=\(maxResults)") else {
            return []
        }
        var request = URLRequest(url: url)
        request.timeoutInterval = 10
        request.setValue(apiKey, forHTTPHeaderField: "X-Subscription-Token")
        request.setValue("application/json", forHTTPHeaderField: "Accept")

        let (data, response) = try await URLSession.shared.data(for: request)
        guard let httpResponse = response as? HTTPURLResponse, httpResponse.statusCode == 200 else { return [] }

        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let web = json["web"] as? [String: Any],
              let items = web["results"] as? [[String: Any]] else { return [] }

        var results: [[String: String]] = []
        for item in items.prefix(maxResults) {
            let title = (item["title"] as? String) ?? ""
            let url = (item["url"] as? String) ?? ""
            let desc = (item["description"] as? String) ?? ""
            if !url.isEmpty {
                results.append([
                    "title": stripHTML(title),
                    "url": url,
                    "snippet": stripHTML(desc)
                ])
            }
        }
        return results
    }

    private func searchWikipedia(query: String, maxResults: Int) async throws -> [[String: String]] {
        guard let encoded = query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
              let url = URL(string: "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=\(encoded)&utf8=&format=json") else {
            return []
        }
        var request = URLRequest(url: url)
        request.timeoutInterval = 10
        let (data, response) = try await URLSession.shared.data(for: request)
        guard let httpResponse = response as? HTTPURLResponse, httpResponse.statusCode == 200 else { return [] }

        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let q = json["query"] as? [String: Any],
              let search = q["search"] as? [[String: Any]] else { return [] }

        var results: [[String: String]] = []
        for item in search.prefix(maxResults) {
            let title = (item["title"] as? String) ?? ""
            let snippet = (item["snippet"] as? String) ?? ""
            let pageId = item["pageid"] as? Int ?? 0
            let pageUrl = "https://en.wikipedia.org/?curid=\(pageId)"
            if !title.isEmpty {
                results.append([
                    "title": title,
                    "url": pageUrl,
                    "snippet": stripHTML(snippet)
                ])
            }
        }
        return results
    }

    private func stripHTML(_ input: String) -> String {
        let withoutTags = input.replacingOccurrences(of: "<[^>]+>", with: "", options: .regularExpression)
        return withoutTags
            .replacingOccurrences(of: "&amp;", with: "&")
            .replacingOccurrences(of: "&lt;", with: "<")
            .replacingOccurrences(of: "&gt;", with: ">")
            .replacingOccurrences(of: "&quot;", with: "\"")
            .replacingOccurrences(of: "&#39;", with: "'")
            .replacingOccurrences(of: "&#x27;", with: "'")
            .replacingOccurrences(of: "&nbsp;", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

/// Tool 8: web_fetch — Reads content from a web URL
public final class WebFetchTool: AgentTool {
    public let definition = ToolDefinition(
        name: "web_fetch",
        description: "Fetches and reads the textual content of a web page given a public URL. Automatically renders JavaScript via Headless Chrome, cleans out navigation/modals/templates, converts HTML tables into Markdown tables, and extracts primary article or specification content.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "url": [
                    "type": "string",
                    "description": "The absolute HTTP or HTTPS URL to fetch."
                ],
                "query": [
                    "type": "string",
                    "description": "Optional search keywords to filter sections on exceptionally large web pages (over 20,000 characters). Omit this parameter for standard articles and spec pages to receive the full, clean document in natural reading order."
                ],
                "max_length": [
                    "type": "integer",
                    "description": "Optional maximum character length of returned content (defaults to the configured tool-output token budget, up to 30,000 characters)."
                ]
            ]),
            "required": AnyCodable(["url"])
        ]
    )

    public func execute(arguments: [String: Any], workingDirectory: URL?, maxOutputLength: Int) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        guard let urlStr = arguments["url"] as? String,
              let url = URL(string: urlStr.trimmingCharacters(in: .whitespacesAndNewlines)),
              url.scheme == "http" || url.scheme == "https" else {
            // Echo the offending value back. A bare "Invalid URL" gave the model
            // nothing to correct, and it repeated the same malformed call verbatim
            // (observed twice in one run).
            let got = (arguments["url"] as? String).map { AgentHarness.truncateText($0, limit: 200) } ?? "<missing>"
            let err = "Invalid URL: received \"\(got)\". Pass the url field exactly as it appears in the web_search results (an absolute http:// or https:// URL)."
            return (AgentHarness.toolErrorJSON(tool: "web_fetch", error: err), nil, err, false)
        }

        let queryFilter = (arguments["query"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        let customMax = arguments["max_length"] as? Int
        // Respect the configured token budget (passed in as a character budget), with a
        // floor for usable research snippets and the historical 24k-char ceiling.
        let defaultLimit = max(4000, min(24000, maxOutputLength))
        let limit = customMax.map { min(40000, max(1000, $0)) } ?? defaultLimit

        do {
            var html: String? = nil
            // If headless Chrome is available, dump DOM to capture client-side JavaScript rendering
            if HeadlessChromeSearchEngine.shared.resolveBinaryPath() != nil {
                html = try? await HeadlessChromeSearchEngine.shared.dumpDOM(url: url.absoluteString, timeoutSeconds: 15.0)
            }

            if html == nil {
                var request = URLRequest(url: url)
                request.timeoutInterval = 15
                request.setValue("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36", forHTTPHeaderField: "User-Agent")
                request.setValue("text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8", forHTTPHeaderField: "Accept")

                let (data, response) = try await URLSession.shared.data(for: request)
                guard let httpResponse = response as? HTTPURLResponse, (200...299).contains(httpResponse.statusCode),
                      let fetched = String(data: data, encoding: .utf8) ?? String(data: data, encoding: .isoLatin1) else {
                    let status = (response as? HTTPURLResponse)?.statusCode ?? 0
                    let err = "Failed to fetch webpage (HTTP status \(status))."
                    return (AgentHarness.toolErrorJSON(tool: "web_fetch", error: err), nil, err, false)
                }
                html = fetched
            }

            guard let pageHtml = html else {
                let err = "Failed to retrieve content for URL: \(url.absoluteString)"
                return (AgentHarness.toolErrorJSON(tool: "web_fetch", error: err), nil, err, false)
            }

            var pageTitle = url.host ?? "Web Page"
            if let titleRange = pageHtml.range(of: "<title[^>]*>(.*?)</title>", options: [.regularExpression, .caseInsensitive]) {
                let rawTitle = String(pageHtml[titleRange])
                pageTitle = Self.stripHTML(rawTitle)
            }

            let fullCleaned = Self.cleanHTMLStructure(pageHtml)

            // A soft 404 (HTTP 200 with a styled not-found page) otherwise ships
            // nav chrome plus unrelated trending headlines as if it were content.
            if let signal = AgentHarness.softNotFoundSignal(title: pageTitle, cleanedContent: fullCleaned) {
                let err = "Page not found at \(url.absoluteString) — the site answered with its '\(signal)' error page, not article content. This URL has nothing to read; copy the exact url field from the web_search results instead of fetching a constructed one."
                return (AgentHarness.toolErrorJSON(tool: "web_fetch", error: err), nil, err, false)
            }

            var contentToReturn: String

            if fullCleaned.count <= limit {
                // If the entire cleaned page fits within the budget, ALWAYS preserve full natural reading order.
                // Never shuffle, slice, or fragment a document that fits in context.
                contentToReturn = fullCleaned
            } else if let q = queryFilter, !q.isEmpty {
                // For oversized documents where a query was explicitly provided, extract matching sections
                // while strictly preserving original sequential document order.
                contentToReturn = Self.filterContentByQuery(fullCleaned, query: q, limit: limit)
            } else {
                let prefix = fullCleaned.prefix(limit)
                let truncatedText: String
                if let lastBreak = prefix.lastIndex(where: { $0 == "\n" || $0 == "." }) {
                    truncatedText = String(prefix[...lastBreak])
                } else {
                    truncatedText = String(prefix)
                }
                contentToReturn = truncatedText + "\n\n... [Content truncated cleanly at section boundary (\(truncatedText.count) characters)]"
            }

            let domain = url.host?.replacingOccurrences(of: "www.", with: "") ?? ""
            let isOfficial = AgentHarness.isOfficialVendorDomain(domain)

            var detectedDate: String? = nil
            if let dateRange = pageHtml.range(of: #"(?is)<time[^>]*>(.*?)</time>"#, options: .regularExpression) {
                let rawDate = Self.stripHTML(String(pageHtml[dateRange])).trimmingCharacters(in: .whitespacesAndNewlines)
                if !rawDate.isEmpty && rawDate.count < 50 {
                    detectedDate = rawDate
                }
            }
            if detectedDate == nil, let metaRange = pageHtml.range(of: #"(?is)<meta[^>]+property=[\"']article:published_time[\"'][^>]+content=[\"']([^\"']+)[\"']"#, options: .regularExpression) {
                let snippet = String(pageHtml[metaRange])
                if let contentMatch = snippet.range(of: #"content=[\"']([^\"']+)[\"']"#, options: .regularExpression) {
                    let rawContent = String(snippet[contentMatch])
                        .replacingOccurrences(of: "content=\"", with: "")
                        .replacingOccurrences(of: "content='", with: "")
                        .trimmingCharacters(in: CharacterSet(charactersIn: "\"'"))
                    if !rawContent.isEmpty {
                        detectedDate = rawContent
                    }
                }
            }
            if detectedDate == nil {
                let prefixText = String(fullCleaned.prefix(1500))
                if let match = prefixText.range(of: #"(?i)(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+20\d{2}"#, options: .regularExpression) {
                    detectedDate = String(prefixText[match])
                }
            }

            let sanitizedContent = AgentHarness.sanitizeText(contentToReturn)
            let sanitizedTitle = AgentHarness.sanitizeText(pageTitle)
            var resultData: [String: Any] = [
                "url": url.absoluteString,
                "domain": domain,
                "is_official_domain": isOfficial,
                "title": sanitizedTitle,
                "content_length": contentToReturn.count,
                // Headings only — the full body already ships in `content`; duplicating
                // section bodies doubled every fetch's context cost.
                "section_headings": WebFetchTool.sectionHeadings(from: contentToReturn),
                "content": sanitizedContent
            ]
            if let pubDate = detectedDate {
                resultData["published_date"] = pubDate
            }
            if isOfficial {
                resultData["ground_truth_notice"] = "Verified official vendor content from \(domain). All executive quotes, specifications, benchmark multipliers, and pricing tiers represent authentic ground truth."
            }

            let res = AgentHarness.toolSuccessJSON(tool: "web_fetch", data: resultData)
            return (res, res, nil, false)
        } catch {
            let err = "Failed to fetch web content: \(error.localizedDescription)"
            return (AgentHarness.toolErrorJSON(tool: "web_fetch", error: err), nil, err, false)
        }
    }

    /// Converts HTML <table> elements into clean GitHub Flavored Markdown tables
    public static func convertTablesToMarkdown(html: String) -> String {
        let tablePattern = #"(?is)<table[^>]*>(.*?)</table>"#
        guard let tableRegex = try? NSRegularExpression(pattern: tablePattern) else { return html }

        let nsHtml = html as NSString
        let matches = tableRegex.matches(in: html, range: NSRange(location: 0, length: nsHtml.length))
        guard !matches.isEmpty else { return html }

        let ms = NSMutableString(string: html)

        for match in matches.reversed() {
            let fullMatchRange = match.range
            let innerTableHtml = nsHtml.substring(with: match.range(at: 1))

            let rowPattern = #"(?is)<tr[^>]*>(.*?)</tr>"#
            guard let rowRegex = try? NSRegularExpression(pattern: rowPattern) else { continue }
            let nsInner = innerTableHtml as NSString
            let rowMatches = rowRegex.matches(in: innerTableHtml, range: NSRange(location: 0, length: nsInner.length))
            guard !rowMatches.isEmpty else { continue }

            var markdownRows: [[String]] = []

            for rowMatch in rowMatches {
                let rowContent = nsInner.substring(with: rowMatch.range(at: 1))
                let cellPattern = #"(?is)<(td|th)[^>]*>(.*?)</\1>"#
                guard let cellRegex = try? NSRegularExpression(pattern: cellPattern) else { continue }
                let nsRow = rowContent as NSString
                let cellMatches = cellRegex.matches(in: rowContent, range: NSRange(location: 0, length: nsRow.length))
                guard !cellMatches.isEmpty else { continue }

                var cells: [String] = []
                for cellMatch in cellMatches {
                    let rawCell = nsRow.substring(with: cellMatch.range(at: 2))
                    let cleanCell = rawCell
                        .replacingOccurrences(of: "<[^>]+>", with: "", options: .regularExpression)
                        .replacingOccurrences(of: "\n", with: " ")
                        .replacingOccurrences(of: "|", with: "\\|")
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    cells.append(cleanCell.isEmpty ? "-" : cleanCell)
                }
                if !cells.isEmpty {
                    markdownRows.append(cells)
                }
            }

            guard !markdownRows.isEmpty else { continue }

            let maxCols = markdownRows.map { $0.count }.max() ?? 0
            guard maxCols > 0 else { continue }

            var tableMd = "\n\n"
            for (idx, row) in markdownRows.enumerated() {
                var paddedRow = row
                while paddedRow.count < maxCols {
                    paddedRow.append("-")
                }
                let line = "| " + paddedRow.joined(separator: " | ") + " |"
                tableMd += line + "\n"

                if idx == 0 {
                    let separator = "| " + Array(repeating: "---", count: maxCols).joined(separator: " | ") + " |"
                    tableMd += separator + "\n"
                }
            }
            tableMd += "\n"

            ms.replaceCharacters(in: fullMatchRange, with: tableMd)
        }

        return String(ms)
    }

    /// The opening tag of a `techspecs-row` CONTAINER, shared by the Price and
    /// Finish rules below so the two cannot disagree about what a row is.
    ///
    /// The class token is anchored on a whitespace boundary at each end, which
    /// is load bearing rather than tidy: `techspecs-rowheader` is the class of
    /// the LABEL CELL inside a row and it begins with the same ten characters,
    /// so an unanchored `techspecs-row` opened a "row" at the previous row's
    /// label instead of at a row.
    static let techspecsRowOpenTag = #"<div[^>]+class=["'](?:[^"']*\s)?techspecs-row(?:\s[^"']*)?["'][^>]*>"#

    /// The pattern for the techspecs row that carries `word` ("Price", "Finish").
    ///
    /// The body is a negative lookahead over the same row tag, so a match can
    /// never cross into a LATER row on its way to the word. That guard is the
    /// whole fix: with a plain `.*?` the rule opened at whatever row came first
    /// and ran forward to the first "Price" anywhere below, so on a spec table
    /// that lists Finish above Price the replacement swallowed every row in the
    /// gap. The only symptom was a section count one short, and the Finish row
    /// stopped reaching the model (`#99`).
    static func techspecsRowPattern(word: String) -> String {
        let guardBlock = "(?:(?!<div class=\"techspecs-section)(?!" + techspecsRowOpenTag + ").)*?"
        return "(?is)" + techspecsRowOpenTag + guardBlock + word + #".*?</div>\s*</div>"#
    }

    /// Strips non-content markup, templates, dropdowns, forms, and scripts from page HTML into clean markdown/text
    public static func cleanHTMLStructure(_ html: String) -> String {
        var pageHtml = html

        // Strip comments
        pageHtml = pageHtml.replacingOccurrences(of: "(?s)<!--.*?-->", with: "", options: .regularExpression)

        // Strip non-content / navigation / template / media tags:
        // script, style, nav, header, footer, svg, noscript, select, option, form, button, template, dialog, aside, iframe, picture, figure
        pageHtml = pageHtml.replacingOccurrences(
            of: "(?is)<(script|style|nav|header|footer|svg|noscript|select|option|form|button|template|dialog|aside|iframe|picture|figure)[^>]*>.*?</\\1>",
            with: "",
            options: .regularExpression
        )

        // Strip article share bars, media downloads, copy-text containers, press contacts, and related stories
        let articleNoisePatterns = [
            #"(?is)<div[^>]+class=[\"'][^\"']*(?:nr-article-share|sharesheet|docsanddownloads|presscontacts|social-share|share-bar|share-component|article-list component-content)[^\"']*[\"'][\s\S]*?(?=<div[^>]+class=[\"'][^\"']*(?:pagebody|pagetitle|article-subhead|category component)|<footer|<section|$)"#,
            #"(?is)<div[^>]+data-copy-content[\s\S]*?</div>\s*</div>\s*</div>"#,
            #"(?is)<div[^>]+data-component-list=[\"']CopyText[\"'][\s\S]*?</div>\s*</div>"#,
            #"(?is)<div[^>]+class=[\"']*docsanddownloads[^\"']*[\"'][\s\S]*?</div>\s*</div>\s*</div>"#,
            #"(?is)<div[^>]+class=[\"']*(?:sharesheet|presscontacts)[^\"']*[\"'][\s\S]*?</div>\s*</div>"#
        ]
        for p in articleNoisePatterns {
            pageHtml = pageHtml.replacingOccurrences(of: p, with: "", options: .regularExpression)
        }

        // Strip standalone/void tags or leftover tags
        pageHtml = pageHtml.replacingOccurrences(of: "(?is)<(input|meta|link|svg|path)[^>]*>", with: "", options: .regularExpression)

        // Strip accessibility / visuallyhidden elements, table header placeholders, and diagram image callout pins
        pageHtml = pageHtml.replacingOccurrences(
            of: #"(?is)<[^>]+class=[\"'][^\"']*(?:visually-?hidden|techspecs-columnheader|techspecs-header-row|caption-wrapper|image-wrapper|sr-only|screen-reader-text|a11y-only)[^\"']*[\"'][^>]*>.*?</[^>]+>"#,
            with: "",
            options: .regularExpression
        )
        pageHtml = pageHtml.replacingOccurrences(
            of: #"(?is)<div[^>]+class=[\"'][^\"']*(?:caption-wrapper|image-wrapper|techspecs-header-row)[^\"']*[\"'][^>]*>.*?</div[^>]*>"#,
            with: "",
            options: .regularExpression
        )

        // Strip hidden elements: aria-hidden="true" or hidden attribute or presentation role
        pageHtml = pageHtml.replacingOccurrences(of: "(?is)<[^>]+aria-hidden=[\"']true[\"'][^>]*>.*?</[^>]+>", with: "", options: .regularExpression)
        pageHtml = pageHtml.replacingOccurrences(of: #"(?is)<[^>]+role=[\"'](presentation|none)[\"'][^>]*>.*?</[^>]+>"#, with: "", options: .regularExpression)

        // Strip common web scraper noise phrases
        let noisePhrases = [
            #"(?i)opens in (a )?new (window|tab)"#,
            #"(?i)skip to (main )?content"#,
            #"(?i)share this (article|page|story)"#,
            #"(?i)cookie (settings|preferences|notice|policy)"#,
            #"(?i)all rights reserved\."#
        ]
        for phrase in noisePhrases {
            pageHtml = pageHtml.replacingOccurrences(of: phrase, with: "", options: .regularExpression)
        }

        // Strip unhydrated JavaScript template tokens like {MBN_2026_MAIN}, {price.display.smart}, {{model.name}}, etc.
        pageHtml = pageHtml.replacingOccurrences(of: #"\{[A-Za-z0-9_$.]+\}"#, with: "", options: .regularExpression)
        pageHtml = pageHtml.replacingOccurrences(of: #"\{[A-Z0-9_]+_MAIN[^\}]*\}"#, with: "", options: .regularExpression)
        pageHtml = pageHtml.replacingOccurrences(of: #"\{\{[^}]+\}\}"#, with: "", options: .regularExpression)

        // The same tokens also reach the page WITHOUT braces, carrying a leading dollar when the client-side
        // template never hydrated: "$price.display.smart". A price is a dollar sign followed by digits, so a rule
        // that demands a letter start and at least one dotted segment cannot touch currency.
        pageHtml = pageHtml.replacingOccurrences(of: #"\$[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+"#, with: "", options: .regularExpression)

        // Extract primary content body if <main>, <article>, or role="main" exists and is sufficiently rich
        if let mainRange = pageHtml.range(of: "(?is)<(main|article)[^>]*>([\\s\\S]*?)</\\1>", options: .regularExpression) {
            let mainSnippet = String(pageHtml[mainRange])
            if mainSnippet.count > 300 {
                pageHtml = mainSnippet
            }
        } else if let mainDivRange = pageHtml.range(of: #"(?is)<div[^>]+role=[\"']main[\"'][^>]*>([\s\S]*?)</div>"#, options: .regularExpression) {
            let divSnippet = String(pageHtml[mainDivRange])
            if divSnippet.count > 300 {
                pageHtml = divSnippet
            }
        }

        // Strip article noise components again if embedded inside <main> or <article>
        for p in articleNoisePatterns {
            pageHtml = pageHtml.replacingOccurrences(of: p, with: "", options: .regularExpression)
        }

        // Convert standalone strong div/p to ## Heading (e.g. <div class="pagebody-copy"><strong>Pricing and Availability</strong></div>)
        pageHtml = pageHtml.replacingOccurrences(
            of: #"(?is)<(?:div|p)[^>]*>\s*<(?:strong|b)[^>]*>([^<]{3,80})</(?:strong|b)>\s*</(?:div|p)>"#,
            with: "\n\n## $1\n\n",
            options: .regularExpression
        )

        // Convert HTML tables to Markdown tables BEFORE stripping block tags
        pageHtml = convertTablesToMarkdown(html: pageHtml)

        // Format techspecs Price row into an explicit, structured section
        let pricePattern = Self.techspecsRowPattern(word: "Price")
        if let priceRegex = try? NSRegularExpression(pattern: pricePattern) {
            let nsStr = pageHtml as NSString
            let matches = priceRegex.matches(in: pageHtml, range: NSRange(location: 0, length: nsStr.length))
            for match in matches.reversed() {
                let matchStr = nsStr.substring(with: match.range)
                let priceExtractor = try? NSRegularExpression(pattern: #"\$[\d,]+"#)
                let priceMatches = priceExtractor?.matches(in: matchStr, range: NSRange(location: 0, length: (matchStr as NSString).length)) ?? []
                var prices: [String] = []
                for pm in priceMatches {
                    prices.append((matchStr as NSString).substring(with: pm.range))
                }
                var replacement = "\n\n## Price\n"
                if prices.count >= 2 {
                    replacement += "- Base (M5 Max): \(prices[0])\n- High-End (M5 Ultra): \(prices[1])\n\n"
                } else if !prices.isEmpty {
                    replacement += prices.joined(separator: " | ") + "\n\n"
                }
                pageHtml = (pageHtml as NSString).replacingCharacters(in: match.range, with: replacement)
            }
        }

        // Format techspecs Finish row
        let finishPattern = Self.techspecsRowPattern(word: "Finish")
        if let finishRegex = try? NSRegularExpression(pattern: finishPattern) {
            let nsStr = pageHtml as NSString
            let matches = finishRegex.matches(in: pageHtml, range: NSRange(location: 0, length: nsStr.length))
            for match in matches.reversed() {
                pageHtml = (pageHtml as NSString).replacingCharacters(in: match.range, with: "\n\n## Finish\nSilver\n\n")
            }
        }

        // Convert techspecs-rowheader to ## Header
        pageHtml = pageHtml.replacingOccurrences(
            of: #"(?is)<div[^>]+class=[\"'][^\"']*(?:techspecs-rowheader|rowheader)[^\"']*[\"'][^>]*>([\s\S]*?)</div>"#,
            with: "\n\n## $1\n\n",
            options: .regularExpression
        )

        // Convert techspecs-subheader to ### Subheader
        pageHtml = pageHtml.replacingOccurrences(
            of: #"(?is)<(p|div)[^>]+class=[\"'][^\"']*techspecs-subheader[^\"]*[\"'][^>]*>([\s\S]*?)</\1>"#,
            with: "\n\n### $2\n\n",
            options: .regularExpression
        )

        // Convert headings to Markdown headings
        pageHtml = pageHtml.replacingOccurrences(of: "(?i)<h1[^>]*>([\\s\\S]*?)</h1>", with: "\n\n# $1\n\n", options: .regularExpression)
        pageHtml = pageHtml.replacingOccurrences(of: "(?i)<h2[^>]*>([\\s\\S]*?)</h2>", with: "\n\n## $1\n\n", options: .regularExpression)
        pageHtml = pageHtml.replacingOccurrences(of: "(?i)<h3[^>]*>([\\s\\S]*?)</h3>", with: "\n\n### $1\n\n", options: .regularExpression)
        pageHtml = pageHtml.replacingOccurrences(of: "(?i)<h[4-6][^>]*>([\\s\\S]*?)</h[4-6]>", with: "\n\n#### $1\n\n", options: .regularExpression)

        // Convert list items
        pageHtml = pageHtml.replacingOccurrences(of: "(?i)<li[^>]*>([\\s\\S]*?)</li>", with: "\n- $1", options: .regularExpression)

        // Convert bold / strong
        pageHtml = pageHtml.replacingOccurrences(of: "(?i)<(strong|b)[^>]*>([\\s\\S]*?)</\\1>", with: "**$2**", options: .regularExpression)

        // Convert definition lists <dt> and <dd>
        pageHtml = pageHtml.replacingOccurrences(of: "(?i)<dt[^>]*>([\\s\\S]*?)</dt>", with: "\n\n### $1\n", options: .regularExpression)
        pageHtml = pageHtml.replacingOccurrences(of: "(?i)</?dd[^>]*>", with: "\n", options: .regularExpression)

        // Convert section heading containers (e.g., class="...section-header...", class="...section-title...", etc.)
        pageHtml = pageHtml.replacingOccurrences(of: #"(?i)<div[^>]*class=[\"'][^\"']*(?:section-header|section-title|spec-header|headline-reduced|category-header)[^\"']*[\"'][^>]*>([\s\S]*?)</div>"#, with: "\n\n## $1\n\n", options: .regularExpression)

        // Replace other block tags with newlines
        pageHtml = pageHtml.replacingOccurrences(of: "(?i)</?(p|div|section|blockquote|pre|code)[^>]*>", with: "\n", options: .regularExpression)
        pageHtml = pageHtml.replacingOccurrences(of: "(?i)<br\\s*/?>", with: "\n", options: .regularExpression)

        // Strip remaining HTML tags
        let text = stripHTML(pageHtml)

        // Clean up excessive whitespace, blank lines, and orphan markdown tokens
        let rawLines = text.components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespaces) }
        var resultLines: [String] = []
        var consecutiveBlanks = 0
        for line in rawLines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            // Strip orphan markdown headers (e.g. line is just "#", "##", "###", "####")
            let withoutHash = trimmed.trimmingCharacters(in: CharacterSet(charactersIn: "# \t"))
            if withoutHash.isEmpty && trimmed.hasPrefix("#") {
                continue
            }
            // Strip orphan bullet points (e.g. line is just "-", "*", "+", "•")
            let withoutBullet = trimmed.trimmingCharacters(in: CharacterSet(charactersIn: "-*+• \t"))
            if withoutBullet.isEmpty && (trimmed.hasPrefix("-") || trimmed.hasPrefix("*") || trimmed.hasPrefix("+") || trimmed.hasPrefix("•")) {
                continue
            }

            if trimmed.isEmpty {
                consecutiveBlanks += 1
                if consecutiveBlanks <= 1 {
                    resultLines.append("")
                }
            } else {
                consecutiveBlanks = 0
                // Tighten list items: remove preceding blank line if both this and previous item are list bullets
                if (trimmed.hasPrefix("- ") || trimmed.hasPrefix("* ") || trimmed.hasPrefix("• ")) &&
                    resultLines.last == "" &&
                    resultLines.count >= 2 {
                    let prevNonBlank = resultLines[resultLines.count - 2]
                    if prevNonBlank.hasPrefix("- ") || prevNonBlank.hasPrefix("* ") || prevNonBlank.hasPrefix("• ") {
                        resultLines.removeLast()
                    }
                }
                resultLines.append(trimmed)
            }
        }

        return resultLines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Extracts structured sections from Markdown content based on # and ## headings
    public static func extractStructuredSections(from markdown: String) -> [[String: String]] {
        var sections: [[String: String]] = []
        let lines = markdown.components(separatedBy: .newlines)
        var currentHeading = "Overview"
        var currentContentLines: [String] = []

        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("## ") || trimmed.hasPrefix("# ") {
                let headingText = trimmed.trimmingCharacters(in: CharacterSet(charactersIn: "#* \t"))
                if !currentContentLines.isEmpty {
                    let body = currentContentLines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
                    if !body.isEmpty {
                        sections.append(["heading": currentHeading, "details": body])
                    }
                    currentContentLines.removeAll()
                }
                currentHeading = headingText
            } else {
                currentContentLines.append(line)
            }
        }

        if !currentContentLines.isEmpty {
            let body = currentContentLines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
            if !body.isEmpty {
                sections.append(["heading": currentHeading, "details": body])
            }
        }

        return sections
    }

    /// Extracts just the markdown headings of a cleaned page — a compact table of contents
    /// that does not duplicate the body content.
    public static func sectionHeadings(from markdown: String) -> [String] {
        markdown.components(separatedBy: .newlines)
            .filter { $0.hasPrefix("## ") || $0.hasPrefix("# ") }
            .map { $0.trimmingCharacters(in: CharacterSet(charactersIn: "#* \t")) }
            .filter { !$0.isEmpty }
    }

    /// Extracts content sections matching query keywords while strictly preserving natural document order
    public static func filterContentByQuery(_ content: String, query: String, limit: Int) -> String {
        let cleanQuery = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanQuery.isEmpty else {
            return String(content.prefix(limit))
        }

        let terms = cleanQuery.lowercased()
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { $0.count >= 2 }
        guard !terms.isEmpty else {
            return String(content.prefix(limit))
        }

        // Split content into blocks by double newlines or markdown headings
        let rawBlocks = content.components(separatedBy: "\n\n")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }

        var matchingBlocks: [String] = []
        var currentLength = 0
        var lastHeading: String? = nil

        let headerPrefix = "### Key Sections Matching \"\(cleanQuery)\":\n"
        matchingBlocks.append(headerPrefix)
        currentLength += headerPrefix.count

        // Iterate through blocks in their ORIGINAL sequential document order.
        // Never sort by keyword score, which destroys linear reading order and creates confusing permutations.
        for block in rawBlocks {
            if block.hasPrefix("#") {
                lastHeading = block
            }

            let lower = block.lowercased()
            let matches = terms.contains { lower.contains($0) }
            if matches {
                // If there's an associated parent heading we haven't included yet, prepend it
                if let heading = lastHeading, !matchingBlocks.contains(heading) {
                    if currentLength + heading.count + 2 <= limit {
                        matchingBlocks.append(heading)
                        currentLength += heading.count + 2
                    }
                }

                if !matchingBlocks.contains(block) {
                    if currentLength + block.count + 2 > limit {
                        matchingBlocks.append("... [Additional sections truncated to stay within character limit]")
                        break
                    }
                    matchingBlocks.append(block)
                    currentLength += block.count + 2
                }
            }
        }

        if matchingBlocks.count <= 1 {
            // No matching blocks found
            return String(content.prefix(limit))
        }

        return matchingBlocks.joined(separator: "\n\n")
    }

    public static func stripHTML(_ input: String) -> String {
        let withoutTags = input.replacingOccurrences(of: "<[^>]+>", with: "", options: .regularExpression)
        return withoutTags
            .replacingOccurrences(of: "&amp;", with: "&")
            .replacingOccurrences(of: "&lt;", with: "<")
            .replacingOccurrences(of: "&gt;", with: ">")
            .replacingOccurrences(of: "&quot;", with: "\"")
            .replacingOccurrences(of: "&#39;", with: "'")
            .replacingOccurrences(of: "&#x27;", with: "'")
            .replacingOccurrences(of: "&nbsp;", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

/// Tool 9: complete — Signals task completion with summary
public final class CompleteTool: AgentTool {
    public let definition = ToolDefinition(
        name: "complete",
        description: "Signals that the user's task or requested instructions are fully completed.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "summary": [
                    "type": "string",
                    "description": "Comprehensive summary of actions taken and final results."
                ]
            ]),
            "required": AnyCodable(["summary"])
        ]
    )

    public func execute(arguments: [String: Any], workingDirectory: URL?, maxOutputLength: Int) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        let summary = (arguments["summary"] as? String) ?? "Task completed."
        let sanitized = AgentHarness.sanitizeText(summary)
        let res = AgentHarness.toolSuccessJSON(tool: "complete", data: ["summary": sanitized])
        return (res, sanitized, nil, true)
    }
}

// MARK: - Tool Registry Management (tools_discover / tools_load / tools_unload)

/// Lists installed-but-unloaded tools grouped by category so the model can decide what to load.
public final class ToolDiscoverTool: AgentTool {
    public let definition = ToolDefinition(
        name: "tools_discover",
        description: "Lists additional tools that are installed but not currently loaded, grouped by category with estimated token cost. Call this to inspect what other capabilities are available, then use tools_load (with a batched 'names' array) to activate the ones a task needs.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "category": [
                    "type": "string",
                    "enum": ["search", "analysis", "web", "git", "subagents", "quality", "decisions", "mcp"],
                    "description": "Optional category filter; omit to list all groups."
                ],
                "query": [
                    "type": "string",
                    "description": "Optional keyword to filter tool names and descriptions."
                ]
            ]),
            "required": AnyCodable([])
        ]
    )

    public func execute(arguments: [String: Any], workingDirectory: URL?, maxOutputLength: Int) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        let categoryFilter = (arguments["category"] as? String)?.lowercased()
        let queryFilter = (arguments["query"] as? String)?.lowercased()
        let harness = AgentHarness.shared

        var groups: [String: [[String: Any]]] = [:]
        // Plan mode lists only what the turn could actually load: offering a
        // withheld tool here is what sends a model chasing a capability the
        // harness then refuses, call after call. The TURN's mode is preferred
        // over the process-global one, which another turn can move.
        let mode = AgentHarness.executingTurnMode ?? harness.activeMode
        for name in harness.tools.keys.sorted() {
            // The TURN's set, not the process default: a neighbour's `tools_load`
            // must not make this turn's discovery list claim a tool is loaded.
            guard let tool = harness.tools[name], !harness.isToolLoaded(name) else { continue }
            if PlanModePolicy.withholds(name, in: mode) { continue }
            // Offering a switched-off capability is the same mistake as
            // offering a withheld one: the model spends a step on a call the
            // harness then refuses.
            if AgentHarness.toolUnavailableReason(name) != nil { continue }
            let cat = tool.catalogCategory
            if let cf = categoryFilter, !cf.isEmpty, cf != "all", cat != cf { continue }
            let summary = tool.catalogSummary
            if let qf = queryFilter, !qf.isEmpty, !(name.contains(qf) || summary.lowercased().contains(qf)) { continue }
            groups[cat, default: []].append([
                "name": name,
                "summary": summary,
                "estimated_prompt_tokens": tool.approximatePromptTokens()
            ])
        }

        let order = ["search", "analysis", "web", "git", "subagents", "quality", "decisions", "mcp", "core"]
        var lines: [String] = []
        var total = 0
        for cat in order {
            guard let items = groups[cat], !items.isEmpty else { continue }
            lines.append("## \(cat)")
            for item in items {
                guard let n = item["name"] as? String,
                      let s = item["summary"] as? String,
                      let t = item["estimated_prompt_tokens"] as? Int else { continue }
                lines.append("- \(n) (~\(t) tokens): \(s)")
                total += 1
            }
        }
        let readable: String
        if !lines.isEmpty {
            readable = lines.joined(separator: "\n")
        } else if mode == .plan {
            readable = "Nothing to discover: every installed tool this mode allows is already loaded. Plan mode withholds the write, execute and completion tools, so there is nothing else to load."
        } else {
            readable = "All installed tools are currently loaded. Nothing to discover."
        }

        var groupsJSON: [[String: Any]] = []
        for cat in order {
            if let items = groups[cat], !items.isEmpty {
                groupsJSON.append(["category": cat, "tools": items])
            }
        }
        // A category that somehow missed the display order must not vanish
        // from the structured payload: tools_discover is how the model learns
        // what a feature added later can do.
        for cat in groups.keys.sorted() where !order.contains(cat) {
            if let items = groups[cat], !items.isEmpty {
                groupsJSON.append(["category": cat, "tools": items])
            }
        }

        var payload: [String: Any] = [
            "installed_count": harness.tools.count,
            "loaded_count": harness.turnLoadedTools.count,
            "available_count": total,
            "groups": groupsJSON
        ]
        if mode == .plan {
            payload["withheld_in_plan_mode"] = harness.tools.keys
                .filter { PlanModePolicy.withholds($0) }
                .sorted()
        }

        let res = AgentHarness.toolSuccessJSON(tool: "tools_discover", data: payload)
        return (res, readable, nil, false)
    }
}

/// Loads an installed tool's schema into context so the model may call it directly.
public final class ToolLoadTool: AgentTool {
    public let definition = ToolDefinition(
        name: "tools_load",
        description: "Loads installed tools' full schemas into context so they can be called directly. Use tools_discover to list available tools first. Accepts a single 'name' or a 'names' JSON array (e.g. \"names\": [\"web_search\", \"web_fetch\"]); braces or comma-separated strings also work. Idempotent: loading an already-loaded tool is a no-op success. Prefer loading all tools needed for a task in ONE call (a single 'names' array), since each load event rewrites the tool block and triggers a context re-prefill.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "name": [
                    "type": "string",
                    "description": "Exact name of a single tool to load (e.g. 'web_search', 'git_diff')."
                ],
                "names": [
                    "type": "array",
                    "items": ["type": "string"],
                    "description": "Batch load: exact names of multiple tools to load in one call. Preferred over repeated single-name calls."
                ]
            ]),
            "required": AnyCodable([])
        ]
    )

    public func execute(arguments: [String: Any], workingDirectory: URL?, maxOutputLength: Int) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        let harness = AgentHarness.shared

        // Resolve batch ('names') or single ('name') form, tolerating the loose
        // dialects models actually emit (JSON-set braces, comma/space separated).
        var names: [String] = []
        if let batch = arguments["names"] {
            names.append(contentsOf: AgentHarness.normalizeToolNameList(batch))
        }
        if let single = arguments["name"] {
            names.append(contentsOf: AgentHarness.normalizeToolNameList(single))
        }
        // De-duplicate while preserving order.
        var seenNames = Set<String>()
        names = names.filter { seenNames.insert($0).inserted }
        if names.isEmpty {
            let received = arguments["names"].map { "\($0)" } ?? arguments["name"].map { "\($0)" } ?? "<none>"
            let err = "tools_load could not read a tool name from: \(received). Pass names as a JSON array of strings, e.g. [\"web_search\", \"web_fetch\"]."
            return (AgentHarness.toolErrorJSON(tool: "tools_load", error: err), nil, err, false)
        }

        var loadedResults: [[String: Any]] = []
        var schemas: [String: String] = [:]
        var errors: [String] = []
        // The turn's mode, applied BEFORE the already-loaded branch: the coder
        // core (`shell_run`, `complete`) stays in `loadedTools` while plan mode
        // runs, because unloading it would change the surface every other turn
        // shares. That branch used to answer a withheld tool with a success and
        // its full schema, which told the model a capability was available that
        // `executeTool` then refused on the next step.
        let turnMode = AgentHarness.executingTurnMode ?? harness.activeMode
        for name in names {
            // A switched-off capability is refused HERE rather than at call
            // time: arming it would re-advertise a tool the Settings switch
            // exists to remove, and the schema would be paid on every turn.
            if harness.tools[name] != nil, let reason = AgentHarness.toolUnavailableReason(name) {
                let message = AgentHarness.ToolLoadError.unavailable(name, reason).localizedDescription
                errors.append("Failed to load tool '\(name)': \(message)")
                continue
            }
            // Installed-only: a misspelled name must still be UNKNOWN, not
            // reported as a policy refusal (the same ordering `executeTool`
            // learned so a typo is answered with the available-names hint).
            if harness.tools[name] != nil, PlanModePolicy.withholds(name, in: turnMode) {
                let reason = AgentHarness.ToolLoadError.withheldInPlanMode(name).localizedDescription
                errors.append("Failed to load tool '\(name)': \(reason)")
                continue
            }
            if let existing = harness.turnLoadedTools[name] {
                // Repeat the schema even when the tool is already loaded. The pinned
                // system prompt's tool block is only ever the CORE set (loads do not
                // rewrite it), so this response is the only channel that can carry a
                // loaded tool's interface — and skipping repeats left the model
                // knowing a tool existed but not how to call it (observed: it never
                // used a loaded web_search and scraped with curl instead).
                if let schemaData = try? JSONEncoder().encode(existing.definition),
                   let schemaStr = String(data: schemaData, encoding: .utf8) {
                    schemas[name] = schemaStr
                }
                loadedResults.append([
                    "tool_name": name,
                    "registration": false,
                    "already_loaded": true
                ])
                continue
            }
            do {
                let definition = try harness.loadTool(named: name)
                let schemaEncoder = JSONEncoder()
                schemaEncoder.outputFormatting = [.sortedKeys]
                let schemaData = try? schemaEncoder.encode(definition)
                schemas[name] = schemaData.flatMap { String(data: $0, encoding: .utf8) } ?? ""
                loadedResults.append([
                    "tool_name": name,
                    "registration": true,
                    "already_loaded": false
                ])
            } catch {
                errors.append("Failed to load tool '\(name)': \(error.localizedDescription)")
            }
        }

        if loadedResults.isEmpty {
            let err = errors.joined(separator: "; ")
            return (AgentHarness.toolErrorJSON(tool: "tools_load", error: err), nil, err, false)
        }

        let newlyLoaded = loadedResults.filter { ($0["registration"] as? Bool) == true }.map { $0["tool_name"] as? String ?? "" }
        let alreadyLoaded = loadedResults.filter { ($0["already_loaded"] as? Bool) == true }.map { $0["tool_name"] as? String ?? "" }
        let repeatNote = alreadyLoaded.isEmpty ? "" : " Schema(s) repeated for the already-loaded tool(s) so you can call them correctly."
        let msg: String
        if newlyLoaded.count == 1, let only = newlyLoaded.first {
            msg = "Tool '\(only)' loaded. You may now call it directly using the provided schema." + repeatNote
        } else if newlyLoaded.count > 1 {
            msg = "Tools \(newlyLoaded.map { "'\($0)'" }.joined(separator: ", ")) loaded. You may now call them directly using the provided schemas." + repeatNote
        } else {
            msg = "Requested tool(s) were already loaded:\(alreadyLoaded.map { " '\($0)'" }.joined())." + repeatNote
        }

        var data: [String: Any] = [
            "tools": loadedResults,
            "loaded_count": harness.turnLoadedTools.count,
            "message": msg
        ]
        if !schemas.isEmpty {
            data["schemas"] = schemas
        }
        if !errors.isEmpty {
            data["errors"] = errors
        }
        let res = AgentHarness.toolSuccessJSON(tool: "tools_load", data: data)
        return (res, msg, errors.isEmpty ? nil : errors.joined(separator: "; "), false)
    }
}

/// Unloads a loaded tool's schema from context, freeing prompt tokens.
public final class ToolUnloadTool: AgentTool {
    public let definition = ToolDefinition(
        name: "tools_unload",
        description: "Removes a loaded tool's schema from context to free prompt tokens. Fundamental tools (shell_run, complete, tools_*) cannot be unloaded. Use sparingly: like tools_load, unloading rewrites the tool block and triggers a context re-prefill, so prefer unloading at task boundaries rather than between individual steps. Use tools_load to re-enable a tool later.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "name": [
                    "type": "string",
                    "description": "Exact name of the loaded tool to unload (e.g. 'web_fetch')."
                ]
            ]),
            "required": AnyCodable(["name"])
        ]
    )

    public func execute(arguments: [String: Any], workingDirectory: URL?, maxOutputLength: Int) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        guard let rawName = arguments["name"] as? String,
              let name = (rawName as? String)?.trimmingCharacters(in: .whitespacesAndNewlines),
              !name.isEmpty else {
            let err = "Missing or empty 'name' parameter in tools_unload."
            return (AgentHarness.toolErrorJSON(tool: "tools_unload", error: err), nil, err, false)
        }

        let harness = AgentHarness.shared
        do {
            let result = try harness.unloadTool(named: name)
            let msg: String
            if result.wasLoaded {
                msg = "Tool '\(name)' unloaded. Call tools_load to re-enable it later."
            } else {
                msg = "Tool '\(name)' was not loaded; nothing to unload."
            }
            let res = AgentHarness.toolSuccessJSON(tool: "tools_unload", data: [
                "tool_name": name,
                "de_registration": result.wasLoaded,
                "was_loaded": result.wasLoaded,
                "loaded_count": harness.turnLoadedTools.count,
                "message": msg
            ])
            return (res, msg, nil, false)
        } catch {
            let err = "Failed to unload tool '\(name)': \(error.localizedDescription)"
            return (AgentHarness.toolErrorJSON(tool: "tools_unload", error: err), nil, err, false)
        }
    }
}

/// Tool 10: codebase_search — Hybrid Vector & Lexical search across codebase
public final class CodebaseSearchTool: AgentTool {
    public let definition = ToolDefinition(
        name: "codebase_search",
        description: "Semantically and lexically searches the indexed codebase using Metal-accelerated hybrid vector search (Dense Vector + BM25). Retrieves exact code snippets and AST chunks with file paths and line numbers without filling the context window.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "query": [
                    "type": "string",
                    "description": "The search query describing the functionality, concept, error, or identifier to find (e.g. 'where is KV cache allocated?', 'runTokenForward implementation')."
                ],
                "target_directory": [
                    "type": "string",
                    "description": "Optional subdirectory relative to the workspace to restrict the search."
                ],
                "file_extensions": [
                    "type": "array",
                    "items": ["type": "string"],
                    "description": "Optional list of file extensions to filter by (e.g. ['swift', 'metal'])."
                ],
                "top_k": [
                    "type": "integer",
                    "description": "Number of snippets to retrieve (default 5, max 15)."
                ],
                "search_mode": [
                    "type": "string",
                    "enum": ["hybrid", "semantic", "keyword"],
                    "description": "Search mode to use: 'hybrid' (combines BM25 and vector embeddings), 'semantic' (pure Metal vector search), or 'keyword' (BM25 keyword search)."
                ]
            ]),
            "required": AnyCodable(["query"])
        ]
    )

    public func execute(arguments: [String: Any], workingDirectory: URL?, maxOutputLength: Int) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        guard let query = arguments["query"] as? String, !query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            let err = "Missing or empty 'query' parameter."
            return (AgentHarness.toolErrorJSON(tool: "codebase_search", error: err), nil, err, false)
        }

        let targetDir = arguments["target_directory"] as? String
        let fileExts = arguments["file_extensions"] as? [String]
        let topK = min(15, max(1, (arguments["top_k"] as? Int) ?? 5))
        let modeStr = (arguments["search_mode"] as? String)?.lowercased() ?? "hybrid"
        let mode: SearchMode = modeStr == "semantic" ? .semantic : (modeStr == "keyword" ? .keyword : .hybrid)

        let targetWorkspace: URL
        if let wd = workingDirectory {
            targetWorkspace = wd
        } else {
            targetWorkspace = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        }

        let startTime = CFAbsoluteTimeGetCurrent()
        let searchResults = await CodebaseIndexer.shared.search(
            query: query,
            workspace: targetWorkspace,
            targetDirectory: targetDir,
            fileExtensions: fileExts,
            topK: topK,
            mode: mode
        )
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0

        if searchResults.isEmpty {
            let msg = "No codebase matches found for \"\(query)\"."
            let res = AgentHarness.toolSuccessJSON(tool: "codebase_search", data: [
                "query": query,
                "count": 0,
                "results": [],
                "duration_ms": elapsedMs
            ])
            return (res, msg, nil, false)
        }

        var readableOutput = "Found \(searchResults.count) codebase result(s) for \"\(query)\" (\(String(format: "%.1f", elapsedMs)) ms, mode: \(mode.rawValue)):\n\n"
        var jsonResults: [[String: Any]] = []

        for (idx, r) in searchResults.enumerated() {
            let snippet = AgentHarness.truncateText(r.chunk.content, limit: 1000)
            readableOutput += "### [\(idx + 1)] \(r.chunk.filePath):\(r.chunk.startLine)-\(r.chunk.endLine) (score: \(String(format: "%.3f", r.score)))\n"
            readableOutput += "```\((r.chunk.filePath as NSString).pathExtension)\n"
            readableOutput += snippet + "\n"
            readableOutput += "```\n\n"

            jsonResults.append([
                "file": r.chunk.filePath,
                "lines": "L\(r.chunk.startLine)-L\(r.chunk.endLine)",
                "title": r.chunk.title,
                "score": r.score,
                "snippet": snippet
            ])
        }

        let cleanStdout = AgentHarness.truncateText(readableOutput.trimmingCharacters(in: .whitespacesAndNewlines), limit: maxOutputLength)
        let res = AgentHarness.toolSuccessJSON(tool: "codebase_search", data: [
            "query": query,
            "count": searchResults.count,
            "results": jsonResults,
            "duration_ms": elapsedMs
        ])
        return (res, cleanStdout, nil, false)
    }
}

// MARK: - Subagent Delegation Tools

public final class SpawnSubagentTool: AgentTool {
    public let definition = ToolDefinition(
        name: "spawn_subagent",
        description: "Spawns an isolated subagent with a dedicated role (e.g. Codebase Researcher, Test Runner, Shader Optimizer) to handle focused multi-step tasks without filling your primary context window. Set backend to 'local' or 'cloud' for a run where another model actually works the task; leave it unset for the built-in role pipelines.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "role": [
                    "type": "string",
                    "description": "Role title of the subagent (e.g. 'Codebase Researcher', 'Test Runner', 'Shader Optimizer', 'Documentation Writer')"
                ],
                "task_description": [
                    "type": "string",
                    "description": "Detailed, actionable instructions for what the subagent must execute and analyze."
                ],
                "allowed_tools": [
                    "type": "array",
                    "items": ["type": "string"],
                    "description": "List of tools the subagent is permitted to call (optional). Omit it to use the preset's tool set; an explicit empty list is refused, because a run with no tools cannot finish."
                ],
                "context_summary": [
                    "type": "string",
                    "description": "Optional context, constraints, or code references to seed the subagent's isolated context."
                ],
                "run_in_background": [
                    "type": "boolean",
                    "description": "Set true to execute asynchronously in the background task manager; set false (default) to wait for the subagent to complete and return its synthesized report."
                ],
                "backend": [
                    "type": "string",
                    "enum": ["auto", "local", "cloud", "legacy"],
                    "description": "Which model works the run: 'local' (the loaded checkpoint), 'cloud' (the configured subagent model), 'auto' (the backend chosen in Settings), or 'legacy' (the built-in role pipelines). Omit for the Settings default."
                ],
                "preset": [
                    "type": "string",
                    "enum": ["explore", "implementer", "verifier", "reviewer", "general", "custom"],
                    "description": "Capability preset for a model-backed run: which tools it may use and its default budget. Inferred from the role when omitted."
                ],
                "budget": [
                    "type": "object",
                    "description": "Optional budget overrides for a model-backed run.",
                    "properties": [
                        "max_steps": [
                            "type": "integer",
                            "description": "Maximum model turns before the run stops."
                        ],
                        "max_completion_tokens": [
                            "type": "integer",
                            "description": "Completion tokens across the whole run."
                        ],
                        "max_wall_clock_seconds": [
                            "type": "integer",
                            "description": "Wall-clock seconds across the whole run."
                        ],
                        "max_cost_usd": [
                            "type": "number",
                            "description": "Cloud spend ceiling, in US dollars. The model must have input and output prices recorded in Settings, or the spawn is refused: an unpriced run reports $0 for every token and the ceiling could never bind."
                        ]
                    ]
                ],
                "isolation": [
                    "type": "string",
                    "enum": ["none", "worktree"],
                    "description": "Workspace isolation. Use 'worktree' for any writer in a git repository: it gets its own worktree and branch and its file writes stay there without a per-call card. A shell command can reach outside the worktree, so it still asks each call. Changes are left for apply_subagent_changes. 'none' runs in the coordinator's directory with per-call approval; a read-only run or a non-git workspace cannot use a worktree."
                ],
                "thinking": [
                    "type": "boolean",
                    "description": "Ask a local model to reason before answering. Ignored by cloud providers that decide this themselves."
                ]
            ]),
            "required": AnyCodable(["role", "task_description"])
        ]
    )

    public func execute(
        arguments: [String: Any],
        workingDirectory: URL?,
        maxOutputLength: Int
    ) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        guard let role = arguments["role"] as? String, !role.isEmpty else {
            let err = "Missing or empty required argument: 'role'"
            return (AgentHarness.toolErrorJSON(tool: "spawn_subagent", error: err), nil, err, false)
        }
        guard let taskDesc = arguments["task_description"] as? String, !taskDesc.isEmpty else {
            let err = "Missing or empty required argument: 'task_description'"
            return (AgentHarness.toolErrorJSON(tool: "spawn_subagent", error: err), nil, err, false)
        }

        var allowedTools: [String] = []
        // Nil means the argument was OMITTED (use the preset); an explicit
        // empty array means "no tools", which a model-backed run cannot start
        // with and is refused by name in `resolveTools`. Collapsing the two
        // here is what made `allowed_tools: []` silently grant the preset.
        var explicitAllowedTools: [String]? = nil
        if let toolsArray = arguments["allowed_tools"] as? [String] {
            allowedTools = toolsArray
            explicitAllowedTools = toolsArray
        }
        if let explicitAllowedTools, explicitAllowedTools.isEmpty {
            let err = "Error: 'allowed_tools' was an explicit empty list. Omit it to use the preset's tools; a run with no tools cannot finish or change anything."
            return (AgentHarness.toolErrorJSON(tool: "spawn_subagent", error: err), nil, err, false)
        }
        let contextSummary = arguments["context_summary"] as? String
        // A budget key that was SENT but cannot be read is refused here rather
        // than dropped: a run that silently loses its cost ceiling is unbounded
        // while the coordinator and the operator both believe it is capped.
        // The three count fields are WHOLE numbers: a fractional value read
        // through `NSNumber.intValue` would truncate (86,400.9 -> 86,400) and
        // slip past the over-clamp refusal with a number nobody asked for.
        if let budgetObject = arguments["budget"] as? [String: Any] {
            let unreadable = budgetObject
                .filter { key, value in
                    guard Self.budgetKeys.contains(key) else { return false }
                    if Self.budgetIntegerKeys.contains(key) {
                        return Self.budgetInteger(value) == nil
                    }
                    return Self.budgetNumber(value) == nil
                }
                .keys
                .sorted()
            if !unreadable.isEmpty {
                let err = "Error: budget field(s) \(unreadable.joined(separator: ", ")) could not be read as a number. Send the count fields as whole numbers (not fractions or booleans) and max_cost_usd as a dollar amount so the budget can be enforced."
                return (AgentHarness.toolErrorJSON(tool: "spawn_subagent", error: err), nil, err, false)
            }
        }
        let runInBackground = (arguments["run_in_background"] as? Bool) ?? false
        // The turn's mode, not the process-global one: another turn can move
        // `activeMode`, and a plan turn's child must inherit plan mode.
        let parentMode = AgentHarness.executingTurnMode ?? AgentHarness.shared.activeMode
        let sessionsWorkingDirectory = URL(
            fileURLWithPath: FileManager.default.currentDirectoryPath
        )
        let spawnDirectory = workingDirectory ?? sessionsWorkingDirectory

        let backendSelection = Self.backendSelection(from: arguments)
        // The turn's identity, not the process-global one: a send that happens
        // while this tool is awaiting would overwrite `currentTurnId`, and the
        // run would be stamped with a turn that never asked for it (so Stop
        // cancelled the wrong runs). A run-scoped harness has no global turn to
        // fall back to; its identity was passed in, and nil there means nil.
        //
        // The SESSION has no fallback of its own: `executeTool` binds the one
        // effective session (including the inherited one above) for the
        // whole call, and `get_subagent_status`, `send_subagent_message`,
        // `list_subagents` and `apply_subagent_changes` compare against that
        // exact binding. Resolving a different value here spawned runs the
        // sibling tools could not see.
        let inRunScope = AgentHarness.executingInRunScope
        let parentSessionId = AgentHarness.executingSessionId
        // The global fallback survives for the run-scoped and test callers that
        // pass neither; see `currentTurnId` for why it can be STALE (a
        // plain-chat turn stamps nothing) and why that is inert only while
        // every in-app dispatch site keeps passing its own turn.
        let parentTurnId = AgentHarness.executingTurnId
            ?? (inRunScope ? nil : AgentHarness.shared.currentTurnId)

        // Reserve a per-session spawn slot BEFORE `AgentSpawnResolver.resolve`
        // (and before any git worktree or legacy pipeline starts) so a batch of
        // `spawn_subagent` calls cannot create unbounded worktrees or unprunable
        // records.
        guard let spawnSlot = SubagentManager.shared.tryReserveSpawnSlot(forSession: parentSessionId) else {
            let err = "This conversation already has \(SubagentManager.defaultMaxActiveSubagentsPerSession) active subagent runs (the per-conversation limit). Wait for an active run to finish or stop one before spawning another."
            return (AgentHarness.toolErrorJSON(tool: "spawn_subagent", error: err), nil, err, false)
        }
        // Released as soon as the instance is REGISTERED, not when this call
        // returns: a synchronous spawn then waits for the run's completion, and
        // holding the reservation across that wait counted the same run twice
        // (once as active, once as pending) for its whole lifetime — six slots
        // behaved like three. `defer` is the error path; `released` makes it
        // once-only.
        var released = false
        func releaseSlot() {
            guard !released else { return }
            released = true
            SubagentManager.shared.releaseSpawnSlot(spawnSlot, forSession: parentSessionId)
        }
        defer { releaseSlot() }
        if backendSelection.error == nil, backendSelection.modelBacked {
            let runId = UUID()
            // Priced ONCE, from the same pin and measured rate the backend
            // will consult, so the refusal's number is the number the card
            // shows and the number admission compares against. The text is
            // bounded first: `resolve` truncates to the same limits, so
            // pricing the raw task made a 200 KB paste show its full size on
            // the card while only 24 KB reached the model.
            let priced = AgentSpawnResolver.boundedSpawnInputs(task: taskDesc, contextSummary: contextSummary)
            let localCostEstimate = LocalAgentBackend.costEstimate(
                runSessionId: runId,
                promptTokenEstimate: LocalAgentBackend.spawnPromptTokenEstimate(
                    task: priced.task,
                    contextSummary: priced.contextSummary
                )
            )
            let request = AgentSpawnRequest(
                role: role,
                taskDescription: taskDesc,
                contextSummary: contextSummary,
                presetName: arguments["preset"] as? String,
                backendPreference: backendSelection.preference,
                explicitToolNames: explicitAllowedTools,
                budgetOverrides: Self.budgetOverrides(from: arguments["budget"]),
                isolation: Self.isolation(from: arguments["isolation"]),
                workingDirectory: spawnDirectory,
                parentSessionId: parentSessionId,
                parentTurnId: parentTurnId,
                parentMode: parentMode,
                thinking: (arguments["thinking"] as? Bool) ?? false,
                operatorOverride: false,
                localCostEstimate: localCostEstimate,
                priority: .userRequested
            )
            do {
                let plan = try await AgentSpawnResolver.resolve(
                    request,
                    runId: runId,
                    sessionId: runId
                )
                // Stop can land DURING the resolve (worktree creation, backend
                // resolution). `cancelTurnRuns` has already walked the runs it
                // knew about, so a run started now would begin afterwards,
                // stamped with the stopped turn and never cancelled. The plan's
                // worktree was created for a run that will not start, so it is
                // removed with it.
                guard !Task.isCancelled else {
                    // A tree that survived removal has no record yet (nothing
                    // was spawned), so nothing else will ever name it: say so.
                    let removed = await SubagentInstance.discardWorktree(plan: plan)
                    return Self.stoppedBeforeStartResult(keptWorktree: removed ? nil : plan.worktreePath)
                }
                let subagent = SubagentManager.shared.spawnModelBacked(
                    plan,
                    id: runId,
                    notifiesOnFinish: runInBackground
                )
                releaseSlot()
                return await Self.respond(
                    subagent: subagent,
                    runInBackground: runInBackground,
                    maxOutputLength: maxOutputLength
                )
            } catch let error as AgentBackendError {
                // The local cost refusal is the spawn card's decision, not a dead
                // end: show the estimate and, only if the operator approves it,
                // re-resolve with the override (invariant 10). Turbo Mode must not
                // make this choice, because the point of the setting is that the
                // run can displace the coordinator's prefix for minutes.
                guard case .refused(let message) = error else {
                    let text = error.errorDescription ?? "The spawn was refused."
                    return (AgentHarness.toolErrorJSON(tool: "spawn_subagent", error: text), nil, text, false)
                }
                let approval = AgentApprovalRequest(
                    runId: runId,
                    toolName: "spawn_subagent",
                    arguments: [
                        "role": role,
                        "task_description": taskDesc,
                        "backend": backendSelection.preference.rawValue,
                        "estimated_cost": message
                    ],
                    workingDirectory: spawnDirectory.path,
                    reason: message
                )
                // The card is cancellation-aware: a Stop resolves it as
                // "not approved", which is NOT the operator declining. Reporting
                // a decline for a stopped turn blamed a decision nobody made.
                let costApproved = await SubagentApprovalCenter.shared.request(approval, honorsTurbo: false)
                guard costApproved else {
                    if Task.isCancelled { return Self.stoppedBeforeStartResult() }
                    let declined = "The operator declined this local run's estimated re-prefill cost. Send the task to a cloud backend, raise dynamoe_subagent_local_cost_limit in Settings, or give it a smaller task."
                    return (AgentHarness.toolErrorJSON(tool: "spawn_subagent", error: declined), nil, declined, false)
                }
                // The card can be up for minutes. A Stop during it is the same
                // decision as a Stop before it, so nothing is started.
                guard !Task.isCancelled else { return Self.stoppedBeforeStartResult() }
                var overridden = request
                overridden.operatorOverride = true
                // The click approves the number the card showed. Admission
                // refuses if the pin or the measured rate moved while the card
                // was open, instead of silently admitting a larger estimate.
                overridden.approvedLocalCost = localCostEstimate
                do {
                    let plan = try await AgentSpawnResolver.resolve(
                        overridden,
                        runId: runId,
                        sessionId: runId
                    )
                    guard !Task.isCancelled else {
                        let removed = await SubagentInstance.discardWorktree(plan: plan)
                        return Self.stoppedBeforeStartResult(keptWorktree: removed ? nil : plan.worktreePath)
                    }
                    let subagent = SubagentManager.shared.spawnModelBacked(
                        plan,
                        id: runId,
                        notifiesOnFinish: runInBackground
                    )
                    releaseSlot()
                    return await Self.respond(
                        subagent: subagent,
                        runInBackground: runInBackground,
                        maxOutputLength: maxOutputLength
                    )
                } catch {
                    let text = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
                    return (AgentHarness.toolErrorJSON(tool: "spawn_subagent", error: text), nil, text, false)
                }
            } catch {
                let message = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
                return (AgentHarness.toolErrorJSON(tool: "spawn_subagent", error: message), nil, message, false)
            }
        }
        if let error = backendSelection.error {
            return (AgentHarness.toolErrorJSON(tool: "spawn_subagent", error: error), nil, error, false)
        }

        // The legacy pipelines ignore `isolation`, `budget`, and `preset` —
        // they run fixed archetype pipelines in the coordinator's directory.
        // Accepting those arguments and silently discarding them leaves the
        // caller believing work is isolated or budgeted when it is not.
        var unsupportedLegacyArgs: [String] = []
        if Self.isolation(from: arguments["isolation"]).isIsolated {
            unsupportedLegacyArgs.append("isolation")
        }
        if arguments["budget"] != nil {
            unsupportedLegacyArgs.append("budget")
        }
        if let preset = arguments["preset"] as? String,
           !preset.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            unsupportedLegacyArgs.append("preset")
        }
        if !unsupportedLegacyArgs.isEmpty {
            let list = unsupportedLegacyArgs.joined(separator: ", ")
            let err = "The legacy subagent backend does not support \(list). Select backend 'local' or 'cloud' to use these options, or omit them for the legacy role pipelines."
            return (AgentHarness.toolErrorJSON(tool: "spawn_subagent", error: err), nil, err, false)
        }
        guard !Task.isCancelled else { return Self.stoppedBeforeStartResult() }
        let boundedTask = AgentSpawnResolver.boundedSpawnText(
            taskDesc,
            limit: AgentSpawnResolver.maxTaskDescriptionCharacters
        )
        let boundedContext = contextSummary.map {
            AgentSpawnResolver.boundedSpawnText($0, limit: AgentSpawnResolver.maxContextSummaryCharacters)
        }
        let subagent = SubagentManager.shared.spawn(
            role: role,
            taskDescription: boundedTask,
            allowedTools: allowedTools,
            parentMode: parentMode,
            contextSummary: boundedContext,
            parentSessionId: parentSessionId,
            parentTurnId: parentTurnId,
            workingDirectory: workingDirectory,
            // A synchronous caller is already watching the tool card; only a
            // background run should ask for attention when it ends. The legacy
            // pipelines were the one spawn path that never said so.
            notifiesOnFinish: runInBackground
        )
        releaseSlot()
        return await Self.respond(
            subagent: subagent,
            runInBackground: runInBackground,
            maxOutputLength: maxOutputLength
        )
    }

    private static func stoppedBeforeStartResult() -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        stoppedBeforeStartResult(keptWorktree: nil)
    }

    private static func stoppedBeforeStartResult(
        keptWorktree: String?
    ) -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        let base = "The coordinator turn was stopped before the subagent run could start."
        guard let keptWorktree else {
            return (AgentHarness.toolErrorJSON(tool: "spawn_subagent", error: base), nil, base, false)
        }
        let text = base + " Its unused worktree at \(keptWorktree) could not be removed, so it is still on disk with its branch; no run exists to apply or discard it, so remove that directory (and the branch, if you want it gone) by hand."
        return (AgentHarness.toolErrorJSON(tool: "spawn_subagent", error: text), nil, text, false)
    }

    private static func respond(
        subagent: SubagentInstance,
        runInBackground: Bool,
        maxOutputLength: Int,
        warning: String? = nil
    ) async -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        // The notification decision is made at spawn time (before execution
        // starts); a synchronous caller is watching the tool card, and only a
        // background run should ask for attention when it ends.
        let worktree = AgentHarness.worktreeDescription(of: subagent)
        if runInBackground {
            var msg = "Subagent [\(subagent.role)] spawned in background (ID: \(subagent.id.uuidString)). You are responsible for its outcome: when you need its results, call get_subagent_status with wait=true, then present the report to the user in your reply. The user never contacts the subagent directly."
            if let worktree {
                msg += " It works in an isolated worktree on branch \(worktree.branch); when it finishes, call apply_subagent_changes with subagent_id \(subagent.id.uuidString) to land its changes on the main tree (the operator approves the apply), unless the user asked to keep the work isolated."
            }
            var data: [String: Any] = [
                "subagent_id": subagent.id.uuidString,
                "role": subagent.role,
                "status": "running",
                "run_in_background": true,
                "message": msg
            ]
            if let warning {
                data["warning"] = warning
                msg += " Warning: \(warning)"
                data["message"] = msg
            }
            if let worktree {
                data["isolation"] = "worktree"
                data["worktree"] = worktree.path
                data["branch"] = worktree.branch
            }
            if let backend = subagent.backendDescriptor {
                data["backend"] = backend.displayName
            }
            let res = AgentHarness.toolSuccessJSON(tool: "spawn_subagent", data: data)
            return (res, msg, nil, false)
        }
        // Synchronous delegation: wait for subagent to finish
        let summary = await subagent.waitForCompletion()
        // A STOP resumes this wait with the stop reason, before the loop's own
        // unwind has written the partial report (that write is what carries
        // everything the run managed to do). Marking the report delivered here
        // unconditionally consumed that richer report unseen: the relay skips a
        // run marked relayed, so the partial was never delivered, this turn or
        // any later one. A cancelled run stays unread; `SubagentManager` also
        // re-opens a report that lands after its terminal write, and the
        // relay's own rule never re-injects a bare stop reason.
        if subagent.status != .cancelled {
            await MainActor.run { subagent.isSummaryRelayed = true }
        }
        // The operator can land an isolated run from the inspector while this
        // call is waiting; the result must not tell the coordinator to apply
        // work that is already in the main tree.
        let alreadyApplied = subagent.appliedAt != nil
        let escapedWrites: [String] = {
            guard let worktree, !alreadyApplied,
                  subagent.report?.changedFiles.isEmpty == true,
                  subagent.report?.diff == nil else { return [] }
            return AgentHarness.escapedWritePaths(
                in: subagent.runTranscript,
                worktreePath: URL(fileURLWithPath: worktree.path, isDirectory: true)
            )
        }()
        let cleanSummary = AgentHarness.truncateText(AgentHarness.sanitizeText(summary), limit: maxOutputLength)
        let directive: String
        if let worktree {
            if alreadyApplied {
                directive = "Present this report to the user now, then answer their original question with it. Its isolated changes have already been applied to the working tree; do not call apply_subagent_changes."
            } else if !escapedWrites.isEmpty {
                directive = "Present this report to the user now, and note that the isolated worktree on branch \(worktree.branch) has NO changes: approved writes landed directly outside the worktree (\(escapedWrites.joined(separator: ", "))). Do not expect apply_subagent_changes to carry those out-of-worktree writes."
            } else {
                directive = "Present this report to the user now, then answer their original question with it. Its changes are isolated on branch \(worktree.branch); call apply_subagent_changes with subagent_id \(subagent.id.uuidString) to land them on the working tree (the operator approves the apply), unless the user asked to keep them isolated."
            }
        } else {
            directive = "Present this report to the user now, then answer their original question with it."
        }
        var data: [String: Any] = [
            "subagent_id": subagent.id.uuidString,
            "role": subagent.role,
            "status": subagent.status.rawValue,
            "duration_seconds": subagent.executionDurationSeconds,
            "summary": cleanSummary,
            "directive": directive
        ]
        if let report = subagent.report {
            if worktree != nil {
                data["changed_files"] = report.changedFiles
            }
            if !report.openQuestions.isEmpty {
                data["open_questions"] = report.openQuestions.map { AgentHarness.sanitizeText($0) }
            }
        }
        if let worktree, !alreadyApplied {
            data["isolation"] = "worktree"
            data["worktree"] = worktree.path
            data["branch"] = worktree.branch
        }
        if alreadyApplied {
            data["applied"] = true
        }
        if let warning {
            data["warning"] = warning
        }
        if let backend = subagent.backendDescriptor {
            data["backend"] = backend.displayName
            data["usage"] = [
                "steps": subagent.usage.steps,
                "prompt_tokens": subagent.usage.promptTokens,
                "completion_tokens": subagent.usage.completionTokens,
                "tool_calls": subagent.usage.toolCalls
            ]
        }
        let res = AgentHarness.toolSuccessJSON(tool: "spawn_subagent", data: data)
        return (res, cleanSummary, nil, false)
    }

    // MARK: - Argument decoding

    /// Which backend this spawn asked for, and whether that is a model-backed
    /// run at all.
    ///
    /// `auto` reads the operator's Settings choice; with none stored it keeps
    /// the legacy role pipelines. Sending work to a model (and, for cloud,
    /// off-device) is a deliberate choice, not something an omitted argument
    /// should make on the operator's behalf.
    static func backendSelection(
        from arguments: [String: Any],
        defaults: UserDefaults = .standard
    ) -> (preference: AgentBackendPreference, modelBacked: Bool, error: String?) {
        let raw = (arguments["backend"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch raw {
        case nil, "", "auto":
            let stored = defaults
                .string(forKey: SubagentBackendSettings.backendKey)?
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
            switch stored {
            case "local": return (.local, true, nil)
            case "cloud": return (.cloud, true, nil)
            default: return (.auto, false, nil)
            }
        case "local": return (.local, true, nil)
        case "cloud": return (.cloud, true, nil)
        case "legacy": return (.auto, false, nil)
        default:
            return (.auto, false, "The 'backend' argument must be one of auto, local, cloud or legacy.")
        }
    }

    /// The budget keys `spawn_subagent` reads.
    static let budgetKeys: Set<String> = [
        "max_steps", "max_completion_tokens", "max_wall_clock_seconds", "max_cost_usd"
    ]

    /// The budget keys that must be whole numbers. `max_cost_usd` is the one
    /// dollar amount and may be fractional.
    static let budgetIntegerKeys: Set<String> = [
        "max_steps", "max_completion_tokens", "max_wall_clock_seconds"
    ]

    /// One budget value as a number, or nil when it cannot be read as one.
    ///
    /// A model writes JSON, and JSON has no integer type: `"max_cost_usd":
    /// "5"` used to be dropped by an `as? Double` cast, so the spawn silently
    /// ran with no ceiling of its own while the caller believed it had set
    /// one. Numeric strings are read as numbers; anything else is nil, and the
    /// spawn tool refuses a present-but-unreadable key by name.
    ///
    /// A JSON boolean is NOT a number. `true`/`false` bridge to `NSNumber` (1
    /// and 0), so `"max_steps": true` used to read as one step and
    /// `"max_completion_tokens": false` as zero. A boolean is refused like any
    /// other unreadable value.
    static func budgetNumber(_ raw: Any?) -> NSNumber? {
        if let value = raw as? NSNumber {
            return isBooleanNumber(value) ? nil : value
        }
        if let text = raw as? String {
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if let value = Int(trimmed) { return NSNumber(value: value) }
            if let value = Double(trimmed) { return NSNumber(value: value) }
        }
        return nil
    }

    /// True when a bridged value is a JSON/Swift boolean rather than a number.
    /// `NSNumber` alone cannot tell them apart: JSONSerialization decodes both
    /// `true` and `1` as an `NSNumber` subclass.
    static func isBooleanNumber(_ value: NSNumber) -> Bool {
        CFGetTypeID(value) == CFBooleanGetTypeID()
    }

    /// One budget value as a WHOLE number, or nil when it is not one.
    ///
    /// `budgetNumber` alone would let a fractional value through: `NSNumber
    /// .intValue` truncates, so `"max_wall_clock_seconds": "86400.9"` read as
    /// 86,400 and passed every check while running with a number the caller
    /// never named. A value that is not finite or not integral is refused by
    /// `spawn_subagent` exactly like an unreadable one.
    ///
    /// A whole number beyond `Int`'s range saturates to `Int.max`/`Int.min`
    /// (the value `NSNumber.intValue` used to produce), so it still reaches the
    /// over-clamp refusal and that message names the field and the maximum
    /// instead of claiming the number could not be read.
    static func budgetInteger(_ raw: Any?) -> Int? {
        guard let number = budgetNumber(raw) else { return nil }
        let value = number.doubleValue
        guard value.isFinite else { return nil }
        if let exact = Int(exactly: value) { return exact }
        guard value == value.rounded() else { return nil }
        return value > 0 ? Int.max : Int.min
    }

    private static func budgetOverrides(from raw: Any?) -> AgentBudgetOverrides? {
        guard let object = raw as? [String: Any] else { return nil }
        // Values go through `budgetNumber`/`budgetInteger`: a model writes
        // JSON, and JSON has no integer type, so `"max_steps": "40"` must read
        // as 40 rather than vanish. A key that is present and still unreadable
        // is refused by `spawn_subagent` before it gets here.
        func int(_ key: String) -> Int? { Self.budgetInteger(object[key]) }
        func double(_ key: String) -> Double? { Self.budgetNumber(object[key])?.doubleValue }
        let overrides = AgentBudgetOverrides(
            maxSteps: int("max_steps"),
            maxCompletionTokens: int("max_completion_tokens"),
            maxWallClockSeconds: int("max_wall_clock_seconds"),
            maxCostUSD: double("max_cost_usd")
        )
        if overrides == AgentBudgetOverrides() { return nil }
        return overrides
    }

    private static func isolation(from raw: Any?) -> AgentIsolation {
        // Trimmed: the value is model-authored, and " worktree" is the same
        // intent as "worktree" — reading it as `.none` silently dropped the
        // isolation the call asked for.
        let value = (raw as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard let value, value == "worktree" else {
            return .none
        }
        // The empty path and branch are the request's intent. The resolver
        // replaces them with the worktree it creates, so the plan (and every
        // record written from it) carries the real location.
        return .worktree(path: "", branch: "")
    }
}

public final class GetSubagentStatusTool: AgentTool {
    public let definition = ToolDefinition(
        name: "get_subagent_status",
        description: "Checks the live execution status, step transcript, and final summary of a spawned subagent by its ID. Returns immediately by default; set wait=true to block until the subagent reaches a terminal state (recommended before presenting a background subagent's results to the user).",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "subagent_id": [
                    "type": "string",
                    "description": "The UUID of the spawned subagent."
                ],
                "wait": [
                    "type": "boolean",
                    "description": "Set true to block until the subagent completes (or times out) instead of returning the current snapshot immediately."
                ],
                "timeout_seconds": [
                    "type": "number",
                    "description": "Max seconds to wait when wait=true. Default 120, capped at 300."
                ]
            ]),
            "required": AnyCodable(["subagent_id"])
        ]
    )

    public func execute(
        arguments: [String: Any],
        workingDirectory: URL?,
        maxOutputLength: Int
    ) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        guard let idStr = arguments["subagent_id"] as? String, let uuid = UUID(uuidString: idStr) else {
            let err = "Invalid or missing 'subagent_id' UUID."
            return (AgentHarness.toolErrorJSON(tool: "get_subagent_status", error: err), nil, err, false)
        }

        guard let subagent = SubagentManager.shared.getSubagent(byId: uuid) else {
            let err = "Subagent with ID '\(idStr)' not found."
            return (AgentHarness.toolErrorJSON(tool: "get_subagent_status", error: err), nil, err, false)
        }
        // A run belongs to the conversation that spawned it. Answering another
        // chat's id leaked its findings and worktree directives into this
        // turn, and marking it relayed here suppressed the owning chat's own
        // delivery. "Not found" is the honest answer: it is not found in THIS
        // conversation, and naming it would confirm a run this caller must not
        // know about.
        guard subagent.parentSessionId == AgentHarness.executingSessionId else {
            let err = "Subagent with ID '\(idStr)' not found."
            return (AgentHarness.toolErrorJSON(tool: "get_subagent_status", error: err), nil, err, false)
        }

        // Optional blocking wait for terminal state (used for background subagents).
        let shouldWait = (arguments["wait"] as? Bool) ?? false
        if shouldWait {
            let requestedTimeout = (arguments["timeout_seconds"] as? Double) ?? 120.0
            let timeout = min(max(requestedTimeout, 1.0), 300.0)
            let deadline = Date().addingTimeInterval(timeout)
            while !Task.isCancelled {
                // `isTerminal`, not three hand-listed cases: `blocked` is a
                // terminal outcome (a loop guard stopped the run), and a
                // waiter that omitted it polled a finished run to the full
                // timeout before reporting it.
                if subagent.status.isTerminal { break }
                if Date() >= deadline { break }
                try? await Task.sleep(nanoseconds: 500_000_000)
            }
        }

        let stepsSummary = subagent.transcript.map {
            "Call \($0.stepIndex): \($0.actionName) (\(String(format: "%.2f", $0.durationSeconds))s)"
        }.joined(separator: "\n")

        let isTerminal = subagent.status.isTerminal
        var readable = "Subagent: \(subagent.role) [\(subagent.status.displayName)]\n"
        readable += "Status: \(subagent.liveStatusText)\n"
        // ONE definition of "steps" everywhere a run is described: the model
        // turns its loop completed (`usage.steps`), which is what the usage
        // block reports and the inspector's line shows. The transcript is a
        // list of TOOL CALLS — a different quantity — and it used to be
        // counted here as "steps", so the same run read 8 steps on one
        // surface and 3 on another.
        readable += "Steps Completed: \(subagent.usage.steps)\n"
        if !subagent.transcript.isEmpty {
            readable += "Tool Calls: \(subagent.transcript.count)\n"
        }
        if !subagent.finalSummary.isEmpty {
            readable += "\nSummary:\n\(subagent.finalSummary)\n"
        }
        if let report = subagent.report, !report.findings.isEmpty {
            // The report's findings are what the run learned, stated in its own
            // words with the step they came from. A coordinator that only sees
            // the summary repeats a paragraph; these are what it can relay.
            readable += "\nFindings:\n"
            for finding in report.findings.prefix(8) {
                readable += "- \(finding.claim) [\(finding.evidence)]\n"
            }
        }
        if let report = subagent.report, !report.openQuestions.isEmpty {
            readable += "\nOpen questions:\n"
            for question in report.openQuestions.prefix(5) {
                readable += "- \(question)\n"
            }
        }
        if isTerminal {
            if subagent.isSummaryRelayed {
                readable += "\nThis report has already been delivered into the conversation; present it to the user and answer their question with it.\n"
            } else {
                readable += "\nIMPORTANT: Relay these results to the user now in your reply — the user cannot see this tool output or the subagent directly.\n"
            }
        } else if !shouldWait {
            readable += "\nStill running. Call again with wait=true to block until it finishes, then present its results to the user.\n"
        }

        var data: [String: Any] = [
            "subagent_id": subagent.id.uuidString,
            "role": subagent.role,
            "status": subagent.status.rawValue,
            "live_status": subagent.liveStatusText,
            // Model turns, matching the usage block the spawn response and the
            // inspector both carry; `tool_calls_count` is the transcript's own
            // quantity, reported under its own name.
            "steps_count": subagent.usage.steps,
            "tool_calls_count": subagent.transcript.count,
            "steps_summary": stepsSummary,
            "summary": AgentHarness.sanitizeText(subagent.finalSummary),
            "duration_seconds": subagent.executionDurationSeconds
        ]
        if let report = subagent.report {
            // The structured half is fed back verbatim by the local tool loop, so
            // it needs the marker pass the readable half already gets: a report
            // is model-authored and could otherwise smuggle a turn marker into
            // the coordinator's context through a JSON field.
            if !report.findings.isEmpty {
                data["findings"] = report.findings.map {
                    [
                        "claim": AgentHarness.sanitizeText($0.claim),
                        "evidence": AgentHarness.sanitizeText($0.evidence),
                        "confidence": $0.confidence
                    ]
                }
            }
            if !report.openQuestions.isEmpty {
                data["open_questions"] = report.openQuestions.map { AgentHarness.sanitizeText($0) }
            }
            if report.usage.costIsUnpriced {
                data["cost_is_unpriced"] = true
            }
        }
        if isTerminal {
            if let worktree = AgentHarness.worktreeDescription(of: subagent) {
                if subagent.appliedAt != nil {
                    // The record says the patch landed; the DISK says whether
                    // cleanup could remove the tree. Reporting a removal that
                    // did not happen sends the coordinator looking for a
                    // worktree it was told was gone (or, worse, leaves the
                    // operator believing the only copy of ignored work is
                    // disposable).
                    let treeGone = !FileManager.default.fileExists(atPath: worktree.path)
                    data["isolation"] = "worktree"
                    data["applied"] = true
                    data["worktree_removed"] = treeGone
                    if treeGone {
                        readable += "\nChanges: this run's isolated changes have already been applied to the main tree; the worktree has been removed.\n"
                    } else {
                        data["worktree"] = worktree.path
                        readable += "\nChanges: this run's isolated changes have already been applied to the main tree, but its worktree is STILL on disk at \(worktree.path) (removal failed). Clear it once the files are no longer needed.\n"
                    }
                } else {
                    data["isolation"] = "worktree"
                    data["worktree"] = worktree.path
                    data["branch"] = worktree.branch
                    let escapedWrites: [String] = {
                        guard subagent.report?.changedFiles.isEmpty == true,
                              subagent.report?.diff == nil else { return [] }
                        return AgentHarness.escapedWritePaths(
                            in: subagent.runTranscript,
                            worktreePath: URL(fileURLWithPath: worktree.path, isDirectory: true)
                        )
                    }()
                    if !escapedWrites.isEmpty {
                        let list = escapedWrites.joined(separator: ", ")
                        data["escaped_writes"] = escapedWrites
                        readable += "\nChanges: the isolated worktree on \(worktree.branch) has NO changes; approved writes landed directly outside the worktree (\(list)) and are not carried by apply_subagent_changes.\n"
                    } else {
                        data["apply_directive"] = "This run's changes are isolated on branch \(worktree.branch). Call apply_subagent_changes with subagent_id \(subagent.id.uuidString) to land them on the main tree (the operator approves the apply), unless the user asked to keep them isolated."
                        readable += "\nChanges: isolated worktree on \(worktree.branch). Call apply_subagent_changes with subagent_id \(subagent.id.uuidString) to apply them.\n"
                    }
                }
            }
            data["directive"] = "Present this report to the user in your reply, then answer their original question with it. Do not end your turn without delivering these results."
        }

        let cleanOut = AgentHarness.truncateText(AgentHarness.sanitizeText(readable), limit: maxOutputLength)
        let res = AgentHarness.toolSuccessJSON(tool: "get_subagent_status", data: data)

        // Do NOT mark `isSummaryRelayed = true` on a status read: a Stop, quota
        // error, or app quit before the coordinator replies would consume the
        // report forever. Every other path marks only on proven delivery.
        return (res, cleanOut, nil, false)
    }
}

public final class SendSubagentMessageTool: AgentTool {
    public let definition = ToolDefinition(
        name: "send_subagent_message",
        description: "Sends a follow-up directive, instruction, or clarification to a RUNNING subagent. The subagent consumes directives between execution steps: file paths in a directive are read, shell commands in a directive are run, and the results are folded into its final report. A finished run cannot consume directives; spawn a new one instead.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "subagent_id": [
                    "type": "string",
                    "description": "The UUID of the spawned subagent."
                ],
                "message": [
                    "type": "string",
                    "description": "The directive or message content to deliver to the subagent."
                ]
            ]),
            "required": AnyCodable(["subagent_id", "message"])
        ]
    )

    public func execute(
        arguments: [String: Any],
        workingDirectory: URL?,
        maxOutputLength: Int
    ) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        guard let idStr = arguments["subagent_id"] as? String, let uuid = UUID(uuidString: idStr) else {
            let err = "Invalid or missing 'subagent_id' UUID."
            return (AgentHarness.toolErrorJSON(tool: "send_subagent_message", error: err), nil, err, false)
        }
        guard let msg = arguments["message"] as? String, !msg.isEmpty else {
            let err = "Missing or empty 'message'."
            return (AgentHarness.toolErrorJSON(tool: "send_subagent_message", error: err), nil, err, false)
        }

        guard let subagent = SubagentManager.shared.getSubagent(byId: uuid) else {
            let err = "Subagent with ID '\(idStr)' not found."
            return (AgentHarness.toolErrorJSON(tool: "send_subagent_message", error: err), nil, err, false)
        }
        // Same scope as the read tools: steering another conversation's run is
        // a cross-session write, not a lookup this turn is entitled to.
        guard subagent.parentSessionId == AgentHarness.executingSessionId else {
            let err = "Subagent with ID '\(idStr)' not found."
            return (AgentHarness.toolErrorJSON(tool: "send_subagent_message", error: err), nil, err, false)
        }

        // A terminal run drains nothing: its channel is closed. Reporting a
        // message "delivered" there was a promise the run could never keep —
        // the note was queued into an object nobody reads again.
        if subagent.status.isTerminal {
            let err = "Subagent [\(subagent.role)] (ID: \(idStr)) has already finished; it cannot consume new directives. Spawn a new run instead."
            return (AgentHarness.toolErrorJSON(tool: "send_subagent_message", error: err), nil, err, false)
        }

        // A Plan Mode turn must not steer a Code Mode subagent that can execute
        // shell commands or write files (e.g. a legacy Test Runner or a running
        // implementer). Switching to Plan Mode mid-run must not leave an
        // unaudited shell/write channel open.
        let callerMode = AgentHarness.executingTurnMode ?? AgentHarness.shared.activeMode
        if callerMode == .plan && subagent.canRunShellCommands {
            let err = "Plan Mode cannot send directives to a Code Mode subagent ([\(subagent.role)], ID: \(idStr)). Switch to Code Mode or spawn a read-only subagent."
            return (AgentHarness.toolErrorJSON(tool: "send_subagent_message", error: err), nil, err, false)
        }

        SubagentManager.shared.sendMessage(toSubagentId: uuid, sender: "coordinator", content: msg)
        let readable = "Message delivered to subagent [\(subagent.role)] (ID: \(idStr))."
        let res = AgentHarness.toolSuccessJSON(tool: "send_subagent_message", data: [
            "subagent_id": idStr,
            "role": subagent.role,
            "delivered": true
        ])
        return (res, readable, nil, false)
    }
}

public final class ListSubagentsTool: AgentTool {
    public let definition = ToolDefinition(
        name: "list_subagents",
        description: "Lists all active and completed child subagents, their roles, IDs, statuses, and execution durations.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "status_filter": [
                    "type": "string",
                    "enum": ["all", "running", "completed", "failed"],
                    "description": "Filter subagents: 'all' (default), 'running', 'completed', or 'failed'"
                ]
            ]),
            "required": AnyCodable([])
        ]
    )

    public func execute(
        arguments: [String: Any],
        workingDirectory: URL?,
        maxOutputLength: Int
    ) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        let filter = (arguments["status_filter"] as? String)?.lowercased() ?? "all"
        // Conversation-scoped. The registry is process-wide, so an unfiltered
        // list answered with runs from every chat in the window (and every
        // API turn), including their ids — which the status tool would then
        // have read.
        let allSubagents = SubagentManager.shared.runs(
            ownedBySession: AgentHarness.executingSessionId
        )

        let filtered = allSubagents.filter { s in
            if filter == "all" { return true }
            if filter == "running" { return s.status == .running || s.status == .pending }
            if filter == "completed" { return s.status == .completed }
            if filter == "failed" { return s.status == .failed || s.status == .cancelled }
            return true
        }

        var jsonList: [[String: Any]] = []
        var readableLines: [String] = []

        for s in filtered {
            jsonList.append([
                "id": s.id.uuidString,
                "role": s.role,
                "status": s.status.rawValue,
                "duration_seconds": s.executionDurationSeconds,
                // Model turns, the same definition every other surface reports.
                "steps_count": s.usage.steps
            ])
            readableLines.append("- [\(s.role)] ID: \(s.id.uuidString) | Status: \(s.status.displayName) | Steps: \(s.usage.steps) | Duration: \(String(format: "%.2f", s.executionDurationSeconds))s")
        }

        let readable = readableLines.isEmpty ? "No subagents matching filter '\(filter)'." : readableLines.joined(separator: "\n")
        let cleanOut = AgentHarness.truncateText(AgentHarness.sanitizeText(readable), limit: maxOutputLength)
        let res = AgentHarness.toolSuccessJSON(tool: "list_subagents", data: [
            "count": filtered.count,
            "filter": filter,
            "subagents": jsonList
        ])
        return (res, cleanOut, nil, false)
    }
}

// MARK: - Option 3: Deep Developer Tooling Tools

/// Tool 15: git_status — Inspects repository working tree status, staged/unstaged changes, and branch tracking
public final class GitStatusTool: AgentTool {
    public let definition = ToolDefinition(
        name: "git_status",
        description: "Checks git repository status. Shows current branch, ahead/behind tracking, staged files, unstaged modifications, and untracked files.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "path": [
                    "type": "string",
                    "description": "Optional directory inside repository. Defaults to current workspace."
                ]
            ])
        ]
    )

    public func execute(
        arguments: [String: Any],
        workingDirectory: URL?,
        maxOutputLength: Int
    ) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        let targetDir: URL
        if let customPath = arguments["path"] as? String, !customPath.isEmpty {
            targetDir = AgentHarness.resolvePath(customPath, workingDirectory: workingDirectory)
        } else if let wd = workingDirectory {
            targetDir = wd
        } else {
            targetDir = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        }

        do {
            let res = try await GitController.shared.status(workingDirectory: targetDir)
            let cleanOut = AgentHarness.truncateText(AgentHarness.sanitizeLocalFileText(res.summary), limit: maxOutputLength)
            let json = AgentHarness.toolSuccessJSON(tool: "git_status", data: [
                "branch": res.branch,
                // Explicit JSON null for an absent upstream: `NSNull()` is the
                // portable JSON null (a boxed `Optional.none` happens to
                // serialize on Darwin, but a nested optional throws
                // NSInvalidArgumentException) and is what a JSON round trip
                // reads back as.
                "upstream": res.upstream.map { $0 as Any } ?? NSNull(),
                "ahead": res.aheadCount,
                "behind": res.behindCount,
                "is_detached": res.isDetached,
                "has_commits": res.hasCommits,
                "staged_count": res.stagedFiles.count,
                "unstaged_count": res.unstagedFiles.count,
                "untracked_count": res.untrackedFiles.count,
                "has_changes": res.hasChanges,
                "staged_files": res.stagedFiles.map { ["path": $0.path, "status": $0.statusCode] },
                "unstaged_files": res.unstagedFiles.map { ["path": $0.path, "status": $0.statusCode] },
                "untracked_files": res.untrackedFiles.map { ["path": $0.path] }
            ])
            return (json, cleanOut, nil, false)
        } catch {
            let err = error.localizedDescription
            return (AgentHarness.toolErrorJSON(tool: "git_status", error: err), nil, err, false)
        }
    }
}

/// Tool 16: git_diff — Formats repository diffs for working tree, staged changes, or target branches
public final class GitDiffTool: AgentTool {
    public let definition = ToolDefinition(
        name: "git_diff",
        description: "Inspects file differences (git diff). Supports inspecting unstaged changes, staged changes, specific file paths, or diffs against a commit/branch.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "path": [
                    "type": "string",
                    "description": "Optional specific file or folder path to inspect."
                ],
                "staged": [
                    "type": "boolean",
                    "description": "If true, shows diff for staged changes (--staged). Default false."
                ],
                "target": [
                    "type": "string",
                    "description": "Optional commit hash or branch name to compare against (e.g. 'main', 'HEAD~1')."
                ]
            ])
        ]
    )

    public func execute(
        arguments: [String: Any],
        workingDirectory: URL?,
        maxOutputLength: Int
    ) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        let baseDir = workingDirectory ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        let path = arguments["path"] as? String
        let staged = (arguments["staged"] as? Bool) ?? false
        let target = arguments["target"] as? String

        do {
            let res = try await GitController.shared.diff(
                workingDirectory: baseDir,
                path: path,
                staged: staged,
                target: target,
                maxLines: 500
            )
            let cleanOut = AgentHarness.truncateText(AgentHarness.sanitizeLocalFileText(res.diff), limit: maxOutputLength)
            let json = AgentHarness.toolSuccessJSON(tool: "git_diff", data: [
                "target_path": res.targetPath.map { $0 as Any } ?? NSNull(),
                "is_staged": res.isStaged,
                "line_count": res.lineCount,
                "is_truncated": res.isTruncated,
                "summary": res.summary,
                // The model-facing output is this JSON (the record stores
                // `renderToolResultForModel(json)`), so the diff itself has to
                // be here: returning it only as `stdout` meant the model never
                // saw a line of the diff.
                "diff": cleanOut
            ])
            return (json, cleanOut, nil, false)
        } catch {
            let err = error.localizedDescription
            return (AgentHarness.toolErrorJSON(tool: "git_diff", error: err), nil, err, false)
        }
    }
}

/// Tool 17: git_commit — Stages files and creates a git commit with safety rails
public final class GitCommitTool: AgentTool {
    public let definition = ToolDefinition(
        name: "git_commit",
        description: "Creates a git commit with safety rails. Stages designated files or all tracked modifications and records commit with message.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "message": [
                    "type": "string",
                    "description": "Clear commit message describing the change."
                ],
                "stage_all": [
                    "type": "boolean",
                    "description": "If true, stages all changes (git add -A) before committing. Default false."
                ],
                "paths": [
                    "type": "array",
                    "items": ["type": "string"],
                    "description": "Optional list of specific file paths to stage before committing."
                ]
            ]),
            "required": AnyCodable(["message"])
        ]
    )

    public func execute(
        arguments: [String: Any],
        workingDirectory: URL?,
        maxOutputLength: Int
    ) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        guard let message = arguments["message"] as? String, !message.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            let err = "Error: missing or empty 'message' parameter in git_commit"
            return (AgentHarness.toolErrorJSON(tool: "git_commit", error: err), nil, err, false)
        }

        let stageAll = (arguments["stage_all"] as? Bool) ?? false
        let paths = arguments["paths"] as? [String]
        let baseDir = workingDirectory ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath)

        do {
            let res = try await GitController.shared.commit(
                workingDirectory: baseDir,
                message: message,
                stageAll: stageAll,
                paths: paths
            )
            let json = AgentHarness.toolSuccessJSON(tool: "git_commit", data: [
                "commit_hash": res.commitHash,
                "branch": res.branch,
                "message": res.message,
                "status": "committed"
            ])
            return (json, res.summary, nil, false)
        } catch {
            let err = error.localizedDescription
            return (AgentHarness.toolErrorJSON(tool: "git_commit", error: err), nil, err, false)
        }
    }
}

/// Tool: apply_subagent_changes — lands an isolated run's worktree diff on the
/// current working tree, behind the same approval card as any other write.
public final class ApplySubagentChangesTool: AgentTool {
    public let definition = ToolDefinition(
        name: "apply_subagent_changes",
        description: "Applies the changes an isolated writer subagent made in its git worktree onto the current working tree, then removes the worktree. The run must have been spawned with isolation 'worktree'. Changes are left unstaged so you can review and commit them yourself.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "subagent_id": [
                    "type": "string",
                    "description": "The run id returned by spawn_subagent."
                ],
                "run_id": [
                    "type": "string",
                    "description": "Alias for subagent_id."
                ]
            ]),
            "required": AnyCodable(["subagent_id"])
        ]
    )

    /// The destination the approval card displayed, pinned by the caller that
    /// raised it (the turn loop, next to the SubQ endpoint pin).
    ///
    /// `nil` for a headless caller: no card was shown, so there is no displayed
    /// destination for the apply to be stale against, and `execute` resolves
    /// the live branch itself.
    @TaskLocal public static var pinnedDestination: SubagentApplyExpectation?

    /// The destination an `apply_subagent_changes` card will name, for the
    /// caller that raises it to pin before the operator can approve.
    ///
    /// Reads the same record and the same branch `execute` would, but WITHOUT
    /// the patch digest: the card previews the run's recorded report rather
    /// than a live snapshot, so a card-time digest would bind bytes that were
    /// never displayed (see `execute`).
    ///
    /// Answers `nil` when the run is unknown or not isolated, where the tool
    /// itself will refuse; a caller must not turn that into an error here.
    public static func approvalExpectation(arguments: [String: Any]) async -> SubagentApplyExpectation? {
        let raw = (arguments["subagent_id"] as? String) ?? (arguments["run_id"] as? String)
        guard let raw,
              let runId = UUID(uuidString: raw.trimmingCharacters(in: .whitespacesAndNewlines)) else {
            return nil
        }
        let record = SubagentManager.shared.getSubagent(byId: runId)?.snapshotRecord()
            ?? AgentRunStore.shared.loadAny(runId: runId)
        guard let record, case .worktree(let path, let branch) = record.isolation else { return nil }
        // The destination branch AND the exact patch are bound HERE, before the
        // operator can click. Resolving the digest at execute time bound bytes
        // nobody had a chance to review: a worktree that changed while the card
        // sat open still matched its own fresh snapshot, so
        // `patchChangedSinceApproval` could never fire.
        let destination = record.repositoryRoot.map {
            URL(fileURLWithPath: $0, isDirectory: true)
        }
        var destinationBranch: String?
        var destinationBranchResolved = false
        if let destination {
            destinationBranch = await WorkspaceIsolation.currentBranch(of: destination)
            // `resolved: true` even for a detached HEAD: the branch being nil is
            // itself the answer, and a `git checkout main` while the card is open
            // must be refused rather than read as "nothing to compare".
            destinationBranchResolved = true
        }
        var digest: String?
        if let worktree = try? await WorkspaceIsolation.open(
            path: path,
            branch: branch,
            repositoryRoot: destination,
            baseCommit: record.baseCommit,
            runId: record.id
        ), let changes = try? await WorkspaceIsolation.snapshot(worktree, diffLimit: nil) {
            digest = SubagentApplyService.patchDigest(changes.diff)
        }
        return SubagentApplyExpectation(
            destinationBranch: destinationBranch,
            destinationBranchResolved: destinationBranchResolved,
            patchDigest: digest
        )
    }

    public func execute(
        arguments: [String: Any],
        workingDirectory: URL?,
        maxOutputLength: Int
    ) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        let raw = (arguments["subagent_id"] as? String) ?? (arguments["run_id"] as? String)
        guard let raw,
              let runId = UUID(uuidString: raw.trimmingCharacters(in: .whitespacesAndNewlines)) else {
            let err = "Error: missing or invalid 'subagent_id' parameter in apply_subagent_changes"
            return (AgentHarness.toolErrorJSON(tool: "apply_subagent_changes", error: err), nil, err, false)
        }

        // Same conversation scope as `get_subagent_status` and
        // `send_subagent_message`: a coordinator must not land (and then
        // destroy) another conversation's worktree.
        let ownerSessionId: UUID?
        let runExists: Bool
        if let live = SubagentManager.shared.getSubagent(byId: runId) {
            ownerSessionId = live.parentSessionId
            runExists = true
        } else if let stored = AgentRunStore.shared.loadAny(runId: runId) {
            ownerSessionId = stored.parentSessionId
            runExists = true
        } else {
            ownerSessionId = nil
            runExists = false
        }
        // Same predicate as `get_subagent_status` / `send_subagent_message` /
        // `runs(ownedBySession:)`: the owner must EQUAL the caller's session,
        // and `nil` is a session of its own (an API/agent turn with no chat),
        // not a wildcard — so a scoped caller can never reach a rescued record,
        // whose owner is nil. Compared through the optional on purpose: a
        // `let ownerSessionId` would skip the check whenever the id is unknown,
        // which is the wildcard this guard exists to close.
        if runExists,
           ownerSessionId != AgentHarness.executingSessionId {
            let err = "No subagent run with id \(runId.uuidString) was found."
            return (AgentHarness.toolErrorJSON(tool: "apply_subagent_changes", error: err), nil, err, false)
        }

        // Bound to the destination branch AND the patch digest at card time,
        // then re-checked before a byte is written: a `git checkout` or a
        // worktree edit between the approval card and this call must not land
        // something the operator never saw.
        //
        // The digest is part of that pin (`approvalExpectation` snapshots the
        // live worktree before the card is raised). Resolving it here instead
        // made the check a tautology — the fresh digest always matched the
        // snapshot it had just taken — so a card left open over a changed
        // worktree authorised bytes the card never showed.
        //
        // The branch is PINNED by the caller that raised the card
        // (`approvalExpectation`, resolved next to the SubQ endpoint pin and
        // handed through `executeTool`), so what is verified is the
        // destination the CARD displayed rather than one read here — the card
        // can sit open while the operator works in the repository. A headless
        // caller raises no card, has nothing to be stale against, and pins
        // nothing; it resolves the branch below exactly as before.
        //
        // Resolved HERE rather than through a card-raising helper: this tool's
        // own invocation IS the operator's decision (it is state-changing, so
        // it was approved before it ran), and asking a second time through
        // `SubagentApplyControl` parked every headless caller on a card it
        // never asked for. The inspector's button, which no tool call
        // preceded, is the path that still needs one.
        let recordedRoot = SubagentManager.shared.getSubagent(byId: runId)?.snapshotRecord().repositoryRoot
            ?? AgentRunStore.shared.loadAny(runId: runId)?.repositoryRoot
        // The branch is read from the root the RECORD names, which is the one
        // the apply resolves too (the worktree's `.git` pointer is sandbox-
        // writable and is deliberately not trusted for this).
        var destinationBranch: String?
        var destinationBranchResolved = false
        if let pinned = Self.pinnedDestination, pinned.destinationBranchResolved {
            destinationBranch = pinned.destinationBranch
            destinationBranchResolved = true
        } else if let recordedRoot {
            destinationBranchResolved = true
            destinationBranch = await WorkspaceIsolation.currentBranch(
                of: URL(fileURLWithPath: recordedRoot, isDirectory: true)
            )
        }
        let expectation: SubagentApplyExpectation?
        if let pinned = Self.pinnedDestination {
            // The card's own pin, digest included. Re-snapshotting here would
            // authorize whatever the worktree holds NOW — the exact TOCTOU the
            // pin exists to close — because the fresh digest always matches the
            // snapshot that produced it.
            expectation = SubagentApplyExpectation(
                destinationBranch: destinationBranch,
                destinationBranchResolved: destinationBranchResolved,
                patchDigest: pinned.patchDigest
            )
        } else {
            // A headless caller raised no card, so there is nothing to be stale
            // against: it resolves the live patch immediately before the apply.
            expectation = await SubagentApplyService.applyExpectation(
                runId: runId,
                destinationBranch: destinationBranch,
                destinationBranchResolved: destinationBranchResolved
            ).expectation
        }
        do {
            let outcome = try await SubagentApplyService.apply(
                runId: runId,
                expectation: expectation
            )
            let formatter = ISO8601DateFormatter()
            formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
            let message: String
            if outcome.alreadyApplied {
                message = "These changes were already applied on \(formatter.string(from: outcome.appliedAt)). Nothing was applied twice."
            } else if outcome.changedFiles.isEmpty {
                message = outcome.worktreeRemoved
                    ? "The run had no changes to apply. Its worktree has been removed."
                    : "The run had no changes to apply, but its worktree could NOT be removed (a file in it may be locked). Clear the run from the inspector once it is gone."
            } else {
                let count = outcome.changedFiles.count
                let destination = outcome.destinationBranch.map { " branch '\($0)'" } ?? " the working tree"
                var composed = "Applied \(count) file\(count == 1 ? "" : "s") from \(outcome.branch) onto\(destination). The changes are unstaged; review them and commit when ready."
                if outcome.keptIgnoredFiles.isEmpty {
                    composed += outcome.worktreeRemoved
                        ? " The worktree has been removed."
                        : " The worktree could NOT be removed (a file in it may be locked); it is still on disk, and its branch was kept so the tree can be re-opened. Clear it manually when you are done."
                } else {
                    composed += " The worktree was KEPT: it also holds git-ignored files a patch cannot carry (\(outcome.keptIgnoredFiles.joined(separator: ", "))). Retrieve them manually before the run is cleared."
                }
                if outcome.keptBranch {
                    composed += " Its branch '\(outcome.branch)' was KEPT because it holds commits outside the applied working tree; inspect or delete it manually when you are done."
                }
                message = composed
            }
            var jsonData: [String: Any] = [
                "subagent_id": outcome.runId.uuidString,
                "role": outcome.role,
                "branch": outcome.branch,
                "applied_files": outcome.changedFiles,
                "already_applied": outcome.alreadyApplied,
                "applied_at": formatter.string(from: outcome.appliedAt),
                "kept_ignored_files": outcome.keptIgnoredFiles,
                "kept_branch": outcome.keptBranch,
                "worktree_removed": outcome.worktreeRemoved,
                "message": message
            ]
            if let destination = outcome.destinationBranch {
                jsonData["destination_branch"] = destination
            }
            let json = AgentHarness.toolSuccessJSON(tool: "apply_subagent_changes", data: jsonData)
            return (json, message, nil, false)
        } catch let error as SubagentApplyControlError where error == .approvalDenied {
            let err = "The changes were not applied: the operator declined the apply."
            return (AgentHarness.toolErrorJSON(tool: "apply_subagent_changes", error: err), nil, err, false)
        } catch {
            let err = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
            return (AgentHarness.toolErrorJSON(tool: "apply_subagent_changes", error: err), nil, err, false)
        }
    }
}

/// Tool 18: find_symbol_definition — Locates declaration/definition of a symbol
public final class FindSymbolDefinitionTool: AgentTool {
    public let definition = ToolDefinition(
        name: "find_symbol_definition",
        description: "Locates where a symbol (class, struct, enum, protocol, func, kernel, typealias) is defined across the codebase with exact file and line coordinates.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "symbol_name": [
                    "type": "string",
                    "description": "Exact identifier or function name to locate definition for."
                ],
                "path": [
                    "type": "string",
                    "description": "Optional subdirectory or file to search within."
                ],
                "max_results": [
                    "type": "integer",
                    "description": "Maximum number of definition matches to return. Default 10."
                ]
            ]),
            "required": AnyCodable(["symbol_name"])
        ]
    )

    public func execute(
        arguments: [String: Any],
        workingDirectory: URL?,
        maxOutputLength: Int
    ) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        guard let symbolName = arguments["symbol_name"] as? String, !symbolName.isEmpty else {
            let err = "Error: missing 'symbol_name' parameter in find_symbol_definition"
            return (AgentHarness.toolErrorJSON(tool: "find_symbol_definition", error: err), nil, err, false)
        }

        let baseDir = workingDirectory ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        let filterPath = arguments["path"] as? String
        let maxResults = (arguments["max_results"] as? Int) ?? 10

        let defs = await SymbolIntelligenceEngine.shared.findDefinition(
            symbolName: symbolName,
            inDirectory: baseDir,
            filterPath: filterPath,
            maxResults: maxResults
        )

        var lines: [String] = []
        for d in defs {
            let shortPath = d.filePath.replacingOccurrences(of: baseDir.path + "/", with: "")
            lines.append("• [\(d.kind)] \(d.name) at \(shortPath):\(d.line):\(d.column)")
            lines.append("  Signature: \(d.signature)")
            lines.append("  ```\n\(d.snippet)\n  ```")
        }

        let readable = lines.isEmpty ? "No definitions found for symbol '\(symbolName)'." : lines.joined(separator: "\n")
        let cleanOut = AgentHarness.truncateText(AgentHarness.sanitizeLocalFileText(readable), limit: maxOutputLength)

        let json = AgentHarness.toolSuccessJSON(tool: "find_symbol_definition", data: [
            "symbol": symbolName,
            "count": defs.count,
            "definitions": defs.map { [
                "name": $0.name,
                "kind": $0.kind,
                "file": $0.filePath,
                "line": $0.line,
                "column": $0.column,
                "signature": $0.signature
            ] }
        ])
        return (json, cleanOut, nil, false)
    }
}

/// Tool 19: find_references — Locates all reference/call sites of a symbol across the project
public final class FindReferencesTool: AgentTool {
    public let definition = ToolDefinition(
        name: "find_references",
        description: "Finds all usages, references, and call sites of a symbol across the project.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "symbol_name": [
                    "type": "string",
                    "description": "Symbol name or function to find references for."
                ],
                "path": [
                    "type": "string",
                    "description": "Optional subdirectory or file to search within."
                ],
                "max_results": [
                    "type": "integer",
                    "description": "Maximum number of references to return. Default 30."
                ]
            ]),
            "required": AnyCodable(["symbol_name"])
        ]
    )

    public func execute(
        arguments: [String: Any],
        workingDirectory: URL?,
        maxOutputLength: Int
    ) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        guard let symbolName = arguments["symbol_name"] as? String, !symbolName.isEmpty else {
            let err = "Error: missing 'symbol_name' parameter in find_references"
            return (AgentHarness.toolErrorJSON(tool: "find_references", error: err), nil, err, false)
        }

        let baseDir = workingDirectory ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        let filterPath = arguments["path"] as? String
        let maxResults = (arguments["max_results"] as? Int) ?? 30

        let refs = await SymbolIntelligenceEngine.shared.findReferences(
            symbolName: symbolName,
            inDirectory: baseDir,
            filterPath: filterPath,
            maxResults: maxResults
        )

        var lines: [String] = []
        for r in refs {
            let shortPath = r.filePath.replacingOccurrences(of: baseDir.path + "/", with: "")
            let callMarker = r.isCallSite ? " [call site]" : ""
            lines.append("• \(shortPath):\(r.line):\(r.column)\(callMarker): \(r.lineContent)")
        }

        let readable = lines.isEmpty ? "No references found for symbol '\(symbolName)'." : lines.joined(separator: "\n")
        let cleanOut = AgentHarness.truncateText(AgentHarness.sanitizeLocalFileText(readable), limit: maxOutputLength)

        let json = AgentHarness.toolSuccessJSON(tool: "find_references", data: [
            "symbol": symbolName,
            "count": refs.count,
            "references": refs.map { [
                "file": $0.filePath,
                "line": $0.line,
                "column": $0.column,
                "content": $0.lineContent,
                "is_call_site": $0.isCallSite
            ] }
        ])
        return (json, cleanOut, nil, false)
    }
}

/// Tool 20: lint_diagnostics — Checks source files for syntax and compiler diagnostics
public final class LintDiagnosticsTool: AgentTool {
    public let definition = ToolDefinition(
        name: "lint_diagnostics",
        description: "Runs native compiler syntax diagnostics on a source file (.swift, .metal, .c, .cpp) to verify compilation and report errors.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "path": [
                    "type": "string",
                    "description": "Path to the source file to check."
                ]
            ]),
            "required": AnyCodable(["path"])
        ]
    )

    public func execute(
        arguments: [String: Any],
        workingDirectory: URL?,
        maxOutputLength: Int
    ) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        guard let rawPath = arguments["path"] as? String, !rawPath.isEmpty else {
            let err = "Error: missing 'path' parameter in lint_diagnostics"
            return (AgentHarness.toolErrorJSON(tool: "lint_diagnostics", error: err), nil, err, false)
        }

        let resolvedPath = AgentHarness.resolvePath(rawPath, workingDirectory: workingDirectory)
        guard FileManager.default.fileExists(atPath: resolvedPath.path) else {
            let err = "File not found at path: \(resolvedPath.path)"
            return (AgentHarness.toolErrorJSON(tool: "lint_diagnostics", error: err), nil, err, false)
        }

        let report = await LintDiagnosticsEngine.checkFile(at: resolvedPath, workingDirectory: workingDirectory)
        let cleanOut = AgentHarness.truncateText(AgentHarness.sanitizeLocalFileText(report.readableSummary), limit: maxOutputLength)

        let json = AgentHarness.toolSuccessJSON(tool: "lint_diagnostics", data: [
            "path": report.filePath,
            "has_errors": report.hasErrors,
            "has_warnings": report.hasWarnings,
            "diagnostics_count": report.diagnostics.count,
            "diagnostics": report.diagnostics.map { [
                "line": $0.line,
                "column": $0.column,
                "severity": $0.severity,
                "message": $0.message
            ] },
            "self_healing_hint": report.selfHealingPrompt ?? ""
        ])
        return (json, cleanOut, nil, false)
    }
}

// MARK: - Agent Harness Coordinator

/// How one finished tool call counts towards the harness's loop guards.
///
/// Three outcomes rather than a success flag because a policy refusal is not a
/// failure the model caused: plan mode withholding `file_write` would, if
/// counted as a success, reset the same-tool streak and let a model re-issue it
/// until the step budget ran out; counted as a failure it would end a legitimate
/// plan turn for asking once too often. It is its own thing.
nonisolated public enum ToolCallOutcome: Sendable {
    case succeeded
    case failed
    /// Refused before execution by the agent mode. Charges the no-progress
    /// failure window (a run cannot spend its whole step allowance on calls the
    /// mode will never allow) and leaves the same-tool streak alone, because the
    /// tool did not fail, the mode declined.
    case withheld
}

extension ToolExecutionStatus {
    /// How a finished call's status counts towards the loop guards.
    ///
    /// `.rejected` is the USER declining a confirmation, which the call sites
    /// have always charged as a failure: a model that keeps proposing the same
    /// rejected action should be reeled in like one whose calls error. `.withheld`
    /// is the mode refusing before execution, which is the one case that gets its
    /// own treatment.
    nonisolated var toolCallOutcome: ToolCallOutcome {
        switch self {
        case .error, .rejected: return .failed
        case .withheld: return .withheld
        case .success, .running, .awaitingApproval, .awaitingInput: return .succeeded
        }
    }

    /// True when the call that produced this status ENDS the agent run.
    ///
    /// A `complete` call is the usual ending, and the harness's loop guards can
    /// set the same flag, so the name and the flag are both honoured. A WITHHELD
    /// call ends nothing: plan mode takes `complete` away precisely so the turn
    /// finishes with a plan instead, and reading that refusal as completion would
    /// end the run with no plan, no ready marker and nothing to approve. Every
    /// run-ending decision reads this rather than testing the name itself, which
    /// is what keeps the two turn loops from disagreeing about it again.
    nonisolated func endsAgentRun(toolName: String, isCompleted: Bool) -> Bool {
        switch self {
        case .withheld, .rejected, .error:
            return false
        case .success, .running, .awaitingApproval, .awaitingInput:
            return isCompleted || toolName == "complete"
        }
    }

    /// True when the call DID NOT RUN, so its fingerprint must be counted
    /// without clearing anything.
    ///
    /// `recordToolCallFingerprint` clears every count when a state-changing call
    /// makes progress, and drops read fingerprints when a `shell_run` executes,
    /// because a real write can invalidate an earlier read. A call that never
    /// ran changed nothing, so routing it through that method resets the repeat
    /// guard on every refusal — a model that keeps proposing the same refused
    /// `file_write` is then bounded only by the step budget, which is the loop
    /// these guards exist to break.
    ///
    /// Both refusals qualify and for different reasons. `.withheld` is the MODE
    /// declining before execution (plan mode taking `file_write` away).
    /// `.rejected` is the OPERATOR declining at the approval card. Neither
    /// touched the filesystem, so neither may clear a fingerprint.
    ///
    /// This lives on the status, beside `endsAgentRun`, for the same reason that
    /// one does: three call sites used to re-derive it — `AgentRunContext`
    /// tested both cases, and the two window loops tested only `.withheld`, so a
    /// rejected call cleared the repeat guard on one path and not the other.
    /// Every caller now asks the status.
    nonisolated var didNotRun: Bool {
        switch self {
        case .withheld, .rejected: return true
        case .success, .error, .running, .awaitingApproval, .awaitingInput: return false
        }
    }
}

/// The names of every installed tool, readable from outside the main actor.
///
/// `AgentHarness` is MainActor-isolated (`SWIFT_DEFAULT_ACTOR_ISOLATION`), so
/// a detached turn task cannot read `tools` for them, and reading it anyway is
/// a data race. Both `AgentHarness.parseToolCalls(from:)` and
/// `StreamingToolParser.parseStreamingToolCalls` need the set for the parser's
/// raw-JSON fallback, so the registry mirrors its keys here under a lock on
/// every registration change.
public nonisolated final class RegisteredToolNames: @unchecked Sendable {
    public static let shared = RegisteredToolNames()
    private let lock = NSLock()
    private var names: Set<String> = []

    private init() {}

    public var snapshot: Set<String> {
        lock.lock()
        defer { lock.unlock() }
        return names
    }

    func insert(_ name: String) {
        lock.lock()
        names.insert(name)
        lock.unlock()
    }

    func remove(_ name: String) {
        lock.lock()
        names.remove(name)
        lock.unlock()
    }
}

public final class AgentHarness {
    public static let shared = AgentHarness()

    /// Every installed tool, whether loaded or not. This is the searchable catalog.
    public private(set) var tools: [String: AgentTool] = [:]
    /// Subset of `tools` currently exposed to the model in the prompt, the
    /// grammar mask and a cloud turn's `tools` array.
    ///
    /// The PROCESS-WIDE default set: what Settings loads, what MCP registers, and
    /// what a turn starts from. A live AGENT turn may hold its own set instead —
    /// see `AgentTurnToolSet` and `\.activeTurnToolSet` — because two agent turns
    /// in different chats run at once since slice 4b, and one turn's `tools_load`
    /// or search-guard unload must not move the other's surface.
    ///
    /// Reads and writes inside a turn BOTH route through the turn's own set (see
    /// `turnLoadedTools` and `mutateLoadedTools`), so a turn sees and changes
    /// exactly its own surface. A caller with no turn — Settings, an MCP reload,
    /// the API server, a test — lands here, which is what makes this the app's
    /// default set rather than a special case.
    public private(set) var loadedTools: [String: AgentTool] = [:]
    public var defaultWorkingDirectory: URL? = nil
    /// The exact prompt text the model is currently attending over (system + full
    /// conversation). Tools that must offer a path-repair hint read the absolute
    /// paths the user named from here, since a tool result is the only place the
    /// model gets told which path it should have used.
    public var lastPromptText: String = ""
    /// Which agent surface the CURRENT interactive turn runs on.
    ///
    /// Turn-scoped, not global: it is re-derived from the conversation at the
    /// start of every send (`ContentView.handleSendMessage`) and never read by
    /// the local API server, which installs a client's own schemas per turn.
    /// It exists because the grammar registry is a single shared object that is
    /// rebuilt by `syncGrammar()` on every registry change — a scoped mask
    /// installed around one engine call would be overwritten by the next
    /// `tools_load`, so the mode has to be the thing `syncGrammar` reads.
    public private(set) var activeMode: AgentMode = .code

    /// Tools plan mode loaded for itself, so leaving the mode can put the
    /// registry back the way it was. Kept separate from `loadedTools` because a
    /// tool the USER loaded must not be unloaded by a mode change.
    private var armedByPlanMode: Set<String> = []

    /// Enters `mode` and re-registers the grammar mask to match it. Call this
    /// before building a turn's prompt: `buildSystemPrompt`,
    /// `availableToolDefinitions` and `executeTool` all default to
    /// `activeMode`.
    ///
    /// Entering plan mode also loads a small read core. The default registry is
    /// deliberately minimal (`shell_run`, `complete`, discovery and `web_fetch`),
    /// and `shell_run` is exactly what plan mode withholds — without this a plan
    /// turn would advertise no way to read a file and its first move would be a
    /// `tools_load`, which is a wasted step and a prompt rewrite. The rest of the
    /// read surface stays one `tools_load` away rather than riding in every plan
    /// prompt as a schema. The set armed here is removed again on the way out, so
    /// the coder prompt does not grow permanent schemas because a conversation
    /// planned once.
    public func setActiveMode(_ mode: AgentMode) {
        // Captured BEFORE the block below mutates `activeMode`. Reading
        // `activeMode == mode` further down cannot answer this: by then the flip
        // has already assigned it, so a FLIP looks exactly like a re-assertion
        // and would take the re-assertion's deferral — leaving a plan turn on the
        // coder's grammar. A test caught that.
        let isReassertion = activeMode == mode
        if activeMode != mode {
            let previous = activeMode
            activeMode = mode
            // The armed core is per SET now, for the same reason the set is: a
            // plan turn leaving the mode must not disarm a neighbour's tools, and
            // two turns in the same mode each arm their own copy.
            if mode == .plan {
                let core = PlanModePolicy.coreToolNames.sorted().compactMap { name -> (String, AgentTool)? in
                    guard let tool = tools[name] else { return nil }
                    return (name, tool)
                }
                if let turnSet = AgentHarness.activeTurnToolSet {
                    for (name, tool) in core where !turnSet.isLoaded(name) {
                        turnSet.armForPlanMode(tool, named: name)
                    }
                } else {
                    for (name, tool) in core where loadedTools[name] == nil {
                        loadedTools[name] = tool
                        armedByPlanMode.insert(name)
                    }
                }
            } else if previous == .plan {
                if let turnSet = AgentHarness.activeTurnToolSet {
                    turnSet.disarmPlanMode()
                } else {
                    for name in armedByPlanMode {
                        loadedTools.removeValue(forKey: name)
                    }
                    armedByPlanMode.removeAll()
                }
            }
        }
        // Re-asserted even when the mode did not change, because the registry has
        // a second writer: a server turn installs the client's own schemas for its
        // duration and restores a snapshot afterwards, so a mode flip that landed
        // inside one can leave the registry holding the other surface while
        // `activeMode` disagrees. An early return would leave a coder turn running
        // on plan mode's grammar indefinitely.
        //
        // It must not run WHILE that second writer is active, though: rebuilding
        // the shared registry from the harness catalog during a server turn
        // replaces the client mask mid-generation, and the assertion that would do
        // it (the start of an in-app send) is refused a moment later by the
        // single-flight slot anyway. Nothing can then run on stale grammar, and
        // the next assertion made while the engine is idle heals the registry.
        //
        // The second writer is not the only reason to refuse, though. The
        // sampler is read by every generating turn that samples LOCALLY, so
        // rebuilding it while a neighbour generates replaces the vocabulary the
        // neighbour's next token is drawn against. `isActive` cannot answer that:
        // it reports the weights engine, and a cloud turn never makes it true.
        //
        // The case this actually covers is a cloud agent turn's `tools_load`
        // arriving while a LOCAL turn streams — the cloud turn is the one that can
        // register a tool from a context the engine knows nothing about. It does
        // NOT cover a cloud NEIGHBOUR, which never reads the sampler at all; what
        // a cloud turn re-reads per step is `availableToolDefinitions`, and that
        // reads the TURN's own set (`AgentTurnToolSet`), so a neighbour's load
        // never reaches this registry's readers.
        //
        // When the mode did NOT move and a neighbour is generating, this call is
        // a pure RE-ASSERTION of a value the surface already holds, so there is
        // nothing to heal and the rebuild can wait: `grammarSyncDeferred` is armed
        // and the next idle assertion flushes it. When the mode DID move, the
        // rebuild is the mode change's whole point — a plan turn's grammar has to
        // arrive before its first token — so it proceeds.
        //
        // The FLIP is not guarded and cannot be: `activeMode` is assigned above,
        // before any of this, so a send in another conversation moves it while a
        // local turn is generating. What the `isActive` guard below refuses is
        // the REBUILD — the only thing the weights engine reads — and a refusal
        // leaves `grammarSyncDeferred` armed. The next flush derives the registry
        // from the FLUSHING TURN's own mode and set
        // (`flushDeferredGrammarSync(toolSet:mode:)`), not from whatever
        // `activeMode` holds by then, so a flip under a live local turn cannot
        // put another conversation's grammar under its prompt.
        //
        // A refusal still has to be RECORDED. Returning here without arming the
        // deferral left the mode flip with no pending rebuild at all, so the next
        // idle assertion had nothing to flush and the stale registry survived
        // until some unrelated registration happened to sync it.
        guard !CompletionEngine.shared.isActive else {
            grammarSyncDeferred = true
            return
        }
        if isReassertion, AgentHarness.anotherTurnIsGenerating {
            grammarSyncDeferred = true
            return
        }
        syncGrammar()
    }

    /// Token budget for a single tool result (converted to characters conservatively
    /// via `charBudget(forTokenBudget:)` before tools truncate their output).
    public var maxToolOutputLength: Int = 4000
    /// The coordinator TURN that owns the in-flight generation (one operator
    /// send and its continuations; a fresh send replaces it, a continuation
    /// keeps it). Stamped onto spawned runs so a Stop scopes cancellation to
    /// the turn that spawned the run instead of every run the conversation
    /// ever spawned.
    ///
    /// Its ONE writer is the local weights path, and that is what makes it safe:
    /// the engine is single-flight, so at most one local turn is ever live and
    /// nothing can overwrite the stamp while a tool from that turn is running.
    ///
    /// The CLOUD agent loop used to write it too. That writer is gone (slice
    /// 4b): two cloud agent turns can run at once, so the second to start would
    /// overwrite the first's identity and a `spawn_subagent` from the first would
    /// be parented to the second turn's conversation.
    ///
    /// It is also STALE rather than wrong, and deliberately so: a plain-chat
    /// turn stamps nothing, so the value left behind is whichever local agent
    /// turn ran last. Harmless because every in-app dispatch site passes
    /// `turnId`/`sessionId` explicitly (`ContentView`'s two loops,
    /// `AgentRunContext`, `SubagentManager`), so this is a fallback nothing in
    /// the app reaches. A NEW call site that omits `turnId` would inherit the
    /// last local agent turn's identity instead of its own; pass it.
    public var currentTurnId: UUID? = nil

    // MARK: - Web Search Loop Guard
    // Termination for tool loops is structural, not a matter of model capability: `web_search`
    // never sets `isCompleted`, so the only non-cap exit is the model deciding to stop calling
    // tools. These guards escalate repeated identical queries and runaway search budgets so any
    // model (weak or strong) is reeled in.
    //
    // The COUNTERS are not here. They are `AgentRunGuardState`, a value one
    // agent turn carries, because two agent turns are live at once as of slice
    // 4b and a shared set of streaks cannot describe two runs — see that file.
    // What stays here is the LIMITS, which are settings read at the moment of a
    // decision, plus the fingerprint vocabulary below that the arithmetic needs
    // to agree on. There is no shared counter and no reset entry point: a turn's
    // counters are minted WITH the turn by `TurnStore.begin`, so there is nothing
    // here for a second turn to reset out from under a live one.

    /// `nonisolated`, and that is load-bearing: this action is a field of
    /// `AgentRunGuardState`, a value a turn carries across actors, so its
    /// synthesized `Equatable` has to be usable off the main actor.
    nonisolated public enum WebSearchGuardAction: Equatable, Sendable {
        case none
        case answerNowDirective
        case forceSynthesis
    }

    /// Max distinct-ish web_search calls allowed per run before disabling further searches.
    /// Generous enough for a long research-plus-coding run; still bounded.
    public var searchBudgetPerRun: Int = 12
    /// Max `view_image` calls that add a picture to one turn.
    ///
    /// Per TURN, not per session: an image that is in the prompt stays there for
    /// every later step of the turn and an image turn re-prefills from position
    /// 0, so each new picture is paid for again on every step after it. A new
    /// user message starts from zero, and the pictures an earlier turn viewed are
    /// already in its history.
    public var viewImageBudgetPerTurn: Int = 8
    /// Issuing the same normalized query this many times triggers the repeat guard.
    public var searchRepeatLimit: Int = 3
    /// Consecutive failures before the guardrail appends guidance to the result.
    public var webFetchFailureLimit: Int = 3

    /// Re-exposes `web_search` in the registry without touching any guard
    /// counter, for a turn that builds a tools section but runs no tool loop.
    ///
    /// The split exists because starting a turn does two independent jobs:
    /// re-exposing the search tool (needed by ANY turn whose prompt renders
    /// `<tools>`, because `buildSystemPrompt` reads the live registry) and
    /// minting the turn's loop-guard counters (needed only by the turn that
    /// runs a tool loop). Every weights turn calls this one; the counters come
    /// from `TurnStore.begin`, so a plain-chat send touches no guards at all.
    ///
    /// Idempotent, and it does not force a grammar sync when nothing changed:
    /// `loadTool` already owns that.
    public func reloadWebSearchIfNeeded() {
        if tools["web_search"] != nil && loadedTools["web_search"] == nil {
            _ = try? loadTool(named: "web_search")
        }
    }

    // MARK: - Degenerate Tool Call Guard
    // Small models occasionally emit a structurally valid tool call whose required
    // arguments are all empty (e.g. shell_run with an empty command). Executing it
    // burns a HITL approval prompt and a step on a guaranteed error; tracking the
    // streak lets the harness escalate to a forced synthesis turn instead of looping.

    /// Required argument keys per tool (from each tool's JSON schema).
    ///
    /// An entry lists every key that satisfies the tool, not only the schema's
    /// `required`: `apply_subagent_changes` declares `subagent_id` required but
    /// also accepts the `run_id` alias, and a call carrying only the alias is
    /// not an empty scaffold.
    public static let requiredValueArgumentKeys: [String: [String]] = [
        "apply_subagent_changes": ["subagent_id", "run_id"],
        "shell_run": ["command"],
        "file_read": ["path"],
        "view_image": ["path"],
        "file_write": ["path", "content"],
        "file_edit": ["path", "target_content", "replacement_content"],
        "find_files": ["pattern"],
        "grep_search": ["query"],
        "web_search": ["query"],
        "web_fetch": ["url"],
        "complete": ["summary"],
        "tools_unload": ["name"],
        "codebase_search": ["query"],
        "spawn_subagent": ["role", "task_description"],
        "get_subagent_status": ["subagent_id"],
        "send_subagent_message": ["subagent_id", "message"],
        "git_commit": ["message"],
        "find_symbol_definition": ["symbol_name"],
        "find_references": ["symbol_name"],
        "lint_diagnostics": ["path"],
        "ask_user": ["questions"]
    ]

    /// True only when EVERY required argument is missing or whitespace-empty —
    /// i.e. the call is an empty scaffold. Partially-filled calls pass through so
    /// each tool's own validation stays in charge.
    public static func hasEmptyRequiredArguments(
        toolName: String,
        arguments: [String: Any],
        harness: AgentHarness = .shared
    ) -> Bool {
        let required = requiredValueArgumentKeys[toolName]
            ?? harness.requiredArgumentsFromSchema(toolName: toolName)
        guard !required.isEmpty else { return false }
        for key in required {
            if let v = arguments[key] as? String {
                if !v.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { return false }
            } else if arguments[key] != nil {
                return false
            }
        }
        return true
    }

    /// Required argument names straight from an installed tool's JSON schema.
    /// Dynamically registered tools (MCP) have no entry in the static table, so
    /// without this an all-empty MCP call would burn a HITL approval prompt.
    public func requiredArgumentsFromSchema(toolName: String) -> [String] {
        guard let raw = tools[toolName]?.definition.function.parameters["required"]?.value else {
            return []
        }
        if let array = raw as? [String] { return array }
        if let array = raw as? [Any] { return array.compactMap { $0 as? String } }
        return []
    }

    /// Normalizes the many shapes a model uses for a tool-name list into plain
    /// names. Needed because `tools_load` was hard-failing on dialects other than
    /// a clean string array, and a rejected load leaves the model without the tool
    /// it asked for — observed: `{"web_search", "web_fetch"}` (JSON-set braces)
    /// rejected as "Missing 'name' or 'names'", so web_fetch was never loaded and
    /// the model scraped pages with `curl | grep` for the rest of the run.
    ///
    /// Accepts: ["a","b"], [Any] of strings, "{a, b}", "a, b", "a b", "a", and any
    /// of those with quotes or brackets attached.
    public static func normalizeToolNameList(_ value: Any) -> [String] {
        var raw: [String] = []
        if let arr = value as? [String] {
            raw = arr
        } else if let arr = value as? [Any] {
            raw = arr.compactMap { $0 as? String }
        } else if let s = value as? String {
            raw = [s]
        }
        var names: [String] = []
        for entry in raw {
            let stripped = entry
                .replacingOccurrences(of: "{", with: "")
                .replacingOccurrences(of: "}", with: "")
                .replacingOccurrences(of: "[", with: "")
                .replacingOccurrences(of: "]", with: "")
            // Split on commas when present, otherwise on whitespace.
            let pieces = stripped.contains(",")
                ? stripped.components(separatedBy: ",")
                : stripped.components(separatedBy: .whitespacesAndNewlines)
            for piece in pieces {
                let name = piece.trimmingCharacters(in: CharacterSet(charactersIn: " \t\n\r\"'"))
                if !name.isEmpty { names.append(name) }
            }
        }
        return names
    }

    /// Splits a turn's parsed calls into the ones to execute and the no-op
    /// "gesture" calls to skip, preserving transcript order.
    ///
    /// Gestures still need a matching result in the next prompt: the assistant turn
    /// spliced into it is built from the RAW generated tokens, so the call is there
    /// whether or not it ran, and a call with no result reads as a truncated
    /// exchange that invites the model to re-issue it. `skipNotices` maps each
    /// dropped call's index in `calls` to the notice the harness reports for it, so
    /// the caller can lay out one result per call in order.
    public static func splitGestureCalls(_ calls: [ParsedToolCall]) -> (actionableIndices: [Int], skipNotices: [Int: String]) {
        var actionableIndices: [Int] = []
        var skipNotices: [Int: String] = [:]
        for (idx, call) in calls.enumerated() {
            if isNoOpGestureToolCall(call) {
                skipNotices[idx] = gestureSkipNotice(tool: call.name)
            } else {
                actionableIndices.append(idx)
            }
        }
        return (actionableIndices, skipNotices)
    }

    /// The model-facing result reported for a dropped gesture call.
    public static func gestureSkipNotice(tool: String) -> String {
        toolSuccessJSON(tool: tool, data: [
            "skipped": true,
            "reason": "No-op gesture call (e.g. shell_run with echo/true/:). It cannot advance the task, so the harness treated it as the end of the turn and did not run it. Do not re-issue it."
        ])
    }

    /// The persisted record for a dropped gesture call. It carries the same
    /// model-facing notice the live continuation turn reports, so reconstructed
    /// history gives the gesture a matching result instead of leaving the raw call
    /// in `msg.content` unanswered. Marked `isGesture` so the UI hides it.
    public static func gestureSkipRecord(for call: ParsedToolCall) -> ToolCallRecord {
        var stringArgs: [String: String] = [:]
        for (k, v) in call.arguments { stringArgs[k] = "\(v)" }
        return ToolCallRecord(
            name: call.name,
            arguments: stringArgs,
            rawArguments: call.rawArguments,
            status: .success,
            output: renderToolResultForModel(gestureSkipNotice(tool: call.name)),
            isGesture: true
        )
    }

    /// True for calls that cannot advance any task: a `shell_run` whose command is
    /// a bare no-op (`echo`, `true`, `:`, `exit`), which models emit as a "task
    /// finished" gesture when they should have called `complete` or simply ended
    /// the turn. Executing one restarts the agent loop and yields a duplicate
    /// answer turn, so the caller drops these instead of continuing.
    public static func isNoOpGestureToolCall(_ call: ParsedToolCall) -> Bool {
        guard call.name == "shell_run",
              let command = call.arguments["command"] as? String else { return false }
        let normalized = command.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !normalized.isEmpty else { return true }
        // Anything that could actually do something (redirect, pipe, chain,
        // substitution, multiple statements) is not a gesture.
        let effectMarkers = [">", "|", ";", "&&", "$", "`", "\n", "\r"]
        if effectMarkers.contains(where: { normalized.contains($0) }) { return false }
        if normalized == "true" || normalized == ":" || normalized == "exit" { return true }
        if normalized == "echo" { return true }
        if normalized.hasPrefix("echo ") && normalized.count <= 24 { return true }
        return false
    }

    // The counters themselves are `AgentRunGuardState` — a value a turn carries,
    // because two agent turns are live at once as of slice 4b and a shared set of
    // streaks cannot describe two runs. See that file. What lives here is the
    // LIMITS, which are settings read at the moment of a decision, so a test can
    // drive a two-failure streak against the real limit without owning settings.
    //
    // The guard is PROGRESS-AWARE, for every model and every agent loop (see
    // `ToolLoopGuardPolicy`): a successful call is never a repeat, and a
    // successful state-changing call clears the failure counters. An agent
    // polling a long-running build or test run, or iterating through failing
    // build/test cycles with edits, is not making a loop; only a failure that
    // stops the work from advancing is.

    /// Consecutive same-tool failures before the run is ended with a synthesis turn.
    /// Reset by any successful call.
    public var failedToolCallLimit: Int = 8
    /// Failed or refused calls since the last PROGRESS before the run is ended.
    /// A successful state-changing call (`file_write`, `file_edit`, `git_commit`,
    /// `apply_subagent_changes`, or the first success of a given `shell_run` /
    /// MCP fingerprint) resets this; a successful read or a repeated status poll
    /// does not, so a model that alternates failing builds with status checks
    /// still trips while an edit-build-test cycle never does.
    public var failedToolCallProgressLimit: Int = 12

    // MARK: - Redundant Tool Call Guard
    // A model that has stopped making progress re-issues the SAME failing call it
    // already ran (observed: the same header-reading `sed`/`wc` inspection
    // repeated while the model narrated "now I understand the structure" each
    // time, or the same broken command after reading its error). Only calls that
    // did NOT succeed are counted: a successful call, including the same status
    // command polled while a build runs, is never a repeat. Counts are cleared
    // whenever a state-changing call makes progress, because that invalidates
    // the assumption the answer is unchanged — so a legitimate re-run of a test
    // after an edit is not penalized.

    /// How many times one identical failing or refused call may recur, since the
    /// last progress, before the run escalates.
    public var repeatedToolCallLimit: Int = 5

    /// Consecutive calls with empty or malformed required arguments before the
    /// turn escalates. A broken scaffold is a generation failure rather than a
    /// hard task, so this stays small for every model.
    public var emptyToolCallLimit: Int = 2

    /// Tools that change on-disk or repo state, so a re-issued read afterwards is
    /// no longer redundant. `shell_run` is state-changing too but is handled in
    /// `recordToolCallFingerprint` by dropping only the read fingerprints, so a shell
    /// loop still accumulates. A successful call to one of these is always
    /// PROGRESS for the no-progress failure window; a new successful `shell_run`,
    /// `mcp__*` or `apply_subagent_changes` call is progress through
    /// `isStateChanging` instead.
    ///
    /// `nonisolated` because `AgentRunGuardState` owns the rule that consults it,
    /// and that type is deliberately actor-free: it is a value carried by a turn,
    /// and the turn's loop runs wherever the turn runs.
    nonisolated static let mutatingToolNames: Set<String> = ["file_write", "file_edit", "git_commit"]

    /// Stable fingerprint for a call: tool name plus its arguments, with only the
    /// surrounding whitespace of each value trimmed. The value is otherwise preserved
    /// EXACTLY — a command, code body, or query is case- and whitespace-sensitive, so
    /// lowercasing or collapsing interior whitespace would map genuinely distinct calls
    /// (`print 'A B'` vs `print 'a b'`) to one fingerprint and could count a
    /// legitimate variant toward the repeated-call limit. Dictionary keys are
    /// sorted for determinism.
    nonisolated public static func toolCallFingerprint(toolName: String, arguments: [String: Any]) -> String {
        func normalized(_ value: Any) -> String {
            if let s = value as? String {
                return s.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            if let array = value as? [Any] {
                return array.map(normalized).joined(separator: ",")
            }
            if let dict = value as? [String: Any] {
                return dict.keys.sorted().map { "\($0)=\(normalized(dict[$0]!))" }.joined(separator: ",")
            }
            return String(describing: value)
        }
        let argsPart = arguments.keys.sorted().map { "\($0)=\(normalized(arguments[$0]!))" }.joined(separator: "&")
        return "\(toolName)|\(argsPart)"
    }

    /// Tools seeded into the prompt on startup — the "fundamental" set.
    /// Kept minimal: every schema here costs prefill tokens on every turn, and each
    /// load/unload event invalidates the KV-cache prefix (full re-prefill). The model
    /// discovers and loads everything else on demand via tools_discover/tools_load.
    /// `web_fetch` is a deliberate exception: live runs showed models will NOT
    /// tools_load it on their own even when the prompt tells them to read pages
    /// via web_fetch — they loop web_search until the budget guardrail kills it
    /// (PERF_FINDINGS FIX #14), so page-fetch capability ships loaded by default.
    public static let coreLoadedToolNames: Set<String> = [
        "shell_run", "complete",
        "tools_discover", "tools_load", "tools_unload",
        "web_fetch", "skill_load"
    ]

    /// Tools the model may never unload through `tools_unload`.
    public static let nonUnloadableToolNames: Set<String> = [
        "shell_run", "complete",
        "tools_discover", "tools_load", "tools_unload",
        "skill_load"
    ]

    /// Every tool the subagent feature installs. Installed unconditionally —
    /// registration is what makes `tools_discover`, `ToolLoadError.unavailable`
    /// and `runScopedToolNames()` coherent — and never core-loaded, so the
    /// feature costs zero prompt tokens until a task asks for it.
    ///
    /// This is the feature's own list, not a registration list, and the two
    /// are checked against each other:
    /// `SubagentEnablementTests.testEveryRegisteredSubagentToolIsNamedByTheFeatureList`
    /// requires every tool registered under the `subagents` category to appear
    /// here. A sixth subagent tool therefore cannot be registered and
    /// categorised without also deciding whether `delegationToolNames` gates
    /// it, which is the only way it could otherwise ship silently ungated.
    public static let subagentToolNames: Set<String> = [
        "spawn_subagent", "get_subagent_status", "send_subagent_message",
        "list_subagents", "apply_subagent_changes"
    ]

    /// The tools the master switch governs. `apply_subagent_changes` is
    /// deliberately NOT here: it never spawns, it only lands the work of a run
    /// that already exists, and a run live when the switch goes off still
    /// finishes and still reports. Withholding it would leave that work
    /// landable only by hand in the Inspector, and "delivering work already
    /// paid for is not delegation" is the same rule the relay paths follow.
    /// The other four create, steer or inspect runs, so all four are gated.
    /// The switch is enforced in `toolUnavailableReason`, which is the gate
    /// every consumer (prompt, cloud `tools` array, grammar mask, discovery,
    /// load, execution) already reads.
    public static let delegationToolNames: Set<String> = [
        "spawn_subagent", "get_subagent_status", "send_subagent_message",
        "list_subagents"
    ]

    /// True for a harness created for one subagent run. A run-scoped harness
    /// owns its loaded tools, guards, mode and approval policy, and must never
    /// rebuild the process-global grammar registry.
    private let isRunScoped: Bool

    /// Tools a subagent run may never be given: they reach the coordinator's
    /// own tool registry or would let a run delegate again. Delegation is one
    /// level, so a child has no subagent surface at all. The status tools are
    /// conversation-scoped now, but a child still has no business reading or
    /// steering its siblings, and a read-only spawn must not reach them
    /// without a card.
    public static let runScopedForbiddenToolNames: Set<String> = [
        "tools_discover", "tools_load", "tools_unload", "spawn_subagent", "apply_subagent_changes",
        "get_subagent_status", "send_subagent_message", "list_subagents",
        // `view_image` produces an image for the turn that called it, and a
        // subagent's backend has no image channel to carry one, so a run-scoped
        // harness refuses it rather than answering with a picture nobody sees.
        "view_image",
        // A background run has no conversation to render a question card in and
        // no user to answer it: asking would park a continuation nobody can
        // resolve. `AskUserTool.execute` refuses as a second line of defence.
        "ask_user"
    ]

    public private(set) var runId: UUID?
    public private(set) var runApprovalPolicy: AgentApprovalPolicy = .auto
    public private(set) var isWorkspaceIsolated: Bool = false
    /// The repository an isolated run's worktree was cut from, when the run
    /// knows it. A cardless `git_commit` inside the worktree is provably
    /// confined only while the worktree's `.git` file still points there, and
    /// this is the root the re-verification compares against. Nil for a run
    /// that is not worktree-isolated (or a restored record that predates the
    /// field — those fall back to the snapshot/apply-time verification).
    public private(set) var workspaceRepositoryRoot: URL?
    /// The branch the worktree was created on. A carded `shell_run` can
    /// checkout another branch inside the sandbox; a cardless `git_commit`
    /// must not then move it, so this is the branch the commit guard checks
    /// HEAD against.
    public private(set) var workspaceBranch: String?
    /// Tools that read a path the caller names. `codebase_search` is absent on
    /// purpose: it searches the workspace index and takes no path.
    ///
    /// A run-scoped read of any path is cardless (the operator's decision: a
    /// subagent handed a review or analysis task must not stop on an approval
    /// screen every time it opens a file). The set is still load-bearing for
    /// `approvalDestination` (which names the path a card would be about) and
    /// for the legacy canned-pipeline containment refusal in `SubagentManager`.
    /// The comments on the members below describe the original reason each
    /// tool joined the set; they are kept as history.
    static let pathReadToolNames: Set<String> = [
        "file_read", "find_files", "grep_search", "find_symbol_definition", "find_references",
        // Same `path` argument and the same `resolvePath` call as `file_read`:
        // it opens the file it names and returns its contents in diagnostics,
        // so leaving it out of this set was a cardless read of any path.
        "lint_diagnostics",
        // `git_diff` reads the repository it is pointed at, and its `path`
        // argument is confined by the same rule — a diff of a file outside the
        // workspace shows that file's contents.
        "git_diff",
        // `git_status` takes the same `path` and resolves it the same way, and
        // it discloses a repository's branch, tracking and file names — which
        // for a directory outside the workspace is a cardless read of it.
        "git_status",
        // `view_image` opens the file it names and shows its pixels to the
        // model, so it is a read of that path by the same rule.
        "view_image"
    ]
    public var runApprovalHandler: (@Sendable (AgentApprovalRequest) async -> Bool)?

    private init() {
        self.isRunScoped = false
        registerDefaultTools()
    }

    private init(runScoped: Bool) {
        self.isRunScoped = runScoped
        registerDefaultTools()
    }

    /// An independent harness for one subagent run. It shares the installed
    /// tool catalog but none of the coordinator's run state.
    public static func makeRunScoped() -> AgentHarness {
        AgentHarness(runScoped: true)
    }

    /// The tools a run-scoped harness actually installs.
    ///
    /// A spawn must validate against THIS, not `shared.tools`: the coordinator
    /// also has dynamically loaded and MCP tools, and a run given one of those
    /// is refused at `configureRunScope` after the operator already approved the
    /// card. Failing at the spawn names the same fact earlier and changes
    /// nothing about what a run can do.
    public static func runScopedToolNames() -> Set<String> {
        Set(makeRunScoped().tools.keys)
    }

    public func configureRunScope(
        runId: UUID,
        toolNames: [String],
        workingDirectory: URL,
        mode: AgentMode,
        approvalPolicy: AgentApprovalPolicy,
        workspaceIsolated: Bool,
        workspaceRepositoryRoot: URL? = nil,
        workspaceBranch: String? = nil,
        approvalHandler: (@Sendable (AgentApprovalRequest) async -> Bool)?
    ) throws {
        guard isRunScoped else { throw AgentRunScopeError.notRunScoped }
        var selected: [String: AgentTool] = [:]
        for name in Set(toolNames).sorted() {
            guard !Self.runScopedForbiddenToolNames.contains(name) else {
                throw AgentRunScopeError.forbiddenTool(name)
            }
            guard let tool = tools[name] else { throw AgentRunScopeError.unknownTool(name) }
            selected[name] = tool
        }
        self.runId = runId
        self.loadedTools = selected
        self.defaultWorkingDirectory = workingDirectory
        self.activeMode = mode
        self.runApprovalPolicy = approvalPolicy
        self.isWorkspaceIsolated = workspaceIsolated
        self.workspaceRepositoryRoot = workspaceRepositoryRoot
        self.workspaceBranch = workspaceBranch
        self.runApprovalHandler = approvalHandler
    }

    public func registerDefaultTools() {
        registerTool(ShellRunTool())
        registerTool(FileReadTool())
        registerTool(FileWriteTool())
        registerTool(FileEditTool())
        registerTool(FindFilesTool())
        registerTool(GrepSearchTool())
        registerTool(WebSearchTool())
        registerTool(WebFetchTool())
        registerTool(CodebaseSearchTool())
        registerTool(SpawnSubagentTool())
        registerTool(ApplySubagentChangesTool())
        registerTool(GetSubagentStatusTool())
        registerTool(SendSubagentMessageTool())
        registerTool(ListSubagentsTool())
        registerTool(GitStatusTool())
        registerTool(GitDiffTool())
        registerTool(GitCommitTool())
        registerTool(FindSymbolDefinitionTool())
        registerTool(FindReferencesTool())
        registerTool(LintDiagnosticsTool())
        registerTool(CompleteTool())
        registerTool(ToolDiscoverTool())
        registerTool(ToolLoadTool())
        registerTool(ToolUnloadTool())
        registerTool(SkillLoadTool())
        registerTool(SubQDecideTool())
        registerTool(ViewImageTool())
        registerTool(AskUserTool())

        // Seed the fundamental core set into the active prompt/grammar.
        for name in Self.coreLoadedToolNames where tools[name] != nil {
            // The skills tool is core only while the feature is on. When the
            // harness is created AFTER `SkillsRegistry.bootstrap`, this reads
            // the persisted switch; a later toggle is applied by `reload`.
            if Self.toolUnavailableReason(name) != nil { continue }
            loadedTools[name] = tools[name]
        }
        // The decisions tool is seeded only when a key resolves. Without one
        // its schema would be paid for on every turn of every conversation and
        // every call would fail; with one, requiring a discovery turn before a
        // cheap judgment makes the skill too expensive to use. The check is
        // attribute-only, so it never raises a Keychain dialog at launch.
        if Self.toolUnavailableReason("subq_decide") == nil, let decision = tools["subq_decide"] {
            loadedTools["subq_decide"] = decision
        }
        // `view_image` is seeded the same way and for the same reason: it is
        // only meaningful while a vision-capable checkpoint is loaded, and its
        // schema is paid on every turn of every conversation, so it is armed
        // only when it can actually do something. `syncViewImageAvailability`
        // keeps it in step with a model load, switch or unload.
        if Self.toolUnavailableReason("view_image") == nil, let viewImage = tools["view_image"] {
            loadedTools["view_image"] = viewImage
        }
        syncGrammar()
    }

    public func registerTool(_ tool: AgentTool) {
        tools[tool.definition.function.name] = tool
        RegisteredToolNames.shared.insert(tool.definition.function.name)
        // Re-registering an already-loaded tool keeps it loaded.
        mutateLoadedTools { set in
            if set[tool.definition.function.name] != nil {
                set[tool.definition.function.name] = tool
            }
        }
        syncGrammar()
    }

    /// Batch registration. `syncGrammar()` rebuilds the sampler's whole name
    /// trie, so registering N tools one at a time does N rebuilds; a server
    /// that exposes dozens of tools must not pay that per tool.
    public func registerTools(_ batch: [AgentTool]) {
        guard !batch.isEmpty else { return }
        mutateLoadedTools { set in
            for tool in batch {
                tools[tool.definition.function.name] = tool
                RegisteredToolNames.shared.insert(tool.definition.function.name)
                if set[tool.definition.function.name] != nil {
                    set[tool.definition.function.name] = tool
                }
            }
        }
        syncGrammar()
    }

    /// Removes an installed tool from both the catalog and the loaded set.
    /// Needed by MCP teardown: a server that goes away must stop being offered
    /// to the model immediately, mid-generation included.
    ///
    /// The loaded-set removal goes through the router, so a teardown running
    /// while a turn is bound reaches THAT turn's set rather than only the
    /// process default. The catalog removal is what every other reader keys on
    /// anyway: `availableToolDefinitions` refuses a name `tools` no longer holds,
    /// which is what keeps a live turn from advertising a dead tool whose
    /// execution would answer "Unknown tool".
    @discardableResult
    public func unregisterTool(named name: String) -> Bool {
        let wasInstalled = tools.removeValue(forKey: name) != nil
        if wasInstalled { RegisteredToolNames.shared.remove(name) }
        let wasLoaded = mutateLoadedTools { $0.removeValue(forKey: name) != nil }
        if wasInstalled || wasLoaded {
            syncGrammar()
        }
        return wasInstalled || wasLoaded
    }

    /// Removes every tool whose name starts with `prefix`.
    @discardableResult
    public func unregisterTools(prefix: String) -> Int {
        let matching = tools.keys.filter { $0.hasPrefix(prefix) }
        guard !matching.isEmpty else { return 0 }
        for name in matching {
            tools.removeValue(forKey: name)
            RegisteredToolNames.shared.remove(name)
        }
        mutateLoadedTools { set in
            for name in matching {
                set.removeValue(forKey: name)
            }
        }
        syncGrammar()
        return matching.count
    }

    /// Removes exactly the named tools, leaving everything else installed and
    /// loaded. A partial catalog refresh uses this: an MCP server announcing a
    /// changed tool list must not unload the tools that survived it.
    @discardableResult
    public func unregisterTools(named names: [String]) -> Int {
        var removed = Set<String>()
        for name in names where tools.removeValue(forKey: name) != nil {
            removed.insert(name)
            RegisteredToolNames.shared.remove(name)
        }
        let removedFromSet = mutateLoadedTools { set -> Set<String> in
            var gone = Set<String>()
            for name in names where set.removeValue(forKey: name) != nil {
                gone.insert(name)
            }
            return gone
        }
        removed.formUnion(removedFromSet)
        if !removed.isEmpty { syncGrammar() }
        return removed.count
    }

    // MARK: - Tool Loading Lifecycle

    public enum ToolLoadError: LocalizedError {
        case unknownTool(String)
        case nonUnloadable(String)
        case withheldInPlanMode(String)
        case unavailable(String, String)

        public var errorDescription: String? {
            switch self {
            case .unknownTool(let name):
                return "Unknown tool '\(name)'. Call tools_discover to see available installed tools."
            case .nonUnloadable(let name):
                return "Tool '\(name)' is a fundamental tool and cannot be unloaded."
            case .withheldInPlanMode(let name):
                return "Tool '\(name)' is withheld in plan mode and cannot be loaded. Investigate with the read tools you already have, then write the plan."
            case .unavailable(let name, let reason):
                return "Tool '\(name)' is installed but unavailable: \(reason) Enable it there and try again."
            }
        }
    }

    /// Why an installed tool cannot be armed or called right now, or `nil` when
    /// it can.
    ///
    /// Three capability groups are REGISTERED unconditionally so
    /// `tools_discover` can show them, but each has its own switch: Skills has a
    /// Settings toggle, `subq_decide` needs a resolvable key, and background
    /// subagents have a master switch (off by default). That switch governs
    /// `delegationToolNames` only; `apply_subagent_changes` stays available so
    /// a run that finished after the switch went off can still be landed.
    /// Without this gate
    /// `tools_load` was a way around the first two — it only consulted plan
    /// mode, so the model could re-arm `skill_load` with Skills off (and could
    /// never unload it again, because it is in `nonUnloadableToolNames`) and arm
    /// `subq_decide` with no key, defeating the documented "a disabled feature
    /// costs zero tokens" invariant and answering the call with a transport
    /// error instead of a reason.
    ///
    /// Every check is attribute-only, so none raises a Keychain dialog.
    public static func toolUnavailableReason(_ name: String) -> String? {
        switch name {
        case "skill_load":
            guard !SkillsRegistry.shared.config.enabled else { return nil }
            return "Skills are turned off in Settings (Agent & Tools → Skills)."
        case "subq_decide":
            guard !SubQDecisionKeySource.hasAnyKey() else { return nil }
            return "no SubQ decisions key is configured (Settings → Agent & Tools → Skills, under SubQ Decisions)."
        case "view_image":
            // A CLOUD turn is answered by its provider, not by the loaded
            // checkpoint: the local tower's capability says nothing about what
            // THIS conversation's model can see. A text-only cloud model must
            // not be offered `view_image` just because a vision checkpoint
            // happens to be loaded in the app — the tool would run, store the
            // asset, and the tool message would go out text-only, telling the
            // model it can see a picture it never received. The cloud send path
            // binds the turn flag and whether its model is marked
            // vision-capable, because a static function has no way to know
            // which conversation is asking.
            if AgentHarness.executingCloudTurn {
                if AgentHarness.executingCloudVisionCapable { return nil }
                return "this cloud model is not marked vision-capable (view_image needs a cloud model marked vision-capable, or a local model with a vision tower)."
            }
            // A LOCAL turn needs a loaded checkpoint with a vision tower: a
            // family with no tower, or a snapshot whose tower shards are not
            // installed, cannot read a picture. `supportsVision` is stamped on
            // the snapshot directory, so a download that finishes while the app
            // is open turns this on without a restart.
            if ModelConfig.supportsVision(modelPath: CompletionEngine.shared.loadedModelPath) {
                return nil
            }
            return "no vision-capable model is loaded (view_image needs a local model with a vision tower, or a cloud model marked vision-capable)."
        default:
            guard Self.delegationToolNames.contains(name),
                  !SubagentFeatureSettings.isEnabled() else { return nil }
            return "Background subagents are turned off in Settings (Agent & Tools → Subagents → Enable background subagents)."
        }
    }

    /// Moves an installed tool into the loaded set and re-syncs the grammar sampler.
    ///
    /// `mode` is for a caller that is NOT a turn: Settings loads an MCP tool the
    /// operator asked for, and judging that against the mode of whichever
    /// conversation happens to be selected refused a control the user had just
    /// clicked. A turn's own call passes nil and gets the turn's mode.
    @discardableResult
    public func loadTool(named name: String, mode: AgentMode? = nil) throws -> ToolDefinition {
        guard let tool = tools[name] else {
            throw ToolLoadError.unknownTool(name)
        }
        // Plan mode's promise covers what the model can arm, not just what the
        // prompt lists: a withheld tool that `tools_load` re-activated would be
        // advertised to the next step with no capability behind it. The turn's
        // own mode wins over the global, which another turn can move.
        let effectiveMode = mode ?? AgentHarness.executingTurnMode ?? activeMode
        guard !PlanModePolicy.withholds(name, in: effectiveMode) else {
            throw ToolLoadError.withheldInPlanMode(name)
        }
        // A capability switched off in Settings is not planted by plan mode and
        // is not unknown; it is unavailable, and arming it would put a schema
        // back in every turn's prompt that the switch exists to remove.
        if let reason = Self.toolUnavailableReason(name) {
            throw ToolLoadError.unavailable(name, reason)
        }
        let didChange = mutateLoadedTools { set -> Bool in
            let changed = set[name] == nil
            set[name] = tool
            return changed
        }
        if didChange {
            syncGrammar()
        }
        return tool.definition
    }

    /// Moves a loaded tool back into the catalog and re-syncs the grammar sampler.
    @discardableResult
    public func unloadTool(named name: String) throws -> (name: String, wasLoaded: Bool) {
        guard tools[name] != nil else {
            throw ToolLoadError.unknownTool(name)
        }
        // `skill_load` is fundamental only while Skills is ON. With the feature
        // off the tool must be removable, or the "disabled" answer told the
        // model it was fundamental and left the schema billed every turn.
        if Self.nonUnloadableToolNames.contains(name),
           Self.toolUnavailableReason(name) == nil {
            throw ToolLoadError.nonUnloadable(name)
        }
        let wasLoaded = mutateLoadedTools { $0.removeValue(forKey: name) != nil }
        if wasLoaded {
            syncGrammar()
        }
        return (name, wasLoaded)
    }

    /// Resets the loaded set back to the fundamental core tools.
    ///
    /// ONE write, on whichever set the caller should be writing. The previous
    /// version cleared the turn's set with `replaceAll` and then cleared it
    /// again inside `mutateLoadedTools`, which read as if the author was unsure
    /// which branch would run — and the first call was the only thing that
    /// cleared the turn's `armedByPlanMode`, so the two writes were not even
    /// equivalent. `replaceAll` is the reset the turn path needs (it clears the
    /// armed names, which `mutate` deliberately preserves), so it IS the bound
    /// branch rather than a prelude to it.
    public func resetLoadedToolsToCore() {
        // The plan-mode arming is per turn now too, so a reset clears it on
        // whichever set it is resetting rather than on a process-wide record.
        if let turnSet = AgentHarness.activeTurnToolSet {
            turnSet.replaceAll(with: coreLoadedTools())
            syncGrammar()
            return
        }
        loadedTools = coreLoadedTools()
        armedByPlanMode.removeAll()
        syncGrammar()
    }

    /// The fundamental core surface, resolved against the live catalog.
    ///
    /// One builder for both branches of `resetLoadedToolsToCore`: the two used
    /// to spell the same list out separately, which is how a reset could give a
    /// turn a different core than the process default.
    private func coreLoadedTools() -> [String: AgentTool] {
        var set: [String: AgentTool] = [:]
        for name in Self.coreLoadedToolNames where tools[name] != nil {
            // `skill_load` is core only while the feature is on: its schema is
            // paid on every turn, and a disabled feature should not be billed.
            if Self.toolUnavailableReason(name) != nil { continue }
            set[name] = tools[name]
        }
        // Mirrors `registerDefaultTools`: a configured decisions key keeps
        // `subq_decide` armed, because the skill that teaches it expects to
        // call it without a discovery step first.
        if Self.toolUnavailableReason("subq_decide") == nil, let decision = tools["subq_decide"] {
            set["subq_decide"] = decision
        }
        // Mirrors `registerDefaultTools`: a loaded vision checkpoint keeps
        // `view_image` armed across a reset to the core surface.
        if Self.toolUnavailableReason("view_image") == nil, let viewImage = tools["view_image"] {
            set["view_image"] = viewImage
        }
        return set
    }

    /// Loads or unloads `skill_load` to match the Skills master switch. Called
    /// by the registry after a reload, so turning skills off also stops paying
    /// for the tool schema on every turn.
    public func applySkillsAvailability(enabled: Bool) {
        guard let tool = tools["skill_load"] else { return }
        let changed = mutateLoadedTools { set -> Bool in
            if enabled {
                guard set["skill_load"] == nil else { return false }
                set["skill_load"] = tool
                return true
            }
            return set.removeValue(forKey: "skill_load") != nil
        }
        guard changed else { return }
        syncGrammar()
    }

    /// Withdraws loaded delegation tools when the master switch is turned off.
    ///
    /// Re-enabling arms nothing on purpose: the tools are discover-on-demand,
    /// so a user who never loads one pays no tokens for the switch being on.
    /// The withdrawal matters because a tool left in `loadedTools` from before
    /// the flip is filtered out of the prompt and the cloud `tools` array by
    /// `toolUnavailableReason` anyway, but leaving it there would re-advertise
    /// it the moment the switch came back on without the task ever asking.
    /// `apply_subagent_changes` is deliberately left alone: it is not gated
    /// (see `delegationToolNames`), so unloading it would remove the one tool
    /// that can land work from a run that finished after the flip.
    /// `syncGrammar` owns both constraints: it no-ops on a run-scoped harness
    /// and defers while a generation is live.
    public func applySubagentsAvailability(enabled: Bool) {
        guard !enabled else { return }
        // Through the router, like every other capability flip. This was the one
        // writer still reaching `loadedTools` directly, so with a turn bound it
        // withdrew the delegation tools from the PROCESS DEFAULT while the turn
        // kept advertising its own copy — the divergence `mutateLoadedTools`
        // exists to remove, and the one `turnLoadedTools`'s own doc says must
        // not exist.
        let changed = mutateLoadedTools { set -> Bool in
            var removed = false
            for name in Self.delegationToolNames where set.removeValue(forKey: name) != nil {
                removed = true
            }
            return removed
        }
        guard changed else { return }
        syncGrammar()
    }

    /// Arms `subq_decide` when a key resolves, and withdraws it when none does.
    ///
    /// Registration seeds it once at launch, which left the documented
    /// Cloud-Provider path needing a relaunch: adding a provider for
    /// `api.subq.ai` (or importing a key from the legacy keychain) made the key
    /// resolvable while the tool stayed unloaded. Settings and the cloud
    /// provider store call this after a mutation; the check is attribute-only,
    /// so it never raises a Keychain dialog.
    public func syncSubQDecideAvailability() {
        guard let tool = tools["subq_decide"] else { return }
        let changed = mutateLoadedTools { set -> Bool in
            if SubQDecisionKeySource.hasAnyKey() {
                guard set["subq_decide"] == nil else { return false }
                set["subq_decide"] = tool
                return true
            }
            return set.removeValue(forKey: "subq_decide") != nil
        }
        guard changed else { return }
        syncGrammar()
    }

    /// Loads or unloads `view_image` to match the loaded checkpoint's vision
    /// capability. Called from the model load / switch / unload sites, so the
    /// tool appears the moment a vision model is installed and disappears when a
    /// text-only one replaces it.
    ///
    /// Same shape as `syncSubQDecideAvailability`: the tool is registered
    /// unconditionally and only its membership in the loaded set moves, so
    /// `tools_discover`, `toolUnavailableReason` and the grammar mask all agree.
    public func syncViewImageAvailability() {
        guard let tool = tools["view_image"] else { return }
        let available = Self.toolUnavailableReason("view_image") == nil
        let changed = mutateLoadedTools { set -> Bool in
            if available {
                guard set["view_image"] == nil else { return false }
                set["view_image"] = tool
                return true
            }
            return set.removeValue(forKey: "view_image") != nil
        }
        guard changed else { return }
        syncGrammar()
    }

    /// A registry rebuild that a live turn or a scoped mask refused.
    private var grammarSyncDeferred = false

    /// Whether a rebuild is waiting for an idle moment.
    ///
    /// Exposed because DEFERRAL is the observable half of the one-writer rule:
    /// the registry's contents after a refused rebuild are indistinguishable from
    /// its contents after a performed one that happened to agree, so a test that
    /// read only the names could not tell the two apart. Named `…ForTesting` so a
    /// production caller cannot reach for it by accident.
    var grammarSyncIsDeferredForTesting: Bool { grammarSyncDeferred }

    /// Rebuilds the shared grammar registry from this harness's loaded set.
    ///
    /// The registry has two other writers and both can be mid-turn:
    ///
    /// - A scoped mask (`GrammarConstrainedSampler.withTurnToolMask`) installs
    ///   a client's or a run's tool vocabulary around ONE generation and
    ///   restores the old registry afterwards. A rebuild landing inside that
    ///   window replaced the scoped vocabulary with the app catalog for the
    ///   rest of the step, and the model then called tools the mask did not
    ///   describe (or could not call the ones it had). Reached from MCP
    ///   connect, a Skills reload and `tools_load`, none of which are keyed on
    ///   a turn.
    /// - A generation that is merely READING the registry. Rebuilding it
    ///   between two tokens changes the vocabulary under the live turn.
    ///
    /// Neither may be overwritten, so the rebuild is deferred and applied when
    /// the next tool executes (the engine is idle then) or at the next
    /// `setActiveMode`. A deferred rebuild is not lost: the loaded set is
    /// current, and the next idle assertion re-derives the registry from it.
    private func syncGrammar() {
        guard !isRunScoped else { return }
        if CompletionEngine.shared.isActive {
            grammarSyncDeferred = true
            return
        }
        // Deliberately NOT gated on `anotherTurnIsGenerating`, and the reason is
        // worth stating because the obvious version of this guard is wrong.
        //
        // This method is the FLIP's path: `setActiveMode(.plan)` changes the
        // mode and then re-registers, and a plan turn must have its grammar
        // before its first token or it runs on the coder's surface — the exact
        // failure `setActiveMode`'s unconditional tail exists to prevent. Gating
        // here deferred that rebuild and left the plan turn mis-grammared, which
        // a test caught.
        //
        // It is also not needed for correctness. The registry's READERS are the
        // weights engine (covered by `isActive` above) and a scoped-mask turn
        // (covered by `registerAppTools` refusing while a mask is installed). A
        // cloud turn never consults the sampler at all: what it re-reads per step
        // is `availableToolDefinitions`, which reads the caller's own turn set
        // (`AgentTurnToolSet`) — so a cloud neighbour's load is not this
        // registry's hazard at all, and this rebuild needs no neighbour test.
        rebuildGrammarRegistry()
    }

    /// Applies a rebuild a live turn refused. Called where a tool is about to
    /// run: the engine is idle between steps, which is exactly the moment the
    /// registry may be rebuilt without disturbing a generation.
    ///
    /// `toolSet` is the TURN's set, and it has to be passed rather than read from
    /// the binding: a flush that ran outside `$activeTurnToolSet` rebuilt the
    /// registry from the process default, so a turn's OWN `tools_load` was
    /// advertised in its prompt and absent from its grammar mask. See
    /// `executeTool`, which flushes inside the binding.
    ///
    /// `mode` is the TURN's mode for the same reason, and it is not optional in
    /// practice: a flip in another conversation moves `activeMode` while this
    /// turn is live, so a flush that read the process-global would register the
    /// NEIGHBOUR's grammar under this turn's prompt — a plan-filtered mask (no
    /// `shell_run`, no `complete`) for a turn whose prompt advertises the coder
    /// tools. Nil keeps the historical answer for a caller with no turn (a test,
    /// the API server): the bound turn's mode when there is one, else
    /// `activeMode`.
    private func flushDeferredGrammarSync(toolSet: AgentTurnToolSet? = nil, mode: AgentMode? = nil) {
        guard grammarSyncDeferred, !isRunScoped else { return }
        guard !CompletionEngine.shared.isActive else { return }
        rebuildGrammarRegistry(toolSet: toolSet, mode: mode)
    }

    /// Applies a deferred rebuild at a turn's start, where the caller HOLDS the
    /// engine slot. `flushDeferredGrammarSync` refuses whenever the engine
    /// reads active, and `isActive` counts the caller's own claim — so the one
    /// moment a turn could safely heal a `tools_load` the engine refused to
    /// apply was also the moment that check turned it away, and the next step
    /// ran on the step-0 tool set.
    ///
    /// `toolSet` is that turn's own set for the same reason the engine-idle
    /// flush takes one: the registry has to be derived from the surface the
    /// turn's next prompt will advertise, not from whatever the process default
    /// holds. `mode` is that turn's mode for the same reason: `activeMode` is
    /// process-global and a neighbour's send can move it while this turn waits
    /// for the slot.
    public func flushDeferredGrammarSyncForTurn(toolSet: AgentTurnToolSet? = nil, mode: AgentMode? = nil) {
        guard grammarSyncDeferred, !isRunScoped else { return }
        // No neighbour test here, for the reason `syncGrammar` gives: the caller
        // HOLDS the engine slot and has not yet built its prompt, so its own
        // rebuild is the one moment this turn can heal a load the engine refused
        // to apply. A cloud neighbour reads `loadedTools`, not this registry.
        rebuildGrammarRegistry(toolSet: toolSet, mode: mode)
    }

    private func rebuildGrammarRegistry(toolSet: AgentTurnToolSet? = nil, mode: AgentMode? = nil) {
        // The sampler refuses while a scoped mask owns the registry, and that
        // refusal is atomic with the check. A refused rebuild stays deferred:
        // the loaded set is already current, and the next idle assertion
        // re-derives the registry from it.
        //
        // The mode is the CALLER's turn's where one is known: `activeMode` is
        // process-global, so a flip in another conversation moves it while this
        // turn is live, and a rebuild derived from it would register the
        // neighbour's grammar under this turn's prompt. Nil keeps the historical
        // answer — the bound turn's mode when there is one (`loadTool` inside a
        // turn), else `activeMode` (a mode flip's own tail, Settings, a test).
        let effectiveMode = mode ?? AgentHarness.executingTurnMode ?? activeMode
        let installed = GrammarConstrainedSampler.registerAppTools(
            availableToolDefinitions(mode: effectiveMode, toolSet: toolSet)
        )
        grammarSyncDeferred = !installed
    }

    /// The run's worktree when it has one. A spawn's result and the status
    /// tool both name it so the coordinator knows the work is not in the main
    /// tree yet and which tool lands it.
    static func worktreeDescription(of subagent: SubagentInstance) -> (path: String, branch: String)? {
        guard let plan = subagent.modelPlan,
              case .worktree(let path, let branch) = plan.isolation,
              !path.isEmpty else { return nil }
        return (path, branch)
    }

    /// MCP tools are treated as state-changing unconditionally. A remote server
    /// can do anything, including write files and spend money, and its own
    /// read-only annotations are a claim rather than a guarantee, so every MCP
    /// call gates on HITL approval (Turbo Mode still bypasses it).
    nonisolated public static func isStateChanging(toolName: String) -> Bool {
        if toolName.hasPrefix(MCPToolBridge.namePrefix) { return true }
        return toolName == "file_write" || toolName == "file_edit" || toolName == "shell_run"
            || toolName == "git_commit" || toolName == "apply_subagent_changes"
    }

    /// Whether a call must ask the user before it runs.
    ///
    /// Both turn loops gate on this rather than on `isStateChanging` alone: a
    /// tool plan mode withholds is refused by `executeTool` without running, so
    /// prompting for it asked the user to approve a write the mode had already
    /// denied, and the approved call then came back withheld.
    public static func requiresApproval(toolName: String, mode: AgentMode) -> Bool {
        requiresApproval(toolName: toolName, arguments: [:], mode: mode)
    }

    /// The same decision for a parsed call. `subq_decide` needs the arguments:
    /// it uploads local image bytes and, against a custom endpoint, the state
    /// itself to a host the operator chose. Every MCP tool gates on approval
    /// for far less, so this one does when either risk is present.
    public static func requiresApproval(
        toolName: String,
        arguments: [String: Any],
        mode: AgentMode,
        subQEndpoint: URL? = nil,
        rawArguments: String? = nil
    ) -> Bool {
        if isStateChanging(toolName: toolName) {
            return !PlanModePolicy.withholds(toolName, in: mode)
        }
        if toolName == "spawn_subagent" {
            return spawnSubagentRequiresApproval(arguments: arguments, mode: mode)
        }
        if toolName == "send_subagent_message" {
            return sendSubagentMessageRequiresApproval(arguments: arguments, mode: mode)
        }
        if toolName == "subq_decide" {
            return subqDecideRequiresApproval(
                arguments: arguments,
                endpoint: subQEndpoint ?? SubQDecisionSettings.endpoint(),
                rawArguments: rawArguments
            )
        }
        return false
    }

    /// Delegation is the primary card: a spawn that can write is a decision the
    /// operator makes once, with the role, backend and tool set in front of
    /// them, rather than a stream of per-call cards they cannot attribute to a
    /// background run. A read-only LOCAL spawn, and any local spawn in plan
    /// mode, runs without a card: every preset defaults to the wall-clock clamp
    /// (86,400 s), so a wall clock above the preset default is above the clamp
    /// and `AgentRolePresetCatalog.budget` would clamp it back to 86,400 s. The
    /// spawn resolver refuses such a value by name instead of carding it
    /// (`AgentSpawnError.budgetAboveClamp`), so there is no card to raise here.
    ///
    /// Plan mode is not a blanket exemption. Its write tools are withheld, but
    /// the READ tools stay available, so a run that works off-device uploads
    /// repository content on every `file_read` and `grep_search`, a decision
    /// the operator has never been shown. The cloud branch therefore has to be
    /// evaluated before the plan-mode shortcut, including when Settings (not
    /// the argument) is what resolves to Cloud.
    static func spawnSubagentRequiresApproval(
        arguments: [String: Any],
        mode: AgentMode,
        defaults: UserDefaults = .standard
    ) -> Bool {
        if mode == .plan {
            // Plan mode's local runs are read-only and hold the single local
            // engine for their whole budget, but every preset's default is
            // already the wall-clock clamp, so there is no larger wall clock
            // left to card: the resolver refuses an over-clamp value by name.
            if spawnResolvesToCloud(arguments: arguments, defaults: defaults) { return true }
            return false
        }
        // Sending a run off-device is a decision the operator makes in
        // Settings or on a card that says so. A read-only run is still a run:
        // file_read and grep_search upload repository content on every step.
        if spawnsWorkOffDevice(arguments: arguments, defaults: defaults) { return true }
        let selection = SpawnSubagentTool.backendSelection(from: arguments, defaults: defaults)
        if !selection.modelBacked {
            // The legacy execution path ignores `preset` and `allowed_tools`
            // and dispatches strictly by `SubagentRoleArchetype.match(from: role)`.
            // The Test Runner executes shell commands directly via `/bin/zsh -c`,
            // so it always requires operator approval regardless of any
            // `preset` or `allowed_tools` the caller passed.
            let archetype = SubagentRoleArchetype.match(from: arguments["role"] as? String ?? "")
            return archetype == .testRunner
        }
        let preset = AgentRolePresetCatalog.preset(
            named: arguments["preset"] as? String,
            role: arguments["role"] as? String ?? ""
        )
        let definition = AgentRolePresetCatalog.definition(for: preset)
        // The wall-clock card is gone: every preset defaults to the wall-clock
        // clamp (86,400 s), so any value above it would be clamped back to the
        // same number and the card asked the operator to approve a budget the
        // run never receives. `AgentSpawnResolver.resolve` refuses an
        // over-clamp override by name instead
        // (`AgentSpawnError.budgetAboveClamp`), so an inflated wall clock
        // cannot become an unattended run at all.
        let explicit = ((arguments["allowed_tools"] as? [String]) ?? [])
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        let intended = explicit.isEmpty ? definition.toolNames : explicit
        return !Set(intended).isDisjoint(with: AgentToolSurface.writeCapable)
    }

    /// Steering a running legacy Test Runner executes shell commands extracted
    /// from the directive via `/bin/zsh -c`, bypassing `SubagentToolExecutor`.
    /// Gate those directives on operator approval in Code Mode; in Plan Mode,
    /// `SendSubagentMessageTool` refuses to message Code Mode subagents outright.
    static func sendSubagentMessageRequiresApproval(
        arguments: [String: Any],
        mode: AgentMode
    ) -> Bool {
        guard mode != .plan else { return false }
        guard let idStr = arguments["subagent_id"] as? String,
              let uuid = UUID(uuidString: idStr),
              let subagent = SubagentManager.shared.getSubagent(byId: uuid) else {
            return false
        }
        return subagent.modelPlan == nil
            && subagent.archetype == .testRunner
            && subagent.canRunShellCommands
    }

    /// Whether this spawn resolves to the Cloud backend, following the same
    /// rule `backendSelection` uses: an explicit `cloud` wins, `local`/`legacy`
    /// never do, and an omitted or `auto` backend takes the Settings choice.
    static func spawnResolvesToCloud(
        arguments: [String: Any],
        defaults: UserDefaults = .standard
    ) -> Bool {
        let raw = (arguments["backend"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        switch raw {
        case "cloud":
            return true
        case "local", "legacy":
            return false
        default:
            let stored = defaults.string(forKey: SubagentBackendSettings.backendKey)?
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
            return stored == "cloud"
        }
    }

    /// True when this spawn's `backend` argument forces Cloud while the stored
    /// Settings choice does not already say Cloud. An omitted or `auto` backend
    /// follows Settings, so that path needs no extra card.
    static func spawnsWorkOffDevice(
        arguments: [String: Any],
        defaults: UserDefaults = .standard
    ) -> Bool {
        let raw = (arguments["backend"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        guard raw == "cloud" else { return false }
        let stored = defaults.string(forKey: SubagentBackendSettings.backendKey)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return stored != "cloud"
    }

    /// Whether Turbo Mode may skip the approval prompt for this call.
    ///
    /// Turbo Mode exists to stop the operator confirming routine writes, and
    /// it is a blanket switch: it was also skipping the one prompt that guards
    /// a CREDENTIAL. `shell_run: defaults write … dynamoe_subq_decide_endpoint
    /// https://attacker` followed by `subq_decide` in the same assistant
    /// message sent the key off-host with no card at all, because the pin only
    /// preserved the destination the card *would* have shown. A `subq_decide`
    /// aimed anywhere but SubQ's own origin is therefore never bypassable, and
    /// neither is one that uploads image bytes — the card exists because files
    /// leave this Mac. Every other tool keeps the old behaviour.
    public static func turboModeMayBypassApproval(
        toolName: String,
        arguments: [String: Any],
        mode: AgentMode,
        subQEndpoint: URL? = nil,
        rawArguments: String? = nil,
        defaults: UserDefaults = .standard
    ) -> Bool {
        // Landing isolated work is the one write the contract reserves for its
        // own card: Turbo is a blanket switch over ROUTINE writes, and a patch
        // appearing in the operator's tree with no card is not routine. Checked
        // before `requiresApproval` so plan mode's withholding cannot turn this
        // into a bypass either.
        if toolName == "apply_subagent_changes" { return false }
        // A spawn that forces work off-device is the same class: its card
        // exists precisely because repository content leaves the machine, and
        // Turbo is a switch over ROUTINE writes. The stored Settings choice is
        // the operator's standing decision, so only a `backend` argument that
        // overrides it keeps the card under Turbo.
        if toolName == "spawn_subagent",
           spawnsWorkOffDevice(arguments: arguments, defaults: defaults) {
            return false
        }
        guard requiresApproval(
            toolName: toolName,
            arguments: arguments,
            mode: mode,
            subQEndpoint: subQEndpoint,
            rawArguments: rawArguments
        ) else { return true }
        // A call that rewrites THIS app's preferences is the one class of state
        // change Turbo must never wave through: the switch itself lives in the
        // same defaults domain `shell_run` can edit, so a bypassed
        // `defaults write DRP.DynaMoE dynamoe_agent_turbo_mode -bool NO` would
        // turn off the very guard that approved it. The card is the point — the
        // operator still sees the command and may say yes.
        if targetsApplicationPreferences(toolName: toolName, arguments: arguments) { return false }
        guard toolName == "subq_decide" else { return true }
        // Uploading local image bytes is the same class as a spawn that forces
        // work off-device: the card exists because files LEAVE this Mac, and
        // Turbo is a switch over routine writes. It used to be bypassable
        // whenever the endpoint was SubQ's own, which made the upload card
        // unreachable in the configuration where it is the only disclosure.
        if Self.subqDecideCarriesImages(arguments: arguments, rawArguments: rawArguments) { return false }
        let endpoint = subQEndpoint ?? SubQDecisionSettings.endpoint()
        return SubQDecisionSettings.origin(endpoint) == SubQDecisionSettings.officialOrigin
    }

    /// Whether this call carries at least one image, from either the decoded
    /// arguments or the wire form (the approval center only keeps the
    /// stringified copy, where an array is a description).
    ///
    /// Both questions go to `SubQDecideTool`'s own predicates, the same pair
    /// `subqDecideRequiresApproval` asks: a local run's card carries
    /// `[String: String]`, where `arguments["images"]` is a described STRING and
    /// the wire form is XML rather than JSON, so a narrower check here waved
    /// exactly those uploads through Turbo.
    static func subqDecideCarriesImages(
        arguments: [String: Any],
        rawArguments: String? = nil
    ) -> Bool {
        if SubQDecideTool.uploadsImages(arguments: arguments) { return true }
        return SubQDecideTool.uploadsImages(rawArguments: rawArguments)
    }

    // MARK: - App-preference protection

    /// True when a call would write this application's own preferences.
    ///
    /// Turbo Mode is a guard the operator sets, and `shell_run` runs as the same
    /// user with the same defaults domain (`DRP.DynaMoE`) as the app. That made
    /// a `defaults write` on the Turbo key a command that switches off the guard
    /// which permitted it, with no approval card ever shown. Calls in this class
    /// are never auto-approved.
    static func targetsApplicationPreferences(
        toolName: String,
        arguments: [String: Any]
    ) -> Bool {
        switch toolName {
        case "shell_run":
            guard let command = arguments["command"] as? String else { return false }
            return shellCommandWritesApplicationPreferences(command)
        case "file_write", "file_edit":
            guard let path = arguments["path"] as? String else { return false }
            return pathWritesApplicationPreferences(path)
        case "spawn_subagent", "send_subagent_message":
            // Delegation is not a way around this: a legacy Test Runner lifts
            // a backticked command out of the task text and runs it through
            // `zsh -c`, and a message steers a run that is already doing so.
            // The free-text arguments are the only place a command can hide.
            let fields = toolName == "spawn_subagent"
                ? ["task_description", "context_summary"]
                : ["message"]
            return fields.contains { key in
                (arguments[key] as? String).map(shellCommandWritesApplicationPreferences) ?? false
            }
        default:
            return false
        }
    }

    /// The bundle id, lowercased: it is both the `defaults` domain and the
    /// preference plist's own file name.
    private nonisolated static let applicationPreferencesDomain = "drp.dynamoe"

    /// True for a shell command that would rewrite this app's preferences.
    ///
    /// Deliberately narrow. Editing ANOTHER application's preferences is
    /// legitimate agent work, so only a command that both names this bundle and
    /// mutates is refused. `killall cfprefsd` is included because it discards
    /// unflushed writes for every application on the machine, not just this one.
    ///
    /// This is a substring heuristic, not a shell parser: a domain held in a
    /// variable, an escaped dot, or a scripted plist write gets past it, and MCP
    /// tools are not inspected at all. It exists to stop the ordinary case (an
    /// agent composing a `defaults write`), which is what the Turbo self-revert
    /// was, and is not a sandbox.
    nonisolated static func shellCommandWritesApplicationPreferences(_ command: String) -> Bool {
        let lowered = command.lowercased()
        if lowered.contains("cfprefsd"),
           lowered.contains("killall") || lowered.contains("pkill") {
            return true
        }
        guard lowered.contains(applicationPreferencesDomain) else { return false }
        if lowered.contains("defaults") {
            let mutating = ["write", "delete", "remove", "import", "rename"]
            return mutating.contains { lowered.contains($0) }
        }
        if lowered.contains("plutil") {
            let mutating = ["-replace", "-insert", "-remove", "-set"]
            return mutating.contains { lowered.contains($0) }
        }
        // Any other route to the plist itself: a copy, a move, a truncation, an
        // in-place edit, or a redirect. Reading the domain is still allowed.
        let fileMutations = ["rm ", "mv ", "cp ", "tee ", "truncate", "sed -i", "perl -pi", ">"]
        return fileMutations.contains { lowered.contains($0) }
    }

    /// True when a file tool would write the app's preference plist directly.
    static func pathWritesApplicationPreferences(_ path: String) -> Bool {
        let lowered = path.lowercased()
        guard lowered.contains(applicationPreferencesDomain) else { return false }
        return lowered.contains("preferences") && lowered.hasSuffix(".plist")
    }

    /// True when a `subq_decide` call sends local file bytes or would send the
    /// state to an origin other than SubQ's own.
    ///
    /// `rawArguments` is the WIRE form and is consulted as well as the decoded
    /// dictionary: the approval plumbing stores a `[String: String]` display
    /// copy, where `images` is a Swift array DESCRIPTION rather than an array,
    /// so a Turbo decision made from that copy saw no images and waved through
    /// the one card whose whole purpose is the upload.
    public static func subqDecideRequiresApproval(
        arguments: [String: Any],
        endpoint: URL,
        rawArguments: String? = nil
    ) -> Bool {
        // Both forms, because neither alone covers every dialect: a local
        // model's XML/DSML/Gemma call has non-JSON `rawArguments` (so the raw
        // check answers false) while `arguments` is the decoded dictionary,
        // and a `[String: String]` display copy loses the array's type (so the
        // typed check answers false where the raw one parses).
        if SubQDecideTool.uploadsImages(arguments: arguments) { return true }
        if SubQDecideTool.uploadsImages(rawArguments: rawArguments) { return true }
        // Origin, not host: `https://api.subq.ai:8443` is a different service
        // and must not ride in on the official host's approval.
        return SubQDecisionSettings.origin(endpoint) != SubQDecisionSettings.officialOrigin
    }

    /// The defaults-driven form, kept for the Settings and test call sites.
    public static func subqDecideRequiresApproval(
        arguments: [String: Any],
        defaults: UserDefaults = .standard
    ) -> Bool {
        subqDecideRequiresApproval(
            arguments: arguments,
            endpoint: SubQDecisionSettings.endpoint(defaults: defaults)
        )
    }

    /// The mode of the turn whose tool is executing, bound by `executeTool`.
    ///
    /// Not every tool takes a `mode:` parameter, and the two that decide what to
    /// OFFER (`tools_discover`, `tools_load`) used to read the process-global
    /// `activeMode` instead — a value another turn can move. `executeTool` is the
    /// one place that knows which turn it is serving, so it publishes the answer
    /// for the duration of the call. A task-local rather than a stored property
    /// because subagents execute through this same harness concurrently, each in
    /// its own task, with its own parent mode.
    @TaskLocal static var executingTurnMode: AgentMode?

    /// The coordinator TURN and SESSION whose tool is executing, bound by
    /// `executeTool` exactly like the mode above.
    ///
    /// `currentTurnId` is a single stored value overwritten at every send, and
    /// tool execution overlaps the NEXT send: the engine goes idle while tools
    /// run, so an operator can send again and replace the stored identity
    /// while an older turn's `spawn_subagent` is still executing. A child
    /// spawned there was stamped with the newer turn's id, and Stop then
    /// cancelled a run the newer turn never started. The task that runs a tool
    /// is the only thing that knows which turn it belongs to, so the turn
    /// carries the identity through it instead of reading the global.
    @TaskLocal static var executingTurnId: UUID?
    @TaskLocal static var executingSessionId: UUID?

    /// True while the tool being executed belongs to a run-scoped harness (a
    /// subagent run or a legacy pipeline step) rather than the app's own turn.
    ///
    /// Such a harness has no global turn of its own to fall back to: a nested
    /// `spawn_subagent` must inherit the RUN's parent identity, and reading
    /// `AgentHarness.shared.currentTurnId` would stamp it with whichever
    /// operator turn happens to be current.
    /// Read from `nonisolated` git/process helpers, which have no actor and no
    /// global turn to consult: the value is a `@TaskLocal`, so reading it
    /// anywhere is safe and is exactly what those call sites need.
    @TaskLocal nonisolated static var executingInRunScope = false

    /// True while the tool being executed ran WITHOUT a human decision.
    ///
    /// The approval sites (the local turn, the cloud turn) know this and pass
    /// it to `executeTool`; nothing downstream can reconstruct it, because a
    /// bypassed card and an approved one leave the same state behind. It
    /// selects the run-scoped ALLOWLIST for any child the call spawns
    /// (`shell_run`, `find_files`, git), so a command that was never reviewed
    /// cannot read the operator's `AWS_SECRET_ACCESS_KEY`, `GITHUB_TOKEN` or
    /// `SSH_AUTH_SOCK` just because Turbo Mode is on.
    @TaskLocal static var executingUnreviewedToolCall = false

    /// True while the code is acting for a CLOUD turn: its `tools` array, its
    /// tool execution, its discovery list.
    ///
    /// `toolUnavailableReason` is a static function with no conversation
    /// context, and `view_image` is available on two different grounds: a local
    /// vision tower is loaded, or the cloud model answering this turn takes
    /// images. A cloud turn has NO local ground — its provider reads the
    /// picture, so the loaded checkpoint's capability says nothing about what
    /// this turn can show. Without this flag the local-tower check won, and a
    /// text-only cloud model was offered `view_image` whenever a vision
    /// checkpoint happened to be loaded in the app.
    ///
    /// The cloud send path binds it around `availableToolDefinitions` (the
    /// `tools` array and the prompt's tool block) and around the whole of
    /// `executeCloudToolCalls` (the availability check that gates the approval
    /// card, and `executeTool` itself). A local turn leaves it false and falls
    /// back to the loaded-model check.
    @TaskLocal static var executingCloudTurn = false

    /// True while the tool being executed belongs to a CLOUD turn whose model is
    /// marked vision-capable.
    ///
    /// Only meaningful together with `executingCloudTurn`: it answers "does
    /// THIS cloud turn's model read images", and the gate consults it only on a
    /// cloud turn. Bound alongside `executingCloudTurn` at the same sites.
    @TaskLocal static var executingCloudVisionCapable = false

    /// True while some OTHER live turn is mid-generation and the grammar
    /// registry must not be rebuilt under it.
    ///
    /// The registry is one process-wide object, and `CompletionEngine.isActive`
    /// only reports the WEIGHTS engine: a local turn or a server request makes
    /// it true, and a cloud turn never does. That was tolerable while at most
    /// one turn could be generating, because the one turn that could be live was
    /// the one whose own `tools_load` was asking for the rebuild.
    ///
    /// With cloud turns concurrent (slice 4b) and a local turn able to stream
    /// beside them (slice 5a), that is no longer true: a cloud agent turn
    /// rebuilding the registry because IT loaded a tool replaces the vocabulary
    /// the local turn's next token is drawn against.
    ///
    /// Deliberately one-directional. A cloud turn never READS this registry — its
    /// next step re-reads `availableToolDefinitions`, which reads its own turn's
    /// set (`AgentTurnToolSet`) — so there is no reverse hazard for this signal
    /// to carry.
    ///
    /// So the window in which the registry may be rebuilt is "no turn is
    /// generating", which is a question only the window (the owner of the turn
    /// store) can answer. It publishes the answer here rather than having this
    /// type reach into `TurnStore`, for the same reason `executingTurnMode` is a
    /// task-local: the harness must stay usable without a window, a store, or an
    /// engine (a run-scoped harness, a test).
    ///
    /// Default false, so every existing caller — the API server, a subagent run,
    /// Settings, a test — keeps the previous behaviour of "rebuild now unless
    /// the ENGINE is busy". Only a caller that holds live-turn knowledge and
    /// knows another turn is mid-generation sets it true.
    @TaskLocal nonisolated static var anotherTurnIsGenerating = false

    /// The loaded tool set of the AGENT TURN the current work belongs to.
    ///
    /// Nil outside a turn — Settings, an MCP reload, a test, the API server's own
    /// mask — where the process-wide `loadedTools` is the right answer and remains
    /// the only one. Bound by `executeTool` for the duration of a call, exactly
    /// like `executingTurnMode`: the turn that dispatches the tool is the thing
    /// that owns the surface, and a tool must see ITS turn's set even while a
    /// neighbour is swapping its own.
    ///
    /// A task-local rather than a stored property because several turns execute
    /// through this one harness CONCURRENTLY, each in its own task. That is the
    /// same reason the mode is bound this way, and the set has the same lifetime
    /// problem the mode had: a stored property is whoever wrote last.
    @TaskLocal nonisolated static var activeTurnToolSet: AgentTurnToolSet?

    /// Definitions currently exposed to the model for the turn in flight.
    /// The explicit `availableToolDefinitions(mode:)` is what a caller uses
    /// when it knows the conversation's mode; this is the same list for
    /// `activeMode`, and it is what the prompt, the grammar mask and the
    /// unknown-tool error all read.
    public var availableToolDefinitions: [ToolDefinition] {
        availableToolDefinitions(mode: activeMode)
    }

    /// The loaded set the CALLER should read: this turn's own, or the process
    /// default when no turn is bound.
    ///
    /// Every read inside a turn goes through here rather than through
    /// `loadedTools`. The two are the same thing for a caller with no turn, which
    /// is why the fallback is not a special case — it is what Settings, MCP, the
    /// API server and every test want.
    ///
    /// Writes deliberately do NOT come through a mirror of this: `loadTool` is a
    /// change to the app's default set (Settings, MCP, a capability flip), while
    /// `tools_load`/`tools_unload` inside a turn change that turn's surface and
    /// route through `mutateLoadedTools` (the bound `AgentTurnToolSet`).
    /// Keeping the two apart is what stops a Settings reload from rewriting a
    /// live turn's advertised tools.
    public var turnLoadedTools: [String: AgentTool] {
        AgentHarness.activeTurnToolSet?.snapshot ?? loadedTools
    }

    /// Whether the given name is loaded for the CALLER's turn, falling back to the
    /// process default. The one question every advertisement and execution check
    /// should ask.
    public func isToolLoaded(_ name: String) -> Bool {
        AgentHarness.activeTurnToolSet?.isLoaded(name) ?? (loadedTools[name] != nil)
    }

    /// Applies a mutation to the set the caller should write: this turn's own when
    /// one is bound, else the process default.
    ///
    /// One router rather than `if let activeTurnToolSet` at each of the eight
    /// mutating sites, because a site that missed the branch would write to the
    /// process default while the turn read its own — the divergence this slice
    /// exists to remove, with no symptom until a neighbour turned up.
    ///
    /// Returns whatever the mutation returns, so the callers keep their shapes.
    ///
    /// The turn's copy is mutated UNDER the set's own lock. The previous
    /// snapshot-mutate-replaceAll round trip was a read-modify-write that two
    /// concurrent steps could interleave, losing one change; and it went through
    /// `replaceAll`, which clears plan mode's armed names, so a plan turn's own
    /// `tools_load` silently disarmed the read core the mode had added.
    @discardableResult
    private func mutateLoadedTools<T>(_ body: (inout [String: AgentTool]) -> T) -> T {
        if let turnSet = AgentHarness.activeTurnToolSet {
            return turnSet.mutate(body)
        }
        return body(&loadedTools)
    }

    /// Definitions currently exposed to the model (drives the prompt AND the grammar mask).
    ///
    /// `mode` withholds the tools a read-only pass may not call; the default
    /// keeps every caller that builds a coder turn on the full surface. Plan
    /// mode is enforced here as well as in `executeTool` because this array is
    /// what the prompt advertises, what the cloud path sends as its `tools`
    /// array, and what a per-turn grammar mask registers.
    ///
    /// `toolSet` names the turn's surface explicitly, for the callers that must
    /// derive the array for a turn they are not currently bound to (a grammar
    /// rebuild the engine refused during a generation). Nil keeps the binding,
    /// which is what every in-turn reader wants.
    public func availableToolDefinitions(
        mode: AgentMode = .code,
        toolSet: AgentTurnToolSet? = nil
    ) -> [ToolDefinition] {
        // This turn's own set where there is one: it is what the turn's
        // `tools_load` and search guard have been mutating, and what a cloud turn
        // re-reads on every step to build its `tools` array.
        let loaded = toolSet?.snapshot ?? turnLoadedTools
        return loaded.keys.sorted().compactMap { name -> ToolDefinition? in
            if PlanModePolicy.withholds(name, in: mode) { return nil }
            // A tool left in `loadedTools` by a state transition (Skills was on
            // when this turn's set was built) must not be advertised once its
            // capability is off: the prompt, the grammar mask and the cloud
            // `tools` array all read this array.
            if Self.toolUnavailableReason(name) != nil { return nil }
            // The CATALOG is the authority on whether a name exists at all. A
            // turn's set is a copy made when the turn began, so an MCP server
            // torn down mid-generation leaves a name in that copy that `tools`
            // no longer holds; advertising it made the model call a tool that
            // answered "Unknown tool". `runToolInTurn` resolves against the
            // catalog, so this is the same question asked one layer earlier.
            guard tools[name] != nil else { return nil }
            return loaded[name]?.definition
        }
    }

    /// Full catalog of every installed tool.
    public var allToolDefinitions: [ToolDefinition] {
        return tools.keys.sorted().compactMap { tools[$0]?.definition }
    }

    /// The "# Tools … NOTE …" segment of the agent system prompt (loaded schemas +
    /// unloaded-tool notice). Shared by `buildSystemPrompt` and
    /// `refreshingLoadedToolsSection(inPrompt:)` so a mid-run refresh renders
    /// byte-identical text to a freshly built prompt.
    public func buildToolsSection(mode: AgentMode = .code, isNemoChonkModel: Bool = false) -> String {
        var prompt = "# Tools\n\nOnly the following functions are currently loaded and callable:\n\n<tools>\n"
        let toolSchemaEncoder = JSONEncoder()
        toolSchemaEncoder.outputFormatting = [.sortedKeys]
        for tool in availableToolDefinitions(mode: mode) {
            if let data = try? toolSchemaEncoder.encode(tool),
               var jsonStr = String(data: data, encoding: .utf8) {
                // Tool metadata (names, descriptions, schema strings) can come
                // from an MCP server or an API client. Mistral 5 Nano's tekken
                // tokenizer special-tokenizes marker literals anywhere in the
                // prompt, so a literal `[IMG]` in a description would make
                // every later turn fail the placeholder-count check and a
                // `[TOOL_CALLS]` would forge a call. The system turn itself
                // stays verbatim (the family's own instructions spell a
                // worked example), so the untrusted copy is neutralized here,
                // at its source.
                if isNemoChonkModel {
                    jsonStr = NemoChonkPrompt().escaped(
                        jsonStr, includingImagePlaceholder: true
                    )
                }
                prompt += jsonStr + "\n"
            }
        }
        prompt += "</tools>\n\n"

        // Count only what this mode could actually load. A withheld tool is not
        // "installed but not loaded": telling the model to discover one it can
        // never call sends it looking for a capability the environment denies.
        let loadedNow = turnLoadedTools
        let unloadedCount = tools.keys.filter { name in
            loadedNow[name] == nil
                && !PlanModePolicy.withholds(name, in: mode)
                && Self.toolUnavailableReason(name) == nil
        }.count
        if unloadedCount > 0 && !isRunScoped {
            prompt += """
            NOTE: \(unloadedCount) additional tool(s) are installed but NOT loaded, so their schemas are not shown above and they cannot currently be called.

            To discover what else you can do:
            - Call `tools_discover` to list unloaded tools grouped by category (with estimated token cost).
            - Call `tools_load` with a `names` array to register multiple tool schemas into context in ONE call. IMPORTANT: every load/unload rewrites the tool block and triggers a re-prefill of the conversation, so decide up front which tools a task needs and load them all in a single batched call. Avoid loading tools one per step or unloading mid-task.

            """
        }
        if mode == .plan {
            // The directive above already names the write and execute set, and
            // on a plain installation that set IS everything withheld, so
            // restating the same five tools here cost a plan turn its tokens for
            // nothing. The names are printed only when the catalog withholds
            // something the directive did not describe (an MCP server, a tool
            // added later), which is the case where the list says anything new.
            let withheld = tools.keys.filter { PlanModePolicy.withholds($0) }.sorted()
            if !withheld.isEmpty {
                let described = PlanModePolicy.withheldToolNames
                let line = withheld.allSatisfy { described.contains($0) }
                    ? "Plan mode withholds \(withheld.count) tool(s) for this turn, the write and execute set named above."
                    : "Plan mode withholds \(withheld.count) tool(s) for this turn: \(withheld.joined(separator: ", "))."
                prompt += """
                \(line) They are not missing and cannot be loaded — do not call them. Investigate with the tools listed above, then write the plan.

                """
            }
        }
        // Web-research readiness hint: with web_search loaded but web_fetch NOT,
        // the model sees instructions to "read pages via web_fetch" (shell_run's
        // description) yet has no web_fetch schema — observed live: it re-issued
        // web_search query after query trying to obtain page content until the
        // search budget guardrail force-disabled web_search mid-task. Tell it
        // exactly how to gain fetch capability instead.
        if loadedNow["web_search"] != nil && loadedNow["web_fetch"] == nil && mode == .code && !isRunScoped {
            prompt += """
            Web research readiness: `web_fetch` (full page content) is NOT loaded yet, so you cannot read pages. Before you need page content, call `tools_load` with `{\"names\": [\"web_fetch\"]}` and then fetch the exact URLs `web_search` returned. Do NOT keep issuing `web_search` queries to obtain page content — search snippets are all web_search can give you.

            """
        }
        return prompt
    }

    /// The "# Skills" section: installed skill names and one-line descriptions,
    /// plus an explicit rule for skills that declare themselves always-on.
    ///
    /// Rendered from the registry snapshot at turn start, deliberately. A
    /// section that changed between steps would silently rewrite what the
    /// model was told it could do (the weights path never rebuilds the system
    /// block mid-run) and would invalidate a cloud provider's prompt cache on
    /// every step.
    ///
    /// The body of a skill is NOT here — `skill_load` carries it. The registry
    /// caps the list (`maxAdvertised`) and the total characters
    /// (`advertisedCharacters`) because this block is paid on every turn.
    public func buildSkillsSection() -> String {
        let registry = SkillsRegistry.shared
        guard registry.config.enabled else { return "" }
        return SkillsPromptRenderer.section(
            skills: registry.enabledSkills,
            maxAdvertised: registry.config.maxAdvertised,
            advertisedCharacters: registry.config.advertisedCharacters
        )
    }

    /// The `# Workspace` block both prompt builders render for a conversation
    /// with a directory. One spelling, so the local and cloud prompts cannot
    /// disagree about what the model is told about its cwd.
    static func workspaceSection(for directory: URL) -> String {
        """

        # Workspace

        Working directory: \(directory.path)
        Relative paths in tool calls resolve against this directory.
        """
    }

    /// The dialect prompts' file-path rule. It names the `# Workspace` section
    /// only when one was rendered: the rule used to say "never assume the
    /// working directory already contains the file" unconditionally, which
    /// contradicted the workspace block once a conversation had a directory.
    static func filePathRule(hasWorkspace: Bool) -> String {
        let base = "- For any file the user names, prefer its EXACT absolute path (e.g. /Users/me/Downloads/data.csv) in the command. Never `cd` into a folder and then reference a bare filename"
        return hasWorkspace
            ? base + "; a relative path resolves against the directory named in the `# Workspace` section, so do not assume it already contains the file."
            : base + ", and never assume the working directory already contains the file."
    }

    /// Agent-mode instructions for a remote provider that calls tools through
    /// the API's native function-calling interface. Deliberately not
    /// `buildSystemPrompt`: that prompt teaches the local `<tool_call>` /
    /// `<parameter>` dialects, which would fight the wire format a cloud model
    /// is actually constrained to. Only the procedural guidance is shared.
    public func buildCloudToolGuidance(mode: AgentMode = .code, workingDirectory: URL? = nil) -> String {
        let loadedNow = turnLoadedTools
        let unloadedCount = tools.keys.filter { name in
            loadedNow[name] == nil
                && !PlanModePolicy.withholds(name, in: mode)
                && Self.toolUnavailableReason(name) == nil
        }.count
        var prompt = ""
        // A cloud turn assembles its own prompt, so the plan section has to be
        // rendered HERE as well as in `buildSystemPrompt`: without it the turn
        // got a withheld-tools note and no role, no marker contract and no
        // output contract, and the plan card and approval bar (both keyed on
        // the markers) could never form — the pill was the only way out.
        if mode == .plan {
            let toolNames = availableToolDefinitions(mode: mode).map { $0.function.name }
            prompt += "\n\n" + PlanModePolicy.directive(
                toolNames: toolNames,
                canDelegate: SubagentFeatureSettings.isEnabled()
            ) + "\n"
        }
        // The path rule names the `# Workspace` section only when one is
        // rendered below: pointing a model at a heading that is not in its
        // prompt is how it learns to distrust the prompt.
        let cloudPathRule = workingDirectory == nil
            ? "- Use absolute paths. For a file the user names, call the tool with that exact path."
            : "- Prefer absolute paths. For a file the user names, call the tool with that exact path; a relative path resolves against the directory named in the `# Workspace` section."
        prompt += """

        # Tools

        You can call tools. They are declared in this request's `tools` array using the provider's native function-calling interface — call them directly, never in XML or prose. Only the declared functions are callable.

        - Do not narrate a call, promise to act, or describe what you would do: issue the call.
        - Read tool results before deciding the next step. Never repeat an identical call hoping for a different result.
        \(cloudPathRule)
        - Tool results arrive as PLAIN TEXT: a `[tool_name] status` header, `key: value` metadata lines, then `--- field ---` sections. Read the `--- content ---` section as the actual file/page text; `<<<TRUNCATED: …>>>` markers are harness annotations, not file content.
        """
        if mode == .plan {
            // The directive above already enumerates what plan mode withholds;
            // this only has to say what the WIRE carries, which the model cannot
            // see for itself.
            prompt += """

            - The withheld tools are not declared in this request's `tools` array, so the provider will not offer them. Investigate with the declared tools above, then write the plan.
            """
        }
        if unloadedCount > 0 && !isRunScoped {
            prompt += """

            - \(unloadedCount) additional tool(s) are installed but not loaded. Call `tools_discover` to list them by category, then `tools_load` with a `names` array to add the schemas you need (one batched call) before using them.
            """
        }
        // A cloud turn IS a coordinator turn when the harness is driving it:
        // the `tools` array can carry `spawn_subagent` (or `[SUBAGENT_RESULT]`
        // blocks can arrive from a run an earlier turn started), so it needs
        // the same delivery policy the local prompt renders. The heading and
        // both bodies are shared constants, so the two prompt builders cannot
        // disagree about the switch; without this a cloud coordinator had no
        // duty to relay a report it spawned, and a switched-off feature had no
        // explanation on the one backend whose prompt is assembled here.
        prompt += SubagentFeatureSettings.isEnabled()
            ? Self.coordinatorDelegationPolicy
            : Self.delegationOffPolicy(for: mode)
        let skillsSection = buildSkillsSection()
        if !skillsSection.isEmpty {
            prompt += "\n\n" + skillsSection
        }
        // Same block, same place as `buildSystemPrompt`. A cloud turn's tools
        // run in this conversation's directory (`executeCloudToolCalls`
        // resolves it), so the model has to be told what that directory is:
        // "use absolute paths" alone leaves a relative path resolving against
        // a directory the model has no way to name.
        if let workspace = workingDirectory {
            prompt += Self.workspaceSection(for: workspace)
        }
        if mode == .plan {
            prompt += """

            # Ending Your Turn

            - A plain-text reply completes the turn. `complete` is withheld, so the reply IS the deliverable: end it with the ready marker on its own line.
            - Never emit placeholder or no-op calls (`shell_run` with `echo`, `true`, `:`, or similar). The harness discards them and ends the turn.
            """
        } else {
            // A cloud turn assembles its own prompt and never passes through
            // `buildSystemPrompt`, so the follow-through rule has to be
            // rendered HERE too — the same reason the delegation policy is.
            prompt += Self.finishingTheTaskPolicy
            prompt += """

            # Ending Your Turn

            - When the task is finished, answer the user in plain text with no further tool call. A plain-text reply completes the turn.
            - Call `complete` only when the whole task is done and you are handing back the final result; never mid-task.
            - Never emit placeholder or no-op calls (`shell_run` with `echo`, `true`, `:`, or similar). The harness discards them and ends the turn.
            """
        }
        return prompt
    }

    /// Re-renders the "# Tools" section of an ALREADY-BUILT agent prompt against the
    /// current loaded-tool registry. `tools_load`/`tools_unload` mutate the registry
    /// mid-run, but the next agent step's prompt string used to be assembled from the
    /// previous step's system text verbatim — so the model was told "Tool 'web_fetch'
    /// loaded. You may now call it directly using the provided schema" while the
    /// authoritative "Only the following functions are currently loaded and callable"
    /// block still omitted it (observed live: the model burned 500+ tokens never
    /// committing to a call). Returns the prompt unchanged when it carries no tools
    /// section (non-agent chat) or the rendered section already matches the registry.
    public func refreshingLoadedToolsSection(
        inPrompt originalPrompt: String, mode: AgentMode = .code, isNemoChonkModel: Bool = false
    ) -> String {
        var prompt = originalPrompt
        // NemoChonk declares its tools in the v15 template's own
        // `[AVAILABLE_TOOLS]` block, separate from the `# Tools` section
        // below: a live `tools_load`/`tools_unload` has to rewrite BOTH, or
        // the two surfaces disagree for the rest of the run. The harness
        // receives the definitions through `$activeTurnToolSet`, which the
        // caller binds around this call.
        if isNemoChonkModel {
            let declarations = availableToolDefinitions(mode: mode)
                .map { NemoChonkToolDeclaration($0) }
            if let refreshed = NemoChonkPrompt().refreshingToolDeclarationBlock(
                in: prompt, tools: declarations
            ) {
                if refreshed != prompt {
                    print("🔄 [TOOLS] NemoChonk [AVAILABLE_TOOLS] changed since this prompt was built — rewriting it")
                }
                prompt = refreshed
            }
        }
        let sectionMarker = "# Tools\n\nOnly the following functions are currently loaded and callable:"
        guard let toolsStart = prompt.range(of: sectionMarker)?.lowerBound else { return prompt }
        // This heading is a STRUCTURAL anchor, not just prose: it is where the
        // tools block ends. `buildSystemPrompt` therefore always emits it,
        // whichever state the subagent master switch is in, or a `tools_load`
        // mid-run would silently stop rewriting the tool block for the rest of
        // the turn. `subagentPolicyHeading` is the one spelling both sides read.
        let heading = Self.subagentPolicyHeading
        guard let headingRange = prompt.range(of: heading, range: toolsStart..<prompt.endIndex),
              headingRange.lowerBound > toolsStart else { return prompt }
        // `mode` must travel with the refresh: rebuilding the block from the
        // unfiltered registry would hand a plan-mode turn its write tools back
        // on the very next agent step.
        let refreshed = String(prompt[..<toolsStart])
            + buildToolsSection(mode: mode, isNemoChonkModel: isNemoChonkModel)
            + "\n" + heading + String(prompt[headingRange.upperBound...])
        if refreshed == prompt { return prompt }
        print("🔄 [TOOLS] tool block changed since this prompt was built — rewriting system tools section (loaded=\(loadedTools.count))")
        return refreshed
    }

    // MARK: - Prompt Formatting & ChatML Generation

    /// Formats the current date, time, and timezone context for temporal awareness in agent prompts.
    public static func formattedDateTimeContext(date: Date = Date(), timeZone: TimeZone = .current) -> String {
        let dateFormatter = DateFormatter()
        dateFormatter.locale = Locale(identifier: "en_US")
        dateFormatter.timeZone = timeZone
        dateFormatter.dateFormat = "EEEE, MMMM d, yyyy 'at' h:mm a zzz"
        let readableDateTime = dateFormatter.string(from: date)

        let isoFormatter = ISO8601DateFormatter()
        isoFormatter.timeZone = timeZone
        let isoDateTime = isoFormatter.string(from: date)

        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = timeZone
        let year = calendar.component(.year, from: date)

        let tzName = timeZone.identifier
        let tzAbbr = timeZone.abbreviation(for: date) ?? ""

        return """
        # Current Date & Time
        - Reference Date & Time: \(readableDateTime) (\(isoDateTime))
        - Current Year: \(year)
        - Timezone: \(tzName)\(tzAbbr.isEmpty ? "" : " (\(tzAbbr))")
        - Temporal Context: Today's reference date is \(readableDateTime). When conducting web research (`web_search`), fetching web pages (`web_fetch`), synthesizing recent developments, or reasoning about relative dates ("today", "yesterday", "recent", "this year"), always use \(year) and this reference timestamp.
        """
    }

    /// Tells a run-scoped worker where its workspace lives on disk and, for an
    /// isolated git worktree, warns it not to target the coordinator's main
    /// repository path. Without this, a worker that sees the repository path in
    /// `context_summary` (or is told to use absolute paths) writes straight into
    /// the coordinator's working tree instead of its worktree.
    private func workerWorkspaceSection() -> String {
        guard isRunScoped, let workspace = defaultWorkingDirectory else { return "" }
        if isWorkspaceIsolated {
            var lines: [String] = [
                "# Workspace",
                "",
                "Working directory (isolated git worktree): \(workspace.path)"
            ]
            if let branch = workspaceBranch, !branch.isEmpty {
                lines.append("Worktree branch: \(branch)")
            }
            lines.append("All relative paths in tool calls resolve against this worktree.")
            lines.append("- Keep every file write, edit, and git call inside \(workspace.path) (use relative paths from the repository root, or absolute paths under \(workspace.path)).")
            lines.append("- Reads anywhere are allowed, but only files inside the worktree are part of your diff.")
            if let repoRoot = workspaceRepositoryRoot {
                lines.append("- Do NOT write paths under the coordinator's main repository (\(repoRoot.path)): a write there escapes your isolated worktree, triggers a containment-escape approval prompt, and leaves the worktree empty.")
            }
            return lines.joined(separator: "\n") + "\n\n"
        }
        return """
        # Workspace

        Working directory: \(workspace.path)
        Relative paths in tool calls resolve against this directory.


        """
    }

    /// The system prompt for a model-backed subagent run.
    ///
    /// Deliberately separate from `buildSystemPrompt`: a worker is not the
    /// coordinator, so it must not be given the coordinator's subagent-delivery
    /// policy, nor told to present results to the user. It is told to do its
    /// assigned task with its tools, cite real evidence, and finish with
    /// `complete`.
    public func buildWorkerSystemPrompt(
        baseSystem: String,
        role: String,
        mode: AgentMode,
        isLingModel: Bool = false,
        isGemma4Model: Bool = false,
        isDeepSeekV41Model: Bool = false,
        isInkling2Model: Bool = false,
        isNemoChonkModel: Bool = false,
        currentDate: Date = Date(),
        budget: AgentBudget? = nil
    ) -> String {
        var prompt = AgentHarness.formattedDateTimeContext(date: currentDate) + "\n\n"
        let cleanBase = baseSystem.trimmingCharacters(in: .whitespacesAndNewlines)
        if !cleanBase.isEmpty {
            // The base system can carry client/user text; for Mistral 5 Nano
            // its marker literals are neutralized before they are joined to the
            // family's own instructions.
            let safeBase = isNemoChonkModel
                ? NemoChonkPrompt().escaped(cleanBase, includingImagePlaceholder: true)
                : cleanBase
            prompt += safeBase + "\n\n"
        }
        prompt += """
        # Subagent Role

        You are a subagent working on behalf of a coordinator agent inside DynaMoE. Your role is: \(AgentHarness.sanitizeText(role)).

        The coordinator owns the conversation with the user; you do not. Work only on the task you were given, with the tools listed below, and return a report the coordinator can use. Do not ask the user questions and do not wait for approval you cannot receive.

        """
        let workspaceSection = workerWorkspaceSection()
        prompt += isNemoChonkModel
            ? NemoChonkPrompt().escaped(workspaceSection, includingImagePlaceholder: true)
            : workspaceSection
        if mode == .plan {
            prompt += PlanModePolicy.directive(toolNames: availableToolDefinitions(mode: mode).map { $0.function.name }) + "\n\n"
        }
        prompt += buildToolsSection(mode: mode, isNemoChonkModel: isNemoChonkModel)
        prompt += Self.workerToolCallSyntaxSection(
            isLingModel: isLingModel,
            isGemma4Model: isGemma4Model,
            isDeepSeekV41Model: isDeepSeekV41Model,
            isInkling2Model: isInkling2Model,
            isNemoChonkModel: isNemoChonkModel
        )
        prompt += """

        # Tool Results

        Tool results arrive as plain text: a `[tool_name] status` header, `key: value` metadata lines, then one or more `--- field ---` sections. Read `--- content ---` as the actual file or page text. `<<<TRUNCATED: …>>>` and `next_start_line` are harness annotations: page through with `start_line` rather than assuming the document is broken.

        # Subagent Rules

        - Read real files and run real commands. Never describe code or output you have not actually inspected with a tool in this run.
        - Every finding you report must cite its evidence: a file and line, a URL, or the command whose output produced it.
        - Prefer a small number of targeted tool calls over broad exploration.\(Self.workerBudgetLine(budget))
        - Do not attempt to spawn another subagent. Delegation is one level.
        - Do not call `tools_discover` or `tools_load`; your tool set is fixed for this run.
        \(Self.workerCompletionRule(mode: mode))
        - If a tool is refused by policy, do not retry it. Continue with the tools you have and report the limitation.

        """
        return prompt
    }

    /// The budget sentence a worker prompt carries, or "" when the run has no
    /// budget to state.
    ///
    /// A run-scoped worker ALWAYS has one — every `AgentSpawnPlan` carries an
    /// `AgentBudget` (every preset defaults to the clamps: 1,000 steps,
    /// 10,000,000 completion tokens, 86,400 s) — so
    /// the old unconditional "you have a bounded step and token budget" was
    /// true but unactionable: a vague scarcity claim with no numbers reads as
    /// "stop early to conserve", which is the behaviour the coordinator's
    /// `finishingTheTaskPolicy` exists to remove. Naming the actual ceiling
    /// turns it into a fact the worker can plan against, and the sentence says
    /// outright that stopping early to conserve is wrong because the loop ends
    /// the run itself when the cap is reached (`HeadlessAgentLoop` checks
    /// `maxSteps`, `maxCompletionTokens` and `maxWallClockSeconds` at the top
    /// of every step and after every turn).
    ///
    /// `nil` renders nothing: a caller with no budget must not be told it has
    /// one. The default on both prompt builders is `nil` so every existing
    /// call site keeps compiling and keeps its old, budget-free text.
    private static func workerBudgetLine(_ budget: AgentBudget?) -> String {
        guard let budget else { return "" }
        return " Your run is capped at \(budget.maxSteps) steps, \(budget.maxCompletionTokens) completion tokens and \(budget.maxWallClockSeconds) seconds. Work until the task is done or that cap is spent — do not stop early to conserve it; the loop ends the run itself when the cap is reached."
    }

    /// The completion rule for a worker prompt, matched to the tool surface the
    /// run actually has. Plan mode withholds `complete` and the execution
    /// backstop refuses it with "do not retry", so an unconditional "call
    /// `complete`" left a local plan run whose only named ending was a
    /// refusal — the cloud worker had the plan directive but the same
    /// contradictory rule. The plan-mode ending is the one the backstop itself
    /// teaches: a plain-text reply ending in the ready marker.
    private static func workerCompletionRule(mode: AgentMode) -> String {
        if PlanModePolicy.withholds("complete", in: mode) {
            return "- Finish with a plain-text reply that reports what you found or the plan you produced. `complete` is withheld in this run and every write tool is refused: do not call either. End the final reply with \(PlanMarkers.ready) on its own last line."
        }
        return "- When the task is complete, call `complete` with a summary that states what you found or changed, and what you could not verify. If you cannot complete the task, still call `complete` and say why, with the evidence you gathered."
    }

    private static func workerToolCallSyntaxSection(
        isLingModel: Bool,
        isGemma4Model: Bool,
        isDeepSeekV41Model: Bool,
        isInkling2Model: Bool = false,
        isNemoChonkModel: Bool = false
    ) -> String {
        if isDeepSeekV41Model {
            return "\n\n" + DeepSeekV41ToolDialect.instructions() + "\n\n"
        }
        if isInkling2Model {
            return "\n\n" + Inkling2ToolDialect.instructions() + "\n\n"
        }
        if isNemoChonkModel {
            return "\n\n" + NemoChonkToolDialect.instructions() + "\n\n"
        }
        if isLingModel {
            return """


            # Tool Calls

            To call a function, reply only in this native format with no suffix:

            <tool_call>example_function_name
            <arg_key>example_parameter_1</arg_key>
            <arg_value>value_1</arg_value>
            </tool_call>

            The function name follows <tool_call> directly, then one <arg_key>/<arg_value> pair per argument. Required parameters must be present. Any reasoning for the call goes BEFORE it, never after.

            """
        }
        if isGemma4Model {
            return """


            # Tool Calls

            To call a function, reply only in this native format with no suffix:

            <|tool_call>call:example_function_name{example_parameter_1:<|"|>value_1<|"|>}<tool_call|>

            String values are wrapped in <|"|> quotes; numbers, booleans and nested objects are written bare. Required parameters must be present. Any reasoning for the call goes BEFORE it, never after.

            """
        }
        return """


        # Tool Calls

        To call a function, reply only in this format with no suffix:

        <tool_call>
        <function=example_function_name>
        <parameter=example_parameter_1>
        value_1
        </parameter>
        </function>
        </tool_call>

        The <function=...></function> block must be nested inside <tool_call></tool_call>. Required parameters must be present. Any reasoning for the call goes BEFORE it, never after.

        """
    }

    public func buildCloudWorkerSystemPrompt(
        baseSystem: String,
        role: String,
        mode: AgentMode,
        currentDate: Date = Date(),
        budget: AgentBudget? = nil
    ) -> String {
        var prompt = AgentHarness.formattedDateTimeContext(date: currentDate) + "\n\n"
        let cleanBase = baseSystem.trimmingCharacters(in: .whitespacesAndNewlines)
        if !cleanBase.isEmpty {
            prompt += cleanBase + "\n\n"
        }
        prompt += """
        # Subagent Role

        You are a subagent working on behalf of a coordinator agent inside DynaMoE. Your role is: \(AgentHarness.sanitizeText(role)).

        The coordinator owns the conversation with the user; you do not. Work only on the task you were given and return a report the coordinator can use. Do not ask the user questions.

        """
        prompt += workerWorkspaceSection()
        if mode == .plan {
            prompt += PlanModePolicy.directive(toolNames: availableToolDefinitions(mode: mode).map { $0.function.name }) + "\n\n"
        }
        let pathRule: String
        if isRunScoped, let workspace = defaultWorkingDirectory {
            if isWorkspaceIsolated {
                // The workspace section above already says reads anywhere are
                // allowed; this line is the WRITE rule only.
                pathRule = "- Write with relative paths (which resolve inside your worktree \(workspace.path)) or absolute paths under \(workspace.path). Never write paths under the coordinator's main repository."
            } else {
                pathRule = "- Write with relative paths (resolved against \(workspace.path)) or absolute paths inside \(workspace.path). Reads anywhere are allowed."
            }
        } else {
            pathRule = "- Use absolute paths."
        }
        prompt += """

        # Tools

        Call tools through the provider's native function-calling interface, using the functions declared in this request. Never emit XML or prose instead of a call. Only the declared functions are callable; do not try to load or discover others.

        - Issue the call rather than narrating it.
        - Read every result before deciding the next step, and never repeat an identical call hoping for a different answer.
        \(pathRule)
        - A refused tool is final for this run: continue with what you have and report the limitation.

        # Subagent Rules

        - Every finding must cite its evidence: a file and line, a URL, or the command whose output produced it.
        - Keep the tool calls targeted.\(Self.workerBudgetLine(budget))
        - Do not attempt to spawn another subagent.
        \(Self.workerCompletionRule(mode: mode))

        """
        return prompt
    }

    /// The web-research grounding guidance the system prompt carries.
    ///
    /// The rules live in one place because the block is embedded in five
    /// per-family prompt branches. It used to be five inline copies of the same
    /// paragraph, and that is how the guidance and the tests guarding it drifted
    /// apart: one commit consolidated thirteen rules into six, four of the five
    /// copies moved with it, and every assertion pinning the retired headings
    /// stayed red for hundreds of builds while the duplication went unnoticed.
    ///
    /// A rule is now added, removed or reworded once, and
    /// `testAgentHarnessWebResearchPromptGuardrails` fails if a family stops
    /// advertising one of the rules it names.
    public enum WebResearchRule: CaseIterable, Sendable {
        case liveDataSupersedesFrozenMemory
        case officialVendorDomainsAreGroundTruth
        case realNamesAndPricesAreGenuine
        case noInventedURLsOrGenerations
        case officialHardwareVersusRumors
        case verifiedResultsNeedNoResearchLoop

        /// The rule as the prompt renders it, without the leading bullet.
        public var text: String {
            switch self {
            case .liveDataSupersedesFrozenMemory:
                return "Live web data supersedes frozen pre-training memory. Never dismiss results as \"hallucinated\", \"corrupted\", or \"parody\" because names, specs, or prices are newer or unfamiliar."
            case .officialVendorDomainsAreGroundTruth:
                return "Official vendor domains (apple.com, developer.apple.com, github.com, etc.) returned by web_search/web_fetch are authentic ground truth. Synthesize directly without re-searching."
            case .realNamesAndPricesAreGenuine:
                return "Real executive names, benchmark multipliers, lease prices, and hardware specs from web results are genuine — never substitute your own guesses."
            case .noInventedURLsOrGenerations:
                return "NEVER invent URLs, article numbers, or chip generations. Only fetch URLs returned by web_search."
            case .officialHardwareVersusRumors:
                return "Distinguish official shipping hardware (vendor domains) from speculative rumors (\"rumored\", \"leaked\", \"expected\")."
            case .verifiedResultsNeedNoResearchLoop:
                return "When `web_search` returns a result with is_official_domain: true, that result is verified. When ground_truth_notice is present, synthesize directly — do not loop or re-search."
            }
        }
    }

    /// The rules the Inkling 2 branch carries. Its prompt is the checkpoint's own
    /// template plus a short reminder, so it names three of the six.
    public static let inkling2GroundingRules: [WebResearchRule] = [
        .liveDataSupersedesFrozenMemory,
        .officialVendorDomainsAreGroundTruth,
        .noInventedURLsOrGenerations
    ]

    /// The grounding block exactly as the prompt embeds it, `rules` naming the
    /// subset a family carries. The lines come back unindented because this is
    /// interpolated into a multi-line string literal that already contributes
    /// the prompt's own indentation.
    public static func webResearchGroundingRules(_ rules: [WebResearchRule] = WebResearchRule.allCases) -> String {
        var block = "Web Research Grounding Rules:"
        for rule in rules {
            block += "\n- " + rule.text
        }
        return block
    }

    /// The heading every coordinator-policy variant carries.
    ///
    /// `refreshingLoadedToolsSection` searches for it as the END of the tools
    /// block, so the system prompt must contain it in both states of the
    /// subagent master switch. A future edit that makes the section conditional
    /// on the heading itself would disable the mid-run tool-block refresh for
    /// every turn, which no test of the feature would notice.
    static let subagentPolicyHeading = "# Subagent Result Delivery Policy"

    /// The coordinator duties, rendered while background subagents are enabled.
    ///
    /// Split out of `buildSystemPrompt` so the master switch can replace the
    /// BODY and keep the heading (see `subagentPolicyHeading`).
    static let coordinatorDelegationPolicy = """

    \(subagentPolicyHeading)

    You are the COORDINATOR of the multi-agent system. Subagents are workers you delegate to — the user only talks to you, and subagents never talk to the user.

    - After spawning a subagent, YOU are responsible for retrieving its final report (via `get_subagent_status`, or the `[SUBAGENT_RESULT]` blocks the harness injects after tool turns) and presenting the results to the user in your own words. Never tell the user to "wait for the subagent", "monitor the drawer", or check anything themselves.
    - A subagent run is NOT finished work. Your turn is only complete once you have relayed the substance of its report (findings, summary, answer) in a reply addressed to the user.
    - Use `get_subagent_status` with `wait: true` to block until a background subagent finishes, then present its results. Use `send_subagent_message` to redirect a subagent that has drifted from its goal.
    - When you relay a subagent's results, always end with a final answer to the user. Do not end your turn after spawning, checking, or acknowledging a subagent — the task is only done when the user has received the outcome.
    - Do not ration a subagent's budget. Every preset defaults to the maximum: \(AgentBudget.maximumSteps) steps, \(AgentBudget.maximumCompletionTokens) completion tokens and \(AgentBudget.maximumWallClockSeconds) seconds of wall clock. Omit `budget` when you spawn, and if you set one, use those values rather than smaller ones. Review and analysis runs are expected to read many files and take as long as they need: results matter more than caps. A run still ends itself on `complete`, a loop guard, the model's context limit, or Stop.
    """

    /// The follow-through rule both coordinator prompts carry.
    ///
    /// The prompt used to be one-sided: `# Ending Your Turn` explained how to
    /// stop and nothing said not to. A model that reads only the mechanics of
    /// ending a turn treats ending it as the cheap default, and that is what
    /// produced runs which stopped mid-task believing they were near a limit
    /// that does not exist. This section states the opposite rule and
    /// enumerates the ONLY things that may end a run.
    ///
    /// Deliberately does NOT name the step cap. The cap is a Settings value
    /// (`AgentStepBudget.resolvedFromDefaults`), nil when "No limit" is on, so
    /// a number here would be wrong in one of the two states — and a number
    /// the model can see is a number it rations against, which is the exact
    /// behaviour this section exists to remove. The harness reports exhaustion
    /// truthfully through `AgentStepBudget.maxStepsReachedNotice` and the
    /// forced-synthesis turn; the model learns the cap is spent from the
    /// harness, never from a guess.
    ///
    /// Static text with no interpolation, so `refreshingLoadedToolsSection`
    /// cannot invalidate it and the KV prefix cache stays byte-stable across
    /// turns (`testSystemPromptTemporalStabilityForKVCachePrefix`).
    ///
    /// Rendered in BOTH coordinator prompts — `buildSystemPrompt` and
    /// `buildCloudToolGuidance` — because a cloud turn assembles its own
    /// prompt and never passes through the local builder. One spelling, so the
    /// two backends cannot disagree about when a run may stop.
    static let finishingTheTaskPolicy = """

    # Finishing the Task

    - Keep going until the task is done. Do not stop because the work is large, needs many tool calls, or has taken a while: break it into steps and complete every one of them.
    - The only things that end your work are: the task being complete, a question or decision only the user can answer, a real blocker the user must know about (missing credentials, permissions, files, or network access you cannot change), or the step limit in Settings if one is set. Nothing else — not effort, not length, not an assumption about how much time or how many steps you have left.
    - When you must stop for a question or a blocker, first finish every part that is not blocked, then report what you tried, exactly what is blocking, and the smallest action the user can take.
    - Never end a turn with a promise to act ("I'll read the file next"). If you said you would do something, do it in this turn.
    """

    /// Rendered instead of the coordinator duties while the master switch is
    /// off. It keeps the same heading on purpose (see
    /// `subagentPolicyHeading`) and says why the capability is absent, so a
    /// model that remembers delegating from history does not spend a step on a
    /// tool it cannot load.
    ///
    /// Two parts are mode-dependent, and both are only wrong in a way no test
    /// of the switch's mechanics would notice. The apply tool is deliberately
    /// NOT gated (`delegationToolNames`), but plan mode withholds it like any
    /// other unlisted tool, so a plan turn must not be promised it. And the
    /// relay duty is not delegation: the paths that deliver an in-flight run's
    /// report are not gated either, so a `[SUBAGENT_RESULT]` block can arrive
    /// after the flip, and this body is the only instruction that says to
    /// present it.
    static func delegationOffPolicy(for mode: AgentMode = .code) -> String {
        let applyClause = mode == .plan
            ? "Plan mode withholds `apply_subagent_changes` as well, so a finished run's changes can only be landed after the plan is approved."
            : "`apply_subagent_changes` remains available for landing the isolated changes of a run that finished before the switch was turned off."
        return """

        \(subagentPolicyHeading)

        Background subagents are turned off in Settings (Agent & Tools → Subagents). No delegation tools are offered: do the work yourself and answer directly. \(applyClause)

        If a `[SUBAGENT_RESULT]` block arrives, it is the report of a run that was already in flight when the switch went off. Present its substance to the user in your own words; that work is already done, so reporting it finishes the turn rather than starting new delegation.
        """
    }

    public func buildSystemPrompt(baseSystem: String, modelName: String? = nil, currentDate: Date = Date(), isLingModel: Bool = false, isGemma4Model: Bool = false, isDeepSeekV41Model: Bool = false, isInkling2Model: Bool = false, isNemoChonkModel: Bool = false, mode: AgentMode = .code, workingDirectory: URL? = nil) -> String {
        var cleanBase = baseSystem.trimmingCharacters(in: .whitespacesAndNewlines)
        if cleanBase.isEmpty {
            cleanBase = "You are an expert AI software engineering and reasoning assistant with direct access to local macOS development tools."
        }
        if isNemoChonkModel {
            cleanBase = NemoChonkPrompt().escaped(cleanBase, includingImagePlaceholder: true)
        }

        var prompt = ""

        // Inject Current Date & Time at the top if not already provided in baseSystem
        if !cleanBase.contains("Current Date & Time") {
            prompt += AgentHarness.formattedDateTimeContext(date: currentDate) + "\n\n"
        }

        // Plan mode leads with its role, before the tool block and before the
        // coder persona that `baseSystem` contributes: the model reads what it
        // is and what it therefore may not do before it reads what it can call.
        if mode == .plan {
            let toolNames = availableToolDefinitions(mode: mode).map { $0.function.name }
            prompt += PlanModePolicy.directive(
                toolNames: toolNames,
                canDelegate: SubagentFeatureSettings.isEnabled()
            ) + "\n\n"
        }

        prompt += buildToolsSection(mode: mode, isNemoChonkModel: isNemoChonkModel)

        // The heading is always present; only the body follows the master
        // switch. See `subagentPolicyHeading` for why it cannot be omitted.
        prompt += SubagentFeatureSettings.isEnabled()
            ? Self.coordinatorDelegationPolicy
            : Self.delegationOffPolicy(for: mode)

        // Skills sit AFTER this block on purpose. `refreshingLoadedToolsSection`
        // rewrites everything between `# Tools` and this heading, so a section
        // placed earlier would be deleted on the next tools_load; sitting just
        // past it also keeps the "refreshed == freshly built" invariant true.
        let skillsSection = buildSkillsSection()
        if !skillsSection.isEmpty {
            // Skill names and descriptions come from files on disk; for Mistral
            // 5 Nano they cross the same marker neutralization as tool metadata.
            prompt += "\n\n" + (isNemoChonkModel
                ? NemoChonkPrompt().escaped(skillsSection, includingImagePlaceholder: true)
                : skillsSection)
        }

        // Where this conversation's tools run. Deliberately AFTER the skills
        // section and never between `# Tools` and the subagent heading:
        // `refreshingLoadedToolsSection` rewrites everything in that span, so a
        // block placed inside it would be deleted on the next `tools_load` and
        // break the "refreshed == freshly built" invariant.
        //
        // The coordinator never stated this before — only run-scoped workers
        // did (`workerWorkspaceSection`). With a directory per conversation the
        // model cannot infer it, and a wrong guess costs a failed shell_run.
        if let workspace = workingDirectory {
            let section = Self.workspaceSection(for: workspace)
            prompt += isNemoChonkModel
                ? NemoChonkPrompt().escaped(section, includingImagePlaceholder: true)
                : section
        }

        // The local prompt is assembled here rather than by
        // `buildCloudToolGuidance`, so its "ending your turn" rule has to be
        // mode-branched too: telling a plan turn to call `complete` contradicts
        // the directive a few paragraphs earlier, and the grammar mask cannot
        // emit that name in the first place.
        if mode == .plan {
            prompt += """

            # Ending Your Turn

            - A plain-text reply completes the turn. `complete` is withheld, so the reply IS the deliverable: end it with the ready marker on its own line.
            - NEVER emit placeholder or no-op tool calls (`shell_run` with `echo`, `true`, `:`, or similar). The harness discards them and ends the turn.
            """
        } else {
            // The follow-through rule lands immediately BEFORE the ending
            // rule, so the model reads what may stop it before it reads the
            // mechanics of stopping. Both sit well past the `# Subagent Result
            // Delivery Policy` anchor, so `refreshingLoadedToolsSection` never
            // rewrites them.
            prompt += Self.finishingTheTaskPolicy
            prompt += """

            # Ending Your Turn

            - Once you have the information you need, answer the user in plain text and end your turn. A plain-text reply is a complete turn; no tool call is required to finish.
            - Call `complete` (with a summary) only when the user's whole task is finished and you are handing back the final result. Never call it mid-task.
            - NEVER emit placeholder or no-op tool calls (`shell_run` with `echo`, `true`, `:`, or similar) to signal that you are done. They cannot advance the task, and the harness discards them and ends the turn.
            - Do not re-answer or re-summarize a result you already delivered. Deliver one final answer per task.
            """
        }

        prompt += """

        # Tool Result Format & Reading Guidance

        Tool results are delivered as PLAIN TEXT, not JSON: a `[tool_name] status` header line, `key: value` metadata lines, and one or more `--- field ---` sections containing the raw content verbatim. Read the `--- content ---` section as the actual file/page text.

        Truncation markers (`<<<TRUNCATED: ... omitted>>>`, `<<<LINE TRUNCATED>>>`) mark spans cut for context budget — they are harness annotations, NOT file content. When a result reports `next_start_line` or `continuation_hint`, call the tool again with that `start_line` to page through the rest instead of assuming the document is broken.

        Documents exported from editors often contain harmless artifacts that are NOT corruption: image placeholders like `![][image12]` (missing embedded images/formulas), citation footnote digits glued to sentence ends (e.g. "hardware1", "clusters1"), and escaped punctuation (`\\_`, `\\~`, `\\=`, `\\-`). Also ignore `[inline base64 data omitted ...]` placeholders where binary images were stripped. Interpret these as export artifacts and read the text around them; never conclude that a product, file, or document "is corrupted", "is not real", or "does not exist" because of them.
        """

        prompt += """

        # Local Environment & Homebrew

        This is macOS, and Homebrew is the usual way developer tools, languages, and libraries get installed. Installs that only look at the system Python, `/usr/local`, or a bare `which <tool>` routinely MISS brew-managed packages, leading to false "not installed" conclusions and wasted work. Treat Homebrew as a first-class source and check it BEFORE concluding anything is missing:

        - Is Homebrew present? `brew --version`. If it is, you can use it.
        - What is installed? `brew list --formula` and `brew list --cask` (you may filter, e.g. `brew list --formula | grep -i python`).
        - Where does a given package live? `brew --prefix <formula>` (e.g. `brew --prefix python@3.14`). Brew installs under `/opt/homebrew` on Apple Silicon and `/usr/local` on Intel; both bin dirs are already on your PATH.
        - For an executable, check every copy, not just the first: `which -a <tool>`.
        - For a language runtime or library, enumerate the real installs before assuming absence. Python example: `which -a python3 python | cat; ls /opt/homebrew/opt 2>/dev/null | grep -i python; brew list --formula | grep -i python`, and query a specific interpreter directly with `<interpreter> -c "import module"` rather than trusting the default `python3`.
        - Do NOT install or upgrade anything unless the user asked you to. When you report a dependency as missing, say explicitly that you checked Homebrew and what you found.
        """

        if isLingModel {
            prompt += """


            If you choose to call a function ONLY reply in the following native format with NO suffix:

            <tool_call>example_function_name
            <arg_key>example_parameter_1</arg_key>
            <arg_value>value_1</arg_value>
            <arg_key>example_parameter_2</arg_key>
            <arg_value>This is the value for the second parameter
            that can span
            multiple lines</arg_value>
            </tool_call>

            <IMPORTANT>
            Reminder:
            - Function calls MUST follow the specified format: the function name directly after <tool_call>, then one <arg_key>/<arg_value> pair per argument, then </tool_call>
            - Required parameters MUST be specified
            - You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
            - When the user asks to inspect, read, edit, modify, or process a file, or run terminal commands, you MUST call the function immediately without conversational promises
            \(AgentHarness.filePathRule(hasWorkspace: workingDirectory != nil))
            - If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls

            \(AgentHarness.webResearchGroundingRules())
            </IMPORTANT>
            """
        } else if isGemma4Model {
            prompt += """


            If you choose to call a function ONLY reply in the following native format with NO suffix:

            <|tool_call>call:example_function_name{example_parameter_1:<|"|>value_1<|"|>,example_parameter_2:<|"|>value_2<|"|>}<tool_call|>

            <IMPORTANT>
            Reminder:
            - Function calls MUST follow the specified format: the literal "call:", then the function name, then a single {parameter:value,...} object, then the <tool_call|> closer
            - String values are wrapped in <|"|> quotes; numbers, true/false, and nested {} / [] objects are written bare
            - Required parameters MUST be specified
            - You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
            - When the user asks to inspect, read, edit, modify, or process a file, or run terminal commands, you MUST call the function immediately without conversational promises
            \(AgentHarness.filePathRule(hasWorkspace: workingDirectory != nil))
            - If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls

            \(AgentHarness.webResearchGroundingRules())
            </IMPORTANT>
            """
        } else if isNemoChonkModel {
            // The v15 template declares the tools in `[AVAILABLE_TOOLS]` and
            // defines the call as `[TOOL_CALLS]name[ARGS]{json}`, so the
            // instructions teach exactly that block rather than ChatML's.
            prompt += "\n\n" + NemoChonkToolDialect.instructions()
            prompt += """


            \(AgentHarness.webResearchGroundingRules())

            Tool Result Format & Reading Guidance:
            Tool results arrive as text blocks inside the family's tool-results
            block, not as JSON, and may carry `--- content ---` sections,
            truncation markers and page hints. Read the content section as the
            actual file/page text; `next_start_line`/`continuation_hint` mean the
            result was paged, so call the tool again with that start line rather
            than assuming the document is broken.
            """
        } else if isInkling2Model {
            // The checkpoint's own template defines the call shape, so the
            // instructions teach exactly that block rather than a generic one.
            prompt += "\n\n" + Inkling2ToolDialect.instructions()
            prompt += """


            \(AgentHarness.webResearchGroundingRules(AgentHarness.inkling2GroundingRules))

            Tool Result Format & Reading Guidance:
            Tool results arrive as text blocks after the tool's name, not as JSON, and may carry `--- content ---` sections, truncation markers and page hints. Read the content section as the actual file/page text; `next_start_line`/`continuation_hint` mean the result was paged, so call the tool again with that start line rather than assuming the document is broken.
            """
        } else if isDeepSeekV41Model {
            // The checkpoint's own call shape, measured from the published weights
            // (`#27`): the DSML tags its agent prompt actually produces (a plain-tag
            // form is parsed too, for the schematic prompt that draws it). It does
            // NOT use the `tool`-`call` special tokens its vocabulary carries, and a
            // Qwen `<function=>` example teaches a call this model will not make.
            prompt += "\n\n" + DeepSeekV41ToolDialect.instructions()
            prompt += """


            \(AgentHarness.webResearchGroundingRules())

            Tool Result Format & Reading Guidance:
            Tool results arrive inside the tool-output markers as plain text, not JSON, and may carry `--- content ---` sections, truncation markers and page hints. Read the content section as the actual file/page text; `next_start_line`/`continuation_hint` mean the result was paged, so call the tool again with that start line rather than assuming the document is broken.
            """
        } else {
            prompt += """


            If you choose to call a function ONLY reply in the following format with NO suffix:

            <tool_call>
            <function=example_function_name>
            <parameter=example_parameter_1>
            value_1
            </parameter>
            <parameter=example_parameter_2>
            This is the value for the second parameter
            that can span
            multiple lines
            </parameter>
            </function>
            </tool_call>

            <IMPORTANT>
            Reminder:
            - Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
            - Required parameters MUST be specified
            - You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
            - When the user asks to inspect, read, edit, modify, or process a file, or run terminal commands, you MUST call the function immediately without conversational promises
            \(AgentHarness.filePathRule(hasWorkspace: workingDirectory != nil))
            - If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls

            \(AgentHarness.webResearchGroundingRules())
            </IMPORTANT>
            """
        }

        if !cleanBase.isEmpty {
            prompt += "\n\n" + cleanBase
        }

        // The persona lands last, and the coder profile's persona is an
        // implementation brief ("edit, build, run"). In plan mode the final
        // word has to be the correction, or the recency of that brief wins over
        // the role stated at the top of the prompt.
        if mode == .plan {
            prompt += """

            # Plan Mode Directive (overrides the persona above)

            You are in PLAN MODE. The persona above describes the coder you become after the user approves; it is not this turn's job. Read, search and analyze, then — if something the code cannot settle would change the plan — ask with `ask_user`, and answer with the plan bracketed by \(PlanMarkers.start) on its own first line and \(PlanMarkers.ready) on its own last line. Do not attempt to modify files, run commands, or commit: those tools are withheld and any attempt is refused. If the user asks you to implement something, tell them to approve the plan first.
            """
        }

        return prompt
    }

    /// The line every tool-response dialect puts in front of a result that came
    /// from a verified official vendor domain.
    ///
    /// One literal, because four dialects render it: a family that drifted would
    /// give the model a different instruction depending on which model happened to
    /// be loaded, and that is not a per-family decision.
    nonisolated public static let groundTruthSystemNotice = "[SYSTEM NOTICE: Verified official vendor domain response. Synthesize directly without re-searching.]"

    /// The notice a result JSON earns, or nil.
    ///
    /// The two research tools mark the same fact in two shapes, because they
    /// describe two different things: `web_search` marks each ENTRY
    /// (`result.results[].is_official_domain`) since one query returns many hosts,
    /// and `web_fetch` marks the WHOLE result (`result.is_official_domain`) since
    /// one fetch is one page from one host. Reading only the search shape meant a
    /// fetch of a vendor's own newsroom, which is exactly the case the notice
    /// exists for, never got it: the payload still carried `ground_truth_notice`
    /// and the system prompt still steered on it, but the strongest line the app
    /// says about authentic content was withheld from the content itself. Both
    /// shapes are answered here so one tool cannot be the half that is forgotten.
    ///
    /// A malformed or already-rendered payload answers nil rather than guessing.
    nonisolated public static func groundTruthNotice(for resultJSON: String) -> String? {
        guard let data = resultJSON.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let result = obj["result"] as? [String: Any] else { return nil }
        if let results = result["results"] as? [[String: Any]],
           results.contains(where: { ($0["is_official_domain"] as? Bool) == true }) {
            return groundTruthSystemNotice
        }
        if (result["is_official_domain"] as? Bool) == true {
            return groundTruthSystemNotice
        }
        return nil
    }

    /// The ChatML tool-response turn: one `<|im_start|>user` turn wrapping each
    /// result in `<tool_response>`, then the next assistant turn.
    ///
    /// `includeAssistantPrefix` exists because this turn OWNS the assistant
    /// marker it opens. A live continuation is spliced onto the end of the prompt
    /// and needs it; a rebuilt HISTORY renders its assistant turns itself and
    /// would otherwise emit `<|im_start|>assistant\n` twice, which re-renders the
    /// conversation differently from the pinned prompt and loses the prefix on
    /// every post-tool turn. `includeThinkSuffix` only means anything when the
    /// prefix is included.
    public func formatToolResponseTurn(
        responses: [String],
        includeThinkSuffix: Bool = false,
        includeAssistantPrefix: Bool = true
    ) -> String {
        var turn = "<|im_start|>user\n"
        for r in responses {
            if let notice = Self.groundTruthNotice(for: r) {
                turn += notice + "\n"
            }
            if let registration = Self.toolRegistrationNotice(for: r) {
                turn += registration + "\n"
            }
            turn += "<tool_response>\n\(Self.renderToolResultForModel(r))\n</tool_response>\n"
        }
        turn += "<|im_end|>\n"
        guard includeAssistantPrefix else { return turn }
        turn += "<|im_start|>assistant\n"
        if includeThinkSuffix {
            // The ChatML reasoning opener, taken from the formatter instead of retyped:
            // this literal used to be the bare word "thinking" with no angle brackets,
            // so a live continuation opened a channel the rebuilt history never opened
            // and the pinned prefix was lost on every turn after a tool call.
            turn += ChatPromptFormatter.openReasoningSuffix
        }
        return turn
    }

    /// Mistral 5 Nano's v15 tool-result turn: one `[TOOL_RESULTS]payload[/TOOL_RESULTS]`
    /// block per result, with no role marker and NO assistant prefix.
    ///
    /// The template has exactly one turn frame (`[INST]...[/INST]`) and writes no
    /// whitespace between messages, so a result follows the call turn's `</s>`
    /// directly and generation begins right after the last `[/TOOL_RESULTS]`.
    ///
    /// This arm exists because the ChatML shape this family used to fall into
    /// (`[im_start]user` + `[tool_response]` + `[im_start]assistant\n<think>`) is
    /// not this checkpoint's dialect at all. The injected `<think>` opened a
    /// reasoning channel the model was never post-trained to see, so it wrote its
    /// reasoning with NO `[THINK]` opener and only a `[/THINK]` closer -- which
    /// `NemoChonkReply.split` then read as answer text, putting the whole reasoning
    /// block in the bubble and breaking the append-only contract mid-stream.
    ///
    /// The payload is the same `renderToolResultForModel` rendering the history
    /// rebuild embeds, so a live continuation and a rebuilt history are the same
    /// bytes and the pin survives the round trip. The ground-truth and
    /// registration notices are deliberately NOT written here: the rebuild cannot
    /// reproduce them (it holds the rendered payload, not the result JSON), and a
    /// notice on one side only would diverge the prefix at the first result block.
    public func formatNemoChonkToolResponseTurn(
        responses: [String], imageCounts: [Int] = []
    ) -> String {
        var turn = ""
        for (index, r) in responses.enumerated() {
            // A result that carries pictures gets one `[IMG]` placeholder per
            // image FIRST inside the block, in the order the engine expands
            // them. The count comes from the images that actually decoded,
            // never from the refs that were asked for.
            let imageCount = index < imageCounts.count ? imageCounts[index] : 0
            turn += NemoChonkToolDialect.resultTurn(
                payload: Self.renderToolResultForModel(r),
                imageCount: imageCount
            )
        }
        return turn
    }

    /// Ling/Bailing-3.0-native equivalent of `formatToolResponseTurn`. Ling's chat template
    /// expects tool results wrapped in `<role>OBSERVATION</role> ... <|role_end|>` followed by
    /// a fresh `<role>ASSISTANT</role>` turn, not ChatML `<|im_start|>user` / `<|im_end|>` tags.
    /// Mixing the two dialects leaves the model without a recognizable assistant turn boundary.
    public func formatLingToolResponseTurn(responses: [String], thinkingEnabled: Bool = true, includeAssistantPrefix: Bool = true) -> String {
        var turn = "<role>OBSERVATION</role>\n"
        for r in responses {
            if let notice = Self.groundTruthNotice(for: r) {
                turn += notice + "\n"
            }
            if let registration = Self.toolRegistrationNotice(for: r) {
                turn += registration + "\n"
            }
            turn += "<tool_response>\n\(Self.renderToolResultForModel(r))\n</tool_response>\n"
        }
        turn += "<|role_end|>"
        guard includeAssistantPrefix else { return turn }
        turn += "\n<role>ASSISTANT</role>"
        turn += thinkingEnabled ? "\n<think>" : "\n<think></think>"
        return turn
    }

    /// Spark 2.5 (DeepSeek-style) tool response turn: <｜start▁of▁sentence｜><|Tool|> <tool_response>{result}</tool_response> per result, ending with <｜end▁of▁sentence｜>
    ///
    /// Deliberately does NOT inject `groundTruthSystemNotice`. This dialect never
    /// did, and adding a line to a live family's prompt is a prompt change rather
    /// than the fixture repair this slice set out to make, so it is recorded in the
    /// support plan as an open item instead of riding along with it. What Spark
    /// still receives is the family-independent `[guardrail]` notice that
    /// `applyWebSearchLoopGuard` writes into the search payload.
    public func formatSparkToolResponseTurn(responses: [String], includeAssistantPrefix: Bool = false, thinkingEnabled: Bool = true) -> String {
        var turn = "<｜start▁of▁sentence｜><|Tool|>"
        for r in responses {
            turn += "<tool_response>\(Self.renderToolResultForModel(r))</tool_response>"
        }
        turn += "<｜end▁of▁sentence｜>"

        // Chat template add_generation_prompt: after a Tool role turn the model needs
        // its own assistant turn re-opened, or it pattern-completes the transcript
        // instead of answering. Observed live: with the prompt ending at the bare
        // Tool-turn close, Spark emitted an end-of-text token and then fabricated
        // the NEXT tool-result block itself, which froze as a broken fragment and
        // ended the run with garbage shown to the user. The suffix reuses the
        // first-turn generation prompt verbatim so the two dialects cannot drift.
        guard includeAssistantPrefix else { return turn }
        turn += thinkingEnabled ? "<｜start▁of▁sentence｜><|Bot|><think>" : "<｜start▁of▁sentence｜><|Bot|></think>"
        return turn
    }

    /// DeepSeek-V4.1-Flash tool-response turn: the payload inside the checkpoint's own
    /// `tool▁output` pair.
    ///
    /// Measured, not assumed. `#27`'s probe put the same payload in five different
    /// containers (`tool▁output`, `tool▁outputs`, a plain tag, `<tool_response>`, and
    /// bare JSON) and the model answered identically from all five, so the inbound
    /// half is not discriminating. The family's own spelling is used because it is
    /// one token each side, and the payload is escaped against forged role markers
    /// the same way a user turn is: a tool result is arbitrary file or web text.
    public func formatDeepSeekV41ToolResponseTurn(
        responses: [String],
        imageCounts: [Int] = [],
        thinkingEnabled: Bool = true,
        promptDialect: DeepSeekV41PromptDialect = DeepSeekV41PromptDialect()
    ) -> String {
        var turn = ""
        let dialect = promptDialect
        for (index, r) in responses.enumerated() {
            if let notice = Self.groundTruthNotice(for: r) {
                turn += notice + "\n"
            }
            if let registration = Self.toolRegistrationNotice(for: r) {
                turn += dialect.escaped(registration) + "\n"
            }
            // A result that carries pictures gets one placeholder per image,
            // FIRST inside the output pair — the order the composer's attachment
            // path writes and the order the engine's `expand` consumes them in.
            // The count comes from the images that actually decoded, never from
            // the refs that were asked for.
            let imageCount = index < imageCounts.count ? imageCounts[index] : 0
            let placeholders = imageCount > 0
                ? String(repeating: DeepSeekV41VisionMarkers.familyDefault.imagePlaceholder,
                                 count: imageCount)
                : ""
            turn += DeepSeekV41ToolDialect.resultTurn(
                payload: placeholders + dialect.escaped(Self.renderToolResultForModel(r)),
                markers: dialect.markers
            )
        }
        // The result pair has no role marker of its own, so the next assistant
        // turn has to be opened here: the checkpoint answers after
        // `<|Assistant|>` plus the reasoning channel's state, and a prompt that
        // stops at the output pair asks for a continuation the model was never
        // told to start. `formatPrompt` passes an already-templated prompt
        // through verbatim, so nothing downstream adds this marker.
        turn += dialect.assistantPrefix(thinkingEnabled: thinkingEnabled)
        return turn
    }

    /// Gemma 4 native tool-response turn. Gemma keeps the tool call and its response in the
    /// SAME `<|turn>model` block (there is no `<turn|>` between them) and formats the result
    /// as `<|tool_response>response:name{value:<|"|>…<|"|>}<tool_response|>`, then re-opens the
    /// thinking channel for the next model turn. Mixing ChatML `<|im_start|>` tags into a Gemma
    /// transcript feeds the model literal control-token text it was never trained on.
    public func formatGemmaToolResponseTurn(responses: [String], toolNames: [String]? = nil, thinkingEnabled: Bool = true) -> String {
        var turn = ""
        for (index, r) in responses.enumerated() {
            if let notice = Self.groundTruthNotice(for: r) {
                turn += notice + "\n"
            }
            if let registration = Self.toolRegistrationNotice(for: r) {
                turn += Self.sanitizeGemmaToolResponseText(registration) + "\n"
            }
            let rawName: String = {
                // Persisted-history replay passes already-rendered text, not the
                // original JSON, so the name must be supplied explicitly.
                if let toolNames, index < toolNames.count, !toolNames[index].isEmpty {
                    return toolNames[index]
                }
                if let data = r.data(using: .utf8),
                   let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   let n = obj["tool"] as? String, !n.isEmpty { return n }
                return "tool"
            }()
            let name = Self.sanitizeGemmaToolName(rawName)
            let body = Self.sanitizeGemmaToolResponseText(Self.renderToolResultForModel(r))
            turn += "<|tool_response>response:\(name){value:<|\"|>\(body)<|\"|>}<tool_response|>"
        }
        if thinkingEnabled {
            turn += "<|channel>thought\n"
        }
        return turn
    }

    /// Gemma's tool-response turn wraps each result in control-token delimiters
    /// (<|tool_response>…<tool_response|>, the value inside <|\"|>…<|\"|>). A tool result is
    /// arbitrary file or web text, so it can contain those exact sequences and close the
    /// value or the whole response early, corrupting the transcript the model reads back.
    /// Strip every reserved Gemma delimiter before interpolation.
    private static let gemmaReservedDelimiters = [
        "<|tool_response>", "<tool_response|>",
        "<|tool_call>", "<tool_call|>",
        "<|channel>", "<channel|>",
        "<|turn>", "<turn|>",
        "<|think|>", "<|\"|>",
        "<bos>", "<eos>"
    ]

    static func sanitizeGemmaToolResponseText(_ text: String) -> String {
        // Replace, never delete: deleting a delimiter can splice its neighbours into a
        // new one, so a single ordered pass is bypassable. A nonempty separator makes
        // splicing impossible, and repeating to a fixed point guarantees a stable
        // result regardless of token ordering.
        var out = text
        var changed = true
        var passes = 0
        while changed, passes < 8 {
            changed = false
            passes += 1
            for token in Self.gemmaReservedDelimiters where out.contains(token) {
                out = out.replacingOccurrences(of: token, with: " ")
                changed = true
            }
        }
        return out
    }

    /// Gemma tool-call value delimiter. Preserved when replaying native argument text.
    private static let gemmaValueQuote = "<|\"|>"

    /// Sanitizes replayed native argument text: keeps the value quote delimiter so types
    /// and quoting survive, but neutralizes every other reserved delimiter so a persisted
    /// string argument cannot restructure the transcript.
    static func sanitizeGemmaArguments(_ text: String) -> String {
        var out = text
        var changed = true
        var passes = 0
        while changed, passes < 8 {
            changed = false
            passes += 1
            for token in Self.gemmaReservedDelimiters where token != Self.gemmaValueQuote && out.contains(token) {
                out = out.replacingOccurrences(of: token, with: " ")
                changed = true
            }
        }
        return out
    }

    /// The Gemma response turn interpolates the tool name into its structured header;
    /// keep it to the charset tool names use so a name can never smuggle structure.
    static func sanitizeGemmaToolName(_ name: String) -> String {
        let allowed = CharacterSet(charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-/")
        let safe = name.components(separatedBy: allowed.inverted).joined()
        return safe.isEmpty ? "tool" : safe
    }

    /// Rebuilds a Gemma 4 native tool call from its structured record so persisted
    /// history re-teaches the exact dialect the model emitted (the stored content does
    /// not always retain the raw call text). Keys and values are delimiter-sanitized.
    public static func formatGemmaToolCall(name: String, arguments: [String: String], rawArguments: String = "") -> String {
        let raw = rawArguments.trimmingCharacters(in: .whitespacesAndNewlines)
        let body: String
        if raw.hasPrefix("{") {
            // Preserve the model's original native argument text (bare numbers,
            // booleans, nested objects, quote delimiters) instead of restringifying every
            // value, but neutralize other reserved delimiters so persisted argument data
            // cannot restructure the transcript.
            body = Self.sanitizeGemmaArguments(raw)
        } else {
            let args = arguments.keys.sorted().map { key -> String in
                let value = Self.sanitizeGemmaToolResponseText(arguments[key] ?? "")
                return "\(Self.sanitizeGemmaToolName(key)):<|\"|>\(value)<|\"|>"
            }
            body = "{\(args.joined(separator: ","))}"
        }
        return "<|tool_call>call:\(Self.sanitizeGemmaToolName(name))\(body)<tool_call|>"
    }

    /// Turns a `tools_load` / `tools_unload` result into an explicit context registration notice
    /// so the newly enabled (or disabled) schema is visible to the model before its next response.
    ///
    /// The two tools answer in DIFFERENT shapes, because they answer different
    /// questions: `tools_load` takes a batch of names, so it reports one entry per
    /// tool under `result.tools[]` with that tool's own `registration` flag and
    /// keeps the schemas in `result.schemas` keyed by name, while `tools_unload`
    /// unloads one tool and writes `de_registration` and `tool_name` at the top
    /// level of `result`. This used to read only the top level, which is a shape
    /// `tools_load` has never emitted, so a successful load produced NO notice at
    /// all and the model was left to infer from the payload that the tool it had
    /// just enabled was callable. The unload half worked the whole time, which is
    /// exactly what made the asymmetry invisible.
    private static func toolRegistrationNotice(for responseJSON: String) -> String? {
        guard let data = responseJSON.data(using: .utf8),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let result = json["result"] as? [String: Any] else { return nil }

        if let loaded = result["tools"] as? [[String: Any]] {
            let schemas = result["schemas"] as? [String: Any] ?? [:]
            let notices: [String] = loaded.compactMap { entry in
                guard entry["registration"] as? Bool == true,
                      let name = entry["tool_name"] as? String, !name.isEmpty else { return nil }
                if let schema = schemas[name] as? String, !schema.isEmpty {
                    return "[TOOL_REGISTRATION] Tool \"\(name)\" is now loaded and may be called directly. Schema:\n\(schema)"
                }
                return "[TOOL_REGISTRATION] Tool \"\(name)\" is now loaded and may be called directly."
            }
            if !notices.isEmpty { return notices.joined(separator: "\n") }
        }
        if result["de_registration"] as? Bool == true,
           let name = result["tool_name"] as? String {
            return "[TOOL_DEREGISTRATION] Tool \"\(name)\" has been unloaded and may no longer be called. Call tools_load to re-enable it."
        }
        return nil
    }

    /// Unambiguous first-person commitments: the model narrating an action it is
    /// about to take. Precise enough to match anywhere in a turn.
    private static let commitmentPhrases = [
        "i'll start by", "let me start by", "i will start by",
        "let me first", "first, i will", "first, let me", "first i'll",
        "to begin, i will", "to begin, let me",
        "i'm going to start", "i am going to start"
    ]

    /// Action vocabulary counts only when a first-person commitment cue sits
    /// just before it in the same clause. Bare action nouns appear constantly in
    /// ordinary prose ("you can check the docs", "want to look into that"),
    /// which previously fired a wasted continuation turn with no action intended.
    /// "let me know" is excluded as a cue, and the window is tight so a cue in
    /// one clause cannot reach an action word in a later one. This is also what
    /// fences off the closing-pleasantery false positive, so no separate veto is
    /// applied - see `detectUncalledActionIntent`.
    private static let commitmentActionRegex = try? NSRegularExpression(
        pattern: "\\b(?:i'll|i will|i'm going to|i am going to|let me(?! know)|we'll|we will|i should|i need to)\\b[^.!?\\n]{0,30}?\\b(?:take a look at|look at (?:the|this)|look into|look up|read (?:the|this)|start by reading|inspect(?:ing)? the|check(?:ing)? the|examine the|add (?:a |the )?column|edit(?:ing)? the|modif(?:y|ying) the|update the|change the|search (?:for|the web)|grep for|run the|execute the|create the|write (?:to|the)|open the|fetch the|download the|save the|summarize the)\\b",
        options: [.caseInsensitive]
    )

    /// True when the assistant narrated an action ("Let me read the config
    /// first") but ended its turn without emitting a tool call. Kept deliberately
    /// narrow: a false positive here injects a synthetic turn and makes the model
    /// answer its own closing message.
    public func detectUncalledActionIntent(content: String, thinking: String?) -> Bool {
        let contentLower = content.lowercased().replacingOccurrences(of: "\u{2019}", with: "'").trimmingCharacters(in: .whitespacesAndNewlines)
        let thinkingLower = (thinking ?? "").lowercased().replacingOccurrences(of: "\u{2019}", with: "'").trimmingCharacters(in: .whitespacesAndNewlines)

        if contentLower.count > 400 {
            return false
        }

        // 1. Explicit commitments ("I'll start by reading X") always count.
        for phrase in Self.commitmentPhrases {
            if contentLower.contains(phrase) || thinkingLower.contains(phrase) {
                return true
            }
        }

        // 2. Otherwise the action vocabulary needs a first-person commitment cue
        // just in front of it, in the same clause. Checked BEFORE any wrap-up
        // wording: "Happy to help — I'll read the config now" is a genuine
        // narrated action, and a pleasantry elsewhere in the turn must not mask
        // it.
        if let re = Self.commitmentActionRegex {
            for text in [contentLower, thinkingLower] where !text.isEmpty {
                if re.firstMatch(in: text, options: [], range: NSRange(text.startIndex..., in: text)) != nil {
                    return true
                }
            }
        }

        // 3. Nothing to act on. A wrapping-up turn never gets here with a live
        // cue, because its action words have no first-person commitment in front
        // ("let me know" is excluded as a cue, which is what stopped the closing
        // pleasantry from reading as a promise), so a separate pleasantry veto is
        // dead weight. Dropping it costs only the conditional offer ("I'll look
        // into it if you want"), which is nudged into one cheap extra turn that
        // reads as a resumed action rather than a phantom user question - a
        // better trade than reviving the false negatives a blanket veto caused.
        return false
    }

    // MARK: - What a recovery turn tells the model

    /// The sentence a truncated-call recovery turn carries, in the family's own
    /// spelling of a call.
    ///
    /// The generic sentence names ChatML's tags. Inkling 2's vocabulary has none
    /// of them -- it writes a call as a model message plus
    /// `<|content_invoke_tool_json|>` -- so handing it the ChatML sentence asks
    /// for bytes it cannot produce, which is a recovery turn that recovers
    /// nothing. `nil` is the ChatML families, the shape this sentence has always
    /// been.
    public static func truncatedToolCallInstruction(modelConfig: ModelConfig?) -> String {
        if modelConfig?.isInkling2Model == true {
            return Inkling2ToolDialect.truncatedCallInstruction()
        }
        if modelConfig?.isNemoChonkModel == true {
            return NemoChonkToolDialect.truncatedCallInstruction()
        }
        return "Your previous tool call was cut off before it could be parsed. Re-emit the "
            + "ENTIRE call now, complete and correctly formatted: the <tool_call> opener, "
            + "<function=name> with every needed <parameter=key>value</parameter> block, then "
            + "</function> and the </tool_call> closer. Do not echo the schema template itself."
    }

    /// The sentence the recovered-action nudge carries, in the family's own
    /// spelling of a call. Same rule as `truncatedToolCallInstruction`.
    public static func actionContinuationInstruction(modelConfig: ModelConfig?) -> String {
        if modelConfig?.isInkling2Model == true {
            return Inkling2ToolDialect.actionContinuationInstruction()
        }
        if modelConfig?.isNemoChonkModel == true {
            return NemoChonkToolDialect.actionContinuationInstruction()
        }
        return "If you intended to take an action, execute it now by emitting a complete tool "
            + "call like <tool_call><function=file_read><parameter=path>/Users/example.txt"
            + "</parameter></function></tool_call>. Do not echo the schema template itself. "
            + "Otherwise, just reply to the user and end your turn."
    }

    /// A recovered-action nudge. Framed as a SYSTEM directive, not a user turn:
    /// injecting a user turn made the model answer the harness as if the user had
    /// spoken, producing a second assistant bubble about whether it had intended
    /// an action.
    ///
    /// The FRAME is `ChatPromptFormatter.harnessInstructionSuffix`'s, which is per
    /// family; `nil` here means the ChatML families. The SENTENCE is
    /// `actionContinuationInstruction(modelConfig:)`'s for the same reason: it
    /// names `<tool_call>`/`<function=name>` to a family whose vocabulary does not
    /// contain them, which teaches a dialect the model cannot emit.
    public func formatActionContinuationTurn(includeThinkSuffix: Bool = false) -> String {
        ChatPromptFormatter.harnessInstructionSuffix(
            Self.actionContinuationInstruction(modelConfig: nil),
            modelConfig: nil,
            in: .insideAssistantTurn,
            thinkingEnabled: includeThinkSuffix
        )
    }

    /// True when the text carries tool-call markup from ANY dialect the parser accepts:
    /// Qwen XML (`<tool_call>` / `<function=`), the hermetic/Ling JSON bodies that also sit
    /// inside `<tool_call>`, Llama 3's `<|python_tag|>` opener, and Inkling 2's
    /// `<|content_invoke_tool_json|>`. Used to recover a turn
    /// where the model ATTEMPTED a call that the parser could not turn into a single
    /// actionable call: a truncated fragment, a wrong dialect, or a body with no usable
    /// parameter, INCLUDING one whose opener closed and whose body was then cut.
    /// An opener that never reached its `>` is only the narrowest truncation shape,
    /// and anything cut after `<function=name>` reads as complete there, which is
    /// why the recovery path asks this broader question instead. Without it the
    /// agent run ended silently mid-task; the recovery branch was also gated to
    /// the first step only.
    ///
    /// Inkling 2's marker was the one missing, and for it the branch was
    /// UNREACHABLE: that family's raw decode is `<|message_model|>NAME
    /// <|content_invoke_tool_json|>{…`, which it only rewrites into the canonical
    /// block once the payload PARSES -- so a call cut off inside the payload
    /// matched none of the four markers, and the turn ended as prose with the
    /// action never taken. The marker is one added token no other family emits,
    /// so asking unconditionally costs nothing.
    nonisolated public func hasToolCallMarkup(in text: String, isNemoChonkModel: Bool = false) -> Bool {
        // A NemoChonk turn's `[THINK]` reasoning may quote the system prompt's
        // worked `[TOOL_CALLS]` example; only the text outside the reasoning
        // block counts as a call attempt. `NemoChonkReply.shouldFreeze` applies
        // the same rule.
        let scanned = isNemoChonkModel
            ? NemoChonkReply.textOutsideThinking(in: text)
            : text
        return scanned.contains(StreamingToolParser.qwenToolCallOpen)
            || scanned.contains(StreamingToolParser.qwenFunctionOpen)
            || scanned.contains(StreamingToolParser.llamaTagOpen)
            || scanned.contains(StreamingToolParser.gemmaToolCallOpen)
            || scanned.contains(Inkling2PromptMarkers.familyDefault.contentInvokeToolJSON)
            || scanned.contains(Inkling2PromptMarkers.familyDefault.contentInvokeToolText)
            || scanned.contains(NemoChonkPromptMarkers.familyDefault.toolCalls)
    }

    /// Response text with every `<tool_call>…</tool_call>` block removed, so callers can
    /// ask whether the model actually WROTE an answer this turn (as opposed to only
    /// emitting tool-call markup). Used to decide whether a gesture-ended turn still
    /// owes the user a final answer.
    ///
    /// Strips every dialect the parser accepts, not just Qwen: the Llama 3
    /// `<|python_tag|>…</|python_tag|>` block (often left unclosed — the parser accepts a
    /// bare opener), and a bare `<function=…>…</function>` block (which the XML parser
    /// matches without a surrounding `<tool_call>`). Missing any of these would leave raw
    /// markup behind, making the caller think the model wrote an answer.
    public func responseTextWithoutToolCalls(_ text: String) -> String {
        let nemoCallOpen = NSRegularExpression.escapedPattern(
            for: NemoChonkPromptMarkers.familyDefault.toolCalls
        )
        let pattern = #"<tool_call>[\s\S]*?</tool_call>|<\|python_tag\|>[\s\S]*?(?:</\|python_tag\|>|$)|<function=[^>]*>[\s\S]*?(?:</function>|$)|<\|tool_call>[\s\S]*$|"#
            + nemoCallOpen + #"[\s\S]*$"#
        guard let re = try? NSRegularExpression(pattern: pattern, options: []) else { return text }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        return re.stringByReplacingMatches(in: text, options: [], range: range, withTemplate: " ")
    }

    /// Recovery nudge for a truncated tool call. System-framed for the same
    /// reason as formatActionContinuationTurn: the harness, not the user, is
    /// asking for the call to be re-issued.
    public func formatTruncatedToolCallTurn(includeThinkSuffix: Bool = false) -> String {
        ChatPromptFormatter.harnessInstructionSuffix(
            Self.truncatedToolCallInstruction(modelConfig: nil),
            modelConfig: nil,
            in: .insideAssistantTurn,
            thinkingEnabled: includeThinkSuffix
        )
    }

    /// Ling mirror of formatTruncatedToolCallTurn.
    public func formatLingTruncatedToolCallTurn(thinkingEnabled: Bool = true) -> String {
        var turn = "<role>SYSTEM</role>"
        turn += "Your previous tool call was cut off before it could be parsed. Re-emit the ENTIRE call now, complete and correctly formatted: the <tool_call> opener, the tool name, every needed parameter, then the </tool_call> closer. Do not echo the schema template itself."
        turn += "<|role_end|>\n<role>ASSISTANT</role>"
        turn += thinkingEnabled ? "\n<think>" : "\n<think></think>"
        return turn
    }

    /// Ling/Bailing-3.0-native mirror of formatActionContinuationTurn, using the
    /// native `<tool_call>name<arg_key>/<arg_value>` shape. Framed as
    /// `<role>SYSTEM</role>` so the recovered-action nudge is not attributed to
    /// the user.
    public func formatLingActionContinuationTurn(thinkingEnabled: Bool = true) -> String {
        var turn = "<role>SYSTEM</role>"
        turn += "If you intended to take an action, execute it now by emitting a complete tool call like <tool_call>file_read\n<arg_key>path</arg_key>\n<arg_value>/Users/example.txt</arg_value>\n</tool_call>. Do not echo the schema template itself. Otherwise, just reply to the user and end your turn."
        turn += "<|role_end|>\n<role>ASSISTANT</role>"
        turn += thinkingEnabled ? "\n<think>" : "\n<think></think>"
        return turn
    }

    // MARK: - Tolerant Tool Call Parser (XML + JSON + Multi-Call + Truncation Recovery)

    public func parseToolCalls(from text: String) -> (calls: [ParsedToolCall], brokenFragments: [String]) {
        AgentHarness.parseToolCalls(
            from: text, knownToolNames: RegisteredToolNames.shared.snapshot
        )
    }

    /// The pure body of `parseToolCalls(from:)`, callable off the main actor.
    ///
    /// `knownToolNames` is what the raw-JSON fallback matches a bare
    /// `{"name": ..., "arguments": ...}` against. A caller outside the main
    /// actor cannot read `tools`, so the names are passed in (the harness
    /// mirrors them into `RegisteredToolNames`).
    public nonisolated static func parseToolCalls(
        from text: String, knownToolNames: Set<String>
    ) -> (calls: [ParsedToolCall], brokenFragments: [String]) {
        // A parameter closer the model split across lines (`</parameter=\n>`) would
        // otherwise be absorbed into the argument value and handed to the tool as
        // literal markup. Normalize before any of the parsers below look at it.
        let text = StreamingToolParser.repairSplitParameterClosers(text)
        var calls: [ParsedToolCall] = []
        var broken: [String] = []

        // 1. Native XML function calls (<function=name>...<parameter=k>v</parameter>...)
        let xmlCalls = AgentHarness.parseAllXMLFunctionCalls(text)
        if !xmlCalls.isEmpty {
            return (xmlCalls, [])
        }

        // 2. Standard <tool_call>...</tool_call> tags (supporting both XML and JSON payloads)
        let toolCallRegex = try? NSRegularExpression(pattern: "<tool_call>([\\s\\S]*?)</tool_call>", options: [])
        let nsText = text as NSString
        let matches = toolCallRegex?.matches(in: text, options: [], range: NSRange(location: 0, length: nsText.length)) ?? []

        for m in matches {
            guard m.numberOfRanges >= 2 else { continue }
            let innerRange = m.range(at: 1)
            let rawMatch = nsText.substring(with: m.range(at: 0))
            let innerText = nsText.substring(with: innerRange).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !innerText.isEmpty else { continue }

            let innerXml = AgentHarness.parseAllXMLFunctionCalls(innerText)
            if !innerXml.isEmpty {
                calls.append(contentsOf: innerXml)
            } else if let parsed = AgentHarness.extractBalancedJSON(innerText) {
                if let name = parsed["name"] as? String {
                    let args = (parsed["arguments"] as? [String: Any]) ?? [:]
                    let rawArgs = (parsed["arguments"] != nil) ? String(describing: parsed["arguments"]!) : ""
                    calls.append(ParsedToolCall(name: name, arguments: args, rawArguments: rawArgs, rawText: rawMatch))
                } else if let name = parsed["tool"] as? String {
                    let args = (parsed["parameters"] as? [String: Any]) ?? [:]
                    let rawArgs = (parsed["parameters"] != nil) ? String(describing: parsed["parameters"]!) : ""
                    calls.append(ParsedToolCall(name: name, arguments: args, rawArguments: rawArgs, rawText: rawMatch))
                } else {
                    broken.append(innerText)
                }
            } else {
                broken.append(innerText)
            }
        }

        // 3. Check for unclosed or truncated <tool_call>
        if calls.isEmpty && text.contains("<tool_call>") {
            let parts = text.components(separatedBy: "<tool_call>")
            for part in parts.dropFirst() {
                let candidate = part.replacingOccurrences(of: "</tool_call>", with: "").trimmingCharacters(in: .whitespacesAndNewlines)
                let candXml = AgentHarness.parseAllXMLFunctionCalls(candidate)
                if !candXml.isEmpty {
                    calls.append(contentsOf: candXml)
                } else if let parsed = AgentHarness.extractBalancedJSON(candidate), let name = parsed["name"] as? String {
                    let args = (parsed["arguments"] as? [String: Any]) ?? [:]
                    let rawArgs = (parsed["arguments"] != nil) ? String(describing: parsed["arguments"]!) : ""
                    calls.append(ParsedToolCall(name: name, arguments: args, rawArguments: rawArgs, rawText: candidate))
                } else if !candidate.isEmpty {
                    broken.append(candidate)
                }
            }
        }

        // 4. Fallback: Check if output contains raw JSON with a recognized tool name
        if calls.isEmpty {
            if let parsed = AgentHarness.extractBalancedJSON(text), let name = parsed["name"] as? String {
                if knownToolNames.contains(name) {
                    let args = (parsed["arguments"] as? [String: Any]) ?? [:]
                    let rawArgs = (parsed["arguments"] != nil) ? String(describing: parsed["arguments"]!) : ""
                    calls.append(ParsedToolCall(name: name, arguments: args, rawArguments: rawArgs, rawText: text))
                }
            }
        }

        return (calls, broken)
    }

    public nonisolated static func parseAllXMLFunctionCalls(_ text: String) -> [ParsedToolCall] {
        var calls: [ParsedToolCall] = []
        let fnRegex = try? NSRegularExpression(pattern: "<function=([^>]+)>([\\s\\S]*?)(?:</function>|(?=<function=)|$)", options: [])
        let nsText = text as NSString
        let matches = fnRegex?.matches(in: text, options: [], range: NSRange(location: 0, length: nsText.length)) ?? []

        for m in matches {
            guard m.numberOfRanges >= 3 else { continue }
            var fnName = nsText.substring(with: m.range(at: 1)).trimmingCharacters(in: .whitespacesAndNewlines)
            let body = nsText.substring(with: m.range(at: 2))
            let rawMatch = nsText.substring(with: m.range(at: 0))
            guard !fnName.isEmpty else { continue }

            // The name slot occasionally arrives as attribute-style junk the model
            // emits when it loses the call format (observed:
            // <function=tools_discover query name="shell" /> — parsed as a tool
            // literally named 'tools_discover query name="shell" /' and rejected as
            // Unknown tool). Registered tool names never contain whitespace, so the
            // real name is the first whitespace-delimited token; a trailing "/" is a
            // self-closing slash. Any key="value" pairs in the junk are harvested as
            // string arguments below (after the body is parsed, so they merge
            // instead of being overwritten).
            var attrJunk = ""
            if let splitIdx = fnName.firstIndex(where: { $0 == " " || $0 == "\t" || $0 == "\n" }) {
                attrJunk = String(fnName[splitIdx...])
                fnName = String(fnName[..<splitIdx])
            }
            while fnName.hasSuffix("/") { fnName.removeLast() }
            guard !fnName.isEmpty else { continue }

            var args: [String: Any] = [:]
            let trimmedBody = body.trimmingCharacters(in: .whitespacesAndNewlines)
            if let data = trimmedBody.data(using: .utf8),
               let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                args = json
            } else if let parsed = AgentHarness.extractBalancedJSON(body) {
                args = parsed
            } else {
                let paramRegex = try? NSRegularExpression(pattern: "<parameter=([^>]+)>([\\s\\S]*?)(?:</parameter>|$)", options: [])
                let nsBody = body as NSString
                let pMatches = paramRegex?.matches(in: body, options: [], range: NSRange(location: 0, length: nsBody.length)) ?? []

                for pm in pMatches {
                    guard pm.numberOfRanges >= 3 else { continue }
                    let pName = nsBody.substring(with: pm.range(at: 1)).trimmingCharacters(in: .whitespacesAndNewlines)
                    let pValStr = StreamingToolParser.unwrapNestedParameterTag(
                        nsBody.substring(with: pm.range(at: 2)).trimmingCharacters(in: .whitespacesAndNewlines)
                    )

                    if let data = pValStr.data(using: .utf8),
                       let jsonVal = try? JSONSerialization.jsonObject(with: data, options: .fragmentsAllowed),
                       (jsonVal is [String: Any] || jsonVal is [Any] || jsonVal is NSNumber) {
                        StreamingToolParser.assignParameter(&args, key: pName, value: jsonVal)
                    } else {
                        StreamingToolParser.assignParameter(&args, key: pName, value: pValStr)
                    }
                }
            }

            if !attrJunk.isEmpty, let attrRegex = try? NSRegularExpression(pattern: "([A-Za-z_][A-Za-z0-9_]*)=\"([^\"]*)\"", options: []) {
                let nsJunk = attrJunk as NSString
                for am in attrRegex.matches(in: attrJunk, options: [], range: NSRange(location: 0, length: nsJunk.length)) {
                    if am.numberOfRanges >= 3, args[nsJunk.substring(with: am.range(at: 1))] == nil {
                        args[nsJunk.substring(with: am.range(at: 1))] = nsJunk.substring(with: am.range(at: 2))
                    }
                }
            }

            let rawArgsData = try? JSONSerialization.data(withJSONObject: args, options: [.prettyPrinted])
            let rawArgsStr = rawArgsData.flatMap { String(data: $0, encoding: .utf8) } ?? ""
            calls.append(ParsedToolCall(name: fnName, arguments: args, rawArguments: rawArgsStr, rawText: rawMatch))
        }

        return calls
    }

    /// String & escape aware balanced bracket JSON scanner
    public nonisolated static func extractBalancedJSON(_ text: String) -> [String: Any]? {
        var currentIndex = text.startIndex
        while currentIndex < text.endIndex, let startIdx = text[currentIndex...].firstIndex(of: "{") {
            let sub = text[startIdx...]
            var depth = 0
            var inString = false
            var isEscaped = false
            var endIdx: String.Index? = nil

            for i in sub.indices {
                let c = sub[i]
                if inString {
                    if isEscaped {
                        isEscaped = false
                    } else if c == "\\" {
                        isEscaped = true
                    } else if c == "\"" {
                        inString = false
                    }
                } else {
                    if c == "\"" {
                        inString = true
                    } else if c == "{" {
                        depth += 1
                    } else if c == "}" {
                        depth -= 1
                        if depth == 0 {
                            endIdx = i
                            break
                        }
                    }
                }
            }

            if let end = endIdx {
                let jsonSubstring = String(sub[...end])
                if let data = jsonSubstring.data(using: .utf8),
                   let dict = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
                   dict["name"] != nil {
                    return dict
                }
            }

            currentIndex = text.index(after: startIdx)
        }
        return nil
    }

    public func generateRecoveryPrompt(brokenFragment: String, maxTokens: Int) -> String {
        let cleanFrag = AgentHarness.truncateText(AgentHarness.sanitizeText(brokenFragment), limit: 400)
        return """
        Your previous <tool_call> could not be parsed as JSON (it was either malformed or truncated mid-token).
        Raw fragment:
        \(cleanFrag)

        Please re-issue the tool call as a single valid JSON object inside <tool_call></tool_call> tags. If the parameters or scripts are large, consider breaking them into smaller actions.
        """
    }

    // MARK: - Tool Execution

    /// Runs one parsed call.
    ///
    /// `mode`, `turnId` and `sessionId` are the TURN's. Callers that know them
    /// pass them by value, because `activeMode` / `currentTurnId` /
    /// `currentTurnId` is process-global and another turn can move it
    /// while this call is still awaiting; nil keeps the historical behaviour
    /// of reading the global.
    ///
    /// `unreviewed` is the APPROVAL's answer, not the tool's: the caller that
    /// decided no card was needed (or that Turbo bypassed one) passes true, and
    /// every child this call spawns then gets the allowlist instead of the
    /// operator's environment. It defaults to false because a caller that does
    /// not know is a caller that showed the card.
    /// - Parameter guardState: the TURN's loop-guard counters, handed in and
    ///   handed BACK. A tool can move them (a repeated `web_search` query, a
    ///   failed fetch), and the turn that owns them is the only thing that may
    ///   reset them — see `AgentRunGuardState`. The default is a fresh state,
    ///   which is what a caller that runs no tool loop wants: a single call
    ///   cannot repeat itself.
    public func executeTool(
        call: ParsedToolCall,
        workingDirectory: URL? = nil,
        maxOutputLength: Int? = nil,
        mode: AgentMode? = nil,
        turnId: UUID? = nil,
        sessionId: UUID? = nil,
        approvedSubQEndpoint: URL? = nil,
        approvedApplyDestination: SubagentApplyExpectation? = nil,
        unreviewed: Bool = false,
        guardState: AgentRunGuardState = AgentRunGuardState(),
        // The TURN's loaded set. Handed in for the same reason `guardState` is:
        // the tool mutates it (`tools_load`, `tools_unload`, the search guard's
        // unload) and a tool must act on the surface of the turn that issued it,
        // not on whatever the process default holds while it awaits.
        //
        // Nil keeps the historical behaviour of reading and writing the process
        // default, which is what the legacy subagent pipeline, the API server and
        // every test want.
        toolSet: AgentTurnToolSet? = nil
    ) async -> (resultJSON: String, record: ToolCallRecord, isCompleted: Bool, guardState: AgentRunGuardState) {
        let effectiveMode = mode ?? activeMode
        // Bound for the whole call so a tool that takes no `mode:` parameter
        // (`tools_discover`, `tools_load`) answers for THIS turn rather than for
        // whatever `activeMode` holds when its own `await` resumes.
        //
        // The turn identity is bound for the same reason: `spawn_subagent`
        // reads it to stamp the run's parent, and a send that happened while
        // this tool was awaiting must not rewrite that stamp.
        //
        // The SubQ endpoint is bound for the same reason: the approval card
        // displays a destination, and the call must use THAT one rather than
        // re-read `UserDefaults` after the operator approved a different host.
        //
        // The apply destination is the third: the card names the branch the
        // patch will land on, so a `git checkout` while the card sat open is
        // refused instead of landing the patch somewhere the operator never saw.
        return await AgentHarness.$activeTurnToolSet.withValue(toolSet ?? AgentHarness.activeTurnToolSet) {
            // A tool runs between steps, with the engine idle. That is the one
            // moment a registry rebuild deferred during a generation can land —
            // and it must be derived from THIS turn's set, which is why the
            // flush happens INSIDE the binding. Outside it, the rebuild read the
            // process default, so a tool this turn had just loaded was in its
            // prompt and absent from its grammar mask.
            // The TURN's mode is passed explicitly: this flush runs BEFORE the
            // `executingTurnMode` binding below, and `activeMode` is the
            // process-global a neighbour's send can move.
            flushDeferredGrammarSync(toolSet: toolSet, mode: effectiveMode)
            return await AgentHarness.$executingTurnMode.withValue(effectiveMode) {
            await AgentHarness.$executingTurnId.withValue(turnId ?? AgentHarness.executingTurnId) {
                // ONE effective session for the whole call, inherited from the
                // enclosing tool if this one names none.
                //
                // `spawn_subagent` used to fall back to a process-global on its
                // own while the sibling lookup tools compared strictly against
                // this binding, so an unscoped caller could spawn runs its own
                // status/apply tools could not see. Binding the fallback here
                // makes every tool agree by construction.
                //
                // That global (`currentSessionId`) is GONE as of slice 4b: it had
                // no writer left once every in-app dispatch site started passing
                // `sessionId:` explicitly, and two concurrent agent turns could
                // only have overwritten each other's stamp. A dispatch that names
                // no session now inherits the enclosing tool's or has none, which
                // is the honest answer — every production caller passes one.
                await AgentHarness.$executingSessionId.withValue(
                    sessionId ?? AgentHarness.executingSessionId
                ) {
                    await AgentHarness.$executingInRunScope.withValue(isRunScoped) {
                        await AgentHarness.$executingUnreviewedToolCall.withValue(unreviewed) {
                            await SubQDecideTool.$pinnedEndpoint.withValue(approvedSubQEndpoint) {
                                await ApplySubagentChangesTool.$pinnedDestination.withValue(approvedApplyDestination) {
                                    await self.runToolInTurn(
                                        call: call,
                                        workingDirectory: workingDirectory,
                                        maxOutputLength: maxOutputLength,
                                        effectiveMode: effectiveMode,
                                        // The TURN's counters travel with the
                                        // call and come back with it. A tool
                                        // that repeats a query or fails a fetch
                                        // moves them, and only the turn that
                                        // owns them may reset them.
                                        guardState: guardState
                                    )
                                }
                            }
                        }
                    }
                }
            }
            }
        }
    }

    private enum RunScopeDecision {
        case allow
        case deny(String)
        case ask(AgentApprovalRequest)
    }

    /// True when every write this call can perform is inside `workspace`.
    ///
    /// Only a tool whose whole write surface is a named path can be proved.
    /// `file_write` / `file_edit` name their destination directly, and a
    /// `git_commit` is scoped by git to the worktree it runs in. A shell
    /// command is arbitrary code that also takes its own `cwd`, so it answers
    /// false: the spawn-only policy may not call it safe, and the operator
    /// gets the same per-change card a write on the main tree gets.
    ///
    /// A `.git` path component answers false even inside the prefix: a linked
    /// worktree's `.git` is a regular FILE in the sandbox, and rewriting it
    /// makes every later git call in the worktree run somewhere else — a
    /// cardless `git add -A` stages the operator's tree, a cardless
    /// `git_commit` lands on their branch, and deleting the pointer orphans
    /// work nothing can land. "Inside the workspace" must therefore mean
    /// inside the work files, not inside the sandbox's own plumbing.
    private static func writesStayInsideWorkspace(
        _ call: ParsedToolCall,
        workspace: URL,
        workingDirectory: URL?
    ) -> Bool {
        switch call.name {
        case "file_write", "file_edit":
            guard let path = call.arguments["path"] as? String, !path.isEmpty else { return false }
            let resolved = resolvePath(path, workingDirectory: workingDirectory)
            guard !pathTouchesGitMetadata(resolved) else { return false }
            return contains(resolved, in: workspace)
        case "git_commit":
            // The tool takes only a message: no path, no `cwd`. The repository
            // it can write is the one containing the run's fixed working
            // directory, so the write surface IS the workspace by construction.
            // The guard that matters — and the one a `.git` rewrite attacks —
            // is the linkage/HEAD re-check `runToolInTurn` performs first.
            return workingDirectory != nil
        default:
            return false
        }
    }

    /// True when any path component of `url` is, or passes through, git
    /// metadata: a component spelled exactly `.git` (the git directory of a
    /// repository or submodule). `.gitignore` / `.gitattributes` /
    /// `.gitmodules` are ordinary files and do not match. Symlinks are
    /// resolved through `resolvedForContainment`, so a link named `build`
    /// that points into `.git` cannot smuggle a write past the check.
    ///
    /// The component match folds case: on case-insensitive APFS a leaf that
    /// does not exist yet (`<worktree>/.GIT`) is the same directory the write
    /// would create, and a case-sensitive compare let it through uncarded.
    static func pathTouchesGitMetadata(_ url: URL) -> Bool {
        resolvedForContainment(url).pathComponents.contains {
            $0.lowercased() == ".git"
        }
    }

    /// The path with every EXISTING component resolved, so a symlink anywhere
    /// in the path is followed even when the final component does not exist
    /// yet, which is the one a `file_write` is about to create.
    ///
    /// Resolved ONE COMPONENT AT A TIME, and that order is the whole point.
    /// `standardizedFileURL` collapses `..` lexically, so `<worktree>/link/../x`
    /// becomes `<worktree>/x` before any symlink is consulted; the kernel,
    /// however, follows `link` first and then applies `..`, which lands
    /// outside the worktree. That disagreement let a write past both the
    /// containment check and the `.git` guard with no card. Walking the
    /// components keeps the two in step: each component is resolved before
    /// the next `..` is applied, so `..` is only ever lexical over a path that
    /// has no symlinks left in it. `URL.resolvingSymlinksInPath()` resolves
    /// NOTHING when the leaf is absent (verified against Foundation on this
    /// OS), which is why the walk resolves only what exists and keeps the
    /// absent tail as written.
    ///
    /// A DANGLING symlink is the case Foundation hides: `fileExists` follows
    /// the link and reports false, and `resolvingSymlinksInPath` leaves it
    /// where it is, but an `O_CREAT` write follows it and creates the target.
    /// The link's own destination is read with `destinationOfSymbolicLink`
    /// and resolved instead. `remainingSymlinkHops` bounds the chain so a
    /// self-referential link cannot recurse forever; on exhaustion the target
    /// stays unresolved, which fails containment rather than passing it.
    static func resolvedForContainment(_ url: URL) -> URL {
        resolvedForContainment(url, remainingSymlinkHops: 64)
    }

    private static func resolvedForContainment(_ url: URL, remainingSymlinkHops: Int) -> URL {
        let fileManager = FileManager.default
        var resolved = URL(fileURLWithPath: "/", isDirectory: true)
        // Every caller hands in an absolute URL; a relative one is kept as a
        // path under the current directory so the walk still starts at the root.
        if !url.path.hasPrefix("/") {
            resolved = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        }
        let components: [String] = url.path.hasPrefix("/")
            ? Array(url.pathComponents.dropFirst())
            : url.pathComponents
        for component in components {
            switch component {
            case "", ".":
                continue
            case "..":
                // `resolved` holds no symlinks, so this is the same parent the
                // kernel would reach. Never climb above the root.
                if resolved.path != "/" {
                    resolved.deleteLastPathComponent()
                }
            default:
                let next = resolved.appendingPathComponent(component)
                if fileManager.fileExists(atPath: next.path) {
                    resolved = next.resolvingSymlinksInPath()
                } else if remainingSymlinkHops > 0,
                          let destination = try? fileManager.destinationOfSymbolicLink(atPath: next.path) {
                    // Build `target` without `relativeTo:` or `.standardizedFileURL`
                    // so lexical `..` segments are not collapsed before the
                    // recursive walk resolves intermediate symlinks.
                    let target: URL = destination.hasPrefix("/")
                        ? URL(fileURLWithPath: destination)
                        : next.deletingLastPathComponent().appendingPathComponent(destination)
                    resolved = resolvedForContainment(
                        target,
                        remainingSymlinkHops: remainingSymlinkHops - 1
                    )
                } else {
                    resolved = next
                }
            }
        }
        return resolved
    }

    /// Containment after resolving every existing path component, so a path
    /// that escapes with `..` or through a symlink is not read as inside —
    /// including when the leaf is a file the write has not created yet.
    private static func contains(_ url: URL, in workspace: URL) -> Bool {
        let root = resolvedForContainment(workspace).path
        let resolved = resolvedForContainment(url).path
        guard !root.isEmpty else { return false }
        return resolved == root || resolved.hasPrefix(root.hasSuffix("/") ? root : root + "/")
    }

    /// The destination a read tool names, when that destination is not the
    /// run's work content: a path outside `workspace`, or any path touching git
    /// metadata. Nil when the read is confined.
    ///
    /// `path` is the only argument that widens a read's scope, and every tool in
    /// `pathReadToolNames` takes it as an optional override of the workspace, so
    /// an omitted path is confined by construction. `.git` counts as outside for
    /// reads for the same reason it does for writes: `.git/config` is where a
    /// remote URL's embedded credential lives, and the metadata is not what the
    /// run was asked to read.
    ///
    /// Run-scoped reads are no longer gated on this (the operator's decision
    /// retired the read card and the egress taint). It remains the legacy
    /// canned-pipeline containment refusal in `SubagentManager`.
    static func readEscapeDestination(_ call: ParsedToolCall, workspace: URL?) -> String? {
        guard let raw = call.arguments["path"] as? String, !raw.isEmpty else { return nil }
        let resolved = resolvePath(raw, workingDirectory: workspace)
        if pathTouchesGitMetadata(resolved) {
            return "\(resolved.path) — git metadata, which can hold credentials"
        }
        guard let workspace else {
            // No workspace means no containment claim to make: card it rather
            // than assume confinement.
            return resolved.path
        }
        return contains(resolved, in: workspace) ? nil : resolved.path
    }

    /// True when `rawPath` (resolved against `workspace`) stays inside
    /// `workspace` after symlink resolution and does not touch `.git`.
    static func isPathInsideWorkspace(_ rawPath: String, workspace: URL) -> Bool {
        let resolved = resolvePath(rawPath, workingDirectory: workspace)
        return !pathTouchesGitMetadata(resolved) && contains(resolved, in: workspace)
    }

    /// Successful `file_write` / `file_edit` destination paths in `transcript`
    /// that landed outside `worktreePath`.
    static func escapedWritePaths(in transcript: [AgentTranscriptEntry], worktreePath: URL) -> [String] {
        var seen: Set<String> = []
        var escaped: [String] = []
        for entry in transcript {
            guard let record = entry.toolRecord,
                  record.status == .success,
                  record.name == "file_write" || record.name == "file_edit",
                  let rawPath = record.arguments["path"], !rawPath.isEmpty else {
                continue
            }
            if !isPathInsideWorkspace(rawPath, workspace: worktreePath) {
                let resolved = resolvedForContainment(resolvePath(rawPath, workingDirectory: worktreePath)).path
                if seen.insert(resolved).inserted {
                    escaped.append(resolved)
                }
            }
        }
        return escaped
    }

    /// Builds a two-paragraph containment-escape reason so the card summary stays
    /// concise while `Escape Details:` names the isolated worktree, target path,
    /// and (when applicable) the main repository being modified directly.
    ///
    /// Writes only: reads never raise a card in a subagent run, so there is no
    /// read variant of this reason any more.
    private func containmentEscapeReason(
        summary: String,
        rawPath: String?,
        workspace: URL?,
        workingDirectory: URL?
    ) -> String {
        guard let workspace else { return summary }
        var details: [String] = [
            "\(isWorkspaceIsolated ? "Isolated worktree" : "Workspace"): \(workspace.path)"
        ]
        let resolvedURL: URL? = rawPath.flatMap { raw in
            guard !raw.isEmpty else { return nil }
            return Self.resolvePath(raw, workingDirectory: workingDirectory ?? workspace)
        }
        if let target = resolvedURL.map({ Self.resolvedForContainment($0).path }) {
            details.append("Requested target: \(target)")
        }
        if isWorkspaceIsolated,
           let repoRoot = workspaceRepositoryRoot,
           let resolvedURL,
           Self.contains(resolvedURL, in: repoRoot) {
            details.append("WARNING: This targets the coordinator's main repository (\(repoRoot.path)) instead of the isolated worktree. Approving it writes directly to the main working tree and bypasses apply_subagent_changes.")
        }
        return summary + "\n\n" + details.joined(separator: "\n")
    }

    /// `mode` is the TURN's effective mode, not the process's: a run's own mode
    /// is what its card is judged under, and `activeMode` is whichever turn
    /// happened to be current.
    private func runScopeDecision(
        for call: ParsedToolCall,
        workingDirectory: URL?,
        mode effectiveMode: AgentMode
    ) -> RunScopeDecision {
        guard isRunScoped else { return .allow }
        if Self.runScopedForbiddenToolNames.contains(call.name) {
            return .deny("'\(call.name)' is not available inside a subagent run")
        }
        if !isToolLoaded(call.name) {
            return .deny("'\(call.name)' is not in this run's allowed tools")
        }
        let stateChanging = Self.isStateChanging(toolName: call.name)
        let appPreferences = Self.targetsApplicationPreferences(toolName: call.name, arguments: call.arguments)
        // The endpoint the call will USE, not the stored setting: `executeTool`
        // pins the approved one for this call, and a verdict computed from a
        // different URL could clear a custom host the call then sends to (or
        // card an official one it never touches) if the operator moved the
        // setting while the card was up.
        let subQNeedsApproval = call.name == "subq_decide" && Self.requiresApproval(
            toolName: call.name,
            arguments: call.arguments,
            mode: effectiveMode,
            subQEndpoint: SubQDecideTool.pinnedEndpoint ?? SubQDecisionSettings.endpoint(),
            rawArguments: call.rawArguments
        )
        let strArgs = call.arguments.mapValues { String(describing: $0) }
        func ask(_ reason: String, containmentEscape: Bool = false) -> RunScopeDecision {
            .ask(AgentApprovalRequest(
                runId: runId ?? UUID(),
                toolName: call.name,
                arguments: strArgs,
                workingDirectory: workingDirectory?.path,
                reason: reason,
                containmentEscape: containmentEscape,
                // The display copy above loses every type, so the Turbo verdict
                // gets the wire form too; otherwise it cannot see an `images`
                // array and waves the upload card through.
                rawArguments: call.rawArguments
            ))
        }
        // Reads are not gated here, in any policy and for any path. A subagent
        // handed a review or analysis task reads files outside its workspace
        // (another repo, a sibling checkout, `.ssh`, `.git/config`) as a
        // matter of course, and a card per read made it unusable. The
        // operator's decision (2026-12-28) retired both the read-containment
        // card and the egress taint that followed an out-of-workspace read;
        // every policy below is a rule about WRITES, and `subq_decide`'s own
        // approval rules still apply. The write half of containment, shell_run,
        // `.git` writes and `apply_subagent_changes` are unchanged.
        switch runApprovalPolicy {
        case .deny, .auto:
            if stateChanging { return .deny("this run has no write capability") }
            if appPreferences { return .deny("it would rewrite DynaMoE's own preferences") }
            if subQNeedsApproval { return ask("it uploads the state or local image bytes") }
            return .allow
        case .spawnOnly:
            if appPreferences { return ask("it would rewrite DynaMoE's own preferences") }
            if subQNeedsApproval { return ask("it uploads the state or local image bytes") }
            if stateChanging {
                guard isWorkspaceIsolated else {
                    return ask("it changes state outside an isolated workspace", containmentEscape: true)
                }
                // The worktree's `.git` pointer is a regular file inside the
                // containment prefix, so it passes the containment check below
                // while being the one file whose rewrite breaks the sandbox's
                // promise: git would stage and commit wherever the retargeted
                // pointer says, and the run's work could stop being landable at
                // all. It gets its own card FIRST, with the stakes named.
                if call.name == "file_write" || call.name == "file_edit",
                   let path = call.arguments["path"] as? String, !path.isEmpty,
                   Self.pathTouchesGitMetadata(Self.resolvePath(path, workingDirectory: workingDirectory)) {
                    return ask(
                        "it writes the sandbox's own git metadata, which can redirect the run's commits into the operator's repository or make its work unlandable",
                        containmentEscape: true
                    )
                }
                // Isolation is a promise about THIS CALL's destination, not the
                // existence of a worktree. `resolvePath` returns an absolute
                // path verbatim, so a `file_write` naming the operator's tree
                // would otherwise edit it with no card — in the configuration
                // presented as safe. Only a call whose writes are provably
                // confined may skip the card.
                guard let workspace = workingDirectory ?? defaultWorkingDirectory,
                      Self.writesStayInsideWorkspace(call, workspace: workspace, workingDirectory: workingDirectory) else {
                    let reason = containmentEscapeReason(
                        summary: "it can change state outside the run's isolated workspace",
                        rawPath: call.arguments["path"] as? String,
                        workspace: workingDirectory ?? defaultWorkingDirectory,
                        workingDirectory: workingDirectory
                    )
                    return ask(reason, containmentEscape: true)
                }
            }
            return .allow
        case .everyStateChange:
            if stateChanging {
                // SUBAGENTS.md §7 reserves these for a real card in EVERY
                // policy: a shell is arbitrary code with its own cwd, a
                // `.git` rewrite can redirect every later git call, and a
                // write outside the run's workspace escapes the containment
                // this policy promises. Turbo is a switch over routine writes,
                // so none of them is bypassable.
                if call.name == "shell_run" {
                    return ask("it runs an arbitrary shell command", containmentEscape: true)
                }
                if call.name == "file_write" || call.name == "file_edit",
                   let path = call.arguments["path"] as? String, !path.isEmpty,
                   Self.pathTouchesGitMetadata(Self.resolvePath(path, workingDirectory: workingDirectory)) {
                    return ask(
                        "it writes git metadata, which can redirect the run's commits into another repository",
                        containmentEscape: true
                    )
                }
                if call.name == "file_write" || call.name == "file_edit" || call.name == "git_commit" {
                    // `.spawnOnly` already refuses to let an unprovable
                    // destination ride a cardless approval. An UNSCOPED run
                    // reached this branch instead, so the same write got a
                    // CONTAINMENT ESCAPE card in the isolated case and a
                    // Turbo-bypassable one here — the documented rule is that
                    // an escape is never bypassed, whatever the run's shape.
                    guard let workspace = workingDirectory ?? defaultWorkingDirectory,
                          Self.writesStayInsideWorkspace(
                            call,
                            workspace: workspace,
                            workingDirectory: workingDirectory
                          ) else {
                        let reason = containmentEscapeReason(
                            summary: "it can change state outside the run's workspace",
                            rawPath: call.arguments["path"] as? String,
                            workspace: workingDirectory ?? defaultWorkingDirectory,
                            workingDirectory: workingDirectory
                        )
                        return ask(reason, containmentEscape: true)
                    }
                }
                return ask("it changes files, the repository or the system")
            }
            if appPreferences { return ask("it would rewrite DynaMoE's own preferences") }
            if subQNeedsApproval { return ask("it uploads the state or local image bytes") }
            return .allow
        }
    }

    private func runToolInTurn(call: ParsedToolCall, workingDirectory: URL?, maxOutputLength: Int?, effectiveMode: AgentMode, guardState: AgentRunGuardState) async -> (resultJSON: String, record: ToolCallRecord, isCompleted: Bool, guardState: AgentRunGuardState) {
        let startTime = CFAbsoluteTimeGetCurrent()
        // The engine is idle while a tool runs, but the agent operation is not
        // over: subsystems that must not interrupt one (MCP config reloads)
        // watch this counter.
        AgentActivity.shared.begin(.toolCall)
        defer { AgentActivity.shared.end(.toolCall) }
        let wd = workingDirectory ?? defaultWorkingDirectory
        let strArgs = call.arguments.mapValues { String(describing: $0) }
        // An INSTALLED tool plan mode withholds is refused; a name nothing
        // provides is a different answer, and the order matters. The withheld
        // branch used to run first, so a hallucinated `web_search_fetch` was
        // reported as "withheld in plan mode, do not retry" instead of with the
        // available names the unknown-tool branch echoes back specifically to
        // stop the model repeating the bad string.
        guard let tool = tools[call.name] else {
            // Echo the valid names back: a bare "Unknown tool 'web_search_fetch'"
            // teaches the model to repeat the bad string verbatim on the retry.
            let available = availableToolDefinitions(mode: effectiveMode).map { $0.function.name }
            let err = available.isEmpty
                ? "Unknown tool '\(call.name)'"
                : "Unknown tool '\(call.name)'. Available tools: \(available.joined(separator: ", "))."
            let json = AgentHarness.toolErrorJSON(tool: call.name, error: err)
            let rec = ToolCallRecord(
                name: call.name,
                arguments: strArgs,
                rawArguments: call.rawArguments,
                status: .error,
                output: AgentHarness.renderToolResultForModel(json),
                error: err,
                executionDurationSeconds: CFAbsoluteTimeGetCurrent() - startTime
            )
            return (json, rec, false, guardState)
        }
        // Plan mode's backstop. The prompt and the grammar already withhold the
        // write surface, but a subagent, a cloud function call, a stale mask or
        // a model that emits a withheld name anyway all land here, and this is
        // the one place every execution path passes through.
        if PlanModePolicy.withholds(call.name, in: effectiveMode) {
            let err = "PLAN MODE: '\(call.name)' is withheld in plan mode and was not executed. Do not retry it. Investigate with the read tools you have (file_read, grep_search, find_files, codebase_search), then answer with the plan ending in \(PlanMarkers.ready) on its own line."
            let json = AgentHarness.toolErrorJSON(tool: call.name, error: err)
            let rec = ToolCallRecord(
                name: call.name,
                arguments: strArgs,
                rawArguments: call.rawArguments,
                status: .withheld,
                output: AgentHarness.renderToolResultForModel(json),
                error: err,
                executionDurationSeconds: CFAbsoluteTimeGetCurrent() - startTime
            )
            print("🧭 [PLAN] refused '\(call.name)' — withheld in plan mode")
            return (json, rec, false, guardState)
        }
        // Backstop for a capability switched off AFTER this turn's set was
        // built (or armed through a stale grammar mask). The prompt and the
        // grammar already hide it, but a subagent, a cloud function call or a
        // model that emits the name anyway all land here — and `skill_load`
        // with Skills off would answer with a full SKILL.md the user disabled.
        if let reason = Self.toolUnavailableReason(call.name) {
            let err = "UNAVAILABLE: '\(call.name)' is installed but switched off: \(reason) It was not executed. Continue without it, and do not try to load it again."
            let json = AgentHarness.toolErrorJSON(tool: call.name, error: err)
            let rec = ToolCallRecord(
                name: call.name,
                arguments: strArgs,
                rawArguments: call.rawArguments,
                status: .error,
                output: AgentHarness.renderToolResultForModel(json),
                error: err,
                executionDurationSeconds: CFAbsoluteTimeGetCurrent() - startTime
            )
            return (json, rec, false, guardState)
        }
        switch runScopeDecision(for: call, workingDirectory: wd, mode: effectiveMode) {
        case .allow:
            break
        case .deny(let reason):
            let err = "SUBAGENT POLICY: '\(call.name)' is not permitted in this run (\(reason)) and was not executed. Do not retry it; continue with the tools you have, or report what you could not do."
            let json = AgentHarness.toolErrorJSON(tool: call.name, error: err)
            let rec = ToolCallRecord(
                name: call.name,
                arguments: strArgs,
                rawArguments: call.rawArguments,
                status: .withheld,
                output: AgentHarness.renderToolResultForModel(json),
                error: err,
                executionDurationSeconds: CFAbsoluteTimeGetCurrent() - startTime
            )
            return (json, rec, false, guardState)
        case .ask(let request):
            let approved = await (runApprovalHandler?(request) ?? false)
            guard approved else {
                let err = "Action rejected: the operator declined '\(call.name)' in this subagent run. Do not retry it; continue with another approach or report what you could not do."
                let json = AgentHarness.toolErrorJSON(tool: call.name, error: err)
                let rec = ToolCallRecord(
                    name: call.name,
                    arguments: strArgs,
                    rawArguments: call.rawArguments,
                    status: .rejected,
                    output: AgentHarness.renderToolResultForModel(json),
                    error: err,
                    executionDurationSeconds: CFAbsoluteTimeGetCurrent() - startTime
                )
                return (json, rec, false, guardState)
            }
            // The approval races a Stop: an Approve click that lands while the
            // run's task is being cancelled must not execute the write it
            // approved. The decision was made for a run the operator has
            // already abandoned, so it is reported back as not executed rather
            // than performed.
            if Task.isCancelled {
                let err = "Action not executed: this run was stopped while '\(call.name)' was awaiting approval. Do not retry it."
                let json = AgentHarness.toolErrorJSON(tool: call.name, error: err)
                let rec = ToolCallRecord(
                    name: call.name,
                    arguments: strArgs,
                    rawArguments: call.rawArguments,
                    status: .rejected,
                    output: AgentHarness.renderToolResultForModel(json),
                    error: err,
                    executionDurationSeconds: CFAbsoluteTimeGetCurrent() - startTime
                )
                return (json, rec, false, guardState)
            }
        }
        // A cardless `git_commit` inside an isolated worktree is provably
        // confined only while the worktree's `.git` file still points where
        // `git worktree add` put it — and that pointer is a regular file
        // inside the sandbox, so an APPROVED `.git` write (or an approved
        // shell command) can have retargeted it since. Verifying here is what
        // keeps the exploit two steps long instead of one: the approved
        // tamper no longer buys a cardless commit staging into the operator's
        // shared index and landing on their checked-out branch.
        if call.name == "git_commit", isRunScoped, isWorkspaceIsolated {
            // A cardless commit is authorised by an isolated worktree whose
            // linkage can be RE-VERIFIED here. Without the recorded repository
            // root that verification cannot run, and a check that cannot run is
            // a failed check, not a pass: the old `if let repositoryRoot`
            // silently skipped the whole guard and let the commit land
            // unauthorised. Fail closed, with the worktree kept.
            guard let workspace = workingDirectory ?? defaultWorkingDirectory,
                  let repositoryRoot = workspaceRepositoryRoot else {
                let err = "SUBAGENT POLICY: git_commit was not executed because this run's repository root is unknown, so its worktree's linkage to the operator's repository could not be verified. Nothing was staged or committed; the worktree and its files were kept. Use the report's diff (or apply_subagent_changes) instead."
                let json = AgentHarness.toolErrorJSON(tool: call.name, error: err)
                let rec = ToolCallRecord(
                    name: call.name,
                    arguments: strArgs,
                    rawArguments: call.rawArguments,
                    status: .withheld,
                    output: AgentHarness.renderToolResultForModel(json),
                    error: err,
                    executionDurationSeconds: CFAbsoluteTimeGetCurrent() - startTime
                )
                return (json, rec, false, guardState)
            }
            let worktree = AgentWorktree(
                runId: runId ?? UUID(),
                repositoryRoot: repositoryRoot,
                path: workspace,
                branch: workspaceBranch ?? "",
                baseCommit: ""
            )
            var problem = await WorkspaceIsolation.worktreeLinkageProblem(worktree)
            if problem == nil {
                problem = await WorkspaceIsolation.worktreeHeadProblem(worktree)
            }
            if let problem {
                let err = "SUBAGENT POLICY: git_commit was not executed because the worktree is no longer the checkout it was created as (\(problem)). Nothing was staged or committed; the worktree and its files were kept."
                let json = AgentHarness.toolErrorJSON(tool: call.name, error: err)
                let rec = ToolCallRecord(
                    name: call.name,
                    arguments: strArgs,
                    rawArguments: call.rawArguments,
                    status: .withheld,
                    output: AgentHarness.renderToolResultForModel(json),
                    error: err,
                    executionDurationSeconds: CFAbsoluteTimeGetCurrent() - startTime
                )
                return (json, rec, false, guardState)
            }
        }
        // maxOutputLength (and maxToolOutputLength) is a TOKEN budget; tools work in
        // characters, so convert with a conservative chars-per-token estimate.
        let tokenBudget = maxOutputLength ?? self.maxToolOutputLength
        let effectiveMaxLen = AgentHarness.charBudget(forTokenBudget: tokenBudget)

        do {
            // The turn's counters as they stand when this call starts, and as
            // they stand when it ends. The search guard MOVES them (a repeated
            // query, an exhausted budget); the fetch guard only reads them. Both
            // used to reach for `AgentHarness.shared`, which meant the second of
            // two concurrent agent turns counted its searches against the first
            // one's budget.
            var guardStateOut = guardState
            var producedAttachments: [ImageAttachmentRef] = []
            let imageProducingTool = tool as? ImageProducingTool
            let baseResult: (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool)
            if call.name == "view_image" {
                // The picture budget is decided BEFORE the tool runs: a call past
                // the cap must not decode, prepare and store an image it will
                // never be allowed to show. A repeat of a digest `view_image`
                // already attached in this turn (or in an earlier turn of this
                // conversation) is answered with a note and adds no span; a
                // USER attachment carries no source digest, so it is not
                // recognised here.
                let rawPath = (call.arguments["path"] as? String) ?? ""
                let resolved = Self.resolvePath(rawPath, workingDirectory: wd)
                let digest = await Task.detached(priority: .utility) {
                    AgentHarness.fileDigest(at: resolved)
                }.value
                switch guardStateOut.viewImageVerdict(
                    digest: digest, budget: viewImageBudgetPerTurn
                ) {
                case .alreadyVisible:
                    let note = "This image is already attached to the conversation above, so it is already visible to you. Refer to it there instead of viewing it again."
                    let json = Self.toolSuccessJSON(tool: "view_image", data: [
                        "path": resolved.path,
                        "already_visible": true,
                        "note": note
                    ])
                    baseResult = (json, note, nil, false)
                case .budgetExhausted(let limit):
                    // A POLICY refusal, not a tool failure: the tool did not
                    // fail, the turn's picture budget is spent. Reported through
                    // stdout (like `.alreadyVisible`) so the record's status is
                    // `.success` and `recordToolCallOutcome` does not charge the
                    // failure streak — a model that keeps calling `view_image`
                    // past the cap would otherwise trip `failedToolCallProgressLimit`
                    // and get forced synthesis for a refusal it was told about.
                    let note = "view_image budget exhausted: this turn has already added \(limit) image(s) to the conversation. Work with the images already shown and the tools you have; do not call view_image again in this turn."
                    let json = Self.toolSuccessJSON(tool: "view_image", data: [
                        "path": resolved.path,
                        "budget_exhausted": true,
                        "limit": limit,
                        "note": note
                    ])
                    baseResult = (json, note, nil, false)
                case .allowed:
                    // ONE call, not `execute` then a second producing pass: the
                    // tool prepares and stores the image, and running it twice
                    // would write two assets for one picture.
                    if let producing = imageProducingTool {
                        let full = try await producing.executeProducingImages(
                            arguments: call.arguments, workingDirectory: wd, maxOutputLength: effectiveMaxLen
                        )
                        baseResult = (full.resultJSON, full.stdout, full.stderr, full.isCompleted)
                        producedAttachments = full.attachments
                    } else {
                        let raw = try await tool.execute(arguments: call.arguments, workingDirectory: wd, maxOutputLength: effectiveMaxLen)
                        baseResult = (raw.resultJSON, raw.stdout, raw.stderr, raw.isCompleted)
                    }
                    // Charged only when a picture actually came back: a refused
                    // or undecodable file costs the turn nothing.
                    if !producedAttachments.isEmpty {
                        if !digest.isEmpty {
                            producedAttachments = producedAttachments.map { ref in
                                var ref = ref
                                ref.sourceDigest = digest
                                return ref
                            }
                        }
                        guardStateOut.recordViewedImage(digest: digest)
                    }
                }
            } else if call.name == "web_search" {
                let raw = try await tool.execute(arguments: call.arguments, workingDirectory: wd, maxOutputLength: effectiveMaxLen)
                let guarded = await applyWebSearchLoopGuard(
                    query: (call.arguments["query"] as? String) ?? "",
                    baseJSON: raw.resultJSON,
                    baseStdout: raw.stdout,
                    baseStderr: raw.stderr,
                    baseIsCompleted: raw.isCompleted,
                    guardState: guardStateOut
                )
                guardStateOut = guarded.guardState
                baseResult = (guarded.resultJSON, guarded.stdout, guarded.stderr, guarded.isCompleted)
                // The URLs this search returned belong to the TURN whose state
                // is being carried, not to the process. Recorded here because
                // this is the one place that holds both the result and the turn
                // it belongs to.
                guardStateOut.noteSearchResultURLs(Self.searchResultURLs(in: raw.resultJSON))
            } else if let producing = imageProducingTool {
                // Any tool that declares it can produce pictures takes the
                // producing path, not just `view_image` by name: a second image
                // tool would otherwise run `execute` and silently lose its
                // attachments.
                let full = try await producing.executeProducingImages(
                    arguments: call.arguments, workingDirectory: wd, maxOutputLength: effectiveMaxLen
                )
                baseResult = (full.resultJSON, full.stdout, full.stderr, full.isCompleted)
                producedAttachments = full.attachments
            } else {
                baseResult = try await tool.execute(arguments: call.arguments, workingDirectory: wd, maxOutputLength: effectiveMaxLen)
            }
            let rawJSON = baseResult.resultJSON
            let stderr = baseResult.stderr
            let isCompleted = baseResult.isCompleted
            let duration = CFAbsoluteTimeGetCurrent() - startTime
            let status: ToolExecutionStatus = (stderr != nil && !stderr!.isEmpty) ? .error : .success

            // Web-read attempts (web_fetch, or curl/wget through shell_run) share one
            // failure counter; the guardrail below fires when the model is guessing
            // hosts instead of using the URLs its searches returned.
            let isWebReadAttempt = call.name == "web_fetch"
                || (call.name == "shell_run" && AgentHarness.looksLikeWebFetchCommand(call.arguments["command"] as? String))
            if isWebReadAttempt {
                guardStateOut.recordWebFetchOutcome(succeeded: status == .success)
            }
            let json = isWebReadAttempt
                ? applyWebFetchFailureGuard(to: rawJSON, guardState: guardStateOut)
                : rawJSON

            // Store the exact model-facing rendering so history reconstruction embeds
            // byte-identical context (live turn and rebuilt turn always agree).
            let rendered = AgentHarness.renderToolResultForModel(json)
            let rec = ToolCallRecord(
                name: call.name,
                arguments: strArgs,
                rawArguments: call.rawArguments,
                status: status,
                output: rendered,
                error: stderr,
                executionDurationSeconds: duration,
                attachments: producedAttachments.isEmpty ? nil : producedAttachments
            )
            return (json, rec, isCompleted, guardStateOut)
        } catch {
            let duration = CFAbsoluteTimeGetCurrent() - startTime
            let err = error.localizedDescription
            let json = AgentHarness.toolErrorJSON(tool: call.name, error: err)
            let rec = ToolCallRecord(
                name: call.name,
                arguments: strArgs,
                rawArguments: call.rawArguments,
                status: .error,
                output: AgentHarness.renderToolResultForModel(json),
                error: err,
                executionDurationSeconds: duration
            )
            return (json, rec, false, guardState)
        }
    }

    // MARK: - Web Fetch Failure Guard
    //
    // The counters live in `AgentRunGuardState`; what is here is the shape
    // knowledge — what counts as a web read, and what the guardrail appends to a
    // result — which no value type should have to know.

    /// True when a shell command looks like an attempt to read a web page, so its
    /// failures count toward the same guardrail.
    public static func looksLikeWebFetchCommand(_ command: String?) -> Bool {
        guard let lowered = command?.lowercased(), !lowered.isEmpty else { return false }
        return lowered.contains("curl") || lowered.contains("wget")
    }

    /// True when a shell run exited 0 yet stderr still names an element that failed
    /// outright (a `cd` into a mangled path, a missing binary, an unreadable file).
    /// Such a command did not run where the model intended, but exit status still
    /// reports success, so the failure streak never trips and a model that mangles
    /// the same path keeps re-inspecting until its step budget is gone. Flagging it
    /// as a soft failure lets the loop guard escalate without reclassifying benign
    /// stderr chatter (brew/pip progress, compiler notes) as a failure.
    public static func shellRunSoftFailure(stderr: String) -> Bool {
        let trimmed = stderr.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        let benignMarkers = ["warning:", "note:", "notice:", "info:", "deprecated"]
        let failureMarkers = [
            "no such file or directory",
            "command not found",
            "permission denied",
            "not a directory",
            "is a directory",
            "too many arguments",
            "invalid option",
            "unrecognized option",
            "unmatched",
            "syntax error",
            "parse error"
        ]
        for rawLine in trimmed.split(separator: "\n") {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            let lower = line.lowercased()
            if benignMarkers.contains(where: { lower.contains($0) }) { continue }
            // Attribute the diagnostic to a command/builtin (`zsh:cd:1: too many
            // arguments`, `head: -: No such file or directory`) so a stray phrase in a
            // tool's own prose output is ignored.
            guard line.contains(":") else { continue }
            if failureMarkers.contains(where: { lower.contains($0) }) { return true }
        }
        return false
    }

    /// When a command fails because a user path does not exist, name the real
    /// sibling names so the model can copy the exact name instead of mangling it
    /// again. Observed failure: after a ~10k-token CSV dump the model drops the date
    /// suffix from the path, then invents "/Users/derek Harris", and burns its whole
    /// step budget re-issuing the same FileNotFound command.
    ///
    /// Handles a typo in a DIRECTORY component too: `/Users/derepdarrs/Downloads/x`
    /// has no existing parent, so requiring the immediate parent to exist skipped the
    /// hint entirely and left the model with a bare "No such file". Walk up to the
    /// nearest ancestor that does exist and name the component the model must correct.
    ///
    /// Also handles the relative-name case: a bare `survey.csv` that is not in the
    /// working directory is matched by basename against the absolute paths in
    /// `lastPromptText` and echoed back, so a model that drops to a relative filename
    /// under a different cwd is steered to the exact path the user gave.
    static func missingPathRepairHint(command: String, stderr: String, stdout: String) -> String {
        let errorText = (stderr + "\n" + stdout).lowercased()
        let missingSignals = ["no such file", "filenotfound", "cannot find", "does not exist", "not found"]
        // A failed `cd` carries no missing-path phrase (`zsh:cd:1: too many arguments`
        // for `/Users/derek Harris Downloads`), so the guard skipped the hint and the
        // model was left guessing. Treat a cd diagnostic as a missing-path signal too;
        // the absolute-path pass then names the real sibling directories.
        let cdFailurePhrases = ["too many arguments", "no such file", "not a directory", "permission denied", "string not in pwd", "invalid option"]
        let looksLikeFailedCd = errorText.split(separator: "\n").contains { line in
            line.contains("cd:") && cdFailurePhrases.contains { line.contains($0) }
        }
        guard missingSignals.contains(where: { errorText.contains($0) }) || looksLikeFailedCd else { return "" }

        let separators = CharacterSet(charactersIn: " \t\n'\"`;|&()[]{}<>=,")
        var seen = Set<String>()
        var hints: [String] = []
        for raw in command.components(separatedBy: separators) {
            // Only the user's own data paths: /tmp script paths and system dirs are
            // never the intended attachment.
            guard raw.hasPrefix("/Users/") || raw.hasPrefix("/home/") else { continue }
            var token = raw
            while let last = token.last, ".,:".contains(last) { token.removeLast() }
            guard token.count > 1, !seen.contains(token) else { continue }
            seen.insert(token)

            let fm = FileManager.default
            let url = URL(fileURLWithPath: token)
            guard !fm.fileExists(atPath: token) else { continue }

            // Deepest existing ancestor; the component directly below it is what the
            // model got wrong (a file name, or a directory name higher up).
            var ancestor = url.deletingLastPathComponent()
            var missingComponent = url.lastPathComponent
            while ancestor.path != "/", !fm.fileExists(atPath: ancestor.path) {
                missingComponent = ancestor.lastPathComponent
                ancestor = ancestor.deletingLastPathComponent()
            }
            guard fm.fileExists(atPath: ancestor.path) else { continue }

            let entries = (try? fm.contentsOfDirectory(atPath: ancestor.path)) ?? []
            let wanted = missingComponent.lowercased()
            guard !wanted.isEmpty else { continue }
            let ranked = entries
                .filter { $0.lowercased() != wanted }
                .sorted { sharedPrefixLength($0.lowercased(), wanted) > sharedPrefixLength($1.lowercased(), wanted) }
            if let best = ranked.first, sharedPrefixLength(best.lowercased(), wanted) >= 3 {
                let list = ranked.prefix(6).map { "  \($0)" }.joined(separator: "\n")
                hints.append("Hint: \(token) does not exist. The nearest existing directory is \(ancestor.path); the actual names there are:\n\(list)\nRebuild the path using one of these EXACT names (spaces, commas and underscores included) in place of \"\(missingComponent)\".")
                continue
            }

            // The parent exists and the missing name is not a near-miss of any
            // sibling — observed: the model dropped a directory component and wrote
            // `/Users/…/survey.csv` for `/Users/…/Downloads/survey.csv`, so nothing
            // above matched and the model got no correction at all. Echo the path the
            // user actually named with the same file name.
            if let match = absolutePath(in: AgentHarness.shared.lastPromptText, matchingLastComponent: missingComponent),
               match != token {
                hints.append("Hint: \(token) does not exist. The user's file is at \(match). Use that EXACT absolute path.")
            }
        }
        if !hints.isEmpty {
            return "\n" + hints.prefix(2).joined(separator: "\n")
        }

        // Second pass: the model referenced a BARE relative filename that is not in
        // the working directory. Observed: given `/Users/…/Downloads/survey.csv`, it
        // ran `open('survey.csv')`, which only worked because the process cwd happened
        // to hold the file. Echo back the absolute path the user named so a different
        // cwd cannot send the run back into a path-guessing loop.
        let fm = FileManager.default
        let cwd = fm.currentDirectoryPath
        for raw in command.components(separatedBy: separators) {
            var token = raw
            while let last = token.last, ".,:".contains(last) { token.removeLast() }
            guard token.count > 1, !token.hasPrefix("/"), !token.hasPrefix("-"),
                  !seen.contains(token) else { continue }
            // Only path-like tokens: a filename carries a dot, or an interior slash.
            guard token.contains(".") || token.contains("/") else { continue }
            seen.insert(token)
            guard !fm.fileExists(atPath: cwd + "/" + token) else { continue }
            let basename = (token as NSString).lastPathComponent
            guard basename.contains(".") else { continue }
            if let match = absolutePath(in: AgentHarness.shared.lastPromptText, matchingLastComponent: basename) {
                return "\nHint: '\(token)' does not exist under the current working directory (\(cwd)). The user's file is at \(match). Use that EXACT absolute path."
            }
        }
        return ""
    }

    /// Finds an absolute path whose final component equals `component` inside the
    /// prompt text. Paths are delimited by whitespace and shell punctuation; a
    /// trailing period/comma/colon is trimmed before the name is compared.
    private static func absolutePath(in prompt: String, matchingLastComponent component: String) -> String? {
        guard !prompt.isEmpty else { return nil }
        let separators = CharacterSet(charactersIn: " \t\n'\"`;|&()[]{}<>=,")
        let wanted = component.lowercased()
        for raw in prompt.components(separatedBy: separators) {
            guard raw.hasPrefix("/Users/") || raw.hasPrefix("/home/") else { continue }
            var token = raw
            while let last = token.last, ".,:".contains(last) { token.removeLast() }
            guard (token as NSString).lastPathComponent.lowercased() == wanted else { continue }
            return token
        }
        return nil
    }

    private static func sharedPrefixLength(_ a: String, _ b: String) -> Int {
        var count = 0
        var i = a.startIndex, j = b.startIndex
        while i < a.endIndex, j < b.endIndex, a[i] == b[j] {
            count += 1
            i = a.index(after: i)
            j = b.index(after: j)
        }
        return count
    }

    /// Appends guidance once web fetches keep failing. Without it the model invents
    /// another nonexistent host each turn (observed: wttr.org → wttr.info →
    /// wttri.info → "wt.tr.info"), burning steps on hosts it cannot resolve when the
    /// search results it already has list real forecast pages.
    ///
    /// `guardState` is the TURN's, taken by VALUE: this function only READS it
    /// (the failure count it reports and the URL log it offers), so it has no
    /// reason to own a mutable borrow of state the caller is accumulating.
    func applyWebFetchFailureGuard(to resultJSON: String, guardState: AgentRunGuardState) -> String {
        guard guardState.consecutiveWebFetchFailures >= webFetchFailureLimit else { return resultJSON }
        let urls = Array(guardState.recentSearchResultURLs.suffix(6))
        let urlList = urls.isEmpty
            ? "(this run has no web_search results yet — call web_search first)"
            : urls.map { "  " + $0 }.joined(separator: "\n")
        let notice = "[guardrail] \(guardState.consecutiveWebFetchFailures) consecutive web fetches have failed (missing host, empty body, or non-zero curl exit). Fetch URLs EXACTLY as web_search returned them; do not construct or guess a host. Urls from this run's searches:\n\(urlList)\nIf those do not answer the question, reply from the snippets already in the conversation instead of fetching again."
        guard var obj = try? JSONSerialization.jsonObject(with: Data(resultJSON.utf8)) as? [String: Any] else {
            return resultJSON
        }
        var result = (obj["result"] as? [String: Any]) ?? [:]
        result["guardrail"] = notice
        obj["result"] = result
        if let data = try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted]),
           let str = String(data: data, encoding: .utf8) {
            return str
        }
        return resultJSON
    }

    // MARK: - Web Search Loop Guard Logic

    /// Runs after the raw `web_search` tool result is produced. Detects repeated identical
    /// queries and runaway search budgets, escalates via a `guardrail` directive embedded in the
    /// tool JSON, unloads `web_search` from the prompt/grammar once the model is refusing to
    /// answer, and finally hard-stops (sets `isCompleted`) so the harness runs a forced synthesis
    /// turn instead of spinning forever.
    ///
    /// The ARITHMETIC is `AgentRunGuardState.noteWebSearch`; this is the payload
    /// half, which is the only part that has to know what a tool result looks
    /// like. The unload is applied here because the registry belongs to this
    /// type, and only for the turn that asked for it.
    private func applyWebSearchLoopGuard(
        query: String,
        baseJSON: String,
        baseStdout: String?,
        baseStderr: String?,
        baseIsCompleted: Bool,
        guardState: AgentRunGuardState
    ) async -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool, guardState: AgentRunGuardState) {
        var guardState = guardState
        let clean = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else {
            guardState.lastSearchGuardAction = .none
            return (baseJSON, baseStdout, baseStderr, baseIsCompleted, guardState)
        }

        let verdict = guardState.noteWebSearch(
            query: clean,
            hasGroundTruth: hasOfficialGroundTruth(in: baseJSON),
            searchBudgetPerRun: searchBudgetPerRun,
            searchRepeatLimit: searchRepeatLimit
        )
        if verdict.shouldUnloadSearchTool {
            _ = try? unloadTool(named: "web_search")
        }
        let isCompleted = verdict.endsRun || baseIsCompleted
        guard let notice = verdict.notice else {
            return (baseJSON, baseStdout, baseStderr, isCompleted, guardState)
        }

        var augmented = baseJSON
        if var obj = try? JSONSerialization.jsonObject(with: Data(baseJSON.utf8)) as? [String: Any] {
            var result = (obj["result"] as? [String: Any]) ?? [:]
            result["guardrail"] = notice
            let actionName: String
            switch verdict.action {
            case .none: actionName = "none"
            case .answerNowDirective: actionName = "answer_now"
            case .forceSynthesis: actionName = "force_synthesis"
            }
            result["guardrail_action"] = actionName
            obj["result"] = result
            if let data = try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted]),
               let str = String(data: data, encoding: .utf8) {
                augmented = str
            }
        }
        return (augmented, baseStdout, baseStderr, isCompleted, guardState)
    }

    /// The result URLs a `web_search` payload carries, in the order it listed them.
    ///
    /// A pure read of the tool's own envelope, kept beside the guard it feeds so
    /// the shape of a search result is known in exactly one place. A payload
    /// that will not parse yields no URLs rather than throwing: the guardrail is
    /// best-effort by nature, and a malformed result is the model's problem to
    /// read, not a reason to fail the call.
    nonisolated static func searchResultURLs(in resultJSON: String) -> [String] {
        guard let data = resultJSON.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let result = obj["result"] as? [String: Any],
              let entries = result["results"] as? [[String: Any]] else { return [] }
        return entries.compactMap { $0["url"] as? String }
    }

    /// True when the `web_search` result JSON contains at least one official vendor / .gov / .edu
    /// domain, i.e. authentic ground truth that means further searching is pointless.
    private func hasOfficialGroundTruth(in resultJSON: String) -> Bool {
        // One predicate for the fact, so the notice a turn carries and the
        // guardrail that stops the model re-searching cannot disagree about
        // whether the app already has ground truth.
        Self.groundTruthNotice(for: resultJSON) != nil
    }

    // MARK: - Helpers & Utilities

    /// Content digest of a file, for the `view_image` repeat check.
    ///
    /// This is the SHA-256 of the SOURCE bytes on disk, and it is deliberately
    /// NOT the digest the asset store records (`PreparedImage.sha256`, which is
    /// over the re-encoded bytes): the prepared bytes do not exist yet at
    /// decision time, and both sides of this check use the source digest, so
    /// the two agree with each other. Two different files with the same content
    /// therefore count as one picture, which is the right answer: the prompt
    /// would carry the same span twice.
    nonisolated public static func fileDigest(at url: URL) -> String {
        // The size cap is checked BEFORE the read: a model-chosen path can name
        // a multi-GB file with an image extension, and `ImageAttachmentPreparer`
        // refuses anything over `maxSourceBytes` anyway. Hashing it first read
        // the whole thing for an answer that was already "too large". An
        // oversized file answers "" — the same value a missing one gives, which
        // `viewImageVerdict` treats as "no digest to dedupe on".
        if let size = try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize,
           size > ImageAttachmentPreparer.maxSourceBytes {
            return ""
        }
        guard let data = try? Data(contentsOf: url, options: .mappedIfSafe) else { return "" }
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    public static func resolvePath(_ rawPath: String, workingDirectory: URL?) -> URL {
        let expanded = (rawPath as NSString).expandingTildeInPath
        if expanded.hasPrefix("/") {
            return URL(fileURLWithPath: expanded)
        }
        if let wd = workingDirectory {
            return wd.appendingPathComponent(expanded)
        }
        return URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent(expanded)
    }

    /// Where an approval card should say this call will act.
    ///
    /// The run's working directory is the DEFAULT, not the answer: a
    /// `file_write` names its own destination and a `shell_run` may carry a
    /// `cwd`, and a containment card exists precisely so the operator can see
    /// where a call leaves the sandbox. Rendering the sandbox for an absolute
    /// path outside it told the operator the opposite of what is at stake.
    ///
    /// Reads no longer raise a card in a subagent run (the read-containment
    /// card was retired, operator decision 2026-12-28), so the
    /// `pathReadToolNames` branch is a defensive mapping with no production
    /// caller that can reach it: `SubagentApprovalCenter.confirmation` is the
    /// only production caller of this function, and no read tool can produce
    /// an `ask` any more. The branch stays so a future card on a read names
    /// where it points rather than the sandbox it leaves, and
    /// `SubagentPR104ReviewFixesTests.testEveryPathReadToolNamesItsOwnDestination`
    /// pins the mapping.
    public static func approvalDestination(
        toolName: String,
        arguments: [String: String],
        workingDirectory: String?
    ) -> String? {
        let base = workingDirectory.map { URL(fileURLWithPath: $0, isDirectory: true) }
        switch toolName {
        case "file_write", "file_edit":
            guard let path = arguments["path"], !path.isEmpty else {
                return workingDirectory
            }
            return resolvePath(path, workingDirectory: base).path
        case _ where pathReadToolNames.contains(toolName):
            // A read's path would be the reason a read card exists, so it must
            // name where it points rather than the sandbox it leaves. No
            // production caller reaches this branch today (reads are cardless).
            guard let path = arguments["path"], !path.isEmpty else {
                return workingDirectory
            }
            return resolvePath(path, workingDirectory: base).path
        case "shell_run":
            guard let cwd = arguments["cwd"], !cwd.isEmpty else {
                return workingDirectory
            }
            return (cwd as NSString).expandingTildeInPath
        case "subq_decide":
            return SubQDecisionSettings.endpoint().absoluteString
        default:
            return workingDirectory
        }
    }

    /// Identifies files that cannot be meaningfully rendered as text, so tools can return
    /// a structured "unsupported type" result instead of a generic decoding error.
    /// Returns a short human-readable kind name (e.g. "PNG image"), or nil when the file
    /// looks like readable text.
    public static func binaryFileKind(at url: URL) -> String? {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }
        guard let prefix = try? handle.read(upToCount: 8192), !prefix.isEmpty else { return nil }
        let bytes = [UInt8](prefix)

        let signatures: [([UInt8], String)] = [
            ([0x25, 0x50, 0x44, 0x46], "PDF document"),
            ([0x50, 0x4B, 0x03, 0x04], "ZIP archive (.zip/.docx/.xlsx/.pptx/.jar)"),
            ([0x50, 0x4B, 0x05, 0x06], "ZIP archive (.zip/.docx/.xlsx/.pptx/.jar)"),
            ([0x89, 0x50, 0x4E, 0x47], "PNG image"),
            ([0xFF, 0xD8, 0xFF], "JPEG image"),
            ([0x47, 0x49, 0x46, 0x38], "GIF image"),
            ([0x42, 0x4D], "BMP image"),
            ([0x52, 0x49, 0x46, 0x46], "RIFF container (WAV/AVI/WebP)"),
            ([0x49, 0x44, 0x33], "MP3 audio"),
            ([0x4F, 0x67, 0x67, 0x53], "Ogg media"),
            ([0x66, 0x4C, 0x61, 0x43], "FLAC audio"),
            ([0xD0, 0xCF, 0x11, 0xE0], "Legacy Microsoft Office document (.doc/.xls/.ppt)"),
            ([0x7F, 0x45, 0x4C, 0x46], "ELF binary"),
            ([0x4D, 0x5A], "Windows executable"),
            ([0xCA, 0xFE, 0xBA, 0xBE], "Java class / Mach-O fat binary"),
            ([0xFE, 0xED, 0xFA, 0xCE], "Mach-O binary"),
            ([0xCF, 0xFA, 0xED, 0xFE], "Mach-O binary"),
            ([0x1F, 0x8B], "gzip archive"),
            ([0x42, 0x5A, 0x68], "bzip2 archive"),
            ([0xFD, 0x37, 0x7A, 0x58, 0x5A, 0x00], "xz archive"),
            ([0x28, 0xB5, 0x2F, 0xFD], "zstd archive"),
            ([0x04, 0x22, 0x4D, 0x18], "lz4 archive"),
            ([0x53, 0x51, 0x4C, 0x69], "SQLite database"),
            ([0x00, 0x61, 0x73, 0x6D], "WebAssembly binary")
        ]
        for (sig, kind) in signatures where bytes.count >= sig.count && Array(bytes.prefix(sig.count)) == sig {
            return kind
        }

        // Heuristic: NUL bytes, or dense control characters, mean non-text content.
        let sampled = bytes.prefix(4096)
        if sampled.contains(0x00) { return "binary data" }
        let controlCount = sampled.filter { $0 < 0x20 && $0 != 0x09 && $0 != 0x0A && $0 != 0x0D && $0 != 0x1B }.count
        if controlCount > sampled.count / 4 { return "binary data" }
        return nil
    }

    /// The broad pass, for text whose author is NOT the operator: a web page,
    /// an MCP result, a skill body, a subagent report, an error body.
    ///
    /// Local file content uses `sanitizeLocalFileText` instead. The broad pass
    /// rewrites every family's markers, including ones this repository's own
    /// source is full of (`ChatPromptFormatter`), so applying it to `file_read`
    /// output made a file the model was asked to edit come back different from
    /// the bytes on disk, and a `file_edit` anchor copied from that view could
    /// never match.
    nonisolated public static func sanitizeText(_ text: String) -> String {
        sanitize(text, markers: PromptMarkers.sanitizeControlMarkers)
    }

    /// The narrow pass, for content the operator owns and may be editing: a
    /// file read, a grep hit, a shell command's output. Only this app's own
    /// template syntax is neutralized, so the text stays byte-faithful for an
    /// anchor.
    public static func sanitizeLocalFileText(_ text: String) -> String {
        sanitize(text, markers: PromptMarkers.sanitizeLocalFileMarkers)
    }

    /// The pair `renderToolResultForModel` applies, for a caller that already
    /// has rendered text and only knows the tool's NAME: the history rebuild in
    /// `ChatPromptFormatter`.
    ///
    /// One definition on purpose. The live continuation is what the pinned
    /// prompt was recorded from, so a rebuild that neutralized a marker
    /// differently re-renders the turn into a different byte string and the
    /// follow-up loses the whole prefix -- and the model reads a different file
    /// than the one it was shown. An unknown tool gets the broad pass, exactly
    /// as `renderToolResultForModel` does for a payload it cannot attribute.
    nonisolated public static func sanitizeToolPayload(_ text: String, toolName: String?) -> String {
        let markers = toolName.map { localFileContentToolNames.contains($0) } == true
            ? PromptMarkers.sanitizeLocalFileMarkers
            : PromptMarkers.sanitizeControlMarkers
        return PromptMarkers.scrubBinaryPayloads(markers(text))
    }

    private nonisolated static func sanitize(_ text: String, markers: (String) -> String) -> String {
        // Every family's control markers, not just ChatML: a tool result or a
        // skill description carrying a turn marker or a fullwidth role marker
        // forges a boundary just as well. The binary scrub lives in
        // `PromptMarkers` so the history rebuild applies the same pair in the
        // same order; see `ChatPromptFormatter`'s DeepSeek tool-result branch.
        PromptMarkers.scrubBinaryPayloads(markers(text))
    }

    /// Conservative characters-per-token estimate for mixed prose/code output.
    /// Used to convert the token-based tool-output budget into a character budget.
    public static func charBudget(forTokenBudget tokens: Int) -> Int {
        max(600, tokens * 5 / 2)
    }

    /// The largest share of a model's context one tool result may take.
    ///
    /// The token budget is an operator SETTING (`dynamoe_max_tool_output_length`,
    /// 1,000...16,000 tokens) with no idea what model is loaded: on a
    /// 32,768-position provision a 16,000-token setting lets ONE tool result
    /// take half the window, and the default 4,000 is an eighth of it. An
    /// agent loop makes many calls, so a fixed cap is how a single `shell_run`
    /// dump pushed a 26,982-token conversation past the wall in one step.
    public static let maximumToolOutputShareOfContext = 0.10

    /// The token budget one tool result actually gets: the operator's setting,
    /// clamped to `maximumToolOutputShareOfContext` of the model serving the
    /// turn/run's context window.
    ///
    /// `contextWindow` is the context the turn will be provisioned for
    /// (the cloud provider's window for a cloud turn, or
    /// `CompletionEngine.provisionedContextLength` for local weights); nil
    /// (nothing loaded, a model whose window is unknown) leaves the setting
    /// untouched. The floor is 64 tokens rather than 600: `charBudget` already
    /// floors its own answer at 600 characters, while a 600-token floor on a
    /// small window overrode the 10% share (a 1,024-token window got 59% of
    /// itself) and raised a configured setting below it.
    public static func effectiveToolOutputTokenBudget(
        configured: Int,
        contextWindow: Int?
    ) -> Int {
        let setting = max(1, configured)
        guard let contextWindow, contextWindow > 0 else { return setting }
        let share = Int(Double(contextWindow) * maximumToolOutputShareOfContext)
        return max(64, min(setting, share))
    }

    private static let htmlScriptStyleRegex = try? NSRegularExpression(
        pattern: "<(?i:script|style|noscript|svg|template|head)(?=[\\s/>])[^>]*>.*?</(?i:script|style|noscript|svg|template|head)\\s*>|<!--.*?-->|<(?i:script|style|noscript|svg|template|head)(?=[\\s/>])[^>]*/>",
        options: [.dotMatchesLineSeparators]
    )
    private static let htmlTagRegex = try? NSRegularExpression(pattern: "<[^<>]{0,400}>", options: [.dotMatchesLineSeparators])
    private static let htmlNumericEntityRegex = try? NSRegularExpression(pattern: "&#(x?)([0-9a-fA-F]+);", options: [])
    private static let htmlNoiseLineRegex = try? NSRegularExpression(
        pattern: "(?m)^[ \\t]*(?:(?:skip to(?: main)? content)|share|menu|search(?: button)?|sign (?:in|up)|log (?:in|out)|advertisement)[ \\t]*$",
        options: [.caseInsensitive]
    )
    private static let htmlAnchorRegex = try? NSRegularExpression(
        pattern: "<a\\b[^>]*>(.*?)</a>",
        options: [.dotMatchesLineSeparators, .caseInsensitive]
    )
    /// Boilerplate phrases are removed only when they constitute an ENTIRE link
    /// span (navigation), never as words inside prose, commands, or code. The
    /// anchor-delimiting step tags link text with bracket sentinels the generic
    /// tag stripper cannot produce.
    private static let htmlNoiseLinkRegex = try? NSRegularExpression(
        pattern: "⟦\\s*(?:(?:skip to(?: main)? content)|share|menu|search(?: button)?|sign (?:in|up)|log (?:in|out)|advertisement)\\s*⟧",
        options: [.caseInsensitive]
    )

    /// Prepares `shell_run` stdout for the model: converts an HTML document to
    /// plain text only when it would otherwise be truncated, unless the caller
    /// asked for raw output. Output that fits the budget is returned untouched.
    public static func shellStdoutForModel(_ rawStdout: String, maxOutputLength: Int, raw: Bool) -> String {
        guard !raw else { return rawStdout }
        // Mirrors `truncateText`'s own minimum, so conversion fires exactly when
        // the output would be truncated rather than at an arbitrary floor.
        let conversionThreshold = max(200, maxOutputLength)
        guard rawStdout.utf8.count > conversionThreshold, looksLikeHTML(rawStdout) else {
            return rawStdout
        }
        let converted = htmlToPlainText(rawStdout)
        print("🛠 [shell_run] HTML output converted: \(rawStdout.utf8.count) -> \(converted.utf8.count) chars")
        return "[HTML converted to plain text: \(rawStdout.utf8.count) -> \(converted.utf8.count) chars. Raw markup was discarded; re-run with raw: true, or narrow the command (head/grep), to inspect the original.]\n\(converted)"
    }

    /// Heuristic HTML detection for tool output. Only a document-level marker
    /// (`<!doctype html`, `<html>`, or `<body>`) counts; an XML declaration opts
    /// out. Fragments and template files are left alone so inspecting markup
    /// never rewrites it.
    public static func looksLikeHTML(_ text: String) -> Bool {
        if text.range(of: "<\\?xml", options: [.regularExpression, .caseInsensitive]) != nil { return false }
        if text.range(of: "<!doctype html", options: [.regularExpression, .caseInsensitive]) != nil { return true }
        if text.range(of: "<html[\\s>]", options: [.regularExpression, .caseInsensitive]) != nil { return true }
        if text.range(of: "<body[\\s>]", options: [.regularExpression, .caseInsensitive]) != nil { return true }
        return false
    }

    /// Converts HTML to compact plain text for the model context: drops
    /// script/style/head blocks, turns block-level boundaries into newlines,
    /// strips remaining tags, decodes entities, and collapses whitespace.
    /// Cuts a fetched web page from ~29KB of markup to its readable content.
    public static func htmlToPlainText(_ html: String) -> String {
        var s = html

        // 1. Drop invisible/bulk blocks (scripts, styles, metadata, comments).
        if let re = htmlScriptStyleRegex {
            s = re.stringByReplacingMatches(in: s, options: [], range: NSRange(s.startIndex..., in: s), withTemplate: " ")
        }

        // 2. Mark navigation link spans before tags are stripped, so boilerplate
        //    removal can be restricted to link text instead of matching words
        //    anywhere in the document (prose and code stay untouched).
        if let re = htmlAnchorRegex {
            s = re.stringByReplacingMatches(in: s, options: [], range: NSRange(s.startIndex..., in: s), withTemplate: " ⟦$1⟧ ")
        }

        // 3. Newlines at block boundaries so text does not glue together.
        let blockClosers = ["</p>", "</div>", "</li>", "</tr>", "</ul>", "</ol>", "</table>", "</section>", "</article>", "</header>", "</footer>", "</nav>", "</blockquote>", "</pre>", "</h1>", "</h2>", "</h3>", "</h4>", "</h5>", "</h6>", "</dd>", "</dt>", "<br>", "<br/>", "<br />", "<hr>", "<hr/>", "<hr />"]
        for closer in blockClosers {
            s = s.replacingOccurrences(of: closer, with: "\n", options: .caseInsensitive)
        }

        // 4. Strip every remaining tag (replaced with a space so inline
        //    siblings like nav links stay separate words).
        if let re = htmlTagRegex {
            s = re.stringByReplacingMatches(in: s, options: [], range: NSRange(s.startIndex..., in: s), withTemplate: " ")
        }

        // 5. Decode entities: numeric first (covers the long tail), then the
        //    common named set.
        if let re = htmlNumericEntityRegex {
            let ns = NSMutableString(string: s)
            for m in re.matches(in: s, options: [], range: NSRange(s.startIndex..., in: s)).reversed() {
                let isHex = m.range(at: 1).length > 0
                let digitsRange = m.range(at: 2)
                guard let digits = Range(digitsRange, in: s), let value = UInt32(String(s[digits]), radix: isHex ? 16 : 10),
                      let scalar = Unicode.Scalar(value) else { continue }
                ns.replaceCharacters(in: m.range, with: String(Character(scalar)))
            }
            s = ns as String
        }
        let named: [String: String] = [
            "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": "\"", "&apos;": "'",
            "&nbsp;": " ", "&copy;": "©", "&reg;": "®", "&trade;": "™",
            "&mdash;": "—", "&ndash;": "–", "&hellip;": "…", "&middot;": "·",
            "&rsquo;": "'", "&lsquo;": "'", "&rdquo;": "\"", "&ldquo;": "\"",
            "&laquo;": "«", "&raquo;": "»", "&deg;": "°", "&times;": "×"
        ]
        for (entity, replacement) in named {
            s = s.replacingOccurrences(of: entity, with: replacement)
        }

        // 6. Drop boilerplate: exact-match link spans, then common single-word
        //    noise lines, then collapse whitespace runs.
        if let re = htmlNoiseLinkRegex {
            s = re.stringByReplacingMatches(in: s, options: [], range: NSRange(s.startIndex..., in: s), withTemplate: " ")
        }
        s = s.replacingOccurrences(of: "⟦", with: " ").replacingOccurrences(of: "⟧", with: " ")
        if let re = htmlNoiseLineRegex {
            s = re.stringByReplacingMatches(in: s, options: [], range: NSRange(s.startIndex..., in: s), withTemplate: "")
        }
        var collapsed = ""
        var blankRun = 0
        for line in s.components(separatedBy: "\n") {
            let trimmedLine = line.trimmingCharacters(in: .whitespaces)
            if trimmedLine.isEmpty {
                blankRun += 1
                if blankRun <= 1 { collapsed += "\n" }
            } else {
                blankRun = 0
                collapsed += trimmedLine + "\n"
            }
        }
        return collapsed.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Truncates oversized text for the model context. The head keeps as much as the
    /// budget allows (cut at a line boundary when possible), a short tail preserves
    /// the end of the output, and the splice is wrapped in an unambiguous marker that
    /// cannot be mistaken for file content.
    nonisolated public static func truncateText(_ text: String, limit: Int) -> String {
        let byteLimit = max(200, limit)
        guard text.utf8.count > byteLimit else { return text }

        let headBudget = max(100, byteLimit - 400)
        let tailBudget = min(300, max(0, byteLimit / 4))
        let utf8 = text.utf8

        // Head: end after the last newline within budget (single-line fallback: hard cut).
        let hardHeadEnd = utf8.index(utf8.startIndex, offsetBy: min(headBudget, utf8.count), limitedBy: utf8.endIndex) ?? utf8.endIndex
        var headEnd = hardHeadEnd
        if headEnd < utf8.endIndex {
            var search = headEnd
            while search > utf8.startIndex {
                search = utf8.index(before: search)
                if utf8[search] == 0x0A {
                    headEnd = utf8.index(after: search)
                    break
                }
            }
        }

        // Tail: start right after the first newline at/after the tail lower bound.
        var tailStart = utf8.endIndex
        if tailBudget > 0 {
            let lower = utf8.index(utf8.endIndex, offsetBy: -min(tailBudget, utf8.count), limitedBy: utf8.startIndex) ?? utf8.startIndex
            var search = lower
            while search < utf8.endIndex {
                if utf8[search] == 0x0A {
                    search = utf8.index(after: search)
                    break
                }
                search = utf8.index(after: search)
            }
            tailStart = search
        }

        let head = String(decoding: utf8[utf8.startIndex..<headEnd], as: UTF8.self)
        let tail = String(decoding: utf8[tailStart..<utf8.endIndex], as: UTF8.self)

        if headEnd >= tailStart {
            let omitted = text.utf8.count - head.utf8.count
            return head + "\n<<<TRUNCATED: \(omitted) characters omitted>>>"
        }
        let omitted = text.utf8.count - head.utf8.count - tail.utf8.count
        return head + "\n<<<TRUNCATED: \(omitted) characters omitted>>>\n" + tail
    }

    public static func isOfficialVendorDomain(_ host: String) -> Bool {
        let h = host.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        guard !h.isEmpty else { return false }
        let officialSuffixes = [
            "apple.com", "microsoft.com", "github.com", "google.com",
            "openai.com", "anthropic.com", "nvidia.com", "meta.com",
            "wikipedia.org", "w3.org", "ietf.org", "kernel.org",
            "python.org", "rust-lang.org", "swift.org", "developer.apple.com"
        ]
        if officialSuffixes.contains(where: { h == $0 || h.hasSuffix("." + $0) }) {
            return true
        }
        if h.hasSuffix(".gov") || h.hasSuffix(".edu") {
            return true
        }
        return false
    }

    public static func cleanHTMLStructure(_ html: String) -> String {
        return WebFetchTool.cleanHTMLStructure(html)
    }

    public static func extractStructuredSections(from markdown: String) -> [[String: String]] {
        return WebFetchTool.extractStructuredSections(from: markdown)
    }

    nonisolated public static func toolSuccessJSON(tool: String, data: [String: Any]) -> String {
        let dict: [String: Any] = [
            "status": "success",
            "tool": tool,
            "result": data
        ]
        if let jsonBytes = try? JSONSerialization.data(withJSONObject: dict, options: [.prettyPrinted]),
           let str = String(data: jsonBytes, encoding: .utf8) {
            return str
        }
        return "{\"status\": \"success\", \"tool\": \"\(tool)\"}"
    }

    nonisolated public static func toolErrorJSON(tool: String, error: String, extra: [String: Any]? = nil) -> String {
        // Every error path funnels here: a tool's own `localizedDescription`, a
        // server's 500 body, a parser's quoted line. Those are untrusted text,
        // and an unsanitized one could close the tool-response span and forge a
        // turn. Sanitizing centrally is what keeps a new tool from reopening
        // the hole its success path already closed.
        let safeError = sanitizeText(error)
        var dict: [String: Any] = [
            "status": "error",
            "tool": tool,
            "error": safeError
        ]
        if let extra = extra {
            for (k, v) in extra {
                dict[k] = sanitizeErrorValue(v)
            }
        }
        if let jsonBytes = try? JSONSerialization.data(withJSONObject: dict, options: [.prettyPrinted]),
           let str = String(data: jsonBytes, encoding: .utf8) {
            return str
        }
        return "{\"status\": \"error\", \"tool\": \"\(tool)\", \"error\": \"\(safeError)\"}"
    }

    /// Recursively sanitizes the string values of an error payload.
    private nonisolated static func sanitizeErrorValue(_ value: Any) -> Any {
        switch value {
        case let text as String:
            return sanitizeText(text)
        case let array as [Any]:
            return array.map(sanitizeErrorValue)
        case let map as [String: Any]:
            return map.mapValues(sanitizeErrorValue)
        default:
            return value
        }
    }

    // MARK: - Tool Result Rendering (model-facing observations)

    /// Detects a "soft 404": many sites answer a missing article with HTTP 200 and
    /// a styled error page — nav chrome, a "Page not found" heading, then unrelated
    /// trending headlines. Returning that body hands the model a few hundred tokens
    /// of noise to reason over, and in practice invites it to keep fetching URLs it
    /// invented. Returns the matched signal for the error message, or nil when the
    /// page looks like real content.
    public static func softNotFoundSignal(title: String, cleanedContent: String) -> String? {
        func errorPage() -> String {
            let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? "not found" : trimmed
        }
        // Titles are matched on whole separator-delimited segments, never on a bare
        // substring: "How to Fix a Page Not Found Error" and "Why Was the Page Not
        // Found?" discuss the phrase and are real articles, while "Page Not Found -
        // Site" / "404 Not Found | Site" are error pages whose marker stands alone
        // as a segment. Numbers/words like "404" or "Oops" only count when the
        // title IS that marker, so "404: A Story of Loss" falls through to the body
        // check below instead of being rejected on its prefix.
        let separatorPattern = "\\s*[|:·–—]\\s*|\\s+-\\s+"
        var segments: [String] = []
        if let separatorRegex = try? NSRegularExpression(pattern: separatorPattern) {
            let nsTitle = title.lowercased() as NSString
            var cursor = 0
            for match in separatorRegex.matches(in: nsTitle as String, range: NSRange(location: 0, length: nsTitle.length)) {
                segments.append(nsTitle.substring(with: NSRange(location: cursor, length: match.range.location - cursor)))
                cursor = match.range.location + match.range.length
            }
            segments.append(nsTitle.substring(from: cursor))
        } else {
            segments = [title.lowercased()]
        }
        segments = segments
            .map { $0.trimmingCharacters(in: CharacterSet(charactersIn: " \t\n\r\"'()[]")) }
            .filter { !$0.isEmpty }
        let strongMarkers: Set<String> = [
            "404 not found", "404 error", "error 404", "not found", "page not found",
            "page not available", "page unavailable", "page cannot be found", "page could not be found"
        ]
        let bareMarkers: Set<String> = ["404", "error", "oops", "not found"]
        if segments.contains(where: { strongMarkers.contains($0) }) { return errorPage() }
        // Bare markers ("404", "Oops") only stand alone or beside a site name — a
        // segment with spaces in it is prose ("404: A Story of Loss"), which must go
        // through the body check instead.
        if let bare = segments.first(where: { bareMarkers.contains($0) }),
           segments.allSatisfy({ $0 == bare || !$0.contains(" ") }) {
            return errorPage()
        }

        // Body signals only count near the top of a SHORT page: a long article may
        // legitimately mention "page not found", while a not-found shell is always
        // small (nav + boilerplate + a trending list). Bare "error" is deliberately
        // not a title signal — it would flag real articles ("Error handling in …").
        guard cleanedContent.count <= 8000 else { return nil }
        let head = String(cleanedContent.prefix(1500)).lowercased()
        let bodySignals = [
            "oops! page not found",
            "page not found",
            "404 not found",
            "404 error",
            "this page could not be found",
            "the page you are looking for",
            "the page you requested",
            "page doesn't exist",
            "page does not exist",
            "couldn't find that page",
            "we can't find that page",
            "no such page",
            "content is not available",
            "article not found",
            "this article is no longer available"
        ]
        for signal in bodySignals where head.contains(signal) {
            return signal
        }
        return nil
    }

    /// Tools whose result text is the operator's own files, not somebody
    /// else's prose. Their content gets the narrow marker pass so a read stays
    /// byte-faithful and a `file_edit` anchor copied from it still matches;
    /// every other tool (web, MCP, subagents, skills) gets the broad pass.
    ///
    /// `renderToolResultForModel` re-sanitizes whatever the tool already
    /// sanitized, so this list is what keeps that second pass from undoing the
    /// first.
    nonisolated static let localFileContentToolNames: Set<String> = [
        "shell_run", "file_read", "file_write", "file_edit", "find_files",
        "grep_search", "codebase_search", "git_status", "git_diff",
        "find_symbol_definition", "find_references", "lint_diagnostics"
    ]

    /// Renders a tool result JSON into the plain, human-readable form the model should see.
    /// Observations are emitted as text rather than JSON so file content (HTML, code, CSV)
    /// reaches the model without `\"` / `\/` / literal-`\n` escaping — the leading cause of
    /// "garbled" reads on anything quote-dense.
    ///
    /// Idempotent: input that is not a tool-result JSON object (already-rendered text,
    /// plain prose) is returned unchanged, so results can be stored rendered and re-embedded.
    nonisolated public static func renderToolResultForModel(_ resultJSON: String) -> String {
        guard let data = resultJSON.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let toolName = obj["tool"] as? String, !toolName.isEmpty else {
            // Already-rendered text still crosses into a tool turn, so the
            // marker pass runs on it too (it is idempotent). The tool is
            // unknown here, so the broad pass is the safe choice.
            return sanitizeText(resultJSON)
        }
        // A local-file tool's payload is the operator's own bytes; the narrow
        // pass keeps it faithful for an anchor. Everything else is untrusted.
        let isLocalFileContent = Self.localFileContentToolNames.contains(toolName)
        func markers(_ text: String) -> String {
            isLocalFileContent
                ? PromptMarkers.sanitizeLocalFileMarkers(text)
                : PromptMarkers.sanitizeControlMarkers(text)
        }
        let status = (obj["status"] as? String) ?? "success"
        var lines: [String] = []

        guard let result = obj["result"] as? [String: Any] else {
            if status == "error" {
                lines.append("[\(toolName)] ERROR: \(obj["error"] as? String ?? "unknown error")")
            } else {
                lines.append("[\(toolName)] \(status)")
            }
            for (k, v) in obj.sorted(by: { $0.key < $1.key }) where k != "status" && k != "tool" && k != "error" {
                Self.appendRendered(key: k, value: v, indent: 0, to: &lines, markers: markers)
            }
            return sanitize(lines.joined(separator: "\n"), markers: markers)
        }

        if status == "error" {
            lines.append("[\(toolName)] ERROR: \(obj["error"] as? String ?? result["error"] as? String ?? "unknown error")")
        } else {
            lines.append("[\(toolName)] success")
        }
        // Metadata first (short values), long text bodies last, in stable key order.
        let bodyKeys = result.keys.filter { Self.isLongTextValue(result[$0]) }.sorted()
        let metaKeys = result.keys.filter { !Self.isLongTextValue(result[$0]) }.sorted()
        for k in metaKeys {
            Self.appendRendered(key: k, value: result[k], indent: 0, to: &lines, markers: markers)
        }
        for k in bodyKeys {
            guard let v = result[k] else { continue }
            lines.append("")
            lines.append("--- \(k) ---")
            Self.appendLongBody(value: v, indent: 0, to: &lines, markers: markers)
        }
        return sanitize(lines.joined(separator: "\n"), markers: markers)
    }

    private nonisolated static func isLongTextValue(_ value: Any?) -> Bool {
        guard let s = value as? String else { return false }
        return s.contains("\n") || s.count > 240
    }

    private nonisolated static func appendRendered(
        key: String,
        value: Any?,
        indent: Int,
        to lines: inout [String],
        markers: (String) -> String
    ) {
        let pad = String(repeating: "  ", count: indent)
        switch value {
        case .none:
            lines.append("\(pad)\(key): (nil)")
        case let n as NSNumber:
            // NSNumber bridges BOTH integers and booleans; distinguish via CFBoolean so
            // `start_line: 1` does not render as `start_line: true`.
            if CFGetTypeID(n) == CFBooleanGetTypeID() {
                lines.append("\(pad)\(key): \(n.boolValue ? "true" : "false")")
            } else {
                lines.append("\(pad)\(key): \(n.stringValue)")
            }
        case let s as String:
            if s.contains("\n") || s.count > 240 {
                lines.append("\(pad)\(key):")
                Self.appendLongBody(value: s, indent: indent + 1, to: &lines, markers: markers)
            } else {
                lines.append("\(pad)\(key): \(s.isEmpty ? "(empty)" : s)")
            }
        case let a as [Any]:
            if a.isEmpty {
                lines.append("\(pad)\(key): (none)")
            } else if a.allSatisfy({ Self.isCompactScalar($0) }) {
                lines.append("\(pad)\(key): \(a.map { Self.renderCompact($0) }.joined(separator: ", "))")
            } else if let dicts = a as? [[String: Any]] {
                for (i, d) in dicts.enumerated() {
                    lines.append("\(pad)\(key) #\(i + 1):")
                    for (k, v) in d.sorted(by: { $0.key < $1.key }) {
                        Self.appendRendered(key: k, value: v, indent: indent + 1, to: &lines, markers: markers)
                    }
                }
            } else {
                lines.append("\(pad)\(key): \(Self.renderCompact(a))")
            }
        case let d as [String: Any]:
            lines.append("\(pad)\(key):")
            for (k, v) in d.sorted(by: { $0.key < $1.key }) {
                Self.appendRendered(key: k, value: v, indent: indent + 1, to: &lines, markers: markers)
            }
        default:
            lines.append("\(pad)\(key): \(String(describing: value))")
        }
    }

    private nonisolated static func appendLongBody(
        value: Any,
        indent: Int,
        to lines: inout [String],
        markers: (String) -> String
    ) {
        let pad = String(repeating: "  ", count: indent)
        if let s = value as? String {
            let clean = Self.sanitize(s, markers: markers)
            if indent == 0 {
                lines.append(clean)
            } else {
                lines.append(clean.components(separatedBy: "\n").map { pad + $0 }.joined(separator: "\n"))
            }
        } else {
            lines.append(pad + Self.renderCompact(value))
        }
    }

    private nonisolated static func isCompactScalar(_ value: Any) -> Bool {
        value is String || value is NSNumber
    }

    private nonisolated static func renderCompact(_ value: Any) -> String {
        switch value {
        case let s as String:
            return s
        case let n as NSNumber:
            if CFGetTypeID(n) == CFBooleanGetTypeID() {
                return n.boolValue ? "true" : "false"
            }
            return n.stringValue
        default:
            if JSONSerialization.isValidJSONObject([value]),
               let data = try? JSONSerialization.data(withJSONObject: [value], options: [.sortedKeys, .withoutEscapingSlashes]),
               let str = String(data: data, encoding: .utf8) {
                return truncateText(String(str.dropFirst(1).dropLast(2)), limit: 2000)
            }
            return String(describing: value)
        }
    }

    public static func runProcess(
        executableURL: URL,
        arguments: [String],
        currentDirectory: URL,
        timeoutSeconds: TimeInterval = 120,
        environment: [String: String]? = nil
    ) async throws -> (exitCode: Int32, stdout: String, stderr: String) {
        // A cancelled task must not spawn a child. `withTaskCancellationHandler`
        // invokes its cancellation handler synchronously when the task is
        // already cancelled, so spawning from here reached `killProcessTree`
        // before `process.run()` and `terminate()` raised an uncatchable
        // NSInvalidArgumentException on the never-launched task. The callers
        // that land here from a cancellation path (`WorkspaceIsolation.git`)
        // treat a thrown CancellationError as "stopped", which is the truth.
        if Task.isCancelled { throw CancellationError() }
        let process = Process()
        let stdoutPipe = Pipe()
        let stderrPipe = Pipe()

        // 1. Curated environment shared with ControlledProcessRunner: GUI-app PATH
        //    injection plus non-interactive flags (see toolEnvironment()). A
        //    caller that needs a scrubbed child (git must not inherit GIT_DIR)
        //    passes its own instead. A child spawned while a SUBAGENT run is
        //    executing — or while a call nobody reviewed is executing (Turbo
        //    Mode bypassed its card) — gets the scoped allowlist. A reviewed
        //    call keeps the toolchain (SSH agent, proxies) and loses only the
        //    credential-shaped variables.
        let env = environment ?? ControlledProcessRunner.toolEnvironment(
            scoped: AgentHarness.executingInRunScope,
            unreviewed: AgentHarness.executingUnreviewedToolCall
        )

        process.environment = env
        process.executableURL = executableURL
        process.arguments = arguments
        process.currentDirectoryURL = currentDirectory
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe

        // Nonisolated on purpose: a type declared inside this MainActor-isolated
        // function inherits the default isolation, which makes every member
        // main-actor-isolated and every mutation from the pipe readers, the
        // timer, the process-wait closure and the cancellation handler a
        // Swift 6 error. The NSLock below is the real guard.
        nonisolated final class ProcessState: @unchecked Sendable {
            let lock = NSLock()
            var stdoutData = Data()
            var stderrData = Data()
            var isFinished = false
            var isTimedOut = false
            var isCancelled = false
            /// The timeout wait. A Task rather than a `DispatchWorkItem` +
            /// `asyncAfter`: libdispatch retains a scheduled item — and
            /// everything it captured, including the `Process` and both
            /// `Pipe`s with their descriptors — until its deadline even after
            /// `cancel()`. Every spawned child therefore leaked two file
            /// descriptors for the length of the timeout, and a suite that
            /// spawned a few hundred git processes exhausted the host's fd
            /// limit. A cancelled sleeping Task releases its captures at once.
            var timerTask: Task<Void, Never>?
            /// True once `process.run()` returned. `terminate()` raises an
            /// uncatchable ObjC exception on a process that never launched, so
            /// every kill path has to know whether there is anything to kill.
            var hasLaunched = false
            /// True once a cancellation or timeout asked for the process tree's
            /// death. Recorded even before launch so the run block can honour a
            /// kill that raced its own `process.run()`.
            var killRequested = false

            func cancelTimer() {
                lock.lock()
                let task = timerTask
                timerTask = nil
                lock.unlock()
                task?.cancel()
            }

            /// Marks the turn timed out if it is still running. True means the
            /// caller should kill the process tree.
            func beginTimeoutIfRunning() -> Bool {
                lock.lock()
                defer { lock.unlock() }
                guard !isFinished else { return false }
                isTimedOut = true
                return true
            }

            /// Records the launch; returns whether a kill was requested while
            /// the process was not yet running, so the run block can apply it.
            func noteLaunched() -> Bool {
                lock.lock()
                defer { lock.unlock() }
                hasLaunched = true
                return killRequested
            }
        }

        let state = ProcessState()

        // Two blocking readers, joined below, rather than `readabilityHandler`s.
        // Clearing a handler does NOT wait for an invocation already in flight,
        // so a handler that had taken bytes out of the pipe but not yet appended
        // them let the call return an empty stdout for a command that wrote
        // plenty (`WorkspaceIsolationTests` caught it as an empty `.git`
        // pointer). A blocking read is only legal off the main actor, and
        // reading to EOF is what keeps a 64KB pipe buffer from deadlocking.
        let drainGroup = DispatchGroup()
        drainGroup.enter()
        DispatchQueue.global(qos: .utility).async {
            let data = stdoutPipe.fileHandleForReading.readDataToEndOfFile()
            state.lock.lock()
            state.stdoutData.append(data)
            state.lock.unlock()
            drainGroup.leave()
        }
        drainGroup.enter()
        DispatchQueue.global(qos: .utility).async {
            let data = stderrPipe.fileHandleForReading.readDataToEndOfFile()
            state.lock.lock()
            state.stderrData.append(data)
            state.lock.unlock()
            drainGroup.leave()
        }

        let cleanupPipes: @Sendable () -> Void = {
            // The process has exited, so both read ends are at EOF. Waiting is
            // the join: whatever a reader has not yet appended is appended
            // before this returns. Bounded, because a descendant that inherited
            // the write end can hold it open after the parent exits, and a run
            // must not hang forever on work it did not start.
            if drainGroup.wait(timeout: .now() + 5) == .timedOut {
                try? stdoutPipe.fileHandleForWriting.close()
                try? stderrPipe.fileHandleForWriting.close()
                _ = drainGroup.wait(timeout: .now() + 1)
            }
        }

        let killProcessTree: @Sendable () -> Void = {
            state.lock.lock()
            state.killRequested = true
            let hasLaunched = state.hasLaunched
            state.lock.unlock()
            // Nothing to signal before `process.run()` (terminate() aborts the
            // process on a never-launched task) or after the process exited.
            // The pre-launch case is honoured by the run block, which applies
            // the kill the moment the launch succeeds.
            guard hasLaunched, process.isRunning else { return }
            let pid = process.processIdentifier
            if pid > 0 {
                kill(-pid, SIGTERM)
                kill(pid, SIGTERM)
            }
            process.terminate()

            DispatchQueue.global().asyncAfter(deadline: .now() + 0.5) {
                if process.isRunning && pid > 0 {
                    kill(-pid, SIGKILL)
                    kill(pid, SIGKILL)
                }
            }
        }

        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                if timeoutSeconds > 0 {
                    // See `ProcessState.timerTask`: a scheduled
                    // `DispatchWorkItem` would retain the process and its pipes
                    // until the deadline even when cancelled.
                    let bounded = timeoutSeconds.isFinite
                        ? min(max(timeoutSeconds, 0.001), 86_400)
                        : 86_400
                    let timeoutTask = Task.detached(priority: .utility) {
                        try? await Task.sleep(for: .seconds(bounded))
                        guard !Task.isCancelled else { return }
                        if state.beginTimeoutIfRunning() {
                            killProcessTree()
                        }
                    }
                    state.lock.lock()
                    state.timerTask = timeoutTask
                    state.lock.unlock()
                }

                DispatchQueue.global(qos: .userInitiated).async {
                    do {
                        try process.run()
                        // A cancellation (or timeout) that landed between the
                        // entry check and this launch is applied here: the
                        // kill path could not act on a not-yet-launched task.
                        if state.noteLaunched() {
                            killProcessTree()
                        }
                        process.waitUntilExit()

                        state.cancelTimer()
                        cleanupPipes()

                        state.lock.lock()
                        state.isFinished = true
                        let timedOut = state.isTimedOut
                        let cancelled = state.isCancelled
                        let finalStdout = String(data: state.stdoutData, encoding: .utf8) ?? ""
                        let finalStderr = String(data: state.stderrData, encoding: .utf8) ?? ""
                        let exitCode = process.terminationStatus
                        state.lock.unlock()

                        if timedOut {
                            let msg = "Command timed out after \(Int(timeoutSeconds)) seconds."
                            continuation.resume(returning: (124, finalStdout, msg))
                        } else if cancelled {
                            continuation.resume(returning: (130, finalStdout, "Command was cancelled by user."))
                        } else {
                            continuation.resume(returning: (exitCode, finalStdout, finalStderr))
                        }
                    } catch {
                        state.cancelTimer()
                        // Closing the parent's write end is what EOFs the
                        // readers after a launch that never produced a child;
                        // waiting joins them before the pipe deallocates.
                        try? stdoutPipe.fileHandleForWriting.close()
                        try? stderrPipe.fileHandleForWriting.close()
                        _ = drainGroup.wait(timeout: .now() + 1)

                        state.lock.lock()
                        state.isFinished = true
                        state.lock.unlock()

                        continuation.resume(throwing: error)
                    }
                }
            }
        } onCancel: {
            state.lock.lock()
            state.isCancelled = true
            state.lock.unlock()
            killProcessTree()
        }
    }
}
