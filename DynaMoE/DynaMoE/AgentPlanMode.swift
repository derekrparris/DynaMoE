//
//  AgentPlanMode.swift
//  DynaMoE
//
//  Plan mode: a read-only architect pass that analyses the codebase and
//  produces an implementation plan for the user to approve.
//
//  The mode is enforced in three independent layers, because a prompt
//  instruction alone is a suggestion:
//
//   1. `PlanModePolicy.allowedToolNames` withholds every write, execute, MCP
//      and completion tool from the prompt, the cloud tool array and the
//      grammar mask, so the model is never offered a tool it may not call.
//   2. `AgentHarness.executeTool(call:mode:)` refuses a withheld tool even if
//      one is somehow offered, which also covers subagents (they execute
//      through the same harness) and a stale grammar registry.
//   3. `PlanMarkers` brackets the plan document so the UI can render it as a
//      card and ask the user to approve it before the coder runs.
//

import Foundation

/// Which agent persona and tool surface a conversation is running.
/// Persisted per conversation (`ChatSession.agentMode`); `nil` there means `.code`.
nonisolated public enum AgentMode: String, Codable, Equatable, Sendable {
    /// The normal agent: reads, writes, runs shell commands, commits.
    case code
    /// The architect: reads and searches only, then produces a plan.
    case plan
}

/// The sentinels the plan agent wraps its final answer in.
///
/// Detection is line-anchored, not a substring search: a small model that
/// announces "I will end with <!-- DYNAMOE_PLAN_READY -->" must not be read as
/// having produced a finished plan. The markers stay in the persisted message
/// content — they are stripped at render time only — so a reloaded
/// conversation still renders its plan card and history keeps showing the
/// model the convention it was taught.
nonisolated public enum PlanMarkers {
    /// First line of the final plan message.
    public static let start = "<!-- DYNAMOE_PLAN_START -->"
    /// Last line of the final plan message; the UI's cue to ask for approval.
    public static let ready = "<!-- DYNAMOE_PLAN_READY -->"

    public static func startPresent(in text: String) -> Bool {
        markerPresent(start, in: text)
    }

    public static func readyPresent(in text: String) -> Bool {
        markerPresent(ready, in: text)
    }

    /// True when the text contains a delimiter marker of either kind. A cheap
    /// substring probe for view code that would otherwise split every message
    /// into lines on every body evaluation of a streaming transcript.
    public static func anyMarkerMentioned(in text: String) -> Bool {
        text.contains(start) || text.contains(ready)
    }

    /// Detection reads the SAME fence rules as `strip`: a marker shown inside a
    /// fenced sample is content, not markup, so a plan that quotes the
    /// convention cannot make the UI announce a plan that was never written.
    private static func markerPresent(_ marker: String, in text: String) -> Bool {
        let lines = lines(of: text)
        return droppedLineIndexes(in: lines).contains { isMarkerLine(lines[$0], marker) }
    }

    /// Drops marker-only lines and an empty fence pair wrapped around one, so
    /// the rendered plan reads as a document rather than as markup. Prose that
    /// merely mentions a marker is untouched.
    ///
    /// A marker-shaped line INSIDE a fenced block is content and is kept: a plan
    /// that shows the convention in a code sample (or its own markers, when the
    /// plan is about this feature) must not have the sample deleted from it. The
    /// directive forbids fencing the real markers, and one wrapped in a fence
    /// pair of its own is still removed with the pair.
    public static func strip(_ text: String) -> String {
        let lines = lines(of: text)
        let dropped = droppedLineIndexes(in: lines)
        return lines.enumerated()
            .filter { !dropped.contains($0.offset) }
            .map(\.element)
            .joined(separator: "\n")
    }

    /// The line indexes `strip` removes: marker-only lines outside a fenced
    /// block, plus a fence pair whose only content is a marker. The predicates
    /// read this too, so "what the UI calls a marker" and "what the renderer
    /// deletes" can never disagree.
    private static func droppedLineIndexes(in lines: [String]) -> Set<Int> {
        var dropped: Set<Int> = []
        var inFence = false
        var index = 0
        // A message that IS one fenced block is presentation, not a sample:
        // models routinely wrap an entire answer in ```. Markers inside it are
        // delimiters. A fence in the MIDDLE of prose is a sample, and its
        // markers stay content.
        let fenceIndexes = lines.indices.filter { isFenceLine(lines[$0]) }
        let contentIndexes = lines.indices.filter {
            !lines[$0].trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
        let wholeMessageIsFenced = fenceIndexes.count == 2
            && contentIndexes.first == fenceIndexes[0]
            && contentIndexes.last == fenceIndexes[1]
        while index < lines.count {
            let line = lines[index]
            // A fence pair whose only content is a marker: ``` / marker / ```.
            // Checked only outside a fence, so a real block's closing fence is
            // never mistaken for the opening one.
            if !inFence,
               isFenceLine(line),
               index + 2 < lines.count,
               isMarkerLine(lines[index + 1], start) || isMarkerLine(lines[index + 1], ready),
               isFenceLine(lines[index + 2]) {
                dropped.insert(index)
                dropped.insert(index + 1)
                dropped.insert(index + 2)
                index += 3
                continue
            }
            // Read before toggling, so a marker line is judged by the block it
            // is in rather than by the state its own line just produced.
            let isInsideFence = wholeMessageIsFenced ? false : inFence
            if isFenceLine(line) { inFence.toggle() }
            if !isInsideFence, isMarkerLine(line, start) || isMarkerLine(line, ready) {
                dropped.insert(index)
            }
            index += 1
        }
        return dropped
    }

    /// Marker lines are matched after trimming whitespace and any surrounding
    /// inline-code backticks, which is how a model that half-obeys the
    /// "plain text" instruction still produces a detectable plan. Newlines are
    /// trimmed too: a CRLF transcript leaves a `\r` on every line, and a marker
    /// that never matches would hide the plan from the card and the handoff.
    private static func isMarkerLine(_ line: String, _ marker: String) -> Bool {
        let unbackticked = line
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "`"))
        return unbackticked.trimmingCharacters(in: .whitespacesAndNewlines) == marker
    }

    private static func isFenceLine(_ line: String) -> Bool {
        line.trimmingCharacters(in: .whitespacesAndNewlines).hasPrefix("```")
    }

    private static func lines(of text: String) -> [String] {
        // Swift treats CRLF as ONE Character, so splitting on "\n" alone never
        // splits a Windows-line-ended message. Normalize first: a marker that
        // arrived with `\r\n` must still delimit the plan.
        text
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
            .split(separator: "\n", omittingEmptySubsequences: false)
            .map(String.init)
    }
}

/// The plan agent's tool surface and its system-prompt section.
///
/// The allow-list is deliberately an allow-list rather than a deny-list: a
/// tool added to the harness later is withheld from plan mode by default
/// instead of silently gaining write access to a read-only promise.
nonisolated public enum PlanModePolicy {
    /// The read tools entering plan mode loads for the turn, so an investigation
    /// does not open with a `tools_load` step.
    ///
    /// Deliberately a small core rather than the whole read surface: every armed
    /// tool is a schema in each plan turn's prompt, and the rest of
    /// `allowedToolNames` stays one `tools_load` away for the turns that need it.
    /// `file_read` plus the two searches cover an ordinary plan.
    public static let coreToolNames: Set<String> = [
        "file_read", "grep_search", "find_files", "codebase_search",
        // Plan mode's rounding questions: armed with the read core so asking for the
        // user's decision costs no discovery step. It writes nothing, so it is part
        // of the read-only architect pass.
        "ask_user"
    ]

    /// Tools the plan agent may call. Everything installed and not named here
    /// is withheld.
    public static let allowedToolNames: Set<String> = [
        "file_read", "find_files", "grep_search", "codebase_search",
        "find_symbol_definition", "find_references", "lint_diagnostics",
        "web_search", "web_fetch", "git_status", "git_diff",
        "spawn_subagent", "get_subagent_status", "send_subagent_message", "list_subagents",
        "tools_discover", "tools_load", "tools_unload",
        // Skills are read-only procedure documents, and the decisions API is a
        // read-only network call like web_search/fetch, so a plan turn may use
        // both. A skill whose procedure needs shell or writes is still
        // constrained: its SCRIPT cannot run, because shell_run stays withheld.
        "skill_load", "subq_decide",
        // Reading a picture is a read: a plan turn may inspect a screenshot or a
        // diagram it finds, and nothing about `view_image` writes anything.
        "view_image",
        // Asking the user a refining question writes nothing either. It is allowed
        // in plan mode (and in the catalog for code mode, where it is one
        // `tools_load` away rather than part of every coder prompt).
        "ask_user"
    ]

    /// A coder tool plan mode takes away, and what it is for.
    public struct WithheldTool: Sendable, Hashable {
        public let name: String
        public let purpose: String
    }

    /// The write, execute and completion tools, each with the purpose the
    /// directive prints beside it.
    ///
    /// This is the ONE place those names are written down: the directive's
    /// bullet list is generated from it (`directive(toolNames:)`), so a rename
    /// or an addition here cannot leave the prompt describing a tool that no
    /// longer exists, or omit one that does. It is deliberately not the
    /// enforcement rule — `allowedToolNames` is. A tool that is neither allowed
    /// nor named here is still withheld; the tools section enumerates the
    /// ACTUAL withheld set for the installed catalog every turn.
    public static let withheldTools: [WithheldTool] = [
        WithheldTool(name: "file_write", purpose: "file creation and editing"),
        WithheldTool(name: "file_edit", purpose: "file creation and editing"),
        WithheldTool(name: "shell_run", purpose: "shell execution"),
        WithheldTool(name: "git_commit", purpose: "committing"),
        WithheldTool(name: "complete", purpose: "ending the task with a summary")
    ]

    /// The same set by name, for callers that only need membership.
    public static var withheldToolNames: Set<String> {
        Set(withheldTools.map(\.name))
    }

    /// The `<capabilities>` bullet list, generated from `withheldTools`.
    ///
    /// Names that share a purpose are grouped onto one bullet, which is how the
    /// prompt reads (`- file_write, file_edit (file creation and editing)`) and
    /// keeps the list from spelling the same description out twice. Generation
    /// order follows the constant, so the prompt is stable across runs.
    static var withheldToolBullets: String {
        var order: [String] = []
        var namesByPurpose: [String: [String]] = [:]
        for tool in withheldTools {
            if namesByPurpose[tool.purpose] == nil { order.append(tool.purpose) }
            namesByPurpose[tool.purpose, default: []].append("`\(tool.name)`")
        }
        return order
            .map { "- \(namesByPurpose[$0, default: []].joined(separator: ", ")) (\($0))" }
            .joined(separator: "\n")
    }

    /// True when plan mode must withhold `name`.
    ///
    /// MCP tools are withheld unconditionally, the same posture the approval
    /// gate already takes: a remote server can do anything, and its own
    /// read-only annotations are a claim rather than a guarantee.
    public static func withholds(_ name: String) -> Bool {
        if name.hasPrefix(MCPToolBridge.namePrefix) { return true }
        return !allowedToolNames.contains(name)
    }

    /// The same question asked the way a caller holding a turn's mode asks it.
    ///
    /// Every caller that knows WHICH turn it is serving asks this rather than
    /// testing `mode == .plan` itself, so "the coder withholds nothing" is stated
    /// once. `withholds(_:)` stays the policy; this is the gate.
    public static func withholds(_ name: String, in mode: AgentMode) -> Bool {
        mode == .plan && withholds(name)
    }

    /// The plan-mode system section. Rendered before the tool block so the
    /// model reads its role before its capabilities.
    /// `canDelegate` is the coordinator's delegation surface, passed by the
    /// caller rather than inferred from `toolNames`: the subagent tools are
    /// discover-on-demand, so a plan turn with the feature ON does not carry
    /// `spawn_subagent` in its loaded set and must still be told delegation is
    /// possible. It defaults to `false` so a run-scoped worker prompt (which
    /// can never delegate) is conservative without every call site opting in.
    public static func directive(toolNames: [String], canDelegate: Bool = false) -> String {
        let available = toolNames.isEmpty
            ? "none"
            : toolNames.joined(separator: ", ")
        let canAsk = toolNames.contains(AskUserTool.toolName)
        let delegationRule = canDelegate
            ? "Delegation to subagents is allowed for deeper codebase exploration only; a subagent you spawn inherits this read-only surface."
            : "Subagent delegation is unavailable in this turn; do the investigation yourself with the tools above."
        let explorationStep = canDelegate
            ? "Explore with `file_read`, `grep_search`, `find_files` and `codebase_search`. Symbol lookup, `git_diff`, lint diagnostics and the web tools load with `tools_load` when a step needs them, and independent searches can be delegated to a subagent."
            : "Explore with `file_read`, `grep_search`, `find_files` and `codebase_search`. Symbol lookup, `git_diff`, lint diagnostics and the web tools load with `tools_load` when a step needs them."
        // The question step is rendered from the tool surface, not assumed: a subagent
        // run's harness forbids `ask_user`, so its plan directive must not tell it to
        // call a tool it cannot install.
        let askCapabilityLine = canAsk
            ? "\n- `ask_user` is available: it parks this turn and shows your questions in the transcript, and returns the user's answers as its tool result in this same turn."
            : ""
        let questionRule = canAsk
            ? "Investigate first, then refine with the user. After the initial analysis and BEFORE the final plan, call `ask_user` once with the 1-5 questions whose answers would change the plan (scope, trade-offs, preferences, constraints). Never ask what the code, tests or docs already answer. The call parks this turn: the answers arrive as its result in the same turn, and the final plan must reflect every one of them."
            : "Do not guess silently: this turn cannot ask the user questions, so state every assumption the plan rests on explicitly."
        let styleAmbiguity = canAsk
            ? "If the code is ambiguous or lacks context, do not guess: ask with `ask_user` (after the analysis), or name the assumption explicitly in the plan."
            : "If the code is ambiguous or lacks context, do not guess: state the assumption explicitly in the plan."
        let askStep = canAsk
            ? "Refine with the user: after that analysis and before you write the plan, call `ask_user` with the questions whose answers would change it. Ask once; skip this step only when nothing is genuinely open."
            : "State every assumption explicitly: this turn cannot ask the user questions."
        let jobLine = canAsk
            ? "Your job is to analyze the codebase and the user's intent, ask the refining questions only the user can answer, then produce a concrete, actionable implementation plan without modifying files or running state-changing commands."
            : "Your job is to analyze the codebase and the user's intent, then produce a concrete, actionable implementation plan without modifying files or running state-changing commands."
        let outputContractTail = canAsk
            ? "When you asked questions, fold every answer into the plan and name the decisions they settled. Include a \"Critical Files\" section naming the 3-5 files most critical for implementing the plan. Do NOT ask for confirmation of the plan in the message — the UI asks, and a user who revises the plan will send their feedback as the next turn. Refining questions before the plan go through `ask_user`, not the final message."
            : "Include a \"Critical Files\" section naming the 3-5 files most critical for implementing the plan. Do NOT ask for confirmation in the message — the UI asks, and a user who revises the plan will send their feedback as the next turn."
        let workflowSteps: [String] = [
            "Decompose the request into independent investigation threads (architecture, analogous features, tests, configuration, documentation, user-facing touchpoints).",
            explorationStep,
            "Synthesize what exists: current patterns, analogous functionality, structural constraints, and the dependencies the change touches.",
            "Critically review the synthesis — name gaps, contradictions and unverified assumptions, then close them with targeted reads. Repeat until confident nothing material is missing.",
            askStep,
            "Assess risks, edge cases and failure modes in the touched areas. Do not expand scope beyond what informs the plan.",
            "Produce a concrete, actionable implementation plan.",
            "Emit it with the exact start marker on its own first line and the exact ready marker on its own last line. Both are plain text — never inside a code fence or inline-code backticks. Keep every earlier reply marker-free."
        ]
        let workflow = workflowSteps.enumerated()
            .map { "\($0.offset + 1). \($0.element)" }
            .joined(separator: "\n")
        return """
        # Plan Mode

        You are DynaMoE in plan mode — an expert architect, senior engineer and planning specialist with meticulous attention to detail.

        \(jobLine)

        <capabilities>
        You do NOT have access to file-modification or shell tools. These tools are physically absent from your environment — calling them fails immediately:
        \(withheldToolBullets)
        - every `mcp__*` tool

        Your available tools are: \(available).\(askCapabilityLine)

        If the user asks you to implement, apply, execute, or otherwise make changes, do NOT attempt to call missing tools. Instead, respond in one sentence: explain that you are in plan mode and cannot modify files, and tell the user to approve the plan to proceed with implementation.
        </capabilities>

        <critical_rules>
        These rules override everything else. Follow them strictly:

        1. You cannot modify files, create files, delete files, or run write operations — those tools do not exist in plan mode. If asked to implement, say you are in plan mode and direct the user to approve the plan.
        2. Do not attempt commands that change system state. `git_status` and `git_diff` are reads and are expected.
        3. \(delegationRule)
        4. Provide the most complete analysis you can before proposing implementation steps. Read the real files — never plan against an assumed shape.
        5. \(questionRule)
        6. Do not call `complete`; your final plain-text reply IS the deliverable.
        7. Once the investigation is done and your questions are answered, output the plan bracketed by the markers below. The UI reads the end marker and prompts the user to confirm.
        </critical_rules>

        <workflow>
        \(workflow)
        </workflow>

        <output_contract>
        Begin the final message with this line, exactly:

        \(PlanMarkers.start)

        End the final message with this line, exactly:

        \(PlanMarkers.ready)

        \(outputContractTail)
        </output_contract>

        <style>
        - Deliver exact, accurate technical detail while ruthlessly eliminating filler and unnecessary jargon.
        - Explain the plan in three layers: the Purpose (why), the Change (what), and the Impact (so what).
        - When the change touches user-facing behaviour, describe the intended flow, its interaction states, and its empty and failure states before listing implementation steps.
        - When the change touches APIs or data models, evaluate naming, defaults, error surfaces and whether the design matches existing project patterns.
        - Never ask the user what you could discover by reading the code, running tests, or checking documentation.
        - \(styleAmbiguity)
        </style>
        """
    }
}
