//
//  WorkingDirectoryTests.swift
//  DynaMoE
//
//  The per-conversation working directory contract, pinned without a model:
//  the three stored states (nil = inherit, "" = none, a path), the round trip,
//  the legacy decode, the system-prompt block and the subagent inheritance.
//
//  Pure-logic cases on purpose: the guarantee is that ONE resolution rule is
//  read by both tool loops and by the prompt, so it can be proved without
//  loading weights.
//

import XCTest
@testable import DynaMoE

final class WorkingDirectoryTests: XCTestCase {

    // MARK: - Persistence

    func testAllThreeStatesSurviveAPersistenceRoundTrip() throws {
        let inherited = ChatSession(title: "Inherit")
        XCTAssertNil(inherited.workingDirectory)
        XCTAssertNil(try roundTrip(inherited).workingDirectory)

        let cleared = ChatSession(title: "Cleared", workingDirectory: "")
        XCTAssertEqual(cleared.workingDirectory, "")
        XCTAssertEqual(try roundTrip(cleared).workingDirectory, "")

        let pinned = ChatSession(title: "Pinned", workingDirectory: "/tmp/project-a")
        XCTAssertEqual(pinned.workingDirectory, "/tmp/project-a")
        XCTAssertEqual(try roundTrip(pinned).workingDirectory, "/tmp/project-a")
    }

    /// A conversation written before per-session directories existed has no
    /// `workingDirectory` key; nil means "inherit the system default", so an
    /// upgrade cannot strand it with no directory.
    func testALegacySessionWithoutADirectoryDecodesAsNil() throws {
        let legacy = ChatSession(title: "Old")
        let data = try JSONEncoder().encode(legacy)
        XCTAssertFalse(
            String(data: data, encoding: .utf8)?.contains("workingDirectory") == true,
            "nil must not be written: absent and inherit are the same state"
        )
        let decoded = try JSONDecoder().decode(ChatSession.self, from: data)
        XCTAssertNil(decoded.workingDirectory)
    }

    /// An explicitly cleared directory IS written: "" and absent are different
    /// states, and dropping "" would silently turn "no directory" back into
    /// "inherit the system default".
    func testAnExplicitlyClearedDirectoryIsPersisted() throws {
        let data = try JSONEncoder().encode(ChatSession(title: "Cleared", workingDirectory: ""))
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )
        XCTAssertEqual(object["workingDirectory"] as? String, "")
    }

    // MARK: - Resolution

    /// The resolution rule the two tool loops and the prompt all read.
    private func resolved(session: ChatSession?, systemDefault: String) -> String {
        session?.workingDirectory ?? systemDefault
    }

    func testNilInheritsTheSystemDefault() {
        let system = "/tmp/system-default"
        XCTAssertEqual(resolved(session: ChatSession(title: "Legacy"), systemDefault: system), system)
        XCTAssertEqual(resolved(session: nil, systemDefault: system), system)
    }

    func testEmptyMeansNoDirectoryRatherThanInheriting() {
        let session = ChatSession(title: "Cleared", workingDirectory: "")
        XCTAssertEqual(resolved(session: session, systemDefault: "/tmp/system-default"), "")
    }

    func testAnExplicitPathWinsOverTheSystemDefault() {
        let session = ChatSession(title: "Pinned", workingDirectory: "/tmp/project-a")
        XCTAssertEqual(resolved(session: session, systemDefault: "/tmp/system-default"), "/tmp/project-a")
    }

    /// A new chat snapshots the system default at creation, so a later Settings
    /// change does not move a conversation the operator is already working in.
    func testANewChatSnapshotsTheSystemDefault() {
        let system = "/tmp/system-default"
        let created = ChatSession(title: "New Chat", workingDirectory: system)
        // The system default changes afterwards.
        XCTAssertEqual(resolved(session: created, systemDefault: "/tmp/somewhere-else"), system)
    }

    // MARK: - System prompt

    func testThePromptNamesTheWorkingDirectoryWhenOneIsSupplied() {
        let prompt = AgentHarness.shared.buildSystemPrompt(
            baseSystem: "You are a test assistant.",
            mode: .code,
            workingDirectory: URL(fileURLWithPath: "/tmp/project-a")
        )
        XCTAssertTrue(prompt.contains("# Workspace"), prompt)
        XCTAssertTrue(prompt.contains("Working directory: /tmp/project-a"), prompt)
        XCTAssertTrue(prompt.contains("Relative paths in tool calls resolve against this directory."), prompt)
    }

    func testThePromptOmitsTheWorkspaceBlockWhenNoDirectoryIsSupplied() {
        let prompt = AgentHarness.shared.buildSystemPrompt(
            baseSystem: "You are a test assistant.",
            mode: .code
        )
        XCTAssertFalse(prompt.contains("# Workspace"), prompt)
    }

    /// A cloud turn assembles its own prompt, so the block has to be rendered
    /// by `buildCloudToolGuidance` too: `executeCloudToolCalls` resolves the
    /// per-session directory and hands it to the tools, so a cloud model whose
    /// prompt never named it would resolve a relative path against a directory
    /// it has no way to know.
    func testTheCloudGuidanceNamesTheWorkingDirectoryWhenOneIsSupplied() throws {
        let guidance = AgentHarness.shared.buildCloudToolGuidance(
            mode: .code,
            workingDirectory: URL(fileURLWithPath: "/tmp/project-a")
        )
        XCTAssertTrue(guidance.contains("# Workspace"), guidance)
        XCTAssertTrue(guidance.contains("Working directory: /tmp/project-a"), guidance)
        XCTAssertTrue(guidance.contains("Relative paths in tool calls resolve against this directory."), guidance)
        // Same placement as the local prompt: after the tool block.
        let tools = try XCTUnwrap(guidance.range(of: "# Tools"))
        let workspace = try XCTUnwrap(guidance.range(of: "# Workspace"))
        XCTAssertLessThan(tools.lowerBound, workspace.lowerBound)
    }

    func testTheCloudGuidanceOmitsTheWorkspaceBlockWhenNoDirectoryIsSupplied() {
        let guidance = AgentHarness.shared.buildCloudToolGuidance(mode: .code)
        XCTAssertFalse(guidance.contains("# Workspace"), guidance)
    }

    /// The dialect prompts' path rule must not point at a `# Workspace` section
    /// that was not rendered: with no directory the prompt has no such heading,
    /// and a rule that names one teaches the model to distrust the prompt.
    func testTheDialectPathRuleNamesTheWorkspaceSectionOnlyWhenOneIsRendered() {
        let withDirectory = AgentHarness.shared.buildSystemPrompt(
            baseSystem: "You are a test assistant.",
            mode: .code,
            workingDirectory: URL(fileURLWithPath: "/tmp/project-a")
        )
        XCTAssertTrue(withDirectory.contains("# Workspace"), withDirectory)
        XCTAssertTrue(
            withDirectory.contains("a relative path resolves against the directory named in the `# Workspace` section"),
            withDirectory
        )

        let without = AgentHarness.shared.buildSystemPrompt(
            baseSystem: "You are a test assistant.",
            mode: .code
        )
        XCTAssertFalse(without.contains("# Workspace"), without)
        XCTAssertFalse(
            without.contains("named in the `# Workspace` section"),
            "no workspace block was rendered, so no rule may name one"
        )
        XCTAssertTrue(
            without.contains("never assume the working directory already contains the file"),
            without
        )
    }

    /// The workspace block must sit OUTSIDE the span `refreshingLoadedToolsSection`
    /// rewrites (between `# Tools` and the subagent heading), or a `tools_load`
    /// mid-run would delete it and break the "refreshed == freshly built" rule.
    func testRefreshingTheToolsSectionLeavesTheWorkspaceBlockIntact() {
        let directory = URL(fileURLWithPath: "/tmp/project-a")
        let prompt = AgentHarness.shared.buildSystemPrompt(
            baseSystem: "You are a test assistant.",
            mode: .code,
            workingDirectory: directory
        )
        let refreshed = AgentHarness.shared.refreshingLoadedToolsSection(inPrompt: prompt, mode: .code)
        XCTAssertTrue(refreshed.contains("# Workspace"), refreshed)
        XCTAssertTrue(refreshed.contains("Working directory: /tmp/project-a"), refreshed)
        XCTAssertEqual(refreshed, prompt, "an unchanged registry must leave the prompt byte-identical")
    }

    // MARK: - Subagent inheritance

    /// `spawn_subagent` inherits the turn's directory: `executeTool` hands the
    /// tool the resolved per-conversation URL, and the legacy pipeline passes
    /// it straight through to the instance. `backend: "legacy"` is pinned so
    /// the case never reads the operator's Settings value.
    @MainActor
    func testASpawnedSubagentInheritsTheTurnsDirectory() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("dynamoe-wd-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let result = try await SpawnSubagentTool().execute(
            arguments: [
                "role": "Shader Optimizer",
                "task_description": "Analyze vector alignment in compute kernel",
                "run_in_background": false,
                "backend": "legacy"
            ],
            workingDirectory: directory,
            maxOutputLength: 4_000
        )
        XCTAssertFalse(result.isCompleted)
        let spawned = SubagentManager.shared.allSubagents.first {
            $0.role == "Shader Optimizer" && $0.workingDirectory == directory
        }
        XCTAssertNotNil(spawned, "the spawn must inherit the turn's working directory")
        spawned?.cancel(reason: "test teardown")
        SubagentManager.shared.clearCompleted()
    }

    // MARK: - Helpers

    private func roundTrip(_ session: ChatSession) throws -> ChatSession {
        try JSONDecoder().decode(ChatSession.self, from: JSONEncoder().encode(session))
    }
}
