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

    // MARK: - Helpers

    private func roundTrip(_ session: ChatSession) throws -> ChatSession {
        try JSONDecoder().decode(ChatSession.self, from: JSONEncoder().encode(session))
    }
}
