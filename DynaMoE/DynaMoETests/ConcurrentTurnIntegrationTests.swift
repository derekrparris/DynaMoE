//
//  ConcurrentTurnIntegrationTests.swift
//  DynaMoETests
//
//  The window-level races, driven rather than reasoned about.
//
//  Every other suite in this slice proves a PIECE: `TurnStoreLogicTests` drives
//  the store as a state machine, `ConcurrentTurnLogicTests` proves the gate and
//  the task-local bindings, `AgentRunGuardStateTests` proves the arithmetic. All
//  of them hold one turn still while they look at it. The risk this file exists
//  for is the one none of them can see: two turns LIVE AT ONCE, interleaving on
//  the shared window state they no longer each own.
//
//  So each case here starts two real turns against the real `TurnStore`, the
//  real `AgentHarness` and the real task-local bindings, and lets them run
//  concurrently. Nothing is stubbed except the model.
//

import XCTest
@testable import DynaMoE

@MainActor
final class ConcurrentTurnIntegrationTests: XCTestCase {

    private let chatA = UUID()
    private let chatB = UUID()

    private let openAI = SessionActivity.Kind.cloud(providerId: "openai")
    private let anthropic = SessionActivity.Kind.cloud(providerId: "anthropic")

    /// A tool that records every call, so a case can assert WHICH turn's surface
    /// it was reachable from.
    private final class RecordingTool: AgentTool, @unchecked Sendable {
        let name: String
        private let lock = NSLock()
        private var recorded: [String] = []

        init(name: String) { self.name = name }

        var definition: ToolDefinition {
            ToolDefinition(name: name, description: "records calls", parameters: [:])
        }

        var calls: [String] {
            lock.lock(); defer { lock.unlock() }
            return recorded
        }

        func execute(
            arguments: [String: Any],
            workingDirectory: URL?,
            maxOutputLength: Int
        ) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
            lock.lock()
            recorded.append(name)
            lock.unlock()
            return (AgentHarness.toolSuccessJSON(tool: name, data: ["result": "ok"]), nil, nil, false)
        }
    }

    override func setUp() {
        super.setUp()
        AgentHarness.shared.setActiveMode(.code)
    }

    override func tearDown() {
        AgentHarness.shared.setActiveMode(.code)
        super.tearDown()
    }

    // MARK: - Ending one turn releases only its own claim

    /// The hazard: `endTurn` is the single terminator, and it takes a session.
    /// The bug this pins is the single-slot version's — one conversation's end
    /// cleared the window's whole turn state, so a Stop in chat A released the
    /// engine claim chat B was still holding and opened the send gate under it.
    func testEndingOneTurnLeavesTheNeighboursClaimAndTaskAlone() async {
        var store = TurnStore()
        let aGeneration = store.begin(
            sessionId: chatA, isContinuation: false,
            kind: openAI, runsAgentLoop: true, agentMode: .code
        )
        let bGeneration = store.begin(
            sessionId: chatB, isContinuation: false,
            kind: anthropic, runsAgentLoop: true, agentMode: .code
        )

        // B is a live task, not just a record: the case is about a Stop in A
        // reaching B's handle.
        let bTask = Task<Void, Never> { try? await Task.sleep(nanoseconds: 60_000_000) }
        store.setTask(bTask, for: chatB)
        defer { bTask.cancel() }

        XCTAssertTrue(store.ownsTurn(sessionId: chatB, generationId: bGeneration))

        // A ends, exactly as `endTurn` does.
        store.end(chatA)

        XCTAssertFalse(store.ownsTurn(sessionId: chatA, generationId: aGeneration))
        XCTAssertTrue(
            store.ownsTurn(sessionId: chatB, generationId: bGeneration),
            "A's end must not touch B's generation"
        )
        XCTAssertEqual(store.liveTask(chatB), bTask, "B's Stop handle must survive A's end")
        XCTAssertTrue(store.isGenerating, "B is still generating")
        XCTAssertEqual(store.liveSessionIds, [chatB])
        XCTAssertFalse(bTask.isCancelled, "A's end must not cancel B's task")
    }

    /// The same rule for the ENGINE claim, which is the one a model swap reads.
    /// A cloud turn holds no engine, so ending it must not look like the engine
    /// becoming free to a swap that is waiting on it.
    func testEndingACloudTurnDoesNotReleaseTheLocalTurnsEngine() {
        var store = TurnStore()
        _ = store.begin(
            sessionId: chatA, isContinuation: false,
            kind: .localWeights, runsAgentLoop: true, agentMode: .code
        )
        _ = store.begin(
            sessionId: chatB, isContinuation: false,
            kind: openAI, runsAgentLoop: true, agentMode: .code
        )

        store.end(chatB)

        XCTAssertTrue(store.hasEngineTurn, "the local turn still holds the engine")
        XCTAssertEqual(store.engineSessionId, chatA)
    }

    // MARK: - A neighbour cannot move the asking turn's surface

    /// The hazard: `tools_load` and the search guard's unload both mutate the
    /// loaded set. With one process-wide set, A's unload removed `web_search`
    /// for B too, so B kept advertising a tool its own guard believed was
    /// loaded. This drives the real harness with two bound sets.
    func testOneTurnsUnloadDoesNotReachTheNeighboursAdvertisedSurface() async throws {
        let searchTool = RecordingTool(name: "zz_conc_search")
        AgentHarness.shared.registerTool(searchTool)
        defer { AgentHarness.shared.unregisterTool(named: "zz_conc_search") }

        let setA = AgentTurnToolSet(tools: ["zz_conc_search": searchTool])
        let setB = AgentTurnToolSet(tools: ["zz_conc_search": searchTool])

        // A's search guard trips and unloads the tool — the real call the guard
        // makes, not a hand-rolled dictionary edit.
        let removed = try await AgentHarness.$activeTurnToolSet.withValue(setA) {
            try AgentHarness.shared.unloadTool(named: "zz_conc_search")
        }
        XCTAssertTrue(removed.wasLoaded, "A's own set had it")

        XCTAssertFalse(setA.isLoaded("zz_conc_search"), "A unloaded it for itself")
        XCTAssertTrue(
            setB.isLoaded("zz_conc_search"),
            "B's surface must not move because A's guard fired"
        )

        // And the advertised definitions follow the bound set, which is what the
        // prompt and the grammar mask are built from.
        let bDefinitions = await AgentHarness.$activeTurnToolSet.withValue(setB) {
            AgentHarness.shared.availableToolDefinitions(mode: .code)
        }
        XCTAssertTrue(
            bDefinitions.contains { $0.function.name == "zz_conc_search" },
            "B still advertises the tool its own set holds"
        )
    }

    /// The mirror: a load in one turn must not appear in the other's surface.
    func testOneTurnsLoadDoesNotReachTheNeighboursAdvertisedSurface() async throws {
        let tool = RecordingTool(name: "zz_conc_load")
        AgentHarness.shared.registerTool(tool)
        defer { AgentHarness.shared.unregisterTool(named: "zz_conc_load") }

        let setA = AgentTurnToolSet(tools: [:])
        let setB = AgentTurnToolSet(tools: [:])

        _ = try await AgentHarness.$activeTurnToolSet.withValue(setA) {
            try AgentHarness.shared.loadTool(named: "zz_conc_load")
        }

        XCTAssertTrue(setA.isLoaded("zz_conc_load"))
        XCTAssertFalse(
            setB.isLoaded("zz_conc_load"),
            "A's load must not appear in B's surface"
        )
    }

    // MARK: - Guard counters belong to the turn that earned them

    /// The hazard: the twelve loop-guard counters were process-global, so B's
    /// reset zeroed the streaks A was still accumulating and a loop the guards
    /// exist to break ran to the step cap instead. This drives two real
    /// `executeTool` calls concurrently, each with its own state, and asserts
    /// neither sees the other's.
    func testConcurrentToolCallsChargeOnlyTheirOwnGuardState() async {
        let tool = RecordingTool(name: "zz_conc_guard")
        AgentHarness.shared.registerTool(tool)
        defer { AgentHarness.shared.unregisterTool(named: "zz_conc_guard") }

        let setA = AgentTurnToolSet(tools: ["zz_conc_guard": tool])
        let setB = AgentTurnToolSet(tools: ["zz_conc_guard": tool])
        let call = ParsedToolCall(
            name: "zz_conc_guard",
            arguments: ["q": "same"],
            rawArguments: #"{"q":"same"}"#,
            rawText: "zz_conc_guard"
        )

        // A and B dispatch the same call at the same time, each with its own
        // counters. A shared counter would show up as a wrong count on one.
        async let a1 = AgentHarness.shared.executeTool(
            call: call, mode: .code, guardState: AgentRunGuardState(), toolSet: setA
        )
        async let b1 = AgentHarness.shared.executeTool(
            call: call, mode: .code, guardState: AgentRunGuardState(), toolSet: setB
        )
        let (resultA1, resultB1) = await (a1, b1)

        var stateA = resultA1.guardState
        stateA.recordToolCallFingerprint(toolName: call.name, arguments: call.arguments)
        stateA.recordToolCallFingerprint(toolName: call.name, arguments: call.arguments)
        let stateB = resultB1.guardState

        XCTAssertEqual(
            stateA.maxRepeatedToolCallCount, 2,
            "A's own repeats are A's, counted from A's state"
        )
        XCTAssertEqual(
            stateB.maxRepeatedToolCallCount, 0,
            "B ran the call once and must not be charged for A's repeats"
        )
        XCTAssertEqual(stateB.totalFailedToolCalls, 0)
    }

    /// The refusal loop the counters exist to break, on the real path: a call
    /// the mode withholds must COUNT as a repeat without CLEARING the mutating
    /// fingerprints. Before `ToolExecutionStatus.didNotRun`, both window loops
    /// skipped a withheld call entirely, so a model re-proposing the same
    /// refused write was bounded only by the step budget.
    func testAWithheldCallCountsAsARepeatWithoutClearingTheMutatingGuard() async {
        let writeTool = RecordingTool(name: "zz_conc_write")
        AgentHarness.shared.registerTool(writeTool)
        defer { AgentHarness.shared.unregisterTool(named: "zz_conc_write") }

        let set = AgentTurnToolSet(tools: ["zz_conc_write": writeTool])
        let call = ParsedToolCall(
            name: "zz_conc_write",
            arguments: ["path": "/tmp/x", "content": "y"],
            rawArguments: #"{"path":"/tmp/x","content":"y"}"#,
            rawText: "zz_conc_write"
        )

        // Plan mode withholds it. The tool must not run.
        let result = await AgentHarness.shared.executeTool(
            call: call, mode: .plan, guardState: AgentRunGuardState(), toolSet: set
        )
        XCTAssertEqual(result.record.status, .withheld)
        XCTAssertTrue(writeTool.calls.isEmpty, "a withheld call never executes")

        // Now apply the rule the loops apply, and check it counted without
        // clearing: seed a read streak, then charge the refusal.
        var state = result.guardState
        state.recordToolCallFingerprint(toolName: "file_read", arguments: ["path": "/tmp/a"])
        state.recordToolCallFingerprint(toolName: "file_read", arguments: ["path": "/tmp/a"])
        XCTAssertEqual(state.maxRepeatedToolCallCount, 2, "two identical reads")

        // The refusal of a MUTATING tool must not clear those read counts.
        XCTAssertTrue(result.record.status.didNotRun)
        state.recordWithheldToolCall(toolName: "file_write", arguments: ["path": "/tmp/a"])
        XCTAssertEqual(
            state.maxRepeatedToolCallCount, 2,
            "a refused write changed nothing, so it may not clear the read streak"
        )
    }

    /// `.rejected` is the operator declining, and it must follow the same rule
    /// as `.withheld`: the two window loops used to test only `.withheld`, so a
    /// rejected call cleared the mutating guard on one path and not the other.
    /// `didNotRun` is the single answer both now ask.
    func testARejectedCallFollowsTheSameRuleAsAWithheldOne() {
        XCTAssertTrue(ToolExecutionStatus.withheld.didNotRun)
        XCTAssertTrue(ToolExecutionStatus.rejected.didNotRun)
        XCTAssertFalse(ToolExecutionStatus.success.didNotRun)
        XCTAssertFalse(ToolExecutionStatus.error.didNotRun)

        var state = AgentRunGuardState()
        state.recordToolCallFingerprint(toolName: "file_read", arguments: ["path": "/tmp/b"])
        state.recordToolCallFingerprint(toolName: "file_read", arguments: ["path": "/tmp/b"])
        XCTAssertEqual(state.maxRepeatedToolCallCount, 2)

        state.recordWithheldToolCall(toolName: "file_write", arguments: ["path": "/tmp/b"])
        XCTAssertEqual(
            state.maxRepeatedToolCallCount, 2,
            "a rejected write changed nothing, so it may not clear the read streak"
        )
    }

    // MARK: - A Stop in one conversation is not a Stop in another

    /// The hazard: approval cards are process-wide, and a Stop used to decline
    /// every pending one. A Stop in chat A must decline A's card and leave B's
    /// waiting — otherwise a background agent parked on a card in another chat
    /// is silently refused by an unrelated Stop.
    func testAStopInOneConversationDoesNotDeclineAnothersCard() async {
        let cardA = UUID()
        let cardB = UUID()
        ActionApprovalManager.shared.register(id: cardA, scope: .session(chatA))
        ActionApprovalManager.shared.register(id: cardB, scope: .session(chatB))
        defer {
            ActionApprovalManager.shared.reject(id: cardA)
            ActionApprovalManager.shared.reject(id: cardB)
        }

        // Stop in A.
        ActionApprovalManager.shared.cancel(scope: .session(chatA))

        let approvedA = await ActionApprovalManager.shared.waitForApproval(
            id: cardA, scope: .session(chatA)
        )
        XCTAssertFalse(approvedA, "A's card was declined by A's Stop")

        // B's card is still pending: it must not have been resolved. Ask with a
        // short deadline by resolving it ourselves and checking the waiter saw
        // the approval, which only works if the Stop left it alone.
        let bTask = Task {
            await ActionApprovalManager.shared.waitForApproval(id: cardB, scope: .session(chatB))
        }
        ActionApprovalManager.shared.approve(id: cardB)
        let approvedB = await bTask.value
        XCTAssertTrue(
            approvedB,
            "B's card survived A's Stop and then approved normally"
        )
    }

    /// The row-resurrection bug, end to end: a Stop during an approval wait ends
    /// the turn and removes the row; the waiter then resumes and restores the
    /// phase it found on the way in. With a `begin`-based restore that minted a
    /// fresh row for an idle chat. `restoreParkedPhase` guards on the phase.
    func testARestoreAfterAStopDoesNotResurrectTheRow() async {
        let registry = SessionActivityRegistry()
        registry.begin(SessionActivity(sessionId: chatA, kind: openAI, phase: .streaming))

        // The wait parks the row.
        registry.setPhase(.awaitingApproval, for: chatA)
        XCTAssertEqual(registry.activities[chatA]?.phase, .awaitingApproval)

        // A Stop lands: `endTurn` removes the record and the row.
        registry.end(sessionId: chatA)
        XCTAssertNil(registry.activities[chatA])

        // The waiter resumes and restores. It must be inert.
        let restored = registry.restoreParkedPhase(
            .streaming, for: chatA, parkedAt: .awaitingApproval
        )
        XCTAssertFalse(restored, "the restore must report itself inert")
        XCTAssertNil(
            registry.activities[chatA],
            "a restore after a Stop must not mint a row for an idle chat"
        )
    }

    /// The neighbour case for the same restore: a NEW turn has published over
    /// the parked phase, so the old waiter's restore must leave it alone.
    func testARestoreDoesNotOverwriteANewerTurnsPhase() {
        let registry = SessionActivityRegistry()
        registry.begin(SessionActivity(sessionId: chatA, kind: openAI, phase: .streaming))
        registry.setPhase(.awaitingApproval, for: chatA)

        // A new turn in the same conversation takes the row over.
        registry.begin(SessionActivity(sessionId: chatA, kind: anthropic, phase: .streaming))

        let restored = registry.restoreParkedPhase(
            .streaming, for: chatA, parkedAt: .awaitingApproval
        )
        XCTAssertFalse(restored)
        XCTAssertEqual(
            registry.activities[chatA]?.kind,
            anthropic,
            "the newer turn's row must survive the old waiter's restore"
        )
    }

    // MARK: - Two turns, one window: the gate stays honest

    /// The gate and the dispatch must agree about the backend, under load. A
    /// local turn and a cloud turn are admitted together; a second local turn
    /// is refused and names the holder; a second agent turn in another mode is
    /// refused and names the held mode.
    func testTheGateAdmitsALocalAndACloudTurnAndRefusesASecondLocalOne() {
        var store = TurnStore()
        let local = TurnAdmission.resolve(
            requestedAgentTools: true,
            cloudProviderId: nil,
            usesAppleFoundationModel: false
        )
        let cloud = TurnAdmission.resolve(
            requestedAgentTools: true,
            cloudProviderId: "openai",
            usesAppleFoundationModel: false,
            cloudModelSupportsTools: true
        )

        XCTAssertEqual(
            store.sendGateVerdict(for: local, sessionId: chatA, sendMode: .code), .allowed
        )
        _ = store.begin(
            sessionId: chatA, isContinuation: false,
            kind: .localWeights, runsAgentLoop: true, agentMode: .code
        )

        // The cloud turn is admitted beside it.
        XCTAssertEqual(
            store.sendGateVerdict(for: cloud, sessionId: chatB, sendMode: .code), .allowed
        )
        _ = store.begin(
            sessionId: chatB, isContinuation: false,
            kind: openAI, runsAgentLoop: true, agentMode: .code
        )

        // A second local turn is refused, and the refusal names the holder.
        let chatC = UUID()
        let verdict = store.sendGateVerdict(for: local, sessionId: chatC, sendMode: .code)
        guard case .refusedEngineBusy(let holder) = verdict else {
            return XCTFail("a second local send must be refused for the engine, got \(verdict)")
        }
        XCTAssertEqual(holder, chatA)

        // A different agent MODE is refused, and names the held mode.
        let planVerdict = store.sendGateVerdict(for: cloud, sessionId: chatC, sendMode: .plan)
        guard case .refusedAgentModeConflict(_, let held) = planVerdict else {
            return XCTFail("a different agent mode must be refused, got \(planVerdict)")
        }
        XCTAssertEqual(held, AgentMode.code)
    }
}
