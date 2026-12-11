//  SubagentEnablementTests.swift
//  DynaMoETests
//
//  The master switch for background subagents. No model is needed: every case
//  stops at the gate `AgentHarness.toolUnavailableReason`, the loaded set, the
//  discovery listing, `executeTool`'s backstop, the prompt, or the Plan-mode
//  directive. The apply tool's exemption is pinned from all four sides: the
//  gate, discovery, loading and execution.
//

import XCTest
@testable import DynaMoE

@MainActor
final class SubagentEnablementTests: XCTestCase {
    /// The harness is a process-wide singleton and other suites load tools into
    /// it, so each case starts from the coder surface with the core-only set.
    override func setUp() {
        super.setUp()
        SubagentFeatureSettings.enabledOverrideForTesting = nil
        AgentHarness.shared.setActiveMode(.code)
        AgentHarness.shared.resetLoadedToolsToCore()
    }

    override func tearDown() {
        SubagentFeatureSettings.enabledOverrideForTesting = nil
        AgentHarness.shared.resetLoadedToolsToCore()
        super.tearDown()
    }

    // MARK: - The setting itself

    func testTheSwitchIsOffWhenNoValueHasEverBeenStored() throws {
        let suiteName = "SubagentEnablementTests.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        XCTAssertNil(defaults.object(forKey: SubagentFeatureSettings.enabledKey))
        XCTAssertFalse(
            SubagentFeatureSettings.isEnabled(defaults: defaults),
            "delegation is opt-in: an absent key must read as off"
        )
    }

    func testTheSwitchRoundTripsThroughItsStoredValue() throws {
        let suiteName = "SubagentEnablementTests.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        SubagentFeatureSettings.setEnabled(true, defaults: defaults)
        XCTAssertTrue(SubagentFeatureSettings.isEnabled(defaults: defaults))
        SubagentFeatureSettings.setEnabled(false, defaults: defaults)
        XCTAssertFalse(SubagentFeatureSettings.isEnabled(defaults: defaults))
    }

    // MARK: - The gate every consumer reads

    func testEveryDelegationToolIsWithheldWhileTheSwitchIsOff() {
        XCTAssertEqual(
            AgentHarness.subagentToolNames,
            AgentHarness.delegationToolNames.union(Set(["apply_subagent_changes"])),
            "the switch governs exactly the four delegation tools; the apply tool is the deliberate exemption"
        )

        SubagentFeatureSettings.enabledOverrideForTesting = false
        for name in AgentHarness.delegationToolNames {
            let reason = AgentHarness.toolUnavailableReason(name)
            let message = reason ?? ""
            XCTAssertTrue(
                message.contains("Background subagents are turned off"),
                "\(name) must be withheld while delegation is off, got: \(message)"
            )
            // The reason has to name a real place to fix it, or the model and
            // the operator both learn a dead end (the Skills precedent).
            XCTAssertTrue(message.contains("Agent & Tools → Subagents"), message)
        }
        // The apply tool never spawns; a run that finished after the flip still
        // needs its isolated work landed, so the switch must not withhold it.
        XCTAssertNil(AgentHarness.toolUnavailableReason("apply_subagent_changes"))

        SubagentFeatureSettings.enabledOverrideForTesting = true
        for name in AgentHarness.delegationToolNames {
            XCTAssertNil(AgentHarness.toolUnavailableReason(name), name)
        }
        XCTAssertNil(AgentHarness.toolUnavailableReason("apply_subagent_changes"))
    }

    func testRegistrationStaysUnconditionalSoDiscoveryAndErrorsStayCoherent() {
        SubagentFeatureSettings.enabledOverrideForTesting = false
        for name in AgentHarness.subagentToolNames {
            XCTAssertNotNil(
                AgentHarness.shared.tools[name],
                "\(name) must stay installed while off: loading is what the switch governs"
            )
        }
    }

    // MARK: - Discovery and loading

    func testDiscoveryOffersOnlyTheApplyToolWhileDelegationIsOff() async throws {
        SubagentFeatureSettings.enabledOverrideForTesting = true
        AgentHarness.shared.resetLoadedToolsToCore()
        let on = try await ToolDiscoverTool().execute(
            arguments: [:],
            workingDirectory: nil,
            maxOutputLength: 8_000
        )
        XCTAssertTrue(on.stdout?.contains("## subagents") == true, on.stdout ?? "<nil>")
        for name in AgentHarness.subagentToolNames {
            XCTAssertTrue(on.stdout?.contains(name) == true, name)
        }

        SubagentFeatureSettings.enabledOverrideForTesting = false
        let off = try await ToolDiscoverTool().execute(
            arguments: [:],
            workingDirectory: nil,
            maxOutputLength: 8_000
        )
        for name in AgentHarness.delegationToolNames {
            XCTAssertFalse(
                off.stdout?.contains(name) == true,
                "a switched-off capability must not be offered: \(off.stdout ?? "<nil>")"
            )
        }
        // The one subagent row that survives the flip: it lands work that was
        // already produced, and it names exactly that in its description.
        XCTAssertTrue(
            off.stdout?.contains("apply_subagent_changes") == true,
            "the apply tool stays discoverable so a finished run's work is not orphaned: \(off.stdout ?? "<nil>")"
        )
    }

    func testLoadingADelegationToolIsRefusedWhileTheSwitchIsOff() async throws {
        SubagentFeatureSettings.enabledOverrideForTesting = false
        AgentHarness.shared.resetLoadedToolsToCore()

        let refused = try await ToolLoadTool().execute(
            arguments: ["name": "spawn_subagent"],
            workingDirectory: nil,
            maxOutputLength: 8_000
        )
        XCTAssertTrue(
            refused.resultJSON.contains("Background subagents are turned off"),
            refused.resultJSON
        )
        XCTAssertNil(AgentHarness.shared.loadedTools["spawn_subagent"])

        let apply = try await ToolLoadTool().execute(
            arguments: ["name": "apply_subagent_changes"],
            workingDirectory: nil,
            maxOutputLength: 8_000
        )
        XCTAssertTrue(apply.resultJSON.contains("apply_subagent_changes"), apply.resultJSON)
        XCTAssertNotNil(
            AgentHarness.shared.loadedTools["apply_subagent_changes"],
            "the apply tool is not gated, so a run that finished after the flip stays landable"
        )

        SubagentFeatureSettings.enabledOverrideForTesting = true
        let loaded = try await ToolLoadTool().execute(
            arguments: ["name": "spawn_subagent"],
            workingDirectory: nil,
            maxOutputLength: 8_000
        )
        XCTAssertTrue(loaded.resultJSON.contains("spawn_subagent"), loaded.resultJSON)
        XCTAssertNotNil(AgentHarness.shared.loadedTools["spawn_subagent"])
    }

    // MARK: - The execution backstop

    func testExecuteToolRefusesADelegationToolBeforeAnySideEffect() async {
        SubagentFeatureSettings.enabledOverrideForTesting = false
        AgentHarness.shared.resetLoadedToolsToCore()
        let spawnedBefore = SubagentManager.shared.subagents.count

        let call = ParsedToolCall(
            name: "spawn_subagent",
            arguments: ["task": "should never spawn", "role": "researcher"],
            rawArguments: "",
            rawText: "spawn_subagent"
        )
        let result = await AgentHarness.shared.executeTool(call: call, mode: .code)

        XCTAssertEqual(result.record.status, .error)
        XCTAssertTrue(
            result.record.error?.contains("UNAVAILABLE") == true,
            result.record.error ?? "<nil>"
        )
        XCTAssertTrue(
            result.record.error?.contains("Background subagents are turned off") == true,
            result.record.error ?? "<nil>"
        )
        XCTAssertFalse(result.isCompleted)
        XCTAssertEqual(
            SubagentManager.shared.subagents.count,
            spawnedBefore,
            "the refusal must happen before the tool runs, not after"
        )
    }

    func testExecuteToolDoesNotRefuseTheApplyToolWhileDelegationIsOff() async {
        SubagentFeatureSettings.enabledOverrideForTesting = false
        AgentHarness.shared.resetLoadedToolsToCore()

        let call = ParsedToolCall(
            name: "apply_subagent_changes",
            arguments: ["subagent_id": UUID().uuidString],
            rawArguments: "",
            rawText: "apply_subagent_changes"
        )
        let result = await AgentHarness.shared.executeTool(call: call, mode: .code)

        // It reaches its own run lookup and fails there; the switch must not
        // be what stopped it.
        XCTAssertFalse(
            result.record.error?.contains("UNAVAILABLE") == true,
            "the apply tool is exempt from the switch: \(result.record.error ?? "<nil>")"
        )
        XCTAssertEqual(result.record.status, .error)
    }

    // MARK: - The loaded set

    func testTheLoadedSetNeverAdvertisesADelegationToolWhileOff() throws {
        SubagentFeatureSettings.enabledOverrideForTesting = true
        AgentHarness.shared.resetLoadedToolsToCore()
        _ = try AgentHarness.shared.loadTool(named: "spawn_subagent", mode: .code)
        XCTAssertTrue(AgentHarness.shared.availableToolDefinitions(mode: .code)
            .contains { $0.function.name == "spawn_subagent" })

        // The flip, before any reconciliation: the prompt, the cloud `tools`
        // array and the grammar mask all read this one array, so the tool must
        // disappear here even if it is still in `loadedTools`.
        SubagentFeatureSettings.enabledOverrideForTesting = false
        XCTAssertFalse(AgentHarness.shared.availableToolDefinitions(mode: .code)
            .contains { AgentHarness.delegationToolNames.contains($0.function.name) })

        // The exemption survives the same flip: loading it while off works and
        // it is offered on the very next prompt build.
        _ = try AgentHarness.shared.loadTool(named: "apply_subagent_changes", mode: .code)
        XCTAssertTrue(
            AgentHarness.shared.availableToolDefinitions(mode: .code)
                .contains { $0.function.name == "apply_subagent_changes" },
            "the apply tool is not gated, so an in-flight run's work stays landable"
        )
    }

    func testTurningTheSwitchOffWithdrawsAnAlreadyLoadedToolAndOnArmsNothing() throws {
        SubagentFeatureSettings.enabledOverrideForTesting = true
        AgentHarness.shared.resetLoadedToolsToCore()
        _ = try AgentHarness.shared.loadTool(named: "spawn_subagent", mode: .code)
        _ = try AgentHarness.shared.loadTool(named: "apply_subagent_changes", mode: .code)

        AgentHarness.shared.applySubagentsAvailability(enabled: false)
        XCTAssertNil(
            AgentHarness.shared.loadedTools["spawn_subagent"],
            "the flip must leave no loaded tool to re-advertise on the next turn"
        )
        XCTAssertNotNil(
            AgentHarness.shared.loadedTools["apply_subagent_changes"],
            "the apply tool is not withdrawn: it is the path that lands a finished run's work"
        )

        AgentHarness.shared.applySubagentsAvailability(enabled: true)
        XCTAssertNil(
            AgentHarness.shared.loadedTools["spawn_subagent"],
            "re-enabling must not load anything: the tools stay discover-on-demand"
        )
        XCTAssertNotNil(
            AgentHarness.shared.loadedTools["apply_subagent_changes"],
            "re-enabling must not disturb what the exemption left loaded"
        )
    }

    // MARK: - The prompt

    func testTheCoordinatorDutiesAreRenderedOnlyWhileTheSwitchIsOn() {
        SubagentFeatureSettings.enabledOverrideForTesting = true
        let on = AgentHarness.shared.buildSystemPrompt(baseSystem: "test")
        XCTAssertTrue(on.contains("# Subagent Result Delivery Policy"))
        XCTAssertTrue(on.contains("Use `get_subagent_status` with `wait: true`"))
        XCTAssertFalse(on.contains("Background subagents are turned off"))

        SubagentFeatureSettings.enabledOverrideForTesting = false
        let off = AgentHarness.shared.buildSystemPrompt(baseSystem: "test")
        XCTAssertTrue(
            off.contains("# Subagent Result Delivery Policy"),
            "the heading is the tools-block end anchor and must survive both states"
        )
        XCTAssertTrue(off.contains("Background subagents are turned off"))
        XCTAssertTrue(
            off.contains("apply_subagent_changes"),
            "the off body names the one subagent tool that remains available"
        )
        XCTAssertFalse(off.contains("Use `get_subagent_status` with `wait: true`"))
    }

    func testTheToolsBlockStillRefreshesAfterAToolLoadWhileTheSwitchIsOff() throws {
        SubagentFeatureSettings.enabledOverrideForTesting = false
        AgentHarness.shared.resetLoadedToolsToCore()
        let prompt = AgentHarness.shared.buildSystemPrompt(baseSystem: "test")

        _ = try AgentHarness.shared.loadTool(named: "grep_search", mode: .code)
        let refreshed = AgentHarness.shared.refreshingLoadedToolsSection(inPrompt: prompt, mode: .code)

        XCTAssertNotEqual(
            refreshed,
            prompt,
            "without the heading the refresh silently stops, which is why the section is never omitted"
        )
        XCTAssertTrue(refreshed.contains("grep_search"))
        XCTAssertTrue(refreshed.contains("# Subagent Result Delivery Policy"))
    }

    // MARK: - Plan mode's directive

    func testThePlanDirectiveOnlyOffersDelegationWhenTheToolIsOffered() {
        // `canDelegate` is the caller's answer, not inferred from the loaded
        // set: the delegation tools are discover-on-demand, so a plan turn with
        // the feature on does not carry `spawn_subagent` yet.
        let withDelegation = PlanModePolicy.directive(
            toolNames: ["file_read", "spawn_subagent", "get_subagent_status"],
            canDelegate: true
        )
        XCTAssertTrue(withDelegation.contains("Delegation to subagents is allowed"))
        XCTAssertTrue(withDelegation.contains("delegated to a subagent"))

        let withoutDelegation = PlanModePolicy.directive(toolNames: ["file_read", "grep_search"])
        XCTAssertTrue(withoutDelegation.contains("Subagent delegation is unavailable in this turn"))
        XCTAssertFalse(withoutDelegation.contains("Delegation to subagents is allowed"))
        XCTAssertFalse(withoutDelegation.contains("delegated to a subagent"))
        // The rule numbering is load-bearing: a plan turn reads a numbered list.
        XCTAssertTrue(withoutDelegation.contains("3. Subagent delegation is unavailable"))
        XCTAssertTrue(withoutDelegation.contains("2. Explore with `file_read`"))
    }

    func testThePlanPromptReadsTheSwitchRatherThanTheLoadedList() {
        // The rejected mechanism: `spawn_subagent` is discover-on-demand, so it
        // is absent from a plan turn's loaded list even while the switch is on.
        // `buildSystemPrompt` must pass the switch itself.
        SubagentFeatureSettings.enabledOverrideForTesting = true
        let on = AgentHarness.shared.buildSystemPrompt(baseSystem: "test", mode: .plan)
        XCTAssertTrue(on.contains("Delegation to subagents is allowed"), on)
        XCTAssertFalse(on.contains("Subagent delegation is unavailable in this turn"))

        SubagentFeatureSettings.enabledOverrideForTesting = false
        let off = AgentHarness.shared.buildSystemPrompt(baseSystem: "test", mode: .plan)
        XCTAssertTrue(off.contains("Subagent delegation is unavailable in this turn"), off)
        XCTAssertFalse(off.contains("Delegation to subagents is allowed"))
    }
}
