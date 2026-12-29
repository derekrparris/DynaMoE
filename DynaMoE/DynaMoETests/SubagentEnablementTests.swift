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

    // MARK: - The upgrade migration

    func testAnInstallWithNoEvidenceKeepsTheFreshInstallDefault() throws {
        let suiteName = "SubagentEnablementTests.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        XCTAssertFalse(
            SubagentFeatureSettings.migrateIfNeeded(defaults: defaults, hasStoredRuns: { false }),
            "a fresh install has no evidence, so the switch is not written at all"
        )
        XCTAssertNil(defaults.object(forKey: SubagentFeatureSettings.enabledKey))
        XCTAssertFalse(SubagentFeatureSettings.isEnabled(defaults: defaults))
    }

    func testAnInstallThatConfiguredSubagentsKeepsDelegation() throws {
        let suiteName = "SubagentEnablementTests.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        // Any knob the operator changed implies the feature was in use before
        // the switch existed: the app seeds no value for these by itself.
        defaults.set("cloud", forKey: "dynamoe_subagent_backend")
        XCTAssertTrue(
            SubagentFeatureSettings.migrateIfNeeded(defaults: defaults, hasStoredRuns: { false }),
            "a configured subagent backend is proof of prior use"
        )
        XCTAssertTrue(SubagentFeatureSettings.isEnabled(defaults: defaults))
    }

    func testACosmeticSubagentPreferenceStillCountsAsPriorUse() throws {
        let suiteName = "SubagentEnablementTests.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        // Not a delegation knob, and deliberately evidence anyway: the probe is
        // broad because a wrong "on" costs one switch in Settings while a
        // wrong "off" silently removes a capability this install stored a
        // preference for. Narrowing the probe is a decision about upgrades,
        // not a tidy-up.
        defaults.set(true, forKey: "dynamoe_subagent_notifications")
        XCTAssertTrue(
            SubagentFeatureSettings.migrateIfNeeded(defaults: defaults, hasStoredRuns: { false })
        )
        XCTAssertTrue(SubagentFeatureSettings.isEnabled(defaults: defaults))
    }

    func testAStoredRunIsEnoughToKeepDelegation() throws {
        let suiteName = "SubagentEnablementTests.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        // A run's transcript and report cannot be regenerated, so a record is
        // unambiguous evidence even if every settings key was reset.
        XCTAssertTrue(
            SubagentFeatureSettings.migrateIfNeeded(defaults: defaults, hasStoredRuns: { true })
        )
        XCTAssertTrue(SubagentFeatureSettings.isEnabled(defaults: defaults))
    }

    func testAnExplicitChoiceIsNeverOverriddenByTheMigration() throws {
        let suiteName = "SubagentEnablementTests.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        // Only the ABSENT key is migrated. An operator who already saw this
        // switch and turned it off keeps that answer, whatever else is stored.
        SubagentFeatureSettings.setEnabled(false, defaults: defaults)
        defaults.set(3, forKey: "dynamoe_subagent_cloud_per_provider")
        XCTAssertFalse(
            SubagentFeatureSettings.migrateIfNeeded(defaults: defaults, hasStoredRuns: { true }),
            "a stored switch is a decision, not a gap for the migration to fill"
        )
        XCTAssertEqual(defaults.object(forKey: SubagentFeatureSettings.enabledKey) as? Bool, false)
        XCTAssertFalse(SubagentFeatureSettings.isEnabled(defaults: defaults))
    }

    func testTheRunStoreAnswersPriorUseWithoutDecodingARecord() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("dynamoe-subagent-evidence-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = AgentRunStore(rootURL: root)

        XCTAssertFalse(store.hasStoredRuns(), "an absent root means nothing was ever stored")

        let session = root.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: session, withIntermediateDirectories: true)
        XCTAssertFalse(store.hasStoredRuns(), "an empty session directory is not a record")

        // The probe is a presence check, not a read: a file that would never
        // decode still proves a run was written, and the migration only needs
        // the yes/no answer.
        try Data("not a record".utf8)
            .write(to: session.appendingPathComponent("\(UUID().uuidString).json"))
        XCTAssertTrue(store.hasStoredRuns())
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

    func testEveryRegisteredSubagentToolIsNamedByTheFeatureList() {
        // Three lists have to agree: what `registerDefaultTools` installs, what
        // `category(for:)` files under `subagents`, and what the feature says
        // it owns. The first two are production paths, so a sixth tool landing
        // in them without landing in `subagentToolNames` would leave every
        // OTHER case in this suite green while the new tool shipped ungated.
        let registered = Set(
            AgentHarness.shared.tools
                .filter { $0.value.catalogCategory == "subagents" }
                .keys
        )
        XCTAssertEqual(
            registered,
            AgentHarness.subagentToolNames,
            "every installed subagent-category tool must be named by the feature and decide its gate"
        )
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
        XCTAssertTrue(
            on.contains("\(AgentBudget.maximumSteps) steps"),
            "the coordinator must be told the best-practice budget numbers: \(on)"
        )
        XCTAssertTrue(
            on.contains("\(AgentBudget.maximumCompletionTokens) completion tokens"),
            on
        )
        XCTAssertTrue(
            on.contains("\(AgentBudget.maximumWallClockSeconds) seconds"),
            on
        )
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
        XCTAssertFalse(off.contains("\(AgentBudget.maximumSteps) steps"), off)
        // The relay paths are not gated, so an in-flight run still delivers a
        // report into this prompt. Without this duty the switch removes the
        // only instruction that makes the coordinator present it.
        XCTAssertTrue(off.contains("[SUBAGENT_RESULT]"), off)
        XCTAssertTrue(off.contains("finishes the turn rather than starting new delegation"), off)
    }

    func testTheOffPolicyStopsPromisingTheApplyToolInsidePlanMode() {
        // The switch does not gate `apply_subagent_changes`, but plan mode
        // withholds it like any other unlisted tool. A plan turn told that a
        // tool "remains available" contradicts the directive rendered above it.
        SubagentFeatureSettings.enabledOverrideForTesting = false

        let code = AgentHarness.shared.buildSystemPrompt(baseSystem: "test", mode: .code)
        XCTAssertTrue(code.contains("`apply_subagent_changes` remains available"), code)
        XCTAssertFalse(code.contains("Plan mode withholds `apply_subagent_changes`"), code)

        let plan = AgentHarness.shared.buildSystemPrompt(baseSystem: "test", mode: .plan)
        XCTAssertTrue(plan.contains("Plan mode withholds `apply_subagent_changes`"), plan)
        XCTAssertFalse(plan.contains("`apply_subagent_changes` remains available"), plan)
        // The relay duty survives the plan render: a report is prose, not a tool.
        XCTAssertTrue(plan.contains("[SUBAGENT_RESULT]"), plan)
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

    func testTheCloudGuidanceReadsTheSwitchForItsPlanDelegationRule() {
        // A cloud turn assembles its own prompt, so `buildCloudToolGuidance`
        // wires `canDelegate` separately from `buildSystemPrompt`. Only the
        // local prompt had a case, which is the "a future edit breaks it and
        // no test notices" shape the heading anchor also guards against.
        SubagentFeatureSettings.enabledOverrideForTesting = true
        let on = AgentHarness.shared.buildCloudToolGuidance(mode: .plan)
        XCTAssertTrue(on.contains("Delegation to subagents is allowed"), on)
        XCTAssertFalse(on.contains("Subagent delegation is unavailable in this turn"))

        SubagentFeatureSettings.enabledOverrideForTesting = false
        let off = AgentHarness.shared.buildCloudToolGuidance(mode: .plan)
        XCTAssertTrue(off.contains("Subagent delegation is unavailable in this turn"), off)
        XCTAssertFalse(off.contains("Delegation to subagents is allowed"))
        XCTAssertTrue(
            off.contains("Plan mode withholds `apply_subagent_changes`"),
            "the cloud off body must agree with plan mode about the apply tool: \(off)"
        )
    }

    func testTheCloudCoordinatorPromptCarriesTheDelegationPolicyInBothStates() {
        // `buildCloudToolGuidance` assembles the whole cloud prompt, so the
        // policy cannot ride in on `buildSystemPrompt`. On: a cloud turn can
        // spawn a run, so it gets the relay duty. Off: it gets the reason the
        // tools are absent instead of silently losing a capability.
        SubagentFeatureSettings.enabledOverrideForTesting = true
        let on = AgentHarness.shared.buildCloudToolGuidance(mode: .code)
        XCTAssertTrue(on.contains("# Subagent Result Delivery Policy"), on)
        XCTAssertTrue(on.contains("You are the COORDINATOR"), on)
        XCTAssertTrue(on.contains("[SUBAGENT_RESULT]"), on)
        XCTAssertTrue(
            on.contains("\(AgentBudget.maximumSteps) steps"),
            "the cloud coordinator gets the same best-practice budget numbers: \(on)"
        )
        XCTAssertFalse(on.contains("Background subagents are turned off"), on)

        SubagentFeatureSettings.enabledOverrideForTesting = false
        let off = AgentHarness.shared.buildCloudToolGuidance(mode: .code)
        XCTAssertTrue(off.contains("# Subagent Result Delivery Policy"), off)
        XCTAssertTrue(off.contains("Background subagents are turned off"), off)
        XCTAssertTrue(off.contains("[SUBAGENT_RESULT]"), off)
        XCTAssertFalse(off.contains("You are the COORDINATOR"), off)
    }
}
