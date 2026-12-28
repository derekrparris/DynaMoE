//
//  ToolLoopGuardPolicyTests.swift
//  DynaMoETests
//
//  Pure-logic coverage for the progress-aware tool loop guard: successful
//  calls (status polling) never count as repeats, progress clears the failure
//  window, and genuine failing loops still trip.
//

import XCTest
@testable import DynaMoE

final class ToolLoopGuardPolicyTests: XCTestCase {

    private func limits(
        failed: Int = 8,
        progress: Int = 12,
        repeated: Int = 5,
        empty: Int = 2
    ) -> ToolLoopGuardLimits {
        ToolLoopGuardLimits(
            failedToolCallLimit: failed,
            failedToolCallProgressLimit: progress,
            repeatedToolCallLimit: repeated,
            emptyToolCallLimit: empty
        )
    }

    /// Polling the status of a long-running build with the same command, over
    /// and over, is how an agent waits. A successful call is never a repeat.
    func testRepeatedSuccessfulStatusPollsNeverTrip() {
        var state = AgentRunGuardState()
        let limits = limits()
        for _ in 0..<50 {
            state.recordToolCallOutcome(toolName: "shell_run", outcome: .succeeded)
            XCTAssertEqual(
                state.recordToolCallFingerprint(
                    toolName: "shell_run",
                    arguments: ["command": "tail -n 20 /tmp/build.log"],
                    outcome: .succeeded
                ),
                0
            )
            state.recordToolCallOutcome(toolName: "get_subagent_status", outcome: .succeeded)
            XCTAssertEqual(
                state.recordToolCallFingerprint(
                    toolName: "get_subagent_status",
                    arguments: ["subagent_id": "abc", "wait": true],
                    outcome: .succeeded
                ),
                0
            )
        }
        XCTAssertEqual(state.maxRepeatedToolCallCount, 0)
        XCTAssertEqual(state.failedToolCallsSinceProgress, 0)
        XCTAssertNil(state.tripReason(limits: limits))
    }

    /// An edit → build → test cycle that fails many times is still progress:
    /// each successful edit clears both the failure window and the repeat counts.
    func testEditBuildTestCyclesResetEveryCounter() {
        var state = AgentRunGuardState()
        let limits = limits()
        let build = ["command": "xcodebuild test -scheme DynaMoE"]
        for _ in 0..<20 {
            state.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
            _ = state.recordToolCallFingerprint(
                toolName: "shell_run",
                arguments: build,
                outcome: .failed
            )
            state.recordToolCallOutcome(toolName: "file_edit", outcome: .succeeded)
            _ = state.recordToolCallFingerprint(
                toolName: "file_edit",
                arguments: ["path": "Foo.swift", "target_content": "a", "replacement_content": "b"],
                outcome: .succeeded
            )
            XCTAssertEqual(state.failedToolCallsSinceProgress, 0)
            XCTAssertEqual(state.maxRepeatedToolCallCount, 0)
            XCTAssertNil(state.tripReason(limits: limits))
        }
    }

    func testRepeatedIdenticalFailingCallTripsAtTheLimit() {
        var state = AgentRunGuardState()
        let limits = limits(repeated: 5)
        let call = ["command": "xcodebuild test"]
        for i in 1..<limits.repeatedToolCallLimit {
            state.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
            XCTAssertEqual(
                state.recordToolCallFingerprint(toolName: "shell_run", arguments: call, outcome: .failed),
                i
            )
            XCTAssertNil(state.tripReason(limits: limits))
        }
        state.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        XCTAssertEqual(
            state.recordToolCallFingerprint(toolName: "shell_run", arguments: call, outcome: .failed),
            limits.repeatedToolCallLimit
        )
        XCTAssertTrue(state.tripReason(limits: limits)?.contains("repeated") == true)
    }

    func testConsecutiveSameToolFailuresTripAtTheLimit() {
        var state = AgentRunGuardState()
        let limits = limits(failed: 8, progress: 100)
        for _ in 0..<(limits.failedToolCallLimit - 1) {
            state.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        }
        XCTAssertEqual(state.consecutiveFailedToolCalls, limits.failedToolCallLimit - 1)
        XCTAssertNil(state.tripReason(limits: limits))
        state.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        XCTAssertEqual(state.consecutiveFailedToolCalls, limits.failedToolCallLimit)
        XCTAssertTrue(state.tripReason(limits: limits)?.contains("consecutive") == true)
    }

    /// Reads and status polls reset the same-tool streak (they succeed) but are
    /// NOT progress: failures still pile up until a state-changing call succeeds.
    func testFailuresWithoutProgressTripEvenWithInterspersedReads() {
        var state = AgentRunGuardState()
        let limits = limits(failed: 100, progress: 12, repeated: 100, empty: 100)
        for _ in 0..<limits.failedToolCallProgressLimit {
            state.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
            _ = state.recordToolCallFingerprint(
                toolName: "shell_run",
                arguments: ["command": "xcodebuild test"],
                outcome: .failed
            )
            // A successful read is not progress.
            state.recordToolCallOutcome(toolName: "file_read", outcome: .succeeded)
            _ = state.recordToolCallFingerprint(
                toolName: "file_read",
                arguments: ["path": "Foo.swift"],
                outcome: .succeeded
            )
        }
        XCTAssertEqual(state.failedToolCallsSinceProgress, limits.failedToolCallProgressLimit)
        XCTAssertTrue(state.tripReason(limits: limits)?.contains("without progress") == true)
    }

    /// A FAILED mutation changed nothing and is not progress; a successful one
    /// clears both the failure window and the repeat counts.
    func testAFailedMutationIsNotProgress() {
        var state = AgentRunGuardState()
        let limits = limits()
        let edit = ["path": "Foo.swift", "target_content": "a", "replacement_content": "b"]
        state.recordToolCallOutcome(toolName: "file_edit", outcome: .failed)
        _ = state.recordToolCallFingerprint(toolName: "file_edit", arguments: edit, outcome: .failed)
        XCTAssertEqual(state.failedToolCallsSinceProgress, 1)
        XCTAssertEqual(state.maxRepeatedToolCallCount, 1)

        state.recordToolCallOutcome(toolName: "file_edit", outcome: .succeeded)
        _ = state.recordToolCallFingerprint(toolName: "file_edit", arguments: edit, outcome: .succeeded)
        XCTAssertEqual(state.failedToolCallsSinceProgress, 0)
        XCTAssertEqual(state.maxRepeatedToolCallCount, 0)
        XCTAssertNil(state.tripReason(limits: limits))
    }

    /// A successful shell command that this run has not run before is progress
    /// (that is how a model editing through `shell_run` clears the counters);
    /// repeating the same successful status command is not.
    func testANewSuccessfulShellCommandIsProgressButARepeatedOneIsNot() {
        var state = AgentRunGuardState()
        let limits = limits()
        let failing = ["command": "xcodebuild test"]
        let poll = ["command": "tail -n 5 /tmp/build.log"]

        // Seed a failing repeat, then poll once with a new shell command: a new
        // state-changing success clears the count.
        state.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        _ = state.recordToolCallFingerprint(toolName: "shell_run", arguments: failing, outcome: .failed)
        XCTAssertEqual(state.maxRepeatedToolCallCount, 1)
        state.recordToolCallOutcome(toolName: "shell_run", outcome: .succeeded)
        _ = state.recordToolCallFingerprint(toolName: "shell_run", arguments: poll, outcome: .succeeded)
        XCTAssertEqual(state.maxRepeatedToolCallCount, 0)

        // Now the poll is repeated: it is no longer a new state change, so it
        // leaves the next failing repeat count alone.
        state.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        _ = state.recordToolCallFingerprint(toolName: "shell_run", arguments: failing, outcome: .failed)
        XCTAssertEqual(state.maxRepeatedToolCallCount, 1)
        state.recordToolCallOutcome(toolName: "shell_run", outcome: .succeeded)
        _ = state.recordToolCallFingerprint(toolName: "shell_run", arguments: poll, outcome: .succeeded)
        XCTAssertEqual(state.maxRepeatedToolCallCount, 1, "a repeated status poll is not progress")
        XCTAssertEqual(state.failedToolCallsSinceProgress, 1, "and does not clear the failure window")
        XCTAssertNil(state.tripReason(limits: limits))
    }

    func testEmptyArgumentStreakTripsAtTheLimit() {
        var state = AgentRunGuardState()
        let limits = limits()
        state.recordToolCallValidity(false)
        XCTAssertNil(state.tripReason(limits: limits))
        state.recordToolCallValidity(false)
        XCTAssertTrue(state.tripReason(limits: limits)?.contains("empty arguments") == true)
        state.recordToolCallValidity(true)
        XCTAssertNil(state.tripReason(limits: limits))
    }

    /// The status-driven entry point every loop charges a finished call
    /// through: a rejection is a failure AND a refused repeat, a withholding is
    /// a refused repeat that leaves the failure streak alone, a successful read
    /// resets only the streak, and an error charges the failed fingerprint.
    func testRecordFinishedToolCallChargesEachStatusTheWayItsLoopExpects() {
        let limits = limits()
        var state = AgentRunGuardState()
        let write = ["path": "a.swift", "content": "x"]

        state.recordFinishedToolCall(toolName: "file_write", arguments: write, status: .rejected)
        XCTAssertEqual(state.failedToolCallsSinceProgress, 1)
        XCTAssertEqual(state.consecutiveFailedToolCalls, 1)
        XCTAssertEqual(state.maxRepeatedToolCallCount, 1)

        state.recordFinishedToolCall(toolName: "file_write", arguments: write, status: .withheld)
        XCTAssertEqual(state.failedToolCallsSinceProgress, 2, "a withholding still charges the no-progress window")
        XCTAssertEqual(state.consecutiveFailedToolCalls, 1, "a withholding is not the tool failing")
        XCTAssertEqual(state.maxRepeatedToolCallCount, 2, "and counts as a refused repeat")

        state.recordFinishedToolCall(toolName: "file_read", arguments: ["path": "b.swift"], status: .success)
        XCTAssertEqual(state.consecutiveFailedToolCalls, 0)
        XCTAssertEqual(state.failedToolCallsSinceProgress, 2, "a read is not progress")

        state.recordFinishedToolCall(toolName: "file_read", arguments: ["path": "b.swift"], status: .error)
        XCTAssertEqual(state.failedToolCallsSinceProgress, 3)
        XCTAssertEqual(state.consecutiveFailedToolCalls, 1)
        XCTAssertNil(state.tripReason(limits: limits))
    }

    /// Rejected approvals count as refused repeats in the in-app loops, so a
    /// model that keeps proposing the same rejected action trips the repeated
    /// limit the three loops share.
    func testRejectedApprovalsTripTheRepeatedCallLimit() {
        let limits = limits(failed: 100, progress: 100, repeated: 5, empty: 100)
        var state = AgentRunGuardState()
        let write = ["path": "a.swift", "content": "x"]

        for i in 1..<limits.repeatedToolCallLimit {
            state.recordFinishedToolCall(toolName: "file_write", arguments: write, status: .rejected)
            XCTAssertEqual(state.maxRepeatedToolCallCount, i)
            XCTAssertNil(state.tripReason(limits: limits))
        }

        state.recordFinishedToolCall(toolName: "file_write", arguments: write, status: .rejected)
        XCTAssertEqual(state.maxRepeatedToolCallCount, limits.repeatedToolCallLimit)
        let reason = state.tripReason(limits: limits)
        XCTAssertTrue(reason?.contains("failing") == true, reason ?? "nil")
        XCTAssertTrue(reason?.contains("repeated") == true, reason ?? "nil")
    }

    /// Empty or malformed-argument calls charge the empty-argument streak, the
    /// failure window AND the failed fingerprint in one shape, in every loop.
    func testMalformedCallsChargeTheEmptyStreakAndTheFingerprint() {
        let limits = limits()
        var state = AgentRunGuardState()
        let empty = ["summary": "   "]

        state.recordMalformedToolCall(toolName: "complete", arguments: empty)
        XCTAssertEqual(state.consecutiveEmptyToolCalls, 1)
        XCTAssertEqual(state.failedToolCallsSinceProgress, 1)
        XCTAssertEqual(state.maxRepeatedToolCallCount, 1)
        XCTAssertNil(state.tripReason(limits: limits))

        state.recordMalformedToolCall(toolName: "complete", arguments: empty)
        XCTAssertEqual(state.consecutiveEmptyToolCalls, 2)
        XCTAssertEqual(state.failedToolCallsSinceProgress, 2)
        XCTAssertEqual(state.maxRepeatedToolCallCount, 2)
        XCTAssertTrue(state.tripReason(limits: limits)?.contains("empty arguments") == true)

        // A usable call clears the empty streak.
        state.recordToolCallValidity(true)
        XCTAssertNil(state.tripReason(limits: limits))
    }

    /// Polling the same successful command through the shared entry point is
    /// never a repeat, however many times it runs.
    func testRepeatedSuccessfulPollsThroughTheSharedEntryPointNeverTrip() {
        let limits = limits()
        var state = AgentRunGuardState()
        for _ in 0..<50 {
            state.recordFinishedToolCall(
                toolName: "shell_run",
                arguments: ["command": "tail -n 20 /tmp/build.log"],
                status: .success
            )
        }
        XCTAssertEqual(state.maxRepeatedToolCallCount, 0)
        XCTAssertEqual(state.failedToolCallsSinceProgress, 0)
        XCTAssertNil(state.tripReason(limits: limits))
    }

    func testTripReasonReportsTheLimitsItIsGiven() {
        var state = AgentRunGuardState()
        for _ in 0..<3 {
            state.recordToolCallOutcome(toolName: "shell_run", outcome: .failed)
        }
        let reason = state.tripReason(limits: limits(failed: 3, progress: 99, repeated: 99, empty: 99))
        XCTAssertEqual(reason, "3 consecutive tool failures (limit 3)")
    }

    @MainActor
    func testHarnessLimitsSnapshotMatchesItsProperties() {
        let harness = AgentHarness.shared
        XCTAssertEqual(
            harness.loopGuardLimits,
            ToolLoopGuardLimits(
                failedToolCallLimit: harness.failedToolCallLimit,
                failedToolCallProgressLimit: harness.failedToolCallProgressLimit,
                repeatedToolCallLimit: harness.repeatedToolCallLimit,
                emptyToolCallLimit: harness.emptyToolCallLimit
            )
        )
    }
}
