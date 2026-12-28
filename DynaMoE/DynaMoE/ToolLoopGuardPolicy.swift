//
//  ToolLoopGuardPolicy.swift
//  DynaMoE
//
//  The ONE rule that decides whether an agent loop has stopped making progress,
//  shared by the weights turn (`ContentView.startAutoregressiveGeneration`),
//  the cloud turn (`ContentView.executeCloudToolCalls`) and the headless
//  subagent loop (`AgentRunContext`).
//
//  A run is stopped only when it stops making progress:
//
//    * a call that did NOT succeed keeps failing in exactly the same way;
//    * failures pile up with no successful state change between them;
//    * one tool fails several times in a row;
//    * the model emits calls with empty or malformed required arguments.
//
//  A successful call is never charged as a repeat. Polling a long-running
//  build or test run with the same status command, or waiting on the same
//  subagent, is how an agent waits rather than a loop, and a successful edit is
//  progress that clears the failure counters.
//

import Foundation

/// The numeric limits an agent loop applies when deciding whether the model has
/// stopped making progress.
///
/// Built from `AgentHarness`'s limit properties at the moment of a decision
/// (`AgentHarness.loopGuardLimits`), so the three agent loops read one value
/// and cannot disagree about the numbers.
nonisolated public struct ToolLoopGuardLimits: Equatable, Sendable {
    /// Consecutive failures of one tool before the run is stopped.
    public var failedToolCallLimit: Int
    /// Failures (or refusals) since the last progress before the run is stopped.
    public var failedToolCallProgressLimit: Int
    /// Failures (or refusals) of one identical call since the last progress
    /// before the run is stopped.
    public var repeatedToolCallLimit: Int
    /// Consecutive calls with empty or malformed required arguments before the
    /// run is stopped.
    public var emptyToolCallLimit: Int

    public init(
        failedToolCallLimit: Int,
        failedToolCallProgressLimit: Int,
        repeatedToolCallLimit: Int,
        emptyToolCallLimit: Int
    ) {
        self.failedToolCallLimit = failedToolCallLimit
        self.failedToolCallProgressLimit = failedToolCallProgressLimit
        self.repeatedToolCallLimit = repeatedToolCallLimit
        self.emptyToolCallLimit = emptyToolCallLimit
    }
}

nonisolated extension AgentRunGuardState {
    /// Why the loop guard should stop this run, or nil while it may continue.
    ///
    /// The COUNTS are this turn's own (`AgentRunGuardState`); the LIMITS are the
    /// harness's, passed in so a test can drive a streak against a limit it does
    /// not own and so every agent loop reads one rule.
    public func tripReason(limits: ToolLoopGuardLimits) -> String? {
        if consecutiveEmptyToolCalls >= limits.emptyToolCallLimit {
            return "\(consecutiveEmptyToolCalls) consecutive calls with empty arguments (limit \(limits.emptyToolCallLimit))"
        }
        if maxRepeatedToolCallCount >= limits.repeatedToolCallLimit {
            return "the same failing tool call repeated \(maxRepeatedToolCallCount) times (limit \(limits.repeatedToolCallLimit))"
        }
        if consecutiveFailedToolCalls >= limits.failedToolCallLimit {
            return "\(consecutiveFailedToolCalls) consecutive tool failures (limit \(limits.failedToolCallLimit))"
        }
        if failedToolCallsSinceProgress >= limits.failedToolCallProgressLimit {
            return "\(failedToolCallsSinceProgress) tool failures without progress (limit \(limits.failedToolCallProgressLimit))"
        }
        return nil
    }
}

extension AgentHarness {
    /// The loop-guard limits this harness's runs apply, as one value.
    ///
    /// Read at the moment of a decision, so a test can drive a streak against
    /// the real limit without owning settings, and so all three loops compare
    /// against the same numbers.
    public var loopGuardLimits: ToolLoopGuardLimits {
        ToolLoopGuardLimits(
            failedToolCallLimit: failedToolCallLimit,
            failedToolCallProgressLimit: failedToolCallProgressLimit,
            repeatedToolCallLimit: repeatedToolCallLimit,
            emptyToolCallLimit: emptyToolCallLimit
        )
    }
}
