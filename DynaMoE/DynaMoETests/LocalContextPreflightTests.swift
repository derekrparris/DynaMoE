//
//  LocalContextPreflightTests.swift
//  DynaMoE
//
//  Pure-logic coverage for the local context pre-flight and the window-scaled
//  tool-output cap: the check that compacts a weights conversation BEFORE a
//  step would exceed its provisioned context, and the clamp that keeps one
//  tool result from taking half of a small model's window.
//

import XCTest
@testable import DynaMoE

final class LocalContextPolicyTests: XCTestCase {

    func testTheWindowMustBeAPlausibleContext() {
        XCTAssertNil(LocalContextPolicy.effectiveWindow(provisioned: nil))
        XCTAssertNil(LocalContextPolicy.effectiveWindow(provisioned: 0))
        XCTAssertNil(LocalContextPolicy.effectiveWindow(provisioned: 1_023))
        XCTAssertEqual(LocalContextPolicy.effectiveWindow(provisioned: 1_024), 1_024)
        XCTAssertEqual(LocalContextPolicy.effectiveWindow(provisioned: 32_768), 32_768)
        XCTAssertEqual(LocalContextPolicy.effectiveWindow(provisioned: 262_144), 262_144)
    }

    func testTheThresholdMatchesTheCloudPreflight() {
        // No reserve: the 80% safety margin.
        XCTAssertFalse(LocalContextPolicy.shouldCompact(promptTokens: 26_214, window: 32_768, reservedTokens: 0))
        XCTAssertTrue(LocalContextPolicy.shouldCompact(promptTokens: 26_215, window: 32_768, reservedTokens: 0))
        // The reply reserve is the trigger: prompt + reserve over the window.
        XCTAssertFalse(LocalContextPolicy.shouldCompact(promptTokens: 20_000, window: 32_768, reservedTokens: 8_192))
        XCTAssertTrue(LocalContextPolicy.shouldCompact(promptTokens: 24_577, window: 32_768, reservedTokens: 8_192))
        // A lowered reply budget moves the threshold later.
        XCTAssertFalse(LocalContextPolicy.shouldCompact(promptTokens: 24_577, window: 32_768, reservedTokens: 1_024))
        // A reply budget as large as the window can never be made to fit.
        XCTAssertFalse(LocalContextPolicy.shouldCompact(promptTokens: 1_000, window: 32_768, reservedTokens: 32_768))
        XCTAssertFalse(LocalContextPolicy.shouldCompact(promptTokens: 1_000, window: 32_768, reservedTokens: 40_000))
        // An unknown window never triggers compaction.
        XCTAssertFalse(LocalContextPolicy.shouldCompact(promptTokens: 1_000_000, window: nil, reservedTokens: 1_000))
        // The exact issue scenario: a 43,933-position prompt in a 32,768 window.
        XCTAssertTrue(LocalContextPolicy.shouldCompact(promptTokens: 43_933, window: 32_768, reservedTokens: 8_192))
    }

    /// The local rule and the cloud rule agree, which is the point of reusing
    /// the shape: a conversation should compact at the same share of its window
    /// whichever backend it runs on.
    func testTheLocalRuleAgreesWithTheCloudRule() {
        for window in [1_024, 8_192, 32_768, 131_072] {
            for reserve in [0, 64, 1_024, 8_192] where reserve < window {
                for prompt in [0, 100, window / 2, window - reserve - 1, window - reserve, window] {
                    XCTAssertEqual(
                        LocalContextPolicy.shouldCompact(
                            promptTokens: prompt, window: window, reservedTokens: reserve
                        ),
                        CloudContextPolicy.shouldCompact(
                            promptTokens: prompt, window: window, reservedTokens: reserve
                        ),
                        "disagreement at prompt \(prompt) window \(window) reserve \(reserve)"
                    )
                }
            }
        }
    }
}

final class ToolOutputCapTests: XCTestCase {

    /// The operator's setting, clamped to a tenth of the loaded model's context.
    func testTheToolOutputBudgetIsScaledToTheContextWindow() {
        // Default 4,000 tokens on a 32,768-position model: 10% is 3,276.
        XCTAssertEqual(
            AgentHarness.effectiveToolOutputTokenBudget(configured: 4_000, contextWindow: 32_768),
            3_276
        )
        // The 16,000-token setting on the same model: clamped to 3,276.
        XCTAssertEqual(
            AgentHarness.effectiveToolOutputTokenBudget(configured: 16_000, contextWindow: 32_768),
            3_276
        )
        // On a 262,144-position model the 16,000 setting fits (10% is 26,214).
        XCTAssertEqual(
            AgentHarness.effectiveToolOutputTokenBudget(configured: 16_000, contextWindow: 262_144),
            16_000
        )
        // No window known: the setting is untouched.
        XCTAssertEqual(
            AgentHarness.effectiveToolOutputTokenBudget(configured: 16_000, contextWindow: nil),
            16_000
        )
        // A tiny window still leaves the 600-token floor.
        XCTAssertEqual(
            AgentHarness.effectiveToolOutputTokenBudget(configured: 4_000, contextWindow: 1_024),
            600
        )
        // The char budget follows the clamped token budget: 3,276 tokens is
        // 8,190 characters, under the old 40,000-character allowance.
        XCTAssertEqual(
            AgentHarness.charBudget(forTokenBudget: AgentHarness.effectiveToolOutputTokenBudget(
                configured: 16_000, contextWindow: 32_768
            )),
            8_190
        )
    }

    /// The subagent in-loop compaction budget follows the model's window too.
    func testTheHeadlessLoopBudgetIsDerivedFromTheContextWindow() {
        // No window: the historical 160,000 characters.
        XCTAssertEqual(
            HeadlessAgentLoop.contextCharacterBudget(forContextWindow: nil), 160_000
        )
        // 32,768 tokens x 0.6 x 4 = 78,640 characters, less than half the
        // default and inside the model's window.
        XCTAssertEqual(
            HeadlessAgentLoop.contextCharacterBudget(forContextWindow: 32_768), 78_640
        )
        // 262,144 tokens would derive 629,145 characters, capped at 160,000.
        XCTAssertEqual(
            HeadlessAgentLoop.contextCharacterBudget(forContextWindow: 262_144), 160_000
        )
        // Never below the minimum.
        XCTAssertEqual(
            HeadlessAgentLoop.contextCharacterBudget(forContextWindow: 1_024), 24_000
        )
    }
}
