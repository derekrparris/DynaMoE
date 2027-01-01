//
//  PR155Round7ReviewTests.swift
//  DynaMoE
//
//  Regression tests for the seventh review round on PR #155 (at ff4b5fd):
//  `ContentView.renderLocalWeightsPrompt` is MainActor-isolated (no
//  `nonisolated` actor-isolation or unused-value warnings, and still renders
//  through the real body), and runner-side DeepSeek V4.1 `promptTooLong`
//  messages name the reserved position so `prompt = limit - 1` is
//  self-explanatory.
//

import XCTest
import HTTPTypes
@testable import DynaMoE

@MainActor
final class RenderLocalWeightsPromptIsolationRound7Tests: XCTestCase {

    /// Finding 1: `renderLocalWeightsPrompt` inherits `ContentView`'s MainActor
    /// isolation, so calling it synchronously from a `@MainActor` context needs
    /// no `await` and emits no actor-isolation warnings. Its output is unchanged
    /// from the `nonisolated` version (the deleted `currentSessionId` was unused).
    func testMainActorStaticRendererStillRendersRealPromptAndRebuild() {
        let reportId = UUID()
        let report = "[SUBAGENT_RESULT] id=\(reportId.uuidString) status=completed role=researcher\nFound it."
        var config = ModelConfig()
        config.modelType = "qwen3"
        config.architectures = ["Qwen3ForCausalLM"]

        let promptOnlyRow = ChatMessage(
            role: .user,
            content: "Delegated subagent result:\n\(report)",
            isPromptOnly: true
        )
        let userRow = ChatMessage(role: .user, content: "Summarize the finding.")
        let session = ChatSession(
            title: "Round 7",
            messages: [promptOnlyRow, userRow]
        )

        // Synchronous call from @MainActor: compiles only because the static
        // renderer is MainActor-isolated (not `nonisolated`).
        let rendered = ContentView.renderLocalWeightsPrompt(
            session: session,
            historyMessages: session.messages,
            sessionMode: .code,
            sendRunsAgentLoop: false,
            sessionModelName: nil,
            modelSupportsThinking: false,
            thinkingEnabled: false,
            thinkingEffortLevel: nil,
            userSystemPrompt: "You are a helpful assistant.",
            modelConfig: config,
            summary: nil,
            activeLoadedModelPath: nil,
            defaultAgentToolsEnabled: false,
            workingDirectory: nil,
            toolSet: nil,
            nemoChonkEffortLevel: nil,
            promptDialect: DeepSeekV41PromptDialect()
        )

        XCTAssertFalse(rendered.prompt.isEmpty)
        XCTAssertTrue(rendered.prompt.contains("Summarize the finding."))
        XCTAssertTrue(rendered.prompt.contains(reportId.uuidString))
        XCTAssertTrue(rendered.images.isEmpty)

        let rebuild = ContentView.rebuiltLocalPreflightPrompt(
            renderedPrompt: rendered.prompt,
            recordedReports: [report],
            relayedReports: [],
            continuationSuffix: nil,
            modelConfig: config,
            modelSupportsThinking: false,
            thinkingEnabled: false,
            promptDialect: DeepSeekV41PromptDialect()
        )
        XCTAssertEqual(rebuild.prompt, rendered.prompt)
        XCTAssertTrue(rebuild.deliverableReports.isEmpty)
    }
}

@MainActor
final class DeepSeekRunnerRefusalMessageRound7Tests: XCTestCase {

    /// Finding 2: at `prompt = limit - 1` the runner refuses because one
    /// position is reserved past the prompt for the first sampled token. The
    /// message must say so rather than leaving "needs 31 … provisioned for 32"
    /// unexplained, and must still carry the actionable remedy.
    func testDeepSeekBoundaryRefusalExplainsReservedPosition() {
        let limit = 32
        let prompt = limit - 1
        let error = DeepSeekV41TurnError.promptTooLong(promptTokens: prompt, limit: limit)
        let failure = TurnFailure.fromRunnerError(
            error,
            familyLabel: "DeepSeek V4.1",
            fallbackPrefix: "❌ DeepSeek V4.1 turn failed: ",
            isCancelled: false
        )

        XCTAssertEqual(failure.kind, .promptTooLong)
        XCTAssertFalse(failure.cancelled)
        XCTAssertTrue(
            failure.message.contains("needs \(prompt) positions for this prompt"),
            failure.message
        )
        XCTAssertTrue(
            failure.message.contains("provisioned for \(limit) positions"),
            failure.message
        )
        XCTAssertTrue(
            failure.message.contains("reserved past the prompt for the first sampled token"),
            failure.message
        )
        XCTAssertTrue(failure.message.contains("Shorten the prompt or the attachments"), failure.message)
        XCTAssertTrue(failure.message.contains("max_tokens"), failure.message)

        // Wire mapping and persistent transcript trace are unchanged.
        let apiError = ServerController.wireFailureError(failure)
        XCTAssertEqual(apiError.status, .badRequest)
        XCTAssertEqual(apiError.code, "context_length_exceeded")

        let placeholderId = UUID()
        var messages = [
            ChatMessage(id: placeholderId, role: .assistant, content: "", isThinking: true)
        ]
        XCTAssertTrue(ContentView.applyRunnerFailureToPlaceholder(
            failure, messageId: placeholderId, in: &messages
        ))
        XCTAssertEqual(messages[0].content, failure.message)
        XCTAssertFalse(messages[0].isThinking)
    }

    /// NemoChonk and Inkling 2 runners accept `prompt == limit` and refuse only
    /// `prompt > limit`, so their runner refusals must NOT claim a reserved
    /// position that their runner does not reserve.
    func testOtherFamilyRunnerRefusalsDoNotClaimAReservedPosition() {
        let errors: [Error] = [
            NemoChonkTurnError.promptTooLong(promptTokens: 33, limit: 32),
            Inkling2TurnError.promptTooLong(promptTokens: 33, limit: 32),
        ]
        for error in errors {
            let failure = TurnFailure.fromRunnerError(
                error,
                familyLabel: "Local",
                fallbackPrefix: "❌ Local turn failed: ",
                isCancelled: false
            )
            XCTAssertEqual(failure.kind, .promptTooLong)
            XCTAssertTrue(
                failure.message.contains("needs 33 positions for this prompt but its cache was provisioned for 32 positions."),
                failure.message
            )
            XCTAssertFalse(failure.message.contains("reserved past the prompt"), failure.message)
        }
    }
}
