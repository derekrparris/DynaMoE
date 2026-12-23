//
//  NemoChonkToolDialectTests.swift
//  DynaMoE
//
//  Phase 4: the v15 tool contract — the dialect's own block, the system prompt
//  that teaches it, the closer that seals a turn, and the history replay that
//  has to agree with the live continuation byte for byte.
//

import XCTest
@testable import DynaMoE

final class NemoChonkToolDialectTests: XCTestCase {

    private func config(_ modelType: String) throws -> ModelConfig {
        try JSONDecoder().decode(
            ModelConfig.self, from: Data("{\"model_type\":\"\(modelType)\"}".utf8)
        )
    }

    private let markers = NemoChonkPromptMarkers.familyDefault

    // MARK: - The dialect

    func testTheInstructionsTeachTheV15CallShape() {
        let text = NemoChonkToolDialect.instructions()
        XCTAssertTrue(text.contains(markers.toolCalls), text)
        XCTAssertTrue(text.contains(markers.args), text)
        XCTAssertTrue(text.contains("example_function_name"), text)
        XCTAssertFalse(text.contains("<tool_call>"), "must not teach ChatML's tags")
        XCTAssertFalse(text.contains("<function="), "must not teach ChatML's tags")
        XCTAssertFalse(text.contains("[im_start]"), "must not teach ChatML's tags")
    }

    func testTheRecoverySentencesNameTheV15Shape() {
        let truncated = NemoChonkToolDialect.truncatedCallInstruction()
        XCTAssertTrue(truncated.contains(markers.toolCalls), truncated)
        XCTAssertTrue(truncated.contains(markers.args), truncated)
        XCTAssertFalse(truncated.contains("<tool_call>"), truncated)
        let action = NemoChonkToolDialect.actionContinuationInstruction()
        XCTAssertTrue(action.contains(markers.toolCalls), action)
        XCTAssertTrue(action.contains(markers.args), action)
        XCTAssertFalse(action.contains("<tool_call>"), action)
    }

    func testShouldFreezeIsTheReplysOwnRule() {
        let complete = "[THINK]plan[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}"
        XCTAssertTrue(NemoChonkToolDialect.shouldFreeze(complete))
        XCTAssertFalse(NemoChonkToolDialect.shouldFreeze("[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Par"))
        XCTAssertFalse(NemoChonkToolDialect.shouldFreeze("no call here"))
        XCTAssertEqual(
            NemoChonkToolDialect.shouldFreeze(complete),
            NemoChonkReply.shouldFreeze(complete),
            "the freeze and the canonicalization must not disagree"
        )
    }

    func testCanonicalizedRewritesTheCallIntoTheSharedBlock() {
        let raw = "[THINK]plan[/THINK]Let me check.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}"
        let canonical = NemoChonkToolDialect.canonicalized(raw)
        XCTAssertEqual(
            canonical,
            "Let me check.<tool_call><function=get_weather>{\"city\": \"Paris\"}</function></tool_call>"
        )
        XCTAssertFalse(canonical.contains(markers.toolCalls), "the v15 marker is gone")
        XCTAssertFalse(canonical.contains(markers.beginThink), "the reasoning is dropped")
    }

    func testAResultTurnIsTheToolResultsBlock() {
        XCTAssertEqual(
            NemoChonkToolDialect.resultTurn(payload: "Sunny, 22C"),
            "[TOOL_RESULTS]Sunny, 22C[/TOOL_RESULTS]"
        )
    }

    func testRenderCallRebuildsTheFamilyBlockWithPythonSpelling() {
        let rendered = NemoChonkToolDialect.renderCall(
            name: "get_weather", arguments: ["city": "\"Paris\"", "days": "3"]
        )
        XCTAssertEqual(
            rendered,
            "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", \"days\": 3}"
        )
    }

    // MARK: - The system prompt

    func testTheSystemPromptTeachesTheV15ShapeNotChatML() throws {
        let model = try config("mistral_large5")
        let prompt = AgentHarness.shared.buildSystemPrompt(
            baseSystem: "You are helpful.",
            isNemoChonkModel: true
        )
        XCTAssertTrue(prompt.contains(NemoChonkToolDialect.instructions()), prompt)
        XCTAssertTrue(prompt.contains(markers.toolCalls), prompt)
        XCTAssertFalse(
            prompt.contains("Function calls MUST follow the specified format: the literal \"call:\""),
            "the Gemma 4 call shape must not be taught"
        )
    }

    func testTheWorkerSystemPromptTeachesTheV15Shape() throws {
        let model = try config("mistral_large5")
        let prompt = AgentHarness.shared.buildWorkerSystemPrompt(
            baseSystem: "You are helpful.",
            role: "researcher",
            mode: .code,
            isNemoChonkModel: true
        )
        XCTAssertTrue(prompt.contains(NemoChonkToolDialect.instructions()), prompt)
    }

    func testTheRecoverySentencesAreChosenByFamily() throws {
        let model = try config("mistral_large5")
        XCTAssertEqual(
            AgentHarness.truncatedToolCallInstruction(modelConfig: model),
            NemoChonkToolDialect.truncatedCallInstruction()
        )
        XCTAssertEqual(
            AgentHarness.actionContinuationInstruction(modelConfig: model),
            NemoChonkToolDialect.actionContinuationInstruction()
        )
    }

    // MARK: - The closer and the instruction frame

    func testTheCloserIsTheV15EndOfText() throws {
        let model = try config("mistral_large5")
        XCTAssertEqual(
            ChatPromptFormatter.assistantTurnCloseTag(modelConfig: model),
            "</s>"
        )
        XCTAssertEqual(
            ChatPromptFormatter.assistantTurnTerminator(modelConfig: model),
            "</s>"
        )
    }

    func testAHarnessInstructionIsAUserTurnWithNoSeparator() throws {
        let model = try config("mistral_large5")
        let suffix = ChatPromptFormatter.harnessInstructionSuffix(
            "Re-emit the call.", modelConfig: model, in: .insideAssistantTurn
        )
        XCTAssertEqual(suffix, "[INST]Re-emit the call.[/INST]")
        let after = ChatPromptFormatter.harnessInstructionSuffix(
            "Write the answer.", modelConfig: model, in: .afterSealedTurn
        )
        XCTAssertEqual(after, "[INST]Write the answer.[/INST]")
    }

    // MARK: - History replay

    func testAStoredToolCallTurnReplaysAsTheV15Block() throws {
        let model = try config("mistral_large5")
        let turns: [ChatPromptFormatter.ConversationTurn] = [
            .init(role: .user, text: "Weather?"),
            .init(role: .assistant, text: "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}"),
            .init(role: .user, text: "Sunny, 22C", kind: .toolResult(name: "get_weather")),
        ]
        let rendered = ChatPromptFormatter.formatConversation(
            turns: turns, cleanSystem: "", thinkingEnabled: true,
            modelSupportsThinking: true, modelConfig: model
        )
        XCTAssertEqual(
            rendered,
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
                + "[INST]Weather?[/INST]"
                + "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>"
                + "[TOOL_RESULTS]Sunny, 22C[/TOOL_RESULTS]"
        )
    }

    /// A live continuation and a history rebuild of the same turn must be the
    /// same bytes: the pin is only reusable if they agree.
    func testTheLiveContinuationSuffixEqualsTheHistoryRebuild() throws {
        let model = try config("mistral_large5")
        let call = "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}"
        let result = "Sunny, 22C"
        // The live path: the prompt the pin recorded, the model's own call, the
        // closer, then the result block.
        let live = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
            + "[INST]Weather?[/INST]" + call + "</s>"
            + NemoChonkToolDialect.resultTurn(payload: result)
        // The rebuild: the same conversation through `formatConversation`.
        let rebuilt = ChatPromptFormatter.formatConversation(
            turns: [
                .init(role: .user, text: "Weather?"),
                .init(role: .assistant, text: call),
                .init(role: .user, text: result, kind: .toolResult(name: "get_weather")),
            ],
            cleanSystem: "", thinkingEnabled: true,
            modelSupportsThinking: true, modelConfig: model
        )
        XCTAssertEqual(live, rebuilt)
    }

    // MARK: - The server's tool declarations

    func testTheServerWithholdsTheGenericDeclarationAndPassesTheV15Tools() throws {
        let model = try config("mistral_large5")
        let tools = [NemoChonkToolDeclaration(
            name: "get_weather", description: "Get weather",
            parametersJSON: "{\"type\": \"object\"}"
        )]
        let body = try ChatPromptFormatter.renderedSystemBody(
            cleanSystem: "You are helpful.",
            thinkingEnabled: true,
            thinkingEffort: nil,
            modelConfig: model,
            nemoChonkTools: tools
        )
        XCTAssertTrue(body.contains("[AVAILABLE_TOOLS]"), body)
        XCTAssertTrue(body.contains("\"name\": \"get_weather\""), body)
        XCTAssertTrue(body.contains("[MODEL_SETTINGS]"), body)
    }
}
