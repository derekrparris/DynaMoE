//
//  NemoChonkFormatterTests.swift
//  DynaMoE
//
//  ChatPromptFormatter's NemoChonk branch: the v15 template through the same
//  front door the chat UI and the API server use.
//

import XCTest
@testable import DynaMoE

final class NemoChonkFormatterTests: XCTestCase {

    private func config(_ modelType: String) throws -> ModelConfig {
        try JSONDecoder().decode(ModelConfig.self, from: Data("{\"model_type\":\"\(modelType)\"}".utf8))
    }

    func testAPlainTurnRendersTheV15Template() throws {
        let model = try config("mistral_large5")
        XCTAssertTrue(model.isNemoChonkModel)
        let rendered = ChatPromptFormatter.formatPrompt(
            prompt: "Hello",
            cleanSystem: "",
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: model
        )
        XCTAssertEqual(
            rendered,
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hello[/INST]"
        )
    }

    func testThinkingOffRendersLowEffort() throws {
        let model = try config("mistral_large5")
        let rendered = ChatPromptFormatter.formatPrompt(
            prompt: "Hi",
            cleanSystem: "",
            thinkingEnabled: false,
            modelSupportsThinking: true,
            modelConfig: model
        )
        XCTAssertEqual(
            rendered,
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST]"
        )
    }

    func testASystemPromptAndToolsRenderInOrder() throws {
        let model = try config("mistral_large5")
        let tools = [NemoChonkToolDeclaration(
            name: "get_weather", description: "Get weather",
            parametersJSON: "{\"type\": \"object\"}"
        )]
        let rendered = ChatPromptFormatter.formatPrompt(
            prompt: "Hi",
            cleanSystem: "You are helpful.",
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: model,
            nemoChonkTools: tools
        )
        XCTAssertEqual(
            rendered,
            "<s>[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT]"
                + "[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", "
                + "\"description\": \"Get weather\", \"parameters\": {\"type\": \"object\"}}}][/AVAILABLE_TOOLS]"
                + "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST]"
        )
    }

    func testAConversationReplaysAssistantTurnsWithEos() throws {
        let model = try config("mistral_large5")
        let turns: [ChatPromptFormatter.ConversationTurn] = [
            .init(role: .user, text: "Hi"),
            .init(role: .assistant, text: "[THINK]greeting[/THINK]Hello!"),
            .init(role: .user, text: "How are you?"),
        ]
        let rendered = ChatPromptFormatter.formatConversation(
            turns: turns,
            cleanSystem: "",
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: model
        )
        XCTAssertEqual(
            rendered,
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
                + "[INST]Hi[/INST][THINK]greeting[/THINK]Hello!</s>[INST]How are you?[/INST]"
        )
    }

    func testAToolResultTurnRendersTheToolResultsBlock() throws {
        let model = try config("mistral_large5")
        let turns: [ChatPromptFormatter.ConversationTurn] = [
            .init(role: .user, text: "Weather?"),
            .init(role: .assistant, text: "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}"),
            .init(role: .user, text: "Sunny, 22C", kind: .toolResult(name: "get_weather")),
        ]
        let rendered = ChatPromptFormatter.formatConversation(
            turns: turns,
            cleanSystem: "",
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: model
        )
        XCTAssertEqual(
            rendered,
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
                + "[INST]Weather?[/INST]"
                + "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>"
                + "[TOOL_RESULTS]Sunny, 22C[/TOOL_RESULTS]"
        )
    }
}
