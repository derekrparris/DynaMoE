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
    /// A client's echo of a turn's reasoning must re-render to the bytes the pin
    /// recorded, or a long session loses its prefix at the FIRST assistant turn.
    ///
    /// `ServerTurnMemory` keeps only the LATEST record, so in a three-turn
    /// conversation the earlier assistant turns are rendered from what the
    /// client echoed. Both adapters fold a client's `reasoning_content` back in
    /// as `reasoning + "</think>" + "\n\n" + answer` (and inline-reasoning mode
    /// emits the same shape). This family writes `[THINK]...[/THINK]`, so
    /// without a branch for that fold the echo renders as plain content: the
    /// prompt diverges at the first assistant turn and `cached_tokens` is nil
    /// on turn three.
    func testAClientEchoOfReasoningReRendersToThePinnedBytes() throws {
        let model = try config("mistral_large5")
        let reasoning = "two plus two is four"
        let answer = "4"
        // What the model wrote, and what the pin holds.
        let raw = "[THINK]" + reasoning + "[/THINK]" + answer
        let parts = NemoChonkReply.split(raw)
        XCTAssertEqual(parts.reasoning, reasoning)
        XCTAssertEqual(parts.content, answer)

        // What a stateless client echoes back: the visible answer, with the
        // reasoning folded ahead of it the way both adapters do.
        let echo = reasoning + TurnTextSplitter.canonicalReasoningCloseTag + "\n\n" + answer
        let fromRaw = ChatPromptFormatter.formatConversation(
            turns: [
                .init(role: .user, text: "What is 2+2?"),
                .init(role: .assistant, text: raw),
                .init(role: .user, text: "And 3+3?"),
            ],
            cleanSystem: "", thinkingEnabled: true,
            modelSupportsThinking: true, modelConfig: model
        )
        let fromEcho = ChatPromptFormatter.formatConversation(
            turns: [
                .init(role: .user, text: "What is 2+2?"),
                .init(role: .assistant, text: echo),
                .init(role: .user, text: "And 3+3?"),
            ],
            cleanSystem: "", thinkingEnabled: true,
            modelSupportsThinking: true, modelConfig: model
        )
        XCTAssertEqual(
            fromEcho, fromRaw,
            "the echo must re-render to the pinned bytes, or turn three re-prefills"
        )
    }

    /// The history rebuild must not render a stored tool turn's call TWICE.
    ///
    /// `ContentView`'s NemoChonk branch builds an assistant turn from the stored
    /// message: `thinkingContent` as `[THINK]...[/THINK]`, `content` verbatim,
    /// then the record's own `[TOOL_CALLS]` block. The reply's `content` ALREADY
    /// carries the call as the canonical block, so without stripping it the
    /// prompt holds the call twice -- once as prose, once as the family's own
    /// block -- and the rebuilt turn no longer matches the generation the pin
    /// recorded.
    func testTheContentViewRebuildDoesNotRenderTheCallTwice() throws {
        let model = try config("mistral_large5")
        let markers = NemoChonkPromptMarkers.familyDefault
        // What the reply reducer puts in `content` for a tool turn.
        let storedContent = NemoChonkReply.split(
            "[THINK]let me look[/THINK][TOOL_CALLS]read_file[ARGS]{\"path\": \"/tmp/a\"}"
        ).content
        XCTAssertTrue(storedContent.contains("[tool_call]"), "precondition: the canonical block")

        // Exactly what ContentView builds, through the helper it calls.
        let record = ToolCallRecord(
            name: "read_file",
            arguments: ["path": "\"/tmp/a\""],
            rawArguments: "{\"path\": \"/tmp/a\"}"
        )
        let body = ContentView.nemoChonkRebuiltAssistantBody(
            thinking: "let me look",
            content: storedContent,
            calls: [record]
        )

        let rendered = ChatPromptFormatter.formatConversation(
            turns: [
                .init(role: .user, text: "Read /tmp/a"),
                .init(role: .assistant, text: body),
                .init(role: .user, text: "done", kind: .toolResult(name: "read_file")),
            ],
            cleanSystem: "", thinkingEnabled: true,
            modelSupportsThinking: true, modelConfig: model
        )
        XCTAssertEqual(
            rendered.components(separatedBy: markers.toolCalls).count - 1, 1,
            "the call is in the prompt more than once: \(rendered.debugDescription)"
        )
        XCTAssertFalse(rendered.contains("[tool_call]"), "a canonical block survived into the prompt")
    }

    // MARK: - The operator's effort override

    /// The override reaches the rendered prompt, not just the enum: this is the
    /// byte the model reads.
    func testTheOverrideReachesTheRenderedSettingsBlock() throws {
        let model = try config("mistral_large5")
        let rendered = ChatPromptFormatter.formatPrompt(
            prompt: "Hi",
            cleanSystem: "",
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: model,
            nemoChonkEffortOverride: .max
        )
        XCTAssertEqual(
            rendered,
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]Hi[/INST]"
        )
    }

    /// The digest that decides whether a recorded turn is still valid has to
    /// see the same effort the render did, or a level change leaves a
    /// generation trusted under a prompt it was never produced with.
    func testTheOverrideReachesTheDigestSystemBody() throws {
        let model = try config("mistral_large5")
        let body = try ChatPromptFormatter.renderedSystemBody(
            cleanSystem: "",
            thinkingEnabled: true,
            thinkingEffort: .high,
            modelConfig: model,
            nemoChonkEffortOverride: .max
        )
        XCTAssertTrue(
            body.contains("{\"reasoning_effort\": \"max\"}"),
            "the digest body must carry the overridden effort: \(body.debugDescription)"
        )
    }

    /// The same override reaches the multi-turn renderer, which is the one the
    /// history rebuild and the API server's conversation path use.
    func testTheOverrideReachesTheConversationRenderer() throws {
        let model = try config("mistral_large5")
        let rendered = ChatPromptFormatter.formatConversation(
            turns: [
                .init(role: .user, text: "Hi"),
                .init(role: .assistant, text: "Hello"),
                .init(role: .user, text: "Again"),
            ],
            cleanSystem: "",
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: model,
            nemoChonkEffortOverride: .max
        )
        XCTAssertTrue(
            rendered.hasPrefix(
                "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS]"
            ),
            rendered
        )
    }

}
