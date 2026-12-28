//
//  NemoChonkToolDialectTests.swift
//  DynaMoE
//
//  Phase 4: the v15 tool contract — the dialect's own block, the system prompt
//  that teaches it, the closer that seals a turn, and the history replay that
//  has to agree with the live continuation byte for byte.
//

import XCTest
import HTTPTypes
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
        // A call spelled inside the reasoning block is not a call (the system
        // prompt's worked example is one a thinking model can echo).
        XCTAssertFalse(NemoChonkToolDialect.shouldFreeze(
            "[THINK]Try [TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"} then answer[/THINK]4"
        ))
        // An open payload holds its nested markers as data.
        XCTAssertFalse(NemoChonkToolDialect.shouldFreeze(
            "[TOOL_CALLS]write[ARGS]{\"content\": \"[TOOL_CALLS]b[ARGS]{}\""
        ))
        XCTAssertTrue(NemoChonkToolDialect.shouldFreeze(
            "[THINK]plan[/THINK][TOOL_CALLS]a[ARGS]{\"x\": 1}[TOOL_CALLS]b[ARGS]{\"y\": 2}"
        ))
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

    // MARK: - The tool-result continuation

    /// The live continuation after a tool result must be the v15 result block,
    /// NOT the ChatML fallback.
    ///
    /// This is the bug the operator reported: `framedToolResponses` had no
    /// NemoChonk arm, so a post-tool turn fell into `formatToolResponseTurn` and
    /// spliced `[im_start]user` + `[tool_response]` + `[im_start]assistant\n<think>`
    /// into a prompt whose template has no assistant prefix. The injected
    /// `<think>` opened a reasoning channel the checkpoint never saw in training,
    /// so the model wrote its reasoning with NO `[THINK]` opener and only a
    /// `[/THINK]` closer -- and `NemoChonkReply.split` then read the whole
    /// reasoning block as answer text, putting it in the bubble.
    func testTheToolResultContinuationIsTheV15BlockNotChatML() throws {
        let resultJSON = AgentHarness.toolSuccessJSON(
            tool: "web_search", data: ["count": 4]
        )
        let turn = AgentHarness.shared.formatNemoChonkToolResponseTurn(responses: [resultJSON])

        XCTAssertTrue(turn.hasPrefix(markers.beginToolResults), turn)
        XCTAssertTrue(turn.hasSuffix(markers.endToolResults), turn)
        XCTAssertFalse(turn.contains("[im_start]"), "ChatML leaked into the v15 continuation: \(turn)")
        XCTAssertFalse(turn.contains("[im_end]"), "ChatML leaked into the v15 continuation: \(turn)")
        XCTAssertFalse(turn.contains("[tool_response]"), "ChatML leaked into the v15 continuation: \(turn)")
        XCTAssertFalse(turn.contains("<think>"), "an assistant prefix leaked into the v15 continuation: \(turn)")
    }

    /// One result block per result, in order, with no separator between them --
    /// the template writes no whitespace between messages.
    func testTwoResultsRenderAsTwoAdjacentBlocks() {
        let a = AgentHarness.toolSuccessJSON(tool: "web_search", data: ["count": 1])
        let b = AgentHarness.toolSuccessJSON(tool: "web_fetch", data: ["chars": 10])
        let payloadA = AgentHarness.renderToolResultForModel(a)
        let payloadB = AgentHarness.renderToolResultForModel(b)
        let turn = AgentHarness.shared.formatNemoChonkToolResponseTurn(responses: [a, b])
        // The whole string, not just the marker counts: order and payloads
        // are the contract, and a swapped pair would pass a count check.
        XCTAssertEqual(
            turn,
            markers.beginToolResults + payloadA + markers.endToolResults
                + markers.beginToolResults + payloadB + markers.endToolResults,
            "one block per result, in order, with its own payload: \(turn)"
        )
        XCTAssertTrue(turn.contains("web_search"), turn)
        XCTAssertTrue(turn.contains("web_fetch"), turn)
        XCTAssertLessThan(
            turn.range(of: "web_search")!.lowerBound,
            turn.range(of: "web_fetch")!.lowerBound,
            "results keep their order"
        )
    }

    /// The live continuation and the history rebuild must be the same bytes, or
    /// a post-tool turn can never extend its pin.
    func testTheNemoChonkLiveContinuationMatchesTheHistoryRebuild() throws {
        let model = try config("mistral_large5")
        let call = "[TOOL_CALLS]web_search[ARGS]{\"query\": \"x\"}"
        let resultJSON = AgentHarness.toolSuccessJSON(tool: "web_search", data: ["count": 4])
        let payload = AgentHarness.renderToolResultForModel(resultJSON)

        let live = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
            + "[INST]Search[/INST]" + call + "</s>"
            + AgentHarness.shared.formatNemoChonkToolResponseTurn(responses: [resultJSON])
        let rebuilt = ChatPromptFormatter.formatConversation(
            turns: [
                .init(role: .user, text: "Search"),
                .init(role: .assistant, text: call),
                .init(role: .user, text: payload, kind: .toolResult(name: "web_search")),
            ],
            cleanSystem: "", thinkingEnabled: true,
            modelSupportsThinking: true, modelConfig: model
        )
        XCTAssertEqual(live, rebuilt)
    }

    /// A `[/THINK]` with no `[THINK]` open is dropped, never rendered as answer
    /// text -- and the text before it stays where the walker already put it, so
    /// the snapshot never shrinks.
    func testAStrayThinkCloserIsDroppedNotRendered() {
        let parts = NemoChonkReply.split(
            "Fetch.[/THINK]<tool_call><function=web_fetch>{\"url\": \"https://x\"}</function></tool_call>"
        )
        XCTAssertFalse(parts.content.contains("[/THINK]"), parts.content.debugDescription)
        XCTAssertFalse(parts.reasoning.contains("[/THINK]"), parts.reasoning.debugDescription)
        XCTAssertTrue(
            parts.content.contains(NemoChonkReply.canonicalOpen), parts.content.debugDescription
        )
    }

    /// The append-only contract over the shape a stray closer produces: every
    /// streaming prefix's reduction is a prefix of the next frame's. A shrink
    /// stalls `ServerController.safeStreamDelta` for the rest of the turn.
    func testTheReductionIsAppendOnlyWithAStrayCloser() {
        let full = "Fetch.[/THINK]<tool_call><function=web_fetch>{\"url\": \"https://x\"}</function></tool_call>"
        var previous = NemoChonkReplyParts(reasoning: "", content: "", recognized: true, isThinking: false)
        var index = full.startIndex
        while index < full.endIndex {
            index = full.index(after: index)
            let frame = NemoChonkReply.split(String(full[..<index]), isFinal: false)
            XCTAssertTrue(
                frame.reasoning.hasPrefix(previous.reasoning),
                "reasoning shrank at \(full[..<index])"
            )
            XCTAssertTrue(
                frame.content.hasPrefix(previous.content),
                "content shrank at \(full[..<index])"
            )
            previous = frame
        }
    }

    /// A call whose JSON carries the closer as DATA still parses: the closer
    /// inside a quoted value is not structure.
    func testACloserInsideACallPayloadIsData() {
        let parts = NemoChonkReply.split(
            "[THINK]t[/THINK][TOOL_CALLS]write[ARGS]{\"content\": \"[/THINK]\"}</s>"
        )
        XCTAssertEqual(parts.reasoning, "t")
        XCTAssertTrue(
            parts.content.contains(NemoChonkReply.canonicalOpen), parts.content.debugDescription
        )
        XCTAssertTrue(parts.content.contains("[/THINK]"), "the payload's own bytes must survive")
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
        // The withholding itself: `buildTurnPlan` asks this one rule whether
        // to drop the generic tagged-form paragraph. A test that only rendered
        // the body would stay green if the NemoChonk arm were removed.
        XCTAssertTrue(
            ServerController.declaresToolsInTemplate(model),
            "the v15 template declares tools itself"
        )
        XCTAssertTrue(
            ServerController.declaresToolsInTemplate(try config("inkling2_loop")),
            "Inkling 2's template declares tools itself"
        )
        XCTAssertFalse(
            ServerController.declaresToolsInTemplate(try config("llama")),
            "every other family keeps the generic declaration in the system prompt"
        )
        XCTAssertFalse(ServerController.declaresToolsInTemplate(nil))
    }

    /// A live `tools_load`/`tools_unload` rewrites BOTH the harness `<tools>`
    /// section and the v15 `[AVAILABLE_TOOLS]` block, so the two surfaces
    /// cannot disagree mid-run.
    @MainActor
    func testRefreshingLoadedToolsRewritesTheV15DeclarationBlock() throws {
        let harness = AgentHarness.shared
        let prompt = NemoChonkPrompt()
        let baseSystem = harness.buildSystemPrompt(
            baseSystem: "You are helpful.", isNemoChonkModel: true
        )
        // Rendered with NO tools: the v15 prompt has the settings block but no
        // declarations.
        let rendered = try prompt.render(turns: [.system(baseSystem), .user("Hello")])
        XCTAssertFalse(rendered.contains("[AVAILABLE_TOOLS]"), "precondition")
        // The harness has its core tools loaded, so the refresh must insert a
        // declaration block before the settings block.
        let refreshed = harness.refreshingLoadedToolsSection(
            inPrompt: rendered, mode: .code, isNemoChonkModel: true
        )
        XCTAssertTrue(refreshed.contains("[AVAILABLE_TOOLS]"), refreshed)
        XCTAssertTrue(refreshed.contains("\"name\": \"shell_run\""), refreshed)
        let settingsIndex = try XCTUnwrap(refreshed.range(of: "[MODEL_SETTINGS]")?.lowerBound)
        let toolsIndex = try XCTUnwrap(refreshed.range(of: "[AVAILABLE_TOOLS]")?.lowerBound)
        XCTAssertLessThan(toolsIndex, settingsIndex, "tools come before settings")
        // Other families do not get the v15 block.
        let other = harness.refreshingLoadedToolsSection(
            inPrompt: rendered, mode: .code, isNemoChonkModel: false
        )
        XCTAssertFalse(other.contains("[AVAILABLE_TOOLS]"), other)
        // A second refresh is idempotent.
        XCTAssertEqual(
            harness.refreshingLoadedToolsSection(
                inPrompt: refreshed, mode: .code, isNemoChonkModel: true
            ),
            refreshed
        )
    }

    /// The protocol mapping of a malformed tool declaration: the client-facing
    /// message may echo the schema text, but the log-safe message (what the
    /// request log persists even when body capture is off) must not.
    func testAMalformedToolDeclarationIsMappedToABadRequestWithALogSafeMessage() throws {
        let schemaText = "SECRET_SCHEMA_TEXT"
        let mapped = try XCTUnwrap(
            ServerController.mappingPlanningError(
                NemoChonkPromptError.invalidArgumentsJSON(schemaText)
            ) as? ServerAPIError
        )
        XCTAssertEqual(mapped.status.code, 400)
        XCTAssertTrue(mapped.message.contains(schemaText), mapped.message)
        XCTAssertFalse(
            mapped.recordableMessage.contains(schemaText),
            "the request log must not persist the schema text: \(mapped.recordableMessage)"
        )
        // Vision/binding errors are CustomStringConvertible, not LocalizedError:
        // the mapping must render their own description, not the generic
        // NSError text.
        let vision = try XCTUnwrap(
            ServerController.mappingPlanningError(
                NemoChonkVisionError.invalidImageTokenID(-1)
            ) as? ServerAPIError
        )
        XCTAssertEqual(vision.status.code, 400)
        XCTAssertTrue(
            vision.message.contains(String(describing: NemoChonkVisionError.invalidImageTokenID(-1))),
            vision.message
        )
        XCTAssertFalse(vision.message.contains("The operation couldn’t be completed"), vision.message)
    }
}
