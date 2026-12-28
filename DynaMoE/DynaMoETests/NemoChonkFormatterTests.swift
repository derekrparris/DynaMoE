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
        XCTAssertTrue(storedContent.contains("<tool_call>"), "precondition: the canonical block")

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
        XCTAssertFalse(rendered.contains("<tool_call>"), "a canonical block survived into the prompt")
    }

    /// A closing tag in an argument must survive the WHOLE path the app takes,
    /// not just `canonicalCalls`.
    ///
    /// `canonicalBlock` escapes `</` as `<\/` so a non-JSON-aware consumer's
    /// non-greedy closer cannot end the block inside a string argument. The
    /// engine's parse path is `StreamingToolParser.parseStreamingToolCalls`,
    /// which takes the `<function=...>` body VERBATIM as `rawArguments` --
    /// and `rawArguments` is what `ContentView.nemoChonkRebuiltAssistantBody`
    /// writes back into the prompt. Without the undo the rebuilt prompt
    /// carried `<\/div>` where the model wrote `</div>`, and the live
    /// continuation (which splices the model's own generated ids) did not, so
    /// the prefix pin was lost on any call whose argument held a closing tag.
    ///
    /// The existing round-trip test only exercised `canonicalCalls`, which is
    /// not the path the in-app rebuild uses.
    @MainActor
    func testAClosingTagArgumentReachesTheRebuiltPromptAsTheModelWroteIt() {
        let json = "{\"content\": \"</div>\"}"
        let raw = "[TOOL_CALLS]write[ARGS]" + json
        let parts = NemoChonkReply.split(raw)
        XCTAssertTrue(parts.recognized)

        // The engine's own path -- the function its NemoChonk branch calls,
        // not a copy of it.
        let parsed = NemoChonkReply.parsedCalls(from: parts.content)
        XCTAssertEqual(parsed.calls.count, 1, "\(parsed.brokenFragments)")
        XCTAssertEqual(parsed.calls.first?.arguments["content"] as? String, "</div>")
        XCTAssertEqual(parsed.calls.first?.rawArguments, json)
        let calls = parsed.calls

        // And the record the app stores, rebuilt into the prompt.
        let record = ToolCallRecord(
            name: calls[0].name,
            arguments: ["content": "</div>"],
            rawArguments: calls[0].rawArguments
        )
        let body = ContentView.nemoChonkRebuiltAssistantBody(
            thinking: nil, content: parts.content, calls: [record]
        )
        XCTAssertEqual(
            body, raw,
            "the rebuilt turn must be the bytes the model wrote, not the block's escape"
        )
        XCTAssertFalse(body.contains("<\\/"), body.debugDescription)
    }

    /// The stored RAW generation replays byte-for-byte: the display fields
    /// are trimmed and `split` strips framing, so a turn rebuilt from them lost
    /// `[THINK]plan[/THINK]\nAnswer`'s newline and dropped an empty
    /// `[THINK][/THINK]`, moving the prefix pin at that turn and re-prefilling
    /// the whole conversation from the next one on.
    func testARawAssistantTurnReplaysByteForByteBesideTheTrimmedDisplay() throws {
        let model = try config("mistral_large5")
        let raw = "[THINK]plan[/THINK]\nAnswer"
        let turn = ContentView.nemoChonkRebuiltAssistantTurn(
            rawGeneration: raw, thinking: " plan ", content: " Answer ", calls: []
        )
        XCTAssertTrue(turn.verbatimAssistantRendering)
        XCTAssertEqual(turn.text, raw, "the raw generation is the turn, not the trimmed display")
        let rendered = ChatPromptFormatter.formatConversation(
            turns: [
                .init(role: .user, text: "Hi"),
                turn,
                .init(role: .user, text: "Again"),
            ],
            cleanSystem: "", thinkingEnabled: true,
            modelSupportsThinking: true, modelConfig: model
        )
        XCTAssertTrue(
            rendered.contains("[INST]Hi[/INST][THINK]plan[/THINK]\nAnswer</s>[INST]Again[/INST]"),
            rendered.debugDescription
        )

        // An empty [THINK][/THINK] is a block the model wrote: dropping it
        // would move the pin just as surely as trimming the newline.
        let emptyThink = "[THINK][/THINK]Answer"
        let emptyTurn = ContentView.nemoChonkRebuiltAssistantTurn(
            rawGeneration: emptyThink, thinking: "", content: "Answer", calls: []
        )
        let withEmptyThink = ChatPromptFormatter.formatConversation(
            turns: [.init(role: .user, text: "Hi"), emptyTurn, .init(role: .user, text: "Again")],
            cleanSystem: "", thinkingEnabled: true,
            modelSupportsThinking: true, modelConfig: model
        )
        XCTAssertTrue(
            withEmptyThink.contains("[THINK][/THINK]Answer</s>"), withEmptyThink.debugDescription
        )

        // No stored raw generation falls back to the display rebuild, as before.
        let fallback = ContentView.nemoChonkRebuiltAssistantTurn(
            rawGeneration: nil, thinking: "plan", content: "Answer", calls: []
        )
        XCTAssertFalse(fallback.verbatimAssistantRendering)
        XCTAssertEqual(fallback.text, "[THINK]plan[/THINK]Answer")
    }

    /// A raw generation that already carries the closer is not closed twice.
    func testARawAssistantTurnIsClosedExactlyOnce() throws {
        let prompt = try NemoChonkPrompt().render(turn: .assistantRaw("Answer</s>"))
        XCTAssertEqual(prompt, "Answer</s>")
        XCTAssertEqual(try NemoChonkPrompt().render(turn: .assistantRaw("Answer")), "Answer</s>")
    }

    /// The stored message carries the raw generation through a session file,
    /// and an older file without the key still decodes.
    func testChatMessageStoresItsRawGenerationAndOlderFilesDecode() throws {
        let message = ChatMessage(
            role: .assistant, content: "Answer", thinkingContent: "plan",
            rawGeneration: "[THINK]plan[/THINK]\nAnswer"
        )
        let data = try JSONEncoder().encode(message)
        let decoded = try JSONDecoder().decode(ChatMessage.self, from: data)
        XCTAssertEqual(decoded.rawGeneration, "[THINK]plan[/THINK]\nAnswer")

        var object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )
        object.removeValue(forKey: "rawGeneration")
        let legacy = try JSONSerialization.data(withJSONObject: object)
        let legacyDecoded = try JSONDecoder().decode(ChatMessage.self, from: legacy)
        XCTAssertNil(legacyDecoded.rawGeneration)
    }

    /// The subagent rebuild keeps the raw generation too, so a spawned run's
    /// next step extends its pinned prefix instead of re-prefilling.
    @MainActor
    func testTheSubagentRebuildUsesTheRawGenerationWhenTheBackendKeptIt() throws {
        let model = try config("mistral_large5")
        let raw = "[THINK]plan[/THINK]\nAnswer"
        let turns = LocalAgentBackend.conversationTurns(from: [
            .user("hi"),
            .assistant(text: "Answer", thinking: "plan", calls: [], rawText: raw),
            .user("again"),
        ], isNemoChonk: true)
        XCTAssertTrue(turns[1].verbatimAssistantRendering)
        XCTAssertEqual(turns[1].text, raw)
        let rendered = ChatPromptFormatter.formatConversation(
            turns: turns, cleanSystem: "", thinkingEnabled: true,
            modelSupportsThinking: true, modelConfig: model
        )
        XCTAssertTrue(
            rendered.contains("[INST]hi[/INST][THINK]plan[/THINK]\nAnswer</s>"),
            rendered.debugDescription
        )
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
            nemoChonkEffortLevel: .max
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
            nemoChonkEffortLevel: .max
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
            nemoChonkEffortLevel: .max
        )
        XCTAssertTrue(
            rendered.hasPrefix(
                "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS]"
            ),
            rendered
        )
    }

    /// A plain user prompt that merely STARTS with `<s>` (the HTML
    /// strikethrough tag) must still be rendered through the template: the
    /// probe used to be `hasPrefix("<s>")` alone, so such a prompt bypassed
    /// `NemoChonkPrompt.render` and dropped the system prompt, the tools and
    /// the `[MODEL_SETTINGS]` block.
    func testAPromptStartingWithTheStrikethroughTagIsStillTemplated() throws {
        let model = try config("mistral_large5")
        let rendered = ChatPromptFormatter.formatPrompt(
            prompt: "<s>struck</s> text",
            cleanSystem: "be careful",
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: model,
            nemoChonkTools: [NemoChonkToolDeclaration(
                name: "get_weather", description: "Get weather",
                parametersJSON: "{\"type\": \"object\"}"
            )]
        )
        XCTAssertTrue(rendered.hasPrefix("<s>[SYSTEM_PROMPT]be careful[/SYSTEM_PROMPT]"), rendered)
        XCTAssertTrue(rendered.contains("[AVAILABLE_TOOLS]"), rendered)
        XCTAssertTrue(rendered.contains("[MODEL_SETTINGS]"), rendered)
        XCTAssertTrue(rendered.contains("[INST]"), rendered)
    }

    /// A prompt that IS a rendering of the template still passes through
    /// verbatim: the probe requires one of the blocks a rendering writes
    /// immediately after the BOS (`[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]` or
    /// `[MODEL_SETTINGS]`).
    func testAnAlreadyTemplatedPromptPassesThroughVerbatim() throws {
        let model = try config("mistral_large5")
        let already = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST]"
        let rendered = ChatPromptFormatter.formatPrompt(
            prompt: already,
            cleanSystem: "be careful",
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: model
        )
        XCTAssertEqual(rendered, already)
    }

    /// The probe is a PREFIX test over the blocks a rendering opens with, not a
    /// `contains`: a prompt that starts with `<s>` and later QUOTES `[INST]` (a
    /// pasted transcript) is a plain user turn and must be rendered through the
    /// template, or the system prompt, the tools and the `[MODEL_SETTINGS]`
    /// block are dropped.
    func testAPromptThatQuotesATurnMarkerAfterTheBosIsStillTemplated() throws {
        let model = try config("mistral_large5")
        let quoted = "<s>here is a transcript: [INST]hi[/INST]"
        XCTAssertFalse(
            ChatPromptFormatter.isAlreadyNemoChonkTemplated(quoted),
            "a quoted [INST] after the BOS is not a rendered prompt"
        )
        let rendered = ChatPromptFormatter.formatPrompt(
            prompt: quoted,
            cleanSystem: "be careful",
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: model,
            nemoChonkTools: [NemoChonkToolDeclaration(
                name: "get_weather", description: "Get weather",
                parametersJSON: "{\"type\": \"object\"}"
            )]
        )
        XCTAssertTrue(rendered.hasPrefix("<s>[SYSTEM_PROMPT]be careful[/SYSTEM_PROMPT]"), rendered)
        XCTAssertTrue(rendered.contains("[AVAILABLE_TOOLS]"), rendered)
        XCTAssertTrue(rendered.contains("[MODEL_SETTINGS]"), rendered)
        XCTAssertTrue(rendered.contains("[INST]"), rendered)
    }

    /// The probe's own truth table: every shape a `NemoChonkPrompt.render`
    /// opens with is accepted, and nothing else is.
    func testTheAlreadyTemplatedProbeIsAPrefixTestOverTheOpeningBlocks() throws {
        let markers = NemoChonkPromptMarkers.familyDefault
        // The three openings a rendering can have, in the renderer's own order.
        XCTAssertTrue(ChatPromptFormatter.isAlreadyNemoChonkTemplated(
            markers.beginOfText + markers.beginSystem + "s" + markers.endSystem))
        XCTAssertTrue(ChatPromptFormatter.isAlreadyNemoChonkTemplated(
            markers.beginOfText + markers.beginTools + "[]" + markers.endTools))
        XCTAssertTrue(ChatPromptFormatter.isAlreadyNemoChonkTemplated(
            markers.beginOfText + markers.beginModelSettings + "{}" + markers.endModelSettings))
        // Leading whitespace is dropped before the test, the way the siblings do.
        XCTAssertTrue(ChatPromptFormatter.isAlreadyNemoChonkTemplated(
            "  \n" + markers.beginOfText + markers.beginModelSettings
                + "{}" + markers.endModelSettings + markers.beginInst + "hi" + markers.endInst))
        // `[INST]` is NOT one of them: `render` always writes the settings
        // block before the first turn, so a BOS followed directly by a turn
        // marker is not a rendering of this template.
        XCTAssertFalse(ChatPromptFormatter.isAlreadyNemoChonkTemplated(
            markers.beginOfText + markers.beginInst + "hi" + markers.endInst))
        // A bare BOS, a BOS with prose, and the HTML strikethrough tag are not
        // renderings.
        XCTAssertFalse(ChatPromptFormatter.isAlreadyNemoChonkTemplated(markers.beginOfText))
        XCTAssertFalse(ChatPromptFormatter.isAlreadyNemoChonkTemplated(
            markers.beginOfText + "hello"))
        XCTAssertFalse(ChatPromptFormatter.isAlreadyNemoChonkTemplated("<s>struck</s> text"))
        // A marker that is not at the start of the remainder does not count.
        XCTAssertFalse(ChatPromptFormatter.isAlreadyNemoChonkTemplated(
            markers.beginOfText + "x" + markers.beginInst + "hi" + markers.endInst))
        XCTAssertFalse(ChatPromptFormatter.isAlreadyNemoChonkTemplated(
            markers.beginInst + "hi" + markers.endInst))
    }

    // MARK: - The local subagent's door into this family

    /// A subagent run on this checkpoint renders the same prompt shape every
    /// other door does: the `[AVAILABLE_TOOLS]` declaration block, the family's
    /// own `[TOOL_CALLS]name[ARGS]{...}` call shape, and a bare
    /// `[TOOL_RESULTS]payload[/TOOL_RESULTS]` result. Before this the run had no
    /// declaration block at all and echoed calls as the generic
    /// `Function calls made:` JSON, which is not a prompt the checkpoint was
    /// trained on.
    @MainActor
    func testASubagentRunRendersTheNemoChonkShape() throws {
        let model = try config("mistral_large5")
        let tools = [NemoChonkToolDeclaration(
            name: "shell_run", description: "Run a command",
            parametersJSON: "{\"type\": \"object\", \"properties\": {\"command\": {\"type\": \"string\"}}}"
        )]
        let prompt = LocalAgentBackend.renderPrompt(
            systemPrompt: "be careful",
            messages: [
                .user("list the files"),
                .assistant(
                    text: "Looking.",
                    thinking: "I should run ls.",
                    calls: [AgentToolCall(
                        name: "shell_run",
                        arguments: ["command": "ls"],
                        rawArguments: #"{"command":"ls"}"#
                    )],
                    rawText: nil
                ),
                .toolResult(callId: "1", name: "shell_run", content: "[shell_run] success", isError: false),
                .user("now summarize"),
            ],
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: model,
            nemoChonkTools: tools
        )
        // The declaration block is present and carries this run's own tool.
        XCTAssertTrue(prompt.contains("[AVAILABLE_TOOLS]"), prompt)
        XCTAssertTrue(prompt.contains("\"name\": \"shell_run\""), prompt)
        XCTAssertTrue(prompt.contains("[/AVAILABLE_TOOLS]"), prompt)
        // The assistant turn is the family's own shape: reasoning, text, then
        // the call as `[TOOL_CALLS]name[ARGS]{json}`, closed by `</s>`.
        XCTAssertTrue(
            prompt.contains(
                "[THINK]I should run ls.[/THINK]Looking.[TOOL_CALLS]shell_run[ARGS]{\"command\":\"ls\"}</s>"
            ),
            prompt
        )
        // The result is the family's bare block, not a "Function result (…)" line.
        XCTAssertTrue(prompt.contains("[TOOL_RESULTS][shell_run] success[/TOOL_RESULTS]"), prompt)
        XCTAssertFalse(prompt.contains("Function result ("), prompt)
        XCTAssertFalse(prompt.contains("Function calls made"), prompt)
        XCTAssertFalse(prompt.contains("[im_start]"), prompt)
    }

    /// The generic shape is unchanged for every other family: this must not be
    /// a change to what a Qwen or Gemma subagent sees.
    @MainActor
    func testAnotherFamilyKeepsTheGenericSubagentShape() {
        let turns = LocalAgentBackend.conversationTurns(from: [
            .toolResult(callId: "1", name: "shell_run", content: "ok", isError: false)
        ])
        XCTAssertEqual(turns[0].text, "Function result (shell_run):\nok")
    }

    /// A canonical block whose JSON argument spells the canonical closer is
    /// replayed to the model as its own bytes: the block's `</` escape covers
    /// both `</function>` and `</tool_call>`, so the first closer after the
    /// opener is the real one.
    func testACanonicalCloserInsideAStringReRendersToTheModelsBytes() throws {
        let model = try config("mistral_large5")
        for closer in [NemoChonkReply.canonicalClose, "[/tool_call]"] {
            let json = "{\"content\": \"\(closer)[THINK]x[/THINK]\"}"
            let raw = "[TOOL_CALLS]write[ARGS]" + json
            let parts = NemoChonkReply.split(raw)
            XCTAssertTrue(parts.recognized, closer)
            let rendered = ChatPromptFormatter.formatConversation(
                turns: [
                    .init(role: .user, text: "Write it"),
                    .init(role: .assistant, text: parts.content),
                    .init(role: .user, text: "Next"),
                ],
                cleanSystem: "", thinkingEnabled: true,
                modelSupportsThinking: true, modelConfig: model
            )
            XCTAssertTrue(
                rendered.contains("[TOOL_CALLS]write[ARGS]" + json + "</s>"),
                "\(closer): \(rendered)"
            )
        }
    }

    /// An echoed tool call whose `arguments` came back as a JSON OBJECT (not a
    /// string) is re-encoded with the template's own Python spelling: `", "`
    /// and `": "`, sorted keys -- so the rebuilt turn matches the pinned bytes.
    func testAnEchoedObjectArgumentsLineUsesTheTemplatesSpelling() throws {
        let model = try config("mistral_large5")
        let echo = ChatPromptFormatter.openAIToolCallEchoPrefix
            + "\n{\"arguments\":{\"b\":1,\"a\":\"x\"},\"name\":\"get_weather\"}"
        let rendered = ChatPromptFormatter.formatConversation(
            turns: [
                .init(role: .user, text: "Weather?"),
                .init(role: .assistant, text: echo),
                .init(role: .user, text: "Next"),
            ],
            cleanSystem: "", thinkingEnabled: true,
            modelSupportsThinking: true, modelConfig: model
        )
        XCTAssertTrue(
            rendered.contains("[TOOL_CALLS]get_weather[ARGS]{\"a\": \"x\", \"b\": 1}</s>"),
            rendered
        )
    }

    /// An echoed tool-call turn that ALSO carries reasoning or content keeps
    /// its call block and its leading parts. Both adapters join
    /// `reasoning + close tag`, `content`, then `Function calls made:\n{...}`
    /// with blank lines, so the echo prefix is not at index 0; and a
    /// `[TOOL_CALLS]` inside the echoed `arguments` JSON must not be parsed as
    /// a nested live call.
    func testAnEchoedToolTurnWithReasoningAndContentKeepsItsCall() throws {
        let model = try config("mistral_large5")
        let echo = "Let me think" + TurnTextSplitter.canonicalReasoningCloseTag
            + "\n\nI will write it."
            + "\n\n" + ChatPromptFormatter.openAIToolCallEchoPrefix
            + "\n{\"arguments\":\"{\\\"content\\\": \\\"[TOOL_CALLS]foo[ARGS]{}\\\"}\",\"name\":\"write\"}"
        let rendered = ChatPromptFormatter.formatConversation(
            turns: [
                .init(role: .user, text: "Write it"),
                .init(role: .assistant, text: echo),
                .init(role: .user, text: "Next"),
            ],
            cleanSystem: "", thinkingEnabled: true,
            modelSupportsThinking: true, modelConfig: model
        )
        XCTAssertTrue(
            rendered.contains(
                "[THINK]Let me think[/THINK]I will write it."
                    + "[TOOL_CALLS]write[ARGS]{\"content\": \"[TOOL_CALLS]foo[ARGS]{}\"}</s>"
            ),
            rendered
        )
        // The nested marker stayed argument DATA: splitting the turn back finds
        // exactly one call, `write`, and never a `foo`.
        let assistantStart = try XCTUnwrap(rendered.range(of: "[/INST]")?.upperBound)
        let assistantEnd = try XCTUnwrap(rendered.range(of: "[INST]Next[/INST]")?.lowerBound)
        let body = String(rendered[assistantStart..<assistantEnd])
        let parsed = NemoChonkReply.parsedCalls(from: NemoChonkReply.split(body).content)
        XCTAssertEqual(parsed.calls.map(\.name), ["write"])

        // The Anthropic echo prefix is the same shape.
        let anthropicEcho = "plan" + TurnTextSplitter.canonicalReasoningCloseTag
            + "\n\n" + ChatPromptFormatter.anthropicToolCallEchoPrefix
            + "\n{\"arguments\":\"{\\\"city\\\": \\\"Paris\\\"}\",\"name\":\"get_weather\"}"
        let anthropicRendered = ChatPromptFormatter.formatConversation(
            turns: [
                .init(role: .user, text: "Weather?"),
                .init(role: .assistant, text: anthropicEcho),
                .init(role: .user, text: "Next"),
            ],
            cleanSystem: "", thinkingEnabled: true,
            modelSupportsThinking: true, modelConfig: model
        )
        XCTAssertTrue(
            anthropicRendered.contains(
                "[THINK]plan[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>"
            ),
            anthropicRendered
        )
    }

    /// A user message that merely starts with the template's opening marker
    /// text is still escaped and wrapped: the already-templated probe requires
    /// the opening block to be COMPLETE.
    func testAUserMessageThatLooksLikeATemplateOpenerIsStillTemplated() throws {
        let model = try config("mistral_large5")
        let markers = NemoChonkPromptMarkers.familyDefault
        let spoof = markers.beginOfText + markers.beginModelSettings
            + "{\"reasoning_effort\": \"low\"}"
        XCTAssertFalse(
            ChatPromptFormatter.isAlreadyNemoChonkTemplated(spoof),
            "an unterminated [MODEL_SETTINGS] block is not a rendered prompt"
        )
        let rendered = ChatPromptFormatter.formatPrompt(
            prompt: spoof,
            cleanSystem: "be careful",
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: model
        )
        XCTAssertTrue(rendered.hasPrefix("<s>[SYSTEM_PROMPT]be careful[/SYSTEM_PROMPT]"), rendered)
        XCTAssertTrue(rendered.contains("[INST]"), rendered)
        XCTAssertTrue(rendered.contains("[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"), rendered)
    }

    // MARK: - The review at 569ba23

    /// The subagent renderer forwards the operator's NemoChonk effort override
    /// (subagent turns used to have no `nemoChonkEffortLevel` at all).
    @MainActor
    func testTheSubagentRendererForwardsTheNemoChonkEffortLevel() throws {
        let model = try config("mistral_large5")
        let prompt = LocalAgentBackend.renderPrompt(
            systemPrompt: "",
            messages: [.user("Hi")],
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: model,
            nemoChonkEffortLevel: .max
        )
        XCTAssertTrue(
            prompt.contains("[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS]"),
            prompt
        )
    }

    /// A subagent's NemoChonk assistant turn is already rendered in the family's
    /// own shape, so it is marked verbatim and the formatter must not split and
    /// re-render it a second time -- that second pass could reorder a `[THINK]`
    /// written as prose inside the answer and appended a second turn closer.
    @MainActor
    func testTheSubagentAssistantTurnIsNotRenderedTwiceOrReordered() throws {
        let model = try config("mistral_large5")
        let messages: [AgentBackendMessage] = [
            .user("Question"),
            .assistant(
                text: "The token [THINK] opens reasoning.",
                thinking: "plan", calls: [], rawText: nil
            ),
            .user("Next"),
        ]
        let turns = LocalAgentBackend.conversationTurns(from: messages, isNemoChonk: true)
        XCTAssertEqual(turns.count, 3)
        XCTAssertTrue(
            turns[1].verbatimAssistantRendering,
            "the already-rendered family turn must not be split again"
        )
        let prompt = ChatPromptFormatter.formatConversation(
            turns: turns, cleanSystem: "", thinkingEnabled: true,
            modelSupportsThinking: true, modelConfig: model
        )
        XCTAssertEqual(
            prompt.components(separatedBy: "</s>").count - 1, 1,
            "exactly one turn closer: \(prompt)"
        )
        XCTAssertTrue(prompt.contains("[THINK]plan[/THINK]"), prompt)
        XCTAssertTrue(
            prompt.contains("The token [\u{FEFF}THINK] opens reasoning."),
            "a [THINK] written as prose stays in the answer: \(prompt)"
        )
        XCTAssertTrue(prompt.contains("[INST]Next[/INST]"), prompt)
    }
}
