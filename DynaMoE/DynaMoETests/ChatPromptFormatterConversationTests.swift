//
//  ChatPromptFormatterConversationTests.swift
//  DynaMoE
//
//  Pure-logic coverage for multi-turn prompt assembly. History must keep the
//  model family's native role boundaries so each turn's prompt extends the
//  previous turn's prompt+generation — otherwise every multi-turn request
//  re-prefills (and hybrid/GDN models, whose recurrent state only matches at
//  the exact pinned boundary, cannot reuse the pin at all).
//

import XCTest
@testable import DynaMoE

final class ChatPromptFormatterConversationTests: XCTestCase {

    private let system = "You are helpful."

    /// Builds a ModelConfig carrying just enough to select a prompt family.
    private func config(_ modelType: String) throws -> ModelConfig {
        try JSONDecoder().decode(ModelConfig.self, from: Data("{\"model_type\":\"\(modelType)\"}".utf8))
    }

    private func families() throws -> [(name: String, config: ModelConfig?)] {
        [
            ("default", nil),
            ("ling", try config("bailing")),
            ("spark", try config("spark")),
            ("gemma4", try config("gemma4")),
            ("deepseek_v41", try config("deepseek_v41")),
            // Nanbeige 4.3 is `llama`-typed, so the family is selected by its
            // shape (the 166,912-row vocabulary here) rather than by model_type.
            ("nanbeige43", try JSONDecoder().decode(
                ModelConfig.self,
                from: Data("{\"model_type\":\"llama\",\"vocab_size\":166912}".utf8)
            )),
        ]
    }

    // MARK: - Single-turn equivalence

    func testSingleTurnConversationRendersExactlyLikeSingleTurnTemplate() throws {
        // One user turn must render byte-identically to the existing
        // single-turn template, so today's behavior is unchanged for the
        // common case (and the family markers can never drift apart).
        for (name, family) in try families() {
            for thinking in [true, false] {
                for supports in [true, false] {
                    for effort in [nil, .low, .high] as [ThinkingEffort?] {
                        let expected = ChatPromptFormatter.formatPrompt(
                            prompt: "hello",
                            cleanSystem: system,
                            thinkingEnabled: thinking,
                            modelSupportsThinking: supports,
                            modelConfig: family,
                            thinkingEffort: effort
                        )
                        let actual = ChatPromptFormatter.formatConversation(
                            turns: [.init(role: .user, text: "hello")],
                            cleanSystem: system,
                            thinkingEnabled: thinking,
                            modelSupportsThinking: supports,
                            modelConfig: family,
                            thinkingEffort: effort
                        )
                        XCTAssertEqual(
                            actual,
                            expected,
                            "\(name) thinking=\(thinking) supports=\(supports) effort=\(String(describing: effort))"
                        )
                    }
                }
            }
        }
    }

    // MARK: - The system body a digest covers

    func testRenderedSystemBodyCarriesTheGradedEffortLevel() throws {
        // A level change between two otherwise identical turns has to change the
        // string a recorded turn's digest is compared against, or the server keeps
        // trusting a raw generation produced under a different system prompt.
        let v41 = try config("deepseek_v41")
        let high = try ChatPromptFormatter.renderedSystemBody(
            cleanSystem: system,
            thinkingEnabled: true,
            thinkingEffort: .high,
            modelConfig: v41
        )
        let low = try ChatPromptFormatter.renderedSystemBody(
            cleanSystem: system,
            thinkingEnabled: true,
            thinkingEffort: .low,
            modelConfig: v41
        )
        XCTAssertTrue(high.hasPrefix(DeepSeekV41PromptDialect.effortInstruction(budget: 100)))
        XCTAssertTrue(low.hasPrefix(DeepSeekV41PromptDialect.effortInstruction(budget: 25)))
        XCTAssertTrue(high.hasSuffix(system))
        XCTAssertNotEqual(high, low)

        // It is the same block the renderer writes, not a parallel spelling.
        let prompt = ChatPromptFormatter.formatPrompt(
            prompt: "hello",
            cleanSystem: system,
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: v41,
            thinkingEffort: .high
        )
        XCTAssertTrue(prompt.contains(high))

        // Thinking off emits no level, and a family with no graded level is the
        // caller's text exactly.
        XCTAssertEqual(
            try ChatPromptFormatter.renderedSystemBody(
                cleanSystem: system,
                thinkingEnabled: false,
                thinkingEffort: .high,
                modelConfig: v41
            ),
            system
        )
        XCTAssertEqual(
            try ChatPromptFormatter.renderedSystemBody(
                cleanSystem: system,
                thinkingEnabled: true,
                thinkingEffort: .high,
                modelConfig: try config("llama")
            ),
            system
        )

        // Spark's block is unchanged by the extraction: the effort line still
        // lands inside the rendered body, before the caller's system text.
        XCTAssertEqual(
            try ChatPromptFormatter.renderedSystemBody(
                cleanSystem: system,
                thinkingEnabled: true,
                thinkingEffort: .low,
                modelConfig: try config("spark")
            ),
            ChatPromptFormatter.sparkSystemBody(
                cleanSystem: system,
                thinkingEnabled: true,
                thinkingEffort: .low
            )
        )
    }

    /// Inkling 2's header is tools + effort line + system text, not the system
    /// text alone: the template renders the first two as messages of their own,
    /// so a digest over `cleanSystem` would be shared by requests that differ in
    /// exactly the things that change the prompt.
    func testTheInklingDigestHeaderCoversToolsEffortAndThinking() throws {
        let inkling = try config("inkling2_loop")
        let tools = [Inkling2ToolDeclaration(name: "shell_run", description: "Run a command")]
        func header(
            tools: [Inkling2ToolDeclaration], thinking: Bool, effort: ThinkingEffort?
        ) throws -> String {
            try ChatPromptFormatter.renderedSystemBody(
                cleanSystem: system,
                thinkingEnabled: thinking,
                thinkingEffort: effort,
                modelConfig: inkling,
                inklingTools: tools
            )
        }
        let base = try header(tools: [], thinking: true, effort: .high)
        XCTAssertTrue(base.hasPrefix(system))
        XCTAssertNotEqual(base, try header(tools: tools, thinking: true, effort: .high))
        XCTAssertNotEqual(base, try header(tools: [], thinking: true, effort: .low))
        XCTAssertNotEqual(base, try header(tools: [], thinking: false, effort: .high))
        XCTAssertEqual(
            try header(tools: [], thinking: false, effort: .high),
            system + (try Inkling2Prompt().effortLine(0)),
            "thinking off is the template's zero effort, and it is in the digest"
        )
    }

    // MARK: - Prefix preservation across turns

    func testMultiTurnPromptExtendsPreviousTurnPlusGeneration() throws {
        // Turn 1 (single user) then turn 2 resending the history with the
        // assistant's reply: the rendered prompt for turn 2 must start with
        // turn 1's full prompt followed by the generated text, which is what
        // makes the engine's prompt+generation pin reusable.
        let generation = "ANSWER"
        for (name, family) in try families() {
            let turn1 = ChatPromptFormatter.formatPrompt(
                prompt: "hello",
                cleanSystem: system,
                thinkingEnabled: false,
                modelSupportsThinking: false,
                modelConfig: family
            )
            let turn2 = ChatPromptFormatter.formatConversation(
                turns: [
                    .init(role: .user, text: "hello"),
                    .init(role: .assistant, text: generation),
                    .init(role: .user, text: "again"),
                ],
                cleanSystem: system,
                thinkingEnabled: false,
                modelSupportsThinking: false,
                modelConfig: family
            )
            XCTAssertTrue(
                turn2.hasPrefix(turn1 + generation),
                "\(name): turn 2 must extend turn 1's prompt+generation"
            )
        }
    }

    func testThinkingModeStillReproducesThePromptPrefix() throws {
        // With thinking on, the client only echoes the visible answer, so the
        // generated reasoning cannot be reproduced; the system + history
        // prefix (including the assistant-open markers) still must be.
        for (name, family) in try families() {
            let turn1 = ChatPromptFormatter.formatPrompt(
                prompt: "hello",
                cleanSystem: system,
                thinkingEnabled: true,
                modelSupportsThinking: true,
                modelConfig: family
            )
            let turn2 = ChatPromptFormatter.formatConversation(
                turns: [
                    .init(role: .user, text: "hello"),
                    .init(role: .assistant, text: "ANSWER"),
                    .init(role: .user, text: "again"),
                ],
                cleanSystem: system,
                thinkingEnabled: true,
                modelSupportsThinking: true,
                modelConfig: family
            )
            XCTAssertTrue(turn2.hasPrefix(turn1), "\(name): the prompt prefix must survive thinking mode")
        }
    }

    func testHistoryUsesNativeRoleBoundariesNotFlatLabels() throws {
        let prompt = ChatPromptFormatter.formatConversation(
            turns: [
                .init(role: .user, text: "hello"),
                .init(role: .assistant, text: "hi there"),
                .init(role: .user, text: "again"),
            ],
            cleanSystem: "",
            thinkingEnabled: false,
            modelSupportsThinking: false,
            modelConfig: nil
        )
        XCTAssertTrue(prompt.contains("<|im_start|>user\nhello<|im_end|>\n"), "user turn must use native markers")
        XCTAssertTrue(prompt.contains("<|im_start|>assistant\nhi there<|im_end|>\n"), "assistant turn must use native markers")
        XCTAssertTrue(prompt.hasSuffix("<|im_start|>assistant\n"), "must end at the assistant-open prefix")
        XCTAssertFalse(prompt.contains("User:"), "no synthetic speaker labels")
        XCTAssertFalse(prompt.contains("Assistant:"), "no synthetic speaker labels")
    }

    func testEmptyConversationRendersNothing() {
        XCTAssertEqual(
            ChatPromptFormatter.formatConversation(
                turns: [],
                cleanSystem: system,
                thinkingEnabled: false,
                modelSupportsThinking: false,
                modelConfig: nil
            ),
            ""
        )
    }

    // MARK: - Completed-turn shape

    func testCompletedAssistantTurnClosesReasoningBlock() throws {
        // A client echoes only the visible answer; with thinking on it must not
        // be rendered as an unfinished thought inside an open reasoning block.
        let close = TurnTextSplitter.canonicalReasoningCloseTag
        for (name, family) in try families() where name != "gemma4" {
            let prompt = ChatPromptFormatter.formatConversation(
                turns: [
                    .init(role: .user, text: "hello"),
                    .init(role: .assistant, text: "ANSWER"),
                    .init(role: .user, text: "again"),
                ],
                cleanSystem: system,
                thinkingEnabled: true,
                modelSupportsThinking: true,
                modelConfig: family
            )
            XCTAssertTrue(prompt.contains(close + "ANSWER"), "\(name): a completed answer must sit outside the reasoning block")
        }
    }

    func testRecordedReasoningIsNotDoubleClosed() throws {
        // The server splices the recorded raw generation (reasoning + close +
        // answer); re-rendering must not add a second close marker, so the
        // pinned prompt+generation prefix stays reusable.
        let close = TurnTextSplitter.canonicalReasoningCloseTag
        let raw = "reasoning" + close + "ANSWER"
        let turn1 = ChatPromptFormatter.formatPrompt(
            prompt: "hello",
            cleanSystem: system,
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: nil
        )
        let prompt = ChatPromptFormatter.formatConversation(
            turns: [
                .init(role: .user, text: "hello"),
                .init(role: .assistant, text: raw),
                .init(role: .user, text: "again"),
            ],
            cleanSystem: system,
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: nil
        )
        XCTAssertEqual(
            prompt.components(separatedBy: close).count - 1,
            1,
            "the reasoning close marker must appear exactly once"
        )
        XCTAssertTrue(prompt.hasPrefix(turn1 + raw), "the recorded raw generation must still extend the pinned prefix")
    }

    // MARK: - Gemma reasoning channel

    func testGemmaCompletedTurnRewrapsEchoedReasoningInItsChannelBlock() throws {
        // Gemma's reasoning lives in a native `<|channel>` block. The adapters
        // fold an echoed reasoning into `reasoning + canonical close + answer`,
        // which must be re-wrapped here: replayed as bare text the turn neither
        // reproduces the pinned generation nor reads as a finished answer.
        let gemma = try config("gemma4")
        let open = ChatPromptFormatter.gemmaReasoningOpen
        let close = ChatPromptFormatter.gemmaReasoningClose
        let prompt = ChatPromptFormatter.formatConversation(
            turns: [
                .init(role: .user, text: "hello"),
                .init(role: .assistant, text: "why" + TurnTextSplitter.canonicalReasoningCloseTag + "ANSWER"),
                .init(role: .user, text: "again"),
            ],
            cleanSystem: system,
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: gemma
        )
        XCTAssertTrue(
            prompt.hasPrefix(try gemmaTurnOne() + open + "why" + close + "ANSWER"),
            "echoed reasoning must be re-wrapped in Gemma's native channel block"
        )
        XCTAssertFalse(
            prompt.contains(TurnTextSplitter.canonicalReasoningCloseTag),
            "the canonical marker belongs to the other families"
        )
    }

    func testGemmaRecordedRawGenerationIsNotRewrapped() throws {
        // A server-spliced raw generation already carries the native markers;
        // adding a second channel block would break the pinned prefix.
        let gemma = try config("gemma4")
        let raw = ChatPromptFormatter.gemmaReasoningOpen + "why" + ChatPromptFormatter.gemmaReasoningClose + "ANSWER"
        let prompt = ChatPromptFormatter.formatConversation(
            turns: [
                .init(role: .user, text: "hello"),
                .init(role: .assistant, text: raw),
                .init(role: .user, text: "again"),
            ],
            cleanSystem: system,
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: gemma
        )
        XCTAssertTrue(prompt.hasPrefix(try gemmaTurnOne() + raw), "the recorded raw generation must extend the pinned prefix")
    }

    func testGemmaCompletedAnswerWithoutReasoningKeepsAnEmptyChannel() throws {
        // Thinking was on but the client dropped the reasoning (and the server
        // had no record to splice): the channel stays explicitly closed and
        // empty, exactly as the non-thinking template emits it, rather than
        // leaving the answer inside an unfinished thought.
        let gemma = try config("gemma4")
        let prompt = ChatPromptFormatter.formatConversation(
            turns: [
                .init(role: .user, text: "hello"),
                .init(role: .assistant, text: "ANSWER"),
                .init(role: .user, text: "again"),
            ],
            cleanSystem: system,
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: gemma
        )
        XCTAssertTrue(
            prompt.hasPrefix(
                try gemmaTurnOne()
                    + ChatPromptFormatter.gemmaReasoningOpen
                    + ChatPromptFormatter.gemmaReasoningClose
                    + "ANSWER"
            ),
            "a completed answer must sit outside an explicitly closed channel block"
        )
    }

    /// The single-turn template for a Gemma thinking conversation: the prompt
    /// every follow-up turn must extend.
    private func gemmaTurnOne() throws -> String {
        ChatPromptFormatter.formatPrompt(
            prompt: "hello",
            cleanSystem: system,
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: try config("gemma4")
        )
    }

    // MARK: - Reasoning across a thinking toggle

    func testHistoricalReasoningStaysInItsBlockWhenThinkingIsTurnedOff() throws {
        // A client that kept the reasoning of an earlier thinking turn sends it
        // again after thinking has been disabled for the follow-up. That earlier
        // turn must still render with its reasoning block open, and Gemma's must
        // render in its native channel: placing the reasoning after an
        // already-closed empty block would put it outside the block it belongs to
        // and re-render the turn differently from the pinned prompt.
        let canonicalClose = TurnTextSplitter.canonicalReasoningCloseTag
        for (name, family) in try families() {
            let prompt = ChatPromptFormatter.formatConversation(
                turns: [
                    .init(role: .user, text: "hello"),
                    .init(role: .assistant, text: "why" + canonicalClose + "\n\nANSWER"),
                    .init(role: .user, text: "again"),
                ],
                cleanSystem: system,
                thinkingEnabled: false,
                modelSupportsThinking: true,
                modelConfig: family
            )
            let open = name == "gemma4"
                ? ChatPromptFormatter.gemmaReasoningOpen
                : TurnTextSplitter.canonicalReasoningOpenTag
            let close = name == "gemma4"
                ? ChatPromptFormatter.gemmaReasoningClose
                : canonicalClose
            let opened = try XCTUnwrap(prompt.range(of: open), "\(name): the reasoning block must be opened")
            let afterOpen = prompt[opened.upperBound...]
            let closed = try XCTUnwrap(afterOpen.range(of: close), "\(name): the open block must be closed again")
            let reasoning = try XCTUnwrap(afterOpen.range(of: "why"), "\(name): the echoed reasoning must survive")
            XCTAssertLessThan(
                reasoning.lowerBound,
                closed.lowerBound,
                "\(name): the reasoning must sit inside its block, not after a closed empty one"
            )
            if name == "gemma4" {
                XCTAssertFalse(
                    prompt.contains(canonicalClose),
                    "gemma4: the echoed reasoning must use the native channel markers"
                )
            }
        }
    }

    func testSparkAssistantTurnsCarryEndOfSentenceMarker() throws {
        let spark = try config("spark")
        let prompt = ChatPromptFormatter.formatConversation(
            turns: [
                .init(role: .user, text: "hello"),
                .init(role: .assistant, text: "ANSWER"),
                .init(role: .user, text: "again"),
            ],
            cleanSystem: system,
            thinkingEnabled: false,
            modelSupportsThinking: false,
            modelConfig: spark
        )
        XCTAssertTrue(
            prompt.contains("ANSWER" + ChatPromptFormatter.sparkEndOfSentence),
            "a completed Spark assistant turn must end with its native terminator"
        )
        XCTAssertFalse(
            prompt.hasSuffix(ChatPromptFormatter.sparkEndOfSentence),
            "the final generation prefix must stay open"
        )
        let turn1 = ChatPromptFormatter.formatPrompt(
            prompt: "hello",
            cleanSystem: system,
            thinkingEnabled: false,
            modelSupportsThinking: false,
            modelConfig: spark
        )
        XCTAssertTrue(prompt.hasPrefix(turn1), "the prompt prefix must survive the added terminator")
    }

    // MARK: - Spark X2.6 graded thinking levels (reasoning_effort)

    func testSparkEffortInstructionMatchesTheOfficialTemplate() {
        // Golden string, verbatim from Spark-X2.6-4B's chat_template.jinja
        // (reasoning_instructions). Pure ASCII with backticks; if a render
        // ever strips them, dump codepoints instead of retyping.
        let lead = "\n`thinking_effort` guides on how much to think in your thinking channel (not including the response channel), supported values include `low` and `high`.\nNow the system is invoked with `thinking_effort="
        XCTAssertEqual(ChatPromptFormatter.sparkThinkingEffortInstructions(level: .high), lead + "high`.")
        XCTAssertEqual(ChatPromptFormatter.sparkThinkingEffortInstructions(level: .low), lead + "low`.")
    }

    func testSparkEffortLineRidesTheSystemBlockWhenThinkingIsOn() throws {
        let spark = try config("spark")
        for level in [ThinkingEffort.low, .high] {
            let prompt = ChatPromptFormatter.formatPrompt(
                prompt: "hello",
                cleanSystem: system,
                thinkingEnabled: true,
                modelSupportsThinking: true,
                modelConfig: spark,
                thinkingEffort: level
            )
            XCTAssertTrue(
                prompt.contains(
                    "you are a helpful assistant."
                        + ChatPromptFormatter.sparkThinkingEffortInstructions(level: level)
                        + "\n\n"
                        + system
                ),
                "\(level.rawValue): the effort line must sit in the default sentence, before the client system"
            )
            XCTAssertTrue(prompt.contains("`thinking_effort=\(level.rawValue)`"), "\(level.rawValue): the level must be spelled out")
        }
    }

    func testSparkEffortLineOmittedWhenUnsetOrThinkingOff() throws {
        let spark = try config("spark")
        let unset = ChatPromptFormatter.formatPrompt(
            prompt: "hello",
            cleanSystem: system,
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: spark
        )
        XCTAssertFalse(unset.contains("thinking_effort"), "no chosen level means no effort line")

        let thinkingOff = ChatPromptFormatter.formatPrompt(
            prompt: "hello",
            cleanSystem: system,
            thinkingEnabled: false,
            modelSupportsThinking: true,
            modelConfig: spark,
            thinkingEffort: .high
        )
        XCTAssertFalse(thinkingOff.contains("thinking_effort"), "thinking off must never carry the effort line")
    }

    func testSparkEmptySystemWithEffortCarriesDefaultSentencePlusLine() throws {
        // With no custom system, the System block must carry the default
        // sentence followed by the effort instruction, matching what
        // Spark-X2.6's chat template renders for the same kwargs.
        let spark = try config("spark")
        let prompt = ChatPromptFormatter.formatPrompt(
            prompt: "hello",
            cleanSystem: "",
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: spark,
            thinkingEffort: .high
        )
        XCTAssertTrue(
            prompt.contains("you are a helpful assistant." + ChatPromptFormatter.sparkThinkingEffortInstructions(level: .high)),
            "the empty-system render must carry the default sentence plus the effort line"
        )
    }

    func testSparkEffortLinePrecedesTheToolsSection() throws {
        // The template keeps the instruction with the default sentence, before
        // any tools block. The in-app and server system texts append tools
        // differently, so both shapes must keep the line ahead of them.
        let spark = try config("spark")
        let effort = ChatPromptFormatter.sparkThinkingEffortInstructions(level: .high)
        for tools in ["\n\n# Tools\n<tools></tools>", "\n\nYou have access to the following functions."] {
            let prompt = ChatPromptFormatter.formatPrompt(
                prompt: "hello",
                cleanSystem: "System" + tools,
                thinkingEnabled: true,
                modelSupportsThinking: true,
                modelConfig: spark,
                thinkingEffort: .high
            )
            let effortIndex = try XCTUnwrap(prompt.range(of: effort))
            let toolsIndex = try XCTUnwrap(prompt.range(of: tools.trimmingCharacters(in: .whitespacesAndNewlines)))
            XCTAssertLessThan(effortIndex.lowerBound, toolsIndex.lowerBound, "the effort line must precede tools")
        }
    }

    func testNonSparkFamiliesIgnoreThinkingEffort() throws {
        // The level is consumed by the two graded-effort families: Spark renders
        // it as a named line, DeepSeek V4.1 as a budget instruction. Emitting it
        // for another family's template would make the menu lie.
        for (name, family) in try families() where name != "spark" && name != "deepseek_v41" {
            for thinking in [true, false] {
                let plain = ChatPromptFormatter.formatPrompt(
                    prompt: "hello",
                    cleanSystem: system,
                    thinkingEnabled: thinking,
                    modelSupportsThinking: true,
                    modelConfig: family
                )
                let withEffort = ChatPromptFormatter.formatPrompt(
                    prompt: "hello",
                    cleanSystem: system,
                    thinkingEnabled: thinking,
                    modelSupportsThinking: true,
                    modelConfig: family,
                    thinkingEffort: .high
                )
                XCTAssertEqual(withEffort, plain, "\(name) thinking=\(thinking)")
                XCTAssertFalse(withEffort.contains("thinking_effort"), "\(name) must not emit a Spark effort line")
            }
        }
    }

    func testSingleTurnConversationWithEffortRendersLikeSingleTurnTemplate() throws {
        // The single-turn/multi-turn equivalence invariant holds with an effort
        // in play, so a stateless follow-up still extends the pinned prefix.
        let spark = try config("spark")
        let expected = ChatPromptFormatter.formatPrompt(
            prompt: "hello",
            cleanSystem: system,
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: spark,
            thinkingEffort: .low
        )
        let actual = ChatPromptFormatter.formatConversation(
            turns: [.init(role: .user, text: "hello")],
            cleanSystem: system,
            thinkingEnabled: true,
            modelSupportsThinking: true,
            modelConfig: spark,
            thinkingEffort: .low
        )
        XCTAssertEqual(actual, expected)
    }

    // MARK: - Inkling 2 tool declarations

    /// The Inkling 2 template declares tools as its own `tool_declare` system
    /// message, so the declarations have to reach `Inkling2Prompt` rather than
    /// being flattened into the system text: a server tool turn used to render
    /// with no declaration at all, and the model was asked to call a tool it
    /// had never been told about.
    ///
    /// The expected string is the template's own shape, asserted structurally
    /// (role marker, `tool_declare`, the content marker, and the spec keys)
    /// rather than as a golden, because the golden path needs the reference
    /// environment. `Inkling2ToolPromptTests` pins the exact bytes.
    func testInkling2ToolDeclarationsReachTheTemplate() throws {
        let inkling = try config("inkling2_loop")
        let declared = Inkling2ToolDeclaration(
            name: "read_file",
            description: "Read a file from disk.",
            parameters: ["type": .string("object")]
        )
        let prompt = ChatPromptFormatter.formatPrompt(
            prompt: "hi",
            cleanSystem: system,
            thinkingEnabled: false,
            modelSupportsThinking: true,
            modelConfig: inkling,
            inklingTools: [declared]
        )
        XCTAssertTrue(
            prompt.hasPrefix(Inkling2PromptMarkers.familyDefault.system + "tool_declare"),
            "the declaration must be the template's first system message: \(prompt.debugDescription)"
        )
        XCTAssertTrue(prompt.contains("\"name\":\"read_file\""))
        XCTAssertTrue(prompt.contains("\"parameters\":{\"type\":\"object\"}"))
        // No tools means no declaration message, and the system prompt is
        // otherwise unchanged.
        let plain = ChatPromptFormatter.formatPrompt(
            prompt: "hi",
            cleanSystem: system,
            thinkingEnabled: false,
            modelSupportsThinking: true,
            modelConfig: inkling
        )
        XCTAssertFalse(plain.contains("tool_declare"))
        XCTAssertTrue(plain.hasPrefix(Inkling2PromptMarkers.familyDefault.system + Inkling2PromptMarkers.familyDefault.contentText))
    }

    /// The same declarations reach the history render, which is the path a
    /// follow-up turn takes -- a live suffix and a rebuilt history must not
    /// disagree about whether the tools were declared.
    func testInkling2ToolDeclarationsReachTheHistoryRender() throws {
        let inkling = try config("inkling2_loop")
        let declared = Inkling2ToolDeclaration(name: "no_args_tool")
        let prompt = ChatPromptFormatter.formatConversation(
            turns: [.init(role: .user, text: "hi"), .init(role: .assistant, text: "hello")],
            cleanSystem: system,
            thinkingEnabled: false,
            modelSupportsThinking: true,
            modelConfig: inkling,
            inklingTools: [declared]
        )
        XCTAssertTrue(prompt.hasPrefix(Inkling2PromptMarkers.familyDefault.system + "tool_declare"))
        XCTAssertTrue(prompt.contains("\"description\":\"\""), "an absent description still renders as its default")
    }
}

/// The assistant-turn terminator is the tag a continuation turn writes back to
/// seal the model's own turn, and it is spliced into the pinned token prefix. It
/// was once hand-rolled inline at six call sites in `ContentView`; by the time
/// Inkling 2 needed an arm only one of the six had it, so five continuation paths
/// (truncated tool call, action continuation, search-guard synthesis, failed-tool
/// synthesis, subagent relay) sealed an Inkling turn with the generic closer and
/// four did the same for DeepSeek V4.1. These cases pin the table so the answer
/// lives in one place.
final class ChatPromptFormatterTurnTerminatorTests: XCTestCase {

    private func config(_ modelType: String) throws -> ModelConfig {
        try JSONDecoder().decode(ModelConfig.self, from: Data("{\"model_type\":\"\(modelType)\"}".utf8))
    }

    func testEachFamilyIsAnsweredItsOwnTurnTerminator() throws {
        XCTAssertEqual(
            ChatPromptFormatter.assistantTurnTerminator(modelConfig: nil),
            "<|im_end|>",
            "an unidentified family keeps the generic closer"
        )
        XCTAssertEqual(
            ChatPromptFormatter.assistantTurnTerminator(modelConfig: try config("bailing")),
            ChatPromptFormatter.lingRoleEnd
        )
        XCTAssertEqual(
            ChatPromptFormatter.assistantTurnTerminator(modelConfig: try config("gemma4")),
            "<turn|>"
        )
        XCTAssertEqual(
            ChatPromptFormatter.assistantTurnTerminator(modelConfig: try config("deepseek_v41")),
            DeepSeekV41PromptDialect().markers.endOfSentence
        )
        XCTAssertEqual(
            ChatPromptFormatter.assistantTurnTerminator(modelConfig: try config("inkling2_loop")),
            Inkling2PromptMarkers.familyDefault.contentModelEndSampling
        )
        XCTAssertEqual(
            ChatPromptFormatter.assistantTurnTerminator(modelConfig: try config("spark")),
            ChatPromptFormatter.sparkEndOfSentence,
            "Spark and DeepSeek V4.1 share one spelling, which is why the shared arm reads like a copy-paste error"
        )
    }

    /// The families that carry their own marker must not be answered the generic
    /// one, which is the exact drift this table exists to stop. Inkling 2 is also
    /// checked against the Ling closer: `isLingModel` is a substring match on
    /// "ling", so a branch ordered the other way can only not fire while the
    /// Inkling exclusion holds.
    func testNoOwnedFamilyIsAnsweredTheGenericCloser() throws {
        let owned: [(String, String)] = [
            ("inkling2_loop", Inkling2PromptMarkers.familyDefault.contentModelEndSampling),
            ("deepseek_v41", DeepSeekV41PromptDialect().markers.endOfSentence),
            ("spark", ChatPromptFormatter.sparkEndOfSentence),
        ]
        for (modelType, expected) in owned {
            let resolved = try ChatPromptFormatter.assistantTurnTerminator(
                modelConfig: config(modelType)
            )
            XCTAssertEqual(resolved, expected, modelType)
            XCTAssertNotEqual(resolved, "<|im_end|>", "\(modelType) must not get the generic closer")
            XCTAssertNotEqual(resolved, "", "\(modelType) carries a closer, so the answer cannot be empty")
        }
        XCTAssertNotEqual(
            try ChatPromptFormatter.assistantTurnTerminator(modelConfig: config("inkling2_loop")),
            ChatPromptFormatter.lingRoleEnd,
            "the Ling closer is a different family, never Inkling's"
        )
    }

    /// A cut inside a message block is sealed with the block's closer too.
    ///
    /// Sealing with the end-sampling marker alone leaves `<|message_model|>…`
    /// open, and the history rebuild refuses a turn the template never wrote
    /// (the pin is then lost). The seal is conditional, so a completed turn
    /// keeps exactly its own terminator and another family's is unchanged.
    func testACutInsideAMessageBlockIsSealedWithItsCloser() throws {
        let markers = Inkling2PromptMarkers.familyDefault
        let inkling = try config("inkling2_loop")
        let truncated = markers.model + "read_file" + markers.contentInvokeToolJSON
            + "{\"name\":\"read_file\",\"args\":{\"path\":\"a.txt\"}}"
        XCTAssertEqual(
            ChatPromptFormatter.assistantTurnSeal(
                forRawDecodedTurn: truncated, modelConfig: inkling
            ),
            markers.endMessage + markers.contentModelEndSampling
        )
        XCTAssertEqual(
            ChatPromptFormatter.assistantTurnSeal(
                forRawDecodedTurn: truncated + markers.endMessage
                    + markers.contentModelEndSampling,
                modelConfig: inkling
            ),
            markers.contentModelEndSampling,
            "a completed turn is not closed twice"
        )
        XCTAssertEqual(
            ChatPromptFormatter.assistantTurnSeal(
                forRawDecodedTurn: truncated, modelConfig: try config("bailing")
            ),
            ChatPromptFormatter.lingRoleEnd,
            "another family's seal is its terminator, unchanged"
        )
    }

    /// A marker INSIDE an open payload is payload text, not a seal.
    ///
    /// The seal used to return early whenever the terminator appeared anywhere in
    /// the decoded turn, so a frozen call whose argument JSON happened to carry
    /// the end-sampling marker was written back with an OPEN message block -- the
    /// shape the template never produces, which the next turn's renderer then
    /// reads as a different conversation. The open/closed test alone decides now,
    /// which is what makes the payload case and the already-closed case agree.
    func testAMarkerInsideAnOpenPayloadIsNotASeal() throws {
        let markers = Inkling2PromptMarkers.familyDefault
        let inkling = try config("inkling2_loop")
        let payload = markers.model + "read_file" + markers.contentInvokeToolJSON
            + "{\"name\":\"write_file\",\"args\":{\"path\":\"a.txt\",\"content\":\""
            + markers.contentModelEndSampling + "\"}}"
        XCTAssertTrue(
            payload.contains(markers.contentModelEndSampling),
            "the fixture must carry the marker, or it cannot tell the two rules apart"
        )
        XCTAssertEqual(
            ChatPromptFormatter.assistantTurnSeal(
                forRawDecodedTurn: payload, modelConfig: inkling
            ),
            markers.endMessage + markers.contentModelEndSampling,
            "a marker inside an open block is quoted text, so the block still needs its closer"
        )
        // And the case it must not break: a turn whose closer comes after the
        // quoted marker keeps its own bytes.
        XCTAssertEqual(
            ChatPromptFormatter.assistantTurnSeal(
                forRawDecodedTurn: payload + markers.endMessage
                    + markers.contentModelEndSampling,
                modelConfig: inkling
            ),
            markers.contentModelEndSampling,
            "a turn that already closed its block is not sealed twice"
        )
    }

    /// A frozen call whose ARGUMENT quotes the block's own closer is still open.
    ///
    /// The seal was a fifth copy of the closer scan, searching BACKWARDS for the
    /// last one -- so a `file_write` whose content carries `<|end_message|>` put
    /// the last closer after the block's opener, the open block read as sealed,
    /// and the turn was written back with the end-sampling marker alone: the
    /// shape `splitRenderedAssistantTurn` refuses, i.e. the pinned prefix gone on
    /// the next turn. Where a block ends is `Inkling2MarkerScan`'s question, and
    /// a payload ends where its JSON OBJECT ends.
    func testAFrozenCallWhoseArgumentQuotesTheCloserIsStillSealed() throws {
        let markers = Inkling2PromptMarkers.familyDefault
        let inkling = try config("inkling2_loop")
        let frozen = markers.model + "file_write" + markers.contentInvokeToolJSON
            + "{\"name\":\"file_write\",\"args\":{\"path\":\"a.txt\",\"content\":\"before "
            + markers.endMessage + " after\"}}"
        XCTAssertEqual(
            ChatPromptFormatter.assistantTurnSeal(
                forRawDecodedTurn: frozen, modelConfig: inkling
            ),
            markers.endMessage + markers.contentModelEndSampling,
            "the quoted marker was read as the block's end"
        )
        // The same call once it really closed is sealed exactly as before.
        XCTAssertEqual(
            ChatPromptFormatter.assistantTurnSeal(
                forRawDecodedTurn: frozen + markers.endMessage, modelConfig: inkling
            ),
            markers.contentModelEndSampling
        )
        // And a completed TEXT turn whose body quotes the closer is not re-sealed.
        let text = markers.model + markers.contentText + "before " + markers.endMessage
            + " after" + markers.endMessage
        XCTAssertEqual(
            ChatPromptFormatter.assistantTurnSeal(forRawDecodedTurn: text, modelConfig: inkling),
            markers.contentModelEndSampling,
            "a turn that closed its block was closed again"
        )
    }
}

/// The tag the stale fallback appended is not merely the wrong name for this
/// family: it is absent from the checkpoint's added tokens, so it tokenized into
/// ordinary pieces and those pieces were spliced into the pinned prefix. The
/// checkpoint is the authority, and the case skips without it.
final class ChatPromptFormatterTerminatorVocabularyTests: XCTestCase {

    private func tokenizer() throws -> DynaMoeTokenizer {
        let directory = try inkling2SnapshotDirectory()
        return try DynaMoeTokenizer(
            tokenizerPath: directory.appendingPathComponent("tokenizer.json").path
        )
    }

    func testTheFamilyTerminatorIsOneTokenAndTheGenericCloserIsNot() throws {
        let tokenizer = try tokenizer()
        let own = try tokenizer.encode(
            text: Inkling2PromptMarkers.familyDefault.contentModelEndSampling
        )
        XCTAssertEqual(own.count, 1, "the family terminator is a single added token")

        let generic = try tokenizer.encode(text: "<|im_end|>")
        print("terminator vocabulary: family marker \(own.count) id(s) \(own), stale generic closer \(generic.count) id(s) \(generic)")
        XCTAssertGreaterThan(
            generic.count, 1,
            "the generic closer is not in this vocabulary, so it cannot encode as one token"
        )
        XCTAssertNotEqual(generic, own)
    }

    /// The splice is the consequence that matters: a continuation turn hands this
    /// tag to `turnClosureSuffix`, which encodes it and appends those ids after
    /// the model's own generation. With the family marker that is one id; with the
    /// generic closer it is several, and the pinned prefix ends in a shape the
    /// model never emits.
    func testTheSplicedClosureCarriesOneIdForTheFamilyAndSeveralForTheGeneric() throws {
        let tokenizer = try tokenizer()
        let encode: (String) throws -> [UInt32] = { try tokenizer.encode(text: $0) }
        let turn = "I will read the file."

        let own = try XCTUnwrap(
            StreamingToolParser.turnClosureSuffix(
                forRawDecodedTurn: turn,
                endTag: Inkling2PromptMarkers.familyDefault.contentModelEndSampling,
                encode: encode
            )
        )
        XCTAssertEqual(own, [200006], "the checkpoint's own end-sampling id, and nothing else")

        let generic = try XCTUnwrap(
            StreamingToolParser.turnClosureSuffix(
                forRawDecodedTurn: turn,
                endTag: "<|im_end|>",
                encode: encode
            )
        )
        XCTAssertGreaterThan(
            generic.count, 1,
            "the stale tag splices several ids into the prefix instead of one"
        )
        XCTAssertFalse(generic.contains(200006))
    }

    /// A turn that already ends with its marker must not be closed twice. The
    /// generic tag cannot satisfy that test for this family, which is the second
    /// way the stale fallback was wrong: it appended a closer the turn did not
    /// need because it was looking for a different string.
    func testATurnThatAlreadyEndsWithItsMarkerIsNotClosedTwice() throws {
        let tokenizer = try tokenizer()
        let encode: (String) throws -> [UInt32] = { try tokenizer.encode(text: $0) }
        let marker = Inkling2PromptMarkers.familyDefault.contentModelEndSampling
        let closedTurn = "Done." + marker

        let own = try XCTUnwrap(
            StreamingToolParser.turnClosureSuffix(
                forRawDecodedTurn: closedTurn,
                endTag: marker,
                encode: encode
            )
        )
        XCTAssertEqual(own, [], "the turn already carries its closer")

        let generic = try XCTUnwrap(
            StreamingToolParser.turnClosureSuffix(
                forRawDecodedTurn: closedTurn,
                endTag: "<|im_end|>",
                encode: encode
            )
        )
        XCTAssertFalse(generic.isEmpty, "the stale tag cannot see this family's marker, so it appends again")
    }

    /// A tool result crosses ONE sanitizer, chosen by the tool that produced it,
    /// and the history rebuild has to choose the same one the live loop did.
    /// The live loop gives a local-file tool the narrow pass (its bytes are the
    /// operator's, and a `file_edit` anchor has to match them) and every other
    /// tool the broad one; a rebuild that always chose broad re-rendered a
    /// `file_read` payload differently, which both lost the pinned prefix and
    /// showed the model different bytes than the file on disk.
    func testTheToolPayloadPassIsTheOneTheLiveLoopUses() {
        // A marker the broad pass rewrites and the narrow pass leaves alone.
        let payload = "before <|turn> after"
        XCTAssertEqual(
            AgentHarness.sanitizeToolPayload(payload, toolName: "file_read"),
            payload,
            "a local-file result keeps the operator's bytes"
        )
        XCTAssertEqual(
            AgentHarness.sanitizeToolPayload(payload, toolName: "web_fetch"),
            "before [turn] after",
            "untrusted text is neutralized"
        )
        XCTAssertEqual(
            AgentHarness.sanitizeToolPayload(payload, toolName: nil),
            "before [turn] after",
            "an unattributable payload takes the safe pass"
        )
        // Every local-file tool name takes the narrow pass, so the list and the
        // helper cannot disagree.
        for name in AgentHarness.localFileContentToolNames.sorted() {
            XCTAssertEqual(
                AgentHarness.sanitizeToolPayload(payload, toolName: name), payload,
                "\(name) is a local-file tool"
            )
        }
    }
}

