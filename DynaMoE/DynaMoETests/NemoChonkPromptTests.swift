//
//  NemoChonkPromptTests.swift
//  DynaMoE
//
//  The v15 prompt renderer against mistral-common 1.13.1's own output.
//
//  Every golden string below is what `MistralTokenizer.encode_chat_completion`
//  produced from the checkpoint's `tekken.json` (mistral-common 1.13.1), and
//  the token ids are that encoder's `EncodedText.tokens`. They pin the rules
//  that are easy to get subtly wrong and impossible to see in a chat answer:
//  the always-present `[MODEL_SETTINGS]` block, the `</s>` after a completed
//  assistant turn with no space, the call id-less `[TOOL_CALLS]name[ARGS]{}`
//  form, the `", "`/`": "` Python JSON spelling of the tools block, and the
//  system -> tools -> settings -> turns order.
//

import XCTest
@testable import DynaMoE

final class NemoChonkPromptTests: XCTestCase {

    private let prompt = NemoChonkPrompt()

    private let weatherParameters =
        "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}"

    private var weatherTools: [NemoChonkToolDeclaration] {
        [NemoChonkToolDeclaration(
            name: "get_weather", description: "Get weather",
            parametersJSON: weatherParameters
        )]
    }

    private let weatherCall = NemoChonkToolCall(
        name: "get_weather", argumentsJSON: "{\"city\": \"Paris\"}"
    )

    private var weatherToolsPrefix: String {
        "<s>[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", "
            + "\"description\": \"Get weather\", \"parameters\": " + weatherParameters
            + "}}][/AVAILABLE_TOOLS]"
            + "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
    }

    // MARK: - Goldens

    func testABareUserTurnMatchesTheTemplate() throws {
        XCTAssertEqual(
            try prompt.render(turns: [.user("Hello")]),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hello[/INST]"
        )
    }

    func testASystemTurnComesBeforeTheSettings() throws {
        XCTAssertEqual(
            try prompt.render(turns: [.system("You are helpful."), .user("Hi")]),
            "<s>[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT]"
                + "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST]"
        )
    }

    func testAMultiTurnConversationMatchesTheTemplate() throws {
        XCTAssertEqual(
            try prompt.render(turns: [
                .user("Hi"),
                .assistant(reasoning: nil, content: "Hello! How can I help?"),
                .user("What is 2+2?"),
            ]),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
                + "[INST]Hi[/INST]Hello! How can I help?</s>[INST]What is 2+2?[/INST]"
        )
    }

    func testAThinkingTurnMatchesTheTemplate() throws {
        XCTAssertEqual(
            try prompt.render(turns: [
                .user("What is 2+2?"),
                .assistant(reasoning: "2+2=4", content: "4"),
                .user("And 3+3?"),
            ]),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
                + "[INST]What is 2+2?[/INST][THINK]2+2=4[/THINK]4</s>[INST]And 3+3?[/INST]"
        )
    }

    func testTheEffortLevelsMatchTheTemplate() throws {
        XCTAssertEqual(
            try prompt.render(turns: [.user("Hi")], effort: .low),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST]"
        )
        XCTAssertEqual(
            try prompt.render(turns: [.user("Hi")], effort: .max),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]Hi[/INST]"
        )
    }

    func testTheToolsBlockMatchesTheTemplate() throws {
        XCTAssertEqual(
            try prompt.render(turns: [.user("What is the weather?")], tools: weatherTools),
            weatherToolsPrefix + "[INST]What is the weather?[/INST]"
        )
    }

    func testSystemThenToolsThenSettingsOrderMatchesTheTemplate() throws {
        XCTAssertEqual(
            try prompt.render(
                turns: [.system("You are helpful."), .user("Hi")], tools: weatherTools
            ),
            "<s>[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT]"
                + weatherToolsPrefix.dropFirst(3)
                + "[INST]Hi[/INST]"
        )
    }

    func testAToolCallAndResultMatchTheTemplate() throws {
        XCTAssertEqual(
            try prompt.render(
                turns: [
                    .user("What is the weather in Paris?"),
                    .assistant(reasoning: nil, content: "", calls: [weatherCall]),
                    .toolResult("Sunny, 22C"),
                ],
                tools: weatherTools
            ),
            weatherToolsPrefix
                + "[INST]What is the weather in Paris?[/INST]"
                + "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>"
                + "[TOOL_RESULTS]Sunny, 22C[/TOOL_RESULTS]"
        )
    }

    func testTwoToolCallsInOneTurnMatchTheTemplate() throws {
        let rome = NemoChonkToolCall(name: "get_weather", argumentsJSON: "{\"city\": \"Rome\"}")
        XCTAssertEqual(
            try prompt.render(
                turns: [
                    .user("Weather in Paris and Rome?"),
                    .assistant(reasoning: nil, content: "", calls: [weatherCall, rome]),
                    .toolResult("Sunny"),
                    .toolResult("Rainy"),
                ],
                tools: weatherTools
            ),
            weatherToolsPrefix
                + "[INST]Weather in Paris and Rome?[/INST]"
                + "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}"
                + "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Rome\"}</s>"
                + "[TOOL_RESULTS]Sunny[/TOOL_RESULTS][TOOL_RESULTS]Rainy[/TOOL_RESULTS]"
        )
    }

    func testContentAndToolCallMatchTheTemplate() throws {
        XCTAssertEqual(
            try prompt.render(
                turns: [
                    .user("Weather?"),
                    .assistant(reasoning: nil, content: "Let me check.", calls: [weatherCall]),
                    .toolResult("Sunny"),
                ],
                tools: weatherTools
            ),
            weatherToolsPrefix
                + "[INST]Weather?[/INST]Let me check."
                + "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>"
                + "[TOOL_RESULTS]Sunny[/TOOL_RESULTS]"
        )
    }

    func testThinkingAndToolCallMatchTheTemplate() throws {
        XCTAssertEqual(
            try prompt.render(
                turns: [
                    .user("Weather?"),
                    .assistant(
                        reasoning: "I should call the tool.", content: nil, calls: [weatherCall]
                    ),
                    .toolResult("Sunny"),
                ],
                tools: weatherTools
            ),
            weatherToolsPrefix
                + "[INST]Weather?[/INST][THINK]I should call the tool.[/THINK]"
                + "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>"
                + "[TOOL_RESULTS]Sunny[/TOOL_RESULTS]"
        )
    }

    // MARK: - Token-level goldens (the checkpoint's own tekken tokenizer)

    private func snapshot() throws -> URL {
        let hub = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(
                ".cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots"
            )
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: hub, includingPropertiesForKeys: nil
        ) else {
            throw XCTSkip("the NemoChonk hub directory is missing")
        }
        guard let snapshot = entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
            .first(where: {
                FileManager.default.fileExists(
                    atPath: $0.appendingPathComponent("tekken.json").path
                )
            }) else {
            throw XCTSkip("the NemoChonk snapshot is not downloaded")
        }
        return snapshot
    }

    /// The rendered text tokenizes to exactly the ids mistral-common produced.
    func testTheRenderedPromptsTokenizeToTheReferenceIds() throws {
        let directory = try snapshot()
        let tokenizer = try DynaMoeTokenizer.newTekken(
            tekkenPath: directory.appendingPathComponent("tekken.json").path
        )
        let cases: [(String, [UInt32])] = [
            (try prompt.render(turns: [.user("Hello")]),
             [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 21424, 4]),
            (try prompt.render(turns: [.system("You are helpful."), .user("Hi")]),
             [1, 17, 8683, 1907, 30469, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557,
              1418, 34037, 23665, 37, 3, 25415, 4]),
            (try prompt.render(turns: [
                .user("Hi"),
                .assistant(reasoning: nil, content: "Hello! How can I help?"),
                .user("What is 2+2?"),
            ]),
             [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 25415,
              4, 21424, 1033, 4989, 2093, 1408, 5485, 1063, 2, 3, 14603, 1460, 1032, 1050, 1043,
              1050, 1063, 4]),
            (try prompt.render(turns: [.user("Hi")], effort: .low),
             [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 25415, 4]),
            (try prompt.render(turns: [.user("Hi")], effort: .max),
             [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 5332, 23665, 37, 3, 25415, 4]),
        ]
        for (text, expected) in cases {
            let ids = try tokenizer.encode(text: text)
            XCTAssertEqual(ids, expected, "tokenizing \(text.prefix(60))")
        }
    }

    // MARK: - Python JSON spelling

    func testPythonJSONUsesTheDumpsSeparators() {
        let value = MCPJSONValue.object([
            "b": .array([.int(1), .int(2)]),
            "a": .object(["x": .string("hi"), "y": .bool(true)]),
        ])
        XCTAssertEqual(
            NemoChonkPrompt.pythonJSON(value),
            "{\"a\": {\"x\": \"hi\", \"y\": true}, \"b\": [1, 2]}"
        )
    }

    func testPythonFloatSpellsIntegralValuesWithADot() {
        XCTAssertEqual(NemoChonkPrompt.pythonFloat(3.0), "3.0")
        XCTAssertEqual(NemoChonkPrompt.pythonFloat(0.5), "0.5")
    }

    func testEmptyToolNameIsRefused() {
        let call = NemoChonkToolCall(name: "", argumentsJSON: "{}")
        XCTAssertThrowsError(
            try prompt.render(turns: [.user("Hi"), .assistant(reasoning: nil, content: nil, calls: [call])])
        ) { error in
            XCTAssertEqual(error as? NemoChonkPromptError, .emptyToolName)
        }
    }
    // MARK: - The effort mapping and the operator override

    /// The app's two levels map onto the family's low/high, and thinking off is
    /// the floor: the template has no "off" value.
    func testTheEffortMappingCoversTheAppsTwoLevels() {
        XCTAssertEqual(
            NemoChonkEffort.from(thinkingEnabled: true, effort: .low), .low
        )
        XCTAssertEqual(
            NemoChonkEffort.from(thinkingEnabled: true, effort: .high), .high
        )
        XCTAssertEqual(
            NemoChonkEffort.from(thinkingEnabled: true, effort: nil), .high,
            "an absent level is the template's own default"
        )
        XCTAssertEqual(
            NemoChonkEffort.from(thinkingEnabled: false, effort: .high), .low,
            "thinking off is the floor, not the level the app last stored"
        )
    }

    /// `max` is the family's own word and the app's two-level ladder cannot
    /// name it: the operator override is the only route, and it wins over the
    /// app's level.
    func testTheOperatorOverrideReachesMax() {
        XCTAssertEqual(
            NemoChonkEffort.from(
                thinkingEnabled: true, effort: .low, override: .max
            ), .max
        )
        XCTAssertEqual(
            NemoChonkEffort.from(
                thinkingEnabled: true, effort: .high, override: .low
            ), .low
        )
    }

    /// A turn that asked for no reasoning must not be handed the checkpoint's
    /// top effort, whatever the operator wrote.
    func testThinkingOffIgnoresTheOperatorOverride() {
        XCTAssertEqual(
            NemoChonkEffort.from(
                thinkingEnabled: false, effort: .high, override: .max
            ), .low
        )
    }

    /// The override is one of the family's own words, read case- and
    /// whitespace-insensitively; anything else is ignored rather than refused,
    /// so a typo cannot make the prompt unrenderable.
    func testTheOverrideReadsOnlyTheFamilysOwnWords() {
        XCTAssertEqual(NemoChonkEffort.override("max"), .max)
        XCTAssertEqual(NemoChonkEffort.override("  MAX\n"), .max)
        XCTAssertEqual(NemoChonkEffort.override("low"), .low)
        XCTAssertEqual(NemoChonkEffort.override("high"), .high)
        XCTAssertNil(NemoChonkEffort.override("medium"))
        XCTAssertNil(NemoChonkEffort.override(""))
        XCTAssertNil(NemoChonkEffort.override(nil))
    }

    func testTheOverrideKeyIsTheDocumentedOne() {
        XCTAssertEqual(
            NemoChonkEffort.overrideDefaultsKey, "dynamoe_nemochonk_effort"
        )
    }

    /// `overrideFromDefaults` reads the key from the defaults domain it is
    /// handed, so the boundary and the tests do not have to touch the
    /// operator's real domain.
    func testTheOverrideReadsTheDefaultsDomainItIsHanded() throws {
        let suite = "NemoChonkEffortTests.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        addTeardownBlock { defaults.removePersistentDomain(forName: suite) }
        XCTAssertNil(NemoChonkEffort.overrideFromDefaults(defaults))
        defaults.set("max", forKey: NemoChonkEffort.overrideDefaultsKey)
        XCTAssertEqual(NemoChonkEffort.overrideFromDefaults(defaults), .max)
        defaults.set("nonsense", forKey: NemoChonkEffort.overrideDefaultsKey)
        XCTAssertNil(
            NemoChonkEffort.overrideFromDefaults(defaults),
            "an unusable value is ignored, not refused"
        )
    }

}
