//
//  CloudReasoningLogicTests.swift
//  DynaMoETests
//
//  Pure-logic coverage for cloud reasoning-effort discovery and selection:
//  the precedence chain, the canonical vocabulary, refusal parsing, the
//  neighbour-preserving JSON store, lenient decoding, catalog extraction,
//  request shape, and session persistence.
//

import XCTest
@testable import DynaMoE

final class CloudReasoningLogicTests: XCTestCase {

    private let chatEndpoint = "https://api.synthetic.new/openai/v1/chat/completions"

    private func makeDefaults() -> UserDefaults {
        let suite = "CloudReasoningLogicTests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defaults.removePersistentDomain(forName: suite)
        return defaults
    }

    private func makeProvider() -> CloudProvider {
        CloudProvider(
            id: "test-provider",
            displayName: "Test",
            openAIBaseURL: URL(string: "https://api.synthetic.new/openai/v1")!
        )
    }

    private func makeService(
        reasoningMemory: CloudReasoningMemory = CloudReasoningMemory()
    ) -> OpenAICloudChatService {
        OpenAICloudChatService(
            chatURL: URL(string: chatEndpoint)!,
            modelsURL: URL(string: "https://api.synthetic.new/openai/v1/models")!,
            apiKey: "sk-test",
            requestTimeout: 5,
            reasoningMemory: reasoningMemory
        )
    }

    private func body(of request: URLRequest) throws -> [String: Any] {
        let data = try XCTUnwrap(request.httpBody)
        return try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    // MARK: - Vocabulary

    func testCanonicalOrderIsStableAndKeepsUnknownLast() {
        XCTAssertEqual(
            CloudReasoningVocabulary.canonicalOrder(["max", "low", "HIGH", "low", "mystery", "none"]),
            ["none", "low", "high", "max", "mystery"]
        )
        XCTAssertEqual(
            CloudReasoningVocabulary.canonicalOrder(["mystery", "another"]),
            ["mystery", "another"],
            "unknown values keep their arrival order"
        )
        XCTAssertEqual(CloudReasoningVocabulary.canonicalOrder([" Low ", "low"]), ["low"])
        XCTAssertEqual(CloudReasoningVocabulary.displayName(for: "none"), "Off")
        XCTAssertEqual(
            CloudReasoningVocabulary.displayName(for: "xhigh"),
            "Extra High",
            "the one canonical word plain capitalisation misreads"
        )
        XCTAssertEqual(CloudReasoningVocabulary.displayName(for: "high"), "High")
        XCTAssertEqual(CloudReasoningVocabulary.displayName(for: ""), "Default")
    }

    /// The composer's pill lights up to mean "reasoning is on", so every
    /// spelling a provider uses for "off" has to darken it. Only `none` is
    /// canonical, and recognising only that rendered `off`/`disabled` as an
    /// enabled control with the word Off in it.
    func testEveryProviderSpellingOfOffDarkensThePill() {
        for word in ["none", "off", "disabled", "disable", "FALSE", " Off "] {
            XCTAssertTrue(CloudReasoningVocabulary.meansOff(word), word)
        }
        for word in ["low", "high", "max", "minimal", ""] {
            XCTAssertFalse(CloudReasoningVocabulary.meansOff(word), word)
        }
    }

    /// Every spelling a provider or a JSON-schema validator prints for the same
    /// field, because the retry and the refusal record both key on this.
    func testEverySpellingOfTheFieldNameIsRecognised() {
        for body in [
            "reasoning_effort is not supported",
            "reasoning effort is not supported",
            "reasoning-effort is not supported",
            "reasoningEffort is not supported",
            "REASONING_EFFORT must be one of low, high"
        ] {
            XCTAssertTrue(CloudReasoningProbe.namesReasoningEffortField(body), body)
        }
        for body in ["invalid model", "max_tokens must be between 1 and 8192", "concurrency limit exceeded"] {
            XCTAssertFalse(CloudReasoningProbe.namesReasoningEffortField(body), body)
        }
    }

    // MARK: - Precedence

    func testPrecedenceIsOverrideThenRefusalThenObservedThenTable() {
        let table = CloudReasoningLadder(options: ["low"], source: .table)
        let observed = CloudReasoningLadder(options: ["medium"], source: .catalog)

        XCTAssertEqual(
            CloudReasoningPolicy.resolve(
                modelId: "m", override: ["max"], refused: true,
                observed: observed, fallback: table
            )?.source,
            .override
        )
        XCTAssertNil(
            CloudReasoningPolicy.resolve(
                modelId: "m", override: nil, refused: true,
                observed: observed, fallback: table
            ),
            "a named refusal outranks a published ladder"
        )
        XCTAssertEqual(
            CloudReasoningPolicy.resolve(
                modelId: "m", override: nil, refused: false,
                observed: observed, fallback: table
            )?.source,
            .catalog
        )
        XCTAssertEqual(
            CloudReasoningPolicy.resolve(
                modelId: "m", override: nil, refused: false,
                observed: nil, fallback: table
            )?.source,
            .table
        )
        XCTAssertNil(
            CloudReasoningPolicy.resolve(
                modelId: "m", override: nil, refused: false,
                observed: nil, fallback: nil
            )
        )
    }

    func testARefusalHidesAnObservedLadderUntilItIsCleared() {
        let defaults = makeDefaults()
        let provider = makeProvider()
        CloudReasoningPolicy.setObserved(
            ["m": CloudReasoningLadder(options: ["low", "high"], source: .catalog)],
            forProviderId: provider.id,
            defaults: defaults
        )
        XCTAssertEqual(
            CloudReasoningPolicy.resolve(modelId: "m", provider: provider, defaults: defaults)?.options,
            ["low", "high"]
        )
        XCTAssertTrue(CloudReasoningPolicy.recordRefusal(model: "m", providerId: provider.id, defaults: defaults))
        XCTAssertNil(CloudReasoningPolicy.resolve(modelId: "m", provider: provider, defaults: defaults))
        XCTAssertTrue(CloudReasoningPolicy.clearRefusal(model: "m", providerId: provider.id, defaults: defaults))
        XCTAssertEqual(
            CloudReasoningPolicy.resolve(modelId: "m", provider: provider, defaults: defaults)?.options,
            ["low", "high"]
        )
    }

    // MARK: - Store

    /// A refusal outranks the ladder the catalog published, so a Test & Sync
    /// that skipped every model with an observed ladder could never reach the
    /// one model stuck behind a refusal -- while the row promised it would.
    func testATestAndSyncPassReprobesARefusedModelThatAlsoHasALadder() {
        let catalog = CloudReasoningLadder(options: ["low", "high"], source: .catalog)
        let candidates = CloudReasoningPolicy.probeCandidates(
            registered: ["stuck", "answered", "silent", "typed"],
            observed: ["stuck": catalog, "answered": catalog],
            overrides: ["typed": ["max"]],
            refused: ["stuck"]
        )
        XCTAssertEqual(
            candidates,
            ["stuck", "silent"],
            "the refused model is re-asked, a known one is not, and an operator override needs no probe"
        )
        XCTAssertTrue(
            CloudReasoningPolicy.probeCandidates(
                registered: ["answered"], observed: ["answered": catalog], overrides: [:], refused: []
            ).isEmpty,
            "a model the endpoint already answered for is not asked again"
        )
    }

    func testSubQSavantHasADocumentedFallbackLadder() {
        let provider = CloudProvider(
            id: "subq",
            displayName: "SubQ",
            openAIBaseURL: URL(string: "https://api.subq.ai/v1")!
        )
        let defaults = makeDefaults()
        let ladder = CloudReasoningPolicy.resolve(
            modelId: "subq-savant-1.4",
            provider: provider,
            defaults: defaults
        )
        XCTAssertEqual(ladder?.options, ["low", "high", "max"])
        XCTAssertEqual(ladder?.source, .table)
        XCTAssertNil(
            CloudReasoningPolicy.resolve(
                modelId: "subq-snap-preview",
                provider: provider,
                defaults: defaults
            ),
            "a decisions-only model gets no effort ladder"
        )
    }

    func testASingleModelOverridePreservesAnUndecodableNeighbour() throws {
        let defaults = makeDefaults()
        let provider = makeProvider()
        let key = CloudReasoningPolicy.overrideKey(for: provider.id)
        let raw: [String: Any] = ["neighbour": "not-a-list", "target": ["low"]]
        defaults.set(
            try JSONSerialization.data(withJSONObject: raw, options: [.sortedKeys]),
            forKey: key
        )

        XCTAssertTrue(CloudReasoningPolicy.setOverride(
            model: "target", options: ["max", "high"], providerId: provider.id, defaults: defaults
        ))

        let stored = try XCTUnwrap(
            JSONSerialization.jsonObject(with: try XCTUnwrap(defaults.data(forKey: key))) as? [String: Any]
        )
        XCTAssertEqual(stored["neighbour"] as? String, "not-a-list", "an unreadable neighbour must survive")
        XCTAssertEqual(stored["target"] as? [String], ["high", "max"])
        XCTAssertEqual(
            CloudReasoningPolicy.overrides(forProviderId: provider.id, defaults: defaults)["target"],
            ["high", "max"]
        )
    }

    func testAnUnknownSourceDecodesAsUnknownInsteadOfDroppingTheLadder() throws {
        let json = #"{"options":["max","low"],"source":"a-future-source"}"#
        let ladder = try JSONDecoder().decode(CloudReasoningLadder.self, from: Data(json.utf8))
        XCTAssertEqual(ladder.source, .unknown)
        XCTAssertEqual(ladder.options, ["low", "max"], "an unknown source must not cost the ladder")
    }

    // MARK: - Refusal parser

    func testRefusalParserReadsANamedSet() {
        XCTAssertEqual(
            CloudReasoningProbe.ladder(fromRefusalBody: "Invalid reasoning_effort: supported values are low, medium, high."),
            ["low", "medium", "high"]
        )
        XCTAssertEqual(
            CloudReasoningProbe.ladder(fromRefusalBody: #"reasoning effort must be one of "minimal" or "max""#),
            ["minimal", "max"]
        )
        XCTAssertEqual(
            CloudReasoningProbe.ladder(fromRefusalBody: "reasoning_effort accepts none|low|high"),
            ["none", "low", "high"]
        )
    }

    /// A JSON refusal names the field twice: the message first, then `param`.
    /// Reading from the first SPELLING in the list rather than the earliest
    /// occurrence started after the later `param` copy, found no ladder, and
    /// recorded a durable refusal for a model whose menu the message had just
    /// named.
    func testRefusalParserReadsFromTheEarliestMentionOfTheField() {
        let body = #"""
        {"error":{"message":"Reasoning effort must be one of low, medium, high","param":"reasoning_effort","type":"invalid_request_error"}}
        """#
        XCTAssertEqual(
            CloudReasoningProbe.ladder(fromRefusalBody: body),
            ["low", "medium", "high"]
        )
    }

    /// The envelope quotes every string the same way a message quotes a value.
    /// Admitting those tokens offered `invalid_request_error` as an effort
    /// level, so selecting it sent the provider's own error code as the value.
    func testRefusalParserDoesNotReadJSONEnvelopeStringsAsOptions() {
        let body = #"""
        {"error":{"message":"reasoning_effort must be low or high","param":"reasoning_effort","type":"invalid_request_error","code":"invalid_value"}}
        """#
        XCTAssertEqual(
            CloudReasoningProbe.ladder(fromRefusalBody: body),
            ["low", "high"]
        )
    }

    /// The durable refusal is about the FIELD. A value-level complaint (the
    /// probe's sentinel, or the reply budget the request carried) proves the
    /// parameter exists, so recording a model-wide "no reasoning control" would
    /// hide a working menu.
    func testARefusalAboutTheValueIsNotAboutTheField() {
        XCTAssertTrue(
            CloudReasoningProbe.refusalIsAboutTheValue(
                "Invalid value for reasoning_effort: '__dynamoe_probe__'"
            )
        )
        XCTAssertTrue(
            CloudReasoningProbe.refusalIsAboutTheValue("Invalid reasoning_effort"),
            "the word order flipped, the meaning did not"
        )
        XCTAssertTrue(
            CloudReasoningProbe.refusalIsAboutTheValue(
                "max_tokens must be at least 16 when reasoning_effort is set"
            )
        )
        XCTAssertFalse(
            CloudReasoningProbe.refusalIsAboutTheValue(
                "reasoning_effort is not supported for this model"
            )
        )
        XCTAssertFalse(
            OpenAICloudChatService.recordsReasoningRefusal(
                body: #"{"error":"Invalid value for reasoning_effort: high"}"#
            ),
            "a rejected value is not a schema fact"
        )
        XCTAssertFalse(
            OpenAICloudChatService.recordsReasoningRefusal(
                body: "max_tokens must be at least 16 when reasoning_effort is set"
            )
        )
        XCTAssertTrue(
            OpenAICloudChatService.recordsReasoningRefusal(
                body: "reasoning_effort is not supported for this model"
            )
        )
    }

    func testUnsupportedValuePhrasingIsAValueComplaintNeverAFieldRefusal() {
        let openAIStyle = "Unsupported value: 'high' for reasoning_effort. Supported values are: low, medium."
        XCTAssertTrue(CloudReasoningProbe.refusalIsAboutTheValue(openAIStyle))
        XCTAssertFalse(OpenAICloudChatService.recordsReasoningRefusal(body: openAIStyle))
        XCTAssertTrue(OpenAICloudChatService.shouldRetryWithoutReasoningEffort(status: 400, body: openAIStyle))

        let envelope = #"{"error":{"message":"Unsupported value: 'high' for reasoning_effort. Supported values are: low, medium.","param":"reasoning_effort","code":"unsupported_value"}}"#
        XCTAssertTrue(CloudReasoningProbe.refusalIsAboutTheValue(envelope))
        XCTAssertFalse(OpenAICloudChatService.recordsReasoningRefusal(body: envelope))

        let noneRefusal = "Unsupported value: 'reasoning_effort' does not support 'none' with this model"
        XCTAssertTrue(CloudReasoningProbe.refusalIsAboutTheValue(noneRefusal))
        XCTAssertFalse(OpenAICloudChatService.recordsReasoningRefusal(body: noneRefusal))

        let bareDoesNotSupport = "reasoning_effort does not support none"
        XCTAssertTrue(CloudReasoningProbe.refusalIsAboutTheValue(bareDoesNotSupport))
        XCTAssertFalse(OpenAICloudChatService.recordsReasoningRefusal(body: bareDoesNotSupport))

        // Genuine field-level refusals still record.
        XCTAssertFalse(CloudReasoningProbe.refusalIsAboutTheValue("reasoning_effort is not supported for this model"))
        XCTAssertFalse(CloudReasoningProbe.refusalIsAboutTheValue("this model does not support reasoning_effort"))
        XCTAssertTrue(OpenAICloudChatService.recordsReasoningRefusal(body: "this model does not support reasoning_effort"))
    }

    func testAcceptedEffortsReadsEnvelopesTemplatesAndSingleRungLadders() {
        let envelope = #"{"error":{"message":"Invalid value: 'high'. Supported values are: 'low', 'medium'.","param":"reasoning_effort","code":"unsupported_value"}}"#
        XCTAssertEqual(CloudReasoningProbe.acceptedEfforts(fromRefusalBody: envelope), ["low", "medium"])

        let openAI = #"{"error":{"message":"Unsupported value: 'high' for reasoning_effort. Supported values are: low, medium.","param":"reasoning_effort","code":"unsupported_value"}}"#
        XCTAssertEqual(CloudReasoningProbe.acceptedEfforts(fromRefusalBody: openAI), ["low", "medium"])

        let template = "Unexpected reasoning effort high. Supported types are xhigh (default), medium, and low."
        XCTAssertEqual(CloudReasoningProbe.acceptedEfforts(fromRefusalBody: template), ["low", "medium", "xhigh"])

        let single = #"{"error":{"message":"Unsupported value: 'high' for reasoning_effort. Supported values are: max.","param":"reasoning_effort"}}"#
        XCTAssertEqual(CloudReasoningProbe.acceptedEfforts(fromRefusalBody: single), ["max"])

        XCTAssertNil(CloudReasoningProbe.acceptedEfforts(fromRefusalBody: "reasoning_effort is not supported for this model"))
    }

    func testSummarizerEffortSelectionNeverInventsLadderValues() {
        XCTAssertEqual(
            CloudReasoningProbe.summarizerEffort(fromOptions: ["low", "medium", "xhigh"]),
            "low"
        )
        XCTAssertEqual(CloudReasoningProbe.summarizerEffort(fromOptions: ["max"]), "max")
        XCTAssertEqual(CloudReasoningProbe.summarizerEffort(fromOptions: ["medium", "xhigh"]), "medium")
        XCTAssertEqual(
            CloudReasoningProbe.summarizerEffort(fromOptions: ["minimal", "medium", "high"]),
            "medium",
            "medium is preferred over minimal so providers whose global enum omits minimal are not 400'd"
        )
        XCTAssertEqual(CloudReasoningProbe.summarizerEffort(fromOptions: ["minimal", "high"]), "minimal")
        XCTAssertEqual(CloudReasoningProbe.summarizerEffort(fromOptions: ["high", "max"]), "high")
        XCTAssertNil(CloudReasoningProbe.summarizerEffort(fromOptions: []))

        XCTAssertNil(CloudReasoningPolicy.summarizerReasoningEffort(for: .noControl))
        XCTAssertNil(CloudReasoningPolicy.summarizerReasoningEffort(for: .unknown))
        XCTAssertEqual(
            CloudReasoningPolicy.summarizerReasoningEffort(
                for: .ladder(CloudReasoningLadder(options: ["low", "medium", "xhigh"]))
            ),
            "low"
        )
        XCTAssertEqual(
            CloudReasoningPolicy.summarizerReasoningEffort(
                for: .ladder(CloudReasoningLadder(options: ["max"]))
            ),
            "max"
        )

        // replacementEffort prefers low/minimal, else nearest rung, never the rejected value.
        XCTAssertEqual(
            CloudReasoningProbe.replacementEffort(in: ["low", "medium"], forRejected: "high"),
            "low"
        )
        XCTAssertEqual(
            CloudReasoningProbe.replacementEffort(in: ["medium", "xhigh"], forRejected: "high"),
            "medium"
        )
        XCTAssertNil(
            CloudReasoningProbe.replacementEffort(in: ["low", "high"], forRejected: "high"),
            "a sent value that IS in the list is not a value mismatch"
        )
    }

    func testRefusalParserInventsNothing() {
        XCTAssertNil(CloudReasoningProbe.ladder(fromRefusalBody: "invalid request"))
        XCTAssertNil(
            CloudReasoningProbe.ladder(fromRefusalBody: "max_tokens must be between 1 and 8192"),
            "a body about another field is not about the effort"
        )
        XCTAssertNil(
            CloudReasoningProbe.ladder(fromRefusalBody: "reasoning_effort is not supported for deepseek-v4"),
            "prose is not a ladder, and a model name is not an option"
        )
        XCTAssertNil(
            CloudReasoningProbe.ladder(fromRefusalBody: "reasoning_effort invalid value high"),
            "one value is not a set"
        )
    }

    /// The first quoted word after the field name is the value the provider
    /// just REJECTED, not an option. Offering it put a value in the menu that
    /// the endpoint had already refused, so selecting it re-sent the request
    /// that failed -- the exact shape of the bug this parser exists to avoid.
    func testRefusalParserDoesNotOfferTheValueItJustRejected() {
        XCTAssertEqual(
            CloudReasoningProbe.ladder(
                fromRefusalBody: "Invalid value for reasoning_effort: 'turbo'. Supported values are: low, medium, high."
            ),
            ["low", "medium", "high"],
            "turbo is what was refused, not what is accepted"
        )
        XCTAssertEqual(
            CloudReasoningProbe.ladder(
                fromRefusalBody: "Unsupported reasoning_effort 'ultra'. Allowed: low, high"
            ),
            ["low", "high"]
        )
        XCTAssertEqual(
            CloudReasoningProbe.ladder(
                fromRefusalBody: "reasoning_effort: 'bogus' is not valid. Choose from none, low, medium, high."
            ),
            ["none", "low", "medium", "high"]
        )
        // A value this build knows is still a value when it is mentioned first:
        // only an UNKNOWN word has to earn its place inside the named list.
        XCTAssertEqual(
            CloudReasoningProbe.ladder(
                fromRefusalBody: #"reasoning_effort must be one of "minimal" or "max""#
            ),
            ["minimal", "max"]
        )
        // The conservative cost of that rule, recorded so it is a decision
        // rather than a surprise: an unknown FIRST value is read as the rejected
        // one, and one remaining value is not a ladder.
        XCTAssertNil(
            CloudReasoningProbe.ladder(
                fromRefusalBody: #"reasoning_effort must be one of "ultra" or "high""#
            )
        )
        // A KNOWN value in the subject position is the rejected one too, when
        // the words after it introduce the list. Offering it put `high` in the
        // menu for an endpoint that had just refused `high`, so picking it
        // re-sent the exact request that failed.
        XCTAssertEqual(
            CloudReasoningProbe.ladder(
                fromRefusalBody: "Invalid value for reasoning_effort: 'high'. Supported values are: low, medium."
            ),
            ["low", "medium"],
            "the subject was refused, so it is not an option"
        )
        XCTAssertEqual(
            CloudReasoningProbe.ladder(
                fromRefusalBody: "reasoning_effort: 'max' is not valid. Valid values are high, medium, low."
            ),
            ["low", "medium", "high"]
        )
        XCTAssertEqual(
            CloudReasoningProbe.ladder(
                fromRefusalBody: "Reasoning-effort 'off' is unsupported. Allowed: none, low, high."
            ),
            ["none", "low", "high"],
            "a different spelling of the field plus a known subject"
        )
        // The rule stays narrow on purpose: a list announced BEFORE its first
        // value keeps every member, and one further value is not a ladder.
        XCTAssertEqual(
            CloudReasoningProbe.ladder(
                fromRefusalBody: #"reasoning_effort must be one of "high", "low" or "max""#
            ),
            ["low", "high", "max"],
            "the subject here IS an option"
        )
        XCTAssertNil(
            CloudReasoningProbe.ladder(
                fromRefusalBody: "Invalid value for reasoning_effort: 'high'. Supported values are: low."
            ),
            "dropping the subject leaves one value, which is not a set"
        )
        // A rejected value is NEVER offered back, even when dropping it leaves
        // only one value: `ladder` needs two known values for a menu (so nil),
        // while `acceptedEfforts` can still use the one supported rung.
        XCTAssertNil(
            CloudReasoningProbe.ladder(
                fromRefusalBody: "Invalid value for reasoning_effort: 'high'. Supported: medium."
            )
        )
        XCTAssertEqual(
            CloudReasoningProbe.acceptedEfforts(
                fromRefusalBody: "Invalid value for reasoning_effort: 'high'. Supported: medium."
            ),
            ["medium"]
        )
    }

    func testValueRefusalClassificationCoversRealProviderShapesAndNeverConfusesFieldRefusals() {
        let valueBodies: [(String, String)] = [
            ("low", "3 request validation errors: Input should be 'medium', 'high' or 'max', field: 'reasoning_effort.literal['medium','high','max']', value: 'low'; Input should be a valid integer, field: 'reasoning_effort.int', value: 'low'"),
            ("minimal", "Input should be 'low', 'medium', 'high', 'xhigh', 'max', 'none' or 'adaptive', field: 'reasoning_effort.literal[...]', value: 'minimal'"),
            ("none", "GLM-5.3 is a thinking-only model; disabling thinking (reasoning_effort='none') is not supported."),
            ("high", "Unexpected reasoning effort high. Supported types are xhigh (default), medium, and low."),
            ("high", "reasoning_effort must be one of low, medium, high"),
            ("high", "reasoning_effort must be low or high"),
            ("high", #"{"error":{"message":"reasoning_effort 'high' is not supported for this model","param":"reasoning_effort","code":"invalid_request_error"}}"#),
            ("high", "reasoning_effort 'none' is not supported. Use 'low' for the least reasoning."),
            ("high", "reasoning_effort does not support 'high' (use low or medium)"),
            ("high", "reasoning_effort expected one of: low, medium"),
            ("high", "reasoning_effort only supports low and medium"),
            ("high", "reasoning_effort only accepts low, medium, high"),
            ("high", "reasoning_effort 'high' is not a valid value"),
            ("high", "reasoning_effort must be one of: low, medium, high"),
            ("high", "reasoning_effort must be one of the following values: low, medium, high"),
            ("high", "reasoning_effort must be either low, medium, or high"),
            ("high", "reasoning_effort must be one of [low, medium, high]"),
            ("high", "reasoning_effort should be one of: none, minimal, low, medium, high"),
            ("high", "reasoning_effort: only 'low' and 'medium' are supported"),
            ("high", "Unsupported reasoning effort: high. Supported values are: xhigh, medium, low."),
            ("high", #"{"detail":[{"type":"literal_error","loc":["body","reasoning_effort"],"msg":"Input should be 'low', 'medium' or 'high'","input":"high"}]}"#),
            ("high", "'high' is not a valid reasoning effort"),
            ("high", "high is not a valid reasoning_effort"),
            ("high", "Unsupported reasoning effort: high"),
            ("high", "Unsupported reasoning effort high"),
            ("high", "Invalid effort value 'high' for reasoning_effort"),
            ("none", #"{"error":{"message":"GLM-5.3 is a thinking-only model; disabling thinking is not supported.","param":"reasoning_effort","code":"invalid_request_error"}}"#),
            ("high", "reasoning_effort 'high' is not a valid value. Supported values are: low, medium.")
        ]
        for (sent, body) in valueBodies {
            XCTAssertTrue(CloudReasoningProbe.namesReasoningEffortField(body), body)
            XCTAssertTrue(CloudReasoningProbe.refusalIsAboutTheValue(body), "should be value-level: \(body)")
            XCTAssertFalse(OpenAICloudChatService.recordsReasoningRefusal(body: body), "must never latch: \(body)")
            XCTAssertTrue(OpenAICloudChatService.shouldRetryWithoutReasoningEffort(status: 400, body: body), body)
            _ = sent
        }

        let fieldBodies = [
            "reasoning_effort is not supported for this model",
            "this model does not support reasoning_effort",
            #"{"error":{"message":"reasoning_effort is not supported for this model","param":"reasoning_effort","code":"unsupported_value"}}"#,
            #"{"error":{"message":"Unsupported parameter: reasoning_effort","param":"reasoning_effort","code":"unsupported_parameter"}}"#,
            #"{"error":{"message":"Unrecognized request argument supplied: reasoning_effort","code":"invalid_request_error"}}"#
        ]
        for body in fieldBodies {
            XCTAssertFalse(CloudReasoningProbe.refusalIsAboutTheValue(body), "should be field-level: \(body)")
            XCTAssertTrue(OpenAICloudChatService.recordsReasoningRefusal(body: body), body)
            XCTAssertNil(CloudReasoningProbe.acceptedEfforts(fromRefusalBody: body), body)
        }
    }

    func testAcceptedEffortsAndLadderNeverReadTrailersOrRejectedValues() throws {
        let union = "3 request validation errors: Input should be 'medium', 'high' or 'max', field: 'reasoning_effort.literal['medium','high','max']', value: 'low'; Input should be a valid integer, field: 'reasoning_effort.int', value: 'low'"
        XCTAssertEqual(CloudReasoningProbe.ladder(fromRefusalBody: union), ["medium", "high", "max"])
        XCTAssertEqual(CloudReasoningProbe.acceptedEfforts(fromRefusalBody: union), ["medium", "high", "max"])

        let minimal = "Input should be 'low', 'medium', 'high', 'xhigh', 'max', 'none' or 'adaptive', field: 'reasoning_effort.literal[...]', value: 'minimal'"
        let minimalLadder = try XCTUnwrap(CloudReasoningProbe.ladder(fromRefusalBody: minimal))
        XCTAssertFalse(minimalLadder.contains("reasoning_effort"))
        XCTAssertFalse(minimalLadder.contains("minimal"))
        XCTAssertTrue(minimalLadder.contains("low"))
        XCTAssertEqual(CloudReasoningProbe.acceptedEfforts(fromRefusalBody: minimal)?.contains("minimal"), false)

        XCTAssertEqual(
            CloudReasoningProbe.acceptedEfforts(fromRefusalBody: "reasoning_effort does not support 'high' (use low or medium)"),
            ["low", "medium"]
        )
        XCTAssertEqual(
            CloudReasoningProbe.ladder(fromRefusalBody: "reasoning_effort does not support 'high' (use low or medium)"),
            ["low", "medium"]
        )
        XCTAssertEqual(
            CloudReasoningProbe.acceptedEfforts(fromRefusalBody: "reasoning_effort 'none' is not supported. Use 'low' for the least reasoning."),
            ["low"]
        )
        XCTAssertEqual(
            CloudReasoningProbe.acceptedEfforts(fromRefusalBody: "Only 'low' is supported for reasoning_effort"),
            ["low"]
        )
        XCTAssertNil(
            CloudReasoningProbe.acceptedEfforts(fromRefusalBody: "Input should be 'low'"),
            "a body that never names the field is not read as a reasoning_effort list"
        )
        XCTAssertEqual(
            CloudReasoningProbe.acceptedEfforts(fromRefusalBody: "reasoning_effort Input should be 'low'"),
            ["low"]
        )
        let pydantic = #"{"detail":[{"type":"literal_error","loc":["body","reasoning_effort"],"msg":"Input should be 'low', 'medium' or 'high'","input":"high"}]}"#
        XCTAssertEqual(CloudReasoningProbe.acceptedEfforts(fromRefusalBody: pydantic), ["low", "medium"])
        XCTAssertEqual(CloudReasoningProbe.ladder(fromRefusalBody: pydantic), ["low", "medium"])
    }

    func testListlessAndNegatedValueRefusalsAreValueLevelAndNeverLatch() {
        let valueBodies: [(body: String, expectedAccepted: [String]?)] = [
            (#"{"error":{"message":"'high' is not a supported value for reasoning_effort","param":"reasoning_effort","code":"invalid_request_error"}}"#, nil),
            (#"{"error":{"message":"Invalid effort: high","param":"reasoning_effort","code":"invalid_value"}}"#, nil),
            (#"{"error":{"message":"Unsupported effort: high","param":"reasoning_effort","code":"invalid_request_error"}}"#, nil),
            (#"{"error":{"message":"reasoning_effort cannot be 'high'","param":"reasoning_effort","code":"invalid_value"}}"#, nil),
            (#"{"error":{"message":"The value of reasoning_effort is not valid: high","param":"reasoning_effort"}}"#, nil),
            (#"{"error":{"message":"reasoning_effort must not be 'none'","param":"reasoning_effort","code":"invalid_value"}}"#, nil),
            (#"{"error":{"message":"reasoning_effort should not be 'none'","param":"reasoning_effort","code":"invalid_value"}}"#, nil),
            (#"{"error":{"message":"reasoning_effort is not allowed to be 'none'","param":"reasoning_effort","code":"invalid_value"}}"#, nil),
            (#"{"error":{"message":"reasoning_effort is invalid. Allowed values are low, medium","param":"reasoning_effort","code":"invalid_value"}}"#, ["low", "medium"]),
            (#"{"error":{"message":"reasoning_effort is invalid. Valid values are low, high","param":"reasoning_effort","code":"invalid_value"}}"#, ["low", "high"]),
            (#"{"error":{"message":"reasoning_effort is invalid. Accepted values are medium, high","param":"reasoning_effort","code":"invalid_value"}}"#, ["medium", "high"]),
            ("this model does not support reasoning_effort 'high'", nil),
            ("reasoning_effort does not support reasoning_effort='none'", nil),
            (#"{"error":{"message":"reasoning_effort is invalid: high","param":"reasoning_effort"}}"#, nil),
            (#"{"error":{"message":"reasoning_effort is invalid (got high)","param":"reasoning_effort"}}"#, nil),
            (#"{"error":{"message":"reasoning_effort is not supported for value 'high'","param":"reasoning_effort"}}"#, nil),
            (#"{"error":{"message":"reasoning_effort is not supported: high","param":"reasoning_effort"}}"#, nil),
            (#"{"error":{"message":"reasoning_effort 'high' is not one of the accepted values","param":"reasoning_effort"}}"#, nil),
            (#"{"error":{"message":"reasoning_effort 'high', which is not supported, was provided","param":"reasoning_effort"}}"#, nil),
            (#"{"detail":[{"type":"literal_error","loc":["body","reasoning_effort"],"msg":"Input should be 'low' or 'medium'","input":"high"}]}"#, ["low", "medium"]),
            (#"{"error":{"message":"Invalid value for 'reasoning_effort': 'high'","param":"reasoning_effort"}}"#, nil),
            (#"{"error":{"message":"Unsupported value for reasoning_effort: high","param":"reasoning_effort"}}"#, nil),
            (#"{"error":{"message":"reasoning_effort: not allowed: 'high'","param":"reasoning_effort"}}"#, nil)
        ]
        for item in valueBodies {
            XCTAssertTrue(CloudReasoningProbe.namesReasoningEffortField(item.body), item.body)
            XCTAssertTrue(CloudReasoningProbe.refusalIsAboutTheValue(item.body), "should be value-level: \(item.body)")
            XCTAssertFalse(OpenAICloudChatService.recordsReasoningRefusal(body: item.body), "must never latch: \(item.body)")
            XCTAssertTrue(OpenAICloudChatService.shouldRetryWithoutReasoningEffort(status: 400, body: item.body), item.body)
            XCTAssertEqual(
                CloudReasoningProbe.acceptedEfforts(fromRefusalBody: item.body),
                item.expectedAccepted,
                item.body
            )
        }

        // Genuine field-level refusals still classify as field-level and latch.
        let fieldBodies = [
            "reasoning_effort is not supported for this model",
            "reasoning_effort is not allowed for this model",
            "reasoning_effort is not permitted",
            "reasoning_effort is invalid for this endpoint",
            "reasoning_effort is invalid for deepseek-v4",
            "reasoning_effort is unrecognized",
            "this model does not support reasoning_effort",
            #"{"error":{"message":"reasoning_effort is not supported for this model","param":"reasoning_effort","code":"unsupported_value"}}"#,
            #"{"detail":[{"type":"extra_forbidden","loc":["body","reasoning_effort"],"msg":"Extra inputs are not permitted","input":"high"}]}"#
        ]
        for body in fieldBodies {
            XCTAssertFalse(CloudReasoningProbe.refusalIsAboutTheValue(body), "should be field-level: \(body)")
            XCTAssertTrue(OpenAICloudChatService.recordsReasoningRefusal(body: body), body)
            XCTAssertNil(CloudReasoningProbe.acceptedEfforts(fromRefusalBody: body), body)
        }
    }

    func testRejectedValueParserNeverDropsAdvertisedValuesInListAnnouncements() {
        let single = #"{"error":{"message":"Allowed values for reasoning_effort: 'low'","param":"reasoning_effort","code":"invalid_value"}}"#
        XCTAssertEqual(CloudReasoningProbe.acceptedEfforts(fromRefusalBody: single), ["low"])
        XCTAssertNil(CloudReasoningProbe.ladder(fromRefusalBody: single))
        XCTAssertTrue(CloudReasoningProbe.refusalIsAboutTheValue(single))
        XCTAssertFalse(OpenAICloudChatService.recordsReasoningRefusal(body: single))

        let validTwo = #"{"error":{"message":"Valid values for reasoning_effort: 'low', 'medium'","param":"reasoning_effort","code":"invalid_value"}}"#
        XCTAssertEqual(CloudReasoningProbe.acceptedEfforts(fromRefusalBody: validTwo), ["low", "medium"])
        XCTAssertEqual(CloudReasoningProbe.ladder(fromRefusalBody: validTwo), ["low", "medium"])

        let supportedTwo = #"{"error":{"message":"Supported values for reasoning_effort: 'low', 'medium'","param":"reasoning_effort","code":"invalid_value"}}"#
        XCTAssertEqual(CloudReasoningProbe.acceptedEfforts(fromRefusalBody: supportedTwo), ["low", "medium"])
        XCTAssertEqual(CloudReasoningProbe.ladder(fromRefusalBody: supportedTwo), ["low", "medium"])

        // Explicit rejection grammar still strips the rejected value even when
        // a sloppy provider repeats it inside the accepted list.
        let sloppy = "Invalid value for reasoning_effort: 'high'. Supported values are: high, medium."
        XCTAssertEqual(CloudReasoningProbe.acceptedEfforts(fromRefusalBody: sloppy), ["medium"])
    }

    func testReasoningRefusalIsNotRetriedAsACacheKeyProblem() {
        let body = "reasoning_effort is not supported by this model"
        XCTAssertTrue(OpenAICloudChatService.shouldRetryWithoutReasoningEffort(status: 400, body: body))
        XCTAssertFalse(
            OpenAICloudChatService.shouldRetryWithoutCacheKey(
                status: 400,
                body: body,
                reasoningEffortIsSent: true
            ),
            "while the effort is in the request, its own retry is the one to try"
        )
        XCTAssertTrue(
            OpenAICloudChatService.shouldRetryWithoutCacheKey(
                status: 400,
                body: body,
                reasoningEffortIsSent: false
            ),
            "with no effort sent, the reasoning retry cannot clear anything and the blind retry is the only recovery"
        )
        XCTAssertFalse(
            OpenAICloudChatService.shouldRetryWithoutReasoningEffort(status: 400, body: "invalid model"),
            "only a body naming the field earns the retry"
        )
        XCTAssertFalse(
            OpenAICloudChatService.shouldRetryWithoutReasoningEffort(status: 429, body: body)
        )
    }

    // MARK: - Catalog

    func testCatalogExtractionReadsEveryPublishedShape() throws {
        let json = """
        {"data":[
          {"id":"a","reasoning_options":[{"type":"effort","values":["high","low"]}]},
          {"id":"b","variants":{"high":{},"max":{}}},
          {"id":"c","capabilities":{"reasoning_effort_values":["medium","minimal"]}},
          {"id":"d","reasoning_effort_values":["high"]},
          {"id":"e","reasoning":false},
          {"id":"f","reasoning":true},
          {"id":"g","reasoning_parameters":{"efforts":["xhigh","none","low","high"]}},
          {"id":"h","capabilities":{"reasoning":{"supported":true,"toggle":true,"effort":["low","high","max"]}}},
          {"id":"i","capabilities":{"reasoning":{"supported":false,"effort":["low","high"]}}},
          {"id":"j","capabilities":{"reasoning":{"supported":true,"toggle":true}}},
          {"id":"k","capabilities":{"reasoning":{"supported":true,"effort":"max"}}}
        ]}
        """
        let entries = OpenAICloudChatService.decodeModelCatalog(from: Data(json.utf8))
        func reasoning(_ id: String) -> [String]? {
            guard let entry = entries.first(where: { $0.id == id }) else { return nil }
            return entry.reasoningEffortValues
        }
        XCTAssertEqual(reasoning("a"), ["low", "high"])
        XCTAssertEqual(reasoning("b"), ["high", "max"])
        XCTAssertEqual(reasoning("c"), ["minimal", "medium"])
        XCTAssertEqual(reasoning("d"), ["high"])
        XCTAssertEqual(reasoning("e"), [], "reasoning:false is a definite no, not unknown")
        XCTAssertNil(reasoning("f"), "reasoning:true with no values is unknown, never any value")
        XCTAssertEqual(
            reasoning("g"),
            ["none", "low", "high", "xhigh"],
            "Synthetic publishes the ladder on the entry itself"
        )
        XCTAssertEqual(
            reasoning("h"),
            ["low", "high", "max"],
            "OpenCode Zen nests the ladder under capabilities.reasoning"
        )
        XCTAssertEqual(
            reasoning("i"),
            [],
            "a published supported:false is a definite no, and outranks a list beside it"
        )
        XCTAssertNil(reasoning("j"), "a toggle with no values is unknown, never any value")
        XCTAssertEqual(reasoning("k"), ["max"], "a lone word is still a ladder")
    }

    /// A `variants` OBJECT carries whatever the provider varies its serving by.
    /// Treating every key as an effort level offered `fp8`/`bf16`/`instruct` in
    /// the composer, and unknown words are deliberately kept, so picking one
    /// sent it as `reasoning_effort`. Only keys that name a level are read.
    func testCatalogVariantsObjectOnlyContributesEffortKeys() {
        let json = """
        {"data":[
          {"id":"quantized","variants":{"fp8":{},"bf16":{},"instruct":{}}},
          {"id":"mixed","variants":{"fp8":{},"low":{},"high":{}}},
          {"id":"levels","variants":{"low":{},"medium":{},"high":{}}},
          {"id":"records","variants":[{"id":"low","reasoningEffort":"low"},{"id":"fp8"}]}
        ]}
        """
        let entries = OpenAICloudChatService.decodeModelCatalog(from: Data(json.utf8))
        func reasoning(_ id: String) -> [String]? {
            guard let entry = entries.first(where: { $0.id == id }) else { return nil }
            return entry.reasoningEffortValues
        }
        XCTAssertNil(
            reasoning("quantized"),
            "quantization variants are not a reasoning ladder"
        )
        XCTAssertEqual(
            reasoning("mixed"),
            ["low", "high"],
            "the effort keys survive and the unrelated ones are dropped"
        )
        XCTAssertEqual(reasoning("levels"), ["low", "medium", "high"])
        XCTAssertEqual(
            reasoning("records"),
            ["low"],
            "the array form says which records carry an effort, so it needs no gate"
        )
    }

    /// Every published shape answers the SAME question for ONE model, so the
    /// first that names a ladder wins and the shapes beside it are not read.
    ///
    /// They used to be UNIONED, which is what put options from another model (or
    /// from no model) in the composer: an entry naming the model's own efforts
    /// in `reasoning_parameters` and its serving variants in `variants` offered
    /// the variants spelled like levels as effort values, so the menu could show
    /// `max` beside a ladder that never contained it. The count is the point
    /// here -- one source, exactly -- so the assertions compare whole lists.
    func testCatalogShapesArePrecedenceNotAUnion() {
        let json = """
        {"data":[
          {"id":"efforts-and-variants",
           "reasoning_parameters":{"efforts":["low","medium","high"]},
           "variants":{"fp8":{},"max":{}}},
          {"id":"options-and-capabilities",
           "reasoning_options":[{"type":"effort","values":["low","high"]}],
           "capabilities":{"reasoning":{"supported":true,"effort":["minimal","low","high","max"]}}},
          {"id":"capabilities-and-variants",
           "capabilities":{"reasoning":{"supported":true,"effort":["low","high"]}},
           "variants":{"xhigh":{}}},
          {"id":"app-convention-and-bare",
           "capabilities":{"reasoning_effort_values":["low","medium"]},
           "reasoning_effort_values":["high"]},
          {"id":"variants-only","variants":{"low":{},"medium":{}}}
        ]}
        """
        let entries = OpenAICloudChatService.decodeModelCatalog(from: Data(json.utf8))
        func reasoning(_ id: String) -> [String]? {
            guard let entry = entries.first(where: { $0.id == id }) else { return nil }
            return entry.reasoningEffortValues
        }
        XCTAssertEqual(
            reasoning("efforts-and-variants"),
            ["low", "medium", "high"],
            "the model's own ladder, never the serving variants beside it"
        )
        XCTAssertEqual(
            reasoning("options-and-capabilities"),
            ["low", "high"],
            "models.dev's effort options outrank a second shape on the same entry"
        )
        XCTAssertEqual(
            reasoning("capabilities-and-variants"),
            ["low", "high"],
            "a nested ladder outranks the variant keys"
        )
        XCTAssertEqual(
            reasoning("app-convention-and-bare"),
            ["low", "medium"],
            "the app's own key outranks the bare array"
        )
        XCTAssertEqual(
            reasoning("variants-only"),
            ["low", "medium"],
            "with nothing better, the variant keys are still read"
        )
    }

    /// The composer needs an answer it can RESOLVE, not merely a decoded entry:
    /// these are the payloads the two real gateways return, and neither host has
    /// a fallback row, so an unresolvable model is exactly the reported symptom
    /// (a Reasoning menu that offers only Default).
    func testAGatewaysPublishedLadderReachesTheComposerThroughTheStore() throws {
        let synthetic = """
        {"data":[{"id":"hf:zai-org/GLM-5.3","reasoning_parameters":{"efforts":["low","high","max"]}}]}
        """
        let openCode = """
        {"object":"list","data":[{"id":"deepseek-v4.1-flash",
          "capabilities":{"tools":{"supported":true},
                          "reasoning":{"supported":true,"toggle":true,"effort":["low","high","max"]}}}]}
        """
        for (host, payload, model) in [
            ("https://api.synthetic.new/openai/v1", synthetic, "hf:zai-org/GLM-5.3"),
            ("https://opencode.ai/zen/v1", openCode, "deepseek-v4.1-flash")
        ] {
            let provider = CloudProvider(
                id: "gateway",
                displayName: "Gateway",
                openAIBaseURL: URL(string: host)!
            )
            let defaults = makeDefaults()
            XCTAssertNil(
                CloudReasoningPolicy.resolve(modelId: model, provider: provider, defaults: defaults),
                "nothing is known before the catalog is read, which is why the menu was empty"
            )
            let entries = OpenAICloudChatService.decodeModelCatalog(from: Data(payload.utf8))
            CloudReasoningPolicy.setObserved(
                CloudReasoningCatalog.ladders(from: entries),
                forProviderId: provider.id,
                defaults: defaults
            )
            let ladder = CloudReasoningPolicy.resolve(
                modelId: model,
                provider: provider,
                defaults: defaults
            )
            XCTAssertEqual(ladder?.options, ["low", "high", "max"], host)
            XCTAssertEqual(ladder?.source, .catalog, host)
        }
    }

    func testACatalogSilentAboutAModelStoresNoLadderForIt() {
        let entries = [
            CloudModelCatalogEntry(id: "names-levels", reasoningEffortValues: ["low", "high"]),
            CloudModelCatalogEntry(id: "says-none", reasoningEffortValues: []),
            CloudModelCatalogEntry(id: "says-nothing", reasoningEffortValues: nil),
            CloudModelCatalogEntry(id: "   ", reasoningEffortValues: ["low", "high"])
        ]
        let ladders = CloudReasoningCatalog.ladders(from: entries)
        XCTAssertEqual(ladders["names-levels"]?.options, ["low", "high"])
        XCTAssertEqual(ladders["names-levels"]?.source, .catalog)
        XCTAssertEqual(
            ladders["says-none"]?.options,
            [],
            "an empty list is an answer -- no levels -- so no probe is spent on it"
        )
        XCTAssertNil(ladders["says-nothing"], "silence is not an answer")
        XCTAssertNil(ladders[""])
    }

    // MARK: - Request shape

    func testNilEffortLeavesTheBodyIdentical() throws {
        let service = makeService()
        let messages = [CloudChatMessage(role: "user", content: "hi")]
        let plain = try service.makeRequest(
            model: "m", messages: messages, params: CloudChatGenerationParams()
        )
        let nilEffort = try service.makeRequest(
            model: "m", messages: messages, params: CloudChatGenerationParams(reasoningEffort: nil)
        )
        XCTAssertEqual(plain.httpBody, nilEffort.httpBody)
        XCTAssertNil(try body(of: plain)["reasoning_effort"])

        let selected = try service.makeRequest(
            model: "m", messages: messages, params: CloudChatGenerationParams(reasoningEffort: "max")
        )
        XCTAssertEqual(try body(of: selected)["reasoning_effort"] as? String, "max")
    }

    func testARefusalLatchStopsTheFieldWithoutChangingTheParams() throws {
        let memory = CloudReasoningMemory()
        let service = makeService(reasoningMemory: memory)
        let messages = [CloudChatMessage(role: "user", content: "hi")]
        let params = CloudChatGenerationParams(reasoningEffort: "high")

        memory.declineReasoningEffort(
            endpoint: chatEndpoint,
            model: "m"
        )
        let latched = try service.makeRequest(model: "m", messages: messages, params: params)
        XCTAssertNil(try body(of: latched)["reasoning_effort"])

        // The retry's own decision can still include it, which is how the one
        // request that earns the latch is sent.
        let forced = try service.makeRequest(
            model: "m", messages: messages, params: params, reasoningEffortIsSent: true
        )
        XCTAssertEqual(try body(of: forced)["reasoning_effort"] as? String, "high")
    }

    // MARK: - Resolution states

    /// "Nothing discovered" and "this model has no reasoning control" are
    /// different answers. Collapsing them made the composer offer a Settings
    /// shortcut for a model that is definitively fixed.
    func testResolutionKeepsNoControlApartFromUnknown() {
        func choices(
            modelId: String = "m",
            override: [String]? = nil,
            refused: Bool = false,
            observed: CloudReasoningLadder? = nil,
            fallback: CloudReasoningLadder? = nil
        ) -> CloudReasoningChoices {
            CloudReasoningPolicy.resolveChoices(
                modelId: modelId,
                override: override,
                refused: refused,
                observed: observed,
                fallback: fallback
            )
        }
        XCTAssertEqual(choices(), .unknown)
        XCTAssertEqual(choices(refused: true), .noControl)
        XCTAssertEqual(
            choices(observed: CloudReasoningLadder(options: [], source: .catalog)),
            .noControl,
            "a catalog reasoning:false is a definite no, not silence"
        )
        XCTAssertEqual(
            choices(observed: CloudReasoningLadder(options: ["low", "high"], source: .catalog)),
            .ladder(CloudReasoningLadder(options: ["low", "high"], source: .catalog))
        )
        XCTAssertEqual(
            choices(
                override: ["max"],
                refused: true,
                observed: CloudReasoningLadder(options: ["low"], source: .catalog)
            ),
            .ladder(CloudReasoningLadder(options: ["max"], source: .override)),
            "an override still outranks a refusal"
        )
        XCTAssertEqual(choices(modelId: "   "), .unknown)
        // The send path's view of the same facts.
        XCTAssertNil(choices(refused: true).ladder)
        XCTAssertEqual(choices(observed: CloudReasoningLadder(options: [], source: .catalog)).options, [])
    }

    /// Automatic discovery is worth a pass when nothing is known, when the only
    /// answer is the FALLBACK TABLE this build ships, and when the answer came
    /// from the provider's own catalog: an unbilled `/models` GET overrides both
    /// an assumption and a catalog entry recorded earlier (by an older build, or
    /// before the provider widened its levels), while a probe's ladder, an
    /// operator override and a refusal are answers about the endpoint itself.
    func testDiscoveryRefreshesAnAssumedOrCatalogLadderButNotAConfirmedOne() {
        for refreshable in [CloudReasoningLadder.Source.table, .catalog] {
            XCTAssertTrue(
                ContentView.reasoningDiscoveryMayRefresh(
                    .ladder(CloudReasoningLadder(options: ["low"], source: refreshable))
                ),
                refreshable.rawValue
            )
        }
        for source in [CloudReasoningLadder.Source.probe, .override, .unknown] {
            XCTAssertFalse(
                ContentView.reasoningDiscoveryMayRefresh(
                    .ladder(CloudReasoningLadder(options: ["low"], source: source))
                ),
                source.rawValue
            )
        }
        XCTAssertTrue(ContentView.reasoningDiscoveryMayRefresh(.unknown))
        XCTAssertFalse(ContentView.reasoningDiscoveryMayRefresh(.noControl))
    }

    // MARK: - Store lifecycle

    /// A hand-typed override describes the MODEL, so re-pointing the provider
    /// keeps it; the ladders and refusals it learned from the old endpoint do
    /// not survive.
    func testClearEndpointStateKeepsAnOperatorOverride() {
        let defaults = makeDefaults()
        let provider = makeProvider()
        CloudReasoningPolicy.setObserved(
            ["m": CloudReasoningLadder(options: ["low", "high"], source: .catalog)],
            forProviderId: provider.id,
            defaults: defaults
        )
        CloudReasoningPolicy.setOverride(
            model: "m", options: ["max"], providerId: provider.id, defaults: defaults
        )
        CloudReasoningPolicy.recordRefusal(model: "other", providerId: provider.id, defaults: defaults)

        CloudReasoningPolicy.clearEndpointState(forProviderId: provider.id, defaults: defaults)

        XCTAssertTrue(
            CloudReasoningPolicy.observedLadders(forProviderId: provider.id, defaults: defaults).isEmpty
        )
        XCTAssertTrue(
            CloudReasoningPolicy.refusedModels(forProviderId: provider.id, defaults: defaults).isEmpty
        )
        XCTAssertEqual(
            CloudReasoningPolicy.overrides(forProviderId: provider.id, defaults: defaults)["m"],
            ["max"]
        )
    }

    func testClearProviderStateDropsTheOverrideToo() {
        let defaults = makeDefaults()
        let provider = makeProvider()
        CloudReasoningPolicy.setOverride(
            model: "m", options: ["max"], providerId: provider.id, defaults: defaults
        )
        CloudReasoningPolicy.recordRefusal(model: "m", providerId: provider.id, defaults: defaults)

        CloudReasoningPolicy.clearProviderState(forProviderId: provider.id, defaults: defaults)

        XCTAssertTrue(
            CloudReasoningPolicy.overrides(forProviderId: provider.id, defaults: defaults).isEmpty
        )
        XCTAssertTrue(
            CloudReasoningPolicy.refusedModels(forProviderId: provider.id, defaults: defaults).isEmpty
        )
    }

    /// Unregistering one model must leave its neighbours -- typed or recorded --
    /// exactly as stored, in every store.
    func testRemovingAModelLeavesItsNeighbours() {
        let defaults = makeDefaults()
        let provider = makeProvider()
        CloudReasoningPolicy.setOverride(
            model: "gone", options: ["max"], providerId: provider.id, defaults: defaults
        )
        CloudReasoningPolicy.setOverride(
            model: "kept", options: ["low"], providerId: provider.id, defaults: defaults
        )
        CloudReasoningPolicy.setObserved(
            [
                "gone": CloudReasoningLadder(options: ["low"], source: .probe),
                "kept": CloudReasoningLadder(options: ["high"], source: .probe)
            ],
            forProviderId: provider.id,
            defaults: defaults
        )
        CloudReasoningPolicy.recordRefusal(model: "gone", providerId: provider.id, defaults: defaults)
        CloudReasoningPolicy.recordRefusal(model: "kept", providerId: provider.id, defaults: defaults)

        CloudReasoningPolicy.removeModel("gone", providerId: provider.id, defaults: defaults)

        XCTAssertEqual(
            CloudReasoningPolicy.overrides(forProviderId: provider.id, defaults: defaults),
            ["kept": ["low"]]
        )
        XCTAssertEqual(
            CloudReasoningPolicy.observedLadders(forProviderId: provider.id, defaults: defaults)["kept"]?.options,
            ["high"]
        )
        XCTAssertNil(
            CloudReasoningPolicy.observedLadders(forProviderId: provider.id, defaults: defaults)["gone"]
        )
        XCTAssertEqual(
            CloudReasoningPolicy.refusedModels(forProviderId: provider.id, defaults: defaults),
            ["kept"],
            "the refusal for the model that is still registered must survive"
        )
        XCTAssertEqual(
            CloudReasoningPolicy.resolve(
                modelId: "kept", provider: provider, defaults: defaults
            )?.source,
            .override
        )
    }

    /// The whole-blob decode must not cost an entry this build cannot read, and
    /// must not fail because of one: the per-entry pass is the fallback. The
    /// write half has to go through the SAME key the neighbour lives in to mean
    /// anything: this used to call `recordRefusal`, which writes the refusal
    /// store, so re-reading the observed key could pass without a single byte
    /// of the neighbour's store being touched.
    func testAnUndecodableObservedNeighbourIsSkippedNotFatal() throws {
        let defaults = makeDefaults()
        let provider = makeProvider()
        let key = CloudReasoningPolicy.observedKey(for: provider.id)
        let raw: [String: Any] = [
            "neighbour": "not-a-ladder",
            "target": ["options": ["high", "low"], "source": "catalog"]
        ]
        defaults.set(
            try JSONSerialization.data(withJSONObject: raw, options: [.sortedKeys]),
            forKey: key
        )

        let ladders = CloudReasoningPolicy.observedLadders(forProviderId: provider.id, defaults: defaults)
        XCTAssertEqual(ladders["target"]?.options, ["low", "high"])
        XCTAssertNil(ladders["neighbour"])

        // A per-model write to the observed store must leave the unreadable
        // neighbour exactly as stored.
        CloudReasoningPolicy.removeModel("target", providerId: provider.id, defaults: defaults)
        let stored = try XCTUnwrap(
            JSONSerialization.jsonObject(with: try XCTUnwrap(defaults.data(forKey: key))) as? [String: Any]
        )
        XCTAssertEqual(stored["neighbour"] as? String, "not-a-ladder")
        XCTAssertNil(stored["target"], "the model the call named is the one removed")
    }

    /// One pass must not erase what another wrote: the merge's read and write
    /// are one locked operation, so a ladder a probe stored while a caller was
    /// reading the store survives that caller's later merge. The race itself
    /// cannot be scheduled, so the contract is pinned through the store API.
    func testMergeObservedKeepsModelsItWasNotToldAbout() {
        let defaults = makeDefaults()
        let provider = makeProvider()
        XCTAssertTrue(
            CloudReasoningPolicy.mergeObserved(
                ["first": CloudReasoningLadder(options: ["low"], source: .catalog)],
                forProviderId: provider.id,
                defaults: defaults
            )
        )
        XCTAssertTrue(
            CloudReasoningPolicy.mergeObserved(
                ["second": CloudReasoningLadder(options: ["high"], source: .probe)],
                forProviderId: provider.id,
                defaults: defaults
            )
        )
        let stored = CloudReasoningPolicy.observedLadders(forProviderId: provider.id, defaults: defaults)
        XCTAssertEqual(stored["first"]?.options, ["low"])
        XCTAssertEqual(stored["second"]?.source, .probe)
        XCTAssertFalse(
            CloudReasoningPolicy.mergeObserved(
                ["first": CloudReasoningLadder(options: ["low"], source: .catalog)],
                forProviderId: provider.id,
                defaults: defaults
            ),
            "writing the ladder that is already stored is not a change"
        )
    }

    /// A refresh could previously only add or overwrite, so a ladder a provider
    /// STOPPED publishing was served for as long as the store lived. The
    /// withdrawal is the catalog's alone: a probe's answer and the operator's
    /// override are not its to retract.
    func testACatalogRefreshWithdrawsALadderTheProviderStoppedPublishing() {
        let defaults = makeDefaults()
        let provider = makeProvider()
        CloudReasoningPolicy.setObserved(
            [
                "withdrawn": CloudReasoningLadder(options: ["low", "high"], source: .catalog),
                "learned": CloudReasoningLadder(options: ["max"], source: .probe)
            ],
            forProviderId: provider.id,
            defaults: defaults
        )
        XCTAssertTrue(
            CloudReasoningPolicy.mergeCatalogObservations(
                ["widened": CloudReasoningLadder(options: ["low", "medium", "high"], source: .catalog)],
                withdrawingFor: ["withdrawn", "learned"],
                forProviderId: provider.id,
                defaults: defaults
            )
        )
        let stored = CloudReasoningPolicy.observedLadders(forProviderId: provider.id, defaults: defaults)
        XCTAssertNil(stored["withdrawn"], "a published answer the provider withdrew is not kept")
        XCTAssertEqual(stored["learned"]?.source, .probe, "a probe's answer is not the catalog's to retract")
        XCTAssertEqual(stored["widened"]?.options, ["low", "medium", "high"])
        XCTAssertFalse(
            CloudReasoningPolicy.mergeCatalogObservations(
                [:],
                withdrawingFor: ["withdrawn", "learned"],
                forProviderId: provider.id,
                defaults: defaults
            ),
            "nothing left to withdraw or write"
        )
    }

    /// The sync's withdrawal rule the Test & Sync card relies on: a model that
    /// left the registration loses its ladder, and a model the provider still
    /// lists but stopped publishing a CATALOG ladder for loses THAT ladder (a
    /// probe's answer is not the catalog's to retract). Naming the silent ones
    /// is what makes the withdrawal reach disk: the final write merges, so a
    /// local deletion alone was a no-op.
    func testACatalogWithdrawalNamesRetiredAndSilentModelsOnly() {
        let previous: [String: CloudReasoningLadder] = [
            "retired": CloudReasoningLadder(options: ["low"], source: .catalog),
            "silent": CloudReasoningLadder(options: ["low", "high"], source: .catalog),
            "probed-silent": CloudReasoningLadder(options: ["max"], source: .probe),
            "published": CloudReasoningLadder(options: ["low"], source: .catalog)
        ]
        let published = [
            "published": CloudReasoningLadder(options: ["low", "medium"], source: .catalog)
        ]
        let registered: Set<String> = ["silent", "probed-silent", "published"]
        let withdrawals = CloudReasoningPolicy.syncWithdrawals(
            previous: previous,
            published: published,
            registered: registered
        )
        XCTAssertEqual(withdrawals.retired, ["retired"])
        XCTAssertEqual(
            withdrawals.silentCatalog,
            ["silent"],
            "a still-registered model whose catalog ladder went away is withdrawn, a probe's answer is kept, and an untouched neighbour is not named"
        )
    }

    /// The silent half is re-checked against the CURRENT store, so a probe the
    /// composer's discovery recorded while the sync awaited its own cannot be
    /// withdrawn by a snapshot that predates it.
    func testASilentWithdrawalKeepsANewerProbeAnswer() {
        let defaults = makeDefaults()
        let provider = makeProvider()
        let snapshot: [String: CloudReasoningLadder] = [
            "m": CloudReasoningLadder(options: ["low"], source: .catalog),
            "retired": CloudReasoningLadder(options: ["low"], source: .probe)
        ]
        let withdrawals = CloudReasoningPolicy.syncWithdrawals(
            previous: snapshot,
            published: [:],
            registered: ["m"]
        )
        CloudReasoningPolicy.setObserved(
            [
                "m": CloudReasoningLadder(options: ["max"], source: .probe),
                "retired": CloudReasoningLadder(options: ["low"], source: .probe)
            ],
            forProviderId: provider.id,
            defaults: defaults
        )

        CloudReasoningPolicy.replaceObserved(
            [:],
            withdrawing: withdrawals,
            forProviderId: provider.id,
            defaults: defaults
        )
        let stored = CloudReasoningPolicy.observedLadders(forProviderId: provider.id, defaults: defaults)
        XCTAssertEqual(
            stored["m"]?.source,
            .probe,
            "the composer's newer answer outranks the silent set derived from the snapshot"
        )
        XCTAssertNil(stored["retired"], "a retired model is removed whatever its source")
    }

    /// Every store is keyed by provider id. A key that dropped the id would
    /// pass every single-provider case, because it would agree with itself.
    func testReasoningStoresAreKeyedByProvider() {
        let defaults = makeDefaults()
        let first = makeProvider()
        let second = CloudProvider(
            id: "other-provider",
            displayName: "Other",
            openAIBaseURL: URL(string: "https://api.example.test/v1")!
        )
        CloudReasoningPolicy.setObserved(
            ["m": CloudReasoningLadder(options: ["low"], source: .catalog)],
            forProviderId: first.id,
            defaults: defaults
        )
        CloudReasoningPolicy.setOverride(
            model: "m", options: ["high"], providerId: first.id, defaults: defaults
        )
        CloudReasoningPolicy.recordRefusal(model: "m", providerId: first.id, defaults: defaults)

        XCTAssertTrue(CloudReasoningPolicy.observedLadders(forProviderId: second.id, defaults: defaults).isEmpty)
        XCTAssertTrue(CloudReasoningPolicy.overrides(forProviderId: second.id, defaults: defaults).isEmpty)
        XCTAssertTrue(CloudReasoningPolicy.refusedModels(forProviderId: second.id, defaults: defaults).isEmpty)
        XCTAssertEqual(
            CloudReasoningPolicy.resolveChoices(modelId: "m", provider: second, defaults: defaults),
            .unknown,
            "one provider's answer is not another's"
        )

        CloudReasoningPolicy.clearProviderState(forProviderId: second.id, defaults: defaults)
        XCTAssertEqual(
            CloudReasoningPolicy.overrides(forProviderId: first.id, defaults: defaults)["m"],
            ["high"],
            "clearing one provider leaves its neighbour alone"
        )
        XCTAssertTrue(CloudReasoningPolicy.refusedModels(forProviderId: first.id, defaults: defaults).contains("m"))
    }

    /// The override editor's view of the raw store: an entry a newer build
    /// wrote is SHOWN (so an untouched Save does not read an empty field as
    /// "clear it") and reported unreadable (so Save can refuse it).
    func testTheOverrideEditorShowsAnEntryThisBuildCannotDecode() throws {
        let defaults = makeDefaults()
        let provider = makeProvider()
        let raw: [String: Any] = [
            "readable": ["low", "high"],
            "newer": ["options": ["medium", "max"]]
        ]
        defaults.set(
            try JSONSerialization.data(withJSONObject: raw, options: [.sortedKeys]),
            forKey: CloudReasoningPolicy.overrideKey(for: provider.id)
        )

        let sendView = CloudReasoningPolicy.overrides(forProviderId: provider.id, defaults: defaults)
        XCTAssertEqual(sendView["readable"], ["low", "high"])
        XCTAssertNil(sendView["newer"], "the send path cannot use a shape it cannot read")

        let editor = CloudReasoningPolicy.overrideEditor(forProviderId: provider.id, defaults: defaults)
        XCTAssertEqual(editor.texts["readable"], "low, high")
        XCTAssertTrue(editor.unreadable.contains("newer"))
        let shown = try XCTUnwrap(editor.texts["newer"])
        XCTAssertTrue(shown.contains("medium"), "the stored entry is visible, not silent")
    }

    /// A sync's whole-map write is scoped: it writes the models it answered for
    /// and withdraws the RETIRED ones, but a ladder the composer's own
    /// discovery stored while the sync awaited its probes belongs to a model
    /// the sync was never told about and must survive the replacement.
    func testASyncReplacementWithdrawsOnlyTheRetiredModels() {
        let defaults = makeDefaults()
        let provider = makeProvider()
        CloudReasoningPolicy.setObserved(
            [
                "retired": CloudReasoningLadder(options: ["low"], source: .catalog),
                "kept": CloudReasoningLadder(options: ["high"], source: .probe)
            ],
            forProviderId: provider.id,
            defaults: defaults
        )
        CloudReasoningPolicy.mergeObserved(
            ["discovered": CloudReasoningLadder(options: ["max"], source: .probe)],
            forProviderId: provider.id,
            defaults: defaults
        )
        XCTAssertTrue(
            CloudReasoningPolicy.replaceObserved(
                ["kept": CloudReasoningLadder(options: ["medium"], source: .catalog)],
                withdrawing: CloudReasoningPolicy.SyncWithdrawals(retired: ["retired"]),
                forProviderId: provider.id,
                defaults: defaults
            )
        )
        let stored = CloudReasoningPolicy.observedLadders(forProviderId: provider.id, defaults: defaults)
        XCTAssertNil(stored["retired"], "a model that left the registration loses its ladder")
        XCTAssertEqual(stored["kept"]?.options, ["medium"])
        XCTAssertEqual(
            stored["discovered"]?.source,
            .probe,
            "a model this pass was never told about is not its to drop"
        )
    }

    /// The latch is released per model as well as per endpoint: a model that
    /// was unregistered (or whose durable record was cleared) must not be
    /// served the old refusal when it comes back inside the same process.
    func testTheRefusalLatchIsReleasedPerEndpointAndPerModel() {
        let memory = CloudReasoningMemory()
        memory.declineReasoningEffort(endpoint: "https://a.test", model: "m")
        memory.declineReasoningEffort(endpoint: "https://a.test", model: "n")
        memory.declineReasoningEffort(endpoint: "https://b.test", model: "m")

        memory.allowReasoningEffort(endpoint: "https://a.test", model: "m")
        XCTAssertTrue(memory.acceptsReasoningEffort(endpoint: "https://a.test", model: "m"))
        XCTAssertFalse(memory.acceptsReasoningEffort(endpoint: "https://a.test", model: "n"))
        XCTAssertFalse(memory.acceptsReasoningEffort(endpoint: "https://b.test", model: "m"))

        memory.allowReasoningEffort(endpoint: "https://a.test")
        XCTAssertTrue(memory.acceptsReasoningEffort(endpoint: "https://a.test", model: "n"))
        XCTAssertFalse(
            memory.acceptsReasoningEffort(endpoint: "https://b.test", model: "m"),
            "one endpoint's release is not another's"
        )
    }

    /// The composer CACHES the ladder it resolved, and every store write bumps
    /// the revision. Losing the revision term would leave a stale menu on screen
    /// and nothing else would fail, so the key itself is pinned -- every term
    /// of it, because a term that is dropped still varies whenever the others
    /// do.
    func testTheComposerCacheKeyMovesWithEveryStoreChange() {
        let session = UUID()
        let otherSession = UUID()
        let stamp = Date(timeIntervalSince1970: 0)
        func key(
            sessionId: UUID? = session,
            revision: UInt64 = 1,
            providerId: String = "p",
            endpoint: String = "https://a.test",
            model: String = "m",
            installedPath: String? = nil,
            modelListStamp: Date? = stamp
        ) -> String {
            ContentView.reasoningCacheKey(
                sessionId: sessionId,
                providerId: providerId,
                providerEndpoint: endpoint,
                providerModelId: model,
                installedModelPath: installedPath,
                reasoningRevision: revision,
                modelListStamp: modelListStamp
            )
        }
        let base = key()
        XCTAssertNotEqual(base, key(revision: 2), "a store write must invalidate the composer's cache")
        XCTAssertNotEqual(base, key(endpoint: "https://b.test"), "a re-pointed provider answers differently")
        XCTAssertNotEqual(base, key(model: "n"), "a different model has a different ladder")
        XCTAssertNotEqual(base, key(sessionId: otherSession), "a different conversation has its own choice")
        XCTAssertNotEqual(base, key(providerId: "q"), "two providers can serve the same model id")
        XCTAssertNotEqual(base, key(installedPath: "/models/a"), "the installed backend reports another model's state")
        XCTAssertNotEqual(
            base,
            key(modelListStamp: Date(timeIntervalSince1970: 60)),
            "a registry rescan can withdraw a ladder without a reasoning write"
        )
    }

    /// One rule for the menu and the wire: a stored word the current ladder no
    /// longer offers is dropped by BOTH, so the control cannot show a selection
    /// the request would omit.
    func testOfferedEffortDropsAWordTheLadderNoLongerOffers() {
        let ladder = CloudReasoningLadder(options: ["low", "high"], source: .catalog)
        XCTAssertEqual(CloudReasoningPolicy.offeredEffort("high", ladder: ladder), "high")
        XCTAssertNil(CloudReasoningPolicy.offeredEffort("max", ladder: ladder))
        XCTAssertNil(CloudReasoningPolicy.offeredEffort("high", ladder: nil))
        XCTAssertNil(CloudReasoningPolicy.offeredEffort(nil, ladder: ladder))
    }

    /// One outcome, one application: the SAME helper the composer's discovery
    /// and Test & Sync both call. An acceptance clears a stale refusal without
    /// inventing a ladder, a refusal writes the store AND the process latch,
    /// and a ladder merges and clears the refusal.
    func testApplyingAProbeOutcomeIsTheSameEverywhere() {
        let defaults = makeDefaults()
        let provider = makeProvider()
        let endpoint = provider.chatCompletionsURL.absoluteString
        let memory = CloudReasoningMemory()

        // What a wrong earlier pass left behind.
        CloudReasoningPolicy.recordRefusal(model: "m", providerId: provider.id, defaults: defaults)
        memory.declineReasoningEffort(endpoint: endpoint, model: "m")

        XCTAssertTrue(
            CloudReasoningPolicy.applyProbeOutcome(
                .accepted,
                model: "m",
                providerId: provider.id,
                endpoint: endpoint,
                memory: memory,
                defaults: defaults
            )
        )
        XCTAssertFalse(CloudReasoningPolicy.refusedModels(forProviderId: provider.id, defaults: defaults).contains("m"))
        XCTAssertTrue(
            memory.acceptsReasoningEffort(endpoint: endpoint, model: "m"),
            "an accepted field cannot stay latched off"
        )
        XCTAssertNil(
            CloudReasoningPolicy.observedLadder(forModelId: "m", providerId: provider.id, defaults: defaults),
            "acceptance says the field exists, not which values it takes"
        )

        XCTAssertTrue(
            CloudReasoningPolicy.applyProbeOutcome(
                .refused,
                model: "m",
                providerId: provider.id,
                endpoint: endpoint,
                memory: memory,
                defaults: defaults
            )
        )
        XCTAssertTrue(CloudReasoningPolicy.refusedModels(forProviderId: provider.id, defaults: defaults).contains("m"))
        XCTAssertFalse(
            memory.acceptsReasoningEffort(endpoint: endpoint, model: "m"),
            "the rest of the turn stops sending the field"
        )

        // A neighbour's latch is backed by its OWN durable refusal, so the
        // ladder below must release only the model it answers for.
        memory.declineReasoningEffort(endpoint: endpoint, model: "n")

        XCTAssertTrue(
            CloudReasoningPolicy.applyProbeOutcome(
                .ladder(["low", "high"]),
                model: "m",
                providerId: provider.id,
                endpoint: endpoint,
                memory: memory,
                defaults: defaults
            )
        )
        XCTAssertFalse(
            CloudReasoningPolicy.refusedModels(forProviderId: provider.id, defaults: defaults).contains("m"),
            "a named ladder replaces the refusal it answers"
        )
        XCTAssertTrue(memory.acceptsReasoningEffort(endpoint: endpoint, model: "m"))
        XCTAssertFalse(
            memory.acceptsReasoningEffort(endpoint: endpoint, model: "n"),
            "one model's ladder is not evidence about its neighbour"
        )
        XCTAssertEqual(
            CloudReasoningPolicy.resolveChoices(modelId: "m", provider: provider, defaults: defaults),
            .ladder(CloudReasoningLadder(options: ["low", "high"], source: .probe))
        )
    }

    // MARK: - Session persistence

    /// A conversation's effort is a choice against ONE model's ladder. Model A
    /// and model B can both publish `high`, so the send path's "does this
    /// ladder still offer the word" rule keeps a word the operator never chose
    /// for B; switching the model has to drop it.
    func testChangingTheModelDropsTheConversationsCloudEffort() {
        XCTAssertEqual(
            ContentView.effortWordAfterModelChange("high", from: "a", to: "a"),
            "high",
            "re-selecting the same model keeps the choice"
        )
        XCTAssertNil(
            ContentView.effortWordAfterModelChange("high", from: "a", to: "b"),
            "a word the next model happens to offer was still chosen for the previous one"
        )
        XCTAssertNil(
            ContentView.effortWordAfterModelChange("max", from: nil, to: "b"),
            "a first assignment has no previous model to keep it for"
        )
    }

    func testASessionKeepsAnUnknownCloudEffortAndOldFilesDecodeNil() throws {
        var session = ChatSession(title: "t")
        session.cloudReasoningEffort = "a-provider-word"
        let encoded = try JSONEncoder().encode(session)
        let decoded = try JSONDecoder().decode(ChatSession.self, from: encoded)
        XCTAssertEqual(decoded.cloudReasoningEffort, "a-provider-word", "decode must not clamp")

        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        object.removeValue(forKey: "cloudReasoningEffort")
        let legacy = try JSONDecoder().decode(
            ChatSession.self,
            from: JSONSerialization.data(withJSONObject: object)
        )
        XCTAssertNil(legacy.cloudReasoningEffort)
    }

    // MARK: - Round 7 refusal parser coverage

    func testRound7ValueTrailersNeverLatchAndScopePhrasesStayFieldLevel() {
        let valueBodies = [
            "reasoning_effort is invalid. Must be 'low' or 'high'",
            "reasoning_effort is invalid. Expected: low, medium",
            "reasoning_effort is invalid. Only 'low' and 'medium' are supported",
            "reasoning_effort is invalid; got 'high'",
            "reasoning_effort is invalid [got 'high']",
            "reasoning_effort is not supported, got 'high'",
            "reasoning_effort is not supported (got 'high')",
            "reasoning_effort is unsupported, got 'high'",
            "reasoning_effort is not allowed (got 'none')",
            "this model does not support reasoning_effort, got 'high'",
            "this model does not support reasoning_effort (got 'high')",
            "reasoning_effort is not supported, got: 'high'",
            "reasoning_effort is invalid. Received 'high'",
            "reasoning_effort is not supported. Got 'high'",
            "reasoning_effort is invalid - got 'high'",
            "this model does not support reasoning_effort. Got 'high'",
            "reasoning_effort is invalid. Input was 'high'",
            "reasoning_effort is invalid. Valid options are low and medium",
            "reasoning_effort is not supported. Choose low or medium",
            "reasoning_effort is invalid. Options: low, medium",
            "reasoning_effort is invalid. Allowed: low, medium",
            "the value 'high' for reasoning_effort is not supported"
        ]
        for body in valueBodies {
            XCTAssertTrue(CloudReasoningProbe.refusalIsAboutTheValue(body), "value-level: \(body)")
            XCTAssertFalse(OpenAICloudChatService.recordsReasoningRefusal(body: body), "must never latch: \(body)")
            XCTAssertTrue(OpenAICloudChatService.shouldRetryWithoutReasoningEffort(status: 400, body: body), body)
        }
        XCTAssertEqual(
            CloudReasoningProbe.acceptedEfforts(fromRefusalBody: "reasoning_effort is invalid. Must be 'low' or 'high'"),
            ["low", "high"]
        )
        XCTAssertEqual(
            CloudReasoningProbe.acceptedEfforts(fromRefusalBody: "reasoning_effort is invalid. Expected: low, medium"),
            ["low", "medium"]
        )
        XCTAssertEqual(
            CloudReasoningProbe.acceptedEfforts(fromRefusalBody: "reasoning_effort is invalid. Only 'low' and 'medium' are supported"),
            ["low", "medium"]
        )

        let scopeFieldBodies = [
            "reasoning_effort is not supported for your model",
            "reasoning_effort is not supported for your endpoint",
            "reasoning_effort is not supported for your account",
            "reasoning_effort is not supported for streaming",
            "reasoning_effort is not supported with tools",
            "this model does not support reasoning_effort with tools",
            "reasoning_effort is not supported for your plan",
            "this model does not support reasoning_effort for your model",
            "reasoning_effort is not supported for function calling",
            "reasoning_effort is not supported for chat completions",
            "reasoning_effort is not supported for models with thinking",
            "reasoning_effort is not supported in streaming mode",
            "reasoning_effort is not supported with tool use",
            "reasoning_effort is not supported when using tools"
        ]
        for body in scopeFieldBodies {
            XCTAssertFalse(CloudReasoningProbe.refusalIsAboutTheValue(body), "field-level scope: \(body)")
            XCTAssertTrue(OpenAICloudChatService.recordsReasoningRefusal(body: body), "scope refusal must latch: \(body)")
        }
    }

    func testRound7MultiErrorPydanticEnvelopesAreScopedToReasoningEffortItems() {
        // Real field refusal on reasoning_effort + unrelated max_tokens error:
        // must stay a field refusal (never .accepted / value-level), even with
        // the probe sentinel as reasoning_effort's input.
        let mixedFieldRefusal = #"{"detail":[{"type":"greater_than_equal","loc":["body","max_tokens"],"msg":"Input should be greater than or equal to 16","input":1},{"type":"extra_forbidden","loc":["body","reasoning_effort"],"msg":"Extra inputs are not permitted","input":"__dynamoe_probe__"}]}"#
        XCTAssertTrue(CloudReasoningProbe.namesReasoningEffortField(mixedFieldRefusal))
        XCTAssertFalse(CloudReasoningProbe.refusalIsAboutTheValue(mixedFieldRefusal))
        XCTAssertTrue(OpenAICloudChatService.recordsReasoningRefusal(body: mixedFieldRefusal))
        XCTAssertNil(CloudReasoningProbe.ladder(fromRefusalBody: mixedFieldRefusal))

        // Sibling temperature literal_error + reasoning_effort extra_forbidden:
        // temperature's `literal_error` code and `input` must not leak.
        let siblingLiteral = #"{"detail":[{"type":"literal_error","loc":["body","temperature"],"msg":"Input should be '0.5' or '1'","input":"0.9"},{"type":"extra_forbidden","loc":["body","reasoning_effort"],"msg":"Extra inputs are not permitted","input":"high"}]}"#
        XCTAssertFalse(CloudReasoningProbe.refusalIsAboutTheValue(siblingLiteral))
        XCTAssertTrue(OpenAICloudChatService.recordsReasoningRefusal(body: siblingLiteral))

        // Sibling temperature input "medium" must not subtract "medium" from
        // reasoning_effort's accepted list.
        let siblingInput = #"{"detail":[{"type":"literal_error","loc":["body","temperature"],"msg":"Input should be 'low'","input":"medium"},{"type":"literal_error","loc":["body","reasoning_effort"],"msg":"Input should be 'low' or 'medium'","input":"high"}]}"#
        XCTAssertEqual(CloudReasoningProbe.acceptedEfforts(fromRefusalBody: siblingInput), ["low", "medium"])
        XCTAssertEqual(CloudReasoningProbe.ladder(fromRefusalBody: siblingInput), ["low", "medium"])
        XCTAssertTrue(CloudReasoningProbe.refusalIsAboutTheValue(siblingInput))

        // detail[] naming ONLY other fields says nothing about reasoning_effort.
        let otherOnly = #"{"detail":[{"type":"greater_than_equal","loc":["body","max_tokens"],"msg":"Input should be greater than or equal to 16","input":1}]}"#
        XCTAssertFalse(CloudReasoningProbe.namesReasoningEffortField(otherOnly))
        XCTAssertFalse(CloudReasoningProbe.refusalIsAboutTheValue(otherOnly))
        XCTAssertFalse(OpenAICloudChatService.recordsReasoningRefusal(body: otherOnly))
    }

    func testRound7ExplicitFieldRefusalsNeverYieldLaddersEvenWhenNamingValues() {
        let bodies = [
            #"{"error":{"message":"reasoning_effort is not supported for this model. Supported values are low, medium","param":"reasoning_effort","code":"unsupported_value"}}"#,
            #"{"error":{"message":"Unsupported parameter: reasoning_effort (allowed values: low, medium)","param":"reasoning_effort","code":"unsupported_parameter"}}"#,
            #"{"error":{"message":"Unrecognized request argument supplied: reasoning_effort. Valid values: low, medium","code":"invalid_request_error"}}"#
        ]
        for body in bodies {
            XCTAssertTrue(OpenAICloudChatService.recordsReasoningRefusal(body: body), body)
            XCTAssertNil(CloudReasoningProbe.ladder(fromRefusalBody: body), body)
            XCTAssertNil(CloudReasoningProbe.acceptedEfforts(fromRefusalBody: body), body)
        }
    }

    // MARK: - Round 8 refusal parser coverage

    func testRound8FieldLevelUsageAndScopeRefusalsStayFieldLevel() {
        let fieldBodies = [
            "reasoning_effort cannot be used with this model",
            "reasoning_effort must not be used with this model",
            "reasoning_effort should not be used for this model",
            "reasoning_effort cannot be enabled for this model",
            "reasoning_effort cannot be combined with tools",
            "reasoning_effort cannot be passed to this endpoint",
            "reasoning_effort is not supported with max tokens",
            "reasoning_effort cannot be used with max_completion_tokens",
            "reasoning_effort is incompatible with max_tokens; use max_completion_tokens",
            "reasoning_effort cannot be used with max_tokens",
            "reasoning_effort must not be specified with max_completion_tokens",
            "reasoning_effort cannot be enabled",
            "reasoning_effort cannot be combined with streaming",
            "reasoning_effort is not supported with max_completion_tokens",
            "reasoning_effort does not support this model",
            "reasoning_effort does not support streaming",
            "reasoning_effort does not support max_tokens",
            "reasoning_effort does not accept this model",
            "reasoning_effort is not supported for max tokens",
            "reasoning_effort is not supported for max_tokens",
            "reasoning_effort cannot be used when max_tokens is set"
        ]
        for body in fieldBodies {
            XCTAssertFalse(CloudReasoningProbe.refusalIsAboutTheValue(body), "field-level: \(body)")
            XCTAssertTrue(OpenAICloudChatService.recordsReasoningRefusal(body: body), "must latch: \(body)")
            XCTAssertNil(CloudReasoningProbe.acceptedEfforts(fromRefusalBody: body), body)
            XCTAssertNil(CloudReasoningProbe.ladder(fromRefusalBody: body), body)
        }
        // The probe's tiny reply budget floor is still value-level (never a field refusal).
        XCTAssertTrue(
            CloudReasoningProbe.refusalIsAboutTheValue("max_tokens must be at least 16 when reasoning_effort is set")
        )
        XCTAssertFalse(
            OpenAICloudChatService.recordsReasoningRefusal(body: "max_tokens must be at least 16 when reasoning_effort is set")
        )
    }

    func testRound8ValueLevelPhrasingsClassifyAndExcludeRejectedValues() {
        let valueBodies = [
            "reasoning_effort turbo is not supported",
            "reasoning_effort value is invalid: ultra",
            "reasoning_effort: ultra is not supported",
            "reasoning_effort does not accept 'high'",
            "reasoning_effort doesn't accept 'high'",
            "reasoning_effort: 'ultra' is invalid",
            "reasoning_effort ultra is not allowed",
            "reasoning_effort cannot be set to 'high'",
            "reasoning_effort must not be set to 'none'"
        ]
        for body in valueBodies {
            XCTAssertTrue(CloudReasoningProbe.refusalIsAboutTheValue(body), "value-level: \(body)")
            XCTAssertFalse(OpenAICloudChatService.recordsReasoningRefusal(body: body), "must never latch: \(body)")
        }
        // Rejected values are excluded from parsed lists even in the new shapes.
        let listCases: [(String, [String])] = [
            ("reasoning_effort does not accept 'high'. Supported values are: high, low, medium.", ["low", "medium"]),
            ("reasoning_effort doesn't accept 'high'. Supported values are: high, low, medium.", ["low", "medium"]),
            ("reasoning_effort turbo is not supported. Supported values are: low, medium, turbo.", ["low", "medium"]),
            ("reasoning_effort: ultra is not supported. Supported values are: low, medium.", ["low", "medium"]),
            ("reasoning_effort value is invalid: turbo. Supported values are: low, medium, turbo.", ["low", "medium"])
        ]
        for (body, expected) in listCases {
            XCTAssertEqual(CloudReasoningProbe.acceptedEfforts(fromRefusalBody: body), expected, body)
        }
    }

    // MARK: - Round 6 refusal and sampling parser coverage

    func testNonCanonicalValueRefusalsAreValueLevelAndFieldScopeStaysFieldLevel() {
        let valueBodies = [
            "reasoning_effort does not support 'off'",
            "this model does not support reasoning_effort 'off'",
            "reasoning_effort is not supported for off",
            "reasoning_effort is invalid for off",
            "this model does not support reasoning_effort 'adaptive'",
            "reasoning_effort is not supported for adaptive",
            "reasoning_effort is invalid for adaptive",
            "reasoning_effort does not support 'turbo'",
            "this model does not support reasoning_effort 'turbo'",
            "reasoning_effort is not supported for turbo",
            "reasoning_effort is invalid for turbo",
            #"{"error":{"message":"reasoning_effort is not supported for off","param":"reasoning_effort","code":"invalid_value"}}"#,
            "reasoning_effort does not support off",
            "this model does not support reasoning_effort adaptive",
            "this model does not support reasoning_effort turbo",
            "this model does not support reasoning_effort for off",
            "this model does not support reasoning_effort for 'turbo'"
        ]
        for body in valueBodies {
            XCTAssertTrue(CloudReasoningProbe.refusalIsAboutTheValue(body), "should be value-level: \(body)")
            XCTAssertFalse(OpenAICloudChatService.recordsReasoningRefusal(body: body), "must never latch: \(body)")
        }

        let fieldBodies = [
            "reasoning_effort is not supported for this model",
            "reasoning_effort is not supported for this endpoint",
            "reasoning_effort is not supported for all models",
            "reasoning_effort is invalid for this endpoint",
            "reasoning_effort is invalid for this model",
            "reasoning_effort is not supported for deepseek-v4",
            "reasoning_effort is invalid for deepseek-v4",
            "this model does not support reasoning_effort",
            "this model does not support reasoning_effort for this endpoint",
            "this model does not support reasoning_effort for this model",
            "reasoning_effort should be disabled for this model",
            "reasoning_effort must be disabled",
            "reasoning_effort must be off"
        ]
        for body in fieldBodies {
            XCTAssertFalse(CloudReasoningProbe.refusalIsAboutTheValue(body), "should be field-level: \(body)")
            XCTAssertTrue(OpenAICloudChatService.recordsReasoningRefusal(body: body), body)
        }
        // Thinking context keeps `should be disabled` value-level (thinking, not the field).
        XCTAssertTrue(
            CloudReasoningProbe.refusalIsAboutTheValue("thinking should be disabled; reasoning_effort cannot be disabled")
        )
    }

    func testListTrailersNeverFoldRejectedValuesIntoLadderOrAcceptedEfforts() {
        let bodies = [
            "reasoning_effort must be low or medium, not high",
            "reasoning_effort must be one of low, medium, got high",
            "reasoning_effort must be one of ['low', 'medium'], got 'high'",
            "reasoning_effort must be 'low' or 'medium' rather than 'high'",
            "reasoning_effort must be 'low' or 'medium' instead of 'high'",
            "reasoning_effort expected low or medium, received high",
            "reasoning_effort must be one of ['low', 'medium'], got 'turbo'",
            "reasoning_effort must be one of ['low', 'medium'] (got 'high')",
            "reasoning_effort must be one of ['low', 'medium'], which is not high"
        ]
        for body in bodies {
            XCTAssertEqual(
                CloudReasoningProbe.ladder(fromRefusalBody: body),
                ["low", "medium"],
                "ladder must exclude trailer rejected value: \(body)"
            )
            XCTAssertEqual(
                CloudReasoningProbe.acceptedEfforts(fromRefusalBody: body),
                ["low", "medium"],
                "acceptedEfforts must exclude trailer rejected value: \(body)"
            )
        }
    }

    func testRound7SamplingSlicesAndRetryValuesStayScopedAndHonourFixedValues() {
        // Space/hyphen spellings of other sampling fields never set temperature.
        for body in [
            "Invalid value for temperature. top-p must be 0.95.",
            "Invalid value for temperature. top p must be 0.95.",
            "Invalid value for temperature. max tokens must be 4096.",
            "Invalid value for temperature. max completion tokens must be 8192.",
            "Invalid value for temperature. presence penalty must be 0.",
            "Invalid value for temperature. frequency-penalty must be 1.",
            "Invalid value for temperature. reasoning-effort must be 1.",
            "Invalid value for temperature. top_p must be 1."
        ] {
            XCTAssertNil(
                OpenAICloudChatService.temperatureRetryValue(for: body, sentValue: 0.6),
                "other field's value must never become temperature: \(body)"
            )
        }

        // Echoed rejected value in sentence 1 does not block the fixed value in sentence 2.
        for body in [
            "Invalid value for temperature: 0.6. Only 1 is allowed.",
            "Invalid temperature: 0.6. Must be 1.",
            "Invalid value for temperature: 0.6. Expected: 1.",
            "Unsupported value: '0.6' for temperature. Only 1 is allowed.",
            "temperature: 0.6 is invalid. Expected 1."
        ] {
            XCTAssertEqual(OpenAICloudChatService.temperatureRetryValue(for: body, sentValue: 0.6), 1, body)
            XCTAssertTrue(
                OpenAICloudChatService.shouldRetryWithAdjustedTemperature(status: 400, body: body, sentTemperature: 0.6),
                body
            )
        }

        // param-only envelopes ending in a sentence period.
        let paramOnly: [(String, String, Double, Double)] = [
            ("temperature", "Must be 1.", 0.6, 1),
            ("temperature", "Expected: 1.", 0.6, 1),
            ("top_p", "Must be 0.95.", 0.9, 0.95),
            ("top_p", "Expected: 0.95.", 0.9, 0.95)
        ]
        for (field, msg, sent, expected) in paramOnly {
            let body = #"{"error":{"message":"\#(msg)","param":"\#(field)","code":"invalid_value"}}"#
            XCTAssertEqual(
                OpenAICloudChatService.samplingRetryValue(for: body, field: field, excluding: sent),
                expected,
                body
            )
            XCTAssertTrue(
                OpenAICloudChatService.shouldRetryWithAdjustedSampling(status: 400, body: body, field: field, sentValue: sent),
                body
            )
        }

        // Gate markers and extractor patterns agree (`can only be`, `must only be`, `required to be`).
        for body in ["temperature can only be 1", "temperature must only be 1", "temperature is required to be 1"] {
            XCTAssertEqual(OpenAICloudChatService.temperatureRetryValue(for: body, sentValue: 0.6), 1, body)
            XCTAssertTrue(
                OpenAICloudChatService.shouldRetryWithAdjustedTemperature(status: 400, body: body, sentTemperature: 0.6),
                body
            )
        }

        // Echoed rejected values in `field: value is not supported` / `Invalid field: value` shapes
        // never resend the rejected number.
        XCTAssertNil(OpenAICloudChatService.samplingRetryValue(
            for: #"{"error":{"message":"Invalid top_p: 0.9 is not supported","param":"top_p","code":"unsupported_value"}}"#,
            field: "top_p",
            excluding: 0.9
        ))
        XCTAssertNil(OpenAICloudChatService.samplingRetryValue(
            for: #"{"error":{"message":"presence_penalty: 0.5 is not supported","param":"presence_penalty","code":"unsupported_value"}}"#,
            field: "presence_penalty",
            excluding: 0.5
        ))
        XCTAssertNil(OpenAICloudChatService.temperatureRetryValue(
            for: #"{"error":{"message":"Invalid value for temperature: 0.6.","param":"temperature","code":"invalid_value"}}"#,
            sentValue: 0.6
        ))
        XCTAssertNil(
            OpenAICloudChatService.temperatureRetryValue(for: "Invalid value for temperature. topP must be 0.95.", sentValue: 0.6),
            "camelCase topP must terminate temperature's slice"
        )
        XCTAssertEqual(OpenAICloudChatService.temperatureRetryValue(for: "temperature must be exactly 1", sentValue: 0.6), 1)
    }

    func testSamplingSecondSentenceExpectedAndRangeBoundsParseCorrectly() {
        let fixedCases: [(String, Double)] = [
            ("Invalid value for temperature. Only 1 is allowed.", 1),
            ("Invalid temperature value. Must be 1.", 1),
            ("Invalid value for temperature. Expected: 1.", 1),
            ("temperature: expected 1, got 0.6", 1),
            ("Expected temperature to be 1, got 0.6", 1),
            ("temperature: expected 1, received 0.6", 1),
            ("temperature must be 1, got 0.6", 1),
            (#"{"error":{"message":"Invalid value for temperature. Only 1 is allowed.","param":"temperature","code":"invalid_value"}}"#, 1),
            (#"{"error":{"message":"Invalid temperature value. Must be 1.","param":"temperature","code":"invalid_value"}}"#, 1),
            (#"{"error":{"message":"Invalid value for temperature. Expected: 1.","param":"temperature","code":"invalid_value"}}"#, 1),
            (#"{"error":{"message":"temperature: expected 1, got 0.6","param":"temperature","code":"invalid_value"}}"#, 1),
            (#"{"error":{"message":"Expected temperature to be 1, got 0.6","param":"temperature","code":"invalid_value"}}"#, 1)
        ]
        for (body, expected) in fixedCases {
            XCTAssertEqual(
                OpenAICloudChatService.temperatureRetryValue(for: body, sentValue: 0.6),
                expected,
                body
            )
            XCTAssertTrue(
                OpenAICloudChatService.shouldRetryWithAdjustedTemperature(status: 400, body: body, sentTemperature: 0.6),
                body
            )
        }

        XCTAssertEqual(
            OpenAICloudChatService.samplingRetryValue(for: "top_p: expected 0.95, got 0.9", field: "top_p", excluding: 0.9),
            0.95
        )
        XCTAssertEqual(
            OpenAICloudChatService.samplingRetryValue(for: "Invalid top_p value. Expected: 0.95.", field: "top_p", excluding: 0.9),
            0.95
        )

        let boundBodies = [
            "temperature cannot exceed 1",
            "temperature should not exceed 1",
            "temperature must not exceed 1",
            "temperature cannot be greater than 1",
            "temperature must be 0 to 2",
            "temperature must be 0..2",
            "temperature must be 0-2",
            "temperature must be 0 < temperature < 2",
            "temperature must be between 0 and 2",
            "temperature must be in range [0, 2]",
            "temperature must be at most 1",
            "temperature must be at least 0.5",
            "temperature must be 0.5 to 1.5"
        ]
        for body in boundBodies {
            XCTAssertNil(
                OpenAICloudChatService.temperatureRetryValue(for: body, sentValue: 0.6),
                "range/bound must not yield a fixed value: \(body)"
            )
            XCTAssertTrue(
                OpenAICloudChatService.shouldRetryWithAdjustedTemperature(status: 400, body: body, sentTemperature: 0.6),
                "bound still earns one omit-retry: \(body)"
            )
        }
        // Adjacent sentence naming another sampling field is never folded into temperature.
        XCTAssertNil(
            OpenAICloudChatService.temperatureRetryValue(
                for: "Invalid value for temperature. top_p must be 1.",
                sentValue: 0.6
            )
        )
    }
}

// MARK: - Probe and retry, over a scripted transport

/// The two seams that only a real request can exercise: what a probe's HTTP
/// outcome means, and whether the retry's latch and durable record agree with
/// the body it actually sent.
final class CloudReasoningTransportTests: XCTestCase {

    private func endpoint(host: String) -> String {
        "https://\(host)/openai/v1/chat/completions"
    }

    private func makeService(
        host: String,
        reasoningMemory: CloudReasoningMemory,
        providerId: String? = nil
    ) -> OpenAICloudChatService {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [CloudStubURLProtocol.self]
        let base = "https://\(host)/openai/v1"
        return OpenAICloudChatService(
            chatURL: URL(string: "\(base)/chat/completions")!,
            modelsURL: URL(string: "\(base)/models")!,
            apiKey: "sk-test",
            requestTimeout: 5,
            session: URLSession(configuration: configuration),
            // Off, so the affinity/cache-key retries cannot consume a scripted
            // reply this suite is counting.
            cacheHints: .none,
            cacheHintMemory: CloudCacheHintMemory(),
            reasoningMemory: reasoningMemory,
            providerId: providerId
        )
    }

    private func collect(
        _ service: OpenAICloudChatService,
        model: String = "m",
        reasoningEffort: String? = nil,
        reasoningEffortFromOverride: Bool = false
    ) async -> [CloudTurnEvent] {
        var events: [CloudTurnEvent] = []
        for await event in service.streamTurn(
            model: model,
            messages: [CloudChatMessage(role: "user", content: "hi")],
            params: CloudChatGenerationParams(
                reasoningEffort: reasoningEffort,
                reasoningEffortFromOverride: reasoningEffortFromOverride
            ),
            tools: nil,
            receipt: nil
        ) {
            events.append(event)
        }
        return events
    }

    private func collectSamplingTurn(
        _ service: OpenAICloudChatService,
        temperature: Double? = nil,
        topP: Double? = nil,
        presencePenalty: Double? = nil
    ) async -> [CloudTurnEvent] {
        var events: [CloudTurnEvent] = []
        for await event in service.streamTurn(
            model: "m",
            messages: [CloudChatMessage(role: "user", content: "hi")],
            params: CloudChatGenerationParams(
                temperature: temperature,
                topP: topP,
                presencePenalty: presencePenalty
            ),
            tools: nil,
            receipt: nil
        ) {
            events.append(event)
        }
        return events
    }

    private func sentBody(_ index: Int) throws -> [String: Any] {
        let data = try XCTUnwrap(
            index < CloudStubURLProtocol.requestBodies.count
                ? CloudStubURLProtocol.requestBodies[index]
                : nil
        )
        return try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    /// One body field of the `index`-th request the stub saw, nil when absent.
    private func sentField(_ name: String, _ index: Int) -> Any? {
        (try? sentBody(index))?[name]
    }

    private func bodyField(_ name: String, in request: URLRequest) -> Any? {
        guard let data = request.httpBody,
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }
        return object[name]
    }

    override func setUp() {
        super.setUp()
        CloudStubURLProtocol.status = 200
        CloudStubURLProtocol.body = Data()
        CloudStubURLProtocol.responses = []
        CloudStubURLProtocol.requestBodies = []
        CloudStubURLProtocol.affinityHeaders = []
        CloudStubURLProtocol.sessionIdHeaders = []
        CloudStubURLProtocol.onRequest = nil
    }

    override func tearDown() {
        CloudStubURLProtocol.responses = []
        CloudStubURLProtocol.requestBodies = []
        CloudStubURLProtocol.onRequest = nil
        super.tearDown()
    }

    // MARK: Probe outcomes

    func testAProbeLearnsALadderFromALadderRefusal() async {
        CloudStubURLProtocol.responses = [
            (400, Data(#"""
            {"error":"Invalid value for reasoning_effort: '__dynamoe_probe__'. Supported values are low, medium, high."}
            """#.utf8))
        ]
        let outcome = await makeService(
            host: "probe-ladder.test",
            reasoningMemory: CloudReasoningMemory()
        ).probeReasoningLadder(model: "m")
        XCTAssertEqual(outcome, .ladder(["low", "medium", "high"]))
        XCTAssertEqual(
            sentField("reasoning_effort", 0) as? String,
            CloudReasoningProbe.sentinel,
            "the probe sends a value no provider accepts"
        )
    }

    /// The finding this case exists for: a refusal that names the FIELD but no
    /// ladder used to report `.noLadder`, so nothing was recorded, every pass
    /// re-asked, and the composer called a definite "no" undiscovered.
    func testAProbeIsARefusalWhenTheBodyNamesTheFieldWithoutALadder() async {
        CloudStubURLProtocol.responses = [
            (400, Data(#"{"error":"reasoning_effort is not supported for this model"}"#.utf8))
        ]
        let outcome = await makeService(
            host: "probe-refused.test",
            reasoningMemory: CloudReasoningMemory()
        ).probeReasoningLadder(model: "m")
        XCTAssertEqual(outcome, .refused)
    }

    func testAProbeReportsAcceptanceAndSilenceApart() async {
        CloudStubURLProtocol.responses = [(200, Data("data: [DONE]\n\n".utf8))]
        let service = makeService(
            host: "probe-silent.test",
            reasoningMemory: CloudReasoningMemory()
        )
        let accepted = await service.probeReasoningLadder(model: "m")
        XCTAssertEqual(
            accepted,
            .accepted,
            "the sentinel was served: the field exists but the ladder is unknown"
        )

        CloudStubURLProtocol.responses = [(400, Data(#"{"error":"invalid model"}"#.utf8))]
        let unrelated = await service.probeReasoningLadder(model: "m")
        XCTAssertEqual(unrelated, .noLadder, "a body that never names the field says nothing about it")
    }

    /// A value-level refusal proves the FIELD exists. Recording it as a
    /// model-wide "no reasoning control" hid a working menu for good, and
    /// answering `.noLadder` left an earlier refusal in place for a model the
    /// endpoint had just taken.
    func testAProbeTreatsAValueLevelRefusalAsAcceptance() async {
        CloudStubURLProtocol.responses = [
            (400, Data(#"{"error":"Invalid reasoning_effort: '__dynamoe_probe__'"}"#.utf8))
        ]
        let outcome = await makeService(
            host: "probe-value-level.test",
            reasoningMemory: CloudReasoningMemory()
        ).probeReasoningLadder(model: "m")
        XCTAssertEqual(outcome, .accepted)

        // The reviewer's own shape: a provider that takes the field objecting
        // to the sentinel without echoing it.
        CloudStubURLProtocol.responses = [
            (400, Data(#"{"error":"Invalid reasoning_effort"}"#.utf8))
        ]
        let bare = await makeService(
            host: "probe-value-bare.test",
            reasoningMemory: CloudReasoningMemory()
        ).probeReasoningLadder(model: "m")
        XCTAssertEqual(bare, .accepted)

        // The probe's one-token reply budget can be what a strict endpoint
        // objects to. That body names the field but is about max_tokens.
        CloudStubURLProtocol.responses = [
            (400, Data(#"{"error":"max_tokens must be at least 16 when reasoning_effort is set"}"#.utf8))
        ]
        let budget = await makeService(
            host: "probe-budget.test",
            reasoningMemory: CloudReasoningMemory()
        ).probeReasoningLadder(model: "m")
        XCTAssertEqual(budget, .accepted)
    }

    /// The probe parses the BODY, not the 240-character display summary. A
    /// verbose gateway error put its ladder past that cap, the summary cut it
    /// away, and the model was recorded as refusing a field it had just named.
    func testAProbeReadsALadderPastTheDisplaySummaryLimit() async {
        let padding = String(repeating: "gateway detail ", count: 40)
        let body = #"{"error":"\#(padding)reasoning_effort must be low or high"}"#
        XCTAssertFalse(
            CloudChatClient.redactedErrorSummary(body, apiKey: "sk-test").contains("reasoning_effort"),
            "the display summary is what used to be parsed, and it truncates the ladder away"
        )
        CloudStubURLProtocol.responses = [(400, Data(body.utf8))]
        let outcome = await makeService(
            host: "probe-long-body.test",
            reasoningMemory: CloudReasoningMemory()
        ).probeReasoningLadder(model: "m")
        XCTAssertEqual(outcome, .ladder(["low", "high"]))
    }

    func testAProbeStopsAfterACredentialOrServerRefusal() async {
        for status in [401, 402, 403, 429, 503] {
            CloudStubURLProtocol.responses = [(status, Data("{}".utf8))]
            let outcome = await makeService(
                host: "probe-stop-\(status).test",
                reasoningMemory: CloudReasoningMemory()
            ).probeReasoningLadder(model: "m")
            XCTAssertEqual(outcome, .stopProbing, "\(status)")
        }
    }

    // MARK: The retry's latch and its durable record

    func testARejectedReasoningEffortIsRetriedWithoutItAndLatched() async throws {
        let ok = Data(#"data: {"choices":[{"delta":{"content":"ok"}}]}"#.utf8)
            + Data("\n\ndata: [DONE]\n\n".utf8)
        CloudStubURLProtocol.responses = [
            (400, Data(#"{"error":"reasoning_effort is not supported by this model"}"#.utf8)),
            (200, ok)
        ]
        // A fresh endpoint and provider id keep the process-wide latch and the
        // durable record out of every other case, including a rerun of this one.
        let host = "reasoning-retry-\(UUID().uuidString).test"
        let providerId = "reasoning-retry-\(UUID().uuidString)"
        let memory = CloudReasoningMemory()
        let service = makeService(host: host, reasoningMemory: memory, providerId: providerId)
        defer {
            memory.reset()
            CloudReasoningPolicy.clearRefusals(forProviderId: providerId)
        }

        let events = await collect(service, reasoningEffort: "high")
        guard case .finished? = events.last else {
            return XCTFail("the retry should succeed without the field, got \(String(describing: events.last))")
        }
        XCTAssertEqual(CloudStubURLProtocol.requestBodies.count, 2, "one refusal, one retry")
        XCTAssertEqual(sentField("reasoning_effort", 0) as? String, "high")
        XCTAssertNil(sentField("reasoning_effort", 1), "the retry omits the refused field")
        XCTAssertFalse(
            memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"),
            "the accepted retry latches the field off for the rest of the process"
        )
        XCTAssertTrue(
            CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"),
            "and records it for the next launch, which is what the Settings row reports"
        )
    }

    /// The discipline the latch depends on: a 400 that names the field but whose
    /// retry ALSO fails proves nothing about this endpoint's schema, so neither
    /// the latch nor the durable record may be written.
    func testAFailedRetryLeavesNoLatchAndNoRecord() async {
        CloudStubURLProtocol.responses = [
            (400, Data(#"{"error":"reasoning_effort is not supported"}"#.utf8)),
            (500, Data(#"{"error":"boom"}"#.utf8))
        ]
        let host = "reasoning-retry-fail-\(UUID().uuidString).test"
        let providerId = "reasoning-retry-fail-\(UUID().uuidString)"
        let memory = CloudReasoningMemory()
        let service = makeService(host: host, reasoningMemory: memory, providerId: providerId)
        defer {
            memory.reset()
            CloudReasoningPolicy.clearRefusals(forProviderId: providerId)
        }

        let events = await collect(service, reasoningEffort: "high")
        guard case .failed? = events.last else {
            return XCTFail("the second attempt's failure must reach the caller")
        }
        XCTAssertEqual(
            CloudStubURLProtocol.requestBodies.count,
            2,
            "the retry must actually happen for its failure to prove anything"
        )
        XCTAssertTrue(
            memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"),
            "a retry that did not succeed is not evidence about the field"
        )
        XCTAssertFalse(CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"))
    }

    /// The same discipline for a VALUE-level rejection: the turn is still
    /// retried without the field (the one recovery that can turn it into an
    /// answer), but one rejected value is not a model-wide schema fact, so
    /// neither the latch nor the durable record may be written.
    func testAValueLevelRejectionIsRetriedButNeverLatched() async {
        let ok = Data(#"data: {"choices":[{"delta":{"content":"ok"}}]}"#.utf8)
            + Data("\n\ndata: [DONE]\n\n".utf8)
        CloudStubURLProtocol.responses = [
            (400, Data(#"{"error":"invalid value for reasoning_effort: high"}"#.utf8)),
            (200, ok)
        ]
        let host = "reasoning-value-\(UUID().uuidString).test"
        let providerId = "reasoning-value-\(UUID().uuidString)"
        let memory = CloudReasoningMemory()
        let service = makeService(host: host, reasoningMemory: memory, providerId: providerId)
        defer {
            memory.reset()
            CloudReasoningPolicy.clearRefusals(forProviderId: providerId)
        }

        let events = await collect(service, reasoningEffort: "high")
        guard case .finished? = events.last else {
            return XCTFail("the retry should succeed without the field, got \(String(describing: events.last))")
        }
        XCTAssertEqual(CloudStubURLProtocol.requestBodies.count, 2, "one refusal, one retry")
        XCTAssertNil(sentField("reasoning_effort", 1), "the retry omits the rejected field")
        XCTAssertTrue(
            memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"),
            "a rejected value must not switch the field off for the rest of the process"
        )
        XCTAssertFalse(
            CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"),
            "and nothing durable is written for the next launch"
        )
    }

    /// The UI/wire disagreement this case pins: the menu kept showing the
    /// operator's override while the latched field quietly stopped being sent.
    func testAnOperatorOverrideIsTestedEvenAfterTheLatchClosed() throws {
        let host = "reasoning-override-\(UUID().uuidString).test"
        let memory = CloudReasoningMemory()
        let service = makeService(host: host, reasoningMemory: memory)
        let messages = [CloudChatMessage(role: "user", content: "hi")]
        memory.declineReasoningEffort(endpoint: endpoint(host: host), model: "m")

        let latched = try service.makeRequest(
            model: "m",
            messages: messages,
            params: CloudChatGenerationParams(reasoningEffort: "high")
        )
        XCTAssertNil(
            bodyField("reasoning_effort", in: latched),
            "a discovered value still honours the latch"
        )

        let overridden = try service.makeRequest(
            model: "m",
            messages: messages,
            params: CloudChatGenerationParams(
                reasoningEffort: "high",
                reasoningEffortFromOverride: true
            )
        )
        XCTAssertEqual(
            bodyField("reasoning_effort", in: overridden) as? String,
            "high",
            "an operator's claim about the model is actually put on the wire"
        )
    }

    /// The rule on the path the app actually sends. `makeRequest` and
    /// `streamTurn` used to hold separate copies of the override/latch
    /// expression, and only the former had a case, so a latch that closed
    /// could drop an operator's override from the real turn while the menu
    /// still showed it.
    func testTheStreamingSendTestsAnOperatorOverrideEvenAfterTheLatchClosed() async {
        let ok = Data(#"data: {"choices":[{"delta":{"content":"ok"}}]}"#.utf8)
            + Data("\n\ndata: [DONE]\n\n".utf8)
        CloudStubURLProtocol.responses = [(200, ok)]
        let host = "reasoning-stream-override-\(UUID().uuidString).test"
        let memory = CloudReasoningMemory()
        let service = makeService(host: host, reasoningMemory: memory)
        memory.declineReasoningEffort(endpoint: endpoint(host: host), model: "m")

        let events = await collect(
            service,
            reasoningEffort: "high",
            reasoningEffortFromOverride: true
        )
        guard case .finished? = events.last else {
            return XCTFail("the turn should finish, got \(String(describing: events.last))")
        }
        XCTAssertEqual(CloudStubURLProtocol.requestBodies.count, 1)
        XCTAssertEqual(
            sentField("reasoning_effort", 0) as? String,
            "high",
            "the real send path puts an operator's claim on the wire"
        )
    }

    /// A 422 is the other status a strict validator uses for a schema refusal;
    /// the probe has to read its ladder exactly like a 400, or a provider that
    /// answers 422 was never learned at all.
    func testAProbeReadsALadderFromA422Refusal() async {
        CloudStubURLProtocol.responses = [
            (422, Data(#"{"error":"reasoning_effort must be one of low, medium, high"}"#.utf8))
        ]
        let outcome = await makeService(
            host: "probe-422.test",
            reasoningMemory: CloudReasoningMemory()
        ).probeReasoningLadder(model: "m")
        XCTAssertEqual(outcome, .ladder(["low", "medium", "high"]))
    }

    func testUnsupportedValueWithoutLadderRetriesWithoutFieldButNeverLatches() async {
        let ok = Data(#"data: {"choices":[{"delta":{"content":"ok"}}]}"#.utf8)
            + Data("\n\ndata: [DONE]\n\n".utf8)
        CloudStubURLProtocol.responses = [
            (400, Data(#"{"error":{"message":"Unsupported value: 'reasoning_effort' does not support 'none' with this model","param":"reasoning_effort","code":"unsupported_value"}}"#.utf8)),
            (200, ok)
        ]
        let host = "reasoning-none-value-\(UUID().uuidString).test"
        let providerId = "reasoning-none-value-\(UUID().uuidString)"
        let memory = CloudReasoningMemory()
        let service = makeService(host: host, reasoningMemory: memory, providerId: providerId)
        defer {
            memory.reset()
            CloudReasoningPolicy.clearRefusals(forProviderId: providerId)
        }

        let events = await collect(service, reasoningEffort: "none")
        guard case .finished? = events.last else {
            return XCTFail("expected retry without field to finish, got \(String(describing: events.last))")
        }
        XCTAssertEqual(CloudStubURLProtocol.requestBodies.count, 2)
        XCTAssertEqual(sentField("reasoning_effort", 0) as? String, "none")
        XCTAssertNil(sentField("reasoning_effort", 1), "no ladder named, so retry omits the field")
        XCTAssertTrue(
            memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"),
            "a value refusal must never latch reasoning_effort off"
        )
        XCTAssertFalse(
            CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"),
            "a value refusal must never write a durable refusal"
        )
    }

    func testTemperatureRetryValueDistinguishesOneFromOtherNumbers() {
        XCTAssertEqual(
            OpenAICloudChatService.temperatureRetryValue(for: "temperature is fixed at 1"),
            1
        )
        XCTAssertEqual(
            OpenAICloudChatService.temperatureRetryValue(for: "temperature must be 1.0"),
            1
        )
        XCTAssertNil(
            OpenAICloudChatService.temperatureRetryValue(for: "temperature must be 10 or less")
        )
        XCTAssertNil(
            OpenAICloudChatService.temperatureRetryValue(for: "temperature must be between 0 and 2")
        )
        XCTAssertNil(
            OpenAICloudChatService.temperatureRetryValue(for: "temperature must be 1.5 or less"),
            "a bound is not a fixed requirement"
        )
        XCTAssertEqual(
            OpenAICloudChatService.temperatureRetryValue(for: "temperature is fixed at 1.5"),
            1.5,
            "a named fixed temperature other than 1 is honoured"
        )
        XCTAssertEqual(
            OpenAICloudChatService.temperatureRetryValue(for: "temperature must be 0.7 for this model"),
            0.7
        )
        XCTAssertNil(
            OpenAICloudChatService.temperatureRetryValue(
                for: "temperature must be 0.7 for this model",
                sentValue: 0.7
            ),
            "never retry with the value that was just rejected"
        )
        XCTAssertNil(
            OpenAICloudChatService.temperatureRetryValue(
                for: "temperature must be 1 for this model",
                sentValue: 1
            ),
            "a fixed value equal to the sent one omits the field instead"
        )
        XCTAssertNil(
            OpenAICloudChatService.temperatureRetryValue(for: "temperature must be 1.2 or higher")
        )
        XCTAssertNil(
            OpenAICloudChatService.temperatureRetryValue(for: "invalid value for temperature: top_p must be 1"),
            "a fixed value for top_p is not a fixed value for temperature"
        )
        XCTAssertEqual(
            OpenAICloudChatService.samplingRetryValue(for: "invalid top_p: only 0.95 is allowed", field: "top_p"),
            0.95
        )
        XCTAssertNil(
            OpenAICloudChatService.samplingRetryValue(
                for: "invalid top_p: only 0.95 is allowed",
                field: "top_p",
                excluding: 0.95
            ),
            "a fixed value equal to the sent one omits the field instead"
        )
    }

    func testSamplingBoundsAreNeverReadAsFixedValuesAndShouldPhrasingsAreHonoured() {
        let boundBodies = [
            #"{"error":{"message":"temperature must be less than or equal to 2","param":"temperature","code":"invalid_value"}}"#,
            #"{"error":{"message":"temperature must be greater than or equal to 0.5","param":"temperature","code":"invalid_value"}}"#,
            #"{"detail":[{"type":"less_than_equal","loc":["body","temperature"],"msg":"Input should be less than or equal to 2","input":"0.6"}]}"#,
            #"{"error":{"message":"temperature must be between 0 and 2","param":"temperature","code":"invalid_value"}}"#,
            #"{"error":{"message":"temperature must be 1.5 or less","param":"temperature","code":"invalid_value"}}"#,
            #"{"error":{"message":"temperature should be 1 or less","param":"temperature","code":"invalid_value"}}"#,
            #"{"error":{"message":"temperature must not be 1","param":"temperature","code":"invalid_value"}}"#
        ]
        for body in boundBodies {
            XCTAssertNil(
                OpenAICloudChatService.temperatureRetryValue(for: body, sentValue: 0.6),
                "bound must not yield a fixed temperature: \(body)"
            )
            XCTAssertTrue(
                OpenAICloudChatService.shouldRetryWithAdjustedTemperature(status: 400, body: body, sentTemperature: 0.6),
                "bound still retries once with temperature omitted: \(body)"
            )
        }
        let topPBound = #"{"error":{"message":"top_p must be less than or equal to 1","param":"top_p","code":"invalid_value"}}"#
        XCTAssertNil(OpenAICloudChatService.samplingRetryValue(for: topPBound, field: "top_p", excluding: 0.9))
        XCTAssertTrue(
            OpenAICloudChatService.shouldRetryWithAdjustedSampling(
                status: 400,
                body: topPBound,
                field: "top_p",
                sentValue: 0.9
            )
        )

        XCTAssertEqual(OpenAICloudChatService.temperatureRetryValue(for: "temperature should be 1", sentValue: 0.6), 1)
        XCTAssertEqual(
            OpenAICloudChatService.samplingRetryValue(for: "top_p should equal 0.95", field: "top_p", excluding: 0.9),
            0.95
        )
        XCTAssertEqual(
            OpenAICloudChatService.samplingRetryValue(for: "presence_penalty should be 0", field: "presence_penalty", excluding: 0.5),
            0
        )
        XCTAssertTrue(
            OpenAICloudChatService.shouldRetryWithAdjustedSampling(
                status: 400,
                body: "temperature should be 1",
                field: "temperature",
                sentValue: 0.6
            )
        )

        // Non-blocking shapes from the review.
        XCTAssertEqual(
            OpenAICloudChatService.samplingRetryValue(for: "presence_penalty must be -1", field: "presence_penalty", excluding: 0.5),
            -1
        )
        XCTAssertEqual(
            OpenAICloudChatService.samplingRetryValue(for: "Only -1 is allowed for presence_penalty", field: "presence_penalty", excluding: 0.5),
            -1
        )
        XCTAssertEqual(OpenAICloudChatService.temperatureRetryValue(for: "temperature must be set to 1", sentValue: 0.6), 1)
        XCTAssertEqual(OpenAICloudChatService.temperatureRetryValue(for: "only temperature 0 is supported", sentValue: 0.6), 0)
        XCTAssertTrue(
            OpenAICloudChatService.shouldRetryWithAdjustedTemperature(
                status: 400,
                body: "temperature is invalid",
                sentTemperature: 0.6
            )
        )
        XCTAssertNil(OpenAICloudChatService.temperatureRetryValue(for: "temperature is invalid", sentValue: 0.6))
        // Rejected-value echoes never become the retry value, even when sentValue is nil.
        XCTAssertNil(OpenAICloudChatService.temperatureRetryValue(
            for: #"{"error":{"message":"Invalid value: 0.6 for temperature","param":"temperature"}}"#,
            sentValue: nil
        ))
        XCTAssertNil(OpenAICloudChatService.temperatureRetryValue(
            for: #"{"error":{"message":"temperature: 0.6 is not supported","param":"temperature"}}"#,
            sentValue: nil
        ))
        // A `field:`/`value:` trailer after the field never supplies a fixed value.
        XCTAssertNil(OpenAICloudChatService.temperatureRetryValue(
            for: #"{"detail":[{"type":"less_than_equal","loc":["body","temperature"],"msg":"Input should be less than or equal to 2","input":"0.6"}]}"#,
            sentValue: nil
        ))

        // Verbatim SubQ refusal persisted in the request log.
        let realSubQ = #"{"error":{"message":"Unsupported value: 'temperature' must be 1.","type":"invalid_request_error","code":"unsupported_value","param":"temperature"}}"#
        XCTAssertEqual(OpenAICloudChatService.temperatureRetryValue(for: realSubQ, sentValue: 0.6), 1)
        XCTAssertTrue(
            OpenAICloudChatService.shouldRetryWithAdjustedTemperature(status: 400, body: realSubQ, sentTemperature: 0.6)
        )
    }

    private func runRefusalScenario(
        sentEffort: String,
        refusalStatus: Int = 400,
        refusalBody: String,
        expectedRetryEffort: String?,
        file: StaticString = #filePath,
        line: UInt = #line
    ) async {
        let ok = Data(#"data: {"choices":[{"delta":{"content":"ok"}}]}"#.utf8)
            + Data("\n\ndata: [DONE]\n\n".utf8)
        CloudStubURLProtocol.requestBodies = []
        CloudStubURLProtocol.responses = [
            (refusalStatus, Data(refusalBody.utf8)),
            (200, ok)
        ]
        let host = "reasoning-shape-\(UUID().uuidString).test"
        let providerId = "reasoning-shape-\(UUID().uuidString)"
        let memory = CloudReasoningMemory()
        let service = makeService(host: host, reasoningMemory: memory, providerId: providerId)
        defer {
            memory.reset()
            CloudReasoningPolicy.clearRefusals(forProviderId: providerId)
        }

        let events = await collect(service, reasoningEffort: sentEffort)
        guard case .finished? = events.last else {
            return XCTFail("expected retry to finish for \(refusalBody), got \(String(describing: events.last))", file: file, line: line)
        }
        XCTAssertEqual(CloudStubURLProtocol.requestBodies.count, 2, file: file, line: line)
        XCTAssertEqual(sentField("reasoning_effort", 0) as? String, sentEffort, file: file, line: line)
        XCTAssertEqual(sentField("reasoning_effort", 1) as? String, expectedRetryEffort, file: file, line: line)
        XCTAssertTrue(
            memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"),
            "value refusal must never set process latch: \(refusalBody)",
            file: file,
            line: line
        )
        XCTAssertFalse(
            CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"),
            "value refusal must never write durable refusal: \(refusalBody)",
            file: file,
            line: line
        )
    }

    func testFireworksQwenAndPydanticValueRefusalsRetrySupportedRungWithoutLatching() async {
        // (a) Verbatim Fireworks gpt-oss-120b minimal literal 400.
        await runRefusalScenario(
            sentEffort: "minimal",
            refusalBody: #"{"error":{"message":"Input should be 'low', 'medium', 'high', 'xhigh', 'max', 'none' or 'adaptive', field: 'reasoning_effort.literal['low','medium','high','xhigh','max','none','adaptive']', value: 'minimal'; Input should be a valid integer, field: 'reasoning_effort.int', value: 'minimal'","type":"invalid_request_error","param":"reasoning_effort","code":"invalid_value"}}"#,
            expectedRetryEffort: "low"
        )
        // (b) Fireworks union literal list ['medium','high','max'] with sent 'low'.
        await runRefusalScenario(
            sentEffort: "low",
            refusalBody: "3 request validation errors: Input should be 'medium', 'high' or 'max', field: 'reasoning_effort.literal['medium','high','max']', value: 'low'; Input should be a valid integer, field: 'reasoning_effort.int', value: 'low'; Input should be a valid boolean, field: 'reasoning_effort.bool', value: 'low'",
            expectedRetryEffort: "medium"
        )
        // (c) Verbatim Fireworks glm-5p3-flash thinking-only refusal (no ladder named -> omit without latching).
        await runRefusalScenario(
            sentEffort: "none",
            refusalBody: #"{"error":{"message":"GLM-5.3 is a thinking-only model; disabling thinking (reasoning_effort='none') is not supported.","param":"reasoning_effort","code":"unsupported_value"}}"#,
            expectedRetryEffort: nil
        )
        // (d) Qwen template message.
        await runRefusalScenario(
            sentEffort: "high",
            refusalBody: "Unexpected reasoning effort high. Supported types are xhigh (default), medium, and low.",
            expectedRetryEffort: "low"
        )
        // (e) must be one of.
        await runRefusalScenario(
            sentEffort: "high",
            refusalBody: "reasoning_effort must be one of low, medium, high",
            expectedRetryEffort: "low"
        )
        // (e2) must be low or high (no "one of").
        await runRefusalScenario(
            sentEffort: "max",
            refusalBody: "reasoning_effort must be low or high",
            expectedRetryEffort: "low"
        )
        // (f) '<value>' is not supported with invalid_request_error code.
        await runRefusalScenario(
            sentEffort: "high",
            refusalBody: #"{"error":{"message":"reasoning_effort 'high' is not supported for this model","param":"reasoning_effort","code":"invalid_request_error"}}"#,
            expectedRetryEffort: nil
        )
        // (h) Pydantic 422 detail array.
        await runRefusalScenario(
            sentEffort: "high",
            refusalStatus: 422,
            refusalBody: #"{"detail":[{"type":"literal_error","loc":["body","reasoning_effort"],"msg":"Input should be 'low', 'medium' or 'high'","input":"high"}]}"#,
            expectedRetryEffort: "low"
        )
        // Extra: 'none' is not supported. Use 'low' ...
        await runRefusalScenario(
            sentEffort: "none",
            refusalBody: "reasoning_effort 'none' is not supported. Use 'low' for the least reasoning.",
            expectedRetryEffort: "low"
        )
    }

    func testValueRefusalsWithoutListNeverLatchAndListedValueRetries() async {
        await runRefusalScenario(
            sentEffort: "high",
            refusalBody: "'high' is not a valid reasoning effort",
            expectedRetryEffort: nil
        )
        await runRefusalScenario(
            sentEffort: "high",
            refusalBody: "high is not a valid reasoning_effort",
            expectedRetryEffort: nil
        )
        await runRefusalScenario(
            sentEffort: "high",
            refusalBody: "Unsupported reasoning effort: high",
            expectedRetryEffort: nil
        )
        await runRefusalScenario(
            sentEffort: "high",
            refusalBody: "Invalid effort value 'high' for reasoning_effort",
            expectedRetryEffort: nil
        )
        await runRefusalScenario(
            sentEffort: "none",
            refusalBody: #"{"error":{"message":"GLM-5.3 is a thinking-only model; disabling thinking is not supported.","param":"reasoning_effort","code":"invalid_request_error"}}"#,
            expectedRetryEffort: nil
        )
        await runRefusalScenario(
            sentEffort: "high",
            refusalBody: "reasoning_effort 'high' is not a valid value. Supported values are: low, medium.",
            expectedRetryEffort: "low"
        )
    }

    func testListPhrasingsAreValueRefusalsAndRetryWithListedRungWithoutLatching() async {
        await runRefusalScenario(
            sentEffort: "high",
            refusalBody: "reasoning_effort must be one of: low, medium, high",
            expectedRetryEffort: "low"
        )
        await runRefusalScenario(
            sentEffort: "high",
            refusalBody: "reasoning_effort must be one of the following values: low, medium, high",
            expectedRetryEffort: "low"
        )
        await runRefusalScenario(
            sentEffort: "high",
            refusalBody: "reasoning_effort must be either low, medium, or high",
            expectedRetryEffort: "low"
        )
        await runRefusalScenario(
            sentEffort: "high",
            refusalBody: "reasoning_effort must be one of [low, medium, high]",
            expectedRetryEffort: "low"
        )
        await runRefusalScenario(
            sentEffort: "high",
            refusalBody: "reasoning_effort only accepts low, medium, high",
            expectedRetryEffort: "low"
        )
        await runRefusalScenario(
            sentEffort: "high",
            refusalBody: "reasoning_effort should be one of: none, minimal, low, medium, high",
            expectedRetryEffort: "low"
        )
        await runRefusalScenario(
            sentEffort: "high",
            refusalBody: "reasoning_effort: only 'low' and 'medium' are supported",
            expectedRetryEffort: "low"
        )
        await runRefusalScenario(
            sentEffort: "high",
            refusalBody: "Unsupported reasoning effort: high. Supported values are: xhigh, medium, low.",
            expectedRetryEffort: "low"
        )
    }

    func testRoundFiveValueRefusalsNeverLatchProcessOrDurableState() async {
        let listlessCases: [(sent: String, body: String)] = [
            ("high", #"{"error":{"message":"'high' is not a supported value for reasoning_effort","param":"reasoning_effort","code":"invalid_request_error"}}"#),
            ("high", #"{"error":{"message":"Invalid effort: high","param":"reasoning_effort","code":"invalid_value"}}"#),
            ("high", #"{"error":{"message":"Unsupported effort: high","param":"reasoning_effort","code":"invalid_request_error"}}"#),
            ("high", #"{"error":{"message":"reasoning_effort cannot be 'high'","param":"reasoning_effort","code":"invalid_value"}}"#),
            ("high", #"{"error":{"message":"The value of reasoning_effort is not valid: high","param":"reasoning_effort"}}"#),
            ("none", #"{"error":{"message":"reasoning_effort must not be 'none'","param":"reasoning_effort","code":"invalid_value"}}"#),
            ("none", #"{"error":{"message":"reasoning_effort should not be 'none'","param":"reasoning_effort","code":"invalid_value"}}"#),
            ("none", #"{"error":{"message":"reasoning_effort is not allowed to be 'none'","param":"reasoning_effort","code":"invalid_value"}}"#)
        ]
        for item in listlessCases {
            await runRefusalScenario(
                sentEffort: item.sent,
                refusalBody: item.body,
                expectedRetryEffort: nil
            )
        }

        // Listed value refusals retry with a supported rung (preferring `low`)
        // and never latch either.
        let listedCases: [(sent: String, body: String, expected: String?)] = [
            ("high", #"{"error":{"message":"reasoning_effort is invalid. Allowed values are low, medium","param":"reasoning_effort","code":"invalid_value"}}"#, "low"),
            ("high", #"{"error":{"message":"Allowed values for reasoning_effort: 'low'","param":"reasoning_effort","code":"invalid_value"}}"#, "low"),
            ("high", #"{"error":{"message":"Valid values for reasoning_effort: 'low', 'medium'","param":"reasoning_effort","code":"invalid_value"}}"#, "low"),
            ("high", #"{"error":{"message":"Supported values for reasoning_effort: 'low', 'medium'","param":"reasoning_effort","code":"invalid_value"}}"#, "low")
        ]
        for item in listedCases {
            await runRefusalScenario(
                sentEffort: item.sent,
                refusalBody: item.body,
                expectedRetryEffort: item.expected
            )
        }
    }

    func testFieldRefusalWithUnsupportedValueCodeStillLatchesAndOmitsField() async {
        let ok = Data(#"data: {"choices":[{"delta":{"content":"ok"}}]}"#.utf8)
            + Data("\n\ndata: [DONE]\n\n".utf8)
        CloudStubURLProtocol.responses = [
            (400, Data(#"{"error":{"message":"reasoning_effort is not supported for this model","param":"reasoning_effort","code":"unsupported_value"}}"#.utf8)),
            (200, ok)
        ]
        let host = "field-unsupported-value-\(UUID().uuidString).test"
        let providerId = "field-unsupported-value-\(UUID().uuidString)"
        let memory = CloudReasoningMemory()
        let service = makeService(host: host, reasoningMemory: memory, providerId: providerId)
        defer {
            memory.reset()
            CloudReasoningPolicy.clearRefusals(forProviderId: providerId)
        }
        let events = await collect(service, reasoningEffort: "low")
        guard case .finished? = events.last else {
            return XCTFail("expected field-refusal retry to finish")
        }
        XCTAssertEqual(CloudStubURLProtocol.requestBodies.count, 2)
        XCTAssertNil(sentField("reasoning_effort", 1))
        XCTAssertFalse(memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"))
        XCTAssertTrue(CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"))
    }

    func testProbeExplicitFieldRefusalWithExampleValuesReturnsRefusedNeverLadder() async {
        let bodies = [
            #"{"error":{"message":"reasoning_effort is not supported for this model. Supported values are low, medium","param":"reasoning_effort","code":"unsupported_value"}}"#,
            #"{"error":{"message":"Unsupported parameter: reasoning_effort (allowed values: low, medium)","param":"reasoning_effort","code":"unsupported_parameter"}}"#,
            #"{"error":{"message":"Unrecognized request argument supplied: reasoning_effort. Valid values: low, medium","code":"invalid_request_error"}}"#
        ]
        for body in bodies {
            CloudStubURLProtocol.responses = [(400, Data(body.utf8))]
            let host = "probe-explicit-field-\(UUID().uuidString).test"
            let providerId = "probe-explicit-field-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, reasoningMemory: memory, providerId: providerId)
            let outcome = await service.probeReasoningLadder(model: "m")
            XCTAssertEqual(outcome, .refused, body)

            CloudReasoningPolicy.recordRefusal(model: "m", providerId: providerId)
            CloudReasoningPolicy.applyProbeOutcome(
                outcome,
                model: "m",
                providerId: providerId,
                endpoint: endpoint(host: host),
                memory: memory
            )
            XCTAssertTrue(CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"), body)
            XCTAssertNil(CloudReasoningPolicy.observedLadder(forModelId: "m", providerId: providerId), body)
            XCTAssertFalse(memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"), body)
            CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
            memory.reset()
        }
    }

    func testProbeMultiErrorPydanticEnvelopeKeepsRealFieldRefusal() async {
        let body = #"{"detail":[{"type":"greater_than_equal","loc":["body","max_tokens"],"msg":"Input should be greater than or equal to 16","input":1},{"type":"extra_forbidden","loc":["body","reasoning_effort"],"msg":"Extra inputs are not permitted","input":"__dynamoe_probe__"}]}"#
        CloudStubURLProtocol.responses = [(422, Data(body.utf8))]
        let host = "probe-multi-error-\(UUID().uuidString).test"
        let providerId = "probe-multi-error-\(UUID().uuidString)"
        let memory = CloudReasoningMemory()
        memory.declineReasoningEffort(endpoint: endpoint(host: host), model: "m")
        CloudReasoningPolicy.recordRefusal(model: "m", providerId: providerId)

        let service = makeService(host: host, reasoningMemory: memory, providerId: providerId)
        let outcome = await service.probeReasoningLadder(model: "m")
        XCTAssertEqual(outcome, .refused)
        CloudReasoningPolicy.applyProbeOutcome(
            outcome,
            model: "m",
            providerId: providerId,
            endpoint: endpoint(host: host),
            memory: memory
        )
        XCTAssertTrue(CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"))
        XCTAssertFalse(memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"))
        CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
        memory.reset()
    }

    func testProbeOnFireworksSentinelLiteralRefusalReturnsCleanLadderAndNeverRefusal() async {
        let sentinelBody = #"{"error":{"message":"Input should be 'low', 'medium', 'high', 'xhigh', 'max', 'none' or 'adaptive', field: 'reasoning_effort.literal['low','medium','high','xhigh','max','none','adaptive']', value: '__dynamoe_probe__'; Input should be a valid integer, field: 'reasoning_effort.int', value: '__dynamoe_probe__'","type":"invalid_request_error","param":"reasoning_effort","code":"invalid_value"}}"#
        CloudStubURLProtocol.responses = [(400, Data(sentinelBody.utf8))]
        let outcome = await makeService(
            host: "probe-fireworks-sentinel.test",
            reasoningMemory: CloudReasoningMemory()
        ).probeReasoningLadder(model: "m")
        guard case .ladder(let options) = outcome else {
            return XCTFail("expected clean ladder from Fireworks sentinel refusal, got \(outcome)")
        }
        XCTAssertEqual(options, ["none", "low", "medium", "high", "xhigh", "max", "adaptive"])
        XCTAssertFalse(options.contains("reasoning_effort"))
        XCTAssertFalse(options.contains(CloudReasoningProbe.sentinel))
        XCTAssertFalse(options.contains("minimal"))
    }

    func testSamplingEqualRequiredAndParamOnlyRefusalsRecoverWithFixedValue() async {
        let ok = Data(#"data: {"choices":[{"delta":{"content":"ok"}}]}"#.utf8)
            + Data("\n\ndata: [DONE]\n\n".utf8)
        let cases: [(name: String, field: String, body: String, expectedRetry: Double?)] = [
            (
                "temperature must equal 1",
                "temperature",
                #"{"error":{"message":"temperature must equal 1","param":"temperature","code":"invalid_value"}}"#,
                1
            ),
            (
                "temperature=1 is required",
                "temperature",
                #"{"error":{"message":"temperature=1 is required","param":"temperature","code":"invalid_value"}}"#,
                1
            ),
            (
                "temperature: 1 is required",
                "temperature",
                #"{"error":{"message":"temperature: 1 is required","param":"temperature","code":"invalid_value"}}"#,
                1
            ),
            (
                "top_p must equal 0.95",
                "top_p",
                #"{"error":{"message":"top_p must equal 0.95","param":"top_p","code":"invalid_value"}}"#,
                0.95
            ),
            (
                "param-only only 1 is allowed",
                "temperature",
                #"{"error":{"message":"only 1 is allowed","param":"temperature","code":"invalid_value"}}"#,
                1
            ),
            (
                "required to be 1 sends 1",
                "temperature",
                #"{"error":{"message":"temperature is required to be 1","param":"temperature","code":"invalid_value"}}"#,
                1
            )
        ]
        for item in cases {
            CloudStubURLProtocol.requestBodies = []
            CloudStubURLProtocol.responses = [(400, Data(item.body.utf8)), (200, ok)]
            let host = "sampling-equal-\(UUID().uuidString).test"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, reasoningMemory: memory)
            let events = await collectSamplingTurn(
                service,
                temperature: 0.6,
                topP: 0.9,
                presencePenalty: 0.5
            )
            guard case .finished? = events.last else {
                XCTFail("\(item.name): expected retry to finish, got \(String(describing: events.last))")
                continue
            }
            XCTAssertEqual(CloudStubURLProtocol.requestBodies.count, 2, item.name)
            XCTAssertEqual(sentField(item.field, 0) as? Double, item.field == "top_p" ? 0.9 : 0.6, item.name)
            if let expected = item.expectedRetry {
                XCTAssertEqual(sentField(item.field, 1) as? Double, expected, item.name)
            } else {
                XCTAssertNil(sentField(item.field, 1), "\(item.name): omits the field")
            }
            if item.field != "temperature" {
                XCTAssertEqual(sentField("temperature", 1) as? Double, 0.6, item.name)
            }
            if item.field != "top_p" {
                XCTAssertEqual(sentField("top_p", 1) as? Double, 0.9, item.name)
            }
            XCTAssertEqual(sentField("presence_penalty", 1) as? Double, 0.5, item.name)
            XCTAssertTrue(
                memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"),
                item.name
            )
            memory.reset()
        }
    }

    func testSamplingBoundsOmitFieldAndShouldPhrasingsSendNamedFixedValue() async {
        let ok = Data(#"data: {"choices":[{"delta":{"content":"ok"}}]}"#.utf8)
            + Data("\n\ndata: [DONE]\n\n".utf8)
        let cases: [(name: String, field: String, body: String, expectedRetry: Double?)] = [
            (
                "temperature <= 2 omits",
                "temperature",
                #"{"error":{"message":"temperature must be less than or equal to 2","param":"temperature","code":"invalid_value"}}"#,
                nil
            ),
            (
                "temperature >= 0.5 omits",
                "temperature",
                #"{"error":{"message":"temperature must be greater than or equal to 0.5","param":"temperature","code":"invalid_value"}}"#,
                nil
            ),
            (
                "pydantic less_than_equal omits",
                "temperature",
                #"{"detail":[{"type":"less_than_equal","loc":["body","temperature"],"msg":"Input should be less than or equal to 2","input":"0.6"}]}"#,
                nil
            ),
            (
                "top_p <= 1 omits",
                "top_p",
                #"{"error":{"message":"top_p must be less than or equal to 1","param":"top_p","code":"invalid_value"}}"#,
                nil
            ),
            (
                "temperature should be 1",
                "temperature",
                #"{"error":{"message":"temperature should be 1","param":"temperature","code":"invalid_value"}}"#,
                1
            ),
            (
                "top_p should equal 0.95",
                "top_p",
                #"{"error":{"message":"top_p should equal 0.95","param":"top_p","code":"invalid_value"}}"#,
                0.95
            ),
            (
                "presence_penalty should be 0",
                "presence_penalty",
                #"{"error":{"message":"presence_penalty should be 0","param":"presence_penalty","code":"invalid_value"}}"#,
                0
            ),
            (
                "presence_penalty must be -1",
                "presence_penalty",
                #"{"error":{"message":"presence_penalty must be -1","param":"presence_penalty","code":"invalid_value"}}"#,
                -1
            ),
            (
                "only -1 is allowed for presence_penalty",
                "presence_penalty",
                #"{"error":{"message":"Only -1 is allowed for presence_penalty","param":"presence_penalty","code":"invalid_value"}}"#,
                -1
            ),
            (
                "temperature must be set to 1",
                "temperature",
                #"{"error":{"message":"temperature must be set to 1","param":"temperature","code":"invalid_value"}}"#,
                1
            ),
            (
                "only temperature 0 is supported",
                "temperature",
                #"{"error":{"message":"only temperature 0 is supported","param":"temperature","code":"invalid_value"}}"#,
                0
            ),
            (
                "temperature is invalid omits",
                "temperature",
                #"{"error":{"message":"temperature is invalid","param":"temperature","code":"invalid_value"}}"#,
                nil
            ),
            (
                "real subq temperature message",
                "temperature",
                #"{"error":{"message":"Unsupported value: 'temperature' must be 1.","type":"invalid_request_error","code":"unsupported_value","param":"temperature"}}"#,
                1
            )
        ]
        for item in cases {
            CloudStubURLProtocol.requestBodies = []
            CloudStubURLProtocol.responses = [(400, Data(item.body.utf8)), (200, ok)]
            let host = "sampling-bounds-\(UUID().uuidString).test"
            let providerId = "sampling-bounds-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, reasoningMemory: memory, providerId: providerId)
            let events = await collectSamplingTurn(
                service,
                temperature: 0.6,
                topP: 0.9,
                presencePenalty: 0.5
            )
            guard case .finished? = events.last else {
                XCTFail("\(item.name): expected retry to finish, got \(String(describing: events.last))")
                continue
            }
            XCTAssertEqual(CloudStubURLProtocol.requestBodies.count, 2, item.name)
            let sent0 = sentField(item.field, 0) as? Double
            let expectedSent0: Double = item.field == "top_p" ? 0.9 : (item.field == "presence_penalty" ? 0.5 : 0.6)
            XCTAssertEqual(sent0, expectedSent0, item.name)
            if let expected = item.expectedRetry {
                XCTAssertEqual(sentField(item.field, 1) as? Double, expected, item.name)
            } else {
                XCTAssertNil(sentField(item.field, 1), "\(item.name): omits the field rather than sending a bound")
            }
            if item.field != "temperature" {
                XCTAssertEqual(sentField("temperature", 1) as? Double, 0.6, item.name)
            }
            if item.field != "top_p" {
                XCTAssertEqual(sentField("top_p", 1) as? Double, 0.9, item.name)
            }
            if item.field != "presence_penalty" {
                XCTAssertEqual(sentField("presence_penalty", 1) as? Double, 0.5, item.name)
            }
            XCTAssertTrue(
                memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"),
                item.name
            )
            XCTAssertFalse(
                CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"),
                item.name
            )
            memory.reset()
            CloudReasoningPolicy.clearRefusals(forProviderId: providerId)
        }
    }

    func testMoonshotTemperatureTopPAndPresencePenaltyRefusalsAllRecoverInOneTurn() async throws {
        let ok = Data(#"data: {"choices":[{"delta":{"content":"ok"}}]}"#.utf8)
            + Data("\n\ndata: [DONE]\n\n".utf8)
        let host = "moonshot-sampling-\(UUID().uuidString).test"
        let providerId = "moonshot-sampling-\(UUID().uuidString)"
        let memory = CloudReasoningMemory()
        let cacheMemory = CloudCacheHintMemory()
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [CloudStubURLProtocol.self]
        let base = "https://\(host)/openai/v1"
        let service = OpenAICloudChatService(
            chatURL: URL(string: "\(base)/chat/completions")!,
            modelsURL: URL(string: "\(base)/models")!,
            apiKey: "sk-test",
            requestTimeout: 5,
            session: URLSession(configuration: configuration),
            cacheHints: .openAI,
            cacheHintMemory: cacheMemory,
            reasoningMemory: memory,
            providerId: providerId
        )
        defer {
            memory.reset()
            cacheMemory.reset()
            CloudReasoningPolicy.clearRefusals(forProviderId: providerId)
        }

        // Full Moonshot sequence: temperature -> top_p -> presence_penalty -> 200.
        CloudStubURLProtocol.responses = [
            (400, Data(#"{"error":{"message":"invalid temperature: only 1 is allowed for this model","type":"invalid_request_error"}}"#.utf8)),
            (400, Data(#"{"error":{"message":"invalid top_p: only 0.95 is allowed for this model","type":"invalid_request_error"}}"#.utf8)),
            (400, Data(#"{"error":{"message":"invalid presence_penalty: only 0 is allowed for this model","type":"invalid_request_error"}}"#.utf8)),
            (200, ok)
        ]
        var events: [CloudTurnEvent] = []
        for await event in service.streamTurn(
            model: "kimi-k3.1-pro",
            messages: [CloudChatMessage(role: "user", content: "hi")],
            params: CloudChatGenerationParams(
                temperature: 0.7,
                topP: 0.9,
                presencePenalty: 0.5,
                maxTokens: 1024,
                sessionKey: "abc123",
                reasoningEffort: "low"
            ),
            tools: nil,
            receipt: nil
        ) {
            events.append(event)
        }
        guard case .finished? = events.last else {
            return XCTFail("expected Moonshot sampling sequence to recover, got \(String(describing: events.last))")
        }
        XCTAssertEqual(CloudStubURLProtocol.requestBodies.count, 4)
        XCTAssertEqual(sentField("temperature", 0) as? Double, 0.7)
        XCTAssertEqual(sentField("top_p", 0) as? Double, 0.9)
        XCTAssertEqual(sentField("presence_penalty", 0) as? Double, 0.5)

        XCTAssertEqual(sentField("temperature", 1) as? Double, 1)
        XCTAssertEqual(sentField("top_p", 1) as? Double, 0.9)

        XCTAssertEqual(sentField("temperature", 2) as? Double, 1)
        XCTAssertEqual(sentField("top_p", 2) as? Double, 0.95)
        XCTAssertEqual(sentField("presence_penalty", 2) as? Double, 0.5)

        XCTAssertEqual(sentField("temperature", 3) as? Double, 1)
        XCTAssertEqual(sentField("top_p", 3) as? Double, 0.95)
        XCTAssertEqual(sentField("presence_penalty", 3) as? Double, 0)

        for index in 1...3 {
            XCTAssertEqual(sentField("reasoning_effort", index) as? String, "low")
            XCTAssertNotNil(sentField("prompt_cache_key", index))
        }
        XCTAssertTrue(memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "kimi-k3.1-pro"))
        XCTAssertTrue(cacheMemory.acceptsPromptCacheKey(endpoint: endpoint(host: host), model: "kimi-k3.1-pro"))
        XCTAssertFalse(CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("kimi-k3.1-pro"))

        // Non-fixed top_p refusal omits top_p on retry.
        CloudStubURLProtocol.requestBodies = []
        CloudStubURLProtocol.responses = [
            (400, Data(#"{"error":{"message":"Unsupported value: top_p 0.9 is not supported for this model.","param":"top_p","code":"unsupported_value"}}"#.utf8)),
            (200, ok)
        ]
        var secondEvents: [CloudTurnEvent] = []
        for await event in service.streamTurn(
            model: "other-model",
            messages: [CloudChatMessage(role: "user", content: "hi")],
            params: CloudChatGenerationParams(temperature: 0.7, topP: 0.9, presencePenalty: 0.2),
            tools: nil,
            receipt: nil
        ) {
            secondEvents.append(event)
        }
        guard case .finished? = secondEvents.last else {
            return XCTFail("expected top_p omit retry to finish")
        }
        XCTAssertEqual(CloudStubURLProtocol.requestBodies.count, 2)
        XCTAssertEqual(sentField("top_p", 1) as? Double, nil)
        XCTAssertEqual(sentField("temperature", 1) as? Double, 0.7)
        XCTAssertEqual(sentField("presence_penalty", 1) as? Double, 0.2)
    }

    func testSamplingPrefixComplaintsRetryAndNeverResendRejectedValue() async {
        let ok = Data(#"data: {"choices":[{"delta":{"content":"ok"}}]}"#.utf8)
            + Data("\n\ndata: [DONE]\n\n".utf8)
        let cases: [(name: String, body: String, field: String)] = [
            ("invalid top_p with echo", #"{"error":{"message":"Invalid top_p: 0.9 is not supported","param":"top_p","code":"unsupported_value"}}"#, "top_p"),
            ("presence_penalty with echo", #"{"error":{"message":"presence_penalty: 0.5 is not supported","param":"presence_penalty","code":"unsupported_value"}}"#, "presence_penalty"),
            ("invalid value for temperature", #"{"error":{"message":"Invalid value for temperature: 0.6.","param":"temperature","code":"invalid_value"}}"#, "temperature"),
            ("unsupported value for temperature", #"{"error":{"message":"Unsupported value: '0.6' for temperature.","param":"temperature","code":"unsupported_value"}}"#, "temperature"),
            ("invalid temperature", #"{"error":{"message":"Invalid temperature: 0.6","param":"temperature","code":"invalid_value"}}"#, "temperature"),
            ("invalid top_p bare", #"{"error":{"message":"Invalid top_p: 0.9","param":"top_p","code":"invalid_value"}}"#, "top_p"),
            ("unsupported value for top_p", #"{"error":{"message":"Unsupported value: '0.9' for top_p.","param":"top_p","code":"unsupported_value"}}"#, "top_p")
        ]
        for item in cases {
            CloudStubURLProtocol.requestBodies = []
            CloudStubURLProtocol.responses = [(400, Data(item.body.utf8)), (200, ok)]
            let host = "sampling-prefix-\(UUID().uuidString).test"
            let providerId = "sampling-prefix-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, reasoningMemory: memory, providerId: providerId)
            defer {
                memory.reset()
                CloudReasoningPolicy.clearRefusals(forProviderId: providerId)
            }
            let events = await collectSamplingTurn(
                service,
                temperature: 0.6,
                topP: 0.9,
                presencePenalty: 0.5
            )
            guard case .finished? = events.last else {
                XCTFail("\(item.name): expected retry to finish, got \(String(describing: events.last))")
                continue
            }
            XCTAssertEqual(CloudStubURLProtocol.requestBodies.count, 2, item.name)
            switch item.field {
            case "temperature":
                XCTAssertEqual(sentField("temperature", 0) as? Double, 0.6, item.name)
                XCTAssertNil(sentField("temperature", 1), "\(item.name): retry omits the rejected value")
                XCTAssertEqual(sentField("top_p", 1) as? Double, 0.9, item.name)
                XCTAssertEqual(sentField("presence_penalty", 1) as? Double, 0.5, item.name)
            case "top_p":
                XCTAssertEqual(sentField("top_p", 0) as? Double, 0.9, item.name)
                XCTAssertNil(sentField("top_p", 1), "\(item.name): retry omits the rejected value")
                XCTAssertEqual(sentField("temperature", 1) as? Double, 0.6, item.name)
            default:
                XCTAssertEqual(sentField("presence_penalty", 0) as? Double, 0.5, item.name)
                XCTAssertNil(sentField("presence_penalty", 1), "\(item.name): retry omits the rejected value")
            }
            XCTAssertTrue(
                memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"),
                item.name
            )
            XCTAssertFalse(
                CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"),
                item.name
            )
        }
    }

    func testNamedNonOneFixedTemperatureIsHonouredAndSentValueIsNotRepeated() async {
        let ok = Data(#"data: {"choices":[{"delta":{"content":"ok"}}]}"#.utf8)
            + Data("\n\ndata: [DONE]\n\n".utf8)
        let fixedAt07 = #"{"error":{"message":"temperature must be 0.7 for this model","param":"temperature","code":"invalid_value"}}"#
        let bounded = #"{"error":{"message":"temperature must be 1.5 or less","param":"temperature","code":"invalid_value"}}"#

        // Sent 0.6, body names a fixed 0.7 -> retry carries 0.7.
        // Sent 0.7, same body -> never resend the rejected value, omit temperature.
        // A bound (1.5 or less) is not a fixed value -> omit temperature.
        let cases: [(name: String, body: String, sent: Double, expectedRetry: Double?)] = [
            ("fixed 0.7 from 0.6", fixedAt07, 0.6, 0.7),
            ("fixed 0.7 from 0.7 omits", fixedAt07, 0.7, nil),
            ("bounded 1.5 or less omits", bounded, 0.6, nil)
        ]
        for item in cases {
            CloudStubURLProtocol.requestBodies = []
            CloudStubURLProtocol.responses = [(400, Data(item.body.utf8)), (200, ok)]
            let host = "sampling-fixed-\(UUID().uuidString).test"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, reasoningMemory: memory)
            let events = await collectSamplingTurn(
                service,
                temperature: item.sent,
                topP: 0.9,
                presencePenalty: 0.5
            )
            guard case .finished? = events.last else {
                XCTFail("\(item.name): expected retry to finish, got \(String(describing: events.last))")
                continue
            }
            XCTAssertEqual(CloudStubURLProtocol.requestBodies.count, 2, item.name)
            XCTAssertEqual(sentField("temperature", 0) as? Double, item.sent, item.name)
            XCTAssertEqual(sentField("temperature", 1) as? Double, item.expectedRetry, item.name)
            XCTAssertEqual(sentField("top_p", 1) as? Double, 0.9, item.name)
            XCTAssertEqual(sentField("presence_penalty", 1) as? Double, 0.5, item.name)
            memory.reset()
        }
    }

    func testRetryLoopHandlesMoreThanEightCombinedRefusalsWithoutHardcodedCap() async throws {
        let ok = Data(#"data: {"choices":[{"delta":{"content":"ok"}}]}"#.utf8)
            + Data("\n\ndata: [DONE]\n\n".utf8)
        let host = "many-refusals-\(UUID().uuidString).test"
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [CloudStubURLProtocol.self]
        let base = "https://\(host)/openai/v1"
        let service = OpenAICloudChatService(
            chatURL: URL(string: "\(base)/chat/completions")!,
            modelsURL: URL(string: "\(base)/models")!,
            apiKey: "sk-test",
            requestTimeout: 5,
            session: URLSession(configuration: configuration),
            cacheHints: .openAI,
            cacheHintMemory: CloudCacheHintMemory(),
            reasoningMemory: CloudReasoningMemory(),
            providerId: nil
        )
        CloudStubURLProtocol.responses = [
            (400, Data(#"{"error":"stream_options include_usage is unsupported"}"#.utf8)),
            (400, Data(#"{"error":"x-session-affinity header is not supported"}"#.utf8)),
            (400, Data(#"{"error":"x-session-id header is not supported"}"#.utf8)),
            (400, Data(#"{"error":"invalid temperature: only 1 is allowed for this model"}"#.utf8)),
            (400, Data(#"{"error":"invalid top_p: only 0.95 is allowed for this model"}"#.utf8)),
            (400, Data(#"{"error":"invalid presence_penalty: only 0 is allowed for this model"}"#.utf8)),
            (400, Data(#"{"error":"Unsupported value: 'high' for reasoning_effort. Supported values are: low, medium."}"#.utf8)),
            (400, Data(#"{"error":"reasoning_effort is not supported for this model"}"#.utf8)),
            (400, Data(#"{"error":"prompt_cache_key is not supported"}"#.utf8)),
            (200, ok)
        ]
        var events: [CloudTurnEvent] = []
        for await event in service.streamTurn(
            model: "m",
            messages: [CloudChatMessage(role: "user", content: "hi")],
            params: CloudChatGenerationParams(
                temperature: 0.7,
                topP: 0.9,
                presencePenalty: 0.5,
                sessionKey: "abc123",
                reasoningEffort: "high"
            ),
            tools: nil,
            receipt: nil
        ) {
            events.append(event)
        }
        guard case .finished? = events.last else {
            return XCTFail("expected all 9 one-shot refusals to be retried, got \(String(describing: events.last))")
        }
        XCTAssertEqual(CloudStubURLProtocol.requestBodies.count, 10)
    }

    func testChatTurnTemperatureRefusalRetriesWithFixedOneWithoutLatchingAnything() async throws {
        let ok = Data(#"data: {"choices":[{"delta":{"content":"ok"}}]}"#.utf8)
            + Data("\n\ndata: [DONE]\n\n".utf8)
        let host = "temperature-fixed-\(UUID().uuidString).test"
        let providerId = "temperature-fixed-\(UUID().uuidString)"
        let memory = CloudReasoningMemory()
        let cacheMemory = CloudCacheHintMemory()
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [CloudStubURLProtocol.self]
        let base = "https://\(host)/openai/v1"
        // Hints ON so we also prove a temperature refusal does NOT trigger a
        // cache-key drop or latch.
        let service = OpenAICloudChatService(
            chatURL: URL(string: "\(base)/chat/completions")!,
            modelsURL: URL(string: "\(base)/models")!,
            apiKey: "sk-test",
            requestTimeout: 5,
            session: URLSession(configuration: configuration),
            cacheHints: .openAI,
            cacheHintMemory: cacheMemory,
            reasoningMemory: memory,
            providerId: providerId
        )
        defer {
            memory.reset()
            cacheMemory.reset()
            CloudReasoningPolicy.clearRefusals(forProviderId: providerId)
        }

        CloudStubURLProtocol.responses = [
            (400, Data(#"{"error":{"message":"Unsupported value: temperature is fixed at 1 for subq-savant-latest.","param":"temperature","code":"unsupported_value"}}"#.utf8)),
            (200, ok)
        ]
        var events: [CloudTurnEvent] = []
        for await event in service.streamTurn(
            model: "subq-savant-latest",
            messages: [CloudChatMessage(role: "user", content: "hi")],
            params: CloudChatGenerationParams(
                temperature: 0.6,
                topP: 0.95,
                presencePenalty: 0.1,
                maxTokens: 1024,
                sessionKey: "abc123",
                reasoningEffort: "low"
            ),
            tools: nil,
            receipt: nil
        ) {
            events.append(event)
        }
        guard case .finished? = events.last else {
            return XCTFail("expected temperature retry to finish, got \(String(describing: events.last))")
        }
        XCTAssertEqual(CloudStubURLProtocol.requestBodies.count, 2)
        XCTAssertEqual(sentField("temperature", 0) as? Double, 0.6)
        XCTAssertEqual(sentField("temperature", 1) as? Double, 1, "fixed-at-1 refusal retries with temperature 1")
        XCTAssertEqual(sentField("reasoning_effort", 1) as? String, "low", "reasoning_effort is untouched")
        XCTAssertNotNil(sentField("prompt_cache_key", 1), "prompt_cache_key is untouched")
        XCTAssertTrue(memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "subq-savant-latest"))
        XCTAssertTrue(cacheMemory.acceptsPromptCacheKey(endpoint: endpoint(host: host), model: "subq-savant-latest"))
        XCTAssertFalse(CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("subq-savant-latest"))

        // Second case: a temperature refusal that does NOT say fixed at 1 omits temperature on retry.
        CloudStubURLProtocol.requestBodies = []
        CloudStubURLProtocol.responses = [
            (400, Data(#"{"error":{"message":"Invalid value for temperature: 0.6 is not supported with this model.","param":"temperature","code":"unsupported_value"}}"#.utf8)),
            (200, ok)
        ]
        var secondEvents: [CloudTurnEvent] = []
        for await event in service.streamTurn(
            model: "other-reasoner",
            messages: [CloudChatMessage(role: "user", content: "hi")],
            params: CloudChatGenerationParams(temperature: 0.6, maxTokens: 1024),
            tools: nil,
            receipt: nil
        ) {
            secondEvents.append(event)
        }
        guard case .finished? = secondEvents.last else {
            return XCTFail("expected omit-temperature retry to finish")
        }
        XCTAssertEqual(CloudStubURLProtocol.requestBodies.count, 2)
        XCTAssertEqual(sentField("temperature", 0) as? Double, 0.6)
        XCTAssertNil(sentField("temperature", 1), "non-fixed temperature refusal omits temperature on retry")
    }

    /// A cancelled pass spends nothing: the caller's loop is already stopping,
    /// so the remaining models must not be asked one at a time for a result
    /// nobody is waiting for.
    func testACancelledPassIssuesNoRequest() async {
        let service = makeService(
            host: "probe-cancelled.test",
            reasoningMemory: CloudReasoningMemory()
        )
        let outcome = await Task { () -> CloudReasoningProbeOutcome in
            withUnsafeCurrentTask { $0?.cancel() }
            return await service.probeReasoningLadder(model: "m")
        }.value
        XCTAssertEqual(outcome, .stopProbing)
        XCTAssertTrue(
            CloudStubURLProtocol.requestBodies.isEmpty,
            "the request must not be issued for a cancelled pass"
        )
    }

    /// The review's finding 2: a 400 that NAMES the field while describing a
    /// condition that clears by itself is a statement about the gateway's
    /// minute, not about this endpoint's schema. Retrying without the field is
    /// still the one cheap recovery, so the turn is retried -- but the latch
    /// and the durable record would outlive the bad minute and can only be
    /// cleared by Test & Sync or the Forget button, so neither may be written.
    func testATransientRejectionIsRetriedWithoutTheFieldButNeverLatched() async {
        let ok = Data(#"data: {"choices":[{"delta":{"content":"ok"}}]}"#.utf8)
            + Data("\n\ndata: [DONE]\n\n".utf8)
        CloudStubURLProtocol.responses = [
            (400, Data(#"{"error":"rate limit exceeded for this account (reasoning_effort rejected)"}"#.utf8)),
            (200, ok)
        ]
        let host = "reasoning-transient-\(UUID().uuidString).test"
        let providerId = "reasoning-transient-\(UUID().uuidString)"
        let memory = CloudReasoningMemory()
        let service = makeService(host: host, reasoningMemory: memory, providerId: providerId)
        defer {
            memory.reset()
            CloudReasoningPolicy.clearRefusals(forProviderId: providerId)
        }
        XCTAssertTrue(
            OpenAICloudChatService.shouldRetryWithoutReasoningEffort(
                status: 400,
                body: "rate limit exceeded for this account (reasoning_effort rejected)"
            ),
            "the retry is still the one recovery that can turn this turn into an answer"
        )
        XCTAssertFalse(
            OpenAICloudChatService.recordsReasoningRefusal(
                body: "rate limit exceeded for this account (reasoning_effort rejected)"
            ),
            "a transient condition must never be recorded as a schema fact"
        )

        let events = await collect(service, reasoningEffort: "high")
        guard case .finished? = events.last else {
            return XCTFail("the retry should succeed without the field, got \(String(describing: events.last))")
        }
        XCTAssertEqual(CloudStubURLProtocol.requestBodies.count, 2, "one refusal, one retry")
        XCTAssertNil(sentField("reasoning_effort", 1), "the retry omits the refused field")
        XCTAssertTrue(
            memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"),
            "a rate limit is not evidence about the field, so the process latch stays open"
        )
        XCTAssertFalse(
            CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"),
            "and nothing durable is written for the next launch"
        )
    }

    /// The same rule at the probe, which writes the same durable record from a
    /// sentinel request: a transient 400 that mentions the field must neither
    /// be recorded as a refusal nor read as silence for a later pass.
    func testAProbeDoesNotRecordARefusalForATransient400() async {
        CloudStubURLProtocol.responses = [
            (400, Data(#"{"error":"temporarily unavailable; reasoning_effort was rejected"}"#.utf8))
        ]
        let outcome = await makeService(
            host: "probe-transient.test",
            reasoningMemory: CloudReasoningMemory()
        ).probeReasoningLadder(model: "m")
        XCTAssertEqual(
            outcome,
            .stopProbing,
            "nothing was learned, so the pass must stop rather than record a refusal or keep asking"
        )

        CloudStubURLProtocol.responses = [
            (400, Data(#"{"error":"reasoning_effort is not supported for this model"}"#.utf8))
        ]
        let permanent = await makeService(
            host: "probe-permanent.test",
            reasoningMemory: CloudReasoningMemory()
        ).probeReasoningLadder(model: "m")
        XCTAssertEqual(permanent, .refused, "a schema refusal is still an answer")
    }

    /// The review's finding 1: once the catalog has answered, a probe has
    /// nothing left to learn -- and spending one anyway REPLACED the provider's
    /// published ladder (or, when the probe was refused, hid a menu that
    /// worked). The catalog GET is a different question, which is why the two
    /// gates are separate functions rather than one.
    func testTheProbeIsOnlySpentWhileNothingButAnAssumptionIsKnown() {
        XCTAssertTrue(ContentView.reasoningDiscoveryMayProbe(.unknown))
        XCTAssertTrue(
            ContentView.reasoningDiscoveryMayProbe(
                .ladder(CloudReasoningLadder(options: ["low", "high"], source: .table))
            ),
            "a shipped fallback row is an assumption, so it is still worth confirming"
        )
        XCTAssertFalse(
            ContentView.reasoningDiscoveryMayProbe(
                .ladder(CloudReasoningLadder(options: ["low", "high"], source: .catalog))
            ),
            "the provider published its ladder; a sentinel request cannot improve on it"
        )
        XCTAssertFalse(
            ContentView.reasoningDiscoveryMayProbe(
                .ladder(CloudReasoningLadder(options: ["low", "high"], source: .probe))
            )
        )
        XCTAssertFalse(
            ContentView.reasoningDiscoveryMayProbe(
                .ladder(CloudReasoningLadder(options: ["max"], source: .override))
            )
        )
        XCTAssertFalse(ContentView.reasoningDiscoveryMayProbe(.noControl))

        // The GET keeps its wider rule: a catalog ladder is exactly what a later
        // pass must re-read, because the provider can widen or rename its levels.
        XCTAssertTrue(
            ContentView.reasoningDiscoveryMayRefresh(
                .ladder(CloudReasoningLadder(options: ["low", "high"], source: .catalog))
            )
        )
        XCTAssertFalse(
            ContentView.reasoningDiscoveryMayRefresh(
                .ladder(CloudReasoningLadder(options: ["low", "high"], source: .probe))
            )
        )
    }
}


/// A stateful server stub that answers according to the request body it
/// actually receives, rather than replaying a fixed script. This catches
/// retries that resend the rejected value or omit a field the server requires.
private final class StatefulRefusalURLProtocol: URLProtocol {
    nonisolated(unsafe) static var handler: (([String: Any]) -> (Int, Data))?
    nonisolated(unsafe) static var receivedBodies: [[String: Any]] = []

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        var bodyData = Data()
        if let httpBody = request.httpBody {
            bodyData = httpBody
        } else if let stream = request.httpBodyStream {
            stream.open()
            var buffer = [UInt8](repeating: 0, count: 4096)
            while stream.hasBytesAvailable {
                let read = stream.read(&buffer, maxLength: buffer.count)
                if read <= 0 { break }
                bodyData.append(buffer, count: read)
            }
            stream.close()
        }
        let json = (try? JSONSerialization.jsonObject(with: bodyData) as? [String: Any]) ?? [:]
        Self.receivedBodies.append(json)
        let reply = Self.handler?(json) ?? (200, Self.sseOK)
        let response = HTTPURLResponse(
            url: request.url ?? URL(string: "https://example.invalid")!,
            statusCode: reply.0,
            httpVersion: "HTTP/1.1",
            headerFields: ["Content-Type": "text/event-stream"]
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: reply.1)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}

    static let sseOK = Data(
        "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".utf8
    )
}

final class CloudRefusalStatefulTransportTests: XCTestCase {
    override func setUp() {
        super.setUp()
        StatefulRefusalURLProtocol.handler = nil
        StatefulRefusalURLProtocol.receivedBodies = []
    }

    override func tearDown() {
        StatefulRefusalURLProtocol.handler = nil
        StatefulRefusalURLProtocol.receivedBodies = []
        super.tearDown()
    }

    private func endpoint(host: String) -> String {
        "https://\(host)/openai/v1/chat/completions"
    }

    private func makeService(
        host: String,
        memory: CloudReasoningMemory,
        providerId: String
    ) -> OpenAICloudChatService {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [StatefulRefusalURLProtocol.self]
        let base = "https://\(host)/openai/v1"
        return OpenAICloudChatService(
            chatURL: URL(string: "\(base)/chat/completions")!,
            modelsURL: URL(string: "\(base)/models")!,
            apiKey: "sk-test",
            requestTimeout: 5,
            session: URLSession(configuration: configuration),
            cacheHints: .none,
            cacheHintMemory: CloudCacheHintMemory(),
            reasoningMemory: memory,
            providerId: providerId
        )
    }

    private func runTurn(
        _ service: OpenAICloudChatService,
        model: String = "m",
        temperature: Double? = nil,
        reasoningEffort: String? = nil
    ) async -> [CloudTurnEvent] {
        var events: [CloudTurnEvent] = []
        for await event in service.streamTurn(
            model: model,
            messages: [CloudChatMessage(role: "user", content: "hi")],
            params: CloudChatGenerationParams(
                temperature: temperature,
                reasoningEffort: reasoningEffort
            ),
            tools: nil,
            receipt: nil
        ) {
            events.append(event)
        }
        return events
    }

    func testNonCanonicalValueRefusalsRecoverAndNeverLatchProcessOrDurableState() async {
        let cases: [(sent: String, body: String)] = [
            ("off", "reasoning_effort does not support 'off'"),
            ("off", "this model does not support reasoning_effort 'off'"),
            ("off", "reasoning_effort is not supported for off"),
            ("off", "reasoning_effort is invalid for off"),
            ("adaptive", "this model does not support reasoning_effort 'adaptive'"),
            ("adaptive", "reasoning_effort is not supported for adaptive"),
            ("adaptive", "reasoning_effort is invalid for adaptive"),
            ("turbo", "reasoning_effort does not support 'turbo'"),
            ("turbo", "this model does not support reasoning_effort 'turbo'"),
            ("turbo", "reasoning_effort is not supported for turbo"),
            ("turbo", "reasoning_effort is invalid for turbo"),
            ("off", #"{"error":{"message":"reasoning_effort is not supported for off","param":"reasoning_effort","code":"invalid_value"}}"#)
        ]
        for item in cases {
            StatefulRefusalURLProtocol.receivedBodies = []
            // Stateful server: accepts `reasoning_effort` for low/medium/high,
            // refuses this specific value, and accepts the request once the
            // field is omitted.
            StatefulRefusalURLProtocol.handler = { body in
                if let effort = body["reasoning_effort"] as? String {
                    if effort == item.sent {
                        return (400, Data(item.body.utf8))
                    }
                    if ["low", "medium", "high"].contains(effort) {
                        return (200, StatefulRefusalURLProtocol.sseOK)
                    }
                    let msg = "reasoning_effort does not support '\(effort)'"
                    return (400, Data("{\"error\":{\"message\":\"\(msg)\"}}".utf8))
                }
                return (200, StatefulRefusalURLProtocol.sseOK)
            }
            let host = "stateful-val-\(UUID().uuidString).test"
            let providerId = "stateful-val-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, memory: memory, providerId: providerId)
            let events = await runTurn(service, reasoningEffort: item.sent)
            guard case .finished? = events.last else {
                XCTFail("expected recovery for \(item.body), got \(String(describing: events.last))")
                continue
            }
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 2, item.body)
            XCTAssertEqual(
                StatefulRefusalURLProtocol.receivedBodies[0]["reasoning_effort"] as? String,
                item.sent,
                item.body
            )
            XCTAssertNil(
                StatefulRefusalURLProtocol.receivedBodies[1]["reasoning_effort"] as? String,
                item.body
            )
            XCTAssertTrue(
                memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"),
                "process latch must stay open: \(item.body)"
            )
            XCTAssertFalse(
                CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"),
                "durable refusal must never be written: \(item.body)"
            )

            // A subsequent turn on the same model still sends `reasoning_effort`.
            StatefulRefusalURLProtocol.receivedBodies = []
            let secondEvents = await runTurn(service, reasoningEffort: "low")
            guard case .finished? = secondEvents.last else {
                XCTFail("expected subsequent turn to succeed for \(item.body)")
                continue
            }
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 1, item.body)
            XCTAssertEqual(
                StatefulRefusalURLProtocol.receivedBodies[0]["reasoning_effort"] as? String,
                "low",
                "subsequent turn must still send reasoning_effort: \(item.body)"
            )
            memory.reset()
            CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
        }
    }

    func testProbeNeverPersistsTrailerRejectedValueIntoObservedLadder() async {
        let bodies = [
            "reasoning_effort must be one of ['low', 'medium'], got 'high'",
            "reasoning_effort must be one of ['low', 'medium'], got 'turbo'",
            "reasoning_effort must be low or medium, not high",
            "reasoning_effort must be 'low' or 'medium' rather than 'high'",
            "reasoning_effort must be 'low' or 'medium' instead of 'high'",
            "reasoning_effort expected low or medium, received high"
        ]
        for body in bodies {
            StatefulRefusalURLProtocol.receivedBodies = []
            let envelope: [String: Any] = [
                "error": [
                    "message": body,
                    "param": "reasoning_effort",
                    "code": "invalid_request_error"
                ]
            ]
            let errorData = (try? JSONSerialization.data(withJSONObject: envelope)) ?? Data()
            StatefulRefusalURLProtocol.handler = { _ in (400, errorData) }
            let host = "probe-trailer-\(UUID().uuidString).test"
            let providerId = "probe-trailer-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, memory: memory, providerId: providerId)
            let outcome = await service.probeReasoningLadder(model: "m")
            XCTAssertEqual(outcome, .ladder(["low", "medium"]), body)

            // Apply the outcome the way discovery does and confirm the stored
            // ladder offers only low/medium (never high or turbo).
            CloudReasoningPolicy.applyProbeOutcome(
                outcome,
                model: "m",
                providerId: providerId,
                endpoint: endpoint(host: host),
                memory: memory
            )
            let stored = CloudReasoningPolicy.observedLadder(forModelId: "m", providerId: providerId)
            XCTAssertEqual(stored?.options, ["low", "medium"], body)
            XCTAssertFalse(CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"))
            CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
            memory.reset()
        }
    }

    func testStatefulFixedTemperatureRecoversAcrossSecondSentenceExpectedAndRangeShapes() async {
        // Server fixes temperature at 1. Omitting temperature falls back to
        // its default 0.7, which the server ALSO rejects. Only sending 1 can
        // succeed, so every fixed-value body must recover with 1 on request 2.
        let fixedBodies = [
            "Invalid value for temperature. Only 1 is allowed.",
            "Invalid temperature value. Must be 1.",
            "Invalid value for temperature. Expected: 1.",
            "temperature: expected 1, got 0.6",
            "Expected temperature to be 1, got 0.6"
        ]
        for message in fixedBodies {
            StatefulRefusalURLProtocol.receivedBodies = []
            StatefulRefusalURLProtocol.handler = { body in
                let temp = body["temperature"] as? Double
                if temp == 1 {
                    return (200, StatefulRefusalURLProtocol.sseOK)
                }
                let envelope: [String: Any] = [
                    "error": [
                        "message": message,
                        "param": "temperature",
                        "code": "invalid_value"
                    ]
                ]
                let data = (try? JSONSerialization.data(withJSONObject: envelope)) ?? Data()
                return (400, data)
            }
            let host = "stateful-temp-\(UUID().uuidString).test"
            let providerId = "stateful-temp-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, memory: memory, providerId: providerId)
            let events = await runTurn(service, temperature: 0.6)
            guard case .finished? = events.last else {
                XCTFail("expected fixed-temperature recovery for \(message), got \(String(describing: events.last))")
                continue
            }
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 2, message)
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies[0]["temperature"] as? Double, 0.6)
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies[1]["temperature"] as? Double, 1, message)
            XCTAssertTrue(memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"))
            XCTAssertFalse(CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"))
            memory.reset()
            CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
        }

        // Range / bound refusals must NOT resend a range endpoint: they omit
        // `temperature` on retry (and here the server accepts omission for
        // range bounds, proving the retry omitted rather than sent 0).
        let rangeBodies = [
            "temperature cannot exceed 1",
            "temperature must be 0 to 2",
            "temperature must be 0..2",
            "temperature must be 0-2",
            "temperature must be 0 < temperature < 2"
        ]
        for message in rangeBodies {
            StatefulRefusalURLProtocol.receivedBodies = []
            StatefulRefusalURLProtocol.handler = { body in
                if body["temperature"] == nil {
                    return (200, StatefulRefusalURLProtocol.sseOK)
                }
                let envelope: [String: Any] = [
                    "error": [
                        "message": message,
                        "param": "temperature",
                        "code": "invalid_value"
                    ]
                ]
                let data = (try? JSONSerialization.data(withJSONObject: envelope)) ?? Data()
                return (400, data)
            }
            let host = "stateful-range-\(UUID().uuidString).test"
            let providerId = "stateful-range-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, memory: memory, providerId: providerId)
            let events = await runTurn(service, temperature: 0.6)
            guard case .finished? = events.last else {
                XCTFail("expected range omit-retry to finish for \(message)")
                continue
            }
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 2, message)
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies[0]["temperature"] as? Double, 0.6)
            XCTAssertNil(
                StatefulRefusalURLProtocol.receivedBodies[1]["temperature"] as? Double,
                "range bound must omit temperature rather than send a range endpoint: \(message)"
            )
            memory.reset()
            CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
        }
    }

    func testRound7ValueTrailerRefusalsRecoverWithoutLatchingAndScopeRefusalsLatch() async {
        let valueBodies = [
            "reasoning_effort is invalid. Must be 'low' or 'high'",
            "reasoning_effort is invalid. Expected: low, medium",
            "reasoning_effort is invalid. Only 'low' and 'medium' are supported",
            "reasoning_effort is invalid; got 'high'",
            "reasoning_effort is invalid [got 'high']",
            "reasoning_effort is not supported, got 'high'",
            "reasoning_effort is not supported (got 'high')",
            "reasoning_effort is unsupported, got 'high'",
            "reasoning_effort is not allowed (got 'none')",
            "this model does not support reasoning_effort, got 'high'",
            "this model does not support reasoning_effort (got 'high')",
            "reasoning_effort is not supported, got: 'high'"
        ]
        for body in valueBodies {
            StatefulRefusalURLProtocol.receivedBodies = []
            StatefulRefusalURLProtocol.handler = { req in
                if let effort = req["reasoning_effort"] as? String {
                    if ["low", "medium"].contains(effort) {
                        return (200, StatefulRefusalURLProtocol.sseOK)
                    }
                    let envelope: [String: Any] = [
                        "error": ["message": body, "param": "reasoning_effort", "code": "invalid_request_error"]
                    ]
                    return (400, (try? JSONSerialization.data(withJSONObject: envelope)) ?? Data())
                }
                return (200, StatefulRefusalURLProtocol.sseOK)
            }
            let host = "r7-val-\(UUID().uuidString).test"
            let providerId = "r7-val-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, memory: memory, providerId: providerId)
            let events = await runTurn(service, reasoningEffort: "high")
            guard case .finished? = events.last else {
                XCTFail("expected recovery for \(body), got \(String(describing: events.last))")
                continue
            }
            XCTAssertTrue(memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"), body)
            XCTAssertFalse(CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"), body)

            StatefulRefusalURLProtocol.receivedBodies = []
            let second = await runTurn(service, reasoningEffort: "low")
            guard case .finished? = second.last else {
                XCTFail("expected subsequent turn to succeed for \(body)")
                continue
            }
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 1, body)
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies[0]["reasoning_effort"] as? String, "low", body)
            memory.reset()
            CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
        }

        let scopeBodies = [
            "reasoning_effort is not supported for your model",
            "reasoning_effort is not supported for your endpoint",
            "reasoning_effort is not supported for your account",
            "reasoning_effort is not supported for streaming",
            "reasoning_effort is not supported with tools",
            "this model does not support reasoning_effort with tools"
        ]
        for body in scopeBodies {
            StatefulRefusalURLProtocol.receivedBodies = []
            StatefulRefusalURLProtocol.handler = { req in
                if req["reasoning_effort"] != nil {
                    let envelope: [String: Any] = [
                        "error": ["message": body, "param": "reasoning_effort", "code": "invalid_request_error"]
                    ]
                    return (400, (try? JSONSerialization.data(withJSONObject: envelope)) ?? Data())
                }
                return (200, StatefulRefusalURLProtocol.sseOK)
            }
            let host = "r7-scope-\(UUID().uuidString).test"
            let providerId = "r7-scope-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, memory: memory, providerId: providerId)
            let first = await runTurn(service, reasoningEffort: "high")
            guard case .finished? = first.last else {
                XCTFail("expected field-less retry to succeed for \(body)")
                continue
            }
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 2, body)
            XCTAssertFalse(memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"), body)
            XCTAssertTrue(CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"), body)

            StatefulRefusalURLProtocol.receivedBodies = []
            let second = await runTurn(service, reasoningEffort: "high")
            guard case .finished? = second.last else {
                XCTFail("expected second turn to succeed for \(body)")
                continue
            }
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 1, "latched model must not pay 400+retry on turn 2: \(body)")
            XCTAssertNil(StatefulRefusalURLProtocol.receivedBodies[0]["reasoning_effort"], body)
            memory.reset()
            CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
        }
    }

    func testRound7MultiErrorProbeAndTurnDoNotClearOrMissRealFieldRefusal() async {
        StatefulRefusalURLProtocol.handler = { req in
            var detail: [[String: Any]] = []
            if let mt = req["max_tokens"] as? Int, mt < 16 {
                detail.append([
                    "type": "greater_than_equal",
                    "loc": ["body", "max_tokens"],
                    "msg": "Input should be greater than or equal to 16",
                    "input": mt
                ])
            }
            if req["reasoning_effort"] != nil {
                detail.append([
                    "type": "extra_forbidden",
                    "loc": ["body", "reasoning_effort"],
                    "msg": "Extra inputs are not permitted",
                    "input": req["reasoning_effort"] ?? "high"
                ])
            }
            if !detail.isEmpty {
                return (422, (try? JSONSerialization.data(withJSONObject: ["detail": detail])) ?? Data())
            }
            return (200, StatefulRefusalURLProtocol.sseOK)
        }
        let host = "r7-multi-\(UUID().uuidString).test"
        let providerId = "r7-multi-\(UUID().uuidString)"
        let memory = CloudReasoningMemory()
        memory.declineReasoningEffort(endpoint: endpoint(host: host), model: "m")
        CloudReasoningPolicy.recordRefusal(model: "m", providerId: providerId)

        let service = makeService(host: host, memory: memory, providerId: providerId)
        let outcome = await service.probeReasoningLadder(model: "m")
        XCTAssertEqual(outcome, .refused)
        CloudReasoningPolicy.applyProbeOutcome(
            outcome,
            model: "m",
            providerId: providerId,
            endpoint: endpoint(host: host),
            memory: memory
        )
        XCTAssertTrue(CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"))
        XCTAssertFalse(memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"))

        // Chat turn with max_tokens >= 16 and reasoning_effort sent: server
        // returns extra_forbidden alone -> streamTurn retries without the
        // field and latches.
        memory.reset()
        CloudReasoningPolicy.clearRefusals(forProviderId: providerId)
        var events: [CloudTurnEvent] = []
        for await event in service.streamTurn(
            model: "m",
            messages: [CloudChatMessage(role: "user", content: "hi")],
            params: CloudChatGenerationParams(maxTokens: 64, reasoningEffort: "high"),
            tools: nil,
            receipt: nil
        ) {
            events.append(event)
        }
        guard case .finished? = events.last else {
            XCTFail("expected chat turn to recover without reasoning_effort")
            return
        }
        XCTAssertFalse(memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"))
        XCTAssertTrue(CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"))
        memory.reset()
        CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
    }

    func testRound7FixedTemperatureStatefulRecoveryAcrossAllNewShapes() async {
        // Server fixes temperature at 1; omitting temperature falls back to a
        // rejected default (0.7). Only sending temperature: 1 succeeds.
        let fixedBodies = [
            "Invalid value for temperature: 0.6. Only 1 is allowed.",
            "Invalid temperature: 0.6. Must be 1.",
            "Invalid value for temperature: 0.6. Expected: 1.",
            "Unsupported value: '0.6' for temperature. Only 1 is allowed.",
            "temperature: 0.6 is invalid. Expected 1.",
            "temperature can only be 1",
            "temperature must only be 1",
            "temperature is required to be 1"
        ]
        for message in fixedBodies {
            StatefulRefusalURLProtocol.receivedBodies = []
            StatefulRefusalURLProtocol.handler = { req in
                if let temp = req["temperature"] as? Double, temp == 1 {
                    return (200, StatefulRefusalURLProtocol.sseOK)
                }
                let envelope: [String: Any] = [
                    "error": ["message": message, "param": "temperature", "code": "invalid_value"]
                ]
                return (400, (try? JSONSerialization.data(withJSONObject: envelope)) ?? Data())
            }
            let host = "r7-temp-\(UUID().uuidString).test"
            let providerId = "r7-temp-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, memory: memory, providerId: providerId)
            let events = await runTurn(service, temperature: 0.6)
            guard case .finished? = events.last else {
                XCTFail("expected fixed-temperature recovery for \(message), got \(String(describing: events.last))")
                continue
            }
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 2, message)
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies[0]["temperature"] as? Double, 0.6, message)
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies[1]["temperature"] as? Double, 1, message)
            memory.reset()
            CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
        }

        // Cross-field contamination guard: `Invalid value for temperature.
        // top-p must be 0.95.` must NEVER set temperature to 0.95 (nor 4096 /
        // 8192 / 0 from the other fields). Sentence 1 states no fixed value
        // for temperature and sentence 2 belongs to another field, so the
        // retry omits `temperature` rather than sending the other field's
        // number.
        let crossFieldBodies: [(String, Double)] = [
            ("Invalid value for temperature. top-p must be 0.95.", 0.95),
            ("Invalid value for temperature. top p must be 0.95.", 0.95),
            ("Invalid value for temperature. max tokens must be 4096.", 4096),
            ("Invalid value for temperature. max completion tokens must be 8192.", 8192),
            ("Invalid value for temperature. presence penalty must be 0.", 0)
        ]
        for (body, forbiddenValue) in crossFieldBodies {
            XCTAssertNil(
                OpenAICloudChatService.temperatureRetryValue(for: body, sentValue: 0.6),
                "must not extract another field's value: \(body)"
            )
            StatefulRefusalURLProtocol.receivedBodies = []
            StatefulRefusalURLProtocol.handler = { req in
                // Server rejects temperature 0.6 (and would reject the other
                // field's value if it were sent as temperature), accepts omission.
                if let temp = req["temperature"] as? Double, temp != 0.6 {
                    return (400, Data(#"{"error":{"message":"temperature rejected","param":"temperature"}}"#.utf8))
                }
                if req["temperature"] != nil {
                    let envelope: [String: Any] = [
                        "error": ["message": body, "param": "temperature", "code": "invalid_value"]
                    ]
                    return (400, (try? JSONSerialization.data(withJSONObject: envelope)) ?? Data())
                }
                return (200, StatefulRefusalURLProtocol.sseOK)
            }
            let host = "r7-crossfield-\(UUID().uuidString).test"
            let service = makeService(host: host, memory: CloudReasoningMemory(), providerId: "r7-crossfield")
            let events = await runTurn(service, temperature: 0.6)
            guard case .finished? = events.last else {
                XCTFail("expected cross-field omission recovery to finish for \(body), got \(String(describing: events.last))")
                continue
            }
            let sentTemps = StatefulRefusalURLProtocol.receivedBodies.map { $0["temperature"] as? Double }
            XCTAssertEqual(sentTemps.count, 2, body)
            XCTAssertEqual(sentTemps[0] ?? nil, 0.6, body)
            XCTAssertNil(sentTemps[1] ?? nil, "retry must omit temperature rather than send \(forbiddenValue): \(body)")
        }
    }

    func testRound7ParamOnlyFixedValuesRecoverOnFixedServer() async {
        let cases: [(field: String, message: String, sent: Double, expected: Double)] = [
            ("temperature", "Must be 1.", 0.6, 1),
            ("temperature", "Expected: 1.", 0.6, 1),
            ("top_p", "Must be 0.95.", 0.9, 0.95),
            ("top_p", "Expected: 0.95.", 0.9, 0.95)
        ]
        for item in cases {
            StatefulRefusalURLProtocol.receivedBodies = []
            StatefulRefusalURLProtocol.handler = { req in
                let val = req[item.field] as? Double
                if val == item.expected {
                    return (200, StatefulRefusalURLProtocol.sseOK)
                }
                let envelope: [String: Any] = [
                    "error": ["message": item.message, "param": item.field, "code": "invalid_value"]
                ]
                return (400, (try? JSONSerialization.data(withJSONObject: envelope)) ?? Data())
            }
            let host = "r7-param-\(UUID().uuidString).test"
            let service = makeService(host: host, memory: CloudReasoningMemory(), providerId: "r7-param")
            var params = CloudChatGenerationParams()
            if item.field == "temperature" { params.temperature = item.sent } else { params.topP = item.sent }
            var events: [CloudTurnEvent] = []
            for await event in service.streamTurn(
                model: "m",
                messages: [CloudChatMessage(role: "user", content: "hi")],
                params: params,
                tools: nil,
                receipt: nil
            ) {
                events.append(event)
            }
            guard case .finished? = events.last else {
                XCTFail("expected param-only recovery for \(item.field) \(item.message)")
                continue
            }
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 2, item.message)
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies[1][item.field] as? Double, item.expected, item.message)
        }
    }
    func testRound8FieldRefusalsLatchOnStatefulServerAndProbeKeepsRefusal() async {
        let fieldBodies = [
            "reasoning_effort cannot be used with this model",
            "reasoning_effort must not be used with this model",
            "reasoning_effort should not be used for this model",
            "reasoning_effort cannot be enabled for this model",
            "reasoning_effort cannot be combined with tools",
            "reasoning_effort cannot be passed to this endpoint",
            "reasoning_effort is not supported with max tokens",
            "reasoning_effort cannot be used with max_completion_tokens",
            "reasoning_effort is incompatible with max_tokens; use max_completion_tokens"
        ]
        for body in fieldBodies {
            StatefulRefusalURLProtocol.receivedBodies = []
            StatefulRefusalURLProtocol.handler = { req in
                if req["reasoning_effort"] != nil {
                    let envelope: [String: Any] = [
                        "error": ["message": body, "param": "reasoning_effort", "code": "invalid_request_error"]
                    ]
                    return (400, (try? JSONSerialization.data(withJSONObject: envelope)) ?? Data())
                }
                return (200, StatefulRefusalURLProtocol.sseOK)
            }
            let host = "r8-fld-\(UUID().uuidString).test"
            let providerId = "r8-fld-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, memory: memory, providerId: providerId)

            let first = await runTurn(service, reasoningEffort: "high")
            guard case .finished? = first.last else {
                XCTFail("expected field-less retry to succeed for \(body)")
                continue
            }
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 2, body)
            XCTAssertFalse(memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"), body)
            XCTAssertTrue(CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"), body)

            // Second turn must NOT pay 400 + retry: the latch holds.
            StatefulRefusalURLProtocol.receivedBodies = []
            let second = await runTurn(service, reasoningEffort: "high")
            guard case .finished? = second.last else {
                XCTFail("expected latched second turn to succeed for \(body)")
                continue
            }
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 1, "latched model must not pay 400+retry on turn 2: \(body)")
            XCTAssertNil(StatefulRefusalURLProtocol.receivedBodies[0]["reasoning_effort"], body)

            // Probe with pre-existing refusal + process latch must NOT clear them.
            let outcome = await service.probeReasoningLadder(model: "m")
            XCTAssertEqual(outcome, .refused, body)
            CloudReasoningPolicy.applyProbeOutcome(
                outcome,
                model: "m",
                providerId: providerId,
                endpoint: endpoint(host: host),
                memory: memory
            )
            XCTAssertTrue(CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"), body)
            XCTAssertFalse(memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"), body)

            memory.reset()
            CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
        }
    }

    func testRound8ValueRefusalsNeverLatchProcessOrDurableOnStatefulServer() async {
        let cases: [(sent: String, body: String)] = [
            ("turbo", "reasoning_effort turbo is not supported"),
            ("ultra", "reasoning_effort value is invalid: ultra"),
            ("ultra", "reasoning_effort: ultra is not supported"),
            ("high", "reasoning_effort does not accept 'high'")
        ]
        for item in cases {
            StatefulRefusalURLProtocol.receivedBodies = []
            StatefulRefusalURLProtocol.handler = { req in
                if let effort = req["reasoning_effort"] as? String {
                    if ["low", "medium", "high"].contains(effort), effort != item.sent {
                        return (200, StatefulRefusalURLProtocol.sseOK)
                    }
                    let envelope: [String: Any] = [
                        "error": ["message": item.body, "param": "reasoning_effort", "code": "invalid_value"]
                    ]
                    return (400, (try? JSONSerialization.data(withJSONObject: envelope)) ?? Data())
                }
                return (200, StatefulRefusalURLProtocol.sseOK)
            }
            let host = "r8-val-\(UUID().uuidString).test"
            let providerId = "r8-val-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, memory: memory, providerId: providerId)
            let events = await runTurn(service, reasoningEffort: item.sent)
            guard case .finished? = events.last else {
                XCTFail("expected recovery for \(item.body), got \(String(describing: events.last))")
                continue
            }
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 2, item.body)
            XCTAssertTrue(memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"), item.body)
            XCTAssertFalse(CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"), item.body)

            StatefulRefusalURLProtocol.receivedBodies = []
            let second = await runTurn(service, reasoningEffort: "low")
            guard case .finished? = second.last else {
                XCTFail("expected subsequent turn to succeed for \(item.body)")
                continue
            }
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 1, item.body)
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies[0]["reasoning_effort"] as? String, "low", item.body)
            memory.reset()
            CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
        }
    }

    func testRound8FixedSamplingSemicolonDetailArrayAndRangeBounds() async {
        let fixedMessages = [
            "Invalid value for temperature: 0.6; must be 1",
            "Invalid value for temperature: 0.6; Only 1 is allowed",
            "temperature: 0.6 is invalid; expected 1"
        ]
        for message in fixedMessages {
            StatefulRefusalURLProtocol.receivedBodies = []
            StatefulRefusalURLProtocol.handler = { req in
                if let temp = req["temperature"] as? Double, temp == 1 {
                    return (200, StatefulRefusalURLProtocol.sseOK)
                }
                let envelope: [String: Any] = [
                    "error": ["message": message, "param": "temperature", "code": "invalid_value"]
                ]
                return (400, (try? JSONSerialization.data(withJSONObject: envelope)) ?? Data())
            }
            let host = "r8-temp-\(UUID().uuidString).test"
            let service = makeService(host: host, memory: CloudReasoningMemory(), providerId: "r8-temp")
            let events = await runTurn(service, temperature: 0.6)
            guard case .finished? = events.last else {
                XCTFail("expected fixed-temperature recovery for \(message), got \(String(describing: events.last))")
                continue
            }
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 2, message)
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies[0]["temperature"] as? Double, 0.6, message)
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies[1]["temperature"] as? Double, 1, message)
        }

        // Multi-error Pydantic detail[] items for the same field joined with "; ".
        let detailBody = #"{"detail":[{"type":"value_error","loc":["body","temperature"],"msg":"Invalid value for temperature: 0.6","input":0.6},{"type":"value_error","loc":["body","temperature"],"msg":"Must be 1","input":0.6}]}"#
        StatefulRefusalURLProtocol.receivedBodies = []
        StatefulRefusalURLProtocol.handler = { req in
            if let temp = req["temperature"] as? Double, temp == 1 {
                return (200, StatefulRefusalURLProtocol.sseOK)
            }
            return (422, Data(detailBody.utf8))
        }
        let detailService = makeService(
            host: "r8-detail-\(UUID().uuidString).test",
            memory: CloudReasoningMemory(),
            providerId: "r8-detail"
        )
        let detailEvents = await runTurn(detailService, temperature: 0.6)
        guard case .finished? = detailEvents.last else {
            XCTFail("expected detail[] fixed-temperature recovery, got \(String(describing: detailEvents.last))")
            return
        }
        XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 2)
        XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies[1]["temperature"] as? Double, 1)

        // Range bounds including `..=` and Unicode inequalities never yield a fixed value.
        for bound in [
            "temperature must be 0..=2",
            "temperature must be 0..=1",
            "temperature must be 0 ≤ temperature ≤ 2",
            "temperature must be 0 <= temperature <= 2",
            "temperature must be >= 0.5 and <= 2",
            "temperature must be 0...2"
        ] {
            XCTAssertNil(
                OpenAICloudChatService.temperatureRetryValue(for: bound, sentValue: 0.6),
                "range bound must not yield fixed value: \(bound)"
            )
            XCTAssertTrue(
                OpenAICloudChatService.shouldRetryWithAdjustedTemperature(status: 400, body: bound, sentTemperature: 0.6),
                "range bound still earns one omit-retry: \(bound)"
            )
        }
    }
    // MARK: - Round 9 refusal and sampling coverage

    private static let round9FieldBodies = [
        "reasoning_effort does not support streaming",
        "reasoning_effort does not support tools",
        "reasoning_effort does not support response_format",
        "reasoning_effort does not support prompt_cache_key",
        "reasoning_effort does not support thinking_budget",
        "reasoning_effort does not accept streaming",
        "reasoning_effort does not accept tools",
        "this model does not support reasoning_effort when streaming",
        "this model does not support reasoning_effort when tools are enabled",
        "this model does not support reasoning_effort if streaming is enabled",
        "this model does not support reasoning_effort during streaming",
        "this model does not accept reasoning_effort when streaming",
        "reasoning_effort is not supported with max thinking tokens",
        "reasoning_effort cannot be used with max thinking tokens",
        "reasoning_effort is not supported for max thinking tokens",
        "reasoning_effort is incompatible with thinking_budget",
        "reasoning_effort is incompatible with budget_tokens",
        "reasoning_effort is incompatible with thinking.budget_tokens",
        "reasoning_effort cannot be disabled",
        "reasoning_effort cannot be disabled for this model",
        "reasoning_effort cannot be disabled on this endpoint"
    ]

    private static let round9ValueBodies = [
        "reasoning_effort is invalid. Value: 'high'.",
        "reasoning_effort is invalid. Input: 'high'.",
        "reasoning_effort is invalid. Input value: 'high'.",
        "reasoning_effort is invalid. Given: 'high'.",
        "reasoning_effort is invalid. Provided: 'high'.",
        "reasoning_effort is invalid. Actual: 'high'.",
        "reasoning_effort is invalid. Found: 'high'.",
        "reasoning_effort is invalid. Sent: 'high'.",
        "reasoning_effort is invalid. Passed: 'high'.",
        "reasoning_effort is invalid. Supplied: 'high'.",
        "reasoning_effort is invalid, but got 'high'",
        "reasoning_effort is invalid, but received 'high'",
        "reasoning_effort is invalid, but value was 'high'",
        "reasoning_effort is invalid, but value is 'high'",
        "reasoning_effort is invalid, but was 'high'",
        "reasoning_effort is invalid, but is 'high'",
        "reasoning_effort is invalid, but found 'high'",
        "reasoning_effort is not supported, value was 'high'",
        "reasoning_effort is not supported, value is 'high'",
        "reasoning_effort is not supported, actual: 'high'",
        "reasoning_effort is not supported, provided: 'high'",
        "reasoning_effort is not supported, given: 'high'",
        "reasoning_effort is not supported, supplied: 'high'",
        "reasoning_effort is not supported, passed: 'high'",
        "reasoning_effort is not supported, sent: 'high'",
        "reasoning_effort is not supported, found: 'high'",
        "reasoning_effort is not supported instead of 'high'",
        "reasoning_effort is not supported rather than 'high'",
        "reasoning_effort is invalid instead of 'high'",
        "reasoning_effort is invalid rather than 'high'",
        "reasoning_effort is not supported when set to 'high'",
        "reasoning_effort is not supported if set to 'high'",
        "reasoning_effort is not supported when 'high'",
        "reasoning_effort is not supported if 'high'",
        "reasoning_effort is invalid when set to 'high'",
        "reasoning_effort is invalid if set to 'high'",
        "reasoning_effort is invalid when 'high'",
        "reasoning_effort is invalid if 'high'",
        "reasoning_effort is not supported for input 'high'",
        "reasoning_effort is not supported for input value 'high'",
        "reasoning_effort is not supported for input_value 'high'",
        "reasoning_effort is invalid for input 'high'",
        "reasoning_effort does not support the value 'high'",
        "reasoning_effort does not support this value 'high'",
        "reasoning_effort does not support the given value 'high'",
        "reasoning_effort does not support the provided value 'high'",
        "reasoning_effort does not support the specified value 'high'",
        "reasoning_effort does not support the requested value 'high'",
        "reasoning_effort does not support the input value 'high'",
        "reasoning_effort does not accept the value 'high'",
        "reasoning_effort does not accept this value 'high'",
        "reasoning_effort does not accept the given value 'high'",
        "this model does not support reasoning_effort value 'high'",
        "this model does not support reasoning_effort value: 'high'",
        "this model does not support reasoning_effort value='high'",
        "this model does not support reasoning_effort value = 'high'",
        "this model does not support reasoning_effort the value 'high'",
        "this model does not support reasoning_effort this value 'high'",
        "this model does not support reasoning_effort the given value 'high'",
        "this model does not accept reasoning_effort value 'high'",
        "reasoning_effort: 'high' is not an allowed value",
        "reasoning_effort: 'high' is not an accepted value",
        "reasoning_effort: 'high' is not a recognized value",
        "reasoning_effort: 'high' is not a known value",
        "reasoning_effort: 'high' is not in ['low', 'medium']",
        "reasoning_effort: 'high' is not in ('low', 'medium')",
        "reasoning_effort: 'high' is not in low, medium",
        "'high' not in ['low', 'medium'] for reasoning_effort",
        "reasoning_effort: invalid 'high'",
        "reasoning_effort: unsupported 'high'",
        "reasoning_effort: unknown 'high'",
        "reasoning_effort: unrecognized 'high'",
        "unknown reasoning_effort 'high'",
        "unknown value 'high' for reasoning_effort",
        "default is not supported for reasoning_effort",
        "default is invalid for reasoning_effort",
        "fast is not supported for reasoning_effort",
        "standard is invalid for reasoning_effort"
    ]

    func testRound9FieldLevelRefusalsLatchOnceAndProbeRefuses() async {
        for body in Self.round9FieldBodies {
            StatefulRefusalURLProtocol.receivedBodies = []
            // Stateful field-refusing server: refuses `reasoning_effort` for
            // EVERY value, accepts omission.
            StatefulRefusalURLProtocol.handler = { req in
                if req["reasoning_effort"] != nil {
                    let envelope: [String: Any] = [
                        "error": ["message": body, "param": "reasoning_effort", "code": "invalid_request_error"]
                    ]
                    let data = (try? JSONSerialization.data(withJSONObject: envelope)) ?? Data(body.utf8)
                    return (400, data)
                }
                return (200, StatefulRefusalURLProtocol.sseOK)
            }
            let host = "r9-field-\(UUID().uuidString).test"
            let providerId = "r9-field-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, memory: memory, providerId: providerId)

            let events1 = await runTurn(service, reasoningEffort: "high")
            guard case .finished? = events1.last else {
                XCTFail("expected field-refusal recovery on turn 1: \(body)")
                continue
            }
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 2, body)
            XCTAssertFalse(
                memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"),
                "process latch must close on field refusal: \(body)"
            )
            XCTAssertTrue(
                CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"),
                "durable refusal must be written: \(body)"
            )

            // Turn 2 sends NO reasoning_effort (1 request).
            StatefulRefusalURLProtocol.receivedBodies = []
            let events2 = await runTurn(service, reasoningEffort: "high")
            guard case .finished? = events2.last else {
                XCTFail("expected turn 2 to succeed without reasoning_effort: \(body)")
                continue
            }
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 1, body)
            XCTAssertNil(StatefulRefusalURLProtocol.receivedBodies[0]["reasoning_effort"], body)

            // Probe with a pre-existing durable refusal + process latch in place:
            // must return `.refused` and KEEP both latches (never `.accepted`).
            memory.declineReasoningEffort(endpoint: endpoint(host: host), model: "m")
            CloudReasoningPolicy.recordRefusal(model: "m", providerId: providerId)
            let outcome = await service.probeReasoningLadder(model: "m")
            XCTAssertEqual(outcome, .refused, "probe must refuse field-level body: \(body)")
            CloudReasoningPolicy.applyProbeOutcome(
                outcome,
                model: "m",
                providerId: providerId,
                endpoint: endpoint(host: host),
                memory: memory
            )
            XCTAssertFalse(
                memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"),
                "probe must not release process latch: \(body)"
            )
            XCTAssertTrue(
                CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"),
                "probe must not clear durable refusal: \(body)"
            )
            memory.reset()
            CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
        }
    }

    func testRound9ValueLevelRefusalsNeverLatchAndProbeNeverRefuses() async {
        for body in Self.round9ValueBodies {
            // Pure classifier checks first.
            XCTAssertTrue(CloudReasoningProbe.refusalIsAboutTheValue(body), "value-level: \(body)")
            XCTAssertFalse(OpenAICloudChatService.recordsReasoningRefusal(body: body), "must never latch: \(body)")

            // Stateful server: accepts low/medium/high, refuses ONLY high (sent high).
            StatefulRefusalURLProtocol.receivedBodies = []
            StatefulRefusalURLProtocol.handler = { req in
                if let effort = req["reasoning_effort"] as? String {
                    if effort == "high" {
                        let envelope: [String: Any] = [
                            "error": ["message": body, "param": "reasoning_effort", "code": "invalid_value"]
                        ]
                        let data = (try? JSONSerialization.data(withJSONObject: envelope)) ?? Data(body.utf8)
                        return (400, data)
                    }
                    if ["low", "medium"].contains(effort) {
                        return (200, StatefulRefusalURLProtocol.sseOK)
                    }
                }
                return (200, StatefulRefusalURLProtocol.sseOK)
            }
            let host = "r9-val-\(UUID().uuidString).test"
            let providerId = "r9-val-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, memory: memory, providerId: providerId)

            let events = await runTurn(service, reasoningEffort: "high")
            guard case .finished? = events.last else {
                XCTFail("expected value-refusal recovery: \(body)")
                continue
            }
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 2, body)
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies[0]["reasoning_effort"] as? String, "high", body)
            XCTAssertTrue(
                memory.acceptsReasoningEffort(endpoint: endpoint(host: host), model: "m"),
                "process latch must stay open: \(body)"
            )
            XCTAssertFalse(
                CloudReasoningPolicy.refusedModels(forProviderId: providerId).contains("m"),
                "durable refusal must never be written: \(body)"
            )

            // Subsequent turn with `low` succeeds in ONE request.
            StatefulRefusalURLProtocol.receivedBodies = []
            let second = await runTurn(service, reasoningEffort: "low")
            guard case .finished? = second.last else {
                XCTFail("expected subsequent low turn to succeed: \(body)")
                continue
            }
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 1, body)
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies[0]["reasoning_effort"] as? String, "low", body)

            // Probe on a fresh model: must NOT return `.refused` or write any refusal.
            let probeProvider = "r9-probe-\(UUID().uuidString)"
            let probeMemory = CloudReasoningMemory()
            let probeHost = "r9-probe-\(UUID().uuidString).test"
            let probeService = makeService(host: probeHost, memory: probeMemory, providerId: probeProvider)
            StatefulRefusalURLProtocol.handler = { _ in
                let envelope: [String: Any] = [
                    "error": ["message": body, "param": "reasoning_effort", "code": "invalid_value"]
                ]
                let data = (try? JSONSerialization.data(withJSONObject: envelope)) ?? Data(body.utf8)
                return (400, data)
            }
            let outcome = await probeService.probeReasoningLadder(model: "m")
            XCTAssertNotEqual(outcome, .refused, "probe must never refuse value-level body: \(body)")
            CloudReasoningPolicy.applyProbeOutcome(
                outcome,
                model: "m",
                providerId: probeProvider,
                endpoint: endpoint(host: probeHost),
                memory: probeMemory
            )
            XCTAssertTrue(
                probeMemory.acceptsReasoningEffort(endpoint: endpoint(host: probeHost), model: "m"),
                "probe outcome must keep process latch open: \(body)"
            )
            XCTAssertFalse(
                CloudReasoningPolicy.refusedModels(forProviderId: probeProvider).contains("m"),
                "probe outcome must not write durable refusal: \(body)"
            )
            memory.reset()
            probeMemory.reset()
            CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
            CloudReasoningPolicy.clearProviderState(forProviderId: probeProvider)
        }
    }

    func testRound9RejectedValuesNeverPoisonParsedLadders() {
        let bases = [
            "reasoning_effort is not supported, value: turbo.",
            "reasoning_effort is not supported, value=turbo.",
            "reasoning_effort is not supported, actual: turbo.",
            "reasoning_effort is not supported, value was turbo.",
            "reasoning_effort is not supported when set to turbo.",
            "reasoning_effort is invalid, but value was turbo.",
            "reasoning_effort does not support the value 'turbo'.",
            "this model does not support reasoning_effort value=turbo.",
            "reasoning_effort: 'turbo' is not an allowed value.",
            "reasoning_effort: 'turbo' is not in ['low', 'medium', 'turbo'].",
            "reasoning_effort: invalid 'turbo'.",
            "unknown reasoning_effort 'turbo'."
        ]
        for base in bases {
            let body = base + " Supported values are: low, medium, turbo."
            XCTAssertTrue(CloudReasoningProbe.refusalIsAboutTheValue(body), body)
            XCTAssertEqual(CloudReasoningProbe.ladder(fromRefusalBody: body), ["low", "medium"], body)
            XCTAssertEqual(CloudReasoningProbe.acceptedEfforts(fromRefusalBody: body), ["low", "medium"], body)
        }
    }

    func testRound9SamplingSymbolicBoundsListsAndExpectedEquals() async {
        // Symbolic bounds and multi-value lists retry ONCE with temperature omitted.
        let omitBodies = [
            "temperature <= 1",
            "temperature ≤ 1",
            "temperature < 1",
            "temperature >= 0.5",
            "temperature must be 1 or 2",
            "temperature must be 0.7 or 0.6"
        ]
        for body in omitBodies {
            XCTAssertTrue(
                OpenAICloudChatService.shouldRetryWithAdjustedTemperature(status: 400, body: body, sentTemperature: 0.6),
                "must retry once: \(body)"
            )
            XCTAssertNil(
                OpenAICloudChatService.temperatureRetryValue(for: body, sentValue: 0.6),
                "must omit rather than pick a bound/list endpoint: \(body)"
            )

            StatefulRefusalURLProtocol.receivedBodies = []
            StatefulRefusalURLProtocol.handler = { req in
                if req["temperature"] != nil {
                    let envelope: [String: Any] = [
                        "error": ["message": body, "param": "temperature", "code": "invalid_value"]
                    ]
                    let data = (try? JSONSerialization.data(withJSONObject: envelope)) ?? Data(body.utf8)
                    return (400, data)
                }
                return (200, StatefulRefusalURLProtocol.sseOK)
            }
            let host = "r9-samp-\(UUID().uuidString).test"
            let providerId = "r9-samp-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, memory: memory, providerId: providerId)
            let events = await runTurn(service, temperature: 0.6)
            guard case .finished? = events.last else {
                XCTFail("expected omit-temperature recovery for \(body)")
                continue
            }
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 2, body)
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies[0]["temperature"] as? Double, 0.6, body)
            XCTAssertNil(StatefulRefusalURLProtocol.receivedBodies[1]["temperature"], body)
            memory.reset()
            CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
        }

        // `expected=1` / `expected = 1` on a fixed-at-1 server recovers with 1.
        for body in ["temperature expected=1", "temperature expected = 1"] {
            XCTAssertEqual(
                OpenAICloudChatService.temperatureRetryValue(for: body, sentValue: 0.6),
                1,
                body
            )
            StatefulRefusalURLProtocol.receivedBodies = []
            StatefulRefusalURLProtocol.handler = { req in
                if (req["temperature"] as? Double) == 1 {
                    return (200, StatefulRefusalURLProtocol.sseOK)
                }
                let envelope: [String: Any] = [
                    "error": ["message": body, "param": "temperature", "code": "invalid_value"]
                ]
                let data = (try? JSONSerialization.data(withJSONObject: envelope)) ?? Data(body.utf8)
                return (400, data)
            }
            let host = "r9-exp-\(UUID().uuidString).test"
            let providerId = "r9-exp-\(UUID().uuidString)"
            let memory = CloudReasoningMemory()
            let service = makeService(host: host, memory: memory, providerId: providerId)
            let events = await runTurn(service, temperature: 0.6)
            guard case .finished? = events.last else {
                XCTFail("expected fixed-at-1 recovery for \(body)")
                continue
            }
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies.count, 2, body)
            XCTAssertEqual(StatefulRefusalURLProtocol.receivedBodies[1]["temperature"] as? Double, 1, body)
            memory.reset()
            CloudReasoningPolicy.clearProviderState(forProviderId: providerId)
        }
    }

}
