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
        XCTAssertEqual(CloudReasoningVocabulary.displayName(for: "xhigh"), "Xhigh")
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

    // MARK: - Session persistence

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
}
