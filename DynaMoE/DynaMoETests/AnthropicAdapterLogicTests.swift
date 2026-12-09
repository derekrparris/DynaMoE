//
//  AnthropicAdapterLogicTests.swift
//  DynaMoE
//
//  Pure-logic coverage for the Anthropic adapter's protocol mapping: request
//  decoding (string + block content, system field, tools, thinking config),
//  message splitting, tool declarations, finish-reason mapping, and stable
//  session keys.
//

import XCTest
import HTTPTypes
@testable import DynaMoE

final class AnthropicAdapterLogicTests: XCTestCase {

    private func decodeRequest(_ json: String) throws -> AnthropicMessagesRequest {
        let decoder = JSONDecoder()
        return try decoder.decode(AnthropicMessagesRequest.self, from: Data(json.utf8))
    }

    // MARK: - Request decoding

    func testDecodesMinimalRequestWithStringContent() throws {
        let request = try decodeRequest("""
        {"model":"m","max_tokens":100,"messages":[{"role":"user","content":"hi"}]}
        """)
        XCTAssertEqual(request.messages.count, 1)
        XCTAssertEqual(request.messages[0].contentText, "hi")
        XCTAssertEqual(request.maxTokens, 100)
        XCTAssertEqual(request.stream, nil)
        XCTAssertEqual(request.systemText, nil)
    }

    func testDecodesSystemAsBareStringAndBlockArray() throws {
        let stringForm = try decodeRequest("""
        {"max_tokens":10,"system":"be terse","messages":[{"role":"user","content":"hi"}]}
        """)
        XCTAssertEqual(stringForm.systemText, "be terse")

        let blockForm = try decodeRequest("""
        {"max_tokens":10,"system":[{"type":"text","text":"part one"},{"type":"text","text":"part two"}],"messages":[{"role":"user","content":"hi"}]}
        """)
        XCTAssertEqual(blockForm.systemText, "part one\n\npart two")
    }

    func testDecodesMultipartContentBlocks() throws {
        let request = try decodeRequest("""
        {"max_tokens":10,"messages":[{"role":"user","content":[{"type":"text","text":"part one"},{"type":"text","text":"part two"}]}]}
        """)
        XCTAssertEqual(request.messages[0].contentText, "part one\npart two")
    }

    func testDecodesToolUseAndToolResultBlocks() throws {
        let request = try decodeRequest("""
        {"max_tokens":10,"messages":[
            {"role":"assistant","content":[
                {"type":"text","text":"I'll run that."},
                {"type":"tool_use","id":"toolu_1","name":"shell_run","input":{"cmd":"make test"}}
            ]},
            {"role":"user","content":[
                {"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"text","text":"all green"}]}
            ]}
        ]}
        """)
        XCTAssertEqual(request.messages[0].contentText, "I'll run that.")
        let use = try XCTUnwrap(request.messages[0].toolUses?.first)
        XCTAssertEqual(use.name, "shell_run")
        XCTAssertEqual(use.id, "toolu_1")
        XCTAssertTrue(use.inputJSON?.contains("make test") == true)
        let result = try XCTUnwrap(request.messages[1].toolResults?.first)
        XCTAssertEqual(result.toolUseId, "toolu_1")
        XCTAssertEqual(result.content, "all green")
    }

    func testDecodesSamplerAndStreamExtras() throws {
        let request = try decodeRequest("""
        {"max_tokens":123,"temperature":0.3,"top_p":0.8,"top_k":40,"stop_sequences":["END"],"stream":true,"messages":[{"role":"user","content":"hi"}]}
        """)
        XCTAssertEqual(request.maxTokens, 123)
        XCTAssertEqual(request.temperature ?? -1, 0.3, accuracy: 0.0001)
        XCTAssertEqual(request.topP ?? -1, 0.8, accuracy: 0.0001)
        XCTAssertEqual(request.topK, 40)
        XCTAssertEqual(request.stopSequences, ["END"])
        XCTAssertEqual(request.stream, true)
    }

    func testDecodesToolSchemasAndThinkingConfig() throws {
        let request = try decodeRequest("""
        {"max_tokens":10,"thinking":{"type":"enabled","budget_tokens":2048},"tool_choice":{"type":"auto"},"tools":[{"name":"get_weather","description":"Get weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}],"messages":[{"role":"user","content":"hi"}]}
        """)
        XCTAssertEqual(request.tools?.count, 1)
        XCTAssertEqual(request.tools?[0].name, "get_weather")
        let schemaJSON = try String(data: XCTUnwrap(request.tools?[0].inputSchemaData), encoding: .utf8)
        XCTAssertTrue(schemaJSON?.contains("\"city\"") == true, "schema must embed parameter names")
        XCTAssertEqual(request.thinking?.type, "enabled")
        XCTAssertEqual(request.thinking?.budgetTokens, 2048)
        XCTAssertEqual(request.toolChoiceType, "auto")
    }

    // MARK: - Message splitting

    func testSingleTurnPassesUserTextThroughVerbatim() throws {
        let messages = [
            AnthropicMessagesRequest.Message(role: "user", contentText: "what is 2+2", toolUses: nil, toolResults: nil),
        ]
        let turns = try AnthropicAdapter.splitMessages(messages).turns
        XCTAssertEqual(turns.count, 1)
        XCTAssertEqual(turns[0].role, .user)
        XCTAssertEqual(turns[0].text, "what is 2+2")
    }

    func testToolContinuationRendersAsTranscript() throws {
        let request = try decodeRequest("""
        {"max_tokens":10,"messages":[
            {"role":"user","content":"run the tests"},
            {"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"shell_run","input":{"cmd":"make test"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"all green"}]}
        ]}
        """)
        // The DEFAULT arm: the label is the id the result arrived with, which is
        // what every family but one has always rendered. Resolving it to a name
        // is a per-family decision (`namesToolResults`), not a protocol rule, so
        // this is the arm a replayed Qwen/Ling/Gemma/Spark/DeepSeek/Nanbeige
        // conversation takes.
        let turns = try AnthropicAdapter.splitMessages(request.messages).turns
        XCTAssertEqual(turns.map(\.role), [.user, .assistant, .user], "roles must stay native, not flattened into one user block")
        XCTAssertEqual(turns[0].text, "run the tests")
        XCTAssertTrue(turns[1].text.contains("shell_run"))
        XCTAssertTrue(turns[1].text.contains("make test"))
        XCTAssertEqual(turns[2].kind, .toolResult(name: "toolu_1"))
        XCTAssertTrue(turns[2].text.contains("Tool result (toolu_1)"))
        XCTAssertTrue(turns[2].text.contains("all green"))

        // The arm Inkling 2 takes: its tool message header is the TOOL'S NAME, so
        // the id is resolved against the assistant turn's `tool_use` block -- and
        // the payload travels BARE, because that template writes the name itself
        // (`<|message_tool|>NAME<|content_text|>`). A "Tool result (…)" wrapper
        // here would be a second copy of the name in a vocabulary the template
        // never writes, and it is what the in-app path does not send either.
        let named = try AnthropicAdapter.splitMessages(
            request.messages, namesToolResults: true
        ).turns
        XCTAssertEqual(named[2].kind, .toolResult(name: "shell_run"))
        XCTAssertEqual(named[2].text, "all green")
        XCTAssertFalse(named[2].text.contains("Tool result ("))
        // Both arms keep the result's payload and the turn's shape; only the
        // label differs, which is what makes the flag safe to leave off.
        XCTAssertEqual(
            named.map(\.role), turns.map(\.role),
            "the flag changed the transcript's shape, not just its label"
        )
    }

    func testRejectsEmptyMessagesAndInvalidRoles() {
        XCTAssertThrowsError(try AnthropicAdapter.splitMessages([]))
        let invalid = [AnthropicMessagesRequest.Message(role: "system", contentText: "no", toolUses: nil, toolResults: nil)]
        XCTAssertThrowsError(try AnthropicAdapter.splitMessages(invalid))
    }

    // MARK: - Response prefills

    func testRejectsAResponsePrefill() throws {
        // Anthropic reads a trailing assistant message as "continue this text".
        // The engine generates a whole assistant turn from its own prompt prefix
        // and the server reports only what was generated, so the request is
        // rejected instead of being silently answered a second time.
        let prefilled = try decodeRequest("""
        {"max_tokens":10,"messages":[
            {"role":"user","content":"list the files as json"},
            {"role":"assistant","content":"["}
        ]}
        """)
        do {
            _ = try AnthropicAdapter.splitMessages(prefilled.messages)
            XCTFail("a request ending in assistant text must be rejected")
        } catch let error as ServerAPIError {
            XCTAssertEqual(error.status, .badRequest)
            XCTAssertEqual(error.wireType, .invalidRequest)
            XCTAssertTrue(error.message.contains("prefill"), error.message)
        }

        // A reasoning block is the same prefill in another shape.
        let reasoningPrefill = try decodeRequest("""
        {"max_tokens":10,"messages":[
            {"role":"user","content":"go"},
            {"role":"assistant","content":[{"type":"thinking","thinking":"let me think"}]}
        ]}
        """)
        XCTAssertThrowsError(try AnthropicAdapter.splitMessages(reasoningPrefill.messages))
    }

    func testAcceptsATrailingAssistantTurnWithoutTextOfItsOwn() throws {
        // A trailing assistant turn carrying only tool calls is not a prefill:
        // there is no supplied text to continue, so it renders as the transcript
        // of a completed call turn.
        let request = try decodeRequest("""
        {"max_tokens":10,"messages":[
            {"role":"user","content":"go"},
            {"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"shell_run","input":{"cmd":"ls"}}]}
        ]}
        """)
        let turns = try AnthropicAdapter.splitMessages(request.messages).turns
        XCTAssertEqual(turns.map(\.role), [.user, .assistant])
        XCTAssertTrue(turns[1].text.contains("shell_run"))
    }

    // MARK: - Finish reasons

    func testFinishReasonMapping() {
        XCTAssertEqual(AnthropicAdapter.finishReasonString(.eos, hasToolCalls: false), "end_turn")
        XCTAssertEqual(AnthropicAdapter.finishReasonString(.endTag, hasToolCalls: false), "end_turn")
        XCTAssertEqual(AnthropicAdapter.finishReasonString(.stopped, hasToolCalls: false), "end_turn")
        XCTAssertEqual(AnthropicAdapter.finishReasonString(.degenerateCycle, hasToolCalls: false), "end_turn")
        XCTAssertEqual(AnthropicAdapter.finishReasonString(.lengthCapped, hasToolCalls: false), "max_tokens")
        XCTAssertEqual(AnthropicAdapter.finishReasonString(.stoppedBySequence, hasToolCalls: false), "stop_sequence")
        XCTAssertEqual(AnthropicAdapter.finishReasonString(.toolFreeze, hasToolCalls: true), "tool_use")
        XCTAssertEqual(AnthropicAdapter.finishReasonString(.eos, hasToolCalls: true), "tool_use")
    }

    // MARK: - Tool declarations

    func testToolDeclarationEmbedsSchemasAsValidJSON() throws {
        let request = try decodeRequest("""
        {"max_tokens":10,"tools":[{"name":"list_files","input_schema":{"type":"object","properties":{}}}],"messages":[{"role":"user","content":"hi"}]}
        """)
        let text = try XCTUnwrap(AnthropicAdapter.toolDeclarationText(try XCTUnwrap(request.tools)))
        XCTAssertTrue(text.contains("list_files"))
        XCTAssertTrue(text.contains("FUNCTIONS: ["))
        let jsonStart = try XCTUnwrap(text.range(of: "FUNCTIONS: "))
        let jsonText = String(text[jsonStart.upperBound...])
        let parsed = try JSONSerialization.jsonObject(with: Data(jsonText.utf8))
        XCTAssertTrue(parsed is [[String: Any]], "declaration must embed a JSON array")
    }

    func testToolDeclarationNilWithoutTools() {
        XCTAssertNil(AnthropicAdapter.toolDeclarationText([]))
    }

    func testClientToolCallEmittedPerDeclarationIsParsed() throws {
        // The declaration must teach the parser-recognized tagged markup: a
        // client-defined tool is not in the built-in catalog, so a bare-JSON
        // emission would be returned as plain text instead of tool_use.
        let request = try decodeRequest("""
        {"max_tokens":10,"tools":[{"name":"get_weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}],"messages":[{"role":"user","content":"hi"}]}
        """)
        let text = try XCTUnwrap(AnthropicAdapter.toolDeclarationText(try XCTUnwrap(request.tools)))
        XCTAssertTrue(text.contains(StreamingToolParser.qwenToolCallOpen), "declaration must teach the tagged call format")
        XCTAssertTrue(text.contains(StreamingToolParser.qwenFunctionOpen), "declaration must teach the function tag")

        let emitted = StreamingToolParser.qwenToolCallOpen
            + "<function=get_weather><parameter=city>Oslo</parameter></function>"
            + StreamingToolParser.qwenToolCallClose
        let parsed = StreamingToolParser.shared.parseStreamingToolCalls(from: emitted, format: .qwenXML)
        XCTAssertEqual(parsed.calls.count, 1, "a client tool emitted per the declaration must parse as a call")
        XCTAssertEqual(parsed.calls.first?.name, "get_weather")
        XCTAssertEqual(parsed.calls.first?.arguments["city"] as? String, "Oslo")
    }

    // MARK: - Session keys

    func testSessionKeyStableAcrossConversationTurns() throws {
        let first = try decodeRequest("""
        {"max_tokens":10,"messages":[{"role":"user","content":"turn one"}]}
        """)
        let second = try decodeRequest("""
        {"max_tokens":10,"messages":[{"role":"user","content":"turn one"},{"role":"assistant","content":"answer one"},{"role":"user","content":"turn two"}]}
        """)
        XCTAssertEqual(
            AnthropicAdapter.sessionKey(for: first.messages, model: "m"),
            AnthropicAdapter.sessionKey(for: second.messages, model: "m"),
            "appending turns must keep the session identity stable"
        )
    }

    func testSessionKeyDiffersAcrossConversationsAndModels() throws {
        let a = try decodeRequest(#"{"max_tokens":10,"messages":[{"role":"user","content":"hello"}]}"#)
        let b = try decodeRequest(#"{"max_tokens":10,"messages":[{"role":"user","content":"different"}]}"#)
        XCTAssertNotEqual(
            AnthropicAdapter.sessionKey(for: a.messages, model: "m"),
            AnthropicAdapter.sessionKey(for: b.messages, model: "m")
        )
        XCTAssertNotEqual(
            AnthropicAdapter.sessionKey(for: a.messages, model: "m1"),
            AnthropicAdapter.sessionKey(for: a.messages, model: "m2")
        )
    }

    // MARK: - Response encoding

    func testContentBlockEncodingRoundTrips() throws {
        let textData = try JSONEncoder().encode(AnthropicContentBlock.text("hello"))
        let textJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: textData) as? [String: Any])
        XCTAssertEqual(textJSON["type"] as? String, "text")
        XCTAssertEqual(textJSON["text"] as? String, "hello")

        let toolData = try JSONEncoder().encode(AnthropicContentBlock.toolUse(id: "toolu_1", name: "shell_run", inputJSON: #"{"cmd":"ls"}"#))
        let toolJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: toolData) as? [String: Any])
        XCTAssertEqual(toolJSON["type"] as? String, "tool_use")
        XCTAssertEqual(toolJSON["name"] as? String, "shell_run")
        let input = try XCTUnwrap(toolJSON["input"] as? [String: Any])
        XCTAssertEqual(input["cmd"] as? String, "ls")
    }

    func testStreamDeltaEncoding() throws {
        let textDelta = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(AnthropicStreamDelta.text("abc"))) as? [String: Any])
        XCTAssertEqual(textDelta["type"] as? String, "text_delta")
        XCTAssertEqual(textDelta["text"] as? String, "abc")

        let jsonDelta = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(AnthropicStreamDelta.inputJSON(#"{"a":1}"#))) as? [String: Any])
        XCTAssertEqual(jsonDelta["type"] as? String, "input_json_delta")
        XCTAssertEqual(jsonDelta["partial_json"] as? String, #"{"a":1}"#)
    }

    // MARK: - Token counting

    func testACountTokensBodyCarriesNoMaxTokensAndStillDecodes() throws {
        // The protocol's count_tokens body is the messages body minus the reply
        // budget. One decodable type serves both, which is why the route needs no
        // wire type of its own; a body with no `max_tokens` must still arrive.
        let request = try decodeRequest("""
        {"model":"m","messages":[{"role":"user","content":"hi"}],
         "system":"be terse","thinking":{"type":"enabled","budget_tokens":2048}}
        """)
        XCTAssertNil(request.maxTokens)
        XCTAssertEqual(request.messages.count, 1)
        XCTAssertEqual(request.messages[0].contentText, "hi")
        XCTAssertEqual(request.systemText, "be terse")
        XCTAssertEqual(request.thinking?.type, "enabled")
    }

    func testTokenCountResponseIsExactlyOneField() throws {
        let data = try JSONEncoder().encode(AnthropicTokenCount(inputTokens: 14))
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(json.count, 1, "Anthropic's pre-flight answers `input_tokens` and nothing else")
        XCTAssertEqual(json["input_tokens"] as? Int, 14)
    }

    // MARK: - Models list

    func testTheModelsListCarriesTheProtocolsOwnShape() throws {
        // The two protocols share the path and not the body. Anthropic's model
        // object is `type`/`id`/`display_name`/`created_at` and its list carries
        // pagination cursors; OpenAI's is `object`/`created` under an
        // `object: "list"` wrapper. A client's SDK decodes one and fails the other,
        // so the keys are the contract.
        let model = AnthropicAdapter.entry(
            id: "1bae0e10",
            displayName: "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            createdAt: Date(timeIntervalSince1970: 1_793_830_186)
        )
        let entry = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(model)) as? [String: Any])
        XCTAssertEqual(Set(entry.keys), ["type", "id", "display_name", "created_at"])
        XCTAssertEqual(entry["type"] as? String, "model")
        XCTAssertEqual(entry["id"] as? String, "1bae0e10")
        XCTAssertEqual(entry["display_name"] as? String, "deepseek-ai/DeepSeek-V4.1-Flash-1017")
        XCTAssertEqual(
            entry["created_at"] as? String, "2026-11-04T22:09:46Z",
            "RFC 3339 with second precision and a Z offset is what the protocol's list type parses"
        )

        let list = AnthropicModelList(
            data: [model], hasMore: false, firstId: model.id, lastId: model.id
        )
        let body = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(list)) as? [String: Any])
        XCTAssertEqual(Set(body.keys), ["data", "has_more", "first_id", "last_id"])
        XCTAssertEqual(body["has_more"] as? Bool, false)
        XCTAssertEqual(body["first_id"] as? String, "1bae0e10")
        XCTAssertEqual(body["last_id"] as? String, "1bae0e10")
        XCTAssertEqual((body["data"] as? [Any])?.count, 1)
        XCTAssertNil(body["object"], "an OpenAI list key must never appear in an Anthropic body")
    }

    func testTheModelDisplayNameIsTheRepositoryRatherThanTheSnapshotHash() {
        // The served id is the snapshot directory's own name and is load-bearing
        // (recorded turns and pinned prefixes are keyed on it), so the human name is
        // recovered from the repository directory beside it instead.
        XCTAssertEqual(
            AnthropicAdapter.displayName(
                servedId: "1bae0e1088993b9b82de08f59de5be5a34e42170",
                snapshotPath: "/Users/x/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170"
            ),
            "deepseek-ai/DeepSeek-V4.1-Flash-1017"
        )
        XCTAssertEqual(
            AnthropicAdapter.displayName(servedId: "hash", snapshotPath: "/Models/my-own-checkpoint"),
            "my-own-checkpoint",
            "a checkpoint that is not a hub snapshot has no repository name to recover"
        )
        XCTAssertEqual(
            AnthropicAdapter.displayName(servedId: "hash", snapshotPath: nil),
            "hash",
            "with no path at all the served id is the only name there is"
        )
    }

    // MARK: - Tool choice

    func testToolChoiceNameIsPreservedAndForcedChoiceIsRejected() throws {
        let auto = try decodeRequest("""
        {"max_tokens":10,"tools":[{"name":"get_weather"}],"tool_choice":{"type":"auto"},"messages":[{"role":"user","content":"hi"}]}
        """)
        XCTAssertEqual(auto.toolChoiceType, "auto")
        XCTAssertTrue(try AnthropicAdapter.toolUseEnabled(auto.toolChoice))
        XCTAssertFalse(try AnthropicAdapter.toolUseEnabled(.init(type: "none", name: nil, disableParallelToolUse: nil)))

        let forced = try decodeRequest("""
        {"max_tokens":10,"tools":[{"name":"get_weather"}],"tool_choice":{"type":"tool","name":"get_weather"},"messages":[{"role":"user","content":"hi"}]}
        """)
        XCTAssertEqual(forced.toolChoice?.name, "get_weather", "the demanded tool name must not be discarded")
        XCTAssertThrowsError(try AnthropicAdapter.toolUseEnabled(forced.toolChoice)) { error in
            XCTAssertTrue("\(error)".contains("get_weather"), "the rejection must name the demanded tool")
        }

        let any = try decodeRequest("""
        {"max_tokens":10,"tools":[{"name":"get_weather"}],"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"hi"}]}
        """)
        XCTAssertThrowsError(try AnthropicAdapter.toolUseEnabled(any.toolChoice))
    }

    // MARK: - Tool IDs in history

    func testAssistantHistoryKeepsToolUseIds() throws {
        let request = try decodeRequest("""
        {"max_tokens":10,"messages":[
            {"role":"user","content":"go"},
            {"role":"assistant","content":[{"type":"tool_use","id":"toolu_abc","name":"shell_run","input":{"cmd":"ls"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_abc","content":"ok"}]}
        ]}
        """)
        let turns = try AnthropicAdapter.splitMessages(request.messages).turns
        XCTAssertTrue(turns[1].text.contains("toolu_abc"), "the opaque tool_use id must reach history so results can be matched to calls")
    }

    // MARK: - Null preservation in tool inputs

    func testToolUseInputPreservesNullValues() throws {
        let request = try decodeRequest("""
        {"max_tokens":10,"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"set_value","input":{"value":null}}]},{"role":"user","content":"ok"}]}
        """)
        let use = try XCTUnwrap(request.messages[0].toolUses?.first)
        let json = try XCTUnwrap(use.inputJSON)
        XCTAssertTrue(json.contains("\"value\":null"), "a null tool input must survive, not become \"\"")
        XCTAssertFalse(json.contains("\"value\":\"\""))
    }

    // MARK: - Graded thinking levels

    /// The two fields this protocol sends and the engine deliberately does not obey
    /// now reach the request model, so the help guide and the journal can name them
    /// instead of `Decodable` dropping them silently.
    func testTheAcceptedAndIgnoredFieldsAreDecodedRatherThanVanishing() throws {
        let request = try decodeRequest("""
        {"max_tokens":32,"messages":[{"role":"user","content":"hi"}],
         "metadata":{"user_id":"abc"},"service_tier":"auto",
         "thinking":{"type":"enabled","budget_tokens":1024}}
        """)
        XCTAssertEqual(request.metadata?.userId, "abc")
        XCTAssertEqual(request.serviceTier, "auto")
        XCTAssertEqual(
            request.thinking?.budgetTokens, 1024,
            "the budget selects a graded level and is recorded in the row, so it must survive the decode"
        )
        XCTAssertNoThrow(
            try AnthropicAdapter.thinkingEffort(from: request.thinking, levelCapable: true),
            "a budget this server can map is never refused"
        )
    }

    func testThinkingBudgetMapsToGradedLevels() throws {
        let low = AnthropicMessagesRequest.ThinkingConfig(type: "enabled", budgetTokens: 2048)
        let high = AnthropicMessagesRequest.ThinkingConfig(type: "enabled", budgetTokens: 8192)
        XCTAssertEqual(try AnthropicAdapter.thinkingEffort(from: low, levelCapable: true), .low)
        XCTAssertEqual(try AnthropicAdapter.thinkingEffort(from: high, levelCapable: true), .high)
        XCTAssertEqual(
            try AnthropicAdapter.thinkingEffort(from: .init(type: "enabled", budgetTokens: nil), levelCapable: true),
            .high,
            "an omitted budget keeps the template's high default"
        )
        XCTAssertNil(
            try AnthropicAdapter.thinkingEffort(from: low, levelCapable: false),
            "a model without graded levels has no level to send"
        )
        XCTAssertNil(
            try AnthropicAdapter.thinkingEffort(from: .init(type: "disabled", budgetTokens: 2048), levelCapable: true)
        )
        XCTAssertThrowsError(
            try AnthropicAdapter.thinkingEffort(from: .init(type: "enabled", budgetTokens: 0), levelCapable: true)
        )
    }

    // MARK: - Client labels

    /// This protocol's `metadata` carries exactly one value, and it used to be decoded
    /// and thrown away. It now lands in the request log's row under the protocol's own
    /// spelling, so the one label an Anthropic client can send survives where the bodies
    /// do not, in the same field the OpenAI routes use.
    func testTheAnthropicMetadataLabelIsRecordedUnderItsOwnSpelling() throws {
        let labelled = try decodeRequest("""
        {"model":"any","max_tokens":16,"metadata":{"user_id":"enduser-42"},"messages":[]}
        """)
        XCTAssertEqual(labelled.metadata?.userId, "enduser-42")
        XCTAssertEqual(labelled.metadata?.labels, ["user_id": "enduser-42"])

        let unlabelled = try decodeRequest(#"{"model":"any","max_tokens":16,"messages":[]}"#)
        XCTAssertNil(unlabelled.metadata)
        XCTAssertNil(ServerRequestLog.recordedClientMetadata(unlabelled.metadata?.labels))
    }

    // MARK: - Request fields this server cannot honour

    /// `output_config` asks for schema-constrained decoding and `mcp_servers` asks this
    /// server to connect remote MCP servers, and neither was in the decoder, so both
    /// were dropped by unknown-key tolerance: a request for JSON was answered in prose
    /// the client's parser rejected, and a turn that named servers ran without the tools
    /// it had just asked for. They are refused by name now, before the model gate, while
    /// the two fields that cannot change what the model is told are decoded and ignored.
    func testTheStructuredOutputAndMCPServerFieldsAreRefusedByName() throws {
        let structured = try decodeRequest("""
        {"model":"any","max_tokens":16,"messages":[],
         "output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}}}
        """)
        XCTAssertEqual(structured.outputConfig?.formatType, "json_schema")
        XCTAssertThrowsError(try AnthropicAdapter.refuseUnsupportedRequestFields(structured)) { error in
            let message = String(describing: error)
            XCTAssertTrue(message.contains("output_config"), "got: \(message)")
            XCTAssertTrue(message.contains("json_schema"), "the refusal must say what was asked for, got: \(message)")
        }

        let servers = try decodeRequest("""
        {"model":"any","max_tokens":16,"messages":[],
         "mcp_servers":[{"type":"url","url":"https://example.invalid/mcp","name":"weather"},
                        {"type":"url","url":"https://example.invalid/other","name":"calendar"}]}
        """)
        XCTAssertEqual(servers.mcpServers?.compactMap(\.name), ["weather", "calendar"])
        XCTAssertThrowsError(try AnthropicAdapter.refuseUnsupportedRequestFields(servers)) { error in
            let message = String(describing: error)
            XCTAssertTrue(message.contains("mcp_servers"), "got: \(message)")
            XCTAssertTrue(message.contains("weather"), "the refusal must name the servers, got: \(message)")
            XCTAssertTrue(message.contains("tools"), "the refusal must name the replacement, got: \(message)")
        }

        // Neither field present is the ordinary case, and it must stay served.
        let plain = try decodeRequest(#"{"model":"any","max_tokens":16,"messages":[]}"#)
        XCTAssertNil(plain.outputConfig)
        XCTAssertNil(plain.mcpServers)
        XCTAssertNoThrow(try AnthropicAdapter.refuseUnsupportedRequestFields(plain))

        // The two that are decoded to be documented as ignored: housekeeping whose
        // absence lengthens the prompt rather than changing what the model is told, and
        // a sampling constraint this engine's sampler cannot express (the posture
        // OpenAI's `parallel_tool_calls` already has).
        let ignored = try decodeRequest("""
        {"model":"any","max_tokens":16,"messages":[],
         "context_management":{"edits":[{"type":"clear_tool_uses_20250919"}]},
         "tool_choice":{"type":"auto","disable_parallel_tool_use":true}}
        """)
        XCTAssertEqual(ignored.contextManagement?.edits?.compactMap(\.type), ["clear_tool_uses_20250919"])
        XCTAssertEqual(ignored.toolChoice?.disableParallelToolUse, true)
        XCTAssertNoThrow(try AnthropicAdapter.refuseUnsupportedRequestFields(ignored))
        XCTAssertTrue(try AnthropicAdapter.toolUseEnabled(ignored.toolChoice))
    }

    // MARK: - Echoed redacted thinking

    /// Anthropic returns a `redacted_thinking` block when part of a reasoning trace is
    /// withheld, and the protocol requires a client to pass it back verbatim. It was on
    /// the unsupported list, so one echoed block refused the WHOLE turn: a conversation
    /// could not continue over bytes the engine cannot read anyway. It is accepted and
    /// rendered as nothing, which is the same turn this server would run without it, and
    /// every other unreadable type is still refused by name.
    func testAnEchoedRedactedThinkingBlockIsAcceptedAndRenderedAsNothing() throws {
        let request = try decodeRequest("""
        {"model":"any","max_tokens":16,"messages":[
          {"role":"user","content":"The capital of France?"},
          {"role":"assistant","content":[
            {"type":"thinking","thinking":"weighing it","signature":"sig"},
            {"type":"redacted_thinking","data":"ENCRYPTED-BYTES"},
            {"type":"text","text":"Paris"}]},
          {"role":"user","content":"and Italy?"}]}
        """)
        XCTAssertFalse(
            request.hasUnsupportedContent,
            "an echoed redacted_thinking block must not refuse the turn"
        )
        let split = try AnthropicAdapter.splitMessages(request.messages)
        let rendered = split.turns.map(\.text).joined(separator: "\n")
        XCTAssertTrue(rendered.contains("weighing it"), "the readable thinking block still renders")
        XCTAssertFalse(rendered.contains("ENCRYPTED-BYTES"), "the opaque block contributes nothing")
        XCTAssertTrue(rendered.contains("Paris"))
        XCTAssertTrue(rendered.contains("and Italy?"))

        // The type list is an allowlist, not a relaxation: a block the engine genuinely
        // cannot read is still refused, so a document does not vanish either.
        let document = try decodeRequest("""
        {"model":"any","max_tokens":16,"messages":[{"role":"user","content":[
          {"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"AA=="}}]}]}
        """)
        XCTAssertTrue(document.hasUnsupportedContent)

        // The block alone is not a response prefill: it carries no text of its own, so a
        // trailing assistant turn of redacted thinking is an ordinary generation request.
        let onlyRedacted = try decodeRequest("""
        {"model":"any","max_tokens":16,"messages":[
          {"role":"user","content":"hi"},
          {"role":"assistant","content":[{"type":"redacted_thinking","data":"ENCRYPTED"}]}]}
        """)
        XCTAssertNoThrow(try AnthropicAdapter.rejectUnsupportedPrefill(onlyRedacted.messages))
    }
}
