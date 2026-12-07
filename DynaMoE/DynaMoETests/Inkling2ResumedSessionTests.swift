//
//  Inkling2ResumedSessionTests.swift
//  DynaMoE
//
//  Phase 9 item 2's next dimension: a multi-turn conversation over the API, and
//  whether the second turn is actually served from the first turn's pinned KV
//  prefix.
//
//  The machinery for that is not new. `PrefixCacheManager.recordTurn` pins the
//  prompt plus the generation, `ServerTurnMemory` keeps the raw turn so a
//  stateless client's echo of the visible answer can be replaced by what the
//  model really emitted, and `Inkling2KVCache.reusablePrefix` decides how much
//  of the prompt the executor provably holds. Each has its own case, and one of
//  them (`testAFollowUpTurnResumesItsPrefixAndMatchesAFreshPrefill`) proves at
//  the ENGINE seam that a resumed turn answers what a full prefill answers.
//
//  What none of them can see is the composition: whether the prompt the SERVER
//  renders for turn two is a token-by-token extension of what turn one pinned.
//  That is where multi-turn reuse actually lives or dies, because the renderer
//  re-wraps every historical turn in the family's markers while the pin holds
//  whatever the model generated into them. This file answers it on a real
//  checkpoint, a real server and a real socket, and the answer is reported by
//  the server itself: `usage.prompt_tokens_details.cached_tokens`.
//

import Metal
import XCTest
@testable import DynaMoE

/// A conversation whose second turn either reuses its prefix or re-prefills.
@MainActor
final class Inkling2ResumedSessionTests: XCTestCase {

    // MARK: Fixture

    /// A port of its own, taken from `TestServerPort` so it cannot be the one a
    /// case running beside it binds.
    private static let port = TestServerPort.inkling2ResumedSession

    /// Sixteen tokens: enough for a visible answer, small enough that two turns
    /// cost the suite seconds rather than minutes.
    private static let replyBudget = 16

    private func makeFixture() async throws -> Inkling2ServerFixture {
        // The prefix pin is process-global and no fixture resets it, so a case
        // that ran earlier could leave turn one reporting a cache split it did
        // not earn.
        PrefixCacheManager.shared.invalidate()
        return try await inkling2StartServerFixture(port: Self.port)
    }

    // MARK: The requests

    /// One non-streaming chat completion, with the usage split the route reports.
    private struct ChatReply {
        let status: Int
        let promptTokens: Int
        let completionTokens: Int
        /// Nil when the route reported no cache split, which is what a turn that
        /// prefilled its whole prompt does.
        let cachedTokens: Int?
        let content: String
        /// What the route put in `reasoning_content`, which is nil unless the
        /// server is in its separate-fields mode. This family separates its
        /// reasoning from its answer (slice 90), so a turn whose budget ran out
        /// inside the thinking channel has an EMPTY answer and a full reasoning
        /// field -- the pair, not `content` alone, is "the turn said something".
        let reasoningContent: String
        let seconds: Double
    }

    /// The request body both transports send, so the two cases cannot drift into
    /// asking different questions.
    private func chatBody(_ messages: [[String: Any]]) -> [String: Any] {
        [
            "model": "any",
            "max_tokens": Self.replyBudget,
            // This family's reasoning channel closes on the model's own marker,
            // so a thinking turn would spend the whole budget reasoning and
            // leave no visible answer for the client to echo back. Every turn
            // here asks for the channel closed.
            "enable_thinking": false,
            "messages": messages
        ]
    }

    private func postChat(_ messages: [[String: Any]]) async throws -> ChatReply {
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(Self.port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: chatBody(messages))
        request.timeoutInterval = 240

        let startedAt = CFAbsoluteTimeGetCurrent()
        let (data, response) = try await URLSession.shared.data(for: request)
        let seconds = CFAbsoluteTimeGetCurrent() - startedAt
        let http = try XCTUnwrap(response as? HTTPURLResponse)
        let json = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any],
            "the chat route answered something other than a JSON object: \(String(decoding: data, as: UTF8.self))"
        )
        let usage = try XCTUnwrap(json["usage"] as? [String: Any], "no usage: \(json)")
        let choices = try XCTUnwrap(json["choices"] as? [[String: Any]])
        let message = try XCTUnwrap(choices.first?["message"] as? [String: Any])
        let details = usage["prompt_tokens_details"] as? [String: Any]
        return ChatReply(
            status: http.statusCode,
            promptTokens: try XCTUnwrap(usage["prompt_tokens"] as? Int),
            completionTokens: try XCTUnwrap(usage["completion_tokens"] as? Int),
            cachedTokens: details?["cached_tokens"] as? Int,
            content: message["content"] as? String ?? "",
            reasoningContent: message["reasoning_content"] as? String ?? "",
            seconds: seconds
        )
    }

    /// What a streaming client can learn about the same reuse.
    private struct StreamedReply {
        let status: Int
        let promptTokens: Int?
        let cachedTokens: Int?
        /// How many chunks carried a `usage` object. The route emits exactly one,
        /// and only because this request asked for it.
        let usageFrames: Int
        let body: String
        let seconds: Double
    }

    /// The same conversation over the streaming transport.
    ///
    /// `stream_options.include_usage` is the ONLY way a streaming client learns
    /// about reuse: the per-token deltas carry no usage, and this route
    /// volunteers no usage frame at all unless it is asked (the empty-`choices`
    /// tail is what breaks a client that indexes `choices[0]` on every chunk).
    private func postStreamingChat(_ messages: [[String: Any]]) async throws -> StreamedReply {
        var body = chatBody(messages)
        body["stream"] = true
        body["stream_options"] = ["include_usage": true]
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(Self.port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        request.timeoutInterval = 240

        let startedAt = CFAbsoluteTimeGetCurrent()
        let (data, response) = try await URLSession.shared.data(for: request)
        let seconds = CFAbsoluteTimeGetCurrent() - startedAt
        let http = try XCTUnwrap(response as? HTTPURLResponse)
        let text = String(decoding: data, as: UTF8.self)

        var promptTokens: Int?
        var cachedTokens: Int?
        var usageFrames = 0
        for block in text.components(separatedBy: "\n\n") {
            guard let line = block.split(separator: "\n").first(where: { $0.hasPrefix("data: ") }),
                  let json = try? JSONSerialization.jsonObject(
                      with: Data(line.dropFirst("data: ".count).utf8)
                  ) as? [String: Any],
                  let usage = json["usage"] as? [String: Any]
            else { continue }
            usageFrames += 1
            promptTokens = usage["prompt_tokens"] as? Int
            cachedTokens = (usage["prompt_tokens_details"] as? [String: Any])?["cached_tokens"] as? Int
        }
        return StreamedReply(
            status: http.statusCode,
            promptTokens: promptTokens,
            cachedTokens: cachedTokens,
            usageFrames: usageFrames,
            body: text,
            seconds: seconds
        )
    }

    // MARK: Rows

    /// The first `count` rows this suite's chat requests wrote, oldest first.
    ///
    /// The store appends off the request path, so the second turn's row can
    /// trail the second response by a few milliseconds.
    private func chatRows(in store: ServerRequestLogStore, count: Int) async throws -> [ServerRequestLog] {
        let deadline = Date().addingTimeInterval(10)
        while Date() < deadline {
            let rows = await store.fetch(limit: 50)
                .filter { $0.path == "/v1/chat/completions" }
                .sorted { $0.timestamp < $1.timestamp }
            if rows.count >= count { return rows }
            try await Task.sleep(nanoseconds: 50_000_000)
        }
        return await store.fetch(limit: 50)
            .filter { $0.path == "/v1/chat/completions" }
            .sorted { $0.timestamp < $1.timestamp }
    }

    // MARK: Cases

    /// Turn two of a real conversation is served from turn one's pinned prefix,
    /// and BOTH the wire and the request log say how much of it.
    ///
    /// The number is the claim. `cached_tokens` counts rows the engine skipped;
    /// for a follow-up whose prompt really extends the pin it has to be at least
    /// the whole first prompt, because everything up to and including the first
    /// user turn is byte-identical in both renders. A renderer that re-wrapped
    /// the assistant turn in markers it already carried would leave the first
    /// turn's PROMPT reusable and its GENERATION not, which is a number just
    /// above the prompt length rather than one that includes the answer.
    func testAResumedConversationIsServedFromItsPinnedPrefix() async throws {
        let fixture = try await makeFixture()
        do {
            let question = "Name three primary colours."
            let first = try await postChat([["role": "user", "content": question]])
            print(
                "🔎 [inkling2 resume] turn 1: \(first.status) in "
                    + String(format: "%.2f s", first.seconds)
                    + ", prompt \(first.promptTokens), completion \(first.completionTokens)"
                    + ", cached \(first.cachedTokens.map(String.init) ?? "none")"
                    + ", answer \(first.content.debugDescription)"
            )
            XCTAssertEqual(first.status, 200)
            XCTAssertFalse(
                (first.content + first.reasoningContent)
                    .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                "turn one must say something, or there is nothing for turn two to echo back"
            )
            XCTAssertNil(
                first.cachedTokens,
                "nothing is pinned before the first turn, so the route must report no cache split"
            )

            let second = try await postChat([
                ["role": "user", "content": question],
                ["role": "assistant", "content": first.content],
                ["role": "user", "content": "Now name three secondary colours."]
            ])
            print(
                "🔎 [inkling2 resume] turn 2: \(second.status) in "
                    + String(format: "%.2f s", second.seconds)
                    + ", prompt \(second.promptTokens), completion \(second.completionTokens)"
                    + ", cached \(second.cachedTokens.map(String.init) ?? "none")"
                    + ", answer \(second.content.debugDescription)"
            )
            XCTAssertEqual(second.status, 200)

            let cached = try XCTUnwrap(
                second.cachedTokens,
                "a follow-up whose history repeats the previous turn must reuse its pinned prefix"
            )
            XCTAssertGreaterThan(cached, 0)
            XCTAssertLessThan(
                cached, second.promptTokens,
                "the new user turn is not pinned, so the reuse cannot cover the whole prompt"
            )
            // The whole point: the pin holds the first prompt plus the answer
            // that followed it, so a follow-up must skip both. One token of
            // slack is the sampled token the runner never forwarded, which the
            // cache therefore does not hold. A renderer that re-wrapped the
            // assistant turn would land at about half this, which is what the
            // first run of this case measured (182 against this bar's 196).
            XCTAssertGreaterThanOrEqual(
                cached, first.promptTokens + first.completionTokens - 1,
                "reuse must reach through the assistant turn, not stop at the first prompt"
            )
            XCTAssertLessThanOrEqual(
                cached, first.promptTokens + first.completionTokens,
                "the pin holds the first prompt plus its generation, and nothing else"
            )

            // The row is the operator's copy of the same fact, and it is the only
            // place the split appears for a protocol that has no field for it.
            let rows = try await chatRows(in: fixture.logStore, count: 2)
            XCTAssertEqual(rows.count, 2, "both turns are logged requests")
            XCTAssertNil(rows.first?.cachedInputTokens)
            XCTAssertEqual(
                rows.last?.cachedInputTokens, cached,
                "the log row must carry the same reuse the wire reported"
            )
            XCTAssertEqual(rows.last?.inputTokens, second.promptTokens)

            // The streaming transport reports the same fact, and only because
            // this request asked for it: the usage tail is the one chunk with an
            // empty `choices` array, so a client that never asked sees none.
            let streamed = try await postStreamingChat([
                ["role": "user", "content": question],
                ["role": "assistant", "content": first.content],
                ["role": "user", "content": "Now name three secondary colours."],
                ["role": "assistant", "content": second.content],
                ["role": "user", "content": "Which of those is closest to violet?"]
            ])
            print(
                "🔎 [inkling2 resume] turn 3 (streamed): \(streamed.status) in "
                    + String(format: "%.2f s", streamed.seconds)
                    + ", prompt \(streamed.promptTokens.map(String.init) ?? "none")"
                    + ", cached \(streamed.cachedTokens.map(String.init) ?? "none")"
                    + ", usage frames \(streamed.usageFrames)"
            )
            XCTAssertEqual(streamed.status, 200)
            XCTAssertTrue(
                streamed.body.contains("[DONE]"),
                "the stream must terminate: \(streamed.body.suffix(200))"
            )
            XCTAssertEqual(streamed.usageFrames, 1, "exactly one usage tail, because the client asked for it")
            let streamedCached = try XCTUnwrap(
                streamed.cachedTokens,
                "a streaming client learns about reuse from the usage tail or from nothing"
            )
            XCTAssertGreaterThanOrEqual(
                streamedCached, second.promptTokens + second.completionTokens - 1,
                "the third turn extends the second's pin, answer included"
            )
        } catch {
            await fixture.restore()
            throw error
        }
        await fixture.restore()
    }

    /// The renderer must reproduce an assistant turn the model already wrote,
    /// marker for marker.
    ///
    /// That identity IS the reuse, and it fails silently: a re-wrapped turn
    /// still tokenizes, still answers, and only shows up as a shorter
    /// `cached_tokens` (and a slower turn). This checkpoint has no assistant
    /// prefix, so the model writes `<|message_model|>` itself and the pin holds
    /// it; a render that adds its own copy diverges at the second token.
    func testARenderedAssistantTurnRoundTripsThroughAConversationRender() throws {
        let directory = try inkling2SnapshotDirectory()
        let modelConfig = try XCTUnwrap(ModelConfig.load(from: directory))
        XCTAssertTrue(modelConfig.isInkling2Model, "this case is about the Inkling 2 renderer")
        // `inkling2_loop` contains "ling", so the Ling predicate used to claim
        // this checkpoint too: a family branch ordered after it became
        // unreachable, and `assistantTurnCloseTag` answered `<|role_end|>` for a
        // family that never emits it.
        XCTAssertFalse(
            modelConfig.isLingModel,
            "family predicates must stay mutually exclusive: Inkling 2 is not Ling"
        )
        let markers = Inkling2PromptMarkers.familyDefault

        func render(_ turns: [ChatPromptFormatter.ConversationTurn]) -> String {
            ChatPromptFormatter.formatConversation(
                turns: turns,
                cleanSystem: "You are terse.",
                thinkingEnabled: false,
                modelSupportsThinking: true,
                modelConfig: modelConfig
            )
        }

        let question = "What colour is the sky?"
        let turnOne = render([.init(role: .user, text: question)])
        XCTAssertFalse(turnOne.isEmpty, "the first turn must render")

        // What the checkpoint emits, in its own marker vocabulary: a reasoning
        // block, a text block, then the end-sampling marker that closes the turn.
        let raw = markers.model + markers.contentThinking + "The sky is blue." + markers.endMessage
            + markers.model + markers.contentText + "Blue." + markers.endMessage
            + markers.contentModelEndSampling

        let spliced = render([
            .init(role: .user, text: question),
            .init(role: .assistant, text: raw),
            .init(role: .user, text: "And at night?")
        ])
        XCTAssertTrue(
            spliced.hasPrefix(turnOne + raw),
            "the re-render must reproduce the raw generation, or the pinned rows are lost: "
                + String(spliced.dropFirst(turnOne.count).prefix(160)).debugDescription
        )

        // A client's plain echo carries no markers, and must keep rendering as
        // content -- one block, wrapped once.
        let echoed = render([
            .init(role: .user, text: question),
            .init(role: .assistant, text: "Blue."),
            .init(role: .user, text: "And at night?")
        ])
        XCTAssertTrue(
            echoed.hasPrefix(
                turnOne + markers.model + markers.contentText + "Blue."
                    + markers.endMessage + markers.contentModelEndSampling
            ),
            "an unprefixed echo is a content block, not a pre-rendered turn"
        )

        // The turn closer the server splice strips has to be this family's own.
        XCTAssertEqual(
            ChatPromptFormatter.assistantTurnCloseTag(modelConfig: modelConfig),
            markers.contentModelEndSampling,
            "a closer this family never emits leaves the marker in the spliced text"
        )
    }
}
