//
//  Inkling2PhaseFiveTests.swift
//  DynaMoETests
//
//  The remaining Phase 5 exit gates: the expanded prompt count is the one every
//  usage path reports, a picture survives a preflight refusal, and two pictures
//  in one turn keep their own rows.
//

import Metal
import XCTest
@testable import DynaMoE

/// The expanded prompt count is the number the client is told, on every path
/// that reports usage.
///
/// `testTheServerPricesTheExpandedPicture` pins the arithmetic itself; this pins
/// the WIRING around it, which is where a route could report the placeholder
/// count instead: the Anthropic pre-flight (`/v1/messages/count_tokens`) builds
/// its answer from the same `buildTurnPlan` a real `/v1/messages` turn uses, and
/// both reply paths carry `plan.promptTokenCount` -- the expanded size.
final class Inkling2PromptCountWiringTests: XCTestCase {

    /// The pre-flight's route body is one line over the shared planner, so the
    /// fact that needs pinning is the wiring: a count route that ever built its
    /// own estimate would drift from the turn it precedes, and the source is
    /// where that is visible without a loaded model.
    ///
    /// No runtime witness exists without a live server: the route is registered
    /// inside `ServerController.start()`, and its planner is a private static
    /// that calls `requireLoadedModel()` on the shared engine, so a test can
    /// neither call it nor observe its answer without the checkpoint AND a
    /// running server. The arithmetic it delegates to is covered behaviourally
    /// by `Inkling2VisionPlumbingTests.testTheServerPricesTheExpandedPicture`.
    func testTheCountRouteSharesTheTurnsPlanner() throws {
        let source = try String(
            contentsOf: URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent()      // DynaMoETests
                .deletingLastPathComponent()      // DynaMoE
                .appendingPathComponent("DynaMoE/ServerController.swift"),
            encoding: .utf8
        )
        let route = try XCTUnwrap(source.range(of: "router.post(\"v1/messages/count_tokens\")"))
        // The messages route is registered BEFORE the count route, so the
        // count route's body runs to the end of the router block.
        let nextRoute = try XCTUnwrap(
            source.range(of: "return router", range: route.upperBound..<source.endIndex)
        )
        let body = String(source[route.lowerBound..<nextRoute.lowerBound])
        XCTAssertTrue(
            body.contains("buildTurnPlan(apiRequest, maxTokensRequired: false)"),
            "the count route must price through the messages route's own planner"
        )
        XCTAssertFalse(
            body.contains("promptTokenIds.count -"),
            "a second estimator is the one way this endpoint can be wrong"
        )
    }

    /// Both reply writers report the plan's count, so an image turn's usage is
    /// the expanded prompt it ran rather than the placeholders it was sent.
    ///
    /// No runtime witness exists without a live server: `nonStreamingResponse`
    /// and `completionsNonStreamingResponse` are private statics that first run
    /// the turn (queue, engine slot, loaded model) before they build the usage,
    /// and no pure response helper takes a plan and returns the usage. The count
    /// itself is covered behaviourally by
    /// `Inkling2VisionPlumbingTests.testTheServerPricesTheExpandedPicture`.
    func testBothReplyPathsReportThePlansPromptCount() throws {
        let source = try String(
            contentsOf: URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent()
                .deletingLastPathComponent()
                .appendingPathComponent("DynaMoE/ServerController.swift"),
            encoding: .utf8
        )
        XCTAssertEqual(
            source.components(separatedBy: "promptTokens: plan.promptTokenCount").count - 1,
            2,
            "the chat and completions writers both report the plan's expanded count"
        )
    }
}

/// A picture at the edge of the budget is refused by name, not truncated, and
/// the refusal quotes the EXPANDED prompt.
final class Inkling2ImagePromptBudgetTests: XCTestCase {

    /// The planner refuses a prompt past the cap after pricing the expansion
    /// (`promptTokenCount = try inklingPromptTokenCount(...)` precedes the cap
    /// check), which is what makes the number a client sees the one its picture
    /// really costs. A count taken before the expansion would let a picture
    /// through the gate and then overflow the cache.
    func testThePromptCapIsCheckedAfterThePictureExpands() throws {
        let source = try String(
            contentsOf: URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent()
                .deletingLastPathComponent()
                .appendingPathComponent("DynaMoE/ServerController.swift"),
            encoding: .utf8
        )
        let expansion = try XCTUnwrap(source.range(of: "promptTokenCount = try Self.inklingPromptTokenCount("))
        let cap = try XCTUnwrap(
            source.range(of: "let promptTokenCap = Self.resolvedMaxPromptTokens", range: expansion.upperBound..<source.endIndex)
        )
        let refusal = try XCTUnwrap(
            source.range(of: "Prompt is too long:", range: cap.upperBound..<source.endIndex)
        )
        XCTAssertTrue(
            expansion.lowerBound < cap.lowerBound && cap.lowerBound < refusal.lowerBound,
            "price the picture, then the cap, then the refusal"
        )
        XCTAssertTrue(
            source[cap.lowerBound..<refusal.upperBound].contains("promptTokenCount > promptTokenCap"),
            "the cap compares the expanded count"
        )
    }

    /// The cache budget is checked against the expansion, not the placeholders:
    /// the engine's Inkling branch prices the picture and then refuses a prompt
    /// past the provisioned context, which a placeholder count would pass.
    ///
    /// The comparison itself lives in `Inkling2Preflight.check`, whose own cases
    /// pin the arithmetic, so what this asks is the ORDER and the ARGUMENT: the
    /// expansion is priced, that price is the number the preflight is given, and
    /// nothing is allocated before the refusal. It used to grep for a literal
    /// `guard pricedPromptTokens <= contextLength` that had moved into the
    /// preflight, so a correct branch failed the case -- a witness pinned to
    /// source text instead of to the rule.
    func testTheEngineChecksTheBudgetAgainstTheExpandedPrompt() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("DynaMoE")
        let source = try String(
            contentsOf: root.appendingPathComponent("CompletionEngine.swift"),
            encoding: .utf8
        )
        // Pricing lives in `LocalPromptImagePricing` (shared with the chat's
        // pre-flight); `launchTurn` calls it before `Inkling2Preflight.check`.
        let pricerSource = try String(
            contentsOf: root.appendingPathComponent("LocalPromptImagePricing.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(
            pricerSource.contains("return promptTokenIds.count - placeholders"),
            "the shared pricer expands placeholders into cell positions"
        )
        let pricing = try XCTUnwrap(
            source.range(of: "pricedPromptTokens = try LocalPromptImagePricing.pricedPromptTokens(")
        )
        let budget = try XCTUnwrap(
            source.range(
                of: "inklingReplyBudget = try Inkling2Preflight.check(",
                range: pricing.upperBound..<source.endIndex
            )
        )
        XCTAssertLessThan(pricing.lowerBound, budget.lowerBound, "price before the budget check")
        let forward = try XCTUnwrap(
            source.range(of: "var forward: Inkling2CPUForward?", range: budget.upperBound..<source.endIndex)
        )
        XCTAssertLessThan(budget.lowerBound, forward.lowerBound, "refuse before allocating")
        // The expansion is the ARGUMENT, not a neighbouring number: the branch also
        // holds the placeholder count and the raw token count, either of which
        // would satisfy the ordering above while asking the wrong question.
        XCTAssertTrue(
            source[budget.lowerBound..<forward.lowerBound].contains(
                "promptTokens: pricedPromptTokens"
            ),
            "the preflight is given the expanded count"
        )
    }
}

// MARK: - The real checkpoint

/// Two pictures in one turn, on real weights: the exit gate's "two interleaved
/// images" case, and the only form of it that proves each picture gets its OWN
/// rows rather than the first one twice.
///
/// Not opt-in: with the device visit runner and the device tower shipped this
/// measured 6.4 s on an M5 Max (slice 86), so the "a turn is minutes" gate it
/// carried was hiding an exit-gate case rather than protecting the suite.
extension Inkling2VisionTests {

    func testTwoPicturesInOneTurnKeepTheirOwnRows() async throws {
        let (_, tokenizer, config) = try configureAppOrderEngine()
        defer {
            CompletionEngine.shared.configure(
                summary: nil, modelConfig: nil, tokenizer: nil,
                shardBuffers: [:], activeLoadedModelPath: nil
            )
            withExtendedLifetime(engine) {}
        }

        // Two pictures of DIFFERENT sizes, so a mistaken placement changes the
        // lengths: the first is one cell, the second is two.
        let red = try solidImage(width: 30, height: 30, value: (220, 20, 20))
        let blue = try solidImage(width: 50, height: 40, value: (20, 20, 220))
        let firstGrid = try Inkling2ImagePixels.cells(red).grid
        let secondGrid = try Inkling2ImagePixels.cells(blue).grid
        XCTAssertEqual(firstGrid, Inkling2ImageGrid(cellRows: 1, cellColumns: 1))
        XCTAssertEqual(secondGrid, Inkling2ImageGrid(cellRows: 1, cellColumns: 2))

        // Text, picture, text, picture: the order the server's sentinels keep.
        let rendered = try Inkling2Prompt().render(
            turns: [.user([
                .text("The first picture is "), .image(firstGrid),
                .text(" and the second is "), .image(secondGrid)
            ])],
            effort: 0
        )
        let promptIds = try tokenizer.encode(text: rendered)
        let marker = UInt32(config.imageTokenID)
        XCTAssertEqual(promptIds.filter { $0 == marker }.count, 2, "one placeholder per picture")

        var result: TurnResult?
        let request = CompletionTurnRequest(
            promptTokenIds: promptIds,
            formattedPrompt: rendered,
            sessionId: nil,
            sampling: TurnSampling(
                temperature: 0, topP: 1, minP: 0, topK: 1,
                repetitionPenalty: 1, maxTokens: 24
            ),
            memory: TurnMemorySettings(
                executionMode: .residentRAM, budgetMode: .unrestricted, kvPrecision: .fp32
            ),
            agentToolsEnabled: false,
            thinkingEnabled: false,
            images: [
                TurnImage(
                    rgb: red.rgb, width: red.width, height: red.height,
                    sha256: "inkling2-red-square"
                ),
                TurnImage(
                    rgb: blue.rgb, width: blue.width, height: blue.height,
                    sha256: "inkling2-blue-rectangle"
                )
            ]
        )
        for await event in try CompletionEngine.shared.launchTurn(request).stream {
            switch event {
            case .finished(let value):
                result = value
            case .failedTurn(let failure):
                XCTFail("the two-picture turn failed: \(failure.message)")
            default:
                break
            }
        }
        let turn = try XCTUnwrap(result)
        print("🔎 [inkling2 two images] answer: \(turn.rawDecodedText)")
        XCTAssertEqual(turn.imageSpans.count, 2)
        XCTAssertEqual(turn.imageSpans[0].sha256, "inkling2-red-square")
        XCTAssertEqual(turn.imageSpans[1].sha256, "inkling2-blue-rectangle")
        // Each span is its own picture's cell count, in prompt order, and the
        // second starts after the first ends: the layout is the one the prompt
        // wrote, not the first picture's rows twice.
        XCTAssertEqual(turn.imageSpans[0].range.count, firstGrid.languagePositions)
        XCTAssertEqual(turn.imageSpans[1].range.count, secondGrid.languagePositions)
        XCTAssertLessThan(turn.imageSpans[0].range.upperBound, turn.imageSpans[1].range.lowerBound)
        XCTAssertEqual(turn.promptTokenIds.count, promptIds.count + 3 - 2)
        // The two spans' marker runs are distinct positions, so the rows cannot
        // have collapsed onto one span.
        XCTAssertNotEqual(turn.imageSpans[0].range, turn.imageSpans[1].range)

        // The turn produced text about the pictures rather than stopping at
        // nothing.
        //
        // It is `rawDecodedText` and not `responseText` because this family's
        // reasoning is now separated out of the answer (slice 90): with a
        // 24-token budget the model can spend the whole turn in its thinking
        // channel, and an empty `responseText` beside a non-empty reasoning
        // field is then the honest report rather than a failed turn -- the
        // marker-laden text this used to read was the same reasoning wearing its
        // control syntax.
        XCTAssertFalse(
            turn.rawDecodedText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
            "the turn generated no text at all"
        )
    }

    private func solidImage(
        width: Int, height: Int, value: (UInt8, UInt8, UInt8)
    ) throws -> Inkling2ImagePixels.RGB {
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        for index in stride(from: 0, to: rgb.count, by: 3) {
            rgb[index] = value.0
            rgb[index + 1] = value.1
            rgb[index + 2] = value.2
        }
        return Inkling2ImagePixels.RGB(rgb: rgb, width: width, height: height)
    }
}
