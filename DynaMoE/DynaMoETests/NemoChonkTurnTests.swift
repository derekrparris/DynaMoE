//
//  NemoChonkTurnTests.swift
//  DynaMoE
//
//  The turn loop's stop conditions, token cap, cancellation and position
//  arithmetic, tested with a fake position forward -- no checkpoint, no GPU.
//
//  The fake forward is a scripted token source: `forwardToken` returns logits
//  whose argmax is the next scripted id, and it records the positions it was
//  asked for so the tests can assert the loop's position arithmetic.
//

import XCTest
@testable import DynaMoE

/// A scripted position forward: each position's logits peak at the next id in
/// the script (or at EOS once the script runs out).
private final class ScriptedForward: NemoChonkPositionForward {
    let positionLimit: Int
    var storedPositions: Int = 0
    var script: [UInt32]
    var vocabSize: Int = 64
    var eos: UInt32 = 2
    var calls: [Int] = []
    /// Positions that ran WITHOUT the output head, i.e. the prefill positions
    /// whose logits are never sampled.
    var headlessCalls: [Int] = []
    /// When true, `reusablePrefix` answers the proposal (a cache that can
    /// resume); when false it answers 0 (the host forward's honest default).
    var canResume = false

    init(script: [UInt32], limit: Int = 128) {
        self.script = script
        self.positionLimit = limit
    }

    func reusablePrefix(proposedPrefix: Int, promptTokenIds: [Int]) -> Int {
        canResume ? proposedPrefix : 0
    }

    func rollback(to positions: Int) { storedPositions = positions }

    func rollbackIsExact(to positions: Int) -> Bool { canResume }

    func reset() { storedPositions = 0 }

    func forwardToken(_ token: Int, position: Int) throws -> [Float] {
        calls.append(position)
        storedPositions = position + 1
        var logits = [Float](repeating: 0, count: vocabSize)
        // The token to emit is the script entry for the NEXT position (the
        // prompt's last position emits script[0]).
        let index = position - promptLength + 1
        let next: UInt32 = index >= 0 && index < script.count ? script[index] : eos
        logits[Int(next)] = 10
        return logits
    }

    var promptLength: Int = 0

    func forwardTokenWithoutHead(_ token: Int, position: Int) throws {
        headlessCalls.append(position)
        calls.append(position)
        storedPositions = position + 1
    }

    func forwardEmbeddingRowWithoutHead(_ row: [Float], token: Int, position: Int) throws {
        headlessCalls.append(position)
        calls.append(position)
        storedPositions = position + 1
    }
}

final class NemoChonkTurnTests: XCTestCase {

    private func decode(_ ids: [UInt32]) -> String {
        ids.map { String(UnicodeScalar(65 + Int($0 % 26))!) }.joined()
    }

    private func sample(_ logits: [Float], _ generated: [UInt32]) -> UInt32 {
        logits.enumerated().max(by: { $0.element < $1.element })!.offset == 0
            ? 0 : UInt32(logits.enumerated().max(by: { $0.element < $1.element })!.offset)
    }

    func testEosEndsTheTurn() throws {
        let forward = ScriptedForward(script: [0, 1, 2])
        forward.promptLength = 3
        let output = try NemoChonkTurnRunner.run(
            forward: forward, promptTokenIds: [1, 2, 3], settings: .init(maxTokens: 10),
            sample: sample, decode: decode
        )
        XCTAssertEqual(output.finishReason, .eos)
        XCTAssertEqual(output.generatedTokenIds, [0, 1, 2])
        XCTAssertEqual(output.tokensGenerated, 2, "EOS is not counted")
        XCTAssertEqual(output.pinnedGeneratedTokenIds, [0, 1], "EOS is not pinned")
    }

    func testTheTokenCapEndsTheTurn() throws {
        let forward = ScriptedForward(script: [0, 1, 3, 4, 5])
        forward.promptLength = 3
        let output = try NemoChonkTurnRunner.run(
            forward: forward, promptTokenIds: [1, 2, 3], settings: .init(maxTokens: 3),
            sample: sample, decode: decode
        )
        XCTAssertEqual(output.finishReason, .lengthCapped)
        XCTAssertEqual(output.generatedTokenIds.count, 3)
    }

    func testAStopSequenceTrimsTheAnswer() throws {
        let forward = ScriptedForward(script: [0, 1, 2, 3])
        forward.promptLength = 3
        let output = try NemoChonkTurnRunner.run(
            forward: forward, promptTokenIds: [1, 2, 3],
            settings: .init(maxTokens: 10, eosTokenIds: [63], stopSequences: ["BC"]),
            sample: sample, decode: decode
        )
        XCTAssertEqual(output.finishReason, .stoppedBySequence)
        XCTAssertEqual(output.matchedStopSequence, "BC")
        XCTAssertEqual(output.text, "A")
    }

    func testCancellationStopsBeforeTheNextDraw() throws {
        let forward = ScriptedForward(script: [0, 1, 3, 4])
        forward.promptLength = 3
        var draws = 0
        let output = try NemoChonkTurnRunner.run(
            forward: forward, promptTokenIds: [1, 2, 3], settings: .init(maxTokens: 10),
            sample: { logits, generated in
                draws += 1
                return self.sample(logits, generated)
            },
            decode: decode,
            isCancelled: { draws >= 2 }
        )
        XCTAssertTrue(output.cancelled)
        XCTAssertEqual(output.finishReason, .stopped)
        XCTAssertEqual(output.generatedTokenIds.count, 2)
    }

    func testTheToolFreezeEndsTheTurn() throws {
        let forward = ScriptedForward(script: [0, 1, 3, 4])
        forward.promptLength = 3
        let output = try NemoChonkTurnRunner.run(
            forward: forward, promptTokenIds: [1, 2, 3], settings: .init(maxTokens: 10),
            sample: sample, shouldFreeze: { $0.hasSuffix("B") }, decode: decode
        )
        XCTAssertEqual(output.finishReason, .toolFreeze)
        XCTAssertEqual(output.generatedTokenIds.count, 2)
    }

    func testAnEmptyPromptIsRefused() {
        let forward = ScriptedForward(script: [5])
        XCTAssertThrowsError(
            try NemoChonkTurnRunner.run(
                forward: forward, promptTokenIds: [], settings: .init(), sample: sample, decode: decode
            )
        ) { error in
            XCTAssertEqual(error as? NemoChonkTurnError, .emptyPrompt)
        }
    }

    func testAPromptPastTheLimitIsRefused() {
        let forward = ScriptedForward(script: [5], limit: 4)
        XCTAssertThrowsError(
            try NemoChonkTurnRunner.run(
                forward: forward, promptTokenIds: [1, 2, 3, 4, 5], settings: .init(),
                sample: sample, decode: decode
            )
        ) { error in
            XCTAssertEqual(error as? NemoChonkTurnError, .promptTooLong(promptTokens: 5, limit: 4))
        }
    }

    func testThePositionArithmeticWalksThePromptThenTheGeneratedTokens() throws {
        let forward = ScriptedForward(script: [0, 1, 2])
        forward.promptLength = 3
        _ = try NemoChonkTurnRunner.run(
            forward: forward, promptTokenIds: [1, 2, 3], settings: .init(maxTokens: 10),
            sample: sample, decode: decode
        )
        // Prompt positions 0,1,2, then the forwarded generated tokens at 3 and
        // 4 -- the EOS token is forwarded before it is sampled, so its row is
        // committed too.
        XCTAssertEqual(forward.calls, [0, 1, 2, 3, 4])
        XCTAssertEqual(forward.storedPositions, 5)
    }

    /// A forward that can resume skips the prefix it holds: the prefill starts
    /// at the reused count, and the last prompt position is always run.
    func testAResumableForwardSkipsItsPrefix() throws {
        let forward = ScriptedForward(script: [0, 1])
        forward.promptLength = 5
        forward.canResume = true
        let output = try NemoChonkTurnRunner.run(
            forward: forward, promptTokenIds: [1, 2, 3, 4, 5], prefixTokens: 3,
            settings: .init(maxTokens: 10), sample: sample, decode: decode
        )
        XCTAssertEqual(output.prefixTokensReused, 3)
        // Positions 0..2 were skipped; the prefill ran 3 and 4, then the
        // generated tokens at 5 and 6.
        XCTAssertEqual(Array(forward.calls.prefix(2)), [3, 4])
        // The scripted forward emits script[0] at the last prompt position,
        // script[1] at the next, then EOS.
        XCTAssertEqual(output.generatedTokenIds, [0, 1, 2])
        XCTAssertEqual(output.finishReason, .eos)
    }

    /// A chunk size never changes WHAT runs: the same prompt and script under
    /// chunk 1, 3 and 100 produce the same tokens, the same finish reason and
    /// the same positions forwarded.
    func testAChunkSizeNeverChangesWhatRuns() throws {
        func run(chunk: Int) throws -> (ids: [UInt32], finish: TurnFinishReason, calls: [Int]) {
            let forward = ScriptedForward(script: [0, 1, 2])
            forward.promptLength = 7
            let output = try NemoChonkTurnRunner.run(
                forward: forward, promptTokenIds: [1, 2, 3, 4, 5, 6, 7],
                prefillChunk: chunk, settings: .init(maxTokens: 10),
                sample: sample, decode: decode
            )
            return (output.generatedTokenIds, output.finishReason, forward.calls)
        }
        let one = try run(chunk: 1)
        let three = try run(chunk: 3)
        let hundred = try run(chunk: 100)
        XCTAssertEqual(one.ids, three.ids)
        XCTAssertEqual(one.ids, hundred.ids)
        XCTAssertEqual(one.finish, three.finish)
        XCTAssertEqual(one.finish, hundred.finish)
        XCTAssertEqual(one.calls, three.calls)
        XCTAssertEqual(one.calls, hundred.calls)
        XCTAssertEqual(one.finish, .eos)
    }

    /// The progress callback reports positions relative to the reused prefix,
    /// and the final report is the whole prefill.
    func testThePrefillProgressIsRelativeToTheReusedPrefix() throws {
        let forward = ScriptedForward(script: [0])
        forward.promptLength = 5
        forward.canResume = true
        var reports: [(Int, Int)] = []
        _ = try NemoChonkTurnRunner.run(
            forward: forward, promptTokenIds: [1, 2, 3, 4, 5], prefixTokens: 3,
            prefillChunk: 1, settings: .init(maxTokens: 10), sample: sample, decode: decode,
            onPrefill: { done, total in reports.append((done, total)) }
        )
        // Two positions ran (3 and 4), one per chunk.
        XCTAssertEqual(reports.map { $0.0 }, [1, 2])
        XCTAssertEqual(reports.map { $0.1 }, [2, 2])
    }

    /// Only the LAST prompt position runs the output head.
    ///
    /// A prompt of N positions samples only the last one's logits, so the other
    /// N-1 heads are computed and thrown away. The head is the `vocabSize`
    /// projection -- 1.61 GB on the published checkpoint, 4.3 ms a position --
    /// so a 256-position prefill pays ~1.1 s for logits nobody reads.
    func testOnlyTheLastPromptPositionRunsTheHead() throws {
        let forward = ScriptedForward(script: [0, 1, 2])
        forward.promptLength = 7
        let output = try NemoChonkTurnRunner.run(
            forward: forward, promptTokenIds: [1, 2, 3, 4, 5, 6, 7],
            prefillChunk: 3, settings: .init(maxTokens: 10),
            sample: sample, decode: decode
        )
        // Positions 0..5 skipped the head; 6 (the last prompt position) ran it,
        // and the generated positions 7 and 8 run it because they are sampled.
        XCTAssertEqual(forward.headlessCalls, [0, 1, 2, 3, 4, 5])
        XCTAssertEqual(forward.calls, [0, 1, 2, 3, 4, 5, 6, 7, 8])
        // The turn still ends the same way: the skip changes no arithmetic.
        XCTAssertEqual(output.generatedTokenIds, [0, 1, 2])
        XCTAssertEqual(output.finishReason, .eos)
        XCTAssertEqual(output.storedPromptTokens, 9)
    }

    /// The skip does not change what runs: the same prompt through a forward
    /// that implements the skip and one that takes the protocol's default
    /// (run the head and discard) produces the same tokens.
    func testTheHeadSkipChangesNoArithmetic() throws {
        // The default extension is what an executor that has not implemented
        // the skip uses: `forwardToken` for every position, head included.
        final class HeadEverywhereForward: NemoChonkPositionForward {
            let positionLimit = 128
            var storedPositions = 0
            var promptLength = 5
            var calls: [Int] = []

            func reusablePrefix(proposedPrefix: Int, promptTokenIds: [Int]) -> Int { 0 }
            func rollback(to positions: Int) { storedPositions = positions }
            func rollbackIsExact(to positions: Int) -> Bool { false }
            func reset() { storedPositions = 0 }

            func forwardToken(_ token: Int, position: Int) throws -> [Float] {
                calls.append(position)
                storedPositions = position + 1
                var logits = [Float](repeating: 0, count: 64)
                let index = position - promptLength + 1
                let next: UInt32 = index >= 0 && index < 3 ? UInt32(index) : 2
                logits[Int(next)] = 10
                return logits
            }
        }
        let skipping = ScriptedForward(script: [0, 1, 2])
        skipping.promptLength = 5
        let skipOutput = try NemoChonkTurnRunner.run(
            forward: skipping, promptTokenIds: [1, 2, 3, 4, 5],
            settings: .init(maxTokens: 10), sample: sample, decode: decode
        )
        let headEverywhere = HeadEverywhereForward()
        let fullOutput = try NemoChonkTurnRunner.run(
            forward: headEverywhere, promptTokenIds: [1, 2, 3, 4, 5],
            settings: .init(maxTokens: 10), sample: sample, decode: decode
        )
        XCTAssertEqual(skipOutput.generatedTokenIds, fullOutput.generatedTokenIds)
        XCTAssertEqual(skipOutput.finishReason, fullOutput.finishReason)
        XCTAssertEqual(skipOutput.storedPromptTokens, fullOutput.storedPromptTokens)
        XCTAssertEqual(skipOutput.forwardedGeneratedTokens, fullOutput.forwardedGeneratedTokens)
        // The default path ran the head at every prompt position; the skipping
        // one did not.
        XCTAssertEqual(headEverywhere.calls, [0, 1, 2, 3, 4, 5, 6])
        XCTAssertEqual(skipping.headlessCalls, [0, 1, 2, 3])
    }

    /// An image turn always starts from position 0 even when the caller passes
    /// a prefix and the forward reports it can resume.
    func testAnImageTurnDoesNotReuseAPrefix() throws {
        let forward = ScriptedForward(script: [0])
        forward.promptLength = 5
        forward.canResume = true
        let output = try NemoChonkTurnRunner.run(
            forward: forward, promptTokenIds: [1, 2, 3, 4, 5], prefixTokens: 3,
            settings: .init(maxTokens: 10), sample: sample, decode: decode,
            imageRows: [1: [Float](repeating: 0, count: 8)]
        )
        XCTAssertEqual(output.prefixTokensReused, 0)
        XCTAssertEqual(Array(forward.calls.prefix(5)), [0, 1, 2, 3, 4])
    }

    /// A forward that cannot resume ignores the proposal: the prefill runs the
    /// whole prompt.
    func testANonResumableForwardIgnoresTheProposal() throws {
        let forward = ScriptedForward(script: [0])
        forward.promptLength = 5
        forward.canResume = false
        let output = try NemoChonkTurnRunner.run(
            forward: forward, promptTokenIds: [1, 2, 3, 4, 5], prefixTokens: 3,
            settings: .init(maxTokens: 10), sample: sample, decode: decode
        )
        XCTAssertEqual(output.prefixTokensReused, 0)
        XCTAssertEqual(Array(forward.calls.prefix(5)), [0, 1, 2, 3, 4])
    }
}
