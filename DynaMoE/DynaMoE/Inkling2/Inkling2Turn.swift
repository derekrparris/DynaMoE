//
//  Inkling2Turn.swift
//  DynaMoE
//
//  The turn loop for an Inkling 2 Mini checkpoint: prefill, decode and the stop
//  conditions that end a turn.
//
//  It is a separate type from `CompletionEngine`'s generic loop rather than a
//  branch inside it, for the reason the DeepSeek port records: that loop binds
//  per-head K/V caches, one QKV projection, a `model.`-rooted catalog, JetSpec
//  trees and packed expert files, none of which describes this architecture.
//  Sharing it would turn every one of those decisions into a conditional, and
//  the failure mode of getting one wrong is text that looks fine and is not.
//
//  Everything the loop needs from the rest of the app arrives as a closure, so
//  this type stays `nonisolated` and is testable without a model, a tokenizer or
//  a GPU:
//
//    * `sample` draws one token from a position's logits,
//    * `constrain` may rewrite a position's logits in place before `sample`
//      sees them (a grammar mask belongs there),
//    * `shouldFreeze` ends the turn the moment its text completes a tool call,
//    * `decode` turns ids into text (the UI re-decodes the whole sequence each
//      step so a multi-byte character split across tokens is never frozen
//      half-formed),
//    * `onText` receives the accumulated text for a streaming frame,
//    * `isCancelled` is the cooperative-stop check, consulted before every
//      prefill CHUNK and every draw -- a chunk is the finest granularity the
//      prefill form offers, so a turn stops within one chunk of being asked.
//
//  Stop conditions: EOS (200006), the per-turn token cap, the checkpoint's
//  context limit, a caller-supplied stop sequence, the tool-call freeze and a
//  degenerate-cycle guard.
//

import Foundation

// MARK: - Errors

nonisolated public enum Inkling2TurnError: Error, Equatable, CustomStringConvertible {
    case emptyPrompt
    case promptTooLong(promptTokens: Int, limit: Int)
    case prefillFailed(position: Int, underlying: String)
    case decodeFailed(position: Int, underlying: String)
    case imageRowOutOfRange(position: Int, promptTokens: Int)
    case imageRowsNotSupported(position: Int)

    public var description: String {
        switch self {
        case .emptyPrompt:
            return "⚠️ Inkling 2 received a prompt that tokenized to 0 tokens."
        case .promptTooLong(let promptTokens, let limit):
            return "⚠️ Inkling 2 needs \(promptTokens) positions but its cache was provisioned for "
                + "\(limit); raise the max-token budget or shorten the prompt."
        case .prefillFailed(let position, let underlying):
            return "❌ Inkling 2 prefill failed at position \(position): \(underlying)"
        case .decodeFailed(let position, let underlying):
            return "❌ Inkling 2 decode failed at position \(position): \(underlying)"
        case .imageRowOutOfRange(let position, let promptTokens):
            return "❌ Inkling 2 was given an image row for position \(position), but the prompt "
                + "is \(promptTokens) tokens long."
        case .imageRowsNotSupported(let position):
            return "❌ Inkling 2 was given an image row for position \(position), but this "
                + "executor cannot forward a supplied embedding."
        }
    }
}

// MARK: - Position source

/// What the turn loop needs from an executor: reset, position limits, prefix
/// reuse and a per-position forward returning logits.
///
/// A protocol rather than the concrete host or device forward, so the loop's
/// stop conditions, token cap, cancellation and position arithmetic are tested
/// without a checkpoint.
nonisolated public protocol Inkling2PositionForward: AnyObject {
    /// Positions the cache was provisioned for.
    var positionLimit: Int { get }
    /// Positions the sequence already holds.
    var storedPositions: Int { get }
    /// How much of `promptTokenIds` this executor can actually skip.
    ///
    /// The caller's proposal comes from the app-wide prefix pin, which knows the
    /// conversation but not what this cache holds; only the executor can answer.
    /// Zero means "prefill the prompt in full".
    func reusablePrefix(proposedPrefix: Int, promptTokenIds: [Int]) -> Int
    /// Drops every position at or after `positions`, so the next forward appends
    /// there and `storedPositions` reports `positions`.
    ///
    /// Required whenever `reusablePrefix` can answer less than `storedPositions`:
    /// the rows past the reuse point belong to a DIFFERENT prefix, and a forward
    /// appends at the tail, so leaving them would put two sequences in one cache.
    /// The default gives the whole prefix up (`reset`) instead of guessing, and
    /// the loop re-reads `storedPositions` rather than trusting the answer.
    func rollback(to positions: Int)
    /// Whether `rollback(to:)` would leave EXACTLY the state a fresh run to
    /// `positions` holds, i.e. whether the rows that target attends over are
    /// still resident.
    ///
    /// A cache holds more than the target itself: a sliding visit keeps a window
    /// of rows behind its tail and a convolution keeps a few taps, so once
    /// either has wrapped, cutting the tail to a SHORTER target also drops the
    /// rows that target's own window begins with. The loop asks BEFORE it cuts,
    /// because a truncated-but-wrong prefix answers confidently from history the
    /// model never saw -- the one failure a resumed turn cannot signal.
    func rollbackIsExact(to positions: Int) -> Bool
    /// Drops the sequence so the next forward starts at position 0.
    func reset()
    /// Appends one position and returns its logits.
    func forwardToken(_ token: Int, position: Int) throws -> [Float]
    /// Appends one position whose residual row is SUPPLIED rather than looked
    /// up: a vision tower's per-cell output.
    ///
    /// The reference scatters image rows into the token embeddings after the
    /// embedding norm has been applied to the token rows, so an executor must
    /// NOT normalize a supplied row. The default refuses by name, because an
    /// executor that silently looked the marker token up instead would run a
    /// different graph and answer about nothing.
    func forwardRow(_ row: [Float], position: Int) throws -> [Float]
}

public extension Inkling2PositionForward {
    /// Conservative default: nothing is provably resident, so nothing is skipped.
    /// A wrong resume mixes two sequences with no error anywhere, which is worse
    /// than re-prefilling.
    func reusablePrefix(proposedPrefix: Int, promptTokenIds: [Int]) -> Int { 0 }

    /// Nothing here can be unwound, so the prefix is given up rather than
    /// truncated: a cache left holding rows past the reuse point is two mixed
    /// sequences, and re-prefilling is merely slower.
    func rollback(to positions: Int) { reset() }

    /// And nothing here can prove the target state either, which is the same
    /// default said the other way round: `rollback` above gives the prefix up,
    /// so the loop's answer has to be "re-prefill" and not "cut to N".
    func rollbackIsExact(to positions: Int) -> Bool { false }

    func forwardRow(_ row: [Float], position: Int) throws -> [Float] {
        throw Inkling2TurnError.imageRowsNotSupported(position: position)
    }
}

// MARK: - The host forward as a position source

extension Inkling2CPUForward: Inkling2PositionForward {
    /// The context ceiling: what the forward was provisioned for when the
    /// engine set a KV budget, the checkpoint's declared maximum otherwise. A
    /// turn past it ends as length-capped rather than as a refusal one position
    /// later.
    public var positionLimit: Int { options.maxPositions ?? config.maxPositionEmbeddings }

    /// What the sequence provably holds: the MINIMUM over its visits.
    ///
    /// It used to report the FIRST visit's count. The two agree today -- the read
    /// path is preceded by an `isConsistent` guard, and a visit that ran ahead of
    /// the others is absorbed before a turn reads them -- but the contract is the
    /// sequence's, not one visit's, and a turn that trusted the first visit while
    /// the others lagged would pin a prefix the cache cannot answer for. The
    /// sequence already answers this question (`committedPositions` is a `min()`),
    /// so this asks it instead of re-deriving it.
    public var storedPositions: Int { sequence.committedPositions }

    /// What the cache provably holds: the sequence's own token history against
    /// the prompt, capped by the proposal and by the committed positions. A
    /// session key or a matching id prefix is not evidence -- two conversations
    /// can share one -- so the history is the authority.
    public func reusablePrefix(proposedPrefix: Int, promptTokenIds: [Int]) -> Int {
        sequence.reusablePrefix(proposedPrefix: proposedPrefix, promptTokenIds: promptTokenIds)
    }

    public func rollback(to positions: Int) {
        sequence.rollback(to: positions)
    }

    public func rollbackIsExact(to positions: Int) -> Bool {
        sequence.rollbackIsExact(to: positions)
    }

    public func forwardToken(_ token: Int, position: Int) throws -> [Float] {
        // `UInt32(Int)` TRAPS on a negative id; a caller's bad id is a refusal,
        // not a crash.
        guard let id = UInt32(exactly: token) else {
            throw Inkling2ForwardError.unsupported("token id \(token) is not a UInt32")
        }
        return try forwardToken(token: id, position: position)
    }

    public func forwardRow(_ row: [Float], position: Int) throws -> [Float] {
        guard row.count == config.hiddenSize else {
            throw Inkling2ForwardError.shapeMismatch(
                "an image row is \(row.count) wide, expected \(config.hiddenSize)"
            )
        }
        let logits = try forwardHidden(row, position: position)
        // Recorded with the marker id, which is what the prompt's token at this
        // position IS. The history still cannot prove which PICTURE ran -- two
        // same-sized pictures produce identical ids -- which is why an
        // image-bearing turn never resumes a prefix (see `Inkling2TurnRunner`).
        sequence.record(token: config.imageTokenID)
        return logits
    }
}

// MARK: - Runner

nonisolated public enum Inkling2TurnRunner {

    /// What one turn needs from the caller's settings.
    public struct Settings: Sendable, Equatable {
        public var temperature: Float
        public var topP: Float
        public var minP: Float
        public var topK: Int
        public var repetitionPenalty: Float
        public var presencePenalty: Float
        public var maxTokens: Int
        /// Every id that ends the turn. The checkpoint's own list, not a guess:
        /// a wrong EOS set either runs to the cap or stops mid-sentence.
        public var eosTokenIds: [UInt32]
        public var stopSequences: [String]

        public init(
            temperature: Float = 0.6,
            topP: Float = 0.95,
            minP: Float = 0,
            topK: Int = 20,
            repetitionPenalty: Float = 1,
            presencePenalty: Float = 0,
            maxTokens: Int = 4096,
            eosTokenIds: [UInt32] = [200006],
            stopSequences: [String] = []
        ) {
            self.temperature = temperature
            self.topP = topP
            self.minP = minP
            self.topK = topK
            self.repetitionPenalty = repetitionPenalty
            self.presencePenalty = presencePenalty
            self.maxTokens = maxTokens
            self.eosTokenIds = eosTokenIds
            self.stopSequences = stopSequences
        }
    }

    /// What the caller needs to build a `TurnResult`.
    struct Output: Sendable, Equatable {
        public var generatedTokenIds: [UInt32]
        public var text: String
        public var finishReason: TurnFinishReason
        public var matchedStopSequence: String?
        public var tokensGenerated: Int
        public var promptTokens: Int
        public var prefixTokensReused: Int
        /// Positions the sequence holds after this turn -- the prompt plus every
        /// generated token that was FORWARDED, since a forwarded token's row is
        /// committed and a sampled one is not. A cancelled turn reports where it
        /// stopped, and a resume takes exactly this many positions.
        public var storedPromptTokens: Int
        /// How many of those positions are the turn's own generated rows. The
        /// prompt's stored length is `storedPromptTokens - forwardedGeneratedTokens`,
        /// which is what a pin must carry: `storedPromptTokens` is a POSITION
        /// count, not a prompt length.
        public var forwardedGeneratedTokens: Int
        /// The generated ids a pin may carry, i.e. the ones the next turn
        /// re-renders.
        ///
        /// A sampled token is not a rendered token when it ENDED the turn: an
        /// EOS's own text is stripped by every prompt formatter, and a stop
        /// sequence's trimmed tail is not part of the answer. Pinning either
        /// made the pin disagree with the prompt the follow-up builds, and a
        /// pin is only worth anything as a PREFIX -- so every later turn in that
        /// conversation re-prefilled from position 0.
        public var pinnedGeneratedTokenIds: [UInt32]
        public var cancelled: Bool
    }

    /// Runs one turn.
    ///
    /// - Parameters:
    ///   - forward: the executor. Its cache is reset unless `prefixTokens` says
    ///     part of this prompt is resident.
    ///   - promptTokenIds: the rendered prompt, already tokenized and, for a
    ///     picture, already EXPANDED (one marker per language cell).
    ///   - imageRows: expanded prompt position -> the tower's residual row for
    ///     it, empty for a text-only prompt.
    ///   - prefixTokens: leading prompt positions the cache already holds.
    ///   - settings: sampling and the turn's stop conditions.
    ///   - sample: draws one id from a position's logits, given the ids so far.
    ///   - constrain: rewrites a position's logits in place, with the text
    ///     decoded so far. Masked tokens are `-inf`, so it is destructive.
    ///   - shouldFreeze: `(text) -> completes a tool call`. Called after each
    ///     appended token.
    ///   - decode: decodes the generated sequence so far.
    ///   - onPrefill: `(positions done, total)`, both relative to the reused
    ///     prefix (the reused rows were never processed by this run).
    ///   - onText: `(text, tokens generated)` at most once per token.
    ///   - isCancelled: consulted before every prefill CHUNK and every draw
    ///     (`prefillChunk` is what makes a position a cancellation point).
    ///   - prefillChunk: positions per chunk for the progress report and the
    ///     cancellation check. It never changes WHAT runs -- a position is a
    ///     position -- so it is a scheduling knob, and 1 is the walk.
    static func run(
        forward: any Inkling2PositionForward,
        promptTokenIds: [Int],
        imageRows: [Int: [Float]] = [:],
        prefixTokens: Int = 0,
        prefillChunk: Int = 8,
        settings: Settings,
        sample: ([Float], [UInt32]) -> UInt32,
        constrain: (inout [Float], String) -> Void = { _, _ in },
        shouldFreeze: (String) -> Bool = { _ in false },
        decode: ([UInt32]) -> String,
        onPrefill: (Int, Int) -> Void = { _, _ in },
        onText: (String, Int) -> Void = { _, _ in },
        isCancelled: () -> Bool = { false }
    ) throws -> Output {
        let limit = forward.positionLimit
        guard !promptTokenIds.isEmpty else { throw Inkling2TurnError.emptyPrompt }
        guard promptTokenIds.count <= limit else {
            throw Inkling2TurnError.promptTooLong(promptTokens: promptTokenIds.count, limit: limit)
        }
        for position in imageRows.keys where position < 0 || position >= promptTokenIds.count {
            throw Inkling2TurnError.imageRowOutOfRange(
                position: position, promptTokens: promptTokenIds.count
            )
        }
        // The proposal is advisory: the executor knows what it actually holds,
        // and a resumed prefix that disagreed with the cache would mix two
        // sequences with no error anywhere. So it decides, and the prefill
        // starts at ITS answer.
        //
        // A supplied row is the one thing an id prefix cannot vouch for: two
        // pictures of the same size expand to IDENTICAL marker ids, so a matching
        // history says nothing about whose rows the cache holds. An
        // image-bearing prompt therefore never resumes.
        let proposed = imageRows.isEmpty ? max(0, min(prefixTokens, promptTokenIds.count - 1)) : 0
        var reusable = proposed > 0
            ? forward.reusablePrefix(proposedPrefix: proposed, promptTokenIds: promptTokenIds)
            : 0
        // The protocol promises how much can be SKIPPED, not that a position is
        // left: an executor holding the whole prompt answers `count`, the
        // prefill loop below would never run, and the first draw would sample
        // from no logits at all. The last prompt position is always run.
        reusable = min(reusable, max(0, promptTokenIds.count - 1))
        // The reuse point can be SHORTER than what the cache holds -- a
        // re-rendered call turn, an echo that is not the recorded raw
        // generation, an edited message all diverge inside the pinned prefix --
        // and a forward appends at the tail, so the rows past the reuse point
        // would sit between the kept prefix and the new positions and attention
        // would read both as one sequence. Truncate to the reuse point first.
        //
        // A truncation is only good enough if the target state is the one a run
        // to that position produces, and past a wrapped window or a wrapped
        // convolution it is not: the rows the target attends over are the ones
        // its own tail pushed out, so cutting leaves a window that begins
        // somewhere else. `storedPositions` cannot see that -- the count is
        // right and the ROWS are wrong -- which is exactly why the question is
        // asked before the cut instead of after it.
        if reusable > 0, forward.storedPositions != reusable {
            if forward.rollbackIsExact(to: reusable) {
                forward.rollback(to: reusable)
            }
            // Re-read rather than trust the answer: an executor that could not
            // be brought to exactly the reuse point -- or that would have lost
            // rows getting there -- has nothing provably this prompt's prefix,
            // so nothing is skipped.
            if forward.storedPositions != reusable { reusable = 0 }
        }
        if reusable == 0 { forward.reset() }

        // Prefill: every prompt position from the reused prefix runs; the last
        // one's logits are the first draw's.
        //
        // In CHUNKS, which is a scheduling unit and not a batching one: each
        // position still runs through the executor's own forward, so the answer
        // is identical to the walk's (a real batched pass would be a different
        // arithmetic order and needs its own parity case). What a chunk buys is
        // the two things a walk cannot give a caller: a progress report per
        // chunk rather than per position, and a cancellation point between
        // chunks -- and the commit rule, since a cancelled chunk stops at a
        // position boundary with every position before it committed.
        var logits: [Float] = []
        let chunk = max(1, prefillChunk)
        var position = reusable
        while position < promptTokenIds.count {
            let end = min(position + chunk, promptTokenIds.count)
            if isCancelled() {
                return Output(
                    generatedTokenIds: [], text: "", finishReason: .stopped,
                    matchedStopSequence: nil, tokensGenerated: 0,
                    promptTokens: promptTokenIds.count, prefixTokensReused: reusable,
                    storedPromptTokens: forward.storedPositions,
                    forwardedGeneratedTokens: 0, pinnedGeneratedTokenIds: [],
                    cancelled: true
                )
            }
            // A chunk of plain tokens goes through the BLOCK entry when the
            // forward has one: the same positions in the same order, but one
            // entry per chunk (a progress report and a cancellation point) and
            // -- since the draw reads the LAST position's logits alone -- the
            // prefill form asks only that position for them. The unembedding is
            // 926 MB behind one dispatch (2.0-3.1 ms at the published table), so
            // a chunk of eight was buying seven rows nothing samples from.
            // A chunk carrying an image row keeps the walk, because a supplied
            // row has its own seam and the block would have to stop at it.
            let carriesImage = (position..<end).contains { imageRows[$0] != nil }
            if !carriesImage, let blocks = forward as? Inkling2CPUForward {
                do {
                    let chunkIds = (position..<end).map { promptTokenIds[$0] }
                    logits = try blocks.forwardPrefillRecording(
                        tokenIds: chunkIds, startingAt: position
                    )
                } catch {
                    throw Inkling2TurnError.prefillFailed(position: position, underlying: "\(error)")
                }
            } else {
                for index in position..<end {
                    do {
                        if let row = imageRows[index] {
                            logits = try forward.forwardRow(row, position: index)
                        } else {
                            logits = try forward.forwardToken(promptTokenIds[index], position: index)
                        }
                    } catch {
                        throw Inkling2TurnError.prefillFailed(position: index, underlying: "\(error)")
                    }
                }
            }
            position = end
            // Relative to the reused prefix, like the caller's opening line and
            // the DeepSeek loop: the reused rows were never processed, so
            // counting them as done overstates both progress and positions/s.
            onPrefill(position - reusable, promptTokenIds.count - reusable)
        }

        var generated: [UInt32] = []
        var text = ""
        var finishReason: TurnFinishReason = .lengthCapped
        var matchedStop: String?
        var cancelled = false
        // A cycle guard: the same short window repeating means the turn will not
        // produce anything new, which on a broken graph is a common shape.
        var recent: [UInt32] = []
        /// Generated tokens whose row was actually committed. A sampled token is
        /// only forwarded when the loop continues, so the token that ENDED the
        /// turn never has one.
        var forwardedGenerated = 0

        while generated.count < settings.maxTokens {
            if isCancelled() { cancelled = true; break }
            let nextPosition = promptTokenIds.count + generated.count
            if nextPosition >= limit { finishReason = .lengthCapped; break }
            var constrained = logits
            constrain(&constrained, text)
            let token = sample(constrained, generated)
            generated.append(token)
            // Re-decoded in whole: a BPE boundary can split a multi-byte
            // character, and a partial sequence decodes to U+FFFD. The next
            // token replaces it, and the REPLACEMENT is the problem -- a
            // streamed frame that carried the placeholder makes the snapshot
            // stop extending what was sent (`safeStreamDelta` answers "" forever
            // and the rest of the turn is swallowed), so the placeholder is held
            // back one frame, exactly as the DeepSeek runner does.
            let decoded = decode(generated)
            var shown = decoded.hasSuffix("\u{FFFD}") ? String(decoded.dropLast()) : decoded
            // A stop sequence ends the turn at its FIRST occurrence, not only at
            // the end of the text: one token can carry text past it, and the
            // generic loop truncates at the match start because the sequence
            // itself is not part of the answer.
            if let hit = settings.stopSequences
                .filter({ !$0.isEmpty })
                .compactMap({ stop -> (stop: String, range: Range<String.Index>)? in
                    guard let range = shown.range(of: stop) else { return nil }
                    return (stop, range)
                })
                .min(by: { $0.range.lowerBound < $1.range.lowerBound })
            {
                shown = String(shown[..<hit.range.lowerBound])
                matchedStop = hit.stop
                finishReason = .stoppedBySequence
            }
            text = shown
            onText(text, generated.count)

            // A token that both completes a stop sequence and is EOS keeps the
            // stop rule: the answer was already trimmed at the match, and the
            // EOS pin rule (drop the last id) applied to trimmed text pins ids
            // the next prompt does not carry.
            if settings.eosTokenIds.contains(token), matchedStop == nil {
                finishReason = .eos
                break
            }
            if matchedStop != nil { break }
            if shouldFreeze(text) {
                finishReason = .toolFreeze
                break
            }
            recent.append(token)
            if recent.count > 64 { recent.removeFirst() }
            // The shared rule rather than "two distinct ids in the last 24":
            // that caught periods 1-2 only, and a period-3+ loop is the common
            // shape of a broken graph. The rule needs the whole cycle inside the
            // window (period 8 spans 32 tokens) and judges a unit by its text, so
            // a run of formatting tokens is not a cycle.
            if recent.count >= 24,
               TurnTextSplitter.detectDegenerateCycle(tokenIds: recent, decodeUnit: decode) != nil {
                finishReason = .degenerateCycle
                break
            }
            do {
                logits = try forward.forwardToken(Int(token), position: nextPosition)
                forwardedGenerated += 1
            } catch {
                throw Inkling2TurnError.decodeFailed(position: nextPosition, underlying: "\(error)")
            }
        }

        // A pin may carry only ids whose text the NEXT turn re-renders, and the
        // two finishes that end on a sampled-but-unforwarded token both leave one
        // behind: an EOS (whose text every formatter strips) and a stop-sequence
        // tail (which the answer was trimmed at). A tool freeze keeps its last
        // token -- the call text IS rendered -- and a cancellation keeps every
        // drawn token, because each one was forwarded before the next check.
        var pinnedGenerated = generated
        if !cancelled {
            switch finishReason {
            case .eos, .degenerateCycle:
                if !pinnedGenerated.isEmpty { pinnedGenerated.removeLast() }
            case .stoppedBySequence:
                // A token that both completed the stop and is EOS is dropped
                // first: no formatter renders an EOS, so it is never part of
                // the prefix the next turn re-renders.
                if let last = pinnedGenerated.last, settings.eosTokenIds.contains(last) {
                    pinnedGenerated.removeLast()
                }
                // Keep the ids whose text still lies inside the trimmed answer.
                // A mid-sequence stop can land inside a token, in which case
                // this keeps one token FEWER than strictly necessary: the pin is
                // then a shorter prefix, which costs one position on the resume
                // rather than a splice the next turn cannot match.
                while !pinnedGenerated.isEmpty,
                      !text.hasPrefix(decode(pinnedGenerated)) {
                    pinnedGenerated.removeLast()
                }
            default:
                break
            }
        }

        // EOS ends the turn but is not a token the turn GENERATED: the sampler
        // drew it, so it stays in `generatedTokenIds` (the record of what was
        // drawn), but it was never forwarded and no formatter renders it, so it
        // must not be counted. The DeepSeek loop reaches the same count by
        // testing EOS before appending; here the append has to come first
        // because a token that both completes a stop sequence and is EOS keeps
        // the stop rule and the trim needs the token's own text. Counting it
        // made `usage.completion_tokens` one high on every EOS turn.
        let countedTokens = finishReason == .eos ? max(0, generated.count - 1) : generated.count

        return Output(
            generatedTokenIds: generated,
            text: text,
            finishReason: cancelled ? .stopped : finishReason,
            matchedStopSequence: matchedStop,
            tokensGenerated: countedTokens,
            promptTokens: promptTokenIds.count,
            prefixTokensReused: reusable,
            storedPromptTokens: forward.storedPositions,
            forwardedGeneratedTokens: forwardedGenerated,
            pinnedGeneratedTokenIds: pinnedGenerated,
            cancelled: cancelled
        )
    }
}
