//
//  NemoChonkTurn.swift
//  DynaMoE
//
//  The turn loop for a Mistral 5 Nano (NemoChonk) checkpoint: prefill, decode
//  and the stop conditions that end a turn.
//
//  A separate type from `CompletionEngine`'s generic loop, for the reason the
//  DeepSeek and Inkling 2 ports record: that loop binds per-head K/V caches,
//  one QKV projection, a `model.`-rooted catalog, JetSpec trees and packed
//  expert files, none of which describes this architecture (three wide-residual
//  streams, GDP recurrent state, sparse MQA with its indexer, latent MoE).
//
//  Everything the loop needs from the rest of the app arrives as a closure, so
//  this type stays `nonisolated` and is testable without a model, a tokenizer
//  or a GPU:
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
//      prefill CHUNK and every draw.
//
//  Stop conditions: EOS (id 2), the per-turn token cap, the checkpoint's
//  context limit, a caller-supplied stop sequence, the tool-call freeze and a
//  degenerate-cycle guard.
//

import Foundation

// MARK: - Errors

nonisolated public enum NemoChonkTurnError: Error, Equatable, CustomStringConvertible {
    case emptyPrompt
    case promptTooLong(promptTokens: Int, limit: Int)
    case prefillFailed(position: Int, underlying: String)
    case decodeFailed(position: Int, underlying: String)

    public var description: String {
        switch self {
        case .emptyPrompt:
            return "⚠️ Mistral 5 Nano received a prompt that tokenized to 0 tokens."
        case .promptTooLong(let promptTokens, let limit):
            return "⚠️ Mistral 5 Nano needs \(promptTokens) positions but its cache was provisioned for "
                + "\(limit); raise the max-token budget or shorten the prompt."
        case .prefillFailed(let position, let underlying):
            return "❌ Mistral 5 Nano prefill failed at position \(position): \(underlying)"
        case .decodeFailed(let position, let underlying):
            return "❌ Mistral 5 Nano decode failed at position \(position): \(underlying)"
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
nonisolated public protocol NemoChonkPositionForward: AnyObject {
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
    func rollback(to positions: Int)
    /// Whether `rollback(to:)` would leave EXACTLY the state a fresh run to
    /// `positions` holds.
    func rollbackIsExact(to positions: Int) -> Bool
    /// Drops the sequence so the next forward starts at position 0.
    func reset()
    /// Appends one position and returns its logits.
    func forwardToken(_ token: Int, position: Int) throws -> [Float]
    /// Appends one position from an explicit embedding row -- an image row the
    /// vision tower produced -- instead of the token's embedding.
    ///
    /// The reference replaces the `[IMG]` positions of the embedding matrix
    /// with the tower's rows before the three-stream repeat. An executor that
    /// cannot do that refuses by name rather than silently embedding the
    /// `[IMG]` token id.
    func forwardEmbeddingRow(_ row: [Float], token: Int, position: Int) throws -> [Float]
    /// Appends one position WITHOUT the output head, for a prefill position
    /// whose logits are never sampled.
    ///
    /// A prompt of N positions samples only the last one's logits, so the other
    /// N-1 heads are computed and thrown away. The head is the `vocabSize`
    /// projection -- 262,144 x 3,072 BF16, 1.61 GB -- and measured 4.3 ms of a
    /// position on the published checkpoint, so a 256-position prefill pays
    /// ~1.1 s for logits nobody reads.
    ///
    /// The default is the honest one: an executor that has not implemented the
    /// skip runs the head and discards, which is correct and merely slower.
    func forwardTokenWithoutHead(_ token: Int, position: Int) throws
    /// The same skip for an image row.
    func forwardEmbeddingRowWithoutHead(_ row: [Float], token: Int, position: Int) throws
    /// Appends a BLOCK of consecutive positions and returns the LAST one's
    /// logits.
    ///
    /// This is the prefill path. The default is the honest one: run the block
    /// one position at a time through the per-position methods, which is
    /// correct and merely slower. An executor that can batch the dense half of
    /// the graph over the block overrides it -- `NemoChonkMetalForward` does,
    /// and that is the difference between reading a 3,072-wide projection once
    /// per position and once per eight positions.
    ///
    /// `rows` maps a position's index WITHIN the block to an explicit
    /// embedding row; every other position embeds its token.
    ///
    /// `needsLogits` says whether the LAST position of the block is the last
    /// prompt position, i.e. whether its logits are sampled. A block that does
    /// not end the prompt returns nil and skips the head.
    func forwardBlock(
        tokens: [Int], rows: [Int: [Float]], needsLogits: Bool
    ) throws -> [Float]?
}

public extension NemoChonkPositionForward {
    /// Conservative default: nothing is provably resident, so nothing is skipped.
    /// A wrong resume mixes two sequences with no error anywhere, which is worse
    /// than re-prefilling.
    func reusablePrefix(proposedPrefix: Int, promptTokenIds: [Int]) -> Int { 0 }

    /// Nothing here can be unwound, so the prefix is given up rather than
    /// truncated: a cache left holding rows past the reuse point is two mixed
    /// sequences, and re-prefilling is merely slower.
    func rollback(to positions: Int) { reset() }

    /// And nothing here can prove the target state either, which is the same
    /// default said the other way round.
    func rollbackIsExact(to positions: Int) -> Bool { false }

    /// Conservative default: an executor that has not implemented image rows
    /// refuses rather than embedding the `[IMG]` token id, which would read as
    /// a model that ignores pictures.
    func forwardEmbeddingRow(_ row: [Float], token: Int, position: Int) throws -> [Float] {
        throw NemoChonkForwardError.unsupported(
            "this executor cannot place an image row at position \(position)"
        )
    }

    /// Conservative default: run the head and discard its logits. Correct, and
    /// merely slower than an executor that can skip it.
    func forwardTokenWithoutHead(_ token: Int, position: Int) throws {
        _ = try forwardToken(token, position: position)
    }

    /// The same default for an image row.
    func forwardEmbeddingRowWithoutHead(_ row: [Float], token: Int, position: Int) throws {
        _ = try forwardEmbeddingRow(row, token: token, position: position)
    }

    /// The honest default: the block one position at a time. Only the last
    /// position's logits are returned, and only when `needsLogits` says they
    /// are sampled.
    func forwardBlock(
        tokens: [Int], rows: [Int: [Float]], needsLogits: Bool
    ) throws -> [Float]? {
        var logits: [Float]?
        let base = storedPositions
        for (slot, token) in tokens.enumerated() {
            let position = base + slot
            let isLast = slot == tokens.count - 1
            let runsHead = isLast && needsLogits
            if let row = rows[slot] {
                if runsHead {
                    logits = try forwardEmbeddingRow(row, token: token, position: position)
                } else {
                    try forwardEmbeddingRowWithoutHead(row, token: token, position: position)
                }
            } else if runsHead {
                logits = try forwardToken(token, position: position)
            } else {
                try forwardTokenWithoutHead(token, position: position)
            }
        }
        return logits
    }
}

// MARK: - The host forward as a position source

extension NemoChonkCPUForward: NemoChonkPositionForward {
    // `positionLimit` and `storedPositions` are already declared on the class.

    /// What the host cache provably holds: the sequence's own token history
    /// against the prompt. See `NemoChonkSequenceState.reusablePrefix`.
    public func reusablePrefix(proposedPrefix: Int, promptTokenIds: [Int]) -> Int {
        sequence.reusablePrefix(proposedPrefix: proposedPrefix, promptTokenIds: promptTokenIds)
    }

    /// Whether `rollback(to:)` would leave EXACTLY the state a fresh run to
    /// `positions` holds. Only the no-op target is exact: the GDP recurrence
    /// cannot be unwound. The turn runner reads this before calling `rollback`,
    /// and a false answer sends it to `reset()` instead.
    public func rollbackIsExact(to positions: Int) -> Bool {
        sequence.rollbackIsExact(to: positions)
    }

    /// Drops the sequence so the next forward starts at position 0.
    ///
    /// A shorter target is not reachable exactly (see `rollbackIsExact`), so
    /// this is `reset()`: a cache left holding rows past the reuse point is two
    /// mixed sequences, and re-prefilling is merely slower.
    public func rollback(to positions: Int) {
        guard positions == sequence.positions else {
            reset()
            return
        }
    }
}

// MARK: - Runner

nonisolated public enum NemoChonkTurnRunner {
    /// Positions per prefill block. The block GEMV keeps one accumulator pair
    /// per position, named rather than indexed, so the width is a kernel
    /// constant (`NemoChonkMetalForward.maxBlockSlots`); a chunk is run as
    /// blocks of this width, and the last block may be shorter.
    static let prefillBlockWidth = 8


    /// What one turn needs from the caller's settings.
    struct Settings: Sendable, Equatable {
        public var temperature: Float
        public var topP: Float
        public var minP: Float
        public var topK: Int
        public var repetitionPenalty: Float
        public var presencePenalty: Float
        public var maxTokens: Int
        /// Every id that ends the turn. The checkpoint's own list, not a guess:
        /// `</s>` is id 2.
        public var eosTokenIds: [UInt32]
        public var stopSequences: [String]

        public init(
            temperature: Float = 0.7,
            topP: Float = 0.95,
            minP: Float = 0,
            topK: Int = 0,
            repetitionPenalty: Float = 1,
            presencePenalty: Float = 0,
            maxTokens: Int = 4096,
            eosTokenIds: [UInt32] = [2],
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
        /// generated token that was FORWARDED.
        public var storedPromptTokens: Int
        /// How many of those positions are the turn's own generated rows.
        public var forwardedGeneratedTokens: Int
        /// The generated ids a pin may carry, i.e. the ones the next turn
        /// re-renders.
        public var pinnedGeneratedTokenIds: [UInt32]
        public var cancelled: Bool
    }

    /// Runs one turn.
    ///
    /// - Parameters:
    ///   - forward: the executor. Its cache is reset unless `prefixTokens` says
    ///     part of this prompt is resident.
    ///   - promptTokenIds: the rendered prompt, already tokenized.
    ///   - prefixTokens: leading prompt positions the cache already holds.
    ///   - settings: sampling and the turn's stop conditions.
    ///   - sample: draws one id from a position's logits, given the ids so far.
    ///   - constrain: rewrites a position's logits in place, with the text
    ///     decoded so far. Masked tokens are `-inf`, so it is destructive.
    ///   - shouldFreeze: `(text) -> completes a tool call`. Called after each
    ///     appended token.
    ///   - decode: decodes the generated sequence so far.
    ///   - onPrefill: `(positions done, total)`, both relative to the reused
    ///     prefix.
    ///   - onText: `(text, tokens generated)` at most once per token.
    ///   - isCancelled: consulted before every prefill CHUNK and every draw.
    ///   - prefillChunk: positions per chunk for the progress report and the
    ///     cancellation check. It never changes WHAT runs.
    static func run(
        forward: any NemoChonkPositionForward,
        promptTokenIds: [Int],
        prefixTokens: Int = 0,
        prefillChunk: Int = 8,
        settings: Settings,
        sample: ([Float], [UInt32]) -> UInt32,
        constrain: (inout [Float], String) -> Void = { _, _ in },
        shouldFreeze: (String) -> Bool = { _ in false },
        decode: ([UInt32]) -> String,
        imageRows: [Int: [Float]] = [:],
        onPrefill: (Int, Int) -> Void = { _, _ in },
        onText: (String, Int) -> Void = { _, _ in },
        isCancelled: () -> Bool = { false }
    ) throws -> Output {
        let limit = forward.positionLimit
        guard !promptTokenIds.isEmpty else { throw NemoChonkTurnError.emptyPrompt }
        guard promptTokenIds.count <= limit else {
            throw NemoChonkTurnError.promptTooLong(promptTokens: promptTokenIds.count, limit: limit)
        }
        // The proposal is advisory: the executor knows what it actually holds.
        // An image turn always starts from position 0: the prefix rule is keyed
        // on TOKEN IDS only, and any two pictures of the same grid expand to
        // identical image token ids, so a token match cannot tell a changed
        // picture from the old one. A caller that passes both `prefixTokens`
        // and `imageRows` must not skip prefill over the span.
        let proposed = imageRows.isEmpty
            ? max(0, min(prefixTokens, promptTokenIds.count - 1))
            : 0
        var reusable = proposed > 0
            ? forward.reusablePrefix(proposedPrefix: proposed, promptTokenIds: promptTokenIds)
            : 0
        // The protocol promises how much can be SKIPPED, not that a position is
        // left: the last prompt position is always run.
        reusable = min(reusable, max(0, promptTokenIds.count - 1))
        if reusable > 0, forward.storedPositions != reusable {
            if forward.rollbackIsExact(to: reusable) {
                forward.rollback(to: reusable)
            }
            if forward.storedPositions != reusable { reusable = 0 }
        }
        if reusable == 0 { forward.reset() }

        // Prefill: every prompt position from the reused prefix runs; the last
        // one's logits are the first draw's.
        var logits: [Float] = []
        let chunk = max(1, prefillChunk)
        var position = reusable
        while position < promptTokenIds.count {
            // Overflow-safe: `position + chunk` on a caller-supplied prompt
            // length would trap on a gigantic `prefillChunk`.
            let (proposedEnd, chunkOverflow) = position.addingReportingOverflow(chunk)
            let end = chunkOverflow ? promptTokenIds.count : min(proposedEnd, promptTokenIds.count)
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
            // The chunk is run as BLOCKS of at most `NemoChonkMetalForward.maxBlockSlots`
            // positions: the dense half of the graph runs once per block, so a
            // 3,072-wide projection is read once per eight positions rather
            // than once per position. Only the LAST prompt position's logits
            // are ever sampled, so only the block that holds it runs the head.
            var blockStart = position
            while blockStart < end {
                // `blockStart + width` is bounded by the prompt length, which
                // is a caller-supplied array's count; use the overflow-safe
                // form so a gigantic prompt cannot trap here.
                let (proposedEnd, overflow) = blockStart.addingReportingOverflow(
                    Self.prefillBlockWidth
                )
                let blockEnd = overflow ? end : min(proposedEnd, end)
                let tokens = Array(promptTokenIds[blockStart..<blockEnd])
                var rows: [Int: [Float]] = [:]
                for index in blockStart..<blockEnd {
                    if let row = imageRows[index] { rows[index - blockStart] = row }
                }
                do {
                    let needsLogits = blockEnd == promptTokenIds.count
                    let blockLogits = try forward.forwardBlock(
                        tokens: tokens, rows: rows, needsLogits: needsLogits
                    )
                    if let blockLogits {
                        logits = blockLogits
                    } else if needsLogits {
                        // The last prompt position's logits are the first
                        // draw's. An executor that answered nil there would
                        // leave `sample` with an empty vector, which reads
                        // as no choice at all; refuse by name instead.
                        throw NemoChonkForwardError.unsupported(
                            "the executor returned no logits for the last prompt position"
                        )
                    }
                } catch {
                    throw NemoChonkTurnError.prefillFailed(
                        position: blockStart, underlying: "\(error)"
                    )
                }
                blockStart = blockEnd
            }
            position = end
            onPrefill(position - reusable, promptTokenIds.count - reusable)
        }

        var generated: [UInt32] = []
        var text = ""
        var finishReason: TurnFinishReason = .lengthCapped
        var matchedStop: String?
        var cancelled = false
        var recent: [UInt32] = []
        var forwardedGenerated = 0

        while generated.count < settings.maxTokens {
            if isCancelled() { cancelled = true; break }
            let nextPosition = promptTokenIds.count + generated.count
            if nextPosition >= limit { finishReason = .lengthCapped; break }
            var constrained = logits
            constrain(&constrained, text)
            let token = sample(constrained, generated)
            generated.append(token)
            // The EOS id is a stop signal, not text: tekken's decode keeps
            // special tokens, so decoding the full sequence would end every
            // bare-prose answer with `</s>`. That literal then went into
            // `responseText` and the streaming frames, and history replay
            // appended another `</s>` after it (`...Hello</s></s>`), losing
            // the pin. A sequence that ends on EOS is therefore decoded without
            // it.
            let isEos = settings.eosTokenIds.contains(token)
            let visible: [UInt32] = isEos ? Array(generated.dropLast()) : generated
            // Re-decoded in whole: a BPE boundary can split a multi-byte
            // character, and a partial sequence decodes to U+FFFD. The
            // placeholder is held back one frame, as the DeepSeek runner does.
            let decoded = decode(visible)
            var shown = decoded.hasSuffix("\u{FFFD}") ? String(decoded.dropLast()) : decoded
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
            // EOS ends the turn BEFORE the frame is emitted: the EOS's own
            // text is not part of the answer, so the last frame is the answer
            // as decoded without it.
            if isEos, matchedStop == nil {
                text = shown
                finishReason = .eos
                // The EOS is a stop signal, not a token the turn generated:
                // `Output.tokensGenerated` excludes it, so the frame must too
                // or the UI telemetry reads one more token than the result.
                onText(text, max(0, generated.count - 1))
                break
            }
            text = shown
            onText(text, generated.count)
            if matchedStop != nil { break }
            if shouldFreeze(text) {
                finishReason = .toolFreeze
                break
            }
            recent.append(token)
            if recent.count > 64 { recent.removeFirst() }
            if recent.count >= 24,
               TurnTextSplitter.detectDegenerateCycle(tokenIds: recent, decodeUnit: decode) != nil {
                finishReason = .degenerateCycle
                break
            }
            do {
                logits = try forward.forwardToken(Int(token), position: nextPosition)
                forwardedGenerated += 1
            } catch {
                throw NemoChonkTurnError.decodeFailed(position: nextPosition, underlying: "\(error)")
            }
        }

        // A pin may carry only ids whose text the NEXT turn re-renders.
        var pinnedGenerated = generated
        if !cancelled {
            switch finishReason {
            case .eos, .degenerateCycle:
                if !pinnedGenerated.isEmpty { pinnedGenerated.removeLast() }
            case .stoppedBySequence:
                if let last = pinnedGenerated.last, settings.eosTokenIds.contains(last) {
                    pinnedGenerated.removeLast()
                }
                while !pinnedGenerated.isEmpty,
                      !text.hasPrefix(decode(pinnedGenerated)) {
                    pinnedGenerated.removeLast()
                }
            default:
                break
            }
        }

        let countedTokens: Int
        if finishReason == .eos {
            countedTokens = max(0, generated.count - 1)
        } else if finishReason == .stoppedBySequence, let last = generated.last,
                  settings.eosTokenIds.contains(last) {
            countedTokens = max(0, generated.count - 1)
        } else {
            countedTokens = generated.count
        }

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
