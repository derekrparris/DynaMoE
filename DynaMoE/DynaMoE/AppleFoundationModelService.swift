//
//  AppleFoundationModelService.swift
//  DynaMoE
//
//  Created by Derek Parris on 10/5/26.
//

import Foundation
#if canImport(FoundationModels)
import FoundationModels
#endif

/// The system on-device Apple Foundation Model, surfaced as a DynaMoE chat
/// backend (macOS 26 or later with Apple Intelligence enabled).
///
/// This is the only file in the app that imports the FoundationModels
/// framework. Everything a caller needs — virtual model discovery, live
/// availability, streaming chat turns, and one-shot completions — is
/// reachable through availability-safe APIs, so no call site needs its own
/// `#available(macOS 26.0, *)` dance. `respondOnce` is deliberately free of
/// chat-UI state: the planned long-context summarization/compaction feature
/// will call it to compress other models' sessions without touching any view.
public enum AppleFoundationModelService {

    // MARK: - Virtual Model Identity

    /// Stable id for the virtual registry entry. Persisted as the session,
    /// default, and last-used model id exactly like a real snapshot model.
    nonisolated public static let modelId = "apple-foundation-model-ondevice"

    /// Sentinel standing in for a weights snapshot path. `installedModelPath`
    /// carries this while the system model is the active backend, and session
    /// model fields persist it; deliberately not a filesystem path so it can
    /// never collide with a real snapshot directory.
    nonisolated public static let modelPath = "apple-foundation-model://on-device"

    nonisolated public static let displayName = "Apple Foundation Model (On-Device)"

    /// Approximate size of one on-device session's context window, in
    /// characters at the service's own 4-chars-per-token estimate (about 4k
    /// tokens) and shared by everything a turn sends: persona, output rules,
    /// history block, the newest prompt, and the response.
    /// `historyCharBudget` derives the share of it history may use.
    nonisolated public static let sessionContextChars = 16_000

    /// The on-device model rejects response budgets that cannot fit its small
    /// context window, and DynaMoE's global token ceiling defaults far above
    /// what it can serve in one turn, so clamp the profile's value into a
    /// range the system model will always accept.
    nonisolated public static let maxResponseTokenCeiling = 2048

    /// The virtual registry entry for the system model. Appears at the top of
    /// the chat model picker and Settings whenever the OS can host the
    /// framework; Apple Intelligence availability is checked live at use time.
    /// `lastModified` is a fixed epoch: the entry has no file on disk, so a
    /// per-call Date() would make every scan look like a newly changed model.
    public static func makeDiscoveredModel() -> DiscoveredModel {
        DiscoveredModel(
            id: modelId,
            displayName: displayName,
            author: "Apple",
            repoId: "apple/foundation-model",
            snapshotPath: modelPath,
            weightsEntryPath: modelPath,
            sizeBytes: 0,
            formattedSize: "On-Device",
            architectureName: "AppleFoundationModel",
            isMoE: false,
            hasTokenizer: false,
            lastModified: Date(timeIntervalSince1970: 0),
            quantization: nil,
            rawModelType: "apple-afm",
            supportsThinking: false
        )
    }

    // MARK: - Availability

    public enum AvailabilityStatus: Equatable, Sendable {
        /// Ready to generate.
        case ready
        /// The framework is present but Apple Intelligence cannot serve requests right now.
        case unavailable(reasonText: String)
        /// The OS is older than macOS 26 (or the framework was absent at build time).
        case frameworkUnavailable
    }

    /// Whether this OS can host the framework at all. Used to decide whether
    /// the virtual model entry is offered; says nothing about Apple
    /// Intelligence enablement (`checkAvailability()` covers that). Gated on
    /// the compile-time framework check like every generation call here: a
    /// binary built without FoundationModels must not advertise the backend
    /// on a Mac that later runs macOS 26, when every turn would fall through
    /// to `frameworkUnavailable`.
    nonisolated public static var isOSCompatible: Bool {
        #if canImport(FoundationModels)
        if #available(macOS 26.0, *) { return true }
        #endif
        return false
    }

    /// Live availability of the on-device model: device eligibility, Apple
    /// Intelligence enablement, and model readiness (the OS downloads the model
    /// in the background after Apple Intelligence is first turned on).
    public nonisolated static func checkAvailability() -> AvailabilityStatus {
        #if canImport(FoundationModels)
        if #available(macOS 26.0, *) {
            switch SystemLanguageModel.default.availability {
            case .available:
                return .ready
            case .unavailable(.deviceNotEligible):
                return .unavailable(reasonText: "This Mac does not support Apple Intelligence.")
            case .unavailable(.appleIntelligenceNotEnabled):
                return .unavailable(reasonText: "Turn on Apple Intelligence in System Settings to use the on-device model.")
            case .unavailable(.modelNotReady):
                return .unavailable(reasonText: "Apple Intelligence is still preparing its on-device model. Keep the Mac connected to power and Wi-Fi; this finishes in the background.")
            case .unavailable:
                return .unavailable(reasonText: "Apple Intelligence is not available on this Mac right now.")
            }
        }
        #endif
        return .frameworkUnavailable
    }

    /// Convenience for call sites that only need a yes/no.
    public static var isAvailable: Bool {
        if case .ready = checkAvailability() { return true }
        return false
    }

    // MARK: - Generation (macOS 26+, gated at runtime)

    /// Streams one chat turn from the on-device model. `onPartial` receives the
    /// response text revealed so far. The system API emits snapshots in coarse
    /// bursts — whole words or phrases at a time — which for a model this fast
    /// lands on screen as chunky jumps, so the text is instead re-revealed at a
    /// paced typewriter cadence: every `revealTickNanoseconds` the visible
    /// prefix advances by `revealStep(forBacklog:)` characters. The stream
    /// buffers new snapshots while earlier text types out, so pacing never
    /// delays the model. Returns the final full text. Errors (guardrails,
    /// context overflow) propagate to the caller, which keeps any partial text
    /// already delivered through `onPartial`.
    @discardableResult
    public static func streamChatTurn(
        prompt: String,
        instructions: String?,
        temperature: Double?,
        maximumResponseTokens: Int?,
        onPartial: ((String) -> Void)? = nil
    ) async throws -> String {
        #if canImport(FoundationModels)
        if #available(macOS 26.0, *) {
            let options = GenerationOptions(
                temperature: clampTemperature(temperature),
                maximumResponseTokens: clampMaximumResponseTokens(maximumResponseTokens)
            )
            let session = LanguageModelSession(instructions: instructions)
            let stream = session.streamResponse(to: prompt, options: options)
            var iterator = stream.makeAsyncIterator()
            var cumulativeText = ""
            // Cached character count. String.count walks grapheme boundaries, so
            // computing it inside the reveal loop would rescan the whole
            // snapshot on every tick; count each snapshot exactly once instead.
            var cumulativeCount = 0
            var displayedText = ""
            var displayedCount = 0
            while true {
                if Task.isCancelled { break }
                // Reveal what has already arrived at the paced cadence before
                // pulling the next buffered snapshot.
                while displayedCount < cumulativeCount {
                    if Task.isCancelled { break }
                    let backlog = cumulativeCount - displayedCount
                    displayedCount += min(revealStep(forBacklog: backlog), backlog)
                    displayedText = String(cumulativeText.prefix(displayedCount))
                    onPartial?(displayedText)
                    try? await Task.sleep(nanoseconds: revealTickNanoseconds)
                }
                do {
                    guard let snapshot = try await iterator.next() else { break }
                    // A model that thinks it is continuing a transcript opens
                    // with speaker labels; strip any so replies read clean.
                    let normalized = stripLeadingSpeakerLabel(snapshot.content)
                    // Stripping can retract text the reveal already typed out:
                    // "Assistant" types out, then the next snapshot completes
                    // the label as "Assistant:" and normalizes shorter. A
                    // cursor left past characters the reply no longer has
                    // would swallow the real reply's opening characters whole,
                    // so when the displayed prefix is gone, clear it and start
                    // the reveal over from the actual text.
                    if !normalized.hasPrefix(displayedText) {
                        displayedText = ""
                        displayedCount = 0
                        onPartial?("")
                    }
                    cumulativeText = normalized
                    cumulativeCount = normalized.count
                } catch {
                    // Cancellation surfaces as an error from the iterator; end
                    // the reveal quietly so the caller keeps the partial text.
                    if Task.isCancelled { break }
                    throw error
                }
            }
            return cumulativeText
        }
        #endif
        throw AppleFoundationModelUnavailableError(
            reason: "Apple Foundation Model requires macOS 26 or later."
        )
    }

    /// One-shot completion with no chat-session coupling, intended for
    /// non-interactive callers — the conversation-compaction feature calls this
    /// to compress history into summaries. The optional response cap is clamped
    /// exactly like the streaming path's.
    public static func respondOnce(
        prompt: String,
        instructions: String? = nil,
        temperature: Double? = nil,
        maximumResponseTokens: Int? = nil
    ) async throws -> String {
        #if canImport(FoundationModels)
        if #available(macOS 26.0, *) {
            let options = GenerationOptions(
                temperature: clampTemperature(temperature),
                maximumResponseTokens: clampMaximumResponseTokens(maximumResponseTokens)
            )
            let session = LanguageModelSession(instructions: instructions)
            let response = try await session.respond(to: prompt, options: options)
            return response.content
        }
        #endif
        throw AppleFoundationModelUnavailableError(
            reason: "Apple Foundation Model requires macOS 26 or later."
        )
    }

    /// Warms the on-device model so the first turn does not pay spin-up
    /// latency. Fire-and-forget; safe to call on every activation.
    public static func prewarm() {
#if canImport(FoundationModels)
        if #available(macOS 26.0, *) {
            if case .ready = checkAvailability() {
                LanguageModelSession().prewarm()
            }
        }
        #endif
    }

    // MARK: - Conversation Compaction (manual "/compact")

    /// Character budget for one chunk of the evicted transcript handed to the
    /// summarizer. This is the ceiling: the working budget is derived per
    /// request by `compactionChunkCharBudget`, because compaction is
    /// destructive and a digest pass must never drop a turn to fit. A longer
    /// history is split across several merge passes instead; a history longer
    /// than `maximumCompactionChunks` passes is summarized as a bounded
    /// excerpt (head and tail), and the transcript says how much middle
    /// history was omitted. The old rule truncated a single oversized turn;
    /// turns are split now, so the bound is on the number of passes.
    nonisolated public static let compactionTranscriptCharBudget = 6_000

    /// The most chunks one compaction may hand the summarizer.
    ///
    /// Each chunk is one billed request on the cloud path and one long
    /// on-device pass, and the number of chunks grows with the transcript, not
    /// with the number of turns: a 1 MB paste at a 4,000-character cloud
    /// budget was roughly 250 requests for one compaction. Eight bounds a
    /// compaction at nine requests (seven older-history merges, the summary
    /// pass and the recap), which is enough to fold away a long conversation at
    /// the on-device budget. When the transcript needs more, the chunker keeps
    /// the head and tail and puts an explicit omission note between them, so
    /// the summary says what it never saw instead of silently losing the
    /// middle of the history it is about to delete.
    nonisolated public static let maximumCompactionChunks = 8

    /// Cap on any single serialized tool result inside a compaction transcript
    /// turn. Tool outputs can run to tens of thousands of characters; the
    /// digest passes need the outcome, not the full dump, and an uncapped
    /// result would crowd every other turn out of the chunk budget.
    nonisolated public static let compactionToolResultCharBudget = 1_000

    /// Response budget for the rolling general summary: it must stay concise
    /// because it is re-fed at every later compaction for its whole life.
    nonisolated public static let compactionSummaryResponseTokens = 768

    /// Response budget for the detailed recent-work recap: completeness of the
    /// most recent work beats brevity, so this is the larger of the two.
    nonisolated public static let compactionRecapResponseTokens = 1_024

    /// Cap on the user's optional `/compact` focus text. The focus rides in
    /// both pass instructions, which are fixed occupants of the summarizer's
    /// window; an unbounded focus could fill the window by itself and force
    /// every digest pass to overflow.
    nonisolated public static let maxCompactionFocusChars = 1_000

    /// Derives the character budget one chunk of the evicted transcript may
    /// occupy in a digest pass, the same accounting `historyCharBudget` does
    /// for chat turns: every fixed occupant of the request window (the prior
    /// standing summary, the prior recap, the pass instructions including any
    /// user focus, and the response reservation) is counted first and the
    /// chunk gets the remainder. A fixed chunk size could push a repeat
    /// compaction past the window exactly the way the old flat history share
    /// did. The result is capped by `compactionTranscriptCharBudget` so a
    /// fresh session does not stuff the whole window into one enormous prompt,
    /// and never exceeds the window's remainder. A non-positive remainder
    /// means the fixed digest and instruction content already fills the
    /// window: that is reported as `0` so the caller refuses with a clear
    /// message, instead of flooring to a chunk that guarantees an overflow.
    nonisolated public static func compactionChunkCharBudget(
        previousSummary: String?,
        previousRecap: String?,
        instructions: String,
        maximumResponseTokens: Int?
    ) -> Int {
        let responseTokens = clampMaximumResponseTokens(maximumResponseTokens) ?? maxResponseTokenCeiling
        let summaryChars = (previousSummary ?? "").trimmingCharacters(in: .whitespacesAndNewlines).count
        let recapChars = (previousRecap ?? "").trimmingCharacters(in: .whitespacesAndNewlines).count
        // Block separators and the prompt's fixed labels ("Previous standing
        // summary of everything older:", "Previous detailed recap of the
        // recently covered work:", "Conversation excerpt to fold in, oldest
        // first:") live in this pad.
        let reserved = responseTokens * 4 + summaryChars + recapChars + instructions.count + 192
        let remaining = sessionContextChars - reserved
        guard remaining > 0 else { return 0 }
        return min(compactionTranscriptCharBudget, remaining)
    }

    /// Assembles the prompt for the rolling-summary pass: the previous standing
    /// summary and the previous recap (all of which merge forward), plus the
    /// transcript of the messages this compact is removing.
    nonisolated public static func compactionPrompt(
        previousSummary: String?,
        previousRecap: String?,
        evictedTranscript: String
    ) -> String {
        var blocks: [String] = []
        let general = (previousSummary ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if !general.isEmpty {
            blocks.append("Previous standing summary of everything older:\n\(general)")
        }
        let detail = (previousRecap ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if !detail.isEmpty {
            blocks.append("Previous detailed recap of the recently covered work:\n\(detail)")
        }
        let excerpt = evictedTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
        blocks.append(excerpt.isEmpty
            ? "Conversation excerpt: (the transcript came back empty)"
            : "Conversation excerpt to fold in, oldest first:\n\(excerpt)")
        return blocks.joined(separator: "\n\n")
    }

    /// Instructions for the rolling general summary: merge the previous
    /// standing summary and recap with the evicted excerpt into one updated
    /// standing context that survives the next compaction. Ordered priorities
    /// keep what actually moves the work forward; everything else gives way.
    nonisolated public static func compactionSummaryInstructions(focus: String?) -> String {
        var parts: [String] = []
        parts.append(
            "You maintain the standing summary of a long-running developer conversation between the user and DynaMoE, an AI coding assistant. "
                + "Merge the previous standing summary and the previous recap (if present) with the conversation excerpt into ONE updated standing summary "
                + "that a future assistant can continue the work from. "
                + "Prioritize, in order: the user's overall goals and current task; decisions made and their reasons; file paths, directories, and code being worked on; "
                + "commands and configurations that mattered; errors or blockers and their current status; open threads and concrete next steps. "
                + "Drop small talk, restatements, and anything superseded by later turns. Write compact prose with short bullet lines where lists aid scanning, "
                + "and be precise rather than vague. Do not invent facts that are not present. "
                // The chunker bounds one compaction at `maximumCompactionChunks`
                // excerpts and puts a note where it dropped the middle. The
                // digest is what survives, so it has to carry that fact forward
                // rather than reading as a complete account of the history.
                + "If the excerpt contains a compaction note that middle history was omitted, say so in the summary rather than implying you read it. "
                + "Reply with the updated summary only — no preamble, no questions."
        )
        let cleaned = clampCompactionFocus(focus)
        if !cleaned.isEmpty {
            parts.append("Extra emphasis from the user for this compaction: \(cleaned)")
        }
        return parts.joined(separator: "\n\n")
    }

    /// Instructions for the detailed recent-work recap: reconstruct everything
    /// worth keeping from the turns this compaction removes, at full fidelity —
    /// it is what keeps the most recent work detailed while the standing
    /// summary stays small.
    nonisolated public static func compactionRecapInstructions(focus: String?) -> String {
        var parts: [String] = []
        parts.append(
            "Reconstruct, in detail, what the user has been working on in the conversation excerpt below: the most recent work last. "
                + "Include actual file paths, command lines, API and function names, short code snippets where they matter, exact error messages, "
                + "configuration values, decisions taken, and which threads are left open. "
                + "Completeness beats brevity — this recap replaces the removed messages for the immediate future of the conversation. "
                + "Do not editorialize or invent facts that are not present. Reply with the recap only — no preamble, no questions."
        )
        let cleaned = clampCompactionFocus(focus)
        if !cleaned.isEmpty {
            parts.append("Extra emphasis from the user for this recap: \(cleaned)")
        }
        return parts.joined(separator: "\n\n")
    }

    /// Trims and bounds the user's optional `/compact` focus so it cannot fill
    /// the summarizer's window through the pass instructions alone.
    nonisolated static func clampCompactionFocus(_ focus: String?) -> String {
        let trimmed = (focus ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count > maxCompactionFocusChars else { return trimmed }
        return String(trimmed.prefix(maxCompactionFocusChars))
    }

    /// Serializes one message as a transcript turn for compaction. Unlike the
    /// chat-history builder, compaction is destructive: whatever this skips
    /// is gone for good once the history is replaced, so structured tool calls
    /// ride along with their arguments and results, the same records the
    /// weights history reconstruction replays, with each result capped at
    /// `compactionToolResultCharBudget` characters. System messages are UI
    /// notices rather than conversation, and skipped gesture calls carry no
    /// information, so both stay out. Returns nil when a message holds
    /// nothing worth keeping, which is what "nothing to compact" keys on.
    nonisolated public static func compactionTranscriptTurn(for message: ChatMessage) -> String? {
        // A prompt-only row is relay machinery the model reads for one turn:
        // it is not conversation, and folding "User: [subagent report]…" into
        // the permanent digest invents a turn the operator never sent.
        guard message.role != .system, message.isPromptOnly != true else { return nil }
        var parts: [String] = []
        let speaker = message.role == .user ? "User" : "Assistant"
        let content = stripLeadingSpeakerLabel(message.content)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if !content.isEmpty {
            parts.append("\(speaker): \(content)")
        }
        // A picture is part of the turn even when the text is empty, and the
        // compact that follows DELETES the row it summarises. Dropping the
        // attachment with the row loses the one fact the summary could carry:
        // that an image was discussed. A metadata notice is what a later
        // transcript render does for a history the model cannot see
        // (`buildConversationTranscript`), so this is the same treatment for a
        // turn that has no text at all.
        if let attachments = message.attachments, !attachments.isEmpty {
            let noun = attachments.count == 1 ? "image" : "images"
            parts.append(
                "\(speaker) shared \(attachments.count) \(noun) (not included in this summary)"
            )
        }
        if let calls = message.toolCalls, !calls.isEmpty {
            for call in calls where !call.isGesture {
                let arguments = call.arguments
                    .sorted(by: { $0.key < $1.key })
                    .map { "\($0.key)=\"\($0.value)\"" }
                    .joined(separator: ", ")
                var line = "Tool call \(call.name)(\(arguments))"
                if let result = call.output ?? call.error {
                    let label = call.output != nil ? "result" : "error"
                    if result.count > compactionToolResultCharBudget {
                        let omitted = result.count - compactionToolResultCharBudget
                        line += " \(label): \(result.prefix(compactionToolResultCharBudget)) […\(label) truncated, \(omitted) characters omitted]"
                    } else {
                        line += " \(label): \(result)"
                    }
                }
                parts.append(line)
            }
        }
        guard !parts.isEmpty else { return nil }
        return parts.joined(separator: "\n")
    }

    /// Groups serialized compaction turns into chunks the summarizer can
    /// digest one request at a time, oldest first, whole turns per chunk.
    /// Every chunk stays within `charBudget` characters; a turn too large for
    /// any chunk is SPLIT across as many chunks as it needs rather than cut
    /// short, because the compact that follows deletes the messages it never
    /// summarized.
    ///
    /// `maximumChunks` bounds the passes one compaction may spend. A
    /// transcript that needs more is returned as a bounded EXCERPT: the head
    /// and the tail of the history, with a marker between them naming how much
    /// middle history was omitted. That is the only honest way to bound the
    /// spend — the messages are deleted either way, so the summary has to say
    /// what it never saw rather than quietly pretending it covered everything.
    /// Empty when the conversation holds nothing worth keeping.
    nonisolated public static func buildCompactionTranscriptChunks(
        from messages: [ChatMessage],
        excludingMessageIds: Set<UUID> = [],
        charBudget: Int,
        maximumChunks: Int = AppleFoundationModelService.maximumCompactionChunks
    ) -> [String] {
        guard charBudget > 0, maximumChunks > 0 else { return [] }
        var chunks: [String] = []
        var current: [String] = []
        var usedChars = 0
        func flush() {
            guard !current.isEmpty else { return }
            chunks.append(current.joined(separator: "\n\n"))
            current = []
            usedChars = 0
        }
        for message in messages {
            if excludingMessageIds.contains(message.id) { continue }
            guard let turn = compactionTranscriptTurn(for: message) else { continue }
            // One turn becoming several chunks is safe for the summary: the
            // passes carry their predecessor's digest forward, so the turn is
            // read in order across them. A truncated turn is not recoverable:
            // its tail is deleted with the message it came from.
            for slice in compactionTranscriptSlices(of: turn, charBudget: charBudget) {
                if usedChars + slice.count + 2 > charBudget { flush() }
                current.append(slice)
                usedChars += slice.count + 2
            }
        }
        flush()
        return boundedCompactionChunks(
            chunks,
            maximumChunks: maximumChunks,
            charBudget: charBudget
        )
    }

    /// Keeps a head and a tail of the history when there are more chunks than
    /// one compaction may summarize, and says what it dropped.
    ///
    /// The middle is what goes, not the oldest: the newest work is what the
    /// detailed recap reconstructs, and the head is where a conversation's
    /// goals and setup live. The note rides the first tail chunk, so it arrives
    /// in the pass immediately after the omitted stretch — the point where the
    /// summarizer would otherwise read two disconnected excerpts as contiguous.
    /// When prepending the note would push that chunk past `charBudget`, the
    /// oldest prefix of `tail[0]` is folded into `omittedChars` so every
    /// returned chunk still respects the derived budget. The result never
    /// exceeds `maximumChunks`, so this cannot spend an extra request to say it
    /// spent fewer.
    nonisolated static func boundedCompactionChunks(
        _ chunks: [String],
        maximumChunks: Int,
        charBudget: Int
    ) -> [String] {
        guard maximumChunks > 0, chunks.count > maximumChunks else { return chunks }
        // A third head, the rest tail. `min(..., maximumChunks - 1)` keeps at
        // least one tail chunk for the note to ride, including when a caller
        // asks for a single chunk.
        let headCount = min(max(1, maximumChunks / 3), maximumChunks - 1)
        let tailCount = maximumChunks - headCount
        let omitted = chunks[headCount..<(chunks.count - tailCount)]
        var omittedChars = omitted.reduce(0) { $0 + $1.count + 2 }
        var tail = Array(chunks.suffix(tailCount))
        let posixNumber = IntegerFormatStyle<Int>.number.locale(Locale(identifier: "en_US_POSIX"))
        func makeNote(_ count: Int) -> String {
            "… [Compaction note: \(count.formatted(posixNumber)) characters of middle history "
                + "were omitted here (one compaction reads at most \(maximumChunks) excerpts). Do not "
                + "imply that omitted work was covered.] …"
        }
        var note = makeNote(omittedChars)
        if charBudget > 0, note.count + 2 + tail[0].count > charBudget {
            if charBudget > note.count + 2 {
                let initialRoom = charBudget - note.count - 2
                let extraDropped = max(0, tail[0].count - initialRoom)
                if extraDropped > 0 {
                    omittedChars += extraDropped
                    note = makeNote(omittedChars)
                }
                let room = max(0, charBudget - note.count - 2)
                tail[0] = room > 0
                    ? (note + "\n\n" + String(tail[0].suffix(room)))
                    : String(note.prefix(charBudget))
            } else {
                tail[0] = String(note.prefix(charBudget))
            }
        } else {
            tail[0] = note + "\n\n" + tail[0]
        }
        return Array(chunks.prefix(headCount)) + tail
    }

    /// Cuts one serialized turn into consecutive, budget-sized pieces.
    ///
    /// A turn that already fits comes back whole, so the caller's packing of
    /// ordinary turns is unchanged; only an oversized turn is affected, and it
    /// is split at character boundaries rather than dropped or shortened. The
    /// pieces are consecutive, so concatenating them reproduces the turn
    /// byte for byte — which is the property the compaction rewrite depends on,
    /// since it deletes the message the text came from.
    nonisolated public static func compactionTranscriptSlices(
        of turn: String,
        charBudget: Int
    ) -> [String] {
        guard charBudget > 0 else { return [] }
        guard turn.count > charBudget else { return [turn] }
        var slices: [String] = []
        var start = turn.startIndex
        while start < turn.endIndex {
            let end = turn.index(start, offsetBy: charBudget, limitedBy: turn.endIndex)
                ?? turn.endIndex
            slices.append(String(turn[start..<end]))
            start = end
        }
        return slices
    }

    // MARK: - Pure Helpers (unit tested)

    /// Formats a conversation as a plain "User:" / "Assistant:" transcript for
    /// use as context. Empty turns, excluded messages, and thinking blocks are
    /// skipped. Speaker labels older replies may carry from the pre-fix
    /// completion-style prompting are stripped. Turns are kept newest-first
    /// while they fit within `charBudget` characters — including the newest,
    /// so even a small positive budget cannot smuggle an arbitrarily large
    /// recent turn past the reservation that computed it. A turn that does not
    /// fit whole is dropped rather than truncated: a fragment cut mid-sentence
    /// would mislead the model more than a missing turn. When nothing fits,
    /// the transcript is empty.
    nonisolated public static func buildConversationTranscript(
        from messages: [ChatMessage],
        excludingMessageIds: Set<UUID> = [],
        charBudget: Int
    ) -> String {
        var keptTurns: [String] = []
        var usedChars = 0
        for message in messages.reversed() {
            if excludingMessageIds.contains(message.id) { continue }
            guard message.role != .system else { continue }
            let content = stripLeadingSpeakerLabel(message.content)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            // The system model cannot see images. A historical turn that carried
            // one still renders a metadata-only notice, so switching a conversation
            // to the AFM backend does not silently lose the picture.
            let attachmentCount = message.attachments?.count ?? 0
            let notice = attachmentCount > 0
                ? "\n\n" + CloudMessageAssembler.omittedImagesNotice(
                    count: attachmentCount,
                    reason: "model has no vision support"
                )
                : ""
            guard !content.isEmpty || !notice.isEmpty else { continue }
            let speaker = message.role == .user ? "User" : "Assistant"
            let turn = "\(speaker): \(content)\(notice)"
            if usedChars + turn.count + 2 > charBudget { break }
            keptTurns.append(turn)
            usedChars += turn.count + 2
        }
        return keptTurns.reversed().joined(separator: "\n\n")
    }

    /// Whether the built transcript actually carries the subagent relay.
    ///
    /// A turn that started is not proof the model saw the reports: the
    /// transcript keeps turns NEWEST-FIRST and drops one WHOLE when it would
    /// cross the character budget, so the relay turn (older than the user's
    /// message) can be absent from a small history. Marking it delivered there
    /// consumed a report no model ever read.
    nonisolated public static func transcriptDeliversRelay(
        _ transcript: String,
        reports: [String]
    ) -> Bool {
        guard !reports.isEmpty else { return false }
        let directive = LocalSubagentRelay.directive(reports: reports)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !directive.isEmpty else { return false }
        return transcript.contains(directive)
    }

    /// Rough token estimate for UI stats. The macOS 26 streaming API does not
    /// report per-chunk token usage, so character count over four approximates
    /// the tokenizer well enough for tok/s displays.
    nonisolated public static func approximateTokenCount(for text: String) -> Int {
        max(1, text.count / 4)
    }

    /// Output-token count for a turn's request-log row. Deliberately distinct
    /// from `approximateTokenCount`, which floors UI statistics at one token:
    /// a turn that produced no text generated nothing, so its row must record
    /// zero rather than a phantom token.
    nonisolated public static func recordedOutputTokenCount(for text: String) -> Int {
        text.isEmpty ? 0 : approximateTokenCount(for: text)
    }

    /// Generated-token count for a streaming turn's live stats, counting the
    /// reasoning and content channels together (character counts, since the
    /// streaming APIs report no per-chunk usage). A turn's speed covers every
    /// token it emitted, so content-only counting reads zero during a thinking
    /// block and stays diluted afterward. A provider-reported total, when one
    /// arrives, wins over the estimate.
    nonisolated public static func generatedTokenCount(
        thinkingCharacters: Int,
        contentCharacters: Int,
        reportedCompletionTokens: Int? = nil
    ) -> Int {
        if let reported = reportedCompletionTokens { return reported }
        let characters = thinkingCharacters + contentCharacters
        return characters == 0 ? 0 : max(1, characters / 4)
    }

    /// The send gate: a turn may start when either a weights engine (tokenizer
    /// AND summary) is installed, or the session runs on the system model,
    /// which needs neither. Expressed here — not inline in the view — because a
    /// mixed `guard A, B || C` parses as `A && (B || C)` and silently demanded
    /// the tokenizer from system-model sessions, rejecting their sends.
    nonisolated public static func sendGateAllowsSend(hasEngine: Bool, sessionUsesSystemModel: Bool) -> Bool {
        sessionUsesSystemModel || hasEngine
    }

    /// Cadence of the paced reveal, in nanoseconds. 24 ms stays comfortably
    /// above the composer's 16 ms UI throttle while remaining gentle on the
    /// main actor.
    nonisolated public static let revealTickNanoseconds: UInt64 = 24_000_000

    /// Cap on characters revealed per tick, so even a huge backlog after a
    /// generation stall lands as a fast cascade instead of a single jump.
    nonisolated public static let maxRevealStepPerTick = 120

    /// Characters revealed per tick for a given backlog: one sixth of the
    /// remaining text (minimum one, capped at `maxRevealStepPerTick`). Pacing
    /// the reveal against the backlog tracks the model's own output rate while
    /// smoothing coarse snapshot bursts into a steady typewriter cadence.
    nonisolated public static func revealStep(forBacklog backlog: Int) -> Int {
        min(maxRevealStepPerTick, max(1, backlog / 6))
    }

    /// The framework's own floor on a response budget: the on-device model
    /// refuses fewer than this many response tokens, and `clampMaximumResponse
    /// Tokens` raises anything smaller back up to it. A turn whose fixed parts
    /// leave less room than this cannot be assembled without overflowing the
    /// session window, so the flexible parts must fit around it.
    nonisolated public static let minimumResponseTokens = 64

    /// Character count the non-digest fixed parts of a chat-turn request always
    /// occupy: persona, output rules, the history header, a small pad, and the
    /// reserved minimum response. `historyCharBudget` and the compaction digest
    /// are the flexible occupants measured against it.
    nonisolated public static func chatTurnFixedCharFloor(systemPrompt: String?, prompt: String) -> Int {
        let personaChars = (systemPrompt ?? "").trimmingCharacters(in: .whitespacesAndNewlines).count
        return personaChars + prompt.count + chatTurnRulesText.count + historyBlockHeader.count + 64
            + minimumResponseTokens * 4
    }

    /// Whether the persona and newest prompt alone leave room for the framework's
    /// minimum response inside the session window. When false, no digest size can
    /// save the turn and the caller must reject it with a clear size error rather
    /// than let the fixed parts overflow.
    nonisolated public static func chatTurnFitsWindow(systemPrompt: String?, prompt: String) -> Bool {
        chatTurnFixedCharFloor(systemPrompt: systemPrompt, prompt: prompt) <= sessionContextChars
    }

    /// Truncates a compaction digest so the turn's fixed parts plus at least
    /// `minimumResponseTokens` of response fit the session window. The digest is
    /// the one flexible fixed part between the persona and the newest prompt, so
    /// it gives way first; `nil` is preserved as no digest, and a digest too
    /// large for the remaining budget is trimmed to it (possibly to empty when
    /// the window is exactly full).
    nonisolated public static func chatTurnCompactionContext(
        _ compactionContext: String?,
        systemPrompt: String?,
        prompt: String
    ) -> String? {
        guard let context = compactionContext, !context.isEmpty else { return compactionContext }
        let budget = sessionContextChars - chatTurnFixedCharFloor(systemPrompt: systemPrompt, prompt: prompt)
        guard budget > 0 else { return "" }
        return context.count <= budget ? context : String(context.prefix(budget))
    }

    /// Clamps a chat turn's response-token reservation so the assembled
    /// request cannot outgrow the system model's window through its fixed
    /// parts alone. `historyCharBudget` can only shrink the history block;
    /// with a large persona, prompt, or compacted digest context riding
    /// along, persona + digests + prompt + the requested response could exceed
    /// the window with history already floored at zero. The digest is first
    /// trimmed to whatever the window can spare (see
    /// `chatTurnCompactionContext`), which leaves room for the framework's
    /// minimum response, so the returned ceiling always assembles with that
    /// trimmed context. A caller that assembles the request must pass that
    /// trimmed context through to the instruction builder; `chatTurnFitsWindow`
    /// guards the impossible case where even the persona and prompt do not fit.
    nonisolated public static func chatTurnResponseTokenCeiling(
        requested: Int?,
        systemPrompt: String?,
        prompt: String,
        compactionContext: String? = nil
    ) -> Int {
        let ceiling = clampMaximumResponseTokens(requested) ?? maxResponseTokenCeiling
        let fittedContext = chatTurnCompactionContext(
            compactionContext,
            systemPrompt: systemPrompt,
            prompt: prompt
        )
        let personaChars = (systemPrompt ?? "").trimmingCharacters(in: .whitespacesAndNewlines).count
        let compactedChars = (fittedContext ?? "").count
        // Block separators, the history header's caption slack, and estimation
        // slop live in this pad, mirroring `historyCharBudget`.
        let fixed = personaChars + prompt.count + compactedChars
            + chatTurnRulesText.count + historyBlockHeader.count + 64
        let remainingTokens = (sessionContextChars - fixed) / 4
        return min(ceiling, max(minimumResponseTokens, remainingTokens))
    }

    /// Character budget the conversation history block may occupy in one chat
    /// turn's instructions. The session's window holds persona, output rules,
    /// history, the newest prompt, and the requested response together; the
    /// old flat 8,000-character share ignored them and pushed longer turns
    /// past the window, which surfaced as hard context-overflow errors. So
    /// history, the only flexible part, is budgeted per request: everything
    /// else is counted first and history gets the remainder. The transcript
    /// builder counts every turn — including its newest — against the value
    /// returned here, so an oversized prompt squeezes history smaller and
    /// smaller without ever letting it push the turn past the window. A
    /// stopgap until the compaction feature summarizes evicted turns instead.
    nonisolated public static func historyCharBudget(
        systemPrompt: String?,
        prompt: String,
        maximumResponseTokens: Int?,
        compactionContext: String? = nil
    ) -> Int {
        // An open-ended request gets the framework's own default, so reserve
        // the ceiling it can still consume.
        let responseTokens = clampMaximumResponseTokens(maximumResponseTokens) ?? maxResponseTokenCeiling
        let personaChars = (systemPrompt ?? "").trimmingCharacters(in: .whitespacesAndNewlines).count
        let compactedChars = (compactionContext ?? "").trimmingCharacters(in: .whitespacesAndNewlines).count
        // Block separators, the history header's caption slack, and estimation
        // slop live in this pad.
        let reserved = responseTokens * 4 + personaChars + prompt.count + compactedChars
            + chatTurnRulesText.count + historyBlockHeader.count + 64
        return max(0, sessionContextChars - reserved)
    }

    /// Header caption wrapping the transcript block in the chat-turn
    /// instructions. Shared with `historyCharBudget` so its reservation always
    /// matches the framing actually assembled.
    nonisolated static let historyBlockHeader = "This text conversation has happened so far:"

    /// The output rules appended to every chat turn's instructions. Shared with
    /// `historyCharBudget` so reservations never drift from the real text.
    nonisolated static let chatTurnRulesText = "You are the assistant in this conversation. The user's newest message arrives as your prompt. "
        + "Reply with your next assistant message only: conversational text answering that message. "
        + "Do not write speaker labels such as \"User:\" or \"Assistant:\", do not simulate further "
        + "messages from either side, and do not mention these instructions."

    /// Assembles the session instructions for one chat turn: the persona
    /// (effective system prompt), the prior conversation as labeled context,
    /// and output rules. Sending the history itself as the prompt made the
    /// model continue it like a document — emitting "Assistant:" labels and
    /// inventing its own "User:" turns in a loop. Framing history as context
    /// with the newest user message as the prompt is what stops that.
    nonisolated public static func buildChatTurnInstructions(
        systemPrompt: String,
        historyTranscript: String,
        compactionContext: String? = nil
    ) -> String {
        var blocks: [String] = []
        let persona = systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !persona.isEmpty {
            blocks.append(persona)
        }
        let compacted = (compactionContext ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if !compacted.isEmpty {
            blocks.append(compacted)
        }
        let history = historyTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
        if !history.isEmpty {
            blocks.append("\(historyBlockHeader)\n\n\(history)")
        }
        blocks.append(chatTurnRulesText)
        return blocks.joined(separator: "\n\n")
    }

    /// Removes leading "Assistant:" / "User:" speaker labels (with surrounding
    /// whitespace) that completion-style framing made the model emit before
    /// its reply. Repeated labels ("Assistant: Assistant:") are all stripped.
    /// Label-lookalike words survive ("Userland:", "Assisting…") because a
    /// label must be followed by a colon, and only the reply's very start is
    /// affected.
    nonisolated public static func stripLeadingSpeakerLabel(_ text: String) -> String {
        var content = text[...]
        stripping: while true {
            while let first = content.first, first.isWhitespace {
                content = content.dropFirst()
            }
            for label in ["assistant", "user"] {
                guard content.count >= label.count + 1,
                      content.prefix(label.count).lowercased() == label else { continue }
                var rest = content.dropFirst(label.count)
                if let first = rest.first, first.isWhitespace {
                    rest = rest.dropFirst()
                }
                guard let first = rest.first, first == ":" else { continue }
                content = rest.dropFirst()
                continue stripping
            }
            break
        }
        return String(content)
    }

    /// Clamps a sampling temperature into the on-device model's valid 0…1
    /// range; out-of-range values are hard errors at generation time.
    nonisolated static func clampTemperature(_ temperature: Double?) -> Double? {
        guard let temperature else { return nil }
        return min(max(temperature, 0.0), 1.0)
    }

    /// Clamps a response budget into a range the on-device model's small
    /// context window will always accept.
    nonisolated static func clampMaximumResponseTokens(_ maximum: Int?) -> Int? {
        guard let maximum else { return nil }
        return min(max(maximum, 64), maxResponseTokenCeiling)
    }
}

/// Thrown when a Foundation Models operation is requested on an OS or build
/// that cannot host the framework (macOS < 26, or built with an older SDK).
public struct AppleFoundationModelUnavailableError: LocalizedError {
    public let reason: String

    public init(reason: String) {
        self.reason = reason
    }

    public var errorDescription: String? { reason }
}

public extension AppleFoundationModelService.AvailabilityStatus {
    nonisolated var isReady: Bool {
        if case .ready = self { return true }
        return false
    }

    /// Human-readable one-liner suitable for status text.
    var statusText: String {
        switch self {
        case .ready:
            return "On-device model ready."
        case .unavailable(let reasonText):
            return reasonText
        case .frameworkUnavailable:
            return "Requires macOS 26 or later with Apple Intelligence."
        }
    }
}

public extension DiscoveredModel {
    /// True for the virtual Apple Foundation Model registry entry.
    var isAppleFoundationModel: Bool {
        id == AppleFoundationModelService.modelId
            || snapshotPath == AppleFoundationModelService.modelPath
    }
}
