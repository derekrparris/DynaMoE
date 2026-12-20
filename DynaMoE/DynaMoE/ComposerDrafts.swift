//
//  ComposerDrafts.swift
//  DynaMoE
//
//  One unsent draft per conversation.
//
//  The composer used to be a single `@State` string on the window, so selecting
//  another conversation simply showed the text that had been typed in the
//  previous one. A draft is the conversation's own working state: it is keyed by
//  conversation id here, and nothing in this store is persisted (a draft is
//  deliberately ephemeral, and staged image bytes never touch disk until a send
//  accepts them).
//

import Combine
import Foundation

/// What the composer holds for ONE conversation: the text, the staged images,
/// and the revision a deferred send checks before it clears anything.
nonisolated struct ComposerDraft: Equatable {
    var text: String = ""
    var images: [PreparedImage] = []
    /// Monotonic within its `ComposerDrafts`. Bumped by every EDIT (a mutation
    /// through `mutate`) and never by a conversation switch, so an immediate
    /// send that finishes after the reader moved on can tell "still the draft I
    /// submitted" from "edited since". Bookkeeping that is not an edit --
    /// image eviction, acknowledging a notice, queueing one -- deliberately
    /// leaves it alone: it never touches the text an in-flight send protects,
    /// and advancing it would make that send refuse to clear the draft it just
    /// sent.
    var revision: UInt64 = 0
    /// Set when the image budget evicted this draft's attachments; the
    /// composer says so once when the conversation is next shown.
    var imagesReleased: Bool = false
    /// A notice that could not be shown when it happened because the draft was
    /// hidden. The composer shows it once when the conversation is next
    /// selected, then clears it.
    var pendingNotice: String? = nil

    var isEmpty: Bool { text.isEmpty && images.isEmpty }
    var imageBytes: Int { images.reduce(0) { $0 + $1.byteCount } }
}

/// The unsent drafts of every conversation in this window.
///
/// Writes are always made for an EXPLICIT conversation id, because a deferred
/// completion (an immediate send tearing down a generation, an image being
/// prepared off the main actor) can resume after the reader has selected another
/// conversation. Resolving "the visible one" at write time is exactly the bug
/// this store exists to prevent.
@MainActor
final class ComposerDrafts: ObservableObject {
    /// Six 4 MB images are the most one draft can stage, so this holds a few
    /// fully staged drafts while keeping text for every conversation.
    nonisolated static let defaultImageBudgetBytes = 64 * 1024 * 1024

    @Published private(set) var bySession: [UUID: ComposerDraft] = [:]

    let imageBudgetBytes: Int

    /// Least recently visible first; the image budget evicts from the front.
    private var recency: [UUID] = []
    /// Store-wide rather than per draft: a draft that empties and is recreated
    /// must never be handed a revision an older in-flight send still holds.
    private var nextRevision: UInt64 = 0
    private var visibleSessionId: UUID?

    init(imageBudgetBytes: Int = ComposerDrafts.defaultImageBudgetBytes) {
        self.imageBudgetBytes = imageBudgetBytes
    }

    // MARK: - Reading

    func draft(for sessionId: UUID?) -> ComposerDraft {
        guard let sessionId, let draft = bySession[sessionId] else { return ComposerDraft() }
        return draft
    }

    func text(for sessionId: UUID?) -> String {
        draft(for: sessionId).text
    }

    var retainedImageBytes: Int {
        bySession.values.reduce(0) { $0 + $1.imageBytes }
    }

    // MARK: - Writing

    func mutate(_ sessionId: UUID?, _ body: (inout ComposerDraft) -> Void) {
        guard let sessionId else { return }
        let previous = bySession[sessionId]
        var draft = previous ?? ComposerDraft()
        body(&draft)
        // A mutation that changed nothing is not an edit. Bumping the revision
        // here would make an in-flight send refuse to clear the draft it just
        // submitted, and would create an empty entry for a no-op.
        var content = draft
        content.revision = previous?.revision ?? 0
        guard content != (previous ?? ComposerDraft()) else { return }
        nextRevision &+= 1
        draft.revision = nextRevision

        var updated = bySession
        if draft.isEmpty {
            updated.removeValue(forKey: sessionId)
            recency.removeAll { $0 == sessionId }
        } else {
            updated[sessionId] = draft
            touchRecency(sessionId)
        }
        evictImages(from: &updated)
        bySession = updated
    }

    func clear(_ sessionId: UUID?) {
        guard let sessionId, bySession[sessionId] != nil else { return }
        var updated = bySession
        updated.removeValue(forKey: sessionId)
        recency.removeAll { $0 == sessionId }
        bySession = updated
    }

    /// Clears the draft only when it is still the one a deferred send
    /// submitted. Returns true when there is nothing left to protect.
    @discardableResult
    func clear(_ sessionId: UUID?, ifRevisionMatches revision: UInt64) -> Bool {
        guard let sessionId else { return true }
        guard let draft = bySession[sessionId] else { return true }
        guard draft.revision == revision else { return false }
        clear(sessionId)
        return true
    }

    func discard(_ sessionIds: some Sequence<UUID>) {
        var updated = bySession
        var removedAny = false
        for sessionId in sessionIds {
            if updated.removeValue(forKey: sessionId) != nil { removedAny = true }
            recency.removeAll { $0 == sessionId }
            if visibleSessionId == sessionId { visibleSessionId = nil }
        }
        if removedAny { bySession = updated }
    }

    func reconcile(liveSessionIds: Set<UUID>) {
        discard(bySession.keys.filter { !liveSessionIds.contains($0) })
    }

    /// Marks the conversation on screen, so the image budget never evicts what
    /// the reader is looking at.
    func noteVisible(_ sessionId: UUID?) {
        visibleSessionId = sessionId
        guard let sessionId, bySession[sessionId] != nil else { return }
        touchRecency(sessionId)
    }

    func acknowledgeReleasedImages(_ sessionId: UUID?) {
        guard let sessionId, bySession[sessionId]?.imagesReleased == true else { return }
        var updated = bySession
        updated[sessionId]?.imagesReleased = false
        bySession = updated
    }

    /// Queues a notice for a draft that is not on screen. Deliberately not a
    /// `mutate`: it is not an edit, and must not advance the revision an
    /// in-flight send holds (see `ComposerDraft.revision`). A draft with no
    /// entry has nothing to come back to, so the message is dropped there.
    func setPendingNotice(_ notice: String, for sessionId: UUID?) {
        guard let sessionId, var draft = bySession[sessionId] else { return }
        guard draft.pendingNotice != notice else { return }
        draft.pendingNotice = notice
        var updated = bySession
        updated[sessionId] = draft
        bySession = updated
    }

    /// Removes and returns the queued notice, if any, so it is shown once.
    func takePendingNotice(_ sessionId: UUID?) -> String? {
        guard let sessionId, let notice = bySession[sessionId]?.pendingNotice else { return nil }
        var updated = bySession
        updated[sessionId]?.pendingNotice = nil
        bySession = updated
        return notice
    }

    // MARK: - Image budget

    private func touchRecency(_ sessionId: UUID) {
        recency.removeAll { $0 == sessionId }
        recency.append(sessionId)
    }

    /// Oldest hidden draft first: the text is always kept (it is what the draft
    /// is for), the staged bytes are what a budget can reclaim.
    private func evictImages(from updated: inout [UUID: ComposerDraft]) {
        var total = updated.values.reduce(0) { $0 + $1.imageBytes }
        guard total > imageBudgetBytes else { return }
        for sessionId in recency where total > imageBudgetBytes {
            guard sessionId != visibleSessionId,
                  var draft = updated[sessionId],
                  !draft.images.isEmpty else { continue }
            total -= draft.imageBytes
            draft.images.removeAll()
            draft.imagesReleased = true
            updated[sessionId] = draft
        }
    }
}
