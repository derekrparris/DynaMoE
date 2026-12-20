//
//  ComposerDraftsTests.swift
//  DynaMoE
//
//  Pure-logic coverage for the per-conversation composer drafts: a draft never
//  reaches another conversation, a deferred send clears only the draft it
//  submitted, a deleted conversation's draft (and its staged bytes) is gone,
//  and the image budget reclaims bytes without ever touching text or the draft
//  the reader is looking at.
//

import XCTest
@testable import DynaMoE

@MainActor
final class ComposerDraftsTests: XCTestCase {

    private func image(bytes: Int, name: String = UUID().uuidString) -> PreparedImage {
        PreparedImage(
            data: Data(repeating: 0, count: bytes),
            mimeType: "image/png",
            fileName: "\(name).png",
            pixelWidth: 1,
            pixelHeight: 1,
            sha256: name
        )
    }

    // MARK: - Isolation

    func testEachConversationKeepsItsOwnDraft() {
        let drafts = ComposerDrafts()
        let a = UUID()
        let b = UUID()

        drafts.mutate(a) { $0.text = "alpha" }
        drafts.mutate(b) { $0.text = "beta" }

        XCTAssertEqual(drafts.text(for: a), "alpha")
        XCTAssertEqual(drafts.text(for: b), "beta")
        // A conversation with nothing typed reads as an empty draft, not as a
        // neighbour's text.
        XCTAssertEqual(drafts.text(for: UUID()), "")

        drafts.mutate(a) { $0.text = "alpha, edited" }
        XCTAssertEqual(drafts.text(for: b), "beta", "editing one draft never moves another")
    }

    func testNoConversationIsAQuietNoOp() {
        let drafts = ComposerDrafts()
        drafts.mutate(nil) { $0.text = "nowhere" }
        XCTAssertEqual(drafts.draft(for: nil), ComposerDraft())
        XCTAssertEqual(drafts.bySession.count, 0)
        XCTAssertTrue(drafts.clear(nil, ifRevisionMatches: 1))
    }

    func testAnEmptiedDraftLeavesNoEntry() {
        let drafts = ComposerDrafts()
        let a = UUID()
        drafts.mutate(a) { $0.text = "typed" }
        drafts.mutate(a) { $0.text = "" }
        XCTAssertNil(drafts.bySession[a], "an empty draft must not accumulate one entry per conversation")
    }

    // MARK: - Revision and deferred clears

    func testEveryMutationAdvancesTheRevision() {
        let drafts = ComposerDrafts()
        let a = UUID()
        let b = UUID()
        drafts.mutate(a) { $0.text = "a1" }
        let first = drafts.draft(for: a).revision
        drafts.mutate(b) { $0.text = "b1" }
        drafts.mutate(a) { $0.text = "a2" }
        XCTAssertGreaterThan(drafts.draft(for: a).revision, first)
    }

    func testAConditionalClearSparesANewerDraft() {
        let drafts = ComposerDrafts()
        let a = UUID()
        drafts.mutate(a) { $0.text = "submitted" }
        let submitted = drafts.draft(for: a).revision

        drafts.mutate(a) { $0.text = "submitted, plus a thought" }
        XCTAssertFalse(
            drafts.clear(a, ifRevisionMatches: submitted),
            "a send that finishes late must not wipe an edit made after it"
        )
        XCTAssertEqual(drafts.text(for: a), "submitted, plus a thought")

        XCTAssertTrue(drafts.clear(a, ifRevisionMatches: drafts.draft(for: a).revision))
        XCTAssertNil(drafts.bySession[a])
    }

    /// The ABA case a per-draft counter would miss: empty a draft, type again,
    /// and land back on the same revision number while an old send is waiting.
    func testARemovedDraftNeverReusesARevision() {
        let drafts = ComposerDrafts()
        let a = UUID()
        drafts.mutate(a) { $0.text = "one" }
        let stale = drafts.draft(for: a).revision
        drafts.mutate(a) { $0.text = "" }        // entry removed, revision retired
        drafts.mutate(a) { $0.text = "two" }     // a brand-new draft

        XCTAssertGreaterThan(drafts.draft(for: a).revision, stale)
        XCTAssertFalse(drafts.clear(a, ifRevisionMatches: stale))
        XCTAssertEqual(drafts.text(for: a), "two")
    }

    func testANoOpMutationIsNotAnEdit() {
        let drafts = ComposerDrafts()
        let a = UUID()
        drafts.mutate(a) { $0.text = "kept" }
        let revision = drafts.draft(for: a).revision

        drafts.mutate(a) { $0.text = "kept" }
        drafts.mutate(a) { $0.images.removeAll() }   // nothing to remove

        XCTAssertEqual(drafts.draft(for: a).revision, revision)
        XCTAssertTrue(drafts.clear(a, ifRevisionMatches: revision))
    }

    // MARK: - Lifecycle

    func testDiscardFreesStagedBytes() {
        let drafts = ComposerDrafts()
        let a = UUID()
        drafts.mutate(a) {
            $0.text = "look"
            $0.images = [image(bytes: 100)]
        }
        XCTAssertEqual(drafts.retainedImageBytes, 100)
        drafts.discard([a])
        XCTAssertEqual(drafts.retainedImageBytes, 0)
        XCTAssertEqual(drafts.text(for: a), "")
    }

    func testReconcileDropsOnlyVanishedConversations() {
        let drafts = ComposerDrafts()
        let live = UUID()
        let gone = UUID()
        drafts.mutate(live) { $0.text = "keep" }
        drafts.mutate(gone) { $0.text = "drop" }

        drafts.reconcile(liveSessionIds: [live])

        XCTAssertEqual(drafts.text(for: live), "keep")
        XCTAssertEqual(drafts.text(for: gone), "")
        XCTAssertNil(drafts.bySession[gone])
    }

    // MARK: - Image budget

    func testImagesAreReleasedFromTheOldestHiddenDraftFirst() {
        let drafts = ComposerDrafts(imageBudgetBytes: 250)
        let a = UUID()
        let b = UUID()
        let c = UUID()
        for id in [a, b, c] {
            drafts.mutate(id) {
                $0.text = "text-\(id.uuidString.prefix(4))"
                $0.images = [image(bytes: 100)]
            }
        }
        drafts.noteVisible(c)

        // 300 bytes against 250: exactly one draft's images go, the oldest.
        XCTAssertEqual(drafts.draft(for: a).images, [])
        XCTAssertEqual(drafts.draft(for: b).images.count, 1)
        XCTAssertEqual(drafts.draft(for: c).images.count, 1, "the visible draft is protected")
        XCTAssertTrue(drafts.draft(for: a).imagesReleased)
        XCTAssertFalse(drafts.draft(for: a).text.isEmpty, "a budget reclaims bytes, never text")
        XCTAssertEqual(drafts.retainedImageBytes, 200)
    }

    func testTheVisibleDraftIsNeverEvicted() {
        let drafts = ComposerDrafts(imageBudgetBytes: 50)
        let a = UUID()
        drafts.noteVisible(a)
        drafts.mutate(a) { $0.images = [image(bytes: 100)] }
        XCTAssertEqual(drafts.draft(for: a).images.count, 1)
        XCTAssertFalse(drafts.draft(for: a).imagesReleased)
    }

    func testAcknowledgingReleasedImagesClearsTheFlagAndKeepsTheText() {
        let drafts = ComposerDrafts(imageBudgetBytes: 200)
        let a = UUID()
        let b = UUID()
        drafts.mutate(a) {
            $0.text = "still here"
            $0.images = [image(bytes: 100)]
        }
        drafts.mutate(b) { $0.images = [image(bytes: 200)] }
        drafts.noteVisible(b)

        XCTAssertTrue(drafts.draft(for: a).imagesReleased)
        drafts.acknowledgeReleasedImages(a)
        XCTAssertFalse(drafts.draft(for: a).imagesReleased)
        XCTAssertEqual(drafts.draft(for: a).text, "still here", "the text is the draft, and it survived")
        XCTAssertNotNil(drafts.bySession[a], "a draft with text is still a draft")
    }

    /// The bookkeeping writes must apply the same `isEmpty -> removeValue` rule
    /// `mutate` does. An image-only draft the budget emptied is empty once its
    /// flag is acknowledged, and an entry left behind is not cosmetic: drafts
    /// are pinned against chat retention, and a pinned conversation is never in
    /// `plan.removed`, so nothing would ever discard the orphan either.
    func testAcknowledgingAnImageOnlyDraftLeavesNoEntry() {
        let drafts = ComposerDrafts(imageBudgetBytes: 100)
        let a = UUID()
        let b = UUID()
        drafts.mutate(a) { $0.images = [image(bytes: 100)] }
        drafts.mutate(b) { $0.images = [image(bytes: 100)] }
        drafts.noteVisible(b)

        XCTAssertTrue(drafts.draft(for: a).imagesReleased)
        XCTAssertTrue(drafts.draft(for: a).isEmpty)
        XCTAssertNotNil(drafts.bySession[a], "the flag is still something to tell the reader")

        drafts.acknowledgeReleasedImages(a)
        XCTAssertNil(drafts.bySession[a], "an emptied draft must not leave an entry behind")
        XCTAssertEqual(drafts.bySession.count, 1)
    }

    /// The same rule on the other bookkeeping write: taking the last thing an
    /// emptied draft was holding must leave no entry either.
    func testTakingTheLastNoticeFromAnEmptiedDraftLeavesNoEntry() {
        let drafts = ComposerDrafts(imageBudgetBytes: 100)
        let a = UUID()
        let b = UUID()
        drafts.mutate(a) { $0.images = [image(bytes: 100)] }
        drafts.mutate(b) { $0.images = [image(bytes: 100)] }
        drafts.noteVisible(b)

        // `a` is image-only and the budget took its attachments. Its release
        // flag and a queued notice are the only things keeping the entry.
        drafts.setPendingNotice(PendingNotice(text: "that image could not be attached", kind: .warning), for: a)
        drafts.acknowledgeReleasedImages(a)
        XCTAssertNotNil(drafts.bySession[a], "the queued notice still has something to say")

        XCTAssertEqual(drafts.takePendingNotice(a)?.text, "that image could not be attached")
        XCTAssertNil(drafts.bySession[a], "with nothing left to report, the entry goes")
    }

    /// The revision is what a deferred send checks before clearing its draft, so
    /// the budget reclaiming bytes must not move it: the send would then refuse
    /// to clear the draft it just sent and leave the text in the composer.
    func testEvictionKeepsTheRevisionAnInFlightSendHolds() {
        let drafts = ComposerDrafts(imageBudgetBytes: 100)
        let a = UUID()
        let b = UUID()
        drafts.mutate(a) { $0.images = [image(bytes: 100)] }
        let submitted = drafts.draft(for: a).revision

        drafts.mutate(b) { $0.images = [image(bytes: 100)] }
        XCTAssertTrue(drafts.draft(for: a).images.isEmpty, "b is newer, so a is evicted")

        XCTAssertEqual(drafts.draft(for: a).revision, submitted)
        XCTAssertTrue(drafts.clear(a, ifRevisionMatches: submitted))
    }

    // MARK: - Queued notices

    func testAHiddenDraftsNoticeWaitsForItToBeShown() {
        let drafts = ComposerDrafts()
        let a = UUID()
        let b = UUID()
        drafts.mutate(a) { $0.text = "look" }
        drafts.mutate(b) { $0.text = "other" }
        let revision = drafts.draft(for: a).revision

        drafts.setPendingNotice(PendingNotice(text: "that image could not be attached", kind: .warning), for: a)

        XCTAssertEqual(drafts.draft(for: a).revision, revision, "a queued notice is not an edit")
        XCTAssertNil(drafts.takePendingNotice(b), "a notice belongs to the draft that raised it")
        XCTAssertEqual(
            drafts.takePendingNotice(a),
            PendingNotice(text: "that image could not be attached", kind: .warning)
        )
        XCTAssertNil(drafts.takePendingNotice(a), "shown once, then gone")
    }

    /// The replay on the next switch has to raise the severity the caller asked
    /// for. A queue that stored only the text replayed every notice as a
    /// warning, which is a silent rewrite for the first caller that raises
    /// something else.
    func testAQueuedNoticeKeepsItsKind() {
        let drafts = ComposerDrafts()
        let a = UUID()
        drafts.mutate(a) { $0.text = "look" }

        drafts.setPendingNotice(PendingNotice(text: "saved", kind: .success), for: a)

        XCTAssertEqual(drafts.takePendingNotice(a)?.kind, .success)
    }

    // MARK: - Retention protection

    /// Retention must not delete a conversation whose draft holds unsent work,
    /// but the protection has to be bounded: `bySession` grows with every chat
    /// the user has ever typed in, and pinning all of it turns chat auto-delete
    /// off for the life of the process.
    func testRetentionProtectionIsBoundedByTheLimit() {
        let drafts = ComposerDrafts()
        let ids = (0..<5).map { _ in UUID() }
        for id in ids {
            drafts.mutate(id) { $0.text = "draft" }
        }

        XCTAssertEqual(drafts.retentionProtectedSessionIds(limit: 2), Set(ids.suffix(2)),
                       "the most recent drafts are the ones worth keeping")
        XCTAssertEqual(drafts.retentionProtectedSessionIds(limit: 10), Set(ids))
        XCTAssertTrue(drafts.retentionProtectedSessionIds(limit: 0).isEmpty)
    }

    /// A draft with nothing left in it has nothing to lose, so it must not pin
    /// its conversation against retention.
    func testAnEmptyDraftDoesNotPinItsConversation() {
        let drafts = ComposerDrafts(imageBudgetBytes: 100)
        let a = UUID()
        let b = UUID()
        drafts.mutate(a) { $0.images = [image(bytes: 100)] }
        drafts.mutate(b) { $0.images = [image(bytes: 100)] }
        drafts.noteVisible(b)

        // `a` is image-only and its attachments are gone: the only thing left
        // is a notice, which is not worth a conversation.
        XCTAssertTrue(drafts.draft(for: a).isEmpty)
        XCTAssertEqual(drafts.retentionProtectedSessionIds(limit: 10), [b])
    }
}
