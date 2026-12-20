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

    func testAcknowledgingReleasedImagesClearsTheFlagOnly() {
        let drafts = ComposerDrafts(imageBudgetBytes: 100)
        let a = UUID()
        let b = UUID()
        drafts.mutate(a) { $0.images = [image(bytes: 100)] }
        drafts.mutate(b) { $0.images = [image(bytes: 100)] }
        drafts.noteVisible(b)

        XCTAssertTrue(drafts.draft(for: a).imagesReleased)
        drafts.acknowledgeReleasedImages(a)
        XCTAssertFalse(drafts.draft(for: a).imagesReleased)
        XCTAssertEqual(drafts.draft(for: a).text, "")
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

        drafts.setPendingNotice("that image could not be attached", for: a)

        XCTAssertEqual(drafts.draft(for: a).revision, revision, "a queued notice is not an edit")
        XCTAssertNil(drafts.takePendingNotice(b), "a notice belongs to the draft that raised it")
        XCTAssertEqual(drafts.takePendingNotice(a), "that image could not be attached")
        XCTAssertNil(drafts.takePendingNotice(a), "shown once, then gone")
    }
}
