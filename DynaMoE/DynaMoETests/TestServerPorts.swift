//
//  TestServerPorts.swift
//  DynaMoE
//
//  Every port an app-hosted suite binds, in one table.
//
//  A suite needs a port of its own because a second `start()` cannot bind one
//  that is already listening, and a failed bind turns into an `XCTSkip` on
//  `/health` rather than a failure. That is the dangerous shape: the coverage
//  disappears while the run still reads green. The registry used to live in a
//  doc comment on `inkling2StartServerFixture`, and it had already drifted three
//  times, with 8795, 8796 and 8798 each held by both an Inkling suite and the
//  published-turn suite. A comment cannot be checked, so it was replaced by this
//  table and `TestServerPortTests`, which asserts no two entries are equal.
//
//  Allocation is by contiguous block per suite, so a reader can tell at a glance
//  whether a number is free. The app's own default, 8787, is deliberately absent:
//  it belongs to the operator, and `ServerControllerSmokeTests` saves and
//  restores whatever is configured there.
//

import Foundation

enum TestServerPort {

    // MARK: - Inkling 2 (8788 - 8798)

    static let inkling2ResumedSession = 8788
    static let inkling2Reply = 8789
    static let inkling2Vision = 8795
    static let inkling2DeviceKernel = 8796
    static let inkling2QueueWait = 8797
    static let inkling2Dogfood = 8798

    // MARK: - DeepSeek V4.1 published turn (8810 - 8821)

    /// One port per streaming case, so no case inherits a listener a previous
    /// one left behind.
    static let deepSeekImageChat = 8810
    static let deepSeekImageMessages = 8811
    static let deepSeekTokenCountRoute = 8812
    static let deepSeekStreamedImageChat = 8813
    static let deepSeekStreamedImageMessages = 8814
    static let deepSeekModelsAdvertise = 8815
    static let deepSeekModelsRouteShape = 8816
    static let deepSeekStreamedUsageTail = 8817
    static let deepSeekLegacyCompletions = 8818
    static let deepSeekLogitBias = 8819
    static let deepSeekReplyBudget = 8820
    static let deepSeekModelId = 8821

    // MARK: - NemoChonk tool turn (8822 - 8825)

    /// One port per protocol shape, so no case inherits a listener a previous
    /// one left behind.
    static let nemochonkToolChat = 8822
    static let nemochonkToolMessages = 8823
    static let nemochonkToolStreamChat = 8824
    static let nemochonkToolStreamMessages = 8825

    // MARK: - NemoChonk vision (8826 - 8827)

    /// The image path's two wire-level gates: the Anthropic pre-flight's count
    /// against the turn it precedes, and the continuation that re-places a
    /// digest's rows.
    static let nemochonkVisionCount = 8826
    static let nemochonkVisionChat = 8827

    // MARK: - NemoChonk release hardening (8828 - 8829)

    /// A resumed conversation over the wire: turn two must report the rows it
    /// skipped as `usage.prompt_tokens_details.cached_tokens`.
    static let nemochonkResumedSession = 8828
    /// The live dogfood gates: cancellation through the engine's own slot, and
    /// the prompt ceiling on both protocols.
    static let nemochonkDogfood = 8829

    /// Every port above. `TestServerPortTests` walks this, so an entry that is
    /// added without being listed here (and an entry that duplicates another) is
    /// what the case catches.
    static let all: [Int] = [
        inkling2ResumedSession,
        inkling2Reply,
        inkling2Vision,
        inkling2DeviceKernel,
        inkling2QueueWait,
        inkling2Dogfood,
        deepSeekImageChat,
        deepSeekImageMessages,
        deepSeekTokenCountRoute,
        deepSeekStreamedImageChat,
        deepSeekStreamedImageMessages,
        deepSeekModelsAdvertise,
        deepSeekModelsRouteShape,
        deepSeekStreamedUsageTail,
        deepSeekLegacyCompletions,
        deepSeekLogitBias,
        deepSeekReplyBudget,
        deepSeekModelId,
        nemochonkToolChat,
        nemochonkToolMessages,
        nemochonkToolStreamChat,
        nemochonkToolStreamMessages,
        nemochonkVisionCount,
        nemochonkVisionChat,
        nemochonkResumedSession,
        nemochonkDogfood,
    ]
}

/// The server a suite started never answered `/health`.
///
/// An ERROR rather than an `XCTSkip` on purpose: a missing model snapshot is a
/// reason to skip, a server that failed to start on a port the suite OWNS is
/// not. Skipping is how a leftover listener deletes every wire-level case while
/// the run reads green.
struct LocalServerNeverAnswered: Error, CustomStringConvertible {
    let port: Int

    var description: String {
        "the local server never answered /health on port \(port): a bind error or a crashed "
            + "server, not a reason to skip these cases"
    }
}
