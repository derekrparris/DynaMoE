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
@testable import DynaMoE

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

    // MARK: - NemoChonk tool turn (8822 - 8831)

    /// One port per case, so no case inherits a listener a previous one left
    /// behind (the rule at the top of this file).
    static let nemochonkToolChat = 8822
    static let nemochonkToolStreamChat = 8823
    static let nemochonkToolMessages = 8824
    static let nemochonkToolStreamMessages = 8825
    /// The OpenAI route's post-tool-result continuation.
    static let nemochonkToolChatContinuation = 8826
    /// The Anthropic route's post-tool-result continuation.
    static let nemochonkToolMessagesContinuation = 8827

    // MARK: - NemoChonk vision (8828)

    /// The image path's wire-level gate: the Anthropic pre-flight's count
    /// against the turn it precedes.
    static let nemochonkVisionCount = 8828

    // MARK: - NemoChonk release hardening (8830 - 8835)

    /// A resumed conversation over the wire: turn two must report the rows it
    /// skipped as `usage.prompt_tokens_details.cached_tokens`.
    static let nemochonkResumedSession = 8830
    /// The prompt-ceiling gate on both protocols.
    static let nemochonkDogfood = 8831
    /// The OpenAI image turn.
    static let nemochonkVisionChatOpenAI = 8832
    /// The Anthropic image turn.
    static let nemochonkVisionChatAnthropic = 8833
    /// The stop-sequence gate on both protocols.
    static let nemochonkStopSequence = 8834
    /// The queued-request 408 gate.
    static let nemochonkQueueTimeout = 8835

    /// The block of ports the suites own. `TestServerPortTests` checks every
    /// entry is inside it, and that no test file spells a loopback URL on one
    /// of them directly.
    static let allocatedRange: Range<Int> = 8788..<8840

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
        nemochonkToolStreamChat,
        nemochonkToolMessages,
        nemochonkToolStreamMessages,
        nemochonkToolChatContinuation,
        nemochonkToolMessagesContinuation,
        nemochonkVisionCount,
        nemochonkResumedSession,
        nemochonkDogfood,
        nemochonkVisionChatOpenAI,
        nemochonkVisionChatAnthropic,
        nemochonkStopSequence,
        nemochonkQueueTimeout,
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
    /// The controller's own report, when it had one: a bind failure arrives
    /// asynchronously through `lastError`, and naming it turns "never answered"
    /// into the actual reason.
    var reason: String? = nil

    var description: String {
        "the local server never answered /health on port \(port): a bind error or a crashed "
            + "server, not a reason to skip these cases"
            + (reason.map { " (controller reported: \($0))" } ?? "")
    }
}

// MARK: - Waiting for a suite's own server

/// Whether something is already listening on `port`.
///
/// A connection attempt rather than a bind: the suite is about to hand the port
/// to `ServerController.start()`, and a bind probe would race the server it is
/// checking for. A refused connection means the port is free.
func testServerPortIsListening(_ port: Int) async -> Bool {
    var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/health")!)
    request.timeoutInterval = 1
    request.cachePolicy = .reloadIgnoringLocalCacheData
    do {
        let (_, response) = try await URLSession.shared.data(for: request)
        return (response as? HTTPURLResponse) != nil
    } catch {
        return false
    }
}

/// The model a `/health` answer names, for a failure message.
func testServerHealthModel(_ port: Int) async -> String? {
    guard let (data, _) = try? await URLSession.shared.data(
        from: URL(string: "http://127.0.0.1:\(port)/health")!
    ), let body = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
        return nil
    }
    return body["model"] as? String
}

/// A listener on the suite's port that is not the server the suite started.
///
/// The app-hosted test host shares `UserDefaults.standard` (`DRP.DynaMoE`) with
/// the operator's installed app, so a run that left `dynamoe_server_port` set to
/// a suite's port makes the app bind that port on its next launch. The suite's
/// own `start()` then fails to bind (reported asynchronously through
/// `lastError`), and a bare `/health` poll gets a 200 from the OTHER process —
/// the suite runs its assertions against a different model and fails with a
/// misleading message. This error names the real cause.
struct LocalServerPortHeldByAnotherProcess: Error, CustomStringConvertible {
    let port: Int
    let reportedModel: String?

    var description: String {
        "port \(port) is already held by another process"
            + (reportedModel.map { " (its /health names model \($0))" } ?? "")
            + ". The app-hosted test host shares UserDefaults.standard (DRP.DynaMoE) with the "
            + "operator's installed app, so a test run that left dynamoe_server_port set to a "
            + "suite's port makes the app bind it on its next launch. Turn the server off in the "
            + "running app and reset dynamoe_server_port to 8787."
    }
}

/// Waits for the server THIS suite started to answer on `port`.
///
/// A 200 from `/health` is not proof on its own: the app-hosted test host shares
/// `UserDefaults.standard` (`DRP.DynaMoE`) with the operator's installed app, so
/// a run that left `dynamoe_server_port` set to a suite's port makes the app
/// bind that port, the suite's own `start()` fails to bind (reported
/// asynchronously through `lastError`), and a bare `/health` poll gets a 200
/// from the OTHER process.
///
/// So the fixtures check the port is free before starting
/// (`testServerPortIsListening`), this wait stops on `lastError` rather than
/// waiting out the full timeout, and a 200 whose `model` is not this process's
/// is reported as the other process rather than accepted.
func testServerWaitUntilListening(port: Int, timeout: TimeInterval = 20) async throws {
    let deadline = Date().addingTimeInterval(timeout)
    while Date() < deadline {
        if let failure = await MainActor.run(body: { ServerController.shared.lastError }) {
            throw LocalServerNeverAnswered(port: port, reason: failure)
        }
        if let (data, response) = try? await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/health")!
        ), (response as? HTTPURLResponse)?.statusCode == 200 {
            // A 200 is not proof it is OUR server: the app-hosted test host
            // shares `UserDefaults.standard` with the operator's installed app,
            // so a listener the app already holds on this port answers too.
            // Compare the model the answer names against the one this process
            // configured: a mismatch is the other process.
            let reported = (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["model"] as? String
            let ours = await MainActor.run { CompletionEngine.shared.loadedModelInfo?.servedID }
            guard let ours else {
                throw LocalServerNeverAnswered(
                    port: port,
                    reason: "a server answered /health but this process has no loaded model to identify it"
                )
            }
            guard let reported else {
                throw LocalServerNeverAnswered(
                    port: port, reason: "/health answered 200 with no model field"
                )
            }
            if reported != ours {
                throw LocalServerPortHeldByAnotherProcess(port: port, reportedModel: reported)
            }
            return
        }
        try await Task.sleep(nanoseconds: 100_000_000)
    }
    throw LocalServerNeverAnswered(port: port)
}
