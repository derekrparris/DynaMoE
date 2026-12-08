//
//  DeepSeekV41PreparationWindowTests.swift
//  DynaMoE
//
//  Phase 9: the preparation window of the DeepSeek V4.1 branch, observed from
//  inside a real launch.
//
//  Slice 92 witnessed the Inkling branch's window and recorded that this one
//  was NOT sampled: the DeepSeek and generic branches carry the same single
//  `defer` around their claim, and their registration points look the same, but
//  neither had ever been looked at. The difference is the size of the thing. The
//  Inkling window measured 232 ms of a 1,065 ms turn; this branch's window
//  contains `DeepSeekV41Runtime`'s own construction, which resolves 96k tensors
//  from 48 shards, opens the Engram tables and prices the caches. A model swap
//  that waited on the registered task alone would see a free engine for that
//  entire stretch, call `configure`, and replace the shard buffers this launch
//  had already captured.
//
//  Two ends, both read from inside `launchTurn` through
//  `preparationHookForTesting`: `.preparing` (the claim is taken and the branch
//  has released `stateLock`, nothing built) and `.registering` (the runtime
//  exists, the caches are populated, the task is about to be registered). At
//  each end the case asks the load path's own three questions: `isActive`
//  (which folds the claim), `hasRegisteredTurnForTesting` (which does not), and
//  `reserveTurnSlot()` (what a model load actually calls).
//
//  Default-run: it is a load and a two-token turn, not a measurement sweep. The
//  only gate is the checkpoint being on this machine.
//

import Metal
import XCTest
@testable import DynaMoE

/// What the engine looked like at one moment of a launch's preparation.
///
/// A value rather than a live reference, because the hook runs on the main
/// actor inside the launch: it records, the case asserts afterwards.
private struct DeepSeekPreparationWindowSample {
    var moment: CompletionEngine.PreparationMomentForTesting
    var secondsSinceLaunchStart: Double
    var isActive: Bool
    var hasRegisteredTask: Bool
    /// A model load's exact question, `reserveTurnSlot()`, answered during the
    /// window. `true` means the swap was refused, which is the answer the
    /// invariant requires.
    var refusedReservation: Bool
}

@MainActor
final class DeepSeekV41PreparationWindowTests: XCTestCase {

    // MARK: - Fixture

    /// The checkpoint's own tokenizer and config, and a turn-sized request
    /// rendered through its own prompt dialect.
    private func makeRequest() throws -> (request: CompletionTurnRequest, snapshot: URL) {
        let snapshot = try dsv41PublishedSnapshotDirectory()
        let tokenizerPath = snapshot.appendingPathComponent("tokenizer.json").path
        // Only an ABSENT checkpoint file is an environment skip; a tokenizer
        // that is present but unreadable is a corrupt fixture and must fail.
        guard FileManager.default.fileExists(atPath: tokenizerPath) else {
            throw XCTSkip("the checkpoint's tokenizer is not downloaded at \(tokenizerPath)")
        }
        let tokenizer = try DynaMoeTokenizer(tokenizerPath: tokenizerPath)
        let modelConfig = try JSONDecoder().decode(
            ModelConfig.self,
            from: Data(contentsOf: snapshot.appendingPathComponent("config.json"))
        )
        let rendered = ChatPromptFormatter.formatConversation(
            turns: [.init(role: .user, text: "The capital of France is")],
            cleanSystem: "",
            thinkingEnabled: false,
            modelSupportsThinking: true,
            modelConfig: modelConfig,
            thinkingEffort: nil,
            promptDialect: DeepSeekV41PromptDialect.resolve(snapshotDir: snapshot)
        )
        // Two tokens: enough that a turn which ran produced something a case can
        // count, short enough that the suite pays a prefill and two positions
        // rather than a decode. The memory settings are pinned rather than read
        // from the operator's defaults, so this case measures the same window on
        // every machine it runs on.
        return (
            CompletionTurnRequest(
                promptTokenIds: try tokenizer.encode(text: rendered),
                formattedPrompt: rendered,
                sessionId: nil,
                sampling: TurnSampling(
                    temperature: 0, topP: 1, minP: 0, topK: 1,
                    repetitionPenalty: 1, maxTokens: 2
                ),
                memory: TurnMemorySettings(
                    executionMode: .residentRAM, budgetMode: .unrestricted, kvPrecision: .fp32
                ),
                agentToolsEnabled: false,
                thinkingEnabled: false,
                agentStep: 0,
                forceSynthesis: false,
                isSplicedContinuation: false,
                stopSequences: [],
                asOfDate: nil,
                images: []
            ),
            snapshot
        )
    }

    /// Drains a launch and returns what it generated, failing the case on a
    /// transport-level failure event that was NOT a cancellation.
    ///
    /// The cancellation arm has to be tolerated rather than asserted away: the
    /// second case stops its turn on purpose, and a cancelled turn reporting
    /// `.failedTurn` is the engine's documented shape for that.
    private func run(_ launch: CompletionLaunch) async -> [UInt32] {
        var generated: [UInt32] = []
        for await event in launch.stream {
            switch event {
            case .finished(let result):
                generated = result.generatedTokenIds
            case .failedTurn(let failure):
                if !failure.cancelled {
                    XCTFail("the turn failed: \(failure.message)")
                }
            default:
                break
            }
        }
        return generated
    }

    // MARK: - The window

    /// A real DeepSeek V4.1 launch is busy for its whole preparation, and for
    /// that whole window the engine's occupancy is a CLAIM with no task behind
    /// it.
    ///
    /// This is the reading a model swap depends on, and on this branch it covers
    /// the runtime build rather than a config decode: `awaitGenerationTeardown`
    /// waits on `awaitIdle`, `isActive` answers from the claim, and a swap that
    /// waited on the registered task alone would see a free engine across tens
    /// of seconds and then replace the shard buffers this launch has captured.
    func testARealDeepSeekLaunchIsBusyForItsWholeRuntimeBuild() async throws {
        let (request, snapshot) = try makeRequest()
        let loaded = try dsv41LoadPublishedCheckpointIntoTheSharedEngine(snapshot)
        defer {
            dsv41UnloadSharedEngine()
            withExtendedLifetime(loaded) {}
        }

        let engine = CompletionEngine.shared
        // A pin left by another case would make the launch look resident, which
        // is a different question from this one.
        PrefixCacheManager.shared.invalidate()
        let drained = await engine.awaitIdle(boundedBy: 60)
        XCTAssertTrue(drained, "the engine must be idle before this case launches anything")
        XCTAssertFalse(engine.hasRegisteredTurnForTesting, "and no task may be registered yet")

        var samples: [DeepSeekPreparationWindowSample] = []
        let launchStarted = Date()
        CompletionEngine.preparationHookForTesting = { moment in
            // Take the reservation a model load would take, and give it straight
            // back if the engine wrongly hands one out: a leaked claim here
            // would wedge every later case in the process.
            let stolen = engine.reserveTurnSlot()
            defer { stolen?.release() }
            samples.append(DeepSeekPreparationWindowSample(
                moment: moment,
                secondsSinceLaunchStart: Date().timeIntervalSince(launchStarted),
                isActive: engine.isActive,
                hasRegisteredTask: engine.hasRegisteredTurnForTesting,
                refusedReservation: stolen == nil
            ))
        }
        defer { CompletionEngine.preparationHookForTesting = nil }

        let generated = await run(try engine.launchTurn(request))

        XCTAssertEqual(
            samples.map(\.moment), [.preparing, .registering],
            "the window has two ends and a DeepSeek launch must enter each exactly once"
        )
        for window in samples {
            XCTAssertTrue(
                window.isActive,
                "\(window.moment.rawValue): a preparing turn occupies the slot like a running one"
            )
            XCTAssertFalse(
                window.hasRegisteredTask,
                "\(window.moment.rawValue): the task must not be registered yet -- "
                    + "that gap is the whole reason the claim exists"
            )
            XCTAssertTrue(
                window.refusedReservation,
                "\(window.moment.rawValue): a model load asking for the slot mid-preparation "
                    + "must be refused, not handed it"
            )
        }
        // Printed rather than asserted: it is a property of the machine and the
        // checkpoint, and it is the number that makes this branch worth covering
        // -- the Inkling branch's window is 232 ms, and this one contains a
        // runtime build.
        let preparing = try XCTUnwrap(samples.first)
        let registering = try XCTUnwrap(samples.last)
        print(
            "🔎 [dsv41 window] preparing at \(Int(preparing.secondsSinceLaunchStart * 1000)) ms, "
                + "registering at \(Int(registering.secondsSinceLaunchStart * 1000)) ms, "
                + "so \(Int((registering.secondsSinceLaunchStart - preparing.secondsSinceLaunchStart) * 1000)) ms "
                + "of \(Int(Date().timeIntervalSince(launchStarted) * 1000)) ms is invisible to a task-only wait"
        )

        XCTAssertGreaterThanOrEqual(generated.count, 1, "the turn must have actually generated")
        XCTAssertFalse(engine.isActive, "the launch must give the slot back when its turn ends")
        let idle = await engine.awaitIdle(boundedBy: 60)
        XCTAssertTrue(idle, "the engine must be idle again once the turn is over")
    }

    /// A launch refused for the slot never enters the window at all.
    ///
    /// This is the half that has to be cheap on this branch: the window is tens
    /// of seconds of runtime construction, and a refusal that happened AFTER it
    /// would pay that cost and populate a runtime for a turn that never runs.
    /// The hooks are placed inside the window on purpose, so their silence here
    /// is the evidence that the refusal precedes the branch.
    func testARefusedDeepSeekLaunchNeverEntersTheWindow() async throws {
        let (request, snapshot) = try makeRequest()
        let loaded = try dsv41LoadPublishedCheckpointIntoTheSharedEngine(snapshot)
        defer {
            dsv41UnloadSharedEngine()
            withExtendedLifetime(loaded) {}
        }

        let engine = CompletionEngine.shared
        let drained = await engine.awaitIdle(boundedBy: 60)
        XCTAssertTrue(drained, "the engine must be idle before this case takes the slot")

        var moments: [CompletionEngine.PreparationMomentForTesting] = []
        CompletionEngine.preparationHookForTesting = { moment in moments.append(moment) }
        defer { CompletionEngine.preparationHookForTesting = nil }

        // The shape a model load takes: an interactive claim held across its own
        // swap, which no preemption may drop.
        let holder = try XCTUnwrap(engine.reserveTurnSlot())
        XCTAssertTrue(engine.isActive)
        XCTAssertThrowsError(try engine.launchTurn(request)) { error in
            let text = (error as? CompletionLaunchError)?.errorDescription ?? "\(error)"
            XCTAssertTrue(
                text.contains("generation slot"),
                "the refusal must name what it is waiting on, got: \(text)"
            )
            XCTAssertTrue(
                text.contains("model load"),
                "and it must name a model load as a possible holder -- the ledger cannot, "
                    + "so the message has to: \(text)"
            )
        }
        XCTAssertTrue(
            moments.isEmpty,
            "a launch refused for the slot must not prepare anything, got \(moments)"
        )

        // The holder's claim must survive the refusal, and releasing it must
        // leave the engine launchable: a refusal that released somebody else's
        // claim would make the slot look free to everyone.
        XCTAssertTrue(holder.isHeld, "the refusal must not give back a claim it does not own")
        holder.release()
        XCTAssertFalse(engine.isActive, "the slot must be free once the holder releases")
        let launch = try engine.launchTurn(request)
        engine.cancelActiveTurn()
        _ = await run(launch)
        let idle = await engine.awaitIdle(boundedBy: 60)
        XCTAssertTrue(idle, "the engine must be idle again after a cancelled turn")
    }
}
