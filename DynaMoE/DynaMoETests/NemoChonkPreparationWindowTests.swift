//
//  NemoChonkPreparationWindowTests.swift
//  DynaMoE
//
//  Phase 8 item 4: a model switch meeting a NemoChonk turn that has no task yet.
//
//  `launchTurn` takes the single-flight slot claim and then builds the turn
//  synchronously before registering `currentGenerationTask`. For that whole
//  stretch the engine is busy and has no task, which is the reading a model
//  swap has to tell apart from an idle engine. The Inkling 2, DeepSeek V4.1 and
//  generic branches each have a witness for that window
//  (`Inkling2PreparationWindowTests`, `DeepSeekV41PreparationWindowTests`,
//  `GenericPreparationWindowTests`); this is the Mistral 5 Nano branch's.
//
//  The window here is not a config decode: it is where the DEVICE graph is
//  built (22 Metal kernels, the 47.92 GB expert arena's 2,048 slots installed
//  by pread) and the vision tower is decoded, on the first turn after a load.
//  A swap that waited on the registered task alone would see a free engine for
//  that whole stretch, call `configure`, and replace the shard buffers this
//  launch had already captured -- the SIGSEGV-on-unmapped-memory failure mode,
//  arriving nowhere near its cause.
//
//  Two ends, both read from inside `launchTurn` through
//  `preparationHookForTesting`: `.preparing` (the claim is taken and the branch
//  has released `stateLock`, nothing built) and `.registering` (the forward
//  exists, the task is about to be registered). At each end the case asks the
//  load path's own three questions: `isActive` (which folds the claim),
//  `hasRegisteredTurnForTesting` (which does not), and `reserveTurnSlot()`
//  (what a model load actually calls).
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
private struct NemoChonkPreparationSample {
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
final class NemoChonkPreparationWindowTests: XCTestCase {

    // MARK: - Fixture

    private func snapshot() throws -> URL {
        let hub = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(
                ".cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots"
            )
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: hub, includingPropertiesForKeys: nil
        ) else {
            throw XCTSkip("the NemoChonk hub directory is missing")
        }
        guard let snapshot = entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
            .first(where: {
                nemoChonkSnapshotIsComplete($0)
            }) else {
            throw XCTSkip("the NemoChonk snapshot is not downloaded")
        }
        return snapshot
    }

    private func bridgedConfig() throws -> ModelConfig {
        let json = "{\"model_type\":\"mistral_large5\",\"architectures\":[\"MistralLarge5ForConditionalGeneration\"]}"
        return try JSONDecoder().decode(ModelConfig.self, from: Data(json.utf8))
    }

    /// Configures the shared engine the way the app does, and returns the
    /// engine that owns the shard mappings (the buffers point into them).
    private func configureEngine(_ snapshot: URL) throws -> DynaMoeEngine {
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let indexed = try engine.getSummary()
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let segmented = try InferenceEngine.segmentShardsForMetal(
            indexed, maxBufferLength: UInt64(device.maxBufferLength)
        )
        var buffers: [UInt32: MTLBuffer] = [:]
        for shard in segmented.shards {
            let length = Int(shard.length)
            guard length > 0, length <= Int(device.maxBufferLength),
                  let pointer = UnsafeMutableRawPointer(bitPattern: UInt(shard.baseAddress)),
                  let buffer = device.makeBuffer(
                      bytesNoCopy: pointer, length: length, options: .storageModeShared,
                      deallocator: nil
                  ) else { continue }
            buffers[shard.index] = buffer
        }
        let tokenizer = try DynaMoeTokenizer.newTekken(
            tekkenPath: snapshot.appendingPathComponent("tekken.json").path
        )
        savedEngineConfiguration = CompletionEngine.shared.configurationSnapshot()
        savedOperatorDefaults = NemoChonkOperatorDefaults.neutralize()
        CompletionEngine.shared.configure(
            summary: segmented, modelConfig: try bridgedConfig(),
            tokenizer: tokenizer, shardBuffers: buffers,
            activeLoadedModelPath: snapshot.path
        )
        return engine
    }

    private var savedEngineConfiguration: CompletionEngine.ConfigurationSnapshot?
    private var savedOperatorDefaults: (() -> Void)?

    private func unconfigure() {
        savedOperatorDefaults?()
        savedOperatorDefaults = nil
        if let savedEngineConfiguration {
            CompletionEngine.shared.restoreConfiguration(savedEngineConfiguration)
            self.savedEngineConfiguration = nil
        } else {
            CompletionEngine.shared.configure(
                summary: nil, modelConfig: nil, tokenizer: nil,
                shardBuffers: [:], activeLoadedModelPath: nil
            )
        }
    }

    /// A turn-sized request: the reference prompt's first six tokens (the
    /// prefix `NemoChonkDeviceResumeTests` uses), two tokens of reply.
    ///
    /// Two tokens: enough that a turn which ran produced something a case can
    /// count, short enough that the suite pays a prefill and two positions
    /// rather than a decode.
    private func makeRequest() -> CompletionTurnRequest {
        let promptIds: [UInt32] = [1, 36, 3745, 69242, 1322, 7435]
        return CompletionTurnRequest(
            promptTokenIds: promptIds,
            formattedPrompt: "<s>[INST]Hello[/INST]",
            sessionId: nil,
            sampling: TurnSampling(
                temperature: 0, topP: 1, minP: 0, topK: 1,
                repetitionPenalty: 1, maxTokens: 2
            ),
            memory: TurnMemorySettings(
                executionMode: .residentRAM, budgetMode: .unrestricted, kvPrecision: .fp32
            ),
            agentToolsEnabled: false,
            thinkingEnabled: true
        )
    }

    /// Drains a launch and returns what it generated, failing the case on a
    /// transport-level failure event.
    private func run(_ launch: CompletionLaunch) async -> [UInt32] {
        var generated: [UInt32] = []
        for await event in launch.stream {
            switch event {
            case .finished(let result):
                generated = result.generatedTokenIds
            case .failedTurn(let failure):
                XCTFail("the turn failed: \(failure.message)")
            default:
                break
            }
        }
        return generated
    }

    // MARK: - The window

    /// A real NemoChonk launch is busy for its whole preparation, and for that
    /// whole window the engine's occupancy is a CLAIM with no task behind it.
    ///
    /// This is the reading a model swap depends on: `awaitGenerationTeardown`
    /// waits on `awaitIdle`, `isActive` answers from the claim, and a swap that
    /// waited on the registered task alone would see a free engine here and
    /// then replace the shard buffers this launch has already captured.
    func testARealNemoChonkLaunchIsBusyForItsWholeDeviceBuild() async throws {
        let snapshot = try snapshot()
        let engine = try configureEngine(snapshot)
        // The engine is held to the END of the case: `unconfigure` drops the
        // shard buffers, and the forward holds `bytesNoCopy` buffers over the
        // same mappings. Reading `engine` inside the defer is what keeps it
        // alive.
        defer {
            unconfigure()
            _ = engine
        }

        let shared = CompletionEngine.shared
        // A pin left by another case would make the launch look resident, which
        // is a different question from this one. Saved and restored so this
        // case does not wipe the pin another case left.
        let priorPin = PrefixCacheManager.shared.stateSnapshot()
        defer { PrefixCacheManager.shared.restoreState(priorPin) }
        PrefixCacheManager.shared.invalidate()
        let drained = await shared.awaitIdle(boundedBy: 60)
        XCTAssertTrue(drained, "the engine must be idle before this case launches anything")
        XCTAssertFalse(shared.isActive, "the slot must be free before this case launches anything")
        XCTAssertFalse(shared.hasRegisteredTurnForTesting, "and no task may be registered yet")

        var samples: [NemoChonkPreparationSample] = []
        let launchStarted = Date()
        CompletionEngine.preparationHookForTesting = { moment in
            // Take the reservation a model load would take, and give it straight
            // back if the engine wrongly hands one out: a leaked claim here
            // would wedge every later case in the process.
            let stolen = shared.reserveTurnSlot()
            defer { stolen?.release() }
            samples.append(NemoChonkPreparationSample(
                moment: moment,
                secondsSinceLaunchStart: Date().timeIntervalSince(launchStarted),
                isActive: shared.isActive,
                hasRegisteredTask: shared.hasRegisteredTurnForTesting,
                refusedReservation: stolen == nil
            ))
        }
        defer { CompletionEngine.preparationHookForTesting = nil }

        let generated = await run(try shared.launchTurn(makeRequest()))

        XCTAssertEqual(
            samples.map(\.moment), [.preparing, .registering],
            "the window has two ends and a NemoChonk launch must enter each exactly once"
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
        // checkpoint. On this branch the window contains the device graph's
        // build and the arena's install, which is why it is worth covering.
        let preparing = try XCTUnwrap(samples.first)
        let registering = try XCTUnwrap(samples.last)
        print(
            "🔎 [nemochonk window] preparing at \(Int(preparing.secondsSinceLaunchStart * 1000)) ms, "
                + "registering at \(Int(registering.secondsSinceLaunchStart * 1000)) ms, "
                + "so \(Int((registering.secondsSinceLaunchStart - preparing.secondsSinceLaunchStart) * 1000)) ms "
                + "of \(Int(Date().timeIntervalSince(launchStarted) * 1000)) ms is invisible to a task-only wait"
        )

        XCTAssertGreaterThanOrEqual(generated.count, 1, "the turn must have actually generated")
        XCTAssertFalse(shared.isActive, "the launch must give the slot back when its turn ends")
        let idle = await shared.awaitIdle(boundedBy: 60)
        XCTAssertTrue(idle, "the engine must be idle again once the turn is over")
    }

    /// A launch refused for the slot never enters the window at all.
    ///
    /// This is the half that has to be cheap on this branch: the window is the
    /// device graph's build, and a refusal that happened AFTER it would pay
    /// that cost and build a forward for a turn that never runs. The hooks are
    /// placed inside the window on purpose, so their silence here is the
    /// evidence that the refusal precedes the branch.
    func testARefusedNemoChonkLaunchNeverEntersTheWindow() async throws {
        let snapshot = try snapshot()
        let engine = try configureEngine(snapshot)
        defer {
            unconfigure()
            _ = engine
        }

        let shared = CompletionEngine.shared
        let drained = await shared.awaitIdle(boundedBy: 60)
        XCTAssertTrue(drained, "the engine must be idle before this case takes the slot")

        var moments: [CompletionEngine.PreparationMomentForTesting] = []
        CompletionEngine.preparationHookForTesting = { moment in moments.append(moment) }
        defer { CompletionEngine.preparationHookForTesting = nil }

        // The shape a model load takes: an interactive claim held across its own
        // swap, which no preemption may drop.
        let holder = try XCTUnwrap(shared.reserveTurnSlot())
        XCTAssertTrue(shared.isActive)
        XCTAssertThrowsError(try shared.launchTurn(makeRequest())) { error in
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
        XCTAssertTrue(holder.isHeld, "the refused launch must not give back a claim it does not own")
        XCTAssertTrue(shared.isActive, "and the holder must still be the one occupying the slot")

        holder.release()
        XCTAssertFalse(shared.isActive)

        let generated = await run(try shared.launchTurn(makeRequest()))
        XCTAssertGreaterThanOrEqual(generated.count, 1, "the engine must still be able to run a turn")
        XCTAssertFalse(shared.isActive)
    }
}
