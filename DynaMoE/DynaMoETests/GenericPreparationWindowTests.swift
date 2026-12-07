//
//  GenericPreparationWindowTests.swift
//  DynaMoETests
//
//  Phase 9: the preparation window of the GENERIC branch, observed from inside
//  a real launch.
//
//  `launchTurn` takes the single-flight slot claim and then builds a turn
//  synchronously before registering `currentGenerationTask`. For that whole
//  stretch the engine is busy and has no task, which is the reading a model
//  swap has to tell apart from an idle engine. Slices 92, 103 and 105 witnessed
//  that window in the Inkling 2 branch (`Inkling2PreparationWindowTests`) and in
//  the DeepSeek V4.1 branch (`DeepSeekV41PreparationWindowTests`).
//
//  The generic branch is the one EVERY other family takes -- Nanbeige 4.3, Ling,
//  Gemma, Spark, any plain dense transformer -- and until now it had no hook and
//  therefore no witness at all. A claim released a line early, or a task
//  registered before the last thing the turn needs, would have passed every
//  existing case: the ledger cases stand in for a preparing turn by calling
//  `reserveTurnSlot()` themselves, and the two branch cases only look at their
//  own branches.
//
//  The checkpoint is Nanbeige 4.3 33B, loaded through its dense repack: one
//  shard, dense, no expert arena, and the app's own load order. The turn is two
//  tokens because the window is the subject, not the answer.
//

import Metal
import XCTest
@testable import DynaMoE

/// What the engine looked like at one moment of a launch's preparation.
///
/// A value rather than a live reference, because the hook runs on the main actor
/// inside the launch: it records, the case asserts afterwards.
private struct GenericPreparationSample {
    var moment: CompletionEngine.PreparationMomentForTesting
    var secondsSinceLaunchStart: Double
    var isActive: Bool
    var hasRegisteredTask: Bool
    /// A model load's exact question, `reserveTurnSlot()`, answered during the
    /// window. `true` means the load was refused, which is the answer the
    /// invariant requires.
    var refusedReservation: Bool
}

@MainActor
final class GenericPreparationWindowTests: XCTestCase {

    // MARK: Fixture

    /// A turn-sized request against the checkpoint's own renderer.
    ///
    /// Two tokens: enough that a turn which ran produced something a case can
    /// count, short enough that this suite pays one prefill rather than a decode.
    /// The prompt is three tokens wide on purpose, because the window is what is
    /// being measured and a longer prompt would only make the case slower.
    private func makeRequest(
        tokenizer: DynaMoeTokenizer,
        modelConfig: ModelConfig,
        prompt: String = "Hi"
    ) throws -> CompletionTurnRequest {
        let rendered = ChatPromptFormatter.formatPrompt(
            prompt: prompt,
            cleanSystem: "You are helpful.",
            thinkingEnabled: false,
            modelSupportsThinking: true,
            modelConfig: modelConfig
        )
        let ids = try tokenizer.encode(text: rendered)
        XCTAssertFalse(ids.isEmpty, "the rendered prompt tokenized to nothing")
        return CompletionTurnRequest(
            promptTokenIds: ids,
            formattedPrompt: rendered,
            sessionId: nil,
            sampling: TurnSampling(
                temperature: 0, topP: 1, minP: 0, topK: 1,
                repetitionPenalty: 1, maxTokens: 2
            ),
            memory: TurnMemorySettings(
                executionMode: .residentRAM, budgetMode: .unrestricted, kvPrecision: .fp16
            ),
            agentToolsEnabled: false,
            thinkingEnabled: false,
            agentStep: 0,
            forceSynthesis: false,
            isSplicedContinuation: false,
            stopSequences: [],
            asOfDate: nil,
            images: []
        )
    }

    /// Pins the one default that changes the generation GRAPH rather than the
    /// prompt, so a case cannot depend on a stale flag a developer left set.
    private func pinJetSpecOff() -> () -> Void {
        let defaults = UserDefaults.standard
        let saved = defaults.object(forKey: "dynamoe_jetspec_enabled")
        defaults.set(false, forKey: "dynamoe_jetspec_enabled")
        return {
            if let saved { defaults.set(saved, forKey: "dynamoe_jetspec_enabled") }
            else { defaults.removeObject(forKey: "dynamoe_jetspec_enabled") }
        }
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

    private func message(_ error: Error) -> String {
        (error as? CompletionLaunchError)?.errorDescription ?? "\(error)"
    }

    // MARK: - The window

    /// A real generic launch is busy for its whole preparation, and for that
    /// whole window the engine's occupancy is a CLAIM with no task behind it.
    func testARealGenericLaunchIsBusyWhileItsTaskIsStillUnregistered() async throws {
        let directory = try nanbeige43SnapshotDirectory()
        let loaded = try nanbeige43ConfigureAppOrderEngine(directory: directory)
        defer {
            nanbeige43UnconfigureAppOrderEngine()
            _ = loaded.engine
        }
        let restoreJetSpec = pinJetSpecOff()
        defer { restoreJetSpec() }

        let engine = CompletionEngine.shared
        XCTAssertFalse(engine.isActive, "the slot must be free before this case launches anything")
        XCTAssertFalse(engine.hasRegisteredTurnForTesting, "and no task may be registered yet")

        var samples: [GenericPreparationSample] = []
        let launchStarted = Date()
        CompletionEngine.preparationHookForTesting = { moment in
            // Take the reservation a model load would take, and give it straight
            // back if the engine wrongly hands one out: a leaked claim here
            // would wedge every later case in the process.
            let stolen = engine.reserveTurnSlot()
            defer { stolen?.release() }
            samples.append(GenericPreparationSample(
                moment: moment,
                secondsSinceLaunchStart: Date().timeIntervalSince(launchStarted),
                isActive: engine.isActive,
                hasRegisteredTask: engine.hasRegisteredTurnForTesting,
                refusedReservation: stolen == nil
            ))
        }
        defer { CompletionEngine.preparationHookForTesting = nil }

        let request = try makeRequest(
            tokenizer: loaded.tokenizer, modelConfig: loaded.modelConfig
        )
        let generated = await run(try engine.launchTurn(request))

        XCTAssertEqual(
            samples.map(\.moment), [.preparing, .registering],
            "the generic branch enters both ends of the window exactly once"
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
        // Printed rather than asserted: it is a property of the machine, the
        // checkpoint and the cache, and it is what makes the window worth
        // covering at all.
        let preparing = try XCTUnwrap(samples.first)
        let registering = try XCTUnwrap(samples.last)
        print(
            "generic preparation window: preparing at \(Int(preparing.secondsSinceLaunchStart * 1000)) ms, "
                + "registering at \(Int(registering.secondsSinceLaunchStart * 1000)) ms, "
                + "so \(Int((registering.secondsSinceLaunchStart - preparing.secondsSinceLaunchStart) * 1000)) ms "
                + "is invisible to a task-only wait"
        )
        XCTAssertGreaterThanOrEqual(generated.count, 1, "the turn must have actually generated")
        XCTAssertFalse(engine.isActive, "the launch must give the slot back when its turn ends")
        let drained = await engine.awaitIdle(boundedBy: 10)
        XCTAssertTrue(drained, "the engine must be idle again once the turn is over")
    }

    /// A launch refused for the slot leaves the generic branch launchable.
    ///
    /// The refusal is a `throw` from inside the claim handover, and the engine
    /// keeps a holdable slot across it: a launch that gave back a claim it did
    /// not own, or that left its own behind, would wedge every later turn in the
    /// process, and neither is visible from the ledger alone.
    func testARefusedLaunchLeavesTheGenericBranchLaunchable() async throws {
        let directory = try nanbeige43SnapshotDirectory()
        let loaded = try nanbeige43ConfigureAppOrderEngine(directory: directory)
        defer {
            nanbeige43UnconfigureAppOrderEngine()
            _ = loaded.engine
        }
        let restoreJetSpec = pinJetSpecOff()
        defer { restoreJetSpec() }

        let engine = CompletionEngine.shared
        let request = try makeRequest(
            tokenizer: loaded.tokenizer, modelConfig: loaded.modelConfig
        )

        // The shape a model load takes: an interactive claim, held across its own
        // swap, which no preemption may drop.
        let holder = try XCTUnwrap(engine.reserveTurnSlot())
        XCTAssertTrue(engine.isActive)

        do {
            _ = try engine.launchTurn(request)
            XCTFail("a launch holding no claim must be refused while the slot is claimed")
        } catch {
            let text = message(error)
            XCTAssertTrue(
                text.contains("model load"),
                "the refusal must name the load as a possible holder, since the ledger cannot: \(text)"
            )
        }
        XCTAssertTrue(holder.isHeld, "the refused launch must not give back a claim it does not own")
        XCTAssertTrue(engine.isActive, "and the holder must still be the one occupying the slot")

        holder.release()
        XCTAssertFalse(engine.isActive)

        let generated = await run(try engine.launchTurn(request))
        XCTAssertGreaterThanOrEqual(generated.count, 1, "the engine must still be able to run a turn")
        XCTAssertFalse(engine.isActive)
    }
    /// A structural fingerprint of a descriptor list.
    ///
    /// `EngineCachedLayer` carries forty optional tensor references and is not
    /// `Equatable`, so a cached list and a freshly built one are compared through
    /// the fields that decide what a turn dispatches: the layer's index, its
    /// attention and MLP kinds, its slots, and the names and offsets of the
    /// projections it resolves.
    private func fingerprint(_ layers: [EngineCachedLayer]) -> [String] {
        layers.map { layer in
            [
                "\(layer.layerIndex)",
                "\(layer.attentionType)",
                "\(layer.mlpType)",
                "\(layer.fullAttnIndex)",
                "\(layer.linAttnIndex)",
                layer.norm1Tensor?.name ?? "-",
                layer.norm2Tensor?.name ?? "-",
                layer.denseGateWeight?.name ?? "-",
                layer.denseUpWeight?.name ?? "-",
                layer.denseDownWeight?.name ?? "-",
                layer.qProjTensor?.name ?? "-",
                layer.oProjTensor?.name ?? "-",
                layer.routerTensor?.name ?? "-",
                "\(layer.qProjTensor?.offsetStart ?? 0)"
            ].joined(separator: "|")
        }
    }

    // MARK: - The cached layer list

    /// The list a turn uses is the one a fresh build produces.
    ///
    /// `configure` builds the descriptors once and `layerDescriptors()` serves
    /// them. A cache keyed on the wrong thing, or one that outlived the checkpoint
    /// it was built for, would hand the launch a different set of layers than the
    /// builder does -- and every downstream symptom of that is silent, because the
    /// projections it resolves are still real tensor names.
    func testTheDescriptorsATurnUsesAreTheOnesAFreshBuildProduces() throws {
        let directory = try nanbeige43SnapshotDirectory()
        let loaded = try nanbeige43ConfigureAppOrderEngine(directory: directory)
        // The teardown is a `defer`, like every sibling case: the shard buffers
        // are `bytesNoCopy` views of the engine's mappings, so a throw between
        // here and the end would leave the shared engine configured while
        // `loaded` (the mappings' owner) goes out of scope -- the next case
        // would then read freed memory rather than fail cleanly.
        defer { nanbeige43UnconfigureAppOrderEngine() }
        let engine = CompletionEngine.shared

        let served = engine.layerDescriptors()
        let fresh = InferenceEngine.shared.buildCachedLayers(
            summary: loaded.summary, config: loaded.modelConfig
        )
        XCTAssertFalse(served.isEmpty, "the loaded checkpoint describes at least one layer")
        XCTAssertEqual(served.count, fresh.count, "one descriptor per layer, cached or built")
        XCTAssertEqual(
            fingerprint(served), fingerprint(fresh),
            "the cached list must be the list the builder produces"
        )
        // The builder is deterministic and `layerDescriptors()` falls back to
        // it, so this equality cannot tell a cache hit from a rebuild -- it
        // pins that the answer is right, and the timing case below is what
        // witnesses that no rebuild happens.
        XCTAssertEqual(
            fingerprint(engine.layerDescriptors()), fingerprint(served),
            "a second read must answer the same descriptors as the first"
        )

        // An unload has no layers to describe: the cache goes with the checkpoint.
        // (The teardown is deferred above and is idempotent.)
        nanbeige43UnconfigureAppOrderEngine()
        _ = loaded.engine
        XCTAssertTrue(
            engine.layerDescriptors().isEmpty,
            "a retired checkpoint must not keep answering with its own layers"
        )
    }

    /// The window no longer rebuilds the descriptor list.
    ///
    /// Before the cache this called `buildCachedLayers` once per launch: 89.6 ms of
    /// `launchTurn`'s synchronous prefix on the published checkpoint, 79% of the
    /// whole window, on the main actor. Both turns here launch AFTER `configure`
    /// built the list, so both are cheap; the bound is four times the 12-24 ms the
    /// window measures, so it fails on a rebuild and not on a slow machine.
    func testThePreparationWindowDoesNotRebuildTheDescriptorList() async throws {
        let directory = try nanbeige43SnapshotDirectory()
        let loaded = try nanbeige43ConfigureAppOrderEngine(directory: directory)
        defer {
            nanbeige43UnconfigureAppOrderEngine()
            _ = loaded.engine
        }
        let restoreJetSpec = pinJetSpecOff()
        defer { restoreJetSpec() }

        let engine = CompletionEngine.shared
        let request = try makeRequest(tokenizer: loaded.tokenizer, modelConfig: loaded.modelConfig)

        var marks: [CompletionEngine.PreparationMomentForTesting] = []
        var stamps: [Double] = []
        let started = Date()
        CompletionEngine.preparationHookForTesting = { moment in
            marks.append(moment)
            stamps.append(Date().timeIntervalSince(started))
        }
        defer { CompletionEngine.preparationHookForTesting = nil }

        var windows: [Double] = []
        for _ in 0..<2 {
            let before = marks.count
            let generated = await run(try engine.launchTurn(request))
            XCTAssertGreaterThanOrEqual(generated.count, 1, "the turn must have actually generated")
            XCTAssertEqual(
                marks.count - before, 2,
                "each launch enters both ends of the window exactly once"
            )
            if marks.count - before == 2 {
                windows.append((stamps[before + 1] - stamps[before]) * 1000)
            }
            let drained = await engine.awaitIdle(boundedBy: 30)
            XCTAssertTrue(drained, "the engine must be idle before the next launch")
        }

        // The BOUND is a ratio of a fresh build measured in the same process on
        // the same checkpoint, not an absolute millisecond count: the whole point
        // of the cache is that a launch stops paying for a build it does not
        // need, and the build itself is what this machine's speed is measured
        // against. An absolute 60 ms bound said the same thing on this machine and
        // would fail on a slower one with nothing wrong.
        var fresh: [Double] = []
        for _ in 0..<2 {
            let buildStarted = Date()
            _ = InferenceEngine.shared.buildCachedLayers(
                summary: loaded.summary, config: loaded.modelConfig
            )
            fresh.append(Date().timeIntervalSince(buildStarted) * 1000)
        }
        let printing = windows.map { String(format: "%.1f ms", $0) }.joined(separator: ", ")
        let builds = fresh.map { String(format: "%.1f ms", $0) }.joined(separator: ", ")
        print("generic preparation window with the descriptor cache: \(printing)")
        print("a fresh descriptor build of the same checkpoint: \(builds)")
        let fastestBuild = fresh.min() ?? 0
        XCTAssertGreaterThan(fastestBuild, 0, "the build has to cost something to be a bound")
        for (index, window) in windows.enumerated() {
            XCTAssertLessThan(
                window, fastestBuild,
                "launch \(index + 1) rebuilt the descriptor list: window \(printing) against a "
                    + "fresh build of \(builds). It is a pure function of the loaded checkpoint "
                    + "and `configure` builds it once."
            )
        }
    }

    // MARK: - The cached role tensors

    /// A comparable form of the role tensors a turn binds.
    ///
    /// Names and shard offsets: what a launch would actually bind. A cached
    /// resolution and a fresh one must agree on both, or the turn would read a
    /// different byte range than the checkpoint says.
    private func roleFingerprint(_ roles: CompletionEngine.GenericRoleTensors) -> [String] {
        func describe(_ tensor: TensorMetadata?) -> String {
            guard let tensor else { return "-" }
            return "\(tensor.name)@\(tensor.shardIndex):\(tensor.offsetStart)"
        }
        return [
            "\(roles.isNanbeigeShape)",
            describe(roles.embedWeight),
            describe(roles.embedScale),
            describe(roles.embedBias),
            describe(roles.finalHcNormWeight),
            describe(roles.finalHcDownWeight),
            describe(roles.finalHcUpWeight),
            describe(roles.normTensor),
            describe(roles.lmHeadWeight),
            describe(roles.lmHeadScale),
            describe(roles.lmHeadBias)
        ]
    }

    /// The role tensors a turn binds are the ones a fresh scan finds, and an
    /// unload forgets them.
    func testTheRoleTensorsATurnBindsAreTheOnesAFreshScanFinds() throws {
        let directory = try nanbeige43SnapshotDirectory()
        let loaded = try nanbeige43ConfigureAppOrderEngine(directory: directory)
        defer {
            nanbeige43UnconfigureAppOrderEngine()
            _ = loaded.engine
        }
        let engine = CompletionEngine.shared

        let cached = try XCTUnwrap(engine.genericRoleTensors(), "the loaded checkpoint resolves its roles")
        let fresh = CompletionEngine.GenericRoleTensors.resolve(
            summary: loaded.summary, config: loaded.modelConfig
        )
        XCTAssertEqual(roleFingerprint(cached), roleFingerprint(fresh))
        XCTAssertNotNil(cached.embedWeight, "a checkpoint with no embedding weight cannot run a turn")
        XCTAssertNotNil(cached.lmHeadWeight)
        // Not false by accident: the legacy probe is the 22-layer shape check the
        // hyperparameter fallbacks read, and this checkpoint is 52 layers with
        // ordinary projections, so the 4.3 family's identity comes from
        // `ModelConfig.isNanbeige43Model` rather than from here.
        XCTAssertFalse(
            cached.isNanbeigeShape,
            "a 52-layer checkpoint is not the 22-layer legacy shape the fallbacks read"
        )

        nanbeige43UnconfigureAppOrderEngine()
        _ = loaded.engine
        XCTAssertNil(
            engine.genericRoleTensors(),
            "a retired checkpoint must not keep answering with its own role tensors"
        )
    }

    /// The second read is served, not re-scanned.
    ///
    /// `resolve` is the scan the launch used to run in front of every turn: 9.3 ms
    /// on this checkpoint. The comparison is a RATIO, so it holds on a machine of
    /// any speed; the margin is set at 10x against a measured 9.3 ms versus a
    /// dictionary-free property read.
    func testTheRoleTensorsAreServedFromTheCache() throws {
        let directory = try nanbeige43SnapshotDirectory()
        let loaded = try nanbeige43ConfigureAppOrderEngine(directory: directory)
        defer {
            nanbeige43UnconfigureAppOrderEngine()
            _ = loaded.engine
        }
        let engine = CompletionEngine.shared
        _ = try XCTUnwrap(engine.genericRoleTensors())

        var buildSeconds: [Double] = []
        var cachedSeconds: [Double] = []
        for _ in 0..<3 {
            let buildStart = Date()
            _ = CompletionEngine.GenericRoleTensors.resolve(
                summary: loaded.summary, config: loaded.modelConfig
            )
            buildSeconds.append(Date().timeIntervalSince(buildStart))

            let cachedStart = Date()
            _ = engine.genericRoleTensors()
            cachedSeconds.append(Date().timeIntervalSince(cachedStart))
        }
        let build = buildSeconds.min() ?? 0
        let cached = cachedSeconds.min() ?? 0
        print(
            "role tensor resolution: scan \(String(format: "%.2f", build * 1000)) ms, "
                + "cached \(String(format: "%.3f", cached * 1000)) ms"
        )
        XCTAssertGreaterThan(build, 0)
        XCTAssertLessThan(
            cached * 10, build,
            "the cached read must not re-scan the tensor list"
        )
    }
}
