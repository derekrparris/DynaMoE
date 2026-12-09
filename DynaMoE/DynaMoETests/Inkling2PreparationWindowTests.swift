//
//  Inkling2PreparationWindowTests.swift
//  DynaMoE
//
//  Phase 9: the window a turn occupies BEFORE its task exists, observed from
//  inside a real launch instead of at the slot ledger.
//
//  `EngineTurnSlotTests` pins the ledger and the claim, and one of its cases
//  (`testAModelSwapWaitsForATurnThatIsOnlyPreparing`) pins that `awaitIdle`
//  waits for a prepared claim. Every one of those cases STANDS IN for a
//  preparing turn by calling `reserveTurnSlot()` itself, which is exactly the
//  production primitive and therefore the right shape, but it also means no
//  case has ever run a real `launchTurn` through the window. The claim could
//  have been given back a line early, the task could have been registered too
//  soon, and the ledger cases would all still pass.
//
//  So these cases launch the published checkpoint's own turn and look at the
//  engine from INSIDE `launchTurn`, through `midPreparationHookForTesting`.
//  What they add is the difference between the two occupancy readings a model
//  swap has to tell apart: a registered task (`awaitIdle`'s task branch sees
//  it) and a claim with no task yet (`isActive` sees it, a task-only wait does
//  not, and `configure` would swap the shard buffers a launch has already
//  captured). See `EngineTurnSlot.swift`.
//

import Metal
import XCTest
@testable import DynaMoE

/// What the engine looked like at one moment of a launch's preparation.
///
/// A value rather than a live reference, because the hook runs on the main
/// actor inside the launch: it records, the case asserts afterwards.
private struct PreparationWindowSample {
    var moment: CompletionEngine.PreparationMomentForTesting
    var secondsSinceLaunchStart: Double
    var isActive: Bool
    var hasRegisteredTask: Bool
    /// A model load's exact question, `reserveTurnSlot()`, answered during
    /// the window. `true` means the swap was refused, which is the answer the
    /// invariant requires.
    var refusedReservation: Bool
}

@MainActor
final class Inkling2PreparationWindowTests: XCTestCase {

    // MARK: Fixture

    /// A turn-sized request against the published checkpoint's own renderer.
    ///
    /// Two tokens: enough that a turn which ran produced something a case can
    /// count, short enough that the suite pays a prefill rather than a decode.
    private func makeRequest(
        tokenizer: DynaMoeTokenizer,
        prompt: String = "The capital of France is"
    ) throws -> CompletionTurnRequest {
        let rendered = try Inkling2Prompt().render(
            turns: [.user([.text(prompt)])], effort: 0
        )
        let ids = try tokenizer.encode(text: rendered)
        return CompletionTurnRequest(
            promptTokenIds: ids,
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

    private func message(_ error: Error) -> String {
        (error as? CompletionLaunchError)?.errorDescription ?? "\(error)"
    }

    // MARK: - The window

    /// A real launch is busy for its whole preparation, and for that whole
    /// window the engine's occupancy is a CLAIM with no task behind it.
    ///
    /// This is the reading a model swap depends on: `awaitGenerationTeardown`
    /// waits on `awaitIdle`, `isActive` answers from the claim, and a swap that
    /// waited on the registered task alone would see a free engine here and
    /// then replace the shard buffers this launch has already captured.
    func testARealLaunchIsBusyWhileItsTaskIsStillUnregistered() async throws {
        let loaded = try inkling2ConfigureAppOrderEngine()
        // `_ = loaded.engine` INSIDE the defer is what holds the checkpoint for
        // the case: a `withExtendedLifetime` placed before the turn extends
        // nothing, and an engine released mid-turn unmaps the `bytesNoCopy`
        // shard buffers the runtime is reading.
        defer {
            inkling2UnconfigureAppOrderEngine()
            _ = loaded.engine
        }

        let engine = CompletionEngine.shared
        XCTAssertFalse(engine.isActive, "the slot must be free before this case launches anything")
        XCTAssertFalse(engine.hasRegisteredTurnForTesting, "and no task may be registered yet")

        var samples: [PreparationWindowSample] = []
        let launchStarted = Date()
        CompletionEngine.preparationHookForTesting = { moment in
            // Take the reservation a model load would take, and give it straight
            // back if the engine wrongly hands one out: a leaked claim here
            // would wedge every later case in the process.
            let stolen = engine.reserveTurnSlot()
            defer { stolen?.release() }
            samples.append(PreparationWindowSample(
                moment: moment,
                secondsSinceLaunchStart: Date().timeIntervalSince(launchStarted),
                isActive: engine.isActive,
                hasRegisteredTask: engine.hasRegisteredTurnForTesting,
                refusedReservation: stolen == nil
            ))
        }
        defer { CompletionEngine.preparationHookForTesting = nil }

        let request = try makeRequest(tokenizer: loaded.tokenizer)
        let generated = await run(try engine.launchTurn(request))

        XCTAssertEqual(
            samples.map(\.moment), [.preparing, .registering],
            "the window has two ends and a launch must enter each exactly once"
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
        // checkpoint, and it is what makes the window worth covering at all.
        let preparing = try XCTUnwrap(samples.first)
        let registering = try XCTUnwrap(samples.last)
        print(
            "preparation window: preparing at \(Int(preparing.secondsSinceLaunchStart * 1000)) ms, "
                + "registering at \(Int(registering.secondsSinceLaunchStart * 1000)) ms, "
                + "so \(Int((registering.secondsSinceLaunchStart - preparing.secondsSinceLaunchStart) * 1000)) ms "
                + "of \(Int(Date().timeIntervalSince(launchStarted) * 1000)) ms is invisible to a task-only wait"
        )

        XCTAssertGreaterThanOrEqual(generated.count, 1, "the turn must have actually generated")
        XCTAssertFalse(engine.isActive, "the launch must give the slot back when its turn ends")
        let drained = await engine.awaitIdle(boundedBy: 10)
        XCTAssertTrue(drained, "the engine must be idle again once the turn is over")
    }

    /// A launch refused for the slot leaves the engine launchable.
    ///
    /// The refusal path is a `throw` from inside the claim handover, and the
    /// engine keeps a holdable slot across it: a launch that gave back a claim
    /// it did not own, or that left its own behind, would wedge every later
    /// turn in the process. Neither is visible from the ledger alone, because
    /// the ledger never sees the launch.
    func testARefusedLaunchLeavesTheEngineLaunchable() async throws {
        let loaded = try inkling2ConfigureAppOrderEngine()
        // `_ = loaded.engine` INSIDE the defer is what holds the checkpoint for
        // the case: a `withExtendedLifetime` placed before the turn extends
        // nothing, and an engine released mid-turn unmaps the `bytesNoCopy`
        // shard buffers the runtime is reading.
        defer {
            inkling2UnconfigureAppOrderEngine()
            _ = loaded.engine
        }

        let engine = CompletionEngine.shared
        let request = try makeRequest(tokenizer: loaded.tokenizer)

        // The shape a model load takes: an interactive claim, held across its
        // own swap, which no preemption may drop.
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
}
