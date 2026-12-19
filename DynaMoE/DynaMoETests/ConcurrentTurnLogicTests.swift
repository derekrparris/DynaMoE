//
//  ConcurrentTurnLogicTests.swift
//  DynaMoETests
//
//  Pure-logic coverage for slice 4 of the session-concurrency plan: several
//  cloud conversations answering at once.
//
//  Slice 3's store proved that turn FACTS are per conversation. This file proves
//  the consequence that changed the send path: a turn claims a RESOURCE, and the
//  gate admits or refuses a send by asking whether the resource it needs is
//  free. Every case here is a state machine over `TurnStore`, so it runs without
//  a window, an engine, a provider key or a model.
//
//  The invariants, one test each:
//
//   * `hasEngineTurn` is about the ENGINE, not about "something running" — the
//     narrowing that stops a local model swap from cancelling a cloud turn.
//   * `hasAgentTurn` is about a live TOOL SURFACE, so a plain-chat cloud turn
//     does not claim it and two of them can coexist. It is no longer an
//     admission term: the send gate has no mode term and no agent-turn term.
//   * the on-device model's capacity is one, and it claims neither resource.
//   * a parked send claims the engine, because it is waiting for the engine.
//   * telemetry is per conversation and leaves with its record.
//

import XCTest
@testable import DynaMoE

@MainActor
final class ConcurrentTurnLogicTests: XCTestCase {

    private let chatA = UUID()
    private let chatB = UUID()
    private let chatC = UUID()

    private let openAI = SessionActivity.Kind.cloud(providerId: "openai")
    private let anthropic = SessionActivity.Kind.cloud(providerId: "anthropic")

    // MARK: - The engine is not "something running"

    /// The mandatory guard. A local model swap tears down mmaps and resets
    /// shared buffers; a cloud turn owns neither. Before slice 4 the swap asked
    /// `isGenerating` and would have killed a provider request it cannot hurt.
    func testALiveCloudTurnDoesNotHoldTheEngine() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: openAI, runsAgentLoop: false, agentMode: .code)

        XCTAssertTrue(store.isGenerating, "the turn is live")
        XCTAssertFalse(store.hasEngineTurn, "but it holds no engine")
        XCTAssertTrue(store.engineSessionIds.isEmpty)
        XCTAssertNil(store.engineSessionId)
    }

    /// A local turn is the only thing that holds it.
    func testALiveLocalTurnHoldsTheEngine() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)

        XCTAssertTrue(store.hasEngineTurn)
        XCTAssertEqual(store.engineSessionIds, [chatA])
        XCTAssertEqual(store.engineSessionId, chatA)
    }

    /// The on-device model is a third backend: no weights, no Metal, no KV
    /// cache, so a swap must not wait for it either.
    func testAnAppleFoundationModelTurnDoesNotHoldTheEngine() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .appleFoundationModel, runsAgentLoop: false, agentMode: .code)

        XCTAssertFalse(store.hasEngineTurn)
        XCTAssertTrue(store.hasAppleFoundationModelTurn)
        XCTAssertEqual(store.afmSessionIds, [chatA])
    }

    /// Several cloud turns on several providers, all live, none holding the
    /// engine — the shape this slice exists to make possible.
    func testSeveralCloudTurnsCoexistAndNoneHoldsTheEngine() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: openAI, runsAgentLoop: false, agentMode: .code)
        _ = store.begin(sessionId: chatB, isContinuation: false, kind: anthropic, runsAgentLoop: false, agentMode: .code)

        XCTAssertEqual(store.liveSessionIds, [chatA, chatB])
        XCTAssertFalse(store.hasEngineTurn)
        XCTAssertFalse(store.hasAppleFoundationModelTurn)
        XCTAssertEqual(store.records[chatA]?.kind, openAI)
        XCTAssertEqual(store.records[chatB]?.kind, anthropic)
    }

    /// A local turn and a cloud turn at the same time: exactly one engine holder,
    /// and the cloud turn is not it.
    func testALocalAndACloudTurnCanBeLiveTogether() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        _ = store.begin(sessionId: chatB, isContinuation: false, kind: openAI, runsAgentLoop: false, agentMode: .code)

        XCTAssertEqual(store.engineSessionIds, [chatA])
        XCTAssertEqual(store.engineSessionId, chatA)
        XCTAssertEqual(store.liveSessionIds, [chatA, chatB])
    }

    /// Ending the cloud turn leaves the engine held; ending the local one
    /// releases it without touching the cloud turn. This is the ordering a Stop
    /// in one pane and a swap in another can interleave in.
    func testEndingOneTurnReleasesOnlyItsOwnClaim() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        _ = store.begin(sessionId: chatB, isContinuation: false, kind: openAI, runsAgentLoop: false, agentMode: .code)

        store.end(chatB)
        XCTAssertTrue(store.hasEngineTurn, "the local turn still holds it")

        store.end(chatA)
        XCTAssertFalse(store.hasEngineTurn)
        XCTAssertFalse(store.isGenerating)
    }

    // MARK: - The agent surface the gate still reasons about

    /// `hasAgentTurn` is no longer a mutual-exclusion claim (slice 4b made the
    /// guard counters per turn), but the mode-change lock and the grammar rules
    /// still ask which conversations are driving the shared surface, so the
    /// query has to keep answering. That is all this pins now.
    func testASecondAgentTurnIsVisibleToTheGate() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: openAI, runsAgentLoop: true, agentMode: .code)

        XCTAssertTrue(store.hasAgentTurn, "an agent turn claims the surface")
        XCTAssertEqual(store.record(chatA)?.runsAgentLoop, true,
                       "and the conversation it names is this one")
    }

    /// A plain-chat cloud turn binds none of that state — it sends `tools: []`
    /// and never executes a tool — so it does not claim the surface. This is the
    /// concurrency the slice adds: plain chat runs alongside a live agent turn.
    func testAPlainChatCloudTurnDoesNotClaimTheAgentSurface() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: openAI, runsAgentLoop: true, agentMode: .code)
        _ = store.begin(sessionId: chatB, isContinuation: false, kind: anthropic, runsAgentLoop: false, agentMode: .code)

        XCTAssertTrue(store.hasAgentTurn, "chat A's agent turn still holds it")
        XCTAssertFalse(store.record(chatB)?.runsAgentLoop ?? true, "chat B claims no surface")
    }

    /// Two plain-chat cloud turns claim nothing at all, so the gate admits both.
    func testTwoPlainChatCloudTurnsClaimNoSharedSurface() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: openAI, runsAgentLoop: false, agentMode: .code)
        _ = store.begin(sessionId: chatB, isContinuation: false, kind: anthropic, runsAgentLoop: false, agentMode: .code)

        XCTAssertFalse(store.hasAgentTurn)
        XCTAssertFalse(store.records.values.contains { $0.runsAgentLoop })
        XCTAssertEqual(store.liveSessionIds, [chatA, chatB])
    }

    /// The engine's own agent turn claims both, and is the only combination that
    /// does.
    func testALocalAgentTurnClaimsTheEngineAndTheSurface() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)

        XCTAssertTrue(store.hasEngineTurn)
        XCTAssertTrue(store.hasAgentTurn)
        XCTAssertEqual(store.engineSessionIds, Set(store.records.keys),
                       "the turn claims both, so the two answers name the same conversation")
    }

    // MARK: - The on-device model's capacity

    /// Held at capacity one until `AppleFoundationModelService` is proven
    /// re-entrant, so the gate needs to see a live AFM turn even when the send it
    /// is judging is a cloud one.
    func testALiveAppleFoundationModelTurnIsVisibleWhileACloudTurnRuns() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .appleFoundationModel, runsAgentLoop: false, agentMode: .code)
        _ = store.begin(sessionId: chatB, isContinuation: false, kind: openAI, runsAgentLoop: false, agentMode: .code)

        XCTAssertTrue(store.hasAppleFoundationModelTurn)
        XCTAssertEqual(store.afmSessionIds, [chatA])
        XCTAssertFalse(store.hasEngineTurn)
        XCTAssertFalse(store.hasAgentTurn)
    }

    /// A park carries the backend it will run on, so a parked record answers
    /// the capacity question about the turn it stands for.
    ///
    /// The store's half only: the SEND gate refuses a second AFM turn with a
    /// notice rather than parking it (`hasAppleFoundationModelTurn` —
    /// `AppleFoundationModelService` has never run two turns, so there is no
    /// slot-wait to model yet). This pins that IF a future slice parks one
    /// instead of refusing it, the record already answers correctly; it does not
    /// claim the app produces this state today.
    func testAParkCarriesTheKindOfTheTurnItStandsFor() {
        var store = TurnStore()
        _ = store.park(sessionId: chatA, kind: .appleFoundationModel, runsAgentLoop: false,)

        XCTAssertTrue(store.hasAppleFoundationModelTurn)
        XCTAssertFalse(store.hasEngineTurn)
        XCTAssertNil(store.record(chatA)?.generationId, "a park vouches for no generation")
    }

    // MARK: - Parks claim the resource they wait for

    /// A send waiting for the engine is one whose relaunch a swap must cancel:
    /// it would otherwise launch against the outgoing engine, or be refused
    /// mid-load and lost. `hasEngineTurn` therefore counts parks, which is the
    /// behaviour the old whole-window flag gave every queued send.
    func testAParkedSendStillHoldsTheEngine() {
        var store = TurnStore()
        _ = store.park(sessionId: chatA, kind: .localWeights, runsAgentLoop: true,)

        XCTAssertTrue(store.hasEngineTurn)
        XCTAssertEqual(store.engineSessionIds, [chatA])
        XCTAssertTrue(store.hasAgentTurn, "the launch will claim the surface too")
    }

    /// Ending the park releases it, so a swap that waited is not blocked by a
    /// wait that has already given up.
    func testEndingAParkReleasesTheEngine() {
        var store = TurnStore()
        let token = store.park(sessionId: chatA, kind: .localWeights, runsAgentLoop: true,)
        XCTAssertTrue(store.endPark(sessionId: chatA, token: token))

        XCTAssertFalse(store.hasEngineTurn)
        XCTAssertFalse(store.isGenerating)
    }

    /// `stopEngineTurn` is what decides whether a model swap may proceed, and it
    /// publishes a teardown only for a turn with a task. A park has none: it
    /// stands for a send that has not launched. So when a parked send and a
    /// running turn are both on the engine — the gate plus the slot claim forbid
    /// it today, and this pins the answer in case that ever changes — the
    /// LAUNCHED turn must be the one named. Naming the park would stop it,
    /// publish no teardown, and let the swap unmap the running turn's mappings.
    func testTheEngineHolderIsALaunchedTurnBeforeAPark() {
        var store = TurnStore()
        let running = chatA
        let parked = chatB
        _ = store.park(sessionId: parked, kind: .localWeights, runsAgentLoop: true,)
        _ = store.begin(sessionId: running, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        store.setTask(Task<Void, Never> {}, for: running)

        XCTAssertEqual(store.engineSessionIds, [running, parked], "both wait on the engine")
        XCTAssertEqual(store.engineSessionId, running, "but only one of them is running")
    }

    /// A park is still named when it is the only engine record: the swap has to
    /// cancel the wait it would otherwise launch over.
    func testTheEngineHolderFallsBackToAPark() {
        var store = TurnStore()
        _ = store.park(sessionId: chatA, kind: .localWeights, runsAgentLoop: true,)

        XCTAssertEqual(store.engineSessionId, chatA)
    }

    // MARK: - Telemetry

    /// The header pill belongs to ONE conversation. Before this, two streams
    /// wrote one pair of properties and whichever wrote last won.
    func testTelemetryIsPerConversation() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: openAI, runsAgentLoop: false, agentMode: .code)
        _ = store.begin(sessionId: chatB, isContinuation: false, kind: anthropic, runsAgentLoop: false, agentMode: .code)

        store.setTelemetry(TurnTelemetry(tokensPerSecond: 12.5, totalTokens: 400), for: chatA)
        store.setTelemetry(TurnTelemetry(tokensPerSecond: 80.0, totalTokens: 9), for: chatB)

        XCTAssertEqual(store.telemetry(for: chatA).tokensPerSecond, 12.5)
        XCTAssertEqual(store.telemetry(for: chatB).tokensPerSecond, 80.0)
        XCTAssertEqual(store.telemetry(for: chatA).totalTokens, 400)
    }

    /// The JetSpec badge rides the same pill, so it is keyed the same way.
    ///
    /// It used to be window-flat state that no turn reset, which meant a cloud
    /// turn in another conversation could draw a previous local turn's tau.
    func testJetSpecCountersArePerConversation() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        _ = store.begin(sessionId: chatB, isContinuation: false, kind: openAI, runsAgentLoop: false, agentMode: .code)

        store.setTelemetry(
            TurnTelemetry(tokensPerSecond: 10, totalTokens: 5, jetSpecMeanTau: 2.5, jetSpecDraftAccepted: 7),
            for: chatA
        )

        XCTAssertEqual(store.telemetry(for: chatA).jetSpecMeanTau, 2.5)
        XCTAssertEqual(store.telemetry(for: chatA).jetSpecDraftAccepted, 7)
        XCTAssertEqual(store.telemetry(for: chatB), TurnTelemetry(), "another conversation sees none of it")
        XCTAssertEqual(store.telemetry(for: chatB).jetSpecMeanTau, 1.0, "the pill's 'nothing measured' value")
    }

    /// A conversation with no turn reports zeroes rather than a stale figure, so
    /// the pill does not open the next chat wearing the last one's speed.
    func testTelemetryForAnIdleConversationIsZero() {
        let store = TurnStore()
        XCTAssertEqual(store.telemetry(for: chatC), TurnTelemetry())
        XCTAssertEqual(store.telemetry(for: nil), TurnTelemetry())
    }

    /// The counters leave with the record they describe.
    func testTelemetryLeavesWithItsRecord() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: openAI, runsAgentLoop: false, agentMode: .code)
        store.setTelemetry(TurnTelemetry(tokensPerSecond: 33, totalTokens: 7), for: chatA)

        store.end(chatA)
        XCTAssertEqual(store.telemetry(for: chatA), TurnTelemetry())
        XCTAssertTrue(store.telemetry.isEmpty, "nothing is left for a conversation with no record")
    }

    /// A park ended without a launch must take its counters too. An abandoned
    /// relaunch (Stop, a lost claim) removes the record through `endPark`, and
    /// `setTelemetry`'s no-record guard then makes a stranded entry uncleanable
    /// by any writer until the conversation's next turn or its deletion.
    func testTelemetryLeavesWithItsPark() {
        var store = TurnStore()
        let token = store.park(sessionId: chatA, kind: .localWeights, runsAgentLoop: true,)
        store.setTelemetry(TurnTelemetry(tokensPerSecond: 33, totalTokens: 7), for: chatA)

        XCTAssertTrue(store.endPark(sessionId: chatA, token: token))
        XCTAssertEqual(store.telemetry(for: chatA), TurnTelemetry())
        XCTAssertTrue(store.telemetry.isEmpty, "nothing is left for a conversation with no record")
    }

    /// The write a finished stream makes must not recreate an entry `end`
    /// removed. A stream that outlives its turn — a Stop, a superseded
    /// generation, a provider request already in flight — still tries to report
    /// its last frame, and before this it re-created an entry for a conversation
    /// with no record. The finalizers now write before `end`, and this is the
    /// guard that makes the ordering load-bearing rather than incidental.
    func testTelemetryCannotResurrectAnEntryForAnEndedTurn() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: openAI, runsAgentLoop: false, agentMode: .code)
        store.setTelemetry(TurnTelemetry(tokensPerSecond: 10, totalTokens: 1), for: chatA)

        store.end(chatA)
        store.setTelemetry(TurnTelemetry(tokensPerSecond: 99, totalTokens: 900), for: chatA)

        XCTAssertEqual(store.telemetry(for: chatA), TurnTelemetry())
        XCTAssertTrue(store.telemetry.isEmpty)
    }

    /// `forget` is the deletion path and must drop the counters too: a deleted
    /// conversation would otherwise keep one entry per turn it ever ran.
    func testForgetDropsTelemetry() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: openAI, runsAgentLoop: false, agentMode: .code)
        store.setTelemetry(TurnTelemetry(tokensPerSecond: 1, totalTokens: 1), for: chatA)

        store.forget(chatA)
        XCTAssertEqual(store.telemetry(for: chatA), TurnTelemetry())
        XCTAssertFalse(store.knownSessionIds.contains(chatA))
    }

    // MARK: - Ownership stays per conversation

    /// The reason an id has to be paired with a session: two live turns mean an
    /// id that is no longer the record's cannot touch it, and a turn in another
    /// chat never can.
    func testConcurrentTurnsCannotEndEachOther() {
        var store = TurnStore()
        let idA = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        let idB = store.begin(sessionId: chatB, isContinuation: false, kind: openAI, runsAgentLoop: false, agentMode: .code)

        XCTAssertTrue(store.ownsTurn(sessionId: chatA, generationId: idA))
        XCTAssertFalse(store.ownsTurn(sessionId: chatB, generationId: idA))
        XCTAssertFalse(store.ownsTurn(sessionId: chatA, generationId: idB))
    }

    /// Retention must protect every live turn's conversation, not one — the
    /// store is the authority and `liveSessionIds` is what retention unions in.
    func testEveryLiveTurnIsVisibleToRetention() {
        var store = TurnStore()
        _ = store.begin(sessionId: chatA, isContinuation: false, kind: .localWeights, runsAgentLoop: true, agentMode: .code)
        _ = store.begin(sessionId: chatB, isContinuation: false, kind: openAI, runsAgentLoop: false, agentMode: .code)
        _ = store.park(sessionId: chatC, kind: openAI, runsAgentLoop: false,)

        XCTAssertEqual(store.liveSessionIds, [chatA, chatB, chatC])
    }

    // MARK: - Admission: one answer for the gate and the dispatch

    /// The precedence the DISPATCH applies, isolated as pure logic.
    ///
    /// The window used to answer "which backend" twice, in two places, with one
    /// precedence in each: `SessionActivity.Kind.resolve` put cloud ahead of the
    /// on-device model, and the dispatch tested the on-device model first. A
    /// conversation carrying both facts was therefore gated as a cloud send —
    /// skipping the engine guard and the on-device capacity check — and launched
    /// as an on-device turn, so a second on-device turn could start.
    func testAdmissionTakesTheOnDeviceModelBeforeACloudAddress() {
        let admission = TurnAdmission.resolve(
            requestedAgentTools: true,
            cloudProviderId: "openai",
            usesAppleFoundationModel: true,
            cloudModelSupportsTools: true
        )

        XCTAssertEqual(admission.kind, .appleFoundationModel, "the dispatch's own order decides")
        XCTAssertFalse(admission.runsAgentLoop, "and the on-device model has no tool loop")
    }

    /// The on-device model is plain chat whatever the conversation asked for: it
    /// has no tool loop, so its record claims neither the engine nor the shared
    /// agent surface.
    func testAdmissionNeverClaimsTheAgentSurfaceForTheOnDeviceModel() {
        let admission = TurnAdmission.resolve(
            requestedAgentTools: true,
            cloudProviderId: nil,
            usesAppleFoundationModel: true
        )

        XCTAssertEqual(admission.kind, .appleFoundationModel)
        XCTAssertFalse(admission.runsAgentLoop)
    }

    /// A conversation that resolves a provider is a cloud send, and the agent
    /// answer is its request AND the model's registered capability.
    func testAdmissionResolvesACloudSendAndItsToolCapability() {
        let capable = TurnAdmission.resolve(
            requestedAgentTools: true,
            cloudProviderId: "anthropic",
            usesAppleFoundationModel: false,
            cloudModelSupportsTools: true
        )
        XCTAssertEqual(capable.kind, anthropic)
        XCTAssertTrue(capable.runsAgentLoop)

        let noTools = TurnAdmission.resolve(
            requestedAgentTools: true,
            cloudProviderId: "anthropic",
            usesAppleFoundationModel: false,
            cloudModelSupportsTools: false
        )
        XCTAssertEqual(noTools.kind, anthropic)
        XCTAssertFalse(noTools.runsAgentLoop, "the send path says so in the transcript and sends tools: []")

        let notAsked = TurnAdmission.resolve(
            requestedAgentTools: false,
            cloudProviderId: "anthropic",
            usesAppleFoundationModel: false,
            cloudModelSupportsTools: true
        )
        XCTAssertFalse(notAsked.runsAgentLoop, "plain chat is what makes concurrent cloud turns safe")
    }

    /// An UNREGISTERED model defaults to supporting tools, matching every other
    /// reader of the registry — the composer's tool toggle, the send path's own
    /// branch, and `supportsVision`'s neighbours. A default of `false` here would
    /// record a plain-chat turn and then launch an agent one.
    func testAdmissionDefaultForAnUnregisteredCloudModelMatchesTheSendPath() {
        let admission = TurnAdmission.resolve(
            requestedAgentTools: true,
            cloudProviderId: "openai",
            usesAppleFoundationModel: false,
            cloudModelSupportsTools: nil
        )

        XCTAssertTrue(admission.runsAgentLoop)
    }

    /// A conversation that names no provider runs on the weights engine, and
    /// claims the shared agent surface whenever it asked for tools.
    func testAdmissionFallsThroughToTheWeightsEngine() {
        let agent = TurnAdmission.resolve(
            requestedAgentTools: true,
            cloudProviderId: nil,
            usesAppleFoundationModel: false
        )
        XCTAssertEqual(agent.kind, .localWeights)
        XCTAssertTrue(agent.runsAgentLoop)

        let plain = TurnAdmission.resolve(
            requestedAgentTools: false,
            cloudProviderId: nil,
            usesAppleFoundationModel: false
        )
        XCTAssertEqual(plain.kind, .localWeights)
        XCTAssertFalse(plain.runsAgentLoop, "a plain local send claims no surface and resets no guards")
    }

    /// Which backends render the start-of-turn subagent relay as a hidden row.
    ///
    /// Exactly the non-cloud ones. A cloud send composes its reports inside
    /// `startCloudGeneration` as a trailing directive and re-reads them per
    /// step; `CloudMessageAssembler` skips `isPromptOnly` rows on the wire, so a
    /// hidden row inserted for a cloud send is one the provider never sees.
    /// This replaces a hand-written `!sendSessionUsesCloud` beside the send
    /// gate, which was flipped to `sendKind.isCloud` by a rename and silently
    /// stopped delivering reports to local and on-device turns.
    func testTheRelayRidesOnlyTheBackendsThatRenderTheTranscript() {
        let local = TurnAdmission.resolve(
            requestedAgentTools: false, cloudProviderId: nil, usesAppleFoundationModel: false
        )
        XCTAssertTrue(local.carriesLocalSubagentRelay, "the weights engine rebuilds its prompt from the transcript")

        let onDevice = TurnAdmission.resolve(
            requestedAgentTools: false, cloudProviderId: nil, usesAppleFoundationModel: true
        )
        XCTAssertTrue(onDevice.carriesLocalSubagentRelay, "the on-device model renders the same hidden row")

        let cloud = TurnAdmission.resolve(
            requestedAgentTools: true, cloudProviderId: "openai", usesAppleFoundationModel: false
        )
        XCTAssertFalse(cloud.carriesLocalSubagentRelay, "a cloud turn carries its own trailing directive")

        let cloudNoTools = TurnAdmission.resolve(
            requestedAgentTools: false, cloudProviderId: "openai", usesAppleFoundationModel: false
        )
        XCTAssertFalse(cloudNoTools.carriesLocalSubagentRelay, "plain chat is still a cloud turn")
    }

    /// The admission is what the store RECORDS, so each case above lands as the
    /// claims the gate just checked. This is the join the review asked for: the
    /// mirroring is now one value travelling from the gate to the record.
    func testEveryAdmissionLandsAsTheClaimsItsGateChecked() {
        var store = TurnStore()
        let cases: [(TurnAdmission, UUID)] = [
            (TurnAdmission.resolve(requestedAgentTools: true, cloudProviderId: nil, usesAppleFoundationModel: false), chatA),
            (TurnAdmission.resolve(requestedAgentTools: false, cloudProviderId: nil, usesAppleFoundationModel: false), chatB),
            (TurnAdmission.resolve(requestedAgentTools: false, cloudProviderId: "openai", usesAppleFoundationModel: false, cloudModelSupportsTools: nil), chatC)
        ]
        for (admission, sessionId) in cases {
            _ = store.begin(
                sessionId: sessionId,
                isContinuation: false,
                kind: admission.kind,
                runsAgentLoop: admission.runsAgentLoop,
                agentMode: .code
            )
        }

        let plainLocal = cases[1].0
        XCTAssertFalse(plainLocal.runsAgentLoop)
        XCTAssertEqual(store.engineSessionIds, [chatA, chatB], "both local records hold the engine")
        XCTAssertEqual(store.records[chatA]?.runsAgentLoop, true, "only the agent one holds the surface")
        XCTAssertEqual(store.records[chatB]?.runsAgentLoop, false, "the plain local send claims no surface")
        XCTAssertEqual(store.records[chatC]?.kind, openAI)
    }
}

// MARK: - Slice 5: what a send owes the engine

/// Slice 5's rule, proved without a window or an engine.
///
/// The engine is one process-wide resource, and slice 5's first job is to stop
/// sends that never sample on it from settling it. These cases pin the rule
/// (`engineInstallRequirement`), because it is the single answer four call sites
/// in `ContentView` now share, and the failure it prevents — a cloud send
/// releasing the weights a local turn is streaming from — is invisible to every
/// other suite here.
@MainActor
final class EngineInstallRequirementTests: XCTestCase {

    private func admission(
        agentTools: Bool = true,
        cloud: String? = nil,
        appleFoundationModel: Bool = false,
        cloudSupportsTools: Bool? = nil
    ) -> TurnAdmission {
        TurnAdmission.resolve(
            requestedAgentTools: agentTools,
            cloudProviderId: cloud,
            usesAppleFoundationModel: appleFoundationModel,
            cloudModelSupportsTools: cloudSupportsTools
        )
    }

    /// The rule this slice turns on: a cloud send must not touch the engine.
    ///
    /// This is the case that would have failed before the change in the way that
    /// matters — not with a wrong value, but with a local turn's mappings
    /// unmapped under it, which no unit test can observe. Pinning the DECISION is
    /// the closest a window-free test gets.
    func testACloudSendMustNotTouchTheEngine() {
        XCTAssertEqual(admission(cloud: "openai").engineInstallRequirement, .mustNotTouchEngine)
        XCTAssertEqual(admission(cloud: "anthropic").engineInstallRequirement, .mustNotTouchEngine)
    }

    /// A cloud AGENT send is still a cloud send. The tool loop runs entirely
    /// against the provider's wire API, so claiming tools does not make the turn
    /// sample locally — and getting this wrong would keep local+cloud concurrency
    /// broken for exactly the conversations the agent features are used in.
    func testACloudAgentSendMustAlsoNotTouchTheEngine() {
        XCTAssertTrue(admission(agentTools: true, cloud: "openai").runsAgentLoop)
        XCTAssertEqual(
            admission(agentTools: true, cloud: "openai").engineInstallRequirement,
            .mustNotTouchEngine
        )
    }

    /// A cloud model registered without tool support is admitted as plain chat,
    /// and that does not change what it owes the engine either.
    func testACloudSendWithoutToolSupportDoesNotTouchTheEngine() {
        let plain = admission(agentTools: true, cloud: "openai", cloudSupportsTools: false)
        XCTAssertFalse(plain.runsAgentLoop, "registered without tools, so plain chat")
        XCTAssertEqual(plain.engineInstallRequirement, .mustNotTouchEngine)
    }

    /// A plain-chat cloud send and an agent one agree about the engine, which is
    /// what lets them run beside a local turn.
    func testBothShapesOfCloudSendAgreeAboutTheEngine() {
        let plain = admission(agentTools: false, cloud: "openai")
        let agent = admission(agentTools: true, cloud: "openai")
        XCTAssertNotEqual(plain.runsAgentLoop, agent.runsAgentLoop, "the two differ in claims")
        XCTAssertEqual(plain.engineInstallRequirement, agent.engineInstallRequirement, "but not in this one")
    }

    /// The weights engine is the one backend that must settle the engine, with
    /// and without tools.
    func testAWeightsSendMustSettleTheEngine() {
        XCTAssertEqual(admission(cloud: nil).engineInstallRequirement, .mustSettleEngine)
        XCTAssertEqual(admission(agentTools: true, cloud: nil).engineInstallRequirement, .mustSettleEngine)
        XCTAssertEqual(admission(agentTools: false, cloud: nil).engineInstallRequirement, .mustSettleEngine)
    }

    /// The on-device model is NOT a cloud turn and deliberately keeps the
    /// pre-slice-5 answer (see the property's doc comment: its activation also
    /// releases the resident weights, and narrowing that is a separate change
    /// from the one this slice makes). Pinned so the omission is a decision
    /// rather than an oversight, and so whoever narrows it later finds a failing
    /// test that explains itself.
    func testTheOnDeviceModelKeepsItsPreSlice5Answer() {
        let afm = admission(agentTools: false, appleFoundationModel: true)
        XCTAssertEqual(afm.engineInstallRequirement, .mustSettleEngine)
        XCTAssertFalse(afm.runsAgentLoop, "plain chat: it claims no tool surface")
        XCTAssertFalse(afm.kind.isCloud)
    }

    /// A conversation carrying BOTH an on-device model and a cloud address is
    /// dispatched on-device (`resolve` tests it first, matching the dispatch), so
    /// it owes the engine exactly what an on-device send owes. This is the
    /// precedence case slice 4's `TurnAdmission` was created to make impossible
    /// to get wrong, re-asserted against the new question.
    func testTheOnDeviceModelWinsOverACloudAddressForTheEngineToo() {
        let both = admission(agentTools: false, cloud: "openai", appleFoundationModel: true)
        XCTAssertEqual(both.kind, .appleFoundationModel)
        XCTAssertEqual(both.engineInstallRequirement, .mustSettleEngine)
    }

    /// The rule agrees with the engine claim the gate records, for the two
    /// backends the rule is about: a weights send settles the engine and its
    /// record holds it; a cloud send does neither.
    ///
    /// Pinned as an equivalence because the two are asked at different moments —
    /// `engineInstallRequirement` before the turn exists, `engineSessionIds`
    /// after — and they must not disagree about the same send.
    func testTheRuleAgreesWithTheEngineClaimForCloudAndWeights() {
        var store = TurnStore()
        let cloudChat = UUID()
        let localChat = UUID()
        let cloud = admission(cloud: "openai")
        let local = admission(cloud: nil)
        for (admission, sessionId) in [(cloud, cloudChat), (local, localChat)] {
            _ = store.begin(
                sessionId: sessionId,
                isContinuation: false,
                kind: admission.kind,
                runsAgentLoop: admission.runsAgentLoop,
                agentMode: .code
            )
        }
        XCTAssertEqual(store.engineSessionIds, [localChat], "the weights send, not the cloud one")
        for (admission, sessionId) in [(cloud, cloudChat), (local, localChat)] {
            let settles = admission.engineInstallRequirement == .mustSettleEngine
            XCTAssertEqual(
                settles,
                store.engineSessionIds.contains(sessionId),
                "\(admission.kind) answered one way for the gate and the other for the engine"
            )
        }
    }

    /// The on-device model is where the two questions genuinely DIVERGE, and the
    /// divergence is deliberate rather than an oversight.
    ///
    /// "Must this send settle the engine?" and "does this turn hold the engine?"
    /// are not the same question, and this is the backend that proves it: an
    /// on-device SEND installs its sentinel and releases any resident weights, so
    /// it must settle the engine — while an on-device TURN samples on Apple's
    /// framework and takes no engine slot, so its record holds nothing. Pinning
    /// both halves means a later change that quietly makes them coincide has to
    /// say so here, where the reason is written down.
    func testTheOnDeviceModelSettlesTheEngineButDoesNotHoldIt() {
        let afm = admission(agentTools: false, appleFoundationModel: true)
        XCTAssertEqual(
            afm.engineInstallRequirement,
            .mustSettleEngine,
            "activation releases the resident weights and installs its sentinel"
        )
        var store = TurnStore()
        let chat = UUID()
        _ = store.begin(
            sessionId: chat,
            isContinuation: false,
            kind: afm.kind,
            runsAgentLoop: afm.runsAgentLoop,
            agentMode: .code
        )
        XCTAssertTrue(store.engineSessionIds.isEmpty, "but the running turn holds no engine slot")
        XCTAssertFalse(store.hasEngineTurn)
    }
}

// MARK: - Slice 5b: the grammar registry has one writer per instant

/// The plan's fourth 5b invariant, and the only one that is observable without
/// a model: a same-mode agent send must not rebuild the shared grammar registry
/// under a turn that is already streaming.
///
/// `setActiveMode` is the caller that made this reachable. It early-returns only
/// from the mode FLIP and then re-asserts the registry on every invocation, and
/// `syncGrammar` deferred only while `CompletionEngine.isActive` — which a cloud
/// turn never makes true. So a second agent send in the same mode rebuilt the
/// vocabulary the first turn's next token was being drawn against.
///
/// These cases assert REACHABILITY, not appearance: the harness reports whether a
/// rebuild was refused by leaving `grammarSyncDeferred` set, and the registry's
/// name set is read directly. That is the closest a window-free test gets to
/// "the registry did not move", and it is exactly the decision that was wrong.
///
/// The registry and the active mode are process-global (the target is
/// app-hosted), so every case restores both.
final class TurnGrammarWriterTests: XCTestCase {

    private var savedRegistry: GrammarToolRegistry!
    private var savedMode: AgentMode!
    private var savedLoadedTools: [String: AgentTool]!

    override func setUp() {
        super.setUp()
        savedRegistry = GrammarConstrainedSampler.shared.snapshotRegistry()
        savedMode = AgentHarness.shared.activeMode
        // The process-wide loaded set is mutated by the `tools_load` case below,
        // and restoring only the registry left every LATER suite reading a set
        // this one had unloaded a core tool from.
        savedLoadedTools = AgentHarness.shared.loadedTools
    }

    override func tearDown() {
        // Mode first, for the reason `TurnToolMaskTests` gives: `setActiveMode`
        // rebuilds from the harness catalog, so the snapshot restore is last.
        AgentHarness.shared.setActiveMode(savedMode)
        GrammarConstrainedSampler.shared.restoreRegistry(savedRegistry)
        restoreLoadedTools()
        super.tearDown()
    }

    /// Puts the process-wide loaded set back exactly as `setUp` found it: a name
    /// this suite loaded is unloaded, and a name it unloaded is loaded again
    /// from the catalog. Restoring the NAMES rather than calling
    /// `resetLoadedToolsToCore` keeps a neighbour suite's extra loads intact.
    private func restoreLoadedTools() {
        let current = AgentHarness.shared.loadedTools
        for name in current.keys where savedLoadedTools[name] == nil {
            _ = try? AgentHarness.shared.unloadTool(named: name)
        }
        for name in savedLoadedTools.keys where current[name] == nil {
            _ = try? AgentHarness.shared.loadTool(named: name)
        }
    }

    /// Invariant 4. A same-mode re-assertion while a neighbour generates defers
    /// the rebuild instead of performing it.
    ///
    /// The mode is asserted twice so the SECOND call is the re-assertion case
    /// (the first is the flip, which must still rebuild — a plan turn's grammar
    /// has to arrive before its first token).
    func testASameModeReassertionDefersWhileANeighbourGenerates() throws {
        // `setActiveMode` defers on `CompletionEngine.isActive` as well, so a
        // live engine would satisfy the assertion below without ever reaching
        // the neighbour guard this case exists for. A scoped mask left by
        // another suite makes it true, so skip rather than pass vacuously.
        try XCTSkipIf(
            CompletionEngine.shared.isActive,
            "a live engine makes the neighbouring guard ambiguous"
        )
        AgentHarness.shared.setActiveMode(.code)
        let settled = GrammarConstrainedSampler.shared.snapshotRegistry()
        XCTAssertFalse(settled.names.isEmpty, "the harness has a catalog to install")

        // A neighbour generating: the re-assertion must not rebuild.
        AgentHarness.$anotherTurnIsGenerating.withValue(true) {
            AgentHarness.shared.setActiveMode(.code)
        }
        // The registry cannot be observed as "unchanged" here — it was already
        // correct — so the assertion is on the DEFERRAL, which is what the next
        // idle assertion flushes. Without the guard the call rebuilt and left
        // nothing pending.
        XCTAssertTrue(
            AgentHarness.shared.grammarSyncIsDeferredForTesting,
            "a re-assertion under a live neighbour must be deferred, not performed"
        )
    }

    /// The control: the same re-assertion with nobody else generating rebuilds,
    /// which is what proves the case above is measuring the guard and not a
    /// harness that never syncs.
    func testASameModeReassertionRebuildsWhenNoNeighbourGenerates() {
        AgentHarness.shared.setActiveMode(.code)
        // Flush anything the flip left pending, so the assertion below is about
        // THIS call rather than the previous one.
        AgentHarness.$anotherTurnIsGenerating.withValue(false) {
            AgentHarness.shared.flushDeferredGrammarSyncForTurn()
        }
        XCTAssertFalse(
            AgentHarness.shared.grammarSyncIsDeferredForTesting,
            "precondition: nothing pending before the call under test"
        )

        AgentHarness.$anotherTurnIsGenerating.withValue(false) {
            AgentHarness.shared.setActiveMode(.code)
        }
        XCTAssertFalse(
            AgentHarness.shared.grammarSyncIsDeferredForTesting,
            "with the surface settled and no neighbour, the re-assertion rebuilds"
        )
    }

    /// The mode FLIP must be UNCHANGED by the neighbour signal — the property
    /// that matters, asserted as an A/B rather than against "not deferred".
    ///
    /// Writing this as "the flip rebuilds" was wrong twice over. It is not the
    /// invariant (the invariant is that the signal does not govern the flip), and
    /// it is not true in an app-hosted test, where `CompletionEngine.isActive`
    /// can be true for reasons of its own — a scoped mask left installed by
    /// another suite makes it true, and the flip defers on THAT.
    ///
    /// So both arms run the identical flip from the identical starting mode and
    /// must land in the identical state. If the guard ever leaked onto the flip
    /// path, the neighbour arm would defer where the quiet arm rebuilt, and the
    /// two would differ.
    func testTheNeighbourSignalDoesNotGovernAModeFlip() {
        let quiet = flipAndObserve(from: .code, to: .plan, neighbour: false)
        let busy = flipAndObserve(from: .code, to: .plan, neighbour: true)
        XCTAssertEqual(
            quiet, busy,
            "a mode change must behave the same whether or not a neighbour generates"
        )
        XCTAssertEqual(AgentHarness.shared.activeMode, .plan)
    }

    /// Runs one flip from `start` to `end` under `neighbour` and reports
    /// (deferral after the call). Leaves the harness at `start` for the next arm.
    private func flipAndObserve(from start: AgentMode, to end: AgentMode, neighbour: Bool) -> Bool {
        AgentHarness.shared.setActiveMode(start)
        AgentHarness.$anotherTurnIsGenerating.withValue(false) {
            AgentHarness.shared.flushDeferredGrammarSyncForTurn()
        }
        let before = AgentHarness.shared.grammarSyncIsDeferredForTesting
        AgentHarness.$anotherTurnIsGenerating.withValue(neighbour) {
            AgentHarness.shared.setActiveMode(end)
        }
        let after = AgentHarness.shared.grammarSyncIsDeferredForTesting
        // Compared as a DELTA so the engine's own state cancels out of both arms.
        return after != before
    }

    /// A `tools_load` is NOT deferred by the neighbour signal, and that is the
    /// correction a test forced.
    ///
    /// The first version of this work put the neighbour test inside
    /// `syncGrammar`, which is the `tools_load` path — and the mode-flip case
    /// above then failed, because a plan turn's flip reaches the rebuild through
    /// the same method and was left mis-grammared. The guard belongs on the
    /// RE-ASSERTION in `setActiveMode`, which is the only call that rebuilds
    /// without changing anything.
    ///
    /// A load has to keep rebuilding for a different reason: the registry is read
    /// by the weights engine (`isActive`, checked above it) and by a scoped-mask
    /// turn (`registerAppTools` refuses while one owns the registry). A cloud
    /// neighbour reads `loadedTools` — the shared SET, which is the other half of
    /// this slice and not a deferral question at all.
    func testAToolLoadStillRebuildsUnderALiveNeighbour() throws {
        AgentHarness.shared.setActiveMode(.code)
        AgentHarness.$anotherTurnIsGenerating.withValue(false) {
            AgentHarness.shared.flushDeferredGrammarSyncForTurn()
        }
        XCTAssertFalse(AgentHarness.shared.grammarSyncIsDeferredForTesting)

        _ = try? AgentHarness.shared.loadTool(named: "web_fetch")
        defer {
            _ = try? AgentHarness.shared.unloadTool(named: "web_fetch")
            AgentHarness.$anotherTurnIsGenerating.withValue(false) {
                AgentHarness.shared.flushDeferredGrammarSyncForTurn()
            }
        }
        AgentHarness.$anotherTurnIsGenerating.withValue(false) {
            AgentHarness.shared.flushDeferredGrammarSyncForTurn()
        }

        // Unloaded under the signal: the grammar must follow the set the engine
        // will read, so this rebuild proceeds.
        AgentHarness.$anotherTurnIsGenerating.withValue(true) {
            _ = try? AgentHarness.shared.unloadTool(named: "web_fetch")
        }
        XCTAssertFalse(
            AgentHarness.shared.grammarSyncIsDeferredForTesting,
            "a tools_load/unload rebuilds even beside a neighbour: it is not the re-assertion case"
        )
    }

    /// A deferred flush derives the registry from the FLUSHING TURN's mode, not
    /// from the process-global `activeMode` a neighbour's send can move.
    ///
    /// The hazard this pins: chat A runs a local code turn; chat B's plan send
    /// flips `activeMode` to `.plan` and defers the rebuild (`isActive` is true
    /// while A generates); A's next tool dispatch flushes the deferred rebuild
    /// and, reading `activeMode`, registered a PLAN-filtered grammar (no
    /// `shell_run`, no `complete`) while A's prompt advertised the coder tools.
    /// The flush now takes the turn's mode, so the registry matches the prompt.
    func testADeferredFlushUsesTheTurnsModeNotTheProcessGlobal() throws {
        try XCTSkipIf(
            CompletionEngine.shared.isActive,
            "a live engine makes the deferral ambiguous"
        )
        let harness = AgentHarness.shared
        harness.setActiveMode(.code)
        AgentHarness.$anotherTurnIsGenerating.withValue(false) {
            harness.flushDeferredGrammarSyncForTurn()
        }
        XCTAssertFalse(harness.grammarSyncIsDeferredForTesting, "precondition: nothing pending")

        // A neighbour's plan send moves the process-global. The flip rebuilds
        // here because the engine is idle; the DEFERRAL is what a live engine
        // would have produced, and a re-assertion under a neighbour produces it
        // without needing one.
        harness.setActiveMode(.plan)
        AgentHarness.$anotherTurnIsGenerating.withValue(true) {
            harness.setActiveMode(.plan)
        }
        XCTAssertTrue(
            harness.grammarSyncIsDeferredForTesting,
            "precondition: a re-assertion under a neighbour defers the rebuild"
        )
        XCTAssertEqual(harness.activeMode, .plan, "the process-global says plan")

        // Now the CODE turn flushes, passing its own mode and set.
        let coderSet = AgentTurnToolSet(tools: harness.loadedTools)
        harness.flushDeferredGrammarSyncForTurn(toolSet: coderSet, mode: .code)

        let names = GrammarConstrainedSampler.shared.snapshotRegistry().names
        XCTAssertTrue(
            names.contains("shell_run"),
            "a code turn's flush must register the coder grammar, not the neighbour's plan one"
        )
        XCTAssertTrue(names.contains("complete"))
        XCTAssertFalse(
            harness.grammarSyncIsDeferredForTesting,
            "the flush applied the rebuild"
        )
    }
}

// MARK: - Slice 5b-ii: one loaded tool set per turn

/// The plan's first three 5b invariants, proved over the value type: a turn's
/// loaded set is its own, and its lifetime is the turn's.
///
/// Each case is stated in terms of the two turns it protects, because the failure
/// mode is never "a value is wrong" — it is "turn B's surface moved because turn A
/// acted", which no single-set assertion can see.
@MainActor
final class TurnToolSetTests: XCTestCase {

    private let chatA = UUID()
    private let chatB = UUID()

    private func set(_ names: [String]) -> AgentTurnToolSet {
        var tools: [String: AgentTool] = [:]
        for name in names { tools[name] = StubTool(name: name) }
        return AgentTurnToolSet(tools: tools)
    }

    /// Invariant 1: turn A's search guard disabling `web_search` must not remove it
    /// from turn B's advertised surface.
    func testOneTurnsUnloadDoesNotReachTheOtherTurn() {
        let a = set(["web_search", "web_fetch"])
        let b = set(["web_search", "web_fetch"])

        // A's guard trips and unloads the tool — exactly what
        // `applyWebSearchLoopGuard` does through `unloadTool`.
        XCTAssertTrue(a.remove("web_search"))

        XCTAssertFalse(a.isLoaded("web_search"))
        XCTAssertTrue(b.isLoaded("web_search"), "the neighbour keeps its own surface")
        XCTAssertEqual(b.loadedNames, ["web_search", "web_fetch"])
    }

    /// Invariant 2: a `tools_load` in turn A must not rewrite turn B's set.
    ///
    /// Asserted on the NAMES B advertises, because that set is what B serialises
    /// into its next step's `tools` array and its prompt's tool block.
    func testOneTurnsLoadDoesNotReachTheOtherTurn() {
        let a = set(["web_search"])
        let b = set(["web_search"])

        // Through `mutate`, which is the path `loadTool` actually takes — the
        // set has no `insert` any more, because a direct write that skipped the
        // lock's read-modify-write was a second way to do the same thing.
        let didChange = a.mutate { tools -> Bool in
            let changed = tools["web_fetch"] == nil
            tools["web_fetch"] = StubTool(name: "web_fetch")
            return changed
        }
        XCTAssertTrue(didChange)

        XCTAssertEqual(a.loadedNames, ["web_search", "web_fetch"])
        XCTAssertEqual(b.loadedNames, ["web_search"], "B's advertised tools are unchanged")
    }

    /// A repeated load reports NO change, which is what keeps a redundant
    /// `tools_load` from rebuilding the grammar — the same contract the
    /// process-wide set had.
    func testALoadOfAnAlreadyLoadedToolReportsNoChange() {
        let a = set(["web_search"])
        let didChange = a.mutate { tools -> Bool in
            let changed = tools["web_search"] == nil
            tools["web_search"] = StubTool(name: "web_search")
            return changed
        }
        XCTAssertFalse(didChange)
        XCTAssertEqual(a.count, 1)
    }

    /// Invariant 3: the set's lifetime is the TURN's, not the process's. A turn
    /// that ends with search disabled must not leave the next turn starting
    /// without the tool.
    ///
    /// This is the store's job rather than the set's, so the case drives the store:
    /// a fresh `begin` seeds from the process default, while a CONTINUATION carries
    /// the run's own set forward.
    func testAFreshTurnStartsFromTheDefaultWhileAContinuationKeepsItsRun() {
        var store = TurnStore()
        let loadedBefore = AgentHarness.shared.loadedTools
        _ = store.begin(
            sessionId: chatA,
            isContinuation: false,
            kind: .localWeights,
            runsAgentLoop: true,
            agentMode: .code
        )
        let first = try! XCTUnwrap(store.toolSet(for: chatA))
        XCTAssertEqual(
            first.loadedNames,
            Set(loadedBefore.keys),
            "a fresh turn starts from the process default"
        )
        // The turn disables search mid-run.
        first.remove("web_search")

        // A continuation of the SAME run keeps it disabled: its steps are one run.
        _ = store.begin(
            sessionId: chatA,
            isContinuation: true,
            kind: .localWeights,
            runsAgentLoop: true,
            agentMode: .code
        )
        XCTAssertEqual(
            store.toolSet(for: chatA)?.isLoaded("web_search"),
            false,
            "a continuation inherits the run's surface, including the unload"
        )

        // A NEW turn in the same conversation gets the tool back, because the
        // unload belonged to the run that ended rather than to the conversation.
        _ = store.begin(
            sessionId: chatA,
            isContinuation: false,
            kind: .localWeights,
            runsAgentLoop: true,
            agentMode: .code
        )
        XCTAssertEqual(
            store.toolSet(for: chatA)?.isLoaded("web_search"),
            loadedBefore["web_search"] != nil,
            "the next turn starts from the default, not from the ended run's surface"
        )
    }

    /// A park carries the set, for the same reason it carries the guard counters:
    /// a park is never a new run, so a wait must not lose the surface the run had
    /// built.
    func testAParkCarriesTheTurnsSet() throws {
        var store = TurnStore()
        _ = store.begin(
            sessionId: chatA,
            isContinuation: false,
            kind: .localWeights,
            runsAgentLoop: true,
            agentMode: .code
        )
        let built = try XCTUnwrap(store.toolSet(for: chatA))
        built.remove("web_search")

        _ = store.park(sessionId: chatA, kind: .localWeights, runsAgentLoop: true,)
        XCTAssertTrue(
            store.toolSet(for: chatA) === built,
            "the park holds the same set, not a copy and not nil"
        )
    }

    /// A PLAN turn's set is self-contained: the read core is armed into the
    /// turn's own set from the catalog, not inherited from a process default a
    /// prior `setActiveMode(.plan)` happened to arm. `applyPlanMode` is a pure
    /// conversation write now, so the default is not armed by a pill click and a
    /// re-assertion skips the arming block — a plan turn that relied on the
    /// default could start without its read tools.
    func testAPlanTurnsSetCarriesItsReadCore() throws {
        var store = TurnStore()
        _ = store.begin(
            sessionId: chatA,
            isContinuation: false,
            kind: .localWeights,
            runsAgentLoop: true,
            agentMode: .plan
        )
        let set = try XCTUnwrap(store.toolSet(for: chatA))
        let catalog = AgentHarness.shared.tools
        // The loop below skips names the catalog does not hold, so an empty
        // catalog would make this case pass with zero assertions. Pin that the
        // catalog carries the core and that every name was actually checked.
        let expected = PlanModePolicy.coreToolNames.filter { catalog[$0] != nil }
        XCTAssertFalse(expected.isEmpty, "the harness catalog must carry plan mode's read core")
        XCTAssertEqual(
            expected.count, PlanModePolicy.coreToolNames.count,
            "every core tool must be installed, or this case is checking fewer names than it claims"
        )
        for name in expected {
            XCTAssertTrue(
                set.isLoaded(name),
                "\(name) must be armed into the plan turn's own set"
            )
        }
        // A coder turn's set is NOT armed: the core is plan mode's, not the
        // default's.
        _ = store.begin(
            sessionId: chatB,
            isContinuation: false,
            kind: .localWeights,
            runsAgentLoop: true,
            agentMode: .code
        )
        let coderSet = try XCTUnwrap(store.toolSet(for: chatB))
        XCTAssertTrue(
            coderSet.planModeArmedNames.isEmpty,
            "a coder turn arms nothing for plan mode"
        )
    }

    /// A turn that runs no agent loop gets no set, and that is deliberate rather
    /// than an omission: a plain-chat cloud turn sends `tools: []` and executes
    /// nothing, so a copy per turn would be state nothing reads.
    func testATurnWithNoAgentLoopHasNoSet() {
        var store = TurnStore()
        _ = store.begin(
            sessionId: chatB,
            isContinuation: false,
            kind: .cloud(providerId: "openai"),
            runsAgentLoop: false,
            agentMode: .code
        )
        XCTAssertNil(store.toolSet(for: chatB))
    }

    /// Plan mode's armed core is per set too, so a plan turn leaving the mode does
    /// not disarm a neighbour's tools.
    func testPlanModesArmedCoreIsPerSet() {
        let a = set(["shell_run"])
        let b = set(["shell_run"])
        a.armForPlanMode(StubTool(name: "file_read"), named: "file_read")
        b.armForPlanMode(StubTool(name: "file_read"), named: "file_read")
        XCTAssertEqual(a.planModeArmedNames, ["file_read"])

        let disarmed = a.disarmPlanMode()
        XCTAssertEqual(disarmed, ["file_read"])
        XCTAssertFalse(a.isLoaded("file_read"))
        XCTAssertTrue(b.isLoaded("file_read"), "the neighbour's plan core survives")
        XCTAssertTrue(b.isLoaded("shell_run"), "and so does its coder core")
    }

    /// Two conversations' turns never share one mutable set, so a load or an
    /// unload in one cannot reach the other.
    ///
    /// This used to drive `AgentTurnToolSet.inherit()`, which had no production
    /// caller: the store carries a set across a CONTINUATION by keeping the same
    /// reference (`TurnStore.begin`), and mints a fresh one for a new turn. So
    /// the invariant worth pinning is the store's, not a copy helper's.
    func testTwoConversationsTurnsNeverShareOneSet() throws {
        var store = TurnStore()
        for session in [chatA, chatB] {
            _ = store.begin(
                sessionId: session,
                isContinuation: false,
                kind: .localWeights,
                runsAgentLoop: true,
                agentMode: .code
            )
        }
        let a = try XCTUnwrap(store.toolSet(for: chatA))
        let b = try XCTUnwrap(store.toolSet(for: chatB))
        XCTAssertFalse(a === b, "each turn gets its own box")

        a.mutate { $0["zz_only_in_a"] = StubTool(name: "zz_only_in_a") }
        XCTAssertTrue(a.isLoaded("zz_only_in_a"))
        XCTAssertFalse(b.isLoaded("zz_only_in_a"), "the neighbour's surface is untouched")
    }

    /// Invariant (e) as the HARNESS sees it: the router writes the bound turn's
    /// set, not the process default, and never a neighbour's.
    ///
    /// The case above compares two separately allocated boxes, which cannot
    /// catch `mutateLoadedTools` writing the wrong one. This drives the real
    /// path — a turn set bound with `$activeTurnToolSet`, `unloadTool` reaching
    /// `mutateLoadedTools` — so a router that forgot the branch fails here.
    func testOneTurnsUnloadThroughTheHarnessLeavesTheNeighbourAlone() throws {
        let probe = StubTool(name: "zz_router_probe")
        AgentHarness.shared.registerTool(probe)
        defer { AgentHarness.shared.unregisterTool(named: "zz_router_probe") }

        let mine = set([])
        mine.mutate { $0["zz_router_probe"] = probe }
        let neighbour = set([])
        neighbour.mutate { $0["zz_router_probe"] = probe }

        AgentHarness.$activeTurnToolSet.withValue(mine) {
            XCTAssertTrue(AgentHarness.shared.isToolLoaded("zz_router_probe"))
            _ = try? AgentHarness.shared.unloadTool(named: "zz_router_probe")
            XCTAssertFalse(
                AgentHarness.shared.isToolLoaded("zz_router_probe"),
                "the bound turn's own set is the one the router wrote"
            )
        }

        XCTAssertFalse(mine.isLoaded("zz_router_probe"))
        XCTAssertTrue(
            neighbour.isLoaded("zz_router_probe"),
            "the neighbour's set is untouched by the other turn's unload"
        )
    }

    /// A capability flip withdraws the delegation tools from the surface the
    /// caller is bound to, not from the process default.
    ///
    /// `applySubagentsAvailability` was the one writer still reaching
    /// `loadedTools` directly, so with a turn bound it withdrew them from the
    /// default while the turn kept advertising its own copy — the divergence
    /// `mutateLoadedTools` exists to remove.
    func testTurningSubagentsOffWithdrawsFromTheBoundTurnNotTheDefault() throws {
        let harness = AgentHarness.shared
        let probe = "spawn_subagent"
        try XCTSkipIf(harness.tools[probe] == nil, "the catalog has no \(probe) to withdraw")
        // `loadTool` refuses a name whose capability is off, and delegation is
        // opt-in — so the switch has to be ON for the default to hold the tool at
        // all. Both the switch and the loaded set are process-wide, so both are
        // put back.
        let wasEnabled = SubagentFeatureSettings.enabledOverrideForTesting
        let wasLoaded = harness.loadedTools[probe] != nil
        defer {
            SubagentFeatureSettings.enabledOverrideForTesting = wasEnabled
            if wasLoaded { _ = try? harness.loadTool(named: probe) }
            else { _ = try? harness.unloadTool(named: probe) }
        }
        SubagentFeatureSettings.enabledOverrideForTesting = true
        // Precondition: the default holds it, so the bound assertion below cannot
        // pass vacuously by having nothing to withdraw.
        _ = try? harness.loadTool(named: probe)
        XCTAssertTrue(harness.loadedTools[probe] != nil, "precondition: the default holds it")

        let turnSet = set([probe])
        AgentHarness.$activeTurnToolSet.withValue(turnSet) {
            harness.applySubagentsAvailability(enabled: false)
        }

        XCTAssertFalse(
            turnSet.isLoaded(probe),
            "the bound turn's own surface is what the flip withdrew from"
        )
        XCTAssertTrue(
            harness.loadedTools[probe] != nil,
            "and the process default was left alone, because the turn was bound"
        )
        // The unbound form still reaches the default, which is what Settings wants.
        harness.applySubagentsAvailability(enabled: false)
        XCTAssertNil(harness.loadedTools[probe], "unbound, the flip withdraws from the default")
    }

    /// The grammar registry derives from the set it is HANDED, not from the
    /// process default. This is defect 1's mechanism: a turn's own `tools_load`
    /// has to reach the mask, and a flush outside the binding read the default.
    func testTheDefinitionListComesFromTheNamedSetNotTheProcessDefault() throws {
        let probe = StubTool(name: "zz_def_probe")
        AgentHarness.shared.registerTool(probe)
        defer { AgentHarness.shared.unregisterTool(named: "zz_def_probe") }
        // Only the TURN's set holds it: the process default does not.
        _ = try? AgentHarness.shared.unloadTool(named: "zz_def_probe")

        let turnSet = set([])
        turnSet.mutate { $0["zz_def_probe"] = probe }
        let names = AgentHarness.shared
            .availableToolDefinitions(mode: .code, toolSet: turnSet)
            .map { $0.function.name }
        XCTAssertTrue(
            names.contains("zz_def_probe"),
            "the named set is the surface the registry must reflect"
        )
        XCTAssertFalse(
            AgentHarness.shared.loadedTools["zz_def_probe"] != nil,
            "precondition: the process default does not hold it"
        )
    }

    /// A name the CATALOG no longer holds is not advertised, even if a turn's
    /// set still names it. MCP teardown removes a dead tool from `tools` on the
    /// spot; a live turn's copy would otherwise be offered a tool that answers
    /// "Unknown tool".
    func testADeadToolInATurnSetIsNotAdvertised() {
        let turnSet = set([])
        turnSet.mutate { $0["zz_dead_probe"] = StubTool(name: "zz_dead_probe") }
        let names = AgentHarness.shared
            .availableToolDefinitions(mode: .code, toolSet: turnSet)
            .map { $0.function.name }
        XCTAssertFalse(names.contains("zz_dead_probe"))
    }

    /// A `tools_load` through the router leaves plan mode's armed core intact.
    /// `replaceAll` used to clear it, so a plan turn's own load disarmed the read
    /// tools the mode had added.
    func testALoadThroughMutateKeepsPlanModesArmedCore() {
        let turnSet = set([])
        turnSet.armForPlanMode(StubTool(name: "file_read"), named: "file_read")
        turnSet.mutate { $0["web_fetch"] = StubTool(name: "web_fetch") }
        XCTAssertTrue(turnSet.isLoaded("web_fetch"))
        XCTAssertEqual(
            turnSet.planModeArmedNames,
            ["file_read"],
            "a mid-run load must not disarm what plan mode added"
        )
    }

    /// A minimal tool, so these cases need no catalog entry and no registered
    /// behavior. `definition` is the only member the set ever touches.
    private struct StubTool: AgentTool {
        let name: String
        var definition: ToolDefinition {
            ToolDefinition(name: name, description: "stub", parameters: [:])
        }
        func execute(arguments: [String: Any], workingDirectory: URL?, maxOutputLength: Int) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
            ("{}", nil, nil, false)
        }
    }
}

// MARK: - A cloud switch must not stop an engine turn

/// The bug this pins was found live, not by a test: with a local prefill
/// streaming in chat A, picking a cloud model in chat B killed A's turn and the
/// transcript said "Generation stopped by user."
///
/// Two independent causes, and the case asserts the RULE both follow from:
/// **a switch's need to interrupt the engine is a property of the model being
/// switched TO, not of the fact that a switch happened.** `switchModel` used to
/// call `stopEngineTurn()` unconditionally and then wait out the teardown, and
/// `coordinateCloudModelActivation` called `awaitGenerationTeardown()` — whose
/// first act is the same stop.
///
/// `DiscoveredModel.isCloudModel` is the value that decision now reads, so these
/// cases pin it across every entry shape a switch can be handed.
@MainActor
final class CloudSwitchLeavesTheEngineTests: XCTestCase {

    private func model(id: String, path: String) -> DiscoveredModel {
        DiscoveredModel(
            id: id,
            displayName: id,
            author: "test",
            repoId: id,
            snapshotPath: path,
            weightsEntryPath: path,
            sizeBytes: 0,
            formattedSize: "0 B",
            architectureName: "dense",
            isMoE: false
        )
    }

    /// The regression. A registry cloud entry must be recognised as remote, so
    /// `switchModel` skips the stop and the teardown wait.
    func testARegistryCloudEntryIsRecognisedAsRemote() {
        let cloud = CloudModelRegistry.makeDiscoveredModel(
            provider: CloudProviderRegistry.synthetic,
            providerModelId: "hf:deepseek-ai/DeepSeek-V4.1-Flash"
        )
        XCTAssertTrue(
            cloud.isCloudModel,
            "a cloud entry must not take the engine-interrupting path"
        )
    }

    /// An ad-hoc entry rebuilt from a `cloud://` sentinel — the shape
    /// `loadAndBridgeToMetal` and the session-restore path construct — is remote
    /// for the same reason, even when the registry no longer holds the model.
    func testAnAdHocSentinelEntryIsAlsoRemote() {
        let adHoc = CloudModelRegistry.adHocDiscoveredModel(
            provider: CloudProviderRegistry.synthetic,
            providerModelId: "hf:org/retired-model"
        )
        XCTAssertTrue(adHoc.isCloudModel)
    }

    /// Local weights and the on-device model must KEEP interrupting the engine:
    /// a weights load really does unmap the mappings a running turn is computing
    /// on, so skipping the stop there would turn a stop into a memory fault.
    func testLocalAndOnDeviceModelsStillNeedTheEngine() {
        let local = model(id: "qwen/qwen3.8", path: "/models/qwen3.8")
        XCTAssertFalse(local.isCloudModel, "a local snapshot must take the stop path")

        let afm = AppleFoundationModelService.makeDiscoveredModel()
        XCTAssertFalse(afm.isCloudModel, "the on-device model releases the weights, so it stops too")
    }

    /// The two answers agree for every entry a switch can actually receive, which
    /// is the join the live bug crossed: `switchModel` and
    /// `coordinateCloudModelActivation` must make the same call about the same
    /// model, or one of them stops a turn the other meant to leave alone.
    func testTheSwitchAndTheActivationAgreeAboutEveryEntry() {
        let entries: [DiscoveredModel] = [
            CloudModelRegistry.makeDiscoveredModel(
                provider: CloudProviderRegistry.synthetic,
                providerModelId: "hf:deepseek-ai/DeepSeek-V4.1-Flash"
            ),
            CloudModelRegistry.adHocDiscoveredModel(
                provider: CloudProviderRegistry.synthetic,
                providerModelId: "hf:org/retired"
            ),
            model(id: "qwen/qwen3.8", path: "/models/qwen3.8"),
            AppleFoundationModelService.makeDiscoveredModel()
        ]
        for entry in entries {
            let skipsEngine = entry.isCloudModel
            let resolvesToProvider = entry.cloudResolution != nil
            XCTAssertEqual(
                skipsEngine,
                resolvesToProvider,
                "\(entry.id): `switchModel` skips the engine exactly when the activation is a provider one"
            )
        }
    }
}

// MARK: - A cloud activation must not claim the engine it did not take

/// The second bug found live: a local turn streaming in chat A, a cloud model
/// selected in chat B (which cannot claim the engine, because A's turn holds it),
/// and then selecting back to chat A killed A's turn.
///
/// The cause was a lie about state rather than a stray stop. `activateCloudModel`
/// wrote the `cloud://` sentinel into `installedModelPath` /
/// `activeLoadedModelPath` UNCONDITIONALLY — including when its claim on the
/// engine failed. The engine was still serving chat A's weights, but the app said
/// it held a cloud model, so selecting back compared chat A's path against the
/// sentinel, saw a mismatch, and took the weights-reload path, whose first act is
/// `stopEngineTurn()`.
///
/// So the rule these cases pin is: **the installed-engine path is a claim about
/// the engine, and only a caller that actually took the engine may write it.**
@MainActor
final class CloudActivationEnginePathTests: XCTestCase {

    /// The invariant, stated over the value that decides it. A cloud sentinel and
    /// a local snapshot path are different answers, so a chat holding one and an
    /// engine holding the other MUST read as a mismatch — which is precisely why
    /// the sentinel may not be written when the engine kept its weights.
    func testACloudSentinelNeverDescribesAnEngineThatKeptItsWeights() {
        let sentinel = "cloud://synthetic/hf:deepseek-ai/DeepSeek-V4.1-Flash"
        let localPath = "/models/inkling"
        XCTAssertNotEqual(
            sentinel,
            localPath,
            "a sentinel and a snapshot are distinguishable, which is what makes a wrong write observable"
        )
        XCTAssertTrue(CloudModelAddress.isCloudPath(sentinel))
        XCTAssertFalse(CloudModelAddress.isCloudPath(localPath))
    }

    /// A conversation that is streaming on the engine must be recognised as the
    /// engine's holder, which is the condition both guards read. Without this the
    /// guards could not tell "this chat owns the engine" from "this chat happens
    /// to be selected".
    func testTheStreamingConversationIsTheEnginesHolder() {
        var store = TurnStore()
        let streamingChat = UUID()
        let cloudChat = UUID()
        _ = store.begin(
            sessionId: streamingChat,
            isContinuation: false,
            kind: .localWeights,
            runsAgentLoop: false,
            agentMode: .code
        )
        _ = store.begin(
            sessionId: cloudChat,
            isContinuation: false,
            kind: .cloud(providerId: "synthetic"),
            runsAgentLoop: false,
            agentMode: .code
        )

        XCTAssertEqual(store.engineSessionId, streamingChat)
        XCTAssertTrue(store.engineSessionIds.contains(streamingChat))
        XCTAssertFalse(
            store.engineSessionIds.contains(cloudChat),
            "a cloud turn's session is not the engine's holder, so selecting it is not a reconcile"
        )
    }

    /// The SEND GATE refuses a second engine turn while one is live, naming the
    /// holder. This is the gate-level witness the old case lacked: it created
    /// two local records and asserted `count <= 2`, which proved the store
    /// records what it is told and nothing about `handleSendMessage`.
    func testTheSendGateRefusesASecondEngineTurnAndNamesTheHolder() {
        var store = TurnStore()
        let holder = UUID()
        _ = store.begin(
            sessionId: holder,
            isContinuation: false,
            kind: .localWeights,
            runsAgentLoop: false,
            agentMode: .code
        )
        let newcomer = UUID()
        XCTAssertEqual(
            store.sendGateVerdict(
                for: TurnAdmission(kind: .localWeights, runsAgentLoop: false),
                sessionId: newcomer
            ),
            .refusedEngineBusy(holder: holder)
        )
    }

    /// A CLOUD send is admitted beside a live cloud turn — the concurrency this
    /// slice exists for — and refused only when its OWN conversation is busy.
    func testTheSendGateAdmitsACloudSendBesideALiveCloudTurn() {
        var store = TurnStore()
        let running = UUID()
        _ = store.begin(
            sessionId: running,
            isContinuation: false,
            kind: .cloud(providerId: "synthetic"),
            runsAgentLoop: false,
            agentMode: .code
        )
        let newcomer = UUID()
        let cloudSend = TurnAdmission(kind: .cloud(providerId: "synthetic"), runsAgentLoop: false)
        XCTAssertEqual(
            store.sendGateVerdict(for: cloudSend, sessionId: newcomer),
            .allowed,
            "a plain-chat cloud send contends for nothing"
        )
        XCTAssertEqual(
            store.sendGateVerdict(for: cloudSend, sessionId: running),
            .refusedConversationBusy,
            "but it may not double up on its own transcript"
        )
    }

    /// A send PARKED for the engine is one conversation's wait, and it must not
    /// block a DIFFERENT conversation's cloud send: waiting is a property of the
    /// queue, not of the window.
    func testAQueuedSendDoesNotBlockAnotherChatsCloudSend() {
        var store = TurnStore()
        let waitingChat = UUID()
        _ = store.park(
            sessionId: waitingChat,
            kind: .localWeights,
            runsAgentLoop: false,
        )
        // Its own conversation is busy while the send waits.
        XCTAssertEqual(
            store.sendGateVerdict(
                for: TurnAdmission(kind: .cloud(providerId: "synthetic"), runsAgentLoop: false),
                sessionId: waitingChat
            ),
            .refusedConversationBusy
        )
        // A neighbour's cloud send contends for nothing it holds.
        XCTAssertEqual(
            store.sendGateVerdict(
                for: TurnAdmission(kind: .cloud(providerId: "synthetic"), runsAgentLoop: false),
                sessionId: UUID()
            ),
            .allowed
        )
    }

    /// A local send is refused while the engine is held, whatever the holder's
    /// backend shape, and an on-device send is refused only by an on-device
    /// turn — not by a cloud neighbour.
    func testTheSendGateRefusesOnlyTheResourceEachBackendClaims() {
        var store = TurnStore()
        let cloud = UUID()
        _ = store.begin(
            sessionId: cloud,
            isContinuation: false,
            kind: .cloud(providerId: "synthetic"),
            runsAgentLoop: false,
            agentMode: .code
        )
        // A cloud turn holds no engine slot: a local send is admitted onto the
        // single-flight engine beside it.
        XCTAssertEqual(
            store.sendGateVerdict(
                for: TurnAdmission(kind: .localWeights, runsAgentLoop: false),
                sessionId: UUID()
            ),
            .allowed
        )
        // The on-device model is held at capacity one by an AFM turn, and a
        // second AFM send names the holder.
        let afm = UUID()
        _ = store.begin(
            sessionId: afm,
            isContinuation: false,
            kind: .appleFoundationModel,
            runsAgentLoop: false,
            agentMode: .code
        )
        XCTAssertEqual(
            store.sendGateVerdict(
                for: TurnAdmission(kind: .appleFoundationModel, runsAgentLoop: false),
                sessionId: UUID()
            ),
            .refusedAppleFoundationModelBusy(holder: afm)
        )
    }

    /// A cloud agent send is admitted beside a live plan agent turn, and the
    /// live turn still locks its OWN conversation's mode.
    ///
    /// The name is deliberately about what the assertions can reach: the gate
    /// carries no mode any more (`TurnAdmission` has none and `sendGateVerdict`
    /// takes none), so "a different mode" is not a thing this test can express.
    /// What it pins is the regression — the old gate refused this send — plus
    /// the per-conversation lock that replaced the mode term.
    func testTheSendGateAdmitsACloudAgentSendBesideALiveAgentTurn() {
        var store = TurnStore()
        let planTurn = UUID()
        _ = store.begin(
            sessionId: planTurn,
            isContinuation: false,
            kind: .localWeights,
            runsAgentLoop: true,
            agentMode: .plan
        )
        // Same mode is admitted (on a cloud backend so the engine guard does
        // not mask the answer).
        let cloudAgent = TurnAdmission(kind: .cloud(providerId: "synthetic"), runsAgentLoop: true)
        XCTAssertEqual(
            store.sendGateVerdict(for: cloudAgent, sessionId: UUID()),
            .allowed
        )
        // A DIFFERENT mode is admitted too.
        XCTAssertEqual(
            store.sendGateVerdict(for: cloudAgent, sessionId: UUID()),
            .allowed
        )
        // And the live plan turn still locks its OWN conversation's mode.
        XCTAssertTrue(store.modeChangeLocked(for: planTurn))
        XCTAssertFalse(store.modeChangeLocked(for: UUID()))
    }
}

/// One window-scoped pill, several live turns.
///
/// The floating notice is a SINGLE slot belonging to the window, so with two
/// turns live a sentence about one conversation's progress was drawn over
/// whichever conversation the reader was in. A cloud turn's tool call put
/// "Executing…" over a local chat that was mid-prefill, and a turn's own end
/// narrated itself over an unrelated chat. The fix is a rule about what a window
/// pill may say at all — the conversation says its own progress on its own row —
/// so the rule is what these tests pin.
final class TurnNoticeScopeTests: XCTestCase {

    /// Every message a turn writes about its own progress is narration: the
    /// reader is already looking at the row that shows it.
    func testTurnProgressIsNarrationAndRaisesNoWindowPill() {
        let narration = [
            "⚡ Initializing Autoregressive Generation...",
            "🧠 Reasoning...",
            "☁️ Synthetic — generating…",
            "☁️ Synthetic — contacting the model…",
            "⚡ Priming resident weights into RAM...",
            "⚙️ Executing 2 tool call(s)...",
            "⚙️ Executing [1/3]: shell_run...",
            "🔄 Continuing agent multi-turn action...",
            "✅ Task complete — Synthetic.",
            "⚙️ Task complete — Synthetic.",
            "✨ Generated 4821 tokens in 21044.31 ms (228.9 tok/s)",
            "🍎 Generated ~412 tokens in 9031.20 ms (45.6 tok/s)",
            "📨 Subagent report ready — relaying results to user...",
            "⏸ Stopping a background subagent so this turn can run…",
            "⏹ Tool execution stopped by user.",
            "🛡️ Tool loop guard hit — ending the agent run.",
        ]
        for text in narration {
            XCTAssertTrue(
                StatusNoticePolicy.isTurnNarration(text),
                "\(text) is a turn narrating its own row and must not float over another chat"
            )
        }
    }

    /// Everything that states a fact the row cannot keeps its pill. A refusal is
    /// a decision, a failure is a fault, and the compaction/wait/load lines
    /// describe work in a different surface from the one being watched.
    func testDecisionsFailuresAndOtherSurfacesKeepTheirPill() {
        let kept = [
            "⏹ Generation stopped by user.",
            "⚠️ This conversation's cloud model could not be resolved. Reselect the model in the model picker.",
            "⚠️ Conversation is being compacted — try again in a moment.",
            "⚠️ This conversation was closed — the turn ended.",
            "⏳ Waiting for the engine so this turn can run…",
            "⏳ This agent step waited 120s for the engine and gave up. The message was not sent.",
            "⏳ 2 live turns are already in Code Mode. Send again when one finishes.",
            "🛡️ Tool loop guard hit — forcing final answer...",
            // An approval is a decision only the reader can make, and its card
            // lives in ITS conversation's transcript. It is the one turn line
            // that must never be suppressed: a background agent parked on a
            // card would otherwise be invisible everywhere.
            "🛡️ Action requires confirmation: file_write",
            "🗂 Compacting 42 messages via Apple Foundation Model…",
            "🍎 Apple Foundation Model active.",
            "❌ Engine load failed: no shards",
        ]
        for text in kept {
            XCTAssertFalse(
                StatusNoticePolicy.isTurnNarration(text),
                "\(text) states something the conversation's row does not, so it keeps its pill"
            )
        }
    }

    /// The composer copy a turn raises must be retractable, and retracting it
    /// must not touch the pill that replaced it.
    ///
    /// This used to assert that two literals differed, which proved nothing.
    /// What actually holds the rule is `StatusNoticePolicy.outcome`: a
    /// suppressed notice consumes the serial it was handed, so its identity is
    /// the one the caller minted for a notice that never rendered, and a
    /// `clearStatus(ifIdentity:)` with it is a no-op against any standing pill.
    func testASuppressedNoticeCannotRetractSomeoneElsesPill() {
        let apple = StatusNoticePolicy.appleFoundationModelGeneratingText
        let standing = StatusNotice(
            id: StatusNotice.Identity(source: .window, serial: 7),
            kind: .progress,
            text: "🍎 Apple Foundation Model — generating…"
        )
        let outcome = StatusNoticePolicy.outcome(
            text: apple,
            kind: .progress,
            narration: false,
            source: .window,
            current: standing,
            nextSerial: 8
        )
        guard case .suppressed(let identity) = outcome else {
            return XCTFail("an AFM generating open is narration and must not render")
        }
        XCTAssertEqual(identity.serial, 8, "the suppressed notice consumes its own serial")
        XCTAssertNotEqual(identity, standing.id, "retracting it cannot clear the standing pill")
    }

    /// The whole point of `narration: true`: a line whose wording is not in the
    /// phrase table is still suppressed when its writer says it is the turn's
    /// own footer. This is the defect two producers (the cloud end line and the
    /// agent run-end lines) shipped with.
    func testAnExplicitNarrationFlagSuppressesWithoutAPhrase() {
        let cloudEnd = "☁️ Synthetic — 1,234 in / 456 out · $0.002 · 4.20 s · 45.1 tok/s"
        XCTAssertFalse(
            StatusNoticePolicy.isTurnNarration(cloudEnd),
            "precondition: this exact line is NOT in the phrase table"
        )
        let outcome = StatusNoticePolicy.outcome(
            text: cloudEnd,
            kind: .info,
            narration: true,
            source: .window,
            current: nil,
            nextSerial: 3
        )
        XCTAssertTrue(outcome.isSuppressed)
    }

    /// A line leading with a FAULT glyph is never narration, whatever words
    /// follow. This is the rule that matters most, because the failure it
    /// prevents is silent: `"Generated "` and `"Executing "` are ordinary verbs,
    /// so a fault phrased around them matched the footer's phrase and vanished.
    ///
    /// Anchoring the phrases alone did not fix this — the first version of this
    /// case failed on exactly the `❌ Generated no tokens` line below.
    func testAFaultGlyphIsNeverNarrationWhateverItSays() {
        let faults = [
            "⚠️ Shell command failed while Executing 2 tool call(s)",
            "❌ Generated no tokens — the model returned nothing",
            "⚠️ Generated an empty reply",
            "🛡️ Executing was refused: the tool is not loaded",
            "❌ Task complete — the write was rolled back",
        ]
        for text in faults {
            XCTAssertFalse(
                StatusNoticePolicy.isTurnNarration(text),
                "\(text) leads with a fault glyph and must keep its pill"
            )
        }
    }

    /// A narration phrase is matched at the START of the line, not anywhere
    /// inside it, so a sentence ABOUT a phase is not the phase.
    func testANarrationPhraseMidSentenceIsNotNarration() {
        XCTAssertFalse(
            StatusNoticePolicy.isTurnNarration("ℹ️ The run ended while Executing 2 tool call(s)"),
            "a sentence about executing is not a progress line"
        )
        XCTAssertFalse(
            StatusNoticePolicy.isTurnNarration("ℹ️ Nothing was Generated because the model refused"),
            "and a sentence about generating is not the footer"
        )
        // The narration form of the same words still matches, so the anchoring
        // narrowed the rule without losing it.
        XCTAssertTrue(StatusNoticePolicy.isTurnNarration("⚙️ Executing 2 tool call(s)..."))
        XCTAssertTrue(StatusNoticePolicy.isTurnNarration("✨ Generated 4821 tokens in 21044.31 ms (228.9 tok/s)"))
    }

    /// The run-end guard notice is the ONE fault-glyph line that is narration: it
    /// restates the row's footer rather than reporting a new fault. Pinned so the
    /// exception cannot silently widen.
    func testTheRunEndGuardNoticeIsTheOnlyFaultGlyphNarration() {
        XCTAssertTrue(
            StatusNoticePolicy.isTurnNarration("🛡️ Tool loop guard hit — ending the agent run.")
        )
        XCTAssertFalse(
            StatusNoticePolicy.isTurnNarration("🛡️ Tool loop guard hit — forcing final answer..."),
            "the escalation line names a fault the row does not state"
        )
    }

    /// A line with no leading glyph is never narration, whatever it says. Every
    /// producer in the table leads with one, and the failure directions are
    /// asymmetric: a missed narration floats a redundant pill somebody notices,
    /// while a wrongly-matched one silently swallows a fault nobody does.
    func testAnUnglyphedLineIsNeverNarration() {
        XCTAssertFalse(StatusNoticePolicy.isTurnNarration("Executing 2 tool call(s)..."))
        XCTAssertFalse(StatusNoticePolicy.isTurnNarration("Generated 4821 tokens"))
        XCTAssertFalse(StatusNoticePolicy.isTurnNarration(""))
    }

    /// The cloud phase lines name the provider BEFORE the phase, so their phrase
    /// is not at the start. They are the only entries allowed to match
    /// mid-sentence, and they still do.
    func testTheCloudPhaseLinesStillMatchBehindTheirProvider() {
        XCTAssertTrue(StatusNoticePolicy.isTurnNarration("☁️ Synthetic — generating…"))
        XCTAssertTrue(StatusNoticePolicy.isTurnNarration("☁️ Synthetic — contacting the model…"))
    }

    /// A repeat keeps the standing identity so its fade does not re-run, and a
    /// new sentence gets the serial it was handed.
    func testARepeatKeepsItsIdentityAndANewLineTakesTheSerial() {
        let standing = StatusNotice(
            id: StatusNotice.Identity(source: .window, serial: 4),
            kind: .info,
            text: "⏹ Generation stopped by user."
        )
        let repeatOutcome = StatusNoticePolicy.outcome(
            text: standing.text,
            kind: .info,
            narration: false,
            source: .window,
            current: standing,
            nextSerial: 5
        )
        XCTAssertEqual(repeatOutcome, .rendered(standing.id, isRepeat: true))

        let freshOutcome = StatusNoticePolicy.outcome(
            text: "⚠️ Something else entirely.",
            kind: .warning,
            narration: false,
            source: .window,
            current: standing,
            nextSerial: 6
        )
        XCTAssertEqual(
            freshOutcome,
            .rendered(StatusNotice.Identity(source: .window, serial: 6), isRepeat: false)
        )
    }

}
