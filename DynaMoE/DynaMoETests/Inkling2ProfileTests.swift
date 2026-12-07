//
//  Inkling2ProfileTests.swift
//  DynaMoETests
//
//  Phase 6, slice 2: the instrument that says where a visit's time goes.
//
//  Slice 1 measured a decode position on the published checkpoint at 0.296 s
//  and the output head at 0.9% of it, which left one sentence: the position IS
//  its 48 visits at about 6.2 ms each. Nothing split those 6.2 ms. One visit is
//  thirteen command buffers, each committed and then waited on, so the four
//  questions a reader actually has are: how much host time built them, how long
//  the queue sat before starting them, how much arithmetic they were, and what
//  is left over (read-backs, host projections, the KV staging copy).
//
//  Three things are pinned here:
//
//    * the arithmetic of a stage record, including the subtraction that must
//      not go negative when the bills are larger than the wall;
//    * a committed buffer's own window, on a real GPU dispatch, because
//      `gpuStartTime`/`gpuEndTime` are the only honest device figure and a
//      conversion bug there would silently make every device total a floor;
//    * on the published checkpoint, that the instrument is INERT until it is
//      turned on, then bills exactly one record per visit and covers the whole
//      visit wall -- and that its two big structural claims hold: one expert
//      buffer per routed expert, and no stage whose device window is missing.
//
//  The whole-position measurement is opt-in: `touch
//  /tmp/dynamoe_inkling2_profile`, and run it from an `-O` build (a Debug build
//  of this port is ~60x slower and would measure the compiler).
//

import Metal
import XCTest
@testable import DynaMoE

// MARK: - The arithmetic

final class Inkling2StageTimingTests: XCTestCase {

    private func timing(
        wall: UInt64, encode: UInt64, drain: UInt64, queue: UInt64 = 0,
        device: UInt64 = 0, commits: Int = 0
    ) -> Inkling2StageTiming {
        var record = Inkling2StageTiming()
        record.wallNanoseconds = wall
        record.encodeNanoseconds = encode
        record.drainNanoseconds = drain
        record.queueWaitNanoseconds = queue
        record.deviceNanoseconds = device
        record.commits = commits
        return record
    }

    /// The host residue is what neither encode nor drain billed.
    func testTheHostResidueIsWhatEncodeAndDrainDidNotBill() {
        let record = timing(wall: 1_000, encode: 300, drain: 500, commits: 1)
        XCTAssertEqual(record.hostNanoseconds, 200)
    }

    /// A record whose bills overrun its wall answers zero rather than wrapping:
    /// a subtraction that went negative on a `UInt64` would read as a
    /// near-`UInt64.max` host bucket and swamp every table it appeared in.
    func testAResidueIsZeroRatherThanWrappingWhenTheBillsOverrun() {
        let record = timing(wall: 100, encode: 300, drain: 500)
        XCTAssertEqual(record.hostNanoseconds, 0)
        let exact = timing(wall: 800, encode: 300, drain: 500)
        XCTAssertEqual(exact.hostNanoseconds, 0)
    }

    /// One buffer bills encode, queue wait, device and drain once, and an empty
    /// window counts rather than being dropped.
    func testAddingABufferBillsEachBucketOnce() {
        var record = Inkling2StageTiming()
        let clock = Inkling2BufferClock(
            encodeNanoseconds: 10, queueWaitNanoseconds: 20, deviceNanoseconds: 30, windowed: true
        )
        record.add(clock, drainNanoseconds: 50)
        record.add(clock, drainNanoseconds: 50)
        XCTAssertEqual(record.encodeNanoseconds, 20)
        XCTAssertEqual(record.queueWaitNanoseconds, 40)
        XCTAssertEqual(record.deviceNanoseconds, 60)
        XCTAssertEqual(record.drainNanoseconds, 100)
        XCTAssertEqual(record.commits, 2)
        XCTAssertEqual(record.emptyWindows, 0)

        let unwindowed = Inkling2BufferClock(
            encodeNanoseconds: 1, queueWaitNanoseconds: 0, deviceNanoseconds: 0, windowed: false
        )
        record.add(unwindowed, drainNanoseconds: 1)
        XCTAssertEqual(record.emptyWindows, 1)
        XCTAssertEqual(record.commits, 3)
    }

    /// A recorder accumulates across visits and forgets them on `reset`, which
    /// is what keeps a second turn from reporting the first one's visits.
    func testTheRecorderAccumulatesVisitsAndForgetsThemOnReset() {
        let profile = Inkling2VisitProfile()
        for visit in 0..<3 {
            var buffers = Inkling2StageTiming()
            buffers.add(
                Inkling2BufferClock(
                    encodeNanoseconds: 10, queueWaitNanoseconds: 20,
                    deviceNanoseconds: 30, windowed: true
                ),
                drainNanoseconds: 50
            )
            profile.record(stage: .expertMixture, wallNanoseconds: UInt64(100 + visit), buffers: buffers)
            profile.closeVisit(wallNanoseconds: 200, attentionQueries: 4)
            profile.recordExperts(count: 8, bytes: 1_024)
        }
        XCTAssertEqual(profile.visits, 3)
        XCTAssertEqual(profile.wallNanoseconds, 600)
        XCTAssertEqual(profile.attentionQueries, 12)
        XCTAssertEqual(profile.experts, 24)
        XCTAssertEqual(profile.expertBytes, 3_072)
        // 100 + 101 + 102, which is the wall each visit actually billed.
        XCTAssertEqual(profile.billedWallNanoseconds, 303)
        let mixture = profile.timing(.expertMixture)
        XCTAssertEqual(mixture.commits, 3)
        XCTAssertEqual(mixture.deviceNanoseconds, 90)
        XCTAssertEqual(mixture.drainNanoseconds, 150)
        XCTAssertEqual(mixture.encodeNanoseconds, 30)
        // 303 of wall, 30 encode and 150 drain billed, so the rest is host.
        XCTAssertEqual(mixture.hostNanoseconds, 303 - 30 - 150)

        profile.reset()
        XCTAssertEqual(profile.visits, 0)
        XCTAssertEqual(profile.wallNanoseconds, 0)
        XCTAssertTrue(profile.stages.isEmpty)
        XCTAssertEqual(profile.billedWallNanoseconds, 0)
        XCTAssertEqual(profile.experts, 0)
        XCTAssertEqual(profile.timing(.expertMixture).commits, 0)
    }

    /// The summary names the stages it measured, omits the ones it did not, and
    /// reports per visit rather than a total: a total is what a reader divides
    /// wrongly.
    func testTheSummaryReportsPerVisitAndOmitsUnmeasuredStages() {
        let profile = Inkling2VisitProfile()
        var buffers = Inkling2StageTiming()
        buffers.add(
            Inkling2BufferClock(
                encodeNanoseconds: 1_000_000, queueWaitNanoseconds: 0,
                deviceNanoseconds: 2_000_000, windowed: true
            ),
            drainNanoseconds: 3_000_000
        )
        profile.record(
            stage: .expertMixture, wallNanoseconds: 10_000_000, buffers: buffers
        )
        profile.closeVisit(wallNanoseconds: 20_000_000, attentionQueries: 4)
        profile.closeVisit(wallNanoseconds: 20_000_000, attentionQueries: 4)
        profile.recordExperts(count: 16, bytes: 3 * 1_048_576)

        let line = profile.describe(label: "unit")
        XCTAssertTrue(line.contains("2 visits"), line)
        XCTAssertTrue(line.contains("at 20.00 ms"), line)
        XCTAssertTrue(line.contains("expertMixture 5.00"), line)
        XCTAssertTrue(line.contains("16 experts"), line)
        XCTAssertTrue(line.contains("3.0 MB"), line)
        // Committed once, so the per-visit table cannot report it as two.
        XCTAssertTrue(line.contains("1 commit(s)"), line)
        // Never measured, so it must not appear with a zero as if it were free.
        XCTAssertFalse(line.contains("hostPrep"), line)
        XCTAssertTrue(line.contains("device 1.00"), line)
    }

    /// The arena's counters reach the same line as the stage table, and "no
    /// arena" is distinct from "an arena with no hits": a reader must not see a
    /// 0% hit rate where no residency policy exists at all.
    func testTheArenaCountersReachTheProfileLine() {
        let profile = Inkling2VisitProfile()
        profile.closeVisit(wallNanoseconds: 1_000_000, attentionQueries: 1)
        let without = profile.describe(label: "unit")
        XCTAssertNil(profile.arena)
        XCTAssertFalse(without.contains("arena"), without)

        var counters = Inkling2ArenaCounters()
        counters.hits = 7
        counters.misses = 3
        counters.evictions = 1
        counters.bytesRead = 4 * 1_048_576
        counters.preadNanoseconds = 2_000_000
        profile.recordArena(counters)
        let with = profile.describe(label: "unit")
        XCTAssertTrue(with.contains("7 hit(s)"), with)
        XCTAssertTrue(with.contains("3 miss(es)"), with)
        XCTAssertTrue(with.contains("1 eviction(s)"), with)
        XCTAssertTrue(with.contains("4.0 MB read"), with)
        XCTAssertTrue(with.contains("70.0% hit"), with)

        // Cumulative on the arena's side: the latest snapshot wins, it does not sum.
        profile.recordArena(counters)
        XCTAssertEqual(profile.arena?.hits, 7)

        // An expert the slot layout cannot hold never entered the arena, so it
        // must be named rather than counted as a miss.
        counters.incompatible = 2
        profile.recordArena(counters)
        let refused = profile.describe(label: "unit")
        XCTAssertTrue(refused.contains("2 refused"), refused)
    }

    /// The four-way line reports each stage's wall as the three things that
    /// actually spend it, and the three recompose the wall exactly.
    ///
    /// It exists because a stage wall alone cannot be acted on: `expertMixture
    /// 10.59` is a pread, an encode and a wait at once, and only one of those
    /// moves with the expert arena. The buckets are pinned here so a reader of
    /// the line can subtract rather than hope.
    func testTheTimingLineCutsEveryStageFourWays() {
        let profile = Inkling2VisitProfile()
        var mixture = Inkling2StageTiming()
        mixture.add(
            Inkling2BufferClock(
                encodeNanoseconds: 1_000_000, queueWaitNanoseconds: 2_000_000,
                deviceNanoseconds: 3_000_000, windowed: true
            ),
            drainNanoseconds: 5_000_000
        )
        // A wall larger than the bills: the remainder is the host residue, and
        // on the mixture that residue is where a slot fill's pread lands.
        profile.record(stage: .expertMixture, wallNanoseconds: 10_000_000, buffers: mixture)
        var front = Inkling2StageTiming()
        front.add(
            Inkling2BufferClock(
                encodeNanoseconds: 500_000, queueWaitNanoseconds: 0,
                deviceNanoseconds: 500_000, windowed: true
            ),
            drainNanoseconds: 500_000
        )
        profile.record(stage: .mlpFront, wallNanoseconds: 1_000_000, buffers: front)
        profile.closeVisit(wallNanoseconds: 11_000_000, attentionQueries: 1)

        let line = profile.describeTiming(label: "unit")
        XCTAssertTrue(
            line.contains(
                "expertMixture 10.00 = encode 1.00 + drain 5.00 "
                    + "(device 3.00, queue 2.00) + host 4.00"
            ),
            line
        )
        XCTAssertTrue(
            line.contains(
                "mlpFront 1.00 = encode 0.50 + drain 0.50 (device 0.50, queue 0.00) + host 0.00"
            ),
            line
        )
        // Unmeasured stages stay out for the same reason they do in `describe`:
        // a zero reads as "free" rather than "not measured".
        XCTAssertFalse(line.contains("hostPrep"), line)

        // The recomposition is the line's contract, not a coincidence of the
        // figures above: for every stage the three buckets are its wall.
        for stage in Inkling2VisitStage.allCases {
            guard let time = profile.stages[stage] else { continue }
            XCTAssertEqual(
                time.encodeNanoseconds + time.drainNanoseconds + time.hostNanoseconds,
                time.wallNanoseconds,
                "\(stage.rawValue) must recompose its wall"
            )
        }
    }

    /// The stage list is the visit's own structure, and the three stages that
    /// commit nothing are marked as such: a caller summing `commits` over every
    /// stage must get four per visit, not seven.
    func testTheStageTableSaysWhichStagesCommit() {
        let committing = Inkling2VisitStage.allCases.filter(\.commits)
        XCTAssertEqual(
            Set(committing),
            [.attentionFront, .attentionTail,
             .mlpFront, .expertMixture, .positionSchedule]
        )
        // Nine until slice 5 folded the post-attention convolution into the
        // attention tail and slice 6 folded the post-MLP one into the mixture:
        // a stage that can never be recorded is a lie in the table, so each was
        // removed rather than left behind. Slice 49 ADDED one -- a whole
        // position's schedule on one buffer -- and it commits, so it belongs to
        // this set.
        XCTAssertEqual(Inkling2VisitStage.allCases.count, 8)
    }
}

// MARK: - A real buffer's window

/// `Inkling2BufferClock` against a dispatch the GPU actually ran. Model-free:
/// it uses the same trivial kernel the executor dispatches, on a 64-value
/// buffer, so it costs one command buffer and no weights.
final class Inkling2BufferWindowTests: XCTestCase {

    private func environment() throws -> (MTLDevice, MTLLibrary, MTLCommandQueue) {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal GPU device")
        }
        guard let library = device.makeDefaultLibrary() else {
            throw XCTSkip("no default library")
        }
        guard let queue = device.makeCommandQueue() else {
            throw XCTSkip("no compute queue")
        }
        return (device, library, queue)
    }

    func testACommittedDispatchesWindowIsInsideItsOwnDrain() throws {
        let (device, library, queue) = try environment()
        let function = try XCTUnwrap(library.makeFunction(name: "inkling_sigmoid_inplace_f32"))
        let pipeline = try device.makeComputePipelineState(function: function)
        let vector = try XCTUnwrap(device.makeBuffer(length: 64 * 4, options: .storageModeShared))
        var count: UInt32 = 64
        let countBuffer = try XCTUnwrap(
            device.makeBuffer(bytes: &count, length: 4, options: .storageModeShared)
        )
        let buffer = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(buffer.makeComputeCommandEncoder())
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(vector, offset: 0, index: 0)
        encoder.setBuffer(countBuffer, offset: 0, index: 1)
        encoder.dispatchThreads(
            MTLSize(width: 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
        encoder.endEncoding()

        let encodeStart = DispatchTime.now().uptimeNanoseconds
        let commit = DispatchTime.now().uptimeNanoseconds
        buffer.commit()
        buffer.waitUntilCompleted()
        let waitEnded = DispatchTime.now().uptimeNanoseconds
        XCTAssertNil(buffer.error)

        let clock = Inkling2BufferClock(
            encodeStart: encodeStart, commit: commit, buffer: buffer
        )
        print(
            "🔎 [inkling2 profile] one dispatch: encode \(clock.encodeNanoseconds) ns, "
                + "queue \(clock.queueWaitNanoseconds) ns, device \(clock.deviceNanoseconds) ns"
        )
        XCTAssertTrue(clock.windowed, "a dispatch the GPU ran must report a window")
        XCTAssertGreaterThan(clock.deviceNanoseconds, 0)
        // The invariant the per-stage table is summed on: the GPU's own buckets
        // -- the queue before the work began and the window -- lie inside the
        // host's post-commit interval rather than beside it.
        let afterCommit = waitEnded - commit
        XCTAssertLessThanOrEqual(clock.queueWaitNanoseconds + clock.deviceNanoseconds, afterCommit)
    }

    /// A buffer that never ran has no window, and the clock says so instead of
    /// reporting a zero that a caller would read as "instantaneous".
    func testABufferThatNeverRanReportsNoWindow() throws {
        let (_, _, queue) = try environment()
        let buffer = try XCTUnwrap(queue.makeCommandBuffer())
        let now = DispatchTime.now().uptimeNanoseconds
        let clock = Inkling2BufferClock(encodeStart: now, commit: now, buffer: buffer)
        XCTAssertFalse(clock.windowed)
        XCTAssertEqual(clock.deviceNanoseconds, 0)
        XCTAssertEqual(clock.queueWaitNanoseconds, 0)
        XCTAssertEqual(clock.encodeNanoseconds, 0)
    }
}

// MARK: - The published checkpoint

final class Inkling2VisitProfileTests: XCTestCase {

    private var engine: DynaMoeEngine?
    private var retained: [AnyObject] = []

    private func snapshot() throws -> URL {
        let path = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: path.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(path.path)")
        }
        return path
    }

    private struct Harness {
        let config: Inkling2Config
        let forward: Inkling2CPUForward
        let metal: Inkling2MetalForward
        let workspace: Inkling2DeviceWorkspace
        /// The segmented summary the buffers were made from: the arena install
        /// maps a bank's shard index back to the FILE its `pread` opens.
        let summary: ModelSummary
    }

    /// The engine's own arrangement: the executor's `host` IS the forward the
    /// turn runs on, because `runVisit` reads and appends that graph's states.
    /// A harness built with two forwards would run a valid position against the
    /// wrong sequence, and only a timing number would come out.
    private func harness(stagedPositions: Int = 8) throws -> Harness {
        let directory = try snapshot()
        let engine = try DynaMoeEngine(filePath: directory.path)
        self.engine = engine
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: directory.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        guard let queue = device.makeCommandQueue(), let library = device.makeDefaultLibrary() else {
            throw XCTSkip("no Metal queue or default library")
        }
        var buffers: [UInt32: MTLBuffer] = [:]
        buffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: buffers
        )
        let forward = try Inkling2CPUForward(
            config: config, weights: source,
            options: Inkling2ForwardOptions(maxPositions: stagedPositions)
        )
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: buffers,
            // A segmented shard's offsets are segment-relative while the arena
            // reads the FILE: without these origins its slots would hold the
            // wrong bytes and no error would be raised.
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let metal = try Inkling2MetalForward(
            device: device, library: library, queue: queue, weights: deviceWeights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: stagedPositions
        )
        forward.visitRunner = { layer, pass, hidden, blockStates, messages, position in
            try metal.runVisit(
                layer: layer, pass: pass, hidden: hidden, blockStates: &blockStates,
                messages: messages, position: position, workspace: workspace
            )
        }
        forward.headRunner = { hidden in
            try metal.headLogits(hidden: hidden, workspace: workspace)
        }
        return Harness(
            config: config, forward: forward, metal: metal, workspace: workspace, summary: summary
        )
    }

    /// The instrument is inert until it is turned on, then bills exactly one
    /// record set per visit, and those records cover the visit's wall.
    func testTheInstrumentIsInertUntilItIsTurnedOnAndThenBillsEveryVisit() throws {
        let harness = try harness()
        let profile = harness.metal.visitProfile
        XCTAssertFalse(harness.metal.recordsVisitTiming)
        XCTAssertEqual(profile.visits, 0)
        // Slice 53's two measurement seams are inert in the same way: a walk
        // that never arms them must not skip a piece or fan a KV head out.
        XCTAssertNil(harness.metal.ablatesAttentionTailPiece)
        XCTAssertFalse(harness.metal.groupsAttentionHeads)
        XCTAssertEqual(Inkling2AttentionTailPiece.allCases.count, 6)
        XCTAssertTrue(Inkling2AttentionTailPiece.allCases.contains(.mlpFront))

        // Arm one: off. A position runs and the table stays empty.
        _ = try harness.forward.forwardToken(token: 0, position: 0)
        XCTAssertEqual(profile.visits, 0)
        XCTAssertTrue(profile.stages.isEmpty)
        XCTAssertEqual(profile.wallNanoseconds, 0)

        // Arm two: on. The same shape of position, one further along, and every
        // visit the schedule ran is billed.
        //
        // The visits are counted at the RUNNER, not through `onVisitComplete`:
        // the host `runVisit` is the one that fires that hook, and an installed
        // runner replaces it -- which is exactly the substitution under test.
        var visits = 0
        var queriesFromRunner = 0
        let metal = harness.metal
        let workspace = harness.workspace
        harness.forward.visitRunner = { layer, pass, hidden, blockStates, messages, position in
            let result = try metal.runVisit(
                layer: layer, pass: pass, hidden: hidden, blockStates: &blockStates,
                messages: messages, position: position, workspace: workspace
            )
            visits += 1
            queriesFromRunner += result.attentionQueries
            return result
        }
        harness.metal.recordsVisitTiming = true
        profile.reset()
        _ = try harness.forward.forwardToken(token: 0, position: 1)
        print("🔎 [inkling2 profile] \(profile.describe(label: "position 1"))")

        XCTAssertGreaterThan(visits, 40, "the 48-visit schedule")
        XCTAssertEqual(profile.visits, visits)
        XCTAssertEqual(profile.attentionQueries, queriesFromRunner)
        XCTAssertGreaterThan(profile.attentionQueries, 0)

        // Every stage that runs is billed, and each one that commits did --
        // except the attention FRONT on a visit whose halves rode one buffer
        // (slice 45): there the tail bills the single commit, and the front's
        // stage is its own encode. The counter is what tells that apart from a
        // stage that stopped billing itself, which is what this loop is for.
        XCTAssertTrue(
            profile.foldedAttentionHalves == 0 || profile.foldedAttentionHalves == profile.visits,
            "the fold is a per-visit decision, so a half-folded run is a bug: "
                + "\(profile.foldedAttentionHalves) of \(profile.visits) visit(s)"
        )
        // The MLP front is the same kind of decision (slice 46), and its two
        // stages bill NOTHING once it is folded -- their work is inside the
        // tail's wall and window.
        XCTAssertTrue(
            profile.foldedMLPFronts == 0 || profile.foldedMLPFronts == profile.visits,
            "the MLP front fold is a per-visit decision, so a half-folded run is a bug: "
                + "\(profile.foldedMLPFronts) of \(profile.visits) visit(s)"
        )
        let foldsMLPFront = profile.foldedMLPFronts == profile.visits
        // The attention gates (slice 47) are per-VISIT, not per-run: only the
        // core passes after the first build the three messages, so the counter
        // must land strictly between zero and the visit count -- exactly the
        // visits whose `messages` were non-nil. A run that folded none of them
        // is the seam being off; one that folded all is a schedule change.
        XCTAssertGreaterThan(
            profile.foldedMessageGates, 0,
            "the gates must fold on the visits that build messages"
        )
        XCTAssertLessThan(profile.foldedMessageGates, profile.visits)
        // The schedule itself: every core layer, on every pass but the first.
        XCTAssertEqual(
            profile.foldedMessageGates,
            (harness.config.loopCoreEnd - harness.config.loopCoreStart)
                * (harness.config.numPasses - 1)
        )
        // The mixture's fold (slice 48) is the same per-visit decision, with a
        // harder gate: it needs a complete fixed-map arena, and this harness
        // installs none, so a folded mixture here would be the gate being skipped.
        XCTAssertTrue(
            profile.foldedMixtures == 0 || profile.foldedMixtures == profile.visits,
            "the mixture fold is a per-visit decision: "
                + "\(profile.foldedMixtures) of \(profile.visits) visit(s)"
        )
        XCTAssertEqual(
            profile.foldedMixtures, 0,
            "no arena is installed here, so the fold has no fixed map to address"
        )
        for stage in Inkling2VisitStage.allCases {
            let time = profile.timing(stage)
            if stage == .positionSchedule {
                // Slice 49: a whole position on one buffer is a DRIVER's stage,
                // and this harness walks per visit (it installs no arena, so the
                // position loop falls back). A per-visit run that billed it, or a
                // loop that did not, is the failure -- the loop's own assertion
                // is in the walk that uses it.
                XCTAssertEqual(
                    time.wallNanoseconds, 0,
                    "the per-visit walk billed a position schedule"
                )
                XCTAssertEqual(time.commits, 0)
                continue
            }
            if foldsMLPFront, stage == .mlpFront || stage == .mlpRead {
                XCTAssertEqual(time.wallNanoseconds, 0, "\(stage) billed a folded stage")
                XCTAssertEqual(time.commits, 0, "\(stage) billed a folded stage's buffer")
                continue
            }
            XCTAssertGreaterThan(time.wallNanoseconds, 0, "\(stage) was never billed")
            if stage.commits {
                let foldedIntoTheTail = stage == .attentionFront
                    && profile.foldedAttentionHalves == profile.visits
                XCTAssertTrue(
                    time.commits > 0 || foldedIntoTheTail, "\(stage) billed no buffer"
                )
                XCTAssertEqual(time.emptyWindows, 0, "\(stage) reported a buffer with no window")
                XCTAssertLessThanOrEqual(time.deviceNanoseconds, time.wallNanoseconds, "\(stage)")
            } else {
                XCTAssertEqual(time.commits, 0, "\(stage) committed a buffer")
            }
        }
        if profile.foldedAttentionHalves == profile.visits {
            // One buffer for the half, so the front's dispatches are inside the
            // tail's window and the tail bills it.
            XCTAssertEqual(profile.timing(.attentionTail).commits, profile.visits)
        }
        // The whole mixture is ONE buffer per visit, whatever the routed expert
        // count: twelve commits a visit, and `topK` expert slices inside the
        // mixture's single one (it read thirteen before the folds were folded).
        XCTAssertEqual(profile.timing(.expertMixture).commits, profile.visits)
        XCTAssertEqual(profile.experts, profile.visits * harness.config.numExpertsPerToken)
        XCTAssertGreaterThan(profile.expertBytes, 0)

        // The stage walls tile the visit. The residue is the function-call seams
        // between stages plus whatever sits outside every stage's clock (the
        // read-backs and history pushes a fold moved out of a helper), so it is
        // allowed to be small but never large, and the sum can never exceed the
        // visit it is cut out of.
        //
        // The bar is 90%, not 95%: the two convolution folds took it from >=95%
        // to a measured 94.4% (three runs), and the per-stage assertions above
        // are what prove no stage stopped billing itself -- this one is the
        // coarse backstop, so it should not be the thing that fails first when
        // a fold legitimately moves a clock.
        //
        // A folded MLP front lowers it to 80% by construction: `mlpFront` and
        // `mlpRead` are host-side stages whose whole wall (0.22 of a 1.35 ms
        // visit) now sits INSIDE `attentionTail`'s interval rather than beside
        // it, so the sum of the remaining walls is a smaller share of the same
        // visit. Nothing stops being measured; that is the fold.
        XCTAssertLessThanOrEqual(profile.billedWallNanoseconds, profile.wallNanoseconds)
        XCTAssertGreaterThanOrEqual(
            profile.billedWallNanoseconds * 100,
            profile.wallNanoseconds * (foldsMLPFront ? 80 : 90)
        )
        // And each bucket is inside the interval that contained it. A drain only
        // covers the wait, while the encode and the queue wait are measured from
        // the commit, so the bound is the stage's wall less its encode.
        for stage in Inkling2VisitStage.allCases {
            let time = profile.timing(stage)
            XCTAssertLessThanOrEqual(time.encodeNanoseconds, time.wallNanoseconds, "\(stage)")
            let afterCommit = time.wallNanoseconds - time.encodeNanoseconds
            XCTAssertLessThanOrEqual(time.drainNanoseconds, afterCommit, "\(stage)")
            XCTAssertLessThanOrEqual(
                time.queueWaitNanoseconds + time.deviceNanoseconds, afterCommit, "\(stage)"
            )
        }

        // A reset is what keeps a second turn's table its own.
        profile.reset()
        XCTAssertEqual(profile.visits, 0)
    }

    /// Where a decode position's time goes, per stage, on the published
    /// checkpoint. `-O` only, and opt-in because it reads the checkpoint's
    /// weights once per visit.
    func testWhereADecodePositionsTimeGoesOnThePublishedCheckpoint() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_profile"),
            "opt-in profile measurement; touch /tmp/dynamoe_inkling2_profile to run"
        )
        let harness = try harness()
        harness.metal.recordsVisitTiming = true
        let profile = harness.metal.visitProfile

        // Visits are counted at the runner, because an installed runner replaces
        // the host `runVisit` that fires `onVisitComplete`.
        var visits = 0
        let metal = harness.metal
        let workspace = harness.workspace
        harness.forward.visitRunner = { layer, pass, hidden, blockStates, messages, position in
            visits += 1
            return try metal.runVisit(
                layer: layer, pass: pass, hidden: hidden, blockStates: &blockStates,
                messages: messages, position: position, workspace: workspace
            )
        }

        // One discarded position warms the clock and the caches, then the
        // measured ones: a first pass on an idle GPU reads several times slow
        // (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #53").
        _ = try harness.forward.forwardToken(token: 0, position: 0)

        // The prefault question, alternated: does touching the expert banks on
        // the host before the mixture dispatch move its device window? The arm
        // order flips every round because a first pass is faster for being first
        // ("DSV4.1 #53"), so a fixed order would decide it by itself. Each arm
        // starts from a RESET sequence: the same position twice would advance
        // the KV and convolution state past what the window can hold.
        var arms = [Double](repeating: 0, count: 4)
        for (round, prefaults) in [false, true, true, false].enumerated() {
            metal.prefaultsExpertBanks = prefaults
            harness.forward.reset()
            profile.reset()
            visits = 0
            _ = try harness.forward.forwardToken(token: 0, position: 0)
            arms[round] = Double(profile.timing(.expertMixture).wallNanoseconds) / Double(max(1, visits)) / 1_000_000
        }
        metal.prefaultsExpertBanks = false
        print(
            "🔎 [inkling2 profile] mixture ms/visit by arm (off, on, on, off): "
                + arms.map { String(format: "%.3f", $0) }.joined(separator: " ")
        )

        harness.forward.reset()
        profile.reset()
        visits = 0
        let positions = 4
        let start = CFAbsoluteTimeGetCurrent()
        for position in 0..<positions {
            _ = try harness.forward.forwardToken(token: 0, position: position)
        }
        let seconds = CFAbsoluteTimeGetCurrent() - start
        print("🔎 [inkling2 profile] \(positions) positions in \(String(format: "%.3f", seconds)) s")
        print("🔎 [inkling2 profile] \(profile.describe(label: "\(positions) positions"))")
        print(
            "🔎 [inkling2 profile] billed \(profile.billedWallNanoseconds) of "
                + "\(profile.wallNanoseconds) ns "
                + "(\(String(format: "%.2f", 100 * Double(profile.billedWallNanoseconds) / Double(max(1, profile.wallNanoseconds))))%)"
        )

        XCTAssertEqual(profile.visits, visits)
        XCTAssertEqual(visits % positions, 0)
        let visitsPerPosition = max(1, visits / positions)
        let perPosition = Double(profile.wallNanoseconds) / Double(positions) / 1_000_000
        let perVisit = perPosition / Double(visitsPerPosition)
        print(
            "🔎 [inkling2 profile] \(String(format: "%.2f", perPosition)) ms per position, "
                + "\(String(format: "%.2f", perVisit)) ms per visit"
        )
        for stage in Inkling2VisitStage.allCases {
            let time = profile.timing(stage)
            let ms = Double(time.wallNanoseconds) / Double(profile.visits) / 1_000_000
            let device = Double(time.deviceNanoseconds) / Double(profile.visits) / 1_000_000
            let queue = Double(time.queueWaitNanoseconds) / Double(profile.visits) / 1_000_000
            let host = Double(time.hostNanoseconds) / Double(profile.visits) / 1_000_000
            let share = perVisit > 0 ? 100 * ms / perVisit : 0
            print(
                "🔎 [inkling2 profile] \(stage.rawValue): "
                    + "\(String(format: "%.3f", ms)) ms/visit "
                    + "(\(String(format: "%.1f", share))% of a visit) = "
                    + "host \(String(format: "%.3f", host)), "
                    + "encode \(String(format: "%.3f", Double(time.encodeNanoseconds) / Double(profile.visits) / 1_000_000)), "
                    + "queue \(String(format: "%.3f", queue)), "
                    + "device \(String(format: "%.3f", device)), "
                    + "\(time.commits / max(profile.visits, 1)) commit(s)"
            )
        }
        XCTAssertGreaterThan(profile.wallNanoseconds, 0)
    }

    // MARK: The weight-only FP8 projections

    /// The store, built from the checkpoint's own BF16 projections.
    private func projectionStore(_ harness: Harness) throws -> Inkling2QuantizedProjections {
        let library = try XCTUnwrap(harness.metal.device.makeDefaultLibrary())
        return try Inkling2QuantizedProjections.build(
            device: harness.metal.device, queue: harness.metal.queue, library: library,
            weights: harness.metal.weights, config: harness.config
        )
    }

    /// Walks a real prompt on ONE arm, then feeds its own greedy choice back for
    /// `steps` tokens, and returns each position's logits, the token it chose
    /// and the top-two margin the choice was made by.
    private func projectionArm(
        _ harness: Harness, store: Inkling2QuantizedProjections?, ids: [UInt32], steps: Int
    ) throws -> (logits: [[Float]], tokens: [Int], margins: [Float], millis: Double) {
        harness.metal.quantizedProjections = store
        harness.forward.reset()
        let started = CFAbsoluteTimeGetCurrent()
        var logits: [[Float]] = []
        var tokens: [Int] = []
        var margins: [Float] = []
        for position in 0..<(ids.count + steps) {
            let token = position < ids.count ? ids[position] : UInt32(tokens[position - ids.count])
            let row = try harness.forward.forwardToken(token: token, position: position)
            logits.append(row)
            var best = 0
            var second = -Float.infinity
            for index in row.indices {
                if row[index] > row[best] {
                    second = row[best]
                    best = index
                } else if row[index] > second {
                    second = row[index]
                }
            }
            tokens.append(best)
            margins.append(row[best] - second)
        }
        let seconds = CFAbsoluteTimeGetCurrent() - started
        return (logits, tokens, margins, seconds / Double(max(1, ids.count + steps)) * 1_000)
    }

    /// Weight-only FP8 on the five dense projections keeps a real prompt's
    /// greedy continuation (slice 57's accuracy gate).
    ///
    /// The quantization moves every logit -- it is a different matrix, not a
    /// reassociation -- so a bar on the drift would be a bar on the model's own
    /// noise. The honest gate is the DECISION, taken over a greedy
    /// CONTINUATION: each arm walks the prompt and then feeds its OWN choice
    /// back for `steps` tokens. Every prompt position must agree, and EVERY
    /// diverging continuation position (not just the first) may only diverge
    /// where its BF16 top-two margin was within twice the largest per-logit
    /// move the quantization made at that position, which is the derived
    /// necessary condition for a flip. The margin, the perturbation and the
    /// global drift are printed beside the count.
    func testTheQuantizedProjectionsKeepTheGreedyTokens() throws {
        let harness = try harness(stagedPositions: 32)
        let directory = try snapshot()
        let store = try projectionStore(harness)
        XCTAssertGreaterThan(store.bytes, 0)
        print(
            "🔎 [inkling2 fp8] store: \(store.bytes / 1_048_576) MB in "
                + String(format: "%.0f", store.seconds * 1_000) + " ms"
        )
        XCTAssertGreaterThan(store.entry(.attnWqDu, layer: 0)?.rows ?? 0, 0)

        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: directory.appendingPathComponent("tokenizer.json").path
        )
        let ids = try tokenizer.encode(text: "The capital of France is")
        XCTAssertGreaterThan(ids.count, 4)
        let steps = 12
        let off = try projectionArm(harness, store: nil, ids: ids, steps: steps)
        let on = try projectionArm(harness, store: store, ids: ids, steps: steps)
        XCTAssertEqual(off.tokens.count, on.tokens.count)

        // The perturbation, measured over EVERY logit rather than over the two
        // that won. Those two are the largest movers whenever a token swapped, so
        // a drift measured on them tracked the symptom it was meant to bound.
        var drift = 0.0
        for (position, row) in off.logits.enumerated() where position < on.logits.count {
            for index in row.indices {
                drift = max(drift, abs(Double(on.logits[position][index] - row[index])))
            }
        }

        // The prompt must agree in FULL. Its continuation may diverge, but only
        // at a position whose BF16 margin was small enough that the quantization
        // could have decided it rather than the model.
        //
        // That bound is DERIVED, not tuned: every logit at a position moved by at
        // most `d`, so the top-two GAP moved by at most `2d`, and a margin wider
        // than `2d` cannot have flipped. The bar used to be `max(0.1, 3 * drift)`
        // with the drift taken over the winning ids, which was unfalsifiable: a
        // decisive 100-versus-1 swap gave a drift of 99, a bound of 297 and a
        // margin of 99, so it passed on exactly the event it exists to catch. The
        // loop also stopped at the first divergence, so only the prefix was
        // examined and the rest of the continuation was never checked.
        var compared = 0
        var divergences = 0
        for position in 0..<off.tokens.count where position < on.logits.count {
            var perturbation = 0.0
            for index in off.logits[position].indices {
                perturbation = max(
                    perturbation,
                    abs(Double(on.logits[position][index] - off.logits[position][index]))
                )
            }
            guard off.tokens[position] == on.tokens[position] else {
                divergences += 1
                print(
                    "🔎 [inkling2 fp8] diverged at position \(position): bf16 \(off.tokens[position]) "
                        + String(format: "(margin %.3f)", off.margins[position])
                        + " fp8 \(on.tokens[position]) "
                        + String(format: "(margin %.3f)", on.margins[position])
                        + String(format: ", every logit moved by at most %.3f", perturbation)
                )
                XCTAssertLessThanOrEqual(
                    off.margins[position], Float(2 * perturbation),
                    "position \(position) moved a token its BF16 margin had decided "
                        + "(margin \(off.margins[position]), every logit moved by at most "
                        + "\(perturbation))"
                )
                continue
            }
            if divergences == 0 { compared += 1 }
        }
        print(
            "🔎 [inkling2 fp8] agreed on \(compared) of \(off.tokens.count) position(s), "
                + "\(divergences) divergence(s), top-logit drift "
                + String(format: "%.4f", drift)
        )
        XCTAssertGreaterThanOrEqual(
            compared, ids.count, "the prompt's own greedy tokens must all agree"
        )
    }

    /// What the quantized projections are worth to a position on the published
    /// checkpoint.
    ///
    /// Opt-in: `touch /tmp/dynamoe_inkling2_projection_position`, `-O` only.
    ///
    /// Eight rotated pairs of a real prompt, each arm from a fresh sequence, so
    /// the first-arm advantage of a young process cannot decide it ("DSV4.1
    /// #53"). The saving is paired per round and reported as a median, because
    /// the machine's GPU clock ramps under a longer run and the arms share it.
    func testWhatTheQuantizedProjectionsAreWorthToAPosition() throws {
        let marker = "/tmp/dynamoe_inkling2_projection_position"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("opt-in: touch \(marker) (the paired FP8 position price)")
        }
        let harness = try harness(stagedPositions: 8)
        let directory = try snapshot()
        let store = try projectionStore(harness)
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: directory.appendingPathComponent("tokenizer.json").path
        )
        let ids = try tokenizer.encode(text: "The capital of France is")

        // One discarded pass per arm: the first walk on a young runtime pays the
        // pipelines' first dispatch and the page cache.
        _ = try projectionArm(harness, store: nil, ids: ids, steps: 0)
        _ = try projectionArm(harness, store: store, ids: ids, steps: 0)

        var pairs: [(off: Double, on: Double)] = []
        for round in 0..<8 {
            let offFirst = round % 2 == 0
            let first = try projectionArm(harness, store: offFirst ? nil : store, ids: ids, steps: 0)
            let second = try projectionArm(harness, store: offFirst ? store : nil, ids: ids, steps: 0)
            pairs.append(offFirst
                ? (off: first.millis, on: second.millis)
                : (off: second.millis, on: first.millis))
        }
        let savings = pairs.map { $0.off - $0.on }.sorted()
        let median = savings[savings.count / 2]
        for (round, pair) in pairs.enumerated() {
            print(String(
                format: "🔎 [inkling2 fp8] round %d: bf16 %.2f ms, fp8 %.2f ms, %.2f ms",
                round, pair.off, pair.on, pair.off - pair.on
            ))
        }
        print(String(
            format: "🔎 [inkling2 fp8] a position: %.2f -> %.2f ms, saving %.2f ms (%.1f%%), "
                + "paired spread %.2f...%.2f",
            pairs.map { $0.off }.reduce(0, +) / Double(pairs.count),
            pairs.map { $0.on }.reduce(0, +) / Double(pairs.count),
            median, 100 * median / (pairs.map { $0.off }.reduce(0, +) / Double(pairs.count)),
            savings.first ?? 0, savings.last ?? 0
        ))
        XCTAssertGreaterThan(median, 0, "the quantized projections are not worth a position")
    }

    // MARK: The attention tail, piece by piece

    /// What the attention tail is made of, at the published geometry, at the
    /// window and at the row count the journal's per-visit cut actually runs at.
    ///
    /// The profile bills `attentionTail` as ONE buffer window, and every slice
    /// that quoted a per-visit cut quoted that number -- but that cut is taken at
    /// positions 0...3, where a sliding visit attends over 1...4 rows. So the
    /// attention kernel, the piece slices 51 and 52 were routed to speed up, is
    /// almost absent from the figure the journal has been using, and what fills
    /// it is the two output projections, the convolution and the folded MLP
    /// front, none of which depend on the context at all.
    ///
    /// A piece's cost here is the difference between the unarmed arm and the arm
    /// that leaves it out (`ablatesAttentionTailPiece`): the same command buffer,
    /// the same commits, the same following stages, one dispatch group removed.
    ///
    /// The rows come from the visit's own ring rather than from a walk: the
    /// factory is attached BEFORE the first append, so the seeded rows are
    /// written straight into the Metal buffers the attention binds and no
    /// staging copy is in the way. At the window the state ROLLS (one row in,
    /// one out) so every arm sees the same 1,024 rows in the same allocation --
    /// a reset there would allocate a fresh ring per arm and measure page
    /// faults. At four rows a reset is cheap and exact.
    ///
    /// Three things this case reports beside the table, because the table alone
    /// would be read as more than it is:
    ///
    /// 1. the attention kernel priced DIRECTLY, on the ring the visit holds, in
    ///    both the per-head and the grouped form -- the ablation over-attributes
    ///    a piece that shares a buffer with the rest (removing 25 MB of row
    ///    traffic lets the following projections run out of a cache they would
    ///    otherwise miss);
    /// 2. the projections' COLD rate per form, over eight distinct layers, which
    ///    is what a walk pays and what slice 42's isolated table was not;
    /// 3. the kernels and buffers the ablation does not apply to.
    ///
    /// Opt-in (`touch /tmp/dynamoe_inkling2_tail_pieces`), `-O` only.
    func testWhatEachPieceOfAnAttentionTailCostsOnThePublishedCheckpoint() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_tail_pieces"),
            "opt-in: touch /tmp/dynamoe_inkling2_tail_pieces (the tail's piece table)"
        )
        let harness = try harness()
        let config = harness.config
        let metal = harness.metal
        let workspace = harness.workspace
        metal.recordsVisitTiming = true
        let profile = metal.visitProfile

        let kvWidth = config.swaNumKeyValueHeads * config.swaHeadDim
        XCTAssertEqual(config.swaNumAttentionHeads % config.swaNumKeyValueHeads, 0)
        let layer = 0
        let state = harness.forward.states[try harness.forward.visitIndex(layer: layer, pass: 0)]
        XCTAssertFalse(state.isFullAttention)
        state.attachRingFactory(metal.fp32RingFactory)
        func row(_ seed: Int) -> [Float] {
            (0..<kvWidth).map { index in
                let value = Float((index &* 31 &+ seed &* 17) % 251) - 125
                return value / 125
            }
        }
        // The K/V projections' inputs: this case prices the TAIL, so their values
        // only have to be finite and of the right width.
        let queryInput = (0..<config.hiddenSize).map { index in
            Float((index &* 13 &+ 61) % 97) / 97 - 0.5
        }
        let keyInput = (0..<config.hiddenSize).map { index in
            Float((index &* 7 &+ 62) % 89) / 89 - 0.5
        }
        let valueInput = (0..<config.hiddenSize).map { index in
            Float((index &* 11 &+ 63) % 83) / 83 - 0.5
        }
        let seedVector = (0..<config.hiddenSize).map { index in
            Float((index &* 5 &+ 71) % 79) / 79 - 0.5
        }

        var lastUnarmed: [Float] = []
        var totals: [String: (full: Double, pieces: [String: Double], unarmed: [Float])] = [:]

        /// One piece's worth of tail: the unarmed arm and every piece left out.
        ///
        /// `seedRows` is nil for the WINDOW context, and that is not a shortcut:
        /// resetting the state there would make the ring factory allocate a
        /// fresh pair of Metal buffers for every arm, and a fresh allocation is
        /// fresh pages the GPU faults in -- 3x on one dispatch, which is the
        /// defect slice 52's first table measured. A sliding state at the window
        /// rolls instead: each call appends one row and drops one, so the row
        /// count and the ring's address are the same on every arm.
        func sweep(context: String, seedRows: Int?, warmUps: Int, rounds: Int) throws {
            let pieces: [Inkling2AttentionTailPiece?] =
                [nil] + Inkling2AttentionTailPiece.allCases.map { $0 }
            var samples: [String: [Double]] = [:]
            var rowsSeen: Set<Int> = []
            func seed() throws {
                state.reset()
                for index in 0..<(seedRows ?? 0) {
                    _ = try state.append(key: row(index), value: row(index + 5_000))
                }
            }
            if seedRows == nil {
                state.reset()
                for index in 0..<(config.slidingWindowSize - 1) {
                    _ = try state.append(key: row(index), value: row(index + 5_000))
                }
            }
            func run(_ piece: Inkling2AttentionTailPiece?) throws -> ([Float], Double) {
                if seedRows != nil { try seed() }
                metal.ablatesAttentionTailPiece = piece
                profile.reset()
                // The SHIPPING tail: the post-attention convolution and the MLP
                // front ride this buffer, so they are in the window the profile
                // bills and must be in the arms.
                let output = try metal.attentionHalf(
                    layer: layer, state: state, queryInput: queryInput,
                    keyInput: keyInput, valueInput: valueInput,
                    position: state.committedPositions, workspace: workspace,
                    foldsPostAttentionConvolution: true,
                    mlpFront: Inkling2MetalForward.Inkling2MLPFrontInputs(
                        seed: seedVector, stack: [seedVector],
                        message: nil, appendsSeed: true
                    ),
                    profile: profile
                )
                let device = Double(profile.timing(.attentionTail).deviceNanoseconds) / 1_000_000
                return (output, device)
            }
            // A discarded run first: the GPU ramps its clock over the first tens
            // of milliseconds of sub-millisecond dispatches, which once made a
            // one-shot table read 3x high (slice 52).
            for _ in 0..<warmUps { _ = try run(nil) }
            // The arm order rotates every round, so drift cannot land on one piece.
            var order = Array(pieces.indices)
            for round in 0..<rounds {
                for step in order {
                    let piece = pieces[step]
                    let (output, device) = try run(piece)
                    rowsSeen.insert(state.rowCount)
                    samples[piece?.rawValue ?? "full", default: []].append(device)
                    if piece == nil {
                        XCTAssertFalse(output.isEmpty, "\(context): the unarmed arm produced no output")
                        XCTAssertTrue(
                            output.allSatisfy { $0.isFinite },
                            "\(context): the unarmed arm is degenerate"
                        )
                        if round == rounds - 1 { lastUnarmed = output }
                    }
                }
                order = Array(order.dropFirst()) + [order[0]]
            }
            metal.ablatesAttentionTailPiece = nil
            XCTAssertEqual(rowsSeen.count, 1, "\(context): the row count moved between arms: \(rowsSeen)")
            // PAIRED differences, then the median of them. The arms are
            // interleaved inside a round, so a drift that moves the whole round
            // -- the GPU's clock over the first tens of milliseconds, which is
            // why the trace decays -- cancels inside each difference and the
            // difference itself is what gets summarised. Summarising the arms
            // first and subtracting afterwards is what made slice 52's first
            // table read 3x high.
            func median(_ values: [Double]) -> Double {
                let sorted = values.sorted()
                guard !sorted.isEmpty else { return 0 }
                return sorted.count % 2 == 1
                    ? sorted[sorted.count / 2]
                    : (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) / 2
            }
            let fullSamples = samples["full"] ?? []
            let full = median(fullSamples)
            print(
                "🔎 [inkling2 tail] \(context): \(rowsSeen.first ?? 0) rows, "
                    + "\(String(format: "%.3f", full)) ms of tail device over \(rounds) rounds"
            )
            var sum = 0.0
            var measured: [String: Double] = [:]
            for piece in Inkling2AttentionTailPiece.allCases {
                let ablated = samples[piece.rawValue] ?? fullSamples
                let deltas = zip(fullSamples, ablated).map { $0 - $1 }
                let cost = median(deltas)
                measured[piece.rawValue] = cost
                sum += cost
                let spread = (deltas.max() ?? 0) - (deltas.min() ?? 0)
                print(
                    "🔎 [inkling2 tail]   \(piece.rawValue): "
                        + "\(String(format: "%.3f", cost)) ms "
                        + "(\(String(format: "%.1f", full > 0 ? 100 * cost / full : 0))%, "
                        + "paired spread \(String(format: "%.3f", spread)))"
                )
            }
            print(
                "🔎 [inkling2 tail]   pieces sum \(String(format: "%.3f", sum)) of "
                    + "\(String(format: "%.3f", full)) ms"
            )
            for piece in [nil] + Inkling2AttentionTailPiece.allCases.map({ Optional($0) }) {
                let name = piece?.rawValue ?? "full"
                let trace = (samples[name] ?? []).map { String(format: "%.3f", $0) }
                print("🔎 [inkling2 tail]   trace \(name): " + trace.joined(separator: " "))
            }
            XCTAssertGreaterThan(full, 0, "\(context): the tail billed no device time")
            totals[context] = (full: full, pieces: measured, unarmed: lastUnarmed)
        }

        /// The attention kernel priced DIRECTLY, in place, on the rows this
        /// visit's own ring holds.
        ///
        /// The ablation above prices it inside a buffer that also holds the
        /// front, so a difference there is the kernel PLUS whatever its 25 MB of
        /// row traffic evicted. This asks the dispatch itself, which is the
        /// number the walk's stage total is in.
        func directAttention(grouped: Bool = false) throws -> Double {
            metal.groupsAttentionHeads = grouped
            defer { metal.groupsAttentionHeads = false }
            var best = Double.greatestFiniteMagnitude
            for round in 0..<4 {
                guard let buffer = metal.queue.makeCommandBuffer(),
                      let encoder = buffer.makeComputeCommandEncoder() else {
                    throw Inkling2ForwardError.unsupported("could not make a command buffer")
                }
                let arena = Inkling2ScalarArena(device: metal.device)
                defer { arena.clear() }
                // A dispatch that THROWS must still end its encoder: Metal
                // asserts on release, and that assertion is a process abort
                // rather than an error a caller can read.
                do {
                    try metal.attention(
                        encoder: encoder, workspace: workspace, state: state,
                        rows: state.rowCount, ring: state.fp32Ring, ringMapping: nil,
                        position: state.committedPositions - 1,
                        relative: workspace.relativeStates, bank: workspace.bank,
                        sink: workspace.sinkLogits, output: workspace.attentionOutput,
                        arena: arena
                    )
                } catch {
                    encoder.endEncoding()
                    throw error
                }
                encoder.endEncoding()
                buffer.commit()
                buffer.waitUntilCompleted()
                if let error = buffer.error { throw error }
                let gpu = (buffer.gpuEndTime - buffer.gpuStartTime) * 1_000
                if round > 0 { best = min(best, gpu) }
            }
            return best
        }

        try sweep(context: "window", seedRows: nil, warmUps: 40, rounds: 7)
        // In place, on the visit's own ring, in both forms. The ring is the
        // live one and the rows were just written, so this is the traffic a real
        // position's visit pays rather than a resident fixture.
        var windowDirect = Double.greatestFiniteMagnitude
        var windowGrouped = Double.greatestFiniteMagnitude
        for round in 0..<5 {
            let plain = try directAttention()
            let grouped = try directAttention(grouped: true)
            if round > 0 {
                windowDirect = min(windowDirect, plain)
                windowGrouped = min(windowGrouped, grouped)
            }
        }
        print(
            "🔎 [inkling2 tail] the kernel alone at the window's \(state.rowCount) rows, "
                + "on the ring the visit holds: per-head "
                + "\(String(format: "%.3f", windowDirect)) ms, grouped "
                + "\(String(format: "%.3f", windowGrouped)) ms "
                + "(\(String(format: "%.2fx", windowDirect / max(windowGrouped, 1e-9))))"
        )
        // The seam is a WIRING, not just a kernel: the bind indices shift by one
        // for the grouped form. So the two forms are compared in place, on the
        // ring, and the answer must be the same arithmetic -- the ablation
        // cannot see a wrong bind because a wrong bind is a plausible number.
        let attentionWidth = config.swaNumAttentionHeads * config.swaHeadDim
        _ = try directAttention()
        let perHeadOutput = metal.readBack(workspace.attentionOutput, count: attentionWidth)
        _ = try directAttention(grouped: true)
        let groupedOutput = metal.readBack(workspace.attentionOutput, count: attentionWidth)
        XCTAssertEqual(
            groupedOutput, perHeadOutput,
            "the grouped KV fan-out must produce the per-head kernel's answer exactly"
        )
        try sweep(context: "4 rows", seedRows: 3, warmUps: 60, rounds: 7)
        let shortDirect = try directAttention()
        let shortGrouped = try directAttention(grouped: true)
        print(
            "🔎 [inkling2 tail] the kernel alone at \(state.rowCount) rows: per-head "
                + "\(String(format: "%.3f", shortDirect)) ms, grouped "
                + "\(String(format: "%.3f", shortGrouped)) ms "
                + "(\(String(format: "%.2fx", shortDirect / max(shortGrouped, 1e-9))))"
        )

        // The projections' COLD rate, per form, which the in-place table above
        // cannot separate from the cache it is measured in.
        //
        // Slice 42's isolated table put these same shapes at 780-810 GB/s for
        // `wideGrid`, and in place they read 14.2 MB in ~0.1 ms, i.e. 130. The
        // difference is not a contradiction: that table took the BEST of three
        // rounds on one weight, so it measured L2. A walk reads each layer's
        // weight once per position and 24 layers apart, so the number that
        // matters is the cold one -- and it is what decides whether the form the
        // rule picks is the form a cold read wants.
        let shapes: [(String, Inkling2TensorRole, Int, Int)] = [
            ("attn.wq_du", .attnWqDu, config.swaNumAttentionHeads * config.swaHeadDim, config.hiddenSize),
            ("attn.wk_dv", .attnWkDv, config.swaNumKeyValueHeads * config.swaHeadDim, config.hiddenSize),
            ("attn.gate_attn", .attnGate, config.swaNumAttentionHeads * config.swaHeadDim, config.hiddenSize),
            ("attn.wo_ud", .attnWoUd, config.hiddenSize, config.swaNumAttentionHeads * config.swaHeadDim),
            ("router.weight", .routerWeight, config.numRoutedExperts, config.hiddenSize)
        ]
        let coldLayers = [0, 1, 2, 3, 4, 5, 7, 8]
        for (name, role, rows, columns) in shapes {
            var line = "🔎 [inkling2 cold] \(name) \(rows)x\(columns):"
            let bytes = Double(rows) * Double(columns) * 2
            for form in Inkling2MetalForward.GemvForm.allCases where form != .blockEight {
                metal.gemvFormOverride = form
                var samples: [Double] = []
                for layer in coldLayers {
                    guard let buffer = metal.queue.makeCommandBuffer(),
                          let encoder = buffer.makeComputeCommandEncoder() else {
                        throw Inkling2ForwardError.unsupported("could not make a command buffer")
                    }
                    let arena = Inkling2ScalarArena(device: metal.device)
                    defer { arena.clear() }
                    try metal.gemm(
                        encoder: encoder, role: role, layer: layer,
                        input: workspace.attentionInput, inputOffset: 0,
                        output: workspace.gate, outputOffset: 0,
                        rows: rows, columns: columns, arena: arena
                    )
                    encoder.endEncoding()
                    buffer.commit()
                    buffer.waitUntilCompleted()
                    if let error = buffer.error { throw error }
                    samples.append((buffer.gpuEndTime - buffer.gpuStartTime) * 1_000)
                }
                samples.sort()
                let median = samples[samples.count / 2]
                line += " \(form.rawValue) \(String(format: "%.3f", median)) ms "
                    + "(\(String(format: "%.0f", bytes / median / 1e6)) GB/s)"
            }
            metal.gemvFormOverride = nil
            print(line)
        }

        // The finding this case exists for: the pieces that do not depend on the
        // context are most of the tail at four rows, and the attention kernel is
        // a fraction of it at the window.
        guard let window = totals["window"], let short = totals["4 rows"] else {
            return XCTFail("both contexts must be measured")
        }
        print(
            "🔎 [inkling2 tail] 4 rows \(String(format: "%.3f", short.full)) ms against "
                + "the window's \(String(format: "%.3f", window.full)) ms"
        )
        let windowAttention = window.pieces["attention"] ?? 0
        let shortAttention = short.pieces["attention"] ?? 0
        print(
            "🔎 [inkling2 tail] attention piece \(String(format: "%.3f", windowAttention)) ms at the "
                + "window against \(String(format: "%.3f", shortAttention)) ms at four rows"
        )
        // The attention is the ONLY piece that may grow with the row count, so a
        // window visit must spend MORE on it than a four-row one -- strictly,
        // and the ratio is printed so a kernel that ignored most rows (window
        // cost equal to the 4-row cost) cannot pass the way it did under the
        // old `* 1.05` slack.
        let attentionRatio = shortAttention > 0 ? windowAttention / shortAttention : .infinity
        print(
            "🔎 [inkling2 tail] the attention grows "
                + String(format: "%.2fx", attentionRatio) + " from four rows to the window"
        )
        XCTAssertGreaterThan(
            windowAttention, shortAttention,
            "the attention piece has to grow with the rows it attends over"
        )
    }

    // MARK: The dispatch census and its injection

    /// Slice 55's two seams: off in every production path, exactly one census
    /// entry per dispatch, and an injected dispatch that cannot move an answer.
    ///
    /// The census is what makes "a visit issues N dispatches" a measurement
    /// rather than an estimate, so the two ways it can lie are both pinned here:
    /// a site that dispatches WITHOUT bumping (caught by driving a count the
    /// test knows -- N trivial dispatches must read N), and a counter that keeps
    /// counting once the seam is off.
    ///
    /// The injection writes four floats of a scratch buffer the visit has
    /// already consumed, so its own inertness has to be proven rather than
    /// argued: the same visit with and without it must return the SAME bytes.
    func testTheDispatchSeamsAreInertUntilTheirInstrumentIsOn() throws {
        let harness = try harness()
        let config = harness.config
        let metal = harness.metal
        let workspace = harness.workspace
        let device = metal.device
        let queue = metal.queue

        // Production defaults. A seam left armed would put work in every visit
        // of every turn with nothing in the graph saying so.
        XCTAssertFalse(metal.countsDispatches, "the census is a measurement seam")
        XCTAssertEqual(metal.injectedDispatchRepeats, 0, "nothing injects by default")
        XCTAssertEqual(metal.dispatchCensus, 0, "a fresh graph has counted nothing")

        // One dispatch site, driven a KNOWN number of times. This is the half of
        // the pin that catches a missed bump: the count must be exact, not
        // approximately right.
        let scratch = Inkling2ScalarArena(device: device)
        defer { scratch.clear() }
        func trivial(_ encoder: MTLComputeCommandEncoder) throws {
            try metal.vectorAdd(
                encoder: encoder, a: workspace.attentionOutput, b: workspace.gate,
                output: workspace.gate, count: 4, arena: scratch
            )
        }
        metal.countsDispatches = true
        metal.resetDispatchCensus()
        for count in [1, 7] {
            guard let buffer = queue.makeCommandBuffer(),
                  let encoder = buffer.makeComputeCommandEncoder() else {
                return XCTFail("could not make a command buffer")
            }
            do {
                for _ in 0..<count { try trivial(encoder) }
            } catch {
                encoder.endEncoding()
                throw error
            }
            encoder.endEncoding()
            buffer.commit()
            buffer.waitUntilCompleted()
            if let error = buffer.error { throw error }
            XCTAssertEqual(
                metal.dispatchCensus, count,
                "the census must count every dispatch exactly once"
            )
            metal.resetDispatchCensus()
        }

        // One visit, at four rows: cheap, deterministic, and it issues the same
        // dispatch set every time.
        let kvWidth = config.swaNumKeyValueHeads * config.swaHeadDim
        let layer = 0
        let state = harness.forward.states[
            try harness.forward.visitIndex(layer: layer, pass: 0)
        ]
        XCTAssertFalse(state.isFullAttention)
        state.attachRingFactory(metal.fp32RingFactory)
        func row(_ seed: Int) -> [Float] {
            (0..<kvWidth).map { index in
                let value = Float((index &* 31 &+ seed &* 17) % 251) - 125
                return value / 125
            }
        }
        // The fixture is scaled by 1/3 on purpose: `values`-style fixtures that
        // are multiples of 1/16 make every dot sum exactly representable, and a
        // bit-equality check on one cannot fail (slice 54).
        let queryInput = (0..<config.hiddenSize).map { index in
            (Float((index &* 13 &+ 61) % 97) / 97 - 0.5) / 3
        }
        let keyInput = (0..<config.hiddenSize).map { index in
            (Float((index &* 7 &+ 62) % 89) / 89 - 0.5) / 3
        }
        let valueInput = (0..<config.hiddenSize).map { index in
            (Float((index &* 11 &+ 63) % 83) / 83 - 0.5) / 3
        }
        let seedVector = (0..<config.hiddenSize).map { index in
            (Float((index &* 5 &+ 71) % 79) / 79 - 0.5) / 3
        }
        func visit(repeats: Int) throws -> (output: [Float], census: Int) {
            metal.injectedDispatchRepeats = repeats
            defer { metal.injectedDispatchRepeats = 0 }
            metal.resetDispatchCensus()
            state.reset()
            for index in 0..<3 {
                _ = try state.append(key: row(index), value: row(index + 5_000))
            }
            let output = try metal.attentionHalf(
                layer: layer, state: state,
                queryInput: queryInput, keyInput: keyInput, valueInput: valueInput,
                position: state.committedPositions, workspace: workspace,
                foldsPostAttentionConvolution: true,
                mlpFront: Inkling2MetalForward.Inkling2MLPFrontInputs(
                    seed: seedVector, stack: [seedVector], message: nil, appendsSeed: true
                )
            )
            return (output, metal.dispatchCensus)
        }

        let unarmed = try visit(repeats: 0)
        XCTAssertGreaterThan(unarmed.census, 0, "a visit must issue dispatches")
        XCTAssertTrue(
            unarmed.output.allSatisfy { $0.isFinite }, "the unarmed visit is degenerate"
        )
        // Determinism first: the same call twice must count the same, or the
        // exactness below would be a coincidence.
        let repeated = try visit(repeats: 0)
        XCTAssertEqual(repeated.census, unarmed.census, "the census is not deterministic")

        for repeats in [1, 5] {
            let armed = try visit(repeats: repeats)
            XCTAssertEqual(
                armed.census, unarmed.census + repeats,
                "+\(repeats): the injection must add exactly \(repeats) dispatch(es)"
            )
            // Finiteness BEFORE the comparison: `Swift.max(0, .nan)` is 0, so a
            // max-built worst case swallows a NaN and reports a clean run
            // (slice 54's own bug).
            XCTAssertTrue(
                armed.output.allSatisfy { $0.isFinite }, "+\(repeats): the visit went degenerate"
            )
            XCTAssertEqual(armed.output.count, unarmed.output.count, "+\(repeats): shape moved")
            let drift = zip(armed.output, unarmed.output).map { abs($0 - $1) }.max() ?? 0
            XCTAssertEqual(
                drift, 0, "+\(repeats): an injected dispatch moved the answer"
            )
        }

        // Off again: the counter stops and nothing is injected.
        metal.countsDispatches = false
        metal.resetDispatchCensus()
        let quiet = try visit(repeats: 0)
        XCTAssertEqual(metal.dispatchCensus, 0, "the census counted with its seam off")
        XCTAssertEqual(quiet.output.count, unarmed.output.count)
        let quietDrift = zip(quiet.output, unarmed.output).map { abs($0 - $1) }.max() ?? 0
        XCTAssertEqual(quietDrift, 0, "turning the census on and off moved the answer")
        XCTAssertEqual(metal.injectedDispatchRepeats, 0, "the seam must restore itself")
    }

    // MARK: What one dispatch costs

    /// What ONE compute dispatch costs inside a visit, and how many dispatches
    /// a visit and a position issue -- the two numbers a fusion has to beat.
    ///
    /// A per-visit cut bills a stage as ONE buffer window and this port measures
    /// a SMALL dispatch at 7-9 us of that window (slice 47: the MLP front's six
    /// dispatches measure 0.058 ms, the convolution's three 0.021, the single
    /// gate multiply 0.013 -- exactly 7-9 us each). Two readings fit that and
    /// they differ by 7x:
    ///
    /// 1. a fed queue charges 7-9 us a launch, so a visit issuing 50-90
    ///    dispatches pays most of its 0.64 ms device leg to launches and a
    ///    fusion that removes dispatches beats every kernel left in the graph;
    /// 2. a follower in a fed queue costs about a microsecond (the DeepSeek
    ///    port's answer, `Benchmarks/PERF_FINDINGS.md` "DSV4.1 #66") and the
    ///    7-9 us is a dispatch waiting behind the one before it, so fusion is
    ///    closed.
    ///
    /// Three regimes are measured rather than argued about:
    ///
    /// - the FED queue: K trivial dispatches in ONE command buffer, the regime a
    ///   position's schedule runs in (three commits a position);
    /// - the STARVED queue: K command buffers of one dispatch each, committed
    ///   without waiting -- what the 7-9 us could also be;
    /// - the VISIT's own buffer: the same trivial dispatch repeated K times
    ///   inside a windowed visit's attention half, after its last real dispatch
    ///   and before its close (`injectedDispatchRepeats`). This is the number a
    ///   fusion actually saves, and it is also where the visit's own dispatch
    ///   count comes from (`countsDispatches`).
    ///
    /// Opt-in (`touch /tmp/dynamoe_inkling2_dispatch_cost`), `-O` only.
    func testWhatOneDispatchCostsInsideAVisit() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_dispatch_cost"),
            "opt-in: touch /tmp/dynamoe_inkling2_dispatch_cost (the dispatch cost table)"
        )
        let harness = try harness()
        let config = harness.config
        let metal = harness.metal
        let workspace = harness.workspace
        let device = metal.device
        let queue = metal.queue
        let arenaLine = try inkling2InstallExpertArenas(
            executor: metal, weights: metal.weights, summary: harness.summary,
            snapshot: try snapshot(), config: config, catalog: metal.weights.catalog,
            positions: 8
        )
        print("\u{1F50E} [inkling2 dispatch] arena: " + arenaLine)

        // One dispatch of the smallest shape this graph issues: three buffer
        // binds and one scalar over four values. Every arm repeats exactly this,
        // so the difference between two arms is a LAUNCH.
        let scratch = Inkling2ScalarArena(device: device)
        defer { scratch.clear() }
        func trivial(_ encoder: MTLComputeCommandEncoder) throws {
            try metal.vectorAdd(
                encoder: encoder, a: workspace.attentionOutput, b: workspace.gate,
                output: workspace.gate, count: 4, arena: scratch
            )
        }

        /// K dispatches in ONE command buffer: the fed queue.
        func fedQueue(dispatches: Int) throws -> (device: Double, encode: Double) {
            guard let buffer = queue.makeCommandBuffer() else {
                throw Inkling2ForwardError.unsupported("could not make a command buffer")
            }
            let encodeStart = DispatchTime.now().uptimeNanoseconds
            guard let encoder = buffer.makeComputeCommandEncoder() else {
                throw Inkling2ForwardError.unsupported("could not make a compute encoder")
            }
            // A dispatch that throws must still close its encoder: Metal asserts
            // on release and that assertion is a process abort.
            do {
                for _ in 0..<dispatches { try trivial(encoder) }
            } catch {
                encoder.endEncoding()
                throw error
            }
            encoder.endEncoding()
            let encodeEnd = DispatchTime.now().uptimeNanoseconds
            buffer.commit()
            buffer.waitUntilCompleted()
            if let error = buffer.error { throw error }
            return (
                (buffer.gpuEndTime - buffer.gpuStartTime) * 1_000,
                Double(encodeEnd - encodeStart) / 1_000_000
            )
        }

        /// K buffers of one dispatch each, committed back to back: starved.
        func starved(dispatches: Int) throws -> Double {
            var last: MTLCommandBuffer?
            let start = DispatchTime.now().uptimeNanoseconds
            for _ in 0..<dispatches {
                guard let buffer = queue.makeCommandBuffer(),
                      let encoder = buffer.makeComputeCommandEncoder() else {
                    throw Inkling2ForwardError.unsupported("could not make a command buffer")
                }
                do {
                    try trivial(encoder)
                } catch {
                    encoder.endEncoding()
                    throw error
                }
                encoder.endEncoding()
                buffer.commit()
                last = buffer
            }
            last?.waitUntilCompleted()
            if let error = last?.error { throw error }
            return Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
        }

        func median(_ values: [Double]) -> Double {
            let sorted = values.sorted()
            guard !sorted.isEmpty else { return 0 }
            return sorted.count % 2 == 1
                ? sorted[sorted.count / 2]
                : (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) / 2
        }

        // (1) The fed queue. A slope between two arms, taken per round, so a
        // clock ramp inside a round cannot land on one count.
        let fedCounts = [8, 32, 128, 512]
        var fed: [Int: [(device: Double, encode: Double)]] = [:]
        for value in fedCounts { _ = try fedQueue(dispatches: value) }
        for _ in 0..<5 {
            for value in fedCounts {
                fed[value, default: []].append(try fedQueue(dispatches: value))
            }
        }
        let fedLow = fed[8] ?? []
        let fedHigh = fed[512] ?? []
        let fedDevice = median(zip(fedHigh, fedLow).map { ($0.device - $1.device) / 504.0 })
        let fedEncode = median(zip(fedHigh, fedLow).map { ($0.encode - $1.encode) / 504.0 })
        print(
            "\u{1F50E} [inkling2 dispatch] fed queue: 8 dispatches "
                + "\(String(format: "%.4f", median(fedLow.map { $0.device }))) ms, 512 "
                + "\(String(format: "%.4f", median(fedHigh.map { $0.device }))) ms -> "
                + "\(String(format: "%.3f", fedDevice * 1_000)) us of DEVICE and "
                + "\(String(format: "%.3f", fedEncode * 1_000)) us of ENCODE a dispatch"
        )
        for value in fedCounts {
            let trace = (fed[value] ?? []).map { String(format: "%.4f", $0.device) }
            print("\u{1F50E} [inkling2 dispatch]   fed \(value): " + trace.joined(separator: " "))
        }
        XCTAssertGreaterThan(
            median(fedHigh.map { $0.device }), median(fedLow.map { $0.device }),
            "512 dispatches must take longer than 8"
        )

        // (2) The starved queue, alternated with the same counts.
        let starvedCounts = [8, 32, 128]
        var starvedSamples: [Int: [Double]] = [:]
        for value in starvedCounts { _ = try starved(dispatches: value) }
        for _ in 0..<5 {
            for value in starvedCounts {
                starvedSamples[value, default: []].append(try starved(dispatches: value))
            }
        }
        var starvedPer = 0.0
        for value in starvedCounts {
            let per = median((starvedSamples[value] ?? []).map { $0 / Double(value) })
            if value == 128 { starvedPer = per }
            print(
                "\u{1F50E} [inkling2 dispatch] starved \(value): "
                    + "\(String(format: "%.4f", median(starvedSamples[value] ?? []))) ms total, "
                    + "\(String(format: "%.3f", per * 1_000)) us a dispatch"
            )
        }

        // (3) Inside a visit's own buffer, at the 1,024-row window. The rows are
        // seeded into the visit's own ring and each arm ROLLS one row, so every
        // arm attends over the same 1,024 rows in the SAME allocation -- a reset
        // per arm allocates a fresh ring and fresh pages read 3x (slice 52).
        let kvWidth = config.swaNumKeyValueHeads * config.swaHeadDim
        let layer = 0
        let state = harness.forward.states[
            try harness.forward.visitIndex(layer: layer, pass: 0)
        ]
        XCTAssertFalse(state.isFullAttention)
        state.attachRingFactory(metal.fp32RingFactory)
        func row(_ seed: Int) -> [Float] {
            (0..<kvWidth).map { index in
                let value = Float((index &* 31 &+ seed &* 17) % 251) - 125
                return value / 125
            }
        }
        let queryInput = (0..<config.hiddenSize).map { index in
            Float((index &* 13 &+ 61) % 97) / 97 - 0.5
        }
        let keyInput = (0..<config.hiddenSize).map { index in
            Float((index &* 7 &+ 62) % 89) / 89 - 0.5
        }
        let valueInput = (0..<config.hiddenSize).map { index in
            Float((index &* 11 &+ 63) % 83) / 83 - 0.5
        }
        let seedVector = (0..<config.hiddenSize).map { index in
            Float((index &* 5 &+ 71) % 79) / 79 - 0.5
        }
        state.reset()
        for index in 0..<(config.slidingWindowSize - 1) {
            _ = try state.append(key: row(index), value: row(index + 5_000))
        }
        metal.recordsVisitTiming = true
        defer { metal.recordsVisitTiming = false }
        let profile = metal.visitProfile

        func visit(
            repeats: Int
        ) throws -> (device: Double, encode: Double, census: Int, output: [Float]) {
            metal.injectedDispatchRepeats = repeats
            defer { metal.injectedDispatchRepeats = 0 }
            metal.countsDispatches = true
            defer { metal.countsDispatches = false }
            metal.resetDispatchCensus()
            profile.reset()
            // The SHIPPING tail: the post-attention convolution and the MLP
            // front ride this buffer, so they are inside the window the profile
            // bills and must be in the arms.
            let output = try metal.attentionHalf(
                layer: layer, state: state,
                queryInput: queryInput, keyInput: keyInput, valueInput: valueInput,
                position: state.committedPositions, workspace: workspace,
                foldsPostAttentionConvolution: true,
                mlpFront: Inkling2MetalForward.Inkling2MLPFrontInputs(
                    seed: seedVector, stack: [seedVector], message: nil, appendsSeed: true
                ),
                profile: profile
            )
            let tail = profile.timing(.attentionTail)
            return (
                Double(tail.deviceNanoseconds) / 1_000_000,
                Double(tail.encodeNanoseconds) / 1_000_000,
                metal.dispatchCensus,
                output
            )
        }

        let repeats = [0, 8, 32, 128]
        var samples: [Int: [(device: Double, encode: Double, census: Int, output: [Float])]] = [:]
        var order = Array(repeats.indices)
        // One discarded pass per arm, then rotated rounds; every arm is paired
        // against the unarmed one INSIDE its round.
        for value in repeats { _ = try visit(repeats: value) }
        for _ in 0..<7 {
            for step in order {
                let value = repeats[step]
                samples[value, default: []].append(try visit(repeats: value))
            }
            order = Array(order.dropFirst()) + [order[0]]
        }
        guard let unarmed = samples[0] else { return XCTFail("no unarmed arm") }
        let stub = median(unarmed.map { $0.device })
        let stubEncode = median(unarmed.map { $0.encode })
        let dispatchesPerVisit = unarmed[0].census
        print(
            "\u{1F50E} [inkling2 dispatch] a windowed visit (this half, no mixture): "
                + "\(dispatchesPerVisit) dispatch(es), "
                + "\(String(format: "%.4f", stub)) ms of device and "
                + "\(String(format: "%.4f", stubEncode)) ms of encode"
        )
        var inVisit: [Int: Double] = [:]
        for value in repeats where value > 0 {
            guard let arm = samples[value] else { continue }
            // The seam issues exactly K dispatches and nothing else changes, so
            // the census is an exact check that the injection did what it says.
            XCTAssertEqual(
                arm[0].census, dispatchesPerVisit + value,
                "the census must track the injected repeats exactly"
            )
            let device = median(zip(arm, unarmed).map { ($0.device - $1.device) / Double(value) })
            let encode = median(zip(arm, unarmed).map { ($0.encode - $1.encode) / Double(value) })
            inVisit[value] = device
            print(
                "\u{1F50E} [inkling2 dispatch]   +\(value) inside the visit: "
                    + "\(String(format: "%.3f", device * 1_000)) us of DEVICE and "
                    + "\(String(format: "%.3f", encode * 1_000)) us of ENCODE a dispatch"
            )
            XCTAssertTrue(
                arm[0].output.allSatisfy { $0.isFinite },
                "+\(value): the visit went degenerate"
            )
        }
        for value in repeats {
            let trace = (samples[value] ?? []).map { String(format: "%.4f", $0.device) }
            print("\u{1F50E} [inkling2 dispatch]   trace +\(value): " + trace.joined(separator: " "))
        }

        // (3b) Inertness, with the rows held still. The timing arms above ROLL
        // one row each (which is what keeps the ring's allocation constant), so
        // their answers differ for a reason that has nothing to do with the
        // injection -- comparing them would have blamed the seam for the roll.
        // Here every arm re-seeds the same rows, so the only variable is K.
        func seededVisit(repeats: Int) throws -> [Float] {
            metal.injectedDispatchRepeats = repeats
            defer { metal.injectedDispatchRepeats = 0 }
            state.reset()
            for index in 0..<(config.slidingWindowSize - 1) {
                _ = try state.append(key: row(index), value: row(index + 5_000))
            }
            return try metal.attentionHalf(
                layer: layer, state: state,
                queryInput: queryInput, keyInput: keyInput, valueInput: valueInput,
                position: state.committedPositions, workspace: workspace,
                foldsPostAttentionConvolution: true,
                mlpFront: Inkling2MetalForward.Inkling2MLPFrontInputs(
                    seed: seedVector, stack: [seedVector], message: nil, appendsSeed: true
                )
            )
        }
        let stillUnarmed = try seededVisit(repeats: 0)
        XCTAssertTrue(
            stillUnarmed.allSatisfy { $0.isFinite }, "the seeded visit is degenerate"
        )
        for value in [8, 128] {
            let armed = try seededVisit(repeats: value)
            XCTAssertEqual(armed.count, stillUnarmed.count, "+\(value): shape moved")
            // Finiteness BEFORE the comparison: `Swift.max(0, .nan)` is 0, so a
            // max-built worst case swallows a NaN and reports a clean run.
            XCTAssertTrue(
                armed.allSatisfy { $0.isFinite }, "+\(value): the visit went degenerate"
            )
            let drift = zip(armed, stillUnarmed).map { abs($0 - $1) }.max() ?? 0
            XCTAssertEqual(
                drift, 0, "+\(value): an injected dispatch moved the answer"
            )
        }

        // (4) The whole visit, through the shipped visit path WITH the mixture
        // folded in: the dispatches the census counts here are what a position
        // actually issues, which is the count a fusion would be removing from.
        metal.injectedDispatchRepeats = 0
        metal.countsDispatches = true
        metal.resetDispatchCensus()
        profile.reset()
        harness.forward.reset()
        _ = try harness.forward.forwardToken(token: 0, position: 0)
        let positionDispatches = metal.dispatchCensus
        metal.countsDispatches = false
        let visits = max(profile.visits, 1)
        let experts = profile.experts
        print(
            "\u{1F50E} [inkling2 dispatch] one position: \(positionDispatches) dispatch(es) over "
                + "\(visits) visit(s) = "
                + "\(String(format: "%.1f", Double(positionDispatches) / Double(visits))) "
                + "a visit, \(experts) expert slice(s) inside them"
        )
        XCTAssertGreaterThan(experts, 0, "the mixture must ride this walk or the count is short")
        XCTAssertGreaterThan(
            Double(positionDispatches) / Double(visits), Double(dispatchesPerVisit),
            "the mixture adds dispatches to the visit this case counted"
        )

        // What the numbers mean, in the units the route asked for.
        let perVisit = Double(positionDispatches) / Double(visits)
        let marginal = inVisit[128] ?? (inVisit[32] ?? 0)
        let launchMs = perVisit * marginal
        print(
            "\u{1F50E} [inkling2 dispatch] at "
                + "\(String(format: "%.3f", marginal * 1_000)) us a dispatch inside a visit, "
                + "\(String(format: "%.1f", perVisit)) dispatches are "
                + "\(String(format: "%.3f", launchMs)) ms of a visit, "
                + "\(String(format: "%.2f", launchMs * 48)) ms of a 39.2 ms position "
                + "(\(String(format: "%.1f", 100 * launchMs * 48 / 39.2))%), against a fed "
                + "queue's \(String(format: "%.3f", fedDevice * 1_000)) us and a starved "
                + "queue's \(String(format: "%.3f", starvedPer * 1_000)) us"
        )
        XCTAssertGreaterThan(marginal, 0, "an injected dispatch must cost something")
    }

    // MARK: Fusing the mixture's route axis

    /// What fusing the mixture's route axis is worth to a whole position, and
    /// proof that it moved only the launches (slice 56).
    ///
    /// Slice 55 counted the dispatches: 49.7 a visit, 74% of them the expert
    /// mixture's four kernels times eight routes, and one launch inside a visit
    /// costs about a microsecond. So this is the fusion that count named: the
    /// route becomes the grid's y coordinate, four dispatches cover the whole
    /// mixture instead of thirty-two, and the per-route loop stays reachable as
    /// the arm it is measured against.
    ///
    /// Two claims are checked here rather than argued:
    ///
    ///   * the census falls by EXACTLY `4 * (topK - 1)` a visit -- fewer is a
    ///     route the fusion dropped, more is a launch it added somewhere else;
    ///   * the position's final normed row is BIT-identical between the arms.
    ///     The fusion is a shape change, so any drift at all is a bug, and a
    ///     full position is the widest test of that: 48 visits, 384 expert
    ///     slices and a residual path in between.
    ///
    /// The wall difference is measured in rotated PAIRS inside a round, never
    /// arm-first: the GPU ramps its clock over the first tens of milliseconds
    /// and a first pass here is several percent fast for being first (slice 53).
    ///
    /// Opt-in (`touch /tmp/dynamoe_inkling2_route_fusion`), `-O` only.
    func testWhatFusingTheMixtureRoutesIsWorthToAPosition() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_route_fusion"),
            "opt-in: touch /tmp/dynamoe_inkling2_route_fusion (the route-fusion measurement)"
        )
        let harness = try harness()
        let config = harness.config
        let metal = harness.metal
        let workspace = harness.workspace
        let arenaLine = try inkling2InstallExpertArenas(
            executor: metal, weights: metal.weights, summary: harness.summary,
            snapshot: try snapshot(), config: config, catalog: metal.weights.catalog,
            positions: 8
        )
        print("\u{1F50E} [inkling2 fusion] arena: " + arenaLine)
        print(
            "\u{1F50E} [inkling2 fusion] the seam's default is "
                + "\(metal.fusesMixtureRoutes) (the dipstick, not the claim)"
        )
        XCTAssertGreaterThan(config.numExpertsPerToken, 1, "a fusion needs a route axis")

        // Count the visits a position runs, so the expected launch saving is
        // derived rather than assumed.
        var visits = 0
        let forward = harness.forward
        let originalRunner = forward.visitRunner
        forward.visitRunner = { layer, pass, hidden, blockStates, messages, position in
            visits += 1
            guard let runner = originalRunner else {
                throw Inkling2ForwardError.unsupported("no visit runner")
            }
            return try runner(layer, pass, hidden, &blockStates, messages, position)
        }
        defer { forward.visitRunner = originalRunner }

        let steps = max(1, config.numExpertsPerToken - 1) * 4
        var arm: [Bool: [(millis: Double, census: Int, output: [Float], visits: Int)]] = [:]
        func run(fused: Bool) throws -> (millis: Double, census: Int, output: [Float], visits: Int) {
            metal.fusesMixtureRoutes = fused
            defer { metal.fusesMixtureRoutes = true }
            forward.reset()
            metal.resetDispatchCensus()
            metal.countsDispatches = true
            visits = 0
            let began = CFAbsoluteTimeGetCurrent()
            let output = try forward.forwardToken(token: 0, position: 0)
            let seconds = CFAbsoluteTimeGetCurrent() - began
            metal.countsDispatches = false
            return (seconds * 1_000, metal.dispatchCensus, output, visits)
        }

        // One discarded pass per arm: the first position of a process pays ring
        // allocation and page faults that belong to neither form.
        _ = try run(fused: false)
        _ = try run(fused: true)

        var order = [false, true]
        for _ in 0..<8 {
            for fused in order { arm[fused, default: []].append(try run(fused: fused)) }
            order = [order[1], order[0]]
        }
        guard let off = arm[false], let on = arm[true],
              off.count == on.count, !off.isEmpty else {
            return XCTFail("an arm recorded nothing")
        }

        // Determinism and shape before anything is compared: a max-built worst
        // case swallows a NaN and reports a clean run (slice 54's own bug).
        let offOutput = off[0].output
        XCTAssertFalse(offOutput.isEmpty, "the position produced nothing")
        XCTAssertTrue(
            offOutput.allSatisfy { $0.isFinite } && on.allSatisfy { $0.output.allSatisfy { $0.isFinite } },
            "a position went degenerate before it was compared"
        )
        let oneVisits = off[0].visits
        XCTAssertEqual(oneVisits, on[0].visits, "the arms ran different visits")
        XCTAssertGreaterThan(oneVisits, 0, "no visit ran")
        // EXACT: the fusion removes `4 * (topK - 1)` launches a visit and adds
        // none, so a count that is merely close is a bug either way.
        let expected = (off[0].census - on[0].census)
        XCTAssertEqual(
            expected, steps * oneVisits,
            "the fusion must remove exactly \(steps) launches a visit"
        )
        for (index, other) in on.enumerated() {
            XCTAssertEqual(
                other.census, on[0].census, "the fused census moved between rounds"
            )
            XCTAssertEqual(
                off[index].census, off[0].census, "the per-route census moved between rounds"
            )
            XCTAssertEqual(other.output.count, offOutput.count, "the position's shape moved")
            let drift = zip(other.output, offOutput).map { abs($0 - $1) }.max() ?? 0
            XCTAssertEqual(
                drift, 0,
                "round \(index): the fused form is not the per-route form's bits"
            )
            let offDrift = zip(off[index].output, offOutput).map { abs($0 - $1) }.max() ?? 0
            XCTAssertEqual(offDrift, 0, "round \(index): the per-route arm is not deterministic")
        }

        func median(_ values: [Double]) -> Double {
            let sorted = values.sorted()
            return sorted.isEmpty ? 0 : sorted[sorted.count / 2]
        }
        // A saving is `per-route - fused`: the per-route arm is the baseline,
        // so a negative difference would mean the fusion LOST.
        let paired = zip(off, on).map { $0.millis - $1.millis }
        let saved = median(paired)
        let offMedian = median(off.map { $0.millis })
        let onMedian = median(on.map { $0.millis })
        print(
            "\u{1F50E} [inkling2 fusion] per-route "
                + "\(String(format: "%.3f", offMedian)) ms, fused "
                + "\(String(format: "%.3f", onMedian)) ms per position; paired saving "
                + "\(String(format: "%.3f", saved)) ms "
                + "(\(String(format: "%.2f", 100 * saved / max(offMedian, 1e-9)))%)"
        )
        print(
            "\u{1F50E} [inkling2 fusion] \(off[0].census) -> \(on[0].census) dispatch(es) "
                + "over \(oneVisits) visit(s): \(expected) removed = "
                + "\(steps) x \(oneVisits)"
        )
        let traces = zip(off, on).map {
            String(format: "%.3f/%.3f", $0.millis, $1.millis)
        }
        print("\u{1F50E} [inkling2 fusion] paired trace (per-route/fused): " + traces.joined(separator: " "))
        XCTAssertGreaterThan(saved, 0, "the fusion is not worth a position")
    }

    // MARK: The cold/warm arena comparison



    /// Does a bounded resident expert set pay on the published checkpoint?
    ///
    /// The pipeline streams ~1.75 GB of routed expert banks per position
    /// (384 expert slices), and on a 16 GB machine the expert banks do not fit
    /// the page cache beside the model, so the mmap path is re-reading them from
    /// SSD. A resident arena trades RAM for those reads: a hit costs a slot
    /// lookup, a miss costs the same `pread` the mmap path pays as page faults
    /// plus a `memcpy` into the slot.
    ///
    /// `-O` only, and opt-in (`touch /tmp/dynamoe_inkling2_arena`), because it
    /// reads gigabytes of banks per position. It REPORTS the comparison and
    /// asserts only that its own numbers are not lies: the arena arm filled and
    /// hit slots, and its logits are not degenerate. Fidelity is pinned where it
    /// can be exact -- `testAPublishedBankFillsItsSlotWithTheBanksOwnBytes`
    /// compares the slot against the HOST rule.
    func testTheExpertArenaColdWarmComparisonOnThePublishedCheckpoint() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_arena"),
            "opt-in arena measurement; touch /tmp/dynamoe_inkling2_arena to run"
        )
        let harness = try harness()
        let config = harness.config
        let metal = harness.metal

        // The geometry is the checkpoint's own: every stride is taken from the
        // stored bank shapes, so the slot is exactly the four ranges the mixture
        // reads out of the mmap.
        let gateUp = try metal.weights.expertBank(.expertW13, layer: 0, expert: 0)
        let down = try metal.weights.expertBank(.expertW2, layer: 0, expert: 0)
        let geometry = try XCTUnwrap(Inkling2ExpertSlotGeometry.make(
            gateUpRows: 2 * config.moeIntermediateSize,
            gateUpRowStride: gateUp.rowStride,
            gateUpScaleRowStride: gateUp.scaleRowStride,
            downRows: config.hiddenSize,
            downRowStride: down.rowStride,
            downScaleRowStride: down.scaleRowStride
        ))
        print(
            "🔎 [inkling2 arena] one NVFP4 slot is "
                + "\(String(format: "%.2f", Double(geometry.slotBytes) / 1_048_576)) MB"
        )

        /// One position from a RESET sequence: the logits, the wall, and the
        /// mixture's own wall per visit.
        ///
        /// The arena arm installs the arenas a TURN installs -- one per packed
        /// layout, sized by the memory plan -- through the app's own helper, so
        /// this measures the path that ships rather than a one-layout stand-in.
        /// It is priced at this harness's eight staged positions, which is the
        /// WORKING SET (352 + 32 slots); a turn prices its plan at the context it
        /// provisions and so installs far less -- [159, 8] on this machine, which
        /// `testWhatTheArenasLastSlotsCostAndWhatChargingThemWouldCostTheContext`
        /// measures against the floor.
        func position(
            _ index: Int, arena: Bool
        ) throws -> (logits: [Float], ms: Double, mixtureMs: Double, stats: Inkling2ArenaCounters?) {
            if arena {
                if metal.expertArenas.isEmpty {
                    let line = try inkling2InstallExpertArenas(
                        executor: metal, weights: metal.weights, summary: harness.summary,
                        snapshot: try snapshot(), config: config, catalog: metal.weights.catalog,
                        positions: 8
                    )
                    print("🔎 [inkling2 arena] arenas:\(line)")
                }
            } else {
                metal.removeExpertArena()
            }
            harness.forward.reset()
            // The walk appends the NEXT position and refuses any other, so a fresh
            // sequence reaches `index` by running the ones before it. Those fill the
            // arena, which the printed hit rate shows -- a jump was simply refused.
            for warm in 0..<index { _ = try harness.forward.forwardToken(token: 0, position: warm) }
            metal.recordsVisitTiming = true
            metal.visitProfile.reset()
            let start = CFAbsoluteTimeGetCurrent()
            let logits = try harness.forward.forwardToken(token: 0, position: index)
            let ms = (CFAbsoluteTimeGetCurrent() - start) * 1_000
            let visits = max(1, metal.visitProfile.visits)
            let mixture = Double(metal.visitProfile.timing(.expertMixture).wallNanoseconds)
                / Double(visits) / 1_000_000
            let stats = metal.expertArenas.isEmpty
                ? nil
                : Inkling2ArenaCounters.merged(metal.expertArenas.map { $0.arena.statistics })
            return (logits, ms, mixture, stats)
        }
        // Whether the mmap arm can run at all here. A mixture binds the layer's
        // fused bank and its scales as two WHOLE segment buffers; past what the
        // device will wire that dispatch returns zeros with no error, so the
        // guard refuses it by name and the arm becomes a refusal to record
        // rather than a wall to time.
        let layerZero = try metal.weights.expertBank(.expertW13, layer: 0, expert: 0)
        let layerZeroDown = try metal.weights.expertBank(.expertW2, layer: 0, expert: 0)
        var mmapBinding = Inkling2MixtureBinding()
        mmapBinding.add(layerZero.buffer, label: "the w13 bank of layer 0")
        mmapBinding.add(layerZero.scaleBuffer, label: "the w13 scales of layer 0")
        mmapBinding.add(layerZeroDown.buffer, label: "the w2 bank of layer 0")
        mmapBinding.add(layerZeroDown.scaleBuffer, label: "the w2 scales of layer 0")
        let mmapRuns = mmapBinding.bytes <= metal.mixtureBindingBudget
        print(
            "🔎 [inkling2 arena] the mmap mixture binds "
                + "\(Inkling2MixtureBinding.describe(mmapBinding.bytes)) against a "
                + "\(Inkling2MixtureBinding.describe(metal.mixtureBindingBudget)) budget: "
                + (mmapRuns ? "it can run" : "it is refused by name")
        )

        // The arm order FLIPS every round: a first pass is slow for being cold
        // (the page cache holds none of the banks) and a later one is fast for
        // being warm, so a fixed order would decide the comparison by itself.
        var mmapWalls: [Double] = []
        var arenaWalls: [Double] = []
        var mmapRefusals = 0
        for (round, useArena) in [false, true, true, false].enumerated() {
            if !useArena && !mmapRuns {
                XCTAssertThrowsError(try position(round, arena: false)) { error in
                    XCTAssertTrue("\(error)".contains("returns zeros"), "\(error)")
                }
                mmapRefusals += 1
                print(
                    "🔎 [inkling2 arena] round \(round) (mmap): refused by name -- the layer's "
                        + "two bank segments are past what this device will wire"
                )
                continue
            }
            let measured = try position(round, arena: useArena)
            var line = "🔎 [inkling2 arena] round \(round) (\(useArena ? "arena" : "mmap")): "
                + "\(String(format: "%.1f", measured.ms)) ms, "
                + "mixture \(String(format: "%.2f", measured.mixtureMs)) ms/visit"
            if let stats = measured.stats {
                line += String(
                    format: ", %d hit(s) / %d miss(es) / %d eviction(s), %.2f GB read in %.0f ms (%.1f%% hit)",
                    stats.hits, stats.misses, stats.evictions,
                    Double(stats.bytesRead) / 1_073_741_824,
                    Double(stats.preadNanoseconds) / 1_000_000, 100 * stats.hitRate
                )
                arenaWalls.append(measured.ms)
            } else {
                mmapWalls.append(measured.ms)
            }
            print(line)
        }
        XCTAssertFalse(arenaWalls.isEmpty, "no arena arm ran")
        if mmapRuns {
            XCTAssertEqual(mmapWalls.count, 2)
            print(
                "🔎 [inkling2 arena] median: mmap "
                    + "\(String(format: "%.1f", mmapWalls.sorted()[mmapWalls.count / 2])) ms, arena "
                    + "\(String(format: "%.1f", arenaWalls.sorted()[arenaWalls.count / 2])) ms"
            )
        } else {
            XCTAssertEqual(mmapRefusals, 2, "both mmap rounds must have been refused")
            print(
                "🔎 [inkling2 arena] median: arena "
                    + "\(String(format: "%.1f", arenaWalls.sorted()[arenaWalls.count / 2])) ms "
                    + "per position, with no mmap arm to compare against on this device"
            )
        }

        // Correctness, on a POSITION both arms can share when they both exist:
        // the same token at the same index, after the timed rounds have warmed
        // the page cache.
        var streamedLogits: [Float]?
        if mmapRuns {
            streamedLogits = try position(4, arena: false).logits
        }
        let resident = try position(4, arena: true)
        let shippedCapacities = metal.expertArenas.map { $0.arena.capacity }
        metal.removeExpertArena()
        XCTAssertEqual(resident.logits.count, config.unpaddedVocabSize)
        // The two arms are REPORTED, not required to agree: on this machine the
        // mmap arm is the suspect one (the mixture binds the layer's two 9+ GB
        // bank segments at once, and that binding returns zeros here while each
        // bank alone reads correctly -- see `testAPublishedBankFillsItsSlotWith
        // TheBanksOwnBytes`, which pins the arena path against the HOST rule).
        // An equality assertion here would therefore be asserting that the
        // arena reproduces the broken arm.
        if let streamedLogits {
            let scale = streamedLogits.reduce(Float(0)) { max($0, abs($1)) }
            let delta = zip(streamedLogits, resident.logits)
                .reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
            print(
                "🔎 [inkling2 arena] arena logits vs mmap: "
                    + "\(scale > 0 ? delta / scale : delta) relative, worst element"
            )
        }
        // What IS required: the arena arm is not degenerate (it read real expert
        // bytes through its slots), and its mixture contributed.
        let spread = (resident.logits.max() ?? 0) - (resident.logits.min() ?? 0)
        XCTAssertGreaterThan(spread, 1, "the arena arm's logits collapsed")
        XCTAssertGreaterThan(resident.logits.reduce(Float(0)) { max($0, abs($1)) }, 1)

        // The capacity seam, exercised END TO END rather than only through its
        // pure function: `dynamoe_inkling2_arena_slots` must change what a turn
        // installs, and the install must say so.
        //
        // It is set IN PROCESS here, not with `defaults write`, because the test
        // bundle is not the app: its `UserDefaults.standard` is the test
        // runner's own domain, while the app's is its sandbox container
        // (`~/Library/Containers/DRP.DynaMoE/Data/Library/Preferences`). A
        // `defaults write DRP.DynaMoE` reaches the APP and not this process,
        // which is worth knowing before a measurement is blamed on the seam.
        let overrideSlots = (shippedCapacities.max() ?? 0) * 2
        XCTAssertGreaterThan(overrideSlots, 0, "no shipped arena to double")
        let overrideKey = Inkling2ArenaCapacity.overrideDefaultsKey
        let previousOverride = UserDefaults.standard.object(forKey: overrideKey)
        UserDefaults.standard.set(overrideSlots, forKey: overrideKey)
        addTeardownBlock {
            if let previousOverride {
                UserDefaults.standard.set(previousOverride, forKey: overrideKey)
            } else {
                UserDefaults.standard.removeObject(forKey: overrideKey)
            }
        }
        metal.removeExpertArena()
        let overrideLine = try inkling2InstallExpertArenas(
            executor: metal, weights: metal.weights, summary: harness.summary,
            snapshot: try snapshot(), config: config, catalog: metal.weights.catalog,
            positions: 8
        )
        let overrideCapacities = metal.expertArenas.map { $0.arena.capacity }
        print(
            "🔎 [inkling2 arena] override \(overrideSlots) slot(s): shipped "
                + "\(shippedCapacities) -> \(overrideCapacities)"
        )
        XCTAssertTrue(
            overrideLine.contains("[override \(overrideSlots)]"), overrideLine
        )
        XCTAssertGreaterThan(
            overrideCapacities.max() ?? 0, shippedCapacities.max() ?? 0,
            "the override did not change what was installed"
        )
        // What doubling the residency costs, on the same cold position the
        // rounds above timed: the number to compare with the 1.71 GB baseline.
        harness.forward.reset()
        // Same reason as the helpers above: a fresh sequence can only run the
        // next position, so position 5 arrives after 0-4. The arena is warm
        // from them, which the printed hit rate shows.
        for warm in 0..<5 { _ = try harness.forward.forwardToken(token: 0, position: warm) }
        metal.visitProfile.reset()
        let overrideStart = CFAbsoluteTimeGetCurrent()
        let overrideResident = try harness.forward.forwardToken(token: 0, position: 5)
        let overrideMs = (CFAbsoluteTimeGetCurrent() - overrideStart) * 1_000
        let overrideVisits = max(1, metal.visitProfile.visits)
        let overrideMixtureMs = Double(
            metal.visitProfile.timing(.expertMixture).wallNanoseconds
        ) / Double(overrideVisits) / 1_000_000
        let overrideStats = Inkling2ArenaCounters.merged(metal.expertArenas.map { $0.arena.statistics })
        metal.removeExpertArena()
        XCTAssertEqual(overrideResident.count, config.unpaddedVocabSize)
        XCTAssertGreaterThan(overrideResident.reduce(Float(0)) { max($0, abs($1)) }, 1)
        print(
            "🔎 [inkling2 arena] override arm: \(String(format: "%.1f", overrideMs)) ms, mixture "
                + "\(String(format: "%.2f", overrideMixtureMs)) ms/visit, "
                + "\(overrideStats.hits) hit(s) / \(overrideStats.misses) miss(es) / "
                + "\(overrideStats.evictions) eviction(s), "
                + String(format: "%.2f", Double(overrideStats.bytesRead) / 1_073_741_824)
                + " GB read (" + String(format: "%.1f%%", 100 * overrideStats.hitRate) + " hit)"
        )
    }

    /// What the arena's last slots are worth, and what charging its bytes against
    /// the KV budget would cost the context.
    ///
    /// The arena is NOT a term in `affordableContextLength`: the plan charges the
    /// KV rows, the rings, the dense weights and the loop messages, and the arena
    /// is allocated afterwards out of the same machine. The support plan carried
    /// that as an unmeasured risk -- a wired arena on a machine whose KV provision
    /// was priced as if the arena were free.
    ///
    /// Two numbers decide the policy, and both are measured rather than argued.
    /// First, the FLOOR: the same position with `numExpertsPerToken` slots per
    /// layout -- the smallest arena that cannot alias -- against the arena a turn
    /// actually installs. Second, the positions the arena's bytes would cost if
    /// they were charged, which the plan's own arithmetic answers exactly.
    ///
    /// The arena is installed at the context a TURN provisions, not at this
    /// test's staging size. The plan's cache term is what shrinks the arena from
    /// one position's working set to the budget's share, so installing at
    /// `positions: 8` measures a configuration no turn runs: it reports 352 + 32
    /// slots (1.71 GB) where a turn installs 159 + 8 (0.72 GB).
    ///
    /// The fidelity claim is CHECKED, not reported. An arena is a cache, so every
    /// arm must answer the shipped arm's logits exactly; a difference there would
    /// mean residency changed the arithmetic, which is the aliasing bug wearing a
    /// different mask.
    func testWhatTheArenasLastSlotsCostAndWhatChargingThemWouldCostTheContext() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_arena"),
            "opt-in arena measurement; touch /tmp/dynamoe_inkling2_arena to run"
        )
        let harness = try harness()
        let config = harness.config
        let metal = harness.metal
        let catalog = metal.weights.catalog
        let physicalGB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824
        let key = Inkling2ArenaCapacity.overrideDefaultsKey
        let previousOverride = UserDefaults.standard.object(forKey: key)
        addTeardownBlock {
            metal.removeExpertArena()
            if let previousOverride {
                UserDefaults.standard.set(previousOverride, forKey: key)
            } else {
                UserDefaults.standard.removeObject(forKey: key)
            }
        }

        /// The plan a turn prices its KV cache from, and the context it
        /// provisions: the checkpoint's declared maximum against the engine's own
        /// budget function, exactly as the launch path computes it.
        func proposal(
            _ storage: Inkling2KVStorage, _ mode: MemoryBudgetMode
        ) -> (plan: Inkling2MemoryPlan, budgetGB: Double, positions: Int) {
            let plan = Inkling2MemoryPlan.make(
                config: config, catalog: catalog,
                contextLength: config.maxPositionEmbeddings,
                kvElementBytes: storage.bytesPerElement
            )
            let denseGB = Double(plan.denseWeightBytes) / 1_073_741_824
            let budgetGB = KVCacheProvisioning.budgetGB(
                physicalGB: physicalGB, modelFootprintGB: denseGB,
                budgetMode: mode, residentFootprintGB: denseGB
            )
            return (plan, budgetGB, plan.affordableContextLength(budgetGB: budgetGB))
        }
        let turn = proposal(.float32, .unrestricted)
        print(
            "🔎 [inkling2 arena] a turn provisions \(turn.positions) position(s) at FP32 KV "
                + "(budget \(String(format: "%.2f", turn.budgetGB)) GB); the arena is installed at "
                + "that plan, as the engine installs it"
        )

        /// The arenas a turn installs, at `slots` per layout or at the shipped rule
        /// when nil: their capacities and their total wired bytes.
        func install(_ slots: Int?) throws -> (capacities: [Int], bytes: Int) {
            if let slots {
                UserDefaults.standard.set(slots, forKey: key)
            } else {
                UserDefaults.standard.removeObject(forKey: key)
            }
            metal.removeExpertArena()
            let line = try inkling2InstallExpertArenas(
                executor: metal, weights: metal.weights, summary: harness.summary,
                snapshot: try snapshot(), config: config, catalog: metal.weights.catalog,
                positions: turn.positions
            )
            if let slots { XCTAssertTrue(line.contains("[override \(slots)]"), line) }
            let arenas = metal.expertArenas
            return (
                arenas.map { $0.arena.capacity },
                arenas.reduce(0) { $0 + $1.arena.capacity * $1.arena.geometry.slotBytes }
            )
        }

        /// One position from a reset sequence, with the mixture's own wall.
        func position(
            _ index: Int
        ) throws -> (logits: [Float], ms: Double, mixtureMs: Double, stats: Inkling2ArenaCounters) {
            harness.forward.reset()
            // The walk appends the NEXT position and refuses any other, so a fresh
            // sequence reaches `index` by running the ones before it. Those fill the
            // arena, which the printed hit rate shows -- a jump was simply refused.
            for warm in 0..<index { _ = try harness.forward.forwardToken(token: 0, position: warm) }
            metal.recordsVisitTiming = true
            metal.visitProfile.reset()
            let start = CFAbsoluteTimeGetCurrent()
            let logits = try harness.forward.forwardToken(token: 0, position: index)
            let ms = (CFAbsoluteTimeGetCurrent() - start) * 1_000
            let visits = max(1, metal.visitProfile.visits)
            let mixture = Double(metal.visitProfile.timing(.expertMixture).wallNanoseconds)
                / Double(visits) / 1_000_000
            let stats = Inkling2ArenaCounters.merged(metal.expertArenas.map { $0.arena.statistics })
            return (logits, ms, mixture, stats)
        }
        func report(_ label: String, _ measured: (logits: [Float], ms: Double, mixtureMs: Double, stats: Inkling2ArenaCounters)) {
            print(
                "🔎 [inkling2 arena] \(label): \(String(format: "%.1f", measured.ms)) ms, mixture "
                    + String(format: "%.2f", measured.mixtureMs) + " ms/visit, "
                    + "\(measured.stats.hits) hit(s) / \(measured.stats.misses) miss(es) / "
                    + "\(measured.stats.evictions) eviction(s), "
                    + String(format: "%.2f", Double(measured.stats.bytesRead) / 1_073_741_824)
                    + " GB read (" + String(format: "%.1f%%", 100 * measured.stats.hitRate) + " hit), "
                    + String(format: "%.0f", Double(measured.stats.preadNanoseconds) / 1_000_000)
                    + " ms in pread at "
                    + String(format: "%.1f", Double(measured.stats.bytesRead)
                        / max(Double(measured.stats.preadNanoseconds), 1))
                    + " GB/s"
            )
        }

        // Interleaved, and each round reinstalls its arm before running the same
        // cold position, so neither the round's order nor a previous round's slot
        // contents can decide the comparison. Four rounds, because the first one
        // of a pair is also cold for the PAGE CACHE.
        let floorSlots = config.numExpertsPerToken
        typealias Measurement = (logits: [Float], ms: Double, mixtureMs: Double, stats: Inkling2ArenaCounters)
        var shippedArm: (capacities: [Int], bytes: Int)?
        var floorArm: (capacities: [Int], bytes: Int)?
        var shippedSamples: [Measurement] = []
        var floorSamples: [Measurement] = []
        for round in 0..<4 {
            let useShipped = round % 2 == 0
            let arm = try install(useShipped ? nil : floorSlots)
            if let known = useShipped ? shippedArm : floorArm {
                XCTAssertEqual(arm.capacities, known.capacities, "the install is not deterministic")
            }
            if useShipped { shippedArm = arm } else { floorArm = arm }
            let measured = try position(4)
            report(
                "round \(round), \(useShipped ? "shipped" : "floor") \(arm.capacities) "
                    + "[\(String(format: "%.2f", Double(arm.bytes) / 1_073_741_824)) GB]",
                measured
            )
            if useShipped { shippedSamples.append(measured) } else { floorSamples.append(measured) }
        }
        let shipped = try XCTUnwrap(shippedArm)
        let floored = try XCTUnwrap(floorArm)
        XCTAssertEqual(
            floored.capacities, Array(repeating: floorSlots, count: floored.capacities.count),
            "the floor is one routing width per layout, got \(floored.capacities)"
        )
        XCTAssertLessThan(floored.bytes, shipped.bytes)
        for capacity in shipped.capacities {
            XCTAssertGreaterThanOrEqual(
                capacity, floorSlots, "an arena under one routing width aliases its slots"
            )
        }
        // A cache cannot change what a position computes: every arm staged the
        // same shard bytes through the same kernels, so every answer is the same.
        let answers = (shippedSamples + floorSamples).map(\.logits)
        for answer in answers.dropFirst() {
            XCTAssertEqual(answer, answers[0], "the arena's capacity changed a logit")
        }
        XCTAssertGreaterThan(
            (answers[0].max() ?? 0) - (answers[0].min() ?? 0), 1, "the logits collapsed"
        )
        let shippedBest = shippedSamples.map(\.ms).min() ?? 0
        let floorBest = floorSamples.map(\.ms).min() ?? 0
        print(
            "🔎 [inkling2 arena] best of \(shippedSamples.count): shipped "
                + "\(String(format: "%.1f", shippedBest)) ms ("
                + String(format: "%.2f", Double(shipped.bytes) / 1_073_741_824) + " GB), floor "
                + "\(String(format: "%.1f", floorBest)) ms ("
                + String(format: "%.2f", Double(floored.bytes) / 1_073_741_824) + " GB); the floor is "
                + String(format: "%.2fx", shippedBest / max(floorBest, 1)) + " the shipped wall"
        )

        // What the arena's bytes WOULD cost the context if they were charged: the
        // engine's own budget function, the plan's own per-position price, and the
        // arena's measured wired bytes taken off the same budget. The arena size is
        // the one this machine installs at the FP32 unrestricted provision; a
        // longer provision would install a SMALLER arena, because the cache term
        // comes off the same fraction of RAM.
        for storage in [Inkling2KVStorage.float32, Inkling2KVStorage.int8] {
            for mode in [MemoryBudgetMode.balanced16GB, MemoryBudgetMode.unrestricted] {
                let row = proposal(storage, mode)
                let unpacked = row.positions
                let withShipped = row.plan.affordableContextLength(
                    budgetGB: row.budgetGB - Double(shipped.bytes) / 1_073_741_824
                )
                let withFloor = row.plan.affordableContextLength(
                    budgetGB: row.budgetGB - Double(floored.bytes) / 1_073_741_824
                )
                print(
                    "🔎 [inkling2 arena] \(storage.rawValue) KV, \(mode.rawValue): budget "
                        + String(format: "%.2f", row.budgetGB) + " GB, arena "
                        + String(format: "%.3f", Double(shipped.bytes) / 1_073_741_824) + " / "
                        + String(format: "%.3f", Double(floored.bytes) / 1_073_741_824)
                        + " GB -> positions \(unpacked) unchallenged, \(withShipped) if the shipped "
                        + "arena is charged (\(withShipped - unpacked), "
                        + String(format: "%.1f%%", 100 * Double(withShipped - unpacked) / Double(max(unpacked, 1)))
                        + "), \(withFloor) at the floor (\(withFloor - unpacked))"
                )
                // Charging the arena can only cost positions, and the floor's
                // smaller bill costs fewer of them. Both are the plan's own
                // arithmetic, so neither may go the other way.
                XCTAssertLessThanOrEqual(withShipped, unpacked)
                XCTAssertGreaterThanOrEqual(withFloor, withShipped)
                XCTAssertGreaterThan(withFloor, 0)
            }
        }
    }

    /// The same two arms where a TURN actually runs: the harness allocates the KV
    /// cache and the device staging the launch path builds, so the arena competes
    /// with the page cache at the footprint a turn makes it compete at. The
    /// comparison above stages eight positions and a prompt of a few rows, so
    /// every expert bank stays cached and the two arms differ only by their own
    /// wired bytes.
    ///
    /// The shipped capacity was chosen on a measurement, so replacing it has to be
    /// decided on one too -- and neither arm wins repeatably in either case, which
    /// is itself the answer: the capacity is performance-neutral and the reads it
    /// saves are about the bytes it costs.
    func testWhatTheArenaFloorIsWorthAtTheTurnsOwnFootprint() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_arena"),
            "opt-in arena measurement; touch /tmp/dynamoe_inkling2_arena to run"
        )
        // The provision comes first, from the checkpoint's own config and catalog,
        // because the harness has to be built AT it: a harness built small and
        // handed a big plan would measure an arena beside a staging buffer no turn
        // allocates.
        let directory = try snapshot()
        let config = try Inkling2Config.decode(
            contentsOf: directory.appendingPathComponent("config.json")
        )
        let probe = try DynaMoeEngine(filePath: directory.path)
        let probeSummary = try inkling2MetalReadySummary(try probe.getSummary())
        let catalog = Inkling2WeightCatalog(
            mainFile: probeSummary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let physicalGB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824
        let declared = Inkling2MemoryPlan.make(
            config: config, catalog: catalog,
            contextLength: config.maxPositionEmbeddings, kvElementBytes: 4
        )
        let denseGB = Double(declared.denseWeightBytes) / 1_073_741_824
        let budgetGB = KVCacheProvisioning.budgetGB(
            physicalGB: physicalGB, modelFootprintGB: denseGB,
            budgetMode: .unrestricted, residentFootprintGB: denseGB
        )
        let provision = declared.affordableContextLength(budgetGB: budgetGB)
        print(
            "🔎 [inkling2 arena] turn footprint: \(provision) position(s) staged at FP32, budget "
                + String(format: "%.2f", budgetGB) + " GB, staging "
                + String(format: "%.2f", Double(provision * declared.kvStagingBytesPerPosition) / 1_073_741_824)
                + " GB per buffer pair"
        )

        let harness = try harness(stagedPositions: provision)
        let metal = harness.metal
        let key = Inkling2ArenaCapacity.overrideDefaultsKey
        let previousOverride = UserDefaults.standard.object(forKey: key)
        addTeardownBlock {
            metal.removeExpertArena()
            if let previousOverride {
                UserDefaults.standard.set(previousOverride, forKey: key)
            } else {
                UserDefaults.standard.removeObject(forKey: key)
            }
        }
        func install(_ slots: Int?) throws -> (capacities: [Int], bytes: Int) {
            if let slots {
                UserDefaults.standard.set(slots, forKey: key)
            } else {
                UserDefaults.standard.removeObject(forKey: key)
            }
            metal.removeExpertArena()
            let line = try inkling2InstallExpertArenas(
                executor: metal, weights: metal.weights, summary: harness.summary,
                snapshot: directory, config: config, catalog: metal.weights.catalog,
                positions: provision
            )
            if let slots { XCTAssertTrue(line.contains("[override \(slots)]"), line) }
            let arenas = metal.expertArenas
            return (
                arenas.map { $0.arena.capacity },
                arenas.reduce(0) { $0 + $1.arena.capacity * $1.arena.geometry.slotBytes }
            )
        }
        func position(
            _ index: Int
        ) throws -> (logits: [Float], ms: Double, mixtureMs: Double, stats: Inkling2ArenaCounters) {
            harness.forward.reset()
            // The walk appends the NEXT position and refuses any other, so a fresh
            // sequence reaches `index` by running the ones before it. Those fill the
            // arena, which the printed hit rate shows -- a jump was simply refused.
            for warm in 0..<index { _ = try harness.forward.forwardToken(token: 0, position: warm) }
            metal.recordsVisitTiming = true
            metal.visitProfile.reset()
            let start = CFAbsoluteTimeGetCurrent()
            let logits = try harness.forward.forwardToken(token: 0, position: index)
            let ms = (CFAbsoluteTimeGetCurrent() - start) * 1_000
            let visits = max(1, metal.visitProfile.visits)
            let mixture = Double(metal.visitProfile.timing(.expertMixture).wallNanoseconds)
                / Double(visits) / 1_000_000
            let stats = Inkling2ArenaCounters.merged(metal.expertArenas.map { $0.arena.statistics })
            return (logits, ms, mixture, stats)
        }

        let floorSlots = config.numExpertsPerToken
        typealias Measurement = (logits: [Float], ms: Double, mixtureMs: Double, stats: Inkling2ArenaCounters)
        var shippedArm: (capacities: [Int], bytes: Int)?
        var floorArm: (capacities: [Int], bytes: Int)?
        var shippedSamples: [Measurement] = []
        var floorSamples: [Measurement] = []
        for round in 0..<4 {
            let useShipped = round % 2 == 0
            let arm = try install(useShipped ? nil : floorSlots)
            if let known = useShipped ? shippedArm : floorArm {
                XCTAssertEqual(arm.capacities, known.capacities, "the install is not deterministic")
            }
            if useShipped { shippedArm = arm } else { floorArm = arm }
            let measured = try position(4)
            print(
                "🔎 [inkling2 arena] turn footprint round \(round), "
                    + "\(useShipped ? "shipped" : "floor") \(arm.capacities) "
                    + "[\(String(format: "%.2f", Double(arm.bytes) / 1_073_741_824)) GB]: "
                    + "\(String(format: "%.1f", measured.ms)) ms, mixture "
                    + String(format: "%.2f", measured.mixtureMs) + " ms/visit, "
                    + "\(measured.stats.hits) hit(s) / \(measured.stats.misses) miss(es) / "
                    + "\(measured.stats.evictions) eviction(s), "
                    + String(format: "%.2f", Double(measured.stats.bytesRead) / 1_073_741_824)
                    + " GB read (" + String(format: "%.1f%%", 100 * measured.stats.hitRate) + " hit), "
                    + String(format: "%.0f", Double(measured.stats.preadNanoseconds) / 1_000_000)
                    + " ms in pread at "
                    + String(format: "%.1f", Double(measured.stats.bytesRead)
                        / max(Double(measured.stats.preadNanoseconds), 1))
                    + " GB/s"
            )
            if useShipped { shippedSamples.append(measured) } else { floorSamples.append(measured) }
        }
        let shipped = try XCTUnwrap(shippedArm)
        let floored = try XCTUnwrap(floorArm)
        XCTAssertEqual(
            floored.capacities, Array(repeating: floorSlots, count: floored.capacities.count),
            "the floor is one routing width per layout, got \(floored.capacities)"
        )
        for capacity in shipped.capacities {
            XCTAssertGreaterThanOrEqual(capacity, floorSlots)
        }
        // The same reason as above: a cache cannot change what a position computes.
        let answers = (shippedSamples + floorSamples).map(\.logits)
        for answer in answers.dropFirst() {
            XCTAssertEqual(answer, answers[0], "the arena's capacity changed a logit")
        }
        let shippedBest = shippedSamples.map(\.ms).min() ?? 0
        let floorBest = floorSamples.map(\.ms).min() ?? 0
        print(
            "🔎 [inkling2 arena] turn footprint, best of \(shippedSamples.count): shipped "
                + "\(String(format: "%.1f", shippedBest)) ms ("
                + String(format: "%.2f", Double(shipped.bytes) / 1_073_741_824) + " GB), floor "
                + "\(String(format: "%.1f", floorBest)) ms ("
                + String(format: "%.2f", Double(floored.bytes) / 1_073_741_824) + " GB); the floor is "
                + String(format: "%.2fx", shippedBest / max(floorBest, 1)) + " the shipped wall"
        )
    }
}

// MARK: - What a device KV store kernel would buy

/// Phase 7's last open item is to dispatch `store_kv_cache_fp8` instead of
/// quantizing a visited row on the host, and this measures the thing it would
/// replace BEFORE it is built.
///
/// The saving is bounded from both sides. What the host does per visit is two
/// rows of `kvHeads * headDim` through the quantizer -- 2,048 floats at the
/// published width. And the row still has to reach the host either way: the
/// device attention reads the convolved K and V back to push the convolution
/// history and to append (the host graph appends at exactly that point), so a
/// store kernel could remove the QUANTIZE, not the read-back.
///
/// Model-free and cheap on purpose: 48 appends per arm at the published width,
/// which is what one position's schedule does. Opt-in behind the profile marker
/// because a printed share is machine-specific; the assertions are behavioural
/// (every row lands, the compact form is the smaller one) and the timing is the
/// diagnostic that decides whether a kernel is worth a dispatch.
final class Inkling2KvStoreCostTests: XCTestCase {

    func testWhatTheHostKvStoreCostsAPositionAtThePublishedWidth() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_profile"),
            "opt-in measurement; touch /tmp/dynamoe_inkling2_profile to run"
        )
        // The published geometry: 8 KV heads of 128, 48 visits a position.
        let kvWidth = 8 * 128
        let heads = 8
        let visits = 48
        let window = 1_024
        // The measured wall of a device visit with the mixture folded
        // (`testWhereADecodePositionsTimeGoesOnThePublishedCheckpoint`), which is
        // what the share is taken of.
        let measuredVisitMilliseconds = 2.46
        func row(seed: Int) -> [Float] {
            (0..<kvWidth).map { index in
                let mixed = (index &* 37 &+ seed &* 101) % 29
                let sign: Float = (index &+ seed) % 4 == 0 ? -1 : 1
                return sign * (Float(mixed) + 0.5) / 8
            }
        }
        let rows = (0..<visits).map { row(seed: $0) }

        func position(storage: Inkling2KVStorage) throws -> (best: Double, states: [Inkling2VisitState]) {
            var best = Double.greatestFiniteMagnitude
            var last: [Inkling2VisitState] = []
            // Best of three: the first loop pays for allocation and the last one
            // is what a turn's own loop would see.
            for _ in 0..<3 {
                let states = (0..<visits).map { _ in
                    Inkling2VisitState(
                        isFullAttention: true, window: window,
                        stateWidths: [kvWidth, kvWidth, 64, 64], historyDepth: 3,
                        storage: storage, heads: heads
                    )
                }
                let started = CFAbsoluteTimeGetCurrent()
                for (visit, state) in states.enumerated() {
                    _ = try state.append(key: rows[visit], value: rows[visit])
                }
                best = min(best, (CFAbsoluteTimeGetCurrent() - started) * 1_000)
                last = states
            }
            return (best, last)
        }

        let exact = try position(storage: .float32)
        let compact = try position(storage: .int8)
        for state in exact.states + compact.states {
            XCTAssertEqual(state.committedPositions, 1)
            XCTAssertEqual(state.rowCount, 1)
            XCTAssertEqual(state.rowWidth, kvWidth)
        }
        let exactBytes = exact.states.reduce(0) { $0 + $1.residentBytes }
        let compactBytes = compact.states.reduce(0) { $0 + $1.residentBytes }
        XCTAssertLessThan(compactBytes, exactBytes / 2, "the compact form must hold fewer bytes")
        // The rows survive the round trip at the width the kernel reads.
        let compactRow = try XCTUnwrap(compact.states[0].quantizedKey(0))
        XCTAssertEqual(compactRow.stored.count, kvWidth)
        XCTAssertEqual(compactRow.scales.count, heads)
        XCTAssertEqual(compact.states[0].keys[0].count, kvWidth)

        let perVisit = measuredVisitMilliseconds * Double(visits)
        func share(_ milliseconds: Double) -> String {
            String(format: "%.3f%% of a %.1f ms position", 100 * milliseconds / perVisit, perVisit)
        }
        print(
            "\u{1F50E} [inkling2 kv store] 48 appends at \(kvWidth) wide: FP32 "
                + String(format: "%.3f", exact.best) + " ms (" + share(exact.best) + "), INT8 "
                + String(format: "%.3f", compact.best) + " ms (" + share(compact.best) + "), "
                + "\(exactBytes) B vs \(compactBytes) B resident"
        )
        print(
            "\u{1F50E} [inkling2 kv store] a device store kernel could remove the quantize "
                + "and not the read-back: the convolved rows reach the host either way for "
                + "the convolution history"
        )
    }
}

// MARK: - What a long context costs the staging copy

/// Past the window, a local visit stages `window` rows into the device before
/// its attention, and a FULL visit stages every row the position has. The
/// visit state stays host-side on purpose -- it is what lets a resume prove
/// itself against the token history -- so that copy is the price of the
/// decision, and it is the one term in a visit that grows with context.
///
/// Nothing had measured it: every number this family has recorded for a
/// position was taken at position 0-17, where a full visit stages 17 rows and
/// the term is invisible. This case prices it at the window and past it.
///
/// Model-free: a synthetic state at the published width and a workspace built
/// for the row counts measured, so no checkpoint is needed. Opt-in behind the
/// profile marker because the printed wall is machine-specific and this is a
/// copy -- its rate depends on the machine's memory bandwidth. The assertions
/// are structural (the rows staged, the storage's own bytes) and the timing is
/// the diagnostic that decides whether a device-resident cache is worth its
/// memory.
final class Inkling2StagingCostTests: XCTestCase {

    private func row(width: Int, seed: Int) -> [Float] {
        (0..<width).map { index in
            let mixed = (index &* 37 &+ seed &* 101) % 29
            let sign: Float = (index &+ seed) % 4 == 0 ? -1 : 1
            return sign * (Float(mixed) + 0.5) / 8
        }
    }

    /// One visit's cache, and the best of `rounds` stagings of it into a
    /// workspace built for `rows` rows.
    ///
    /// `appends` is how many positions the cache has received: equal to `rows`
    /// for a full-attention visit (whose cache grows with the position), larger
    /// for a windowed one (whose cache stops at the window), which is the whole
    /// difference this case prices.
    private func staging(
        device: MTLDevice,
        config: Inkling2Config,
        storage: Inkling2KVStorage,
        rows: Int,
        appends: Int? = nil,
        isFullAttention: Bool = true,
        rounds: Int = 5
    ) throws -> (best: Double, staged: Int, bufferBytes: Int, residentBytes: Int, readBack: Double) {
        let width = config.numKeyValueHeads * config.headDim
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: rows, storage: storage
        )
        let state = Inkling2VisitState(
            isFullAttention: isFullAttention, window: config.slidingWindowSize,
            stateWidths: [width, width, config.hiddenSize, config.hiddenSize],
            historyDepth: max(0, config.convKernelSize - 1),
            storage: storage, heads: config.numKeyValueHeads
        )
        for position in 0..<(appends ?? rows) {
            let values = row(width: width, seed: position)
            _ = try state.append(key: values, value: values)
        }
        // A windowed visit's cache must have stopped at the window, or the
        // copy would grow with the position exactly as a full visit's does.
        XCTAssertEqual(state.rowCount, rows, "the cache must hold exactly the rows measured")
        var best = Double.greatestFiniteMagnitude
        var staged = 0
        for _ in 0..<rounds {
            let started = CFAbsoluteTimeGetCurrent()
            staged = try workspace.stage(state)
            best = min(best, (CFAbsoluteTimeGetCurrent() - started) * 1_000)
        }
        XCTAssertEqual(staged, rows, "every retained row of the cache must reach the staging buffer")
        XCTAssertEqual(state.storage, workspace.stagedStorage)
        // The reader's own cost, which the host attention pays once a visit:
        // FP32 hands back the stored rows, INT8 dequantizes them per read.
        var readBack = Double.greatestFiniteMagnitude
        for _ in 0..<rounds {
            let started = CFAbsoluteTimeGetCurrent()
            let keys = state.keys
            _ = keys.count
            readBack = min(readBack, (CFAbsoluteTimeGetCurrent() - started) * 1_000)
        }
        XCTAssertEqual(state.keys.count, rows)
        // Keys AND values are staged, so the bytes one visit moves are twice
        // the key buffer's length.
        return (best, staged, workspace.stagedKeys.length * 2, state.residentBytes, readBack)
    }

    func testWhatAWindowOfRowsCostsToStageAndWhatAPastWindowFullVisitAdds() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_profile"),
            "opt-in measurement; touch /tmp/dynamoe_inkling2_profile to run"
        )
        let config = try Inkling2Config.decode(
            jsonData: Data(Inkling2PublishedConfigTests.publishedJSON.utf8)
        )
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("no Metal device")
        }
        let plan = try config.makeVisitPlan()
        let localVisits = plan.filter { !$0.isFullAttention }.count
        let fullVisits = plan.count - localVisits
        // The schedule this is priced on: 48 visits, 40 of them over the
        // window and 8 over the whole cache (local layers 0,1,2,3,4,6..10,12..16,
        // 18..22; full layers 5, 11, 17, 23 with 11 and 17 run three times).
        XCTAssertEqual(plan.count, 48)
        XCTAssertEqual(localVisits, 40)
        XCTAssertEqual(fullVisits, 8)
        let window = config.slidingWindowSize
        XCTAssertEqual(window, 1_024)
        let width = config.numKeyValueHeads * config.headDim
        /// The measured wall of a device position at position 0
        /// (`testWhereADecodePositionsTimeGoesOnThePublishedCheckpoint`), which
        /// is what a share is taken of. Nothing here is part of it: at position
        /// 0 a visit stages one row.
        let measuredPositionMilliseconds = 118.1

        // The windowed arm is a REAL windowed visit: 76 appends past the window,
        // whose cache stops at 1,024 rows and stages the same count. That the
        // copy stays constant is what makes a local visit cheap at any length.
        let overWindow = window + 76
        let exactWindow = try staging(
            device: device, config: config, storage: .float32, rows: window,
            appends: overWindow, isFullAttention: false
        )
        let compactWindow = try staging(
            device: device, config: config, storage: .int8, rows: window,
            appends: overWindow, isFullAttention: false
        )
        // The past-window arm: what a FULL visit stages once the cache is
        // longer than the window. 8,192 is the log-scaling floor, so it is the
        // first length where the schedule's own log scale is active too.
        let exactDeep = try staging(device: device, config: config, storage: .float32, rows: 8_192)
        let compactDeep = try staging(device: device, config: config, storage: .int8, rows: 8_192)

        // The compact form must be the smaller one, or INT8 buys nothing here.
        XCTAssertEqual(
            compactWindow.bufferBytes * 4, exactWindow.bufferBytes,
            "the INT8 staging buffer must be a quarter of the FP32 one"
        )
        XCTAssertLessThan(compactWindow.residentBytes, exactWindow.residentBytes / 2)
        // And the past-window arm must be the larger one: this term grows with
        // the rows a full visit reads, which is the whole point of the case.
        XCTAssertGreaterThan(exactDeep.bufferBytes, exactWindow.bufferBytes)
        XCTAssertGreaterThan(compactDeep.bufferBytes, compactWindow.bufferBytes)

        func megabytes(_ bytes: Int) -> String { String(format: "%.1f MB", Double(bytes) / 1e6) }
        func perPosition(_ visitMilliseconds: Double, _ visits: Int) -> Double {
            visitMilliseconds * Double(visits)
        }
        func share(_ milliseconds: Double) -> String {
            String(format: "%.1f%% of a %.1f ms position", 100 * milliseconds / measuredPositionMilliseconds,
                   measuredPositionMilliseconds)
        }
        print(
            "\u{1F50E} [inkling2 staging] one over-window visit (\(window) rows, \(width) wide): "
                + "FP32 " + String(format: "%.3f", exactWindow.best) + " ms into "
                + megabytes(exactWindow.bufferBytes) + " (read back "
                + String(format: "%.3f", exactWindow.readBack) + " ms), INT8 "
                + String(format: "%.3f", compactWindow.best) + " ms into "
                + megabytes(compactWindow.bufferBytes) + " (read back "
                + String(format: "%.3f", compactWindow.readBack) + " ms)"
        )
        print(
            "\u{1F50E} [inkling2 staging] one 8,192-row visit: FP32 "
                + String(format: "%.3f", exactDeep.best) + " ms into "
                + megabytes(exactDeep.bufferBytes) + " (read back "
                + String(format: "%.3f", exactDeep.readBack) + " ms), INT8 "
                + String(format: "%.3f", compactDeep.best) + " ms into "
                + megabytes(compactDeep.bufferBytes) + " (read back "
                + String(format: "%.3f", compactDeep.readBack) + " ms)"
        )
        let windowed = perPosition(exactWindow.best, localVisits)
        let deep = perPosition(exactDeep.best, fullVisits) + windowed
        let compactDeepPosition = perPosition(compactDeep.best, fullVisits)
            + perPosition(compactWindow.best, localVisits)
        print(
            "\u{1F50E} [inkling2 staging] a position past the window copies "
                + String(format: "%.1f", windowed) + " ms for its \(localVisits) windowed visits ("
                + share(windowed) + "), and at 8,192 it copies "
                + String(format: "%.1f", deep) + " ms in total (" + share(deep) + ") because its "
                + "\(fullVisits) full visits stage the whole cache; INT8 makes that "
                + String(format: "%.1f", compactDeepPosition) + " ms"
        )
        // Linear beyond the measurement, which is what makes it the term that
        // decides whether a long-context turn is run at FP32 or INT8.
        let rowsAt = 32_768
        let linear = exactDeep.best / 8_192 * Double(rowsAt)
        let deepPosition = perPosition(linear, fullVisits) + windowed
        let compactPosition = perPosition(compactDeep.best / 8_192 * Double(rowsAt), fullVisits)
            + perPosition(compactWindow.best, localVisits)
        print(
            "\u{1F50E} [inkling2 staging] the copy is linear in rows and per visit, so a "
                + "\(rowsAt)-row position copies " + String(format: "%.1f", deepPosition)
                + " ms at FP32 and " + String(format: "%.1f", compactPosition) + " ms at INT8 ("
                + String(format: "%.1f", deepPosition / measuredPositionMilliseconds)
                + "x and " + String(format: "%.2f", compactPosition / measuredPositionMilliseconds)
                + "x the shortest position's whole wall)"
        )
    }
}

