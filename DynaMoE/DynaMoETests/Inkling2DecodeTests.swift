//
//  Inkling2DecodeTests.swift
//  DynaMoETests
//
//  Phase 6, slice 1: the output head.
//
//  The unembedding is 200,058 x 2,304 BF16 -- 922 MB stored, 1.84 GB as the
//  `[Float]` the base rule decoded -- and it is read ONCE PER TOKEN by both the
//  shipping device path and the host fallback, because the device visit runner
//  only replaces `runVisit`. Three things are pinned here:
//
//    * the chunked host rule sums EXACTLY like the whole-table rule, at chunk
//      sizes that do and do not divide the row count, because the chunk is a
//      memory decision and must not move a single pinned host number;
//    * the device kernel agrees with the host rule on the published table, in
//      both shipped kernel forms (the choice between them stays a measurement);
//    * the head seal (`headRunner`) is a substitution of the projection and
//      nothing else -- a runner of the wrong width is refused rather than
//      silently shrinking the vocabulary the sampler sees.
//
//  The measurement case is opt-in: `touch /tmp/dynamoe_inkling2_decode_measure`,
//  and run it from an `-O` build (a Debug build of this port is ~60x slower and
//  would measure the compiler, not the graph).
//

import Metal
import XCTest
@testable import DynaMoE

// MARK: - The head rule, model-free

final class Inkling2HeadRuleTests: XCTestCase {

    /// Deterministic, wide-ranging values: every row and column distinct and of
    /// both signs, so a chunk seam read twice, a skipped row, or a dropped tail
    /// all change the sum instead of cancelling.
    private func values(_ count: Int, seed: Int = 1) -> [Float] {
        (0..<count).map { index in
            let mixed = (index &* 37 &+ seed &* 101) % 23
            let sign: Float = (index &+ seed) % 3 == 0 ? -1 : 1
            return sign * (Float(mixed) + 0.5) / 8
        }
    }

    private func stored(_ bits: [UInt16]) -> [Float] {
        bits.map { Float(bitPattern: UInt32($0) << 16) }
    }

    private func bits(_ values: [Float]) -> [UInt16] {
        values.map { UInt16($0.bitPattern >> 16) }
    }

    /// The rule being replaced: decode the table whole, then one column-ordered
    /// FP32 dot per row.
    private func expected(rows: Int, columns: Int, table: [Float], hidden: [Float]) -> [Float] {
        (0..<rows).map { row in
            var total: Float = 0
            for column in 0..<columns { total += table[row * columns + column] * hidden[column] }
            return total
        }
    }

    func testTheChunkedHeadSumsExactlyLikeTheWholeTable() throws {
        // 7 columns is not a multiple of 4, so the kernel-side `float4` loops
        // are irrelevant here but the ROW is odd, and 5 rows do not divide by
        // any chunk below 5 -- the tail path runs in every arm.
        let rows = 5
        let columns = 7
        let weights = bits(values(rows * columns))
        let hidden = values(columns, seed: 9)
        let reference = expected(
            rows: rows, columns: columns, table: stored(weights), hidden: hidden
        )
        for chunk in [1, 2, 3, 5, 8] {
            let actual: [Float] = try weights.withUnsafeBytes { raw in
                try Inkling2SnapshotWeights.headLogits(
                    from: try XCTUnwrap(raw.baseAddress),
                    dtype: "BF16", rows: rows, hiddenSize: columns,
                    hidden: hidden, chunkRows: chunk
                )
            }
            // EXACT, not approximate: the chunk changes the allocation, not the
            // order of the additions, and a published host golden that moved by
            // a rounding would look like a graph regression.
            XCTAssertEqual(actual, reference, "chunk of \(chunk) row(s)")
        }
    }

    func testTheHeadDecodesEveryStoredFormatTheSnapshotCanPublish() throws {
        let rows = 3
        let columns = 5
        let hidden = values(columns, seed: 4)

        // F32: the stored values ARE the values.
        let floatTable = values(rows * columns, seed: 2)
        let floatResult: [Float] = try floatTable.withUnsafeBytes { raw in
            try Inkling2SnapshotWeights.headLogits(
                from: try XCTUnwrap(raw.baseAddress), dtype: "F32", rows: rows,
                hiddenSize: columns, hidden: hidden, chunkRows: 2
            )
        }
        XCTAssertEqual(
            floatResult,
            expected(rows: rows, columns: columns, table: floatTable, hidden: hidden)
        )

        // F16: the table is the half-precision value widened, so the fixture's
        // 1/8 steps survive but its exactness is not assumed. Stored as TWO
        // bytes, which is what `elementWidth("F16")` prices.
        var halfValues = values(rows * columns, seed: 3).map { Float16($0) }
        let halfResult: [Float] = try halfValues.withUnsafeMutableBytes { raw in
            try Inkling2SnapshotWeights.headLogits(
                from: try XCTUnwrap(raw.baseAddress), dtype: "F16", rows: rows,
                hiddenSize: columns, hidden: hidden, chunkRows: 2
            )
        }
        withExtendedLifetime(halfValues) {}
        XCTAssertEqual(
            halfResult,
            expected(
                rows: rows, columns: columns,
                table: halfValues.map { Float($0) }, hidden: hidden
            )
        )

        // E4M3: the codes are decoded through the format table, which is the
        // one path with a non-linear widening.
        let codes: [UInt8] = (0..<(rows * columns)).map { UInt8(0x30 + $0) }
        var codeCopy = codes
        let codeResult: [Float] = try codeCopy.withUnsafeMutableBytes { raw in
            try Inkling2SnapshotWeights.headLogits(
                from: try XCTUnwrap(raw.baseAddress), dtype: "F8_E4M3", rows: rows,
                hiddenSize: columns, hidden: hidden, chunkRows: 2
            )
        }
        withExtendedLifetime(codeCopy) {}
        XCTAssertEqual(
            codeResult,
            expected(
                rows: rows, columns: columns,
                table: codes.map { Inkling2Element.decodeE4M3($0) }, hidden: hidden
            )
        )
    }

    func testAnEmptyRowCountProducesNoLogits() throws {
        var byte: UInt8 = 0
        let logits: [Float] = try withUnsafeBytes(of: &byte) { raw in
            try Inkling2SnapshotWeights.headLogits(
                from: try XCTUnwrap(raw.baseAddress), dtype: "BF16", rows: 0,
                hiddenSize: 4, hidden: [1, 2, 3, 4], chunkRows: 2
            )
        }
        XCTAssertTrue(logits.isEmpty)
    }

    func testAChunkOfZeroRowsIsRefusedByName() throws {
        var byte: UInt8 = 0
        XCTAssertThrowsError(try withUnsafeBytes(of: &byte) { raw in
            try Inkling2SnapshotWeights.headLogits(
                from: try XCTUnwrap(raw.baseAddress), dtype: "BF16", rows: 2,
                hiddenSize: 4, hidden: [1, 2, 3, 4], chunkRows: 0
            )
        }) { error in
            guard case Inkling2ForwardError.unsupported = error else {
                return XCTFail("expected a named refusal, got \(error)")
            }
        }
    }

    func testAHiddenRowOfTheWrongWidthIsRefused() throws {
        var byte: UInt8 = 0
        XCTAssertThrowsError(try withUnsafeBytes(of: &byte) { raw in
            try Inkling2SnapshotWeights.headLogits(
                from: try XCTUnwrap(raw.baseAddress), dtype: "BF16", rows: 2,
                hiddenSize: 4, hidden: [1, 2, 3], chunkRows: 2
            )
        }) { error in
            guard case Inkling2ForwardError.shapeMismatch = error else {
                return XCTFail("expected a shape refusal, got \(error)")
            }
        }
    }
}

// MARK: - The head seam

/// A weight source with an unembedding and nothing else. `rawLogits` only ever
/// asks for `.lmHead`, so the rest of the graph is deliberately absent: a
/// refusal that names the missing role is the honest answer, and a test that
/// built the whole table would be testing the catalog instead.
private struct HeadOnlySource: Inkling2WeightSource {
    let table: [Float]
    let rows: Int
    let columns: Int

    func matrix(_ role: Inkling2TensorRole, layer: Int?) throws -> [Float] {
        guard role == .lmHead else {
            throw Inkling2ForwardError.missingWeight(role.rawValue)
        }
        return table
    }

    func shape(_ role: Inkling2TensorRole, layer: Int?) throws -> [Int] {
        guard role == .lmHead else {
            throw Inkling2ForwardError.missingWeight(role.rawValue)
        }
        return [rows, columns]
    }

    func expertMatrix(
        _ role: Inkling2TensorRole, layer: Int, expert: Int
    ) throws -> Inkling2PackedExpertMatrix {
        throw Inkling2ForwardError.missingWeight(role.rawValue)
    }
}

final class Inkling2HeadSeamTests: XCTestCase {

    private func config() throws -> Inkling2Config {
        try Inkling2Config.decode(jsonData: Data(Inkling2ConfigTests.smallJSON.utf8))
    }

    /// `rawLogits` without a runner is the weight source's own rule, and the
    /// rows it asks for are the UNPADDED vocabulary -- the padded rows exist in
    /// the checkpoint's table and must never reach the sampler.
    func testTheHostRuleAsksForTheUnpaddedVocabularyOnly() throws {
        let config = try config()
        let source = HeadOnlySource(
            table: (0..<(config.unpaddedVocabSize * config.hiddenSize)).map { Float($0 % 7) - 3 },
            rows: config.vocabSize,
            columns: config.hiddenSize
        )
        let forward = try Inkling2CPUForward(config: config, weights: source)
        let hidden = (0..<config.hiddenSize).map { Float($0 % 5) - 2 }
        let logits = try forward.rawLogits(hidden)
        XCTAssertEqual(logits.count, config.unpaddedVocabSize)
        // The head's rule written out here, rather than asked of the same
        // `logits` the forward calls: row r of the table dotted with the hidden
        // row, over exactly the unpadded rows. Both inputs are small integers,
        // so every sum is exact in Float and the comparison is bit-exact.
        let reference = (0..<config.unpaddedVocabSize).map { row in
            (0..<config.hiddenSize).reduce(Float(0)) { sum, column in
                sum + source.table[row * config.hiddenSize + column] * hidden[column]
            }
        }
        XCTAssertEqual(logits, reference)
    }

    func testTheHeadRunnerReplacesTheProjectionAndIsNotSoftcapped() throws {
        let config = try config()
        let source = HeadOnlySource(
            table: [Float](repeating: 0, count: config.vocabSize * config.hiddenSize),
            rows: config.vocabSize,
            columns: config.hiddenSize
        )
        let forward = try Inkling2CPUForward(config: config, weights: source)
        let sentinel = (0..<config.unpaddedVocabSize).map { Float($0) * 0.001 }
        var asked: [Float] = []
        forward.headRunner = { hidden in
            asked = hidden
            return sentinel
        }
        let hidden = (0..<config.hiddenSize).map { Float($0) + 1 }
        XCTAssertEqual(try forward.rawLogits(hidden), sentinel)
        XCTAssertEqual(asked, hidden, "the runner must receive the graph's own hidden row")
    }

    /// A runner that answers the wrong number of logits would otherwise shrink
    /// the vocabulary the sampler is handed, silently and with no error.
    func testAHeadRunnerOfTheWrongLengthIsRefused() throws {
        let config = try config()
        let source = HeadOnlySource(
            table: [Float](repeating: 0, count: config.vocabSize * config.hiddenSize),
            rows: config.vocabSize,
            columns: config.hiddenSize
        )
        let forward = try Inkling2CPUForward(config: config, weights: source)
        forward.headRunner = { _ in [Float](repeating: 1, count: config.unpaddedVocabSize - 1) }
        XCTAssertThrowsError(try forward.rawLogits([Float](repeating: 0, count: config.hiddenSize))) {
            guard case Inkling2ForwardError.shapeMismatch = $0 else {
                return XCTFail("expected a shape refusal, got \($0)")
            }
        }
    }
}

// MARK: - The published table

/// The device head against the host rule on the checkpoint's own unembedding.
///
/// Skipped when the snapshot is absent, like every other published case here:
/// a fixture can check the kernel's strides, but only the real table has the
/// published 2,304-wide rows and 200,058 outputs the shipping dispatch runs.
final class Inkling2PublishedHeadTests: XCTestCase {

    private var engine: DynaMoeEngine?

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
        let source: Inkling2SnapshotWeights
        let oracle: Inkling2CPUForward
        let metal: Inkling2MetalForward
        let workspace: Inkling2DeviceWorkspace
        let deviceWeights: Inkling2DeviceWeights
    }

    private func harness(stagedPositions: Int = 32) throws -> Harness {
        let directory = try snapshot()
        let engine = try DynaMoeEngine(filePath: directory.path)
        self.engine = engine
        let summary = try inkling2MetalReadySummary(try engine.getSummary())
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
        let oracle = try Inkling2CPUForward(config: config, weights: source)
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: buffers
        )
        let metal = try Inkling2MetalForward(
            device: device, library: library, queue: queue, weights: deviceWeights, host: oracle
        )
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: stagedPositions
        )
        return Harness(
            config: config, source: source, oracle: oracle, metal: metal, workspace: workspace,
            deviceWeights: deviceWeights
        )
    }

    /// A deterministic hidden row with both signs and a wide range: the point is
    /// the projection, so a synthetic row keeps the comparison independent of
    /// every visit (`testTheDeviceVisitMatchesTheHostGraph` covers those).
    private func hiddenRow(_ width: Int) -> [Float] {
        (0..<width).map { index in
            let mixed = (index &* 37 &+ 11) % 29
            let sign: Float = index % 4 == 0 ? -1 : 1
            return sign * (Float(mixed) + 0.5) / 16
        }
    }

    private func topK(_ values: [Float], _ k: Int) -> [Int] {
        Array(values.indices.sorted { values[$0] > values[$1] }.prefix(k))
    }

    /// Both shipped kernel forms against the host rule, on the published table.
    func testTheDeviceHeadMatchesTheHostRuleOnThePublishedCheckpoint() throws {
        let harness = try harness()
        let hidden = hiddenRow(harness.config.hiddenSize)
        let reference = try harness.oracle.rawLogits(hidden)
        XCTAssertEqual(reference.count, harness.config.unpaddedVocabSize)

        for form in Inkling2MetalForward.HeadKernelForm.allCases {
            let actual = try harness.metal.headLogits(
                hidden: hidden, workspace: harness.workspace, form: form
            )
            XCTAssertEqual(actual.count, reference.count, "\(form)")
            let scale = reference.reduce(Float(0)) { max($0, abs($1)) }
            let worst = zip(actual, reference).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
            let relative = scale > 0 ? worst / scale : worst
            print("🔎 [inkling2 head] \(form.rawValue): worst \(relative) relative")
            // 1e-4: the two accumulate 2,304 products in a different order and
            // agree far closer than that (the measured figure is printed).
            XCTAssertLessThanOrEqual(relative, 1e-4, "\(form) against the host rule")
            let actualArgmax = actual.indices.max { actual[$0] < actual[$1] }
            let referenceArgmax = reference.indices.max { reference[$0] < reference[$1] }
            XCTAssertEqual(actualArgmax, referenceArgmax, "\(form) argmax")
            XCTAssertEqual(topK(actual, 8), topK(reference, 8), "\(form) top eight")
        }
    }

    /// What the head costs, and what it is a share of.
    ///
    /// Three questions, three answers: which kernel form wins (a rotated A/B,
    /// because the arm that runs first on an idle GPU wins on clock ramp alone
    /// -- `Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #53"), what the host rule costs
    /// beside it, and what share of a position the head is once it is installed
    /// the way the engine installs it.
    ///
    /// Opt-in because it reads the 922 MB table a dozen times; run it from an
    /// `-O` build, since a Debug build of this port measures the compiler.
    func testWhatTheHeadCostsOfADecodePositionOnThePublishedCheckpoint() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_decode_measure"),
            "opt-in decode measurement; touch /tmp/dynamoe_inkling2_decode_measure to run"
        )
        let harness = try harness()
        let hidden = hiddenRow(harness.config.hiddenSize)
        let forms = Inkling2MetalForward.HeadKernelForm.allCases

        // Warm the table and the clock once, then rotate the arm order every
        // round and discard round one: otherwise "the first form is slow" and
        // "the first form is fast" are both reproducible.
        _ = try harness.metal.headLogits(hidden: hidden, workspace: harness.workspace)
        var totals: [Inkling2MetalForward.HeadKernelForm: Double] = [:]
        let rounds = 6
        for round in 0..<rounds {
            let order = (0..<forms.count).map { forms[($0 + round) % forms.count] }
            for form in order {
                let start = CFAbsoluteTimeGetCurrent()
                _ = try harness.metal.headLogits(
                    hidden: hidden, workspace: harness.workspace, form: form
                )
                let seconds = CFAbsoluteTimeGetCurrent() - start
                if round > 0 { totals[form, default: 0] += seconds }
                print(
                    "🔎 [inkling2 head] round \(round) \(form.rawValue): "
                        + "\(String(format: "%.4f", seconds)) s"
                )
            }
        }
        let mean = totals.mapValues { $0 / Double(rounds - 1) }
        let tableBytes = Double(
            harness.config.unpaddedVocabSize * harness.config.hiddenSize * 2
        )
        for form in forms {
            let seconds = mean[form] ?? 0
            print(
                "🔎 [inkling2 head] mean \(form.rawValue): "
                    + "\(String(format: "%.4f", seconds)) s, "
                    + "\(String(format: "%.0f", tableBytes / 1e9 / seconds)) GB/s"
            )
        }

        let hostStart = CFAbsoluteTimeGetCurrent()
        let hostLogits = try harness.oracle.rawLogits(hidden)
        let hostSeconds = CFAbsoluteTimeGetCurrent() - hostStart

        // One whole position with the head installed exactly as the engine
        // installs it, so the share is measured on the turn's path. The forward
        // is the executor's OWN host graph, which is what the engine does:
        // `runVisit` reads and appends that graph's visit states, so a second
        // forward here would run a valid position against the wrong sequence.
        let forward = harness.oracle
        let executor = harness.metal
        let workspace = harness.workspace
        forward.visitRunner = { layer, pass, value, blockStates, messages, position in
            try executor.runVisit(
                layer: layer, pass: pass, hidden: value, blockStates: &blockStates,
                messages: messages, position: position, workspace: workspace
            )
        }
        forward.headRunner = { value in
            try executor.headLogits(hidden: value, workspace: workspace)
        }
        let positionStart = CFAbsoluteTimeGetCurrent()
        _ = try forward.forwardToken(token: 0, position: 0)
        let positionSeconds = CFAbsoluteTimeGetCurrent() - positionStart
        let deviceSeconds = mean[Inkling2MetalForward.shippedHeadForm] ?? 0

        print(
            "🔎 [inkling2 decode] head: host \(String(format: "%.3f", hostSeconds)) s; "
                + "position \(String(format: "%.3f", positionSeconds)) s, "
                + "head \(String(format: "%.1f", 100 * deviceSeconds / positionSeconds))% "
                + "at \(Inkling2MetalForward.shippedHeadForm.rawValue)"
        )
        XCTAssertEqual(hostLogits.count, harness.config.unpaddedVocabSize)
        XCTAssertGreaterThan(positionSeconds, 0)
    }

    /// What the unembedding's FORM and its PRECISION are each worth.
    ///
    /// The head is 921.9 MB of BF16 read in full once per decoded position, and
    /// it is the only item above 1.4 ms outside the schedule's device window --
    /// but the last time its shape was swept, a position was 296 ms and the head
    /// was 0.9% of it (slice 1, on an idle GPU). Two levers are priced here,
    /// separately, in one process, with the arm order rotated and round one
    /// discarded:
    ///
    ///   * the FORM: `bf16_gemv_rows`'s lane count from 32 to 256. Every arm
    ///     reads the same 921.9 MB, so the GB/s column is the whole comparison.
    ///   * the PRECISION: the same FP8 store the five dense projections and the
    ///     shared expert already ship through, applied to the unembedding (E4M3,
    ///     one E8M0 scale per 32x32 block, 475.4 MB). Its bytes are half and its
    ///     VALUES are not, so its logits are compared against the host rule and
    ///     its drift is printed rather than asserted away -- the gate for a
    ///     precision change is the greedy continuation over a real walk, which
    ///     this probe cannot be.
    ///
    /// Opt-in: `/tmp/dynamoe_inkling2_head_price`, and run it from an `-O` build.
    func testWhatTheUnembeddingsFormAndPrecisionAreWorthOnThePublishedCheckpoint() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_head_price"),
            "opt-in price probe; touch /tmp/dynamoe_inkling2_head_price to run"
        )
        let harness = try harness()
        let hidden = hiddenRow(harness.config.hiddenSize)
        let columns = harness.config.hiddenSize
        let rows = harness.config.unpaddedVocabSize
        let shape = try harness.deviceWeights.shape(.lmHead, layer: nil)
        let dtype = try harness.deviceWeights.dtype(.lmHead, layer: nil)
        print("🔎 [inkling2 head price] published \(shape) \(dtype), dispatching \(rows) x \(columns)")
        XCTAssertTrue(
            dtype.uppercased().contains("BF16"),
            "the store quantizes BF16 and this tensor is \(dtype)"
        )
        XCTAssertEqual(shape.count, 2)
        XCTAssertEqual(shape[1], columns)
        XCTAssertGreaterThanOrEqual(shape[0], rows)
        XCTAssertEqual(shape[0] % 32, 0, "the 32x32 scale grid needs a whole number of rows")
        XCTAssertEqual(shape[1] % 32, 0, "the 32x32 scale grid needs a whole number of columns")

        // The store, over the head ALONE -- the same entry point the projections
        // go through, so the quantizer's bytes and the dispatch's bindings are
        // the shipping ones rather than a probe's copy of them.
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try XCTUnwrap(device.makeDefaultLibrary())
        let (weightBuffer, weightOffset) = try harness.deviceWeights.tensor(.lmHead, layer: nil)
        let store = try Inkling2QuantizedProjections.quantize(
            [Inkling2QuantizedProjections.Source(
                role: .lmHead, layer: -1, buffer: weightBuffer, offset: weightOffset,
                rows: shape[0], columns: shape[1]
            )],
            device: device, queue: queue, library: library
        )
        let entry = try XCTUnwrap(store.entry(.lmHead, layer: -1), "the head's store entry")
        XCTAssertEqual(entry.rows, shape[0])
        XCTAssertEqual(entry.columns, shape[1])
        XCTAssertEqual(entry.weightOffset % 16, 0)
        XCTAssertEqual(entry.scaleOffset % 16, 0)
        print(
            "🔎 [inkling2 head price] store \(store.bytes) B for the head in "
                + "\(String(format: "%.3f", store.seconds)) s"
        )

        let pipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(
                library.makeFunction(name: Inkling2MetalForward.fp8ProjectionKernelName)
            )
        ))
        let inputBuffer = try XCTUnwrap(device.makeBuffer(
            bytes: hidden, length: hidden.count * MemoryLayout<Float>.stride,
            options: .storageModeShared
        ))
        let outputBuffer = try XCTUnwrap(device.makeBuffer(
            length: rows * MemoryLayout<Float>.stride, options: .storageModeShared
        ))
        func fp8Head(lanes: Int) throws -> [Float] {
            let arena = Inkling2ScalarArena(device: device)
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            Inkling2MetalForward.encodeFP8Projection(
                encoder, pipeline: pipeline, store: store,
                weightOffset: entry.weightOffset, scaleOffset: entry.scaleOffset,
                input: inputBuffer, inputOffset: 0, output: outputBuffer, outputOffset: 0,
                rows: rows, columns: columns, positions: 1, slotPositions: 1,
                lanes: lanes, arena: arena
            )
            encoder.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            return Array(UnsafeBufferPointer(
                start: outputBuffer.contents().bindMemory(to: Float.self, capacity: rows),
                count: rows
            ))
        }

        // The host rule, once: it is the reference every arm is compared to and
        // it is the host graph's own number, not a second device pass.
        let reference = try harness.oracle.rawLogits(hidden)
        XCTAssertEqual(reference.count, rows)
        let referenceScale = reference.reduce(Float(0)) { Swift.max($0, abs($1)) }

        struct Arm {
            let name: String
            let bytes: Double
            let run: () throws -> [Float]
        }
        let bf16Bytes = Double(rows) * Double(columns) * 2
        let fp8Bytes = Double(rows) * Double(columns + columns / 32)
        var arms: [Arm] = []
        for lanes in [32, 64, 128, 256] {
            arms.append(Arm(name: "bf16-l\(lanes)", bytes: bf16Bytes) {
                try harness.metal.headLogits(
                    hidden: hidden, workspace: harness.workspace, lanes: lanes
                )
            })
        }
        for lanes in [32, 64, 128] {
            arms.append(Arm(name: "fp8-l\(lanes)", bytes: fp8Bytes) {
                try fp8Head(lanes: lanes)
            })
        }

        // Warm each arm once (the table, the clock and the pipeline), then time
        // BATCHED dispatches in a rotated order and take the median.
        //
        // One dispatch per window is not measurable here: a head is 2-3 ms and
        // the gap between arms is longer than the dispatch, so the GPU clock
        // ramps down between windows and one 2 ms read lands anywhere from 1.0
        // to 4.7 ms -- the arm that ran first on an idle GPU wins on ramp alone
        // (the first cut of this probe read exactly that way). Sixteen
        // back-to-back dispatches make a 30-40 ms window the clock can settle in.
        for arm in arms { _ = try arm.run() }
        let batch = 16
        let rounds = 4
        var samples: [String: [Double]] = [:]
        var logits: [String: [Float]] = [:]
        for round in 0..<rounds {
            for offset in 0..<arms.count {
                let arm = arms[(offset + round) % arms.count]
                let began = CFAbsoluteTimeGetCurrent()
                var produced: [Float] = []
                for _ in 0..<batch { produced = try arm.run() }
                let seconds = CFAbsoluteTimeGetCurrent() - began
                samples[arm.name, default: []].append(seconds / Double(batch))
                logits[arm.name] = produced
                print(
                    "🔎 [inkling2 head price] round \(round) \(arm.name): "
                        + "\(String(format: "%.4f", 1_000 * seconds / Double(batch))) ms"
                )
            }
        }
        for arm in arms {
            let measured = (samples[arm.name] ?? []).sorted()
            guard !measured.isEmpty, let produced = logits[arm.name] else { continue }
            let seconds = measured[measured.count / 2]
            let worst = zip(produced, reference).reduce(Float(0)) { Swift.max($0, abs($1.0 - $1.1)) }
            let producedArgmax = produced.indices.max { produced[$0] < produced[$1] }
            let referenceArgmax = reference.indices.max { reference[$0] < reference[$1] }
            let overlap8 = Set(topK(produced, 8)).intersection(topK(reference, 8)).count
            let overlap32 = Set(topK(produced, 32)).intersection(topK(reference, 32)).count
            print(
                "🔎 [inkling2 head price] \(arm.name): "
                    + "\(String(format: "%.4f", seconds)) s, "
                    + "\(String(format: "%.0f", arm.bytes / 1e9 / seconds)) GB/s, "
                    + "worst \(String(format: "%.5f", worst)) "
                    + "(\(String(format: "%.2e", worst / referenceScale)) relative), "
                    + "argmax \(producedArgmax == referenceArgmax ? "same" : "MOVED"), "
                    + "top8 \(overlap8)/8, top32 \(overlap32)/32"
            )
            // A lane count cannot move the answer: the same bytes through the same
            // dot product in a different reduction order. The precision arms are
            // held only to the shape of the answer here -- their gate is the
            // greedy continuation over a real walk, not a per-logit bar.
            if arm.name.hasPrefix("bf16") {
                XCTAssertEqual(producedArgmax, referenceArgmax, "\(arm.name) argmax")
                XCTAssertEqual(overlap8, 8, "\(arm.name) top eight")
            } else {
                XCTAssertGreaterThanOrEqual(overlap8, 4, "\(arm.name) keeps half the top eight")
            }
        }
        XCTAssertGreaterThan(store.bytes, 0)
    }
}
