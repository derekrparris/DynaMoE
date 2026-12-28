//
//  NemoChonkKernelThroughputTests.swift
//  DynaMoE
//
//  What the NemoChonk kernels actually reach, isolated from the graph.
//
//  A decode position reads ~8.4 GB of dense weights plus ~0.94 GB of routed
//  experts. Whether that is a bandwidth ceiling or a kernel-shape ceiling is a
//  question only a measurement answers, so this runs each shape the graph
//  dispatches over the checkpoint's own buffers and reports GB/s.
//
//  Every arm puts K dispatches in ONE command buffer and divides the wall by K,
//  so the commit+wait round trip is amortized out and what is left is the
//  kernel. The round trip itself is measured separately, because the graph
//  pays it 37 times per position.
//
//  Opt-in: it loads the 63 GB checkpoint.
//

import XCTest
import Metal
@testable import DynaMoE

final class NemoChonkKernelThroughputTests: XCTestCase {

    static let optInMarker = "/tmp/dynamoe_nemochonk_tool_turn"

    private var engine: DynaMoeEngine?

    private func snapshot() throws -> URL {
        let hub = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(
                ".cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots"
            )
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: hub, includingPropertiesForKeys: nil
        ) else { throw XCTSkip("the NemoChonk hub directory is missing") }
        guard let snapshot = entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
            .first(where: {
                nemoChonkSnapshotIsComplete($0)
            }) else { throw XCTSkip("the NemoChonk snapshot is not downloaded") }
        return snapshot
    }

    private func report(_ label: String, bytesPerDispatch: Int, dispatches: Int, seconds: Double) {
        let per = seconds / Double(dispatches)
        let gbs = Double(bytesPerDispatch) / per / 1e9
        print(String(format: "🔎 [nemochonk kernel] %@: %.3f ms/dispatch, %.0f GB/s",
                     label, per * 1000, gbs))
    }

    func testTheKernelShapesThroughput() throws {
        guard FileManager.default.fileExists(atPath: Self.optInMarker) else {
            throw XCTSkip("opt-in: touch \(Self.optInMarker) to run the real-checkpoint gate")
        }
        let directory = try snapshot()
        let engine = try DynaMoeEngine(filePath: directory.path)
        self.engine = engine
        let summary = try engine.getSummary()
        let config = try NemoChonkConfig.decode(
            contentsOf: directory.appendingPathComponent("params.json")
        )
        let catalog = NemoChonkWeightCatalog(metadata: summary.tensors)
        guard let device = MTLCreateSystemDefaultDevice(),
              let library = device.makeDefaultLibrary(),
              let queue = device.makeCommandQueue() else { throw XCTSkip("no Metal device") }
        let segmented = try InferenceEngine.segmentShardsForMetal(
            summary, maxBufferLength: UInt64(device.maxBufferLength)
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
        let forward = try NemoChonkMetalForward(
            config: config, catalog: catalog, shardBuffers: buffers,
            device: device, commandQueue: queue, library: library, maxPositions: 64
        )

        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            let fn = try XCTUnwrap(library.makeFunction(name: name), "no \(name)")
            return try device.makeComputePipelineState(function: fn)
        }
        let gemvRows = try pipeline(NemoChonkKernels.bf16GemvRows)
        let mxfp4 = try pipeline(NemoChonkKernels.mxfp4Gemv)
        let mxfp4Down = try pipeline(NemoChonkKernels.mxfp4DownAccumulate)
        let mxfp4Rows = try pipeline(NemoChonkKernels.mxfp4GemvRows)
        let mxfp4DownRows = try pipeline(NemoChonkKernels.mxfp4DownAccumulateRows)

        let dim = config.dim
        let input = try XCTUnwrap(device.makeBuffer(length: dim * 4, options: .storageModeShared))
        let output = try XCTUnwrap(device.makeBuffer(
            length: config.vocabSize * 4, options: .storageModeShared))

        // One commit, K dispatches, then wait. Returns wall seconds.
        func timed(dispatches: Int, iterations: Int,
                   _ encode: (MTLComputeCommandEncoder) -> Void) -> Double {
            func once() {
                guard let commandBuffer = queue.makeCommandBuffer(),
                      let encoder = commandBuffer.makeComputeCommandEncoder() else {
                    XCTFail("could not create a command buffer for \(dispatches) dispatches")
                    return
                }
                for _ in 0..<dispatches { encode(encoder) }
                encoder.endEncoding()
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                XCTAssertNil(commandBuffer.error, "a GPU dispatch failed")
            }
            for _ in 0..<2 { once() }
            let started = CFAbsoluteTimeGetCurrent()
            for _ in 0..<iterations { once() }
            return (CFAbsoluteTimeGetCurrent() - started) / Double(iterations)
        }

        // The round trip itself.
        let emptyRoundTrip = timed(dispatches: 1, iterations: 200) { encoder in
            encoder.setComputePipelineState(gemvRows)
        }
        print(String(format: "🔎 [nemochonk kernel] empty commit+wait: %.3f ms",
                     emptyRoundTrip * 1000))

        // ---- BF16 GEMV (the dense trunk + the head) ----
        func gemvArm(_ label: String, weight name: String, inDim: Int, outDim: Int,
                     lanes: Int, dispatches: Int, iterations: Int) throws {
            let tensor = try forward.weights.tensor(name)
            var weightOffset = tensor.offset
            var inDimension = UInt32(inDim)
            var outDimension = UInt32(outDim)
            var zero: UInt32 = 0
            let seconds = timed(dispatches: dispatches, iterations: iterations) { encoder in
                encoder.setComputePipelineState(gemvRows)
                encoder.setBuffer(tensor.buffer, offset: 0, index: 0)
                encoder.setBuffer(input, offset: 0, index: 1)
                encoder.setBuffer(output, offset: 0, index: 2)
                encoder.setBytes(&weightOffset, length: 8, index: 3)
                encoder.setBytes(&inDimension, length: 4, index: 4)
                encoder.setBytes(&outDimension, length: 4, index: 5)
                encoder.setBytes(&zero, length: 4, index: 6)
                encoder.setBytes(&zero, length: 4, index: 7)
                encoder.setThreadgroupMemoryLength(
                    NemoChonkMetalForward.reductionStagingBytes(lanes: lanes), index: 0)
                encoder.dispatchThreadgroups(
                    MTLSize(width: outDim, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: lanes, height: 1, depth: 1))
            }
            report(label, bytesPerDispatch: outDim * inDim * 2,
                   dispatches: dispatches, seconds: seconds)
        }

        for lanes in [32, 64, 128] {
            try gemvArm("head 262144x3072 lanes=\(lanes)", weight: "output.weight",
                        inDim: dim, outDim: config.vocabSize, lanes: lanes,
                        dispatches: 4, iterations: 3)
        }
        for lanes in [32, 64, 128] {
            try gemvArm("wq 3072x3072 lanes=\(lanes)", weight: "layers.0.attention.wq.weight",
                        inDim: dim, outDim: dim, lanes: lanes, dispatches: 16, iterations: 5)
        }
        for lanes in [32, 64, 128] {
            try gemvArm("ffn.w1 12288x3072 lanes=\(lanes)", weight: "layers.1.ffn.ffn.w1.weight",
                        inDim: dim, outDim: config.hiddenDim, lanes: lanes,
                        dispatches: 8, iterations: 5)
        }

        // ---- MXFP4 expert GEMV (the routed mixture) ----
        let bank = try forward.weights.expert("layers.12.experts.0.w1.weight")
        let w1Bytes = config.moe.expertHiddenDim * (config.moe.expertLatentDim / 2)
            + config.moe.expertHiddenDim * (config.moe.expertLatentDim / 32)
        let expertInput = try XCTUnwrap(device.makeBuffer(
            length: config.moe.expertLatentDim * 4, options: .storageModeShared))
        let expertOutput = try XCTUnwrap(device.makeBuffer(
            length: config.moe.expertHiddenDim * 4, options: .storageModeShared))
        do {
            var weightOffset = bank.weightOffset
            var scaleOffset = bank.scaleOffset
            var inDimension = UInt32(config.moe.expertLatentDim)
            var outDimension = UInt32(config.moe.expertHiddenDim)
            let seconds = timed(dispatches: 32, iterations: 5) { encoder in
                encoder.setComputePipelineState(mxfp4)
                encoder.setBuffer(bank.weight, offset: 0, index: 0)
                encoder.setBuffer(bank.scale, offset: 0, index: 1)
                encoder.setBuffer(expertInput, offset: 0, index: 2)
                encoder.setBuffer(expertOutput, offset: 0, index: 3)
                encoder.setBytes(&weightOffset, length: 8, index: 4)
                encoder.setBytes(&scaleOffset, length: 8, index: 5)
                encoder.setBytes(&inDimension, length: 4, index: 6)
                encoder.setBytes(&outDimension, length: 4, index: 7)
                encoder.dispatchThreads(
                    MTLSize(width: config.moe.expertHiddenDim, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            report("expert w1 4096x768 mxfp4 (one thread/row)",
                   bytesPerDispatch: w1Bytes, dispatches: 32, seconds: seconds)
        }
        let bank2 = try forward.weights.expert("layers.12.experts.0.w2.weight")
        let w2Bytes = config.moe.expertLatentDim * (config.moe.expertHiddenDim / 2)
            + config.moe.expertLatentDim * (config.moe.expertHiddenDim / 32)
        let downInput = try XCTUnwrap(device.makeBuffer(
            length: config.moe.expertHiddenDim * 4, options: .storageModeShared))
        let downOutput = try XCTUnwrap(device.makeBuffer(
            length: config.moe.expertLatentDim * 4, options: .storageModeShared))
        do {
            var weightOffset = bank2.weightOffset
            var scaleOffset = bank2.scaleOffset
            var inDimension = UInt32(config.moe.expertHiddenDim)
            var outDimension = UInt32(config.moe.expertLatentDim)
            var routingWeight: Float = 1
            let seconds = timed(dispatches: 32, iterations: 5) { encoder in
                encoder.setComputePipelineState(mxfp4Down)
                encoder.setBuffer(bank2.weight, offset: 0, index: 0)
                encoder.setBuffer(bank2.scale, offset: 0, index: 1)
                encoder.setBuffer(downInput, offset: 0, index: 2)
                encoder.setBuffer(downOutput, offset: 0, index: 3)
                encoder.setBytes(&weightOffset, length: 8, index: 4)
                encoder.setBytes(&scaleOffset, length: 8, index: 5)
                encoder.setBytes(&inDimension, length: 4, index: 6)
                encoder.setBytes(&outDimension, length: 4, index: 7)
                encoder.setBytes(&routingWeight, length: 4, index: 8)
                encoder.dispatchThreads(
                    MTLSize(width: config.moe.expertLatentDim, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            report("expert w2 768x4096 mxfp4 (one thread/row)",
                   bytesPerDispatch: w2Bytes, dispatches: 32, seconds: seconds)
        }

        // ---- The coalesced forms: one threadgroup per output row ----
        for lanes in [32, 64, 128] {
            var weightOffset = bank.weightOffset
            var scaleOffset = bank.scaleOffset
            var inDimension = UInt32(config.moe.expertLatentDim)
            var outDimension = UInt32(config.moe.expertHiddenDim)
            let seconds = timed(dispatches: 32, iterations: 5) { encoder in
                encoder.setComputePipelineState(mxfp4Rows)
                encoder.setBuffer(bank.weight, offset: 0, index: 0)
                encoder.setBuffer(bank.scale, offset: 0, index: 1)
                encoder.setBuffer(expertInput, offset: 0, index: 2)
                encoder.setBuffer(expertOutput, offset: 0, index: 3)
                encoder.setBytes(&weightOffset, length: 8, index: 4)
                encoder.setBytes(&scaleOffset, length: 8, index: 5)
                encoder.setBytes(&inDimension, length: 4, index: 6)
                encoder.setBytes(&outDimension, length: 4, index: 7)
                encoder.setThreadgroupMemoryLength(
                    NemoChonkMetalForward.reductionStagingBytes(lanes: lanes), index: 0)
                encoder.dispatchThreadgroups(
                    MTLSize(width: config.moe.expertHiddenDim, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: lanes, height: 1, depth: 1))
            }
            report("expert w1 4096x768 mxfp4 rows lanes=\(lanes)",
                   bytesPerDispatch: w1Bytes, dispatches: 32, seconds: seconds)
        }
        for lanes in [32, 64, 128] {
            var weightOffset = bank2.weightOffset
            var scaleOffset = bank2.scaleOffset
            var inDimension = UInt32(config.moe.expertHiddenDim)
            var outDimension = UInt32(config.moe.expertLatentDim)
            var routingWeight: Float = 1
            let seconds = timed(dispatches: 32, iterations: 5) { encoder in
                encoder.setComputePipelineState(mxfp4DownRows)
                encoder.setBuffer(bank2.weight, offset: 0, index: 0)
                encoder.setBuffer(bank2.scale, offset: 0, index: 1)
                encoder.setBuffer(downInput, offset: 0, index: 2)
                encoder.setBuffer(downOutput, offset: 0, index: 3)
                encoder.setBytes(&weightOffset, length: 8, index: 4)
                encoder.setBytes(&scaleOffset, length: 8, index: 5)
                encoder.setBytes(&inDimension, length: 4, index: 6)
                encoder.setBytes(&outDimension, length: 4, index: 7)
                encoder.setBytes(&routingWeight, length: 4, index: 8)
                encoder.setThreadgroupMemoryLength(
                    NemoChonkMetalForward.reductionStagingBytes(lanes: lanes), index: 0)
                encoder.dispatchThreadgroups(
                    MTLSize(width: config.moe.expertLatentDim, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: lanes, height: 1, depth: 1))
            }
            report("expert w2 768x4096 mxfp4 rows lanes=\(lanes)",
                   bytesPerDispatch: w2Bytes, dispatches: 32, seconds: seconds)
        }

        // ---- The sparse attention kernels, at a 2,048-row selection ----
        let nHeads = config.nHeads
        let headDim = config.headDim
        let selectedCount = min(config.dsa.topk, 2048)
        let q = try XCTUnwrap(device.makeBuffer(
            length: nHeads * headDim * 4, options: .storageModeShared))
        let kCache = try XCTUnwrap(device.makeBuffer(
            length: 2048 * headDim * 4, options: .storageModeShared))
        let selected = try XCTUnwrap(device.makeBuffer(
            length: selectedCount * 4, options: .storageModeShared))
        let logits = try XCTUnwrap(device.makeBuffer(
            length: nHeads * selectedCount * 4, options: .storageModeShared))
        let attn = try XCTUnwrap(device.makeBuffer(
            length: nHeads * headDim * 4, options: .storageModeShared))
        let scoresPipeline = try pipeline(NemoChonkKernels.sparseAttentionScores)
        let valuesPipeline = try pipeline(NemoChonkKernels.sparseAttentionValues)
        let valuesRowsPipeline = try pipeline(NemoChonkKernels.sparseAttentionValuesRows)
        do {
            var headCount = UInt32(nHeads)
            var headDimValue = UInt32(headDim)
            var selectedValue = UInt32(selectedCount)
            var scale: Float = 1 / sqrtf(Float(headDim))
            let seconds = timed(dispatches: 16, iterations: 5) { encoder in
                encoder.setComputePipelineState(scoresPipeline)
                encoder.setBuffer(q, offset: 0, index: 0)
                encoder.setBuffer(kCache, offset: 0, index: 1)
                encoder.setBuffer(selected, offset: 0, index: 2)
                encoder.setBytes(&headCount, length: 4, index: 3)
                encoder.setBytes(&headDimValue, length: 4, index: 4)
                encoder.setBytes(&selectedValue, length: 4, index: 5)
                encoder.setBytes(&scale, length: 4, index: 6)
                encoder.setBuffer(logits, offset: 0, index: 7)
                encoder.dispatchThreads(
                    MTLSize(width: nHeads * selectedCount, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            report("sparse attention scores 16h x 2048 rows",
                   bytesPerDispatch: nHeads * selectedCount * headDim * 4,
                   dispatches: 16, seconds: seconds)
        }
        do {
            var headCount = UInt32(nHeads)
            var headDimValue = UInt32(headDim)
            var selectedValue = UInt32(selectedCount)
            let seconds = timed(dispatches: 16, iterations: 5) { encoder in
                encoder.setComputePipelineState(valuesPipeline)
                encoder.setBuffer(logits, offset: 0, index: 0)
                encoder.setBuffer(kCache, offset: 0, index: 1)
                encoder.setBuffer(selected, offset: 0, index: 2)
                encoder.setBytes(&headCount, length: 4, index: 3)
                encoder.setBytes(&headDimValue, length: 4, index: 4)
                encoder.setBytes(&selectedValue, length: 4, index: 5)
                encoder.setBuffer(attn, offset: 0, index: 6)
                encoder.dispatchThreads(
                    MTLSize(width: nHeads * headDim, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            report("sparse attention values 16h x 2048 rows",
                   bytesPerDispatch: nHeads * selectedCount * headDim * 4,
                   dispatches: 16, seconds: seconds)
        }

        for lanes in [32, 64, 128] {
            var headCount = UInt32(nHeads)
            var headDimValue = UInt32(headDim)
            var selectedValue = UInt32(selectedCount)
            let seconds = timed(dispatches: 16, iterations: 5) { encoder in
                encoder.setComputePipelineState(valuesRowsPipeline)
                encoder.setBuffer(logits, offset: 0, index: 0)
                encoder.setBuffer(kCache, offset: 0, index: 1)
                encoder.setBuffer(selected, offset: 0, index: 2)
                encoder.setBytes(&headCount, length: 4, index: 3)
                encoder.setBytes(&headDimValue, length: 4, index: 4)
                encoder.setBytes(&selectedValue, length: 4, index: 5)
                encoder.setBuffer(attn, offset: 0, index: 6)
                encoder.setThreadgroupMemoryLength(
                    NemoChonkMetalForward.reductionStagingBytes(lanes: lanes), index: 0)
                encoder.dispatchThreadgroups(
                    MTLSize(width: nHeads * headDim, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: lanes, height: 1, depth: 1))
            }
            report("sparse attention values rows lanes=\(lanes)",
                   bytesPerDispatch: nHeads * selectedCount * headDim * 4,
                   dispatches: 16, seconds: seconds)
        }

        // ---- GDP Householder: 24 heads x 64 vDim threads, qkDim 128, 3 steps ----
        let gdp = config.gdp
        let state = try XCTUnwrap(device.makeBuffer(
            length: gdp.nVHeads * gdp.vHeadDim * gdp.qkHeadDim * 4, options: .storageModeShared))
        let alpha = try XCTUnwrap(device.makeBuffer(length: gdp.nVHeads * 4, options: .storageModeShared))
        let beta = try XCTUnwrap(device.makeBuffer(
            length: gdp.nVHeads * gdp.numHouseholder * 4, options: .storageModeShared))
        let kq = try XCTUnwrap(device.makeBuffer(
            length: gdp.nQKHeads * gdp.numHouseholder * gdp.qkHeadDim * 4, options: .storageModeShared))
        let conv = try XCTUnwrap(device.makeBuffer(
            length: (gdp.nQKHeads * gdp.qkHeadDim + gdp.nQKHeads * gdp.numHouseholder * gdp.qkHeadDim
                     + gdp.nVHeads * gdp.numHouseholder * gdp.vHeadDim) * 4, options: .storageModeShared))
        let qh = try XCTUnwrap(device.makeBuffer(
            length: gdp.nQKHeads * gdp.qkHeadDim * 4, options: .storageModeShared))
        let gdpOut = try XCTUnwrap(device.makeBuffer(
            length: gdp.nVHeads * gdp.vHeadDim * 4, options: .storageModeShared))
        let householderPipeline = try pipeline(NemoChonkKernels.gdpHouseholder)
        do {
            var vOffset = UInt32(gdp.nQKHeads * gdp.qkHeadDim
                + gdp.nQKHeads * gdp.numHouseholder * gdp.qkHeadDim)
            var vHeadsValue = UInt32(gdp.nVHeads)
            var vDimValue = UInt32(gdp.vHeadDim)
            var qkDimValue = UInt32(gdp.qkHeadDim)
            var householderValue = UInt32(gdp.numHouseholder)
            var scale: Float = 1 / sqrtf(Float(gdp.qkHeadDim))
            let seconds = timed(dispatches: 32, iterations: 5) { encoder in
                encoder.setComputePipelineState(householderPipeline)
                encoder.setBuffer(state, offset: 0, index: 0)
                encoder.setBuffer(alpha, offset: 0, index: 1)
                encoder.setBuffer(beta, offset: 0, index: 2)
                encoder.setBuffer(kq, offset: 0, index: 3)
                encoder.setBuffer(conv, offset: 0, index: 4)
                encoder.setBytes(&vOffset, length: 4, index: 5)
                encoder.setBuffer(qh, offset: 0, index: 6)
                encoder.setBuffer(gdpOut, offset: 0, index: 7)
                encoder.setBytes(&vHeadsValue, length: 4, index: 8)
                encoder.setBytes(&vDimValue, length: 4, index: 9)
                encoder.setBytes(&qkDimValue, length: 4, index: 10)
                encoder.setBytes(&householderValue, length: 4, index: 11)
                encoder.setBytes(&scale, length: 4, index: 12)
                encoder.dispatchThreads(
                    MTLSize(width: gdp.nVHeads * gdp.vHeadDim, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            report("gdp householder 24h x 64 vDim",
                   bytesPerDispatch: gdp.nVHeads * gdp.vHeadDim * gdp.qkHeadDim * 4,
                   dispatches: 32, seconds: seconds)
        }

        // ---- The indexer scores over a 2,048-position context ----
        let indexerPipeline = try pipeline(NemoChonkKernels.indexerScores)
        let indexerQ = try XCTUnwrap(device.makeBuffer(
            length: config.dsa.nHeads * config.dsa.headDim * 4, options: .storageModeShared))
        let indexerK = try XCTUnwrap(device.makeBuffer(
            length: 2048 * config.dsa.headDim * 4, options: .storageModeShared))
        let indexerW = try XCTUnwrap(device.makeBuffer(
            length: config.dsa.nHeads * 4, options: .storageModeShared))
        let indexerScores = try XCTUnwrap(device.makeBuffer(length: 2048 * 4, options: .storageModeShared))
        do {
            var nHeadCount = UInt32(config.dsa.nHeads)
            var indexerHeadDim = UInt32(config.dsa.headDim)
            var positionCount = UInt32(2048)
            var weightsScale: Float = (1 / sqrtf(Float(config.dsa.headDim)))
                * (1 / sqrtf(Float(config.dsa.nHeads)))
            let seconds = timed(dispatches: 16, iterations: 5) { encoder in
                encoder.setComputePipelineState(indexerPipeline)
                encoder.setBuffer(indexerQ, offset: 0, index: 0)
                encoder.setBuffer(indexerK, offset: 0, index: 1)
                encoder.setBuffer(indexerW, offset: 0, index: 2)
                encoder.setBytes(&nHeadCount, length: 4, index: 3)
                encoder.setBytes(&indexerHeadDim, length: 4, index: 4)
                encoder.setBytes(&positionCount, length: 4, index: 5)
                encoder.setBytes(&weightsScale, length: 4, index: 6)
                encoder.setBuffer(indexerScores, offset: 0, index: 7)
                encoder.dispatchThreads(
                    MTLSize(width: 2048, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            report("indexer scores 2048 positions x 4 heads",
                   bytesPerDispatch: 2048 * config.dsa.headDim * 4,
                   dispatches: 16, seconds: seconds)
        }
        XCTAssertGreaterThan(emptyRoundTrip, 0, "the empty round trip was measured")
        // The arms above are timings. Check the head GEMV actually computes:
        // a known all-ones input against the BF16 head gives a finite,
        // non-zero output row with no command buffer error.
        do {
            let tensor = try forward.weights.tensor("output.weight")
            let inputValues = input.contents().assumingMemoryBound(to: Float.self)
            for i in 0..<dim { inputValues[i] = 1 }
            let outputValues = output.contents().assumingMemoryBound(to: Float.self)
            for i in 0..<config.vocabSize { outputValues[i] = 0 }
            var weightOffset = tensor.offset
            var inDimension = UInt32(dim)
            var outDimension = UInt32(config.vocabSize)
            var zero: UInt32 = 0
            let lanes = 64
            guard let commandBuffer = queue.makeCommandBuffer(),
                  let encoder = commandBuffer.makeComputeCommandEncoder() else {
                return XCTFail("could not create a command buffer for the head GEMV check")
            }
            encoder.setComputePipelineState(gemvRows)
            encoder.setBuffer(tensor.buffer, offset: 0, index: 0)
            encoder.setBuffer(input, offset: 0, index: 1)
            encoder.setBuffer(output, offset: 0, index: 2)
            encoder.setBytes(&weightOffset, length: 8, index: 3)
            encoder.setBytes(&inDimension, length: 4, index: 4)
            encoder.setBytes(&outDimension, length: 4, index: 5)
            encoder.setBytes(&zero, length: 4, index: 6)
            encoder.setBytes(&zero, length: 4, index: 7)
            encoder.setThreadgroupMemoryLength(
                NemoChonkMetalForward.reductionStagingBytes(lanes: lanes), index: 0)
            encoder.dispatchThreadgroups(
                MTLSize(width: config.vocabSize, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: lanes, height: 1, depth: 1))
            encoder.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            XCTAssertNil(commandBuffer.error, "the head GEMV failed")
            var nonZero = 0
            var allFinite = true
            for i in 0..<config.vocabSize {
                if !outputValues[i].isFinite { allFinite = false }
                if outputValues[i] != 0 { nonZero += 1 }
            }
            XCTAssertTrue(allFinite, "the head GEMV produced a non-finite value")
            XCTAssertGreaterThan(nonZero, 0, "the head GEMV produced no output")
        }
    }
    /// What a dispatch costs when the work in it is nothing, and what the
    /// machine's read bandwidth actually is.
    func testDispatchOverheadAndBandwidthCeiling() throws {
        guard FileManager.default.fileExists(atPath: Self.optInMarker) else {
            throw XCTSkip("opt-in: touch \(Self.optInMarker) to run the real-checkpoint gate")
        }
        guard let device = MTLCreateSystemDefaultDevice(),
              let library = device.makeDefaultLibrary(),
              let queue = device.makeCommandQueue() else { throw XCTSkip("no Metal device") }
        let clearFn = try XCTUnwrap(library.makeFunction(name: NemoChonkKernels.clear))
        let clear = try device.makeComputePipelineState(function: clearFn)

        // 1. N dispatches in ONE command buffer, each clearing 1 float.
        let tiny = try XCTUnwrap(device.makeBuffer(length: 4, options: .storageModeShared))
        func manyDispatches(_ n: Int) -> Double {
            func once() {
                guard let cb = queue.makeCommandBuffer(),
                      let enc = cb.makeComputeCommandEncoder() else { return }
                enc.setComputePipelineState(clear)
                enc.setBuffer(tiny, offset: 0, index: 0)
                var count: UInt32 = 1
                enc.setBytes(&count, length: 4, index: 1)
                for _ in 0..<n {
                    enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                }
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
            }
            for _ in 0..<2 { once() }
            let started = CFAbsoluteTimeGetCurrent()
            for _ in 0..<10 { once() }
            return (CFAbsoluteTimeGetCurrent() - started) / 10
        }
        let d1 = manyDispatches(1)
        let d100 = manyDispatches(100)
        let d1000 = manyDispatches(1000)
        print(String(format: "🔎 [nemochonk dispatch] 1: %.3f ms, 100: %.3f ms, 1000: %.3f ms "
                     + "-> %.2f us/dispatch",
                     d1 * 1000, d100 * 1000, d1000 * 1000, (d1000 - d1) / 999 * 1e6))
        XCTAssertGreaterThan(d1000, d1, "1,000 dispatches must take longer than 1")

        // 2. A pure read: clear a 256 MB buffer, i.e. write bandwidth.
        let big = try XCTUnwrap(device.makeBuffer(length: 256 << 20, options: .storageModePrivate))
        func clearBig() -> Double {
            func once() {
                guard let cb = queue.makeCommandBuffer(),
                      let enc = cb.makeComputeCommandEncoder() else { return }
                enc.setComputePipelineState(clear)
                enc.setBuffer(big, offset: 0, index: 0)
                var count = UInt32(256 << 20) / 4
                enc.setBytes(&count, length: 4, index: 1)
                enc.dispatchThreads(MTLSize(width: Int(count), height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
            }
            for _ in 0..<2 { once() }
            let started = CFAbsoluteTimeGetCurrent()
            for _ in 0..<5 { once() }
            return (CFAbsoluteTimeGetCurrent() - started) / 5
        }
        let seconds = clearBig()
        print(String(format: "🔎 [nemochonk bandwidth] 256 MB write: %.2f ms, %.0f GB/s",
                     seconds * 1000, Double(256 << 20) / seconds / 1e9))
        XCTAssertGreaterThan(seconds, 0, "the 256 MB write was measured")
        XCTAssertGreaterThan(
            Double(256 << 20) / seconds / 1e9, 1.0,
            "a 256 MB write at less than 1 GB/s is a broken dispatch"
        )
    }

    /// The small kernels the graph dispatches many times per position: what
    /// each costs in situ, so the GPU window that is not a GEMV can be
    /// attributed rather than guessed at.
    func testTheSmallKernelsInSitu() throws {
        guard FileManager.default.fileExists(atPath: Self.optInMarker) else {
            throw XCTSkip("opt-in: touch \(Self.optInMarker) to run the real-checkpoint gate")
        }
        let directory = try snapshot()
        let engine = try DynaMoeEngine(filePath: directory.path)
        self.engine = engine
        let summary = try engine.getSummary()
        let config = try NemoChonkConfig.decode(
            contentsOf: directory.appendingPathComponent("params.json")
        )
        let catalog = NemoChonkWeightCatalog(metadata: summary.tensors)
        guard let device = MTLCreateSystemDefaultDevice(),
              let library = device.makeDefaultLibrary(),
              let queue = device.makeCommandQueue() else { throw XCTSkip("no Metal device") }
        let segmented = try InferenceEngine.segmentShardsForMetal(
            summary, maxBufferLength: UInt64(device.maxBufferLength)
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
        let forward = try NemoChonkMetalForward(
            config: config, catalog: catalog, shardBuffers: buffers,
            device: device, commandQueue: queue, library: library, maxPositions: 64
        )
        _ = forward
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            let fn = try XCTUnwrap(library.makeFunction(name: name), "no \(name)")
            return try device.makeComputePipelineState(function: fn)
        }
        func timed(dispatches: Int, iterations: Int,
                   _ encode: (MTLComputeCommandEncoder) -> Void) -> Double {
            func once() {
                guard let cb = queue.makeCommandBuffer(),
                      let enc = cb.makeComputeCommandEncoder() else {
                    XCTFail("could not create a command buffer for \(dispatches) dispatches")
                    return
                }
                for _ in 0..<dispatches { encode(enc) }
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                XCTAssertNil(cb.error, "a GPU dispatch failed")
            }
            for _ in 0..<2 { once() }
            let started = CFAbsoluteTimeGetCurrent()
            for _ in 0..<iterations { once() }
            return (CFAbsoluteTimeGetCurrent() - started) / Double(iterations) / Double(dispatches)
        }
        let dim = config.dim
        let gdp = config.gdp
        let buf = { (n: Int) in try XCTUnwrap(device.makeBuffer(
            length: max(1, n) * 4, options: .storageModeShared)) }

        // wide residual read: one threadgroup per position of the block. The
        // kernel takes `slots` and a threadgroup position, so a block of eight
        // is ONE dispatch of eight threadgroups instead of eight dispatches of
        // one -- the graph's largest single dispatch consumer at 25,856.
        do {
            let slots = NemoChonkMetalForward.maxBlockSlots
            let streams = try buf(slots * config.wideResidual.numResiduals * dim)
            let out = try buf(slots * dim)
            let logit = try buf(8)
            let gain = try buf(dim)
            let p = try pipeline(NemoChonkKernels.wideResidualRead)
            var lo: UInt64 = 0, go: UInt64 = 0
            var d = UInt32(dim), r = UInt32(config.wideResidual.numResiduals)
            var eps = config.normEps
            var slotCount = UInt32(slots)
            let s = timed(dispatches: 64, iterations: 5) { enc in
                enc.setComputePipelineState(p)
                enc.setBuffer(streams, offset: 0, index: 0)
                enc.setBuffer(logit, offset: 0, index: 1)
                enc.setBytes(&lo, length: 8, index: 2)
                enc.setBuffer(gain, offset: 0, index: 3)
                enc.setBytes(&go, length: 8, index: 4)
                enc.setBuffer(out, offset: 0, index: 5)
                enc.setBytes(&d, length: 4, index: 6)
                enc.setBytes(&r, length: 4, index: 7)
                enc.setBytes(&eps, length: 4, index: 8)
                enc.setBytes(&slotCount, length: 4, index: 9)
                enc.setThreadgroupMemoryLength(
                    NemoChonkMetalForward.reductionStagingBytes(lanes: 256), index: 0)
                enc.dispatchThreadgroups(MTLSize(width: slots, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            print(String(format: "🔎 [nemochonk small] wide residual read (%d slots): %.4f ms",
                         slots, s * 1000))
        }
        // wide residual write: `slots * numResiduals * dim` threads in ONE
        // dispatch, the slot being the high part of the flat index.
        do {
            let slots = NemoChonkMetalForward.maxBlockSlots
            let streams = try buf(slots * config.wideResidual.numResiduals * dim)
            let upd = try buf(slots * dim)
            let logit = try buf(8)
            let p = try pipeline(NemoChonkKernels.wideResidualWrite)
            var wo: UInt64 = 0, ro: UInt64 = 0
            var d = UInt32(dim), r = UInt32(config.wideResidual.numResiduals)
            var mf = config.wideResidual.maxForget
            var slotCount = UInt32(slots)
            let s = timed(dispatches: 64, iterations: 5) { enc in
                enc.setComputePipelineState(p)
                enc.setBuffer(streams, offset: 0, index: 0)
                enc.setBuffer(upd, offset: 0, index: 1)
                enc.setBuffer(logit, offset: 0, index: 2)
                enc.setBytes(&wo, length: 8, index: 3)
                enc.setBuffer(logit, offset: 0, index: 4)
                enc.setBytes(&ro, length: 8, index: 5)
                enc.setBytes(&d, length: 4, index: 6)
                enc.setBytes(&r, length: 4, index: 7)
                enc.setBytes(&mf, length: 4, index: 8)
                enc.setBytes(&slotCount, length: 4, index: 9)
                enc.dispatchThreads(
                    MTLSize(width: slots * config.wideResidual.numResiduals * dim,
                            height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            print(String(format: "🔎 [nemochonk small] wide residual write (%d slots): %.4f ms",
                         slots, s * 1000))
        }

        // gdp conv silu: channels = qDim + kDim + vDimTotal
        do {
            let qDim = gdp.nQKHeads * gdp.qkHeadDim
            let kDim = gdp.nQKHeads * gdp.numHouseholder * gdp.qkHeadDim
            let vDimTotal = gdp.nVHeads * gdp.numHouseholder * gdp.vHeadDim
            let channels = qDim + kDim + vDimTotal
            let input = try buf(channels)
            let weight = try buf(channels * 4)
            let state = try buf(channels * 3)
            let output = try buf(channels)
            let p = try pipeline(NemoChonkKernels.gdpConvSilu)
            var wo: UInt64 = 0, so: UInt32 = 0, oo: UInt32 = 0, ch = UInt32(channels)
            let s = timed(dispatches: 64, iterations: 5) { enc in
                enc.setComputePipelineState(p)
                enc.setBuffer(input, offset: 0, index: 0)
                enc.setBuffer(weight, offset: 0, index: 1)
                enc.setBytes(&wo, length: 8, index: 2)
                enc.setBuffer(state, offset: 0, index: 3)
                enc.setBytes(&so, length: 4, index: 4)
                enc.setBuffer(output, offset: 0, index: 5)
                enc.setBytes(&oo, length: 4, index: 6)
                enc.setBytes(&ch, length: 4, index: 7)
                enc.dispatchThreads(MTLSize(width: channels, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            print(String(format: "🔎 [nemochonk small] gdp conv silu (%d ch): %.4f ms", channels, s * 1000))
        }
        // gdp gated norm: vHeads threadgroups of 64
        do {
            let out = try buf(gdp.nVHeads * gdp.vHeadDim)
            let gate = try buf(gdp.nVHeads * gdp.vHeadDim)
            let normed = try buf(gdp.nVHeads * gdp.vHeadDim)
            let weight = try buf(gdp.nVHeads * gdp.vHeadDim)
            let p = try pipeline(NemoChonkKernels.gdpGatedNorm)
            var wo: UInt64 = 0, vd = UInt32(gdp.vHeadDim), eps = config.normEps
            let s = timed(dispatches: 64, iterations: 5) { enc in
                enc.setComputePipelineState(p)
                enc.setBuffer(out, offset: 0, index: 0)
                enc.setBuffer(gate, offset: 0, index: 1)
                enc.setBuffer(weight, offset: 0, index: 2)
                enc.setBytes(&wo, length: 8, index: 3)
                enc.setBuffer(normed, offset: 0, index: 4)
                enc.setBytes(&vd, length: 4, index: 5)
                enc.setBytes(&eps, length: 4, index: 6)
                enc.setThreadgroupMemoryLength(
                    NemoChonkMetalForward.reductionStagingBytes(lanes: 64), index: 0)
                enc.dispatchThreadgroups(MTLSize(width: gdp.nVHeads, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }
            print(String(format: "🔎 [nemochonk small] gdp gated norm: %.4f ms", s * 1000))
        }

        // l2 normalize: `slots` positions x 24*3 vectors of 128, one dispatch
        // of `slots * 72` threadgroups.
        do {
            let slots = NemoChonkMetalForward.maxBlockSlots
            let vectors = 24 * 3
            let input = try buf(slots * vectors * 128)
            let output = try buf(slots * vectors * 128)
            let p = try pipeline(NemoChonkKernels.l2Normalize)
            var io: UInt32 = 0, w = UInt32(128), eps: Float = 1e-6
            var perSlot = UInt32(vectors)
            var inStride = UInt32(vectors * 128), outStride = UInt32(vectors * 128)
            var slotCount = UInt32(slots)
            let s = timed(dispatches: 64, iterations: 5) { enc in
                enc.setComputePipelineState(p)
                enc.setBuffer(input, offset: 0, index: 0)
                enc.setBytes(&io, length: 4, index: 1)
                enc.setBuffer(output, offset: 0, index: 2)
                enc.setBytes(&w, length: 4, index: 3)
                enc.setBytes(&eps, length: 4, index: 4)
                enc.setBytes(&perSlot, length: 4, index: 5)
                enc.setBytes(&inStride, length: 4, index: 6)
                enc.setBytes(&outStride, length: 4, index: 7)
                enc.setBytes(&slotCount, length: 4, index: 8)
                enc.setThreadgroupMemoryLength(
                    NemoChonkMetalForward.reductionStagingBytes(lanes: 64), index: 0)
                enc.dispatchThreadgroups(MTLSize(width: slots * vectors, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }
            print(String(format: "🔎 [nemochonk small] l2 normalize (%d slots): %.4f ms",
                         slots, s * 1000))
        }
        // clamped relu2: 4096
        do {
            let values = try buf(4096)
            let p = try pipeline(NemoChonkKernels.clampedRelu2)
            var n = UInt32(4096), cs = config.squaredReluTanhClampScale
            let s = timed(dispatches: 64, iterations: 5) { enc in
                enc.setComputePipelineState(p)
                enc.setBuffer(values, offset: 0, index: 0)
                enc.setBytes(&n, length: 4, index: 1)
                enc.setBytes(&cs, length: 4, index: 2)
                enc.dispatchThreads(MTLSize(width: 4096, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            print(String(format: "🔎 [nemochonk small] clamped relu2 4096: %.4f ms", s * 1000))
        }
        // softmax rows: 16 rows of 2048
        do {
            let values = try buf(16 * 2048)
            let p = try pipeline(NemoChonkKernels.softmaxRows)
            var n = UInt32(2048)
            let s = timed(dispatches: 64, iterations: 5) { enc in
                enc.setComputePipelineState(p)
                enc.setBuffer(values, offset: 0, index: 0)
                enc.setBytes(&n, length: 4, index: 1)
                enc.setThreadgroupMemoryLength(
                    NemoChonkMetalForward.reductionStagingBytes(lanes: 64), index: 0)
                enc.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }
            print(String(format: "🔎 [nemochonk small] softmax 16 rows x 2048: %.4f ms", s * 1000))
        }
        // moe router: 1 threadgroup of 256, 512 experts, topk 10
        do {
            let logits = try buf(512)
            let biases = try buf(512)
            let selected = try XCTUnwrap(device.makeBuffer(length: 40, options: .storageModeShared))
            let weights = try buf(10)
            let p = try pipeline(NemoChonkKernels.moeRouter)
            var bo: UInt64 = 0, ne = UInt32(512), tk = UInt32(10), rs = config.moe.routedScale
            let s = timed(dispatches: 64, iterations: 5) { enc in
                enc.setComputePipelineState(p)
                enc.setBuffer(logits, offset: 0, index: 0)
                enc.setBuffer(biases, offset: 0, index: 1)
                enc.setBytes(&bo, length: 8, index: 2)
                enc.setBuffer(selected, offset: 0, index: 3)
                enc.setBuffer(weights, offset: 0, index: 4)
                enc.setBytes(&ne, length: 4, index: 5)
                enc.setBytes(&tk, length: 4, index: 6)
                enc.setBytes(&rs, length: 4, index: 7)
                enc.setThreadgroupMemoryLength(
                    NemoChonkMetalForward.threadgroupBytes(2 * 512 * 4), index: 0)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            print(String(format: "🔎 [nemochonk small] moe router (512 experts, topk 10): %.4f ms", s * 1000))
            XCTAssertGreaterThan(s, 0, "the router dispatch was measured")
            // The kernel produced a selection, not only a clock reading: 10
            // distinct in-range experts with finite positive weights.
            let selectedValues = selected.contents().assumingMemoryBound(to: UInt32.self)
            let weightValues = weights.contents().assumingMemoryBound(to: Float.self)
            var chosen: Set<UInt32> = []
            var weightSum: Float = 0
            for i in 0..<10 {
                XCTAssertLessThan(selectedValues[i], 512, "expert \(selectedValues[i]) out of range")
                chosen.insert(selectedValues[i])
                XCTAssertTrue(
                    weightValues[i].isFinite && weightValues[i] > 0,
                    "router weight \(weightValues[i]) is not a positive finite number"
                )
                weightSum += weightValues[i]
            }
            XCTAssertEqual(chosen.count, 10, "the top-k must pick 10 distinct experts")
            XCTAssertGreaterThan(weightSum, 0, "the router produced no weights")
        }
        XCTAssertGreaterThan(dim, 0)
    }

}
