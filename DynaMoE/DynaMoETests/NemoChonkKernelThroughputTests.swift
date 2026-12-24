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
                FileManager.default.fileExists(atPath: $0.appendingPathComponent("params.json").path)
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
                      let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
                for _ in 0..<dispatches { encode(encoder) }
                encoder.endEncoding()
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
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
    }
}
