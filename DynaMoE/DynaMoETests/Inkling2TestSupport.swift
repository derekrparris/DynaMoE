//
//  Inkling2TestSupport.swift
//  DynaMoE
//
//  Helpers the Inkling 2 suites share.
//

import Metal
import XCTest
@testable import DynaMoE

/// The summary the Metal side of a test must use: shards split to fit the GPU.
///
/// The CATALOG has to be built from the same summary the buffers were, because
/// a tensor's shard index and byte offsets are rewritten by segmentation. A
/// catalog from the raw summary addresses the unsplit file, so a tensor past
/// `maxBufferLength` resolves into the wrong segment (or past it).
func inkling2MetalReadySummary(_ summary: ModelSummary) throws -> ModelSummary {
    guard let device = MTLCreateSystemDefaultDevice() else { return summary }
    return try InferenceEngine.segmentShardsForMetal(
        summary, maxBufferLength: UInt64(device.maxBufferLength)
    )
}

/// The checkpoint's shards as Metal buffers, split to fit the GPU.
///
/// A single-file checkpoint is ONE shard of the whole model (18 GB here), far
/// past `maxBufferLength` (8.8 GiB on a 16 GB M1 Pro), and
/// `makeBuffer(bytesNoCopy:)` returns nil for it -- so every tensor would read
/// as "its shard is not mapped". The app's own loader segments first
/// (`InferenceEngine.segmentShardsForMetal`), which rewrites each tensor's
/// shard index and offsets to its segment; a test that maps the raw shard is
/// exercising a mapping the app never makes.
func inkling2MetalShardBuffers(_ summary: ModelSummary, device: MTLDevice) throws -> [UInt32: MTLBuffer] {
    // Idempotent: a caller that already segmented passes a no-op, and one that
    // did not is still safe.
    let segmented = try InferenceEngine.segmentShardsForMetal(
        summary, maxBufferLength: UInt64(device.maxBufferLength)
    )
    var buffers: [UInt32: MTLBuffer] = [:]
    for shard in segmented.shards {
        let length = Int(shard.length)
        guard length > 0, length <= Int(device.maxBufferLength),
              let pointer = UnsafeMutableRawPointer(bitPattern: UInt(shard.baseAddress)) else { continue }
        if let buffer = device.makeBuffer(
            bytesNoCopy: pointer, length: length, options: .storageModeShared, deallocator: nil
        ) { buffers[shard.index] = buffer }
    }
    return buffers
}

/// Where the published checkpoint lives on this machine, or a skip.
func inkling2SnapshotDirectory() throws -> URL {
    let path = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
    guard FileManager.default.fileExists(atPath: path.path) else {
        throw XCTSkip("Inkling 2 snapshot is not downloaded at \(path.path)")
    }
    return path
}

/// The checkpoint loaded the way the APP loads it and installed in the shared
/// engine, with the shard mappings RETURNED so the caller keeps them alive: an
/// engine that goes out of scope unmaps the `bytesNoCopy` buffers out from
/// under the runtime, which surfaces as a SIGSEGV far from here. `configure`
/// replaces the bindings, so the caller pairs this with
/// `inkling2UnconfigureAppOrderEngine`.
func inkling2ConfigureAppOrderEngine() throws -> (
    engine: DynaMoeEngine,
    directory: URL,
    tokenizer: DynaMoeTokenizer,
    config: Inkling2Config,
    modelConfig: ModelConfig
) {
    let directory = try inkling2SnapshotDirectory()
    guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal GPU device") }
    let tokenizer = try DynaMoeTokenizer(
        tokenizerPath: directory.appendingPathComponent("tokenizer.json").path
    )
    let modelConfig = try XCTUnwrap(ModelConfig.load(from: directory))
    let config = try Inkling2Config.decode(
        contentsOf: directory.appendingPathComponent("config.json")
    )
    let engine = try DynaMoeEngine(filePath: directory.path)
    let indexed = try engine.getSummary()
    let summary = try InferenceEngine.segmentShardsForMetal(
        indexed, maxBufferLength: UInt64(device.maxBufferLength)
    )
    let buffers = try inkling2MetalShardBuffers(summary, device: device)
    CompletionEngine.shared.configure(
        summary: summary, modelConfig: modelConfig, tokenizer: tokenizer,
        shardBuffers: buffers, activeLoadedModelPath: directory.path
    )
    return (engine, directory, tokenizer, config, modelConfig)
}

/// Gives the shared engine back its empty state. Both the bindings and the
/// retained runtime key off the path, so a case that skipped this would leave
/// the next one running against a checkpoint it never configured.
func inkling2UnconfigureAppOrderEngine() {
    CompletionEngine.shared.configure(
        summary: nil, modelConfig: nil, tokenizer: nil,
        shardBuffers: [:], activeLoadedModelPath: nil
    )
}

/// The resident expert arenas a TURN installs, through the app's own path.
///
/// Every checkpoint-gated device case needs them for the same reason a turn
/// does: the mixture's mmap path binds a whole bank segment and a whole scale
/// segment per expert, and on a 16 GB machine that pair is past what the device
/// will wire -- zeros for every row, with no Metal error. Calling the app's
/// helper rather than reproducing it here is the point: a test that installed
/// its own arenas would stop proving what a turn does.
@discardableResult
func inkling2InstallExpertArenas(
    executor: Inkling2MetalForward,
    weights: Inkling2DeviceWeights,
    summary: ModelSummary,
    snapshot: URL,
    config: Inkling2Config,
    catalog: Inkling2WeightCatalog,
    positions: Int,
    kvElementBytes: Int = 4
) throws -> String {
    guard let device = MTLCreateSystemDefaultDevice() else {
        throw XCTSkip("No Metal GPU device")
    }
    let plan = Inkling2MemoryPlan.make(
        config: config, catalog: catalog, contextLength: positions,
        kvElementBytes: kvElementBytes
    )
    let line = CompletionEngine.installInklingExpertArenas(
        executor: executor, weights: weights, summary: summary,
        snapshotDir: snapshot, config: config, plan: plan, device: device
    )
    return line
}
