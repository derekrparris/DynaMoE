//
//  DeepSeekV41TestSupport.swift
//  DynaMoE
//
//  The published-checkpoint fixture the V4.1 cases share: find the snapshot,
//  load it into the shared engine the way the app does, and retire it.
//
//  These three lived as `private` helpers inside `DeepSeekV41PublishedTurnTests`
//  until slice 105 needed them from a second file. They are free functions here
//  so the opt-in turn file and the default-run preparation-window file cannot
//  drift into exercising two different graphs, which is the hole slice 78
//  closed when it made the API cases load in the app's own order.
//

import XCTest
import Metal
@testable import DynaMoE

/// The downloaded DeepSeek-V4.1-Flash snapshot, or a skip saying which half of
/// "not downloaded" this machine is in.
func dsv41PublishedSnapshotDirectory() throws -> URL {
    let hub = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent(
            ".cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots"
        )
    guard let entries = try? FileManager.default.contentsOfDirectory(
        at: hub, includingPropertiesForKeys: nil
    ) else {
        throw XCTSkip("the DeepSeek-V4.1 hub directory is missing")
    }
    // Sorted, like the Inkling and Nanbeige resolvers: an unsorted listing makes
    // the pick arbitrary when two snapshots are present.
    guard let snapshot = entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
        .first(where: {
        FileManager.default.fileExists(
            atPath: $0.appendingPathComponent("config.json").path
        ) && FileManager.default.fileExists(
            atPath: $0.appendingPathComponent("model.safetensors.index.json").path
        )
    }) else {
        throw XCTSkip("the DeepSeek-V4.1 snapshot is not downloaded")
    }
    return snapshot
}

/// The same loading sequence the app performs: index the checkpoint, split any
/// shard past `maxBufferLength`, map every segment zero-copy, then publish the
/// summary to `CompletionEngine.shared`, which is what the server's turns and
/// the chat UI's turns run on. A test that built its own summary or its own
/// buffers would exercise a graph the app never runs.
///
/// The caller holds the returned engine until its scope ends (pairing
/// `dsv41UnloadSharedEngine()` with `withExtendedLifetime` in one `defer`):
/// every shard buffer points into the engine's mappings, so ARC would otherwise
/// be free to release it right after `getSummary()`.
func dsv41LoadPublishedCheckpointIntoTheSharedEngine(
    _ snapshot: URL
) throws -> DynaMoeEngine {
    guard let device = MTLCreateSystemDefaultDevice() else {
        throw XCTSkip("no Metal device")
    }
    guard let tokenizer = try? DynaMoeTokenizer(
        tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
    ) else {
        throw XCTSkip("the checkpoint's tokenizer could not be opened")
    }
    let modelConfig = try XCTUnwrap(
        ModelConfig.load(from: snapshot),
        "the checkpoint's config.json did not decode as a ModelConfig"
    )
    let engine = try DynaMoeEngine(filePath: snapshot.path)
    let indexed = try engine.getSummary()
    let summary = try InferenceEngine.segmentShardsForMetal(
        indexed, maxBufferLength: UInt64(device.maxBufferLength)
    )
    var buffers: [UInt32: MTLBuffer] = [:]
    for shard in summary.shards {
        let length = Int(shard.length)
        guard length > 0, length <= Int(device.maxBufferLength),
              let pointer = UnsafeMutableRawPointer(bitPattern: UInt(shard.baseAddress)),
              let buffer = device.makeBuffer(
                  bytesNoCopy: pointer,
                  length: length,
                  options: .storageModeShared,
                  deallocator: nil
              )
        else { continue }
        buffers[shard.index] = buffer
    }
    print(
        "🔎 [dsv41 shared] \(indexed.tensors.count) tensors in "
            + "\(indexed.shards.count) shard(s), mapped \(buffers.count)/"
            + "\(summary.shards.count) segment(s), \(indexed.sizeGb) GB"
    )
    CompletionEngine.shared.configure(
        summary: summary,
        modelConfig: modelConfig,
        tokenizer: tokenizer,
        shardBuffers: buffers,
        activeLoadedModelPath: snapshot.path
    )
    return engine
}

/// Retires whatever the shared engine was serving.
func dsv41UnloadSharedEngine() {
    CompletionEngine.shared.configure(
        summary: nil,
        modelConfig: nil,
        tokenizer: nil,
        shardBuffers: [:],
        activeLoadedModelPath: nil
    )
}
