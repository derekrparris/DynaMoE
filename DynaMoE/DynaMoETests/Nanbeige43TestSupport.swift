//
//  Nanbeige43TestSupport.swift
//  DynaMoETests
//
//  Helpers the Nanbeige 4.3 suites share: where the published checkpoint lives,
//  and the app's own load order.
//
//  They live here as ONE copy because a second copy is how two suites start
//  asserting different things about the same checkpoint. The load order is the
//  load-bearing part: UniFFI index, then `segmentShardsForMetal`, then one
//  zero-copy buffer per segment, then `configure`. The engine must outlive every
//  read those buffers serve -- an engine that goes out of scope unmaps the
//  `bytesNoCopy` buffers out from under the runtime, which surfaces as a
//  SIGSEGV far from the caller -- so the caller keeps the returned engine alive
//  and pairs the load with `nanbeige43UnconfigureAppOrderEngine()`.
//

import Metal
import XCTest
@testable import DynaMoE

/// The published checkpoint's relative path inside the hub cache.
///
/// A PREFERENCE, not a requirement: see `nanbeige43SnapshotDirectory`. A pinned
/// hash is only the directory one download happened to produce, and a re-resolve
/// of the same model lands on a different one.
let nanbeige43SnapshotRelativePath =
    ".cache/huggingface/hub/models--Nanbeige--Nanbeige4.3-33B/snapshots/df919e1e2cf077a22204c78b6c826bf3db18bc08"

/// The published checkpoint's snapshot directory, or a skip when it is absent.
///
/// The pin above is tried first; when it is missing, every other snapshot of the
/// repository is asked whether it IDENTIFIES as Nanbeige 4.3
/// (`ModelConfig.isNanbeige43Directory`, which is shape-based), and the first one
/// that does is used. That keeps a re-resolved download from turning every case
/// in this file into a skip while the run still reports "0 failures" -- the
/// green-run-zero-coverage trap -- without letting a DIFFERENT checkpoint serve a
/// case whose assertions describe this one.
func nanbeige43SnapshotDirectory() throws -> URL {
    let home = FileManager.default.homeDirectoryForCurrentUser
    let pinned = home.appendingPathComponent(nanbeige43SnapshotRelativePath)
    var isDirectory: ObjCBool = false
    if FileManager.default.fileExists(atPath: pinned.path, isDirectory: &isDirectory),
       isDirectory.boolValue {
        return pinned
    }
    let snapshots = ".cache/huggingface/hub/models--Nanbeige--Nanbeige4.3-33B/snapshots"
    let root = home.appendingPathComponent(snapshots)
    let candidates = ((try? FileManager.default.contentsOfDirectory(
        at: root, includingPropertiesForKeys: nil
    )) ?? []).sorted { $0.lastPathComponent < $1.lastPathComponent }
    for url in candidates where ModelConfig.isNanbeige43Directory(url) {
        return url
    }
    throw XCTSkip(
        "the Nanbeige 4.3 snapshot is not downloaded: \(pinned.path) is absent and no "
            + "snapshot under \(root.path) identifies as Nanbeige 4.3"
    )
}

/// Loads `directory` the way the APP loads it and installs it in the shared
/// engine.
///
/// `directory` is a parameter rather than the pinned path so a case can load a
/// repacked copy instead of the safetensors snapshot. The checkpoint's identity
/// assertions live here too: every consumer of this helper serves a Nanbeige 4.3
/// turn, and a directory that stopped identifying as one would mean the family's
/// detection moved rather than the checkpoint.
@discardableResult
func nanbeige43ConfigureAppOrderEngine(directory: URL) throws -> (
    engine: DynaMoeEngine,
    tokenizer: DynaMoeTokenizer,
    modelConfig: ModelConfig,
    summary: ModelSummary
) {
    guard let device = MTLCreateSystemDefaultDevice() else {
        throw XCTSkip("no Metal device")
    }
    let tokenizer = try XCTUnwrap(
        try? DynaMoeTokenizer(tokenizerPath: directory.appendingPathComponent("tokenizer.json").path),
        "the checkpoint's tokenizer could not be opened"
    )
    let modelConfig = try XCTUnwrap(
        ModelConfig.load(from: directory),
        "the checkpoint's config.json did not decode as a ModelConfig"
    )
    XCTAssertTrue(
        modelConfig.isNanbeige43Model,
        "the published checkpoint must identify as Nanbeige 4.3 from its own shape"
    )
    XCTAssertFalse(modelConfig.isMoE, "this checkpoint is dense; the routed path must not be taken")

    let engine = try DynaMoeEngine(filePath: directory.path)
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
                  bytesNoCopy: pointer, length: length,
                  options: .storageModeShared, deallocator: nil
              ) else { continue }
        buffers[shard.index] = buffer
    }
    XCTAssertEqual(
        buffers.count, summary.shards.count,
        "every segment must be mappable: segmentation exists so no shard is past maxBufferLength"
    )
    print(
        "🔎 [nb43] \(indexed.tensors.count) tensors in \(summary.shards.count) segment(s), "
            + "\(indexed.sizeGb) GB, \(modelConfig.effectiveNumHiddenLayers) layers, "
            + "hidden \(modelConfig.effectiveHiddenSize), "
            + "vocab \(modelConfig.effectiveVocabSize)"
    )
    CompletionEngine.shared.configure(
        summary: summary,
        modelConfig: modelConfig,
        tokenizer: tokenizer,
        shardBuffers: buffers,
        activeLoadedModelPath: directory.path
    )
    return (engine, tokenizer, modelConfig, summary)
}

/// Gives the shared engine back its empty state.
///
/// `configure` replaces the bindings, so a case that skipped this would leave
/// the next one running against a checkpoint it never configured.
func nanbeige43UnconfigureAppOrderEngine() {
    CompletionEngine.shared.configure(
        summary: nil, modelConfig: nil, tokenizer: nil,
        shardBuffers: [:], activeLoadedModelPath: nil
    )
}
