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
        summary, maxBufferLength: UInt64(device.maxBufferLength),
        coalescesExpertBanks: true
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
        summary, maxBufferLength: UInt64(device.maxBufferLength),
        coalescesExpertBanks: true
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
        indexed, maxBufferLength: UInt64(device.maxBufferLength),
        coalescesExpertBanks: true
    )
    let buffers = try inkling2MetalShardBuffers(summary, device: device)
    // The segmented shard indices are NOT file offsets, and the expert arena
    // reads the file itself: without the origins every arena slot addresses the
    // wrong byte of its shard, and the executor's `no complete fixed-map expert
    // arena` fallback hides it by running the whole turn on the host walk.
    let origins = InferenceEngine.shardFileOrigins(
        original: indexed, segmented: summary
    )
    CompletionEngine.shared.configure(
        summary: summary, modelConfig: modelConfig, tokenizer: tokenizer,
        shardBuffers: buffers, activeLoadedModelPath: directory.path,
        shardFileOrigins: origins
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

// MARK: - The local inference server, as a real listening socket

/// The checkpoint installed in the shared engine AND the local server listening
/// on a port of its own, with every default the suite changes saved so
/// `restore()` can put the operator's machine back.
///
/// A suite needs this rather than more engine-level cases when the thing under
/// test is the WIRE: the routes' own defaults, the envelopes they write and the
/// rows they log are each invisible from inside the engine.
///
/// The port comes from `TestServerPort`, which is the whole registry: a suite
/// takes its own because a second `start()` cannot bind one that is already
/// listening, and a failed bind turns into an `XCTSkip` on `/health` rather than
/// a failure, so a collision is lost coverage that still reads green. This
/// comment used to be the registry, and it had drifted three times, which is why
/// `TestServerPortTests` now checks the table instead of a reader checking this
/// sentence.
struct Inkling2ServerFixture {
    let port: Int
    /// The checkpoint in the shared engine, held until the very end: an engine
    /// that deallocates unmaps the `bytesNoCopy` shard buffers out from under
    /// the runtime, which surfaces as a SIGSEGV far from here.
    let loaded: (
        engine: DynaMoeEngine,
        directory: URL,
        tokenizer: DynaMoeTokenizer,
        config: Inkling2Config,
        modelConfig: ModelConfig
    )
    /// The store every row of this suite's requests lands in, so a case can read
    /// back what the server recorded without touching the operator's log.
    let logStore: ServerRequestLogStore
    /// Restored by `restore()`; a caller has no reason to read it.
    let savedDefaults: [(key: String, value: Any?)]

    /// Stops the server, restores every default, gives the shared engine its
    /// empty state, then drops the checkpoint last.
    func restore() async {
        await ServerController.shared.stop()
        let defaults = UserDefaults.standard
        for (key, value) in savedDefaults {
            if let value { defaults.set(value, forKey: key) }
            else { defaults.removeObject(forKey: key) }
        }
        ServerRequestLogRecorder.shared.useOverrideStore(nil)
        inkling2UnconfigureAppOrderEngine()
        withExtendedLifetime(loaded) {}
    }
}

/// Configures the app-order engine, starts the server on `port`, and polls
/// `/health` until it answers.
///
/// `settings` are extra defaults to install for the suite. They are applied after
/// the base ones, and every key is restored by `restore()` whether or not the
/// caller overrode it. No API key is configured because the suites post
/// unauthenticated requests, and a key saved on the developer's machine would
/// turn every expectation into a 401.
func inkling2StartServerFixture(
    port: Int,
    settings: [String: Any] = [:]
) async throws -> Inkling2ServerFixture {
    let loaded = try inkling2ConfigureAppOrderEngine()
    let defaults = UserDefaults.standard
    // Every key this suite touches, the caller's overrides included: a key that
    // `settings` sets and `saved` does not hold is left on the operator's
    // machine after the suite, which is the one thing this fixture promises not
    // to do.
    let baseKeys = [
        ServerController.enabledKey,
        ServerController.portKey,
        ServerController.apiKeyKey,
        ServerController.maxPromptTokensKey,
        ServerController.queueTimeoutKey
    ]
    let saved = (baseKeys + settings.keys.filter { !baseKeys.contains($0) })
        .map { (key: $0, value: defaults.object(forKey: $0)) }
    defaults.set(true, forKey: ServerController.enabledKey)
    defaults.set(port, forKey: ServerController.portKey)
    defaults.removeObject(forKey: ServerController.apiKeyKey)
    for (key, value) in settings { defaults.set(value, forKey: key) }

    let logStore = ServerRequestLogStore.inMemory()
    ServerRequestLogRecorder.shared.useOverrideStore(logStore)
    let fixture = Inkling2ServerFixture(
        port: port, loaded: loaded, logStore: logStore, savedDefaults: saved
    )

    if ServerController.shared.isRunning { await ServerController.shared.stop() }
    ServerController.shared.start()

    let deadline = Date().addingTimeInterval(20)
    while Date() < deadline {
        if let (_, response) = try? await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/health")!
        ), (response as? HTTPURLResponse)?.statusCode == 200 {
            return fixture
        }
        try await Task.sleep(nanoseconds: 100_000_000)
    }
    await fixture.restore()
    throw XCTSkip("the local server never answered /health on port \(port)")
}

/// The store appends on a background queue, so a row assertion polls.
func inkling2WaitForLoggedRow(
    in store: ServerRequestLogStore,
    matching predicate: @escaping (ServerRequestLog) -> Bool
) async throws -> ServerRequestLog? {
    let deadline = Date().addingTimeInterval(5)
    while Date() < deadline {
        let rows = await store.fetch(limit: 50)
        if let hit = rows.first(where: predicate) { return hit }
        try await Task.sleep(nanoseconds: 50_000_000)
    }
    return nil
}
