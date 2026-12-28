//
//  Inkling2TestSupport.swift
//  DynaMoE
//
//  Helpers the Inkling 2 suites share.
//

import CryptoKit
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
    var unmapped: [String] = []
    for shard in segmented.shards {
        let length = Int(shard.length)
        guard length > 0 else { continue }
        guard length <= Int(device.maxBufferLength),
              let pointer = UnsafeMutableRawPointer(bitPattern: UInt(shard.baseAddress)),
              let buffer = device.makeBuffer(
                bytesNoCopy: pointer, length: length, options: .storageModeShared, deallocator: nil
              ) else {
            unmapped.append(shard.filename)
            continue
        }
        buffers[shard.index] = buffer
    }
    // FAILED LOUDLY, not skipped: a case that runs against a partially mapped
    // checkpoint fails later in a numeric assertion that names neither this
    // allocation nor the memory pressure behind it. The sibling Nanbeige support
    // already asserts its count for the same reason.
    guard unmapped.isEmpty else {
        throw Inkling2ShardMappingFailed(
            shards: unmapped, deviceLimit: Int(device.maxBufferLength)
        )
    }
    return buffers
}

/// A segmented shard the test could not map, so every case after it would
/// compare against a partial model.
struct Inkling2ShardMappingFailed: LocalizedError {
    let shards: [String]
    let deviceLimit: Int

    var errorDescription: String? {
        "\(shards.count) shard(s) could not be mapped as Metal buffers "
            + "(\(shards.prefix(4).joined(separator: ", "))"
            + (shards.count > 4 ? ", ..." : "") + "; the device limit is \(deviceLimit) bytes). "
            + "A numeric failure after this would name the wrong cause."
    }
}

/// The snapshot suffix the port's rules, bindings and goldens were checked on.
///
/// A PREFERENCE, not a requirement: see `inkling2ResolveSnapshotRelativePath`.
let inkling2PinnedSnapshotRelativePath =
    ".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/"
    + "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"

/// The validated checkpoint's snapshot suffix, resolved by CONTENT once per
/// process, or nil when this machine holds no publication whose tokenizer is the
/// validated file.
///
/// The pinned snapshot HASH is a PREFERENCE, not a requirement. A directory name
/// is what one download happened to produce, and a re-resolve of the same model
/// lands on a different one; keying purely on the name turned every case that
/// used this helper into a skip while the run still reported "0 failures", which
/// is the green-run-zero-coverage trap this repo documents.
///
/// So the fallback is CONTENT: the hub repository's own `snapshots/` directory is
/// scanned for the one whose `tokenizer.json` is the validated file. That file
/// decides every token id this port's prompts and markers use, which makes it the
/// cheapest single fact that says "this is the checkpoint the rules were read
/// off" -- tens of milliseconds, and no weight read. `Tools/inkling2_goldens.py`
/// resolves the same way, so the reference and the port cannot describe two
/// different checkpoints.
private func inkling2ResolveSnapshotRelativePath() -> String? {
    let home = FileManager.default.homeDirectoryForCurrentUser
    if FileManager.default.fileExists(
        atPath: home.appendingPathComponent(inkling2PinnedSnapshotRelativePath).path
    ) {
        return inkling2PinnedSnapshotRelativePath
    }
    let snapshots = ".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots"
    let root = home.appendingPathComponent(snapshots)
    let wanted = Inkling2CheckpointIdentity.validated.files["tokenizer.json"]
    let candidates = ((try? FileManager.default.contentsOfDirectory(
        at: root, includingPropertiesForKeys: nil
    )) ?? []).filter { url in
        FileManager.default.fileExists(atPath: url.appendingPathComponent("config.json").path)
            && FileManager.default.fileExists(
                atPath: url.appendingPathComponent("model.safetensors.index.json").path
            )
    }.sorted { $0.lastPathComponent < $1.lastPathComponent }
    for url in candidates {
        let tokenizer = url.appendingPathComponent("tokenizer.json")
        guard let data = try? Data(contentsOf: tokenizer, options: .mappedIfSafe) else { continue }
        let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        if digest == wanted { return snapshots + "/" + url.lastPathComponent }
    }
    return nil
}

/// `inkling2ResolveSnapshotRelativePath()`, memoized: a resolution reads the
/// 26 MB tokenizer, and every published case asks for the path.
nonisolated(unsafe) private var inkling2ResolvedSnapshotRelativePath: String??
func inkling2SnapshotRelativePath() -> String? {
    if let cached = inkling2ResolvedSnapshotRelativePath { return cached }
    let resolved = inkling2ResolveSnapshotRelativePath()
    inkling2ResolvedSnapshotRelativePath = resolved
    return resolved
}

/// Refuses a reference dump that was recorded against a different snapshot.
///
/// Every payload `Tools/inkling2_logits_ref.py` writes carries
/// `provenance.snapshot`, and nothing in the suite read it. A `/tmp` dump left
/// over from another publication is then compared against this machine's weights,
/// which is either a numeric failure that names the wrong cause or -- worse -- a
/// pass on numbers that describe a different model. This asks BEFORE a dump's
/// numbers are used, so the refusal names the two snapshots rather than the
/// logits.
///
/// A mismatch SKIPS rather than fails: the dump is not an assertion about this
/// machine, it is a reference that has to be regenerated, and the message says
/// which script produces it.
///
/// The recorded value is reduced to its LAST PATH COMPONENT before it is
/// compared, because the producers wrote `SNAPSHOT`, the absolute path, until
/// the mismatch was found -- so a dump that says `/Users/…/snapshots/<hash>` is
/// describing this machine's snapshot just as plainly as one that says `<hash>`.
/// Resolving it here rather than refusing it is also the only form that is
/// portable: a dump regenerated on one machine and carried to another differs in
/// its prefix and in nothing that decides identity.
///
/// A name that differs is then judged by CONTENT: the hub keeps two revisions of
/// this model side by side and every file the port reads is the same blob in
/// both, so `Inkling2CheckpointIdentity` decides whether the dump describes this
/// machine's checkpoint -- the directory name is a revision label, not identity.
func inkling2RequireReferenceSnapshot(_ object: [String: Any]) throws {
    guard let provenance = object["provenance"] as? [String: Any],
          let raw = provenance["snapshot"] as? String, !raw.isEmpty else {
        throw XCTSkip(
            "the reference dump carries no provenance.snapshot; regenerate it so it says "
                + "which checkpoint produced its numbers"
        )
    }
    let recorded = (raw as NSString).lastPathComponent
    let directory = try inkling2SnapshotDirectory()
    let expected = directory.lastPathComponent
    if recorded != expected {
        let recordedDirectory = directory.deletingLastPathComponent()
            .appendingPathComponent(recorded)
        let sameCheckpoint: Bool
        if FileManager.default.fileExists(atPath: recordedDirectory.path),
           let recordedIdentity = try? inkling2CheckpointIdentity(at: recordedDirectory),
           let expectedIdentity = try? inkling2CheckpointIdentity(at: directory) {
            sameCheckpoint = recordedIdentity == expectedIdentity
        } else {
            sameCheckpoint = false
        }
        guard sameCheckpoint else {
            throw XCTSkip(
                "the reference dump was recorded against snapshot \(recorded) and this machine "
                    + "holds \(expected), which is not the same checkpoint; regenerate it "
                    + "(Tools/inkling2_logits_ref.py) against the checkpoint it is compared with"
            )
        }
    }
}

/// The content identity of the checkpoint in `directory`, the same value
/// `CompletionEngine` admits a checkpoint by. The engine is opened only for the
/// shard headers: the identity reads no weights, so it costs a mmap and the
/// small recorded files.
func inkling2CheckpointIdentity(at directory: URL) throws -> Inkling2CheckpointIdentity {
    let engine = try DynaMoeEngine(filePath: directory.path)
    let summary = try engine.getSummary()
    let config = try Inkling2Config.decode(
        contentsOf: directory.appendingPathComponent("config.json")
    )
    let catalog = Inkling2WeightCatalog(
        mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
        layerCount: config.numHiddenLayers
    )
    return try Inkling2CheckpointIdentity.compute(
        snapshot: directory, config: config, catalog: catalog
    )
}

/// Where the published checkpoint lives on this machine, or a skip.
///
/// See `inkling2ResolveSnapshotRelativePath` for why a differently-named snapshot
/// of the same publication is accepted: a machine holding a genuinely different
/// one still skips, and that is correct -- the goldens would not apply to it.
func inkling2SnapshotDirectory() throws -> URL {
    let suffix = inkling2SnapshotRelativePath()
        ?? inkling2PinnedSnapshotRelativePath
    let path = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(suffix)
    guard FileManager.default.fileExists(atPath: path.path) else {
        throw XCTSkip(
            "Inkling 2's validated checkpoint is not downloaded: no snapshot holds "
                + "the validated tokenizer, and \(path.path) does not exist"
        )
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
    ///
    /// `stop()` only INVOKES the cancels; it does not wait for a turn to notice
    /// one. Unconfiguring the engine under a turn that is still winding down
    /// frees the `bytesNoCopy` shard buffers it is reading, which surfaces as a
    /// SIGSEGV far from here -- `Inkling2QueueWaitTests` documents the same
    /// hazard and waits on the turn's own task. So the slot is awaited first,
    /// which is a no-op when nothing is running.
    func restore() async {
        await ServerController.shared.stop()
        let idle = await CompletionEngine.shared.awaitIdle(boundedBy: 120)
        XCTAssertTrue(idle, "a cancelled turn must give the single-flight slot back")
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
    // NOT `dynamoe_server_enabled`: `start()` never reads it, and the
    // app-hosted test host shares this defaults domain with the operator's
    // installed app -- writing it wakes that app's Settings window, whose
    // `@AppStorage` observer calls `applyRequestedState()` and binds THIS
    // suite's port from the shared `dynamoe_server_port`.
    defaults.set(port, forKey: ServerController.portKey)
    defaults.removeObject(forKey: ServerController.apiKeyKey)
    for (key, value) in settings { defaults.set(value, forKey: key) }

    let logStore = ServerRequestLogStore.inMemory()
    ServerRequestLogRecorder.shared.useOverrideStore(logStore)
    let fixture = Inkling2ServerFixture(
        port: port, loaded: loaded, logStore: logStore, savedDefaults: saved
    )

    if ServerController.shared.isRunning { await ServerController.shared.stop() }
    // The app-hosted test host shares `UserDefaults.standard` with the
    // operator's installed app, so a run that left `dynamoe_server_port` set to
    // this suite's port makes the app bind it. A bare `/health` poll then gets a
    // 200 from the OTHER process and the suite asserts against a different
    // model. Name that instead of timing out.
    if await testServerPortIsListening(port) {
        await fixture.restore()
        throw LocalServerPortHeldByAnotherProcess(
            port: port, reportedModel: await testServerHealthModel(port)
        )
    }
    ServerController.shared.start()
    do {
        try await testServerWaitUntilListening(port: port)
        return fixture
    } catch {
        await fixture.restore()
        throw error
    }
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

/// The median of `values`, averaging the two middle samples when the count is
/// even.
///
/// ONE rule, because the measurement cases had grown two definitions of the
/// same word: this one, and a `sorted[count / 2]` that reports the UPPER of the
/// two middles without averaging. Both were named `median`, so a number read out
/// of a printed table could not be traced to a rule -- and the two disagree for
/// every even count, which is most of the round counts these cases use. The
/// upper-middle form also biases a measurement upward, which is the wrong
/// direction for a timing table.
///
/// The files that used the upper-middle form keep a file-scope `median` that
/// forwards here rather than qualifying every call site, so the arithmetic is
/// single-sourced while the call sites stay as they were.
func inkling2Median(_ values: [Double]) -> Double {
    guard !values.isEmpty else { return 0 }
    let sorted = values.sorted()
    return sorted.count % 2 == 1
        ? sorted[sorted.count / 2]
        : (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) / 2
}
